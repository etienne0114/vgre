// Native code for fused HLO regions. See include/vgre/xla/fusion_jit.h.
//
// The generated function is `void fn(const float* const* ctx, uint32_t i0, uint32_t,
// uint32_t i1)` with ctx = {out, input 0, input 1, ...}; it runs element vectors
// [i0, i1) (i1 - i0 a multiple of the lane count) through the expression:
//
//   prologue   push rdi; push rsi; sub rsp, kWinFrame (the Win64 frame shape on both
//              ABIs: 16-byte aligned, 32 bytes of shadow space, unwind data on Windows);
//              Win64 moves rcx/edx/r9d into rdi/esi/ecx, the System V registers.
//   loop       rdi = ctx, rsi = element index; the expression is evaluated into the
//              vector registers 0..5 (volatile in both ABIs) as a register stack, the
//              operand needing more registers first; a value used more than once is
//              kept in a frame slot after its first evaluation.
//   callbacks  an op whose scalar form is a libm call stores its operand vector(s) to
//              the frame, saves the live registers, and calls detail::applyUnary /
//              applyBinary on each lane through a small trampoline: the evaluator's
//              own scalar code, so the lane values are the same bits.
//
// Every packed instruction is the lane-wise twin of the scalar C++ (no contraction,
// the same operand order for min / max, compares with C's NaN behaviour).

#include "vgre/xla/fusion_jit.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <unordered_map>

#if defined(__x86_64__) || defined(_M_X64)
#define VGRE_FUSION_JIT_X64 1
#include "vgre/common/cpu_features.h"
#include "vgre/compiler/frontend/x64_emitter.h"
#elif defined(__aarch64__) && !defined(_WIN32)
#define VGRE_FUSION_JIT_A64 1
#include <sys/mman.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <libkern/OSCacheControl.h>   // sys_icache_invalidate
#include <pthread.h>                  // pthread_jit_write_protect_np
#endif
#endif

#if defined(_WIN32)
#define VGRE_FJ_MSABI
#else
#define VGRE_FJ_MSABI __attribute__((ms_abi))
#endif

namespace vgre {
namespace xla {
namespace fusion_jit {

namespace {

constexpr int kRegs = 6;   // the register stack's depth (the six volatile vector registers of x86-64)

struct CallDesc {
    HloOp op;
    int lanes;
    bool binary;
};

// buf[0..lanes) = op(buf[l]) or op(buf[l], buf[lanes + l]) — the evaluator's scalar code.
[[maybe_unused]] void callback(float* buf, const CallDesc* d) {
    const int L = d->lanes;
    if (d->binary) for (int l = 0; l < L; ++l) buf[l] = detail::applyBinary(d->op, buf[l], buf[L + l]);
    else for (int l = 0; l < L; ++l) buf[l] = detail::applyUnary(d->op, buf[l]);
}

// Validate the expression and compute each node's use count and Sethi–Ullman register
// need (the heavier operand first, the other one register up; at least the op's own
// temporaries, opTemps).
template <class Temps>
bool analyze(const std::vector<Node>& nodes, int numInputs, std::vector<int>& uses, std::vector<int>& need,
             std::string& err, Temps opTemps) {
    const size_t N = nodes.size();
    uses.assign(N, 0);
    need.assign(N, 1);
    for (size_t i = 0; i < N; ++i) {
        const Node& n = nodes[i];
        if (n.isInput) {
            if (n.input < 0 || n.input >= numInputs) { err = "bad input index"; return false; }
            continue;
        }
        if (n.numOperands < 1 || n.numOperands > 3) { err = "bad operand count"; return false; }
        for (int k = 0; k < n.numOperands; ++k) {
            const int o = n.operands[k];
            if (o < 0 || (size_t)o >= i) { err = "operands must precede their node"; return false; }
            ++uses[(size_t)o];
        }
        int ev;
        if (n.numOperands == 1) ev = need[(size_t)n.operands[0]];
        else if (n.numOperands == 2) {
            const int p = need[(size_t)n.operands[0]], q = need[(size_t)n.operands[1]];
            ev = p == q ? p + 1 : std::max(p, q) + (q > p ? 1 : 0);
        } else {
            ev = std::max({need[(size_t)n.operands[0]], need[(size_t)n.operands[1]] + 1,
                           need[(size_t)n.operands[2]] + 2});
        }
        need[i] = std::max(ev, opTemps(n));
    }
    return true;
}

// AArch64 encoders (fixed 32-bit words), compiled on every host so that
// encodingSelfTest checks them against llvm-mc's encodings everywhere. Vector ops are
// on 4S (16B for the bitwise ones).
namespace a64 {
constexpr uint32_t rrr(uint32_t op, int d, int n, int m) { return op | (uint32_t)m << 16 | (uint32_t)n << 5 | (uint32_t)d; }
constexpr uint32_t rr(uint32_t op, int d, int n) { return op | (uint32_t)n << 5 | (uint32_t)d; }
constexpr uint32_t kFadd = 0x4E20D400u, kFsub = 0x4EA0D400u, kFmul = 0x6E20DC00u, kFdiv = 0x6E20FC00u,
                   kFcmeq = 0x4E20E400u, kFcmge = 0x6E20E400u, kFcmgt = 0x6EA0E400u, kAnd = 0x4E201C00u,
                   kOrr = 0x4EA01C00u, kEor = 0x6E201C00u, kBic = 0x4E601C00u, kBsl = 0x6E601C00u,
                   kAdd4s = 0x4EA08400u, kSub4s = 0x6EA08400u;
constexpr uint32_t kFcmeqz = 0x4EA0D800u, kFcmgtz = 0x4EA0C800u, kFcmltz = 0x4EA0E800u, kFcmgez = 0x6EA0C800u,
                   kFabs = 0x4EA0F800u, kFneg = 0x6EA0F800u, kFsqrt = 0x6EA1F800u, kFrintm = 0x4E219800u,
                   kFrintp = 0x4EA18800u, kFrintn = 0x4E218800u, kFrinta = 0x6E218800u, kFcvtns = 0x4E21A800u,
                   kScvtf = 0x4E21D800u, kMvn = 0x6E205800u;
constexpr uint32_t sshr4s(int d, int n, int sh) { return 0x4F000400u | (uint32_t)(64 - sh) << 16 | (uint32_t)n << 5 | (uint32_t)d; }
constexpr uint32_t ushr4s(int d, int n, int sh) { return 0x6F000400u | (uint32_t)(64 - sh) << 16 | (uint32_t)n << 5 | (uint32_t)d; }
constexpr uint32_t shl4s(int d, int n, int sh) { return 0x4F005400u | (uint32_t)(32 + sh) << 16 | (uint32_t)n << 5 | (uint32_t)d; }
constexpr uint32_t dup4s(int d, int wn) { return rr(0x4E040C00u, d, wn); }
constexpr uint32_t ld1r4s(int t, int xn) { return rr(0x4D40C800u, t, xn); }
constexpr uint32_t ldrQ(int t, int xn, int off) { return 0x3DC00000u | (uint32_t)(off / 16) << 10 | (uint32_t)xn << 5 | (uint32_t)t; }
constexpr uint32_t strQ(int t, int xn, int off) { return 0x3D800000u | (uint32_t)(off / 16) << 10 | (uint32_t)xn << 5 | (uint32_t)t; }
constexpr uint32_t ldrX(int t, int xn, int off) { return 0xF9400000u | (uint32_t)(off / 8) << 10 | (uint32_t)xn << 5 | (uint32_t)t; }
constexpr uint32_t addXlsl2(int d, int n, int m) { return 0x8B000800u | (uint32_t)m << 16 | (uint32_t)n << 5 | (uint32_t)d; }
constexpr uint32_t addWimm(int d, int n, int imm) { return 0x11000000u | (uint32_t)imm << 10 | (uint32_t)n << 5 | (uint32_t)d; }
constexpr uint32_t cmpW(int n, int m) { return 0x6B00001Fu | (uint32_t)m << 16 | (uint32_t)n << 5; }
constexpr uint32_t movzW(int d, uint32_t imm) { return 0x52800000u | (imm & 0xFFFFu) << 5 | (uint32_t)d; }
constexpr uint32_t movkW16(int d, uint32_t imm) { return 0x72A00000u | (imm & 0xFFFFu) << 5 | (uint32_t)d; }
constexpr uint32_t movzX(int d, uint32_t imm) { return 0xD2800000u | (imm & 0xFFFFu) << 5 | (uint32_t)d; }
constexpr uint32_t movkX(int d, uint32_t imm, int hw) { return 0xF2800000u | (uint32_t)hw << 21 | (imm & 0xFFFFu) << 5 | (uint32_t)d; }
constexpr uint32_t movX(int d, int n) { return 0xAA0003E0u | (uint32_t)n << 16 | (uint32_t)d; }
constexpr uint32_t movW(int d, int n) { return 0x2A0003E0u | (uint32_t)n << 16 | (uint32_t)d; }
constexpr uint32_t addXsp(int d, int imm) { return 0x910003E0u | (uint32_t)imm << 10 | (uint32_t)d; }
constexpr uint32_t subSp(int imm) { return 0xD10003FFu | (uint32_t)imm << 10; }
constexpr uint32_t addSp(int imm) { return 0x910003FFu | (uint32_t)imm << 10; }
constexpr uint32_t bCond(int cond, int words) { return 0x54000000u | ((uint32_t)words & 0x7FFFFu) << 5 | (uint32_t)cond; }
constexpr uint32_t b(int words) { return 0x14000000u | ((uint32_t)words & 0x3FFFFFFu); }
constexpr uint32_t kStpFpLr48 = 0xA9BD7BFDu;   // stp x29, x30, [sp, #-48]!
constexpr uint32_t kMovFpSp = 0x910003FDu;     // mov x29, sp
constexpr uint32_t kStpX19X20 = 0xA90153F3u;   // stp x19, x20, [sp, #16]
constexpr uint32_t kStrX21 = 0xF90013F5u;      // str x21, [sp, #32]
constexpr uint32_t kLdrX21 = 0xF94013F5u;      // ldr x21, [sp, #32]
constexpr uint32_t kLdpX19X20 = 0xA94153F3u;   // ldp x19, x20, [sp, #16]
constexpr uint32_t kLdpFpLr48 = 0xA8C37BFDu;   // ldp x29, x30, [sp], #48
constexpr uint32_t kBlrX16 = 0xD63F0200u, kRet = 0xD65F03C0u;
}  // namespace a64

}  // namespace

#if defined(VGRE_FUSION_JIT_X64)

namespace {

using compiler::frontend::x64::X64;
using compiler::frontend::x64::ExecBuffer;
using compiler::frontend::x64::kWinFrame;

// Frame slots, as offsets for X64::slot() with vshift = kWinFrame: the bytes at
// [rsp + kWinFrame - off]. Scalars just below the pushed registers; vector slot k
// at off 64 + 32k (32 bytes each), k = 0..5 the register spills, 6..7 the callback
// buffer, 8..13 the scratch of exp / tanh / log / erf, 14.. the shared values. The lowest
// slot stays above the shadow space.
constexpr int kOffCtx = 8, kOffEnd = 16, kOffIdx = 24;
constexpr int kBufSlot = 7;
constexpr int kSlotX = 8, kSlotN = 9, kSlotT = 10, kSlotU = 11, kSlotV = 12, kSlotW = 13;   // math scratch
constexpr int kFirstShared = 14, kMaxSlot = 32;
inline int vslot(int k) { return 64 + 32 * k; }

#if !defined(_WIN32)
// The Win64 shape on a System V host (cross-ABI testing): reached through ms_abi.
VGRE_FJ_MSABI void callbackMs(float* buf, const CallDesc* d) { callback(buf, d); }
#endif

using SysvFn = void (*)(const float* const*, uint32_t, uint32_t, uint32_t);
using MsFn = void (VGRE_FJ_MSABI*)(const float* const*, uint32_t, uint32_t, uint32_t);

class JitKernel final : public Kernel {
public:
    ExecBuffer buf;
    int lanes_ = 4;
    bool win64 = false;
    size_t bytes = 0;
    std::vector<uint8_t> scalarInput;
    std::vector<std::unique_ptr<CallDesc>> descs;

    void run(const float* const* inputs, float* out, int64_t n) const override {
        const size_t K = scalarInput.size();
        std::vector<const float*> heapCtx;
        const float* stackCtx[17];
        const float** ctx = stackCtx;
        if (K + 1 > 17) { heapCtx.resize(K + 1); ctx = heapCtx.data(); }
        // index arithmetic is 32-bit: run at most 2^30 elements per call
        constexpr int64_t kStep = int64_t(1) << 30;
        for (int64_t at = 0; at < n; at += kStep) {
            const uint32_t len = (uint32_t)std::min(kStep, n - at);
            ctx[0] = out + at;
            for (size_t k = 0; k < K; ++k) ctx[k + 1] = scalarInput[k] ? inputs[k] : inputs[k] + at;
            if (win64) reinterpret_cast<MsFn>(buf.data())(ctx, 0, 0, len);
            else reinterpret_cast<SysvFn>(buf.data())(ctx, 0, 0, len);
        }
    }
    int lanes() const override { return lanes_; }
    size_t codeBytes() const override { return bytes; }
};

struct Compiler {
    const std::vector<Node>& nodes;
    const Target& t;
    JitKernel& kernel;
    X64 a;
    std::string err;
    std::vector<int> uses, need, sharedSlot;
    std::vector<uint8_t> done;
    int nextShared = kFirstShared;

    Compiler(const std::vector<Node>& n, const Target& tg, JitKernel& k) : nodes(n), t(tg), kernel(k) {
        a.pw = t.lanes;
        a.vshift = kWinFrame;   // slot(off) = [rsp + kWinFrame - off] on both ABIs
    }

    bool fail(const std::string& why) { if (err.empty()) err = why; return false; }

    bool isCall(const Node& n) const {
        switch (n.op) {
            case HloOp::Add: case HloOp::Subtract: case HloOp::Multiply: case HloOp::Divide:
            case HloOp::Maximum: case HloOp::Minimum: case HloOp::Compare: case HloOp::Select:
            case HloOp::And: case HloOp::Or: case HloOp::Xor: case HloOp::Not:
            case HloOp::Negate: case HloOp::Abs: case HloOp::Sqrt: case HloOp::Rsqrt:
            case HloOp::Sign: case HloOp::IsFinite:
            case HloOp::Exp: case HloOp::Tanh: case HloOp::Log: case HloOp::Logistic: case HloOp::Erf:
                return false;
            case HloOp::Floor: case HloOp::Ceil: case HloOp::RoundNearestEven:
                return t.lanes == 4 && !t.sse41;
            default:
                return true;
        }
    }
    // registers the op itself needs from its result register up (operands included)
    int opTemps(const Node& n) const {
        if (isCall(n)) return n.numOperands;
        switch (n.op) {
            case HloOp::Select: case HloOp::Sign: case HloOp::Exp: case HloOp::Tanh:
            case HloOp::Logistic: case HloOp::Erf: return 4;
            case HloOp::Log: return 5;
            case HloOp::And: case HloOp::Or: case HloOp::Xor: return 3;
            case HloOp::Sqrt: case HloOp::Floor: case HloOp::Ceil: case HloOp::RoundNearestEven: return 1;
            default: return 2;
        }
    }

    void constant(int r, uint32_t bits) { a.movImmEax(bits); a.movdP(r); a.broadcastLane0(r); }
    void zero(int r) { a.arithPs(0x57, r, r); }   // xorps r, r
    void cf(int r, float v) { uint32_t u; std::memcpy(&u, &v, 4); constant(r, u); }
    void ld(int r, int k) { a.movupsLoadSlot(r, vslot(k)); }
    void st(int r, int k) { a.movupsStoreSlot(r, vslot(k)); }
    // dst = mask ? x : y  (mask, x, y in registers; mask and y are overwritten)
    void blend(int dst, int mask, int x, int y) {
        a.arithPs(0x54, x, mask);    // x & mask
        a.arithPs(0x55, mask, y);    // ~mask & y
        a.arithPs(0x56, mask, x);
        if (dst != mask) a.movapsP(dst, mask);
    }

    // The packed forms of detail::vexp / vtanh / vlog (hlo_evaluator.cpp), line for line.
    // A holds x on entry and the result on exit; B, C, D (and E for log) are scratch.
    void emitExp(int A, int B, int C, int D) {
        st(A, kSlotX);
        cf(B, -104.0f); a.arithPs(0x5F, A, B);           // xc = x > -104 ? x : -104
        cf(B, 88.8f);   a.arithPs(0x5D, A, B);           // xc < 88.8 ? xc : 88.8
        cf(B, 1.44269504088896341f); a.arithPs(0x59, B, A);
        a.cvtps2dq(B, B);                                // ni
        st(B, kSlotN);
        a.cvtdq2ps(B);                                   // n
        cf(C, 0.693359375f); a.arithPs(0x59, C, B); a.arithPs(0x5C, A, C);
        cf(C, -2.12194440e-4f); a.arithPs(0x59, C, B); a.arithPs(0x5C, A, C);   // A = r
        static const float P[] = {1.3981999507e-3f, 8.3334519073e-3f, 4.1665795894e-2f,
                                  1.6666665459e-1f, 5.0000001201e-1f};
        cf(B, 1.9875691500e-4f);
        for (float c : P) { a.arithPs(0x59, B, A); cf(C, c); a.arithPs(0x58, B, C); }
        a.movapsP(C, A); a.arithPs(0x59, C, A);          // r * r
        a.arithPs(0x59, B, C); a.arithPs(0x58, B, A);    // p * r² + r
        cf(C, 1.0f); a.arithPs(0x58, B, C);              // y
        ld(A, kSlotN);                                   // ni
        a.movapsP(C, A); a.shiftImm(4, C, 1);            // n1 = ni >> 1
        a.intOp(0xFA, A, C);                             // n2 = ni - n1
        constant(D, 127u);
        a.intOp(0xFE, C, D); a.shiftImm(6, C, 23); a.arithPs(0x59, B, C);   // y * 2^n1
        a.intOp(0xFE, A, D); a.shiftImm(6, A, 23); a.arithPs(0x59, B, A);   // * 2^n2
        ld(A, kSlotX);                                   // x != x ? x + x : y
        a.movapsP(C, A); a.cmpps(C, A, 3);
        a.movapsP(D, A); a.arithPs(0x58, D, A);
        blend(A, C, D, B);
    }
    void emitTanh(int A, int B, int C, int D) {
        st(A, kSlotT);
        a.movapsP(B, A); a.arithPs(0x59, B, A);          // z
        static const float P[] = {2.06390887954e-2f, -5.37397155531e-2f, 1.33314422036e-1f,
                                  -3.33332819422e-1f};
        cf(C, -5.70498872745e-3f);
        for (float c : P) { a.arithPs(0x59, C, B); cf(D, c); a.arithPs(0x58, C, D); }
        a.movapsP(D, A); a.arithPs(0x59, D, B); a.arithPs(0x59, D, C); a.arithPs(0x58, D, A);
        st(D, kSlotU);                                   // small = x * z * p + x
        constant(B, 0x7FFFFFFFu); a.arithPs(0x54, A, B); // ax
        st(A, kSlotV);
        a.arithPs(0x58, A, A);
        emitExp(A, B, C, D);                             // e = exp(ax + ax)
        cf(B, 1.0f); a.arithPs(0x58, A, B);              // e + 1
        cf(C, 2.0f); a.arithPs(0x5E, C, A);              // 2 / (e + 1)
        a.movapsP(A, B); a.arithPs(0x5C, A, C);          // big = 1 - ...
        ld(B, kSlotV); cf(C, 0.625f); a.cmpps(B, C, 1);  // ax < 0.625
        ld(C, kSlotU);
        blend(A, B, C, A);
        ld(B, kSlotT); constant(C, 0x80000000u); a.arithPs(0x54, B, C); a.arithPs(0x56, A, B);   // | sign(x)
    }
    void emitLog(int A, int B, int C, int D, int E) {
        st(A, kSlotT);
        a.movapsP(B, A); cf(C, 1.17549435e-38f); a.cmpps(B, C, 1);        // sub = x < FLT_MIN
        cf(C, 8388608.0f); a.arithPs(0x59, C, A);
        a.movapsP(D, B); a.arithPs(0x55, D, A);                            // ~sub & x
        a.arithPs(0x54, C, B); a.arithPs(0x56, C, D);                      // xs
        constant(D, 23u); a.arithPs(0x54, D, B); constant(B, 126u); a.intOp(0xFE, D, B);   // 126 or 149
        a.movapsP(B, C); a.shiftImm(2, B, 23); a.intOp(0xFA, B, D);        // e
        constant(D, 0x007FFFFFu); a.arithPs(0x54, C, D);
        constant(D, 0x3F000000u); a.arithPs(0x56, C, D);                   // m
        a.movapsP(A, C); cf(D, 0.707106781186547524f); a.cmpps(A, D, 1);   // lo
        a.intOp(0xFE, B, A);                                               // e - 1 where lo
        a.movapsP(D, C); a.arithPs(0x54, D, A); a.arithPs(0x58, C, D);     // m + (lo ? m : 0)
        cf(D, 1.0f); a.arithPs(0x5C, C, D);                                // - 1
        a.cvtdq2ps(B);                                                     // fe
        a.movapsP(A, C); a.arithPs(0x59, A, C);                            // z
        static const float P[] = {-1.1514610310e-1f, 1.1676998740e-1f, -1.2420140846e-1f,
                                  1.4249322787e-1f, -1.6668057665e-1f, 2.0000714765e-1f,
                                  -2.4999993993e-1f, 3.3333331174e-1f};
        cf(D, 7.0376836292e-2f);
        for (float c : P) { a.arithPs(0x59, D, C); cf(E, c); a.arithPs(0x58, D, E); }
        a.arithPs(0x59, D, C); a.arithPs(0x59, D, A);                      // y * m * z
        cf(E, -2.12194440e-4f); a.arithPs(0x59, E, B); a.arithPs(0x58, D, E);
        cf(E, 0.5f); a.arithPs(0x59, E, A); a.arithPs(0x5C, D, E);
        a.arithPs(0x58, C, D);                                             // r = m + y
        cf(E, 0.693359375f); a.arithPs(0x59, E, B); a.arithPs(0x58, C, E);
        // specials: !(x >= 0) → NaN, x == 0 → -inf, x == inf → inf
        ld(A, kSlotT);
        zero(B); a.cmpps(B, A, 6);                                         // !(0 <= x)
        zero(D); a.cmpps(D, A, 0);                                         // 0 == x
        constant(E, 0x7F800000u); a.cmpps(E, A, 0);                       // inf == x
        a.movapsP(A, B); a.arithPs(0x56, A, D); a.arithPs(0x56, A, E); a.arithPs(0x55, A, C);
        constant(C, 0x7FC00000u); a.arithPs(0x54, C, B); a.arithPs(0x56, A, C);
        constant(C, 0xFF800000u); a.arithPs(0x54, C, D); a.arithPs(0x56, A, C);
        constant(C, 0x7F800000u); a.arithPs(0x54, C, E); a.arithPs(0x56, A, C);
    }
    void emitErf(int A, int B, int C, int D) {
        st(A, kSlotT);                                   // x
        a.movapsP(B, A); a.arithPs(0x59, B, A);          // t
        static const float S[] = {-8.010193625184903e-4f, 5.188327685732524e-3f, -2.685381193529856e-2f,
                                  1.128358514861418e-1f, -3.761262582423300e-1f, 1.283791657267100e-1f};
        cf(C, 7.853861353153693e-5f);
        for (float c : S) { a.arithPs(0x59, C, B); cf(D, c); a.arithPs(0x58, C, D); }
        a.arithPs(0x59, C, A); a.arithPs(0x58, C, A);    // small = s * x + x
        st(C, kSlotU);
        constant(B, 0x7FFFFFFFu); a.arithPs(0x54, A, B); // ax
        cf(C, 1.375f); a.movapsP(B, A); a.arithPs(0x5C, B, C);   // u
        static const float M[] = {3.477964201e-04f, 1.554397400e-03f, -4.270379432e-03f, -1.413675956e-03f,
                                  2.216300555e-02f, -3.060657717e-02f, -3.050076589e-02f, 1.579377353e-01f,
                                  -2.342446893e-01f, 1.703597754e-01f, 9.481700659e-01f};
        cf(C, -2.894669306e-04f);
        for (float c : M) { a.arithPs(0x59, C, B); cf(D, c); a.arithPs(0x58, C, D); }
        st(C, kSlotW);                                   // m
        cf(C, 4.0f); a.arithPs(0x5D, C, A);              // 4 < ax ? 4 : ax
        cf(D, 2.0f); a.arithPs(0x5F, D, C);              // c = 2 > . ? 2 : .
        cf(B, 1.0f); a.arithPs(0x5E, B, D);              // q
        st(B, kSlotV);
        a.movapsP(A, D); a.arithPs(0x59, A, D);
        constant(B, 0x80000000u); a.arithPs(0x57, A, B); // -(c * c)
        emitExp(A, B, C, D);                             // z
        ld(B, kSlotV); a.arithPs(0x59, A, B);            // z * q
        a.movapsP(C, B); a.arithPs(0x59, C, B);          // y
        static const float R[] = {1.297719955372516e1f, -7.495518717768503e0f, 2.921019019210786e0f,
                                  -1.015265279202700e0f, 4.218463358204948e-1f, -2.820767439740514e-1f,
                                  5.641895067754075e-1f};
        cf(D, -1.047766399936249e1f);
        for (float c : R) { a.arithPs(0x59, D, C); cf(B, c); a.arithPs(0x58, D, B); }
        a.arithPs(0x59, A, D);
        cf(B, 1.0f); a.arithPs(0x5C, B, A);              // big = 1 - z * q * r
        ld(A, kSlotT); constant(C, 0x7FFFFFFFu); a.arithPs(0x54, A, C);   // ax
        a.movapsP(C, A); cf(D, 2.0f); a.cmpps(C, D, 1);  // ax < 2
        ld(D, kSlotW);
        blend(B, C, D, B);                               // v
        a.movapsP(C, A); cf(D, 0.75f); a.cmpps(C, D, 1); // ax < 0.75
        ld(D, kSlotU);
        blend(B, C, D, B);
        ld(A, kSlotT); constant(C, 0x80000000u); a.arithPs(0x54, C, A); a.arithPs(0x56, B, C);   // | sign(x)
        a.movapsP(C, A); a.cmpps(C, A, 3);               // x != x ? x + x : w
        a.movapsP(D, A); a.arithPs(0x58, D, A);
        blend(A, C, D, B);
    }
    void swap(int x, int y, int tmp) { a.movapsP(tmp, x); a.movapsP(x, y); a.movapsP(y, tmp); }

    // operands a → d, b → d+1 (the one needing more registers evaluated first)
    bool pair(int x, int y, int d) {
        if (need[(size_t)y] > need[(size_t)x]) {
            if (d + 2 >= kRegs) return fail("register pressure");
            if (!gen(y, d) || !gen(x, d + 1)) return false;
            swap(d, d + 1, d + 2);
            return true;
        }
        return gen(x, d) && gen(y, d + 1);
    }

    bool call(const Node& n, int d) {
        auto desc = std::make_unique<CallDesc>(CallDesc{n.op, t.lanes, n.numOperands == 2});
        const int bufOff = vslot(kBufSlot);
        for (int r = 0; r < d; ++r) a.movupsStoreSlot(r, vslot(r));
        a.movupsStoreSlot(d, bufOff);
        if (n.numOperands == 2) a.movupsStoreSlot(d + 1, bufOff - 4 * t.lanes);   // buf[lanes..]
        a.storeR32Slot(6, kOffIdx);                                                // esi
        if (t.lanes == 8) a.vzeroupper();
        if (t.win64) { a.leaSlot(1, bufOff); a.movabsReg(2, (uint64_t)(uintptr_t)desc.get()); }
        else         { a.leaSlot(7, bufOff); a.movabsReg(6, (uint64_t)(uintptr_t)desc.get()); }
#if defined(_WIN32)
        void* fn = reinterpret_cast<void*>(&callback);
#else
        void* fn = t.win64 ? reinterpret_cast<void*>(&callbackMs) : reinterpret_cast<void*>(&callback);
#endif
        a.movabsRax((uint64_t)(uintptr_t)fn);
        a.callRax();
        a.loadR64Slot(7, kOffCtx);
        a.loadR32Slot(6, kOffIdx);
        a.movupsLoadSlot(d, bufOff);
        for (int r = 0; r < d; ++r) a.movupsLoadSlot(r, vslot(r));
        kernel.descs.push_back(std::move(desc));
        return true;
    }

    bool gen(int id, int d) {
        const Node& n = nodes[(size_t)id];
        if (d >= kRegs) return fail("register pressure");
        if (n.isInput) {
            a.movArg32(0, 1 + n.input);   // rax = ctx[1 + input]
            if (n.scalar) a.broadcastLoad(d, 0);
            else a.movupsLoadIdx(d, 0);   // [rax + rsi*4]
            return true;
        }
        if (sharedSlot[(size_t)id] >= 0 && done[(size_t)id]) {
            a.movupsLoadSlot(d, vslot(sharedSlot[(size_t)id]));
            return true;
        }
        if (d + opTemps(n) > kRegs) return fail("register pressure");
        const int x = n.operands[0], y = n.operands[1];
        bool ok = true;
        if (isCall(n)) {
            ok = (n.numOperands == 2 ? pair(x, y, d) : gen(x, d)) && call(n, d);
        } else {
            switch (n.op) {
                case HloOp::Add: case HloOp::Subtract: case HloOp::Multiply: case HloOp::Divide:
                case HloOp::Maximum: case HloOp::Minimum: {
                    static const uint8_t opc[] = {0x58, 0x5C, 0x59, 0x5E, 0x5F, 0x5D};
                    const int k = n.op == HloOp::Add ? 0 : n.op == HloOp::Subtract ? 1 : n.op == HloOp::Multiply ? 2
                                : n.op == HloOp::Divide ? 3 : n.op == HloOp::Maximum ? 4 : 5;
                    // maxps d, s = d > s ? d : s  (and minps d < s ? d : s): C's a > b ? a : b
                    ok = pair(x, y, d);
                    if (ok) a.arithPs(opc[k], d, d + 1);
                    break;
                }
                case HloOp::Compare: {
                    ok = pair(x, y, d);
                    if (!ok) break;
                    switch (n.dir) {   // ordered predicates except NE (true on NaN), as in C
                        case Cmp::EQ: a.cmpps(d, d + 1, 0); break;
                        case Cmp::NE: a.cmpps(d, d + 1, 4); break;
                        case Cmp::LT: a.cmpps(d, d + 1, 1); break;
                        case Cmp::LE: a.cmpps(d, d + 1, 2); break;
                        case Cmp::GT: a.cmpps(d + 1, d, 1); a.movapsP(d, d + 1); break;   // b < a
                        case Cmp::GE: a.cmpps(d + 1, d, 2); a.movapsP(d, d + 1); break;   // b <= a
                    }
                    constant(d + 1, 0x3F800000u);   // mask & 1.0f
                    a.arithPs(0x54, d, d + 1);
                    break;
                }
                case HloOp::Select: {   // a != 0 ? b : c
                    ok = gen(x, d) && gen(y, d + 1) && gen(n.operands[2], d + 2);
                    if (!ok) break;
                    zero(d + 3);
                    a.cmpps(d, d + 3, 4);         // mask = a != 0 (NaN selects b, -0 selects c)
                    a.arithPs(0x54, d + 1, d);    // b & mask
                    a.arithPs(0x55, d, d + 2);    // ~mask & c
                    a.arithPs(0x56, d, d + 1);
                    break;
                }
                case HloOp::And: case HloOp::Or: case HloOp::Xor: {
                    ok = pair(x, y, d);
                    if (!ok) break;
                    zero(d + 2);
                    a.cmpps(d, d + 2, 4);
                    a.cmpps(d + 1, d + 2, 4);
                    a.arithPs(n.op == HloOp::And ? 0x54 : n.op == HloOp::Or ? 0x56 : 0x57, d, d + 1);
                    constant(d + 1, 0x3F800000u);
                    a.arithPs(0x54, d, d + 1);
                    break;
                }
                case HloOp::Not: {   // a != 0 ? 0 : 1  ==  (a == 0) & 1 (NaN → 0)
                    ok = gen(x, d);
                    if (!ok) break;
                    zero(d + 1);
                    a.cmpps(d, d + 1, 0);
                    constant(d + 1, 0x3F800000u);
                    a.arithPs(0x54, d, d + 1);
                    break;
                }
                case HloOp::Negate:
                    ok = gen(x, d);
                    if (ok) { constant(d + 1, 0x80000000u); a.arithPs(0x57, d, d + 1); }
                    break;
                case HloOp::Abs:
                    ok = gen(x, d);
                    if (ok) { constant(d + 1, 0x7FFFFFFFu); a.arithPs(0x54, d, d + 1); }
                    break;
                case HloOp::Sqrt:
                    ok = gen(x, d);
                    if (ok) a.arithPs(0x51, d, d);
                    break;
                case HloOp::Rsqrt:   // 1.0f / sqrtf(a): two correctly rounded steps
                    ok = gen(x, d);
                    if (ok) {
                        a.arithPs(0x51, d, d);
                        constant(d + 1, 0x3F800000u);
                        a.arithPs(0x5E, d + 1, d);
                        a.movapsP(d, d + 1);
                    }
                    break;
                case HloOp::Sign: {   // (a > 0) - (a < 0) as a float: 1, -1, or +0 (NaN, ±0)
                    ok = gen(x, d);
                    if (!ok) break;
                    zero(d + 1);
                    a.movapsP(d + 2, d + 1);
                    a.cmpps(d + 2, d, 1);         // 0 < a
                    a.cmpps(d, d + 1, 1);         // a < 0
                    constant(d + 1, 0x3F800000u);
                    a.arithPs(0x54, d + 2, d + 1);
                    a.arithPs(0x54, d, d + 1);
                    a.arithPs(0x5C, d + 2, d);
                    a.movapsP(d, d + 2);
                    break;
                }
                case HloOp::IsFinite:   // |a| < inf (NaN → 0)
                    ok = gen(x, d);
                    if (!ok) break;
                    constant(d + 1, 0x7FFFFFFFu);
                    a.arithPs(0x54, d, d + 1);
                    constant(d + 1, 0x7F800000u);
                    a.cmpps(d, d + 1, 1);
                    constant(d + 1, 0x3F800000u);
                    a.arithPs(0x54, d, d + 1);
                    break;
                case HloOp::Exp:
                    ok = gen(x, d);
                    if (ok) emitExp(d, d + 1, d + 2, d + 3);
                    break;
                case HloOp::Tanh:
                    ok = gen(x, d);
                    if (ok) emitTanh(d, d + 1, d + 2, d + 3);
                    break;
                case HloOp::Log:
                    ok = gen(x, d);
                    if (ok) emitLog(d, d + 1, d + 2, d + 3, d + 4);
                    break;
                case HloOp::Erf:
                    ok = gen(x, d);
                    if (ok) emitErf(d, d + 1, d + 2, d + 3);
                    break;
                case HloOp::Logistic:   // 1 / (1 + exp(-a))
                    ok = gen(x, d);
                    if (ok) {
                        constant(d + 1, 0x80000000u); a.arithPs(0x57, d, d + 1);
                        emitExp(d, d + 1, d + 2, d + 3);
                        cf(d + 1, 1.0f); a.arithPs(0x58, d + 1, d);
                        cf(d, 1.0f); a.arithPs(0x5E, d, d + 1);
                    }
                    break;
                case HloOp::Floor: case HloOp::Ceil: case HloOp::RoundNearestEven:
                    ok = gen(x, d);
                    if (ok) a.roundPs(d, d, n.op == HloOp::Floor ? 9 : n.op == HloOp::Ceil ? 10 : 12);
                    break;
                default:
                    return fail("unsupported op");
            }
        }
        if (!ok) return false;
        if (sharedSlot[(size_t)id] >= 0) {
            a.movupsStoreSlot(d, vslot(sharedSlot[(size_t)id]));
            done[(size_t)id] = 1;
        }
        return true;
    }

    bool compile(int numInputs) {
        const size_t N = nodes.size();
        if (N == 0) return fail("empty expression");
        if (numInputs > kMaxInputs) return fail("too many inputs");
        if (!analyze(nodes, numInputs, uses, need, err, [&](const Node& n) { return opTemps(n); })) return false;
        sharedSlot.assign(N, -1);
        done.assign(N, 0);
        for (size_t i = 0; i < N; ++i) {
            if (nodes[i].isInput || uses[i] < 2) continue;
            if (nextShared > kMaxSlot) return fail("too many shared values");
            sharedSlot[i] = nextShared++;
        }
        // prologue (the Win64 frame shape on both ABIs)
        if (t.win64) a.win64Prologue();
        else {
            a.u8(0x57); a.u8(0x56);       // push rdi; push rsi
            a.subRspImm(kWinFrame);
            a.prologEnd = a.code.size();
        }
        a.movEsiEsi();
        a.storeR32Slot(1, kOffEnd);     // ecx = end index
        a.storeR64Slot(7, kOffCtx);     // rdi = ctx
        const size_t top = a.code.size();
        a.cmpEsiSlot(kOffEnd);
        const size_t exitJump = a.jgePlaceholder();
        if (!gen((int)N - 1, 0)) return false;
        a.movArg32(0, 0);               // rax = out
        a.movupsStoreIdx(0, 0);         // [rax + rsi*4] = reg 0
        a.addEsiImm8((int8_t)t.lanes);
        a.jmpBackTo(top);
        a.patchHere(exitJump);
        if (t.lanes == 8) a.vzeroupper();
        a.addRspImm(kWinFrame);
        a.u8(0x5E); a.u8(0x5F); a.u8(0xC3);   // pop rsi; pop rdi; ret
        return true;
    }
};

}  // namespace

Target hostTarget() {
    static const Target t = [] {
        Target r;
        r.lanes = vgre::cpu::supports("avx2") ? 8 : 4;   // AVX2 implies OS-enabled ymm state here
        r.sse41 = vgre::cpu::supports("sse4.1");
#if defined(_WIN32)
        r.win64 = true;
#endif
        return r;
    }();
    return t;
}

std::shared_ptr<const Kernel> compile(const std::vector<Node>& nodes, int numInputs,
                                      const Target& target, std::string* why) {
    auto setWhy = [&](const std::string& s) { if (why) *why = s; };
    if (target.neon) { setWhy("NEON code needs an AArch64 host"); return nullptr; }
    if (target.lanes != 4 && target.lanes != 8) { setWhy("unsupported lane count"); return nullptr; }
#if defined(_WIN32)
    if (!target.win64) { setWhy("System V code cannot run on Windows"); return nullptr; }
#endif
    auto k = std::make_shared<JitKernel>();
    k->lanes_ = target.lanes;
    k->win64 = target.win64;
    k->scalarInput.assign((size_t)numInputs, 0);
    for (const Node& n : nodes)
        if (n.isInput && n.input >= 0 && n.input < numInputs && n.scalar) k->scalarInput[(size_t)n.input] = 1;
    Compiler c(nodes, target, *k);
    if (!c.compile(numInputs)) { setWhy(c.err); return nullptr; }
    if (!k->buf.create(c.a.code, target.win64, c.a.prologEnd)) { setWhy("could not map executable memory"); return nullptr; }
    k->bytes = c.a.code.size();
    return k;
}

bool x64EncodingSelfTest(std::string& err) {
    struct Case { int lanes; void (*emit)(X64&); const char* hex; const char* text; };
    static const Case cases[] = {
        {4, [](X64& a) { a.roundPs(3, 5, 9); }, "660F3A08DD09", "roundps xmm3, xmm5, 9"},
        {8, [](X64& a) { a.roundPs(3, 5, 10); }, "C4E37D08DD0A", "vroundps ymm3, ymm5, 10"},
        {4, [](X64& a) { a.leaSlot(7, 288); }, "488DBC2488030000", "lea rdi, [rsp+904]"},
        {4, [](X64& a) { a.leaSlot(1, 1168); }, "488D4C2418", "lea rcx, [rsp+24]"},
        {4, [](X64& a) { a.movabsReg(6, 0x1122334455667788ull); }, "48BE8877665544332211", "movabs rsi, 0x1122334455667788"},
        {4, [](X64& a) { a.movabsReg(2, 0x1122334455667788ull); }, "48BA8877665544332211", "movabs rdx, 0x1122334455667788"},
        {4, [](X64& a) { a.storeR64Slot(7, 8); }, "4889BC24A0040000", "mov [rsp+1184], rdi"},
        {4, [](X64& a) { a.loadR64Slot(7, 8); }, "488BBC24A0040000", "mov rdi, [rsp+1184]"},
        {4, [](X64& a) { a.storeR32Slot(6, 24); }, "89B42490040000", "mov [rsp+1168], esi"},
        {4, [](X64& a) { a.loadR32Slot(6, 24); }, "8BB42490040000", "mov esi, [rsp+1168]"},
        {4, [](X64& a) { a.movArg32(0, 25); }, "488B87C8000000", "mov rax, [rdi+200]"},
        {4, [](X64& a) { a.cvtps2dq(3, 5); }, "660F5BDD", "cvtps2dq xmm3, xmm5"},
        {8, [](X64& a) { a.cvtps2dq(3, 5); }, "C5FD5BDD", "vcvtps2dq ymm3, ymm5"},
    };
    for (const Case& c : cases) {
        X64 a;
        a.pw = c.lanes;
        a.vshift = kWinFrame;
        c.emit(a);
        std::string got;
        for (uint8_t b : a.code) {
            static const char* hx = "0123456789ABCDEF";
            got += hx[b >> 4];
            got += hx[b & 15];
        }
        if (got != c.hex) { err = std::string(c.text) + ": emitted " + got + ", expected " + c.hex; return false; }
    }
    return true;
}

#elif defined(VGRE_FUSION_JIT_A64)

namespace {

// AArch64: the same expression compiler over NEON (four lanes). The generated function
// has the same signature; AAPCS64 passes ctx in x0, i0 in w1, i1 in w3.
//
//   prologue   stp x29, x30 / x19, x20 / x21 (callee-saved: they survive callbacks),
//              sub sp, kA64Frame; x19 = ctx, w20 = element index, w21 = end.
//   loop       the expression is evaluated into v16..v31 as a register stack (the
//              x86-64 compiler's allocation, with six registers, so the same
//              expressions compile); v0..v7 hold the math routines' intermediate
//              values (never live across a call); a shared value is kept in a frame
//              slot after its first evaluation.
//   callbacks  the register stack is spilled, the operand vector(s) stored to the
//              frame's buffer, and callback(buf, desc) is called through x16.
//
// Every instruction is the lane-wise twin of the scalar C++ (fmax / fmin are not used:
// C's a > b ? a : b is a compare and a bit select, so NaN operands select as in C).
constexpr int kA64Base = 16;                          // register stack: v16 + r
constexpr int kA64Buf = 0, kA64Spill = 32, kA64Shared = 32 + 16 * kRegs;
constexpr int kA64MaxShared = 64;
constexpr int kA64Frame = kA64Shared + 16 * kA64MaxShared;   // 1152: a multiple of 16, < 4096
// the math routines' fixed registers
constexpr int kVX = 0, kVN = 1, kVT = 2, kVU = 3, kVV = 4, kVW = 5, kVQ = 6, kVM = 7;

class A64Kernel final : public Kernel {
public:
    void* mem = nullptr;
    size_t mapped = 0, bytes = 0;
    std::vector<uint8_t> scalarInput;
    std::vector<std::unique_ptr<CallDesc>> descs;
    ~A64Kernel() override { if (mem) munmap(mem, mapped); }

    bool install(const std::vector<uint32_t>& words) {
        bytes = words.size() * 4;
        const size_t page = (size_t)sysconf(_SC_PAGESIZE);
        mapped = (bytes + page - 1) / page * page;
#if defined(__APPLE__)
        mem = mmap(nullptr, mapped, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_ANON | MAP_JIT, -1, 0);
        if (mem == MAP_FAILED) { mem = nullptr; return false; }
        pthread_jit_write_protect_np(0);
        std::memcpy(mem, words.data(), bytes);
        pthread_jit_write_protect_np(1);
        sys_icache_invalidate(mem, bytes);
#else
        mem = mmap(nullptr, mapped, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (mem == MAP_FAILED) { mem = nullptr; return false; }
        std::memcpy(mem, words.data(), bytes);
        if (mprotect(mem, mapped, PROT_READ | PROT_EXEC) != 0) { munmap(mem, mapped); mem = nullptr; return false; }
        __builtin___clear_cache(static_cast<char*>(mem), static_cast<char*>(mem) + bytes);
#endif
        return true;
    }
    void run(const float* const* inputs, float* out, int64_t n) const override {
        const size_t K = scalarInput.size();
        std::vector<const float*> heapCtx;
        const float* stackCtx[17];
        const float** ctx = stackCtx;
        if (K + 1 > 17) { heapCtx.resize(K + 1); ctx = heapCtx.data(); }
        constexpr int64_t kStep = int64_t(1) << 30;
        using Fn = void (*)(const float* const*, uint32_t, uint32_t, uint32_t);
        for (int64_t at = 0; at < n; at += kStep) {
            const uint32_t len = (uint32_t)std::min(kStep, n - at);
            ctx[0] = out + at;
            for (size_t k = 0; k < K; ++k) ctx[k + 1] = scalarInput[k] ? inputs[k] : inputs[k] + at;
            reinterpret_cast<Fn>(mem)(ctx, 0, 0, len);
        }
    }
    int lanes() const override { return 4; }
    size_t codeBytes() const override { return bytes; }
};

struct A64Compiler {
    const std::vector<Node>& nodes;
    A64Kernel& kernel;
    std::vector<uint32_t> w;
    std::string err;
    std::vector<int> uses, need, sharedSlot;
    std::vector<uint8_t> done;
    int nextShared = 0;

    A64Compiler(const std::vector<Node>& n, A64Kernel& k) : nodes(n), kernel(k) {}
    bool fail(const std::string& why) { if (err.empty()) err = why; return false; }
    void o(uint32_t word) { w.push_back(word); }
    static int V(int r) { return kA64Base + r; }

    // three-register and two-register vector ops (physical register numbers)
    void op3(uint32_t base, int d, int n, int m) { o(a64::rrr(base, d, n, m)); }
    void op2(uint32_t base, int d, int n) { o(a64::rr(base, d, n)); }
    void fadd(int d, int n, int m) { op3(a64::kFadd, d, n, m); }
    void fsub(int d, int n, int m) { op3(a64::kFsub, d, n, m); }
    void fmul(int d, int n, int m) { op3(a64::kFmul, d, n, m); }
    void fdiv(int d, int n, int m) { op3(a64::kFdiv, d, n, m); }
    void fcmgt(int d, int n, int m) { op3(a64::kFcmgt, d, n, m); }   // n > m
    void andv(int d, int n, int m) { op3(a64::kAnd, d, n, m); }
    void orrv(int d, int n, int m) { op3(a64::kOrr, d, n, m); }
    void bsl(int d, int n, int m) { op3(a64::kBsl, d, n, m); }      // d = d ? n : m (bitwise)
    void mov(int d, int n) { if (d != n) op3(a64::kOrr, d, n, n); }
    void constant(int r, uint32_t bits) {
        o(a64::movzW(9, bits & 0xFFFF));
        if (bits >> 16) o(a64::movkW16(9, bits >> 16));
        o(a64::dup4s(r, 9));
    }
    void cf(int r, float v) { uint32_t u; std::memcpy(&u, &v, 4); constant(r, u); }
    void movX(int d, uint64_t v) {
        o(a64::movzX(d, (uint32_t)(v & 0xFFFF)));
        for (int hw = 1; hw < 4; ++hw)
            if ((v >> (16 * hw)) & 0xFFFF) o(a64::movkX(d, (uint32_t)((v >> (16 * hw)) & 0xFFFF), hw));
    }

    // The packed forms of detail::vexp / vtanh / vlog / verf (hlo_evaluator.cpp), line
    // for line. A holds x on entry and the result on exit; B, C, D (and E for log) are
    // scratch, like the x86-64 emitters, so the register stack's needs are the same.
    void emitExp(int A, int B, int C, int D) {
        mov(kVX, A);
        cf(B, -104.0f); fcmgt(C, A, B); bsl(C, A, B);    // xc = x > -104 ? x : -104
        cf(B, 88.8f); fcmgt(A, B, C); bsl(A, C, B);      // xc < 88.8 ? xc : 88.8
        cf(B, 1.44269504088896341f); fmul(B, B, A);
        op2(a64::kFcvtns, B, B);                         // ni (nearest, ties to even)
        mov(kVN, B);
        op2(a64::kScvtf, B, B);                          // n
        cf(C, 0.693359375f); fmul(C, C, B); fsub(A, A, C);
        cf(C, -2.12194440e-4f); fmul(C, C, B); fsub(A, A, C);   // A = r
        static const float P[] = {1.3981999507e-3f, 8.3334519073e-3f, 4.1665795894e-2f,
                                  1.6666665459e-1f, 5.0000001201e-1f};
        cf(B, 1.9875691500e-4f);
        for (float c : P) { fmul(B, B, A); cf(C, c); fadd(B, B, C); }
        fmul(C, A, A); fmul(B, B, C); fadd(B, B, A);     // p * r² + r
        cf(C, 1.0f); fadd(B, B, C);                      // y
        o(a64::sshr4s(C, kVN, 1));                       // n1 = ni >> 1
        op3(a64::kSub4s, A, kVN, C);                     // n2 = ni - n1
        constant(D, 127u);
        op3(a64::kAdd4s, C, C, D); o(a64::shl4s(C, C, 23)); fmul(B, B, C);   // y * 2^n1
        op3(a64::kAdd4s, A, A, D); o(a64::shl4s(A, A, 23)); fmul(B, B, A);   // * 2^n2
        op3(a64::kFcmeq, C, kVX, kVX);                   // x != x ? x + x : y
        fadd(D, kVX, kVX);
        bsl(C, B, D);
        mov(A, C);
    }
    void emitTanh(int A, int B, int C, int D) {
        mov(kVT, A);
        fmul(B, A, A);                                   // z
        static const float P[] = {2.06390887954e-2f, -5.37397155531e-2f, 1.33314422036e-1f,
                                  -3.33332819422e-1f};
        cf(C, -5.70498872745e-3f);
        for (float c : P) { fmul(C, C, B); cf(D, c); fadd(C, C, D); }
        fmul(D, A, B); fmul(D, D, C); fadd(D, D, A);     // small = x * z * p + x
        mov(kVU, D);
        constant(B, 0x7FFFFFFFu); andv(A, A, B);         // ax
        mov(kVV, A);
        fadd(A, A, A);
        emitExp(A, B, C, D);                             // e = exp(ax + ax)
        cf(B, 1.0f); fadd(A, A, B);                      // e + 1
        cf(C, 2.0f); fdiv(C, C, A);                      // 2 / (e + 1)
        fsub(A, B, C);                                   // big = 1 - ...
        cf(C, 0.625f); fcmgt(C, C, kVV);                 // ax < 0.625
        bsl(C, kVU, A);
        constant(B, 0x80000000u); andv(B, B, kVT); orrv(A, C, B);   // | sign(x)
    }
    void emitLog(int A, int B, int C, int D, int E) {
        mov(kVT, A);
        cf(B, 1.17549435e-38f); fcmgt(B, B, A);          // sub = x < FLT_MIN
        cf(C, 8388608.0f); fmul(C, C, A);
        mov(D, B); bsl(D, C, A);                         // xs
        o(a64::ushr4s(C, D, 23));
        constant(E, 23u); andv(E, E, B); constant(A, 126u); op3(a64::kAdd4s, E, E, A);   // 126 or 149
        op3(a64::kSub4s, C, C, E);                       // e
        constant(E, 0x007FFFFFu); andv(D, D, E);
        constant(E, 0x3F000000u); orrv(D, D, E);         // m
        cf(E, 0.707106781186547524f); fcmgt(A, E, D);    // lo
        op3(a64::kAdd4s, C, C, A);                       // e - 1 where lo
        andv(E, D, A); fadd(D, D, E);                    // m + (lo ? m : 0)
        cf(E, 1.0f); fsub(D, D, E);                      // - 1
        op2(a64::kScvtf, C, C);                          // fe
        fmul(A, D, D);                                   // z
        static const float P[] = {-1.1514610310e-1f, 1.1676998740e-1f, -1.2420140846e-1f,
                                  1.4249322787e-1f, -1.6668057665e-1f, 2.0000714765e-1f,
                                  -2.4999993993e-1f, 3.3333331174e-1f};
        cf(B, 7.0376836292e-2f);
        for (float c : P) { fmul(B, B, D); cf(E, c); fadd(B, B, E); }
        fmul(B, B, D); fmul(B, B, A);                    // y * m * z
        cf(E, -2.12194440e-4f); fmul(E, E, C); fadd(B, B, E);
        cf(E, 0.5f); fmul(E, E, A); fsub(B, B, E);
        fadd(D, D, B);                                   // r = m + y
        cf(E, 0.693359375f); fmul(E, E, C); fadd(D, D, E);
        // specials: !(x >= 0) → NaN, x == 0 → -inf, x == inf → inf
        op2(a64::kFcmgez, B, kVT); op2(a64::kMvn, B, B);
        op2(a64::kFcmeqz, C, kVT);
        constant(E, 0x7F800000u); op3(a64::kFcmeq, E, E, kVT);
        orrv(A, B, C); orrv(A, A, E); op3(a64::kBic, D, D, A);
        constant(A, 0x7FC00000u); andv(A, A, B); orrv(D, D, A);
        constant(A, 0xFF800000u); andv(A, A, C); orrv(D, D, A);
        constant(A, 0x7F800000u); andv(A, A, E); orrv(A, D, A);
    }
    void emitErf(int A, int B, int C, int D) {
        mov(kVT, A);                                     // x
        fmul(B, A, A);                                   // t
        static const float S[] = {-8.010193625184903e-4f, 5.188327685732524e-3f, -2.685381193529856e-2f,
                                  1.128358514861418e-1f, -3.761262582423300e-1f, 1.283791657267100e-1f};
        cf(C, 7.853861353153693e-5f);
        for (float c : S) { fmul(C, C, B); cf(D, c); fadd(C, C, D); }
        fmul(C, C, A); fadd(C, C, A);                    // small = s * x + x
        mov(kVU, C);
        constant(B, 0x7FFFFFFFu); andv(A, A, B);         // ax
        mov(kVV, A);
        cf(C, 1.375f); fsub(B, A, C);                    // u
        static const float M[] = {3.477964201e-04f, 1.554397400e-03f, -4.270379432e-03f, -1.413675956e-03f,
                                  2.216300555e-02f, -3.060657717e-02f, -3.050076589e-02f, 1.579377353e-01f,
                                  -2.342446893e-01f, 1.703597754e-01f, 9.481700659e-01f};
        cf(C, -2.894669306e-04f);
        for (float c : M) { fmul(C, C, B); cf(D, c); fadd(C, C, D); }
        mov(kVW, C);                                     // m
        cf(C, 4.0f); fcmgt(D, A, C); bsl(D, C, A);       // 4 < ax ? 4 : ax
        cf(C, 2.0f); fcmgt(B, C, D); bsl(B, C, D);       // c = 2 > . ? 2 : .
        cf(C, 1.0f); fdiv(C, C, B);                      // q
        mov(kVQ, C);
        fmul(A, B, B); op2(a64::kFneg, A, A);            // -(c * c)
        emitExp(A, B, C, D);                             // z
        fmul(A, A, kVQ);                                 // z * q
        fmul(C, kVQ, kVQ);                               // y
        static const float R[] = {1.297719955372516e1f, -7.495518717768503e0f, 2.921019019210786e0f,
                                  -1.015265279202700e0f, 4.218463358204948e-1f, -2.820767439740514e-1f,
                                  5.641895067754075e-1f};
        cf(D, -1.047766399936249e1f);
        for (float c : R) { fmul(D, D, C); cf(B, c); fadd(D, D, B); }
        fmul(A, A, D);
        cf(B, 1.0f); fsub(B, B, A);                      // big = 1 - z * q * r
        cf(C, 2.0f); fcmgt(C, C, kVV); bsl(C, kVW, B);   // v = ax < 2 ? m : big
        cf(D, 0.75f); fcmgt(D, D, kVV); bsl(D, kVU, C);  // ax < 0.75 ? small : v
        constant(B, 0x80000000u); andv(B, B, kVT); orrv(D, D, B);   // | sign(x)
        op3(a64::kFcmeq, C, kVT, kVT);                   // x != x ? x + x : w
        fadd(B, kVT, kVT);
        bsl(C, D, B);
        mov(A, C);
    }

    bool isCall(const Node& n) const {
        switch (n.op) {
            case HloOp::Add: case HloOp::Subtract: case HloOp::Multiply: case HloOp::Divide:
            case HloOp::Maximum: case HloOp::Minimum: case HloOp::Compare: case HloOp::Select:
            case HloOp::And: case HloOp::Or: case HloOp::Xor: case HloOp::Not:
            case HloOp::Negate: case HloOp::Abs: case HloOp::Sqrt: case HloOp::Rsqrt:
            case HloOp::Sign: case HloOp::IsFinite:
            case HloOp::Exp: case HloOp::Tanh: case HloOp::Log: case HloOp::Logistic: case HloOp::Erf:
            case HloOp::Floor: case HloOp::Ceil: case HloOp::RoundNearestEven: case HloOp::RoundNearestAfz:
                return false;
            default:
                return true;
        }
    }
    int opTemps(const Node& n) const {
        if (isCall(n)) return n.numOperands;
        switch (n.op) {
            case HloOp::Select: case HloOp::Sign: case HloOp::Exp: case HloOp::Tanh:
            case HloOp::Logistic: case HloOp::Erf: return 4;
            case HloOp::Log: return 5;
            case HloOp::And: case HloOp::Or: case HloOp::Xor: return 3;
            case HloOp::Sqrt: case HloOp::Floor: case HloOp::Ceil: case HloOp::RoundNearestEven:
            case HloOp::RoundNearestAfz: return 1;
            default: return 2;
        }
    }

    void swap(int x, int y) { mov(kVM, V(x)); mov(V(x), V(y)); mov(V(y), kVM); }
    bool pair(int x, int y, int d) {
        if (need[(size_t)y] > need[(size_t)x]) {
            if (d + 2 >= kRegs) return fail("register pressure");
            if (!gen(y, d) || !gen(x, d + 1)) return false;
            swap(d, d + 1);
            return true;
        }
        return gen(x, d) && gen(y, d + 1);
    }

    bool call(const Node& n, int d) {
        auto desc = std::make_unique<CallDesc>(CallDesc{n.op, 4, n.numOperands == 2});
        for (int r = 0; r < d; ++r) o(a64::strQ(V(r), 31, kA64Spill + 16 * r));
        o(a64::strQ(V(d), 31, kA64Buf));
        if (n.numOperands == 2) o(a64::strQ(V(d + 1), 31, kA64Buf + 16));   // buf[4..]
        o(a64::addXsp(0, kA64Buf));
        movX(1, (uint64_t)(uintptr_t)desc.get());
        movX(16, (uint64_t)(uintptr_t)reinterpret_cast<void*>(&callback));
        o(a64::kBlrX16);
        o(a64::ldrQ(V(d), 31, kA64Buf));
        for (int r = 0; r < d; ++r) o(a64::ldrQ(V(r), 31, kA64Spill + 16 * r));
        kernel.descs.push_back(std::move(desc));
        return true;
    }

    bool gen(int id, int d) {
        const Node& n = nodes[(size_t)id];
        if (d >= kRegs) return fail("register pressure");
        if (n.isInput) {
            o(a64::ldrX(9, 19, 8 * (1 + n.input)));   // x9 = ctx[1 + input]
            if (n.scalar) o(a64::ld1r4s(V(d), 9));
            else { o(a64::addXlsl2(10, 9, 20)); o(a64::ldrQ(V(d), 10, 0)); }
            return true;
        }
        if (sharedSlot[(size_t)id] >= 0 && done[(size_t)id]) {
            o(a64::ldrQ(V(d), 31, kA64Shared + 16 * sharedSlot[(size_t)id]));
            return true;
        }
        if (d + opTemps(n) > kRegs) return fail("register pressure");
        const int x = n.operands[0], y = n.operands[1];
        const int A = V(d), B = V(d + 1), C = V(d + 2), D = V(d + 3);
        bool ok = true;
        if (isCall(n)) {
            ok = (n.numOperands == 2 ? pair(x, y, d) : gen(x, d)) && call(n, d);
        } else {
            switch (n.op) {
                case HloOp::Add: case HloOp::Subtract: case HloOp::Multiply: case HloOp::Divide:
                    ok = pair(x, y, d);
                    if (ok) op3(n.op == HloOp::Add ? a64::kFadd : n.op == HloOp::Subtract ? a64::kFsub
                                : n.op == HloOp::Multiply ? a64::kFmul : a64::kFdiv, A, A, B);
                    break;
                case HloOp::Maximum: case HloOp::Minimum:   // a > b ? a : b, a < b ? a : b
                    ok = pair(x, y, d);
                    if (!ok) break;
                    if (n.op == HloOp::Maximum) fcmgt(kVM, A, B); else fcmgt(kVM, B, A);
                    bsl(kVM, A, B);
                    mov(A, kVM);
                    break;
                case HloOp::Compare: {
                    ok = pair(x, y, d);
                    if (!ok) break;
                    switch (n.dir) {   // ordered predicates except NE (true on NaN), as in C
                        case Cmp::EQ: op3(a64::kFcmeq, A, A, B); break;
                        case Cmp::NE: op3(a64::kFcmeq, A, A, B); op2(a64::kMvn, A, A); break;
                        case Cmp::LT: fcmgt(A, B, A); break;
                        case Cmp::LE: op3(a64::kFcmge, A, B, A); break;
                        case Cmp::GT: fcmgt(A, A, B); break;
                        case Cmp::GE: op3(a64::kFcmge, A, A, B); break;
                    }
                    constant(B, 0x3F800000u);   // mask & 1.0f
                    andv(A, A, B);
                    break;
                }
                case HloOp::Select:   // a != 0 ? b : c (NaN selects b, -0 selects c)
                    ok = gen(x, d) && gen(y, d + 1) && gen(n.operands[2], d + 2);
                    if (!ok) break;
                    op2(a64::kFcmeqz, D, A);
                    bsl(D, C, B);
                    mov(A, D);
                    break;
                case HloOp::And: case HloOp::Or: case HloOp::Xor:
                    ok = pair(x, y, d);
                    if (!ok) break;
                    op2(a64::kFcmeqz, A, A); op2(a64::kMvn, A, A);
                    op2(a64::kFcmeqz, B, B); op2(a64::kMvn, B, B);
                    op3(n.op == HloOp::And ? a64::kAnd : n.op == HloOp::Or ? a64::kOrr : a64::kEor, A, A, B);
                    constant(B, 0x3F800000u);
                    andv(A, A, B);
                    break;
                case HloOp::Not:   // (a == 0) & 1 (NaN → 0)
                    ok = gen(x, d);
                    if (!ok) break;
                    op2(a64::kFcmeqz, A, A);
                    constant(B, 0x3F800000u);
                    andv(A, A, B);
                    break;
                case HloOp::Negate: ok = gen(x, d); if (ok) op2(a64::kFneg, A, A); break;
                case HloOp::Abs: ok = gen(x, d); if (ok) op2(a64::kFabs, A, A); break;
                case HloOp::Sqrt: ok = gen(x, d); if (ok) op2(a64::kFsqrt, A, A); break;
                case HloOp::Rsqrt:   // 1.0f / sqrtf(a): two correctly rounded steps
                    ok = gen(x, d);
                    if (ok) { op2(a64::kFsqrt, A, A); cf(B, 1.0f); fdiv(A, B, A); }
                    break;
                case HloOp::Sign:   // (a > 0) - (a < 0) as a float: 1, -1, or +0 (NaN, ±0)
                    ok = gen(x, d);
                    if (!ok) break;
                    op2(a64::kFcmgtz, B, A);
                    op2(a64::kFcmltz, C, A);
                    constant(D, 0x3F800000u);
                    andv(B, B, D); andv(C, C, D);
                    fsub(A, B, C);
                    break;
                case HloOp::IsFinite:   // |a| < inf (NaN → 0)
                    ok = gen(x, d);
                    if (!ok) break;
                    op2(a64::kFabs, A, A);
                    constant(B, 0x7F800000u);
                    fcmgt(A, B, A);
                    constant(B, 0x3F800000u);
                    andv(A, A, B);
                    break;
                case HloOp::Exp: ok = gen(x, d); if (ok) emitExp(A, B, C, D); break;
                case HloOp::Tanh: ok = gen(x, d); if (ok) emitTanh(A, B, C, D); break;
                case HloOp::Log: ok = gen(x, d); if (ok) emitLog(A, B, C, D, V(d + 4)); break;
                case HloOp::Erf: ok = gen(x, d); if (ok) emitErf(A, B, C, D); break;
                case HloOp::Logistic:   // 1 / (1 + exp(-a))
                    ok = gen(x, d);
                    if (ok) {
                        op2(a64::kFneg, A, A);
                        emitExp(A, B, C, D);
                        cf(B, 1.0f); fadd(B, B, A);
                        cf(A, 1.0f); fdiv(A, A, B);
                    }
                    break;
                case HloOp::Floor: case HloOp::Ceil: case HloOp::RoundNearestEven: case HloOp::RoundNearestAfz:
                    ok = gen(x, d);
                    if (ok) op2(n.op == HloOp::Floor ? a64::kFrintm : n.op == HloOp::Ceil ? a64::kFrintp
                                : n.op == HloOp::RoundNearestEven ? a64::kFrintn : a64::kFrinta, A, A);
                    break;
                default:
                    return fail("unsupported op");
            }
        }
        if (!ok) return false;
        if (sharedSlot[(size_t)id] >= 0) {
            o(a64::strQ(A, 31, kA64Shared + 16 * sharedSlot[(size_t)id]));
            done[(size_t)id] = 1;
        }
        return true;
    }

    bool compile(int numInputs) {
        const size_t N = nodes.size();
        if (N == 0) return fail("empty expression");
        if (numInputs > kMaxInputs) return fail("too many inputs");
        if (!analyze(nodes, numInputs, uses, need, err, [&](const Node& n) { return opTemps(n); })) return false;
        sharedSlot.assign(N, -1);
        done.assign(N, 0);
        for (size_t i = 0; i < N; ++i) {
            if (nodes[i].isInput || uses[i] < 2) continue;
            if (nextShared >= kA64MaxShared) return fail("too many shared values");
            sharedSlot[i] = nextShared++;
        }
        o(a64::kStpFpLr48);                 // stp x29, x30, [sp, #-48]!
        o(a64::kMovFpSp);                   // mov x29, sp
        o(a64::kStpX19X20);                 // stp x19, x20, [sp, #16]
        o(a64::kStrX21);                    // str x21, [sp, #32]
        o(a64::subSp(kA64Frame));
        o(a64::movX(19, 0));
        o(a64::movW(20, 1));
        o(a64::movW(21, 3));
        const size_t top = w.size();
        o(a64::cmpW(20, 21));
        const size_t exitJump = w.size();
        o(0);                               // b.hs done (patched)
        if (!gen((int)N - 1, 0)) return false;
        o(a64::ldrX(9, 19, 0));             // x9 = out
        o(a64::addXlsl2(10, 9, 20));
        o(a64::strQ(V(0), 10, 0));
        o(a64::addWimm(20, 20, 4));
        o(a64::b((int)top - (int)w.size()));
        w[exitJump] = a64::bCond(2, (int)(w.size() - exitJump));   // HS
        o(a64::addSp(kA64Frame));
        o(a64::kLdrX21);
        o(a64::kLdpX19X20);
        o(a64::kLdpFpLr48);
        o(a64::kRet);
        return true;
    }
};

}  // namespace

Target hostTarget() {
    Target r;
    r.lanes = 4;
    r.sse41 = true;   // (frintm / frintp / frintn / frinta: always)
    r.neon = true;
    return r;
}

std::shared_ptr<const Kernel> compile(const std::vector<Node>& nodes, int numInputs,
                                      const Target& target, std::string* why) {
    auto setWhy = [&](const std::string& s) { if (why) *why = s; };
    if (!target.neon || target.lanes != 4) { setWhy("an AArch64 host runs 4-lane NEON code only"); return nullptr; }
    auto k = std::make_shared<A64Kernel>();
    k->scalarInput.assign((size_t)numInputs, 0);
    for (const Node& n : nodes)
        if (n.isInput && n.input >= 0 && n.input < numInputs && n.scalar) k->scalarInput[(size_t)n.input] = 1;
    A64Compiler c(nodes, *k);
    if (!c.compile(numInputs)) { setWhy(c.err); return nullptr; }
    if (!k->install(c.w)) { setWhy("could not map executable memory"); return nullptr; }
    return k;
}

#else  // neither x86-64 nor AArch64: the evaluator keeps its block program

Target hostTarget() { return Target{}; }
std::shared_ptr<const Kernel> compile(const std::vector<Node>&, int, const Target&, std::string* why) {
    if (why) *why = "fused-region native code: x86-64 and AArch64 hosts only";
    return nullptr;
}

#endif

bool encodingSelfTest(std::string& err) {
#if defined(VGRE_FUSION_JIT_X64)
    if (!x64EncodingSelfTest(err)) return false;
#endif
    // the AArch64 encoders, against llvm-mc --triple=aarch64 -show-encoding
    struct Case { uint32_t word, expected; const char* text; };
    using namespace a64;
    static const Case cases[] = {
        {rrr(kFadd, 17, 18, 19), 0x4E33D651u, "fadd v17.4s, v18.4s, v19.4s"},
        {rrr(kFsub, 17, 18, 19), 0x4EB3D651u, "fsub v17.4s, v18.4s, v19.4s"},
        {rrr(kFmul, 17, 18, 19), 0x6E33DE51u, "fmul v17.4s, v18.4s, v19.4s"},
        {rrr(kFdiv, 17, 18, 19), 0x6E33FE51u, "fdiv v17.4s, v18.4s, v19.4s"},
        {rrr(kFcmeq, 17, 18, 19), 0x4E33E651u, "fcmeq v17.4s, v18.4s, v19.4s"},
        {rrr(kFcmge, 17, 18, 19), 0x6E33E651u, "fcmge v17.4s, v18.4s, v19.4s"},
        {rrr(kFcmgt, 17, 18, 19), 0x6EB3E651u, "fcmgt v17.4s, v18.4s, v19.4s"},
        {rr(kFcmeqz, 17, 18), 0x4EA0DA51u, "fcmeq v17.4s, v18.4s, #0.0"},
        {rr(kFcmgtz, 17, 18), 0x4EA0CA51u, "fcmgt v17.4s, v18.4s, #0.0"},
        {rr(kFcmltz, 17, 18), 0x4EA0EA51u, "fcmlt v17.4s, v18.4s, #0.0"},
        {rr(kFcmgez, 17, 18), 0x6EA0CA51u, "fcmge v17.4s, v18.4s, #0.0"},
        {rr(kFabs, 17, 18), 0x4EA0FA51u, "fabs v17.4s, v18.4s"},
        {rr(kFneg, 17, 18), 0x6EA0FA51u, "fneg v17.4s, v18.4s"},
        {rr(kFsqrt, 17, 18), 0x6EA1FA51u, "fsqrt v17.4s, v18.4s"},
        {rr(kFrintm, 17, 18), 0x4E219A51u, "frintm v17.4s, v18.4s"},
        {rr(kFrintp, 17, 18), 0x4EA18A51u, "frintp v17.4s, v18.4s"},
        {rr(kFrintn, 17, 18), 0x4E218A51u, "frintn v17.4s, v18.4s"},
        {rr(kFrinta, 17, 18), 0x6E218A51u, "frinta v17.4s, v18.4s"},
        {rr(kFcvtns, 17, 18), 0x4E21AA51u, "fcvtns v17.4s, v18.4s"},
        {rr(kScvtf, 17, 18), 0x4E21DA51u, "scvtf v17.4s, v18.4s"},
        {rrr(kAnd, 17, 18, 19), 0x4E331E51u, "and v17.16b, v18.16b, v19.16b"},
        {rrr(kOrr, 17, 18, 19), 0x4EB31E51u, "orr v17.16b, v18.16b, v19.16b"},
        {rrr(kEor, 17, 18, 19), 0x6E331E51u, "eor v17.16b, v18.16b, v19.16b"},
        {rrr(kBic, 17, 18, 19), 0x4E731E51u, "bic v17.16b, v18.16b, v19.16b"},
        {rrr(kBsl, 17, 18, 19), 0x6E731E51u, "bsl v17.16b, v18.16b, v19.16b"},
        {rr(kMvn, 17, 18), 0x6E205A51u, "mvn v17.16b, v18.16b"},
        {rrr(kAdd4s, 17, 18, 19), 0x4EB38651u, "add v17.4s, v18.4s, v19.4s"},
        {rrr(kSub4s, 17, 18, 19), 0x6EB38651u, "sub v17.4s, v18.4s, v19.4s"},
        {sshr4s(17, 18, 1), 0x4F3F0651u, "sshr v17.4s, v18.4s, #1"},
        {ushr4s(17, 18, 23), 0x6F290651u, "ushr v17.4s, v18.4s, #23"},
        {shl4s(17, 18, 23), 0x4F375651u, "shl v17.4s, v18.4s, #23"},
        {dup4s(17, 9), 0x4E040D31u, "dup v17.4s, w9"},
        {ld1r4s(17, 9), 0x4D40C931u, "ld1r {v17.4s}, [x9]"},
        {ldrQ(17, 31, 48), 0x3DC00FF1u, "ldr q17, [sp, #48]"},
        {strQ(17, 31, 48), 0x3D800FF1u, "str q17, [sp, #48]"},
        {ldrQ(17, 10, 0), 0x3DC00151u, "ldr q17, [x10]"},
        {strQ(17, 10, 0), 0x3D800151u, "str q17, [x10]"},
        {ldrX(9, 19, 16), 0xF9400A69u, "ldr x9, [x19, #16]"},
        {addXlsl2(10, 9, 20), 0x8B14092Au, "add x10, x9, x20, lsl #2"},
        {addWimm(20, 20, 4), 0x11001294u, "add w20, w20, #4"},
        {cmpW(20, 21), 0x6B15029Fu, "cmp w20, w21"},
        {movzW(9, 0x1234), 0x52824689u, "movz w9, #0x1234"},
        {movkW16(9, 0x5678), 0x72AACF09u, "movk w9, #0x5678, lsl #16"},
        {movzX(1, 0x1234), 0xD2824681u, "movz x1, #0x1234"},
        {movkX(1, 0x5678, 1), 0xF2AACF01u, "movk x1, #0x5678, lsl #16"},
        {movkX(1, 0x9abc, 2), 0xF2D35781u, "movk x1, #0x9abc, lsl #32"},
        {movkX(1, 0xdef0, 3), 0xF2FBDE01u, "movk x1, #0xdef0, lsl #48"},
        {movX(19, 0), 0xAA0003F3u, "mov x19, x0"},
        {movW(20, 1), 0x2A0103F4u, "mov w20, w1"},
        {movW(21, 3), 0x2A0303F5u, "mov w21, w3"},
        {addXsp(0, 32), 0x910083E0u, "add x0, sp, #32"},
        {subSp(800), 0xD10C83FFu, "sub sp, sp, #800"},
        {addSp(800), 0x910C83FFu, "add sp, sp, #800"},
        {bCond(2, 16), 0x54000202u, "b.hs #64"},
        {b(-16), 0x17FFFFF0u, "b #-64"},
        {kStpFpLr48, 0xA9BD7BFDu, "stp x29, x30, [sp, #-48]!"},
        {kMovFpSp, 0x910003FDu, "mov x29, sp"},
        {kStpX19X20, 0xA90153F3u, "stp x19, x20, [sp, #16]"},
        {kStrX21, 0xF90013F5u, "str x21, [sp, #32]"},
        {kLdrX21, 0xF94013F5u, "ldr x21, [sp, #32]"},
        {kLdpX19X20, 0xA94153F3u, "ldp x19, x20, [sp, #16]"},
        {kLdpFpLr48, 0xA8C37BFDu, "ldp x29, x30, [sp], #48"},
        {kBlrX16, 0xD63F0200u, "blr x16"},
        {kRet, 0xD65F03C0u, "ret"},
    };
    for (const Case& c : cases) {
        if (c.word != c.expected) {
            char buf[64];
            std::snprintf(buf, sizeof buf, ": emitted %08X, expected %08X", c.word, c.expected);
            err = std::string(c.text) + buf;
            return false;
        }
    }
    return true;
}

namespace {
std::atomic<uint64_t> gRegionsRun{0}, gTiledRegionsRun{0};
}
uint64_t regionsRun() { return gRegionsRun.load(std::memory_order_relaxed); }
void noteRegionRun() { gRegionsRun.fetch_add(1, std::memory_order_relaxed); }
uint64_t tiledRegionsRun() { return gTiledRegionsRun.load(std::memory_order_relaxed); }
void noteTiledRegionRun() { gTiledRegionsRun.fetch_add(1, std::memory_order_relaxed); }

std::shared_ptr<const Kernel> compileCached(const std::vector<Node>& nodes, int numInputs) {
    const Target t = hostTarget();
    if (t.lanes == 0) return nullptr;
    std::string key;
    key.reserve(nodes.size() * 12 + 8);
    auto put = [&](int32_t v) { key.append(reinterpret_cast<const char*>(&v), sizeof v); };
    put(numInputs);
    for (const Node& n : nodes) {
        put(n.isInput ? -1 - n.input : (int32_t)n.op);
        put(n.isInput ? (int32_t)n.scalar : (int32_t)n.dir);
        put(n.numOperands);
        for (int k = 0; k < n.numOperands; ++k) put(n.operands[k]);
    }
    static std::mutex mu;
    static std::unordered_map<std::string, std::shared_ptr<const Kernel>> cache;
    std::lock_guard<std::mutex> lock(mu);
    auto it = cache.find(key);
    if (it != cache.end()) return it->second;
    if (cache.size() >= 1024) cache.clear();   // bounded: a pathological stream of distinct regions
    std::shared_ptr<const Kernel> k = compile(nodes, numInputs, t);
    cache.emplace(std::move(key), k);          // (a nullptr result is remembered too)
    return k;
}

}  // namespace fusion_jit
}  // namespace xla
}  // namespace vgre
