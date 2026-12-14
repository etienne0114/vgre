// Native execution tier — a from-scratch, LLVM-free x86-64 JIT for the
// elementwise kernel idiom. See include/vgre/compiler/frontend/native_kernel.h.
//
// Targets every x86-64 host: Linux and macOS (System V ABI) and Windows (Win64 ABI).
//
// The emitted function has signature `void fn(void* const* args, uint32_t x, uint32_t y)`.
// The body is written against one internal register convention — rdi = args (one
// pointer per kernel param, pointing at its value), esi = the flat x thread index,
// edx = the y index on entry — and float expression values live in xmm0
// (accumulator) / xmm1 (temp).
//
//   System V: those ARE the argument registers; spills go to the 128-byte red zone
//             below rsp, and a libm call reserves a 152-byte frame around itself.
//   Win64:    a prologue saves the callee-saved rdi/rsi, moves rcx/edx/r8d into
//             rdi/esi/edx and reserves a fixed 1192-byte frame (32-byte shadow space
//             + the spill area), so no memory below rsp is ever used and every libm
//             call already has an aligned frame with shadow space. The prologue is
//             described to the OS with RtlAddFunctionTable unwind data.
//
// Anything outside the subset returns nullptr → the caller falls back.

#include "vgre/compiler/frontend/native_kernel.h"

#include "vgre/compiler/frontend/parser.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#define VGRE_NATIVE_X64 1
#include "vgre/common/cpu_features.h"
#include "vgre/xla/thread_pool.h"
#include <cstdlib>
#if defined(_WIN32)
#include <windows.h>
#else
#include <sys/mman.h>
#endif
#endif

// ms_abi lets a System V host (Linux/macOS) execute the Win64-ABI code shape
// (VGRE_NATIVE_ABI=win64), so the Windows code path is differential-tested on
// every CI lane, not only on Windows. On Windows it is the default convention.
#if defined(_WIN32)
#define VGRE_MSABI
#else
#define VGRE_MSABI __attribute__((ms_abi))
#endif

namespace vgre {
namespace compiler {
namespace frontend {

#if defined(VGRE_NATIVE_X64)

namespace {

// Win64 frame: [rsp, rsp+32) shadow space for callees, [rsp+40, rsp+1192) the spill
// area. A System V spill offset `off` maps to [rsp + kWinFrame - off]: 1..128 are the
// scalar code's (the System V red zone), 129..1152 the vector loop's.
constexpr int32_t kWinFrame = 1192;
// System V: the vector loop reserves this much below the red zone (`sub rsp`) for its
// slots, which then sit at offsets 129..kVecFrame from the entry rsp.
constexpr int32_t kVecFrame = 1024;

// ── x86-64 byte emitter (only the instructions this JIT needs) ───────────────
// GPRs: rax=0, rcx=1, rdx=2 (all we scratch). xmm regs by number.
struct X64 {
    std::vector<uint8_t> code;
    bool win64 = false;   // emit the Win64 code shape (see the file header)
    size_t prologEnd = 0; // byte offset just past the Win64 prologue (unwind data)
    void u8(uint8_t b) { code.push_back(b); }
    void u32(uint32_t v) { for (int i = 0; i < 4; ++i) u8((uint8_t)(v >> (8 * i))); }

    // mov r64, [rdi + disp8]   (load the k-th arg pointer; disp = 8*k < 128)
    void movArg(int reg, int k) { u8(0x48); u8(0x8B); u8((uint8_t)(0x40 | (reg << 3) | 7)); u8((uint8_t)(8 * k)); }
    // mov r64, [r64]           (dereference)
    void deref(int reg) { u8(0x48); u8(0x8B); u8((uint8_t)((reg << 3) | reg)); }
    void movEsiEsi() { u8(0x89); u8(0xF6); }              // zero-extend esi into rsi
    void cmpEsiEax() { u8(0x39); u8(0xC6); }              // cmp esi, eax
    void cmpEcxEax() { u8(0x39); u8(0xC1); }              // cmp ecx, eax  (flags = ecx - eax)
    void cmpEaxEcx() { u8(0x39); u8(0xC8); }              // cmp eax, ecx  (flags = eax - ecx)
    void cmpEcxImm(int8_t v) { u8(0x83); u8(0xF9); u8((uint8_t)v); }   // cmp ecx, imm8
    size_t jgePlaceholder() { u8(0x0F); u8(0x8D); size_t at = code.size(); u32(0); return at; }  // jge rel32
    size_t jgPlaceholder()  { u8(0x0F); u8(0x8F); size_t at = code.size(); u32(0); return at; }  // jg  rel32
    size_t jePlaceholder()  { u8(0x0F); u8(0x84); size_t at = code.size(); u32(0); return at; }  // je  rel32
    size_t jmpPlaceholder() { u8(0xE9);            size_t at = code.size(); u32(0); return at; }  // jmp rel32 (forward)
    void patchHere(size_t at) { patchRel32(at, code.size()); }
    void jmpBackTo(size_t target) { u8(0xE9); size_t at = code.size(); u32(0); patchRel32(at, target); }  // jmp target
    size_t jnePlaceholder() { u8(0x0F); u8(0x85); size_t at = code.size(); u32(0); return at; }  // jne rel32
    void testEaxEax() { u8(0x85); u8(0xC0); }
    void movsxdRaxEax() { u8(0x48); u8(0x63); u8(0xC0); }   // rax = (int64)eax: a C `int` index may be negative             // test eax, eax
    void andEaxImm(uint32_t v) { u8(0x25); u32(v); }      // and eax, imm32
    void cdq() { u8(0x99); }                              // sign-extend eax into edx:eax
    void idivEcx() { u8(0xF7); u8(0xF9); }                // idiv ecx: eax=quotient, edx=remainder
    void movEaxEdx() { u8(0x89); u8(0xD0); }              // mov eax, edx
    // Function exit. Win64 tears down its frame with the canonical epilogue
    // (add rsp; pop; pop; ret) so the OS unwinder recognises it.
    void ret() {
        if (win64) {
            u8(0x48); u8(0x81); u8(0xC4); u32((uint32_t)kWinFrame);   // add rsp, kWinFrame
            u8(0x5E);                                                 // pop rsi
            u8(0x5F);                                                 // pop rdi
        }
        u8(0xC3);
    }
    // Win64 entry: save callee-saved rdi/rsi, move the Win64 argument registers into
    // the body's convention, reserve the fixed frame (keeps rsp 16-byte aligned).
    void win64Prologue() {
        u8(0x57);                                                     // push rdi
        u8(0x56);                                                     // push rsi
        u8(0x48); u8(0x81); u8(0xEC); u32((uint32_t)kWinFrame);       // sub rsp, kWinFrame
        prologEnd = code.size();
        u8(0x48); u8(0x89); u8(0xCF);                                 // mov rdi, rcx (args)
        u8(0x89); u8(0xD6);                                           // mov esi, edx (x)
        u8(0x44); u8(0x89); u8(0xC2);                                 // mov edx, r8d (y)
        u8(0x44); u8(0x89); u8(0xC9);                                 // mov ecx, r9d (x end)
    }
    // ModRM/SIB/disp for a spill slot `off` below the entry rsp: System V [rsp - off]
    // (red zone), or [rsp + vshift - off] while the vector loop has moved rsp down by
    // vshift; Win64 [rsp + kWinFrame - off] (inside the reserved frame).
    int vshift = 0;
    bool evexMem = false;   // an EVEX instruction's disp8 is scaled by the operand size: use disp32
    void slot(int reg, int off) {
        const int32_t d = win64 ? kWinFrame - off : vshift - off;
        if (d >= -128 && d <= 127 && !evexMem) { u8((uint8_t)(0x44 | (reg << 3))); u8(0x24); u8((uint8_t)(int8_t)d); }
        else { u8((uint8_t)(0x84 | (reg << 3))); u8(0x24); u32((uint32_t)d); }
    }
    void subRspImm(int32_t v) { u8(0x48); u8(0x81); u8(0xEC); u32((uint32_t)v); }   // sub rsp, imm32
    void addRspImm(int32_t v) { u8(0x48); u8(0x81); u8(0xC4); u32((uint32_t)v); }   // add rsp, imm32

    // movss xmm, [base + rsi*4]   /   movss [base + rsi*4], xmm   (base in rcx/rdx)
    void movssLoadIdx(int xmm, int base) { u8(0xF3); u8(0x0F); u8(0x10); u8((uint8_t)((xmm << 3) | 4)); u8((uint8_t)(0x80 | (6 << 3) | base)); }
    void movssStoreIdx(int base, int xmm) { u8(0xF3); u8(0x0F); u8(0x11); u8((uint8_t)((xmm << 3) | 4)); u8((uint8_t)(0x80 | (6 << 3) | base)); }
    // movss xmm, [base]           (scalar param, base in rcx)
    void movssLoad(int xmm, int base) { u8(0xF3); u8(0x0F); u8(0x10); u8((uint8_t)((xmm << 3) | base)); }
    // general indexed loads: [base + rax*4], the index precomputed (zero-extended) in rax
    void movssLoadIdxRax(int xmm, int base) { u8(0xF3); u8(0x0F); u8(0x10); u8((uint8_t)((xmm << 3) | 4)); u8((uint8_t)(0x80 | base)); }
    void movEaxLoadIdxRax(int base) { u8(0x8B); u8(0x04); u8((uint8_t)(0x80 | base)); }  // mov eax, [base + rax*4]
    // general indexed stores: [base + rax*4] = ecx / xmm   (index precomputed in rax)
    void movStoreEcxIdxRax(int base) { u8(0x89); u8(0x0C); u8((uint8_t)(0x80 | base)); }              // mov [base + rax*4], ecx
    void movssStoreIdxRax(int base, int xmm) { u8(0xF3); u8(0x0F); u8(0x11); u8((uint8_t)((xmm << 3) | 4)); u8((uint8_t)(0x80 | base)); }  // movss [base + rax*4], xmm
    // spill/reload via the red zone: movss [rsp-off], xmm0 ; movss xmm, [rsp-off]
    void spillXmm(int xmm, int off) { u8(0xF3); u8(0x0F); u8(0x11); slot(xmm, off); }
    void reloadXmm(int xmm, int off) { u8(0xF3); u8(0x0F); u8(0x10); slot(xmm, off); }
    // double (8-byte) spill/reload — for holding a converted argument across a 2-arg call.
    void spillXmmD(int xmm, int off) { u8(0xF2); u8(0x0F); u8(0x11); slot(xmm, off); }
    void reloadXmmD(int xmm, int off) { u8(0xF2); u8(0x0F); u8(0x10); slot(xmm, off); }

    void movImmEax(uint32_t bits) { u8(0xB8); u32(bits); }        // mov eax, imm32

    // ── 32-bit integer path (values in eax; temp in ecx; spill to the red zone) ──
    void movEaxMem(int base) { u8(0x8B); u8((uint8_t)(0x00 | base)); }        // mov eax, [base]   (base rax/rcx/rdx)
    void movEaxIdx(int base) { u8(0x8B); u8(0x04); u8((uint8_t)(0x80 | (6 << 3) | base)); }  // mov eax, [base + rsi*4]
    void movStoreIdxEax(int base) { u8(0x89); u8(0x04); u8((uint8_t)(0x80 | (6 << 3) | base)); } // mov [base + rsi*4], eax
    void spillEax(int off) { u8(0x89); slot(0, off); }        // mov [slot], eax
    void spillEdx(int off) { u8(0x89); slot(2, off); }        // mov [slot], edx (the y index)
    void spillEcx(int off) { u8(0x89); slot(1, off); }        // mov [slot], ecx (the x range end)
    void cmpEsiSlot(int off) { u8(0x3B); slot(6, off); }      // cmp esi, [slot]
    void incEsi() { u8(0x83); u8(0xC6); u8(0x01); }           // add esi, 1
    void reloadEcx(int off) { u8(0x8B); slot(1, off); }       // mov ecx, [slot]
    void movEaxFromSlot(int off) { u8(0x8B); slot(0, off); }  // mov eax, [slot]
    void addEaxEcx() { u8(0x01); u8(0xC8); }                       // add eax, ecx   (eax = eax + ecx)
    void subEcxEaxToEax() { u8(0x29); u8(0xC1); u8(0x89); u8(0xC8); } // sub ecx,eax ; mov eax,ecx  (eax = ecx - eax)
    void subEaxEcx() { u8(0x29); u8(0xC8); }                       // sub eax, ecx   (eax = eax - ecx)
    void movEcxEax() { u8(0x89); u8(0xC1); }                       // mov ecx, eax
    void addEaxImm(int32_t v) { u8(0x05); u32((uint32_t)v); }      // add eax, imm32
    void setccAl(uint8_t cc) { u8(0x0F); u8(cc); u8(0xC0); }       // setcc al   (cc: l 9C le 9E g 9F ge 9D e 94 ne 95)
    void movzxEaxAl() { u8(0x0F); u8(0xB6); u8(0xC0); }            // movzx eax, al  (0/1 → 32-bit)
    void cmovlEaxEcx() { u8(0x0F); u8(0x4C); u8(0xC1); }           // if eax < ecx (signed) eax = ecx
    void cmovgEaxEcx() { u8(0x0F); u8(0x4F); u8(0xC1); }           // if eax > ecx (signed) eax = ecx
    void imulEaxEcx() { u8(0x0F); u8(0xAF); u8(0xC1); }            // imul eax, ecx  (eax = eax * ecx)
    void negEax() { u8(0xF7); u8(0xD8); }                          // neg eax
    void notEax() { u8(0xF7); u8(0xD0); }                          // not eax  (~)
    void andEaxEcx() { u8(0x21); u8(0xC8); }                       // and eax, ecx
    void orEaxEcx()  { u8(0x09); u8(0xC8); }                       // or  eax, ecx
    void xorEaxEcx() { u8(0x31); u8(0xC8); }                       // xor eax, ecx
    void shlEaxCl()  { u8(0xD3); u8(0xE0); }                       // shl eax, cl  (count masked to 5 bits by the CPU)
    void sarEaxCl()  { u8(0xD3); u8(0xF8); }                       // sar eax, cl  (arithmetic >> for signed int)
    void movEaxEsi() { u8(0x89); u8(0xF0); }                       // mov eax, esi   (the induction var i)
    void cvtsi2ssFromEax(int xmm) { u8(0xF3); u8(0x0F); u8(0x2A); u8((uint8_t)(0xC0 | (xmm << 3))); }  // xmm = (float)eax
    // float→int32 saturating cast helpers (match the compiled tier's satFloatToInt).
    void cvttss2siEax(int xmm) { u8(0xF3); u8(0x0F); u8(0x2C); u8((uint8_t)(0xC0 | xmm)); }  // eax = (int)trunc(xmm), 0x80000000 on overflow/NaN
    // Scratch for the saturating cast is ECX, not EDX: the store keeps its base
    // pointer in RDX across the whole expression, so RDX must stay untouched.
    void movImmEcx(uint32_t v) { u8(0xB9); u32(v); }              // mov ecx, imm32
    void xorEcxEcx() { u8(0x31); u8(0xC9); }                       // ecx = 0
    void ucomiss(int a, int b) { u8(0x0F); u8(0x2E); u8((uint8_t)(0xC0 | (a << 3) | b)); }  // compare xmm_a, xmm_b → EFLAGS
    void cmovaeEaxEcx() { u8(0x0F); u8(0x43); u8(0xC1); }          // if CF=0 (x >= bound, ordered) eax = ecx
    void cmovpEaxEcx() { u8(0x0F); u8(0x4A); u8(0xC1); }           // if PF=1 (NaN)             eax = ecx

    void movdXmmFromEax(int xmm) { u8(0x66); u8(0x0F); u8(0x6E); u8((uint8_t)(0xC0 | (xmm << 3))); }
    void movdEaxFromXmm(int xmm) { u8(0x66); u8(0x0F); u8(0x7E); u8((uint8_t)(0xC0 | (xmm << 3))); }
    void xorEaxImm(uint32_t v) { u8(0x35); u32(v); }
    // <op>ss xmm1, xmm0  (dst op= src) — add 58 / sub 5C / mul 59 / div 5E
    void arithXmm(uint8_t opc, int dst, int src) { u8(0xF3); u8(0x0F); u8(opc); u8((uint8_t)(0xC0 | (dst << 3) | src)); }
    void sqrtssXmm(int dst, int src) { u8(0xF3); u8(0x0F); u8(0x51); u8((uint8_t)(0xC0 | (dst << 3) | src)); }  // dst = sqrt(src), correctly rounded
    void maxssXmm(int dst, int src) { u8(0xF3); u8(0x0F); u8(0x5F); u8((uint8_t)(0xC0 | (dst << 3) | src)); }   // dst = (dst > src) ? dst : src
    void minssXmm(int dst, int src) { u8(0xF3); u8(0x0F); u8(0x5D); u8((uint8_t)(0xC0 | (dst << 3) | src)); }   // dst = (dst < src) ? dst : src
    // double-precision helpers (to reproduce the compiled tier's compute-in-double
    // intrinsics like rsqrtf = (float)(1.0/std::sqrt((double)x))).
    void cvtss2sd(int dst, int src) { u8(0xF3); u8(0x0F); u8(0x5A); u8((uint8_t)(0xC0 | (dst << 3) | src)); }   // (double)src
    void cvtsd2ss(int dst, int src) { u8(0xF2); u8(0x0F); u8(0x5A); u8((uint8_t)(0xC0 | (dst << 3) | src)); }   // (float)src
    void sqrtsdXmm(int dst, int src) { u8(0xF2); u8(0x0F); u8(0x51); u8((uint8_t)(0xC0 | (dst << 3) | src)); }  // dst = sqrt(src), double
    void divsdXmm(int dst, int src) { u8(0xF2); u8(0x0F); u8(0x5E); u8((uint8_t)(0xC0 | (dst << 3) | src)); }   // dst /= src, double
    void cvtsi2sdFromEax(int xmm) { u8(0xF2); u8(0x0F); u8(0x2A); u8((uint8_t)(0xC0 | (xmm << 3))); }            // xmm = (double)eax
    // Calling a libm function (turns the leaf into a caller): free the red zone above
    // rsp and re-align, save the two regs we keep live (rdi=args, rsi=index), then
    // restore. Entry rsp%16==8, and 152%16==8, so `sub rsp,152` also aligns to 16.
    // Win64 needs none of this: the prologue's frame is already aligned with shadow
    // space below the spill area, and rdi/rsi are callee-saved under Win64.
    void subRsp152() { if (!win64) { u8(0x48); u8(0x81); u8(0xEC); u32(152); } }   // sub rsp, 152
    void addRsp152() { if (!win64) { u8(0x48); u8(0x81); u8(0xC4); u32(152); } }   // add rsp, 152
    void saveArgsIdx() { if (win64) return;
                         u8(0x48); u8(0x89); u8(0x3C); u8(0x24);   // mov [rsp], rdi
                         u8(0x48); u8(0x89); u8(0x74); u8(0x24); u8(0x08); }  // mov [rsp+8], rsi
    void restoreArgsIdx() { if (win64) return;
                            u8(0x48); u8(0x8B); u8(0x3C); u8(0x24);   // mov rdi, [rsp]
                            u8(0x48); u8(0x8B); u8(0x74); u8(0x24); u8(0x08); }  // mov rsi, [rsp+8]
    void movabsRax(uint64_t v) { u8(0x48); u8(0xB8); for (int i = 0; i < 8; ++i) u8((uint8_t)(v >> (8 * i))); }  // movabs rax, imm64
    void callRax() { u8(0xFF); u8(0xD0); }                         // call rax
    void movapsXmm(int dst, int src) { u8(0x0F); u8(0x28); u8((uint8_t)(0xC0 | (dst << 3) | src)); }
    // cmpss xmm_dst, xmm_src, imm8  → dst = all-ones/zero mask per the ordered predicate
    // (imm: 0 EQ, 1 LT, 2 LE, 4 NEQ — all matching C's NaN behaviour).
    void cmpss(int dst, int src, uint8_t pred) { u8(0xF3); u8(0x0F); u8(0xC2); u8((uint8_t)(0xC0 | (dst << 3) | src)); u8(pred); }
    void andps(int dst, int src) { u8(0x0F); u8(0x54); u8((uint8_t)(0xC0 | (dst << 3) | src)); }   // dst &= src
    void andnps(int dst, int src) { u8(0x0F); u8(0x55); u8((uint8_t)(0xC0 | (dst << 3) | src)); }  // dst = ~dst & src
    void orps(int dst, int src) { u8(0x0F); u8(0x56); u8((uint8_t)(0xC0 | (dst << 3) | src)); }    // dst |= src

    // ── packed forms for the lane-vectorized thread loop — every one is the per-lane
    // twin of a scalar form above (same rounding, same NaN rules). pw selects the
    // width: 4 lanes = SSE on xmm (baseline x86-64), 8 lanes = AVX on ymm, VEX-encoded
    // (the two-byte C5 prefix covers every 0F-map op here: registers and bases are all
    // below 8). The VEX three-operand forms take dst as the first source (vvvv), so
    // `dst op= src` keeps the SSE operand order; ops without a second source encode
    // vvvv = 1111. In 8-lane code every instruction is VEX (no SSE/AVX transitions).
    int pw = 4;
    // 16 lanes = AVX-512 on zmm, EVEX-encoded: 62 P0 P1 P2 with R/X/B/R' = 1 (all
    // registers below 8), W0, the 512-bit length, mask register aaa (0: none), z zeroing.
    void evex(int mm, int pp, int vvvv, int aaa = 0, bool z = false) {
        u8(0x62); u8((uint8_t)(0xF0 | mm)); u8((uint8_t)(((~vvvv & 15) << 3) | 4 | pp));
        u8((uint8_t)((z ? 0x80 : 0) | 0x40 | 0x08 | aaa));
    }
    void pfx(int vvvv) {
        if (pw == 16) evex(1, 0, vvvv);
        else if (pw == 8) { u8(0xC5); u8((uint8_t)(0x80 | ((~vvvv & 15) << 3) | 4)); }
        else u8(0x0F);
    }
    void memSlot(int r, int off) { evexMem = pw == 16; slot(r, off); evexMem = false; }
    void movupsLoadIdx(int xmm, int base) { pfx(0); u8(0x10); u8((uint8_t)((xmm << 3) | 4)); u8((uint8_t)(0x80 | (6 << 3) | base)); }   // = [base + rsi*4]
    void movupsStoreIdx(int base, int xmm) { pfx(0); u8(0x11); u8((uint8_t)((xmm << 3) | 4)); u8((uint8_t)(0x80 | (6 << 3) | base)); }  // [base + rsi*4] =
    void movupsLoadSlot(int xmm, int off) { pfx(0); u8(0x10); memSlot(xmm, off); }    // = the 16/32/64 bytes at the slot
    void movupsStoreSlot(int xmm, int off) { pfx(0); u8(0x11); memSlot(xmm, off); }
    void movupsLoadIdxRax(int xmm, int base) { pfx(0); u8(0x10); u8((uint8_t)((xmm << 3) | 4)); u8((uint8_t)(0x80 | base)); }   // = [base + rax*4]
    void movupsStoreIdxRax(int base, int xmm) { pfx(0); u8(0x11); u8((uint8_t)((xmm << 3) | 4)); u8((uint8_t)(0x80 | base)); }  // [base + rax*4] =
    void movapsP(int dst, int src) { pfx(0); u8(0x28); u8((uint8_t)(0xC0 | (dst << 3) | src)); }
    // AVX-512 compares write a mask register (k1 here); the loop keeps masks as
    // vectors, so the result is expanded back (vpmovm2d: all-ones per set bit).
    void kToVec(int r) { evex(2, 2, 0); u8(0x38); u8((uint8_t)(0xC0 | (r << 3) | 1)); }      // vpmovm2d zmm r, k1
    void vecToK(int r) { evex(2, 2, 0); u8(0x39); u8((uint8_t)(0xC0 | (1 << 3) | r)); }      // vpmovd2m k1, zmm r (sign bits)
    // dst op= src: add 58 / sub 5C / mul 59 / div 5E / min 5D / max 5F / and 54 / andn 55
    // (dst = ~dst & src) / or 56 / xor 57; sqrt 51 is dst = sqrt(src) (no second source).
    // At 16 lanes the bitwise ones are the AVX-512F integer forms (vpandd …; bit-identical).
    void arithPs(uint8_t opc, int dst, int src) {
        if (pw == 16 && opc >= 0x54 && opc <= 0x57) {
            static const uint8_t intOpc[4] = {0xDB, 0xDF, 0xEB, 0xEF};
            evex(1, 1, dst); u8(intOpc[opc - 0x54]); u8((uint8_t)(0xC0 | (dst << 3) | src)); return;
        }
        pfx(opc == 0x51 ? 0 : dst); u8(opc); u8((uint8_t)(0xC0 | (dst << 3) | src));
    }
    void cmpps(int dst, int src, uint8_t pred) {
        if (pw == 16) { evex(1, 0, dst); u8(0xC2); u8((uint8_t)(0xC0 | (1 << 3) | src)); u8(pred); kToVec(dst); return; }
        pfx(dst); u8(0xC2); u8((uint8_t)(0xC0 | (dst << 3) | src)); u8(pred);
    }
    // lane 0 of xmm r into every lane: shufps r, r, 0 / vbroadcastss r, xmm r (AVX2 / AVX-512)
    void broadcastLane0(int r) {
        if (pw == 16) { evex(2, 1, 0); u8(0x18); u8((uint8_t)(0xC0 | (r << 3) | r)); }
        else if (pw == 8) { u8(0xC4); u8(0xE2); u8(0x7D); u8(0x18); u8((uint8_t)(0xC0 | (r << 3) | r)); }
        else { u8(0x0F); u8(0xC6); u8((uint8_t)(0xC0 | (r << 3) | r)); u8(0x00); }
    }
    void movdP(int r) {   // xmm r = eax (movd / vmovd)
        if (pw >= 8) { u8(0xC5); u8(0xF9); } else { u8(0x66); u8(0x0F); }
        u8(0x6E); u8((uint8_t)(0xC0 | (r << 3)));
    }
    void broadcastLoad(int r, int base) {   // every lane = the float at [base]
        if (pw == 16) { evex(2, 1, 0); u8(0x18); u8((uint8_t)((r << 3) | base)); }
        else if (pw == 8) { u8(0xC4); u8(0xE2); u8(0x7D); u8(0x18); u8((uint8_t)((r << 3) | base)); }   // vbroadcastss ymm, m32
        else { movssLoad(r, base); broadcastLane0(r); }
    }
    void vzeroupper() { u8(0xC5); u8(0xF8); u8(0x77); }
    void broadcastLoadIdxRax(int r, int base) {   // every lane = the float at [base + rax*4]
        if (pw == 16) { evex(2, 1, 0); u8(0x18); u8((uint8_t)((r << 3) | 4)); u8((uint8_t)(0x80 | base)); }
        else if (pw == 8) { u8(0xC4); u8(0xE2); u8(0x7D); u8(0x18); u8((uint8_t)((r << 3) | 4)); u8((uint8_t)(0x80 | base)); }
        else { u8(0xF3); u8(0x0F); u8(0x10); u8((uint8_t)((r << 3) | 4)); u8((uint8_t)(0x80 | base)); broadcastLane0(r); }
    }
    // Masked moves (8 and 16 lanes): lanes whose mask sign bit is clear are neither
    // read (they load 0) nor written, and never fault — the lanes of threads that do
    // not take a branch. AVX: vmaskmovps; AVX-512: vmovups with the mask in k1.
    void vmaskmovMem(uint8_t opc, int r, int m, int base, bool idxRax) {
        if (pw == 16) {
            vecToK(m);
            evex(1, 0, 0, 1, opc == 0x2C);   // vmovups zmm r {k1}{z}, [mem] / vmovups [mem] {k1}, zmm r
            u8(opc == 0x2C ? 0x10 : 0x11);
        } else { u8(0xC4); u8(0xE2); u8((uint8_t)(((~m & 15) << 3) | 4 | 1)); u8(opc); }
        u8((uint8_t)((r << 3) | 4)); u8((uint8_t)(0x80 | ((idxRax ? 0 : 6) << 3) | base));
    }
    void vmaskLoad(int r, int m, int base, bool idxRax) { vmaskmovMem(0x2C, r, m, base, idxRax); }
    void vmaskStore(int base, int m, int r, bool idxRax) { vmaskmovMem(0x2E, r, m, base, idxRax); }
    void vtestps(int a, int b) {   // ZF = no sign bit of a (& b) set
        if (pw == 16) { (void)b; vecToK(a); u8(0xC5); u8(0xF8); u8(0x98); u8((uint8_t)(0xC0 | (1 << 3) | 1)); return; }   // kortestw k1, k1
        u8(0xC4); u8(0xE2); u8(0x7D); u8(0x0E); u8((uint8_t)(0xC0 | (a << 3) | b));
    }
    // Packed 32-bit integer forms (66-prefixed; the 0F38 ones are SSE4.1 at 4 lanes,
    // AVX2 at 8, AVX-512F at 16). Two's-complement wrap, like the scalar add/sub/imul on r32.
    void pfx66(int vvvv) {
        if (pw == 16) evex(1, 1, vvvv);
        else if (pw == 8) { u8(0xC5); u8((uint8_t)(0x80 | ((~vvvv & 15) << 3) | 4 | 1)); }
        else { u8(0x66); u8(0x0F); }
    }
    void pfx66_38(int vvvv) {
        if (pw == 16) evex(2, 1, vvvv);
        else if (pw == 8) { u8(0xC4); u8(0xE2); u8((uint8_t)(((~vvvv & 15) << 3) | 4 | 1)); }
        else { u8(0x66); u8(0x0F); u8(0x38); }
    }
    // dst op= src: paddd FE / psubd FA / pand DB / por EB / pxor EF / pcmpgtd 66 (dst > src,
    // signed) / pcmpeqd 76 (at 16 lanes the compares go through k1)
    void intOp(uint8_t opc, int dst, int src) {
        if (pw == 16 && (opc == 0x66 || opc == 0x76)) {
            evex(1, 1, dst); u8(opc); u8((uint8_t)(0xC0 | (1 << 3) | src)); kToVec(dst); return;
        }
        pfx66(dst); u8(opc); u8((uint8_t)(0xC0 | (dst << 3) | src));
    }
    // dst op= src: pmulld 40 (low 32 bits) / pminsd 39 / pmaxsd 3D (signed)
    void intOp38(uint8_t opc, int dst, int src) { pfx66_38(dst); u8(opc); u8((uint8_t)(0xC0 | (dst << 3) | src)); }
    // r = r shifted by imm: ext 6 = pslld, 4 = psrad (arithmetic), 2 = psrld (logical)
    void shiftImm(int ext, int r, uint8_t imm) { pfx66(r); u8(0x72); u8((uint8_t)(0xC0 | (ext << 3) | r)); u8(imm); }
    void cvtdq2ps(int r) { pfx(0); u8(0x5B); u8((uint8_t)(0xC0 | (r << 3) | r)); }   // int lanes → float, MXCSR rounding (= cvtsi2ss)
    void movdEsiP(int r) {   // xmm r = esi
        if (pw >= 8) { u8(0xC5); u8(0xF9); } else { u8(0x66); u8(0x0F); }
        u8(0x6E); u8((uint8_t)(0xC0 | (r << 3) | 6));
    }
    void movupsLoadRax(int r) { pfx(0); u8(0x10); u8((uint8_t)(r << 3)); }   // = [rax]
    void addEsiImm8(int8_t v) { u8(0x83); u8(0xC6); u8((uint8_t)v); }   // add esi, imm8
    void cmpEaxSlot(int off) { u8(0x3B); slot(0, off); }                 // cmp eax, [slot]
    void addEaxEsi() { u8(0x01); u8(0xF0); }                             // add eax, esi (zero-extends into rax)

    void patchRel32(size_t at, size_t target) {
        int32_t rel = (int32_t)(target - (at + 4));
        for (int i = 0; i < 4; ++i) code[at + i] = (uint8_t)((uint32_t)rel >> (8 * i));
    }
};

// libm double→double functions the compiled tier also uses (std::exp/… on a double).
// Resolving them here fixes their addresses for the process; the JIT embeds the
// address and calls the SAME function, so (float)fn((double)x) is bit-exact.
//
// Win64-shaped code expects Win64 callees. On Windows the C runtime already is
// Win64; on a System V host running the Win64 shape (VGRE_NATIVE_ABI=win64) the
// call goes through an ms_abi thunk that forwards to the very same libm function.
namespace msabi {
#define VGRE_MSABI_THUNK1(N, F) VGRE_MSABI double N(double x) { return F(x); }
VGRE_MSABI_THUNK1(exp_, std::exp)
VGRE_MSABI_THUNK1(log_, std::log)
VGRE_MSABI_THUNK1(sin_, std::sin)
VGRE_MSABI_THUNK1(cos_, std::cos)
VGRE_MSABI_THUNK1(floor_, std::floor)
VGRE_MSABI_THUNK1(ceil_, std::ceil)
VGRE_MSABI_THUNK1(exp2_, std::exp2)
VGRE_MSABI_THUNK1(log2_, std::log2)
VGRE_MSABI_THUNK1(tanh_, std::tanh)
VGRE_MSABI_THUNK1(erf_, std::erf)
#undef VGRE_MSABI_THUNK1
VGRE_MSABI double pow_(double a, double b) { return std::pow(a, b); }
}  // namespace msabi

inline bool useMsabiThunks(bool win64) {
#if defined(_WIN32)
    (void)win64; return false;
#else
    return win64;
#endif
}

inline uint64_t libmDoubleUnary(const std::string& fn, bool win64) {
    const bool t = useMsabiThunks(win64);
    void* p = nullptr;
    auto pick = [&](double (*sysv)(double), double (VGRE_MSABI *ms)(double)) {
        p = t ? reinterpret_cast<void*>(ms) : reinterpret_cast<void*>(sysv);
    };
    if (fn == "expf")        pick(static_cast<double (*)(double)>(std::exp), msabi::exp_);
    else if (fn == "logf")   pick(static_cast<double (*)(double)>(std::log), msabi::log_);
    else if (fn == "sinf")   pick(static_cast<double (*)(double)>(std::sin), msabi::sin_);
    else if (fn == "cosf")   pick(static_cast<double (*)(double)>(std::cos), msabi::cos_);
    else if (fn == "floorf") pick(static_cast<double (*)(double)>(std::floor), msabi::floor_);
    else if (fn == "ceilf")  pick(static_cast<double (*)(double)>(std::ceil), msabi::ceil_);
    else if (fn == "exp2f")  pick(static_cast<double (*)(double)>(std::exp2), msabi::exp2_);
    else if (fn == "log2f")  pick(static_cast<double (*)(double)>(std::log2), msabi::log2_);
    else if (fn == "tanhf")  pick(static_cast<double (*)(double)>(std::tanh), msabi::tanh_);
    else if (fn == "erff")   pick(static_cast<double (*)(double)>(std::erf), msabi::erf_);
    return reinterpret_cast<uint64_t>(p);
}
inline uint64_t libmDoubleBinary(const std::string& fn, bool win64) {
    if (fn != "powf" && fn != "pow") return 0;
    return useMsabiThunks(win64)
               ? reinterpret_cast<uint64_t>(reinterpret_cast<void*>(msabi::pow_))
               : reinterpret_cast<uint64_t>(reinterpret_cast<void*>(
                     static_cast<double (*)(double, double)>(std::pow)));
}

// ── The elementwise-subset compiler ──────────────────────────────────────────
struct Lowerer {
    const Kernel& k;
    X64 asm_;
    std::string idxVar;                 // the x induction var  (col = …threadIdx.x…), held in esi
    std::string rowVar;                 // the y induction var  (row = …threadIdx.y…), empty for 1-D
    bool ok = true;
    std::string err;

    // Per-thread scalar locals live in the red zone at [rsp - off]; expression
    // scratch spills sit above them (offsets ≥ scratchBase), so the two never alias.
    struct Local { bool isFloat; int off; };
    std::unordered_map<std::string, Local> locals;
    int scratchBase = 0;                 // = 8 * (number of locals)
    int evalSlot(int depth) const { return scratchBase + 8 * (depth + 1); }

    Lowerer(const Kernel& kern, bool win64) : k(kern) { asm_.win64 = win64; }
    void fail(const std::string& m) { if (ok) { ok = false; err = m; } }

    int paramIndex(const std::string& name) const {
        for (size_t i = 0; i < k.params.size(); ++i) if (k.params[i].name == name) return (int)i;
        return -1;
    }
    const Param* param(const std::string& name) const {
        int i = paramIndex(name); return i < 0 ? nullptr : &k.params[i];
    }
    static bool member(const Expr& e, const char* obj, const char* field) {
        return e.kind == Expr::Member && e.args.size() == 1 && e.args[0]->kind == Expr::Ident &&
               e.args[0]->str == obj && e.str == field;
    }
    // blockIdx.<ax>*blockDim.<ax> + threadIdx.<ax>  (either operand order for + and *).
    bool isFlatIndexAxis(const Expr& e, const char* ax) const {
        if (e.kind != Expr::Binary || e.str != "+" || e.args.size() != 2) return false;
        const Expr* mul = e.args[0]->kind == Expr::Binary && e.args[0]->str == "*" ? e.args[0].get()
                        : e.args[1]->kind == Expr::Binary && e.args[1]->str == "*" ? e.args[1].get() : nullptr;
        const Expr* tid = member(*e.args[0], "threadIdx", ax) ? e.args[0].get()
                        : member(*e.args[1], "threadIdx", ax) ? e.args[1].get() : nullptr;
        if (!mul || !tid) return false;
        const Expr& a = *mul->args[0]; const Expr& b = *mul->args[1];
        return (member(a, "blockIdx", ax) && member(b, "blockDim", ax)) ||
               (member(a, "blockDim", ax) && member(b, "blockIdx", ax));
    }
    bool isFlatIndex(const Expr& e) const { return isFlatIndexAxis(e, "x"); }

    // Map a comparison operator to an SSE cmpss ordered predicate (0 EQ, 1 LT,
    // 2 LE, 4 NEQ — all matching C's NaN behaviour); `>`/`>=` are the swapped
    // `<`/`<=`. Returns false for non-comparison operators.
    static bool cmpPredicate(const std::string& op, uint8_t& pred, bool& swap) {
        swap = false;
        if (op == "<") pred = 1;
        else if (op == "<=") pred = 2;
        else if (op == ">") { pred = 1; swap = true; }
        else if (op == ">=") { pred = 2; swap = true; }
        else if (op == "==") pred = 0;
        else if (op == "!=") pred = 4;
        else return false;
        return true;
    }

    // Is `e` an integer-typed expression in the native subset? (Picks the eval
    // path for a cast operand; comparisons are int, arithmetic is float if any
    // operand is float.)
    bool isIntExpr(const Expr& e) const {
        switch (e.kind) {
            case Expr::IntLit:   return true;
            case Expr::FloatLit: return false;
            case Expr::Ident: {
                if (e.str == idxVar) return true;
                auto it = locals.find(e.str);
                if (it != locals.end()) return !it->second.isFloat;
                const Param* p = param(e.str);
                return p && !p->type.isPointer() && p->type.base == Type::Int;
            }
            case Expr::Index: {
                const Param* p = (e.args.size() == 2 && e.args[0]->kind == Expr::Ident) ? param(e.args[0]->str) : nullptr;
                return p && p->type.ptr == 1 && p->type.base == Type::Int;
            }
            case Expr::Unary: return e.args.size() == 1 && isIntExpr(*e.args[0]);
            case Expr::Cast:  return e.castType.ptr == 0 && e.castType.base == Type::Int;
            case Expr::Binary: {
                if (e.str == "<" || e.str == "<=" || e.str == ">" || e.str == ">=" || e.str == "==" || e.str == "!=") return true;
                return e.args.size() == 2 && isIntExpr(*e.args[0]) && isIntExpr(*e.args[1]);
            }
            case Expr::Ternary: return e.args.size() == 3 && isIntExpr(*e.args[1]) && isIntExpr(*e.args[2]);
            case Expr::Call:  // min/max are integer iff both args are (the compiled tier's rule)
                return (e.str == "min" || e.str == "max") && e.args.size() == 2 &&
                       isIntExpr(*e.args[0]) && isIntExpr(*e.args[1]);
            default: return false;
        }
    }

    // Emit a float expression into xmm0. `depth` picks the red-zone spill slot.
    void emitFloat(const Expr& e, int depth) {
        if (!ok) return;
        if (evalSlot(depth) > 120) { fail("native: expression too deep"); return; }
        switch (e.kind) {
            case Expr::FloatLit: {
                float f = (float)e.fval; uint32_t bits; std::memcpy(&bits, &f, 4);
                asm_.movImmEax(bits); asm_.movdXmmFromEax(0); return;
            }
            case Expr::IntLit: {   // an int literal used in a float context → its float value
                if (e.wide) { fail("native: a 64-bit integer literal"); return; }
                float f = (float)e.ival; uint32_t bits; std::memcpy(&bits, &f, 4);
                asm_.movImmEax(bits); asm_.movdXmmFromEax(0); return;
            }
            case Expr::Ident: {    // a scalar `float` param or a float local
                auto it = locals.find(e.str);
                if (it != locals.end()) {
                    if (!it->second.isFloat) { fail("native: int local '" + e.str + "' in float context (needs a cast)"); return; }
                    asm_.reloadXmm(0, it->second.off); return;   // xmm0 = [rsp - off]
                }
                const Param* p = param(e.str);
                if (!p || p->type.isPointer() || p->type.base != Type::Float) { fail("native: unsupported identifier '" + e.str + "'"); return; }
                asm_.movArg(1, paramIndex(e.str)); asm_.movssLoad(0, 1);   // rcx=&value; xmm0=[rcx]
                return;
            }
            case Expr::Index: {    // q[<int expr>] — a `float*` param, general integer index
                if (e.args.size() != 2 || e.args[0]->kind != Expr::Ident) { fail("native: bad index expression"); return; }
                const Param* p = param(e.args[0]->str);
                if (!p || !(p->type.base == Type::Float && p->type.ptr == 1)) { fail("native: index base must be float*"); return; }
                if (e.args[1]->kind == Expr::Ident && e.args[1]->str == idxVar) {      // q[i] fast path (index already in rsi)
                    asm_.movArg(1, paramIndex(e.args[0]->str)); asm_.deref(1);         // rcx = q pointer
                    asm_.movssLoadIdx(0, 1);                                           // xmm0 = [rcx + rsi*4]
                } else {                                                              // q[expr]: compute index → rax, then [base + rax*4]
                    emitInt(*e.args[1], depth);                                        // eax = index
                    if (!ok) return;
                    asm_.movsxdRaxEax();                                               // rax = (int64)index
                    asm_.movArg(1, paramIndex(e.args[0]->str)); asm_.deref(1);         // rcx = q pointer (rax preserved)
                    asm_.movssLoadIdxRax(0, 1);                                        // xmm0 = [rcx + rax*4]
                }
                return;
            }
            case Expr::Unary: {
                if (e.str == "+") { emitFloat(*e.args[0], depth); return; }
                if (e.str != "-") { fail("native: unary '" + e.str + "'"); return; }
                emitFloat(*e.args[0], depth);
                asm_.movdEaxFromXmm(0); asm_.xorEaxImm(0x80000000u); asm_.movdXmmFromEax(0);   // negate
                return;
            }
            case Expr::Call: {     // float math intrinsics that are bit-exact here
                if (e.args.size() == 1 && (e.str == "sqrtf" || e.str == "fabsf" || e.str == "rsqrtf")) {
                    emitFloat(*e.args[0], depth);
                    if (e.str == "sqrtf") {
                        asm_.sqrtssXmm(0, 0);   // SSE sqrt is IEEE correctly-rounded, == C sqrtf
                    } else if (e.str == "fabsf") {           // clear the sign bit
                        asm_.movImmEax(0x7fffffffu); asm_.movdXmmFromEax(1); asm_.andps(0, 1);
                    } else {                    // rsqrtf: compute 1/sqrt in DOUBLE, like the
                        asm_.cvtss2sd(0, 0);                 // compiled tier — (float)(1.0/sqrt((double)x)).
                        asm_.sqrtsdXmm(0, 0);                // A single-precision 1/sqrtss would double-round
                        asm_.movImmEax(1); asm_.cvtsi2sdFromEax(1);  // the division differently and diverge.
                        asm_.divsdXmm(1, 0);                 // xmm1 = 1.0 / sqrt((double)x)
                        asm_.cvtsd2ss(0, 1);                 // xmm0 = (float)result
                    }
                    return;
                }
                if (e.args.size() == 1) {
                    // 1-arg libm transcendentals: compute (float)fn((double)x) by calling
                    // the very libm function the compiled tier uses — bit-exact.
                    uint64_t fp = libmDoubleUnary(e.str, asm_.win64);
                    if (fp) {
                        emitFloat(*e.args[0], depth);          // xmm0 = x (float)
                        asm_.cvtss2sd(0, 0);                   // xmm0 = (double)x
                        asm_.subRsp152(); asm_.saveArgsIdx();  // enter call frame (aligns rsp, frees red zone)
                        asm_.movabsRax(fp); asm_.callRax();    // xmm0 = fn((double)x)
                        asm_.restoreArgsIdx(); asm_.addRsp152();
                        asm_.cvtsd2ss(0, 0);                   // xmm0 = (float)result
                        return;
                    }
                }
                if (e.args.size() == 2 && (e.str == "powf" || e.str == "pow")) {
                    // (float)pow((double)a, (double)b) — the same libm pow the compiled
                    // tier calls. Both args go to xmm0/xmm1 as doubles per the SysV ABI.
                    const int off = evalSlot(depth);
                    emitFloat(*e.args[0], depth); asm_.cvtss2sd(0, 0); asm_.spillXmmD(0, off);  // [off] = (double)a
                    emitFloat(*e.args[1], depth + 1); asm_.cvtss2sd(0, 0);                       // xmm0 = (double)b
                    asm_.movapsXmm(1, 0);                                                        // xmm1 = (double)b
                    asm_.reloadXmmD(0, off);                                                     // xmm0 = (double)a
                    asm_.subRsp152(); asm_.saveArgsIdx();
                    asm_.movabsRax(libmDoubleBinary(e.str, asm_.win64)); asm_.callRax();                     // xmm0 = pow(a,b)
                    asm_.restoreArgsIdx(); asm_.addRsp152();
                    asm_.cvtsd2ss(0, 0);
                    return;
                }
                if (e.args.size() == 2 && (e.str == "fmaxf" || e.str == "fminf" ||
                                           e.str == "fmax" || e.str == "fmin" ||
                                           e.str == "max" || e.str == "min")) {
                    // C fmaxf/fminf (and the float case of max/min), bit-exact:
                    // (a==b || isnan(b)) ? a : {max,min}ss(a,b). The a==b arm reproduces
                    // the ±0 rule (fmax(+0,-0) keeps a's sign); the isnan(b) arm
                    // reproduces "NaN operand → the other" for b.
                    const bool isMax = e.str == "fmaxf" || e.str == "fmax" || e.str == "max";
                    const int off = evalSlot(depth);
                    emitFloat(*e.args[0], depth); asm_.spillXmm(0, off);        // [off] = a
                    emitFloat(*e.args[1], depth + 1); asm_.reloadXmm(1, off);   // xmm1 = a, xmm0 = b
                    asm_.movapsXmm(2, 1);                                       // xmm2 = a
                    if (isMax) asm_.maxssXmm(2, 0); else asm_.minssXmm(2, 0);   // xmm2 = m = {max,min}ss(a,b)
                    asm_.movapsXmm(3, 1);                                       // xmm3 = a
                    asm_.cmpss(3, 0, 0);                                        // xmm3 = (a == b) mask (ordered EQ)
                    asm_.cmpss(0, 0, 3);                                        // xmm0 = (b is NaN) mask (UNORD)
                    asm_.orps(3, 0);                                            // xmm3 = keepA = (a==b) | isnan(b)
                    asm_.andps(1, 3);                                           // xmm1 = a & keepA
                    asm_.andnps(3, 2);                                          // xmm3 = ~keepA & m
                    asm_.orps(1, 3);                                            // xmm1 = result
                    asm_.movapsXmm(0, 1);
                    return;
                }
                fail("native: unsupported call '" + e.str + "'"); return;
            }
            case Expr::Cast: {     // (float)x
                if (e.castType.base == Type::Float && e.castType.ptr == 0) {
                    if (isIntExpr(*e.args[0])) { emitInt(*e.args[0], depth); asm_.cvtsi2ssFromEax(0); }  // int→float, round-to-nearest
                    else emitFloat(*e.args[0], depth);   // already float — a no-op fold
                    return;
                }
                fail("native: unsupported cast"); return;
            }
            case Expr::Binary: {
                // A bare float comparison yields 1.0f / 0.0f (a predicate mask AND 1.0f).
                { uint8_t pred; bool swap;
                  if (cmpPredicate(e.str, pred, swap)) {
                    const int off = evalSlot(depth);
                    emitFloat(*e.args[0], depth); asm_.spillXmm(0, off);       // [off] = L
                    emitFloat(*e.args[1], depth + 1); asm_.reloadXmm(1, off);  // xmm1 = L, xmm0 = R
                    if (swap) { asm_.cmpss(0, 1, pred); asm_.movapsXmm(1, 0); } // mask → xmm1
                    else       asm_.cmpss(1, 0, pred);                          // mask → xmm1
                    asm_.movImmEax(0x3f800000u); asm_.movdXmmFromEax(0);        // xmm0 = 1.0f
                    asm_.andps(0, 1);                                           // xmm0 = mask ? 1.0f : 0.0f
                    return;
                  } }
                uint8_t opc = e.str == "+" ? 0x58 : e.str == "-" ? 0x5C : e.str == "*" ? 0x59 : e.str == "/" ? 0x5E : 0;
                if (!opc) { fail("native: operator '" + e.str + "'"); return; }
                const int off = evalSlot(depth);
                emitFloat(*e.args[0], depth);       // L → xmm0
                asm_.spillXmm(0, off);              // [rsp-off] = L
                emitFloat(*e.args[1], depth + 1);   // R → xmm0
                asm_.reloadXmm(1, off);            // xmm1 = L
                asm_.arithXmm(opc, 1, 0);          // xmm1 = L op R
                asm_.movapsXmm(0, 1);              // xmm0 = result
                return;
            }
            case Expr::Ternary: {   // `(<cmp>) ? t : e` — branchless SSE mask blend
                const Expr& c = *e.args[0];
                uint8_t pred; bool swap;
                if (c.kind != Expr::Binary || c.args.size() != 2 || !cmpPredicate(c.str, pred, swap)) {
                    fail("native: ternary condition must be a float comparison"); return;
                }

                // Reserve two red-zone slots for this level; sub-exprs use deeper slots.
                const int slotMask = evalSlot(depth);
                const int slotThen = evalSlot(depth + 1);
                const int cd = depth + 2;
                if (evalSlot(cd) > 120) { fail("native: expression too deep"); return; }

                emitFloat(*c.args[0], cd); asm_.spillXmm(0, slotMask);   // [mask] = cl
                emitFloat(*c.args[1], cd); asm_.reloadXmm(1, slotMask);  // xmm1 = cl, xmm0 = cr
                if (swap) { asm_.cmpss(0, 1, pred); asm_.movapsXmm(1, 0); }  // xmm1 = (cr ? cl) i.e. cl > / >= cr
                else       asm_.cmpss(1, 0, pred);                          // xmm1 = cl < / <= / == / != cr
                asm_.spillXmm(1, slotMask);                                 // [mask] = compare result

                emitFloat(*e.args[1], cd); asm_.spillXmm(0, slotThen);   // [then] = t
                emitFloat(*e.args[2], cd);                               // xmm0 = e (else)
                if (!ok) return;
                asm_.reloadXmm(1, slotMask);   // xmm1 = mask
                asm_.reloadXmm(2, slotThen);   // xmm2 = t
                asm_.andps(2, 1);              // xmm2 = t & mask
                asm_.andnps(1, 0);            // xmm1 = ~mask & e
                asm_.orps(2, 1);             // xmm2 = (t & mask) | (~mask & e)
                asm_.movapsXmm(0, 2);        // xmm0 = result
                return;
            }
            default: fail("native: unsupported expression"); return;
        }
    }

    // Saturating float→int32 of the value in xmm0, result in eax — matches the
    // compiled tier's satFloatToInt (trunc; NaN→0; clamp to [INT_MIN, INT_MAX]).
    // cvttss2si already yields the right answer for in-range values, genuine
    // INT_MIN, and everything ≤ INT_MIN incl. -inf (all → 0x80000000). Only two
    // cases need fixing: x ≥ 2^31 (incl +inf) → INT_MAX, and NaN → 0.
    void emitSatF2I() {
        asm_.movImmEax(0x4F000000u); asm_.movdXmmFromEax(1);   // xmm1 = 2^31 as float
        asm_.cvttss2siEax(0);                                  // eax = trunc(x) or 0x80000000
        asm_.movImmEcx(0x7FFFFFFFu);                           // ecx = INT_MAX
        asm_.ucomiss(0, 1); asm_.cmovaeEaxEcx();               // x ≥ 2^31 (ordered) → INT_MAX
        asm_.xorEcxEcx();                                      // ecx = 0
        asm_.ucomiss(0, 0); asm_.cmovpEaxEcx();                // x is NaN → 0
    }

    // Emit a 32-bit integer expression into eax. All arithmetic wraps mod 2^32
    // (x86 add/sub/imul on r32), matching the compiled tier's int32 semantics.
    // Division/modulo are deferred (they trap on /0 and INT_MIN/-1).
    void emitInt(const Expr& e, int depth) {
        if (!ok) return;
        // Int and float share one depth→red-zone-offset map (8-byte stride) so a
        // cast that nests int eval inside float eval never aliases a live slot.
        if (evalSlot(depth) > 120) { fail("native: expression too deep"); return; }
        switch (e.kind) {
            case Expr::IntLit: {   // (signed 32-bit arithmetic only: unsigned / 64-bit literals go to the other tiers)
                if (e.wide || e.u32) { fail("native: an unsigned or 64-bit integer literal"); return; }
                asm_.movImmEax((uint32_t)(int32_t)e.ival); return;
            }
            case Expr::Ident: {    // the induction var `i`, an int local, or a scalar `int` param
                if (e.str == idxVar) { asm_.movEaxEsi(); return; }
                auto it = locals.find(e.str);
                if (it != locals.end()) {
                    if (it->second.isFloat) { fail("native: float local '" + e.str + "' in int context (needs a cast)"); return; }
                    asm_.movEaxFromSlot(it->second.off); return;   // eax = [rsp - off]
                }
                const Param* p = param(e.str);
                if (!p || p->type.isPointer() || p->type.base != Type::Int) { fail("native: unsupported int identifier '" + e.str + "'"); return; }
                asm_.movArg(1, paramIndex(e.str)); asm_.movEaxMem(1);   // rcx=&value; eax=[rcx]
                return;
            }
            case Expr::Index: {    // q[<int expr>] — an `int*` param, general integer index
                if (e.args.size() != 2 || e.args[0]->kind != Expr::Ident) { fail("native: bad index expression"); return; }
                const Param* p = param(e.args[0]->str);
                if (!p || !(p->type.base == Type::Int && p->type.ptr == 1)) { fail("native: index base must be int*"); return; }
                if (e.args[1]->kind == Expr::Ident && e.args[1]->str == idxVar) {      // q[i] fast path
                    asm_.movArg(1, paramIndex(e.args[0]->str)); asm_.deref(1);         // rcx = q pointer
                    asm_.movEaxIdx(1);                                                 // eax = [rcx + rsi*4]
                } else {                                                              // q[expr]: index → rax, then [base + rax*4]
                    emitInt(*e.args[1], depth);                                        // eax = index
                    if (!ok) return;
                    asm_.movsxdRaxEax();                                               // rax = (int64)index
                    asm_.movArg(1, paramIndex(e.args[0]->str)); asm_.deref(1);         // rcx = q pointer (rax preserved)
                    asm_.movEaxLoadIdxRax(1);                                          // eax = [rcx + rax*4]
                }
                return;
            }
            case Expr::Unary: {
                if (e.str == "+") { emitInt(*e.args[0], depth); return; }
                if (e.str == "-") { emitInt(*e.args[0], depth); asm_.negEax(); return; }
                if (e.str == "~") { emitInt(*e.args[0], depth); asm_.notEax(); return; }
                if (e.str == "!") {   // (x == 0) ? 1 : 0 — x an int expression (a comparison included)
                    if (!isIntExpr(*e.args[0])) { fail("native: '!' of a float value"); return; }
                    emitInt(*e.args[0], depth); asm_.testEaxEax(); asm_.setccAl(0x94); asm_.movzxEaxAl();
                    return;
                }
                fail("native: int unary '" + e.str + "'"); return;
            }
            case Expr::Cast: {     // (int)x
                if (e.castType.base == Type::Int && e.castType.ptr == 0) {
                    if (isIntExpr(*e.args[0])) emitInt(*e.args[0], depth);      // int→int32 (already int)
                    else { emitFloat(*e.args[0], depth); emitSatF2I(); }        // float→int32, saturating
                    return;
                }
                fail("native: unsupported int cast"); return;
            }
            case Expr::Binary: {
                // A bare int comparison yields 0 / 1 (signed cmp + setcc + zero-extend).
                { uint8_t cc = e.str == "<" ? 0x9C : e.str == "<=" ? 0x9E : e.str == ">" ? 0x9F
                             : e.str == ">=" ? 0x9D : e.str == "==" ? 0x94 : e.str == "!=" ? 0x95 : 0;
                  if (cc && !(isIntExpr(*e.args[0]) && isIntExpr(*e.args[1]))) {
                    // A float comparison as an int value (an `if` condition, `!`): the
                    // same cmpss mask as emitFloat's comparison, its low bit as 0 / 1.
                    uint8_t pred; bool swap;
                    if (!cmpPredicate(e.str, pred, swap)) { fail("native: float comparison"); return; }
                    const int off = evalSlot(depth);
                    emitFloat(*e.args[0], depth); asm_.spillXmm(0, off);       // [off] = L
                    emitFloat(*e.args[1], depth + 1); asm_.reloadXmm(1, off);  // xmm1 = L, xmm0 = R
                    if (swap) { asm_.cmpss(0, 1, pred); asm_.movapsXmm(1, 0); }
                    else       asm_.cmpss(1, 0, pred);
                    asm_.movdEaxFromXmm(1); asm_.andEaxImm(1);                 // eax = (L pred R) ? 1 : 0
                    return;
                  }
                  if (cc) {
                    const int off = evalSlot(depth);
                    emitInt(*e.args[0], depth); asm_.spillEax(off);       // [off] = L
                    emitInt(*e.args[1], depth + 1); asm_.reloadEcx(off);  // ecx = L, eax = R
                    asm_.cmpEcxEax();                                     // flags = L - R
                    asm_.setccAl(cc); asm_.movzxEaxAl();                  // eax = (L cmp R) ? 1 : 0
                    return;
                  } }
                // Shifts (non-commutative, count in cl): L stays in eax, R → cl.
                // The count must be in [0,31] for the CPU's masking to agree with the
                // compiled tier's int64 shift — the fuzzer keeps it there.
                if (e.str == "<<" || e.str == ">>") {
                    const int off = evalSlot(depth);
                    emitInt(*e.args[0], depth); asm_.spillEax(off);       // [off] = L
                    emitInt(*e.args[1], depth + 1); asm_.movEcxEax();     // ecx = R (shift count)
                    asm_.movEaxFromSlot(off);                            // eax = L
                    if (e.str == "<<") asm_.shlEaxCl(); else asm_.sarEaxCl();  // signed >> is arithmetic
                    return;
                }
                // Division / modulo. Matches the compiled tier (which guards /0 → 0
                // and does int64 arithmetic): guard b==0 → 0, special-case b==-1
                // (a/-1 = -a, a%-1 = 0) to avoid the x86 #DE overflow trap, else idiv.
                if (e.str == "/" || e.str == "%") {
                    const bool isMod = e.str == "%";
                    const int off = evalSlot(depth);
                    emitInt(*e.args[0], depth); asm_.spillEax(off);       // [off] = a
                    emitInt(*e.args[1], depth + 1); asm_.movEcxEax();     // ecx = b
                    asm_.movEaxFromSlot(off);                            // eax = a
                    asm_.cmpEcxImm(0); size_t jZero = asm_.jePlaceholder();
                    asm_.cmpEcxImm(-1); size_t jNeg1 = asm_.jePlaceholder();
                    asm_.cdq(); asm_.idivEcx();                          // eax=a/b, edx=a%b
                    if (isMod) asm_.movEaxEdx();                         // remainder → eax
                    size_t jDone = asm_.jmpPlaceholder();
                    asm_.patchHere(jNeg1);                              // b == -1
                    if (isMod) asm_.movImmEax(0); else asm_.negEax();   // a%-1=0 ; a/-1=-a
                    size_t jDone2 = asm_.jmpPlaceholder();
                    asm_.patchHere(jZero);                             // b == 0
                    asm_.movImmEax(0);                                 // matches the compiled tier's guard
                    asm_.patchHere(jDone); asm_.patchHere(jDone2);
                    return;
                }
                const bool add = e.str == "+", sub = e.str == "-", mul = e.str == "*";
                const bool band = e.str == "&", bor = e.str == "|", bxor = e.str == "^";
                if (!add && !sub && !mul && !band && !bor && !bxor) { fail("native: int operator '" + e.str + "'"); return; }
                const int off = evalSlot(depth);
                emitInt(*e.args[0], depth);        // L → eax
                asm_.spillEax(off);               // [rsp-off] = L
                emitInt(*e.args[1], depth + 1);    // R → eax
                asm_.reloadEcx(off);              // ecx = L
                if (add) asm_.addEaxEcx();         // eax = R + L
                else if (mul) asm_.imulEaxEcx();   // eax = R * L
                else if (band) asm_.andEaxEcx();   // eax = R & L
                else if (bor) asm_.orEaxEcx();     // eax = R | L
                else if (bxor) asm_.xorEaxEcx();   // eax = R ^ L
                else asm_.subEcxEaxToEax();        // eax = L - R
                return;
            }
            case Expr::Call: {   // integer min(a,b) / max(a,b) — cmp + cmov (signed)
                if ((e.str == "min" || e.str == "max") && e.args.size() == 2) {
                    const int off = evalSlot(depth);
                    emitInt(*e.args[0], depth); asm_.spillEax(off);       // [off] = a
                    emitInt(*e.args[1], depth + 1); asm_.movEcxEax();     // ecx = b
                    asm_.movEaxFromSlot(off);                            // eax = a
                    asm_.cmpEaxEcx();                                    // flags = a - b
                    if (e.str == "min") asm_.cmovgEaxEcx();              // a > b → eax = b
                    else asm_.cmovlEaxEcx();                             // a < b → eax = b
                    return;
                }
                fail("native: unsupported int call '" + e.str + "'"); return;
            }
            default: fail("native: unsupported int expression"); return;
        }
    }

    // ── statement emitters (the top-level body and loop bodies share these) ──────

    // `p[<index>] = <expr>;` store — the element type picks the evaluation path.
    // `p[i]` uses the fast rsi addressing; any other index is computed into rax.
    bool emitStore(const Expr& lhs, const Expr& rhs) {
        if (lhs.args.size() != 2 || lhs.args[0]->kind != Expr::Ident) { err = "native: bad store target"; return false; }
        const Param* p = param(lhs.args[0]->str);
        if (!p || p->type.ptr != 1 || (p->type.base != Type::Float && p->type.base != Type::Int)) {
            err = "native: store base must be float* or int*"; return false;
        }
        const int pIdx = paramIndex(lhs.args[0]->str);
        const bool isInt = p->type.base == Type::Int;
        const bool fastIdx = lhs.args[1]->kind == Expr::Ident && lhs.args[1]->str == idxVar;

        if (fastIdx) {
            // Evaluate the value FIRST, then load the base pointer into rdx — keeps rdx
            // free during eval so an `idiv` inside the expression can't clobber it.
            const int slot = evalSlot(0);
            if (isInt) {
                emitInt(rhs, 0); if (!ok) { err = err.empty() ? "native: unsupported store expression" : err; return false; }
                asm_.spillEax(slot);
                asm_.movArg(2, pIdx); asm_.deref(2);                   // rdx = base
                asm_.movEaxFromSlot(slot);
                asm_.movStoreIdxEax(2);                                // [rdx + rsi*4] = eax
            } else {
                emitFloat(rhs, 0); if (!ok) { err = err.empty() ? "native: unsupported store expression" : err; return false; }
                asm_.spillXmm(0, slot);
                asm_.movArg(2, pIdx); asm_.deref(2);                   // rdx = base
                asm_.reloadXmm(0, slot);
                asm_.movssStoreIdx(2, 0);                              // [rdx + rsi*4] = xmm0
            }
            return true;
        }

        // General index: compute the index first (→ rax at evalSlot(0)), then the value
        // at depth 1 (its scratch sits above evalSlot(0), so the index survives).
        const int idxSlot = evalSlot(0);
        emitInt(*lhs.args[1], 0); if (!ok) { err = err.empty() ? "native: bad store index" : err; return false; }
        asm_.spillEax(idxSlot);                                        // [idxSlot] = index
        if (isInt) {
            emitInt(rhs, 1); if (!ok) { err = err.empty() ? "native: unsupported store expression" : err; return false; }
            asm_.movEcxEax();                                          // ecx = value
            asm_.movEaxFromSlot(idxSlot); asm_.movsxdRaxEax();        // rax = (int64)index
            asm_.movArg(2, pIdx); asm_.deref(2);                      // rdx = base
            asm_.movStoreEcxIdxRax(2);                                // [rdx + rax*4] = ecx
        } else {
            emitFloat(rhs, 1); if (!ok) { err = err.empty() ? "native: unsupported store expression" : err; return false; }
            asm_.movEaxFromSlot(idxSlot); asm_.movsxdRaxEax();       // rax = (int64)index; value stays in xmm0
            asm_.movArg(2, pIdx); asm_.deref(2);                     // rdx = base
            asm_.movssStoreIdxRax(2, 0);                             // movss [rdx + rax*4], xmm0
        }
        return true;
    }

    // An assignment / compound-assignment / ++/-- used as a statement (this also
    // handles the loop-increment expression).
    bool emitAssignExpr(const Expr& e) {
        if (e.kind == Expr::Unary && (e.str == "pre++" || e.str == "post++" || e.str == "pre--" || e.str == "post--")) {
            auto it = e.args[0]->kind == Expr::Ident ? locals.find(e.args[0]->str) : locals.end();
            if (it == locals.end() || it->second.isFloat) { err = "native: ++/-- needs an int local"; return false; }
            asm_.movEaxFromSlot(it->second.off);
            asm_.addEaxImm((e.str == "pre++" || e.str == "post++") ? 1 : -1);
            asm_.spillEax(it->second.off);
            return true;
        }
        if (e.kind != Expr::Assign || e.args.size() != 2) { err = "native: statement must be an assignment or ++/--"; return false; }
        const Expr& lhs = *e.args[0];
        const Expr& rhs = *e.args[1];
        const std::string& op = e.str;

        if (lhs.kind == Expr::Index) {   // p[i] = expr  (compound stores unsupported)
            if (op != "=") { err = "native: compound store not supported"; return false; }
            return emitStore(lhs, rhs);
        }
        if (lhs.kind != Expr::Ident) { err = "native: unsupported assignment target"; return false; }
        auto it = locals.find(lhs.str);
        if (it == locals.end()) { err = "native: assignment to non-local '" + lhs.str + "'"; return false; }
        const Local& L = it->second;
        if (L.isFloat) {
            if (op == "=") { emitFloat(rhs, 0); if (!ok) return false; asm_.spillXmm(0, L.off); return true; }
            uint8_t opc = op == "+=" ? 0x58 : op == "-=" ? 0x5C : op == "*=" ? 0x59 : op == "/=" ? 0x5E : 0;
            if (!opc) { err = "native: unsupported float compound op"; return false; }
            emitFloat(rhs, 0); if (!ok) return false;   // xmm0 = rhs
            asm_.reloadXmm(1, L.off);                    // xmm1 = local
            asm_.arithXmm(opc, 1, 0);                    // xmm1 = local op rhs
            asm_.spillXmm(1, L.off);
            return true;
        }
        if (op == "=") { emitInt(rhs, 0); if (!ok) return false; asm_.spillEax(L.off); return true; }
        emitInt(rhs, 0); if (!ok) return false;          // eax = rhs
        asm_.movEcxEax();                                // ecx = rhs
        asm_.movEaxFromSlot(L.off);                      // eax = local
        if (op == "+=") asm_.addEaxEcx();                // eax = local + rhs
        else if (op == "-=") asm_.subEaxEcx();           // eax = local - rhs
        else if (op == "*=") asm_.imulEaxEcx();          // eax = local * rhs
        else { err = "native: unsupported int compound op"; return false; }
        asm_.spillEax(L.off);
        return true;
    }

    // Jump (patch sites appended to `to`) when condition `c` evaluates to `sense`.
    // `&&` and `||` short-circuit exactly as C does: the right side is not evaluated
    // (and so its loads not performed) when the left side decides.
    void emitBranch(const Expr& c, bool sense, std::vector<size_t>& to) {
        if (!ok) return;
        if (c.kind == Expr::Binary && c.args.size() == 2 && (c.str == "&&" || c.str == "||")) {
            const bool isAnd = c.str == "&&";
            if (sense != isAnd) {          // && to false / || to true: either side decides
                emitBranch(*c.args[0], sense, to); emitBranch(*c.args[1], sense, to);
            } else {                       // && to true / || to false: both sides needed
                std::vector<size_t> skip;
                emitBranch(*c.args[0], !sense, skip);
                emitBranch(*c.args[1], sense, to);
                for (size_t at : skip) asm_.patchHere(at);
            }
            return;
        }
        if (c.kind == Expr::Unary && c.str == "!" && c.args.size() == 1) { emitBranch(*c.args[0], !sense, to); return; }
        if (!isIntExpr(c)) { fail("native: if condition must be an int value or a comparison"); return; }
        emitInt(c, 0); if (!ok) return;
        asm_.testEaxEax();
        to.push_back(sense ? asm_.jnePlaceholder() : asm_.jePlaceholder());
    }

    // A single body statement (recursively used for loop bodies).
    bool emitStmt(const Stmt& s) {
        switch (s.kind) {
            case Stmt::VarDecl: {
                auto it = locals.find(s.name);
                if (it == locals.end()) { err = "native: unexpected local declaration"; return false; }
                const Local& L = it->second;
                if (L.isFloat) { emitFloat(*s.expr, 0); if (!ok) { err = err.empty() ? "native: bad local init" : err; return false; } asm_.spillXmm(0, L.off); }
                else           { emitInt(*s.expr, 0);   if (!ok) { err = err.empty() ? "native: bad local init" : err; return false; } asm_.spillEax(L.off); }
                return true;
            }
            case Stmt::ExprStmt:
                if (!s.expr) { err = "native: empty statement"; return false; }
                return emitAssignExpr(*s.expr);
            case Stmt::For: return emitFor(s);
            case Stmt::Block:
                for (const StmtPtr& b : s.body) if (!emitStmt(*b) || !ok) return false;
                return true;
            case Stmt::If: {   // if (c) { … } [else { … }] — short-circuit && / ||, as C
                if (!s.expr) { err = "native: if without a condition"; return false; }
                std::vector<size_t> toElse;
                emitBranch(*s.expr, false, toElse);
                if (!ok) { if (err.empty()) err = "native: unsupported if condition"; return false; }
                for (const StmtPtr& b : s.body) if (!emitStmt(*b) || !ok) return false;
                if (s.elseBody.empty()) { for (size_t at : toElse) asm_.patchHere(at); return true; }
                const size_t toEnd = asm_.jmpPlaceholder();
                for (size_t at : toElse) asm_.patchHere(at);
                for (const StmtPtr& b : s.elseBody) if (!emitStmt(*b) || !ok) return false;
                asm_.patchHere(toEnd);
                return true;
            }
            default: err = "native: unsupported statement in body"; return false;
        }
    }

    // A bounded for-loop: `for (int j = init; j < bound; ++j) { … }` (also `<=`).
    // The loop var and any accumulators live in red-zone slots, so nothing needs
    // to survive in a register across iterations.
    bool emitFor(const Stmt& s) {
        if (!s.forInit || s.forInit->kind != Stmt::VarDecl) { err = "native: for-init must declare an int loop var"; return false; }
        const Stmt& init = *s.forInit;
        auto it = locals.find(init.name);
        if (it == locals.end() || it->second.isFloat || !init.expr) { err = "native: for loop var must be an int local"; return false; }
        const int jOff = it->second.off;
        emitInt(*init.expr, 0); if (!ok) return false; asm_.spillEax(jOff);   // j = init

        if (!s.forCond || s.forCond->kind != Expr::Binary || s.forCond->args.size() != 2) { err = "native: for-cond must be a comparison"; return false; }
        bool le;
        if (s.forCond->str == "<") le = false;
        else if (s.forCond->str == "<=") le = true;
        else { err = "native: for-cond must be `<` or `<=`"; return false; }

        const size_t top = asm_.code.size();
        emitInt(*s.forCond->args[0], 0); if (!ok) return false;   // eax = L
        asm_.spillEax(evalSlot(0));
        emitInt(*s.forCond->args[1], 1); if (!ok) return false;   // eax = R
        asm_.reloadEcx(evalSlot(0));                              // ecx = L
        asm_.cmpEcxEax();                                         // flags = L - R
        const size_t exitJmp = le ? asm_.jgPlaceholder() : asm_.jgePlaceholder();  // exit when !(L < / <= R)

        const std::vector<StmtPtr>& bodyStmts =
            (s.body.size() == 1 && s.body[0]->kind == Stmt::Block) ? s.body[0]->body : s.body;
        for (const StmtPtr& bs : bodyStmts) { if (!emitStmt(*bs)) return false; if (!ok) return false; }

        if (s.forIncr) { if (!emitAssignExpr(*s.forIncr)) return false; }
        asm_.jmpBackTo(top);
        asm_.patchRel32(exitJmp, asm_.code.size());
        return true;
    }

    // ── lane-vectorized thread loop ─────────────────────────────────────────────
    // Consecutive threads one per lane — eight per AVX pass on hosts with AVX2, four
    // per SSE pass otherwise — for bodies made only of float locals, `p[col (+ off)] =
    // <float expr>` stores and local updates over float params, p[col (+ off)] loads,
    // literals, + - * /, unary -, sqrtf, fabsf, fminf / fmaxf (and float min/max),
    // float comparisons and `?:` on them. Each packed instruction is the per-lane twin
    // of the scalar code above, in the same order, so every lane's result is
    // bit-identical to running that thread alone. Threads still in range of the guard
    // but not filling the lanes, and kernels outside this set, run in the scalar loop
    // that follows.
    // Values live in xmm/ymm 0..5 (volatile under both ABIs). The loop's own slots sit
    // below the scalar code's 128 bytes (System V: in kVecFrame bytes the loop reserves
    // with `sub rsp`; Win64: in the larger fixed frame), upward from kVecSlot0: the
    // lane limit, one 8-byte slot per invariant offset of `p[col + off]` accesses,
    // then one 16/32-byte slot per local.
    static constexpr int kVecSlot0 = 136;
    int vecSlotMax() const { return asm_.win64 ? kWinFrame - 40 : kVecFrame; }
    std::vector<std::pair<const Expr*, int>> voffs;   // offset expression → its slot
    static constexpr int kVecRegs = 6;
    std::unordered_map<std::string, int> vlocals;   // float or int local → slot offset
    std::unordered_map<std::string, bool> vlocalInt; // local → is int
    bool vIntLocal(const std::string& n) const { auto it = vlocalInt.find(n); return it != vlocalInt.end() && it->second; }
    // pmulld / pminsd / pmaxsd: SSE4.1 at four lanes (AVX2 at eight is checked already).
    bool vHasSse41() const { static const bool v = vgre::cpu::supports("sse4.1"); return asm_.pw >= 8 || v; }
    bool vok = true;
    void vfail() { vok = false; }
    // Inside an `if` (8 lanes only): the slot holding the active-lane mask (0: all
    // lanes active). Loads and stores are masked by it, local updates blended.
    int vmaskSlot = 0;
    // The active mask is known to have a lane set (an `if` body that was not skipped, a
    // loop iteration): a uniform load there is one that thread performs, so it is safe.
    // Not so for the right side of && / ||, evaluated for lanes that may all be off.
    bool vmaskNonEmpty = true;
    int vnext = 0;   // next free vector slot
    int vallocSlot() {
        const int at = vnext; vnext += 4 * asm_.pw;
        if (at > vecSlotMax()) { vfail(); return kVecSlot0; }
        return at;
    }

    // Integer expression fixed for a whole call (a guard bound; with allowRow, an
    // access offset): literals, int scalar params, the row index, + - * of them.
    bool invariantInt(const Expr& e, bool allowRow = false) const {
        switch (e.kind) {
            case Expr::IntLit: return !e.wide;
            case Expr::Ident: {
                if (allowRow && !rowVar.empty() && e.str == rowVar) return true;
                if (e.str == idxVar || locals.count(e.str)) return false;
                const Param* p = param(e.str);
                return p && !p->type.isPointer() && p->type.base == Type::Int;
            }
            case Expr::Unary: return e.str == "-" && e.args.size() == 1 && invariantInt(*e.args[0], allowRow);
            case Expr::Binary:
                return (e.str == "+" || e.str == "-" || e.str == "*") && e.args.size() == 2 &&
                       invariantInt(*e.args[0], allowRow) && invariantInt(*e.args[1], allowRow);
            default: return false;
        }
    }
    // A lane-contiguous index: `col` (off = null) or `col + off` / `off + col` with an
    // invariant off — the four lanes touch four consecutive elements.
    // An int expression with the same value in every lane of a pass: invariant terms,
    // the row index and the induction variables of vector `for` loops, combined by the
    // scalar int operators (evaluated once per pass with emitInt).
    std::vector<std::string> vuniform;   // live vector-loop induction variables
    bool uniformInt(const Expr& e) const {
        switch (e.kind) {
            case Expr::IntLit: return !e.wide && !e.u32;
            case Expr::Ident: {
                if (e.str == idxVar || vlocals.count(e.str)) return false;
                if ((!rowVar.empty() && e.str == rowVar) ||
                    std::find(vuniform.begin(), vuniform.end(), e.str) != vuniform.end()) return true;
                if (locals.count(e.str)) return false;
                const Param* p = param(e.str);
                return p && !p->type.isPointer() && p->type.base == Type::Int;
            }
            case Expr::Unary: return (e.str == "-" || e.str == "~") && e.args.size() == 1 && uniformInt(*e.args[0]);
            case Expr::Binary: {
                static const char* ops[] = {"+", "-", "*", "/", "%", "&", "|", "^", "<<", ">>"};
                bool known = false;
                for (const char* o : ops) known |= e.str == o;
                return known && e.args.size() == 2 && uniformInt(*e.args[0]) && uniformInt(*e.args[1]);
            }
            default: return false;
        }
    }
    bool colIndex(const Expr& ix, const Expr*& off) const {
        off = nullptr;
        if (ix.kind == Expr::Ident && ix.str == idxVar) return true;
        if (ix.kind != Expr::Binary || ix.str != "+" || ix.args.size() != 2) return false;
        for (int s = 0; s < 2; ++s) {
            const Expr& c = *ix.args[s]; const Expr& o = *ix.args[1 - s];
            if (c.kind == Expr::Ident && c.str == idxVar && uniformInt(o)) { off = &o; return true; }
        }
        return false;
    }
    int vslot0 = 0;   // the lane-limit slot; offset slots follow it
    int offSlot(const Expr* off) {   // the slot of an offset expression, allocated on first use
        for (auto& p : voffs) if (p.first == off) return p.second;
        const int at = vslot0 + 8 * (int)(voffs.size() + 1);
        if (at > vecSlotMax()) { vfail(); return 0; }
        voffs.push_back({off, at});
        return at;
    }
    void collectOffsets(const Expr& e) {   // pre-pass over a vectorizable body
        if (e.kind == Expr::Index && e.args.size() == 2) {
            const Expr* off;
            if (colIndex(*e.args[1], off) && off && invariantInt(*off, true)) offSlot(off);
        }
        for (const auto& a : e.args) if (a) collectOffsets(*a);
    }

    // rax = col + off for a lane-contiguous access with an offset: a call-invariant
    // offset from its slot, a per-pass one (loop variable) evaluated here.
    void vaddr(const Expr* off) {
        if (!off) return;
        if (invariantInt(*off, true)) asm_.movEaxFromSlot(offSlot(off));
        else emitInt(*off, 0);
        asm_.addEaxEsi(); asm_.movsxdRaxEax();   // the C index `col + off` (an int), sign-extended
    }
    // Register r = p[index] for a float* (wantInt false) / int* param: the lanes'
    // consecutive elements (col + off), or one element the same for every lane
    // (a uniform index), broadcast.
    void vloadIndex(const Expr& e, bool wantInt, int r) {
        const Param* p = (e.args.size() == 2 && e.args[0]->kind == Expr::Ident) ? param(e.args[0]->str) : nullptr;
        if (!p || p->type.base != (wantInt ? Type::Int : Type::Float) || p->type.ptr != 1) { vfail(); return; }
        const Expr* off = nullptr;
        if (colIndex(*e.args[1], off)) {
            vaddr(off);
            asm_.movArg(1, paramIndex(e.args[0]->str)); asm_.deref(1);
            vload(r, off != nullptr);
            return;
        }
        if (!uniformInt(*e.args[1]) || (vmaskSlot && !vmaskNonEmpty)) { vfail(); return; }   // (it could read past the data)
        emitInt(*e.args[1], 0); asm_.movsxdRaxEax();
        asm_.movArg(1, paramIndex(e.args[0]->str)); asm_.deref(1);
        asm_.broadcastLoadIdxRax(r, 1);
    }
    // Register r = the lanes at [rcx + (rax or rsi)*4]; masked inside an `if`.
    void vload(int r, bool idxRax) {
        if (vmaskSlot) { asm_.movupsLoadSlot(r, vmaskSlot); asm_.vmaskLoad(r, r, 1, idxRax); }
        else if (idxRax) asm_.movupsLoadIdxRax(r, 1);
        else asm_.movupsLoadIdx(r, 1);
    }
    void vconst(uint32_t bits, int r) { asm_.movImmEax(bits); asm_.movdP(r); asm_.broadcastLane0(r); }

    // Every lane of a float expression into vector register r; may clobber xmm r+1.., never below r.
    void vexpr(const Expr& e, int r) {
        if (!vok) return;
        if (r >= kVecRegs) { vfail(); return; }
        switch (e.kind) {
            case Expr::FloatLit: { float f = (float)e.fval; uint32_t b; std::memcpy(&b, &f, 4); vconst(b, r); return; }
            case Expr::IntLit: {
                if (e.wide) { vfail(); return; }
                float f = (float)e.ival; uint32_t b; std::memcpy(&b, &f, 4); vconst(b, r); return;
            }
            case Expr::Ident: {
                auto it = vlocals.find(e.str);
                if (it != vlocals.end()) {
                    if (vIntLocal(e.str)) { vfail(); return; }   // the scalar code needs a cast too
                    asm_.movupsLoadSlot(r, it->second); return;
                }
                const Param* p = param(e.str);
                if (!p || p->type.isPointer() || p->type.base != Type::Float) { vfail(); return; }
                asm_.movArg(1, paramIndex(e.str)); asm_.broadcastLoad(r, 1);
                return;
            }
            case Expr::Index: vloadIndex(e, false, r); return;   // q[col (+ off)] or q[uniform] on a float* param
            case Expr::Unary: {
                if (e.str == "+") { vexpr(*e.args[0], r); return; }
                if (e.str != "-" || r + 1 >= kVecRegs) { vfail(); return; }
                vexpr(*e.args[0], r);
                vconst(0x80000000u, r + 1); asm_.arithPs(0x57, r, r + 1);   // flip the sign bit (xorps)
                return;
            }
            case Expr::Cast:   // (float) of a float expression is a no-op; of an int one, cvtdq2ps (= cvtsi2ss per lane)
                if (e.castType.base != Type::Float || e.castType.ptr != 0) { vfail(); return; }
                if (isIntExpr(*e.args[0])) { ivexpr(*e.args[0], r); if (vok) asm_.cvtdq2ps(r); return; }
                vexpr(*e.args[0], r); return;
            case Expr::Call: {
                if (e.args.size() == 1 && e.str == "sqrtf") { vexpr(*e.args[0], r); asm_.arithPs(0x51, r, r); return; }
                if (e.args.size() == 1 && e.str == "fabsf") {
                    if (r + 1 >= kVecRegs) { vfail(); return; }
                    vexpr(*e.args[0], r); vconst(0x7fffffffu, r + 1); asm_.arithPs(0x54, r, r + 1); return;
                }
                if (e.args.size() == 2 && (e.str == "fmaxf" || e.str == "fminf" || e.str == "fmax" ||
                                           e.str == "fmin" || e.str == "max" || e.str == "min")) {
                    // (a==b || isnan(b)) ? a : {max,min}ps(a,b) — the scalar blend, per lane
                    if (r + 3 >= kVecRegs) { vfail(); return; }
                    const bool isMax = e.str == "fmaxf" || e.str == "fmax" || e.str == "max";
                    const int a = r, b = r + 1, m = r + 2, keep = r + 3;
                    vexpr(*e.args[0], a); vexpr(*e.args[1], b);
                    asm_.movapsP(m, a); asm_.arithPs(isMax ? 0x5F : 0x5D, m, b);
                    asm_.movapsP(keep, a); asm_.cmpps(keep, b, 0);       // a == b
                    asm_.cmpps(b, b, 3);                                  // isnan(b)
                    asm_.arithPs(0x56, keep, b);                          // keep |= isnan(b)
                    asm_.arithPs(0x54, a, keep); asm_.arithPs(0x55, keep, m); asm_.arithPs(0x56, a, keep);
                    return;
                }
                vfail(); return;
            }
            case Expr::Binary: {
                uint8_t pred; bool swap;
                if (cmpPredicate(e.str, pred, swap)) {   // 1.0f / 0.0f per lane
                    if (r + 1 >= kVecRegs) { vfail(); return; }
                    vmask(e, pred, swap, r);
                    vconst(0x3f800000u, r + 1); asm_.arithPs(0x54, r, r + 1);
                    return;
                }
                const uint8_t opc = e.str == "+" ? 0x58 : e.str == "-" ? 0x5C : e.str == "*" ? 0x59 : e.str == "/" ? 0x5E : 0;
                if (!opc || r + 1 >= kVecRegs) { vfail(); return; }
                vexpr(*e.args[0], r); vexpr(*e.args[1], r + 1);
                asm_.arithPs(opc, r, r + 1);   // L op R
                return;
            }
            case Expr::Ternary: {   // (<float cmp>) ? t : e — mask blend
                const Expr& c = *e.args[0];
                uint8_t pred; bool swap;
                if (c.kind != Expr::Binary || c.args.size() != 2 || !cmpPredicate(c.str, pred, swap) ||
                    r + 2 >= kVecRegs) { vfail(); return; }
                vmask(c, pred, swap, r);
                vexpr(*e.args[1], r + 1); vexpr(*e.args[2], r + 2);
                asm_.arithPs(0x54, r + 1, r);   // t & mask
                asm_.arithPs(0x55, r, r + 2);   // ~mask & e
                asm_.arithPs(0x56, r, r + 1);
                return;
            }
            default: vfail(); return;
        }
    }
    // Every lane of a 32-bit int expression into vector register r — the per-lane twin
    // of emitInt for: literals, the thread index (col + lane), int locals and params,
    // int* loads at col (+ off), unary + - ~, + - * & | ^ (wrapping), shifts by a
    // literal count (masked to 5 bits, as the CPU masks cl), signed comparisons → 0/1,
    // int min/max. Division, modulo and float→int casts stay scalar.
    void ivexpr(const Expr& e, int r) {
        if (!vok) return;
        if (r >= kVecRegs) { vfail(); return; }
        switch (e.kind) {
            case Expr::IntLit:
                if (e.wide || e.u32) { vfail(); return; }
                vconst((uint32_t)(int32_t)e.ival, r); return;
            case Expr::Ident: {
                if (e.str == idxVar) {   // col + {0, 1, 2, ...}
                    if (r + 1 >= kVecRegs) { vfail(); return; }
                    static const int32_t iota[16] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
                    asm_.movdEsiP(r); asm_.broadcastLane0(r);
                    asm_.movabsRax((uint64_t)(uintptr_t)iota); asm_.movupsLoadRax(r + 1);
                    asm_.intOp(0xFE, r, r + 1);
                    return;
                }
                auto it = vlocals.find(e.str);
                if (it != vlocals.end()) {
                    if (!vIntLocal(e.str)) { vfail(); return; }
                    asm_.movupsLoadSlot(r, it->second); return;
                }
                if (locals.count(e.str)) {   // the row index or a vector-loop variable: one value, every lane
                    if (!uniformInt(e)) { vfail(); return; }
                    asm_.movEaxFromSlot(locals.at(e.str).off); asm_.movdP(r); asm_.broadcastLane0(r);
                    return;
                }
                const Param* p = param(e.str);
                if (!p || p->type.isPointer() || p->type.base != Type::Int) { vfail(); return; }
                asm_.movArg(1, paramIndex(e.str)); asm_.broadcastLoad(r, 1);
                return;
            }
            case Expr::Index: vloadIndex(e, true, r); return;
            case Expr::Unary: {
                if (e.args.size() != 1) { vfail(); return; }
                if (e.str == "+") { ivexpr(*e.args[0], r); return; }
                if ((e.str != "-" && e.str != "~") || r + 1 >= kVecRegs) { vfail(); return; }
                ivexpr(*e.args[0], r);
                if (e.str == "-") { asm_.intOp(0xEF, r + 1, r + 1); asm_.intOp(0xFA, r + 1, r); asm_.movapsP(r, r + 1); }   // 0 - x
                else { asm_.intOp(0x76, r + 1, r + 1); asm_.intOp(0xEF, r, r + 1); }                                     // x ^ ~0
                return;
            }
            case Expr::Cast:
                if (e.castType.base != Type::Int || e.castType.ptr != 0 || !isIntExpr(*e.args[0])) { vfail(); return; }
                ivexpr(*e.args[0], r); return;
            case Expr::Binary: {
                if (e.args.size() != 2) { vfail(); return; }
                const std::string& o = e.str;
                if (o == "<<" || o == ">>") {
                    const Expr& c = *e.args[1];
                    if (c.kind != Expr::IntLit || c.wide || c.u32) { vfail(); return; }
                    ivexpr(*e.args[0], r);
                    asm_.shiftImm(o == "<<" ? 6 : 4, r, (uint8_t)(c.ival & 31));
                    return;
                }
                const bool cmp = o == "<" || o == "<=" || o == ">" || o == ">=" || o == "==" || o == "!=";
                if (cmp) {
                    if (!isIntExpr(*e.args[0]) || !isIntExpr(*e.args[1]) || r + 2 >= kVecRegs) { vfail(); return; }
                    const bool neg = ivcmp(e, r);
                    asm_.shiftImm(2, r, 31);   // all-ones → 1
                    if (neg) { vconst(1u, r + 1); asm_.intOp(0xEF, r, r + 1); }
                    return;
                }
                const uint8_t opc = o == "+" ? 0xFE : o == "-" ? 0xFA : o == "&" ? 0xDB : o == "|" ? 0xEB : o == "^" ? 0xEF : 0;
                const bool mul = o == "*";
                if ((!opc && !mul) || (mul && !vHasSse41()) || r + 1 >= kVecRegs) { vfail(); return; }
                ivexpr(*e.args[0], r); ivexpr(*e.args[1], r + 1);
                if (mul) asm_.intOp38(0x40, r, r + 1); else asm_.intOp(opc, r, r + 1);
                return;
            }
            case Expr::Call:
                if ((e.str == "min" || e.str == "max") && e.args.size() == 2 && isIntExpr(e) && vHasSse41() && r + 1 < kVecRegs) {
                    ivexpr(*e.args[0], r); ivexpr(*e.args[1], r + 1);
                    asm_.intOp38(e.str == "min" ? 0x39 : 0x3D, r, r + 1);
                    return;
                }
                vfail(); return;
            default: vfail(); return;
        }
    }

    // Int comparison of int operands: a mask in r that is either the comparison or, when
    // this returns true, its negation (<=, >=, != are the negations of >, <, ==).
    bool ivcmp(const Expr& e, int r) {
        const std::string& o = e.str;
        ivexpr(*e.args[0], r); ivexpr(*e.args[1], r + 1);
        if (o == ">" || o == "<=") asm_.intOp(0x66, r, r + 1);                              // L > R
        else if (o == "<" || o == ">=") { asm_.intOp(0x66, r + 1, r); asm_.movapsP(r, r + 1); }   // R > L
        else asm_.intOp(0x76, r, r + 1);                                                    // L == R
        return o == "<=" || o == ">=" || o == "!=";
    }
    void vnot(int r) { asm_.intOp(0x76, r + 1, r + 1); asm_.arithPs(0x57, r, r + 1); }   // r ^= all-ones; clobbers r+1

    // An `if` condition as a lane mask (all-ones where true) in register r. `&&` / `||`
    // evaluate their right side with the lanes the left side has not decided, so its
    // loads are masked exactly as C's short-circuit skips them.
    void vcond(const Expr& c, int r) {
        if (!vok) return;
        if (r + 3 >= kVecRegs) { vfail(); return; }
        if (c.kind == Expr::Binary && c.args.size() == 2 && (c.str == "&&" || c.str == "||")) {
            const bool isAnd = c.str == "&&";
            vcond(*c.args[0], r);
            if (!vok) return;
            const int vmark = vnext;   // these slots are dead once the condition is built
            const int lslot = vallocSlot(), rest = vallocSlot();
            asm_.movupsStoreSlot(r, lslot);                         // L
            if (!isAnd) vnot(r);                                    // lanes still open: L (&&) / !L (||)
            if (vmaskSlot) { asm_.movupsLoadSlot(r + 1, vmaskSlot); asm_.arithPs(0x54, r, r + 1); }
            asm_.movupsStoreSlot(r, rest);
            const int saved = vmaskSlot; const bool savedNE = vmaskNonEmpty;
            vmaskSlot = rest; vmaskNonEmpty = false;
            vcond(*c.args[1], r);                                   // R, its loads masked
            vmaskSlot = saved; vmaskNonEmpty = savedNE;
            asm_.movupsLoadSlot(r + 1, lslot);
            asm_.arithPs(isAnd ? 0x54 : 0x56, r, r + 1);            // L && R / L || R
            vnext = vmark;
            return;
        }
        if (c.kind == Expr::Unary && c.str == "!" && c.args.size() == 1) { vcond(*c.args[0], r); vnot(r); return; }
        uint8_t pred; bool swap;
        if (c.kind == Expr::Binary && c.args.size() == 2 && cmpPredicate(c.str, pred, swap) &&
            !(isIntExpr(*c.args[0]) && isIntExpr(*c.args[1]))) { vmask(c, pred, swap, r); return; }   // float compare
        if (c.kind == Expr::Binary && c.args.size() == 2 && (c.str == "<" || c.str == "<=" || c.str == ">" ||
            c.str == ">=" || c.str == "==" || c.str == "!=")) {
            if (ivcmp(c, r)) vnot(r);
            return;
        }
        if (!isIntExpr(c)) { vfail(); return; }
        ivexpr(c, r);                                               // int value: != 0
        asm_.intOp(0xEF, r + 1, r + 1); asm_.intOp(0x76, r, r + 1); vnot(r);
    }

    // The compare mask of `L pred R` (operands as floats) into register r; clobbers r+1.
    void vmask(const Expr& c, uint8_t pred, bool swap, int r) {
        vexpr(*c.args[0], r); vexpr(*c.args[1], r + 1);
        if (swap) { asm_.cmpps(r + 1, r, pred); asm_.movapsP(r, r + 1); }   // R pred L
        else asm_.cmpps(r, r + 1, pred);                                       // L pred R
    }

    // Store register 0 into a local's slot: whole inside straight-line code, only the
    // active lanes inside an `if` (the others keep their value). Clobbers 1, 2.
    void vsetLocal(int slot) {
        if (vmaskSlot) {
            asm_.movupsLoadSlot(1, slot); asm_.movupsLoadSlot(2, vmaskSlot);
            asm_.arithPs(0x54, 0, 2); asm_.arithPs(0x55, 2, 1); asm_.arithPs(0x56, 0, 2);   // (new & m) | (old & ~m)
        }
        asm_.movupsStoreSlot(0, slot);
    }
    bool vstmts(const std::vector<StmtPtr>& ss) {
        for (const StmtPtr& b : ss) if (!vstmt(*b) || !vok) return false;
        return true;
    }
    bool vstmt(const Stmt& s) {
        if (s.kind == Stmt::Block) return vstmts(s.body);
        if (s.kind == Stmt::For) {   // a loop with a scalar loop variable (uniform or masked trip count)
            if (!s.forInit || s.forInit->kind != Stmt::VarDecl || !s.forInit->expr || !s.forCond || !s.forIncr) return false;
            const std::string& j = s.forInit->name;
            auto lj = locals.find(j);
            if (lj == locals.end() || lj->second.isFloat || !uniformInt(*s.forInit->expr)) return false;
            vuniform.push_back(j);
            struct Pop { std::vector<std::string>& v; ~Pop() { v.pop_back(); } } pop{vuniform};
            const Expr& c = *s.forCond;
            if (c.kind != Expr::Binary || c.args.size() != 2 || (c.str != "<" && c.str != "<=")) return false;
            const bool uniformTrip = uniformInt(*c.args[0]) && uniformInt(*c.args[1]);
            const Expr& inc = *s.forIncr;   // j++ / ++j / j-- / --j / j += u / j -= u
            const bool incOk =
                (inc.kind == Expr::Unary && inc.args.size() == 1 && inc.args[0]->kind == Expr::Ident && inc.args[0]->str == j &&
                 (inc.str == "pre++" || inc.str == "post++" || inc.str == "pre--" || inc.str == "post--")) ||
                (inc.kind == Expr::Assign && inc.args.size() == 2 && inc.args[0]->kind == Expr::Ident && inc.args[0]->str == j &&
                 (inc.str == "+=" || inc.str == "-=") && uniformInt(*inc.args[1]));
            if (!incOk) return false;
            for (const StmtPtr& b : s.body) if (b->kind == Stmt::VarDecl) return false;   // (the scalar code has no slot for them)
            if (!uniformTrip) {
                // A trip count that differs between lanes (`j < i`, `j < m[i]`): j stays one
                // scalar; the loop runs while any lane is still in it. A lane's mask bit is
                // cleared the first time its condition fails and never set again (the
                // scalar loop exits there), and the body runs under that mask.
                if (asm_.pw < 8) return false;   // masked loads/stores
                const int vmark = vnext;
                struct Restore { int& v; int m; ~Restore() { v = m; } } restore{vnext, vmark};
                const int lm = vallocSlot(); if (!vok) return false;
                emitInt(*s.forInit->expr, 0); if (!ok) return false; asm_.spillEax(lj->second.off);
                if (vmaskSlot) asm_.movupsLoadSlot(0, vmaskSlot); else asm_.intOp(0x76, 0, 0);   // enclosing mask / all lanes
                asm_.movupsStoreSlot(0, lm);
                const int saved = vmaskSlot; const bool savedNE = vmaskNonEmpty;
                vmaskSlot = lm; vmaskNonEmpty = true;   // every iteration that runs has a lane in it
                const size_t top = asm_.code.size();
                vcond(c, 0);
                asm_.movupsLoadSlot(1, lm); asm_.arithPs(0x54, 0, 1);
                asm_.movupsStoreSlot(0, lm);
                asm_.vtestps(0, 0); const size_t exitJmp = asm_.jePlaceholder();   // no lane left
                const bool okBody = vok && vstmts(s.body);
                vmaskSlot = saved; vmaskNonEmpty = savedNE;
                if (!okBody || !emitAssignExpr(inc) || !ok) return false;
                asm_.jmpBackTo(top);
                asm_.patchHere(exitJmp);
                return true;
            }
            // The scalar loop's code, on j's scalar slot: init, test, body, step.
            emitInt(*s.forInit->expr, 0); if (!ok) return false; asm_.spillEax(lj->second.off);
            const size_t top = asm_.code.size();
            emitInt(*c.args[0], 0); if (!ok) return false;
            asm_.spillEax(evalSlot(0));
            emitInt(*c.args[1], 1); if (!ok) return false;
            asm_.reloadEcx(evalSlot(0)); asm_.cmpEcxEax();
            const size_t exitJmp = c.str == "<=" ? asm_.jgPlaceholder() : asm_.jgePlaceholder();
            if (!vstmts(s.body)) return false;
            if (!emitAssignExpr(inc) || !ok) return false;
            asm_.jmpBackTo(top);
            asm_.patchHere(exitJmp);
            return true;
        }
        if (s.kind == Stmt::If) {
            if (asm_.pw < 8 || !s.expr) return false;   // masked loads/stores are AVX / AVX-512
            const int vmark = vnext;   // the masks' slots are dead after the statement
            struct Restore { int& v; int m; ~Restore() { v = m; } } restore{vnext, vmark};
            vcond(*s.expr, 0); if (!vok) return false;
            const int cslot = vallocSlot(), tslot = vallocSlot(), eslot = vallocSlot();
            if (!vok) return false;
            asm_.movupsStoreSlot(0, cslot);
            if (vmaskSlot) { asm_.movupsLoadSlot(1, vmaskSlot); asm_.arithPs(0x54, 0, 1); }
            asm_.movupsStoreSlot(0, tslot);                    // then: active & cond
            const int saved = vmaskSlot;
            asm_.vtestps(0, 0); size_t skipThen = asm_.jePlaceholder();   // no lane takes it
            const bool savedNE = vmaskNonEmpty;
            vmaskSlot = tslot; vmaskNonEmpty = true;
            const bool okThen = vstmts(s.body);
            vmaskSlot = saved; vmaskNonEmpty = savedNE;
            if (!okThen) return false;
            asm_.patchHere(skipThen);
            if (s.elseBody.empty()) return true;
            asm_.movupsLoadSlot(0, cslot); vnot(0);
            if (vmaskSlot) { asm_.movupsLoadSlot(1, vmaskSlot); asm_.arithPs(0x54, 0, 1); }
            asm_.movupsStoreSlot(0, eslot);                    // else: active & !cond
            asm_.vtestps(0, 0); size_t skipElse = asm_.jePlaceholder();
            vmaskSlot = eslot; vmaskNonEmpty = true;
            const bool okElse = vstmts(s.elseBody);
            vmaskSlot = saved; vmaskNonEmpty = savedNE;
            if (!okElse) return false;
            asm_.patchHere(skipElse);
            return true;
        }
        if (s.kind == Stmt::VarDecl) {   // a fresh variable: every lane may be written
            auto it = vlocals.find(s.name);
            if (it == vlocals.end() || !s.expr) return false;
            if (vIntLocal(s.name)) ivexpr(*s.expr, 0); else vexpr(*s.expr, 0);
            if (!vok) return false;
            asm_.movupsStoreSlot(0, it->second);
            return true;
        }
        if (s.kind != Stmt::ExprStmt || !s.expr) return false;
        const Expr& x = *s.expr;
        if (x.kind == Expr::Unary && x.args.size() == 1 &&
            (x.str == "pre++" || x.str == "post++" || x.str == "pre--" || x.str == "post--")) {   // int local ± 1
            if (x.args[0]->kind != Expr::Ident || !vIntLocal(x.args[0]->str)) return false;
            const int slot = vlocals[x.args[0]->str];
            vconst(1u, 1); asm_.movupsLoadSlot(0, slot);
            asm_.intOp(x.str[x.str.size() - 1] == '+' ? 0xFE : 0xFA, 0, 1);
            vsetLocal(slot);
            return true;
        }
        if (x.kind != Expr::Assign || x.args.size() != 2) return false;
        const Expr& lhs = *x.args[0];
        const Expr& rhs = *x.args[1];
        const std::string& op = x.str;
        if (lhs.kind == Expr::Index) {   // p[col (+ off)] = <float / int expr>
            const Param* p = (lhs.args.size() == 2 && lhs.args[0]->kind == Expr::Ident) ? param(lhs.args[0]->str) : nullptr;
            const Expr* off = nullptr;
            if (op != "=" || !p || (p->type.base != Type::Float && p->type.base != Type::Int) || p->type.ptr != 1 ||
                !colIndex(*lhs.args[1], off)) return false;
            if (p->type.base == Type::Int) ivexpr(rhs, 0); else vexpr(rhs, 0);
            if (!vok) return false;
            vaddr(off);
            asm_.movArg(2, paramIndex(lhs.args[0]->str)); asm_.deref(2);
            if (vmaskSlot) { asm_.movupsLoadSlot(1, vmaskSlot); asm_.vmaskStore(2, 1, 0, off != nullptr); }
            else if (off) asm_.movupsStoreIdxRax(2, 0);
            else asm_.movupsStoreIdx(2, 0);
            return true;
        }
        if (lhs.kind != Expr::Ident) return false;
        auto it = vlocals.find(lhs.str);
        if (it == vlocals.end()) return false;
        const bool isInt = vIntLocal(lhs.str);
        if (op == "=") {
            if (isInt) ivexpr(rhs, 0); else vexpr(rhs, 0);
            if (!vok) return false;
            vsetLocal(it->second); return true;
        }
        if (isInt) {   // the scalar code's int compounds: += -= *=
            const uint8_t opc = op == "+=" ? 0xFE : op == "-=" ? 0xFA : 0;
            const bool mul = op == "*=";
            if ((!opc && !mul) || (mul && !vHasSse41())) return false;
            ivexpr(rhs, 1); if (!vok) return false;
            asm_.movupsLoadSlot(0, it->second);
            if (mul) asm_.intOp38(0x40, 0, 1); else asm_.intOp(opc, 0, 1);   // local op rhs
            vsetLocal(it->second);
            return true;
        }
        const uint8_t opc = op == "+=" ? 0x58 : op == "-=" ? 0x5C : op == "*=" ? 0x59 : op == "/=" ? 0x5E : 0;
        if (!opc) return false;
        vexpr(rhs, 1); if (!vok) return false;     // xmm1 = rhs
        asm_.movupsLoadSlot(0, it->second);         // xmm0 = local
        asm_.arithPs(opc, 0, 1);                    // local op rhs (the scalar operand order)
        vsetLocal(it->second);
        return true;
    }

    // Emit the vector loop ahead of the scalar thread loop, or nothing (the code is
    // rolled back) when the body is outside the vector set. Leaves esi at the first
    // thread the scalar loop must still run. VGRE_NATIVE_VECTOR=0 turns it off, =4
    // keeps to SSE and =8 to AVX on a wider host (so every width is tested on one machine).
    int vectorLanes = 1;
    void tryVectorLoop(const std::vector<StmtPtr>& body, const Expr* xBound, const Expr* yBound,
                       int endSlot, int rowSlot) {
        const char* e = std::getenv("VGRE_NATIVE_VECTOR");
        if (e && e[0] == '0') return;
        const bool sseOnly = e && e[0] == '4';
        const bool avxOnly = e && e[0] == '8';
        static const bool avx2 = vgre::cpu::supports("avx2");   // CPUID + OS-enabled ymm state
        static const bool avx512 = vgre::cpu::supports("avx512f") && vgre::cpu::supports("avx512dq");   // + zmm/opmask state
        if (!sseOnly && !avxOnly && avx512 && tryVectorLoopW(16, body, xBound, yBound, endSlot, rowSlot)) return;
        if (!sseOnly && avx2 && tryVectorLoopW(8, body, xBound, yBound, endSlot, rowSlot)) return;
        tryVectorLoopW(4, body, xBound, yBound, endSlot, rowSlot);
    }
    bool tryVectorLoopW(int lanes, const std::vector<StmtPtr>& body, const Expr* xBound, const Expr* yBound,
                        int endSlot, int rowSlot) {
        if (!invariantInt(*xBound) || (yBound && !invariantInt(*yBound))) return false;
        const int vbytes = 4 * lanes;
        const size_t mark = asm_.code.size();
        const bool okBefore = ok;
        auto rollback = [&] {
            asm_.code.resize(mark); asm_.pw = 4; asm_.vshift = 0; vmaskSlot = 0;
            ok = okBefore; err.clear(); vlocals.clear(); vlocalInt.clear(); voffs.clear();
            return false;
        };
        vok = true;
        vlocals.clear(); vlocalInt.clear(); voffs.clear();
        const int limSlot = kVecSlot0;
        vslot0 = limSlot;
        std::function<void(const std::vector<StmtPtr>&)> offsetsIn = [&](const std::vector<StmtPtr>& ss) {
            for (const StmtPtr& s : ss) { if (s->expr) collectOffsets(*s->expr); offsetsIn(s->body); offsetsIn(s->elseBody); }
        };
        offsetsIn(body);
        if (!vok) return rollback();
        // A slot `off` spans [rsp - off, rsp - off + vbytes): locals sit above the
        // last offset slot and must stay inside the loop's slot area.
        // (Branch locals too; a name declared again in a later scope keeps its slot — the
        // scalar pre-pass has already rejected shadowing and type changes.)
        asm_.pw = lanes; vnext = vslot0 + 8 * (int)voffs.size() + vbytes; vmaskSlot = 0;
        std::function<bool(const std::vector<StmtPtr>&)> localsIn = [&](const std::vector<StmtPtr>& ss) -> bool {
            for (const StmtPtr& s : ss) {
                if (s->kind == Stmt::VarDecl && !vlocals.count(s->name)) {
                    if ((s->type.base != Type::Float && s->type.base != Type::Int) || s->type.ptr != 0 || s->arraySize != 0) return false;
                    vlocals[s->name] = vallocSlot();
                    vlocalInt[s->name] = s->type.base == Type::Int;
                }
                if (!localsIn(s->body) || !localsIn(s->elseBody)) return false;
            }
            return vok;
        };
        const bool localsOk = localsIn(body);
        asm_.pw = 4;
        if (!localsOk) return rollback();
        // Set-up code evaluates the bounds and offsets with the scalar code's scratch
        // slots (nothing of the scalar code is live there yet).
        if (!asm_.win64) { asm_.subRspImm(kVecFrame); asm_.vshift = kVecFrame; }
        size_t skipY = 0;
        if (yBound) {                       // row < B holds for the whole call or for none of it
            emitInt(*yBound, 0); asm_.reloadEcx(rowSlot); asm_.cmpEcxEax();
            skipY = asm_.jgePlaceholder();
        }
        emitInt(*xBound, 0); asm_.spillEax(limSlot);   // A: lanes [col, col+lanes) all satisfy col < A
        for (const auto& o : voffs) { emitInt(*o.first, 0); asm_.spillEax(o.second); }   // offsets, once per call
        if (!ok) return rollback();
        asm_.pw = lanes;
        const size_t top = asm_.code.size();
        asm_.movEaxEsi(); asm_.addEaxImm(lanes);
        asm_.cmpEaxSlot(endSlot); const size_t exitEnd = asm_.jgPlaceholder();   // col + lanes > xEnd
        asm_.cmpEaxSlot(limSlot); const size_t exitLim = asm_.jgPlaceholder();   // col + lanes > A
        for (const StmtPtr& s : body)
            if (!vstmt(*s) || !vok) { vok = false; break; }
        if (!vok || !ok) return rollback();   // outside the vector set: scalar loop only
        asm_.addEsiImm8((int8_t)lanes);
        asm_.jmpBackTo(top);
        asm_.patchHere(exitEnd); asm_.patchHere(exitLim);
        if (lanes >= 8) asm_.vzeroupper();   // clean upper state before the SSE scalar loop
        if (yBound) asm_.patchHere(skipY);
        if (!asm_.win64) { asm_.addRspImm(kVecFrame); asm_.vshift = 0; }
        asm_.pw = 4;
        vectorLanes = lanes;
        return true;
    }

    // Compile the whole kernel; returns false (with err) if it isn't in the subset.
    bool compile() {
        // Only float*/int* pointers and float/int scalars — the elementwise subset.
        for (const Param& p : k.params) {
            const bool okPtr = p.type.ptr == 1 && (p.type.base == Type::Float || p.type.base == Type::Int);
            const bool okScalar = p.type.ptr == 0 && (p.type.base == Type::Float || p.type.base == Type::Int);
            if (!okPtr && !okScalar) { err = "native: unsupported param type"; return false; }
        }
        // Shape: `<xdecl>; [<ydecl>;] if (<guard>) { … }` — 1-D has 2 statements, a
        // true-2-D kernel has 3 (a row induction var too). The last statement is the if.
        if (k.body.size() < 2 || k.body.size() > 3 || k.body.back()->kind != Stmt::If ||
            k.body[0]->kind != Stmt::VarDecl) {
            err = "native: not the `int i = …; if (…) {…}` shape"; return false;
        }
        const bool is2D = (k.body.size() == 3);

        const Stmt& decl = *k.body[0];   // x/col induction var (held in esi)
        if (decl.type.base != Type::Int || decl.type.ptr != 0 || decl.arraySize != 0 || !decl.expr || !isFlatIndex(*decl.expr)) {
            err = "native: first stmt must be `int col = blockIdx.x*blockDim.x+threadIdx.x`"; return false;
        }
        idxVar = decl.name;
        if (is2D) {
            const Stmt& yd = *k.body[1];  // y/row induction var (arrives in edx; parked in a slot)
            if (yd.kind != Stmt::VarDecl || yd.type.base != Type::Int || yd.type.ptr != 0 ||
                yd.arraySize != 0 || !yd.expr || !isFlatIndexAxis(*yd.expr, "y")) {
                err = "native: 2-D second stmt must be `int row = blockIdx.y*blockDim.y+threadIdx.y`"; return false;
            }
            rowVar = yd.name;
        }

        const Stmt& gate = *k.body.back();
        if (!gate.elseBody.empty() || !gate.expr) { err = "native: guard required"; return false; }

        // Guard: 1-D `col < <int bound>`; 2-D `col < A && row < B`.
        auto condBound = [&](const Expr* c, const std::string& var, const Expr*& out) -> bool {
            if (!c || c->kind != Expr::Binary || c->str != "<" || c->args.size() != 2 ||
                c->args[0]->kind != Expr::Ident || c->args[0]->str != var || !isIntExpr(*c->args[1])) return false;
            out = c->args[1].get(); return true;
        };
        const Expr* xBound = nullptr; const Expr* yBound = nullptr;
        if (is2D) {
            if (gate.expr->kind != Expr::Binary || gate.expr->str != "&&" || gate.expr->args.size() != 2 ||
                !condBound(gate.expr->args[0].get(), idxVar, xBound) ||
                !condBound(gate.expr->args[1].get(), rowVar, yBound)) {
                err = "native: 2-D guard must be `col < A && row < B`"; return false;
            }
        } else if (!condBound(gate.expr.get(), idxVar, xBound)) {
            err = "native: guard must be `col < <int bound>`"; return false;
        }

        // Body: scalar-local declarations interleaved with `p[idx] = <expr>;` stores
        // and loops. A braced `{ … }` body parses as a single Block wrapping the stmts.
        const std::vector<StmtPtr>& body =
            (gate.body.size() == 1 && gate.body[0]->kind == Stmt::Block) ? gate.body[0]->body : gate.body;

        // Pre-pass (BEFORE the guard, so the bound expression's scratch slots sit above
        // the locals): lay out per-thread scalar locals in the red zone (each an 8-byte
        // slot). Also registers for-loop induction vars (declared in the loop's init).
        int nLocals = 0;
        auto registerLocal = [&](const Stmt& d) -> bool {
            if (d.type.ptr != 0 || d.arraySize != 0 || !d.expr ||
                (d.type.base != Type::Float && d.type.base != Type::Int)) {
                err = "native: only scalar float/int locals with an initializer"; return false;
            }
            if (nLocals >= 12) { err = "native: too many locals"; return false; }
            locals[d.name] = Local{d.type.base == Type::Float, 8 * (nLocals + 1)};
            ++nLocals;
            return true;
        };
        // `row` is a hidden int local, initialised from the y index (edx) at entry.
        int rowSlot = 0;
        if (is2D) { rowSlot = 8 * (nLocals + 1); locals[rowVar] = Local{false, rowSlot}; ++nLocals; }
        // The function runs a whole x range [x, xEnd) per call (no per-thread call
        // overhead); xEnd lives in this hidden slot.
        const int endSlot = 8 * (nLocals + 1);
        ++nLocals;
        // Locals of `if` branches get slots too. A name may be declared again once its
        // scope has ended (sequential loops' `int j`, then/else branches): with the same
        // type it reuses the slot. Shadowing a name still in scope is left to the other
        // tiers.
        std::vector<std::vector<std::string>> scopes;
        auto inScope = [&](const std::string& n) {
            for (const auto& sc : scopes) for (const auto& v : sc) if (v == n) return true;
            return false;
        };
        auto declare = [&](const Stmt& d) -> bool {
            if (inScope(d.name) || d.name == idxVar || d.name == rowVar) { err = "native: local '" + d.name + "' shadows another"; return false; }
            auto it = locals.find(d.name);
            if (it != locals.end()) {
                if (it->second.isFloat != (d.type.base == Type::Float) || d.type.ptr != 0 || d.arraySize != 0 || !d.expr) {
                    err = "native: local '" + d.name + "' redeclared with another type"; return false;
                }
            } else if (!registerLocal(d)) return false;
            scopes.back().push_back(d.name);
            return true;
        };
        std::function<bool(const std::vector<StmtPtr>&)> registerAll = [&](const std::vector<StmtPtr>& ss) -> bool {
            scopes.emplace_back();
            bool good = true;
            for (const StmtPtr& s : ss) {
                if (s->kind == Stmt::VarDecl) good = declare(*s);
                else if (s->kind == Stmt::For && s->forInit && s->forInit->kind == Stmt::VarDecl) {
                    scopes.emplace_back(); good = declare(*s->forInit); scopes.pop_back();
                }
                else if (s->kind == Stmt::Block) good = registerAll(s->body);
                else if (s->kind == Stmt::If) good = registerAll(s->body) && registerAll(s->elseBody);
                if (!good) break;
            }
            scopes.pop_back();
            return good;
        };
        if (!registerAll(body)) return false;
        scratchBase = 8 * nLocals;

        // Prologue: (Win64: frame + argument moves) col in esi (zero-extended);
        // park the y index (edx) into row's slot.
        if (asm_.win64) asm_.win64Prologue();
        asm_.movEsiEsi();
        if (is2D) asm_.spillEdx(rowSlot);
        asm_.spillEcx(endSlot);

        // Four threads per pass where the body allows it; the scalar loop finishes.
        tryVectorLoop(body, xBound, yBound, endSlot, rowSlot);

        // Thread loop: for (col = x; col < xEnd; ++col) { guarded body }.
        const size_t loopTop = asm_.code.size();
        asm_.cmpEsiSlot(endSlot);
        const size_t jmpExit = asm_.jgePlaceholder();

        // Guard(s): skip the body unless col < A (and, for 2-D, row < B).
        emitInt(*xBound, 0); if (!ok) { err = err.empty() ? "native: bad guard bound" : err; return false; }  // eax = A
        asm_.cmpEsiEax();
        size_t jmpX = asm_.jgePlaceholder();
        size_t jmpY = 0;
        if (is2D) {
            emitInt(*yBound, 0); if (!ok) { err = err.empty() ? "native: bad guard bound" : err; return false; }  // eax = B
            asm_.reloadEcx(rowSlot);   // ecx = row
            asm_.cmpEcxEax();          // row - B
            jmpY = asm_.jgePlaceholder();
        }

        // Emit pass — each body statement (locals, stores, loops).
        for (const StmtPtr& s : body) {
            if (!emitStmt(*s)) return false;
            if (!ok) { if (err.empty()) err = "native: unsupported body"; return false; }
        }
        // Next thread, then the epilogue.
        asm_.patchRel32(jmpX, asm_.code.size());
        if (is2D) asm_.patchRel32(jmpY, asm_.code.size());
        asm_.incEsi();
        asm_.jmpBackTo(loopTop);
        asm_.patchRel32(jmpExit, asm_.code.size());
        asm_.ret();
        return true;
    }
};

using SysvFn  = void (*)(void* const*, uint32_t, uint32_t, uint32_t);   // (args, x, y, xEnd)
using MsabiFn = void (VGRE_MSABI *)(void* const*, uint32_t, uint32_t, uint32_t);

// Which code shape to emit. Windows hosts always use Win64. On System V hosts
// VGRE_NATIVE_ABI=win64 selects the Win64 shape (executed through an ms_abi call)
// so the Windows path is differential-tested by the same suites on Linux/macOS.
inline bool hostWantsWin64() {
#if defined(_WIN32)
    return true;
#else
    const char* e = std::getenv("VGRE_NATIVE_ABI");
    return e && std::string(e) == "win64";
#endif
}

// Executable memory holding the code (plus, on Windows, its unwind data), with
// W^X: written while read-write, then flipped to read-execute before first use.
class ExecBuffer {
public:
    bool create(const std::vector<uint8_t>& code, bool win64, size_t prologEnd) {
        size_t need = code.size();
#if defined(_WIN32)
        // UNWIND_INFO (4-byte aligned) + RUNTIME_FUNCTION follow the code.
        const size_t uwOff = (need + 3) & ~size_t(3);
        need = uwOff + 16 /*UNWIND_INFO*/ + sizeof(RUNTIME_FUNCTION);
#endif
        size_ = ((need + 4095) / 4096) * 4096;
#if defined(_WIN32)
        mem_ = VirtualAlloc(nullptr, size_, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        if (!mem_) return false;
        auto* base = static_cast<uint8_t*>(mem_);
        std::memcpy(base, code.data(), code.size());
        if (win64) {
            // push rdi @1, push rsi @2, sub rsp,168 @prologEnd (UWOP_ALLOC_LARGE, size/8).
            uint8_t* uw = base + uwOff;
            uw[0] = 1;                                   // Version 1, no flags
            uw[1] = (uint8_t)prologEnd;                  // SizeOfProlog
            uw[2] = 4;                                   // CountOfCodes (slots)
            uw[3] = 0;                                   // no frame register
            uw[4] = (uint8_t)prologEnd; uw[5] = 0x01;    // UWOP_ALLOC_LARGE, OpInfo 0
            const uint16_t slots = (uint16_t)(kWinFrame / 8);
            std::memcpy(uw + 6, &slots, 2);
            uw[8] = 2;  uw[9]  = (uint8_t)(0x00 | (6 << 4));  // UWOP_PUSH_NONVOL rsi
            uw[10] = 1; uw[11] = (uint8_t)(0x00 | (7 << 4));  // UWOP_PUSH_NONVOL rdi
            auto* rf = reinterpret_cast<RUNTIME_FUNCTION*>(uw + 16);
            rf->BeginAddress = 0;
            rf->EndAddress = (DWORD)code.size();
            rf->UnwindData = (DWORD)uwOff;
            fnTable_ = rf;
        }
        DWORD old = 0;
        if (!VirtualProtect(mem_, size_, PAGE_EXECUTE_READ, &old)) return false;
        FlushInstructionCache(GetCurrentProcess(), mem_, size_);
        if (fnTable_ && !RtlAddFunctionTable(static_cast<RUNTIME_FUNCTION*>(fnTable_), 1,
                                             reinterpret_cast<DWORD64>(mem_)))
            fnTable_ = nullptr;
        return true;
#else
        (void)win64; (void)prologEnd;
        void* m = mmap(nullptr, size_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
#if defined(__APPLE__)
        // Hardened-runtime hosts (signed Python builds) only allow executable
        // mappings created with MAP_JIT; plain hosts accept either.
        if (m == MAP_FAILED)
            m = mmap(nullptr, size_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON | MAP_JIT, -1, 0);
#endif
        if (m == MAP_FAILED) return false;
        mem_ = m;
        std::memcpy(mem_, code.data(), code.size());
        return mprotect(mem_, size_, PROT_READ | PROT_EXEC) == 0;   // W^X
#endif
    }
    ~ExecBuffer() {
        if (!mem_) return;
#if defined(_WIN32)
        if (fnTable_) RtlDeleteFunctionTable(static_cast<RUNTIME_FUNCTION*>(fnTable_));
        VirtualFree(mem_, 0, MEM_RELEASE);
#else
        munmap(mem_, size_);
#endif
    }
    void* data() const { return mem_; }

private:
    void* mem_ = nullptr;
    size_t size_ = 0;
#if defined(_WIN32)
    void* fnTable_ = nullptr;
#endif
};

class NativeKernelImpl : public NativeKernel {
public:
    NativeKernelImpl(int nparams, bool win64, int lanes) : nparams_(nparams), win64_(win64), lanes_(lanes) {}
    bool init(const std::vector<uint8_t>& code, size_t prologEnd) {
        return buf_.create(code, win64_, prologEnd);
    }

    int numParams() const override { return nparams_; }
    int lanes() const override { return lanes_; }

    bool launch(const Extent& grid, const Extent& block, void* const* args, int numArgs) override {
        if (numArgs != nparams_ || !buf_.data()) return false;
        if (win64_) run(reinterpret_cast<MsabiFn>(buf_.data()), grid, block, args);
        else        run(reinterpret_cast<SysvFn>(buf_.data()), grid, block, args);
        return true;
    }

private:
    template <typename Fn>
    static void run(Fn fn, const Extent& grid, const Extent& block, void* const* args) {
        const uint32_t totalX = grid.x * block.x;         // x-index range
        const uint32_t totalY = grid.y * block.y;         // y-index range (1 for 1-D kernels)
        const uint64_t total = (uint64_t)totalX * (uint64_t)totalY;
        // Each call runs a contiguous x range of one row: [x0, x1) at y.
        auto span = [&](uint64_t lo, uint64_t hi) {
            while (lo < hi) {
                const uint32_t iy = (uint32_t)(lo / totalX), x0 = (uint32_t)(lo % totalX);
                const uint32_t x1 = (uint32_t)std::min<uint64_t>((uint64_t)totalX, x0 + (hi - lo));
                fn(args, x0, iy, x1);
                lo += x1 - x0;
            }
        };
        auto& pool = xla::ThreadPool::global();
        constexpr uint64_t kSpan = 4096;
        if (total <= kSpan || pool.concurrency() <= 1) { span(0, total); return; }
        const int64_t chunks = (int64_t)((total + kSpan - 1) / kSpan);
        pool.parallelFor(chunks, 1, [&](int64_t c) {
            span((uint64_t)c * kSpan, std::min(total, (uint64_t)(c + 1) * kSpan));
        });
    }

    ExecBuffer buf_;
    int nparams_ = 0;
    bool win64_ = false;
    int lanes_ = 1;
};

// Byte-exact check of every packed encoder at 16 (EVEX), 8 (VEX) and 4 (SSE) lanes
// against what llvm-mc assembles for the intended instruction. Hosts without
// AVX-512 cannot execute the 16-lane code, so this is what proves its encodings
// everywhere; Intel SDE / AVX-512 hosts then run it.
struct EncCase { int lanes; void (*emit)(X64&); const char* hex; const char* asmText; };
static const EncCase kEncCases[] = {
        {16, [](X64& a) { a.movupsLoadIdx(3, 1); }, "62F17C48101CB1", "vmovups zmm3, [rcx+rsi*4]"},
        {16, [](X64& a) { a.movupsStoreIdx(2, 3); }, "62F17C48111CB2", "vmovups [rdx+rsi*4], zmm3"},
        {16, [](X64& a) { a.movupsLoadSlot(3, 1000); }, "62F17C48109C2418000000", "vmovups zmm3, [rsp+24]"},
        {16, [](X64& a) { a.movupsStoreSlot(3, 200); }, "62F17C48119C2438030000", "vmovups [rsp+824], zmm3"},
        {16, [](X64& a) { a.movupsLoadIdxRax(3, 1); }, "62F17C48101C81", "vmovups zmm3, [rcx+rax*4]"},
        {16, [](X64& a) { a.movupsStoreIdxRax(2, 3); }, "62F17C48111C82", "vmovups [rdx+rax*4], zmm3"},
        {16, [](X64& a) { a.movapsP(3, 5); }, "62F17C4828DD", "vmovaps zmm3, zmm5"},
        {16, [](X64& a) { a.arithPs(0x58, 3, 5); }, "62F1644858DD", "vaddps zmm3, zmm3, zmm5"},
        {16, [](X64& a) { a.arithPs(0x5C, 3, 5); }, "62F164485CDD", "vsubps zmm3, zmm3, zmm5"},
        {16, [](X64& a) { a.arithPs(0x59, 3, 5); }, "62F1644859DD", "vmulps zmm3, zmm3, zmm5"},
        {16, [](X64& a) { a.arithPs(0x5E, 3, 5); }, "62F164485EDD", "vdivps zmm3, zmm3, zmm5"},
        {16, [](X64& a) { a.arithPs(0x5D, 3, 5); }, "62F164485DDD", "vminps zmm3, zmm3, zmm5"},
        {16, [](X64& a) { a.arithPs(0x5F, 3, 5); }, "62F164485FDD", "vmaxps zmm3, zmm3, zmm5"},
        {16, [](X64& a) { a.arithPs(0x51, 3, 5); }, "62F17C4851DD", "vsqrtps zmm3, zmm5"},
        {16, [](X64& a) { a.arithPs(0x54, 3, 5); }, "62F16548DBDD", "vpandd zmm3, zmm3, zmm5"},
        {16, [](X64& a) { a.arithPs(0x55, 3, 5); }, "62F16548DFDD", "vpandnd zmm3, zmm3, zmm5"},
        {16, [](X64& a) { a.arithPs(0x56, 3, 5); }, "62F16548EBDD", "vpord zmm3, zmm3, zmm5"},
        {16, [](X64& a) { a.arithPs(0x57, 3, 5); }, "62F16548EFDD", "vpxord zmm3, zmm3, zmm5"},
        {16, [](X64& a) { a.cmpps(3, 5, 1); }, "62F16448C2CD0162F27E4838D9", "vcmpltps k1, zmm3, zmm5; vpmovm2d zmm3, k1"},
        {16, [](X64& a) { a.broadcastLane0(3); }, "62F27D4818DB", "vbroadcastss zmm3, xmm3"},
        {16, [](X64& a) { a.movdP(3); }, "C5F96ED8", "vmovd xmm3, eax"},
        {16, [](X64& a) { a.broadcastLoad(3, 1); }, "62F27D481819", "vbroadcastss zmm3, dword ptr [rcx]"},
        {16, [](X64& a) { a.broadcastLoadIdxRax(3, 1); }, "62F27D48181C81", "vbroadcastss zmm3, dword ptr [rcx+rax*4]"},
        {16, [](X64& a) { a.vmaskLoad(3, 4, 1, false); }, "62F27E4839CC62F17CC9101CB1", "vpmovd2m k1, zmm4; vmovups zmm3 {k1} {z}, [rcx+rsi*4]"},
        {16, [](X64& a) { a.vmaskStore(2, 4, 3, true); }, "62F27E4839CC62F17C49111C82", "vpmovd2m k1, zmm4; vmovups [rdx+rax*4] {k1}, zmm3"},
        {16, [](X64& a) { a.vtestps(3, 3); }, "62F27E4839CBC5F898C9", "vpmovd2m k1, zmm3; kortestw k1, k1"},
        {16, [](X64& a) { a.intOp(0xFE, 3, 5); }, "62F16548FEDD", "vpaddd zmm3, zmm3, zmm5"},
        {16, [](X64& a) { a.intOp(0xFA, 3, 5); }, "62F16548FADD", "vpsubd zmm3, zmm3, zmm5"},
        {16, [](X64& a) { a.intOp(0xEF, 3, 5); }, "62F16548EFDD", "vpxord zmm3, zmm3, zmm5"},
        {16, [](X64& a) { a.intOp(0x66, 3, 5); }, "62F1654866CD62F27E4838D9", "vpcmpgtd k1, zmm3, zmm5; vpmovm2d zmm3, k1"},
        {16, [](X64& a) { a.intOp(0x76, 3, 5); }, "62F1654876CD62F27E4838D9", "vpcmpeqd k1, zmm3, zmm5; vpmovm2d zmm3, k1"},
        {16, [](X64& a) { a.intOp38(0x40, 3, 5); }, "62F2654840DD", "vpmulld zmm3, zmm3, zmm5"},
        {16, [](X64& a) { a.intOp38(0x39, 3, 5); }, "62F2654839DD", "vpminsd zmm3, zmm3, zmm5"},
        {16, [](X64& a) { a.intOp38(0x3D, 3, 5); }, "62F265483DDD", "vpmaxsd zmm3, zmm3, zmm5"},
        {16, [](X64& a) { a.shiftImm(6, 3, 7); }, "62F1654872F307", "vpslld zmm3, zmm3, 7"},
        {16, [](X64& a) { a.shiftImm(4, 3, 7); }, "62F1654872E307", "vpsrad zmm3, zmm3, 7"},
        {16, [](X64& a) { a.shiftImm(2, 3, 7); }, "62F1654872D307", "vpsrld zmm3, zmm3, 7"},
        {16, [](X64& a) { a.cvtdq2ps(3); }, "62F17C485BDB", "vcvtdq2ps zmm3, zmm3"},
        {16, [](X64& a) { a.movdEsiP(3); }, "C5F96EDE", "vmovd xmm3, esi"},
        {16, [](X64& a) { a.movupsLoadRax(3); }, "62F17C481018", "vmovups zmm3, [rax]"},
        { 8, [](X64& a) { a.movupsLoadIdx(3, 1); }, "C5FC101CB1", "vmovups ymm3, [rcx+rsi*4]"},
        { 8, [](X64& a) { a.movupsStoreIdx(2, 3); }, "C5FC111CB2", "vmovups [rdx+rsi*4], ymm3"},
        { 8, [](X64& a) { a.movupsLoadSlot(3, 1000); }, "C5FC105C2418", "vmovups ymm3, [rsp+24]"},
        { 8, [](X64& a) { a.movupsStoreSlot(3, 200); }, "C5FC119C2438030000", "vmovups [rsp+824], ymm3"},
        { 8, [](X64& a) { a.movupsLoadIdxRax(3, 1); }, "C5FC101C81", "vmovups ymm3, [rcx+rax*4]"},
        { 8, [](X64& a) { a.movupsStoreIdxRax(2, 3); }, "C5FC111C82", "vmovups [rdx+rax*4], ymm3"},
        { 8, [](X64& a) { a.movapsP(3, 5); }, "C5FC28DD", "vmovaps ymm3, ymm5"},
        { 8, [](X64& a) { a.arithPs(0x58, 3, 5); }, "C5E458DD", "vaddps ymm3, ymm3, ymm5"},
        { 8, [](X64& a) { a.arithPs(0x5C, 3, 5); }, "C5E45CDD", "vsubps ymm3, ymm3, ymm5"},
        { 8, [](X64& a) { a.arithPs(0x59, 3, 5); }, "C5E459DD", "vmulps ymm3, ymm3, ymm5"},
        { 8, [](X64& a) { a.arithPs(0x5E, 3, 5); }, "C5E45EDD", "vdivps ymm3, ymm3, ymm5"},
        { 8, [](X64& a) { a.arithPs(0x5D, 3, 5); }, "C5E45DDD", "vminps ymm3, ymm3, ymm5"},
        { 8, [](X64& a) { a.arithPs(0x5F, 3, 5); }, "C5E45FDD", "vmaxps ymm3, ymm3, ymm5"},
        { 8, [](X64& a) { a.arithPs(0x51, 3, 5); }, "C5FC51DD", "vsqrtps ymm3, ymm5"},
        { 8, [](X64& a) { a.arithPs(0x54, 3, 5); }, "C5E454DD", "vandps ymm3, ymm3, ymm5"},
        { 8, [](X64& a) { a.arithPs(0x55, 3, 5); }, "C5E455DD", "vandnps ymm3, ymm3, ymm5"},
        { 8, [](X64& a) { a.arithPs(0x56, 3, 5); }, "C5E456DD", "vorps ymm3, ymm3, ymm5"},
        { 8, [](X64& a) { a.arithPs(0x57, 3, 5); }, "C5E457DD", "vxorps ymm3, ymm3, ymm5"},
        { 8, [](X64& a) { a.cmpps(3, 5, 1); }, "C5E4C2DD01", "vcmpltps ymm3, ymm3, ymm5"},
        { 8, [](X64& a) { a.broadcastLane0(3); }, "C4E27D18DB", "vbroadcastss ymm3, xmm3"},
        { 8, [](X64& a) { a.movdP(3); }, "C5F96ED8", "vmovd xmm3, eax"},
        { 8, [](X64& a) { a.broadcastLoad(3, 1); }, "C4E27D1819", "vbroadcastss ymm3, dword ptr [rcx]"},
        { 8, [](X64& a) { a.broadcastLoadIdxRax(3, 1); }, "C4E27D181C81", "vbroadcastss ymm3, dword ptr [rcx+rax*4]"},
        { 8, [](X64& a) { a.vmaskLoad(3, 4, 1, false); }, "C4E25D2C1CB1", "vmaskmovps ymm3, ymm4, [rcx+rsi*4]"},
        { 8, [](X64& a) { a.vmaskStore(2, 4, 3, true); }, "C4E25D2E1C82", "vmaskmovps [rdx+rax*4], ymm4, ymm3"},
        { 8, [](X64& a) { a.vtestps(3, 3); }, "C4E27D0EDB", "vtestps ymm3, ymm3"},
        { 8, [](X64& a) { a.intOp(0xFE, 3, 5); }, "C5E5FEDD", "vpaddd ymm3, ymm3, ymm5"},
        { 8, [](X64& a) { a.intOp(0xFA, 3, 5); }, "C5E5FADD", "vpsubd ymm3, ymm3, ymm5"},
        { 8, [](X64& a) { a.intOp(0xEF, 3, 5); }, "C5E5EFDD", "vpxor ymm3, ymm3, ymm5"},
        { 8, [](X64& a) { a.intOp(0x66, 3, 5); }, "C5E566DD", "vpcmpgtd ymm3, ymm3, ymm5"},
        { 8, [](X64& a) { a.intOp(0x76, 3, 5); }, "C5E576DD", "vpcmpeqd ymm3, ymm3, ymm5"},
        { 8, [](X64& a) { a.intOp38(0x40, 3, 5); }, "C4E26540DD", "vpmulld ymm3, ymm3, ymm5"},
        { 8, [](X64& a) { a.intOp38(0x39, 3, 5); }, "C4E26539DD", "vpminsd ymm3, ymm3, ymm5"},
        { 8, [](X64& a) { a.intOp38(0x3D, 3, 5); }, "C4E2653DDD", "vpmaxsd ymm3, ymm3, ymm5"},
        { 8, [](X64& a) { a.shiftImm(6, 3, 7); }, "C5E572F307", "vpslld ymm3, ymm3, 7"},
        { 8, [](X64& a) { a.shiftImm(4, 3, 7); }, "C5E572E307", "vpsrad ymm3, ymm3, 7"},
        { 8, [](X64& a) { a.shiftImm(2, 3, 7); }, "C5E572D307", "vpsrld ymm3, ymm3, 7"},
        { 8, [](X64& a) { a.cvtdq2ps(3); }, "C5FC5BDB", "vcvtdq2ps ymm3, ymm3"},
        { 8, [](X64& a) { a.movdEsiP(3); }, "C5F96EDE", "vmovd xmm3, esi"},
        { 8, [](X64& a) { a.movupsLoadRax(3); }, "C5FC1018", "vmovups ymm3, [rax]"},
        { 4, [](X64& a) { a.movupsLoadIdx(3, 1); }, "0F101CB1", "movups xmm3, [rcx+rsi*4]"},
        { 4, [](X64& a) { a.movupsStoreIdx(2, 3); }, "0F111CB2", "movups [rdx+rsi*4], xmm3"},
        { 4, [](X64& a) { a.movupsLoadSlot(3, 1000); }, "0F105C2418", "movups xmm3, [rsp+24]"},
        { 4, [](X64& a) { a.movupsStoreSlot(3, 200); }, "0F119C2438030000", "movups [rsp+824], xmm3"},
        { 4, [](X64& a) { a.movupsLoadIdxRax(3, 1); }, "0F101C81", "movups xmm3, [rcx+rax*4]"},
        { 4, [](X64& a) { a.movupsStoreIdxRax(2, 3); }, "0F111C82", "movups [rdx+rax*4], xmm3"},
        { 4, [](X64& a) { a.movapsP(3, 5); }, "0F28DD", "movaps xmm3, xmm5"},
        { 4, [](X64& a) { a.arithPs(0x58, 3, 5); }, "0F58DD", "addps xmm3, xmm5"},
        { 4, [](X64& a) { a.arithPs(0x5C, 3, 5); }, "0F5CDD", "subps xmm3, xmm5"},
        { 4, [](X64& a) { a.arithPs(0x59, 3, 5); }, "0F59DD", "mulps xmm3, xmm5"},
        { 4, [](X64& a) { a.arithPs(0x5E, 3, 5); }, "0F5EDD", "divps xmm3, xmm5"},
        { 4, [](X64& a) { a.arithPs(0x5D, 3, 5); }, "0F5DDD", "minps xmm3, xmm5"},
        { 4, [](X64& a) { a.arithPs(0x5F, 3, 5); }, "0F5FDD", "maxps xmm3, xmm5"},
        { 4, [](X64& a) { a.arithPs(0x51, 3, 5); }, "0F51DD", "sqrtps xmm3, xmm5"},
        { 4, [](X64& a) { a.arithPs(0x54, 3, 5); }, "0F54DD", "andps xmm3, xmm5"},
        { 4, [](X64& a) { a.arithPs(0x55, 3, 5); }, "0F55DD", "andnps xmm3, xmm5"},
        { 4, [](X64& a) { a.arithPs(0x56, 3, 5); }, "0F56DD", "orps xmm3, xmm5"},
        { 4, [](X64& a) { a.arithPs(0x57, 3, 5); }, "0F57DD", "xorps xmm3, xmm5"},
        { 4, [](X64& a) { a.cmpps(3, 5, 1); }, "0FC2DD01", "cmpltps xmm3, xmm5"},
        { 4, [](X64& a) { a.broadcastLane0(3); }, "0FC6DB00", "shufps xmm3, xmm3, 0"},
        { 4, [](X64& a) { a.movdP(3); }, "660F6ED8", "movd xmm3, eax"},
        { 4, [](X64& a) { a.broadcastLoad(3, 1); }, "F30F10190FC6DB00", "movss xmm3, dword ptr [rcx]; shufps xmm3, xmm3, 0"},
        { 4, [](X64& a) { a.broadcastLoadIdxRax(3, 1); }, "F30F101C810FC6DB00", "movss xmm3, dword ptr [rcx+rax*4]; shufps xmm3, xmm3, 0"},
        { 4, [](X64& a) { a.intOp(0xFE, 3, 5); }, "660FFEDD", "paddd xmm3, xmm5"},
        { 4, [](X64& a) { a.intOp(0xFA, 3, 5); }, "660FFADD", "psubd xmm3, xmm5"},
        { 4, [](X64& a) { a.intOp(0xEF, 3, 5); }, "660FEFDD", "pxor xmm3, xmm5"},
        { 4, [](X64& a) { a.intOp(0x66, 3, 5); }, "660F66DD", "pcmpgtd xmm3, xmm5"},
        { 4, [](X64& a) { a.intOp(0x76, 3, 5); }, "660F76DD", "pcmpeqd xmm3, xmm5"},
        { 4, [](X64& a) { a.intOp38(0x40, 3, 5); }, "660F3840DD", "pmulld xmm3, xmm5"},
        { 4, [](X64& a) { a.intOp38(0x39, 3, 5); }, "660F3839DD", "pminsd xmm3, xmm5"},
        { 4, [](X64& a) { a.intOp38(0x3D, 3, 5); }, "660F383DDD", "pmaxsd xmm3, xmm5"},
        { 4, [](X64& a) { a.shiftImm(6, 3, 7); }, "660F72F307", "pslld xmm3, 7"},
        { 4, [](X64& a) { a.shiftImm(4, 3, 7); }, "660F72E307", "psrad xmm3, 7"},
        { 4, [](X64& a) { a.shiftImm(2, 3, 7); }, "660F72D307", "psrld xmm3, 7"},
        { 4, [](X64& a) { a.cvtdq2ps(3); }, "0F5BDB", "cvtdq2ps xmm3, xmm3"},
        { 4, [](X64& a) { a.movdEsiP(3); }, "660F6EDE", "movd xmm3, esi"},
        { 4, [](X64& a) { a.movupsLoadRax(3); }, "0F1018", "movups xmm3, [rax]"},

};

}  // namespace

bool NativeKernel::vectorEncodingSelfTest(std::string& err) {
    for (const EncCase& c : kEncCases) {
        X64 a; a.pw = c.lanes; a.vshift = kVecFrame;   // slots as inside the System V vector loop
        c.emit(a);
        std::string got;
        for (uint8_t b : a.code) { char h[3]; std::snprintf(h, sizeof h, "%02X", b); got += h; }
        if (got != c.hex) { err = std::string(c.asmText) + " (" + std::to_string(c.lanes) + " lanes): emitted " + got + ", expected " + c.hex; return false; }
    }
    return true;
}

const char* NativeKernel::abi() { return hostWantsWin64() ? "win64" : "sysv"; }

std::unique_ptr<NativeKernel> NativeKernel::compileSource(const std::string& source,
                                                         const std::string& name,
                                                         std::string& err) {
    ParseResult pr = parse(source);
    if (!pr.ok) { err = pr.error; return nullptr; }
    const Kernel* target = nullptr;
    if (!name.empty()) { for (auto& kp : pr.module->kernels) if (kp->name == name) { target = kp.get(); break; } }
    else { for (auto& kp : pr.module->kernels) if (kp->isGlobal) { target = kp.get(); break; } }
    if (!target) { err = "kernel not found"; return nullptr; }

    const bool win64 = hostWantsWin64();
    Lowerer low(*target, win64);
    if (!low.compile()) { err = low.err; return nullptr; }
    auto impl = std::make_unique<NativeKernelImpl>((int)target->params.size(), win64, low.vectorLanes);
    if (!impl->init(low.asm_.code, low.asm_.prologEnd)) {
        err = "native: could not map executable memory";
        return nullptr;
    }
    return impl;
}

#else   // not x86-64 — this tier emits x86-64 only; AArch64 hosts use the SSA tier.

const char* NativeKernel::abi() { return "none"; }
bool NativeKernel::vectorEncodingSelfTest(std::string&) { return true; }   // nothing is emitted here

std::unique_ptr<NativeKernel> NativeKernel::compileSource(const std::string&, const std::string&, std::string& err) {
    err = "native tier: x86-64 hosts only (AArch64 uses the SSA native backend)";
    return nullptr;
}

#endif

}  // namespace frontend
}  // namespace compiler
}  // namespace vgre
