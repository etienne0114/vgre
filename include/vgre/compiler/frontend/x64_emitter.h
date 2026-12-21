#ifndef VGRE_COMPILER_FRONTEND_X64_EMITTER_H
#define VGRE_COMPILER_FRONTEND_X64_EMITTER_H

// The from-scratch x86-64 machine-code emitter shared by VGRE's LLVM-free JITs:
// the native CUDA-C kernel tier (src/compiler/frontend/native_kernel_x64.cpp) and
// the HLO fused-region JIT (src/xla/fusion_jit.cpp). Byte encoders for exactly the
// instructions those JITs use (every packed form is checked against llvm-mc by
// NativeKernel::vectorEncodingSelfTest), plus W^X executable memory with Win64
// unwind registration. Internal: header-only, x86-64 hosts only.

#if defined(__x86_64__) || defined(_M_X64)

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#endif

namespace vgre {
namespace compiler {
namespace frontend {
namespace x64 {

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
    // r = (int)trunc(r) per lane, 0x80000000 when out of range or NaN (= cvttss2si per lane)
    void cvttps2dq(int r) {
        if (pw == 16) evex(1, 2, 0);
        else if (pw == 8) { u8(0xC5); u8(0xFE); }
        else { u8(0xF3); u8(0x0F); }
        u8(0x5B); u8((uint8_t)(0xC0 | (r << 3) | r));
    }
    // dst <<= src / dst >>= src (arithmetic) per lane, by each lane's count: vpsllvd 47 /
    // vpsravd 46 (AVX2 at 8 lanes, AVX-512F at 16; SSE has no per-lane count). A count
    // above 31 gives 0 / the sign, unlike the scalar shift's 5-bit mask: callers mask it.
    void shiftVar(uint8_t opc, int dst, int src) { pfx66_38(dst); u8(opc); u8((uint8_t)(0xC0 | (dst << 3) | src)); }
    // trunc(a / b) per 32-bit int lane, computed in double: exact for 32-bit operands
    // (the rounding error, under 2^-21/|b|, never reaches the 1/|b| that separates a
    // non-integer quotient from an integer), and 0x80000000 where the quotient is out of
    // range, infinite or NaN (b == 0; INT_MIN / -1, which is INT_MIN as the scalar `neg`
    // gives). Each half of the lanes is widened, divided, truncated, and the halves are
    // joined again, in place: a = trunc(a / b). a, b, t, u must all differ.
    void idivLanes(int a, int b, int t, int u) {
        auto rm = [&](int reg, int r) { u8((uint8_t)(0xC0 | (reg << 3) | r)); };
        auto evexW1 = [&](int vvvv) { u8(0x62); u8(0xF1); u8((uint8_t)(0x80 | ((~vvvv & 15) << 3) | 4 | 1)); u8(0x48); };
        auto cvtLo = [&](int d, int s) {   // the low half's ints → doubles
            if (pw == 16) evex(1, 2, 0); else if (pw == 8) { u8(0xC5); u8(0xFE); } else { u8(0xF3); u8(0x0F); }
            u8(0xE6); rm(d, s);
        };
        auto hi = [&](int d, int s) {      // the high half of s into the low half of d
            if (pw == 16) { evex(3, 1, 0); u8(0x3B); rm(s, d); u8(1); }
            else if (pw == 8) { u8(0xC4); u8(0xE3); u8(0x7D); u8(0x39); rm(s, d); u8(1); }
            else { u8(0x66); u8(0x0F); u8(0x70); rm(d, s); u8(0x4E); }
        };
        auto div = [&](int d, int s) {     // d /= s (packed double)
            if (pw == 16) evexW1(d); else if (pw == 8) { u8(0xC5); u8((uint8_t)(0x80 | ((~d & 15) << 3) | 4 | 1)); } else { u8(0x66); u8(0x0F); }
            u8(0x5E); rm(d, s);
        };
        auto cvtt = [&](int d) {           // doubles → truncated ints in the low half (upper zeroed)
            if (pw == 16) evexW1(0); else if (pw == 8) { u8(0xC5); u8(0xFD); } else { u8(0x66); u8(0x0F); }
            u8(0xE6); rm(d, d);
        };
        auto join = [&](int d, int s) {    // d's high half = s's low half
            if (pw == 16) { evex(3, 1, d); u8(0x3A); rm(d, s); u8(1); }
            else if (pw == 8) { u8(0xC4); u8(0xE3); u8((uint8_t)(((~d & 15) << 3) | 4 | 1)); u8(0x38); rm(d, s); u8(1); }
            else { u8(0x66); u8(0x0F); u8(0x6C); rm(d, s); }
        };
        hi(t, a); cvtLo(t, t); hi(u, b); cvtLo(u, u); div(t, u); cvtt(t);   // the high half's quotients
        cvtLo(a, a); cvtLo(u, b); div(a, u); cvtt(a);                       // the low half's, over a
        join(a, t);
    }
    // r = the 32-bit elements at [base + idx*4] for each lane whose mask lane m has its sign
    // bit set; the other lanes keep r and read nothing (vgatherdps 92 / vpgatherdd 90 — AVX2
    // with a vector mask, consumed; AVX-512F through k1). Indices are signed dwords, as the
    // scalar code sign-extends a C int index. r, idx and m must differ.
    void gather(bool isInt, int r, int base, int idx, int m) {
        if (pw == 16) { vecToK(m); evex(2, 1, 0, 1); }
        else { u8(0xC4); u8(0xE2); u8((uint8_t)(((~m & 15) << 3) | 4 | 1)); }
        u8(isInt ? 0x90 : 0x92); u8((uint8_t)((r << 3) | 4)); u8((uint8_t)(0x80 | (idx << 3) | base));
    }
    void movdEsiP(int r) {   // xmm r = esi
        if (pw >= 8) { u8(0xC5); u8(0xF9); } else { u8(0x66); u8(0x0F); }
        u8(0x6E); u8((uint8_t)(0xC0 | (r << 3) | 6));
    }
    void movupsLoadRax(int r) { pfx(0); u8(0x10); u8((uint8_t)(r << 3)); }   // = [rax]
    void addEsiImm8(int8_t v) { u8(0x83); u8(0xC6); u8((uint8_t)v); }   // add esi, imm8
    void cmpEaxSlot(int off) { u8(0x3B); slot(0, off); }                 // cmp eax, [slot]
    void addEaxEsi() { u8(0x01); u8(0xF0); }                             // add eax, esi (zero-extends into rax)

    // ── used by the HLO fused-region JIT (src/xla/fusion_jit.cpp) ──
    // roundps dst, src, imm (SSE4.1 at 4 lanes, AVX at 8): imm 9 floor, 10 ceil,
    // 12 the MXCSR mode (nearest-even by default) — all with the inexact exception masked.
    void roundPs(int dst, int src, uint8_t imm) {
        if (pw == 8) { u8(0xC4); u8(0xE3); u8(0x7D); }
        else { u8(0x66); u8(0x0F); u8(0x3A); }
        u8(0x08); u8((uint8_t)(0xC0 | (dst << 3) | src)); u8(imm);
    }
    // cvtps2dq dst, src: float lanes → int32 under the MXCSR mode (round to nearest even)
    void cvtps2dq(int dst, int src) { pfx66(0); u8(0x5B); u8((uint8_t)(0xC0 | (dst << 3) | src)); }
    void leaSlot(int reg, int off) { u8(0x48); u8(0x8D); slot(reg, off); }          // lea r64, [slot]
    void movabsReg(int reg, uint64_t v) { u8(0x48); u8((uint8_t)(0xB8 | reg)); for (int i = 0; i < 8; ++i) u8((uint8_t)(v >> (8 * i))); }
    void storeR64Slot(int reg, int off) { u8(0x48); u8(0x89); slot(reg, off); }    // mov [slot], r64
    void loadR64Slot(int reg, int off) { u8(0x48); u8(0x8B); slot(reg, off); }     // mov r64, [slot]
    void storeR32Slot(int reg, int off) { u8(0x89); slot(reg, off); }              // mov [slot], r32
    void loadR32Slot(int reg, int off) { u8(0x8B); slot(reg, off); }               // mov r32, [slot]
    // mov r64, [rdi + disp32]: the k-th pointer of an argument array of any length
    void movArg32(int reg, int k) { u8(0x48); u8(0x8B); u8((uint8_t)(0x80 | (reg << 3) | 7)); u32((uint32_t)(8 * k)); }

    void patchRel32(size_t at, size_t target) {
        int32_t rel = (int32_t)(target - (at + 4));
        for (int i = 0; i < 4; ++i) code[at + i] = (uint8_t)((uint32_t)rel >> (8 * i));
    }
};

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

}  // namespace x64
}  // namespace frontend
}  // namespace compiler
}  // namespace vgre

#endif  // x86-64
#endif  // VGRE_COMPILER_FRONTEND_X64_EMITTER_H
