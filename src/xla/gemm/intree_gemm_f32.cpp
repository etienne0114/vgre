// In-tree SIMD GEMM (fp32) — see include/vgre/xla/intree_gemm.h.
//
// BLIS-style structure:
//   for jc (NC cols of B)            — L3 block
//     for pc (KC of contraction)     — L2 block; pack B panel here
//       for ic (MC rows of A)        — L2 block; pack A panel here
//         for jr (NR micro-cols)
//           for ir (MR micro-rows)
//             micro-kernel: MR×NR register-blocked FMA over the KC panel
//
// A is packed into MR-row panels (Apack[k*MR + r]); B into NR-col panels
// (Bpack[k*NR + c]); both zero-padded at the edges so the micro-kernel always
// runs a full MR×NR tile and the result's valid sub-block is stored back. The
// transpose flags are folded into the packing so the hot loop is layout-free.

#include "vgre/xla/intree_gemm.h"
#include "vgre/xla/half.h"
#include "vgre/xla/thread_pool.h"
#include "vgre/common/cpu_features.h"
#include "vgre/common/os_backend.h"
#if defined(VGRE_XLA_RUNTIME_AMX)
#include "vgre/runtime/vector_engine.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <type_traits>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#  include <immintrin.h>
#  define VGRE_GEMM_X86 1
#endif

// The AVX-512 micro-kernel is compiled unconditionally on GCC/Clang and selected
// at runtime (__builtin_cpu_supports), because their <immintrin.h> always
// declares the _mm512_* intrinsics regardless of the -march baseline. clang-cl's
// MSVC-mode <immintrin.h> instead hides <avx512fintrin.h> unless __AVX512F__ is
// defined (i.e. built with /arch:AVX512), so on an AVX2-baseline clang-cl build
// the _mm512_* intrinsics are undeclared and the kernel cannot be compiled. Gate
// its compilation (and its runtime selection) on that: such a build cleanly uses
// the AVX2/scalar kernels instead — the AVX-512 path is a runtime-optional fast
// path, so dropping it changes speed, never correctness.
// AArch64: Advanced SIMD (NEON) is architecturally mandatory, so its
// micro-kernel needs no runtime check (Apple Silicon, Graviton, Ampere, Pi 4/5).
#if defined(__aarch64__) || defined(_M_ARM64)
#  include <arm_neon.h>
#  define VGRE_GEMM_NEON 1
#endif

#if defined(VGRE_GEMM_X86) && (defined(__GNUC__) || defined(__clang__)) && \
    (!defined(_MSC_VER) || defined(__AVX512F__))
#  define VGRE_GEMM_HAS_AVX512 1
#endif

namespace vgre {
namespace xla {
namespace intree {

namespace {

// Micro-tile + cache blocking. MR×NR is the register tile; KC/MC/NC the cache
// blocks, derived once from this machine's caches (see blocking()).
constexpr int MR = 6;
constexpr int NR = 16;     // 2 × 8-wide AVX2 vectors

// The analytical BLIS model (Low et al., "Analytical Modeling Is Enough for
// High-Performance BLIS", TOMS 2016):
//   KC — an NR×KC packed B micro-panel fills about half of L1d, leaving room for
//        the MR×KC A micro-panel and the C tile streaming through;
//   MC — the MC×KC packed A block fills about a quarter of L2 (two hardware
//        threads may share it, and B micro-panels pass through it), in whole
//        groups of four MR micro-panels;
//   NC — the KC×NC packed B block (shared by every worker) fills half of L3.
// Missing levels fall back to 32 KB / 1 MB / 4×L2. VGRE_GEMM_BLOCKING=kc,mc,nc
// overrides (rounded to the micro-tile and clamped). The blocking only changes
// speed and the K-blocked summation order — every path in this file uses the
// same KC, so decode (small-M) and prefill results stay bit-identical.
struct Blocking { int kc, mc, nc; };

int roundClamp(long v, int mult, int lo, int hi) {
    v = v / mult * mult;
    return (int)std::max<long>(lo, std::min<long>(hi, v));
}

Blocking computeBlocking() {
    size_t l1 = vgre::os::get_data_cache_size(1);
    size_t l2 = vgre::os::get_data_cache_size(2);
    size_t l3 = vgre::os::get_data_cache_size(3);
    if (l1 < 8 * 1024) l1 = 32 * 1024;
    if (l2 < l1) l2 = 1024 * 1024;
    if (l3 < l2) l3 = 4 * l2;
    Blocking b;
    b.kc = roundClamp((long)(l1 / 2 / (NR * sizeof(float))), 16, 128, 1024);
    b.mc = roundClamp((long)(l2 / 4 / ((size_t)b.kc * sizeof(float))), 4 * MR, 8 * MR, 1020);
    b.nc = roundClamp((long)(l3 / 2 / ((size_t)b.kc * sizeof(float))), NR, 16 * NR, 8192);
    if (const char* env = std::getenv("VGRE_GEMM_BLOCKING"); env && env[0]) {
        long kc = 0, mc = 0, nc = 0;
        if (std::sscanf(env, "%ld,%ld,%ld", &kc, &mc, &nc) == 3 && kc > 0 && mc > 0 && nc > 0) {
            b.kc = roundClamp(kc, 1, 16, 4096);
            b.mc = roundClamp(mc, MR, MR, 4096);
            b.nc = roundClamp(nc, NR, NR, 65536);
        }
    }
    return b;
}

const Blocking& blocking() {
    static const Blocking b = computeBlocking();
    return b;
}

// ── Runtime ISA detection ────────────────────────────────────────────────────
enum class Isa { Scalar, Avx2, Avx512, Neon };

Isa detectIsa() {
#if defined(VGRE_GEMM_NEON)
    return Isa::Neon;
#endif
#if defined(VGRE_GEMM_X86) && (defined(__GNUC__) || defined(__clang__))
    // AVX-512F micro-kernel is selected only when present; otherwise AVX2+FMA.
#ifdef VGRE_GEMM_HAS_AVX512
    if (vgre::cpu::supports("avx512f")) return Isa::Avx512;
#endif
    if (vgre::cpu::supports("avx2") && vgre::cpu::supports("fma"))
        return Isa::Avx2;
#endif
    return Isa::Scalar;
}

const Isa g_isa = detectIsa();

// ── Element widening to f32 (folds storage dtype into packing) ───────────────
// Pack always produces f32 panels for the shared micro-kernel. The input matrix
// keeps its native storage width; only the small cache-resident panel is f32.
inline float to_f32(float x)    { return x; }                 // fp32 passthrough
inline float to_f32(uint16_t x) { return bf16_to_f32(x); }    // bf16 → f32

#if defined(VGRE_GEMM_X86) && (defined(__GNUC__) || defined(__clang__))
// Widen contiguous bfloat16 values without a scalar conversion per element.
// Shifting the 16-bit payload into the high half of an f32 is exactly the
// bf16_to_f32 mapping, including signed zero, infinities and NaN payloads.
__attribute__((target("avx2")))
inline void widenBf16x8(const uint16_t* src, float* dst) {
    const __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src));
    const __m256i words = _mm256_cvtepu16_epi32(packed);
    const __m256i bits = _mm256_slli_epi32(words, 16);
    _mm256_storeu_ps(dst, _mm256_castsi256_ps(bits));
}

__attribute__((target("avx2")))
inline void widenBf16x4(const uint16_t* src, float* dst) {
    const __m128i packed = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src));
    const __m256i words = _mm256_cvtepu16_epi32(packed);
    const __m256i bits = _mm256_slli_epi32(words, 16);
    _mm_storeu_ps(dst, _mm256_castps256_ps128(_mm256_castsi256_ps(bits)));
}

bool bf16PackAvx2Available() {
    static const bool available = vgre::cpu::supports("avx2");
    return available;
}
#endif

// ── Packing (folds in transpose + widening) ──────────────────────────────────
// A(m,k): transA ? A[k*M+m] : A[m*K+k].  Pack rows [ic, ic+mr) × cols [pc,pc+kc)
// into MR-row panels: dst[k*MR + r], zero-padded for r >= mr.
template <typename T>
inline void packA(bool transA, int64_t M, int64_t K, const T* A,
                  int64_t ic, int mr, int64_t pc, int kc, float* dst) {
#if defined(VGRE_GEMM_X86) && (defined(__GNUC__) || defined(__clang__))
    bool useBf16Avx2 = false;
    if constexpr (std::is_same<T, uint16_t>::value)
        useBf16Avx2 = bf16PackAvx2Available();
#endif
    for (int k = 0; k < kc; ++k) {
        const int64_t kk = pc + k;
        float* col = dst + (int64_t)k * MR;
        if constexpr (std::is_same<T, uint16_t>::value) {
            int r = 0;
#if defined(VGRE_GEMM_X86) && (defined(__GNUC__) || defined(__clang__))
            if (transA && useBf16Avx2) {
                for (; r + 4 <= mr; r += 4)
                    widenBf16x4(A + kk * M + ic + r, col + r);
            }
#endif
            for (; r < mr; ++r) {
                const int64_t mm = ic + r;
                col[r] = to_f32(transA ? A[kk * M + mm] : A[mm * K + kk]);
            }
        } else {
            for (int r = 0; r < mr; ++r) {
                const int64_t mm = ic + r;
                col[r] = to_f32(transA ? A[kk * M + mm] : A[mm * K + kk]);
            }
        }
        for (int r = mr; r < MR; ++r) col[r] = 0.0f;
    }
}

// B(k,n): transB ? B[n*K+k] : B[k*N+n].  Pack rows [pc,pc+kc) × cols [jc,jc+nr)
// into NR-col panels: dst[k*NR + c], zero-padded for c >= nr.
template <typename T>
inline void packB(bool transB, int64_t N, int64_t K, const T* B,
                  int64_t pc, int kc, int64_t jc, int nr, float* dst) {
#if defined(VGRE_GEMM_X86) && (defined(__GNUC__) || defined(__clang__))
    bool useBf16Avx2 = false;
    if constexpr (std::is_same<T, uint16_t>::value)
        useBf16Avx2 = bf16PackAvx2Available();
#endif
    for (int k = 0; k < kc; ++k) {
        const int64_t kk = pc + k;
        float* row = dst + (int64_t)k * NR;
        if constexpr (std::is_same<T, uint16_t>::value) {
            int c = 0;
#if defined(VGRE_GEMM_X86) && (defined(__GNUC__) || defined(__clang__))
            if (!transB && useBf16Avx2) {
                for (; c + 8 <= nr; c += 8)
                    widenBf16x8(B + kk * N + jc + c, row + c);
            }
#endif
            for (; c < nr; ++c) {
                const int64_t nn = jc + c;
                row[c] = to_f32(transB ? B[nn * K + kk] : B[kk * N + nn]);
            }
        } else {
            for (int c = 0; c < nr; ++c) {
                const int64_t nn = jc + c;
                row[c] = to_f32(transB ? B[nn * K + kk] : B[kk * N + nn]);
            }
        }
        for (int c = nr; c < NR; ++c) row[c] = 0.0f;
    }
}

// ── Scalar micro-kernel (portable reference / fallback) ──────────────────────
// Accumulates an MR×NR tile over kc into cbuf (MR×NR, row-major).
inline void microScalar(int kc, const float* Ap, const float* Bp, float* cbuf) {
    std::memset(cbuf, 0, sizeof(float) * MR * NR);
    for (int k = 0; k < kc; ++k) {
        const float* a = Ap + (int64_t)k * MR;
        const float* b = Bp + (int64_t)k * NR;
        for (int r = 0; r < MR; ++r) {
            const float ar = a[r];
            float* cr = cbuf + r * NR;
            for (int c = 0; c < NR; ++c) cr[c] += ar * b[c];
        }
    }
}

#if defined(VGRE_GEMM_X86) && (defined(__GNUC__) || defined(__clang__))
// ── AVX2/FMA micro-kernel: 6×16 (6 rows × two __m256 columns) ────────────────
__attribute__((target("avx2,fma")))
void microAvx2(int kc, const float* Ap, const float* Bp, float* cbuf) {
    __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
    __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
    __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps();
    __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps();
    __m256 c40 = _mm256_setzero_ps(), c41 = _mm256_setzero_ps();
    __m256 c50 = _mm256_setzero_ps(), c51 = _mm256_setzero_ps();

    for (int k = 0; k < kc; ++k) {
        const float* a = Ap + (int64_t)k * MR;
        const float* b = Bp + (int64_t)k * NR;
        const __m256 b0 = _mm256_loadu_ps(b);
        const __m256 b1 = _mm256_loadu_ps(b + 8);
        __m256 av;
        av = _mm256_broadcast_ss(a + 0); c00 = _mm256_fmadd_ps(av, b0, c00); c01 = _mm256_fmadd_ps(av, b1, c01);
        av = _mm256_broadcast_ss(a + 1); c10 = _mm256_fmadd_ps(av, b0, c10); c11 = _mm256_fmadd_ps(av, b1, c11);
        av = _mm256_broadcast_ss(a + 2); c20 = _mm256_fmadd_ps(av, b0, c20); c21 = _mm256_fmadd_ps(av, b1, c21);
        av = _mm256_broadcast_ss(a + 3); c30 = _mm256_fmadd_ps(av, b0, c30); c31 = _mm256_fmadd_ps(av, b1, c31);
        av = _mm256_broadcast_ss(a + 4); c40 = _mm256_fmadd_ps(av, b0, c40); c41 = _mm256_fmadd_ps(av, b1, c41);
        av = _mm256_broadcast_ss(a + 5); c50 = _mm256_fmadd_ps(av, b0, c50); c51 = _mm256_fmadd_ps(av, b1, c51);
    }
    _mm256_storeu_ps(cbuf +  0, c00); _mm256_storeu_ps(cbuf +  8, c01);
    _mm256_storeu_ps(cbuf + 16, c10); _mm256_storeu_ps(cbuf + 24, c11);
    _mm256_storeu_ps(cbuf + 32, c20); _mm256_storeu_ps(cbuf + 40, c21);
    _mm256_storeu_ps(cbuf + 48, c30); _mm256_storeu_ps(cbuf + 56, c31);
    _mm256_storeu_ps(cbuf + 64, c40); _mm256_storeu_ps(cbuf + 72, c41);
    _mm256_storeu_ps(cbuf + 80, c50); _mm256_storeu_ps(cbuf + 88, c51);
}

// ── AVX-512 micro-kernel: 6×16 (6 rows × one __m512) ─────────────────────────
// Same algorithm as microAvx2, one 16-wide ZMM per row (NR == 16). Selected on
// CPUs with AVX-512F; correct by construction (identical math, wider vectors).
#ifdef VGRE_GEMM_HAS_AVX512
__attribute__((target("avx512f")))
void microAvx512(int kc, const float* Ap, const float* Bp, float* cbuf) {
    __m512 c0 = _mm512_setzero_ps(), c1 = _mm512_setzero_ps(), c2 = _mm512_setzero_ps();
    __m512 c3 = _mm512_setzero_ps(), c4 = _mm512_setzero_ps(), c5 = _mm512_setzero_ps();
    for (int k = 0; k < kc; ++k) {
        const float* a = Ap + (int64_t)k * MR;
        const __m512 b = _mm512_loadu_ps(Bp + (int64_t)k * NR);   // NR == 16
        c0 = _mm512_fmadd_ps(_mm512_set1_ps(a[0]), b, c0);
        c1 = _mm512_fmadd_ps(_mm512_set1_ps(a[1]), b, c1);
        c2 = _mm512_fmadd_ps(_mm512_set1_ps(a[2]), b, c2);
        c3 = _mm512_fmadd_ps(_mm512_set1_ps(a[3]), b, c3);
        c4 = _mm512_fmadd_ps(_mm512_set1_ps(a[4]), b, c4);
        c5 = _mm512_fmadd_ps(_mm512_set1_ps(a[5]), b, c5);
    }
    _mm512_storeu_ps(cbuf +  0, c0); _mm512_storeu_ps(cbuf + 16, c1);
    _mm512_storeu_ps(cbuf + 32, c2); _mm512_storeu_ps(cbuf + 48, c3);
    _mm512_storeu_ps(cbuf + 64, c4); _mm512_storeu_ps(cbuf + 80, c5);
}
#endif  // VGRE_GEMM_HAS_AVX512
#endif

#if defined(VGRE_GEMM_NEON)
// ── NEON micro-kernel: 6×16 (6 rows × four float32x4 columns) ───────────────
// 24 accumulators + 4 B vectors fit AArch64's 32 vector registers; one fused
// multiply-add per lane per k, the same algorithm as the AVX2 kernel.
inline void microNeon(int kc, const float* Ap, const float* Bp, float* cbuf) {
    float32x4_t c[MR][4];
    for (int r = 0; r < MR; ++r)
        for (int j = 0; j < 4; ++j) c[r][j] = vdupq_n_f32(0.0f);
    for (int k = 0; k < kc; ++k) {
        const float* a = Ap + (int64_t)k * MR;
        const float* b = Bp + (int64_t)k * NR;
        const float32x4_t b0 = vld1q_f32(b), b1 = vld1q_f32(b + 4);
        const float32x4_t b2 = vld1q_f32(b + 8), b3 = vld1q_f32(b + 12);
        for (int r = 0; r < MR; ++r) {
            const float32x4_t av = vdupq_n_f32(a[r]);
            c[r][0] = vfmaq_f32(c[r][0], av, b0);
            c[r][1] = vfmaq_f32(c[r][1], av, b1);
            c[r][2] = vfmaq_f32(c[r][2], av, b2);
            c[r][3] = vfmaq_f32(c[r][3], av, b3);
        }
    }
    for (int r = 0; r < MR; ++r)
        for (int j = 0; j < 4; ++j) vst1q_f32(cbuf + r * NR + j * 4, c[r][j]);
}
#endif

inline void microKernel(int kc, const float* Ap, const float* Bp, float* cbuf) {
#if defined(VGRE_GEMM_NEON)
    microNeon(kc, Ap, Bp, cbuf);
    return;
#endif
#if defined(VGRE_GEMM_X86) && (defined(__GNUC__) || defined(__clang__))
#ifdef VGRE_GEMM_HAS_AVX512
    if (g_isa == Isa::Avx512) { microAvx512(kc, Ap, Bp, cbuf); return; }
#endif
    if (g_isa == Isa::Avx2)   { microAvx2(kc, Ap, Bp, cbuf); return; }
#endif
    microScalar(kc, Ap, Bp, cbuf);
}

// ── Shared blocking driver (templated on operand storage type) ───────────────
// TA/TB are the in-memory storage types of A/B (float or bf16-as-uint16). The
// pack step widens them to f32, so a single micro-kernel + blocking strategy
// serves every input dtype. Output and accumulation are always f32.
// Per-thread pack-buffer scratch, reused across GEMM calls and sized to the
// problem (not the cache block): a small product no longer allocates and zeroes
// a multi-megabyte KC×NC panel on every call, which made tiny GEMMs (training
// small models, attention heads) cost milliseconds each. A depth stack keeps a
// GEMM nested inside another on the same thread (a pool task calling GEMM) from
// reusing the outer call's buffer.
class PackScratch {
public:
    PackScratch() : level_(depth()++) {
        if (stack().size() <= level_) stack().resize(level_ + 1);
    }
    ~PackScratch() { --depth(); }
    float* get(size_t n) {
        std::vector<float>& v = stack()[level_];
        if (v.size() < n) v.resize(n);
        return v.data();
    }
private:
    static std::vector<std::vector<float>>& stack() { thread_local std::vector<std::vector<float>> s; return s; }
    static size_t& depth() { thread_local size_t d = 0; return d; }
    size_t level_;
};

// Pack-buffer extents for an M×N×K product (panels keep the KC stride).
inline size_t packBFloats(int64_t N, int KC, int NC, int NR_) {
    const int64_t nc = std::min<int64_t>(NC, N);
    return (size_t)((nc + NR_ - 1) / NR_) * NR_ * KC;
}
inline size_t packAFloats(int64_t M, int KC, int MC, int MR_) {
    const int64_t mc = std::min<int64_t>(MC, M);
    return (size_t)((mc + MR_ - 1) / MR_) * MR_ * KC;
}

template <typename TA, typename TB>
void gemm_rows_impl(bool transA, bool transB,
                    int64_t M, int64_t N, int64_t K,
                    const TA* A, const TB* B, float* C,
                    int64_t m0, int64_t m1) {
    (void)M;
    if (m1 <= m0 || N <= 0 || K <= 0) return;
    const int KC = blocking().kc, MC = blocking().mc, NC = blocking().nc;
    (void)MC; (void)NC;

    // Thread-local pack buffers (reused across tiles; sized to the cache blocks).
    PackScratch sa, sb;
    float* const ApackP = sa.get(packAFloats(m1 - m0, KC, MC, MR));
    float* const BpackP = sb.get(packBFloats(N, KC, NC, NR));
    alignas(64) float cbuf[MR * NR];

    for (int64_t jc = 0; jc < N; jc += NC) {
        const int nc = (int)std::min<int64_t>(NC, N - jc);
        for (int64_t pc = 0; pc < K; pc += KC) {
            const int kc = (int)std::min<int64_t>(KC, K - pc);
            const bool firstK = (pc == 0);

            // Pack the B panel (kc × nc) once per (jc,pc), as NR-col sub-panels.
            for (int jr = 0; jr < nc; jr += NR) {
                const int nr = std::min(NR, nc - jr);
                packB(transB, N, K, B, pc, kc, jc + jr, nr,
                      BpackP + (size_t)jr * KC);
            }

            for (int64_t ic = m0; ic < m1; ic += MC) {
                const int mc = (int)std::min<int64_t>(MC, m1 - ic);
                // Pack the A panel (mc × kc) as MR-row sub-panels.
                for (int ir = 0; ir < mc; ir += MR) {
                    const int mr = std::min(MR, mc - ir);
                    packA(transA, M, K, A, ic + ir, mr, pc, kc,
                          ApackP + (size_t)ir * KC);
                }

                for (int jr = 0; jr < nc; jr += NR) {
                    const int nr = std::min(NR, nc - jr);
                    const float* Bp = BpackP + (size_t)jr * KC;
                    for (int ir = 0; ir < mc; ir += MR) {
                        const int mr = std::min(MR, mc - ir);
                        const float* Ap = ApackP + (size_t)ir * KC;
                        microKernel(kc, Ap, Bp, cbuf);

                        // Store/accumulate the valid mr×nr sub-block into C.
                        for (int r = 0; r < mr; ++r) {
                            float* crow = C + (ic + ir + r) * N + (jc + jr);
                            const float* src = cbuf + r * NR;
                            if (firstK)
                                for (int c = 0; c < nr; ++c) crow[c]  = src[c];
                            else
                                for (int c = 0; c < nr; ++c) crow[c] += src[c];
                        }
                    }
                }
            }
        }
    }
}

// ── Multi-threaded driver (shared B panel, parallel row blocks) ──────────────
// BLIS-style parallelization of the 2nd loop around the micro-kernel: for each
// (jc,pc) the B panel is packed ONCE into a shared buffer, then the M-row blocks
// (ic) are distributed across the thread pool. Each thread packs only its own A
// panel; B is read-only shared. Row blocks write disjoint rows of C, and the pc
// loop is sequential so the firstK store / later accumulate is race-free.
template <typename TA, typename TB>
void gemm_threaded_impl(bool transA, bool transB,
                        int64_t M, int64_t N, int64_t K,
                        const TA* A, const TB* B, float* C) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    vgre::xla::ThreadPool& pool = vgre::xla::ThreadPool::global();
    const int KC = blocking().kc, MC = blocking().mc, NC = blocking().nc;
    (void)MC; (void)NC;

    PackScratch sb;                              // shared, read-only during the parallel region
    float* const BpackP = sb.get(packBFloats(N, KC, NC, NR));
    for (int64_t jc = 0; jc < N; jc += NC) {
        const int nc = (int)std::min<int64_t>(NC, N - jc);
        for (int64_t pc = 0; pc < K; pc += KC) {
            const int kc = (int)std::min<int64_t>(KC, K - pc);
            const bool firstK = (pc == 0);

            // Pack the shared B panel in parallel (NR-column micro-panels are disjoint).
            const int64_t nPanels = (nc + NR - 1) / NR;
            pool.parallelFor(nPanels, 8, [&](int64_t p) {
                const int jr = (int)p * NR;
                const int nr = std::min(NR, nc - jr);
                packB(transB, N, K, B, pc, kc, jc + jr, nr, BpackP + (size_t)jr * KC);
            });

            // Row blocks: at most MC rows, but small enough that every worker gets
            // one (a 256-row prefill would otherwise be only two MC blocks on an
            // 8-thread machine). The row split never changes any C element's
            // summation order.
            const int64_t workers = std::max<int64_t>(1, (int64_t)pool.concurrency());
            const int64_t perWorker = ((M + workers - 1) / workers + MR - 1) / MR * MR;
            const int64_t mcB = std::max<int64_t>(MR, std::min<int64_t>(MC, perWorker));
            const int64_t nIc = (M + mcB - 1) / mcB;
            const float* Bp0 = BpackP;
            std::function<void(int64_t)> body = [&](int64_t blk) {
                const int64_t ic = blk * mcB;
                const int mc = (int)std::min<int64_t>(mcB, M - ic);
                thread_local std::vector<float> Apack;   // a task never nests a GEMM
                const size_t aNeed = packAFloats(mcB, KC, MC, MR);
                if (Apack.size() < aNeed) Apack.resize(aNeed);
                alignas(64) float cbuf[MR * NR];

                for (int ir = 0; ir < mc; ir += MR) {
                    const int mr = std::min(MR, mc - ir);
                    packA(transA, M, K, A, ic + ir, mr, pc, kc, Apack.data() + (size_t)ir * KC);
                }
                for (int jr = 0; jr < nc; jr += NR) {
                    const int nr = std::min(NR, nc - jr);
                    const float* Bp = Bp0 + (size_t)jr * KC;
                    for (int ir = 0; ir < mc; ir += MR) {
                        const int mr = std::min(MR, mc - ir);
                        microKernel(kc, Apack.data() + (size_t)ir * KC, Bp, cbuf);
                        for (int r = 0; r < mr; ++r) {
                            float* crow = C + (ic + ir + r) * N + (jc + jr);
                            const float* src = cbuf + r * NR;
                            if (firstK) for (int c = 0; c < nr; ++c) crow[c]  = src[c];
                            else        for (int c = 0; c < nr; ++c) crow[c] += src[c];
                        }
                    }
                }
            };
            pool.parallelFor(nIc, 1, body);
        }
    }
}

// ── Small-M path (decode GEMV / tiny batches) ──────────────────────────────
// The blocked driver packs the whole B panel on one thread and then has a
// single MC row block to hand out, so an M=1 product runs on one core and moves
// B through memory twice. Here B (row-major, K×N) is streamed once, with the
// columns split across the pool. The arithmetic per output element is exactly
// the micro-kernel's: within each KC block an accumulator starting at 0 adds
// x[k]·b[k][n] in k order (fused multiply-add on the SIMD ISAs, plain
// multiply+add on the scalar one), then the block's sum is stored (first block)
// or added to C — so results are bit-identical to the blocked path, and M=1
// decode equals the corresponding row of a batched prefill.
constexpr int kSmallM = 4;          // rows handled by the small-M path
constexpr int64_t kColChunk = 512;  // columns per task (multiple of NR)

template <int ISA>   // 0 scalar, 1 fma (AVX2 / AVX-512 / NEON)
inline void smallMAccum(int kc, const float* x, const float* B, int64_t ldb, int64_t c0,
                        int width, float* acc) {
    for (int c = 0; c < width; ++c) acc[c] = 0.0f;
    for (int k = 0; k < kc; ++k) {
        const float a = x[k];
        const float* b = B + (int64_t)k * ldb + c0;
        if (ISA == 1) for (int c = 0; c < width; ++c) acc[c] = std::fma(a, b[c], acc[c]);
        else          for (int c = 0; c < width; ++c) acc[c] += a * b[c];
    }
}

#if defined(VGRE_GEMM_X86) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx2,fma")))
void smallMAccumAvx2(int kc, const float* x, const float* B, int64_t ldb, int64_t c0,
                     int width, float* acc) {
    int c = 0;
    for (; c + 16 <= width; c += 16) {
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        for (int k = 0; k < kc; ++k) {
            const __m256 xv = _mm256_broadcast_ss(x + k);
            const float* b = B + (int64_t)k * ldb + c0 + c;
            a0 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(b), a0);
            a1 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(b + 8), a1);
        }
        _mm256_storeu_ps(acc + c, a0);
        _mm256_storeu_ps(acc + c + 8, a1);
    }
    for (; c < width; ++c) {
        float v = 0.0f;
        for (int k = 0; k < kc; ++k) v = std::fma(x[k], B[(int64_t)k * ldb + c0 + c], v);
        acc[c] = v;
    }
}
#endif

#if defined(VGRE_GEMM_NEON)
inline void smallMAccumNeon(int kc, const float* x, const float* B, int64_t ldb, int64_t c0,
                            int width, float* acc) {
    int c = 0;
    for (; c + 16 <= width; c += 16) {
        float32x4_t a0 = vdupq_n_f32(0.0f), a1 = a0, a2 = a0, a3 = a0;
        for (int k = 0; k < kc; ++k) {
            const float32x4_t xv = vdupq_n_f32(x[k]);
            const float* b = B + (int64_t)k * ldb + c0 + c;
            a0 = vfmaq_f32(a0, xv, vld1q_f32(b));
            a1 = vfmaq_f32(a1, xv, vld1q_f32(b + 4));
            a2 = vfmaq_f32(a2, xv, vld1q_f32(b + 8));
            a3 = vfmaq_f32(a3, xv, vld1q_f32(b + 12));
        }
        vst1q_f32(acc + c, a0); vst1q_f32(acc + c + 4, a1);
        vst1q_f32(acc + c + 8, a2); vst1q_f32(acc + c + 12, a3);
    }
    for (; c < width; ++c) {
        float v = 0.0f;
        for (int k = 0; k < kc; ++k) v = std::fma(x[k], B[(int64_t)k * ldb + c0 + c], v);
        acc[c] = v;
    }
}
#endif

void gemmSmallM(int64_t M, int64_t N, int64_t K, const float* A, const float* B, float* C) {
    const int KC = blocking().kc, MC = blocking().mc, NC = blocking().nc;
    (void)MC; (void)NC;
    vgre::xla::ThreadPool& pool = vgre::xla::ThreadPool::global();
    const int64_t nChunks = (N + kColChunk - 1) / kColChunk;
    std::function<void(int64_t)> body = [&](int64_t ci) {
        const int64_t c0 = ci * kColChunk;
        const int width = (int)std::min<int64_t>(kColChunk, N - c0);
        alignas(64) float acc[kColChunk];
        for (int64_t m = 0; m < M; ++m) {
            const float* x = A + m * K;
            float* crow = C + m * N + c0;
            for (int64_t pc = 0; pc < K; pc += KC) {
                const int kc = (int)std::min<int64_t>(KC, K - pc);
                const float* Bk = B + pc * N;
#if defined(VGRE_GEMM_NEON)
                smallMAccumNeon(kc, x + pc, Bk, N, c0, width, acc);
#elif defined(VGRE_GEMM_X86) && (defined(__GNUC__) || defined(__clang__))
                if (g_isa == Isa::Avx2 || g_isa == Isa::Avx512)
                    smallMAccumAvx2(kc, x + pc, Bk, N, c0, width, acc);
                else
                    smallMAccum<0>(kc, x + pc, Bk, N, c0, width, acc);
#else
                smallMAccum<0>(kc, x + pc, Bk, N, c0, width, acc);
#endif
                if (pc == 0) for (int c = 0; c < width; ++c) crow[c] = acc[c];
                else         for (int c = 0; c < width; ++c) crow[c] += acc[c];
            }
        }
    };
    if (nChunks > 1 && pool.concurrency() > 1) pool.parallelFor(nChunks, 1, body);
    else for (int64_t ci = 0; ci < nChunks; ++ci) body(ci);
}

}  // namespace

void gemm_f32_blocking(int* kc, int* mc, int* nc) {
    const Blocking& b = blocking();
    if (kc) *kc = b.kc;
    if (mc) *mc = b.mc;
    if (nc) *nc = b.nc;
}

const char* gemm_f32_isa() {
    switch (g_isa) {
        case Isa::Avx512: return "avx512";
        case Isa::Avx2:   return "avx2";
        case Isa::Neon:   return "neon";
        default:          return "scalar";
    }
}

void gemm_f32_rows(bool transA, bool transB,
                   int64_t M, int64_t N, int64_t K,
                   const float* A, const float* B, float* C,
                   int64_t m0, int64_t m1) {
    gemm_rows_impl<float, float>(transA, transB, M, N, K, A, B, C, m0, m1);
}

void gemm_bf16_rows(bool transA, bool transB,
                    int64_t M, int64_t N, int64_t K,
                    const uint16_t* A, const uint16_t* B, float* C,
                    int64_t m0, int64_t m1) {
#if defined(VGRE_XLA_RUNTIME_AMX)
    if (!transA && !transB && m0 >= 0 && m1 > m0 && m1 <= M) {
        const int64_t rowCount = m1 - m0;
        if (rowCount >= 16 && rowCount % 16 == 0 &&
            N >= 16 && N % 16 == 0 && K >= 32 && K % 32 == 0 &&
            rowCount <= std::numeric_limits<int>::max() &&
            N <= std::numeric_limits<int>::max() &&
            K <= std::numeric_limits<int>::max()) {
            auto& engine = vgre::runtime::VectorEngine::instance();
            if (engine.getCapabilities().amxEnabled) {
                engine.matMulBF16(A + m0 * K, B, C + m0 * N,
                                  static_cast<int>(rowCount), static_cast<int>(N),
                                  static_cast<int>(K));
                return;
            }
        }
    }
#endif
    gemm_rows_impl<uint16_t, uint16_t>(transA, transB, M, N, K, A, B, C, m0, m1);
}

void gemm_f32_threaded(bool transA, bool transB,
                       int64_t M, int64_t N, int64_t K,
                       const float* A, const float* B, float* C) {
    if (!transA && !transB && M > 0 && M <= kSmallM && N > 0 && K > 0) {
        gemmSmallM(M, N, K, A, B, C);
        return;
    }
    gemm_threaded_impl<float, float>(transA, transB, M, N, K, A, B, C);
}

}  // namespace intree
}  // namespace xla
}  // namespace vgre
