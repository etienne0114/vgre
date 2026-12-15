// W8A8 GEMM — see vgre/xla/w8a8_gemm.h. Every kernel computes the same exact int32
// dot products; the float scaling afterwards is shared, so all paths agree bit for bit.
#include "vgre/xla/w8a8_gemm.h"
#include "vgre/common/cpu_features.h"
#include "vgre/xla/thread_pool.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>

#if (defined(__x86_64__) || defined(_M_X64) || defined(__i386__)) && \
    (!defined(_MSC_VER) || (defined(__clang__) && defined(__AVX2__)))
#  include <immintrin.h>
// clang-cl's immintrin.h includes the AVX-VNNI intrinsics only for an AVX-VNNI baseline
// (__AVXVNNI__); they carry their own target attribute, so include them directly.
#  if defined(_MSC_VER) && !defined(__AVXVNNI__)
#    include <avxvnniintrin.h>
#  endif
#  define VGRE_W8A8_X86 1
#endif
#if defined(__aarch64__) || defined(_M_ARM64)
#  include <arm_neon.h>
#  define VGRE_W8A8_NEON 1
// sdot (Armv8.2 dot product) is compiled for every AArch64 build with a target
// attribute and chosen at run time when the CPU has it.
#  if defined(__GNUC__) || defined(__clang__)
#    define VGRE_W8A8_NEON_DOT 1
#    if defined(__linux__)
#      include <sys/auxv.h>
#      ifndef HWCAP_ASIMDDP
#        define HWCAP_ASIMDDP (1UL << 20)
#      endif
#    elif defined(__APPLE__)
#      include <sys/sysctl.h>
#    endif
#  endif
#endif

namespace vgre {
namespace xla {
namespace w8a8 {

namespace {

enum class Isa { Scalar, Avx2, AvxVnni, Neon, NeonDot };

#if defined(VGRE_W8A8_NEON_DOT)
bool armHasDotProd() {
#  if defined(__ARM_FEATURE_DOTPROD)
    return true;
#  elif defined(__linux__)
    return (getauxval(AT_HWCAP) & HWCAP_ASIMDDP) != 0;
#  elif defined(__APPLE__)
    int v = 0;
    size_t len = sizeof v;
    return sysctlbyname("hw.optional.arm.FEAT_DotProd", &v, &len, nullptr, 0) == 0 && v != 0;
#  else
    return false;
#  endif
}
#endif

Isa detectIsa() {
#if defined(VGRE_W8A8_X86)
    if (vgre::cpu::supports("avxvnni")) return Isa::AvxVnni;
    if (vgre::cpu::supports("avx2")) return Isa::Avx2;
    return Isa::Scalar;
#elif defined(VGRE_W8A8_NEON)
#  if defined(VGRE_W8A8_NEON_DOT)
    if (armHasDotProd()) return Isa::NeonDot;
#  endif
    return Isa::Neon;
#else
    return Isa::Scalar;
#endif
}
std::atomic<int> g_forced{-1};
Isa activeIsa() {
    static const Isa detected = detectIsa();
    const int f = g_forced.load(std::memory_order_relaxed);
    return f >= 0 ? (Isa)f : detected;
}

// acc[n] = Σ_k q[k]·w[k][n] for columns [n0, n1) — the reference every kernel matches.
void dotScalar(const int8_t* q, const Packed& W, int32_t* acc, int n0, int n1) {
    const int G = W.Kp / 4;
    for (int n = n0; n < n1; ++n) acc[n] = 0;
    for (int g = 0; g < G; ++g) {
        const int8_t* qa = q + 4 * g;
        const int8_t* wg = W.w.data() + (size_t)g * W.N * 4;
        for (int n = n0; n < n1; ++n) {
            const int8_t* w4 = wg + (size_t)n * 4;
            acc[n] += qa[0] * w4[0] + qa[1] * w4[1] + qa[2] * w4[2] + qa[3] * w4[3];
        }
    }
}

#if defined(VGRE_W8A8_X86)
// AVX2: widen to int16 and vpmaddwd (exact: |q·w| ≤ 127², pair sums ≤ 2·127²).
// madd gives per column two pair sums; vphaddd of the two 4-column halves leaves the
// columns in the order 0 1 4 5 | 2 3 6 7, fixed once at the end.
__attribute__((target("avx2")))
void dotAvx2(const int8_t* q, const Packed& W, int32_t* acc, int n0, int n1) {
    const int G = W.Kp / 4;
    const __m256i order = _mm256_setr_epi32(0, 1, 4, 5, 2, 3, 6, 7);
    int n = n0;
    // 64-column strips, k outermost: eight independent accumulators per k-group
    for (; n + 64 <= n1; n += 64) {
        __m256i s[8];
        for (int j = 0; j < 8; ++j) s[j] = _mm256_setzero_si256();
        for (int g = 0; g < G; ++g) {
            int32_t a4; std::memcpy(&a4, q + 4 * g, 4);
            const __m256i a16 = _mm256_broadcastq_epi64(_mm_cvtepi8_epi16(_mm_cvtsi32_si128(a4)));
            const int8_t* wg = W.w.data() + ((size_t)g * W.N + n) * 4;
            for (int j = 0; j < 8; ++j) {
                const __m256i w8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wg + 32 * j));
                const __m256i lo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(w8));
                const __m256i hi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(w8, 1));
                s[j] = _mm256_add_epi32(s[j], _mm256_hadd_epi32(_mm256_madd_epi16(lo, a16), _mm256_madd_epi16(hi, a16)));
            }
        }
        for (int j = 0; j < 8; ++j)
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc + n + 8 * j), _mm256_permutevar8x32_epi32(s[j], order));
    }
    for (; n + 8 <= n1; n += 8) {
        __m256i s = _mm256_setzero_si256();
        for (int g = 0; g < G; ++g) {
            int32_t a4; std::memcpy(&a4, q + 4 * g, 4);
            const __m128i qa = _mm_cvtsi32_si128(a4);
            const __m256i a16 = _mm256_broadcastq_epi64(_mm_cvtepi8_epi16(qa));   // q0..q3 as int16, repeated
            const __m256i w8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(W.w.data() + ((size_t)g * W.N + n) * 4));
            const __m256i lo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(w8));      // columns n .. n+3
            const __m256i hi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(w8, 1)); // columns n+4 .. n+7
            s = _mm256_add_epi32(s, _mm256_hadd_epi32(_mm256_madd_epi16(lo, a16), _mm256_madd_epi16(hi, a16)));
        }
        s = _mm256_permutevar8x32_epi32(s, _mm256_setr_epi32(0, 1, 4, 5, 2, 3, 6, 7));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc + n), s);
    }
    if (n < n1) dotScalar(q, W, acc, n, n1);
}

// AVX-VNNI: vpdpbusd multiplies unsigned bytes by signed bytes, so the activations
// go in as q + 128 (1 .. 255) and 128·Σw is subtracted at the end — exact in int32.
__attribute__((target("avx2,avxvnni")))
void dotVnni(const int8_t* q, const Packed& W, int32_t* acc, int n0, int n1) {
    const int G = W.Kp / 4;
    int n = n0;
    // 64-column strips, k outermost: eight independent accumulators per k-group
    for (; n + 64 <= n1; n += 64) {
        __m256i s[8];
        for (int j = 0; j < 8; ++j) s[j] = _mm256_setzero_si256();
        for (int g = 0; g < G; ++g) {
            uint32_t a4; std::memcpy(&a4, q + 4 * g, 4);
            const __m256i ua = _mm256_set1_epi32((int)(a4 ^ 0x80808080u));
            const int8_t* wg = W.w.data() + ((size_t)g * W.N + n) * 4;
            for (int j = 0; j < 8; ++j)
                s[j] = _mm256_dpbusd_avx_epi32(s[j], ua, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wg + 32 * j)));
        }
        for (int j = 0; j < 8; ++j) {
            const __m256i cs = _mm256_slli_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(W.colSum.data() + n + 8 * j)), 7);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc + n + 8 * j), _mm256_sub_epi32(s[j], cs));
        }
    }
    for (; n + 16 <= n1; n += 16) {
        __m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256();
        for (int g = 0; g < G; ++g) {
            uint32_t a4; std::memcpy(&a4, q + 4 * g, 4);
            const __m256i ua = _mm256_set1_epi32((int)(a4 ^ 0x80808080u));   // q + 128 per byte
            const int8_t* wg = W.w.data() + ((size_t)g * W.N + n) * 4;
            s0 = _mm256_dpbusd_avx_epi32(s0, ua, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wg)));
            s1 = _mm256_dpbusd_avx_epi32(s1, ua, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wg + 32)));
        }
        const __m256i c0 = _mm256_slli_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(W.colSum.data() + n)), 7);
        const __m256i c1 = _mm256_slli_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(W.colSum.data() + n + 8)), 7);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc + n), _mm256_sub_epi32(s0, c0));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc + n + 8), _mm256_sub_epi32(s1, c1));
    }
    if (n < n1) dotScalar(q, W, acc, n, n1);
}
#endif

#if defined(VGRE_W8A8_NEON)
// NEON: smull to int16, pairwise widening adds to int32 (exact).
void dotNeon(const int8_t* q, const Packed& W, int32_t* acc, int n0, int n1) {
    const int G = W.Kp / 4;
    int n = n0;
    // 64-column strips, k outermost: sixteen independent accumulators per k-group
    for (; n + 64 <= n1; n += 64) {
        int32x4_t s[16];
        for (int j = 0; j < 16; ++j) s[j] = vdupq_n_s32(0);
        for (int g = 0; g < G; ++g) {
            uint32_t a4; std::memcpy(&a4, q + 4 * g, 4);
            const int8x16_t a = vreinterpretq_s8_u32(vdupq_n_u32(a4));
            const int8_t* wg = W.w.data() + ((size_t)g * W.N + n) * 4;
            for (int j = 0; j < 16; ++j) {
                const int8x16_t w = vld1q_s8(wg + 16 * j);
                const int32x4_t lo = vpaddlq_s16(vmull_s8(vget_low_s8(w), vget_low_s8(a)));
                const int32x4_t hi = vpaddlq_s16(vmull_high_s8(w, a));
                s[j] = vaddq_s32(s[j], vpaddq_s32(lo, hi));
            }
        }
        for (int j = 0; j < 16; ++j) vst1q_s32(acc + n + 4 * j, s[j]);
    }
    for (; n + 4 <= n1; n += 4) {
        int32x4_t s = vdupq_n_s32(0);
        for (int g = 0; g < G; ++g) {
            uint32_t a4; std::memcpy(&a4, q + 4 * g, 4);
            const int8x16_t a = vreinterpretq_s8_u32(vdupq_n_u32(a4));
            const int8x16_t w = vld1q_s8(W.w.data() + ((size_t)g * W.N + n) * 4);
            const int32x4_t lo = vpaddlq_s16(vmull_s8(vget_low_s8(w), vget_low_s8(a)));    // c0 k01, c0 k23, c1 k01, c1 k23
            const int32x4_t hi = vpaddlq_s16(vmull_high_s8(w, a));                         // c2 …, c3 …
            s = vaddq_s32(s, vpaddq_s32(lo, hi));
        }
        vst1q_s32(acc + n, s);
    }
    if (n < n1) dotScalar(q, W, acc, n, n1);
}
#  if defined(VGRE_W8A8_NEON_DOT)
__attribute__((target("+dotprod")))
void dotNeonDot(const int8_t* q, const Packed& W, int32_t* acc, int n0, int n1) {
    const int G = W.Kp / 4;
    int n = n0;
    // 64-column strips, k outermost: sixteen independent sdot accumulators per k-group
    for (; n + 64 <= n1; n += 64) {
        int32x4_t s[16];
        for (int j = 0; j < 16; ++j) s[j] = vdupq_n_s32(0);
        for (int g = 0; g < G; ++g) {
            uint32_t a4; std::memcpy(&a4, q + 4 * g, 4);
            const int8x16_t a = vreinterpretq_s8_u32(vdupq_n_u32(a4));
            const int8_t* wg = W.w.data() + ((size_t)g * W.N + n) * 4;
            for (int j = 0; j < 16; ++j) s[j] = vdotq_s32(s[j], vld1q_s8(wg + 16 * j), a);
        }
        for (int j = 0; j < 16; ++j) vst1q_s32(acc + n + 4 * j, s[j]);
    }
    for (; n + 4 <= n1; n += 4) {
        int32x4_t s = vdupq_n_s32(0);
        for (int g = 0; g < G; ++g) {
            uint32_t a4; std::memcpy(&a4, q + 4 * g, 4);
            s = vdotq_s32(s, vld1q_s8(W.w.data() + ((size_t)g * W.N + n) * 4), vreinterpretq_s8_u32(vdupq_n_u32(a4)));
        }
        vst1q_s32(acc + n, s);
    }
    if (n < n1) dotScalar(q, W, acc, n, n1);
}
#  endif
#endif

void dot(Isa isa, const int8_t* q, const Packed& W, int32_t* acc, int n0, int n1) {
    switch (isa) {
#if defined(VGRE_W8A8_X86)
        case Isa::AvxVnni: dotVnni(q, W, acc, n0, n1); return;
        case Isa::Avx2: dotAvx2(q, W, acc, n0, n1); return;
#endif
#if defined(VGRE_W8A8_NEON)
#  if defined(VGRE_W8A8_NEON_DOT)
        case Isa::NeonDot: dotNeonDot(q, W, acc, n0, n1); return;
#  endif
        case Isa::Neon: dotNeon(q, W, acc, n0, n1); return;
#endif
        default: dotScalar(q, W, acc, n0, n1); return;
    }
}

}  // namespace

void pack(const int8_t* W8, const float* scale, int K, int N, Packed& out) {
    out.K = K;
    out.N = N;
    out.Kp = (K + 3) / 4 * 4;
    out.w.assign((size_t)out.Kp * N, 0);
    out.colSum.assign((size_t)N, 0);
    out.scale.assign(scale, scale + N);
    for (int k = 0; k < K; ++k)
        for (int n = 0; n < N; ++n) {
            const int8_t v = W8[(size_t)k * N + n];
            out.w[((size_t)(k / 4) * N + n) * 4 + (k % 4)] = v;
            out.colSum[n] += v;
        }
}

float quantizeRow(const float* x, int K, int8_t* q) {
    float amax = 0.0f;
    for (int k = 0; k < K; ++k) amax = std::max(amax, std::fabs(x[k]));
    const float xs = amax > 0.0f ? amax / 127.0f : 1.0f;
    const float inv = 1.0f / xs;
    for (int k = 0; k < K; ++k) {
        const long v = std::lround(x[k] * inv);
        q[k] = (int8_t)std::max(-127L, std::min(127L, v));
    }
    return xs;
}

double errorBound(const float* x, const Packed& W, int n) {
    float amax = 0.0f;
    for (int k = 0; k < W.K; ++k) amax = std::max(amax, std::fabs(x[k]));
    const double xs = amax > 0.0f ? (double)(amax / 127.0f) : 1.0;
    double sw = 0.0;
    for (int k = 0; k < W.K; ++k) sw += std::abs((int)W.w[((size_t)(k / 4) * W.N + n) * 4 + (k % 4)]);
    return (double)W.scale[n] * (xs / 2.0) * sw;
}

void gemm(const float* X, int P, const Packed& W, float* Y) {
    const int K = W.K, N = W.N, Kp = W.Kp;
    if (P <= 0 || N <= 0) return;
    const Isa isa = activeIsa();
    std::vector<int8_t> q((size_t)P * Kp, 0);
    std::vector<float> xs((size_t)P);
    std::vector<char> finite((size_t)P, 1);
    for (int p = 0; p < P; ++p) {
        const float* x = X + (size_t)p * K;
        for (int k = 0; k < K; ++k) if (!std::isfinite(x[k])) { finite[(size_t)p] = 0; break; }
        if (finite[(size_t)p]) xs[(size_t)p] = quantizeRow(x, K, q.data() + (size_t)p * Kp);
    }
    std::vector<int32_t> acc((size_t)P * N);
    auto rows = [&](int n0, int n1) {
        for (int p = 0; p < P; ++p) {
            float* y = Y + (size_t)p * N;
            if (!finite[(size_t)p]) {   // fp32 activations: NaN / inf propagate
                const float* x = X + (size_t)p * K;
                for (int n = n0; n < n1; ++n) {
                    float s = 0.0f;
                    for (int k = 0; k < K; ++k) s += x[k] * (float)W.w[((size_t)(k / 4) * N + n) * 4 + (k % 4)];
                    y[n] = s * W.scale[n];
                }
                continue;
            }
            int32_t* a = acc.data() + (size_t)p * N;
            dot(isa, q.data() + (size_t)p * Kp, W, a, n0, n1);
            const float s = xs[(size_t)p];
            for (int n = n0; n < n1; ++n) y[n] = ((float)a[n] * s) * W.scale[n];
        }
    };
    constexpr int kChunk = 64;
    const int chunks = (N + kChunk - 1) / kChunk;
    auto& pool = vgre::xla::ThreadPool::global();
    if (chunks > 1 && (int64_t)P * N * Kp >= (1 << 16) && pool.concurrency() > 1)
        pool.parallelFor(chunks, 1, [&](int64_t c) { rows((int)c * kChunk, std::min(N, (int)c * kChunk + kChunk)); });
    else
        rows(0, N);
}

const char* isa() {
    switch (activeIsa()) {
        case Isa::AvxVnni: return "avxvnni";
        case Isa::Avx2: return "avx2";
        case Isa::NeonDot: return "neon-dot";
        case Isa::Neon: return "neon";
        default: return "scalar";
    }
}

void forceIsa(const char* name) {
    if (!name) { g_forced.store(-1); return; }
    const Isa detected = detectIsa();
    Isa want = Isa::Scalar;
    if (!std::strcmp(name, "avxvnni")) want = Isa::AvxVnni;
    else if (!std::strcmp(name, "avx2")) want = Isa::Avx2;
    else if (!std::strcmp(name, "neon")) want = Isa::Neon;
    else if (!std::strcmp(name, "neon-dot")) want = Isa::NeonDot;
    // only a kernel this CPU runs: AVX2 under AVX-VNNI, plain NEON under NEON-dot
    const bool ok = want == Isa::Scalar || want == detected ||
                    (want == Isa::Avx2 && detected == Isa::AvxVnni) || (want == Isa::Neon && detected == Isa::NeonDot);
    if (ok) g_forced.store((int)want);
}

}  // namespace w8a8
}  // namespace xla
}  // namespace vgre
