// In-tree MXFP4 (OCP Microscaling FP4) codec + matmul — see vgre/xla/mxfp4.h.

#include "vgre/xla/mxfp4.h"
#include "vgre/common/cpu_features.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__)) && \
    (!defined(_MSC_VER) || defined(__AVX2__))   // clang-cl needs /arch:AVX2 to declare __m256
#  include <immintrin.h>
#  define VGRE_MXFP4_AVX2 1
#endif
#if defined(__aarch64__) || defined(_M_ARM64)
#  include <arm_neon.h>
#  define VGRE_MXFP4_NEON 1
#endif

namespace vgre {
namespace xla {
namespace mxfp4 {

namespace {

// E2M1 magnitudes indexed by the 3-bit code (exp:mant). Bit 3 of a full code is
// the sign. {0, .5, 1, 1.5, 2, 3, 4, 6}.
constexpr float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};

inline float decode(uint8_t code) {
    const float m = kMag[code & 0x7];
    return (code & 0x8) ? -m : m;
}

// Round a magnitude to the nearest E2M1 code (0..7).
inline uint8_t encode_mag(float a) {
    uint8_t best = 0;
    float bestErr = std::fabs(a - kMag[0]);
    for (uint8_t i = 1; i < 8; ++i) {
        const float e = std::fabs(a - kMag[i]);
        if (e < bestErr) { bestErr = e; best = i; }
    }
    return best;
}

inline uint8_t encode(float v) {
    const uint8_t sign = (v < 0.0f) ? 0x8 : 0x0;
    return sign | encode_mag(std::fabs(v));
}

// Shared block scale as an E8M0 exponent byte: 2^(floor(log2(amax))−2), so the
// block max normalizes into the E2M1 range. Returns 0 for an all-zero block.
inline uint8_t block_scale_byte(float amax) {
    if (amax <= 0.0f) return 0;
    int p = (int)std::floor(std::log2(amax)) - 2;
    int biased = p + 127;
    if (biased < 0) biased = 0;
    if (biased > 255) biased = 255;
    return (uint8_t)biased;
}

inline float scale_from_byte(uint8_t b) { return std::ldexp(1.0f, (int)b - 127); }

inline void put_code(uint8_t* codes, int64_t idx, uint8_t code) {
    uint8_t& byte = codes[idx >> 1];
    if (idx & 1) byte = (uint8_t)((byte & 0x0F) | (code << 4));
    else         byte = (uint8_t)((byte & 0xF0) | (code & 0x0F));
}

inline uint8_t get_code(const uint8_t* codes, int64_t idx) {
    const uint8_t byte = codes[idx >> 1];
    return (idx & 1) ? (uint8_t)(byte >> 4) : (uint8_t)(byte & 0x0F);
}

// Dot product of `len` (≤ 32) contiguous fp32 pairs — the GEMM inner kernel over
// one decoded MXFP4 block. A strict left-to-right float sum cannot be
// auto-vectorized (that would reassociate it), so the SIMD paths below are
// explicit: AVX2+FMA chosen at run time on x86-64, NEON on AArch64, and this
// scalar loop everywhere else.
inline float block_dot_scalar(const float* a, const float* w, int len) {
    float r = 0.0f;
    for (int j = 0; j < len; ++j) r += a[j] * w[j];
    return r;
}

#if defined(VGRE_MXFP4_AVX2)
__attribute__((target("avx2,fma")))
float block_dot_avx2(const float* a, const float* w, int len) {
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    int j = 0;
    for (; j + 16 <= len; j += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + j), _mm256_loadu_ps(w + j), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + j + 8), _mm256_loadu_ps(w + j + 8), acc1);
    }
    for (; j + 8 <= len; j += 8)
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + j), _mm256_loadu_ps(w + j), acc0);
    const __m256 acc = _mm256_add_ps(acc0, acc1);
    const __m128 lo = _mm256_castps256_ps128(acc), hi = _mm256_extractf128_ps(acc, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    float r = _mm_cvtss_f32(s);
    for (; j < len; ++j) r += a[j] * w[j];
    return r;
}
#endif

#if defined(VGRE_MXFP4_NEON)
inline float block_dot_neon(const float* a, const float* w, int len) {
    float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
    int j = 0;
    for (; j + 8 <= len; j += 8) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + j), vld1q_f32(w + j));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + j + 4), vld1q_f32(w + j + 4));
    }
    float r = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; j < len; ++j) r += a[j] * w[j];
    return r;
}
#endif

using DotFn = float (*)(const float*, const float*, int);
DotFn selectDot() {
#if defined(VGRE_MXFP4_NEON)
    return block_dot_neon;
#elif defined(VGRE_MXFP4_AVX2)
    if (vgre::cpu::supports("avx2") && vgre::cpu::supports("fma")) return block_dot_avx2;
    return block_dot_scalar;
#else
    return block_dot_scalar;
#endif
}
const DotFn block_dot = selectDot();

}  // namespace

void quantize(int64_t K, int64_t N, const float* W,
              uint8_t* codes, uint8_t* scales) {
    std::memset(codes, 0, (size_t)num_code_bytes(K, N));
    const int64_t nblk = (K + kBlock - 1) / kBlock;
    for (int64_t n = 0; n < N; ++n) {
        for (int64_t b = 0; b < nblk; ++b) {
            const int64_t k0 = b * kBlock, k1 = std::min(k0 + kBlock, K);
            float amax = 0.0f;
            for (int64_t k = k0; k < k1; ++k) amax = std::max(amax, std::fabs(W[k * N + n]));
            const uint8_t sb = block_scale_byte(amax);
            scales[b * N + n] = sb;
            const float inv = (amax > 0.0f) ? 1.0f / scale_from_byte(sb) : 0.0f;
            for (int64_t k = k0; k < k1; ++k)
                put_code(codes, k * N + n, encode(W[k * N + n] * inv));
        }
    }
}

void dequantize(int64_t K, int64_t N, const uint8_t* codes, const uint8_t* scales,
                float* W) {
    for (int64_t k = 0; k < K; ++k) {
        const int64_t b = k / kBlock;
        for (int64_t n = 0; n < N; ++n) {
            const float s = scale_from_byte(scales[b * N + n]);
            W[k * N + n] = decode(get_code(codes, k * N + n)) * s;
        }
    }
}

void gemm(int64_t M, int64_t N, int64_t K,
          const float* A, const uint8_t* codes, const uint8_t* scales, float* C) {
    const int64_t nblk = (K + kBlock - 1) / kBlock;
    // Column-major over the weight: decode each 32-element block ONCE (into a
    // stack buffer) and reuse it across all M rows of A — M× fewer nibble
    // decodes than a per-(m,n) loop — then take a contiguous, vectorizable fp32
    // dot per row. The shared block scale still factors out (dequant-in-GEMM:
    // the E2M1 codes stay 4-bit until multiplied by the activation). `col` is a
    // contiguous per-column accumulator so the strided C write happens once.
    std::vector<float> col((size_t)M, 0.0f);
    for (int64_t n = 0; n < N; ++n) {
        std::fill(col.begin(), col.end(), 0.0f);
        for (int64_t b = 0; b < nblk; ++b) {
            const int64_t k0 = b * kBlock, k1 = std::min(k0 + kBlock, K);
            const int len = (int)(k1 - k0);
            const float s = scale_from_byte(scales[b * N + n]);
            float wdec[kBlock];
            for (int j = 0; j < len; ++j)
                wdec[j] = decode(get_code(codes, (k0 + j) * N + n));   // unscaled E2M1
            for (int64_t m = 0; m < M; ++m)
                col[(size_t)m] += block_dot(A + m * K + k0, wdec, len) * s;
        }
        for (int64_t m = 0; m < M; ++m) C[m * N + n] = col[(size_t)m];
    }
}

}  // namespace mxfp4
}  // namespace xla
}  // namespace vgre
