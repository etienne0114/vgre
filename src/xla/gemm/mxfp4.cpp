// In-tree MXFP4 (OCP Microscaling FP4) codec + matmul — see vgre/xla/mxfp4.h.

#include "vgre/xla/mxfp4.h"
#include "vgre/xla/thread_pool.h"
#include "vgre/common/cpu_features.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

#if (defined(__x86_64__) || defined(_M_X64)) && (!defined(_MSC_VER) || defined(__AVX2__))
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

namespace {
void gemmColumns(int64_t M, int64_t N, int64_t K, const float* A, const uint8_t* codes,
                 const uint8_t* scales, float* C, int64_t colBegin, int64_t colEnd);

struct PairLut {
    alignas(8) float v[256][2];
    PairLut() { for (int b = 0; b < 256; ++b) { v[b][0] = decode((uint8_t)(b & 0xF)); v[b][1] = decode((uint8_t)(b >> 4)); } }
};
const PairLut& pairLut() { static const PairLut l; return l; }

constexpr int64_t kStrip = 64;

#if defined(VGRE_MXFP4_NEON)
// NEON decode strips: the same structure as the AVX2 kernel below, 4 columns per
// vector (16 accumulators per 64-column strip); products come from a per-k table.
void gemvStripsNeon(int64_t N, int64_t K, const float* x, const uint8_t* codes,
                    const uint8_t* scales, float* C, int64_t c0, int64_t c1) {
    const int64_t nblk = (K + kBlock - 1) / kBlock;
    const uint32x4_t sub0 = vdupq_n_u32(0x00200000u);
    float32x4_t dec[4];   // decode(c) for c = 0..15
    for (int q = 0; q < 4; ++q) {
        float d4[4];
        for (int i = 0; i < 4; ++i) d4[i] = decode((uint8_t)(4 * q + i));
        dec[q] = vld1q_f32(d4);
    }
    uint8x16_t planeIdx[4];   // plane r gathers byte r of products 0..15
    for (int r = 0; r < 4; ++r) {
        uint8_t ix[16];
        for (int c = 0; c < 16; ++c) ix[c] = (uint8_t)(4 * c + r);
        planeIdx[r] = vld1q_u8(ix);
    }
    for (int64_t s0 = c0; s0 < c1; s0 += kStrip) {
        float out[kStrip] = {};
        for (int64_t b = 0; b < nblk; ++b) {
            const int64_t k0 = b * kBlock, k1 = std::min(k0 + kBlock, K);
            float32x4_t acc[16];
            for (int j = 0; j < 16; ++j) acc[j] = vdupq_n_f32(0.0f);
            for (int64_t k = k0; k < k1; ++k) {
                // The 16 products x·decode(c), as four byte planes (plane r: byte r of
                // each product): a column's product is then four tbl lookups by its
                // code and two zips — the same x·w multiply as before, so the sums
                // are bit-identical.
                const float32x4_t xv = vdupq_n_f32(x[k]);
                uint8x16x4_t prod;
                for (int q = 0; q < 4; ++q) prod.val[q] = vreinterpretq_u8_f32(vmulq_f32(xv, dec[q]));
                uint8x16_t plane[4];
                for (int r = 0; r < 4; ++r) plane[r] = vqtbl4q_u8(prod, planeIdx[r]);
                const uint8_t* p = codes + ((k * N + s0) >> 1);
                for (int g = 0; g < 4; ++g) {   // 16 columns from 8 code bytes
                    const uint8x8_t cb = vld1_u8(p + 8 * g);
                    const uint8x8x2_t z = vzip_u8(vand_u8(cb, vdup_n_u8(0x0F)), vshr_n_u8(cb, 4));   // low nibble first
                    const uint8x16_t nib = vcombine_u8(z.val[0], z.val[1]);
                    const uint8x16x2_t z01 = vzipq_u8(vqtbl1q_u8(plane[0], nib), vqtbl1q_u8(plane[1], nib));
                    const uint8x16x2_t z23 = vzipq_u8(vqtbl1q_u8(plane[2], nib), vqtbl1q_u8(plane[3], nib));
                    const uint16x8x2_t lo = vzipq_u16(vreinterpretq_u16_u8(z01.val[0]), vreinterpretq_u16_u8(z23.val[0]));
                    const uint16x8x2_t hi = vzipq_u16(vreinterpretq_u16_u8(z01.val[1]), vreinterpretq_u16_u8(z23.val[1]));
                    acc[4 * g + 0] = vaddq_f32(acc[4 * g + 0], vreinterpretq_f32_u16(lo.val[0]));
                    acc[4 * g + 1] = vaddq_f32(acc[4 * g + 1], vreinterpretq_f32_u16(lo.val[1]));
                    acc[4 * g + 2] = vaddq_f32(acc[4 * g + 2], vreinterpretq_f32_u16(hi.val[0]));
                    acc[4 * g + 3] = vaddq_f32(acc[4 * g + 3], vreinterpretq_f32_u16(hi.val[1]));
                }
            }
            const uint8_t* sb = scales + b * N + s0;
            for (int j = 0; j < 16; ++j) {
                const uint8_t* e8 = sb + 4 * j;
                const uint32_t ev[4] = {e8[0], e8[1], e8[2], e8[3]};
                const uint32x4_t e = vld1q_u32(ev);
                const uint32x4_t bits = vbslq_u32(vceqq_u32(e, vdupq_n_u32(0)), sub0, vshlq_n_u32(e, 23));
                float* o = out + 4 * j;
                vst1q_f32(o, vaddq_f32(vld1q_f32(o), vmulq_f32(acc[j], vreinterpretq_f32_u32(bits))));
            }
        }
        std::memcpy(C + s0, out, sizeof out);
    }
}
#endif

#if defined(VGRE_MXFP4_AVX2)
// Decode GEMV (M = 1, N even): a 64-column strip keeps its 32-row block sums in
// eight registers; each code byte becomes two values through the pair table, and
// each block's E8M0 scales are rebuilt as exponent bits (exactly ldexp(1, e-127),
// including the e = 0 subnormal). Per column the operations are those of the
// generic path — block sum += x·w (multiply, then add), out += sum·scale — so the
// result is bit-identical to it (a NaN result may carry the other sign: inf·0 and
// inf − inf give the CPU's default NaN, reached through different operations).
#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2")))
#endif
void gemvStripsAvx2(int64_t N, int64_t K, const float* x, const uint8_t* codes,
                    const uint8_t* scales, float* C, int64_t c0, int64_t c1) {
    const PairLut& L = pairLut();
    const int64_t nblk = (K + kBlock - 1) / kBlock;
    const __m256i sub0 = _mm256_set1_epi32(0x00200000);   // 2^-127 (the e = 0 scale)
    for (int64_t s0 = c0; s0 < c1; s0 += kStrip) {
        alignas(32) float out[kStrip] = {};
        for (int64_t b = 0; b < nblk; ++b) {
            const int64_t k0 = b * kBlock, k1 = std::min(k0 + kBlock, K);
            __m256 acc[8];
            for (int j = 0; j < 8; ++j) acc[j] = _mm256_setzero_ps();
            for (int64_t k = k0; k < k1; ++k) {
                const __m256 xv = _mm256_set1_ps(x[k]);
                const uint8_t* p = codes + ((k * N + s0) >> 1);   // N, s0 even → byte-aligned
                for (int j = 0; j < 8; ++j) {
                    const uint8_t* q = p + 4 * j;
                    const __m128 lo = _mm_castpd_ps(_mm_loadh_pd(_mm_load_sd((const double*)L.v[q[0]]), (const double*)L.v[q[1]]));
                    const __m128 hi = _mm_castpd_ps(_mm_loadh_pd(_mm_load_sd((const double*)L.v[q[2]]), (const double*)L.v[q[3]]));
                    const __m256 w = _mm256_insertf128_ps(_mm256_castps128_ps256(lo), hi, 1);
                    acc[j] = _mm256_add_ps(acc[j], _mm256_mul_ps(xv, w));
                }
            }
            const uint8_t* sb = scales + b * N + s0;
            for (int j = 0; j < 8; ++j) {
                const __m256i e = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(sb + 8 * j)));
                __m256i bits = _mm256_slli_epi32(e, 23);
                bits = _mm256_blendv_epi8(bits, sub0, _mm256_cmpeq_epi32(e, _mm256_setzero_si256()));
                const __m256 sc = _mm256_castsi256_ps(bits);
                float* o = out + 8 * j;
                _mm256_store_ps(o, _mm256_add_ps(_mm256_load_ps(o), _mm256_mul_ps(acc[j], sc)));
            }
        }
        std::memcpy(C + s0, out, sizeof out);
    }
}
#endif
}  // namespace

void gemm(int64_t M, int64_t N, int64_t K,
          const float* A, const uint8_t* codes, const uint8_t* scales, float* C) {
    if (M <= 0 || N <= 0 || K <= 0) return;
#if defined(VGRE_MXFP4_AVX2) || defined(VGRE_MXFP4_NEON)
#if defined(VGRE_MXFP4_AVX2)
    const bool simd = vgre::cpu::supports("avx2");
#else
    const bool simd = true;   // NEON is mandatory on AArch64
#endif
    if (M == 1 && (N % 2) == 0 && N >= kStrip && simd) {
        const int64_t full = N / kStrip * kStrip;
        ThreadPool& pool = ThreadPool::global();
        // one strip per task: the threads differ in speed (performance and efficiency cores)
        const int64_t per = kStrip, tasks = (full + per - 1) / per;
        auto strip = [&](int64_t t) {
#if defined(VGRE_MXFP4_AVX2)
            gemvStripsAvx2(N, K, A, codes, scales, C, t * per, std::min(full, t * per + per));
#else
            gemvStripsNeon(N, K, A, codes, scales, C, t * per, std::min(full, t * per + per));
#endif
        };
        if (tasks > 1 && pool.concurrency() > 1) pool.parallelFor(tasks, 1, strip);
        else for (int64_t t = 0; t < tasks; ++t) strip(t);
        if (full == N) return;
        // The remaining (< 64) columns go through the generic path below on a
        // column-offset view: same per-column operations, so still bit-identical.
        gemmColumns(1, N, K, A, codes, scales, C, full, N);
        return;
    }
#endif
    gemmColumns(M, N, K, A, codes, scales, C, 0, N);
}

namespace {
// Generic path for output columns [colBegin, colEnd).
void gemmColumns(int64_t M, int64_t N, int64_t K, const float* A, const uint8_t* codes,
                 const uint8_t* scales, float* C, int64_t colBegin, int64_t colEnd) {
    // Weight rows are streamed once, in memory order: codes for (k, n..n+w) are
    // contiguous nibbles, so each task owns a column chunk and walks k. Within a
    // 32-row MX block the unscaled E2M1 values are accumulated per row of A
    // (an axpy the compiler vectorizes), then the block's shared scale is applied
    // once per column — dequant-in-GEMM, the weights never expand to fp32 rows.
    // A 256-entry table decodes one code byte (two elements) at a time.
    const PairLut& lut = pairLut();
    const int64_t nblk = (K + kBlock - 1) / kBlock;
    constexpr int64_t kChunk = 256;                       // columns per task (even)
    const int64_t span = colEnd - colBegin;
    const int64_t nChunks = (span + kChunk - 1) / kChunk;
    auto body = [&](int64_t ci) {
        const int64_t c0 = colBegin + ci * kChunk;
        const int64_t w = std::min<int64_t>(kChunk, colEnd - c0);
        std::vector<float> wrow((size_t)w), blockAcc((size_t)(M * w)), out((size_t)(M * w), 0.0f);
        for (int64_t b = 0; b < nblk; ++b) {
            const int64_t k0 = b * kBlock, k1 = std::min(k0 + kBlock, K);
            std::fill(blockAcc.begin(), blockAcc.end(), 0.0f);
            for (int64_t k = k0; k < k1; ++k) {
                const int64_t e0 = k * N + c0;           // first element index of this row slice
                int64_t c = 0;
                if (e0 & 1) { wrow[0] = decode(get_code(codes, e0)); c = 1; }   // odd start: high nibble
                for (; c + 1 < w; c += 2) {
                    const float* pair = lut.v[codes[(e0 + c) >> 1]];
                    wrow[(size_t)c] = pair[0];
                    wrow[(size_t)c + 1] = pair[1];
                }
                if (c < w) wrow[(size_t)c] = decode(get_code(codes, e0 + c));
                for (int64_t m = 0; m < M; ++m) {
                    const float xmk = A[m * K + k];
                    float* acc = blockAcc.data() + m * w;
                    for (int64_t j = 0; j < w; ++j) acc[j] += xmk * wrow[(size_t)j];
                }
            }
            const uint8_t* sb = scales + b * N + c0;
            for (int64_t m = 0; m < M; ++m) {
                const float* acc = blockAcc.data() + m * w;
                float* o = out.data() + m * w;
                for (int64_t j = 0; j < w; ++j) o[j] += acc[j] * scale_from_byte(sb[j]);
            }
        }
        for (int64_t m = 0; m < M; ++m)
            std::memcpy(C + m * N + c0, out.data() + m * w, sizeof(float) * (size_t)w);
    };
    ThreadPool& pool = ThreadPool::global();
    if (nChunks > 1 && pool.concurrency() > 1) pool.parallelFor(nChunks, 1, body);
    else for (int64_t ci = 0; ci < nChunks; ++ci) body(ci);
}
}  // namespace

}  // namespace mxfp4
}  // namespace xla
}  // namespace vgre
