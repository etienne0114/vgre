// Dequant-inside-the-GEMM — see include/vgre/xla/quant_gemm.h.

#include "vgre/xla/quant_gemm.h"

#include <algorithm>
#include <cstring>
#include <functional>
#include <vector>

#include "vgre/common/cpu_features.h"
#include "vgre/xla/quant.h"
#include "vgre/xla/thread_pool.h"

#if (defined(__x86_64__) || defined(_M_X64) || defined(__i386__)) && \
    (defined(__GNUC__) || defined(__clang__))
#  include <immintrin.h>
#  define VGRE_QUANT_GEMM_X86_AVX2 1
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
#  include <arm_neon.h>
#  define VGRE_QUANT_GEMM_NEON 1
#endif

namespace vgre {
namespace xla {

namespace {

#if defined(VGRE_QUANT_GEMM_X86_AVX2)
__attribute__((target("avx2")))
void dequantQ4GroupAvx2(__m128i nibbles, float* out, float d, float m,
                        bool affine) {
    const __m256 scale = _mm256_set1_ps(d);
    const __m256 offset = _mm256_set1_ps(m);
    for (int half = 0; half < 2; ++half) {
        const __m128i bytes = half == 0 ? nibbles : _mm_srli_si128(nibbles, 8);
        __m256i values = _mm256_cvtepu8_epi32(bytes);
        if (!affine) values = _mm256_sub_epi32(values, _mm256_set1_epi32(8));
        __m256 decoded = _mm256_mul_ps(_mm256_cvtepi32_ps(values), scale);
        if (affine) decoded = _mm256_add_ps(decoded, offset);
        _mm256_storeu_ps(out + half * 8, decoded);
    }
}

__attribute__((target("avx2")))
void dequantQ4_0_1Avx2(const uint8_t* blocks, int64_t count,
                       int ggmlType, float* out) {
    const int blockBytes = ggmlType == 2 ? 18 : 20;
    const bool affine = ggmlType == 3;
    for (int64_t base = 0; base < count; base += kQK) {
        const uint8_t* block = blocks + (base / kQK) * blockBytes;
        uint16_t scaleBits;
        uint16_t minBits = 0;
        std::memcpy(&scaleBits, block, sizeof(scaleBits));
        const uint8_t* qs;
        if (affine) {
            std::memcpy(&minBits, block + 2, sizeof(minBits));
            qs = block + 4;
        } else {
            qs = block + 2;
        }
        const float d = f16_to_f32(scaleBits);
        const float m = affine ? f16_to_f32(minBits) : 0.0f;
        const __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs));
        const __m128i mask = _mm_set1_epi8(0x0f);
        const __m128i low = _mm_and_si128(packed, mask);
        const __m128i high = _mm_and_si128(_mm_srli_epi16(packed, 4), mask);
        dequantQ4GroupAvx2(low, out + base, d, m, affine);
        dequantQ4GroupAvx2(high, out + base + kQK / 2, d, m, affine);
    }
}

__attribute__((target("avx2")))
void dequantQ5GroupAvx2(__m128i nibbles, uint32_t highBits, int bitBase,
                        float d, float* out) {
    const __m256i shifts = _mm256_setr_epi32(
        bitBase, bitBase + 1, bitBase + 2, bitBase + 3,
        bitBase + 4, bitBase + 5, bitBase + 6, bitBase + 7);
    const __m256i plane = _mm256_and_si256(
        _mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(highBits)), shifts),
        _mm256_set1_epi32(1));
    const __m256i codes = _mm256_add_epi32(
        _mm256_cvtepu8_epi32(nibbles), _mm256_slli_epi32(plane, 4));
    const __m256i signedCodes = _mm256_sub_epi32(codes, _mm256_set1_epi32(16));
    const __m256 decoded = _mm256_mul_ps(
        _mm256_cvtepi32_ps(signedCodes), _mm256_set1_ps(d));
    _mm256_storeu_ps(out, decoded);
}

__attribute__((target("avx2")))
void dequantQ5_0Avx2(const uint8_t* blocks, int64_t count, float* out) {
    for (int64_t base = 0; base < count; base += kQK) {
        const uint8_t* block = blocks + (base / kQK) * 22;
        uint16_t scaleBits;
        uint32_t highBits;
        std::memcpy(&scaleBits, block, sizeof(scaleBits));
        std::memcpy(&highBits, block + 2, sizeof(highBits));
        const float d = f16_to_f32(scaleBits);
        const __m128i packed = _mm_loadu_si128(
            reinterpret_cast<const __m128i*>(block + 6));
        const __m128i mask = _mm_set1_epi8(0x0f);
        const __m128i low = _mm_and_si128(packed, mask);
        const __m128i high = _mm_and_si128(_mm_srli_epi16(packed, 4), mask);
        dequantQ5GroupAvx2(low, highBits, 0, d, out + base);
        dequantQ5GroupAvx2(_mm_srli_si128(low, 8), highBits, 8, d, out + base + 8);
        dequantQ5GroupAvx2(high, highBits, 16, d, out + base + 16);
        dequantQ5GroupAvx2(_mm_srli_si128(high, 8), highBits, 24, d, out + base + 24);
    }
}

__attribute__((target("avx2")))
void dequantQ4KSubblockAvx2(const uint8_t* qs, float* out,
                            float scale, float min, bool highNibble) {
    const __m128i nibbleMask = _mm_set1_epi8(0x0f);
    for (int half = 0; half < 2; ++half) {
        const __m128i packed = _mm_loadu_si128(
            reinterpret_cast<const __m128i*>(qs + half * 16));
        const __m128i low = _mm_and_si128(packed, nibbleMask);
        const __m128i high = _mm_and_si128(
            _mm_srli_epi16(packed, 4), nibbleMask);
        dequantQ4GroupAvx2(highNibble ? high : low, out + half * 16,
                           scale, -min, true);
    }
}

__attribute__((target("avx2")))
void dequantQ4KAvx2(const uint8_t* blocks, int64_t count, float* out) {
    for (int64_t base = 0; base < count; base += kQK_K) {
        const uint8_t* block = blocks + (base / kQK_K) * 144;
        uint16_t scaleBits, minBits;
        std::memcpy(&scaleBits, block, sizeof(scaleBits));
        std::memcpy(&minBits, block + 2, sizeof(minBits));
        const float d = f16_to_f32(scaleBits);
        const float dmin = f16_to_f32(minBits);
        const uint8_t* scales = block + 4;
        const uint8_t* qs = block + 16;
        int is = 0;
        for (int j = 0; j < kQK_K; j += 64) {
            uint8_t scale0, min0, scale1, min1;
            k4_scale_min(is, scales, scale0, min0);
            k4_scale_min(is + 1, scales, scale1, min1);
            dequantQ4KSubblockAvx2(qs, out + base + j,
                                   d * scale0, dmin * min0, false);
            dequantQ4KSubblockAvx2(qs, out + base + j + 32,
                                   d * scale1, dmin * min1, true);
            qs += 32;
            is += 2;
        }
    }
}

__attribute__((target("avx2")))
void dequantQ6GroupAvx2(__m128i ql, __m128i qh, int planeShift,
                        bool highNibble, float scale, float* out) {
    const __m128i shift = _mm_cvtsi32_si128(planeShift);
    const __m128i planeMask = _mm_set1_epi8(0x03);
    const __m128i nibbleMask = _mm_set1_epi8(0x0f);
    const __m128i planes = _mm_and_si128(_mm_srl_epi16(qh, shift), planeMask);
    const __m128i nibbles = highNibble
        ? _mm_and_si128(_mm_srl_epi16(ql, _mm_cvtsi32_si128(4)), nibbleMask)
        : _mm_and_si128(ql, nibbleMask);
    const __m128i codes = _mm_add_epi8(nibbles, _mm_slli_epi16(planes, 4));
    const __m256 scaleVector = _mm256_set1_ps(scale);
    for (int half = 0; half < 2; ++half) {
        const __m128i bytes = half == 0 ? codes : _mm_srli_si128(codes, 8);
        const __m256i signedCodes = _mm256_sub_epi32(
            _mm256_cvtepu8_epi32(bytes), _mm256_set1_epi32(32));
        const __m256 decoded = _mm256_mul_ps(
            _mm256_cvtepi32_ps(signedCodes), scaleVector);
        _mm256_storeu_ps(out + half * 8, decoded);
    }
}

__attribute__((target("avx2")))
void dequantQ6KAvx2(const uint8_t* blocks, int64_t count, float* out) {
    for (int64_t base = 0; base < count; base += kQK_K) {
        const uint8_t* block = blocks + (base / kQK_K) * 210;
        const uint8_t* ql = block;
        const uint8_t* qh = block + 128;
        const int8_t* scales = reinterpret_cast<const int8_t*>(block + 192);
        uint16_t scaleBits;
        std::memcpy(&scaleBits, block + 208, sizeof(scaleBits));
        const float d = f16_to_f32(scaleBits);
        for (int chunk = 0; chunk < 2; ++chunk) {
            for (int lane = 0; lane < 32; lane += 16) {
                const __m128i high = _mm_loadu_si128(
                    reinterpret_cast<const __m128i*>(qh + lane));
                const __m128i lowQ = _mm_loadu_si128(
                    reinterpret_cast<const __m128i*>(ql + lane));
                const __m128i highQ = _mm_loadu_si128(
                    reinterpret_cast<const __m128i*>(ql + 32 + lane));
                const int scaleIndex = lane / 16;
                float* y = out + base + chunk * 128 + lane;
                dequantQ6GroupAvx2(lowQ, high, 0, false,
                                   d * static_cast<float>(scales[scaleIndex]), y);
                dequantQ6GroupAvx2(highQ, high, 2, false,
                                   d * static_cast<float>(scales[scaleIndex + 2]), y + 32);
                dequantQ6GroupAvx2(lowQ, high, 4, true,
                                   d * static_cast<float>(scales[scaleIndex + 4]), y + 64);
                dequantQ6GroupAvx2(highQ, high, 6, true,
                                   d * static_cast<float>(scales[scaleIndex + 6]), y + 96);
            }
            ql += 64;
            qh += 32;
            scales += 8;
        }
    }
}

__attribute__((target("avx2")))
void dequantQ8_0Avx2(const uint8_t* blocks, int64_t count, float* out) {
    for (int64_t base = 0; base < count; base += kQK) {
        const uint8_t* block = blocks + (base / kQK) * 34;
        uint16_t scaleBits;
        std::memcpy(&scaleBits, block, sizeof(scaleBits));
        const __m256 scale = _mm256_set1_ps(f16_to_f32(scaleBits));
        const int8_t* q = reinterpret_cast<const int8_t*>(block + 2);
        for (int i = 0; i < kQK; i += 8) {
            const __m128i packed = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(q + i));
            const __m256i q32 = _mm256_cvtepi8_epi32(packed);
            const __m256 qf = _mm256_cvtepi32_ps(q32);
            _mm256_storeu_ps(out + base + i, _mm256_mul_ps(qf, scale));
        }
    }
}

bool avx2Available() {
    static const bool available = vgre::cpu::supports("avx2");
    return available;
}
#endif

#if defined(VGRE_QUANT_GEMM_NEON)
void dequantQ4GroupNeon(uint8x8_t nibbles, float* out, float d, float m,
                        bool affine) {
    int16x8_t values = vreinterpretq_s16_u16(vmovl_u8(nibbles));
    if (!affine) values = vsubq_s16(values, vdupq_n_s16(8));
    const float32x4_t scale = vdupq_n_f32(d);
    const float32x4_t offset = vdupq_n_f32(m);
    const float32x4_t low = vmulq_f32(
        vcvtq_f32_s32(vmovl_s16(vget_low_s16(values))), scale);
    const float32x4_t high = vmulq_f32(
        vcvtq_f32_s32(vmovl_s16(vget_high_s16(values))), scale);
    vst1q_f32(out, affine ? vaddq_f32(low, offset) : low);
    vst1q_f32(out + 4, affine ? vaddq_f32(high, offset) : high);
}

void dequantQ4_0_1Neon(const uint8_t* blocks, int64_t count,
                       int ggmlType, float* out) {
    const int blockBytes = ggmlType == 2 ? 18 : 20;
    const bool affine = ggmlType == 3;
    for (int64_t base = 0; base < count; base += kQK) {
        const uint8_t* block = blocks + (base / kQK) * blockBytes;
        uint16_t scaleBits;
        uint16_t minBits = 0;
        std::memcpy(&scaleBits, block, sizeof(scaleBits));
        const uint8_t* qs;
        if (affine) {
            std::memcpy(&minBits, block + 2, sizeof(minBits));
            qs = block + 4;
        } else {
            qs = block + 2;
        }
        const float d = f16_to_f32(scaleBits);
        const float m = affine ? f16_to_f32(minBits) : 0.0f;
        const uint8x16_t packed = vld1q_u8(qs);
        const uint8x16_t mask = vdupq_n_u8(0x0f);
        const uint8x16_t low = vandq_u8(packed, mask);
        const uint8x16_t high = vandq_u8(vshrq_n_u8(packed, 4), mask);
        dequantQ4GroupNeon(vget_low_u8(low), out + base, d, m, affine);
        dequantQ4GroupNeon(vget_high_u8(low), out + base + 8, d, m, affine);
        dequantQ4GroupNeon(vget_low_u8(high), out + base + 16, d, m, affine);
        dequantQ4GroupNeon(vget_high_u8(high), out + base + 24, d, m, affine);
    }
}

void dequantQ5GroupNeon(uint8x8_t nibbles, uint32_t highBits, int bitBase,
                        float d, float* out) {
    const int32x4_t shifts0 = {-(bitBase + 0), -(bitBase + 1),
                               -(bitBase + 2), -(bitBase + 3)};
    const int32x4_t shifts1 = {-(bitBase + 4), -(bitBase + 5),
                               -(bitBase + 6), -(bitBase + 7)};
    const uint32x4_t bits0 = vandq_u32(
        vshlq_u32(vdupq_n_u32(highBits), shifts0), vdupq_n_u32(1));
    const uint32x4_t bits1 = vandq_u32(
        vshlq_u32(vdupq_n_u32(highBits), shifts1), vdupq_n_u32(1));
    const uint16x8_t code16 = vmovl_u8(nibbles);
    const uint32x4_t lowCodes = vaddq_u32(
        vmovl_u16(vget_low_u16(code16)), vshlq_n_u32(bits0, 4));
    const uint32x4_t highCodes = vaddq_u32(
        vmovl_u16(vget_high_u16(code16)), vshlq_n_u32(bits1, 4));
    const int32x4_t lowSigned = vsubq_s32(vreinterpretq_s32_u32(lowCodes),
                                         vdupq_n_s32(16));
    const int32x4_t highSigned = vsubq_s32(vreinterpretq_s32_u32(highCodes),
                                          vdupq_n_s32(16));
    const float32x4_t scale = vdupq_n_f32(d);
    vst1q_f32(out, vmulq_f32(vcvtq_f32_s32(lowSigned), scale));
    vst1q_f32(out + 4, vmulq_f32(vcvtq_f32_s32(highSigned), scale));
}

void dequantQ5_0Neon(const uint8_t* blocks, int64_t count, float* out) {
    for (int64_t base = 0; base < count; base += kQK) {
        const uint8_t* block = blocks + (base / kQK) * 22;
        uint16_t scaleBits;
        uint32_t highBits;
        std::memcpy(&scaleBits, block, sizeof(scaleBits));
        std::memcpy(&highBits, block + 2, sizeof(highBits));
        const float d = f16_to_f32(scaleBits);
        const uint8x16_t packed = vld1q_u8(block + 6);
        const uint8x16_t mask = vdupq_n_u8(0x0f);
        const uint8x16_t low = vandq_u8(packed, mask);
        const uint8x16_t high = vandq_u8(vshrq_n_u8(packed, 4), mask);
        dequantQ5GroupNeon(vget_low_u8(low), highBits, 0, d, out + base);
        dequantQ5GroupNeon(vget_high_u8(low), highBits, 8, d, out + base + 8);
        dequantQ5GroupNeon(vget_low_u8(high), highBits, 16, d, out + base + 16);
        dequantQ5GroupNeon(vget_high_u8(high), highBits, 24, d, out + base + 24);
    }
}

void dequantQ4KSubblockNeon(const uint8_t* qs, float* out,
                            float scale, float min, bool highNibble) {
    const uint8x16_t nibbleMask = vdupq_n_u8(0x0f);
    for (int half = 0; half < 2; ++half) {
        const uint8x16_t packed = vld1q_u8(qs + half * 16);
        const uint8x16_t low = vandq_u8(packed, nibbleMask);
        const uint8x16_t high = vandq_u8(vshrq_n_u8(packed, 4), nibbleMask);
        const uint8x16_t values = highNibble ? high : low;
        dequantQ4GroupNeon(vget_low_u8(values), out + half * 16,
                           scale, -min, true);
        dequantQ4GroupNeon(vget_high_u8(values), out + half * 16 + 8,
                           scale, -min, true);
    }
}

void dequantQ4KNeon(const uint8_t* blocks, int64_t count, float* out) {
    for (int64_t base = 0; base < count; base += kQK_K) {
        const uint8_t* block = blocks + (base / kQK_K) * 144;
        uint16_t scaleBits, minBits;
        std::memcpy(&scaleBits, block, sizeof(scaleBits));
        std::memcpy(&minBits, block + 2, sizeof(minBits));
        const float d = f16_to_f32(scaleBits);
        const float dmin = f16_to_f32(minBits);
        const uint8_t* scales = block + 4;
        const uint8_t* qs = block + 16;
        int is = 0;
        for (int j = 0; j < kQK_K; j += 64) {
            uint8_t scale0, min0, scale1, min1;
            k4_scale_min(is, scales, scale0, min0);
            k4_scale_min(is + 1, scales, scale1, min1);
            dequantQ4KSubblockNeon(qs, out + base + j,
                                   d * scale0, dmin * min0, false);
            dequantQ4KSubblockNeon(qs, out + base + j + 32,
                                   d * scale1, dmin * min1, true);
            qs += 32;
            is += 2;
        }
    }
}

void dequantQ6GroupNeon(uint8x16_t ql, uint8x16_t qh, int planeShift,
                        bool highNibble, float scale, float* out) {
    const int8x16_t shift = vdupq_n_s8((int8_t)-planeShift);
    const uint8x16_t planes = vandq_u8(vshlq_u8(qh, shift), vdupq_n_u8(3));
    const uint8x16_t nibbleMask = vdupq_n_u8(0x0f);
    const uint8x16_t nibbles = highNibble
        ? vandq_u8(vshlq_u8(ql, vdupq_n_s8(-4)), nibbleMask)
        : vandq_u8(ql, nibbleMask);
    const uint8x16_t codes = vaddq_u8(nibbles, vshlq_n_u8(planes, 4));
    const uint16x8_t lowCodes = vmovl_u8(vget_low_u8(codes));
    const uint16x8_t highCodes = vmovl_u8(vget_high_u8(codes));
    const int16x8_t lowSigned = vsubq_s16(vreinterpretq_s16_u16(lowCodes),
                                         vdupq_n_s16(32));
    const int16x8_t highSigned = vsubq_s16(vreinterpretq_s16_u16(highCodes),
                                          vdupq_n_s16(32));
    const float32x4_t scaleVector = vdupq_n_f32(scale);
    vst1q_f32(out, vmulq_f32(
        vcvtq_f32_s32(vmovl_s16(vget_low_s16(lowSigned))), scaleVector));
    vst1q_f32(out + 4, vmulq_f32(
        vcvtq_f32_s32(vmovl_s16(vget_high_s16(lowSigned))), scaleVector));
    vst1q_f32(out + 8, vmulq_f32(
        vcvtq_f32_s32(vmovl_s16(vget_low_s16(highSigned))), scaleVector));
    vst1q_f32(out + 12, vmulq_f32(
        vcvtq_f32_s32(vmovl_s16(vget_high_s16(highSigned))), scaleVector));
}

void dequantQ6KNeon(const uint8_t* blocks, int64_t count, float* out) {
    for (int64_t base = 0; base < count; base += kQK_K) {
        const uint8_t* block = blocks + (base / kQK_K) * 210;
        const uint8_t* ql = block;
        const uint8_t* qh = block + 128;
        const int8_t* scales = reinterpret_cast<const int8_t*>(block + 192);
        uint16_t scaleBits;
        std::memcpy(&scaleBits, block + 208, sizeof(scaleBits));
        const float d = f16_to_f32(scaleBits);
        for (int chunk = 0; chunk < 2; ++chunk) {
            for (int lane = 0; lane < 32; lane += 16) {
                const uint8x16_t high = vld1q_u8(qh + lane);
                const uint8x16_t lowQ = vld1q_u8(ql + lane);
                const uint8x16_t highQ = vld1q_u8(ql + 32 + lane);
                const int scaleIndex = lane / 16;
                float* y = out + base + chunk * 128 + lane;
                dequantQ6GroupNeon(lowQ, high, 0, false,
                                   d * static_cast<float>(scales[scaleIndex]), y);
                dequantQ6GroupNeon(highQ, high, 2, false,
                                   d * static_cast<float>(scales[scaleIndex + 2]), y + 32);
                dequantQ6GroupNeon(lowQ, high, 4, true,
                                   d * static_cast<float>(scales[scaleIndex + 4]), y + 64);
                dequantQ6GroupNeon(highQ, high, 6, true,
                                   d * static_cast<float>(scales[scaleIndex + 6]), y + 96);
            }
            ql += 64;
            qh += 32;
            scales += 8;
        }
    }
}

void dequantQ8_0Neon(const uint8_t* blocks, int64_t count, float* out) {
    for (int64_t base = 0; base < count; base += kQK) {
        const uint8_t* block = blocks + (base / kQK) * 34;
        uint16_t scaleBits;
        std::memcpy(&scaleBits, block, sizeof(scaleBits));
        const float32x4_t scale = vdupq_n_f32(f16_to_f32(scaleBits));
        const int8_t* q = reinterpret_cast<const int8_t*>(block + 2);
        for (int i = 0; i < kQK; i += 8) {
            const int16x8_t q16 = vmovl_s8(vld1_s8(q + i));
            const float32x4_t lo = vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16)));
            const float32x4_t hi = vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16)));
            vst1q_f32(out + base + i, vmulq_f32(lo, scale));
            vst1q_f32(out + base + i + 4, vmulq_f32(hi, scale));
        }
    }
}
#endif

// SIMD block decoders only change code unpacking and scaling. The output update
// below still applies one activation at a time in k order, with explicit fp32
// multiply/add so ISA selection does not change each output's arithmetic.
bool dequantQ8_0Vectorized(const uint8_t* blocks, int64_t count, float* out) {
    if (count % kQK != 0) return false;
#if defined(VGRE_QUANT_GEMM_X86_AVX2)
    if (avx2Available()) {
        dequantQ8_0Avx2(blocks, count, out);
        return true;
    }
#endif
#if defined(VGRE_QUANT_GEMM_NEON)
    dequantQ8_0Neon(blocks, count, out);
    return true;
#endif
    return false;
}

bool dequantQ4_0_1Vectorized(const uint8_t* blocks, int64_t count,
                             int ggmlType, float* out) {
    if (count % kQK != 0) return false;
#if defined(VGRE_QUANT_GEMM_X86_AVX2)
    if (avx2Available()) {
        dequantQ4_0_1Avx2(blocks, count, ggmlType, out);
        return true;
    }
#endif
#if defined(VGRE_QUANT_GEMM_NEON)
    dequantQ4_0_1Neon(blocks, count, ggmlType, out);
    return true;
#endif
    return false;
}

bool dequantQ5_0Vectorized(const uint8_t* blocks, int64_t count, float* out) {
    if (count % kQK != 0) return false;
#if defined(VGRE_QUANT_GEMM_X86_AVX2)
    if (avx2Available()) {
        dequantQ5_0Avx2(blocks, count, out);
        return true;
    }
#endif
#if defined(VGRE_QUANT_GEMM_NEON)
    dequantQ5_0Neon(blocks, count, out);
    return true;
#endif
    return false;
}

bool dequantQ4KVectorized(const uint8_t* blocks, int64_t count, float* out) {
    if (count % kQK_K != 0) return false;
#if defined(VGRE_QUANT_GEMM_X86_AVX2)
    if (avx2Available()) {
        dequantQ4KAvx2(blocks, count, out);
        return true;
    }
#endif
#if defined(VGRE_QUANT_GEMM_NEON)
    dequantQ4KNeon(blocks, count, out);
    return true;
#endif
    return false;
}

bool dequantQ6KVectorized(const uint8_t* blocks, int64_t count, float* out) {
    if (count % kQK_K != 0) return false;
#if defined(VGRE_QUANT_GEMM_X86_AVX2)
    if (avx2Available()) {
        dequantQ6KAvx2(blocks, count, out);
        return true;
    }
#endif
#if defined(VGRE_QUANT_GEMM_NEON)
    dequantQ6KNeon(blocks, count, out);
    return true;
#endif
    return false;
}

#if defined(VGRE_QUANT_GEMM_X86_AVX2)
__attribute__((target("avx2")))
void accumulateRowAvx2(float* output, const float* weights,
                        int64_t count, float activation) {
    const __m256 x = _mm256_set1_ps(activation);
    for (int64_t i = 0; i < count; i += 8) {
        const __m256 product = _mm256_mul_ps(
            x, _mm256_loadu_ps(weights + i));
        const __m256 sum = _mm256_add_ps(_mm256_loadu_ps(output + i), product);
        _mm256_storeu_ps(output + i, sum);
    }
}
#endif

#if defined(VGRE_QUANT_GEMM_NEON)
void accumulateRowNeon(float* output, const float* weights,
                       int64_t count, float activation) {
    const float32x4_t x = vdupq_n_f32(activation);
    for (int64_t i = 0; i < count; i += 4) {
        const float32x4_t product = vmulq_f32(x, vld1q_f32(weights + i));
        const float32x4_t sum = vaddq_f32(vld1q_f32(output + i), product);
        vst1q_f32(output + i, sum);
    }
}
#endif

bool accumulateRowVectorized(float* output, const float* weights,
                             int64_t count, float activation) {
#if defined(VGRE_QUANT_GEMM_X86_AVX2)
    if (avx2Available() && count % 8 == 0) {
        accumulateRowAvx2(output, weights, count, activation);
        return true;
    }
#endif
#if defined(VGRE_QUANT_GEMM_NEON)
    if (count % 4 == 0) {
        accumulateRowNeon(output, weights, count, activation);
        return true;
    }
#endif
    return false;
}

} // namespace

bool gemm_q(int64_t M, int64_t N, int64_t K, const float* X,
            const uint8_t* Wq, int ggml_type, float* C) {
    const int be = quantBlockElems(ggml_type);
    const int bb = quantBlockBytes(ggml_type);
    if (bb == 0 || N % be != 0) return false;

    const int64_t nblk = N / be;          // column-blocks per W row
    const int64_t rowBytes = nblk * bb;   // bytes per quantized W row
    std::memset(C, 0, sizeof(float) * (size_t)(M * N));
    if (M <= 0 || K <= 0) return true;

    // One unit of work = a contiguous range of column-blocks [b0,b1). For each
    // such range we dequantize that slice of each W row (k) once and apply the
    // rank-1 update to the disjoint C columns — no redundant dequant, no write
    // contention between units.
    auto runBlocks = [&](int64_t b0, int64_t b1) {
        const int64_t c0 = b0 * be, width = (b1 - b0) * be;
        std::vector<float> wrow((size_t)width);
        for (int64_t k = 0; k < K; ++k) {
            const uint8_t* qrow = Wq + k * rowBytes + b0 * bb;
            bool decoded = false;
            if (ggml_type == 8)
                decoded = dequantQ8_0Vectorized(qrow, width, wrow.data());
            else if (ggml_type == 2 || ggml_type == 3)
                decoded = dequantQ4_0_1Vectorized(qrow, width, ggml_type,
                                                  wrow.data());
            else if (ggml_type == 6)
                decoded = dequantQ5_0Vectorized(qrow, width, wrow.data());
            else if (ggml_type == 12)
                decoded = dequantQ4KVectorized(qrow, width, wrow.data());
            else if (ggml_type == 14)
                decoded = dequantQ6KVectorized(qrow, width, wrow.data());
            if (!decoded)
                dequantBlock(ggml_type, qrow, width, wrow.data());
            for (int64_t m = 0; m < M; ++m) {
                const float xmk = X[(size_t)(m * K + k)];
                if (xmk == 0.0f) continue;
                float* crow = C + (size_t)(m * N + c0);
                if (!accumulateRowVectorized(crow, wrow.data(), width, xmk)) {
                    for (int64_t c = 0; c < width; ++c)
                        crow[c] += xmk * wrow[(size_t)c];
                }
            }
        }
    };

    ThreadPool& pool = ThreadPool::global();
    const int64_t P = (int64_t)pool.concurrency();
    const int64_t flops = M * N * K;
    if (P < 2 || nblk < 2 || flops < (1 << 16)) {
        runBlocks(0, nblk);
        return true;
    }
    // Split the column-blocks across the pool.
    const int64_t chunks = P * 4;
    const int64_t grain = (nblk + chunks - 1) / chunks;
    const int64_t nChunks = (nblk + grain - 1) / grain;
    std::function<void(int64_t)> body = [&](int64_t ci) {
        runBlocks(ci * grain, std::min(ci * grain + grain, nblk));
    };
    pool.parallelFor(nChunks, 1, body);
    return true;
}

}  // namespace xla
}  // namespace vgre
