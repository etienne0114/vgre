// In-tree ternary (BitNet b1.58) matmul — see include/vgre/xla/ternary_gemm.h.
//
// The core matmul C = A · W with W ∈ {-1,0,+1} is computed multiplication-free:
// for each output column we accumulate +A where the weight is +1, -A where it is
// -1, and skip 0, then multiply by the single per-column scale at the very end.
// An AVX2 path derives add/subtract masks from the ternary codes (compare +
// bitwise-and + add/sub — no per-element multiply); a portable scalar path backs
// it. Accumulation is fp32, matching the mixed-precision ML contract.

#include "vgre/xla/ternary_gemm.h"
#include "vgre/common/cpu_features.h"
#include "vgre/xla/thread_pool.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

#if (defined(__x86_64__) || defined(_M_X64) || defined(__i386__)) && \
    (!defined(_MSC_VER) || defined(__AVX2__))
#  include <immintrin.h>
#  define VGRE_TERNARY_AVX2 1
#endif
// AArch64: NEON is architecturally mandatory — no runtime check needed.
#if defined(__aarch64__) || defined(_M_ARM64)
#  include <arm_neon.h>
#  define VGRE_TERNARY_NEON 1
#endif

namespace vgre {
namespace xla {
namespace ternary {

void quantize(int64_t K, int64_t N, const float* W,
              int8_t* codes, float* colScale) {
    for (int64_t n = 0; n < N; ++n) {
        // BitNet absmean: scale = mean(|w|) over the column.
        double sum = 0.0;
        for (int64_t k = 0; k < K; ++k) sum += std::fabs((double)W[k * N + n]);
        double scale = (K > 0) ? sum / (double)K : 0.0;
        colScale[n] = (float)scale;
        const double inv = (scale > 0.0) ? 1.0 / scale : 0.0;
        for (int64_t k = 0; k < K; ++k) {
            // round(w/scale) clamped to {-1,0,+1}
            double q = std::nearbyint((double)W[k * N + n] * inv);
            int8_t c = (q > 0.0) ? 1 : (q < 0.0) ? -1 : 0;
            codes[k * N + n] = c;
        }
    }
}

void dequantize(int64_t K, int64_t N, const int8_t* codes,
                const float* colScale, float* W) {
    for (int64_t k = 0; k < K; ++k)
        for (int64_t n = 0; n < N; ++n)
            W[k * N + n] = (float)codes[k * N + n] * colScale[n];
}

namespace {

// Scalar reference: multiplication-free K-loop over one output row.
void gemm_row_scalar(int64_t N, int64_t K, const float* a,
                     const int8_t* codes, const float* colScale, float* c) {
    std::vector<float> acc(N, 0.0f);
    for (int64_t k = 0; k < K; ++k) {
        const float av = a[k];
        const int8_t* crow = codes + k * N;
        for (int64_t n = 0; n < N; ++n) {
            const int8_t cc = crow[n];
            if (cc > 0)      acc[n] += av;   // +1  → add
            else if (cc < 0) acc[n] -= av;   // -1  → subtract
            // 0 → skip                       (multiplication-free)
        }
    }
    for (int64_t n = 0; n < N; ++n) c[n] = acc[n] * colScale[n];
}

#if defined(VGRE_TERNARY_AVX2)
// AVX2: accumulate 8 output columns at a time. The ternary codes become add/sub
// masks via compares; the hot path is compare + and + add + sub — no multiply.
#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2")))
#endif
void gemm_row_avx2(int64_t N, int64_t K, const float* a,
                   const int8_t* codes, const float* colScale, float* c) {
    std::vector<float> acc(N, 0.0f);
    for (int64_t k = 0; k < K; ++k) {
        const __m256 va = _mm256_set1_ps(a[k]);
        const int8_t* crow = codes + k * N;
        int64_t n = 0;
        for (; n + 8 <= N; n += 8) {
            // widen 8 int8 codes -> int32 -> fp32
            __m128i c8 = _mm_loadl_epi64((const __m128i*)(crow + n));
            __m256i c32 = _mm256_cvtepi8_epi32(c8);
            __m256 cf = _mm256_cvtepi32_ps(c32);
            __m256 zero = _mm256_setzero_ps();
            __m256 posMask = _mm256_cmp_ps(cf, zero, _CMP_GT_OQ);  // code > 0
            __m256 negMask = _mm256_cmp_ps(cf, zero, _CMP_LT_OQ);  // code < 0
            __m256 addTerm = _mm256_and_ps(va, posMask);           // a where +1
            __m256 subTerm = _mm256_and_ps(va, negMask);           // a where -1
            __m256 v = _mm256_loadu_ps(&acc[n]);
            v = _mm256_add_ps(v, addTerm);
            v = _mm256_sub_ps(v, subTerm);
            _mm256_storeu_ps(&acc[n], v);
        }
        for (; n < N; ++n) {  // tail
            const int8_t cc = crow[n];
            if (cc > 0)      acc[n] += a[k];
            else if (cc < 0) acc[n] -= a[k];
        }
    }
    for (int64_t n = 0; n < N; ++n) c[n] = acc[n] * colScale[n];
}

// M-blocked AVX2: process a panel of up to MB output rows together. For each k the
// ternary add/sub MASKS (compare + widen of the codes) are computed ONCE and reused
// across all MB rows, and the K×N codes are streamed ONCE per panel instead of once
// per row — so a large GEMM (memory-bound on the int8 codes) gets ~MB× less code
// traffic and mask work. Per (row,col) the K-accumulation order is unchanged, so the
// result is bit-identical to gemm_row_avx2 / the scalar path.
constexpr int kTernMB = 8;    // rows per panel
constexpr int kTernNT = 512;  // column tile: mb*NT*4 = 16 KB stays L1-resident
#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2")))
#endif
void gemm_panel_avx2(int64_t N, int64_t K, int mb, const float* Apanel,
                     const int8_t* codes, const float* colScale, float* Cpanel, int64_t nBegin, int64_t nEnd) {
    // Two-level blocking: an outer N-tile keeps the mb×NT accumulator L1-resident
    // across the whole k-loop (so it is written to C only once, not streamed every
    // k), and within a tile the ternary masks are shared across the mb rows. This is
    // what turns the mul-free kernel from memory-bound into compute-bound at scale.
    std::vector<float> acc((size_t)mb * kTernNT);
    for (int64_t n0 = nBegin; n0 < nEnd; n0 += kTernNT) {
        const int nt = (int)std::min<int64_t>(kTernNT, N - n0);
        std::fill(acc.begin(), acc.begin() + (size_t)mb * nt, 0.0f);
        for (int64_t k = 0; k < K; ++k) {
            const int8_t* crow = codes + k * N + n0;
            __m256 va[kTernMB];
            for (int r = 0; r < mb; ++r) va[r] = _mm256_set1_ps(Apanel[(size_t)r * K + k]);
            int nn = 0;
            for (; nn + 8 <= nt; nn += 8) {
                __m128i c8 = _mm_loadl_epi64((const __m128i*)(crow + nn));
                __m256 cf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(c8));
                __m256 zero = _mm256_setzero_ps();
                __m256 posMask = _mm256_cmp_ps(cf, zero, _CMP_GT_OQ);   // shared across rows
                __m256 negMask = _mm256_cmp_ps(cf, zero, _CMP_LT_OQ);
                for (int r = 0; r < mb; ++r) {
                    float* ar = &acc[(size_t)r * nt + nn];
                    __m256 v = _mm256_loadu_ps(ar);
                    v = _mm256_add_ps(v, _mm256_and_ps(va[r], posMask));
                    v = _mm256_sub_ps(v, _mm256_and_ps(va[r], negMask));
                    _mm256_storeu_ps(ar, v);
                }
            }
            for (; nn < nt; ++nn) {   // tail column
                const int8_t cc = crow[nn];
                if (cc > 0)      for (int r = 0; r < mb; ++r) acc[(size_t)r * nt + nn] += Apanel[(size_t)r * K + k];
                else if (cc < 0) for (int r = 0; r < mb; ++r) acc[(size_t)r * nt + nn] -= Apanel[(size_t)r * K + k];
            }
        }
        for (int r = 0; r < mb; ++r)
            for (int nn = 0; nn < nt; ++nn)
                Cpanel[(size_t)r * N + n0 + nn] = acc[(size_t)r * nt + nn] * colScale[n0 + nn];
    }
}

// Same two-level-blocked kernel, but the weights arrive 2-bit PACKED (4/byte). The
// 8 codes for a column octet are unpacked in-register: broadcast the two packed
// bytes across lanes, variable-shift by [6,4,2,0,6,4,2,0], mask &3, subtract 1 →
// {-1,0,+1} — then the same shared-mask add/sub as the int8 kernel. N tiles are
// 4-aligned (kTernNT % 4 == 0), so each octet reads exactly two adjacent bytes.
#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2")))
#endif
void gemm_packed_panel_avx2(int64_t N, int64_t K, int mb, const float* Apanel,
                            const uint8_t* packed, const float* colScale, float* Cpanel, int64_t nBegin, int64_t nEnd) {
    const int64_t rb = (N + 3) / 4;
    const __m256i shifts = _mm256_setr_epi32(6, 4, 2, 0, 6, 4, 2, 0);
    const __m256i three = _mm256_set1_epi32(3), one = _mm256_set1_epi32(1);
    std::vector<float> acc((size_t)mb * kTernNT);
    for (int64_t n0 = nBegin; n0 < nEnd; n0 += kTernNT) {
        const int nt = (int)std::min<int64_t>(kTernNT, N - n0);
        std::fill(acc.begin(), acc.begin() + (size_t)mb * nt, 0.0f);
        for (int64_t k = 0; k < K; ++k) {
            const uint8_t* prow = packed + k * rb + (n0 >> 2);
            __m256 va[kTernMB];
            for (int r = 0; r < mb; ++r) va[r] = _mm256_set1_ps(Apanel[(size_t)r * K + k]);
            int nn = 0;
            for (; nn + 8 <= nt; nn += 8) {
                const uint8_t b0 = prow[nn >> 2], b1 = prow[(nn >> 2) + 1];
                __m256i bytes = _mm256_setr_epi32(b0, b0, b0, b0, b1, b1, b1, b1);
                __m256i val = _mm256_sub_epi32(_mm256_and_si256(_mm256_srlv_epi32(bytes, shifts), three), one);
                __m256 cf = _mm256_cvtepi32_ps(val);
                __m256 zero = _mm256_setzero_ps();
                __m256 posMask = _mm256_cmp_ps(cf, zero, _CMP_GT_OQ);
                __m256 negMask = _mm256_cmp_ps(cf, zero, _CMP_LT_OQ);
                for (int r = 0; r < mb; ++r) {
                    float* ar = &acc[(size_t)r * nt + nn];
                    __m256 v = _mm256_loadu_ps(ar);
                    v = _mm256_add_ps(v, _mm256_and_ps(va[r], posMask));
                    v = _mm256_sub_ps(v, _mm256_and_ps(va[r], negMask));
                    _mm256_storeu_ps(ar, v);
                }
            }
            for (; nn < nt; ++nn) {   // tail column
                const int code = (prow[nn >> 2] >> (6 - 2 * (nn & 3))) & 3;
                if (code == 2)      for (int r = 0; r < mb; ++r) acc[(size_t)r * nt + nn] += Apanel[(size_t)r * K + k];
                else if (code == 0) for (int r = 0; r < mb; ++r) acc[(size_t)r * nt + nn] -= Apanel[(size_t)r * K + k];
            }
        }
        for (int r = 0; r < mb; ++r)
            for (int nn = 0; nn < nt; ++nn)
                Cpanel[(size_t)r * N + n0 + nn] = acc[(size_t)r * nt + nn] * colScale[n0 + nn];
    }
}

bool cpu_has_avx2() { return vgre::cpu::supports("avx2"); }
#endif  // VGRE_TERNARY_AVX2

#if defined(VGRE_TERNARY_NEON)
// NEON versions of the M-blocked panels: identical algorithm and accumulation
// order to the AVX2 kernels (add the activation where the code is +1, subtract
// where it is -1, via bit masks — no multiply), 8 columns per step as two
// float32x4 halves.
constexpr int kTernMBn = 8;
constexpr int kTernNTn = 512;

inline void neonMaskedAddSub(float* ar, float32x4_t va, uint32x4_t pos, uint32x4_t neg) {
    float32x4_t v = vld1q_f32(ar);
    const uint32x4_t ab = vreinterpretq_u32_f32(va);
    v = vaddq_f32(v, vreinterpretq_f32_u32(vandq_u32(ab, pos)));
    v = vsubq_f32(v, vreinterpretq_f32_u32(vandq_u32(ab, neg)));
    vst1q_f32(ar, v);
}

void gemm_panel_neon(int64_t N, int64_t K, int mb, const float* Apanel,
                     const int8_t* codes, const float* colScale, float* Cpanel, int64_t nBegin, int64_t nEnd) {
    std::vector<float> acc((size_t)mb * kTernNTn);
    const int32x4_t zero = vdupq_n_s32(0);
    for (int64_t n0 = nBegin; n0 < nEnd; n0 += kTernNTn) {
        const int nt = (int)std::min<int64_t>(kTernNTn, N - n0);
        std::fill(acc.begin(), acc.begin() + (size_t)mb * nt, 0.0f);
        for (int64_t k = 0; k < K; ++k) {
            const int8_t* crow = codes + k * N + n0;
            float32x4_t va[kTernMBn];
            for (int r = 0; r < mb; ++r) va[r] = vdupq_n_f32(Apanel[(size_t)r * K + k]);
            int nn = 0;
            for (; nn + 8 <= nt; nn += 8) {
                const int16x8_t c16 = vmovl_s8(vld1_s8(crow + nn));
                const int32x4_t lo = vmovl_s16(vget_low_s16(c16)), hi = vmovl_s16(vget_high_s16(c16));
                const uint32x4_t posLo = vcgtq_s32(lo, zero), negLo = vcltq_s32(lo, zero);
                const uint32x4_t posHi = vcgtq_s32(hi, zero), negHi = vcltq_s32(hi, zero);
                for (int r = 0; r < mb; ++r) {
                    float* ar = &acc[(size_t)r * nt + nn];
                    neonMaskedAddSub(ar, va[r], posLo, negLo);
                    neonMaskedAddSub(ar + 4, va[r], posHi, negHi);
                }
            }
            for (; nn < nt; ++nn) {   // tail column
                const int8_t cc = crow[nn];
                if (cc > 0)      for (int r = 0; r < mb; ++r) acc[(size_t)r * nt + nn] += Apanel[(size_t)r * K + k];
                else if (cc < 0) for (int r = 0; r < mb; ++r) acc[(size_t)r * nt + nn] -= Apanel[(size_t)r * K + k];
            }
        }
        for (int r = 0; r < mb; ++r)
            for (int nn = 0; nn < nt; ++nn)
                Cpanel[(size_t)r * N + n0 + nn] = acc[(size_t)r * nt + nn] * colScale[n0 + nn];
    }
}

void gemm_packed_panel_neon(int64_t N, int64_t K, int mb, const float* Apanel,
                            const uint8_t* packed, const float* colScale, float* Cpanel, int64_t nBegin, int64_t nEnd) {
    const int64_t rb = (N + 3) / 4;
    const int32_t shiftv[4] = {-6, -4, -2, 0};             // right shifts, MSB-first codes
    const int32x4_t shifts = vld1q_s32(shiftv);
    const uint32x4_t three = vdupq_n_u32(3);
    const int32x4_t one = vdupq_n_s32(1), zero = vdupq_n_s32(0);
    std::vector<float> acc((size_t)mb * kTernNTn);
    for (int64_t n0 = nBegin; n0 < nEnd; n0 += kTernNTn) {
        const int nt = (int)std::min<int64_t>(kTernNTn, N - n0);
        std::fill(acc.begin(), acc.begin() + (size_t)mb * nt, 0.0f);
        for (int64_t k = 0; k < K; ++k) {
            const uint8_t* prow = packed + k * rb + (n0 >> 2);
            float32x4_t va[kTernMBn];
            for (int r = 0; r < mb; ++r) va[r] = vdupq_n_f32(Apanel[(size_t)r * K + k]);
            int nn = 0;
            for (; nn + 8 <= nt; nn += 8) {
                const uint32x4_t b0 = vdupq_n_u32(prow[nn >> 2]), b1 = vdupq_n_u32(prow[(nn >> 2) + 1]);
                const int32x4_t lo = vsubq_s32(vreinterpretq_s32_u32(vandq_u32(vshlq_u32(b0, shifts), three)), one);
                const int32x4_t hi = vsubq_s32(vreinterpretq_s32_u32(vandq_u32(vshlq_u32(b1, shifts), three)), one);
                const uint32x4_t posLo = vcgtq_s32(lo, zero), negLo = vcltq_s32(lo, zero);
                const uint32x4_t posHi = vcgtq_s32(hi, zero), negHi = vcltq_s32(hi, zero);
                for (int r = 0; r < mb; ++r) {
                    float* ar = &acc[(size_t)r * nt + nn];
                    neonMaskedAddSub(ar, va[r], posLo, negLo);
                    neonMaskedAddSub(ar + 4, va[r], posHi, negHi);
                }
            }
            for (; nn < nt; ++nn) {   // tail column
                const int code = (prow[nn >> 2] >> (6 - 2 * (nn & 3))) & 3;
                if (code == 2)      for (int r = 0; r < mb; ++r) acc[(size_t)r * nt + nn] += Apanel[(size_t)r * K + k];
                else if (code == 0) for (int r = 0; r < mb; ++r) acc[(size_t)r * nt + nn] -= Apanel[(size_t)r * K + k];
            }
        }
        for (int r = 0; r < mb; ++r)
            for (int nn = 0; nn < nt; ++nn)
                Cpanel[(size_t)r * N + n0 + nn] = acc[(size_t)r * nt + nn] * colScale[n0 + nn];
    }
}
#endif  // VGRE_TERNARY_NEON

// ── Decode GEMV (M = 1) on the packed weights ─────────────────────────────────
// The panel kernels above keep an L1 accumulator array that is loaded and stored
// for every k; at M = 1 (LLM decode) that traffic, not the weights, is the limit.
// Here a 64-column strip keeps its accumulators in registers for the whole K loop,
// and each weight's 2-bit code selects its term from a per-k table {-a, +0, +a, +0}
// (a permute on AVX2, a byte table lookup on NEON): +a, a ^ sign (= -a) or +0.
// Adding +0 where the weight is 0 equals skipping it (an accumulator that starts at
// +0 can never be -0), and acc + (-a) is acc - a, so per column the sum is the same
// sequence of IEEE operations as the panel kernels — bit-identical for every non-NaN
// input (a NaN activation stays NaN; only its sign bit may differ).
constexpr int kGemvStrip = 64;   // columns per register-resident strip

// Scalar tail for columns [c0, c1) of the GEMV (same per-column operation order).
void gemvColumnsScalar(int64_t N, int64_t K, const float* a, const uint8_t* packed,
                       const float* colScale, float* c, int64_t c0, int64_t c1) {
    const int64_t rb = (N + 3) / 4;
    for (int64_t n = c0; n < c1; ++n) {
        float acc = 0.0f;
        for (int64_t k = 0; k < K; ++k) {
            const int code = (packed[k * rb + (n >> 2)] >> (6 - 2 * (n & 3))) & 3;
            if (code == 2) acc += a[k];
            else if (code == 0) acc -= a[k];
        }
        c[n] = acc * colScale[n];
    }
}

#if defined(VGRE_TERNARY_AVX2)
#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2")))
#endif
void gemv_packed_avx2(int64_t N, int64_t K, const float* a, const uint8_t* packed,
                      const float* colScale, float* c, int64_t nBegin, int64_t nEnd) {
    // Per k an 8-entry term table {-a, +0, +a, +0, -a, +0, +a, +0}: lane q's 2-bit code,
    // shifted to the bottom of a broadcast 16-bit weight word, indexes it with vpermps
    // (which reads the low 3 bits; the table repeats, so the neighbouring code's bit in
    // bit 2 does not matter). The terms are the ones the masks gave: +a, a ^ sign, +0.
    const int64_t rb = (N + 3) / 4;
    const __m256i shift = _mm256_setr_epi32(6, 4, 2, 0, 14, 12, 10, 8);   // byte 0 MSB-first, then byte 1
    const __m256 signBit = _mm256_castsi256_ps(_mm256_set1_epi32((int)0x80000000u));
    const __m256 posSel = _mm256_castsi256_ps(_mm256_setr_epi32(0, 0, -1, 0, 0, 0, -1, 0));
    const __m256 negSel = _mm256_castsi256_ps(_mm256_setr_epi32(-1, 0, 0, 0, -1, 0, 0, 0));
    int64_t n0 = nBegin;
    for (; n0 + kGemvStrip <= nEnd; n0 += kGemvStrip) {
        __m256 acc[8];
        for (int j = 0; j < 8; ++j) acc[j] = _mm256_setzero_ps();
        const uint8_t* p = packed + (n0 >> 2);
        for (int64_t k = 0; k < K; ++k, p += rb) {
            const __m256 va = _mm256_set1_ps(a[k]);
            const __m256 tbl = _mm256_or_ps(_mm256_and_ps(va, posSel), _mm256_and_ps(_mm256_xor_ps(va, signBit), negSel));
            for (int j = 0; j < 8; ++j) {
                uint16_t wd; std::memcpy(&wd, p + 2 * j, 2);
                const __m256i idx = _mm256_srlv_epi32(_mm256_set1_epi16((short)wd), shift);
                acc[j] = _mm256_add_ps(acc[j], _mm256_permutevar8x32_ps(tbl, idx));
            }
        }
        for (int j = 0; j < 8; ++j)
            _mm256_storeu_ps(c + n0 + 8 * j, _mm256_mul_ps(acc[j], _mm256_loadu_ps(colScale + n0 + 8 * j)));
    }
    if (n0 < nEnd) gemvColumnsScalar(N, K, a, packed, colScale, c, n0, nEnd);
}
#endif

#if defined(VGRE_TERNARY_NEON)
// Byte b's four codes as tbl indices into the 16-byte term table {-a, +0, +a, +0}:
// lane j gets bytes 4c .. 4c+3 for its code c.
struct TernIdx {
    alignas(16) uint8_t idx[256][16];
    TernIdx() {
        for (int b = 0; b < 256; ++b)
            for (int j = 0; j < 4; ++j) {
                const int code = (b >> (6 - 2 * j)) & 3;
                for (int q = 0; q < 4; ++q) idx[b][4 * j + q] = (uint8_t)(4 * code + q);
            }
    }
};
const TernIdx& ternIdx() { static const TernIdx t; return t; }

void gemv_packed_neon(int64_t N, int64_t K, const float* a, const uint8_t* packed,
                      const float* colScale, float* c, int64_t nBegin, int64_t nEnd) {
    // Per k the term table {-a, +0, +a, +0} (a ^ sign for -a); each packed byte (4
    // columns) picks its lanes' terms with one tbl — the same +a / a ^ sign / +0 terms
    // as the masks gave, so the sums are bit-identical.
    const int64_t rb = (N + 3) / 4;
    const TernIdx& I = ternIdx();
    static const uint32_t posBits[4] = {0, 0, 0xFFFFFFFFu, 0}, negBits[4] = {0xFFFFFFFFu, 0, 0, 0};
    const uint32x4_t posSel = vld1q_u32(posBits), negSel = vld1q_u32(negBits), signBit = vdupq_n_u32(0x80000000u);
    int64_t n0 = nBegin;
    for (; n0 + kGemvStrip <= nEnd; n0 += kGemvStrip) {
        float32x4_t acc[16];
        for (int j = 0; j < 16; ++j) acc[j] = vdupq_n_f32(0.0f);
        const uint8_t* p = packed + (n0 >> 2);
        for (int64_t k = 0; k < K; ++k, p += rb) {
            const uint32x4_t va = vreinterpretq_u32_f32(vdupq_n_f32(a[k]));
            const uint8x16_t tbl = vreinterpretq_u8_u32(vorrq_u32(vandq_u32(va, posSel), vandq_u32(veorq_u32(va, signBit), negSel)));
            for (int j = 0; j < 16; ++j)
                acc[j] = vaddq_f32(acc[j], vreinterpretq_f32_u8(vqtbl1q_u8(tbl, vld1q_u8(I.idx[p[j]]))));
        }
        for (int j = 0; j < 16; ++j)
            vst1q_f32(c + n0 + 4 * j, vmulq_f32(acc[j], vld1q_f32(colScale + n0 + 4 * j)));
    }
    if (n0 < nEnd) gemvColumnsScalar(N, K, a, packed, colScale, c, n0, nEnd);
}
#endif

// Column strips of the GEMV across the thread pool (strip-aligned chunks).
template <typename Strip>
void forGemvChunks(int64_t N, const Strip& strip) {
    auto& pool = vgre::xla::ThreadPool::global();
    // One strip per task: the pool's threads differ in speed (performance and efficiency
    // cores), and 4096 columns in 256-column chunks left 16 tasks for 12 threads.
    const int64_t chunk = kGemvStrip;
    const int64_t chunks = (N + chunk - 1) / chunk;
    auto task = [&](int64_t t) { strip(t * chunk, std::min(N, t * chunk + chunk)); };
    if (chunks > 1 && pool.concurrency() > 1) pool.parallelFor(chunks, 1, task);
    else for (int64_t t = 0; t < chunks; ++t) task(t);
}

// Run `panel(m0, mb, nBegin, nEnd)` over every (row panel × column tile) pair on
// the thread pool. Tiles are independent (disjoint C, per-column K order kept),
// so the result is identical to the serial sweep.
template <typename Panel>
void forPanelsAndTiles(int64_t M, int64_t N, int mbMax, int64_t tile, const Panel& panel) {
    const int64_t nPanels = (M + mbMax - 1) / mbMax, nTiles = (N + tile - 1) / tile;
    auto& pool = vgre::xla::ThreadPool::global();
    auto task = [&](int64_t t) {
        const int64_t pi = t / nTiles, ti = t % nTiles;
        const int64_t m0 = pi * mbMax;
        const int mb = (int)std::min<int64_t>(mbMax, M - m0);
        panel(m0, mb, ti * tile, std::min(N, ti * tile + tile));
    };
    const int64_t tasks = nPanels * nTiles;
    if (tasks > 1 && pool.concurrency() > 1) pool.parallelFor(tasks, 1, task);
    else for (int64_t t = 0; t < tasks; ++t) task(t);
}

}  // namespace

void gemm(int64_t M, int64_t N, int64_t K,
          const float* A, const int8_t* codes, const float* colScale,
          float* C) {
#if defined(VGRE_TERNARY_AVX2)
    if (cpu_has_avx2()) {
        // M-blocked: stream the codes + compute the masks once per panel of rows;
        // panels × column tiles run in parallel.
        forPanelsAndTiles(M, N, kTernMB, kTernNT, [&](int64_t m0, int mb, int64_t n0, int64_t n1) {
            gemm_panel_avx2(N, K, mb, A + m0 * K, codes, colScale, C + m0 * N, n0, n1);
        });
        return;
    }
#endif
#if defined(VGRE_TERNARY_NEON)
    forPanelsAndTiles(M, N, kTernMBn, kTernNTn, [&](int64_t m0, int mb, int64_t n0, int64_t n1) {
        gemm_panel_neon(N, K, mb, A + m0 * K, codes, colScale, C + m0 * N, n0, n1);
    });
    return;
#endif
    for (int64_t m = 0; m < M; ++m)
        gemm_row_scalar(N, K, A + m * K, codes, colScale, C + m * N);
}

const char* isa() {
#if defined(VGRE_TERNARY_AVX2)
    return cpu_has_avx2() ? "avx2" : "scalar";
#elif defined(VGRE_TERNARY_NEON)
    return "neon";
#else
    return "scalar";
#endif
}

int64_t packedBytes(int64_t K, int64_t N) { return K * ((N + 3) / 4); }

void pack2bit(int64_t K, int64_t N, const int8_t* codes, uint8_t* packed) {
    const int64_t rb = (N + 3) / 4;
    for (int64_t k = 0; k < K; ++k) {
        const int8_t* crow = codes + k * N;
        uint8_t* prow = packed + k * rb;
        for (int64_t g = 0; g < rb; ++g) {
            uint8_t b = 0;
            for (int j = 0; j < 4; ++j) {
                const int64_t n = g * 4 + j;
                const int code = (n < N) ? (int)crow[n] + 1 : 1;   // pad tail with 0-value
                b |= (uint8_t)((code & 3) << (6 - 2 * j));          // MSB-first
            }
            prow[g] = b;
        }
    }
}

void gemm_packed(int64_t M, int64_t N, int64_t K,
                 const float* A, const uint8_t* packed, const float* colScale,
                 float* C) {
    if (M == 1 && N > 0) {   // decode: register-resident column strips
#if defined(VGRE_TERNARY_AVX2)
        if (cpu_has_avx2()) {
            forGemvChunks(N, [&](int64_t n0, int64_t n1) { gemv_packed_avx2(N, K, A, packed, colScale, C, n0, n1); });
            return;
        }
#endif
#if defined(VGRE_TERNARY_NEON)
        forGemvChunks(N, [&](int64_t n0, int64_t n1) { gemv_packed_neon(N, K, A, packed, colScale, C, n0, n1); });
        return;
#endif
    }
#if defined(VGRE_TERNARY_AVX2)
    if (cpu_has_avx2()) {
        forPanelsAndTiles(M, N, kTernMB, kTernNT, [&](int64_t m0, int mb, int64_t n0, int64_t n1) {
            gemm_packed_panel_avx2(N, K, mb, A + m0 * K, packed, colScale, C + m0 * N, n0, n1);
        });
        return;
    }
#endif
#if defined(VGRE_TERNARY_NEON)
    forPanelsAndTiles(M, N, kTernMBn, kTernNTn, [&](int64_t m0, int mb, int64_t n0, int64_t n1) {
        gemm_packed_panel_neon(N, K, mb, A + m0 * K, packed, colScale, C + m0 * N, n0, n1);
    });
    return;
#endif
    const int64_t rb = (N + 3) / 4;   // scalar fallback
    for (int64_t m = 0; m < M; ++m) {
        const float* a = A + m * K;
        float* c = C + m * N;
        std::vector<float> acc((size_t)N, 0.0f);
        for (int64_t k = 0; k < K; ++k) {
            const uint8_t* prow = packed + k * rb;
            const float av = a[k];
            for (int64_t n = 0; n < N; ++n) {
                const int code = (prow[n >> 2] >> (6 - 2 * (n & 3))) & 3;
                if (code == 2) acc[n] += av;
                else if (code == 0) acc[n] -= av;
            }
        }
        for (int64_t n = 0; n < N; ++n) c[n] = acc[n] * colScale[n];
    }
}

}  // namespace ternary
}  // namespace xla
}  // namespace vgre
