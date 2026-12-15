// W8A8 GEMM: int8 weights × int8 activations, exact int32 accumulation.
//
// The weight-only int8 path (gemm_int8_rows in the transformer) keeps fp32
// activations and widens every weight to float. This module also quantizes each
// activation row — symmetric, one scale per row: xs = max|x| / 127, q = round(x / xs)
// clamped to [-127, 127] — so the K reduction is an integer dot product, which the
// AVX-VNNI `vpdpbusd`, AVX2 `vpmaddwd`, NEON `sdot` / `smull` instructions do exactly.
// Integer sums are exact, so every ISA path gives the same int32 and, after the same
// scaling, the same float: y[n] = ((float)acc[n] · xs) · ws[n].
//
// Accuracy contract (explicit, opt-in — the weight-only path stays the default):
// against the weight-only int8 result for the same weights, the only new error is
// the activation rounding, at most xs/2 per element, so for row x and column n
//     |y_w8a8[n] − y_w8a32[n]| ≤ ws[n] · (xs/2) · Σ_k |w8[k][n]|   (+ float rounding).
// errorBound() returns that bound. A row with a non-finite activation is computed
// with fp32 activations instead (NaN / ±inf propagate as in the weight-only path).
#ifndef VGRE_XLA_W8A8_GEMM_H
#define VGRE_XLA_W8A8_GEMM_H

#include <cstdint>
#include <vector>

namespace vgre {
namespace xla {
namespace w8a8 {

// Weights repacked for 4-wide integer dot products: for k-group g (k = 4g .. 4g+3,
// K padded with zeros to Kp, a multiple of 4) and column n, the four weights are the
// bytes w[(g·N + n)·4 .. +3]. colSum[n] = Σ_k w8[k][n] (for the unsigned-activation
// form of vpdpbusd); scale[n] the per-column weight scale.
struct Packed {
    int K = 0, N = 0, Kp = 0;
    std::vector<int8_t> w;
    std::vector<int32_t> colSum;
    std::vector<float> scale;
    bool empty() const { return w.empty(); }
};

// Repack a K×N row-major int8 weight with per-column scales.
void pack(const int8_t* W8, const float* scale, int K, int N, Packed& out);

// Y[P,N] = quantized(X[P,K]) · W, each row quantized on its own.
void gemm(const float* X, int P, const Packed& W, float* Y);

// The row quantization gemm uses: q[0..K) and the returned scale xs (1 for an all-zero
// row). Requires finite x.
float quantizeRow(const float* x, int K, int8_t* q);

// The bound above for row x, column n of the packed weight W.
double errorBound(const float* x, const Packed& W, int n);

// The kernel in use: "avxvnni", "avx2", "neon-dot", "neon" or "scalar".
const char* isa();
// Tests: force a kernel ("scalar", "avx2", "avxvnni"; nullptr = automatic). A kernel
// the CPU lacks is not selected (the automatic choice is kept).
void forceIsa(const char* name);

}  // namespace w8a8
}  // namespace xla
}  // namespace vgre

#endif  // VGRE_XLA_W8A8_GEMM_H
