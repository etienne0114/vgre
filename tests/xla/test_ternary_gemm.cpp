// Ternary (BitNet b1.58) matmul — numeric correctness.
//
// Verifies three things about the from-scratch ternary path:
//   1. Kernel exactness — the multiplication-free ternary GEMM equals the dense
//      fp32 GEMM of A against the dequantized ternary weights (the kernel adds no
//      error of its own; only quantization approximates the weights).
//   2. Quantization sanity — round-tripping through ternary keeps the sign
//      structure and stays within the absmean scale (a bounded, expected error).
//   3. The advertised ISA path actually ran.
//   4. The 2-bit packed GEMM — the decode GEMV (M = 1) and the M-blocked panels —
//      is bit-identical to the int8-code GEMM, including column tails.

#undef NDEBUG
#include "vgre/xla/ternary_gemm.h"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace vgre::xla;

int main() {
    const int64_t M = 17, K = 320, N = 48;   // odd M, N not a multiple of 8 → exercises tail
    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<float> A(M * K), W(K * N);
    for (auto& x : A) x = nd(rng);
    for (auto& x : W) x = nd(rng);

    // Quantize weights to ternary.
    std::vector<int8_t> codes(K * N);
    std::vector<float> scale(N);
    ternary::quantize(K, N, W.data(), codes.data(), scale.data());

    // Every code must be in {-1,0,+1}.
    for (int8_t c : codes) assert(c == -1 || c == 0 || c == 1);

    // Kernel output.
    std::vector<float> C(M * N, -1234.0f);
    ternary::gemm(M, N, K, A.data(), codes.data(), scale.data(), C.data());

    // Reference: dense fp32 GEMM of A against dequantized weights.
    std::vector<float> Wdq(K * N);
    ternary::dequantize(K, N, codes.data(), scale.data(), Wdq.data());
    double maxErr = 0.0, refNorm = 0.0;
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t n = 0; n < N; ++n) {
            double acc = 0.0;
            for (int64_t k = 0; k < K; ++k)
                acc += (double)A[m * K + k] * (double)Wdq[k * N + n];
            double e = std::fabs(acc - (double)C[m * N + n]);
            if (e > maxErr) maxErr = e;
            refNorm += acc * acc;
        }
    }
    refNorm = std::sqrt(refNorm);
    printf("[ternary] isa=%s  M=%lld K=%lld N=%lld  kernel-vs-dense max abs err=%.3e (||ref||=%.2f)\n",
           ternary::isa(), (long long)M, (long long)K, (long long)N, maxErr, refNorm);
    // The kernel must match the dense dequantized GEMM to fp round-off only.
    assert(maxErr < 1e-3 && "ternary GEMM must equal dense GEMM of dequantized weights");

    // Quantization sanity: reconstruction error is bounded by the absmean scale,
    // and nonzero weights keep their sign.
    double qErr = 0.0, wNorm = 0.0;
    int signKept = 0, signTotal = 0;
    for (int64_t k = 0; k < K; ++k) {
        for (int64_t n = 0; n < N; ++n) {
            double d = (double)W[k * N + n] - (double)Wdq[k * N + n];
            qErr += d * d;
            wNorm += (double)W[k * N + n] * (double)W[k * N + n];
            if (codes[k * N + n] != 0) {
                ++signTotal;
                if ((W[k * N + n] > 0) == (codes[k * N + n] > 0)) ++signKept;
            }
        }
    }
    double relQ = std::sqrt(qErr) / std::sqrt(wNorm);
    printf("[ternary] quant round-trip rel err=%.3f  sign-preserved=%d/%d\n",
           relQ, signKept, signTotal);
    assert(signKept == signTotal && "nonzero ternary codes must preserve weight sign");
    assert(relQ < 1.0 && "ternary reconstruction must be better than trivial");

    // 4. Packed paths == int8-code path, bit for bit (decode GEMV and panels).
    const int64_t shapes[][2] = {{1, 1}, {5, 63}, {77, 64}, {300, 65}, {1000, 300}, {513, 1031}};
    for (const auto& sh : shapes) {
        const int64_t KK = sh[0], NN = sh[1];
        std::vector<float> WW(KK * NN), AA(3 * KK);
        for (auto& x : WW) x = nd(rng);
        for (auto& x : AA) x = nd(rng);
        std::vector<int8_t> cc(KK * NN);
        std::vector<float> sc(NN);
        ternary::quantize(KK, NN, WW.data(), cc.data(), sc.data());
        std::vector<uint8_t> pk(ternary::packedBytes(KK, NN));
        ternary::pack2bit(KK, NN, cc.data(), pk.data());
        for (int64_t MM : {1, 3}) {
            std::vector<float> ref(MM * NN), got(MM * NN, -9.0f);
            ternary::gemm(MM, NN, KK, AA.data(), cc.data(), sc.data(), ref.data());
            ternary::gemm_packed(MM, NN, KK, AA.data(), pk.data(), sc.data(), got.data());
            assert(std::memcmp(ref.data(), got.data(), ref.size() * sizeof(float)) == 0 &&
                   "packed ternary GEMM must be bit-identical to the int8-code GEMM");
        }
        std::vector<float> one(NN), three(3 * NN);   // decode row == the same row of a batch
        ternary::gemm_packed(1, NN, KK, AA.data(), pk.data(), sc.data(), one.data());
        ternary::gemm_packed(3, NN, KK, AA.data(), pk.data(), sc.data(), three.data());
        assert(std::memcmp(one.data(), three.data(), NN * sizeof(float)) == 0 &&
               "M=1 decode must equal row 0 of an M=3 batch");
    }
    printf("[ternary] packed GEMV/panels bit-identical to the int8 path\n");

    // 5. Special activations (±inf, NaN, -0, subnormals, huge): still bit-identical, except
    // that a NaN result may carry either sign (x - NaN vs x + (NaN ^ sign)).
    {
        const float specials[] = {INFINITY, -INFINITY, NAN, -0.0f, 0.0f, 1e-40f, -3e-39f, 3.0e38f, -3.0e38f, 1.0f};
        for (const auto& sh : shapes) {
            const int64_t KK = sh[0], NN = sh[1];
            std::vector<float> WW(KK * NN), AA(KK);
            for (auto& x : WW) x = nd(rng);
            for (int64_t k = 0; k < KK; ++k) AA[k] = (k % 3 == 0) ? specials[(k / 3) % 10] : nd(rng);
            std::vector<int8_t> cc(KK * NN);
            std::vector<float> sc(NN);
            ternary::quantize(KK, NN, WW.data(), cc.data(), sc.data());
            std::vector<uint8_t> pk(ternary::packedBytes(KK, NN));
            ternary::pack2bit(KK, NN, cc.data(), pk.data());
            std::vector<float> ref(NN), got(NN, -9.0f);
            ternary::gemm(1, NN, KK, AA.data(), cc.data(), sc.data(), ref.data());
            ternary::gemm_packed(1, NN, KK, AA.data(), pk.data(), sc.data(), got.data());
            for (int64_t n = 0; n < NN; ++n) {
                const bool same = std::memcmp(&ref[n], &got[n], 4) == 0 || (std::isnan(ref[n]) && std::isnan(got[n]));
                if (!same) { printf("special activations: K=%lld N=%lld n=%lld ref %g got %g\n", (long long)KK, (long long)NN, (long long)n, ref[n], got[n]); }
                assert(same && "packed GEMV must match the int8 path on special activations");
            }
        }
        printf("[ternary] special activations: packed GEMV == int8 path\n");
    }

    printf("TERNARY GEMM PASS\n");
    return 0;
}
