// W8A8 GEMM (vgre/xla/w8a8_gemm.h): every kernel this CPU has (AVX-VNNI, AVX2, NEON,
// NEON-dot, scalar) gives bit-identical outputs; each output equals the exact integer
// dot product of the quantized row and the int8 weights, scaled as documented; the
// distance to the fp32-activation (weight-only int8) result stays within errorBound;
// rows with NaN / inf activations fall back to fp32 activations; P rows at once equal
// P single rows.
//
// Tests build in Release (-DNDEBUG); asserts must stay real.
#undef NDEBUG

#include "vgre/xla/w8a8_gemm.h"

#include <cassert>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace vgre::xla;

int main() {
    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_int_distribution<int> wi(-127, 127);
    const char* kernels[] = {"scalar", "avx2", "avxvnni", "neon", "neon-dot"};
    std::printf("[w8a8] automatic kernel: %s\n", w8a8::isa());

    const int Ks[] = {1, 3, 4, 5, 64, 300, 1031};
    const int Ns[] = {1, 7, 16, 17, 64, 513};
    int checked = 0;
    for (int K : Ks) for (int N : Ns) {
        const int P = 4;
        std::vector<int8_t> W8((size_t)K * N);
        std::vector<float> ws((size_t)N);
        for (auto& v : W8) v = (int8_t)wi(rng);
        for (auto& v : ws) v = std::fabs(nd(rng)) * 0.01f + 1e-4f;
        w8a8::Packed pk;
        w8a8::pack(W8.data(), ws.data(), K, N, pk);
        std::vector<float> X((size_t)P * K);
        for (int p = 0; p < P; ++p)
            for (int k = 0; k < K; ++k) {
                float v = nd(rng);
                if (p == 1) v = 0.0f;                                  // an all-zero row
                if (p == 2 && k % 17 == 3) v *= 1000.0f;              // outliers
                X[(size_t)p * K + k] = v;
            }
        // reference kernel
        w8a8::forceIsa("scalar");
        std::vector<float> ref((size_t)P * N);
        w8a8::gemm(X.data(), P, pk, ref.data());
        // every other kernel this CPU has: bit-identical
        for (const char* kn : kernels) {
            w8a8::forceIsa(kn);
            if (std::strcmp(w8a8::isa(), kn) != 0) continue;   // not on this CPU
            std::vector<float> y((size_t)P * N, -7.0f);
            w8a8::gemm(X.data(), P, pk, y.data());
            if (std::memcmp(y.data(), ref.data(), y.size() * sizeof(float)) != 0) {
                std::printf("[w8a8] %s differs from scalar at K=%d N=%d\n", kn, K, N);
                assert(false && "every W8A8 kernel must give the same bits");
            }
        }
        w8a8::forceIsa(nullptr);
        for (int p = 0; p < P; ++p) {
            const float* x = X.data() + (size_t)p * K;
            std::vector<int8_t> q((size_t)K);
            const float xs = w8a8::quantizeRow(x, K, q.data());
            for (int n = 0; n < N; ++n) {
                // exactly the documented formula over the exact integer dot product
                int64_t acc = 0;
                double wOnly = 0.0, absXW = 0.0, absQW = 0.0;
                for (int k = 0; k < K; ++k) {
                    const int w = W8[(size_t)k * N + n];
                    acc += (int64_t)q[(size_t)k] * w;
                    wOnly += (double)x[k] * w;
                    absXW += std::fabs((double)x[k] * w);
                    absQW += std::fabs((double)q[(size_t)k] * w);
                }
                const float want = ((float)(int32_t)acc * xs) * ws[(size_t)n];
                const float got = ref[(size_t)p * N + n];
                if (std::memcmp(&want, &got, 4) != 0) {
                    std::printf("[w8a8] K=%d N=%d p=%d n=%d: %.9g, formula %.9g\n", K, N, p, n, got, want);
                    assert(false && "W8A8 output must be ((float)acc * xs) * ws");
                }
                // within the bound of the fp32-activation result (+ float rounding)
                wOnly *= ws[(size_t)n];
                const double bound = w8a8::errorBound(x, pk, n);
                const double slack = 4.0 * FLT_EPSILON * ws[(size_t)n] * (xs * absQW + absXW);
                if (std::fabs((double)got - wOnly) > bound + slack) {
                    std::printf("[w8a8] K=%d N=%d p=%d n=%d: |%.9g - %.9g| > bound %.3g\n", K, N, p, n, got, wOnly, bound);
                    assert(false && "W8A8 error must stay within errorBound");
                }
                ++checked;
            }
        }
        // P rows at once == each row alone
        for (int p = 0; p < P; ++p) {
            std::vector<float> one((size_t)N);
            w8a8::gemm(X.data() + (size_t)p * K, 1, pk, one.data());
            assert(std::memcmp(one.data(), ref.data() + (size_t)p * N, (size_t)N * sizeof(float)) == 0 &&
                   "a row of a batch must equal the row alone");
        }
    }
    std::printf("[w8a8] %d outputs: kernels bit-identical, exact integer formula, within the error bound\n", checked);

    // non-finite activations: that row uses fp32 activations (NaN / inf propagate)
    {
        const int K = 33, N = 20;
        std::vector<int8_t> W8((size_t)K * N);
        std::vector<float> ws((size_t)N, 0.01f);
        for (auto& v : W8) v = (int8_t)wi(rng);
        for (int n = 0; n < N; ++n) W8[(size_t)5 * N + n] = (int8_t)(n % 2 ? 3 : -2);   // row k=5 nonzero
        w8a8::Packed pk;
        w8a8::pack(W8.data(), ws.data(), K, N, pk);
        std::vector<float> X((size_t)2 * K);
        for (auto& v : X) v = nd(rng);
        X[5] = NAN;
        X[(size_t)K + 5] = INFINITY;
        std::vector<float> y((size_t)2 * N);
        w8a8::gemm(X.data(), 2, pk, y.data());
        for (int n = 0; n < N; ++n) {
            assert(std::isnan(y[(size_t)n]) && "a NaN activation must give NaN");
            assert(std::isinf(y[(size_t)N + n]) && "an inf activation must give ±inf");
        }
        std::printf("[w8a8] non-finite activations propagate\n");
    }

    // throughput (printed, not asserted): decode GEMV 1x4096x4096
    {
        const int K = 4096, N = 4096;
        std::vector<int8_t> W8((size_t)K * N);
        std::vector<float> ws((size_t)N, 0.01f);
        for (auto& v : W8) v = (int8_t)wi(rng);
        w8a8::Packed pk;
        w8a8::pack(W8.data(), ws.data(), K, N, pk);
        std::vector<float> x((size_t)K), y((size_t)N);
        for (auto& v : x) v = nd(rng);
        for (const char* kn : kernels) {
            w8a8::forceIsa(kn);
            if (std::strcmp(w8a8::isa(), kn) != 0) continue;
            w8a8::gemm(x.data(), 1, pk, y.data());
            double best = 1e30;
            for (int r = 0; r < 5; ++r) {
                const auto t0 = std::chrono::steady_clock::now();
                w8a8::gemm(x.data(), 1, pk, y.data());
                best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            }
            std::printf("[w8a8] %-8s GEMV 1x%dx%d: %.1f GOP/s, %.1f GB/s of weights\n", kn, K, N,
                        2.0 * K * N / best / 1e9, (double)K * N / best / 1e9);
        }
        w8a8::forceIsa(nullptr);
    }
    std::printf("W8A8 GEMM PASS\n");
    return 0;
}
