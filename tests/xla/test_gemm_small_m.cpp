// The small-M (decode GEMV) path of gemm_f32_threaded must give results
// BIT-IDENTICAL to the blocked GEMM — that is what keeps M=1 decode equal to the
// matching row of a batched prefill — for M = 1..4 and for shapes with column
// tails (N not a multiple of 16 / the column chunk) and several K blocks
// (K > KC = 384). Also checks it against an independent double reference.
#undef NDEBUG
#include "vgre/xla/intree_gemm.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static int g_fail = 0;
#define CHECK(c, m) do { if (!(c)) { std::printf("FAIL: %s (line %d)\n", m, __LINE__); ++g_fail; } } while (0)

int main() {
    std::mt19937 rng(9);
    std::uniform_real_distribution<float> U(-1.0f, 1.0f);
    const int shapes[][2] = {{1, 1}, {7, 5}, {16, 384}, {33, 385}, {517, 1000}, {1024, 1536}, {1500, 2049}};
    for (const auto& sh : shapes) {
        const int64_t N = sh[0], K = sh[1];
        for (int64_t M = 1; M <= 6; ++M) {
            std::vector<float> A((size_t)(M * K)), B((size_t)(K * N));
            for (auto& v : A) v = U(rng);
            for (auto& v : B) v = U(rng);
            std::vector<float> fast((size_t)(M * N), -7.0f), blocked((size_t)(M * N), -7.0f);
            vgre::xla::intree::gemm_f32_threaded(false, false, M, N, K, A.data(), B.data(), fast.data());
            vgre::xla::intree::gemm_f32_rows(false, false, M, N, K, A.data(), B.data(), blocked.data(), 0, M);
            CHECK(std::memcmp(fast.data(), blocked.data(), fast.size() * sizeof(float)) == 0,
                  "small-M path bit-identical to the blocked GEMM");
            double worst = 0.0;
            for (int64_t m = 0; m < M; ++m)
                for (int64_t n = 0; n < N; ++n) {
                    double ref = 0.0;
                    for (int64_t k = 0; k < K; ++k) ref += (double)A[(size_t)(m * K + k)] * B[(size_t)(k * N + n)];
                    worst = std::max(worst, std::fabs(ref - fast[(size_t)(m * N + n)]) / (1.0 + std::fabs(ref)));
                }
            CHECK(worst < 1e-4, "small-M result matches a double reference");
        }
    }
    std::printf("micro-kernel ISA: %s\n", vgre::xla::intree::gemm_f32_isa());
    if (g_fail == 0) std::printf("PASS: small-M GEMM path bit-identical to the blocked GEMM\n");
    return g_fail == 0 ? 0 : 1;
}
