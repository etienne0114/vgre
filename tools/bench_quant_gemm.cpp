// Measure the in-tree GGUF block GEMM against its scalar decode reference.
// Both paths use the same shape, k-order accumulation, and thread-pool column
// partitioning, so the timing isolates the SIMD decode/output-update work.
//
//   bench_quant_gemm [--quick] [--iters N]

#include "vgre/xla/quant.h"
#include "vgre/xla/quant_gemm.h"
#include "vgre/xla/thread_pool.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <vector>

namespace {

using namespace vgre::xla;
using Clock = std::chrono::steady_clock;

struct QuantFormat {
    int type;
    const char* name;
};

constexpr QuantFormat kFormats[] = {
    {2, "Q4_0"}, {3, "Q4_1"}, {6, "Q5_0"},
    {8, "Q8_0"}, {12, "Q4_K"}, {14, "Q6_K"},
};

double bestSeconds(int iterations, const std::function<void()>& fn) {
    fn();
    double best = 1e30;
    for (int i = 0; i < iterations; ++i) {
        const auto start = Clock::now();
        fn();
        best = std::min(best, std::chrono::duration<double>(Clock::now() - start).count());
    }
    return best;
}

std::vector<uint8_t> makeWeights(int type, int64_t K, int64_t N,
                                std::mt19937& rng) {
    const int blockBytes = quantBlockBytes(type);
    const int blockElems = quantBlockElems(type);
    const int64_t rowBytes = quantStorageBytes(type, N);
    std::vector<uint8_t> weights((size_t)(K * rowBytes));
    std::uniform_int_distribution<int> byte(0, 255);
    for (uint8_t& value : weights) value = (uint8_t)byte(rng);

    for (int64_t k = 0; k < K; ++k) {
        for (int64_t n = 0; n < N; n += blockElems) {
            uint8_t* block = weights.data() + (size_t)(k * rowBytes) +
                             (size_t)(n / blockElems) * blockBytes;
            const uint16_t d = type == 14 ? 0x2800 : 0x3000;
            std::memcpy(block + (type == 14 ? 208 : 0), &d, sizeof(d));
            if (type == 3 || type == 12) {
                const uint16_t min = 0x2c00;
                std::memcpy(block + 2, &min, sizeof(min));
            }
        }
    }
    return weights;
}

bool scalarReference(int type, int64_t M, int64_t N, int64_t K,
                     const float* X, const uint8_t* Wq, float* C) {
    const int blockElems = quantBlockElems(type);
    const int blockBytes = quantBlockBytes(type);
    if (blockElems <= 0 || blockBytes <= 0 || N % blockElems != 0) return false;
    const int64_t blocksPerRow = N / blockElems;
    const int64_t rowBytes = blocksPerRow * blockBytes;
    std::fill(C, C + (size_t)(M * N), 0.0f);

    auto runBlocks = [&](int64_t b0, int64_t b1) {
        const int64_t c0 = b0 * blockElems;
        const int64_t width = (b1 - b0) * blockElems;
        std::vector<float> decoded((size_t)width);
        for (int64_t k = 0; k < K; ++k) {
            const uint8_t* row = Wq + k * rowBytes + b0 * blockBytes;
            if (!dequantBlock(type, row, width, decoded.data())) return false;
            for (int64_t m = 0; m < M; ++m) {
                const float activation = X[m * K + k];
                if (activation == 0.0f) continue;
                float* output = C + m * N + c0;
                for (int64_t c = 0; c < width; ++c)
                    output[c] += activation * decoded[(size_t)c];
            }
        }
        return true;
    };

    ThreadPool& pool = ThreadPool::global();
    const int64_t workers = pool.concurrency();
    const double operations = (double)M * (double)N * (double)K;
    if (workers < 2 || blocksPerRow < 2 || operations < (1 << 16))
        return runBlocks(0, blocksPerRow);

    const int64_t taskBudget = workers * 4;
    const int64_t grain = (blocksPerRow + taskBudget - 1) / taskBudget;
    const int64_t taskCount = (blocksPerRow + grain - 1) / grain;
    std::vector<uint8_t> ok((size_t)taskCount, 1);
    pool.parallelFor(taskCount, 1, [&](int64_t task) {
        const int64_t first = task * grain;
        const int64_t last = std::min(first + grain, blocksPerRow);
        ok[(size_t)task] = (uint8_t)runBlocks(first, last);
    });
    return std::all_of(ok.begin(), ok.end(), [](uint8_t value) { return value != 0; });
}

bool runFormat(const QuantFormat& format, int64_t M, int64_t N, int64_t K,
               int iterations, std::mt19937& rng) {
    std::uniform_real_distribution<float> activation(-1.0f, 1.0f);
    std::vector<float> X((size_t)(M * K));
    for (float& value : X) value = activation(rng);
    std::vector<uint8_t> Wq = makeWeights(format.type, K, N, rng);
    std::vector<float> optimized((size_t)(M * N));
    std::vector<float> scalar((size_t)(M * N));

    if (!gemm_q(M, N, K, X.data(), Wq.data(), format.type, optimized.data()) ||
        !scalarReference(format.type, M, N, K, X.data(), Wq.data(), scalar.data())) {
        std::fprintf(stderr, "%s: GEMM rejected valid block data\n", format.name);
        return false;
    }
    double maxAbs = 0.0;
    int64_t bitwiseMismatches = 0;
    for (size_t i = 0; i < optimized.size(); ++i) {
        maxAbs = std::max(maxAbs, std::fabs((double)optimized[i] - scalar[i]));
        if (std::memcmp(&optimized[i], &scalar[i], sizeof(float)) != 0)
            ++bitwiseMismatches;
    }
    if (bitwiseMismatches != 0) {
        std::fprintf(stderr, "%s: reference mismatch (max abs %.3e, %lld values)\n",
                     format.name, maxAbs, (long long)bitwiseMismatches);
        return false;
    }

    const double optimizedSeconds = bestSeconds(iterations, [&] {
        if (!gemm_q(M, N, K, X.data(), Wq.data(), format.type, optimized.data()))
            std::abort();
    });
    const double scalarSeconds = bestSeconds(iterations, [&] {
        if (!scalarReference(format.type, M, N, K, X.data(), Wq.data(), scalar.data()))
            std::abort();
    });
    const double gflops = 2.0 * (double)M * (double)N * (double)K / optimizedSeconds / 1e9;
    const double speedup = scalarSeconds / optimizedSeconds;
    const int64_t weightBytes = K * quantStorageBytes(format.type, N);
    std::printf("%-5s optimized %8.3f ms (%7.2f GEMM GFLOP/s), scalar %8.3f ms, "
                "speedup %5.2fx, weights %.2f MiB, bitwise exact\n",
                format.name, optimizedSeconds * 1e3, gflops, scalarSeconds * 1e3,
                speedup, (double)weightBytes / (1024.0 * 1024.0));
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    bool quick = false;
    int iterations = 5;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--quick") == 0) {
            quick = true;
        } else if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) {
            iterations = std::atoi(argv[++i]);
        } else {
            std::fprintf(stderr, "usage: %s [--quick] [--iters N]\n", argv[0]);
            return 2;
        }
    }
    if (iterations < 1) {
        std::fprintf(stderr, "iterations must be positive\n");
        return 2;
    }

    const int64_t M = quick ? 8 : 32;
    const int64_t N = quick ? 512 : 2048;
    const int64_t K = quick ? 128 : 512;
    const unsigned threads = ThreadPool::global().concurrency();
    std::printf("quantized GEMM: M=%lld N=%lld K=%lld, threads=%u, samples=%d\n",
                (long long)M, (long long)N, (long long)K, threads, iterations);
    std::printf("timings compare gemm_q against the scalar decoder with the same column tasks; "
                "GFLOP/s counts GEMM multiply/adds only\n");

    std::mt19937 rng(0x56475245u);
    bool passed = true;
    for (const QuantFormat& format : kFormats)
        passed = runFormat(format, M, N, K, iterations, rng) && passed;
    return passed ? 0 : 1;
}
