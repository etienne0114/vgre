// Compare default HLO elementwise fusion with the materialized reference path.
// Both evaluations use the same graph and values; the tool checks exact output
// equality before printing timings and never applies a timing pass/fail limit.
//
//   bench_hlo_fusion [--quick] [--iters N]

#include "vgre/xla/hlo.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <vector>

namespace {

using namespace vgre::xla;
using Clock = std::chrono::steady_clock;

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

}  // namespace

int main(int argc, char** argv) {
    bool quick = false;
    int iterations = 5;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--quick") == 0) quick = true;
        else if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc)
            iterations = std::atoi(argv[++i]);
        else {
            std::fprintf(stderr, "usage: %s [--quick] [--iters N]\n", argv[0]);
            return 2;
        }
    }
    if (iterations < 1) {
        std::fprintf(stderr, "iterations must be positive\n");
        return 2;
    }

    const int64_t elements = quick ? (1 << 16) : (1 << 20);
    HloModule module;
    int x = module.parameter(0, Shape{{elements}});
    int y = module.parameter(1, Shape{{elements}});
    int product = module.binary(HloOp::Multiply, x, y);
    int shifted = module.binary(HloOp::Add, product, x);
    int activated = module.unary(HloOp::Tanh, shifted);
    int scaled = module.binary(HloOp::Multiply, activated, y);
    int normalized = module.unary(HloOp::Logistic, scaled);
    int output = module.unary(HloOp::Abs, normalized);
    module.setRoot(output);

    std::vector<float> xv((size_t)elements), yv((size_t)elements);
    for (int64_t i = 0; i < elements; ++i) {
        xv[(size_t)i] = (float)((i % 127) - 63) * 0.0078125f;
        yv[(size_t)i] = (float)((i % 97) - 48) * 0.015625f;
    }
    const std::vector<Literal> params = {
        Literal::make({{elements}}, std::move(xv)),
        Literal::make({{elements}}, std::move(yv)),
    };

    const Literal fused = module.evaluate(params);
    const Literal materialized = module.evaluateUnfused(params);
    if (fused.data.size() != materialized.data.size() ||
        (!fused.data.empty() && std::memcmp(fused.data.data(), materialized.data.data(),
                                            fused.data.size() * sizeof(float)) != 0)) {
        std::fprintf(stderr, "fused HLO output differs from the materialized path\n");
        return 1;
    }

    const double fusedTime = bestSeconds(iterations, [&] { (void)module.evaluate(params); });
    const double materializedTime = bestSeconds(iterations, [&] {
        (void)module.evaluateUnfused(params);
    });
    std::printf("shape=[%lld], elementwise ops=6, samples=%d, bitwise exact\n",
                (long long)elements, iterations);
    std::printf("  fused:        %.3f ms\n", fusedTime * 1e3);
    std::printf("  materialized: %.3f ms\n", materializedTime * 1e3);
    std::printf("  speedup:      %.2fx\n", materializedTime / fusedTime);
    return 0;
}
