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

    // Graph shapes that need layout maps over computed values, shared (multi-use) values,
    // or a GEMM epilogue: each checked bitwise against the materialized path.
    const int64_t R = quick ? 128 : 1024, C = quick ? 128 : 1024;
    const Shape sq{{R, C}};
    auto filled = [](const Shape& s, int salt) {
        std::vector<float> v((size_t)s.numel());
        for (size_t i = 0; i < v.size(); ++i) v[i] = (float)((int64_t)((i * 37 + (size_t)salt * 11) % 211) - 105) * 0.0095f;
        return Literal::make(s, std::move(v));
    };
    auto report = [&](const char* name, const HloModule& m, const std::vector<Literal>& in) {
        const Literal f = m.evaluate(in), u = m.evaluateUnfused(in);
        if (f.data.size() != u.data.size() ||
            (!f.data.empty() && std::memcmp(f.data.data(), u.data.data(), f.data.size() * sizeof(float)) != 0)) {
            std::fprintf(stderr, "%s: fused output differs from the materialized path\n", name);
            return false;
        }
        const double tf = bestSeconds(iterations, [&] { (void)m.evaluate(in); });
        const double tu = bestSeconds(iterations, [&] { (void)m.evaluateUnfused(in); });
        // evaluate(std::move(params)): the parameters taken over, not copied (the copy
        // made for each sample is outside the timed region)
        double tt = 1e30;
        for (int i = 0; i <= iterations; ++i) {
            std::vector<Literal> owned = in;
            const auto start = Clock::now();
            const Literal r = m.evaluate(std::move(owned));
            if (i > 0) tt = std::min(tt, std::chrono::duration<double>(Clock::now() - start).count());
            if (r.data.size() != f.data.size() ||
                (!r.data.empty() && std::memcmp(r.data.data(), f.data.data(), r.data.size() * sizeof(float)) != 0)) {
                std::fprintf(stderr, "%s: taken-over parameters change the output\n", name);
                return false;
            }
        }
        std::printf("%-44s fused %8.3f ms (params taken over %8.3f ms)  materialized %8.3f ms  %.2fx  bitwise exact\n",
                    name, tf * 1e3, tt * 1e3, tu * 1e3, tu / tf);
        return true;
    };
    bool ok = true;
    {   // a Transpose of a computed value
        HloModule m;
        const int a = m.parameter(0, sq), b = m.parameter(1, sq), c = m.parameter(2, sq), d = m.parameter(3, sq);
        const int t = m.transpose(m.unary(HloOp::Tanh, m.binary(HloOp::Add, m.binary(HloOp::Multiply, a, b), c)), {1, 0});
        m.binary(HloOp::Multiply, t, d);
        ok &= report("transpose(tanh(a*b+c)) * d", m, {filled(sq, 1), filled(sq, 2), filled(sq, 3), filled(sq, 4)});
    }
    {   // a Broadcast of a computed row
        HloModule m;
        const int x = m.parameter(0, sq), s = m.parameter(1, Shape{{C}});
        m.unary(HloOp::Exp, m.binary(HloOp::Multiply, x, m.broadcast(m.binary(HloOp::Multiply, s, s), sq, {1})));
        ok &= report("exp(x * broadcast(s*s))", m, {filled(sq, 5), filled(Shape{{C}}, 6)});
    }
    {   // a shared value: SiLU, h * sigmoid(h) with h = x + bias
        HloModule m;
        const int x = m.parameter(0, sq), bias = m.parameter(1, Shape{{C}});
        const int h = m.binary(HloOp::Add, x, m.broadcast(bias, sq, {1}));
        m.binary(HloOp::Multiply, h, m.unary(HloOp::Logistic, h));
        ok &= report("silu(x + bias)  (shared h)", m, {filled(sq, 7), filled(Shape{{C}}, 8)});
    }
    {   // an arithmetic chain (no libm calls): native code for the whole region
        HloModule m;
        const int a = m.parameter(0, sq), b = m.parameter(1, sq), c = m.parameter(2, sq);
        auto k = [&](float v) { return m.broadcast(m.constant(Literal::scalar(v)), sq, {}); };
        const int h = m.binary(HloOp::Add, m.binary(HloOp::Multiply, a, b), c);
        const int t = m.binary(HloOp::Subtract, m.binary(HloOp::Multiply, h, a), b);
        const int u = m.binary(HloOp::Divide, t, m.binary(HloOp::Add, m.unary(HloOp::Abs, c), k(1.0f)));
        const int v = m.binary(HloOp::Maximum, u, k(0.0f));
        const int w = m.binary(HloOp::Add, m.binary(HloOp::Multiply, v, v), h);
        const int q = m.binary(HloOp::Subtract, w, m.binary(HloOp::Multiply, a, k(0.5f)));
        m.binary(HloOp::Add, m.binary(HloOp::Multiply, q, b), t);
        ok &= report("13-op arithmetic chain (shared h, t)", m, {filled(sq, 12), filled(sq, 13), filled(sq, 14)});
    }
    {   // GEMM + bias + GELU epilogue (in place on the GEMM output)
        const int64_t K = quick ? 64 : 512;
        HloModule m;
        const int x = m.parameter(0, Shape{{R, K}}), w = m.parameter(1, Shape{{K, C}}), bias = m.parameter(2, Shape{{C}});
        const int h = m.binary(HloOp::Add, m.dot(x, w), m.broadcast(bias, sq, {1}));
        auto k = [&](float v) { return m.broadcast(m.constant(Literal::scalar(v)), sq, {}); };
        m.binary(HloOp::Multiply, m.binary(HloOp::Multiply, k(0.5f), h),
                 m.binary(HloOp::Add, k(1.0f), m.unary(HloOp::Erf, m.binary(HloOp::Multiply, h, k(0.70710678f)))));
        ok &= report("gelu(x W + bias)  (GEMM epilogue)", m, {filled(Shape{{R, K}}, 9), filled(Shape{{K, C}}, 10), filled(Shape{{C}}, 11)});
    }
    return ok ? 0 : 1;
}
