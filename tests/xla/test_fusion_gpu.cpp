// Fused HLO regions on the Vulkan tier (src/xla/fusion_gpu.cpp): every operation the
// GPU computes exactly — arithmetic, min/max, compares, select, logic, abs/neg, sqrt,
// rsqrt, rounding, and VGRE's own exp / tanh / log / logistic / erf — over a quarter
// million inputs spread over all floats plus the special values gives the materialized
// CPU evaluator's bits (a NaN may carry another payload). Then whole graphs: a GELU
// epilogue written in place into a GEMM output (its bias broadcast along the rows),
// inputs through transpose / strided slice / reverse / dynamic slice / column broadcast
// maps (a map over a map, Pad and Concatenate stay on the CPU), a DAG with shared values and scalar inputs, sizes off the block multiple and beyond one grid (grid-stride), a region with
// an operation Vulkan does not compute exactly (stays on the CPU), VGRE_EXEC_BACKEND=cpu
// (stays on the CPU), and the measured choice (`auto`: first evaluation on the CPU,
// second on the GPU).
//
// Without a Vulkan device the GPU checks are skipped (the source generator is still
// checked). CI runs it on lavapipe (Linux, Windows) and MoltenVK (macOS).
//
// Tests build in Release (-DNDEBUG); asserts must stay real.
#undef NDEBUG

#include "vgre/xla/fusion_gpu.h"
#include "vgre/xla/hlo.h"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace vgre::xla;
namespace fg = vgre::xla::fusion_gpu;

namespace {

void setBackend(const char* v) {
#if defined(_WIN32)
    _putenv_s("VGRE_EXEC_BACKEND", v);
#else
    setenv("VGRE_EXEC_BACKEND", v, 1);
#endif
}

uint32_t bitsOf(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
float floatOf(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }

int nanPayloadDiffs = 0;
bool sameBits(float a, float b) {
    if (std::isnan(a) || std::isnan(b)) {
        if (std::isnan(a) && std::isnan(b) && bitsOf(a) != bitsOf(b)) ++nanPayloadDiffs;
        return std::isnan(a) && std::isnan(b);
    }
    return bitsOf(a) == bitsOf(b);
}

const float kSpecials[] = {0.0f, -0.0f, 1.0f, -1.0f, 0.5f, -0.5f, 1.5f, -1.5f, 2.5f, -2.5f, 0.49999997f,
                           -0.49999997f, 0.7499999f, 0.75f, -0.75f, 1.9999999f, -1.9999999f, 2.0f, 4.0f,
                           3.9999998f, 0.625f, 0.62499994f, 88.8f, 88.7f, -104.0f, -103.9f, 89.0f, -105.0f,
                           1e-45f, -1e-45f, 1.17549435e-38f, 1.1754942e-38f, 3.4028235e38f, -3.4028235e38f,
                           8388608.5f, 8388607.5f, 16777216.0f, INFINITY, -INFINITY, NAN, -NAN, 0.70710677f,
                           0.7071068f, 1e-20f, -1e-20f, 1e20f, 0.1f, -0.3f};
constexpr int kNS = (int)(sizeof(kSpecials) / sizeof(kSpecials[0]));

// Floats spread over every exponent and sign (a multiplicative walk over the bit
// patterns), the special values first.
std::vector<float> sweep(int64_t n, uint32_t seed) {
    std::vector<float> v((size_t)n);
    for (int64_t i = 0; i < n; ++i)
        v[(size_t)i] = i < kNS ? kSpecials[i] : floatOf((uint32_t)(i * 2654435761u + seed));
    return v;
}

bool compareAll(const Literal& f, const Literal& u, const char* what) {
    assert(f.data.size() == u.data.size());
    for (size_t i = 0; i < f.data.size(); ++i)
        if (!sameBits(f.data[i], u.data[i])) {
            std::fprintf(stderr, "%s: element %zu: GPU %a (0x%08x), CPU %a (0x%08x)\n", what, i, f.data[i],
                         bitsOf(f.data[i]), u.data[i], bitsOf(u.data[i]));
            return false;
        }
    return true;
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    // The source generator: an exact region has a kernel, an inexact one has none.
    {
        std::vector<fusion_jit::Node> nodes(3);
        nodes[0].isInput = true; nodes[0].input = 0;
        nodes[1].isInput = true; nodes[1].input = 1; nodes[1].scalar = true;
        nodes[2].op = HloOp::Multiply; nodes[2].numOperands = 2; nodes[2].operands[0] = 0; nodes[2].operands[1] = 1;
        const std::string src = fg::kernelSource(nodes, 2);
        assert(src.find("const float* a0, float s1, float* out, int n") != std::string::npos);
        assert(src.find("float v2 = v0 * v1;") != std::string::npos);
        nodes[2].op = HloOp::Sin; nodes[2].numOperands = 1;
        std::string why;
        assert(fg::kernelSource(nodes, 2, nullptr, &why).empty() && why.find("exactly") != std::string::npos);
        // a mapped input: its index from the element's coordinates and a run-time offset
        nodes[2].op = HloOp::Multiply; nodes[2].numOperands = 2;
        std::vector<fg::InputMap> maps(2);
        maps[0].dims = {3, 5};
        maps[0].coef = {1, 3};   // a transposed [5, 3] input
        const std::string mapped = fg::kernelSource(nodes, 2, &maps);
        assert(mapped.find("const float* a0, int o0, float s1, float* out, int n") != std::string::npos);
        assert(mapped.find("x0 += (r0 % 5) * 3;") != std::string::npos && mapped.find("x0 += r0 * 1;") != std::string::npos);
        assert(mapped.find("float v0 = a0[x0];") != std::string::npos);
        std::printf("[fusion-gpu] kernel source: exact ops lower, sin is declined (%s)\n", why.c_str());
    }

    setBackend("vulkan");
    if (fg::mode() != fg::Mode::Always) {
        std::printf("SKIP: no Vulkan device (the GPU checks need one)\n");
        return 0;
    }
    {   // a device that cannot run exact-math kernels (subnormals flushed) declines every
        // region, and the evaluator keeps them on the CPU: nothing more to check here
        std::vector<fusion_jit::Node> nodes(3);
        nodes[0].isInput = true; nodes[0].input = 0;
        nodes[1].isInput = true; nodes[1].input = 1;
        nodes[2].op = HloOp::Add; nodes[2].numOperands = 2; nodes[2].operands[0] = 0; nodes[2].operands[1] = 1;
        auto region = fg::regionFor(nodes, 2, std::vector<fg::InputMap>(2));
        assert(region);
        std::vector<float> x(4096, 1.5f), y(4096, 0.25f), z(4096, 0.0f);
        const float* in[] = {x.data(), y.data()};
        const int64_t elems[] = {4096, 4096}, offs[] = {0, 0};
        std::string why;
        if (!region->run(in, elems, offs, z.data(), 4096, &why)) {
            assert(why.find("exact-math") != std::string::npos);
            std::printf("SKIP: the device declines exact-math kernels (%s)\n", why.c_str());
            return 0;
        }
        for (float v : z) assert(v == 1.75f);
    }

    // 1. each operation over a sweep of the floats
    {
        const int64_t n = 1 << 18;
        const Shape sh{{n}};
        const std::vector<float> xa = sweep(n, 0x9E3779B9u), xb = sweep(n, 0x7F4A7C15u);
        std::vector<float> xb2 = xb;   // equal pairs and the specials against each other too
        for (int64_t i = 0; i < n; ++i) {
            if (i % 4 == 1) xb2[(size_t)i] = xa[(size_t)i];
            if (i % 4 == 2) xb2[(size_t)i] = kSpecials[(i / 4) % kNS];
        }
        for (int i = 0; i < kNS * kNS && i < n; ++i) xb2[(size_t)(n - 1 - i)] = kSpecials[i % kNS];
        std::vector<float> xa2 = xa;
        for (int i = 0; i < kNS * kNS && i < n; ++i) xa2[(size_t)(n - 1 - i)] = kSpecials[i / kNS];
        const Literal A = Literal::make(sh, xa2), B = Literal::make(sh, xb2);
        int ops = 0;
        auto check = [&](HloModule& m, const std::vector<Literal>& p, const char* what) {
            const uint64_t before = fg::regionsRun();
            const Literal f = m.evaluate(p), u = m.evaluateUnfused(p);
            if (fg::regionsRun() != before + 1) { std::fprintf(stderr, "%s: did not run on the GPU\n", what); assert(false); }
            assert(compareAll(f, u, what));
            ++ops;
        };
        const std::pair<HloOp, const char*> unary[] = {
            {HloOp::Negate, "negate"}, {HloOp::Exp, "exp"}, {HloOp::Log, "log"}, {HloOp::Tanh, "tanh"},
            {HloOp::Abs, "abs"}, {HloOp::Rsqrt, "rsqrt"}, {HloOp::Sqrt, "sqrt"}, {HloOp::Sign, "sign"},
            {HloOp::Floor, "floor"}, {HloOp::Ceil, "ceil"}, {HloOp::Logistic, "logistic"}, {HloOp::Not, "not"},
            {HloOp::IsFinite, "is-finite"}, {HloOp::RoundNearestEven, "round-nearest-even"},
            {HloOp::RoundNearestAfz, "round-nearest-afz"}, {HloOp::Erf, "erf"}};
        for (const auto& [op, what] : unary) {
            HloModule m;
            m.unary(op, m.parameter(0, sh));
            check(m, {A}, what);
        }
        const std::pair<HloOp, const char*> binary[] = {
            {HloOp::Add, "add"}, {HloOp::Subtract, "subtract"}, {HloOp::Multiply, "multiply"},
            {HloOp::Divide, "divide"}, {HloOp::Maximum, "maximum"}, {HloOp::Minimum, "minimum"},
            {HloOp::And, "and"}, {HloOp::Or, "or"}, {HloOp::Xor, "xor"}};
        for (const auto& [op, what] : binary) {
            HloModule m;
            m.binary(op, m.parameter(0, sh), m.parameter(1, sh));
            check(m, {A, B}, what);
        }
        for (const char* dir : {"EQ", "NE", "LT", "LE", "GT", "GE"}) {
            HloModule m;
            m.compare(m.parameter(0, sh), m.parameter(1, sh), dir);
            check(m, {A, B}, dir);
        }
        {
            std::vector<float> pred((size_t)n);
            for (int64_t i = 0; i < n; ++i) pred[(size_t)i] = i % 3 == 0 ? 0.0f : (i % 3 == 1 ? -0.0f : xa[(size_t)i]);
            HloModule m;
            m.select(m.parameter(0, sh), m.parameter(1, sh), m.parameter(2, sh));
            check(m, {Literal::make(sh, pred), A, B}, "select");
        }
        std::printf("[fusion-gpu] %d operations x %lld inputs: GPU == CPU evaluator (bitwise; %d NaN payloads differ)\n",
                    ops, (long long)n, nanPayloadDiffs);
    }

    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 2.0f);
    auto fill = [&](const Shape& s) { std::vector<float> v((size_t)s.numel()); for (auto& f : v) f = nd(rng); return Literal::make(s, v); };

    // 2. graphs: a GEMM's bias + erf-GELU epilogue in place on its output; a DAG with
    //    shared values and scalar constants at sizes off the block multiple
    {
        int graphs = 0;
        const uint64_t before = fg::regionsRun();
        auto ranOnce = [&](const char* what) {
            if (fg::regionsRun() != before + (uint64_t)graphs + 1) {
                std::fprintf(stderr, "%s: %llu regions on the GPU, expected %d\n", what,
                             (unsigned long long)(fg::regionsRun() - before), graphs + 1);
                assert(false);
            }
            ++graphs;
        };
        {
            const int64_t R = 300, K = 64, C = 260;
            HloModule m;
            const int x = m.parameter(0, Shape{{R, K}}), w = m.parameter(1, Shape{{K, C}}), b = m.parameter(2, Shape{{C}});
            const Shape o{{R, C}};
            const int h = m.binary(HloOp::Add, m.dot(x, w), m.broadcast(b, o, {1}));
            auto k = [&](float c) { return m.broadcast(m.constant(Literal::scalar(c)), o, {}); };
            m.binary(HloOp::Multiply, m.binary(HloOp::Multiply, h, k(0.5f)),
                     m.binary(HloOp::Add, k(1.0f), m.unary(HloOp::Erf, m.binary(HloOp::Multiply, h, k(0.70710678f)))));
            const std::vector<Literal> p = {fill(Shape{{R, K}}), fill(Shape{{K, C}}), fill(Shape{{C}})};
            assert(compareAll(m.evaluate(p), m.evaluateUnfused(p), "gemm + bias + erf-gelu"));
            ranOnce("gemm + bias + erf-gelu");
        }
        {   // materialized values through layout maps: a transposed weight, a strided slice, a
            // reversed input, a dynamic slice at a run-time start, a column broadcast
            const int64_t R = 301, C = 67;
            HloModule m;
            const Shape o{{R, C}};
            const int wt = m.parameter(0, Shape{{C, R}}), big = m.parameter(1, Shape{{2 * R + 1, C}});
            const int x = m.parameter(2, o), col = m.parameter(3, Shape{{R}});
            const int dsrc = m.parameter(4, Shape{{R + 9, C + 4}}), s0 = m.parameter(5, Shape{}), s1 = m.parameter(6, Shape{});
            const int t = m.transpose(wt, {1, 0});
            const int sl = m.binary(HloOp::Divide, m.slice(big, {1, 0}, {2 * R + 1, C}, {2, 1}, o), m.reverse(x, {0, 1}));
            const int ds = m.dynamicSlice(dsrc, {s0, s1}, {R, C}, o);
            const int cb = m.broadcast(col, o, {0});
            m.binary(HloOp::Add, m.binary(HloOp::Multiply, m.binary(HloOp::Subtract, x, t), sl),
                     m.unary(HloOp::Tanh, m.binary(HloOp::Add, ds, cb)));
            const std::vector<Literal> p = {fill(Shape{{C, R}}), fill(Shape{{2 * R + 1, C}}), fill(o), fill(Shape{{R}}),
                                            fill(Shape{{R + 9, C + 4}}), Literal::scalar(7.0f), Literal::scalar(3.0f)};
            assert(compareAll(m.evaluate(p), m.evaluateUnfused(p), "layout-mapped inputs"));
            ranOnce("layout-mapped inputs");
        }
        for (int64_t n : {2048, 2049, 65536 + 5, 1000003}) {
            HloModule m;
            const Shape sh{{n}};
            const int a = m.parameter(0, sh), b = m.parameter(1, sh);
            const int s = m.broadcast(m.parameter(2, Shape{}), sh, {});
            const int h = m.binary(HloOp::Add, m.binary(HloOp::Multiply, a, b), s);
            const int t = m.unary(HloOp::Tanh, h);
            const int r = m.binary(HloOp::Maximum, m.binary(HloOp::Multiply, h, t), m.unary(HloOp::Negate, h));
            const int q = m.binary(HloOp::Divide, m.unary(HloOp::Floor, r), m.binary(HloOp::Add, m.unary(HloOp::Abs, a), s));
            m.select(m.compare(q, t, "GT"), m.unary(HloOp::Log, m.unary(HloOp::Abs, q)),
                     m.binary(HloOp::Multiply, m.unary(HloOp::Logistic, t), m.unary(HloOp::Exp, b)));
            const std::vector<Literal> p = {fill(sh), fill(sh), Literal::scalar(0.375f)};
            assert(compareAll(m.evaluate(p), m.evaluateUnfused(p), "shared-value DAG"));
            ranOnce("shared-value DAG");
        }
        {   // more elements than one grid of 65535 blocks covers: the grid-stride loop
            const int64_t n = 65535LL * 256 + 1000;
            HloModule m;
            const Shape sh{{n}};
            m.binary(HloOp::Multiply, m.binary(HloOp::Add, m.parameter(0, sh), m.parameter(1, sh)), m.parameter(0, sh));
            std::vector<float> av((size_t)n), bv((size_t)n);
            for (int64_t i = 0; i < n; ++i) { av[(size_t)i] = (float)(i % 1000) * 0.25f; bv[(size_t)i] = (float)(i % 7); }
            const std::vector<Literal> p = {Literal::make(sh, av), Literal::make(sh, bv)};
            const Literal f = m.evaluate(p);
            for (int64_t i = n - 2000; i < n; ++i) assert(f.data[(size_t)i] == (av[(size_t)i] + bv[(size_t)i]) * av[(size_t)i]);
            assert(compareAll(f, m.evaluateUnfused(p), "grid-stride region"));
            ranOnce("grid-stride region");
        }
        assert(fg::regionsRun() == before + (uint64_t)graphs);
        std::printf("[fusion-gpu] %d graphs (in-place GEMM epilogue, layout-mapped inputs, DAGs, grid-stride): GPU == CPU\n", graphs);
    }

    // 3. a region with an operation Vulkan does not compute exactly, a map over a map, Pad
    //    and Concatenate leaves, and an explicit CPU tier: all stay on the CPU
    {
        const int64_t n = 100000;
        const Shape sh{{n}};
        const std::vector<Literal> p = {fill(sh)};
        HloModule m;
        m.binary(HloOp::Add, m.unary(HloOp::Sin, m.parameter(0, sh)), m.parameter(0, sh));
        const uint64_t before = fg::regionsRun();
        assert(compareAll(m.evaluate(p), m.evaluateUnfused(p), "sin region"));
        assert(fg::regionsRun() == before);
        HloModule mc;   // a map over a map (slice of a reverse): not one affine map here
        const Shape big{{2 * n + 1}};
        mc.binary(HloOp::Multiply, mc.slice(mc.reverse(mc.parameter(0, big), {0}), {1}, {2 * n + 1}, {2}, sh), mc.parameter(1, sh));
        const std::vector<Literal> pc = {fill(big), fill(sh)};
        assert(compareAll(mc.evaluate(pc), mc.evaluateUnfused(pc), "chained maps"));
        assert(fg::regionsRun() == before);
        HloModule mp;   // Pad and Concatenate leaves map each element by cases, not one affine map
        const Shape half{{n / 2}}, padded{{n}};
        const int padv = mp.constant(Literal::scalar(-3.5f));
        const int pd = mp.pad(mp.parameter(0, Shape{{n - 10}}), padv, {4}, {6}, {0}, padded);
        const int cc = mp.concatenate({mp.parameter(1, half), mp.parameter(2, half)}, 0, padded);
        mp.binary(HloOp::Add, mp.binary(HloOp::Multiply, pd, cc), mp.parameter(3, padded));
        const std::vector<Literal> pp = {fill(Shape{{n - 10}}), fill(half), fill(half), fill(padded)};
        assert(compareAll(mp.evaluate(pp), mp.evaluateUnfused(pp), "pad / concatenate leaves"));
        assert(fg::regionsRun() == before);
        setBackend("cpu");
        assert(fg::mode() == fg::Mode::Off);
        HloModule m2;
        m2.binary(HloOp::Multiply, m2.parameter(0, sh), m2.parameter(0, sh));
        assert(compareAll(m2.evaluate(p), m2.evaluateUnfused(p), "cpu tier"));
        assert(fg::regionsRun() == before);
        std::printf("[fusion-gpu] sin region, chained maps, pad / concatenate leaves and VGRE_EXEC_BACKEND=cpu: on the CPU\n");
    }

    // 4. measured choice: the first evaluation of a size runs on the CPU, the second on
    //    the GPU, then the faster
    {
        setBackend("auto");
        assert(fg::mode() == fg::Mode::Measured);
        const int64_t n = 1 << 17;
        const Shape sh{{n}};
        HloModule m;
        const int a = m.parameter(0, sh);
        m.binary(HloOp::Subtract, m.unary(HloOp::Ceil, a), m.binary(HloOp::Multiply, a, m.unary(HloOp::Sqrt, m.unary(HloOp::Abs, a))));
        const std::vector<Literal> p = {fill(sh)};
        const Literal u = m.evaluateUnfused(p);
        const uint64_t r0 = fg::regionsRun();
        assert(compareAll(m.evaluate(p), u, "measured, first"));
        assert(fg::regionsRun() == r0);
        assert(compareAll(m.evaluate(p), u, "measured, second"));
        assert(fg::regionsRun() == r0 + 1);
        for (int i = 0; i < 6; ++i) assert(compareAll(m.evaluate(p), u, "measured, later"));
        std::printf("[fusion-gpu] measured: CPU first, GPU second; then %llu of 6 on the GPU\n",
                    (unsigned long long)(fg::regionsRun() - r0 - 1));
    }

    std::printf("PASS: fused regions on the Vulkan tier\n");
    return 0;
}
