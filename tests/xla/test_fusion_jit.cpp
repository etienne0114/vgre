// Native code for fused HLO regions (src/xla/fusion_jit.cpp): every elementwise op, in
// every code shape this host can execute — 4 lanes (SSE, with and without SSE4.1's
// roundps), 8 lanes (AVX, on AVX2 hosts), System V and Win64 calling conventions
// (a System V host runs the Win64 shape through ms_abi) — gives the values the
// materialized evaluator gives, element for element. Bitwise, except that a NaN may
// carry either sign/payload. Also: random expression DAGs with shared values and
// scalar inputs, an output aliasing an input, the encoder bytes, and that a
// rejected expression (register pressure) leaves the evaluator correct.
//
// Tests build in Release (-DNDEBUG); asserts must stay real.
#undef NDEBUG

#include "vgre/xla/fusion_jit.h"
#include "vgre/xla/hlo.h"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <algorithm>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace vgre::xla;
namespace fj = vgre::xla::fusion_jit;

namespace {

bool sameBits(float a, float b) {
    if (std::isnan(a) || std::isnan(b)) return std::isnan(a) && std::isnan(b);
    uint32_t x, y;
    std::memcpy(&x, &a, 4);
    std::memcpy(&y, &b, 4);
    return x == y;
}

fj::Cmp cmpOf(const std::string& d) {
    return d == "EQ" ? fj::Cmp::EQ : d == "NE" ? fj::Cmp::NE : d == "LT" ? fj::Cmp::LT
         : d == "LE" ? fj::Cmp::LE : d == "GT" ? fj::Cmp::GT : fj::Cmp::GE;
}

std::vector<fj::Target> targets() {
    std::vector<fj::Target> out;
    const fj::Target host = fj::hostTarget();
    if (host.lanes == 0) return out;
    if (host.neon) return {host};   // AArch64: one code shape
    for (int lanes : {4, 8}) {
        if (lanes > host.lanes) continue;
        for (int sse41 = 0; sse41 <= 1; ++sse41) {
            if (lanes == 8 && !sse41) continue;   // AVX has vroundps
            if (sse41 && !host.sse41) continue;
            for (int win64 = 0; win64 <= 1; ++win64) {
#if defined(_WIN32)
                if (!win64) continue;
#endif
                fj::Target t;
                t.lanes = lanes;
                t.sse41 = sse41 != 0;
                t.win64 = win64 != 0;
                out.push_back(t);
            }
        }
    }
    return out;
}

std::string name(const fj::Target& t) {
    if (t.neon) return "4 lanes, NEON";
    return std::to_string(t.lanes) + " lanes" + (t.sse41 ? "" : " (no SSE4.1)") + (t.win64 ? ", win64" : ", sysv");
}

// An expression built twice: as HLO (the materialized evaluator is the reference) and
// as JIT nodes over the module's parameters.
struct Expr {
    HloModule m;
    std::vector<fj::Node> nodes;
    std::vector<int> hloOf;   // node → HLO instruction
    int numInputs = 0;
    int64_t n = 0;
    std::vector<bool> scalarParam;
    int input(bool scalar) {
        fj::Node x;
        x.isInput = true;
        x.input = numInputs;
        x.scalar = scalar;
        const int h = scalar ? m.parameter(numInputs++, Shape{}) : m.parameter(numInputs++, Shape{{n}});
        scalarParam.push_back(scalar);
        nodes.push_back(x);
        hloOf.push_back(scalar ? m.broadcast(h, Shape{{n}}, {}) : h);
        return (int)nodes.size() - 1;
    }
    int op(HloOp o, std::vector<int> xs, const std::string& dir = "") {
        fj::Node x;
        x.op = o;
        x.numOperands = (int)xs.size();
        for (size_t k = 0; k < xs.size(); ++k) x.operands[k] = xs[k];
        int h;
        if (o == HloOp::Compare) { x.dir = cmpOf(dir); h = m.compare(hloOf[(size_t)xs[0]], hloOf[(size_t)xs[1]], dir); }
        else if (o == HloOp::Select) h = m.select(hloOf[(size_t)xs[0]], hloOf[(size_t)xs[1]], hloOf[(size_t)xs[2]]);
        else if (xs.size() == 2) h = m.binary(o, hloOf[(size_t)xs[0]], hloOf[(size_t)xs[1]]);
        else h = m.unary(o, hloOf[(size_t)xs[0]]);
        nodes.push_back(x);
        hloOf.push_back(h);
        return (int)nodes.size() - 1;
    }
};

// Run `e` natively at every target and compare with evaluateUnfused.
int checkAll(Expr& e, const std::vector<std::vector<float>>& in, const char* what) {
    e.m.setRoot(e.hloOf.back());
    std::vector<Literal> params;
    for (size_t k = 0; k < in.size(); ++k)
        params.push_back(e.scalarParam[k] ? Literal::scalar(in[k][0]) : Literal::make(Shape{{(int64_t)in[k].size()}}, in[k]));
    const Literal ref = e.m.evaluateUnfused(params);
    int ran = 0;
    for (const fj::Target& t : targets()) {
        std::string why;
        auto k = fj::compile(e.nodes, e.numInputs, t, &why);
        if (!k) { std::fprintf(stderr, "%s (%s): not compiled: %s\n", what, name(t).c_str(), why.c_str()); assert(false); }
        assert(k->lanes() == t.lanes && e.n % t.lanes == 0);
        std::vector<const float*> ptrs;
        for (const auto& v : in) ptrs.push_back(v.data());
        std::vector<float> out((size_t)e.n, 12345.0f);
        k->run(ptrs.data(), out.data(), e.n);
        for (int64_t i = 0; i < e.n; ++i) {
            if (!sameBits(out[(size_t)i], ref.data[(size_t)i])) {
                std::fprintf(stderr, "%s (%s): element %lld: native %a, evaluator %a (inputs", what, name(t).c_str(),
                             (long long)i, out[(size_t)i], ref.data[(size_t)i]);
                for (const auto& v : in) std::fprintf(stderr, " %a", v.size() == 1 ? v[0] : v[(size_t)i]);
                std::fprintf(stderr, ")\n");
                assert(false);
            }
        }
        ++ran;
    }
    return ran;
}

}  // namespace

int main() {
    std::string err;
    assert(fj::encodingSelfTest(err) || (std::fprintf(stderr, "encoding: %s\n", err.c_str()), false));
    {   // VGRE's own exp / tanh / log / erf (every host, native or not): accuracy over a sweep of
        // bit patterns (every 509th float plus neighbours of the branch points) against a
        // double-precision reference, and the special values. Measured over all 2^32
        // floats: exp 0.99, tanh 1.33, log 0.83, erf 1.15 ulp.
        auto ulps = [](float got, double ref) {
            if (std::isnan(ref)) return std::isnan(got) ? 0.0 : 1e9;
            const float rf = (float)ref;
            if (std::isinf(rf)) return got == rf ? 0.0 : 1e9;
            double ulp = std::ldexp(1.0, std::max(std::ilogb(rf) - 23, -149));
            if (rf == 0.0f) ulp = std::ldexp(1.0, -149);
            return std::fabs((double)got - ref) / ulp;
        };
        double me = 0, mt = 0, ml = 0, mf = 0;
        std::vector<uint32_t> pats;
        for (uint64_t u = 0; u < (1ull << 32); u += 509) pats.push_back((uint32_t)u);
        for (float c : {-104.0f, 88.8f, 88.72283f, -103.28f, 0.625f, -0.625f, 0.70710678f, 1.17549435e-38f,
                        0.75f, -0.75f, 2.0f, -2.0f, 4.0f})
            for (int k = -64; k <= 64; ++k) { uint32_t b; std::memcpy(&b, &c, 4); pats.push_back(b + (uint32_t)k); }
        for (uint32_t b : pats) {
            float x; std::memcpy(&x, &b, 4);
            me = std::max(me, ulps(detail::vexp(x), std::exp((double)x)));
            mt = std::max(mt, ulps(detail::vtanh(x), std::tanh((double)x)));
            ml = std::max(ml, ulps(detail::vlog(x), std::log((double)x)));
            mf = std::max(mf, ulps(detail::verf(x), std::erf((double)x)));
        }
        assert(me <= 1.0 && mt <= 1.34 && ml <= 0.84 && mf <= 1.15);
        assert(detail::verf(INFINITY) == 1.0f && detail::verf(-INFINITY) == -1.0f && std::signbit(detail::verf(-0.0f)));
        assert(detail::verf(0.0f) == 0.0f && !std::signbit(detail::verf(0.0f)) && std::isnan(detail::verf(NAN)));
        assert(detail::verf(4.0f) == 1.0f && detail::verf(-1e-40f) < 0.0f);
        assert(detail::vexp(-INFINITY) == 0.0f && std::isinf(detail::vexp(INFINITY)) && detail::vexp(0.0f) == 1.0f);
        assert(detail::vexp(-100.0f) > 0.0f && detail::vexp(89.0f) == INFINITY && std::isnan(detail::vexp(NAN)));
        assert(detail::vtanh(INFINITY) == 1.0f && detail::vtanh(-INFINITY) == -1.0f && std::signbit(detail::vtanh(-0.0f)));
        assert(detail::vlog(0.0f) == -INFINITY && detail::vlog(-0.0f) == -INFINITY && detail::vlog(INFINITY) == INFINITY);
        assert(std::isnan(detail::vlog(-1.0f)) && std::isnan(detail::vlog(NAN)) && detail::vlog(1.0f) == 0.0f);
        std::printf("[fusion-jit] exp / tanh / log / erf over %zu floats: max %.2f / %.2f / %.2f / %.2f ulp\n",
                    pats.size(), me, mt, ml, mf);
    }
    const fj::Target host = fj::hostTarget();
    if (host.lanes == 0) {
        std::printf("[fusion-jit] no code generator for this host: compile() declines (the evaluator keeps its block program)\n");
        assert(!fj::compile({fj::Node{}}, 0, fj::Target{4, true, false}));
        std::printf("FUSION JIT PASS (no native code on this host)\n");
        return 0;
    }
    const auto ts = targets();
    std::printf("[fusion-jit] %zu code shapes on this host:", ts.size());
    for (const auto& t : ts) std::printf(" [%s]", name(t).c_str());
    std::printf("\n");

    // 1. every op over special and random values (all pairs for binary ops)
    const float specials[] = {NAN, -NAN, INFINITY, -INFINITY, 0.0f, -0.0f, 1e-40f, -1e-40f, 1.0f, -1.0f,
                              0.5f, -0.5f, 1.5f, 2.5f, -2.5f, 3.0f, 1e30f, -1e30f, 7.25f, -0.3f,
                              8388609.0f, -8388609.5f, 0.49999997f, 2.0f, 3.4028235e38f, -3.4028235e38f, 5e-39f, 88.75f, -103.5f, 0.6249f,
                              0.7499999f, 0.75f, -0.75f, -1.9999999f, 4.0f, 3.9999998f};
    const int NS = (int)(sizeof specials / sizeof specials[0]);
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 3.0f);
    const HloOp unOps[] = {HloOp::Negate, HloOp::Exp, HloOp::Log, HloOp::Tanh, HloOp::Abs, HloOp::Rsqrt,
                           HloOp::Sqrt, HloOp::Sign, HloOp::Floor, HloOp::Ceil, HloOp::Logistic, HloOp::Not,
                           HloOp::IsFinite, HloOp::RoundNearestEven, HloOp::RoundNearestAfz, HloOp::Erf,
                           HloOp::Erfc, HloOp::ErfInv, HloOp::Cos, HloOp::Sin};
    const HloOp binOps[] = {HloOp::Add, HloOp::Subtract, HloOp::Multiply, HloOp::Divide, HloOp::Maximum,
                            HloOp::Minimum, HloOp::Power, HloOp::Remainder, HloOp::And, HloOp::Or, HloOp::Xor};
    const char* dirs[] = {"EQ", "NE", "LT", "LE", "GT", "GE"};
    int runs = 0;
    {
        const int64_t n = 1024;
        std::vector<float> a((size_t)n);
        // specials, then normal-distributed values, half-integers, and uniformly random bit
        // patterns (every exponent: subnormals, huge values, NaN payloads)
        for (int64_t i = 0; i < n; ++i) {
            if (i < NS) { a[(size_t)i] = specials[i]; continue; }
            if (i % 3 == 0) { const uint32_t u = (uint32_t)rng(); std::memcpy(&a[(size_t)i], &u, 4); continue; }
            a[(size_t)i] = i % 3 == 1 ? nd(rng) : std::round(nd(rng) * 2) / 2;
        }
        for (HloOp o : unOps) {
            Expr e; e.n = n;
            e.op(o, {e.input(false)});
            runs += checkAll(e, {a}, "unary");
        }
        const int64_t pairs = NS * NS + 8 * 40;   // every special pair, then random ones
        const int64_t np = (pairs + 7) / 8 * 8;
        std::vector<float> x((size_t)np), y((size_t)np), z((size_t)np);
        for (int64_t i = 0; i < np; ++i) {
            x[(size_t)i] = i < NS * NS ? specials[i / NS] : nd(rng);
            y[(size_t)i] = i < NS * NS ? specials[i % NS] : (i % 4 ? nd(rng) : x[(size_t)i]);
            z[(size_t)i] = nd(rng);
        }
        for (HloOp o : binOps) {
            Expr e; e.n = np;
            const int p = e.input(false), q = e.input(false);
            e.op(o, {p, q});
            runs += checkAll(e, {x, y}, "binary");
        }
        for (const char* d : dirs) {
            Expr e; e.n = np;
            const int p = e.input(false), q = e.input(false);
            e.op(HloOp::Compare, {p, q}, d);
            runs += checkAll(e, {x, y}, "compare");
        }
        {   // Select's predicate: any float (nonzero, NaN → on_true; ±0 → on_false)
            Expr e; e.n = np;
            const int p = e.input(false), q = e.input(false), r = e.input(false);
            e.op(HloOp::Select, {p, q, r});
            runs += checkAll(e, {x, y, z}, "select");
        }
        {   // scalar (broadcast) inputs on either side
            Expr e; e.n = np;
            const int s = e.input(true), p = e.input(false);
            e.op(HloOp::Subtract, {e.op(HloOp::Divide, {s, p}), s});
            runs += checkAll(e, {{2.5f}, x}, "scalar inputs");
        }
    }
    if (!host.neon) {   // without SSE4.1, floor / ceil / nearbyint are callbacks, not roundps
        // (which would fault there): the code holds the call sequence
        Expr e; e.n = 8;
        e.op(HloOp::Floor, {e.input(false)});
        fj::Target with{4, true, host.win64}, without{4, false, host.win64};
        auto kw = fj::compile(e.nodes, 1, with), ko = fj::compile(e.nodes, 1, without);
        assert(kw && ko && ko->codeBytes() >= kw->codeBytes() + 40);
    }
    std::printf("[fusion-jit] every op (%zu unary, %zu binary, 6 compares, select) at every shape: %d runs, native == evaluator\n",
                sizeof unOps / sizeof unOps[0], sizeof binOps / sizeof binOps[0], runs);

    // 2. random DAGs: shared values, calls between live registers, scalars
    int compiled = 0, declined = 0;
    for (int trial = 0; trial < 300; ++trial) {
        Expr e;
        e.n = 8 * (1 + (int64_t)(rng() % 40));
        std::vector<std::vector<float>> in;
        std::vector<int> pool;
        const int ninputs = 1 + (int)(rng() % 4);
        for (int k = 0; k < ninputs; ++k) {
            const bool scalar = k > 0 && rng() % 3 == 0;
            pool.push_back(e.input(scalar));
            std::vector<float> v(scalar ? 1 : (size_t)e.n);
            for (size_t i = 0; i < v.size(); ++i) v[i] = (i % 7 == 3) ? specials[(i + (size_t)k) % (size_t)NS] : nd(rng);
            in.push_back(v);
        }
        const int count = 2 + (int)(rng() % 14);
        for (int c = 0; c < count; ++c) {
            auto pick = [&] { return pool[pool.size() - 1 - rng() % std::min<size_t>(pool.size(), 4)]; };
            const int kind = (int)(rng() % 10);
            int id;
            if (kind < 4) id = e.op(binOps[rng() % 6], {pick(), pick()});   // + - * / max min: native
            else if (kind < 6) id = e.op(unOps[rng() % (sizeof unOps / sizeof unOps[0])], {pick()});
            else if (kind < 7) id = e.op(HloOp::Compare, {pick(), pick()}, dirs[rng() % 6]);
            else if (kind < 8) id = e.op(HloOp::Select, {pick(), pick(), pick()});
            else id = e.op(binOps[rng() % (sizeof binOps / sizeof binOps[0])], {pick(), pick()});
            pool.push_back(id);
        }
        // compiled at the host shape, or declined (register pressure / too many shared values)
        std::string why;
        if (!fj::compile(e.nodes, e.numInputs, host, &why)) { ++declined; continue; }
        ++compiled;
        checkAll(e, in, "random DAG");
    }
    assert(compiled > 250);
    std::printf("[fusion-jit] %d random DAGs: native == evaluator at every shape (%d declined)\n", compiled, declined);

    // 3. the output may alias a contiguous input (the evaluator's in-place regions)
    {
        Expr e; e.n = 4096;
        const int p = e.input(false), q = e.input(false);
        e.op(HloOp::Multiply, {e.op(HloOp::Tanh, {e.op(HloOp::Add, {p, q})}), p});
        std::vector<float> a((size_t)e.n), b((size_t)e.n);
        for (size_t i = 0; i < a.size(); ++i) { a[i] = nd(rng); b[i] = nd(rng); }
        e.m.setRoot(e.hloOf.back());
        const Literal ref = e.m.evaluateUnfused({Literal::make(Shape{{e.n}}, a), Literal::make(Shape{{e.n}}, b)});
        auto k = fj::compile(e.nodes, e.numInputs, host);
        assert(k);
        const float* in[2] = {a.data(), b.data()};
        k->run(in, a.data(), e.n);   // out == input 0
        for (size_t i = 0; i < a.size(); ++i) assert(sameBits(a[i], ref.data[i]));
        std::printf("[fusion-jit] output aliasing an input: correct\n");
    }

    // 4. an expression beyond the six vector registers is declined, and a region holding
    //    it is still evaluated correctly (the block program)
    {
        Expr e; e.n = 8;
        std::vector<int> leaves;
        for (int k = 0; k < 8; ++k) leaves.push_back(e.input(false));
        // a balanced tree of Selects needs more registers than there are
        int top = e.op(HloOp::Select, {e.op(HloOp::Select, {leaves[0], leaves[1], leaves[2]}),
                                       e.op(HloOp::Select, {leaves[3], leaves[4], leaves[5]}),
                                       e.op(HloOp::Select, {leaves[6], leaves[7],
                                                            e.op(HloOp::Select, {leaves[0], leaves[2], leaves[4]})})});
        (void)top;
        std::string why;
        assert(!fj::compile(e.nodes, e.numInputs, host, &why));
        assert(why.find("register") != std::string::npos);
        // the same expression as a large fused region
        HloModule m;
        const int64_t n = 100000;
        const Shape sh{{n}};
        std::vector<int> ps;
        std::vector<Literal> params;
        for (int k = 0; k < 8; ++k) {
            ps.push_back(m.parameter(k, sh));
            std::vector<float> v((size_t)n);
            for (auto& f : v) f = (rng() % 3 == 0) ? 0.0f : nd(rng);
            params.push_back(Literal::make(sh, v));
        }
        m.select(m.select(ps[0], ps[1], ps[2]), m.select(ps[3], ps[4], ps[5]),
                 m.select(ps[6], ps[7], m.select(ps[0], ps[2], ps[4])));
        const Literal f = m.evaluate(params), u = m.evaluateUnfused(params);
        for (int64_t i = 0; i < n; ++i) assert(sameBits(f.data[(size_t)i], u.data[(size_t)i]));
        std::printf("[fusion-jit] register pressure: declined (%s); the region is still exact\n", why.c_str());
    }

    // 5. the evaluator's regions use native code (arithmetic graph, sizes off the lane
    //    multiple, a GEMM epilogue, a Reduce consumer): fused == materialized
    {
        int checked = 0;
        const uint64_t before = fj::regionsRun();
        for (int64_t n : {2048, 2049, 4103, 65536 + 5, 1000003}) {
            HloModule m;
            const Shape sh{{n}};
            const int a = m.parameter(0, sh), b = m.parameter(1, sh);
            const int k = m.broadcast(m.constant(Literal::scalar(0.5f)), sh, {});
            const int h = m.binary(HloOp::Add, m.binary(HloOp::Multiply, a, b), k);
            const int r = m.binary(HloOp::Maximum, m.binary(HloOp::Multiply, h, h), m.unary(HloOp::Negate, h));
            m.binary(HloOp::Divide, m.unary(HloOp::Floor, r), m.binary(HloOp::Add, m.unary(HloOp::Abs, a), k));
            std::vector<float> av((size_t)n), bv((size_t)n);
            for (int64_t i = 0; i < n; ++i) { av[(size_t)i] = nd(rng); bv[(size_t)i] = (i % 11 == 0) ? specials[i % NS] : nd(rng); }
            const std::vector<Literal> p = {Literal::make(sh, av), Literal::make(sh, bv)};
            const Literal f = m.evaluate(p), u = m.evaluateUnfused(p);
            for (int64_t i = 0; i < n; ++i) assert(sameBits(f.data[(size_t)i], u.data[(size_t)i]));
            ++checked;
        }
        {   // elementwise subtrees under layout maps (each its own native group over a
            // gathered index set) feeding a root group: transpose, broadcast of a computed
            // row, a strided slice and a reverse, at a size off the lane multiple
            const int64_t R = 67, C = 45;
            HloModule m;
            const Shape sq{{R, C}}, tq{{C, R}};
            const int a = m.parameter(0, tq), b = m.parameter(1, tq), r = m.parameter(2, Shape{{C}});
            const int big = m.parameter(3, Shape{{2 * R, C}});
            const int t = m.transpose(m.unary(HloOp::Tanh, m.binary(HloOp::Add, m.binary(HloOp::Multiply, a, b), a)), {1, 0});
            const int row = m.broadcast(m.unary(HloOp::Exp, m.binary(HloOp::Multiply, r, r)), sq, {1});
            const int sl = m.slice(m.unary(HloOp::Log, m.unary(HloOp::Abs, big)), {1, 0}, {2 * R, C}, {2, 1}, sq);
            const int rv = m.reverse(m.unary(HloOp::Logistic, m.transpose(b, {1, 0})), {0, 1});
            m.binary(HloOp::Add, m.binary(HloOp::Multiply, t, row), m.binary(HloOp::Subtract, sl, rv));
            auto fill = [&](const Shape& sh) { std::vector<float> v((size_t)sh.numel()); for (auto& f : v) f = nd(rng); return Literal::make(sh, v); };
            const std::vector<Literal> p = {fill(tq), fill(tq), fill(Shape{{C}}), fill(Shape{{2 * R, C}})};
            const Literal f = m.evaluate(p), u = m.evaluateUnfused(p);
            for (size_t i = 0; i < f.data.size(); ++i) assert(sameBits(f.data[i], u.data[i]));
            ++checked;
        }
        {   // GEMM + bias + relu epilogue (in place on the GEMM output), then a row Reduce
            const int64_t R = 96, K = 40, C = 136;
            HloModule m;
            const int x = m.parameter(0, Shape{{R, K}}), w = m.parameter(1, Shape{{K, C}}), bias = m.parameter(2, Shape{{C}});
            const int h = m.binary(HloOp::Add, m.dot(x, w), m.broadcast(bias, Shape{{R, C}}, {1}));
            const int act = m.binary(HloOp::Maximum, h, m.broadcast(m.constant(Literal::scalar(0.0f)), Shape{{R, C}}, {}));
            m.reduce(m.binary(HloOp::Multiply, act, act), {1}, "sum", 0.0f);
            auto fill = [&](const Shape& s) { std::vector<float> v((size_t)s.numel()); for (auto& f : v) f = nd(rng); return Literal::make(s, v); };
            const std::vector<Literal> p = {fill(Shape{{R, K}}), fill(Shape{{K, C}}), fill(Shape{{C}})};
            const Literal f = m.evaluate(p), u = m.evaluateUnfused(p);
            assert(f.data.size() == (size_t)R);
            for (size_t i = 0; i < f.data.size(); ++i) assert(sameBits(f.data[i], u.data[i]));
            ++checked;
        }
        // each graph's region ran natively (the 96x136 epilogue region included)
        assert(fj::regionsRun() >= before + (uint64_t)checked);
        std::printf("[fusion-jit] %d evaluator graphs with native regions: fused == materialized\n", checked);
    }

    // 6. regions that transpose their innermost dimension run in 2-D tiles: edge tiles
    //    (rows and columns off the tile and lane multiples), tiles across a batch
    //    boundary (rank 3), a root that is itself the transpose (no root group), and
    //    a GEMM output donated as the tiled region's output
    {
        const uint64_t before = fj::tiledRegionsRun();
        int checked = 0;
        auto fill = [&](const Shape& s) { std::vector<float> v((size_t)s.numel()); for (auto& f : v) f = nd(rng); return Literal::make(s, v); };
        auto same = [&](HloModule& m, const std::vector<Literal>& p) {
            const Literal f = m.evaluate(p), u = m.evaluateUnfused(p);
            assert(f.data.size() == u.data.size());
            for (size_t i = 0; i < f.data.size(); ++i) assert(sameBits(f.data[i], u.data[i]));
            ++checked;
        };
        for (const auto& rc : std::vector<std::pair<int64_t, int64_t>>{{37, 100}, {64, 64}, {129, 260}, {1024, 70}}) {
            const int64_t R = rc.first, C = rc.second;
            HloModule m;
            const Shape tq{{C, R}}, sq{{R, C}};
            const int a = m.parameter(0, tq), b = m.parameter(1, tq), d = m.parameter(2, sq);
            const int t = m.transpose(m.unary(HloOp::Tanh, m.binary(HloOp::Add, m.binary(HloOp::Multiply, a, b), a)), {1, 0});
            m.binary(HloOp::Multiply, m.binary(HloOp::Add, t, m.transpose(b, {1, 0})), m.unary(HloOp::Exp, d));
            same(m, {fill(tq), fill(tq), fill(sq)});
        }
        {   // rank 3: [3, 70, 37] -> [3, 37, 70]; 111 rows, bands straddle the batches
            HloModule m;
            const Shape in{{3, 70, 37}}, out{{3, 37, 70}};
            const int a = m.parameter(0, in), d = m.parameter(1, out);
            m.binary(HloOp::Subtract, m.transpose(m.unary(HloOp::Logistic, a), {0, 2, 1}), d);
            same(m, {fill(in), fill(out)});
        }
        {   // the root is the transpose of a computed value
            HloModule m;
            const Shape in{{90, 75}};
            const int a = m.parameter(0, in), b = m.parameter(1, in);
            m.transpose(m.unary(HloOp::Log, m.binary(HloOp::Add, m.unary(HloOp::Abs, a), b)), {1, 0});
            same(m, {fill(in), fill(in)});
        }
        {   // GEMM output (dies here) donated: dot(x, w) + transpose(tanh(a))
            const int64_t R = 72, K = 24, C = 96;
            HloModule m;
            const int x = m.parameter(0, Shape{{R, K}}), w = m.parameter(1, Shape{{K, C}}), a = m.parameter(2, Shape{{C, R}});
            m.binary(HloOp::Add, m.dot(x, w), m.transpose(m.unary(HloOp::Tanh, a), {1, 0}));
            same(m, {fill(Shape{{R, K}}), fill(Shape{{K, C}}), fill(Shape{{C, R}})});
        }
        assert(fj::tiledRegionsRun() >= before + (uint64_t)checked);
        std::printf("[fusion-jit] %d transposing regions evaluated in 2-D tiles: fused == materialized\n", checked);
    }
    std::printf("FUSION JIT PASS\n");
    return 0;
}
