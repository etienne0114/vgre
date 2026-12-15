// Fused elementwise regions (block evaluation included) give the values materialized
// evaluation gives: random DAGs of every elementwise op the block path handles —
// binary ops, Compare, Select and the unary functions — over parameters of the root's
// shape and broadcast scalars (regions with a Broadcast take the per-element path), with NaN / ±inf / -0 / subnormal inputs, at sizes that
// cross the 256-element blocks and the parallel chunks. Bitwise, except that a NaN may
// carry either sign/payload (when two NaNs meet, which one survives depends on operand
// order, which C leaves to the compiler).
//
// Tests build in Release (-DNDEBUG); asserts must stay real.
#undef NDEBUG

#include "vgre/xla/hlo.h"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace vgre::xla;

int main() {
    std::mt19937 rng(4242);
    std::normal_distribution<float> nd(0.0f, 2.0f);
    const HloOp binOps[] = {HloOp::Add, HloOp::Subtract, HloOp::Multiply, HloOp::Divide, HloOp::Maximum,
                            HloOp::Minimum, HloOp::Power, HloOp::And, HloOp::Or, HloOp::Xor, HloOp::Remainder};
    const HloOp unOps[] = {HloOp::Negate, HloOp::Exp, HloOp::Log, HloOp::Tanh, HloOp::Abs, HloOp::Rsqrt,
                           HloOp::Sqrt, HloOp::Sign, HloOp::Floor, HloOp::Ceil, HloOp::Logistic, HloOp::Not,
                           HloOp::IsFinite, HloOp::RoundNearestEven, HloOp::RoundNearestAfz, HloOp::Erf,
                           HloOp::Erfc, HloOp::Cos, HloOp::Sin};
    const char* dirs[] = {"GT", "GE", "LT", "LE", "EQ", "NE"};
    const float specials[] = {NAN, INFINITY, -INFINITY, -0.0f, 0.0f, 1e-40f, 2.5f, -2.5f};
    const int64_t sizes[] = {1, 7, 255, 256, 257, 3000, 100003};
    int graphs = 0;
    for (int64_t n : sizes)
        for (int trial = 0; trial < 25; ++trial) {
            HloModule m;
            const Shape sh{{n}};
            std::vector<int> pool;
            const int np = 1 + (int)(rng() % 3);
            std::vector<Literal> params;
            for (int p = 0; p < np; ++p) {
                pool.push_back(m.parameter(p, sh));
                std::vector<float> d((size_t)n);
                for (size_t i = 0; i < d.size(); ++i) d[i] = (i % 5 == 2) ? specials[(i / 5 + p) % 8] : nd(rng);
                params.push_back(Literal::make(sh, d));
            }
            auto scalarConst = [&]() {   // a broadcast scalar (its region takes the per-element path)
                return m.broadcast(m.constant(Literal::scalar(nd(rng))), sh, {});
            };
            const int nodes = 2 + (int)(rng() % 10);
            int last = pool.back();
            for (int k = 0; k < nodes; ++k) {
                // mostly a chain on the previous node (single use, so the region fuses)
                const int a = (rng() % 4 != 0) ? last : pool[rng() % pool.size()];
                const int b = (rng() % 4 == 0) ? scalarConst() : pool[rng() % pool.size()];
                switch (rng() % 4) {
                    case 0: last = m.binary(binOps[rng() % 11], a, b); break;
                    case 1: last = m.unary(unOps[rng() % 19], a); break;
                    case 2: last = m.compare(a, b, dirs[rng() % 6]); break;
                    default: last = m.select(m.compare(a, b, dirs[rng() % 6]), pool[rng() % pool.size()], a); break;
                }
                if (rng() % 3 == 0) pool.push_back(last);   // (only some nodes are reused)
            }
            std::string err;
            if (!m.validate(err)) { std::printf("invalid graph: %s\n", err.c_str()); assert(false && "the generated graph must validate"); }
            const Literal fused = m.evaluate(params);
            const Literal mat = m.evaluateUnfused(params);
            assert(fused.data.size() == mat.data.size());
            for (size_t i = 0; i < fused.data.size(); ++i) {
                const bool same = std::memcmp(&fused.data[i], &mat.data[i], 4) == 0 ||
                                  (std::isnan(fused.data[i]) && std::isnan(mat.data[i]));
                if (!same) {
                    std::fprintf(stderr, "n=%lld trial=%d i=%zu: fused %g materialized %g\n", (long long)n, trial, i,
                                 fused.data[i], mat.data[i]);
                    assert(false && "fused evaluation must equal materialized evaluation");
                }
            }
            ++graphs;
        }
    std::printf("[fusion] %d random elementwise graphs: fused == materialized\n", graphs);

    // 2-D regions whose layout nodes read materialized values: a bias row / column
    // broadcast, a transposed, a sliced and a reversed parameter feeding elementwise chains.
    int graphs2 = 0;
    const int64_t rcs[][2] = {{1, 1}, {3, 5}, {17, 300}, {64, 64}, {129, 257}};
    for (const auto& rc : rcs)
        for (int trial = 0; trial < 20; ++trial) {
            const int64_t R = rc[0], C = rc[1];
            const Shape sh{{R, C}};
            HloModule m;
            std::vector<Literal> params;
            auto param = [&](const Shape& s) {
                std::vector<float> d((size_t)s.numel());
                for (size_t i = 0; i < d.size(); ++i) d[i] = (i % 7 == 4) ? specials[i % 8] : nd(rng);
                params.push_back(Literal::make(s, d));
                return m.parameter((int)params.size() - 1, s);
            };
            const int x = param(sh);
            const int row = param(Shape{{C}});
            const int col = param(Shape{{R}});
            const int tr = param(Shape{{C, R}});
            const int big = param(Shape{{R + 2, C + 3}});
            std::vector<int> pool = {x, m.broadcast(row, sh, {1}), m.broadcast(col, sh, {0}), m.transpose(tr, {1, 0}),
                                     m.slice(big, {1, 2}, {R + 1, C + 2}, {1, 1}, sh)};
            int last = pool[rng() % pool.size()];
            const int nodes = 2 + (int)(rng() % 8);
            for (int k = 0; k < nodes; ++k) {
                const int b = pool[rng() % pool.size()];
                switch (rng() % 4) {
                    case 0: last = m.binary(binOps[rng() % 11], last, b); break;
                    case 1: last = m.unary(unOps[rng() % 19], last); break;
                    case 2: last = m.compare(last, b, dirs[rng() % 6]); break;
                    default: last = m.select(m.compare(last, b, dirs[rng() % 6]), b, last); break;
                }
            }
            std::string err;
            if (!m.validate(err)) { std::printf("invalid graph: %s\n", err.c_str()); assert(false && "the generated graph must validate"); }
            const Literal fused = m.evaluate(params);
            const Literal mat = m.evaluateUnfused(params);
            assert(fused.data.size() == mat.data.size());
            for (size_t i = 0; i < fused.data.size(); ++i) {
                const bool same = std::memcmp(&fused.data[i], &mat.data[i], 4) == 0 ||
                                  (std::isnan(fused.data[i]) && std::isnan(mat.data[i]));
                if (!same) {
                    std::fprintf(stderr, "2-D %lldx%lld trial=%d i=%zu: fused %g materialized %g\n", (long long)R, (long long)C,
                                 trial, i, fused.data[i], mat.data[i]);
                    assert(false && "fused evaluation must equal materialized evaluation (layout inputs)");
                }
            }
            ++graphs2;
        }
    std::printf("[fusion] %d 2-D graphs with broadcast / transposed / sliced inputs: fused == materialized\n", graphs2);

    // A fused region consumed only by a Reduce is reduced as it is evaluated (never
    // materialized): every subset of reduced dimensions, every kind, 2-D and 3-D shapes
    // (a large outermost dimension takes the parallel path) — same values as reducing the
    // materialized region.
    int graphs3 = 0;
    const std::vector<std::vector<int64_t>> rshapes = {{1, 1}, {5, 7}, {300, 129}, {2, 3, 4}, {64, 3, 257}};
    const char* kinds[] = {"sum", "prod", "max", "min"};
    const float inits[] = {0.0f, 1.0f, -1e30f, 1e30f};
    for (const auto& dims : rshapes)
        for (int mask = 1; mask < (1 << dims.size()); ++mask)
            for (int kk = 0; kk < 4; ++kk) {
                const Shape sh{dims};
                HloModule m;
                std::vector<Literal> params;
                std::vector<int> ps;
                for (int p = 0; p < 2; ++p) {
                    std::vector<float> d((size_t)sh.numel());
                    for (size_t i = 0; i < d.size(); ++i)
                        d[i] = (i % 11 == 5) ? specials[(i + p) % 8] : nd(rng) * (kk == 1 ? 0.05f : 1.0f) + (kk == 1 ? 1.0f : 0.0f);
                    params.push_back(Literal::make(sh, d));
                    ps.push_back(m.parameter(p, sh));
                }
                int last = m.binary(HloOp::Subtract, ps[0], ps[1]);
                last = m.unary(kk == 1 ? HloOp::Abs : HloOp::Exp, last);
                if (rng() & 1) last = m.binary(HloOp::Multiply, last, ps[0]);
                if (rng() & 1) last = m.select(m.compare(last, ps[1], "GT"), last, ps[1]);
                std::vector<int64_t> red;
                for (size_t d = 0; d < dims.size(); ++d) if (mask & (1 << d)) red.push_back((int64_t)d);
                m.reduce(last, red, kinds[kk], inits[kk]);
                const Literal fused = m.evaluate(params);
                const Literal mat = m.evaluateUnfused(params);
                assert(fused.data.size() == mat.data.size());
                for (size_t i = 0; i < fused.data.size(); ++i) {
                    const bool same = std::memcmp(&fused.data[i], &mat.data[i], 4) == 0 ||
                                      (std::isnan(fused.data[i]) && std::isnan(mat.data[i]));
                    if (!same) {
                        std::fprintf(stderr, "reduce-fused %s mask %d rank %zu i=%zu: fused %g materialized %g\n", kinds[kk], mask,
                                     dims.size(), i, fused.data[i], mat.data[i]);
                        assert(false && "a Reduce of a fused region must equal reducing the materialized region");
                    }
                }
                ++graphs3;
            }
    std::printf("[fusion] %d Reduce-of-fused-region graphs: fused == materialized\n", graphs3);
    std::printf("HLO ELEMENTWISE FUZZ PASS\n");
    return 0;
}
