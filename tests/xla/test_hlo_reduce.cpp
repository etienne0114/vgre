// HLO Reduce: every rank 1–4 shape, every subset of reduced dimensions and every
// reduce kind gives exactly (bit for bit) what an independent row-major loop gives —
// each output accumulates its inputs in row-major order from init_value — including
// NaN / ±inf / -0 inputs (a NaN result may carry either sign: when two NaNs meet,
// which survives depends on operand order, which C leaves to the compiler); plus a timing of a [1024, 4096] row sum (printed).
//
// Tests build in Release (-DNDEBUG); asserts must stay real.
#undef NDEBUG

#include "vgre/xla/hlo.h"

#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace vgre::xla;

// The reference: walk the input row-major, accumulate into the output element its
// kept coordinates name.
static std::vector<float> reference(const std::vector<int64_t>& dims, const std::vector<float>& x,
                                    const std::vector<int64_t>& red, const std::string& kind, float init) {
    const int r = (int)dims.size();
    std::vector<bool> isRed((size_t)r, false);
    for (int64_t d : red) isRed[(size_t)d] = true;
    std::vector<int64_t> keepDims;
    for (int d = 0; d < r; ++d) if (!isRed[(size_t)d]) keepDims.push_back(dims[(size_t)d]);
    int64_t outN = 1;
    for (int64_t d : keepDims) outN *= d;
    std::vector<float> out((size_t)outN, init);
    std::vector<int64_t> c((size_t)r, 0);
    for (size_t i = 0; i < x.size(); ++i) {
        int64_t o = 0;
        for (int d = 0; d < r; ++d) if (!isRed[(size_t)d]) o = o * dims[(size_t)d] + c[(size_t)d];
        float& acc = out[(size_t)o];
        const float v = x[i];
        if (kind == "sum") acc += v;
        else if (kind == "prod") acc *= v;
        else if (kind == "max") acc = acc > v ? acc : v;
        else acc = acc < v ? acc : v;
        for (int d = r - 1; d >= 0; --d) { if (++c[(size_t)d] < dims[(size_t)d]) break; c[(size_t)d] = 0; }
    }
    return out;
}

int main() {
    std::mt19937 rng(77);
    std::uniform_int_distribution<int> dimD(1, 6);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const char* kinds[] = {"sum", "prod", "max", "min"};
    const float inits[] = {0.0f, 1.0f, -1e30f, 1e30f};
    const float specials[] = {NAN, INFINITY, -INFINITY, -0.0f, 0.0f};
    int cases = 0;
    for (int rank = 1; rank <= 4; ++rank)
        for (int trial = 0; trial < 12; ++trial) {
            std::vector<int64_t> dims((size_t)rank);
            for (auto& d : dims) d = dimD(rng);
            int64_t n = 1;
            for (int64_t d : dims) n *= d;
            std::vector<float> x((size_t)n);
            for (size_t i = 0; i < x.size(); ++i) x[i] = (trial % 3 == 0 && i % 7 == 3) ? specials[i % 5] : nd(rng);
            for (int mask = 1; mask < (1 << rank); ++mask) {
                std::vector<int64_t> red;
                for (int d = 0; d < rank; ++d) if (mask & (1 << d)) red.push_back(d);
                for (int kk = 0; kk < 4; ++kk) {
                    HloModule m;
                    const int p = m.parameter(0, Shape{dims});
                    m.reduce(p, red, kinds[kk], inits[kk]);
                    const Literal got = m.evaluate({Literal::make(Shape{dims}, x)});
                    const std::vector<float> want = reference(dims, x, red, kinds[kk], inits[kk]);
                    bool same = got.data.size() == want.size();
                    for (size_t q = 0; same && q < want.size(); ++q)   // bitwise; two NaNs may differ in sign/payload
                        same = std::memcmp(&got.data[q], &want[q], 4) == 0 || (std::isnan(got.data[q]) && std::isnan(want[q]));
                    if (!same) {
                        std::fprintf(stderr, "reduce %s rank %d mask %d dims", kinds[kk], rank, mask); for (auto d : dims) std::fprintf(stderr, " %lld", (long long)d); for (size_t q = 0; q < want.size() && q < got.data.size(); ++q) if (std::memcmp(&got.data[q], &want[q], 4)) { std::fprintf(stderr, " out %zu: got %g want %g", q, got.data[q], want[q]); break; } std::fprintf(stderr, " (sizes %zu %zu)\n", got.data.size(), want.size());
                        assert(false && "Reduce must equal the row-major reference bit for bit");
                    }
                    ++cases;
                }
            }
        }
    // large shapes: the parallel path (outer index ranges on the thread pool)
    for (const std::vector<int64_t>& dims : {std::vector<int64_t>{300, 257}, std::vector<int64_t>{64, 3, 517},
                                              std::vector<int64_t>{1000, 70}}) {
        int64_t n = 1;
        for (int64_t d : dims) n *= d;
        std::vector<float> x((size_t)n);
        for (size_t i = 0; i < x.size(); ++i) x[i] = (i % 9 == 4) ? specials[i % 5] : nd(rng);
        for (int mask = 1; mask < (1 << dims.size()); ++mask)
            for (int kk = 0; kk < 4; ++kk) {
                std::vector<int64_t> red;
                for (size_t d = 0; d < dims.size(); ++d) if (mask & (1 << d)) red.push_back((int64_t)d);
                HloModule m;
                const int p = m.parameter(0, Shape{dims});
                m.reduce(p, red, kinds[kk], inits[kk]);
                const Literal got = m.evaluate({Literal::make(Shape{dims}, x)});
                const std::vector<float> want = reference(dims, x, red, kinds[kk], inits[kk]);
                bool same = got.data.size() == want.size();
                for (size_t q = 0; same && q < want.size(); ++q)
                    same = std::memcmp(&got.data[q], &want[q], 4) == 0 || (std::isnan(got.data[q]) && std::isnan(want[q]));
                assert(same && "Reduce (parallel path) must equal the row-major reference");
                ++cases;
            }
    }
    std::printf("[reduce] %d cases bit-identical to the row-major reference\n", cases);

    {   // timing (printed, not asserted): [1024, 4096] summed over axis 1, then axis 0
        const std::vector<int64_t> dims = {1024, 4096};
        std::vector<float> x((size_t)1024 * 4096);
        for (auto& v : x) v = nd(rng);
        for (int64_t axis : {1, 0}) {
            HloModule m;
            const int p = m.parameter(0, Shape{dims});
            m.reduce(p, {axis}, "sum", 0.0f);
            const Literal in = Literal::make(Shape{dims}, x);
            double best = 1e30;
            for (int r = 0; r < 3; ++r) {
                const auto t0 = std::chrono::steady_clock::now();
                const Literal out = m.evaluate({in});
                best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
                assert(!out.data.empty());
            }
            std::printf("[reduce] sum over axis %lld of [1024, 4096]: %.2f ms\n", (long long)axis, best * 1e3);
        }
    }
    std::printf("HLO REDUCE PASS\n");
    return 0;
}
