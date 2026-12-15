// HloModule::evaluate(std::vector<Literal>&&) takes the parameters over: an f32
// parameter's buffer becomes its Parameter value (no copy), and results equal the
// copying evaluate() bit for bit — a parameter read twice, an index read by two
// Parameter instructions (copied, not moved), bf16 and exact-integer parameters
// (converted as before), a While loop's carried state, and an in-place region whose
// output is the caller's own buffer.
//
// Tests build in Release (-DNDEBUG); asserts must stay real.
#undef NDEBUG

#include "vgre/xla/hlo.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <vector>

using namespace vgre::xla;

namespace {

bool same(const Literal& a, const Literal& b) {
    return a.shape == b.shape && a.data.size() == b.data.size() &&
           (a.data.empty() || std::memcmp(a.data.data(), b.data.data(), a.data.size() * sizeof(float)) == 0);
}

Literal randomLiteral(const Shape& s, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> v((size_t)s.numel());
    for (auto& f : v) f = nd(rng);
    return Literal::make(s, v);
}

}  // namespace

int main() {
    std::mt19937 rng(11);
    const Shape sh{{300, 400}};

    {   // the root is a parameter: the result is the caller's buffer
        HloModule m;
        m.parameter(0, sh);
        std::vector<Literal> p = {randomLiteral(sh, rng)};
        const Literal ref = m.evaluate(p);
        const float* buffer = p[0].data.data();
        const Literal r = m.evaluate(std::move(p));
        assert(same(r, ref) && r.data.data() == buffer);
    }
    {   // a lone large elementwise op writes in place into its dying input: the output
        // is the caller's buffer, no copy anywhere
        HloModule m;
        m.unary(HloOp::Tanh, m.parameter(0, sh));
        std::vector<Literal> p = {randomLiteral(sh, rng)};
        const Literal ref = m.evaluateUnfused(p);
        const float* buffer = p[0].data.data();
        const Literal r = m.evaluate(std::move(p));
        assert(same(r, ref) && r.data.data() == buffer);
    }
    {   // a parameter read by several nodes, a second Parameter instruction on the same
        // index (that one is copied), a bf16 parameter (converted), the result a region
        HloModule m;
        const int a = m.parameter(0, sh), a2 = m.parameter(0, sh), b = m.parameter(1, sh), c = m.parameter(2, sh);
        const int h = m.binary(HloOp::Multiply, m.binary(HloOp::Add, a, b), a);
        m.binary(HloOp::Subtract, m.binary(HloOp::Maximum, h, a2), c);
        Literal bf = randomLiteral(sh, rng);
        const Literal half = bf.toBF16();
        std::vector<Literal> p = {randomLiteral(sh, rng), randomLiteral(sh, rng), half};
        const Literal ref = m.evaluateUnfused(p), refFused = m.evaluate(p);
        const Literal r = m.evaluate(std::move(p));
        assert(same(r, ref) && same(r, refFused));
    }
    {   // exact integer parameters keep their payload (converted, not moved)
        HloModule m;
        const Shape si{{1000}};
        const int x = m.parameter(0, si, DType::I32), y = m.parameter(1, si, DType::I32);
        m.binary(HloOp::Add, x, y);
        std::vector<int32_t> xi(1000), yi(1000);
        for (int i = 0; i < 1000; ++i) { xi[(size_t)i] = 2000000000 - i; yi[(size_t)i] = 7 * i; }
        std::vector<Literal> p = {Literal::makeInteger(DType::I32, si, std::vector<int64_t>(xi.begin(), xi.end())),
                                  Literal::makeInteger(DType::I32, si, std::vector<int64_t>(yi.begin(), yi.end()))};
        const Literal ref = m.evaluate(p);
        const Literal r = m.evaluate(std::move(p));
        assert(same(r, ref) && r.hasExactIntegerPayload());
        for (size_t i = 0; i < 1000; ++i) assert(r.exactIntegerAt(i) == ref.exactIntegerAt(i));
    }
    {   // a While loop: its carried state is handed to each body evaluation
        auto cond = std::make_shared<HloModule>();
        {
            const int i = cond->parameter(0, Shape{}), acc = cond->parameter(1, sh);
            (void)acc;
            cond->compare(i, cond->constant(Literal::scalar(5.0f)), "LT");
        }
        auto body = std::make_shared<HloModule>();
        {
            const int i = body->parameter(0, Shape{}), acc = body->parameter(1, sh);
            const int next = body->binary(HloOp::Add, i, body->constant(Literal::scalar(1.0f)));
            const int k = body->broadcast(body->constant(Literal::scalar(0.5f)), sh, {});
            body->tuple({next, body->binary(HloOp::Add, body->binary(HloOp::Multiply, acc, k), acc)});
        }
        HloModule m;
        const int i0 = m.parameter(0, Shape{}), x = m.parameter(1, sh);
        m.whileOp({i0, x}, cond, body, sh);
        std::vector<Literal> p = {Literal::scalar(0.0f), randomLiteral(sh, rng)};
        const std::vector<Literal> ref = m.evaluateMulti(p);
        const std::vector<Literal> r = m.evaluateMulti(std::move(p));
        assert(ref.size() == 2 && r.size() == 2 && r[0].data[0] == 5.0f);
        for (size_t k = 0; k < r.size(); ++k) assert(same(r[k], ref[k]));
    }
    std::printf("HLO PARAM TAKEOVER PASS\n");
    return 0;
}
