// HLO integer arithmetic with explicit integer semantics: Add / Subtract / Multiply /
// Divide / Maximum / Minimum / Negate / Abs / Sign / Compare on exact I32 and I64
// tensors are computed from the integer payload — two's-complement wrap at the type's
// width, truncating division with x / 0 = -1 and MIN / -1 = MIN — not through float32
// (which would round values above 2^24). Results feed integer consumers exactly (a
// DynamicSlice start computed by integer arithmetic), and mixing integer and float
// operands is still rejected.
//
// Tests build in Release (-DNDEBUG); asserts must stay real.
#undef NDEBUG

#include "vgre/xla/hlo.h"
#include "vgre/xla/hlo_serialize.h"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using namespace vgre::xla;

template <typename T>
static int64_t refOp(HloOp op, int64_t x, int64_t y) {
    using U = typename std::make_unsigned<T>::type;
    const T a = (T)x, b = (T)y;
    switch (op) {
        case HloOp::Add: return (T)(U)((U)a + (U)b);
        case HloOp::Subtract: return (T)(U)((U)a - (U)b);
        case HloOp::Multiply: return (T)(U)((U)a * (U)b);
        case HloOp::Divide: return b == 0 ? -1 : (a == std::numeric_limits<T>::min() && b == -1) ? a : a / b;
        case HloOp::Remainder: return b == 0 ? a : (a == std::numeric_limits<T>::min() && b == -1) ? 0 : a % b;
        case HloOp::And: return a & b;
        case HloOp::Or: return a | b;
        case HloOp::Xor: return a ^ b;
        case HloOp::Not: return (T)~a;
        case HloOp::Maximum: return a > b ? a : b;
        case HloOp::Minimum: return a < b ? a : b;
        case HloOp::Negate: return (T)(U)((U)0 - (U)a);
        case HloOp::Abs: return a < 0 ? (T)(U)((U)0 - (U)a) : a;
        default: return (a > 0) - (a < 0);   // Sign
    }
}

template <typename T>
static int run(DType dt) {
    const std::vector<int64_t> vals = {0, 1, -1, 2, -7, 16777217, -16777217, 1000003, 46341, -46341,
                                       (int64_t)std::numeric_limits<T>::max(), (int64_t)std::numeric_limits<T>::min(),
                                       (int64_t)std::numeric_limits<T>::max() - 1, (int64_t)std::numeric_limits<T>::min() + 1};
    std::vector<int64_t> xs, ys;
    for (int64_t x : vals) for (int64_t y : vals) { xs.push_back(x); ys.push_back(y); }
    const int64_t n = (int64_t)xs.size();
    const Shape sh{{n}};
    auto lit = [&](const std::vector<int64_t>& v) {
        if (dt == DType::I32) { std::vector<int32_t> d(v.begin(), v.end()); return Literal::makeI32(sh, d); }
        return Literal::makeI64(sh, v);
    };
    int checked = 0;
    const HloOp bin[] = {HloOp::Add, HloOp::Subtract, HloOp::Multiply, HloOp::Divide, HloOp::Remainder, HloOp::Maximum,
                         HloOp::Minimum, HloOp::And, HloOp::Or, HloOp::Xor};
    for (HloOp op : bin) {
        HloModule m;
        const int a = m.parameter(0, sh, dt), b = m.parameter(1, sh, dt);
        m.binary(op, a, b);
        const Literal out = m.evaluate({lit(xs), lit(ys)});
        assert(out.hasExactIntegerPayload() && out.exactIntegerType() == dt && "integer arithmetic keeps an exact payload");
        for (int64_t i = 0; i < n; ++i) {
            const int64_t want = refOp<T>(op, xs[(size_t)i], ys[(size_t)i]);
            if (out.exactIntegerAt((size_t)i) != want) {
                std::printf("op %d: %lld, %lld -> %lld, want %lld\n", (int)op, (long long)xs[(size_t)i], (long long)ys[(size_t)i],
                            (long long)out.exactIntegerAt((size_t)i), (long long)want);
                assert(false && "integer arithmetic must follow its integer semantics");
            }
            ++checked;
        }
    }
    for (HloOp op : {HloOp::Negate, HloOp::Abs, HloOp::Sign, HloOp::Not}) {
        HloModule m;
        const int a = m.parameter(0, sh, dt);
        m.unary(op, a);
        const Literal out = m.evaluate({lit(xs)});
        for (int64_t i = 0; i < n; ++i) {
            assert(out.exactIntegerAt((size_t)i) == refOp<T>(op, xs[(size_t)i], 0) && "integer unary op");
            ++checked;
        }
    }
    for (const char* dir : {"GT", "GE", "LT", "LE", "EQ", "NE"}) {
        HloModule m;
        const int a = m.parameter(0, sh, dt), b = m.parameter(1, sh, dt);
        m.compare(a, b, dir);
        const Literal out = m.evaluate({lit(xs), lit(ys)});
        for (int64_t i = 0; i < n; ++i) {
            const int64_t x = xs[(size_t)i], y = ys[(size_t)i];
            const std::string d = dir;
            const bool c = d == "GT" ? x > y : d == "GE" ? x >= y : d == "LT" ? x < y : d == "LE" ? x <= y : d == "EQ" ? x == y : x != y;
            assert(out.data[(size_t)i] == (c ? 1.0f : 0.0f) && "integer Compare is exact");
            ++checked;
        }
    }
    // a chain: (x + y) * 3 - y, then compared with a select between the integer branches
    {
        HloModule m;
        const int a = m.parameter(0, sh, dt), b = m.parameter(1, sh, dt);
        const int three = m.constant(dt == DType::I32 ? Literal::makeI32(sh, std::vector<int32_t>((size_t)n, 3))
                                                      : Literal::makeI64(sh, std::vector<int64_t>((size_t)n, 3)));
        const int s = m.binary(HloOp::Subtract, m.binary(HloOp::Multiply, m.binary(HloOp::Add, a, b), three), b);
        m.select(m.compare(s, a, "GT"), s, a);
        const Literal out = m.evaluate({lit(xs), lit(ys)});
        for (int64_t i = 0; i < n; ++i) {
            const int64_t x = xs[(size_t)i], y = ys[(size_t)i];
            const int64_t v = refOp<T>(HloOp::Subtract, refOp<T>(HloOp::Multiply, refOp<T>(HloOp::Add, x, y), 3), y);
            assert(out.exactIntegerAt((size_t)i) == (v > x ? v : x) && "integer chain");
            ++checked;
        }
    }
    std::printf("[int] %s: %d exact results\n", dt == DType::I32 ? "I32" : "I64", checked);
    return checked;
}

int main() {
    run<int32_t>(DType::I32);
    run<int64_t>(DType::I64);

    // an integer result as an index: table[i + j] through DynamicSlice
    {
        HloModule m;
        const int table = m.parameter(0, Shape{{100}});
        const int i = m.parameter(1, Shape{{}}, DType::I32), j = m.parameter(2, Shape{{}}, DType::I32);
        const int start = m.binary(HloOp::Add, i, j);
        m.dynamicSlice(table, {start}, {3}, Shape{{3}});
        std::vector<float> t(100);
        for (int k = 0; k < 100; ++k) t[(size_t)k] = (float)(k * 10);
        const Literal out = m.evaluate({Literal::make(Shape{{100}}, t), Literal::makeI32(Shape{{}}, {40}),
                                        Literal::makeI32(Shape{{}}, {17})});
        assert(out.data.size() == 3 && out.data[0] == 570.0f && out.data[2] == 590.0f && "an integer sum indexes exactly");
        std::printf("[int] DynamicSlice at an integer sum: ok\n");
    }

    // Convert: float -> I32 truncates toward zero and saturates (NaN -> 0); I64 -> I32 wraps;
    // I32 -> float is the value; and the module survives serialization (CVT1 extension)
    {
        HloModule m;
        const int x = m.parameter(0, Shape{{8}});
        const int w = m.parameter(1, Shape{{2}}, DType::I64);
        const int c32 = m.convert(x, DType::I32);
        const int back = m.convert(c32, DType::F32);
        const int wrapped = m.convert(w, DType::I32);
        m.tuple({c32, back, wrapped});
        const std::vector<Literal> in = {Literal::make(Shape{{8}}, {0.55f, -0.55f, 1.99f, -1.99f, 1e10f, -1e10f, NAN, 16777216.0f}),
                                         Literal::makeI64(Shape{{2}}, {(int64_t)1 << 33 | 5, -((int64_t)1 << 40) - 3})};
        for (int pass = 0; pass < 2; ++pass) {
            HloModule mm;
            if (pass == 0) mm = m;
            else { const bool ok = deserialize(serialize(m), mm); assert(ok && "a module with Convert must round-trip"); }
            const std::vector<Literal> r = mm.evaluateMulti(in);
            const int64_t want32[] = {0, 0, 1, -1, 2147483647, -2147483648LL, 0, 16777216};
            for (int i = 0; i < 8; ++i) assert(r[0].exactIntegerAt((size_t)i) == want32[i] && "float -> I32 convert");
            assert(r[1].data[1] == 0.0f && r[1].data[2] == 1.0f && r[1].data[4] == 2147483648.0f && "I32 -> float convert");
            assert(r[2].exactIntegerAt(0) == 5 && r[2].exactIntegerAt(1) == (int64_t)(int32_t)(uint32_t)(uint64_t)(-((int64_t)1 << 40) - 3) &&
                   "I64 -> I32 convert wraps");
        }
        std::printf("[int] Convert (saturating, wrapping, round-tripped through serialization): ok\n");
    }

    // integer Reduce: sum wraps, max / min exact, inits clamped to the type
    {
        HloModule m;
        const int x = m.parameter(0, Shape{{2, 3}}, DType::I32);
        const int s = m.reduce(x, {1}, "sum", 0.0f);
        const int mx = m.reduce(x, {0}, "max", -2147483648.0f);
        const int mn = m.reduce(x, {0, 1}, "min", 2147483647.0f);   // the float init rounds to 2^31: clamped
        m.tuple({s, mx, mn});
        const std::vector<Literal> r = m.evaluateMulti({Literal::makeI32(Shape{{2, 3}}, {2147483647, 1, 16777217, -5, 16777219, 7})});
        assert(r[0].exactIntegerAt(0) == (int64_t)(int32_t)(uint32_t)(2147483647u + 1u + 16777217u) && r[0].exactIntegerAt(1) == 16777221 &&
               "integer sum wraps");
        assert(r[1].exactIntegerAt(0) == 2147483647 && r[1].exactIntegerAt(1) == 16777219 && r[1].exactIntegerAt(2) == 16777217 &&
               "integer max");
        assert(r[2].exactIntegerAt(0) == -5 && "integer min");
        std::printf("[int] Reduce sum / max / min exact: ok\n");
    }

    // While carrying an I32 counter and an I32 accumulator: acc = acc * 3 + k for k < 20
    // (wraps past 2^31), exact; a body that declares the carried integer as float is rejected
    for (int bad = 0; bad < 2; ++bad) {
        const Shape sc{{}};
        auto cond = std::make_shared<HloModule>();
        {
            const int k = cond->parameter(0, sc, DType::I32);
            cond->parameter(1, sc, DType::I32);
            cond->compare(k, cond->constant(Literal::makeI32(sc, {20})), "LT");
        }
        auto body = std::make_shared<HloModule>();
        {
            const int k = body->parameter(0, sc, DType::I32);
            const int acc = body->parameter(1, sc, bad ? DType::F32 : DType::I32);
            const int one = body->constant(Literal::makeI32(sc, {1}));
            const int three = body->constant(Literal::makeI32(sc, {3}));
            const int next = bad ? body->binary(HloOp::Add, acc, acc)
                                 : body->binary(HloOp::Add, body->binary(HloOp::Multiply, acc, three), k);
            body->tuple({body->binary(HloOp::Add, k, one), next});
        }
        HloModule m;
        const int k0 = m.parameter(0, sc, DType::I32), a0 = m.parameter(1, sc, DType::I32);
        const int w = m.whileOp({k0, a0}, cond, body, sc);
        m.getTupleElement(w, 1, sc);
        std::string err;
        if (bad) {
            assert(!m.validate(err) && err.find("changes between exact integer and float") != std::string::npos &&
                   "a carried integer declared float in the body must be rejected");
            std::printf("[int] While with an inconsistent carried type rejected: %s\n", err.c_str());
            continue;
        }
        assert(m.validate(err) && "an integer-carrying While must validate");
        const Literal r = m.evaluate({Literal::makeI32(sc, {0}), Literal::makeI32(sc, {16777217})});
        uint32_t acc = 16777217u;
        for (uint32_t k = 0; k < 20; ++k) acc = acc * 3u + k;
        assert(r.hasExactIntegerPayload() && r.exactIntegerAt(0) == (int64_t)(int32_t)acc && "While carries exact integers");
        std::printf("[int] While with an I32 counter and accumulator: exact (%d)\n", (int)(int32_t)acc);
    }

    // integer + float is still rejected (no silent float rounding of an integer)
    {
        HloModule m;
        const int a = m.parameter(0, Shape{{4}}, DType::I32), b = m.parameter(1, Shape{{4}});
        m.binary(HloOp::Add, a, b);
        std::string err;
        bool threw = false;
        try {
            m.evaluate({Literal::makeI32(Shape{{4}}, {1, 2, 3, 4}), Literal::make(Shape{{4}}, {1, 2, 3, 4})});
        } catch (const std::exception& e) { threw = true; err = e.what(); }
        assert(threw && "integer + float must be rejected");
        std::printf("[int] integer + float rejected: %s\n", err.c_str());
    }
    std::printf("HLO INTEGER ARITHMETIC PASS\n");
    return 0;
}
