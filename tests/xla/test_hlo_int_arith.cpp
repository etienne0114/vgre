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
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <memory>
#include <stdexcept>
#include <cstring>
#include <string>
#include <type_traits>
#include <vector>

using namespace vgre::xla;

template <typename T>
static int64_t refOp(HloOp op, int64_t x, int64_t y) {
    using U = typename std::make_unsigned<T>::type;
    using S = typename std::make_signed<T>::type;
    constexpr bool sg = std::is_signed<T>::value;
    constexpr unsigned w = sizeof(T) * 8;
    const T a = (T)x, b = (T)y;
    const bool minNeg1 = sg && a == std::numeric_limits<T>::min() && (S)b == -1;
    T r;
    switch (op) {
        case HloOp::Add: r = (T)(U)((U)a + (U)b); break;
        case HloOp::Subtract: r = (T)(U)((U)a - (U)b); break;
        case HloOp::Multiply: r = (T)(U)((U)a * (U)b); break;
        case HloOp::Divide: r = b == 0 ? (T)(U)~(U)0 : minNeg1 ? a : (T)(a / b); break;
        case HloOp::Remainder: r = b == 0 ? a : minNeg1 ? (T)0 : (T)(a % b); break;
        case HloOp::And: r = a & b; break;
        case HloOp::Or: r = a | b; break;
        case HloOp::Xor: r = a ^ b; break;
        case HloOp::Not: r = (T)~a; break;
        case HloOp::Maximum: r = a > b ? a : b; break;
        case HloOp::Minimum: r = a < b ? a : b; break;
        case HloOp::Negate: r = (T)(U)((U)0 - (U)a); break;
        case HloOp::Abs: r = (sg && a < (T)0) ? (T)(U)((U)0 - (U)a) : a; break;
        case HloOp::ShiftLeft: r = (U)b >= w ? (T)0 : (T)(U)((U)a << (U)b); break;
        case HloOp::ShiftRightLogical: r = (U)b >= w ? (T)0 : (T)(U)((U)a >> (U)b); break;
        case HloOp::ShiftRightArithmetic: r = (T)(U)(S)((U)b >= w ? ((S)a < 0 ? -1 : 0) : (S)a >> (U)b); break;
        default: r = (T)((a > (T)0) - (sg && a < (T)0)); break;   // Sign
    }
    return (int64_t)r;   // the payload: the value (I32 / I64 / U32), the bit pattern (U64)
}

static const char* typeName(DType dt) {
    switch (dt) {
        case DType::I32: return "I32"; case DType::I64: return "I64"; case DType::U32: return "U32";
        case DType::U64: return "U64"; case DType::I8: return "I8"; case DType::U8: return "U8";
        case DType::I16: return "I16"; default: return "U16";
    }
}

template <typename T>
static int run(DType dt) {
    const std::vector<int64_t> vals = {0, 1, -1, 2, -7, 16777217, -16777217, 1000003, 46341, -46341,
                                       (int64_t)std::numeric_limits<T>::max(), (int64_t)std::numeric_limits<T>::min(),
                                       (int64_t)std::numeric_limits<T>::max() - 1, (int64_t)std::numeric_limits<T>::min() + 1,
                                       5, 31, 32, 33, 63, 64, 0x80000000LL, 0xFFFFFFFFLL, 0x7FFFFFFF00000001LL};
    std::vector<int64_t> xs, ys;   // canonical payloads of the type
    for (int64_t x : vals) for (int64_t y : vals) { xs.push_back((int64_t)(T)x); ys.push_back((int64_t)(T)y); }
    const int64_t n = (int64_t)xs.size();
    const Shape sh{{n}};
    auto lit = [&](const std::vector<int64_t>& v) {
        if (dt == DType::I32) { std::vector<int32_t> d(v.begin(), v.end()); return Literal::makeI32(sh, d); }
        if (dt == DType::U32) { std::vector<uint32_t> d(v.begin(), v.end()); return Literal::makeU32(sh, d); }
        if (dt == DType::U64) { std::vector<uint64_t> d(v.begin(), v.end()); return Literal::makeU64(sh, d); }
        if (integerTypeBits(dt) < 32) return Literal::makeInteger(dt, sh, v);
        return Literal::makeI64(sh, v);
    };
    int checked = 0;
    const HloOp bin[] = {HloOp::Add, HloOp::Subtract, HloOp::Multiply, HloOp::Divide, HloOp::Remainder, HloOp::Maximum,
                         HloOp::Minimum, HloOp::And, HloOp::Or, HloOp::Xor, HloOp::ShiftLeft,
                         HloOp::ShiftRightArithmetic, HloOp::ShiftRightLogical};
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
            const T x = (T)xs[(size_t)i], y = (T)ys[(size_t)i];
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
        const int three = m.constant(lit(std::vector<int64_t>((size_t)n, 3)));
        const int s = m.binary(HloOp::Subtract, m.binary(HloOp::Multiply, m.binary(HloOp::Add, a, b), three), b);
        m.select(m.compare(s, a, "GT"), s, a);
        const Literal out = m.evaluate({lit(xs), lit(ys)});
        for (int64_t i = 0; i < n; ++i) {
            const int64_t x = xs[(size_t)i], y = ys[(size_t)i];
            const int64_t v = refOp<T>(HloOp::Subtract, refOp<T>(HloOp::Multiply, refOp<T>(HloOp::Add, x, y), 3), y);
            assert(out.exactIntegerAt((size_t)i) == ((T)v > (T)x ? v : x) && "integer chain");
            ++checked;
        }
    }
    std::printf("[int] %s: %d exact results\n", typeName(dt), checked);
    return checked;
}

int main() {
    run<int32_t>(DType::I32);
    run<int64_t>(DType::I64);
    run<uint32_t>(DType::U32);
    run<uint64_t>(DType::U64);
    run<int8_t>(DType::I8);
    run<uint8_t>(DType::U8);
    run<int16_t>(DType::I16);
    run<uint16_t>(DType::U16);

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

    // Convert between signed and unsigned types: I32 -> U32 / U64 reinterprets with sign
    // extension, U32 -> I32 wraps, U64 -> F32 is the unsigned value, float -> U32 / U64
    // saturates at 0 and the maximum
    {
        HloModule m;
        const int i = m.parameter(0, Shape{{3}}, DType::I32);
        const int u = m.parameter(1, Shape{{3}}, DType::U32);
        const int f = m.parameter(2, Shape{{4}});
        const int big = m.parameter(3, Shape{{2}}, DType::U64);
        m.tuple({m.convert(i, DType::U32), m.convert(i, DType::U64), m.convert(u, DType::I32), m.convert(u, DType::I64),
                 m.convert(f, DType::U32), m.convert(f, DType::U64), m.convert(big, DType::F32), m.convert(big, DType::U32)});
        const std::vector<Literal> in = {Literal::makeI32(Shape{{3}}, {-1, 7, -2147483647 - 1}),
                                         Literal::makeU32(Shape{{3}}, {4294967295u, 7u, 2147483648u}),
                                         Literal::make(Shape{{4}}, {-3.5f, 3.9f, 5e9f, 3e19f}),
                                         Literal::makeU64(Shape{{2}}, {18446744073709551615ull, 0x100000005ull})};
        for (int pass = 0; pass < 2; ++pass) {
            HloModule mm;
            if (pass == 0) mm = m;
            else { const bool ok = deserialize(serialize(m), mm); assert(ok && "unsigned Converts must round-trip"); }
            const std::vector<Literal> r = mm.evaluateMulti(in);
            assert(r[0].exactIntegerType() == DType::U32 && r[0].exactIntegerAt(0) == 4294967295LL && r[0].exactIntegerAt(2) == 2147483648LL &&
                   "I32 -> U32");
            assert(r[1].exactIntegerType() == DType::U64 && r[1].exactIntegerAt(0) == -1 && r[1].exactIntegerAt(1) == 7 && "I32 -> U64 sign-extends");
            assert(r[2].exactIntegerAt(0) == -1 && r[2].exactIntegerAt(2) == -2147483647 - 1 && "U32 -> I32 wraps");
            assert(r[3].exactIntegerAt(0) == 4294967295LL && "U32 -> I64 is the value");
            assert(r[4].exactIntegerAt(0) == 0 && r[4].exactIntegerAt(1) == 3 && r[4].exactIntegerAt(2) == 4294967295LL && "float -> U32 saturates");
            assert((uint64_t)r[5].exactIntegerAt(2) == 5000000000ull && (uint64_t)r[5].exactIntegerAt(3) == 18446744073709551615ull &&
                   "float -> U64 saturates");
            assert(r[6].data[0] == 18446744073709551616.0f && r[6].data[1] == 4294967296.0f && "U64 -> F32 is the unsigned value");
            assert(r[7].exactIntegerAt(0) == 4294967295LL && r[7].exactIntegerAt(1) == 5 && "U64 -> U32 truncates");
        }
        std::printf("[int] Convert across signed / unsigned types (round-tripped): ok\n");
    }

    // BitcastConvert: F32 <-> I32 / U32 bit patterns, exact through serialization (CVT1);
    // a 64-bit operand is rejected
    {
        HloModule m;
        const int f = m.parameter(0, Shape{{5}});
        const int bi = m.bitcastConvert(f, DType::I32);
        const int bu = m.bitcastConvert(f, DType::U32);
        const int back = m.bitcastConvert(m.binary(HloOp::Or, bu, m.constant(Literal::makeU32(Shape{{5}}, std::vector<uint32_t>(5, 1u)))),
                                          DType::F32);
        m.tuple({bi, bu, back});
        const std::vector<float> xs = {1.0f, -2.5f, 0.0f, -0.0f, 3.4e38f};
        for (int pass = 0; pass < 2; ++pass) {
            HloModule mm;
            if (pass == 0) mm = m;
            else { const bool ok = deserialize(serialize(m), mm); assert(ok && "BitcastConvert must round-trip"); }
            const std::vector<Literal> r = mm.evaluateMulti({Literal::make(Shape{{5}}, xs)});
            for (int k = 0; k < 5; ++k) {
                uint32_t bits; std::memcpy(&bits, &xs[(size_t)k], 4);
                assert(r[0].exactIntegerAt((size_t)k) == (int64_t)(int32_t)bits && "F32 -> I32 bits");
                assert(r[1].exactIntegerAt((size_t)k) == (int64_t)bits && "F32 -> U32 bits");
                uint32_t got; std::memcpy(&got, &r[2].data[(size_t)k], 4);
                assert(got == (bits | 1u) && "U32 -> F32 bits");
            }
        }
        HloModule bad;
        bad.bitcastConvert(bad.parameter(0, Shape{{2}}, DType::I64), DType::F32);
        std::string err;
        assert(!bad.validate(err) && "a 64-bit BitcastConvert operand must be rejected");
        std::printf("[int] BitcastConvert F32 <-> I32 / U32 (round-tripped; 64-bit rejected: %s): ok\n", err.c_str());
    }

    // unsigned Reduce: max / min compare unsigned, sum wraps at 2^32
    {
        HloModule m;
        const int x = m.parameter(0, Shape{{4}}, DType::U32);
        m.tuple({m.reduce(x, {0}, "max", 0.0f), m.reduce(x, {0}, "min", 4294967295.0f), m.reduce(x, {0}, "sum", 0.0f)});
        const std::vector<Literal> r = m.evaluateMulti({Literal::makeU32(Shape{{4}}, {4294967295u, 1u, 2147483648u, 9u})});
        assert(r[0].exactIntegerAt(0) == 4294967295LL && r[1].exactIntegerAt(0) == 1 && "unsigned max / min");
        assert(r[2].exactIntegerAt(0) == (int64_t)(uint32_t)(4294967295u + 1u + 2147483648u + 9u) && "unsigned sum wraps");
        std::printf("[int] U32 Reduce max / min / sum: ok\n");
    }

    // ErfInv: the inverse of erf to float precision; erfinv(+-1) = +-inf, |x| > 1 -> NaN
    {
        HloModule m;
        m.unary(HloOp::ErfInv, m.parameter(0, Shape{{1}}));
        double worst = 0.0;
        for (int k = -999; k <= 999; ++k) {
            const double y = k / 1000.0;
            const float got = m.evaluate({Literal::make(Shape{{1}}, {(float)y})}).data[0];
            const double err = std::fabs(std::erf((double)got) - (double)(float)y);
            const double slope = 1.1283791670955126 * std::exp(-(double)got * got);   // d erf / dx at the result
            worst = std::max(worst, err / slope / std::max(1.0, std::fabs((double)got)));
        }
        assert(worst < 1e-6 && "ErfInv inverts erf to float precision");
        const Literal e = m.evaluate({Literal::make(Shape{{1}}, {1.0f})});
        const Literal e2 = m.evaluate({Literal::make(Shape{{1}}, {-1.0f})});
        const Literal e3 = m.evaluate({Literal::make(Shape{{1}}, {1.5f})});
        assert(std::isinf(e.data[0]) && e.data[0] > 0 && std::isinf(e2.data[0]) && e2.data[0] < 0 && std::isnan(e3.data[0]) &&
               "ErfInv edges");
        std::printf("[int] ErfInv: worst relative error %.2e: ok\n", worst);
    }

    // Sort with an exact integer key and an I32 payload (values past 2^24 stay distinct and
    // keep their order); variadic Reduce computing argmax as (I32 value, I32 index) pairs;
    // a comparator declaring an integer operand as float is rejected
    for (int bad = 0; bad < 2; ++bad) {
        const std::vector<int32_t> keys = {16777217, 16777216, -16777219, 2147483647, -2147483647 - 1, 16777218, 7, 16777217};
        const Shape s8{{8}}, sc{{}};
        auto cmp = std::make_shared<HloModule>();
        {
            const int a = cmp->parameter(0, sc, bad ? DType::F32 : DType::I32);
            const int b = cmp->parameter(1, sc, bad ? DType::F32 : DType::I32);
            cmp->parameter(2, sc, DType::I32);
            cmp->parameter(3, sc, DType::I32);
            cmp->compare(a, b, "LT");
        }
        HloModule m;
        const int k = m.parameter(0, s8, DType::I32);
        const int pos = m.convert(m.iota(s8, 0), DType::I32);
        const int srt = m.sort({k, pos}, 0, cmp);
        const int sk = m.getTupleElement(srt, 0, s8), sp = m.getTupleElement(srt, 1, s8);
        auto red = std::make_shared<HloModule>();   // (av, ai), (bv, bi) -> the larger, lower index on ties
        {
            const int av = red->parameter(0, sc, DType::I32), ai = red->parameter(1, sc, DType::I32);
            const int bv = red->parameter(2, sc, DType::I32), bi = red->parameter(3, sc, DType::I32);
            const int takeB = red->binary(HloOp::Or, red->compare(bv, av, "GT"),
                                          red->binary(HloOp::And, red->compare(bv, av, "EQ"), red->compare(bi, ai, "LT")));
            red->tuple({red->select(takeB, bv, av), red->select(takeB, bi, ai)});
        }
        const int am = m.reduceGeneral({k, pos, m.constant(Literal::makeI32(sc, {-2147483647 - 1})), m.constant(Literal::makeI32(sc, {0}))},
                                       {0}, red, sc);
        // the inits take part: an init (INT_MAX, -1) ties the largest key and wins on its lower index
        const int am2 = m.reduceGeneral({k, pos, m.constant(Literal::makeI32(sc, {2147483647})), m.constant(Literal::makeI32(sc, {-1}))},
                                        {0}, red, sc);
        m.tuple({sk, sp, m.getTupleElement(am, 0, sc), m.getTupleElement(am, 1, sc), m.getTupleElement(am2, 1, sc)});
        std::string err;
        if (bad) {
            assert(!m.validate(err) && err.find("Sort") != std::string::npos && "an integer key compared as float must be rejected");
            std::printf("[int] Sort with a float-declared integer key rejected: %s\n", err.c_str());
            continue;
        }
        assert(m.validate(err) && "integer Sort / variadic Reduce must validate");
        const std::vector<Literal> r = m.evaluateMulti({Literal::makeI32(s8, keys)});
        std::vector<int> order = {0, 1, 2, 3, 4, 5, 6, 7};
        std::stable_sort(order.begin(), order.end(), [&](int x, int y) { return keys[(size_t)x] < keys[(size_t)y]; });
        assert(r[0].hasExactIntegerPayload() && r[1].hasExactIntegerPayload() && "Sort keeps exact payloads");
        for (int i = 0; i < 8; ++i) {
            assert(r[0].exactIntegerAt((size_t)i) == keys[(size_t)order[(size_t)i]] && "integer Sort orders exact keys");
            assert(r[1].exactIntegerAt((size_t)i) == order[(size_t)i] && "integer Sort carries its payload (stable)");
        }
        assert(r[2].exactIntegerAt(0) == 2147483647 && r[3].exactIntegerAt(0) == 3 && "argmax as an integer variadic Reduce");
        assert(r[4].exactIntegerAt(0) == -1 && "the variadic Reduce inits take part exactly");
        std::printf("[int] Sort with an exact integer key + payload, argmax variadic Reduce: ok\n");
    }

    // a U32 / U64 parameter must be given an exact payload of that type, not float values
    for (DType dt : {DType::U32, DType::U64}) {
        HloModule m;
        m.unary(HloOp::Not, m.parameter(0, Shape{{2}}, dt));
        bool threw = false;
        try { m.evaluate({Literal::make(Shape{{2}}, {1.0f, 2.0f})}); }
        catch (const std::exception& e) { threw = std::string(e.what()).find("parameter dtype") != std::string::npos; }
        assert(threw && "an unsigned parameter given float values must be rejected at the parameter");
    }
    std::printf("[int] unsigned parameters given float values rejected: ok\n");

    // 8 / 16-bit types: Convert wraps between integer types and saturates from float,
    // BitcastConvert reinterprets between integer types of one width (I8 <-> U8, I64 <-> U64)
    // and is rejected across widths; typed parameters and constants round-trip through
    // serialization; out-of-range payloads are rejected
    {
        HloModule m;
        const int w = m.parameter(0, Shape{{4}}, DType::I32);
        const int f = m.parameter(1, Shape{{4}});
        const int u16 = m.parameter(2, Shape{{4}}, DType::U16);
        const int c8 = m.constant(Literal::makeInteger(DType::I8, Shape{{4}}, {-128, 127, -1, 5}));
        const int big = m.parameter(3, Shape{{2}}, DType::I64);
        m.tuple({m.convert(w, DType::I8), m.convert(w, DType::U8), m.convert(f, DType::I8), m.convert(f, DType::U16),
                 m.bitcastConvert(c8, DType::U8), m.binary(HloOp::Add, c8, c8), m.convert(u16, DType::I16),
                 m.bitcastConvert(big, DType::U64), m.convert(c8, DType::U64)});
        const std::vector<Literal> in = {Literal::makeI32(Shape{{4}}, {300, -129, 65535, -32769}),
                                         Literal::make(Shape{{4}}, {-1e9f, 1e9f, NAN, 77.9f}),
                                         Literal::makeInteger(DType::U16, Shape{{4}}, {65535, 32768, 32767, 0}),
                                         Literal::makeI64(Shape{{2}}, {-1, 5})};
        for (int pass = 0; pass < 2; ++pass) {
            HloModule mm;
            if (pass == 0) mm = m;
            else { const bool ok = deserialize(serialize(m), mm); assert(ok && "8 / 16-bit types must round-trip"); }
            const std::vector<Literal> r = mm.evaluateMulti(in);
            const int64_t toI8[] = {44, 127, -1, -1}, toU8[] = {44, 127, 255, 255};
            for (int i = 0; i < 4; ++i) {
                assert(r[0].exactIntegerType() == DType::I8 && r[0].exactIntegerAt((size_t)i) == toI8[i] && "I32 -> I8 wraps");
                assert(r[1].exactIntegerAt((size_t)i) == toU8[i] && "I32 -> U8 wraps");
            }
            assert(r[2].exactIntegerAt(0) == -128 && r[2].exactIntegerAt(1) == 127 && r[2].exactIntegerAt(2) == 0 &&
                   r[2].exactIntegerAt(3) == 77 && "float -> I8 saturates");
            assert(r[3].exactIntegerAt(0) == 0 && r[3].exactIntegerAt(1) == 65535 && "float -> U16 saturates");
            assert(r[4].exactIntegerType() == DType::U8 && r[4].exactIntegerAt(0) == 128 && r[4].exactIntegerAt(2) == 255 &&
                   "I8 -> U8 bitcast");
            assert(r[5].exactIntegerAt(0) == 0 && r[5].exactIntegerAt(1) == -2 && r[5].exactIntegerAt(2) == -2 && "I8 add wraps");
            assert(r[6].exactIntegerAt(0) == -1 && r[6].exactIntegerAt(1) == -32768 && r[6].exactIntegerAt(2) == 32767 &&
                   "U16 -> I16 wraps");
            assert(r[7].exactIntegerType() == DType::U64 && r[7].exactIntegerAt(0) == -1 && r[7].data[0] == 18446744073709551616.0f &&
                   "I64 -> U64 bitcast keeps the bits");
            assert((uint64_t)r[8].exactIntegerAt(0) == 0xFFFFFFFFFFFFFF80ull && "I8 -> U64 sign-extends");
        }
        HloModule bad;
        bad.bitcastConvert(bad.parameter(0, Shape{{2}}, DType::I8), DType::F32);
        std::string err;
        assert(!bad.validate(err) && "an 8-bit -> F32 bitcast must be rejected");
        HloModule bad2;
        bad2.bitcastConvert(bad2.parameter(0, Shape{{2}}, DType::I16), DType::U32);
        assert(!bad2.validate(err) && "a 16 -> 32-bit integer bitcast must be rejected");
        bool threw = false;
        try { Literal::makeInteger(DType::U8, Shape{{1}}, {256}); } catch (const std::overflow_error&) { threw = true; }
        assert(threw && "a U8 payload of 256 must be rejected");
        threw = false;
        try { Literal::makeInteger(DType::I16, Shape{{1}}, {-32769}); } catch (const std::overflow_error&) { threw = true; }
        assert(threw && "an I16 payload of -32769 must be rejected");
        // a serialized I8 constant whose payload is patched out of range (300) must not load
        {
            HloModule cm;
            cm.constant(Literal::makeInteger(DType::I8, Shape{{1}}, {93}));
            std::string blob = serialize(cm);
            const size_t ext = blob.find("ITP1");
            assert(ext != std::string::npos && "the integer-type extension is written");
            const std::string v93("\x5d\0\0\0\0\0\0\0", 8);
            const size_t at = blob.find(v93, ext);
            assert(at != std::string::npos && "the I8 payload is serialized");
            HloModule ok;
            assert(deserialize(blob, ok) && "the unpatched blob loads");
            blob[at] = (char)0x2c; blob[at + 1] = (char)0x01;   // 300
            HloModule rejected;
            assert(!deserialize(blob, rejected) && "an out-of-range I8 payload must be rejected on load");
        }
        std::printf("[int] 8 / 16-bit Convert / BitcastConvert / constants (round-tripped; mismatched widths rejected): ok\n");
    }
    std::printf("HLO INTEGER ARITHMETIC PASS\n");
    return 0;
}
