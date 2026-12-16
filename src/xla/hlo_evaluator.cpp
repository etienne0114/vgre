// VGRE XLA backend — HLO interpreter (impl).  See include/vgre/xla/hlo.h.

#include "vgre/xla/hlo.h"
#include "vgre/xla/fusion_gpu.h"
#include "vgre/xla/fusion_jit.h"
#include "vgre/xla/thread_pool.h"
#include "vgre/xla/blas_gemm.h"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <limits>
#include <memory>
#include <cstring>
#include <unordered_map>
#include <stdexcept>
#include <thread>
#include <utility>

namespace vgre {
namespace xla {

namespace {

std::vector<int64_t> rowMajorStrides(const Shape& s) {
    std::vector<int64_t> st(s.dims.size(), 1);
    for (int i = static_cast<int>(s.dims.size()) - 2; i >= 0; --i) st[i] = st[i + 1] * s.dims[i + 1];
    return st;
}
// linear index → multi-index coords
void decode(int64_t lin, const std::vector<int64_t>& strides, std::vector<int64_t>& coords) {
    for (size_t i = 0; i < strides.size(); ++i) { coords[i] = lin / strides[i]; lin %= strides[i]; }
}
int64_t encode(const std::vector<int64_t>& coords, const std::vector<int64_t>& strides) {
    int64_t lin = 0;
    for (size_t i = 0; i < strides.size(); ++i) lin += coords[i] * strides[i];
    return lin;
}

int64_t requestedIndexValue(const Literal& indices, size_t linearIndex) {
    if (linearIndex >= (size_t)indices.shape.numel())
        throw std::out_of_range("HLO index tensor offset out of range");
    if (indices.hasExactIntegerPayload()) return indices.exactIntegerAt(linearIndex);
    if (linearIndex >= indices.data.size())
        throw std::runtime_error("HLO index tensor has no value at requested offset");
    const float requested = indices.data[linearIndex];
    if (!std::isfinite(requested))
        throw std::runtime_error("HLO floating-point index values must be finite");
    const long double wide = static_cast<long double>(requested);
    if (wide >= static_cast<long double>(std::numeric_limits<int64_t>::max()))
        return std::numeric_limits<int64_t>::max();
    if (wide <= static_cast<long double>(std::numeric_limits<int64_t>::min()))
        return std::numeric_limits<int64_t>::min();
    return static_cast<int64_t>(std::llround(requested));
}

int64_t clampIndexStart(const Literal& indices, size_t linearIndex, int64_t maxStart) {
    if (maxStart < 0) throw std::runtime_error("index start range is negative");
    return std::max<int64_t>(0, std::min(requestedIndexValue(indices, linearIndex), maxStart));
}

int64_t saturatingAdd(int64_t value, int64_t nonnegativeOffset) {
    if (nonnegativeOffset < 0)
        throw std::invalid_argument("tensor coordinate offset cannot be negative");
    if (value > std::numeric_limits<int64_t>::max() - nonnegativeOffset)
        return std::numeric_limits<int64_t>::max();
    return value + nonnegativeOffset;
}

}  // namespace

// The scalar elementwise semantics. Shared with the fused-region JIT
// (src/xla/fusion_jit.cpp), whose callbacks run exactly this code.
namespace detail {

// exp, tanh and log are VGRE's own, not libm's: the same IEEE operations on every host
// (Linux, macOS, Windows, AArch64 — libms differ in the last bit), each a straight-line
// sequence the fused-region JIT emits as packed instructions, lane for lane the same
// bits (src/xla/fusion_jit.cpp emitExp / emitTanh / emitLog mirror these lines).
// Cephes-style range reduction and minimax polynomials; checked over every float
// against a double-precision reference: exp ≤ 0.99 ulp, tanh ≤ 1.33 ulp, log ≤ 0.83 ulp,
// erf ≤ 1.15 ulp.
namespace {
inline float bitsToFloat(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
inline uint32_t floatToBits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
}  // namespace

float vexp(float x) {
    float xc = x > -104.0f ? x : -104.0f;               // maxps / minps operand order
    xc = xc < 88.8f ? xc : 88.8f;
    const int32_t ni = (int32_t)std::nearbyint(1.44269504088896341f * xc);   // cvtps2dq
    const float n = (float)ni;
    float r = xc - 0.693359375f * n;                     // ln 2 in two parts (n * C1 is exact)
    r = r - -2.12194440e-4f * n;
    float p = 1.9875691500e-4f;
    p = p * r + 1.3981999507e-3f;
    p = p * r + 8.3334519073e-3f;
    p = p * r + 4.1665795894e-2f;
    p = p * r + 1.6666665459e-1f;
    p = p * r + 5.0000001201e-1f;
    float y = p * (r * r) + r + 1.0f;
    // y * 2^n in two steps (n in [-150, 128]: each factor a normal power of two; a
    // subnormal result is rounded once, an overflow becomes inf)
    const int32_t n1 = ni >> 1, n2 = ni - n1;
    y = y * bitsToFloat((uint32_t)(n1 + 127) << 23) * bitsToFloat((uint32_t)(n2 + 127) << 23);
    return x != x ? x + x : y;
}

float vtanh(float x) {
    const float z = x * x;                               // |x| < 0.625: odd polynomial
    float p = -5.70498872745e-3f;
    p = p * z + 2.06390887954e-2f;
    p = p * z + -5.37397155531e-2f;
    p = p * z + 1.33314422036e-1f;
    p = p * z + -3.33332819422e-1f;
    const float small = x * z * p + x;
    const float ax = bitsToFloat(floatToBits(x) & 0x7FFFFFFFu);   // otherwise 1 - 2 / (e^2|x| + 1)
    const float e = vexp(ax + ax);
    const float big = 1.0f - 2.0f / (e + 1.0f);
    // x's sign on either branch (the polynomial alone would turn -0 into +0)
    return bitsToFloat(floatToBits(ax < 0.625f ? small : big) | (floatToBits(x) & 0x80000000u));
}

// erf: three pieces, all computed and one selected (branch-free). |x| < 0.75:
// x + x·s(x²) (the leading 1 of erf(x)/x kept out of the polynomial, so the last
// rounding is that of the sum); 0.75 ≤ |x| < 2: a polynomial in |x| − 1.375 (least
// squares fit, no cancellation near 1 where erfc's form loses a bit); |x| ≥ 2:
// 1 − e^(−x²)/x · R(1/x²) (Cephes' erfc tail, |x| clamped to [2, 4]: erf(4) rounds to 1).
float verf(float x) {
    const float t = x * x;
    float s = 7.853861353153693e-5f;
    s = s * t + -8.010193625184903e-4f;
    s = s * t + 5.188327685732524e-3f;
    s = s * t + -2.685381193529856e-2f;
    s = s * t + 1.128358514861418e-1f;
    s = s * t + -3.761262582423300e-1f;
    s = s * t + 1.283791657267100e-1f;
    const float small = s * x + x;
    const float ax = bitsToFloat(floatToBits(x) & 0x7FFFFFFFu);
    const float u = ax - 1.375f;
    float m = -2.894669306e-04f;
    m = m * u + 3.477964201e-04f;
    m = m * u + 1.554397400e-03f;
    m = m * u + -4.270379432e-03f;
    m = m * u + -1.413675956e-03f;
    m = m * u + 2.216300555e-02f;
    m = m * u + -3.060657717e-02f;
    m = m * u + -3.050076589e-02f;
    m = m * u + 1.579377353e-01f;
    m = m * u + -2.342446893e-01f;
    m = m * u + 1.703597754e-01f;
    m = m * u + 9.481700659e-01f;
    float c = 4.0f < ax ? 4.0f : ax;                     // minps / maxps operand order
    c = 2.0f > c ? 2.0f : c;
    const float q = 1.0f / c;
    const float z = vexp(-(c * c));
    const float y = q * q;
    float r = -1.047766399936249e1f;
    r = r * y + 1.297719955372516e1f;
    r = r * y + -7.495518717768503e0f;
    r = r * y + 2.921019019210786e0f;
    r = r * y + -1.015265279202700e0f;
    r = r * y + 4.218463358204948e-1f;
    r = r * y + -2.820767439740514e-1f;
    r = r * y + 5.641895067754075e-1f;
    const float big = 1.0f - z * q * r;
    const float v = ax < 2.0f ? m : big;
    const float w = bitsToFloat(floatToBits(ax < 0.75f ? small : v) | (floatToBits(x) & 0x80000000u));
    return x != x ? x + x : w;
}

float vlog(float x) {
    const bool sub = x < 1.17549435e-38f;                // subnormals scaled by 2^23 first
    const float xs = sub ? 8388608.0f * x : x;
    const uint32_t b = floatToBits(xs);
    int32_t e = (int32_t)(b >> 23) - (sub ? 126 + 23 : 126);
    float m = bitsToFloat((b & 0x007FFFFFu) | 0x3F000000u);   // mantissa in [0.5, 1)
    const bool lo = m < 0.707106781186547524f;
    e = lo ? e - 1 : e;
    m = lo ? m + m - 1.0f : m + 0.0f - 1.0f;
    const float z = m * m;
    float y = 7.0376836292e-2f;
    y = y * m + -1.1514610310e-1f;
    y = y * m + 1.1676998740e-1f;
    y = y * m + -1.2420140846e-1f;
    y = y * m + 1.4249322787e-1f;
    y = y * m + -1.6668057665e-1f;
    y = y * m + 2.0000714765e-1f;
    y = y * m + -2.4999993993e-1f;
    y = y * m + 3.3333331174e-1f;
    y = y * m * z;
    const float fe = (float)e;
    y = y + -2.12194440e-4f * fe;
    y = y - 0.5f * z;
    float r = m + y;
    r = r + 0.693359375f * fe;
    if (x != x || !(x >= 0.0f)) return bitsToFloat(0x7FC00000u);   // NaN, negative
    if (x == 0.0f) return -std::numeric_limits<float>::infinity();
    if (x == std::numeric_limits<float>::infinity()) return x;
    return r;
}
float applyBinary(HloOp op, float a, float b) {
    switch (op) {
        case HloOp::Add: return a + b;
        case HloOp::Subtract: return a - b;
        case HloOp::Multiply: return a * b;
        case HloOp::Divide: return a / b;
        case HloOp::Maximum: return a > b ? a : b;
        case HloOp::Minimum: return a < b ? a : b;
        case HloOp::Power: return std::pow(a, b);
        case HloOp::Remainder: return std::fmod(a, b);
        case HloOp::And: return (a != 0.0f && b != 0.0f) ? 1.0f : 0.0f;
        case HloOp::Or: return (a != 0.0f || b != 0.0f) ? 1.0f : 0.0f;
        case HloOp::Xor: return ((a != 0.0f) != (b != 0.0f)) ? 1.0f : 0.0f;
        default: throw std::runtime_error("not a binary op");
    }
}
float applyUnary(HloOp op, float a) {
    switch (op) {
        case HloOp::Negate: return -a;
        case HloOp::Exp: return vexp(a);
        case HloOp::Log: return vlog(a);
        case HloOp::Tanh: return vtanh(a);
        case HloOp::Abs: return std::fabs(a);
        case HloOp::Rsqrt: return 1.0f / std::sqrt(a);
        case HloOp::Sqrt: return std::sqrt(a);
        case HloOp::Sign: return (a > 0.0f) - (a < 0.0f);
        case HloOp::Floor: return std::floor(a);
        case HloOp::Ceil: return std::ceil(a);
        case HloOp::Logistic: return 1.0f / (1.0f + vexp(-a));
        case HloOp::Not: return (a != 0.0f) ? 0.0f : 1.0f;
        case HloOp::IsFinite: return std::isfinite(a) ? 1.0f : 0.0f;
        case HloOp::RoundNearestEven: return std::nearbyint(a);   // ties to even (banker's)
        case HloOp::RoundNearestAfz: return std::round(a);        // ties away from zero
        case HloOp::Erf: return verf(a);
        case HloOp::Erfc: return std::erfc(a);
        case HloOp::ErfInv: {   // M. Giles, "Approximating the erfinv function" (the f32 form XLA uses)
            float w = -std::log1p(-a * a), p;
            if (w < 5.0f) {
                w = w - 2.5f;
                p = 2.81022636e-08f;
                p = 3.43273939e-07f + p * w; p = -3.5233877e-06f + p * w; p = -4.39150654e-06f + p * w;
                p = 0.00021858087f + p * w; p = -0.00125372503f + p * w; p = -0.00417768164f + p * w;
                p = 0.246640727f + p * w; p = 1.50140941f + p * w;
            } else {
                w = std::sqrt(w) - 3.0f;
                p = -0.000200214257f;
                p = 0.000100950558f + p * w; p = 0.00134934322f + p * w; p = -0.00367342844f + p * w;
                p = 0.00573950773f + p * w; p = -0.0076224613f + p * w; p = 0.00943887047f + p * w;
                p = 1.00167406f + p * w; p = 2.83297682f + p * w;
            }
            return std::fabs(a) == 1.0f ? a * std::numeric_limits<float>::infinity() : p * a;
        }
        case HloOp::Cos: return std::cos(a);
        case HloOp::Sin: return std::sin(a);
        default: throw std::runtime_error("not a unary op");
    }
}
}  // namespace detail

namespace {
using detail::applyBinary;
using detail::applyUnary;

// Parallelize a 0..n loop over the shared work-stealing pool when the work is
// large enough. The pool is sized by VGRE_XLA_THREADS (default: the CPUs the process may use; set 1
// for deterministic serial execution) so a multi-tenant host can bound cores per
// executable. `body(i)` must be independent across i (the interpreter writes
// disjoint output elements) and must not throw.
template <class Fn>
void parallelFor(int64_t n, int64_t work_estimate, Fn body) {
    if (n <= 1 || work_estimate < 8192) {
        for (int64_t i = 0; i < n; ++i) body(i);
        return;
    }
    ThreadPool& pool = ThreadPool::global();
    if (pool.concurrency() < 2) {           // VGRE_XLA_THREADS=1 → serial
        for (int64_t i = 0; i < n; ++i) body(i);
        return;
    }
    // a few chunks per worker keeps load balanced via stealing
    int64_t grain = std::max<int64_t>(1, n / (static_cast<int64_t>(pool.concurrency()) * 4));
    std::function<void(int64_t)> fn(body);
    pool.parallelFor(n, grain, fn);
}

bool cmp(const std::string& dir, float a, float b) {
    if (dir == "GT") return a > b;
    if (dir == "GE") return a >= b;
    if (dir == "LT") return a < b;
    if (dir == "LE") return a <= b;
    if (dir == "EQ") return a == b;
    if (dir == "NE") return a != b;
    throw std::runtime_error("bad compare dir: " + dir);
}

bool isElementwiseFusionOp(const HloInstruction& I) {
    switch (I.op) {
        case HloOp::Add: case HloOp::Subtract: case HloOp::Multiply:
        case HloOp::Divide: case HloOp::Maximum: case HloOp::Minimum:
        case HloOp::Power: case HloOp::Remainder: case HloOp::And: case HloOp::Or: case HloOp::Xor:
            return I.operands.size() == 2;
        case HloOp::Negate: case HloOp::Exp: case HloOp::Log: case HloOp::Tanh:
        case HloOp::Abs: case HloOp::Rsqrt: case HloOp::Sqrt: case HloOp::Sign:
        case HloOp::Floor: case HloOp::Ceil: case HloOp::Logistic: case HloOp::Not:
        case HloOp::IsFinite: case HloOp::RoundNearestEven:
        case HloOp::RoundNearestAfz: case HloOp::Erf: case HloOp::Erfc: case HloOp::ErfInv:
        case HloOp::Cos: case HloOp::Sin:
            return I.operands.size() == 1;
        case HloOp::Compare:
            return I.operands.size() == 2;
        case HloOp::Select:
            return I.operands.size() == 3;
        case HloOp::Broadcast: case HloOp::Reshape: case HloOp::Transpose:
        case HloOp::Slice: case HloOp::Reverse:
            return I.operands.size() == 1;
        case HloOp::DynamicSlice:
            return !I.operands.empty();
        case HloOp::Pad:
            return I.operands.size() == 1 || I.operands.size() == 2;
        case HloOp::Concatenate:
            return !I.operands.empty();
        case HloOp::Gather:
            return I.operands.size() == 2;
        default:
            return false;
    }
}

bool fusionOperandAcceptsShape(const HloInstruction& consumer,
                               const Shape& producerShape, size_t operandIndex) {
    if (consumer.op == HloOp::DynamicSlice) return operandIndex == 0;
    // Pad chooses between its input and fill value per output coordinate.
    // Keep those producers materialized so an out-of-input coordinate never
    // asks a fused producer to evaluate a nonexistent input element.
    if (consumer.op == HloOp::Pad) return false;
    if (consumer.op == HloOp::Concatenate) return false;
    // Gather's table and index vector use different runtime coordinate maps;
    // leave both values materialized and fuse the gather result downstream.
    if (consumer.op == HloOp::Gather) return false;
    if (producerShape == consumer.shape) return true;
    // The evaluator's Select supports scalar predicate/branches. Other HLO
    // elementwise operations use explicit Broadcast instructions.
    if (consumer.op == HloOp::Select && producerShape.numel() == 1) return true;
    if (consumer.op == HloOp::Reshape &&
        producerShape.numel() == consumer.shape.numel()) return true;
    return consumer.op == HloOp::Broadcast || consumer.op == HloOp::Transpose ||
           consumer.op == HloOp::Slice;
}

bool hasValidSliceIndexMap(const HloInstruction& I, const Shape& input) {
    const size_t rank = input.dims.size();
    if (I.shape.rank() != (int64_t)rank || I.slice_starts.size() != rank ||
        I.slice_limits.size() != rank || I.slice_strides.size() != rank)
        return false;

    for (size_t d = 0; d < rank; ++d) {
        const int64_t inExtent = input.dims[d];
        const int64_t outExtent = I.shape.dims[d];
        const int64_t start = I.slice_starts[d];
        const int64_t stride = I.slice_strides[d];
        if (inExtent < 0 || outExtent < 0 || stride == 0) return false;
        if (outExtent == 0) {
            if (start < 0 || start > inExtent) return false;
            continue;
        }
        if (start < 0 || start >= inExtent) return false;

        const uint64_t steps = static_cast<uint64_t>(outExtent - 1);
        if (stride > 0) {
            const uint64_t available = static_cast<uint64_t>(inExtent - 1 - start);
            if (steps > available / static_cast<uint64_t>(stride)) return false;
        } else {
            const uint64_t magnitude = static_cast<uint64_t>(-(stride + 1)) + 1;
            if (steps > static_cast<uint64_t>(start) / magnitude) return false;
        }
    }
    return true;
}

bool hasValidDynamicSliceMap(const HloInstruction& I,
                             const std::vector<HloInstruction>& instructions) {
    const Shape& input = instructions[(size_t)I.operands[0]].shape;
    const size_t rank = input.dims.size();
    if (I.shape.rank() != (int64_t)rank || I.dyn_slice_sizes.size() != rank ||
        I.operands.size() != rank + 1) return false;
    for (size_t d = 0; d < rank; ++d) {
        const int64_t size = I.dyn_slice_sizes[d];
        if (input.dims[d] < 0 || size < 0 || size > input.dims[d] ||
            I.shape.dims[d] != size ||
            instructions[(size_t)I.operands[d + 1]].shape.numel() != 1)
            return false;
    }
    return true;
}

bool hasValidPadMap(const HloInstruction& I, const Shape& input,
                    const Shape* fillShape) {
    const size_t rank = input.dims.size();
    if (I.shape.rank() != (int64_t)rank || I.pad_low.size() != rank ||
        I.pad_high.size() != rank || I.pad_interior.size() != rank ||
        (fillShape && fillShape->numel() != 1))
        return false;
    for (size_t d = 0; d < rank; ++d) {
        const int64_t extent = input.dims[d];
        const int64_t low = I.pad_low[d];
        const int64_t high = I.pad_high[d];
        const int64_t interior = I.pad_interior[d];
        if (extent < 0 || low < 0 || high < 0 || interior < 0 ||
            low > std::numeric_limits<int64_t>::max() - high)
            return false;
        int64_t expected = low + high;
        if (extent > 0) {
            const int64_t gaps = extent - 1;
            if (expected > std::numeric_limits<int64_t>::max() - extent) return false;
            expected += extent;
            if (interior != 0 && gaps >
                (std::numeric_limits<int64_t>::max() - expected) / interior)
                return false;
            expected += gaps * interior;
        }
        if (I.shape.dims[d] != expected) return false;
    }
    return true;
}

bool hasValidConcatenateMap(const HloInstruction& I,
                            const std::vector<HloInstruction>& instructions) {
    if (I.operands.empty() || I.shape.rank() == 0 || I.concat_dim < 0 ||
        I.concat_dim >= I.shape.rank()) return false;
    int64_t total = 0;
    for (int operand : I.operands) {
        const Shape& input = instructions[(size_t)operand].shape;
        if (input.rank() != I.shape.rank()) return false;
        for (int64_t d = 0; d < I.shape.rank(); ++d) {
            const int64_t extent = input.dims[(size_t)d];
            if (extent < 0) return false;
            if (d != I.concat_dim && extent != I.shape.dims[(size_t)d]) return false;
        }
        const int64_t extent = input.dims[(size_t)I.concat_dim];
        if (extent > std::numeric_limits<int64_t>::max() - total) return false;
        total += extent;
    }
    return I.shape.dims[(size_t)I.concat_dim] == total;
}

bool hasValidGatherMap(const HloInstruction& I,
                       const std::vector<HloInstruction>& instructions) {
    if (I.operands.size() != 2) return false;
    const Shape& operand = instructions[(size_t)I.operands[0]].shape;
    const Shape& indices = instructions[(size_t)I.operands[1]].shape;
    const int64_t operandRank = operand.rank();
    const int64_t outputRank = I.shape.rank();
    const int64_t indexRank = indices.rank();
    if (I.gather_index_vector_dim < 0 || I.gather_index_vector_dim > indexRank ||
        I.gather_slice_sizes.size() != (size_t)operandRank ||
        I.gather_operand_batching_dims.size() !=
            I.gather_start_indices_batching_dims.size())
        return false;
    for (int64_t extent : operand.dims) if (extent < 0) return false;
    for (int64_t extent : indices.dims) if (extent < 0) return false;
    for (int64_t extent : I.shape.dims) if (extent < 0) return false;

    const bool hasIndexVectorDim = I.gather_index_vector_dim < indexRank;
    const int64_t indexVectorLength = hasIndexVectorDim
        ? indices.dims[(size_t)I.gather_index_vector_dim] : 1;
    if (indexVectorLength < 0 ||
        I.gather_start_map.size() != (size_t)indexVectorLength)
        return false;

    std::vector<uint8_t> mappedOperandDims((size_t)operandRank, 0);
    for (size_t k = 0; k < I.gather_start_map.size(); ++k) {
        const int64_t dim = I.gather_start_map[k];
        if (dim < 0 || dim >= operandRank || mappedOperandDims[(size_t)dim])
            return false;
        mappedOperandDims[(size_t)dim] = 1;
    }

    std::vector<uint8_t> operandBatchDims((size_t)operandRank, 0);
    std::vector<uint8_t> indicesBatchDims((size_t)indexRank, 0);
    int64_t previousOperandBatchDim = -1;
    for (size_t k = 0; k < I.gather_operand_batching_dims.size(); ++k) {
        const int64_t operandDim = I.gather_operand_batching_dims[k];
        const int64_t indicesDim = I.gather_start_indices_batching_dims[k];
        if (operandDim < 0 || operandDim >= operandRank ||
            operandDim <= previousOperandBatchDim ||
            indicesDim < 0 || indicesDim >= indexRank ||
            (hasIndexVectorDim && indicesDim == I.gather_index_vector_dim) ||
            operandBatchDims[(size_t)operandDim] || indicesBatchDims[(size_t)indicesDim] ||
            mappedOperandDims[(size_t)operandDim] ||
            operand.dims[(size_t)operandDim] != indices.dims[(size_t)indicesDim] ||
            I.gather_slice_sizes[(size_t)operandDim] > 1)
            return false;
        previousOperandBatchDim = operandDim;
        operandBatchDims[(size_t)operandDim] = 1;
        indicesBatchDims[(size_t)indicesDim] = 1;
    }

    std::vector<uint8_t> collapsedOperandDims((size_t)operandRank, 0);
    int64_t previousCollapsedDim = -1;
    for (int64_t dim : I.gather_collapsed) {
        if (dim < 0 || dim >= operandRank || dim <= previousCollapsedDim ||
            collapsedOperandDims[(size_t)dim] || operandBatchDims[(size_t)dim])
            return false;
        previousCollapsedDim = dim;
        collapsedOperandDims[(size_t)dim] = 1;
        if (I.gather_slice_sizes[(size_t)dim] != 1) return false;
    }

    for (int64_t dim = 0; dim < operandRank; ++dim) {
        const int64_t sliceSize = I.gather_slice_sizes[(size_t)dim];
        if (sliceSize < 0 || sliceSize > operand.dims[(size_t)dim]) return false;
        if (collapsedOperandDims[(size_t)dim] && !mappedOperandDims[(size_t)dim])
            return false;
    }

    if (I.gather_offset_dims.size() != (size_t)(operandRank -
        (int64_t)I.gather_collapsed.size() -
        (int64_t)I.gather_operand_batching_dims.size()))
        return false;
    std::vector<uint8_t> offsetOutputDims((size_t)outputRank, 0);
    size_t offsetIndex = 0;
    int64_t previousOffsetDim = -1;
    for (int64_t dim = 0; dim < operandRank; ++dim) {
        if (collapsedOperandDims[(size_t)dim] || operandBatchDims[(size_t)dim]) continue;
        const int64_t outputDim = I.gather_offset_dims[offsetIndex++];
        if (outputDim < 0 || outputDim >= outputRank || outputDim <= previousOffsetDim ||
            offsetOutputDims[(size_t)outputDim] ||
            I.shape.dims[(size_t)outputDim] != I.gather_slice_sizes[(size_t)dim])
            return false;
        previousOffsetDim = outputDim;
        offsetOutputDims[(size_t)outputDim] = 1;
    }

    size_t batchIndex = 0;
    for (int64_t dim = 0; dim < indexRank; ++dim) {
        if (hasIndexVectorDim && dim == I.gather_index_vector_dim) continue;
        while (batchIndex < offsetOutputDims.size() && offsetOutputDims[batchIndex])
            ++batchIndex;
        if (batchIndex >= offsetOutputDims.size() ||
            indices.dims[(size_t)dim] != I.shape.dims[batchIndex])
            return false;
        ++batchIndex;
    }
    while (batchIndex < offsetOutputDims.size() && offsetOutputDims[batchIndex])
        ++batchIndex;
    return batchIndex == offsetOutputDims.size();
}

int64_t gatherOperandIndex(const HloInstruction& I,
                           const std::vector<Literal>& values,
                           int64_t outputIndex) {
    struct Scratch {
        std::vector<int64_t> operandStrides, outputStrides, indexStrides;
        std::vector<int64_t> outputCoordinates, operandCoordinates, indexCoordinates;
        std::vector<int64_t> batchOutputDims;
        std::vector<uint8_t> offsetOutputDims, collapsedOperandDims;
    };
    // The fused loop invokes this once per output element. Reuse per-thread
    // coordinate buffers so gather fusion does not allocate vectors per item.
    thread_local Scratch scratch;
    const Literal& operand = values[(size_t)I.operands[0]];
    const Literal& indices = values[(size_t)I.operands[1]];
    auto fillStrides = [](const Shape& shape, std::vector<int64_t>& strides) {
        strides.resize(shape.dims.size());
        int64_t stride = 1;
        for (size_t d = shape.dims.size(); d-- > 0;) {
            strides[d] = stride;
            stride *= shape.dims[d];
        }
    };
    fillStrides(operand.shape, scratch.operandStrides);
    fillStrides(I.shape, scratch.outputStrides);
    fillStrides(indices.shape, scratch.indexStrides);
    scratch.outputCoordinates.resize(I.shape.dims.size());
    scratch.operandCoordinates.assign(operand.shape.dims.size(), 0);
    scratch.indexCoordinates.assign(indices.shape.dims.size(), 0);
    decode(outputIndex, scratch.outputStrides, scratch.outputCoordinates);

    scratch.offsetOutputDims.assign(I.shape.dims.size(), 0);
    for (int64_t dim : I.gather_offset_dims)
        scratch.offsetOutputDims[(size_t)dim] = 1;
    scratch.batchOutputDims.clear();
    for (int64_t dim = 0; dim < I.shape.rank(); ++dim)
        if (!scratch.offsetOutputDims[(size_t)dim]) scratch.batchOutputDims.push_back(dim);

    size_t batchIndex = 0;
    const bool hasIndexVectorDim = I.gather_index_vector_dim < indices.shape.rank();
    for (int64_t dim = 0; dim < indices.shape.rank(); ++dim) {
        if (hasIndexVectorDim && dim == I.gather_index_vector_dim) continue;
        scratch.indexCoordinates[(size_t)dim] = scratch.outputCoordinates[
            (size_t)scratch.batchOutputDims[batchIndex++]];
    }

    for (size_t k = 0; k < I.gather_operand_batching_dims.size(); ++k) {
        scratch.operandCoordinates[(size_t)I.gather_operand_batching_dims[k]] =
            scratch.indexCoordinates[(size_t)I.gather_start_indices_batching_dims[k]];
    }

    const int64_t indexVectorLength = hasIndexVectorDim
        ? indices.shape.dims[(size_t)I.gather_index_vector_dim] : 1;
    for (int64_t k = 0; k < indexVectorLength; ++k) {
        if (hasIndexVectorDim)
            scratch.indexCoordinates[(size_t)I.gather_index_vector_dim] = k;
        const int64_t dim = I.gather_start_map[(size_t)k];
        const int64_t maxStart = operand.shape.dims[(size_t)dim] -
                                 I.gather_slice_sizes[(size_t)dim];
        const size_t linearIndex = (size_t)encode(scratch.indexCoordinates, scratch.indexStrides);
        scratch.operandCoordinates[(size_t)dim] =
            clampIndexStart(indices, linearIndex, maxStart);
    }

    scratch.collapsedOperandDims.assign(operand.shape.dims.size(), 0);
    for (int64_t dim : I.gather_collapsed)
        scratch.collapsedOperandDims[(size_t)dim] = 1;
    for (int64_t dim : I.gather_operand_batching_dims)
        scratch.collapsedOperandDims[(size_t)dim] = 1;
    size_t offsetIndex = 0;
    for (int64_t dim = 0; dim < operand.shape.rank(); ++dim) {
        if (scratch.collapsedOperandDims[(size_t)dim]) continue;
        const int64_t outputDim = I.gather_offset_dims[offsetIndex++];
        scratch.operandCoordinates[(size_t)dim] +=
            scratch.outputCoordinates[(size_t)outputDim];
    }
    return encode(scratch.operandCoordinates, scratch.operandStrides);
}

bool padInputIndex(const HloInstruction& I, const Shape& inputShape,
                   int64_t outputIndex, int64_t& inputIndex) {
    const auto inputStrides = rowMajorStrides(inputShape);
    const auto outputStrides = rowMajorStrides(I.shape);
    std::vector<int64_t> coordinates(I.shape.rank());
    decode(outputIndex, outputStrides, coordinates);
    inputIndex = 0;
    for (int64_t d = 0; d < I.shape.rank(); ++d) {
        const int64_t position = coordinates[(size_t)d] - I.pad_low[(size_t)d];
        if (position < 0 || inputShape.dims[(size_t)d] == 0) return false;
        int64_t inputCoordinate = 0;
        if (inputShape.dims[(size_t)d] == 1) {
            if (position != 0) return false;
        } else {
            const int64_t step = I.pad_interior[(size_t)d] + 1;
            if (position % step != 0) return false;
            inputCoordinate = position / step;
            if (inputCoordinate >= inputShape.dims[(size_t)d]) return false;
        }
        inputIndex += inputCoordinate * inputStrides[(size_t)d];
    }
    return true;
}

bool hasFusionCompatibleOperands(const HloInstruction& I,
                                 const std::vector<HloInstruction>& instructions) {
    if (!isElementwiseFusionOp(I)) return false;
    auto shapeOf = [&](size_t operand) -> const Shape& {
        const int id = I.operands[operand];
        return instructions[(size_t)id].shape;
    };
    for (int operand : I.operands)
        if (operand < 0 || operand >= (int)instructions.size()) return false;

    switch (I.op) {
        case HloOp::Add: case HloOp::Subtract: case HloOp::Multiply:
        case HloOp::Divide: case HloOp::Maximum: case HloOp::Minimum:
        case HloOp::Power: case HloOp::Remainder: case HloOp::And: case HloOp::Or: case HloOp::Xor:
        case HloOp::Compare:
            return shapeOf(0) == I.shape && shapeOf(1) == I.shape;
        case HloOp::Select:
            return (shapeOf(0) == I.shape || shapeOf(0).numel() == 1) &&
                   (shapeOf(1) == I.shape || shapeOf(1).numel() == 1) &&
                   (shapeOf(2) == I.shape || shapeOf(2).numel() == 1);
        case HloOp::Reshape:
            return shapeOf(0).numel() == I.shape.numel();
        case HloOp::Slice:
            return hasValidSliceIndexMap(I, shapeOf(0));
        case HloOp::DynamicSlice:
            return hasValidDynamicSliceMap(I, instructions);
        case HloOp::Pad:
            return hasValidPadMap(I, shapeOf(0),
                I.operands.size() == 2 ? &shapeOf(1) : nullptr);
        case HloOp::Concatenate:
            return hasValidConcatenateMap(I, instructions);
        case HloOp::Gather:
            return hasValidGatherMap(I, instructions);
        case HloOp::Reverse: {
            if (!(shapeOf(0) == I.shape)) return false;
            std::vector<uint8_t> reversed(shapeOf(0).dims.size(), 0);
            for (int64_t dim : I.dimensions) {
                if (dim < 0 || dim >= shapeOf(0).rank() || reversed[(size_t)dim])
                    return false;
                reversed[(size_t)dim] = 1;
            }
            return true;
        }
        case HloOp::Transpose: {
            const Shape& input = shapeOf(0);
            if (input.rank() != I.shape.rank() ||
                I.dimensions.size() != (size_t)I.shape.rank()) return false;
            std::vector<uint8_t> mapped(input.dims.size(), 0);
            for (int64_t outputDim = 0; outputDim < I.shape.rank(); ++outputDim) {
                const int64_t inputDim = I.dimensions[(size_t)outputDim];
                if (inputDim < 0 || inputDim >= input.rank() || mapped[(size_t)inputDim] ||
                    input.dims[(size_t)inputDim] != I.shape.dims[(size_t)outputDim])
                    return false;
                mapped[(size_t)inputDim] = 1;
            }
            return true;
        }
        case HloOp::Broadcast: {
            const Shape& input = shapeOf(0);
            if (I.dimensions.size() != input.dims.size()) return false;
            std::vector<uint8_t> mapped(I.shape.dims.size(), 0);
            for (size_t k = 0; k < input.dims.size(); ++k) {
                const int64_t outDim = I.dimensions[k];
                if (outDim < 0 || outDim >= I.shape.rank() || mapped[(size_t)outDim])
                    return false;
                mapped[(size_t)outDim] = 1;
                if (input.dims[k] != 1 && input.dims[k] != I.shape.dims[(size_t)outDim])
                    return false;
            }
            return true;
        }
        default:
            return shapeOf(0) == I.shape;
    }
}

bool hasValidDynamicUpdateSliceMap(const HloInstruction& I,
                                   const std::vector<HloInstruction>& instructions) {
    if (I.operands.size() < 2) return false;
    const Shape& input = instructions[(size_t)I.operands[0]].shape;
    const Shape& update = instructions[(size_t)I.operands[1]].shape;
    const size_t rank = input.dims.size();
    if (!(I.shape == input) || update.dims.size() != rank || I.operands.size() != rank + 2)
        return false;
    for (size_t dim = 0; dim < rank; ++dim) {
        if (input.dims[dim] < 0 || update.dims[dim] < 0 ||
            update.dims[dim] > input.dims[dim] ||
            instructions[(size_t)I.operands[dim + 2]].shape.numel() != 1)
            return false;
    }
    return true;
}

bool inferExactIntegerTypes(const std::vector<HloInstruction>& instructions,
                            std::vector<DType>& exactTypes, std::string& error) {
    exactTypes.assign(instructions.size(), DType::F32);
    auto sameExactType = [&](const HloInstruction& I,
                             const std::vector<size_t>& operands,
                             DType& result) {
        bool found = false;
        result = DType::F32;
        for (size_t operand : operands) {
            if (operand >= I.operands.size()) return false;
            const int value = I.operands[operand];
            const DType type = exactTypes[(size_t)value];
            if (!isIndexIntegerType(type)) return false;
            if (found && result != type) return false;
            found = true;
            result = type;
        }
        return found;
    };
    auto rejectExactInput = [&](size_t instruction, size_t operand) {
        error = "integer index at instruction " + std::to_string(instructions[instruction].operands[operand]) +
                " reaches unsupported HLO operand " + std::to_string(operand) +
                " of instruction " + std::to_string(instruction);
        return false;
    };

    for (size_t index = 0; index < instructions.size(); ++index) {
        const HloInstruction& I = instructions[index];
        for (int operand : I.operands) {
            if (operand < 0 || static_cast<size_t>(operand) >= index) {
                error = "instruction " + std::to_string(index) +
                        " has an invalid operand while checking exact integer values";
                return false;
            }
        }
        if (I.op == HloOp::Parameter && isIndexIntegerType(I.param_dtype)) {
            exactTypes[index] = I.param_dtype;
            continue;
        }
        if (I.op == HloOp::Constant && isIndexIntegerType(I.literal.dtype)) {
            if (!(I.literal.shape == I.shape) ||
                I.literal.numel() != I.shape.numel()) {
                error = "integer constant at instruction " + std::to_string(index) +
                        " has a payload size that does not match its shape";
                return false;
            }
            exactTypes[index] = I.literal.dtype;
            continue;
        }

        auto inputType = [&](size_t operand) {
            return exactTypes[(size_t)I.operands[operand]];
        };
        auto anyExactOperand = [&]() {
            for (size_t operand = 0; operand < I.operands.size(); ++operand)
                if (isIndexIntegerType(inputType(operand))) return true;
            return false;
        };
        DType outputType = DType::F32;
        switch (I.op) {
            case HloOp::Broadcast: case HloOp::Reshape: case HloOp::Transpose:
            case HloOp::Slice: case HloOp::Reverse:
                if (I.operands.size() == 1 && isIndexIntegerType(inputType(0))) {
                    if (!hasFusionCompatibleOperands(I, instructions)) {
                        error = "invalid integer index layout map at instruction " +
                                std::to_string(index);
                        return false;
                    }
                    outputType = inputType(0);
                }
                break;
            case HloOp::DynamicSlice:
                if (anyExactOperand()) {
                    if (!hasValidDynamicSliceMap(I, instructions)) {
                        error = "invalid integer DynamicSlice map at instruction " +
                                std::to_string(index);
                        return false;
                    }
                    if (isIndexIntegerType(inputType(0))) outputType = inputType(0);
                }
                break;
            case HloOp::DynamicUpdateSlice: {
                const bool inputExact = I.operands.size() > 0 &&
                    isIndexIntegerType(inputType(0));
                const bool updateExact = I.operands.size() > 1 &&
                    isIndexIntegerType(inputType(1));
                bool startsExact = false;
                for (size_t operand = 2; operand < I.operands.size(); ++operand)
                    startsExact |= isIndexIntegerType(inputType(operand));
                if (inputExact || updateExact) {
                    if (!inputExact || !updateExact || inputType(0) != inputType(1) ||
                        !hasValidDynamicUpdateSliceMap(I, instructions)) {
                        error = "integer DynamicUpdateSlice requires matching data types and valid maps";
                        return false;
                    }
                    outputType = inputType(0);
                } else if (startsExact && !hasValidDynamicUpdateSliceMap(I, instructions)) {
                    error = "invalid integer DynamicUpdateSlice start map";
                    return false;
                }
                break;
            }
            case HloOp::Concatenate:
                if (anyExactOperand()) {
                    std::vector<size_t> operands(I.operands.size());
                    for (size_t operand = 0; operand < operands.size(); ++operand)
                        operands[operand] = operand;
                    if (!sameExactType(I, operands, outputType) ||
                        !hasValidConcatenateMap(I, instructions)) {
                        error = "integer Concatenate inputs must share one type and a valid map";
                        return false;
                    }
                }
                break;
            case HloOp::Pad:
                if (anyExactOperand()) {
                    if (I.operands.size() != 2 ||
                        !sameExactType(I, {0, 1}, outputType) ||
                        !hasValidPadMap(I, instructions[(size_t)I.operands[0]].shape,
                                        &instructions[(size_t)I.operands[1]].shape)) {
                        error = "integer Pad input and fill value must share one type and a valid map";
                        return false;
                    }
                }
                break;
            case HloOp::Select:
                if (anyExactOperand()) {
                    if (isIndexIntegerType(inputType(0)) ||
                        !sameExactType(I, {1, 2}, outputType) ||
                        !hasFusionCompatibleOperands(I, instructions)) {
                        error = "integer Select branches must share one type and a valid map";
                        return false;
                    }
                }
                break;
            case HloOp::Gather:
                if (I.operands.size() == 2 && isIndexIntegerType(inputType(0)))
                    outputType = inputType(0);
                break;
            // Integer arithmetic with explicit integer semantics (exactIntegerArithmetic):
            // both operands exact integers of one type; mixing with float stays rejected.
            case HloOp::Add: case HloOp::Subtract: case HloOp::Multiply: case HloOp::Divide:
            case HloOp::Remainder: case HloOp::Maximum: case HloOp::Minimum: case HloOp::Compare:
            case HloOp::And: case HloOp::Or: case HloOp::Xor:   // bitwise on integers (boolean on 0 / 1 floats)
                if (anyExactOperand()) {
                    DType t = DType::F32;
                    if (I.operands.size() != 2 || !sameExactType(I, {0, 1}, t) ||
                        !(instructions[(size_t)I.operands[0]].shape == instructions[(size_t)I.operands[1]].shape)) {
                        error = "integer arithmetic at instruction " + std::to_string(index) +
                                " needs two integer operands of one type and shape";
                        return false;
                    }
                    if (I.op != HloOp::Compare) outputType = t;   // Compare gives a 0 / 1 predicate
                }
                break;
            case HloOp::Negate: case HloOp::Abs: case HloOp::Sign: case HloOp::Not:
                if (I.operands.size() == 1 && isIndexIntegerType(inputType(0))) outputType = inputType(0);
                break;
            case HloOp::Tuple:     // carries its elements' exact values (multi-output roots)
                break;
            case HloOp::GetTupleElement:   // of a Tuple or a While: that element's type
                if (I.operands.size() == 1) {
                    const HloInstruction& T = instructions[(size_t)I.operands[0]];
                    if ((T.op == HloOp::Tuple || T.op == HloOp::While || T.op == HloOp::Sort ||
                         T.op == HloOp::ReduceGeneral) && I.gte_index >= 0 &&
                        I.gte_index < (int64_t)T.operands.size())
                        outputType = exactTypes[(size_t)T.operands[(size_t)I.gte_index]];
                }
                break;
            case HloOp::While: {
                // A carried element may be an exact integer when the condition's and the
                // body's parameter for it are declared that type and the body yields it
                // with that type (a float element stays float everywhere).
                if (I.subs.size() < 2 || !I.subs[0] || !I.subs[1]) break;
                const HloModule& cond = *I.subs[0];
                const HloModule& body = *I.subs[1];
                std::vector<DType> bodyTypes, condTypes;
                std::string subErr;
                if (!body.exactTypes(bodyTypes, subErr) || !cond.exactTypes(condTypes, subErr)) {
                    error = "While at instruction " + std::to_string(index) + ": " + subErr;
                    return false;
                }
                auto paramType = [](const HloModule& m, size_t k) {
                    for (size_t j = 0; j < m.size(); ++j) {
                        const HloInstruction& P = m.instr((int)j);
                        if (P.op == HloOp::Parameter && P.param_index == (int64_t)k) return P.param_dtype;
                    }
                    return DType::F32;
                };
                const int root = body.root();
                const HloInstruction& R = body.instr(root);
                for (size_t k = 0; k < I.operands.size(); ++k) {
                    const DType carried = inputType(k);
                    DType yielded = DType::F32;
                    if (R.op == HloOp::Tuple) { if (k < R.operands.size()) yielded = bodyTypes[(size_t)R.operands[k]]; }
                    else if (k == 0) yielded = bodyTypes[(size_t)root];
                    if (paramType(body, k) != carried || paramType(cond, k) != carried || yielded != carried) {
                        error = "While at instruction " + std::to_string(index) + ": carried element " + std::to_string(k) +
                                " changes between exact integer and float across the loop";
                        return false;
                    }
                }
                outputType = I.operands.empty() ? DType::F32 : inputType(0);
                break;
            }
            case HloOp::Sort: case HloOp::ReduceGeneral: {
                // Sort: operand k's comparator parameters 2k, 2k+1 are its type and the
                // comparator yields a float predicate. ReduceGeneral (n inputs, then n
                // inits): init k matches input k; reducer parameters k and n + k are input
                // k's type and its k-th result is too. Results k are typed as input k
                // (GetTupleElement reads operand k's type).
                if (I.subs.empty() || !I.subs[0]) break;
                const HloModule& sub = *I.subs[0];
                std::vector<DType> subTypes;
                std::string subErr;
                if (!sub.exactTypes(subTypes, subErr)) {
                    error = "instruction " + std::to_string(index) + ": " + subErr;
                    return false;
                }
                auto paramType = [&](size_t k) {
                    for (size_t j = 0; j < sub.size(); ++j) {
                        const HloInstruction& P = sub.instr((int)j);
                        if (P.op == HloOp::Parameter && P.param_index == (int64_t)k) return P.param_dtype;
                    }
                    return DType::F32;
                };
                const bool sort = I.op == HloOp::Sort;
                const size_t n = sort ? I.operands.size() : I.operands.size() / 2;
                const int root = sub.root();
                bool ok = root >= 0;
                for (size_t k = 0; ok && k < n; ++k) {
                    const DType t = inputType(k);
                    if (sort) ok = paramType(2 * k) == t && paramType(2 * k + 1) == t;
                    else {
                        const HloInstruction& R = sub.instr(root);
                        const DType yielded = R.op == HloOp::Tuple ? (k < R.operands.size() ? subTypes[(size_t)R.operands[k]] : DType::F32)
                                                                   : (k == 0 ? subTypes[(size_t)root] : DType::F32);
                        ok = inputType(n + k) == t && paramType(k) == t && paramType(n + k) == t && yielded == t;
                    }
                }
                if (ok && sort) ok = !isIndexIntegerType(subTypes[(size_t)root]);
                if (!ok) {
                    error = std::string(sort ? "Sort" : "variadic Reduce") + " at instruction " + std::to_string(index) +
                            " declares an operand's exact integer type inconsistently in its " +
                            (sort ? "comparator" : "inits or reducer");
                    return false;
                }
                break;
            }
            case HloOp::ShiftLeft: case HloOp::ShiftRightArithmetic: case HloOp::ShiftRightLogical: {
                DType t = DType::F32;
                if (I.operands.size() != 2 || !sameExactType(I, {0, 1}, t)) {
                    error = "shift at instruction " + std::to_string(index) + " needs two integer operands of one type";
                    return false;
                }
                outputType = t;
                break;
            }
            case HloOp::BitcastConvert: {   // F32 <-> I32 / U32, or integer <-> integer of one width
                const DType in = I.operands.empty() ? DType::F32 : inputType(0);
                const int inBits = isIndexIntegerType(in) ? integerTypeBits(in) : 32;   // F32: 32
                const int outBits = isIndexIntegerType(I.param_dtype) ? integerTypeBits(I.param_dtype) : 32;
                const bool ok = inBits == outBits && (isIndexIntegerType(in) || isIndexIntegerType(I.param_dtype));
                if (!ok) {
                    error = "BitcastConvert at instruction " + std::to_string(index) +
                            " must reinterpret bits between types of one width (F32 <-> I32 / U32, "
                            "or two integer types)";
                    return false;
                }
                outputType = isIndexIntegerType(I.param_dtype) ? I.param_dtype : DType::F32;
                break;
            }
            case HloOp::Convert:   // from anything; integer exactly when the target is
                if (isIndexIntegerType(I.param_dtype)) outputType = I.param_dtype;
                break;
            case HloOp::Reduce:    // integer sum / prod / max / min with integer semantics
                if (I.operands.size() == 1 && isIndexIntegerType(inputType(0))) outputType = inputType(0);
                break;
            case HloOp::Scatter:
                for (size_t operand = 0; operand < I.operands.size(); ++operand)
                    if (isIndexIntegerType(inputType(operand)) && operand != 1)
                        return rejectExactInput(index, operand);
                break;
            default:
                for (size_t operand = 0; operand < I.operands.size(); ++operand)
                    if (isIndexIntegerType(inputType(operand)))
                        return rejectExactInput(index, operand);
                break;
        }
        exactTypes[index] = outputType;
    }
    return true;
}

int64_t fusedOperandIndex(const HloInstruction& consumer,
                          const Shape& inputShape, int64_t outputIndex,
                          const std::vector<Literal>& values, size_t operandIndex) {
    if (consumer.op == HloOp::Transpose) {
        int64_t inputIndex = 0;
        for (int64_t outputDim = 0; outputDim < consumer.shape.rank(); ++outputDim) {
            int64_t outputStride = 1;
            for (int64_t d = outputDim + 1; d < consumer.shape.rank(); ++d)
                outputStride *= consumer.shape.dims[(size_t)d];
            const int64_t coordinate =
                (outputIndex / outputStride) % consumer.shape.dims[(size_t)outputDim];
            const int64_t inputDim = consumer.dimensions[(size_t)outputDim];
            int64_t inputStride = 1;
            for (int64_t d = inputDim + 1; d < inputShape.rank(); ++d)
                inputStride *= inputShape.dims[(size_t)d];
            inputIndex += coordinate * inputStride;
        }
        return inputIndex;
    }
    if (consumer.op == HloOp::Broadcast) {
        int64_t inputIndex = 0;
        for (size_t inputDim = 0; inputDim < inputShape.dims.size(); ++inputDim) {
            if (inputShape.dims[inputDim] == 1) continue;
            const int64_t outputDim = consumer.dimensions[inputDim];
            int64_t outputStride = 1;
            for (int64_t d = outputDim + 1; d < consumer.shape.rank(); ++d)
                outputStride *= consumer.shape.dims[(size_t)d];
            const int64_t coordinate =
                (outputIndex / outputStride) % consumer.shape.dims[(size_t)outputDim];
            int64_t inputStride = 1;
            for (int64_t d = (int64_t)inputDim + 1; d < inputShape.rank(); ++d)
                inputStride *= inputShape.dims[(size_t)d];
            inputIndex += coordinate * inputStride;
        }
        return inputIndex;
    }
    if (consumer.op == HloOp::Slice) {
        const auto inputStrides = rowMajorStrides(inputShape);
        const auto outputStrides = rowMajorStrides(consumer.shape);
        int64_t inputIndex = 0;
        for (int64_t d = 0; d < consumer.shape.rank(); ++d) {
            const int64_t coordinate =
                (outputIndex / outputStrides[(size_t)d]) % consumer.shape.dims[(size_t)d];
            const int64_t inputCoordinate = consumer.slice_starts[(size_t)d] +
                coordinate * consumer.slice_strides[(size_t)d];
            inputIndex += inputCoordinate * inputStrides[(size_t)d];
        }
        return inputIndex;
    }
    if (consumer.op == HloOp::Reverse) {
        const auto strides = rowMajorStrides(inputShape);
        std::vector<int64_t> coordinates(inputShape.rank());
        decode(outputIndex, strides, coordinates);
        for (int64_t dim : consumer.dimensions)
            coordinates[(size_t)dim] = inputShape.dims[(size_t)dim] - 1 -
                                        coordinates[(size_t)dim];
        return encode(coordinates, strides);
    }
    if (consumer.op == HloOp::DynamicSlice && operandIndex == 0) {
        const auto inputStrides = rowMajorStrides(inputShape);
        const auto outputStrides = rowMajorStrides(consumer.shape);
        int64_t inputIndex = 0;
        for (int64_t d = 0; d < consumer.shape.rank(); ++d) {
            const int64_t coordinate =
                (outputIndex / outputStrides[(size_t)d]) % consumer.shape.dims[(size_t)d];
            const int64_t maxStart = inputShape.dims[(size_t)d] - consumer.dyn_slice_sizes[(size_t)d];
            const Literal& startValue = values[(size_t)consumer.operands[(size_t)d + 1]];
            const int64_t start = std::max<int64_t>(0, std::min(
                requestedIndexValue(startValue, 0), maxStart));
            inputIndex += (start + coordinate) * inputStrides[(size_t)d];
        }
        return inputIndex;
    }
    if (consumer.op == HloOp::Pad && operandIndex == 0) {
        int64_t inputIndex = 0;
        return padInputIndex(consumer, inputShape, outputIndex, inputIndex)
            ? inputIndex : 0;
    }
    if (inputShape == consumer.shape || consumer.op == HloOp::Reshape)
        return outputIndex;
    // Select's scalar predicate/branch semantics are also used by the ordinary
    // evaluator for one-element operands of any rank.
    return inputShape.numel() == 1 ? 0 : outputIndex;
}

std::pair<int, int64_t> concatenateSourceIndex(const HloInstruction& I,
                                               const std::vector<Literal>& values,
                                               int64_t outputIndex) {
    if (I.shape.rank() == 0 || I.concat_dim < 0 || I.concat_dim >= I.shape.rank())
        throw std::runtime_error("invalid concatenate mapping");
    int64_t inner = 1;
    for (int64_t dim = I.concat_dim + 1; dim < I.shape.rank(); ++dim)
        inner *= I.shape.dims[(size_t)dim];
    const int64_t outputExtent = I.shape.dims[(size_t)I.concat_dim];
    if (inner <= 0 || outputExtent <= 0)
        throw std::runtime_error("concatenate mapping has an empty output axis");
    const int64_t axisCoordinate = (outputIndex / inner) % outputExtent;
    const int64_t outerIndex = outputIndex / (outputExtent * inner);
    const int64_t innerIndex = outputIndex % inner;
    int64_t axisOffset = 0;
    for (int input : I.operands) {
        const int64_t inputExtent = values[(size_t)input].shape.dims[(size_t)I.concat_dim];
        if (axisCoordinate < axisOffset + inputExtent) {
            const int64_t inputIndex =
                (outerIndex * inputExtent + axisCoordinate - axisOffset) * inner + innerIndex;
            return {input, inputIndex};
        }
        axisOffset += inputExtent;
    }
    throw std::runtime_error("concatenate index is outside its operands");
}

// Exact integer types: I8 / U8, I16 / U16, I32 / U32 and I64 / U64 are 8 to 64 bits wide;
// the I types are signed. A payload entry holds the value (U64: its bit pattern). canon() maps a bit pattern to the
// payload value of type t (wrapping to its width); comparisons are signed or unsigned by
// type; the float view of a value is the (rounded) number it stands for.
// Element i of `a` as a scalar literal; an exact integer element keeps its exact value
// and type (comparator / reducer parameters of Sort and variadic Reduce).
Literal elementScalar(const Literal& a, size_t i) {
    Literal s = Literal::scalar(a.data[i]);
    if (a.hasExactIntegerPayload()) s.setExactIntegerValues(a.exactIntegerType(), {a.exactIntegerAt(i)});
    return s;
}

struct IntType {
    DType t;
    unsigned width() const { return (unsigned)integerTypeBits(t); }
    bool isSigned() const { return !isUnsignedIntegerType(t); }
    // the payload of the low width() bits: sign- or zero-extended (U64: the bits)
    int64_t canon(uint64_t bits) const {
        const unsigned w = width();
        if (w == 64) return (int64_t)bits;
        const uint64_t low = bits & ((1ULL << w) - 1);
        if (!isSigned()) return (int64_t)low;
        const uint64_t sign = 1ULL << (w - 1);
        return (int64_t)(low ^ sign) - (int64_t)sign;
    }
    bool less(int64_t x, int64_t y) const { return isSigned() ? x < y : (uint64_t)x < (uint64_t)y; }
    float toFloat(int64_t v) const { return exactIntegerToFloat(v, t); }
};

// Float -> integer type `to`: truncate toward zero, saturate at the type's range, NaN -> 0
// (XLA's saturating conversion); returns the payload value.
int64_t saturateToInteger(float f, DType to) {
    if (std::isnan(f)) return 0;
    if (integerTypeBits(to) < 32) {   // 8 / 16-bit: every bound is exact in float
        int64_t lo = 0, hi = 0;
        integerPayloadRange(to, lo, hi);
        if (f >= (float)hi) return hi;
        if (f <= (float)lo) return lo;
        return (int64_t)std::trunc(f);
    }
    switch (to) {
        case DType::I32:
            if (f >= 2147483648.0f) return std::numeric_limits<int32_t>::max();
            if (f <= -2147483648.0f) return std::numeric_limits<int32_t>::min();
            return (int64_t)std::trunc(f);
        case DType::U32:
            if (f >= 4294967296.0f) return (int64_t)std::numeric_limits<uint32_t>::max();
            if (f <= 0.0f) return 0;
            return (int64_t)std::trunc(f);
        case DType::U64:
            if (f >= 18446744073709551616.0f) return (int64_t)std::numeric_limits<uint64_t>::max();
            if (f <= 0.0f) return 0;
            return (int64_t)(uint64_t)std::trunc(f);
        default:
            if (f >= 9223372036854775808.0f) return std::numeric_limits<int64_t>::max();
            if (f <= -9223372036854775808.0f) return std::numeric_limits<int64_t>::min();
            return (int64_t)std::trunc(f);
    }
}

// Integer operations on exact integer operands, computed from the payload with the type's
// width and signedness: + - * wrap (two's complement); / truncates toward zero with
// x / 0 = all ones (-1 signed, the maximum unsigned) and MIN / -1 = MIN; % truncates with
// x % 0 = x and MIN % -1 = 0 (XLA's CPU results); And / Or / Xor / Not bitwise; max / min /
// Compare signed or unsigned by type; shifts by an amount >= the width give 0 (the sign
// for an arithmetic right shift); Convert wraps / sign-extends between integer types and
// saturates from float; Reduce accumulates with the same rules. Returns false for other
// instructions.
bool exactIntegerArithmetic(const HloInstruction& I, const std::vector<Literal>& vals, Literal& out) {
    if (I.op == HloOp::Convert) {
        const Literal& a = vals[(size_t)I.operands[0]];
        const bool srcExact = a.hasExactIntegerPayload();
        const IntType src{srcExact ? a.exactIntegerType() : DType::F32};
        const int64_t n = out.shape.numel();
        if (!isIndexIntegerType(I.param_dtype)) {   // to float: the value
            for (int64_t i = 0; i < n; ++i)
                out.data[(size_t)i] = srcExact ? src.toFloat(a.exactIntegerAt((size_t)i)) : a.data[(size_t)i];
            return true;
        }
        const IntType dst{I.param_dtype};
        std::vector<int64_t> r((size_t)n);
        for (int64_t i = 0; i < n; ++i) {
            const int64_t v = srcExact ? dst.canon((uint64_t)a.exactIntegerAt((size_t)i))   // the bits, rewrapped
                                       : saturateToInteger(a.data[(size_t)i], I.param_dtype);
            r[(size_t)i] = v;
            out.data[(size_t)i] = dst.toFloat(v);
        }
        out.setExactIntegerValues(I.param_dtype, std::move(r));
        return true;
    }
    if (I.op == HloOp::BitcastConvert) {   // F32 <-> I32 / U32, or integer <-> integer of one width
        const Literal& a = vals[(size_t)I.operands[0]];
        const int64_t n = out.shape.numel();
        if (a.hasExactIntegerPayload() && isIndexIntegerType(I.param_dtype)) {   // same width: rewrap the bits
            const IntType dst{I.param_dtype};
            std::vector<int64_t> r((size_t)n);
            for (int64_t i = 0; i < n; ++i) {
                r[(size_t)i] = dst.canon((uint64_t)a.exactIntegerAt((size_t)i));
                out.data[(size_t)i] = dst.toFloat(r[(size_t)i]);
            }
            out.setExactIntegerValues(I.param_dtype, std::move(r));
        } else if (isIndexIntegerType(I.param_dtype)) {
            const IntType dst{I.param_dtype};
            std::vector<int64_t> r((size_t)n);
            for (int64_t i = 0; i < n; ++i) {
                uint32_t bits; std::memcpy(&bits, &a.data[(size_t)i], 4);
                r[(size_t)i] = dst.canon(bits);
                out.data[(size_t)i] = dst.toFloat(r[(size_t)i]);
            }
            out.setExactIntegerValues(I.param_dtype, std::move(r));
        } else {
            for (int64_t i = 0; i < n; ++i) {
                const uint32_t bits = (uint32_t)(uint64_t)a.exactIntegerAt((size_t)i);
                std::memcpy(&out.data[(size_t)i], &bits, 4);
            }
        }
        return true;
    }
    if (I.op == HloOp::ShiftLeft || I.op == HloOp::ShiftRightArithmetic || I.op == HloOp::ShiftRightLogical) {
        const Literal& a = vals[(size_t)I.operands[0]];
        const Literal& b = vals[(size_t)I.operands[1]];
        const IntType T{a.exactIntegerType()};
        const unsigned w = T.width();
        const uint64_t mask = w == 64 ? ~0ULL : (1ULL << w) - 1;
        const int64_t n = out.shape.numel();
        std::vector<int64_t> r((size_t)n);
        for (int64_t i = 0; i < n; ++i) {
            const uint64_t bits = (uint64_t)a.exactIntegerAt((size_t)i) & mask;
            const uint64_t s = (uint64_t)b.exactIntegerAt((size_t)i) & mask;   // the amount, unsigned
            uint64_t res;
            if (I.op == HloOp::ShiftLeft) res = s >= w ? 0 : (bits << s) & mask;
            else if (I.op == HloOp::ShiftRightLogical) res = s >= w ? 0 : bits >> s;
            else {   // arithmetic: on the signed value of the bits
                const int64_t sv = IntType{w == 64 ? DType::I64 : w == 32 ? DType::I32 : w == 16 ? DType::I16 : DType::I8}.canon(bits);
                res = (uint64_t)(s >= w ? (sv < 0 ? -1 : 0) : sv >> s) & mask;
            }
            r[(size_t)i] = T.canon(res);
            out.data[(size_t)i] = T.toFloat(r[(size_t)i]);
        }
        out.setExactIntegerValues(T.t, std::move(r));
        return true;
    }
    if (I.op == HloOp::Reduce) {
        const Literal& a = vals[(size_t)I.operands[0]];
        if (!a.hasExactIntegerPayload()) return false;
        const IntType T{a.exactIntegerType()};
        // the float init value as the type (an INT_MAX init rounds up in float: saturated)
        const int64_t init = saturateToInteger(I.init_value, T.t);
        const std::vector<int64_t>& dims = a.shape.dims;
        const int r = (int)dims.size();
        std::vector<bool> isRed((size_t)r, false);
        for (int64_t d : I.dimensions) isRed[(size_t)d] = true;
        std::vector<int64_t> ostr((size_t)r, 0);
        for (int64_t d = r - 1, st = 1; d >= 0; --d)
            if (!isRed[(size_t)d]) { ostr[(size_t)d] = st; st *= dims[(size_t)d]; }
        std::vector<int64_t> acc((size_t)out.shape.numel(), init), c((size_t)r, 0);
        const std::string& k = I.reduce_kind;
        const int64_t n = a.shape.numel();
        int64_t o = 0;
        for (int64_t i = 0; i < n; ++i) {   // row-major input, output offset kept incrementally
            const int64_t x = a.exactIntegerAt((size_t)i);
            int64_t& y = acc[(size_t)o];
            if (k == "sum") y = T.canon((uint64_t)y + (uint64_t)x);
            else if (k == "prod") y = T.canon((uint64_t)y * (uint64_t)x);
            else if (k == "max") y = T.less(y, x) ? x : y;
            else if (k == "min") y = T.less(x, y) ? x : y;
            else throw std::runtime_error("bad reduce kind: " + k);
            for (int d = r - 1; d >= 0; --d) {
                o += ostr[(size_t)d];
                if (++c[(size_t)d] < dims[(size_t)d]) break;
                o -= ostr[(size_t)d] * dims[(size_t)d];
                c[(size_t)d] = 0;
            }
        }
        for (size_t q = 0; q < acc.size(); ++q) out.data[q] = T.toFloat(acc[q]);
        out.setExactIntegerValues(T.t, std::move(acc));
        return true;
    }
    switch (I.op) {
        case HloOp::Add: case HloOp::Subtract: case HloOp::Multiply: case HloOp::Divide:
        case HloOp::Remainder: case HloOp::Maximum: case HloOp::Minimum: case HloOp::Compare:
        case HloOp::And: case HloOp::Or: case HloOp::Xor:
        case HloOp::Negate: case HloOp::Abs: case HloOp::Sign: case HloOp::Not: break;
        default: return false;
    }
    if (I.operands.empty()) return false;
    const Literal& a = vals[(size_t)I.operands[0]];
    if (!a.hasExactIntegerPayload()) return false;
    const IntType T{a.exactIntegerType()};
    const bool unary = I.op == HloOp::Negate || I.op == HloOp::Abs || I.op == HloOp::Sign || I.op == HloOp::Not;
    const Literal* b = nullptr;
    if (!unary) {
        if (I.operands.size() != 2) return false;
        b = &vals[(size_t)I.operands[1]];
        if (!b->hasExactIntegerPayload() || b->exactIntegerType() != T.t) return false;
    }
    const bool sgn = T.isSigned();
    const int64_t minV = T.canon(1ULL << (T.width() - 1));   // the signed minimum
    const int64_t n = out.shape.numel();
    std::vector<int64_t> r((size_t)n);
    for (int64_t i = 0; i < n; ++i) {
        const int64_t x = a.exactIntegerAt((size_t)i);
        const int64_t y = b ? b->exactIntegerAt((size_t)i) : 0;
        const uint64_t ux = (uint64_t)x, uy = (uint64_t)y;
        switch (I.op) {
            case HloOp::Add: r[(size_t)i] = T.canon(ux + uy); break;
            case HloOp::Subtract: r[(size_t)i] = T.canon(ux - uy); break;
            case HloOp::Multiply: r[(size_t)i] = T.canon(ux * uy); break;
            case HloOp::Divide:
                r[(size_t)i] = y == 0 ? T.canon(~0ULL)
                             : sgn ? ((x == minV && y == -1) ? minV : x / y) : T.canon(ux / uy);
                break;
            case HloOp::Remainder:
                r[(size_t)i] = y == 0 ? x : sgn ? ((x == minV && y == -1) ? 0 : x % y) : T.canon(ux % uy);
                break;
            case HloOp::Maximum: r[(size_t)i] = T.less(x, y) ? y : x; break;
            case HloOp::Minimum: r[(size_t)i] = T.less(y, x) ? y : x; break;
            case HloOp::Negate: r[(size_t)i] = T.canon(0 - ux); break;
            case HloOp::Abs: r[(size_t)i] = (sgn && x < 0) ? T.canon(0 - ux) : x; break;
            case HloOp::Sign: r[(size_t)i] = sgn ? (x > 0) - (x < 0) : (x != 0); break;
            case HloOp::And: r[(size_t)i] = T.canon(ux & uy); break;   // bitwise
            case HloOp::Or: r[(size_t)i] = T.canon(ux | uy); break;
            case HloOp::Xor: r[(size_t)i] = T.canon(ux ^ uy); break;
            case HloOp::Not: r[(size_t)i] = T.canon(~ux); break;
            default: {   // Compare
                const std::string& d = I.compare_dir;
                const bool c = d == "GT" ? T.less(y, x) : d == "GE" ? !T.less(x, y) : d == "LT" ? T.less(x, y) :
                               d == "LE" ? !T.less(y, x) : d == "EQ" ? x == y : x != y;
                out.data[(size_t)i] = c ? 1.0f : 0.0f;
                continue;
            }
        }
        out.data[(size_t)i] = T.toFloat(r[(size_t)i]);
    }
    if (I.op != HloOp::Compare) out.setExactIntegerValues(T.t, std::move(r));
    return true;
}

void attachExactIntegerPayload(const HloInstruction& I,
                               const std::vector<Literal>& values,
                               Literal& output, DType sourceType) {
    if (!isIndexIntegerType(sourceType) ||
        (output.hasExactIntegerPayload() && I.op != HloOp::DynamicUpdateSlice))
        return;
    std::vector<int64_t> exact((size_t)output.shape.numel());
    switch (I.op) {
        case HloOp::Broadcast: case HloOp::Reshape: case HloOp::Transpose:
        case HloOp::Slice: case HloOp::Reverse: case HloOp::DynamicSlice: {
            const Literal& input = values[(size_t)I.operands[0]];
            for (int64_t element = 0; element < output.shape.numel(); ++element) {
                const int64_t inputIndex = fusedOperandIndex(
                    I, input.shape, element, values, 0);
                exact[(size_t)element] = input.exactIntegerAt((size_t)inputIndex);
            }
            break;
        }
        case HloOp::DynamicUpdateSlice: {
            const Literal& input = values[(size_t)I.operands[0]];
            const Literal& update = values[(size_t)I.operands[1]];
            for (int64_t element = 0; element < output.shape.numel(); ++element)
                exact[(size_t)element] = input.exactIntegerAt((size_t)element);
            const auto inputStrides = rowMajorStrides(input.shape);
            const auto updateStrides = rowMajorStrides(update.shape);
            const int rank = (int)input.shape.rank();
            std::vector<int64_t> start((size_t)rank), updateCoordinates((size_t)rank);
            for (int dim = 0; dim < rank; ++dim) {
                const int64_t maxStart = input.shape.dims[(size_t)dim] -
                                         update.shape.dims[(size_t)dim];
                start[(size_t)dim] = clampIndexStart(
                    values[(size_t)I.operands[(size_t)dim + 2]], 0, maxStart);
            }
            for (int64_t element = 0; element < update.shape.numel(); ++element) {
                decode(element, updateStrides, updateCoordinates);
                int64_t target = 0;
                for (int dim = 0; dim < rank; ++dim)
                    target += (start[(size_t)dim] + updateCoordinates[(size_t)dim]) *
                              inputStrides[(size_t)dim];
                exact[(size_t)target] = update.exactIntegerAt((size_t)element);
            }
            break;
        }
        case HloOp::Concatenate:
            for (int64_t element = 0; element < output.shape.numel(); ++element) {
                const auto source = concatenateSourceIndex(I, values, element);
                exact[(size_t)element] =
                    values[(size_t)source.first].exactIntegerAt((size_t)source.second);
            }
            break;
        case HloOp::Pad: {
            const Literal& input = values[(size_t)I.operands[0]];
            const Literal& fill = values[(size_t)I.operands[1]];
            for (int64_t element = 0; element < output.shape.numel(); ++element) {
                int64_t inputIndex = 0;
                exact[(size_t)element] = padInputIndex(I, input.shape, element, inputIndex)
                    ? input.exactIntegerAt((size_t)inputIndex)
                    : fill.exactIntegerAt(0);
            }
            break;
        }
        case HloOp::Select: {
            const Literal& predicate = values[(size_t)I.operands[0]];
            const Literal& onTrue = values[(size_t)I.operands[1]];
            const Literal& onFalse = values[(size_t)I.operands[2]];
            const bool scalarPredicate = predicate.data.size() == 1;
            for (int64_t element = 0; element < output.shape.numel(); ++element) {
                const bool chooseTrue = (scalarPredicate ? predicate.data[0]
                                                         : predicate.data[(size_t)element]) != 0.0f;
                const Literal& selected = chooseTrue ? onTrue : onFalse;
                const size_t selectedIndex = selected.shape.numel() == 1
                    ? 0 : (size_t)element;
                exact[(size_t)element] = selected.exactIntegerAt(selectedIndex);
            }
            break;
        }
        case HloOp::Gather: {
            const Literal& table = values[(size_t)I.operands[0]];
            for (int64_t element = 0; element < output.shape.numel(); ++element) {
                const int64_t tableIndex = gatherOperandIndex(I, values, element);
                exact[(size_t)element] = table.exactIntegerAt((size_t)tableIndex);
            }
            break;
        }
        default:
            throw std::runtime_error("exact integer payload propagation is unavailable for this HLO op");
    }
    output.setExactIntegerValues(sourceType, std::move(exact));
}

} // namespace

std::vector<Literal> HloModule::evaluateMulti(const std::vector<Literal>& params) const {
    return evaluateMultiImpl(params, /*enableElementwiseFusion=*/true);
}

Literal HloModule::evaluateUnfused(const std::vector<Literal>& params) const {
    auto results = evaluateMultiImpl(params, /*enableElementwiseFusion=*/false);
    if (results.empty()) throw std::runtime_error("HloModule produced no result");
    return std::move(results[0]);
}

std::vector<Literal> HloModule::evaluateMulti(std::vector<Literal>&& params) const {
    return evaluateMultiImpl(params, /*enableElementwiseFusion=*/true, &params);
}

Literal HloModule::evaluate(std::vector<Literal>&& params) const {
    auto r = evaluateMultiImpl(params, /*enableElementwiseFusion=*/true, &params);
    if (r.empty()) throw std::runtime_error("HloModule produced no result");
    return std::move(r[0]);
}

std::vector<Literal> HloModule::evaluateMultiImpl(
    const std::vector<Literal>& params, bool enableElementwiseFusion,
    std::vector<Literal>* owned) const {
    // A taken-over parameter is moved into its Parameter value only when exactly one
    // Parameter instruction reads that index (a second reader would find it moved).
    std::vector<int> paramReaders(owned ? params.size() : 0, 0);
    if (owned)
        for (const HloInstruction& J : instrs_)
            if (J.op == HloOp::Parameter && J.param_index >= 0 && J.param_index < (int)params.size())
                ++paramReaders[(size_t)J.param_index];
    std::vector<Literal> vals(instrs_.size());              // primary (element-0) value
    std::vector<std::vector<Literal>> multi(instrs_.size()); // full tuple for Tuple/While
    std::vector<DType> exactIndexTypes;
    std::string exactIndexError;
    if (!inferExactIntegerTypes(instrs_, exactIndexTypes, exactIndexError))
        throw std::runtime_error(exactIndexError);

    // Liveness for buffer reuse: every op produces a *fresh* output from reads of
    // its operands (no aliasing), so an operand's buffer is dead — and can be
    // freed — after the last instruction that reads it. This bounds peak memory
    // by the live set rather than the sum of all intermediates, which is what
    // lets deep/large models fit in limited RAM. last_use[v] = max index that
    // references v as an operand (the root is pinned).
    std::vector<int64_t> last_use(instrs_.size(), -1);
    for (size_t j = 0; j < instrs_.size(); ++j)
        for (int op : instrs_[j].operands)
            if (op >= 0 && op < (int)instrs_.size()) last_use[op] = (int64_t)j;
    if (root_ >= 0 && root_ < (int)instrs_.size()) last_use[root_] = (int64_t)instrs_.size();

    // Form single-use elementwise regions. A value with multiple consumers
    // remains materialized, while its producer may still fuse its own
    // single-use inputs. Layout changes are admitted only for explicit
    // Broadcast, Reshape, Transpose, Slice, Reverse, Pad, and Concatenate instructions
    // with valid maps.
    std::vector<std::vector<int>> consumers(instrs_.size());
    std::vector<int64_t> use_count(instrs_.size(), 0);
    for (size_t consumer = 0; consumer < instrs_.size(); ++consumer) {
        for (int operand : instrs_[consumer].operands) {
            if (operand >= 0 && operand < (int)instrs_.size()) {
                consumers[(size_t)operand].push_back((int)consumer);
                ++use_count[(size_t)operand];
            }
        }
    }
    std::vector<std::vector<int>> fusion_programs(instrs_.size());
    std::vector<int> fusion_owner(instrs_.size(), -1);
    std::vector<int> fusion_slot(instrs_.size(), -1);
    // A node reading an exact integer value computes on the integer payload, not in a
    // fused float program.
    auto exactOperand = [&](size_t id) {
        for (int op : instrs_[id].operands)
            if (op >= 0 && isIndexIntegerType(exactIndexTypes[(size_t)op])) return true;
        return false;
    };
    // Fusion regions are assigned consumers-first (reverse order): a node joins the region
    // of its consumers when they all belong to one region and
    //  - it has one use, through an edge that accepts its shape (fusionOperandAcceptsShape),
    //    which keeps a region a tree through layout maps; or
    //  - it has several uses, all by elementwise nodes of its shape that are themselves
    //    evaluated at the region root's indices — then every use asks for the same
    //    elements, and the node is computed once per block and shared (a DAG region:
    //    gelu(h), x * sigmoid(x), h * h).
    // Otherwise it roots a region of its own. fusion_aligned[id]: evaluated at its root's
    // indices (every edge to the root keeps the index).
    std::vector<uint8_t> fusion_aligned(instrs_.size(), 0);
    if (enableElementwiseFusion) {
        auto keepsIndex = [&](const HloInstruction& consumer, const Shape& operandShape) {
            switch (consumer.op) {
                case HloOp::Reshape: return true;
                case HloOp::Broadcast: case HloOp::Transpose: case HloOp::Slice: case HloOp::Reverse:
                case HloOp::DynamicSlice: case HloOp::Pad: case HloOp::Concatenate: case HloOp::Gather:
                    return false;
                default: return operandShape.dims == consumer.shape.dims;   // elementwise, same shape
            }
        };
        std::vector<int> owner(instrs_.size(), -1);
        for (size_t x = instrs_.size(); x-- > 0;) {
            const HloInstruction& X = instrs_[x];
            if (isIndexIntegerType(exactIndexTypes[x]) || exactOperand(x) ||
                !hasFusionCompatibleOperands(X, instrs_))
                continue;   // never fused
            int region = -1;
            bool joins = !consumers[x].empty() && (int)x != root_;
            for (int c : consumers[x]) {
                if (!joins) break;
                if (owner[(size_t)c] < 0) joins = false;
                else if (region < 0) region = owner[(size_t)c];
                else if (region != owner[(size_t)c]) joins = false;
            }
            bool aligned = false;
            if (joins && use_count[x] == 1) {
                const int c = consumers[x][0];
                const HloInstruction& C = instrs_[(size_t)c];
                const size_t operandIndex = (size_t)(std::find(C.operands.begin(), C.operands.end(), (int)x) -
                                                     C.operands.begin());
                joins = fusionOperandAcceptsShape(C, X.shape, operandIndex) &&
                        !(X.shape.numel() == 1 && instrs_[(size_t)region].shape.numel() != 1 && C.op == HloOp::Select);
                aligned = fusion_aligned[(size_t)c] && keepsIndex(C, X.shape);
            } else if (joins) {
                for (int c : consumers[x]) {
                    const HloInstruction& C = instrs_[(size_t)c];
                    joins = joins && fusion_aligned[(size_t)c] && isElementwiseFusionOp(C) &&
                            keepsIndex(C, X.shape) && C.op != HloOp::Reshape;
                }
                aligned = joins;
            }
            owner[x] = joins ? region : (int)x;
            fusion_aligned[x] = joins ? (uint8_t)aligned : (uint8_t)1;   // a root is at its own indices
        }
        for (size_t id = 0; id < instrs_.size(); ++id)
            if (owner[id] >= 0) fusion_programs[(size_t)owner[id]].push_back((int)id);   // ascending
        for (size_t root = 0; root < instrs_.size(); ++root) {
            std::vector<int>& program = fusion_programs[root];
            // (a lone node is worth the block path only when large: parallel blocks and
            // an in-place output instead of a serial pass into a fresh buffer)
            const HloOp rootOp = instrs_[root].op;
            const bool loneMath = rootOp != HloOp::Broadcast && rootOp != HloOp::Reshape && rootOp != HloOp::Transpose &&
                                  rootOp != HloOp::Slice && rootOp != HloOp::Reverse && rootOp != HloOp::DynamicSlice &&
                                  rootOp != HloOp::Pad && rootOp != HloOp::Concatenate && rootOp != HloOp::Gather;
            if (program.empty() || (program.size() == 1 && (!loneMath || instrs_[root].shape.numel() < 65536))) {
                program.clear();
                continue;
            }
            for (size_t slot = 0; slot < program.size(); ++slot) {
                fusion_owner[(size_t)program[slot]] = (int)root;
                fusion_slot[(size_t)program[slot]] = (int)slot;
            }
        }

        // A skipped intermediate no longer performs the read that used to be
        // its input's final use. Keep those external inputs alive through the
        // fused root, then use one release schedule for both fused and regular
        // instructions.
        for (size_t root = 0; root < fusion_programs.size(); ++root) {
            if (fusion_programs[root].empty()) continue;
            for (int id : fusion_programs[root]) {
                for (int operand : instrs_[(size_t)id].operands) {
                    if (fusion_owner[(size_t)operand] != (int)root)
                        last_use[(size_t)operand] =
                            std::max(last_use[(size_t)operand], (int64_t)root);
                }
            }
        }
    }

    std::vector<std::vector<int>> release_at(instrs_.size());
    for (size_t value = 0; value < last_use.size(); ++value) {
        if (last_use[value] >= 0 && last_use[value] < (int64_t)instrs_.size())
            release_at[(size_t)last_use[value]].push_back((int)value);
    }
    auto releaseValues = [&](size_t instruction) {
        for (int value : release_at[instruction]) {
            std::vector<float>().swap(vals[(size_t)value].data);
            std::vector<uint16_t>().swap(vals[(size_t)value].half);
            std::vector<uint8_t>().swap(vals[(size_t)value].quant);
            if (!multi[(size_t)value].empty()) std::vector<Literal>().swap(multi[(size_t)value]);
        }
    };

    // A fused region whose only consumer is a Reduce can be reduced as it is evaluated
    // (reduceOf[root] = that Reduce): the region is never materialized.
    std::vector<int> reduceOf(instrs_.size(), -1);
    std::vector<uint8_t> precomputed(instrs_.size(), 0);
    if (enableElementwiseFusion) {
        std::vector<int> users(instrs_.size(), 0), onlyUser(instrs_.size(), -1);
        for (size_t j = 0; j < instrs_.size(); ++j)
            for (int op : instrs_[j].operands)
                if (op >= 0 && op < (int)instrs_.size()) { ++users[(size_t)op]; onlyUser[(size_t)op] = (int)j; }
        for (size_t j = 0; j < instrs_.size(); ++j) {
            if (fusion_programs[j].empty() || users[j] != 1 || (int)j == root_) continue;
            const int r = onlyUser[j];
            const HloInstruction& R = instrs_[(size_t)r];
            if (R.op == HloOp::Reduce && R.operands.size() == 1 && R.operands[0] == (int)j &&
                !isIndexIntegerType(exactIndexTypes[j]) && !isIndexIntegerType(exactIndexTypes[(size_t)r]))
                reduceOf[j] = r;
        }
    }

    for (size_t idx = 0; idx < instrs_.size(); ++idx) {
        const HloInstruction& I = instrs_[idx];

        if (precomputed[idx]) {   // a Reduce computed with its fused input region
            releaseValues(idx);
            continue;
        }

        if (enableElementwiseFusion && fusion_owner[idx] >= 0 &&
            fusion_owner[idx] != (int)idx) {
            // The fused root computes this value directly; its former input
            // reads are reflected in the adjusted release schedule above.
            releaseValues(idx);
            continue;
        }

        if (enableElementwiseFusion && !fusion_programs[idx].empty()) {
            Literal out;
            out.shape = I.shape;
            const std::vector<int>& program = fusion_programs[idx];

            const int64_t elements = I.shape.numel();
            const bool largeEnough = elements > 0 &&
                elements >= (8192 + (int64_t)program.size() - 1) /
                            (int64_t)program.size();
            ThreadPool* pool = largeEnough ? &ThreadPool::global() : nullptr;
            const bool parallel = pool && pool->concurrency() > 1;
            const int64_t chunks = parallel
                ? std::min<int64_t>(elements, (int64_t)pool->concurrency() * 4) : 1;
            // (whole blocks per chunk: only a chunk's last block can be partial)
            const int64_t grain = ((elements + chunks - 1) / chunks + 255) / 256 * 256;
            // The region compiled to a block program. Every node is evaluated over the
            // index set its consumer needs: the root over a contiguous run of output
            // elements; an elementwise node's or a Reshape's fused operand over the same
            // set; a Broadcast / Transpose / Slice / Reverse / DynamicSlice operand over
            // that set mapped by the op's affine coordinate map (input index =
            // offset + Σ output coordinate · coefficient — fusedOperandIndex's map,
            // precomputed). A set is a contiguous range (base) or an explicit index list.
            // Pad, Concatenate and Gather read only materialized values (their operands
            // never fuse) and map each element as the per-element evaluator does. Values
            // are then computed child-first, B elements at a time, with the same
            // per-element operations — bit-identical to evaluating element by element.
            constexpr int64_t B = 256;
            const size_t S = program.size();
            enum class Kind : uint8_t { Elementwise, Identity, Affine, Pad, Concat, Gather };
            struct SlotPlan {
                Kind kind = Kind::Elementwise;
                int operandSlot[3] = {-1, -1, -1};   // fused operand k's slot, or -1
                std::vector<int64_t> dims, coef;     // Affine: the node's dims, input coefficients
                int64_t offset = 0;
            };
            std::vector<SlotPlan> plan(S);
            for (size_t slot = 0; slot < S; ++slot) {
                const HloInstruction& node = instrs_[(size_t)program[slot]];
                SlotPlan& P = plan[slot];
                for (size_t k = 0; k < node.operands.size() && k < 3; ++k)
                    if (fusion_owner[(size_t)node.operands[k]] == (int)idx)
                        P.operandSlot[k] = fusion_slot[(size_t)node.operands[k]];
                switch (node.op) {
                    case HloOp::Reshape: P.kind = Kind::Identity; continue;
                    case HloOp::Pad: P.kind = Kind::Pad; continue;
                    case HloOp::Concatenate: P.kind = Kind::Concat; continue;
                    case HloOp::Gather: P.kind = Kind::Gather; continue;
                    case HloOp::Broadcast: case HloOp::Transpose: case HloOp::Slice:
                    case HloOp::Reverse: case HloOp::DynamicSlice: break;
                    default: continue;   // elementwise
                }
                P.kind = Kind::Affine;
                const Shape& in = instrs_[(size_t)node.operands[0]].shape;
                const auto inSt = rowMajorStrides(in);
                const int64_t rank = node.shape.rank();
                P.dims = node.shape.dims;
                P.coef.assign((size_t)rank, 0);
                if (node.op == HloOp::Transpose) {
                    for (int64_t d = 0; d < rank; ++d) P.coef[(size_t)d] = inSt[(size_t)node.dimensions[(size_t)d]];
                } else if (node.op == HloOp::Broadcast) {
                    for (size_t d = 0; d < in.dims.size(); ++d)
                        if (in.dims[d] != 1) P.coef[(size_t)node.dimensions[d]] = inSt[d];
                } else if (node.op == HloOp::Slice) {
                    for (int64_t d = 0; d < rank; ++d) {
                        P.coef[(size_t)d] = node.slice_strides[(size_t)d] * inSt[(size_t)d];
                        P.offset += node.slice_starts[(size_t)d] * inSt[(size_t)d];
                    }
                } else if (node.op == HloOp::Reverse) {
                    for (int64_t d = 0; d < rank; ++d) P.coef[(size_t)d] = inSt[(size_t)d];
                    for (int64_t d : node.dimensions) {
                        P.coef[(size_t)d] = -inSt[(size_t)d];
                        P.offset += (in.dims[(size_t)d] - 1) * inSt[(size_t)d];
                    }
                } else {   // DynamicSlice: starts read from their (materialized) scalars, clamped
                    for (int64_t d = 0; d < rank; ++d) {
                        P.coef[(size_t)d] = inSt[(size_t)d];
                        const int64_t maxStart = in.dims[(size_t)d] - node.dyn_slice_sizes[(size_t)d];
                        const int64_t start = std::max<int64_t>(0, std::min(
                            requestedIndexValue(vals[(size_t)node.operands[(size_t)d + 1]], 0), maxStart));
                        P.offset += start * inSt[(size_t)d];
                    }
                }
            }
            struct Scratch {
                std::vector<float> val, leaf;      // S·B node values; 3·B leaf operands
                std::vector<int64_t> index, map;   // S·B explicit index sets; B mapped indices
                std::vector<const float*> vp;      // each slot's values
                std::vector<const int64_t*> ip;    // each slot's index list (null: contiguous)
                std::vector<int64_t> base;         // each slot's contiguous base
                std::vector<float> gather;         // native groups' gathered inputs (B each)
                std::vector<const float*> in;      // a native group's input pointers
                Scratch(size_t slots)
                    : val(slots * (size_t)B), leaf(3 * (size_t)B), index(slots * (size_t)B), map((size_t)B),
                      vp(slots), ip(slots), base(slots) {}
            };
            // Apply an affine map to an index set (contiguous from `base`, or the list `ix`).
            // Runs of consecutive indices (all of a contiguous set; each row of a tile)
            // advance an odometer; only the first index of a run is decomposed.
            auto applyAffine = [](const SlotPlan& P, int64_t base, const int64_t* ix, int64_t len, int64_t* outIx) {
                const int rank = (int)P.dims.size();
                if (rank == 0) { std::fill(outIx, outIx + len, P.offset); return; }
                if (rank > 16) {
                    for (int64_t j = 0; j < len; ++j) {
                        int64_t rem = ix ? ix[j] : base + j, cur = P.offset;
                        for (int d = rank - 1; d >= 0; --d) {
                            cur += (rem % P.dims[(size_t)d]) * P.coef[(size_t)d];
                            rem /= P.dims[(size_t)d];
                        }
                        outIx[j] = cur;
                    }
                    return;
                }
                int64_t c[16], cur = 0, prev = 0;
                for (int64_t j = 0; j < len; ++j) {
                    const int64_t e = ix ? ix[j] : base + j;
                    if (j == 0 || e != prev + 1) {
                        int64_t rem = e;
                        cur = P.offset;
                        for (int d = rank - 1; d >= 0; --d) {
                            c[d] = rem % P.dims[(size_t)d]; rem /= P.dims[(size_t)d];
                            cur += c[d] * P.coef[(size_t)d];
                        }
                    } else {
                        for (int d = rank - 1; d >= 0; --d) {
                            cur += P.coef[(size_t)d];
                            if (++c[d] < P.dims[(size_t)d]) break;
                            cur -= P.coef[(size_t)d] * P.dims[(size_t)d];
                            c[d] = 0;
                        }
                    }
                    outIx[j] = cur;
                    prev = e;
                }
            };
            // Elements [b0, b0 + len) (len <= B) of the region; returns the root's values.
            // Native code for the region (fusion_jit.h). The region's elementwise nodes fall
            // into groups that share one index set: a node joins its consumer's group when
            // the edge keeps the index (an elementwise consumer, or a Reshape), so a group
            // is everything between two layout maps — the root's group (evaluated at the
            // root's own indices) and, under each Broadcast / Transpose / Slice / Reverse /
            // DynamicSlice / Pad / Concatenate / Gather, the elementwise subtree it maps.
            // Each group compiles to one vectorized loop over its index set; its inputs are
            // the materialized values it reads (at the group's indices: contiguous, or
            // gathered through the index list), broadcast scalars, and the values of other
            // slots (computed by the block program before it). The root's group writes the
            // region's output directly.
            struct JitArg { int kind; int ref; int gather; };   // 0: vals[ref] at the group's indices, 1: vals[ref][0], 2: slot ref's block values
            struct JitGroup {
                int root = -1;
                std::shared_ptr<const fusion_jit::Kernel> kernel;
                std::vector<JitArg> args;
                std::vector<fusion_jit::Node> nodes;   // the group's expression (valid: its result is computed)
                bool valid = false;
            };
            std::vector<int> groupOf(S, -1);
            std::vector<JitGroup> groups;
            int rootGroup = -1, gathers = 0;
            bool allJit = false;
            // The Vulkan tier (fusion_gpu.h) runs a region that is one group at the root's
            // indices: every input read there, a scalar, or a materialized value read
            // through a layout map (a slot of its own, outside the group).
            const fusion_gpu::Mode gpuMode = reduceOf[idx] < 0 && elements >= 2048 && elements <= INT32_MAX
                ? fusion_gpu::mode() : fusion_gpu::Mode::Off;
            const bool gpuCandidate = gpuMode == fusion_gpu::Mode::Always ||
                                      (gpuMode == fusion_gpu::Mode::Measured && elements >= 65536);
            std::shared_ptr<fusion_gpu::Region> gpuRegion;
            std::vector<fusion_gpu::InputMap> gpuMaps;
            if (elements >= 2048 && (fusion_jit::hostTarget().lanes > 0 || gpuCandidate)) {
                auto matData = [&](int operand) -> const std::vector<float>& { return vals[(size_t)operand].data; };
                auto groupable = [&](size_t slot) {
                    const HloInstruction& node = instrs_[(size_t)program[slot]];
                    const SlotPlan& P = plan[slot];
                    if (P.kind == Kind::Elementwise)
                        return node.op != HloOp::Compare || node.compare_dir == "EQ" || node.compare_dir == "NE" ||
                               node.compare_dir == "LT" || node.compare_dir == "LE" ||
                               node.compare_dir == "GT" || node.compare_dir == "GE";
                    if (P.kind != Kind::Identity && P.kind != Kind::Affine) return false;
                    const int c = P.operandSlot[0];
                    if (c >= 0) return P.kind == Kind::Identity;   // a Reshape of a fused value
                    const size_t n = matData(node.operands[0]).size();
                    return n == 1 || (P.kind == Kind::Identity && (int64_t)n == node.shape.numel());
                };
                // consumers of each slot within the region
                std::vector<std::vector<int>> users(S);
                for (size_t slot = 0; slot < S; ++slot)
                    for (int k = 0; k < 3; ++k)
                        if (plan[slot].operandSlot[k] >= 0) users[(size_t)plan[slot].operandSlot[k]].push_back((int)slot);
                for (size_t slot = S; slot-- > 0;) {
                    if (!groupable(slot)) continue;
                    int g = -1;
                    bool join = !users[slot].empty();
                    for (int u : users[slot]) {
                        const Kind uk = plan[(size_t)u].kind;
                        const int ug = (uk == Kind::Elementwise || uk == Kind::Identity) ? groupOf[(size_t)u] : -1;
                        if (ug < 0 || (g >= 0 && ug != g)) join = false;
                        g = ug;
                    }
                    if (join) { groupOf[slot] = g; continue; }
                    groupOf[slot] = (int)groups.size();
                    groups.emplace_back();
                    groups.back().root = (int)slot;
                }
                for (size_t gi = 0; gi < groups.size(); ++gi) {
                    JitGroup& G = groups[gi];
                    std::vector<fusion_jit::Node> nodes;
                    std::vector<int> nodeOf(S, -1);
                    std::unordered_map<int64_t, int> inputNode;   // (kind, ref) → its Input node
                    auto input = [&](int kind, int ref) {
                        const int64_t key = (int64_t)ref * 4 + kind;
                        auto it = inputNode.find(key);
                        if (it != inputNode.end()) return it->second;
                        fusion_jit::Node n;
                        n.isInput = true;
                        n.input = (int)G.args.size();
                        n.scalar = kind == 1;
                        G.args.push_back({kind, ref, kind == 0 ? gathers++ : -1});
                        nodes.push_back(n);
                        inputNode.emplace(key, (int)nodes.size() - 1);
                        return (int)nodes.size() - 1;
                    };
                    for (size_t slot = 0; slot < S; ++slot) {
                        if (groupOf[slot] != (int)gi) continue;
                        const HloInstruction& node = instrs_[(size_t)program[slot]];
                        const SlotPlan& P = plan[slot];
                        auto operandNode = [&](int k) {
                            const int c = P.operandSlot[k];
                            if (c < 0) {
                                const int operand = node.operands[(size_t)k];
                                return input(matData(operand).size() == 1 ? 1 : 0, operand);
                            }
                            return groupOf[(size_t)c] == (int)gi ? nodeOf[(size_t)c] : input(2, c);
                        };
                        if (P.kind != Kind::Elementwise) { nodeOf[slot] = operandNode(0); continue; }
                        fusion_jit::Node n;
                        n.op = node.op;
                        n.numOperands = (int)node.operands.size();
                        for (int k = 0; k < n.numOperands; ++k) n.operands[k] = operandNode(k);
                        if (node.op == HloOp::Compare) {
                            const std::string& d = node.compare_dir;
                            n.dir = d == "EQ" ? fusion_jit::Cmp::EQ : d == "NE" ? fusion_jit::Cmp::NE
                                  : d == "LT" ? fusion_jit::Cmp::LT : d == "LE" ? fusion_jit::Cmp::LE
                                  : d == "GT" ? fusion_jit::Cmp::GT : fusion_jit::Cmp::GE;
                        }
                        nodes.push_back(n);
                        nodeOf[slot] = (int)nodes.size() - 1;
                    }
                    // the result must be a computed node (a group that only copies or
                    // broadcasts an input is left to the block program)
                    G.valid = !nodes.empty() && !nodes.back().isInput && nodeOf[(size_t)G.root] == (int)nodes.size() - 1;
                    if (G.valid && fusion_jit::hostTarget().lanes > 0)
                        G.kernel = fusion_jit::compileCached(nodes, (int)G.args.size());
                    if (G.valid && gpuCandidate) G.nodes = std::move(nodes);
                    else if (!G.kernel) G.args.clear();
                }
                if (gpuCandidate && groupOf[S - 1] >= 0 && groups[(size_t)groupOf[S - 1]].valid) {
                    const int g = groupOf[S - 1];
                    auto affineLeaf = [&](size_t slot) {
                        return groupOf[slot] < 0 && plan[slot].kind == Kind::Affine && plan[slot].operandSlot[0] < 0;
                    };
                    bool ok = true;
                    for (size_t slot = 0; slot < S; ++slot) ok = ok && (groupOf[slot] == g || affineLeaf(slot));
                    const JitGroup& G = groups[(size_t)g];
                    if (ok) {
                        gpuMaps.resize(G.args.size());
                        for (size_t k = 0; k < G.args.size(); ++k) {
                            const JitArg& a = G.args[k];
                            if (a.kind != 2) continue;
                            if (!affineLeaf((size_t)a.ref)) { ok = false; break; }
                            gpuMaps[k].dims = plan[(size_t)a.ref].dims;
                            gpuMaps[k].coef = plan[(size_t)a.ref].coef;
                        }
                    }
                    if (ok) gpuRegion = fusion_gpu::regionFor(G.nodes, (int)G.args.size(), gpuMaps);
                }
                if (groupOf[S - 1] >= 0 && groups[(size_t)groupOf[S - 1]].kernel) rootGroup = groupOf[S - 1];
                allJit = rootGroup >= 0;
                for (size_t slot = 0; slot < S; ++slot) allJit = allJit && groupOf[slot] == rootGroup;
            }
            const bool anyJit = std::any_of(groups.begin(), groups.end(), [](const JitGroup& G) { return (bool)G.kernel; });
            const int lanes = fusion_jit::hostTarget().lanes;
            // A group's inputs over the index set (base, or the list ix) of `len` elements.
            auto groupInputs = [&](const JitGroup& G, int64_t base, const int64_t* ix, int64_t len,
                                   const Scratch* sc, float* gatherBuf, std::vector<const float*>& in) {
                in.resize(G.args.size());
                for (size_t k = 0; k < G.args.size(); ++k) {
                    const JitArg& g = G.args[k];
                    if (g.kind == 2) { in[k] = sc->vp[(size_t)g.ref]; continue; }
                    const float* d = vals[(size_t)g.ref].data.data();
                    if (g.kind == 1 || !ix) { in[k] = d + (g.kind == 0 ? base : 0); continue; }
                    float* t = gatherBuf + (size_t)g.gather * (size_t)B;
                    for (int64_t j = 0; j < len; ++j) t[j] = d[(size_t)ix[j]];
                    in[k] = t;
                }
            };
            // jit: native groups run (len a multiple of the lanes); rootByCaller: the root's
            // group is left to the caller, which writes it straight into the output
            // rootIx: the root's index set as a list (a 2-D tile) instead of [b0, b0 + len)
            auto evalBlock = [&](int64_t b0, int64_t len, Scratch& sc, bool jit = false,
                                 bool rootByCaller = false, const int64_t* rootIx = nullptr) -> const float* {
                // top-down: index sets (the root is last; operands precede their consumers)
                sc.ip[S - 1] = rootIx;
                sc.base[S - 1] = rootIx ? rootIx[0] : b0;
                for (size_t slot = S; slot-- > 0;) {
                    const SlotPlan& P = plan[slot];
                    for (int k = 0; k < 3; ++k) {
                        const int c = P.operandSlot[k];
                        if (c < 0) continue;
                        if (P.kind == Kind::Affine) {
                            int64_t* outIx = sc.index.data() + (size_t)c * (size_t)B;
                            applyAffine(P, sc.base[slot], sc.ip[slot], len, outIx);
                            bool run = true;   // a contiguous result stays on the fast path
                            for (int64_t j = 1; run && j < len; ++j) run = outIx[j] == outIx[0] + j;
                            sc.ip[(size_t)c] = run ? nullptr : outIx;
                            sc.base[(size_t)c] = outIx[0];
                        } else {   // elementwise (same shape) and Reshape: the same set
                            sc.ip[(size_t)c] = sc.ip[slot];
                            sc.base[(size_t)c] = sc.base[slot];
                        }
                    }
                }
                // bottom-up: values
                for (size_t slot = 0; slot < S; ++slot) {
                    if (jit && groupOf[slot] >= 0 && groups[(size_t)groupOf[slot]].kernel) {
                        const JitGroup& G = groups[(size_t)groupOf[slot]];
                        if ((int)slot != G.root || (rootByCaller && groupOf[slot] == rootGroup)) continue;
                        float* y = sc.val.data() + slot * (size_t)B;
                        groupInputs(G, sc.base[slot], sc.ip[slot], len, &sc, sc.gather.data(), sc.in);
                        G.kernel->run(sc.in.data(), y, len);
                        sc.vp[slot] = y;
                        continue;
                    }
                    const HloInstruction& node = instrs_[(size_t)program[slot]];
                    const SlotPlan& P = plan[slot];
                    const int64_t* ix = sc.ip[slot];
                    const int64_t base = sc.base[slot];
                    float* y = sc.val.data() + slot * (size_t)B;
                    auto at = [&](int64_t j) { return ix ? ix[j] : base + j; };
                    if (P.kind == Kind::Affine || P.kind == Kind::Identity) {
                        if (P.operandSlot[0] >= 0) { sc.vp[slot] = sc.vp[(size_t)P.operandSlot[0]]; continue; }
                        const std::vector<float>& d = vals[(size_t)node.operands[0]].data;
                        if (d.size() == 1) { std::fill(y, y + len, d[0]); sc.vp[slot] = y; continue; }
                        if (P.kind == Kind::Identity && !ix) { sc.vp[slot] = d.data() + base; continue; }
                        if (P.kind == Kind::Identity) {
                            for (int64_t j = 0; j < len; ++j) y[j] = d[(size_t)ix[j]];
                        } else {
                            applyAffine(P, base, ix, len, sc.map.data());
                            for (int64_t j = 0; j < len; ++j) y[j] = d[(size_t)sc.map[(size_t)j]];
                        }
                        sc.vp[slot] = y;
                        continue;
                    }
                    if (P.kind == Kind::Pad) {
                        const Literal& in = vals[(size_t)node.operands[0]];
                        for (int64_t j = 0; j < len; ++j) {
                            int64_t inputIndex = 0;
                            if (padInputIndex(node, in.shape, at(j), inputIndex)) y[j] = in.data[(size_t)inputIndex];
                            else if (node.operands.size() > 1) {
                                const Literal& f = vals[(size_t)node.operands[1]];
                                y[j] = f.data[f.data.size() == 1 ? 0
                                       : (size_t)fusedOperandIndex(node, f.shape, at(j), vals, 1)];
                            } else y[j] = node.pad_value;
                        }
                        sc.vp[slot] = y;
                        continue;
                    }
                    if (P.kind == Kind::Concat) {
                        for (int64_t j = 0; j < len; ++j) {
                            const auto source = concatenateSourceIndex(node, vals, at(j));
                            y[j] = vals[(size_t)source.first].data[(size_t)source.second];
                        }
                        sc.vp[slot] = y;
                        continue;
                    }
                    if (P.kind == Kind::Gather) {
                        const std::vector<float>& d = vals[(size_t)node.operands[0]].data;
                        for (int64_t j = 0; j < len; ++j) y[j] = d[(size_t)gatherOperandIndex(node, vals, at(j))];
                        sc.vp[slot] = y;
                        continue;
                    }
                    // elementwise: fused operands' values, or materialized operands read at
                    // this node's index set (a one-element operand everywhere)
                    const float* in[3] = {nullptr, nullptr, nullptr};
                    for (size_t k = 0; k < node.operands.size() && k < 3; ++k) {
                        if (P.operandSlot[k] >= 0) { in[k] = sc.vp[(size_t)P.operandSlot[k]]; continue; }
                        const std::vector<float>& d = vals[(size_t)node.operands[k]].data;
                        float* t = sc.leaf.data() + k * (size_t)B;
                        if (d.size() == 1) { std::fill(t, t + len, d[0]); in[k] = t; }
                        else if (!ix) in[k] = d.data() + base;
                        else { for (int64_t j = 0; j < len; ++j) t[j] = d[(size_t)ix[j]]; in[k] = t; }
                    }
                    const float* a = in[0];
                    const float* b = in[1];
                    switch (node.op) {
                        case HloOp::Add:      for (int64_t j = 0; j < len; ++j) y[j] = a[j] + b[j]; break;
                        case HloOp::Subtract: for (int64_t j = 0; j < len; ++j) y[j] = a[j] - b[j]; break;
                        case HloOp::Multiply: for (int64_t j = 0; j < len; ++j) y[j] = a[j] * b[j]; break;
                        case HloOp::Divide:   for (int64_t j = 0; j < len; ++j) y[j] = a[j] / b[j]; break;
                        case HloOp::Maximum: case HloOp::Minimum: case HloOp::Power: case HloOp::Remainder:
                        case HloOp::And: case HloOp::Or: case HloOp::Xor:
                            for (int64_t j = 0; j < len; ++j) y[j] = applyBinary(node.op, a[j], b[j]);
                            break;
                        case HloOp::Compare:
                            for (int64_t j = 0; j < len; ++j) y[j] = cmp(node.compare_dir, a[j], b[j]) ? 1.0f : 0.0f;
                            break;
                        case HloOp::Select: {
                            const float* c = in[2];
                            for (int64_t j = 0; j < len; ++j) y[j] = a[j] != 0.0f ? b[j] : c[j];
                            break;
                        }
                        case HloOp::Negate: for (int64_t j = 0; j < len; ++j) y[j] = -a[j]; break;
                        default: for (int64_t j = 0; j < len; ++j) y[j] = applyUnary(node.op, a[j]); break;
                    }
                    sc.vp[slot] = y;
                }
                return sc.vp[S - 1];
            };
            // In-place output: a materialized input that dies here (one use in the whole
            // graph, not the module result), has the output's element count, and is read
            // only at the output's own indices — by an elementwise node or Reshape whose
            // index set is the root's — donates its buffer. Each block reads its input
            // range into scratch before the same range is written, so the values are
            // unchanged; the output skips a fresh allocation (zero fill and page faults).
            // This is what fuses a GEMM's epilogue (bias, activation) into its output.
            int donor = -1;
            {
                for (size_t slot = 0; slot < S && donor < 0; ++slot) {
                    const HloInstruction& node = instrs_[(size_t)program[slot]];
                    const SlotPlan& P = plan[slot];
                    const bool readsAtRoot = fusion_aligned[(size_t)program[slot]] &&
                        (P.kind == Kind::Identity || (P.kind == Kind::Elementwise && node.shape.numel() == elements));
                    for (size_t k = 0; k < node.operands.size() && k < 3 && readsAtRoot; ++k) {
                        const int operand = node.operands[k];
                        if (P.operandSlot[k] >= 0 || use_count[(size_t)operand] != 1 || operand == root_) continue;
                        const Literal& v = vals[(size_t)operand];
                        if ((int64_t)v.data.size() == elements && elements > 1 && v.integer32Data.empty() &&
                            v.integerData.empty() && multi[(size_t)operand].empty()) {
                            donor = operand;
                            break;
                        }
                    }
                }
            }
            // Region values of elements [b0, b0 + len) (len <= B) into outp.
            auto runBlock = [&](int64_t b0, int64_t len, Scratch& sc, float* outp) {
                if (anyJit && len % lanes == 0) {
                    if (rootGroup >= 0) {
                        evalBlock(b0, len, sc, true, true);
                        const JitGroup& G = groups[(size_t)rootGroup];
                        groupInputs(G, b0, nullptr, len, &sc, nullptr, sc.in);
                        G.kernel->run(sc.in.data(), outp, len);
                        return;
                    }
                    const float* r = evalBlock(b0, len, sc, true);
                    std::memmove(outp, r, (size_t)len * sizeof(float));
                    return;
                }
                const float* r = evalBlock(b0, len, sc);
                std::memmove(outp, r, (size_t)len * sizeof(float));   // (r may be outp itself)
            };
            auto newScratch = [&]() { Scratch sc(S); sc.gather.resize((size_t)gathers * (size_t)B); return sc; };
            // 2-D tiles. A region that transposes its innermost dimension reads one
            // element per source row for every output row: a run of B output elements
            // touches B cache lines per transposed input, each used once before the next
            // output row comes back for its neighbour. Such a region is evaluated in
            // tiles of TR rows × TC columns of its output (viewed as [rows, last dim]),
            // column stripe by column stripe, so the lines a tile reads are reused by the
            // tile below it while still in L1. The order of the elements changes, not the
            // operations on each one: the same bits.
            constexpr int64_t TR = 8, TC = 32;   // TR · TC == B
            const int64_t tileC = I.shape.rank() >= 2 ? I.shape.dims.back() : 0;
            const int64_t tileRows = tileC > 0 ? elements / tileC : 0;
            bool tiled = false;
            if (reduceOf[idx] < 0 && tileC >= 2 * TC && tileRows >= 2 * TR)
                for (size_t slot = 0; slot < S && !tiled; ++slot) {
                    const HloInstruction& node = instrs_[(size_t)program[slot]];
                    tiled = node.op == HloOp::Transpose && !node.dimensions.empty() &&
                            node.dimensions.back() != (int64_t)node.dimensions.size() - 1;
                }
            // The tile at rows [i0, i0 + h), columns [j0, j0 + w) into the output.
            auto runTile = [&](int64_t i0, int64_t j0, int64_t h, int64_t w, Scratch& sc, int64_t* tix, float* outp) {
                const int64_t len = h * w;
                for (int64_t r = 0; r < h; ++r)
                    for (int64_t q = 0; q < w; ++q) tix[r * w + q] = (i0 + r) * tileC + j0 + q;
                const float* res;
                if (anyJit && w % lanes == 0) {
                    if (rootGroup >= 0) {   // the root's group row by row, straight into the output
                        evalBlock(tix[0], len, sc, true, true, tix);
                        const JitGroup& G = groups[(size_t)rootGroup];
                        sc.in.resize(G.args.size());
                        for (int64_t r = 0; r < h; ++r) {
                            const int64_t row = (i0 + r) * tileC + j0;
                            for (size_t k = 0; k < G.args.size(); ++k) {
                                const JitArg& g = G.args[k];
                                if (g.kind == 2) sc.in[k] = sc.vp[(size_t)g.ref] + r * w;
                                else sc.in[k] = vals[(size_t)g.ref].data.data() + (g.kind == 0 ? row : 0);
                            }
                            G.kernel->run(sc.in.data(), outp + row, w);
                        }
                        return;
                    }
                    res = evalBlock(tix[0], len, sc, true, false, tix);
                } else {
                    res = evalBlock(tix[0], len, sc, false, false, tix);
                }
                for (int64_t r = 0; r < h; ++r)
                    std::memmove(outp + (i0 + r) * tileC + j0, res + r * w, (size_t)w * sizeof(float));
            };
            if (anyJit) fusion_jit::noteRegionRun();
            float* dst = nullptr;
            auto processBlocks = [&](int64_t chunk) {
                const int64_t begin = chunk * grain;
                const int64_t end = std::min(elements, begin + grain);
                if (begin >= end) return;
                int64_t b0 = begin;
                if (allJit) {   // the whole region is one native group: one loop over the chunk
                    const JitGroup& G = groups[(size_t)rootGroup];
                    const int64_t body = (end - begin) / lanes * lanes;
                    if (body > 0) {
                        std::vector<const float*> in;
                        groupInputs(G, begin, nullptr, body, nullptr, nullptr, in);
                        G.kernel->run(in.data(), dst + begin, body);
                    }
                    b0 += body;
                    if (b0 >= end) return;
                }
                Scratch sc = newScratch();
                for (; b0 < end; b0 += B)
                    runBlock(b0, std::min(B, end - b0), sc, dst + b0);
            };
            if (reduceOf[idx] >= 0 && elements > 0) {
                // The consuming Reduce, over the region's values as they are produced:
                // the input walked row-major (rows of the innermost dimension, each filled
                // block by block), the output offset kept incrementally — the Reduce
                // case's order, so the same results. Outer index ranges run in parallel
                // when the outermost dimension is kept (they touch disjoint outputs).
                const int r = reduceOf[idx];
                const HloInstruction& R = instrs_[(size_t)r];
                Literal red;
                red.shape = R.shape;
                red.data.assign((size_t)R.shape.numel(), R.init_value);
                const std::vector<int64_t>& dims = I.shape.dims;
                const int rank = (int)dims.size();
                std::vector<bool> isRed((size_t)rank, false);
                for (int64_t d : R.dimensions) isRed[(size_t)d] = true;
                std::vector<int64_t> ostr((size_t)rank, 0);
                for (int64_t d = rank - 1, st = 1; d >= 0; --d)
                    if (!isRed[(size_t)d]) { ostr[(size_t)d] = st; st *= dims[(size_t)d]; }
                int kind;
                if (R.reduce_kind == "sum") kind = 0;
                else if (R.reduce_kind == "prod") kind = 1;
                else if (R.reduce_kind == "max") kind = 2;
                else if (R.reduce_kind == "min") kind = 3;
                else throw std::runtime_error("bad reduce kind: " + R.reduce_kind);
                const int64_t inner = rank ? dims[(size_t)rank - 1] : 1;
                const int64_t ios = rank ? ostr[(size_t)rank - 1] : 0;
                const int64_t rows = elements / inner;
                // rows per outermost index (the unit of parallel work when dim 0 is kept)
                const int64_t rowsPerOuter = rank >= 2 ? rows / dims[0] : rows;
                const bool splitOuter = rank >= 2 && !isRed[0] && dims[0] > 1;
                float* op = red.data.data();
                auto reduceRows = [&](int64_t row0, int64_t row1) {
                    Scratch sc = newScratch();
                    std::vector<float> rowBuf((size_t)inner);
                    // output offset and outer coordinates of row `row0`
                    std::vector<int64_t> c((size_t)std::max(rank - 1, 0), 0);
                    int64_t o = 0;
                    for (int64_t rem = row0, d = rank - 2; d >= 0; --d) {
                        c[(size_t)d] = rem % dims[(size_t)d];
                        rem /= dims[(size_t)d];
                        o += c[(size_t)d] * ostr[(size_t)d];
                    }
                    for (int64_t row = row0; row < row1; ++row) {
                        const int64_t base = row * inner;
                        for (int64_t j0 = 0; j0 < inner; j0 += B) {
                            const int64_t len = std::min(B, inner - j0);
                            runBlock(base + j0, len, sc, rowBuf.data() + j0);
                        }
                        const float* x = rowBuf.data();
                        if (ios == 0) {
                            float acc = op[o];
                            switch (kind) {
                                case 0: for (int64_t j = 0; j < inner; ++j) acc += x[j]; break;
                                case 1: for (int64_t j = 0; j < inner; ++j) acc *= x[j]; break;
                                case 2: for (int64_t j = 0; j < inner; ++j) acc = acc > x[j] ? acc : x[j]; break;
                                default: for (int64_t j = 0; j < inner; ++j) acc = acc < x[j] ? acc : x[j]; break;
                            }
                            op[o] = acc;
                        } else {
                            float* y = op + o;
                            switch (kind) {
                                case 0: for (int64_t j = 0; j < inner; ++j) y[j] += x[j]; break;
                                case 1: for (int64_t j = 0; j < inner; ++j) y[j] *= x[j]; break;
                                case 2: for (int64_t j = 0; j < inner; ++j) y[j] = y[j] > x[j] ? y[j] : x[j]; break;
                                default: for (int64_t j = 0; j < inner; ++j) y[j] = y[j] < x[j] ? y[j] : x[j]; break;
                            }
                        }
                        for (int d = rank - 2; d >= 0; --d) {
                            o += ostr[(size_t)d];
                            if (++c[(size_t)d] < dims[(size_t)d]) break;
                            o -= ostr[(size_t)d] * dims[(size_t)d];
                            c[(size_t)d] = 0;
                        }
                    }
                };
                if (splitOuter && parallel) {
                    const int64_t tasks = std::min<int64_t>(dims[0], (int64_t)pool->concurrency() * 4);
                    const int64_t per = (dims[0] + tasks - 1) / tasks;
                    pool->parallelFor(tasks, 1, [&](int64_t t) {
                        const int64_t a = std::min(dims[0], t * per), b = std::min(dims[0], t * per + per);
                        if (a < b) reduceRows(a * rowsPerOuter, b * rowsPerOuter);
                    });
                } else {
                    reduceRows(0, rows);
                }
                vals[(size_t)r] = std::move(red);
                precomputed[(size_t)r] = 1;
                vals[idx] = std::move(out);   // (never materialized)
                releaseValues(idx);
                continue;
            }
            if (donor < 0) out.data.resize((size_t)elements);
            dst = donor >= 0 ? vals[(size_t)donor].data.data() : out.data.data();
            // On the GPU when this region and size run there (fusion_gpu.h); otherwise on the
            // CPU, timed for the choice.
            bool ranOnGpu = false;
            const bool gpuChosen = gpuRegion && gpuRegion->chooseGpu(elements);
            if (gpuChosen) {
                const JitGroup& G = groups[(size_t)groupOf[S - 1]];
                std::vector<const float*> in(G.args.size());
                std::vector<int64_t> inElems(G.args.size()), offsets(G.args.size(), 0);
                for (size_t k = 0; k < G.args.size(); ++k) {
                    const JitArg& a = G.args[k];
                    // kind 2: an affine leaf slot — its materialized operand, through its map
                    const int operand = a.kind == 2 ? instrs_[(size_t)program[(size_t)a.ref]].operands[0] : a.ref;
                    const std::vector<float>& d = vals[(size_t)operand].data;
                    in[k] = d.data();
                    inElems[k] = (int64_t)d.size();
                    if (a.kind == 2) offsets[k] = plan[(size_t)a.ref].offset;
                }
                std::string why;
                ranOnGpu = gpuRegion->run(in.data(), inElems.data(), offsets.data(), dst, elements, &why);
            }
            const auto c0 = std::chrono::steady_clock::now();
            if (!ranOnGpu && tiled) {
                fusion_jit::noteTiledRegionRun();
                const int64_t bands = (tileRows + TR - 1) / TR;
                const int64_t tasks = parallel ? std::min<int64_t>(bands, (int64_t)pool->concurrency() * 4) : 1;
                const int64_t per = (bands + tasks - 1) / tasks;
                auto processBands = [&](int64_t t) {
                    const int64_t a = std::min(bands, t * per), b = std::min(bands, t * per + per);
                    if (a >= b) return;
                    Scratch sc = newScratch();
                    std::vector<int64_t> tix((size_t)B);
                    for (int64_t j0 = 0; j0 < tileC; j0 += TC)
                        for (int64_t band = a; band < b; ++band) {
                            const int64_t i0 = band * TR;
                            runTile(i0, j0, std::min(TR, tileRows - i0), std::min(TC, tileC - j0), sc, tix.data(), dst);
                        }
                };
                if (tasks > 1) pool->parallelFor(tasks, 1, processBands);
                else processBands(0);
            } else if (!ranOnGpu) {
                if (parallel) pool->parallelFor(chunks, 1, processBlocks);
                else processBlocks(0);
            }
            if (gpuRegion && !gpuChosen)
                gpuRegion->recordCpu(elements, (double)std::chrono::duration_cast<std::chrono::nanoseconds>(
                                                   std::chrono::steady_clock::now() - c0).count());
            if (donor >= 0) out.data = std::move(vals[(size_t)donor].data);
            if (isIndexIntegerType(exactIndexTypes[idx]))
                attachExactIntegerPayload(I, vals, out, exactIndexTypes[idx]);
            vals[idx] = std::move(out);
            releaseValues(idx);
            continue;
        }

        Literal out;
        out.shape = I.shape;
        // (Parameter and Constant replace `out` wholesale: no zero-filled buffer for them)
        if (I.op != HloOp::Parameter && I.op != HloOp::Constant) out.data.assign(I.shape.numel(), 0.0f);

        switch (I.op) {
            case HloOp::Parameter: {
                if (I.param_index < 0 || I.param_index >= (int)params.size())
                    throw std::runtime_error("missing parameter");
                if (!(params[I.param_index].shape == I.shape))
                    throw std::runtime_error("parameter shape mismatch");
                // (an integer value computed in the caller — a While's carried element — is
                // stored as F32 with its exact integer payload)
                if (isIndexIntegerType(I.param_dtype) &&
                    (params[I.param_index].exactIntegerType() != I.param_dtype ||
                     !params[I.param_index].hasExactIntegerPayload()))
                    throw std::runtime_error("integer parameter dtype mismatch");
                if (isIndexIntegerType(I.param_dtype) &&
                    params[I.param_index].numel() != I.shape.numel())
                    throw std::runtime_error("integer parameter element count mismatch");
                // Weights may be supplied bf16/f16 (native checkpoint width);
                // decompress to f32 here. The bf16 source stays resident in
                // `params`, and this f32 copy is freed after the value's last
                // use by liveness-based buffer reuse (below) — so peak f32 RAM
                // is the live set, not the whole model.
                if (owned && paramReaders[(size_t)I.param_index] == 1 &&
                    params[I.param_index].dtype == DType::F32)
                    out = std::move((*owned)[(size_t)I.param_index]);   // (toF32 would copy it)
                else
                    out = params[I.param_index].toF32();
                break;
            }
            case HloOp::Constant: out = I.literal.isF32() ? I.literal : I.literal.toF32(); break;
            case HloOp::Iota: {
                auto st = rowMajorStrides(I.shape);
                std::vector<int64_t> c(I.shape.dims.size());
                for (int64_t i = 0; i < out.shape.numel(); ++i) {
                    decode(i, st, c);
                    out.data[i] = static_cast<float>(c[I.iota_dim]);
                }
                break;
            }
            case HloOp::Add: case HloOp::Subtract: case HloOp::Multiply: case HloOp::Divide:
            case HloOp::Maximum: case HloOp::Minimum: case HloOp::Power: case HloOp::Remainder:
            case HloOp::And: case HloOp::Or: case HloOp::Xor: {
                const Literal& a = vals[I.operands[0]];
                const Literal& b = vals[I.operands[1]];
                if (!(a.shape == b.shape)) throw std::runtime_error("binary op shape mismatch");
                for (size_t i = 0; i < a.data.size(); ++i) out.data[i] = applyBinary(I.op, a.data[i], b.data[i]);
                break;
            }
            case HloOp::Negate: case HloOp::Exp: case HloOp::Log: case HloOp::Tanh:
            case HloOp::Abs: case HloOp::Rsqrt: case HloOp::Sqrt: case HloOp::Sign:
            case HloOp::Floor: case HloOp::Ceil: case HloOp::Logistic: case HloOp::Not:
            case HloOp::IsFinite: case HloOp::RoundNearestEven: case HloOp::RoundNearestAfz:
            case HloOp::Erf: case HloOp::Erfc: case HloOp::ErfInv: case HloOp::Cos: case HloOp::Sin: {
                const Literal& a = vals[I.operands[0]];
                for (size_t i = 0; i < a.data.size(); ++i) out.data[i] = applyUnary(I.op, a.data[i]);
                break;
            }
            case HloOp::Compare: {
                const Literal& a = vals[I.operands[0]];
                const Literal& b = vals[I.operands[1]];
                for (size_t i = 0; i < a.data.size(); ++i) out.data[i] = cmp(I.compare_dir, a.data[i], b.data[i]) ? 1.0f : 0.0f;
                break;
            }
            case HloOp::Convert: case HloOp::BitcastConvert:
            case HloOp::ShiftLeft: case HloOp::ShiftRightArithmetic: case HloOp::ShiftRightLogical:
                break;   // computed below (exactIntegerArithmetic)
            case HloOp::Select: {
                const Literal& p = vals[I.operands[0]];
                const Literal& t = vals[I.operands[1]];
                const Literal& f = vals[I.operands[2]];
                // StableHLO allows a scalar predicate (and scalar branches) that
                // broadcast across the result; index those as element 0.
                bool ps = p.data.size() == 1, ts = t.data.size() == 1, fs = f.data.size() == 1;
                for (size_t i = 0; i < out.data.size(); ++i)
                    out.data[i] = ((ps ? p.data[0] : p.data[i]) != 0.0f)
                                      ? (ts ? t.data[0] : t.data[i])
                                      : (fs ? f.data[0] : f.data[i]);
                break;
            }
            case HloOp::Broadcast: {
                const Literal& a = vals[I.operands[0]];
                auto outSt = rowMajorStrides(I.shape);
                auto inSt = rowMajorStrides(a.shape);
                std::vector<int64_t> oc(I.shape.dims.size()), ic(a.shape.dims.size());
                for (int64_t i = 0; i < out.shape.numel(); ++i) {
                    decode(i, outSt, oc);
                    // Map each input dim to its output dim; size-1 input dims are
                    // stretched (degenerate broadcast), so clamp their index to 0.
                    for (size_t k = 0; k < I.dimensions.size(); ++k)
                        ic[k] = (a.shape.dims[k] == 1) ? 0 : oc[I.dimensions[k]];
                    out.data[i] = a.data[encode(ic, inSt)];
                }
                break;
            }
            case HloOp::Reshape: {
                const Literal& a = vals[I.operands[0]];
                out.data = a.data; // row-major contiguous reinterpret
                break;
            }
            case HloOp::Transpose: {
                const Literal& a = vals[I.operands[0]];
                auto outSt = rowMajorStrides(I.shape);
                auto inSt = rowMajorStrides(a.shape);
                std::vector<int64_t> oc(I.shape.dims.size()), ic(a.shape.dims.size());
                for (int64_t i = 0; i < out.shape.numel(); ++i) {
                    decode(i, outSt, oc);
                    for (size_t d = 0; d < I.dimensions.size(); ++d) ic[I.dimensions[d]] = oc[d];
                    out.data[i] = a.data[encode(ic, inSt)];
                }
                break;
            }
            case HloOp::Dot: {
                const Literal& a = vals[I.operands[0]]; // [M,K]
                const Literal& b = vals[I.operands[1]]; // [K,N]
                int64_t M = a.shape.dims[0], K = a.shape.dims[1], N = b.shape.dims[1];
                if (b.shape.dims[0] != K) throw std::runtime_error("dot contracting-dim mismatch");
                // [M,K]·[K,N] is a plain row-major GEMM → real BLAS/tiled kernel.
                gemm_f32(/*transA=*/false, /*transB=*/false, M, N, K,
                         a.data.data(), b.data.data(), out.data.data(), /*batch=*/1);
                break;
            }
            case HloOp::Reduce: {
                // Each output accumulates its inputs in row-major input order from
                // init_value. The input is walked row-major with the output offset kept
                // incrementally (a reduced dimension adds 0), the innermost dimension as
                // a tight loop — in a register when that dimension is reduced. No
                // per-element allocation; the same operations in the same order.
                const Literal& a = vals[I.operands[0]];
                const int r = (int)a.shape.dims.size();
                const std::vector<int64_t>& dims = a.shape.dims;
                std::vector<bool> isRed((size_t)r, false);
                for (int64_t d : I.dimensions) isRed[(size_t)d] = true;
                std::vector<int64_t> ostr((size_t)r, 0);   // output stride of each input dim
                for (int64_t d = r - 1, st = 1; d >= 0; --d)
                    if (!isRed[(size_t)d]) { ostr[(size_t)d] = st; st *= dims[(size_t)d]; }
                enum { Sum, Prod, Max, Min } kind;
                if (I.reduce_kind == "sum") kind = Sum;
                else if (I.reduce_kind == "prod") kind = Prod;
                else if (I.reduce_kind == "max") kind = Max;
                else if (I.reduce_kind == "min") kind = Min;
                else throw std::runtime_error("bad reduce kind: " + I.reduce_kind);
                for (auto& v : out.data) v = I.init_value; // init, then accumulate
                const int64_t n = a.shape.numel();
                if (n == 0) break;
                const int64_t inner = r ? dims[(size_t)r - 1] : 1;
                const int64_t ios = r ? ostr[(size_t)r - 1] : 0;
                float* op = out.data.data();
                const float* xp = a.data.data();
                // Rows [row0, row1) of the innermost dimension; outer index ranges run in
                // parallel when the outermost dimension is kept (disjoint outputs, each
                // still accumulated in row-major order).
                auto reduceRows = [&](int64_t row0, int64_t row1) {
                std::vector<int64_t> c((size_t)std::max(r - 1, 0), 0);
                int64_t o = 0;
                for (int64_t rem = row0, d = r - 2; d >= 0; --d) {
                    c[(size_t)d] = rem % dims[(size_t)d];
                    rem /= dims[(size_t)d];
                    o += c[(size_t)d] * ostr[(size_t)d];
                }
                for (int64_t base = row0 * inner; base < row1 * inner; base += inner) {
                    const float* x = xp + base;
                    if (ios == 0) {   // the innermost dimension is reduced: one output
                        float acc = op[o];
                        switch (kind) {
                            case Sum:  for (int64_t j = 0; j < inner; ++j) acc += x[j]; break;
                            case Prod: for (int64_t j = 0; j < inner; ++j) acc *= x[j]; break;
                            case Max:  for (int64_t j = 0; j < inner; ++j) acc = acc > x[j] ? acc : x[j]; break;
                            case Min:  for (int64_t j = 0; j < inner; ++j) acc = acc < x[j] ? acc : x[j]; break;
                        }
                        op[o] = acc;
                    } else {          // kept innermost dimension: consecutive outputs
                        float* y = op + o;
                        switch (kind) {
                            case Sum:  for (int64_t j = 0; j < inner; ++j) y[j] += x[j]; break;
                            case Prod: for (int64_t j = 0; j < inner; ++j) y[j] *= x[j]; break;
                            case Max:  for (int64_t j = 0; j < inner; ++j) y[j] = y[j] > x[j] ? y[j] : x[j]; break;
                            case Min:  for (int64_t j = 0; j < inner; ++j) y[j] = y[j] < x[j] ? y[j] : x[j]; break;
                        }
                    }
                    for (int d = r - 2; d >= 0; --d) {   // next row: advance the outer coordinates
                        o += ostr[(size_t)d];
                        if (++c[(size_t)d] < dims[(size_t)d]) break;
                        o -= ostr[(size_t)d] * dims[(size_t)d];
                        c[(size_t)d] = 0;
                    }
                }
                };
                const int64_t rows = n / inner;
                ThreadPool& rpool = ThreadPool::global();
                if (r >= 2 && !isRed[0] && dims[0] > 1 && n >= (1 << 16) && rpool.concurrency() > 1) {
                    const int64_t rowsPerOuter = rows / dims[0];
                    const int64_t tasks = std::min<int64_t>(dims[0], (int64_t)rpool.concurrency() * 4);
                    const int64_t per = (dims[0] + tasks - 1) / tasks;
                    rpool.parallelFor(tasks, 1, [&](int64_t t) {
                        const int64_t lo = std::min(dims[0], t * per), hi = std::min(dims[0], t * per + per);
                        if (lo < hi) reduceRows(lo * rowsPerOuter, hi * rowsPerOuter);
                    });
                } else {
                    reduceRows(0, rows);
                }
                break;
            }
            case HloOp::DotGeneral: {
                const Literal& a = vals[I.operands[0]];
                const Literal& b = vals[I.operands[1]];
                // ── Fast path: canonical batched GEMM → real BLAS/tiled kernel ──
                // Triggers for the layout real models emit: batch dims are the
                // leading dims on both operands, exactly one contracting dim and
                // one free dim per side. Each batch slice is then a contiguous
                // 2-D matrix and the whole op is `batch` independent GEMMs. Any
                // other shape falls through to the generic loop below.
                {
                    const int64_t nb = (int64_t)I.lhs_batch.size();
                    bool leadingBatch = (nb == (int64_t)I.rhs_batch.size());
                    for (int64_t k = 0; leadingBatch && k < nb; ++k)
                        leadingBatch = (I.lhs_batch[k] == k && I.rhs_batch[k] == k);
                    if (leadingBatch &&
                        I.lhs_contract.size() == 1 && I.rhs_contract.size() == 1 &&
                        a.shape.rank() == nb + 2 && b.shape.rank() == nb + 2) {
                        const int64_t lc = I.lhs_contract[0], rc = I.rhs_contract[0];
                        // contract/free must be the two trailing (non-batch) dims
                        if (lc >= nb && rc >= nb) {
                            const bool transA = (lc == nb);        // lhs slice [K,M] vs [M,K]
                            const bool transB = (rc == nb + 1);    // rhs slice [N,K] vs [K,N]
                            const int64_t M = transA ? a.shape.dims[nb + 1] : a.shape.dims[nb];
                            const int64_t K = a.shape.dims[lc];
                            const int64_t N = transB ? b.shape.dims[nb] : b.shape.dims[nb + 1];
                            int64_t batch = 1;
                            for (int64_t k = 0; k < nb; ++k) batch *= a.shape.dims[k];
                            // Output is [batch..., M, N] row-major by construction.
                            if (b.shape.dims[rc] == K && I.shape.numel() == batch * M * N) {
                                gemm_f32(transA, transB, M, N, K,
                                         a.data.data(), b.data.data(),
                                         out.data.data(), batch);
                                break;
                            }
                        }
                    }
                }
                auto aSt = rowMajorStrides(a.shape), bSt = rowMajorStrides(b.shape);
                auto oSt = rowMajorStrides(I.shape);
                // free dims = dims that are neither batch nor contracting, in order
                auto freeDims = [](const Shape& s, const std::vector<int64_t>& batch,
                                   const std::vector<int64_t>& con) {
                    std::vector<int64_t> f;
                    for (int64_t d = 0; d < s.rank(); ++d) {
                        bool used = false;
                        for (int64_t x : batch) used |= (x == d);
                        for (int64_t x : con) used |= (x == d);
                        if (!used) f.push_back(d);
                    }
                    return f;
                };
                auto lf = freeDims(a.shape, I.lhs_batch, I.lhs_contract);
                auto rf = freeDims(b.shape, I.rhs_batch, I.rhs_contract);
                int64_t nb = (int64_t)I.lhs_batch.size();
                // contracting extent
                int64_t C = 1;
                for (int64_t d : I.lhs_contract) C *= a.shape.dims[d];
                std::vector<int64_t> cExt(I.lhs_contract.size());
                for (size_t k = 0; k < I.lhs_contract.size(); ++k) cExt[k] = a.shape.dims[I.lhs_contract[k]];
                parallelFor(I.shape.numel(), I.shape.numel() * C, [&](int64_t o) {
                    std::vector<int64_t> oc(I.shape.rank()), ai(a.shape.rank()), bi(b.shape.rank());
                    decode(o, oSt, oc);
                    // output layout: [batch..., lhs_free..., rhs_free...]
                    for (int64_t k = 0; k < nb; ++k) {
                        ai[I.lhs_batch[k]] = oc[k];
                        bi[I.rhs_batch[k]] = oc[k];
                    }
                    for (size_t k = 0; k < lf.size(); ++k) ai[lf[k]] = oc[nb + (int64_t)k];
                    for (size_t k = 0; k < rf.size(); ++k) bi[rf[k]] = oc[nb + (int64_t)lf.size() + (int64_t)k];
                    float s = 0.0f;
                    std::vector<int64_t> cc(I.lhs_contract.size(), 0);
                    for (int64_t t = 0; t < C; ++t) {
                        int64_t rem = t;
                        for (int k = (int)cc.size() - 1; k >= 0; --k) { cc[k] = rem % cExt[k]; rem /= cExt[k]; }
                        for (size_t k = 0; k < I.lhs_contract.size(); ++k) {
                            ai[I.lhs_contract[k]] = cc[k];
                            bi[I.rhs_contract[k]] = cc[k];
                        }
                        s += a.data[encode(ai, aSt)] * b.data[encode(bi, bSt)];
                    }
                    out.data[o] = s;
                });
                break;
            }
            case HloOp::Concatenate: {
                auto oSt = rowMajorStrides(I.shape);
                std::vector<int64_t> oc(I.shape.rank());
                int64_t offset = 0;
                for (int opi = 0; opi < (int)I.operands.size(); ++opi) {
                    const Literal& a = vals[I.operands[opi]];
                    auto aSt = rowMajorStrides(a.shape);
                    std::vector<int64_t> ac(a.shape.rank());
                    for (int64_t i = 0; i < a.shape.numel(); ++i) {
                        decode(i, aSt, ac);
                        oc = ac;
                        oc[I.concat_dim] = ac[I.concat_dim] + offset;
                        out.data[encode(oc, oSt)] = a.data[i];
                    }
                    offset += a.shape.dims[I.concat_dim];
                }
                break;
            }
            case HloOp::Slice: {
                const Literal& a = vals[I.operands[0]];
                auto aSt = rowMajorStrides(a.shape);
                auto oSt = rowMajorStrides(I.shape);
                std::vector<int64_t> oc(I.shape.rank()), ac(a.shape.rank());
                for (int64_t o = 0; o < I.shape.numel(); ++o) {
                    decode(o, oSt, oc);
                    for (int64_t d = 0; d < a.shape.rank(); ++d)
                        ac[d] = I.slice_starts[d] + oc[d] * I.slice_strides[d];
                    out.data[o] = a.data[encode(ac, aSt)];
                }
                break;
            }
            case HloOp::Pad: {
                const Literal& a = vals[I.operands[0]];
                auto aSt = rowMajorStrides(a.shape);
                auto oSt = rowMajorStrides(I.shape);
                float fill = (I.operands.size() > 1) ? vals[I.operands[1]].data[0] : I.pad_value;
                for (auto& v : out.data) v = fill;
                std::vector<int64_t> ac(a.shape.rank()), oc(I.shape.rank());
                for (int64_t i = 0; i < a.shape.numel(); ++i) {
                    decode(i, aSt, ac);
                    for (int64_t d = 0; d < a.shape.rank(); ++d)
                        oc[d] = I.pad_low[d] + ac[d] * (I.pad_interior[d] + 1);
                    out.data[encode(oc, oSt)] = a.data[i];
                }
                break;
            }
            case HloOp::Convolution: {
                const Literal& in = vals[I.operands[0]];
                const Literal& w = vals[I.operands[1]];
                auto inSt = rowMajorStrides(in.shape), wSt = rowMajorStrides(w.shape);
                auto oSt = rowMajorStrides(I.shape);
                int ns = (int)I.conv_in_spatial.size();
                int64_t Cin = in.shape.dims[I.conv_in_feat];
                int64_t Cout = I.shape.dims[I.conv_out_feat];
                int64_t cinPerG = Cin / I.conv_groups, coutPerG = Cout / I.conv_groups;
                parallelFor(I.shape.numel(), I.shape.numel() * cinPerG * 9, [&](int64_t o) {
                    std::vector<int64_t> oc(I.shape.rank()), ic(in.shape.rank()), kc(w.shape.rank());
                    decode(o, oSt, oc);
                    int64_t n = oc[I.conv_out_batch], co = oc[I.conv_out_feat];
                    int64_t g = co / coutPerG;
                    float acc = 0.0f;
                    // iterate kernel input-feature + spatial window
                    std::vector<int64_t> kpos(ns);
                    int64_t kWin = 1;
                    for (int s = 0; s < ns; ++s) kWin *= w.shape.dims[I.conv_k_spatial[s]];
                    for (int64_t ci = 0; ci < cinPerG; ++ci) {
                        int64_t inC = g * cinPerG + ci;
                        for (int64_t kw = 0; kw < kWin; ++kw) {
                            int64_t rem = kw; bool inb = true;
                            for (int s = ns - 1; s >= 0; --s) {
                                int64_t ks = w.shape.dims[I.conv_k_spatial[s]];
                                kpos[s] = rem % ks; rem /= ks;
                            }
                            for (int s = 0; s < ns && inb; ++s) {
                                int64_t outp = oc[I.conv_out_spatial[s]];
                                int64_t pos = outp * I.conv_strides[s] - I.conv_pad_low[s]
                                              + kpos[s] * I.conv_rhs_dil[s];
                                if (pos < 0 || pos >= in.shape.dims[I.conv_in_spatial[s]]) { inb = false; break; }
                                ic[I.conv_in_spatial[s]] = pos;
                            }
                            if (!inb) continue;
                            ic[I.conv_in_batch] = n; ic[I.conv_in_feat] = inC;
                            kc[I.conv_k_out] = co; kc[I.conv_k_in] = ci;
                            for (int s = 0; s < ns; ++s) kc[I.conv_k_spatial[s]] = kpos[s];
                            acc += in.data[encode(ic, inSt)] * w.data[encode(kc, wSt)];
                        }
                    }
                    out.data[o] = acc;
                });
                break;
            }
            case HloOp::Gather: {
                if (I.operands.size() != 2 || I.operands[0] < 0 || I.operands[1] < 0 ||
                    I.operands[0] >= (int)instrs_.size() ||
                    I.operands[1] >= (int)instrs_.size() ||
                    !hasValidGatherMap(I, instrs_))
                    throw std::runtime_error("invalid gather dimension metadata");
                const Literal& op0 = vals[I.operands[0]];
                const Literal& idx = vals[I.operands[1]];
                auto opSt = rowMajorStrides(op0.shape);
                auto oSt = rowMajorStrides(I.shape);
                auto idxSt = rowMajorStrides(idx.shape);
                int64_t ivd = I.gather_index_vector_dim;
                int64_t idxVecLen = (ivd < idx.shape.rank()) ? idx.shape.dims[ivd] : 1;
                // batch dims of output = those not in gather_offset_dims
                std::vector<int64_t> batchOut;
                {
                    std::vector<bool> isOff(I.shape.rank(), false);
                    for (int64_t d : I.gather_offset_dims) isOff[d] = true;
                    for (int64_t d = 0; d < I.shape.rank(); ++d) if (!isOff[d]) batchOut.push_back(d);
                }
                std::vector<int64_t> oc(I.shape.rank()), opc(op0.shape.rank()), idc(idx.shape.rank());
                for (int64_t o = 0; o < I.shape.numel(); ++o) {
                    decode(o, oSt, oc);
                    // build index coords: batch part maps to idx (minus the vector dim)
                    int64_t bi = 0;
                    for (int64_t d = 0; d < idx.shape.rank(); ++d) {
                        if (d == ivd) { idc[d] = 0; continue; }
                        idc[d] = oc[batchOut[bi++]];
                    }
                    // start point in operand from start_index_map
                    for (int64_t d = 0; d < op0.shape.rank(); ++d) opc[d] = 0;
                    for (int64_t k = 0; k < idxVecLen; ++k) {
                        if (ivd < idx.shape.rank()) idc[ivd] = k;
                        int64_t dim = I.gather_start_map[k];
                        int64_t maxStart = op0.shape.dims[dim] - I.gather_slice_sizes[dim];
                        int64_t start = clampIndexStart(
                            idx, (size_t)encode(idc, idxSt), maxStart);
                        opc[dim] += start;
                    }
                    for (size_t k = 0; k < I.gather_operand_batching_dims.size(); ++k) {
                        opc[I.gather_operand_batching_dims[k]] +=
                            idc[I.gather_start_indices_batching_dims[k]];
                    }
                    // Offset dimensions skip collapsed slice and operand batch axes.
                    std::vector<uint8_t> isFixed(op0.shape.rank(), 0);
                    for (int64_t d : I.gather_collapsed) isFixed[d] = 1;
                    for (int64_t d : I.gather_operand_batching_dims) isFixed[d] = 1;
                    int64_t offi = 0;
                    for (int64_t d = 0; d < op0.shape.rank(); ++d) {
                        if (isFixed[d]) continue;
                        opc[d] += oc[I.gather_offset_dims[offi++]];
                    }
                    out.data[o] = op0.data[encode(opc, opSt)];
                }
                break;
            }
            case HloOp::ReduceWindow: {
                const Literal& in = vals[I.operands[0]];
                float init = vals[I.operands[1]].data[0];
                int rank = (int)in.shape.rank();
                auto inSt = rowMajorStrides(in.shape);
                auto oSt = rowMajorStrides(I.shape);
                int64_t wnum = 1;
                for (int64_t w : I.rw_window_dims) wnum *= w;
                for (int64_t o = 0; o < I.shape.numel(); ++o) {
                    std::vector<int64_t> oc(rank), wc(rank), ic(rank);
                    decode(o, oSt, oc);
                    float acc = init;
                    for (int64_t w = 0; w < wnum; ++w) {
                        int64_t rem = w; bool inb = true;
                        for (int d = rank - 1; d >= 0; --d) { wc[d] = rem % I.rw_window_dims[d]; rem /= I.rw_window_dims[d]; }
                        for (int d = 0; d < rank; ++d) {
                            int64_t pos = oc[d] * I.rw_window_strides[d] - I.rw_pad_low[d]
                                          + wc[d] * I.rw_window_dil[d];
                            if (pos < 0 || pos >= in.shape.dims[d]) { inb = false; break; }
                            ic[d] = pos;
                        }
                        if (!inb) continue;  // outside padding contributes the identity
                        float x = in.data[encode(ic, inSt)];
                        if (I.reduce_kind == "sum") acc += x;
                        else if (I.reduce_kind == "max") acc = acc > x ? acc : x;
                        else if (I.reduce_kind == "min") acc = acc < x ? acc : x;
                        else if (I.reduce_kind == "prod") acc *= x;
                        else throw std::runtime_error("bad reduce_window kind");
                    }
                    out.data[o] = acc;
                }
                break;
            }
            case HloOp::Tuple: {
                std::vector<Literal> elems;
                for (int op : I.operands) elems.push_back(vals[op]);
                out = elems.empty() ? Literal{} : elems[0];
                multi[idx] = std::move(elems);
                break;
            }
            case HloOp::GetTupleElement: {
                const auto& src = multi[I.operands[0]];
                if (I.gte_index < 0 || I.gte_index >= (int64_t)src.size())
                    throw std::runtime_error("GetTupleElement index out of range");
                out = src[I.gte_index];
                break;
            }
            case HloOp::While: {
                if (I.subs.size() < 2 || !I.subs[0] || !I.subs[1])
                    throw std::runtime_error("While missing cond/body");
                std::vector<Literal> carried;
                for (int op : I.operands) carried.push_back(vals[op]);
                int64_t guard = 0;
                for (;;) {
                    Literal c = I.subs[0]->evaluate(carried);
                    if (c.data.empty() || c.data[0] == 0.0f) break;
                    carried = I.subs[1]->evaluateMulti(std::move(carried));
                    if (++guard > 100000000) throw std::runtime_error("While exceeded iteration guard");
                }
                out = carried.empty() ? Literal{} : carried[0];
                multi[idx] = std::move(carried);
                break;
            }
            case HloOp::DynamicSlice: {
                const Literal& a = vals[I.operands[0]];
                auto aSt = rowMajorStrides(a.shape);
                auto oSt = rowMajorStrides(I.shape);
                int rank = (int)a.shape.rank();
                std::vector<int64_t> start(rank);
                for (int d = 0; d < rank; ++d) {
                    int64_t maxS = a.shape.dims[d] - I.dyn_slice_sizes[d];
                    start[d] = std::max<int64_t>(0, std::min(
                        requestedIndexValue(vals[I.operands[1 + d]], 0), maxS));
                }
                std::vector<int64_t> oc(rank), ac(rank);
                for (int64_t o = 0; o < I.shape.numel(); ++o) {
                    decode(o, oSt, oc);
                    for (int d = 0; d < rank; ++d) ac[d] = start[d] + oc[d];
                    out.data[o] = a.data[encode(ac, aSt)];
                }
                break;
            }
            case HloOp::Reverse: {
                const Literal& a = vals[I.operands[0]];
                auto st = rowMajorStrides(a.shape);
                std::vector<bool> rev(a.shape.rank(), false);
                for (int64_t d : I.dimensions) rev[d] = true;
                std::vector<int64_t> oc(a.shape.rank()), ic(a.shape.rank());
                for (int64_t o = 0; o < I.shape.numel(); ++o) {
                    decode(o, st, oc);
                    for (int64_t d = 0; d < a.shape.rank(); ++d)
                        ic[d] = rev[d] ? a.shape.dims[d] - 1 - oc[d] : oc[d];
                    out.data[o] = a.data[encode(ic, st)];
                }
                break;
            }
            case HloOp::Sort: {
                int n = (int)I.operands.size();
                std::vector<const Literal*> ins;
                for (int op : I.operands) ins.push_back(&vals[op]);
                const Shape& shp = ins[0]->shape;
                int rank = (int)shp.rank();
                int64_t sd = I.sort_dim;
                int64_t L = shp.dims[sd];
                auto st = rowMajorStrides(shp);
                std::vector<Literal> outs(n);
                std::vector<std::vector<int64_t>> exactOut((size_t)n);   // permuted exact payloads
                for (int k = 0; k < n; ++k) {
                    outs[k] = *ins[k];
                    if (ins[k]->hasExactIntegerPayload()) exactOut[(size_t)k].assign((size_t)shp.numel(), 0);
                }
                // iterate over every slice along `sd` (all other coords fixed)
                int64_t outer = shp.numel() / (L == 0 ? 1 : L);
                std::vector<int64_t> base(rank);
                for (int64_t s = 0; s < outer; ++s) {
                    // decode s into coords with sd skipped
                    int64_t rem = s;
                    for (int d = rank - 1; d >= 0; --d) {
                        if (d == sd) { base[d] = 0; continue; }
                        base[d] = rem % shp.dims[d]; rem /= shp.dims[d];
                    }
                    std::vector<int64_t> pos(L);
                    for (int64_t i = 0; i < L; ++i) {
                        auto c = base; c[sd] = i; pos[i] = encode(c, st);
                    }
                    std::vector<int64_t> perm(L);
                    for (int64_t i = 0; i < L; ++i) perm[i] = i;
                    auto precedes = [&](int64_t ia, int64_t ib) {
                        // comparator params are grouped per operand: (a_k, b_k) for each k
                        // (exact integer operands compare as their exact values)
                        std::vector<Literal> p;
                        for (int k = 0; k < n; ++k) {
                            p.push_back(elementScalar(*ins[k], (size_t)pos[ia]));
                            p.push_back(elementScalar(*ins[k], (size_t)pos[ib]));
                        }
                        return I.subs[0]->evaluate(p).data[0] != 0.0f;
                    };
                    std::stable_sort(perm.begin(), perm.end(), precedes);
                    for (int k = 0; k < n; ++k) {
                        for (int64_t i = 0; i < L; ++i)
                            outs[k].data[pos[i]] = ins[k]->data[pos[perm[i]]];
                        if (!exactOut[k].empty())
                            for (int64_t i = 0; i < L; ++i)
                                exactOut[k][(size_t)pos[i]] = ins[k]->exactIntegerAt((size_t)pos[perm[i]]);
                    }
                }
                for (int k = 0; k < n; ++k)
                    if (ins[k]->hasExactIntegerPayload())
                        outs[k].setExactIntegerValues(ins[k]->exactIntegerType(), std::move(exactOut[k]));
                out = outs.empty() ? Literal{} : outs[0];
                multi[idx] = std::move(outs);
                break;
            }
            case HloOp::ReduceGeneral: {
                int n = (int)I.operands.size() / 2;       // n inputs + n inits
                std::vector<const Literal*> ins, inits;
                for (int k = 0; k < n; ++k) ins.push_back(&vals[I.operands[k]]);
                for (int k = 0; k < n; ++k) inits.push_back(&vals[I.operands[n + k]]);
                const Shape& ishape = ins[0]->shape;
                auto inSt = rowMajorStrides(ishape);
                auto outSt = rowMajorStrides(I.shape);
                std::vector<bool> isRed(ishape.rank(), false);
                for (int64_t d : I.dimensions) isRed[d] = true;
                std::vector<int> keep;
                for (int d = 0; d < (int)ishape.rank(); ++d) if (!isRed[d]) keep.push_back(d);
                // n accumulators, each I.shape-sized, seeded with the init scalars
                // (an exact integer input k accumulates exactly: its accumulator, init and
                // the reducer's k-th parameters and result are integers of its type)
                std::vector<Literal> acc(n);
                for (int k = 0; k < n; ++k) {
                    acc[k].shape = I.shape;
                    acc[k].data.assign(I.shape.numel(), inits[k]->data[0]);
                    if (ins[k]->hasExactIntegerPayload())
                        acc[k].setExactIntegerValues(ins[k]->exactIntegerType(),
                            std::vector<int64_t>((size_t)I.shape.numel(), inits[k]->exactIntegerAt(0)));
                }
                std::vector<int64_t> ic(ishape.rank()), oc(keep.size());
                for (int64_t i = 0; i < ishape.numel(); ++i) {
                    decode(i, inSt, ic);
                    for (size_t k = 0; k < keep.size(); ++k) oc[k] = ic[keep[k]];
                    int64_t o = encode(oc, outSt);
                    std::vector<Literal> params;
                    for (int k = 0; k < n; ++k) params.push_back(elementScalar(acc[k], (size_t)o));
                    for (int k = 0; k < n; ++k) params.push_back(elementScalar(*ins[k], (size_t)i));
                    std::vector<Literal> res = I.subs[0]->evaluateMulti(params);
                    for (int k = 0; k < n; ++k) {
                        acc[k].data[o] = res[k].data[0];
                        if (!acc[k].integerData.empty() || !acc[k].integer32Data.empty()) {
                            const int64_t v = res[k].exactIntegerAt(0);
                            if (acc[k].exactIntegerType() == DType::I32) acc[k].integer32Data[(size_t)o] = (int32_t)v;
                            else acc[k].integerData[(size_t)o] = v;
                        }
                    }
                }
                out = acc.empty() ? Literal{} : acc[0];
                multi[idx] = std::move(acc);
                break;
            }
            case HloOp::Scatter: {
                const Literal& operand = vals[I.operands[0]];
                const Literal& sidx = vals[I.operands[1]];
                const Literal& updates = vals[I.operands[2]];
                out = operand;  // copy then combine updates in
                int ro = (int)operand.shape.rank(), ru = (int)updates.shape.rank(),
                    ri = (int)sidx.shape.rank();
                auto oSt = rowMajorStrides(operand.shape), uSt = rowMajorStrides(updates.shape),
                     iSt = rowMajorStrides(sidx.shape);
                std::vector<bool> isWin(ru, false);
                for (int64_t d : I.scatter_update_window_dims) isWin[d] = true;
                std::vector<int64_t> updScatter;          // update dims that index scatter rows
                for (int d = 0; d < ru; ++d) if (!isWin[d]) updScatter.push_back(d);
                std::vector<bool> isIns(ro, false);
                for (int64_t d : I.scatter_inserted_window_dims) isIns[d] = true;
                int ncomp = (int)I.scatter_dims_to_operand.size();
                std::vector<int64_t> uc(ru), ic(ri, 0), oc(ro);
                for (int64_t u = 0; u < updates.shape.numel(); ++u) {
                    decode(u, uSt, uc);
                    int b = 0;
                    for (int d = 0; d < ri; ++d) {
                        if (d == I.scatter_index_vector_dim) { ic[d] = 0; continue; }
                        ic[d] = uc[updScatter[b++]];
                    }
                    std::vector<int64_t> start(ro, 0);
                    for (int k = 0; k < ncomp; ++k) {
                        if (I.scatter_index_vector_dim < ri) ic[I.scatter_index_vector_dim] = k;
                        start[I.scatter_dims_to_operand[k]] = requestedIndexValue(
                            sidx, (size_t)encode(ic, iSt));
                    }
                    int j = 0;
                    for (int d = 0; d < ro; ++d) {
                        const int64_t windowOffset = isIns[d]
                            ? 0 : uc[I.scatter_update_window_dims[j++]];
                        oc[d] = saturatingAdd(start[d], windowOffset);
                        if (oc[d] < 0) oc[d] = 0;
                        if (oc[d] >= operand.shape.dims[d]) oc[d] = operand.shape.dims[d] - 1;
                    }
                    int64_t oi = encode(oc, oSt);
                    out.data[oi] = I.subs[0]->evaluate(
                        {Literal::scalar(out.data[oi]), Literal::scalar(updates.data[u])}).data[0];
                }
                break;
            }
            case HloOp::DynamicUpdateSlice: {
                const Literal& a = vals[I.operands[0]];
                const Literal& u = vals[I.operands[1]];
                out = a;  // copy then overwrite the window
                auto aSt = rowMajorStrides(a.shape);
                auto uSt = rowMajorStrides(u.shape);
                int rank = (int)a.shape.rank();
                std::vector<int64_t> start(rank);
                for (int d = 0; d < rank; ++d) {
                    int64_t maxS = a.shape.dims[d] - u.shape.dims[d];
                    start[d] = std::max<int64_t>(0, std::min(
                        requestedIndexValue(vals[I.operands[2 + d]], 0), maxS));
                }
                std::vector<int64_t> uc(rank), ac(rank);
                for (int64_t i = 0; i < u.shape.numel(); ++i) {
                    decode(i, uSt, uc);
                    for (int d = 0; d < rank; ++d) ac[d] = start[d] + uc[d];
                    out.data[encode(ac, aSt)] = u.data[i];
                }
                break;
            }
        }
        exactIntegerArithmetic(I, vals, out);
        if (isIndexIntegerType(exactIndexTypes[idx]))
            attachExactIntegerPayload(I, vals, out, exactIndexTypes[idx]);
        vals[idx] = std::move(out);
        // Release values whose last actual read occurs here. This includes
        // original inputs to a fused region, whose lifetimes were extended to
        // its root above.
        releaseValues(idx);
    }

    if (root_ < 0 || root_ >= (int)vals.size()) throw std::runtime_error("HloModule has no root");
    if (!multi[root_].empty()) return std::move(multi[root_]);
    std::vector<Literal> result;   // (moved out: an initializer list would copy it)
    result.push_back(std::move(vals[root_]));
    return result;
}

Literal HloModule::evaluate(const std::vector<Literal>& params) const {
    auto r = evaluateMulti(params);
    if (r.empty()) throw std::runtime_error("HloModule produced no result");
    return std::move(r[0]);
}

bool HloModule::exactTypes(std::vector<DType>& types, std::string& err) const {
    return inferExactIntegerTypes(instrs_, types, err);
}

bool HloModule::validate(std::string& err) const {
    if (instrs_.empty()) { err = "empty module"; return false; }
    for (size_t i = 0; i < instrs_.size(); ++i) {
        const HloInstruction& I = instrs_[i];
        for (int op : I.operands) {
            if (op < 0 || op >= (int)i) {     // operands must be earlier (acyclic, ordered)
                err = "instruction " + std::to_string(i) + " references invalid operand " +
                      std::to_string(op);
                return false;
            }
        }
        if (I.op == HloOp::Parameter && I.param_index < 0) {
            err = "instruction " + std::to_string(i) + " has negative parameter index";
            return false;
        }
        if (I.op == HloOp::Parameter && I.param_dtype != DType::F32 && !isIndexIntegerType(I.param_dtype)) {
            err = "instruction " + std::to_string(i) +
                  " has an unsupported declared parameter dtype";
            return false;
        }
        if (I.op == HloOp::Convert && (I.operands.size() != 1 || (I.param_dtype != DType::F32 &&
                                       !isIndexIntegerType(I.param_dtype)))) {
            err = "instruction " + std::to_string(i) + " is a Convert without one operand and an F32 / integer target";
            return false;
        }
        if (I.op == HloOp::BitcastConvert && (I.operands.size() != 1 ||
            (I.param_dtype != DType::F32 && !isIndexIntegerType(I.param_dtype)))) {
            err = "instruction " + std::to_string(i) + " is a BitcastConvert without one operand and an F32 / integer target";
            return false;
        }
        if (I.op == HloOp::Gather && !hasValidGatherMap(I, instrs_)) {
            err = "instruction " + std::to_string(i) +
                  " has invalid gather dimension metadata";
            return false;
        }
        for (const auto& s : I.subs) {
            std::string se;
            if (s && !s->validate(se)) { err = "sub-computation: " + se; return false; }
        }
    }
    if (root_ < 0 || root_ >= (int)instrs_.size()) { err = "root index out of range"; return false; }
    std::vector<DType> exactTypes;
    if (!inferExactIntegerTypes(instrs_, exactTypes, err)) return false;
    return true;
}

// ── module + builder ────────────────────────────────────────────────────────
int HloModule::add(HloInstruction inst) {
    instrs_.push_back(std::move(inst));
    int idx = static_cast<int>(instrs_.size()) - 1;
    root_ = idx; // last added is the default root
    return idx;
}
int HloModule::parameter(int index, Shape shape, DType dtype) {
    HloInstruction i; i.op = HloOp::Parameter; i.shape = std::move(shape);
    i.param_index = index; i.param_dtype = dtype;
    return add(std::move(i));
}
int HloModule::constant(Literal lit) {
    HloInstruction i; i.op = HloOp::Constant; i.shape = lit.shape; i.literal = std::move(lit);
    return add(std::move(i));
}
int HloModule::binary(HloOp op, int lhs, int rhs) {
    HloInstruction i; i.op = op; i.shape = instrs_[lhs].shape; i.operands = {lhs, rhs};
    return add(std::move(i));
}
int HloModule::unary(HloOp op, int x) {
    HloInstruction i; i.op = op; i.shape = instrs_[x].shape; i.operands = {x};
    return add(std::move(i));
}
int HloModule::broadcast(int x, Shape out, std::vector<int64_t> bdims) {
    HloInstruction i; i.op = HloOp::Broadcast; i.shape = std::move(out); i.operands = {x}; i.dimensions = std::move(bdims);
    return add(std::move(i));
}
int HloModule::reshape(int x, Shape out) {
    HloInstruction i; i.op = HloOp::Reshape; i.shape = std::move(out); i.operands = {x};
    return add(std::move(i));
}
int HloModule::transpose(int x, std::vector<int64_t> perm) {
    HloInstruction i; i.op = HloOp::Transpose; i.operands = {x}; i.dimensions = perm;
    Shape s; for (int64_t p : perm) s.dims.push_back(instrs_[x].shape.dims[p]);
    i.shape = s;
    return add(std::move(i));
}
int HloModule::dot(int lhs, int rhs) {
    HloInstruction i; i.op = HloOp::Dot; i.operands = {lhs, rhs};
    i.shape = Shape{{instrs_[lhs].shape.dims[0], instrs_[rhs].shape.dims[1]}};
    return add(std::move(i));
}
int HloModule::reduce(int x, std::vector<int64_t> dims, const std::string& kind, float init) {
    HloInstruction i; i.op = HloOp::Reduce; i.operands = {x}; i.dimensions = dims;
    i.reduce_kind = kind; i.init_value = init;
    std::vector<bool> red(instrs_[x].shape.dims.size(), false);
    for (int64_t d : dims) red[d] = true;
    Shape s;
    for (int d = 0; d < (int)instrs_[x].shape.dims.size(); ++d) if (!red[d]) s.dims.push_back(instrs_[x].shape.dims[d]);
    i.shape = s;
    return add(std::move(i));
}
int HloModule::compare(int lhs, int rhs, const std::string& dir) {
    HloInstruction i; i.op = HloOp::Compare; i.shape = instrs_[lhs].shape; i.operands = {lhs, rhs}; i.compare_dir = dir;
    return add(std::move(i));
}
int HloModule::select(int pred, int on_true, int on_false) {
    HloInstruction i; i.op = HloOp::Select; i.shape = instrs_[on_true].shape; i.operands = {pred, on_true, on_false};
    return add(std::move(i));
}
int HloModule::dotGeneral(int lhs, int rhs, std::vector<int64_t> lb, std::vector<int64_t> rb,
                          std::vector<int64_t> lc, std::vector<int64_t> rc, Shape out) {
    HloInstruction i; i.op = HloOp::DotGeneral; i.operands = {lhs, rhs}; i.shape = std::move(out);
    i.lhs_batch = std::move(lb); i.rhs_batch = std::move(rb);
    i.lhs_contract = std::move(lc); i.rhs_contract = std::move(rc);
    return add(std::move(i));
}
int HloModule::concatenate(const std::vector<int>& xs, int64_t dim, Shape out) {
    HloInstruction i; i.op = HloOp::Concatenate; i.operands = xs; i.concat_dim = dim; i.shape = std::move(out);
    return add(std::move(i));
}
int HloModule::slice(int x, std::vector<int64_t> starts, std::vector<int64_t> limits,
                     std::vector<int64_t> strides, Shape out) {
    HloInstruction i; i.op = HloOp::Slice; i.operands = {x}; i.shape = std::move(out);
    i.slice_starts = std::move(starts); i.slice_limits = std::move(limits); i.slice_strides = std::move(strides);
    return add(std::move(i));
}
int HloModule::pad(int x, int pad_val, std::vector<int64_t> low, std::vector<int64_t> high,
                   std::vector<int64_t> interior, Shape out) {
    HloInstruction i; i.op = HloOp::Pad; i.operands = {x, pad_val}; i.shape = std::move(out);
    i.pad_low = std::move(low); i.pad_high = std::move(high); i.pad_interior = std::move(interior);
    return add(std::move(i));
}
int HloModule::convolution(int lhs, int rhs, Shape out) {
    HloInstruction i; i.op = HloOp::Convolution; i.operands = {lhs, rhs}; i.shape = std::move(out);
    return add(std::move(i));
}
int HloModule::gather(int operand, int indices, Shape out) {
    HloInstruction i; i.op = HloOp::Gather; i.operands = {operand, indices}; i.shape = std::move(out);
    return add(std::move(i));
}
int HloModule::reduceWindow(int x, int init, const std::string& kind, Shape out) {
    HloInstruction i; i.op = HloOp::ReduceWindow; i.operands = {x, init}; i.shape = std::move(out);
    i.reduce_kind = kind;
    return add(std::move(i));
}
int HloModule::whileOp(const std::vector<int>& inits, std::shared_ptr<HloModule> cond,
                       std::shared_ptr<HloModule> body, Shape primary) {
    HloInstruction i; i.op = HloOp::While; i.operands = inits; i.shape = std::move(primary);
    i.subs = {std::move(cond), std::move(body)};
    return add(std::move(i));
}
int HloModule::tuple(const std::vector<int>& elems) {
    HloInstruction i; i.op = HloOp::Tuple; i.operands = elems;
    i.shape = elems.empty() ? Shape{} : instrs_[elems[0]].shape;
    return add(std::move(i));
}
int HloModule::getTupleElement(int src, int index, Shape out) {
    HloInstruction i; i.op = HloOp::GetTupleElement; i.operands = {src}; i.gte_index = index;
    i.shape = std::move(out);
    return add(std::move(i));
}
int HloModule::dynamicSlice(int operand, const std::vector<int>& starts,
                            std::vector<int64_t> sizes, Shape out) {
    HloInstruction i; i.op = HloOp::DynamicSlice; i.operands = {operand};
    for (int s : starts) i.operands.push_back(s);
    i.dyn_slice_sizes = std::move(sizes); i.shape = std::move(out);
    return add(std::move(i));
}
int HloModule::dynamicUpdateSlice(int operand, int update, const std::vector<int>& starts, Shape out) {
    HloInstruction i; i.op = HloOp::DynamicUpdateSlice; i.operands = {operand, update};
    for (int s : starts) i.operands.push_back(s);
    i.shape = std::move(out);
    return add(std::move(i));
}
int HloModule::reverse(int x, std::vector<int64_t> dims) {
    HloInstruction i; i.op = HloOp::Reverse; i.operands = {x}; i.shape = instrs_[x].shape;
    i.dimensions = std::move(dims);
    return add(std::move(i));
}
int HloModule::convert(int x, DType to) {
    HloInstruction i; i.op = HloOp::Convert; i.operands = {x}; i.shape = instrs_[x].shape; i.param_dtype = to;
    return add(std::move(i));
}
int HloModule::bitcastConvert(int x, DType to) {
    HloInstruction i; i.op = HloOp::BitcastConvert; i.operands = {x}; i.shape = instrs_[x].shape; i.param_dtype = to;
    return add(std::move(i));
}
int HloModule::iota(Shape out, int64_t dim) {
    HloInstruction i; i.op = HloOp::Iota; i.shape = std::move(out); i.iota_dim = dim;
    return add(std::move(i));
}
int HloModule::sort(const std::vector<int>& operands, int64_t dim, std::shared_ptr<HloModule> cmp) {
    HloInstruction i; i.op = HloOp::Sort; i.operands = operands; i.sort_dim = dim;
    i.subs = {std::move(cmp)};
    i.shape = operands.empty() ? Shape{} : instrs_[operands[0]].shape;
    return add(std::move(i));
}
int HloModule::reduceGeneral(const std::vector<int>& operands, std::vector<int64_t> dims,
                             std::shared_ptr<HloModule> body, Shape primary) {
    HloInstruction i; i.op = HloOp::ReduceGeneral; i.operands = operands;
    i.dimensions = std::move(dims); i.subs = {std::move(body)}; i.shape = std::move(primary);
    return add(std::move(i));
}
int HloModule::scatter(int operand, int indices, int updates, std::shared_ptr<HloModule> combiner) {
    HloInstruction i; i.op = HloOp::Scatter; i.operands = {operand, indices, updates};
    i.subs = {std::move(combiner)}; i.shape = instrs_[operand].shape;
    return add(std::move(i));
}

} // namespace xla
} // namespace vgre

// The GPU tier for fused regions, when this build has one (fusion_gpu.h).
namespace vgre {
namespace xla {
namespace fusion_gpu {
namespace {
Provider& provider() { static Provider p; return p; }
}  // namespace
void registerProvider(const Provider& p) { provider() = p; }
Mode mode() { return provider().mode ? provider().mode() : Mode::Off; }
std::shared_ptr<Region> regionFor(const std::vector<fusion_jit::Node>& nodes, int numInputs,
                                  const std::vector<InputMap>& maps) {
    return provider().regionFor ? provider().regionFor(nodes, numInputs, maps) : nullptr;
}
}  // namespace fusion_gpu
}  // namespace xla
}  // namespace vgre
