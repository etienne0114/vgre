// The operations of the cuDNN backend (graph) API: their shape rules and their execution. An
// operation graph runs one operation after the other in dependency order. Each reads its inputs
// as doubles, which hold every value of the types tensors have here (64-bit integers up to 2^53),
// and rounds its result to the
// type of its output tensor, virtual or not; convolutions and matrix products of 32-bit and
// smaller floats go through the float kernels, int8 convolutions through the exact integer one.
#include "cudnn_backend_internal.h"

#include "vgre/core/math/mx_quant.h"
#include "vgre/xla/blas_gemm.h"
#include "vgre/xla/thread_pool.h"

#include <functional>
#include <numeric>
#include <thread>

using namespace vgre_dnn;

namespace {

using Values = std::vector<double>;
constexpr double kInf = std::numeric_limits<double>::infinity();

int64_t countOf(const Dims& d) { int64_t n = 1; for (int64_t v : d) n *= v; return n; }
int64_t countOf(const Dims& d, size_t from, size_t to) { int64_t n = 1; for (size_t i = from; i < to; ++i) n *= d[i]; return n; }

// ── Element types ────────────────────────────────────────────────────────────
// Offsets count elements. BOOLEAN is packed, eight to a byte, the first in the least significant
// bit; the 4-bit types two to a byte, the first in the low nibble.
double loadOne(cudnnDataType_t t, const void* base, int64_t i) {
    const uint8_t* b = static_cast<const uint8_t*>(base);
    switch (t) {
    case CUDNN_DATA_BOOLEAN: return (b[i >> 3] >> (i & 7)) & 1;
    case CUDNN_DATA_FP4_E2M1: return vgre::quant::e2m1_to_f32((b[i >> 1] >> ((i & 1) * 4)) & 15);
    case CUDNN_DATA_UINT4: return (b[i >> 1] >> ((i & 1) * 4)) & 15;
    case CUDNN_DATA_INT4: { const int v = (b[i >> 1] >> ((i & 1) * 4)) & 15; return v < 8 ? v : v - 16; }
    case CUDNN_DATA_FP8_E8M0: return vgre::quant::e8m0_to_f32(b[i]);
    default: return dnnLoad(t, base, i);
    }
}
void storeBits(uint8_t* b, int64_t i, int bits, uint8_t v) {
    const int per = 8 / bits, shift = static_cast<int>(i % per) * bits;
    const uint8_t mask = static_cast<uint8_t>(((1 << bits) - 1) << shift);
    b[i / per] = static_cast<uint8_t>((b[i / per] & ~mask) | ((v << shift) & mask));
}
void storeOne(cudnnDataType_t t, void* base, int64_t i, double v) {
    uint8_t* b = static_cast<uint8_t*>(base);
    switch (t) {
    case CUDNN_DATA_BOOLEAN: storeBits(b, i, 1, v != 0.0); break;
    case CUDNN_DATA_FP4_E2M1: storeBits(b, i, 4, vgre::quant::f32_to_e2m1(static_cast<float>(v))); break;
    case CUDNN_DATA_UINT4: storeBits(b, i, 4, static_cast<uint8_t>(dnnRoundTo(v, 0.0, 15.0))); break;
    case CUDNN_DATA_INT4: storeBits(b, i, 4, static_cast<uint8_t>(static_cast<int>(dnnRoundTo(v, -8.0, 7.0)) & 15)); break;
    case CUDNN_DATA_FP8_E8M0: b[i] = std::isnan(v) ? uint8_t(0xFF) : vgre::quant::f32_to_e8m0(static_cast<float>(v)); break;
    default: dnnStore(t, base, i, v);
    }
}
bool isSmallFloat(cudnnDataType_t t) {   // a float holds every value of the type
    return (dnnIsFloatType(t) && t != CUDNN_DATA_DOUBLE) || t == CUDNN_DATA_FP4_E2M1 || t == CUDNN_DATA_FP8_E8M0;
}
bool isIntegerType(cudnnDataType_t t) { return !dnnIsFloatType(t) && t != CUDNN_DATA_FP4_E2M1 && t != CUDNN_DATA_FP8_E8M0; }

// ── Index spaces ─────────────────────────────────────────────────────────────
// Per dim of an index space, the offset each index adds: a row-major array over some of the dims,
// or a tensor's memory.
struct Axes { std::vector<Dims> at; };

Dims packedStrides(const Dims& d) {
    Dims s(d.size(), 1);
    for (size_t i = d.size(); i-- > 1;) s[i - 1] = s[i] * d[i];
    return s;
}
// A row-major array of shape `from` read over the space `over`: a dim of 1 repeats, and one that
// divides the space's repeats each index over a run of consecutive ones (grouped heads).
Axes axesOnto(const Dims& over, const Dims& from) {
    Axes a;
    const Dims st = packedStrides(from);
    const bool scalar = countOf(from) == 1;
    for (size_t d = 0; d < over.size(); ++d) {
        Dims t(over[d], 0);
        if (!scalar && from[d] > 0) {
            const int64_t run = over[d] / from[d];
            for (int64_t i = 0; i < over[d]; ++i) t[i] = i / run * st[d];
        }
        a.at.push_back(std::move(t));
    }
    return a;
}
// Visits every index of a space in row-major order: fn(offset per Axes, index), over the thread
// pool when `parallel` (the calls must then not write to the same place).
template <size_t N, typename F>
void walk(const Dims& over, const std::array<const Axes*, N>& ax, bool parallel, F&& fn) {
    const size_t r = over.size();
    const int64_t total = countOf(over);
    if (total <= 0) return;
    const int64_t inner = r ? over[r - 1] : 1, rows = total / inner;
    auto row = [&](int64_t q) {
        std::array<int64_t, N> base{}, off{};
        int64_t rem = q;
        for (size_t d = r ? r - 1 : 0; d-- > 0;) {
            const int64_t i = rem % over[d];
            rem /= over[d];
            for (size_t n = 0; n < N; ++n) base[n] += ax[n]->at[d][i];
        }
        for (int64_t i = 0; i < inner; ++i) {
            for (size_t n = 0; n < N; ++n) off[n] = base[n] + (r ? ax[n]->at[r - 1][i] : 0);
            fn(off, q * inner + i);
        }
    };
    if (parallel && total > 16384 && rows > 1)
        vgre::xla::ThreadPool::global().parallelFor(rows, std::max<int64_t>(1, 16384 / inner), row);
    else
        for (int64_t q = 0; q < rows; ++q) row(q);
}
// Where a tensor's elements are, without the offsets of a ragged tensor's batches.
Axes memoryAxes(const BackendTensor& t) {
    Axes a;
    for (size_t d = 0; d < t.dims.size(); ++d) {
        Dims o(t.dims[d]);
        const bool vec = t.vecCount > 1 && static_cast<int>(d) == t.vecDim;
        for (int64_t i = 0; i < t.dims[d]; ++i)
            o[i] = t.ragged && d == 0 ? 0 : vec ? i / t.vecCount * t.strides[d] * t.vecCount + i % t.vecCount : i * t.strides[d] * t.vecCount;
        a.at.push_back(std::move(o));
    }
    return a;
}

// ── Operations: their tensors ────────────────────────────────────────────────
struct Port { cudnnBackendDescriptorType_t op; int attr; bool out; bool required; };
#define IN(op, a) {CUDNN_BACKEND_OPERATION_##op##_DESCRIPTOR, CUDNN_ATTR_OPERATION_##a, false, true}
#define INO(op, a) {CUDNN_BACKEND_OPERATION_##op##_DESCRIPTOR, CUDNN_ATTR_OPERATION_##a, false, false}
#define OUT(op, a) {CUDNN_BACKEND_OPERATION_##op##_DESCRIPTOR, CUDNN_ATTR_OPERATION_##a, true, true}
#define OUTO(op, a) {CUDNN_BACKEND_OPERATION_##op##_DESCRIPTOR, CUDNN_ATTR_OPERATION_##a, true, false}
const Port kPorts[] = {
    IN(CONVOLUTION_FORWARD, CONVOLUTION_FORWARD_X), IN(CONVOLUTION_FORWARD, CONVOLUTION_FORWARD_W), OUT(CONVOLUTION_FORWARD, CONVOLUTION_FORWARD_Y),
    IN(CONVOLUTION_BACKWARD_DATA, CONVOLUTION_BWD_DATA_W), IN(CONVOLUTION_BACKWARD_DATA, CONVOLUTION_BWD_DATA_DY),
    OUT(CONVOLUTION_BACKWARD_DATA, CONVOLUTION_BWD_DATA_DX),
    IN(CONVOLUTION_BACKWARD_FILTER, CONVOLUTION_BWD_FILTER_X), IN(CONVOLUTION_BACKWARD_FILTER, CONVOLUTION_BWD_FILTER_DY),
    OUT(CONVOLUTION_BACKWARD_FILTER, CONVOLUTION_BWD_FILTER_DW),
    INO(POINTWISE, POINTWISE_XDESC), INO(POINTWISE, POINTWISE_BDESC), INO(POINTWISE, POINTWISE_TDESC), INO(POINTWISE, POINTWISE_DYDESC),
    OUTO(POINTWISE, POINTWISE_YDESC), OUTO(POINTWISE, POINTWISE_DXDESC),
    IN(GEN_STATS, GENSTATS_XDESC), OUT(GEN_STATS, GENSTATS_SUMDESC), OUT(GEN_STATS, GENSTATS_SQSUMDESC),
    INO(BN_FINALIZE_STATISTICS, BN_FINALIZE_Y_SUM_DESC), INO(BN_FINALIZE_STATISTICS, BN_FINALIZE_Y_SQ_SUM_DESC),
    IN(BN_FINALIZE_STATISTICS, BN_FINALIZE_SCALE_DESC), IN(BN_FINALIZE_STATISTICS, BN_FINALIZE_BIAS_DESC),
    INO(BN_FINALIZE_STATISTICS, BN_FINALIZE_PREV_RUNNING_MEAN_DESC), INO(BN_FINALIZE_STATISTICS, BN_FINALIZE_PREV_RUNNING_VAR_DESC),
    INO(BN_FINALIZE_STATISTICS, BN_FINALIZE_ACCUM_COUNT_DESC), IN(BN_FINALIZE_STATISTICS, BN_FINALIZE_EPSILON_DESC),
    INO(BN_FINALIZE_STATISTICS, BN_FINALIZE_EXP_AVERATE_FACTOR_DESC),
    OUTO(BN_FINALIZE_STATISTICS, BN_FINALIZE_UPDATED_RUNNING_MEAN_DESC), OUTO(BN_FINALIZE_STATISTICS, BN_FINALIZE_UPDATED_RUNNING_VAR_DESC),
    OUTO(BN_FINALIZE_STATISTICS, BN_FINALIZE_SAVED_MEAN_DESC), OUTO(BN_FINALIZE_STATISTICS, BN_FINALIZE_SAVED_INV_STD_DESC),
    OUTO(BN_FINALIZE_STATISTICS, BN_FINALIZE_EQ_SCALE_DESC), OUTO(BN_FINALIZE_STATISTICS, BN_FINALIZE_EQ_BIAS_DESC),
    IN(MATMUL, MATMUL_ADESC), IN(MATMUL, MATMUL_BDESC), OUT(MATMUL, MATMUL_CDESC),
    INO(MATMUL, MATMUL_GEMM_M_OVERRIDE_DESC), INO(MATMUL, MATMUL_GEMM_N_OVERRIDE_DESC), INO(MATMUL, MATMUL_GEMM_K_OVERRIDE_DESC),
    IN(REDUCTION, REDUCTION_XDESC), OUT(REDUCTION, REDUCTION_YDESC),
    IN(BN_BWD_WEIGHTS, BN_BWD_WEIGHTS_MEAN_DESC), IN(BN_BWD_WEIGHTS, BN_BWD_WEIGHTS_INVSTD_DESC), IN(BN_BWD_WEIGHTS, BN_BWD_WEIGHTS_BN_SCALE_DESC),
    IN(BN_BWD_WEIGHTS, BN_BWD_WEIGHTS_X_DESC), IN(BN_BWD_WEIGHTS, BN_BWD_WEIGHTS_DY_DESC),
    OUT(BN_BWD_WEIGHTS, BN_BWD_WEIGHTS_DBN_SCALE_DESC), OUT(BN_BWD_WEIGHTS, BN_BWD_WEIGHTS_DBN_BIAS_DESC),
    OUT(BN_BWD_WEIGHTS, BN_BWD_WEIGHTS_EQ_DY_SCALE_DESC), OUT(BN_BWD_WEIGHTS, BN_BWD_WEIGHTS_EQ_X_SCALE_DESC), OUT(BN_BWD_WEIGHTS, BN_BWD_WEIGHTS_EQ_BIAS),
    IN(RESAMPLE_FWD, RESAMPLE_FWD_XDESC), OUT(RESAMPLE_FWD, RESAMPLE_FWD_YDESC), OUTO(RESAMPLE_FWD, RESAMPLE_FWD_IDXDESC),
    IN(RESAMPLE_BWD, RESAMPLE_BWD_DYDESC), INO(RESAMPLE_BWD, RESAMPLE_BWD_IDXDESC), INO(RESAMPLE_BWD, RESAMPLE_BWD_XDESC),
    INO(RESAMPLE_BWD, RESAMPLE_BWD_YDESC), OUT(RESAMPLE_BWD, RESAMPLE_BWD_DXDESC),
    IN(CONCAT, CONCAT_INPUT_DESCS), OUT(CONCAT, CONCAT_OUTPUT_DESC),
    IN(SIGNAL, SIGNAL_FLAGDESC), IN(SIGNAL, SIGNAL_XDESC), OUTO(SIGNAL, SIGNAL_YDESC),
    IN(NORM_FORWARD, NORM_FWD_XDESC), INO(NORM_FORWARD, NORM_FWD_SCALE_DESC), INO(NORM_FORWARD, NORM_FWD_BIAS_DESC), IN(NORM_FORWARD, NORM_FWD_EPSILON_DESC),
    INO(NORM_FORWARD, NORM_FWD_EXP_AVG_FACTOR_DESC), INO(NORM_FORWARD, NORM_FWD_INPUT_RUNNING_MEAN_DESC), INO(NORM_FORWARD, NORM_FWD_INPUT_RUNNING_VAR_DESC),
    OUTO(NORM_FORWARD, NORM_FWD_MEAN_DESC), OUTO(NORM_FORWARD, NORM_FWD_INV_VARIANCE_DESC), OUTO(NORM_FORWARD, NORM_FWD_OUTPUT_RUNNING_MEAN_DESC),
    OUTO(NORM_FORWARD, NORM_FWD_OUTPUT_RUNNING_VAR_DESC), OUT(NORM_FORWARD, NORM_FWD_YDESC),
    IN(NORM_BACKWARD, NORM_BWD_XDESC), INO(NORM_BACKWARD, NORM_BWD_MEAN_DESC), INO(NORM_BACKWARD, NORM_BWD_INV_VARIANCE_DESC), IN(NORM_BACKWARD, NORM_BWD_DYDESC),
    INO(NORM_BACKWARD, NORM_BWD_SCALE_DESC), INO(NORM_BACKWARD, NORM_BWD_EPSILON_DESC),
    OUTO(NORM_BACKWARD, NORM_BWD_DSCALE_DESC), OUTO(NORM_BACKWARD, NORM_BWD_DBIAS_DESC), OUT(NORM_BACKWARD, NORM_BWD_DXDESC),
    IN(RESHAPE, RESHAPE_XDESC), OUT(RESHAPE, RESHAPE_YDESC),
    INO(RNG, RNG_SEED), INO(RNG, RNG_OFFSET_DESC), OUT(RNG, RNG_YDESC),
    IN(PAGED_CACHE_LOAD, PAGED_CACHE_LOAD_CONTAINER_DESC), IN(PAGED_CACHE_LOAD, PAGED_CACHE_LOAD_SEQUENCE_DESC),
    IN(PAGED_CACHE_LOAD, PAGED_CACHE_LOAD_PAGE_TABLE_DESC), OUT(PAGED_CACHE_LOAD, PAGED_CACHE_LOAD_YDESC),
    IN(BLOCK_SCALE_QUANTIZE, BLOCK_SCALE_QUANTIZE_XDESC), OUT(BLOCK_SCALE_QUANTIZE, BLOCK_SCALE_QUANTIZE_YDESC), OUT(BLOCK_SCALE_QUANTIZE, BLOCK_SCALE_QUANTIZE_SCALE_DESC),
    IN(BLOCK_SCALE_DEQUANTIZE, BLOCK_SCALE_DEQUANTIZE_XDESC), IN(BLOCK_SCALE_DEQUANTIZE, BLOCK_SCALE_DEQUANTIZE_SCALE_DESC), OUT(BLOCK_SCALE_DEQUANTIZE, BLOCK_SCALE_DEQUANTIZE_YDESC),
    IN(SDPA_FWD, SDPA_FWD_QDESC), IN(SDPA_FWD, SDPA_FWD_KDESC), IN(SDPA_FWD, SDPA_FWD_VDESC), INO(SDPA_FWD, SDPA_FWD_SCALEDESC), INO(SDPA_FWD, SDPA_FWD_BLOCK_MASK_DESC),
    INO(SDPA_FWD, SDPA_FWD_PAGE_TABLE_KDESC), INO(SDPA_FWD, SDPA_FWD_PAGE_TABLE_VDESC), INO(SDPA_FWD, SDPA_FWD_SEQ_LEN_QDESC), INO(SDPA_FWD, SDPA_FWD_SEQ_LEN_KVDESC),
    OUT(SDPA_FWD, SDPA_FWD_ODESC), OUTO(SDPA_FWD, SDPA_FWD_STATSDESC),
    IN(SDPA_BWD, SDPA_BWD_QDESC), IN(SDPA_BWD, SDPA_BWD_KDESC), IN(SDPA_BWD, SDPA_BWD_VDESC), INO(SDPA_BWD, SDPA_BWD_ODESC), INO(SDPA_BWD, SDPA_BWD_STATSDESC),
    INO(SDPA_BWD, SDPA_BWD_SCALEDESC), INO(SDPA_BWD, SDPA_BWD_SEQ_LEN_QDESC), INO(SDPA_BWD, SDPA_BWD_SEQ_LEN_KVDESC), IN(SDPA_BWD, SDPA_BWD_DODDESC),
    OUTO(SDPA_BWD, SDPA_BWD_DQDESC), OUTO(SDPA_BWD, SDPA_BWD_DKDESC), OUTO(SDPA_BWD, SDPA_BWD_DVDESC),
    IN(MOE_GROUPED_MATMUL, MOE_GROUPED_MATMUL_TOKEN_DESC), IN(MOE_GROUPED_MATMUL, MOE_GROUPED_MATMUL_WEIGHT_DESC), IN(MOE_GROUPED_MATMUL, MOE_GROUPED_MATMUL_FIRST_TOKEN_OFFSET_DESC),
    INO(MOE_GROUPED_MATMUL, MOE_GROUPED_MATMUL_TOKEN_INDEX_DESC), INO(MOE_GROUPED_MATMUL, MOE_GROUPED_MATMUL_TOKEN_KS_DESC), OUT(MOE_GROUPED_MATMUL, MOE_GROUPED_MATMUL_OUTPUT_DESC),
};
#undef IN
#undef INO
#undef OUT
#undef OUTO

// In the inference phase a normalization's mean and inverse variance are inputs.
bool isOutput(const BackendNode& op, const Port& p) {
    if (p.attr == CUDNN_ATTR_OPERATION_NORM_FWD_MEAN_DESC || p.attr == CUDNN_ATTR_OPERATION_NORM_FWD_INV_VARIANCE_DESC)
        return op.mode(CUDNN_ATTR_OPERATION_NORM_FWD_PHASE, CUDNN_NORM_FWD_INFERENCE) == CUDNN_NORM_FWD_TRAINING;
    return p.out;
}
template <typename F>
void eachTensor(const BackendNode& op, F&& fn) {   // fn(tensor descriptor, is an output)
    for (const Port& p : kPorts)
        if (p.op == op.type)
            for (size_t i = 0; i < op.nodeCount(p.attr); ++i) fn(*op.node(p.attr, i), isOutput(op, p));
}

// The tensors of one operation: from its descriptors, or as an execution resolved them.
using Lookup = std::function<const BackendTensor*(int attr, size_t i)>;

bool sameDims(const BackendTensor* a, const BackendTensor* b) { return a->dims == b->dims; }
// Every dim of `from` is 1 or that of `over`; one element goes with any shape.
bool broadcasts(const Dims& over, const Dims& from) {
    if (countOf(from) == 1) return true;
    if (from.size() != over.size()) return false;
    for (size_t d = 0; d < over.size(); ++d) if (from[d] != 1 && from[d] != over[d]) return false;
    return true;
}
bool divides(const Dims& over, const Dims& from) {
    if (from.size() != over.size()) return false;
    for (size_t d = 0; d < over.size(); ++d) if (over[d] % from[d]) return false;
    return true;
}

// ── Convolution geometry ─────────────────────────────────────────────────────
struct ConvShape {
    int64_t n = 0, c = 0, k = 0, cg = 0, groups = 1;
    Dims in, win, out, stride, dil, pre, post;
    bool flip = false;
};
// N, C and K with the group dim of the [N, G, C, ...] form folded in.
bool foldConv(const Dims& x, const Dims& w, const Dims& y, size_t s, ConvShape& c) {
    if (x.size() != w.size() || x.size() != y.size() || (x.size() != s + 2 && x.size() != s + 3)) return false;
    const size_t g = x.size() - s - 2;
    if (g && (x[1] != w[0] || x[1] != y[1])) return false;
    c.n = x[0];
    c.c = x[1] * (g ? x[2] : 1);
    c.k = w[0] * (g ? w[1] : 1);
    c.cg = w[1 + g];
    if (c.c % c.cg) return false;
    c.groups = c.c / c.cg;
    if ((g && c.groups != x[1]) || c.k % c.groups || y[0] != c.n || y[1] * (g ? y[2] : 1) != c.k) return false;
    c.in.assign(x.begin() + 2 + g, x.end());
    c.win.assign(w.begin() + 2 + g, w.end());
    c.out.assign(y.begin() + 2 + g, y.end());
    return true;
}
cudnnStatus_t convShape(const BackendNode& cv, const BackendTensor* x, const BackendTensor* w, const BackendTensor* y, ConvShape& c) {
    const size_t s = static_cast<size_t>(cv.integer(CUDNN_ATTR_CONVOLUTION_SPATIAL_DIMS, 0));
    if (!foldConv(x->dims, w->dims, y->dims, s, c)) return CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH;
    c.stride = cv.integers(CUDNN_ATTR_CONVOLUTION_FILTER_STRIDES);
    c.dil = cv.integers(CUDNN_ATTR_CONVOLUTION_DILATIONS);
    c.pre = cv.integers(CUDNN_ATTR_CONVOLUTION_PRE_PADDINGS);
    c.post = cv.integers(CUDNN_ATTR_CONVOLUTION_POST_PADDINGS);
    c.flip = cv.mode(CUDNN_ATTR_CONVOLUTION_CONV_MODE, CUDNN_CROSS_CORRELATION) == CUDNN_CONVOLUTION;
    for (size_t i = 0; i < s; ++i) {
        const int64_t room = c.in[i] + c.pre[i] + c.post[i] - c.dil[i] * (c.win[i] - 1) - 1;
        if (room < 0 || c.out[i] != room / c.stride[i] + 1) return CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH;
    }
    return CUDNN_STATUS_SUCCESS;
}

// ── Resampling geometry ──────────────────────────────────────────────────────
struct Resample {
    cudnnResampleMode_t mode;
    cudnnPaddingMode_t padding;
    bool nan;
    std::vector<cudnnFraction_t> stride, window, pre, post;
};
int64_t floorDiv(int64_t a, int64_t b) { const int64_t q = a / b; return q * b > a ? q - 1 : q; }
std::vector<cudnnFraction_t> fractions(const BackendNode& d, int name) {
    std::vector<cudnnFraction_t> f;
    const auto it = d.attrs.find(name);
    if (it == d.attrs.end()) return f;
    f.resize(static_cast<size_t>(it->second.count));
    for (size_t i = 0; i < f.size(); ++i) {
        if (it->second.type == CUDNN_TYPE_FRACTION) {
            std::memcpy(&f[i], it->second.bytes.data() + i * sizeof f[i], sizeof f[i]);
            if (f[i].denominator < 0) { f[i].numerator = -f[i].numerator; f[i].denominator = -f[i].denominator; }
        } else {
            std::memcpy(&f[i].numerator, it->second.bytes.data() + i * sizeof(int64_t), sizeof(int64_t));
            f[i].denominator = 1;
        }
    }
    return f;
}
Resample resampleOf(const BackendNode& d) {
    Resample r;
    r.mode = d.mode(CUDNN_ATTR_RESAMPLE_MODE, CUDNN_RESAMPLE_NEAREST);
    r.padding = d.mode(CUDNN_ATTR_RESAMPLE_PADDING_MODE, CUDNN_ZERO_PAD);
    r.nan = d.mode(CUDNN_ATTR_RESAMPLE_NAN_PROPAGATION, CUDNN_NOT_PROPAGATE_NAN) == CUDNN_PROPAGATE_NAN;
    r.stride = fractions(d, CUDNN_ATTR_RESAMPLE_STRIDES);
    r.window = fractions(d, CUDNN_ATTR_RESAMPLE_WINDOW_DIMS);
    r.pre = fractions(d, CUDNN_ATTR_RESAMPLE_PRE_PADDINGS);
    r.post = fractions(d, CUDNN_ATTR_RESAMPLE_POST_PADDINGS);
    return r;
}
// y = 1 + (x + pre + post - window) / stride, rounded down.
cudnnStatus_t checkResample(const BackendNode* desc, const BackendTensor* x, const BackendTensor* y, const BackendTensor* idx) {
    const Resample r = resampleOf(*desc);
    const size_t s = r.stride.size();
    if (x->dims.size() != s + 2 || y->dims.size() != s + 2 || x->dims[0] != y->dims[0] || x->dims[1] != y->dims[1])
        return CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH;
    if (idx && !sameDims(idx, y)) return CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH;
    for (size_t i = 0; i < s; ++i) {
        const int64_t den = r.pre[i].denominator * r.post[i].denominator * r.window[i].denominator;
        const int64_t num = x->dims[i + 2] * den + r.pre[i].numerator * (den / r.pre[i].denominator) +
                            r.post[i].numerator * (den / r.post[i].denominator) - r.window[i].numerator * (den / r.window[i].denominator);
        if (y->dims[i + 2] != 1 + floorDiv(num * r.stride[i].denominator, den * r.stride[i].numerator)) return CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH;
    }
    return CUDNN_STATUS_SUCCESS;
}

// ── Normalization shapes ─────────────────────────────────────────────────────
// The dims the statistics keep: 1 in every dim they are taken over.
Dims normStats(cudnnBackendNormMode_t mode, const Dims& x, const BackendTensor* scale) {
    Dims s = x;
    for (size_t d = 0; d < x.size(); ++d) {
        bool over = false;
        switch (mode) {
        case CUDNN_BATCH_NORM: over = d != 1; break;
        case CUDNN_INSTANCE_NORM: over = d >= 2; break;
        case CUDNN_ADA_LAYER_NORM: over = d >= 1 && (!scale || scale->dims[d] != 1); break;
        default: over = scale ? scale->dims[d] != 1 : d >= 1;   // layer and RMS: where scale has its dims
        }
        if (over) s[d] = 1;
    }
    return s;
}
cudnnStatus_t checkNorm(cudnnBackendNormMode_t mode, const BackendTensor* x, const BackendTensor* y,
                        std::initializer_list<const BackendTensor*> params, std::initializer_list<const BackendTensor*> stats,
                        const BackendTensor* scale) {
    if (mode == CUDNN_GROUP_NORM) return CUDNN_STATUS_NOT_SUPPORTED;   // as in cuDNN
    if (x->dims.size() < 2 || !sameDims(x, y)) return CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH;
    for (const BackendTensor* p : params)
        if (p && (p->dims.size() != x->dims.size() || !broadcasts(x->dims, p->dims))) return CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH;
    const Dims want = normStats(mode, x->dims, scale);
    for (const BackendTensor* p : stats) if (p && p->dims != want) return CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH;
    return CUDNN_STATUS_SUCCESS;
}

// ── Pointwise modes ──────────────────────────────────────────────────────────
bool isBackward(cudnnPointwiseMode_t m) { return m >= CUDNN_POINTWISE_RELU_BWD && m <= CUDNN_POINTWISE_GELU_APPROX_TANH_BWD; }
bool isBinary(cudnnPointwiseMode_t m) {
    switch (m) {
    case CUDNN_POINTWISE_ADD: case CUDNN_POINTWISE_ADD_SQUARE: case CUDNN_POINTWISE_DIV: case CUDNN_POINTWISE_MAX: case CUDNN_POINTWISE_MIN:
    case CUDNN_POINTWISE_MOD: case CUDNN_POINTWISE_MUL: case CUDNN_POINTWISE_POW: case CUDNN_POINTWISE_SUB: case CUDNN_POINTWISE_ATAN2:
    case CUDNN_POINTWISE_CMP_EQ: case CUDNN_POINTWISE_CMP_NEQ: case CUDNN_POINTWISE_CMP_GT: case CUDNN_POINTWISE_CMP_GE:
    case CUDNN_POINTWISE_CMP_LT: case CUDNN_POINTWISE_CMP_LE: case CUDNN_POINTWISE_LOGICAL_AND: case CUDNN_POINTWISE_LOGICAL_OR:
    case CUDNN_POINTWISE_BINARY_SELECT: return true;
    default: return false;
    }
}
cudnnStatus_t checkPointwise(const BackendNode& op, const Lookup& t) {
    const BackendNode& pw = *op.node(CUDNN_ATTR_OPERATION_POINTWISE_PW_DESCRIPTOR);
    const auto m = pw.mode(CUDNN_ATTR_POINTWISE_MODE, CUDNN_POINTWISE_IDENTITY);
    const BackendTensor *x = t(CUDNN_ATTR_OPERATION_POINTWISE_XDESC, 0), *b = t(CUDNN_ATTR_OPERATION_POINTWISE_BDESC, 0),
                        *y = t(CUDNN_ATTR_OPERATION_POINTWISE_YDESC, 0), *sel = t(CUDNN_ATTR_OPERATION_POINTWISE_TDESC, 0),
                        *dy = t(CUDNN_ATTR_OPERATION_POINTWISE_DYDESC, 0), *dx = t(CUDNN_ATTR_OPERATION_POINTWISE_DXDESC, 0);
    if (!x) return CUDNN_STATUS_BAD_PARAM;
    if (isBackward(m)) {
        if (!dy || !dx || b || sel) return CUDNN_STATUS_BAD_PARAM;
        return broadcasts(dx->dims, x->dims) && broadcasts(dx->dims, dy->dims) ? CUDNN_STATUS_SUCCESS : CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH;
    }
    if (!y || dy || dx || isBinary(m) != (b != nullptr) || (m == CUDNN_POINTWISE_BINARY_SELECT) != (sel != nullptr)) return CUDNN_STATUS_BAD_PARAM;
    if (!broadcasts(y->dims, x->dims) || (b && !broadcasts(y->dims, b->dims)) || (sel && !broadcasts(y->dims, sel->dims)))
        return CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH;
    if (m == CUDNN_POINTWISE_GEN_INDEX) {
        const int64_t axis = pw.integer(CUDNN_ATTR_POINTWISE_AXIS, -1);
        if (axis < 0 || axis >= static_cast<int64_t>(y->dims.size())) return CUDNN_STATUS_BAD_PARAM_OUT_OF_BOUND;
    }
    return CUDNN_STATUS_SUCCESS;
}

// ── Attention shapes ─────────────────────────────────────────────────────────
struct Attention { int64_t b, h, sq, skv, d, dv, hk, hv; };
// Q [B, H, Sq, D], K [B, Hk, Skv, D] and V [B, Hv, Skv, Dv]; with a page table K or V is the
// container [blocks, heads, block size, D] and Skv is what the table's blocks hold.
cudnnStatus_t attentionShape(const BackendTensor* q, const BackendTensor* k, const BackendTensor* v, const BackendTensor* tk,
                             const BackendTensor* tv, Attention& a) {
    for (const BackendTensor* t : {q, k, v}) if (t->dims.size() != 4) return CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH;
    for (const BackendTensor* t : {tk, tv}) if (t && t->dims.size() != 4) return CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH;
    a = {q->dims[0], q->dims[1], q->dims[2], tk ? tk->dims[2] * k->dims[2] : k->dims[2], q->dims[3], v->dims[3], k->dims[1], v->dims[1]};
    const int64_t sv = tv ? tv->dims[2] * v->dims[2] : v->dims[2];
    if (sv != a.skv || k->dims[3] != a.d || a.h % a.hk || a.h % a.hv || (tk ? tk : k)->dims[0] != a.b || (tv ? tv : v)->dims[0] != a.b)
        return CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH;
    return CUDNN_STATUS_SUCCESS;
}
bool perBatch(const BackendTensor* t, int64_t b) { return !t || t->count() == b || t->count() == 1; }

// ── The shape rules of every operation ───────────────────────────────────────
#define ATTR(a) CUDNN_ATTR_OPERATION_##a
cudnnStatus_t checkShapes(const BackendNode& op, const Lookup& t) {
    constexpr cudnnStatus_t kShape = CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH;
    auto need = [&](int a) { return t(a, 0); };
    ConvShape cs;
    switch (op.type) {
    case CUDNN_BACKEND_OPERATION_CONVOLUTION_FORWARD_DESCRIPTOR:
        return convShape(*op.node(ATTR(CONVOLUTION_FORWARD_CONV_DESC)), need(ATTR(CONVOLUTION_FORWARD_X)), need(ATTR(CONVOLUTION_FORWARD_W)), need(ATTR(CONVOLUTION_FORWARD_Y)), cs);
    case CUDNN_BACKEND_OPERATION_CONVOLUTION_BACKWARD_DATA_DESCRIPTOR:
        return convShape(*op.node(ATTR(CONVOLUTION_BWD_DATA_CONV_DESC)), need(ATTR(CONVOLUTION_BWD_DATA_DX)), need(ATTR(CONVOLUTION_BWD_DATA_W)), need(ATTR(CONVOLUTION_BWD_DATA_DY)), cs);
    case CUDNN_BACKEND_OPERATION_CONVOLUTION_BACKWARD_FILTER_DESCRIPTOR:
        return convShape(*op.node(ATTR(CONVOLUTION_BWD_FILTER_CONV_DESC)), need(ATTR(CONVOLUTION_BWD_FILTER_X)), need(ATTR(CONVOLUTION_BWD_FILTER_DW)), need(ATTR(CONVOLUTION_BWD_FILTER_DY)), cs);
    case CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR:
        return checkPointwise(op, t);
    case CUDNN_BACKEND_OPERATION_GEN_STATS_DESCRIPTOR: {
        const BackendTensor *x = need(ATTR(GENSTATS_XDESC)), *s = need(ATTR(GENSTATS_SUMDESC)), *q = need(ATTR(GENSTATS_SQSUMDESC));
        return s->dims == q->dims && s->dims.size() == x->dims.size() && broadcasts(x->dims, s->dims) ? CUDNN_STATUS_SUCCESS : kShape;
    }
    case CUDNN_BACKEND_OPERATION_BN_FINALIZE_STATISTICS_DESCRIPTOR: {
        const bool training = op.mode(ATTR(BN_FINALIZE_STATS_MODE), CUDNN_BN_FINALIZE_STATISTICS_TRAINING) == CUDNN_BN_FINALIZE_STATISTICS_TRAINING;
        const BackendTensor* pm = t(ATTR(BN_FINALIZE_PREV_RUNNING_MEAN_DESC), 0);
        const BackendTensor* pv = t(ATTR(BN_FINALIZE_PREV_RUNNING_VAR_DESC), 0);
        if (training) {
            if (!t(ATTR(BN_FINALIZE_Y_SUM_DESC), 0) || !t(ATTR(BN_FINALIZE_Y_SQ_SUM_DESC), 0) || !t(ATTR(BN_FINALIZE_ACCUM_COUNT_DESC), 0)) return CUDNN_STATUS_BAD_PARAM;
            if ((t(ATTR(BN_FINALIZE_UPDATED_RUNNING_MEAN_DESC), 0) && (!pm || !t(ATTR(BN_FINALIZE_EXP_AVERATE_FACTOR_DESC), 0))) ||
                (t(ATTR(BN_FINALIZE_UPDATED_RUNNING_VAR_DESC), 0) && (!pv || !t(ATTR(BN_FINALIZE_EXP_AVERATE_FACTOR_DESC), 0)))) return CUDNN_STATUS_BAD_PARAM;
        } else if (!pm || !pv) {
            return CUDNN_STATUS_BAD_PARAM;
        }
        const BackendTensor* scale = need(ATTR(BN_FINALIZE_SCALE_DESC));
        for (int a : {ATTR(BN_FINALIZE_Y_SUM_DESC), ATTR(BN_FINALIZE_Y_SQ_SUM_DESC), ATTR(BN_FINALIZE_BIAS_DESC), ATTR(BN_FINALIZE_PREV_RUNNING_MEAN_DESC),
                      ATTR(BN_FINALIZE_PREV_RUNNING_VAR_DESC), ATTR(BN_FINALIZE_UPDATED_RUNNING_MEAN_DESC), ATTR(BN_FINALIZE_UPDATED_RUNNING_VAR_DESC),
                      ATTR(BN_FINALIZE_SAVED_MEAN_DESC), ATTR(BN_FINALIZE_SAVED_INV_STD_DESC), ATTR(BN_FINALIZE_EQ_SCALE_DESC), ATTR(BN_FINALIZE_EQ_BIAS_DESC)})
            if (const BackendTensor* p = t(a, 0)) if (!sameDims(p, scale)) return kShape;
        for (int a : {ATTR(BN_FINALIZE_ACCUM_COUNT_DESC), ATTR(BN_FINALIZE_EPSILON_DESC), ATTR(BN_FINALIZE_EXP_AVERATE_FACTOR_DESC)})
            if (const BackendTensor* p = t(a, 0)) if (p->count() != 1) return kShape;
        return CUDNN_STATUS_SUCCESS;
    }
    case CUDNN_BACKEND_OPERATION_MATMUL_DESCRIPTOR: {
        const BackendTensor *a = need(ATTR(MATMUL_ADESC)), *b = need(ATTR(MATMUL_BDESC)), *c = need(ATTR(MATMUL_CDESC));
        const size_t r = c->dims.size();
        if (r < 2 || a->dims.size() < 2 || b->dims.size() < 2) return CUDNN_STATUS_NOT_SUPPORTED;
        const int64_t irregular = op.integer(ATTR(MATMUL_IRREGULARLY_STRIDED_BATCH_COUNT), 1);
        if (irregular < 1) return CUDNN_STATUS_BAD_PARAM;
        if (irregular > 1) return CUDNN_STATUS_NOT_SUPPORTED;   // the pack has no way to name the matrices
        if (a->dims.size() != r || b->dims.size() != r || a->dims[r - 2] != c->dims[r - 2] || a->dims[r - 1] != b->dims[r - 2] || b->dims[r - 1] != c->dims[r - 1])
            return kShape;
        const Dims bc(c->dims.begin(), c->dims.end() - 2), ba(a->dims.begin(), a->dims.end() - 2), bb(b->dims.begin(), b->dims.end() - 2);
        if (!divides(bc, ba) || !divides(bc, bb)) return kShape;
        for (int o : {ATTR(MATMUL_GEMM_M_OVERRIDE_DESC), ATTR(MATMUL_GEMM_N_OVERRIDE_DESC), ATTR(MATMUL_GEMM_K_OVERRIDE_DESC)})
            if (const BackendTensor* p = t(o, 0)) {
                if (p->count() == 1) continue;
                if (p->dims.size() != r || p->dims[r - 1] != 1 || p->dims[r - 2] != 1 || !broadcasts(bc, Dims(p->dims.begin(), p->dims.end() - 2))) return kShape;
            }
        return CUDNN_STATUS_SUCCESS;
    }
    case CUDNN_BACKEND_OPERATION_REDUCTION_DESCRIPTOR:
        return divides(need(ATTR(REDUCTION_XDESC))->dims, need(ATTR(REDUCTION_YDESC))->dims) ? CUDNN_STATUS_SUCCESS : kShape;
    case CUDNN_BACKEND_OPERATION_BN_BWD_WEIGHTS_DESCRIPTOR: {
        const BackendTensor *x = need(ATTR(BN_BWD_WEIGHTS_X_DESC)), *scale = need(ATTR(BN_BWD_WEIGHTS_BN_SCALE_DESC));
        if (!sameDims(x, need(ATTR(BN_BWD_WEIGHTS_DY_DESC))) || scale->dims.size() != x->dims.size() || !broadcasts(x->dims, scale->dims)) return kShape;
        for (int a : {ATTR(BN_BWD_WEIGHTS_MEAN_DESC), ATTR(BN_BWD_WEIGHTS_INVSTD_DESC), ATTR(BN_BWD_WEIGHTS_DBN_SCALE_DESC), ATTR(BN_BWD_WEIGHTS_DBN_BIAS_DESC),
                      ATTR(BN_BWD_WEIGHTS_EQ_DY_SCALE_DESC), ATTR(BN_BWD_WEIGHTS_EQ_X_SCALE_DESC), ATTR(BN_BWD_WEIGHTS_EQ_BIAS)})
            if (!sameDims(need(a), scale)) return kShape;
        return CUDNN_STATUS_SUCCESS;
    }
    case CUDNN_BACKEND_OPERATION_RESAMPLE_FWD_DESCRIPTOR:
        return checkResample(op.node(ATTR(RESAMPLE_FWD_DESC)), need(ATTR(RESAMPLE_FWD_XDESC)), need(ATTR(RESAMPLE_FWD_YDESC)), t(ATTR(RESAMPLE_FWD_IDXDESC), 0));
    case CUDNN_BACKEND_OPERATION_RESAMPLE_BWD_DESCRIPTOR: {
        const BackendTensor *dx = need(ATTR(RESAMPLE_BWD_DXDESC)), *dy = need(ATTR(RESAMPLE_BWD_DYDESC)), *x = t(ATTR(RESAMPLE_BWD_XDESC), 0),
                            *y = t(ATTR(RESAMPLE_BWD_YDESC), 0), *idx = t(ATTR(RESAMPLE_BWD_IDXDESC), 0);
        const BackendNode* d = op.node(ATTR(RESAMPLE_BWD_DESC));
        if ((x && !sameDims(x, dx)) || (y && !sameDims(y, dy))) return kShape;
        if (resampleOf(*d).mode == CUDNN_RESAMPLE_MAXPOOL && !idx && !x) return CUDNN_STATUS_BAD_PARAM;
        return checkResample(d, dx, dy, idx);
    }
    case CUDNN_BACKEND_OPERATION_CONCAT_DESCRIPTOR: {
        const BackendTensor* y = need(ATTR(CONCAT_OUTPUT_DESC));
        const int64_t axis = op.integer(ATTR(CONCAT_AXIS), 0), n = static_cast<int64_t>(op.nodeCount(ATTR(CONCAT_INPUT_DESCS)));
        const int64_t inplace = op.integer(ATTR(CONCAT_INPLACE_INDEX), -1);
        if (axis < 0 || axis >= static_cast<int64_t>(y->dims.size()) || (op.has(ATTR(CONCAT_INPLACE_INDEX)) && (inplace < 0 || inplace >= n))) return CUDNN_STATUS_BAD_PARAM_OUT_OF_BOUND;
        int64_t sum = 0;
        for (int64_t i = 0; i < n; ++i) {
            Dims d = t(ATTR(CONCAT_INPUT_DESCS), static_cast<size_t>(i))->dims;
            if (d.size() != y->dims.size()) return kShape;
            sum += d[axis];
            d[axis] = y->dims[axis];
            if (d != y->dims) return kShape;
        }
        return sum == y->dims[axis] ? CUDNN_STATUS_SUCCESS : kShape;
    }
    case CUDNN_BACKEND_OPERATION_SIGNAL_DESCRIPTOR: {
        const BackendTensor *flag = need(ATTR(SIGNAL_FLAGDESC)), *y = t(ATTR(SIGNAL_YDESC), 0);
        if (flag->isVirtual || flag->byValue || flag->count() != 1 || (y && !sameDims(need(ATTR(SIGNAL_XDESC)), y))) return CUDNN_STATUS_BAD_PARAM;
        return flag->type == CUDNN_DATA_INT64 || flag->type == CUDNN_DATA_INT32 ? CUDNN_STATUS_SUCCESS : CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE;
    }
    case CUDNN_BACKEND_OPERATION_NORM_FORWARD_DESCRIPTOR: {
        const auto m = op.mode(ATTR(NORM_FWD_MODE), CUDNN_LAYER_NORM);
        const bool training = op.mode(ATTR(NORM_FWD_PHASE), CUDNN_NORM_FWD_INFERENCE) == CUDNN_NORM_FWD_TRAINING;
        const BackendTensor *x = need(ATTR(NORM_FWD_XDESC)), *scale = t(ATTR(NORM_FWD_SCALE_DESC), 0), *mean = t(ATTR(NORM_FWD_MEAN_DESC), 0),
                            *inv = t(ATTR(NORM_FWD_INV_VARIANCE_DESC), 0);
        if (op.nodeCount(ATTR(NORM_FWD_PEER_STAT_DESCS)) > 1) return CUDNN_STATUS_NOT_SUPPORTED;   // statistics across GPUs
        if (!training && m == CUDNN_BATCH_NORM && (!mean || !inv)) return CUDNN_STATUS_NOT_SUPPORTED;
        if ((t(ATTR(NORM_FWD_OUTPUT_RUNNING_MEAN_DESC), 0) && !t(ATTR(NORM_FWD_INPUT_RUNNING_MEAN_DESC), 0)) ||
            (t(ATTR(NORM_FWD_OUTPUT_RUNNING_VAR_DESC), 0) && !t(ATTR(NORM_FWD_INPUT_RUNNING_VAR_DESC), 0)) ||
            ((t(ATTR(NORM_FWD_OUTPUT_RUNNING_MEAN_DESC), 0) || t(ATTR(NORM_FWD_OUTPUT_RUNNING_VAR_DESC), 0)) && !t(ATTR(NORM_FWD_EXP_AVG_FACTOR_DESC), 0)))
            return CUDNN_STATUS_BAD_PARAM;
        if (need(ATTR(NORM_FWD_EPSILON_DESC))->count() != 1 || (t(ATTR(NORM_FWD_EXP_AVG_FACTOR_DESC), 0) && t(ATTR(NORM_FWD_EXP_AVG_FACTOR_DESC), 0)->count() != 1)) return kShape;
        return checkNorm(m, x, need(ATTR(NORM_FWD_YDESC)), {scale, t(ATTR(NORM_FWD_BIAS_DESC), 0)},
                         {mean, inv, t(ATTR(NORM_FWD_INPUT_RUNNING_MEAN_DESC), 0), t(ATTR(NORM_FWD_INPUT_RUNNING_VAR_DESC), 0),
                          t(ATTR(NORM_FWD_OUTPUT_RUNNING_MEAN_DESC), 0), t(ATTR(NORM_FWD_OUTPUT_RUNNING_VAR_DESC), 0)}, scale);
    }
    case CUDNN_BACKEND_OPERATION_NORM_BACKWARD_DESCRIPTOR: {
        const auto m = op.mode(ATTR(NORM_BWD_MODE), CUDNN_LAYER_NORM);
        const BackendTensor *x = need(ATTR(NORM_BWD_XDESC)), *scale = t(ATTR(NORM_BWD_SCALE_DESC), 0), *mean = t(ATTR(NORM_BWD_MEAN_DESC), 0),
                            *inv = t(ATTR(NORM_BWD_INV_VARIANCE_DESC), 0), *eps = t(ATTR(NORM_BWD_EPSILON_DESC), 0);
        if (op.nodeCount(ATTR(NORM_BWD_PEER_STAT_DESCS)) > 1) return CUDNN_STATUS_NOT_SUPPORTED;
        if ((!inv || (m != CUDNN_RMS_NORM && !mean)) && !eps) return CUDNN_STATUS_BAD_PARAM;   // to compute the statistics again
        if (eps && eps->count() != 1) return kShape;
        if (!sameDims(x, need(ATTR(NORM_BWD_DYDESC)))) return kShape;
        return checkNorm(m, x, need(ATTR(NORM_BWD_DXDESC)), {scale, t(ATTR(NORM_BWD_DSCALE_DESC), 0), t(ATTR(NORM_BWD_DBIAS_DESC), 0)}, {mean, inv}, scale);
    }
    case CUDNN_BACKEND_OPERATION_RESHAPE_DESCRIPTOR: {
        // a view: y names the elements of x's memory by its own dims and strides
        const BackendTensor *x = need(ATTR(RESHAPE_XDESC)), *y = need(ATTR(RESHAPE_YDESC));
        if (x->ragged || y->ragged) return CUDNN_STATUS_NOT_SUPPORTED;
        if (x->type != y->type) return CUDNN_STATUS_BAD_PARAM;
        return x->count() == y->count() && y->span() <= x->span() ? CUDNN_STATUS_SUCCESS : kShape;
    }
    case CUDNN_BACKEND_OPERATION_RNG_DESCRIPTOR:
        for (int a : {ATTR(RNG_SEED), ATTR(RNG_OFFSET_DESC)}) if (const BackendTensor* p = t(a, 0)) if (p->count() != 1) return kShape;
        return CUDNN_STATUS_SUCCESS;
    case CUDNN_BACKEND_OPERATION_PAGED_CACHE_LOAD_DESCRIPTOR: {
        const BackendTensor *c = need(ATTR(PAGED_CACHE_LOAD_CONTAINER_DESC)), *y = need(ATTR(PAGED_CACHE_LOAD_YDESC)), *table = need(ATTR(PAGED_CACHE_LOAD_PAGE_TABLE_DESC)),
                            *seq = need(ATTR(PAGED_CACHE_LOAD_SEQUENCE_DESC));
        for (const BackendTensor* p : {c, y, table}) if (p->dims.size() != 4) return kShape;
        if (table->type != CUDNN_DATA_INT32 || (seq->type != CUDNN_DATA_INT32 && seq->type != CUDNN_DATA_INT64)) return CUDNN_STATUS_BAD_PARAM;
        const int64_t bs = c->dims[2], d = c->dims[3];
        auto fits = [&](int64_t len, int64_t width) { return width == d && (len + bs - 1) / bs == table->dims[2]; };
        if (y->dims[1] != c->dims[1] || table->dims[0] != y->dims[0] || seq->count() != y->dims[0] || (!fits(y->dims[2], y->dims[3]) && !fits(y->dims[3], y->dims[2]))) return kShape;
        return CUDNN_STATUS_SUCCESS;
    }
    case CUDNN_BACKEND_OPERATION_BLOCK_SCALE_QUANTIZE_DESCRIPTOR: {
        const BackendTensor *x = need(ATTR(BLOCK_SCALE_QUANTIZE_XDESC)), *y = need(ATTR(BLOCK_SCALE_QUANTIZE_YDESC)), *s = need(ATTR(BLOCK_SCALE_QUANTIZE_SCALE_DESC));
        if (!sameDims(x, y) || !divides(x->dims, s->dims) || x->count() != s->count() * op.integer(ATTR(BLOCK_SCALE_QUANTIZE_BLOCK_SIZE), 0)) return kShape;
        return y->type == CUDNN_DATA_FP8_E4M3 || y->type == CUDNN_DATA_FP8_E5M2 || y->type == CUDNN_DATA_FP4_E2M1 ? CUDNN_STATUS_SUCCESS : CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE;
    }
    case CUDNN_BACKEND_OPERATION_BLOCK_SCALE_DEQUANTIZE_DESCRIPTOR: {
        const BackendTensor *x = need(ATTR(BLOCK_SCALE_DEQUANTIZE_XDESC)), *y = need(ATTR(BLOCK_SCALE_DEQUANTIZE_YDESC)), *s = need(ATTR(BLOCK_SCALE_DEQUANTIZE_SCALE_DESC));
        if (!sameDims(x, y) || !divides(x->dims, s->dims)) return kShape;
        int64_t block = 1;
        for (int64_t b : op.integers(ATTR(BLOCK_SCALE_DEQUANTIZE_BLOCK_SIZE))) block *= b;
        // NVIDIA documents no meaning for NEG_SCALE
        if (op.integer(ATTR(BLOCK_SCALE_DEQUANTIZE_NEG_SCALE), 0)) return CUDNN_STATUS_NOT_SUPPORTED;
        return x->count() == s->count() * block ? CUDNN_STATUS_SUCCESS : kShape;
    }
    case CUDNN_BACKEND_OPERATION_SDPA_FWD_DESCRIPTOR: {
        Attention a;
        if (cudnnStatus_t e = attentionShape(need(ATTR(SDPA_FWD_QDESC)), need(ATTR(SDPA_FWD_KDESC)), need(ATTR(SDPA_FWD_VDESC)), t(ATTR(SDPA_FWD_PAGE_TABLE_KDESC), 0), t(ATTR(SDPA_FWD_PAGE_TABLE_VDESC), 0), a)) return e;
        const BackendTensor *stats = t(ATTR(SDPA_FWD_STATSDESC), 0), *mask = t(ATTR(SDPA_FWD_BLOCK_MASK_DESC), 0), *scale = t(ATTR(SDPA_FWD_SCALEDESC), 0);
        if (need(ATTR(SDPA_FWD_ODESC))->dims != Dims{a.b, a.h, a.sq, a.dv} || (stats && stats->dims != Dims{a.b, a.h, a.sq, 1}) || (scale && scale->count() != 1) ||
            !perBatch(t(ATTR(SDPA_FWD_SEQ_LEN_QDESC), 0), a.b) || !perBatch(t(ATTR(SDPA_FWD_SEQ_LEN_KVDESC), 0), a.b)) return kShape;
        if (mask && (mask->type != CUDNN_DATA_UINT8 || !broadcasts({a.b, a.h, (a.sq + 127) / 128, ((a.skv + 127) / 128 + 7) / 8}, mask->dims) || mask->dims.size() != 4)) return kShape;
        return CUDNN_STATUS_SUCCESS;
    }
    case CUDNN_BACKEND_OPERATION_SDPA_BWD_DESCRIPTOR: {
        Attention a;
        const BackendTensor *q = need(ATTR(SDPA_BWD_QDESC)), *k = need(ATTR(SDPA_BWD_KDESC)), *v = need(ATTR(SDPA_BWD_VDESC)), *stats = t(ATTR(SDPA_BWD_STATSDESC), 0),
                            *scale = t(ATTR(SDPA_BWD_SCALEDESC), 0), *o = t(ATTR(SDPA_BWD_ODESC), 0), *dq = t(ATTR(SDPA_BWD_DQDESC), 0), *dk = t(ATTR(SDPA_BWD_DKDESC), 0),
                            *dv = t(ATTR(SDPA_BWD_DVDESC), 0);
        if (cudnnStatus_t e = attentionShape(q, k, v, nullptr, nullptr, a)) return e;
        const Dims od{a.b, a.h, a.sq, a.dv};
        if (need(ATTR(SDPA_BWD_DODDESC))->dims != od || (o && o->dims != od) || (stats && stats->dims != Dims{a.b, a.h, a.sq, 1}) || (scale && scale->count() != 1) || (dq && !sameDims(dq, q)) ||
            (dk && !sameDims(dk, k)) || (dv && !sameDims(dv, v)) || !perBatch(t(ATTR(SDPA_BWD_SEQ_LEN_QDESC), 0), a.b) || !perBatch(t(ATTR(SDPA_BWD_SEQ_LEN_KVDESC), 0), a.b)) return kShape;
        return CUDNN_STATUS_SUCCESS;
    }
    case CUDNN_BACKEND_OPERATION_MOE_GROUPED_MATMUL_DESCRIPTOR: {
        const auto m = op.mode(ATTR(MOE_GROUPED_MATMUL_MODE), CUDNN_MOE_GROUPED_MATMUL_MODE_NONE);
        const BackendTensor *tok = need(ATTR(MOE_GROUPED_MATMUL_TOKEN_DESC)), *w = need(ATTR(MOE_GROUPED_MATMUL_WEIGHT_DESC)), *first = need(ATTR(MOE_GROUPED_MATMUL_FIRST_TOKEN_OFFSET_DESC)),
                            *y = need(ATTR(MOE_GROUPED_MATMUL_OUTPUT_DESC)), *index = t(ATTR(MOE_GROUPED_MATMUL_TOKEN_INDEX_DESC), 0), *ks = t(ATTR(MOE_GROUPED_MATMUL_TOKEN_KS_DESC), 0);
        const int64_t topK = op.integer(ATTR(MOE_GROUPED_MATMUL_TOP_K), 0);
        if ((m != CUDNN_MOE_GROUPED_MATMUL_MODE_NONE && !index) || (m == CUDNN_MOE_GROUPED_MATMUL_MODE_SCATTER && (!ks || topK < 1))) return CUDNN_STATUS_BAD_PARAM;
        if (tok->dims.size() != 3 || w->dims.size() != 3 || y->dims.size() != 3 || tok->dims[0] != 1 || y->dims[0] != 1) return kShape;
        const int64_t routed = m == CUDNN_MOE_GROUPED_MATMUL_MODE_GATHER ? index->count() : tok->dims[1];
        if (tok->dims[2] != w->dims[1] || y->dims[2] != w->dims[2] || y->dims[1] != routed || first->count() % w->dims[0]) return kShape;
        if (m == CUDNN_MOE_GROUPED_MATMUL_MODE_SCATTER && (index->count() != routed || ks->count() != routed || routed % topK)) return kShape;
        return CUDNN_STATUS_SUCCESS;
    }
    default:   // the band matrix operations: NVIDIA documents neither their layout nor their masks
        return CUDNN_STATUS_NOT_SUPPORTED;
    }
}

// ── Execution ────────────────────────────────────────────────────────────────
// c[m, n] = a[m, k] b[k, n], every matrix row-major with its own leading dim.
void multiply(bool floats, int64_t m, int64_t n, int64_t k, const double* a, int64_t lda, const double* b, int64_t ldb, double* c, int64_t ldc) {
    if (m <= 0 || n <= 0) return;
    if (floats && k > 0) {
        std::vector<float> fa(m * k), fb(k * n), fc(m * n);
        for (int64_t i = 0; i < m; ++i) for (int64_t j = 0; j < k; ++j) fa[i * k + j] = static_cast<float>(a[i * lda + j]);
        for (int64_t i = 0; i < k; ++i) for (int64_t j = 0; j < n; ++j) fb[i * n + j] = static_cast<float>(b[i * ldb + j]);
        vgre::xla::gemm_f32(false, false, m, n, k, fa.data(), fb.data(), fc.data());
        for (int64_t i = 0; i < m; ++i) for (int64_t j = 0; j < n; ++j) c[i * ldc + j] = fc[i * n + j];
        return;
    }
    for (int64_t i = 0; i < m; ++i) {
        std::fill(c + i * ldc, c + i * ldc + n, 0.0);
        for (int64_t l = 0; l < k; ++l) {
            const double v = a[i * lda + l];
            for (int64_t j = 0; j < n; ++j) c[i * ldc + j] += v * b[l * ldb + j];
        }
    }
}
template <typename F>
void eachBatch(int64_t n, F&& fn) {
    if (n > 1) vgre::xla::ThreadPool::global().parallelFor(n, 1, fn);
    else if (n == 1) fn(0);
}

double sigmoid(double x) { return x >= 0.0 ? 1.0 / (1.0 + std::exp(-x)) : std::exp(x) / (1.0 + std::exp(x)); }

// Philox4x32-10 (Salmon et al. 2011): the generator cuDNN documents for its Rng operation.
std::array<uint32_t, 4> philox(uint64_t key, uint64_t counter, uint64_t subsequence) {
    std::array<uint32_t, 4> c{static_cast<uint32_t>(counter), static_cast<uint32_t>(counter >> 32), static_cast<uint32_t>(subsequence), static_cast<uint32_t>(subsequence >> 32)};
    uint32_t k0 = static_cast<uint32_t>(key), k1 = static_cast<uint32_t>(key >> 32);
    for (int r = 0; r < 10; ++r, k0 += 0x9E3779B9u, k1 += 0xBB67AE85u) {
        const uint64_t a = uint64_t(0xD2511F53u) * c[0], b = uint64_t(0xCD9E8D57u) * c[2];
        c = {static_cast<uint32_t>(b >> 32) ^ c[1] ^ k0, static_cast<uint32_t>(b), static_cast<uint32_t>(a >> 32) ^ c[3] ^ k1, static_cast<uint32_t>(a)};
    }
    return c;
}

class Run {
public:
    explicit Run(const PlanBinding& b) : b_(b) {}

    cudnnStatus_t operation(const BackendNode& op);

private:
    const PlanBinding& b_;
    std::unordered_map<int64_t, std::vector<uint8_t>> virtual_;
    cudnnContext handle_;

    const BackendTensor* tensor(const BackendNode& op, int attr, size_t i = 0) const {
        const BackendNode* d = op.node(attr, i);
        if (!d) return nullptr;
        const auto it = b_.tensors.find(d->integer(CUDNN_ATTR_TENSOR_UNIQUE_ID, 0));
        return it == b_.tensors.end() ? nullptr : &it->second;
    }
    void* memory(const BackendTensor& t) {
        if (!t.isVirtual) { const auto it = b_.pointers.find(t.uid); return it == b_.pointers.end() ? nullptr : it->second; }
        std::vector<uint8_t>& v = virtual_[t.uid];
        const size_t bytes = static_cast<size_t>((t.span() * backendTypeBits(t.type) + 7) / 8);
        if (v.size() < bytes) v.resize(bytes);
        return v.data();
    }
    // Where each batch of a ragged tensor starts, and one past the last; empty for the others.
    Dims offsets(const BackendTensor& t) {
        Dims o;
        if (!t.ragged) return o;
        const auto it = b_.tensors.find(t.raggedUid);
        const void* p = it == b_.tensors.end() ? nullptr : memory(it->second);
        if (p) for (int64_t i = 0; i <= t.dims[0]; ++i) o.push_back(static_cast<int64_t>(loadOne(it->second.type, p, i)));
        return o;
    }
    // Visits a tensor's elements: fn(offset in memory, index). A ragged tensor's elements past the
    // end of their batch do not exist and are left out.
    template <typename F>
    void elements(const BackendTensor& t, bool parallel, F&& fn) {
        const Axes at = memoryAxes(t);
        if (!t.ragged) { walk<1>(t.dims, {&at}, parallel, [&](const std::array<int64_t, 1>& o, int64_t i) { fn(o[0], i); }); return; }
        const Dims start = offsets(t);
        const int64_t per = countOf(t.dims, 1, t.dims.size());
        if (!start.empty())
            walk<1>(t.dims, {&at}, parallel, [&](const std::array<int64_t, 1>& o, int64_t i) {
                const int64_t b = i / per;
                if (o[0] < start[b + 1] - start[b]) fn(start[b] + o[0], i);
            });
    }
    Values load(const BackendTensor& t) {
        Values v(t.count(), 0.0);
        const void* p = memory(t);
        if (t.type == CUDNN_DATA_FLOAT) elements(t, true, [&](int64_t o, int64_t i) { v[i] = static_cast<const float*>(p)[o]; });
        else elements(t, true, [&](int64_t o, int64_t i) { v[i] = loadOne(t.type, p, o); });
        return v;
    }
    void store(const BackendTensor& t, const Values& v) {
        void* p = memory(t);
        if (t.type == CUDNN_DATA_FLOAT) elements(t, true, [&](int64_t o, int64_t i) { static_cast<float*>(p)[o] = static_cast<float>(v[i]); });
        else elements(t, backendTypeBits(t.type) >= 8, [&](int64_t o, int64_t i) { storeOne(t.type, p, o, v[i]); });
    }
    // y = alpha * v + beta * y
    void blend(const BackendTensor& t, Values& v, double alpha, double beta) {
        if (alpha != 1.0) for (double& x : v) x *= alpha;
        if (beta != 0.0) { const Values y = load(t); for (size_t i = 0; i < v.size(); ++i) v[i] += beta * y[i]; }
        store(t, v);
    }
    double scalar(const BackendTensor* t, double def) { return t ? load(*t)[0] : def; }
    Values loadOr(const BackendTensor* t, double def) { return t ? load(*t) : Values(1, def); }
    static Dims dimsOr(const BackendTensor* t) { return t ? t->dims : Dims{1}; }
    // Sequence lengths per batch, within [0, max].
    Dims lengths(const BackendTensor* t, int64_t batches, int64_t max) {
        Dims l(batches, max);
        if (t) { const Values v = load(*t); for (int64_t i = 0; i < batches; ++i) l[i] = std::min(std::max(static_cast<int64_t>(v[v.size() == 1 ? 0 : i]), int64_t(0)), max); }
        return l;
    }

    cudnnStatus_t convolution(const BackendNode& op, const BackendNode& cv, const BackendTensor& x, const BackendTensor& w, const BackendTensor& y, int direction, double alpha, double beta);
    void pointwise(const BackendNode& op);
    void finalizeStatistics(const BackendNode& op);
    void backwardWeights(const BackendNode& op);
    void matmul(const BackendNode& op);
    void reduction(const BackendNode& op);
    void resample(const BackendNode& op, bool backward);
    void normForward(const BackendNode& op);
    void normBackward(const BackendNode& op);
    void rng(const BackendNode& op);
    Values paged(const BackendTensor& container, const BackendTensor& table, const Dims& lens, int64_t len);
    void pagedCacheLoad(const BackendNode& op);
    void blockQuantize(const BackendNode& op);
    void attentionForward(const BackendNode& op);
    void attentionBackward(const BackendNode& op);
    cudnnStatus_t moe(const BackendNode& op);
};

// ── Convolution: direction 0 computes y, 1 dx, 2 dw ──────────────────────────
// Cells of a padded image around the image's own: fn(cell in the padded one, cell in the image).
template <typename F>
void eachInner(const Dims& in, const Dims& pre, const Dims& padded, F&& fn) {
    const Dims sp = packedStrides(padded);
    const int64_t n = countOf(in);
    for (int64_t e = 0; e < n; ++e) {
        int64_t rem = e, at = 0;
        for (size_t d = in.size(); d-- > 0;) { at += (rem % in[d] + pre[d]) * sp[d]; rem /= in[d]; }
        fn(at, e);
    }
}
// Every product of the convolution for one image and one output channel: fn(cell of y, tap, cell
// of x) with the tap as the filter stores it.
template <typename F>
void eachTap(const ConvShape& c, F&& fn) {
    const int64_t cells = countOf(c.out), taps = countOf(c.win);
    const size_t s = c.in.size();
    Dims pos(s);
    for (int64_t o = 0; o < cells; ++o) {
        int64_t rem = o;
        for (size_t d = s; d-- > 0;) { pos[d] = rem % c.out[d] * c.stride[d] - c.pre[d]; rem /= c.out[d]; }
        for (int64_t t = 0; t < taps; ++t) {
            int64_t r = t, at = 0, mul = 1;
            bool inside = true;
            for (size_t d = s; d-- > 0;) {
                const int64_t i = pos[d] + r % c.win[d] * c.dil[d];
                r /= c.win[d];
                inside = inside && i >= 0 && i < c.in[d];
                at += i * mul;
                mul *= c.in[d];
            }
            if (inside) fn(o, c.flip ? taps - 1 - t : t, at);
        }
    }
}
cudnnStatus_t Run::convolution(const BackendNode&, const BackendNode& cv, const BackendTensor& x, const BackendTensor& w, const BackendTensor& y, int direction, double alpha, double beta) {
    ConvShape c;
    if (cudnnStatus_t e = convShape(cv, &x, &w, &y, c)) return e;
    const BackendTensor& out = direction == 0 ? y : direction == 1 ? x : w;
    const Values xv = direction == 1 ? Values() : load(x), wv = direction == 2 ? Values() : load(w), yv = direction == 0 ? Values() : load(y);
    Values r(out.count(), 0.0);
    const size_t s = c.in.size();
    const bool int8 = direction == 0 && x.type == CUDNN_DATA_INT8 && w.type == CUDNN_DATA_INT8;
    const bool floats = isSmallFloat(x.type) && isSmallFloat(w.type) && isSmallFloat(y.type);
    int64_t largest = std::max({countOf(c.in), countOf(c.out), countOf(c.win), c.n, c.c, c.k});
    if ((int8 || floats) && s <= 3 && largest < std::numeric_limits<int>::max()) {
        // the image padded by hand when its two sides are padded differently
        const bool even = c.pre == c.post;
        Dims padded = c.in, pad = c.pre;
        if (!even) for (size_t d = 0; d < s; ++d) { padded[d] += c.pre[d] + c.post[d]; pad[d] = 0; }
        const int64_t cells = countOf(c.in), cellsP = countOf(padded), images = c.n * c.c;
        auto narrow = [](std::initializer_list<int64_t> a, const Dims& b) {
            std::vector<int> v;
            for (int64_t i : a) v.push_back(static_cast<int>(i));
            for (int64_t i : b) v.push_back(static_cast<int>(i));
            return v;
        };
        const std::vector<int> xd = narrow({c.n, c.c}, padded), yd = narrow({c.n, c.k}, c.out), wd = narrow({c.k, c.cg}, c.win), p = narrow({}, pad), st = narrow({}, c.stride), dl = narrow({}, c.dil);
        const int nb = static_cast<int>(s) + 2;
        cudnnTensorStruct xt{}, yt{};
        cudnnFilterStruct wt{};
        cudnnConvolutionStruct ct;
        const cudnnDataType_t in = int8 ? CUDNN_DATA_INT8 : CUDNN_DATA_FLOAT;
        if (cudnnStatus_t e = cudnnSetTensorNdDescriptor(&xt, in, nb, xd.data(), narrow({}, packedStrides(Dims(xd.begin(), xd.end()))).data())) return e;
        if (cudnnStatus_t e = cudnnSetTensorNdDescriptor(&yt, int8 ? CUDNN_DATA_INT32 : CUDNN_DATA_FLOAT, nb, yd.data(), narrow({}, packedStrides(Dims(yd.begin(), yd.end()))).data())) return e;
        if (cudnnStatus_t e = cudnnSetFilterNdDescriptor(&wt, in, CUDNN_TENSOR_NCHW, nb, wd.data())) return e;
        if (cudnnStatus_t e = cudnnSetConvolutionNdDescriptor(&ct, static_cast<int>(s), p.data(), st.data(), dl.data(), c.flip ? CUDNN_CONVOLUTION : CUDNN_CROSS_CORRELATION, CUDNN_DATA_FLOAT)) return e;
        if (cudnnStatus_t e = cudnnSetConvolutionGroupCount(&ct, static_cast<int>(c.groups))) return e;
        const float one = 1.0f, zero = 0.0f;
        cudnnStatus_t e;
        if (int8) {
            std::vector<int8_t> xi(images * cellsP, 0), wi(wv.begin(), wv.end());
            for (int64_t i = 0; i < images; ++i) eachInner(c.in, even ? Dims(s, 0) : c.pre, padded, [&](int64_t a, int64_t b) { xi[i * cellsP + a] = static_cast<int8_t>(xv[i * cells + b]); });
            std::vector<int32_t> yi(y.count());
            e = cudnnConvolutionForward(&handle_, &one, &xt, xi.data(), &wt, wi.data(), &ct, CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM, nullptr, 0, &zero, &yt, yi.data());
            r.assign(yi.begin(), yi.end());
        } else {
            std::vector<float> xf(images * cellsP, 0.0f), wf(w.count()), yf(y.count());
            if (direction != 1) for (int64_t i = 0; i < images; ++i) eachInner(c.in, even ? Dims(s, 0) : c.pre, padded, [&](int64_t a, int64_t b) { xf[i * cellsP + a] = static_cast<float>(xv[i * cells + b]); });
            if (direction != 2) std::copy(wv.begin(), wv.end(), wf.begin());
            if (direction != 0) std::copy(yv.begin(), yv.end(), yf.begin());
            if (direction == 0) {
                cudnnConvolutionFwdAlgo_t algo = CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM;
                e = cudnnConvolutionForward(&handle_, &one, &xt, xf.data(), &wt, wf.data(), &ct, algo, nullptr, 0, &zero, &yt, yf.data());
                r.assign(yf.begin(), yf.end());
            } else if (direction == 1) {
                e = cudnnConvolutionBackwardData(&handle_, &one, &wt, wf.data(), &yt, yf.data(), &ct, CUDNN_CONVOLUTION_BWD_DATA_ALGO_0, nullptr, 0, &zero, &xt, xf.data());
                for (int64_t i = 0; i < images; ++i) eachInner(c.in, even ? Dims(s, 0) : c.pre, padded, [&](int64_t a, int64_t b) { r[i * cells + b] = xf[i * cellsP + a]; });
            } else {
                e = cudnnConvolutionBackwardFilter(&handle_, &one, &xt, xf.data(), &yt, yf.data(), &ct, CUDNN_CONVOLUTION_BWD_FILTER_ALGO_0, nullptr, 0, &zero, &wt, wf.data());
                r.assign(wf.begin(), wf.end());
            }
        }
        if (e != CUDNN_STATUS_SUCCESS) return e;
    } else {   // any types, in double
        const int64_t kg = c.k / c.groups, cx = countOf(c.in), cy = countOf(c.out), taps = countOf(c.win);
        // the images are independent but for dw, where the output channels are
        auto channel = [&](int64_t n, int64_t k) {
            for (int64_t i = 0; i < c.cg; ++i) {
                const int64_t xo = (n * c.c + k / kg * c.cg + i) * cx, wo = (k * c.cg + i) * taps, yo = (n * c.k + k) * cy;
                if (direction == 0) eachTap(c, [&](int64_t o, int64_t t, int64_t a) { r[yo + o] += xv[xo + a] * wv[wo + t]; });
                else if (direction == 1) eachTap(c, [&](int64_t o, int64_t t, int64_t a) { r[xo + a] += yv[yo + o] * wv[wo + t]; });
                else eachTap(c, [&](int64_t o, int64_t t, int64_t a) { r[wo + t] += yv[yo + o] * xv[xo + a]; });
            }
        };
        if (direction == 2) eachBatch(c.k, [&](int64_t k) { for (int64_t n = 0; n < c.n; ++n) channel(n, k); });
        else eachBatch(c.n, [&](int64_t n) { for (int64_t k = 0; k < c.k; ++k) channel(n, k); });
    }
    blend(out, r, alpha, beta);
    return CUDNN_STATUS_SUCCESS;
}

// ── Pointwise ────────────────────────────────────────────────────────────────
void Run::pointwise(const BackendNode& op) {
    const BackendNode& pw = *op.node(ATTR(POINTWISE_PW_DESCRIPTOR));
    const auto m = pw.mode(CUDNN_ATTR_POINTWISE_MODE, CUDNN_POINTWISE_IDENTITY);
    const bool back = isBackward(m), nan = pw.mode(CUDNN_ATTR_POINTWISE_NAN_PROPAGATION, CUDNN_NOT_PROPAGATE_NAN) == CUDNN_PROPAGATE_NAN;
    const bool integers = isIntegerType(pw.mode(CUDNN_ATTR_POINTWISE_MATH_PREC, CUDNN_DATA_FLOAT));
    const double a1 = op.real(ATTR(POINTWISE_ALPHA1), 1.0), a2 = op.real(ATTR(POINTWISE_ALPHA2), 1.0);
    const double lo = pw.real(CUDNN_ATTR_POINTWISE_RELU_LOWER_CLIP, 0.0), hi = pw.real(CUDNN_ATTR_POINTWISE_RELU_UPPER_CLIP, kInf),
                 slope = pw.real(CUDNN_ATTR_POINTWISE_RELU_LOWER_CLIP_SLOPE, 0.0), elu = pw.real(CUDNN_ATTR_POINTWISE_ELU_ALPHA, 1.0),
                 sp = pw.real(CUDNN_ATTR_POINTWISE_SOFTPLUS_BETA, 1.0), sw = pw.real(CUDNN_ATTR_POINTWISE_SWISH_BETA, 1.0);
    const BackendTensor &y = *tensor(op, back ? ATTR(POINTWISE_DXDESC) : ATTR(POINTWISE_YDESC)), &x = *tensor(op, ATTR(POINTWISE_XDESC));
    const BackendTensor *bt = tensor(op, back ? ATTR(POINTWISE_DYDESC) : ATTR(POINTWISE_BDESC)), *tt = tensor(op, ATTR(POINTWISE_TDESC));
    Values r(y.count());
    if (m == CUDNN_POINTWISE_GEN_INDEX) {
        const size_t axis = static_cast<size_t>(pw.integer(CUDNN_ATTR_POINTWISE_AXIS, 0));
        const int64_t below = countOf(y.dims, axis + 1, y.dims.size());
        for (size_t i = 0; i < r.size(); ++i) r[i] = static_cast<double>(static_cast<int64_t>(i) / below % y.dims[axis]);
        store(y, r);
        return;
    }
    const Values xv = load(x), bv = loadOr(bt, 0.0), tv = loadOr(tt, 0.0);
    const Axes xa = axesOnto(y.dims, x.dims), ba = axesOnto(y.dims, dimsOr(bt)), ta = axesOnto(y.dims, dimsOr(tt));
    auto each = [&](auto fn) {   // y = fn(alpha1 * x, alpha2 * b); a backward mode gets x and dy
        walk<2>(y.dims, {&xa, &ba}, true, [&](const std::array<int64_t, 2>& o, int64_t i) { r[i] = fn(a1 * xv[o[0]], a2 * bv[o[1]]); });
    };
    const double kGelu = std::sqrt(2.0 / 3.14159265358979323846), kCubic = 0.044715;
    switch (m) {
    case CUDNN_POINTWISE_ADD: each([](double p, double q) { return p + q; }); break;
    case CUDNN_POINTWISE_ADD_SQUARE: each([](double p, double q) { return p + q * q; }); break;
    case CUDNN_POINTWISE_SUB: each([](double p, double q) { return p - q; }); break;
    case CUDNN_POINTWISE_MUL: each([](double p, double q) { return p * q; }); break;
    case CUDNN_POINTWISE_DIV:
        if (integers) each([](double p, double q) { return q == 0.0 ? 0.0 : std::trunc(p / q); });
        else each([](double p, double q) { return p / q; });
        break;
    case CUDNN_POINTWISE_MAX: each([nan](double p, double q) { return nan && (std::isnan(p) || std::isnan(q)) ? std::nan("") : std::fmax(p, q); }); break;
    case CUDNN_POINTWISE_MIN: each([nan](double p, double q) { return nan && (std::isnan(p) || std::isnan(q)) ? std::nan("") : std::fmin(p, q); }); break;
    case CUDNN_POINTWISE_MOD: each([](double p, double q) { return std::fmod(p, q); }); break;
    case CUDNN_POINTWISE_POW: each([](double p, double q) { return std::pow(p, q); }); break;
    case CUDNN_POINTWISE_ATAN2: each([](double p, double q) { return std::atan2(p, q); }); break;
    case CUDNN_POINTWISE_ABS: each([](double p, double) { return std::fabs(p); }); break;
    case CUDNN_POINTWISE_CEIL: each([](double p, double) { return std::ceil(p); }); break;
    case CUDNN_POINTWISE_FLOOR: each([](double p, double) { return std::floor(p); }); break;
    case CUDNN_POINTWISE_COS: each([](double p, double) { return std::cos(p); }); break;
    case CUDNN_POINTWISE_SIN: each([](double p, double) { return std::sin(p); }); break;
    case CUDNN_POINTWISE_TAN: each([](double p, double) { return std::tan(p); }); break;
    case CUDNN_POINTWISE_EXP: each([](double p, double) { return std::exp(p); }); break;
    case CUDNN_POINTWISE_LOG: each([](double p, double) { return std::log(p); }); break;
    case CUDNN_POINTWISE_NEG: each([](double p, double) { return -p; }); break;
    case CUDNN_POINTWISE_SQRT: each([](double p, double) { return std::sqrt(p); }); break;
    case CUDNN_POINTWISE_RSQRT: each([](double p, double) { return 1.0 / std::sqrt(p); }); break;
    case CUDNN_POINTWISE_RECIPROCAL: each([](double p, double) { return 1.0 / p; }); break;
    case CUDNN_POINTWISE_ERF: each([](double p, double) { return std::erf(p); }); break;
    case CUDNN_POINTWISE_IDENTITY: each([](double p, double) { return p; }); break;
    case CUDNN_POINTWISE_RELU_FWD:
        each([=](double p, double) { return std::isnan(p) ? (nan ? p : lo) : p < lo ? lo + slope * (p - lo) : p > hi ? hi : p; });
        break;
    case CUDNN_POINTWISE_TANH_FWD: each([](double p, double) { return std::tanh(p); }); break;
    case CUDNN_POINTWISE_SIGMOID_FWD: each([](double p, double) { return sigmoid(p); }); break;
    case CUDNN_POINTWISE_ELU_FWD: each([=](double p, double) { return p < 0.0 ? elu * std::expm1(p) : p; }); break;
    case CUDNN_POINTWISE_GELU_FWD: each([](double p, double) { return std::isinf(p) ? (p > 0.0 ? p : 0.0) : 0.5 * p * std::erfc(-p * 0.70710678118654752440); }); break;
    case CUDNN_POINTWISE_SOFTPLUS_FWD: each([=](double p, double) { const double z = sp * p; return (std::max(z, 0.0) + std::log1p(std::exp(-std::fabs(z)))) / sp; }); break;
    case CUDNN_POINTWISE_SWISH_FWD: each([=](double p, double) { return std::isinf(p) && sw * p < 0.0 ? 0.0 : p * sigmoid(sw * p); }); break;
    case CUDNN_POINTWISE_GELU_APPROX_TANH_FWD:
        each([=](double p, double) { return std::isinf(p) ? (p > 0.0 ? p : 0.0) : 0.5 * p * (1.0 + std::tanh(kGelu * (p + kCubic * p * p * p))); });
        break;
    case CUDNN_POINTWISE_RELU_BWD: each([=](double p, double g) { return std::isnan(p) ? (nan ? p : slope * g) : p <= lo ? slope * g : p < hi ? g : 0.0; }); break;
    case CUDNN_POINTWISE_TANH_BWD: each([](double p, double g) { const double t = std::tanh(p); return g * (1.0 - t * t); }); break;
    case CUDNN_POINTWISE_SIGMOID_BWD: each([](double p, double g) { return g * sigmoid(p) * sigmoid(-p); }); break;
    case CUDNN_POINTWISE_ELU_BWD: each([=](double p, double g) { return p < 0.0 ? g * elu * std::exp(p) : g; }); break;
    case CUDNN_POINTWISE_GELU_BWD:
        each([](double p, double g) { return std::isinf(p) ? (p > 0.0 ? g : 0.0) : g * (0.5 * std::erfc(-p * 0.70710678118654752440) + p * 0.39894228040143267794 * std::exp(-0.5 * p * p)); });
        break;
    case CUDNN_POINTWISE_SOFTPLUS_BWD: each([=](double p, double g) { return g * sigmoid(sp * p); }); break;
    case CUDNN_POINTWISE_SWISH_BWD:
        each([=](double p, double g) { const double z = sw * p; return std::isinf(z) ? (z > 0.0 ? g : 0.0) : g * (sigmoid(z) + z * sigmoid(z) * sigmoid(-z)); });
        break;
    case CUDNN_POINTWISE_GELU_APPROX_TANH_BWD:
        each([=](double p, double g) {
            if (std::isinf(p)) return p > 0.0 ? g : 0.0;
            const double t = std::tanh(kGelu * (p + kCubic * p * p * p));
            return 0.5 * g * (1.0 + t + kGelu * p * (1.0 - t * t) * (1.0 + 3.0 * kCubic * p * p));
        });
        break;
    case CUDNN_POINTWISE_CMP_EQ: each([](double p, double q) { return p == q ? 1.0 : 0.0; }); break;
    case CUDNN_POINTWISE_CMP_NEQ: each([](double p, double q) { return p != q ? 1.0 : 0.0; }); break;
    case CUDNN_POINTWISE_CMP_GT: each([](double p, double q) { return p > q ? 1.0 : 0.0; }); break;
    case CUDNN_POINTWISE_CMP_GE: each([](double p, double q) { return p >= q ? 1.0 : 0.0; }); break;
    case CUDNN_POINTWISE_CMP_LT: each([](double p, double q) { return p < q ? 1.0 : 0.0; }); break;
    case CUDNN_POINTWISE_CMP_LE: each([](double p, double q) { return p <= q ? 1.0 : 0.0; }); break;
    case CUDNN_POINTWISE_LOGICAL_AND: each([](double p, double q) { return p != 0.0 && q != 0.0 ? 1.0 : 0.0; }); break;
    case CUDNN_POINTWISE_LOGICAL_OR: each([](double p, double q) { return p != 0.0 || q != 0.0 ? 1.0 : 0.0; }); break;
    case CUDNN_POINTWISE_LOGICAL_NOT: each([](double p, double) { return p == 0.0 ? 1.0 : 0.0; }); break;
    case CUDNN_POINTWISE_BINARY_SELECT:   // x where the mask is set, b elsewhere
        walk<3>(y.dims, {&xa, &ba, &ta}, true, [&](const std::array<int64_t, 3>& o, int64_t i) { r[i] = tv[o[2]] != 0.0 ? a1 * xv[o[0]] : a2 * bv[o[1]]; });
        break;
    default: break;   // checked at cudnnBackendFinalize
    }
    store(y, r);
}

// ── Batch normalization in parts ─────────────────────────────────────────────
void Run::finalizeStatistics(const BackendNode& op) {
    auto get = [&](int a) { return tensor(op, a); };
    const bool training = op.mode(ATTR(BN_FINALIZE_STATS_MODE), CUDNN_BN_FINALIZE_STATISTICS_TRAINING) == CUDNN_BN_FINALIZE_STATISTICS_TRAINING;
    const Values scale = load(*get(ATTR(BN_FINALIZE_SCALE_DESC))), bias = load(*get(ATTR(BN_FINALIZE_BIAS_DESC)));
    const double eps = scalar(get(ATTR(BN_FINALIZE_EPSILON_DESC)), 0.0), f = scalar(get(ATTR(BN_FINALIZE_EXP_AVERATE_FACTOR_DESC)), 0.0);
    const size_t c = scale.size();
    const Values pm = get(ATTR(BN_FINALIZE_PREV_RUNNING_MEAN_DESC)) ? load(*get(ATTR(BN_FINALIZE_PREV_RUNNING_MEAN_DESC))) : Values(c, 0.0),
                 pv = get(ATTR(BN_FINALIZE_PREV_RUNNING_VAR_DESC)) ? load(*get(ATTR(BN_FINALIZE_PREV_RUNNING_VAR_DESC))) : Values(c, 0.0);
    Values mean = pm, var = pv, nm = pm, nv = pv, inv(c), es(c), eb(c);
    if (training) {
        const Values sum = load(*get(ATTR(BN_FINALIZE_Y_SUM_DESC))), sq = load(*get(ATTR(BN_FINALIZE_Y_SQ_SUM_DESC)));
        const double n = scalar(get(ATTR(BN_FINALIZE_ACCUM_COUNT_DESC)), 1.0);
        for (size_t i = 0; i < c; ++i) {
            mean[i] = sum[i] / n;
            var[i] = std::max(sq[i] / n - mean[i] * mean[i], 0.0);
            nm[i] = (1.0 - f) * pm[i] + f * mean[i];
            nv[i] = (1.0 - f) * pv[i] + f * (n > 1.0 ? var[i] * n / (n - 1.0) : var[i]);   // unbiased, as the legacy API's
        }
    }
    for (size_t i = 0; i < c; ++i) { inv[i] = 1.0 / std::sqrt(var[i] + eps); es[i] = scale[i] * inv[i]; eb[i] = bias[i] - mean[i] * es[i]; }
    const std::pair<int, const Values*> outs[] = {{ATTR(BN_FINALIZE_UPDATED_RUNNING_MEAN_DESC), &nm}, {ATTR(BN_FINALIZE_UPDATED_RUNNING_VAR_DESC), &nv}, {ATTR(BN_FINALIZE_SAVED_MEAN_DESC), &mean},
                                                  {ATTR(BN_FINALIZE_SAVED_INV_STD_DESC), &inv}, {ATTR(BN_FINALIZE_EQ_SCALE_DESC), &es}, {ATTR(BN_FINALIZE_EQ_BIAS_DESC), &eb}};
    for (const auto& o : outs) if (const BackendTensor* t = get(o.first)) store(*t, *o.second);
}
// The gradients of scale and bias, and dx = eqDyScale * dy + eqXScale * x + eqBias.
void Run::backwardWeights(const BackendNode& op) {
    const BackendTensor &x = *tensor(op, ATTR(BN_BWD_WEIGHTS_X_DESC)), &st = *tensor(op, ATTR(BN_BWD_WEIGHTS_BN_SCALE_DESC));
    const Values xv = load(x), dy = load(*tensor(op, ATTR(BN_BWD_WEIGHTS_DY_DESC))), scale = load(st), mean = load(*tensor(op, ATTR(BN_BWD_WEIGHTS_MEAN_DESC))),
                 inv = load(*tensor(op, ATTR(BN_BWD_WEIGHTS_INVSTD_DESC)));
    const size_t c = scale.size();
    const double n = static_cast<double>(x.count()) / static_cast<double>(c);
    Values ds(c, 0.0), db(c, 0.0), ey(c), ex(c), eb(c);
    const Axes a = axesOnto(x.dims, st.dims);
    walk<1>(x.dims, {&a}, false, [&](const std::array<int64_t, 1>& o, int64_t i) { ds[o[0]] += dy[i] * (xv[i] - mean[o[0]]) * inv[o[0]]; db[o[0]] += dy[i]; });
    for (size_t i = 0; i < c; ++i) {
        const double m2 = ds[i] / n;
        ey[i] = scale[i] * inv[i];
        ex[i] = -scale[i] * inv[i] * inv[i] * m2;
        eb[i] = scale[i] * inv[i] * (mean[i] * inv[i] * m2 - db[i] / n);
    }
    store(*tensor(op, ATTR(BN_BWD_WEIGHTS_DBN_SCALE_DESC)), ds);
    store(*tensor(op, ATTR(BN_BWD_WEIGHTS_DBN_BIAS_DESC)), db);
    store(*tensor(op, ATTR(BN_BWD_WEIGHTS_EQ_DY_SCALE_DESC)), ey);
    store(*tensor(op, ATTR(BN_BWD_WEIGHTS_EQ_X_SCALE_DESC)), ex);
    store(*tensor(op, ATTR(BN_BWD_WEIGHTS_EQ_BIAS)), eb);
}

// ── Matrix product ───────────────────────────────────────────────────────────
// The overrides limit each matrix to its sequence lengths; what they cut off gets the padding value.
void Run::matmul(const BackendNode& op) {
    const BackendTensor &a = *tensor(op, ATTR(MATMUL_ADESC)), &b = *tensor(op, ATTR(MATMUL_BDESC)), &c = *tensor(op, ATTR(MATMUL_CDESC));
    const BackendNode* desc = op.node(ATTR(MATMUL_DESC));
    const double fill = desc ? desc->real(CUDNN_ATTR_MATMUL_PADDING_VALUE, 0.0) : 0.0;
    const size_t r = c.dims.size();
    const int64_t M = c.dims[r - 2], N = c.dims[r - 1], K = a.dims[r - 1];
    auto batch = [r](const BackendTensor* t) { return t && t->count() > 1 ? Dims(t->dims.begin(), t->dims.begin() + (r - 2)) : Dims(r - 2, 1); };
    const Dims over = batch(&c).empty() ? Dims() : Dims(c.dims.begin(), c.dims.end() - 2);
    const BackendTensor* limits[3] = {tensor(op, ATTR(MATMUL_GEMM_M_OVERRIDE_DESC)), tensor(op, ATTR(MATMUL_GEMM_N_OVERRIDE_DESC)), tensor(op, ATTR(MATMUL_GEMM_K_OVERRIDE_DESC))};
    const Values av = load(a), bv = load(b);
    Values limit[3], cv(c.count(), fill);
    for (int i = 0; i < 3; ++i) if (limits[i]) limit[i] = load(*limits[i]);
    const Axes at[5] = {axesOnto(over, batch(&a)), axesOnto(over, batch(&b)), axesOnto(over, batch(limits[0])), axesOnto(over, batch(limits[1])), axesOnto(over, batch(limits[2]))};
    const int64_t batches = countOf(over);
    std::vector<std::array<int64_t, 5>> off(batches);
    walk<5>(over, {&at[0], &at[1], &at[2], &at[3], &at[4]}, false, [&](const std::array<int64_t, 5>& o, int64_t i) { off[i] = o; });
    const bool floats = isSmallFloat(a.type) && isSmallFloat(b.type);
    eachBatch(batches, [&](int64_t i) {
        const int64_t full[3] = {M, N, K};
        int64_t size[3];
        for (int l = 0; l < 3; ++l) size[l] = limits[l] ? std::min(std::max(static_cast<int64_t>(limit[l][off[i][l + 2]]), int64_t(0)), full[l]) : full[l];
        multiply(floats, size[0], size[1], size[2], &av[off[i][0] * M * K], K, &bv[off[i][1] * K * N], N, &cv[i * M * N], N);
    });
    store(c, cv);
}

// ── Reduction ────────────────────────────────────────────────────────────────
void Run::reduction(const BackendNode& op) {
    const auto m = op.node(ATTR(REDUCTION_DESC))->mode(CUDNN_ATTR_REDUCTION_OPERATOR, CUDNN_REDUCE_TENSOR_ADD);
    const BackendTensor &x = *tensor(op, ATTR(REDUCTION_XDESC)), &y = *tensor(op, ATTR(REDUCTION_YDESC));
    const Values xv = load(x);
    const bool product = m == CUDNN_REDUCE_TENSOR_MUL || m == CUDNN_REDUCE_TENSOR_MUL_NO_ZEROS;
    Values r(y.count(), product ? 1.0 : m == CUDNN_REDUCE_TENSOR_MIN ? kInf : m == CUDNN_REDUCE_TENSOR_MAX ? -kInf : 0.0);
    const Axes a = axesOnto(x.dims, y.dims);
    auto each = [&](auto fn) { walk<1>(x.dims, {&a}, false, [&](const std::array<int64_t, 1>& o, int64_t i) { fn(r[o[0]], xv[i]); }); };
    switch (m) {
    case CUDNN_REDUCE_TENSOR_MUL: each([](double& s, double v) { s *= v; }); break;
    case CUDNN_REDUCE_TENSOR_MUL_NO_ZEROS: each([](double& s, double v) { if (v != 0.0) s *= v; }); break;
    case CUDNN_REDUCE_TENSOR_MIN: each([](double& s, double v) { if (std::isnan(v) || v < s) s = v; }); break;
    case CUDNN_REDUCE_TENSOR_MAX: each([](double& s, double v) { if (std::isnan(v) || v > s) s = v; }); break;
    case CUDNN_REDUCE_TENSOR_AMAX: each([](double& s, double v) { if (std::isnan(v) || std::fabs(v) > s) s = std::fabs(v); }); break;
    case CUDNN_REDUCE_TENSOR_NORM1: each([](double& s, double v) { s += std::fabs(v); }); break;
    case CUDNN_REDUCE_TENSOR_NORM2: each([](double& s, double v) { s += v * v; }); break;
    default: each([](double& s, double v) { s += v; });   // ADD, AVG
    }
    if (m == CUDNN_REDUCE_TENSOR_AVG) for (double& v : r) v /= static_cast<double>(x.count() / y.count());
    if (m == CUDNN_REDUCE_TENSOR_NORM2) for (double& v : r) v = std::sqrt(v);
    store(y, r);
}

// ── Resampling ───────────────────────────────────────────────────────────────
// Output cell o samples the input from o * stride - pre: the nearest mode takes the cell there, the
// bilinear mode weighs the two around it in every dim, and the pooling modes look at a window. A max
// pooling's index is the chosen cell's place in its window.
void Run::resample(const BackendNode& op, bool backward) {
    const Resample p = resampleOf(*op.node(backward ? ATTR(RESAMPLE_BWD_DESC) : ATTR(RESAMPLE_FWD_DESC)));
    const BackendTensor &x = *tensor(op, backward ? ATTR(RESAMPLE_BWD_DXDESC) : ATTR(RESAMPLE_FWD_XDESC)), &y = *tensor(op, backward ? ATTR(RESAMPLE_BWD_DYDESC) : ATTR(RESAMPLE_FWD_YDESC));
    const BackendTensor *idx = tensor(op, backward ? ATTR(RESAMPLE_BWD_IDXDESC) : ATTR(RESAMPLE_FWD_IDXDESC)), *image = backward ? tensor(op, ATTR(RESAMPLE_BWD_XDESC)) : &x;
    const size_t s = p.stride.size();
    const Dims in(x.dims.begin() + 2, x.dims.end()), out(y.dims.begin() + 2, y.dims.end()), strides = packedStrides(in);
    const int64_t planes = x.dims[0] * x.dims[1], cx = countOf(in), cy = countOf(out);
    const bool pool = p.mode != CUDNN_RESAMPLE_NEAREST && p.mode != CUDNN_RESAMPLE_BILINEAR, max = p.mode == CUDNN_RESAMPLE_MAXPOOL;
    Dims win(s, 1);
    for (size_t d = 0; d < s; ++d) win[d] = pool ? p.window[d].numerator / p.window[d].denominator : p.mode == CUDNN_RESAMPLE_BILINEAR ? 2 : 1;
    const int64_t taps = countOf(win);
    const double outside = p.padding == CUDNN_NEG_INF_PAD ? -kInf : 0.0;
    struct Tap { int64_t cell; double weight; };   // cell -1: in the padding
    auto sample = [&](int64_t o, std::vector<Tap>& t) {
        Dims first(s);
        std::vector<double> frac(s, 0.0);
        for (size_t d = s; d-- > 0;) {
            const int64_t den = p.stride[d].denominator * p.pre[d].denominator;
            const int64_t num = o % out[d] * p.stride[d].numerator * p.pre[d].denominator - p.pre[d].numerator * p.stride[d].denominator;
            first[d] = floorDiv(num, den);
            frac[d] = static_cast<double>(num - first[d] * den) / static_cast<double>(den);
            o /= out[d];
        }
        t.resize(taps);
        for (int64_t i = 0; i < taps; ++i) {
            int64_t rem = i, cell = 0;
            double w = 1.0;
            for (size_t d = s; d-- > 0;) {
                const int64_t k = rem % win[d];
                int64_t at = first[d] + k;
                rem /= win[d];
                if (p.mode == CUDNN_RESAMPLE_BILINEAR) w *= k ? frac[d] : 1.0 - frac[d];
                if (p.padding == CUDNN_EDGE_VAL_PAD) at = std::min(std::max(at, int64_t(0)), in[d] - 1);
                if (at < 0 || at >= in[d]) cell = -1;
                else if (cell >= 0) cell += at * strides[d];
            }
            t[i] = {cell, w};
        }
        if (p.mode == CUDNN_RESAMPLE_AVGPOOL_INCLUDE_PADDING) for (Tap& v : t) v.weight = 1.0 / static_cast<double>(taps);
        if (p.mode == CUDNN_RESAMPLE_AVGPOOL_EXCLUDE_PADDING) {
            // the window's cells within the image, whatever the padding holds
            int64_t inside = 0;
            for (int64_t i = 0; i < taps; ++i) {
                int64_t rem = i;
                bool ok = true;
                for (size_t d = s; d-- > 0;) { const int64_t at = first[d] + rem % win[d]; rem /= win[d]; ok = ok && at >= 0 && at < in[d]; }
                if (!ok) t[i].cell = -2;
                inside += ok;
            }
            for (Tap& v : t) v.weight = v.cell >= 0 && inside ? 1.0 / static_cast<double>(inside) : 0.0;
        }
    };
    const Values xv = image && (!backward || (max && !idx)) ? load(*image) : Values();
    auto valueAt = [&](const double* v, const Tap& t) { return t.cell >= 0 ? v[t.cell] : outside; };
    auto winner = [&](const double* v, const std::vector<Tap>& t) {
        int64_t best = -1;
        for (int64_t i = 0; i < taps; ++i) {
            const double c = valueAt(v, t[i]);
            if (std::isnan(c)) { if (p.nan) return i; continue; }
            if (best < 0 || c > valueAt(v, t[best])) best = i;
        }
        return std::max(best, int64_t(0));
    };
    if (!backward) {
        Values r(y.count()), index(idx ? y.count() : 0);
        eachBatch(planes, [&](int64_t q) {
            std::vector<Tap> t;
            const double* v = &xv[q * cx];
            for (int64_t o = 0; o < cy; ++o) {
                sample(o, t);
                int64_t chosen = 0;
                if (max) {
                    chosen = winner(v, t);
                    r[q * cy + o] = valueAt(v, t[chosen]);
                } else {
                    double sum = 0.0;
                    for (const Tap& i : t) if (i.weight != 0.0) sum += i.weight * valueAt(v, i);
                    r[q * cy + o] = sum;
                }
                if (idx) index[q * cy + o] = static_cast<double>(chosen);
            }
        });
        blend(y, r, op.real(ATTR(RESAMPLE_FWD_ALPHA), 1.0), op.real(ATTR(RESAMPLE_FWD_BETA), 0.0));
        if (idx) store(*idx, index);
        return;
    }
    const Values dy = load(y), index = max && idx ? load(*idx) : Values();
    Values r(x.count(), 0.0);
    eachBatch(planes, [&](int64_t q) {
        std::vector<Tap> t;
        for (int64_t o = 0; o < cy; ++o) {
            sample(o, t);
            const double g = dy[q * cy + o];
            if (max) {
                const int64_t w = idx ? static_cast<int64_t>(index[q * cy + o]) : winner(&xv[q * cx], t);
                if (w >= 0 && w < taps && t[w].cell >= 0) r[q * cx + t[w].cell] += g;
            } else {
                for (const Tap& i : t) if (i.cell >= 0) r[q * cx + i.cell] += g * i.weight;
            }
        }
    });
    blend(x, r, op.real(ATTR(RESAMPLE_BWD_ALPHA), 1.0), op.real(ATTR(RESAMPLE_BWD_BETA), 0.0));
}

// ── Normalization ────────────────────────────────────────────────────────────
// Mean and 1 / sqrt(variance + eps) over the dims the statistics have 1 in; the RMS norm's mean is 0.
void statistics(const Dims& x, const Dims& st, const Axes& a, const Values& v, bool rms, double eps, Values& mean, Values& var, Values& inv) {
    const double n = static_cast<double>(countOf(x) / countOf(st));
    mean.assign(countOf(st), 0.0);
    var.assign(countOf(st), 0.0);
    if (!rms) {
        walk<1>(x, {&a}, false, [&](const std::array<int64_t, 1>& o, int64_t i) { mean[o[0]] += v[i]; });
        for (double& m : mean) m /= n;
    }
    walk<1>(x, {&a}, false, [&](const std::array<int64_t, 1>& o, int64_t i) { const double d = v[i] - mean[o[0]]; var[o[0]] += d * d; });
    inv.resize(var.size());
    for (size_t i = 0; i < var.size(); ++i) { var[i] /= n; inv[i] = 1.0 / std::sqrt(var[i] + eps); }
}
void Run::normForward(const BackendNode& op) {
    auto get = [&](int a) { return tensor(op, a); };
    const auto m = op.mode(ATTR(NORM_FWD_MODE), CUDNN_LAYER_NORM);
    const bool training = op.mode(ATTR(NORM_FWD_PHASE), CUDNN_NORM_FWD_INFERENCE) == CUDNN_NORM_FWD_TRAINING, rms = m == CUDNN_RMS_NORM;
    const BackendTensor &x = *get(ATTR(NORM_FWD_XDESC)), &y = *get(ATTR(NORM_FWD_YDESC)), *scale = get(ATTR(NORM_FWD_SCALE_DESC)), *bias = get(ATTR(NORM_FWD_BIAS_DESC)),
                        *mt = get(ATTR(NORM_FWD_MEAN_DESC)), *vt = get(ATTR(NORM_FWD_INV_VARIANCE_DESC));
    const double eps = scalar(get(ATTR(NORM_FWD_EPSILON_DESC)), 0.0);
    const Values xv = load(x), sv = loadOr(scale, 1.0), bv = loadOr(bias, 0.0);
    const Dims st = normStats(m, x.dims, scale);
    const Axes a = axesOnto(x.dims, st), sa = axesOnto(x.dims, dimsOr(scale)), ba = axesOnto(x.dims, dimsOr(bias));
    Values mean, var, inv;
    if (!training && vt && (mt || rms)) {   // the given statistics
        mean = mt ? load(*mt) : Values(countOf(st), 0.0);
        inv = load(*vt);
    } else {
        statistics(x.dims, st, a, xv, rms, eps, mean, var, inv);
    }
    Values r(y.count());
    walk<3>(x.dims, {&a, &sa, &ba}, true, [&](const std::array<int64_t, 3>& o, int64_t i) { r[i] = (xv[i] - mean[o[0]]) * inv[o[0]] * sv[o[1]] + bv[o[2]]; });
    store(y, r);
    if (!training) return;
    if (mt) store(*mt, mean);
    if (vt) store(*vt, inv);
    const double f = scalar(get(ATTR(NORM_FWD_EXP_AVG_FACTOR_DESC)), 0.0), n = static_cast<double>(x.count() / countOf(st));
    if (const BackendTensor* t = get(ATTR(NORM_FWD_OUTPUT_RUNNING_MEAN_DESC))) {
        Values v = load(*get(ATTR(NORM_FWD_INPUT_RUNNING_MEAN_DESC)));
        for (size_t i = 0; i < v.size(); ++i) v[i] = (1.0 - f) * v[i] + f * mean[i];
        store(*t, v);
    }
    if (const BackendTensor* t = get(ATTR(NORM_FWD_OUTPUT_RUNNING_VAR_DESC))) {
        Values v = load(*get(ATTR(NORM_FWD_INPUT_RUNNING_VAR_DESC)));
        for (size_t i = 0; i < v.size(); ++i) v[i] = (1.0 - f) * v[i] + f * (n > 1.0 ? var[i] * n / (n - 1.0) : var[i]);
        store(*t, v);
    }
}
// With z = (x - mean) inv and g = dy scale: dx = inv (g - avg(g) - z avg(g z)); the RMS norm has no
// mean to correct for. dscale sums dy z and dbias dy over the dims those tensors have 1 in.
void Run::normBackward(const BackendNode& op) {
    auto get = [&](int a) { return tensor(op, a); };
    const auto m = op.mode(ATTR(NORM_BWD_MODE), CUDNN_LAYER_NORM);
    const bool rms = m == CUDNN_RMS_NORM;
    const BackendTensor &x = *get(ATTR(NORM_BWD_XDESC)), *scale = get(ATTR(NORM_BWD_SCALE_DESC)), *mt = get(ATTR(NORM_BWD_MEAN_DESC)), *vt = get(ATTR(NORM_BWD_INV_VARIANCE_DESC));
    const Values xv = load(x), dy = load(*get(ATTR(NORM_BWD_DYDESC))), sv = loadOr(scale, 1.0);
    const Dims st = normStats(m, x.dims, scale);
    const Axes a = axesOnto(x.dims, st), sa = axesOnto(x.dims, dimsOr(scale));
    Values mean, var, inv;
    if (vt && (mt || rms)) {
        mean = mt ? load(*mt) : Values(countOf(st), 0.0);
        inv = load(*vt);
    } else {
        statistics(x.dims, st, a, xv, rms, scalar(get(ATTR(NORM_BWD_EPSILON_DESC)), 0.0), mean, var, inv);
    }
    const double n = static_cast<double>(x.count() / countOf(st));
    Values g1(mean.size(), 0.0), g2(mean.size(), 0.0), r(x.count());
    walk<2>(x.dims, {&a, &sa}, false, [&](const std::array<int64_t, 2>& o, int64_t i) {
        const double g = dy[i] * sv[o[1]];
        g1[o[0]] += g;
        g2[o[0]] += g * (xv[i] - mean[o[0]]) * inv[o[0]];
    });
    walk<2>(x.dims, {&a, &sa}, true, [&](const std::array<int64_t, 2>& o, int64_t i) {
        const double z = (xv[i] - mean[o[0]]) * inv[o[0]];
        r[i] = inv[o[0]] * (dy[i] * sv[o[1]] - (rms ? 0.0 : g1[o[0]] / n) - z * g2[o[0]] / n);
    });
    store(*get(ATTR(NORM_BWD_DXDESC)), r);
    if (const BackendTensor* t = get(ATTR(NORM_BWD_DSCALE_DESC))) {
        Values d(t->count(), 0.0);
        const Axes ta = axesOnto(x.dims, t->dims);
        walk<2>(x.dims, {&a, &ta}, false, [&](const std::array<int64_t, 2>& o, int64_t i) { d[o[1]] += dy[i] * (xv[i] - mean[o[0]]) * inv[o[0]]; });
        store(*t, d);
    }
    if (const BackendTensor* t = get(ATTR(NORM_BWD_DBIAS_DESC))) {
        Values d(t->count(), 0.0);
        const Axes ta = axesOnto(x.dims, t->dims);
        walk<1>(x.dims, {&ta}, false, [&](const std::array<int64_t, 1>& o, int64_t i) { d[o[0]] += dy[i]; });
        store(*t, d);
    }
}

// ── Random numbers: element i draws from the generator's subsequence i ───────
void Run::rng(const BackendNode& op) {
    const BackendNode* none = nullptr;
    const BackendNode* d = op.node(ATTR(RNG_DESC));
    if (d == none) return;
    const BackendTensor &y = *tensor(op, ATTR(RNG_YDESC)), *st = tensor(op, ATTR(RNG_SEED));
    const int64_t seed = st ? static_cast<int64_t>(scalar(st, 0.0)) : op.integer(ATTR(RNG_SEED), 0), offset = static_cast<int64_t>(scalar(tensor(op, ATTR(RNG_OFFSET_DESC)), 0.0));
    const auto dist = d->mode(CUDNN_ATTR_RNG_DISTRIBUTION, CUDNN_RNG_DISTRIBUTION_BERNOULLI);
    const double prob = d->real(CUDNN_ATTR_RNG_BERNOULLI_DIST_PROBABILITY, 0.0), lo = d->real(CUDNN_ATTR_RNG_UNIFORM_DIST_MINIMUM, 0.0), hi = d->real(CUDNN_ATTR_RNG_UNIFORM_DIST_MAXIMUM, 1.0),
                 mu = d->real(CUDNN_ATTR_RNG_NORMAL_DIST_MEAN, 0.0), sigma = d->real(CUDNN_ATTR_RNG_NORMAL_DIST_STANDARD_DEVIATION, 1.0);
    Values r(y.count());
    const Axes a = axesOnto(y.dims, y.dims);
    walk<1>(y.dims, {&a}, true, [&](const std::array<int64_t, 1>&, int64_t i) {
        const auto w = philox(static_cast<uint64_t>(seed), static_cast<uint64_t>(offset) / 4, static_cast<uint64_t>(i));
        const double u = w[static_cast<uint64_t>(offset) % 4] * 0x1p-32;
        if (dist == CUDNN_RNG_DISTRIBUTION_BERNOULLI) r[i] = u < prob ? 1.0 : 0.0;
        else if (dist == CUDNN_RNG_DISTRIBUTION_UNIFORM) r[i] = lo + u * (hi - lo);
        else r[i] = mu + sigma * std::sqrt(-2.0 * std::log(1.0 - u)) * std::cos(6.28318530717958647692 * w[(static_cast<uint64_t>(offset) + 1) % 4] * 0x1p-32);
    });
    store(y, r);
}

// ── Paged key / value caches ─────────────────────────────────────────────────
// cache[b, h, s, d] = container[table[b, 0, s / blockSize, 0], h, s % blockSize, d] for s < lens[b].
Values Run::paged(const BackendTensor& c, const BackendTensor& table, const Dims& lens, int64_t len) {
    const Values cv = load(c), tv = load(table);
    const int64_t H = c.dims[1], bs = c.dims[2], D = c.dims[3], B = table.dims[0];
    Values r(B * H * len * D, 0.0);
    eachBatch(B, [&](int64_t b) {
        for (int64_t s = 0; s < lens[b]; ++s) {
            const int64_t block = static_cast<int64_t>(tv[b * table.dims[1] * table.dims[2] * table.dims[3] + s / bs * table.dims[3]]);
            if (block < 0 || block >= c.dims[0]) continue;
            for (int64_t h = 0; h < H; ++h) std::copy_n(&cv[((block * H + h) * bs + s % bs) * D], D, &r[((b * H + h) * len + s) * D]);
        }
    });
    return r;
}
void Run::pagedCacheLoad(const BackendNode& op) {
    const BackendTensor &c = *tensor(op, ATTR(PAGED_CACHE_LOAD_CONTAINER_DESC)), &table = *tensor(op, ATTR(PAGED_CACHE_LOAD_PAGE_TABLE_DESC)), &y = *tensor(op, ATTR(PAGED_CACHE_LOAD_YDESC));
    const int64_t D = c.dims[3], bs = c.dims[2];
    // A key cache comes out as [B, H, D, S]. When D == S the dims do not tell: its rows are then the
    // ones stored next to each other.
    const bool plain = y.dims[3] == D && (y.dims[2] + bs - 1) / bs == table.dims[2], turned = y.dims[2] == D && (y.dims[3] + bs - 1) / bs == table.dims[2];
    const bool swap = turned && (!plain || y.strides[2] < y.strides[3]);
    const int64_t len = swap ? y.dims[3] : y.dims[2], B = y.dims[0], H = y.dims[1];
    const Values v = paged(c, table, lengths(tensor(op, ATTR(PAGED_CACHE_LOAD_SEQUENCE_DESC)), B, len), len);
    if (!swap) { store(y, v); return; }
    Values r(v.size());
    for (int64_t q = 0; q < B * H; ++q) for (int64_t s = 0; s < len; ++s) for (int64_t d = 0; d < D; ++d) r[(q * D + d) * len + s] = v[(q * len + s) * D + d];
    store(y, r);
}

// ── Block scaling ────────────────────────────────────────────────────────────
// scale = amax(block) / vmax(y's type), rounded up to the scale's type; y = x / scale, rounded to even.
void Run::blockQuantize(const BackendNode& op) {
    const BackendTensor &x = *tensor(op, ATTR(BLOCK_SCALE_QUANTIZE_XDESC)), &y = *tensor(op, ATTR(BLOCK_SCALE_QUANTIZE_YDESC)), &s = *tensor(op, ATTR(BLOCK_SCALE_QUANTIZE_SCALE_DESC));
    using vgre::quant::MXElem;
    const double top = vgre::quant::mx_elem_max(y.type == CUDNN_DATA_FP4_E2M1 ? MXElem::FP4_E2M1 : y.type == CUDNN_DATA_FP8_E4M3 ? MXElem::FP8_E4M3 : MXElem::FP8_E5M2);
    const Values xv = load(x);
    const Axes a = axesOnto(x.dims, s.dims);
    Values scale(s.count(), 0.0), r(xv.size());
    walk<1>(x.dims, {&a}, false, [&](const std::array<int64_t, 1>& o, int64_t i) { if (std::isnan(xv[i]) || std::fabs(xv[i]) > scale[o[0]]) scale[o[0]] = std::fabs(xv[i]); });
    uint8_t cell[8];
    for (double& v : scale) {
        const double want = v / top;
        storeOne(s.type, cell, 0, want);
        double got = loadOne(s.type, cell, 0);
        if (got < want) {   // the next value up: positive floats are ordered like their bits
            uint32_t bits = 0;
            const int bytes = backendTypeBits(s.type) / 8;
            if (bytes == 1) { const uint8_t next = static_cast<uint8_t>(cell[0] + 1); const double n = loadOne(s.type, &next, 0); if (std::isfinite(n)) got = n; }
            else if (bytes == 2) { uint16_t h; std::memcpy(&h, cell, 2); ++h; const double n = loadOne(s.type, &h, 0); if (std::isfinite(n)) got = n; }
            else if (bytes == 4) { std::memcpy(&bits, cell, 4); ++bits; got = loadOne(s.type, &bits, 0); }
        }
        v = got;
    }
    walk<1>(x.dims, {&a}, true, [&](const std::array<int64_t, 1>& o, int64_t i) { const double k = scale[o[0]]; r[i] = k == 0.0 ? 0.0 : xv[i] / k; });
    store(s, scale);
    store(y, r);
}

// ── Scaled dot-product attention as one operation ────────────────────────────
// o = softmax(scale q k^T) v over the first lenKV columns, rows from lenQ on being 0; stats is the
// log of the softmax's denominator per row. A bit of the block mask lets one 128x128 tile through.
void Run::attentionForward(const BackendNode& op) {
    auto get = [&](int a) { return tensor(op, a); };
    const BackendTensor &q = *get(ATTR(SDPA_FWD_QDESC)), &k = *get(ATTR(SDPA_FWD_KDESC)), &v = *get(ATTR(SDPA_FWD_VDESC)), *tk = get(ATTR(SDPA_FWD_PAGE_TABLE_KDESC)),
                        *tv = get(ATTR(SDPA_FWD_PAGE_TABLE_VDESC)), *mt = get(ATTR(SDPA_FWD_BLOCK_MASK_DESC));
    Attention a;
    attentionShape(&q, &k, &v, tk, tv, a);
    const Dims lq = lengths(get(ATTR(SDPA_FWD_SEQ_LEN_QDESC)), a.b, a.sq), lkv = lengths(get(ATTR(SDPA_FWD_SEQ_LEN_KVDESC)), a.b, a.skv);
    const Values qv = load(q), kv = tk ? paged(k, *tk, lkv, a.skv) : load(k), vv = tv ? paged(v, *tv, lkv, a.skv) : load(v), mask = mt ? load(*mt) : Values();
    const double scale = scalar(get(ATTR(SDPA_FWD_SCALEDESC)), 1.0);
    const Dims tiles{a.b, a.h, (a.sq + 127) / 128, ((a.skv + 127) / 128 + 7) / 8};
    std::vector<int64_t> maskAt(mt ? countOf(tiles) : 0);
    if (mt) { const Axes m = axesOnto(tiles, mt->dims); walk<1>(tiles, {&m}, false, [&](const std::array<int64_t, 1>& o, int64_t i) { maskAt[i] = o[0]; }); }
    Values o(a.b * a.h * a.sq * a.dv, 0.0), st(a.b * a.h * a.sq, 0.0);
    eachBatch(a.b * a.h, [&](int64_t i) {
        const int64_t b = i / a.h, h = i % a.h, n = lkv[b], rows = lq[b];
        const double *ki = &kv[(b * a.hk + h / (a.h / a.hk)) * a.skv * a.d], *vi = &vv[(b * a.hv + h / (a.h / a.hv)) * a.skv * a.dv];
        Values kt(a.d * std::max<int64_t>(n, 1)), p(rows * std::max<int64_t>(n, 1));
        for (int64_t s = 0; s < n; ++s) for (int64_t d = 0; d < a.d; ++d) kt[d * n + s] = ki[s * a.d + d];
        multiply(true, rows, n, a.d, &qv[i * a.sq * a.d], a.d, kt.data(), n, p.data(), n);
        for (int64_t r = 0; r < rows; ++r) {
            double top = -kInf, sum = 0.0;
            for (int64_t s = 0; s < n; ++s) {
                double& e = p[r * n + s];
                e *= scale;
                if (mt && !((static_cast<int>(mask[maskAt[(i * tiles[2] + r / 128) * tiles[3] + s / 1024]]) >> (s / 128 % 8)) & 1)) e = -kInf;
                top = std::max(top, e);
            }
            for (int64_t s = 0; s < n; ++s) sum += p[r * n + s] == -kInf ? 0.0 : std::exp(p[r * n + s] - top);
            st[i * a.sq + r] = top == -kInf ? -kInf : top + std::log(sum);
            for (int64_t s = 0; s < n; ++s) p[r * n + s] = p[r * n + s] == -kInf ? 0.0 : std::exp(p[r * n + s] - top) / sum;
        }
        multiply(true, rows, a.dv, n, p.data(), n, vi, a.dv, &o[i * a.sq * a.dv], a.dv);
    });
    store(*get(ATTR(SDPA_FWD_ODESC)), o);
    if (const BackendTensor* t = get(ATTR(SDPA_FWD_STATSDESC))) store(*t, st);
}
void Run::attentionBackward(const BackendNode& op) {
    auto get = [&](int a) { return tensor(op, a); };
    const BackendTensor &q = *get(ATTR(SDPA_BWD_QDESC)), &k = *get(ATTR(SDPA_BWD_KDESC)), &v = *get(ATTR(SDPA_BWD_VDESC)), *stats = get(ATTR(SDPA_BWD_STATSDESC));
    Attention a;
    attentionShape(&q, &k, &v, nullptr, nullptr, a);
    const Dims lq = lengths(get(ATTR(SDPA_BWD_SEQ_LEN_QDESC)), a.b, a.sq), lkv = lengths(get(ATTR(SDPA_BWD_SEQ_LEN_KVDESC)), a.b, a.skv);
    const Values qv = load(q), kv = load(k), vv = load(v), dO = load(*get(ATTR(SDPA_BWD_DODDESC))), sv = stats ? load(*stats) : Values();
    const double scale = scalar(get(ATTR(SDPA_BWD_SCALEDESC)), 1.0);
    Values dq(qv.size(), 0.0), dk(kv.size(), 0.0), dv(vv.size(), 0.0);
    std::mutex sum;   // grouped heads add into one key and value head
    eachBatch(a.b * a.h, [&](int64_t i) {
        const int64_t b = i / a.h, h = i % a.h, n = lkv[b], rows = lq[b], ko = (b * a.hk + h / (a.h / a.hk)) * a.skv * a.d, vo = (b * a.hv + h / (a.h / a.hv)) * a.skv * a.dv;
        if (n == 0 || rows == 0) return;
        const double *qi = &qv[i * a.sq * a.d], *gi = &dO[i * a.sq * a.dv];
        auto turn = [](const double* m, int64_t r, int64_t c) { Values t(r * c); for (int64_t x = 0; x < r; ++x) for (int64_t y = 0; y < c; ++y) t[y * r + x] = m[x * c + y]; return t; };
        Values p(rows * n), g(rows * n);
        multiply(true, rows, n, a.d, qi, a.d, turn(&kv[ko], n, a.d).data(), n, p.data(), n);
        multiply(true, rows, n, a.dv, gi, a.dv, turn(&vv[vo], n, a.dv).data(), n, g.data(), n);   // dO v^T
        for (int64_t r = 0; r < rows; ++r) {
            double top = -kInf, z = 0.0, mean = 0.0;
            for (int64_t s = 0; s < n; ++s) { p[r * n + s] *= scale; top = std::max(top, p[r * n + s]); }
            for (int64_t s = 0; s < n; ++s) z += std::exp(p[r * n + s] - top);
            const double log = stats ? sv[i * a.sq + r] : top + std::log(z);
            for (int64_t s = 0; s < n; ++s) { p[r * n + s] = std::exp(p[r * n + s] - log); mean += p[r * n + s] * g[r * n + s]; }
            for (int64_t s = 0; s < n; ++s) g[r * n + s] = (g[r * n + s] - mean) * p[r * n + s] * scale;
        }
        multiply(true, rows, a.d, n, g.data(), n, &kv[ko], a.d, &dq[i * a.sq * a.d], a.d);
        Values pk(n * a.d), pv(n * a.dv);
        multiply(true, n, a.d, rows, turn(g.data(), rows, n).data(), rows, qi, a.d, pk.data(), a.d);
        multiply(true, n, a.dv, rows, turn(p.data(), rows, n).data(), rows, gi, a.dv, pv.data(), a.dv);
        std::lock_guard<std::mutex> lk(sum);
        for (size_t j = 0; j < pk.size(); ++j) dk[ko + j] += pk[j];
        for (size_t j = 0; j < pv.size(); ++j) dv[vo + j] += pv[j];
    });
    if (const BackendTensor* t = get(ATTR(SDPA_BWD_DQDESC))) store(*t, dq);
    if (const BackendTensor* t = get(ATTR(SDPA_BWD_DKDESC))) store(*t, dk);
    if (const BackendTensor* t = get(ATTR(SDPA_BWD_DVDESC))) store(*t, dv);
}

// ── Mixture-of-experts matrix product ────────────────────────────────────────
// Routed slots [first[i], first[i + 1]) go through expert i's matrix. GATHER reads slot j's token at
// index[j]; SCATTER writes slot j's result at index[j] * topK + ks[j].
cudnnStatus_t Run::moe(const BackendNode& op) {
    const auto m = op.mode(ATTR(MOE_GROUPED_MATMUL_MODE), CUDNN_MOE_GROUPED_MATMUL_MODE_NONE);
    const BackendTensor &tok = *tensor(op, ATTR(MOE_GROUPED_MATMUL_TOKEN_DESC)), &w = *tensor(op, ATTR(MOE_GROUPED_MATMUL_WEIGHT_DESC)), &y = *tensor(op, ATTR(MOE_GROUPED_MATMUL_OUTPUT_DESC)),
                        *it = tensor(op, ATTR(MOE_GROUPED_MATMUL_TOKEN_INDEX_DESC)), *kt = tensor(op, ATTR(MOE_GROUPED_MATMUL_TOKEN_KS_DESC));
    const Values tv = load(tok), wv = load(w), first = load(*tensor(op, ATTR(MOE_GROUPED_MATMUL_FIRST_TOKEN_OFFSET_DESC))), index = loadOr(it, 0.0), ks = loadOr(kt, 0.0);
    const int64_t E = w.dims[0], K = w.dims[1], N = w.dims[2], slots = y.dims[1], topK = op.integer(ATTR(MOE_GROUPED_MATMUL_TOP_K), 1);
    Values in(slots * K), out(slots * N, 0.0), r(slots * N, 0.0);
    for (int64_t j = 0; j < slots; ++j) {
        const int64_t from = m == CUDNN_MOE_GROUPED_MATMUL_MODE_GATHER ? static_cast<int64_t>(index[j]) : j;
        if (from < 0 || from >= tok.dims[1]) return CUDNN_STATUS_BAD_PARAM_OUT_OF_BOUND;
        std::copy_n(&tv[from * K], K, &in[j * K]);
    }
    const int64_t groups = static_cast<int64_t>(first.size());
    for (int64_t i = 0; i < groups; ++i) {
        const int64_t b = static_cast<int64_t>(first[i]), e = i + 1 < groups ? static_cast<int64_t>(first[i + 1]) : slots;
        if (b < 0 || e < b || e > slots) return CUDNN_STATUS_BAD_PARAM_OUT_OF_BOUND;
    }
    eachBatch(groups, [&](int64_t i) {
        const int64_t b = static_cast<int64_t>(first[i]), e = i + 1 < groups ? static_cast<int64_t>(first[i + 1]) : slots;
        if (e > b) multiply(isSmallFloat(tok.type) && isSmallFloat(w.type), e - b, N, K, &in[b * K], K, &wv[i % E * K * N], N, &out[b * N], N);
    });
    if (m != CUDNN_MOE_GROUPED_MATMUL_MODE_SCATTER) { store(y, out); return CUDNN_STATUS_SUCCESS; }
    for (int64_t j = 0; j < slots; ++j) {
        const int64_t to = static_cast<int64_t>(index[j]) * topK + static_cast<int64_t>(ks[j]);
        if (to < 0 || to >= slots) return CUDNN_STATUS_BAD_PARAM_OUT_OF_BOUND;
        std::copy_n(&out[j * N], N, &r[to * N]);
    }
    store(y, r);
    return CUDNN_STATUS_SUCCESS;
}

cudnnStatus_t Run::operation(const BackendNode& op) {
    for (const Port& p : kPorts)   // every tensor the operation names has memory
        if (p.op == op.type)
            for (size_t i = 0; i < op.nodeCount(p.attr); ++i) {
                const BackendTensor* t = tensor(op, p.attr, i);
                if (!t || !memory(*t)) return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
                if (t->ragged && offsets(*t).empty()) return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
            }
    switch (op.type) {
    case CUDNN_BACKEND_OPERATION_CONVOLUTION_FORWARD_DESCRIPTOR:
        return convolution(op, *op.node(ATTR(CONVOLUTION_FORWARD_CONV_DESC)), *tensor(op, ATTR(CONVOLUTION_FORWARD_X)), *tensor(op, ATTR(CONVOLUTION_FORWARD_W)), *tensor(op, ATTR(CONVOLUTION_FORWARD_Y)), 0,
                           op.real(ATTR(CONVOLUTION_FORWARD_ALPHA), 1.0), op.real(ATTR(CONVOLUTION_FORWARD_BETA), 0.0));
    case CUDNN_BACKEND_OPERATION_CONVOLUTION_BACKWARD_DATA_DESCRIPTOR:
        return convolution(op, *op.node(ATTR(CONVOLUTION_BWD_DATA_CONV_DESC)), *tensor(op, ATTR(CONVOLUTION_BWD_DATA_DX)), *tensor(op, ATTR(CONVOLUTION_BWD_DATA_W)), *tensor(op, ATTR(CONVOLUTION_BWD_DATA_DY)), 1,
                           op.real(ATTR(CONVOLUTION_BWD_DATA_ALPHA), 1.0), op.real(ATTR(CONVOLUTION_BWD_DATA_BETA), 0.0));
    case CUDNN_BACKEND_OPERATION_CONVOLUTION_BACKWARD_FILTER_DESCRIPTOR:
        return convolution(op, *op.node(ATTR(CONVOLUTION_BWD_FILTER_CONV_DESC)), *tensor(op, ATTR(CONVOLUTION_BWD_FILTER_X)), *tensor(op, ATTR(CONVOLUTION_BWD_FILTER_DW)), *tensor(op, ATTR(CONVOLUTION_BWD_FILTER_DY)), 2,
                           op.real(ATTR(CONVOLUTION_BWD_FILTER_ALPHA), 1.0), op.real(ATTR(CONVOLUTION_BWD_FILTER_BETA), 0.0));
    case CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR: pointwise(op); break;
    case CUDNN_BACKEND_OPERATION_GEN_STATS_DESCRIPTOR: {
        const BackendTensor &x = *tensor(op, ATTR(GENSTATS_XDESC)), &s = *tensor(op, ATTR(GENSTATS_SUMDESC));
        const Values v = load(x);
        const Axes a = axesOnto(x.dims, s.dims);
        Values sum(s.count(), 0.0), sq(s.count(), 0.0);
        walk<1>(x.dims, {&a}, false, [&](const std::array<int64_t, 1>& o, int64_t i) { sum[o[0]] += v[i]; sq[o[0]] += v[i] * v[i]; });
        store(s, sum);
        store(*tensor(op, ATTR(GENSTATS_SQSUMDESC)), sq);
        break;
    }
    case CUDNN_BACKEND_OPERATION_BN_FINALIZE_STATISTICS_DESCRIPTOR: finalizeStatistics(op); break;
    case CUDNN_BACKEND_OPERATION_BN_BWD_WEIGHTS_DESCRIPTOR: backwardWeights(op); break;
    case CUDNN_BACKEND_OPERATION_MATMUL_DESCRIPTOR: matmul(op); break;
    case CUDNN_BACKEND_OPERATION_REDUCTION_DESCRIPTOR: reduction(op); break;
    case CUDNN_BACKEND_OPERATION_RESAMPLE_FWD_DESCRIPTOR: resample(op, false); break;
    case CUDNN_BACKEND_OPERATION_RESAMPLE_BWD_DESCRIPTOR: resample(op, true); break;
    case CUDNN_BACKEND_OPERATION_CONCAT_DESCRIPTOR: {
        const BackendTensor& y = *tensor(op, ATTR(CONCAT_OUTPUT_DESC));
        const size_t axis = static_cast<size_t>(op.integer(ATTR(CONCAT_AXIS), 0)), n = op.nodeCount(ATTR(CONCAT_INPUT_DESCS));
        const int64_t inplace = op.integer(ATTR(CONCAT_INPLACE_INDEX), -1), below = countOf(y.dims, axis + 1, y.dims.size()), above = countOf(y.dims, 0, axis);
        Values r = inplace >= 0 ? load(y) : Values(y.count());   // the in-place part is there already
        int64_t at = 0;
        for (size_t i = 0; i < n; ++i) {
            const BackendTensor& x = *tensor(op, ATTR(CONCAT_INPUT_DESCS), i);
            const int64_t part = x.dims[axis] * below;
            if (static_cast<int64_t>(i) != inplace || x.isVirtual) {
                const Values v = load(x);
                for (int64_t q = 0; q < above; ++q) std::copy_n(&v[q * part], part, &r[q * y.dims[axis] * below + at]);
            }
            at += part;
        }
        store(y, r);
        break;
    }
    case CUDNN_BACKEND_OPERATION_SIGNAL_DESCRIPTOR: {
        const BackendTensor& flag = *tensor(op, ATTR(SIGNAL_FLAGDESC));
        const int64_t value = op.integer(ATTR(SIGNAL_VALUE), 0);
        const bool wide = flag.type == CUDNN_DATA_INT64, wait = op.mode(ATTR(SIGNAL_MODE), CUDNN_SIGNAL_SET) == CUDNN_SIGNAL_WAIT;
        void* p = memory(flag);
        auto pass = [&] { if (const BackendTensor* y = tensor(op, ATTR(SIGNAL_YDESC))) store(*y, load(*tensor(op, ATTR(SIGNAL_XDESC)))); };
        auto* f64 = static_cast<std::atomic<int64_t>*>(p);
        auto* f32 = static_cast<std::atomic<int32_t>*>(p);
        if (wait) {
            while (wide ? f64->load(std::memory_order_acquire) != value : f32->load(std::memory_order_acquire) != static_cast<int32_t>(value)) std::this_thread::yield();
            pass();
        } else {   // every write of the output comes before the flag's
            pass();
            if (wide) f64->store(value, std::memory_order_release);
            else f32->store(static_cast<int32_t>(value), std::memory_order_release);
        }
        break;
    }
    case CUDNN_BACKEND_OPERATION_NORM_FORWARD_DESCRIPTOR: normForward(op); break;
    case CUDNN_BACKEND_OPERATION_NORM_BACKWARD_DESCRIPTOR: normBackward(op); break;
    case CUDNN_BACKEND_OPERATION_RESHAPE_DESCRIPTOR: {
        const BackendTensor &x = *tensor(op, ATTR(RESHAPE_XDESC)), &y = *tensor(op, ATTR(RESHAPE_YDESC));
        const void* from = memory(x);
        void* to = memory(y);
        const int bits = backendTypeBits(y.type);
        if (bits < 8) elements(y, false, [&](int64_t o, int64_t) { storeOne(y.type, to, o, loadOne(x.type, from, o)); });
        else elements(y, true, [&, n = static_cast<size_t>(bits / 8)](int64_t o, int64_t) { std::memmove(static_cast<char*>(to) + o * n, static_cast<const char*>(from) + o * n, n); });
        break;
    }
    case CUDNN_BACKEND_OPERATION_RNG_DESCRIPTOR: rng(op); break;
    case CUDNN_BACKEND_OPERATION_PAGED_CACHE_LOAD_DESCRIPTOR: pagedCacheLoad(op); break;
    case CUDNN_BACKEND_OPERATION_BLOCK_SCALE_QUANTIZE_DESCRIPTOR: blockQuantize(op); break;
    case CUDNN_BACKEND_OPERATION_BLOCK_SCALE_DEQUANTIZE_DESCRIPTOR: {
        const BackendTensor &x = *tensor(op, ATTR(BLOCK_SCALE_DEQUANTIZE_XDESC)), &s = *tensor(op, ATTR(BLOCK_SCALE_DEQUANTIZE_SCALE_DESC));
        const Values xv = load(x), sv = load(s);
        const Axes a = axesOnto(x.dims, s.dims);
        Values r(xv.size());
        walk<1>(x.dims, {&a}, true, [&](const std::array<int64_t, 1>& o, int64_t i) { r[i] = xv[i] * sv[o[0]]; });
        store(*tensor(op, ATTR(BLOCK_SCALE_DEQUANTIZE_YDESC)), r);
        break;
    }
    case CUDNN_BACKEND_OPERATION_SDPA_FWD_DESCRIPTOR: attentionForward(op); break;
    case CUDNN_BACKEND_OPERATION_SDPA_BWD_DESCRIPTOR: attentionBackward(op); break;
    case CUDNN_BACKEND_OPERATION_MOE_GROUPED_MATMUL_DESCRIPTOR: return moe(op);
    default: return CUDNN_STATUS_NOT_SUPPORTED;
    }
    return CUDNN_STATUS_SUCCESS;
}

// ── Shapes given with the variant pack ───────────────────────────────────────
// A pack may override the dims and strides of the tensors it names; the virtual tensors between them
// follow. Strides of a new shape keep the order the old ones had.
Dims restride(const BackendTensor& t, const Dims& dims) {
    std::vector<size_t> order(dims.size());
    std::iota(order.begin(), order.end(), size_t(0));
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return t.strides[a] != t.strides[b] ? t.strides[a] > t.strides[b] : t.dims[a] > t.dims[b];
    });
    Dims s(dims.size());
    int64_t step = 1;
    for (size_t i = order.size(); i-- > 0;) { s[order[i]] = step; step *= dims[order[i]]; }
    return s;
}
cudnnStatus_t inferShapes(const GraphPlan& g, std::unordered_map<int64_t, BackendTensor>& tensors) {
    const auto& before = g.tensors;
    std::set<int64_t> open;   // random numbers take the shape of what they are combined with
    auto uid = [](const BackendNode& op, int attr, size_t i = 0) { return op.node(attr, i)->integer(CUDNN_ATTR_TENSOR_UNIQUE_ID, 0); };
    auto set = [&](int64_t id, const Dims& d) {
        BackendTensor& t = tensors.at(id);
        if (!t.isVirtual || t.dims == d) return;
        t.strides = restride(before.at(id), d);
        t.dims = d;
    };
    for (const NodePtr& np : g.ops) {
        const BackendNode& op = *np;
        switch (op.type) {
        case CUDNN_BACKEND_OPERATION_RNG_DESCRIPTOR:
            if (tensors.at(uid(op, ATTR(RNG_YDESC))).isVirtual) open.insert(uid(op, ATTR(RNG_YDESC)));
            break;
        case CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR: {
            const bool back = op.has(ATTR(POINTWISE_DXDESC));
            const int64_t out = uid(op, back ? ATTR(POINTWISE_DXDESC) : ATTR(POINTWISE_YDESC));
            Dims d(before.at(out).dims.size(), 1);
            std::vector<int64_t> waiting;
            for (int a : {ATTR(POINTWISE_XDESC), ATTR(POINTWISE_BDESC), ATTR(POINTWISE_TDESC), ATTR(POINTWISE_DYDESC)}) {
                if (!op.node(a)) continue;
                const BackendTensor& t = tensors.at(uid(op, a));
                if (open.count(t.uid)) { waiting.push_back(t.uid); continue; }
                if (t.dims.size() == d.size()) for (size_t i = 0; i < d.size(); ++i) d[i] = std::max(d[i], t.dims[i]);
            }
            for (int64_t w : waiting) { set(w, d); open.erase(w); }
            set(out, d);
            break;
        }
        case CUDNN_BACKEND_OPERATION_MATMUL_DESCRIPTOR: {
            const Dims &a = tensors.at(uid(op, ATTR(MATMUL_ADESC))).dims, &b = tensors.at(uid(op, ATTR(MATMUL_BDESC))).dims;
            const size_t r = a.size();
            Dims c(r);
            for (size_t i = 0; i + 2 < r; ++i) c[i] = std::max(a[i], b[i]);
            c[r - 2] = a[r - 2];
            c[r - 1] = b[r - 1];
            set(uid(op, ATTR(MATMUL_CDESC)), c);
            break;
        }
        case CUDNN_BACKEND_OPERATION_REDUCTION_DESCRIPTOR: {
            const int64_t x = uid(op, ATTR(REDUCTION_XDESC)), y = uid(op, ATTR(REDUCTION_YDESC));
            const Dims &bx = before.at(x).dims, &by = before.at(y).dims;
            Dims d = tensors.at(x).dims;
            for (size_t i = 0; i < d.size(); ++i) d[i] = by[i] == 1 ? 1 : d[i] / (bx[i] / by[i]);
            set(y, d);
            break;
        }
        case CUDNN_BACKEND_OPERATION_RESHAPE_DESCRIPTOR: {   // only a permutation follows from the dims
            const int64_t x = uid(op, ATTR(RESHAPE_XDESC)), y = uid(op, ATTR(RESHAPE_YDESC));
            const BackendTensor &bx = before.at(x), &by = before.at(y), &nx = tensors.at(x);
            BackendTensor& ny = tensors.at(y);
            if (!ny.isVirtual || (nx.dims == bx.dims && nx.strides == bx.strides)) break;
            if (bx.dims.size() != by.dims.size()) return CUDNN_STATUS_NOT_SUPPORTED;
            std::vector<bool> used(bx.dims.size(), false);
            for (size_t i = 0; i < by.dims.size(); ++i) {
                size_t j = 0;
                while (j < used.size() && (used[j] || bx.dims[j] != by.dims[i] || bx.strides[j] != by.strides[i])) ++j;
                if (j == used.size()) return CUDNN_STATUS_NOT_SUPPORTED;
                used[j] = true;
                ny.dims[i] = nx.dims[j];
                ny.strides[i] = nx.strides[j];
            }
            break;
        }
        case CUDNN_BACKEND_OPERATION_BLOCK_SCALE_DEQUANTIZE_DESCRIPTOR: set(uid(op, ATTR(BLOCK_SCALE_DEQUANTIZE_YDESC)), tensors.at(uid(op, ATTR(BLOCK_SCALE_DEQUANTIZE_XDESC))).dims); break;
        case CUDNN_BACKEND_OPERATION_NORM_FORWARD_DESCRIPTOR: set(uid(op, ATTR(NORM_FWD_YDESC)), tensors.at(uid(op, ATTR(NORM_FWD_XDESC))).dims); break;
        case CUDNN_BACKEND_OPERATION_NORM_BACKWARD_DESCRIPTOR: set(uid(op, ATTR(NORM_BWD_DXDESC)), tensors.at(uid(op, ATTR(NORM_BWD_XDESC))).dims); break;
        case CUDNN_BACKEND_OPERATION_SIGNAL_DESCRIPTOR: if (op.node(ATTR(SIGNAL_YDESC))) set(uid(op, ATTR(SIGNAL_YDESC)), tensors.at(uid(op, ATTR(SIGNAL_XDESC))).dims); break;
        default: break;   // the check below refuses what does not fit
        }
        const Lookup t = [&](int attr, size_t i) -> const BackendTensor* { const BackendNode* d = op.node(attr, i); return d ? &tensors.at(d->integer(CUDNN_ATTR_TENSOR_UNIQUE_ID, 0)) : nullptr; };
        if (cudnnStatus_t e = checkShapes(op, t)) return e;
    }
    return CUDNN_STATUS_SUCCESS;
}
#undef ATTR

}  // namespace

// ── The interface to cudnn_backend_api.cpp ───────────────────────────────────
namespace vgre_dnn {

int backendTypeBits(cudnnDataType_t t) {
    switch (t) {
    case CUDNN_DATA_BOOLEAN: return 1;
    case CUDNN_DATA_FP4_E2M1: case CUDNN_DATA_INT4: case CUDNN_DATA_UINT4: return 4;
    case CUDNN_DATA_FP8_E8M0: return 8;
    case CUDNN_DATA_INT8x4: case CUDNN_DATA_UINT8x4: case CUDNN_DATA_INT8x32: return 0;   // INT8 and a vector count instead
    default: return static_cast<int>(dnnTypeSize(t)) * 8;
    }
}

int64_t BackendTensor::span() const {
    int64_t n = vecCount;
    for (size_t d = ragged ? 1 : 0; d < dims.size(); ++d) {
        const int64_t c = vecCount > 1 && static_cast<int>(d) == vecDim ? dims[d] / vecCount : dims[d];
        n += (c - 1) * strides[d] * vecCount;
    }
    return n;
}

BackendTensor tensorOf(const BackendNode& d) {
    BackendTensor t;
    t.uid = d.integer(CUDNN_ATTR_TENSOR_UNIQUE_ID, 0);
    t.type = d.mode(CUDNN_ATTR_TENSOR_DATA_TYPE, CUDNN_DATA_FLOAT);
    t.dims = d.integers(CUDNN_ATTR_TENSOR_DIMENSIONS);
    t.strides = d.integers(CUDNN_ATTR_TENSOR_STRIDES);
    t.vecCount = d.integer(CUDNN_ATTR_TENSOR_VECTOR_COUNT, 1);
    t.vecDim = static_cast<int>(d.integer(CUDNN_ATTR_TENSOR_VECTORIZED_DIMENSION, -1));
    if (t.vecCount > 1 && t.vecDim >= 0 && t.vecDim < static_cast<int>(t.dims.size())) t.dims[t.vecDim] *= t.vecCount;
    t.isVirtual = d.integer(CUDNN_ATTR_TENSOR_IS_VIRTUAL, 0) != 0;
    t.byValue = d.integer(CUDNN_ATTR_TENSOR_IS_BY_VALUE, 0) != 0;
    if (const BackendNode* r = d.node(CUDNN_ATTR_TENSOR_RAGGED_OFFSET_DESC)) { t.ragged = true; t.raggedUid = r->integer(CUDNN_ATTR_TENSOR_UNIQUE_ID, 0); }
    return t;
}

bool isOperation(cudnnBackendDescriptorType_t t) {
    for (const Port& p : kPorts) if (p.op == t) return true;
    return t == CUDNN_BACKEND_OPERATION_EXPAND_BAND_MATRIX_DESCRIPTOR || t == CUDNN_BACKEND_OPERATION_CONTRACT_BAND_MATRIX_DESCRIPTOR;
}

TensorPort tensorPort(cudnnBackendDescriptorType_t op, int attr) {
    for (const Port& p : kPorts) if (p.op == op && p.attr == attr) return p.required ? TensorPort::Required : TensorPort::Optional;
    return TensorPort::None;
}

cudnnStatus_t checkOperation(const BackendNode& op) {
    std::map<std::pair<int, size_t>, BackendTensor> tensors;
    for (const Port& p : kPorts) {
        if (p.op != op.type) continue;
        if (p.required && !op.nodeCount(p.attr)) return CUDNN_STATUS_BAD_PARAM;
        for (size_t i = 0; i < op.nodeCount(p.attr); ++i) tensors[{p.attr, i}] = tensorOf(*op.node(p.attr, i));
    }
    return checkShapes(op, [&](int attr, size_t i) -> const BackendTensor* { const auto it = tensors.find({attr, i}); return it == tensors.end() ? nullptr : &it->second; });
}

cudnnStatus_t buildGraph(const std::vector<NodePtr>& ops, GraphPlan& out) {
    std::unordered_map<int64_t, size_t> producer;
    cudnnStatus_t bad = CUDNN_STATUS_SUCCESS;
    auto add = [&](const BackendNode& d) {
        const BackendTensor t = tensorOf(d);
        const auto r = out.tensors.emplace(t.uid, t);
        if (!r.second && !(r.first->second == t)) bad = CUDNN_STATUS_BAD_PARAM_DUPLICATED_ENTRIES;
    };
    for (size_t i = 0; i < ops.size(); ++i)
        eachTensor(*ops[i], [&](const BackendNode& d, bool output) {
            add(d);
            if (const BackendNode* r = d.node(CUDNN_ATTR_TENSOR_RAGGED_OFFSET_DESC)) add(*r);
            const int64_t uid = d.integer(CUDNN_ATTR_TENSOR_UNIQUE_ID, 0);
            if (output && !producer.emplace(uid, i).second) bad = CUDNN_STATUS_BAD_PARAM_DUPLICATED_ENTRIES;   // written twice
        });
    if (bad != CUDNN_STATUS_SUCCESS) return bad;
    // each operation after the ones whose outputs it reads, in the given order otherwise
    std::vector<std::set<size_t>> needs(ops.size());
    for (size_t i = 0; i < ops.size(); ++i)
        eachTensor(*ops[i], [&](const BackendNode& d, bool output) {
            if (output) return;
            auto need = [&](const BackendNode& t) {
                const auto p = producer.find(t.integer(CUDNN_ATTR_TENSOR_UNIQUE_ID, 0));
                if (p != producer.end()) needs[i].insert(p->second);
                else if (t.integer(CUDNN_ATTR_TENSOR_IS_VIRTUAL, 0)) bad = CUDNN_STATUS_BAD_PARAM;   // nothing computes it
            };
            need(d);
            if (const BackendNode* r = d.node(CUDNN_ATTR_TENSOR_RAGGED_OFFSET_DESC)) need(*r);
        });
    if (bad != CUDNN_STATUS_SUCCESS) return bad;
    std::vector<bool> placed(ops.size(), false);
    while (out.ops.size() < ops.size()) {
        size_t next = ops.size();
        for (size_t i = 0; i < ops.size() && next == ops.size(); ++i)
            if (!placed[i] && std::all_of(needs[i].begin(), needs[i].end(), [&](size_t n) { return placed[n]; })) next = i;
        if (next == ops.size()) return CUDNN_STATUS_BAD_PARAM;   // a cycle
        placed[next] = true;
        out.ops.push_back(ops[next]);
    }
    // the topology: operations and their modes, and which tensors connect them, by order of appearance
    std::map<int64_t, size_t> seen;
    for (const NodePtr& op : out.ops) {
        out.key += std::to_string(op->type) + "(";
        for (const auto& a : op->attrs)
            for (const NodePtr& n : a.second.nodes) {
                if (n->type != CUDNN_BACKEND_TENSOR_DESCRIPTOR) {
                    for (const auto& v : n->attrs) if (v.second.type != CUDNN_TYPE_INT64 || v.first == CUDNN_ATTR_POINTWISE_AXIS) for (uint8_t b : v.second.bytes) out.key += std::to_string(b) + ".";
                    continue;
                }
                const BackendTensor t = tensorOf(*n);
                out.key += std::to_string(a.first) + ":" + std::to_string(seen.emplace(t.uid, seen.size()).first->second) + "t" + std::to_string(t.type) + "r" + std::to_string(t.dims.size()) + (t.isVirtual ? "v," : ",");
            }
        out.key += ")";
    }
    return CUDNN_STATUS_SUCCESS;
}

cudnnStatus_t bindPlan(const GraphPlan& g, const BackendNode& vp, bool copyValues, PlanBinding& out) {
    auto pointersOf = [&](int name) {
        std::vector<void*> p;
        const auto it = vp.attrs.find(name);
        if (it != vp.attrs.end()) { p.resize(static_cast<size_t>(it->second.count)); if (!p.empty()) std::memcpy(p.data(), it->second.bytes.data(), p.size() * sizeof(void*)); }
        return p;
    };
    const Dims uids = vp.integers(CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS), changed = vp.integers(CUDNN_ATTR_VARIANT_PACK_OVERRIDE_UNIQUE_IDS);
    const std::vector<void*> data = pointersOf(CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS), shapes = pointersOf(CUDNN_ATTR_VARIANT_PACK_OVERRIDE_SHAPES), strides = pointersOf(CUDNN_ATTR_VARIANT_PACK_OVERRIDE_STRIDES);
    if (uids.size() != data.size() || changed.size() != shapes.size() || changed.size() != strides.size()) return CUDNN_STATUS_BAD_PARAM;
    out.tensors = g.tensors;
    for (size_t i = 0; i < uids.size(); ++i) out.pointers[uids[i]] = data[i];
    for (size_t i = 0; i < changed.size(); ++i) {
        const auto it = out.tensors.find(changed[i]);
        if (it == out.tensors.end()) continue;
        BackendTensor& t = it->second;
        if (t.isVirtual || t.vecCount > 1 || !shapes[i] || !strides[i]) return CUDNN_STATUS_BAD_PARAM;
        t.dims.assign(static_cast<const int64_t*>(shapes[i]), static_cast<const int64_t*>(shapes[i]) + t.dims.size());
        t.strides.assign(static_cast<const int64_t*>(strides[i]), static_cast<const int64_t*>(strides[i]) + t.strides.size());
        for (size_t d = 0; d < t.dims.size(); ++d) if (t.dims[d] <= 0 || t.strides[d] < 0) return CUDNN_STATUS_BAD_PARAM;
    }
    if (!changed.empty()) if (cudnnStatus_t e = inferShapes(g, out.tensors)) return e;
    for (const auto& t : out.tensors) {
        if (t.second.isVirtual) continue;
        const auto p = out.pointers.find(t.first);
        if (p == out.pointers.end() || !p->second) return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
        const int bytes = backendTypeBits(t.second.type) / 8;
        if (bytes > 1 && reinterpret_cast<uintptr_t>(p->second) % static_cast<size_t>(bytes)) return CUDNN_STATUS_BAD_PARAM_MISALIGNED_POINTER;
    }
    if (copyValues)
        for (const auto& t : out.tensors) {
            const auto p = out.pointers.find(t.first);
            if (!t.second.byValue || t.second.isVirtual) continue;
            const uint8_t* b = static_cast<const uint8_t*>(p->second);
            out.values.emplace_back(b, b + (t.second.span() * backendTypeBits(t.second.type) + 7) / 8);
            p->second = out.values.back().data();   // the vector's buffer stays where it is when `values` grows
        }
    return CUDNN_STATUS_SUCCESS;
}

cudnnStatus_t executeGraph(const GraphPlan& g, const PlanBinding& b) {
    Run run(b);
    for (const NodePtr& op : g.ops)
        if (cudnnStatus_t e = run.operation(*op)) return e;
    return CUDNN_STATUS_SUCCESS;
}

}  // namespace vgre_dnn
