// The cuDNN backend (graph) API: descriptors with typed attributes, engines and heuristics,
// execution plans, their JSON form, kernel caches, and CUDA graph nodes. There is one engine; it
// runs every operation graph cudnn_graph.cpp accepts, needs no workspace and has no knobs.
//
// Attributes may be set until cudnnBackendFinalize checks and closes a descriptor, and read after.
#include "cudnn_backend_internal.h"

#include "vgre/common/json.h"
#include "vgre/core/device_residency.h"
#include "vgre/core/runtime_engine.h"

#include <limits>
#include <unordered_set>

using namespace vgre_dnn;
namespace json = vgre::common::json;

// ── What a descriptor's content reads as ─────────────────────────────────────
namespace vgre_dnn {

namespace {
template <typename T>
T at(const BackendAttr& a, size_t i) {
    T v;
    std::memcpy(&v, a.bytes.data() + i * sizeof v, sizeof v);
    return v;
}
size_t typeSize(int t) {
    switch (t) {
    case CUDNN_TYPE_BOOLEAN: case CUDNN_TYPE_CHAR: return 1;
    case CUDNN_TYPE_HANDLE: case CUDNN_TYPE_INT64: case CUDNN_TYPE_DOUBLE: case CUDNN_TYPE_VOID_PTR: case CUDNN_TYPE_BACKEND_DESCRIPTOR: return 8;
    case CUDNN_TYPE_FRACTION: return sizeof(cudnnFraction_t);
    default: return 4;   // FLOAT, INT32 and the enumerations
    }
}
int64_t integerAt(const BackendAttr& a, size_t i) {
    switch (typeSize(a.type)) {
    case 1: return a.bytes[i];
    case 4: return at<int32_t>(a, i);
    default: return at<int64_t>(a, i);
    }
}
double realAt(const BackendAttr& a, size_t i) {
    return a.type == CUDNN_TYPE_FLOAT ? static_cast<double>(at<float>(a, i)) : a.type == CUDNN_TYPE_DOUBLE ? at<double>(a, i) : static_cast<double>(integerAt(a, i));
}
const BackendAttr* values(const BackendNode& n, int name) {
    const auto it = n.attrs.find(name);
    return it == n.attrs.end() || it->second.bytes.empty() ? nullptr : &it->second;
}
}  // namespace

int64_t BackendNode::integer(int name, int64_t def) const { const BackendAttr* a = values(*this, name); return a ? integerAt(*a, 0) : def; }
double BackendNode::real(int name, double def) const { const BackendAttr* a = values(*this, name); return a ? realAt(*a, 0) : def; }
Dims BackendNode::integers(int name) const {
    Dims v;
    if (const BackendAttr* a = values(*this, name)) for (int64_t i = 0; i < a->count; ++i) v.push_back(integerAt(*a, static_cast<size_t>(i)));
    return v;
}

// ── Handles ──────────────────────────────────────────────────────────────────
namespace {
struct Handle { NodePtr node; };
struct Registry { std::mutex mu; std::unordered_set<void*> live; };
Registry& registry() { static Registry* r = new Registry; return *r; }   // outlives static destructors
// Points a live handle at another node; false for a dead one.
bool rebind(cudnnBackendDescriptor_t h, const NodePtr& n) {
    std::lock_guard<std::mutex> lk(registry().mu);
    if (!registry().live.count(h)) return false;
    static_cast<Handle*>(h)->node = n;
    return true;
}
}  // namespace

NodePtr backendNode(cudnnBackendDescriptor_t h) {
    std::lock_guard<std::mutex> lk(registry().mu);
    return registry().live.count(h) ? static_cast<Handle*>(h)->node : nullptr;
}

void hostOperand(const PackOperand& o) {
    const NodePtr n = backendNode(o.vp);
    const BackendAttr* a = n ? values(*n, CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS) : nullptr;
    if (a) for (int64_t i = 0; i < a->count; ++i) if (void* p = at<void*>(*a, static_cast<size_t>(i))) hostOperand(p);
}
void hostOperand(const BindingOperand& o) {
    for (const auto& p : o.b->pointers) if (p.second) hostOperand(p.second);
}

}  // namespace vgre_dnn

namespace {

// ── The attributes of every descriptor ───────────────────────────────────────
constexpr int64_t kMany = std::numeric_limits<int64_t>::max();
constexpr int kNoType = -1, kAnyOperation = -2;
const double kNone = std::nan("");
enum FieldKind { Req, Opt, Out };   // must be set, may be set, computed by the library
struct Field {
    int desc, attr, type, alt;       // `alt`: a second type it may be set with
    int64_t lo, hi;                  // how many elements
    FieldKind kind;
    double def;                      // what an optional scalar is when not set (kNone: absent)
    int child;                       // the descriptors a BACKEND_DESCRIPTOR attribute takes
};
#define D(d) CUDNN_BACKEND_##d##_DESCRIPTOR
#define A(a) CUDNN_ATTR_##a
#define T(t) CUDNN_TYPE_##t
#define ONE(d, a, t, k) {D(d), A(a), T(t), kNoType, 1, 1, k, kNone, 0}
#define DEF(d, a, t, v) {D(d), A(a), T(t), kNoType, 1, 1, Opt, v, 0}
#define REAL(d, a, v) {D(d), A(a), T(DOUBLE), T(FLOAT), 1, 1, Opt, v, 0}
#define LIST(d, a, t, k) {D(d), A(a), T(t), kNoType, 0, kMany, k, kNone, 0}
#define DIMS(d, a, alt) {D(d), A(a), T(INT64), alt, 1, CUDNN_DIM_MAX, Req, kNone, 0}
#define DESC(d, a, c, k) {D(d), A(a), T(BACKEND_DESCRIPTOR), kNoType, 1, 1, k, kNone, D(c)}
#define DESCS(d, a, c, k) {D(d), A(a), T(BACKEND_DESCRIPTOR), kNoType, 0, kMany, k, kNone, D(c)}
const Field kFields[] = {
    ONE(POINTWISE, POINTWISE_MODE, POINTWISE_MODE, Req), ONE(POINTWISE, POINTWISE_MATH_PREC, DATA_TYPE, Req),
    DEF(POINTWISE, POINTWISE_NAN_PROPAGATION, NAN_PROPOGATION, CUDNN_NOT_PROPAGATE_NAN), REAL(POINTWISE, POINTWISE_RELU_LOWER_CLIP, 0.0),
    REAL(POINTWISE, POINTWISE_RELU_UPPER_CLIP, std::numeric_limits<double>::max()), REAL(POINTWISE, POINTWISE_RELU_LOWER_CLIP_SLOPE, 0.0),
    REAL(POINTWISE, POINTWISE_ELU_ALPHA, 1.0), REAL(POINTWISE, POINTWISE_SOFTPLUS_BETA, 1.0), REAL(POINTWISE, POINTWISE_SWISH_BETA, 1.0),
    DEF(POINTWISE, POINTWISE_AXIS, INT64, -1),

    ONE(CONVOLUTION, CONVOLUTION_COMP_TYPE, DATA_TYPE, Req), DEF(CONVOLUTION, CONVOLUTION_CONV_MODE, CONVOLUTION_MODE, CUDNN_CROSS_CORRELATION),
    DIMS(CONVOLUTION, CONVOLUTION_DILATIONS, kNoType), DIMS(CONVOLUTION, CONVOLUTION_FILTER_STRIDES, kNoType),
    DIMS(CONVOLUTION, CONVOLUTION_PRE_PADDINGS, kNoType), DIMS(CONVOLUTION, CONVOLUTION_POST_PADDINGS, kNoType),
    ONE(CONVOLUTION, CONVOLUTION_SPATIAL_DIMS, INT64, Req),

    DESC(ENGINE, ENGINE_OPERATION_GRAPH, OPERATIONGRAPH, Req), ONE(ENGINE, ENGINE_GLOBAL_INDEX, INT64, Req),
    DESCS(ENGINE, ENGINE_KNOB_INFO, KNOB_INFO, Out), LIST(ENGINE, ENGINE_NUMERICAL_NOTE, NUMERICAL_NOTE, Out),
    DESCS(ENGINE, ENGINE_LAYOUT_INFO, LAYOUT_INFO, Out), LIST(ENGINE, ENGINE_BEHAVIOR_NOTE, BEHAVIOR_NOTE, Out),
    ONE(ENGINE, ENGINE_SM_COUNT_TARGET, INT32, Opt), DESC(ENGINE, ENGINE_DEVICEPROP, DEVICEPROP, Opt),
    DEF(ENGINE, ENGINE_DISABLE_CLUSTER_COOPERATIVE, BOOLEAN, 0),

    DESC(ENGINECFG, ENGINECFG_ENGINE, ENGINE, Req), DESCS(ENGINECFG, ENGINECFG_INTERMEDIATE_INFO, INTERMEDIATE_INFO, Out),
    DESCS(ENGINECFG, ENGINECFG_KNOB_CHOICES, KNOB_CHOICE, Opt), ONE(ENGINECFG, ENGINECFG_WORKSPACE_SIZE, INT64, Out),
    ONE(ENGINECFG, ENGINECFG_SHARED_MEMORY_USED, INT32, Out),

    ONE(ENGINEHEUR, ENGINEHEUR_MODE, HEUR_MODE, Req), DESC(ENGINEHEUR, ENGINEHEUR_OPERATION_GRAPH, OPERATIONGRAPH, Req),
    DESCS(ENGINEHEUR, ENGINEHEUR_RESULTS, ENGINECFG, Out), ONE(ENGINEHEUR, ENGINEHEUR_SM_COUNT_TARGET, INT32, Opt),
    DESC(ENGINEHEUR, ENGINEHEUR_DEVICEPROP, DEVICEPROP, Opt),

    ONE(EXECUTION_PLAN, EXECUTION_PLAN_HANDLE, HANDLE, Opt), DESC(EXECUTION_PLAN, EXECUTION_PLAN_ENGINE_CONFIG, ENGINECFG, Opt),
    ONE(EXECUTION_PLAN, EXECUTION_PLAN_WORKSPACE_SIZE, INT64, Out), LIST(EXECUTION_PLAN, EXECUTION_PLAN_COMPUTED_INTERMEDIATE_UIDS, INT64, Opt),
    LIST(EXECUTION_PLAN, EXECUTION_PLAN_RUN_ONLY_INTERMEDIATE_UIDS, INT64, Opt), LIST(EXECUTION_PLAN, EXECUTION_PLAN_JSON_REPRESENTATION, CHAR, Opt),
    DESC(EXECUTION_PLAN, EXECUTION_PLAN_KERNEL_CACHE, KERNEL_CACHE, Opt), DESC(EXECUTION_PLAN, EXECUTION_PLAN_DEVICEPROP, DEVICEPROP, Opt),

    ONE(KNOB_CHOICE, KNOB_CHOICE_KNOB_TYPE, KNOB_TYPE, Req), ONE(KNOB_CHOICE, KNOB_CHOICE_KNOB_VALUE, INT64, Req),
    ONE(KNOB_INFO, KNOB_INFO_TYPE, KNOB_TYPE, Out), ONE(KNOB_INFO, KNOB_INFO_MAXIMUM_VALUE, INT64, Out),
    ONE(KNOB_INFO, KNOB_INFO_MINIMUM_VALUE, INT64, Out), ONE(KNOB_INFO, KNOB_INFO_STRIDE, INT64, Out),
    ONE(LAYOUT_INFO, LAYOUT_INFO_TENSOR_UID, INT64, Out), LIST(LAYOUT_INFO, LAYOUT_INFO_TYPES, LAYOUT_TYPE, Out),
    ONE(INTERMEDIATE_INFO, INTERMEDIATE_INFO_UNIQUE_ID, INT64, Out), ONE(INTERMEDIATE_INFO, INTERMEDIATE_INFO_SIZE, INT64, Out),
    LIST(INTERMEDIATE_INFO, INTERMEDIATE_INFO_DEPENDENT_DATA_UIDS, INT64, Out), LIST(INTERMEDIATE_INFO, INTERMEDIATE_INFO_DEPENDENT_ATTRIBUTES, ATTRIB_NAME, Out),

    ONE(OPERATIONGRAPH, OPERATIONGRAPH_HANDLE, HANDLE, Opt), {D(OPERATIONGRAPH), A(OPERATIONGRAPH_OPS), T(BACKEND_DESCRIPTOR), kNoType, 1, kMany, Req, kNone, kAnyOperation},
    ONE(OPERATIONGRAPH, OPERATIONGRAPH_ENGINE_GLOBAL_COUNT, INT64, Out), DEF(OPERATIONGRAPH, OPERATIONGRAPH_IS_DYNAMIC_SHAPE_ENABLED, BOOLEAN, 0),
    {D(OPERATIONGRAPH), A(OPERATIONGRAPH_IS_SAME_TOPOLOGY), T(BACKEND_DESCRIPTOR), kNoType, 1, 1, Out, kNone, D(OPERATIONGRAPH)},

    LIST(VARIANT_PACK, VARIANT_PACK_UNIQUE_IDS, INT64, Req), LIST(VARIANT_PACK, VARIANT_PACK_DATA_POINTERS, VOID_PTR, Req),
    LIST(VARIANT_PACK, VARIANT_PACK_INTERMEDIATES, VOID_PTR, Opt), ONE(VARIANT_PACK, VARIANT_PACK_WORKSPACE, VOID_PTR, Opt),
    LIST(VARIANT_PACK, VARIANT_PACK_OVERRIDE_UNIQUE_IDS, INT64, Opt), LIST(VARIANT_PACK, VARIANT_PACK_OVERRIDE_SHAPES, VOID_PTR, Opt),
    LIST(VARIANT_PACK, VARIANT_PACK_OVERRIDE_STRIDES, VOID_PTR, Opt),

    ONE(TENSOR, TENSOR_BYTE_ALIGNMENT, INT64, Req), ONE(TENSOR, TENSOR_DATA_TYPE, DATA_TYPE, Req), DIMS(TENSOR, TENSOR_DIMENSIONS, kNoType),
    DIMS(TENSOR, TENSOR_STRIDES, kNoType), DEF(TENSOR, TENSOR_VECTOR_COUNT, INT64, 1), ONE(TENSOR, TENSOR_VECTORIZED_DIMENSION, INT64, Opt),
    ONE(TENSOR, TENSOR_UNIQUE_ID, INT64, Req), DEF(TENSOR, TENSOR_IS_VIRTUAL, BOOLEAN, 0), DEF(TENSOR, TENSOR_IS_BY_VALUE, BOOLEAN, 0),
    DEF(TENSOR, TENSOR_REORDERING_MODE, TENSOR_REORDERING_MODE, CUDNN_TENSOR_REORDERING_NONE), DESC(TENSOR, TENSOR_RAGGED_OFFSET_DESC, TENSOR, Opt),

    ONE(MATMUL, MATMUL_COMP_TYPE, DATA_TYPE, Req), REAL(MATMUL, MATMUL_PADDING_VALUE, 0.0),
    ONE(REDUCTION, REDUCTION_OPERATOR, REDUCTION_OPERATOR_TYPE, Req), ONE(REDUCTION, REDUCTION_COMP_TYPE, DATA_TYPE, Req),
    DEF(REDUCTION, REDUCTION_IS_DETERMINISTIC, BOOLEAN, 0),
    DEF(RESAMPLE, RESAMPLE_MODE, RESAMPLE_MODE, CUDNN_RESAMPLE_NEAREST), DEF(RESAMPLE, RESAMPLE_COMP_TYPE, DATA_TYPE, CUDNN_DATA_FLOAT),
    ONE(RESAMPLE, RESAMPLE_SPATIAL_DIMS, INT64, Req), DIMS(RESAMPLE, RESAMPLE_POST_PADDINGS, T(FRACTION)), DIMS(RESAMPLE, RESAMPLE_PRE_PADDINGS, T(FRACTION)),
    DIMS(RESAMPLE, RESAMPLE_STRIDES, T(FRACTION)), DIMS(RESAMPLE, RESAMPLE_WINDOW_DIMS, T(FRACTION)),
    DEF(RESAMPLE, RESAMPLE_NAN_PROPAGATION, NAN_PROPOGATION, CUDNN_NOT_PROPAGATE_NAN), DEF(RESAMPLE, RESAMPLE_PADDING_MODE, PADDING_MODE, CUDNN_ZERO_PAD),
    DEF(RNG, RNG_DISTRIBUTION, RNG_DISTRIBUTION, CUDNN_RNG_DISTRIBUTION_BERNOULLI), REAL(RNG, RNG_NORMAL_DIST_MEAN, -1.0),
    REAL(RNG, RNG_NORMAL_DIST_STANDARD_DEVIATION, -1.0), REAL(RNG, RNG_UNIFORM_DIST_MAXIMUM, -1.0), REAL(RNG, RNG_UNIFORM_DIST_MINIMUM, -1.0),
    REAL(RNG, RNG_BERNOULLI_DIST_PROBABILITY, -1.0),
    DESC(KERNEL_CACHE, KERNEL_CACHE_OPERATION_GRAPH, OPERATIONGRAPH, Opt),
    {D(KERNEL_CACHE), A(KERNEL_CACHE_IS_ENGINECFG_KERNEL_CACHED), T(BACKEND_DESCRIPTOR), kNoType, 1, 1, Out, kNone, D(ENGINECFG)},
    LIST(KERNEL_CACHE, KERNEL_CACHE_JSON_REPRESENTATION, CHAR, Opt),
    ONE(DEVICEPROP, DEVICEPROP_DEVICE_ID, INT32, Opt), ONE(DEVICEPROP, DEVICEPROP_HANDLE, HANDLE, Opt), LIST(DEVICEPROP, DEVICEPROP_JSON_REPRESENTATION, CHAR, Opt),

    // The operations: their tensors come from tensorPort(), the rest is here.
    REAL(OPERATION_CONVOLUTION_FORWARD, OPERATION_CONVOLUTION_FORWARD_ALPHA, 1.0), REAL(OPERATION_CONVOLUTION_FORWARD, OPERATION_CONVOLUTION_FORWARD_BETA, 0.0),
    DESC(OPERATION_CONVOLUTION_FORWARD, OPERATION_CONVOLUTION_FORWARD_CONV_DESC, CONVOLUTION, Req),
    REAL(OPERATION_CONVOLUTION_BACKWARD_DATA, OPERATION_CONVOLUTION_BWD_DATA_ALPHA, 1.0), REAL(OPERATION_CONVOLUTION_BACKWARD_DATA, OPERATION_CONVOLUTION_BWD_DATA_BETA, 0.0),
    DESC(OPERATION_CONVOLUTION_BACKWARD_DATA, OPERATION_CONVOLUTION_BWD_DATA_CONV_DESC, CONVOLUTION, Req),
    REAL(OPERATION_CONVOLUTION_BACKWARD_FILTER, OPERATION_CONVOLUTION_BWD_FILTER_ALPHA, 1.0), REAL(OPERATION_CONVOLUTION_BACKWARD_FILTER, OPERATION_CONVOLUTION_BWD_FILTER_BETA, 0.0),
    DESC(OPERATION_CONVOLUTION_BACKWARD_FILTER, OPERATION_CONVOLUTION_BWD_FILTER_CONV_DESC, CONVOLUTION, Req),
    DESC(OPERATION_POINTWISE, OPERATION_POINTWISE_PW_DESCRIPTOR, POINTWISE, Req), REAL(OPERATION_POINTWISE, OPERATION_POINTWISE_ALPHA1, 1.0),
    REAL(OPERATION_POINTWISE, OPERATION_POINTWISE_ALPHA2, 1.0),
    ONE(OPERATION_GEN_STATS, OPERATION_GENSTATS_MODE, GENSTATS_MODE, Req), ONE(OPERATION_GEN_STATS, OPERATION_GENSTATS_MATH_PREC, DATA_TYPE, Req),
    ONE(OPERATION_BN_FINALIZE_STATISTICS, OPERATION_BN_FINALIZE_STATS_MODE, BN_FINALIZE_STATS_MODE, Req),
    ONE(OPERATION_BN_FINALIZE_STATISTICS, OPERATION_BN_FINALIZE_MATH_PREC, DATA_TYPE, Req), ONE(OPERATION_BN_BWD_WEIGHTS, OPERATION_BN_BWD_WEIGHTS_MATH_PREC, DATA_TYPE, Req),
    DESC(OPERATION_MATMUL, OPERATION_MATMUL_DESC, MATMUL, Req), DEF(OPERATION_MATMUL, OPERATION_MATMUL_IRREGULARLY_STRIDED_BATCH_COUNT, INT64, 1),
    DESC(OPERATION_REDUCTION, OPERATION_REDUCTION_DESC, REDUCTION, Req),
    REAL(OPERATION_RESAMPLE_FWD, OPERATION_RESAMPLE_FWD_ALPHA, 1.0), REAL(OPERATION_RESAMPLE_FWD, OPERATION_RESAMPLE_FWD_BETA, 0.0),
    DESC(OPERATION_RESAMPLE_FWD, OPERATION_RESAMPLE_FWD_DESC, RESAMPLE, Req),
    REAL(OPERATION_RESAMPLE_BWD, OPERATION_RESAMPLE_BWD_ALPHA, 1.0), REAL(OPERATION_RESAMPLE_BWD, OPERATION_RESAMPLE_BWD_BETA, 0.0),
    DESC(OPERATION_RESAMPLE_BWD, OPERATION_RESAMPLE_BWD_DESC, RESAMPLE, Req),
    ONE(OPERATION_CONCAT, OPERATION_CONCAT_AXIS, INT64, Req), DESCS(OPERATION_CONCAT, OPERATION_CONCAT_INPUT_DESCS, TENSOR, Req),
    ONE(OPERATION_CONCAT, OPERATION_CONCAT_INPLACE_INDEX, INT64, Opt),
    ONE(OPERATION_SIGNAL, OPERATION_SIGNAL_MODE, SIGNAL_MODE, Req), ONE(OPERATION_SIGNAL, OPERATION_SIGNAL_VALUE, INT64, Req),
    ONE(OPERATION_NORM_FORWARD, OPERATION_NORM_FWD_MODE, NORM_MODE, Req), ONE(OPERATION_NORM_FORWARD, OPERATION_NORM_FWD_PHASE, NORM_FWD_PHASE, Req),
    DESCS(OPERATION_NORM_FORWARD, OPERATION_NORM_FWD_PEER_STAT_DESCS, TENSOR, Opt),
    ONE(OPERATION_NORM_BACKWARD, OPERATION_NORM_BWD_MODE, NORM_MODE, Req), DESCS(OPERATION_NORM_BACKWARD, OPERATION_NORM_BWD_PEER_STAT_DESCS, TENSOR, Opt),
    DESC(OPERATION_RNG, OPERATION_RNG_DESC, RNG, Req),
    {D(OPERATION_RNG), A(OPERATION_RNG_SEED), T(INT64), T(BACKEND_DESCRIPTOR), 1, 1, Opt, 0.0, D(TENSOR)},
    ONE(OPERATION_BLOCK_SCALE_QUANTIZE, OPERATION_BLOCK_SCALE_QUANTIZE_MATH_PREC, DATA_TYPE, Req),
    ONE(OPERATION_BLOCK_SCALE_QUANTIZE, OPERATION_BLOCK_SCALE_QUANTIZE_BLOCK_SIZE, INT32, Req),
    ONE(OPERATION_BLOCK_SCALE_DEQUANTIZE, OPERATION_BLOCK_SCALE_DEQUANTIZE_MATH_PREC, DATA_TYPE, Req),
    {D(OPERATION_BLOCK_SCALE_DEQUANTIZE), A(OPERATION_BLOCK_SCALE_DEQUANTIZE_BLOCK_SIZE), T(INT32), kNoType, 1, CUDNN_DIM_MAX, Req, kNone, 0},
    DEF(OPERATION_BLOCK_SCALE_DEQUANTIZE, OPERATION_BLOCK_SCALE_DEQUANTIZE_NEG_SCALE, BOOLEAN, 0),
    ONE(OPERATION_MOE_GROUPED_MATMUL, OPERATION_MOE_GROUPED_MATMUL_MODE, MOE_GROUPED_MATMUL_MODE, Req),
    ONE(OPERATION_MOE_GROUPED_MATMUL, OPERATION_MOE_GROUPED_MATMUL_MATH_PREC, DATA_TYPE, Req),
    ONE(OPERATION_MOE_GROUPED_MATMUL, OPERATION_MOE_GROUPED_MATMUL_TOP_K, INT32, Opt),
    DESC(OPERATION_EXPAND_BAND_MATRIX, OPERATION_EXPAND_BAND_MATRIX_XDESC, TENSOR, Req), DESC(OPERATION_EXPAND_BAND_MATRIX, OPERATION_EXPAND_BAND_MATRIX_YDESC, TENSOR, Req),
    ONE(OPERATION_EXPAND_BAND_MATRIX, OPERATION_EXPAND_BAND_MATRIX_LOWER_BANDWIDTH, INT64, Opt), ONE(OPERATION_EXPAND_BAND_MATRIX, OPERATION_EXPAND_BAND_MATRIX_UPPER_BANDWIDTH, INT64, Opt),
    ONE(OPERATION_EXPAND_BAND_MATRIX, OPERATION_EXPAND_BAND_MATRIX_AXIS, INT64, Opt), REAL(OPERATION_EXPAND_BAND_MATRIX, OPERATION_EXPAND_BAND_MATRIX_PAD_VALUE, kNone),
    DESC(OPERATION_EXPAND_BAND_MATRIX, OPERATION_EXPAND_BAND_MATRIX_KV_TOKEN_OFFSET_DESC, TENSOR, Opt),
    DESC(OPERATION_EXPAND_BAND_MATRIX, OPERATION_EXPAND_BAND_MATRIX_SPECULATIVE_MASK_DESC, TENSOR, Opt),
    DESC(OPERATION_CONTRACT_BAND_MATRIX, OPERATION_CONTRACT_BAND_MATRIX_XDESC, TENSOR, Req), DESC(OPERATION_CONTRACT_BAND_MATRIX, OPERATION_CONTRACT_BAND_MATRIX_YDESC, TENSOR, Req),
    ONE(OPERATION_CONTRACT_BAND_MATRIX, OPERATION_CONTRACT_BAND_MATRIX_LOWER_BANDWIDTH, INT64, Opt), ONE(OPERATION_CONTRACT_BAND_MATRIX, OPERATION_CONTRACT_BAND_MATRIX_UPPER_BANDWIDTH, INT64, Opt),
    ONE(OPERATION_CONTRACT_BAND_MATRIX, OPERATION_CONTRACT_BAND_MATRIX_AXIS, INT64, Opt), REAL(OPERATION_CONTRACT_BAND_MATRIX, OPERATION_CONTRACT_BAND_MATRIX_PAD_VALUE, kNone),
    ONE(OPERATION_CONTRACT_BAND_MATRIX, OPERATION_CONTRACT_BAND_MAX_TOKEN_VALUE, INT64, Opt),
};
#undef ONE
#undef DEF
#undef REAL
#undef LIST
#undef DIMS
#undef DESC
#undef DESCS

bool findField(cudnnBackendDescriptorType_t d, int attr, Field& f) {
    for (const Field& k : kFields) if (k.desc == d && k.attr == attr) { f = k; return true; }
    const TensorPort p = tensorPort(d, attr);
    if (p == TensorPort::None) return false;
    f = {d, attr, T(BACKEND_DESCRIPTOR), kNoType, 1, 1, p == TensorPort::Required ? Req : Opt, kNone, D(TENSOR)};
    return true;
}
bool childFits(const Field& f, cudnnBackendDescriptorType_t t) { return f.child == kAnyOperation ? isOperation(t) : f.child == t; }

// Whether `v` is one of an enumeration's values.
bool isValue(int type, int64_t v) {
    int64_t last;
    switch (type) {
    case T(BOOLEAN): last = 1; break;
    case T(DATA_TYPE): last = CUDNN_DATA_COMPLEX_FP64; break;
    case T(CONVOLUTION_MODE): last = CUDNN_CROSS_CORRELATION; break;
    case T(HEUR_MODE): last = CUDNN_HEUR_MODES_COUNT - 1; break;
    case T(KNOB_TYPE): last = CUDNN_KNOB_TYPE_COUNTS - 1; break;
    case T(NAN_PROPOGATION): last = CUDNN_PROPAGATE_NAN; break;
    case T(POINTWISE_MODE):   // numbered in groups
        last = v >= 600 ? CUDNN_POINTWISE_BINARY_SELECT : v >= 500 ? CUDNN_POINTWISE_GEN_INDEX : v >= 400 ? CUDNN_POINTWISE_LOGICAL_NOT : v >= 300 ? CUDNN_POINTWISE_CMP_LE
             : v >= 200 ? CUDNN_POINTWISE_GELU_APPROX_TANH_BWD : v >= 100 ? CUDNN_POINTWISE_GELU_APPROX_TANH_FWD : CUDNN_POINTWISE_ATAN2;
        return v >= 0 && v <= last && v != 500 && v != 600;
    case T(GENSTATS_MODE): last = CUDNN_GENSTATS_SUM_SQSUM; break;
    case T(BN_FINALIZE_STATS_MODE): last = CUDNN_BN_FINALIZE_STATISTICS_INFERENCE; break;
    case T(REDUCTION_OPERATOR_TYPE): last = CUDNN_REDUCE_TENSOR_MUL_NO_ZEROS; break;
    case T(TENSOR_REORDERING_MODE): last = CUDNN_TENSOR_REORDERING_F8_128x4; break;
    case T(RESAMPLE_MODE): last = CUDNN_RESAMPLE_AVGPOOL_EXCLUDE_PADDING; break;
    case T(PADDING_MODE): last = CUDNN_EDGE_VAL_PAD; break;
    case T(SIGNAL_MODE): last = CUDNN_SIGNAL_WAIT; break;
    case T(NORM_MODE): last = CUDNN_ADA_LAYER_NORM; break;
    case T(NORM_FWD_PHASE): last = CUDNN_NORM_FWD_TRAINING; break;
    case T(RNG_DISTRIBUTION): last = CUDNN_RNG_DISTRIBUTION_NORMAL; break;
    case T(MOE_GROUPED_MATMUL_MODE): last = CUDNN_MOE_GROUPED_MATMUL_MODE_SCATTER; break;
    default: return true;
    }
    return v >= 0 && v <= last;
}

// Sets an attribute from `bytes`, or from `nodes` when it takes descriptors.
cudnnStatus_t setAttribute(BackendNode& n, int name, int type, int64_t count, const void* bytes, std::vector<NodePtr> nodes) {
    if (n.finalized) return CUDNN_STATUS_NOT_INITIALIZED;
    Field f;
    if (!findField(n.type, name, f) || f.kind == Out) return CUDNN_STATUS_BAD_PARAM;
    if (type != f.type && (f.alt == kNoType || type != f.alt)) return CUDNN_STATUS_BAD_PARAM_ATTRIBUTE_TYPE;
    if (count < f.lo || count > f.hi) return CUDNN_STATUS_BAD_PARAM;
    BackendAttr a;
    a.type = static_cast<cudnnBackendAttributeType_t>(type);
    a.count = count;
    if (type == T(BACKEND_DESCRIPTOR)) {
        for (const NodePtr& c : nodes) if (!childFits(f, c->type)) return CUDNN_STATUS_BAD_PARAM_DESCRIPTOR_TYPE;
        a.nodes = std::move(nodes);
    } else {
        const uint8_t* b = static_cast<const uint8_t*>(bytes);
        if (count) a.bytes.assign(b, b + static_cast<size_t>(count) * typeSize(type));
        if (typeSize(type) <= 4 && type != T(FLOAT) && type != T(CHAR) && type != T(INT32))
            for (int64_t i = 0; i < count; ++i) if (!isValue(type, integerAt(a, static_cast<size_t>(i)))) return CUDNN_STATUS_BAD_PARAM;
    }
    n.attrs[name] = std::move(a);
    return CUDNN_STATUS_SUCCESS;
}
template <typename E>
BackendAttr one(int type, E v) {
    BackendAttr a;
    a.type = static_cast<cudnnBackendAttributeType_t>(type);
    a.count = 1;
    a.bytes.resize(sizeof v);
    std::memcpy(a.bytes.data(), &v, sizeof v);
    return a;
}
BackendAttr scalar(int type, double v) {
    if (type == T(DOUBLE)) return one(type, v);
    if (type == T(INT64)) return one(type, static_cast<int64_t>(v));
    if (type == T(BOOLEAN)) return one(type, static_cast<uint8_t>(v != 0.0));
    return one(type, static_cast<int32_t>(v));
}
BackendAttr text(const std::string& s) {   // with its terminating NUL
    BackendAttr a;
    a.type = T(CHAR);
    a.bytes.assign(s.begin(), s.end());
    a.bytes.push_back(0);
    a.count = static_cast<int64_t>(a.bytes.size());
    return a;
}
std::string textOf(const BackendNode& n, int name) {
    const BackendAttr* a = values(n, name);
    if (!a) return {};
    std::string s(a->bytes.begin(), a->bytes.end());
    while (!s.empty() && s.back() == '\0') s.pop_back();
    return s;
}

// ── JSON ─────────────────────────────────────────────────────────────────────
constexpr int64_t kFormat = 1;
json::Value document(const char* what) {
    json::Value v = json::Value::object();
    v.set("vgre_cudnn", json::Value::string(what));
    v.set("format", json::Value::number(static_cast<double>(kFormat)));
    v.set("version", json::Value::number(CUDNN_VERSION));
    return v;
}
cudnnStatus_t openDocument(const std::string& s, const char* what, json::Value& v) {
    if (!json::parse(s, v) || !v.isObject()) return CUDNN_STATUS_BAD_PARAM;
    const json::Value *k = v.find("vgre_cudnn"), *f = v.find("format"), *c = v.find("version");
    if (!k || k->asString() != what) return CUDNN_STATUS_BAD_PARAM;
    if (!f || f->asInt64(0) != kFormat || !c || c->asInt64(0) != CUDNN_VERSION) return CUDNN_STATUS_SERIALIZATION_VERSION_MISMATCH;
    return CUDNN_STATUS_SUCCESS;
}
// Host state: a serialized plan gets it from the process that loads it.
bool isLocal(int attr, int type) {
    return type == T(HANDLE) || type == T(VOID_PTR) || attr == A(ENGINE_DEVICEPROP);
}
// Every descriptor below `n` once, children first; returns n's index.
size_t writeNode(const BackendNode& n, json::Value& out, std::map<const BackendNode*, size_t>& seen) {
    const auto it = seen.find(&n);
    if (it != seen.end()) return it->second;
    json::Value attrs = json::Value::array();
    for (const auto& a : n.attrs) {
        if (isLocal(a.first, a.second.type)) continue;
        json::Value row = json::Value::array();
        row.append(json::Value::number(a.first));
        row.append(json::Value::number(a.second.type));
        if (a.second.type == T(BACKEND_DESCRIPTOR)) {
            json::Value kids = json::Value::array();
            for (const NodePtr& c : a.second.nodes) kids.append(json::Value::number(static_cast<double>(writeNode(*c, out, seen))));
            row.append(std::move(kids));
        } else {
            static const char* hex = "0123456789abcdef";
            std::string s;
            for (uint8_t b : a.second.bytes) { s += hex[b >> 4]; s += hex[b & 15]; }
            row.append(json::Value::string(std::move(s)));
        }
        attrs.append(std::move(row));
    }
    json::Value node = json::Value::object();
    node.set("type", json::Value::number(n.type));
    node.set("attributes", std::move(attrs));
    out.append(std::move(node));
    return seen[&n] = out.arr.size() - 1;
}
std::string writePlan(const BackendNode& config) {
    json::Value doc = document("plan"), nodes = json::Value::array();
    std::map<const BackendNode*, size_t> seen;
    writeNode(config, nodes, seen);
    doc.set("descriptors", std::move(nodes));
    return json::dump(doc);
}

cudnnStatus_t finalize(BackendNode& n);

// The engine configuration of a serialized plan, rebuilt through the checks every descriptor gets.
cudnnStatus_t readPlan(const std::string& s, NodePtr& config) {
    json::Value doc;
    if (cudnnStatus_t e = openDocument(s, "plan", doc)) return e;
    const json::Value* list = doc.find("descriptors");
    if (!list || !list->isArray()) return CUDNN_STATUS_BAD_PARAM;
    std::vector<NodePtr> nodes;
    for (const json::Value& v : list->arr) {
        const json::Value *type = v.find("type"), *attrs = v.find("attributes");
        if (!type || !attrs || !attrs->isArray()) return CUDNN_STATUS_BAD_PARAM;
        const NodePtr n = std::make_shared<BackendNode>(static_cast<cudnnBackendDescriptorType_t>(type->asInt64(-1)));
        for (const json::Value& row : attrs->arr) {
            if (!row.isArray() || row.arr.size() != 3) return CUDNN_STATUS_BAD_PARAM;
            const int name = static_cast<int>(row.arr[0].asInt64(-1)), t = static_cast<int>(row.arr[1].asInt64(-1));
            std::vector<uint8_t> bytes;
            std::vector<NodePtr> kids;
            int64_t count;
            if (t == T(BACKEND_DESCRIPTOR)) {
                for (const json::Value& k : row.arr[2].arr) {
                    const int64_t i = k.asInt64(-1);
                    if (i < 0 || i >= static_cast<int64_t>(nodes.size())) return CUDNN_STATUS_BAD_PARAM;
                    kids.push_back(nodes[static_cast<size_t>(i)]);
                }
                count = static_cast<int64_t>(kids.size());
            } else {
                const std::string h = row.arr[2].asString();
                auto digit = [](char c) { return c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : -1; };
                if (h.size() % (2 * typeSize(t)) || isLocal(name, t)) return CUDNN_STATUS_BAD_PARAM;
                for (size_t i = 0; i < h.size(); i += 2) {
                    if (digit(h[i]) < 0 || digit(h[i + 1]) < 0) return CUDNN_STATUS_BAD_PARAM;
                    bytes.push_back(static_cast<uint8_t>(digit(h[i]) * 16 + digit(h[i + 1])));
                }
                count = static_cast<int64_t>(bytes.size() / typeSize(t));
            }
            if (cudnnStatus_t e = setAttribute(*n, name, t, count, bytes.data(), std::move(kids))) return e;
        }
        if (cudnnStatus_t e = finalize(*n)) return e;
        nodes.push_back(n);
    }
    if (nodes.empty() || nodes.back()->type != D(ENGINECFG)) return CUDNN_STATUS_BAD_PARAM;
    config = nodes.back();
    return CUDNN_STATUS_SUCCESS;
}

// ── Finalizing ───────────────────────────────────────────────────────────────
const std::shared_ptr<GraphPlan>& graphOf(const BackendNode& config) { return config.node(A(ENGINECFG_ENGINE))->node(A(ENGINE_OPERATION_GRAPH))->graph; }

cudnnStatus_t checkSpatial(const BackendNode& n, int count, std::initializer_list<int> arrays) {
    const int64_t s = n.integer(count, 0);
    if (s < 1 || s > CUDNN_DIM_MAX - 2) return CUDNN_STATUS_BAD_PARAM;
    for (int a : arrays) if (n.attrs.at(a).count != s) return CUDNN_STATUS_BAD_PARAM;
    return CUDNN_STATUS_SUCCESS;
}
bool allAtLeast(const BackendNode& n, int attr, int64_t least) {
    for (int64_t v : n.integers(attr)) if (v < least) return false;
    return true;
}
cudnnStatus_t checkTensor(const BackendNode& n) {
    const auto type = n.mode(A(TENSOR_DATA_TYPE), CUDNN_DATA_FLOAT);
    const int bits = backendTypeBits(type);
    if (!bits) return CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE;
    const Dims dims = n.integers(A(TENSOR_DIMENSIONS)), strides = n.integers(A(TENSOR_STRIDES));
    if (dims.size() != strides.size() || !allAtLeast(n, A(TENSOR_DIMENSIONS), 1) || !allAtLeast(n, A(TENSOR_STRIDES), 1)) return CUDNN_STATUS_BAD_PARAM;
    const int64_t alignment = n.integer(A(TENSOR_BYTE_ALIGNMENT), 0), size = std::max(bits / 8, 1), vec = n.integer(A(TENSOR_VECTOR_COUNT), 1);
    if (alignment < 1 || alignment % size) return CUDNN_STATUS_BAD_PARAM;
    if (vec < 1) return CUDNN_STATUS_BAD_PARAM;
    if (vec != 1) {
        if (type != CUDNN_DATA_INT8 || (vec != 4 && vec != 32)) return CUDNN_STATUS_NOT_SUPPORTED;
        const int64_t d = n.integer(A(TENSOR_VECTORIZED_DIMENSION), -1);
        if (d < 0 || d >= static_cast<int64_t>(dims.size())) return CUDNN_STATUS_BAD_PARAM;
    }
    // sizes that would overflow an offset
    double span = static_cast<double>(vec);
    for (size_t d = 0; d < dims.size(); ++d) span += static_cast<double>(dims[d] - 1) * static_cast<double>(strides[d]) * static_cast<double>(vec);
    if (span * bits > 0x1p62) return CUDNN_STATUS_BAD_PARAM;
    const BackendTensor t = tensorOf(n);
    if (t.byValue && t.isVirtual) return CUDNN_STATUS_BAD_PARAM;
    if (t.byValue && t.count() != 1) return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    if (const BackendNode* r = n.node(A(TENSOR_RAGGED_OFFSET_DESC))) {
        const BackendTensor o = tensorOf(*r);
        if (o.type != CUDNN_DATA_INT32 && o.type != CUDNN_DATA_INT64) return CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE;
        if (t.isVirtual || vec != 1 || bits < 8 || o.isVirtual || o.ragged) return CUDNN_STATUS_NOT_SUPPORTED;
        if (o.count() != dims[0] + 1 || o.span() != o.count()) return CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH;
    }
    return CUDNN_STATUS_SUCCESS;
}
cudnnStatus_t checkResampleDescriptor(const BackendNode& n) {
    if (cudnnStatus_t e = checkSpatial(n, A(RESAMPLE_SPATIAL_DIMS), {A(RESAMPLE_STRIDES), A(RESAMPLE_WINDOW_DIMS), A(RESAMPLE_PRE_PADDINGS), A(RESAMPLE_POST_PADDINGS)})) return e;
    const auto mode = n.mode(A(RESAMPLE_MODE), CUDNN_RESAMPLE_NEAREST);
    const bool pool = mode != CUDNN_RESAMPLE_NEAREST && mode != CUDNN_RESAMPLE_BILINEAR;
    for (int name : {A(RESAMPLE_STRIDES), A(RESAMPLE_WINDOW_DIMS), A(RESAMPLE_PRE_PADDINGS), A(RESAMPLE_POST_PADDINGS)}) {
        const BackendAttr& a = n.attrs.at(name);
        const bool padding = name == A(RESAMPLE_PRE_PADDINGS) || name == A(RESAMPLE_POST_PADDINGS);
        for (size_t i = 0; i < static_cast<size_t>(a.count); ++i) {
            cudnnFraction_t f{0, 1};
            if (a.type == T(FRACTION)) f = at<cudnnFraction_t>(a, i);
            else f.numerator = at<int64_t>(a, i);
            if (f.denominator == 0) return CUDNN_STATUS_BAD_PARAM;
            if (!padding && (f.numerator > 0) != (f.denominator > 0)) return CUDNN_STATUS_BAD_PARAM;   // positive
            if (!padding && f.numerator == 0) return CUDNN_STATUS_BAD_PARAM;
            if (name != A(RESAMPLE_WINDOW_DIMS)) continue;
            if (pool && f.numerator % f.denominator) return CUDNN_STATUS_NOT_SUPPORTED;
            if (mode == CUDNN_RESAMPLE_BILINEAR && f.numerator != 2 * f.denominator) return CUDNN_STATUS_NOT_SUPPORTED;
        }
    }
    return CUDNN_STATUS_SUCCESS;
}
// The device a DEVICEPROP descriptor stands for.
cudnnStatus_t checkDevice(BackendNode& n) {
    int64_t id = 0;
    if (n.has(A(DEVICEPROP_JSON_REPRESENTATION))) {
        json::Value doc;
        if (cudnnStatus_t e = openDocument(textOf(n, A(DEVICEPROP_JSON_REPRESENTATION)), "device", doc)) return e;
        const json::Value* d = doc.find("device_id");
        id = d ? d->asInt64(-1) : -1;
    } else if (const BackendAttr* h = values(n, A(DEVICEPROP_HANDLE))) {
        const auto* c = at<cudnnHandle_t>(*h, 0);
        if (!c) return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
        id = c->deviceId;
    } else if (n.has(A(DEVICEPROP_DEVICE_ID))) {
        id = n.integer(A(DEVICEPROP_DEVICE_ID), 0);
    } else {
        return CUDNN_STATUS_BAD_PARAM;
    }
    if (id < 0) return CUDNN_STATUS_BAD_PARAM;
    n.attrs[A(DEVICEPROP_DEVICE_ID)] = one(T(INT32), static_cast<int32_t>(id));
    return CUDNN_STATUS_SUCCESS;
}
cudnnStatus_t checkPlan(BackendNode& n) {
    // the engine has no intermediate results to keep or to start from
    if (!n.integers(A(EXECUTION_PLAN_COMPUTED_INTERMEDIATE_UIDS)).empty() || !n.integers(A(EXECUTION_PLAN_RUN_ONLY_INTERMEDIATE_UIDS)).empty()) return CUDNN_STATUS_NOT_SUPPORTED;
    if (n.has(A(EXECUTION_PLAN_JSON_REPRESENTATION))) {
        // An engine configuration knows its device from its graph; a document does not.
        const BackendAttr* h = values(n, A(EXECUTION_PLAN_HANDLE));
        if ((!h || !at<cudnnHandle_t>(*h, 0)) && !n.node(A(EXECUTION_PLAN_DEVICEPROP))) return CUDNN_STATUS_BAD_PARAM;
        NodePtr config;
        if (cudnnStatus_t e = readPlan(textOf(n, A(EXECUTION_PLAN_JSON_REPRESENTATION)), config)) return e;
        BackendAttr a;
        a.type = T(BACKEND_DESCRIPTOR);
        a.count = 1;
        a.nodes = {config};
        n.attrs[A(EXECUTION_PLAN_ENGINE_CONFIG)] = std::move(a);
    }
    const BackendNode* config = n.node(A(EXECUTION_PLAN_ENGINE_CONFIG));
    if (!config) return CUDNN_STATUS_BAD_PARAM;
    if (const BackendNode* c = n.node(A(EXECUTION_PLAN_KERNEL_CACHE))) {
        std::lock_guard<std::mutex> lk(c->cache->mu);
        c->cache->keys.insert(graphOf(*config)->key);
    }
    return CUDNN_STATUS_SUCCESS;
}
cudnnStatus_t checkCache(BackendNode& n) {
    n.cache = std::make_shared<KernelCache>();
    if (!n.has(A(KERNEL_CACHE_JSON_REPRESENTATION))) return CUDNN_STATUS_SUCCESS;
    json::Value doc;
    if (cudnnStatus_t e = openDocument(textOf(n, A(KERNEL_CACHE_JSON_REPRESENTATION)), "kernel cache", doc)) return e;
    const json::Value* keys = doc.find("graphs");
    if (!keys || !keys->isArray()) return CUDNN_STATUS_BAD_PARAM;
    for (const json::Value& k : keys->arr) n.cache->keys.insert(k.asString());
    return CUDNN_STATUS_SUCCESS;
}
cudnnStatus_t checkRng(const BackendNode& n) {
    const double p = n.real(A(RNG_BERNOULLI_DIST_PROBABILITY), -1.0), lo = n.real(A(RNG_UNIFORM_DIST_MINIMUM), -1.0), hi = n.real(A(RNG_UNIFORM_DIST_MAXIMUM), -1.0),
                 sd = n.real(A(RNG_NORMAL_DIST_STANDARD_DEVIATION), -1.0);
    switch (n.mode(A(RNG_DISTRIBUTION), CUDNN_RNG_DISTRIBUTION_BERNOULLI)) {
    case CUDNN_RNG_DISTRIBUTION_BERNOULLI: return p >= 0.0 && p <= 1.0 ? CUDNN_STATUS_SUCCESS : CUDNN_STATUS_BAD_PARAM;
    case CUDNN_RNG_DISTRIBUTION_UNIFORM: return lo < hi ? CUDNN_STATUS_SUCCESS : CUDNN_STATUS_BAD_PARAM;
    default: return sd > 0.0 ? CUDNN_STATUS_SUCCESS : CUDNN_STATUS_BAD_PARAM;
    }
}

cudnnStatus_t finalize(BackendNode& n) {
    if (n.finalized) return CUDNN_STATUS_SUCCESS;
    if (n.type == D(KNOB_INFO) || n.type == D(LAYOUT_INFO) || n.type == D(INTERMEDIATE_INFO)) return CUDNN_STATUS_NOT_SUPPORTED;   // the library's to fill
    for (const Field& f : kFields) {
        if (f.desc != n.type || n.has(f.attr)) continue;
        if (f.kind == Req) return CUDNN_STATUS_BAD_PARAM;
        if (f.kind == Opt && !std::isnan(f.def)) n.attrs[f.attr] = scalar(f.type, f.def);
    }
    for (const auto& a : n.attrs) for (const NodePtr& c : a.second.nodes) if (!c->finalized) return CUDNN_STATUS_BAD_PARAM_NOT_FINALIZED;
    cudnnStatus_t e = CUDNN_STATUS_SUCCESS;
    switch (n.type) {
    case D(CONVOLUTION):
        e = checkSpatial(n, A(CONVOLUTION_SPATIAL_DIMS), {A(CONVOLUTION_DILATIONS), A(CONVOLUTION_FILTER_STRIDES), A(CONVOLUTION_PRE_PADDINGS), A(CONVOLUTION_POST_PADDINGS)});
        if (!e && !(allAtLeast(n, A(CONVOLUTION_DILATIONS), 1) && allAtLeast(n, A(CONVOLUTION_FILTER_STRIDES), 1) && allAtLeast(n, A(CONVOLUTION_PRE_PADDINGS), 0) &&
                    allAtLeast(n, A(CONVOLUTION_POST_PADDINGS), 0))) e = CUDNN_STATUS_BAD_PARAM;
        break;
    case D(TENSOR): e = checkTensor(n); break;
    case D(RESAMPLE): e = checkResampleDescriptor(n); break;
    case D(RNG): e = checkRng(n); break;
    case D(OPERATIONGRAPH): {
        auto g = std::make_shared<GraphPlan>();
        e = buildGraph(n.attrs.at(A(OPERATIONGRAPH_OPS)).nodes, *g);
        if (!e) n.graph = std::move(g);
        break;
    }
    case D(ENGINE):
        if (n.integer(A(ENGINE_GLOBAL_INDEX), 0) != 0 || n.integer(A(ENGINE_SM_COUNT_TARGET), 1) < 1) e = CUDNN_STATUS_BAD_PARAM;
        break;
    case D(ENGINECFG): if (n.nodeCount(A(ENGINECFG_KNOB_CHOICES))) e = CUDNN_STATUS_NOT_SUPPORTED; break;
    case D(ENGINEHEUR): if (n.integer(A(ENGINEHEUR_SM_COUNT_TARGET), 1) < 1) e = CUDNN_STATUS_BAD_PARAM; break;
    case D(EXECUTION_PLAN): e = checkPlan(n); break;
    case D(VARIANT_PACK):
        if (n.attrs.at(A(VARIANT_PACK_UNIQUE_IDS)).count != n.attrs.at(A(VARIANT_PACK_DATA_POINTERS)).count) e = CUDNN_STATUS_BAD_PARAM;
        break;
    case D(KERNEL_CACHE): e = checkCache(n); break;
    case D(DEVICEPROP): e = checkDevice(n); break;
    default: if (isOperation(n.type)) e = checkOperation(n); break;
    }
    n.finalized = e == CUDNN_STATUS_SUCCESS;
    return e;
}

// ── What the library computes ────────────────────────────────────────────────
// The configuration of the one engine there is, on a graph.
cudnnStatus_t engineConfig(const NodePtr& graph, NodePtr& config) {
    const NodePtr engine = std::make_shared<BackendNode>(D(ENGINE));
    config = std::make_shared<BackendNode>(D(ENGINECFG));
    const int64_t index = 0;
    if (cudnnStatus_t e = setAttribute(*engine, A(ENGINE_OPERATION_GRAPH), T(BACKEND_DESCRIPTOR), 1, nullptr, {graph})) return e;
    if (cudnnStatus_t e = setAttribute(*engine, A(ENGINE_GLOBAL_INDEX), T(INT64), 1, &index, {})) return e;
    if (cudnnStatus_t e = finalize(*engine)) return e;
    if (cudnnStatus_t e = setAttribute(*config, A(ENGINECFG_ENGINE), T(BACKEND_DESCRIPTOR), 1, nullptr, {engine})) return e;
    return finalize(*config);
}
// A finalized descriptor's attribute: as set, or computed.
cudnnStatus_t readAttribute(const BackendNode& n, const Field& f, BackendAttr& a) {
    a.type = static_cast<cudnnBackendAttributeType_t>(f.type);
    switch (f.attr) {
    case A(ENGINE_BEHAVIOR_NOTE): a = one(f.type, static_cast<int32_t>(CUDNN_BEHAVIOR_NOTE_SUPPORTS_CUDA_GRAPH_NATIVE_API)); break;
    case A(OPERATIONGRAPH_ENGINE_GLOBAL_COUNT): a = one(f.type, int64_t(1)); break;
    case A(ENGINECFG_WORKSPACE_SIZE): case A(EXECUTION_PLAN_WORKSPACE_SIZE): a = one(f.type, int64_t(0)); break;
    case A(ENGINECFG_SHARED_MEMORY_USED): a = one(f.type, int32_t(0)); break;
    case A(ENGINEHEUR_RESULTS): {
        NodePtr config;
        if (cudnnStatus_t e = engineConfig(n.attrs.at(A(ENGINEHEUR_OPERATION_GRAPH)).nodes[0], config)) return e;
        a.nodes = {config};
        a.count = 1;
        break;
    }
    case A(EXECUTION_PLAN_JSON_REPRESENTATION): a = text(writePlan(*n.node(A(EXECUTION_PLAN_ENGINE_CONFIG)))); break;
    case A(DEVICEPROP_JSON_REPRESENTATION): {
        json::Value doc = document("device");
        doc.set("device_id", json::Value::number(static_cast<double>(n.integer(A(DEVICEPROP_DEVICE_ID), 0))));
        a = text(json::dump(doc));
        break;
    }
    case A(KERNEL_CACHE_JSON_REPRESENTATION): {
        json::Value doc = document("kernel cache"), keys = json::Value::array();
        std::lock_guard<std::mutex> lk(n.cache->mu);
        for (const std::string& k : n.cache->keys) keys.append(json::Value::string(k));
        doc.set("graphs", std::move(keys));
        a = text(json::dump(doc));
        break;
    }
    default: {
        const auto it = n.attrs.find(f.attr);
        if (it != n.attrs.end()) a = it->second;   // otherwise empty: not set, or a list this engine has nothing for
    }
    }
    return CUDNN_STATUS_SUCCESS;
}

// ── Executing ────────────────────────────────────────────────────────────────
struct GraphCall {   // what a CUDA graph's node runs
    std::shared_ptr<const GraphPlan> graph;
    PlanBinding binding;
};
void runGraphCall(void* p) {
    const GraphCall& c = *static_cast<GraphCall*>(p);
    VGRE_DNN_BACKEND_OPERANDS(vgre_dnn::binding(&c.binding));
    const cudnnStatus_t e = executeGraph(*c.graph, c.binding);
    if (e != CUDNN_STATUS_SUCCESS) VGRE_LOG_ERROR("cuDNN", std::string("a plan in a CUDA graph failed: ") + cudnnGetErrorString(e));
}
cudnnStatus_t planOf(cudnnHandle_t handle, cudnnBackendDescriptor_t plan, cudnnBackendDescriptor_t pack, std::shared_ptr<const GraphPlan>& graph, NodePtr& vp) {
    if (!handle) return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    const NodePtr p = backendNode(plan);
    vp = backendNode(pack);
    if (!p || !vp) return CUDNN_STATUS_BAD_PARAM;
    if (p->type != D(EXECUTION_PLAN) || vp->type != D(VARIANT_PACK)) return CUDNN_STATUS_BAD_PARAM_DESCRIPTOR_TYPE;
    if (!p->finalized || !vp->finalized) return CUDNN_STATUS_BAD_PARAM_NOT_FINALIZED;
    graph = graphOf(*p->node(A(EXECUTION_PLAN_ENGINE_CONFIG)));
    return CUDNN_STATUS_SUCCESS;
}
cudnnStatus_t graphCall(cudnnHandle_t handle, cudnnBackendDescriptor_t plan, cudnnBackendDescriptor_t pack, std::shared_ptr<GraphCall>& c) {
    NodePtr vp;
    c = std::make_shared<GraphCall>();
    if (cudnnStatus_t e = planOf(handle, plan, pack, c->graph, vp)) return e;
    return bindPlan(*c->graph, *vp, true, c->binding);
}
vgre::core::RuntimeEngine& engine() { return vgre::core::RuntimeEngine::instance(); }
vgre::core::GraphNode callNode(const std::shared_ptr<GraphCall>& c) {
    vgre::core::GraphNode node;
    node.type = vgre::core::GraphNodeType::HOST;
    node.hostFn = runGraphCall;
    node.hostUserData = c.get();
    node.hostOwner = c;
    return node;
}
cudnnStatus_t addNode(vgre::GraphId graph, const std::vector<uint64_t>& deps, const std::shared_ptr<GraphCall>& c, uint64_t& node) {
    return engine().graphAddHostNode(graph, runGraphCall, c.get(), deps, node, c) == vgre::VGREResult::SUCCESS ? CUDNN_STATUS_SUCCESS : CUDNN_STATUS_BAD_PARAM;
}
vgre::GraphId graphId(struct CUgraph_st* g) { return static_cast<vgre::GraphId>(reinterpret_cast<uintptr_t>(g)); }

}  // namespace

extern "C" {

cudnnStatus_t cudnnBackendCreateDescriptor(cudnnBackendDescriptorType_t descriptorType, cudnnBackendDescriptor_t* descriptor) {
    VGRE_DNN_BACKEND_OPERANDS(vgre_dnn::hostData(descriptor));
    if (!descriptor) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM_NULL_POINTER);
    const int t = static_cast<int>(descriptorType);
    if (t < 0 || t > D(OPERATION_SDPA_BWD)) return vgre_dnn::done(__func__, CUDNN_STATUS_NOT_SUPPORTED);
    auto h = std::make_unique<Handle>();
    h->node = std::make_shared<BackendNode>(descriptorType);
    std::lock_guard<std::mutex> lk(registry().mu);
    registry().live.insert(h.get());
    *descriptor = h.release();
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}

cudnnStatus_t cudnnBackendDestroyDescriptor(cudnnBackendDescriptor_t descriptor) {
    VGRE_DNN_BACKEND_OPERANDS(vgre_dnn::backend(descriptor));
    if (!descriptor) return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
    std::unique_ptr<Handle> h;   // freed after the lock
    std::lock_guard<std::mutex> lk(registry().mu);
    if (!registry().live.erase(descriptor)) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    h.reset(static_cast<Handle*>(descriptor));
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}

// Deprecated in cuDNN: a created descriptor is initialized. Empties the descriptor; whatever it was
// set into keeps the old content.
cudnnStatus_t cudnnBackendInitialize(cudnnBackendDescriptor_t descriptor) {
    VGRE_DNN_BACKEND_OPERANDS(vgre_dnn::backend(descriptor));
    const NodePtr n = backendNode(descriptor);
    return vgre_dnn::done(__func__, n && rebind(descriptor, std::make_shared<BackendNode>(n->type)) ? CUDNN_STATUS_SUCCESS : CUDNN_STATUS_BAD_PARAM);
}

cudnnStatus_t cudnnBackendFinalize(cudnnBackendDescriptor_t descriptor) {
    VGRE_DNN_BACKEND_OPERANDS(vgre_dnn::backend(descriptor));
    const NodePtr n = backendNode(descriptor);
    return vgre_dnn::done(__func__, n ? finalize(*n) : CUDNN_STATUS_BAD_PARAM);
}

cudnnStatus_t cudnnBackendSetAttribute(cudnnBackendDescriptor_t descriptor, cudnnBackendAttributeName_t attributeName, cudnnBackendAttributeType_t attributeType,
                                       int64_t elementCount, const void* arrayOfElements) {
    VGRE_DNN_BACKEND_OPERANDS(vgre_dnn::backend(descriptor), vgre_dnn::hostData(arrayOfElements));
    const NodePtr n = backendNode(descriptor);
    if (!n || elementCount < 0) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    if (elementCount && !arrayOfElements) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM_NULL_POINTER);
    std::vector<NodePtr> nodes;
    if (attributeType == T(BACKEND_DESCRIPTOR))
        for (int64_t i = 0; i < elementCount; ++i) {
            nodes.push_back(backendNode(static_cast<const cudnnBackendDescriptor_t*>(arrayOfElements)[i]));
            if (!nodes.back()) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
        }
    return vgre_dnn::done(__func__, setAttribute(*n, attributeName, attributeType, elementCount, arrayOfElements, std::move(nodes)));
}

cudnnStatus_t cudnnBackendGetAttribute(const cudnnBackendDescriptor_t descriptor, cudnnBackendAttributeName_t attributeName, cudnnBackendAttributeType_t attributeType,
                                       int64_t requestedElementCount, int64_t* elementCount, void* arrayOfElements) {
    VGRE_DNN_BACKEND_OPERANDS(vgre_dnn::backend(descriptor), vgre_dnn::hostData(elementCount), vgre_dnn::hostData(arrayOfElements));
    const NodePtr n = backendNode(descriptor);
    if (!n || requestedElementCount < 0) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    if (!n->finalized) return vgre_dnn::done(__func__, CUDNN_STATUS_NOT_INITIALIZED);
    // A null array asks how many elements there are, whatever count was requested.
    if (requestedElementCount && !arrayOfElements && !elementCount) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM_NULL_POINTER);
    Field f;
    if (!findField(n->type, attributeName, f)) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);

    // Two questions about a descriptor the caller passes in: a positive count is a yes.
    if (f.attr == A(KERNEL_CACHE_IS_ENGINECFG_KERNEL_CACHED) || f.attr == A(OPERATIONGRAPH_IS_SAME_TOPOLOGY)) {
        if (attributeType != f.type) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM_ATTRIBUTE_TYPE);
        if (requestedElementCount != 1 || !elementCount || !arrayOfElements) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
        const NodePtr other = backendNode(*static_cast<const cudnnBackendDescriptor_t*>(arrayOfElements));
        if (!other || !childFits(f, other->type)) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM_DESCRIPTOR_TYPE);
        if (!other->finalized) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM_NOT_FINALIZED);
        if (f.attr == A(OPERATIONGRAPH_IS_SAME_TOPOLOGY)) {
            *elementCount = other->graph->key == n->graph->key;
        } else {
            std::lock_guard<std::mutex> lk(n->cache->mu);
            *elementCount = static_cast<int64_t>(n->cache->keys.count(graphOf(*other)->key));
        }
        return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
    }

    BackendAttr a;
    if (cudnnStatus_t e = readAttribute(*n, f, a)) return vgre_dnn::done(__func__, e);
    if (a.count == 0 && (attributeType == f.type || attributeType == f.alt)) a.type = attributeType;
    const bool reals = (a.type == T(FLOAT) || a.type == T(DOUBLE)) && (attributeType == T(FLOAT) || attributeType == T(DOUBLE));
    if (a.type != attributeType && !reals) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM_ATTRIBUTE_TYPE);
    const int64_t m = arrayOfElements ? std::min(requestedElementCount, a.count) : 0;
    if (attributeType == T(BACKEND_DESCRIPTOR)) {   // the caller's own descriptors take the content
        const auto* out = static_cast<const cudnnBackendDescriptor_t*>(arrayOfElements);
        for (int64_t i = 0; i < m; ++i) {
            const NodePtr old = backendNode(out[i]);
            if (!old) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
            if (old->type != a.nodes[static_cast<size_t>(i)]->type) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM_DESCRIPTOR_TYPE);
        }
        for (int64_t i = 0; i < m; ++i) if (!rebind(out[i], a.nodes[static_cast<size_t>(i)])) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    } else if (a.type != attributeType) {
        for (int64_t i = 0; i < m; ++i) {
            if (attributeType == T(FLOAT)) static_cast<float*>(arrayOfElements)[i] = static_cast<float>(realAt(a, static_cast<size_t>(i)));
            else static_cast<double*>(arrayOfElements)[i] = realAt(a, static_cast<size_t>(i));
        }
    } else if (m) {
        std::memcpy(arrayOfElements, a.bytes.data(), static_cast<size_t>(m) * typeSize(a.type));
    }
    if (elementCount) *elementCount = a.count;
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}

cudnnStatus_t cudnnBackendExecute(cudnnHandle_t handle, cudnnBackendDescriptor_t executionPlan, cudnnBackendDescriptor_t variantPack) {
    VGRE_LIBRARY_PLACE(turn, handle ? handle->stream : nullptr, CUDNN_STATUS_EXECUTION_FAILED_CUDART);
    VGRE_DNN_BACKEND_OPERANDS(vgre_dnn::backend(handle), vgre_dnn::backend(executionPlan), vgre_dnn::pack(variantPack));
    const auto stream = static_cast<vgre::StreamId>(handle ? reinterpret_cast<uintptr_t>(handle->stream) : 0);
    if (turn == vgre::api::LibraryTurn::Record) {
        // recorded after what the stream captured so far
        std::shared_ptr<GraphCall> c;
        if (cudnnStatus_t e = graphCall(handle, executionPlan, variantPack, c)) return vgre_dnn::done(__func__, e);
        bool captured = false;
        return vgre_dnn::done(__func__, engine().captureNode(stream, callNode(c), captured) == vgre::VGREResult::SUCCESS ? CUDNN_STATUS_SUCCESS : CUDNN_STATUS_EXECUTION_FAILED_CUDART);
    }
    std::shared_ptr<const GraphPlan> graph;
    NodePtr vp;
    PlanBinding b;
    if (cudnnStatus_t e = planOf(handle, executionPlan, variantPack, graph, vp)) return vgre_dnn::done(__func__, e);
    if (cudnnStatus_t e = bindPlan(*graph, *vp, false, b)) return vgre_dnn::done(__func__, e);
    return vgre_dnn::done(__func__, executeGraph(*graph, b));
}

cudnnStatus_t cudnnBackendPopulateCudaGraph(cudnnHandle_t handle, cudnnBackendDescriptor_t executionPlan, cudnnBackendDescriptor_t variantPack, struct CUgraph_st* graph) {
    // the node syncs the pack's memory when it runs
    VGRE_DNN_BACKEND_OPERANDS(vgre_dnn::backend(handle), vgre_dnn::backend(executionPlan), vgre_dnn::backend(variantPack), vgre_dnn::backend(graph));
    std::shared_ptr<GraphCall> c;
    if (cudnnStatus_t e = graphCall(handle, executionPlan, variantPack, c)) return vgre_dnn::done(__func__, e);
    uint64_t node = 0;
    return vgre_dnn::done(__func__, addNode(graphId(graph), {}, c, node));
}

// Gives the node of a graph this plan (or one of the same topology) was put into new tensors.
cudnnStatus_t cudnnBackendUpdateCudaGraph(cudnnHandle_t handle, cudnnBackendDescriptor_t executionPlan, cudnnBackendDescriptor_t variantPack, struct CUgraph_st* graph) {
    VGRE_DNN_BACKEND_OPERANDS(vgre_dnn::backend(handle), vgre_dnn::backend(executionPlan), vgre_dnn::backend(variantPack), vgre_dnn::backend(graph));
    std::shared_ptr<GraphCall> c;
    if (cudnnStatus_t e = graphCall(handle, executionPlan, variantPack, c)) return vgre_dnn::done(__func__, e);
    std::vector<vgre::core::GraphNode> nodes;
    vgre::core::GraphManager* graphs = engine().graphs();
    if (!graphs || graphs->getGraphNodes(graphId(graph), nodes) != vgre::VGREResult::SUCCESS) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    const vgre::core::GraphNode* found = nullptr;
    for (const auto& n : nodes) {
        if (n.hostFn != runGraphCall) continue;
        if (found) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM_CUDA_GRAPH_MISMATCH);   // which of them?
        found = &n;
    }
    if (!found || static_cast<const GraphCall*>(found->hostUserData)->graph->key != c->graph->key) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM_CUDA_GRAPH_MISMATCH);
    return vgre_dnn::done(__func__, graphs->setNode(found->nodeId, callNode(c)) == vgre::VGREResult::SUCCESS ? CUDNN_STATUS_SUCCESS : CUDNN_STATUS_BAD_PARAM);
}

}  // extern "C"
