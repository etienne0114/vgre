// cuDNN's fused operations: batch normalization split around a convolution, so that its scale and
// bias are applied to the next convolution's input and its statistics taken from the last one's
// output.
//
//   SCALE_BIAS_ACTIVATION_CONV_BNSTATS   y = conv(act(x * eqscale + eqbias), w); per channel of y,
//                                        its sum and its sum of squares
//   SCALE_BIAS_ACTIVATION_WGRAD          dw = the filter gradient with act(x * eqscale + eqbias) as x
//   BN_FINALIZE_STATISTICS_TRAINING      from the sums over `accumulation count` values: mean, var;
//                                        eqscale = scale / sqrt(var + eps), eqbias = bias - mean *
//                                        eqscale; the running and saved statistics
//   BN_FINALIZE_STATISTICS_INFERENCE     eqscale and eqbias from the running statistics
// The other three of cudnnFusedOps_t are reserved in NVIDIA's header: cudnnMakeFusedOpsPlan refuses them.
//
// A constant pack keeps copies of the descriptors; a plan keeps the constant pack it was made from.

#include "cudnn_internal.h"

#include <map>

namespace {

constexpr int kPointers = CUDNN_PTR_BN_DBIAS + 1;
constexpr int kConstLabels = CUDNN_PARAM_BN_DBIAS_PLACEHOLDER + 1;
enum class Kind { Tensor, Filter, Conv, Activation, Mode, Placeholder };

Kind kindOf(int label) {
    switch (label) {
    case CUDNN_PARAM_XDESC: case CUDNN_PARAM_BN_EQSCALEBIAS_DESC: case CUDNN_PARAM_YDESC: case CUDNN_PARAM_DYDESC:
    case CUDNN_PARAM_YSTATS_DESC: case CUDNN_PARAM_BN_SCALEBIAS_MEANVAR_DESC: case CUDNN_PARAM_ZDESC:
    case CUDNN_PARAM_BN_Z_EQSCALEBIAS_DESC: case CUDNN_PARAM_ACTIVATION_BITMASK_DESC: case CUDNN_PARAM_DXDESC: case CUDNN_PARAM_DZDESC:
        return Kind::Tensor;
    case CUDNN_PARAM_WDESC: case CUDNN_PARAM_DWDESC: return Kind::Filter;
    case CUDNN_PARAM_CONV_DESC: return Kind::Conv;
    case CUDNN_PARAM_ACTIVATION_DESC: return Kind::Activation;
    case CUDNN_PARAM_BN_MODE: return Kind::Mode;
    default: return Kind::Placeholder;
    }
}
// The pointer each placeholder stands for.
const std::map<int, int>& pointerOf() {
    static const std::map<int, int> m = {
        {CUDNN_PARAM_XDATA_PLACEHOLDER, CUDNN_PTR_XDATA}, {CUDNN_PARAM_BN_EQSCALE_PLACEHOLDER, CUDNN_PTR_BN_EQSCALE},
        {CUDNN_PARAM_BN_EQBIAS_PLACEHOLDER, CUDNN_PTR_BN_EQBIAS}, {CUDNN_PARAM_WDATA_PLACEHOLDER, CUDNN_PTR_WDATA},
        {CUDNN_PARAM_DWDATA_PLACEHOLDER, CUDNN_PTR_DWDATA}, {CUDNN_PARAM_YDATA_PLACEHOLDER, CUDNN_PTR_YDATA},
        {CUDNN_PARAM_DYDATA_PLACEHOLDER, CUDNN_PTR_DYDATA}, {CUDNN_PARAM_YSUM_PLACEHOLDER, CUDNN_PTR_YSUM},
        {CUDNN_PARAM_YSQSUM_PLACEHOLDER, CUDNN_PTR_YSQSUM}, {CUDNN_PARAM_BN_SCALE_PLACEHOLDER, CUDNN_PTR_BN_SCALE},
        {CUDNN_PARAM_BN_BIAS_PLACEHOLDER, CUDNN_PTR_BN_BIAS}, {CUDNN_PARAM_BN_SAVED_MEAN_PLACEHOLDER, CUDNN_PTR_BN_SAVED_MEAN},
        {CUDNN_PARAM_BN_SAVED_INVSTD_PLACEHOLDER, CUDNN_PTR_BN_SAVED_INVSTD},
        {CUDNN_PARAM_BN_RUNNING_MEAN_PLACEHOLDER, CUDNN_PTR_BN_RUNNING_MEAN},
        {CUDNN_PARAM_BN_RUNNING_VAR_PLACEHOLDER, CUDNN_PTR_BN_RUNNING_VAR}, {CUDNN_PARAM_ZDATA_PLACEHOLDER, CUDNN_PTR_ZDATA},
        {CUDNN_PARAM_BN_Z_EQSCALE_PLACEHOLDER, CUDNN_PTR_BN_Z_EQSCALE}, {CUDNN_PARAM_BN_Z_EQBIAS_PLACEHOLDER, CUDNN_PTR_BN_Z_EQBIAS},
        {CUDNN_PARAM_ACTIVATION_BITMASK_PLACEHOLDER, CUDNN_PTR_ACTIVATION_BITMASK}, {CUDNN_PARAM_DXDATA_PLACEHOLDER, CUDNN_PTR_DXDATA},
        {CUDNN_PARAM_DZDATA_PLACEHOLDER, CUDNN_PTR_DZDATA}, {CUDNN_PARAM_BN_DSCALE_PLACEHOLDER, CUDNN_PTR_BN_DSCALE},
        {CUDNN_PARAM_BN_DBIAS_PLACEHOLDER, CUDNN_PTR_BN_DBIAS}};
    return m;
}
bool knownOp(cudnnFusedOps_t o) { return o >= CUDNN_FUSED_SCALE_BIAS_ACTIVATION_CONV_BNSTATS && o <= CUDNN_FUSED_DACTIVATION_FORK_DBATCHNORM; }
size_t count(const TensorDesc& d) { return static_cast<size_t>(d.n) * d.c * d.h * d.w; }

}  // namespace

struct cudnnFusedOpsConstParamStruct {
    cudnnFusedOps_t ops = CUDNN_FUSED_SCALE_BIAS_ACTIVATION_CONV_BNSTATS;
    std::map<int, TensorDesc> tensors;
    std::map<int, FilterDesc> filters;
    std::map<int, int> values;   // the mode and the placeholders
    bool hasConv = false, hasAct = false;
    ConvDesc conv;
    ActDesc act;

    TensorDesc* tensor(int l) { auto it = tensors.find(l); return it == tensors.end() ? nullptr : &it->second; }
    FilterDesc* filter(int l) { auto it = filters.find(l); return it == filters.end() ? nullptr : &it->second; }
    int value(int l) const { auto it = values.find(l); return it == values.end() ? 0 : it->second; }
};
struct cudnnFusedOpsVariantParamStruct {
    cudnnFusedOps_t ops = CUDNN_FUSED_SCALE_BIAS_ACTIVATION_CONV_BNSTATS;
    void* ptr[kPointers] = {nullptr};
    size_t workspaceSize = 0;
    int64_t accumulation = 0;
    double factor = 0.0, epsilon = 0.0;
};
struct cudnnFusedOpsPlanStruct {
    cudnnFusedOps_t ops = CUDNN_FUSED_SCALE_BIAS_ACTIVATION_CONV_BNSTATS;
    bool made = false;
    cudnnFusedOpsConstParamStruct c;
};

VGRE_COPIED_ARGUMENT(cudnnFusedOpsVariantParamStruct);
VGRE_COPIED_ARGUMENT(cudnnFusedOpsPlanStruct);

vgre_dnn::PointersOperand vgre_dnn::fused(cudnnFusedOpsVariantParamPack_t p) {
    return p ? PointersOperand{p->ptr, kPointers} : PointersOperand{nullptr, 0};
}

namespace {

// act(x * eqscale + eqbias) in float, packed: what the convolution or its gradient reads.
cudnnStatus_t scaled(cudnnFusedOpsConstParamStruct& c, const cudnnFusedOpsVariantParamStruct& v, TensorDesc& desc, std::vector<float>& out) {
    TensorDesc* x = c.tensor(CUDNN_PARAM_XDESC);
    TensorDesc* eq = c.tensor(CUDNN_PARAM_BN_EQSCALEBIAS_DESC);
    const void* scale = c.value(CUDNN_PARAM_BN_EQSCALE_PLACEHOLDER) ? v.ptr[CUDNN_PTR_BN_EQSCALE] : nullptr;
    const void* bias = c.value(CUDNN_PARAM_BN_EQBIAS_PLACEHOLDER) ? v.ptr[CUDNN_PTR_BN_EQBIAS] : nullptr;
    DnnStage st(DnnStage::kFloats);
    const float* xs = static_cast<const float*>(st.in(x, v.ptr[CUDNN_PTR_XDATA]));
    const float* ss = static_cast<const float*>(st.in(eq, scale));
    const float* bs = static_cast<const float*>(st.in(eq, bias));
    if (st.status() != CUDNN_STATUS_SUCCESS) return st.status();
    out.resize(count(*x));
    const size_t cells = static_cast<size_t>(x->h) * x->w;
    for (size_t e = 0; e < out.size(); ++e) {
        const size_t k = e / cells % x->c;
        float r = xs[e];
        if (ss) r *= ss[k];
        if (bs) r += bs[k];
        out[e] = c.hasAct ? applyActivation(r, c.act) : r;
    }
    int dims[kDnnDimMax], str[kDnnDimMax];
    const int nb = dnnTensorShape(x, dims, str);
    return dnnSetTensor(&desc, CUDNN_DATA_FLOAT, CUDNN_TENSOR_NCHW, nb, dims, nullptr);
}

cudnnStatus_t convStats(cudnnHandle_t h, cudnnFusedOpsConstParamStruct& c, const cudnnFusedOpsVariantParamStruct& v) {
    TensorDesc xf, yf, *y = c.tensor(CUDNN_PARAM_YDESC);
    std::vector<float> x;
    if (cudnnStatus_t e = scaled(c, v, xf, x)) return e;
    FilterDesc wf = *c.filter(CUDNN_PARAM_WDESC);
    int dims[kDnnDimMax], str[kDnnDimMax];
    const int nb = dnnTensorShape(y, dims, str);
    if (cudnnStatus_t e = dnnSetTensor(&yf, CUDNN_DATA_FLOAT, CUDNN_TENSOR_NCHW, nb, dims, nullptr)) return e;
    const float one = 1.0f, zero = 0.0f;
    std::vector<float> r(count(yf));
    if (cudnnStatus_t e = cudnnConvolutionForward(h, &one, &xf, x.data(), &wf, v.ptr[CUDNN_PTR_WDATA], &c.conv,
                                                  CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM, nullptr, 0, &zero, &yf, r.data()))
        return e;
    dnnForEach(nb, dims, str, [&](long long e, long long off) { dnnStore(y->dtype, v.ptr[CUDNN_PTR_YDATA], off, r[e]); });
    void* sum = c.value(CUDNN_PARAM_YSUM_PLACEHOLDER) ? v.ptr[CUDNN_PTR_YSUM] : nullptr;
    void* sq = c.value(CUDNN_PARAM_YSQSUM_PLACEHOLDER) ? v.ptr[CUDNN_PTR_YSQSUM] : nullptr;
    const TensorDesc* stats = c.tensor(CUDNN_PARAM_YSTATS_DESC);
    const size_t cells = static_cast<size_t>(yf.h) * yf.w;
    for (int k = 0; k < yf.c && (sum || sq); ++k) {
        double s = 0.0, s2 = 0.0;
        for (int n = 0; n < yf.n; ++n)
            for (size_t i = 0; i < cells; ++i) {
                const double q = r[(static_cast<size_t>(n) * yf.c + k) * cells + i];
                s += q;
                s2 += q * q;
            }
        if (sum) dnnStore(stats->dtype, sum, k, s);
        if (sq) dnnStore(stats->dtype, sq, k, s2);
    }
    return CUDNN_STATUS_SUCCESS;
}

cudnnStatus_t filterGradient(cudnnHandle_t h, cudnnFusedOpsConstParamStruct& c, const cudnnFusedOpsVariantParamStruct& v) {
    TensorDesc xf;
    std::vector<float> x;
    if (cudnnStatus_t e = scaled(c, v, xf, x)) return e;
    const float one = 1.0f, zero = 0.0f;
    return cudnnConvolutionBackwardFilter(h, &one, &xf, x.data(), c.tensor(CUDNN_PARAM_DYDESC), v.ptr[CUDNN_PTR_DYDATA], &c.conv,
                                          CUDNN_CONVOLUTION_BWD_FILTER_ALGO_0, nullptr, 0, &zero, c.filter(CUDNN_PARAM_DWDESC),
                                          v.ptr[CUDNN_PTR_DWDATA]);
}

cudnnStatus_t finalize(cudnnFusedOpsConstParamStruct& c, const cudnnFusedOpsVariantParamStruct& v, bool training) {
    const TensorDesc* bn = c.tensor(CUDNN_PARAM_BN_SCALEBIAS_MEANVAR_DESC);
    const TensorDesc* eq = c.tensor(CUDNN_PARAM_BN_EQSCALEBIAS_DESC);
    const TensorDesc* stats = training ? c.tensor(CUDNN_PARAM_YSTATS_DESC) : nullptr;
    auto ptr = [&](int param, int p) { return c.value(param) ? v.ptr[p] : nullptr; };
    const void* scale = ptr(CUDNN_PARAM_BN_SCALE_PLACEHOLDER, CUDNN_PTR_BN_SCALE);
    const void* bias = ptr(CUDNN_PARAM_BN_BIAS_PLACEHOLDER, CUDNN_PTR_BN_BIAS);
    void* runMean = ptr(CUDNN_PARAM_BN_RUNNING_MEAN_PLACEHOLDER, CUDNN_PTR_BN_RUNNING_MEAN);
    void* runVar = ptr(CUDNN_PARAM_BN_RUNNING_VAR_PLACEHOLDER, CUDNN_PTR_BN_RUNNING_VAR);
    void* eqScale = ptr(CUDNN_PARAM_BN_EQSCALE_PLACEHOLDER, CUDNN_PTR_BN_EQSCALE);
    void* eqBias = ptr(CUDNN_PARAM_BN_EQBIAS_PLACEHOLDER, CUDNN_PTR_BN_EQBIAS);
    void* saveMean = ptr(CUDNN_PARAM_BN_SAVED_MEAN_PLACEHOLDER, CUDNN_PTR_BN_SAVED_MEAN);
    void* saveInv = ptr(CUDNN_PARAM_BN_SAVED_INVSTD_PLACEHOLDER, CUDNN_PTR_BN_SAVED_INVSTD);
    if (!(v.epsilon >= CUDNN_BN_MIN_EPSILON) || (training && v.accumulation < 1)) return CUDNN_STATUS_BAD_PARAM;
    const double n = static_cast<double>(v.accumulation), f = v.factor;
    for (int k = 0; k < bn->c; ++k) {
        double mean, var;
        if (training) {
            mean = dnnLoad(stats->dtype, v.ptr[CUDNN_PTR_YSUM], k) / n;
            var = std::max(dnnLoad(stats->dtype, v.ptr[CUDNN_PTR_YSQSUM], k) / n - mean * mean, 0.0);
        } else {
            mean = dnnLoad(bn->dtype, runMean, k);
            var = dnnLoad(bn->dtype, runVar, k);
        }
        const double inv = 1.0 / std::sqrt(var + v.epsilon);
        const double s = (scale ? dnnLoad(bn->dtype, scale, k) : 1.0) * inv;
        if (eqScale) dnnStore(eq->dtype, eqScale, k, s);
        if (eqBias) dnnStore(eq->dtype, eqBias, k, (bias ? dnnLoad(bn->dtype, bias, k) : 0.0) - mean * s);
        if (!training) continue;
        const double unbiased = n > 1.0 ? var * n / (n - 1.0) : var;
        if (runMean) dnnStore(bn->dtype, runMean, k, f * mean + (f != 1.0 ? (1.0 - f) * dnnLoad(bn->dtype, runMean, k) : 0.0));
        if (runVar) dnnStore(bn->dtype, runVar, k, f * unbiased + (f != 1.0 ? (1.0 - f) * dnnLoad(bn->dtype, runVar, k) : 0.0));
        if (saveMean) dnnStore(bn->dtype, saveMean, k, mean);
        if (saveInv) dnnStore(bn->dtype, saveInv, k, inv);
    }
    return CUDNN_STATUS_SUCCESS;
}

// The placeholders and descriptors an operation cannot do without.
struct Needs { std::vector<int> pointers, tensors; int filter; };
Needs needsOf(cudnnFusedOps_t op) {
    switch (op) {
    case CUDNN_FUSED_SCALE_BIAS_ACTIVATION_CONV_BNSTATS:
        return {{CUDNN_PARAM_XDATA_PLACEHOLDER, CUDNN_PARAM_WDATA_PLACEHOLDER, CUDNN_PARAM_YDATA_PLACEHOLDER},
                {CUDNN_PARAM_XDESC, CUDNN_PARAM_YDESC}, CUDNN_PARAM_WDESC};
    case CUDNN_FUSED_SCALE_BIAS_ACTIVATION_WGRAD:
        return {{CUDNN_PARAM_XDATA_PLACEHOLDER, CUDNN_PARAM_DYDATA_PLACEHOLDER, CUDNN_PARAM_DWDATA_PLACEHOLDER},
                {CUDNN_PARAM_XDESC, CUDNN_PARAM_DYDESC}, CUDNN_PARAM_DWDESC};
    case CUDNN_FUSED_BN_FINALIZE_STATISTICS_TRAINING:
        return {{CUDNN_PARAM_YSUM_PLACEHOLDER, CUDNN_PARAM_YSQSUM_PLACEHOLDER},
                {CUDNN_PARAM_YSTATS_DESC, CUDNN_PARAM_BN_SCALEBIAS_MEANVAR_DESC, CUDNN_PARAM_BN_EQSCALEBIAS_DESC}, -1};
    default:
        return {{CUDNN_PARAM_BN_RUNNING_MEAN_PLACEHOLDER, CUDNN_PARAM_BN_RUNNING_VAR_PLACEHOLDER},
                {CUDNN_PARAM_BN_SCALEBIAS_MEANVAR_DESC, CUDNN_PARAM_BN_EQSCALEBIAS_DESC}, -1};
    }
}
bool perChannel(const TensorDesc* d, int c) { return d && d->c == c && count(*d) == static_cast<size_t>(c) && dnnIsFloatType(d->dtype) && dnnTensorPacked(d); }

}  // namespace

extern "C" {

// ── Parameter packs ──────────────────────────────────────────────────────────
cudnnStatus_t cudnnCreateFusedOpsConstParamPack(cudnnFusedOpsConstParamPack_t* constPack, cudnnFusedOps_t ops)
{
  VGRE_HOST_ACCESS();
    if (!constPack || !knownOp(ops)) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    *constPack = new cudnnFusedOpsConstParamStruct;
    (*constPack)->ops = ops;
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}
cudnnStatus_t cudnnDestroyFusedOpsConstParamPack(cudnnFusedOpsConstParamPack_t constPack)
{
  VGRE_HOST_ACCESS();
    delete constPack;
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}
// param: a descriptor handle, or a pointer to a mode or placeholder; null removes a descriptor.
cudnnStatus_t cudnnSetFusedOpsConstParamPackAttribute(cudnnFusedOpsConstParamPack_t constPack,
    cudnnFusedOpsConstParamLabel_t paramLabel, const void* param)
{
  VGRE_HOST_ACCESS();
    const int l = paramLabel;
    if (!constPack || l < 0 || l >= kConstLabels) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    switch (kindOf(l)) {
    case Kind::Tensor:
        if (param) constPack->tensors[l] = *static_cast<const TensorDesc*>(param);
        else constPack->tensors.erase(l);
        break;
    case Kind::Filter:
        if (param) constPack->filters[l] = *static_cast<const FilterDesc*>(param);
        else constPack->filters.erase(l);
        break;
    case Kind::Conv:
        constPack->hasConv = param != nullptr;
        if (param) constPack->conv = *static_cast<const ConvDesc*>(param);
        break;
    case Kind::Activation:
        constPack->hasAct = param != nullptr;
        if (param) constPack->act = *static_cast<const ActDesc*>(param);
        break;
    case Kind::Mode: {
        if (!param) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
        const cudnnBatchNormMode_t m = *static_cast<const cudnnBatchNormMode_t*>(param);
        if (m < CUDNN_BATCHNORM_PER_ACTIVATION || m > CUDNN_BATCHNORM_SPATIAL_PERSISTENT) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
        constPack->values[l] = m;
        break;
    }
    case Kind::Placeholder: {
        if (!param) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
        const cudnnFusedOpsPointerPlaceHolder_t p = *static_cast<const cudnnFusedOpsPointerPlaceHolder_t*>(param);
        if (p < CUDNN_PTR_NULL || p > CUDNN_PTR_16B_ALIGNED) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
        constPack->values[l] = p;
        break;
    }
    }
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}
// param: a created descriptor to fill, or a pointer to a mode or placeholder. *isNULL: never set.
cudnnStatus_t cudnnGetFusedOpsConstParamPackAttribute(const cudnnFusedOpsConstParamPack_t constPack,
    cudnnFusedOpsConstParamLabel_t paramLabel, void* param, int* isNULL)
{
  VGRE_HOST_ACCESS();
    const int l = paramLabel;
    if (!constPack || !param || !isNULL || l < 0 || l >= kConstLabels) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    bool have = true;
    switch (kindOf(l)) {
    case Kind::Tensor: if ((have = constPack->tensor(l))) *static_cast<TensorDesc*>(param) = *constPack->tensor(l); break;
    case Kind::Filter: if ((have = constPack->filter(l))) *static_cast<FilterDesc*>(param) = *constPack->filter(l); break;
    case Kind::Conv: if ((have = constPack->hasConv)) *static_cast<ConvDesc*>(param) = constPack->conv; break;
    case Kind::Activation: if ((have = constPack->hasAct)) *static_cast<ActDesc*>(param) = constPack->act; break;
    case Kind::Mode:
        have = constPack->values.count(l) != 0;
        *static_cast<cudnnBatchNormMode_t*>(param) = static_cast<cudnnBatchNormMode_t>(constPack->value(l));
        break;
    case Kind::Placeholder:
        have = constPack->values.count(l) != 0;
        *static_cast<cudnnFusedOpsPointerPlaceHolder_t*>(param) = static_cast<cudnnFusedOpsPointerPlaceHolder_t>(constPack->value(l));
        break;
    }
    *isNULL = !have;
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}
cudnnStatus_t cudnnCreateFusedOpsVariantParamPack(cudnnFusedOpsVariantParamPack_t* varPack, cudnnFusedOps_t ops)
{
  VGRE_HOST_ACCESS();
    if (!varPack || !knownOp(ops)) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    *varPack = new cudnnFusedOpsVariantParamStruct;
    (*varPack)->ops = ops;
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}
cudnnStatus_t cudnnDestroyFusedOpsVariantParamPack(cudnnFusedOpsVariantParamPack_t varPack)
{
  VGRE_HOST_ACCESS();
    delete varPack;
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}
// ptr: the device pointer itself, or a pointer to the scalar
cudnnStatus_t cudnnSetFusedOpsVariantParamPackAttribute(cudnnFusedOpsVariantParamPack_t varPack,
    cudnnFusedOpsVariantParamLabel_t paramLabel, void* ptr)
{
  VGRE_HOST_ACCESS();
    if (!varPack) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    if (paramLabel >= 0 && paramLabel < kPointers) { varPack->ptr[paramLabel] = ptr; return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS); }
    if (!ptr) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    switch (paramLabel) {
    case CUDNN_SCALAR_SIZE_T_WORKSPACE_SIZE_IN_BYTES: varPack->workspaceSize = *static_cast<size_t*>(ptr); break;
    case CUDNN_SCALAR_INT64_T_BN_ACCUMULATION_COUNT: varPack->accumulation = *static_cast<int64_t*>(ptr); break;
    case CUDNN_SCALAR_DOUBLE_BN_EXP_AVG_FACTOR: varPack->factor = *static_cast<double*>(ptr); break;
    case CUDNN_SCALAR_DOUBLE_BN_EPSILON: varPack->epsilon = *static_cast<double*>(ptr); break;
    default: return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    }
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}
// ptr: void** for a device pointer, or a pointer to the scalar
cudnnStatus_t cudnnGetFusedOpsVariantParamPackAttribute(const cudnnFusedOpsVariantParamPack_t varPack,
    cudnnFusedOpsVariantParamLabel_t paramLabel, void* ptr)
{
  VGRE_HOST_ACCESS();
    if (!varPack || !ptr) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    if (paramLabel >= 0 && paramLabel < kPointers) { *static_cast<void**>(ptr) = varPack->ptr[paramLabel]; return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS); }
    switch (paramLabel) {
    case CUDNN_SCALAR_SIZE_T_WORKSPACE_SIZE_IN_BYTES: *static_cast<size_t*>(ptr) = varPack->workspaceSize; break;
    case CUDNN_SCALAR_INT64_T_BN_ACCUMULATION_COUNT: *static_cast<int64_t*>(ptr) = varPack->accumulation; break;
    case CUDNN_SCALAR_DOUBLE_BN_EXP_AVG_FACTOR: *static_cast<double*>(ptr) = varPack->factor; break;
    case CUDNN_SCALAR_DOUBLE_BN_EPSILON: *static_cast<double*>(ptr) = varPack->epsilon; break;
    default: return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    }
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}

// ── Plans ────────────────────────────────────────────────────────────────────
cudnnStatus_t cudnnCreateFusedOpsPlan(cudnnFusedOpsPlan_t* plan, cudnnFusedOps_t ops)
{
  VGRE_HOST_ACCESS();
    if (!plan || !knownOp(ops)) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    *plan = new cudnnFusedOpsPlanStruct;
    (*plan)->ops = ops;
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}
cudnnStatus_t cudnnDestroyFusedOpsPlan(cudnnFusedOpsPlan_t plan)
{
  VGRE_HOST_ACCESS();
    delete plan;
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}
cudnnStatus_t cudnnMakeFusedOpsPlan(cudnnHandle_t handle, cudnnFusedOpsPlan_t plan, const cudnnFusedOpsConstParamPack_t constPack,
    size_t* workspaceSizeInBytes)
{
  VGRE_HOST_ACCESS();
    if (!handle || !plan || !constPack || !workspaceSizeInBytes || plan->ops != constPack->ops) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    if (plan->ops > CUDNN_FUSED_BN_FINALIZE_STATISTICS_INFERENCE) return vgre_dnn::done(__func__, CUDNN_STATUS_NOT_SUPPORTED);
    cudnnFusedOpsConstParamStruct& c = *constPack;
    plan->made = false;
    const Needs need = needsOf(plan->ops);
    for (int p : need.pointers) if (c.value(p) == CUDNN_PTR_NULL) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    for (int t : need.tensors) if (!c.tensor(t)) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    // the statistics are per channel
    if (c.values.count(CUDNN_PARAM_BN_MODE) && c.value(CUDNN_PARAM_BN_MODE) == CUDNN_BATCHNORM_PER_ACTIVATION) return vgre_dnn::done(__func__, CUDNN_STATUS_NOT_SUPPORTED);
    if (c.hasAct && !isValidActivationDescriptor(c.act)) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    if (need.filter >= 0) {
        if (!c.filter(need.filter) || !c.hasConv) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
        TensorDesc* x = c.tensor(CUDNN_PARAM_XDESC);
        TensorDesc* y = c.tensor(need.tensors[1]);
        if (!dnnIsFloatType(x->dtype) || !dnnIsFloatType(y->dtype)) return vgre_dnn::done(__func__, CUDNN_STATUS_NOT_SUPPORTED);
        size_t unused;
        if (cudnnStatus_t e = cudnnGetConvolutionForwardWorkspaceSize(handle, x, c.filter(need.filter), &c.conv, y,
                                                                      CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM, &unused))
            return vgre_dnn::done(__func__, e);
        const bool eq = c.value(CUDNN_PARAM_BN_EQSCALE_PLACEHOLDER) || c.value(CUDNN_PARAM_BN_EQBIAS_PLACEHOLDER);
        const bool stats = c.value(CUDNN_PARAM_YSUM_PLACEHOLDER) || c.value(CUDNN_PARAM_YSQSUM_PLACEHOLDER);
        if (eq && !perChannel(c.tensor(CUDNN_PARAM_BN_EQSCALEBIAS_DESC), x->c)) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
        if (stats && plan->ops == CUDNN_FUSED_SCALE_BIAS_ACTIVATION_CONV_BNSTATS && !perChannel(c.tensor(CUDNN_PARAM_YSTATS_DESC), y->c))
            return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    } else {
        const int C = c.tensor(CUDNN_PARAM_BN_SCALEBIAS_MEANVAR_DESC)->c;
        for (int t : need.tensors) if (!perChannel(c.tensor(t), C)) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    }
    plan->c = c;
    plan->made = true;
    *workspaceSizeInBytes = 0;   // none is needed
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}
cudnnStatus_t cudnnFusedOpsExecute(cudnnHandle_t handle, const cudnnFusedOpsPlan_t plan, cudnnFusedOpsVariantParamPack_t varPack)
{
  VGRE_DNN_CALL(cudnnFusedOpsExecute, handle, plan, varPack);
  VGRE_DNN_OPERANDS(vgre_dnn::fused(varPack));
    if (!handle || !plan || !varPack || !plan->made || plan->ops != varPack->ops) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    for (const auto& p : pointerOf()) {   // every pointer the plan was made for, aligned as it says
        const int how = plan->c.value(p.first);
        if (how == CUDNN_PTR_NULL) continue;
        const auto at = reinterpret_cast<uintptr_t>(varPack->ptr[p.second]);
        if (at == 0 || (how == CUDNN_PTR_16B_ALIGNED && at % 16)) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    }
    switch (plan->ops) {
    case CUDNN_FUSED_SCALE_BIAS_ACTIVATION_CONV_BNSTATS: return vgre_dnn::done(__func__, convStats(handle, plan->c, *varPack));
    case CUDNN_FUSED_SCALE_BIAS_ACTIVATION_WGRAD: return vgre_dnn::done(__func__, filterGradient(handle, plan->c, *varPack));
    case CUDNN_FUSED_BN_FINALIZE_STATISTICS_TRAINING: return vgre_dnn::done(__func__, finalize(plan->c, *varPack, true));
    default: return vgre_dnn::done(__func__, finalize(plan->c, *varPack, false));
    }
}

} // extern "C"
