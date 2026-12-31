// cuDNN batch normalization: inference, training and backward, plain and fused with an addition
// and an activation (the Ex calls).
//
// CUDNN_BATCHNORM_SPATIAL and _SPATIAL_PERSISTENT keep one statistic, scale and bias per channel,
// taken over the batch and the spatial dims; CUDNN_BATCHNORM_PER_ACTIVATION one per C, H, W
// position, over the batch. With m values per statistic:
//   xhat = (x - mean) / sqrt(var + eps), var = sum (x - mean)^2 / m
//   y = alpha * act(scale * xhat + bias + z) + beta * y
//   running mean = (1 - f) * running + f * mean; running variance likewise, of the unbiased
//   variance (m / (m - 1) * var); saved mean, saved inverse deviation 1 / sqrt(var + eps)

#include "cudnn_internal.h"
#include "vgre/common/openmp_helper.h"

namespace {

// x as rows of statistics: value j of statistic s, and where it is.
struct BnShape {
    int N = 0, C = 0, HW = 0;
    bool perChannel = true;
    int stats() const { return perChannel ? C : C * HW; }
    int count() const { return perChannel ? N * HW : N; }
    size_t at(int s, int j) const {
        if (!perChannel) return static_cast<size_t>(j) * C * HW + s;
        return (static_cast<size_t>(j / HW) * C + s) * HW + j % HW;
    }
    size_t size() const { return static_cast<size_t>(N) * C * HW; }
};
cudnnStatus_t shapeOf(cudnnBatchNormMode_t mode, cudnnTensorDescriptor_t xDesc, cudnnTensorDescriptor_t statDesc, BnShape& s) {
    if (mode < CUDNN_BATCHNORM_PER_ACTIVATION || mode > CUDNN_BATCHNORM_SPATIAL_PERSISTENT || !xDesc) return CUDNN_STATUS_BAD_PARAM;
    s.N = xDesc->n; s.C = xDesc->c; s.HW = xDesc->h * xDesc->w;
    s.perChannel = mode != CUDNN_BATCHNORM_PER_ACTIVATION;
    if (s.size() == 0) return CUDNN_STATUS_BAD_PARAM;
    if (statDesc && static_cast<long long>(statDesc->n) * statDesc->c * statDesc->h * statDesc->w != s.stats())
        return CUDNN_STATUS_BAD_PARAM;
    return CUDNN_STATUS_SUCCESS;
}
bool sameDims(cudnnTensorDescriptor_t a, cudnnTensorDescriptor_t b) {
    return a && b && a->n == b->n && a->c == b->c && a->h == b->h && a->w == b->w;
}
void statistics(const BnShape& s, const float* x, std::vector<double>& mean, std::vector<double>& var) {
    const int S = s.stats(), m = s.count();
    mean.assign(S, 0.0);
    var.assign(S, 0.0);
    #ifdef _OPENMP
    #pragma omp parallel for if (s.size() > 4096)
    #endif
    for (int i = 0; i < S; ++i) {
        double t = 0.0, d2 = 0.0;
        for (int j = 0; j < m; ++j) t += x[s.at(i, j)];
        mean[i] = t / m;
        for (int j = 0; j < m; ++j) { const double d = x[s.at(i, j)] - mean[i]; d2 += d * d; }
        var[i] = d2 / m;
    }
}
struct Fused { bool add = false; const ActDesc* act = nullptr; };
cudnnStatus_t fusedOf(cudnnBatchNormOps_t ops, cudnnActivationDescriptor_t act, Fused& f) {
    if (ops < CUDNN_BATCHNORM_OPS_BN || ops > CUDNN_BATCHNORM_OPS_BN_ADD_ACTIVATION) return CUDNN_STATUS_BAD_PARAM;
    f = Fused();
    if (ops == CUDNN_BATCHNORM_OPS_BN) return CUDNN_STATUS_SUCCESS;
    if (!act || !isValidActivationDescriptor(*act)) return CUDNN_STATUS_BAD_PARAM;
    f.add = ops == CUDNN_BATCHNORM_OPS_BN_ADD_ACTIVATION;
    f.act = act;
    return CUDNN_STATUS_SUCCESS;
}
template <typename Mean, typename Inv>
void apply(const BnShape& s, const Fused& f, float a, float b, const float* x, const float* z, const float* scale,
           const float* bias, float* y, Mean&& mean, Inv&& inv) {
    const int S = s.stats(), m = s.count();
    #ifdef _OPENMP
    #pragma omp parallel for if (s.size() > 4096)
    #endif
    for (int i = 0; i < S; ++i) {
        const float mu = mean(i), is = inv(i);
        for (int j = 0; j < m; ++j) {
            const size_t e = s.at(i, j);
            float v = scale[i] * ((x[e] - mu) * is) + bias[i];
            if (f.add) v += z[e];
            if (f.act) v = applyActivation(v, *f.act);
            y[e] = a * v + (b != 0.0f ? b * y[e] : 0.0f);
        }
    }
}

struct Trained { void *mean, *var, *saveMean, *saveInv; };
cudnnStatus_t train(cudnnBatchNormMode_t mode, const Fused& f, const void* alpha, const void* beta, cudnnTensorDescriptor_t xDesc,
                    const void* x, cudnnTensorDescriptor_t zDesc, const void* z, cudnnTensorDescriptor_t yDesc, void* y,
                    cudnnTensorDescriptor_t statDesc, const void* scale, const void* bias, double factor, const Trained& out,
                    double epsilon) {
    BnShape s;
    if (!x || !y || !alpha || !beta || !statDesc || !scale || !bias || !sameDims(xDesc, yDesc) || !(epsilon >= CUDNN_BN_MIN_EPSILON) ||
        !out.saveMean != !out.saveInv || !out.mean != !out.var || (f.add && (!z || !sameDims(xDesc, zDesc))))
        return CUDNN_STATUS_BAD_PARAM;
    if (cudnnStatus_t e = shapeOf(mode, xDesc, statDesc, s)) return e;
    DnnStage st(DnnStage::kFloats);
    const float* xs = static_cast<const float*>(st.in(xDesc, x));
    const float* zs = f.add ? static_cast<const float*>(st.in(zDesc, z)) : nullptr;
    float* ys = static_cast<float*>(st.out(yDesc, y));
    const float* sc = static_cast<const float*>(st.in(statDesc, scale));
    const float* bi = static_cast<const float*>(st.in(statDesc, bias));
    float* rm = static_cast<float*>(st.out(statDesc, out.mean));
    float* rv = static_cast<float*>(st.out(statDesc, out.var));
    float* sm = static_cast<float*>(st.out(statDesc, out.saveMean));
    float* si = static_cast<float*>(st.out(statDesc, out.saveInv));
    if (st.status() != CUDNN_STATUS_SUCCESS) return st.status();
    std::vector<double> mean, var;
    statistics(s, xs, mean, var);
    const int m = s.count();
    const double unbiased = m > 1 ? static_cast<double>(m) / (m - 1) : 1.0;
    auto inv = [&](int i) { return static_cast<float>(1.0 / std::sqrt(var[i] + epsilon)); };
    apply(s, f, *static_cast<const float*>(alpha), *static_cast<const float*>(beta), xs, zs, sc, bi, ys,
          [&](int i) { return static_cast<float>(mean[i]); }, inv);
    for (int i = 0; i < s.stats(); ++i) {
        if (rm) {   // a factor of 1 takes the new statistics alone: the old ones may be uninitialized
            rm[i] = static_cast<float>(factor * mean[i] + (factor != 1.0 ? (1.0 - factor) * rm[i] : 0.0));
            rv[i] = static_cast<float>(factor * var[i] * unbiased + (factor != 1.0 ? (1.0 - factor) * rv[i] : 0.0));
        }
        if (sm) { sm[i] = static_cast<float>(mean[i]); si[i] = inv(i); }
    }
    return st.finish(CUDNN_STATUS_SUCCESS);
}

// The activation's derivative from its output; those whose output does not determine it need the input.
bool outputDerivative(const ActDesc& act, float y, float& d) {
    const float c = static_cast<float>(act.coeff);
    switch (act.mode) {
    case CUDNN_ACTIVATION_RELU: d = y > 0.0f && (act.coeff <= 0.0 || y < c) ? 1.0f : 0.0f; return true;
    case CUDNN_ACTIVATION_CLIPPED_RELU: d = y > 0.0f && y < c ? 1.0f : 0.0f; return true;
    case CUDNN_ACTIVATION_TANH: d = 1.0f - y * y; return true;
    case CUDNN_ACTIVATION_SIGMOID: d = y * (1.0f - y); return true;
    case CUDNN_ACTIVATION_ELU: d = y >= 0.0f ? 1.0f : y + c; return true;
    case CUDNN_ACTIVATION_IDENTITY: d = 1.0f; return true;
    default: return false;
    }
}

// With g the gradient of the normalized output: dscale = sum g xhat, dbias = sum g,
// dx = scale / sigma * (g - mean g - xhat * mean(g xhat)); dz = g.
cudnnStatus_t backward(cudnnBatchNormMode_t mode, const Fused& f, const void* alphaData, const void* betaData, const void* alphaParam,
                       const void* betaParam, cudnnTensorDescriptor_t xDesc, const void* x, cudnnTensorDescriptor_t yDesc,
                       const void* y, cudnnTensorDescriptor_t dyDesc, const void* dy, cudnnTensorDescriptor_t dzDesc, void* dz,
                       cudnnTensorDescriptor_t dxDesc, void* dx, cudnnTensorDescriptor_t statDesc, const void* scale, void* dScale,
                       void* dBias, double epsilon, const void* savedMean, const void* savedInv) {
    BnShape s;
    if (!alphaData || !betaData || !alphaParam || !betaParam || !x || !dy || !dx || !statDesc || !scale || !dScale || !dBias ||
        !sameDims(xDesc, dyDesc) || !sameDims(xDesc, dxDesc) || !savedMean != !savedInv || !(epsilon >= CUDNN_BN_MIN_EPSILON) ||
        (f.act && (!y || !sameDims(xDesc, yDesc))) || (f.add && dz && !sameDims(xDesc, dzDesc)))
        return CUDNN_STATUS_BAD_PARAM;
    if (cudnnStatus_t e = shapeOf(mode, xDesc, statDesc, s)) return e;
    float unused;
    if (f.act && !outputDerivative(*f.act, 0.0f, unused)) return CUDNN_STATUS_NOT_SUPPORTED;
    DnnStage st(DnnStage::kFloats);
    const float* xs = static_cast<const float*>(st.in(xDesc, x));
    const float* ys = f.act ? static_cast<const float*>(st.in(yDesc, y)) : nullptr;
    const float* gs = static_cast<const float*>(st.in(dyDesc, dy));
    float* dzs = f.add ? static_cast<float*>(st.out(dzDesc, dz)) : nullptr;
    float* dxs = static_cast<float*>(st.out(dxDesc, dx));
    const float* sc = static_cast<const float*>(st.in(statDesc, scale));
    float* ds = static_cast<float*>(st.out(statDesc, dScale));
    float* db = static_cast<float*>(st.out(statDesc, dBias));
    const float* sm = static_cast<const float*>(st.in(statDesc, savedMean));
    const float* si = static_cast<const float*>(st.in(statDesc, savedInv));
    if (st.status() != CUDNN_STATUS_SUCCESS) return st.status();
    const float aD = *static_cast<const float*>(alphaData), bD = *static_cast<const float*>(betaData);
    const float aP = *static_cast<const float*>(alphaParam), bP = *static_cast<const float*>(betaParam);
    std::vector<double> mean, var;
    if (!sm) statistics(s, xs, mean, var);   // the saved statistics are optional, together
    const int S = s.stats(), m = s.count();
    #ifdef _OPENMP
    #pragma omp parallel for if (s.size() > 4096)
    #endif
    for (int i = 0; i < S; ++i) {
        const float mu = sm ? sm[i] : static_cast<float>(mean[i]);
        const float inv = si ? si[i] : static_cast<float>(1.0 / std::sqrt(var[i] + epsilon));
        auto grad = [&](size_t e) {
            float d = 1.0f;
            if (f.act) outputDerivative(*f.act, ys[e], d);
            return gs[e] * d;
        };
        double sum = 0.0, sumX = 0.0;
        for (int j = 0; j < m; ++j) {
            const size_t e = s.at(i, j);
            const float g = grad(e);
            sum += g;
            sumX += static_cast<double>(g) * ((xs[e] - mu) * inv);
        }
        const float meanG = static_cast<float>(sum / m), meanX = static_cast<float>(sumX / m);
        for (int j = 0; j < m; ++j) {
            const size_t e = s.at(i, j);
            const float g = grad(e), v = aD * (sc[i] * inv * (g - meanG - (xs[e] - mu) * inv * meanX));
            if (dzs) dzs[e] = g;
            dxs[e] = v + (bD != 0.0f ? bD * dxs[e] : 0.0f);
        }
        ds[i] = aP * static_cast<float>(sumX) + (bP != 0.0f ? bP * ds[i] : 0.0f);
        db[i] = aP * static_cast<float>(sum) + (bP != 0.0f ? bP * db[i] : 0.0f);
    }
    return st.finish(CUDNN_STATUS_SUCCESS);
}

}  // namespace

// Inference, with the fused operations cudnnNormalizationForwardInference has.
cudnnStatus_t dnnBatchNormInference(cudnnBatchNormMode_t mode, cudnnBatchNormOps_t ops, const void* alpha, const void* beta,
    cudnnTensorDescriptor_t xDesc, const void* x, cudnnTensorDescriptor_t zDesc, const void* z, cudnnTensorDescriptor_t yDesc,
    void* y, cudnnTensorDescriptor_t scaleDesc, const void* scale, const void* bias, cudnnTensorDescriptor_t statDesc,
    const void* mean, const void* var, cudnnActivationDescriptor_t act, double epsilon)
{
    BnShape s;
    Fused f;
    if (cudnnStatus_t e = fusedOf(ops, act, f)) return e;
    if (!x || !y || !alpha || !beta || !scaleDesc || !statDesc || !scale || !bias || !mean || !var || !sameDims(xDesc, yDesc) ||
        !(epsilon >= CUDNN_BN_MIN_EPSILON) || (f.add && (!z || !sameDims(xDesc, zDesc))))
        return CUDNN_STATUS_BAD_PARAM;
    if (cudnnStatus_t e = shapeOf(mode, xDesc, scaleDesc, s)) return e;
    if (cudnnStatus_t e = shapeOf(mode, xDesc, statDesc, s)) return e;
    DnnStage st(DnnStage::kFloats);
    const float* xs = static_cast<const float*>(st.in(xDesc, x));
    const float* zs = f.add ? static_cast<const float*>(st.in(zDesc, z)) : nullptr;
    float* ys = static_cast<float*>(st.out(yDesc, y));
    const float* sc = static_cast<const float*>(st.in(scaleDesc, scale));
    const float* bi = static_cast<const float*>(st.in(scaleDesc, bias));
    const float* mu = static_cast<const float*>(st.in(statDesc, mean));
    const float* va = static_cast<const float*>(st.in(statDesc, var));
    if (st.status() != CUDNN_STATUS_SUCCESS) return st.status();
    apply(s, f, *static_cast<const float*>(alpha), *static_cast<const float*>(beta), xs, zs, sc, bi, ys,
          [&](int i) { return mu[i]; }, [&](int i) { return static_cast<float>(1.0 / std::sqrt(va[i] + epsilon)); });
    return st.finish(CUDNN_STATUS_SUCCESS);
}

extern "C" {

cudnnStatus_t cudnnBatchNormalizationForwardInference(
    cudnnHandle_t handle, cudnnBatchNormMode_t mode, const void* alpha, const void* beta, const cudnnTensorDescriptor_t xDesc,
    const void* x, const cudnnTensorDescriptor_t yDesc, void* y, const cudnnTensorDescriptor_t bnScaleBiasMeanVarDesc,
    const void* bnScale, const void* bnBias, const void* estimatedMean, const void* estimatedVariance, double epsilon)
{
  VGRE_DNN_CALL(cudnnBatchNormalizationForwardInference, handle, mode, vgre::api::scalar(alpha, sizeof(float)),
      vgre::api::scalar(beta, sizeof(float)), xDesc, x, yDesc, y, bnScaleBiasMeanVarDesc, bnScale, bnBias,
      estimatedMean, estimatedVariance, epsilon);
  VGRE_HOST_ARGS(alpha, beta, x, y, bnScale, bnBias, estimatedMean, estimatedVariance);
    if (!handle) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    return vgre_dnn::done(__func__, dnnBatchNormInference(mode, CUDNN_BATCHNORM_OPS_BN, alpha, beta, xDesc, x, nullptr, nullptr, yDesc, y,
                                 bnScaleBiasMeanVarDesc, bnScale, bnBias, bnScaleBiasMeanVarDesc, estimatedMean,
                                 estimatedVariance, nullptr, epsilon));
}

cudnnStatus_t cudnnBatchNormalizationForwardTraining(
    cudnnHandle_t handle, cudnnBatchNormMode_t mode, const void* alpha, const void* beta, const cudnnTensorDescriptor_t xDesc,
    const void* x, const cudnnTensorDescriptor_t yDesc, void* y, const cudnnTensorDescriptor_t bnScaleBiasMeanVarDesc,
    const void* bnScale, const void* bnBias, double exponentialAverageFactor, void* resultRunningMean,
    void* resultRunningVariance, double epsilon, void* resultSaveMean, void* resultSaveInvVariance)
{
  VGRE_DNN_CALL(cudnnBatchNormalizationForwardTraining, handle, mode, vgre::api::scalar(alpha, sizeof(float)),
      vgre::api::scalar(beta, sizeof(float)), xDesc, x, yDesc, y, bnScaleBiasMeanVarDesc, bnScale, bnBias,
      exponentialAverageFactor, resultRunningMean, resultRunningVariance, epsilon, resultSaveMean,
      resultSaveInvVariance);
  VGRE_HOST_ARGS(alpha, beta, x, y, bnScale, bnBias, resultRunningMean, resultRunningVariance, resultSaveMean,
                 resultSaveInvVariance);
    if (!handle) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    return vgre_dnn::done(__func__, train(mode, Fused(), alpha, beta, xDesc, x, nullptr, nullptr, yDesc, y, bnScaleBiasMeanVarDesc, bnScale, bnBias,
                 exponentialAverageFactor,
                 {resultRunningMean, resultRunningVariance, resultSaveMean, resultSaveInvVariance}, epsilon));
}

cudnnStatus_t cudnnBatchNormalizationBackward(
    cudnnHandle_t handle, cudnnBatchNormMode_t mode, const void* alphaDataDiff, const void* betaDataDiff,
    const void* alphaParamDiff, const void* betaParamDiff, const cudnnTensorDescriptor_t xDesc, const void* x,
    const cudnnTensorDescriptor_t dyDesc, const void* dy, const cudnnTensorDescriptor_t dxDesc, void* dx,
    const cudnnTensorDescriptor_t dBnScaleBiasDesc, const void* bnScale, void* dBnScaleResult, void* dBnBiasResult,
    double epsilon, const void* savedMean, const void* savedInvVariance)
{
  VGRE_DNN_CALL(cudnnBatchNormalizationBackward, handle, mode, vgre::api::scalar(alphaDataDiff, sizeof(float)),
      vgre::api::scalar(betaDataDiff, sizeof(float)), vgre::api::scalar(alphaParamDiff, sizeof(float)),
      vgre::api::scalar(betaParamDiff, sizeof(float)), xDesc, x, dyDesc, dy, dxDesc, dx, dBnScaleBiasDesc, bnScale,
      dBnScaleResult, dBnBiasResult, epsilon, savedMean, savedInvVariance);
  VGRE_HOST_ARGS(alphaDataDiff, betaDataDiff, alphaParamDiff, betaParamDiff, x, dy, dx, bnScale, dBnScaleResult, dBnBiasResult,
                 savedMean, savedInvVariance);
    if (!handle) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    return vgre_dnn::done(__func__, backward(mode, Fused(), alphaDataDiff, betaDataDiff, alphaParamDiff, betaParamDiff, xDesc, x, nullptr, nullptr, dyDesc,
                    dy, nullptr, nullptr, dxDesc, dx, dBnScaleBiasDesc, bnScale, dBnScaleResult, dBnBiasResult, epsilon,
                    savedMean, savedInvVariance));
}

// ── The Ex calls: no work or reserve space is needed ─────────────────────────
cudnnStatus_t cudnnGetBatchNormalizationForwardTrainingExWorkspaceSize(
    cudnnHandle_t handle, cudnnBatchNormMode_t mode, cudnnBatchNormOps_t bnOps, const cudnnTensorDescriptor_t xDesc,
    const cudnnTensorDescriptor_t /*zDesc*/, const cudnnTensorDescriptor_t /*yDesc*/,
    const cudnnTensorDescriptor_t bnScaleBiasMeanVarDesc, const cudnnActivationDescriptor_t activationDesc, size_t* sizeInBytes)
{
  VGRE_HOST_ARGS(sizeInBytes);
    BnShape s;
    Fused f;
    if (!handle || !sizeInBytes) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    if (cudnnStatus_t e = fusedOf(bnOps, activationDesc, f)) return vgre_dnn::done(__func__, e);
    *sizeInBytes = 0;
    return vgre_dnn::done(__func__, shapeOf(mode, xDesc, bnScaleBiasMeanVarDesc, s));
}
cudnnStatus_t cudnnGetBatchNormalizationBackwardExWorkspaceSize(
    cudnnHandle_t handle, cudnnBatchNormMode_t mode, cudnnBatchNormOps_t bnOps, const cudnnTensorDescriptor_t xDesc,
    const cudnnTensorDescriptor_t /*yDesc*/, const cudnnTensorDescriptor_t /*dyDesc*/,
    const cudnnTensorDescriptor_t /*dzDesc*/, const cudnnTensorDescriptor_t /*dxDesc*/,
    const cudnnTensorDescriptor_t dBnScaleBiasDesc, const cudnnActivationDescriptor_t activationDesc, size_t* sizeInBytes)
{
  VGRE_HOST_ARGS(sizeInBytes);
    BnShape s;
    Fused f;
    if (!handle || !sizeInBytes) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    if (cudnnStatus_t e = fusedOf(bnOps, activationDesc, f)) return vgre_dnn::done(__func__, e);
    *sizeInBytes = 0;
    return vgre_dnn::done(__func__, shapeOf(mode, xDesc, dBnScaleBiasDesc, s));
}
cudnnStatus_t cudnnGetBatchNormalizationTrainingExReserveSpaceSize(
    cudnnHandle_t handle, cudnnBatchNormMode_t mode, cudnnBatchNormOps_t bnOps, const cudnnActivationDescriptor_t activationDesc,
    const cudnnTensorDescriptor_t xDesc, size_t* sizeInBytes)
{
  VGRE_HOST_ARGS(sizeInBytes);
    BnShape s;
    Fused f;
    if (!handle || !sizeInBytes) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    if (cudnnStatus_t e = fusedOf(bnOps, activationDesc, f)) return vgre_dnn::done(__func__, e);
    *sizeInBytes = 0;
    return vgre_dnn::done(__func__, shapeOf(mode, xDesc, nullptr, s));
}

cudnnStatus_t cudnnBatchNormalizationForwardTrainingEx(
    cudnnHandle_t handle, cudnnBatchNormMode_t mode, cudnnBatchNormOps_t bnOps, const void* alpha, const void* beta,
    const cudnnTensorDescriptor_t xDesc, const void* x, const cudnnTensorDescriptor_t zDesc, const void* z,
    const cudnnTensorDescriptor_t yDesc, void* y, const cudnnTensorDescriptor_t bnScaleBiasMeanVarDesc, const void* bnScale,
    const void* bnBias, double exponentialAverageFactor, void* resultRunningMean, void* resultRunningVariance, double epsilon,
    void* resultSaveMean, void* resultSaveInvVariance, cudnnActivationDescriptor_t activationDesc, void* workspace,
    size_t workSpaceSizeInBytes, void* reserveSpace, size_t reserveSpaceSizeInBytes)
{
  VGRE_DNN_CALL(cudnnBatchNormalizationForwardTrainingEx, handle, mode, bnOps, vgre::api::scalar(alpha,
      sizeof(float)), vgre::api::scalar(beta, sizeof(float)), xDesc, x, zDesc, z, yDesc, y, bnScaleBiasMeanVarDesc,
      bnScale, bnBias, exponentialAverageFactor, resultRunningMean, resultRunningVariance, epsilon, resultSaveMean,
      resultSaveInvVariance, activationDesc, workspace, workSpaceSizeInBytes, reserveSpace, reserveSpaceSizeInBytes);
  VGRE_HOST_ARGS(alpha, beta, x, z, y, bnScale, bnBias, resultRunningMean, resultRunningVariance, resultSaveMean,
                 resultSaveInvVariance, workspace, reserveSpace);
    Fused f;
    if (!handle) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    if (cudnnStatus_t e = fusedOf(bnOps, activationDesc, f)) return vgre_dnn::done(__func__, e);
    return vgre_dnn::done(__func__, train(mode, f, alpha, beta, xDesc, x, zDesc, z, yDesc, y, bnScaleBiasMeanVarDesc, bnScale, bnBias,
                 exponentialAverageFactor,
                 {resultRunningMean, resultRunningVariance, resultSaveMean, resultSaveInvVariance}, epsilon));
}

cudnnStatus_t cudnnBatchNormalizationBackwardEx(
    cudnnHandle_t handle, cudnnBatchNormMode_t mode, cudnnBatchNormOps_t bnOps, const void* alphaDataDiff,
    const void* betaDataDiff, const void* alphaParamDiff, const void* betaParamDiff, const cudnnTensorDescriptor_t xDesc,
    const void* x, const cudnnTensorDescriptor_t yDesc, const void* y, const cudnnTensorDescriptor_t dyDesc, const void* dy,
    const cudnnTensorDescriptor_t dzDesc, void* dz, const cudnnTensorDescriptor_t dxDesc, void* dx,
    const cudnnTensorDescriptor_t dBnScaleBiasDesc, const void* bnScale, const void* bnBias, void* dBnScale, void* dBnBias,
    double epsilon, const void* savedMean, const void* savedInvVariance, cudnnActivationDescriptor_t activationDesc,
    void* workspace, size_t workSpaceSizeInBytes, void* reserveSpace, size_t reserveSpaceSizeInBytes)
{
  VGRE_DNN_CALL(cudnnBatchNormalizationBackwardEx, handle, mode, bnOps, vgre::api::scalar(alphaDataDiff,
      sizeof(float)), vgre::api::scalar(betaDataDiff, sizeof(float)), vgre::api::scalar(alphaParamDiff,
      sizeof(float)), vgre::api::scalar(betaParamDiff, sizeof(float)), xDesc, x, yDesc, y, dyDesc, dy, dzDesc, dz,
      dxDesc, dx, dBnScaleBiasDesc, bnScale, bnBias, dBnScale, dBnBias, epsilon, savedMean, savedInvVariance,
      activationDesc, workspace, workSpaceSizeInBytes, reserveSpace, reserveSpaceSizeInBytes);
  VGRE_HOST_ARGS(alphaDataDiff, betaDataDiff, alphaParamDiff, betaParamDiff, x, y, dy, dz, dx, bnScale, bnBias, dBnScale, dBnBias,
                 savedMean, savedInvVariance, workspace, reserveSpace);
    Fused f;
    if (!handle) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    if (cudnnStatus_t e = fusedOf(bnOps, activationDesc, f)) return vgre_dnn::done(__func__, e);
    return vgre_dnn::done(__func__, backward(mode, f, alphaDataDiff, betaDataDiff, alphaParamDiff, betaParamDiff, xDesc, x, yDesc, y, dyDesc, dy, dzDesc,
                    dz, dxDesc, dx, dBnScaleBiasDesc, bnScale, dBnScale, dBnBias, epsilon, savedMean, savedInvVariance));
}

} // extern "C"
