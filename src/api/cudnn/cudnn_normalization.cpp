// cuDNN's general normalization calls.
//
// CUDNN_NORM_PER_CHANNEL and CUDNN_NORM_PER_ACTIVATION are the batch normalizations
// CUDNN_BATCHNORM_SPATIAL and CUDNN_BATCHNORM_PER_ACTIVATION (cudnn_batchnorm.cpp).
//
// VGRE's own modes normalize each sample over all its values, D = C * H * W, with a scale and a
// bias per value: CUDNN_NORM_LAYER by mean and deviation, CUDNN_NORM_RMS_LAYER by the root mean
// square alone (no bias unless one is given). Their statistics, one per sample, need no running
// averages; training saves them for the backward pass.

#include "cudnn_internal.h"
#include "vgre/common/openmp_helper.h"

cudnnStatus_t dnnBatchNormInference(cudnnBatchNormMode_t mode, cudnnBatchNormOps_t ops, const void* alpha, const void* beta,
    cudnnTensorDescriptor_t xDesc, const void* x, cudnnTensorDescriptor_t zDesc, const void* z, cudnnTensorDescriptor_t yDesc,
    void* y, cudnnTensorDescriptor_t scaleDesc, const void* scale, const void* bias, cudnnTensorDescriptor_t statDesc,
    const void* mean, const void* var, cudnnActivationDescriptor_t act, double epsilon);

namespace {

bool perSample(cudnnNormMode_t m) { return m == CUDNN_NORM_LAYER || m == CUDNN_NORM_RMS_LAYER; }
cudnnStatus_t check(cudnnHandle_t handle, cudnnNormMode_t mode, cudnnNormOps_t ops, cudnnNormAlgo_t algo, int groupCnt) {
    if (!handle || (mode != CUDNN_NORM_PER_ACTIVATION && mode != CUDNN_NORM_PER_CHANNEL && !perSample(mode)) ||
        ops < CUDNN_NORM_OPS_NORM || ops > CUDNN_NORM_OPS_NORM_ADD_ACTIVATION ||
        (algo != CUDNN_NORM_ALGO_STANDARD && algo != CUDNN_NORM_ALGO_PERSIST) || groupCnt < 1)
        return CUDNN_STATUS_BAD_PARAM;
    return groupCnt == 1 ? CUDNN_STATUS_SUCCESS : CUDNN_STATUS_NOT_SUPPORTED;   // cuDNN takes 1 only
}
cudnnBatchNormMode_t batchMode(cudnnNormMode_t m, cudnnNormAlgo_t algo) {
    if (m == CUDNN_NORM_PER_ACTIVATION) return CUDNN_BATCHNORM_PER_ACTIVATION;
    return algo == CUDNN_NORM_ALGO_PERSIST ? CUDNN_BATCHNORM_SPATIAL_PERSISTENT : CUDNN_BATCHNORM_SPATIAL;
}
cudnnBatchNormOps_t batchOps(cudnnNormOps_t o) { return static_cast<cudnnBatchNormOps_t>(o); }   // the same values
size_t count(cudnnTensorDescriptor_t d) { return static_cast<size_t>(d->n) * d->c * d->h * d->w; }

cudnnStatus_t sampleForward(cudnnNormMode_t mode, cudnnNormOps_t ops, const void* alpha, const void* beta,
                            cudnnTensorDescriptor_t xDesc, const void* x, cudnnTensorDescriptor_t scaleDesc, const void* scale,
                            const void* bias, cudnnTensorDescriptor_t statDesc, void* saveMean, void* saveInv, double epsilon,
                            cudnnActivationDescriptor_t act, cudnnTensorDescriptor_t zDesc, const void* z,
                            cudnnTensorDescriptor_t yDesc, void* y) {
    const bool rms = mode == CUDNN_NORM_RMS_LAYER, add = ops == CUDNN_NORM_OPS_NORM_ADD_ACTIVATION;
    if (!alpha || !beta || !xDesc || !x || !yDesc || !y || !scaleDesc || !scale || (!bias && !rms) || !(epsilon >= 0.0) ||
        count(xDesc) == 0 || count(xDesc) != count(yDesc) || count(scaleDesc) * xDesc->n != count(xDesc) ||
        (add && (!zDesc || !z || count(zDesc) != count(xDesc))) || (saveInv && !statDesc) ||
        (statDesc && saveInv && count(statDesc) != static_cast<size_t>(xDesc->n)))
        return CUDNN_STATUS_BAD_PARAM;
    if (ops != CUDNN_NORM_OPS_NORM && (!act || !isValidActivationDescriptor(*act))) return CUDNN_STATUS_BAD_PARAM;
    DnnStage st(DnnStage::kFloats);
    const float* xs = static_cast<const float*>(st.in(xDesc, x));
    const float* zs = add ? static_cast<const float*>(st.in(zDesc, z)) : nullptr;
    const float* sc = static_cast<const float*>(st.in(scaleDesc, scale));
    const float* bi = static_cast<const float*>(st.in(scaleDesc, bias));
    float* sm = saveMean ? static_cast<float*>(st.out(statDesc, saveMean)) : nullptr;
    float* si = saveInv ? static_cast<float*>(st.out(statDesc, saveInv)) : nullptr;
    float* ys = static_cast<float*>(st.out(yDesc, y));
    if (st.status() != CUDNN_STATUS_SUCCESS) return st.status();
    const float a = *static_cast<const float*>(alpha), b = *static_cast<const float*>(beta);
    const int N = xDesc->n;
    const size_t D = count(xDesc) / N;
    #ifdef _OPENMP
    #pragma omp parallel for if (N > 1 && N * D > 4096)
    #endif
    for (int n = 0; n < N; ++n) {
        const size_t o = n * D;
        double mean = 0.0, var = 0.0;
        if (!rms) for (size_t i = 0; i < D; ++i) mean += xs[o + i];
        mean /= static_cast<double>(D);
        for (size_t i = 0; i < D; ++i) { const double d = xs[o + i] - mean; var += d * d; }
        const float mu = static_cast<float>(mean), inv = static_cast<float>(1.0 / std::sqrt(var / static_cast<double>(D) + epsilon));
        if (sm) sm[n] = mu;
        if (si) si[n] = inv;
        for (size_t i = 0; i < D; ++i) {
            float v = sc[i] * ((xs[o + i] - mu) * inv) + (bi ? bi[i] : 0.0f);
            if (zs) v += zs[o + i];
            if (ops != CUDNN_NORM_OPS_NORM) v = applyActivation(v, *act);
            ys[o + i] = a * v + (b != 0.0f ? b * ys[o + i] : 0.0f);
        }
    }
    return st.finish(CUDNN_STATUS_SUCCESS);
}

// With h = scale * dy: dx = 1/sigma * (h - mean h - xhat * mean(h xhat)), without mean h for RMS.
cudnnStatus_t sampleBackward(cudnnNormMode_t mode, const void* alphaData, const void* betaData, const void* alphaParam,
                             const void* betaParam, cudnnTensorDescriptor_t xDesc, const void* x, cudnnTensorDescriptor_t dyDesc,
                             const void* dy, cudnnTensorDescriptor_t dxDesc, void* dx, cudnnTensorDescriptor_t scaleDesc,
                             const void* scale, void* dScale, void* dBias, cudnnTensorDescriptor_t statDesc, const void* savedMean,
                             const void* savedInv) {
    const bool rms = mode == CUDNN_NORM_RMS_LAYER;
    if (!alphaData || !betaData || !alphaParam || !betaParam || !xDesc || !x || !dyDesc || !dy || !dxDesc || !dx || !scaleDesc ||
        !scale || !statDesc || !savedInv || (!savedMean && !rms) || count(xDesc) == 0 || count(dyDesc) != count(xDesc) ||
        count(dxDesc) != count(xDesc) || count(scaleDesc) * xDesc->n != count(xDesc) || count(statDesc) != static_cast<size_t>(xDesc->n))
        return CUDNN_STATUS_BAD_PARAM;
    DnnStage st(DnnStage::kFloats);
    const float* xs = static_cast<const float*>(st.in(xDesc, x));
    const float* gs = static_cast<const float*>(st.in(dyDesc, dy));
    const float* sc = static_cast<const float*>(st.in(scaleDesc, scale));
    const float* sm = static_cast<const float*>(st.in(statDesc, savedMean));
    const float* si = static_cast<const float*>(st.in(statDesc, savedInv));
    float* dxs = static_cast<float*>(st.out(dxDesc, dx));
    float* ds = static_cast<float*>(st.out(scaleDesc, dScale));
    float* db = static_cast<float*>(st.out(scaleDesc, dBias));
    if (st.status() != CUDNN_STATUS_SUCCESS) return st.status();
    const float aD = *static_cast<const float*>(alphaData), bD = *static_cast<const float*>(betaData);
    const float aP = *static_cast<const float*>(alphaParam), bP = *static_cast<const float*>(betaParam);
    const int N = xDesc->n;
    const size_t D = count(xDesc) / N;
    std::vector<double> gScale(D, 0.0), gBias(D, 0.0);
    for (int n = 0; n < N; ++n) {
        const size_t o = n * D;
        const float mu = rms ? 0.0f : sm[n], inv = si[n];
        double h = 0.0, hx = 0.0;
        for (size_t i = 0; i < D; ++i) {
            const double xhat = (xs[o + i] - mu) * inv, g = gs[o + i];
            gScale[i] += g * xhat;
            gBias[i] += g;
            h += g * sc[i];
            hx += g * sc[i] * xhat;
        }
        const double meanH = rms ? 0.0 : h / static_cast<double>(D), meanX = hx / static_cast<double>(D);
        for (size_t i = 0; i < D; ++i) {
            const double xhat = (xs[o + i] - mu) * inv;
            const float v = aD * static_cast<float>(inv * (gs[o + i] * static_cast<double>(sc[i]) - meanH - xhat * meanX));
            dxs[o + i] = v + (bD != 0.0f ? bD * dxs[o + i] : 0.0f);
        }
    }
    for (size_t i = 0; i < D; ++i) {
        if (ds) ds[i] = aP * static_cast<float>(gScale[i]) + (bP != 0.0f ? bP * ds[i] : 0.0f);
        if (db) db[i] = aP * static_cast<float>(gBias[i]) + (bP != 0.0f ? bP * db[i] : 0.0f);
    }
    return st.finish(CUDNN_STATUS_SUCCESS);
}

}  // namespace

extern "C" {

// normMeanVarDesc: a scale-and-bias descriptor for the statistics too (the per-sample modes: N values).
cudnnStatus_t cudnnDeriveNormTensorDescriptor(cudnnTensorDescriptor_t derivedNormScaleBiasDesc,
    cudnnTensorDescriptor_t derivedNormMeanVarDesc, const cudnnTensorDescriptor_t xDesc, cudnnNormMode_t mode, int groupCnt)
{
  VGRE_HOST_ACCESS();
    if (!derivedNormScaleBiasDesc || !derivedNormMeanVarDesc || !xDesc || groupCnt < 1 ||
        mode < CUDNN_NORM_PER_ACTIVATION || mode > CUDNN_NORM_LAYER)
        return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    if (groupCnt != 1) return vgre_dnn::done(__func__, CUDNN_STATUS_NOT_SUPPORTED);
    const cudnnBatchNormMode_t bn = mode == CUDNN_NORM_PER_CHANNEL ? CUDNN_BATCHNORM_SPATIAL : CUDNN_BATCHNORM_PER_ACTIVATION;
    if (cudnnStatus_t e = cudnnDeriveBNTensorDescriptor(derivedNormScaleBiasDesc, xDesc, bn)) return vgre_dnn::done(__func__, e);
    if (!perSample(mode)) return cudnnDeriveBNTensorDescriptor(derivedNormMeanVarDesc, xDesc, bn);
    int dims[kDnnDimMax], strides[kDnnDimMax];
    const int nb = dnnTensorShape(xDesc, dims, strides);
    for (int i = 1; i < nb; ++i) dims[i] = 1;
    return vgre_dnn::done(__func__, dnnSetTensor(derivedNormMeanVarDesc, derivedNormScaleBiasDesc->dtype, CUDNN_TENSOR_NCHW, nb, dims, nullptr));
}

// No work or reserve space is needed.
cudnnStatus_t cudnnGetNormalizationForwardTrainingWorkspaceSize(cudnnHandle_t handle, cudnnNormMode_t mode,
    cudnnNormOps_t normOps, cudnnNormAlgo_t algo, const cudnnTensorDescriptor_t xDesc, const cudnnTensorDescriptor_t /*zDesc*/,
    const cudnnTensorDescriptor_t /*yDesc*/, const cudnnTensorDescriptor_t /*normScaleBiasDesc*/,
    const cudnnActivationDescriptor_t /*activationDesc*/, const cudnnTensorDescriptor_t /*normMeanVarDesc*/,
    size_t* sizeInBytes, int groupCnt)
{
  VGRE_HOST_ARGS(sizeInBytes);
    if (!sizeInBytes || !xDesc) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    *sizeInBytes = 0;
    return vgre_dnn::done(__func__, check(handle, mode, normOps, algo, groupCnt));
}
cudnnStatus_t cudnnGetNormalizationBackwardWorkspaceSize(cudnnHandle_t handle, cudnnNormMode_t mode, cudnnNormOps_t normOps,
    cudnnNormAlgo_t algo, const cudnnTensorDescriptor_t xDesc, const cudnnTensorDescriptor_t /*yDesc*/,
    const cudnnTensorDescriptor_t /*dyDesc*/, const cudnnTensorDescriptor_t /*dzDesc*/, const cudnnTensorDescriptor_t /*dxDesc*/,
    const cudnnTensorDescriptor_t /*dNormScaleBiasDesc*/, const cudnnActivationDescriptor_t /*activationDesc*/,
    const cudnnTensorDescriptor_t /*normMeanVarDesc*/, size_t* sizeInBytes, int groupCnt)
{
  VGRE_HOST_ARGS(sizeInBytes);
    if (!sizeInBytes || !xDesc) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    *sizeInBytes = 0;
    return vgre_dnn::done(__func__, check(handle, mode, normOps, algo, groupCnt));
}
cudnnStatus_t cudnnGetNormalizationTrainingReserveSpaceSize(cudnnHandle_t handle, cudnnNormMode_t mode, cudnnNormOps_t normOps,
    cudnnNormAlgo_t algo, const cudnnActivationDescriptor_t /*activationDesc*/, const cudnnTensorDescriptor_t xDesc,
    size_t* sizeInBytes, int groupCnt)
{
  VGRE_HOST_ARGS(sizeInBytes);
    if (!sizeInBytes || !xDesc) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    *sizeInBytes = 0;
    return vgre_dnn::done(__func__, check(handle, mode, normOps, algo, groupCnt));
}

cudnnStatus_t cudnnNormalizationForwardInference(cudnnHandle_t handle, cudnnNormMode_t mode, cudnnNormOps_t normOps,
    cudnnNormAlgo_t algo, const void* alpha, const void* beta, const cudnnTensorDescriptor_t xDesc, const void* x,
    const cudnnTensorDescriptor_t normScaleBiasDesc, const void* normScale, const void* normBias,
    const cudnnTensorDescriptor_t normMeanVarDesc, const void* estimatedMean, const void* estimatedVariance,
    const cudnnTensorDescriptor_t zDesc, const void* z, cudnnActivationDescriptor_t activationDesc,
    const cudnnTensorDescriptor_t yDesc, void* y, double epsilon, int groupCnt)
{
  VGRE_DNN_CALL(cudnnNormalizationForwardInference, handle, mode, normOps, algo, vgre::api::scalar(alpha,
      sizeof(float)), vgre::api::scalar(beta, sizeof(float)), xDesc, x, normScaleBiasDesc, normScale, normBias,
      normMeanVarDesc, estimatedMean, estimatedVariance, zDesc, z, activationDesc, yDesc, y, epsilon, groupCnt);
  VGRE_HOST_ARGS(alpha, beta, x, normScale, normBias, estimatedMean, estimatedVariance, z, y);
    if (cudnnStatus_t e = check(handle, mode, normOps, algo, groupCnt)) return vgre_dnn::done(__func__, e);
    if (perSample(mode))
        return vgre_dnn::done(__func__, sampleForward(mode, normOps, alpha, beta, xDesc, x, normScaleBiasDesc, normScale, normBias, nullptr, nullptr, nullptr,
                             epsilon, activationDesc, zDesc, z, yDesc, y));
    return vgre_dnn::done(__func__, dnnBatchNormInference(batchMode(mode, algo), batchOps(normOps), alpha, beta, xDesc, x, zDesc, z, yDesc, y,
                                 normScaleBiasDesc, normScale, normBias, normMeanVarDesc, estimatedMean, estimatedVariance,
                                 activationDesc, epsilon));
}

cudnnStatus_t cudnnNormalizationForwardTraining(cudnnHandle_t handle, cudnnNormMode_t mode, cudnnNormOps_t normOps,
    cudnnNormAlgo_t algo, const void* alpha, const void* beta, const cudnnTensorDescriptor_t xDesc, const void* x,
    const cudnnTensorDescriptor_t normScaleBiasDesc, const void* normScale, const void* normBias, double exponentialAverageFactor,
    const cudnnTensorDescriptor_t normMeanVarDesc, void* resultRunningMean, void* resultRunningVariance, double epsilon,
    void* resultSaveMean, void* resultSaveInvVariance, cudnnActivationDescriptor_t activationDesc,
    const cudnnTensorDescriptor_t zDesc, const void* z, const cudnnTensorDescriptor_t yDesc, void* y, void* workspace,
    size_t workSpaceSizeInBytes, void* reserveSpace, size_t reserveSpaceSizeInBytes, int groupCnt)
{
  VGRE_DNN_CALL(cudnnNormalizationForwardTraining, handle, mode, normOps, algo, vgre::api::scalar(alpha,
      sizeof(float)), vgre::api::scalar(beta, sizeof(float)), xDesc, x, normScaleBiasDesc, normScale, normBias,
      exponentialAverageFactor, normMeanVarDesc, resultRunningMean, resultRunningVariance, epsilon, resultSaveMean,
      resultSaveInvVariance, activationDesc, zDesc, z, yDesc, y, workspace, workSpaceSizeInBytes, reserveSpace,
      reserveSpaceSizeInBytes, groupCnt);
  VGRE_HOST_ARGS(alpha, beta, x, normScale, normBias, resultRunningMean, resultRunningVariance, resultSaveMean,
                 resultSaveInvVariance, z, y, workspace, reserveSpace);
    if (cudnnStatus_t e = check(handle, mode, normOps, algo, groupCnt)) return vgre_dnn::done(__func__, e);
    if (perSample(mode))
        return vgre_dnn::done(__func__, sampleForward(mode, normOps, alpha, beta, xDesc, x, normScaleBiasDesc, normScale, normBias, normMeanVarDesc,
                             resultSaveMean, resultSaveInvVariance, epsilon, activationDesc, zDesc, z, yDesc, y));
    if (!normMeanVarDesc) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    return cudnnBatchNormalizationForwardTrainingEx(handle, batchMode(mode, algo), batchOps(normOps), alpha, beta, xDesc, x, zDesc,
        z, yDesc, y, normScaleBiasDesc, normScale, normBias, exponentialAverageFactor, resultRunningMean, resultRunningVariance,
        epsilon, resultSaveMean, resultSaveInvVariance, activationDesc, workspace, workSpaceSizeInBytes, reserveSpace,
        reserveSpaceSizeInBytes);
}

cudnnStatus_t cudnnNormalizationBackward(cudnnHandle_t handle, cudnnNormMode_t mode, cudnnNormOps_t normOps, cudnnNormAlgo_t algo,
    const void* alphaDataDiff, const void* betaDataDiff, const void* alphaParamDiff, const void* betaParamDiff,
    const cudnnTensorDescriptor_t xDesc, const void* x, const cudnnTensorDescriptor_t yDesc, const void* y,
    const cudnnTensorDescriptor_t dyDesc, const void* dy, const cudnnTensorDescriptor_t dzDesc, void* dz,
    const cudnnTensorDescriptor_t dxDesc, void* dx, const cudnnTensorDescriptor_t dNormScaleBiasDesc, const void* normScale,
    const void* normBias, void* dNormScale, void* dNormBias, double epsilon, const cudnnTensorDescriptor_t normMeanVarDesc,
    const void* savedMean, const void* savedInvVariance, cudnnActivationDescriptor_t activationDesc, void* workSpace,
    size_t workSpaceSizeInBytes, void* reserveSpace, size_t reserveSpaceSizeInBytes, int groupCnt)
{
  VGRE_DNN_CALL(cudnnNormalizationBackward, handle, mode, normOps, algo, vgre::api::scalar(alphaDataDiff,
      sizeof(float)), vgre::api::scalar(betaDataDiff, sizeof(float)), vgre::api::scalar(alphaParamDiff,
      sizeof(float)), vgre::api::scalar(betaParamDiff, sizeof(float)), xDesc, x, yDesc, y, dyDesc, dy, dzDesc, dz,
      dxDesc, dx, dNormScaleBiasDesc, normScale, normBias, dNormScale, dNormBias, epsilon, normMeanVarDesc,
      savedMean, savedInvVariance, activationDesc, workSpace, workSpaceSizeInBytes, reserveSpace,
      reserveSpaceSizeInBytes, groupCnt);
  VGRE_HOST_ARGS(alphaDataDiff, betaDataDiff, alphaParamDiff, betaParamDiff, x, y, dy, dz, dx, normScale, normBias, dNormScale,
                 dNormBias, savedMean, savedInvVariance, workSpace, reserveSpace);
    if (cudnnStatus_t e = check(handle, mode, normOps, algo, groupCnt)) return vgre_dnn::done(__func__, e);
    if (perSample(mode)) {
        if (normOps != CUDNN_NORM_OPS_NORM) return vgre_dnn::done(__func__, CUDNN_STATUS_NOT_SUPPORTED);
        return vgre_dnn::done(__func__, sampleBackward(mode, alphaDataDiff, betaDataDiff, alphaParamDiff, betaParamDiff, xDesc, x, dyDesc, dy, dxDesc, dx,
                              dNormScaleBiasDesc, normScale, dNormScale, dNormBias, normMeanVarDesc, savedMean, savedInvVariance));
    }
    return cudnnBatchNormalizationBackwardEx(handle, batchMode(mode, algo), batchOps(normOps), alphaDataDiff, betaDataDiff,
        alphaParamDiff, betaParamDiff, xDesc, x, yDesc, y, dyDesc, dy, dzDesc, dz, dxDesc, dx, dNormScaleBiasDesc, normScale,
        normBias, dNormScale, dNormBias, epsilon, savedMean, savedInvVariance, activationDesc, workSpace, workSpaceSizeInBytes,
        reserveSpace, reserveSpaceSizeInBytes);
}

} // extern "C"
