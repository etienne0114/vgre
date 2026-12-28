// cuDNN 8.5+ Normalization API
//
// Implements cudnnNormalizationForwardTraining, ForwardInference, and Backward.
// Two modes:
//   CUDNN_NORM_PER_CHANNEL    → per-channel batch normalization (delegates to BN math)
//   CUDNN_NORM_PER_ACTIVATION → per-element layer normalization over all non-batch dims

#include "vgre/core/device_residency.h"
#include "cudnn_internal.h"
#include "vgre/common/openmp_helper.h"

#include <cmath>
#include <vector>

extern "C" {

static cudnnStatus_t dnnImpl_cudnnNormalizationForwardInference(
    cudnnHandle_t /*handle*/,
    cudnnNormMode_t mode,
    cudnnNormOps_t normOps,
    cudnnNormAlgo_t /*algo*/,
    const void *alpha, const void *beta,
    const cudnnTensorDescriptor_t xDesc, const void *x,
    const cudnnTensorDescriptor_t normScaleBiasDesc,
    const void *normScale, const void *normBias,
    const cudnnTensorDescriptor_t normMeanVarDesc,
    const void *estimatedMean, const void *estimatedVariance,
    double epsilon,
    const cudnnTensorDescriptor_t zDesc, const void *z,
    const cudnnActivationDescriptor_t actDesc,
    const cudnnTensorDescriptor_t yDesc, void *y,
    void * /*workspace*/, size_t /*workspaceSizeInBytes*/)
{
  VGRE_HOST_ARGS(alpha, beta, x, normScale, normBias, estimatedMean, estimatedVariance, z, y);
    if (!xDesc || !yDesc || !x || !y || !normScale || !normBias || !alpha || !beta)
        return CUDNN_STATUS_INVALID_VALUE;
    if (mode != CUDNN_NORM_PER_ACTIVATION && mode != CUDNN_NORM_PER_CHANNEL &&
        mode != CUDNN_NORM_RMS_LAYER)
        return CUDNN_STATUS_BAD_PARAM;
    if (normOps != CUDNN_NORM_OPS_NORM && normOps != CUDNN_NORM_OPS_NORM_ACTIVATION &&
        normOps != CUDNN_NORM_OPS_NORM_ADD_ACTIVATION)
        return CUDNN_STATUS_BAD_PARAM;
    if (!std::isfinite(epsilon) || epsilon < 0.0) return CUDNN_STATUS_BAD_PARAM;
    const bool requestsActivation = normOps == CUDNN_NORM_OPS_NORM_ACTIVATION ||
                                    normOps == CUDNN_NORM_OPS_NORM_ADD_ACTIVATION;
    if (requestsActivation && !actDesc) return CUDNN_STATUS_INVALID_VALUE;
    auto *t = reinterpret_cast<TensorDesc*>(xDesc);
    auto *out = reinterpret_cast<TensorDesc*>(yDesc);
    if (t->n <= 0 || t->c <= 0 || t->h <= 0 || t->w <= 0)
        return CUDNN_STATUS_INVALID_VALUE;
    if (t->n != out->n || t->c != out->c || t->h != out->h || t->w != out->w ||
        t->dtype != out->dtype)
        return CUDNN_STATUS_INVALID_VALUE;
    if (t->dtype != CUDNN_DATA_FLOAT) return CUDNN_STATUS_NOT_SUPPORTED;
    if ((zDesc == nullptr) != (z == nullptr)) return CUDNN_STATUS_INVALID_VALUE;
    if (zDesc) {
        const auto *zt = reinterpret_cast<const TensorDesc*>(zDesc);
        if (zt->n != t->n || zt->c != t->c || zt->h != t->h || zt->w != t->w ||
            zt->dtype != t->dtype)
            return CUDNN_STATUS_INVALID_VALUE;
    }
    int N = t->n, C = t->c, HW = t->h * t->w;
    float a = *(const float*)alpha, b_scale = *(const float*)beta;
    const float *xf = static_cast<const float*>(x);
    float *yf = static_cast<float*>(y);
    const float *sc = static_cast<const float*>(normScale);
    const float *bi = static_cast<const float*>(normBias);
    const float *mu = static_cast<const float*>(estimatedMean);
    const float *va = static_cast<const float*>(estimatedVariance);

    // The descriptor is required whenever the selected operation includes activation.
    const ActDesc *act = static_cast<const ActDesc*>(actDesc);
    if (requestsActivation && !isValidActivationDescriptor(*act))
        return CUDNN_STATUS_BAD_PARAM;
    const bool fuse_act = requestsActivation;
    const float *zf = (normOps == CUDNN_NORM_OPS_NORM_ADD_ACTIVATION && z)
        ? static_cast<const float*>(z) : nullptr;

    if (mode == CUDNN_NORM_PER_CHANNEL) {
        // Fused BN+ReLU: single pass O(N·C·H·W), no intermediate buffer
        #ifdef _OPENMP
        #pragma omp parallel for OMP_COLLAPSE(2) if (N * C * HW > 1024)
        #endif
        for (int n = 0; n < N; ++n)
        for (int c = 0; c < C; ++c)
        for (int hw = 0; hw < HW; ++hw) {
            int idx = (n * C + c) * HW + hw;
            float xhat = (xf[idx] - mu[c]) / std::sqrt(va[c] + static_cast<float>(epsilon));
            float yval = sc[c] * xhat + bi[c];
            if (zf) yval += zf[idx];
            if (fuse_act) yval = applyActivation(yval, *act);
            yf[idx] = a * yval + (b_scale == 0.f ? 0.f : b_scale * yf[idx]);
        }
    } else if (mode == CUDNN_NORM_RMS_LAYER) {
        // RMSNorm inference: y[i] = x[i] / rms * scale[i]
        // where rms = sqrt(mean(x²) + eps).  No mean subtraction — only
        // root-mean-square normalisation.  Used by LLaMA, Mistral, Gemma.
        // Math: RMS(x) = sqrt((1/D) * sum_i x[i]²),  y = x/RMS * scale.
        // Complexity: O(N*D), single pass with Kahan-compensated accumulation.
        int D = C * HW;
        #ifdef _OPENMP
        #pragma omp parallel for if (N > 1)
        #endif
        for (int n = 0; n < N; ++n) {
            const float *xn = xf + n * D;
            float       *yn = yf + n * D;
            // Kahan compensated sum of squares for numerical stability:
            // error bound O(ε) vs O(D·ε) for naive sum.
            double sum2 = 0.0, comp = 0.0;
            for (int i = 0; i < D; ++i) {
                double v = static_cast<double>(xn[i]) * xn[i];
                double y_k = v - comp;
                double t   = sum2 + y_k;
                comp  = (t - sum2) - y_k;
                sum2  = t;
            }
            float rms     = std::sqrt(static_cast<float>(sum2 / D) + static_cast<float>(epsilon));
            float inv_rms = 1.0f / rms;
            for (int i = 0; i < D; ++i) {
                float yval = xn[i] * inv_rms * sc[i];
                const int idx = n * D + i;
                if (zf) yval += zf[idx];
                if (fuse_act) yval = applyActivation(yval, *act);
                yn[i] = a * yval + (b_scale == 0.f ? 0.f : b_scale * yn[i]);
            }
        }
    } else {
        // Layer norm inference: normalize over all C*HW elements per sample
        int D = C * HW;
        #ifdef _OPENMP
        #pragma omp parallel for if (N > 1)
        #endif
        for (int n = 0; n < N; ++n) {
            const float *xn = xf + n * D;
            float *yn = yf + n * D;
            double sum = 0.0, sum2 = 0.0;
            for (int i = 0; i < D; ++i) { sum += xn[i]; sum2 += static_cast<double>(xn[i]) * xn[i]; }
            float mean_n = static_cast<float>(sum / D);
            float var_n  = static_cast<float>(sum2 / D - static_cast<double>(mean_n) * mean_n);
            float inv_std = 1.0f / std::sqrt(var_n + static_cast<float>(epsilon));
            for (int i = 0; i < D; ++i) {
                float xhat = (xn[i] - mean_n) * inv_std;
                float yval = sc[i] * xhat + bi[i];
                const int idx = n * D + i;
                if (zf) yval += zf[idx];
                if (fuse_act) yval = applyActivation(yval, *act);
                yn[i] = a * yval + (b_scale == 0.f ? 0.f : b_scale * yn[i]);
            }
        }
    }
    (void)normScaleBiasDesc; (void)normMeanVarDesc;
    return CUDNN_STATUS_SUCCESS;
}

// cudnnNormalizationForwardInference with its tensors staged (DnnStage): the caller's layouts and types.
cudnnStatus_t cudnnNormalizationForwardInference(
    cudnnHandle_t handle,
    cudnnNormMode_t mode,
    cudnnNormOps_t normOps,
    cudnnNormAlgo_t algo,
    const void *alpha,
    const void *beta,
    const cudnnTensorDescriptor_t xDesc,
    const void *x,
    const cudnnTensorDescriptor_t normScaleBiasDesc,
    const void *normScale,
    const void *normBias,
    const cudnnTensorDescriptor_t normMeanVarDesc,
    const void *estimatedMean,
    const void *estimatedVariance,
    double epsilon,
    const cudnnTensorDescriptor_t zDesc,
    const void *z,
    const cudnnActivationDescriptor_t actDesc,
    const cudnnTensorDescriptor_t yDesc,
    void *y,
    void * workspace,
    size_t workspaceSizeInBytes)
{
  VGRE_HOST_ARGS(alpha, beta, x, normScale, normBias, estimatedMean, estimatedVariance, z, y, workspace);
    DnnStage st(DnnStage::kFloats);
    const void* x_s = st.in(xDesc, x);
    const void* normScale_s = st.in(normScaleBiasDesc, normScale);
    const void* normBias_s = st.in(normScaleBiasDesc, normBias);
    const void* estimatedMean_s = st.in(normMeanVarDesc, estimatedMean);
    const void* estimatedVariance_s = st.in(normMeanVarDesc, estimatedVariance);
    const void* z_s = st.in(zDesc, z);
    void* y_s = st.out(yDesc, y);
    if (st.status() != CUDNN_STATUS_SUCCESS) return st.status();
    return st.finish(dnnImpl_cudnnNormalizationForwardInference(handle, mode, normOps, algo, alpha, beta, st.view(xDesc), x_s, st.view(normScaleBiasDesc), normScale_s, normBias_s, st.view(normMeanVarDesc), estimatedMean_s, estimatedVariance_s, epsilon, st.view(zDesc), z_s, actDesc, st.view(yDesc), y_s, workspace, workspaceSizeInBytes));
}


static cudnnStatus_t dnnImpl_cudnnNormalizationForwardTraining(
    cudnnHandle_t /*handle*/,
    cudnnNormMode_t mode,
    cudnnNormOps_t normOps,
    cudnnNormAlgo_t algo,
    const void *alpha, const void *beta,
    const cudnnTensorDescriptor_t xDesc, const void *x,
    const cudnnTensorDescriptor_t normScaleBiasDesc,
    const void *normScale, const void *normBias,
    double exponentialAverageFactor,
    const cudnnTensorDescriptor_t normMeanVarDesc,
    void *resultRunningMean, void *resultRunningVariance,
    double epsilon,
    void *resultSaveMean, void *resultSaveInvVariance,
    const cudnnActivationDescriptor_t /*actDesc*/,
    const cudnnTensorDescriptor_t /*zDesc*/, const void * /*z*/,
    const cudnnTensorDescriptor_t yDesc, void *y,
    void * /*workspace*/, size_t /*workspaceSizeInBytes*/,
    void * /*reserveSpace*/, size_t /*reserveSpaceSizeInBytes*/)
{
  VGRE_HOST_ARGS(alpha, beta, x, normScale, normBias, resultRunningMean, resultRunningVariance, resultSaveMean, resultSaveInvVariance, y);
    if (!xDesc || !yDesc || !x || !y || !normScale || !normBias)
        return CUDNN_STATUS_INVALID_VALUE;
    auto *t = reinterpret_cast<TensorDesc*>(xDesc);
    int N = t->n, C = t->c, HW = t->h * t->w;
    float a = *(const float*)alpha, b_scale = *(const float*)beta;
    const float *xf = static_cast<const float*>(x);
    float *yf = static_cast<float*>(y);
    const float *sc = static_cast<const float*>(normScale);
    const float *bi = static_cast<const float*>(normBias);

    if (mode == CUDNN_NORM_PER_CHANNEL) {
        // Per-channel batch norm training: statistics over N*HW per channel
        // Uses Welford online algorithm for numerically stable mean/variance
        int group = N * HW;
        std::vector<float> mean(C, 0.f), var(C, 0.f);
        for (int c = 0; c < C; ++c) {
            // Welford online algorithm for numerically stable mean/variance
            // Invariant: M2_n = M2_{n-1} + (x-mean_{n-1})(x-mean_n)
            double welford_mean = 0.0, M2 = 0.0;
            int count = 0;
            for (int hw = 0; hw < HW; ++hw) {
                for (int n = 0; n < N; ++n) {
                    float xval = xf[(n * C + c) * HW + hw];
                    ++count;
                    double delta = xval - welford_mean;
                    welford_mean += delta / count;
                    double delta2 = xval - welford_mean;
                    // Welford invariant: M2_n = M2_{n-1} + (x-mean_{n-1})(x-mean_n)
                    M2 += delta * delta2;
                }
            }
            mean[c] = static_cast<float>(welford_mean);
            // Population variance (consistent with two-pass BN training)
            var[c]  = (count > 1) ? static_cast<float>(M2 / count) : 0.f;
        }
        float ema = static_cast<float>(exponentialAverageFactor);
        float ema1 = 1.0f - ema;
        if (resultRunningMean) {
            float *rm = static_cast<float*>(resultRunningMean);
            for (int c = 0; c < C; ++c) rm[c] = ema * mean[c] + ema1 * rm[c];
        }
        if (resultRunningVariance) {
            float *rv = static_cast<float*>(resultRunningVariance);
            float corr = (group > 1) ? static_cast<float>(group) / (group - 1) : 1.0f;
            for (int c = 0; c < C; ++c) rv[c] = ema * var[c] * corr + ema1 * rv[c];
        }
        if (resultSaveMean)       memcpy(resultSaveMean,       mean.data(), C * sizeof(float));
        if (resultSaveInvVariance) {
            float *siv = static_cast<float*>(resultSaveInvVariance);
            for (int c = 0; c < C; ++c) siv[c] = 1.0f / std::sqrt(var[c] + static_cast<float>(epsilon));
        }
        #ifdef _OPENMP
        #pragma omp parallel for OMP_COLLAPSE(2) if (N * C * HW > 1024)
        #endif
        for (int n = 0; n < N; ++n)
        for (int c = 0; c < C; ++c)
        for (int hw = 0; hw < HW; ++hw) {
            int idx = (n * C + c) * HW + hw;
            float inv_std = 1.0f / std::sqrt(var[c] + static_cast<float>(epsilon));
            float xhat = (xf[idx] - mean[c]) * inv_std;
            yf[idx] = a * (sc[c] * xhat + bi[c]) + b_scale * yf[idx];
        }
    } else {
        // Per-activation (layer norm): normalize per sample over C*HW
        int D = C * HW;
        std::vector<float> save_mean(N, 0.f), save_inv_var(N, 0.f);
        #ifdef _OPENMP
        #pragma omp parallel for if (N > 1)
        #endif
        for (int n = 0; n < N; ++n) {
            const float *xn = xf + n * D;
            float *yn = yf + n * D;
            double s = 0.0, s2 = 0.0;
            for (int i = 0; i < D; ++i) { s += xn[i]; s2 += static_cast<double>(xn[i]) * xn[i]; }
            float mean_n = static_cast<float>(s / D);
            float var_n  = static_cast<float>(s2 / D - static_cast<double>(mean_n) * mean_n);
            float inv_std = 1.0f / std::sqrt(var_n + static_cast<float>(epsilon));
            save_mean[n] = mean_n;
            save_inv_var[n] = inv_std;
            for (int i = 0; i < D; ++i) {
                float xhat = (xn[i] - mean_n) * inv_std;
                yn[i] = a * (sc[i] * xhat + bi[i]) + b_scale * yn[i];
            }
        }
        if (resultSaveMean)        memcpy(resultSaveMean,        save_mean.data(),    N * sizeof(float));
        if (resultSaveInvVariance) memcpy(resultSaveInvVariance, save_inv_var.data(), N * sizeof(float));
    }
    (void)normScaleBiasDesc; (void)normMeanVarDesc; (void)yDesc;
    (void)normOps; (void)algo;
    return CUDNN_STATUS_SUCCESS;
}

// cudnnNormalizationForwardTraining with its tensors staged (DnnStage): the caller's layouts and types.
cudnnStatus_t cudnnNormalizationForwardTraining(
    cudnnHandle_t handle,
    cudnnNormMode_t mode,
    cudnnNormOps_t normOps,
    cudnnNormAlgo_t algo,
    const void *alpha,
    const void *beta,
    const cudnnTensorDescriptor_t xDesc,
    const void *x,
    const cudnnTensorDescriptor_t normScaleBiasDesc,
    const void *normScale,
    const void *normBias,
    double exponentialAverageFactor,
    const cudnnTensorDescriptor_t normMeanVarDesc,
    void *resultRunningMean,
    void *resultRunningVariance,
    double epsilon,
    void *resultSaveMean,
    void *resultSaveInvVariance,
    const cudnnActivationDescriptor_t actDesc,
    const cudnnTensorDescriptor_t zDesc,
    const void * z,
    const cudnnTensorDescriptor_t yDesc,
    void *y,
    void * workspace,
    size_t workspaceSizeInBytes,
    void * reserveSpace,
    size_t reserveSpaceSizeInBytes)
{
  VGRE_HOST_ARGS(alpha, beta, x, normScale, normBias, resultRunningMean, resultRunningVariance, resultSaveMean, resultSaveInvVariance, y, z, workspace, reserveSpace);
    DnnStage st(DnnStage::kFloats);
    const void* x_s = st.in(xDesc, x);
    const void* normScale_s = st.in(normScaleBiasDesc, normScale);
    const void* normBias_s = st.in(normScaleBiasDesc, normBias);
    void* resultRunningMean_s = st.out(normMeanVarDesc, resultRunningMean);
    void* resultRunningVariance_s = st.out(normMeanVarDesc, resultRunningVariance);
    void* resultSaveMean_s = st.out(normMeanVarDesc, resultSaveMean);
    void* resultSaveInvVariance_s = st.out(normMeanVarDesc, resultSaveInvVariance);
    void* y_s = st.out(yDesc, y);
    if (st.status() != CUDNN_STATUS_SUCCESS) return st.status();
    return st.finish(dnnImpl_cudnnNormalizationForwardTraining(handle, mode, normOps, algo, alpha, beta, st.view(xDesc), x_s, st.view(normScaleBiasDesc), normScale_s, normBias_s, exponentialAverageFactor, st.view(normMeanVarDesc), resultRunningMean_s, resultRunningVariance_s, epsilon, resultSaveMean_s, resultSaveInvVariance_s, actDesc, zDesc, z, st.view(yDesc), y_s, workspace, workspaceSizeInBytes, reserveSpace, reserveSpaceSizeInBytes));
}


static cudnnStatus_t dnnImpl_cudnnNormalizationBackward(
    cudnnHandle_t /*handle*/,
    cudnnNormMode_t mode,
    cudnnNormOps_t /*normOps*/,
    cudnnNormAlgo_t /*algo*/,
    const void *alphaDataDiff, const void *betaDataDiff,
    const void *alphaParamDiff, const void *betaParamDiff,
    const cudnnTensorDescriptor_t xDesc, const void *x,
    const cudnnTensorDescriptor_t /*yDesc*/, const void * /*y*/,
    const cudnnTensorDescriptor_t dyDesc, const void *dy,
    const cudnnTensorDescriptor_t /*dzDesc*/, void * /*dz*/,
    const cudnnTensorDescriptor_t dxDesc, void *dx,
    const cudnnTensorDescriptor_t normScaleBiasDesc,
    const void *normScale, const void *normBias,
    void *resultBnScaleDiff, void *resultBnBiasDiff,
    double epsilon,
    const cudnnTensorDescriptor_t /*savedMeanVarDesc*/,
    const void *savedMean, const void *savedInvVariance,
    const cudnnActivationDescriptor_t /*actDesc*/,
    void * /*workspace*/, size_t /*workspaceSizeInBytes*/,
    void * /*reserveSpace*/, size_t /*reserveSpaceSizeInBytes*/)
{
  VGRE_HOST_ARGS(alphaDataDiff, betaDataDiff, alphaParamDiff, betaParamDiff, x, dy, dx, normScale, normBias, resultBnScaleDiff, resultBnBiasDiff, savedMean, savedInvVariance);
    if (!xDesc || !dyDesc || !dxDesc || !x || !dy || !dx || !normScale)
        return CUDNN_STATUS_INVALID_VALUE;
    auto *t = reinterpret_cast<TensorDesc*>(xDesc);
    int N = t->n, C = t->c, HW = t->h * t->w;
    float adD = *(const float*)alphaDataDiff,  bdD = *(const float*)betaDataDiff;
    float adP = *(const float*)alphaParamDiff, bdP = *(const float*)betaParamDiff;
    const float *xf  = static_cast<const float*>(x);
    const float *dyf = static_cast<const float*>(dy);
    float *dxf = static_cast<float*>(dx);
    const float *sc = static_cast<const float*>(normScale);

    if (mode == CUDNN_NORM_PER_CHANNEL) {
        // BN backward: dX[n,c,h,w] = γ[c]·σ⁻¹[c]/M·(M·dY - Σ_all dY - x̂·Σ_all dY·x̂)
        // where M = N·H·W, sums are over all (n,h,w) for the same channel c.
        // Math: Ioffe & Szegedy 2015 eq. (3), with Σ over the full N·HW group.
        // Complexity: O(N·C·H·W) — two passes over the data.
        const float *mu_s   = static_cast<const float*>(savedMean);
        const float *ivar_s = static_cast<const float*>(savedInvVariance);
        if (!mu_s || !ivar_s) return CUDNN_STATUS_INVALID_VALUE;
        int M = N * HW;  // full group size per channel
        // Pass 1: accumulate per-channel sums over ALL n and hw.
        std::vector<double> sum_dy_c(C, 0.0), sum_dy_xhat_c(C, 0.0);
        for (int c = 0; c < C; ++c) {
            for (int n = 0; n < N; ++n) for (int hw = 0; hw < HW; ++hw) {
                int idx = (n * C + c) * HW + hw;
                float xhat = (xf[idx] - mu_s[c]) * ivar_s[c];
                sum_dy_c[c]      += dyf[idx];
                sum_dy_xhat_c[c] += dyf[idx] * xhat;
            }
        }
        // Write dScale = adP·(Σ dY·x̂) + bdP·dScale
        if (resultBnScaleDiff) {
            float *ds = static_cast<float*>(resultBnScaleDiff);
            for (int c = 0; c < C; ++c)
                ds[c] = adP * static_cast<float>(sum_dy_xhat_c[c]) + bdP * ds[c];
        }
        // Write dBias = adP·(Σ dY) + bdP·dBias
        if (resultBnBiasDiff) {
            float *db = static_cast<float*>(resultBnBiasDiff);
            for (int c = 0; c < C; ++c)
                db[c] = adP * static_cast<float>(sum_dy_c[c]) + bdP * db[c];
        }
        // Pass 2: compute dX using the full-group sums (correct Ioffe-Szegedy formula).
        #ifdef _OPENMP
        #pragma omp parallel for collapse(2) if (N * C * HW > 1024)
        #endif
        for (int n = 0; n < N; ++n)
        for (int c = 0; c < C; ++c)
        for (int hw = 0; hw < HW; ++hw) {
            int idx = (n * C + c) * HW + hw;
            float xhat = (xf[idx] - mu_s[c]) * ivar_s[c];
            float dx_val = sc[c] * ivar_s[c] / static_cast<float>(M) *
                (static_cast<float>(M) * dyf[idx]
                 - static_cast<float>(sum_dy_c[c])
                 - xhat * static_cast<float>(sum_dy_xhat_c[c]));
            dxf[idx] = adD * dx_val + bdD * dxf[idx];
        }
    } else {
        // Per-activation (layer norm) backward
        const float *inv_std_s = static_cast<const float*>(savedInvVariance);
        const float *mean_s    = static_cast<const float*>(savedMean);
        if (!inv_std_s || !mean_s) return CUDNN_STATUS_INVALID_VALUE;
        int D = C * HW;
        std::vector<float> dsc(D, 0.f), dbi_v(D, 0.f);
        for (int n = 0; n < N; ++n) {
            const float *xn  = xf  + n * D;
            const float *dyn = dyf + n * D;
            float inv_std = inv_std_s[n];
            float mean_n  = mean_s[n];
            for (int i = 0; i < D; ++i) {
                float xhat = (xn[i] - mean_n) * inv_std;
                dsc[i]  += dyn[i] * xhat;
                dbi_v[i] += dyn[i];
            }
        }
        if (resultBnScaleDiff) {
            float *ds = static_cast<float*>(resultBnScaleDiff);
            for (int i = 0; i < D; ++i) ds[i] = adP * dsc[i] + bdP * ds[i];
        }
        if (resultBnBiasDiff) {
            float *db = static_cast<float*>(resultBnBiasDiff);
            for (int i = 0; i < D; ++i) db[i] = adP * dbi_v[i] + bdP * db[i];
        }
        #ifdef _OPENMP
        #pragma omp parallel for if (N > 1)
        #endif
        for (int n = 0; n < N; ++n) {
            const float *xn  = xf  + n * D;
            const float *dyn = dyf + n * D;
            float *dxn = dxf + n * D;
            float inv_std = inv_std_s[n];
            float mean_n  = mean_s[n];
            double sum_dy = 0.0, sum_dy_xhat = 0.0;
            for (int i = 0; i < D; ++i) {
                float xhat = (xn[i] - mean_n) * inv_std;
                sum_dy      += dyn[i];
                sum_dy_xhat += dyn[i] * xhat;
            }
            for (int i = 0; i < D; ++i) {
                float xhat = (xn[i] - mean_n) * inv_std;
                float dx_val = sc[i] * inv_std / D *
                    (D * dyn[i] - static_cast<float>(sum_dy) - xhat * static_cast<float>(sum_dy_xhat));
                dxn[i] = adD * dx_val + bdD * dxn[i];
            }
        }
    }
    (void)normScaleBiasDesc; (void)dxDesc; (void)normBias;
    return CUDNN_STATUS_SUCCESS;
}

// cudnnNormalizationBackward with its tensors staged (DnnStage): the caller's layouts and types.
cudnnStatus_t cudnnNormalizationBackward(
    cudnnHandle_t handle,
    cudnnNormMode_t mode,
    cudnnNormOps_t normOps,
    cudnnNormAlgo_t algo,
    const void *alphaDataDiff,
    const void *betaDataDiff,
    const void *alphaParamDiff,
    const void *betaParamDiff,
    const cudnnTensorDescriptor_t xDesc,
    const void *x,
    const cudnnTensorDescriptor_t yDesc,
    const void * y,
    const cudnnTensorDescriptor_t dyDesc,
    const void *dy,
    const cudnnTensorDescriptor_t dzDesc,
    void * dz,
    const cudnnTensorDescriptor_t dxDesc,
    void *dx,
    const cudnnTensorDescriptor_t normScaleBiasDesc,
    const void *normScale,
    const void *normBias,
    void *resultBnScaleDiff,
    void *resultBnBiasDiff,
    double epsilon,
    const cudnnTensorDescriptor_t savedMeanVarDesc,
    const void *savedMean,
    const void *savedInvVariance,
    const cudnnActivationDescriptor_t actDesc,
    void * workspace,
    size_t workspaceSizeInBytes,
    void * reserveSpace,
    size_t reserveSpaceSizeInBytes)
{
  VGRE_HOST_ARGS(alphaDataDiff, betaDataDiff, alphaParamDiff, betaParamDiff, x, dy, dx, normScale, normBias, resultBnScaleDiff, resultBnBiasDiff, savedMean, savedInvVariance, y, dz, workspace, reserveSpace);
    DnnStage st(DnnStage::kFloats);
    const void* x_s = st.in(xDesc, x);
    const void* dy_s = st.in(dyDesc, dy);
    void* dx_s = st.out(dxDesc, dx);
    const void* normScale_s = st.in(normScaleBiasDesc, normScale);
    const void* normBias_s = st.in(normScaleBiasDesc, normBias);
    void* resultBnScaleDiff_s = st.out(normScaleBiasDesc, resultBnScaleDiff);
    void* resultBnBiasDiff_s = st.out(normScaleBiasDesc, resultBnBiasDiff);
    const void* savedMean_s = st.in(savedMeanVarDesc, savedMean);
    const void* savedInvVariance_s = st.in(savedMeanVarDesc, savedInvVariance);
    if (st.status() != CUDNN_STATUS_SUCCESS) return st.status();
    return st.finish(dnnImpl_cudnnNormalizationBackward(handle, mode, normOps, algo, alphaDataDiff, betaDataDiff, alphaParamDiff, betaParamDiff, st.view(xDesc), x_s, yDesc, y, st.view(dyDesc), dy_s, dzDesc, dz, st.view(dxDesc), dx_s, st.view(normScaleBiasDesc), normScale_s, normBias_s, resultBnScaleDiff_s, resultBnBiasDiff_s, epsilon, st.view(savedMeanVarDesc), savedMean_s, savedInvVariance_s, actDesc, workspace, workspaceSizeInBytes, reserveSpace, reserveSpaceSizeInBytes));
}


} // extern "C"
