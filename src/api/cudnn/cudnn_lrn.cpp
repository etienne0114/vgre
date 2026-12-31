// cuDNN Local Response Normalization (LRN) — CPU reference implementation.
//
// Supports:
//   - cudnnCreateLRNDescriptor / cudnnDestroyLRNDescriptor
//   - cudnnSetLRNDescriptor / cudnnGetLRNDescriptor
//   - cudnnLRNCrossChannelForward
//   - cudnnLRNCrossChannelBackward
//
// LRN formula (cross-channel, dim=1):
//   scale[n,c,h,w] = (k + alpha/N * sum_{j} x[n,j,h,w]^2)^beta
//   y[n,c,h,w]    = x[n,c,h,w] / scale[n,c,h,w]
// where the sum is over the N channels [c - floor(N/2), c + floor((N-1)/2)], clipped to [0,C-1].

#include "vgre/core/device_residency.h"
#include "cudnn_internal.h"
#include "vgre/common/openmp_helper.h"
#include <cmath>
#include <vector>

extern "C" {

// ── Descriptor lifecycle ─────────────────────────────────────────────────────

cudnnStatus_t cudnnCreateLRNDescriptor(
    cudnnLRNDescriptor_t *desc)
{
  VGRE_HOST_ACCESS();
    if (!desc) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    *desc = new LRNDesc{5, 1e-4, 0.75, 2.0};
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}

cudnnStatus_t cudnnDestroyLRNDescriptor(
    cudnnLRNDescriptor_t desc)
{
  VGRE_HOST_ACCESS();
    delete static_cast<LRNDesc*>(desc);
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}

cudnnStatus_t cudnnSetLRNDescriptor(
    cudnnLRNDescriptor_t desc, unsigned int lrnN, double lrnAlpha, double lrnBeta, double lrnK)
{
  VGRE_HOST_ACCESS();
    if (!desc || lrnN < CUDNN_LRN_MIN_N || lrnN > CUDNN_LRN_MAX_N || !(lrnK >= CUDNN_LRN_MIN_K) || !(lrnBeta >= CUDNN_LRN_MIN_BETA))
        return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    auto* d = static_cast<LRNDesc*>(desc);
    d->lrnN     = lrnN;
    d->lrnAlpha = lrnAlpha;
    d->lrnBeta  = lrnBeta;
    d->lrnK     = lrnK;
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}

cudnnStatus_t cudnnGetLRNDescriptor(
    cudnnLRNDescriptor_t desc, unsigned int *lrnN, double *lrnAlpha, double *lrnBeta, double *lrnK)
{
  VGRE_HOST_ARGS(lrnN, lrnAlpha, lrnBeta, lrnK);
    if (!desc || !lrnN || !lrnAlpha || !lrnBeta || !lrnK)
        return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    auto* d = static_cast<LRNDesc*>(desc);
    *lrnN     = d->lrnN;
    *lrnAlpha = d->lrnAlpha;
    *lrnBeta  = d->lrnBeta;
    *lrnK     = d->lrnK;
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}

// ── Forward LRN ──────────────────────────────────────────────────────────────
// y = x / (k + alpha/N * sum_{j in window} x_j^2)^beta

static cudnnStatus_t dnnImpl_cudnnLRNCrossChannelForward(
    cudnnHandle_t handle, cudnnLRNDescriptor_t desc, cudnnLRNMode_t lrnMode, const void *alpha,
    const cudnnTensorDescriptor_t xDesc, const void *x, const void *beta, const cudnnTensorDescriptor_t yDesc,
    void *y)
{
  VGRE_HOST_ARGS(alpha, x, beta, y);
    if (!handle || lrnMode != CUDNN_LRN_CROSS_CHANNEL_DIM1 || !desc || !alpha || !beta || !xDesc || !yDesc || !x || !y)
        return CUDNN_STATUS_BAD_PARAM;

    auto* xd = static_cast<TensorDesc*>(xDesc);
    auto* yd = static_cast<TensorDesc*>(yDesc);
    if (xd->n != yd->n || xd->c != yd->c || xd->h != yd->h || xd->w != yd->w)
        return CUDNN_STATUS_BAD_PARAM;

    auto* lrn = static_cast<LRNDesc*>(desc);
    const int N = xd->n, C = xd->c, H = xd->h, W = xd->w;
    const float a = *(const float*)alpha;
    const float b = *(const float*)beta;
    const float* xptr = static_cast<const float*>(x);
    float*       yptr = static_cast<float*>(y);

    const unsigned lrnN    = lrn->lrnN;
    const double   lrnAlpha = lrn->lrnAlpha;
    const double   lrnBeta  = lrn->lrnBeta;
    const double   lrnK     = lrn->lrnK;

    const int halfWindow = static_cast<int>(lrnN) / 2;

    // Compute scale and output in one pass
    #ifdef _OPENMP
    #pragma omp parallel for OMP_COLLAPSE(2) if (N * H * W > 256)
    #endif
    for (int n = 0; n < N; ++n)
    for (int h = 0; h < H; ++h)
    for (int w = 0; w < W; ++w) {
        // First compute per-channel squared sums
        for (int c = 0; c < C; ++c) {
            double sqSum = 0.0;
            int cStart = c - halfWindow;
            int cEnd   = c + static_cast<int>(lrnN) - halfWindow;
            cStart = std::max(0, cStart);
            cEnd   = std::min(C, cEnd);
            for (int j = cStart; j < cEnd; ++j) {
                float v = xptr[((n * C + j) * H + h) * W + w];
                sqSum += double(v) * double(v);
            }
            double scale = std::pow(lrnK + (lrnAlpha / lrnN) * sqSum, lrnBeta);
            int idx = ((n * C + c) * H + h) * W + w;
            float outVal = xptr[idx] / static_cast<float>(scale);
            yptr[idx] = a * outVal + (b != 0.0f ? b * yptr[idx] : 0.0f);
        }
    }
    return CUDNN_STATUS_SUCCESS;
}

// cudnnLRNCrossChannelForward with its tensors staged (DnnStage): the caller's layouts and types.
cudnnStatus_t cudnnLRNCrossChannelForward(
    cudnnHandle_t handle, cudnnLRNDescriptor_t desc, cudnnLRNMode_t mode, const void *alpha,
    const cudnnTensorDescriptor_t xDesc, const void *x, const void *beta, const cudnnTensorDescriptor_t yDesc,
    void *y)
{
  VGRE_DNN_CALL(cudnnLRNCrossChannelForward, handle, desc, mode, vgre::api::scalar(alpha, sizeof(float)), xDesc, x,
      vgre::api::scalar(beta, sizeof(float)), yDesc, y);
  VGRE_HOST_ARGS(alpha, x, beta, y);
    DnnStage st(DnnStage::kFloats);
    const void* x_s = st.in(xDesc, x);
    void* y_s = st.out(yDesc, y);
    if (st.status() != CUDNN_STATUS_SUCCESS) return vgre_dnn::done(__func__, st.status());
    return vgre_dnn::done(__func__, st.finish(dnnImpl_cudnnLRNCrossChannelForward(handle, desc, mode, alpha, st.view(xDesc), x_s, beta, st.view(yDesc), y_s)));
}


// ── Backward LRN ─────────────────────────────────────────────────────────────
// With B_j = k + alpha/N * sum_{i in window(j)} x_i^2 and y_j = x_j B_j^-beta:
//   dx_c = dy_c B_c^-beta - 2 alpha beta/N * x_c * sum_{j : c in window(j)} dy_j x_j B_j^(-beta-1)
// The windows that hold c mirror window(c): for an even N the two differ.
static cudnnStatus_t dnnImpl_cudnnLRNCrossChannelBackward(cudnnLRNDescriptor_t lrn, const void* alpha,
    const TensorDesc* dyd, const float* dy, const TensorDesc* xd, const float* x, const void* beta,
    const TensorDesc* dxd, float* dx)
{
    const int N = xd->n, C = xd->c, S = xd->h * xd->w, size = static_cast<int>(lrn->lrnN), half = size / 2;
    if (dyd->n != N || dyd->c != C || dyd->h * dyd->w != S || dxd->n != N || dxd->c != C || dxd->h * dxd->w != S)
        return CUDNN_STATUS_BAD_PARAM;
    const float a = *static_cast<const float*>(alpha), b = *static_cast<const float*>(beta);
    const double k = lrn->lrnAlpha / size, power = lrn->lrnBeta;
    #ifdef _OPENMP
    #pragma omp parallel for if (static_cast<size_t>(N) * C * S > 4096)
    #endif
    for (int n = 0; n < N; ++n) {
        std::vector<double> direct(C), across(C);
        const float* xn = x + static_cast<size_t>(n) * C * S;
        const float* gn = dy + static_cast<size_t>(n) * C * S;
        float* out = dx + static_cast<size_t>(n) * C * S;
        for (int s = 0; s < S; ++s) {
            auto at = [&](int c) { return static_cast<size_t>(c) * S + s; };
            for (int j = 0; j < C; ++j) {
                double sq = 0.0;
                for (int i = std::max(0, j - half); i < std::min(C, j + size - half); ++i) sq += double(xn[at(i)]) * xn[at(i)];
                const double base = lrn->lrnK + k * sq, g = gn[at(j)] * std::pow(base, -power);
                direct[j] = g;
                across[j] = g * xn[at(j)] / base;
            }
            for (int c = 0; c < C; ++c) {
                double sum = 0.0;
                for (int j = std::max(0, c - size + half + 1); j <= std::min(C - 1, c + half); ++j) sum += across[j];
                const float g = a * static_cast<float>(direct[c] - 2.0 * k * power * xn[at(c)] * sum);
                out[at(c)] = b != 0.0f ? g + b * out[at(c)] : g;
            }
        }
    }
    return CUDNN_STATUS_SUCCESS;
}

// The gradient needs x and dy; y, the forward pass's output, is not read.
cudnnStatus_t cudnnLRNCrossChannelBackward(
    cudnnHandle_t handle, const cudnnLRNDescriptor_t desc, cudnnLRNMode_t mode, const void* alpha,
    const cudnnTensorDescriptor_t yDesc, const void* y, const cudnnTensorDescriptor_t dyDesc, const void* dy,
    const cudnnTensorDescriptor_t xDesc, const void* x, const void* beta, const cudnnTensorDescriptor_t dxDesc, void* dx)
{
  VGRE_DNN_CALL(cudnnLRNCrossChannelBackward, handle, desc, mode, vgre::api::scalar(alpha, sizeof(float)), yDesc, y,
      dyDesc, dy, xDesc, x, vgre::api::scalar(beta, sizeof(float)), dxDesc, dx);
  VGRE_HOST_ARGS(alpha, y, dy, x, beta, dx);
    if (!handle || !desc || !alpha || !beta || !yDesc || !dyDesc || !xDesc || !dxDesc || !x || !dy || !dx ||
        mode != CUDNN_LRN_CROSS_CHANNEL_DIM1 || desc->lrnN == 0)
        return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    DnnStage st(DnnStage::kFloats);
    const void* x_s = st.in(xDesc, x);
    const void* dy_s = st.in(dyDesc, dy);
    void* dx_s = st.out(dxDesc, dx);
    if (st.status() != CUDNN_STATUS_SUCCESS) return vgre_dnn::done(__func__, st.status());
    return vgre_dnn::done(__func__, st.finish(dnnImpl_cudnnLRNCrossChannelBackward(desc, alpha, st.view(dyDesc), static_cast<const float*>(dy_s),
        st.view(xDesc), static_cast<const float*>(x_s), beta, st.view(dxDesc), static_cast<float*>(dx_s))));
}

} // extern "C"
