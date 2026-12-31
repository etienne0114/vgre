// cuDNN softmax forward + backward
//
// CUDNN_SOFTMAX_FAST (0) and CUDNN_SOFTMAX_ACCURATE (1) both use max-subtracted
// exp/sum on CPU — the GPU-FAST skips max subtraction to avoid a global reduce,
// but on CPU the overhead is negligible and max subtraction prevents overflow.
// CUDNN_SOFTMAX_LOG (2): log-softmax = x_i - max - log(sum(exp(x-max))).

#include "vgre/core/device_residency.h"
#include "cudnn_internal.h"

#include "vgre/common/openmp_helper.h"
#include <algorithm>
#include <cmath>

namespace {
// alpha * v + beta * old; what a zero beta multiplies is not read (it may be a NaN).
inline float blend(float a, float v, float b, float old) { return a * v + (b != 0.0f ? b * old : 0.0f); }
}  // namespace

extern "C" {

static cudnnStatus_t dnnImpl_cudnnSoftmaxForward(
    cudnnHandle_t /*handle*/, cudnnSoftmaxAlgorithm_t algo, cudnnSoftmaxMode_t mode, const void *alpha,
    const cudnnTensorDescriptor_t xDesc, const void *x, const void *beta, const cudnnTensorDescriptor_t yDesc,
    void *y)
{
  VGRE_HOST_ARGS(alpha, x, beta, y);
    if (!xDesc || !yDesc || !x || !y || !alpha || !beta) return CUDNN_STATUS_BAD_PARAM;
    auto* t=(TensorDesc*)xDesc; auto* ty=(TensorDesc*)yDesc;
    if (t->n*t->c*t->h*t->w != ty->n*ty->c*ty->h*ty->w) return CUDNN_STATUS_BAD_PARAM;
    int N=t->n, C=t->c, HW=t->h*t->w;
    float a=*(const float*)alpha, b=*(const float*)beta;
    const float* xf=(const float*)x; float* yf=(float*)y;

    // mode=0: CUDNN_SOFTMAX_MODE_INSTANCE (softmax over all C*H*W per sample)
    // mode=1: CUDNN_SOFTMAX_MODE_CHANNEL  (softmax over C per spatial position)
    const bool doLog = (algo == 2);

    if (mode == 0) {
        int VEC = C * HW;
        #ifdef _OPENMP
        #pragma omp parallel for if (N > 4)
        #endif
        for (int n=0; n<N; ++n) {
            const float* row = xf + n*VEC;
            float* out = yf + n*VEC;
            float maxv = *std::max_element(row, row+VEC);
            float sum = 0.f;
            for (int i=0; i<VEC; ++i) sum += expf(row[i] - maxv);
            if (doLog) {
                float logSum = maxv + logf(sum);
                for (int i=0; i<VEC; ++i) out[i] = blend(a, (row[i] - logSum), b, out[i]);
            } else {
                for (int i=0; i<VEC; ++i) out[i] = blend(a, (expf(row[i]-maxv)/sum), b, out[i]);
            }
        }
    } else {
        #ifdef _OPENMP
        #pragma omp parallel for OMP_COLLAPSE(2) if (N * HW > 1024)
        #endif
        for (int n=0; n<N; ++n)
        for (int hw=0; hw<HW; ++hw) {
            float maxv = xf[n*C*HW + 0*HW + hw];
            for (int c=1; c<C; ++c) maxv = std::max(maxv, xf[n*C*HW + c*HW + hw]);
            float sum = 0.f;
            for (int c=0; c<C; ++c) sum += expf(xf[n*C*HW + c*HW + hw] - maxv);
            if (doLog) {
                float logSum = maxv + logf(sum);
                for (int c=0; c<C; ++c) {
                    int idx = n*C*HW + c*HW + hw;
                    yf[idx] = blend(a, (xf[idx] - logSum), b, yf[idx]);
                }
            } else {
                for (int c=0; c<C; ++c) {
                    int idx = n*C*HW + c*HW + hw;
                    float v = expf(xf[idx] - maxv) / sum;
                    yf[idx] = blend(a, v, b, yf[idx]);
                }
            }
        }
    }
    return CUDNN_STATUS_SUCCESS;
}

// cudnnSoftmaxForward with its tensors staged (DnnStage): the caller's layouts and types.
cudnnStatus_t cudnnSoftmaxForward(
    cudnnHandle_t u0, cudnnSoftmaxAlgorithm_t algo, cudnnSoftmaxMode_t mode, const void *alpha,
    const cudnnTensorDescriptor_t xDesc, const void *x, const void *beta, const cudnnTensorDescriptor_t yDesc,
    void *y)
{
  VGRE_DNN_CALL(cudnnSoftmaxForward, u0, algo, mode, vgre::api::scalar(alpha, sizeof(float)), xDesc, x,
      vgre::api::scalar(beta, sizeof(float)), yDesc, y);
  VGRE_HOST_ARGS(alpha, x, beta, y);
    DnnStage st(DnnStage::kFloats);
    const void* x_s = st.in(xDesc, x);
    void* y_s = st.out(yDesc, y);
    if (st.status() != CUDNN_STATUS_SUCCESS) return vgre_dnn::done(__func__, st.status());
    return vgre_dnn::done(__func__, st.finish(dnnImpl_cudnnSoftmaxForward(u0, algo, mode, alpha, st.view(xDesc), x_s, beta, st.view(yDesc), y_s)));
}


static cudnnStatus_t dnnImpl_cudnnSoftmaxBackward(
    cudnnHandle_t /*handle*/, cudnnSoftmaxAlgorithm_t algo, cudnnSoftmaxMode_t mode, const void *alpha,
    const cudnnTensorDescriptor_t yDesc, const void *y, const cudnnTensorDescriptor_t dyDesc, const void *dy,
    const void *beta, const cudnnTensorDescriptor_t dxDesc, void *dx)
{
  VGRE_HOST_ARGS(alpha, y, dy, beta, dx);
    if (!yDesc || !dyDesc || !dxDesc || !y || !dy || !dx || !alpha || !beta)
        return CUDNN_STATUS_BAD_PARAM;

    auto* ty=(TensorDesc*)yDesc; auto* tdy=(TensorDesc*)dyDesc; auto* tdx=(TensorDesc*)dxDesc;
    int Ny = ty->n*ty->c*ty->h*ty->w;
    int Nd = tdy->n*tdy->c*tdy->h*tdy->w;
    int Ndx = tdx->n*tdx->c*tdx->h*tdx->w;
    if (Ny != Nd || Ny != Ndx) return CUDNN_STATUS_BAD_PARAM;

    int N=ty->n, C=ty->c, HW=ty->h*ty->w;
    float a=*(const float*)alpha, b=*(const float*)beta;
    const float* yf=(const float*)y;
    const float* dyf=(const float*)dy;
    float* dxf=(float*)dx;

    // For log-softmax backward: dx_i = dy_i - exp(y_i) * sum(dy)
    // For regular softmax backward (FAST or ACCURATE): dx_i = y_i*(dy_i - sum(dy_j*y_j))
    const bool doLog = (algo == 2);

    if (mode == 0) {
        int VEC = C * HW;
        #ifdef _OPENMP
        #pragma omp parallel for if (N > 4)
        #endif
        for (int n=0; n<N; ++n) {
            if (doLog) {
                float sum_dy = 0.f;
                for (int i=0; i<VEC; ++i) sum_dy += dyf[n*VEC+i];
                for (int i=0; i<VEC; ++i) {
                    float v = dyf[n*VEC+i] - expf(yf[n*VEC+i]) * sum_dy;
                    dxf[n*VEC+i] = blend(a, v, b, dxf[n*VEC+i]);
                }
            } else {
                float sum_dy_y = 0.f;
                for (int i=0; i<VEC; ++i)
                    sum_dy_y += dyf[n*VEC+i] * yf[n*VEC+i];
                for (int i=0; i<VEC; ++i) {
                    float v = yf[n*VEC+i] * (dyf[n*VEC+i] - sum_dy_y);
                    dxf[n*VEC+i] = blend(a, v, b, dxf[n*VEC+i]);
                }
            }
        }
    } else {
        #ifdef _OPENMP
        #pragma omp parallel for OMP_COLLAPSE(2) if (N * HW > 1024)
        #endif
        for (int n=0; n<N; ++n)
        for (int hw=0; hw<HW; ++hw) {
            if (doLog) {
                float sum_dy = 0.f;
                for (int c=0; c<C; ++c) sum_dy += dyf[n*C*HW + c*HW + hw];
                for (int c=0; c<C; ++c) {
                    int idx = n*C*HW + c*HW + hw;
                    float v = dyf[idx] - expf(yf[idx]) * sum_dy;
                    dxf[idx] = blend(a, v, b, dxf[idx]);
                }
            } else {
                float sum_dy_y = 0.f;
                for (int c=0; c<C; ++c) {
                    int idx = n*C*HW + c*HW + hw;
                    sum_dy_y += dyf[idx] * yf[idx];
                }
                for (int c=0; c<C; ++c) {
                    int idx = n*C*HW + c*HW + hw;
                    float v = yf[idx] * (dyf[idx] - sum_dy_y);
                    dxf[idx] = blend(a, v, b, dxf[idx]);
                }
            }
        }
    }
    return CUDNN_STATUS_SUCCESS;
}

// cudnnSoftmaxBackward with its tensors staged (DnnStage): the caller's layouts and types.
cudnnStatus_t cudnnSoftmaxBackward(
    cudnnHandle_t u0, cudnnSoftmaxAlgorithm_t algo, cudnnSoftmaxMode_t mode, const void *alpha,
    const cudnnTensorDescriptor_t yDesc, const void *y, const cudnnTensorDescriptor_t dyDesc, const void *dy,
    const void *beta, const cudnnTensorDescriptor_t dxDesc, void *dx)
{
  VGRE_DNN_CALL(cudnnSoftmaxBackward, u0, algo, mode, vgre::api::scalar(alpha, sizeof(float)), yDesc, y, dyDesc, dy,
      vgre::api::scalar(beta, sizeof(float)), dxDesc, dx);
  VGRE_HOST_ARGS(alpha, y, dy, beta, dx);
    DnnStage st(DnnStage::kFloats);
    const void* y_s = st.in(yDesc, y);
    const void* dy_s = st.in(dyDesc, dy);
    void* dx_s = st.out(dxDesc, dx);
    if (st.status() != CUDNN_STATUS_SUCCESS) return vgre_dnn::done(__func__, st.status());
    return vgre_dnn::done(__func__, st.finish(dnnImpl_cudnnSoftmaxBackward(u0, algo, mode, alpha, st.view(yDesc), y_s, st.view(dyDesc), dy_s, beta, st.view(dxDesc), dx_s)));
}


} // extern "C"
