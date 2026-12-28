// cuDNN Divisive Normalization — CPU reference implementation.
//
// Divisive normalization divides each element by the local spatial mean
// (within-channel) raised to a power.  It is used in some neuroscience-inspired
// vision models.
//
// APIs:
//   cudnnDivisiveNormalizationForward
//   cudnnDivisiveNormalizationBackward

#include "vgre/core/device_residency.h"
#include "cudnn_internal.h"
#include "vgre/common/openmp_helper.h"
#include <cmath>
#include <vector>

extern "C" {

// ── Forward Divisive Normalization ────────────────────────────────────────────
// For each channel c, spatial position (h,w):
//   mu[c,h,w]   = mean of x[c, h':h'+kh, w':w'+kw] over a spatial window
//   y[c,h,w]    = x[c,h,w] / (mu[c,h,w]^2 + eps)^beta
//
// The "means" input is pre-computed local means (or can be nullptr).
// The "temp" buffer is scratch space (ignored in CPU reference).

static cudnnStatus_t dnnImpl_cudnnDivisiveNormalizationForward(
    cudnnHandle_t /*handle*/,
    cudnnTensorDescriptor_t xDesc,
    const void* x,
    const void* means,
    void* /*temp*/,
    cudnnTensorDescriptor_t yDesc,
    void* y)
{
  VGRE_HOST_ARGS(x, means, y);
    if (!xDesc || !yDesc || !x || !y)
        return CUDNN_STATUS_INVALID_VALUE;

    auto* xd = static_cast<TensorDesc*>(xDesc);
    auto* yd = static_cast<TensorDesc*>(yDesc);
    if (xd->n != yd->n || xd->c != yd->c || xd->h != yd->h || xd->w != yd->w)
        return CUDNN_STATUS_INVALID_VALUE;

    const int N = xd->n, C = xd->c, H = xd->h, W = xd->w;
    const float* xptr = static_cast<const float*>(x);
    const float* mptr = static_cast<const float*>(means);
    float*       yptr = static_cast<float*>(y);

    // Normalization hyperparameters. cuDNN 6.x did not pass an LRN descriptor
    // to this function; override via env vars for production flexibility.
    static const double eps  = []() -> double {
        const char* e = ::getenv("VGRE_DIVNORM_EPS");
        if (e) { try { double v = std::stod(e); if (v > 0) return v; } catch (...) {} }
        return 1.0;
    }();
    static const double beta = []() -> double {
        const char* e = ::getenv("VGRE_DIVNORM_BETA");
        if (e) { try { double v = std::stod(e); if (v > 0 && v <= 10) return v; } catch (...) {} }
        return 0.5;
    }();
    static const int pad = []() -> int {
        const char* e = ::getenv("VGRE_DIVNORM_PAD");
        if (e) { try { int v = std::stoi(e); if (v >= 0 && v <= 8) return v; } catch (...) {} }
        return 1;  // 3×3 spatial window
    }();

    #ifdef _OPENMP
    #pragma omp parallel for if (N * C > 4)
    #endif
    for (int n = 0; n < N; ++n)
    for (int c = 0; c < C; ++c) {
        // Build local mean map
        std::vector<float> localMean(H * W, 0.f);
        for (int h = 0; h < H; ++h)
        for (int w = 0; w < W; ++w) {
            float sum = 0.f;
            int cnt = 0;
            for (int dh = -pad; dh <= pad; ++dh)
            for (int dw = -pad; dw <= pad; ++dw) {
                int hh = h + dh;
                int ww = w + dw;
                if (hh < 0 || hh >= H || ww < 0 || ww >= W) continue;
                sum += xptr[((n * C + c) * H + hh) * W + ww];
                ++cnt;
            }
            localMean[h * W + w] = (cnt > 0) ? (sum / cnt) : 0.f;
        }

        for (int h = 0; h < H; ++h)
        for (int w = 0; w < W; ++w) {
            int idx = ((n * C + c) * H + h) * W + w;
            float mu = mptr ? mptr[idx] : localMean[h * W + w];
            float denom = static_cast<float>(std::pow(double(mu) * double(mu) + eps, beta));
            yptr[idx] = xptr[idx] / denom;
        }
    }
    return CUDNN_STATUS_SUCCESS;
}

// cudnnDivisiveNormalizationForward with its tensors staged (DnnStage): the caller's layouts and types.
cudnnStatus_t cudnnDivisiveNormalizationForward(
    cudnnHandle_t handle,
    cudnnTensorDescriptor_t xDesc,
    const void* x,
    const void* means,
    void* temp,
    cudnnTensorDescriptor_t yDesc,
    void* y)
{
  VGRE_HOST_ARGS(x, means, y, temp);
    if (xDesc && ((const TensorDesc*)xDesc)->nbDims > 4) return CUDNN_STATUS_NOT_SUPPORTED;
    if (yDesc && ((const TensorDesc*)yDesc)->nbDims > 4) return CUDNN_STATUS_NOT_SUPPORTED;
    DnnStage st(DnnStage::kFloats);
    const void* x_s = st.in(xDesc, x);
    const void* means_s = st.in(xDesc, means);
    void* y_s = st.out(yDesc, y);
    if (st.status() != CUDNN_STATUS_SUCCESS) return st.status();
    return st.finish(dnnImpl_cudnnDivisiveNormalizationForward(handle, st.view(xDesc), x_s, means_s, temp, st.view(yDesc), y_s));
}


// ── Backward Divisive Normalization ────────────────────────────────────────────
// Given dy and x, compute dx.
//
// y = x / (mu^2 + eps)^beta
// Let D = (mu^2 + eps)^beta
// dy/dx = 1/D  (direct term)  +  x * d(1/D)/dx  (indirect through mu)
//
// Exact analytical gradient:
//   dx_k = dy_k / D_k  -  sum_{i in N(k)} [ dy_i * 2*beta*mu_i*x_i / (|N(i)| * (mu_i^2+eps)^(beta+1)) ]

static cudnnStatus_t dnnImpl_cudnnDivisiveNormalizationBackward(
    cudnnHandle_t /*handle*/,
    cudnnTensorDescriptor_t xDesc,
    const void* x,
    const void* means,
    const void* dy,
    void* /*temp*/,
    cudnnTensorDescriptor_t dxDesc,
    void* dx)
{
  VGRE_HOST_ARGS(x, means, dy, dx);
    if (!xDesc || !dxDesc || !x || !dy || !dx)
        return CUDNN_STATUS_INVALID_VALUE;

    auto* xd  = static_cast<TensorDesc*>(xDesc);
    auto* dxd = static_cast<TensorDesc*>(dxDesc);
    if (xd->n != dxd->n || xd->c != dxd->c || xd->h != dxd->h || xd->w != dxd->w)
        return CUDNN_STATUS_INVALID_VALUE;

    const int N = xd->n, C = xd->c, H = xd->h, W = xd->w;
    const float* xptr  = static_cast<const float*>(x);
    const float* mptr  = static_cast<const float*>(means);
    const float* dyptr = static_cast<const float*>(dy);
    float*       dxptr = static_cast<float*>(dx);

    // Reuse the same static parameters as the forward pass for consistency.
    static const double eps  = []() -> double {
        const char* e = ::getenv("VGRE_DIVNORM_EPS");
        if (e) { try { double v = std::stod(e); if (v > 0) return v; } catch (...) {} }
        return 1.0;
    }();
    static const double beta = []() -> double {
        const char* e = ::getenv("VGRE_DIVNORM_BETA");
        if (e) { try { double v = std::stod(e); if (v > 0 && v <= 10) return v; } catch (...) {} }
        return 0.5;
    }();
    static const int pad = []() -> int {
        const char* e = ::getenv("VGRE_DIVNORM_PAD");
        if (e) { try { int v = std::stoi(e); if (v >= 0 && v <= 8) return v; } catch (...) {} }
        return 1;
    }();

    #ifdef _OPENMP
    #pragma omp parallel for if (N * C > 4)
    #endif
    for (int n = 0; n < N; ++n)
    for (int c = 0; c < C; ++c) {
        std::vector<float> mu(H * W, 0.f);
        std::vector<int> N_count(H * W, 0);
        std::vector<float> denom(H * W, 1.f);

        for (int h = 0; h < H; ++h)
        for (int w = 0; w < W; ++w) {
            int idx = ((n * C + c) * H + h) * W + w;
            if (mptr) {
                mu[h * W + w] = mptr[idx];
                int cnt = 0;
                for (int dh = -pad; dh <= pad; ++dh) {
                    for (int dw = -pad; dw <= pad; ++dw) {
                        int hh = h + dh, ww = w + dw;
                        if (hh >= 0 && hh < H && ww >= 0 && ww < W) {
                            ++cnt;
                        }
                    }
                }
                N_count[h * W + w] = cnt;
            } else {
                float sum = 0.f;
                int cnt = 0;
                for (int dh = -pad; dh <= pad; ++dh) {
                    for (int dw = -pad; dw <= pad; ++dw) {
                        int hh = h + dh, ww = w + dw;
                        if (hh >= 0 && hh < H && ww >= 0 && ww < W) {
                            sum += xptr[((n * C + c) * H + hh) * W + ww];
                            ++cnt;
                        }
                    }
                }
                mu[h * W + w] = (cnt > 0) ? (sum / cnt) : 0.f;
                N_count[h * W + w] = cnt;
            }
            denom[h * W + w] = static_cast<float>(std::pow(double(mu[h * W + w]) * double(mu[h * W + w]) + eps, beta));
        }

        for (int h = 0; h < H; ++h)
        for (int w = 0; w < W; ++w) {
            int idx = ((n * C + c) * H + h) * W + w;
            float d = denom[h * W + w];
            float term1 = dyptr[idx] / d;

            float term2 = 0.f;
            for (int dh = -pad; dh <= pad; ++dh) {
                for (int dw = -pad; dw <= pad; ++dw) {
                    int hh = h + dh, ww = w + dw;
                    if (hh < 0 || hh >= H || ww < 0 || ww >= W) continue;
                    
                    int n_idx = ((n * C + c) * H + hh) * W + ww;
                    float mu_n = mu[hh * W + ww];
                    float x_n = xptr[n_idx];
                    float dy_n = dyptr[n_idx];
                    int cnt_n = N_count[hh * W + ww];
                    
                    float base_n = mu_n * mu_n + eps;
                    float denom_n = static_cast<float>(std::pow(base_n, beta + 1.0));
                    
                    term2 += (dy_n * 2.f * static_cast<float>(beta) * mu_n * x_n) / (static_cast<float>(cnt_n) * denom_n);
                }
            }
            dxptr[idx] = term1 - term2;
        }
    }
    return CUDNN_STATUS_SUCCESS;
}

// cudnnDivisiveNormalizationBackward with its tensors staged (DnnStage): the caller's layouts and types.
cudnnStatus_t cudnnDivisiveNormalizationBackward(
    cudnnHandle_t handle,
    cudnnTensorDescriptor_t xDesc,
    const void* x,
    const void* means,
    const void* dy,
    void* temp,
    cudnnTensorDescriptor_t dxDesc,
    void* dx)
{
  VGRE_HOST_ARGS(x, means, dy, dx, temp);
    if (xDesc && ((const TensorDesc*)xDesc)->nbDims > 4) return CUDNN_STATUS_NOT_SUPPORTED;
    if (dxDesc && ((const TensorDesc*)dxDesc)->nbDims > 4) return CUDNN_STATUS_NOT_SUPPORTED;
    DnnStage st(DnnStage::kFloats);
    const void* x_s = st.in(xDesc, x);
    const void* means_s = st.in(xDesc, means);
    const void* dy_s = st.in(xDesc, dy);
    void* dx_s = st.out(dxDesc, dx);
    if (st.status() != CUDNN_STATUS_SUCCESS) return st.status();
    return st.finish(dnnImpl_cudnnDivisiveNormalizationBackward(handle, st.view(xDesc), x_s, means_s, dy_s, temp, st.view(dxDesc), dx_s));
}


} // extern "C"
