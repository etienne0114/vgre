// cuDNN spatial divisive normalization (CUDNN_DIVNORM_PRECOMPUTED_MEANS): every value divided by
// the deviation of its spatial neighbourhood from the given means,
//
//   y_i = x_i / (K + alpha / N^d * sum_{j in window(i)} (x_j - m_j)^2)^beta
//
// over a window of N in each of the d = 2 or 3 spatial dims, inside its own feature map, with N,
// alpha, beta and K from the LRN descriptor: cudnnSetLRNDescriptor divides alpha by the window's
// volume for this layer. beta = 0.5 divides by a standard deviation. NVIDIA's reference gives the
// descriptor's part of the formula, not where K stands; here it is where LRN has it. Values
// outside the image are not counted. `temp` and `temp2`, cuDNN's work buffers, are not needed.

#include "cudnn_internal.h"
#include "vgre/common/openmp_helper.h"
#include <cmath>
#include <vector>

namespace {

// One feature map: D x H x W (D = 1 for a 4-d tensor).
struct Maps {
    int maps, D, H, W, size, half;
    double k, power, K;
    size_t cells() const { return static_cast<size_t>(D) * H * W; }
    // sum over the window (mirror: over the windows that hold the cell) of v
    void windowSum(const std::vector<double>& v, std::vector<double>& out, bool mirror) const {
        const int lo = mirror ? size - half - 1 : half, hi = mirror ? half : size - half - 1;
        std::vector<double> a = v, b(v.size());
        const int dims[3] = {D, H, W};
        size_t stride[3] = {static_cast<size_t>(H) * W, static_cast<size_t>(W), 1};
        for (int d = 0; d < 3; ++d) {   // the window is a box: one dim after the other
            if (d == 0 && !deep) continue;
            for (size_t i = 0; i < a.size(); ++i) {
                const int p = static_cast<int>(i / stride[d]) % dims[d];
                double s = 0.0;
                for (int q = std::max(0, p - lo); q <= std::min(dims[d] - 1, p + hi); ++q)
                    s += a[i + (static_cast<size_t>(q) * stride[d]) - static_cast<size_t>(p) * stride[d]];
                b[i] = s;
            }
            a.swap(b);
        }
        out.swap(a);
    }
    bool deep = false;
};

cudnnStatus_t mapsOf(cudnnLRNDescriptor_t lrn, cudnnTensorDescriptor_t d, Maps& m) {
    int dims[kDnnDimMax], strides[kDnnDimMax];
    const int nb = dnnTensorShape(d, dims, strides);
    if (nb != 4 && nb != 5) return CUDNN_STATUS_NOT_SUPPORTED;
    m.deep = nb == 5;
    m.maps = dims[0] * dims[1];
    m.D = m.deep ? dims[2] : 1; m.H = dims[nb - 2]; m.W = dims[nb - 1];
    m.size = static_cast<int>(lrn->lrnN);
    m.half = m.size / 2;
    m.k = lrn->lrnAlpha / std::pow(m.size, nb - 2);
    m.power = lrn->lrnBeta;
    m.K = lrn->lrnK;
    return m.size > 0 ? CUDNN_STATUS_SUCCESS : CUDNN_STATUS_BAD_PARAM;
}
bool sameShape(const TensorDesc* a, const TensorDesc* b) {
    int da[kDnnDimMax], db[kDnnDimMax], s[kDnnDimMax];
    const int na = dnnTensorShape(a, da, s), nb = dnnTensorShape(b, db, s);
    return na == nb && std::equal(da, da + na, db);
}
// The bases K + alpha/N^d * sum (x - m)^2 of one map.
std::vector<double> basesOf(const Maps& m, const float* x, const float* means) {
    std::vector<double> sq(m.cells()), sum;
    for (size_t i = 0; i < sq.size(); ++i) {
        const double v = double(x[i]) - (means ? means[i] : 0.0f);
        sq[i] = v * v;
    }
    m.windowSum(sq, sum, false);
    for (double& v : sum) v = m.K + m.k * v;
    return sum;
}

}  // namespace

extern "C" {

cudnnStatus_t cudnnDivisiveNormalizationForward(
    cudnnHandle_t handle, const cudnnLRNDescriptor_t normDesc, cudnnDivNormMode_t mode, const void* alpha,
    const cudnnTensorDescriptor_t xDesc, const void* x, const void* means, void* temp, void* temp2, const void* beta,
    const cudnnTensorDescriptor_t yDesc, void* y)
{
  VGRE_DNN_CALL(cudnnDivisiveNormalizationForward, handle, normDesc, mode, vgre::api::scalar(alpha, sizeof(float)),
      xDesc, x, means, temp, temp2, vgre::api::scalar(beta, sizeof(float)), yDesc, y);
  VGRE_HOST_ARGS(alpha, x, means, temp, temp2, beta, y);
    if (!handle || !normDesc || mode != CUDNN_DIVNORM_PRECOMPUTED_MEANS || !alpha || !beta || !xDesc || !yDesc || !x || !y ||
        !sameShape(xDesc, yDesc))
        return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    Maps m;
    if (cudnnStatus_t e = mapsOf(normDesc, xDesc, m)) return vgre_dnn::done(__func__, e);
    DnnStage st(DnnStage::kFloats);
    const float* xs = static_cast<const float*>(st.in(xDesc, x));
    const float* ms = static_cast<const float*>(st.in(xDesc, means));
    float* ys = static_cast<float*>(st.out(yDesc, y));
    if (st.status() != CUDNN_STATUS_SUCCESS) return vgre_dnn::done(__func__, st.status());
    const float a = *static_cast<const float*>(alpha), b = *static_cast<const float*>(beta);
    const size_t cells = m.cells();
    #ifdef _OPENMP
    #pragma omp parallel for if (m.maps > 1 && cells > 256)
    #endif
    for (int f = 0; f < m.maps; ++f) {
        const std::vector<double> base = basesOf(m, xs + f * cells, ms ? ms + f * cells : nullptr);
        for (size_t i = 0; i < cells; ++i) {
            const float v = a * static_cast<float>(xs[f * cells + i] * std::pow(base[i], -m.power));
            float& o = ys[f * cells + i];
            o = b != 0.0f ? v + b * o : v;
        }
    }
    return vgre_dnn::done(__func__, st.finish(CUDNN_STATUS_SUCCESS));
}

// dx_i = dy_i B_i^-beta - 2 beta alpha/N^d (x_i - m_i) sum_{j : i in window(j)} dy_j x_j B_j^(-beta-1);
// dm_i the negative of the second term. dy has x's descriptor, dMeans (may be null) dx's.
cudnnStatus_t cudnnDivisiveNormalizationBackward(
    cudnnHandle_t handle, const cudnnLRNDescriptor_t normDesc, cudnnDivNormMode_t mode, const void* alpha,
    const cudnnTensorDescriptor_t xDesc, const void* x, const void* means, const void* dy, void* temp, void* temp2,
    const void* beta, const cudnnTensorDescriptor_t dXdMeansDesc, void* dx, void* dMeans)
{
  VGRE_DNN_CALL(cudnnDivisiveNormalizationBackward, handle, normDesc, mode, vgre::api::scalar(alpha, sizeof(float)),
      xDesc, x, means, dy, temp, temp2, vgre::api::scalar(beta, sizeof(float)), dXdMeansDesc, dx, dMeans);
  VGRE_HOST_ARGS(alpha, x, means, dy, temp, temp2, beta, dx, dMeans);
    if (!handle || !normDesc || mode != CUDNN_DIVNORM_PRECOMPUTED_MEANS || !alpha || !beta || !xDesc || !dXdMeansDesc || !x ||
        !dy || !dx || !sameShape(xDesc, dXdMeansDesc))
        return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    Maps m;
    if (cudnnStatus_t e = mapsOf(normDesc, xDesc, m)) return vgre_dnn::done(__func__, e);
    DnnStage st(DnnStage::kFloats);
    const float* xs = static_cast<const float*>(st.in(xDesc, x));
    const float* ms = static_cast<const float*>(st.in(xDesc, means));
    const float* gs = static_cast<const float*>(st.in(xDesc, dy));
    float* dxs = static_cast<float*>(st.out(dXdMeansDesc, dx));
    float* dms = static_cast<float*>(st.out(dXdMeansDesc, dMeans));
    if (st.status() != CUDNN_STATUS_SUCCESS) return vgre_dnn::done(__func__, st.status());
    const float a = *static_cast<const float*>(alpha), b = *static_cast<const float*>(beta);
    const size_t cells = m.cells();
    #ifdef _OPENMP
    #pragma omp parallel for if (m.maps > 1 && cells > 256)
    #endif
    for (int f = 0; f < m.maps; ++f) {
        const size_t o = f * cells;
        const std::vector<double> base = basesOf(m, xs + o, ms ? ms + o : nullptr);
        std::vector<double> t(cells), sum;
        for (size_t i = 0; i < cells; ++i) t[i] = double(gs[o + i]) * xs[o + i] * std::pow(base[i], -m.power - 1.0);
        m.windowSum(t, sum, true);
        for (size_t i = 0; i < cells; ++i) {
            const double across = 2.0 * m.power * m.k * (double(xs[o + i]) - (ms ? ms[o + i] : 0.0f)) * sum[i];
            const float gx = a * static_cast<float>(gs[o + i] * std::pow(base[i], -m.power) - across);
            dxs[o + i] = b != 0.0f ? gx + b * dxs[o + i] : gx;
            if (!dms) continue;
            const float gm = a * static_cast<float>(across);
            dms[o + i] = b != 0.0f ? gm + b * dms[o + i] : gm;
        }
    }
    return vgre_dnn::done(__func__, st.finish(CUDNN_STATUS_SUCCESS));
}

} // extern "C"
