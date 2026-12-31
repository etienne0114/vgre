// cuDNN pooling, forward and backward, over one, two or three spatial dimensions.
//
// Computed on packed N, C, D, H, W tensors in float (DnnStage hands them over). An 8-bit
// integer tensor is pooled on its integer values; its result is rounded and saturated. A
// vector type (INT8x4, INT8x32) is pooled lane by lane: C counts its vectors.
#include "cudnn_internal.h"

#include "vgre/common/openmp_helper.h"
#include "vgre/core/device_residency.h"

namespace {

// A tensor's dims under a pooling's: the missing leading spatial ones are 1.
bool poolShape(cudnnTensorDescriptor_t td, const PoolDesc* p, DnnShape3& s) {
    const auto* t = static_cast<const TensorDesc*>(td);
    if (!t || !dnnRankIs(td, p->nbSpatial)) return false;
    int dims[kDnnDimMax], strides[kDnnDimMax], sp[3] = {1, 1, 1};
    const int nb = dnnTensorShape(t, dims, strides);
    for (int i = 2; i < nb; ++i) sp[3 - (nb - 2) + (i - 2)] = dims[i];
    s = {dims[0], dims[1], sp[0], sp[1], sp[2]};
    return true;
}
bool sameShape(const DnnShape3& a, const DnnShape3& b) { return a.n == b.n && a.c == b.c && a.d == b.d && a.h == b.h && a.w == b.w; }

bool isMax(const PoolDesc* p) { return p->mode == CUDNN_POOLING_MAX || p->mode == CUDNN_POOLING_MAX_DETERMINISTIC; }

// The window's maximum, its first one. A NaN is passed over, unless CUDNN_PROPAGATE_NAN lets it win.
size_t argMax(const PoolDesc* p, const float* x, const std::vector<size_t>& taps) {
    size_t best = taps[0];
    for (size_t t : taps) {
        const bool old = std::isnan(x[best]), now = std::isnan(x[t]);
        if (p->nanOpt == CUDNN_PROPAGATE_NAN) {
            if (old) break;
            if (now || x[t] > x[best]) best = t;
        } else if (!now && (old || x[t] > x[best])) {
            best = t;
        }
    }
    return best;
}

// Calls fn(y index, x indices of the window's elements inside x, divisor of an average) for
// every window. The divisor counts those elements, or all within the padded tensor.
template <typename F>
cudnnStatus_t forWindows(const PoolDesc* p, const DnnShape3& x, const DnnShape3& y, F&& fn) {
    const int in[3] = {x.d, x.h, x.w}, out[3] = {y.d, y.h, y.w}, lead = 3 - p->nbSpatial;
    int win[3] = {1, 1, 1}, pad[3] = {0, 0, 0}, str[3] = {1, 1, 1};
    for (int i = lead; i < 3; ++i) { win[i] = p->win[i - lead]; pad[i] = p->pad[i - lead]; str[i] = p->str[i - lead]; }
    for (int i = 0; i < 3; ++i)
        if (in[i] + 2 * pad[i] < win[i] || out[i] != (in[i] + 2 * pad[i] - win[i]) / str[i] + 1) return CUDNN_STATUS_BAD_PARAM;
    if (y.n != x.n || y.c != x.c) return CUDNN_STATUS_BAD_PARAM;
    const size_t xs = static_cast<size_t>(x.d) * x.h * x.w, ys = static_cast<size_t>(y.d) * y.h * y.w;
    const int planes = x.n * x.c, full = win[0] * win[1] * win[2];
    // a window writes only within its own image and channel, in y and in x
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (planes > 1 && planes * ys * full > 4096)
#endif
    for (int q = 0; q < planes; ++q) {
        std::vector<size_t> taps;
        size_t yi = q * ys;
        for (int od = 0; od < y.d; ++od)
        for (int oh = 0; oh < y.h; ++oh)
        for (int ow = 0; ow < y.w; ++ow, ++yi) {
            const int d0 = od * str[0] - pad[0], h0 = oh * str[1] - pad[1], w0 = ow * str[2] - pad[2];
            taps.clear();
            for (int d = std::max(d0, 0); d < std::min(d0 + win[0], x.d); ++d)
            for (int h = std::max(h0, 0); h < std::min(h0 + win[1], x.h); ++h)
            for (int w = std::max(w0, 0); w < std::min(w0 + win[2], x.w); ++w)
                taps.push_back(q * xs + (static_cast<size_t>(d) * x.h + h) * x.w + w);
            // no window reaches beyond the padding: the output size above leaves such ones out
            if (!taps.empty()) fn(yi, taps, p->mode == CUDNN_POOLING_AVERAGE_COUNT_INCLUDE_PADDING ? full : static_cast<int>(taps.size()));
        }
    }
    return CUDNN_STATUS_SUCCESS;
}

// The operands of one lane, in float: in place, or read from and written back to integers.
struct Lane {
    int length, index;
    std::vector<float> read(const void* p, size_t n) const {
        std::vector<float> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = static_cast<const int8_t*>(p)[i * length + index];
        return v;
    }
    void write(void* p, const std::vector<float>& r, float a, float b) const {
        for (size_t i = 0; i < r.size(); ++i) {
            int8_t& v = static_cast<int8_t*>(p)[i * length + index];
            v = vgre_round_sat_i8(a * r[i] + (b != 0.0f ? b * v : 0.0f));
        }
    }
};
size_t elements(const DnnShape3& s) { return static_cast<size_t>(s.n) * s.c * s.d * s.h * s.w; }
cudnnDataType_t typeOf(cudnnTensorDescriptor_t d) { return static_cast<const TensorDesc*>(d)->dtype; }

// The integer types: the operation refuses a strided vector tensor, which the stage passes as it is.
bool vectorsPacked(cudnnTensorDescriptor_t d) { return dnnVectorLength(typeOf(d)) == 1 || dnnTensorPacked(static_cast<const TensorDesc*>(d)); }

cudnnStatus_t poolForward(const PoolDesc* p, const void* alpha, cudnnTensorDescriptor_t xd, const void* x, const void* beta,
                          cudnnTensorDescriptor_t yd, void* y) {
    DnnShape3 xs, ys;
    if (!p || !alpha || !beta || !x || !y || !poolShape(xd, p, xs) || !poolShape(yd, p, ys) || typeOf(xd) != typeOf(yd)) return CUDNN_STATUS_BAD_PARAM;
    if (!vectorsPacked(xd) || !vectorsPacked(yd)) return CUDNN_STATUS_NOT_SUPPORTED;
    std::vector<float> r(elements(ys), 0.0f);
    const auto pool = [&](const float* xf) {
        return forWindows(p, xs, ys, [&](size_t yi, const std::vector<size_t>& taps, int divisor) {
            if (isMax(p)) { r[yi] = xf[argMax(p, xf, taps)]; return; }
            float s = 0.0f;
            for (size_t t : taps) s += xf[t];
            r[yi] = s / static_cast<float>(divisor);
        });
    };
    if (typeOf(xd) == CUDNN_DATA_FLOAT) {
        const cudnnStatus_t e = pool(static_cast<const float*>(x));
        if (e == CUDNN_STATUS_SUCCESS) dnnBlend(static_cast<float*>(y), r.data(), r.size(), alpha, beta);
        return e;
    }
    const int length = dnnVectorLength(typeOf(xd));
    for (int i = 0; i < length; ++i) {
        const Lane lane{length, i};
        std::fill(r.begin(), r.end(), 0.0f);
        if (cudnnStatus_t e = pool(lane.read(x, elements(xs)).data())) return e;
        lane.write(y, r, *static_cast<const float*>(alpha), *static_cast<const float*>(beta));
    }
    return CUDNN_STATUS_SUCCESS;
}

cudnnStatus_t poolBackward(const PoolDesc* p, const void* alpha, cudnnTensorDescriptor_t yd, const void* y, cudnnTensorDescriptor_t dyd,
                           const void* dy, cudnnTensorDescriptor_t xd, const void* x, const void* beta, cudnnTensorDescriptor_t dxd, void* dx) {
    DnnShape3 xs, ys, dys, dxs;
    if (!p || !alpha || !beta || !y || !dy || !x || !dx || !poolShape(xd, p, xs) || !poolShape(yd, p, ys) || !poolShape(dyd, p, dys) ||
        !poolShape(dxd, p, dxs) || !sameShape(ys, dys) || !sameShape(xs, dxs) || typeOf(xd) != typeOf(dxd) || typeOf(xd) != typeOf(dyd) ||
        typeOf(xd) != typeOf(yd))
        return CUDNN_STATUS_BAD_PARAM;
    if (!vectorsPacked(xd) || !vectorsPacked(dxd) || !vectorsPacked(dyd)) return CUDNN_STATUS_NOT_SUPPORTED;
    std::vector<float> r(elements(xs), 0.0f);
    const auto pool = [&](const float* xf, const float* dyf) {
        return forWindows(p, xs, ys, [&](size_t yi, const std::vector<size_t>& taps, int divisor) {
            if (isMax(p)) { r[argMax(p, xf, taps)] += dyf[yi]; return; }
            for (size_t t : taps) r[t] += dyf[yi] / static_cast<float>(divisor);
        });
    };
    if (typeOf(xd) == CUDNN_DATA_FLOAT) {
        const cudnnStatus_t e = pool(static_cast<const float*>(x), static_cast<const float*>(dy));
        if (e == CUDNN_STATUS_SUCCESS) dnnBlend(static_cast<float*>(dx), r.data(), r.size(), alpha, beta);
        return e;
    }
    const int length = dnnVectorLength(typeOf(xd));
    for (int i = 0; i < length; ++i) {
        const Lane lane{length, i};
        std::fill(r.begin(), r.end(), 0.0f);
        if (cudnnStatus_t e = pool(lane.read(x, elements(xs)).data(), lane.read(dy, elements(ys)).data())) return e;
        lane.write(dx, r, *static_cast<const float*>(alpha), *static_cast<const float*>(beta));
    }
    return CUDNN_STATUS_SUCCESS;
}

}  // namespace

extern "C" {

cudnnStatus_t cudnnPoolingForward(cudnnHandle_t handle, const cudnnPoolingDescriptor_t pd, const void* alpha, const cudnnTensorDescriptor_t xDesc,
                                  const void* x, const void* beta, const cudnnTensorDescriptor_t yDesc, void* y) {
    VGRE_DNN_CALL(cudnnPoolingForward, handle, pd, vgre::api::scalar(alpha, sizeof(float)), xDesc, x,
        vgre::api::scalar(beta, sizeof(float)), yDesc, y);
    VGRE_HOST_ARGS(alpha, x, beta, y);
    DnnStage st(DnnStage::kFloats | DnnStage::kI8 | DnnStage::kI8Vec);
    const void* xs = st.in(xDesc, x);
    void* ys = st.out(yDesc, y);
    if (st.status() != CUDNN_STATUS_SUCCESS) return vgre_dnn::done(__func__, st.status());
    return vgre_dnn::done(__func__, st.finish(poolForward(pd, alpha, st.view(xDesc), xs, beta, st.view(yDesc), ys)));
}

cudnnStatus_t cudnnPoolingBackward(cudnnHandle_t handle, const cudnnPoolingDescriptor_t pd, const void* alpha, const cudnnTensorDescriptor_t yDesc,
                                   const void* y, const cudnnTensorDescriptor_t dyDesc, const void* dy, const cudnnTensorDescriptor_t xDesc,
                                   const void* x, const void* beta, const cudnnTensorDescriptor_t dxDesc, void* dx) {
    VGRE_DNN_CALL(cudnnPoolingBackward, handle, pd, vgre::api::scalar(alpha, sizeof(float)), yDesc, y, dyDesc, dy,
        xDesc, x, vgre::api::scalar(beta, sizeof(float)), dxDesc, dx);
    VGRE_HOST_ARGS(alpha, y, dy, x, beta, dx);
    DnnStage st(DnnStage::kFloats | DnnStage::kI8 | DnnStage::kI8Vec);
    const void* ys = st.in(yDesc, y);
    const void* dys = st.in(dyDesc, dy);
    const void* xs = st.in(xDesc, x);
    void* dxs = st.out(dxDesc, dx);
    if (st.status() != CUDNN_STATUS_SUCCESS) return vgre_dnn::done(__func__, st.status());
    return vgre_dnn::done(__func__, st.finish(poolBackward(pd, alpha, st.view(yDesc), ys, st.view(dyDesc), dys, st.view(xDesc), xs, beta, st.view(dxDesc), dxs)));
}

}  // extern "C"
