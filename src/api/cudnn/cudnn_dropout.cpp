// cuDNN dropout. Forward draws a mask from the descriptor's generator (dnnNextMask: every call
// a new one), y = keep ? x / (1 - p) : 0, and keeps it in the reserve space, one byte a value;
// backward applies the same mask to dy.

#include "cudnn_internal.h"
#include "vgre/common/openmp_helper.h"

namespace {
size_t count(cudnnTensorDescriptor_t d) { return static_cast<size_t>(d->n) * d->c * d->h * d->w; }

template <typename Keep>
cudnnStatus_t apply(cudnnTensorDescriptor_t xDesc, const void* x, cudnnTensorDescriptor_t yDesc, void* y, double scale, Keep&& keep) {
    DnnStage st(DnnStage::kFloats | DnnStage::kF64);
    const void* xs = st.in(xDesc, x);
    void* ys = st.out(yDesc, y);
    if (st.status() != CUDNN_STATUS_SUCCESS) return st.status();
    const long long N = static_cast<long long>(count(xDesc));
    auto run = [&](auto* out, const auto* in) {
        using T = std::decay_t<decltype(*out)>;
        #ifdef _OPENMP
        #pragma omp parallel for if (N > 4096)
        #endif
        for (long long i = 0; i < N; ++i) out[i] = keep(i) ? static_cast<T>(in[i] * static_cast<T>(scale)) : T(0);
    };
    if (xDesc->dtype == CUDNN_DATA_DOUBLE) run(static_cast<double*>(ys), static_cast<const double*>(xs));
    else run(static_cast<float*>(ys), static_cast<const float*>(xs));
    return st.finish(CUDNN_STATUS_SUCCESS);
}
bool matches(cudnnTensorDescriptor_t a, cudnnTensorDescriptor_t b) {
    return a && b && count(a) != 0 && count(a) == count(b) && (a->dtype == CUDNN_DATA_DOUBLE) == (b->dtype == CUDNN_DATA_DOUBLE);
}
}  // namespace

extern "C" {

cudnnStatus_t cudnnDropoutGetReserveSpaceSize(cudnnTensorDescriptor_t xDesc, size_t* sizeInBytes)
{
  VGRE_HOST_ARGS(sizeInBytes);
    if (!xDesc || !sizeInBytes) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    *sizeInBytes = count(xDesc);
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}

cudnnStatus_t cudnnDropoutForward(cudnnHandle_t handle, const cudnnDropoutDescriptor_t dropoutDesc,
    const cudnnTensorDescriptor_t xdesc, const void* x, const cudnnTensorDescriptor_t ydesc, void* y, void* reserveSpace,
    size_t reserveSpaceSizeInBytes)
{
  VGRE_DNN_CALL(cudnnDropoutForward, handle, dropoutDesc, xdesc, x, ydesc, y, reserveSpace, reserveSpaceSizeInBytes);
  VGRE_DNN_OPERANDS(vgre_dnn::dropout(dropoutDesc), x, y, reserveSpace);
    if (!handle || !dropoutDesc || !matches(xdesc, ydesc) || !x || !y || !reserveSpace || reserveSpaceSizeInBytes < count(xdesc))
        return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    const DnnDropoutMask m = dnnNextMask(dropoutDesc);
    uint8_t* mask = static_cast<uint8_t*>(reserveSpace);
    return vgre_dnn::done(__func__, apply(xdesc, x, ydesc, y, m.scale(), [&](long long i) { return (mask[i] = m.keep(static_cast<uint64_t>(i))) != 0; }));
}

cudnnStatus_t cudnnDropoutBackward(cudnnHandle_t handle, const cudnnDropoutDescriptor_t dropoutDesc,
    const cudnnTensorDescriptor_t dydesc, const void* dy, const cudnnTensorDescriptor_t dxdesc, void* dx, void* reserveSpace,
    size_t reserveSpaceSizeInBytes)
{
  VGRE_DNN_CALL(cudnnDropoutBackward, handle, dropoutDesc, dydesc, dy, dxdesc, dx, reserveSpace,
      reserveSpaceSizeInBytes);
  VGRE_DNN_OPERANDS(vgre_dnn::dropout(dropoutDesc), dy, dx, reserveSpace);
    if (!handle || !dropoutDesc || !matches(dydesc, dxdesc) || !dy || !dx || !reserveSpace || reserveSpaceSizeInBytes < count(dydesc))
        return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    DnnDropoutMask m;
    m.p = dropoutDesc->dropout;
    const uint8_t* mask = static_cast<const uint8_t*>(reserveSpace);
    return vgre_dnn::done(__func__, apply(dydesc, dy, dxdesc, dx, m.scale(), [&](long long i) { return mask[i] != 0; }));
}

} // extern "C"
