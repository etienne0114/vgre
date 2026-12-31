// cuDNN core: handle, tensor/filter/conv/pooling/activation descriptors

#include "vgre/core/device_residency.h"
#include "cudnn_internal.h"
#include <functional>
#include <thread>
#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

extern "C" {

cudnnStatus_t cudnnCreate(
    cudnnHandle_t *handle)
{
  VGRE_HOST_ACCESS();
    if (!handle) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    *handle = new cudnnContext;
    VGRE_LOG_DEBUG("cuDNN", "cudnnCreate");
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}
cudnnStatus_t cudnnDestroy(
    cudnnHandle_t h)
{ VGRE_HOST_ACCESS(); delete (HandleCtx*)h; return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS); }
cudnnStatus_t cudnnSetStream(
    cudnnHandle_t handle, cudaStream_t stream)
{
  VGRE_HOST_ARGS(stream);
    if (!handle) return vgre_dnn::done(__func__, CUDNN_STATUS_NOT_INITIALIZED);
    ((HandleCtx*)handle)->stream = stream;
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}
cudnnStatus_t cudnnGetStream(
    cudnnHandle_t handle, cudaStream_t *stream)
{
  VGRE_HOST_ACCESS();
    if (!handle || !stream) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    *stream = ((HandleCtx*)handle)->stream;
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}

// ── Tensor descriptors ────────────────────────────────────────────────────────
cudnnStatus_t cudnnCreateTensorDescriptor(
    cudnnTensorDescriptor_t *d)
{
  VGRE_HOST_ACCESS();
    if (!d) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    *d = new TensorDesc{}; return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}
cudnnStatus_t cudnnDestroyTensorDescriptor(
    cudnnTensorDescriptor_t d)
{
  VGRE_HOST_ACCESS();
    delete (TensorDesc*)d; return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}
cudnnStatus_t cudnnSetTensor4dDescriptor(
    cudnnTensorDescriptor_t d, cudnnTensorFormat_t fmt, cudnnDataType_t dtype, int n, int c, int h, int w)
{
  VGRE_HOST_ACCESS();
    if (!d) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    const int dims[4] = {n, c, h, w};
    return vgre_dnn::done(__func__, dnnSetTensor((TensorDesc*)d, dtype, fmt, 4, dims, nullptr));
}
cudnnStatus_t cudnnSetTensor4dDescriptorEx(
    cudnnTensorDescriptor_t d, cudnnDataType_t dtype, int n, int c, int h, int w, int nStride, int cStride,
    int hStride, int wStride)
{
  VGRE_HOST_ACCESS();
    if (!d) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    const int dims[4] = {n, c, h, w}, strides[4] = {nStride, cStride, hStride, wStride};
    return vgre_dnn::done(__func__, dnnSetTensor((TensorDesc*)d, dtype, CUDNN_TENSOR_NCHW, 4, dims, strides));
}
cudnnStatus_t cudnnSetTensorNdDescriptor(
    cudnnTensorDescriptor_t d, cudnnDataType_t dtype, int nbDims, const int *dimA, const int *strideA)
{
  VGRE_HOST_ARGS(dimA, strideA);
    if (!d || !strideA) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    return vgre_dnn::done(__func__, dnnSetTensor((TensorDesc*)d, dtype, CUDNN_TENSOR_NCHW, nbDims, dimA, strideA));
}
cudnnStatus_t cudnnSetTensorNdDescriptorEx(
    cudnnTensorDescriptor_t d, cudnnTensorFormat_t fmt, cudnnDataType_t dtype, int nbDims, const int *dimA)
{
  VGRE_HOST_ARGS(dimA);
    if (!d) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    return vgre_dnn::done(__func__, dnnSetTensor((TensorDesc*)d, dtype, fmt, nbDims, dimA, nullptr));
}
cudnnStatus_t cudnnGetTensor4dDescriptor(
    const cudnnTensorDescriptor_t d, cudnnDataType_t *dtype, int *n, int *c, int *h, int *w, int *ns, int *cs,
    int *hs, int *ws)
{
  VGRE_HOST_ACCESS();
    if (!d) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    auto* t=(TensorDesc*)d;
    int dims[kDnnDimMax], strides[kDnnDimMax];
    const int nb = dnnTensorShape(t, dims, strides);
    if (nb != 4) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    if (dtype) *dtype = t->dtype;
    if (n) *n = dims[0];
    if (c) *c = dims[1];
    if (h) *h = dims[2];
    if (w) *w = dims[3];
    if (ns) *ns = strides[0];
    if (cs) *cs = strides[1];
    if (hs) *hs = strides[2];
    if (ws) *ws = strides[3];
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}
cudnnStatus_t cudnnGetTensorNdDescriptor(
    const cudnnTensorDescriptor_t d, int nbDimsRequested, cudnnDataType_t *dtype, int *nbDims, int *dimA,
    int *strideA)
{
  VGRE_HOST_ACCESS();
    if (!d || nbDimsRequested < 0) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    auto* t=(TensorDesc*)d;
    int dims[kDnnDimMax], strides[kDnnDimMax];
    dnnTensorShape(t, dims, strides);
    const int nb = t->nbDims;   // 0: never set
    if (dtype) *dtype = t->dtype;
    if (nbDims) *nbDims = nb;
    for (int i = 0; i < nb && i < nbDimsRequested; ++i) {
        if (dimA) dimA[i] = dims[i];
        if (strideA) strideA[i] = strides[i];
    }
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}
// The bytes the tensor spans: its furthest element's offset plus one element.
cudnnStatus_t cudnnGetTensorSizeInBytes(
    const cudnnTensorDescriptor_t d, size_t *size)
{
  VGRE_HOST_ACCESS();
    if (!d || !size) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    auto* t=(TensorDesc*)d;
    if (t->nbDims == 0) { *size = 0; return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS); }   // never set
    int dims[kDnnDimMax], strides[kDnnDimMax];
    const int nb = dnnTensorShape(t, dims, strides);
    size_t last = 0;
    for (int i = 0; i < nb; ++i) last += static_cast<size_t>(dims[i] - 1) * static_cast<size_t>(strides[i]);
    *size = (last + 1) * dnnTypeSize(t->dtype);
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}
// Batch normalization's scale / bias / mean / variance tensor for x: 1 x C x 1 x 1 (spatial)
// or 1 x C x H x W (per activation), as many dims as x, packed, x's type (float for half).
cudnnStatus_t cudnnDeriveBNTensorDescriptor(
    cudnnTensorDescriptor_t derived, const cudnnTensorDescriptor_t xDesc, cudnnBatchNormMode_t mode)
{
  VGRE_HOST_ACCESS();
    if (!derived || !xDesc) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    auto* x=(TensorDesc*)xDesc;
    int dims[kDnnDimMax], strides[kDnnDimMax];
    const int nb = dnnTensorShape(x, dims, strides);
    dims[0] = 1;
    if (mode != 0) for (int i = 2; i < nb; ++i) dims[i] = 1;   // 1 / 2: spatial (persistent)
    const cudnnDataType_t t = x->dtype == CUDNN_DATA_HALF || x->dtype == CUDNN_DATA_BFLOAT16
                                  ? CUDNN_DATA_FLOAT : x->dtype;
    return vgre_dnn::done(__func__, dnnSetTensor((TensorDesc*)derived, t, CUDNN_TENSOR_NCHW, nb, dims, nullptr));
}

// ── Filter descriptor ─────────────────────────────────────────────────────────
cudnnStatus_t cudnnCreateFilterDescriptor(
    cudnnFilterDescriptor_t *d)
{
  VGRE_HOST_ACCESS();
    if (!d) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    *d = new FilterDesc{}; return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}
cudnnStatus_t cudnnDestroyFilterDescriptor(
    cudnnFilterDescriptor_t d)
{
  VGRE_HOST_ACCESS();
    delete (FilterDesc*)d; return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}
// K, C and the spatial dims, stored KCRS (NCHW) or KRSC (NHWC).
static cudnnStatus_t setFilter(FilterDesc* f, cudnnDataType_t dtype, cudnnTensorFormat_t fmt, int nb,
                               const int* dims) {
    if (!f || !dims || nb < 3 || nb > 5 || dnnTypeSize(dtype) == 0) return CUDNN_STATUS_BAD_PARAM;
    if (fmt != CUDNN_TENSOR_NCHW && fmt != CUDNN_TENSOR_NHWC && fmt != CUDNN_TENSOR_NCHW_VECT_C) return CUDNN_STATUS_NOT_SUPPORTED;
    if (fmt == CUDNN_TENSOR_NCHW_VECT_C && dtype != CUDNN_DATA_INT8x4 && dtype != CUDNN_DATA_INT8x32) return CUDNN_STATUS_BAD_PARAM;
    for (int i = 0; i < nb; ++i) if (dims[i] <= 0) return CUDNN_STATUS_BAD_PARAM;
    f->nbDims = nb;
    for (int i = 0; i < kDnnDimMax; ++i) f->dims[i] = i < nb ? dims[i] : 0;
    f->k = dims[0]; f->c = dims[1]; f->s = dims[nb - 1];
    f->r = 1;
    for (int i = 2; i < nb - 1; ++i) f->r *= dims[i];
    f->dtype = dtype;
    f->fmt = fmt;
    return CUDNN_STATUS_SUCCESS;
}
cudnnStatus_t cudnnSetFilter4dDescriptor(
    cudnnFilterDescriptor_t d, cudnnDataType_t dtype, cudnnTensorFormat_t fmt, int k, int c, int r, int s)
{
  VGRE_HOST_ACCESS();
    const int dims[4] = {k, c, r, s};
    return vgre_dnn::done(__func__, setFilter((FilterDesc*)d, dtype, fmt, 4, dims));
}
cudnnStatus_t cudnnSetFilterNdDescriptor(
    cudnnFilterDescriptor_t d, cudnnDataType_t dtype, cudnnTensorFormat_t fmt, int nbDims,
    const int *filterDimA)
{
  VGRE_HOST_ARGS(filterDimA);
    return vgre_dnn::done(__func__, setFilter((FilterDesc*)d, dtype, fmt, nbDims, filterDimA));
}
cudnnStatus_t cudnnGetFilterNdDescriptor(
    const cudnnFilterDescriptor_t d, int nbDimsRequested, cudnnDataType_t *dtype, cudnnTensorFormat_t *fmt,
    int *nbDims, int *filterDimA)
{
  VGRE_HOST_ACCESS();
    if (!d || nbDimsRequested < 0) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    auto* f=(FilterDesc*)d;
    const int nb = f->nbDims ? f->nbDims : 4;
    const int legacy[4] = {f->k, f->c, f->r, f->s};
    if (dtype) *dtype = f->dtype;
    if (fmt) *fmt = f->fmt;
    if (nbDims) *nbDims = nb;
    for (int i = 0; i < nb && i < nbDimsRequested; ++i)
        if (filterDimA) filterDimA[i] = f->nbDims ? f->dims[i] : legacy[i];
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}
cudnnStatus_t cudnnGetFilterSizeInBytes(
    const cudnnFilterDescriptor_t d, size_t *size)
{
  VGRE_HOST_ACCESS();
    if (!d || !size) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    auto* f=(FilterDesc*)d;
    size_t n = 1;
    if (f->nbDims) for (int i = 0; i < f->nbDims; ++i) n *= static_cast<size_t>(f->dims[i]);
    else n = static_cast<size_t>(f->k) * f->c * f->r * f->s;
    *size = n * dnnTypeSize(f->dtype);
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}

// ── Convolution descriptor ────────────────────────────────────────────────────
cudnnStatus_t cudnnCreateConvolutionDescriptor(
    cudnnConvolutionDescriptor_t *d)
{
  VGRE_HOST_ACCESS();
    if (!d) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    *d = new ConvDesc{}; return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}
cudnnStatus_t cudnnDestroyConvolutionDescriptor(
    cudnnConvolutionDescriptor_t d)
{
  VGRE_HOST_ACCESS();
    delete (ConvDesc*)d; return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}
static cudnnStatus_t setConv(ConvDesc* c, int nb, const int* pad, const int* str, const int* dil, cudnnConvolutionMode_t mode,
                             cudnnDataType_t computeType) {
    if (!c || !pad || !str || !dil || nb < 1 || nb > 3) return CUDNN_STATUS_BAD_PARAM;
    if (mode != 0 && mode != 1) return CUDNN_STATUS_BAD_PARAM;
    for (int i = 0; i < nb; ++i)
        if (pad[i] < 0 || str[i] <= 0 || dil[i] <= 0) return CUDNN_STATUS_BAD_PARAM;
    c->nbSpatial = nb;
    for (int i = 0; i < 3; ++i) {
        c->pad[i] = i < nb ? pad[i] : 0; c->str[i] = i < nb ? str[i] : 1; c->dil[i] = i < nb ? dil[i] : 1;
    }
    // the 2-d view: a 1-d convolution is one over H = 1
    c->pad_h = nb >= 2 ? pad[nb - 2] : 0; c->str_h = nb >= 2 ? str[nb - 2] : 1; c->dil_h = nb >= 2 ? dil[nb - 2] : 1;
    c->pad_w = pad[nb - 1]; c->str_w = str[nb - 1]; c->dil_w = dil[nb - 1];
    c->mode = mode;
    c->computeType = computeType;
    return CUDNN_STATUS_SUCCESS;
}
cudnnStatus_t cudnnSetConvolution2dDescriptor(
    cudnnConvolutionDescriptor_t d, int ph, int pw, int sh, int sw, int dh, int dw,
    cudnnConvolutionMode_t mode, cudnnDataType_t computeType)
{
  VGRE_HOST_ACCESS();
    const int pad[2] = {ph, pw}, str[2] = {sh, sw}, dil[2] = {dh, dw};
    return vgre_dnn::done(__func__, setConv((ConvDesc*)d, 2, pad, str, dil, mode, computeType));
}
cudnnStatus_t cudnnSetConvolutionNdDescriptor(
    cudnnConvolutionDescriptor_t d, int arrayLength, const int *padA, const int *strideA,
    const int *dilationA, cudnnConvolutionMode_t mode, cudnnDataType_t computeType)
{
  VGRE_HOST_ARGS(padA, strideA, dilationA);
    return vgre_dnn::done(__func__, setConv((ConvDesc*)d, arrayLength, padA, strideA, dilationA, mode, computeType));
}
cudnnStatus_t cudnnGetConvolutionNdDescriptor(
    const cudnnConvolutionDescriptor_t d, int arrayLengthRequested, int *arrayLength, int *padA, int *strideA,
    int *dilationA, cudnnConvolutionMode_t *mode, cudnnDataType_t *computeType)
{
  VGRE_HOST_ACCESS();
    if (!d || arrayLengthRequested < 0) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    auto* c=(ConvDesc*)d;
    if (arrayLength) *arrayLength = c->nbSpatial;
    for (int i = 0; i < c->nbSpatial && i < arrayLengthRequested; ++i) {
        if (padA) padA[i] = c->pad[i];
        if (strideA) strideA[i] = c->str[i];
        if (dilationA) dilationA[i] = c->dil[i];
    }
    if (mode) *mode = c->mode;
    if (computeType) *computeType = c->computeType;
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}
// The output of x convolved with the filter: N, K, then (in + 2 pad - dil (k - 1) - 1) / str + 1
// per spatial dim.
cudnnStatus_t cudnnGetConvolutionNdForwardOutputDim(
    const cudnnConvolutionDescriptor_t cd, const cudnnTensorDescriptor_t td, const cudnnFilterDescriptor_t fd,
    int nbDims, int *tensorOutputDimA)
{
  VGRE_HOST_ARGS(tensorOutputDimA);
    if (!cd || !td || !fd || !tensorOutputDimA) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    auto* t=(TensorDesc*)td; auto* f=(FilterDesc*)fd; auto* cv=(ConvDesc*)cd;
    int dims[kDnnDimMax], strides[kDnnDimMax];
    const int nb = dnnTensorShape(t, dims, strides);
    const int fnb = f->nbDims ? f->nbDims : 4;
    if (nbDims != nb || fnb != nb || cv->nbSpatial != nb - 2) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    const int legacy[4] = {f->k, f->c, f->r, f->s};
    tensorOutputDimA[0] = dims[0];
    tensorOutputDimA[1] = f->nbDims ? f->dims[0] : f->k;
    for (int i = 2; i < nb; ++i) {
        const int k = f->nbDims ? f->dims[i] : legacy[i];
        const int o = (dims[i] + 2 * cv->pad[i - 2] - cv->dil[i - 2] * (k - 1) - 1) / cv->str[i - 2] + 1;
        if (o <= 0) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
        tensorOutputDimA[i] = o;
    }
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}
cudnnStatus_t cudnnGetConvolution2dForwardOutputDim(
    const cudnnConvolutionDescriptor_t cd, const cudnnTensorDescriptor_t td, const cudnnFilterDescriptor_t fd,
    int *n, int *c, int *h, int *w)
{
  VGRE_HOST_ARGS(n, c, h, w);
    int o[4] = {0, 0, 0, 0};
    if (cudnnStatus_t e = cudnnGetConvolutionNdForwardOutputDim(cd, td, fd, 4, o)) return vgre_dnn::done(__func__, e);
    if (n) *n = o[0];
    if (c) *c = o[1];
    if (h) *h = o[2];
    if (w) *w = o[3];
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}

// ── Pooling descriptors ───────────────────────────────────────────────────────
cudnnStatus_t cudnnCreatePoolingDescriptor(
    cudnnPoolingDescriptor_t *d)
{
  VGRE_HOST_ACCESS();
    if (!d) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    *d = new PoolDesc{}; return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}
cudnnStatus_t cudnnDestroyPoolingDescriptor(
    cudnnPoolingDescriptor_t d)
{
  VGRE_HOST_ACCESS();
    delete (PoolDesc*)d; return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}
static cudnnStatus_t setPool(PoolDesc* p, cudnnPoolingMode_t mode, int nanOpt, int nb, const int* win,
                             const int* pad, const int* str) {
    if (!p || !win || !pad || !str || nb < 1 || nb > 3) return CUDNN_STATUS_BAD_PARAM;
    if (mode < CUDNN_POOLING_MAX || mode > CUDNN_POOLING_MAX_DETERMINISTIC ||
        !isSupportedNanPropagation(static_cast<cudnnNanPropagation_t>(nanOpt)))
        return CUDNN_STATUS_BAD_PARAM;
    for (int i = 0; i < nb; ++i)
        if (win[i] <= 0 || pad[i] < 0 || str[i] <= 0) return CUDNN_STATUS_BAD_PARAM;
    p->mode = mode;
    p->nanOpt = static_cast<cudnnNanPropagation_t>(nanOpt);
    p->nbSpatial = nb;
    for (int i = 0; i < 3; ++i) {
        p->win[i] = i < nb ? win[i] : 1; p->pad[i] = i < nb ? pad[i] : 0; p->str[i] = i < nb ? str[i] : 1;
    }
    p->win_h = nb >= 2 ? win[nb - 2] : 1; p->pad_h = nb >= 2 ? pad[nb - 2] : 0; p->str_h = nb >= 2 ? str[nb - 2] : 1;
    p->win_w = win[nb - 1]; p->pad_w = pad[nb - 1]; p->str_w = str[nb - 1];
    return CUDNN_STATUS_SUCCESS;
}
cudnnStatus_t cudnnSetPooling2dDescriptor(
    cudnnPoolingDescriptor_t d, cudnnPoolingMode_t mode, cudnnNanPropagation_t nanOpt, int winH, int winW,
    int padH, int padW, int strH, int strW)
{
  VGRE_HOST_ACCESS();
    const int win[2] = {winH, winW}, pad[2] = {padH, padW}, str[2] = {strH, strW};
    return vgre_dnn::done(__func__, setPool((PoolDesc*)d, mode, nanOpt, 2, win, pad, str));
}
cudnnStatus_t cudnnSetPoolingNdDescriptor(
    cudnnPoolingDescriptor_t d, const cudnnPoolingMode_t mode, const cudnnNanPropagation_t nanOpt, int nbDims,
    const int *windowDimA, const int *paddingA, const int *strideA)
{
  VGRE_HOST_ARGS(windowDimA, paddingA, strideA);
    return vgre_dnn::done(__func__, setPool((PoolDesc*)d, mode, nanOpt, nbDims, windowDimA, paddingA, strideA));
}
cudnnStatus_t cudnnGetPoolingNdDescriptor(
    const cudnnPoolingDescriptor_t d, int nbDimsRequested, cudnnPoolingMode_t *mode,
    cudnnNanPropagation_t *nanOpt, int *nbDims, int *windowDimA, int *paddingA, int *strideA)
{
  VGRE_HOST_ACCESS();
    if (!d || nbDimsRequested < 0) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    auto* p=(PoolDesc*)d;
    if (mode) *mode = p->mode;
    if (nanOpt) *nanOpt = p->nanOpt;
    if (nbDims) *nbDims = p->nbSpatial;
    for (int i = 0; i < p->nbSpatial && i < nbDimsRequested; ++i) {
        if (windowDimA) windowDimA[i] = p->win[i];
        if (paddingA) paddingA[i] = p->pad[i];
        if (strideA) strideA[i] = p->str[i];
    }
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}
cudnnStatus_t cudnnGetPoolingNdForwardOutputDim(
    const cudnnPoolingDescriptor_t pd, const cudnnTensorDescriptor_t xDesc, int nbDims, int *outDimA)
{
  VGRE_HOST_ARGS(outDimA);
    if (!pd || !xDesc || !outDimA) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    auto* p=(PoolDesc*)pd; auto* t=(TensorDesc*)xDesc;
    int dims[kDnnDimMax], strides[kDnnDimMax];
    const int nb = dnnTensorShape(t, dims, strides);
    if (nbDims != nb || p->nbSpatial != nb - 2) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    outDimA[0] = dims[0]; outDimA[1] = dims[1];
    for (int i = 2; i < nb; ++i) {
        const int o = (dims[i] + 2 * p->pad[i - 2] - p->win[i - 2]) / p->str[i - 2] + 1;
        if (o <= 0) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
        outDimA[i] = o;
    }
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}
cudnnStatus_t cudnnGetPooling2dDescriptor(
    const cudnnPoolingDescriptor_t d, cudnnPoolingMode_t *mode, cudnnNanPropagation_t *nanOpt, int *winH,
    int *winW, int *padH, int *padW, int *strH, int *strW)
{
  VGRE_HOST_ACCESS();
    if (!d) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    auto* p=(PoolDesc*)d;
    if(nanOpt)*nanOpt=p->nanOpt;
    if (mode) *mode = p->mode;
    if (winH) *winH = p->win_h;
    if (winW) *winW = p->win_w;
    if (padH) *padH = p->pad_h;
    if (padW) *padW = p->pad_w;
    if (strH) *strH = p->str_h;
    if (strW) *strW = p->str_w;
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}
cudnnStatus_t cudnnGetPooling2dForwardOutputDim(
    const cudnnPoolingDescriptor_t pd, const cudnnTensorDescriptor_t xDesc, int *n, int *c, int *h, int *w)
{
  VGRE_HOST_ARGS(n, c, h, w);
    int o[4] = {0, 0, 0, 0};
    if (cudnnStatus_t e = cudnnGetPoolingNdForwardOutputDim(pd, xDesc, 4, o)) return vgre_dnn::done(__func__, e);
    if (n) *n = o[0];
    if (c) *c = o[1];
    if (h) *h = o[2];
    if (w) *w = o[3];
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}

// ── Activation descriptors ────────────────────────────────────────────────────
cudnnStatus_t cudnnCreateActivationDescriptor(
    cudnnActivationDescriptor_t *d)
{
  VGRE_HOST_ACCESS();
    if (!d) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    *d = new ActDesc{}; return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}
cudnnStatus_t cudnnDestroyActivationDescriptor(
    cudnnActivationDescriptor_t d)
{
  VGRE_HOST_ACCESS();
    delete (ActDesc*)d; return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}
cudnnStatus_t cudnnSetActivationDescriptor(
    cudnnActivationDescriptor_t d, cudnnActivationMode_t mode, cudnnNanPropagation_t nanOpt, double coeff)
{
  VGRE_HOST_ACCESS();
    if (!d) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    if (!isSupportedActivationMode(mode) || !isSupportedNanPropagation(nanOpt))
        return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    if ((mode == CUDNN_ACTIVATION_RELU || mode == CUDNN_ACTIVATION_CLIPPED_RELU) &&
        (!std::isfinite(coeff) || coeff < 0.0))
        return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    auto* a=(ActDesc*)d;
    a->mode=mode;
    a->nanOpt=nanOpt;
    a->coeff=coeff;
    a->initialized=true;
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}

// ── Dropout descriptors ───────────────────────────────────────────────────────
cudnnStatus_t cudnnCreateDropoutDescriptor(
    cudnnDropoutDescriptor_t *desc)
{
  VGRE_HOST_ACCESS();
    if (!desc) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    *desc = new DropoutDesc{};
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}
cudnnStatus_t cudnnDestroyDropoutDescriptor(
    cudnnDropoutDescriptor_t desc)
{
  VGRE_DNN_OPERANDS(vgre_dnn::dropout(desc));
    delete (DropoutDesc*)desc;   // `states` is the caller's memory (cudaMalloc'd), not freed here
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}
cudnnStatus_t cudnnDropoutGetStatesSize(
    cudnnHandle_t /*handle*/, size_t *sizeInBytes)
{
  VGRE_HOST_ARGS(sizeInBytes);
    if (!sizeInBytes) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    *sizeInBytes = kDropoutStatesBytes;
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}
cudnnStatus_t cudnnSetDropoutDescriptor(
    cudnnDropoutDescriptor_t desc, cudnnHandle_t handle, float dropout, void *states,
    size_t stateSizeInBytes, unsigned long long seed)
{
  VGRE_LIBRARY_TURN(handle ? handle->stream : nullptr, CUDNN_STATUS_EXECUTION_FAILED_CUDART);   // the states are device memory
  VGRE_DNN_OPERANDS(vgre_dnn::dropout(desc), states);
    if (!desc || dropout < 0.0f || dropout > 1.0f) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    // cuDNN initializes the generator state in `states`; a null `states` only sets the
    // probability (allowed by cuDNN when the state is not needed yet).
    if (states && stateSizeInBytes < kDropoutStatesBytes) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    auto* d = (DropoutDesc*)desc;
    d->dropout = dropout;
    d->seed = seed;
    d->draws = 0;
    d->states = states;
    d->statesSize = stateSizeInBytes;
    if (states) {
        const unsigned long long words[3] = {kDropoutStatesMagic, seed, 0};
        std::memcpy(states, words, sizeof words);
    }
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}
// A descriptor over states a cudnnSetDropoutDescriptor call initialized: the generator
// continues from them (the seed argument is not used, as in cuDNN).
cudnnStatus_t cudnnRestoreDropoutDescriptor(
    cudnnDropoutDescriptor_t desc, cudnnHandle_t handle, float dropout, void *states,
    size_t stateSizeInBytes, unsigned long long /*seed*/)
{
  VGRE_LIBRARY_TURN(handle ? handle->stream : nullptr, CUDNN_STATUS_EXECUTION_FAILED_CUDART);   // the states are device memory
  VGRE_DNN_OPERANDS(vgre_dnn::dropout(desc), states);
    if (!desc || !states || stateSizeInBytes < kDropoutStatesBytes || dropout < 0.0f || dropout > 1.0f)
        return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    unsigned long long words[3];
    std::memcpy(words, states, sizeof words);
    if (words[0] != kDropoutStatesMagic) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);   // never initialized
    auto* d = (DropoutDesc*)desc;
    d->dropout = dropout;
    d->seed = words[1];
    d->draws = words[2];
    d->states = states;
    d->statesSize = stateSizeInBytes;
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}

// ── OpTensor descriptors ──────────────────────────────────────────────────────
cudnnStatus_t cudnnCreateOpTensorDescriptor(
    cudnnOpTensorDescriptor_t *desc)
{
  VGRE_HOST_ACCESS();
    if (!desc) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    *desc = new OpTensorDesc{};
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}
cudnnStatus_t cudnnDestroyOpTensorDescriptor(
    cudnnOpTensorDescriptor_t desc)
{
  VGRE_HOST_ACCESS();
    delete (OpTensorDesc*)desc;
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}
cudnnStatus_t cudnnSetOpTensorDescriptor(
    cudnnOpTensorDescriptor_t desc, cudnnOpTensorOp_t op, cudnnDataType_t compType,
    cudnnNanPropagation_t nanOpt)
{
  VGRE_HOST_ACCESS();
    if (!desc) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    auto* d = (OpTensorDesc*)desc;
    d->op = op; d->compType = compType; d->nanOpt = nanOpt;
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}

// ── ReduceTensor descriptors ─────────────────────────────────────────────────
cudnnStatus_t cudnnCreateReduceTensorDescriptor(
    cudnnReduceTensorDescriptor_t *desc)
{
  VGRE_HOST_ACCESS();
    if (!desc) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    *desc = new ReduceTensorDesc{};
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}
cudnnStatus_t cudnnDestroyReduceTensorDescriptor(
    cudnnReduceTensorDescriptor_t desc)
{
  VGRE_HOST_ACCESS();
    delete (ReduceTensorDesc*)desc;
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}
cudnnStatus_t cudnnSetReduceTensorDescriptor(
    cudnnReduceTensorDescriptor_t desc, cudnnReduceTensorOp_t op, cudnnDataType_t compType,
    cudnnNanPropagation_t nanOpt, cudnnReduceTensorIndices_t indices,
    cudnnIndicesType_t indicesType)
{
  VGRE_HOST_ACCESS();
    if (!desc) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    auto* d = (ReduceTensorDesc*)desc;
    if (indices != CUDNN_REDUCE_TENSOR_NO_INDICES && indices != CUDNN_REDUCE_TENSOR_FLATTENED_INDICES)
        return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    // indices are the positions of a min, max or amax
    if (indices == CUDNN_REDUCE_TENSOR_FLATTENED_INDICES && op != CUDNN_REDUCE_TENSOR_MIN &&
        op != CUDNN_REDUCE_TENSOR_MAX && op != CUDNN_REDUCE_TENSOR_AMAX)
        return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    d->op = op; d->compType = compType; d->nanOpt = nanOpt;
    d->indices = indices; d->indicesType = indicesType;
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}

// ── Descriptor getter functions ───────────────────────────────────────────────
// These mirror the Set functions and allow callers to query descriptor state.

cudnnStatus_t cudnnGetFilter4dDescriptor(
    const cudnnFilterDescriptor_t d, cudnnDataType_t *dtype, cudnnTensorFormat_t *fmt, int *k, int *c, int *r,
    int *s)
{
  VGRE_HOST_ACCESS();
    if (!d) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    const auto* f = (const FilterDesc*)d;
    if (dtype) *dtype = f->dtype;
    if (fmt)   *fmt   = f->fmt;
    if (k)     *k     = f->k;
    if (c)     *c     = f->c;
    if (r)     *r     = f->r;
    if (s)     *s     = f->s;
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}

cudnnStatus_t cudnnGetConvolution2dDescriptor(
    const cudnnConvolutionDescriptor_t d, int *padH, int *padW, int *strH, int *strW, int *dilH, int *dilW,
    cudnnConvolutionMode_t *mode, cudnnDataType_t *computeType)
{
  VGRE_HOST_ACCESS();
    if (!d) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    const auto* c = (const ConvDesc*)d;
    if (padH)        *padH        = c->pad_h;
    if (padW)        *padW        = c->pad_w;
    if (strH)        *strH        = c->str_h;
    if (strW)        *strW        = c->str_w;
    if (dilH)        *dilH        = c->dil_h;
    if (dilW)        *dilW        = c->dil_w;
    if (mode)        *mode        = c->mode;
    if (computeType) *computeType = c->computeType;
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}

cudnnStatus_t cudnnGetActivationDescriptor(
    const cudnnActivationDescriptor_t d, cudnnActivationMode_t *mode, cudnnNanPropagation_t *nanOpt,
    double *coeff)
{
  VGRE_HOST_ACCESS();
    if (!d) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    const auto* a = (const ActDesc*)d;
    if (mode)   *mode   = a->mode;
    if (nanOpt) *nanOpt = a->nanOpt;
    if (coeff)  *coeff  = a->coeff;
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}

cudnnStatus_t cudnnGetOpTensorDescriptor(
    const cudnnOpTensorDescriptor_t desc, cudnnOpTensorOp_t *op, cudnnDataType_t *compType,
    cudnnNanPropagation_t *nanOpt)
{
  VGRE_HOST_ACCESS();
    if (!desc) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    const auto* d = (const OpTensorDesc*)desc;
    if (op)       *op       = d->op;
    if (compType) *compType = d->compType;
    if (nanOpt)   *nanOpt   = d->nanOpt;
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}

cudnnStatus_t cudnnGetReduceTensorDescriptor(
    const cudnnReduceTensorDescriptor_t desc, cudnnReduceTensorOp_t *op, cudnnDataType_t *compType,
    cudnnNanPropagation_t *nanOpt, cudnnReduceTensorIndices_t *idxCompType, cudnnIndicesType_t *outType)
{
  VGRE_HOST_ACCESS();
    if (!desc) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    const auto* d = (const ReduceTensorDesc*)desc;
    if (op)          *op          = d->op;
    if (compType)    *compType    = d->compType;
    if (nanOpt)      *nanOpt      = d->nanOpt;
    if (idxCompType) *idxCompType = d->indices;
    if (outType)     *outType     = d->indicesType;
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}

// ── Convolution group count + math type ──────────────────────────────────────

cudnnStatus_t cudnnSetConvolutionGroupCount(
    cudnnConvolutionDescriptor_t d, int groupCount)
{
  VGRE_HOST_ACCESS();
    if (!d || groupCount < 1) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    ((ConvDesc*)d)->groupCount = groupCount;
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}

cudnnStatus_t cudnnGetConvolutionGroupCount(
    cudnnConvolutionDescriptor_t d, int *groupCount)
{
  VGRE_HOST_ARGS(groupCount);
    if (!d || !groupCount) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    *groupCount = ((ConvDesc*)d)->groupCount;
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}

cudnnStatus_t cudnnSetConvolutionMathType(
    cudnnConvolutionDescriptor_t d, cudnnMathType_t mathType)
{
  VGRE_HOST_ACCESS();
    if (!d) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    ((ConvDesc*)d)->mathType = mathType;
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}

cudnnStatus_t cudnnGetConvolutionMathType(
    cudnnConvolutionDescriptor_t d, cudnnMathType_t *mathType)
{
  VGRE_HOST_ARGS(mathType);
    if (!d || !mathType) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    *mathType = ((ConvDesc*)d)->mathType;
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}

// ── cudnnGetDropoutDescriptor ─────────────────────────────────────────────────

cudnnStatus_t cudnnGetDropoutDescriptor(
    cudnnDropoutDescriptor_t desc, cudnnHandle_t /*handle*/, float *dropout, void **states,
    unsigned long long *seed)
{
  VGRE_HOST_ACCESS();
    if (!desc) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    const auto* d = (const DropoutDesc*)desc;
    if (dropout) *dropout = d->dropout;
    if (states)  *states  = d->states;
    if (seed)    *seed    = d->seed;
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}


cudnnStatus_t cudnnSetConvolutionReorderType(cudnnConvolutionDescriptor_t d, cudnnReorderType_t reorderType)
{
  VGRE_HOST_ACCESS();
    if (!d || (reorderType != CUDNN_DEFAULT_REORDER && reorderType != CUDNN_NO_REORDER)) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    d->reorder = reorderType;
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}
cudnnStatus_t cudnnGetConvolutionReorderType(cudnnConvolutionDescriptor_t d, cudnnReorderType_t* reorderType)
{
  VGRE_HOST_ACCESS();
    if (!d || !reorderType) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    *reorderType = d->reorder;
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}

// Swish(x) = x * sigmoid(beta * x); beta is 1 unless set here.
cudnnStatus_t cudnnSetActivationDescriptorSwishBeta(cudnnActivationDescriptor_t d, double swishBeta)
{
  VGRE_HOST_ACCESS();
    if (!d || !std::isfinite(swishBeta)) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    d->swishBeta = swishBeta;
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}
cudnnStatus_t cudnnGetActivationDescriptorSwishBeta(cudnnActivationDescriptor_t d, double* swishBeta)
{
  VGRE_HOST_ACCESS();
    if (!d || !swishBeta) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    *swishBeta = d->swishBeta;
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}

// ── Tensor transform descriptors ─────────────────────────────────────────────
// padBefore / padAfter: one entry per dim (null: none); fold: one per spatial dim (null: none).
cudnnStatus_t cudnnCreateTensorTransformDescriptor(cudnnTensorTransformDescriptor_t* d)
{
  VGRE_HOST_ACCESS();
    if (!d) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    *d = new cudnnTensorTransformStruct;
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}
cudnnStatus_t cudnnDestroyTensorTransformDescriptor(cudnnTensorTransformDescriptor_t d)
{
  VGRE_HOST_ACCESS();
    delete d;
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}
cudnnStatus_t cudnnSetTensorTransformDescriptor(cudnnTensorTransformDescriptor_t d, const uint32_t nbDims,
    const cudnnTensorFormat_t destFormat, const int32_t padBeforeA[], const int32_t padAfterA[],
    const uint32_t foldA[], const cudnnFoldingDirection_t direction)
{
  VGRE_HOST_ARGS(padBeforeA, padAfterA, foldA);
    if (!d || nbDims < 3 || nbDims > CUDNN_DIM_MAX) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    if (destFormat != CUDNN_TENSOR_NCHW && destFormat != CUDNN_TENSOR_NHWC && destFormat != CUDNN_TENSOR_NCHW_VECT_C)
        return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    if (direction != CUDNN_TRANSFORM_FOLD && direction != CUDNN_TRANSFORM_UNFOLD) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    for (uint32_t i = 0; foldA && i + 2 < nbDims; ++i) if (foldA[i] == 0) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    *d = cudnnTensorTransformStruct();
    d->nbDims = nbDims;
    d->destFormat = destFormat;
    d->direction = direction;
    for (uint32_t i = 0; i < nbDims; ++i) {
        if (padBeforeA) d->padBefore[i] = padBeforeA[i];
        if (padAfterA) d->padAfter[i] = padAfterA[i];
        if (foldA && i + 2 < nbDims) d->fold[i] = foldA[i];
    }
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}
cudnnStatus_t cudnnGetTensorTransformDescriptor(cudnnTensorTransformDescriptor_t d, uint32_t nbDimsRequested,
    cudnnTensorFormat_t* destFormat, int32_t padBeforeA[], int32_t padAfterA[], uint32_t foldA[],
    cudnnFoldingDirection_t* direction)
{
  VGRE_HOST_ACCESS();
    if (!d) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    if (destFormat) *destFormat = d->destFormat;
    if (direction) *direction = d->direction;
    for (uint32_t i = 0; i < d->nbDims && i < nbDimsRequested; ++i) {
        if (padBeforeA) padBeforeA[i] = d->padBefore[i];
        if (padAfterA) padAfterA[i] = d->padAfter[i];
        if (foldA && i + 2 < d->nbDims) foldA[i] = d->fold[i];
    }
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}

// ── Versions, errors, callbacks ──────────────────────────────────────────────
size_t cudnnGetVersion(void) { return CUDNN_VERSION; }
size_t cudnnGetMaxDeviceVersion(void) { return CUDNN_MAX_DEVICE_VERSION; }
size_t cudnnGetCudartVersion(void) { return 13000; }
cudnnStatus_t cudnnGraphVersionCheck(void) { return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS); }   // one library holds all parts
cudnnStatus_t cudnnOpsVersionCheck(void) { return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS); }
cudnnStatus_t cudnnCnnVersionCheck(void) { return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS); }
cudnnStatus_t cudnnAdvVersionCheck(void) { return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS); }
cudnnStatus_t cudnnGetProperty(libraryPropertyType type, int* value)
{
  VGRE_HOST_ARGS(value);
    if (!value) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    switch (static_cast<int>(type)) {   // CUDA_MAJOR_VERSION, CUDA_MINOR_VERSION, CUDA_PATCHLEVEL
    case 0: *value = CUDNN_MAJOR; return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
    case 1: *value = CUDNN_MINOR; return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
    case 2: *value = CUDNN_PATCHLEVEL; return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
    default: return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    }
}
const char* cudnnGetErrorString(cudnnStatus_t status)
{
    switch (status) {
    case CUDNN_STATUS_SUCCESS: return "CUDNN_STATUS_SUCCESS";
    case CUDNN_STATUS_NOT_INITIALIZED: return "CUDNN_STATUS_NOT_INITIALIZED";
    case CUDNN_STATUS_SUBLIBRARY_VERSION_MISMATCH: return "CUDNN_STATUS_SUBLIBRARY_VERSION_MISMATCH";
    case CUDNN_STATUS_SERIALIZATION_VERSION_MISMATCH: return "CUDNN_STATUS_SERIALIZATION_VERSION_MISMATCH";
    case CUDNN_STATUS_DEPRECATED: return "CUDNN_STATUS_DEPRECATED";
    case CUDNN_STATUS_LICENSE_ERROR: return "CUDNN_STATUS_LICENSE_ERROR";
    case CUDNN_STATUS_RUNTIME_IN_PROGRESS: return "CUDNN_STATUS_RUNTIME_IN_PROGRESS";
    case CUDNN_STATUS_RUNTIME_FP_OVERFLOW: return "CUDNN_STATUS_RUNTIME_FP_OVERFLOW";
    case CUDNN_STATUS_SUBLIBRARY_LOADING_FAILED: return "CUDNN_STATUS_SUBLIBRARY_LOADING_FAILED";
    case CUDNN_STATUS_BAD_PARAM: return "CUDNN_STATUS_BAD_PARAM";
    case CUDNN_STATUS_BAD_PARAM_NULL_POINTER: return "CUDNN_STATUS_BAD_PARAM_NULL_POINTER";
    case CUDNN_STATUS_BAD_PARAM_MISALIGNED_POINTER: return "CUDNN_STATUS_BAD_PARAM_MISALIGNED_POINTER";
    case CUDNN_STATUS_BAD_PARAM_NOT_FINALIZED: return "CUDNN_STATUS_BAD_PARAM_NOT_FINALIZED";
    case CUDNN_STATUS_BAD_PARAM_OUT_OF_BOUND: return "CUDNN_STATUS_BAD_PARAM_OUT_OF_BOUND";
    case CUDNN_STATUS_BAD_PARAM_SIZE_INSUFFICIENT: return "CUDNN_STATUS_BAD_PARAM_SIZE_INSUFFICIENT";
    case CUDNN_STATUS_BAD_PARAM_STREAM_MISMATCH: return "CUDNN_STATUS_BAD_PARAM_STREAM_MISMATCH";
    case CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH: return "CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH";
    case CUDNN_STATUS_BAD_PARAM_DUPLICATED_ENTRIES: return "CUDNN_STATUS_BAD_PARAM_DUPLICATED_ENTRIES";
    case CUDNN_STATUS_BAD_PARAM_ATTRIBUTE_TYPE: return "CUDNN_STATUS_BAD_PARAM_ATTRIBUTE_TYPE";
    case CUDNN_STATUS_BAD_PARAM_CUDA_GRAPH_MISMATCH: return "CUDNN_STATUS_BAD_PARAM_CUDA_GRAPH_MISMATCH";
    case CUDNN_STATUS_BAD_PARAM_DESCRIPTOR_TYPE: return "CUDNN_STATUS_BAD_PARAM_DESCRIPTOR_TYPE";
    case CUDNN_STATUS_NOT_SUPPORTED: return "CUDNN_STATUS_NOT_SUPPORTED";
    case CUDNN_STATUS_NOT_SUPPORTED_GRAPH_PATTERN: return "CUDNN_STATUS_NOT_SUPPORTED_GRAPH_PATTERN";
    case CUDNN_STATUS_NOT_SUPPORTED_SHAPE: return "CUDNN_STATUS_NOT_SUPPORTED_SHAPE";
    case CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE: return "CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE";
    case CUDNN_STATUS_NOT_SUPPORTED_LAYOUT: return "CUDNN_STATUS_NOT_SUPPORTED_LAYOUT";
    case CUDNN_STATUS_NOT_SUPPORTED_INCOMPATIBLE_CUDA_DRIVER: return "CUDNN_STATUS_NOT_SUPPORTED_INCOMPATIBLE_CUDA_DRIVER";
    case CUDNN_STATUS_NOT_SUPPORTED_INCOMPATIBLE_CUDART: return "CUDNN_STATUS_NOT_SUPPORTED_INCOMPATIBLE_CUDART";
    case CUDNN_STATUS_NOT_SUPPORTED_ARCH_MISMATCH: return "CUDNN_STATUS_NOT_SUPPORTED_ARCH_MISMATCH";
    case CUDNN_STATUS_NOT_SUPPORTED_RUNTIME_PREREQUISITE_MISSING: return "CUDNN_STATUS_NOT_SUPPORTED_RUNTIME_PREREQUISITE_MISSING";
    case CUDNN_STATUS_NOT_SUPPORTED_SUBLIBRARY_UNAVAILABLE: return "CUDNN_STATUS_NOT_SUPPORTED_SUBLIBRARY_UNAVAILABLE";
    case CUDNN_STATUS_NOT_SUPPORTED_SHARED_MEMORY_INSUFFICIENT: return "CUDNN_STATUS_NOT_SUPPORTED_SHARED_MEMORY_INSUFFICIENT";
    case CUDNN_STATUS_NOT_SUPPORTED_PADDING: return "CUDNN_STATUS_NOT_SUPPORTED_PADDING";
    case CUDNN_STATUS_NOT_SUPPORTED_BAD_LAUNCH_PARAM: return "CUDNN_STATUS_NOT_SUPPORTED_BAD_LAUNCH_PARAM";
    case CUDNN_STATUS_NOT_SUPPORTED_CUDA_GRAPH_NATIVE_API: return "CUDNN_STATUS_NOT_SUPPORTED_CUDA_GRAPH_NATIVE_API";
    case CUDNN_STATUS_NOT_SUPPORTED_INVALID_DYNAMIC_SHAPE: return "CUDNN_STATUS_NOT_SUPPORTED_INVALID_DYNAMIC_SHAPE";
    case CUDNN_STATUS_INTERNAL_ERROR: return "CUDNN_STATUS_INTERNAL_ERROR";
    case CUDNN_STATUS_INTERNAL_ERROR_COMPILATION_FAILED: return "CUDNN_STATUS_INTERNAL_ERROR_COMPILATION_FAILED";
    case CUDNN_STATUS_INTERNAL_ERROR_UNEXPECTED_VALUE: return "CUDNN_STATUS_INTERNAL_ERROR_UNEXPECTED_VALUE";
    case CUDNN_STATUS_INTERNAL_ERROR_HOST_ALLOCATION_FAILED: return "CUDNN_STATUS_INTERNAL_ERROR_HOST_ALLOCATION_FAILED";
    case CUDNN_STATUS_INTERNAL_ERROR_DEVICE_ALLOCATION_FAILED: return "CUDNN_STATUS_INTERNAL_ERROR_DEVICE_ALLOCATION_FAILED";
    case CUDNN_STATUS_INTERNAL_ERROR_BAD_LAUNCH_PARAM: return "CUDNN_STATUS_INTERNAL_ERROR_BAD_LAUNCH_PARAM";
    case CUDNN_STATUS_INTERNAL_ERROR_TEXTURE_CREATION_FAILED: return "CUDNN_STATUS_INTERNAL_ERROR_TEXTURE_CREATION_FAILED";
    case CUDNN_STATUS_EXECUTION_FAILED: return "CUDNN_STATUS_EXECUTION_FAILED";
    case CUDNN_STATUS_EXECUTION_FAILED_CUDA_DRIVER: return "CUDNN_STATUS_EXECUTION_FAILED_CUDA_DRIVER";
    case CUDNN_STATUS_EXECUTION_FAILED_CUBLAS: return "CUDNN_STATUS_EXECUTION_FAILED_CUBLAS";
    case CUDNN_STATUS_EXECUTION_FAILED_CUDART: return "CUDNN_STATUS_EXECUTION_FAILED_CUDART";
    case CUDNN_STATUS_EXECUTION_FAILED_CURAND: return "CUDNN_STATUS_EXECUTION_FAILED_CURAND";
    case CUDNN_STATUS_INVALID_VALUE: return "CUDNN_STATUS_INVALID_VALUE";
    }
    return "CUDNN_UNKNOWN_STATUS";
}
// The message of this thread's last failed call; reading it clears it.
void cudnnGetLastErrorString(char* message, size_t max_size)
{
  VGRE_HOST_ARGS(message);
    if (!message || max_size == 0) return;
    std::string& m = vgre_dnn::lastError();
    const size_t n = std::min(m.size(), max_size - 1);
    std::memcpy(message, m.data(), n);
    message[n] = '\0';
    m.clear();
}
// Operations run in the call and report their failure as its status, so no error is pending
// after it.
cudnnStatus_t cudnnQueryRuntimeError(cudnnHandle_t handle, cudnnStatus_t* rstatus, cudnnErrQueryMode_t mode,
    cudnnRuntimeTag_t* /*tag*/)
{
  VGRE_HOST_ARGS(rstatus);
    if (!handle || !rstatus) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    if (mode != CUDNN_ERRQUERY_RAWCODE && mode != CUDNN_ERRQUERY_NONBLOCKING && mode != CUDNN_ERRQUERY_BLOCKING)
        return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    *rstatus = CUDNN_STATUS_SUCCESS;
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}
// mask: CUDNN_SEV_ERROR_EN | CUDNN_SEV_WARNING_EN | CUDNN_SEV_INFO_EN; a null fptr removes it.
cudnnStatus_t cudnnSetCallback(unsigned mask, void* udata, cudnnCallback_t fptr)
{
  VGRE_HOST_ACCESS();
    {   // done() may call the callback, which takes the lock
        std::lock_guard<std::mutex> lk(vgre_dnn::callback().mu);
        vgre_dnn::callback().udata = udata;
        vgre_dnn::callback().fptr = fptr;
        vgre_dnn::callback().setMask = mask;
        vgre_dnn::callback().mask.store(fptr ? mask : 0u);
    }
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}
cudnnStatus_t cudnnGetCallback(unsigned* mask, void** udata, cudnnCallback_t* fptr)
{
  VGRE_HOST_ACCESS();
    {
        std::lock_guard<std::mutex> lk(vgre_dnn::callback().mu);
        if (mask) *mask = vgre_dnn::callback().setMask;
        if (udata) *udata = vgre_dnn::callback().udata;
        if (fptr) *fptr = vgre_dnn::callback().fptr;
    }
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}

} // extern "C"

namespace vgre_dnn {
std::string& lastError() {
    static thread_local std::string m;
    return m;
}
Callback& callback() {
    static Callback c;
    return c;
}
cudnnStatus_t report(const char* fn, cudnnStatus_t s) {
    if (s != CUDNN_STATUS_SUCCESS)
        lastError() = std::string(fn) + ": " + cudnnGetErrorString(s);
    const cudnnSeverity_t sev = s != CUDNN_STATUS_SUCCESS ? CUDNN_SEV_ERROR : CUDNN_SEV_INFO;
    if (!(callback().mask.load() & (1u << sev))) return s;
    cudnnCallback_t f;
    void* udata;
    {
        std::lock_guard<std::mutex> lk(callback().mu);
        f = callback().fptr;
        udata = callback().udata;
    }
    if (!f) return s;
    static const auto start = std::chrono::steady_clock::now();
    const auto us = std::chrono::duration_cast<std::chrono::microseconds>(
                        std::chrono::system_clock::now().time_since_epoch()).count();
    cudnnDebug_t d = {};
    d.cudnn_version = CUDNN_VERSION;
    d.cudnnStatus = s;
    d.time_sec = static_cast<unsigned>(us / 1000000);
    d.time_usec = static_cast<unsigned>(us % 1000000);
    d.time_delta = static_cast<unsigned>(std::chrono::duration_cast<std::chrono::seconds>(
                       std::chrono::steady_clock::now() - start).count());
#ifdef _WIN32
    d.pid = static_cast<unsigned long long>(_getpid());
#else
    d.pid = static_cast<unsigned long long>(getpid());
#endif
    d.tid = std::hash<std::thread::id>()(std::this_thread::get_id());
    const std::string msg = std::string(fn) + "(): " + cudnnGetErrorString(s);
    f(sev, udata, &d, msg.c_str());
    return s;
}
}  // namespace vgre_dnn
