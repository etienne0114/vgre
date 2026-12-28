// cuDNN core: handle, tensor/filter/conv/pooling/activation descriptors

#include "vgre/core/device_residency.h"
#include "cudnn_internal.h"

extern "C" {

cudnnStatus_t cudnnCreate(cudnnHandle_t* handle) {
  VGRE_HOST_ACCESS();
    if (!handle) return CUDNN_STATUS_INVALID_VALUE;
    *handle = new HandleCtx();
    VGRE_LOG_DEBUG("cuDNN", "cudnnCreate");
    return CUDNN_STATUS_SUCCESS;
}
cudnnStatus_t cudnnDestroy(cudnnHandle_t h) { VGRE_HOST_ACCESS(); delete (HandleCtx*)h; return CUDNN_STATUS_SUCCESS; }
cudnnStatus_t cudnnGetVersion(unsigned long long* v) {
  VGRE_HOST_ARGS(v);
    if (v) *v = 8904;
    return CUDNN_STATUS_SUCCESS;
}
cudnnStatus_t cudnnSetStream(cudnnHandle_t handle, void* stream) {
  VGRE_HOST_ARGS(stream);
    if (!handle) return CUDNN_STATUS_NOT_INITIALIZED;
    ((HandleCtx*)handle)->stream = stream;
    return CUDNN_STATUS_SUCCESS;
}
cudnnStatus_t cudnnGetStream(cudnnHandle_t handle, void** stream) {
  VGRE_HOST_ACCESS();
    if (!handle || !stream) return CUDNN_STATUS_INVALID_VALUE;
    *stream = ((HandleCtx*)handle)->stream;
    return CUDNN_STATUS_SUCCESS;
}

// ── Tensor descriptors ────────────────────────────────────────────────────────
cudnnStatus_t cudnnCreateTensorDescriptor(cudnnTensorDescriptor_t* d) {
  VGRE_HOST_ACCESS();
    *d = new TensorDesc{}; return CUDNN_STATUS_SUCCESS;
}
cudnnStatus_t cudnnDestroyTensorDescriptor(cudnnTensorDescriptor_t d) {
  VGRE_HOST_ACCESS();
    delete (TensorDesc*)d; return CUDNN_STATUS_SUCCESS;
}
cudnnStatus_t cudnnSetTensor4dDescriptor(cudnnTensorDescriptor_t d,
    cudnnTensorFormat_t fmt, cudnnDataType_t dtype, int n,int c,int h,int w)
{
  VGRE_HOST_ACCESS();
    if (!d) return CUDNN_STATUS_BAD_PARAM;
    const int dims[4] = {n, c, h, w};
    return dnnSetTensor((TensorDesc*)d, dtype, fmt, 4, dims, nullptr);
}
cudnnStatus_t cudnnSetTensor4dDescriptorEx(cudnnTensorDescriptor_t d, cudnnDataType_t dtype,
    int n, int c, int h, int w, int nStride, int cStride, int hStride, int wStride)
{
  VGRE_HOST_ACCESS();
    if (!d) return CUDNN_STATUS_BAD_PARAM;
    const int dims[4] = {n, c, h, w}, strides[4] = {nStride, cStride, hStride, wStride};
    return dnnSetTensor((TensorDesc*)d, dtype, CUDNN_TENSOR_NCHW, 4, dims, strides);
}
cudnnStatus_t cudnnSetTensorNdDescriptor(cudnnTensorDescriptor_t d, cudnnDataType_t dtype,
    int nbDims, const int* dimA, const int* strideA)
{
  VGRE_HOST_ARGS(dimA, strideA);
    if (!d || !strideA) return CUDNN_STATUS_BAD_PARAM;
    return dnnSetTensor((TensorDesc*)d, dtype, CUDNN_TENSOR_NCHW, nbDims, dimA, strideA);
}
cudnnStatus_t cudnnSetTensorNdDescriptorEx(cudnnTensorDescriptor_t d, cudnnTensorFormat_t fmt,
    cudnnDataType_t dtype, int nbDims, const int* dimA)
{
  VGRE_HOST_ARGS(dimA);
    if (!d) return CUDNN_STATUS_BAD_PARAM;
    return dnnSetTensor((TensorDesc*)d, dtype, fmt, nbDims, dimA, nullptr);
}
cudnnStatus_t cudnnGetTensor4dDescriptor(cudnnTensorDescriptor_t d,
    cudnnDataType_t* dtype, int* n,int* c,int* h,int* w,
    int* ns,int* cs,int* hs,int* ws)
{
  VGRE_HOST_ACCESS();
    if (!d) return CUDNN_STATUS_BAD_PARAM;
    auto* t=(TensorDesc*)d;
    int dims[kDnnDimMax], strides[kDnnDimMax];
    const int nb = dnnTensorShape(t, dims, strides);
    if (nb != 4) return CUDNN_STATUS_BAD_PARAM;
    if(dtype)*dtype=t->dtype; if(n)*n=dims[0]; if(c)*c=dims[1]; if(h)*h=dims[2]; if(w)*w=dims[3];
    if(ns)*ns=strides[0]; if(cs)*cs=strides[1]; if(hs)*hs=strides[2]; if(ws)*ws=strides[3];
    return CUDNN_STATUS_SUCCESS;
}
cudnnStatus_t cudnnGetTensorNdDescriptor(cudnnTensorDescriptor_t d, int nbDimsRequested,
    cudnnDataType_t* dtype, int* nbDims, int* dimA, int* strideA)
{
  VGRE_HOST_ACCESS();
    if (!d || nbDimsRequested < 0) return CUDNN_STATUS_BAD_PARAM;
    auto* t=(TensorDesc*)d;
    int dims[kDnnDimMax], strides[kDnnDimMax];
    const int nb = dnnTensorShape(t, dims, strides);
    if (dtype) *dtype = t->dtype;
    if (nbDims) *nbDims = nb;
    for (int i = 0; i < nb && i < nbDimsRequested; ++i) {
        if (dimA) dimA[i] = dims[i];
        if (strideA) strideA[i] = strides[i];
    }
    return CUDNN_STATUS_SUCCESS;
}
// The bytes the tensor spans: its furthest element's offset plus one element.
cudnnStatus_t cudnnGetTensorSizeInBytes(cudnnTensorDescriptor_t d, size_t* size)
{
  VGRE_HOST_ACCESS();
    if (!d || !size) return CUDNN_STATUS_BAD_PARAM;
    auto* t=(TensorDesc*)d;
    int dims[kDnnDimMax], strides[kDnnDimMax];
    const int nb = dnnTensorShape(t, dims, strides);
    size_t last = 0;
    for (int i = 0; i < nb; ++i) last += static_cast<size_t>(dims[i] - 1) * static_cast<size_t>(strides[i]);
    *size = (last + 1) * dnnTypeSize(t->dtype);
    return CUDNN_STATUS_SUCCESS;
}
// Batch normalization's scale / bias / mean / variance tensor for x: 1 x C x 1 x 1 (spatial)
// or 1 x C x H x W (per activation), as many dims as x, packed, x's type (float for half).
cudnnStatus_t cudnnDeriveBNTensorDescriptor(cudnnTensorDescriptor_t derived,
    cudnnTensorDescriptor_t xDesc, int mode)
{
  VGRE_HOST_ACCESS();
    if (!derived || !xDesc) return CUDNN_STATUS_BAD_PARAM;
    auto* x=(TensorDesc*)xDesc;
    int dims[kDnnDimMax], strides[kDnnDimMax];
    const int nb = dnnTensorShape(x, dims, strides);
    dims[0] = 1;
    if (mode != 0) for (int i = 2; i < nb; ++i) dims[i] = 1;   // 1 / 2: spatial (persistent)
    const cudnnDataType_t t = x->dtype == CUDNN_DATA_HALF || x->dtype == CUDNN_DATA_BFLOAT16
                                  ? CUDNN_DATA_FLOAT : x->dtype;
    return dnnSetTensor((TensorDesc*)derived, t, CUDNN_TENSOR_NCHW, nb, dims, nullptr);
}

// ── Filter descriptor ─────────────────────────────────────────────────────────
cudnnStatus_t cudnnCreateFilterDescriptor(cudnnFilterDescriptor_t* d) {
  VGRE_HOST_ACCESS();
    *d = new FilterDesc{}; return CUDNN_STATUS_SUCCESS;
}
cudnnStatus_t cudnnDestroyFilterDescriptor(cudnnFilterDescriptor_t d) {
  VGRE_HOST_ACCESS();
    delete (FilterDesc*)d; return CUDNN_STATUS_SUCCESS;
}
// K, C and the spatial dims, stored KCRS (NCHW) or KRSC (NHWC).
static cudnnStatus_t setFilter(FilterDesc* f, cudnnDataType_t dtype, cudnnTensorFormat_t fmt, int nb,
                               const int* dims) {
    if (!f || !dims || nb < 3 || nb > 5 || dnnTypeSize(dtype) == 0) return CUDNN_STATUS_BAD_PARAM;
    if (fmt != CUDNN_TENSOR_NCHW && fmt != CUDNN_TENSOR_NHWC) return CUDNN_STATUS_NOT_SUPPORTED;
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
cudnnStatus_t cudnnSetFilter4dDescriptor(cudnnFilterDescriptor_t d,
    cudnnDataType_t dtype, cudnnTensorFormat_t fmt, int k,int c,int r,int s)
{
  VGRE_HOST_ACCESS();
    const int dims[4] = {k, c, r, s};
    return setFilter((FilterDesc*)d, dtype, fmt, 4, dims);
}
cudnnStatus_t cudnnSetFilterNdDescriptor(cudnnFilterDescriptor_t d, cudnnDataType_t dtype,
    cudnnTensorFormat_t fmt, int nbDims, const int* filterDimA)
{
  VGRE_HOST_ARGS(filterDimA);
    return setFilter((FilterDesc*)d, dtype, fmt, nbDims, filterDimA);
}
cudnnStatus_t cudnnGetFilterNdDescriptor(cudnnFilterDescriptor_t d, int nbDimsRequested,
    cudnnDataType_t* dtype, cudnnTensorFormat_t* fmt, int* nbDims, int* filterDimA)
{
  VGRE_HOST_ACCESS();
    if (!d || nbDimsRequested < 0) return CUDNN_STATUS_BAD_PARAM;
    auto* f=(FilterDesc*)d;
    const int nb = f->nbDims ? f->nbDims : 4;
    const int legacy[4] = {f->k, f->c, f->r, f->s};
    if (dtype) *dtype = f->dtype;
    if (fmt) *fmt = f->fmt;
    if (nbDims) *nbDims = nb;
    for (int i = 0; i < nb && i < nbDimsRequested; ++i)
        if (filterDimA) filterDimA[i] = f->nbDims ? f->dims[i] : legacy[i];
    return CUDNN_STATUS_SUCCESS;
}
cudnnStatus_t cudnnGetFilterSizeInBytes(cudnnFilterDescriptor_t d, size_t* size)
{
  VGRE_HOST_ACCESS();
    if (!d || !size) return CUDNN_STATUS_BAD_PARAM;
    auto* f=(FilterDesc*)d;
    size_t n = 1;
    if (f->nbDims) for (int i = 0; i < f->nbDims; ++i) n *= static_cast<size_t>(f->dims[i]);
    else n = static_cast<size_t>(f->k) * f->c * f->r * f->s;
    *size = n * dnnTypeSize(f->dtype);
    return CUDNN_STATUS_SUCCESS;
}

// ── Convolution descriptor ────────────────────────────────────────────────────
cudnnStatus_t cudnnCreateConvolutionDescriptor(cudnnConvolutionDescriptor_t* d) {
  VGRE_HOST_ACCESS();
    *d = new ConvDesc{}; return CUDNN_STATUS_SUCCESS;
}
cudnnStatus_t cudnnDestroyConvolutionDescriptor(cudnnConvolutionDescriptor_t d) {
  VGRE_HOST_ACCESS();
    delete (ConvDesc*)d; return CUDNN_STATUS_SUCCESS;
}
static cudnnStatus_t setConv(ConvDesc* c, int nb, const int* pad, const int* str, const int* dil, int mode,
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
cudnnStatus_t cudnnSetConvolution2dDescriptor(cudnnConvolutionDescriptor_t d,
    int ph,int pw,int sh,int sw,int dh,int dw,int mode,cudnnDataType_t computeType)
{
  VGRE_HOST_ACCESS();
    const int pad[2] = {ph, pw}, str[2] = {sh, sw}, dil[2] = {dh, dw};
    return setConv((ConvDesc*)d, 2, pad, str, dil, mode, computeType);
}
cudnnStatus_t cudnnSetConvolutionNdDescriptor(cudnnConvolutionDescriptor_t d, int arrayLength,
    const int* padA, const int* strideA, const int* dilationA, int mode, cudnnDataType_t computeType)
{
  VGRE_HOST_ARGS(padA, strideA, dilationA);
    return setConv((ConvDesc*)d, arrayLength, padA, strideA, dilationA, mode, computeType);
}
cudnnStatus_t cudnnGetConvolutionNdDescriptor(cudnnConvolutionDescriptor_t d, int arrayLengthRequested,
    int* arrayLength, int* padA, int* strideA, int* dilationA, int* mode, cudnnDataType_t* computeType)
{
  VGRE_HOST_ACCESS();
    if (!d || arrayLengthRequested < 0) return CUDNN_STATUS_BAD_PARAM;
    auto* c=(ConvDesc*)d;
    if (arrayLength) *arrayLength = c->nbSpatial;
    for (int i = 0; i < c->nbSpatial && i < arrayLengthRequested; ++i) {
        if (padA) padA[i] = c->pad[i];
        if (strideA) strideA[i] = c->str[i];
        if (dilationA) dilationA[i] = c->dil[i];
    }
    if (mode) *mode = c->mode;
    if (computeType) *computeType = c->computeType;
    return CUDNN_STATUS_SUCCESS;
}
// The output of x convolved with the filter: N, K, then (in + 2 pad - dil (k - 1) - 1) / str + 1
// per spatial dim.
cudnnStatus_t cudnnGetConvolutionNdForwardOutputDim(cudnnConvolutionDescriptor_t cd,
    cudnnTensorDescriptor_t td, cudnnFilterDescriptor_t fd, int nbDims, int* tensorOutputDimA)
{
  VGRE_HOST_ARGS(tensorOutputDimA);
    if (!cd || !td || !fd || !tensorOutputDimA) return CUDNN_STATUS_BAD_PARAM;
    auto* t=(TensorDesc*)td; auto* f=(FilterDesc*)fd; auto* cv=(ConvDesc*)cd;
    int dims[kDnnDimMax], strides[kDnnDimMax];
    const int nb = dnnTensorShape(t, dims, strides);
    const int fnb = f->nbDims ? f->nbDims : 4;
    if (nbDims != nb || fnb != nb || cv->nbSpatial != nb - 2) return CUDNN_STATUS_BAD_PARAM;
    const int legacy[4] = {f->k, f->c, f->r, f->s};
    tensorOutputDimA[0] = dims[0];
    tensorOutputDimA[1] = f->nbDims ? f->dims[0] : f->k;
    for (int i = 2; i < nb; ++i) {
        const int k = f->nbDims ? f->dims[i] : legacy[i];
        const int o = (dims[i] + 2 * cv->pad[i - 2] - cv->dil[i - 2] * (k - 1) - 1) / cv->str[i - 2] + 1;
        if (o <= 0) return CUDNN_STATUS_BAD_PARAM;
        tensorOutputDimA[i] = o;
    }
    return CUDNN_STATUS_SUCCESS;
}
cudnnStatus_t cudnnGetConvolution2dForwardOutputDim(
    cudnnConvolutionDescriptor_t cd,
    cudnnTensorDescriptor_t td, cudnnFilterDescriptor_t fd,
    int* n,int* c,int* h,int* w)
{
  VGRE_HOST_ARGS(n, c, h, w);
    auto* t=(TensorDesc*)td; auto* f=(FilterDesc*)fd; auto* cv=(ConvDesc*)cd;
    if(n)*n=t->n; if(c)*c=f->k;
    if(h)*h=(t->h+2*cv->pad_h-cv->dil_h*(f->r-1)-1)/cv->str_h+1;
    if(w)*w=(t->w+2*cv->pad_w-cv->dil_w*(f->s-1)-1)/cv->str_w+1;
    return CUDNN_STATUS_SUCCESS;
}

// ── Pooling descriptors ───────────────────────────────────────────────────────
cudnnStatus_t cudnnCreatePoolingDescriptor(cudnnPoolingDescriptor_t* d) {
  VGRE_HOST_ACCESS();
    *d = new PoolDesc{}; return CUDNN_STATUS_SUCCESS;
}
cudnnStatus_t cudnnDestroyPoolingDescriptor(cudnnPoolingDescriptor_t d) {
  VGRE_HOST_ACCESS();
    delete (PoolDesc*)d; return CUDNN_STATUS_SUCCESS;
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
    cudnnPoolingDescriptor_t d, cudnnPoolingMode_t mode, int nanOpt,
    int winH, int winW, int padH, int padW, int strH, int strW)
{
  VGRE_HOST_ACCESS();
    const int win[2] = {winH, winW}, pad[2] = {padH, padW}, str[2] = {strH, strW};
    return setPool((PoolDesc*)d, mode, nanOpt, 2, win, pad, str);
}
cudnnStatus_t cudnnSetPoolingNdDescriptor(cudnnPoolingDescriptor_t d, cudnnPoolingMode_t mode, int nanOpt,
    int nbDims, const int* windowDimA, const int* paddingA, const int* strideA)
{
  VGRE_HOST_ARGS(windowDimA, paddingA, strideA);
    return setPool((PoolDesc*)d, mode, nanOpt, nbDims, windowDimA, paddingA, strideA);
}
cudnnStatus_t cudnnGetPoolingNdDescriptor(cudnnPoolingDescriptor_t d, int nbDimsRequested,
    cudnnPoolingMode_t* mode, int* nanOpt, int* nbDims, int* windowDimA, int* paddingA, int* strideA)
{
  VGRE_HOST_ACCESS();
    if (!d || nbDimsRequested < 0) return CUDNN_STATUS_BAD_PARAM;
    auto* p=(PoolDesc*)d;
    if (mode) *mode = p->mode;
    if (nanOpt) *nanOpt = p->nanOpt;
    if (nbDims) *nbDims = p->nbSpatial;
    for (int i = 0; i < p->nbSpatial && i < nbDimsRequested; ++i) {
        if (windowDimA) windowDimA[i] = p->win[i];
        if (paddingA) paddingA[i] = p->pad[i];
        if (strideA) strideA[i] = p->str[i];
    }
    return CUDNN_STATUS_SUCCESS;
}
cudnnStatus_t cudnnGetPoolingNdForwardOutputDim(cudnnPoolingDescriptor_t pd, cudnnTensorDescriptor_t xDesc,
    int nbDims, int* outDimA)
{
  VGRE_HOST_ARGS(outDimA);
    if (!pd || !xDesc || !outDimA) return CUDNN_STATUS_BAD_PARAM;
    auto* p=(PoolDesc*)pd; auto* t=(TensorDesc*)xDesc;
    int dims[kDnnDimMax], strides[kDnnDimMax];
    const int nb = dnnTensorShape(t, dims, strides);
    if (nbDims != nb || p->nbSpatial != nb - 2) return CUDNN_STATUS_BAD_PARAM;
    outDimA[0] = dims[0]; outDimA[1] = dims[1];
    for (int i = 2; i < nb; ++i) {
        const int o = (dims[i] + 2 * p->pad[i - 2] - p->win[i - 2]) / p->str[i - 2] + 1;
        if (o <= 0) return CUDNN_STATUS_BAD_PARAM;
        outDimA[i] = o;
    }
    return CUDNN_STATUS_SUCCESS;
}
cudnnStatus_t cudnnGetPooling2dDescriptor(
    cudnnPoolingDescriptor_t d, cudnnPoolingMode_t* mode, int* nanOpt,
    int* winH, int* winW, int* padH, int* padW, int* strH, int* strW)
{
  VGRE_HOST_ACCESS();
    auto* p=(PoolDesc*)d;
    if(nanOpt)*nanOpt=p->nanOpt;
    if(mode)*mode=p->mode; if(winH)*winH=p->win_h; if(winW)*winW=p->win_w;
    if(padH)*padH=p->pad_h; if(padW)*padW=p->pad_w;
    if(strH)*strH=p->str_h; if(strW)*strW=p->str_w;
    return CUDNN_STATUS_SUCCESS;
}
cudnnStatus_t cudnnGetPooling2dForwardOutputDim(
    cudnnPoolingDescriptor_t pd, cudnnTensorDescriptor_t xDesc,
    int* n, int* c, int* h, int* w)
{
  VGRE_HOST_ARGS(n, c, h, w);
    auto* p=(PoolDesc*)pd; auto* t=(TensorDesc*)xDesc;
    if(n)*n=t->n; if(c)*c=t->c;
    if(h)*h=(t->h+2*p->pad_h-p->win_h)/p->str_h+1;
    if(w)*w=(t->w+2*p->pad_w-p->win_w)/p->str_w+1;
    return CUDNN_STATUS_SUCCESS;
}

// ── Activation descriptors ────────────────────────────────────────────────────
cudnnStatus_t cudnnCreateActivationDescriptor(cudnnActivationDescriptor_t* d) {
  VGRE_HOST_ACCESS();
    if (!d) return CUDNN_STATUS_INVALID_VALUE;
    *d = new ActDesc{}; return CUDNN_STATUS_SUCCESS;
}
cudnnStatus_t cudnnDestroyActivationDescriptor(cudnnActivationDescriptor_t d) {
  VGRE_HOST_ACCESS();
    delete (ActDesc*)d; return CUDNN_STATUS_SUCCESS;
}
cudnnStatus_t cudnnSetActivationDescriptor(cudnnActivationDescriptor_t d,
    cudnnActivationMode_t mode, cudnnNanPropagation_t nanOpt, double coeff)
{
  VGRE_HOST_ACCESS();
    if (!d) return CUDNN_STATUS_INVALID_VALUE;
    if (!isSupportedActivationMode(mode) || !isSupportedNanPropagation(nanOpt))
        return CUDNN_STATUS_BAD_PARAM;
    if ((mode == CUDNN_ACTIVATION_RELU || mode == CUDNN_ACTIVATION_CLIPPED_RELU) &&
        (!std::isfinite(coeff) || coeff < 0.0))
        return CUDNN_STATUS_BAD_PARAM;
    auto* a=(ActDesc*)d;
    a->mode=mode;
    a->nanOpt=nanOpt;
    a->coeff=coeff;
    a->initialized=true;
    return CUDNN_STATUS_SUCCESS;
}

// ── Dropout descriptors ───────────────────────────────────────────────────────
cudnnStatus_t cudnnCreateDropoutDescriptor(cudnnDropoutDescriptor_t* desc) {
  VGRE_HOST_ACCESS();
    if (!desc) return CUDNN_STATUS_INVALID_VALUE;
    *desc = new DropoutDesc{};
    return CUDNN_STATUS_SUCCESS;
}
cudnnStatus_t cudnnDestroyDropoutDescriptor(cudnnDropoutDescriptor_t desc) {
  VGRE_DNN_OPERANDS(vgre_dnn::dropout(desc));
    delete (DropoutDesc*)desc;   // `states` is the caller's memory (cudaMalloc'd), not freed here
    return CUDNN_STATUS_SUCCESS;
}
cudnnStatus_t cudnnDropoutGetStatesSize(cudnnHandle_t, size_t* sizeInBytes) {
  VGRE_HOST_ARGS(sizeInBytes);
    if (!sizeInBytes) return CUDNN_STATUS_INVALID_VALUE;
    *sizeInBytes = kDropoutStatesBytes;
    return CUDNN_STATUS_SUCCESS;
}
cudnnStatus_t cudnnSetDropoutDescriptor(
    cudnnDropoutDescriptor_t desc,
    cudnnHandle_t,
    float dropout,
    void* states,
    size_t stateSizeInBytes,
    unsigned long long seed)
{
  VGRE_DNN_OPERANDS(vgre_dnn::dropout(desc), states);
    if (!desc || dropout < 0.0f || dropout > 1.0f) return CUDNN_STATUS_INVALID_VALUE;
    // cuDNN initializes the generator state in `states`; a null `states` only sets the
    // probability (allowed by cuDNN when the state is not needed yet).
    if (states && stateSizeInBytes < kDropoutStatesBytes) return CUDNN_STATUS_INVALID_VALUE;
    auto* d = (DropoutDesc*)desc;
    d->dropout = dropout;
    d->seed = seed;
    d->states = states;
    d->statesSize = stateSizeInBytes;
    if (states) {
        const unsigned long long words[2] = {kDropoutStatesMagic, seed};
        std::memcpy(states, words, sizeof words);
    }
    return CUDNN_STATUS_SUCCESS;
}
// A descriptor over states a cudnnSetDropoutDescriptor call initialized: the generator
// continues from them (the seed argument is not used, as in cuDNN).
cudnnStatus_t cudnnRestoreDropoutDescriptor(
    cudnnDropoutDescriptor_t desc,
    cudnnHandle_t,
    float dropout,
    void* states,
    size_t stateSizeInBytes,
    unsigned long long /*seed*/)
{
  VGRE_DNN_OPERANDS(vgre_dnn::dropout(desc), states);
    if (!desc || !states || stateSizeInBytes < kDropoutStatesBytes || dropout < 0.0f || dropout > 1.0f)
        return CUDNN_STATUS_INVALID_VALUE;
    unsigned long long words[2];
    std::memcpy(words, states, sizeof words);
    if (words[0] != kDropoutStatesMagic) return CUDNN_STATUS_INVALID_VALUE;   // never initialized
    auto* d = (DropoutDesc*)desc;
    d->dropout = dropout;
    d->seed = words[1];
    d->states = states;
    d->statesSize = stateSizeInBytes;
    return CUDNN_STATUS_SUCCESS;
}

// ── OpTensor descriptors ──────────────────────────────────────────────────────
cudnnStatus_t cudnnCreateOpTensorDescriptor(cudnnOpTensorDescriptor_t* desc) {
  VGRE_HOST_ACCESS();
    if (!desc) return CUDNN_STATUS_INVALID_VALUE;
    *desc = new OpTensorDesc{};
    return CUDNN_STATUS_SUCCESS;
}
cudnnStatus_t cudnnDestroyOpTensorDescriptor(cudnnOpTensorDescriptor_t desc) {
  VGRE_HOST_ACCESS();
    delete (OpTensorDesc*)desc;
    return CUDNN_STATUS_SUCCESS;
}
cudnnStatus_t cudnnSetOpTensorDescriptor(
    cudnnOpTensorDescriptor_t desc,
    cudnnOpTensorOp_t op,
    cudnnDataType_t compType,
    cudnnNanPropagation_t nanOpt)
{
  VGRE_HOST_ACCESS();
    if (!desc) return CUDNN_STATUS_INVALID_VALUE;
    auto* d = (OpTensorDesc*)desc;
    d->op = op; d->compType = compType; d->nanOpt = nanOpt;
    return CUDNN_STATUS_SUCCESS;
}

// ── ReduceTensor descriptors ─────────────────────────────────────────────────
cudnnStatus_t cudnnCreateReduceTensorDescriptor(cudnnReduceTensorDescriptor_t* desc) {
  VGRE_HOST_ACCESS();
    if (!desc) return CUDNN_STATUS_INVALID_VALUE;
    *desc = new ReduceTensorDesc{};
    return CUDNN_STATUS_SUCCESS;
}
cudnnStatus_t cudnnDestroyReduceTensorDescriptor(cudnnReduceTensorDescriptor_t desc) {
  VGRE_HOST_ACCESS();
    delete (ReduceTensorDesc*)desc;
    return CUDNN_STATUS_SUCCESS;
}
cudnnStatus_t cudnnSetReduceTensorDescriptor(
    cudnnReduceTensorDescriptor_t desc,
    cudnnReduceTensorOp_t op,
    cudnnDataType_t compType,
    cudnnNanPropagation_t nanOpt,
    cudnnReduceTensorOp_t /*idxCompType*/,
    cudnnDataType_t /*outType*/)
{
  VGRE_HOST_ACCESS();
    if (!desc) return CUDNN_STATUS_INVALID_VALUE;
    auto* d = (ReduceTensorDesc*)desc;
    d->op = op; d->compType = compType; d->nanOpt = nanOpt;
    return CUDNN_STATUS_SUCCESS;
}

// ── RNN descriptors ────────────────────────────────────────────────────────────
cudnnStatus_t cudnnCreateRNNDescriptor(cudnnRNNDescriptor_t* desc) {
  VGRE_HOST_ACCESS();
    if (!desc) return CUDNN_STATUS_INVALID_VALUE;
    *desc = new RNNDesc{};
    return CUDNN_STATUS_SUCCESS;
}
cudnnStatus_t cudnnDestroyRNNDescriptor(cudnnRNNDescriptor_t desc) {
  VGRE_DNN_OPERANDS(vgre_dnn::rnn(desc));
    delete (RNNDesc*)desc;
    return CUDNN_STATUS_SUCCESS;
}
cudnnStatus_t cudnnSetRNNDescriptor(
    cudnnRNNDescriptor_t desc,
    int hiddenSize,
    int numLayers,
    cudnnDropoutDescriptor_t dropoutDesc,
    cudnnRNNInputMode_t /*inputMode*/,
    cudnnDirectionMode_t /*direction*/,
    cudnnRNNMode_t mode,
    cudnnDataType_t /*dataType*/)
{
  VGRE_DNN_OPERANDS(vgre_dnn::rnn(desc), vgre_dnn::dropout(dropoutDesc));
    if (!desc) return CUDNN_STATUS_INVALID_VALUE;
    auto* d = (RNNDesc*)desc;
    d->hiddenSize = hiddenSize;
    d->numLayers = numLayers;
    d->mode = mode;
    d->dropoutDesc = dropoutDesc;
    return CUDNN_STATUS_SUCCESS;
}

// QUEUE-38: Peephole LSTM — enable/disable diagonal c→gate connections.
// When enabled: i/f gates see c_{t-1} via p_i/p_f; o gate sees c_t via p_o.
// Peephole weights occupy 3*H floats appended after standard weights per layer.
cudnnStatus_t cudnnRNNSetPeephole(cudnnRNNDescriptor_t desc, int enable) {
  VGRE_DNN_OPERANDS(vgre_dnn::rnn(desc));
    if (!desc) return CUDNN_STATUS_INVALID_VALUE;
    static_cast<RNNDesc*>(desc)->peephole = (enable != 0);
    return CUDNN_STATUS_SUCCESS;
}
cudnnStatus_t cudnnRNNGetPeephole(cudnnRNNDescriptor_t desc, int* enable) {
  VGRE_DNN_OPERANDS(vgre_dnn::rnn(desc), enable);
    if (!desc || !enable) return CUDNN_STATUS_INVALID_VALUE;
    *enable = static_cast<RNNDesc*>(desc)->peephole ? 1 : 0;
    return CUDNN_STATUS_SUCCESS;
}

// ── Multi-Head Attention descriptors ─────────────────────────────────────────
cudnnStatus_t cudnnCreateMultiHeadAttnDescriptor(cudnnMultiHeadAttnDescriptor_t* desc) {
  VGRE_HOST_ACCESS();
    if (!desc) return CUDNN_STATUS_INVALID_VALUE;
    *desc = new MultiHeadAttnDesc{};
    return CUDNN_STATUS_SUCCESS;
}
cudnnStatus_t cudnnDestroyMultiHeadAttnDescriptor(cudnnMultiHeadAttnDescriptor_t desc) {
  VGRE_DNN_OPERANDS(vgre_dnn::attn(desc));
    delete (MultiHeadAttnDesc*)desc;
    return CUDNN_STATUS_SUCCESS;
}
cudnnStatus_t cudnnSetMultiHeadAttnDescriptor(
    cudnnMultiHeadAttnDescriptor_t desc,
    cudnnMultiHeadAttnMode_t /*mode*/,
    int numHeads, int headDim, int modelDim,
    int /*seqLen*/, int /*batchSize*/,
    float scaling)
{
  VGRE_DNN_OPERANDS(vgre_dnn::attn(desc));
    if (!desc) return CUDNN_STATUS_INVALID_VALUE;
    auto* d = (MultiHeadAttnDesc*)desc;
    d->numHeads = numHeads;
    d->headDim = headDim;
    d->modelDim = modelDim;
    d->scaling = scaling;
    return CUDNN_STATUS_SUCCESS;
}

// ── Descriptor getter functions ───────────────────────────────────────────────
// These mirror the Set functions and allow callers to query descriptor state.

cudnnStatus_t cudnnGetFilter4dDescriptor(
    cudnnFilterDescriptor_t d,
    cudnnDataType_t *dtype, cudnnTensorFormat_t *fmt,
    int *k, int *c, int *r, int *s)
{
  VGRE_HOST_ACCESS();
    if (!d) return CUDNN_STATUS_INVALID_VALUE;
    const auto* f = (const FilterDesc*)d;
    if (dtype) *dtype = f->dtype;
    if (fmt)   *fmt   = f->fmt;
    if (k)     *k     = f->k;
    if (c)     *c     = f->c;
    if (r)     *r     = f->r;
    if (s)     *s     = f->s;
    return CUDNN_STATUS_SUCCESS;
}

cudnnStatus_t cudnnGetConvolution2dDescriptor(
    cudnnConvolutionDescriptor_t d,
    int *padH, int *padW, int *strH, int *strW,
    int *dilH, int *dilW, int *mode, cudnnDataType_t *computeType)
{
  VGRE_HOST_ACCESS();
    if (!d) return CUDNN_STATUS_INVALID_VALUE;
    const auto* c = (const ConvDesc*)d;
    if (padH)        *padH        = c->pad_h;
    if (padW)        *padW        = c->pad_w;
    if (strH)        *strH        = c->str_h;
    if (strW)        *strW        = c->str_w;
    if (dilH)        *dilH        = c->dil_h;
    if (dilW)        *dilW        = c->dil_w;
    if (mode)        *mode        = c->mode;
    if (computeType) *computeType = c->computeType;
    return CUDNN_STATUS_SUCCESS;
}

cudnnStatus_t cudnnGetActivationDescriptor(
    cudnnActivationDescriptor_t d,
    cudnnActivationMode_t *mode, cudnnNanPropagation_t *nanOpt, double *coeff)
{
  VGRE_HOST_ACCESS();
    if (!d) return CUDNN_STATUS_INVALID_VALUE;
    const auto* a = (const ActDesc*)d;
    if (mode)   *mode   = a->mode;
    if (nanOpt) *nanOpt = CUDNN_NOT_PROPAGATE_NAN;
    if (coeff)  *coeff  = a->coeff;
    return CUDNN_STATUS_SUCCESS;
}

cudnnStatus_t cudnnGetOpTensorDescriptor(
    cudnnOpTensorDescriptor_t desc,
    cudnnOpTensorOp_t *op, cudnnDataType_t *compType, cudnnNanPropagation_t *nanOpt)
{
  VGRE_HOST_ACCESS();
    if (!desc) return CUDNN_STATUS_INVALID_VALUE;
    const auto* d = (const OpTensorDesc*)desc;
    if (op)       *op       = d->op;
    if (compType) *compType = d->compType;
    if (nanOpt)   *nanOpt   = d->nanOpt;
    return CUDNN_STATUS_SUCCESS;
}

cudnnStatus_t cudnnGetReduceTensorDescriptor(
    cudnnReduceTensorDescriptor_t desc,
    cudnnReduceTensorOp_t *op, cudnnDataType_t *compType,
    cudnnNanPropagation_t *nanOpt,
    cudnnReduceTensorOp_t *idxCompType, cudnnDataType_t *outType)
{
  VGRE_HOST_ACCESS();
    if (!desc) return CUDNN_STATUS_INVALID_VALUE;
    const auto* d = (const ReduceTensorDesc*)desc;
    if (op)          *op          = d->op;
    if (compType)    *compType    = d->compType;
    if (nanOpt)      *nanOpt      = d->nanOpt;
    if (idxCompType) *idxCompType = d->op;    // mirror op for index type
    if (outType)     *outType     = d->compType;
    return CUDNN_STATUS_SUCCESS;
}

// ── Convolution group count + math type ──────────────────────────────────────

cudnnStatus_t cudnnSetConvolutionGroupCount(
    cudnnConvolutionDescriptor_t d, int groupCount)
{
  VGRE_HOST_ACCESS();
    if (!d || groupCount < 1) return CUDNN_STATUS_INVALID_VALUE;
    ((ConvDesc*)d)->groupCount = groupCount;
    return CUDNN_STATUS_SUCCESS;
}

cudnnStatus_t cudnnGetConvolutionGroupCount(
    cudnnConvolutionDescriptor_t d, int *groupCount)
{
  VGRE_HOST_ARGS(groupCount);
    if (!d || !groupCount) return CUDNN_STATUS_INVALID_VALUE;
    *groupCount = ((ConvDesc*)d)->groupCount;
    return CUDNN_STATUS_SUCCESS;
}

cudnnStatus_t cudnnSetConvolutionMathType(
    cudnnConvolutionDescriptor_t d, int mathType)
{
  VGRE_HOST_ACCESS();
    if (!d) return CUDNN_STATUS_INVALID_VALUE;
    ((ConvDesc*)d)->mathType = mathType;
    return CUDNN_STATUS_SUCCESS;
}

cudnnStatus_t cudnnGetConvolutionMathType(
    cudnnConvolutionDescriptor_t d, int *mathType)
{
  VGRE_HOST_ARGS(mathType);
    if (!d || !mathType) return CUDNN_STATUS_INVALID_VALUE;
    *mathType = ((ConvDesc*)d)->mathType;
    return CUDNN_STATUS_SUCCESS;
}

// ── cudnnGetDropoutDescriptor ─────────────────────────────────────────────────

cudnnStatus_t cudnnGetDropoutDescriptor(
    cudnnDropoutDescriptor_t desc,
    cudnnHandle_t /*handle*/,
    float *dropout, void **states, unsigned long long *seed)
{
  VGRE_HOST_ACCESS();
    if (!desc) return CUDNN_STATUS_INVALID_VALUE;
    const auto* d = (const DropoutDesc*)desc;
    if (dropout) *dropout = d->dropout;
    if (states)  *states  = d->states;
    if (seed)    *seed    = d->seed;
    return CUDNN_STATUS_SUCCESS;
}

} // extern "C"
