// cuDNN convolution: forward (float, half, bfloat16 and int8), fused with bias, addition and
// activation, backward data, backward filter, backward bias, the algorithm lists and im2col.
//
// 1, 2 or 3 spatial dims, groups, strides, dilations, every tensor layout (DnnStage). All
// algorithms give the same result; the ones that run a kernel of their own are Winograd (3x3,
// stride and dilation 1) and the matrix product for 1x1 filters, the others take the direct loop.

#include "cudnn_internal.h"

#include "vgre/common/openmp_helper.h"
#include "vgre/runtime/vector_engine.h"

namespace {

bool isInt8(cudnnDataType_t t) { return t == CUDNN_DATA_INT8 || t == CUDNN_DATA_INT8x4 || t == CUDNN_DATA_INT8x32; }
int vectorLength(cudnnDataType_t t) {   // the channels in one element
    return t == CUDNN_DATA_INT8x4 || t == CUDNN_DATA_UINT8x4 ? 4 : t == CUDNN_DATA_INT8x32 ? 32 : 1;
}
int filterShape(const FilterDesc* f, int* dims) {
    if (f->nbDims) { std::copy(f->dims, f->dims + f->nbDims, dims); return f->nbDims; }
    dims[0] = f->k; dims[1] = f->c; dims[2] = f->r; dims[3] = f->s;
    return 4;
}

// x, the filter and y fit the convolution.
cudnnStatus_t checkShapes(cudnnTensorDescriptor_t x, cudnnFilterDescriptor_t w, cudnnConvolutionDescriptor_t cv, cudnnTensorDescriptor_t y) {
    if (!x || !w || !cv || !y) return CUDNN_STATUS_BAD_PARAM;
    int xd[kDnnDimMax], yd[kDnnDimMax], wd[kDnnDimMax], st[kDnnDimMax];
    const int nb = dnnTensorShape(x, xd, st), nbY = dnnTensorShape(y, yd, st), nbW = filterShape(w, wd);
    if (nbY != nb || nbW != nb || cv->nbSpatial != nb - 2) return CUDNN_STATUS_BAD_PARAM;
    const int g = cv->groupCount;
    if (g < 1 || wd[0] % g || xd[0] != yd[0] || xd[1] * vectorLength(x->dtype) != wd[1] * vectorLength(w->dtype) * g ||
        yd[1] * vectorLength(y->dtype) != wd[0])
        return CUDNN_STATUS_BAD_PARAM;
    for (int i = 0; i < cv->nbSpatial; ++i) {
        const int reach = xd[i + 2] + 2 * cv->pad[i] - cv->dil[i] * (wd[i + 2] - 1) - 1;
        if (reach < 0 || yd[i + 2] != reach / cv->str[i] + 1) return CUDNN_STATUS_BAD_PARAM;
    }
    return CUDNN_STATUS_SUCCESS;
}
bool winogradFits(const FilterDesc* f, const ConvDesc* cv) {
    return cv->nbSpatial == 2 && f->r == 3 && f->s == 3 && cv->str_h == 1 && cv->str_w == 1 && cv->dil_h == 1 && cv->dil_w == 1;
}
bool pointFilter(const FilterDesc* f, const ConvDesc* cv) {
    return cv->nbSpatial <= 2 && f->r == 1 && f->s == 1 && cv->str_h == 1 && cv->str_w == 1 && cv->pad_h == 0 && cv->pad_w == 0;
}
size_t elements(const TensorDesc* d) { return static_cast<size_t>(d->n) * d->c * d->h * d->w; }

// out = conv(x, w) on packed float NC(D)HW data.
void convolve(const TensorDesc* x, const float* xs, const FilterDesc* f, const float* ws, const ConvDesc* cv,
              cudnnConvolutionFwdAlgo_t algo, const TensorDesc* y, std::vector<float>& out) {
    out.assign(elements(y), 0.0f);
    const size_t flops = 2 * elements(y) * f->c * f->r * f->s;
    VgreDnnTimed timer("cudnn::conv_fwd", flops, sizeof(float) * (elements(x) + elements(y) + static_cast<size_t>(f->k) * f->c * f->r * f->s));
    if (cv->nbSpatial == 3) {
        DnnShape3 a, b;
        dnnShape3(const_cast<TensorDesc*>(x), a);
        dnnShape3(const_cast<TensorDesc*>(y), b);
        dnnConv3Taps(a, b, f->dims[0], f->dims[1], f->dims[2], f->dims[3], f->dims[4], cv,
                     [&](size_t yi, size_t wi, size_t xi) { out[yi] += ws[wi] * xs[xi]; });
    } else if (pointFilter(f, cv)) {
        const int g = cv->groupCount, Kg = f->k / g, Cg = f->c;
        const size_t cells = static_cast<size_t>(x->h) * x->w;
        #ifdef _OPENMP
        #pragma omp parallel for OMP_COLLAPSE(2) if (flops > 65536)
        #endif
        for (int n = 0; n < x->n; ++n)
        for (int k = 0; k < f->k; ++k) {
            float* o = &out[(static_cast<size_t>(n) * f->k + k) * cells];
            for (int c = 0; c < Cg; ++c) {
                const float v = ws[static_cast<size_t>(k) * Cg + c];
                const float* in = xs + (static_cast<size_t>(n) * x->c + (k / Kg) * Cg + c) * cells;
                for (size_t i = 0; i < cells; ++i) o[i] += v * in[i];
            }
        }
    } else if (algo == CUDNN_CONVOLUTION_FWD_ALGO_WINOGRAD && winogradFits(f, cv)) {
        // F(4x4, 3x3): 36 products a tile instead of 144
        cpuWinograd4x4_3x3(x->n, x->c, x->h, x->w, f->k, cv->pad_h, cv->pad_w, xs, ws, out.data(), cv->groupCount);
    } else {
        cpuConv2d(x->n, x->c, x->h, x->w, f->k, f->r, f->s, cv->pad_h, cv->pad_w, cv->str_h, cv->str_w, cv->dil_h, cv->dil_w,
                  xs, ws, out.data(), cv->groupCount);
    }
}

// Int8 data as plain N, C, spatial with the vectors' channels unrolled.
std::vector<int8_t> plainInt8(int nb, const int* dims, const int* strides, int v, const void* p, bool flip) {
    size_t cells = 1, total = 1;
    for (int i = 0; i < nb; ++i) { total *= dims[i]; if (i >= 2) cells *= dims[i]; }
    std::vector<int8_t> out(total * v);
    const int8_t* s = static_cast<const int8_t*>(p);
    dnnForEach(nb, dims, strides, [&](long long e, long long off) {
        const size_t cell = e % cells, c = (e / cells) % dims[1], n = e / cells / dims[1];
        const size_t at = flip ? cells - 1 - cell : cell;   // all spatial dims reversed
        for (int i = 0; i < v; ++i) out[((n * dims[1] + c) * v + i) * cells + at] = s[off * v + i];
    });
    return out;
}
// The exact integer convolution, one group after the other: im2col, then the int8 matrix product.
cudnnStatus_t convolveInt8(cudnnTensorDescriptor_t xd, const void* x, cudnnFilterDescriptor_t wd, const void* w,
                           cudnnConvolutionDescriptor_t cv, cudnnTensorDescriptor_t yd, std::vector<int32_t>& out) {
    if (!isInt8(wd->dtype)) return CUDNN_STATUS_NOT_SUPPORTED;
    int xs[kDnnDimMax], st[kDnnDimMax], ws[kDnnDimMax], ys[kDnnDimMax], unused[kDnnDimMax];
    const int nb = dnnTensorShape(xd, xs, st);
    dnnTensorShape(yd, ys, unused);
    const std::vector<int8_t> xp = plainInt8(nb, xs, st, vectorLength(xd->dtype), x, false);
    filterShape(wd, ws);
    int fst[kDnnDimMax], s = 1;
    if (wd->fmt == CUDNN_TENSOR_NHWC) {
        fst[1] = s; s *= ws[1];
        for (int i = nb - 1; i >= 2; --i) { fst[i] = s; s *= ws[i]; }
        fst[0] = s;
    } else {
        for (int i = nb - 1; i >= 0; --i) { fst[i] = s; s *= ws[i]; }
    }
    const std::vector<int8_t> wp = plainInt8(nb, ws, fst, vectorLength(wd->dtype), w, cv->mode == CUDNN_CONVOLUTION);
    // every rank as 3 spatial dims
    int in[3] = {1, 1, 1}, k[3] = {1, 1, 1}, o[3] = {1, 1, 1}, pad[3] = {0, 0, 0}, str[3] = {1, 1, 1}, dil[3] = {1, 1, 1};
    for (int i = 0; i < nb - 2; ++i) {
        const int d = 3 - (nb - 2) + i;
        in[d] = xs[i + 2]; k[d] = ws[i + 2]; o[d] = ys[i + 2]; pad[d] = cv->pad[i]; str[d] = cv->str[i]; dil[d] = cv->dil[i];
    }
    const int N = xs[0], g = cv->groupCount, Cg = ws[1] * vectorLength(wd->dtype), Kg = ws[0] / g, C = Cg * g;
    const size_t cellsX = static_cast<size_t>(in[0]) * in[1] * in[2], cellsY = static_cast<size_t>(o[0]) * o[1] * o[2];
    const size_t taps = static_cast<size_t>(k[0]) * k[1] * k[2], inner = taps * Cg, rows = N * cellsY;
    if (rows > static_cast<size_t>(std::numeric_limits<int>::max()) || inner > static_cast<size_t>(std::numeric_limits<int>::max()))
        return CUDNN_STATUS_NOT_SUPPORTED;
    out.assign(rows * Kg * g, 0);
    std::vector<int8_t> col(rows * inner), wt(inner * Kg);
    std::vector<int32_t> prod(rows * Kg);
    for (int q = 0; q < g; ++q) {
        std::fill(col.begin(), col.end(), int8_t(0));
        #ifdef _OPENMP
        #pragma omp parallel for if (rows * inner > 65536)
        #endif
        for (int row = 0; row < static_cast<int>(rows); ++row) {
            const size_t n = row / cellsY, cell = row % cellsY;
            const int pos[3] = {static_cast<int>(cell / (static_cast<size_t>(o[1]) * o[2])), static_cast<int>(cell / o[2] % o[1]), static_cast<int>(cell % o[2])};
            for (size_t t = 0; t < taps; ++t) {
                const int tap[3] = {static_cast<int>(t / (static_cast<size_t>(k[1]) * k[2])), static_cast<int>(t / k[2] % k[1]), static_cast<int>(t % k[2])};
                int at[3];
                bool inside = true;
                for (int d = 0; d < 3; ++d) {
                    at[d] = pos[d] * str[d] - pad[d] + tap[d] * dil[d];
                    inside = inside && at[d] >= 0 && at[d] < in[d];
                }
                if (!inside) continue;
                const size_t cx = (static_cast<size_t>(at[0]) * in[1] + at[1]) * in[2] + at[2];
                for (int c = 0; c < Cg; ++c) col[row * inner + c * taps + t] = xp[((n * C) + q * Cg + c) * cellsX + cx];
            }
        }
        for (int i = 0; i < Kg; ++i)
            for (size_t j = 0; j < inner; ++j) wt[j * Kg + i] = wp[(static_cast<size_t>(q) * Kg + i) * inner + j];
        std::fill(prod.begin(), prod.end(), 0);
        vgre::runtime::VectorEngine::instance().matMulInt8(col.data(), wt.data(), prod.data(), static_cast<int>(rows), Kg, static_cast<int>(inner));
        for (size_t row = 0; row < rows; ++row)
            for (int i = 0; i < Kg; ++i)
                out[((row / cellsY) * Kg * g + q * Kg + i) * cellsY + row % cellsY] = prod[row * Kg + i];
    }
    return CUDNN_STATUS_SUCCESS;
}
// y (int8 rounded and saturated, in plain or vector layout; int32; or a float type) from v(n, k,
// cell), with beta * y added.
template <typename F>
cudnnStatus_t writeOutput(cudnnTensorDescriptor_t yd, void* y, float beta, F&& v) {
    int dims[kDnnDimMax], st[kDnnDimMax];
    const int nb = dnnTensorShape(yd, dims, st), len = vectorLength(yd->dtype);
    const cudnnDataType_t t = yd->dtype;
    if (!isInt8(t) && t != CUDNN_DATA_INT32 && t != CUDNN_DATA_FLOAT && t != CUDNN_DATA_HALF && t != CUDNN_DATA_BFLOAT16)
        return CUDNN_STATUS_NOT_SUPPORTED;
    size_t cells = 1;
    for (int i = 2; i < nb; ++i) cells *= dims[i];
    dnnForEach(nb, dims, st, [&](long long e, long long off) {
        const size_t cell = e % cells, c = (e / cells) % dims[1], n = e / cells / dims[1];
        for (int i = 0; i < len; ++i) {
            const long long at = off * len + i;
            double r = v(n, c * len + i, cell);
            if (isInt8(t)) {
                int8_t* o = static_cast<int8_t*>(y) + at;
                if (beta != 0.0f) r += static_cast<double>(beta) * *o;
                *o = vgre_round_sat_i8(static_cast<float>(r));
            } else if (t == CUDNN_DATA_INT32) {
                int32_t* o = static_cast<int32_t*>(y) + at;
                if (beta != 0.0f) r += static_cast<double>(beta) * *o;
                *o = static_cast<int32_t>(std::llround(std::min(std::max(r, -2147483648.0), 2147483647.0)));
            } else {
                dnnStore(t, y, at, beta != 0.0f ? r + beta * dnnLoad(t, y, at) : r);
            }
        }
    });
    return CUDNN_STATUS_SUCCESS;
}

// ── The algorithm lists ──────────────────────────────────────────────────────
template <typename Perf, typename Algo>
void list(const std::vector<Algo>& algos, int requested, int* returned, Perf* out) {
    *returned = std::min(requested, static_cast<int>(algos.size()));
    for (int i = 0; i < *returned; ++i) {
        out[i] = Perf{};
        out[i].algo = algos[i];
        out[i].status = CUDNN_STATUS_SUCCESS;
        out[i].time = -1.0f;   // not measured
        out[i].memory = 0;
        out[i].mathType = CUDNN_DEFAULT_MATH;
    }
}
// Runs every algorithm once and sorts by the time it took, in milliseconds.
template <typename Perf, typename Run>
void measure(int count, Perf* p, Run&& run) {
    for (int i = 0; i < count; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        p[i].status = run(p[i].algo);
        p[i].time = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    std::stable_sort(p, p + count, [](const Perf& a, const Perf& b) {
        const bool fa = a.status == CUDNN_STATUS_SUCCESS, fb = b.status == CUDNN_STATUS_SUCCESS;
        return fa != fb ? fa : a.time < b.time;
    });
}
// The order cudnnGet...Algorithm gives without measuring: the kernel made for the shape first.
std::vector<cudnnConvolutionFwdAlgo_t> forwardAlgos(cudnnFilterDescriptor_t w, cudnnConvolutionDescriptor_t cv) {
    if (winogradFits(w, cv) && !isInt8(w->dtype))
        return {CUDNN_CONVOLUTION_FWD_ALGO_WINOGRAD, CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM};
    if (pointFilter(w, cv)) return {CUDNN_CONVOLUTION_FWD_ALGO_GEMM, CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM};
    return {CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM, CUDNN_CONVOLUTION_FWD_ALGO_DIRECT};
}
size_t bytesOf(cudnnTensorDescriptor_t d) { size_t n = 0; cudnnGetTensorSizeInBytes(d, &n); return n; }
size_t bytesOf(cudnnFilterDescriptor_t d) { size_t n = 0; cudnnGetFilterSizeInBytes(d, &n); return n; }

}  // namespace

extern "C" {

// ── Work space: the algorithms allocate what they use ────────────────────────
cudnnStatus_t cudnnGetConvolutionForwardWorkspaceSize(cudnnHandle_t handle, const cudnnTensorDescriptor_t xDesc,
    const cudnnFilterDescriptor_t wDesc, const cudnnConvolutionDescriptor_t convDesc, const cudnnTensorDescriptor_t yDesc,
    cudnnConvolutionFwdAlgo_t algo, size_t* sizeInBytes)
{
  VGRE_HOST_ARGS(sizeInBytes);
    if (!handle || !sizeInBytes || algo < 0 || algo >= CUDNN_CONVOLUTION_FWD_ALGO_COUNT) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    *sizeInBytes = 0;
    if (algo == CUDNN_CONVOLUTION_FWD_ALGO_WINOGRAD && wDesc && convDesc && !winogradFits(wDesc, convDesc)) return vgre_dnn::done(__func__, CUDNN_STATUS_NOT_SUPPORTED);
    return vgre_dnn::done(__func__, checkShapes(xDesc, wDesc, convDesc, yDesc));
}
cudnnStatus_t cudnnGetConvolutionBackwardDataWorkspaceSize(cudnnHandle_t handle, const cudnnFilterDescriptor_t wDesc,
    const cudnnTensorDescriptor_t dyDesc, const cudnnConvolutionDescriptor_t convDesc, const cudnnTensorDescriptor_t dxDesc,
    cudnnConvolutionBwdDataAlgo_t algo, size_t* sizeInBytes)
{
  VGRE_HOST_ARGS(sizeInBytes);
    if (!handle || !sizeInBytes || algo < 0 || algo >= CUDNN_CONVOLUTION_BWD_DATA_ALGO_COUNT) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    *sizeInBytes = 0;
    return vgre_dnn::done(__func__, checkShapes(dxDesc, wDesc, convDesc, dyDesc));
}
cudnnStatus_t cudnnGetConvolutionBackwardFilterWorkspaceSize(cudnnHandle_t handle, const cudnnTensorDescriptor_t xDesc,
    const cudnnTensorDescriptor_t dyDesc, const cudnnConvolutionDescriptor_t convDesc, const cudnnFilterDescriptor_t gradDesc,
    cudnnConvolutionBwdFilterAlgo_t algo, size_t* sizeInBytes)
{
  VGRE_HOST_ARGS(sizeInBytes);
    if (!handle || !sizeInBytes || algo < 0 || algo >= CUDNN_CONVOLUTION_BWD_FILTER_ALGO_COUNT) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    *sizeInBytes = 0;
    return vgre_dnn::done(__func__, checkShapes(xDesc, gradDesc, convDesc, dyDesc));
}

// ── Forward ──────────────────────────────────────────────────────────────────
// y = alpha * conv(x, w) + beta * y. Int8 x and w: y int32, int8 (rounded, saturated) or float.
cudnnStatus_t cudnnConvolutionForward(cudnnHandle_t handle, const void* alpha, const cudnnTensorDescriptor_t xDesc,
    const void* x, const cudnnFilterDescriptor_t wDesc, const void* w, const cudnnConvolutionDescriptor_t convDesc,
    cudnnConvolutionFwdAlgo_t algo, void* workSpace, size_t workSpaceSizeInBytes, const void* beta,
    const cudnnTensorDescriptor_t yDesc, void* y)
{
  VGRE_DNN_CALL(cudnnConvolutionForward, handle, vgre::api::scalar(alpha, sizeof(float)), xDesc, x, wDesc, w,
      convDesc, algo, workSpace, workSpaceSizeInBytes, vgre::api::scalar(beta, sizeof(float)), yDesc, y);
  VGRE_HOST_ARGS(alpha, x, w, workSpace, beta, y);
    if (!handle || !alpha || !beta || !x || !w || !y) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    if (cudnnStatus_t e = checkShapes(xDesc, wDesc, convDesc, yDesc)) return vgre_dnn::done(__func__, e);
    if (algo == CUDNN_CONVOLUTION_FWD_ALGO_WINOGRAD && !winogradFits(wDesc, convDesc)) return vgre_dnn::done(__func__, CUDNN_STATUS_NOT_SUPPORTED);
    const float a = *static_cast<const float*>(alpha), b = *static_cast<const float*>(beta);
    if (isInt8(xDesc->dtype)) {
        std::vector<int32_t> r;
        if (cudnnStatus_t e = convolveInt8(xDesc, x, wDesc, w, convDesc, yDesc, r)) return vgre_dnn::done(__func__, e);
        const size_t K = wDesc->k, cells = r.size() / (static_cast<size_t>(xDesc->n) * K);
        return vgre_dnn::done(__func__, writeOutput(yDesc, y, b, [&](size_t n, size_t k, size_t i) { return static_cast<double>(a) * r[(n * K + k) * cells + i]; }));
    }
    DnnStage st(DnnStage::kFloats);
    const float* xs = static_cast<const float*>(st.in(xDesc, x));
    const float* ws = static_cast<const float*>(st.filter(wDesc, w, convDesc->mode == CUDNN_CONVOLUTION));
    float* ys = static_cast<float*>(st.out(yDesc, y));
    if (st.status() != CUDNN_STATUS_SUCCESS) return vgre_dnn::done(__func__, st.status());
    std::vector<float> r;
    convolve(st.view(xDesc), xs, st.viewFilter(wDesc), ws, convDesc, algo, st.view(yDesc), r);
    dnnBlend(ys, r.data(), r.size(), alpha, beta);
    return vgre_dnn::done(__func__, st.finish(CUDNN_STATUS_SUCCESS));
}

// y = act(alpha1 * conv(x, w) + alpha2 * z + bias). z has y's shape, bias one value per channel.
// Int8 x and w: float bias, z in y's type, y int8 or float.
cudnnStatus_t cudnnConvolutionBiasActivationForward(cudnnHandle_t handle, const void* alpha1, const cudnnTensorDescriptor_t xDesc,
    const void* x, const cudnnFilterDescriptor_t wDesc, const void* w, const cudnnConvolutionDescriptor_t convDesc,
    cudnnConvolutionFwdAlgo_t algo, void* workSpace, size_t workSpaceSizeInBytes, const void* alpha2,
    const cudnnTensorDescriptor_t zDesc, const void* z, const cudnnTensorDescriptor_t biasDesc, const void* bias,
    const cudnnActivationDescriptor_t activationDesc, const cudnnTensorDescriptor_t yDesc, void* y)
{
  VGRE_DNN_CALL(cudnnConvolutionBiasActivationForward, handle, vgre::api::scalar(alpha1, sizeof(float)), xDesc, x,
      wDesc, w, convDesc, algo, workSpace, workSpaceSizeInBytes, vgre::api::scalar(alpha2, sizeof(float)), zDesc, z,
      biasDesc, bias, activationDesc, yDesc, y);
  VGRE_HOST_ARGS(alpha1, x, w, workSpace, alpha2, z, bias, y);
    if (!handle || !alpha1 || !x || !w || !y || (z && (!alpha2 || !zDesc)) || (bias && !biasDesc) ||
        (activationDesc && !isValidActivationDescriptor(*activationDesc)))
        return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    if (cudnnStatus_t e = checkShapes(xDesc, wDesc, convDesc, yDesc)) return vgre_dnn::done(__func__, e);
    if (algo == CUDNN_CONVOLUTION_FWD_ALGO_WINOGRAD && !winogradFits(wDesc, convDesc)) return vgre_dnn::done(__func__, CUDNN_STATUS_NOT_SUPPORTED);
    const float a1 = *static_cast<const float*>(alpha1), a2 = z ? *static_cast<const float*>(alpha2) : 0.0f;
    if (a2 == 0.0f) z = nullptr;
    const int K = wDesc->k;
    if (z) {
        int zd[kDnnDimMax], yd[kDnnDimMax], s[kDnnDimMax];
        const int nz = dnnTensorShape(zDesc, zd, s), ny = dnnTensorShape(yDesc, yd, s);
        if (nz != ny || !std::equal(zd, zd + nz, yd)) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    }
    if (bias && elements(biasDesc) != static_cast<size_t>(K)) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    DnnStage st(DnnStage::kFloats);
    const float* bs = static_cast<const float*>(st.in(biasDesc, bias));
    auto act = [&](float v) { return activationDesc ? applyActivation(v, *activationDesc) : v; };
    if (isInt8(xDesc->dtype)) {
        if (st.status() != CUDNN_STATUS_SUCCESS) return vgre_dnn::done(__func__, st.status());
        std::vector<int32_t> r;
        if (cudnnStatus_t e = convolveInt8(xDesc, x, wDesc, w, convDesc, yDesc, r)) return vgre_dnn::done(__func__, e);
        const size_t cells = r.size() / (static_cast<size_t>(xDesc->n) * K);
        std::vector<int8_t> zp;
        std::vector<float> zf;
        if (z) {
            int zd[kDnnDimMax], s[kDnnDimMax];
            const int nz = dnnTensorShape(zDesc, zd, s);
            if (isInt8(zDesc->dtype)) {
                zp = plainInt8(nz, zd, s, vectorLength(zDesc->dtype), z, false);
            } else if (zDesc->dtype == CUDNN_DATA_FLOAT) {
                zf.resize(r.size());
                dnnForEach(nz, zd, s, [&](long long e, long long off) { zf[e] = static_cast<const float*>(z)[off]; });
            } else {
                return vgre_dnn::done(__func__, CUDNN_STATUS_NOT_SUPPORTED);
            }
        }
        return vgre_dnn::done(__func__, writeOutput(yDesc, y, 0.0f, [&](size_t n, size_t k, size_t i) {
            const size_t e = (n * K + k) * cells + i;
            float v = a1 * static_cast<float>(r[e]);
            if (z) v += a2 * (zf.empty() ? static_cast<float>(zp[e]) : zf[e]);
            if (bs) v += bs[k];
            return static_cast<double>(act(v));
        }));
    }
    const float* xs = static_cast<const float*>(st.in(xDesc, x));
    const float* ws = static_cast<const float*>(st.filter(wDesc, w, convDesc->mode == CUDNN_CONVOLUTION));
    const float* zs = z ? static_cast<const float*>(st.in(zDesc, z)) : nullptr;
    float* ys = static_cast<float*>(st.out(yDesc, y));
    if (st.status() != CUDNN_STATUS_SUCCESS) return vgre_dnn::done(__func__, st.status());
    std::vector<float> r;
    convolve(st.view(xDesc), xs, st.viewFilter(wDesc), ws, convDesc, algo, st.view(yDesc), r);
    const size_t cells = r.size() / (static_cast<size_t>(xDesc->n) * K);
    for (size_t e = 0; e < r.size(); ++e) {
        float v = a1 * r[e];
        if (zs) v += a2 * zs[e];
        if (bs) v += bs[e / cells % K];
        ys[e] = act(v);
    }
    return vgre_dnn::done(__func__, st.finish(CUDNN_STATUS_SUCCESS));
}

// ── Backward ─────────────────────────────────────────────────────────────────
cudnnStatus_t cudnnConvolutionBackwardData(cudnnHandle_t handle, const void* alpha, const cudnnFilterDescriptor_t wDesc,
    const void* w, const cudnnTensorDescriptor_t dyDesc, const void* dy, const cudnnConvolutionDescriptor_t convDesc,
    cudnnConvolutionBwdDataAlgo_t algo, void* workSpace, size_t workSpaceSizeInBytes, const void* beta,
    const cudnnTensorDescriptor_t dxDesc, void* dx)
{
  VGRE_DNN_CALL(cudnnConvolutionBackwardData, handle, vgre::api::scalar(alpha, sizeof(float)), wDesc, w, dyDesc, dy,
      convDesc, algo, workSpace, workSpaceSizeInBytes, vgre::api::scalar(beta, sizeof(float)), dxDesc, dx);
  VGRE_HOST_ARGS(alpha, w, dy, workSpace, beta, dx);
    if (!handle || !alpha || !beta || !w || !dy || !dx) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    if (cudnnStatus_t e = checkShapes(dxDesc, wDesc, convDesc, dyDesc)) return vgre_dnn::done(__func__, e);
    DnnStage st(DnnStage::kFloats);
    const void* ws = st.filter(wDesc, w, convDesc->mode == CUDNN_CONVOLUTION);
    const void* gs = st.in(dyDesc, dy);
    void* xs = st.out(dxDesc, dx);
    if (st.status() != CUDNN_STATUS_SUCCESS) return vgre_dnn::done(__func__, st.status());
    if (convDesc->nbSpatial == 3)
        return vgre_dnn::done(__func__, st.finish(dnnConvNdBackwardData(alpha, beta, st.viewFilter(wDesc), ws, st.view(dyDesc), gs, convDesc, st.view(dxDesc), xs)));
    const TensorDesc* t = st.view(dxDesc);
    std::vector<float> r(elements(dxDesc), 0.0f);
    cpuConv2dBackwardData(t->n, t->c, t->h, t->w, wDesc->k, wDesc->r, wDesc->s, convDesc->pad_h, convDesc->pad_w, convDesc->str_h,
                          convDesc->str_w, convDesc->dil_h, convDesc->dil_w, static_cast<const float*>(gs),
                          static_cast<const float*>(ws), r.data(), convDesc->groupCount);
    dnnBlend(static_cast<float*>(xs), r.data(), r.size(), alpha, beta);
    return vgre_dnn::done(__func__, st.finish(CUDNN_STATUS_SUCCESS));
}
cudnnStatus_t cudnnConvolutionBackwardFilter(cudnnHandle_t handle, const void* alpha, const cudnnTensorDescriptor_t xDesc,
    const void* x, const cudnnTensorDescriptor_t dyDesc, const void* dy, const cudnnConvolutionDescriptor_t convDesc,
    cudnnConvolutionBwdFilterAlgo_t algo, void* workSpace, size_t workSpaceSizeInBytes, const void* beta,
    const cudnnFilterDescriptor_t dwDesc, void* dw)
{
  VGRE_DNN_CALL(cudnnConvolutionBackwardFilter, handle, vgre::api::scalar(alpha, sizeof(float)), xDesc, x, dyDesc,
      dy, convDesc, algo, workSpace, workSpaceSizeInBytes, vgre::api::scalar(beta, sizeof(float)), dwDesc, dw);
  VGRE_HOST_ARGS(alpha, x, dy, workSpace, beta, dw);
    if (!handle || !alpha || !beta || !x || !dy || !dw) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    if (cudnnStatus_t e = checkShapes(xDesc, dwDesc, convDesc, dyDesc)) return vgre_dnn::done(__func__, e);
    DnnStage st(DnnStage::kFloats);
    const void* xs = st.in(xDesc, x);
    const void* gs = st.in(dyDesc, dy);
    void* ws = st.filterOut(dwDesc, dw, convDesc->mode == CUDNN_CONVOLUTION);
    if (st.status() != CUDNN_STATUS_SUCCESS) return vgre_dnn::done(__func__, st.status());
    if (convDesc->nbSpatial == 3)
        return vgre_dnn::done(__func__, st.finish(dnnConvNdBackwardFilter(alpha, beta, st.view(xDesc), xs, st.view(dyDesc), gs, convDesc, st.viewFilter(dwDesc), ws)));
    const TensorDesc* t = st.view(xDesc);
    std::vector<float> r(static_cast<size_t>(dwDesc->k) * dwDesc->c * dwDesc->r * dwDesc->s, 0.0f);
    cpuConv2dBackwardFilter(t->n, t->c, t->h, t->w, dwDesc->k, dwDesc->r, dwDesc->s, convDesc->pad_h, convDesc->pad_w,
                            convDesc->str_h, convDesc->str_w, convDesc->dil_h, convDesc->dil_w, static_cast<const float*>(xs),
                            static_cast<const float*>(gs), r.data(), convDesc->groupCount);
    dnnBlend(static_cast<float*>(ws), r.data(), r.size(), alpha, beta);
    return vgre_dnn::done(__func__, st.finish(CUDNN_STATUS_SUCCESS));
}
// db[k] = alpha * sum over n and the spatial dims of dy[n, k] + beta * db[k]
cudnnStatus_t cudnnConvolutionBackwardBias(cudnnHandle_t handle, const void* alpha, const cudnnTensorDescriptor_t dyDesc,
    const void* dy, const void* beta, const cudnnTensorDescriptor_t dbDesc, void* db)
{
  VGRE_DNN_CALL(cudnnConvolutionBackwardBias, handle, vgre::api::scalar(alpha, sizeof(float)), dyDesc, dy,
      vgre::api::scalar(beta, sizeof(float)), dbDesc, db);
  VGRE_HOST_ARGS(alpha, dy, beta, db);
    if (!handle || !alpha || !beta || !dyDesc || !dy || !dbDesc || !db || elements(dbDesc) != static_cast<size_t>(dyDesc->c))
        return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    DnnStage st(DnnStage::kFloats);
    const float* gs = static_cast<const float*>(st.in(dyDesc, dy));
    float* bs = static_cast<float*>(st.out(dbDesc, db));
    if (st.status() != CUDNN_STATUS_SUCCESS) return vgre_dnn::done(__func__, st.status());
    const size_t cells = static_cast<size_t>(dyDesc->h) * dyDesc->w, C = dyDesc->c;
    std::vector<float> r(C);
    for (size_t k = 0; k < C; ++k) {
        double s = 0.0;
        for (int n = 0; n < dyDesc->n; ++n)
            for (size_t i = 0; i < cells; ++i) s += gs[(n * C + k) * cells + i];
        r[k] = static_cast<float>(s);
    }
    dnnBlend(bs, r.data(), C, alpha, beta);
    return vgre_dnn::done(__func__, st.finish(CUDNN_STATUS_SUCCESS));
}

// ── Algorithm lists ──────────────────────────────────────────────────────────
// cudnnGet...Algorithm_v7 orders by shape; cudnnFind...Algorithm runs each on zeros of its own and
// cudnnFind...AlgorithmEx on the caller's data (its output is overwritten), and order by time.
cudnnStatus_t cudnnGetConvolutionForwardAlgorithmMaxCount(cudnnHandle_t handle, int* count)
{
  VGRE_HOST_ARGS(count);
    if (!handle || !count) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    *count = CUDNN_CONVOLUTION_FWD_ALGO_COUNT;
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}
cudnnStatus_t cudnnGetConvolutionBackwardDataAlgorithmMaxCount(cudnnHandle_t handle, int* count)
{
  VGRE_HOST_ARGS(count);
    if (!handle || !count) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    *count = CUDNN_CONVOLUTION_BWD_DATA_ALGO_COUNT;
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}
cudnnStatus_t cudnnGetConvolutionBackwardFilterAlgorithmMaxCount(cudnnHandle_t handle, int* count)
{
  VGRE_HOST_ARGS(count);
    if (!handle || !count) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    *count = CUDNN_CONVOLUTION_BWD_FILTER_ALGO_COUNT;
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}

cudnnStatus_t cudnnGetConvolutionForwardAlgorithm_v7(cudnnHandle_t handle, const cudnnTensorDescriptor_t srcDesc,
    const cudnnFilterDescriptor_t filterDesc, const cudnnConvolutionDescriptor_t convDesc, const cudnnTensorDescriptor_t destDesc,
    const int requestedAlgoCount, int* returnedAlgoCount, cudnnConvolutionFwdAlgoPerf_t perfResults[])
{
  VGRE_HOST_ACCESS();
    if (!handle || !returnedAlgoCount || !perfResults || requestedAlgoCount < 1) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    if (cudnnStatus_t e = checkShapes(srcDesc, filterDesc, convDesc, destDesc)) return vgre_dnn::done(__func__, e);
    list(forwardAlgos(filterDesc, convDesc), requestedAlgoCount, returnedAlgoCount, perfResults);
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}
cudnnStatus_t cudnnFindConvolutionForwardAlgorithmEx(cudnnHandle_t handle, const cudnnTensorDescriptor_t xDesc, const void* x,
    const cudnnFilterDescriptor_t wDesc, const void* w, const cudnnConvolutionDescriptor_t convDesc,
    const cudnnTensorDescriptor_t yDesc, void* y, const int requestedAlgoCount, int* returnedAlgoCount,
    cudnnConvolutionFwdAlgoPerf_t* perfResults, void* workSpace, size_t workSpaceSizeInBytes)
{
  VGRE_LIBRARY_TURN(handle ? handle->stream : nullptr, CUDNN_STATUS_EXECUTION_FAILED_CUDART);
  VGRE_HOST_ACCESS();
    if (!x || !w || !y) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    if (cudnnStatus_t e = cudnnGetConvolutionForwardAlgorithm_v7(handle, xDesc, wDesc, convDesc, yDesc, requestedAlgoCount, returnedAlgoCount, perfResults))
        return vgre_dnn::done(__func__, e);
    const float one = 1.0f, zero = 0.0f;
    measure(*returnedAlgoCount, perfResults, [&](cudnnConvolutionFwdAlgo_t a) {
        return cudnnConvolutionForward(handle, &one, xDesc, x, wDesc, w, convDesc, a, workSpace, workSpaceSizeInBytes, &zero, yDesc, y);
    });
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}
cudnnStatus_t cudnnFindConvolutionForwardAlgorithm(cudnnHandle_t handle, const cudnnTensorDescriptor_t xDesc,
    const cudnnFilterDescriptor_t wDesc, const cudnnConvolutionDescriptor_t convDesc, const cudnnTensorDescriptor_t yDesc,
    const int requestedAlgoCount, int* returnedAlgoCount, cudnnConvolutionFwdAlgoPerf_t perfResults[])
{
  VGRE_LIBRARY_TURN(handle ? handle->stream : nullptr, CUDNN_STATUS_EXECUTION_FAILED_CUDART);
  VGRE_HOST_ACCESS();
    if (cudnnStatus_t e = checkShapes(xDesc, wDesc, convDesc, yDesc)) return vgre_dnn::done(__func__, e);
    std::vector<char> x(bytesOf(xDesc)), w(bytesOf(wDesc)), y(bytesOf(yDesc));
    return cudnnFindConvolutionForwardAlgorithmEx(handle, xDesc, x.data(), wDesc, w.data(), convDesc, yDesc, y.data(),
                                                  requestedAlgoCount, returnedAlgoCount, perfResults, nullptr, 0);
}

cudnnStatus_t cudnnGetConvolutionBackwardDataAlgorithm_v7(cudnnHandle_t handle, const cudnnFilterDescriptor_t filterDesc,
    const cudnnTensorDescriptor_t diffDesc, const cudnnConvolutionDescriptor_t convDesc, const cudnnTensorDescriptor_t gradDesc,
    const int requestedAlgoCount, int* returnedAlgoCount, cudnnConvolutionBwdDataAlgoPerf_t perfResults[])
{
  VGRE_HOST_ACCESS();
    if (!handle || !returnedAlgoCount || !perfResults || requestedAlgoCount < 1) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    if (cudnnStatus_t e = checkShapes(gradDesc, filterDesc, convDesc, diffDesc)) return vgre_dnn::done(__func__, e);
    list(std::vector<cudnnConvolutionBwdDataAlgo_t>{CUDNN_CONVOLUTION_BWD_DATA_ALGO_1, CUDNN_CONVOLUTION_BWD_DATA_ALGO_0},
         requestedAlgoCount, returnedAlgoCount, perfResults);
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}
cudnnStatus_t cudnnFindConvolutionBackwardDataAlgorithmEx(cudnnHandle_t handle, const cudnnFilterDescriptor_t wDesc, const void* w,
    const cudnnTensorDescriptor_t dyDesc, const void* dy, const cudnnConvolutionDescriptor_t convDesc,
    const cudnnTensorDescriptor_t dxDesc, void* dx, const int requestedAlgoCount, int* returnedAlgoCount,
    cudnnConvolutionBwdDataAlgoPerf_t* perfResults, void* workSpace, size_t workSpaceSizeInBytes)
{
  VGRE_LIBRARY_TURN(handle ? handle->stream : nullptr, CUDNN_STATUS_EXECUTION_FAILED_CUDART);
  VGRE_HOST_ACCESS();
    if (!w || !dy || !dx) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    if (cudnnStatus_t e = cudnnGetConvolutionBackwardDataAlgorithm_v7(handle, wDesc, dyDesc, convDesc, dxDesc, requestedAlgoCount, returnedAlgoCount, perfResults))
        return vgre_dnn::done(__func__, e);
    const float one = 1.0f, zero = 0.0f;
    measure(*returnedAlgoCount, perfResults, [&](cudnnConvolutionBwdDataAlgo_t a) {
        return cudnnConvolutionBackwardData(handle, &one, wDesc, w, dyDesc, dy, convDesc, a, workSpace, workSpaceSizeInBytes, &zero, dxDesc, dx);
    });
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}
cudnnStatus_t cudnnFindConvolutionBackwardDataAlgorithm(cudnnHandle_t handle, const cudnnFilterDescriptor_t wDesc,
    const cudnnTensorDescriptor_t dyDesc, const cudnnConvolutionDescriptor_t convDesc, const cudnnTensorDescriptor_t dxDesc,
    const int requestedAlgoCount, int* returnedAlgoCount, cudnnConvolutionBwdDataAlgoPerf_t perfResults[])
{
  VGRE_LIBRARY_TURN(handle ? handle->stream : nullptr, CUDNN_STATUS_EXECUTION_FAILED_CUDART);
  VGRE_HOST_ACCESS();
    if (cudnnStatus_t e = checkShapes(dxDesc, wDesc, convDesc, dyDesc)) return vgre_dnn::done(__func__, e);
    std::vector<char> w(bytesOf(wDesc)), dy(bytesOf(dyDesc)), dx(bytesOf(dxDesc));
    return cudnnFindConvolutionBackwardDataAlgorithmEx(handle, wDesc, w.data(), dyDesc, dy.data(), convDesc, dxDesc, dx.data(),
                                                       requestedAlgoCount, returnedAlgoCount, perfResults, nullptr, 0);
}

cudnnStatus_t cudnnGetConvolutionBackwardFilterAlgorithm_v7(cudnnHandle_t handle, const cudnnTensorDescriptor_t srcDesc,
    const cudnnTensorDescriptor_t diffDesc, const cudnnConvolutionDescriptor_t convDesc, const cudnnFilterDescriptor_t gradDesc,
    const int requestedAlgoCount, int* returnedAlgoCount, cudnnConvolutionBwdFilterAlgoPerf_t perfResults[])
{
  VGRE_HOST_ACCESS();
    if (!handle || !returnedAlgoCount || !perfResults || requestedAlgoCount < 1) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    if (cudnnStatus_t e = checkShapes(srcDesc, gradDesc, convDesc, diffDesc)) return vgre_dnn::done(__func__, e);
    list(std::vector<cudnnConvolutionBwdFilterAlgo_t>{CUDNN_CONVOLUTION_BWD_FILTER_ALGO_1, CUDNN_CONVOLUTION_BWD_FILTER_ALGO_0},
         requestedAlgoCount, returnedAlgoCount, perfResults);
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}
cudnnStatus_t cudnnFindConvolutionBackwardFilterAlgorithmEx(cudnnHandle_t handle, const cudnnTensorDescriptor_t xDesc, const void* x,
    const cudnnTensorDescriptor_t dyDesc, const void* dy, const cudnnConvolutionDescriptor_t convDesc,
    const cudnnFilterDescriptor_t dwDesc, void* dw, const int requestedAlgoCount, int* returnedAlgoCount,
    cudnnConvolutionBwdFilterAlgoPerf_t* perfResults, void* workSpace, size_t workSpaceSizeInBytes)
{
  VGRE_LIBRARY_TURN(handle ? handle->stream : nullptr, CUDNN_STATUS_EXECUTION_FAILED_CUDART);
  VGRE_HOST_ACCESS();
    if (!x || !dy || !dw) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    if (cudnnStatus_t e = cudnnGetConvolutionBackwardFilterAlgorithm_v7(handle, xDesc, dyDesc, convDesc, dwDesc, requestedAlgoCount, returnedAlgoCount, perfResults))
        return vgre_dnn::done(__func__, e);
    const float one = 1.0f, zero = 0.0f;
    measure(*returnedAlgoCount, perfResults, [&](cudnnConvolutionBwdFilterAlgo_t a) {
        return cudnnConvolutionBackwardFilter(handle, &one, xDesc, x, dyDesc, dy, convDesc, a, workSpace, workSpaceSizeInBytes, &zero, dwDesc, dw);
    });
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}
cudnnStatus_t cudnnFindConvolutionBackwardFilterAlgorithm(cudnnHandle_t handle, const cudnnTensorDescriptor_t xDesc,
    const cudnnTensorDescriptor_t dyDesc, const cudnnConvolutionDescriptor_t convDesc, const cudnnFilterDescriptor_t dwDesc,
    const int requestedAlgoCount, int* returnedAlgoCount, cudnnConvolutionBwdFilterAlgoPerf_t perfResults[])
{
  VGRE_LIBRARY_TURN(handle ? handle->stream : nullptr, CUDNN_STATUS_EXECUTION_FAILED_CUDART);
  VGRE_HOST_ACCESS();
    if (cudnnStatus_t e = checkShapes(xDesc, dwDesc, convDesc, dyDesc)) return vgre_dnn::done(__func__, e);
    std::vector<char> x(bytesOf(xDesc)), dy(bytesOf(dyDesc)), dw(bytesOf(dwDesc));
    return cudnnFindConvolutionBackwardFilterAlgorithmEx(handle, xDesc, x.data(), dyDesc, dy.data(), convDesc, dwDesc, dw.data(),
                                                         requestedAlgoCount, returnedAlgoCount, perfResults, nullptr, 0);
}

// ── Im2Col, filter reordering ────────────────────────────────────────────────
// The matrix A of the convolution as a product with the filter: (N * outH * outW) rows, one per
// output position, C * kH * kW columns, stored column after column, in x's type.
cudnnStatus_t cudnnIm2Col(cudnnHandle_t handle, const cudnnTensorDescriptor_t xDesc, const void* x,
    const cudnnFilterDescriptor_t wDesc, const cudnnConvolutionDescriptor_t convDesc, void* colBuffer)
{
  VGRE_DNN_CALL(cudnnIm2Col, handle, xDesc, x, wDesc, convDesc, colBuffer);
  VGRE_HOST_ARGS(x, colBuffer);
    if (!handle || !xDesc || !x || !wDesc || !convDesc || !colBuffer) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    int xd[kDnnDimMax], st[kDnnDimMax], wd[kDnnDimMax];
    if (dnnTensorShape(xDesc, xd, st) != 4 || filterShape(wDesc, wd) != 4 || convDesc->nbSpatial != 2 || vectorLength(xDesc->dtype) != 1)
        return vgre_dnn::done(__func__, CUDNN_STATUS_NOT_SUPPORTED);
    if (xd[1] != wd[1] * convDesc->groupCount) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    int out[2];
    for (int i = 0; i < 2; ++i) {
        const int reach = xd[i + 2] + 2 * convDesc->pad[i] - convDesc->dil[i] * (wd[i + 2] - 1) - 1;
        if (reach < 0) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
        out[i] = reach / convDesc->str[i] + 1;
    }
    const size_t esz = dnnTypeSize(xDesc->dtype);
    char* o = static_cast<char*>(colBuffer);
    for (int c = 0; c < xd[1]; ++c)
    for (int r = 0; r < wd[2]; ++r)
    for (int s = 0; s < wd[3]; ++s)
    for (int n = 0; n < xd[0]; ++n)
    for (int h = 0; h < out[0]; ++h)
    for (int w = 0; w < out[1]; ++w, o += esz) {
        const int ih = h * convDesc->str[0] - convDesc->pad[0] + r * convDesc->dil[0];
        const int iw = w * convDesc->str[1] - convDesc->pad[1] + s * convDesc->dil[1];
        if (ih < 0 || ih >= xd[2] || iw < 0 || iw >= xd[3]) { std::memset(o, 0, esz); continue; }
        const size_t at = static_cast<size_t>(n) * st[0] + static_cast<size_t>(c) * st[1] + static_cast<size_t>(ih) * st[2] + static_cast<size_t>(iw) * st[3];
        std::memcpy(o, static_cast<const char*>(x) + at * esz, esz);
    }
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}
// The order an int8 filter is stored in for a convolution with CUDNN_NO_REORDER is the
// library's own; this library convolves with the order the filter comes in.
cudnnStatus_t cudnnReorderFilterAndBias(cudnnHandle_t handle, const cudnnFilterDescriptor_t filterDesc, cudnnReorderType_t reorderType,
    const void* filterData, void* reorderedFilterData, int reorderBias, const void* biasData, void* reorderedBiasData)
{
  VGRE_DNN_CALL(cudnnReorderFilterAndBias, handle, filterDesc, reorderType, filterData, reorderedFilterData,
      reorderBias, biasData, reorderedBiasData);
  VGRE_HOST_ARGS(filterData, reorderedFilterData, biasData, reorderedBiasData);
    if (!handle || !filterDesc || !filterData || !reorderedFilterData || (reorderBias && (!biasData || !reorderedBiasData)) ||
        (reorderType != CUDNN_DEFAULT_REORDER && reorderType != CUDNN_NO_REORDER))
        return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    if (filterDesc->dtype != CUDNN_DATA_INT8x32) return vgre_dnn::done(__func__, CUDNN_STATUS_NOT_SUPPORTED);
    std::memmove(reorderedFilterData, filterData, bytesOf(filterDesc));
    if (reorderBias) std::memmove(reorderedBiasData, biasData, static_cast<size_t>(filterDesc->k) * sizeof(float));
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}

} // extern "C"
