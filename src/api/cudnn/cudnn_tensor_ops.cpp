// cuDNN's element-wise calls (OpTensor, AddTensor, ScaleTensor, SetTensor), reductions, layout
// conversions (TransformTensor, TransformTensorEx with padding and folding, TransformFilter) and
// the folding of a strided convolution's backward pass.
//
// Everything works on the caller's layout and type directly, in double.

#include "cudnn_internal.h"
#include "vgre/common/openmp_helper.h"

namespace {

constexpr int kMax = kDnnDimMax + 1;
// A tensor's values: its dims and strides, then the channels inside a vector element as a last dim.
struct Values {
    int nb = 0;
    int dims[kMax] = {0};
    long long str[kMax] = {0};
    cudnnDataType_t type = CUDNN_DATA_FLOAT;
    long long total() const { long long t = 1; for (int i = 0; i < nb; ++i) t *= dims[i]; return t; }
};
Values valuesOf(cudnnTensorDescriptor_t d) {
    Values v;
    int dims[kDnnDimMax], str[kDnnDimMax];
    v.nb = dnnTensorShape(d, dims, str);
    v.type = d->dtype;
    const int len = dnnVectorLength(v.type);
    for (int i = 0; i < v.nb; ++i) { v.dims[i] = dims[i]; v.str[i] = static_cast<long long>(str[i]) * len; }
    v.dims[v.nb] = len;
    v.str[v.nb++] = 1;
    return v;
}
bool valid(cudnnTensorDescriptor_t d) { return d && dnnTypeSize(d->dtype) != 0 && d->n > 0 && d->c > 0 && d->h > 0 && d->w > 0; }

// Visits [begin, end) of dims' index space in row-major order with M offsets, one per stride set.
template <int M, typename F>
void walkRange(int nb, const int* dims, const long long* const (&str)[M], long long begin, long long end, F&& fn) {
    int idx[2 * kMax] = {0};
    long long off[M] = {0};
    long long e = begin;
    for (int d = nb - 1; d >= 0; --d) {
        idx[d] = static_cast<int>(e % dims[d]);
        e /= dims[d];
        for (int m = 0; m < M; ++m) off[m] += str[m][d] * idx[d];
    }
    for (long long i = begin; i < end; ++i) {
        fn(i, off);
        for (int d = nb - 1; d >= 0; --d) {
            for (int m = 0; m < M; ++m) off[m] += str[m][d];
            if (++idx[d] < dims[d]) break;
            for (int m = 0; m < M; ++m) off[m] -= str[m][d] * dims[d];
            idx[d] = 0;
        }
    }
}
template <int M, typename F>
void walk(int nb, const int* dims, const long long* const (&str)[M], F&& fn) {
    long long total = 1;
    for (int i = 0; i < nb; ++i) total *= dims[i];
    const long long block = 4096;
    const long long blocks = (total + block - 1) / block;
    #ifdef _OPENMP
    #pragma omp parallel for if (blocks > 1)
    #endif
    for (long long b = 0; b < blocks; ++b) walkRange<M>(nb, dims, str, b * block, std::min(total, (b + 1) * block), fn);
}

// a's strides over c's index space, 0 where a has one value for a whole dim; false when they do not fit.
bool broadcast(const Values& a, const Values& c, long long (&str)[kMax]) {
    if (a.nb != c.nb) return false;
    for (int i = 0; i < c.nb; ++i) {
        if (a.dims[i] != c.dims[i] && a.dims[i] != 1) return false;
        str[i] = a.dims[i] == 1 ? 0 : a.str[i];
    }
    return true;
}
// alpha and beta: double for double tensors, float for the others.
double scalar(const void* p, cudnnDataType_t t) {
    return t == CUDNN_DATA_DOUBLE ? *static_cast<const double*>(p) : static_cast<double>(*static_cast<const float*>(p));
}
void blend(cudnnDataType_t t, void* p, long long i, double v, double beta) {
    dnnStore(t, p, i, beta != 0.0 ? v + beta * dnnLoad(t, p, i) : v);
}

// ── Transforms ───────────────────────────────────────────────────────────────
// A layout as N, C (single channels), spatial.
struct Plain {
    int nb = 0, len = 1;
    int dims[kDnnDimMax] = {0};         // C counts single channels
    long long str[kDnnDimMax] = {0};    // of whole elements
    cudnnDataType_t type = CUDNN_DATA_FLOAT;
    long long at(const int* i) const {  // the value's offset
        long long o = static_cast<long long>(i[1] / len) * str[1];
        for (int d = 0; d < nb; ++d) if (d != 1) o += static_cast<long long>(i[d]) * str[d];
        return o * len + i[1] % len;
    }
};
Plain plainOf(int nb, const int* dims, const int* str, cudnnDataType_t type) {
    Plain p;
    p.nb = nb; p.type = type; p.len = dnnVectorLength(type);
    for (int i = 0; i < nb; ++i) { p.dims[i] = dims[i]; p.str[i] = str[i]; }
    p.dims[1] *= p.len;
    return p;
}
Plain plainOf(cudnnTensorDescriptor_t d) {
    int dims[kDnnDimMax], str[kDnnDimMax];
    const int nb = dnnTensorShape(d, dims, str);
    return plainOf(nb, dims, str, d->dtype);
}
int filterDims(cudnnFilterDescriptor_t f, int* dims) {
    if (f->nbDims) { std::copy(f->dims, f->dims + f->nbDims, dims); return f->nbDims; }
    dims[0] = f->k; dims[1] = f->c; dims[2] = f->r; dims[3] = f->s;
    return 4;
}
Plain plainOf(cudnnFilterDescriptor_t f) {
    int dims[kDnnDimMax], str[kDnnDimMax], s = 1;
    const int nb = filterDims(f, dims);
    if (f->fmt == CUDNN_TENSOR_NHWC) {
        str[1] = s; s *= dims[1];
        for (int i = nb - 1; i >= 2; --i) { str[i] = s; s *= dims[i]; }
        str[0] = s;
    } else {
        for (int i = nb - 1; i >= 0; --i) { str[i] = s; s *= dims[i]; }
    }
    return plainOf(nb, dims, str, f->dtype);
}
// The transform's result dims. Folding pads, then moves each spatial dim's `fold` neighbours into
// channels (c * fold + position, the first spatial dim's position slowest); unfolding undoes
// that, then pads. A negative pad crops.
bool transformDims(const cudnnTensorTransformStruct& t, int nb, const int* in, int* out) {
    if (static_cast<int>(t.nbDims) != nb) return false;
    long long f = 1;
    for (int i = 2; i < nb; ++i) f *= t.fold[i - 2];
    const bool fold = t.direction == CUDNN_TRANSFORM_FOLD;
    long long d[kDnnDimMax];
    for (int i = 0; i < nb; ++i) d[i] = in[i];
    if (fold) {
        for (int i = 0; i < nb; ++i) d[i] += static_cast<long long>(t.padBefore[i]) + t.padAfter[i];
        d[1] *= f;
        for (int i = 2; i < nb; ++i) { if (d[i] % t.fold[i - 2]) return false; d[i] /= t.fold[i - 2]; }
    } else {
        if (d[1] % f) return false;
        d[1] /= f;
        for (int i = 2; i < nb; ++i) d[i] *= t.fold[i - 2];
        for (int i = 0; i < nb; ++i) d[i] += static_cast<long long>(t.padBefore[i]) + t.padAfter[i];
    }
    for (int i = 0; i < nb; ++i) {
        if (d[i] <= 0 || d[i] > std::numeric_limits<int>::max()) return false;
        out[i] = static_cast<int>(d[i]);
    }
    return true;
}
// dst = alpha * transform(src) + beta * dst. Channels only one side has (a vector layout's
// padding) are zeros or left out.
cudnnStatus_t transform(const cudnnTensorTransformStruct& t, const Plain& src, const void* x, const Plain& dst, void* y,
                        double alpha, double beta) {
    int want[kDnnDimMax];
    if (src.nb != dst.nb || !transformDims(t, src.nb, src.dims, want)) return CUDNN_STATUS_BAD_PARAM;
    for (int i = 0; i < src.nb; ++i) {
        const bool pads = i == 1 && std::abs(want[1] - dst.dims[1]) < std::max(src.len, dst.len);
        if (want[i] != dst.dims[i] && !pads) return CUDNN_STATUS_BAD_PARAM;
    }
    const bool fold = t.direction == CUDNN_TRANSFORM_FOLD;
    const int nb = src.nb;
    const bool copy = alpha == 1.0 && beta == 0.0 && dnnTypeSize(src.type) / src.len == dnnTypeSize(dst.type) / dst.len &&
                      (src.type == dst.type || (dnnTypeSize(src.type) / src.len == 1 && !dnnIsFloatType(src.type) &&
                       dnnVectorLength(src.type) != dnnVectorLength(dst.type) &&
                       (src.type == CUDNN_DATA_UINT8 || src.type == CUDNN_DATA_UINT8x4) == (dst.type == CUDNN_DATA_UINT8 || dst.type == CUDNN_DATA_UINT8x4)));
    const size_t esz = dnnTypeSize(src.type) / src.len;   // one value
    long long total = 1;
    for (int i = 0; i < nb; ++i) total *= dst.dims[i];
    long long f = 1;
    for (int i = 2; i < nb; ++i) f *= t.fold[i - 2];
    #ifdef _OPENMP
    #pragma omp parallel for if (total > 8192)
    #endif
    for (long long e = 0; e < total; ++e) {
        int o[kDnnDimMax] = {0}, i[kDnnDimMax] = {0};
        long long r = e;
        for (int d = nb - 1; d >= 0; --d) { o[d] = static_cast<int>(r % dst.dims[d]); r /= dst.dims[d]; }
        bool inside = true;
        if (fold) {
            long long pos = o[1] % f;
            for (int d = nb - 1; d >= 2; --d) {
                i[d] = o[d] * static_cast<int>(t.fold[d - 2]) + static_cast<int>(pos % t.fold[d - 2]);
                pos /= t.fold[d - 2];
            }
            i[0] = o[0];
            i[1] = static_cast<int>(o[1] / f);
            for (int d = 0; d < nb; ++d) { i[d] -= t.padBefore[d]; inside = inside && i[d] >= 0 && i[d] < src.dims[d]; }
        } else {
            long long pos = 0;
            i[0] = o[0] - t.padBefore[0];
            i[1] = o[1] - t.padBefore[1];
            inside = i[0] >= 0 && i[1] >= 0;
            for (int d = 2; d < nb; ++d) {
                const int v = o[d] - t.padBefore[d], k = static_cast<int>(t.fold[d - 2]);
                if (v < 0) { inside = false; break; }
                i[d] = v / k;
                pos = pos * k + v % k;
            }
            if (inside) {
                i[1] = static_cast<int>(i[1] * f + pos);
                for (int d = 0; d < nb; ++d) inside = inside && i[d] < src.dims[d];
            }
        }
        const long long to = dst.at(o);
        if (copy) {   // the bits themselves (NaN payloads, 64-bit integers)
            char* q = static_cast<char*>(y) + to * static_cast<long long>(esz);
            if (inside) std::memcpy(q, static_cast<const char*>(x) + src.at(i) * static_cast<long long>(esz), esz);
            else std::memset(q, 0, esz);
        } else {
            blend(dst.type, y, to, inside ? alpha * dnnLoad(src.type, x, src.at(i)) : 0.0, beta);
        }
    }
    return CUDNN_STATUS_SUCCESS;
}

}  // namespace

extern "C" {

// ── Element-wise ─────────────────────────────────────────────────────────────
// C = op(alpha1 * A, alpha2 * B) + beta * C. A and B have C's dims, or 1 where they are repeated;
// the unary ops (SQRT, NOT) take A alone.
cudnnStatus_t cudnnOpTensor(cudnnHandle_t handle, const cudnnOpTensorDescriptor_t opTensorDesc, const void* alpha1,
    const cudnnTensorDescriptor_t aDesc, const void* A, const void* alpha2, const cudnnTensorDescriptor_t bDesc, const void* B,
    const void* beta, const cudnnTensorDescriptor_t cDesc, void* C)
{
  VGRE_DNN_CALL(cudnnOpTensor, handle, opTensorDesc, vgre::api::scalar(alpha1, vgre_dnn::scaleBytes(aDesc)), aDesc,
      A, vgre::api::scalar(alpha2, vgre_dnn::scaleBytes(bDesc)), bDesc, B, vgre::api::scalar(beta,
      vgre_dnn::scaleBytes(cDesc)), cDesc, C);
  VGRE_HOST_ARGS(alpha1, A, alpha2, B, beta, C);
    if (!handle || !opTensorDesc || !alpha1 || !beta || !valid(aDesc) || !A || !valid(cDesc) || !C) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    const cudnnOpTensorOp_t op = opTensorDesc->op;
    const bool unary = op == CUDNN_OP_TENSOR_SQRT || op == CUDNN_OP_TENSOR_NOT;
    if (!unary && (!alpha2 || !valid(bDesc) || !B)) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    const Values a = valuesOf(aDesc), c = valuesOf(cDesc), b = unary ? a : valuesOf(bDesc);
    long long as[kMax], bs[kMax];
    if (!broadcast(a, c, as) || !broadcast(b, c, bs)) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    const double a1 = scalar(alpha1, a.type), a2 = unary ? 0.0 : scalar(alpha2, b.type), be = scalar(beta, c.type);
    const bool nan = opTensorDesc->nanOpt == CUDNN_PROPAGATE_NAN;
    walk<3>(c.nb, c.dims, {as, bs, c.str}, [&](long long, const long long* o) {
        const double x = a1 * dnnLoad(a.type, A, o[0]), y = unary ? 0.0 : a2 * dnnLoad(b.type, B, o[1]);
        double r = 0.0;
        switch (op) {
        case CUDNN_OP_TENSOR_ADD: r = x + y; break;
        case CUDNN_OP_TENSOR_MUL: r = x * y; break;
        case CUDNN_OP_TENSOR_MIN: r = nan && (std::isnan(x) || std::isnan(y)) ? std::numeric_limits<double>::quiet_NaN() : std::fmin(x, y); break;
        case CUDNN_OP_TENSOR_MAX: r = nan && (std::isnan(x) || std::isnan(y)) ? std::numeric_limits<double>::quiet_NaN() : std::fmax(x, y); break;
        case CUDNN_OP_TENSOR_SQRT: r = std::sqrt(x); break;
        case CUDNN_OP_TENSOR_NOT: r = x == 0.0 ? 1.0 : 0.0; break;
        }
        blend(c.type, C, o[2], r, be);
    });
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}

// C = alpha * A + beta * C, A's dims C's or 1
cudnnStatus_t cudnnAddTensor(cudnnHandle_t handle, const void* alpha, const cudnnTensorDescriptor_t aDesc, const void* A,
    const void* beta, const cudnnTensorDescriptor_t cDesc, void* C)
{
  VGRE_DNN_CALL(cudnnAddTensor, handle, vgre::api::scalar(alpha, vgre_dnn::scaleBytes(aDesc)), aDesc, A,
      vgre::api::scalar(beta, vgre_dnn::scaleBytes(cDesc)), cDesc, C);
  VGRE_HOST_ARGS(alpha, A, beta, C);
    if (!handle || !alpha || !beta || !valid(aDesc) || !A || !valid(cDesc) || !C) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    const Values a = valuesOf(aDesc), c = valuesOf(cDesc);
    long long as[kMax];
    if (!broadcast(a, c, as)) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    const double al = scalar(alpha, a.type), be = scalar(beta, c.type);
    walk<2>(c.nb, c.dims, {as, c.str}, [&](long long, const long long* o) { blend(c.type, C, o[1], al * dnnLoad(a.type, A, o[0]), be); });
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}

cudnnStatus_t cudnnScaleTensor(cudnnHandle_t handle, const cudnnTensorDescriptor_t yDesc, void* y, const void* alpha)
{
  VGRE_DNN_CALL(cudnnScaleTensor, handle, yDesc, y, vgre::api::scalar(alpha, vgre_dnn::scaleBytes(yDesc)));
  VGRE_HOST_ARGS(y, alpha);
    if (!handle || !valid(yDesc) || !y || !alpha) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    const Values t = valuesOf(yDesc);
    const double a = scalar(alpha, t.type);
    walk<1>(t.nb, t.dims, {t.str}, [&](long long, const long long* o) { dnnStore(t.type, y, o[0], a * dnnLoad(t.type, y, o[0])); });
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}

// valuePtr: a value of y's type (a float for half and bfloat16 tensors).
cudnnStatus_t cudnnSetTensor(cudnnHandle_t handle, const cudnnTensorDescriptor_t yDesc, void* y, const void* valuePtr)
{
  VGRE_DNN_CALL(cudnnSetTensor, handle, yDesc, y, valuePtr);
  VGRE_HOST_ARGS(y, valuePtr);
    if (!handle || !valid(yDesc) || !y || !valuePtr) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    const Values t = valuesOf(yDesc);
    const size_t esz = dnnTypeSize(t.type) / dnnVectorLength(t.type);
    char v[8] = {0};
    if (t.type == CUDNN_DATA_HALF || t.type == CUDNN_DATA_BFLOAT16) dnnStore(t.type, v, 0, *static_cast<const float*>(valuePtr));
    else std::memcpy(v, valuePtr, esz);
    walk<1>(t.nb, t.dims, {t.str}, [&](long long, const long long* o) { std::memcpy(static_cast<char*>(y) + o[0] * static_cast<long long>(esz), v, esz); });
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}

// ── Reductions ───────────────────────────────────────────────────────────────
cudnnStatus_t cudnnGetReductionWorkspaceSize(cudnnHandle_t handle, const cudnnReduceTensorDescriptor_t reduceTensorDesc,
    const cudnnTensorDescriptor_t aDesc, const cudnnTensorDescriptor_t cDesc, size_t* sizeInBytes)
{
  VGRE_HOST_ARGS(sizeInBytes);
    if (!handle || !reduceTensorDesc || !aDesc || !cDesc || !sizeInBytes) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    *sizeInBytes = 0;   // none is needed
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}
// Bytes of one index.
static size_t indexSize(const cudnnReduceTensorDescriptor_t d) {
    switch (d->indicesType) {
    case CUDNN_64BIT_INDICES: return 8;
    case CUDNN_16BIT_INDICES: return 2;
    case CUDNN_8BIT_INDICES: return 1;
    default: return 4;
    }
}
static bool hasIndices(const cudnnReduceTensorDescriptor_t d) {
    return d->indices == CUDNN_REDUCE_TENSOR_FLATTENED_INDICES &&
           (d->op == CUDNN_REDUCE_TENSOR_MIN || d->op == CUDNN_REDUCE_TENSOR_MAX || d->op == CUDNN_REDUCE_TENSOR_AMAX);
}
cudnnStatus_t cudnnGetReductionIndicesSize(cudnnHandle_t handle, const cudnnReduceTensorDescriptor_t reduceTensorDesc,
    const cudnnTensorDescriptor_t aDesc, const cudnnTensorDescriptor_t cDesc, size_t* sizeInBytes)
{
  VGRE_HOST_ARGS(sizeInBytes);
    if (!handle || !reduceTensorDesc || !aDesc || !valid(cDesc) || !sizeInBytes) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    *sizeInBytes = 0;
    if (!hasIndices(reduceTensorDesc)) return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
    size_t bytes = 0;   // an index per element of C, where that element is
    if (cudnnStatus_t e = cudnnGetTensorSizeInBytes(cDesc, &bytes)) return vgre_dnn::done(__func__, e);
    *sizeInBytes = bytes / dnnTypeSize(cDesc->dtype) * indexSize(reduceTensorDesc);
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}

// C = alpha * reduce(A) + beta * C over the dims where C has 1. The index of an extreme is its first
// position within the reduced dims, row-major. NaNs: with CUDNN_PROPAGATE_NAN the first one is
// the extreme, otherwise MIN, MAX and AMAX skip them.
cudnnStatus_t cudnnReduceTensor(cudnnHandle_t handle, const cudnnReduceTensorDescriptor_t reduceTensorDesc, void* indices,
    size_t indicesSizeInBytes, void* workspace, size_t workspaceSizeInBytes, const void* alpha,
    const cudnnTensorDescriptor_t aDesc, const void* A, const void* beta, const cudnnTensorDescriptor_t cDesc, void* C)
{
  VGRE_DNN_CALL(cudnnReduceTensor, handle, reduceTensorDesc, indices, indicesSizeInBytes, workspace,
      workspaceSizeInBytes, vgre::api::scalar(alpha, vgre_dnn::scaleBytes(aDesc)), aDesc, A, vgre::api::scalar(beta,
      vgre_dnn::scaleBytes(cDesc)), cDesc, C);
  VGRE_HOST_ARGS(indices, workspace, alpha, A, beta, C);
    if (!handle || !reduceTensorDesc || !alpha || !beta || !valid(aDesc) || !A || !valid(cDesc) || !C) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    const Values a = valuesOf(aDesc), c = valuesOf(cDesc);
    if (dnnVectorLength(a.type) != 1 || dnnVectorLength(c.type) != 1) return vgre_dnn::done(__func__, CUDNN_STATUS_NOT_SUPPORTED);
    if (a.nb != c.nb) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    const cudnnReduceTensorOp_t op = reduceTensorDesc->op;
    const bool where = hasIndices(reduceTensorDesc);
    const size_t isz = indexSize(reduceTensorDesc);
    if (where) {
        size_t need = 0;
        cudnnGetReductionIndicesSize(handle, reduceTensorDesc, aDesc, cDesc, &need);
        if (!indices || indicesSizeInBytes < need) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    }
    int rd[kMax];
    long long rs[kMax], as[kMax], count = 1;
    int nr = 0;
    for (int i = 0; i < a.nb; ++i) {
        if (c.dims[i] != a.dims[i] && c.dims[i] != 1) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
        as[i] = a.str[i];
        if (c.dims[i] != a.dims[i]) { rd[nr] = a.dims[i]; rs[nr++] = a.str[i]; count *= a.dims[i]; }
    }
    if (where && isz < 8 && (count - 1) >> (8 * isz - 1)) return vgre_dnn::done(__func__, CUDNN_STATUS_NOT_SUPPORTED);   // an index would not fit
    const double al = scalar(alpha, a.type), be = scalar(beta, c.type);
    const bool nan = reduceTensorDesc->nanOpt == CUDNN_PROPAGATE_NAN;
    const long long cells = c.total();
    #ifdef _OPENMP
    #pragma omp parallel for if (cells > 1 && cells * count > 8192)
    #endif
    for (long long cell = 0; cell < cells; ++cell) {
        walkRange<2>(c.nb, c.dims, {as, c.str}, cell, cell + 1, [&](long long, const long long* o) {
            double r = op == CUDNN_REDUCE_TENSOR_MUL || op == CUDNN_REDUCE_TENSOR_MUL_NO_ZEROS ? 1.0 : 0.0;
            long long best = -1;
            walkRange<1>(nr, rd, {rs}, 0, count, [&](long long i, const long long* q) {
                const double v = dnnLoad(a.type, A, o[0] + q[0]);
                switch (op) {
                case CUDNN_REDUCE_TENSOR_ADD: case CUDNN_REDUCE_TENSOR_AVG: r += v; break;
                case CUDNN_REDUCE_TENSOR_MUL: r *= v; break;
                case CUDNN_REDUCE_TENSOR_MUL_NO_ZEROS: if (v != 0.0) r *= v; break;
                case CUDNN_REDUCE_TENSOR_NORM1: r += std::fabs(v); break;
                case CUDNN_REDUCE_TENSOR_NORM2: r += v * v; break;
                default: {
                    const double u = op == CUDNN_REDUCE_TENSOR_AMAX ? std::fabs(v) : v;
                    if (std::isnan(r) && best >= 0) break;
                    if (std::isnan(u) ? nan : best < 0 || (op == CUDNN_REDUCE_TENSOR_MIN ? u < r : u > r)) { r = u; best = i; }
                }
                }
            });
            if (op == CUDNN_REDUCE_TENSOR_AVG) r /= static_cast<double>(count);
            if (op == CUDNN_REDUCE_TENSOR_NORM2) r = std::sqrt(r);
            const bool extreme = op == CUDNN_REDUCE_TENSOR_MIN || op == CUDNN_REDUCE_TENSOR_MAX || op == CUDNN_REDUCE_TENSOR_AMAX;
            if (extreme && best < 0) { r = std::numeric_limits<double>::quiet_NaN(); best = 0; }   // nothing but NaNs
            blend(c.type, C, o[1], al * r, be);
            if (!where) return;
            switch (isz) {
            case 1: static_cast<int8_t*>(indices)[o[1]] = static_cast<int8_t>(best); break;
            case 2: static_cast<int16_t*>(indices)[o[1]] = static_cast<int16_t>(best); break;
            case 4: static_cast<int32_t*>(indices)[o[1]] = static_cast<int32_t>(best); break;
            default: static_cast<int64_t*>(indices)[o[1]] = best;
            }
        });
    }
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}

// ── Layout conversions ───────────────────────────────────────────────────────
cudnnStatus_t cudnnTransformTensor(cudnnHandle_t handle, const void* alpha, const cudnnTensorDescriptor_t xDesc, const void* x,
    const void* beta, const cudnnTensorDescriptor_t yDesc, void* y)
{
  VGRE_DNN_CALL(cudnnTransformTensor, handle, vgre::api::scalar(alpha, vgre_dnn::scaleBytes(xDesc)), xDesc, x,
      vgre::api::scalar(beta, vgre_dnn::scaleBytes(yDesc)), yDesc, y);
  VGRE_HOST_ARGS(alpha, x, beta, y);
    if (!handle || !alpha || !beta || !valid(xDesc) || !x || !valid(yDesc) || !y) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    const Plain s = plainOf(xDesc), d = plainOf(yDesc);
    cudnnTensorTransformStruct t;
    t.nbDims = static_cast<unsigned>(s.nb);
    return vgre_dnn::done(__func__, transform(t, s, x, d, y, scalar(alpha, s.type), scalar(beta, d.type)));
}
cudnnStatus_t cudnnInitTransformDest(const cudnnTensorTransformDescriptor_t transformDesc, const cudnnTensorDescriptor_t srcDesc,
    cudnnTensorDescriptor_t destDesc, size_t* destSizeInBytes)
{
  VGRE_HOST_ACCESS();
    if (!transformDesc || !valid(srcDesc) || !destDesc) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    const Plain s = plainOf(srcDesc);
    int dims[kDnnDimMax];
    if (!transformDims(*transformDesc, s.nb, s.dims, dims)) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    cudnnDataType_t type = srcDesc->dtype;
    if (transformDesc->destFormat == CUDNN_TENSOR_NCHW_VECT_C) {
        if (type == CUDNN_DATA_INT8) type = CUDNN_DATA_INT8x4;
        if (type == CUDNN_DATA_UINT8) type = CUDNN_DATA_UINT8x4;
        const int len = dnnVectorLength(type);
        if (len == 1) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
        dims[1] = (dims[1] + len - 1) / len;
    } else if (dnnVectorLength(type) != 1) {
        type = type == CUDNN_DATA_UINT8x4 ? CUDNN_DATA_UINT8 : CUDNN_DATA_INT8;
    }
    if (cudnnStatus_t e = dnnSetTensor(destDesc, type, transformDesc->destFormat, s.nb, dims, nullptr)) return vgre_dnn::done(__func__, e);
    return vgre_dnn::done(__func__, destSizeInBytes ? cudnnGetTensorSizeInBytes(destDesc, destSizeInBytes) : CUDNN_STATUS_SUCCESS);
}
cudnnStatus_t cudnnTransformTensorEx(cudnnHandle_t handle, const cudnnTensorTransformDescriptor_t transDesc, const void* alpha,
    const cudnnTensorDescriptor_t srcDesc, const void* srcData, const void* beta, const cudnnTensorDescriptor_t destDesc,
    void* destData)
{
  VGRE_DNN_CALL(cudnnTransformTensorEx, handle, transDesc, vgre::api::scalar(alpha, vgre_dnn::scaleBytes(srcDesc)),
      srcDesc, srcData, vgre::api::scalar(beta, vgre_dnn::scaleBytes(destDesc)), destDesc, destData);
  VGRE_HOST_ARGS(alpha, srcData, beta, destData);
    if (!handle || !transDesc || !alpha || !beta || !valid(srcDesc) || !srcData || !valid(destDesc) || !destData)
        return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    const Plain s = plainOf(srcDesc), d = plainOf(destDesc);
    return vgre_dnn::done(__func__, transform(*transDesc, s, srcData, d, destData, scalar(alpha, s.type), scalar(beta, d.type)));
}
cudnnStatus_t cudnnTransformFilter(cudnnHandle_t handle, const cudnnTensorTransformDescriptor_t transDesc, const void* alpha,
    const cudnnFilterDescriptor_t srcDesc, const void* srcData, const void* beta, const cudnnFilterDescriptor_t destDesc,
    void* destData)
{
  VGRE_DNN_CALL(cudnnTransformFilter, handle, transDesc, vgre::api::scalar(alpha, sizeof(float)), srcDesc, srcData,
      vgre::api::scalar(beta, sizeof(float)), destDesc, destData);
  VGRE_HOST_ARGS(alpha, srcData, beta, destData);
    if (!handle || !transDesc || !alpha || !beta || !srcDesc || !srcData || !destDesc || !destData ||
        dnnTypeSize(srcDesc->dtype) == 0 || dnnTypeSize(destDesc->dtype) == 0)
        return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    const Plain s = plainOf(srcDesc), d = plainOf(destDesc);
    return vgre_dnn::done(__func__, transform(*transDesc, s, srcData, d, destData, scalar(alpha, s.type), scalar(beta, d.type)));
}

// ── Folding a strided backward-data convolution ──────────────────────────────
// A convolution of stride s over a dim reads input j = o * s - p + t at output o and tap t. With the
// input moved by p mod s and split as j = s * a + b, and the tap as t = s * u + b, that is
// a = o - p / s + u for each b: a convolution of stride 1 and padding p / s whose input and
// filter hold the s positions b as channels. The filter is padded behind to a multiple of s, the
// input too (further when the last output needs it), and dy behind when the folded
// convolution has more outputs than the original.
cudnnStatus_t cudnnGetFoldedConvBackwardDataDescriptors(const cudnnHandle_t handle, const cudnnFilterDescriptor_t filterDesc,
    const cudnnTensorDescriptor_t diffDesc, const cudnnConvolutionDescriptor_t convDesc, const cudnnTensorDescriptor_t gradDesc,
    const cudnnTensorFormat_t transformFormat, cudnnFilterDescriptor_t foldedFilterDesc, cudnnTensorDescriptor_t paddedDiffDesc,
    cudnnConvolutionDescriptor_t foldedConvDesc, cudnnTensorDescriptor_t foldedGradDesc,
    cudnnTensorTransformDescriptor_t filterFoldTransDesc, cudnnTensorTransformDescriptor_t diffPadTransDesc,
    cudnnTensorTransformDescriptor_t gradFoldTransDesc, cudnnTensorTransformDescriptor_t gradUnfoldTransDesc)
{
  VGRE_HOST_ACCESS();
    if (!handle || !filterDesc || !valid(diffDesc) || !convDesc || !valid(gradDesc) || !foldedFilterDesc || !paddedDiffDesc ||
        !foldedConvDesc || !foldedGradDesc || !filterFoldTransDesc || !diffPadTransDesc || !gradFoldTransDesc || !gradUnfoldTransDesc)
        return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    if (transformFormat != CUDNN_TENSOR_NCHW && transformFormat != CUDNN_TENSOR_NHWC) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    const int ns = convDesc->nbSpatial, nb = ns + 2;
    const Plain w = plainOf(filterDesc), dy = plainOf(diffDesc), dx = plainOf(gradDesc);
    if (w.nb != nb || dy.nb != nb || dx.nb != nb) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    // a CUDNN_CONVOLUTION reverses the taps u but not the positions b, which are channels by then
    if (convDesc->groupCount != 1 || !dnnIsFloatType(gradDesc->dtype) || convDesc->mode != CUDNN_CROSS_CORRELATION)
        return vgre_dnn::done(__func__, CUDNN_STATUS_NOT_SUPPORTED);
    int32_t none[CUDNN_DIM_MAX] = {0}, gradBefore[CUDNN_DIM_MAX] = {0}, gradAfter[CUDNN_DIM_MAX] = {0}, cropBefore[CUDNN_DIM_MAX] = {0},
            cropAfter[CUDNN_DIM_MAX] = {0}, tapPad[CUDNN_DIM_MAX] = {0}, diffAfter[CUDNN_DIM_MAX] = {0};
    uint32_t fold[CUDNN_DIM_MAX] = {0};
    int pad[CUDNN_DIM_MAX], one[CUDNN_DIM_MAX];
    for (int i = 0; i < ns; ++i) {
        const int d = i + 2, s = convDesc->str[i], p = convDesc->pad[i], k = w.dims[d], X = dx.dims[d], Y = dy.dims[d];
        if (convDesc->dil[i] != 1) return vgre_dnn::done(__func__, CUDNN_STATUS_NOT_SUPPORTED);
        if (X + 2 * p < k || Y != (X + 2 * p - k) / s + 1) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
        const int before = p % s, q = p / s, K = (k + s - 1) / s;
        const int cells = std::max((X + before + s - 1) / s, Y + K - 1 - 2 * q);
        fold[i] = static_cast<uint32_t>(s);
        pad[i] = q;
        one[i] = 1;
        gradBefore[d] = before;
        gradAfter[d] = cells * s - X - before;
        cropBefore[d] = -before;
        cropAfter[d] = -gradAfter[d];
        tapPad[d] = K * s - k;
        diffAfter[d] = cells + 2 * q - K + 1 - Y;
    }
    const uint32_t un = static_cast<uint32_t>(nb);
    cudnnStatus_t e = cudnnSetTensorTransformDescriptor(filterFoldTransDesc, un, transformFormat, none, tapPad, fold, CUDNN_TRANSFORM_FOLD);
    if (!e) e = cudnnSetTensorTransformDescriptor(diffPadTransDesc, un, transformFormat, none, diffAfter, nullptr, CUDNN_TRANSFORM_FOLD);
    if (!e) e = cudnnSetTensorTransformDescriptor(gradFoldTransDesc, un, transformFormat, gradBefore, gradAfter, fold, CUDNN_TRANSFORM_FOLD);
    if (!e) e = cudnnSetTensorTransformDescriptor(gradUnfoldTransDesc, un, gradDesc->fmt, cropBefore, cropAfter, fold, CUDNN_TRANSFORM_UNFOLD);
    if (!e) e = cudnnInitTransformDest(diffPadTransDesc, diffDesc, paddedDiffDesc, nullptr);
    if (!e) e = cudnnInitTransformDest(gradFoldTransDesc, gradDesc, foldedGradDesc, nullptr);
    int fdims[kDnnDimMax];
    if (!e && !transformDims(*filterFoldTransDesc, nb, w.dims, fdims)) e = CUDNN_STATUS_BAD_PARAM;
    if (!e) e = cudnnSetFilterNdDescriptor(foldedFilterDesc, filterDesc->dtype, transformFormat, nb, fdims);
    if (!e) e = cudnnSetConvolutionNdDescriptor(foldedConvDesc, ns, pad, one, one, convDesc->mode, convDesc->computeType);
    if (!e) e = cudnnSetConvolutionMathType(foldedConvDesc, convDesc->mathType);
    return vgre_dnn::done(__func__, e);
}

} // extern "C"
