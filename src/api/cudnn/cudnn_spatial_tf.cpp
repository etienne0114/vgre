// cuDNN spatial transformer (Jaderberg et al. 2015), 2-d.
//
// Grid generator: grid[n, h, w] = theta[n] (2x3) * (x, y, 1), with x and y the output position
// in [-1, 1], the corner pixels' centres at the ends.
// Sampler: y[n, c, h, w] = x[n, c] at the grid's position, bilinear; pixels outside x are 0.
// Both are differentiated: dtheta from dgrid, dx and dgrid from dy.
// theta and the grid are packed, (N, 2, 3) and (N, H, W, 2), in the descriptor's type.

#include "cudnn_internal.h"
#include "vgre/common/openmp_helper.h"

namespace {

bool isFloat(cudnnDataType_t t) {
    return t == CUDNN_DATA_FLOAT || t == CUDNN_DATA_DOUBLE || t == CUDNN_DATA_HALF || t == CUDNN_DATA_BFLOAT16;
}
double scalar(const void* p, cudnnDataType_t t) {
    return t == CUDNN_DATA_DOUBLE ? *static_cast<const double*>(p) : static_cast<double>(*static_cast<const float*>(p));
}
double position(int i, int n) { return n > 1 ? 2.0 * i / (n - 1) - 1.0 : 0.0; }

// A 4-d tensor's values.
struct Image {
    int n, c, h, w, str[kDnnDimMax];
    cudnnDataType_t type;
    bool ok;
    explicit Image(cudnnTensorDescriptor_t d) {
        int dims[kDnnDimMax];
        ok = d && dnnTensorShape(d, dims, str) == 4 && isFloat(d->dtype);
        if (!ok) return;
        n = dims[0]; c = dims[1]; h = dims[2]; w = dims[3];
        type = d->dtype;
    }
    long long at(int in, int ic, int ih, int iw) const {
        return static_cast<long long>(in) * str[0] + static_cast<long long>(ic) * str[1] + static_cast<long long>(ih) * str[2] + static_cast<long long>(iw) * str[3];
    }
};
// The four pixels around a grid position: index (-1: outside), weight, and the weight's
// derivative by the grid's x and y.
struct Corner { int h, w; double v, dx, dy; };
void corners(const Image& x, double gx, double gy, Corner (&c)[4]) {
    const double sx = 0.5 * (x.w - 1), sy = 0.5 * (x.h - 1), px = (gx + 1.0) * sx, py = (gy + 1.0) * sy;
    const double fx = std::floor(px), fy = std::floor(py), wx = px - fx, wy = py - fy;
    for (int i = 0; i < 4; ++i) {
        const double h = fy + (i >> 1), w = fx + (i & 1);
        const double vx = i & 1 ? wx : 1.0 - wx, vy = i >> 1 ? wy : 1.0 - wy;
        const bool in = h >= 0 && h < x.h && w >= 0 && w < x.w;   // false for a NaN too
        c[i] = {in ? static_cast<int>(h) : -1, in ? static_cast<int>(w) : -1, vx * vy, (i & 1 ? sx : -sx) * vy, (i >> 1 ? sy : -sy) * vx};
    }
}

}  // namespace

extern "C" {

cudnnStatus_t cudnnCreateSpatialTransformerDescriptor(cudnnSpatialTransformerDescriptor_t* stDesc)
{
  VGRE_HOST_ACCESS();
    if (!stDesc) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    *stDesc = new cudnnSpatialTransformerStruct;
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}
cudnnStatus_t cudnnDestroySpatialTransformerDescriptor(cudnnSpatialTransformerDescriptor_t stDesc)
{
  VGRE_HOST_ACCESS();
    delete stDesc;
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}
// dimA: the output's N, C, H, W
cudnnStatus_t cudnnSetSpatialTransformerNdDescriptor(cudnnSpatialTransformerDescriptor_t stDesc, cudnnSamplerType_t samplerType,
    cudnnDataType_t dataType, const int nbDims, const int dimA[])
{
  VGRE_HOST_ARGS(dimA);
    if (!stDesc || !dimA || samplerType != CUDNN_SAMPLER_BILINEAR || !isFloat(dataType)) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    if (nbDims != 4) return vgre_dnn::done(__func__, nbDims == 5 ? CUDNN_STATUS_NOT_SUPPORTED : CUDNN_STATUS_BAD_PARAM);   // 2-d transformations only
    for (int i = 0; i < 4; ++i) if (dimA[i] <= 0) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    stDesc->sampler = samplerType;
    stDesc->dtype = dataType;
    stDesc->n = dimA[0]; stDesc->h = dimA[2]; stDesc->w = dimA[3];
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}

cudnnStatus_t cudnnSpatialTfGridGeneratorForward(cudnnHandle_t handle, const cudnnSpatialTransformerDescriptor_t stDesc,
    const void* theta, void* grid)
{
  VGRE_DNN_CALL(cudnnSpatialTfGridGeneratorForward, handle, stDesc, theta, grid);
  VGRE_HOST_ARGS(theta, grid);
    if (!handle || !stDesc || stDesc->n == 0 || !theta || !grid) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    const cudnnDataType_t t = stDesc->dtype;
    long long o = 0;
    for (int n = 0; n < stDesc->n; ++n) {
        double m[6];
        for (int i = 0; i < 6; ++i) m[i] = dnnLoad(t, theta, n * 6LL + i);
        for (int h = 0; h < stDesc->h; ++h)
        for (int w = 0; w < stDesc->w; ++w, o += 2) {
            const double x = position(w, stDesc->w), y = position(h, stDesc->h);
            dnnStore(t, grid, o, m[0] * x + m[1] * y + m[2]);
            dnnStore(t, grid, o + 1, m[3] * x + m[4] * y + m[5]);
        }
    }
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}
cudnnStatus_t cudnnSpatialTfGridGeneratorBackward(cudnnHandle_t handle, const cudnnSpatialTransformerDescriptor_t stDesc,
    const void* dgrid, void* dtheta)
{
  VGRE_DNN_CALL(cudnnSpatialTfGridGeneratorBackward, handle, stDesc, dgrid, dtheta);
  VGRE_HOST_ARGS(dgrid, dtheta);
    if (!handle || !stDesc || stDesc->n == 0 || !dgrid || !dtheta) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    const cudnnDataType_t t = stDesc->dtype;
    long long o = 0;
    for (int n = 0; n < stDesc->n; ++n) {
        double m[6] = {0};
        for (int h = 0; h < stDesc->h; ++h)
        for (int w = 0; w < stDesc->w; ++w, o += 2) {
            const double x = position(w, stDesc->w), y = position(h, stDesc->h);
            for (int r = 0; r < 2; ++r) {
                const double g = dnnLoad(t, dgrid, o + r);
                m[3 * r] += g * x;
                m[3 * r + 1] += g * y;
                m[3 * r + 2] += g;
            }
        }
        for (int i = 0; i < 6; ++i) dnnStore(t, dtheta, n * 6LL + i, m[i]);
    }
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}

cudnnStatus_t cudnnSpatialTfSamplerForward(cudnnHandle_t handle, cudnnSpatialTransformerDescriptor_t stDesc, const void* alpha,
    const cudnnTensorDescriptor_t xDesc, const void* x, const void* grid, const void* beta, cudnnTensorDescriptor_t yDesc, void* y)
{
  VGRE_DNN_CALL(cudnnSpatialTfSamplerForward, handle, stDesc, vgre::api::scalar(alpha, sizeof(float)), xDesc, x,
      grid, vgre::api::scalar(beta, sizeof(float)), yDesc, y);
  VGRE_HOST_ARGS(alpha, x, grid, beta, y);
    if (!handle || !stDesc || !alpha || !beta || !xDesc || !x || !grid || !yDesc || !y) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    const Image in(xDesc), out(yDesc);
    if (!in.ok || !out.ok) return vgre_dnn::done(__func__, CUDNN_STATUS_NOT_SUPPORTED);
    if (out.n != stDesc->n || out.h != stDesc->h || out.w != stDesc->w || in.n != out.n || in.c != out.c) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    const double a = scalar(alpha, in.type), b = scalar(beta, out.type);
    #ifdef _OPENMP
    #pragma omp parallel for OMP_COLLAPSE(2) if (static_cast<long long>(out.n) * out.c * out.h * out.w > 4096)
    #endif
    for (int n = 0; n < out.n; ++n)
    for (int h = 0; h < out.h; ++h)
    for (int w = 0; w < out.w; ++w) {
        const long long g = ((static_cast<long long>(n) * out.h + h) * out.w + w) * 2;
        Corner k[4];
        corners(in, dnnLoad(stDesc->dtype, grid, g), dnnLoad(stDesc->dtype, grid, g + 1), k);
        for (int c = 0; c < out.c; ++c) {
            double v = 0.0;
            for (const Corner& q : k) if (q.h >= 0) v += q.v * dnnLoad(in.type, x, in.at(n, c, q.h, q.w));
            const long long o = out.at(n, c, h, w);
            dnnStore(out.type, y, o, a * v + (b != 0.0 ? b * dnnLoad(out.type, y, o) : 0.0));
        }
    }
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}

// dx = alpha * (gradient by x) + beta * dx; dgrid = alphaDgrid * (gradient by the grid) + betaDgrid * dgrid
cudnnStatus_t cudnnSpatialTfSamplerBackward(cudnnHandle_t handle, cudnnSpatialTransformerDescriptor_t stDesc, const void* alpha,
    const cudnnTensorDescriptor_t xDesc, const void* x, const void* beta, const cudnnTensorDescriptor_t dxDesc, void* dx,
    const void* alphaDgrid, const cudnnTensorDescriptor_t dyDesc, const void* dy, const void* grid, const void* betaDgrid,
    void* dgrid)
{
  VGRE_DNN_CALL(cudnnSpatialTfSamplerBackward, handle, stDesc, vgre::api::scalar(alpha, sizeof(float)), xDesc, x,
      vgre::api::scalar(beta, sizeof(float)), dxDesc, dx, vgre::api::scalar(alphaDgrid, sizeof(float)), dyDesc, dy,
      grid, vgre::api::scalar(betaDgrid, sizeof(float)), dgrid);
  VGRE_HOST_ARGS(alpha, x, beta, dx, alphaDgrid, dy, grid, betaDgrid, dgrid);
    if (!handle || !stDesc || !alpha || !beta || !alphaDgrid || !betaDgrid || !x || !dx || !dy || !grid || !dgrid)
        return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    const Image in(xDesc), gx(dxDesc), out(dyDesc);
    if (!in.ok || !gx.ok || !out.ok) return vgre_dnn::done(__func__, CUDNN_STATUS_NOT_SUPPORTED);
    if (out.n != stDesc->n || out.h != stDesc->h || out.w != stDesc->w || in.n != out.n || in.c != out.c || gx.n != in.n ||
        gx.c != in.c || gx.h != in.h || gx.w != in.w)
        return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    const double a = scalar(alpha, gx.type), b = scalar(beta, gx.type), ag = scalar(alphaDgrid, stDesc->dtype), bg = scalar(betaDgrid, stDesc->dtype);
    const size_t plane = static_cast<size_t>(in.c) * in.h * in.w;
    #ifdef _OPENMP
    #pragma omp parallel for if (out.n > 1)
    #endif
    for (int n = 0; n < out.n; ++n) {
        std::vector<double> acc(plane, 0.0);
        for (int h = 0; h < out.h; ++h)
        for (int w = 0; w < out.w; ++w) {
            const long long g = ((static_cast<long long>(n) * out.h + h) * out.w + w) * 2;
            Corner k[4];
            corners(in, dnnLoad(stDesc->dtype, grid, g), dnnLoad(stDesc->dtype, grid, g + 1), k);
            double sx = 0.0, sy = 0.0;
            for (int c = 0; c < out.c; ++c) {
                const double d = dnnLoad(out.type, dy, out.at(n, c, h, w));
                for (const Corner& q : k) {
                    if (q.h < 0) continue;
                    const double v = dnnLoad(in.type, x, in.at(n, c, q.h, q.w));
                    acc[(static_cast<size_t>(c) * in.h + q.h) * in.w + q.w] += d * q.v;
                    sx += d * v * q.dx;
                    sy += d * v * q.dy;
                }
            }
            for (int i = 0; i < 2; ++i)
                dnnStore(stDesc->dtype, dgrid, g + i, ag * (i ? sy : sx) + (bg != 0.0 ? bg * dnnLoad(stDesc->dtype, dgrid, g + i) : 0.0));
        }
        size_t e = 0;
        for (int c = 0; c < in.c; ++c)
        for (int h = 0; h < in.h; ++h)
        for (int w = 0; w < in.w; ++w, ++e) {
            const long long o = gx.at(n, c, h, w);
            dnnStore(gx.type, dx, o, a * acc[e] + (b != 0.0 ? b * dnnLoad(gx.type, dx, o) : 0.0));
        }
    }
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}

} // extern "C"
