// cuDNN tensor layouts and types: the N-d / strided descriptor calls, and every data call
// reading its tensors as their descriptors say — NHWC and other strides, half and bfloat16
// (computed in float), 1-d and 3-d convolution and pooling, CUDNN_CONVOLUTION's flipped
// filter; double refused rather than misread.
#undef NDEBUG
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "vgre/api/cudnn_shim.h"

static constexpr cudnnDataType_t F32 = CUDNN_DATA_FLOAT, F64 = CUDNN_DATA_DOUBLE, F16 = CUDNN_DATA_HALF, BF16 = CUDNN_DATA_BFLOAT16;
static constexpr cudnnTensorFormat_t NCHW = CUDNN_TENSOR_NCHW, NHWC = CUDNN_TENSOR_NHWC;

static cudnnTensorDescriptor_t tensor(cudnnDataType_t dtype, int nb, const int* dims, const int* strides = nullptr, cudnnTensorFormat_t fmt = NCHW) {
    cudnnTensorDescriptor_t d;
    assert(cudnnCreateTensorDescriptor(&d) == 0);
    if (strides) assert(cudnnSetTensorNdDescriptor(d, dtype, nb, dims, strides) == 0);
    else assert(cudnnSetTensorNdDescriptorEx(d, fmt, dtype, nb, dims) == 0);
    return d;
}
static cudnnFilterDescriptor_t filter(cudnnDataType_t dtype, cudnnTensorFormat_t fmt, int nb, const int* dims) {
    cudnnFilterDescriptor_t d;
    assert(cudnnCreateFilterDescriptor(&d) == 0);
    assert(cudnnSetFilterNdDescriptor(d, dtype, fmt, nb, dims) == 0);
    return d;
}
static uint16_t f16(float f) {   // values used are exact in half: normal, <= 10 mantissa bits
    if (f == 0.0f) return 0;
    uint32_t b;
    std::memcpy(&b, &f, 4);
    return static_cast<uint16_t>(((b >> 16) & 0x8000) | ((((b >> 23) & 0xff) - 112) << 10) | ((b >> 13) & 0x3ff));
}
static float f16f(uint16_t h) {
    if ((h & 0x7fff) == 0) return (h & 0x8000) ? -0.0f : 0.0f;
    uint32_t b = ((h & 0x8000u) << 16) | ((((h >> 10) & 0x1f) + 112u) << 23) | ((h & 0x3ffu) << 13);
    float f;
    std::memcpy(&f, &b, 4);
    return f;
}
static uint16_t bf16(float f) { uint32_t b; std::memcpy(&b, &f, 4); return static_cast<uint16_t>(b >> 16); }
static float bf16f(uint16_t h) { uint32_t b = static_cast<uint32_t>(h) << 16; float f; std::memcpy(&f, &b, 4); return f; }
// small multiples of 1/8: exact in half and bfloat16
static float val(int i) { return static_cast<float>((i * 37 + 11) % 23 - 11) / 8.0f; }

static int failures = 0;
#define CHECK(c) do { if (!(c)) { std::printf("  FAIL line %d: %s\n", __LINE__, #c); ++failures; } } while (0)

int main() {
    cudnnHandle_t h;
    cudnnCreate(&h);
    const float one = 1.0f, zero = 0.0f;

    // ── descriptors ───────────────────────────────────────────────────────────
    {
        const int dims[4] = {2, 3, 4, 5};
        auto t = tensor(F32, 4, dims, nullptr, NHWC);
        cudnnDataType_t dt;
        int n, c, hh, w, ns, cs, hs, ws;
        CHECK(cudnnGetTensor4dDescriptor(t, &dt, &n, &c, &hh, &w, &ns, &cs, &hs, &ws) == 0);
        CHECK(n == 2 && c == 3 && hh == 4 && w == 5 && ns == 60 && cs == 1 && hs == 15 && ws == 3);
        CHECK(cudnnSetTensor4dDescriptor(t, NHWC, F16, 2, 3, 4, 5) == 0);
        CHECK(cudnnGetTensor4dDescriptor(t, &dt, &n, &c, &hh, &w, &ns, &cs, &hs, &ws) == 0 && dt == F16 && cs == 1);
        size_t bytes = 0;
        CHECK(cudnnGetTensorSizeInBytes(t, &bytes) == 0 && bytes == 120 * 2);
        CHECK(cudnnSetTensor4dDescriptorEx(t, F32, 2, 3, 4, 5, 100, 20, 5, 1) == 0);   // padded batch stride
        CHECK(cudnnGetTensorSizeInBytes(t, &bytes) == 0 && bytes == (100 + 2 * 20 + 3 * 5 + 4 + 1) * 4);
        const int d5[5] = {1, 2, 3, 4, 5}, s5[5] = {120, 60, 20, 5, 1};
        CHECK(cudnnSetTensorNdDescriptor(t, F32, 5, d5, s5) == 0);
        int nb = 0, gd[8], gs[8];
        CHECK(cudnnGetTensorNdDescriptor(t, 8, &dt, &nb, gd, gs) == 0 && nb == 5 && gd[4] == 5 && gs[0] == 120);
        CHECK(cudnnGetTensor4dDescriptor(t, &dt, &n, &c, &hh, &w, &ns, &cs, &hs, &ws) != 0);   // not 4-d
        const int bad[4] = {1, 0, 2, 2};
        CHECK(cudnnSetTensorNdDescriptorEx(t, NCHW, F32, 4, bad) != 0);
        cudnnTensorDescriptor_t bn;
        cudnnCreateTensorDescriptor(&bn);
        const int x5[5] = {2, 3, 4, 5, 6};
        auto x = tensor(F16, 5, x5);
        CHECK(cudnnDeriveBNTensorDescriptor(bn, x, CUDNN_BATCHNORM_SPATIAL) == 0);
        CHECK(cudnnGetTensorNdDescriptor(bn, 8, &dt, &nb, gd, gs) == 0 && nb == 5 && gd[0] == 1 && gd[1] == 3 &&
              gd[2] == 1 && gd[4] == 1 && dt == F32);
        CHECK(cudnnDeriveBNTensorDescriptor(bn, x, CUDNN_BATCHNORM_PER_ACTIVATION) == 0);
        CHECK(cudnnGetTensorNdDescriptor(bn, 8, &dt, &nb, gd, gs) == 0 && gd[2] == 4 && gd[4] == 6 && gs[1] == 120);
        const int f5[5] = {4, 3, 2, 3, 3};
        auto f = filter(F32, NHWC, 5, f5);
        cudnnTensorFormat_t fmt;
        CHECK(cudnnGetFilterNdDescriptor(f, 8, &dt, &fmt, &nb, gd) == 0 && nb == 5 && fmt == NHWC && gd[2] == 2);
        CHECK(cudnnGetFilterSizeInBytes(f, &bytes) == 0 && bytes == 4 * 3 * 18 * 4);
        cudnnConvolutionDescriptor_t cv;
        cudnnCreateConvolutionDescriptor(&cv);
        const int pad[3] = {1, 0, 1}, str[3] = {1, 2, 1}, dil[3] = {1, 1, 2};
        CHECK(cudnnSetConvolutionNdDescriptor(cv, 3, pad, str, dil, CUDNN_CROSS_CORRELATION, F32) == 0);
        int ar, gp[3], gst[3], gdl[3];
        cudnnConvolutionMode_t mode;
        cudnnDataType_t ct;
        CHECK(cudnnGetConvolutionNdDescriptor(cv, 3, &ar, gp, gst, gdl, &mode, &ct) == 0 && ar == 3 && gst[1] == 2 &&
              gdl[2] == 2 && mode == 1);
        int out[5];
        CHECK(cudnnGetConvolutionNdForwardOutputDim(cv, x, f, 5, out) == 0);
        // D: (4 + 2 - 1 - 1)/1 + 1 = 5; H: (5 - 3)/2 + 1 = 2; W: (6 + 2 - 2*2 - 1)/1 + 1 = 4
        CHECK(out[0] == 2 && out[1] == 4 && out[2] == 5 && out[3] == 2 && out[4] == 4);
        cudnnPoolingDescriptor_t pd;
        cudnnCreatePoolingDescriptor(&pd);
        const int win[3] = {2, 2, 2}, pp[3] = {0, 1, 0}, ps[3] = {2, 2, 2};
        CHECK(cudnnSetPoolingNdDescriptor(pd, CUDNN_POOLING_MAX, CUDNN_NOT_PROPAGATE_NAN, 3, win, pp, ps) == 0);
        CHECK(cudnnGetPoolingNdForwardOutputDim(pd, x, 5, out) == 0 && out[2] == 2 && out[3] == 3 && out[4] == 3);
        std::printf("  [%s] descriptors\n", failures ? "FAIL" : "PASS");
    }

    // ── NHWC / strided float equals packed NCHW ─────────────────────────────────
    const int N = 2, C = 3, Hh = 4, W = 5, n = N * C * Hh * W;
    const int dims[4] = {N, C, Hh, W};
    std::vector<float> x(n);
    for (int i = 0; i < n; ++i) x[i] = val(i);
    auto nhwcOf = [&](const std::vector<float>& v) {
        std::vector<float> o(v.size());
        for (int a = 0; a < N; ++a) for (int c = 0; c < C; ++c) for (int y = 0; y < Hh; ++y) for (int z = 0; z < W; ++z)
            o[((a * Hh + y) * W + z) * C + c] = v[((a * C + c) * Hh + y) * W + z];
        return o;
    };
    auto xp = tensor(F32, 4, dims);
        auto xn = tensor(F32, 4, dims, nullptr, NHWC);
    {
        cudnnActivationDescriptor_t act;
        cudnnCreateActivationDescriptor(&act);
        cudnnSetActivationDescriptor(act, CUDNN_ACTIVATION_RELU, CUDNN_NOT_PROPAGATE_NAN, 0.0);
        std::vector<float> yp(n), yn(n, 99.0f);
        CHECK(cudnnActivationForward(h, act, &one, xp, x.data(), &zero, xp, yp.data()) == 0);
        std::vector<float> xs = nhwcOf(x);
        CHECK(cudnnActivationForward(h, act, &one, xn, xs.data(), &zero, xn, yn.data()) == 0);
        CHECK(yn == nhwcOf(yp));
        // softmax across channels: NHWC input, packed output
        std::vector<float> sp(n), sm(n);
        CHECK(cudnnSoftmaxForward(h, CUDNN_SOFTMAX_ACCURATE, CUDNN_SOFTMAX_MODE_CHANNEL, &one, xp, x.data(), &zero, xp, sp.data()) == 0);
        CHECK(cudnnSoftmaxForward(h, CUDNN_SOFTMAX_ACCURATE, CUDNN_SOFTMAX_MODE_CHANNEL, &one, xn, xs.data(), &zero, xp, sm.data()) == 0);
        CHECK(sm == sp);
        // TransformTensor: NCHW -> NHWC
        std::vector<float> tr(n);
        CHECK(cudnnTransformTensor(h, &one, xp, x.data(), &zero, xn, tr.data()) == 0);
        CHECK(tr == xs);
        // a padded-stride 4-d tensor (Ex): elements between rows untouched
        cudnnTensorDescriptor_t xe;
        cudnnCreateTensorDescriptor(&xe);
        cudnnSetTensor4dDescriptorEx(xe, F32, N, C, Hh, W, C * Hh * 8, Hh * 8, 8, 1);
        std::vector<float> xpad(N * C * Hh * 8, -7.0f), ype(N * C * Hh * 8, -7.0f);
        for (int r = 0; r < N * C * Hh; ++r) for (int z = 0; z < W; ++z) xpad[r * 8 + z] = x[r * W + z];
        CHECK(cudnnActivationForward(h, act, &one, xe, xpad.data(), &zero, xe, ype.data()) == 0);
        bool ok = true;
        for (int r = 0; r < N * C * Hh; ++r)
            for (int z = 0; z < 8; ++z) ok &= ype[r * 8 + z] == (z < W ? yp[r * W + z] : -7.0f);
        CHECK(ok);
        std::printf("  [%s] NHWC / strided activation, softmax, transform\n", failures ? "FAIL" : "PASS");
    }

    // ── 2-d convolution: NHWC + KRSC, CUDNN_CONVOLUTION mode, half, bfloat16 ──────
    {
        const int K = 4, R = 3, S = 3, oh = Hh, ow = W;   // pad 1
        const int fd[4] = {K, C, R, S}, yd4[4] = {N, K, oh, ow};
        std::vector<float> w(K * C * R * S);
        for (size_t i = 0; i < w.size(); ++i) w[i] = val(static_cast<int>(i) + 5) / 2.0f;
        auto wp = filter(F32, NCHW, 4, fd);
        auto yp = tensor(F32, 4, yd4);
        cudnnConvolutionDescriptor_t cv;
        cudnnCreateConvolutionDescriptor(&cv);
        cudnnSetConvolution2dDescriptor(cv, 1, 1, 1, 1, 1, 1, CUDNN_CROSS_CORRELATION, F32);
        std::vector<float> ref(N * K * oh * ow);
        CHECK(cudnnConvolutionForward(h, &one, xp, x.data(), wp, w.data(), cv, CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM, nullptr, 0, &zero, yp, ref.data()) == 0);
        // direct reference
        double worst = 0;
        for (int a = 0; a < N; ++a) for (int k = 0; k < K; ++k) for (int y = 0; y < oh; ++y) for (int z = 0; z < ow; ++z) {
            double s = 0;
            for (int c = 0; c < C; ++c) for (int r = 0; r < R; ++r) for (int q = 0; q < S; ++q) {
                const int iy = y + r - 1, iz = z + q - 1;
                if (iy >= 0 && iy < Hh && iz >= 0 && iz < W) s += x[((a * C + c) * Hh + iy) * W + iz] * w[((k * C + c) * R + r) * S + q];
            }
            worst = std::fmax(worst, std::fabs(s - ref[((a * K + k) * oh + y) * ow + z]));
        }
        CHECK(worst < 1e-4);
        // NHWC x, KRSC filter, NHWC y
        std::vector<float> wk(w.size());
        for (int k = 0; k < K; ++k) for (int c = 0; c < C; ++c) for (int r = 0; r < R; ++r) for (int q = 0; q < S; ++q)
            wk[((k * R + r) * S + q) * C + c] = w[((k * C + c) * R + r) * S + q];
        auto wn = filter(F32, NHWC, 4, fd);
        auto yn = tensor(F32, 4, yd4, nullptr, NHWC);
        std::vector<float> yv(ref.size());
        std::vector<float> xs = nhwcOf(x);
        CHECK(cudnnConvolutionForward(h, &one, xn, xs.data(), wn, wk.data(), cv, CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM, nullptr, 0, &zero, yn, yv.data()) == 0);
        bool ok = true;
        for (int a = 0; a < N; ++a) for (int k = 0; k < K; ++k) for (int y = 0; y < oh; ++y) for (int z = 0; z < ow; ++z)
            ok &= yv[((a * oh + y) * ow + z) * K + k] == ref[((a * K + k) * oh + y) * ow + z];
        CHECK(ok);
        // CUDNN_CONVOLUTION: the cross-correlation with the spatially flipped filter
        cudnnConvolutionDescriptor_t cc;
        cudnnCreateConvolutionDescriptor(&cc);
        cudnnSetConvolution2dDescriptor(cc, 1, 1, 1, 1, 1, 1, CUDNN_CONVOLUTION, F32);
        std::vector<float> wf(w.size());
        for (int k = 0; k < K; ++k) for (int c = 0; c < C; ++c) for (int r = 0; r < R; ++r) for (int q = 0; q < S; ++q)
            wf[((k * C + c) * R + r) * S + q] = w[((k * C + c) * R + (R - 1 - r)) * S + (S - 1 - q)];
        std::vector<float> yc(ref.size());
        CHECK(cudnnConvolutionForward(h, &one, xp, x.data(), wp, wf.data(), cc, CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM, nullptr, 0, &zero, yp, yc.data()) == 0);
        CHECK(yc == ref);
        // ... and its filter gradient comes back flipped
        std::vector<float> dy(ref.size()), dwx(w.size()), dwc(w.size());
        for (size_t i = 0; i < dy.size(); ++i) dy[i] = val(static_cast<int>(i) * 3);
        CHECK(cudnnConvolutionBackwardFilter(h, &one, xp, x.data(), yp, dy.data(), cv, CUDNN_CONVOLUTION_BWD_FILTER_ALGO_0, nullptr, 0, &zero, wp, dwx.data()) == 0);
        CHECK(cudnnConvolutionBackwardFilter(h, &one, xp, x.data(), yp, dy.data(), cc, CUDNN_CONVOLUTION_BWD_FILTER_ALGO_0, nullptr, 0, &zero, wp, dwc.data()) == 0);
        ok = true;
        for (int k = 0; k < K; ++k) for (int c = 0; c < C; ++c) for (int r = 0; r < R; ++r) for (int q = 0; q < S; ++q)
            ok &= dwc[((k * C + c) * R + r) * S + q] == dwx[((k * C + c) * R + (R - 1 - r)) * S + (S - 1 - q)];
        CHECK(ok);
        // half and bfloat16 tensors and filters: the float result, rounded to the type
        for (cudnnDataType_t type : {F16, BF16}) {
            auto enc = [&](float v) { return type == F16 ? f16(v) : bf16(v); };
            auto dec = [&](uint16_t v) { return type == F16 ? f16f(v) : bf16f(v); };
            std::vector<uint16_t> xh(n), wh(w.size()), yh(ref.size());
            for (int i = 0; i < n; ++i) xh[i] = enc(x[i]);
            for (size_t i = 0; i < w.size(); ++i) wh[i] = enc(w[i]);
            auto xt = tensor(type, 4, dims);
        auto wt = filter(type, NCHW, 4, fd);
        auto yt = tensor(type, 4, yd4);
            CHECK(cudnnConvolutionForward(h, &one, xt, xh.data(), wt, wh.data(), cv, CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM, nullptr, 0, &zero, yt, yh.data()) == 0);
            double err = 0;
            for (size_t i = 0; i < ref.size(); ++i)
                err = std::fmax(err, std::fabs(dec(yh[i]) - ref[i]) / (std::fabs(ref[i]) + 1.0));
            std::printf("  %s convolution: max relative error %.2e\n", type == F16 ? "half" : "bfloat16", err);
            CHECK(err < (type == F16 ? 1e-3 : 8e-3));
        }
        // double: refused, output untouched
        std::vector<double> xd(n, 1.0), wd(w.size(), 1.0), ydbl(ref.size(), 5.0);
        auto xdd = tensor(F64, 4, dims);
        auto wdd = filter(F64, NCHW, 4, fd);
        auto ydd = tensor(F64, 4, yd4);
        const double oned = 1.0, zerod = 0.0;
        CHECK(cudnnConvolutionForward(h, &oned, xdd, xd.data(), wdd, wd.data(), cv, CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM, nullptr, 0, &zerod, ydd,
                                      ydbl.data()) == CUDNN_STATUS_NOT_SUPPORTED);
        CHECK(ydbl[0] == 5.0);
        std::printf("  [%s] 2-d convolution layouts and types\n", failures ? "FAIL" : "PASS");
    }

    // ── 3-d convolution: forward against a direct sum; backward by adjointness ───
    {
        const int Ci = 2, K = 3, Dd = 4, Hd = 3, Wd = 5, T = 2, R = 2, S = 3;
        const int pad[3] = {1, 0, 1}, str[3] = {1, 1, 2}, dil[3] = {1, 2, 1};
        const int xd5[5] = {N, Ci, Dd, Hd, Wd}, fd5[5] = {K, Ci, T, R, S};
        auto x3 = tensor(F32, 5, xd5);
        auto f3 = filter(F32, NCHW, 5, fd5);
        cudnnConvolutionDescriptor_t cv;
        cudnnCreateConvolutionDescriptor(&cv);
        CHECK(cudnnSetConvolutionNdDescriptor(cv, 3, pad, str, dil, CUDNN_CROSS_CORRELATION, F32) == 0);
        int yd5[5];
        CHECK(cudnnGetConvolutionNdForwardOutputDim(cv, x3, f3, 5, yd5) == 0);
        auto y3 = tensor(F32, 5, yd5);
        const int nx = N * Ci * Dd * Hd * Wd, nw = K * Ci * T * R * S, ny = yd5[0] * yd5[1] * yd5[2] * yd5[3] * yd5[4];
        std::vector<float> xv(nx), wv(nw), yv(ny, 0.0f), dy(ny), dx(nx), dw(nw);
        for (int i = 0; i < nx; ++i) xv[i] = val(i);
        for (int i = 0; i < nw; ++i) wv[i] = val(i * 5 + 1);
        for (int i = 0; i < ny; ++i) dy[i] = val(i * 7 + 2);
        CHECK(cudnnConvolutionForward(h, &one, x3, xv.data(), f3, wv.data(), cv, CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM, nullptr, 0, &zero, y3, yv.data()) == 0);
        double worst = 0;
        for (int a = 0; a < N; ++a) for (int k = 0; k < K; ++k)
        for (int od = 0; od < yd5[2]; ++od) for (int oy = 0; oy < yd5[3]; ++oy) for (int ox = 0; ox < yd5[4]; ++ox) {
            double s = 0;
            for (int c = 0; c < Ci; ++c) for (int t = 0; t < T; ++t) for (int r = 0; r < R; ++r) for (int q = 0; q < S; ++q) {
                const int id = od * str[0] - pad[0] + t * dil[0], iy = oy * str[1] - pad[1] + r * dil[1],
                          ix = ox * str[2] - pad[2] + q * dil[2];
                if (id < 0 || id >= Dd || iy < 0 || iy >= Hd || ix < 0 || ix >= Wd) continue;
                s += xv[(((a * Ci + c) * Dd + id) * Hd + iy) * Wd + ix] * wv[(((k * Ci + c) * T + t) * R + r) * S + q];
            }
            worst = std::fmax(worst, std::fabs(s - yv[(((a * K + k) * yd5[2] + od) * yd5[3] + oy) * yd5[4] + ox]));
        }
        CHECK(worst < 1e-4);
        CHECK(cudnnConvolutionBackwardData(h, &one, f3, wv.data(), y3, dy.data(), cv, CUDNN_CONVOLUTION_BWD_DATA_ALGO_0, nullptr, 0, &zero, x3, dx.data()) == 0);
        CHECK(cudnnConvolutionBackwardFilter(h, &one, x3, xv.data(), y3, dy.data(), cv, CUDNN_CONVOLUTION_BWD_FILTER_ALGO_0, nullptr, 0, &zero, f3, dw.data()) == 0);
        double ydy = 0, xdx = 0, wdw = 0;
        for (int i = 0; i < ny; ++i) ydy += static_cast<double>(yv[i]) * dy[i];
        for (int i = 0; i < nx; ++i) xdx += static_cast<double>(xv[i]) * dx[i];
        for (int i = 0; i < nw; ++i) wdw += static_cast<double>(wv[i]) * dw[i];
        std::printf("  3-d convolution: <y,dy> %.4f  <x,dx> %.4f  <w,dw> %.4f  (forward max err %.1e)\n", ydy, xdx, wdw, worst);
        CHECK(std::fabs(ydy - xdx) < 1e-3 && std::fabs(ydy - wdw) < 1e-3 && std::fabs(ydy) > 1.0);
        // beta accumulates
        std::vector<float> y2 = yv;
        CHECK(cudnnConvolutionForward(h, &one, x3, xv.data(), f3, wv.data(), cv, CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM, nullptr, 0, &one, y3, y2.data()) == 0);
        bool ok = true;
        for (int i = 0; i < ny; ++i) ok &= std::fabs(y2[i] - 2 * yv[i]) < 1e-5f;
        CHECK(ok);
        // a 2-d convolution descriptor on 5-d tensors is refused
        cudnnConvolutionDescriptor_t c2;
        cudnnCreateConvolutionDescriptor(&c2);
        cudnnSetConvolution2dDescriptor(c2, 0, 0, 1, 1, 1, 1, CUDNN_CROSS_CORRELATION, F32);
        CHECK(cudnnConvolutionForward(h, &one, x3, xv.data(), f3, wv.data(), c2, CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM, nullptr, 0, &zero, y3, yv.data()) != 0);
        std::printf("  [%s] 3-d convolution\n", failures ? "FAIL" : "PASS");
    }

    // ── 1-d convolution on 3-d tensors ──────────────────────────────────────────
    {
        const int L = 7, K = 2, S = 3;
        const int xd3[3] = {1, 2, L}, fd3[3] = {K, 2, S}, pad[1] = {1}, str[1] = {2}, dil[1] = {1};
        auto x1 = tensor(F32, 3, xd3);
        auto f1 = filter(F32, NCHW, 3, fd3);
        cudnnConvolutionDescriptor_t cv;
        cudnnCreateConvolutionDescriptor(&cv);
        CHECK(cudnnSetConvolutionNdDescriptor(cv, 1, pad, str, dil, CUDNN_CROSS_CORRELATION, F32) == 0);
        int yd3[3];
        CHECK(cudnnGetConvolutionNdForwardOutputDim(cv, x1, f1, 3, yd3) == 0 && yd3[2] == 4);
        auto y1 = tensor(F32, 3, yd3);
        std::vector<float> xv(2 * L), wv(K * 2 * S), yv(K * 4);
        for (size_t i = 0; i < xv.size(); ++i) xv[i] = val(static_cast<int>(i));
        for (size_t i = 0; i < wv.size(); ++i) wv[i] = val(static_cast<int>(i) + 3);
        CHECK(cudnnConvolutionForward(h, &one, x1, xv.data(), f1, wv.data(), cv, CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM, nullptr, 0, &zero, y1, yv.data()) == 0);
        bool ok = true;
        for (int k = 0; k < K; ++k) for (int o = 0; o < 4; ++o) {
            float s = 0;
            for (int c = 0; c < 2; ++c) for (int q = 0; q < S; ++q) {
                const int i = o * 2 - 1 + q;
                if (i >= 0 && i < L) s += xv[c * L + i] * wv[(k * 2 + c) * S + q];
            }
            ok &= std::fabs(s - yv[k * 4 + o]) < 1e-5f;
        }
        CHECK(ok);
        std::printf("  [%s] 1-d convolution\n", failures ? "FAIL" : "PASS");
    }

    // ── 3-d pooling ─────────────────────────────────────────────────────────────
    {
        const int Dd = 4, Hd = 4, Wd = 5, Ci = 2;
        const int xd5[5] = {1, Ci, Dd, Hd, Wd}, win[3] = {2, 2, 3}, pad[3] = {0, 1, 1}, str[3] = {2, 2, 2};
        auto x3 = tensor(F32, 5, xd5);
        const int nx = Ci * Dd * Hd * Wd;
        std::vector<float> xv(nx);
        for (int i = 0; i < nx; ++i) xv[i] = val(i * 13);
        for (cudnnPoolingMode_t mode : {CUDNN_POOLING_MAX, CUDNN_POOLING_AVERAGE_COUNT_INCLUDE_PADDING, CUDNN_POOLING_AVERAGE_COUNT_EXCLUDE_PADDING}) {
            cudnnPoolingDescriptor_t pd;
            cudnnCreatePoolingDescriptor(&pd);
            CHECK(cudnnSetPoolingNdDescriptor(pd, mode, CUDNN_NOT_PROPAGATE_NAN, 3, win, pad, str) == 0);
            int yd5[5];
            CHECK(cudnnGetPoolingNdForwardOutputDim(pd, x3, 5, yd5) == 0);
            auto y3 = tensor(F32, 5, yd5);
            const int ny = Ci * yd5[2] * yd5[3] * yd5[4];
            std::vector<float> yv(ny), dy(ny), dx(nx);
            CHECK(cudnnPoolingForward(h, pd, &one, x3, xv.data(), &zero, y3, yv.data()) == 0);
            bool ok = true;
            for (int c = 0; c < Ci; ++c)
            for (int od = 0; od < yd5[2]; ++od) for (int oy = 0; oy < yd5[3]; ++oy) for (int ox = 0; ox < yd5[4]; ++ox) {
                float m = -1e30f, s = 0;
                int cnt = 0;
                for (int t = 0; t < win[0]; ++t) for (int r = 0; r < win[1]; ++r) for (int q = 0; q < win[2]; ++q) {
                    const int id = od * str[0] - pad[0] + t, iy = oy * str[1] - pad[1] + r, ix = ox * str[2] - pad[2] + q;
                    if (id < 0 || id >= Dd || iy < 0 || iy >= Hd || ix < 0 || ix >= Wd) { if (mode == 1) ++cnt; continue; }
                    const float v = xv[((c * Dd + id) * Hd + iy) * Wd + ix];
                    m = std::fmax(m, v); s += v; ++cnt;
                }
                const float want = mode == 0 ? m : s / cnt;
                ok &= std::fabs(want - yv[((c * yd5[2] + od) * yd5[3] + oy) * yd5[4] + ox]) < 1e-5f;
            }
            CHECK(ok);
            // backward: average pooling is linear, so <pool(x), dy> = <x, dx>; max routes dy
            // to each window's maximum, so the sum of dx is the sum of dy
            for (int i = 0; i < ny; ++i) dy[i] = val(i * 3 + 1);
            CHECK(cudnnPoolingBackward(h, pd, &one, y3, yv.data(), y3, dy.data(), x3, xv.data(), &zero, x3, dx.data()) == 0);
            double a = 0, b = 0;
            if (mode == 0) { for (float v : dy) a += v; for (float v : dx) b += v; }
            else { for (int i = 0; i < ny; ++i) a += yv[i] * dy[i]; for (int i = 0; i < nx; ++i) b += xv[i] * dx[i]; }
            CHECK(std::fabs(a - b) < 1e-4);
        }
        std::printf("  [%s] 3-d pooling\n", failures ? "FAIL" : "PASS");
    }

    // ── 1-d and 2-d pooling, every type, against the definition ───────────────
    {
        const int C2 = 2, H2 = 5, W2 = 6;
        for (int rank : {1, 2}) for (int mode = 0; mode < 4; ++mode) for (cudnnDataType_t type : {F32, F16, CUDNN_DATA_INT8, CUDNN_DATA_INT8x4}) {
            const int H = rank == 1 ? 1 : H2, V = type == CUDNN_DATA_INT8x4 ? 4 : 1;
            const int win[2] = {3, 4}, pad[2] = {1, 2}, str[2] = {2, 1};
            const int kh = rank == 1 ? 1 : 3, ph = rank == 1 ? 0 : 1, sh = rank == 1 ? 1 : 2, kw = 4, pw = 2, sw = 1;
            const int* w = win + (2 - rank); const int* pp = pad + (2 - rank); const int* ss = str + (2 - rank);
            const int OH = (H + 2 * ph - kh) / sh + 1, OW = (W2 + 2 * pw - kw) / sw + 1;
            const int d2[4] = {2, C2, H, W2}, o2[4] = {2, C2, OH, OW}, d1[3] = {2, C2, W2}, o1[3] = {2, C2, OW};
            const auto fmt = V == 4 ? CUDNN_TENSOR_NCHW_VECT_C : NCHW;
            auto xt = tensor(type, rank + 2, rank == 1 ? d1 : d2, nullptr, fmt), yt = tensor(type, rank + 2, rank == 1 ? o1 : o2, nullptr, fmt);
            const int nx = 2 * C2 * H * W2, ny = 2 * C2 * OH * OW;
            const bool ints = type == CUDNN_DATA_INT8 || V == 4;
            const float al = 1.5f, be = -0.5f;
            const auto put = [&](std::vector<uint8_t>& b, int i, float v) { if (ints) b[i] = static_cast<uint8_t>(static_cast<int8_t>(v)); else if (type == F16) reinterpret_cast<uint16_t*>(b.data())[i] = f16(v); else reinterpret_cast<float*>(b.data())[i] = v; };
            const auto get = [&](std::vector<uint8_t>& b, int i) { return ints ? static_cast<float>(static_cast<int8_t>(b[i])) : type == F16 ? f16f(reinterpret_cast<uint16_t*>(b.data())[i]) : reinterpret_cast<float*>(b.data())[i]; };
            std::vector<uint8_t> x(nx * V * 4), y(ny * V * 4), dy(ny * V * 4), dx(nx * V * 4);
            std::vector<float> xf(nx * V), dyf(ny * V), wy(ny * V), wdx(nx * V, 0.0f), y0(ny * V), dx0(nx * V);
            // the integers reach the ends of their range, so that a scaled one saturates
            const auto value = [&](int i) { return ints ? static_cast<float>((i * 89 + 31) % 251 - 125) : val(i * 7 + 2); };
            for (int i = 0; i < nx * V; ++i) { put(x, i, xf[i] = value(i)); put(dx, i, dx0[i] = value(i + 5)); }
            for (int i = 0; i < ny * V; ++i) { put(dy, i, dyf[i] = value(i + 9)); put(y, i, y0[i] = value(i + 3)); }
            const bool max = mode == 0 || mode == 3;
            for (int q = 0; q < 2 * C2; ++q) for (int oh = 0; oh < OH; ++oh) for (int ow = 0; ow < OW; ++ow) for (int v = 0; v < V; ++v) {
                const int yi = ((q * OH + oh) * OW + ow) * V + v;
                std::vector<int> in;
                for (int r = 0; r < kh; ++r) for (int c = 0; c < kw; ++c) {
                    const int ih = oh * sh - ph + r, iw = ow * sw - pw + c;
                    if (ih >= 0 && ih < H && iw >= 0 && iw < W2) in.push_back(((q * H + ih) * W2 + iw) * V + v);
                }
                int best = in[0]; float sum = 0;
                for (int i : in) { if (xf[i] > xf[best]) best = i; sum += xf[i]; }
                const float cnt = mode == 1 ? static_cast<float>(kh * kw) : static_cast<float>(in.size());
                wy[yi] = al * (max ? xf[best] : sum / cnt) + be * y0[yi];
                if (max) wdx[best] += dyf[yi]; else for (int i : in) wdx[i] += dyf[yi] / cnt;
            }
            for (int i = 0; i < nx * V; ++i) wdx[i] = al * wdx[i] + be * dx0[i];
            cudnnPoolingDescriptor_t pd;
            cudnnCreatePoolingDescriptor(&pd);
            CHECK(cudnnSetPoolingNdDescriptor(pd, static_cast<cudnnPoolingMode_t>(mode), CUDNN_NOT_PROPAGATE_NAN, rank, w, pp, ss) == 0);
            CHECK(cudnnPoolingForward(h, pd, &al, xt, x.data(), &be, yt, y.data()) == 0);
            CHECK(cudnnPoolingBackward(h, pd, &al, yt, y.data(), yt, dy.data(), xt, x.data(), &be, xt, dx.data()) == 0);
            const auto near = [&](float got, float want) {
                if (ints) want = std::fmin(std::fmax(want, -128.0f), 127.0f);
                return std::fabs(got - want) <= (ints ? 0.501f : type == F16 ? 2e-3f * (1 + std::fabs(want)) : 1e-5f * (1 + std::fabs(want)));
            };
            bool fwd = true, bwd = true;
            for (int i = 0; i < ny * V; ++i) fwd &= near(get(y, i), wy[i]);
            for (int i = 0; i < nx * V; ++i) bwd &= near(get(dx, i), wdx[i]);
            if (!fwd || !bwd) std::printf("  rank %d mode %d type %d\n", rank, mode, static_cast<int>(type));
            CHECK(fwd); CHECK(bwd);
            cudnnDestroyPoolingDescriptor(pd); cudnnDestroyTensorDescriptor(xt); cudnnDestroyTensorDescriptor(yt);
        }
        // NaN: passed over, or the window's maximum
        const int nd[4] = {1, 1, 1, 4}, od[4] = {1, 1, 1, 2};
        auto xt = tensor(F32, 4, nd), yt = tensor(F32, 4, od);
        const float x[4] = {NAN, -2, 3, NAN}, dy[2] = {5, 7};
        for (cudnnNanPropagation_t nan : {CUDNN_NOT_PROPAGATE_NAN, CUDNN_PROPAGATE_NAN}) {
            const bool wins = nan == CUDNN_PROPAGATE_NAN;
            cudnnPoolingDescriptor_t pd;
            cudnnCreatePoolingDescriptor(&pd);
            CHECK(cudnnSetPooling2dDescriptor(pd, CUDNN_POOLING_MAX, nan, 1, 2, 0, 0, 1, 2) == 0);
            float y[2], dx[4];
            CHECK(cudnnPoolingForward(h, pd, &one, xt, x, &zero, yt, y) == 0);
            CHECK(wins ? std::isnan(y[0]) && std::isnan(y[1]) : y[0] == -2 && y[1] == 3);
            CHECK(cudnnPoolingBackward(h, pd, &one, yt, y, yt, dy, xt, x, &zero, xt, dx) == 0);
            CHECK(dx[0] == (wins ? 5 : 0) && dx[1] == (wins ? 0 : 5) && dx[2] == (wins ? 0 : 7) && dx[3] == (wins ? 7 : 0));
            CHECK(cudnnPoolingForward(h, pd, &one, xt, x, &zero, xt, y) == CUDNN_STATUS_BAD_PARAM);   // not the size of the output
            cudnnDestroyPoolingDescriptor(pd);
        }
        CHECK(cudnnPoolingForward(h, nullptr, &one, xt, x, &zero, yt, nullptr) == CUDNN_STATUS_BAD_PARAM);
        std::printf("  [%s] 1-d and 2-d pooling\n", failures ? "FAIL" : "PASS");
    }

    // ── batch normalization on NHWC half (spatial mode, float parameters) ─────────
    {
        std::vector<float> scale = {1.5f, -0.5f, 2.0f}, bias = {0.25f, 0.5f, -1.0f}, mean = {0.5f, -0.25f, 0.0f},
                           var = {4.0f, 1.0f, 0.25f};
        const int bd[4] = {1, C, 1, 1};
        auto bnd = tensor(F32, 4, bd);
        std::vector<float> yp(n);
        CHECK(cudnnBatchNormalizationForwardInference(h, CUDNN_BATCHNORM_SPATIAL, &one, &zero, xp, x.data(), xp, yp.data(), bnd, scale.data(),
                                                      bias.data(), mean.data(), var.data(), 0.0) == 0);
        std::vector<float> xs = nhwcOf(x);
        std::vector<uint16_t> xh(n), yh(n);
        for (int i = 0; i < n; ++i) xh[i] = f16(xs[i]);
        auto xhn = tensor(F16, 4, dims, nullptr, NHWC);
        CHECK(cudnnBatchNormalizationForwardInference(h, CUDNN_BATCHNORM_SPATIAL, &one, &zero, xhn, xh.data(), xhn, yh.data(), bnd,
                                                      scale.data(), bias.data(), mean.data(), var.data(), 0.0) == 0);
        std::vector<float> want = nhwcOf(yp);
        bool ok = true;
        for (int i = 0; i < n; ++i) ok &= yh[i] == f16(want[i]) || std::fabs(f16f(yh[i]) - want[i]) < 2e-3f * (1 + std::fabs(want[i]));
        CHECK(ok);
        std::printf("  [%s] batch normalization, NHWC half\n", failures ? "FAIL" : "PASS");
    }

    cudnnDestroy(h);
    std::printf(failures ? "FAILED (%d)\n" : "ALL cuDNN layout tests PASSED\n", failures);
    return failures ? 1 : 0;
}
