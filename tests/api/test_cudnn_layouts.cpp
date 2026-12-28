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

extern "C" {
typedef int cudnnStatus_t;
typedef void* H;
typedef void* D;
cudnnStatus_t cudnnCreate(H*);
cudnnStatus_t cudnnDestroy(H);
cudnnStatus_t cudnnCreateTensorDescriptor(D*);
cudnnStatus_t cudnnDestroyTensorDescriptor(D);
cudnnStatus_t cudnnSetTensor4dDescriptor(D, int fmt, int dtype, int n, int c, int h, int w);
cudnnStatus_t cudnnSetTensor4dDescriptorEx(D, int dtype, int n, int c, int h, int w, int ns, int cs, int hs, int ws);
cudnnStatus_t cudnnGetTensor4dDescriptor(D, int* dtype, int* n, int* c, int* h, int* w, int* ns, int* cs, int* hs,
                                         int* ws);
cudnnStatus_t cudnnSetTensorNdDescriptor(D, int dtype, int nb, const int* dims, const int* strides);
cudnnStatus_t cudnnSetTensorNdDescriptorEx(D, int fmt, int dtype, int nb, const int* dims);
cudnnStatus_t cudnnGetTensorNdDescriptor(D, int req, int* dtype, int* nb, int* dims, int* strides);
cudnnStatus_t cudnnGetTensorSizeInBytes(D, size_t*);
cudnnStatus_t cudnnDeriveBNTensorDescriptor(D derived, D x, int mode);
cudnnStatus_t cudnnCreateFilterDescriptor(D*);
cudnnStatus_t cudnnSetFilter4dDescriptor(D, int dtype, int fmt, int k, int c, int r, int s);
cudnnStatus_t cudnnSetFilterNdDescriptor(D, int dtype, int fmt, int nb, const int* dims);
cudnnStatus_t cudnnGetFilterNdDescriptor(D, int req, int* dtype, int* fmt, int* nb, int* dims);
cudnnStatus_t cudnnGetFilterSizeInBytes(D, size_t*);
cudnnStatus_t cudnnCreateConvolutionDescriptor(D*);
cudnnStatus_t cudnnSetConvolution2dDescriptor(D, int ph, int pw, int sh, int sw, int dh, int dw, int mode, int ct);
cudnnStatus_t cudnnSetConvolutionNdDescriptor(D, int n, const int* pad, const int* str, const int* dil, int mode,
                                              int ct);
cudnnStatus_t cudnnGetConvolutionNdDescriptor(D, int req, int* n, int* pad, int* str, int* dil, int* mode, int* ct);
cudnnStatus_t cudnnGetConvolutionNdForwardOutputDim(D conv, D x, D w, int nb, int* out);
cudnnStatus_t cudnnCreatePoolingDescriptor(D*);
cudnnStatus_t cudnnSetPoolingNdDescriptor(D, int mode, int nan, int nb, const int* win, const int* pad, const int* str);
cudnnStatus_t cudnnGetPoolingNdForwardOutputDim(D, D x, int nb, int* out);
cudnnStatus_t cudnnCreateActivationDescriptor(D*);
cudnnStatus_t cudnnSetActivationDescriptor(D, int mode, int nan, double coef);
cudnnStatus_t cudnnActivationForward(H, D act, const void* a, D xd, const void* x, const void* b, D yd, void* y);
cudnnStatus_t cudnnSoftmaxForward(H, int algo, int mode, const void* a, D xd, const void* x, const void* b, D yd,
                                  void* y);
cudnnStatus_t cudnnTransformTensor(H, const void* a, D xd, const void* x, const void* b, D yd, void* y);
cudnnStatus_t cudnnConvolutionForward(H, const void* a, D xd, const void* x, D wd, const void* w, D cd, int algo,
                                      void* ws, size_t wsz, const void* b, D yd, void* y);
cudnnStatus_t cudnnConvolutionBackwardData(H, const void* a, D wd, const void* w, D dyd, const void* dy, D cd,
                                           int algo, void* ws, size_t wsz, const void* b, D dxd, void* dx);
cudnnStatus_t cudnnConvolutionBackwardFilter(H, const void* a, D xd, const void* x, D dyd, const void* dy, D cd,
                                             int algo, void* ws, size_t wsz, const void* b, D dwd, void* dw);
cudnnStatus_t cudnnPoolingForward(H, D pd, const void* a, D xd, const void* x, const void* b, D yd, void* y);
cudnnStatus_t cudnnPoolingBackward(H, D pd, const void* a, D yd, const void* y, D dyd, const void* dy, D xd,
                                   const void* x, const void* b, D dxd, void* dx);
cudnnStatus_t cudnnBatchNormalizationForwardInference(H, int mode, const void* a, const void* b, D xd, const void* x,
                                                      D yd, void* y, D bnd, const void* scale, const void* bias,
                                                      const void* mean, const void* var, double eps);
}

enum { F32 = 0, F64 = 1, F16 = 2, BF16 = 9, NCHW = 0, NHWC = 1 };
static constexpr int kNotSupported = 9;

static D tensor(int dtype, int nb, const int* dims, const int* strides = nullptr, int fmt = NCHW) {
    D d;
    assert(cudnnCreateTensorDescriptor(&d) == 0);
    if (strides) assert(cudnnSetTensorNdDescriptor(d, dtype, nb, dims, strides) == 0);
    else assert(cudnnSetTensorNdDescriptorEx(d, fmt, dtype, nb, dims) == 0);
    return d;
}
static D filter(int dtype, int fmt, int nb, const int* dims) {
    D d;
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
    H h;
    cudnnCreate(&h);
    const float one = 1.0f, zero = 0.0f;

    // ── descriptors ───────────────────────────────────────────────────────────
    {
        const int dims[4] = {2, 3, 4, 5};
        D t = tensor(F32, 4, dims, nullptr, NHWC);
        int dt, n, c, hh, w, ns, cs, hs, ws;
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
        D bn;
        cudnnCreateTensorDescriptor(&bn);
        const int x5[5] = {2, 3, 4, 5, 6};
        D x = tensor(F16, 5, x5);
        CHECK(cudnnDeriveBNTensorDescriptor(bn, x, 1) == 0);
        CHECK(cudnnGetTensorNdDescriptor(bn, 8, &dt, &nb, gd, gs) == 0 && nb == 5 && gd[0] == 1 && gd[1] == 3 &&
              gd[2] == 1 && gd[4] == 1 && dt == F32);
        CHECK(cudnnDeriveBNTensorDescriptor(bn, x, 0) == 0);
        CHECK(cudnnGetTensorNdDescriptor(bn, 8, &dt, &nb, gd, gs) == 0 && gd[2] == 4 && gd[4] == 6 && gs[1] == 120);
        const int f5[5] = {4, 3, 2, 3, 3};
        D f = filter(F32, NHWC, 5, f5);
        int fmt;
        CHECK(cudnnGetFilterNdDescriptor(f, 8, &dt, &fmt, &nb, gd) == 0 && nb == 5 && fmt == NHWC && gd[2] == 2);
        CHECK(cudnnGetFilterSizeInBytes(f, &bytes) == 0 && bytes == 4 * 3 * 18 * 4);
        D cv;
        cudnnCreateConvolutionDescriptor(&cv);
        const int pad[3] = {1, 0, 1}, str[3] = {1, 2, 1}, dil[3] = {1, 1, 2};
        CHECK(cudnnSetConvolutionNdDescriptor(cv, 3, pad, str, dil, 1, F32) == 0);
        int ar, gp[3], gst[3], gdl[3], mode, ct;
        CHECK(cudnnGetConvolutionNdDescriptor(cv, 3, &ar, gp, gst, gdl, &mode, &ct) == 0 && ar == 3 && gst[1] == 2 &&
              gdl[2] == 2 && mode == 1);
        int out[5];
        CHECK(cudnnGetConvolutionNdForwardOutputDim(cv, x, f, 5, out) == 0);
        // D: (4 + 2 - 1 - 1)/1 + 1 = 5; H: (5 - 3)/2 + 1 = 2; W: (6 + 2 - 2*2 - 1)/1 + 1 = 4
        CHECK(out[0] == 2 && out[1] == 4 && out[2] == 5 && out[3] == 2 && out[4] == 4);
        D pd;
        cudnnCreatePoolingDescriptor(&pd);
        const int win[3] = {2, 2, 2}, pp[3] = {0, 1, 0}, ps[3] = {2, 2, 2};
        CHECK(cudnnSetPoolingNdDescriptor(pd, 0, 0, 3, win, pp, ps) == 0);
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
    D xp = tensor(F32, 4, dims), xn = tensor(F32, 4, dims, nullptr, NHWC);
    {
        D act;
        cudnnCreateActivationDescriptor(&act);
        cudnnSetActivationDescriptor(act, 1 /* RELU */, 0, 0.0);
        std::vector<float> yp(n), yn(n, 99.0f);
        CHECK(cudnnActivationForward(h, act, &one, xp, x.data(), &zero, xp, yp.data()) == 0);
        std::vector<float> xs = nhwcOf(x);
        CHECK(cudnnActivationForward(h, act, &one, xn, xs.data(), &zero, xn, yn.data()) == 0);
        CHECK(yn == nhwcOf(yp));
        // softmax across channels: NHWC input, packed output
        std::vector<float> sp(n), sm(n);
        CHECK(cudnnSoftmaxForward(h, 1, 1 /* CHANNEL */, &one, xp, x.data(), &zero, xp, sp.data()) == 0);
        CHECK(cudnnSoftmaxForward(h, 1, 1, &one, xn, xs.data(), &zero, xp, sm.data()) == 0);
        CHECK(sm == sp);
        // TransformTensor: NCHW -> NHWC
        std::vector<float> tr(n);
        CHECK(cudnnTransformTensor(h, &one, xp, x.data(), &zero, xn, tr.data()) == 0);
        CHECK(tr == xs);
        // a padded-stride 4-d tensor (Ex): elements between rows untouched
        D xe;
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
        D wp = filter(F32, NCHW, 4, fd), yp = tensor(F32, 4, yd4);
        D cv;
        cudnnCreateConvolutionDescriptor(&cv);
        cudnnSetConvolution2dDescriptor(cv, 1, 1, 1, 1, 1, 1, 1 /* CROSS_CORRELATION */, F32);
        std::vector<float> ref(N * K * oh * ow);
        CHECK(cudnnConvolutionForward(h, &one, xp, x.data(), wp, w.data(), cv, 0, nullptr, 0, &zero, yp, ref.data()) == 0);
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
        D wn = filter(F32, NHWC, 4, fd), yn = tensor(F32, 4, yd4, nullptr, NHWC);
        std::vector<float> yv(ref.size());
        std::vector<float> xs = nhwcOf(x);
        CHECK(cudnnConvolutionForward(h, &one, xn, xs.data(), wn, wk.data(), cv, 0, nullptr, 0, &zero, yn, yv.data()) == 0);
        bool ok = true;
        for (int a = 0; a < N; ++a) for (int k = 0; k < K; ++k) for (int y = 0; y < oh; ++y) for (int z = 0; z < ow; ++z)
            ok &= yv[((a * oh + y) * ow + z) * K + k] == ref[((a * K + k) * oh + y) * ow + z];
        CHECK(ok);
        // CUDNN_CONVOLUTION: the cross-correlation with the spatially flipped filter
        D cc;
        cudnnCreateConvolutionDescriptor(&cc);
        cudnnSetConvolution2dDescriptor(cc, 1, 1, 1, 1, 1, 1, 0 /* CONVOLUTION */, F32);
        std::vector<float> wf(w.size());
        for (int k = 0; k < K; ++k) for (int c = 0; c < C; ++c) for (int r = 0; r < R; ++r) for (int q = 0; q < S; ++q)
            wf[((k * C + c) * R + r) * S + q] = w[((k * C + c) * R + (R - 1 - r)) * S + (S - 1 - q)];
        std::vector<float> yc(ref.size());
        CHECK(cudnnConvolutionForward(h, &one, xp, x.data(), wp, wf.data(), cc, 0, nullptr, 0, &zero, yp, yc.data()) == 0);
        CHECK(yc == ref);
        // ... and its filter gradient comes back flipped
        std::vector<float> dy(ref.size()), dwx(w.size()), dwc(w.size());
        for (size_t i = 0; i < dy.size(); ++i) dy[i] = val(static_cast<int>(i) * 3);
        CHECK(cudnnConvolutionBackwardFilter(h, &one, xp, x.data(), yp, dy.data(), cv, 0, nullptr, 0, &zero, wp, dwx.data()) == 0);
        CHECK(cudnnConvolutionBackwardFilter(h, &one, xp, x.data(), yp, dy.data(), cc, 0, nullptr, 0, &zero, wp, dwc.data()) == 0);
        ok = true;
        for (int k = 0; k < K; ++k) for (int c = 0; c < C; ++c) for (int r = 0; r < R; ++r) for (int q = 0; q < S; ++q)
            ok &= dwc[((k * C + c) * R + r) * S + q] == dwx[((k * C + c) * R + (R - 1 - r)) * S + (S - 1 - q)];
        CHECK(ok);
        // half and bfloat16 tensors and filters: the float result, rounded to the type
        for (int type : {F16, BF16}) {
            auto enc = [&](float v) { return type == F16 ? f16(v) : bf16(v); };
            auto dec = [&](uint16_t v) { return type == F16 ? f16f(v) : bf16f(v); };
            std::vector<uint16_t> xh(n), wh(w.size()), yh(ref.size());
            for (int i = 0; i < n; ++i) xh[i] = enc(x[i]);
            for (size_t i = 0; i < w.size(); ++i) wh[i] = enc(w[i]);
            D xt = tensor(type, 4, dims), wt = filter(type, NCHW, 4, fd), yt = tensor(type, 4, yd4);
            CHECK(cudnnConvolutionForward(h, &one, xt, xh.data(), wt, wh.data(), cv, 0, nullptr, 0, &zero, yt, yh.data()) == 0);
            double err = 0;
            for (size_t i = 0; i < ref.size(); ++i)
                err = std::fmax(err, std::fabs(dec(yh[i]) - ref[i]) / (std::fabs(ref[i]) + 1.0));
            std::printf("  %s convolution: max relative error %.2e\n", type == F16 ? "half" : "bfloat16", err);
            CHECK(err < (type == F16 ? 1e-3 : 8e-3));
        }
        // double: refused, output untouched
        std::vector<double> xd(n, 1.0), wd(w.size(), 1.0), ydbl(ref.size(), 5.0);
        D xdd = tensor(F64, 4, dims), wdd = filter(F64, NCHW, 4, fd), ydd = tensor(F64, 4, yd4);
        const double oned = 1.0, zerod = 0.0;
        CHECK(cudnnConvolutionForward(h, &oned, xdd, xd.data(), wdd, wd.data(), cv, 0, nullptr, 0, &zerod, ydd,
                                      ydbl.data()) == kNotSupported);
        CHECK(ydbl[0] == 5.0);
        std::printf("  [%s] 2-d convolution layouts and types\n", failures ? "FAIL" : "PASS");
    }

    // ── 3-d convolution: forward against a direct sum; backward by adjointness ───
    {
        const int Ci = 2, K = 3, Dd = 4, Hd = 3, Wd = 5, T = 2, R = 2, S = 3;
        const int pad[3] = {1, 0, 1}, str[3] = {1, 1, 2}, dil[3] = {1, 2, 1};
        const int xd5[5] = {N, Ci, Dd, Hd, Wd}, fd5[5] = {K, Ci, T, R, S};
        D x3 = tensor(F32, 5, xd5), f3 = filter(F32, NCHW, 5, fd5);
        D cv;
        cudnnCreateConvolutionDescriptor(&cv);
        CHECK(cudnnSetConvolutionNdDescriptor(cv, 3, pad, str, dil, 1, F32) == 0);
        int yd5[5];
        CHECK(cudnnGetConvolutionNdForwardOutputDim(cv, x3, f3, 5, yd5) == 0);
        D y3 = tensor(F32, 5, yd5);
        const int nx = N * Ci * Dd * Hd * Wd, nw = K * Ci * T * R * S, ny = yd5[0] * yd5[1] * yd5[2] * yd5[3] * yd5[4];
        std::vector<float> xv(nx), wv(nw), yv(ny, 0.0f), dy(ny), dx(nx), dw(nw);
        for (int i = 0; i < nx; ++i) xv[i] = val(i);
        for (int i = 0; i < nw; ++i) wv[i] = val(i * 5 + 1);
        for (int i = 0; i < ny; ++i) dy[i] = val(i * 7 + 2);
        CHECK(cudnnConvolutionForward(h, &one, x3, xv.data(), f3, wv.data(), cv, 0, nullptr, 0, &zero, y3, yv.data()) == 0);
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
        CHECK(cudnnConvolutionBackwardData(h, &one, f3, wv.data(), y3, dy.data(), cv, 0, nullptr, 0, &zero, x3, dx.data()) == 0);
        CHECK(cudnnConvolutionBackwardFilter(h, &one, x3, xv.data(), y3, dy.data(), cv, 0, nullptr, 0, &zero, f3, dw.data()) == 0);
        double ydy = 0, xdx = 0, wdw = 0;
        for (int i = 0; i < ny; ++i) ydy += static_cast<double>(yv[i]) * dy[i];
        for (int i = 0; i < nx; ++i) xdx += static_cast<double>(xv[i]) * dx[i];
        for (int i = 0; i < nw; ++i) wdw += static_cast<double>(wv[i]) * dw[i];
        std::printf("  3-d convolution: <y,dy> %.4f  <x,dx> %.4f  <w,dw> %.4f  (forward max err %.1e)\n", ydy, xdx, wdw, worst);
        CHECK(std::fabs(ydy - xdx) < 1e-3 && std::fabs(ydy - wdw) < 1e-3 && std::fabs(ydy) > 1.0);
        // beta accumulates
        std::vector<float> y2 = yv;
        CHECK(cudnnConvolutionForward(h, &one, x3, xv.data(), f3, wv.data(), cv, 0, nullptr, 0, &one, y3, y2.data()) == 0);
        bool ok = true;
        for (int i = 0; i < ny; ++i) ok &= std::fabs(y2[i] - 2 * yv[i]) < 1e-5f;
        CHECK(ok);
        // a 2-d convolution descriptor on 5-d tensors is refused
        D c2;
        cudnnCreateConvolutionDescriptor(&c2);
        cudnnSetConvolution2dDescriptor(c2, 0, 0, 1, 1, 1, 1, 1, F32);
        CHECK(cudnnConvolutionForward(h, &one, x3, xv.data(), f3, wv.data(), c2, 0, nullptr, 0, &zero, y3, yv.data()) != 0);
        std::printf("  [%s] 3-d convolution\n", failures ? "FAIL" : "PASS");
    }

    // ── 1-d convolution on 3-d tensors ──────────────────────────────────────────
    {
        const int L = 7, K = 2, S = 3;
        const int xd3[3] = {1, 2, L}, fd3[3] = {K, 2, S}, pad[1] = {1}, str[1] = {2}, dil[1] = {1};
        D x1 = tensor(F32, 3, xd3), f1 = filter(F32, NCHW, 3, fd3), cv;
        cudnnCreateConvolutionDescriptor(&cv);
        CHECK(cudnnSetConvolutionNdDescriptor(cv, 1, pad, str, dil, 1, F32) == 0);
        int yd3[3];
        CHECK(cudnnGetConvolutionNdForwardOutputDim(cv, x1, f1, 3, yd3) == 0 && yd3[2] == 4);
        D y1 = tensor(F32, 3, yd3);
        std::vector<float> xv(2 * L), wv(K * 2 * S), yv(K * 4);
        for (size_t i = 0; i < xv.size(); ++i) xv[i] = val(static_cast<int>(i));
        for (size_t i = 0; i < wv.size(); ++i) wv[i] = val(static_cast<int>(i) + 3);
        CHECK(cudnnConvolutionForward(h, &one, x1, xv.data(), f1, wv.data(), cv, 0, nullptr, 0, &zero, y1, yv.data()) == 0);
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
        D x3 = tensor(F32, 5, xd5);
        const int nx = Ci * Dd * Hd * Wd;
        std::vector<float> xv(nx);
        for (int i = 0; i < nx; ++i) xv[i] = val(i * 13);
        for (int mode : {0, 1, 2}) {   // MAX, AVERAGE including / excluding padding
            D pd;
            cudnnCreatePoolingDescriptor(&pd);
            CHECK(cudnnSetPoolingNdDescriptor(pd, mode, 0, 3, win, pad, str) == 0);
            int yd5[5];
            CHECK(cudnnGetPoolingNdForwardOutputDim(pd, x3, 5, yd5) == 0);
            D y3 = tensor(F32, 5, yd5);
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

    // ── batch normalization on NHWC half (spatial mode, float parameters) ─────────
    {
        std::vector<float> scale = {1.5f, -0.5f, 2.0f}, bias = {0.25f, 0.5f, -1.0f}, mean = {0.5f, -0.25f, 0.0f},
                           var = {4.0f, 1.0f, 0.25f};
        const int bd[4] = {1, C, 1, 1};
        D bnd = tensor(F32, 4, bd);
        std::vector<float> yp(n);
        CHECK(cudnnBatchNormalizationForwardInference(h, 1, &one, &zero, xp, x.data(), xp, yp.data(), bnd, scale.data(),
                                                      bias.data(), mean.data(), var.data(), 0.0) == 0);
        std::vector<float> xs = nhwcOf(x);
        std::vector<uint16_t> xh(n), yh(n);
        for (int i = 0; i < n; ++i) xh[i] = f16(xs[i]);
        D xhn = tensor(F16, 4, dims, nullptr, NHWC);
        CHECK(cudnnBatchNormalizationForwardInference(h, 1, &one, &zero, xhn, xh.data(), xhn, yh.data(), bnd,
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
