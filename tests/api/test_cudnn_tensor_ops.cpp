/**
 * Test: cuDNN's per-operation calls: OpTensor, ReduceTensor and TransformTensor first, then (namespace
 * calls) against independent references: adding, setting, padding and folding tensors, folded backward
 * convolutions, the convolution algorithm lists, fused convolutions, im2col, the Ex batch
 * normalizations, both response normalizations, the fused operations with their packs and plans, every
 * descriptor getter, and errors, callbacks and versions.
 */

#include <iostream>
#include <cmath>
#include <cstring>
#include <vector>

#include "../common/cudnn_graph.h"

static bool approx_eq(float a, float b, float eps = 1e-4f) {
    if (std::isinf(a) && std::isinf(b)) return (a > 0) == (b > 0);
    if (std::isnan(a) || std::isnan(b)) return false;
    return std::abs(a - b) <= eps;
}

namespace calls {
using namespace dnntest;

constexpr float kOne = 1.0f, kZero = 0.0f;

// A tensor or filter with the descriptor the per-operation calls take.
struct Array : Tensor {
    cudnnTensorDescriptor_t t = nullptr;
    explicit Array(const Dims& d, cudnnDataType_t ty = CUDNN_DATA_FLOAT, Dims st = {}) {
        dims = d; type = ty; strides = st.empty() ? packed(d) : st;
        int64_t span = 1;
        for (size_t a = 0; a < d.size(); ++a) span += (d[a] - 1) * strides[a];
        memory.assign(static_cast<size_t>((span * bitsOf(ty) + 63) / 64), 0);
        const std::vector<int> di(d.begin(), d.end()), si(strides.begin(), strides.end());
        ok(cudnnCreateTensorDescriptor(&t), "tensor");
        ok(cudnnSetTensorNdDescriptor(t, ty, static_cast<int>(d.size()), di.data(), si.data()), "tensor");
    }
    Array(const Array&) = delete;
    ~Array() { cudnnDestroyTensorDescriptor(t); }
};
Dims channelsLast(const Dims& d) { std::vector<int> o = {0}; for (size_t i = 2; i < d.size(); ++i) o.push_back(static_cast<int>(i)); o.push_back(1); return ordered(d, o); }
struct Filter : Tensor {
    cudnnFilterDescriptor_t f = nullptr;
    explicit Filter(const Dims& d, cudnnDataType_t ty = CUDNN_DATA_FLOAT, bool last = false) {
        dims = d; type = ty; strides = last ? channelsLast(d) : packed(d);
        memory.assign(static_cast<size_t>((dnntest::count(d) * bitsOf(ty) + 63) / 64), 0);
        const std::vector<int> di(d.begin(), d.end());
        ok(cudnnCreateFilterDescriptor(&f), "filter");
        ok(cudnnSetFilterNdDescriptor(f, ty, last ? CUDNN_TENSOR_NHWC : CUDNN_TENSOR_NCHW, static_cast<int>(d.size()), di.data()), "filter");
    }
    Filter(const Filter&) = delete;
    ~Filter() { cudnnDestroyFilterDescriptor(f); }
};
struct Conv {
    cudnnConvolutionDescriptor_t c = nullptr;
    std::vector<int> pad, str, dil;
    int groups;
    Conv(std::vector<int> p, std::vector<int> s, std::vector<int> d, int g = 1) : pad(p), str(s), dil(d), groups(g) {
        ok(cudnnCreateConvolutionDescriptor(&c), "convolution");
        ok(cudnnSetConvolutionNdDescriptor(c, static_cast<int>(p.size()), p.data(), s.data(), d.data(), CUDNN_CROSS_CORRELATION, CUDNN_DATA_FLOAT), "convolution");
        ok(cudnnSetConvolutionGroupCount(c, g), "groups");
    }
    Conv(const Conv&) = delete;
    ~Conv() { cudnnDestroyConvolutionDescriptor(c); }
};
struct Act {
    cudnnActivationDescriptor_t a = nullptr;
    explicit Act(cudnnActivationMode_t m, double coef = 0) {
        ok(cudnnCreateActivationDescriptor(&a), "activation");
        ok(cudnnSetActivationDescriptor(a, m, CUDNN_NOT_PROPAGATE_NAN, coef), "activation");
    }
    Act(const Act&) = delete;
    ~Act() { cudnnDestroyActivationDescriptor(a); }
};

Dims outputDims(const Dims& x, const Dims& w, const Conv& c) {
    Dims y = {x[0], w[0]};
    for (size_t i = 2; i < x.size(); ++i) y.push_back((x[i] + 2 * c.pad[i - 2] - c.dil[i - 2] * (w[i] - 1) - 1) / c.str[i - 2] + 1);
    return y;
}
// Visits (output, input, tap) as row-major numbers, for every product a convolution sums.
void products(const Dims& xd, const Dims& wd, const Conv& c, const std::function<void(int64_t, int64_t, int64_t)>& fn) {
    const Dims yd = outputDims(xd, wd, c);
    const int64_t per = wd[1];
    each(yd, [&](const Dims& o, int64_t oe) {
        const int64_t group = o[1] / (wd[0] / c.groups);
        Dims taps(wd.begin() + 1, wd.end());
        each(taps, [&](const Dims& t, int64_t te) {
            int64_t xe = o[0] * xd[1] + group * per + t[0];
            for (size_t i = 2; i < xd.size(); ++i) {
                const int64_t p = o[i] * c.str[i - 2] - c.pad[i - 2] + t[i - 1] * c.dil[i - 2];
                if (p < 0 || p >= xd[i]) return;
                xe = xe * xd[i] + p;
            }
            fn(oe, xe, o[1] * dnntest::count(taps) + te);
        });
    });
}
Values convolved(const Values& x, const Dims& xd, const Values& w, const Dims& wd, const Conv& c) {
    Values y(static_cast<size_t>(dnntest::count(outputDims(xd, wd, c))), 0);
    products(xd, wd, c, [&](int64_t o, int64_t i, int64_t t) { y[o] += x[i] * w[t]; });
    return y;
}
// The gradient of a function of `x` by central differences.
Values slope(Values x, const std::function<double(const Values&)>& f, double h = 1e-5) {
    Values g(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        const double v = x[i];
        x[i] = v + h; const double up = f(x);
        x[i] = v - h; const double down = f(x);
        x[i] = v;
        g[i] = (up - down) / (2 * h);
    }
    return g;
}
double dot(const Values& a, const Values& b) { double s = 0; for (size_t i = 0; i < a.size(); ++i) s += a[i] * b[i]; return s; }

void elementwise(cudnnHandle_t h) {
    Array a({1, 3, 1, 1}), c({2, 3, 2, 5}, CUDNN_DATA_FLOAT, ordered({2, 3, 2, 5}, {0, 2, 3, 1}, 2));
    a.random(); c.random();
    Values want = c.read();
    const Values av = a.read();
    each(c.dims, [&](const Dims& i, int64_t n) { want[n] = 0.5 * av[i[1]] - 2 * want[n]; });
    const float half = 0.5f, minus2 = -2.0f;
    ok(cudnnAddTensor(h, &half, a.t, a.data(), &minus2, c.t, c.data()), "add");
    same(c.read(), want, 1e-6, "add, a repeated over c");
    Array wrong({1, 2, 1, 1});
    is(cudnnAddTensor(h, &half, wrong.t, wrong.data(), &minus2, c.t, c.data()), CUDNN_STATUS_BAD_PARAM, "add, shapes that do not fit");
}
void setting(cudnnHandle_t h) {
    Array ha({2, 3, 2}, CUDNN_DATA_HALF, {8, 2, 1}), in({2, 3, 2}, CUDNN_DATA_INT32), db({2, 1, 3}, CUDNN_DATA_DOUBLE);
    for (uint64_t& m : ha.memory) m = 0x3c003c003c003c00ull;   // ones
    const float v = 2.5f;
    const int32_t i = -7;
    const double d = 1e200;
    ok(cudnnSetTensor(h, ha.t, ha.data(), &v), "set"); ok(cudnnSetTensor(h, in.t, in.data(), &i), "set"); ok(cudnnSetTensor(h, db.t, db.data(), &d), "set");
    same(ha.read(), Values(12, 2.5), 0, "set halves");
    check(get(CUDNN_DATA_HALF, ha.bytes(), 6) == 1 && get(CUDNN_DATA_HALF, ha.bytes(), 7) == 1, "set leaves the gaps");
    same(in.read(), Values(12, -7), 0, "set integers"); same(db.read(), Values(6, 1e200), 0, "set doubles");
}

void descriptors(cudnnHandle_t h) {
    cudnnOpTensorDescriptor_t op;
    cudnnReduceTensorDescriptor_t re;
    cudnnOpTensorOp_t o; cudnnReduceTensorOp_t r; cudnnDataType_t t; cudnnNanPropagation_t n; cudnnReduceTensorIndices_t ix; cudnnIndicesType_t it;
    ok(cudnnCreateOpTensorDescriptor(&op), "op"); ok(cudnnSetOpTensorDescriptor(op, CUDNN_OP_TENSOR_MAX, CUDNN_DATA_DOUBLE, CUDNN_PROPAGATE_NAN), "op");
    ok(cudnnGetOpTensorDescriptor(op, &o, &t, &n), "op");
    check(o == CUDNN_OP_TENSOR_MAX && t == CUDNN_DATA_DOUBLE && n == CUDNN_PROPAGATE_NAN, "op tensor descriptor");
    ok(cudnnCreateReduceTensorDescriptor(&re), "reduce");
    ok(cudnnSetReduceTensorDescriptor(re, CUDNN_REDUCE_TENSOR_AMAX, CUDNN_DATA_FLOAT, CUDNN_NOT_PROPAGATE_NAN, CUDNN_REDUCE_TENSOR_FLATTENED_INDICES, CUDNN_32BIT_INDICES), "reduce");
    ok(cudnnGetReduceTensorDescriptor(re, &r, &t, &n, &ix, &it), "reduce");
    check(r == CUDNN_REDUCE_TENSOR_AMAX && t == CUDNN_DATA_FLOAT && n == CUDNN_NOT_PROPAGATE_NAN && ix == CUDNN_REDUCE_TENSOR_FLATTENED_INDICES && it == CUDNN_32BIT_INDICES, "reduce descriptor");
    Array a({2, 3, 4}), c({2, 1, 4});
    a.random();
    size_t bytes = 1, work = 1;
    ok(cudnnGetReductionIndicesSize(h, re, a.t, c.t, &bytes), "indices"); ok(cudnnGetReductionWorkspaceSize(h, re, a.t, c.t, &work), "work space");
    check(bytes == 8 * 4 && work == 0, "sizes of a reduction");
    std::vector<int32_t> at(8, -1);
    ok(cudnnReduceTensor(h, re, at.data(), bytes, nullptr, 0, &kOne, a.t, a.data(), &kZero, c.t, c.data()), "reduce");
    const Values av = a.read();
    Values want(8), pos(8);
    each({2, 4}, [&](const Dims& i, int64_t k) { for (int j = 0; j < 3; ++j) { const double v = std::fabs(av[(i[0] * 3 + j) * 4 + i[1]]); if (v > want[k]) { want[k] = v; pos[k] = j; } } });
    same(c.read(), want, 0, "reduction"); same(Values(at.begin(), at.end()), pos, 0, "positions");
    ok(cudnnSetReduceTensorDescriptor(re, CUDNN_REDUCE_TENSOR_ADD, CUDNN_DATA_FLOAT, CUDNN_NOT_PROPAGATE_NAN, CUDNN_REDUCE_TENSOR_NO_INDICES, CUDNN_32BIT_INDICES), "reduce");
    ok(cudnnGetReductionIndicesSize(h, re, a.t, c.t, &bytes), "indices");
    check(bytes == 0, "a sum has no positions");
    cudnnDestroyOpTensorDescriptor(op); cudnnDestroyReduceTensorDescriptor(re);

    // tensors and filters
    cudnnTensorDescriptor_t e;
    ok(cudnnCreateTensorDescriptor(&e), "tensor");
    int nb = 9, dims[8], strides[8];
    size_t size = 9;
    ok(cudnnGetTensorNdDescriptor(e, 8, &t, &nb, dims, strides), "an empty tensor"); ok(cudnnGetTensorSizeInBytes(e, &size), "an empty tensor");
    check(nb == 0 && size == 0, "a new tensor descriptor is empty");
    cudnnDestroyTensorDescriptor(e);
    Filter f({6, 3, 5, 4}, CUDNN_DATA_HALF, true);
    cudnnTensorFormat_t fmt;
    int k, q, y, x;
    ok(cudnnGetFilter4dDescriptor(f.f, &t, &fmt, &k, &q, &y, &x), "filter");
    check(t == CUDNN_DATA_HALF && fmt == CUDNN_TENSOR_NHWC && k == 6 && q == 3 && y == 5 && x == 4, "filter descriptor");

    // convolutions
    cudnnConvolutionDescriptor_t cv;
    int v[7];
    cudnnConvolutionMode_t mode;
    ok(cudnnCreateConvolutionDescriptor(&cv), "convolution");
    ok(cudnnSetConvolution2dDescriptor(cv, 1, 2, 3, 4, 2, 1, CUDNN_CONVOLUTION, CUDNN_DATA_HALF), "convolution");
    ok(cudnnGetConvolution2dDescriptor(cv, v, v + 1, v + 2, v + 3, v + 4, v + 5, &mode, &t), "convolution");
    check(v[0] == 1 && v[1] == 2 && v[2] == 3 && v[3] == 4 && v[4] == 2 && v[5] == 1 && mode == CUDNN_CONVOLUTION && t == CUDNN_DATA_HALF, "convolution descriptor");
    Array in({2, 3, 17, 19});
    ok(cudnnGetConvolution2dForwardOutputDim(cv, in.t, f.f, v, v + 1, v + 2, v + 3), "output size");
    check(v[0] == 2 && v[1] == 6 && v[2] == (17 + 2 - 2 * 4 - 1) / 3 + 1 && v[3] == (19 + 4 - 3 - 1) / 4 + 1, "output size");
    Array tiny({2, 3, 2, 2});
    is(cudnnGetConvolution2dForwardOutputDim(cv, tiny.t, f.f, v, v + 1, v + 2, v + 3), CUDNN_STATUS_BAD_PARAM, "a filter larger than the image");
    int groups = 0;
    cudnnMathType_t math;
    cudnnReorderType_t order;
    ok(cudnnSetConvolutionGroupCount(cv, 3), "groups"); ok(cudnnGetConvolutionGroupCount(cv, &groups), "groups");
    ok(cudnnSetConvolutionMathType(cv, CUDNN_TENSOR_OP_MATH), "math"); ok(cudnnGetConvolutionMathType(cv, &math), "math");
    ok(cudnnSetConvolutionReorderType(cv, CUDNN_NO_REORDER), "reorder"); ok(cudnnGetConvolutionReorderType(cv, &order), "reorder");
    check(groups == 3 && math == CUDNN_TENSOR_OP_MATH && order == CUDNN_NO_REORDER, "groups, math and reordering");
    is(cudnnSetConvolutionGroupCount(cv, 0), CUDNN_STATUS_BAD_PARAM, "no groups");
    cudnnDestroyConvolutionDescriptor(cv);

    // pooling, activation
    cudnnPoolingDescriptor_t pool;
    cudnnPoolingMode_t pm;
    ok(cudnnCreatePoolingDescriptor(&pool), "pooling");
    ok(cudnnSetPooling2dDescriptor(pool, CUDNN_POOLING_AVERAGE_COUNT_INCLUDE_PADDING, CUDNN_PROPAGATE_NAN, 3, 4, 1, 2, 2, 5), "pooling");
    ok(cudnnGetPooling2dDescriptor(pool, &pm, &n, v, v + 1, v + 2, v + 3, v + 4, v + 5), "pooling");
    check(pm == CUDNN_POOLING_AVERAGE_COUNT_INCLUDE_PADDING && n == CUDNN_PROPAGATE_NAN && v[0] == 3 && v[1] == 4 && v[2] == 1 && v[3] == 2 && v[4] == 2 && v[5] == 5, "pooling descriptor");
    int window[2], pads[2], steps[2];
    ok(cudnnGetPoolingNdDescriptor(pool, 2, &pm, &n, &nb, window, pads, steps), "pooling");
    check(nb == 2 && window[0] == 3 && window[1] == 4 && pads[0] == 1 && pads[1] == 2 && steps[0] == 2 && steps[1] == 5, "pooling descriptor, n-d");
    ok(cudnnGetPooling2dForwardOutputDim(pool, in.t, v, v + 1, v + 2, v + 3), "pooled size");
    check(v[0] == 2 && v[1] == 3 && v[2] == 9 && v[3] == 4, "pooled size");
    cudnnDestroyPoolingDescriptor(pool);
    Act act(CUDNN_ACTIVATION_ELU, 1.25);
    cudnnActivationMode_t am;
    double coef = 0, beta = 0;
    ok(cudnnGetActivationDescriptor(act.a, &am, &n, &coef), "activation");
    check(am == CUDNN_ACTIVATION_ELU && n == CUDNN_NOT_PROPAGATE_NAN && coef == 1.25, "activation descriptor");
    Act swish(CUDNN_ACTIVATION_SWISH);
    ok(cudnnGetActivationDescriptorSwishBeta(swish.a, &beta), "swish");
    check(beta == 1, "swish's beta is 1 unless set");
    ok(cudnnSetActivationDescriptorSwishBeta(swish.a, 2.5), "swish"); ok(cudnnGetActivationDescriptorSwishBeta(swish.a, &beta), "swish");
    check(beta == 2.5, "swish's beta");
    Array s({1, 5, 1, 1}), z({1, 5, 1, 1});
    s.random(3);
    ok(cudnnActivationForward(h, swish.a, &kOne, s.t, s.data(), &kZero, z.t, z.data()), "swish");
    Values sw;
    for (double g : s.read()) sw.push_back(g / (1 + std::exp(-2.5 * g)));
    same(z.read(), sw, 1e-6, "swish with its beta");

    // CTC, RNN clipping, normalization
    cudnnCTCLossDescriptor_t ctc;
    cudnnLossNormalizationMode_t lm;
    int longest = 0;
    ok(cudnnCreateCTCLossDescriptor(&ctc), "ctc");
    ok(cudnnSetCTCLossDescriptor_v8(ctc, CUDNN_DATA_FLOAT, CUDNN_LOSS_NORMALIZATION_SOFTMAX, CUDNN_PROPAGATE_NAN, 33), "ctc");
    t = CUDNN_DATA_INT8;
    ok(cudnnGetCTCLossDescriptor(ctc, &t), "ctc");
    check(t == CUDNN_DATA_FLOAT, "ctc descriptor");
    ok(cudnnGetCTCLossDescriptorEx(ctc, &t, &lm, &n), "ctc");
    check(lm == CUDNN_LOSS_NORMALIZATION_SOFTMAX && n == CUDNN_PROPAGATE_NAN, "ctc descriptor, Ex");
    ok(cudnnGetCTCLossDescriptor_v8(ctc, &t, &lm, &n, &longest), "ctc");
    check(longest == 33 && lm == CUDNN_LOSS_NORMALIZATION_SOFTMAX, "ctc descriptor, v8");
    Array probs({5, 2, 4});
    ok(cudnnGetCTCLossWorkspaceSize_v8(h, CUDNN_CTC_LOSS_ALGO_DETERMINISTIC, ctc, probs.t, probs.t, &size), "ctc work space");
    cudnnDestroyCTCLossDescriptor(ctc);
    cudnnRNNDescriptor_t rnn;
    cudnnRNNClipMode_t cm;
    double lo = 0, hi = 0;
    ok(cudnnCreateRNNDescriptor(&rnn), "rnn");
    ok(cudnnSetRNNDescriptor_v8(rnn, CUDNN_RNN_ALGO_STANDARD, CUDNN_LSTM, CUDNN_RNN_DOUBLE_BIAS, CUDNN_UNIDIRECTIONAL, CUDNN_LINEAR_INPUT, CUDNN_DATA_FLOAT, CUDNN_DATA_FLOAT, CUDNN_DEFAULT_MATH, 3, 4, 4, 1, nullptr, 0), "rnn");
    ok(cudnnRNNSetClip_v8(rnn, CUDNN_RNN_CLIP_MINMAX, CUDNN_PROPAGATE_NAN, -0.25, 0.75), "clip"); ok(cudnnRNNGetClip_v8(rnn, &cm, &n, &lo, &hi), "clip");
    check(cm == CUDNN_RNN_CLIP_MINMAX && n == CUDNN_PROPAGATE_NAN && lo == -0.25 && hi == 0.75, "clipping");
    is(cudnnRNNSetClip_v8(rnn, CUDNN_RNN_CLIP_MINMAX, CUDNN_PROPAGATE_NAN, 1, 0), CUDNN_STATUS_BAD_PARAM, "clipping to nothing");
    cudnnDestroyRNNDescriptor(rnn);
    Array sb({1, 1, 1}), mv({1, 1, 1}), img({4, 3, 5, 6}, CUDNN_DATA_HALF);
    auto shape = [&](cudnnTensorDescriptor_t d) { ok(cudnnGetTensorNdDescriptor(d, 8, &t, &nb, dims, strides), "shape"); return Dims(dims, dims + nb); };
    ok(cudnnDeriveNormTensorDescriptor(sb.t, mv.t, img.t, CUDNN_NORM_PER_CHANNEL, 1), "derive");
    check(shape(sb.t) == Dims({1, 3, 1, 1}) && t == CUDNN_DATA_FLOAT && shape(mv.t) == Dims({1, 3, 1, 1}), "statistics per channel");
    ok(cudnnDeriveNormTensorDescriptor(sb.t, mv.t, img.t, CUDNN_NORM_PER_ACTIVATION, 1), "derive");
    check(shape(sb.t) == Dims({1, 3, 5, 6}) && shape(mv.t) == Dims({1, 3, 5, 6}), "statistics per activation");
    size_t w1 = 1, w2 = 1, w3 = 1;
    ok(cudnnGetNormalizationForwardTrainingWorkspaceSize(h, CUDNN_NORM_PER_CHANNEL, CUDNN_NORM_OPS_NORM, CUDNN_NORM_ALGO_STANDARD, img.t, nullptr, img.t, sb.t, nullptr, mv.t, &w1, 1), "normalization work space");
    ok(cudnnGetNormalizationBackwardWorkspaceSize(h, CUDNN_NORM_PER_CHANNEL, CUDNN_NORM_OPS_NORM, CUDNN_NORM_ALGO_STANDARD, img.t, img.t, img.t, nullptr, img.t, sb.t, nullptr, mv.t, &w2, 1), "normalization work space");
    ok(cudnnGetNormalizationTrainingReserveSpaceSize(h, CUDNN_NORM_PER_CHANNEL, CUDNN_NORM_OPS_NORM, CUDNN_NORM_ALGO_STANDARD, nullptr, img.t, &w3, 1), "normalization reserve space");
    check(w1 == 0 && w2 == 0 && w3 == 0, "normalization needs no space");

    // creating into nothing
    is(cudnnCreateTensorDescriptor(nullptr), CUDNN_STATUS_BAD_PARAM, "no tensor"); is(cudnnCreateFilterDescriptor(nullptr), CUDNN_STATUS_BAD_PARAM, "no filter");
    is(cudnnCreateConvolutionDescriptor(nullptr), CUDNN_STATUS_BAD_PARAM, "no convolution"); is(cudnnCreatePoolingDescriptor(nullptr), CUDNN_STATUS_BAD_PARAM, "no pooling");
    is(cudnnGetPooling2dForwardOutputDim(nullptr, in.t, v, v, v, v), CUDNN_STATUS_BAD_PARAM, "no pooling to ask");
    is(cudnnGetConvolution2dForwardOutputDim(nullptr, in.t, f.f, v, v, v, v), CUDNN_STATUS_BAD_PARAM, "no convolution to ask");
    is(cudnnGetPooling2dDescriptor(nullptr, &pm, &n, v, v, v, v, v, v), CUDNN_STATUS_BAD_PARAM, "no pooling to read");
}

struct Transform {
    cudnnTensorTransformDescriptor_t t = nullptr;
    Transform() { ok(cudnnCreateTensorTransformDescriptor(&t), "transform"); }
    Transform(const Transform&) = delete;
    ~Transform() { cudnnDestroyTensorTransformDescriptor(t); }
};
void transforms(cudnnHandle_t h) {
    const int32_t before[4] = {0, 1, 1, 0}, after[4] = {1, 0, 2, -1};   // -1 crops
    const uint32_t fold[2] = {2, 3};
    Transform f, u;
    ok(cudnnSetTensorTransformDescriptor(f.t, 4, CUDNN_TENSOR_NHWC, before, after, fold, CUDNN_TRANSFORM_FOLD), "transform");
    int32_t b2[4], a2[4]; uint32_t f2[2]; cudnnTensorFormat_t fmt; cudnnFoldingDirection_t dir;
    ok(cudnnGetTensorTransformDescriptor(f.t, 4, &fmt, b2, a2, f2, &dir), "transform");
    check(fmt == CUDNN_TENSOR_NHWC && dir == CUDNN_TRANSFORM_FOLD && std::equal(b2, b2 + 4, before) && std::equal(a2, a2 + 4, after) && f2[0] == 2 && f2[1] == 3, "transform descriptor");
    Array x({2, 2, 5, 7});
    x.random();
    // N 2 + 1, C (2 + 1) * 6, H (5 + 3) / 2, W (7 - 1) / 3
    const Dims to = {3, 18, 4, 2};
    Array y(to, CUDNN_DATA_FLOAT, channelsLast(to)), made({1, 1, 1});
    size_t bytes = 0;
    ok(cudnnInitTransformDest(f.t, x.t, made.t, &bytes), "transform's result");
    int nb, dims[8], strides[8];
    cudnnDataType_t t;
    ok(cudnnGetTensorNdDescriptor(made.t, 8, &t, &nb, dims, strides), "transform's result");
    check(Dims(dims, dims + nb) == to && Dims(strides, strides + nb) == y.strides && bytes == 3 * 18 * 4 * 2 * 4, "transform's result");
    y.fill({1});
    const Values xv = x.read();
    Values want(static_cast<size_t>(dnntest::count(to)));
    each(to, [&](const Dims& o, int64_t n) {
        const int64_t c = o[1] / 6 - 1, r = o[2] * 2 + o[1] % 6 / 3 - 1, w = o[3] * 3 + o[1] % 3;
        want[n] = 3 + 2 * (o[0] < 2 && c >= 0 && r >= 0 && r < 5 ? xv[((o[0] * 2 + c) * 5 + r) * 7 + w] : 0);
    });
    const float two = 2, three = 3;
    ok(cudnnTransformTensorEx(h, f.t, &two, x.t, x.data(), &three, y.t, y.data()), "fold");
    same(y.read(), want, 1e-6, "padded and folded");
    // unfolding, then cropping, is the way back
    const int32_t ub[4] = {0, 0, -1, 0}, ua[4] = {0, 0, -2, 0}, none[4] = {0, 0, 0, 0}, fa[4] = {0, 0, 2, 0}, fb[4] = {0, 0, 1, 0};
    const uint32_t f3[2] = {2, 7};
    ok(cudnnSetTensorTransformDescriptor(f.t, 4, CUDNN_TENSOR_NCHW, fb, fa, f3, CUDNN_TRANSFORM_FOLD), "transform");
    ok(cudnnSetTensorTransformDescriptor(u.t, 4, CUDNN_TENSOR_NCHW, ub, ua, f3, CUDNN_TRANSFORM_UNFOLD), "transform");
    Array folded({2, 28, 4, 1}), back({2, 2, 5, 7});
    ok(cudnnTransformTensorEx(h, f.t, &kOne, x.t, x.data(), &kZero, folded.t, folded.data()), "fold"); ok(cudnnTransformTensorEx(h, u.t, &kOne, folded.t, folded.data(), &kZero, back.t, back.data()), "unfold");
    same(back.read(), xv, 0, "unfolding undoes folding");
    is(cudnnTransformTensorEx(h, u.t, &kOne, x.t, x.data(), &kZero, back.t, back.data()), CUDNN_STATUS_BAD_PARAM, "channels that cannot be unfolded");
    // filters, half to float
    Filter p({3, 2, 3, 3}, CUDNN_DATA_HALF), q({3, 2, 4, 5}, CUDNN_DATA_FLOAT, true);
    p.random();
    const int32_t tail[4] = {0, 0, 1, 2};
    ok(cudnnSetTensorTransformDescriptor(f.t, 4, CUDNN_TENSOR_NHWC, none, tail, nullptr, CUDNN_TRANSFORM_FOLD), "transform");
    ok(cudnnTransformFilter(h, f.t, &two, p.f, p.data(), &kZero, q.f, q.data()), "transform filter");
    const Values pv = p.read();
    Values fw(static_cast<size_t>(dnntest::count(q.dims)));
    each(q.dims, [&](const Dims& o, int64_t n) { fw[n] = o[2] < 3 && o[3] < 3 ? 2 * pv[((o[0] * 2 + o[1]) * 3 + o[2]) * 3 + o[3]] : 0; });
    same(q.read(), fw, 1e-6, "a padded filter");
}

// A strided backward convolution done on folded data is the plain one.
void folded(cudnnHandle_t h) {
    struct Case { Dims x, w; std::vector<int> pad, str; bool last; };
    for (const Case& k : std::vector<Case>{{{2, 3, 9, 8}, {4, 3, 3, 3}, {0, 0}, {2, 2}, false}, {{1, 2, 10, 7}, {3, 2, 4, 3}, {1, 2}, {3, 2}, true},
                                           {{2, 2, 7, 11}, {2, 2, 5, 2}, {3, 1}, {2, 3}, false}, {{1, 3, 6, 6}, {2, 3, 1, 1}, {0, 0}, {2, 2}, true}}) {
        const Conv c(k.pad, k.str, {1, 1});
        const Dims yd = outputDims(k.x, k.w, c);
        Array dy(yd), dx(k.x), direct(k.x);
        Filter w(k.w);
        dy.random(); w.random();
        Values want(static_cast<size_t>(dnntest::count(k.x)), 0);
        const Values g = dy.read(), wv = w.read();
        products(k.x, k.w, c, [&](int64_t o, int64_t i, int64_t t) { want[i] += g[o] * wv[t]; });
        ok(cudnnConvolutionBackwardData(h, &kOne, w.f, w.data(), dy.t, dy.data(), c.c, CUDNN_CONVOLUTION_BWD_DATA_ALGO_1, nullptr, 0, &kZero, direct.t, direct.data()), "backward data");
        same(direct.read(), want, 1e-5, "backward data");
        Filter fw({1, 1, 1, 1});
        Array pd({1, 1, 1}), fx({1, 1, 1});
        const Conv fc({0, 0}, {1, 1}, {1, 1});
        Transform tw, td, tx, tu;
        const cudnnTensorFormat_t fmt = k.last ? CUDNN_TENSOR_NHWC : CUDNN_TENSOR_NCHW;
        if (!ok(cudnnGetFoldedConvBackwardDataDescriptors(h, w.f, dy.t, c.c, dx.t, fmt, fw.f, pd.t, fc.c, fx.t, tw.t, td.t, tx.t, tu.t), "folded descriptors")) continue;
        size_t nw = 0, nd = 0, nx = 0;
        cudnnGetFilterSizeInBytes(fw.f, &nw); cudnnGetTensorSizeInBytes(pd.t, &nd); cudnnGetTensorSizeInBytes(fx.t, &nx);
        std::vector<float> mw(nw / 4), md(nd / 4), mx(nx / 4);
        ok(cudnnTransformFilter(h, tw.t, &kOne, w.f, w.data(), &kZero, fw.f, mw.data()), "fold the filter");
        ok(cudnnTransformTensorEx(h, td.t, &kOne, dy.t, dy.data(), &kZero, pd.t, md.data()), "pad the gradient");
        ok(cudnnConvolutionBackwardData(h, &kOne, fw.f, mw.data(), pd.t, md.data(), fc.c, CUDNN_CONVOLUTION_BWD_DATA_ALGO_1, nullptr, 0, &kZero, fx.t, mx.data()), "folded backward data");
        ok(cudnnTransformTensorEx(h, tu.t, &kOne, fx.t, mx.data(), &kZero, dx.t, dx.data()), "unfold the result");
        same(dx.read(), want, 1e-5, "folded backward data");
        // folding a gradient gives what unfolds to it
        std::vector<float> again(mx.size());
        Array round(k.x);
        ok(cudnnTransformTensorEx(h, tx.t, &kOne, dx.t, dx.data(), &kZero, fx.t, again.data()), "fold the result"); ok(cudnnTransformTensorEx(h, tu.t, &kOne, fx.t, again.data(), &kZero, round.t, round.data()), "unfold it");
        same(round.read(), dx.read(), 0, "folding undoes unfolding");
    }
}

void convolutions(cudnnHandle_t h) {
    int most = 0;
    ok(cudnnGetConvolutionForwardAlgorithmMaxCount(h, &most), "algorithms"); check(most == CUDNN_CONVOLUTION_FWD_ALGO_COUNT, "forward algorithms");
    ok(cudnnGetConvolutionBackwardDataAlgorithmMaxCount(h, &most), "algorithms"); check(most == CUDNN_CONVOLUTION_BWD_DATA_ALGO_COUNT, "backward data algorithms");
    ok(cudnnGetConvolutionBackwardFilterAlgorithmMaxCount(h, &most), "algorithms"); check(most == CUDNN_CONVOLUTION_BWD_FILTER_ALGO_COUNT, "backward filter algorithms");
    struct Case { Dims x, w; std::vector<int> pad, str, dil; int groups; bool last; };
    for (const Case& k : std::vector<Case>{{{2, 4, 9, 8}, {6, 4, 3, 3}, {1, 1}, {1, 1}, {1, 1}, 1, false}, {{2, 4, 6, 7}, {4, 2, 3, 2}, {1, 0}, {2, 1}, {1, 2}, 2, true},
                                           {{1, 3, 5, 5}, {4, 3, 1, 1}, {0, 0}, {1, 1}, {1, 1}, 1, true}, {{2, 2, 4, 5, 6}, {3, 2, 2, 3, 3}, {0, 1, 1}, {1, 2, 1}, {1, 1, 1}, 1, false}}) {
        const std::string what = "convolution of " + std::to_string(k.x[2]) + "x" + std::to_string(k.x[3]);
        const Conv c(k.pad, k.str, k.dil, k.groups);
        const Dims yd = outputDims(k.x, k.w, c);
        auto layout = [&](const Dims& d) { return k.last ? channelsLast(d) : packed(d); };
        Array x(k.x, CUDNN_DATA_FLOAT, layout(k.x)), y(yd, CUDNN_DATA_FLOAT, layout(yd)), dy(yd, CUDNN_DATA_FLOAT, layout(yd)), dx(k.x, CUDNN_DATA_FLOAT, layout(k.x));
        Filter w(k.w, CUDNN_DATA_FLOAT, k.last), dw(k.w, CUDNN_DATA_FLOAT, k.last);
        x.random(); w.random(); dy.random();
        const Values xv = x.read(), wv = w.read(), gv = dy.read(), yv = convolved(xv, k.x, wv, k.w, c);
        Values gx(xv.size(), 0), gw(wv.size(), 0);
        products(k.x, k.w, c, [&](int64_t o, int64_t i, int64_t t) { gx[i] += gv[o] * wv[t]; gw[t] += gv[o] * xv[i]; });
        // every algorithm of every list works and gives the result
        std::vector<cudnnConvolutionFwdAlgoPerf_t> fp(CUDNN_CONVOLUTION_FWD_ALGO_COUNT);
        std::vector<cudnnConvolutionBwdDataAlgoPerf_t> dp(CUDNN_CONVOLUTION_BWD_DATA_ALGO_COUNT);
        std::vector<cudnnConvolutionBwdFilterAlgoPerf_t> wp(CUDNN_CONVOLUTION_BWD_FILTER_ALGO_COUNT);
        for (int way = 0; way < 3; ++way) {
            int nf = 0, nd = 0, nw = 0;
            const int mf = static_cast<int>(fp.size()), md = static_cast<int>(dp.size()), mw = static_cast<int>(wp.size());
            if (way == 0) {
                ok(cudnnGetConvolutionForwardAlgorithm_v7(h, x.t, w.f, c.c, y.t, mf, &nf, fp.data()), what); ok(cudnnGetConvolutionBackwardDataAlgorithm_v7(h, w.f, dy.t, c.c, dx.t, md, &nd, dp.data()), what);
                ok(cudnnGetConvolutionBackwardFilterAlgorithm_v7(h, x.t, dy.t, c.c, dw.f, mw, &nw, wp.data()), what);
            } else if (way == 1) {
                ok(cudnnFindConvolutionForwardAlgorithm(h, x.t, w.f, c.c, y.t, mf, &nf, fp.data()), what); ok(cudnnFindConvolutionBackwardDataAlgorithm(h, w.f, dy.t, c.c, dx.t, md, &nd, dp.data()), what);
                ok(cudnnFindConvolutionBackwardFilterAlgorithm(h, x.t, dy.t, c.c, dw.f, mw, &nw, wp.data()), what);
            } else {
                ok(cudnnFindConvolutionForwardAlgorithmEx(h, x.t, x.data(), w.f, w.data(), c.c, y.t, y.data(), mf, &nf, fp.data(), nullptr, 0), what);
                ok(cudnnFindConvolutionBackwardDataAlgorithmEx(h, w.f, w.data(), dy.t, dy.data(), c.c, dx.t, dx.data(), md, &nd, dp.data(), nullptr, 0), what);
                ok(cudnnFindConvolutionBackwardFilterAlgorithmEx(h, x.t, x.data(), dy.t, dy.data(), c.c, dw.f, dw.data(), mw, &nw, wp.data(), nullptr, 0), what);
                same(y.read(), yv, 1e-5, what + ", measured on the caller's data");
            }
            check(nf >= 1 && nd >= 1 && nw >= 1 && nf <= mf && nd <= md && nw <= mw, what + ": at least one algorithm");
            for (int i = 0; i < nf; ++i) {
                size_t bytes = 1;
                check(fp[i].status == CUDNN_STATUS_SUCCESS && (way == 0 || fp[i].time >= 0) && (way == 0 || i == 0 || fp[i].time >= fp[i - 1].time), what + ": listed by time");
                ok(cudnnGetConvolutionForwardWorkspaceSize(h, x.t, w.f, c.c, y.t, fp[i].algo, &bytes), what);
                check(bytes == fp[i].memory, what + ": work space");
                y.fill({7});
                ok(cudnnConvolutionForward(h, &kOne, x.t, x.data(), w.f, w.data(), c.c, fp[i].algo, nullptr, 0, &kZero, y.t, y.data()), what);
                same(y.read(), yv, 1e-5, what);
            }
            for (int i = 0; i < nd; ++i) {
                size_t bytes = 1;
                ok(cudnnGetConvolutionBackwardDataWorkspaceSize(h, w.f, dy.t, c.c, dx.t, dp[i].algo, &bytes), what);
                check(bytes == dp[i].memory && dp[i].status == CUDNN_STATUS_SUCCESS, what + ": work space");
                ok(cudnnConvolutionBackwardData(h, &kOne, w.f, w.data(), dy.t, dy.data(), c.c, dp[i].algo, nullptr, 0, &kZero, dx.t, dx.data()), what);
                same(dx.read(), gx, 1e-5, what + ", backward data");
            }
            for (int i = 0; i < nw; ++i) {
                size_t bytes = 1;
                ok(cudnnGetConvolutionBackwardFilterWorkspaceSize(h, x.t, dy.t, c.c, dw.f, wp[i].algo, &bytes), what);
                check(bytes == wp[i].memory && wp[i].status == CUDNN_STATUS_SUCCESS, what + ": work space");
                ok(cudnnConvolutionBackwardFilter(h, &kOne, x.t, x.data(), dy.t, dy.data(), c.c, wp[i].algo, nullptr, 0, &kZero, dw.f, dw.data()), what);
                same(dw.read(), gw, 1e-5, what + ", backward filter");
            }
            int one = 0;
            ok(cudnnGetConvolutionForwardAlgorithm_v7(h, x.t, w.f, c.c, y.t, 1, &one, fp.data()), what);
            check(one == 1, what + ": no more algorithms than asked for");
        }
        is(cudnnGetConvolutionForwardAlgorithm_v7(h, x.t, w.f, c.c, x.t, 1, &most, fp.data()), CUDNN_STATUS_BAD_PARAM, what + ", an output of another size");

        // with a bias, another tensor and an activation
        Array z(yd), bias({1, k.w[0], 1, 1}), db({1, k.w[0], 1, 1});
        z.random(); bias.random();
        const Act relu(CUDNN_ACTIVATION_RELU);
        const float a1 = 0.5f, a2 = -1.5f;
        const Values zv = z.read(), bv = bias.read();
        const size_t cells = yv.size() / static_cast<size_t>(yd[0] * yd[1]);
        Values fused(yv.size()), linear(yv.size()), sums(bv.size(), 0);
        for (size_t i = 0; i < yv.size(); ++i) {
            const size_t ch = i / cells % bv.size();
            fused[i] = std::max(0.0, 0.5 * yv[i] - 1.5 * zv[i] + bv[ch]);
            linear[i] = 0.5 * yv[i];
            sums[ch] += gv[i];
        }
        ok(cudnnConvolutionBiasActivationForward(h, &a1, x.t, x.data(), w.f, w.data(), c.c, CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM, nullptr, 0, &a2, z.t, z.data(), bias.t, bias.data(), relu.a, y.t, y.data()), what + ", fused");
        same(y.read(), fused, 1e-5, what + ", fused");
        const Act identity(CUDNN_ACTIVATION_IDENTITY);
        ok(cudnnConvolutionBiasActivationForward(h, &a1, x.t, x.data(), w.f, w.data(), c.c, CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM, nullptr, 0, &kZero, z.t, z.data(), nullptr, nullptr, identity.a, y.t, y.data()), what + ", alone");
        same(y.read(), linear, 1e-5, what + ", fused with nothing");
        db.fill({2});
        ok(cudnnConvolutionBackwardBias(h, &a1, dy.t, dy.data(), &a2, db.t, db.data()), what + ", bias gradient");
        for (double& s : sums) s = 0.5 * s - 3;
        same(db.read(), sums, 1e-5, what + ", bias gradient");
    }

    // int8, every value rounded and saturated
    {
        const Conv c({1, 0}, {1, 1}, {1, 1});
        const Dims xd = {1, 3, 4, 5}, wd = {2, 3, 3, 3}, yd = outputDims(xd, wd, c);
        Array x(xd, CUDNN_DATA_INT8), z(yd, CUDNN_DATA_INT8), y(yd, CUDNN_DATA_INT8), bias({1, 2, 1, 1});
        Filter w(wd, CUDNN_DATA_INT8);
        x.random(120); w.random(120); z.random(100); bias.random(30);
        const Act relu(CUDNN_ACTIVATION_RELU);
        const float a1 = 1.0f / 256, a2 = 0.5f;
        const Values yv = convolved(x.read(), xd, w.read(), wd, c), zv = z.read(), bv = bias.read();
        Values want(yv.size());
        for (size_t i = 0; i < yv.size(); ++i) want[i] = std::min(127.0, std::nearbyint(std::max(0.0, yv[i] / 256 + zv[i] / 2 + bv[i / (yv.size() / 2)])));
        ok(cudnnConvolutionBiasActivationForward(h, &a1, x.t, x.data(), w.f, w.data(), c.c, CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM, nullptr, 0, &a2, z.t, z.data(), bias.t, bias.data(), relu.a, y.t, y.data()), "int8, fused");
        same(y.read(), want, 0, "int8, fused");
        check(*std::max_element(want.begin(), want.end()) == 127, "int8, fused: some value saturates");
    }

    // the convolution as a matrix product
    {
        const Conv c({1, 2}, {2, 1}, {1, 2});
        const Dims xd = {2, 3, 6, 7}, wd = {4, 3, 3, 2}, yd = outputDims(xd, wd, c);
        Array x(xd, CUDNN_DATA_FLOAT, channelsLast(xd));
        Filter w(wd);
        x.random(); w.random();
        const int64_t rows = yd[0] * yd[2] * yd[3], columns = 3 * 3 * 2;
        std::vector<float> col(static_cast<size_t>(rows * columns));
        ok(cudnnIm2Col(h, x.t, x.data(), w.f, c.c, col.data()), "im2col");
        const Values wv = w.read(), yv = convolved(x.read(), xd, wv, wd, c);
        Values got(yv.size(), 0);
        each(yd, [&](const Dims& o, int64_t n) { const int64_t r = (o[0] * yd[2] + o[2]) * yd[3] + o[3]; for (int64_t k = 0; k < columns; ++k) got[n] += col[static_cast<size_t>(k * rows + r)] * wv[o[1] * columns + k]; });
        same(got, yv, 1e-5, "im2col");
    }

    // a reordered int8x32 filter convolves like the one it was made from
    {
        const int xd[4] = {1, 1, 4, 4}, wd[4] = {32, 1, 3, 3}, yd[4] = {1, 1, 2, 2};
        cudnnTensorDescriptor_t xt, yt;
        cudnnFilterDescriptor_t wt;
        cudnnCreateTensorDescriptor(&xt); cudnnCreateTensorDescriptor(&yt); cudnnCreateFilterDescriptor(&wt);
        ok(cudnnSetTensorNdDescriptorEx(xt, CUDNN_TENSOR_NCHW_VECT_C, CUDNN_DATA_INT8x32, 4, xd), "int8x32"); ok(cudnnSetTensorNdDescriptorEx(yt, CUDNN_TENSOR_NCHW_VECT_C, CUDNN_DATA_INT8x32, 4, yd), "int8x32");
        ok(cudnnSetFilterNdDescriptor(wt, CUDNN_DATA_INT8x32, CUDNN_TENSOR_NCHW_VECT_C, 4, wd), "int8x32");
        std::vector<int8_t> x(16 * 32), w(32 * 9 * 32), w2(w.size()), y(4 * 32), y2(4 * 32);
        for (int8_t& v : x) v = static_cast<int8_t>(rnd() * 90);
        for (int8_t& v : w) v = static_cast<int8_t>(rnd() * 90);
        std::vector<float> b(32), b2(32);
        for (float& v : b) v = static_cast<float>(rnd() * 20);
        ok(cudnnReorderFilterAndBias(h, wt, CUDNN_DEFAULT_REORDER, w.data(), w2.data(), 1, b.data(), b2.data()), "reorder");
        const Array bt({1, 32, 1, 1});
        const Act relu(CUDNN_ACTIVATION_RELU);
        const float a1 = 1.0f / 1024;
        for (int again = 0; again < 2; ++again) {
            const Conv c({0, 0}, {1, 1}, {1, 1});
            ok(cudnnSetConvolutionReorderType(c.c, again ? CUDNN_NO_REORDER : CUDNN_DEFAULT_REORDER), "reorder type");
            ok(cudnnConvolutionBiasActivationForward(h, &a1, xt, x.data(), wt, again ? w2.data() : w.data(), c.c, CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM, nullptr, 0, &kZero, nullptr, nullptr, bt.t, again ? b2.data() : b.data(), relu.a, yt, again ? y2.data() : y.data()), "int8x32");
        }
        check(y == y2 && std::any_of(y.begin(), y.end(), [](int8_t v) { return v != 0; }), "a reordered filter gives the same");
        // one output value by hand: channel 5 at (1, 0)
        double s = 0;
        for (int r = 0; r < 3; ++r) for (int q = 0; q < 3; ++q) for (int v = 0; v < 32; ++v) s += double(x[((1 + r) * 4 + q) * 32 + v]) * w[(5 * 9 + r * 3 + q) * 32 + v];
        check(y[2 * 32 + 5] == std::min(127.0, std::nearbyint(std::max(0.0, s / 1024 + b[5]))), "int8x32 by hand");
        Filter plain({2, 2, 3, 3});
        is(cudnnReorderFilterAndBias(h, plain.f, CUDNN_DEFAULT_REORDER, plain.data(), plain.data(), 0, nullptr, nullptr), CUDNN_STATUS_NOT_SUPPORTED, "reordering a float filter");
        cudnnDestroyTensorDescriptor(xt); cudnnDestroyTensorDescriptor(yt); cudnnDestroyFilterDescriptor(wt);
    }
}

// Batch normalization with an addition and an activation.
void batchNormEx(cudnnHandle_t h) {
    const Dims d = {3, 2, 4, 3}, sd = {1, 2, 1, 1};
    const int64_t N = 72, cells = 12, m = 36;
    Array x(d), z(d), y(d), g(d), dx(d), dz(d), sc(sd), bi(sd), rm(sd), rv(sd), sm(sd), si(sd), ds(sd), db(sd);
    x.random(2); z.random(); g.random(); sc.random(); bi.random(); rm.fill({0.5}); rv.fill({2});
    const double eps = 1e-3, f = 0.3;
    const Act tanh(CUDNN_ACTIVATION_TANH);
    const Values gv = g.read();
    auto forward = [&](const Values& xv, const Values& s, const Values& b, const Values& zv, Values* mean, Values* var) {
        Values o(static_cast<size_t>(N));
        for (int c = 0; c < 2; ++c) {
            double mu = 0, v = 0;
            for (int64_t i = 0; i < N; ++i) if (i / cells % 2 == c) mu += xv[i] / m;
            for (int64_t i = 0; i < N; ++i) if (i / cells % 2 == c) v += (xv[i] - mu) * (xv[i] - mu) / m;
            for (int64_t i = 0; i < N; ++i) if (i / cells % 2 == c) o[i] = std::tanh(s[c] * (xv[i] - mu) / std::sqrt(v + eps) + b[c] + zv[i]);
            if (mean) { mean->push_back(mu); var->push_back(v); }
        }
        return o;
    };
    const Values xv = x.read(), zv = z.read(), sv = sc.read(), bv = bi.read();
    Values mean, var;
    const Values want = forward(xv, sv, bv, zv, &mean, &var);
    const cudnnBatchNormOps_t ops = CUDNN_BATCHNORM_OPS_BN_ADD_ACTIVATION;
    size_t w1 = 1, w2 = 1, w3 = 1;
    ok(cudnnGetBatchNormalizationForwardTrainingExWorkspaceSize(h, CUDNN_BATCHNORM_SPATIAL, ops, x.t, z.t, y.t, sc.t, tanh.a, &w1), "Ex work space");
    ok(cudnnGetBatchNormalizationBackwardExWorkspaceSize(h, CUDNN_BATCHNORM_SPATIAL, ops, x.t, y.t, g.t, dz.t, dx.t, sc.t, tanh.a, &w2), "Ex work space");
    ok(cudnnGetBatchNormalizationTrainingExReserveSpaceSize(h, CUDNN_BATCHNORM_SPATIAL, ops, tanh.a, x.t, &w3), "Ex reserve space");
    std::vector<char> work(std::max({w1, w2, size_t(1)})), reserve(std::max(w3, size_t(1)));
    ok(cudnnBatchNormalizationForwardTrainingEx(h, CUDNN_BATCHNORM_SPATIAL, ops, &kOne, &kZero, x.t, x.data(), z.t, z.data(), y.t, y.data(), sc.t, sc.data(), bi.data(), f, rm.data(), rv.data(), eps,
                                               sm.data(), si.data(), tanh.a, work.data(), w1, reserve.data(), w3), "Ex forward");
    same(y.read(), want, 1e-6, "Ex forward");
    Values run, runVar, inv;
    for (int c = 0; c < 2; ++c) { run.push_back(0.35 + f * mean[c]); runVar.push_back(1.4 + f * var[c] * m / (m - 1)); inv.push_back(1 / std::sqrt(var[c] + eps)); }
    same(rm.read(), run, 1e-6, "Ex running mean"); same(rv.read(), runVar, 1e-6, "Ex running variance"); same(sm.read(), mean, 1e-6, "Ex saved mean"); same(si.read(), inv, 1e-6, "Ex saved deviation");
    ok(cudnnBatchNormalizationBackwardEx(h, CUDNN_BATCHNORM_SPATIAL, ops, &kOne, &kZero, &kOne, &kZero, x.t, x.data(), y.t, y.data(), g.t, g.data(), dz.t, dz.data(), dx.t, dx.data(), sc.t, sc.data(), bi.data(),
                                        ds.data(), db.data(), eps, sm.data(), si.data(), tanh.a, work.data(), w2, reserve.data(), w3), "Ex backward");
    same(dx.read(), slope(xv, [&](const Values& v) { return dot(gv, forward(v, sv, bv, zv, nullptr, nullptr)); }), 1e-5, "Ex dx");
    same(dz.read(), slope(zv, [&](const Values& v) { return dot(gv, forward(xv, sv, bv, v, nullptr, nullptr)); }), 1e-5, "Ex dz");
    same(ds.read(), slope(sv, [&](const Values& v) { return dot(gv, forward(xv, v, bv, zv, nullptr, nullptr)); }), 1e-5, "Ex dscale");
    same(db.read(), slope(bv, [&](const Values& v) { return dot(gv, forward(xv, sv, v, zv, nullptr, nullptr)); }), 1e-5, "Ex dbias");
    is(cudnnBatchNormalizationForwardTrainingEx(h, CUDNN_BATCHNORM_SPATIAL, ops, &kOne, &kZero, x.t, x.data(), z.t, z.data(), y.t, y.data(), sc.t, sc.data(), bi.data(), f, rm.data(), rv.data(), eps,
                                               sm.data(), si.data(), nullptr, nullptr, 0, nullptr, 0), CUDNN_STATUS_BAD_PARAM, "Ex without its activation");
}

// Each value over a power of its neighbours' squares: across channels, or in the image around given means.
void responses(cudnnHandle_t h) {
    cudnnLRNDescriptor_t n;
    ok(cudnnCreateLRNDescriptor(&n), "lrn");
    unsigned size = 0;
    double al = 0, be = 0, kk = 0;
    ok(cudnnSetLRNDescriptor(n, 5, 0.7, 0.75, 1.5), "lrn"); ok(cudnnGetLRNDescriptor(n, &size, &al, &be, &kk), "lrn");
    check(size == 5 && al == 0.7 && be == 0.75 && kk == 1.5, "lrn descriptor");
    is(cudnnSetLRNDescriptor(n, 17, 1, 1, 1), CUDNN_STATUS_BAD_PARAM, "a window too large");
    for (unsigned N : {1u, 3u, 4u, 5u}) {
        const std::string what = "lrn over " + std::to_string(N);
        const Dims d = {2, 7, 3, 2};
        ok(cudnnSetLRNDescriptor(n, N, 0.7, 0.75, 1.5), what);
        Array x(d, CUDNN_DATA_FLOAT, N == 3 ? channelsLast(d) : packed(d)), y(d), g(d), dx(d);
        x.random(2); g.random(); y.fill({1}); dx.fill({1});
        const int back = static_cast<int>(N) / 2, ahead = static_cast<int>(N) - back - 1;
        auto f = [&](const Values& v) {
            Values o(v.size());
            each(d, [&](const Dims& i, int64_t e) {
                double s = 0;
                for (int64_t c = std::max<int64_t>(0, i[1] - back); c <= std::min<int64_t>(6, i[1] + ahead); ++c) { const double q = v[e + (c - i[1]) * 6]; s += q * q; }
                o[e] = v[e] * std::pow(1.5 + 0.7 / N * s, -0.75);
            });
            return o;
        };
        const Values xv = x.read(), gv = g.read();
        Values want = f(xv), grad = slope(xv, [&](const Values& v) { return dot(gv, f(v)); });
        const float two = 2, half = 0.5f;
        for (double& v : want) v = 2 * v + 0.5;
        for (double& v : grad) v = 2 * v + 0.5;
        ok(cudnnLRNCrossChannelForward(h, n, CUDNN_LRN_CROSS_CHANNEL_DIM1, &two, x.t, x.data(), &half, y.t, y.data()), what);
        same(y.read(), want, 1e-6, what);
        ok(cudnnLRNCrossChannelBackward(h, n, CUDNN_LRN_CROSS_CHANNEL_DIM1, &two, y.t, y.data(), g.t, g.data(), x.t, x.data(), &half, dx.t, dx.data()), what + ", backward");
        same(dx.read(), grad, 2e-6, what + ", backward");
    }
    for (const Dims& d : {Dims{2, 2, 6, 5}, Dims{1, 2, 4, 3, 5}}) for (int N : {3, 4}) {
        const std::string what = "divisive normalization, " + std::to_string(d.size() - 2) + "-d over " + std::to_string(N);
        ok(cudnnSetLRNDescriptor(n, static_cast<unsigned>(N), 0.9, 0.5, 1), what);
        Array x(d, CUDNN_DATA_FLOAT, N == 4 ? channelsLast(d) : packed(d)), mean(d, CUDNN_DATA_FLOAT, x.strides), y(d), g(d, CUDNN_DATA_FLOAT, x.strides), dx(d), dm(d);
        x.random(2); mean.random(); g.random();
        std::vector<char> t1(x.memory.size() * 8), t2(t1.size());
        auto f = [&](const Values& v, const Values& mu) {
            Values o(v.size());
            each(d, [&](const Dims& i, int64_t e) {
                double s = 0;
                each(Dims(d.size() - 2, N), [&](const Dims& w, int64_t) {
                    int64_t p = i[0] * d[1] + i[1];
                    for (size_t a = 2; a < d.size(); ++a) { const int64_t q = i[a] - N / 2 + w[a - 2]; if (q < 0 || q >= d[a]) return; p = p * d[a] + q; }
                    s += (v[p] - mu[p]) * (v[p] - mu[p]);
                });
                o[e] = v[e] / std::sqrt(1 + 0.9 / std::pow(N, static_cast<double>(d.size() - 2)) * s);
            });
            return o;
        };
        const Values xv = x.read(), mv = mean.read(), gv = g.read();
        ok(cudnnDivisiveNormalizationForward(h, n, CUDNN_DIVNORM_PRECOMPUTED_MEANS, &kOne, x.t, x.data(), mean.data(), t1.data(), t2.data(), &kZero, y.t, y.data()), what);
        same(y.read(), f(xv, mv), 1e-6, what);
        ok(cudnnDivisiveNormalizationBackward(h, n, CUDNN_DIVNORM_PRECOMPUTED_MEANS, &kOne, x.t, x.data(), mean.data(), g.data(), t1.data(), t2.data(), &kZero, dx.t, dx.data(), dm.data()), what + ", backward");
        same(dx.read(), slope(xv, [&](const Values& v) { return dot(gv, f(v, mv)); }), 2e-6, what + ", dx");
        same(dm.read(), slope(mv, [&](const Values& v) { return dot(gv, f(xv, v)); }), 2e-6, what + ", dmeans");
        ok(cudnnDivisiveNormalizationForward(h, n, CUDNN_DIVNORM_PRECOMPUTED_MEANS, &kOne, x.t, x.data(), nullptr, nullptr, nullptr, &kZero, y.t, y.data()), what + ", no means");
        same(y.read(), f(xv, Values(xv.size(), 0)), 1e-6, what + ", no means");
    }
    cudnnDestroyLRNDescriptor(n);
}

struct Fused {
    cudnnFusedOpsConstParamPack_t c = nullptr;
    cudnnFusedOpsVariantParamPack_t v = nullptr;
    cudnnFusedOpsPlan_t p = nullptr;
    cudnnHandle_t h;
    Fused(cudnnHandle_t handle, cudnnFusedOps_t o) : h(handle) { ok(cudnnCreateFusedOpsConstParamPack(&c, o), "constant pack"); ok(cudnnCreateFusedOpsVariantParamPack(&v, o), "variant pack"); ok(cudnnCreateFusedOpsPlan(&p, o), "plan"); }
    Fused(const Fused&) = delete;
    ~Fused() { cudnnDestroyFusedOpsConstParamPack(c); cudnnDestroyFusedOpsVariantParamPack(v); cudnnDestroyFusedOpsPlan(p); }
    void set(cudnnFusedOpsConstParamLabel_t l, const void* q) { ok(cudnnSetFusedOpsConstParamPackAttribute(c, l, q), "constant " + std::to_string(l)); }
    // a pointer the plan is made for, and the pointer
    void pointer(cudnnFusedOpsConstParamLabel_t l, cudnnFusedOpsVariantParamLabel_t w, Tensor& t) {
        const cudnnFusedOpsPointerPlaceHolder_t how = CUDNN_PTR_ELEM_ALIGNED;
        set(l, &how);
        ok(cudnnSetFusedOpsVariantParamPackAttribute(v, w, t.data()), "pointer");
    }
    template <typename T> void scalar(cudnnFusedOpsVariantParamLabel_t l, T value) { ok(cudnnSetFusedOpsVariantParamPackAttribute(v, l, &value), "scalar"); }
    cudnnStatus_t make() { size_t w = 1; const cudnnStatus_t s = cudnnMakeFusedOpsPlan(h, p, c, &w); if (!s) scalar(CUDNN_SCALAR_SIZE_T_WORKSPACE_SIZE_IN_BYTES, w); return s; }
    cudnnStatus_t run() { return cudnnFusedOpsExecute(h, p, v); }
};
void fusedOps(cudnnHandle_t h) {
    const Conv cv({1, 1}, {1, 1}, {1, 1});
    const Dims xd = {2, 3, 5, 4}, wd = {4, 3, 3, 3}, yd = outputDims(xd, wd, cv);
    Array x(xd, CUDNN_DATA_FLOAT, channelsLast(xd)), y(yd), eq({1, 3, 1, 1}), es({1, 3, 1, 1}), eb({1, 3, 1, 1}), stat({1, 4, 1, 1}), sum({1, 4, 1, 1}), sq({1, 4, 1, 1});
    Filter w(wd), dw(wd);
    x.random(); w.random(); es.random(2); eb.random();
    const Act relu(CUDNN_ACTIVATION_RELU);
    Values in = x.read();
    const Values ev = es.read(), bv = eb.read(), wv = w.read();
    for (size_t i = 0; i < in.size(); ++i) in[i] = std::max(0.0, in[i] * ev[i / 20 % 3] + bv[i / 20 % 3]);
    const Values yv = convolved(in, xd, wv, wd, cv);
    Values s1(4, 0), s2(4, 0);
    for (size_t i = 0; i < yv.size(); ++i) { s1[i / 20 % 4] += yv[i]; s2[i / 20 % 4] += yv[i] * yv[i]; }
    {
        Fused f(h, CUDNN_FUSED_SCALE_BIAS_ACTIVATION_CONV_BNSTATS);
        is(f.run(), CUDNN_STATUS_BAD_PARAM, "a plan not made");
        is(f.make(), CUDNN_STATUS_BAD_PARAM, "an empty constant pack");
        const cudnnBatchNormMode_t mode = CUDNN_BATCHNORM_SPATIAL;
        f.set(CUDNN_PARAM_XDESC, x.t); f.set(CUDNN_PARAM_BN_MODE, &mode); f.set(CUDNN_PARAM_BN_EQSCALEBIAS_DESC, eq.t); f.set(CUDNN_PARAM_ACTIVATION_DESC, relu.a);
        f.set(CUDNN_PARAM_CONV_DESC, cv.c); f.set(CUDNN_PARAM_WDESC, w.f); f.set(CUDNN_PARAM_YDESC, y.t); f.set(CUDNN_PARAM_YSTATS_DESC, stat.t);
        f.pointer(CUDNN_PARAM_XDATA_PLACEHOLDER, CUDNN_PTR_XDATA, x); f.pointer(CUDNN_PARAM_BN_EQSCALE_PLACEHOLDER, CUDNN_PTR_BN_EQSCALE, es); f.pointer(CUDNN_PARAM_BN_EQBIAS_PLACEHOLDER, CUDNN_PTR_BN_EQBIAS, eb);
        f.pointer(CUDNN_PARAM_WDATA_PLACEHOLDER, CUDNN_PTR_WDATA, w); f.pointer(CUDNN_PARAM_YDATA_PLACEHOLDER, CUDNN_PTR_YDATA, y); f.pointer(CUDNN_PARAM_YSUM_PLACEHOLDER, CUDNN_PTR_YSUM, sum);
        f.pointer(CUDNN_PARAM_YSQSUM_PLACEHOLDER, CUDNN_PTR_YSQSUM, sq);
        ok(f.make(), "fused convolution"); ok(f.run(), "fused convolution");
        same(y.read(), yv, 1e-5, "fused convolution"); same(sum.read(), s1, 1e-4, "its sums"); same(sq.read(), s2, 1e-4, "its sums of squares");
        // the pack gives back copies
        Array copy({1, 1, 1});
        int none = 9, nb, dims[8], strides[8];
        cudnnDataType_t t;
        ok(cudnnGetFusedOpsConstParamPackAttribute(f.c, CUDNN_PARAM_XDESC, copy.t, &none), "x of the pack");
        ok(cudnnGetTensorNdDescriptor(copy.t, 8, &t, &nb, dims, strides), "x of the pack");
        check(none == 0 && Dims(dims, dims + nb) == xd && Dims(strides, strides + nb) == x.strides, "x of the pack");
        ok(cudnnGetFusedOpsConstParamPackAttribute(f.c, CUDNN_PARAM_ZDESC, copy.t, &none), "z of the pack");
        check(none == 1, "z was never set");
        cudnnFusedOpsPointerPlaceHolder_t how = CUDNN_PTR_NULL;
        ok(cudnnGetFusedOpsConstParamPackAttribute(f.c, CUDNN_PARAM_XDATA_PLACEHOLDER, &how, &none), "placeholder");
        check(none == 0 && how == CUDNN_PTR_ELEM_ALIGNED, "placeholder");
        void* q = nullptr;
        ok(cudnnGetFusedOpsVariantParamPackAttribute(f.v, CUDNN_PTR_WDATA, &q), "pointer of the pack");
        check(q == w.data(), "pointer of the pack");
        ok(cudnnSetFusedOpsVariantParamPackAttribute(f.v, CUDNN_PTR_WDATA, nullptr), "pointer");
        is(f.run(), CUDNN_STATUS_BAD_PARAM, "a pointer missing");
        ok(cudnnSetFusedOpsVariantParamPackAttribute(f.v, CUDNN_PTR_WDATA, w.data()), "pointer");
        const cudnnFusedOpsPointerPlaceHolder_t aligned = CUDNN_PTR_16B_ALIGNED;
        f.set(CUDNN_PARAM_YDATA_PLACEHOLDER, &aligned);
        y.memory.resize(y.memory.size() + 2);
        const uintptr_t base = reinterpret_cast<uintptr_t>(y.data());
        ok(cudnnSetFusedOpsVariantParamPackAttribute(f.v, CUDNN_PTR_YDATA, reinterpret_cast<void*>(base + (base % 16 ? 0 : 8))), "pointer");
        ok(f.make(), "aligned");
        is(f.run(), CUDNN_STATUS_BAD_PARAM, "a pointer not aligned as promised");
    }
    {
        Array dy(yd);
        dy.random();
        Fused f(h, CUDNN_FUSED_SCALE_BIAS_ACTIVATION_WGRAD);
        f.set(CUDNN_PARAM_XDESC, x.t); f.set(CUDNN_PARAM_BN_EQSCALEBIAS_DESC, eq.t); f.set(CUDNN_PARAM_ACTIVATION_DESC, relu.a); f.set(CUDNN_PARAM_CONV_DESC, cv.c);
        f.set(CUDNN_PARAM_DWDESC, dw.f); f.set(CUDNN_PARAM_DYDESC, dy.t);
        f.pointer(CUDNN_PARAM_XDATA_PLACEHOLDER, CUDNN_PTR_XDATA, x); f.pointer(CUDNN_PARAM_BN_EQSCALE_PLACEHOLDER, CUDNN_PTR_BN_EQSCALE, es); f.pointer(CUDNN_PARAM_BN_EQBIAS_PLACEHOLDER, CUDNN_PTR_BN_EQBIAS, eb);
        f.pointer(CUDNN_PARAM_DYDATA_PLACEHOLDER, CUDNN_PTR_DYDATA, dy); f.pointer(CUDNN_PARAM_DWDATA_PLACEHOLDER, CUDNN_PTR_DWDATA, dw);
        ok(f.make(), "fused filter gradient"); ok(f.run(), "fused filter gradient");
        const Values g = dy.read();
        Values want(wv.size(), 0);
        products(xd, wd, cv, [&](int64_t o, int64_t i, int64_t t) { want[t] += g[o] * in[i]; });
        same(dw.read(), want, 1e-5, "fused filter gradient");
    }
    // the statistics of y into the scale and bias the next convolution takes
    Array sc({1, 4, 1, 1}), bi({1, 4, 1, 1}), rm({1, 4, 1, 1}), rv({1, 4, 1, 1}), sm({1, 4, 1, 1}), si({1, 4, 1, 1}), qs({1, 4, 1, 1}), qb({1, 4, 1, 1});
    sc.random(); bi.random(); rm.fill({1}); rv.fill({2});
    const Values scv = sc.read(), biv = bi.read();
    const double eps = 1e-3, factor = 0.25, m = 40;
    for (const cudnnFusedOps_t o : {CUDNN_FUSED_BN_FINALIZE_STATISTICS_TRAINING, CUDNN_FUSED_BN_FINALIZE_STATISTICS_INFERENCE}) {
        const bool training = o == CUDNN_FUSED_BN_FINALIZE_STATISTICS_TRAINING;
        const std::string what = training ? "statistics, training" : "statistics, inference";
        Fused f(h, o);
        f.set(CUDNN_PARAM_BN_SCALEBIAS_MEANVAR_DESC, sc.t); f.set(CUDNN_PARAM_BN_EQSCALEBIAS_DESC, qs.t);
        f.pointer(CUDNN_PARAM_BN_SCALE_PLACEHOLDER, CUDNN_PTR_BN_SCALE, sc); f.pointer(CUDNN_PARAM_BN_BIAS_PLACEHOLDER, CUDNN_PTR_BN_BIAS, bi); f.pointer(CUDNN_PARAM_BN_RUNNING_MEAN_PLACEHOLDER, CUDNN_PTR_BN_RUNNING_MEAN, rm);
        f.pointer(CUDNN_PARAM_BN_RUNNING_VAR_PLACEHOLDER, CUDNN_PTR_BN_RUNNING_VAR, rv); f.pointer(CUDNN_PARAM_BN_EQSCALE_PLACEHOLDER, CUDNN_PTR_BN_EQSCALE, qs); f.pointer(CUDNN_PARAM_BN_EQBIAS_PLACEHOLDER, CUDNN_PTR_BN_EQBIAS, qb);
        if (training) {
            f.set(CUDNN_PARAM_YSTATS_DESC, stat.t);
            f.pointer(CUDNN_PARAM_YSUM_PLACEHOLDER, CUDNN_PTR_YSUM, sum); f.pointer(CUDNN_PARAM_YSQSUM_PLACEHOLDER, CUDNN_PTR_YSQSUM, sq);
            f.pointer(CUDNN_PARAM_BN_SAVED_MEAN_PLACEHOLDER, CUDNN_PTR_BN_SAVED_MEAN, sm); f.pointer(CUDNN_PARAM_BN_SAVED_INVSTD_PLACEHOLDER, CUDNN_PTR_BN_SAVED_INVSTD, si);
        }
        f.scalar(CUDNN_SCALAR_INT64_T_BN_ACCUMULATION_COUNT, static_cast<int64_t>(m)); f.scalar(CUDNN_SCALAR_DOUBLE_BN_EXP_AVG_FACTOR, factor); f.scalar(CUDNN_SCALAR_DOUBLE_BN_EPSILON, eps);
        double back = 0;
        ok(cudnnGetFusedOpsVariantParamPackAttribute(f.v, CUDNN_SCALAR_DOUBLE_BN_EXP_AVG_FACTOR, &back), what);
        check(back == factor, what + ": the factor");
        Values mean = rm.read(), var = rv.read();
        ok(f.make(), what); ok(f.run(), what);
        Values run(4), runVar(4), scale(4), bias(4), inv(4);
        for (int c = 0; c < 4; ++c) {
            if (training) {
                const double mu = s1[c] / m, v = s2[c] / m - mu * mu;
                run[c] = 0.25 * mu + 0.75 * mean[c]; runVar[c] = 0.25 * v * m / (m - 1) + 0.75 * var[c];
                mean[c] = mu; var[c] = v;
            } else { run[c] = mean[c]; runVar[c] = var[c]; }
            inv[c] = 1 / std::sqrt(var[c] + eps);
            scale[c] = scv[c] * inv[c]; bias[c] = biv[c] - mean[c] * scale[c];
        }
        same(qs.read(), scale, 1e-5, what + ": scale"); same(qb.read(), bias, 1e-5, what + ": bias"); same(rm.read(), run, 1e-5, what + ": running mean"); same(rv.read(), runVar, 1e-5, what + ": running variance");
        if (training) { same(sm.read(), mean, 1e-5, what + ": saved mean"); same(si.read(), inv, 1e-5, what + ": saved deviation"); }
    }
    Fused reserved(h, CUDNN_FUSED_CONV_SCALE_BIAS_ADD_ACTIVATION);
    is(reserved.make(), CUDNN_STATUS_NOT_SUPPORTED, "an operation the header reserves");
}

// result = alpha * f + beta * old, for every output of a call: f is what (1, 0) gives over NaNs, which
// must not show through a beta of 0.
void blended(const std::string& what, const std::vector<Tensor*>& out, const std::function<cudnnStatus_t(const float*, const float*)>& call) {
    const float a = -0.75f, b = 1.5f;
    std::vector<Values> f, old;
    for (Tensor* t : out) t->fill({NAN});
    ok(call(&kOne, &kZero), what);
    for (Tensor* t : out) f.push_back(t->read());
    for (Tensor* t : out) { t->random(2); old.push_back(t->read()); }
    ok(call(&a, &b), what + ", blended");
    for (size_t i = 0; i < out.size(); ++i) {
        Values want;
        for (size_t j = 0; j < f[i].size(); ++j) want.push_back(a * f[i][j] + b * old[i][j]);
        same(out[i]->read(), want, 2e-6, what + ", blended, output " + std::to_string(i));
    }
}
// The call with each of its n required pointers missing in turn. P gives argument i, or null when it is its turn.
struct Missing {
    int turn;
    template <typename T> T* operator()(int i, T* p) const { return i == turn ? nullptr : p; }
};
void requires_(const std::string& what, int n, const std::function<cudnnStatus_t(const Missing&)>& call) {
    ok(call(Missing{-1}), what);
    for (int i = 0; i < n; ++i) is(call(Missing{i}), CUDNN_STATUS_BAD_PARAM, what + " without argument " + std::to_string(i));
}

// Scaling into what is there, and refusing what is missing, over the calls with outputs of their own.
void blending(cudnnHandle_t h) {
    const Dims d = {2, 3, 4, 5}, sd = {1, 3, 1, 1};
    Array x(d), y(d), g(d), dx(d), narrow({2, 3, 4, 4}), low({2, 3, 5, 5});
    x.random(2); g.random();
    for (cudnnActivationMode_t m : {CUDNN_ACTIVATION_RELU, CUDNN_ACTIVATION_TANH, CUDNN_ACTIVATION_GELU}) {
        const Act act(m);
        const std::string name = "activation " + std::to_string(m);
        blended(name, {&y}, [&](const float* a, const float* b) { return cudnnActivationForward(h, act.a, a, x.t, x.data(), b, y.t, y.data()); });
        ok(cudnnActivationForward(h, act.a, &kOne, x.t, x.data(), &kZero, y.t, y.data()), name);
        blended(name + " backward", {&dx}, [&](const float* a, const float* b) { return cudnnActivationBackward(h, act.a, a, y.t, y.data(), g.t, g.data(), x.t, x.data(), b, dx.t, dx.data()); });
        requires_(name, 7, [&](const Missing& P) { return cudnnActivationForward(h, P(0, act.a), P(1, &kOne), P(2, x.t), P(3, x.data()), P(4, &kZero), P(5, y.t), P(6, y.data())); });
        requires_(name + " backward", 11, [&](const Missing& P) { return cudnnActivationBackward(h, P(0, act.a), P(1, &kOne), P(2, y.t), P(3, y.data()), P(4, g.t), P(5, g.data()), P(6, x.t), P(7, x.data()), P(8, &kZero), P(9, dx.t), P(10, dx.data())); });
        for (Array* o : {&narrow, &low}) is(cudnnActivationForward(h, act.a, &kOne, x.t, x.data(), &kZero, o->t, o->data()), CUDNN_STATUS_BAD_PARAM, name + " into another shape");
    }
    for (cudnnSoftmaxMode_t m : {CUDNN_SOFTMAX_MODE_INSTANCE, CUDNN_SOFTMAX_MODE_CHANNEL}) for (cudnnSoftmaxAlgorithm_t algo : {CUDNN_SOFTMAX_ACCURATE, CUDNN_SOFTMAX_LOG}) {
        const std::string name = "softmax " + std::to_string(m) + "/" + std::to_string(algo);
        blended(name, {&y}, [&](const float* a, const float* b) { return cudnnSoftmaxForward(h, algo, m, a, x.t, x.data(), b, y.t, y.data()); });
        ok(cudnnSoftmaxForward(h, algo, m, &kOne, x.t, x.data(), &kZero, y.t, y.data()), name);
        blended(name + " backward", {&dx}, [&](const float* a, const float* b) { return cudnnSoftmaxBackward(h, algo, m, a, y.t, y.data(), g.t, g.data(), b, dx.t, dx.data()); });
        // the gradient against the definition
        const Values gv = g.read(), xv = x.read();
        const int64_t groups = m == CUDNN_SOFTMAX_MODE_INSTANCE ? 2 : 40, size = 120 / groups;
        const auto at = [&](int64_t q, int64_t i) { return m == CUDNN_SOFTMAX_MODE_INSTANCE ? q * 60 + i : q / 20 * 60 + i * 20 + q % 20; };
        Values want = slope(xv, [&](const Values& v) {
            double loss = 0;
            for (int64_t q = 0; q < groups; ++q) {
                double z = 0;
                for (int64_t i = 0; i < size; ++i) z += std::exp(v[at(q, i)]);
                for (int64_t i = 0; i < size; ++i) { const double p = std::exp(v[at(q, i)]) / z; loss += gv[at(q, i)] * (algo == CUDNN_SOFTMAX_LOG ? std::log(p) : p); }
            }
            return loss;
        });
        ok(cudnnSoftmaxBackward(h, algo, m, &kOne, y.t, y.data(), g.t, g.data(), &kZero, dx.t, dx.data()), name);
        same(dx.read(), want, 1e-5, name + " dx");
    }

    // convolutions: the 1x1 and 3x3 paths, a general one, groups
    struct Case { Dims w; Conv c; };
    const Case cases[] = {{{2, 3, 1, 1}, {{0, 0}, {1, 1}, {1, 1}}}, {{2, 3, 3, 3}, {{1, 1}, {1, 1}, {1, 1}}}, {{2, 3, 2, 3}, {{1, 0}, {2, 1}, {1, 2}}}, {{3, 1, 3, 3}, {{1, 1}, {1, 1}, {1, 1}, 3}},
                          {{2, 3, 1, 1}, {{0, 1}, {1, 1}, {1, 1}}}, {{2, 3, 3, 3}, {{1, 1}, {1, 1}, {2, 1}}}};
    for (const Case& c : cases) {
        const std::string name = "convolution " + std::to_string(&c - cases);
        Filter w(c.w), dw(c.w);
        w.random();
        Array o(outputDims(d, c.w, c.c)), e(outputDims(d, c.w, c.c));
        e.random();
        blended(name, {&o}, [&](const float* a, const float* b) { return cudnnConvolutionForward(h, a, x.t, x.data(), w.f, w.data(), c.c.c, CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM, nullptr, 0, b, o.t, o.data()); });
        blended(name + " backward data", {&dx}, [&](const float* a, const float* b) { return cudnnConvolutionBackwardData(h, a, w.f, w.data(), e.t, e.data(), c.c.c, CUDNN_CONVOLUTION_BWD_DATA_ALGO_0, nullptr, 0, b, dx.t, dx.data()); });
        blended(name + " backward filter", {&dw}, [&](const float* a, const float* b) { return cudnnConvolutionBackwardFilter(h, a, x.t, x.data(), e.t, e.data(), c.c.c, CUDNN_CONVOLUTION_BWD_FILTER_ALGO_0, nullptr, 0, b, dw.f, dw.data()); });
        // <y, e> = <x, dx> = <w, dw>, and y against the sum of products
        ok(cudnnConvolutionForward(h, &kOne, x.t, x.data(), w.f, w.data(), c.c.c, CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM, nullptr, 0, &kZero, o.t, o.data()), name);
        ok(cudnnConvolutionBackwardData(h, &kOne, w.f, w.data(), e.t, e.data(), c.c.c, CUDNN_CONVOLUTION_BWD_DATA_ALGO_0, nullptr, 0, &kZero, dx.t, dx.data()), name);
        ok(cudnnConvolutionBackwardFilter(h, &kOne, x.t, x.data(), e.t, e.data(), c.c.c, CUDNN_CONVOLUTION_BWD_FILTER_ALGO_0, nullptr, 0, &kZero, dw.f, dw.data()), name);
        const Values xv = x.read(), wv = w.read(), ev = e.read();
        Values yw(o.read().size(), 0), dxw(xv.size(), 0), dww(wv.size(), 0);
        products(d, c.w, c.c, [&](int64_t yi, int64_t xi, int64_t wi) { yw[yi] += xv[xi] * wv[wi]; dxw[xi] += ev[yi] * wv[wi]; dww[wi] += ev[yi] * xv[xi]; });
        same(o.read(), yw, 1e-6, name + " y"); same(dx.read(), dxw, 1e-6, name + " dx"); same(dw.read(), dww, 1e-6, name + " dw");
        Array bad({3, o.dims[1], o.dims[2], o.dims[3]});   // another batch size
        is(cudnnConvolutionForward(h, &kOne, x.t, x.data(), w.f, w.data(), c.c.c, CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM, nullptr, 0, &kZero, bad.t, bad.data()), CUDNN_STATUS_BAD_PARAM, name + " into another batch");
    }

    // batch normalization, and what its backward pass makes of missing statistics
    Array sc(sd), bi(sd), rm(sd), rv(sd), sm(sd), si(sd), ds(sd), db(sd);
    sc.random(2); bi.random(); rm.random(); rv.fill({0.5, 2, 3});
    const auto S = CUDNN_BATCHNORM_SPATIAL;
    blended("inference", {&y}, [&](const float* a, const float* b) { return cudnnBatchNormalizationForwardInference(h, S, a, b, x.t, x.data(), y.t, y.data(), sc.t, sc.data(), bi.data(), rm.data(), rv.data(), 1e-3); });
    blended("training", {&y}, [&](const float* a, const float* b) { return cudnnBatchNormalizationForwardTraining(h, S, a, b, x.t, x.data(), y.t, y.data(), sc.t, sc.data(), bi.data(), 0, nullptr, nullptr, 1e-3, sm.data(), si.data()); });
    requires_("inference", 11, [&](const Missing& P) { return cudnnBatchNormalizationForwardInference(h, S, P(0, &kOne), P(1, &kZero), P(2, x.t), P(3, x.data()), P(4, y.t), P(5, y.data()), P(6, sc.t), P(7, sc.data()), P(8, bi.data()), P(9, rm.data()), P(10, rv.data()), 1e-3); });
    requires_("training", 9, [&](const Missing& P) { return cudnnBatchNormalizationForwardTraining(h, S, P(0, &kOne), P(1, &kZero), P(2, x.t), P(3, x.data()), P(4, y.t), P(5, y.data()), P(6, sc.t), P(7, sc.data()), P(8, bi.data()), 0, nullptr, nullptr, 1e-3, nullptr, nullptr); });
    Values dxv, dsv;
    for (int k : {0, 3}) {
        const void *mean = k & 1 ? nullptr : sm.data(), *dev = k & 2 ? nullptr : si.data();
        blended("batch normalization backward", {&dx}, [&](const float* a, const float* b) { return cudnnBatchNormalizationBackward(h, S, a, b, &kOne, &kZero, x.t, x.data(), g.t, g.data(), dx.t, dx.data(), sc.t, sc.data(), ds.data(), db.data(), 1e-3, mean, dev); });
        blended("batch normalization backward, parameters", {&ds, &db}, [&](const float* a, const float* b) { return cudnnBatchNormalizationBackward(h, S, &kOne, &kZero, a, b, x.t, x.data(), g.t, g.data(), dx.t, dx.data(), sc.t, sc.data(), ds.data(), db.data(), 1e-3, mean, dev); });
        ok(cudnnBatchNormalizationBackward(h, S, &kOne, &kZero, &kOne, &kZero, x.t, x.data(), g.t, g.data(), dx.t, dx.data(), sc.t, sc.data(), ds.data(), db.data(), 1e-3, mean, dev), "batch normalization backward");
        if (!k) { dxv = dx.read(); dsv = ds.read(); }
        same(dx.read(), dxv, 1e-5, "dx with missing statistics"); same(ds.read(), dsv, 1e-5, "dscale with missing statistics");
    }
    requires_("batch normalization backward", 14, [&](const Missing& P) { return cudnnBatchNormalizationBackward(h, S, P(0, &kOne), P(1, &kZero), P(2, &kOne), P(3, &kZero), P(4, x.t), P(5, x.data()), P(6, g.t), P(7, g.data()), P(8, dx.t), P(9, dx.data()), P(10, sc.t), P(11, sc.data()), P(12, ds.data()), P(13, db.data()), 1e-3, sm.data(), si.data()); });
    // with a rectifier: the gradient passes where the output is positive
    const Act relu(CUDNN_ACTIVATION_RELU);
    size_t reserve = 0;
    ok(cudnnGetBatchNormalizationTrainingExReserveSpaceSize(h, S, CUDNN_BATCHNORM_OPS_BN_ACTIVATION, relu.a, x.t, &reserve), "Ex reserve space");
    std::vector<char> rs(reserve + 1);
    ok(cudnnBatchNormalizationForwardTrainingEx(h, S, CUDNN_BATCHNORM_OPS_BN_ACTIVATION, &kOne, &kZero, x.t, x.data(), nullptr, nullptr, y.t, y.data(), sc.t, sc.data(), bi.data(), 0, nullptr, nullptr, 1e-3, sm.data(), si.data(), relu.a, nullptr, 0, rs.data(), reserve), "Ex rectifier");
    ok(cudnnBatchNormalizationBackwardEx(h, S, CUDNN_BATCHNORM_OPS_BN_ACTIVATION, &kOne, &kZero, &kOne, &kZero, x.t, x.data(), y.t, y.data(), g.t, g.data(), nullptr, nullptr, dx.t, dx.data(), sc.t, sc.data(), bi.data(), ds.data(), db.data(), 1e-3, sm.data(), si.data(), relu.a, nullptr, 0, rs.data(), reserve), "Ex rectifier backward");
    dxv = dx.read(); dsv = ds.read();
    Array gated(d);
    Values gv = g.read(); const Values yv = y.read();
    for (size_t i = 0; i < gv.size(); ++i) if (yv[i] <= 0) gv[i] = 0;
    gated.fill(gv);
    ok(cudnnBatchNormalizationBackward(h, S, &kOne, &kZero, &kOne, &kZero, x.t, x.data(), gated.t, gated.data(), dx.t, dx.data(), sc.t, sc.data(), ds.data(), db.data(), 1e-3, sm.data(), si.data()), "gated");
    same(dxv, dx.read(), 1e-6, "Ex rectifier dx"); same(dsv, ds.read(), 1e-6, "Ex rectifier dscale");

    // elementwise, transforms, the spatial transformer
    cudnnOpTensorDescriptor_t mul;
    ok(cudnnCreateOpTensorDescriptor(&mul), "op"); ok(cudnnSetOpTensorDescriptor(mul, CUDNN_OP_TENSOR_MUL, CUDNN_DATA_FLOAT, CUDNN_NOT_PROPAGATE_NAN), "op");
    blended("op tensor", {&y}, [&](const float* a, const float* b) { return cudnnOpTensor(h, mul, a, x.t, x.data(), &kOne, g.t, g.data(), b, y.t, y.data()); });
    requires_("op tensor", 10, [&](const Missing& P) { return cudnnOpTensor(h, P(0, mul), P(1, &kOne), P(2, x.t), P(3, x.data()), P(4, &kOne), P(5, g.t), P(6, g.data()), P(7, &kZero), P(8, y.t), P(9, y.data())); });
    cudnnDestroyOpTensorDescriptor(mul);
    cudnnTensorTransformDescriptor_t trans;
    const int32_t none[4] = {0, 0, 0, 0};
    const uint32_t flat[2] = {1, 1};
    ok(cudnnCreateTensorTransformDescriptor(&trans), "transform"); ok(cudnnSetTensorTransformDescriptor(trans, 4, CUDNN_TENSOR_NCHW, none, none, flat, CUDNN_TRANSFORM_FOLD), "transform");
    blended("transform", {&y}, [&](const float* a, const float* b) { return cudnnTransformTensorEx(h, trans, a, x.t, x.data(), b, y.t, y.data()); });
    requires_("transform", 7, [&](const Missing& P) { return cudnnTransformTensorEx(h, P(0, trans), P(1, &kOne), P(2, x.t), P(3, x.data()), P(4, &kZero), P(5, y.t), P(6, y.data())); });
    cudnnDestroyTensorTransformDescriptor(trans);
    cudnnSpatialTransformerDescriptor_t stn;
    const int out4[4] = {2, 3, 4, 5};
    Array theta({2, 2, 3}), grid({2, 4, 5, 2});
    theta.random();
    ok(cudnnCreateSpatialTransformerDescriptor(&stn), "spatial"); ok(cudnnSetSpatialTransformerNdDescriptor(stn, CUDNN_SAMPLER_BILINEAR, CUDNN_DATA_FLOAT, 4, out4), "spatial");
    requires_("grid", 3, [&](const Missing& P) { return cudnnSpatialTfGridGeneratorForward(h, P(0, stn), P(1, theta.data()), P(2, grid.data())); });
    blended("sampler", {&y}, [&](const float* a, const float* b) { return cudnnSpatialTfSamplerForward(h, stn, a, x.t, x.data(), grid.data(), b, y.t, y.data()); });
    requires_("sampler", 8, [&](const Missing& P) { return cudnnSpatialTfSamplerForward(h, P(0, stn), P(1, &kOne), P(2, x.t), P(3, x.data()), P(4, grid.data()), P(5, &kZero), P(6, y.t), P(7, y.data())); });
    is(cudnnSpatialTfGridGeneratorForward(nullptr, stn, theta.data(), grid.data()), CUDNN_STATUS_BAD_PARAM, "grid without a handle");
    cudnnDestroySpatialTransformerDescriptor(stn);

    // dropout
    cudnnDropoutDescriptor_t drop;
    size_t states = 0, mask = 0;
    ok(cudnnCreateDropoutDescriptor(&drop), "dropout"); ok(cudnnDropoutGetStatesSize(h, &states), "dropout");
    std::vector<char> st(states);
    ok(cudnnSetDropoutDescriptor(drop, h, 1.0f, st.data(), states, 7), "dropping everything is allowed");
    ok(cudnnSetDropoutDescriptor(drop, h, 0.5f, st.data(), states, 7), "dropout"); ok(cudnnDropoutGetReserveSpaceSize(x.t, &mask), "dropout");
    std::vector<char> ms(mask);
    requires_("dropout", 6, [&](const Missing& P) { return cudnnDropoutForward(h, P(0, drop), P(1, x.t), P(2, x.data()), P(3, y.t), P(4, y.data()), P(5, ms.data()), mask); });
    requires_("dropout backward", 6, [&](const Missing& P) { return cudnnDropoutBackward(h, P(0, drop), P(1, g.t), P(2, g.data()), P(3, dx.t), P(4, dx.data()), P(5, ms.data()), mask); });
    is(cudnnDropoutForward(h, drop, x.t, x.data(), narrow.t, narrow.data(), ms.data(), mask), CUDNN_STATUS_BAD_PARAM, "dropout into another shape");
    cudnnDestroyDropoutDescriptor(drop);
}

// Normalization of each sample over all its values, by its deviation or its root mean square.
void sampleNorms(cudnnHandle_t h) {
    const Dims d = {3, 2, 2, 5}, sd = {1, 2, 2, 5}, td = {3, 1, 1, 1};
    const size_t D = 20;
    const double eps = 1e-3;
    const Act tanh(CUDNN_ACTIVATION_TANH);
    Array x(d), y(d), z(d), g(d), dx(d), sc(sd), bi(sd), ds(sd), db(sd), sm(td), si(td), ssd({1, 1, 1, 1}), sst({1, 1, 1, 1});
    x.random(2); z.random(); g.random(); sc.random(2); bi.random();
    const Values xv = x.read(), zv = z.read(), gv = g.read(), sv = sc.read(), bv = bi.read();
    ok(cudnnDeriveNormTensorDescriptor(ssd.t, sst.t, x.t, CUDNN_NORM_LAYER, 1), "derive");
    int nb = 0, dims[8], str[8];
    cudnnDataType_t type;
    ok(cudnnGetTensorNdDescriptor(sst.t, 8, &type, &nb, dims, str), "derive");
    check(nb == 4 && dims[0] == 3 && dims[1] * dims[2] * dims[3] == 1, "a statistic per sample");
    requires_("derive", 3, [&](const Missing& P) { return cudnnDeriveNormTensorDescriptor(P(0, ssd.t), P(1, sst.t), P(2, x.t), CUDNN_NORM_LAYER, 1); });
    is(cudnnDeriveNormTensorDescriptor(ssd.t, sst.t, x.t, CUDNN_NORM_LAYER, 0), CUDNN_STATUS_BAD_PARAM, "no groups");
    for (cudnnNormMode_t mode : {CUDNN_NORM_LAYER, CUDNN_NORM_RMS_LAYER}) for (int op = 0; op < 3; ++op) {
        const bool rms = mode == CUDNN_NORM_RMS_LAYER;
        const auto ops = static_cast<cudnnNormOps_t>(op);
        const std::string name = std::string(rms ? "RMS" : "layer") + " normalization " + std::to_string(op);
        Values mean, inv;
        const auto forward = [&](const Values& v, const Values& s, const Values& b, bool keep = false) {
            Values o;
            for (size_t n = 0; n < 3; ++n) {
                double mu = 0, var = 0;
                if (!rms) for (size_t i = 0; i < D; ++i) mu += v[n * D + i] / D;
                for (size_t i = 0; i < D; ++i) var += (v[n * D + i] - mu) * (v[n * D + i] - mu) / D;
                if (keep) { mean.push_back(mu); inv.push_back(1 / std::sqrt(var + eps)); }
                for (size_t i = 0; i < D; ++i) {
                    double r = s[i] * (v[n * D + i] - mu) / std::sqrt(var + eps) + (rms ? 0 : b[i]);
                    if (op == 2) r += zv[n * D + i];
                    o.push_back(op ? std::tanh(r) : r);
                }
            }
            return o;
        };
        const Values want = forward(xv, sv, bv, true);
        const auto run = [&](const float* a, const float* b) {
            return cudnnNormalizationForwardTraining(h, mode, ops, CUDNN_NORM_ALGO_STANDARD, a, b, x.t, x.data(), sc.t, sc.data(), rms ? nullptr : bi.data(), 0, sm.t, nullptr, nullptr, eps, sm.data(), si.data(),
                                                     op ? tanh.a : nullptr, op == 2 ? z.t : nullptr, op == 2 ? z.data() : nullptr, y.t, y.data(), nullptr, 0, nullptr, 0, 1);
        };
        blended(name, {&y}, run);
        ok(run(&kOne, &kZero), name);
        same(y.read(), want, 1e-6, name); same(si.read(), inv, 1e-6, name + " deviation");
        if (!rms) same(sm.read(), mean, 1e-6, name + " mean");
        if (op) continue;   // the backward pass takes the normalization alone
        const auto back = [&](const float* a, const float* b, const float* ap, const float* bp) {
            return cudnnNormalizationBackward(h, mode, ops, CUDNN_NORM_ALGO_STANDARD, a, b, ap, bp, x.t, x.data(), nullptr, nullptr, g.t, g.data(), nullptr, nullptr, dx.t, dx.data(), sc.t, sc.data(), bi.data(),
                                              ds.data(), db.data(), eps, sm.t, sm.data(), si.data(), nullptr, nullptr, 0, nullptr, 0, 1);
        };
        blended(name + " dx", {&dx}, [&](const float* a, const float* b) { return back(a, b, &kOne, &kZero); });
        blended(name + " parameters", {&ds, &db}, [&](const float* a, const float* b) { return back(&kOne, &kZero, a, b); });
        ok(back(&kOne, &kZero, &kOne, &kZero), name);
        same(dx.read(), slope(xv, [&](const Values& v) { return dot(gv, forward(v, sv, bv)); }), 1e-5, name + " dx");
        same(ds.read(), slope(sv, [&](const Values& v) { return dot(gv, forward(xv, v, bv)); }), 1e-5, name + " dscale");
        if (!rms) same(db.read(), slope(bv, [&](const Values& v) { return dot(gv, forward(xv, sv, v)); }), 1e-5, name + " dbias");
    }
}

struct Heard { int errors = 0, infos = 0; cudnnStatus_t last = CUDNN_STATUS_SUCCESS; std::string text; };
void listener(cudnnSeverity_t s, void* u, const cudnnDebug_t* d, const char* m) {
    Heard& e = *static_cast<Heard*>(u);
    (s == CUDNN_SEV_ERROR ? e.errors : e.infos)++;
    e.last = d->cudnnStatus; e.text = m;
}
void library(cudnnHandle_t h) {
    check(cudnnGetVersion() == CUDNN_VERSION && cudnnGetMaxDeviceVersion() > 0 && cudnnGetCudartVersion() > 0, "versions");
    int v[3] = {-1, -1, -1};
    for (int i = 0; i < 3; ++i) ok(cudnnGetProperty(static_cast<libraryPropertyType>(i), v + i), "property");
    check(v[0] == CUDNN_MAJOR && v[1] == CUDNN_MINOR && v[2] == CUDNN_PATCHLEVEL, "properties");
    ok(cudnnGraphVersionCheck(), "parts"); ok(cudnnOpsVersionCheck(), "parts"); ok(cudnnCnnVersionCheck(), "parts"); ok(cudnnAdvVersionCheck(), "parts");
    cudaStream_t s = nullptr, mine = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(2));
    ok(cudnnSetStream(h, mine), "stream"); ok(cudnnGetStream(h, &s), "stream"); ok(cudnnSetStream(h, nullptr), "stream");
    check(s == mine, "stream");
    cudnnStatus_t pending = CUDNN_STATUS_BAD_PARAM;
    ok(cudnnQueryRuntimeError(h, &pending, CUDNN_ERRQUERY_BLOCKING, nullptr), "runtime error"); is(pending, CUDNN_STATUS_SUCCESS, "runtime error");
    char text[256] = "x";
    cudnnGetLastErrorString(text, sizeof text);
    cudnnCreate(nullptr);
    cudnnGetLastErrorString(text, sizeof text);
    check(std::strstr(text, "cudnnCreate") && std::strstr(text, "BAD_PARAM"), "the last error names its call");
    cudnnGetLastErrorString(text, sizeof text);
    check(text[0] == 0, "reading the last error clears it");
    Heard heard;
    ok(cudnnSetCallback(CUDNN_SEV_ERROR_EN | CUDNN_SEV_INFO_EN, &heard, listener), "callback");
    unsigned mask = 0; void* user = nullptr; cudnnCallback_t fn = nullptr;
    ok(cudnnGetCallback(&mask, &user, &fn), "callback");
    check(mask == (CUDNN_SEV_ERROR_EN | CUDNN_SEV_INFO_EN) && user == &heard && fn == listener, "callback");
    const int before = heard.infos;
    cudnnGetStream(h, &s);
    check(heard.infos == before + 1 && heard.errors == 0, "a call is reported");
    cudnnGetStream(h, nullptr);
    check(heard.errors == 1 && heard.last == CUDNN_STATUS_BAD_PARAM && heard.text.find("cudnnGetStream") != std::string::npos, "a failure is reported");
    ok(cudnnSetCallback(0, nullptr, nullptr), "no callback");
    const int after = heard.infos;
    cudnnGetStream(h, nullptr);
    check(heard.errors == 1 && heard.infos == after, "no callback, no reports");
}

int all(cudnnHandle_t h) {
    elementwise(h);
    setting(h);
    descriptors(h);
    transforms(h);
    folded(h);
    convolutions(h);
    batchNormEx(h);
    responses(h);
    fusedOps(h);
    blending(h);
    sampleNorms(h);
    library(h);
    return report("cuDNN calls");
}
}  // namespace calls

int main() {
    std::cout << "=== Test: cuDNN OpTensor / ReduceTensor / TransformTensor ===\n";
    int pass = 0, total = 0;

    cudnnHandle_t handle;
    if (cudnnCreate(&handle) != CUDNN_STATUS_SUCCESS) {
        std::cerr << "FAIL: cudnnCreate\n";
        return 1;
    }

    int N=1, C=2, H=2, W=2;
    int totalEls = N*C*H*W;
    std::vector<float> a(totalEls), b(totalEls), c(totalEls, 0.f);
    for (int i=0; i<totalEls; ++i) { a[i] = static_cast<float>(i+1); b[i] = static_cast<float>(i+2); }

    cudnnTensorDescriptor_t aDesc, bDesc, cDesc, scalarDesc;
    cudnnCreateTensorDescriptor(&aDesc);
    cudnnSetTensor4dDescriptor(aDesc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, N,C,H,W);
    cudnnCreateTensorDescriptor(&bDesc);
    cudnnSetTensor4dDescriptor(bDesc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, N,C,H,W);
    cudnnCreateTensorDescriptor(&cDesc);
    cudnnSetTensor4dDescriptor(cDesc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, N,C,H,W);
    cudnnCreateTensorDescriptor(&scalarDesc);
    cudnnSetTensor4dDescriptor(scalarDesc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, 1,1,1,1);

    float alpha1 = 1.0f, alpha2 = 1.0f, beta = 0.0f;

    // ── OpTensor ADD ────────────────────────────────────────────────────
    ++total;
    {
        cudnnOpTensorDescriptor_t opDesc;
        cudnnCreateOpTensorDescriptor(&opDesc);
        cudnnSetOpTensorDescriptor(opDesc, CUDNN_OP_TENSOR_ADD, CUDNN_DATA_FLOAT, CUDNN_NOT_PROPAGATE_NAN);
        std::fill(c.begin(), c.end(), 0.f);
        auto r = cudnnOpTensor(handle, opDesc, &alpha1, aDesc, a.data(), &alpha2, bDesc, b.data(), &beta, cDesc, c.data());
        bool ok = (r == CUDNN_STATUS_SUCCESS);
        for (int i=0; i<totalEls && ok; ++i) {
            if (!approx_eq(c[i], a[i]+b[i], 1e-3f)) {
                std::cerr << "FAIL [OpTensor ADD] c[" << i << "]=" << c[i] << " expected=" << a[i]+b[i] << "\n";
                ok = false;
            }
        }
        if (ok) { std::cout << "PASS [OpTensor ADD]\n"; ++pass; }
        cudnnDestroyOpTensorDescriptor(opDesc);
    }

    // ── OpTensor MUL ────────────────────────────────────────────────────
    ++total;
    {
        cudnnOpTensorDescriptor_t opDesc;
        cudnnCreateOpTensorDescriptor(&opDesc);
        cudnnSetOpTensorDescriptor(opDesc, CUDNN_OP_TENSOR_MUL, CUDNN_DATA_FLOAT, CUDNN_NOT_PROPAGATE_NAN);
        std::fill(c.begin(), c.end(), 0.f);
        auto r = cudnnOpTensor(handle, opDesc, &alpha1, aDesc, a.data(), &alpha2, bDesc, b.data(), &beta, cDesc, c.data());
        bool ok = (r == CUDNN_STATUS_SUCCESS);
        for (int i=0; i<totalEls && ok; ++i) {
            if (!approx_eq(c[i], a[i]*b[i], 1e-3f)) {
                std::cerr << "FAIL [OpTensor MUL] c[" << i << "]=" << c[i] << " expected=" << a[i]*b[i] << "\n";
                ok = false;
            }
        }
        if (ok) { std::cout << "PASS [OpTensor MUL]\n"; ++pass; }
        cudnnDestroyOpTensorDescriptor(opDesc);
    }

    // ── OpTensor MAX ────────────────────────────────────────────────────
    ++total;
    {
        cudnnOpTensorDescriptor_t opDesc;
        cudnnCreateOpTensorDescriptor(&opDesc);
        cudnnSetOpTensorDescriptor(opDesc, CUDNN_OP_TENSOR_MAX, CUDNN_DATA_FLOAT, CUDNN_NOT_PROPAGATE_NAN);
        std::fill(c.begin(), c.end(), 0.f);
        auto r = cudnnOpTensor(handle, opDesc, &alpha1, aDesc, a.data(), &alpha2, bDesc, b.data(), &beta, cDesc, c.data());
        bool ok = (r == CUDNN_STATUS_SUCCESS);
        for (int i=0; i<totalEls && ok; ++i) {
            if (!approx_eq(c[i], std::max(a[i], b[i]), 1e-3f)) {
                std::cerr << "FAIL [OpTensor MAX] c[" << i << "]=" << c[i] << " expected=" << std::max(a[i],b[i]) << "\n";
                ok = false;
            }
        }
        if (ok) { std::cout << "PASS [OpTensor MAX]\n"; ++pass; }
        cudnnDestroyOpTensorDescriptor(opDesc);
    }

    // ── ReduceTensor ADD ────────────────────────────────────────────────
    ++total;
    {
        cudnnReduceTensorDescriptor_t redDesc;
        cudnnCreateReduceTensorDescriptor(&redDesc);
        cudnnSetReduceTensorDescriptor(redDesc, CUDNN_REDUCE_TENSOR_ADD, CUDNN_DATA_FLOAT, CUDNN_NOT_PROPAGATE_NAN, CUDNN_REDUCE_TENSOR_NO_INDICES, CUDNN_32BIT_INDICES);
        float result = 99.f;
        auto r = cudnnReduceTensor(handle, redDesc, nullptr, 0, nullptr, 0,
                                    &alpha1, aDesc, a.data(), &beta, scalarDesc, &result);
        bool ok = (r == CUDNN_STATUS_SUCCESS);
        double expected = 0;
        for (float v : a) expected += v;
        if (ok && !approx_eq(result, static_cast<float>(expected), 1e-3f)) {
            std::cerr << "FAIL [Reduce ADD] result=" << result << " expected=" << expected << "\n";
            ok = false;
        }
        if (ok) { std::cout << "PASS [ReduceTensor ADD]\n"; ++pass; }
        cudnnDestroyReduceTensorDescriptor(redDesc);
    }

    // ── ReduceTensor AVG ────────────────────────────────────────────────
    ++total;
    {
        cudnnReduceTensorDescriptor_t redDesc;
        cudnnCreateReduceTensorDescriptor(&redDesc);
        cudnnSetReduceTensorDescriptor(redDesc, CUDNN_REDUCE_TENSOR_AVG, CUDNN_DATA_FLOAT, CUDNN_NOT_PROPAGATE_NAN, CUDNN_REDUCE_TENSOR_NO_INDICES, CUDNN_32BIT_INDICES);
        float result = 99.f;
        auto r = cudnnReduceTensor(handle, redDesc, nullptr, 0, nullptr, 0,
                                    &alpha1, aDesc, a.data(), &beta, scalarDesc, &result);
        bool ok = (r == CUDNN_STATUS_SUCCESS);
        double expected = 0;
        for (float v : a) expected += v;
        expected /= totalEls;
        if (ok && !approx_eq(result, static_cast<float>(expected), 1e-3f)) {
            std::cerr << "FAIL [Reduce AVG] result=" << result << " expected=" << expected << "\n";
            ok = false;
        }
        if (ok) { std::cout << "PASS [ReduceTensor AVG]\n"; ++pass; }
        cudnnDestroyReduceTensorDescriptor(redDesc);
    }

    // ── TransformTensor ─────────────────────────────────────────────────
    ++total;
    {
        std::vector<float> y(totalEls, 5.f);
        auto r = cudnnTransformTensor(handle, &alpha1, aDesc, a.data(), &beta, cDesc, y.data());
        bool ok = (r == CUDNN_STATUS_SUCCESS);
        for (int i=0; i<totalEls && ok; ++i) {
            if (!approx_eq(y[i], a[i], 1e-3f)) {
                std::cerr << "FAIL [Transform] y[" << i << "]=" << y[i] << " expected=" << a[i] << "\n";
                ok = false;
            }
        }
        if (ok) { std::cout << "PASS [TransformTensor]\n"; ++pass; }
    }

    // ── Null pointer rejection ──────────────────────────────────────────
    ++total;
    {
        auto r = cudnnOpTensor(handle, nullptr, nullptr, nullptr, nullptr,
                               nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
        if (r == CUDNN_STATUS_BAD_PARAM) {
            std::cout << "PASS [Null pointer rejected]\n"; ++pass;
        } else {
            std::cerr << "FAIL [Null pointer] status=" << r << "\n";
        }
    }

    cudnnDestroyTensorDescriptor(aDesc);
    cudnnDestroyTensorDescriptor(bDesc);
    cudnnDestroyTensorDescriptor(cDesc);
    cudnnDestroyTensorDescriptor(scalarDesc);
    const int callsFailed = calls::all(handle);
    cudnnDestroy(handle);

    std::cout << "\n" << pass << "/" << total << " tests passed.\n";
    return pass == total && !callsFailed ? 0 : 1;
}
