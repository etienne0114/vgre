/**
 * Test: the operations of the cuDNN backend API, each built, planned and executed as an application does
 * and compared with a reference written here from its definition; gradients against that reference's
 * differences. (Resampling: test_cudnn_resample_bwd. Graphs, plans, serialization: test_cudnn_graph_v9.)
 */
#include <atomic>
#include <chrono>
#include <set>
#include <thread>

#include "../common/cudnn_graph.h"

using namespace dnntest;

#define A(a) CUDNN_ATTR_OPERATION_##a
#define OP(o) CUDNN_BACKEND_OPERATION_##o##_DESCRIPTOR

namespace {

double dot(const Values& a, const Values& b) { double s = 0; for (size_t i = 0; i < a.size(); ++i) s += a[i] * b[i]; return s; }
// d(weight . f()) / dv by central differences.
Values slopes(Values& v, const Values& weight, const std::function<Values()>& f, double eps = 1e-6) {
    Values r;
    for (double& e : v) {
        const double keep = e;
        e = keep + eps; const double hi = dot(weight, f());
        e = keep - eps; const double lo = dot(weight, f());
        e = keep;
        r.push_back((hi - lo) / (2 * eps));
    }
    return r;
}

// ── Convolutions ─────────────────────────────────────────────────────────────
struct Conv { std::string name; Dims x, w, y, stride, dil, pre, post; bool flip; std::vector<int> order; cudnnDataType_t type; };

// Every product of the convolution: fn(cell of x, of w, of y), row-major numbers.
void taps(const Conv& c, const std::function<void(int64_t, int64_t, int64_t)>& fn) {
    const size_t s = c.stride.size(), lead = c.x.size() - s;
    const bool g5 = lead == 3;   // [N, G, C, ...], [G, K, C, ...]
    const int64_t G = g5 ? c.x[1] : c.x[1] / c.w[1], CG = g5 ? c.x[2] : c.w[1], KG = g5 ? c.w[1] : c.w[0] / G;
    const Dims xs(c.x.begin() + lead, c.x.end()), ws(c.w.begin() + lead, c.w.end()), ys(c.y.begin() + lead, c.y.end());
    each({c.x[0], G, KG, CG}, [&](const Dims& i, int64_t) {
        each(ys, [&](const Dims& o, int64_t on) {
            each(ws, [&](const Dims& t, int64_t tn) {
                int64_t xn = 0;
                for (size_t d = 0; d < s; ++d) {
                    const int64_t p = o[d] * c.stride[d] - c.pre[d] + t[d] * c.dil[d];
                    if (p < 0 || p >= xs[d]) return;
                    xn = xn * xs[d] + p;
                }
                if (c.flip) tn = count(ws) - 1 - tn;
                fn(((i[0] * G + i[1]) * CG + i[3]) * count(xs) + xn, ((i[1] * KG + i[2]) * CG + i[3]) * count(ws) + tn, ((i[0] * G + i[1]) * KG + i[2]) * count(ys) + on);
            });
        });
    });
}
void convolutions(cudnnHandle_t h) {
    const auto F = CUDNN_DATA_FLOAT;
    const Conv all[] = {
        {"2-d", {2, 3, 5, 6}, {4, 3, 3, 2}, {2, 4, 5, 5}, {1, 1}, {1, 1}, {1, 0}, {1, 0}, false, {0, 1, 2, 3}, F},
        {"2-d NHWC, uneven padding", {2, 3, 5, 6}, {4, 3, 3, 2}, {2, 4, 3, 3}, {2, 2}, {1, 1}, {0, 1}, {2, 0}, false, {0, 2, 3, 1}, F},
        {"grouped, dilated", {2, 4, 7, 6}, {6, 2, 2, 3}, {2, 6, 5, 4}, {1, 1}, {2, 2}, {0, 1}, {0, 1}, false, {0, 1, 2, 3}, F},
        {"group dim", {2, 2, 3, 4, 4}, {2, 2, 3, 3, 3}, {2, 2, 2, 2, 2}, {1, 1}, {1, 1}, {0, 0}, {0, 0}, false, {0, 1, 2, 3, 4}, F},
        {"1-d", {2, 3, 9}, {2, 3, 4}, {2, 2, 4}, {2}, {1}, {1}, {0}, false, {0, 2, 1}, F},
        {"3-d", {1, 2, 4, 4, 5}, {3, 2, 2, 3, 2}, {1, 3, 3, 2, 4}, {1, 1, 1}, {1, 1, 1}, {0, 0, 0}, {0, 0, 0}, false, {0, 2, 3, 4, 1}, F},
        {"flipped", {1, 2, 5, 5}, {2, 2, 2, 3}, {1, 2, 4, 3}, {1, 1}, {1, 1}, {0, 0}, {0, 0}, true, {0, 1, 2, 3}, F},
        {"double", {2, 3, 5, 6}, {4, 3, 3, 2}, {2, 4, 5, 6}, {1, 1}, {1, 1}, {1, 0}, {1, 1}, false, {0, 2, 3, 1}, CUDNN_DATA_DOUBLE},
        {"half", {2, 3, 4, 4}, {2, 3, 3, 3}, {2, 2, 2, 2}, {1, 1}, {1, 1}, {0, 0}, {0, 0}, false, {0, 2, 3, 1}, CUDNN_DATA_HALF},
    };
    for (const Conv& c : all) {
        const double tol = c.type == CUDNN_DATA_DOUBLE ? 1e-13 : c.type == CUDNN_DATA_HALF ? 8e-3 : 1e-5;
        for (int dir = 0; dir < 3; ++dir) {
            Graph g(h);
            Tensor &x = g.tensor(c.x, c.type, ordered(c.x, c.order, 1)).random(), &w = g.tensor(c.w, c.type, ordered(c.w, c.order)).random(),
                   &y = g.tensor(c.y, c.type, ordered(c.y, c.order, 2)).random();
            Tensor& out = dir == 0 ? y : dir == 1 ? x : w;
            const Values xv = x.read(), wv = w.read(), yv = y.read();
            Values want(out.read().size(), 0);
            taps(c, [&](int64_t i, int64_t k, int64_t o) {
                if (dir == 0) want[o] += xv[i] * wv[k]; else if (dir == 1) want[i] += yv[o] * wv[k]; else want[k] += yv[o] * xv[i];
            });
            const Values old = out.read();
            for (size_t i = 0; i < want.size(); ++i) want[i] = 0.5 * want[i] - 2 * old[i];
            const Desc cv = g.make(CUDNN_BACKEND_CONVOLUTION_DESCRIPTOR, {type(CUDNN_ATTR_CONVOLUTION_COMP_TYPE, CUDNN_DATA_FLOAT),
                value(CUDNN_ATTR_CONVOLUTION_CONV_MODE, CUDNN_TYPE_CONVOLUTION_MODE, c.flip ? CUDNN_CONVOLUTION : CUDNN_CROSS_CORRELATION),
                i64(CUDNN_ATTR_CONVOLUTION_SPATIAL_DIMS, {static_cast<int64_t>(c.stride.size())}), i64(CUDNN_ATTR_CONVOLUTION_FILTER_STRIDES, c.stride),
                i64(CUDNN_ATTR_CONVOLUTION_DILATIONS, c.dil), i64(CUDNN_ATTR_CONVOLUTION_PRE_PADDINGS, c.pre), i64(CUDNN_ATTR_CONVOLUTION_POST_PADDINGS, c.post)});
            ok(g.status, "convolution descriptor");
            const Desc op =
                dir == 0 ? g.op(OP(CONVOLUTION_FORWARD), {{A(CONVOLUTION_FORWARD_X), &x}, {A(CONVOLUTION_FORWARD_W), &w}, {A(CONVOLUTION_FORWARD_Y), &y}},
                                {desc(A(CONVOLUTION_FORWARD_CONV_DESC), {cv}), f64(A(CONVOLUTION_FORWARD_ALPHA), 0.5), f64(A(CONVOLUTION_FORWARD_BETA), -2)})
                : dir == 1 ? g.op(OP(CONVOLUTION_BACKWARD_DATA), {{A(CONVOLUTION_BWD_DATA_DX), &x}, {A(CONVOLUTION_BWD_DATA_W), &w}, {A(CONVOLUTION_BWD_DATA_DY), &y}},
                                  {desc(A(CONVOLUTION_BWD_DATA_CONV_DESC), {cv}), f64(A(CONVOLUTION_BWD_DATA_ALPHA), 0.5), f64(A(CONVOLUTION_BWD_DATA_BETA), -2)})
                           : g.op(OP(CONVOLUTION_BACKWARD_FILTER), {{A(CONVOLUTION_BWD_FILTER_X), &x}, {A(CONVOLUTION_BWD_FILTER_DW), &w}, {A(CONVOLUTION_BWD_FILTER_DY), &y}},
                                  {desc(A(CONVOLUTION_BWD_FILTER_CONV_DESC), {cv}), f64(A(CONVOLUTION_BWD_FILTER_ALPHA), 0.5), f64(A(CONVOLUTION_BWD_FILTER_BETA), -2)});
            const std::string id = "convolution " + c.name + (dir == 0 ? " y" : dir == 1 ? " dx" : " dw");
            ok(g.status, id + " operation");
            if (ok(g.run({op}), id)) same(out.read(), want, tol, id);
        }
    }
    // int8 images and filters add up in int32, exactly, padding on one side only
    Graph g(h);
    const Conv c = {"int8", {1, 2, 6, 6}, {2, 2, 3, 3}, {1, 2, 5, 5}, {1, 1}, {1, 1}, {1, 1}, {0, 0}, false, {}, CUDNN_DATA_INT8};
    Tensor &x = g.tensor(c.x, CUDNN_DATA_INT8).random(127), &w = g.tensor(c.w, CUDNN_DATA_INT8).random(127), &y = g.tensor(c.y, CUDNN_DATA_INT32);
    const Values xv = x.read(), wv = w.read();
    Values want(count(c.y), 0);
    taps(c, [&](int64_t i, int64_t k, int64_t o) { want[o] += xv[i] * wv[k]; });
    auto conv = [&](const Dims& strides) {
        return g.make(CUDNN_BACKEND_CONVOLUTION_DESCRIPTOR, {type(CUDNN_ATTR_CONVOLUTION_COMP_TYPE, CUDNN_DATA_INT32), i64(CUDNN_ATTR_CONVOLUTION_SPATIAL_DIMS, {2}),
            i64(CUDNN_ATTR_CONVOLUTION_FILTER_STRIDES, strides), i64(CUDNN_ATTR_CONVOLUTION_DILATIONS, c.dil), i64(CUDNN_ATTR_CONVOLUTION_PRE_PADDINGS, c.pre),
            i64(CUDNN_ATTR_CONVOLUTION_POST_PADDINGS, c.post)});
    };
    const std::vector<std::pair<cudnnBackendAttributeName_t, Tensor*>> ports = {{A(CONVOLUTION_FORWARD_X), &x}, {A(CONVOLUTION_FORWARD_W), &w}, {A(CONVOLUTION_FORWARD_Y), &y}};
    ok(g.run({g.op(OP(CONVOLUTION_FORWARD), ports, {desc(A(CONVOLUTION_FORWARD_CONV_DESC), {conv({1, 1})})})}), "convolution int8");
    same(y.read(), want, 0, "convolution int8");
    const Desc two = conv({2, 2});
    g.op(OP(CONVOLUTION_FORWARD), ports, {desc(A(CONVOLUTION_FORWARD_CONV_DESC), {two})});
    is(g.status, CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH, "a convolution's output of another size");
    conv({1});
    is(g.status, CUDNN_STATUS_BAD_PARAM, "a convolution with one stride for two dims");
}

// ── Pointwise ────────────────────────────────────────────────────────────────
Desc pointwise(Graph& g, cudnnPointwiseMode_t m, std::vector<Attr> more = {}, cudnnDataType_t prec = CUDNN_DATA_FLOAT) {
    more.push_back(value(CUDNN_ATTR_POINTWISE_MODE, CUDNN_TYPE_POINTWISE_MODE, m));
    more.push_back(type(CUDNN_ATTR_POINTWISE_MATH_PREC, prec));
    const Desc d = g.make(CUDNN_BACKEND_POINTWISE_DESCRIPTOR, more);
    ok(g.status, "pointwise descriptor " + std::to_string(m));
    return d;
}
void pointwises(cudnnHandle_t h) {
    typedef std::function<double(double, double)> Fn;
    struct Mode { cudnnPointwiseMode_t mode; bool two; Fn f; double lo, hi; };   // x in [lo, hi]
    const double pi = std::acos(-1.0);
    const Mode modes[] = {
        {CUDNN_POINTWISE_ADD, true, [](double a, double b) { return a + b; }, -2, 2}, {CUDNN_POINTWISE_SUB, true, [](double a, double b) { return a - b; }, -2, 2},
        {CUDNN_POINTWISE_MUL, true, [](double a, double b) { return a * b; }, -2, 2}, {CUDNN_POINTWISE_DIV, true, [](double a, double b) { return a / b; }, 0.5, 2},
        {CUDNN_POINTWISE_ADD_SQUARE, true, [](double a, double b) { return a + b * b; }, -2, 2}, {CUDNN_POINTWISE_MAX, true, [](double a, double b) { return a > b ? a : b; }, -2, 2},
        {CUDNN_POINTWISE_MIN, true, [](double a, double b) { return a < b ? a : b; }, -2, 2}, {CUDNN_POINTWISE_MOD, true, [](double a, double b) { return a - std::trunc(a / b) * b; }, 0.5, 4},
        {CUDNN_POINTWISE_POW, true, [](double a, double b) { return std::exp(b * std::log(a)); }, 0.5, 2}, {CUDNN_POINTWISE_ATAN2, true, [](double a, double b) { return std::atan(a / b); }, 0.5, 2},
        {CUDNN_POINTWISE_ABS, false, [](double a, double) { return a < 0 ? -a : a; }, -2, 2}, {CUDNN_POINTWISE_NEG, false, [](double a, double) { return -a; }, -2, 2},
        {CUDNN_POINTWISE_CEIL, false, [](double a, double) { return -std::floor(-a); }, -3, 3}, {CUDNN_POINTWISE_FLOOR, false, [](double a, double) { return -std::ceil(-a); }, -3, 3},
        {CUDNN_POINTWISE_SIN, false, [pi](double a, double) { return std::cos(a - pi / 2); }, -3, 3}, {CUDNN_POINTWISE_COS, false, [pi](double a, double) { return std::sin(a + pi / 2); }, -3, 3},
        {CUDNN_POINTWISE_TAN, false, [](double a, double) { return std::sin(a) / std::cos(a); }, -1, 1}, {CUDNN_POINTWISE_EXP, false, [](double a, double) { return std::pow(std::exp(1.0), a); }, -2, 2},
        {CUDNN_POINTWISE_LOG, false, [](double a, double) { return std::log2(a) / std::log2(std::exp(1.0)); }, 0.1, 4}, {CUDNN_POINTWISE_SQRT, false, [](double a, double) { return std::pow(a, 0.5); }, 0.1, 4},
        {CUDNN_POINTWISE_RSQRT, false, [](double a, double) { return std::pow(a, -0.5); }, 0.1, 4}, {CUDNN_POINTWISE_RECIPROCAL, false, [](double a, double) { return 1 / a; }, 0.2, 4},
        {CUDNN_POINTWISE_ERF, false, [](double a, double) { return 1 - std::erfc(a); }, -2, 2}, {CUDNN_POINTWISE_IDENTITY, false, [](double a, double) { return a; }, -2, 2},
        {CUDNN_POINTWISE_TANH_FWD, false, [](double a, double) { return (std::exp(2 * a) - 1) / (std::exp(2 * a) + 1); }, -2, 2},
        {CUDNN_POINTWISE_SIGMOID_FWD, false, [](double a, double) { return 0.5 + 0.5 * std::tanh(a / 2); }, -3, 3},
        {CUDNN_POINTWISE_GELU_FWD, false, [](double a, double) { return a * 0.5 * (1 + std::erf(a / std::sqrt(2.0))); }, -3, 3},
        {CUDNN_POINTWISE_GELU_APPROX_TANH_FWD, false, [pi](double a, double) { return 0.5 * a * (1 + std::tanh(std::sqrt(2 / pi) * (a + 0.044715 * a * a * a))); }, -3, 3},
        {CUDNN_POINTWISE_RELU_FWD, false, [](double a, double) { return a < -0.5 ? -0.5 + 0.1 * (a + 0.5) : a > 1 ? 1 : a; }, -2, 2},
        {CUDNN_POINTWISE_ELU_FWD, false, [](double a, double) { return a < 0 ? 1.5 * (std::exp(a) - 1) : a; }, -2, 2},
        {CUDNN_POINTWISE_SOFTPLUS_FWD, false, [](double a, double) { return std::log(1 + std::exp(2 * a)) / 2; }, -2, 2},
        {CUDNN_POINTWISE_SWISH_FWD, false, [](double a, double) { return a / (1 + std::exp(-0.7 * a)); }, -3, 3},
        {CUDNN_POINTWISE_CMP_EQ, true, [](double a, double b) { return a == b; }, -2, 2}, {CUDNN_POINTWISE_CMP_NEQ, true, [](double a, double b) { return a != b; }, -2, 2},
        {CUDNN_POINTWISE_CMP_GT, true, [](double a, double b) { return a > b; }, -2, 2}, {CUDNN_POINTWISE_CMP_GE, true, [](double a, double b) { return a >= b; }, -2, 2},
        {CUDNN_POINTWISE_CMP_LT, true, [](double a, double b) { return a < b; }, -2, 2}, {CUDNN_POINTWISE_CMP_LE, true, [](double a, double b) { return a <= b; }, -2, 2},
        {CUDNN_POINTWISE_LOGICAL_AND, true, [](double a, double b) { return a * b != 0; }, -2, 2}, {CUDNN_POINTWISE_LOGICAL_OR, true, [](double a, double b) { return a * a + b * b != 0; }, -2, 2},
        {CUDNN_POINTWISE_LOGICAL_NOT, false, [](double a, double) { return a == 0; }, -2, 2},
    };
    const std::vector<Attr> knobs = {f64(CUDNN_ATTR_POINTWISE_RELU_LOWER_CLIP, -0.5), f64(CUDNN_ATTR_POINTWISE_RELU_UPPER_CLIP, 1), f64(CUDNN_ATTR_POINTWISE_RELU_LOWER_CLIP_SLOPE, 0.1),
                                     f64(CUDNN_ATTR_POINTWISE_ELU_ALPHA, 1.5), f64(CUDNN_ATTR_POINTWISE_SOFTPLUS_BETA, 2), f64(CUDNN_ATTR_POINTWISE_SWISH_BETA, 0.7)};
    std::set<int> tried;
    for (const Mode& m : modes) {
        tried.insert(m.mode);
        const std::string id = "pointwise " + std::to_string(m.mode);
        const bool logical = m.mode >= CUDNN_POINTWISE_CMP_EQ;
        Graph g(h);
        // the second operand is broadcast; comparisons see equal values and zeros, and give packed bits
        const Dims d = {2, 3, 13}, bd = {1, 3, 1};
        Tensor &x = g.tensor(d, CUDNN_DATA_FLOAT, ordered(d, {0, 2, 1})).random(), &b = g.tensor(bd).random(), &y = g.tensor(d, logical ? CUDNN_DATA_BOOLEAN : CUDNN_DATA_FLOAT);
        for (Tensor* t : {&x, &b}) {
            Values v = t->read();
            for (double& e : v) { e = m.lo + (e + 1) / 2 * (m.hi - m.lo); if (logical) e = std::round(e); }
            t->fill(v);
        }
        const Values xv = x.read(), bv = b.read();
        Values want(xv.size());
        const double a1 = logical ? 1 : 0.75, a2 = logical ? 1 : 1.25;
        each(d, [&](const Dims& i, int64_t k) { want[k] = m.f(a1 * xv[k], a2 * bv[at(i, d, bd)]); });
        std::vector<std::pair<cudnnBackendAttributeName_t, Tensor*>> ports = {{A(POINTWISE_XDESC), &x}, {A(POINTWISE_YDESC), &y}};
        if (m.two) ports.push_back({A(POINTWISE_BDESC), &b});
        const Desc op = g.op(OP(POINTWISE), ports, {desc(A(POINTWISE_PW_DESCRIPTOR), {pointwise(g, m.mode, knobs)}), f64(A(POINTWISE_ALPHA1), a1), f64(A(POINTWISE_ALPHA2), a2)});
        if (ok(g.status, id) && ok(g.run({op}), id)) same(y.read(), want, 3e-6, id);
        // the wrong number of operands
        ports = {{A(POINTWISE_XDESC), &x}, {A(POINTWISE_YDESC), &y}};
        if (!m.two) ports.push_back({A(POINTWISE_BDESC), &b});
        g.op(OP(POINTWISE), ports, {desc(A(POINTWISE_PW_DESCRIPTOR), {pointwise(g, m.mode, knobs)})});
        is(g.status, CUDNN_STATUS_BAD_PARAM, id + " operands");
    }
    // the gradients: dx = dy f'(x)
    const cudnnPointwiseMode_t pairs[][2] = {{CUDNN_POINTWISE_RELU_FWD, CUDNN_POINTWISE_RELU_BWD}, {CUDNN_POINTWISE_TANH_FWD, CUDNN_POINTWISE_TANH_BWD},
        {CUDNN_POINTWISE_SIGMOID_FWD, CUDNN_POINTWISE_SIGMOID_BWD}, {CUDNN_POINTWISE_ELU_FWD, CUDNN_POINTWISE_ELU_BWD}, {CUDNN_POINTWISE_GELU_FWD, CUDNN_POINTWISE_GELU_BWD},
        {CUDNN_POINTWISE_SOFTPLUS_FWD, CUDNN_POINTWISE_SOFTPLUS_BWD}, {CUDNN_POINTWISE_SWISH_FWD, CUDNN_POINTWISE_SWISH_BWD},
        {CUDNN_POINTWISE_GELU_APPROX_TANH_FWD, CUDNN_POINTWISE_GELU_APPROX_TANH_BWD}};
    for (const auto& p : pairs) {
        tried.insert(p[1]);
        const Mode* m = nullptr;
        for (const Mode& c : modes) if (c.mode == p[0]) m = &c;
        Graph g(h);
        Tensor &x = g.tensor({40}).random(3), &dy = g.tensor({40}).random(), &dx = g.tensor({40});
        const Values xv = x.read(), gv = dy.read();
        Values want(40);
        for (int i = 0; i < 40; ++i) want[i] = gv[i] * (m->f(xv[i] + 1e-6, 0) - m->f(xv[i] - 1e-6, 0)) / 2e-6;
        const std::string id = "pointwise gradient " + std::to_string(p[1]);
        const Desc op = g.op(OP(POINTWISE), {{A(POINTWISE_XDESC), &x}, {A(POINTWISE_DYDESC), &dy}, {A(POINTWISE_DXDESC), &dx}}, {desc(A(POINTWISE_PW_DESCRIPTOR), {pointwise(g, p[1], knobs)})});
        if (ok(g.status, id) && ok(g.run({op}), id)) same(dx.read(), want, 2e-6, id);
        // far from 0 the activations are x, a constant or 0, and so are their gradients: no NaN, no overflow
        x.fill({1e4}); dy.fill({1});
        ok(g.run({op}), id + " far");
        for (double e : dx.read()) if (!check(std::isfinite(e) && e >= 0 && e <= 1, id + " far from 0")) break;
        x.fill({-1e4});
        ok(g.run({op}), id + " far");
        for (double e : dx.read()) if (!check(std::isfinite(e) && std::fabs(e) <= 0.11, id + " far below 0")) break;
    }
    {   // the index along an axis, and a choice by packed bits
        Graph g(h);
        const Dims d = {2, 3, 5};
        Tensor &x = g.tensor(d).random(), &b = g.tensor(d).random(), &t = g.tensor(d, CUDNN_DATA_BOOLEAN), &y = g.tensor(d), &n = g.tensor(d, CUDNN_DATA_INT32);
        Values pick(30), want(30), index(30);
        for (double& e : pick) e = rnd() > 0;
        t.fill(pick);
        const Values xv = x.read(), bv = b.read();
        each(d, [&](const Dims& i, int64_t k) { want[k] = pick[k] ? xv[k] : bv[k]; index[k] = static_cast<double>(i[1]); });
        tried.insert({CUDNN_POINTWISE_GEN_INDEX, CUDNN_POINTWISE_BINARY_SELECT});
        const Desc sel = g.op(OP(POINTWISE), {{A(POINTWISE_XDESC), &x}, {A(POINTWISE_BDESC), &b}, {A(POINTWISE_TDESC), &t}, {A(POINTWISE_YDESC), &y}},
                              {desc(A(POINTWISE_PW_DESCRIPTOR), {pointwise(g, CUDNN_POINTWISE_BINARY_SELECT)})});
        const Desc gen = g.op(OP(POINTWISE), {{A(POINTWISE_XDESC), &x}, {A(POINTWISE_YDESC), &n}},
                              {desc(A(POINTWISE_PW_DESCRIPTOR), {pointwise(g, CUDNN_POINTWISE_GEN_INDEX, {i64(CUDNN_ATTR_POINTWISE_AXIS, {1})})})});
        ok(g.run({sel, gen}), "select and index");
        same(y.read(), want, 0, "select"); same(n.read(), index, 0, "index");
        g.op(OP(POINTWISE), {{A(POINTWISE_XDESC), &x}, {A(POINTWISE_YDESC), &n}},
             {desc(A(POINTWISE_PW_DESCRIPTOR), {pointwise(g, CUDNN_POINTWISE_GEN_INDEX, {i64(CUDNN_ATTR_POINTWISE_AXIS, {3})})})});
        is(g.status, CUDNN_STATUS_BAD_PARAM_OUT_OF_BOUND, "an axis the tensor does not have");
    }
    {   // integers divide toward zero; NaNs in a maximum
        Graph g(h);
        Tensor &x = g.tensor({4}, CUDNN_DATA_INT32).fill({7, -7, 9, 5}), &b = g.tensor({4}, CUDNN_DATA_INT32).fill({2, 2, -4, 5}), &y = g.tensor({4}, CUDNN_DATA_INT32);
        Tensor &p = g.tensor({3}).fill({NAN, 1, 2}), &q = g.tensor({3}).fill({4, NAN, 3}), &lose = g.tensor({3}), &keep = g.tensor({3});
        std::vector<Desc> ops = {g.op(OP(POINTWISE), {{A(POINTWISE_XDESC), &x}, {A(POINTWISE_BDESC), &b}, {A(POINTWISE_YDESC), &y}},
                                      {desc(A(POINTWISE_PW_DESCRIPTOR), {pointwise(g, CUDNN_POINTWISE_DIV, {}, CUDNN_DATA_INT32)})})};
        for (Tensor* t : {&lose, &keep})
            ops.push_back(g.op(OP(POINTWISE), {{A(POINTWISE_XDESC), &p}, {A(POINTWISE_BDESC), &q}, {A(POINTWISE_YDESC), t}},
                {desc(A(POINTWISE_PW_DESCRIPTOR), {pointwise(g, CUDNN_POINTWISE_MAX, {value(CUDNN_ATTR_POINTWISE_NAN_PROPAGATION, CUDNN_TYPE_NAN_PROPOGATION, t == &keep ? CUDNN_PROPAGATE_NAN : CUDNN_NOT_PROPAGATE_NAN)})})}));
        ok(g.run(ops), "integer division, NaN");
        same(y.read(), {3, -3, -2, 1}, 0, "integer division");
        same(lose.read(), {4, 1, 3}, 0, "maximum without NaN"); same(keep.read(), {NAN, NAN, 3}, 0, "maximum with NaN");
    }
    check(tried.size() == 51, "every pointwise mode is tried: " + std::to_string(tried.size()));
}

// ── Reductions ───────────────────────────────────────────────────────────────
void reductions(cudnnHandle_t h) {
    struct Mode { cudnnReduceTensorOp_t op; double start; std::function<double(double, double)> step; std::function<double(double, double)> end; };
    auto id = [](double s, double) { return s; };
    const Mode modes[] = {
        {CUDNN_REDUCE_TENSOR_ADD, 0, [](double s, double v) { return s + v; }, id}, {CUDNN_REDUCE_TENSOR_MUL, 1, [](double s, double v) { return s * v; }, id},
        {CUDNN_REDUCE_TENSOR_MIN, 1e9, [](double s, double v) { return std::min(s, v); }, id}, {CUDNN_REDUCE_TENSOR_MAX, -1e9, [](double s, double v) { return std::max(s, v); }, id},
        {CUDNN_REDUCE_TENSOR_AMAX, 0, [](double s, double v) { return std::max(s, std::fabs(v)); }, id}, {CUDNN_REDUCE_TENSOR_AVG, 0, [](double s, double v) { return s + v; }, [](double s, double n) { return s / n; }},
        {CUDNN_REDUCE_TENSOR_NORM1, 0, [](double s, double v) { return s + std::fabs(v); }, id}, {CUDNN_REDUCE_TENSOR_NORM2, 0, [](double s, double v) { return s + v * v; }, [](double s, double) { return std::sqrt(s); }},
        {CUDNN_REDUCE_TENSOR_MUL_NO_ZEROS, 1, [](double s, double v) { return v == 0 ? s : s * v; }, id}};
    const Dims d = {3, 4, 5};
    for (const Mode& m : modes)
        for (const Dims& to : {Dims{3, 1, 5}, Dims{1, 1, 1}, Dims{3, 2, 1}}) {
            Graph g(h);
            Tensor &x = g.tensor(d, CUDNN_DATA_FLOAT, ordered(d, {2, 0, 1})).random(2), &y = g.tensor(to, CUDNN_DATA_DOUBLE);
            Values xv = x.read();
            xv[7] = 0; x.fill(xv);
            Values want(count(to), m.start);
            each(d, [&](const Dims& i, int64_t k) { double& w = want[at(i, d, to)]; w = m.step(w, xv[k]); });
            for (double& w : want) w = m.end(w, static_cast<double>(count(d)) / count(to));
            const Desc r = g.make(CUDNN_BACKEND_REDUCTION_DESCRIPTOR, {value(CUDNN_ATTR_REDUCTION_OPERATOR, CUDNN_TYPE_REDUCTION_OPERATOR_TYPE, m.op), type(CUDNN_ATTR_REDUCTION_COMP_TYPE, CUDNN_DATA_FLOAT)});
            const std::string name = "reduction " + std::to_string(m.op);
            ok(g.run({g.op(OP(REDUCTION), {{A(REDUCTION_XDESC), &x}, {A(REDUCTION_YDESC), &y}}, {desc(A(REDUCTION_DESC), {r})})}), name);
            same(y.read(), want, 1e-9, name);
        }
}

// ── Matrix products ──────────────────────────────────────────────────────────
void products(cudnnHandle_t h) {
    struct Case { std::string name; Dims a, b, c; cudnnDataType_t type; bool limits; };
    const Case all[] = {{"plain", {5, 7}, {7, 4}, {5, 4}, CUDNN_DATA_FLOAT, false}, {"batches", {2, 3, 5, 7}, {2, 3, 7, 4}, {2, 3, 5, 4}, CUDNN_DATA_FLOAT, false},
        {"broadcast", {2, 1, 5, 7}, {1, 3, 7, 4}, {2, 3, 5, 4}, CUDNN_DATA_FLOAT, false}, {"grouped", {2, 6, 3, 4}, {2, 2, 4, 5}, {2, 6, 3, 5}, CUDNN_DATA_FLOAT, false},
        {"double", {3, 5, 7}, {3, 7, 4}, {3, 5, 4}, CUDNN_DATA_DOUBLE, false}, {"int32", {3, 5, 7}, {3, 7, 4}, {3, 5, 4}, CUDNN_DATA_INT32, false},
        {"half", {3, 5, 7}, {3, 7, 4}, {3, 5, 4}, CUDNN_DATA_HALF, false}, {"limited", {3, 5, 7}, {3, 7, 4}, {3, 5, 4}, CUDNN_DATA_FLOAT, true}};
    for (const Case& t : all) {
        Graph g(h);
        const size_t r = t.c.size();
        std::vector<int> turned;
        for (size_t i = 0; i < r; ++i) turned.push_back(static_cast<int>(i));
        std::swap(turned[r - 1], turned[r - 2]);
        const double scale = t.type == CUDNN_DATA_INT32 ? 50 : 1;
        Tensor &a = g.tensor(t.a, t.type, ordered(t.a, turned, 1)).random(scale), &b = g.tensor(t.b, t.type).random(scale), &c = g.tensor(t.c, t.type, ordered(t.c, turned));
        const Values av = a.read(), bv = b.read();
        const Values lm = {5, 2, 0}, ln = {3}, lk = {7, 4, 1};
        std::vector<std::pair<cudnnBackendAttributeName_t, Tensor*>> ports = {{A(MATMUL_ADESC), &a}, {A(MATMUL_BDESC), &b}, {A(MATMUL_CDESC), &c}};
        if (t.limits) {
            ports.push_back({A(MATMUL_GEMM_M_OVERRIDE_DESC), &g.tensor({3, 1, 1}, CUDNN_DATA_INT32).fill(lm)});
            ports.push_back({A(MATMUL_GEMM_N_OVERRIDE_DESC), &g.tensor({1, 1, 1}, CUDNN_DATA_INT64).fill(ln)});
            ports.push_back({A(MATMUL_GEMM_K_OVERRIDE_DESC), &g.tensor({3, 1, 1}, CUDNN_DATA_INT32).fill(lk)});
        }
        Values want(count(t.c), 0);
        const Dims cb(t.c.begin(), t.c.end() - 2), ab(t.a.begin(), t.a.end() - 2), bb(t.b.begin(), t.b.end() - 2);
        const int64_t M = t.c[r - 2], N = t.c[r - 1], K = t.a[r - 1];
        each(t.c, [&](const Dims& i, int64_t n) {
            const Dims batch(i.begin(), i.end() - 2);
            const int64_t e = cb.empty() ? 0 : i[0];
            if (t.limits && (i[r - 2] >= lm[e] || i[r - 1] >= ln[0])) { want[n] = -7; return; }
            for (int64_t k = 0; k < (t.limits ? static_cast<int64_t>(lk[e]) : K); ++k)
                want[n] += av[(at(batch, cb, ab) * M + i[r - 2]) * K + k] * bv[(at(batch, cb, bb) * K + k) * N + i[r - 1]];
        });
        const Desc m = g.make(CUDNN_BACKEND_MATMUL_DESCRIPTOR, {type(CUDNN_ATTR_MATMUL_COMP_TYPE, t.type), f64(CUDNN_ATTR_MATMUL_PADDING_VALUE, -7)});
        const Desc op = g.op(OP(MATMUL), ports, {desc(A(MATMUL_DESC), {m})});
        if (ok(g.status, "product " + t.name) && ok(g.run({op}), "product " + t.name))
            same(c.read(), want, t.type == CUDNN_DATA_HALF ? 5e-3 : t.type == CUDNN_DATA_FLOAT ? 2e-6 : 1e-13, "product " + t.name);
        g.op(OP(MATMUL), {{A(MATMUL_ADESC), &b}, {A(MATMUL_BDESC), &a}, {A(MATMUL_CDESC), &c}}, {desc(A(MATMUL_DESC), {m})});
        is(g.status, CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH, "a product of matrices that do not go together");
    }
}

// ── Normalizations ───────────────────────────────────────────────────────────
struct Norm { cudnnBackendNormMode_t mode; Dims x, stats, params; };
struct Moments { Values mean, var; };
Moments moments(const Norm& n, const Values& x) {
    const size_t s = static_cast<size_t>(count(n.stats));
    const double per = static_cast<double>(count(n.x)) / s;
    Moments m{Values(s, 0), Values(s, 0)};
    if (n.mode != CUDNN_RMS_NORM) each(n.x, [&](const Dims& i, int64_t k) { m.mean[at(i, n.x, n.stats)] += x[k] / per; });
    each(n.x, [&](const Dims& i, int64_t k) { const int64_t e = at(i, n.x, n.stats); m.var[e] += (x[k] - m.mean[e]) * (x[k] - m.mean[e]) / per; });
    return m;
}
Values normalized(const Norm& n, const Values& x, const Values& scale, const Values& bias, double eps) {
    const Moments m = moments(n, x);
    Values y(x.size());
    each(n.x, [&](const Dims& i, int64_t k) {
        const int64_t e = at(i, n.x, n.stats), p = at(i, n.x, n.params);
        y[k] = (x[k] - m.mean[e]) / std::sqrt(m.var[e] + eps) * scale[p] + bias[p];
    });
    return y;
}
void norms(cudnnHandle_t h) {
    const auto D = CUDNN_DATA_DOUBLE;
    const Norm all[] = {{CUDNN_INSTANCE_NORM, {2, 3, 4, 5}, {2, 3, 1, 1}, {1, 3, 1, 1}}, {CUDNN_BATCH_NORM, {4, 3, 2, 5}, {1, 3, 1, 1}, {1, 3, 1, 1}},
                        {CUDNN_LAYER_NORM, {2, 3, 4, 5}, {2, 1, 1, 1}, {1, 3, 4, 5}}, {CUDNN_LAYER_NORM, {4, 3, 6}, {4, 3, 1}, {1, 1, 6}},
                        {CUDNN_RMS_NORM, {4, 3, 6}, {4, 3, 1}, {1, 1, 6}}, {CUDNN_ADA_LAYER_NORM, {4, 3, 6}, {4, 3, 1}, {4, 1, 6}}};
    for (const Norm& n : all) {
        const std::string id = "normalization " + std::to_string(n.mode);
        const double eps = 0.01, f = 0.3, per = static_cast<double>(count(n.x)) / count(n.stats);
        const bool rms = n.mode == CUDNN_RMS_NORM;
        Graph g(h);
        Tensor &x = g.tensor(n.x, D).random(2), &s = g.tensor(n.params, D).random(), &b = g.tensor(n.params, D).random(), &y = g.tensor(n.x, D), &e = g.scalar(eps, D), &fac = g.scalar(f, D),
               &mean = g.tensor(n.stats, D), &inv = g.tensor(n.stats, D), &rm = g.tensor(n.stats, D).random(), &rv = g.tensor(n.stats, D).random(), &um = g.tensor(n.stats, D), &uv = g.tensor(n.stats, D);
        Values xv = x.read(), sv = s.read();
        const Values bv = b.read();
        const Moments m = moments(n, xv);
        const Values want = normalized(n, xv, sv, bv, eps);
        std::vector<std::pair<cudnnBackendAttributeName_t, Tensor*>> ports = {{A(NORM_FWD_XDESC), &x}, {A(NORM_FWD_SCALE_DESC), &s}, {A(NORM_FWD_BIAS_DESC), &b}, {A(NORM_FWD_EPSILON_DESC), &e},
            {A(NORM_FWD_YDESC), &y}, {A(NORM_FWD_MEAN_DESC), &mean}, {A(NORM_FWD_INV_VARIANCE_DESC), &inv}, {A(NORM_FWD_EXP_AVG_FACTOR_DESC), &fac}, {A(NORM_FWD_INPUT_RUNNING_MEAN_DESC), &rm},
            {A(NORM_FWD_INPUT_RUNNING_VAR_DESC), &rv}, {A(NORM_FWD_OUTPUT_RUNNING_MEAN_DESC), &um}, {A(NORM_FWD_OUTPUT_RUNNING_VAR_DESC), &uv}};
        const Attr mode = value(A(NORM_FWD_MODE), CUDNN_TYPE_NORM_MODE, n.mode), train = value(A(NORM_FWD_PHASE), CUDNN_TYPE_NORM_FWD_PHASE, CUDNN_NORM_FWD_TRAINING),
                   infer = value(A(NORM_FWD_PHASE), CUDNN_TYPE_NORM_FWD_PHASE, CUDNN_NORM_FWD_INFERENCE);
        const Desc op = g.op(OP(NORM_FORWARD), ports, {mode, train});
        if (!ok(g.status, id) || !ok(g.run({op}), id)) continue;
        same(y.read(), want, 1e-12, id + " y");
        same(mean.read(), m.mean, 1e-12, id + " mean");
        Values wi = m.var, wm = rm.read(), wv = rv.read();
        for (size_t i = 0; i < wi.size(); ++i) {
            wi[i] = 1 / std::sqrt(m.var[i] + eps);
            wm[i] = (1 - f) * wm[i] + f * m.mean[i];
            wv[i] = (1 - f) * wv[i] + f * m.var[i] * per / (per - 1);
        }
        same(inv.read(), wi, 1e-12, id + " inverse deviation"); same(um.read(), wm, 1e-12, id + " running mean"); same(uv.read(), wv, 1e-12, id + " running variance");
        // inference: with given statistics, and without
        std::vector<std::pair<cudnnBackendAttributeName_t, Tensor*>> few(ports.begin(), ports.begin() + 5), given(ports.begin(), ports.begin() + 7);
        if (n.mode != CUDNN_BATCH_NORM) {
            y.fill({0});
            ok(g.run({g.op(OP(NORM_FORWARD), few, {mode, infer})}), id + " inference");
            same(y.read(), want, 1e-12, id + " inference");
        } else {
            g.op(OP(NORM_FORWARD), few, {mode, infer});
            is(g.status, CUDNN_STATUS_NOT_SUPPORTED, "batch norm inference without statistics");
        }
        if (!rms) mean.fill({0.5});
        inv.fill({2});
        ok(g.run({g.op(OP(NORM_FORWARD), given, {mode, infer})}), id + " with statistics");
        Values wy(xv.size());
        each(n.x, [&](const Dims& i, int64_t k) { const int64_t p = at(i, n.x, n.params); wy[k] = (xv[k] - (rms ? 0 : 0.5)) * 2 * sv[p] + bv[p]; });
        same(y.read(), wy, 1e-12, id + " with statistics");

        // backward, from the statistics of the forward pass or from epsilon
        mean.fill(m.mean); inv.fill(wi);
        Tensor &dy = g.tensor(n.x, D).random(), &dx = g.tensor(n.x, D), &ds = g.tensor(n.params, D), &db = g.tensor(n.params, D);
        const Values gv = dy.read();
        Values v = xv, w = sv, c = bv;
        const auto fn = [&] { return normalized(n, v, w, c, eps); };
        const Values wx = slopes(v, gv, fn), ws = slopes(w, gv, fn), wb = slopes(c, gv, fn);
        for (int pass = 0; pass < 2; ++pass) {
            std::vector<std::pair<cudnnBackendAttributeName_t, Tensor*>> back = {{A(NORM_BWD_XDESC), &x}, {A(NORM_BWD_SCALE_DESC), &s}, {A(NORM_BWD_DYDESC), &dy}, {A(NORM_BWD_DXDESC), &dx},
                                                                                 {A(NORM_BWD_DSCALE_DESC), &ds}, {A(NORM_BWD_DBIAS_DESC), &db}};
            if (pass == 0) { back.push_back({A(NORM_BWD_MEAN_DESC), &mean}); back.push_back({A(NORM_BWD_INV_VARIANCE_DESC), &inv}); }
            else back.push_back({A(NORM_BWD_EPSILON_DESC), &e});
            for (Tensor* t : {&dx, &ds, &db}) t->fill({0});
            const std::string at2 = id + (pass ? " backward from epsilon" : " backward");
            ok(g.run({g.op(OP(NORM_BACKWARD), back, {value(A(NORM_BWD_MODE), CUDNN_TYPE_NORM_MODE, n.mode)})}), at2);
            same(dx.read(), wx, 1e-7, at2 + " dx"); same(ds.read(), ws, 1e-7, at2 + " dscale"); same(db.read(), wb, 1e-7, at2 + " dbias");
        }
    }
    Graph g(h);
    Tensor &x = g.tensor({2, 4, 3}).random(), &y = g.tensor({2, 4, 3}), &e = g.scalar(0.1);
    g.op(OP(NORM_FORWARD), {{A(NORM_FWD_XDESC), &x}, {A(NORM_FWD_YDESC), &y}, {A(NORM_FWD_EPSILON_DESC), &e}},
         {value(A(NORM_FWD_MODE), CUDNN_TYPE_NORM_MODE, CUDNN_GROUP_NORM), value(A(NORM_FWD_PHASE), CUDNN_TYPE_NORM_FWD_PHASE, CUDNN_NORM_FWD_INFERENCE)});
    is(g.status, CUDNN_STATUS_NOT_SUPPORTED, "group norm");
}

// Batch normalization in parts: statistics, finalize, y = eqScale x + eqBias, and the backward weights.
void batchNormParts(cudnnHandle_t h) {
    const auto D = CUDNN_DATA_DOUBLE;
    const Norm n = {CUDNN_BATCH_NORM, {4, 3, 2, 5}, {1, 3, 1, 1}, {1, 3, 1, 1}};
    const double eps = 0.01, f = 0.2, per = 40;
    Graph g(h);
    Tensor &x = g.tensor(n.x, D).random(2), &sum = g.tensor(n.stats, D), &sq = g.tensor(n.stats, D), &s = g.tensor(n.stats, D).random(), &b = g.tensor(n.stats, D).random(), &rm = g.tensor(n.stats, D).random(),
           &rv = g.tensor(n.stats, D).random(), &um = g.tensor(n.stats, D), &uv = g.tensor(n.stats, D), &mean = g.tensor(n.stats, D), &inv = g.tensor(n.stats, D), &es = g.tensor(n.stats, D), &eb = g.tensor(n.stats, D),
           &cnt = g.scalar(per, CUDNN_DATA_INT64), &e = g.scalar(eps, D), &fac = g.scalar(f, D);
    Values xv = x.read();
    const Values sv = s.read(), bv = b.read(), rmv = rm.read(), rvv = rv.read();
    const Moments m = moments(n, xv);
    const Desc stats = g.op(OP(GEN_STATS), {{A(GENSTATS_XDESC), &x}, {A(GENSTATS_SUMDESC), &sum}, {A(GENSTATS_SQSUMDESC), &sq}},
                            {value(A(GENSTATS_MODE), CUDNN_TYPE_GENSTATS_MODE, CUDNN_GENSTATS_SUM_SQSUM), type(A(GENSTATS_MATH_PREC), D)});
    const std::vector<std::pair<cudnnBackendAttributeName_t, Tensor*>> ports = {{A(BN_FINALIZE_SCALE_DESC), &s}, {A(BN_FINALIZE_BIAS_DESC), &b}, {A(BN_FINALIZE_PREV_RUNNING_MEAN_DESC), &rm},
        {A(BN_FINALIZE_PREV_RUNNING_VAR_DESC), &rv}, {A(BN_FINALIZE_EPSILON_DESC), &e}, {A(BN_FINALIZE_SAVED_MEAN_DESC), &mean}, {A(BN_FINALIZE_SAVED_INV_STD_DESC), &inv}, {A(BN_FINALIZE_EQ_SCALE_DESC), &es},
        {A(BN_FINALIZE_EQ_BIAS_DESC), &eb}, {A(BN_FINALIZE_Y_SUM_DESC), &sum}, {A(BN_FINALIZE_Y_SQ_SUM_DESC), &sq}, {A(BN_FINALIZE_ACCUM_COUNT_DESC), &cnt}, {A(BN_FINALIZE_EXP_AVERATE_FACTOR_DESC), &fac},
        {A(BN_FINALIZE_UPDATED_RUNNING_MEAN_DESC), &um}, {A(BN_FINALIZE_UPDATED_RUNNING_VAR_DESC), &uv}};
    const Attr prec = type(A(BN_FINALIZE_MATH_PREC), D);
    const Desc fin = g.op(OP(BN_FINALIZE_STATISTICS), ports, {prec, value(A(BN_FINALIZE_STATS_MODE), CUDNN_TYPE_BN_FINALIZE_STATS_MODE, CUDNN_BN_FINALIZE_STATISTICS_TRAINING)});
    ok(g.status, "finalize statistics");
    ok(g.run({stats, fin}), "batch norm statistics");
    Values wSum(3, 0), wSq(3, 0), wInv(3), wm(3), wv(3), wes(3), web(3);
    each(n.x, [&](const Dims& i, int64_t k) { wSum[i[1]] += xv[k]; wSq[i[1]] += xv[k] * xv[k]; });
    for (int i = 0; i < 3; ++i) {
        wInv[i] = 1 / std::sqrt(m.var[i] + eps);
        wm[i] = (1 - f) * rmv[i] + f * m.mean[i];
        wv[i] = (1 - f) * rvv[i] + f * m.var[i] * per / (per - 1);
        wes[i] = sv[i] * wInv[i];
        web[i] = bv[i] - m.mean[i] * wes[i];
    }
    same(sum.read(), wSum, 1e-12, "sums"); same(sq.read(), wSq, 1e-12, "sums of squares"); same(mean.read(), m.mean, 1e-12, "saved mean"); same(inv.read(), wInv, 1e-11, "saved inverse deviation");
    same(um.read(), wm, 1e-12, "updated mean"); same(uv.read(), wv, 1e-12, "updated variance"); same(es.read(), wes, 1e-11, "equivalent scale"); same(eb.read(), web, 1e-11, "equivalent bias");

    // the gradient: dbias, dscale, and dx = eqDy dy + eqX x + eqB
    Tensor &dy = g.tensor(n.x, D).random(), &ds = g.tensor(n.stats, D), &db = g.tensor(n.stats, D), &ed = g.tensor(n.stats, D), &ex = g.tensor(n.stats, D), &ec = g.tensor(n.stats, D);
    const Values gv = dy.read();
    ok(g.run({g.op(OP(BN_BWD_WEIGHTS), {{A(BN_BWD_WEIGHTS_MEAN_DESC), &mean}, {A(BN_BWD_WEIGHTS_INVSTD_DESC), &inv}, {A(BN_BWD_WEIGHTS_BN_SCALE_DESC), &s}, {A(BN_BWD_WEIGHTS_X_DESC), &x}, {A(BN_BWD_WEIGHTS_DY_DESC), &dy},
        {A(BN_BWD_WEIGHTS_DBN_SCALE_DESC), &ds}, {A(BN_BWD_WEIGHTS_DBN_BIAS_DESC), &db}, {A(BN_BWD_WEIGHTS_EQ_DY_SCALE_DESC), &ed}, {A(BN_BWD_WEIGHTS_EQ_X_SCALE_DESC), &ex}, {A(BN_BWD_WEIGHTS_EQ_BIAS), &ec}},
        {type(A(BN_BWD_WEIGHTS_MATH_PREC), D)})}), "backward weights");
    Values v = xv, w = sv, c = bv;
    const auto fn = [&] { return normalized(n, v, w, c, eps); };
    same(ds.read(), slopes(w, gv, fn), 1e-7, "dscale"); same(db.read(), slopes(c, gv, fn), 1e-7, "dbias");
    const Values a = ed.read(), p = ex.read(), q = ec.read();
    Values dx(xv.size());
    each(n.x, [&](const Dims& i, int64_t k) { dx[k] = a[i[1]] * gv[k] + p[i[1]] * xv[k] + q[i[1]]; });
    same(dx, slopes(v, gv, fn), 1e-7, "dx from the equivalent scales");

    // inference takes the running statistics
    const std::vector<std::pair<cudnnBackendAttributeName_t, Tensor*>> few(ports.begin(), ports.begin() + 9);
    rv.fill({2});
    ok(g.run({g.op(OP(BN_FINALIZE_STATISTICS), few, {prec, value(A(BN_FINALIZE_STATS_MODE), CUDNN_TYPE_BN_FINALIZE_STATS_MODE, CUDNN_BN_FINALIZE_STATISTICS_INFERENCE)})}), "finalize inference");
    for (int i = 0; i < 3; ++i) { wes[i] = sv[i] / std::sqrt(2 + eps); web[i] = bv[i] - rmv[i] * wes[i]; }
    same(es.read(), wes, 1e-12, "inference scale"); same(eb.read(), web, 1e-12, "inference bias");
}

// ── Concat, reshape, signal ──────────────────────────────────────────────────
void moves(cudnnHandle_t h) {
    for (int inplace = -1; inplace < 2; ++inplace) {
        Graph g(h);
        Tensor &a = g.tensor({2, 3, 4}).random(), &b = g.tensor({2, 2, 4}).random(), &y = g.tensor({2, 5, 4}, CUDNN_DATA_FLOAT, ordered({2, 5, 4}, {2, 0, 1})).fill({9});
        const Values av = a.read(), bv = b.read();
        Values want(40);
        each({2, 5, 4}, [&](const Dims& i, int64_t k) {
            const bool first = i[1] < 3;
            want[k] = (first ? 0 : 1) == inplace ? 9 : first ? av[(i[0] * 3 + i[1]) * 4 + i[2]] : bv[(i[0] * 2 + i[1] - 3) * 4 + i[2]];
        });
        std::vector<Attr> more = {desc(A(CONCAT_INPUT_DESCS), {a.d, b.d}), i64(A(CONCAT_AXIS), {1})};
        if (inplace >= 0) more.push_back(i64(A(CONCAT_INPLACE_INDEX), {inplace}));
        ok(g.run({g.op(OP(CONCAT), {{A(CONCAT_OUTPUT_DESC), &y}}, more)}), "concat");
        same(y.read(), want, 0, "concat in place " + std::to_string(inplace));
        g.op(OP(CONCAT), {{A(CONCAT_OUTPUT_DESC), &y}}, {desc(A(CONCAT_INPUT_DESCS), {a.d, b.d}), i64(A(CONCAT_AXIS), {2})});
        is(g.status, CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH, "concat along another axis");
    }
    {   // a reshape names x's memory by other dims: here its transpose
        Graph g(h);
        Tensor &x = g.tensor({3, 5}).random(), &y = g.tensor({5, 3}, CUDNN_DATA_FLOAT, {1, 5}), &z = g.tensor({15}, CUDNN_DATA_INT32);
        const Values xv = x.read();
        Values want(15);
        each({5, 3}, [&](const Dims& i, int64_t k) { want[k] = xv[i[1] * 5 + i[0]]; });
        ok(g.run({g.op(OP(RESHAPE), {{A(RESHAPE_XDESC), &x}, {A(RESHAPE_YDESC), &y}})}), "reshape");
        same(y.read(), want, 0, "reshape");
        g.op(OP(RESHAPE), {{A(RESHAPE_XDESC), &x}, {A(RESHAPE_YDESC), &z}});
        is(g.status, CUDNN_STATUS_BAD_PARAM, "a reshape to another type");
    }
    for (cudnnDataType_t t : {CUDNN_DATA_INT32, CUDNN_DATA_INT64}) {   // one thread waits for what the other sets
        cudnnHandle_t h2;
        cudnnCreate(&h2);
        Graph g(h), g2(h2);
        Tensor &x = g.tensor({64}).random(), &y = g.tensor({64}), &flag = g.tensor({1}, t).fill({3});
        const Values xv = x.read();
        auto signal = [&](Graph& on, cudnnSignalMode_t m, Tensor& from, Tensor& to) {
            return on.op(OP(SIGNAL), {{A(SIGNAL_FLAGDESC), &flag}, {A(SIGNAL_XDESC), &from}, {A(SIGNAL_YDESC), &to}},
                         {value(A(SIGNAL_MODE), CUDNN_TYPE_SIGNAL_MODE, m), i64(A(SIGNAL_VALUE), {42})});
        };
        Tensor& out = g.tensor({64});
        const Desc wait = signal(g, CUDNN_SIGNAL_WAIT, y, out), give = signal(g2, CUDNN_SIGNAL_SET, x, y);
        const Desc p1 = g.plan(g.graph({wait})), v1 = g.pack({&y, &out, &flag}), p2 = g2.plan(g2.graph({give})), v2 = g2.pack({&x, &y, &flag});
        std::atomic<int> done{0};
        cudnnStatus_t s = CUDNN_STATUS_INTERNAL_ERROR;
        std::thread waiter([&] { s = cudnnBackendExecute(h, p1, v1); done = 1; });
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        check(!done, "a signal is waited for");
        ok(cudnnBackendExecute(h2, p2, v2), "signal set");
        waiter.join();
        ok(s, "signal wait");
        same(out.read(), xv, 0, "what was written before the signal is there after it");
        same(flag.read(), {42}, 0, "the signal's value");
        cudnnDestroy(h2);
    }
}

// ── Random numbers ───────────────────────────────────────────────────────────
void randomNumbers(cudnnHandle_t h) {
    auto run = [&](const std::vector<Attr>& dist, int64_t seed, int64_t offset, int64_t n, cudnnDataType_t t, bool seedTensor) {
        Graph g(h);
        Tensor &y = g.tensor({n}, t), &off = g.scalar(static_cast<double>(offset), CUDNN_DATA_INT64);
        const Desc d = g.make(CUDNN_BACKEND_RNG_DESCRIPTOR, dist);
        ok(g.status, "distribution");
        std::vector<Attr> more = {desc(A(RNG_DESC), {d})};
        if (seedTensor) more.push_back(desc(A(RNG_SEED), {g.scalar(static_cast<double>(seed), CUDNN_DATA_INT64).d}));
        else more.push_back(i64(A(RNG_SEED), {seed}));
        ok(g.run({g.op(OP(RNG), {{A(RNG_YDESC), &y}, {A(RNG_OFFSET_DESC), &off}}, more)}), "random numbers");
        return y.read();
    };
    auto dist = [](cudnnRngDistribution_t d) { return value(CUDNN_ATTR_RNG_DISTRIBUTION, CUDNN_TYPE_RNG_DISTRIBUTION, d); };
    const std::vector<Attr> uniform = {dist(CUDNN_RNG_DISTRIBUTION_UNIFORM), f64(CUDNN_ATTR_RNG_UNIFORM_DIST_MINIMUM, 0), f64(CUDNN_ATTR_RNG_UNIFORM_DIST_MAXIMUM, 1)};
    // the published answer of Philox4x32-10 for a counter and key of 0 (Random123's kat_vectors)
    const uint32_t kat[4] = {0x6627e8d5u, 0xe169c58du, 0xbc57ac4cu, 0x9b00dbd8u};
    for (int i = 0; i < 4; ++i) same(run(uniform, 0, i, 1, CUDNN_DATA_DOUBLE, i & 1), {kat[i] / 4294967296.0}, 0, "Philox's known answer");
    const int64_t n = 100000;
    const std::vector<Attr> bern = {dist(CUDNN_RNG_DISTRIBUTION_BERNOULLI), f64(CUDNN_ATTR_RNG_BERNOULLI_DIST_PROBABILITY, 0.3)},
        normal = {dist(CUDNN_RNG_DISTRIBUTION_NORMAL), f64(CUDNN_ATTR_RNG_NORMAL_DIST_MEAN, 2), f64(CUDNN_ATTR_RNG_NORMAL_DIST_STANDARD_DEVIATION, 0.5)};
    auto stats = [&](const Values& v, double mean, double sd, const char* what) {
        double m = 0, s = 0;
        for (double e : v) m += e / n;
        for (double e : v) s += (e - m) * (e - m) / n;
        check(std::fabs(m - mean) < 5 * sd / std::sqrt(n) && std::fabs(std::sqrt(s) - sd) < 0.02 * sd, std::string(what) + " mean and deviation");
    };
    const Values b = run(bern, 5, 0, n, CUDNN_DATA_BOOLEAN, false), v = run(normal, 5, 0, n, CUDNN_DATA_FLOAT, false), u = run(uniform, 5, 0, n, CUDNN_DATA_FLOAT, false);
    stats(b, 0.3, std::sqrt(0.21), "Bernoulli"); stats(v, 2, 0.5, "normal"); stats(u, 0.5, std::sqrt(1 / 12.0), "uniform");
    int64_t within = 0;
    for (double e : v) within += std::fabs(e - 2) < 0.5;
    check(std::fabs(static_cast<double>(within) / n - 0.6827) < 0.01, "normal numbers within one deviation");
    check(run(normal, 5, 0, n, CUDNN_DATA_FLOAT, true) == v, "the same seed gives the same numbers");
    check(run(normal, 6, 0, n, CUDNN_DATA_FLOAT, false) != v && run(uniform, 5, 1, n, CUDNN_DATA_FLOAT, false) != u, "another seed or offset gives others");
    Graph g(h);
    g.make(CUDNN_BACKEND_RNG_DESCRIPTOR, {dist(CUDNN_RNG_DISTRIBUTION_BERNOULLI), f64(CUDNN_ATTR_RNG_BERNOULLI_DIST_PROBABILITY, 1.5)});
    is(g.status, CUDNN_STATUS_BAD_PARAM, "a probability above 1");
}

// ── Attention, paged caches ──────────────────────────────────────────────────
struct Sdpa { int64_t B, H, Q, K, D, V, HK; double scale; Dims lenQ, lenK; std::function<bool(int64_t, int64_t, int64_t, int64_t)> open; };
struct SdpaOut { Values o, stats; };
SdpaOut attend(const Sdpa& s, const Values& q, const Values& k, const Values& v) {
    SdpaOut r{Values(s.B * s.H * s.Q * s.V, 0), Values(s.B * s.H * s.Q, 0)};
    each({s.B, s.H, s.Q}, [&](const Dims& i, int64_t row) {
        if (i[2] >= s.lenQ[i[0]]) return;
        const int64_t kh = (i[0] * s.HK + i[1] * s.HK / s.H) * s.K;
        Values p(s.K, 0);
        double sum = 0;
        for (int64_t c = 0; c < s.lenK[i[0]]; ++c) {
            if (s.open && !s.open(i[0], i[1], i[2], c)) continue;
            double e = 0;
            for (int64_t d = 0; d < s.D; ++d) e += q[row * s.D + d] * k[(kh + c) * s.D + d];
            sum += p[c] = std::exp(e * s.scale);
        }
        r.stats[row] = std::log(sum);
        for (int64_t c = 0; c < s.K; ++c) for (int64_t d = 0; d < s.V; ++d) r.o[row * s.V + d] += p[c] / sum * v[(kh + c) * s.V + d];
    });
    return r;
}
void attention(cudnnHandle_t h) {
    for (int lens = 0; lens < 2; ++lens) {
        const Sdpa s = {2, 4, 5, 6, 3, 2, 2, 0.7, lens ? Dims{5, 3} : Dims{5, 5}, lens ? Dims{4, 6} : Dims{6, 6}, nullptr};
        Graph g(h);
        const Dims qd = {s.B, s.H, s.Q, s.D}, kd = {s.B, s.HK, s.K, s.D}, vd = {s.B, s.HK, s.K, s.V}, od = {s.B, s.H, s.Q, s.V};
        Tensor &q = g.tensor(qd, CUDNN_DATA_FLOAT, ordered(qd, {0, 2, 1, 3})).random(), &k = g.tensor(kd).random(), &v = g.tensor(vd).random(), &o = g.tensor(od), &st = g.tensor({s.B, s.H, s.Q, 1}), &sc = g.scalar(s.scale);
        const SdpaOut want = attend(s, q.read(), k.read(), v.read());
        std::vector<std::pair<cudnnBackendAttributeName_t, Tensor*>> ports = {{A(SDPA_FWD_QDESC), &q}, {A(SDPA_FWD_KDESC), &k}, {A(SDPA_FWD_VDESC), &v}, {A(SDPA_FWD_ODESC), &o}, {A(SDPA_FWD_STATSDESC), &st}, {A(SDPA_FWD_SCALEDESC), &sc}};
        Tensor &dO = g.tensor(od).random(), &dq = g.tensor(qd), &dk = g.tensor(kd), &dv = g.tensor(vd);
        std::vector<std::pair<cudnnBackendAttributeName_t, Tensor*>> back = {{A(SDPA_BWD_QDESC), &q}, {A(SDPA_BWD_KDESC), &k}, {A(SDPA_BWD_VDESC), &v}, {A(SDPA_BWD_DODDESC), &dO}, {A(SDPA_BWD_DQDESC), &dq}, {A(SDPA_BWD_DKDESC), &dk},
                                                                             {A(SDPA_BWD_DVDESC), &dv}, {A(SDPA_BWD_SCALEDESC), &sc}};
        if (lens) {
            Tensor &lq = g.tensor({s.B, 1, 1, 1}, CUDNN_DATA_INT32).fill({5, 3}), &lk = g.tensor({s.B, 1, 1, 1}, CUDNN_DATA_INT32).fill({4, 6});
            ports.insert(ports.end(), {{A(SDPA_FWD_SEQ_LEN_QDESC), &lq}, {A(SDPA_FWD_SEQ_LEN_KVDESC), &lk}});
            back.insert(back.end(), {{A(SDPA_BWD_SEQ_LEN_QDESC), &lq}, {A(SDPA_BWD_SEQ_LEN_KVDESC), &lk}});
        } else {
            back.insert(back.end(), {{A(SDPA_BWD_ODESC), &o}, {A(SDPA_BWD_STATSDESC), &st}});
        }
        const std::string id = lens ? "attention with lengths" : "attention";
        ok(g.run({g.op(OP(SDPA_FWD), ports)}), id);
        same(o.read(), want.o, 2e-6, id); same(st.read(), want.stats, 2e-6, id + " statistics");
        ok(g.run({g.op(OP(SDPA_BWD), back)}), id + " backward");
        Values qv = q.read(), kv = k.read(), vv = v.read();
        const auto fn = [&] { return attend(s, qv, kv, vv).o; };
        const Values gv = dO.read();
        same(dq.read(), slopes(qv, gv, fn), 5e-6, id + " dq"); same(dk.read(), slopes(kv, gv, fn), 5e-6, id + " dk"); same(dv.read(), slopes(vv, gv, fn), 5e-6, id + " dv");
    }
    {   // a mask of 128 x 128 tiles: of the 2 x 3 here, each batch lets some through
        const int64_t bits[2][2] = {{0b011, 0b100}, {0b101, 0b111}};
        const Sdpa s = {2, 1, 130, 260, 2, 1, 1, 1, {130, 130}, {260, 260}, [&](int64_t b, int64_t, int64_t r, int64_t c) { return (bits[b][r / 128] >> (c / 128)) & 1; }};
        Graph g(h);
        Tensor &q = g.tensor({2, 1, 130, 2}).random(), &k = g.tensor({2, 1, 260, 2}).random(), &v = g.tensor({2, 1, 260, 1}).random(), &o = g.tensor({2, 1, 130, 1}),
               &m = g.tensor({2, 1, 2, 1}, CUDNN_DATA_UINT8).fill({0b011, 0b100, 0b101, 0b111});
        ok(g.run({g.op(OP(SDPA_FWD), {{A(SDPA_FWD_QDESC), &q}, {A(SDPA_FWD_KDESC), &k}, {A(SDPA_FWD_VDESC), &v}, {A(SDPA_FWD_ODESC), &o}, {A(SDPA_FWD_BLOCK_MASK_DESC), &m}})}), "attention with a block mask");
        same(o.read(), attend(s, q.read(), k.read(), v.read()).o, 2e-6, "attention with a block mask");
    }
    {   // keys and values in pages, by the load operation and by the attention itself
        const Sdpa s = {2, 2, 3, 6, 3, 3, 2, 1, {3, 3}, {5, 6}, nullptr};
        const Dims pages = {5, 2, 2, 3}, table = {2, 1, 3, 1};   // 5 blocks of 2 positions; which block each batch's 3 are
        const Values where = {4, 0, 2, 1, 3, 0};
        Graph g(h);
        Tensor &c = g.tensor(pages).random(), &t = g.tensor(table, CUDNN_DATA_INT32).fill(where), &len = g.tensor({2, 1, 1, 1}, CUDNN_DATA_INT32).fill({5, 6}), &y = g.tensor({2, 2, 6, 3}), &yt = g.tensor({2, 2, 3, 6});
        const Values cv = c.read();
        Values want(72), turned(72);
        each({2, 2, 6, 3}, [&](const Dims& i, int64_t n) {
            want[n] = i[2] < (i[0] ? 6 : 5) ? cv[((static_cast<int64_t>(where[i[0] * 3 + i[2] / 2]) * 2 + i[1]) * 2 + i[2] % 2) * 3 + i[3]] : 0;
            turned[((i[0] * 2 + i[1]) * 3 + i[3]) * 6 + i[2]] = want[n];
        });
        std::vector<Desc> ops;
        for (Tensor* to : {&y, &yt})
            ops.push_back(g.op(OP(PAGED_CACHE_LOAD), {{A(PAGED_CACHE_LOAD_CONTAINER_DESC), &c}, {A(PAGED_CACHE_LOAD_PAGE_TABLE_DESC), &t}, {A(PAGED_CACHE_LOAD_SEQUENCE_DESC), &len}, {A(PAGED_CACHE_LOAD_YDESC), to}}));
        ok(g.run(ops), "paged cache load");
        same(y.read(), want, 0, "paged cache"); same(yt.read(), turned, 0, "paged cache, keys turned");
        Tensor &q = g.tensor({2, 2, 3, 3}).random(), &o = g.tensor({2, 2, 3, 3});
        ok(g.run({g.op(OP(SDPA_FWD), {{A(SDPA_FWD_QDESC), &q}, {A(SDPA_FWD_KDESC), &c}, {A(SDPA_FWD_VDESC), &c}, {A(SDPA_FWD_PAGE_TABLE_KDESC), &t}, {A(SDPA_FWD_PAGE_TABLE_VDESC), &t}, {A(SDPA_FWD_SEQ_LEN_KVDESC), &len},
                                      {A(SDPA_FWD_ODESC), &o}})}), "attention over pages");
        same(o.read(), attend(s, q.read(), want, want).o, 2e-6, "attention over pages");
    }
}

// ── Mixture of experts, block scales, band matrices ──────────────────────────
void experts(cudnnHandle_t h) {
    const int64_t E = 3, K = 4, N = 2, T = 6, S = 12, top = 2;
    const Dims first = {0, 5, 5}, slotsOf = {5, 0, 7};   // the second expert gets nothing
    Values index(S), ks(S);
    // slot j holds token index[j] as its ks[j]-th choice; a permutation of (token, k)
    for (int64_t j = 0; j < S; ++j) { const int64_t p = j * 5 % S; index[j] = static_cast<double>(p / top); ks[j] = static_cast<double>(p % top); }
    auto expert = [&](int64_t j) { return j < 5 ? 0 : 2; };
    Graph g(h);
    Tensor &tok = g.tensor({1, T, K}).random(), &w = g.tensor({E, K, N}).random(), &f = g.tensor({E, 1, 1}, CUDNN_DATA_INT32).fill({0, 5, 5}), &ix = g.tensor({1, S, 1}, CUDNN_DATA_INT32).fill(index),
           &kt = g.tensor({1, S, 1}, CUDNN_DATA_INT32).fill(ks), &routed = g.tensor({1, S, N}), &routedIn = g.tensor({1, S, K}).random(), &plain = g.tensor({1, S, N}), &back = g.tensor({1, S, N});
    const Values tv = tok.read(), wv = w.read(), rv = routedIn.read();
    auto product = [&](const double* row, int64_t e, int64_t n) { double s = 0; for (int64_t k = 0; k < K; ++k) s += row[k] * wv[(e * K + k) * N + n]; return s; };
    Values wantG(S * N), wantN(S * N), wantS(S * N);
    each({S, N}, [&](const Dims& i, int64_t n) {
        const int64_t j = i[0], token = static_cast<int64_t>(index[j]);
        wantG[n] = product(&tv[token * K], expert(j), i[1]);
        wantN[n] = product(&rv[j * K], expert(j), i[1]);
        wantS[(token * top + static_cast<int64_t>(ks[j])) * N + i[1]] = wantN[n];
    });
    auto op = [&](cudnnMoeGroupedMatmulMode_t m, Tensor& in, Tensor& out, std::vector<std::pair<cudnnBackendAttributeName_t, Tensor*>> more) {
        more.insert(more.end(), {{A(MOE_GROUPED_MATMUL_TOKEN_DESC), &in}, {A(MOE_GROUPED_MATMUL_WEIGHT_DESC), &w}, {A(MOE_GROUPED_MATMUL_FIRST_TOKEN_OFFSET_DESC), &f}, {A(MOE_GROUPED_MATMUL_OUTPUT_DESC), &out}});
        return g.op(OP(MOE_GROUPED_MATMUL), more, {value(A(MOE_GROUPED_MATMUL_MODE), CUDNN_TYPE_MOE_GROUPED_MATMUL_MODE, m), type(A(MOE_GROUPED_MATMUL_MATH_PREC), CUDNN_DATA_FLOAT), i32(A(MOE_GROUPED_MATMUL_TOP_K), top)});
    };
    const Desc a = op(CUDNN_MOE_GROUPED_MATMUL_MODE_GATHER, tok, routed, {{A(MOE_GROUPED_MATMUL_TOKEN_INDEX_DESC), &ix}}), b = op(CUDNN_MOE_GROUPED_MATMUL_MODE_NONE, routedIn, plain, {}),
               c = op(CUDNN_MOE_GROUPED_MATMUL_MODE_SCATTER, routedIn, back, {{A(MOE_GROUPED_MATMUL_TOKEN_INDEX_DESC), &ix}, {A(MOE_GROUPED_MATMUL_TOKEN_KS_DESC), &kt}});
    ok(g.run({a, b, c}), "experts");
    same(routed.read(), wantG, 1e-6, "experts, gathering"); same(plain.read(), wantN, 1e-6, "experts"); same(back.read(), wantS, 1e-6, "experts, scattering");
    op(CUDNN_MOE_GROUPED_MATMUL_MODE_SCATTER, routedIn, back, {{A(MOE_GROUPED_MATMUL_TOKEN_INDEX_DESC), &ix}});
    is(g.status, CUDNN_STATUS_BAD_PARAM, "scattering without the choices");
    index[0] = 6; ix.fill(index);
    is(g.run({a}), CUDNN_STATUS_BAD_PARAM_OUT_OF_BOUND, "a token that is not there");
}
void blockScales(cudnnHandle_t h) {
    struct Case { cudnnDataType_t y, s; double top; };
    for (const Case& c : {Case{CUDNN_DATA_FP4_E2M1, CUDNN_DATA_FP8_E4M3, 6}, Case{CUDNN_DATA_FP8_E4M3, CUDNN_DATA_FP8_E8M0, 448}, Case{CUDNN_DATA_FP4_E2M1, CUDNN_DATA_FP8_E8M0, 6}, Case{CUDNN_DATA_FP8_E5M2, CUDNN_DATA_HALF, 57344}}) {
        const std::string id = "block scale " + std::to_string(c.y) + " by " + std::to_string(c.s);
        Graph g(h);
        const Dims d = {3, 32}, sd = {3, 2};
        Tensor &x = g.tensor(d).random(c.top), &y = g.tensor(d, c.y), &s = g.tensor(sd, c.s), &z = g.tensor(d);
        Values xv = x.read();
        for (int i = 16; i < 32; ++i) xv[i] = 0;   // a block of zeros
        for (int i = 32; i < 48; ++i) xv[i] *= 0.01;
        x.fill(xv); xv = x.read();
        Values amax(6, 0), ws(6), wy(96), wz(96);
        each(d, [&](const Dims& i, int64_t k) { double& m = amax[at(i, d, sd)]; m = std::max(m, std::fabs(xv[k])); });
        for (int i = 0; i < 6; ++i) {   // the least value of the scale's type that is no less
            double best = INFINITY;
            for (uint32_t code = 0; code < (1u << bitsOf(c.s)); ++code) { const double v = decode(c.s, code); if (v >= amax[i] / c.top && !std::signbit(v) && v < best) best = v; }
            ws[i] = best;
        }
        each(d, [&](const Dims& i, int64_t k) {
            const double k1 = ws[at(i, d, sd)];
            wy[k] = k1 == 0 ? 0 : decode(c.y, encode(c.y, xv[k] / k1));
            wz[k] = wy[k] * k1;
        });
        const Desc q = g.op(OP(BLOCK_SCALE_QUANTIZE), {{A(BLOCK_SCALE_QUANTIZE_XDESC), &x}, {A(BLOCK_SCALE_QUANTIZE_YDESC), &y}, {A(BLOCK_SCALE_QUANTIZE_SCALE_DESC), &s}},
                            {type(A(BLOCK_SCALE_QUANTIZE_MATH_PREC), CUDNN_DATA_FLOAT), i32(A(BLOCK_SCALE_QUANTIZE_BLOCK_SIZE), 16)});
        ok(g.status, id);
        const Desc u = g.op(OP(BLOCK_SCALE_DEQUANTIZE), {{A(BLOCK_SCALE_DEQUANTIZE_XDESC), &y}, {A(BLOCK_SCALE_DEQUANTIZE_YDESC), &z}, {A(BLOCK_SCALE_DEQUANTIZE_SCALE_DESC), &s}},
                            {type(A(BLOCK_SCALE_DEQUANTIZE_MATH_PREC), CUDNN_DATA_FLOAT), i32(A(BLOCK_SCALE_DEQUANTIZE_BLOCK_SIZE), 16)});
        ok(g.status, id + " back");
        ok(g.run({u, q}), id);   // sorted by what they need
        same(s.read(), ws, 0, id + " scales"); same(y.read(), wy, 0, id + " values"); same(z.read(), wz, 1e-3 * c.top / 448, id + " back");
    }
    Graph g(h);
    Tensor &x = g.tensor({4, 4}).random(), &y = g.tensor({4, 4});
    g.op(OP(EXPAND_BAND_MATRIX), {{A(EXPAND_BAND_MATRIX_XDESC), &x}, {A(EXPAND_BAND_MATRIX_YDESC), &y}});
    is(g.status, CUDNN_STATUS_NOT_SUPPORTED, "band matrices");
}

}  // namespace

int main() {
    cudnnHandle_t h;
    if (cudnnCreate(&h) != CUDNN_STATUS_SUCCESS) { std::cerr << "FAIL: cudnnCreate\n"; return 1; }
    convolutions(h);
    pointwises(h);
    reductions(h);
    products(h);
    norms(h);
    batchNormParts(h);
    moves(h);
    randomNumbers(h);
    attention(h);
    experts(h);
    blockScales(h);
    cudnnDestroy(h);
    return report("cuDNN backend operations");
}
