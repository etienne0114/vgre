/**
 * Test: the resampling operations of the cuDNN backend, forward and backward: nearest, bilinear, maximum
 * and both average modes, every padding mode, fractional strides, 1 to 3 spatial dims, against a reference
 * written from the definition.
 *
 * Output cell o looks at the input from o * stride - pre on. What lies outside the image is 0, minus
 * infinity or the nearest edge cell, as the padding mode says.
 */
#include "../common/cudnn_graph.h"

using namespace dnntest;

#define A(a) CUDNN_ATTR_OPERATION_##a
#define OP(o) CUDNN_BACKEND_OPERATION_##o##_DESCRIPTOR

namespace {

struct Case {
    std::string name;
    cudnnResampleMode_t mode;
    cudnnPaddingMode_t pad;
    Dims x, y;                                  // with N and C
    std::vector<cudnnFraction_t> stride, win, pre, post;
};
double real(cudnnFraction_t f) { return static_cast<double>(f.numerator) / static_cast<double>(f.denominator); }

// The cells of the image output cell `o` looks at: position (padding included), weight.
std::vector<std::pair<Dims, double>> window(const Case& c, const Dims& o) {
    const size_t s = c.stride.size();
    std::vector<std::pair<Dims, double>> r;
    const bool nearest = c.mode == CUDNN_RESAMPLE_NEAREST, bilinear = c.mode == CUDNN_RESAMPLE_BILINEAR;
    Dims size(s, 1);
    for (size_t d = 0; d < s; ++d) if (!nearest) size[d] = bilinear ? 2 : static_cast<int64_t>(real(c.win[d]));
    each(size, [&](const Dims& k, int64_t) {
        Dims p(s);
        double w = 1;
        for (size_t d = 0; d < s; ++d) {
            const double from = o[d] * real(c.stride[d]) - real(c.pre[d]), low = std::floor(from + 1e-9);
            p[d] = static_cast<int64_t>(low) + k[d];
            if (bilinear) w *= 1 - std::fabs(from - static_cast<double>(p[d]));
        }
        r.push_back({p, w});
    });
    return r;
}
bool inside(const Dims& p, const Dims& in) { for (size_t d = 0; d < in.size(); ++d) if (p[d] < 0 || p[d] >= in[d]) return false; return true; }
int64_t cell(Dims p, const Dims& in) { int64_t n = 0; for (size_t d = 0; d < in.size(); ++d) n = n * in[d] + std::min(std::max(p[d], int64_t(0)), in[d] - 1); return n; }
double valueAt(const Case& c, const double* x, const Dims& p, const Dims& in) {
    if (inside(p, in) || c.pad == CUDNN_EDGE_VAL_PAD) return x[cell(p, in)];
    return c.pad == CUDNN_NEG_INF_PAD ? -INFINITY : 0;
}
// y, and for maxima the winner's place in its window.
void reference(const Case& c, const Values& x, Values& y, Values& idx) {
    const Dims in(c.x.begin() + 2, c.x.end()), out(c.y.begin() + 2, c.y.end());
    y.assign(count(c.y), 0); idx = y;
    each({c.x[0] * c.x[1]}, [&](const Dims& plane, int64_t) {
        const double* v = &x[plane[0] * count(in)];
        each(out, [&](const Dims& o, int64_t n) {
            const auto w = window(c, o);
            double& r = y[plane[0] * count(out) + n];
            double sum = 0, best = -INFINITY;
            int cells = 0;
            for (size_t i = 0; i < w.size(); ++i) {
                const double e = valueAt(c, v, w[i].first, in);
                if (e > best) { best = e; idx[plane[0] * count(out) + n] = static_cast<double>(i); }
                if (c.mode == CUDNN_RESAMPLE_AVGPOOL_EXCLUDE_PADDING) { if (inside(w[i].first, in)) { sum += e; ++cells; } }
                else if (w[i].second > 1e-9) { sum += e * w[i].second; ++cells; }
            }
            r = c.mode == CUDNN_RESAMPLE_MAXPOOL ? best : c.mode == CUDNN_RESAMPLE_NEAREST || c.mode == CUDNN_RESAMPLE_BILINEAR ? sum
              : c.mode == CUDNN_RESAMPLE_AVGPOOL_INCLUDE_PADDING ? sum / static_cast<double>(w.size()) : sum / cells;
        });
    });
}
Desc descriptor(Graph& g, const Case& c) {
    const auto F = CUDNN_TYPE_FRACTION;
    return g.make(CUDNN_BACKEND_RESAMPLE_DESCRIPTOR, {value(CUDNN_ATTR_RESAMPLE_MODE, CUDNN_TYPE_RESAMPLE_MODE, c.mode), type(CUDNN_ATTR_RESAMPLE_COMP_TYPE, CUDNN_DATA_FLOAT),
        value(CUDNN_ATTR_RESAMPLE_PADDING_MODE, CUDNN_TYPE_PADDING_MODE, c.pad), i64(CUDNN_ATTR_RESAMPLE_SPATIAL_DIMS, {static_cast<int64_t>(c.stride.size())}),
        Attr(CUDNN_ATTR_RESAMPLE_STRIDES, F, c.stride), Attr(CUDNN_ATTR_RESAMPLE_WINDOW_DIMS, F, c.win), Attr(CUDNN_ATTR_RESAMPLE_PRE_PADDINGS, F, c.pre), Attr(CUDNN_ATTR_RESAMPLE_POST_PADDINGS, F, c.post)});
}

void run(cudnnHandle_t h, const Case& c) {
    const bool max = c.mode == CUDNN_RESAMPLE_MAXPOOL;
    Graph g(h);
    std::vector<int> last = {0};   // channels last
    for (size_t d = 2; d < c.x.size(); ++d) last.push_back(static_cast<int>(d));
    last.push_back(1);
    Tensor &x = g.tensor(c.x, CUDNN_DATA_DOUBLE, ordered(c.x, last)).random(), &y = g.tensor(c.y, CUDNN_DATA_DOUBLE).fill({0.5}), &idx = g.tensor(c.y, CUDNN_DATA_INT32);
    Values xv = x.read(), want, index;
    reference(c, xv, want, index);
    const Desc d = descriptor(g, c);
    ok(g.status, c.name + " descriptor");
    std::vector<std::pair<cudnnBackendAttributeName_t, Tensor*>> ports = {{A(RESAMPLE_FWD_XDESC), &x}, {A(RESAMPLE_FWD_YDESC), &y}};
    if (max) ports.push_back({A(RESAMPLE_FWD_IDXDESC), &idx});
    const Desc op = g.op(OP(RESAMPLE_FWD), ports, {desc(A(RESAMPLE_FWD_DESC), {d}), f64(A(RESAMPLE_FWD_ALPHA), 2), f64(A(RESAMPLE_FWD_BETA), -1)});
    if (!ok(g.status, c.name) || !ok(g.run({op}), c.name)) return;
    for (double& e : want) e = 2 * e - 0.5;
    same(y.read(), want, 1e-12, c.name);
    if (max) same(idx.read(), index, 0, c.name + " index");

    // backward: the transpose of what forward does to x
    Tensor &dy = g.tensor(c.y, CUDNN_DATA_DOUBLE).random(), &dx = g.tensor(c.x, CUDNN_DATA_DOUBLE);
    const Values gv = dy.read();
    Values slope(xv.size());
    for (size_t i = 0; i < xv.size(); ++i) {
        const double keep = xv[i];
        Values hi, lo, unused;
        xv[i] = keep + 1e-7; reference(c, xv, hi, unused);
        xv[i] = keep - 1e-7; reference(c, xv, lo, unused);
        xv[i] = keep;
        for (size_t e = 0; e < hi.size(); ++e) if (std::isfinite(hi[e])) slope[i] += gv[e] * (hi[e] - lo[e]) / 2e-7;
    }
    for (int from = 0; from < (max ? 2 : 1); ++from) {   // a maximum's cells from the index or from x
        ports = {{A(RESAMPLE_BWD_DYDESC), &dy}, {A(RESAMPLE_BWD_DXDESC), &dx}};
        if (max) ports.push_back(from ? std::make_pair(A(RESAMPLE_BWD_XDESC), &x) : std::make_pair(A(RESAMPLE_BWD_IDXDESC), &idx));
        dx.fill({0});
        const std::string id = c.name + " backward" + (from ? " from x" : "");
        const Desc b = g.op(OP(RESAMPLE_BWD), ports, {desc(A(RESAMPLE_BWD_DESC), {d})});
        if (ok(g.status, id) && ok(g.run({b}), id)) same(dx.read(), slope, 1e-6, id);
    }
    if (max) {
        g.op(OP(RESAMPLE_BWD), {{A(RESAMPLE_BWD_DYDESC), &dy}, {A(RESAMPLE_BWD_DXDESC), &dx}}, {desc(A(RESAMPLE_BWD_DESC), {d})});
        is(g.status, CUDNN_STATUS_BAD_PARAM, "a maximum's gradient without the index or x");
    }
}

}  // namespace

int main() {
    cudnnHandle_t h;
    if (cudnnCreate(&h) != CUDNN_STATUS_SUCCESS) return 1;
    const auto Z = CUDNN_ZERO_PAD, I = CUDNN_NEG_INF_PAD, E = CUDNN_EDGE_VAL_PAD;
    const Case all[] = {
        {"nearest x2", CUDNN_RESAMPLE_NEAREST, Z, {2, 3, 3, 4}, {2, 3, 6, 8}, {{1, 2}, {1, 2}}, {{1, 1}, {1, 1}}, {{0, 1}, {0, 1}}, {{1, 2}, {1, 2}}},
        {"bilinear x2, half-pixel centres", CUDNN_RESAMPLE_BILINEAR, E, {2, 3, 3, 4}, {2, 3, 6, 8}, {{1, 2}, {1, 2}}, {{2, 1}, {2, 1}}, {{1, 4}, {1, 4}}, {{5, 4}, {5, 4}}},
        {"bilinear, aligned corners", CUDNN_RESAMPLE_BILINEAR, Z, {1, 2, 3, 4}, {1, 2, 5, 10}, {{1, 2}, {1, 3}}, {{2, 1}, {2, 1}}, {{0, 1}, {0, 1}}, {{1, 1}, {1, 1}}},
        {"bilinear, zeros around", CUDNN_RESAMPLE_BILINEAR, Z, {1, 1, 3, 3}, {1, 1, 6, 6}, {{1, 2}, {1, 2}}, {{2, 1}, {2, 1}}, {{1, 4}, {1, 4}}, {{5, 4}, {5, 4}}},
        {"maximum", CUDNN_RESAMPLE_MAXPOOL, I, {2, 3, 6, 5}, {2, 3, 3, 3}, {{2, 1}, {2, 1}}, {{3, 1}, {3, 1}}, {{1, 1}, {1, 1}}, {{0, 1}, {1, 1}}},
        {"average, padding in", CUDNN_RESAMPLE_AVGPOOL_INCLUDE_PADDING, Z, {2, 2, 5, 5}, {2, 2, 3, 3}, {{2, 1}, {2, 1}}, {{3, 1}, {3, 1}}, {{1, 1}, {1, 1}}, {{1, 1}, {1, 1}}},
        {"average, padding out", CUDNN_RESAMPLE_AVGPOOL_EXCLUDE_PADDING, Z, {2, 2, 5, 5}, {2, 2, 3, 3}, {{2, 1}, {2, 1}}, {{3, 1}, {3, 1}}, {{1, 1}, {1, 1}}, {{1, 1}, {1, 1}}},
        {"maximum in 1-d", CUDNN_RESAMPLE_MAXPOOL, I, {2, 2, 9}, {2, 2, 4}, {{2, 1}}, {{2, 1}}, {{0, 1}}, {{0, 1}}},
        {"average in 3-d", CUDNN_RESAMPLE_AVGPOOL_INCLUDE_PADDING, Z, {1, 2, 4, 4, 6}, {1, 2, 2, 2, 3}, {{2, 1}, {2, 1}, {2, 1}}, {{2, 1}, {2, 1}, {2, 1}}, {{0, 1}, {0, 1}, {0, 1}}, {{0, 1}, {0, 1}, {0, 1}}},
        {"trilinear", CUDNN_RESAMPLE_BILINEAR, E, {1, 1, 2, 3, 2}, {1, 1, 4, 6, 4}, {{1, 2}, {1, 2}, {1, 2}}, {{2, 1}, {2, 1}, {2, 1}}, {{1, 4}, {1, 4}, {1, 4}}, {{5, 4}, {5, 4}, {5, 4}}},
    };
    for (const Case& c : all) run(h, c);

    // what the descriptor and the operation refuse
    Graph g(h);
    Case c = all[1];
    c.stride[0] = {0, 1}; descriptor(g, c);
    is(g.status, CUDNN_STATUS_BAD_PARAM, "a stride of 0");
    c = all[1]; c.win[1] = {2, 0}; descriptor(g, c);
    is(g.status, CUDNN_STATUS_BAD_PARAM, "a fraction over 0");
    c = all[1]; c.win[1] = {3, 1}; descriptor(g, c);
    is(g.status, CUDNN_STATUS_NOT_SUPPORTED, "a bilinear window of 3");
    Tensor &x = g.tensor(all[1].x), &y = g.tensor({2, 3, 6, 7});
    g.op(OP(RESAMPLE_FWD), {{A(RESAMPLE_FWD_XDESC), &x}, {A(RESAMPLE_FWD_YDESC), &y}}, {desc(A(RESAMPLE_FWD_DESC), {descriptor(g, all[1])})});
    is(g.status, CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH, "an output of another size");
    cudnnDestroy(h);
    return report("cuDNN resampling");
}
