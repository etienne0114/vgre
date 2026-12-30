// cuDNN spatial transformer: the grid generator and the bilinear sampler against a reference written
// from their definition, and the gradients of theta, the grid and x against its differences.
#include <cmath>
#include <cstring>
#include <functional>
#include <iostream>
#include <string>
#include <vector>

#include "vgre/api/cudnn_shim.h"

namespace {

int failures = 0, checks = 0;
bool check(bool ok, const std::string& what) {
    ++checks;
    if (!ok) { ++failures; std::cerr << "FAIL [" << what << "]\n"; }
    return ok;
}
bool ok(cudnnStatus_t s, const std::string& what) { return check(s == CUDNN_STATUS_SUCCESS, what + ": " + cudnnGetErrorString(s)); }
bool bad(cudnnStatus_t s, const std::string& what) { return check(s == CUDNN_STATUS_BAD_PARAM, what + " is refused"); }
double rnd() {
    static unsigned s = 99;
    s = s * 1103515245u + 12345u;
    return ((s >> 16) & 0x7fff) / 32768.0 * 2 - 1;
}
typedef std::vector<double> Vec;
double difference(const Vec& a, const Vec& b) {
    double worst = a.size() == b.size() ? 0 : 1e9;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) { const double e = std::fabs(a[i] - b[i]); if (!(e <= worst)) worst = e; }
    return worst;
}

const int N = 2, C = 3, H = 4, W = 5, OH = 3, OW = 6;   // x is N C H W, the output N C OH OW

Vec gridOf(const Vec& theta) {
    Vec g;
    for (int n = 0; n < N; ++n) for (int h = 0; h < OH; ++h) for (int w = 0; w < OW; ++w) for (int r = 0; r < 2; ++r)
        g.push_back(theta[n * 6 + r * 3] * (-1 + 2.0 * w / (OW - 1)) + theta[n * 6 + r * 3 + 1] * (-1 + 2.0 * h / (OH - 1)) + theta[n * 6 + r * 3 + 2]);
    return g;
}
// NCHW y; every pixel of x counts with a tent of one pixel around it, so what lies outside is 0.
Vec sample(const Vec& x, const Vec& g) {
    Vec y(N * C * OH * OW, 0);
    for (int n = 0; n < N; ++n) for (int c = 0; c < C; ++c) for (int o = 0; o < OH * OW; ++o) {
        const double px = (g[(n * OH * OW + o) * 2] + 1) / 2 * (W - 1), py = (g[(n * OH * OW + o) * 2 + 1] + 1) / 2 * (H - 1);
        for (int i = 0; i < H; ++i) for (int j = 0; j < W; ++j)
            y[(n * C + c) * OH * OW + o] += x[((n * C + c) * H + i) * W + j] * std::max(0.0, 1 - std::fabs(py - i)) * std::max(0.0, 1 - std::fabs(px - j));
    }
    return y;
}
Vec slopes(Vec& v, const Vec& weight, const std::function<Vec()>& f) {
    Vec r;
    for (double& e : v) {
        const double keep = e, eps = 1e-7;
        e = keep + eps; const Vec hi = f();
        e = keep - eps; const Vec lo = f();
        e = keep;
        double s = 0;
        for (size_t i = 0; i < hi.size(); ++i) s += weight[i] * (hi[i] - lo[i]);
        r.push_back(s / (2 * eps));
    }
    return r;
}
// NCHW to NHWC
Vec last(const Vec& v, int h, int w) {
    Vec r;
    for (int n = 0; n < N; ++n) for (int i = 0; i < h * w; ++i) for (int c = 0; c < C; ++c) r.push_back(v[(n * C + c) * h * w + i]);
    return r;
}
cudnnTensorDescriptor_t tensor(cudnnTensorFormat_t f, cudnnDataType_t t, int h, int w) {
    cudnnTensorDescriptor_t d;
    cudnnCreateTensorDescriptor(&d);
    cudnnSetTensor4dDescriptor(d, f, t, N, C, h, w);
    return d;
}

void doubles(cudnnHandle_t hd) {
    cudnnSpatialTransformerDescriptor_t st;
    cudnnCreateSpatialTransformerDescriptor(&st);
    const int dims[4] = {N, C, OH, OW};
    ok(cudnnSetSpatialTransformerNdDescriptor(st, CUDNN_SAMPLER_BILINEAR, CUDNN_DATA_DOUBLE, 4, dims), "descriptor");
    // a rotation that leaves the image in places, and a general map
    Vec theta = {0.9, -0.5, 0.13, 0.4, 1.1, -0.2, 0.7, 0.31, -0.13, -0.27, 0.8, 0.05};
    Vec grid(N * OH * OW * 2), x(N * C * H * W);
    for (double& e : x) e = rnd();
    ok(cudnnSpatialTfGridGeneratorForward(hd, st, theta.data(), grid.data()), "grid");
    check(difference(grid, gridOf(theta)) < 1e-14, "grid values");
    Vec dgrid(grid.size()), dtheta(theta.size());
    for (double& e : dgrid) e = rnd();
    ok(cudnnSpatialTfGridGeneratorBackward(hd, st, dgrid.data(), dtheta.data()), "grid backward");
    check(difference(dtheta, slopes(theta, dgrid, [&] { return gridOf(theta); })) < 1e-6, "dtheta");

    for (cudnnTensorFormat_t f : {CUDNN_TENSOR_NCHW, CUDNN_TENSOR_NHWC}) {
        const bool pixels = f == CUDNN_TENSOR_NHWC;
        const std::string id = pixels ? "NHWC " : "NCHW ";
        const cudnnTensorDescriptor_t xd = tensor(f, CUDNN_DATA_DOUBLE, H, W), yd = tensor(f, CUDNN_DATA_DOUBLE, OH, OW);
        const Vec xs = pixels ? last(x, H, W) : x;
        Vec want = sample(x, grid);
        double outside = 0;
        for (double e : want) outside += e == 0;
        check(outside > 0, "some of the grid lies outside the image");
        Vec y(want.size(), 0.25);
        const double a = 1.5, b = -2, zero = 0, one = 1;
        ok(cudnnSpatialTfSamplerForward(hd, st, &a, xd, xs.data(), grid.data(), &b, yd, y.data()), id + "sampler");
        for (double& e : want) e = a * e + b * 0.25;
        check(difference(y, pixels ? last(want, OH, OW) : want) < 1e-13, id + "sampler values");

        Vec dy(want.size()), dx(x.size(), 0.5), dg(grid.size(), 0.75), g = grid, v = x;
        for (double& e : dy) e = rnd();
        const Vec dys = pixels ? last(dy, OH, OW) : dy;
        ok(cudnnSpatialTfSamplerBackward(hd, st, &a, xd, xs.data(), &b, xd, dx.data(), &b, yd, dys.data(), grid.data(), &a, dg.data()), id + "backward");
        Vec wantX = slopes(v, dy, [&] { return sample(v, g); }), wantG = slopes(g, dy, [&] { return sample(v, g); });
        for (double& e : wantX) e = a * e + b * 0.5;
        for (double& e : wantG) e = b * e + a * 0.75;
        check(difference(dx, pixels ? last(wantX, H, W) : wantX) < 1e-6, id + "dx");
        check(difference(dg, wantG) < 1e-6, id + "dgrid " + std::to_string(difference(dg, wantG)));
        // a scale of 0 does not read what is there
        std::fill(dx.begin(), dx.end(), NAN); std::fill(dg.begin(), dg.end(), NAN); std::fill(y.begin(), y.end(), NAN);
        ok(cudnnSpatialTfSamplerForward(hd, st, &one, xd, xs.data(), grid.data(), &zero, yd, y.data()), id + "sampler over NaN");
        ok(cudnnSpatialTfSamplerBackward(hd, st, &one, xd, xs.data(), &zero, xd, dx.data(), &one, yd, dys.data(), grid.data(), &zero, dg.data()),
           id + "backward over NaN");
        double sum = 0;
        for (const Vec* p : {&dx, &dg, &y}) for (double e : *p) sum += e;
        check(std::isfinite(sum), id + "beta 0 overwrites");
        cudnnDestroyTensorDescriptor(xd); cudnnDestroyTensorDescriptor(yd);
    }
    cudnnDestroySpatialTransformerDescriptor(st);
}

// The identity on floats gives the image back, and the refused arguments.
void identity(cudnnHandle_t hd) {
    cudnnSpatialTransformerDescriptor_t st;
    cudnnCreateSpatialTransformerDescriptor(&st);
    const int dims[4] = {N, C, H, W}, three[4] = {N, C, OH, OW};
    ok(cudnnSetSpatialTransformerNdDescriptor(st, CUDNN_SAMPLER_BILINEAR, CUDNN_DATA_FLOAT, 4, dims), "float descriptor");
    const float theta[12] = {1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0}, one = 1, zero = 0;
    std::vector<float> grid(N * H * W * 2), x(N * C * H * W), y(x.size());
    for (size_t i = 0; i < x.size(); ++i) x[i] = static_cast<float>(i + 1);
    const cudnnTensorDescriptor_t d = tensor(CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, H, W);
    ok(cudnnSpatialTfGridGeneratorForward(hd, st, theta, grid.data()), "float grid");
    check(grid[0] == -1 && grid[1] == -1 && grid[2 * (H * W - 1)] == 1 && grid[2 * (H * W - 1) + 1] == 1, "corners at -1 and 1");
    ok(cudnnSpatialTfSamplerForward(hd, st, &one, d, x.data(), grid.data(), &zero, d, y.data()), "float sampler");
    double worst = 0;
    for (size_t i = 0; i < x.size(); ++i) worst = std::max(worst, std::fabs(static_cast<double>(y[i]) - x[i]));
    check(worst < 1e-4, "identity");
    bad(cudnnSpatialTfSamplerForward(nullptr, st, &one, d, x.data(), grid.data(), &zero, d, y.data()), "no handle");
    bad(cudnnSpatialTfGridGeneratorForward(hd, st, nullptr, grid.data()), "no theta");
    cudnnSetSpatialTransformerNdDescriptor(st, CUDNN_SAMPLER_BILINEAR, CUDNN_DATA_FLOAT, 4, three);
    bad(cudnnSpatialTfSamplerForward(hd, st, &one, d, x.data(), grid.data(), &zero, d, y.data()), "an output of another size");
    bad(cudnnSetSpatialTransformerNdDescriptor(st, CUDNN_SAMPLER_BILINEAR, CUDNN_DATA_INT8, 4, dims), "an integer grid");
    check(cudnnSetSpatialTransformerNdDescriptor(st, CUDNN_SAMPLER_BILINEAR, CUDNN_DATA_FLOAT, 5, dims) == CUDNN_STATUS_NOT_SUPPORTED, "3-d");
    cudnnDestroyTensorDescriptor(d);
    cudnnDestroySpatialTransformerDescriptor(st);
}

}  // namespace

int main() {
    cudnnHandle_t h;
    if (cudnnCreate(&h) != CUDNN_STATUS_SUCCESS) return 1;
    doubles(h);
    identity(h);
    cudnnDestroy(h);
    std::cout << checks - failures << "/" << checks << " checks passed\n";
    return failures ? 1 : 0;
}
