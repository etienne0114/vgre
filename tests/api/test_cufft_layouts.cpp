// cuFFT's data layouts and plan API, compared with a direct DFT:
//   - R2C writes n[rank-1]/2 + 1 outputs (default distances of the halved side), C2R reads them
//     and fills the rest by Hermitian symmetry; in place, real rows are padded to 2 (n/2 + 1)
//   - the inverse is unnormalized
//   - the advanced layout: b * dist + stride * (row-major offset in inembed / onembed),
//     inembed[0] ignored; NULL embeddings: the basic layout, strides ignored
//   - cufftCreate + cufftMakePlan*, cufftGetSize / Estimate*, plan properties, cufftGetProperty,
//     plan handles are ints, destroying an unknown plan fails

#undef NDEBUG
#include "vgre/api/cufft_shim.h"

#include <cmath>
#include <complex>
#include <iostream>
#include <vector>

using cfloat = std::complex<float>;
using cdouble = std::complex<double>;

static int g_pass = 0, g_total = 0;
static void check(const char *name, bool ok) {
    ++g_total;
    if (ok) { ++g_pass; std::cout << "PASS [" << g_total << "] " << name << "\n"; }
    else    { std::cerr << "FAIL [" << g_total << "] " << name << "\n"; }
}

static std::vector<cdouble> dft(const std::vector<cdouble> &x, const std::vector<int> &n, int sign) {
    const int rank = static_cast<int>(n.size());
    size_t total = 1;
    for (int v : n) total *= v;
    std::vector<cdouble> y(total);
    std::vector<int> k(rank);
    for (size_t o = 0; o < total; ++o) {
        size_t t = o;
        for (int d = rank - 1; d >= 0; --d) { k[d] = int(t % n[d]); t /= n[d]; }
        cdouble acc = 0;
        for (size_t i = 0; i < total; ++i) {
            size_t u = i;
            double ph = 0;
            for (int d = rank - 1; d >= 0; --d) { ph += double(u % n[d]) * k[d] / n[d]; u /= n[d]; }
            const double a = sign * 2 * 3.14159265358979323846 * ph;
            acc += x[i] * cdouble(std::cos(a), std::sin(a));
        }
        y[o] = acc;
    }
    return y;
}

// 2-d R2C 6 x 10 (out of place, packed: 6 x 6 complex), then C2R back (unnormalized)
static void test_r2c_2d() {
    const int A = 6, B = 10, BC = B / 2 + 1;
    std::vector<float> x(A * B), back(A * B);
    std::vector<cdouble> xd(A * B);
    for (int i = 0; i < A * B; ++i) { x[i] = std::sin(0.31f * i) + 0.02f * (i % 7); xd[i] = x[i]; }
    std::vector<cfloat> y(A * BC + 1, cfloat(123, 123));
    cufftHandle r2c, c2r;
    check("cufftPlan2d R2C", cufftPlan2d(&r2c, A, B, CUFFT_R2C) == CUFFT_SUCCESS);
    cufftPlan2d(&c2r, A, B, CUFFT_C2R);
    cufftExecR2C(r2c, x.data(), y.data());
    auto ref = dft(xd, {A, B}, -1);
    double err = 0;
    for (int a = 0; a < A; ++a)
        for (int b = 0; b < BC; ++b) err = std::max(err, std::abs(cdouble(y[a * BC + b]) - ref[a * B + b]));
    check("2-d R2C: [6][6] == DFT's [6][0..5]", err < 1e-4);
    check("2-d R2C writes nothing past 6 x 6", y[A * BC] == cfloat(123, 123));
    cufftExecC2R(c2r, y.data(), back.data());
    err = 0;
    for (int i = 0; i < A * B; ++i) err = std::max(err, std::fabs(back[i] - double(A * B) * x[i]));
    check("2-d C2R(R2C(x)) == 60 x (Hermitian fill, unnormalized)", err < 1e-3);
    cufftDestroy(r2c);
    cufftDestroy(c2r);
}

// odd length, batched, in place: rows of 2 (9/2 + 1) = 10 reals
static void test_r2c_inplace_odd() {
    const int N = 9, NC = N / 2 + 1, B = 3;
    std::vector<double> buf(B * 2 * NC, -5.0);
    std::vector<std::vector<cdouble>> xs(B, std::vector<cdouble>(N));
    for (int b = 0; b < B; ++b)
        for (int i = 0; i < N; ++i) { buf[b * 2 * NC + i] = std::cos(0.5 * i + b) * (b + 1); xs[b][i] = buf[b * 2 * NC + i]; }
    cufftHandle plan;
    cufftPlan1d(&plan, N, CUFFT_D2Z, B);
    check("in-place D2Z", cufftExecD2Z(plan, buf.data(), buf.data()) == CUFFT_SUCCESS);
    const cdouble *y = reinterpret_cast<const cdouble *>(buf.data());
    double err = 0;
    for (int b = 0; b < B; ++b) {
        auto r = dft(xs[b], {N}, -1);
        for (int k = 0; k < NC; ++k) err = std::max(err, std::abs(y[b * NC + k] - r[k]));
    }
    check("in-place D2Z (n = 9): 5 complex per batch, in the padded rows", err < 1e-9);
    cufftHandle inv;
    cufftPlan1d(&inv, N, CUFFT_Z2D, B);
    check("in-place Z2D", cufftExecZ2D(inv, buf.data(), buf.data()) == CUFFT_SUCCESS);
    err = 0;
    for (int b = 0; b < B; ++b)
        for (int i = 0; i < N; ++i) err = std::max(err, std::fabs(buf[b * 2 * NC + i] - N * xs[b][i].real()));
    check("in-place Z2D(D2Z(x)) == 9 x", err < 1e-9);
    cufftDestroy(plan);
    cufftDestroy(inv);
}

// advanced 2-d C2C: 4 x 3 inside inembed {*, 5} stride 2 dist 50; out onembed {*, 4} stride 1 dist 16
static void test_advanced_2d() {
    const int A = 4, B = 3, BATCH = 2;
    int n[2] = {A, B}, inembed[2] = {99, 5}, onembed[2] = {99, 4};
    const int istride = 2, idist = 50, ostride = 1, odist = 16;
    std::vector<cfloat> in(idist * BATCH, cfloat(0, 0)), out(odist * BATCH, cfloat(77, 77));
    std::vector<std::vector<cdouble>> xs(BATCH, std::vector<cdouble>(A * B));
    for (int b = 0; b < BATCH; ++b)
        for (int a = 0; a < A; ++a)
            for (int c = 0; c < B; ++c) {
                const cfloat v(float(a - c) + 0.5f * b, 0.1f * (a * B + c));
                in[b * idist + (a * inembed[1] + c) * istride] = v;
                xs[b][a * B + c] = v;
            }
    cufftHandle plan;
    check("cufftPlanMany advanced 2-d",
          cufftPlanMany(&plan, 2, n, inembed, istride, idist, onembed, ostride, odist, CUFFT_C2C, BATCH) == CUFFT_SUCCESS);
    cufftExecC2C(plan, in.data(), out.data(), CUFFT_FORWARD);
    double err = 0;
    bool gaps = true;
    for (int b = 0; b < BATCH; ++b) {
        auto r = dft(xs[b], {A, B}, -1);
        for (int a = 0; a < A; ++a) {
            for (int c = 0; c < B; ++c)
                err = std::max(err, std::abs(cdouble(out[b * odist + (a * onembed[1] + c) * ostride]) - r[a * B + c]));
            gaps &= out[b * odist + a * onembed[1] + 3] == cfloat(77, 77);
        }
    }
    check("advanced 2-d: element (a, c) at b*dist + (a*embed[1] + c)*stride on each side", err < 1e-4);
    check("advanced 2-d: embedding padding untouched", gaps);
    cufftDestroy(plan);
    int small[2] = {4, 2};
    check("onembed smaller than n refused",
          cufftPlanMany(&plan, 2, n, inembed, istride, idist, small, ostride, odist, CUFFT_C2C, BATCH) == CUFFT_INVALID_VALUE);
    // R2C advanced: the output side's last extent is n/2 + 1
    int rn[1] = {8}, rin[1] = {8}, rout[1] = {5};
    check("advanced R2C with onembed n/2 + 1",
          cufftPlanMany(&plan, 1, rn, rin, 1, 8, rout, 1, 5, CUFFT_R2C, 2) == CUFFT_SUCCESS);
    cufftDestroy(plan);
}

// basic layout ignores strides when inembed is NULL
static void test_basic_ignores_strides() {
    const int N = 8;
    int n[1] = {N};
    std::vector<cfloat> x(N), y(N), z(N);
    for (int i = 0; i < N; ++i) x[i] = cfloat(i, -i);
    cufftHandle a, b;
    cufftPlanMany(&a, 1, n, nullptr, 3, 100, nullptr, 7, 100, CUFFT_C2C, 1);
    cufftPlan1d(&b, N, CUFFT_C2C, 1);
    cufftExecC2C(a, x.data(), y.data(), CUFFT_FORWARD);
    cufftExecC2C(b, x.data(), z.data(), CUFFT_FORWARD);
    check("NULL inembed / onembed: basic layout, strides ignored", y == z);
    cufftDestroy(a);
    cufftDestroy(b);
}

static void test_plan_api() {
    check("cufftHandle is an int", sizeof(cufftHandle) == 4);
    cufftHandle h;
    check("cufftCreate", cufftCreate(&h) == CUFFT_SUCCESS);
    std::vector<cfloat> x(16), y(16);
    check("exec on a plan not made yet", cufftExecC2C(h, x.data(), y.data(), CUFFT_FORWARD) == CUFFT_INVALID_PLAN);
    check("cufftSetAutoAllocation", cufftSetAutoAllocation(h, 0) == CUFFT_SUCCESS);
    long long v = -1;
    check("MAX_NUM_HOST_THREADS 0 refused",
          cufftSetPlanPropertyInt64(h, NVFFT_PLAN_PROPERTY_INT64_MAX_NUM_HOST_THREADS, 0) == CUFFT_INVALID_VALUE);
    check("MAX_NUM_HOST_THREADS 2",
          cufftSetPlanPropertyInt64(h, NVFFT_PLAN_PROPERTY_INT64_MAX_NUM_HOST_THREADS, 2) == CUFFT_SUCCESS &&
          cufftGetPlanPropertyInt64(h, NVFFT_PLAN_PROPERTY_INT64_MAX_NUM_HOST_THREADS, &v) == CUFFT_SUCCESS && v == 2);
    check("unknown property", cufftSetPlanPropertyInt64(h, 77, 1) == CUFFT_NOT_SUPPORTED);
    size_t ws = 0, est = 1;
    check("cufftMakePlan1d (non-power-of-two: a work size)", cufftMakePlan1d(h, 12, CUFFT_C2C, 2, &ws) == CUFFT_SUCCESS && ws > 0);
    check("cufftEstimate1d == cufftMakePlan1d's size", cufftEstimate1d(12, CUFFT_C2C, 2, &est) == CUFFT_SUCCESS && est == ws);
    size_t got = 0;
    check("cufftGetSize", cufftGetSize(h, &got) == CUFFT_SUCCESS && got == ws);
    check("plan properties survive cufftMakePlan1d",
          cufftGetPlanPropertyInt64(h, NVFFT_PLAN_PROPERTY_INT64_MAX_NUM_HOST_THREADS, &v) == CUFFT_SUCCESS && v == 2);
    std::vector<cfloat> in(24), out(24);
    std::vector<cdouble> ind(12);
    for (int i = 0; i < 24; ++i) in[i] = cfloat(std::sin(0.4f * i), 0.3f);
    check("exec with 2 host threads", cufftExecC2C(h, in.data(), out.data(), CUFFT_FORWARD) == CUFFT_SUCCESS);
    for (int i = 0; i < 12; ++i) ind[i] = in[12 + i];
    auto r = dft(ind, {12}, -1);
    double err = 0;
    for (int k = 0; k < 12; ++k) err = std::max(err, std::abs(cdouble(out[12 + k]) - r[k]));
    check("cufftMakePlan1d batch 2: second transform == DFT", err < 1e-4);
    check("cufftResetPlanProperty",
          cufftResetPlanProperty(h, NVFFT_PLAN_PROPERTY_INT64_MAX_NUM_HOST_THREADS) == CUFFT_SUCCESS &&
          cufftGetPlanPropertyInt64(h, NVFFT_PLAN_PROPERTY_INT64_MAX_NUM_HOST_THREADS, &v) == CUFFT_SUCCESS && v == 0);
    check("cufftMakePlan3d remakes the plan", cufftMakePlan3d(h, 2, 3, 4, CUFFT_Z2Z, &ws) == CUFFT_SUCCESS);
    check("exec of the old type now refused", cufftExecC2C(h, in.data(), out.data(), CUFFT_FORWARD) == CUFFT_INVALID_TYPE);
    long long n64[2] = {6, 4};
    check("cufftMakePlanMany64", cufftMakePlanMany64(h, 2, n64, nullptr, 1, 0, nullptr, 1, 0, CUFFT_C2C, 3, &ws) == CUFFT_SUCCESS);
    check("cufftGetSizeMany64", cufftGetSizeMany64(h, 2, n64, nullptr, 1, 0, nullptr, 1, 0, CUFFT_C2C, 3, &got) == CUFFT_SUCCESS && got == ws);
    int n2[2] = {6, 4};
    check("cufftEstimateMany", cufftEstimateMany(2, n2, nullptr, 1, 0, nullptr, 1, 0, CUFFT_C2C, 3, &est) == CUFFT_SUCCESS && est == ws);
    long long huge[1] = {1LL << 40};
    check("cufftMakePlanMany64: n beyond int", cufftMakePlanMany64(h, 1, huge, nullptr, 1, 0, nullptr, 1, 0, CUFFT_C2C, 1, &ws) == CUFFT_INVALID_SIZE);
    int major = -1, minor = -1, patch = -1, ver = 0;
    check("cufftGetProperty", cufftGetProperty(0, &major) == CUFFT_SUCCESS && cufftGetProperty(1, &minor) == CUFFT_SUCCESS &&
                              cufftGetProperty(2, &patch) == CUFFT_SUCCESS && cufftGetVersion(&ver) == CUFFT_SUCCESS &&
                              ver == major * 1000 + minor * 100 + patch);
    check("cufftGetProperty: unknown type", cufftGetProperty(9, &major) == CUFFT_INVALID_TYPE);
    check("cufftDestroy", cufftDestroy(h) == CUFFT_SUCCESS);
    check("cufftDestroy twice", cufftDestroy(h) == CUFFT_INVALID_PLAN);
}

int main() {
    test_r2c_2d();
    test_r2c_inplace_odd();
    test_advanced_2d();
    test_basic_ignores_strides();
    test_plan_api();
    std::cout << "\n" << g_pass << "/" << g_total << " tests passed\n";
    return g_pass == g_total ? 0 : 1;
}
