// cuFFT Xt: descriptors in NVIDIA's cudaLibXtDesc layout, general-type plans
// (cufftXtMakePlanMany / cufftXtGetSizeMany / cufftXtExec), multi-GPU plans
// (cufftXtSetGPUs: batched 1-d, single 2-d / 3-d, the data split cuFFT documents), the work
// area policy, callbacks (not supported), and GPU-resident memory: cufftXtMalloc's data is a
// device allocation and the Xt calls sync exactly their descriptors' data.
// Run with VGRE_VIRTUAL_DEVICE_COUNT=4 (CMake sets it).

#undef NDEBUG
#include "vgre/api/cufft_shim.h"
#include "vgre/core/device_residency.h"
#include "vgre/xla/half.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstring>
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

// cudaDataType values
enum { R_32F = 0, R_64F = 1, R_16F = 2, C_32F = 4, C_64F = 5, C_16F = 6, R_16BF = 14, C_16BF = 15 };

// Direct DFT over row-major dims n (sign -1 forward, +1 inverse, unscaled).
static std::vector<cdouble> dft(const std::vector<cdouble> &x, const std::vector<int> &n, int sign) {
    const int rank = static_cast<int>(n.size());
    size_t total = 1;
    for (int v : n) total *= v;
    std::vector<cdouble> y(total);
    std::vector<int> k(rank), j(rank);
    for (size_t o = 0; o < total; ++o) {
        size_t t = o;
        for (int d = rank - 1; d >= 0; --d) { k[d] = int(t % n[d]); t /= n[d]; }
        cdouble acc = 0;
        for (size_t i = 0; i < total; ++i) {
            size_t u = i;
            double ph = 0;
            for (int d = rank - 1; d >= 0; --d) {
                j[d] = int(u % n[d]);
                u /= n[d];
                ph += double(j[d]) * k[d] / n[d];
            }
            const double a = sign * 2 * 3.14159265358979323846 * ph;
            acc += x[i] * cdouble(std::cos(a), std::sin(a));
        }
        y[o] = acc;
    }
    return y;
}

static cudaXtDesc &X(cudaLibXtDesc *d) { return *d->descriptor; }

// ── single device ────────────────────────────────────────────────────────────
static void test_malloc_layout() {
    const int N = 16;
    cufftHandle plan;
    check("cufftPlan1d", cufftPlan1d(&plan, N, CUFFT_C2C, 1) == CUFFT_SUCCESS);
    check("a plan handle is an int (cufft.h's cufftHandle)", sizeof(cufftHandle) == sizeof(int));
    cudaLibXtDesc *desc = nullptr;
    check("cufftXtMalloc", cufftXtMalloc(plan, &desc, CUFFT_XT_FORMAT_INPLACE) == CUFFT_SUCCESS && desc);
    if (desc) {
        check("descriptor: NVIDIA layout (version, library, subFormat)",
              desc->version == CUDA_XT_DESCRIPTOR_VERSION && desc->library == LIB_FORMAT_CUFFT &&
              desc->subFormat == CUFFT_XT_FORMAT_INPLACE && desc->descriptor);
        check("cudaXtDesc: one GPU, the current device, N complex floats",
              X(desc).nGPUs == 1 && X(desc).GPUs[0] == 0 && X(desc).data[0] && X(desc).size[0] == N * sizeof(cfloat));
        check("cufftXtFree", cufftXtFree(desc) == CUFFT_SUCCESS);
    }
    check("cufftXtMalloc: unknown format refused",
          cufftXtMalloc(plan, &desc, CUFFT_FORMAT_UNDEFINED) == CUFFT_INVALID_VALUE);
    cufftHandle unmade;
    cufftCreate(&unmade);
    check("cufftXtMalloc: a plan not made yet", cufftXtMalloc(unmade, &desc, CUFFT_XT_FORMAT_INPUT) == CUFFT_INVALID_PLAN);
    cufftDestroy(unmade);
    cufftDestroy(plan);
}

static void test_exec_c2c() {
    const int N = 12;
    cufftHandle plan;
    cufftPlan1d(&plan, N, CUFFT_C2C, 1);
    std::vector<cfloat> h(N), o(N), back(N);
    std::vector<cdouble> hd(N);
    for (int i = 0; i < N; ++i) { h[i] = cfloat(std::sin(0.7f * i), 0.25f * i - 1); hd[i] = h[i]; }
    cudaLibXtDesc *in = nullptr, *out = nullptr;
    cufftXtMalloc(plan, &in, CUFFT_XT_FORMAT_INPUT);
    cufftXtMalloc(plan, &out, CUFFT_XT_FORMAT_OUTPUT);
    check("cufftXtMemcpy host to device", cufftXtMemcpy(plan, in, h.data(), CUFFT_COPY_HOST_TO_DEVICE) == CUFFT_SUCCESS);
    check("cufftXtMemcpy round trip",
          cufftXtMemcpy(plan, back.data(), in, CUFFT_COPY_DEVICE_TO_HOST) == CUFFT_SUCCESS && back == h);
    check("cufftXtExecDescriptorC2C forward", cufftXtExecDescriptorC2C(plan, in, out, CUFFT_FORWARD) == CUFFT_SUCCESS);
    cufftXtMemcpy(plan, o.data(), out, CUFFT_COPY_DEVICE_TO_HOST);
    auto ref = dft(hd, {N}, -1);
    double err = 0;
    for (int i = 0; i < N; ++i) err = std::max(err, std::abs(cdouble(o[i]) - ref[i]));
    check("forward spectrum == DFT (N = 12, Bluestein)", err < 1e-4);
    check("cufftXtExecDescriptorZ2Z on a C2C plan", cufftXtExecDescriptorZ2Z(plan, in, out, CUFFT_FORWARD) == CUFFT_INVALID_TYPE);
    check("cufftXtExecDescriptorC2C: bad direction", cufftXtExecDescriptorC2C(plan, in, out, 0) == CUFFT_INVALID_VALUE);
    // the inverse is not normalized: forward then inverse is N x
    cufftXtExecDescriptor(plan, out, in, CUFFT_INVERSE);
    cufftXtMemcpy(plan, back.data(), in, CUFFT_COPY_DEVICE_TO_HOST);
    err = 0;
    for (int i = 0; i < N; ++i) err = std::max(err, std::abs(cdouble(back[i]) - double(N) * hd[i]));
    check("inverse unnormalized: inverse(forward(x)) == N x", err < 1e-3);
    cufftXtFree(in);
    cufftXtFree(out);
    cufftDestroy(plan);
}

static void test_make_plan_many() {
    long long n[1] = {10};
    size_t ws = 0, ws2 = 1;
    cufftHandle plan;
    cufftCreate(&plan);
    check("cufftXtGetSizeMany (cuFFT's 14 arguments)",
          cufftXtGetSizeMany(plan, 1, n, nullptr, 1, 0, R_32F, nullptr, 1, 0, C_32F, 3, &ws, C_32F) == CUFFT_SUCCESS);
    check("cufftXtMakePlanMany R_32F -> C_32F",
          cufftXtMakePlanMany(plan, 1, n, nullptr, 1, 0, R_32F, nullptr, 1, 0, C_32F, 3, &ws2, C_32F) == CUFFT_SUCCESS);
    check("cufftXtGetSizeMany == cufftXtMakePlanMany's size", ws == ws2);
    // three batches of 10 reals -> 6 complex each
    std::vector<float> x(30);
    for (int i = 0; i < 30; ++i) x[i] = std::cos(0.3f * i) + 0.1f * i;
    std::vector<cfloat> y(18, cfloat(-7, -7));
    check("cufftXtExec R2C", cufftXtExec(plan, x.data(), y.data(), CUFFT_FORWARD) == CUFFT_SUCCESS);
    double err = 0;
    for (int b = 0; b < 3; ++b) {
        std::vector<cdouble> xb(10);
        for (int i = 0; i < 10; ++i) xb[i] = x[b * 10 + i];
        auto r = dft(xb, {10}, -1);
        for (int k = 0; k < 6; ++k) err = std::max(err, std::abs(cdouble(y[b * 6 + k]) - r[k]));
    }
    check("R2C: n/2 + 1 outputs per batch, batches 6 complex apart", err < 1e-4);
    cufftDestroy(plan);

    // half and bfloat16
    cufftCreate(&plan);
    long long m[1] = {8};
    check("cufftXtMakePlanMany C_16F", cufftXtMakePlanMany(plan, 1, m, nullptr, 1, 0, C_16F, nullptr, 1, 0, C_16F, 1, &ws, C_16F) == CUFFT_SUCCESS);
    std::vector<uint16_t> hx(16), hy(16);
    std::vector<cdouble> ref(8);
    for (int i = 0; i < 8; ++i) {
        hx[2 * i] = vgre::xla::f32_to_f16(0.5f * i);
        hx[2 * i + 1] = vgre::xla::f32_to_f16(1.0f - 0.25f * i);
        ref[i] = cdouble(vgre::xla::f16_to_f32(hx[2 * i]), vgre::xla::f16_to_f32(hx[2 * i + 1]));
    }
    check("cufftXtExec half C2C", cufftXtExec(plan, hx.data(), hy.data(), CUFFT_FORWARD) == CUFFT_SUCCESS);
    auto R = dft(ref, {8}, -1);
    err = 0;
    for (int k = 0; k < 8; ++k)
        err = std::max(err, std::abs(cdouble(vgre::xla::f16_to_f32(hy[2 * k]), vgre::xla::f16_to_f32(hy[2 * k + 1])) - R[k]));
    check("half C2C == DFT within half precision", err < 2e-2);
    cufftDestroy(plan);

    cufftCreate(&plan);
    check("cufftXtMakePlanMany R_16BF -> C_16BF", cufftXtMakePlanMany(plan, 1, m, nullptr, 1, 0, R_16BF, nullptr, 1, 0, C_16BF, 1, &ws, C_16BF) == CUFFT_SUCCESS);
    std::vector<uint16_t> bx(8), by(10);
    std::vector<cdouble> bref(8);
    for (int i = 0; i < 8; ++i) { bx[i] = vgre::xla::f32_to_bf16(float(i % 3) - 0.5f); bref[i] = vgre::xla::bf16_to_f32(bx[i]); }
    check("cufftXtExec bfloat16 R2C", cufftXtExec(plan, bx.data(), by.data(), CUFFT_FORWARD) == CUFFT_SUCCESS);
    auto BR = dft(bref, {8}, -1);
    err = 0;
    for (int k = 0; k < 5; ++k)
        err = std::max(err, std::abs(cdouble(vgre::xla::bf16_to_f32(by[2 * k]), vgre::xla::bf16_to_f32(by[2 * k + 1])) - BR[k]));
    check("bfloat16 R2C == DFT within bfloat16 precision", err < 0.1);
    cufftDestroy(plan);

    cufftCreate(&plan);
    check("cufftXtMakePlanMany: R_32F -> C_64F refused",
          cufftXtMakePlanMany(plan, 1, m, nullptr, 1, 0, R_32F, nullptr, 1, 0, C_64F, 1, &ws, C_64F) == CUFFT_INVALID_TYPE);
    check("cufftXtMakePlanMany: execution type R_32F refused",
          cufftXtMakePlanMany(plan, 1, m, nullptr, 1, 0, C_32F, nullptr, 1, 0, C_32F, 1, &ws, R_32F) == CUFFT_INVALID_TYPE);
    check("cufftXtMakePlanMany: unknown type refused",
          cufftXtMakePlanMany(plan, 1, m, nullptr, 1, 0, 3, nullptr, 1, 0, 3, 1, &ws, 3) == CUFFT_INVALID_TYPE);
    cufftDestroy(plan);
}

static void test_callbacks_policy() {
    cufftHandle plan;
    cufftPlan1d(&plan, 16, CUFFT_C2C, 1);
    void *fn = nullptr;
    check("cufftXtSetCallback: not supported (device callbacks)",
          cufftXtSetCallback(plan, &fn, CUFFT_CB_LD_COMPLEX, nullptr) == CUFFT_NOT_SUPPORTED);
    check("cufftXtSetJITCallback: not supported",
          cufftXtSetJITCallback(plan, "cb", &fn, 4, CUFFT_CB_ST_COMPLEX, nullptr) == CUFFT_NOT_SUPPORTED);
    check("cufftXtSetCallbackSharedSize: not supported",
          cufftXtSetCallbackSharedSize(plan, CUFFT_CB_LD_COMPLEX, 64) == CUFFT_NOT_SUPPORTED);
    check("cufftXtClearCallback", cufftXtClearCallback(plan, CUFFT_CB_LD_COMPLEX) == CUFFT_SUCCESS);
    check("cufftXtClearCallback: undefined type", cufftXtClearCallback(plan, CUFFT_CB_UNDEFINED) == CUFFT_INVALID_VALUE);
    size_t ws = 1;
    check("cufftXtSetWorkAreaPolicy MINIMAL", cufftXtSetWorkAreaPolicy(plan, CUFFT_WORKAREA_MINIMAL, nullptr) == CUFFT_SUCCESS);
    check("cufftGetSize after MINIMAL == 0", cufftGetSize(plan, &ws) == CUFFT_SUCCESS && ws == 0);
    check("cufftXtSetWorkAreaPolicy USER reserved", cufftXtSetWorkAreaPolicy(plan, CUFFT_WORKAREA_USER, &ws) == CUFFT_NOT_SUPPORTED);
    cufftXt1dFactors f;
    check("cufftXtQueryPlan: no 1-d multi-GPU plan", cufftXtQueryPlan(plan, &f, CUFFT_QUERY_1D_FACTORS) == CUFFT_INVALID_PLAN);
    cufftDestroy(plan);
}

// ── multi-GPU ────────────────────────────────────────────────────────────────
static void test_set_gpus() {
    cufftHandle plan;
    cufftCreate(&plan);
    int one[1] = {0}, dup[2] = {1, 1}, far[2] = {0, 9}, ok[2] = {1, 0};
    check("cufftXtSetGPUs: 1 GPU refused", cufftXtSetGPUs(plan, 1, one) == CUFFT_INVALID_VALUE);
    check("cufftXtSetGPUs: a GPU twice", cufftXtSetGPUs(plan, 2, dup) == CUFFT_INVALID_DEVICE);
    check("cufftXtSetGPUs: no such device", cufftXtSetGPUs(plan, 2, far) == CUFFT_INVALID_DEVICE);
    check("cufftXtSetGPUs {1, 0}", cufftXtSetGPUs(plan, 2, ok) == CUFFT_SUCCESS);
    size_t ws[2];
    check("multi-GPU single 1-d transform: not supported", cufftMakePlan1d(plan, 64, CUFFT_C2C, 1, ws) == CUFFT_NOT_SUPPORTED);
    check("multi-GPU half transform refused", cufftMakePlan2d(plan, 8, 8, CUFFT_C16C, ws) == CUFFT_INVALID_TYPE);
    check("multi-GPU 2-d C2C", cufftMakePlan2d(plan, 8, 8, CUFFT_C2C, ws) == CUFFT_SUCCESS);
    check("cufftXtSetGPUs after the plan is made", cufftXtSetGPUs(plan, 2, ok) == CUFFT_INVALID_PLAN);
    cufftDestroy(plan);
}

// single 2-d C2C, 7 x 5 on GPUs {2, 0, 1}: x split 3, 2, 2; after the transform y split 2, 2, 1
static void test_multi_2d_c2c() {
    const int NX = 7, NY = 5;
    cufftHandle plan;
    cufftCreate(&plan);
    int gpus[3] = {2, 0, 1};
    cufftXtSetGPUs(plan, 3, gpus);
    size_t ws[3];
    check("multi-GPU cufftMakePlan2d 7 x 5", cufftMakePlan2d(plan, NX, NY, CUFFT_C2C, ws) == CUFFT_SUCCESS);
    std::vector<cfloat> h(NX * NY), o(NX * NY);
    std::vector<cdouble> hd(NX * NY);
    for (int i = 0; i < NX * NY; ++i) { h[i] = cfloat(float(i % 4) - 1.5f, 0.1f * i); hd[i] = h[i]; }
    cudaLibXtDesc *d = nullptr;
    check("cufftXtMalloc INPLACE over 3 GPUs", cufftXtMalloc(plan, &d, CUFFT_XT_FORMAT_INPLACE) == CUFFT_SUCCESS && d);
    if (!d) return;
    const int xs[3] = {0, 3, 5}, xc[3] = {3, 2, 2}, ys[3] = {0, 2, 4}, yc[3] = {2, 2, 1};
    bool layout = X(d).nGPUs == 3;
    for (int g = 0; g < 3; ++g)
        layout &= X(d).GPUs[g] == gpus[g] &&
                  X(d).size[g] == sizeof(cfloat) * std::max(xc[g] * NY, NX * yc[g]);
    check("descriptor: the plan's GPUs in order, room for either split", layout);
    cufftXtMemcpy(plan, d, h.data(), CUFFT_COPY_HOST_TO_DEVICE);
    bool xsplit = true;
    for (int g = 0; g < 3; ++g)
        xsplit &= std::memcmp(X(d).data[g], h.data() + xs[g] * NY, sizeof(cfloat) * xc[g] * NY) == 0;
    check("natural order: rows of x on each GPU, the first 7 % 3 GPUs one more", xsplit);
    check("cufftExecC2C on a multi-GPU plan takes descriptors",
          cufftExecC2C(plan, reinterpret_cast<void *>(d), reinterpret_cast<void *>(d), CUFFT_FORWARD) == CUFFT_SUCCESS);
    check("in place: the output is CUFFT_XT_FORMAT_INPLACE_SHUFFLED", d->subFormat == CUFFT_XT_FORMAT_INPLACE_SHUFFLED);
    auto ref = dft(hd, {NX, NY}, -1);
    double err = 0;
    for (int g = 0; g < 3; ++g) {
        const cfloat *p = static_cast<const cfloat *>(X(d).data[g]);
        for (int x = 0; x < NX; ++x)
            for (int y = 0; y < yc[g]; ++y)
                err = std::max(err, std::abs(cdouble(p[x * yc[g] + y]) - ref[x * NY + ys[g] + y]));
    }
    check("shuffled: GPU g holds [7][its y count] of the spectrum", err < 1e-4);
    cufftXtMemcpy(plan, o.data(), d, CUFFT_COPY_DEVICE_TO_HOST);
    err = 0;
    for (int i = 0; i < NX * NY; ++i) err = std::max(err, std::abs(cdouble(o[i]) - ref[i]));
    check("device to host: natural order", err < 1e-4);
    cufftXtExecDescriptorC2C(plan, d, d, CUFFT_INVERSE);
    check("inverse of shuffled data: natural order again", d->subFormat == CUFFT_XT_FORMAT_INPLACE);
    cufftXtMemcpy(plan, o.data(), d, CUFFT_COPY_DEVICE_TO_HOST);
    err = 0;
    for (int i = 0; i < NX * NY; ++i) err = std::max(err, std::abs(cdouble(o[i]) - double(NX * NY) * hd[i]));
    check("multi-GPU inverse(forward(x)) == 35 x", err < 1e-3);
    cufftXtFree(d);
    cufftDestroy(plan);
}

// single 3-d R2C, 4 x 3 x 6 on 2 GPUs (in place: real rows padded to 8)
static void test_multi_3d_r2c() {
    const int A = 4, B = 3, C = 6, CC = C / 2 + 1;
    cufftHandle plan;
    cufftCreate(&plan);
    int gpus[2] = {0, 3};
    cufftXtSetGPUs(plan, 2, gpus);
    size_t ws[2];
    check("multi-GPU cufftMakePlan3d R2C", cufftMakePlan3d(plan, A, B, C, CUFFT_R2C, ws) == CUFFT_SUCCESS);
    std::vector<float> h(A * B * 2 * CC, -99.f);
    std::vector<cdouble> hd(A * B * C);
    for (int a = 0; a < A; ++a)
        for (int b = 0; b < B; ++b)
            for (int c = 0; c < C; ++c) {
                const float v = std::sin(0.4f * a + 0.9f * b - 0.3f * c) + 0.05f * c;
                h[(a * B + b) * 2 * CC + c] = v;
                hd[(a * B + b) * C + c] = v;
            }
    cudaLibXtDesc *d = nullptr;
    cufftXtMalloc(plan, &d, CUFFT_XT_FORMAT_INPLACE);
    cufftXtMemcpy(plan, d, h.data(), CUFFT_COPY_HOST_TO_DEVICE);
    check("cufftXtExecDescriptorR2C", cufftXtExecDescriptorR2C(plan, d, d) == CUFFT_SUCCESS);
    std::vector<cfloat> o(A * B * CC);
    cufftXtMemcpy(plan, o.data(), d, CUFFT_COPY_DEVICE_TO_HOST);
    auto ref = dft(hd, {A, B, C}, -1);
    double err = 0;
    for (int a = 0; a < A; ++a)
        for (int b = 0; b < B; ++b)
            for (int c = 0; c < CC; ++c)
                err = std::max(err, std::abs(cdouble(o[(a * B + b) * CC + c]) - ref[(a * B + b) * C + c]));
    check("multi-GPU 3-d R2C == DFT's first n/2 + 1 of the last dim", err < 1e-4);
    cufftXtFree(d);
    cufftDestroy(plan);
}

// batched 1-d, 5 transforms of 8 on 2 GPUs: 3 and 2
static void test_multi_batched() {
    const int N = 8, BATCH = 5;
    cufftHandle plan;
    cufftCreate(&plan);
    int gpus[2] = {3, 1};
    cufftXtSetGPUs(plan, 2, gpus);
    size_t ws[2];
    check("multi-GPU batched 1-d", cufftMakePlan1d(plan, N, CUFFT_Z2Z, BATCH, ws) == CUFFT_SUCCESS);
    std::vector<cdouble> h(N * BATCH), o(N * BATCH);
    for (int i = 0; i < N * BATCH; ++i) h[i] = cdouble(std::cos(0.37 * i), i % 3);
    cudaLibXtDesc *in = nullptr, *out = nullptr;
    cufftXtMalloc(plan, &in, CUFFT_XT_FORMAT_INPUT);
    cufftXtMalloc(plan, &out, CUFFT_XT_FORMAT_OUTPUT);
    check("batches split 3 / 2", X(in).size[0] == 3 * N * sizeof(cdouble) && X(in).size[1] == 2 * N * sizeof(cdouble));
    cufftXtMemcpy(plan, in, h.data(), CUFFT_COPY_HOST_TO_DEVICE);
    check("GPU 1 of the plan holds batches 3 and 4",
          std::memcmp(X(in).data[1], h.data() + 3 * N, 2 * N * sizeof(cdouble)) == 0);
    check("cufftExecZ2Z with descriptors",
          cufftExecZ2Z(plan, reinterpret_cast<void *>(in), reinterpret_cast<void *>(out), CUFFT_FORWARD) == CUFFT_SUCCESS);
    cufftXtMemcpy(plan, o.data(), out, CUFFT_COPY_DEVICE_TO_HOST);
    double err = 0;
    for (int b = 0; b < BATCH; ++b) {
        std::vector<cdouble> x(h.begin() + b * N, h.begin() + (b + 1) * N);
        auto r = dft(x, {N}, -1);
        for (int k = 0; k < N; ++k) err = std::max(err, std::abs(o[b * N + k] - r[k]));
    }
    check("multi-GPU batched Z2Z == DFT", err < 1e-9);
    cufftXtFree(in);
    cufftXtFree(out);
    cufftDestroy(plan);
}

// ── GPU-resident operands (a recording hook set, as the GPU tiers install) ───
// Runs last: hook sets cannot be uninstalled.
namespace {
struct Synced { const void* p; bool write; };
std::vector<Synced> g_synced;
std::vector<const void*> g_released;
int g_syncAll = 0;
void recAll() { ++g_syncAll; }
void recRange(const void* p, size_t, bool write) { g_synced.push_back({p, write}); }
void recRelease(const void* p, size_t) { g_released.push_back(p); }
const vgre::core::residency::Hooks kRecorder = {recAll, recRange, recRelease};
int syncedAs(const void* p) {   // -1 not synced, 0 read, 1 written
    int r = -1;
    for (const Synced& s : g_synced) if (s.p == p) r = std::max(r, s.write ? 1 : 0);
    return r;
}
bool released(const void* p) { return std::find(g_released.begin(), g_released.end(), p) != g_released.end(); }
}  // namespace

static void test_xt_resident_operands() {
    vgre::core::residency::install(&kRecorder);
    const int N = 8;
    cufftHandle plan;
    check("cufftPlan1d for resident operands", cufftPlan1d(&plan, N, CUFFT_C2C, 1) == CUFFT_SUCCESS);
    cudaLibXtDesc *in = nullptr, *out = nullptr, *other = nullptr;
    g_released.clear();
    bool ok = cufftXtMalloc(plan, &in, CUFFT_XT_FORMAT_INPUT) == CUFFT_SUCCESS &&
              cufftXtMalloc(plan, &out, CUFFT_XT_FORMAT_OUTPUT) == CUFFT_SUCCESS &&
              cufftXtMalloc(plan, &other, CUFFT_XT_FORMAT_OUTPUT) == CUFFT_SUCCESS;
    check("cufftXtMalloc x3", ok);
    if (!ok) return;
    void *inD = X(in).data[0], *outD = X(out).data[0], *otherD = X(other).data[0];
    check("cufftXtMalloc's data is a device allocation (the allocator told the hooks)",
          released(inD) && released(outD));
    std::vector<cfloat> h(N);
    for (int i = 0; i < N; ++i) h[i] = cfloat(float(i), 0.5f * float(i));
    g_synced.clear();
    g_syncAll = 0;
    check("cufftXtMemcpy into the input", cufftXtMemcpy(plan, in, h.data(), CUFFT_COPY_HOST_TO_DEVICE) == CUFFT_SUCCESS);
    check("cufftXtMemcpy host-to-device does not sync everything", g_syncAll == 0);
    check("cufftXtMemcpy host-to-device syncs the destination's data as written", syncedAs(inD) == 1);
    check("cufftXtMemcpy host-to-device leaves other descriptors alone", syncedAs(outD) == -1 && syncedAs(otherD) == -1);
    g_synced.clear();
    g_syncAll = 0;
    check("cufftXtMemcpy device-to-device", cufftXtMemcpy(plan, other, in, CUFFT_COPY_DEVICE_TO_DEVICE) == CUFFT_SUCCESS);
    check("cufftXtMemcpy device-to-device syncs both descriptors' data, not everything",
          g_syncAll == 0 && syncedAs(otherD) == 1 && syncedAs(inD) >= 0 && syncedAs(outD) == -1);
    g_synced.clear();
    g_syncAll = 0;
    check("cufftXtExecDescriptor", cufftXtExecDescriptor(plan, in, out, CUFFT_FORWARD) == CUFFT_SUCCESS);
    check("cufftXtExecDescriptor does not sync everything", g_syncAll == 0);
    check("cufftXtExecDescriptor syncs the input's data", syncedAs(inD) >= 0);
    check("cufftXtExecDescriptor syncs the output's data as written", syncedAs(outD) == 1);
    check("cufftXtExecDescriptor leaves another descriptor's data alone", syncedAs(otherD) == -1);
    std::vector<cfloat> o(N), o2(N);
    g_synced.clear();
    g_syncAll = 0;
    cufftXtMemcpy(plan, o.data(), out, CUFFT_COPY_DEVICE_TO_HOST);
    check("cufftXtMemcpy device-to-host syncs the source's data, not everything",
          g_syncAll == 0 && syncedAs(outD) >= 0 && syncedAs(inD) == -1);
    cufftXtMemcpy(plan, o2.data(), other, CUFFT_COPY_DEVICE_TO_HOST);
    check("cufftXtMemcpy device-to-device copied the input", o2 == h);
    float sumRe = 0.f;
    for (int i = 0; i < N; ++i) sumRe += h[i].real();
    check("resident-operand FFT result (DC bin)", std::fabs(o[0].real() - sumRe) < 1e-3f);
    g_released.clear();
    cufftXtFree(in);
    check("cufftXtFree releases the device allocation", released(inD));
    cufftXtFree(out);
    cufftXtFree(other);
    cufftDestroy(plan);
}

int main() {
    test_malloc_layout();
    test_exec_c2c();
    test_make_plan_many();
    test_callbacks_policy();
    test_set_gpus();
    test_multi_2d_c2c();
    test_multi_3d_r2c();
    test_multi_batched();
    test_xt_resident_operands();   // last: installs a hook set

    std::cout << "\n" << g_pass << "/" << g_total << " tests passed\n";
    return (g_pass == g_total) ? 0 : 1;
}
