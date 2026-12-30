// Track Z / Stage 3.2: explicit IEEE-rounding arithmetic intrinsics. Numerical
// kernels use __fadd_rn / __fmul_rn / __fmaf_rn / __fdiv_rn / __frcp_rn /
// __fsqrt_rn / __frsqrt_rn (and the __d* f64 forms) to name the rounding a plain
// operator would leave to the compiler — notably to keep a*b+c un-contracted or,
// via __fmaf_rn, to force a single-rounding fused multiply-add. The front-end
// lowers each to the rounding-tagged PTX op. The Tier-0 interpreter evaluates
// round-to-nearest-even exactly (it computes in double then rounds to the result
// type), so the _rn variants are bit-exact here. No LLVM.
//
// Tests build in Release (-DNDEBUG); asserts must stay real.
#undef NDEBUG

#include "vgre/compiler/backend/backend_registry.h"
#include "vgre/compiler/backend/execution_backend.h"
#include "vgre/compiler/frontend/codegen.h"

#include "vgre/compiler/cpu_cuda_intrinsics.h"   // the same functions as JIT-compiled kernels see them

#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace vgre::compiler::frontend;
namespace be = vgre::compiler::backend;

static int g_fail = 0;
#define CHECK(cond, msg)                                                   \
    do {                                                                   \
        if (!(cond)) {                                                     \
            std::printf("FAIL: %s  (%s:%d)\n", (msg), __FILE__, __LINE__); \
            ++g_fail;                                                      \
        }                                                                  \
    } while (0)

static bool runInterp(const char* src, const char* name,
                      int grid, int block, void* const* args, int numArgs) {
    auto cg = compileToPtx(src, name);
    if (!cg.ok) { std::printf("  codegen %s: %s\n", name, cg.error.c_str()); return false; }
    auto beI = be::makeBackend("interpreter");
    auto k = beI->preparePtx(cg.ptx, name);
    if (!k) { std::printf("  prepare %s:\n%s\n", name, cg.ptx.c_str()); return false; }
    be::LaunchConfig lc; lc.gridDim[0] = (uint32_t)grid; lc.blockDim[0] = (uint32_t)block;
    return beI->launch(*k, lc, args, numArgs);
}

// f32 binary intrinsic kernel: out[i] = FN(a[i], b[i]).
#define FBIN(nm, call) R"(
extern "C" __global__ void )" #nm R"((float* out, const float* a, const float* b, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = )" call R"(;
})"
// f32 unary intrinsic kernel: out[i] = FN(a[i]).
#define FUN(nm, call) R"(
extern "C" __global__ void )" #nm R"((float* out, const float* a, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = )" call R"(;
})"

static const char* kFadd = FBIN(fadd, "__fadd_rn(a[i], b[i])");
static const char* kFsub = FBIN(fsub, "__fsub_rn(a[i], b[i])");
static const char* kFmul = FBIN(fmul, "__fmul_rn(a[i], b[i])");
static const char* kFdiv = FBIN(fdiv, "__fdiv_rn(a[i], b[i])");
static const char* kFrcp = FUN(frcp, "__frcp_rn(a[i])");
static const char* kFsqrt = FUN(fsqrt, "__fsqrt_rn(a[i])");
static const char* kFrsqrt = FUN(frsqrt, "__frsqrt_rn(a[i])");
// f32 fma kernel.
static const char* kFmaf = R"(
extern "C" __global__ void fmaf3(float* out, const float* a, const float* b, const float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __fmaf_rn(a[i], b[i], c[i]);
})";
// f64: __dadd_rn / __dmul_rn / __dsqrt_rn / __fma_rn.
static const char* kDadd = R"(
extern "C" __global__ void dadd(double* out, const double* a, const double* b, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __dadd_rn(a[i], b[i]);
})";
static const char* kDmul = R"(
extern "C" __global__ void dmul(double* out, const double* a, const double* b, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __dmul_rn(a[i], b[i]);
})";
static const char* kDsqrt = R"(
extern "C" __global__ void dsqrt(double* out, const double* a, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __dsqrt_rn(a[i]);
})";
static const char* kDfma = R"(
extern "C" __global__ void dfma(double* out, const double* a, const double* b, const double* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __fma_rn(a[i], b[i], c[i]);
})";

int main() {
    const int N = 96;
    std::vector<float> a(N), b(N), c(N);
    for (int i = 0; i < N; ++i) { a[i] = (i + 1) * 0.3125f; b[i] = (i % 11 + 1) * 0.5f; c[i] = (i - 30) * 0.75f; }

    auto fbin = [&](const char* src, const char* nm, float (*ref)(float, float), int ulps) {
        std::vector<float> out(N, -1);
        void* op = out.data(); void* ap = a.data(); void* bp = b.data(); int n = N;
        void* args[] = {&op, &ap, &bp, &n};
        if (!runInterp(src, nm, 3, 32, args, 4)) { std::printf("  %s did not run\n", nm); ++g_fail; return; }
        bool ok = true;
        for (int i = 0; i < N; ++i) {
            uint32_t g, w; float wv = ref(a[i], b[i]);
            std::memcpy(&g, &out[i], 4); std::memcpy(&w, &wv, 4);
            int d = (int)g - (int)w; if (d < 0) d = -d;
            if (d > ulps) { ok = false; std::printf("  %s i=%d got=%g want=%g\n", nm, i, out[i], wv); break; }
        }
        CHECK(ok, nm);
    };
    auto fun = [&](const char* src, const char* nm, float (*ref)(float), int ulps) {
        std::vector<float> out(N, -1);
        void* op = out.data(); void* ap = a.data(); int n = N;
        void* args[] = {&op, &ap, &n};
        if (!runInterp(src, nm, 3, 32, args, 3)) { std::printf("  %s did not run\n", nm); ++g_fail; return; }
        bool ok = true;
        for (int i = 0; i < N; ++i) {
            uint32_t g, w; float wv = ref(a[i]);
            std::memcpy(&g, &out[i], 4); std::memcpy(&w, &wv, 4);
            int d = (int)g - (int)w; if (d < 0) d = -d;
            if (d > ulps) { ok = false; std::printf("  %s i=%d got=%g want=%g\n", nm, i, out[i], wv); break; }
        }
        CHECK(ok, nm);
    };

    // Round-to-nearest arithmetic is bit-exact vs the C float operators.
    fbin(kFadd, "fadd", [](float x, float y){ return x + y; }, 0);
    fbin(kFsub, "fsub", [](float x, float y){ return x - y; }, 0);
    fbin(kFmul, "fmul", [](float x, float y){ return x * y; }, 0);
    fbin(kFdiv, "fdiv", [](float x, float y){ return x / y; }, 0);
    fun(kFsqrt, "fsqrt", [](float x){ return std::sqrt(x); }, 0);
    // Reciprocal / reciprocal-sqrt: correctly-rounded within 1 ULP.
    fun(kFrcp, "frcp", [](float x){ return 1.0f / x; }, 1);
    fun(kFrsqrt, "frsqrt", [](float x){ return 1.0f / std::sqrt(x); }, 1);

    // __fmaf_rn: single-rounding fused multiply-add == std::fmaf.
    {
        std::vector<float> out(N, -1);
        void* op = out.data(); void* ap = a.data(); void* bp = b.data(); void* cp = c.data(); int n = N;
        void* args[] = {&op, &ap, &bp, &cp, &n};
        CHECK(runInterp(kFmaf, "fmaf3", 3, 32, args, 5), "fmaf3 runs");
        bool ok = true;
        for (int i = 0; i < N; ++i) { float w = std::fmaf(a[i], b[i], c[i]);
            uint32_t g, wb; std::memcpy(&g, &out[i], 4); std::memcpy(&wb, &w, 4);
            int d = (int)g - (int)wb; if (d < 0) d = -d;
            if (d > 0) { ok = false; std::printf("  fmaf3 i=%d got=%g want=%g\n", i, out[i], w); break; } }
        CHECK(ok, "__fmaf_rn == fmaf (single rounding)");
    }

    // f64 forms.
    std::vector<double> da(N), db(N), dc(N);
    for (int i = 0; i < N; ++i) { da[i] = (i + 1) * 0.1; db[i] = (i % 7 + 1) * 0.25; dc[i] = (i - 20) * 0.5; }
    auto dbin = [&](const char* src, const char* nm, double (*ref)(double, double)) {
        std::vector<double> out(N, -1);
        void* op = out.data(); void* ap = da.data(); void* bp = db.data(); int n = N;
        void* args[] = {&op, &ap, &bp, &n};
        if (!runInterp(src, nm, 3, 32, args, 4)) { std::printf("  %s did not run\n", nm); ++g_fail; return; }
        bool ok = true;
        for (int i = 0; i < N; ++i) if (out[i] != ref(da[i], db[i])) { ok = false; break; }
        CHECK(ok, nm);
    };
    dbin(kDadd, "dadd", [](double x, double y){ return x + y; });
    dbin(kDmul, "dmul", [](double x, double y){ return x * y; });
    {
        std::vector<double> out(N, -1);
        void* op = out.data(); void* ap = da.data(); int n = N;
        void* args[] = {&op, &ap, &n};
        CHECK(runInterp(kDsqrt, "dsqrt", 3, 32, args, 3), "dsqrt runs");
        bool ok = true;
        for (int i = 0; i < N; ++i) if (out[i] != std::sqrt(da[i])) { ok = false; break; }
        CHECK(ok, "__dsqrt_rn == sqrt (f64)");
    }
    {
        std::vector<double> out(N, -1);
        void* op = out.data(); void* ap = da.data(); void* bp = db.data(); void* cp = dc.data(); int n = N;
        void* args[] = {&op, &ap, &bp, &cp, &n};
        CHECK(runInterp(kDfma, "dfma", 3, 32, args, 5), "dfma runs");
        bool ok = true;
        for (int i = 0; i < N; ++i) if (out[i] != std::fma(da[i], db[i], dc[i])) { ok = false; break; }
        CHECK(ok, "__fma_rn == fma (f64, single rounding)");
    }

    // The directed modes, on the PTX path and in the header, against the host's rounding modes.
    {
        struct Mode { const char* name; int host; };
        const Mode modes[] = {{"rn", FE_TONEAREST}, {"rz", FE_TOWARDZERO}, {"ru", FE_UPWARD}, {"rd", FE_DOWNWARD}};
        for (int m = 0; m < 4; ++m) {
            const std::string r = std::string("_") + modes[m].name + "(";
            const std::string src = "extern \"C\" __global__ void k(float* f, double* d, const float* a, const float* b, const double* x, const double* y, int n) {\n"
                "  int i = blockIdx.x * blockDim.x + threadIdx.x;\n  if (i >= n) return;\n"
                "  f[i * 7] = __fadd" + r + "a[i], b[i]); f[i * 7 + 1] = __fsub" + r + "a[i], b[i]); f[i * 7 + 2] = __fmul" + r + "a[i], b[i]); f[i * 7 + 3] = __fdiv" + r + "a[i], b[i]);\n"
                "  f[i * 7 + 4] = __frcp" + r + "a[i]); f[i * 7 + 5] = __fsqrt" + r + "a[i]); f[i * 7 + 6] = __fmaf" + r + "a[i], b[i], 0.3f);\n"
                "  d[i * 7] = __dadd" + r + "x[i], y[i]); d[i * 7 + 1] = __dsub" + r + "x[i], y[i]); d[i * 7 + 2] = __dmul" + r + "x[i], y[i]); d[i * 7 + 3] = __ddiv" + r + "x[i], y[i]);\n"
                "  d[i * 7 + 4] = __drcp" + r + "x[i]); d[i * 7 + 5] = __dsqrt" + r + "x[i]); d[i * 7 + 6] = __fma" + r + "x[i], y[i], 0.3);\n}";
            const int n = 32;
            std::vector<float> fa(n), fb(n), fo(n * 7), fh(n * 7); std::vector<double> dx(n), dy(n), dout(n * 7), dh(n * 7);
            for (int i = 0; i < n; ++i) { fa[i] = 0.1f + 1.7f * i; fb[i] = 1e-4f * (i + 1); dx[i] = 0.1 + 1.7 * i; dy[i] = 1e-9 * (i + 1); }
            void *p0 = fo.data(), *p1 = dout.data(), *p2 = fa.data(), *p3 = fb.data(), *p4 = dx.data(), *p5 = dy.data(); int cnt = n;
            void* args[] = {&p0, &p1, &p2, &p3, &p4, &p5, &cnt};
            CHECK(runInterp(src.c_str(), "k", 1, 32, args, 7), "directed rounding runs");
#define HEADER(R) for (int i = 0; i < n; ++i) { using namespace vgre_cuda; float* f = &fh[i * 7]; double* d = &dh[i * 7]; const float a = fa[i], b = fb[i]; const double x = dx[i], y = dy[i]; \
                f[0] = __fadd_##R(a, b); f[1] = __fsub_##R(a, b); f[2] = __fmul_##R(a, b); f[3] = __fdiv_##R(a, b); f[4] = __frcp_##R(a); f[5] = __fsqrt_##R(a); f[6] = __fmaf_##R(a, b, 0.3f); \
                d[0] = __dadd_##R(x, y); d[1] = __dsub_##R(x, y); d[2] = __dmul_##R(x, y); d[3] = __ddiv_##R(x, y); d[4] = __drcp_##R(x); d[5] = __dsqrt_##R(x); d[6] = __fma_##R(x, y, 0.3); }
            if (m == 0) { HEADER(rn) } else if (m == 1) { HEADER(rz) } else if (m == 2) { HEADER(ru) } else { HEADER(rd) }
            int bad = 0, badHeader = 0;
            for (int i = 0; i < n; ++i) {
                volatile float a = fa[i], b = fb[i], c = 0.3f, one = 1.0f; volatile double x = dx[i], y = dy[i], z = 0.3, wide = 1.0;
                std::fesetround(modes[m].host);
                volatile float f[7]; volatile double d[7];
                f[0] = a + b; f[1] = a - b; f[2] = a * b; f[3] = a / b; f[4] = one / a; f[5] = std::sqrt((float)a); f[6] = std::fma((float)a, (float)b, (float)c);
                d[0] = x + y; d[1] = x - y; d[2] = x * y; d[3] = x / y; d[4] = wide / x; d[5] = std::sqrt((double)x); d[6] = std::fma((double)x, (double)y, (double)z);
                std::fesetround(FE_TONEAREST);
                for (int k = 0; k < 7; ++k) {
                    bad += fo[i * 7 + k] != f[k] || dout[i * 7 + k] != d[k];
                    badHeader += fh[i * 7 + k] != f[k] || dh[i * 7 + k] != d[k];
                }
            }
            if (bad || badHeader) std::printf("  mode %s: %d wrong from PTX, %d from the header\n", modes[m].name, bad, badHeader);
            CHECK(!bad && !badHeader, "directed rounding");
        }
    }

    // A conditional between two calls has their type: double here, not float.
    {
        const char* src = "__device__ double third(double v) { return v / 3.0; }\n"
            "extern \"C\" __global__ void k(double* d, const double* x) { int i = threadIdx.x; d[i] = (i & 1) ? sqrt(x[i]) : third(x[i]); }";
        std::vector<double> x(32), o(32, -1);
        for (int i = 0; i < 32; ++i) x[i] = 0.1 + i;
        void *p0 = o.data(), *p1 = x.data(); void* args[] = {&p0, &p1};
        CHECK(runInterp(src, "k", 1, 32, args, 2), "conditional of calls runs");
        int bad = 0;
        for (int i = 0; i < 32; ++i) bad += o[i] != ((i & 1) ? std::sqrt(x[i]) : x[i] / 3.0);
        CHECK(!bad, "conditional of double calls keeps double precision");
    }

    if (g_fail == 0)
        std::printf("PASS: explicit-rounding arithmetic (__fadd_rn/__fmaf_rn/__frcp_rn/__d*_rn)\n");
    return g_fail ? 1 : 0;
}
