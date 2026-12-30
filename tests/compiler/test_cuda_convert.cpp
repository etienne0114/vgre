// Track Z / Stage 3.2: rounding-mode conversion intrinsics — __float2int_{rn,rz,
// ru,rd}, __float2uint_*, __int2float_rn/__uint2float_rn. These VALUE conversions
// (as opposed to the bit reinterprets) lower to PTX cvt with the matching integer
// rounding mode (rni/rzi/rpi/rmi). Verified against C references. No LLVM.
//
// Tests build in Release (-DNDEBUG); asserts must stay real.
#undef NDEBUG

#include "vgre/compiler/backend/backend_registry.h"
#include "vgre/compiler/backend/execution_backend.h"
#include "vgre/compiler/frontend/codegen.h"

#include "vgre/compiler/cpu_cuda_intrinsics.h"   // the same conversions as JIT-compiled kernels see them

#include <cfenv>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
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

static const char* kRn = R"(
extern "C" __global__ void cvt_rn(int* out, const float* in, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2int_rn(in[i]);
})";
static const char* kRz = R"(
extern "C" __global__ void cvt_rz(int* out, const float* in, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2int_rz(in[i]);
})";
static const char* kRu = R"(
extern "C" __global__ void cvt_ru(int* out, const float* in, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2int_ru(in[i]);
})";
static const char* kRd = R"(
extern "C" __global__ void cvt_rd(int* out, const float* in, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2int_rd(in[i]);
})";
static const char* kI2F = R"(
extern "C" __global__ void cvt_i2f(float* out, const int* in, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __int2float_rn(in[i]);
})";

template <typename Ref>
static bool checkF2I(const char* src, const char* name, const char* label, Ref ref) {
    const int N = 96;
    std::vector<float> in(N); std::vector<int> out(N, -12345);
    for (int i = 0; i < N; ++i) in[i] = (i - 48) * 0.5f;      // …-1.5,-1.0,-0.5,0,0.5,1.0,1.5…
    void* op = out.data(); void* ip = in.data(); int n = N;
    void* args[] = {&op, &ip, &n};
    if (!runInterp(src, name, 3, 32, args, 3)) { std::printf("  %s did not run\n", label); return false; }
    for (int i = 0; i < N; ++i) if (out[i] != ref((double)in[i])) {
        std::printf("  %s i=%d in=%g got=%d want=%d\n", label, i, in[i], out[i], ref((double)in[i])); return false; }
    return true;
}

// One conversion on both implementations: the PTX the front-end emits, and the header.
// `want` rounds with the host's own rounding mode.
template <typename From, typename To, typename Header, typename Want>
static void checkConversion(const std::string& fn, const char* from, const char* to, const std::vector<From>& in, Header header, Want want) {
    const std::string src = std::string("extern \"C\" __global__ void k(") + to + "* out, const " + from + "* in, int n) {\n"
        "    int i = blockIdx.x * blockDim.x + threadIdx.x;\n    if (i < n) out[i] = " + fn + "(in[i]);\n}";
    std::vector<To> out(in.size(), To(77));
    void* op = out.data(); const void* ip = in.data(); int n = (int)in.size();
    void* args[] = {&op, &ip, &n};
    CHECK(runInterp(src.c_str(), "k", (n + 31) / 32, 32, args, 3), fn.c_str());
    for (int i = 0; i < n; ++i) {
        const To w = want(in[i]), h = header(in[i]);
        if (out[i] == w && h == w) continue;
        std::printf("  %s(%.17g): PTX %.17g, header %.17g, want %.17g\n", fn.c_str(), (double)in[i], (double)out[i], (double)h, (double)w);
        CHECK(false, fn.c_str());
        return;
    }
}

template <typename To, typename From>
static To toInt(From v, int mode) {
    if (std::isnan(v)) return 0;
    // (not nearbyint under fesetround: compilers move it across the mode change)
    const long double x = (long double)v;
    const long double r = mode == FE_UPWARD ? std::ceil(x) : mode == FE_DOWNWARD ? std::floor(x) : mode == FE_TOWARDZERO ? std::trunc(x) : std::nearbyint(x);
    const long double lo = (long double)std::numeric_limits<To>::min(), top = std::ldexp((long double)1, std::numeric_limits<To>::digits);
    return r >= top ? std::numeric_limits<To>::max() : r <= lo ? std::numeric_limits<To>::min() : (To)r;
}
template <typename To, typename From>
static To toReal(From v, int mode) {
    std::fesetround(mode);
    volatile From x = v;
    volatile To r = (To)x;
    std::fesetround(FE_TONEAREST);
    return r;
}

static void everyConversion() {
    std::vector<float> f = {0.0f, 0.5f, -0.5f, 1.5f, 2.5f, -2.5f, 7.9f, -7.9f, 1e9f, -1e9f, 3e9f, 5e9f, -5e9f, 1e18f, 1e30f, -1e30f, NAN, INFINITY, -INFINITY};
    std::vector<double> d(f.begin(), f.end());
    d.insert(d.end(), {0.1, 1.0 / 3, -1.0 / 3, 2147483647.5, -2147483648.5, 4294967295.5, 9007199254740993.0, 1e-50, 1e300, -1e300});
    std::vector<int> i = {0, 1, -1, 16777217, 16777219, -16777217, INT_MAX, INT_MIN};
    std::vector<unsigned> u = {0u, 1u, 16777217u, 16777219u, 0x80000001u, UINT_MAX};
    std::vector<long long> l = {0, 5, -5, 16777217, -16777219, (1ll << 53) + 1, -(1ll << 53) - 3, LLONG_MAX, LLONG_MIN};
    std::vector<unsigned long long> q = {0, 5, 16777217, (1ull << 53) + 1, (1ull << 63) + 1025, ULLONG_MAX};
#define TO_INT(A, FROM, IN, B, TO, R, MODE) \
    checkConversion<FROM, TO>("__" #A "2" #B "_" #R, #FROM, #TO, IN, [](FROM v) { return vgre_cuda::__##A##2##B##_##R(v); }, [](FROM v) { return toInt<TO>(v, MODE); });
#define TO_REAL(A, FROM, IN, B, TO, R, MODE) \
    checkConversion<FROM, TO>("__" #A "2" #B "_" #R, #FROM, #TO, IN, [](FROM v) { return vgre_cuda::__##A##2##B##_##R(v); }, [](FROM v) { return toReal<TO>(v, MODE); });
#define EVERY(X, A, FROM, IN, B, TO) \
    X(A, FROM, IN, B, TO, rn, FE_TONEAREST) X(A, FROM, IN, B, TO, rz, FE_TOWARDZERO) X(A, FROM, IN, B, TO, ru, FE_UPWARD) X(A, FROM, IN, B, TO, rd, FE_DOWNWARD)
    EVERY(TO_INT, float, float, f, int, int)   EVERY(TO_INT, float, float, f, uint, unsigned)
    EVERY(TO_INT, float, float, f, ll, long long)   EVERY(TO_INT, float, float, f, ull, unsigned long long)
    EVERY(TO_INT, double, double, d, int, int) EVERY(TO_INT, double, double, d, uint, unsigned)
    EVERY(TO_INT, double, double, d, ll, long long) EVERY(TO_INT, double, double, d, ull, unsigned long long)
    EVERY(TO_REAL, int, int, i, float, float)  EVERY(TO_REAL, uint, unsigned, u, float, float)
    EVERY(TO_REAL, ll, long long, l, float, float)  EVERY(TO_REAL, ull, unsigned long long, q, float, float)
    EVERY(TO_REAL, int, int, i, double, double) EVERY(TO_REAL, uint, unsigned, u, double, double)
    EVERY(TO_REAL, ll, long long, l, double, double) EVERY(TO_REAL, ull, unsigned long long, q, double, double)
    std::vector<double> finite(d);
    for (double& v : finite) if (std::isnan(v)) v = 0.7;
    EVERY(TO_REAL, double, double, finite, float, float)
}

int main() {
    everyConversion();
    CHECK(checkF2I(kRn, "cvt_rn", "__float2int_rn", [](double x){ return (int)std::nearbyint(x); }),
          "__float2int_rn == round-to-nearest-even");
    CHECK(checkF2I(kRz, "cvt_rz", "__float2int_rz", [](double x){ return (int)std::trunc(x); }),
          "__float2int_rz == toward zero");
    CHECK(checkF2I(kRu, "cvt_ru", "__float2int_ru", [](double x){ return (int)std::ceil(x); }),
          "__float2int_ru == toward +inf");
    CHECK(checkF2I(kRd, "cvt_rd", "__float2int_rd", [](double x){ return (int)std::floor(x); }),
          "__float2int_rd == toward -inf");

    // __int2float_rn round trip on exact integers.
    {
        const int N = 96;
        std::vector<int> in(N); std::vector<float> out(N, -1);
        for (int i = 0; i < N; ++i) in[i] = (i - 48) * 12345;
        void* op = out.data(); void* ip = in.data(); int n = N;
        void* args[] = {&op, &ip, &n};
        CHECK(runInterp(kI2F, "cvt_i2f", 3, 32, args, 3), "i2f runs");
        bool ok = true;
        for (int i = 0; i < N; ++i) if (out[i] != (float)in[i]) { ok = false;
            std::printf("  i2f i=%d got=%g want=%g\n", i, out[i], (float)in[i]); break; }
        CHECK(ok, "__int2float_rn == (float)x");
    }

    if (g_fail == 0)
        std::printf("PASS: rounding-mode conversions (every type pair and mode)\n");
    return g_fail ? 1 : 0;
}
