// 64-bit integer semantics on every CPU tier (compiled, SSA, PTX interpreter),
// checked against the same code compiled for the host. Regression test for:
//   - unsigned long long compares, division and right shifts (the compiled tier
//     and SSA compared as signed: `q > 0xFFFFFFFFull` was false for q ≥ 2^63);
//   - a switch on a 64-bit selector (all tiers compared the low 32 bits, so
//     `case 0x100000001:` matched x == 1);
//   - unary `~` (missing from the PTX code generator);
//   - __match_any_sync on 64-bit and float values (compared truncated to 32
//     bits / converted to int instead of by their bit pattern);
//   - __double_as_longlong / __longlong_as_double on the compiled tier;
//   - max/min of unsigned 64-bit values (the compiled and SSA tiers compared signed).
#undef NDEBUG
#include "vgre/compiler/backend/backend_registry.h"
#include "vgre/compiler/backend/execution_backend.h"
#include "vgre/compiler/frontend/codegen.h"
#include "vgre/compiler/frontend/compiled_kernel.h"
#include "vgre/compiler/frontend/ssa_ir.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace fe = vgre::compiler::frontend;
namespace be = vgre::compiler::backend;

static int g_fail = 0;
#define CHECK(c, m) do { if (!(c)) { std::printf("FAIL: %s (line %d)\n", std::string(m).c_str(), __LINE__); ++g_fail; } } while (0)

static void setEnv(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    if (value) setenv(name, value, 1); else unsetenv(name);
#endif
}

// Run `src`'s kernel k on `tier`; false (with the reason printed) if the tier declines.
static bool run(const std::string& tier, const std::string& src, int grid, int block, void** args, int n) {
    std::string err;
    if (tier == "compiled") {
        auto k = fe::CompiledKernel::compileSource(src, "k", err);
        if (!k) { std::printf("  compiled declined: %s\n", err.c_str()); return false; }
        return k->launch({(uint32_t)grid, 1, 1}, {(uint32_t)block, 1, 1}, args, n);
    }
    if (tier == "ssa" || tier == "ssa-eval") {
        // ssa-eval: the portable evaluator (VGRE_SSA_NATIVE=0), as on hosts without a native emitter
        if (tier == "ssa-eval") setEnv("VGRE_SSA_NATIVE", "0");
        auto k = fe::SsaProgram::compile(src, "k", err);
        if (tier == "ssa-eval") setEnv("VGRE_SSA_NATIVE", nullptr);
        if (!k) { std::printf("  ssa declined: %s\n", err.c_str()); return false; }
        return k->launch({(uint32_t)grid, 1, 1}, {(uint32_t)block, 1, 1}, args, n);
    }
    auto cg = fe::compileToPtx(src, "k");
    if (!cg.ok) { std::printf("  interpreter declined: %s\n", cg.error.c_str()); return false; }
    auto ib = be::makeBackend("interpreter");
    auto ik = ib->preparePtx(cg.ptx, "k");
    if (!ik) return false;
    be::LaunchConfig lc;
    lc.gridDim[0] = (uint32_t)grid;
    lc.blockDim[0] = (uint32_t)block;
    ib->launch(*ik, lc, args, n);
    return true;
}

static const char* kTiers[] = {"compiled", "ssa", "ssa-eval", "interpreter"};

// ── scalar 64-bit arithmetic ─────────────────────────────────────────────────
#define INT64_BODY                                                                        \
    long long x = a[i];                                                                   \
    int bi = b[i];                                                                        \
    long long y = x * 3 - (long long)bi * 1000000007LL + s;                               \
    y ^= y >> 17;                                                                         \
    y += x / 7 + x % 13;                                                                  \
    if (x < 0) y = -y;                                                                    \
    y += (x > bi) + (bi < 0 ? 1 : 2);                                                     \
    unsigned long long q = (unsigned long long)x;                                         \
    q = (q >> 3) | (q << 61);                                                             \
    q = q / 5u + q % 1000u + us;                                                          \
    q += (unsigned)bi;                                                                    \
    q += bi;                                                                              \
    int narrow = (int)(y >> 32) + (int)y;                                                 \
    unsigned un = (unsigned)q;                                                            \
    long long sw = 0;                                                                     \
    switch (x & 3) { case 0: sw = 10; break; case 1: sw = -1; break; default: sw = 0x123456789LL; } \
    switch (x) { case 0x100000001LL: sw += 100; break; case 1: sw += 200; break; default: break; } \
    long long acc = 0;                                                                    \
    for (long long k = 0; k < (x & 7); ++k) acc += k * x;                                 \
    long long ax = x < 0 ? (long long)(0ull - (unsigned long long)x) : x;                 \
    o[i] = y; o[n + i] = narrow + un; o[2 * n + i] = sw + acc;                            \
    o[3 * n + i] = ax % 1000 + (x != 0) * 10 + (q > 0xFFFFFFFFull) * 100 + (q >= 0x8000000000000000ull) * 1000 \
                   + (q < us) * 10000 + (q <= 5ull) * 100000 + (long long)((double)q * 1e-9) * 1000000; \
    u[i] = q; u[n + i] = ~q ^ (q << 7);                                                   \
    u[2 * n + i] = (q >> 60) + max(q, us) - min(q, 5ull) + (unsigned long long)max(x, (long long)bi); \
    u[3 * n + i] = (unsigned long long)bi * 3u + (unsigned long long)(unsigned)bi + ~bi + (bi >> (us & 7ull));

// CUDA's integer max/min overloads, for the host reference (unsigned 64-bit
// compares as unsigned).
static unsigned long long max(unsigned long long a, unsigned long long b) { return a > b ? a : b; }
static unsigned long long min(unsigned long long a, unsigned long long b) { return a < b ? a : b; }
static long long max(long long a, long long b) { return a > b ? a : b; }

// The host reference must wrap on signed overflow as the device tiers do (CUDA's
// integers wrap); -fwrapv is set for this file, and |x| of INT64_MIN — whose
// `x < 0 ? -x : x` an optimiser may fold to a non-negative value — is negated
// through unsigned arithmetic.
static void hostInt64(int i, long long* o, unsigned long long* u, const long long* a, const int* b, int n,
                      long long s, unsigned long long us) {
    INT64_BODY
}
#define STR2(...) #__VA_ARGS__
#define STR(...) STR2(__VA_ARGS__)

static void testScalar() {
    const std::string src =
        "extern \"C\" __global__ void k(long long* o, unsigned long long* u, const long long* a, const int* b,"
        " int n, long long s, unsigned long long us) {"
        " int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return; " STR(INT64_BODY) " }";
    const int n = 640;
    std::mt19937_64 g(3);
    std::vector<long long> a(n);
    std::vector<int> b(n);
    for (int i = 0; i < n; ++i) {
        const uint64_t v = g();
        a[i] = i % 3 == 0 ? (long long)v : i % 3 == 1 ? (long long)(int32_t)v : (long long)(v >> (v & 63));
        b[i] = (int)(g() % 4000000000ull) - 2000000000;
    }
    a[0] = 1; a[1] = 0x100000001LL; a[2] = 0x200000001LL; a[3] = (long long)0x8000000000000000ull; a[4] = 0;
    long long s = -0x123456789abcLL;
    unsigned long long us = 0xF00000000000000Full;
    int nn = n;
    std::vector<long long> ro(4 * n);
    std::vector<unsigned long long> ru(4 * n);
    for (int i = 0; i < n; ++i) hostInt64(i, ro.data(), ru.data(), a.data(), b.data(), n, s, us);
    const long long* pa = a.data();
    const int* pb = b.data();
    for (const char* tier : kTiers) {
        std::vector<long long> o(4 * n, 0);
        std::vector<unsigned long long> u(4 * n, 0);
        long long* po = o.data();
        unsigned long long* pu = u.data();
        void* args[] = {&po, &pu, &pa, &pb, &nn, &s, &us};
        if (!run(tier, src, n / 64, 64, args, 7)) { CHECK(false, std::string("int64 kernel runs on ") + tier); continue; }
        int bad = 0;
        for (int i = 0; i < 4 * n; ++i) {
            if (o[i] != ro[i] && bad++ < 3) std::printf("  %s o[%d] (part %d): %lld, host %lld\n", tier, i, i / n, o[i], ro[i]);
            if (u[i] != ru[i] && bad++ < 3) std::printf("  %s u[%d] (part %d): %llu, host %llu\n", tier, i, i / n, u[i], ru[i]);
        }
        std::printf("int64 scalar  %-12s %d mismatches\n", tier, bad);
        CHECK(bad == 0, std::string("64-bit arithmetic on ") + tier);
    }
}

// ── 64-bit and float warp matches, 64-bit shuffles ───────────────────────────
static void testWarp() {
    const char* srcAll = R"(extern "C" __global__ void k(long long* o, unsigned* m, const long long* a, const float* f, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
  long long x = a[i];
  o[i] = __shfl_xor_sync(0xffffffffu, x, 1);
  o[n + i] = __shfl_down_sync(0xffffffffu, x, 3);
  m[i] = __match_any_sync(0xffffffffu, x);
  m[n + i] = __match_any_sync(0xffffffffu, (unsigned long long)x >> 1);
  m[2 * n + i] = __match_any_sync(0xffffffffu, (int)x);
  m[3 * n + i] = __match_any_sync(0xffffffffu, f[i]);
  o[2 * n + i] = (long long)__ballot_sync(0xffffffffu, x != 12345) + (long long)__reduce_or_sync(0xffffffffu, 0x80000000u)
               + (long long)__match_any_sync(0xffffffffu, 5);
})";
    const int n = 64 * 4;
    std::vector<long long> a(n);
    std::vector<float> f(n);
    for (int i = 0; i < n; ++i) {
        // values that differ only above bit 31 (64-bit compare) and floats that are
        // equal as ints but not as floats (bit-pattern compare)
        a[i] = (long long)(((unsigned long long)(i % 5) << 32) | (unsigned long long)(i % 3) |
                           ((unsigned long long)(i % 2) << 63));
        f[i] = 1.0f + 0.25f * (float)(i % 4);
    }
    std::vector<long long> ro(3 * n);
    std::vector<unsigned> rm(4 * n);
    for (int i = 0; i < n; ++i) {
        const int w = i & ~31, l = i & 31;
        // CUDA's masks are unsigned: a full mask widens to 0xffffffff, not -1
        ro[2 * n + i] = 0xffffffffLL + 0x80000000LL + 0xffffffffLL;
        ro[i] = a[w + (l ^ 1)];
        ro[n + i] = l + 3 < 32 ? a[i + 3] : a[i];
        unsigned m0 = 0, m1 = 0, m2 = 0, m3 = 0;
        for (int k = 0; k < 32; ++k) {
            m0 |= (unsigned)(a[w + k] == a[i]) << k;
            m1 |= (unsigned)(((unsigned long long)a[w + k] >> 1) == ((unsigned long long)a[i] >> 1)) << k;
            m2 |= (unsigned)((int)a[w + k] == (int)a[i]) << k;
            m3 |= (unsigned)(f[w + k] == f[i]) << k;
        }
        rm[i] = m0; rm[n + i] = m1; rm[2 * n + i] = m2; rm[3 * n + i] = m3;
    }
    const long long* pa = a.data();
    const float* pf = f.data();
    int nn = n;
    for (const char* tier : kTiers) {
        // SSA declines a float match (it has no bit reinterpretation); it runs the rest
        std::string src = srcAll;
        const bool noFloat = std::string(tier).rfind("ssa", 0) == 0;
        if (noFloat) src.replace(src.find("  m[3 * n + i]"), std::string("  m[3 * n + i] = __match_any_sync(0xffffffffu, f[i]);").size(), "");
        std::vector<long long> o(3 * n, 0);
        std::vector<unsigned> m(4 * n, 0);
        long long* po = o.data();
        unsigned* pm = m.data();
        void* args[] = {&po, &pm, &pa, &pf, &nn};
        if (!run(tier, src, n / 64, 64, args, 5)) { CHECK(false, std::string("warp kernel runs on ") + tier); continue; }
        int bad = 0;
        for (int i = 0; i < 3 * n; ++i)
            if (o[i] != ro[i] && bad++ < 3) std::printf("  %s shuffle/mask o[%d]: %lld, want %lld\n", tier, i, o[i], ro[i]);
        for (int i = 0; i < (noFloat ? 3 : 4) * n; ++i)
            if (m[i] != rm[i] && bad++ < 3) std::printf("  %s match m[%d] (part %d): %08x, want %08x\n", tier, i, i / n, m[i], rm[i]);
        std::printf("int64 warp    %-12s %d mismatches%s\n", tier, bad, noFloat ? " (float match declined)" : "");
        CHECK(bad == 0, std::string("64-bit / float warp match on ") + tier);
    }
    // SSA must decline a float match rather than compare converted values
    std::string err;
    CHECK(fe::SsaProgram::compile(srcAll, "k", err) == nullptr && err.find("floating") != std::string::npos,
          "SSA declines __match_any_sync on a float: " + err);
}

// ── double ↔ long long bit reinterpretation ──────────────────────────────────
static void testBits() {
    const char* src = R"(extern "C" __global__ void k(long long* o, const double* d, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
  o[i] = __double_as_longlong(d[i]);
  o[n + i] = __double_as_longlong(__longlong_as_double(o[i] ^ 1) * 2.0);
})";
    const int n = 64;
    std::vector<double> d(n);
    for (int i = 0; i < n; ++i) d[i] = (i - 30) * 1.375e10 + 0.5;
    d[0] = -0.0;
    std::vector<long long> ro(2 * n);
    for (int i = 0; i < n; ++i) {
        std::memcpy(&ro[i], &d[i], 8);
        double t; long long b = ro[i] ^ 1; std::memcpy(&t, &b, 8); t *= 2.0; std::memcpy(&ro[n + i], &t, 8);
    }
    const double* pd = d.data();
    int nn = n;
    for (const char* tier : {"compiled", "interpreter"}) {   // SSA has no bit reinterpretation
        std::vector<long long> o(2 * n, 0);
        long long* po = o.data();
        void* args[] = {&po, &pd, &nn};
        if (!run(tier, src, 1, 64, args, 3)) { CHECK(false, std::string("bits kernel runs on ") + tier); continue; }
        int bad = 0;
        for (int i = 0; i < 2 * n; ++i) bad += o[i] != ro[i];
        std::printf("double bits   %-12s %d mismatches\n", tier, bad);
        CHECK(bad == 0, std::string("__double_as_longlong/__longlong_as_double on ") + tier);
    }
}

int main() {
    testScalar();
    testWarp();
    testBits();
    if (g_fail) { std::printf("%d failure(s)\n", g_fail); return 1; }
    std::printf("PASS: 64-bit integer semantics agree with the host on every CPU tier\n");
    return 0;
}
