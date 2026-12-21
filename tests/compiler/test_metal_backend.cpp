// The Metal compute tier, differentially against the compiled CPU tier.
//
// On every platform: each kernel of the Metal subset translates to MSL, and
// kernels outside it (double, __match_*_sync, printf, recursion, __shared__ in
// a helper) are rejected with their reason. With a Metal device (Apple): each
// kernel is compiled by the Metal compiler, run on the GPU and on the compiled
// tier, and the outputs compared — integers exactly, floats within MSL's
// precise-math bounds; launches the tier must decline leave memory untouched;
// and the engine route (VGRE_EXEC_BACKEND=metal) runs a kernel on the GPU.
// Skips (77) on an Apple platform without a Metal device.
#undef NDEBUG
#include "vgre/api/vgre_c_api.h"
#include "vgre/compiler/frontend/compiled_kernel.h"
#include "vgre/compiler/frontend/metal_kernel.h"
#include "vgre/core/runtime_engine.h"
#include "vgre/xla/half.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace fe = vgre::compiler::frontend;

static int g_fail = 0;
#define CHECK(c, m) do { if (!(c)) { std::printf("FAIL: %s (line %d)\n", std::string(m).c_str(), __LINE__); ++g_fail; } } while (0)

struct Arena {
    std::vector<std::pair<const uint8_t*, size_t>> ranges;
    void add(const void* p, size_t n) { ranges.push_back({(const uint8_t*)p, n}); }
    fe::MetalKernel::RangeResolver resolver() {
        return [this](const void* p, const void*& base, size_t& bytes) {
            for (auto& r : ranges)
                if ((const uint8_t*)p >= r.first && (const uint8_t*)p < r.first + r.second) {
                    base = r.first; bytes = r.second; return true;
                }
            return false;
        };
    }
};

enum class Cmp { Exact, Tight, Loose, Half };
static bool close(float g, float c, Cmp m) {
    if (std::isnan(g) || std::isnan(c)) return std::isnan(g) && std::isnan(c);
    if (g == c) return true;
    if (m == Cmp::Exact) return false;
    // Half: one fp16 ulp (2^-10 relative), for values rounded to half after a float
    // function whose last float bit may differ between the tiers
    const float tol = m == Cmp::Tight ? 2e-6f : m == Cmp::Loose ? 2e-4f : 1.0e-3f;
    return std::fabs(g - c) <= tol * (1.0f + std::fabs(c));
}

// Buffers are raw 32-bit words; `order`: >= 0 a buffer (optionally at a word offset),
// < 0 the scalar -(k+1).
struct Case {
    std::string src, name;
    fe::Extent grid, block;
    std::vector<std::vector<uint32_t>> bufs;
    std::vector<bool> isFloat;
    std::vector<int> order;
    std::vector<size_t> wordOffset;   // per order entry (pointers): offset into the buffer
    std::vector<std::vector<uint8_t>> scalars;
    size_t shared = 0;
    Cmp cmp = Cmp::Exact;
    // Buffers of __half pairs compared half by half, any NaN equal to any NaN: a copied NaN
    // keeps its payload on the GPU (as on CUDA) and is quietened on the CPU tiers.
    std::vector<bool> halfNan;
    // Expected buffers computed on the host (functions no CPU tier offers); otherwise the
    // compiled tier runs the kernel.
    std::function<void(std::vector<std::vector<uint32_t>>&)> host;
};

static std::vector<Case> g_cases;

static void runCase(Case& c, bool device) {
    std::string msl, err;
    const bool tr = fe::MetalKernel::translate(c.src, c.name, msl, err);
    CHECK(tr, c.name + ": translates to MSL: " + err);
    if (!tr || !device) return;
    auto gk = fe::MetalKernel::compileSource(c.src, c.name, err);
    if (!gk) std::printf("---- %s MSL ----\n%s\n----\n", c.name.c_str(), msl.c_str());
    CHECK(gk != nullptr, c.name + ": the Metal compiler accepts the kernel: " + err);
    std::unique_ptr<fe::CompiledKernel> ck;
    if (!c.host) {
        ck = fe::CompiledKernel::compileSource(c.src, c.name, err);
        CHECK(ck != nullptr, c.name + ": compiled tier: " + err);
    }
    if (!gk || (!ck && !c.host)) return;
    std::vector<std::vector<uint32_t>> g = c.bufs, h = c.bufs;
    Arena arena;
    for (auto& b : g) arena.add(b.data(), b.size() * 4);
    std::vector<void*> gp(c.order.size()), hp(c.order.size());
    std::vector<void*> gargs, hargs;
    for (size_t k = 0; k < c.order.size(); ++k) {
        const int o = c.order[k];
        if (o >= 0) {
            const size_t off = k < c.wordOffset.size() ? c.wordOffset[k] : 0;
            gp[k] = g[(size_t)o].data() + off;
            hp[k] = h[(size_t)o].data() + off;
            gargs.push_back(&gp[k]);
            hargs.push_back(&hp[k]);
        } else {
            gargs.push_back(c.scalars[(size_t)(-o - 1)].data());
            hargs.push_back(c.scalars[(size_t)(-o - 1)].data());
        }
    }
    std::string why;
    const bool ran = gk->launch(c.grid, c.block, gargs.data(), (int)gargs.size(), c.shared, arena.resolver(), &why);
    CHECK(ran, c.name + ": Metal launch: " + why);
    if (c.host) c.host(h);
    else CHECK(ck->launch(c.grid, c.block, hargs.data(), (int)hargs.size(), c.shared), c.name + ": CPU launch");
    size_t bad = 0, total = 0;
    for (size_t b = 0; b < g.size(); ++b)
        for (size_t i = 0; i < g[b].size(); ++i) {
            ++total;
            bool ok;
            if (c.isFloat[b]) {
                float x, y;
                std::memcpy(&x, &g[b][i], 4);
                std::memcpy(&y, &h[b][i], 4);
                ok = close(x, y, c.cmp);
                if (!ok && bad < 3) std::printf("  %s buf%zu[%zu]: gpu=%.9g cpu=%.9g\n", c.name.c_str(), b, i, x, y);
            } else if (b < c.halfNan.size() && c.halfNan[b]) {
                auto nanH = [](uint32_t v) { return (v & 0x7c00u) == 0x7c00u && (v & 0x3ffu) != 0; };
                ok = true;
                for (int sh = 0; sh < 32; sh += 16) {
                    const uint32_t x = (g[b][i] >> sh) & 0xffffu, y = (h[b][i] >> sh) & 0xffffu;
                    ok &= x == y || (nanH(x) && nanH(y));
                }
                if (!ok && bad < 3)
                    std::printf("  %s buf%zu[%zu]: gpu=0x%08x cpu=0x%08x\n", c.name.c_str(), b, i, g[b][i], h[b][i]);
            } else {
                ok = g[b][i] == h[b][i];
                if (!ok && bad < 3)
                    std::printf("  %s buf%zu[%zu]: gpu=0x%08x cpu=0x%08x\n", c.name.c_str(), b, i, g[b][i], h[b][i]);
            }
            bad += !ok;
        }
    std::printf("%-12s %zu values, %zu mismatches\n", c.name.c_str(), total, bad);
    CHECK(bad == 0, c.name + ": GPU == CPU");
}

template <typename T> static std::vector<uint8_t> scalar(T v) {
    std::vector<uint8_t> b(sizeof(T));
    std::memcpy(b.data(), &v, sizeof(T));
    return b;
}
static std::vector<uint32_t> floats(size_t n, std::mt19937& rng, float lo, float hi) {
    std::uniform_real_distribution<float> U(lo, hi);
    std::vector<uint32_t> v(n);
    for (auto& w : v) { float f = U(rng); std::memcpy(&w, &f, 4); }
    return v;
}
static std::vector<uint32_t> ints(size_t n, std::mt19937& rng, int lo, int hi) {
    std::uniform_int_distribution<int> U(lo, hi);
    std::vector<uint32_t> v(n);
    for (auto& w : v) w = (uint32_t)U(rng);
    return v;
}
static std::vector<uint32_t> packHalves(const std::vector<uint16_t>& v) {
    std::vector<uint32_t> w((v.size() + 1) / 2, 0);
    std::memcpy(w.data(), v.data(), v.size() * 2);
    return w;
}
static void setEnv(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    if (value) setenv(name, value, 1); else unsetenv(name);
#endif
}

static void buildCases() {
    std::mt19937 rng(11);
    {
        Case c;
        c.name = "saxpy";
        c.src = "extern \"C\" __global__ void saxpy(float a, const float* x, float* y, int n) {"
                " int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) y[i] = a * x[i] + y[i]; }";
        const int n = (1 << 20) + 77;
        c.block = {256, 1, 1};
        c.grid = {(uint32_t)((n + 255) / 256), 1, 1};
        c.bufs = {floats(n, rng, -1, 1), floats(n, rng, -1, 1)};
        c.isFloat = {true, true};
        c.scalars = {scalar(1.75f), scalar(n)};
        c.order = {-1, 0, 1, -2};
        c.cmp = Cmp::Tight;   // the CPU tiers may contract a*x+y; Metal (fast math off) does not
        g_cases.push_back(c);
    }
    {   // integer control flow, a __device__ helper, unsigned arithmetic
        Case c;
        c.name = "control";
        c.src = R"(
__device__ int clampi(int v, int lo, int hi) { if (v < lo) return lo; if (v > hi) return hi; return v; }
extern "C" __global__ void control(int* out, const int* in, int n, unsigned m) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  int acc = 0;
  for (int k = 0; k < 10; ++k) { if (k == 3) continue; if (in[i] > 100 && k > 7) break; acc += in[i] * k; }
  int j = 0, q = 2; while (j < 4) { acc ^= j << q; j++; }
  do { acc -= 7; } while (acc > 1000);
  unsigned u = (unsigned)acc % m;
  acc = (i & 1) ? (int)(u >> 1) : acc >> 2;
  acc += (in[i] < -50 || in[i] > 50) + !acc * 3 + clampi(in[i], -20, 20);
  acc -= (in[i] / 7) + (in[i] % 5);
  switch (in[i] & 3) { case 0: acc += 1; break; case 1: acc *= 3; case 2: acc -= 5; break; default: acc = -acc; }
  out[i] = acc;
})";
        const int n = 5000;
        c.block = {128, 1, 1};
        c.grid = {(uint32_t)((n + 127) / 128), 1, 1};
        c.bufs = {std::vector<uint32_t>(n, 0), ints(n, rng, -300, 300)};
        c.isFloat = {false, false};
        c.scalars = {scalar(n), scalar(13u)};
        c.order = {0, 1, -1, -2};
        g_cases.push_back(c);
    }
    {   // bit operations and reinterpretation
        Case c;
        c.name = "bits";
        c.src = R"(
extern "C" __global__ void bits(unsigned* out, const float* x, const int* v, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  unsigned b = __float_as_uint(x[i]);
  int s = v[i];
  out[6 * i + 0] = b + 0x7fffu + ((b >> 16) & 1u);
  out[6 * i + 1] = (unsigned)max(s, -7) + (unsigned)min(s, 9) * 3u + (unsigned)abs(s);
  out[6 * i + 2] = __float_as_uint(x[i] * 0.0f) ^ __float_as_uint(-x[i]) ^ (unsigned)__float_as_int(__int_as_float(s & 0x3fffffff));
  out[6 * i + 3] = (unsigned)(s >> 3) ^ (b >> (s & 31)) ^ (unsigned)(s << 5);
  out[6 * i + 4] = (unsigned)(int)(x[i] * 1000.0f) + (unsigned)(int)(float)(s / 3);
  out[6 * i + 5] = __float_as_uint(__uint_as_float(b & 0x7f7fffffu) + 1.0f);
})";
        const int n = 4096;
        c.block = {64, 1, 1};
        c.grid = {(uint32_t)(n / 64), 1, 1};
        c.bufs = {std::vector<uint32_t>(6 * n, 0), floats(n, rng, -100, 100), ints(n, rng, -100000, 100000)};
        c.isFloat = {false, false, false};
        c.scalars = {scalar(n)};
        c.order = {0, 1, 2, -1};
        g_cases.push_back(c);
    }
    {   // integer intrinsics no CPU tier offers, against the host
        Case c;
        c.name = "intrinsics";
        c.src = R"(
extern "C" __global__ void intrinsics(unsigned* out, const int* v, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  int s = v[i];
  unsigned u = (unsigned)s * 2654435761u;
  out[6 * i + 0] = (unsigned)__popc(u);
  out[6 * i + 1] = (unsigned)__clz(s);
  out[6 * i + 2] = (unsigned)__ffs(s);
  out[6 * i + 3] = __brev(u);
  out[6 * i + 4] = __umulhi(u, 0x9e3779b9u);
  out[6 * i + 5] = (unsigned)__mulhi(s, -1640531527);
})";
        const int n = 4096;
        c.block = {64, 1, 1};
        c.grid = {(uint32_t)(n / 64), 1, 1};
        std::vector<uint32_t> v = ints(n, rng, -100000000, 100000000);
        v[0] = 0;
        v[1] = 0x80000000u;
        c.bufs = {std::vector<uint32_t>(6 * n, 0), v};
        c.isFloat = {false, false};
        c.scalars = {scalar(n)};
        c.order = {0, 1, -1};
        c.host = [n](std::vector<std::vector<uint32_t>>& b) {
            for (int i = 0; i < n; ++i) {
                const int32_t s = (int32_t)b[1][(size_t)i];
                const uint32_t u = (uint32_t)s * 2654435761u;
                uint32_t* o = &b[0][(size_t)6 * i];
                int pc = 0, lz = 0, fs = 0;
                for (int k = 0; k < 32; ++k) pc += (u >> k) & 1;
                while (lz < 32 && !(((uint32_t)s << lz) & 0x80000000u)) ++lz;
                if (s) { fs = 1; while (!(((uint32_t)s >> (fs - 1)) & 1)) ++fs; }
                uint32_t r = 0;
                for (int k = 0; k < 32; ++k) r |= ((u >> k) & 1u) << (31 - k);
                o[0] = (uint32_t)pc;
                o[1] = (uint32_t)lz;
                o[2] = (uint32_t)fs;
                o[3] = r;
                o[4] = (uint32_t)(((uint64_t)u * 0x9e3779b9u) >> 32);
                o[5] = (uint32_t)(int32_t)(((int64_t)s * -1640531527LL) >> 32);
            }
        };
        g_cases.push_back(c);
    }
    {   // __shared__ tree reduction with barriers (same summation order as the CPU tier)
        Case c;
        c.name = "reduce";
        c.src = R"(
extern "C" __global__ void reduce(float* out, const float* x, int n) {
  __shared__ float s[256];
  int t = threadIdx.x, i = blockIdx.x * 256 + t;
  s[t] = i < n ? x[i] : 0.0f;
  __syncthreads();
  for (int stride = 128; stride > 0; stride >>= 1) {
    if (t < stride) s[t] += s[t + stride];
    __syncthreads();
  }
  if (t == 0) out[blockIdx.x] = s[0];
})";
        const int n = 256 * 300 - 5;
        c.block = {256, 1, 1};
        c.grid = {300, 1, 1};
        c.bufs = {std::vector<uint32_t>(300, 0), floats(n, rng, -1, 1)};
        c.isFloat = {true, true};
        c.scalars = {scalar(n)};
        c.order = {0, 1, -1};
        g_cases.push_back(c);
    }
    {   // dynamic extern __shared__ memory, integer prefix sums
        Case c;
        c.name = "dynshared";
        c.src = R"(
extern "C" __global__ void dynshared(int* out, const int* in) {
  extern __shared__ int buf[];
  int t = threadIdx.x, base = blockIdx.x * blockDim.x;
  buf[t] = in[base + t];
  __syncthreads();
  if (t == 0) { int acc = 0; for (unsigned k = 0; k < blockDim.x; ++k) { acc += buf[k]; buf[k] = acc; } }
  __syncthreads();
  out[base + t] = buf[t];
})";
        c.block = {128, 1, 1};
        c.grid = {64, 1, 1};
        c.bufs = {std::vector<uint32_t>(128 * 64, 0), ints(128 * 64, rng, -1000, 1000)};
        c.isFloat = {false, false};
        c.order = {0, 1};
        c.shared = 128 * 4;
        g_cases.push_back(c);
    }
    {   // atomics: global and shared, integer and float
        Case c;
        c.name = "atomics";
        c.src = R"(
extern "C" __global__ void atomics(int* hist, unsigned* stats, float* fsum, const int* v, int n) {
  __shared__ int local[16];
  __shared__ unsigned cnt;
  int t = threadIdx.x;
  if (t < 16) local[t] = 0;
  if (t == 0) cnt = 0;
  __syncthreads();
  int i = blockIdx.x * blockDim.x + t;
  if (i < n) {
    int x = v[i];
    atomicAdd(&local[x & 15], 1);
    atomicAdd(&cnt, 1u);
    atomicMin(&hist[16], x);
    atomicMax(&hist[17], x);
    atomicAdd(&fsum[x & 7], 1.0f);
    atomicAdd(&fsum[8 + (x & 3)], 0.5f);
    atomicOr(&stats[0], 1u << (x & 31));
    atomicXor(&stats[1], (unsigned)x);
    atomicAnd(&stats[2], ~(1u << (x & 15)));
    atomicSub(&hist[18], x & 255);
    int old = atomicCAS(&hist[19], 0, 0);
    while (true) { int seen = atomicCAS(&hist[19], old, old + (x & 1)); if (seen == old) break; old = seen; }
  }
  __syncthreads();
  if (t < 16) atomicAdd(&hist[t], local[t]);
  if (t == 0) atomicAdd(&stats[5], cnt);
})";
        const int n = 20000;
        c.block = {128, 1, 1};
        c.grid = {(uint32_t)((n + 127) / 128), 1, 1};
        std::vector<uint32_t> hist(20, 0);
        hist[16] = 0x7fffffff;
        hist[17] = 0x80000000u;
        std::vector<uint32_t> stats = {0, 0, 0xffffffffu, 0, 0, 0};
        c.bufs = {hist, stats, std::vector<uint32_t>(12, 0), ints(n, rng, -100000, 100000)};
        c.isFloat = {false, false, true, false};
        c.scalars = {scalar(n)};
        c.order = {0, 1, 2, 3, -1};
        g_cases.push_back(c);
    }
    {   // atomicInc / atomicDec (wrapping counters), against the host: the final values do
        // not depend on the order of the updates
        Case c;
        c.name = "incdec";
        c.src = R"(
extern "C" __global__ void incdec(unsigned* ctr, int n) {
  __shared__ unsigned s;
  if (threadIdx.x == 0) s = 5;
  __syncthreads();
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) { atomicInc(&ctr[0], 99u); atomicDec(&ctr[1], 1000u); atomicInc(&s, 6u); }
  __syncthreads();
  if (threadIdx.x == 0) atomicAdd(&ctr[2], s);
})";
        const int n = 20000;
        c.block = {128, 1, 1};
        c.grid = {(uint32_t)((n + 127) / 128), 1, 1};
        c.bufs = {std::vector<uint32_t>{0, 500, 0}};
        c.isFloat = {false};
        c.scalars = {scalar(n)};
        c.order = {0, -1};
        const uint32_t blocks = c.grid.x;
        c.host = [n, blocks](std::vector<std::vector<uint32_t>>& b) {
            uint32_t a = b[0][0], d = b[0][1];
            for (int i = 0; i < n; ++i) { a = a >= 99u ? 0u : a + 1u; d = (d == 0u || d > 1000u) ? 1000u : d - 1u; }
            uint32_t sum = 0;
            for (uint32_t blk = 0; blk < blocks; ++blk) {
                const int active = std::min(128, n - (int)blk * 128);
                uint32_t s = 5;
                for (int t = 0; t < active; ++t) s = s >= 6u ? 0u : s + 1u;
                sum += s;
            }
            b[0][0] = a;
            b[0][1] = d;
            b[0][2] += sum;
        };
        g_cases.push_back(c);
    }
    {   // structs, vector types, by-value struct parameter, 8/16/64-bit types
        Case c;
        c.name = "structs";
        c.src = R"(
struct P { int a; float b; long long c; char d; };
extern "C" __global__ void structs(float4* o, const float4* x, P* ps, P k, short* sh, const unsigned char* bytes, long long* w, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float4 v = x[i];
  o[i] = make_float4(v.y, v.x, v.w * 2.0f, v.z + k.b);
  P p = ps[i];
  p.a += k.a;
  p.c = p.c * 3 + k.c;
  p.d = (char)(p.d + 100);
  p.b = (float)p.a * 0.25f;
  ps[i] = p;
  sh[i] = (short)(bytes[i] * 300 - 20000);
  long long z = w[i];
  w[i] = (z << 7) / 13 - (z >> 3) + (long long)(unsigned)i * 0x100000001LL;
})";
        const int n = 1000;
        c.block = {64, 1, 1};
        c.grid = {(uint32_t)((n + 63) / 64), 1, 1};
        struct P { int a; float b; long long c; char d; };
        std::vector<uint32_t> ps(n * sizeof(P) / 4);
        {
            std::vector<P> pv(n);
            for (int i = 0; i < n; ++i) { pv[i].a = (int)rng() % 1000; pv[i].b = 0; pv[i].c = (long long)rng() * 977; pv[i].d = (char)(rng() & 0x7f); }
            std::memcpy(ps.data(), pv.data(), ps.size() * 4);
        }
        std::vector<uint32_t> w(2 * n);
        for (auto& x : w) x = (uint32_t)rng();
        c.bufs = {std::vector<uint32_t>(4 * n, 0), floats(4 * n, rng, -10, 10), ps, std::vector<uint32_t>(n / 2, 0),
                  ints(n / 4, rng, 0, 0x7fffffff), w};
        c.isFloat = {true, true, false, false, false, false};
        P k{7, 1.5f, -12345678901LL, 3};
        std::vector<uint8_t> kb(sizeof(P), 0);
        std::memcpy(kb.data(), &k, sizeof(P));
        c.scalars = {kb, scalar(n)};
        c.order = {0, 1, 2, -1, 3, 4, 5, -2};
        g_cases.push_back(c);
    }
    {   // math functions (MSL precise math vs the host's libm through the compiled tier)
        Case c;
        c.name = "math";
        c.src = R"(
extern "C" __global__ void math(float* o, const float* x, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float a = x[i], p = fabsf(a) + 0.5f;
  o[10 * i + 0] = expf(a * 0.25f);
  o[10 * i + 1] = logf(p);
  o[10 * i + 2] = sinf(a);
  o[10 * i + 3] = cosf(a);
  o[10 * i + 4] = powf(p, 1.7f);
  o[10 * i + 5] = tanhf(a * 0.5f);
  o[10 * i + 6] = sqrtf(p) + rsqrtf(p);
  o[10 * i + 7] = floorf(a) + ceilf(a * 0.5f) + exp2f(a * 0.1f) + log2f(p);
  o[10 * i + 8] = fminf(a, 0.5f) + fmaxf(a, -0.5f) + fmaf(a, 2.0f, 1.0f);
  o[10 * i + 9] = a / p;
})";
        const int n = 4096;
        c.block = {128, 1, 1};
        c.grid = {(uint32_t)(n / 128), 1, 1};
        c.bufs = {std::vector<uint32_t>(10 * n, 0), floats(n, rng, -8, 8)};
        c.isFloat = {true, true};
        c.scalars = {scalar(n)};
        c.order = {0, 1, -1};
        c.cmp = Cmp::Loose;
        g_cases.push_back(c);
    }
    {   // math functions no CPU tier offers, against the host's libm
        Case c;
        c.name = "math2";
        c.src = R"(
extern "C" __global__ void math2(float* o, const float* x, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float a = x[i], p = fabsf(a) + 0.5f;
  o[8 * i + 0] = truncf(a * 3.0f) + roundf(a * 2.0f) + rintf(a * 4.0f);
  o[8 * i + 1] = fmodf(a, 1.25f);
  o[8 * i + 2] = atan2f(a, p);
  o[8 * i + 3] = tanf(a * 0.15f);
  o[8 * i + 4] = log10f(p) + exp10f(a * 0.1f);
  o[8 * i + 5] = sinhf(a * 0.5f) + asinf(a * 0.1f) + acosf(a * 0.1f);
  o[8 * i + 6] = copysignf(p, a) + fdimf(a, 1.0f) + __fdividef(a, p);
  o[8 * i + 7] = (isnan(a / 0.0f - a / 0.0f) ? 1.0f : 0.0f) + (isinf(1.0f / (a - a)) ? 2.0f : 0.0f);
})";
        const int n = 4096;
        c.block = {128, 1, 1};
        c.grid = {(uint32_t)(n / 128), 1, 1};
        c.bufs = {std::vector<uint32_t>(8 * n, 0), floats(n, rng, -8, 8)};
        c.isFloat = {true, true};
        c.scalars = {scalar(n)};
        c.order = {0, 1, -1};
        c.cmp = Cmp::Loose;
        c.host = [n](std::vector<std::vector<uint32_t>>& b) {
            for (int i = 0; i < n; ++i) {
                float a;
                std::memcpy(&a, &b[1][(size_t)i], 4);
                const float p = std::fabs(a) + 0.5f;
                float r[8];
                r[0] = std::trunc(a * 3.0f) + std::round(a * 2.0f) + std::nearbyint(a * 4.0f);
                r[1] = std::fmod(a, 1.25f);
                r[2] = std::atan2(a, p);
                r[3] = std::tan(a * 0.15f);
                r[4] = std::log10(p) + std::pow(10.0f, a * 0.1f);
                r[5] = std::sinh(a * 0.5f) + std::asin(a * 0.1f) + std::acos(a * 0.1f);
                r[6] = std::copysign(p, a) + std::fdim(a, 1.0f) + a / p;
                r[7] = 3.0f;   // inf - inf is NaN; 1 / 0 is infinite
                std::memcpy(&b[0][(size_t)8 * i], r, sizeof r);
            }
        };
        g_cases.push_back(c);
    }
    {   // 2-D grid, shared tile transpose, helpers on shared / global / per-thread pointers
        Case c;
        c.name = "transpose";
        c.src = R"(
__device__ void addTo(float* p, int i, float v) { p[i] += v; }
__device__ float sum3(const float* p) { return p[0] + p[1] + p[2]; }
extern "C" __global__ void transpose(float* out, const float* in, int w, int h) {
  __shared__ float tile[16][17];
  int x = blockIdx.x * 16 + threadIdx.x, y = blockIdx.y * 16 + threadIdx.y;
  if (x < w && y < h) tile[threadIdx.y][threadIdx.x] = in[y * w + x];
  __syncthreads();
  float loc[3];
  loc[0] = 1.0f; loc[1] = 2.0f; loc[2] = 0.0f;
  addTo(loc, 2, (float)threadIdx.x);
  int tx = blockIdx.y * 16 + threadIdx.x, ty = blockIdx.x * 16 + threadIdx.y;
  if (tx < h && ty < w) {
    out[ty * h + tx] = tile[threadIdx.x][threadIdx.y];
    addTo(out, ty * h + tx, sum3(loc));
  }
  __syncthreads();
  addTo(&tile[0][0], threadIdx.y * 17 + threadIdx.x, 1.0f);
  __syncthreads();
  if (tx < h && ty < w) addTo(out, ty * h + tx, tile[threadIdx.x][threadIdx.y]);
})";
        const int w = 100, h = 70;
        c.block = {16, 16, 1};
        c.grid = {(uint32_t)((w + 15) / 16), (uint32_t)((h + 15) / 16), 1};
        c.bufs = {std::vector<uint32_t>(w * h, 0), floats(w * h, rng, -5, 5)};
        c.isFloat = {true, true};
        c.scalars = {scalar(w), scalar(h)};
        c.order = {0, 1, -1, -2};
        g_cases.push_back(c);
    }
    {   // warp intrinsics on 32-lane SIMD-groups: a 2-D block (lanes follow the linear
        // thread index), sub-warp widths, partial last warp, votes and reductions
        Case c;
        c.name = "warp";
        c.src = R"(
extern "C" __global__ void warp(int* out, float* fo, const int* in, const float* fin) {
  int t = threadIdx.y * blockDim.x + threadIdx.x;
  int i = blockIdx.x * (blockDim.x * blockDim.y) + t;
  int v = in[i];
  float f = fin[i];
  unsigned full = 0xffffffffu;
  out[12 * i + 0] = __shfl_sync(full, v, 5);
  out[12 * i + 1] = __shfl_sync(full, v, t + 3, 8);
  out[12 * i + 2] = __shfl_up_sync(full, v, 3);
  out[12 * i + 3] = __shfl_down_sync(full, v, 2, 16);
  out[12 * i + 4] = __shfl_xor_sync(full, v, 9);
  out[12 * i + 5] = __shfl_xor_sync(full, v, 5, 4);
  out[12 * i + 6] = (int)__ballot_sync(full, v > 0);
  out[12 * i + 7] = __any_sync(full, v > 900) + 2 * __all_sync(full, v > -1000);
  out[12 * i + 8] = __reduce_add_sync(full, v);
  out[12 * i + 9] = __reduce_min_sync(full, v) ^ __reduce_max_sync(full, v);
  out[12 * i + 10] = (int)(__reduce_and_sync(full, (unsigned)v) ^ __reduce_or_sync(full, (unsigned)v) ^ __reduce_xor_sync(full, (unsigned)v));
  float s = f;
  for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(full, s, off);
  __syncwarp();
  fo[i] = __shfl_sync(full, s, 0);
  out[12 * i + 11] = __shfl_up_sync(full, v, 1, 4);
})";
        const int blocks = 40, threads = 16 * 8;
        const int n = blocks * threads;
        c.block = {16, 8, 1};
        c.grid = {(uint32_t)blocks, 1, 1};
        c.bufs = {std::vector<uint32_t>(12 * n, 0), std::vector<uint32_t>(n, 0), ints(n, rng, -1000, 1000), floats(n, rng, -1, 1)};
        c.isFloat = {false, true, false, false};
        c.order = {0, 1, 2, 3};
        c.cmp = Cmp::Tight;
        g_cases.push_back(c);
    }
    {   // a block that is not a whole number of warps: the last SIMD-group has 16 lanes
        Case c;
        c.name = "warp_tail";
        c.src = R"(
extern "C" __global__ void warp_tail(int* out, const int* in) {
  int t = threadIdx.x, i = blockIdx.x * blockDim.x + t;
  unsigned mask = t >= 32 ? 0x0000ffffu : 0xffffffffu;
  int v = in[i];
  out[3 * i + 0] = (int)__ballot_sync(mask, v & 1);
  out[3 * i + 1] = __shfl_xor_sync(mask, v, 1) + __shfl_xor_sync(mask, v, 8);
  out[3 * i + 2] = __shfl_down_sync(mask, v, 4, 8);
})";
        c.block = {48, 1, 1};
        c.grid = {20, 1, 1};
        c.bufs = {std::vector<uint32_t>(3 * 48 * 20, 0), ints(48 * 20, rng, -1000, 1000)};
        c.isFloat = {false, false};
        c.order = {0, 1};
        g_cases.push_back(c);
    }
    {   // __half (as the Vulkan tier's test): arithmetic exactly rounded and compared bit for
        // bit, comparisons, a __half scalar parameter, and the float-function intrinsics
        // (rounded to half) within one half ulp
        Case c;
        c.name = "half";
        c.src = R"(
extern "C" __global__ void half(__half* h, float* f, int* c, const __half* a, const __half* b, int n, __half s) {
  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
  __half x = a[i], y = b[i];
  h[i] = __hadd(x, y);
  h[n + i] = __hmul(__hsub(x, y), s);
  h[2 * n + i] = __hmax(x, y);
  h[3 * n + i] = __hneg(__hmin(x, y));
  h[4 * n + i] = __float2half(__half2float(x) * 3.1f);
  h[5 * n + i] = hfloor(x);
  h[6 * n + i] = hrint(__hmul(y, s));
  h[7 * n + i] = __habs(y);
  h[8 * n + i] = htrunc(__hmul(x, s));
  h[9 * n + i] = hceil(y);
  h[10 * n + i] = __float2half_rn(__half2float(x) * 1e-5f);
  c[i] = __hlt(x, y) + 2 * __heq(x, y) + 4 * __hge(x, y) + 8 * __hne(x, s) + 16 * __hle(y, s) + 32 * __hgt(x, s);
  f[i] = __half2float(hsin(x));
  f[n + i] = __half2float(hcos(y));
  f[2 * n + i] = __half2float(hexp(y));
  f[3 * n + i] = __half2float(hexp2(x));
  f[4 * n + i] = __half2float(hexp10(__hmul(y, s)));
  f[5 * n + i] = __half2float(hlog(__habs(x)));
  f[6 * n + i] = __half2float(hlog2(__habs(y)));
  f[7 * n + i] = __half2float(hlog10(__habs(x)));
  f[8 * n + i] = __half2float(hsqrt(__habs(x)));
  f[9 * n + i] = __half2float(hrsqrt(__habs(y)));
  f[10 * n + i] = __half2float(hrcp(x));
  f[11 * n + i] = __half2float(__hdiv(x, y));
  f[12 * n + i] = __half2float(__hfma(x, y, s));
})";
        const int n = 2999;
        c.block = {64, 1, 1};
        c.grid = {(uint32_t)((n + 63) / 64), 1, 1};
        // nonzero halves of either sign in [0.125, 4), with some equal pairs
        auto halves = [&](int seed) {
            std::mt19937 r((unsigned)seed);
            std::vector<uint16_t> v(n);
            for (auto& x : v) x = (uint16_t)(((r() & 1u) << 15) | (0x3000u + r() % 0x1000u));
            return v;
        };
        std::vector<uint16_t> ha = halves(21), hb = halves(22);
        for (int i = 0; i < n; i += 11) hb[i] = ha[i];
        c.bufs = {std::vector<uint32_t>((11 * n + 1) / 2, 0x3c003c00u), std::vector<uint32_t>(13 * n, 0),
                  std::vector<uint32_t>(n, 0), packHalves(ha), packHalves(hb)};
        c.isFloat = {false, true, false, false, false};
        c.scalars = {scalar(n), scalar((uint16_t)0xbe00u)};   // s = -1.5
        c.order = {0, 1, 2, 3, 4, -1, -2};
        c.cmp = Cmp::Half;
        g_cases.push_back(c);
    }
    {   // __half through every conversion the Metal tier writes: all 65536 bit patterns copied,
        // widened and narrowed; float → half at ties, subnormals, overflow and NaN; assignment,
        // compound assignment and ++/--, a helper's parameter and return, __shared__ halves,
        // a __half struct member, unary minus, comparisons and an int conversion
        Case c;
        c.name = "halfconv";
        c.src = R"(
struct HR { short s; __half h; };
__device__ __half twice(__half v, float w) { return __half2float(v) * w; }
extern "C" __global__ void halfconv(__half* ho, float* fo, int* io, HR* rec, const __half* x, const float* g, __half k, int n) {
  __shared__ __half sh[64];
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  __half a = x[i];
  ho[4 * i] = a;
  float fa = __half2float(a);
  fo[i] = fa != fa ? 0.0f : fa;
  ho[4 * i + 1] = __float2half(g[i]);
  float fs = fa;
  if (!(fabsf(fs) <= 60000.0f)) fs = 1.5f;
  __half s = fs;
  __half t = x[(i * 7919 + 13) % n];
  float ft = __half2float(t);
  if (!(fabsf(ft) <= 60000.0f) || ft == 0.0f) ft = -0.75f;
  t = ft;
  __half c = s;
  c += t; c *= 0.75f; c -= 1; c /= t; ++c; c--;
  ho[4 * i + 2] = c;
  sh[threadIdx.x] = twice(s, 0.5f);
  __syncthreads();
  __half nb = sh[(threadIdx.x + 1) & 63];
  ho[4 * i + 3] = -nb + s * k;
  io[i] = (int)s + (s < t) * 100000 + (int)(s > __float2half(0.0f)) * 1000000 + (c == c ? 0 : 7);
  HR r = rec[i];
  r.h = r.h + s;
  r.s = (short)(r.h > __float2half(0.0f)) + r.s;
  rec[i] = r;
})";
        const int n = 65536;
        c.block = {64, 1, 1};
        c.grid = {(uint32_t)(n / 64), 1, 1};
        std::vector<uint16_t> all(n);
        for (int i = 0; i < n; ++i) all[(size_t)i] = (uint16_t)i;
        // floats to narrow: exact ties between neighbouring halves (round to even), random
        // bit patterns (NaN, infinities, overflow, float subnormals) and values in the half
        // subnormal range
        std::vector<uint32_t> gf(n);
        std::mt19937 r2(5);
        for (int i = 0; i < n; ++i) {
            const uint16_t hbits = (uint16_t)i;
            if (i % 3 == 0 && (hbits & 0x7c00u) != 0x7c00u && (hbits & 0x7fffu) != 0x7bffu) {
                const float lo = vgre::xla::f16_to_f32(hbits), hi = vgre::xla::f16_to_f32((uint16_t)(hbits + 1));
                const float mid = (float)(((double)lo + (double)hi) / 2.0);   // exact in float
                std::memcpy(&gf[(size_t)i], &mid, 4);
            } else if (i % 3 == 1) {
                gf[(size_t)i] = r2();
            } else {
                const float v = std::ldexp((float)(r2() % 4096) - 2048.0f, -36);
                std::memcpy(&gf[(size_t)i], &v, 4);
            }
        }
        std::vector<uint32_t> recs(n);   // { short s; finite __half h }
        for (auto& w : recs) {
            uint32_t h = r2() & 0xffffu;
            if ((h & 0x7c00u) == 0x7c00u) h &= 0xbfffu;
            w = (r2() & 0xffffu) | (h << 16);
        }
        c.bufs = {std::vector<uint32_t>(2 * n, 0), std::vector<uint32_t>(n, 0), std::vector<uint32_t>(n, 0), recs,
                  packHalves(all), gf};
        c.isFloat = {false, false, false, false, false, false};
        c.scalars = {scalar((uint16_t)0x3d00u), scalar(n)};   // k = 1.25
        c.order = {0, 1, 2, 3, 4, 5, -1, -2};
        c.halfNan = {true};   // the copies of NaN bit patterns
        g_cases.push_back(c);
    }
    {   // two pointers into one allocation (the output follows the input in one buffer)
        Case c;
        c.name = "alias";
        c.src = "extern \"C\" __global__ void alias(const int* in, int* out, int n) {"
                " int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) out[i] = in[i] * 2 + in[n - 1 - i]; }";
        const int n = 3000;
        std::vector<uint32_t> buf = ints(2 * n, rng, -1000, 1000);
        c.block = {64, 1, 1};
        c.grid = {(uint32_t)((n + 63) / 64), 1, 1};
        c.bufs = {buf};
        c.isFloat = {false};
        c.scalars = {scalar(n)};
        c.order = {0, 0, -1};
        c.wordOffset = {0, (size_t)n, 0};
        g_cases.push_back(c);
    }
}

int main() {
    buildCases();
    std::string dev;
    const bool device = fe::MetalKernel::deviceAvailable(&dev);
    std::printf("Metal device: %s\n", device ? dev.c_str() : ("none (" + dev + ")").c_str());

    for (Case& c : g_cases) runCase(c, device);

    // Kernels outside the subset are rejected, with the reason.
    struct Out { const char* src; const char* why; };
    const Out outside[] = {
        {"extern \"C\" __global__ void d(double* o) { o[threadIdx.x] = 1.0; }", "double"},
        {"extern \"C\" __global__ void d(float* o) { o[threadIdx.x] *= 0.5; }", "double literal"},
        {"extern \"C\" __global__ void d(unsigned* o) { o[threadIdx.x] = __match_any_sync(0xffffffffu, o[threadIdx.x]); }",
         "warp intrinsic"},
        {"extern \"C\" __global__ void d(long long* o) { o[threadIdx.x] = __shfl_down_sync(0xffffffffu, o[threadIdx.x], 1); }",
         "not a 32-bit int or float"},
        {"extern \"C\" __global__ void d(int* o) { printf(\"%d\\n\", o[0]); }", "printf"},
        {"__device__ int f(int x) { return x ? f(x - 1) + 1 : 0; }\n"
         "extern \"C\" __global__ void d(int* o) { o[0] = f(o[0]); }", "recursion"},
        {"__device__ void h(int* o) { __shared__ int s[4]; s[0] = 1; o[0] = s[0]; }\n"
         "extern \"C\" __global__ void d(int* o) { h(o); }", "__shared__ in a __device__ helper"},
        {"extern \"C\" __global__ void d(unsigned long long* o) { atomicAdd(o, 1ull); }", "64-bit atomics"},
    };
    for (const Out& o : outside) {
        std::string msl, err;
        const bool ok = fe::MetalKernel::translate(o.src, "d", msl, err);
        CHECK(!ok && err.find(o.why) != std::string::npos, std::string("rejects ") + o.why + ": " + err);
    }

    if (!device) {
#if defined(__APPLE__)
        std::printf("SKIP: no Metal device (%s); translation checks: %s\n", dev.c_str(), g_fail ? "FAILED" : "passed");
        return g_fail ? 1 : 77;
#else
        std::printf("translation checks only (no Metal on this platform): %s\n", g_fail ? "FAILED" : "passed");
        return g_fail ? 1 : 0;
#endif
    }

    {   // declined launches leave memory untouched
        std::string err;
        auto k = fe::MetalKernel::compileSource(
            "extern \"C\" __global__ void w(int* o) { o[threadIdx.x] = 7; }", "w", err);
        CHECK(k != nullptr, "compile w: " + err);
        if (k) {
            std::vector<int> mem(2048, -1), stray(4, -1);
            Arena arena;
            arena.add(mem.data(), mem.size() * 4);
            void* p = stray.data();
            void* args[] = {&p};
            std::string why;
            CHECK(!k->launch({1, 1, 1}, {4, 1, 1}, args, 1, 0, arena.resolver(), &why), "unknown pointer declined");
            CHECK(stray[0] == -1, "declined launch leaves memory untouched");
            p = mem.data();
            CHECK(!k->launch({1, 1, 1}, {2048, 1, 1}, args, 1, 0, arena.resolver(), &why), "2048-thread block declined: " + why);
            CHECK(mem[0] == -1, "declined block leaves memory untouched");
            CHECK(k->launch({1, 1, 1}, {64, 1, 1}, args, 1, 0, arena.resolver(), &why), "launch: " + why);
            CHECK(mem[0] == 7 && mem[63] == 7 && mem[64] == -1, "w writes the block's 64 entries");
        }
    }

    {   // the engine route: VGRE_EXEC_BACKEND=metal
        setEnv("VGRE_EXEC_BACKEND", "metal");
        CHECK(vgre_init() == VGRE_SUCCESS, "vgre_init");
        const char* src = "extern \"C\" __global__ void mt_scale(float* y, const float* x, float s, int n) {"
                          " int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) y[i] = x[i] * s; }";
        uint64_t kid = 0;
        CHECK(vgre_register_kernel("mt_scale", src, &kid) == VGRE_SUCCESS, "register");
        auto& eng = vgre::core::RuntimeEngine::instance();
        CHECK(eng.backendKernelTierByName("mt_scale") == 5, "the kernel is on the Metal tier");
        const int n = 1000;
        void *dx = nullptr, *dy = nullptr;
        CHECK(vgre_malloc(&dx, n * 4) == VGRE_SUCCESS && vgre_malloc(&dy, n * 4) == VGRE_SUCCESS, "malloc");
        if (dx && dy) {
            std::vector<float> hx(n), hy(n, -1.0f);
            for (int i = 0; i < n; ++i) hx[i] = (float)i;
            vgre_memcpy(dx, hx.data(), n * 4, VGRE_MEMCPY_HOST_TO_DEVICE);
            vgre_memcpy(dy, hy.data(), n * 4, VGRE_MEMCPY_HOST_TO_DEVICE);
            float s = 0.5f;
            int nn = n;
            void* args[] = {&dy, &dx, &s, &nn};
            uint32_t grid[3] = {(n + 127) / 128, 1, 1}, block[3] = {128, 1, 1};
            CHECK(vgre_launch_kernel(kid, grid, block, args, 4, 0, 0) == VGRE_SUCCESS, "launch");
            vgre_synchronize();
            vgre_memcpy(hy.data(), dy, n * 4, VGRE_MEMCPY_DEVICE_TO_HOST);
            bool ok = true;
            for (int i = 0; i < n; ++i) ok &= hy[i] == 0.5f * (float)i;
            CHECK(ok, "engine launch on the Metal GPU computes y = 0.5 x");
            CHECK(eng.backendKernelGpuLaunchesByName("mt_scale") >= 1, "the launch ran on the GPU");
            vgre_free(dx);
            vgre_free(dy);
        }
        vgre_shutdown();
        setEnv("VGRE_EXEC_BACKEND", nullptr);
    }

    uint64_t bufs = 0, launches = 0;
    fe::MetalKernel::stats(bufs, launches);
    std::printf("Metal launches: %llu, buffers: %llu\n", (unsigned long long)launches, (unsigned long long)bufs);
    if (g_fail) { std::printf("%d failure(s)\n", g_fail); return 1; }
    std::printf("PASS\n");
    return 0;
}
