// The Vulkan compute tier, differentially against the compiled CPU tier.
//
// Each kernel is lowered to SPIR-V in-tree and run on whatever Vulkan device is
// present (a GPU, or Mesa's lavapipe on CPU-only machines); the same kernel
// runs on the compiled tier, and the outputs are compared — integers exactly,
// floats within Vulkan's documented precision. Also checks the launches the
// GPU tier must DECLINE without touching memory (aliased or unknown pointers,
// over-limit block shapes), multi-dispatch grids beyond maxComputeWorkGroupCount
// and the engine route (VGRE_EXEC_BACKEND=vulkan). Skips (77) with no device.
#undef NDEBUG
#include "vgre/api/vgre_c_api.h"
#include "vgre/compiler/frontend/compiled_kernel.h"
#include "vgre/compiler/frontend/vulkan_kernel.h"
#include "vgre/compiler/frontend/spirv_codegen.h"
#include "vgre/compiler/frontend/parser.h"
#include "vgre/common/device_printf.h"
#include "vgre/core/runtime_engine.h"
#include "vgre/core/texture_manager.h"
#include "vgre/xla/half.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace fe = vgre::compiler::frontend;

static int g_fail = 0;
#define CHECK(c, m) do { if (!(c)) { std::printf("FAIL: %s (line %d)\n", std::string(m).c_str(), __LINE__); ++g_fail; } } while (0)

// Host arrays the resolver knows about (the engine uses VGRE allocations).
struct Arena {
    std::vector<std::pair<const uint8_t*, size_t>> ranges;
    void add(const void* p, size_t n) { ranges.push_back({(const uint8_t*)p, n}); }
    fe::VulkanKernel::RangeResolver resolver() {
        return [this](const void* p, const void*& base, size_t& bytes) {
            for (auto& r : ranges)
                if ((const uint8_t*)p >= r.first && (const uint8_t*)p < r.first + r.second) {
                    base = r.first; bytes = r.second; return true;
                }
            return false;
        };
    }
};

enum class Cmp { Exact, Tight, Loose, Half, Abs };

static float g_absTol = 0.0f;   // Cmp::Abs: an absolute bound (set by the case)
static bool close(float g, float c, Cmp m) {
    if (std::isnan(g) || std::isnan(c)) return std::isnan(g) && std::isnan(c);
    if (g == c) return true;   // also equal infinities
    if (m == Cmp::Exact) return false;
    if (m == Cmp::Abs) return std::fabs(g - c) <= g_absTol;
    // Half: one fp16 ulp (2^-10 relative), for values rounded to half after a
    // float function whose last float bit may differ between the tiers
    const float tol = m == Cmp::Tight ? 2e-6f : m == Cmp::Loose ? 2e-4f : 1.0e-3f;
    return std::fabs(g - c) <= tol * (1.0f + std::fabs(c));
}

// Run `name` from `src` on both tiers. Buffers: `bufs` (float or int as raw
// 4-byte words), scalars appended via `scalars` (pointers to values).
struct Case {
    std::string src, name;
    fe::Extent grid, block;
    std::vector<std::vector<uint32_t>> bufs;   // initial contents
    std::vector<bool> isFloat;                 // per buffer
    std::vector<int> order;                    // parameter order: >=0 buffer index, <0 → scalar -(k+1)
    std::vector<std::vector<uint8_t>> scalars;
    Cmp cmp = Cmp::Exact;
    // The GPU tier may decline the kernel only for a missing device feature named here.
    std::vector<std::string> mayDecline;
};

// Compiled kernels by source and name: the texture tests run one kernel over many
// textures, and compiling its (large) shader once keeps the test fast on slow drivers.
struct KernelCache {
    std::map<std::string, std::shared_ptr<fe::VulkanKernel>> gpu;
    std::map<std::string, std::shared_ptr<fe::CompiledKernel>> cpu;
    std::map<std::string, std::string> gpuErr;
};
static KernelCache& kernelCache() { static KernelCache k; return k; }

static void runCase(Case& c) {
    std::string err;
    const std::string key = c.name + "\n" + c.src;
    KernelCache& kc = kernelCache();
    if (!kc.gpu.count(key)) {
        std::string e;
        kc.gpu[key] = fe::VulkanKernel::compileSource(c.src, c.name, e);
        kc.gpuErr[key] = e;
    }
    std::shared_ptr<fe::VulkanKernel> gk = kc.gpu[key];
    err = kc.gpuErr[key];
    if (!gk)
        for (const std::string& why : c.mayDecline)
            if (err.find(why) != std::string::npos) {
                std::printf("%-12s declined on this device: %s\n", c.name.c_str(), err.c_str());
                return;
            }
    CHECK(gk != nullptr, c.name + ": GPU tier accepts the kernel: " + err);
    if (!kc.cpu.count(key)) kc.cpu[key] = fe::CompiledKernel::compileSource(c.src, c.name, err);
    std::shared_ptr<fe::CompiledKernel> ck = kc.cpu[key];
    CHECK(ck != nullptr, c.name + ": compiled tier: " + err);
    if (!gk || !ck) return;
    std::vector<std::vector<uint32_t>> g = c.bufs, h = c.bufs;
    Arena arena;
    for (auto& b : g) arena.add(b.data(), b.size() * 4);
    std::vector<void*> gp(g.size()), hp(h.size());
    for (size_t i = 0; i < g.size(); ++i) { gp[i] = g[i].data(); hp[i] = h[i].data(); }
    std::vector<void*> gargs, hargs;
    for (int o : c.order) {
        if (o >= 0) { gargs.push_back(&gp[(size_t)o]); hargs.push_back(&hp[(size_t)o]); }
        else { gargs.push_back(c.scalars[(size_t)(-o - 1)].data()); hargs.push_back(c.scalars[(size_t)(-o - 1)].data()); }
    }
    std::string why;
    const bool ran = gk->launch(c.grid, c.block, gargs.data(), (int)gargs.size(), arena.resolver(), &why);
    CHECK(ran, c.name + ": GPU launch: " + why);
    CHECK(ck->launch(c.grid, c.block, hargs.data(), (int)hargs.size()), c.name + ": CPU launch");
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
            } else {
                ok = g[b][i] == h[b][i];
                if (!ok && bad < 3) std::printf("  %s buf%zu[%zu]: gpu=%d cpu=%d\n", c.name.c_str(), b, i, (int)g[b][i], (int)h[b][i]);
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
// Set (or, with nullptr, remove) an environment variable on every platform.
static void setEnv(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    if (value) setenv(name, value, 1); else unsetenv(name);
#endif
}
static std::vector<uint32_t> floats(size_t n, std::mt19937& rng, float lo, float hi) {
    std::uniform_real_distribution<float> U(lo, hi);
    std::vector<uint32_t> v(n);
    for (auto& w : v) { float f = U(rng); std::memcpy(&w, &f, 4); }
    return v;
}
// 64-bit values as pairs of 32-bit words (little-endian, as the buffers hold them).
static std::vector<uint32_t> words64(const std::vector<uint64_t>& v) {
    std::vector<uint32_t> w(v.size() * 2);
    std::memcpy(w.data(), v.data(), v.size() * 8);
    return w;
}
static std::vector<uint32_t> ints(size_t n, std::mt19937& rng, int lo, int hi) {
    std::uniform_int_distribution<int> U(lo, hi);
    std::vector<uint32_t> v(n);
    for (auto& w : v) w = (uint32_t)U(rng);
    return v;
}

int main() {
    // MoltenVK: report shader-conversion / pipeline errors (they explain a failed launch);
    // set before the first Vulkan call, which reads it
    // (errors and warnings only: info-level logging of every shader conversion overflows
    // the CI log, which then loses the test's own summary)
    if (!std::getenv("MVK_CONFIG_LOG_LEVEL")) setEnv("MVK_CONFIG_LOG_LEVEL", "2");
    std::string dev;
    if (!fe::VulkanKernel::deviceAvailable(&dev)) {
        std::printf("SKIP: no Vulkan device (%s)\n", dev.c_str());
        return 77;
    }
    std::printf("Vulkan device: %s\n", dev.c_str());

    std::mt19937 rng(5);

    {   // saxpy over a grid larger than one dispatch can hold on most devices
        Case c;
        c.name = "saxpy";
        c.src = "extern \"C\" __global__ void saxpy(float a, const float* x, float* y, int n) {"
                " int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) y[i] = a * x[i] + y[i]; }";
        const int n = (1 << 22) + 77;
        c.block = {64, 1, 1};
        c.grid = {(uint32_t)((n + 63) / 64), 1, 1};
        c.bufs = {floats(n, rng, -1, 1), floats(n, rng, -1, 1)};
        c.isFloat = {true, true};
        c.scalars = {scalar(1.75f), scalar(n)};
        c.order = {-1, 0, 1, -2};
        c.cmp = Cmp::Tight;
        runCase(c);
    }
    {   // integer control flow: loops, break/continue, do-while, ternary, short-circuit, unsigned
        Case c;
        c.name = "control";
        c.src = R"(
__device__ int clampi(int v, int lo, int hi) { if (v < lo) return lo; if (v > hi) return hi; return v; }
extern "C" __global__ void control(int* out, const int* in, int n, unsigned m) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  int acc = 0;
  for (int k = 0; k < 10; ++k) { if (k == 3) continue; if (in[i] > 100 && k > 7) break; acc += in[i] * k; }
  int j = 0; while (j < 4) { acc ^= j << 2; j++; }
  do { acc -= 7; } while (acc > 1000);
  unsigned u = (unsigned)acc % m;
  acc = (i & 1) ? (int)(u >> 1) : acc >> 2;
  acc += (in[i] < -50 || in[i] > 50) + !acc * 3 + clampi(in[i], -20, 20);
  acc -= (in[i] / 7) + (in[i] % 5);
  out[i] = acc;
})";
        const int n = 5000;
        c.block = {128, 1, 1};
        c.grid = {(uint32_t)((n + 127) / 128), 1, 1};
        c.bufs = {std::vector<uint32_t>(n, 0), ints(n, rng, -300, 300)};
        c.isFloat = {false, false};
        c.scalars = {scalar(n), scalar(13u)};
        c.order = {0, 1, -1, -2};
        runCase(c);
    }
    {   // bit reinterpretation: __float_as_uint/__uint_as_float/__float_as_int/__int_as_float
        // (here a round-to-nearest-even bf16 rounding with NaN kept quiet)
        Case c;
        c.name = "bits";
        c.src = R"(
__device__ float bf16r(float v) {
  unsigned int x = __float_as_uint(v);
  if (((x >> 23) & 255u) == 255u && (x & 8388607u) != 0u) return __uint_as_float((x & ~65535u) | 4194304u);
  x = x + 32767u + ((x >> 16) & 1u);
  return __uint_as_float(x & ~65535u);
}
extern "C" __global__ void bits(float* o, int* sb, const float* a, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
  o[i] = bf16r(a[i]);
  int b = __float_as_int(a[i]);
  sb[i] = (b >> 31) + __float_as_int(__int_as_float(b & ~255));
})";
        const int n = 4096;
        c.block = {64, 1, 1};
        c.grid = {(uint32_t)((n + 63) / 64), 1, 1};
        std::vector<uint32_t> in = floats(n, rng, -1000, 1000);
        in[0] = 0x7FC00001u; in[1] = 0x7FC12345u; in[2] = 0xFF800000u; in[3] = 0x00000001u; in[4] = 0x3F80FFFFu;
        c.bufs = {std::vector<uint32_t>(n, 0), std::vector<uint32_t>(n, 0), in};
        c.isFloat = {false, false, false};          // compare the bits exactly
        c.scalars = {scalar(n)};
        c.order = {0, 1, 2, -1};
        runCase(c);
    }
    {   // float atomicAdd / atomicExch on global memory (compare-and-swap on the bits):
        // contended histogram of small integers (exact in any order), the returned old
        // values, a shared-offset alias of the same allocation, and exchange
        Case c;
        c.name = "fatomic";
        c.src = R"(
extern "C" __global__ void fatomic(float* hist, float* olds, float* xs, const int* bin, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
  float before = atomicAdd(&hist[bin[i] & 15], (float)(bin[i] % 7) - 2.0f);
  olds[i] = before == floorf(before) ? 1.0f : 0.0f;    // every partial sum is an integer
  atomicAdd(hist + 16, 0.5f);
  float* tail = hist + 17;
  atomicAdd(tail, 1.0f);
  if (i == 0) xs[0] = atomicExch(&xs[1], 42.5f);
})";
        const int n = 20000;
        c.block = {128, 1, 1};
        c.grid = {(uint32_t)((n + 127) / 128), 1, 1};
        std::vector<uint32_t> xs(2);
        const float x0 = 0.0f, x1 = -3.25f;
        std::memcpy(&xs[0], &x0, 4); std::memcpy(&xs[1], &x1, 4);
        c.bufs = {std::vector<uint32_t>(18, 0), std::vector<uint32_t>(n, 0), xs, ints(n, rng, 0, 1000)};
        c.isFloat = {true, true, true, false};
        c.scalars = {scalar(n)};
        c.order = {0, 1, 2, 3, -1};
        runCase(c);                                  // exact: all sums are integers or halves
    }
    {   // float atomics on __shared__ memory: a per-block histogram (old values), a shared
        // scalar, an offset pointer into the shared array, an exchange — plus ordinary
        // shared float loads/stores, which share the same uint-bits storage
        Case c;
        c.name = "sfatomic";
        c.src = R"(
extern "C" __global__ void sfatomic(float* out, float* olds, const int* bin, int n) {
  __shared__ float h[10];
  __shared__ float tot;
  __shared__ float x;
  int t = threadIdx.x; int i = blockIdx.x * blockDim.x + t;
  if (t < 10) h[t] = 0.0f;
  if (t == 0) { tot = 0.0f; x = 1.0f; }
  __syncthreads();
  if (i < n) {
    float b = atomicAdd(&h[bin[i] & 7], (float)(bin[i] % 5) - 1.0f);
    olds[i] = b == floorf(b) ? 1.0f : 0.0f;
    atomicAdd(&tot, 0.5f);
    float* hp = h + 8;
    atomicAdd(hp + 1, 0.25f);
  }
  if (t == 5) atomicExch(&x, 7.5f + x);
  __syncthreads();
  if (t < 10) atomicAdd(&out[t], h[t] * 2.0f);
  if (t == 0) { atomicAdd(&out[10], tot); out[11 + blockIdx.x] = x; }
})";
        const int n = 20000;
        const int blocks = (n + 127) / 128;
        c.block = {128, 1, 1};
        c.grid = {(uint32_t)blocks, 1, 1};
        c.bufs = {std::vector<uint32_t>(11 + blocks, 0), std::vector<uint32_t>(n, 0), ints(n, rng, 0, 1000)};
        c.isFloat = {true, true, false};
        c.scalars = {scalar(n)};
        c.order = {0, 1, 2, -1};
        runCase(c);                                  // exact: every sum is a multiple of 0.25
    }
    {   // warp intrinsics as subgroup operations: shuffles (idx/up/down/xor, sub-warp
        // widths, divergent and out-of-range sources), ballot/any/all with partial
        // masks and divergent predicates, reductions (signed/unsigned, masked),
        // match_any/all, activemask, syncwarp, a legacy __shfl_down, and a
        // warp-reduce-then-shared block sum — on 1-D, 2-D and partial-warp blocks
        const char* src = R"(
extern "C" __global__ void warp(int* o, float* f, const int* a, const float* x, int n) {
  int t = threadIdx.x + blockDim.x * threadIdx.y;
  int nt = blockDim.x * blockDim.y;
  int i = blockIdx.x * nt + t;
  int lane = t & 31;
  int v = i < n ? a[i] : -1;
  float fv = i < n ? x[i] : 0.0f;
  int* r = o + 24 * i;
  r[0] = __shfl_sync(0xffffffffu, v, (lane * 7 + 3) & 31);
  r[1] = __shfl_up_sync(0xffffffffu, v, 3);
  r[2] = __shfl_down_sync(0xffffffffu, v, 5, 16);
  r[3] = __shfl_xor_sync(0xffffffffu, v, 6, 8) + 1000 * __shfl_xor_sync(0xffffffffu, v, 13, 4);
  r[4] = __shfl_sync(0xffffffffu, v, 40);
  r[5] = (int)__ballot_sync(0xffffffffu, v > 500);
  r[6] = (int)__ballot_sync(0x0f0f0f0fu, (v & 1) == 0);
  r[7] = __any_sync(0xffffffffu, v > 990);
  r[8] = __all_sync(0x000000ffu, v >= 0);
  r[9] = __reduce_add_sync(0xffffffffu, v);
  r[10] = __reduce_min_sync(0xffffffffu, v - 500);
  r[11] = (int)__reduce_max_sync(0xffff0000u, (unsigned)v);
  r[12] = __reduce_and_sync(0xffffffffu, v | 0x100);
  r[13] = __reduce_or_sync(0x0000ffffu, v);
  r[14] = __reduce_xor_sync(0xffffffffu, v);
  r[15] = (int)__match_any_sync(0xffffffffu, v & 3);
  int pred = -1;
  r[16] = (int)__match_all_sync(0xffffffffu, lane < 64 ? 7 : v, &pred);
  r[17] = pred;
  r[18] = (int)__activemask();
  if (lane < 16) {
    r[19] = __shfl_sync(0x0000ffffu, v, (lane + 1) & 15);
    r[20] = (int)__ballot_sync(0x0000ffffu, v > 300);
  } else {
    r[19] = __shfl_xor_sync(0xffff0000u, v, 1);
    r[20] = __reduce_add_sync(0xffff0000u, v);
  }
  __syncwarp();
  r[21] = __shfl_down(v, 1);
  float s = fv;
  for (int d = 16; d > 0; d >>= 1) s += __shfl_down_sync(0xffffffffu, s, d);
  r[22] = lane == 0 ? (int)(s * 8.0f) : 0;
  r[23] = __shfl_xor_sync(0xffffffffu, (int)(fv * 64.0f), 31);
  __shared__ float part[32];
  if (lane == 0) part[t >> 5] = s;
  __syncthreads();
  if (t == 0) {
    float tot = 0.0f;
    for (int w = 0; w < (nt + 31) / 32; ++w) tot += part[w];
    f[blockIdx.x] = tot;
  }
})";
        std::string err;
        auto gk = fe::VulkanKernel::compileSource(src, "warp", err);
        if (!gk) {
            // Only a device without 32-wide subgroups may decline, and it must say why.
            CHECK(err.find("32-wide subgroups") != std::string::npos, "warp: declined for the wrong reason: " + err);
            std::printf("warp         declined on this device: %s\n", err.c_str());
        } else {
            const fe::Extent shapes[] = {{128, 1, 1}, {16, 8, 1}, {48, 1, 1}, {32, 3, 1}};
            for (const fe::Extent& b : shapes) {
                Case c;
                c.name = "warp";
                c.src = src;
                const int nt = (int)(b.x * b.y);
                const int blocks = 5;
                const int n = blocks * nt - 7;        // the last threads read no input
                c.block = b;
                c.grid = {(uint32_t)blocks, 1, 1};
                // values in 0..999 with repeats, so match_any finds groups
                c.bufs = {std::vector<uint32_t>((size_t)24 * blocks * nt, 0), std::vector<uint32_t>(blocks, 0),
                          ints((size_t)blocks * nt, rng, 0, 999), floats((size_t)blocks * nt, rng, -4.0f, 4.0f)};
                // floats on a 1/64 grid: warp sums are exact in any order
                for (auto& w : c.bufs[3]) { float q; std::memcpy(&q, &w, 4); q = std::round(q * 64.0f) / 64.0f; std::memcpy(&w, &q, 4); }
                c.isFloat = {false, true, false, true};
                c.scalars = {scalar(n)};
                c.order = {0, 1, 2, 3, -1};
                std::printf("  block %ux%u: ", b.x, b.y);
                runCase(c);
            }
        }
    }
    {   // warp intrinsics emulated through shared memory — what a device without 32-wide
        // subgroups runs (lavapipe's are 8 wide), forced here with
        // VGRE_VULKAN_WARP_EMULATION on devices that have them. The kernel keeps every
        // warp intrinsic in block-uniform control flow (including inside a helper, a
        // uniform loop and a branch on blockIdx); 64-bit values are exchanged as two words.
        const char* src = R"(
__device__ float warpSum(float s) {
  for (int d = 16; d > 0; d >>= 1) s += __shfl_down_sync(0xffffffffu, s, d);
  return s;
}
extern "C" __global__ void warpemu(int* o, float* f, long long* w, const int* a, const float* x, int n) {
  int t = threadIdx.x + blockDim.x * threadIdx.y;
  int nt = blockDim.x * blockDim.y;
  int i = blockIdx.x * nt + t;
  int lane = t & 31;
  int v = i < n ? a[i] : -1;
  float fv = i < n ? x[i] : 0.0f;
  int* r = o + 20 * i;
  r[0] = __shfl_sync(0xffffffffu, v, (lane * 7 + 3) & 31);
  r[1] = __shfl_up_sync(0xffffffffu, v, 3);
  r[2] = __shfl_down_sync(0xffffffffu, v, 5, 16);
  r[3] = __shfl_xor_sync(0xffffffffu, v, 6, 8) + 1000 * __shfl_xor_sync(0xffffffffu, v, 13, 4);
  r[4] = __shfl_sync(0xffffffffu, v, 40);
  r[5] = (int)__ballot_sync(0xffffffffu, v > 500);
  r[6] = (int)__ballot_sync(0x0f0f0f0fu, (v & 1) == 0);
  r[7] = __any_sync(0xffffffffu, v > 990);
  r[8] = __all_sync(0x000000ffu, v >= 0);
  r[9] = __reduce_add_sync(0xffffffffu, v);
  r[10] = __reduce_min_sync(0xffffffffu, v - 500);
  r[11] = (int)__reduce_max_sync(0xffff0000u, (unsigned)v);
  r[12] = __reduce_and_sync(0xffffffffu, v | 0x100);
  r[13] = __reduce_or_sync(0x0000ffffu, v);
  r[14] = __reduce_xor_sync(0xffffffffu, v);
  r[15] = (int)__match_any_sync(0xffffffffu, v & 3);
  int pred = -1;
  r[16] = (int)__match_all_sync(0xffffffffu, lane < 64 ? 7 : v, &pred);
  r[17] = pred;
  r[18] = (int)__activemask();
  if (blockIdx.x == 1) r[19] = __shfl_xor_sync(0xffffffffu, v, 1); else r[19] = __shfl_up_sync(0xffffffffu, v, 1);
  __syncwarp();
  float s = warpSum(fv);
  if (lane == 0) f[2 * blockIdx.x * ((nt + 31) / 32) + 2 * (t >> 5)] = s;
  f[2 * blockIdx.x * ((nt + 31) / 32) + 2 * (t >> 5) + 1] = __shfl_sync(0xffffffffu, fv, 2);
  long long big = ((long long)v << 33) - v;
  w[2 * i] = __shfl_xor_sync(0xffffffffu, big, 3);
  w[2 * i + 1] = (long long)__match_any_sync(0xffffffffu, big & ~1LL);
})";
        const bool hadEnv = std::getenv("VGRE_VULKAN_WARP_EMULATION") != nullptr;
        if (!hadEnv) setEnv("VGRE_VULKAN_WARP_EMULATION", "1");
        const fe::Extent shapes[] = {{128, 1, 1}, {16, 8, 1}, {48, 1, 1}, {32, 3, 1}};
        for (const fe::Extent& b : shapes) {
            Case c;
            c.name = "warpemu";
            c.src = src;
            const int nt = (int)(b.x * b.y);
            const int warps = (nt + 31) / 32;
            const int blocks = 4;
            const int n = blocks * nt - 7;
            c.block = b;
            c.grid = {(uint32_t)blocks, 1, 1};
            c.bufs = {std::vector<uint32_t>((size_t)20 * blocks * nt, 0),
                      std::vector<uint32_t>((size_t)2 * blocks * warps, 0),
                      std::vector<uint32_t>((size_t)4 * blocks * nt, 0),
                      ints((size_t)blocks * nt, rng, 0, 999), floats((size_t)blocks * nt, rng, -4.0f, 4.0f)};
            for (auto& q : c.bufs[4]) { float y; std::memcpy(&y, &q, 4); y = std::round(y * 64.0f) / 64.0f; std::memcpy(&q, &y, 4); }
            c.isFloat = {false, true, false, false, true};
            c.scalars = {scalar(n)};
            c.order = {0, 1, 2, 3, 4, -1};
            c.mayDecline = {};
            std::printf("  block %ux%u: ", b.x, b.y);
            runCase(c);
        }
        // Lane-divergent warp intrinsics: the kernel is emitted predicated (every call
        // reached by the whole block, inactive lanes taking no part) — after a per-thread
        // return, in per-lane branches (nested, with else), in loops whose trip count
        // differs per lane (with break and continue), in a do-while, as an if condition,
        // and with __syncthreads between divergent sections.
        const char* dsrc = R"(
extern "C" __global__ void warpdiv(int* o, const int* a, int n) {
  __shared__ int tile[256];
  int t = threadIdx.x + blockDim.x * threadIdx.y;
  int nt = blockDim.x * blockDim.y;
  int i = blockIdx.x * nt + t;
  int lane = t & 31;
  int v = i < n ? a[i] : -1;
  tile[t] = v;
  __syncthreads();
  int* r = o + 12 * (blockIdx.x * nt + t);
  if (lane < 16) r[0] = __shfl_sync(0x0000ffffu, v, (lane * 3) & 15);
  else r[0] = (int)__match_any_sync(0xffff0000u, v & 3);
  if (lane % 3 == 0) r[1] = __reduce_add_sync(0x49249249u, v);
  if (lane < 24) {
    if (lane & 1) r[2] = (int)__ballot_sync(0x00aaaaaau, v > 400);
    else r[2] = __shfl_xor_sync(0x00555555u, v, 2);
  }
  // every call's mask is exactly the lanes making it (as CUDA requires)
  int acc = v;
  unsigned m = 0xffffffffu;
  for (int k = 0; k < 4; ++k) {
    m = __ballot_sync(m, k <= (lane & 3));
    if (k > (lane & 3)) break;
    unsigned mc = __ballot_sync(m, !((lane & 4) && k == 1));
    if ((lane & 4) && k == 1) continue;
    acc += __shfl_xor_sync(mc, acc, 8) * (k + 1);   // lane^8 keeps lane&7: same set
    if (lane & 16) {
      acc ^= (int)__ballot_sync(mc & 0xffff0000u, acc & 1);
      if (k == 2) continue;
      if (k == 3) break;
    }
    acc += 1;
  }
  r[3] = acc;
  int j = 0, w = v;
  unsigned wm = __ballot_sync(0xffffffffu, w > 100);
  while (w > 100 && j < 6) {
    w = __reduce_min_sync(wm, w) + (w >> 1);
    ++j;
    wm = __ballot_sync(wm, w > 100 && j < 6);
  }
  r[4] = w; r[5] = j;
  int d = 0;
  unsigned dm = 0xffffffffu;
  do {
    d += __any_sync(dm, (v >> d) & 1) ? 1 : 2;
    dm = __ballot_sync(dm, d < (lane & 7));
  } while (d < (lane & 7));
  r[6] = d;
  if (__all_sync(0xffffffffu, v >= 0)) r[7] = 1; else r[7] = 2;
  __syncthreads();
  r[8] = tile[(t + 5) % nt];
  if (i >= n) return;
  // the mask may name exited lanes (only the lanes still running must take part)
  r[9] = __shfl_sync(0xffffffffu, v, (lane + 1) % 3);
  r[10] = (int)__ballot_sync(0xffffffffu, v & 1);
  r[11] = __reduce_max_sync(0xffffffffu, v);
})";
        // Twice: with warp emulation forced, then with the device's own subgroups where
        // they are 32 wide (a different source string, so the kernel cache misses).
        const std::string dsrcNative = std::string("// device subgroups\n") + dsrc;
        for (int pass = 0; pass < 2; ++pass)
        for (const fe::Extent& b : {fe::Extent{128, 1, 1}, fe::Extent{48, 1, 1}, fe::Extent{32, 3, 1}}) {
            if (pass == 1 && !hadEnv) setEnv("VGRE_VULKAN_WARP_EMULATION", nullptr);
            Case c;
            c.name = "warpdiv";
            c.src = pass ? dsrcNative : std::string(dsrc);
            const int nt = (int)(b.x * b.y);
            const int blocks = 3;
            const int n = blocks * nt - 13;   // the last warp's lanes past n return early
            c.block = b;
            c.grid = {(uint32_t)blocks, 1, 1};
            c.bufs = {std::vector<uint32_t>((size_t)12 * blocks * nt, 0), ints((size_t)blocks * nt, rng, 0, 999)};
            c.isFloat = {false, false};
            c.scalars = {scalar(n)};
            c.order = {0, 1, -1};
            std::printf("  block %ux%u%s: ", b.x, b.y, pass ? " (device subgroups)" : "");
            runCase(c);
        }
        // Warp calls where only some lanes evaluate them, in divergent code (after a
        // per-thread return): on the right of && and ||, in the branches of ?:, and in
        // switch sections (break, fall-through, default, continue to an enclosing loop);
        // a top-level break / continue / return that only the active lanes take; and a
        // __device__ helper with warp calls called where lanes have diverged (inlined).
        const char* d2src = R"(
__device__ int helperSum(unsigned m, int x) {
  int s = __reduce_add_sync(m, x);
  unsigned m2 = __ballot_sync(m, !(x & 1));
  if (x & 1) return s + 1;
  s += __reduce_max_sync(m2, x);
  return s * 2;
}
extern "C" __global__ void warpdiv2(int* o, const int* a, int n) {
  int t = threadIdx.x + blockDim.x * threadIdx.y;
  int nt = blockDim.x * blockDim.y;
  int i = blockIdx.x * nt + t;
  if (i >= n) return;
  int lane = t & 31;
  int v = a[i];
  int* r = o + 10 * i;
  unsigned mA = __ballot_sync(0xffffffffu, (lane & 3) != 0);
  r[0] = ((lane & 3) != 0 && __any_sync(mA, v > 500)) ? 1 : 0;
  unsigned mO = __ballot_sync(0xffffffffu, lane >= 10);
  r[1] = (lane < 10 || __all_sync(mO, v > 200)) ? 3 : 4;
  unsigned mOdd = __ballot_sync(0xffffffffu, lane & 1), mEven = __ballot_sync(0xffffffffu, !(lane & 1));
  r[2] = (lane & 1) ? __shfl_xor_sync(mOdd, v, 2) : __reduce_add_sync(mEven, v);
  unsigned m0 = __ballot_sync(0xffffffffu, (lane & 3) == 0);
  unsigned m12 = __ballot_sync(0xffffffffu, (lane & 3) == 1 || (lane & 3) == 2);
  unsigned m3 = __ballot_sync(0xffffffffu, (lane & 3) == 3);
  int sw = 0;
  switch (lane & 3) {
    case 0: sw = __reduce_max_sync(m0, v); break;
    case 1: sw = 5;
    case 2: sw += __shfl_sync(m12, v, (lane + 4) & 31); break;
    default: sw = (int)__ballot_sync(m3, v & 1);
  }
  r[3] = sw;
  int sc = 0;
  for (int k = 0; k < 3; ++k) {
    unsigned mk = __ballot_sync(0xffffffffu, (lane + k) % 3 == 0);
    switch ((lane + k) % 3) {
      case 0: sc += (int)(__ballot_sync(mk, v > k * 300) & 255u); continue;
      case 1: sc += 7; break;
      default: sc -= 1;
    }
    sc *= 2;
  }
  r[4] = sc;
  r[5] = (v & 1) && (lane & 2) ? 9 : 8;
  // a `continue` in some lanes, then a warp call and `break` in the others: the lanes
  // that continued must not leave the loop with them
  int ev = v;
  unsigned mL = __ballot_sync(0xffffffffu, 1);
  for (int k = 0; k < 3; ++k) {
    unsigned me = __ballot_sync(mL, !(lane & 1));
    mL = __ballot_sync(mL, lane & 1);
    if (lane & 1) { ev += k + 1; continue; }
    ev += __shfl_xor_sync(me, ev, 2);
    break;
  }
  r[6] = ev;
  // a __device__ helper with warp calls (and a per-lane early return) called from a
  // divergent branch and from the right of &&
  unsigned mh = __ballot_sync(0xffffffffu, lane & 2);
  r[8] = 0;
  int cnt = v;   // the argument is evaluated by the calling lanes only
  if (lane & 2) r[8] = helperSum(mh, cnt++);
  r[8] += cnt;
  unsigned mlt = __ballot_sync(0xffffffffu, lane < 20);
  r[9] = (lane < 20 && helperSum(mlt, v + lane) > 3000) ? 1 : 0;
  // a return taken by the lanes of a branch with a warp call: the others go on
  unsigned m4 = __ballot_sync(0xffffffffu, lane & 4);
  if (lane & 4) { r[7] = __reduce_add_sync(m4, v); return; }
  r[7] = -v;
})";
        const std::string d2srcNative = std::string("// device subgroups\n") + d2src;
        if (!hadEnv) setEnv("VGRE_VULKAN_WARP_EMULATION", "1");
        for (int pass = 0; pass < 2; ++pass)
        for (const fe::Extent& b : {fe::Extent{128, 1, 1}, fe::Extent{48, 1, 1}, fe::Extent{32, 3, 1}}) {
            if (pass == 1 && !hadEnv) setEnv("VGRE_VULKAN_WARP_EMULATION", nullptr);
            Case c;
            c.name = "warpdiv2";
            c.src = pass ? d2srcNative : std::string(d2src);
            const int nt = (int)(b.x * b.y);
            const int blocks = 3;
            const int n = blocks * nt - 13;
            c.block = b;
            c.grid = {(uint32_t)blocks, 1, 1};
            c.bufs = {std::vector<uint32_t>((size_t)10 * blocks * nt, 0), ints((size_t)blocks * nt, rng, 0, 999)};
            c.isFloat = {false, false};
            c.scalars = {scalar(n)};
            c.order = {0, 1, -1};
            std::printf("  warpdiv2 block %ux%u%s: ", b.x, b.y, pass ? " (device subgroups)" : "");
            runCase(c);
        }
        if (!hadEnv) setEnv("VGRE_VULKAN_WARP_EMULATION", nullptr);
    }
    {   // structs and CUDA vector types: float4/int2 buffers, a float* viewed as float4*
        // and back, a __shared__ float array viewed as float4, local struct copies,
        // make_*, ->, *p, &p[i].m, sizeof, and struct pointer locals stepped by whole
        // structs (the compiled tier is the reference; it has no __shared__ structs —
        // those are checked against host values in the next case)
        Case c;
        c.name = "structs";
        c.src = R"(
struct Particle { float px; float py; int id; float m; };
extern "C" __global__ void structs(float4* o4, const float* xs, Particle* ps, int2* o2, float* of, float* blk, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int t = threadIdx.x;
  __shared__ float tilef[256];
  __shared__ float accm[1];
  __shared__ int acci[1];
  float4* tile = (float4*)tilef;
  if (t == 0) { accm[0] = 0.0f; acci[0] = 0; }
  const float4* v4 = (const float4*)xs;
  if (i < n) tile[t] = v4[i]; else tile[t] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  __syncthreads();
  if (i < n) {
    float4 a = tile[t];
    float4 b = tile[(t + 1) & 63];
    float4 c;
    c.x = a.x + b.y; c.y = a.y * 2.0f; c.z = a.z - b.w; c.w = (float)t;
    o4[i] = c;
    Particle* p = ps + i;
    p->px = p->px + p->m * c.x;
    p->id = p->id * 3 + i;
    Particle q = *p;
    q.py = -q.py;
    ps[i].py = q.py + 1.0f;
    atomicAdd(&accm[0], 1.0f);
    atomicAdd(&acci[0], q.id & 7);
    o2[i] = make_int2(q.id, (int)(q.px * 4.0f));
    int2 sw = o2[i];
    int2 tmp = sw;
    sw.x = tmp.y; sw.y = tmp.x;
    float* f = (float*)(o4 + i);
    f[3] += 0.5f;
    const Particle* pp = ps;
    pp += i;
    float* mp = &ps[i].m;
    *mp = *mp * 0.5f;
    of[i] = pp->m + (float)sw.x + (float)(sizeof(Particle) * 1000 + sizeof(int2));
  }
  __syncthreads();
  if (t == 0) { blk[2 * blockIdx.x] = accm[0]; blk[2 * blockIdx.x + 1] = (float)acci[0]; }
})";
        const int n = 1000;
        const int blocks = (n + 63) / 64;
        c.block = {64, 1, 1};
        c.grid = {(uint32_t)blocks, 1, 1};
        std::vector<uint32_t> xs = floats((size_t)4 * blocks * 64, rng, -8.0f, 8.0f);
        for (auto& w : xs) { float q; std::memcpy(&q, &w, 4); q = std::round(q * 16.0f) / 16.0f; std::memcpy(&w, &q, 4); }
        std::vector<uint32_t> ps((size_t)4 * (n + 1));
        for (int k = 0; k <= n; ++k) {
            const float px = (float)(k % 17) * 0.25f, py = (float)(k % 5) - 2.0f, m = (float)(k % 3) + 0.5f;
            std::memcpy(&ps[4 * k], &px, 4); std::memcpy(&ps[4 * k + 1], &py, 4);
            ps[4 * k + 2] = (uint32_t)(k * 7 % 100); std::memcpy(&ps[4 * k + 3], &m, 4);
        }
        c.bufs = {std::vector<uint32_t>((size_t)4 * n, 0), xs, ps, std::vector<uint32_t>((size_t)2 * n, 0),
                  std::vector<uint32_t>(n, 0), std::vector<uint32_t>((size_t)2 * blocks, 0)};
        c.isFloat = {true, true, false, false, true, true};   // ps mixes floats and ints: compare bits
        c.scalars = {scalar(n)};
        c.order = {0, 1, 2, 3, 4, 5, -1};
        runCase(c);                                  // exact: every value is on a 1/64 grid
    }
    {   // by-value struct and vector kernel parameters (push constants), copied and read
        struct Lin { float a; float b; int shift; };
        struct F2 { float x, y; };
        Case c;
        c.name = "sparam";
        c.src = R"(
struct Lin { float a; float b; int shift; };
extern "C" __global__ void sparam(float* y, int* q, const float* x, Lin L, float2 off, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  Lin m = L;
  m.b = m.b + off.y;
  y[i] = m.a * x[i] + m.b + off.x;
  q[i] = (i << L.shift) + m.shift;
})";
        const int n = 777;
        c.block = {64, 1, 1};
        c.grid = {(uint32_t)((n + 63) / 64), 1, 1};
        std::vector<uint32_t> xs = floats(n, rng, -4.0f, 4.0f);
        for (auto& w : xs) { float v; std::memcpy(&v, &w, 4); v = std::round(v * 8.0f) / 8.0f; std::memcpy(&w, &v, 4); }
        c.bufs = {std::vector<uint32_t>(n, 0), std::vector<uint32_t>(n, 0), xs};
        c.isFloat = {true, false, true};
        c.scalars = {scalar(Lin{2.0f, -0.5f, 3}), scalar(F2{0.25f, 1.0f}), scalar(n)};
        c.order = {0, 1, 2, -1, -2, -3};
        runCase(c);                                  // exact: 1/8-grid values times 2
    }
    {   // __shared__ structs (a scalar with float and int atomics on its members, a float4
        // array), a per-thread struct array and whole-struct copies out of shared memory —
        // checked against values computed here (the compiled tier has no __shared__ structs)
        const char* src = R"(
struct Acc { float sum; int cnt; float mx; int tag; };
extern "C" __global__ void sstruct(Acc* out, float4* o4, const float* x, int n) {
  __shared__ Acc acc;
  __shared__ float4 tile[64];
  int t = threadIdx.x;
  int i = blockIdx.x * 64 + t;
  if (t == 0) { acc.sum = 0.0f; acc.cnt = 0; acc.mx = -1.0f; acc.tag = 7; }
  float v = i < n ? x[i] : 0.0f;
  tile[t] = make_float4(v, 2.0f * v, (float)t, -v);
  __syncthreads();
  if (i < n) { atomicAdd(&acc.sum, v); atomicAdd(&acc.cnt, 1); }
  Acc loc[2];
  loc[0].sum = v; loc[0].cnt = 0; loc[0].mx = 0.0f; loc[0].tag = 0;
  loc[1] = loc[0];
  loc[1].cnt = t;
  float4 nb = tile[63 - t];
  __syncthreads();
  if (t == 0) out[blockIdx.x] = acc;
  if (i < n) o4[i] = make_float4(nb.x + loc[1].sum, nb.y, nb.z + (float)loc[1].cnt, nb.w);
})";
        const int n = 1000, blocks = (n + 63) / 64;
        std::vector<float> x(n);
        for (int k = 0; k < n; ++k) x[k] = (float)((k * 37) % 101 - 50) / 16.0f;
        std::vector<float> out((size_t)4 * blocks, -9.0f), o4((size_t)4 * n, -9.0f);
        std::string err;
        auto gk = fe::VulkanKernel::compileSource(src, "sstruct", err);
        CHECK(gk != nullptr, "sstruct: GPU tier accepts the kernel: " + err);
        if (gk) {
            Arena arena;
            arena.add(x.data(), x.size() * 4); arena.add(out.data(), out.size() * 4); arena.add(o4.data(), o4.size() * 4);
            float* op = out.data(); float* o4p = o4.data(); const float* xp = x.data(); int nn = n;
            void* args[] = {&op, &o4p, &xp, &nn};
            std::string why;
            CHECK(gk->launch({(uint32_t)blocks, 1, 1}, {64, 1, 1}, args, 4, arena.resolver(), &why), "sstruct: GPU launch: " + why);
            size_t bad = 0;
            for (int b = 0; b < blocks; ++b) {
                float sum = 0.0f; int cnt = 0;
                for (int t = 0; t < 64; ++t) if (b * 64 + t < n) { sum += x[b * 64 + t]; ++cnt; }
                int32_t gc, gt; std::memcpy(&gc, &out[4 * b + 1], 4); std::memcpy(&gt, &out[4 * b + 3], 4);
                if (out[4 * b] != sum || gc != cnt || out[4 * b + 2] != -1.0f || gt != 7) ++bad;
            }
            for (int i = 0; i < n; ++i) {
                const int t = i % 64, j = i - t + 63 - t;
                const float vj = j < n ? x[j] : 0.0f;
                const float want[4] = {vj + x[i], 2.0f * vj, (float)(63 - t) + (float)t, -vj};
                for (int c = 0; c < 4; ++c) if (o4[4 * i + c] != want[c]) ++bad;
            }
            std::printf("sstruct      %zu values, %zu mismatches\n", out.size() + o4.size(), bad);
            CHECK(bad == 0, "sstruct: GPU == host");
        }
    }
    {   // switch: shared case blocks, fall-through, default in the middle, return,
        // and continue/break through a switch nested in a loop
        Case c;
        c.name = "sw";
        c.src = R"(
extern "C" __global__ void sw(int* o, const int* a, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
  int r = 0;
  switch (a[i] & 7) { case 0: r = 10; break; case 1: case 2: r = 20; case 3: r += 5; break;
                      default: r = -1; case 6: r *= 2; break; case 7: o[i] = -7; return; }
  for (int k = 0; k < 4; ++k) { switch ((k + a[i]) % 3) { case 1: continue; case 2: r += 100; break; default: r += 1; } r += 1000; }
  o[i] = r;
})";
        const int n = 3000;
        c.block = {64, 1, 1};
        c.grid = {(uint32_t)((n + 63) / 64), 1, 1};
        c.bufs = {std::vector<uint32_t>(n, 0), ints(n, rng, 0, 1000)};
        c.isFloat = {false, false};
        c.scalars = {scalar(n)};
        c.order = {0, 1, -1};
        runCase(c);
    }
    {   // pointer locals: row pointers, pointer stepping, &p[i], *(p + i)
        Case c;
        c.name = "ptrs";
        c.src = R"(
extern "C" __global__ void ptrs(float* y, const float* A, const float* x, int n, int K) {
  __shared__ float xs[64];
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  xs[threadIdx.x] = threadIdx.x < K ? x[threadIdx.x] : 0.0f;
  __syncthreads();
  if (i >= n) return;
  const float* row = A + i * K;
  float acc = 0.0f;
  for (int k = 0; k < K; ++k) acc += row[k] * xs[k];
  const float* p = &A[i * K];
  float alt = 0.0f;
  for (int k = 0; k < K; k += 2) { alt += *p; p += 2; }
  const float* q = A + (i * K + K - 1);
  q--;
  float* o = y + i;
  *o = acc + 0.5f * alt + *(q + 1);
})";
        const int n = 300, K = 48;
        c.block = {64, 1, 1};
        c.grid = {(uint32_t)((n + 63) / 64), 1, 1};
        c.bufs = {std::vector<uint32_t>(n, 0), floats((size_t)n * K, rng, -1, 1), floats(K, rng, -1, 1)};
        c.isFloat = {true, true, true};
        c.scalars = {scalar(n), scalar(K)};
        c.order = {0, 1, 2, -1, -2};
        c.cmp = Cmp::Loose;
        runCase(c);
    }
    {   // float math library + a float helper (Vulkan precision → loose compare)
        Case c;
        c.name = "math";
        c.src = R"(
__device__ float sq(float v) { return v * v; }
extern "C" __global__ void math(float* o, const float* a, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    float x = a[i];
    o[i] = sqrtf(fabsf(x)) + expf(-x * x) + sinf(x) * cosf(x) + fmaxf(x, 0.0f) + fminf(x, 0.5f)
         + powf(fabsf(x) + 1.0f, 1.5f) + tanhf(x) + sq(x) + floorf(x * 3.0f) + logf(fabsf(x) + 2.0f)
         + rsqrtf(fabsf(x) + 1.0f) + fmaf(x, 2.0f, 1.0f) + (float)(i % 3);
  }
})";
        const int n = 4096;
        c.block = {256, 1, 1};
        c.grid = {16, 1, 1};
        c.bufs = {std::vector<uint32_t>(n, 0), floats(n, rng, -2, 2)};
        c.isFloat = {true, true};
        c.scalars = {scalar(n)};
        c.order = {0, 1, -1};
        c.cmp = Cmp::Loose;
        runCase(c);
    }
    {   // shared-memory tree reduction with barriers + integer atomics
        Case c;
        c.name = "reduce";
        c.src = R"(
extern "C" __global__ void reduce(const int* in, int* out, int* stats, int n) {
  __shared__ int s[256];
  int t = threadIdx.x; int i = blockIdx.x * 256 + t;
  s[t] = i < n ? in[i] : 0;
  __syncthreads();
  for (int st = 128; st > 0; st >>= 1) { if (t < st) s[t] += s[t + st]; __syncthreads(); }
  if (t == 0) {
    out[blockIdx.x] = s[0];
    atomicAdd(&stats[0], s[0]);
    atomicMax(stats + 1, s[0]);
    atomicMin(&stats[2], s[0]);
    atomicAdd(&stats[3], 1);
  }
})";
        const int n = 256 * 40 - 13;
        c.block = {256, 1, 1};
        c.grid = {40, 1, 1};
        std::vector<uint32_t> stats = {0, (uint32_t)INT32_MIN, (uint32_t)INT32_MAX, 0};
        c.bufs = {ints(n, rng, -1000, 1000), std::vector<uint32_t>(40, 0), stats};
        c.isFloat = {false, false, false};
        c.scalars = {scalar(n)};
        c.order = {0, 1, 2, -1};
        runCase(c);
    }
    {   // 2-D grid: transpose through a shared tile (blockIdx.y, threadIdx.y)
        Case c;
        c.name = "transpose";
        c.src = R"(
extern "C" __global__ void transpose(float* out, const float* in, int w, int h) {
  __shared__ float tile[272];
  int x = blockIdx.x * 16 + threadIdx.x, y = blockIdx.y * 16 + threadIdx.y;
  if (x < w && y < h) tile[threadIdx.y * 17 + threadIdx.x] = in[y * w + x];
  __syncthreads();
  x = blockIdx.y * 16 + threadIdx.x; y = blockIdx.x * 16 + threadIdx.y;
  if (x < h && y < w) out[y * h + x] = tile[threadIdx.x * 17 + threadIdx.y];
})";
        const int w = 70, hgt = 45;
        c.block = {16, 16, 1};
        c.grid = {(w + 15) / 16, (hgt + 15) / 16, 1};
        c.bufs = {std::vector<uint32_t>((size_t)w * hgt, 0), floats((size_t)w * hgt, rng, -5, 5)};
        c.isFloat = {true, true};
        c.scalars = {scalar(w), scalar(hgt)};
        c.order = {0, 1, -1, -2};
        runCase(c);
    }

    {   // 64-bit integers (shaderInt64), one kernel per group of operations (so a device
        // whose shader compiler rejects one construct names it): arithmetic, signed/
        // unsigned division and shifts, widening/narrowing conversions, compares and abs;
        // min/max; a 64-bit switch whose labels differ only above bit 31 and a 64-bit
        // loop counter; float conversions; 64-bit push-constant scalars after a 32-bit one
        static const std::pair<const char*, const char*> kParts[] = {
            {"i64arith", R"(
  long long y = x * 3 - (long long)bi * 1000000007LL - 0x123456789abcLL;
  y ^= y >> 17;
  y += x / 7 + x % 13;
  if (x < 0) y = -y;
  y += (x > bi) + (bi < 0 ? 1 : 2);
  unsigned long long q = (unsigned long long)x;
  q = (q >> 3) | (q << 61);
  q = q / 5u + q % 1000u + 0xF00000000000000Full;
  q += (unsigned)bi;
  q += bi;
  int narrow = (int)(y >> 32) + (int)y;
  unsigned un = (unsigned)q;
  long long ax = x < 0 ? -x : x;
  o[i] = y; o[n + i] = narrow + un; o[2 * n + i] = ax % 1000 + (x != 0) + (q > 0xFFFFFFFFull);
  u[i] = q; u[n + i] = ~q ^ (q << 7);
  u[2 * n + i] = (unsigned long long)bi * 3u + (unsigned long long)(unsigned)bi;)"},
            {"i64minmax", R"(
  long long y = x ^ ((long long)bi << 29);
  o[i] = max(x, y) - min(x, (long long)bi);
  o[n + i] = abs(x >> 1) + abs(y >> 2);
  u[i] = max((unsigned long long)x, (unsigned long long)y) - min((unsigned long long)x, 7ull);)"},
            {"i64switch", R"(
  long long sw = 0;
  switch (x & 3) { case 0: sw = 10; break; case 1: sw = -1; break; default: sw = 0x123456789LL; }
  switch (x) { case 0x100000001LL: sw += 100; break; case 1: sw += 200; break; default: break; }
  o[i] = sw;)"},
            {"i64loop", R"(
  long long acc = 0;
  for (long long k = 0; k < (x & 7); ++k) acc += k * x;
  o[i] = acc;)"},
            {"i64ctr", R"(
  int acc = 0;
  for (long long k = 0; k < (x & 7); ++k) acc += (int)k * bi;
  o[i] = acc;)"},
            {"i64acc", R"(
  long long acc = 0;
  for (int k = 0; k < (int)(x & 7); ++k) acc += (long long)k * x;
  o[i] = acc;)"},
            {"i64while", R"(
  long long acc = x, k = x & 7;
  while (k > 0) { acc ^= acc << 3; --k; }
  o[i] = acc;)"},
            {"i64float", R"(
  float f = (float)(x >> 20);
  long long fi = (long long)(f * 3.0f);
  unsigned long long uf = (unsigned long long)(fabsf(f) * 0.5f);
  float big = (float)((unsigned long long)x >> 1);   // < 2^63: in range of both conversions back
  o[i] = fi; u[i] = uf + (unsigned long long)big;
  o[n + i] = (long long)(float)x + (long long)(float)(x >> 40);
  u[n + i] = (unsigned long long)(float)((unsigned long long)x >> 3);
  o[2 * n + i] = (long long)(float)(unsigned)bi + (long long)(float)(long long)bi;)"},
            {"i64double", R"(
  double d = (double)x, e = (double)(unsigned long long)x;   // rounded to 53 bits, to nearest even
  o[i] = (long long)(d * 0.25); u[i] = (unsigned long long)(e * 0.5);
  o[n + i] = (long long)(double)(x >> 9) - (x >> 9);)"},
            {"i64div", R"(
  long long y = (x >> (bi & 31)) | 1;
  if (bi & 64) y = -y;
  unsigned long long q = (unsigned long long)x;
  unsigned long long d = (q >> (bi & 7)) | ((unsigned long long)(bi & 1) << 63) | 1;
  o[i] = x / y; o[n + i] = x % y; o[2 * n + i] = x / (long long)(bi | 1) + x % (long long)(bi | 1);
  u[i] = q / d; u[n + i] = q % d; u[2 * n + i] = q / ((unsigned long long)(unsigned)bi | 1);)"},
            {"i64lit", R"(
  int xi = (int)x; int sh = bi & 31;
  o[i] = (xi < 5u) + (long long)(xi / 3u) * 4 + (long long)(xi % 7u) + (long long)(xi * 0x80000000);
  o[n + i] = ((long long)x < 0x8000000000000000ull) + (long long)(0xffffffff00000000ull >> sh);
  o[2 * n + i] = (long long)(0xffffffffffffffffull / (unsigned long long)(xi | 1)) + (-1 < 0u) + (-1 < (unsigned)0);
  u[i] = 18446744073709551615ull % (unsigned long long)(sh + 3) + (0x80000000 >> 4) + (4294967295 + xi);)"},
            {"i64push", R"(
  o[i] = s * bi + x; u[i] = us ^ (unsigned long long)x;)"}};
        const int n = 3000;
        std::mt19937_64 r64(11);
        std::vector<uint64_t> a(n);
        for (int i = 0; i < n; ++i) {
            const uint64_t v = r64();
            a[i] = i % 3 == 0 ? v : i % 3 == 1 ? (uint64_t)(int64_t)(int32_t)v : v >> (v & 63);
        }
        a[0] = 1; a[1] = 0x100000001ull; a[2] = 0x200000001ull; a[3] = 0; a[4] = 0x8000000000000000ull;
        const std::vector<uint32_t> bvals = ints(n, rng, -2000000000, 2000000000);
        for (const auto& part : kParts) {
            Case c;
            c.name = part.first;
            c.src = std::string("extern \"C\" __global__ void ") + part.first +
                    "(long long* o, unsigned long long* u, const long long* a, const int* b,"
                    " int n, long long s, unsigned long long us) {\n"
                    "  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;\n"
                    "  long long x = a[i];\n  int bi = b[i];" + part.second + "\n}";
            c.block = {64, 1, 1};
            c.grid = {(uint32_t)((n + 63) / 64), 1, 1};
            c.bufs = {std::vector<uint32_t>(2 * 3 * n, 0), std::vector<uint32_t>(2 * 3 * n, 0), words64(a), bvals};
            c.isFloat = {false, false, false, false};
            c.scalars = {scalar(n), scalar((long long)-0x123456789abcLL), scalar(0xF00000000000000Full)};
            c.order = {0, 1, 2, 3, -1, -2, -3};
            // shaderFloat64: i64double only (64-bit integers themselves run on every device:
            // emulated with 32-bit pairs where shaderInt64 is missing)
            c.mayDecline = {"shaderFloat64"};
            runCase(c);
        }
    }
    {   // 64-bit integer atomics on global memory (shaderBufferInt64Atomics): add of values
        // that carry into the high word, signed min/max, and/or/xor, a compare-and-swap
        Case c;
        c.name = "i64atomic";
        c.src = R"(
extern "C" __global__ void i64atomic(unsigned long long* cnt, long long* mm, unsigned long long* olds,
                                     const long long* a, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
  long long x = a[i];
  atomicAdd(&cnt[0], (unsigned long long)(x & 0xffff) << 24);
  atomicMax(&mm[0], x);
  atomicMin(&mm[1], x);
  atomicOr(&cnt[1], 1ull << (x & 63));
  atomicAnd(&cnt[2], ~(1ull << ((x >> 6) & 63)));
  atomicXor(&cnt[3], (unsigned long long)x);
  if (i == 0) olds[0] = atomicCAS(&olds[1], 0x500000005ull, (unsigned long long)x);
  if (i == 1) olds[2] = atomicCAS(&olds[3], 5ull, 9ull);
})";
        const int n = 6000;
        c.block = {128, 1, 1};
        c.grid = {(uint32_t)((n + 127) / 128), 1, 1};
        std::mt19937_64 r64(12);
        std::vector<uint64_t> a(n);
        for (auto& v : a) v = r64();
        c.bufs = {words64({0, 0, ~0ull, 0}), words64({0x8000000000000000ull, 0x7fffffffffffffffull}),
                  words64({0, 0x500000005ull, 0, 0x100000005ull}), words64(a)};
        c.isFloat = {false, false, false, false};
        c.scalars = {scalar(n)};
        c.order = {0, 1, 2, 3, -1};
        runCase(c);
    }
    {   // 64-bit add/sub/and/or/xor atomics used as statements: native, or with emulated
        // 64-bit integers as two 32-bit atomics (carries and borrows into the high word) —
        // on global memory, on a 64-bit struct member, and (second kernel) on __shared__
        struct Part { const char* name; const char* src; const char* need; };
        static const Part kSplit[] = {
            {"i64split", R"(
struct Acc { int tag; unsigned long long v; };
extern "C" __global__ void i64split(unsigned long long* g, long long* s, Acc* st, const long long* a, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
  long long x = a[i];
  atomicAdd(&g[0], (unsigned long long)x);
  atomicAdd(&g[1], (unsigned long long)(x & 0xffffffff));
  atomicAdd(&g[1], ((unsigned long long)x >> 32) << 32);   // low word 0: no carry
  atomicSub(&g[2], (unsigned long long)x >> 3);
  atomicOr(&g[3], 1ull << (x & 63));
  atomicAnd(&g[4], ~(1ull << ((x >> 6) & 63)));
  atomicXor(&g[5], (unsigned long long)x);
  atomicAdd(&s[i & 3], x >> 7);
  atomicSub(&s[4 + (i & 1)], x);
  atomicAdd(&st[i & 1].v, (unsigned long long)x);
})", "shaderBufferInt64Atomics"},
            {"si64split", R"(
extern "C" __global__ void si64split(unsigned long long* out, const long long* a, int n) {
  __shared__ unsigned long long acc[4];
  int t = threadIdx.x; int i = blockIdx.x * blockDim.x + t;
  if (t < 4) acc[t] = t == 2 ? ~0ull : 0x00000000ffffffffull * t;
  __syncthreads();
  if (i < n) {
    atomicAdd(&acc[0], (unsigned long long)a[i]);
    atomicSub(&acc[1], (unsigned long long)a[i] >> 1);
    atomicAnd(&acc[2], ~(1ull << (a[i] & 63)));
    atomicXor(&acc[3], (unsigned long long)a[i]);
  }
  __syncthreads();
  if (t < 4) out[4 * blockIdx.x + t] = acc[t];
})", "shaderSharedInt64Atomics"}};
        const int n = 5000;
        std::mt19937_64 r64(21);
        std::vector<uint64_t> a(n);
        for (int i = 0; i < n; ++i) a[i] = i % 4 == 0 ? ~0ull - (r64() & 0xffff) : r64();   // carries in every word
        for (const Part& part : kSplit) {
            Case c;
            c.name = part.name;
            c.src = part.src;
            const int blocks = (n + 127) / 128;
            c.block = {128, 1, 1};
            c.grid = {(uint32_t)blocks, 1, 1};
            if (c.name == "i64split") {
                c.bufs = {words64({1, 0xffffffffull, 5, 0, ~0ull, 0}), words64({0, ~0ull, 7, 0, 0, 0}),
                          words64({3, 0xfffffffffull, 4, 0}), words64(a)};
                c.order = {0, 1, 2, 3, -1};
            } else {
                c.bufs = {std::vector<uint32_t>((size_t)2 * 4 * blocks, 0), words64(a)};
                c.order = {0, 1, -1};
            }
            c.isFloat.assign(c.bufs.size(), false);
            c.scalars = {scalar(n)};
            runCase(c);
        }
    }
    {   // 64-bit integer atomics on __shared__ memory (shaderSharedInt64Atomics)
        Case c;
        c.name = "si64atomic";
        c.src = R"(
extern "C" __global__ void si64atomic(unsigned long long* out, const long long* a, int n) {
  __shared__ unsigned long long sum;
  __shared__ long long hi[2];
  int t = threadIdx.x; int i = blockIdx.x * blockDim.x + t;
  if (t == 0) { sum = 0; hi[0] = -9000000000000000000LL; hi[1] = 9000000000000000000LL; }
  __syncthreads();
  if (i < n) {
    atomicAdd(&sum, (unsigned long long)(a[i] & 0xfffff) << 30);
    atomicMax(&hi[0], a[i]);
    atomicMin(hi + 1, a[i]);
  }
  __syncthreads();
  if (t == 0) { out[3 * blockIdx.x] = sum; out[3 * blockIdx.x + 1] = hi[0]; out[3 * blockIdx.x + 2] = hi[1]; }
})";
        const int n = 4000;
        const int blocks = (n + 127) / 128;
        c.block = {128, 1, 1};
        c.grid = {(uint32_t)blocks, 1, 1};
        std::mt19937_64 r64(13);
        std::vector<uint64_t> a(n);
        for (auto& v : a) v = r64();
        c.bufs = {std::vector<uint32_t>((size_t)2 * 3 * blocks, 0), words64(a)};
        c.isFloat = {false, false};
        c.scalars = {scalar(n)};
        c.order = {0, 1, -1};
        runCase(c);
    }
    {   // 64-bit atomics whose old values are used, under contention: tickets from
        // atomicAdd (both words count arrivals, so each ticket is a distinct slot), a
        // compare-and-swap loop adding across the word boundary, atomicExch passing each
        // thread's value to the next, atomicMax/Min returning the previous extreme, and
        // __shared__ tickets per block — natively, or under spin locks where 64-bit
        // integers are emulated. Checked by their invariants (the order is the device's).
        const char* src = R"(
extern "C" __global__ void i64lock(unsigned long long* c, unsigned* slots, long long* mm, long long* olds,
                                   const long long* v, int n) {
  __shared__ unsigned long long sh;
  int t = threadIdx.x; int i = blockIdx.x * blockDim.x + t;
  if (t == 0) sh = 0x500000005ull;
  __syncthreads();
  if (i < n) {
    unsigned long long k = atomicAdd(&c[0], 0x100000001ull);
    slots[(unsigned)k] = (unsigned)(k >> 32) == (unsigned)k ? 1u : 2u;
    unsigned long long old = c[1], seen;
    while ((seen = atomicCAS(&c[1], old, old + 0xffffffffull)) != old) old = seen;
    unsigned long long prev = atomicExch(&c[2], ((unsigned long long)(i + 1) << 32) | (unsigned)(i + 1));
    slots[n + (unsigned)prev] = (unsigned)(prev >> 32) == (unsigned)prev ? 1u : 2u;
    olds[2 * i] = atomicMax(&mm[0], v[i]);
    olds[2 * i + 1] = atomicMin(&mm[1], v[i]);
    unsigned long long r = atomicAdd(&sh, 0x100000001ull) - 0x500000005ull;
    slots[2 * n + 1 + i] = (unsigned)(r >> 32) == (unsigned)r ? (unsigned)r : 0xffffffffu;
  }
})";
        std::string err;
        auto gk = fe::VulkanKernel::compileSource(src, "i64lock", err);
        CHECK(gk != nullptr, "i64lock: GPU tier accepts the kernel (every device): " + err);
        if (gk) {
            const int n = 3000, B = 128;
            std::mt19937_64 r64(31);
            std::vector<uint64_t> v(n);
            for (auto& x : v) x = r64();
            const uint64_t c1 = 0x00000003fffffff0ull;
            std::vector<uint32_t> c = words64({0, c1, 0}), slots(3 * n + 1, 0),
                                  mm = words64({0x8000000000000000ull, 0x7fffffffffffffffull}), olds(4 * n, 0), vw = words64(v);
            Arena arena;
            for (auto* b : {&c, &slots, &mm, &olds, &vw}) arena.add(b->data(), b->size() * 4);
            void *pc = c.data(), *ps = slots.data(), *pm = mm.data(), *po = olds.data(), *pv = vw.data();
            int nn = n;
            void* args[] = {&pc, &ps, &pm, &po, &pv, &nn};
            std::string why;
            CHECK(gk->launch({(uint32_t)((n + B - 1) / B), 1, 1}, {(uint32_t)B, 1, 1}, args, 6, arena.resolver(), &why),
                  "i64lock: GPU launch: " + why);
            auto w64 = [](const std::vector<uint32_t>& w, size_t k) { return (uint64_t)w[2 * k] | (uint64_t)w[2 * k + 1] << 32; };
            bool tickets = w64(c, 0) == (uint64_t)n * 0x100000001ull;
            for (int k = 0; k < n; ++k) tickets &= slots[k] == 1;
            const bool cas = w64(c, 1) == c1 + (uint64_t)n * 0xffffffffull;
            // atomicExch: the old values are 0 and every thread's value but the last one's
            const uint64_t last = w64(c, 2);
            bool exch = (last >> 32) == (last & 0xffffffffu) && (last & 0xffffffffu) >= 1 && (last & 0xffffffffu) <= (uint64_t)n;
            for (int k = 0; k <= n; ++k) exch &= slots[n + k] == ((uint64_t)k == (last & 0xffffffffu) ? 0u : 1u);
            int64_t mx = INT64_MIN, mn = INT64_MAX;
            for (uint64_t x : v) { mx = std::max(mx, (int64_t)x); mn = std::min(mn, (int64_t)x); }
            bool ext = (int64_t)w64(mm, 0) == mx && (int64_t)w64(mm, 1) == mn;
            // each returned maximum is one of the values (or the initial one), never above the final
            std::set<int64_t> vals(v.begin(), v.end());
            vals.insert(INT64_MIN);
            vals.insert(INT64_MAX);
            for (int k = 0; k < n; ++k)
                ext &= vals.count((int64_t)w64(olds, 2 * k)) && vals.count((int64_t)w64(olds, 2 * k + 1));
            // per block, the __shared__ tickets are 0 … (threads in the block − 1)
            bool shared = true;
            for (int b = 0; b * B < n; ++b) {
                const int cnt = std::min(B, n - b * B);
                std::vector<int> seen(cnt, 0);
                for (int k = 0; k < cnt; ++k) {
                    const uint32_t r = slots[2 * n + 1 + b * B + k];
                    if (r < (uint32_t)cnt) ++seen[r]; else shared = false;
                }
                for (int x : seen) shared &= x == 1;
            }
            std::printf("i64lock      tickets %s, CAS loop %s, exchange chain %s, max/min %s, shared tickets %s\n",
                        tickets ? "ok" : "WRONG", cas ? "ok" : "WRONG", exch ? "ok" : "WRONG", ext ? "ok" : "WRONG",
                        shared ? "ok" : "WRONG");
            CHECK(tickets && cas && exch && ext && shared, "i64lock: 64-bit atomics with used old values are atomic");
        }
    }
    {   // double atomics as 64-bit compare-and-swap on the bits, in global and __shared__
        // memory, and __double_as_longlong/__longlong_as_double
        Case c;
        c.name = "datomic";
        c.src = R"(
extern "C" __global__ void datomic(double* s, long long* bits, const int* b, int n) {
  __shared__ double sh[2];
  int t = threadIdx.x; int i = blockIdx.x * blockDim.x + t;
  if (t < 2) sh[t] = 0.0;
  __syncthreads();
  if (i < n) {
    double before = atomicAdd(&s[b[i] & 3], (double)(b[i] % 9) * 0.5);
    if (before != floor(before * 2.0) * 0.5) bits[3] = 1;   // every partial sum is a multiple of 0.5
    atomicAdd(&sh[t & 1], 0.25);
  }
  __syncthreads();
  if (t < 2) atomicAdd(&s[4 + t], sh[t]);
  if (i == 0) {
    double o = atomicExch(&s[6], 2.5);
    bits[0] = __double_as_longlong(o);
    bits[1] = __double_as_longlong(__longlong_as_double(bits[2]) + 1.0);
  }
})";
        const int n = 9000;
        c.block = {128, 1, 1};
        c.grid = {(uint32_t)((n + 127) / 128), 1, 1};
        std::vector<uint64_t> sv(7, 0);
        const double minus = -7.75;
        std::memcpy(&sv[6], &minus, 8);
        const double three = 3.0;
        uint64_t threeBits;
        std::memcpy(&threeBits, &three, 8);
        c.bufs = {words64(sv), words64({0, 0, threeBits, 0}), ints(n, rng, 0, 100000)};
        c.isFloat = {false, false, false};
        c.scalars = {scalar(n)};
        c.order = {0, 1, 2, -1};
        c.mayDecline = {"shaderFloat64", "Int64Atomics"};
        runCase(c);
    }
    {   // 64-bit warp shuffles (two 32-bit shuffles) and a 64-bit __match_any_sync whose
        // values differ only above bit 31
        Case c;
        c.name = "i64warp";
        c.src = R"(
extern "C" __global__ void i64warp(long long* o, unsigned* m, const long long* a, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  long long x = i < n ? a[i] : 0;   // block-uniform warp calls (also emulable without subgroups)
  long long s0 = __shfl_xor_sync(0xffffffffu, x, 1);
  long long s1 = __shfl_down_sync(0xffffffffu, x, 3);
  long long s2 = __shfl_sync(0xffffffffu, x, 7, 16);
  unsigned m0 = __match_any_sync(0xffffffffu, x);
  unsigned m1 = __match_any_sync(0xffffffffu, (unsigned long long)x >> 1);
  if (i < n) { o[i] = s0; o[n + i] = s1; o[2 * n + i] = s2; m[i] = m0; m[n + i] = m1; }
})";
        const int n = 64 * 20;
        c.block = {64, 1, 1};
        c.grid = {20, 1, 1};
        std::vector<uint64_t> a(n);
        for (int i = 0; i < n; ++i) a[i] = ((uint64_t)(i % 5) << 32) | (uint64_t)(i % 3) | ((uint64_t)(i % 2) << 63);
        c.bufs = {std::vector<uint32_t>((size_t)2 * 3 * n, 0), std::vector<uint32_t>((size_t)2 * n, 0), words64(a)};
        c.isFloat = {false, false, false};
        c.scalars = {scalar(n)};
        c.order = {0, 1, 2, -1};
        c.mayDecline = {"32-wide subgroups"};
        runCase(c);
    }
    {   // 8- and 16-bit integers: packed buffer elements written by neighbouring threads
        // (no lost bytes), sign/zero extension on load, wrap on store and in locals,
        // 1- and 2-byte scalar parameters
        Case c;
        c.name = "narrow";
        c.src = R"(
__device__ short twice(short v, unsigned char m) { return v * 2 + m; }
extern "C" __global__ void narrow(signed char* c, unsigned char* uc, short* s, unsigned short* us, int* o,
                                  const int* a, int n, short k, unsigned char b) {
  __shared__ unsigned char sb[64];
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int x = i < n ? a[i] : 0;
  sb[threadIdx.x] = x;   // wraps to 8 bits in shared memory
  __syncthreads();
  if (i >= n) return;
  short la[3];
  for (int j = 0; j < 3; ++j) la[j] = x * (j + 50);
  o[8 * n + i] = sb[63 - threadIdx.x] + la[0] - la[2];
  c[i] = (signed char)(x + k);
  uc[i] = x * 3 + b;
  s[i] = x * 1000;
  us[i] += (unsigned short)x;
  signed char lc = c[i];
  unsigned short lu = us[i];
  lu += 60000;
  short ls = s[i] >> 3;
  unsigned char lb = b; lb *= 7;
  o[i] = lc; o[n + i] = uc[i]; o[2 * n + i] = ls; o[3 * n + i] = lu; o[4 * n + i] = (signed char)x;
  o[5 * n + i] = (unsigned short)(x * 77); o[6 * n + i] = lb + k + twice(x, x); o[7 * n + i] = us[i];
  if (i % 7 == 0) c[n + i / 7] = lc * 2;
})";
        const int n = 3001;
        c.block = {64, 1, 1};
        c.grid = {(uint32_t)((n + 63) / 64), 1, 1};
        std::vector<uint32_t> usInit = ints((n + 1) / 2, rng, -2000000000, 2000000000);
        c.bufs = {std::vector<uint32_t>((n + n / 7 + 4) / 4, 0x5a5a5a5au), std::vector<uint32_t>((n + 3) / 4, 0xa5a5a5a5u),
                  std::vector<uint32_t>((n + 1) / 2, 0x77777777u), usInit, std::vector<uint32_t>((size_t)9 * n, 0),
                  ints(n, rng, -100000, 100000)};
        c.isFloat = {false, false, false, false, false, false};
        c.scalars = {scalar(n), scalar((short)-1234), scalar((unsigned char)201)};
        c.order = {0, 1, 2, 3, 4, 5, -1, -2, -3};
        runCase(c);
    }
    {   // __half: packed 16-bit storage written by neighbouring threads, a __half scalar
        // parameter, exactly rounded arithmetic compared bit for bit, comparisons, and
        // the float-function intrinsics (rounded to half) within one half ulp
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
        auto pack = [](const std::vector<uint16_t>& v) {
            std::vector<uint32_t> w((v.size() + 1) / 2, 0);
            std::memcpy(w.data(), v.data(), v.size() * 2);
            return w;
        };
        c.bufs = {std::vector<uint32_t>((11 * n + 1) / 2, 0x3c003c00u), std::vector<uint32_t>(13 * n, 0),
                  std::vector<uint32_t>(n, 0), pack(ha), pack(hb)};
        c.isFloat = {false, true, false, false, false};
        c.scalars = {scalar(n), scalar((uint16_t)0xbe00u)};   // s = -1.5 (the sign bit is the top bit of the 16)
        c.order = {0, 1, 2, 3, 4, -1, -2};
        c.cmp = Cmp::Half;
        runCase(c);
    }
    {   // structs with 8/16-bit, __half and 64-bit members and padding: buffer, by-value,
        // __shared__ and per-thread structs, whole-struct copies, packed member stores, uchar4
        Case c;
        c.name = "mixstruct";
        c.src = R"(
struct Rec { signed char tag; unsigned char u; short s; int i; long long ll; float f; unsigned short us; __half h; };
struct Pad { char c; int i; };
struct Big { unsigned long long a; int b; };
extern "C" __global__ void mixstruct(Rec* recs, Pad* pads, Big* bigs, uchar4* px, Rec q, int n) {
  __shared__ Rec sh[64];
  int t = threadIdx.x; int i = blockIdx.x * blockDim.x + t;
  bool in = i < n;
  Rec r = q;
  if (in) r = recs[i];
  sh[t] = r;
  sh[t].tag += 3;
  sh[t].s = sh[t].s * 7 + q.s;
  sh[t].ll += (long long)q.i << 33;
  sh[t].h = __hadd(sh[t].h, q.h);
  __syncthreads();
  Rec o = sh[63 - t];
  if (!in) return;
  recs[i].tag = o.tag; recs[i].u = o.u + 1; recs[i].s = o.s; recs[i].i = o.i ^ o.tag;
  recs[i].ll = o.ll - r.ll * 3; recs[i].f = o.f * 0.5f + (float)r.u; recs[i].us = o.us + r.us;
  recs[i].h = __hmul(o.h, r.h);
  pads[i].c = (char)(pads[i].i + i); pads[i].i += pads[i].c;
  bigs[5 + i].b = (int)(bigs[5 + i].a >> 40) + r.tag;
  bigs[5 + i].a = (unsigned long long)r.ll * 5u;
  Rec loc[2];
  loc[i & 1] = r; loc[(i + 1) & 1] = q;
  loc[1].u = 200; loc[0].tag = -5;
  recs[n + i] = loc[i & 1];
  recs[2 * n + i] = loc[(i + 1) & 1];
  uchar4 p = px[i];
  px[i] = make_uchar4(p.w, p.x + 1, p.y * 2, p.z ^ 0x5a);
})";
        const int n = 64 * 30 - 17;
        c.block = {64, 1, 1};
        c.grid = {30, 1, 1};
        // Rec is 24 bytes (6 words), Pad 8 (2), Big 16 (4); random bytes everywhere, so every
        // member (and the padding, which must survive) starts arbitrary
        std::vector<uint32_t> recs = ints((size_t)6 * 3 * n, rng, INT32_MIN, INT32_MAX);
        std::vector<uint32_t> pads = ints((size_t)2 * n, rng, INT32_MIN, INT32_MAX);
        std::vector<uint32_t> bigs = ints((size_t)4 * (5 + n), rng, INT32_MIN, INT32_MAX);
        for (int b = 0; b < 5; ++b) { bigs[4 * b] = 0; bigs[4 * b + 1] = b == 4 ? 0 : 1u << b; }
        std::vector<uint8_t> qb(24);
        for (auto& x : qb) x = (uint8_t)rng();
        const uint16_t hq = 0x3c66;   // a finite half for q.h
        std::memcpy(qb.data() + 22, &hq, 2);
        for (int i = 0; i < 3 * n; ++i) {   // finite half and float members (NaN payloads are not compared)
            uint16_t h = (uint16_t)(0x3000u + (uint32_t)rng() % 0x1000u);
            std::memcpy(reinterpret_cast<uint8_t*>(recs.data()) + 24 * i + 22, &h, 2);
            const float f = (float)((int)(rng() % 20001) - 10000) / 16.0f;   // a finite float member
            std::memcpy(reinterpret_cast<uint8_t*>(recs.data()) + 24 * i + 16, &f, 4);
        }
        {
            const float f = 2.5f;
            std::memcpy(qb.data() + 16, &f, 4);
        }
        c.bufs = {recs, pads, bigs, ints(n, rng, INT32_MIN, INT32_MAX)};
        c.isFloat = {false, false, false, false};
        c.scalars = {qb, scalar(n)};
        c.order = {0, 1, 2, 3, -1, -2};
        c.mayDecline = {};
        runCase(c);
    }
    {   // structs whose size is not a multiple of 4 bytes (uchar3, char2, short3, a 6-byte
        // user struct): byte-addressed in buffers (neighbouring threads' elements share
        // words), word-padded in private and __shared__ storage; by-value parameters,
        // whole-struct copies, make_*, pointer stepping
        Case c;
        c.name = "packed";
        c.src = R"(
struct P3 { char a; short b; char c; };
extern "C" __global__ void packed(uchar3* rgb, char2* c2, short3* s3, P3* p, uchar3* out, P3 q, uchar3 tint, int n) {
  __shared__ uchar3 sh[64];
  int t = threadIdx.x; int i = blockIdx.x * blockDim.x + t;
  uchar3 v = tint;
  if (i < n) v = rgb[i];
  sh[t] = v;
  __syncthreads();
  if (i >= n) return;
  uchar3 w = sh[63 - t];
  out[i] = make_uchar3(v.z + tint.x, v.y ^ tint.y, v.x - w.z);
  rgb[i].y = v.x;
  c2[i].x = c2[i].y - (char)i;
  short3 s = s3[i];
  s3[i] = make_short3(s.z, s.x + 1, s.y * 3);
  P3 r = p[i];
  r.b += q.b; r.a ^= q.c;
  p[i] = r;
  uchar3 loc[2];
  loc[i & 1] = v; loc[(i + 1) & 1] = w;
  uchar3* o2 = out + n;
  o2 += i;
  *o2 = loc[0];
  o2[n] = loc[1];
})";
        const int n = 64 * 21 - 5;
        c.block = {64, 1, 1};
        c.grid = {21, 1, 1};
        auto bytes = [&](size_t nbytes) {
            std::vector<uint32_t> w((nbytes + 3) / 4);
            for (auto& x : w) x = rng();
            return w;
        };
        std::vector<uint8_t> qb = {0x15, 0, 0x34, 0x12, 0x7f, 0};   // P3 q: a, pad, b = 0x1234, c, pad
        c.bufs = {bytes(3 * n), bytes(2 * n), bytes(6 * n), bytes(6 * n), bytes(3 * 3 * n)};
        c.isFloat = {false, false, false, false, false};
        c.scalars = {qb, std::vector<uint8_t>{9, 0xa5, 3}, scalar(n)};
        c.order = {0, 1, 2, 3, 4, -1, -2, -3};
        runCase(c);
    }
    {   // 64-bit atomics on a struct member in a buffer (shaderBufferInt64Atomics), through
        // the buffer's 64-bit view
        Case c;
        c.name = "structatom";
        c.src = R"(
struct Big { unsigned long long a; int b; };
extern "C" __global__ void structatom(Big* bigs, const long long* v, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
  atomicAdd(&bigs[i % 4].a, (unsigned long long)(v[i] & 0xffff) << 30);
  atomicMax(&bigs[4].a, (unsigned long long)v[i]);
  atomicMin(&bigs[5].a, (unsigned long long)v[i]);
  bigs[6 + i].b = (int)(v[i] >> 40);
})";
        const int n = 5000;
        c.block = {128, 1, 1};
        c.grid = {(uint32_t)((n + 127) / 128), 1, 1};
        std::vector<uint32_t> bigs = ints((size_t)4 * (6 + n), rng, INT32_MIN, INT32_MAX);
        for (int b = 0; b < 6; ++b) { bigs[4 * b] = 0; bigs[4 * b + 1] = b == 5 ? 0xffffffffu : 1u << b; }
        std::mt19937_64 r64(17);
        std::vector<uint64_t> v(n);
        for (auto& x : v) x = r64();
        c.bufs = {bigs, words64(v)};
        c.isFloat = {false, false};
        c.scalars = {scalar(n)};
        c.order = {0, 1, -1};
        runCase(c);
    }
    {   // a struct with a double member (shaderFloat64) and a double atomic on it
        Case c;
        c.name = "dstruct";
        c.src = R"(
struct DS { int k; double d; short s; };
extern "C" __global__ void dstruct(DS* a, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
  a[i].d = a[i].d * 0.5 + a[i].k + a[i].s;
  a[i].s = (short)a[i].k;
  atomicAdd(&a[n].d, 0.25);
})";
        const int n = 1000;
        c.block = {128, 1, 1};
        c.grid = {(uint32_t)((n + 127) / 128), 1, 1};
        std::vector<uint32_t> a((size_t)6 * (n + 1), 0);
        for (int i = 0; i <= n; ++i) {
            const int k = (int)(rng() % 2001) - 1000;
            const double d = (double)((int)(rng() % 100000)) / 64.0;
            std::memcpy(&a[6 * i], &k, 4);
            std::memcpy(&a[6 * i + 2], &d, 8);
            a[6 * i + 4] = rng();
        }
        c.bufs = {a};
        c.isFloat = {false};
        c.scalars = {scalar(n)};
        c.order = {0, -1};
        c.mayDecline = {"shaderFloat64", "Int64Atomics"};
        runCase(c);
    }
    {   // atomics on 8/16-bit or __half data are declined with a reason (the CPU tiers
        // have none either), not miscompiled as 32-bit atomics on the containing word
        const char* src = "extern \"C\" __global__ void natom(unsigned short* p) { atomicAdd(&p[threadIdx.x], 1); }";
        std::string err;
        auto gk = fe::VulkanKernel::compileSource(src, "natom", err);
        CHECK(!gk && err.find("8/16-bit") != std::string::npos, "atomics on narrow data are declined: " + err);
    }
    {   // the fp16 codec bit for bit: every one of the 65536 halves to float, and floats of
        // every exponent (subnormal results, ties, overflow to infinity, NaN, ±0) to half
        Case c;
        c.name = "halfcodec";
        c.src = R"(
extern "C" __global__ void halfcodec(float* hf, __half* fh, const __half* all, const float* f, int n, int m) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) hf[i] = __half2float(all[i]);
  if (i < m) fh[i] = __float2half(f[i]);
})";
        const int n = 65536, m = 131072;
        c.block = {256, 1, 1};
        c.grid = {(uint32_t)(m / 256), 1, 1};
        std::vector<uint32_t> all(n / 2);
        for (uint32_t i = 0; i < (uint32_t)n / 2; ++i) all[i] = (2 * i) | ((2 * i + 1) << 16);
        std::mt19937 r(31);
        std::vector<uint32_t> f(m);
        for (int i = 0; i < m; ++i) {
            const uint32_t e = 96 + r() % 56;                    // around the half range
            f[i] = (r() & 0x80000000u) | (e << 23) | (r() & 0x7fffffu);
            if (i % 4 == 1) f[i] &= ~0xfffu;                     // many exact ties / near-ties
            if (i % 4 == 2) f[i] = (f[i] & ~0x1fffu) | 0x1000u;  // exact normal-range ties
        }
        const uint32_t edge[] = {0x00000000u, 0x80000000u, 0x7f800000u, 0xff800000u, 0x7fc00000u, 0x7f800001u,
                                 0x477fe000u, 0x477fefffu, 0x477ff000u, 0x47800000u, 0x38800000u, 0x387fe000u,
                                 0x387ff000u, 0x33800000u, 0x33000000u, 0x33000001u, 0x32ffffffu, 0x387fc000u,
                                 0x00000001u, 0x3f800000u, 0xc7800000u, 0x7f7fffffu};
        for (size_t i = 0; i < sizeof(edge) / 4; ++i) f[i * 4 + 3] = edge[i];
        c.bufs = {std::vector<uint32_t>(n, 0), std::vector<uint32_t>(m / 2, 0), all, f};
        c.isFloat = {false, false, false, false};
        c.scalars = {scalar(n), scalar(m)};
        c.order = {0, 1, 2, 3, -1, -2};
        runCase(c);
    }
    {   // device printf: every argument type (int, unsigned, char/short, long long, float,
        // __half, a string literal), the returned argument count, a call in a helper and
        // in a loop; the GPU's records (in device order) must be the CPU tier's lines.
        // Then a small buffer: whole records are kept, the rest dropped, none cut.
        const char* src = R"(
__device__ void note(int i, float x) { printf("note %d %.3f\n", i, x); }
extern "C" __global__ void pf(int* r, const float* x, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
  unsigned u = 0xF0000000u + i; long long big = -1234567890123LL * i; short sh = (short)(i * 1000);
  int k = printf("i=%d u=%u x=%08x big=%lld ubig=%llu f=%g e=%.4e c=%c sh=%hd s=%s h=%f\n", i, u, u, big,
                 (unsigned long long)big, x[i], x[i] * 1e10f, 'A' + i % 26, sh, "lit", __half2float(__float2half(x[i])));
  r[i] = k;
  if (i % 7 == 0) note(i, x[i]);
  for (int j = 0; j < i % 3; ++j) printf("loop %d.%d\n", i, j);
})";
        const int n = 300;
        std::vector<float> x(n);
        std::uniform_real_distribution<float> U(-100, 100);
        for (auto& v : x) v = U(rng);
        auto runTier = [&](bool gpu, std::vector<std::string>& lines, std::vector<int>& r) {
            lines.clear();
            r.assign(n, -1);
            vgre::common::setDevicePrintfSink([&](const std::string& t) { lines.push_back(t); });
            std::string err;
            int nn = n;
            int* pr = r.data();
            const float* px = x.data();
            void* a[] = {&pr, &px, &nn};
            bool ok;
            if (gpu) {
                auto k = fe::VulkanKernel::compileSource(src, "pf", err);
                CHECK(k != nullptr, "printf kernel on the GPU tier: " + err);
                Arena arena;
                arena.add(r.data(), r.size() * 4);
                arena.add(x.data(), x.size() * 4);
                std::string why;
                ok = k && k->launch({(n + 63) / 64, 1, 1}, {64, 1, 1}, a, 3, arena.resolver(), &why);
                CHECK(ok, "printf GPU launch: " + why);
            } else {
                auto k = fe::CompiledKernel::compileSource(src, "pf", err);
                ok = k && k->launch({(n + 63) / 64, 1, 1}, {64, 1, 1}, a, 3);
                CHECK(ok, "printf CPU launch: " + err);
            }
            vgre::common::setDevicePrintfSink({});
        };
        std::vector<std::string> gl, cl;
        std::vector<int> gr, cr;
        runTier(true, gl, gr);
        runTier(false, cl, cr);
        std::vector<std::string> gs = gl, cs = cl;
        std::sort(gs.begin(), gs.end());
        std::sort(cs.begin(), cs.end());
        std::printf("printf       %zu GPU lines, %zu CPU lines, %s\n", gl.size(), cl.size(), gs == cs ? "same" : "DIFFERENT");
        if (gs != cs && !gs.empty() && !cs.empty()) std::printf("  e.g. gpu: %s  cpu: %s", gs[0].c_str(), cs[0].c_str());
        CHECK(gs == cs && gr == cr, "printf: the GPU's lines and return values are the CPU tier's");
        // per thread, its lines keep program order (each thread's records are reserved in order)
        bool ordered = true;
        for (int i = 0; i < n && ordered; ++i) {
            int last = -1;
            for (size_t l = 0; l < gl.size(); ++l) {
                int a, b;
                if (std::sscanf(gl[l].c_str(), "loop %d.%d", &a, &b) == 2 && a == i) { ordered &= b == last + 1; last = b; }
            }
        }
        CHECK(ordered, "printf: one thread's lines in program order");
        setEnv("VGRE_VULKAN_PRINTF_BYTES", "4096");
        runTier(true, gl, gr);
        setEnv("VGRE_VULKAN_PRINTF_BYTES", nullptr);
        bool whole = true;
        for (const auto& l : gl) whole &= std::find(cl.begin(), cl.end(), l) != cl.end();
        std::printf("printf       a 4 KiB buffer kept %zu whole lines of %zu\n", gl.size(), cl.size());
        CHECK(whole && !gl.empty() && gl.size() < cl.size(), "printf: a full buffer keeps whole records only");
    }
    {   // textures: tex1Dfetch / tex1D / tex2D / tex3D on texture objects of every element
        // type (float, half, 8/16/32-bit signed and unsigned, and a float4 texture's first
        // channel), every address mode (clamp, wrap, mirror, border with its colour), point
        // and linear filtering, normalized and texel coordinates — inside and outside the
        // texture; then cubic filtering is left to the CPU (the launch is declined)
        using vgre::core::TextureManager;
        using vgre::core::TextureDescriptor;
        using vgre::core::TextureAddressMode;
        using vgre::core::TextureFilterMode;
        using vgre::core::TextureElementType;
        const char* src = R"(
extern "C" __global__ void tx(cudaTextureObject_t t1, cudaTextureObject_t t2, cudaTextureObject_t t3,
                              float* out, const float* cx, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
  float x = cx[i], y = cx[n + i], z = cx[2 * n + i];
  out[i] = tex1Dfetch(t1, (int)floorf(x * 3.0f) - 4);
  out[n + i] = tex1D(t1, x);
  out[2 * n + i] = tex2D<float>(t2, x, y);
  out[3 * n + i] = tex3D(t3, x, y, z);
})";
        const int W = 13, H = 9, D = 5;
        std::mt19937 tr(41);
        // raw texel bytes for an element type
        // finiteOnly: no infinite halves — under cubic and anisotropic filtering an infinite
        // texel times a weight the host compiler rounds to 0 (unfused) or to a tiny value
        // (fused multiply-adds, e.g. aarch64 GCC) gives NaN or infinity on the CPU tier
        bool finiteOnly = false;
        auto texelsOf = [&](TextureElementType ty, size_t count, size_t& esize) {
            esize = ty == TextureElementType::FP16 || ty == TextureElementType::INT16 || ty == TextureElementType::UINT16 ? 2
                    : ty == TextureElementType::INT8 || ty == TextureElementType::UINT8 ? 1
                    : ty == TextureElementType::FLOAT64 ? 8 : 4;
            std::vector<uint8_t> b(count * esize);
            for (size_t k = 0; k < count; ++k) {
                if (ty == TextureElementType::FLOAT64) {
                    const double dv = std::uniform_real_distribution<double>(-50, 50)(tr);
                    std::memcpy(&b[k * 8], &dv, 8);
                } else if (ty == TextureElementType::FLOAT32) {
                    const float f = std::uniform_real_distribution<float>(-50, 50)(tr);
                    std::memcpy(&b[k * 4], &f, 4);
                } else if (ty == TextureElementType::FP16) {
                    // mostly normal halves, and every 7th a zero, subnormal, the smallest
                    // normal or an infinity (NaN would make the linear blends incomparable)
                    static const uint16_t kSpecial[] = {0x0000, 0x8000, 0x0001, 0x03ff, 0x8200, 0x0400, 0x7c00, 0xfc00};
                    uint16_t h = (uint16_t)(((tr() & 1u) << 15) | (0x2000u + tr() % 0x4000u));
                    if (k % 7 == 3) h = kSpecial[tr() % (finiteOnly ? 6 : 8)];   // the last two are ±inf
                    std::memcpy(&b[k * 2], &h, 2);
                } else {
                    for (size_t j = 0; j < esize; ++j) b[k * esize + j] = (uint8_t)tr();
                }
            }
            return b;
        };
        const TextureElementType types[] = {TextureElementType::FLOAT32, TextureElementType::FP16, TextureElementType::INT8,
                                            TextureElementType::INT16, TextureElementType::INT32, TextureElementType::UINT8,
                                            TextureElementType::UINT16, TextureElementType::UINT32};
        const TextureAddressMode modes[] = {TextureAddressMode::CLAMP, TextureAddressMode::WRAP, TextureAddressMode::MIRROR,
                                            TextureAddressMode::BORDER};
        const int n = 700;
        std::vector<uint32_t> coords(3 * n);
        size_t combos = 0, bad = 0;
        // every element type (double where the device has it), address mode, filter (point,
        // linear, cubic, anisotropic with 1–7 samples), coordinate kind; sRGB decoding on
        // half of the 8/16-bit unsigned textures
        const TextureElementType ttypes[] = {TextureElementType::FLOAT32, TextureElementType::FP16, TextureElementType::INT8,
                                             TextureElementType::INT16, TextureElementType::INT32, TextureElementType::UINT8,
                                             TextureElementType::UINT16, TextureElementType::UINT32, TextureElementType::FLOAT64};
        const TextureFilterMode filters[] = {TextureFilterMode::POINT, TextureFilterMode::LINEAR, TextureFilterMode::CUBIC,
                                             TextureFilterMode::ANISOTROPIC};
        std::string devName;
        fe::VulkanKernel::deviceAvailable(&devName);
        const bool fp64 = fe::VulkanKernel::compileSource(
            "extern \"C\" __global__ void d(double* a) { a[0] = a[0] * 2.0; }", "d", devName) != nullptr;
        for (int combo = 0; combo < 9 * 4 * 4 * 2; ++combo) {
            const TextureElementType ty = ttypes[combo % 9];
            if (ty == TextureElementType::FLOAT64 && !fp64) continue;
            const TextureAddressMode am = modes[(combo / 9) % 4];
            const TextureFilterMode fm = filters[(combo / 36) % 4];
            const bool linear = fm != TextureFilterMode::POINT, norm = combo / 144;
            TextureDescriptor desc;
            desc.addressMode = am;
            desc.filterMode = fm;
            desc.maxAnisotropy = 1 + (unsigned)(combo % 7);
            desc.srgbDecode = (combo / 9) % 2 && (ty == TextureElementType::UINT8 || ty == TextureElementType::UINT16);
            desc.elementType = ty;
            desc.normalizedCoords = norm;
            desc.borderColor = -7.25f;
            size_t es;
            finiteOnly = fm == TextureFilterMode::CUBIC || fm == TextureFilterMode::ANISOTROPIC;
            auto d1 = texelsOf(ty, W, es), d2 = texelsOf(ty, (size_t)W * H, es), d3 = texelsOf(ty, (size_t)W * H * D, es);
            finiteOnly = false;
            vgre::core::TextureId t1 = 0, t2 = 0, t3 = 0;
            CHECK(TextureManager::instance().createTexture(t1, d1.data(), W, 1, es, desc) == vgre::VGREResult::SUCCESS &&
                  TextureManager::instance().createTexture(t2, d2.data(), W, H, es, desc) == vgre::VGREResult::SUCCESS &&
                  TextureManager::instance().createTexture3D(t3, d3.data(), W, H, D, es, desc) == vgre::VGREResult::SUCCESS,
                  "texture creation");
            // coordinates in and well outside the texture (normalized: about −1 … 2)
            for (int i = 0; i < n; ++i)
                for (int a = 0; a < 3; ++a) {
                    const float span = norm ? 1.0f : (float)(a == 0 ? W : a == 1 ? H : D);
                    float v = std::uniform_real_distribution<float>(-span, 2.0f * span)(tr);
                    if (i % 5 == 0) v = std::floor(v) + (norm ? 0.0f : 0.5f);   // texel centres / edges
                    std::memcpy(&coords[(size_t)a * n + i], &v, 4);
                }
            Case c;
            c.name = "tx";
            c.src = src;
            c.block = {64, 1, 1};
            c.grid = {(uint32_t)((n + 63) / 64), 1, 1};
            c.bufs = {std::vector<uint32_t>((size_t)4 * n, 0), coords};
            c.isFloat = {true, true};
            c.scalars = {scalar((unsigned long long)t1), scalar((unsigned long long)t2), scalar((unsigned long long)t3), scalar(n)};
            c.order = {-1, -2, -3, 0, 1, -4};
            // point sampling is exact; linear blends in double where the device has it (then
            // equal up to how the host compiler contracts the CPU's multiply-adds), else in
            // float: within float's error relative to the largest texel the blend touches
            float maxAbs = std::fabs(desc.borderColor);
            for (const auto* dv : {&d1, &d2, &d3}) {
                for (size_t k = 0; k < dv->size() / es; ++k) {
                    float v;
                    switch (ty) {
                        case TextureElementType::FLOAT32: std::memcpy(&v, &(*dv)[k * 4], 4); break;
                        case TextureElementType::FLOAT64: { double q; std::memcpy(&q, &(*dv)[k * 8], 8); v = (float)q; break; }
                        case TextureElementType::FP16: { uint16_t h; std::memcpy(&h, &(*dv)[k * 2], 2); v = vgre::xla::f16_to_f32(h); break; }
                        case TextureElementType::INT8: v = (float)(int8_t)(*dv)[k]; break;
                        case TextureElementType::UINT8: v = (float)(*dv)[k]; break;
                        case TextureElementType::INT16: { int16_t q; std::memcpy(&q, &(*dv)[k * 2], 2); v = q; break; }
                        case TextureElementType::UINT16: { uint16_t q; std::memcpy(&q, &(*dv)[k * 2], 2); v = q; break; }
                        case TextureElementType::INT32: { int32_t q; std::memcpy(&q, &(*dv)[k * 4], 4); v = (float)q; break; }
                        default: { uint32_t q; std::memcpy(&q, &(*dv)[k * 4], 4); v = (float)q; break; }
                    }
                    if (std::isfinite(v)) maxAbs = std::max(maxAbs, std::fabs(v));
                }
            }
            // cubic and anisotropic sum up to 16 / 32 weighted samples; sRGB uses a float pow
            g_absTol = (fm == TextureFilterMode::LINEAR ? 8.0f : 64.0f) * 6e-8f * maxAbs;
            c.cmp = linear || desc.srgbDecode ? Cmp::Abs : Cmp::Exact;
            const int before = g_fail;
            runCase(c);
            ++combos;
            bad += g_fail != before;
            TextureManager::instance().destroyTexture(t1);
            TextureManager::instance().destroyTexture(t2);
            TextureManager::instance().destroyTexture(t3);
        }
        std::printf("texture      %zu type/mode/filter/coordinate combinations, %zu failing\n", combos, bad);
        CHECK(bad == 0, "texture combinations");
        {   // vector fetches (TextureManager::tex*Chan): float4 / float2 / int4 from float4,
            // float2 and scalar textures — nearest or filtered in float
            const char* vsrc = R"(
extern "C" __global__ void tv(cudaTextureObject_t t1, cudaTextureObject_t t2, cudaTextureObject_t t3,
                              float* out, const float* cx, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
  float x = cx[i], y = cx[n + i], z = cx[2 * n + i];
  float4 a = tex1D<float4>(t1, x);
  float4 b = tex2D<float4>(t2, x, y);
  float2 c = tex3D<float2>(t3, x, y, z);
  int4 d = tex2D<int4>(t2, x, y);
  out[i] = a.x; out[n + i] = a.y; out[2 * n + i] = a.w;
  out[3 * n + i] = b.x; out[4 * n + i] = b.y; out[5 * n + i] = b.z; out[6 * n + i] = b.w;
  out[7 * n + i] = c.x; out[8 * n + i] = c.y; out[9 * n + i] = (float)(d.x + d.z);
})";
            size_t vbad = 0, vcombos = 0;
            for (int combo = 0; combo < 3 * 4 * 2 * 2 * 4; ++combo) {
                const int chans = combo % 3 == 0 ? 4 : combo % 3 == 1 ? 2 : 1;   // texel float channels
                const TextureAddressMode am = modes[(combo / 3) % 4];
                const bool linear = (combo / 12) % 2, norm = (combo / 24) % 2;
            // the texel type and its largest value
            static const std::pair<TextureElementType, float> kTypes[] = {{TextureElementType::FLOAT32, 50.0f},
                {TextureElementType::FP16, 512.0f}, {TextureElementType::INT8, 128.0f}, {TextureElementType::UINT16, 65535.0f}};
            const TextureElementType ty = kTypes[combo / 48].first;
                TextureDescriptor desc;
                desc.addressMode = am;
                desc.filterMode = linear ? TextureFilterMode::LINEAR : TextureFilterMode::POINT;
                desc.normalizedCoords = norm;
                desc.borderColor = 3.5f;
            desc.elementType = ty;
                size_t es = 0;
                finiteOnly = true;
                auto d1 = texelsOf(ty, (size_t)W * chans, es), d2 = texelsOf(ty, (size_t)W * H * chans, es), d3 = texelsOf(ty, (size_t)W * H * D * chans, es);
                finiteOnly = false;
                vgre::core::TextureId t1 = 0, t2 = 0, t3 = 0;
                TextureManager::instance().createTexture(t1, d1.data(), W, 1, es * chans, desc);
                TextureManager::instance().createTexture(t2, d2.data(), W, H, es * chans, desc);
                TextureManager::instance().createTexture3D(t3, d3.data(), W, H, D, es * chans, desc);
                for (int i = 0; i < n; ++i)
                    for (int a = 0; a < 3; ++a) {
                        const float span = norm ? 1.0f : (float)(a == 0 ? W : a == 1 ? H : D);
                        const float v = std::uniform_real_distribution<float>(-span, 2.0f * span)(tr);
                        std::memcpy(&coords[(size_t)a * n + i], &v, 4);
                    }
                Case c;
                c.name = "tv";
                c.src = vsrc;
                // (a blend a rounding away from an integer may truncate to either side)
                if (linear) if (const size_t at = c.src.find("int4 d = tex2D<int4>"); at != std::string::npos) c.src.replace(at, 20, "float4 d = tex2D<float4>");
                c.block = {64, 1, 1};
                c.grid = {(uint32_t)((n + 63) / 64), 1, 1};
                c.bufs = {std::vector<uint32_t>((size_t)10 * n, 0), coords};
                c.isFloat = {true, true};
                c.scalars = {scalar((unsigned long long)t1), scalar((unsigned long long)t2), scalar((unsigned long long)t3), scalar(n)};
                c.order = {-1, -2, -3, 0, 1, -4};
                // point sampling is exact; the float bilinear blend agrees up to how the host
                // compiler contracts the CPU tier's multiply-adds (aarch64 GCC and clang-cl fuse
                // them; the GPU does not): within float's error of the largest texel
                g_absTol = 8.0f * 6e-8f * std::max(std::fabs(desc.borderColor), kTypes[combo / 48].second);
                c.cmp = linear ? Cmp::Abs : Cmp::Exact;
                const int before = g_fail;
                runCase(c);
                ++vcombos;
                vbad += g_fail != before;
                TextureManager::instance().destroyTexture(t1);
                TextureManager::instance().destroyTexture(t2);
                TextureManager::instance().destroyTexture(t3);
            }
            std::printf("texture      %zu vector-fetch channel/mode/filter/coordinate combinations, %zu failing\n", vcombos, vbad);
        }
        {   // surfaces: surf2Dread<float> of every element type (inside and outside the
            // surface: 0), surf2Dwrite of in-range values (half rounds to nearest even,
            // integers truncate) by neighbouring threads into sub-word elements, writes
            // outside the surface ignored
            using vgre::core::SurfaceId;
            const char* ssrc = R"(
extern "C" __global__ void sf(cudaSurfaceObject_t src, cudaSurfaceObject_t dst, float* out, int w, int h, int uns, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
  int x = i % (w + 4) - 2, y = i / (w + 4) - 2;   // a 2-element margin outside the surface
  out[i] = surf2Dread<float>(src, x, y);
  float v = uns ? (float)((i * 37) % 200) + 0.75f : (float)((i * 37) % 200) - 100.25f;
  // float / half surfaces: exact float values (an integer times a power of two — no
  // multiply-add a fast-math GPU compiler could fuse) that half must round
  if (uns == 2) v = (float)((i * 1234567) % 9999991 - 5000000) * 0.0009765625f;
  if (uns == 3) v = (float)i * 2.0e7f + 0.5f;      // unsigned 32-bit: up to 3.7e9 (≥ 2^31)
  surf2Dwrite(v, dst, x, y);
})";
            const int SW = 13, SH = 7, sn = (SW + 4) * (SH + 4);
            size_t sbad = 0, scombos = 0;
            for (TextureElementType ty : types) {
                size_t es;
                std::vector<uint8_t> a = texelsOf(ty, (size_t)SW * SH, es), b = texelsOf(ty, (size_t)SW * SH, es);
                std::vector<uint8_t> a2 = a, b2 = b;
                SurfaceId sa = 0, sb = 0, sa2 = 0, sb2 = 0;
                TextureManager::instance().createSurface(sa, a.data(), SW, SH, es, ty);
                TextureManager::instance().createSurface(sb, b.data(), SW, SH, es, ty);
                TextureManager::instance().createSurface(sa2, a2.data(), SW, SH, es, ty);
                TextureManager::instance().createSurface(sb2, b2.data(), SW, SH, es, ty);
                const int uns = ty == TextureElementType::FLOAT32 || ty == TextureElementType::FP16 ? 2
                                : ty == TextureElementType::UINT32 ? 3
                                : ty == TextureElementType::UINT8 || ty == TextureElementType::UINT16 ? 1 : 0;
                std::string err;
                auto gk = fe::VulkanKernel::compileSource(ssrc, "sf", err);
                auto ck = fe::CompiledKernel::compileSource(ssrc, "sf", err);
                CHECK(gk && ck, "surface kernel compiles: " + err);
                if (!gk || !ck) break;
                std::vector<float> og(sn, -1.0f), oc(sn, -2.0f);
                Arena arena;
                arena.add(og.data(), og.size() * 4);
                int ww = SW, hh = SH, un = uns, nn = sn;
                unsigned long long ha = sa, hb = sb, ha2 = sa2, hb2 = sb2;
                float* pg = og.data();
                float* pcp = oc.data();
                void* ga[] = {&ha, &hb, &pg, &ww, &hh, &un, &nn};
                void* ca[] = {&ha2, &hb2, &pcp, &ww, &hh, &un, &nn};
                std::string why;
                CHECK(gk->launch({(uint32_t)((sn + 63) / 64), 1, 1}, {64, 1, 1}, ga, 7, arena.resolver(), &why), "surface GPU launch: " + why);
                CHECK(ck->launch({(uint32_t)((sn + 63) / 64), 1, 1}, {64, 1, 1}, ca, 7), "surface CPU launch");
                bool same = std::memcmp(og.data(), oc.data(), og.size() * 4) == 0 && b == b2 && a == a2;
                if (!same) {
                    for (int i = 0; i < sn && i < 100000; ++i)
                        if (std::memcmp(&og[i], &oc[i], 4)) { std::printf("  surface type %d read [%d]: gpu %g cpu %g\n", (int)ty, i, og[i], oc[i]); break; }
                    for (size_t k = 0; k < b.size(); ++k)
                        if (b[k] != b2[k]) { std::printf("  surface type %d write byte %zu: gpu %02x cpu %02x\n", (int)ty, k, b[k], b2[k]); break; }
                }
                ++scombos;
                sbad += !same;
                for (SurfaceId id : {sa, sb, sa2, sb2}) TextureManager::instance().destroySurface(id);
            }
            std::printf("texture      %zu surface element types, %zu failing\n", scombos, sbad);
            CHECK(sbad == 0 && scombos == 8, "surfaces: GPU reads and writes == CPU tier");
        }
        {   // layered, cubemap and LOD fetches on textures without mip levels:
            // tex1DLayered, tex2DLayered, texCubemap, texCubemapLayered, tex2DLod,
            // tex2DLayeredLod — layers out of range clamp, a zero cube direction gives
            // the border colour
            const char* lsrc = R"(
extern "C" __global__ void tl(cudaTextureObject_t t1, cudaTextureObject_t t2, cudaTextureObject_t tc,
                              cudaTextureObject_t tca, float* out, const float* cx, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
  float x = cx[i], y = cx[n + i], z = cx[2 * n + i];
  int li = i % 6 - 1;
  out[i] = tex1DLayered(t1, x, li);
  out[n + i] = tex2DLayered(t2, x, y, li);
  out[2 * n + i] = texCubemap(tc, x - 0.5f, y - 0.5f, z - 0.5f);
  out[3 * n + i] = texCubemapLayered(tca, z - 0.5f, x - 0.5f, y - 0.5f, i % 2);
  out[4 * n + i] = tex2DLod(t2, x, y, 0.5f);
  out[5 * n + i] = tex2DLayeredLod(t2, x, y, li, 0.0f);
})";
            const int LW = 9, LH = 7, LL = 4, CS = 5;
            size_t lbad = 0, lcombos = 0;
            const TextureElementType ltypes[] = {TextureElementType::FLOAT32, TextureElementType::FP16, TextureElementType::INT16};
            for (int combo = 0; combo < 3 * 4 * 2 * 2; ++combo) {
                const TextureElementType ty = ltypes[combo % 3];
                const TextureAddressMode am = modes[(combo / 3) % 4];
                const bool linear = (combo / 12) % 2, norm = combo / 24;
                TextureDescriptor desc;
                desc.addressMode = am;
                desc.filterMode = linear ? TextureFilterMode::LINEAR : TextureFilterMode::POINT;
                desc.elementType = ty;
                desc.normalizedCoords = norm;
                desc.borderColor = -1.5f;
                size_t es;
                auto d1 = texelsOf(ty, (size_t)LW * LL, es), d2 = texelsOf(ty, (size_t)LW * LH * LL, es);
                auto dc = texelsOf(ty, (size_t)CS * CS * 6, es), dca = texelsOf(ty, (size_t)CS * CS * 12, es);
                vgre::core::TextureId t1 = 0, t2 = 0, tc = 0, tca = 0;
                TextureManager::instance().createTexture(t1, d1.data(), LW, 1, es, desc, LL);
                TextureManager::instance().createTexture(t2, d2.data(), LW, LH, es, desc, LL);
                TextureManager::instance().createTexture(tc, dc.data(), CS, CS, es, desc, 6);
                TextureManager::instance().createTexture(tca, dca.data(), CS, CS, es, desc, 12);
                for (int i = 0; i < n; ++i)
                    for (int a = 0; a < 3; ++a) {
                        const float span = norm ? 1.0f : (float)(a == 0 ? LW : LH);
                        float v = std::uniform_real_distribution<float>(-0.5f * span, 1.5f * span)(tr);
                        if (i % 97 == 0) v = 0.5f;   // a zero cube direction (all three 0.5 − 0.5)
                        std::memcpy(&coords[(size_t)a * n + i], &v, 4);
                    }
                Case c;
                c.name = "tl";
                c.src = lsrc;
                c.block = {64, 1, 1};
                c.grid = {(uint32_t)((n + 63) / 64), 1, 1};
                c.bufs = {std::vector<uint32_t>((size_t)6 * n, 0), coords};
                c.isFloat = {true, true};
                c.scalars = {scalar((unsigned long long)t1), scalar((unsigned long long)t2), scalar((unsigned long long)tc),
                             scalar((unsigned long long)tca), scalar(n)};
                c.order = {-1, -2, -3, -4, 0, 1, -5};
                // layered and cubemap blends are float on both tiers; tex2DLod blends in double
                // (float on a device without it): within float's error of the largest texel
                float maxAbs = 1.5f;
                for (const auto* dv : {&d2}) for (size_t k = 0; k < dv->size() / es; ++k) {
                    float v;
                    if (ty == TextureElementType::FLOAT32) std::memcpy(&v, &(*dv)[k * 4], 4);
                    else if (ty == TextureElementType::FP16) { uint16_t hh; std::memcpy(&hh, &(*dv)[k * 2], 2); v = vgre::xla::f16_to_f32(hh); }
                    else { int16_t q; std::memcpy(&q, &(*dv)[k * 2], 2); v = q; }
                    if (std::isfinite(v)) maxAbs = std::max(maxAbs, std::fabs(v));
                }
                g_absTol = 8.0f * 6e-8f * maxAbs;
                c.cmp = Cmp::Abs;
                const int before = g_fail;
                runCase(c);
                ++lcombos;
                lbad += g_fail != before;
                for (auto id : {t1, t2, tc, tca}) TextureManager::instance().destroyTexture(id);
            }
            std::printf("texture      %zu layered/cubemap/LOD type/mode/filter/coordinate combinations, %zu failing\n", lcombos, lbad);
            {   // mipmapped textures sampled at a LOD: tex2DLod on a mip chain and
                // tex2DLayeredLod on a layered mip chain — LODs below, between, at and past the
                // levels — and tex2D of the same texture (its base level)
                const char* msrc = R"(
extern "C" __global__ void tm(cudaTextureObject_t t, cudaTextureObject_t tl, float* out, const float* cx, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
  float x = cx[i], y = cx[n + i], lod = cx[2 * n + i];
  out[i] = tex2DLod(t, x, y, lod);
  out[n + i] = tex2DLayeredLod(tl, x, y, i % 4 - 1, lod);
  out[2 * n + i] = tex2D(t, x, y);
})";
                const int MW = 16, MH = 8, ML = 4, MLAY = 3;
                size_t mbad = 0, mcombos = 0;
                for (int combo = 0; combo < 4 * 2 * 2; ++combo) {
                    TextureDescriptor md;
                    md.addressMode = modes[combo % 4];
                    md.filterMode = (combo / 4) % 2 ? TextureFilterMode::LINEAR : TextureFilterMode::POINT;
                    md.normalizedCoords = combo / 8;
                    md.borderColor = 2.25f;
                    vgre::core::TextureId tm = 0, tml = 0;
                    CHECK(TextureManager::instance().createMipmappedArray(tm, MW, MH, 4, ML, md) == vgre::VGREResult::SUCCESS &&
                          TextureManager::instance().createMipmappedLayeredArray(tml, MW, MH, 4, ML, MLAY, md) == vgre::VGREResult::SUCCESS,
                          "mipmapped arrays");
                    std::uniform_real_distribution<float> U(-30, 30);
                    for (unsigned l = 0; l < (unsigned)ML; ++l) {
                        const size_t cnt = (size_t)std::max(1, MW >> l) * std::max(1, MH >> l);
                        float* p0 = static_cast<float*>(TextureManager::instance().getMipmapLevelData(tm, l));
                        for (size_t k = 0; k < cnt; ++k) p0[k] = U(tr);
                        for (unsigned a = 0; a < (unsigned)MLAY; ++a) {
                            float* pl = static_cast<float*>(TextureManager::instance().getMipmappedLayeredLevelData(tml, a, l));
                            for (size_t k = 0; k < cnt; ++k) pl[k] = U(tr);
                        }
                    }
                    const bool mnorm = md.normalizedCoords;
                    for (int q = 0; q < n; ++q) {
                        float x = std::uniform_real_distribution<float>(mnorm ? -0.5f : -8.0f, mnorm ? 1.5f : 24.0f)(tr);
                        float y = std::uniform_real_distribution<float>(mnorm ? -0.5f : -4.0f, mnorm ? 1.5f : 12.0f)(tr);
                        float lod = std::uniform_real_distribution<float>(-1.0f, (float)ML + 1.0f)(tr);
                        if (q % 5 == 0) lod = std::floor(lod) + (q % 10 == 0 ? 0.0f : 5e-6f);   // whole and near-whole LODs
                        std::memcpy(&coords[(size_t)q], &x, 4);
                        std::memcpy(&coords[(size_t)n + q], &y, 4);
                        std::memcpy(&coords[(size_t)2 * n + q], &lod, 4);
                    }
                    Case c;
                    c.name = "tm";
                    c.src = msrc;
                    c.block = {64, 1, 1};
                    c.grid = {(uint32_t)((n + 63) / 64), 1, 1};
                    c.bufs = {std::vector<uint32_t>((size_t)3 * n, 0), coords};
                    c.isFloat = {true, true};
                    c.scalars = {scalar((unsigned long long)tm), scalar((unsigned long long)tml), scalar(n)};
                    c.order = {-1, -2, 0, 1, -3};
                    g_absTol = 8.0f * 6e-8f * 30.0f;   // within float's error of the largest texel
                    c.cmp = Cmp::Abs;
                    const int before = g_fail;
                    runCase(c);
                    ++mcombos;
                    mbad += g_fail != before;
                    TextureManager::instance().destroyTexture(tm);
                    TextureManager::instance().destroyTexture(tml);
                }
                std::printf("texture      %zu mipmapped mode/filter/coordinate combinations, %zu failing\n", mcombos, mbad);
            }
        }
        {   // without shaderFloat64 a double texture is declined, memory untouched (with it, the
            // combinations above sample double textures)
            TextureDescriptor desc;
            desc.elementType = TextureElementType::FLOAT64;
            std::vector<double> img((size_t)W * H * D, 1.0);
            vgre::core::TextureId tc = 0;
            TextureManager::instance().createTexture3D(tc, img.data(), W, H, D, 8, desc);
            std::string err;
            auto gk = fe::VulkanKernel::compileSource(src, "tx", err);
            std::vector<float> out((size_t)4 * n, 5.0f), cxs((size_t)3 * n, 0.5f);
            Arena arena;
            arena.add(out.data(), out.size() * 4);
            arena.add(cxs.data(), cxs.size() * 4);
            unsigned long long h = tc;
            float* po = out.data();
            const float* pc = cxs.data();
            int nn = n;
            void* a[] = {&h, &h, &h, &po, &pc, &nn};
            std::string why;
            const bool ran = gk && gk->launch({1, 1, 1}, {64, 1, 1}, a, 6, arena.resolver(), &why);
            if (fp64) CHECK(ran, "a double texture runs where the device has shaderFloat64: " + why);
            else CHECK(!ran && why.find("shaderFloat64") != std::string::npos && out[0] == 5.0f,
                       "a double texture is declined to the CPU tiers without shaderFloat64: " + why);
            TextureManager::instance().destroyTexture(tc);
        }
    }
    {   // double precision, where the device has shaderFloat64
        const char* src = "extern \"C\" __global__ void daxpy(double a, const double* x, double* y, int n) {"
                          " int i = blockIdx.x * blockDim.x + threadIdx.x;"
                          " if (i < n) y[i] = fma(a, x[i], y[i]) + sqrt(fabs(x[i])) * 0.25 - floor(y[i]); }";
        std::string err;
        auto gk = fe::VulkanKernel::compileSource(src, "daxpy", err);
        if (!gk) {
            std::printf("daxpy        not on this device: %s\n", err.c_str());
            CHECK(err.find("shaderFloat64") != std::string::npos, "double is only rejected for missing fp64: " + err);
        } else {
            auto ck = fe::CompiledKernel::compileSource(src, "daxpy", err);
            const int n = 5000;
            std::vector<double> x(n), yg(n), yc(n);
            std::uniform_real_distribution<double> U(-3, 3);
            for (int i = 0; i < n; ++i) { x[i] = U(rng); yg[i] = yc[i] = U(rng); }
            Arena arena;
            arena.add(x.data(), n * 8);
            arena.add(yg.data(), n * 8);
            double a = 1.25;
            int nn = n;
            double *px = x.data(), *pg = yg.data(), *pc = yc.data();
            void* ga[] = {&a, &px, &pg, &nn};
            void* ca[] = {&a, &px, &pc, &nn};
            std::string why;
            CHECK(gk->launch({(n + 127) / 128, 1, 1}, {128, 1, 1}, ga, 4, arena.resolver(), &why), "daxpy GPU: " + why);
            CHECK(ck && ck->launch({(n + 127) / 128, 1, 1}, {128, 1, 1}, ca, 4), "daxpy CPU");
            size_t bad = 0;
            for (int i = 0; i < n; ++i) bad += std::fabs(yg[i] - yc[i]) > 1e-12 * (1.0 + std::fabs(yc[i]));
            std::printf("daxpy        %d values, %zu mismatches\n", n, bad);
            CHECK(bad == 0, "daxpy GPU == CPU");
        }
    }
    {   // Pointers into one allocation share a GPU buffer; declined launches leave memory untouched.
        const char* src = "extern \"C\" __global__ void inc(float* a, float* b, int n) {"
                          " int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) { a[i] += 1.0f; b[i] += 2.0f; } }";
        std::string err;
        auto gk = fe::VulkanKernel::compileSource(src, "inc", err);
        CHECK(gk != nullptr, "inc compiles: " + err);
        if (gk) {
            std::vector<float> buf(256, 1.0f);
            Arena arena;
            arena.add(buf.data(), buf.size() * 4);
            float* p = buf.data();
            int n = 64;
            std::string why;
            std::vector<float> other(64, 3.0f);
            float* r = other.data();   // not in the arena
            void* unknown[] = {&p, &r, &n};
            CHECK(!gk->launch({1, 1, 1}, {64, 1, 1}, unknown, 3, arena.resolver(), &why), "unknown pointers are declined");
            float* mis = (float*)((char*)buf.data() + 2);
            void* misaligned[] = {&p, &mis, &n};
            CHECK(!gk->launch({1, 1, 1}, {64, 1, 1}, misaligned, 3, arena.resolver(), &why), "misaligned pointers are declined");
            float* s = buf.data() + 128;
            void* fine[] = {&p, &s, &n};
            CHECK(!gk->launch({1, 1, 1}, {1u << 20, 1, 1}, fine, 3, arena.resolver(), &why), "over-limit block is declined");
            bool untouched = true;
            for (float v : buf) untouched &= v == 1.0f;
            CHECK(untouched && other[0] == 3.0f, "declined launches do not modify memory");
            CHECK(gk->launch({1, 1, 1}, {64, 1, 1}, fine, 3, arena.resolver(), &why), "two pointers into one allocation: " + why);
            CHECK(buf[0] == 2.0f && buf[63] == 2.0f && buf[64] == 1.0f && buf[128] == 3.0f && buf[191] == 3.0f &&
                  buf[192] == 1.0f, "sub-ranges of one allocation are updated exactly");
            float* q = buf.data() + 32;   // overlapping: a[i] and b[i-32] are the same element
            n = 32;
            void* overlap[] = {&p, &q, &n};
            CHECK(gk->launch({1, 1, 1}, {32, 1, 1}, overlap, 3, arena.resolver(), &why), "overlapping pointers run: " + why);
            CHECK(buf[0] == 3.0f && buf[31] == 3.0f && buf[32] == 4.0f && buf[63] == 4.0f && buf[64] == 1.0f,
                  "disjoint per-thread elements through overlapping pointers");
        }
    }
    {   // Emulated 64-bit integers (Apple GPUs, devices without shaderInt64): the SPIR-V
        // declares no 64-bit integer type and no Int64 capability — loops included — and
        // compiles even for a device without shaderInt64; 64-bit atomic statements that
        // can split are two 32-bit atomics, the rest run under a spin lock (as every 64-bit
        // atomic does on a device without 64-bit atomics for that memory)
        auto emitFor = [](const char* src, bool emulate, fe::SpirvKernel& sk, std::string& err) {
            auto pr = fe::parse(src);
            if (!pr.ok) { err = pr.error; return false; }
            fe::SpirvTarget t;
            t.block = {64, 1, 1};
            t.int64 = !emulate;
            t.int64Emulated = emulate;
            return fe::emitSpirv(*pr.module, *pr.module->kernels.front(), t, sk, err);
        };
        // OpTypeInt 64 (opcode 21, width word 64) / OpCapability Int64 (17, 11) in the words
        auto has64 = [](const fe::SpirvKernel& sk) {
            for (size_t i = 5; i < sk.words.size();) {
                const uint32_t op = sk.words[i] & 0xffff, len = sk.words[i] >> 16;
                if (len == 0) break;
                if (op == 21 && i + 2 < sk.words.size() && sk.words[i + 2] == 64) return true;
                if (op == 17 && i + 1 < sk.words.size() && sk.words[i + 1] == 11) return true;
                i += len;
            }
            return false;
        };
        const char* loop = "extern \"C\" __global__ void k(long long* o, int n) {"
                           " long long a = 0; for (int i = 0; i < n; ++i) a += (long long)i * 3 / (n | 1); o[0] = a >> 2; }";
        const char* atom = "extern \"C\" __global__ void k(unsigned long long* o) { atomicAdd(o, 1ull); }";
        const char* atomMax = "extern \"C\" __global__ void k(unsigned long long* o) { atomicMax(o, 1ull); }";
        const char* atomOld = "extern \"C\" __global__ void k(unsigned long long* o) { o[1] = atomicAdd(o, 1ull); }";
        const char* atomMix = "extern \"C\" __global__ void k(unsigned long long* o) { atomicAdd(o, 1ull); atomicMax(o, 5ull); }";
        // count of an opcode in the module
        auto ops = [](const fe::SpirvKernel& sk, uint32_t want) {
            size_t c = 0;
            for (size_t i = 5; i < sk.words.size();) {
                const uint32_t op = sk.words[i] & 0xffff, len = sk.words[i] >> 16;
                if (len == 0) break;
                c += op == want;
                i += len;
            }
            return c;
        };
        fe::SpirvKernel native, emulated, at, am, ao, ax;
        std::string e1, e2, e3, e4, e5, e6;
        CHECK(emitFor(loop, false, native, e1) && has64(native), "native: 64-bit integer types: " + e1);
        CHECK(emitFor(loop, true, emulated, e2) && !has64(emulated), "emulated: no 64-bit integer type or capability: " + e2);
        CHECK(emitFor(atom, true, at, e3) && !has64(at) && at.lockBinding < 0 && ops(at, 234) == 2,
              "emulated: a 64-bit atomicAdd statement is two 32-bit atomics, no lock: " + e3);
        CHECK(emitFor(atomMax, true, am, e4) && !has64(am) && am.lockBinding >= 0 && ops(am, 230) == 1,
              "emulated: a 64-bit atomicMax runs under a lock (one compare-and-swap): " + e4);
        CHECK(emitFor(atomOld, true, ao, e5) && !has64(ao) && ao.lockBinding >= 0 && ops(ao, 234) == 0,
              "emulated: a 64-bit atomicAdd whose value is used runs under a lock: " + e5);
        CHECK(emitFor(atomMix, true, ax, e6) && ax.lockBinding >= 0 && ops(ax, 234) == 0 && ops(ax, 230) == 2,
              "emulated: with a locked atomic in the kernel, the add statement is locked too: " + e6);
        // each lock attempt is made by one elected lane of the subgroup (Apple GPUs hang when
        // lanes of one subgroup spin against each other): one OpGroupNonUniformElect per CAS
        CHECK(ops(am, 333) == 1 && ops(ax, 333) == 2 && ops(at, 333) == 0,
              "locked atomics: one elected lane of a subgroup tries the lock at a time");
        {   // native 64-bit integers without 64-bit atomics for __shared__ / global memory:
            // locked, no Int64Atomics capability (17, 12); with them: native atomics
            const char* sh = "extern \"C\" __global__ void k(unsigned long long* o) {"
                             " __shared__ unsigned long long s; if (threadIdx.x == 0) s = 0; __syncthreads();"
                             " atomicMax(&s, (unsigned long long)threadIdx.x); __syncthreads(); if (threadIdx.x == 0) o[0] = s; }";
            auto cap = [](const fe::SpirvKernel& sk, uint32_t c) {
                for (size_t i = 5; i < sk.words.size();) {
                    const uint32_t op = sk.words[i] & 0xffff, len = sk.words[i] >> 16;
                    if (len == 0) break;
                    if (op == 17 && sk.words[i + 1] == c) return true;
                    i += len;
                }
                return false;
            };
            for (int has = 0; has < 2; ++has)
                for (const char* src : {sh, atomMax}) {
                    auto pr = fe::parse(src);
                    fe::SpirvTarget t;
                    t.block = {64, 1, 1};
                    t.int64 = true;
                    t.atomic64 = t.atomic64Shared = has != 0;
                    fe::SpirvKernel sk;
                    std::string er;
                    const bool ok = pr.ok && fe::emitSpirv(*pr.module, *pr.module->kernels.front(), t, sk, er);
                    CHECK(ok && (sk.lockBinding >= 0) == !has && cap(sk, 12) == (has != 0),
                          std::string("native 64-bit integers ") + (has ? "with" : "without") + " 64-bit atomics: " +
                              (has ? "native atomics" : "locked") + ": " + er);
                }
        }
    }
    {   // Kernels outside the GPU subset are rejected with a reason.
        std::string err;
        CHECK(!fe::VulkanKernel::compileSource(
                  "extern \"C\" __global__ void k(float* a, float* b, int s) { float* q = a; if (s) q = b; q[0] = 1.0f; }", "k", err),
              "a pointer re-pointed at another buffer is rejected");
        CHECK(!err.empty(), "rejection carries a reason");
        CHECK(!fe::VulkanKernel::compileSource(
                  "extern \"C\" __global__ void k(int* a) { printf(\"%p\\n\", a); }", "k", err),
              "printf of a pointer (a GPU buffer offset, not an address) is rejected");
    }

    {   // Engine route: VGRE_EXEC_BACKEND=vulkan registers the GPU tier and runs launches on it.
#if defined(_WIN32)
        _putenv_s("VGRE_EXEC_BACKEND", "vulkan");
#else
        setenv("VGRE_EXEC_BACKEND", "vulkan", 1);
#endif
        CHECK(vgre_init() == VGRE_SUCCESS, "vgre_init");
        const char* src = "extern \"C\" __global__ void vk_scale(float* y, const float* x, float s, int n) {"
                          " int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) y[i] = x[i] * s; }";
        uint64_t kid = 0;
        CHECK(vgre_register_kernel("vk_scale", src, &kid) == VGRE_SUCCESS, "register");
        CHECK(vgre::core::RuntimeEngine::instance().backendKernelTierByName("vk_scale") == 4,
              "the kernel is on the Vulkan tier");
        const int n = 1000;
        void *dx = nullptr, *dy = nullptr;
        CHECK(vgre_malloc(&dx, n * 4) == VGRE_SUCCESS && vgre_malloc(&dy, n * 4) == VGRE_SUCCESS, "malloc");
        if (dx && dy) {
            // device memory through the API only (CUDA's rule: it may be resident on the GPU)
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
            bool ok = true;
            vgre_memcpy(hy.data(), dy, n * 4, VGRE_MEMCPY_DEVICE_TO_HOST);
            for (int i = 0; i < n; ++i) ok &= hy[i] == 0.5f * (float)i;
            CHECK(ok, "engine launch on the GPU computes y = 0.5 x");
            vgre_free(dx);
            vgre_free(dy);
        }
        vgre_shutdown();
    }

    {   // Exact-math mode, operation by operation, bit for bit against the host's IEEE float:
        // +, −, × (including subnormal operands and results, overflow, infinities, NaN) on
        // every device; correctly rounded division and square root where the device has
        // shaderFloat64 (declined elsewhere) — ties to even, subnormal quotients, overflow
        // to infinity, zero / infinite / NaN operands
        const char* esrc = "extern \"C\" __global__ void ex(float* o, const float* a, const float* b, int n) {"
                           " int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;"
                           " o[i] = a[i] * b[i]; o[n + i] = a[i] + b[i]; o[2 * n + i] = a[i] - b[i] * 0.5f; }";
        const char* dsrc = "extern \"C\" __global__ void exd(float* o, const float* a, const float* b, int n) {"
                           " int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;"
                           " o[i] = a[i] / b[i]; o[n + i] = sqrtf(a[i]); }";
        const int n = 1 << 18;
        std::mt19937 er(77);
        std::vector<float> a(n), b(n);
        auto pick = [&](std::vector<float>& v) {
            for (int i = 0; i < n; ++i) {
                uint32_t bits = er();
                // categories drawn independently for a and b: every pairing occurs
                switch (er() % 8) {
                    case 0: bits &= 0x807fffffu; break;                                   // subnormal
                    case 1: bits = (bits & 0x80ffffffu) | 0x00800000u; break;              // near the smallest normal
                    case 2: bits = (bits & 0x80ffffffu) | 0x7e800000u; break;              // near overflow
                    case 3: { const uint32_t sp[] = {0, 0x80000000u, 0x7f800000u, 0xff800000u, 0x7fc00000u, 0x3f800000u, 0x40400000u, 0x00000001u};
                              bits = sp[er() % 8]; break; }
                    default: break;                                                       // anything
                }
                std::memcpy(&v[i], &bits, 4);
            }
        };
        pick(a);
        pick(b);
        for (int i = 0; i < n; i += 9) b[i] = 2.0f;   // halving: ties in the subnormals
        auto runExact = [&](const char* src, const char* name, int outs, std::vector<float>& out, std::string& err) {
            auto gk = fe::VulkanKernel::compileSource(src, name, err, /*exactMath=*/true);
            if (!gk) return false;
            out.assign((size_t)outs * n, -7.0f);
            Arena arena;
            arena.add(out.data(), out.size() * 4);
            arena.add(a.data(), a.size() * 4);
            arena.add(b.data(), b.size() * 4);
            float* po = out.data();
            const float* pa = a.data();
            const float* pb = b.data();
            int nn = n;
            void* args[] = {&po, &pa, &pb, &nn};
            std::string why;
            const bool ok = gk->launch({(uint32_t)(n / 256), 1, 1}, {256, 1, 1}, args, 4, arena.resolver(), &why);
            CHECK(ok, std::string(name) + " exact launch: " + why);
            return ok;
        };
        auto same = [](float x, float y) {   // bit-identical, any NaN matching any NaN
            if (std::isnan(x) || std::isnan(y)) return std::isnan(x) && std::isnan(y);
            return std::memcmp(&x, &y, 4) == 0;
        };
        std::vector<float> out;
        std::string err;
        size_t bad = 0;
        const bool exactFloat = runExact(esrc, "ex", 3, out, err);
        if (!exactFloat && err.find("subnormals") != std::string::npos) {
            std::printf("exact        float arithmetic declined on this device: %s\n", err.c_str());
        } else if (exactFloat) {
            for (int i = 0; i < n; ++i) {
                volatile float h = b[i] * 0.5f;
                const float want[3] = {a[i] * b[i], a[i] + b[i], a[i] - h};
                for (int k = 0; k < 3; ++k)
                    if (!same(out[(size_t)k * n + i], want[k]) && bad++ < 3)
                        std::printf("  ex op %d: %a op %a: gpu %a cpu %a\n", k, a[i], b[i], out[(size_t)k * n + i], want[k]);
            }
            std::printf("exact        +, -, *: %d operand pairs, %zu mismatches\n", n, bad);
            CHECK(bad == 0, "exact-math +, -, * are the host's IEEE results (subnormals included)");
        } else {
            CHECK(false, "exact-math +, -, * compile: " + err);
        }
        err.clear();
        // Selects between float constants and zero keep the zero's sign: Mesa (ANV,
        // lavapipe) rewrote c ? -1.0f : 0.0f to -(float)c, -0 where +0 is due, through ?:,
        // if / else, variables and integer zeros used as floats alike, until zero literals
        // became opaque reads
        const char* zsrc = "extern \"C\" __global__ void exz(float* o, const float* a, const float* b, int n) {"
                           " int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return; float x = a[i];"
                           " o[i] = x < 0.0f ? -1.0f : 0.0f; o[n + i] = x > 0.0f ? 0.0f : -1.0f;"
                           " float y; if (x < 0.0f) y = -1.0f; else y = 0.0f; o[2 * n + i] = y;"
                           " o[3 * n + i] = x < 0.0f ? -1 : 0; o[4 * n + i] = x < 0.0f ? 1.0f : -0.0f;"
                           " o[5 * n + i] = x > 0.0f ? 1.0f : (x < 0.0f ? -1.0f : 0.0f);"
                           " float z = 0; o[6 * n + i] = x < 0.0f ? -1.0f : 0; o[7 * n + i] = x < 0.0f ? -1.0f : z; }";
        if (exactFloat) {
            const bool zok = runExact(zsrc, "exz", 8, out, err);
            CHECK(zok, "exact-math signed-zero selects compile: " + err);
            bad = 0;
            for (int i = 0; zok && i < n; ++i) {
                const float x = a[i];
                float y;
                if (x < 0.0f) y = -1.0f; else y = 0.0f;
                const float want[8] = {x < 0.0f ? -1.0f : 0.0f, x > 0.0f ? 0.0f : -1.0f, y, (float)(x < 0.0f ? -1 : 0),
                                       x < 0.0f ? 1.0f : -0.0f, x > 0.0f ? 1.0f : (x < 0.0f ? -1.0f : 0.0f),
                                       x < 0.0f ? -1.0f : 0.0f, x < 0.0f ? -1.0f : 0.0f};
                for (int k = 0; k < 8; ++k)
                    if (std::memcmp(&out[(size_t)k * n + i], &want[k], 4) != 0 && bad++ < 3)
                        std::printf("  exz case %d: x %a: gpu %a cpu %a\n", k, x, out[(size_t)k * n + i], want[k]);
            }
            std::printf("exact        signed-zero selects: %d inputs x 8 forms, %zu mismatches\n", n, bad);
            CHECK(bad == 0, "exact-math selects between constants and zero keep the zero's sign");
        }
        err.clear();
        // correctly rounded in integer arithmetic: needs neither double precision nor kept
        // subnormals, so every device runs it
        const bool exactDiv = runExact(dsrc, "exd", 2, out, err);
        if (exactDiv) {
            bad = 0;
            for (int i = 0; i < n; ++i) {
                const float want[2] = {a[i] / b[i], std::sqrt(a[i])};
                for (int k = 0; k < 2; ++k)
                    if (!same(out[(size_t)k * n + i], want[k]) && bad++ < 3)
                        std::printf("  exd op %d: %a, %a: gpu %a cpu %a\n", k, a[i], b[i], out[(size_t)k * n + i], want[k]);
            }
            std::printf("exact        /, sqrt: %d operand pairs, %zu mismatches\n", n, bad);
            CHECK(bad == 0, "exact-math / and sqrtf are correctly rounded");
        } else {
            CHECK(false, "exact-math / and sqrtf compile on every device: " + err);
        }
    }

    {   // Automatic GPU selection (VGRE_EXEC_BACKEND=auto here; unset, on a hardware GPU): an
        // exact kernel gets an exact-math GPU tier; per launch size the first launch runs on
        // the CPU, the second on the GPU, later ones on the faster — every result bit-identical.
        // Division and sqrtf are exact (integer arithmetic); an inexact kernel (expf) or one
        // using an atomic's returned value stays on the CPU tiers (0), or in an LLVM build on
        // the LLVM JIT (not a backend kernel: -1).
        setEnv("VGRE_EXEC_BACKEND", "auto");
        CHECK(vgre_init() == VGRE_SUCCESS, "vgre_init (auto)");
        auto& eng = vgre::core::RuntimeEngine::instance();
        const char* fexact = "extern \"C\" __global__ void au_exact(float* y, const float* x, const float* z, int n) {"
                             " int i = blockIdx.x * blockDim.x + threadIdx.x;"
                             " if (i < n) y[i] = x[i] * z[i] + x[i] * 3.0f - z[i] * x[i] * 0.5f; }";
        // a device that may flush float subnormals runs only exact integer code: use one then
        const char* iexact = "extern \"C\" __global__ void au_exact(int* y, const int* x, const int* z, int n) {"
                             " int i = blockIdx.x * blockDim.x + threadIdx.x;"
                             " if (i < n) y[i] = x[i] * z[i] + (x[i] >> 3) - (z[i] ^ (x[i] * 7)); }";
        std::string ferr;
        const bool floatExact = fe::VulkanKernel::compileSource(fexact, "au_exact", ferr, true) != nullptr;
        const char* exact = floatExact ? fexact : iexact;
        std::printf("auto         exact float arithmetic on this device: %s\n", floatExact ? "yes" : ferr.c_str());
        const char* fdiv = "extern \"C\" __global__ void au_div(float* y, const float* x, const float* z, int n) {"
                              " int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) y[i] = x[i] / z[i]; }";
        const char* fsqrt = "extern \"C\" __global__ void au_sqrt(float* y, const float* x, const float* z, int n) {"
                               " int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) y[i] = sqrtf(x[i]) + z[i]; }";
        const char* inexact = "extern \"C\" __global__ void au_exp(float* y, const float* x, const float* z, int n) {"
                              " int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) y[i] = expf(x[i]); }";
        const char* order = "extern \"C\" __global__ void au_slot(int* c, int* y, const float* x, const float* z, int n) {"
                            " int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) y[atomicAdd(c, 1)] = i; }";
        uint64_t k1 = 0, k2 = 0, k3 = 0;
        CHECK(vgre_register_kernel("au_exact", exact, &k1) == VGRE_SUCCESS &&
              vgre_register_kernel("au_div", fdiv, &k2) == VGRE_SUCCESS &&
              vgre_register_kernel("au_slot", order, &k3) == VGRE_SUCCESS &&
              vgre_register_kernel("au_exp", inexact, &k3) == VGRE_SUCCESS &&
              vgre_register_kernel("au_sqrt", fsqrt, &k3) == VGRE_SUCCESS, "register (auto)");
        CHECK(eng.backendKernelAutoGpuByName("au_exact") == 1, "auto: the exact kernel has a GPU tier");
        // a bare division is integer arithmetic on the bits: a GPU tier on every device;
        // sqrtf(x) + z adds floats, so it qualifies where float arithmetic is exact
        CHECK(eng.backendKernelAutoGpuByName("au_div") == 1, "auto: a float division has a GPU tier on every device");
        CHECK((eng.backendKernelAutoGpuByName("au_sqrt") == 1) == floatExact, "auto: sqrtf has a GPU tier where float arithmetic is exact");
        CHECK(eng.backendKernelAutoGpuByName("au_exp") <= 0, "auto: expf keeps the CPU tiers");
        CHECK(eng.backendKernelAutoGpuByName("au_slot") <= 0, "auto: an atomic's returned value keeps the CPU tiers");
        const int n = 300000;
        void *dx = nullptr, *dz = nullptr, *dy = nullptr;
        CHECK(vgre_malloc(&dx, n * 4) == VGRE_SUCCESS && vgre_malloc(&dz, n * 4) == VGRE_SUCCESS &&
              vgre_malloc(&dy, n * 4) == VGRE_SUCCESS, "malloc (auto)");
        if (dx && dz && dy) {
            std::vector<uint32_t> ref(n);
            std::vector<float> hxv(n), hzv(n);   // device memory is reached through the API only
            if (floatExact) {
                std::uniform_real_distribution<float> U(-1000, 1000);
                for (int i = 0; i < n; ++i) { hxv[i] = U(rng); hzv[i] = U(rng); }
                for (int i = 0; i < n; ++i) {   // the IEEE float result, each operation rounded
                    const float xv = hxv[i], zv = hzv[i];
                    volatile float a = xv * zv, b = xv * 3.0f, c = zv * xv, d = c * 0.5f, e = a + b;
                    const float r = e - d;
                    std::memcpy(&ref[i], &r, 4);
                }
            } else {
                int* hxi = reinterpret_cast<int*>(hxv.data());
                int* hzi = reinterpret_cast<int*>(hzv.data());
                for (int i = 0; i < n; ++i) { hxi[i] = (int)rng(); hzi[i] = (int)rng(); }
                for (int i = 0; i < n; ++i) {
                    const uint32_t xv = (uint32_t)hxi[i], zv = (uint32_t)hzi[i];
                    ref[i] = xv * zv + (uint32_t)(hxi[i] >> 3) - (zv ^ (xv * 7u));
                }
            }
            vgre_memcpy(dx, hxv.data(), (size_t)n * 4, VGRE_MEMCPY_HOST_TO_DEVICE);
            vgre_memcpy(dz, hzv.data(), (size_t)n * 4, VGRE_MEMCPY_HOST_TO_DEVICE);
            const std::vector<uint32_t> poison(n, 0xdeadbeefu);
            std::vector<uint32_t> got(n);
            int nn = n;
            void* args[] = {&dy, &dx, &dz, &nn};
            uint32_t grid[3] = {(n + 255) / 256, 1, 1}, block[3] = {256, 1, 1};
            int64_t gpuBefore = eng.backendKernelGpuLaunchesByName("au_exact");
            bool allSame = true;
            for (int rep = 0; rep < 4; ++rep) {
                vgre_memcpy(dy, poison.data(), (size_t)n * 4, VGRE_MEMCPY_HOST_TO_DEVICE);
                CHECK(vgre_launch_kernel(k1, grid, block, args, 4, 0, 0) == VGRE_SUCCESS, "launch (auto)");
                vgre_synchronize();
                vgre_memcpy(got.data(), dy, (size_t)n * 4, VGRE_MEMCPY_DEVICE_TO_HOST);
                allSame &= std::memcmp(got.data(), ref.data(), (size_t)n * 4) == 0;
                if (rep == 0) CHECK(eng.backendKernelGpuLaunchesByName("au_exact") == gpuBefore, "auto: launch 1 on the CPU");
                if (rep == 1) CHECK(eng.backendKernelGpuLaunchesByName("au_exact") == gpuBefore + 1, "auto: launch 2 on the GPU");
            }
            std::printf("auto         4 launches (%lld on the GPU), results %s\n",
                        (long long)(eng.backendKernelGpuLaunchesByName("au_exact") - gpuBefore), allSame ? "bit-identical" : "DIFFERENT");
            CHECK(allSame, "auto: every launch's result is the exact (IEEE / integer) result, bit for bit");
            vgre_free(dx);
            vgre_free(dz);
            vgre_free(dy);
        }
        vgre_shutdown();
        // A new session restarts kernel ids at 1: a kernel registered now must run its own
        // code, not a backend kernel the previous session kept under that id (an atomic's
        // returned value keeps this one off the GPU tier — in an LLVM build on the JIT)
        CHECK(vgre_init() == VGRE_SUCCESS, "vgre_init (second session)");
        const char* second = "extern \"C\" __global__ void au_second(int* y, int* c, int n) {"
                             " int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) y[i] = atomicAdd(c, 0) + 2 * i; }";
        uint64_t k4 = 0;
        CHECK(vgre_register_kernel("au_second", second, &k4) == VGRE_SUCCESS, "register (second session)");
        void *sy = nullptr, *sc = nullptr;
        CHECK(vgre_malloc(&sy, 1000 * 4) == VGRE_SUCCESS && vgre_malloc(&sc, 4) == VGRE_SUCCESS, "malloc (second session)");
        if (sy && sc) {
            vgre_memset(sc, 0, 4);
            int nn = 1000;
            void* args[] = {&sy, &sc, &nn};
            uint32_t grid[3] = {4, 1, 1}, block[3] = {256, 1, 1};
            CHECK(vgre_launch_kernel(k4, grid, block, args, 3, 0, 0) == VGRE_SUCCESS, "launch (second session)");
            vgre_synchronize();
            bool ok = true;
            std::vector<int> hsy(1000);
            vgre_memcpy(hsy.data(), sy, 1000 * 4, VGRE_MEMCPY_DEVICE_TO_HOST);
            for (int i = 0; i < 1000; ++i) ok &= hsy[i] == 2 * i;
            CHECK(ok, "a kernel registered after a shutdown runs its own code (no stale backend kernel)");
            vgre_free(sy);
            vgre_free(sc);
        }
        vgre_shutdown();
        setEnv("VGRE_EXEC_BACKEND", nullptr);
    }

    {   // Zero copy at awkward host addresses: an allocation 4 bytes past a page start (so
        // its buffer binds before it and the pointers skip the slack), pointers into its
        // middle, a 12-byte struct, 64-bit integers whose 8-byte elements a 4-byte slack
        // does not divide (then copied), and a surface 8 bytes past a page — every result
        // exact, each buffer used in place or copied, never both, and in place wherever
        // host import is on and the slack is whole elements.
        using vgre::core::TextureManager;
        using vgre::core::TextureElementType;
        const char* zsrc = R"(
struct V3 { float a; float b; float c; };
extern "C" __global__ void zc(const float* x, float* y, V3* v, cudaSurfaceObject_t s, unsigned long long* w, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
  y[i] = x[i] * 2.0f + y[i] + (float)i;
  V3 t = v[i]; t.a += 1.0f; t.b = t.a + t.c; v[i] = t;
  surf2Dwrite(x[i] + 0.5f, s, i % 16, i / 16);
  w[i] = w[i] * 3ull + ((unsigned long long)i << 33);
})";
        std::string err;
        auto gk = fe::VulkanKernel::compileSource(zsrc, "zc", err);
        auto ck = fe::CompiledKernel::compileSource(zsrc, "zc", err);
        CHECK(gk && ck, "zero-copy kernel compiles: " + err);
        const int N = 256;
        for (size_t lead : {(size_t)4, (size_t)8, (size_t)20, (size_t)24, (size_t)68, (size_t)1028, (size_t)4088, (size_t)4092}) {
            if (!gk || !ck) break;
            auto pageOf = [](std::vector<uint8_t>& v) {
                return (uint8_t*)(((uintptr_t)v.data() + 4095) & ~(uintptr_t)4095);
            };
            std::vector<uint8_t> fstore(4096 * 4), vstore(4096 * 6), sstore(4096 * 4), wstore(4096 * 4);
            float* fa = (float*)(pageOf(fstore) + lead);                  // x = fa, y = fa + N
            uint8_t* va = pageOf(vstore) + lead;                            // N V3s
            float* sa = (float*)(pageOf(sstore) + 8);                       // a 16 × 16 float surface
            uint8_t* wa = pageOf(wstore) + lead;                            // N 64-bit integers
            std::vector<uint64_t> wh(N);
            for (int i = 0; i < N; ++i) wh[i] = 0x9e3779b97f4a7c15ull * (uint64_t)(i + 1);
            std::memcpy(wa, wh.data(), wh.size() * 8);
            std::vector<float> fh(2 * N), vh(3 * N), sh(N, 0.0f);
            for (int i = 0; i < 2 * N; ++i) fh[i] = (float)((i * 7919) % 1000) * 0.25f - 100.0f;
            for (int i = 0; i < 3 * N; ++i) vh[i] = (float)((i * 104729) % 777) * 0.5f;
            std::memcpy(fa, fh.data(), fh.size() * 4);
            std::memcpy(va, vh.data(), vh.size() * 4);
            std::memcpy(sa, sh.data(), sh.size() * 4);
            using vgre::core::SurfaceId;
            SurfaceId sg = 0, sc = 0;
            TextureManager::instance().createSurface(sg, sa, 16, 16, 4, TextureElementType::FLOAT32);
            TextureManager::instance().createSurface(sc, sh.data(), 16, 16, 4, TextureElementType::FLOAT32);
            Arena arena;
            arena.add(fa, 2 * N * 4);
            arena.add(va, 3 * N * 4);
            arena.add(wa, N * 8);
            float *gx = fa, *gy = fa + N, *hx = fh.data(), *hy = fh.data() + N;
            void *gv = va, *hv = vh.data(), *gw = wa, *hw = wh.data();
            unsigned long long hsg = sg, hsc = sc;
            int n = N;
            void* ga[] = {&gx, &gy, &gv, &hsg, &gw, &n};
            void* ca[] = {&hx, &hy, &hv, &hsc, &hw, &n};
            uint64_t i0 = 0, c0 = 0, i1 = 0, c1 = 0;
            fe::VulkanKernel::bufferStats(i0, c0);
            std::string why;
            CHECK(gk->launch({N / 64, 1, 1}, {64, 1, 1}, ga, 6, arena.resolver(), &why), "zero-copy GPU launch: " + why);
            fe::VulkanKernel::bufferStats(i1, c1);
            CHECK(ck->launch({N / 64, 1, 1}, {64, 1, 1}, ca, 6), "zero-copy CPU launch");
            const bool same = std::memcmp(fa, fh.data(), fh.size() * 4) == 0 &&
                              std::memcmp(va, vh.data(), vh.size() * 4) == 0 &&
                              std::memcmp(sa, sh.data(), sh.size() * 4) == 0 &&
                              std::memcmp(wa, wh.data(), wh.size() * 8) == 0;
            CHECK(same, "zero copy at lead " + std::to_string(lead) + ": GPU == CPU in place");
            CHECK(i1 - i0 + c1 - c0 == 4, "four buffers, each used in place or copied");
            // the slack is lead mod the buffer alignment (a power of two): whole 8-byte
            // elements when lead is a multiple of 8
            if (fe::VulkanKernel::hostImportAvailable())
                CHECK(i1 - i0 >= (lead % 8 ? 3u : 4u), "buffers used in place (lead " + std::to_string(lead) + ")");
            std::printf("zero-copy    lead %4zu: %llu in place, %llu copied\n", lead, (unsigned long long)(i1 - i0),
                        (unsigned long long)(c1 - c0));
            TextureManager::instance().destroySurface(sg);
            TextureManager::instance().destroySurface(sc);
        }
    }

    {   // Every case above ran with its buffers used in place where the device imports host
        // memory (VK_EXT_external_memory_host), else copied in and out
        uint64_t imported = 0, copied = 0;
        fe::VulkanKernel::bufferStats(imported, copied);
        const char* env = std::getenv("VGRE_VULKAN_HOST_IMPORT");
        const bool off = env && !std::strcmp(env, "0");
        std::printf("buffers      %llu used in place, %llu copied (host import %s)\n", (unsigned long long)imported,
                    (unsigned long long)copied, fe::VulkanKernel::hostImportAvailable() ? "available" : off ? "off" : "unavailable");
        if (fe::VulkanKernel::hostImportAvailable()) CHECK(imported > copied, "most buffers are used in place");
        else CHECK(imported == 0 && copied > 0, "without host import every buffer is copied");
        if (off) CHECK(!fe::VulkanKernel::hostImportAvailable(), "VGRE_VULKAN_HOST_IMPORT=0 turns the import off");
    }
    if (g_fail == 0) std::printf("PASS: Vulkan compute tier matches the CPU tiers\n");
    return g_fail == 0 ? 0 : 1;
}
