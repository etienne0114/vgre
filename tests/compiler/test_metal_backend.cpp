// The Metal compute tier, differentially against the compiled CPU tier.
//
// On every platform: each kernel of the Metal subset translates to MSL, and
// kernels outside it (printf of a pointer, recursion,
// __shared__ in a helper) are rejected with their reason. With a Metal device (Apple): each
// kernel is compiled by the Metal compiler, run on the GPU and on the compiled
// tier, and the outputs compared — integers exactly, floats within MSL's
// precise-math bounds; launches the tier must decline leave memory untouched;
// and the engine route (VGRE_EXEC_BACKEND=metal) runs a kernel on the GPU.
// Skips (77) on an Apple platform without a Metal device.
#undef NDEBUG
#include "vgre/api/vgre_c_api.h"
#include "vgre/common/device_printf.h"
#include "vgre/compiler/frontend/compiled_kernel.h"
#include "vgre/compiler/frontend/metal_kernel.h"
#include "vgre/compiler/frontend/msl_codegen.h"
#include "vgre/core/runtime_engine.h"
#include "vgre/core/texture_manager.h"
#include "vgre/xla/half.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <random>
#include <set>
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

enum class Cmp { Exact, Tight, Loose, Half, Abs };
static float g_absTol = 0.0f;   // Cmp::Abs: |gpu − cpu| ≤ g_absTol
static bool close(float g, float c, Cmp m) {
    if (std::isnan(g) || std::isnan(c)) return std::isnan(g) && std::isnan(c);
    if (g == c) return true;
    if (m == Cmp::Exact) return false;
    if (m == Cmp::Abs) return std::fabs(g - c) <= g_absTol;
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
    // Buffers of doubles compared word pair by word pair, any NaN equal to any NaN (which
    // operand's payload a NaN result carries differs between CPUs).
    std::vector<bool> dblNan;
    // Of those, buffers compared within this many units in the last place (transcendentals,
    // whose results differ between libms by an ulp or two); 0: bit for bit.
    std::vector<int> dblUlps;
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
    // each source compiled once (the texture cases run one kernel over many textures)
    static std::map<std::string, std::unique_ptr<fe::MetalKernel>> gks;
    static std::map<std::string, std::unique_ptr<fe::CompiledKernel>> cks;
    auto& gk = gks[c.name + '\n' + c.src];
    if (!gk) {
        gk = fe::MetalKernel::compileSource(c.src, c.name, err);
        if (!gk) std::printf("---- %s MSL ----\n%s\n----\n", c.name.c_str(), msl.c_str());
        CHECK(gk != nullptr, c.name + ": the Metal compiler accepts the kernel: " + err);
    }
    fe::CompiledKernel* ck = nullptr;
    if (!c.host) {
        auto& slot = cks[c.name + '\n' + c.src];
        if (!slot) {
            slot = fe::CompiledKernel::compileSource(c.src, c.name, err);
            CHECK(slot != nullptr, c.name + ": compiled tier: " + err);
        }
        ck = slot.get();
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
            } else if (b < c.dblNan.size() && c.dblNan[b]) {
                if (i % 2) continue;
                --total;
                auto nanD = [](uint32_t lo, uint32_t hi) { return (hi & 0x7ff00000u) == 0x7ff00000u && ((hi & 0xfffffu) | lo) != 0; };
                ok = (g[b][i] == h[b][i] && g[b][i + 1] == h[b][i + 1]) ||
                     (nanD(g[b][i], g[b][i + 1]) && nanD(h[b][i], h[b][i + 1]));
                if (!ok && b < c.dblUlps.size() && c.dblUlps[b] > 0 && !nanD(g[b][i], g[b][i + 1]) &&
                    !nanD(h[b][i], h[b][i + 1])) {   // ordered bit patterns: adjacent doubles differ by 1
                    auto key = [](uint32_t lo, uint32_t hi) {
                        const int64_t m = (int64_t)(((uint64_t)(hi & 0x7fffffffu) << 32) | lo);
                        return (hi >> 31) ? -m : m;
                    };
                    const int64_t d = key(g[b][i], g[b][i + 1]) - key(h[b][i], h[b][i + 1]);
                    ok = d >= -c.dblUlps[b] && d <= c.dblUlps[b];
                }
                if (!ok && bad < 3) {
                    double x, y;
                    std::memcpy(&x, &g[b][i], 8);
                    std::memcpy(&y, &h[b][i], 8);
                    std::printf("  %s buf%zu[%zu]: gpu=%a cpu=%a\n", c.name.c_str(), b, i / 2, x, y);
                }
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
static std::vector<uint32_t> words64(const std::vector<uint64_t>& v) {
    std::vector<uint32_t> w(2 * v.size());
    std::memcpy(w.data(), v.data(), v.size() * 8);
    return w;
}
static void setEnv(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    if (value) setenv(name, value, 1); else unsetenv(name);
#endif
}

// Device printf (as the Vulkan tier's test): every argument type (int, unsigned, char/short,
// long long, float, __half, a string literal), the returned argument count,
// a call in a helper and in a loop; the GPU's lines (formatted from its records, in the
// order the device reserved them) must be the compiled tier's, each thread's in program
// order. Then a small buffer: whole records are kept, the rest dropped, none cut.
// Locked 64-bit atomics under contention: every thread of the grid on the same words of
// device memory, each atomic's old value used (so none is split into 32-bit atomics). Checks
// that no update is lost or duplicated — the add's old values chain (each old + its addend is
// another thread's old value, or the final sum), the exchange returns every value once, a CAS
// loop counts every thread — and times the kernel (best of three launches).
static void hotAtomics(bool device, int n) {
    const char* src = R"(
extern "C" __global__ void hot64(unsigned long long* c, const unsigned long long* a, unsigned long long* olds,
                                 unsigned long long* ex, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
  olds[i] = atomicAdd(&c[0], a[i]);
  atomicMax(&c[1], a[i] >> 1);
  ex[i] = atomicExch(&c[2], a[i] ^ 0x5555ull);
  unsigned long long e = c[3];
  for (;;) { unsigned long long g = atomicCAS(&c[3], e, e + 1); if (g == e) break; e = g; }
})";
    std::string msl, err;
    CHECK(fe::MetalKernel::translate(src, "hot64", msl, err), "hot64 translates: " + err);
    if (!device) return;
    auto gk = fe::MetalKernel::compileSource(src, "hot64", err);
    CHECK(gk != nullptr, "hot64 compiles: " + err);
    if (!gk) return;
    std::mt19937_64 r(41);
    std::vector<uint64_t> a((size_t)n);
    for (auto& x : a) x = r() >> 8;
    double best = 1e30;
    for (int rep = 0; rep < 3; ++rep) {
        std::vector<uint64_t> c = {0, 0, 0x77ull, 0}, olds((size_t)n), ex((size_t)n);
        Arena arena;
        arena.add(c.data(), c.size() * 8);
        arena.add(a.data(), a.size() * 8);
        arena.add(olds.data(), olds.size() * 8);
        arena.add(ex.data(), ex.size() * 8);
        void *pc = c.data(), *pa = a.data(), *po = olds.data(), *pe = ex.data();
        int nn = n;
        void* args[] = {&pc, &pa, &po, &pe, &nn};
        std::string why;
        const auto t0 = std::chrono::steady_clock::now();
        const bool ran = gk->launch({(uint32_t)(n / 256), 1, 1}, {256, 1, 1}, args, 5, 0, arena.resolver(), &why);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        CHECK(ran, "hot64 launch: " + why);
        if (!ran) return;
        best = std::min(best, ms);
        uint64_t sum = 0, mx = 0;
        for (uint64_t x : a) { sum += x; mx = std::max(mx, x >> 1); }
        std::vector<uint64_t> next, prev;
        for (int i = 0; i < n; ++i) { next.push_back(olds[(size_t)i] + a[(size_t)i]); prev.push_back(olds[(size_t)i]); }
        std::vector<uint64_t> after(prev.begin(), prev.end());
        after.erase(std::find(after.begin(), after.end(), 0ull));
        after.push_back(c[0]);
        std::sort(next.begin(), next.end());
        std::sort(after.begin(), after.end());
        std::vector<uint64_t> got(ex.begin(), ex.end()), want;
        got.push_back(c[2]);
        want.push_back(0x77ull);
        for (uint64_t x : a) want.push_back(x ^ 0x5555ull);
        std::sort(got.begin(), got.end());
        std::sort(want.begin(), want.end());
        CHECK(c[0] == sum && next == after, "hot64: the adds' old values chain to the sum");
        CHECK(c[1] == mx, "hot64: max");
        CHECK(got == want, "hot64: every exchanged value returned once");
        CHECK(c[3] == (uint64_t)n, "hot64: the CAS loop counted every thread");
    }
    std::printf("hot64        %d threads on one word: %.2f ms (%.0f ns per locked atomic)\n", n, best,
                best * 1e6 / (4.0 * n));
}

static void printfCase(bool device) {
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
  __half hv = __float2half(x[i] * 0.25f);
  if (i % 5 == 0) printf("half %d %.5f\n", i, hv);
  if (i % 4 == 0) printf("dbl %d %.17g %e %f\n", i, (double)x[i] / 3.0, x[i] * 1e-300, 1.0 / (i + 1));
})";
    std::string msl, err;
    const bool tr = fe::MetalKernel::translate(src, "pf", msl, err);
    CHECK(tr, "printf: translates to MSL: " + err);
    if (!tr || !device) return;
    const int n = 300;
    std::mt19937 rng(77);
    std::vector<float> x(n);
    std::uniform_real_distribution<float> U(-100, 100);
    for (auto& v : x) v = U(rng);
    auto runTier = [&](bool gpu, std::vector<std::string>& lines, std::vector<int>& r) {
        lines.clear();
        r.assign(n, -1);
        vgre::common::setDevicePrintfSink([&](const std::string& t) { lines.push_back(t); });
        int nn = n;
        int* pr = r.data();
        const float* px = x.data();
        void* a[] = {&pr, &px, &nn};
        std::string e;
        if (gpu) {
            auto k = fe::MetalKernel::compileSource(src, "pf", e);
            CHECK(k != nullptr, "printf kernel on the Metal tier: " + e);
            Arena arena;
            arena.add(r.data(), r.size() * 4);
            arena.add(x.data(), x.size() * 4);
            std::string why;
            const bool ok = k && k->launch({(n + 63) / 64, 1, 1}, {64, 1, 1}, a, 3, 0, arena.resolver(), &why);
            CHECK(ok, "printf Metal launch: " + why);
        } else {
            auto k = fe::CompiledKernel::compileSource(src, "pf", e);
            CHECK(k && k->launch({(n + 63) / 64, 1, 1}, {64, 1, 1}, a, 3, 0), "printf CPU launch: " + e);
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
    for (size_t l = 0, shown = 0; l < std::min(gs.size(), cs.size()) && shown < 3; ++l)
        if (gs[l] != cs[l]) { std::printf("  gpu: %s  cpu: %s", gs[l].c_str(), cs[l].c_str()); ++shown; }
    CHECK(gs == cs && gr == cr, "printf: the GPU's lines and return values are the CPU tier's");
    bool ordered = true;
    for (int i = 0; i < n && ordered; ++i) {
        int last = -1;
        for (const std::string& l : gl) {
            int a, b;
            if (std::sscanf(l.c_str(), "loop %d.%d", &a, &b) == 2 && a == i) { ordered &= b == last + 1; last = b; }
        }
    }
    CHECK(ordered, "printf: one thread's lines in program order");
    setEnv("VGRE_METAL_PRINTF_BYTES", "4096");
    runTier(true, gl, gr);
    setEnv("VGRE_METAL_PRINTF_BYTES", nullptr);
    bool whole = true;
    for (const auto& l : gl) whole &= std::find(cl.begin(), cl.end(), l) != cl.end();
    std::printf("printf       a 4 KiB buffer kept %zu whole lines of %zu\n", gl.size(), cl.size());
    CHECK(whole && !gl.empty() && gl.size() < cl.size(), "printf: a full buffer keeps whole records only");
}

// Textures and surfaces (the Vulkan tier's texture tests): every element type, address mode,
// filter (point, linear, cubic, anisotropic) and coordinate kind on tex1Dfetch / tex1D /
// tex2D / tex3D; vector fetches; layered, cubemap and LOD fetches; mipmapped textures at a
// LOD; surf2Dread / surf2Dwrite of every element type. Point sampling is exact; the GPU
// blends in float where the CPU tiers blend in double: within float's error of the largest
// texel the blend touches (sRGB: a float pow).
static void textureCases(bool device) {
    using vgre::core::TextureManager;
    using vgre::core::TextureDescriptor;
    using vgre::core::TextureAddressMode;
    using vgre::core::TextureFilterMode;
    using vgre::core::TextureElementType;
    auto& TM = TextureManager::instance();
    std::mt19937 tr(41);
    auto texelsOf = [&](TextureElementType ty, size_t count, size_t& esize, bool finiteOnly) {
        esize = ty == TextureElementType::FP16 || ty == TextureElementType::INT16 || ty == TextureElementType::UINT16 ? 2
                : ty == TextureElementType::INT8 || ty == TextureElementType::UINT8 ? 1 : 4;
        std::vector<uint8_t> b(count * esize);
        for (size_t k = 0; k < count; ++k) {
            if (ty == TextureElementType::FLOAT32) {
                const float f = std::uniform_real_distribution<float>(-50, 50)(tr);
                std::memcpy(&b[k * 4], &f, 4);
            } else if (ty == TextureElementType::FP16) {
                // mostly normal halves; every 7th a zero, subnormal, the smallest normal or an infinity
                static const uint16_t kSpecial[] = {0x0000, 0x8000, 0x0001, 0x03ff, 0x8200, 0x0400, 0x7c00, 0xfc00};
                uint16_t h = (uint16_t)(((tr() & 1u) << 15) | (0x2000u + tr() % 0x4000u));
                if (k % 7 == 3) h = kSpecial[tr() % (finiteOnly ? 6 : 8)];
                std::memcpy(&b[k * 2], &h, 2);
            } else {
                for (size_t j = 0; j < esize; ++j) b[k * esize + j] = (uint8_t)tr();
            }
        }
        return b;
    };
    auto valueOf = [](TextureElementType ty, const std::vector<uint8_t>& d, size_t k) {
        switch (ty) {
            case TextureElementType::FLOAT32: { float v; std::memcpy(&v, &d[k * 4], 4); return v; }
            case TextureElementType::FP16: { uint16_t h; std::memcpy(&h, &d[k * 2], 2); return vgre::xla::f16_to_f32(h); }
            case TextureElementType::INT8: return (float)(int8_t)d[k];
            case TextureElementType::UINT8: return (float)d[k];
            case TextureElementType::INT16: { int16_t q; std::memcpy(&q, &d[k * 2], 2); return (float)q; }
            case TextureElementType::UINT16: { uint16_t q; std::memcpy(&q, &d[k * 2], 2); return (float)q; }
            case TextureElementType::INT32: { int32_t q; std::memcpy(&q, &d[k * 4], 4); return (float)q; }
            default: { uint32_t q; std::memcpy(&q, &d[k * 4], 4); return (float)q; }
        }
    };
    const TextureElementType types[] = {TextureElementType::FLOAT32, TextureElementType::FP16, TextureElementType::INT8,
                                        TextureElementType::INT16, TextureElementType::INT32, TextureElementType::UINT8,
                                        TextureElementType::UINT16, TextureElementType::UINT32};
    const TextureAddressMode modes[] = {TextureAddressMode::CLAMP, TextureAddressMode::WRAP, TextureAddressMode::MIRROR,
                                        TextureAddressMode::BORDER};
    const int n = 700, W = 13, H = 9, D = 5;
    std::vector<uint32_t> coords(3 * n);
    {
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
        size_t combos = 0, bad = 0;
        for (int combo = 0; combo < 8 * 4 * 4 * 2; ++combo) {
            const TextureElementType ty = types[combo % 8];
            const TextureFilterMode fm = (TextureFilterMode)((combo / 32) % 4);
            const bool norm = combo / 128;
            TextureDescriptor desc;
            desc.addressMode = modes[(combo / 8) % 4];
            desc.filterMode = fm;
            desc.maxAnisotropy = 1 + (unsigned)(combo % 7);
            desc.srgbDecode = (combo / 8) % 2 && (ty == TextureElementType::UINT8 || ty == TextureElementType::UINT16);
            desc.elementType = ty;
            desc.normalizedCoords = norm;
            desc.borderColor = -7.25f;
            // no infinite halves under cubic and anisotropic filtering (an infinity times a
            // weight the host rounds to 0 or not gives NaN or infinity)
            const bool finite = fm == TextureFilterMode::CUBIC || fm == TextureFilterMode::ANISOTROPIC;
            size_t es;
            auto d1 = texelsOf(ty, W, es, finite), d2 = texelsOf(ty, (size_t)W * H, es, finite),
                 d3 = texelsOf(ty, (size_t)W * H * D, es, finite);
            vgre::core::TextureId t1 = 0, t2 = 0, t3 = 0;
            CHECK(TM.createTexture(t1, d1.data(), W, 1, es, desc) == vgre::VGREResult::SUCCESS &&
                  TM.createTexture(t2, d2.data(), W, H, es, desc) == vgre::VGREResult::SUCCESS &&
                  TM.createTexture3D(t3, d3.data(), W, H, D, es, desc) == vgre::VGREResult::SUCCESS, "texture creation");
            for (int i = 0; i < n; ++i)
                for (int a = 0; a < 3; ++a) {   // in and well outside the texture; texel centres and edges
                    const float span = norm ? 1.0f : (float)(a == 0 ? W : a == 1 ? H : D);
                    float v = std::uniform_real_distribution<float>(-span, 2.0f * span)(tr);
                    if (i % 5 == 0) v = std::floor(v) + (norm ? 0.0f : 0.5f);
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
            float maxAbs = std::fabs(desc.borderColor);
            for (const auto* dv : {&d1, &d2, &d3})
                for (size_t k = 0; k < dv->size() / es; ++k) {
                    const float v = valueOf(ty, *dv, k);
                    if (std::isfinite(v)) maxAbs = std::max(maxAbs, std::fabs(v));
                }
            g_absTol = (fm == TextureFilterMode::LINEAR && !desc.srgbDecode ? 8.0f : 64.0f) * 6e-8f * maxAbs;
            c.cmp = fm != TextureFilterMode::POINT || desc.srgbDecode ? Cmp::Abs : Cmp::Exact;
            const int before = g_fail;
            runCase(c, device);
            ++combos;
            bad += g_fail != before;
            for (auto id : {t1, t2, t3}) TM.destroyTexture(id);
        }
        std::printf("texture      %zu type/mode/filter/coordinate combinations, %zu failing\n", combos, bad);
    }
    {   // vector fetches (TextureManager::tex*Chan): float4 / float2 / int4 from float4,
        // float2 and scalar textures — nearest or filtered in float
        const char* src = R"(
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
        size_t combos = 0, bad = 0;
        for (int combo = 0; combo < 3 * 4 * 2 * 2 * 4; ++combo) {
            const int chans = combo % 3 == 0 ? 4 : combo % 3 == 1 ? 2 : 1;
            const bool linear = (combo / 12) % 2, norm = (combo / 24) % 2;
            // the texel type and its largest value
            static const std::pair<TextureElementType, float> kTypes[] = {{TextureElementType::FLOAT32, 50.0f},
                {TextureElementType::FP16, 512.0f}, {TextureElementType::INT8, 128.0f}, {TextureElementType::UINT16, 65535.0f}};
            const TextureElementType ty = kTypes[combo / 48].first;
            TextureDescriptor desc;
            desc.addressMode = modes[(combo / 3) % 4];
            desc.filterMode = linear ? TextureFilterMode::LINEAR : TextureFilterMode::POINT;
            desc.normalizedCoords = norm;
            desc.borderColor = 3.5f;
            desc.elementType = ty;
            size_t es = 0;
            auto d1 = texelsOf(ty, (size_t)W * chans, es, true), d2 = texelsOf(ty, (size_t)W * H * chans, es, true), d3 = texelsOf(ty, (size_t)W * H * D * chans, es, true);
            vgre::core::TextureId t1 = 0, t2 = 0, t3 = 0;
            TM.createTexture(t1, d1.data(), W, 1, es * chans, desc);
            TM.createTexture(t2, d2.data(), W, H, es * chans, desc);
            TM.createTexture3D(t3, d3.data(), W, H, D, es * chans, desc);
            for (int i = 0; i < n; ++i)
                for (int a = 0; a < 3; ++a) {
                    const float span = norm ? 1.0f : (float)(a == 0 ? W : a == 1 ? H : D);
                    const float v = std::uniform_real_distribution<float>(-span, 2.0f * span)(tr);
                    std::memcpy(&coords[(size_t)a * n + i], &v, 4);
                }
            Case c;
            c.name = "tv";
            c.src = src;
            // (a blend a rounding away from an integer may truncate to either side)
            if (linear) if (const size_t at = c.src.find("int4 d = tex2D<int4>"); at != std::string::npos) c.src.replace(at, 20, "float4 d = tex2D<float4>");
            c.block = {64, 1, 1};
            c.grid = {(uint32_t)((n + 63) / 64), 1, 1};
            c.bufs = {std::vector<uint32_t>((size_t)10 * n, 0), coords};
            c.isFloat = {true, true};
            c.scalars = {scalar((unsigned long long)t1), scalar((unsigned long long)t2), scalar((unsigned long long)t3), scalar(n)};
            c.order = {-1, -2, -3, 0, 1, -4};
            g_absTol = 8.0f * 6e-8f * std::max(std::fabs(desc.borderColor), kTypes[combo / 48].second);
            c.cmp = linear ? Cmp::Abs : Cmp::Exact;
            const int before = g_fail;
            runCase(c, device);
            ++combos;
            bad += g_fail != before;
            for (auto id : {t1, t2, t3}) TM.destroyTexture(id);
        }
        std::printf("texture      %zu vector-fetch channel/mode/filter/coordinate combinations, %zu failing\n", combos, bad);
    }
    {   // layered, cubemap and LOD fetches on textures without mip levels; layers out of
        // range clamp, a zero cube direction gives the border colour
        const char* src = R"(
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
        size_t combos = 0, bad = 0;
        const TextureElementType ltypes[] = {TextureElementType::FLOAT32, TextureElementType::FP16, TextureElementType::INT16};
        for (int combo = 0; combo < 3 * 4 * 2 * 2; ++combo) {
            const TextureElementType ty = ltypes[combo % 3];
            const bool linear = (combo / 12) % 2, norm = combo / 24;
            TextureDescriptor desc;
            desc.addressMode = modes[(combo / 3) % 4];
            desc.filterMode = linear ? TextureFilterMode::LINEAR : TextureFilterMode::POINT;
            desc.elementType = ty;
            desc.normalizedCoords = norm;
            desc.borderColor = -1.5f;
            size_t es;
            auto d1 = texelsOf(ty, (size_t)LW * LL, es, false), d2 = texelsOf(ty, (size_t)LW * LH * LL, es, false);
            auto dc = texelsOf(ty, (size_t)CS * CS * 6, es, false), dca = texelsOf(ty, (size_t)CS * CS * 12, es, false);
            vgre::core::TextureId t1 = 0, t2 = 0, tc = 0, tca = 0;
            TM.createTexture(t1, d1.data(), LW, 1, es, desc, LL);
            TM.createTexture(t2, d2.data(), LW, LH, es, desc, LL);
            TM.createTexture(tc, dc.data(), CS, CS, es, desc, 6);
            TM.createTexture(tca, dca.data(), CS, CS, es, desc, 12);
            for (int i = 0; i < n; ++i)
                for (int a = 0; a < 3; ++a) {
                    const float span = norm ? 1.0f : (float)(a == 0 ? LW : LH);
                    float v = std::uniform_real_distribution<float>(-0.5f * span, 1.5f * span)(tr);
                    if (i % 97 == 0) v = 0.5f;   // a zero cube direction
                    std::memcpy(&coords[(size_t)a * n + i], &v, 4);
                }
            Case c;
            c.name = "tl";
            c.src = src;
            c.block = {64, 1, 1};
            c.grid = {(uint32_t)((n + 63) / 64), 1, 1};
            c.bufs = {std::vector<uint32_t>((size_t)6 * n, 0), coords};
            c.isFloat = {true, true};
            c.scalars = {scalar((unsigned long long)t1), scalar((unsigned long long)t2), scalar((unsigned long long)tc),
                         scalar((unsigned long long)tca), scalar(n)};
            c.order = {-1, -2, -3, -4, 0, 1, -5};
            float maxAbs = 1.5f;
            for (const auto* dv : {&d1, &d2, &dc, &dca})
                for (size_t k = 0; k < dv->size() / es; ++k) {
                    const float v = valueOf(ty, *dv, k);
                    if (std::isfinite(v)) maxAbs = std::max(maxAbs, std::fabs(v));
                }
            g_absTol = 8.0f * 6e-8f * maxAbs;
            c.cmp = Cmp::Abs;
            const int before = g_fail;
            runCase(c, device);
            ++combos;
            bad += g_fail != before;
            for (auto id : {t1, t2, tc, tca}) TM.destroyTexture(id);
        }
        std::printf("texture      %zu layered/cubemap/LOD type/mode/filter/coordinate combinations, %zu failing\n", combos, bad);
    }
    {   // mipmapped textures at a LOD: tex2DLod on a mip chain and tex2DLayeredLod on a
        // layered one — LODs below, between, at and past the levels
        const char* src = R"(
extern "C" __global__ void tm(cudaTextureObject_t t, cudaTextureObject_t tl, float* out, const float* cx, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
  float x = cx[i], y = cx[n + i], lod = cx[2 * n + i];
  out[i] = tex2DLod(t, x, y, lod);
  out[n + i] = tex2DLayeredLod(tl, x, y, i % 4 - 1, lod);
})";
        const int MW = 16, MH = 8, ML = 4, MLAY = 3;
        size_t combos = 0, bad = 0;
        for (int combo = 0; combo < 4 * 2 * 2; ++combo) {
            TextureDescriptor md;
            md.addressMode = modes[combo % 4];
            md.filterMode = (combo / 4) % 2 ? TextureFilterMode::LINEAR : TextureFilterMode::POINT;
            md.normalizedCoords = combo / 8;
            md.borderColor = 2.25f;
            vgre::core::TextureId tm = 0, tml = 0;
            CHECK(TM.createMipmappedArray(tm, MW, MH, 4, ML, md) == vgre::VGREResult::SUCCESS &&
                  TM.createMipmappedLayeredArray(tml, MW, MH, 4, ML, MLAY, md) == vgre::VGREResult::SUCCESS, "mipmapped arrays");
            std::uniform_real_distribution<float> U(-30, 30);
            for (unsigned l = 0; l < (unsigned)ML; ++l) {
                const size_t cnt = (size_t)std::max(1, MW >> l) * std::max(1, MH >> l);
                float* p0 = static_cast<float*>(TM.getMipmapLevelData(tm, l));
                for (size_t k = 0; k < cnt; ++k) p0[k] = U(tr);
                for (unsigned a = 0; a < (unsigned)MLAY; ++a) {
                    float* pl = static_cast<float*>(TM.getMipmappedLayeredLevelData(tml, a, l));
                    for (size_t k = 0; k < cnt; ++k) pl[k] = U(tr);
                }
            }
            const bool mnorm = md.normalizedCoords;
            for (int q = 0; q < n; ++q) {
                const float x = std::uniform_real_distribution<float>(mnorm ? -0.5f : -8.0f, mnorm ? 1.5f : 24.0f)(tr);
                const float y = std::uniform_real_distribution<float>(mnorm ? -0.5f : -4.0f, mnorm ? 1.5f : 12.0f)(tr);
                float lod = std::uniform_real_distribution<float>(-1.0f, (float)ML + 1.0f)(tr);
                if (q % 5 == 0) lod = std::floor(lod) + (q % 10 == 0 ? 0.0f : 5e-6f);   // whole and near-whole LODs
                std::memcpy(&coords[(size_t)q], &x, 4);
                std::memcpy(&coords[(size_t)n + q], &y, 4);
                std::memcpy(&coords[(size_t)2 * n + q], &lod, 4);
            }
            Case c;
            c.name = "tm";
            c.src = src;
            c.block = {64, 1, 1};
            c.grid = {(uint32_t)((n + 63) / 64), 1, 1};
            c.bufs = {std::vector<uint32_t>((size_t)2 * n, 0), coords};
            c.isFloat = {true, true};
            c.scalars = {scalar((unsigned long long)tm), scalar((unsigned long long)tml), scalar(n)};
            c.order = {-1, -2, 0, 1, -3};
            g_absTol = 2.0f * 8.0f * 6e-8f * 30.0f;
            c.cmp = Cmp::Abs;
            const int before = g_fail;
            runCase(c, device);
            ++combos;
            bad += g_fail != before;
            TM.destroyTexture(tm);
            TM.destroyTexture(tml);
        }
        std::printf("texture      %zu mipmapped mode/filter/coordinate combinations, %zu failing\n", combos, bad);
    }
    {   // a double texture and a mipmapped texture sampled with and without a LOD are declined
        // (they run on the CPU tiers), memory untouched
        const char* src = R"(
extern "C" __global__ void td(cudaTextureObject_t t, float* out) { out[threadIdx.x] = tex2DLod(t, 1.5f, 1.5f, 0.5f) + tex2D<float>(t, 0.5f, 0.5f); })";
        std::string msl, err;
        CHECK(fe::MetalKernel::translate(src, "td", msl, err), "texture decline kernel translates: " + err);
        if (device) {
            auto k = fe::MetalKernel::compileSource(src, "td", err);
            CHECK(k != nullptr, "texture decline kernel compiles: " + err);
            TextureDescriptor dd;
            dd.elementType = TextureElementType::FLOAT64;
            std::vector<double> dv(16, 1.0);
            vgre::core::TextureId tdbl = 0, tmip = 0;
            TM.createTexture(tdbl, dv.data(), 4, 4, 8, dd);
            TM.createMipmappedArray(tmip, 8, 8, 4, 3, TextureDescriptor{});
            for (auto id : {tdbl, tmip}) {
                std::vector<float> out(4, 9.0f);
                Arena arena;
                arena.add(out.data(), out.size() * 4);
                unsigned long long h = id;
                float* po = out.data();
                void* a[] = {&h, &po};
                std::string why;
                const bool ran = k && k->launch({1, 1, 1}, {4, 1, 1}, a, 2, 0, arena.resolver(), &why);
                CHECK(!ran && !why.empty() && out[0] == 9.0f, "a texture the Metal tier cannot sample is declined: " + why);
                TM.destroyTexture(id);
            }
        }
    }
    {   // surfaces: surf2Dread<float> of every element type (outside the surface: 0),
        // surf2Dwrite of in-range values (half rounds to nearest even, integers truncate) by
        // neighbouring threads into sub-word elements, writes outside the surface ignored
        using vgre::core::SurfaceId;
        const char* src = R"(
extern "C" __global__ void sf(cudaSurfaceObject_t src, cudaSurfaceObject_t dst, float* out, int w, int h, int uns, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
  int x = i % (w + 4) - 2, y = i / (w + 4) - 2;
  out[i] = surf2Dread<float>(src, x, y);
  float v = uns ? (float)((i * 37) % 200) + 0.75f : (float)((i * 37) % 200) - 100.25f;
  if (uns == 2) v = (float)((i * 1234567) % 9999991 - 5000000) * 0.0009765625f;
  if (uns == 3) v = (float)i * 2.0e7f + 0.5f;
  surf2Dwrite(v, dst, x, y);
})";
        std::string msl, err;
        CHECK(fe::MetalKernel::translate(src, "sf", msl, err), "surface kernel translates: " + err);
        if (device) {
            const int SW = 13, SH = 7, sn = (SW + 4) * (SH + 4);
            size_t combos = 0, bad = 0;
            auto gk = fe::MetalKernel::compileSource(src, "sf", err);
            CHECK(gk != nullptr, "surface kernel compiles: " + err);
            auto ck = fe::CompiledKernel::compileSource(src, "sf", err);
            for (TextureElementType ty : types) {
                if (!gk || !ck) break;
                size_t es;
                std::vector<uint8_t> a = texelsOf(ty, (size_t)SW * SH, es, false), b = texelsOf(ty, (size_t)SW * SH, es, false);
                std::vector<uint8_t> a2 = a, b2 = b;
                SurfaceId sa = 0, sb = 0, sa2 = 0, sb2 = 0;
                TM.createSurface(sa, a.data(), SW, SH, es, ty);
                TM.createSurface(sb, b.data(), SW, SH, es, ty);
                TM.createSurface(sa2, a2.data(), SW, SH, es, ty);
                TM.createSurface(sb2, b2.data(), SW, SH, es, ty);
                const int uns = ty == TextureElementType::FLOAT32 || ty == TextureElementType::FP16 ? 2
                                : ty == TextureElementType::UINT32 ? 3
                                : ty == TextureElementType::UINT8 || ty == TextureElementType::UINT16 ? 1 : 0;
                std::vector<float> og(sn, -1.0f), oc(sn, -2.0f);
                Arena arena;
                arena.add(og.data(), og.size() * 4);
                int ww = SW, hh = SH, un = uns, nn = sn;
                unsigned long long ha = sa, hb = sb, ha2 = sa2, hb2 = sb2;
                float* pg = og.data();
                float* pc = oc.data();
                void* ga[] = {&ha, &hb, &pg, &ww, &hh, &un, &nn};
                void* ca[] = {&ha2, &hb2, &pc, &ww, &hh, &un, &nn};
                std::string why;
                CHECK(gk->launch({(uint32_t)((sn + 63) / 64), 1, 1}, {64, 1, 1}, ga, 7, 0, arena.resolver(), &why),
                      "surface Metal launch: " + why);
                CHECK(ck->launch({(uint32_t)((sn + 63) / 64), 1, 1}, {64, 1, 1}, ca, 7), "surface CPU launch");
                const bool same = std::memcmp(og.data(), oc.data(), og.size() * 4) == 0 && b == b2 && a == a2;
                if (!same) {
                    for (int i = 0; i < sn; ++i)
                        if (std::memcmp(&og[i], &oc[i], 4)) { std::printf("  surface type %d read [%d]: gpu %g cpu %g\n", (int)ty, i, og[i], oc[i]); break; }
                    for (size_t k = 0; k < b.size(); ++k)
                        if (b[k] != b2[k]) { std::printf("  surface type %d write byte %zu: gpu %02x cpu %02x\n", (int)ty, k, b[k], b2[k]); break; }
                }
                ++combos;
                bad += !same;
                for (SurfaceId id : {sa, sb, sa2, sb2}) TM.destroySurface(id);
            }
            std::printf("texture      %zu surface element types, %zu failing\n", combos, bad);
            CHECK(bad == 0 && combos == 8, "surfaces: Metal reads and writes == CPU tier");
        }
    }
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
    {   // __match_any_sync / __match_all_sync on 32-bit ints, 64-bit ints differing only in
        // the high word, and float bit patterns (0 and -0 differ, NaNs with equal bits match),
        // with a full mask, in a divergent branch with a partial mask, and on half a warp.
        // A host reference: the lanes of a SIMD-group follow the linear thread index.
        Case c;
        c.name = "wmatch";
        c.src = R"(
extern "C" __global__ void wmatch(unsigned* o, const int* a, const long long* b, const float* f) {
  int t = threadIdx.y * blockDim.x + threadIdx.x;
  int i = blockIdx.x * (blockDim.x * blockDim.y) + t;
  int lane = t & 31;
  o[8 * i + 0] = __match_any_sync(0xffffffffu, a[i]);
  o[8 * i + 1] = __match_any_sync(0xffffffffu, b[i]);
  o[8 * i + 2] = __match_any_sync(0xffffffffu, f[i]);
  o[8 * i + 3] = 0;
  if (lane & 1) o[8 * i + 3] = __match_any_sync(0xaaaaaaaau, a[i]);
  int p = -1;
  o[8 * i + 4] = __match_all_sync(0xffffffffu, (i >> 5) % 3 == 0 ? 7 : a[i], &p);
  o[8 * i + 5] = (unsigned)p;
  int q = -1;
  unsigned m = 0;
  if (lane < 16) m = __match_all_sync(0x0000ffffu, (long long)(i >> 4) << 40, &q);
  o[8 * i + 6] = m;
  o[8 * i + 7] = (unsigned)q;
})";
        const int blocks = 24, threads = 16 * 8, n = blocks * threads;
        c.block = {16, 8, 1};
        c.grid = {(uint32_t)blocks, 1, 1};
        std::vector<uint32_t> a = ints(n, rng, 0, 3);
        for (int i = 160; i < 192; ++i) a[(size_t)i] = 2;   // a warp whose values all agree
        std::vector<uint64_t> b(n);
        std::vector<uint32_t> f(n);
        const uint32_t fv[4] = {0x00000000u, 0x80000000u, 0x3fc00000u, 0x7fc00001u};
        for (int i = 0; i < n; ++i) {
            b[(size_t)i] = ((uint64_t)(rng() % 3) << 32) | (rng() % 2);
            f[(size_t)i] = fv[rng() % 4];
        }
        c.bufs = {std::vector<uint32_t>(8 * n, 0), a, words64(b), f};
        c.isFloat = {false, false, false, false};
        c.order = {0, 1, 2, 3};
        c.host = [n](std::vector<std::vector<uint32_t>>& buf) {
            auto b64 = [&](int i) { return (uint64_t)buf[2][(size_t)2 * i] | (uint64_t)buf[2][(size_t)2 * i + 1] << 32; };
            for (int i = 0; i < n; ++i) {
                const int w = i & ~31, lane = i & 31;
                uint32_t* o = &buf[0][(size_t)8 * i];
                uint32_t ma = 0, mb = 0, mf = 0, mo = 0;
                bool allA = true;
                for (int l = 0; l < 32; ++l) {
                    const int j = w + l;
                    if (buf[1][(size_t)j] == buf[1][(size_t)i]) ma |= 1u << l;
                    if (b64(j) == b64(i)) mb |= 1u << l;
                    if (buf[3][(size_t)j] == buf[3][(size_t)i]) mf |= 1u << l;
                    if ((l & 1) && buf[1][(size_t)j] == buf[1][(size_t)i]) mo |= 1u << l;
                    if (buf[1][(size_t)j] != buf[1][(size_t)w]) allA = false;
                }
                const bool all = (i >> 5) % 3 == 0 || allA;
                o[0] = ma;
                o[1] = mb;
                o[2] = mf;
                o[3] = (lane & 1) ? mo : 0u;
                o[4] = all ? 0xffffffffu : 0u;
                o[5] = all ? 1u : 0u;
                o[6] = lane < 16 ? 0x0000ffffu : 0u;
                o[7] = lane < 16 ? 1u : 0xffffffffu;
            }
        };
        g_cases.push_back(c);
    }
    {   // __activemask: the lanes executing the call — a partial last warp (the lanes past n
        // returned) and a divergent branch
        Case c;
        c.name = "wactive";
        c.src = R"(
extern "C" __global__ void wactive(unsigned* o, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
  o[2 * i] = __activemask();
  if (threadIdx.x % 3 == 0) o[2 * i + 1] = __activemask();
})";
        const int n = 1000, blocks = 8;
        c.block = {128, 1, 1};
        c.grid = {(uint32_t)blocks, 1, 1};
        c.bufs = {std::vector<uint32_t>((size_t)2 * 128 * blocks, 0)};
        c.isFloat = {false};
        c.scalars = {scalar(n)};
        c.order = {0, -1};
        c.host = [n](std::vector<std::vector<uint32_t>>& buf) {
            for (int i = 0; i < n; ++i) {
                const int w = i & ~31;
                uint32_t live = 0, third = 0;
                for (int l = 0; l < 32; ++l)
                    if (w + l < n) {
                        live |= 1u << l;
                        if ((w + l) % 128 % 3 == 0) third |= 1u << l;
                    }
                buf[0][(size_t)2 * i] = live;
                if (i % 128 % 3 == 0) buf[0][(size_t)2 * i + 1] = third;
            }
        };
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
    {   // 64-bit atomics (the Vulkan tier's cases): add carrying into the high word, signed
        // min/max, and/or/xor and compare-and-swap on device memory — statements and locked
        // read-modify-writes in one kernel, so all run under the lock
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
        for (auto& x : a) x = r64();
        c.bufs = {words64({0, 0, ~0ull, 0}), words64({0x8000000000000000ull, 0x7fffffffffffffffull}),
                  words64({0, 0x500000005ull, 0, 0x100000005ull}), words64(a)};
        c.isFloat = {false, false, false, false};
        c.scalars = {scalar(n)};
        c.order = {0, 1, 2, 3, -1};
        g_cases.push_back(c);
    }
    {   // 64-bit add/sub/and/or/xor statements as two 32-bit atomics (carries and borrows
        // into the high word): device memory and a 64-bit struct member, then __shared__
        const int n = 5000, blocks = (n + 127) / 128;
        std::mt19937_64 r64(21);
        std::vector<uint64_t> a(n);
        for (int i = 0; i < n; ++i) a[(size_t)i] = i % 4 == 0 ? ~0ull - (r64() & 0xffff) : r64();   // carries in every word
        Case c;
        c.name = "i64split";
        c.src = R"(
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
})";
        c.block = {128, 1, 1};
        c.grid = {(uint32_t)blocks, 1, 1};
        c.bufs = {words64({1, 0xffffffffull, 5, 0, ~0ull, 0}), words64({0, ~0ull, 7, 0, 0, 0}),
                  words64({3, 0xfffffffffull, 4, 0}), words64(a)};
        c.order = {0, 1, 2, 3, -1};
        c.isFloat.assign(c.bufs.size(), false);
        c.scalars = {scalar(n)};
        g_cases.push_back(c);
        c.name = "si64split";
        c.src = R"(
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
})";
        c.bufs = {std::vector<uint32_t>((size_t)2 * 4 * blocks, 0), words64(a)};
        c.order = {0, 1, -1};
        c.isFloat.assign(c.bufs.size(), false);
        g_cases.push_back(c);
    }
    {   // locked 64-bit adds under heavy contention: every thread on one word (its old value
        // used, so it runs under the lock), the sum exact — a lost update shows. (One lock
        // serializes them all: 2^18 and 2^15 threads ran past the CI GPU's watchdog.)
        Case c;
        c.name = "i64hot";
        c.src = R"(
extern "C" __global__ void i64hot(unsigned long long* c, const long long* a, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
  unsigned long long o = atomicAdd(&c[0], (unsigned long long)a[i]);
  if (o == 0x0123456789abcdefull) c[1] += 1;
  atomicMax(&c[2], (unsigned long long)a[i] >> 1);
})";
        const int n = 1 << 13;
        c.block = {256, 1, 1};
        c.grid = {(uint32_t)(n / 256), 1, 1};
        std::mt19937_64 r64(17);
        std::vector<uint64_t> a(n);
        for (auto& x : a) x = r64();
        c.bufs = {words64({0, 0, 0}), words64(a)};
        c.isFloat = {false, false};
        c.scalars = {scalar(n)};
        c.order = {0, 1, -1};
        g_cases.push_back(c);
    }
    {   // 64-bit atomics on __shared__ memory, locked per threadgroup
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
        const int n = 4000, blocks = (n + 127) / 128;
        c.block = {128, 1, 1};
        c.grid = {(uint32_t)blocks, 1, 1};
        std::mt19937_64 r64(13);
        std::vector<uint64_t> a(n);
        for (auto& x : a) x = r64();
        c.bufs = {std::vector<uint32_t>((size_t)2 * 3 * blocks, 0), words64(a)};
        c.isFloat = {false, false};
        c.scalars = {scalar(n)};
        c.order = {0, 1, -1};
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

// double: binary64 in software on the GPU (the soft-double prelude, msl_codegen.cpp). Operands
// mix specials (+-0, subnormals, infinities, NaNs, values at the conversion limits, rounding
// ties) with random bit patterns and ranges; results are bit-exact with the CPU tiers' doubles.
// sin(pi x), cos(pi x) on the host (C23's sinpi/cospi are not in every libm): x reduced exactly
// to a multiple of 1/2 and |d| <= 1/4, so pi * d rounds once
static double sinCosPi(double x, bool cosine) {
    if (!std::isfinite(x)) return std::nan("");
    const double r = std::fmod(x, 2.0), q = std::nearbyint(2.0 * r), d = r - 0.5 * q;
    const int k = (((int)q % 4) + 4 + (cosine ? 1 : 0)) % 4;
    const double s = std::sin(3.14159265358979323846 * d), c = std::cos(3.14159265358979323846 * d);
    const double v = k == 0 ? s : k == 1 ? c : k == 2 ? -s : -c;
    return v != 0.0 ? v : cosine ? 0.0 : std::copysign(0.0, x);
}
static double sinPi(double x) { return sinCosPi(x, false); }
static double cosPi(double x) { return sinCosPi(x, true); }
static double dblGen(std::mt19937_64& r) {
    uint64_t u;
    double x;
    switch (r() % 10) {
        case 0: u = r(); break;
        case 1: u = r() & 0x800fffffffffffffull; if (r() % 2) u |= (uint64_t)(r() % 3) << 52; break;   // subnormal / tiny
        case 2: u = (r() & 0x800fffffffffffffull) | ((uint64_t)(0x7fe - r() % 3) << 52); break;         // huge
        case 3: {
            static const double sp[] = {0.0, -0.0, INFINITY, -INFINITY, NAN, 1.0, -1.0, 0.5, -0.5, 1.5, 2.5, -2.5, 3.0,
                                        0.49999999999999994, 4503599627370497.0, 9223372036854775808.0,
                                        -9223372036854775808.0, 1.8446744073709552e19, 2147483647.0, 2147483648.0,
                                        -2147483648.0, -2147483649.0, 4294967295.0, 4294967296.0, 127.5, -128.9,
                                        255.9, 65535.5, 32767.9, -32769.0};
            return sp[r() % (sizeof sp / sizeof *sp)];
        }
        case 4: return (double)(int64_t)r() / (double)(1 << (r() % 20));
        case 5: return (double)(int32_t)r() / 7.0;
        case 6: u = (r() & 0x800fffffffffffffull) | ((uint64_t)(0x3ff + (int)(r() % 130) - 65) << 52); break;
        default: { const double v = std::ldexp((double)(r() >> 11), (int)(r() % 120) - 110); return r() % 2 ? -v : v; }
    }
    std::memcpy(&x, &u, 8);
    return x;
}
template <typename T> static std::vector<uint32_t> wordsOf(const std::vector<T>& v) {
    std::vector<uint32_t> w((v.size() * sizeof(T) + 3) / 4, 0);
    std::memcpy(w.data(), v.data(), v.size() * sizeof(T));
    return w;
}
static void doubleCases() {
    std::mt19937_64 r(2026);
    const int n = 4096;
    auto dbls = [&](size_t m) { std::vector<double> v(m); for (auto& x : v) x = dblGen(r); return v; };
    Case base;
    base.block = {128, 1, 1};
    base.grid = {(uint32_t)(n / 128), 1, 1};
    base.scalars = {scalar(n)};
    {   // add, subtract, multiply, divide, sqrt, fma (z = -(x*y) half the time: cancellation), floor/ceil/fabs
        Case c = base;
        c.name = "darith";
        c.src = R"(
extern "C" __global__ void darith(const double* a, const double* b, const double* c, double* o, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
  double x = a[i], y = b[i], z = c[i];
  o[8 * i] = x + y; o[8 * i + 1] = x - y; o[8 * i + 2] = x * y; o[8 * i + 3] = x / y;
  o[8 * i + 4] = sqrt(x); o[8 * i + 5] = fma(x, y, z); o[8 * i + 6] = -x; o[8 * i + 7] = fabs(y) + floor(z) * ceil(x);
})";
        auto a = dbls(n), b = dbls(n), z = dbls(n);
        for (int i = 0; i < n; i += 2) z[(size_t)i] = -(a[(size_t)i] * b[(size_t)i]);
        for (int i = 1; i < n; i += 8) b[(size_t)i] = std::nextafter(a[(size_t)i], INFINITY);
        c.bufs = {wordsOf(a), wordsOf(b), wordsOf(z), std::vector<uint32_t>((size_t)16 * n, 0)};
        c.order = {0, 1, 2, 3, -1};
        c.isFloat.assign(4, false);
        c.dblNan.assign(4, true);
        g_cases.push_back(c);
    }
    {   // comparisons, truth values, ?: and a double condition
        Case c = base;
        c.name = "dcmp";
        c.src = R"(
extern "C" __global__ void dcmp(const double* a, const double* b, int* o, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
  double x = a[i], y = b[i];
  int m = 0;
  if (x == y) m |= 1;
  if (x != y) m |= 2;
  if (x < y) m |= 4;
  if (x <= y) m |= 8;
  if (x > y) m |= 16;
  if (x >= y) m |= 32;
  if (!x) m |= 64;
  if (x && y) m |= 128;
  if (x || y) m |= 256;
  if (y) m |= 512;
  m |= (x < 1.5 ? 1 : 0) << 10;
  m |= (int)(x > 2) << 11;
  o[i] = m;
  o[n + i] = x == y ? 7 : y < x ? 3 : -1;
})";
        auto a = dbls(n), b = dbls(n);
        for (int i = 0; i < n; i += 3) b[(size_t)i] = a[(size_t)i];
        for (int i = 1; i < n; i += 7) a[(size_t)i] = i % 2 ? 0.0 : -0.0;
        c.bufs = {wordsOf(a), wordsOf(b), std::vector<uint32_t>((size_t)2 * n, 0)};
        c.order = {0, 1, 2, -1};
        c.isFloat.assign(3, false);
        c.dblNan = {true, true, false};
        g_cases.push_back(c);
    }
    {   // conversions both ways: saturating to every integer width (NaN -> 0), from 64-bit
        // integers (rounded), float and back
        Case c = base;
        c.name = "dconv";
        c.src = R"(
extern "C" __global__ void dconv(const double* a, const long long* l, const unsigned long long* ul, const int* iv,
                                 const unsigned* uv, const float* fv, float* of, int* oi, unsigned* ou,
                                 long long* ol, unsigned long long* oul, double* od, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
  double x = a[i];
  of[i] = (float)x;
  oi[6 * i] = (int)x; oi[6 * i + 1] = (short)x; oi[6 * i + 2] = (char)x;
  oi[6 * i + 3] = (unsigned char)x; oi[6 * i + 4] = (unsigned short)x; oi[6 * i + 5] = x != 0.0;
  ou[i] = (unsigned)x; ol[i] = (long long)x; oul[i] = (unsigned long long)x;
  od[6 * i] = (double)l[i]; od[6 * i + 1] = (double)ul[i]; od[6 * i + 2] = iv[i];
  od[6 * i + 3] = uv[i]; od[6 * i + 4] = fv[i]; od[6 * i + 5] = (float)x;
  int k = x; unsigned u = x; long long q = x;
  oi[6 * i] += k - (int)x; ou[i] += u - (unsigned)x; ol[i] += q - (long long)x;
})";
        std::vector<long long> l(n);
        std::vector<unsigned long long> ul(n);
        std::vector<int> iv(n);
        std::vector<unsigned> uv(n);
        std::vector<float> fv(n);
        for (int i = 0; i < n; ++i) {
            l[(size_t)i] = (long long)r() >> (r() % 64);
            ul[(size_t)i] = r() >> (1 + r() % 63);   // below 2^63 (the CPU tiers hold 64-bit integers signed)
            iv[(size_t)i] = (int)r();
            uv[(size_t)i] = (unsigned)r();
            fv[(size_t)i] = (float)dblGen(r);
            if (i % 5 == 0) { const uint32_t w = (uint32_t)r(); std::memcpy(&fv[(size_t)i], &w, 4); }
        }
        c.bufs = {wordsOf(dbls(n)), wordsOf(l), wordsOf(ul), wordsOf(iv), wordsOf(uv), wordsOf(fv),
                  std::vector<uint32_t>((size_t)n, 0), std::vector<uint32_t>((size_t)6 * n, 0),
                  std::vector<uint32_t>((size_t)n, 0), std::vector<uint32_t>((size_t)2 * n, 0),
                  std::vector<uint32_t>((size_t)2 * n, 0), std::vector<uint32_t>((size_t)12 * n, 0)};
        c.order = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, -1};
        c.isFloat.assign(c.bufs.size(), false);
        c.isFloat[5] = c.isFloat[6] = true;
        c.dblNan.assign(c.bufs.size(), false);
        c.dblNan[0] = c.dblNan[11] = true;
        g_cases.push_back(c);
    }
    {   // the transcendentals (fdlibm's algorithms on the soft binary64), against the host's libm
        Case c = base;
        c.name = "dmath";
        c.src = R"(
extern "C" __global__ void dmath(const double* a, const double* b, const double* m, double* o, double* og,
                                  int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
  double x = a[i], y = b[i], u = m[i];
  int k = 36 * i;
  o[k] = exp(u); o[k + 1] = exp2(u); o[k + 2] = exp10(u); o[k + 3] = expm1(u);
  o[k + 4] = log(x); o[k + 5] = log2(x); o[k + 6] = log10(x); o[k + 7] = log1p(x);
  o[k + 8] = pow(x, y); o[k + 9] = sin(x); o[k + 10] = cos(x); o[k + 11] = tan(x);
  o[k + 12] = asin(u); o[k + 13] = acos(u); o[k + 14] = atan(x); o[k + 15] = atan2(x, y);
  o[k + 16] = sinh(u); o[k + 17] = cosh(u); o[k + 18] = tanh(u); o[k + 19] = asinh(x);
  o[k + 20] = acosh(x); o[k + 21] = atanh(u); o[k + 22] = cbrt(x); o[k + 23] = rcbrt(x);
  o[k + 24] = rsqrt(x); o[k + 25] = hypot(x, y); o[k + 26] = fmod(x, y); o[k + 27] = remainder(x, y);
  o[k + 28] = erf(u); o[k + 29] = erfc(u); o[k + 30] = pow(u, y); o[k + 31] = exp(-u * u) * (2.0 + sin(u));
  o[k + 32] = sinpi(x); o[k + 33] = cospi(x); o[k + 34] = sinpi(u); o[k + 35] = cospi(u * 0.125);
  double g = x > -23.0001 && x < -2.2637 ? -x : x;   // lgamma: not near its zeros between the poles
  og[4 * i] = lgamma(g); og[4 * i + 1] = lgamma(-23.5 - fabs(u)); og[4 * i + 2] = tgamma(fmax(u * 0.25, -170.0));
  og[4 * i + 3] = tgamma(fmax(y, -170.0));
})";
        // x: every range and the specials; y: the same, or small (pow, fmod); u: moderate
        // values, where the functions are neither 0, 1 nor infinite
        std::vector<double> a = dbls(n), b = dbls(n), m(n);
        std::uniform_real_distribution<double> U(-1.0, 1.0);
        for (int i = 0; i < n; ++i) {
            if (i % 2) b[(size_t)i] = U(r) * 8.0;
            if (i % 3 == 0) a[(size_t)i] = std::fabs(a[(size_t)i]);   // pow: positive bases
            m[(size_t)i] = i % 4 == 0 ? dblGen(r) : U(r) * (i % 4 == 1 ? 1.0 : i % 4 == 2 ? 30.0 : 700.0);
        }
        c.bufs = {wordsOf(a), wordsOf(b), wordsOf(m), std::vector<uint32_t>((size_t)72 * n, 0),
                  std::vector<uint32_t>((size_t)8 * n, 0)};
        c.order = {0, 1, 2, 3, 4, -1};
        c.isFloat.assign(5, false);
        c.dblNan.assign(5, true);
        // each within 2 ulps of the exact result, the host's libm too; lgamma and tgamma within
        // 4 and 3 ulps of it (fdlibm's and 4.3BSD's algorithms), the host's to some ulps more;
        // tgamma above -170: below, macOS's libm has 4.3BSD's error-sign bug (300 ulps)
        c.dblUlps = {0, 0, 0, 4, 16};
        c.host = [n](std::vector<std::vector<uint32_t>>& h) {   // no CPU tier offers all of these
            auto in = [&](int bi, int i) { double v; std::memcpy(&v, &h[(size_t)bi][(size_t)2 * i], 8); return v; };
            for (int i = 0; i < n; ++i) {
                const double x = in(0, i), y = in(1, i), u = in(2, i);
                const double r[36] = {std::exp(u), std::exp2(u), std::pow(10.0, u), std::expm1(u), std::log(x),
                                      std::log2(x), std::log10(x), std::log1p(x), std::pow(x, y), std::sin(x),
                                      std::cos(x), std::tan(x), std::asin(u), std::acos(u), std::atan(x),
                                      std::atan2(x, y), std::sinh(u), std::cosh(u), std::tanh(u), std::asinh(x),
                                      std::acosh(x), std::atanh(u), std::cbrt(x), 1.0 / std::cbrt(x),
                                      1.0 / std::sqrt(x), std::hypot(x, y), std::fmod(x, y), std::remainder(x, y),
                                      std::erf(u), std::erfc(u), std::pow(u, y),
                                      std::exp(-u * u) * (2.0 + std::sin(u)), sinPi(x), cosPi(x), sinPi(u),
                                      cosPi(u * 0.125)};
                std::memcpy(&h[3][(size_t)72 * i], r, sizeof r);
                const double rg[4] = {std::lgamma(x > -23.0001 && x < -2.2637 ? -x : x),
                                      std::lgamma(-23.5 - std::fabs(u)), std::tgamma(std::fmax(u * 0.25, -170.0)),
                                      std::tgamma(std::fmax(y, -170.0))};
                std::memcpy(&h[4][(size_t)8 * i], rg, sizeof rg);
            }
        };
        g_cases.push_back(c);
    }
    {   // sincos / sincosf / __sincosf: writes through two pointers (locals, global memory)
        Case c = base;
        c.name = "sincosk";
        c.src = R"(
extern "C" __global__ void sincosk(const float* f, const double* d, float* of, double* od, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
  float s, co;
  sincosf(f[i], &s, &co);
  of[4 * i] = s; of[4 * i + 1] = co;
  __sincosf(f[i] * 0.5f, of + 4 * i + 2, &of[4 * i + 3]);
  double ds, dc;
  int k = i;
  sincos(d[k++] * 2.0, &ds, &dc);   // the argument is evaluated once
  od[3 * i] = ds; od[3 * i + 1] = dc; od[3 * i + 2] = k - i;
})";
        std::vector<float> f(n);
        std::vector<double> d(n);
        std::uniform_real_distribution<double> U(-20, 20);
        for (int i = 0; i < n; ++i) { f[(size_t)i] = (float)U(r); d[(size_t)i] = U(r); }
        c.bufs = {wordsOf(f), wordsOf(d), std::vector<uint32_t>((size_t)4 * n, 0),
                  std::vector<uint32_t>((size_t)6 * n, 0)};
        c.order = {0, 1, 2, 3, -1};
        c.isFloat.assign(4, false);
        c.isFloat[2] = true;
        c.cmp = Cmp::Tight;   // MSL's precise sin/cos and the host's differ in the last bit
        c.dblNan.assign(4, false);
        c.dblNan[3] = true;
        c.dblUlps = {0, 0, 0, 4};   // fdlibm on the GPU, the host's libm on the CPU tier
        g_cases.push_back(c);
    }
    {   // loops carrying doubles (for, while, do-while), Newton's square root
        Case c = base;
        c.name = "dloop";
        c.src = R"(
extern "C" __global__ void dloop(const double* a, double* o, int n, int iters) {
  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
  double x = a[i], s = 0.0, t = 1.0;
  for (int k = 0; k < iters; ++k) {
    s = s * x + 1.0 / (k + 1);
    t *= 0.5 + x;
    if (t > 1e30 || t < -1e30) t = 1.0;
  }
  double r = x > 0 ? x : -x;
  double g = r * 0.5 + 0.5;
  int m = 0;
  while (m < 60 && fabs(g * g - r) > 1e-12 * r) { g = 0.5 * (g + r / g); ++m; }
  double h = 0.0;
  do { h += 0.1; } while (h < r && h < 3.0);
  o[4 * i] = s; o[4 * i + 1] = t; o[4 * i + 2] = g + m; o[4 * i + 3] = h;
})";
        std::vector<double> a(n);
        std::uniform_real_distribution<double> U(-3, 3);
        for (auto& x : a) x = U(r);
        c.bufs = {wordsOf(a), std::vector<uint32_t>((size_t)8 * n, 0)};
        c.order = {0, 1, -1, -2};
        c.scalars = {scalar(n), scalar(40)};
        c.isFloat.assign(2, false);
        c.dblNan.assign(2, true);
        g_cases.push_back(c);
    }
    {   // float and int arithmetic with double literals, compound assignments of a double to
        // float / int / __half, ++/-- on a double, struct members, __device__ helpers
        Case c = base;
        c.name = "dmixed";
        c.src = R"(
struct DP { double v; int k; double w; };
__device__ double hsq(double x, float y) { return x * x + y; }
__device__ float half3(double x) { return x / 3; }
extern "C" __global__ void dmixed(const float* f, const DP* p, float* of, int* oi, double* od, __half* oh,
                                  DP* op, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
  float x = f[i];
  float y = x * 0.1;
  float z = x; z += 0.3; z *= 1.5; z -= 1e-3; z /= 0.7;
  int k = (int)(x * 3.0); k += 2.5; k -= 0.75; k *= 1.25;
  double d = p[i].v; d++; d += p[i].w; --d;
  double e = d--;
  double q = hsq(d, x) / (p[i].k ? 3.0 : 7);
  __half h = __float2half(x); h += 0.25; h *= 3.0;
  of[3 * i] = y; of[3 * i + 1] = z; of[3 * i + 2] = half3(q) + 2.5;
  oi[3 * i] = k; oi[3 * i + 1] = (d > e) + (!d) * 2 + (d && x) * 4 + (d ? 8 : 0); oi[3 * i + 2] = d < x;
  od[3 * i] = q; od[3 * i + 1] = e; od[3 * i + 2] = x > 0 ? d : 2.0f;
  oh[i] = h;
  DP r = p[i];
  r.v = r.v * 2.0 - 1; r.w = -r.w; r.k = r.k + 1;
  op[i] = r;
})";
        std::vector<float> f(n);
        std::uniform_real_distribution<float> U(-100, 100);
        for (auto& x : f) x = U(r);
        std::vector<uint8_t> p((size_t)24 * n, 0);
        std::uniform_real_distribution<double> V(-1e3, 1e3);
        for (int i = 0; i < n; ++i) {
            const double v = V(r), w = V(r);
            const int k = (int)(r() % 2);
            std::memcpy(&p[(size_t)24 * i], &v, 8);
            std::memcpy(&p[(size_t)24 * i + 8], &k, 4);
            std::memcpy(&p[(size_t)24 * i + 16], &w, 8);
        }
        c.bufs = {wordsOf(f), wordsOf(p), std::vector<uint32_t>((size_t)3 * n, 0), std::vector<uint32_t>((size_t)3 * n, 0),
                  std::vector<uint32_t>((size_t)6 * n, 0), std::vector<uint32_t>((size_t)n / 2, 0),
                  std::vector<uint32_t>((size_t)6 * n, 0)};
        c.order = {0, 1, 2, 3, 4, 5, 6, -1};
        c.isFloat = {true, false, true, false, false, false, false};
        c.dblNan.assign(c.bufs.size(), false);
        c.dblNan[4] = true;
        c.halfNan.assign(c.bufs.size(), false);
        c.halfNan[5] = true;
        g_cases.push_back(c);
    }
    {   // atomicAdd / atomicExch on doubles (under the 64-bit atomics' lock): multiples of 1/4,
        // so every order of the additions gives the same sums
        Case c = base;
        c.name = "datomic";
        c.src = R"(
extern "C" __global__ void datomic(double* acc, const double* v, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
  atomicAdd(&acc[i % 7], v[i]);
  atomicAdd(&acc[7], 1.0);
  if (i == 5) atomicExch(&acc[8], v[i]);
})";
        std::vector<double> v(n);
        for (auto& x : v) x = (double)((int)(r() % 512) - 256) * 0.25;
        c.bufs = {wordsOf(std::vector<double>(9, 0.5)), wordsOf(v)};
        c.order = {0, 1, -1};
        c.isFloat.assign(2, false);
        c.dblNan.assign(2, true);
        g_cases.push_back(c);
    }
    {   // the exact functions no CPU tier compiles (trunc, round, rint, copysign, fdim, ...): a host
        // reference; fmin / fmax: a NaN operand gives the other, -0 orders below +0
        Case c = base;
        c.name = "dfn";
        c.src = R"(
extern "C" __global__ void dfn(const double* a, const double* b, double* o, int* oi, long long* ol, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
  double x = a[i], y = b[i];
  o[11 * i] = trunc(x); o[11 * i + 1] = round(x); o[11 * i + 2] = rint(x); o[11 * i + 3] = copysign(x, y);
  o[11 * i + 4] = fdim(x, y); o[11 * i + 5] = floor(x); o[11 * i + 6] = ceil(x); o[11 * i + 7] = fmin(x, y);
  o[11 * i + 8] = fmax(x, y); o[11 * i + 9] = __longlong_as_double(__double_as_longlong(x) ^ 1);
  o[11 * i + 10] = max(x, 0.5) + min(y, -0.5);
  oi[4 * i] = isnan(x); oi[4 * i + 1] = isinf(x); oi[4 * i + 2] = isfinite(x); oi[4 * i + 3] = signbit(x);
  ol[i] = __double_as_longlong(y);
})";
        auto a = dbls(n), b = dbls(n);
        for (auto* v : {&a, &b})   // signalling NaNs quietened (fmin / fmax of one differ between CPUs)
            for (auto& x : *v) {
                uint64_t u;
                std::memcpy(&u, &x, 8);
                if (std::isnan(x)) u |= 0x0008000000000000ull;
                std::memcpy(&x, &u, 8);
            }
        c.bufs = {wordsOf(a), wordsOf(b), std::vector<uint32_t>((size_t)22 * n, 0), std::vector<uint32_t>((size_t)4 * n, 0),
                  std::vector<uint32_t>((size_t)2 * n, 0)};
        c.order = {0, 1, 2, 3, 4, -1};
        c.isFloat.assign(5, false);
        c.dblNan = {true, true, true, false, false};
        c.host = [a, b, n](std::vector<std::vector<uint32_t>>& o) {
            auto fmn = [](double p, double q, bool mx) {
                if (std::isnan(p)) return q;
                if (std::isnan(q)) return p;
                if (p == q) return std::signbit(p) != mx ? p : q;
                return (mx ? p > q : p < q) ? p : q;
            };
            for (int i = 0; i < n; ++i) {
                const double x = a[(size_t)i], y = b[(size_t)i];
                int64_t xb;
                std::memcpy(&xb, &x, 8);
                xb ^= 1;
                double xf;
                std::memcpy(&xf, &xb, 8);
                const double d[11] = {std::trunc(x), std::round(x), std::nearbyint(x), std::copysign(x, y),
                                      std::fdim(x, y), std::floor(x), std::ceil(x), fmn(x, y, false), fmn(x, y, true),
                                      xf, fmn(x, 0.5, true) + fmn(y, -0.5, false)};
                std::memcpy(&o[2][(size_t)22 * i], d, 88);
                const int k[4] = {std::isnan(x) ? 1 : 0, std::isinf(x) ? 1 : 0, std::isfinite(x) ? 1 : 0, std::signbit(x) ? 1 : 0};
                std::memcpy(&o[3][(size_t)4 * i], k, 16);
                std::memcpy(&o[4][(size_t)2 * i], &y, 8);
            }
        };
        g_cases.push_back(c);
    }
    {   // a __shared__ double tree reduction (a fixed order of additions: exact)
        Case c = base;
        c.name = "dsum";
        c.src = R"(
extern "C" __global__ void dsum(const double* a, double* o) {
  __shared__ double s[128];
  int t = threadIdx.x;
  s[t] = a[blockIdx.x * 128 + t] * 1.5;
  __syncthreads();
  for (int w = 64; w > 0; w >>= 1) { if (t < w) s[t] += s[t + w]; __syncthreads(); }
  if (t == 0) o[blockIdx.x] = s[0] / 3.0;
})";
        std::vector<double> a(n);
        std::uniform_real_distribution<double> U(-1e6, 1e6);
        for (auto& x : a) x = U(r);
        c.bufs = {wordsOf(a), std::vector<uint32_t>((size_t)2 * (n / 128), 0)};
        c.order = {0, 1};
        c.scalars.clear();
        c.isFloat.assign(2, false);
        c.dblNan.assign(2, true);
        g_cases.push_back(c);
    }
    {   // shuffles of doubles and 64-bit integers (as two words), __match_any_sync on doubles:
        // a host reference (CUDA's segment rules, as the 32-bit shuffle cases)
        Case c = base;
        c.name = "dshfl";
        c.src = R"(
extern "C" __global__ void dshfl(const double* a, const long long* l, double* o, long long* ol, unsigned* om) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  double x = a[i];
  o[2 * i] = __shfl_xor_sync(0xffffffffu, x, 5);
  o[2 * i + 1] = __shfl_down_sync(0xffffffffu, x * 2.0, 3, 16);
  ol[i] = __shfl_up_sync(0xffffffffu, l[i], 2) + __shfl_sync(0xffffffffu, l[i], 7);
  om[i] = __match_any_sync(0xffffffffu, a[(i & ~31) + i % 3]);
})";
        auto a = dbls(n);
        for (auto& x : a) if (std::isnan(x)) x = 1.0;   // __match_any_sync compares bits
        std::vector<long long> l(n);
        for (auto& x : l) x = (long long)r();
        for (int i = 2; i < n; i += 32) a[(size_t)i] = a[(size_t)i - 2];   // a group of equal values
        c.bufs = {wordsOf(a), wordsOf(l), std::vector<uint32_t>((size_t)4 * n, 0), std::vector<uint32_t>((size_t)2 * n, 0),
                  std::vector<uint32_t>((size_t)n, 0)};
        c.order = {0, 1, 2, 3, 4};
        c.scalars.clear();
        c.isFloat.assign(5, false);
        c.dblNan = {true, false, true, false, false};
        c.host = [a, l, n](std::vector<std::vector<uint32_t>>& o) {
            for (int i = 0; i < n; ++i) {
                const int w = i & ~31, lane = i & 31;
                auto at = [&](int ln) { return a[(size_t)(w + ln)]; };
                const double sx = at(lane ^ 5);
                const int seg = lane & ~15, dn = lane + 3;
                const double sd = (dn <= seg + 15 ? at(dn) : at(lane)) * 2.0;
                std::memcpy(&o[2][(size_t)4 * i], &sx, 8);
                std::memcpy(&o[2][(size_t)4 * i + 2], &sd, 8);
                const long long up = lane >= 2 ? l[(size_t)(w + lane - 2)] : l[(size_t)i];
                const long long v = (long long)((uint64_t)up + (uint64_t)l[(size_t)(w + 7)]);
                std::memcpy(&o[3][(size_t)2 * i], &v, 8);
                auto key = [&](int ln) {
                    const double d = a[(size_t)(w + (w + ln) % 3)];
                    uint64_t u;
                    std::memcpy(&u, &d, 8);
                    return u;
                };
                uint32_t m = 0;
                for (int j = 0; j < 32; ++j) m |= key(j) == key(lane) ? 1u << j : 0u;
                o[4][(size_t)i] = m;
            }
        };
        g_cases.push_back(c);
    }
}

// A launch with locked 64-bit atomics runs in several dispatches: together they cover every
// block once, and each thread sees its place in the whole grid.
static void batches(bool device) {
    for (uint32_t gx : {1u, 5u, 8u})
        for (uint32_t gy : {1u, 3u, 7u})
            for (uint32_t gz : {1u, 4u})
                for (uint64_t budget = 0; budget <= (uint64_t)gx * gy * gz + 1; ++budget) {
                    std::vector<int> seen((size_t)gx * gy * gz, 0);
                    bool ok = true;
                    uint64_t done = 0;
                    while (ok && done < seen.size()) {
                        const fe::MslBatch b = fe::mslNextBatch(gx, gy, gz, done, budget);
                        ok = b.blocks() >= 1 && b.blocks() <= std::max<uint64_t>(budget, 1) && b.base[0] + b.size[0] <= gx &&
                             b.base[1] + b.size[1] <= gy && b.base[2] + b.size[2] <= gz;
                        for (uint32_t z = 0; ok && z < b.size[2]; ++z)
                            for (uint32_t y = 0; y < b.size[1]; ++y)
                                for (uint32_t x = 0; x < b.size[0]; ++x)
                                    ++seen[(size_t)((b.base[2] + z) * gy + b.base[1] + y) * gx + b.base[0] + x];
                        done += b.blocks();
                    }
                    ok = ok && std::all_of(seen.begin(), seen.end(), [](int n) { return n == 1; });
                    CHECK(ok, "batches cover a " + std::to_string(gx) + "x" + std::to_string(gy) + "x" + std::to_string(gz) +
                                  " grid once, budget " + std::to_string(budget));
                }
    const char* src = R"(
extern "C" __global__ void parts(unsigned long long* c, unsigned long long* olds, int* where) {
  int b = (blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
  int i = b * blockDim.x + threadIdx.x;
  olds[i] = atomicExch(&c[threadIdx.x], (unsigned long long)b + 1ull);
  where[i] = blockIdx.x + 100 * blockIdx.y + 10000 * blockIdx.z + 1000000 * (gridDim.x + gridDim.y + gridDim.z);
})";
    std::string msl, err;
    CHECK(fe::MetalKernel::translate(src, "parts", msl, err), "parts translates: " + err);
    CHECK(msl.find("vgre_bid + uint3(*(constant packed_uint3*)(vgre_args + 24))") != std::string::npos &&
              msl.find("uint3(*(constant packed_uint3*)(vgre_args + 36))") != std::string::npos,
          "the first block and the grid come from the argument block");
    if (!device) return;
    auto gk = fe::MetalKernel::compileSource(src, "parts", err);
    CHECK(gk != nullptr, "parts compiles: " + err);
    if (!gk) return;
    const uint32_t gx = 7, gy = 5, gz = 9, t = 64;   // 20160 threads: more than the first command buffer runs
    const size_t blocks = (size_t)gx * gy * gz, n = blocks * t;
    std::vector<uint64_t> c(t, 0), olds(n, ~0ull);
    std::vector<int> where(n, -1);
    Arena arena;
    arena.add(c.data(), c.size() * 8);
    arena.add(olds.data(), olds.size() * 8);
    arena.add(where.data(), where.size() * 4);
    void *pc = c.data(), *po = olds.data(), *pw = where.data();
    void* args[] = {&pc, &po, &pw};
    std::string why;
    CHECK(gk->launch({gx, gy, gz}, {t, 1, 1}, args, 3, 0, arena.resolver(), &why), "parts launch: " + why);
    bool place = true, once = true;
    for (size_t b = 0; b < blocks; ++b)
        for (size_t k = 0; k < t; ++k)
            place = place && where[b * t + k] == (int)(b % gx + 100 * (b / gx % gy) + 10000 * (b / (gx * gy)) + 1000000 * (gx + gy + gz));
    for (size_t k = 0; k < t; ++k) {   // each lane's word held 0 and every block's value, each given back once
        std::vector<int> seen(blocks + 1, 0);
        for (size_t b = 0; b < blocks; ++b)
            if (olds[b * t + k] <= blocks) ++seen[(size_t)olds[b * t + k]]; else once = false;
        if (c[k] <= blocks) ++seen[(size_t)c[k]]; else once = false;
        once = once && std::all_of(seen.begin(), seen.end(), [](int v) { return v == 1; });
    }
    CHECK(place, "parts: blockIdx and gridDim are the whole launch's");
    CHECK(once, "parts: every block ran once");
}

int main() {
    buildCases();
    doubleCases();
    std::string dev;
    const bool device = fe::MetalKernel::deviceAvailable(&dev);
    std::printf("Metal device: %s\n", device ? dev.c_str() : ("none (" + dev + ")").c_str());

    for (Case& c : g_cases) runCase(c, device);
    printfCase(device);
    textureCases(device);
    batches(device);
    hotAtomics(device, 1 << 13);
    hotAtomics(device, 1 << 15);   // in one command buffer it ran past the CI GPU's watchdog

    // Kernels outside the subset are rejected, with the reason.
    struct Out { const char* src; const char* why; };
    const Out outside[] = {
        {"extern \"C\" __global__ void d(double* o) { atomicMax(o, 1.0); }", "on a double"},
        {"struct P { int a; };\n"
         "extern \"C\" __global__ void d(unsigned* o, const P* p) { o[threadIdx.x] = __match_any_sync(0xffffffffu, p[0]); }",
         "not a 32-bit int, float or 64-bit int"},
        {"struct P { int a; };\n"
         "extern \"C\" __global__ void d(P* o) { o[threadIdx.x] = __shfl_down_sync(0xffffffffu, o[threadIdx.x], 1); }",
         "not a 32-bit int or float"},
        {"extern \"C\" __global__ void d(int* o) { printf(\"%p\\n\", o); }", "printf of a pointer"},
        {"__device__ int f(int x) { return x ? f(x - 1) + 1 : 0; }\n"
         "extern \"C\" __global__ void d(int* o) { o[0] = f(o[0]); }", "recursion"},
        {"__device__ void h(int* o) { __shared__ int s[4]; s[0] = 1; o[0] = s[0]; }\n"
         "extern \"C\" __global__ void d(int* o) { h(o); }", "__shared__ in a __device__ helper"},
    };
    for (const Out& o : outside) {
        std::string msl, err;
        const bool ok = fe::MetalKernel::translate(o.src, "d", msl, err);
        CHECK(!ok && err.find(o.why) != std::string::npos, std::string("rejects ") + o.why + ": " + err);
    }

    {   // 64-bit atomics: statements split into 32-bit atomics without locks; a locked one
        // binds the lock buffer; a kernel with both runs every one under the lock
        struct T { const char* src; bool split, locked; };
        const T forms[] = {
            {"extern \"C\" __global__ void k(unsigned long long* o) { atomicAdd(o, 1ull); }", true, false},
            {"extern \"C\" __global__ void k(unsigned long long* o) { atomicMax(o, 1ull); }", false, true},
            {"extern \"C\" __global__ void k(unsigned long long* o) { o[1] = atomicAdd(o, 1ull); }", false, true},
            {"extern \"C\" __global__ void k(unsigned long long* o) { atomicAdd(o, 1ull); atomicMax(o, 5ull); }", false, true},
        };
        for (const T& f : forms) {
            std::string msl, err;
            const bool ok = fe::MetalKernel::translate(f.src, "k", msl, err);
            const size_t body = msl.find("kernel void vgre_k(");
            const std::string k = body == std::string::npos ? std::string() : msl.substr(body);
            const bool split = k.find("vgre_split64(") != std::string::npos;
            // (device memory: the SIMD-group-shared acquisition, vgre_rmw64d)
            const bool locked = k.find("vgre_rmw64d(") != std::string::npos && k.find("vgre_locks") != std::string::npos;
            CHECK(ok && split == f.split && locked == f.locked, std::string("64-bit atomic form: ") + f.src + " " + err);
        }
        std::string msl, err;
        CHECK(!fe::MetalKernel::translate("extern \"C\" __global__ void k(unsigned long long* o) { atomicInc(o, 1ull); }", "k",
                                         msl, err) && err.find("64-bit value") != std::string::npos,
              "atomicInc on a 64-bit value is rejected: " + err);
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

    {   // 64-bit atomics whose old values are used, under contention (the Vulkan tier's
        // i64lock): tickets, a compare-and-swap loop across the word boundary, an exchange
        // chain, max/min returning previous extremes, __shared__ tickets — by invariants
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
        auto gk = fe::MetalKernel::compileSource(src, "i64lock", err);
        CHECK(gk != nullptr, "i64lock: the Metal compiler accepts the kernel: " + err);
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
            CHECK(gk->launch({(uint32_t)((n + B - 1) / B), 1, 1}, {(uint32_t)B, 1, 1}, args, 6, 0, arena.resolver(), &why),
                  "i64lock: Metal launch: " + why);
            auto w64 = [](const std::vector<uint32_t>& w, size_t k) { return (uint64_t)w[2 * k] | (uint64_t)w[2 * k + 1] << 32; };
            bool tickets = w64(c, 0) == (uint64_t)n * 0x100000001ull;
            for (int k = 0; k < n; ++k) tickets &= slots[(size_t)k] == 1;
            const bool cas = w64(c, 1) == c1 + (uint64_t)n * 0xffffffffull;
            const uint64_t last = w64(c, 2);
            bool exch = (last >> 32) == (last & 0xffffffffu) && (last & 0xffffffffu) >= 1 && (last & 0xffffffffu) <= (uint64_t)n;
            for (int k = 0; k <= n; ++k) exch &= slots[(size_t)(n + k)] == ((uint64_t)k == (last & 0xffffffffu) ? 0u : 1u);
            int64_t mx = INT64_MIN, mn = INT64_MAX;
            for (uint64_t x : v) { mx = std::max(mx, (int64_t)x); mn = std::min(mn, (int64_t)x); }
            bool ext = (int64_t)w64(mm, 0) == mx && (int64_t)w64(mm, 1) == mn;
            std::set<int64_t> vals(v.begin(), v.end());
            vals.insert(INT64_MIN);
            vals.insert(INT64_MAX);
            for (int k = 0; k < n; ++k)
                ext &= vals.count((int64_t)w64(olds, 2 * (size_t)k)) && vals.count((int64_t)w64(olds, 2 * (size_t)k + 1));
            bool shared = true;
            for (int b = 0; b * B < n; ++b) {
                const int cnt = std::min(B, n - b * B);
                std::vector<int> seen((size_t)cnt, 0);
                for (int k = 0; k < cnt; ++k) {
                    const uint32_t r = slots[(size_t)(2 * n + 1 + b * B + k)];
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
