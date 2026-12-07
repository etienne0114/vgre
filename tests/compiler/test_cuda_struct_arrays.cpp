// Arrays of structs in per-thread and __shared__ memory on the CPU tiers (compiled
// tier and PTX interpreter), against the same code run on the host: member stores
// of every width, whole-struct copies in and out of the arrays, a pointer to an
// element, an atomic on a member of a __shared__ struct. The compiled tier used to
// reject these kernels ("a pointer to an array of structs is not supported") and the
// PTX code generator rejected member access on a per-thread struct array and declared
// __shared__ struct arrays with 0 bytes. Also scalar __shared__ structs and __half
// (lowered to one-element arrays), which no CPU tier ran before.
#undef NDEBUG
#include "vgre/compiler/backend/backend_registry.h"
#include "vgre/compiler/backend/execution_backend.h"
#include "vgre/compiler/frontend/codegen.h"
#include "vgre/compiler/frontend/compiled_kernel.h"
#include "vgre/xla/half.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace fe = vgre::compiler::frontend;
namespace be = vgre::compiler::backend;

static int g_fail = 0;
#define CHECK(c, m) do { if (!(c)) { std::printf("FAIL: %s (line %d)\n", std::string(m).c_str(), __LINE__); ++g_fail; } } while (0)

static const char* kSrc = R"(
struct Rec { signed char tag; unsigned char u; short s; int i; long long ll; float f; };
extern "C" __global__ void k(Rec* out, const int* a, int n) {
  __shared__ Rec sh[64];
  Rec loc[3];
  int t = threadIdx.x; int i = blockIdx.x * 64 + t;
  int x = a[i];
  sh[t].tag = x; sh[t].u = x >> 8; sh[t].s = x >> 3; sh[t].i = x * 7;
  sh[t].ll = (long long)x << 20; sh[t].f = x * 0.5f;
  __syncthreads();
  for (int j = 0; j < 3; ++j) { loc[j] = sh[(t + j) & 63]; loc[j].i += j; }
  Rec* p = &loc[1];
  p->tag += 1;
  p->ll -= 3;
  __syncthreads();   // every copy of sh[0] is taken before it changes
  atomicAdd(&sh[0].i, 1);
  __syncthreads();
  out[i] = loc[t % 3];
  out[n + i] = sh[63 - t];
}
)";

struct Rec { signed char tag; unsigned char u; short s; int i; long long ll; float f; };
static_assert(sizeof(Rec) == 24, "layout");

static void host(std::vector<Rec>& out, const std::vector<int>& a, int n) {
    for (int b = 0; b < n / 64; ++b) {
        Rec sh[64];
        for (int t = 0; t < 64; ++t) {
            const int x = a[b * 64 + t];
            sh[t] = Rec{};
            sh[t].tag = (signed char)x; sh[t].u = (unsigned char)(x >> 8); sh[t].s = (short)(x >> 3);
            sh[t].i = (int)((unsigned)x * 7u); sh[t].ll = (long long)((unsigned long long)(long long)x << 20);
            sh[t].f = (float)x * 0.5f;
        }
        Rec loc[64][3];
        for (int t = 0; t < 64; ++t) {
            for (int j = 0; j < 3; ++j) { loc[t][j] = sh[(t + j) & 63]; loc[t][j].i += j; }
            loc[t][1].tag = (signed char)(loc[t][1].tag + 1);
            loc[t][1].ll -= 3;
        }
        sh[0].i += 64;
        for (int t = 0; t < 64; ++t) {
            out[b * 64 + t] = loc[t][t % 3];
            out[n + b * 64 + t] = sh[63 - t];
        }
    }
}

// Compare members (the padding after `f` is not written by member stores).
static int compare(const char* tier, const std::vector<Rec>& g, const std::vector<Rec>& h) {
    int bad = 0;
    for (size_t i = 0; i < h.size(); ++i) {
        const Rec &x = g[i], &y = h[i];
        const bool ok = x.tag == y.tag && x.u == y.u && x.s == y.s && x.i == y.i && x.ll == y.ll &&
                        std::memcmp(&x.f, &y.f, 4) == 0;
        if (!ok && bad++ < 3)
            std::printf("  %s [%zu]: tag %d/%d u %u/%u s %d/%d i %d/%d ll %lld/%lld f %g/%g\n", tier, i, x.tag, y.tag,
                        x.u, y.u, x.s, y.s, x.i, y.i, x.ll, y.ll, x.f, y.f);
    }
    std::printf("struct arrays %-12s %d mismatches\n", tier, bad);
    return bad;
}

static const char* kScalarSrc = R"(
struct Acc { int cnt; float sum; long long big; short tag; };
extern "C" __global__ void k(Acc* out, float* hs, const float* x, int n) {
  __shared__ Acc s;
  __shared__ __half h;
  int t = threadIdx.x; int i = blockIdx.x * blockDim.x + t;
  if (t == 0) { s.cnt = 0; s.sum = 0.0f; s.big = 0; s.tag = -7; h = __float2half(0.0f); }
  __syncthreads();
  atomicAdd(&s.cnt, 1);
  atomicAdd(&s.big, (long long)t << 33);
  if (i < n) atomicAdd(&s.sum, x[i]);
  if (t == 5) h = __float2half(x[i] * 3.0f);
  __syncthreads();
  if (t == 0) { Acc c = s; c.tag += (short)c.cnt; out[blockIdx.x] = c; hs[blockIdx.x] = __half2float(h); }
}
)";
struct Acc { int cnt; float sum; long long big; short tag; };

static int scalarCase(const char* tier, const std::string& which) {
    const int blocks = 7, bt = 96, n = blocks * bt - 10;
    std::vector<float> x(n);
    for (int i = 0; i < n; ++i) x[i] = (float)((i * 37) % 64) * 0.25f;   // exact sums in any order
    std::vector<Acc> out(blocks);
    std::vector<float> hs(blocks, -1.0f);
    Acc* po = out.data();
    float* ph = hs.data();
    const float* px = x.data();
    int nn = n;
    void* args[] = {&po, &ph, &px, &nn};
    if (which == "compiled") {
        std::string err;
        auto k = fe::CompiledKernel::compileSource(kScalarSrc, "k", err);
        CHECK(k != nullptr, "compiled tier accepts scalar __shared__ struct/__half: " + err);
        if (!k) return 1;
        CHECK(k->launch({blocks, 1, 1}, {bt, 1, 1}, args, 4), "compiled launch");
    } else {
        auto cg = fe::compileToPtx(kScalarSrc, "k");
        CHECK(cg.ok, "PTX code generator accepts scalar __shared__ struct/__half: " + cg.error);
        if (!cg.ok) return 1;
        auto ib = be::makeBackend("interpreter");
        auto ik = ib->preparePtx(cg.ptx, "k");
        if (!ik) { CHECK(false, "interpreter prepares the PTX"); return 1; }
        be::LaunchConfig lc;
        lc.gridDim[0] = blocks;
        lc.blockDim[0] = bt;
        ib->launch(*ik, lc, args, 4);
    }
    int bad = 0;
    for (int b = 0; b < blocks; ++b) {
        float sum = 0.0f;
        long long big = 0;
        for (int t = 0; t < bt; ++t) {
            big += (long long)t << 33;
            if (b * bt + t < n) sum += x[b * bt + t];
        }
        const float h = (float)vgre::xla::f16_to_f32(vgre::xla::f32_to_f16(x[b * bt + 5] * 3.0f));
        const Acc& o = out[b];
        if (o.cnt != bt || o.sum != sum || o.big != big || o.tag != (short)(-7 + bt) || hs[b] != h) {
            if (bad++ < 3)
                std::printf("  %s block %d: cnt %d sum %g/%g big %lld/%lld tag %d h %g/%g\n", tier, b, o.cnt, o.sum, sum,
                            o.big, big, o.tag, hs[b], h);
        }
    }
    std::printf("shared scalar %-12s %d mismatches\n", tier, bad);
    return bad;
}

int main() {
    const int n = 64 * 12;
    std::mt19937 rng(5);
    std::vector<int> a(n);
    for (auto& v : a) v = (int)rng();
    std::vector<Rec> ref(2 * n);
    host(ref, a, n);
    const int* pa = a.data();
    int nn = n;

    {   // compiled tier
        std::string err;
        auto k = fe::CompiledKernel::compileSource(kSrc, "k", err);
        CHECK(k != nullptr, "compiled tier accepts arrays of structs: " + err);
        if (k) {
            std::vector<Rec> out(2 * n);
            Rec* po = out.data();
            void* args[] = {&po, &pa, &nn};
            CHECK(k->launch({(uint32_t)(n / 64), 1, 1}, {64, 1, 1}, args, 3), "compiled launch");
            CHECK(compare("compiled", out, ref) == 0, "compiled tier == host");
        }
    }
    {   // PTX interpreter
        auto cg = fe::compileToPtx(kSrc, "k");
        CHECK(cg.ok, "PTX code generator accepts arrays of structs: " + cg.error);
        if (cg.ok) {
            auto ib = be::makeBackend("interpreter");
            auto ik = ib->preparePtx(cg.ptx, "k");
            CHECK(ik != nullptr, "interpreter prepares the PTX");
            if (ik) {
                std::vector<Rec> out(2 * n);
                Rec* po = out.data();
                void* args[] = {&po, &pa, &nn};
                be::LaunchConfig lc;
                lc.gridDim[0] = (uint32_t)(n / 64);
                lc.blockDim[0] = 64;
                ib->launch(*ik, lc, args, 3);
                CHECK(compare("interpreter", out, ref) == 0, "interpreter == host");
            }
        }
    }
    CHECK(scalarCase("compiled", "compiled") == 0, "scalar __shared__ struct/__half on the compiled tier == host");
    CHECK(scalarCase("interpreter", "interpreter") == 0, "scalar __shared__ struct/__half on the interpreter == host");
    if (g_fail) { std::printf("%d failure(s)\n", g_fail); return 1; }
    std::printf("PASS: arrays of structs in per-thread and __shared__ memory agree with the host\n");
    return 0;
}
