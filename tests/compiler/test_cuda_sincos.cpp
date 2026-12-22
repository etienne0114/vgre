// sincos / sincosf / __sincosf write sin and cos through two pointers. The parser rewrites the
// call statement into `{ T t = x; *s = sin(t); *c = cos(t); }` (a fresh t, the argument
// evaluated once and converted to the function's type), so each tier runs it as the sin/cos it
// already has. Checked on the compiled tier, the PTX interpreter and the SSA tier: pointers to
// locals and to global memory, an argument with a side effect, two calls in one scope,
// a call in a loop and in a __device__ helper, a pointer computed by arithmetic.
#undef NDEBUG
#include "vgre/compiler/backend/backend_registry.h"
#include "vgre/compiler/backend/execution_backend.h"
#include "vgre/compiler/frontend/codegen.h"
#include "vgre/compiler/frontend/compiled_kernel.h"
#include "vgre/compiler/frontend/ssa_ir.h"

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace fe = vgre::compiler::frontend;
namespace be = vgre::compiler::backend;

static int g_fail = 0;
#define CHECK(c, m) do { if (!(c)) { std::printf("FAIL: %s (line %d)\n", std::string(m).c_str(), __LINE__); ++g_fail; } } while (0)

static int run(const std::string& tier, const char* src, const char* name, int grid, int block,
               void* const* args, int n) {
    if (tier == "compiled") {
        std::string err;
        auto k = fe::CompiledKernel::compileSource(src, name, err);
        if (!k) { std::printf("  compiled %s: %s\n", name, err.c_str()); return 0; }
        return k->launch({(uint32_t)grid, 1, 1}, {(uint32_t)block, 1, 1}, args, n);
    }
    if (tier == "ssa") {
        std::string err;
        auto k = fe::SsaProgram::compile(src, name, err);
        if (!k) { std::printf("  (SSA tier does not take %s: %s)\n", name, err.c_str()); return -1; }
        return k->launch({(uint32_t)grid, 1, 1}, {(uint32_t)block, 1, 1}, args, n);
    }
    auto cg = fe::compileToPtx(src, name);
    if (!cg.ok) { std::printf("  codegen %s: %s\n", name, cg.error.c_str()); return 0; }
    auto b = be::makeBackend("interpreter");
    auto k = b->preparePtx(cg.ptx, name);
    if (!k) return 0;
    be::LaunchConfig lc; lc.gridDim[0] = (uint32_t)grid; lc.blockDim[0] = (uint32_t)block;
    return b->launch(*k, lc, args, n);
}

static const char* kSrc = R"(
__device__ float both(float x) { float s, c; sincosf(x, &s, &c); return s * s + c * c; }
extern "C" __global__ void sc(const float* f, const double* d, float* of, double* od, int* oi, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
  float s, c;
  sincosf(f[i], &s, &c);
  of[5 * i] = s; of[5 * i + 1] = c;
  __sincosf(f[i] * 0.5f, &of[5 * i + 2], &of[5 * i + 3]);
  of[5 * i + 4] = both(f[i]);
  double ds, dc;
  int k = i;
  sincos(d[k++] * 2.0, &ds, &dc);
  od[4 * i] = ds; od[4 * i + 1] = dc;
  sincos(i, &od[4 * i + 2], &od[4 * i + 3]);   // an int argument, converted to double
  float acc = 0.0f;
  for (int j = 0; j < 3; ++j) { sincosf(j * 0.25f, &s, &c); acc += s - c; }
  oi[2 * i] = k - i;
  oi[2 * i + 1] = (int)(acc * 1000.0f);
})";

int main() {
    const int n = 96;
    std::vector<float> f(n);
    std::vector<double> d(n);
    for (int i = 0; i < n; ++i) { f[(size_t)i] = -9.0f + 0.19f * (float)i; d[(size_t)i] = -7.0 + 0.151 * i; }
    float acc = 0.0f;
    for (int j = 0; j < 3; ++j) acc += std::sin(j * 0.25f) - std::cos(j * 0.25f);
    const int accWant = (int)(acc * 1000.0f);
    for (const std::string tier : {"compiled", "interpreter", "ssa"}) {
        std::vector<float> of((size_t)5 * n, -9.0f);
        std::vector<double> od((size_t)4 * n, -9.0);
        std::vector<int> oi((size_t)2 * n, -9);
        void* fp = f.data(); void* dp = d.data(); void* ofp = of.data(); void* odp = od.data(); void* oip = oi.data();
        int nn = n;
        void* args[] = {&fp, &dp, &ofp, &odp, &oip, &nn};
        CHECK(run(tier, kSrc, "sc", 3, 32, args, 6) == 1, tier + ": sincos kernel runs");
        double ef = 0, ed = 0;
        bool once = true, loop = true;
        for (int i = 0; i < n; ++i) {
            const double x = f[(size_t)i];
            const double wf[5] = {std::sin(x), std::cos(x), std::sin(x * 0.5), std::cos(x * 0.5), 1.0};
            for (int k = 0; k < 5; ++k) ef = std::fmax(ef, std::fabs(of[(size_t)5 * i + k] - wf[k]));
            const double wd[4] = {std::sin(d[(size_t)i] * 2.0), std::cos(d[(size_t)i] * 2.0), std::sin((double)i),
                                  std::cos((double)i)};
            for (int k = 0; k < 4; ++k) ed = std::fmax(ed, std::fabs(od[(size_t)4 * i + k] - wd[k]));
            once &= oi[(size_t)2 * i] == 1;
            loop &= std::abs(oi[(size_t)2 * i + 1] - accWant) <= 1;
        }
        std::printf("  %-11s float max error %.2e, double max error %.2e\n", tier.c_str(), ef, ed);
        CHECK(ef < 2e-6, tier + ": sincosf / __sincosf / helper within float precision");
        CHECK(ed < 1e-15, tier + ": sincos in double precision");
        CHECK(once, tier + ": the argument is evaluated once");
        CHECK(loop, tier + ": sincosf in a loop");
    }
    // a pointer that is not `&lvalue` is written through (`*(p + k) = …`); the SSA tier has no
    // such store, so it reports the kernel as outside its subset and the runtime uses another tier
    static const char* kPtr = R"(
extern "C" __global__ void sp(const double* d, double* o, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
  double* p = o + 2 * i;
  sincos(d[i], p, p + 1);
})";
    for (const std::string tier : {"compiled", "interpreter", "ssa"}) {
        std::vector<double> o((size_t)2 * n, -9.0);
        void* dp = d.data(); void* op = o.data(); int nn = n;
        void* args[] = {&dp, &op, &nn};
        const int r = run(tier, kPtr, "sp", 3, 32, args, 3);
        CHECK(r == 1 || (r == -1 && tier == "ssa"), tier + ": sincos through pointer arithmetic");
        if (r != 1) continue;
        double e = 0;
        for (int i = 0; i < n; ++i)
            e = std::fmax(e, std::fmax(std::fabs(o[(size_t)2 * i] - std::sin(d[(size_t)i])),
                                       std::fabs(o[(size_t)2 * i + 1] - std::cos(d[(size_t)i]))));
        CHECK(e < 1e-15, tier + ": sincos through pointer arithmetic, double precision");
    }
    if (g_fail) { std::printf("%d failure(s)\n", g_fail); return 1; }
    std::printf("sincos: all tiers pass\n");
    return 0;
}
