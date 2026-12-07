// `a[i] = <expr>` must evaluate <expr> exactly once on every tier. The compiled
// tier used to evaluate an indexed store's right-hand side twice (once for the
// store, once for the expression's value), so side effects ran twice:
// `out[i] = atomicAdd(&ctr[0], 1)` counted 2n and stored the second ticket,
// `a[0] = j++` incremented j twice, `xs[0] = atomicExch(&xs[1], v)` stored v.
// Each kernel runs on the compiled tier and the PTX interpreter; both must give
// the C semantics.
#undef NDEBUG
#include "vgre/compiler/backend/backend_registry.h"
#include "vgre/compiler/backend/execution_backend.h"
#include "vgre/compiler/frontend/codegen.h"
#include "vgre/compiler/frontend/compiled_kernel.h"
#include "vgre/compiler/frontend/ssa_ir.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace fe = vgre::compiler::frontend;
namespace be = vgre::compiler::backend;

static int g_fail = 0;
#define CHECK(c, m) do { if (!(c)) { std::printf("FAIL: %s (line %d)\n", std::string(m).c_str(), __LINE__); ++g_fail; } } while (0)

// Run kernel `name` on `tier` ("compiled" or "interpreter").
static int run(const std::string& tier, const char* src, const char* name, int grid, int block,
                void* const* args, int n) {
    if (tier == "compiled") {
        std::string err;
        auto k = fe::CompiledKernel::compileSource(src, name, err);
        if (!k) { std::printf("  compiled %s: %s\n", name, err.c_str()); return 0; }
        return k->launch({(uint32_t)grid, 1, 1}, {(uint32_t)block, 1, 1}, args, n);
    }
    if (tier == "ssa") {          // Tier 2; a kernel outside its subset is reported, not run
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

int main() {
    for (const std::string tier : {"compiled", "interpreter", "ssa"}) {
        {   // tickets: every thread takes exactly one
            const int n = 200;
            std::vector<int> out(n, -1), ctr(1, 0);
            void* o = out.data(); void* c = ctr.data(); int nn = n;
            void* args[] = {&o, &c, &nn};
            const int r = run(tier, R"(extern "C" __global__ void tick(int* out, int* ctr, int n) {
                int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) out[i] = atomicAdd(&ctr[0], 1); })",
                      "tick", 4, 64, args, 3);
            CHECK(r != 0, tier + ": tick ran");
            if (r == 1) {
                std::vector<int> s = out;
                std::sort(s.begin(), s.end());
                bool perm = true;
                for (int i = 0; i < n; ++i) perm &= s[(size_t)i] == i;
                CHECK(ctr[0] == n, tier + ": one atomicAdd per indexed store (ctr " + std::to_string(ctr[0]) + ")");
                CHECK(perm, tier + ": the stored tickets are the old values 0..n-1");
            }
        }
        {   // post-increment, chained stores, float exchange returning the old value
            std::vector<int> a(4, 0);
            std::vector<float> xs = {0.0f, -3.25f};
            void* ap = a.data(); void* xp = xs.data();
            void* args[] = {&ap, &xp};
            const int r = run(tier, R"(extern "C" __global__ void once(int* a, float* xs) {
                if (threadIdx.x != 0) return;
                int j = 5;
                a[0] = j++;
                a[1] = j;
                a[2] = a[3] = j++ + 10;
                xs[0] = atomicExch(&xs[1], 42.5f); })",
                      "once", 1, 32, args, 2);
            CHECK(r != 0, tier + ": once ran");
            if (r == 1) {
                CHECK(a[0] == 5 && a[1] == 6, tier + ": a[0] = j++ increments once");
                CHECK(a[2] == 16 && a[3] == 16, tier + ": chained indexed stores evaluate once");
                CHECK(xs[0] == -3.25f && xs[1] == 42.5f, tier + ": atomicExch stores and returns the old value");
            }
        }
        {   // side effects without atomics (every tier, the SSA tier included)
            std::vector<int> a(5, 0);
            void* ap = a.data();
            void* args[] = {&ap};
            const int r = run(tier, R"(extern "C" __global__ void plain(int* a) {
                if (threadIdx.x != 0) return;
                int j = 5;
                a[0] = j++;
                a[1] = j;
                a[2] = a[3] = j++ + 10;
                a[4] = ++j; })",
                              "plain", 1, 32, args, 1);
            CHECK(r == 1, tier + ": plain ran");
            CHECK(a[0] == 5 && a[1] == 6 && a[2] == 16 && a[3] == 16 && a[4] == 8,
                  tier + ": j++ / ++j in indexed stores run once");
        }
    }
    if (g_fail) { std::printf("%d failure(s)\n", g_fail); return 1; }
    std::printf("PASS: indexed stores evaluate their value once on every tier\n");
    return 0;
}
