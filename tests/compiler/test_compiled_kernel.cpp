// Track Z (Zero-Burden Engine): Tier-1 compiled execution. Verifies the compiled
// backend (AST -> bound closures) produces correct results AND runs faster than
// the Tier-0 PTX interpreter, and that it cleanly rejects __syncthreads kernels
// (which fall back to the interpreter tier).
//
// Tests build in Release (-DNDEBUG); asserts must stay real.
#undef NDEBUG

#include "vgre/compiler/backend/backend_registry.h"
#include "vgre/compiler/backend/execution_backend.h"
#include "vgre/compiler/frontend/codegen.h"
#include "vgre/compiler/frontend/compiled_kernel.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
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

static const char* kSaxpy = R"(
extern "C" __global__ void saxpy(float a, const float* x, float* y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a * x[i] + y[i];
})";

int main() {
    std::string err;

    // ── Correctness: saxpy on the compiled tier ───────────────────────────────
    auto ck = CompiledKernel::compileSource(kSaxpy, "saxpy", err);
    CHECK(ck != nullptr, "saxpy compiles on the Tier-1 compiled backend");
    if (!ck) { std::printf("  error: %s\n", err.c_str()); return 1; }
    CHECK(ck->numParams() == 4, "saxpy has 4 params");

    const int N = 4096;
    std::vector<float> x(N), y(N), yref(N);
    const float a = 2.5f;
    for (int i = 0; i < N; ++i) { x[i] = i * 0.01f; y[i] = N - i; yref[i] = a * x[i] + y[i]; }
    float* xp = x.data(); float* yp = y.data(); int n = N; float av = a;
    void* args[] = {&av, &xp, &yp, &n};

    Extent grid{(uint32_t)((N + 127) / 128), 1, 1}, block{128, 1, 1};
    CHECK(ck->launch(grid, block, args, 4), "compiled saxpy runs");
    float e = 0; for (int i = 0; i < N; ++i) e = std::fmax(e, std::fabs(y[i] - yref[i]));
    CHECK(e < 1e-4f, "compiled saxpy matches reference");
    std::printf("  compiled saxpy max error = %.3e\n", e);

    // ── Speed: compiled tier vs the PTX interpreter on the same kernel ────────
    auto interp = be::makeBackend("interpreter");
    auto cg = compileToPtx(kSaxpy, "saxpy");
    CHECK(cg.ok, "saxpy -> PTX for the interpreter");
    auto ik = interp->preparePtx(cg.ptx, "saxpy");
    CHECK(ik != nullptr, "interpreter prepares saxpy");
    if (ik) {
        const int iters = 20;
        // reset y each run so both do identical work
        auto reset = [&]() { for (int i = 0; i < N; ++i) y[i] = N - i; };
        be::LaunchConfig lc; lc.gridDim[0] = grid.x; lc.blockDim[0] = 128;

        // The fastest launch of each, taken in turns: other programs only ever add time.
        auto timed = [&](auto&& launch) {
            reset();
            const auto t = std::chrono::steady_clock::now();
            launch();
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
        };
        double interpMs = 1e9, compMs = 1e9;
        for (int r = 0; r < iters; ++r) {
            interpMs = std::min(interpMs, timed([&] { interp->launch(*ik, lc, args, 4); }));
            compMs = std::min(compMs, timed([&] { ck->launch(grid, block, args, 4); }));
        }
        double speedup = interpMs / (compMs > 0 ? compMs : 1e-9);
        std::printf("  interpreter=%.2f ms  compiled=%.2f ms  speedup=%.1fx (N=%d, %d iters)\n",
                    interpMs, compMs, speedup, N, iters);
        CHECK(compMs < interpMs, "compiled tier is faster than the PTX interpreter");
    }

    // ── Barrier kernels now run on the compiled tier's fiber executor ─────────
    // (they used to defer to the interpreter; __shared__ + __syncthreads are now
    //  supported cooperatively — see test_cuda_coop.cpp for the vs-interpreter check).
    const char* kBarrier = R"(
extern "C" __global__ void red(const float* in, float* out, int n) {
    __shared__ float s[128];
    int t = threadIdx.x;
    s[t] = in[t];
    __syncthreads();
    if (t == 0) out[0] = s[0];
})";
    auto coop = CompiledKernel::compileSource(kBarrier, "red", err);
    // The fiber executor runs cooperative kernels on this tier on every host
    // (ucontext on POSIX, the Win32 Fibers API on Windows) — no interpreter fallback.
    CHECK(coop != nullptr, "compiled tier compiles __shared__/__syncthreads (fiber executor)");
    if (coop) {
        std::vector<float> in(128), out(1, -1.0f);
        for (int i = 0; i < 128; ++i) in[i] = (float)i;
        float* ip = in.data(); float* op = out.data(); int n = 128;
        void* args[] = {&ip, &op, &n};
        vgre::compiler::frontend::Extent g{1, 1, 1}, b{128, 1, 1};
        CHECK(coop->launch(g, b, args, 3), "cooperative red launches");
        CHECK(out[0] == 0.0f, "cooperative red: out[0] == s[0] == in[0]");
    }

    if (g_fail == 0)
        std::printf("PASS: Tier-1 compiled backend — correct, faster than interpreter, cooperative barriers\n");
    else
        std::printf("FAILED: %d check(s)\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
