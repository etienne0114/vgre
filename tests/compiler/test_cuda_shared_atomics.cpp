// Atomic targets and shared-memory forms that real CUDA code uses, on the
// compiled tier and the PTX interpreter (results must match exactly):
//   * atomicAdd(ptr, v) / atomicAdd(p + i, v) — a plain pointer target
//   * atomicAdd(&sharedScalar, v), `__shared__ int x;` read/write/++
//   * dynamic `extern __shared__ T s[];` sized by the launch
#undef NDEBUG
#include "vgre/compiler/backend/backend_registry.h"
#include "vgre/compiler/backend/execution_backend.h"
#include "vgre/compiler/frontend/codegen.h"
#include "vgre/compiler/frontend/compiled_kernel.h"

#include <cstdio>
#include <string>
#include <vector>

namespace fe = vgre::compiler::frontend;
namespace be = vgre::compiler::backend;

static int g_fail = 0;
#define CHECK(c, m) do { if (!(c)) { std::printf("FAIL: %s (line %d)\n", m, __LINE__); ++g_fail; } } while (0)

// Runs `src`/`name` on both tiers with the same args. `reset` restores the
// buffers before each tier; `check` validates them after.
template <typename Reset, typename Check>
static void bothTiers(const char* what, const char* src, const char* name, fe::Extent grid,
                      fe::Extent block, size_t dynShared, std::vector<void*> args,
                      Reset reset, Check check) {
    std::string err;
    auto ck = fe::CompiledKernel::compileSource(src, name, err);
    CHECK(ck != nullptr, (std::string(what) + ": compiled tier accepts: " + err).c_str());
    if (ck) {
        reset();
        CHECK(ck->launch(grid, block, args.data(), (int)args.size(), dynShared), what);
        CHECK(check(), (std::string(what) + ": compiled tier result").c_str());
    }
    auto cg = fe::compileToPtx(src, name);
    CHECK(cg.ok, (std::string(what) + ": codegen accepts: " + cg.error).c_str());
    auto interp = be::makeBackend("interpreter");
    auto ik = (cg.ok && interp) ? interp->preparePtx(cg.ptx, name) : nullptr;
    CHECK(ik != nullptr, (std::string(what) + ": interpreter prepares").c_str());
    if (ik) {
        reset();
        be::LaunchConfig lc;
        lc.gridDim[0] = grid.x; lc.gridDim[1] = grid.y; lc.gridDim[2] = grid.z;
        lc.blockDim[0] = block.x; lc.blockDim[1] = block.y; lc.blockDim[2] = block.z;
        lc.sharedBytes = dynShared;
        CHECK(interp->launch(*ik, lc, args.data(), (int)args.size()), what);
        CHECK(check(), (std::string(what) + ": interpreter result").c_str());
    }
}

int main() {
    // 1. Plain-pointer atomic targets across many CTAs (real lock-free RMW).
    {
        const char* src = R"(
            __global__ void count(int* c, unsigned int* u, int n) {
                int i = blockIdx.x * blockDim.x + threadIdx.x;
                if (i < n) {
                    atomicAdd(c, 1);
                    atomicAdd(c + 1, i);
                    atomicMax(c + 2, i);
                    atomicOr(u, 1u << (i % 32));
                }
            }
        )";
        std::vector<int> c(3); std::vector<unsigned> u(1);
        int* cp = c.data(); unsigned* up = u.data(); int n = 1000;
        bothTiers("pointer atomics", src, "count", {8, 1, 1}, {128, 1, 1}, 0, {&cp, &up, &n},
                  [&] { c.assign(3, 0); u[0] = 0; },
                  [&] { return c[0] == 1000 && c[1] == 999 * 1000 / 2 && c[2] == 999 && u[0] == 0xFFFFFFFFu; });
    }
    // 2. Scalar __shared__: per-block counter via atomicAdd(&cnt, 1), a leader flag, ++.
    {
        const char* src = R"(
            __global__ void blockCount(int* out, int* flags) {
                __shared__ int cnt;
                __shared__ int leader;
                if (threadIdx.x == 0) { cnt = 0; leader = -1; }
                __syncthreads();
                atomicAdd(&cnt, 2);
                if (threadIdx.x == 5) leader = 5;
                __syncthreads();
                if (threadIdx.x == 0) { cnt++; out[blockIdx.x] = cnt; flags[blockIdx.x] = leader; }
            }
        )";
        std::vector<int> out(4), flags(4);
        int* op = out.data(); int* fp = flags.data();
        bothTiers("scalar shared", src, "blockCount", {4, 1, 1}, {64, 1, 1}, 0, {&op, &fp},
                  [&] { out.assign(4, 0); flags.assign(4, 0); },
                  [&] {
                      for (int b = 0; b < 4; ++b) if (out[b] != 129 || flags[b] != 5) return false;
                      return true;
                  });
    }
    // 3. Dynamic extern __shared__ sized by the launch: reverse each block.
    {
        const char* src = R"(
            __global__ void rev(const float* in, float* out) {
                extern __shared__ float s[];
                int t = threadIdx.x, base = blockIdx.x * blockDim.x;
                s[t] = in[base + t];
                __syncthreads();
                out[base + t] = s[blockDim.x - 1 - t];
            }
        )";
        const int B = 3, T = 48;
        std::vector<float> in(B * T), out(B * T);
        for (int i = 0; i < B * T; ++i) in[i] = 0.25f * i;
        const float* ip = in.data(); float* op = out.data();
        bothTiers("dynamic shared", src, "rev", {B, 1, 1}, {T, 1, 1}, T * sizeof(float), {&ip, &op},
                  [&] { out.assign(B * T, -1.0f); },
                  [&] {
                      for (int b = 0; b < B; ++b)
                          for (int t = 0; t < T; ++t)
                              if (out[b * T + t] != in[b * T + (T - 1 - t)]) return false;
                      return true;
                  });
    }
    if (g_fail == 0) std::printf("PASS: pointer atomics, scalar and dynamic __shared__ on both tiers\n");
    return g_fail == 0 ? 0 : 1;
}
