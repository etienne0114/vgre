// Pointer variables into global memory on every execution tier: `&p[i]`,
// `p + i`, `p += n` / `p -= n`, `++p` / `p--`, `*(p + i)`, row pointers in a
// loop and pointer differences. Each kernel runs on the PTX interpreter, the
// compiled tier, the SSA backend and the native JIT (the tiers that accept it)
// and must equal an independent C++ reference exactly. Regression test for the
// compiled tier returning the element VALUE for `&p[i]` and stepping pointers
// by bytes instead of elements, and the interpreter's invalid PTX for `p += n`.
#undef NDEBUG
#include "vgre/compiler/backend/backend_registry.h"
#include "vgre/compiler/backend/execution_backend.h"
#include "vgre/compiler/frontend/codegen.h"
#include "vgre/compiler/frontend/compiled_kernel.h"
#include "vgre/compiler/frontend/native_kernel.h"
#include "vgre/compiler/frontend/ssa_ir.h"

#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

namespace fe = vgre::compiler::frontend;
namespace be = vgre::compiler::backend;

static int g_fail = 0;
#define CHECK(c, m) do { if (!(c)) { std::printf("FAIL: %s (line %d)\n", std::string(m).c_str(), __LINE__); ++g_fail; } } while (0)

// Kernels take (float* y, const float* A, int n); 1-D grid of n threads.
static void run(const char* name, const std::string& body,
                const std::function<float(const std::vector<float>&, int)>& ref) {
    const std::string src = std::string("extern \"C\" __global__ void ") + name +
                            "(float* y, const float* A, int n) {\n int i = blockIdx.x * blockDim.x + threadIdx.x;\n"
                            " if (i >= n) return;\n" + body + "\n}\n";
    const int n = 200;
    std::vector<float> A(16 * (size_t)n + 64);
    for (size_t k = 0; k < A.size(); ++k) A[k] = (float)((k * 37) % 101) - 50.0f;
    std::vector<float> want(n);
    for (int i = 0; i < n; ++i) want[i] = ref(A, i);
    const float* ap = A.data();
    int nn = n;
    const fe::Extent grid{(uint32_t)((n + 63) / 64), 1, 1}, block{64, 1, 1};
    int tiers = 0;
    auto check = [&](const char* tier, const std::vector<float>& got) {
        ++tiers;
        int bad = 0;
        for (int i = 0; i < n; ++i) if (got[i] != want[i]) {
            if (bad < 2) std::printf("  %s/%s[%d]: got %g want %g\n", name, tier, i, got[i], want[i]);
            ++bad;
        }
        CHECK(bad == 0, std::string(name) + " on " + tier);
    };
    {   // interpreter
        auto cg = fe::compileToPtx(src, name);
        CHECK(cg.ok, std::string(name) + ": codegen: " + cg.error);
        auto ib = be::makeBackend("interpreter");
        auto pk = (cg.ok && ib) ? ib->preparePtx(cg.ptx, name) : nullptr;
        CHECK(pk != nullptr, std::string(name) + ": interpreter accepts it");
        if (pk) {
            std::vector<float> y(n, -1.0f);
            float* yp = y.data();
            void* args[] = {&yp, &ap, &nn};
            be::LaunchConfig lc;
            lc.gridDim[0] = grid.x; lc.blockDim[0] = block.x;
            CHECK(ib->launch(*pk, lc, args, 3), name);
            check("interpreter", y);
        }
    }
    {   // compiled tier
        std::string err;
        auto ck = fe::CompiledKernel::compileSource(src, name, err);
        CHECK(ck != nullptr, std::string(name) + ": compiled tier accepts it: " + err);
        if (ck) {
            std::vector<float> y(n, -1.0f);
            float* yp = y.data();
            void* args[] = {&yp, &ap, &nn};
            CHECK(ck->launch(grid, block, args, 3), name);
            check("compiled", y);
        }
    }
    {   // SSA backend (native or its evaluator), when it accepts the kernel
        std::string err;
        if (auto sp = fe::SsaProgram::compile(src, name, err)) {
            std::vector<float> y(n, -1.0f);
            float* yp = y.data();
            void* args[] = {&yp, &ap, &nn};
            CHECK(sp->launch(grid, block, args, 3), name);
            check(sp->usedNative() ? "ssa-native" : "ssa-eval", y);
        }
    }
    {   // native JIT, when it accepts the kernel
        std::string err;
        if (auto nk = fe::NativeKernel::compileSource(src, name, err)) {
            std::vector<float> y(n, -1.0f);
            float* yp = y.data();
            void* args[] = {&yp, &ap, &nn};
            CHECK(nk->launch(grid, block, args, 3), name);
            check("native", y);
        }
    }
    std::printf("%-10s checked on %d tiers\n", name, tiers);
}

int main() {
    run("addrof", "const float* p = &A[i * 3 + 1]; y[i] = *p + p[1];",
        [](const std::vector<float>& A, int i) { return A[i * 3 + 1] + A[i * 3 + 2]; });
    run("stepping", "const float* p = A + i * 4; float s = 0.0f;\n"
                    " for (int k = 0; k < 4; ++k) { s += *p; p += 2; }\n p -= 3; s += *p; y[i] = s;",
        [](const std::vector<float>& A, int i) {
            float s = 0.0f; int p = i * 4;
            for (int k = 0; k < 4; ++k) { s += A[(size_t)p]; p += 2; }
            p -= 3; s += A[(size_t)p]; return s;
        });
    run("incdec", "const float* q = A + i + 5; q--; --q; float a = *q; q++; ++q; ++q; y[i] = a * 2.0f + *(q + 1);",
        [](const std::vector<float>& A, int i) { return A[(size_t)i + 3] * 2.0f + A[(size_t)i + 7]; });
    run("rows", "const float* row = A + i * 16; float acc = 0.0f;\n"
                " for (int k = 0; k < 16; ++k) acc += row[k] * (float)(k + 1); y[i] = acc;",
        [](const std::vector<float>& A, int i) {
            float acc = 0.0f;
            for (int k = 0; k < 16; ++k) acc += A[(size_t)i * 16 + k] * (float)(k + 1);
            return acc;
        });
    run("ptrdiff", "const float* a = &A[i + 9]; const float* b = A + 2; y[i] = (float)(a - b);",
        [](const std::vector<float>&, int i) { return (float)(i + 7); });
    run("outptr", "float* o = y + i; const float* s = &A[2 * i]; *o = s[0] - s[1];",
        [](const std::vector<float>& A, int i) { return A[2 * (size_t)i] - A[2 * (size_t)i + 1]; });

    if (g_fail == 0) std::printf("PASS: pointer variables agree on every tier\n");
    return g_fail == 0 ? 0 : 1;
}
