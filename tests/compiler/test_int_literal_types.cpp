// Integer literal types (C: int, unsigned int, long long, unsigned long long by value,
// base and suffix) on every CPU tier — compiled, PTX interpreter, SSA — against the host
// C++ compiler evaluating the same expressions: unsigned comparisons, division,
// remainder and shifts with u-suffixed / hex literals, literals beyond long long
// (0x8000000000000000ull, 18446744073709551615ull), and constant folding of unsigned
// expressions (-1 < 0u is 0).
#undef NDEBUG
#include "vgre/compiler/backend/backend_registry.h"
#include "vgre/compiler/backend/execution_backend.h"
#include "vgre/compiler/frontend/codegen.h"
#include "vgre/compiler/frontend/compiled_kernel.h"
#include "vgre/compiler/frontend/ssa_ir.h"

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace fe = vgre::compiler::frontend;
namespace be = vgre::compiler::backend;

static int g_fail = 0;
#define CHECK(c, m) do { if (!(c)) { std::printf("FAIL: %s (line %d)\n", std::string(m).c_str(), __LINE__); ++g_fail; } } while (0)

// Each expression of x (an int) and s (an int in 0..31), evaluated as long long.
#define EXPRS(X) \
    X((x < 5u)) \
    X((x / 3u)) \
    X(((x >> 1) > 0xffffffff ? 1 : 2)) \
    X((x * 0x80000000)) \
    X(((long long)x < 0x8000000000000000ull)) \
    X((0xffffffff00000000ull >> s)) \
    X((x % 7u)) \
    X((4294967295 + x)) \
    X((x < 0x7fffffff)) \
    X((-1 < 0u ? 1 : 0)) \
    X(((unsigned)-1 > 0)) \
    X((0xffffffffffffffffull / (unsigned long long)(x | 1))) \
    X((18446744073709551615ull % (unsigned long long)(s + 3))) \
    X((-0x80000000)) \
    X((0x80000000 >> 4)) \
    X((-2147483648 >> 4)) \
    X((0xffffffffu + 1)) \
    X((0x100000000 * x)) \
    X(((x & 0xff) == 0xffu ? 7 : 8)) \
    X((0x8000000000000000 > (unsigned long long)x)) \
    X((-1 < (unsigned)0 ? 1 : 2)) \
    X(((unsigned)-8 / 2 < 5 ? 3 : 4))

static long long host(int k, int x, int s) {
    int j = 0;
#define H(e) if (j++ == k) return (long long)(e);
    EXPRS(H)
#undef H
    return 0;
}

int main() {
    int count = 0;
    std::string body;
#define S(e) body += "  o[" + std::to_string(count) + " * n + i] = (long long)" #e ";\n"; ++count;
    EXPRS(S)
#undef S
    const std::string src = "extern \"C\" __global__ void lit(long long* o, const int* in, int n) {\n"
                            "  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;\n"
                            "  int x = in[i]; int s = x & 31;\n" + body + "}\n";
    std::vector<int> in;
    uint32_t r = 3;
    for (int v : {0, 1, -1, 4, 5, 6, 0x7fffffff, (int)0x80000000, 255, -255, 0x7ffffffe})
        in.push_back(v);
    for (int i = 0; i < 300; ++i) { r = r * 1664525u + 1013904223u; in.push_back((int)r); }
    const int n = (int)in.size();
    std::vector<long long> want((size_t)count * n);
    for (int k = 0; k < count; ++k)
        for (int i = 0; i < n; ++i) want[(size_t)k * n + i] = host(k, in[i], in[i] & 31);

    auto compare = [&](const char* tier, const std::vector<long long>& got) {
        int bad = 0;
        for (int k = 0; k < count; ++k)
            for (int i = 0; i < n; ++i)
                if (got[(size_t)k * n + i] != want[(size_t)k * n + i] && bad++ < 4)
                    std::printf("  %s expr %d, x=%d: got %lld want %lld\n", tier, k, in[i], got[(size_t)k * n + i],
                                want[(size_t)k * n + i]);
        std::printf("%-12s %d expressions x %d inputs, %d mismatches\n", tier, count, n, bad);
        CHECK(bad == 0, std::string(tier) + ": literal types as C");
    };
    const int* ip = in.data();
    int nn = n;
    const fe::Extent grid{(uint32_t)((n + 63) / 64), 1, 1}, block{64, 1, 1};
    std::string err;
    {
        auto ck = fe::CompiledKernel::compileSource(src, "lit", err);
        CHECK(ck != nullptr, "compiled tier: " + err);
        std::vector<long long> o((size_t)count * n, 0);
        long long* op = o.data();
        void* args[] = {&op, &ip, &nn};
        if (ck) { CHECK(ck->launch(grid, block, args, 3), "compiled launch"); compare("compiled", o); }
    }
    {
        auto cg = fe::compileToPtx(src, "lit");
        CHECK(cg.ok, "codegen: " + cg.error);
        auto interp = be::makeBackend("interpreter");
        auto ik = (cg.ok && interp) ? interp->preparePtx(cg.ptx, "lit") : nullptr;
        CHECK(ik != nullptr, "interpreter prepares the kernel");
        std::vector<long long> o((size_t)count * n, 0);
        long long* op = o.data();
        void* args[] = {&op, &ip, &nn};
        if (ik) {
            be::LaunchConfig lc;
            lc.gridDim[0] = grid.x;
            lc.blockDim[0] = block.x;
            CHECK(interp->launch(*ik, lc, args, 3), "interpreter launch");
            compare("interpreter", o);
        }
    }
    {
        auto sp = fe::SsaProgram::compile(src, "lit", err);
        CHECK(sp != nullptr, "SSA tier: " + err);
        std::vector<long long> o((size_t)count * n, 0);
        long long* op = o.data();
        void* args[] = {&op, &ip, &nn};
        if (sp) { CHECK(sp->launch(grid, block, args, 3), "SSA launch"); compare("ssa", o); }
    }
    if (g_fail) return 1;
    std::printf("PASS: integer literal types match C on every CPU tier\n");
    return 0;
}
