// __half on the compiled tier, differentially checked bit-for-bit against the
// PTX interpreter (the reference tier): __half global loads/stores, scalar
// __half kernel parameters and locals, implicit half↔float conversions, the
// arithmetic / comparison intrinsics and the unary math family — over inputs
// that include zeros, subnormals, infinities, NaN and large magnitudes.
#undef NDEBUG
#include "vgre/compiler/backend/backend_registry.h"
#include "vgre/compiler/backend/execution_backend.h"
#include "vgre/compiler/frontend/codegen.h"
#include "vgre/compiler/frontend/compiled_kernel.h"
#include "vgre/xla/half.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace fe = vgre::compiler::frontend;
namespace be = vgre::compiler::backend;

static int g_fail = 0;
#define CHECK(c, m) do { if (!(c)) { std::printf("FAIL: %s (line %d)\n", m, __LINE__); ++g_fail; } } while (0)

static bool sameHalf(uint16_t a, uint16_t b) {
    const bool an = (a & 0x7C00) == 0x7C00 && (a & 0x03FF);
    const bool bn = (b & 0x7C00) == 0x7C00 && (b & 0x03FF);
    return an || bn ? (an && bn) : a == b;
}

// Kernel signature: (__half* out, const __half* a, const __half* b, __half s, int n)
static void diff(const char* name, const std::string& body, const std::vector<uint16_t>& A,
                 const std::vector<uint16_t>& B, uint16_t s) {
    const std::string src = std::string("extern \"C\" __global__ void ") + name +
        "(__half* out, const __half* a, const __half* b, __half s, int n) {\n"
        "  int i = blockIdx.x * blockDim.x + threadIdx.x;\n  if (i < n) { " + body + " }\n}\n";
    const int n = (int)A.size();
    std::vector<uint16_t> oc(n, 0xFFFF), oi(n, 0xFFFF);
    const uint16_t *ap = A.data(), *bp = B.data();
    int nn = n;

    std::string err;
    auto ck = fe::CompiledKernel::compileSource(src, name, err);
    CHECK(ck != nullptr, (std::string(name) + ": compiled tier accepts __half: " + err).c_str());
    if (ck) {
        uint16_t* op = oc.data();
        void* args[] = {&op, &ap, &bp, &s, &nn};
        fe::Extent g{(uint32_t)((n + 63) / 64), 1, 1}, bl{64, 1, 1};
        CHECK(ck->launch(g, bl, args, 5), name);
    }
    auto cg = fe::compileToPtx(src, name);
    CHECK(cg.ok, (std::string(name) + ": codegen: " + cg.error).c_str());
    auto interp = be::makeBackend("interpreter");
    auto ik = (cg.ok && interp) ? interp->preparePtx(cg.ptx, name) : nullptr;
    if (ik) {
        uint16_t* op = oi.data();
        void* args[] = {&op, &ap, &bp, &s, &nn};
        be::LaunchConfig lc; lc.gridDim[0] = (uint32_t)((n + 63) / 64); lc.blockDim[0] = 64;
        CHECK(interp->launch(*ik, lc, args, 5), name);
    }
    int mism = 0;
    for (int i = 0; i < n; ++i) if (!sameHalf(oc[i], oi[i])) {
        if (mism < 3) std::printf("  %s[%d]: a=%04x b=%04x compiled=%04x interp=%04x\n",
                                  name, i, A[i], B[i], oc[i], oi[i]);
        ++mism;
    }
    std::printf("%-10s %d mismatches\n", name, mism);
    CHECK(mism == 0, (std::string(name) + ": compiled == interpreter").c_str());
}

int main() {
    std::vector<uint16_t> A, B;
    const uint16_t special[] = {0x0000, 0x8000, 0x0001, 0x03FF, 0x0400, 0x3C00, 0xBC00, 0x7BFF,
                                0xFBFF, 0x7C00, 0xFC00, 0x7E00, 0x3555, 0x4248, 0x5640, 0xC0A0};
    for (uint16_t a : special) for (uint16_t b : special) { A.push_back(a); B.push_back(b); }
    uint32_t r = 12345;
    for (int i = 0; i < 1500; ++i) {
        r = r * 1664525u + 1013904223u; A.push_back((uint16_t)(r >> 16));
        r = r * 1664525u + 1013904223u; B.push_back((uint16_t)(r >> 16));
    }
    const uint16_t s = 0x3E00;   // 1.5

    diff("hcopy",  "out[i] = a[i];", A, B, s);
    diff("hadd",   "out[i] = __hadd(a[i], b[i]);", A, B, s);
    diff("hsub",   "out[i] = __hsub(a[i], s);", A, B, s);
    diff("hmul",   "out[i] = __hmul(a[i], b[i]);", A, B, s);
    diff("hdiv",   "out[i] = __hdiv(a[i], b[i]);", A, B, s);
    diff("hmaxmin","out[i] = __hmax(__hmin(a[i], b[i]), s);", A, B, s);
    diff("hfma",   "out[i] = __hfma(a[i], b[i], s);", A, B, s);
    diff("hneg",   "out[i] = __hneg(a[i]);", A, B, s);
    diff("hcmp",   "out[i] = (__hlt(a[i], b[i]) + __heq(a[i], b[i]) * 2 + __hge(a[i], s) * 4) ? a[i] : b[i];", A, B, s);
    diff("hconv",  "float f = __half2float(a[i]) * 0.37f + __half2float(b[i]); out[i] = __float2half(f);", A, B, s);
    diff("himpl",  "__half t = a[i]; float f = t; __half u = f * 2.0f; out[i] = u;", A, B, s);
    const char* unary[] = {"hsqrt", "hrsqrt", "hrcp", "__habs", "hceil", "hfloor", "htrunc", "hrint",
                           "hexp", "hexp2", "hexp10", "hlog", "hlog2", "hlog10", "hsin", "hcos"};
    for (const char* f : unary) diff(f, std::string("out[i] = ") + f + "(a[i]);", A, B, s);

    if (g_fail == 0) std::printf("PASS: __half on the compiled tier == interpreter (bit-exact)\n");
    return g_fail == 0 ? 0 : 1;
}
