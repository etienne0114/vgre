// Tier-2 SSA backend, NEON lanes: on AArch64 the native backend also builds a variant
// that runs four consecutive x-threads per call (SsaProgram::lanes() == 4). This test
// checks it against the one-thread-per-call code (VGRE_SSA_VECTOR=0) bit for bit and
// against the compiled tier, over random kernels with if/else (if-converted under lane
// masks), early returns, float and int arithmetic, compares, selects, casts, integer
// division, libm calls, consecutive / reversed / gathered / uniform loads, special
// float values (signaling NaNs included), odd block sizes (a scalar tail) and n not a
// multiple of four (inactive lanes). Loads past the end of an array that ends at an
// inaccessible page must not happen for lanes whose thread does not reach them. On
// other hosts lanes() is 1 and the comparisons still run (scalar against scalar).
//
// Tests build in Release (-DNDEBUG); asserts must stay real.
#undef NDEBUG

#include "vgre/compiler/frontend/compiled_kernel.h"
#include "vgre/compiler/frontend/ssa_ir.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#if defined(_WIN32)
#define NOMINMAX
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

using namespace vgre::compiler::frontend;

#if defined(__aarch64__) && !defined(VGRE_SSA_NO_NATIVE)
static const bool kNeon = true;
#else
static const bool kNeon = false;
#endif

static uint64_t g_rng = 0x2545f4914f6cdd1dull;
static uint32_t rnd() { g_rng ^= g_rng << 13; g_rng ^= g_rng >> 7; g_rng ^= g_rng << 17; return (uint32_t)(g_rng >> 32); }
static int rint(int lo, int hi) { return lo + (int)(rnd() % (uint32_t)(hi - lo + 1)); }

static void setVector(bool on) {
#if defined(_WIN32)
    _putenv_s("VGRE_SSA_VECTOR", on ? "" : "0");
#else
    if (on) unsetenv("VGRE_SSA_VECTOR"); else setenv("VGRE_SSA_VECTOR", "0", 1);
#endif
}

static float special(int i) {
    static const uint32_t bits[] = {0x7fc00000u, 0x7f800001u, 0xff800123u, 0x80000000u, 0x00000000u, 0x7f800000u,
                                    0xff800000u, 0x00000001u, 0x807fffffu, 0x3f800000u, 0xbf800000u, 0x4f000000u};
    if (i % 4 == 0) { float f; std::memcpy(&f, &bits[(i / 4) % 12], 4); return f; }
    return (float)((int32_t)rnd() % 20000) / 64.0f;
}

static std::string genC(int d);
static std::string genI(int d, bool haveK) {
    if (d <= 0 || rnd() % 3 == 0) {
        static const char* lv[] = {"i", "n", "(int)threadIdx.x", "(int)blockIdx.x", "3", "-7", "(i >> 1)", "k"};
        return lv[rnd() % (haveK ? 8 : 7)];
    }
    const std::string A = genI(d - 1, haveK), B = genI(d - 1, haveK);
    switch (rnd() % 15) {
        case 0: return "(" + A + " + " + B + ")";
        case 1: return "(" + A + " - " + B + ")";
        case 2: return "(" + A + " * " + B + ")";
        case 3: return "(" + A + " & " + B + ")";
        case 4: return "(" + A + " | " + B + ")";
        case 5: return "(" + A + " ^ " + B + ")";
        case 6: return "(" + A + " << 2)";
        case 7: return "(" + A + " >> 3)";
        case 8: return "min(" + A + ", " + B + ")";
        case 9: return "max(" + A + ", " + B + ")";
        case 10: return "(" + A + " / 3)";
        case 11: return "(" + A + " % 5)";
        case 12: return "(int)x[i]";
        case 13: return "(" + genC(d - 1) + " ? " + A + " : " + B + ")";
        default: return "(" + A + " < " + B + ")";
    }
}
static std::string genF(int d) {
    if (d <= 0 || rnd() % 3 == 0) {
        static const char* lv[] = {"a", "b", "x[i]", "y[i]", "x[i + 1]", "y[n - 1 - i]", "x[(i * 5) & 63]", "y[0]",
                                   "(float)i", "(float)k", "1.5f", "-0.25f", "(float)(unsigned)(k * 977)", "(float)(i >> 2)"};
        return lv[rnd() % 14];
    }
    const std::string A = genF(d - 1), B = genF(d - 1);
    switch (rnd() % 11) {
        case 0: return "(" + A + " + " + B + ")";
        case 1: return "(" + A + " - " + B + ")";
        case 2: return "(" + A + " * " + B + ")";
        case 3: return "(" + A + " / " + B + ")";
        case 4: return "sqrtf(fabsf(" + A + "))";
        case 5: return "fabsf(" + A + ")";
        case 6: return "(-(" + A + "))";
        case 7: return "fminf(" + A + ", " + B + ")";
        case 8: return "fmaxf(" + A + ", " + B + ")";
        case 9: return "expf(" + A + " * 0.01f)";
        default: return "(" + genC(d - 1) + " ? " + A + " : " + B + ")";
    }
}
static std::string genC(int d) {
    if (d <= 0) return "(x[i] < y[i])";
    switch (rnd() % 8) {
        case 0: return "(" + genF(d - 1) + " < " + genF(d - 1) + ")";
        case 1: return "(" + genF(d - 1) + " >= " + genF(d - 1) + ")";
        case 2: return "(" + genF(d - 1) + " != " + genF(d - 1) + ")";
        case 3: return "(" + genI(d - 1, true) + " == " + genI(d - 1, true) + ")";
        case 4: return "(" + genI(d - 1, true) + " > " + genI(d - 1, true) + ")";
        case 5: return "(" + genC(d - 1) + " && " + genC(d - 1) + ")";
        case 6: return "(" + genC(d - 1) + " || " + genC(d - 1) + ")";
        default: return "(!" + genC(d - 1) + ")";
    }
}

static float* guardedFloats(int n) {   // n floats, followed by an inaccessible page
#if defined(_WIN32)
    SYSTEM_INFO si; GetSystemInfo(&si); const size_t pg = si.dwPageSize;
    const size_t bytes = ((size_t)n * 4 + pg - 1) / pg * pg;
    char* base = (char*)VirtualAlloc(nullptr, bytes + pg, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    DWORD old; VirtualProtect(base + bytes, pg, PAGE_NOACCESS, &old);
#else
    const size_t pg = (size_t)sysconf(_SC_PAGESIZE);
    const size_t bytes = ((size_t)n * 4 + pg - 1) / pg * pg;
    char* base = (char*)mmap(nullptr, bytes + pg, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    mprotect(base + bytes, pg, PROT_NONE);
#endif
    return (float*)(base + bytes) - n;
}

static bool sameF(float p, float q, bool exact) {
    if (exact) return std::memcmp(&p, &q, 4) == 0;
    // vs the compiled tier: NaN payloads, and the sign of a zero from fminf/fmaxf of
    // ±0 (unspecified in C), may differ between libms
    return p == q || (std::isnan(p) && std::isnan(q));
}

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::string err;
    int fails = 0, kernels = 0, vec = 0;
    const char* sig = "extern \"C\" __global__ void k(float a, float b, const float* x, const float* y, float* out, int* io, int n) {\n";
    for (int it = 0; it < 400 && fails == 0; ++it) {
        std::string body = "  int k = " + genI(2, false) + ";\n  float t = " + genF(3) + ";\n";
        if (rnd() % 3) {
            body += "  if " + genC(2) + " { t = " + genF(2) + "; k = " + genI(2, true) + "; }";
            if (rnd() & 1) body += " else { t = t * " + genF(1) + "; if " + genC(1) + " { k = k + 1; } }";
            body += "\n";
        }
        body += "  unsigned u = (unsigned)k * 3u + (unsigned)i;\n  out[i] = t;\n  io[i] = k ^ (int)(u >> 2);\n";
        const bool early = rnd() & 1;
        const std::string src = std::string(sig) + "  int i = blockIdx.x * blockDim.x + threadIdx.x;\n" +
                                (early ? "  if (i >= n) return;\n" + body : "  if (i < n) {\n" + body + "  }\n") + "}\n";
        setVector(true);
        auto vk = SsaProgram::compile(src, "k", err);
        setVector(false);
        auto sk = SsaProgram::compile(src, "k", err);
        setVector(true);
        auto ck = CompiledKernel::compileSource(src, "k", err);
        if (!vk || !sk || !ck) { std::printf("FAIL: kernel did not compile (%s)\n%s", err.c_str(), src.c_str()); return 1; }
        ++kernels;
        if (vk->lanes() == 4) ++vec;
        if (kNeon && vk->usedNative() && vk->lanes() != 4) { std::printf("FAIL: expected NEON lanes for\n%s", src.c_str()); return 1; }
        if (sk->lanes() != 1) { std::printf("FAIL: VGRE_SSA_VECTOR=0 must give one thread per call\n"); return 1; }
        static const int ns[] = {1, 3, 4, 5, 17, 61, 64, 100, 257};
        static const uint32_t bxs[] = {64, 37, 4, 3, 128, 8};
        const int n = ns[it % 9];
        const uint32_t bx = bxs[(it / 9) % 6];
        const uint32_t gx = (uint32_t)((n + (int)bx - 1) / (int)bx) + 1;
        const int total = (int)(gx * bx);
        std::vector<float> xs((size_t)std::max(total, 64) + 8), ys((size_t)std::max(total, 64) + 8);
        for (size_t j = 0; j < xs.size(); ++j) { xs[j] = special((int)j + it); ys[j] = special(3 * (int)j + it + 1); }
        float a = special(it * 7 + 2), b = special(it * 5 + 1);
        std::vector<std::vector<float>> outs(3, std::vector<float>((size_t)total, 9.f));
        std::vector<std::vector<int>> ios(3, std::vector<int>((size_t)total, -5));
        const float* xp = xs.data(); const float* yp = ys.data(); int nn = n;
        Extent g{gx, 1, 1}, bl{bx, 1, 1};
        for (int v = 0; v < 3; ++v) {
            float* op = outs[(size_t)v].data(); int* ip = ios[(size_t)v].data();
            void* args[] = {&a, &b, &xp, &yp, &op, &ip, &nn};
            const bool ok = v == 0 ? vk->launch(g, bl, args, 7) : v == 1 ? sk->launch(g, bl, args, 7) : ck->launch(g, bl, args, 7);
            if (!ok) { std::printf("FAIL: launch %d\n", v); return 1; }
        }
        for (int j = 0; j < total; ++j)
            for (int v : {0, 2}) {
                const float p = outs[(size_t)(v == 0 ? 0 : 2)][(size_t)j], q = outs[1][(size_t)j];
                if (!sameF(p, q, v == 0) || ios[(size_t)v][(size_t)j] != ios[1][(size_t)j]) {
                    std::printf("MISMATCH it=%d n=%d bx=%u j=%d %s (%d lanes): out %.9g vs scalar %.9g, io %d vs %d\n%s", it, n, bx, j,
                                v == 0 ? "vector" : "compiled", vk->lanes(), (double)p, (double)q, ios[(size_t)v][(size_t)j],
                                ios[1][(size_t)j], src.c_str());
                    return 1;
                }
            }
    }
    std::printf("SSA vector differential: %d kernels (%d on four NEON lanes), 0 mismatches\n", kernels, vec);

    // Loads past the end: x has exactly n elements before an inaccessible page.
    for (int n : {1, 5, 61, 63, 64, 1021}) {
        float* xg = guardedFloats(n);
        for (int j = 0; j < n; ++j) xg[j] = special(j);
        const char* ks[] = {
            "extern \"C\" __global__ void k(const float* x, float* out, int n) { int i = blockIdx.x*blockDim.x+threadIdx.x;"
            " if (i < n) { out[i] = x[i] * 2.0f; } }",
            "extern \"C\" __global__ void k(const float* x, float* out, int n) { int i = blockIdx.x*blockDim.x+threadIdx.x;"
            " if (i >= n) return; float t = x[i]; if (i + 1 < n && x[i + 1] > t) t = x[i + 1]; out[i] = t; }",
            "extern \"C\" __global__ void k(const float* x, float* out, int n) { int i = blockIdx.x*blockDim.x+threadIdx.x;"
            " if (i < n) { if (i + 3 < n) { out[i] = x[i + 3] - x[i]; } else { out[i] = -x[n - 1 - i]; } } }",
        };
        for (const char* src : ks) {
            setVector(true);
            auto vk = SsaProgram::compile(src, "k", err);
            setVector(false);
            auto sk = SsaProgram::compile(src, "k", err);
            setVector(true);
            if (!vk || !sk) { std::printf("FAIL: guarded kernel (%s)\n", err.c_str()); return 1; }
            if (kNeon && vk->usedNative() && vk->lanes() != 4) { std::printf("FAIL: guarded kernel not on NEON lanes\n%s\n", src); return 1; }
            std::vector<float> ov((size_t)n + 64, 3.f), os((size_t)n + 64, 3.f);
            float* ovp = ov.data(); float* osp = os.data(); int nn = n;
            void* av[] = {&xg, &ovp, &nn}; void* as[] = {&xg, &osp, &nn};
            Extent g{(uint32_t)((n + 63) / 64), 1, 1}, bl{64, 1, 1};
            if (!vk->launch(g, bl, av, 3) || !sk->launch(g, bl, as, 3)) { std::printf("FAIL: guarded launch\n"); return 1; }
            if (std::memcmp(ov.data(), os.data(), 4 * ov.size())) { std::printf("FAIL: guarded mismatch n=%d\n%s\n", n, src); return 1; }
        }
    }
    std::printf("guarded loads: no lane read past an array its thread does not reach\n");

    // Signaling NaNs loaded and stored unchanged come out quiet, as one thread per call
    // (float → double → float) makes them; and a store the same for every lane, in a
    // branch no lane of the call takes, must not happen.
    {
        const char* srcs[] = {
            "extern \"C\" __global__ void k(const float* x, float* out, int n) { int i = blockIdx.x*blockDim.x+threadIdx.x;"
            " if (i < n) { out[i] = x[i]; } }",
            "extern \"C\" __global__ void k(const float* x, float* out, int n) { int i = blockIdx.x*blockDim.x+threadIdx.x;"
            " if (i < n) { out[i] = x[i] + 1.0f; if (i == 1000000) { out[0] = 7.0f; } } }",
        };
        for (const char* src : srcs) {
            setVector(true);
            auto vk = SsaProgram::compile(src, "k", err);
            setVector(false);
            auto sk = SsaProgram::compile(src, "k", err);
            setVector(true);
            if (!vk || !sk) { std::printf("FAIL: NaN/dead-branch kernel (%s)\n", err.c_str()); return 1; }
            if (kNeon && vk->usedNative() && vk->lanes() != 4) { std::printf("FAIL: NaN/dead-branch kernel not on NEON lanes\n%s\n", src); return 1; }
            const int n = 64;
            std::vector<float> x((size_t)n), ov((size_t)n, 2.f), os((size_t)n, 2.f);
            for (int j = 0; j < n; ++j) { const uint32_t u = 0x7f800001u + (uint32_t)j * 977u % 0x3fffffu; std::memcpy(&x[(size_t)j], &u, 4); }
            const float* xp = x.data(); float* ovp = ov.data(); float* osp = os.data(); int nn = n;
            void* av[] = {&xp, &ovp, &nn}; void* as[] = {&xp, &osp, &nn};
            if (!vk->launch(Extent{1, 1, 1}, Extent{64, 1, 1}, av, 3) || !sk->launch(Extent{1, 1, 1}, Extent{64, 1, 1}, as, 3)) { std::printf("FAIL: NaN launch\n"); return 1; }
            if (std::memcmp(ov.data(), os.data(), 4 * (size_t)n)) { std::printf("FAIL: NaN/dead-branch vector != scalar\n%s\n", src); return 1; }
        }
        std::printf("signaling NaNs quieted; a branch no lane takes does nothing\n");
    }

    // 2-D blocks: threadIdx.y is the same within a call, threadIdx.x varies.
    {
        const char* src = "extern \"C\" __global__ void k(const float* A, float* C, int W, int H) {"
                          " int c = blockIdx.x*blockDim.x+threadIdx.x; int r = blockIdx.y*blockDim.y+threadIdx.y;"
                          " if (c < W && r < H) { C[r * W + c] = A[r * W + c] * 0.5f + (float)(r - c); } }";
        setVector(true);
        auto vk = SsaProgram::compile(src, "k", err);
        setVector(false);
        auto sk = SsaProgram::compile(src, "k", err);
        setVector(true);
        if (!vk || !sk) { std::printf("FAIL: 2-D kernel (%s)\n", err.c_str()); return 1; }
        if (kNeon && vk->usedNative() && vk->lanes() != 4) { std::printf("FAIL: 2-D kernel not on NEON lanes\n"); return 1; }
        for (int W : {1, 7, 13, 64}) for (int H : {1, 5}) {
            std::vector<float> A((size_t)(W * H)), Cv((size_t)(W * H), 1.f), Cs((size_t)(W * H), 1.f);
            for (int j = 0; j < W * H; ++j) A[(size_t)j] = special(j);
            const float* Ap = A.data(); float* Cvp = Cv.data(); float* Csp = Cs.data(); int Wv = W, Hv = H;
            void* av[] = {&Ap, &Cvp, &Wv, &Hv}; void* as[] = {&Ap, &Csp, &Wv, &Hv};
            Extent g{(uint32_t)((W + 7) / 8), (uint32_t)((H + 2) / 3), 1}, bl{8, 3, 1};
            if (!vk->launch(g, bl, av, 4) || !sk->launch(g, bl, as, 4)) { std::printf("FAIL: 2-D launch\n"); return 1; }
            if (std::memcmp(Cv.data(), Cs.data(), 4 * Cv.size())) { std::printf("FAIL: 2-D mismatch W=%d H=%d\n", W, H); return 1; }
        }
        std::printf("2-D blocks: vector == scalar\n");
    }

    // A loop keeps the kernel on one thread per call (documented limit).
    {
        const char* src = "extern \"C\" __global__ void k(const float* x, float* y, int n) { int i = blockIdx.x*blockDim.x+threadIdx.x;"
                          " if (i < n) { float s = 0.0f; for (int j = 0; j < 4; ++j) s += x[i] * (float)j; y[i] = s; } }";
        auto vk = SsaProgram::compile(src, "k", err);
        if (!vk || vk->lanes() != 1) { std::printf("FAIL: loop kernel must stay one thread per call\n"); return 1; }
    }

    // Throughput (printed, not asserted): saxpy over 4M elements.
    {
        const char* src = "extern \"C\" __global__ void k(float a, const float* x, float* y, int n) { int i = blockIdx.x*blockDim.x+threadIdx.x;"
                          " if (i < n) y[i] = a * x[i] + y[i]; }";
        const int n = 1 << 22;
        std::vector<float> x((size_t)n, 1.5f), y((size_t)n, 2.f);
        for (bool on : {false, true}) {
            setVector(on);
            auto pk = SsaProgram::compile(src, "k", err);
            setVector(true);
            float a = 0.5f; const float* xp = x.data(); float* yp = y.data(); int nn = n;
            void* av[] = {&a, &xp, &yp, &nn};
            const auto t0 = std::chrono::steady_clock::now();
            pk->launch(Extent{(uint32_t)(n / 256), 1, 1}, Extent{256, 1, 1}, av, 4);
            const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::printf("saxpy %d lane(s) per call: %.1f M threads/s\n", pk->lanes(), n / s / 1e6);
        }
    }
    std::printf("PASS: SSA NEON lanes == one thread per call (%s)\n", kNeon ? "executed on AArch64" : "not AArch64: scalar only");
    return fails ? 1 : 0;
}
