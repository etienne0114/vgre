// Native tier (from-scratch x86-64 JIT): correctness + a differential fuzzer
// against the Tier-1 compiled backend. The native tier emits real machine code
// for the elementwise idiom (`out[i] = <float expr>` under an `if (i < n)` guard);
// this checks that its output matches the compiled tier bit-for-bit over random
// such kernels, and that a real saxpy is correct. On non-x86-64/Linux hosts the
// native tier compiles nothing, and the test passes trivially (nothing to check).
//
// Tests build in Release (-DNDEBUG); asserts must stay real.
#undef NDEBUG

#include "vgre/common/cpu_features.h"
#include "vgre/compiler/frontend/compiled_kernel.h"
#include "vgre/compiler/frontend/native_kernel.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <cstdlib>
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

static uint64_t g_rng = 0xc67178f2e372532bull ^ 0x9e3779b97f4a7c15ull;
static uint32_t rnd() { g_rng ^= g_rng << 13; g_rng ^= g_rng >> 7; g_rng ^= g_rng << 17; return (uint32_t)(g_rng >> 32); }
static int rint(int lo, int hi) { return lo + (int)(rnd() % (uint32_t)(hi - lo + 1)); }
static float randFloat() { return (float)(int32_t)rnd() / (float)(1u << (rnd() % 10)); }

// A random integer subexpression over the induction var `i`, the int bound `n`,
// and small int literals, using + - * (wraps mod 2^32). Rendered as a string and
// wrapped in `(float)(…)` to drive the native tier's int→float cast path.
static std::string genIntSubStr(int d) {
    if (d <= 0 || rnd() % 3 == 0) {
        int w = rnd() % 4;
        if (w == 0) return "i";
        if (w == 1) return "n";
        if (w == 2) { char b[16]; std::snprintf(b, sizeof b, "%d", (int)(rnd() % 1000)); return b; }
        return "i";
    }
    if (rnd() % 5 == 0) return "(-" + genIntSubStr(d - 1) + ")";
    static const char* ops[] = {"+", "-", "*"};
    return "(" + genIntSubStr(d - 1) + ops[rnd() % 3] + genIntSubStr(d - 1) + ")";
}

// A random float expression whose x/y loads use a general but IN-RANGE index:
// `i`, `(i+c)` with c<PAD, or a constant < N. Arrays are sized N+PAD so every
// such index is valid; the compiled tier reads the same array, so it stays a
// bit-exact differential test of the general-index addressing path.
static std::string safeIdx(int N, int PAD) {
    int t = rnd() % 3;
    if (t == 0) return "i";
    if (t == 1) return "(i+" + std::to_string(rnd() % PAD) + ")";
    return std::to_string(rnd() % N);
}
static std::string genGatherExpr(int d, int N, int PAD) {
    if (d <= 0 || rnd() % 3 == 0) {
        int w = rnd() % 5;
        if (w == 0) return "x[" + safeIdx(N, PAD) + "]";
        if (w == 1) return "y[" + safeIdx(N, PAD) + "]";
        if (w == 2) return "a";
        if (w == 3) return "b";
        char b[40]; std::snprintf(b, sizeof b, "(%.9ef)", (double)randFloat()); return b;
    }
    if (rnd() % 5 == 0) return "(-" + genGatherExpr(d - 1, N, PAD) + ")";
    static const char* ops[] = {"+", "-", "*", "/"};
    return "(" + genGatherExpr(d - 1, N, PAD) + ops[rnd() % 4] + genGatherExpr(d - 1, N, PAD) + ")";
}

// A random float expression for a per-row reduction body, over the accumulator
// `acc`, the row element a[i*K+j], the vector element b[j], a scalar `s`, and
// constants (+ - * keep it a classic reduction/GEMV-inner shape).
static std::string genReduceExpr(int d) {
    if (d <= 0 || rnd() % 3 == 0) {
        int w = rnd() % 5;
        if (w == 0) return "acc";
        if (w == 1) return "a[i*K+j]";
        if (w == 2) return "b[j]";
        if (w == 3) return "s";
        char b[40]; std::snprintf(b, sizeof b, "(%.9ef)", (double)randFloat()); return b;
    }
    if (rnd() % 6 == 0) return "(-" + genReduceExpr(d - 1) + ")";
    static const char* ops[] = {"+", "-", "*"};
    return "(" + genReduceExpr(d - 1) + ops[rnd() % 3] + genReduceExpr(d - 1) + ")";
}

// A random float expression for a true-2-D kernel: leaves are A[row*W+col],
// B[row*W+col], the scalar `a`, and constants.
static std::string gen2dExpr(int d) {
    if (d <= 0 || rnd() % 3 == 0) {
        int w = rnd() % 4;
        if (w == 0) return "A[row*W+col]";
        if (w == 1) return "B[row*W+col]";
        if (w == 2) return "a";
        char b[40]; std::snprintf(b, sizeof b, "(%.9ef)", (double)randFloat()); return b;
    }
    if (rnd() % 5 == 0) return "(-" + gen2dExpr(d - 1) + ")";
    static const char* ops[] = {"+", "-", "*", "/"};
    return "(" + gen2dExpr(d - 1) + ops[rnd() % 4] + gen2dExpr(d - 1) + ")";
}

// A random float expression over x[i], y[i], a/b, float consts AND the first
// `nloc` scalar locals t0..t{nloc-1}. Rendered directly to a string.
static std::string genLocExpr(int d, int nloc) {
    if (d <= 0 || rnd() % 3 == 0) {
        int w = rnd() % (5 + nloc);
        if (w == 0) return "x[i]";
        if (w == 1) return "y[i]";
        if (w == 2) return "a";
        if (w == 3) return "b";
        if (w == 4) { char b[40]; std::snprintf(b, sizeof b, "(%.9ef)", (double)randFloat()); return b; }
        return "t" + std::to_string(w - 5);
    }
    if (rnd() % 5 == 0) return "(-" + genLocExpr(d - 1, nloc) + ")";
    static const char* ops[] = {"+", "-", "*", "/"};
    return "(" + genLocExpr(d - 1, nloc) + ops[rnd() % 4] + genLocExpr(d - 1, nloc) + ")";
}

// A random float expression over x[i], y[i], scalars a/b, and float constants.
// Tern is `(cond) ? then : else` where cond is a float comparison (kind Cmp).
// FCastI holds a pre-rendered `(float)(<int expr>)` string in `name`.
struct Node { enum K { Load, Scalar, Const, Bin, Neg, Cmp, Tern, FCastI, Func, Func2 } k; std::string name; float c = 0; std::string op; std::unique_ptr<Node> l, r, cond; };
using NP = std::unique_ptr<Node>;
static NP gen(int d) {
    auto n = std::make_unique<Node>();
    if (d <= 0 || rnd() % 3 == 0) {
        int w = rnd() % 5;
        if (w == 0) { n->k = Node::Load; n->name = "x"; }
        else if (w == 1) { n->k = Node::Load; n->name = "y"; }
        else if (w == 2) { n->k = Node::Scalar; n->name = "a"; }
        else if (w == 3) { n->k = Node::Scalar; n->name = "b"; }
        else { n->k = Node::Const; n->c = randFloat(); }
        return n;
    }
    if (rnd() % 5 == 0) { n->k = Node::Neg; n->l = gen(d - 1); return n; }
    if (rnd() % 6 == 0) { n->k = Node::FCastI; n->name = "((float)(" + genIntSubStr(d) + "))"; return n; }
    if (rnd() % 6 == 0) { n->k = Node::Func;
        static const char* fs[] = {"sqrtf", "fabsf", "rsqrtf", "expf", "logf", "sinf", "cosf",
                                   "floorf", "ceilf", "exp2f", "log2f", "tanhf", "erff"};
        n->name = fs[rnd() % 13]; n->l = gen(d - 1); return n; }
    if (rnd() % 6 == 0) { n->k = Node::Func2;
        static const char* fs[] = {"fmaxf", "fminf", "powf", "max", "min"};
        n->name = fs[rnd() % 5]; n->l = gen(d - 1); n->r = gen(d - 1); return n; }
    if (rnd() % 7 == 0) {   // a bare float comparison → 1.0f / 0.0f
        n->k = Node::Cmp;
        static const char* cmps[] = {"<", "<=", ">", ">=", "==", "!="};
        n->op = cmps[rnd() % 6]; n->l = gen(d - 1); n->r = gen(d - 1); return n;
    }
    if (rnd() % 4 == 0) {   // a ternary select over a float comparison
        n->k = Node::Tern;
        n->cond = std::make_unique<Node>();
        n->cond->k = Node::Cmp;
        static const char* cmps[] = {"<", "<=", ">", ">=", "==", "!="};
        n->cond->op = cmps[rnd() % 6];
        n->cond->l = gen(d - 1); n->cond->r = gen(d - 1);
        n->l = gen(d - 1); n->r = gen(d - 1);
        return n;
    }
    n->k = Node::Bin; static const char* ops[] = {"+", "-", "*", "/"}; n->op = ops[rnd() % 4];
    n->l = gen(d - 1); n->r = gen(d - 1); return n;
}
static std::string src(const Node* n) {
    switch (n->k) {
        case Node::Load:   return n->name + "[i]";
        case Node::Scalar: return n->name;
        case Node::Const:  { char b[32]; std::snprintf(b, sizeof b, "(%.9ef)", (double)n->c); return b; }
        case Node::Neg:    return "(-" + src(n->l.get()) + ")";
        case Node::Cmp:    return "(" + src(n->l.get()) + n->op + src(n->r.get()) + ")";
        case Node::Bin:    return "(" + src(n->l.get()) + n->op + src(n->r.get()) + ")";
        case Node::Tern:   return "(" + src(n->cond.get()) + "?" + src(n->l.get()) + ":" + src(n->r.get()) + ")";
        case Node::FCastI: return n->name;
        case Node::Func:   return n->name + "(" + src(n->l.get()) + ")";
        case Node::Func2:  return n->name + "(" + src(n->l.get()) + "," + src(n->r.get()) + ")";
    }
    return "0.0f";
}

// A random int32 expression over x[i], y[i], scalars a/b and int literals, using
// only + - * (all wrap mod 2^32; division/modulo are outside the native subset).
static NP genI(int d) {
    auto n = std::make_unique<Node>();
    if (d <= 0 || rnd() % 3 == 0) {
        int w = rnd() % 5;
        if (w == 0) { n->k = Node::Load; n->name = "x"; }
        else if (w == 1) { n->k = Node::Load; n->name = "y"; }
        else if (w == 2) { n->k = Node::Scalar; n->name = "a"; }
        else if (w == 3) { n->k = Node::Scalar; n->name = "b"; }
        else { n->k = Node::Const; n->c = (float)(int32_t)rnd(); }
        return n;
    }
    if (rnd() % 5 == 0) { n->k = Node::Neg; n->l = genI(d - 1); return n; }              // -x
    if (rnd() % 9 == 0) { n->k = Node::Neg; n->op = "~"; n->l = genI(d - 1); return n; } // ~x
    if (rnd() % 8 == 0) { n->k = Node::Func2; n->name = (rnd() & 1) ? "min" : "max"; n->l = genI(d - 1); n->r = genI(d - 1); return n; }  // int min/max
    if (rnd() % 7 == 0) {   // a bare int comparison → 0 / 1
        n->k = Node::Cmp;
        static const char* cmps[] = {"<", "<=", ">", ">=", "==", "!="};
        n->op = cmps[rnd() % 6]; n->l = genI(d - 1); n->r = genI(d - 1); return n;
    }
    if (rnd() % 6 == 0) {   // shift by a constant count in [0,31] (defined range)
        n->k = Node::Bin; n->op = (rnd() & 1) ? "<<" : ">>";
        n->l = genI(d - 1);
        auto c = std::make_unique<Node>(); c->k = Node::Const; c->c = (float)(rnd() % 32); n->r = std::move(c);
        return n;
    }
    n->k = Node::Bin; static const char* ops[] = {"+", "-", "*", "&", "|", "^", "/", "%"}; n->op = ops[rnd() % 8];
    n->l = genI(d - 1); n->r = genI(d - 1); return n;
}
static std::string srcI(const Node* n) {
    switch (n->k) {
        case Node::Load:   return n->name + "[i]";
        case Node::Scalar: return n->name;
        case Node::Const:  { char b[32]; std::snprintf(b, sizeof b, "(%d)", (int)n->c); return b; }
        case Node::Neg:    return "(" + (n->op.empty() ? std::string("-") : n->op) + srcI(n->l.get()) + ")";
        case Node::Bin:    return "(" + srcI(n->l.get()) + n->op + srcI(n->r.get()) + ")";
        case Node::Cmp:    return "(" + srcI(n->l.get()) + n->op + srcI(n->r.get()) + ")";
        case Node::Func2:  return n->name + "(" + srcI(n->l.get()) + "," + srcI(n->r.get()) + ")";
        default:           break;   // Tern isn't generated for the int sweep
    }
    return "0";
}

// A random int expression for the vector-vs-scalar sweep: loads at i or at an
// invariant offset, scalars, the thread index, literals, int locals t0..t{nloc-1},
// and every int operation the vector loop handles (plus rare `/` and `%`, which
// keep the kernel on the scalar loop).
static std::string genIV(int d, int nloc) {
    static const char* ix[] = {"i", "i", "i + 1", "3 + i", "n + i"};
    if (d <= 0 || rnd() % 3 == 0) {
        const int w = rnd() % (6 + nloc);
        if (w == 0) return std::string("x[") + ix[rnd() % 5] + "]";
        if (w == 1) return std::string("y[") + ix[rnd() % 5] + "]";
        if (w == 2) return (rnd() & 1) ? "a" : "b";
        if (w == 3) return "i";
        if (w == 4) { char b[24]; std::snprintf(b, sizeof b, "%d", (int)(rnd() % 2001) - 1000); return b[0] == '-' ? std::string("(") + b + ")" : b; }
        if (w == 5) { char b[24]; std::snprintf(b, sizeof b, "%d", (int)(rnd() & 0x7fffffff)); return b; }
        return "t" + std::to_string(w - 6);
    }
    const int k = rnd() % 16;
    if (k == 0) return "(-" + genIV(d - 1, nloc) + ")";
    if (k == 1) return "(~" + genIV(d - 1, nloc) + ")";
    if (k == 2) return std::string((rnd() & 1) ? "min(" : "max(") + genIV(d - 1, nloc) + ", " + genIV(d - 1, nloc) + ")";
    if (k == 3) { static const char* c[] = {"<", "<=", ">", ">=", "==", "!="}; return "(" + genIV(d - 1, nloc) + " " + c[rnd() % 6] + " " + genIV(d - 1, nloc) + ")"; }
    if (k == 4) return "(" + genIV(d - 1, nloc) + ((rnd() & 1) ? " << " : " >> ") + std::to_string(rnd() % 32) + ")";
    if (k == 5 && rnd() % 4 == 0) return "(" + genIV(d - 1, nloc) + ((rnd() & 1) ? " / " : " % ") + genIV(d - 1, nloc) + ")";
    // Saturating float→int casts (out-of-range, infinite and 0/0 NaN values included),
    // shifts by a per-lane count (kept in [0, 31], where C and the CPU agree) and gathers
    // at a per-lane index — vectorized on AVX2 / AVX-512 (casts on SSE too).
    if (k == 6 && rnd() % 3 == 0) {
        if (rnd() & 1) return "((int)((float)" + genIV(d - 1, nloc) + " * " + ((rnd() & 1) ? "1.75f" : "-3.5e-3f") + "))";
        return "((int)((float)" + genIV(d - 1, nloc) + " / (float)" + genIV(d - 1, nloc) + "))";
    }
    if (k == 7 && rnd() % 3 == 0)
        return "(" + genIV(d - 1, nloc) + ((rnd() & 1) ? " << (" : " >> (") + genIV(d - 1, nloc) + " & 31))";
    if (k == 8 && rnd() % 3 == 0) return std::string((rnd() & 1) ? "x[" : "y[") + "(" + genIV(d - 1, nloc) + ") & 31]";
    static const char* ops[] = {"+", "-", "*", "&", "|", "^"};
    return "(" + genIV(d - 1, nloc) + " " + ops[rnd() % 6] + " " + genIV(d - 1, nloc) + ")";
}

// A random `if` condition for the conditional-body sweep: float comparisons over the
// locals/loads, int tests on the mask array and the thread index, combined with
// && / || / ! (short-circuit: a guarded load x[i + 1] sits behind `i + 1 < n`).
static std::string genCond(int d, int nloc) {
    if (d <= 0 || rnd() % 3 == 0) {
        static const char* c[] = {"<", "<=", ">", ">=", "==", "!="};
        switch (rnd() % 6) {
            case 0: case 1: return "(" + genLocExpr(rint(0, 2), nloc) + " " + c[rnd() % 6] + " " + genLocExpr(rint(0, 1), nloc) + ")";
            case 2: return "(m[i] " + std::string(c[rnd() % 6]) + " " + std::to_string((int)(rnd() % 5) - 2) + ")";
            case 3: return "((i & " + std::to_string(1 + rnd() % 7) + ") == " + std::to_string(rnd() % 3) + ")";
            case 4: return "(i + 1 < n && x[i + 1] > " + genLocExpr(0, nloc) + ")";
            default: return "(m[i] & " + std::to_string(1 + rnd() % 3) + ")";
        }
    }
    const int k = rnd() % 3;
    if (k == 0) return "!" + genCond(d - 1, nloc);
    return "(" + genCond(d - 1, nloc) + (k == 1 ? " && " : " || ") + genCond(d - 1, nloc) + ")";
}
// Statements for a branch: local updates and stores (some at an offset).
static std::string genBranch(int nloc, int depth) {
    std::string b;
    const int n = rint(1, 3);
    for (int j = 0; j < n; ++j) {
        const int w = rnd() % (depth > 0 ? 5 : 4);
        if (w == 0 && nloc) { static const char* c[] = {"=", "+=", "-=", "*=", "/="}; b += "t" + std::to_string(rnd() % nloc) + " " + c[rnd() % 5] + " " + genLocExpr(rint(1, 2), nloc) + "; "; }
        else if (w == 1) b += "out[i] = " + genLocExpr(rint(1, 3), nloc) + "; ";
        else if (w == 2) b += "o2[i + 1] = " + genLocExpr(rint(1, 2), nloc) + "; ";
        else if (w == 3) b += "c[i] = m[i] + " + std::to_string(rnd() % 9) + "; ";
        else b += "if (" + genCond(1, nloc) + ") { " + genBranch(nloc, depth - 1) + "} ";
    }
    return b;
}

// n floats that end exactly at an inaccessible page: reading element n (or beyond)
// faults, so a kernel that loads past what its threads may read crashes the test.
static float* guardedFloats(int n) {
#if defined(_WIN32)
    SYSTEM_INFO si; GetSystemInfo(&si); const size_t pg = si.dwPageSize;
#else
    const size_t pg = (size_t)sysconf(_SC_PAGESIZE);
#endif
    const size_t bytes = ((size_t)n * 4 + pg - 1) / pg * pg;
#if defined(_WIN32)
    char* base = (char*)VirtualAlloc(nullptr, bytes + pg, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    DWORD old; VirtualProtect(base + bytes, pg, PAGE_NOACCESS, &old);
#else
    char* base = (char*)mmap(nullptr, bytes + pg, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    mprotect(base + bytes, pg, PROT_NONE);
#endif
    return (float*)(base + bytes) - n;
}

int main() {
    // First: is the native tier even available here? (x86-64 hosts.)
    std::printf("native ABI: %s\n", NativeKernel::abi());
    if (const char* want = std::getenv("VGRE_EXPECT_NATIVE_ABI")) {
        if (std::string(want) != NativeKernel::abi()) {
            std::printf("FAIL: expected native ABI %s, got %s\n", want, NativeKernel::abi());
            return 1;
        }
    }
    std::string err;
    if (!NativeKernel::vectorEncodingSelfTest(err)) { std::printf("FAIL: vector encoding: %s\n", err.c_str()); return 1; }
    std::printf("vector encodings (SSE, AVX, AVX-512) match llvm-mc\n");
    {
        auto probe = NativeKernel::compileSource(
            "extern \"C\" __global__ void fz(float* out, const float* x, int n){"
            " int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n){ out[i]=x[i]; } }", "fz", err);
        if (!probe) {
            std::printf("SKIP: native tier unavailable on this host (%s)\n", err.c_str());
            return 0;
        }
    }

    const int block = 32, grid = 8;
    int N = block * grid;   // non-const: its address is passed as a kernel arg

    // Correctness: a real saxpy, native vs an independent reference.
    {
        const char* k = "extern \"C\" __global__ void saxpy(float a, const float* x, float* y, int n){"
                        " int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n){ y[i]=a*x[i]+y[i]; } }";
        auto nk = NativeKernel::compileSource(k, "saxpy", err);
        if (!nk) { std::printf("FAIL: saxpy native compile: %s\n", err.c_str()); return 1; }
        float a = 3.25f; std::vector<float> x(N), y0(N);
        for (int i = 0; i < N; ++i) { x[i] = randFloat(); y0[i] = randFloat(); }
        std::vector<float> y = y0; float* xp = x.data(); float* yp = y.data();
        void* args[] = {&a, &xp, &yp, &N};
        Extent g{(uint32_t)grid, 1, 1}, b{(uint32_t)block, 1, 1};
        if (!nk->launch(g, b, args, 4)) { std::printf("FAIL: saxpy native launch\n"); return 1; }
        int bad = 0; for (int i = 0; i < N; ++i) if (y[i] != a * x[i] + y0[i]) ++bad;
        if (bad) { std::printf("FAIL: saxpy native has %d mismatches vs reference\n", bad); return 1; }
        std::printf("  saxpy native == reference (%d elems)\n", N);
    }

    // Correctness: ReLU — the marquee ternary/select case.
    {
        const char* k = "extern \"C\" __global__ void relu(const float* x, float* y, int n){"
                        " int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n){ y[i] = (x[i] > 0.0f) ? x[i] : 0.0f; } }";
        auto nk = NativeKernel::compileSource(k, "relu", err);
        if (!nk) { std::printf("FAIL: relu native compile: %s\n", err.c_str()); return 1; }
        std::vector<float> x(N), y(N, -7.f);
        for (int i = 0; i < N; ++i) x[i] = randFloat() - 8.f;   // mix of signs
        float* xp = x.data(); float* yp = y.data();
        void* args[] = {&xp, &yp, &N};
        Extent g{(uint32_t)grid, 1, 1}, b{(uint32_t)block, 1, 1};
        if (!nk->launch(g, b, args, 3)) { std::printf("FAIL: relu native launch\n"); return 1; }
        int bad = 0; for (int i = 0; i < N; ++i) if (y[i] != (x[i] > 0.f ? x[i] : 0.f)) ++bad;
        if (bad) { std::printf("FAIL: relu native has %d mismatches vs reference\n", bad); return 1; }
        std::printf("  relu (ternary select) native == reference (%d elems)\n", N);
    }

    // Correctness: index-scaled math via an int→float cast of the induction var.
    {
        const char* k = "extern \"C\" __global__ void iscale(const float* x, float* y, int n){"
                        " int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n){ y[i] = x[i] * (float)i + (float)(i*2); } }";
        auto nk = NativeKernel::compileSource(k, "iscale", err);
        if (!nk) { std::printf("FAIL: iscale native compile: %s\n", err.c_str()); return 1; }
        std::vector<float> x(N), y(N, -3.f);
        for (int i = 0; i < N; ++i) x[i] = randFloat();
        float* xp = x.data(); float* yp = y.data();
        void* args[] = {&xp, &yp, &N};
        Extent g{(uint32_t)grid, 1, 1}, b{(uint32_t)block, 1, 1};
        if (!nk->launch(g, b, args, 3)) { std::printf("FAIL: iscale native launch\n"); return 1; }
        int bad = 0; for (int i = 0; i < N; ++i) if (y[i] != x[i] * (float)i + (float)(i * 2)) ++bad;
        if (bad) { std::printf("FAIL: iscale native has %d mismatches vs reference\n", bad); return 1; }
        std::printf("  iscale (int->float cast) native == reference (%d elems)\n", N);
    }

    // Correctness: saturating float→int cast (quantization), including the tricky
    // overflow / NaN inputs, vs an independent saturating reference.
    {
        const char* k = "extern \"C\" __global__ void quant(const float* x, float s, int* out, int n){"
                        " int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n){ out[i] = (int)(x[i]*s); } }";
        auto nk = NativeKernel::compileSource(k, "quant", err);
        if (!nk) { std::printf("FAIL: quant native compile: %s\n", err.c_str()); return 1; }
        float s = 1.0e6f;
        std::vector<float> x(N);
        for (int i = 0; i < N; ++i) x[i] = randFloat();
        x[0] = 5.0e9f;  x[1] = -5.0e9f;                 // over/underflow after scaling
        x[2] = 1.0f / 0.0f;  x[3] = -1.0f / 0.0f;       // ±inf
        x[4] = 0.0f / 0.0f;                             // NaN
        x[5] = 2147483647.0f;  x[6] = -2147483648.0f;   // near the int32 bounds
        std::vector<int> out(N, -1);
        float* xp = x.data(); int* op = out.data();
        void* args[] = {&xp, &s, &op, &N};
        Extent g{(uint32_t)grid, 1, 1}, b{(uint32_t)block, 1, 1};
        if (!nk->launch(g, b, args, 4)) { std::printf("FAIL: quant native launch\n"); return 1; }
        auto sat = [](double d) -> int {
            double r = std::trunc(d);
            if (std::isnan(r)) return 0;
            if (r >= 2147483647.0) return INT_MAX;
            if (r <= -2147483648.0) return INT_MIN;
            return (int)r;
        };
        int bad = 0;
        for (int i = 0; i < N; ++i) if (out[i] != sat((double)(x[i] * s))) ++bad;
        if (bad) { std::printf("FAIL: quant native has %d mismatches vs saturating reference\n", bad); return 1; }
        std::printf("  quant (saturating float->int cast) native == reference (%d elems)\n", N);
    }

    // Correctness: scalar float locals (compute-once-reuse) vs reference.
    {
        const char* k = "extern \"C\" __global__ void fma3(const float* x, const float* y, float a, float* out, int n){"
                        " int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n){"
                        " float t = a*x[i]; float u = t + y[i]; out[i] = t*u + u; } }";
        auto nk = NativeKernel::compileSource(k, "fma3", err);
        if (!nk) { std::printf("FAIL: fma3 native compile: %s\n", err.c_str()); return 1; }
        float a = 1.75f; std::vector<float> x(N), y(N), out(N, -9.f);
        for (int i = 0; i < N; ++i) { x[i] = randFloat(); y[i] = randFloat(); }
        float* xp = x.data(); float* yp = y.data(); float* op = out.data();
        void* args[] = {&xp, &yp, &a, &op, &N};
        Extent g{(uint32_t)grid, 1, 1}, b{(uint32_t)block, 1, 1};
        if (!nk->launch(g, b, args, 5)) { std::printf("FAIL: fma3 native launch\n"); return 1; }
        int bad = 0;
        for (int i = 0; i < N; ++i) { float t = a * x[i], u = t + y[i]; if (out[i] != t * u + u) ++bad; }
        if (bad) { std::printf("FAIL: fma3 native has %d mismatches vs reference\n", bad); return 1; }
        std::printf("  fma3 (float locals) native == reference (%d elems)\n", N);
    }

    // Correctness: scalar int locals (32-bit wrapping) vs reference.
    {
        const char* k = "extern \"C\" __global__ void ic(const int* x, int* out, int n){"
                        " int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n){"
                        " int k = x[i]*3 + 1; out[i] = k*k - k; } }";
        auto nk = NativeKernel::compileSource(k, "ic", err);
        if (!nk) { std::printf("FAIL: ic native compile: %s\n", err.c_str()); return 1; }
        std::vector<int> x(N), out(N, -1);
        for (int i = 0; i < N; ++i) x[i] = (int)rnd();
        int* xp = x.data(); int* op = out.data();
        void* args[] = {&xp, &op, &N};
        Extent g{(uint32_t)grid, 1, 1}, b{(uint32_t)block, 1, 1};
        if (!nk->launch(g, b, args, 3)) { std::printf("FAIL: ic native launch\n"); return 1; }
        int bad = 0;
        for (int i = 0; i < N; ++i) { int kk = x[i] * 3 + 1; if (out[i] != kk * kk - kk) ++bad; }
        if (bad) { std::printf("FAIL: ic native has %d mismatches vs reference\n", bad); return 1; }
        std::printf("  ic (int locals) native == reference (%d elems)\n", N);
    }

    // Correctness: integer bitwise + shift ops (a bit-mix, the shape of hashing /
    // quantization packing) vs reference.
    {
        const char* k = "extern \"C\" __global__ void bitmix(const int* x, int* out, int n){"
                        " int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n){"
                        " int h = x[i] ^ (x[i] >> 15); h = (h * 5) | 1; out[i] = (h << 3) ^ (~h & 255); } }";
        auto nk = NativeKernel::compileSource(k, "bitmix", err);
        if (!nk) { std::printf("FAIL: bitmix native compile: %s\n", err.c_str()); return 1; }
        std::vector<int> x(N), out(N, -1);
        for (int i = 0; i < N; ++i) x[i] = (int)rnd();
        int* xp = x.data(); int* op = out.data();
        void* args[] = {&xp, &op, &N};
        Extent g{(uint32_t)grid, 1, 1}, b{(uint32_t)block, 1, 1};
        if (!nk->launch(g, b, args, 3)) { std::printf("FAIL: bitmix native launch\n"); return 1; }
        int bad = 0;
        for (int i = 0; i < N; ++i) { int h = x[i] ^ (x[i] >> 15); h = (h * 5) | 1; if (out[i] != ((h << 3) ^ (~h & 255))) ++bad; }
        if (bad) { std::printf("FAIL: bitmix native has %d mismatches vs reference\n", bad); return 1; }
        std::printf("  bitmix (bitwise ^ | ~ << >>) native == reference (%d elems)\n", N);
    }

    // Correctness: integer / and % — including divide-by-zero and INT_MIN/-1 (the
    // x86 #DE trap cases). Oracle is the compiled tier (guards /0→0, does int64).
    {
        const char* k = "extern \"C\" __global__ void divmod(const int* x, const int* y, int* out, int n){"
                        " int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n){ out[i] = (x[i]/y[i])*100 + (x[i]%y[i]); } }";
        auto nk = NativeKernel::compileSource(k, "divmod", err);
        auto ck = CompiledKernel::compileSource(k, "divmod", err);
        if (!nk || !ck) { std::printf("FAIL: divmod compile (native=%p compiled=%p): %s\n", (void*)nk.get(), (void*)ck.get(), err.c_str()); return 1; }
        std::vector<int> x(N), y(N), on(N, 7), oc(N, 9);
        for (int i = 0; i < N; ++i) { x[i] = (int)rnd(); y[i] = (int)rnd() % 13 - 6; }  // small divisors incl 0
        x[0] = INT_MIN; y[0] = -1;   // the overflow trap case
        x[1] = 123;     y[1] = 0;    // divide by zero
        x[2] = INT_MIN; y[2] = 0;
        int* xp = x.data(); int* yp = y.data(); int* onp = on.data(); int* ocp = oc.data();
        Extent g{(uint32_t)grid, 1, 1}, b{(uint32_t)block, 1, 1};
        void* an[] = {&xp, &yp, &onp, &N}; if (!nk->launch(g, b, an, 4)) { std::printf("FAIL: divmod native launch\n"); return 1; }
        void* ac[] = {&xp, &yp, &ocp, &N}; if (!ck->launch(g, b, ac, 4)) { std::printf("FAIL: divmod compiled launch\n"); return 1; }
        int bad = 0; for (int i = 0; i < N; ++i) if (on[i] != oc[i]) ++bad;
        if (bad) { std::printf("FAIL: divmod native vs compiled has %d mismatches\n", bad); return 1; }
        std::printf("  divmod (int / %%, incl /0 and INT_MIN/-1) native == compiled tier (%d elems)\n", N);
    }

    // Correctness: a naive (flattened-2-D) GEMM — general guard bound `idx < M*N`,
    // row=idx/N & col=idx%N, an inner reduction loop, general-index loads AND a
    // general-index store C[row*N+col]. This is the matmul the mission needs.
    {
        const int M = 16, Nn = N / 16, K = 12;   // M*Nn == N (== grid*block threads)
        const char* k = "extern \"C\" __global__ void gemm(const float* A, const float* B, float* C, int M, int N, int K){"
                        " int idx=blockIdx.x*blockDim.x+threadIdx.x; if(idx < M*N){"
                        " int row=idx/N; int col=idx%N; float acc=0.0f;"
                        " for(int k=0;k<K;++k){ acc = acc + A[row*K+k]*B[k*N+col]; } C[row*N+col]=acc; } }";
        auto nk = NativeKernel::compileSource(k, "gemm", err);
        auto ck = CompiledKernel::compileSource(k, "gemm", err);
        if (!nk || !ck) { std::printf("FAIL: gemm compile (native=%p compiled=%p): %s\n", (void*)nk.get(), (void*)ck.get(), err.c_str()); return 1; }
        std::vector<float> A(M * K), B(K * Nn), Cn(M * Nn, -1.f), Cc(M * Nn, -2.f);
        for (int t = 0; t < M * K; ++t) A[t] = randFloat();
        for (int t = 0; t < K * Nn; ++t) B[t] = randFloat();
        float* Ap = A.data(); float* Bp = B.data(); float* Cnp = Cn.data(); float* Ccp = Cc.data();
        int Mv = M, Nv = Nn, Kv = K;
        Extent g{(uint32_t)grid, 1, 1}, bl{(uint32_t)block, 1, 1};
        void* an[] = {&Ap, &Bp, &Cnp, &Mv, &Nv, &Kv}; if (!nk->launch(g, bl, an, 6)) { std::printf("FAIL: gemm native launch\n"); return 1; }
        void* ac[] = {&Ap, &Bp, &Ccp, &Mv, &Nv, &Kv}; if (!ck->launch(g, bl, ac, 6)) { std::printf("FAIL: gemm compiled launch\n"); return 1; }
        int bad = 0; for (int t = 0; t < M * Nn; ++t) if (Cn[t] != Cc[t]) ++bad;
        if (bad) { std::printf("FAIL: gemm native vs compiled has %d mismatches\n", bad); return 1; }
        std::printf("  gemm (naive matmul %dx%dx%d, general bound + / %% + general store) native == compiled tier\n", M, Nn, K);
    }

    // Correctness: a TRUE 2-D kernel — row from threadIdx.y/blockIdx.y, compound
    // guard `col<W && row<H`, launched over a 2-D grid. A per-row-col dot product.
    {
        const int W = 16, H = 16, K = 8;
        const char* k = "extern \"C\" __global__ void gemm2d(const float* A, const float* B, float* C, int W, int H, int K){"
                        " int col=blockIdx.x*blockDim.x+threadIdx.x; int row=blockIdx.y*blockDim.y+threadIdx.y;"
                        " if(col < W && row < H){ float acc=0.0f; for(int k=0;k<K;++k){ acc = acc + A[row*K+k]*B[k*W+col]; } C[row*W+col]=acc; } }";
        auto nk = NativeKernel::compileSource(k, "gemm2d", err);
        auto ck = CompiledKernel::compileSource(k, "gemm2d", err);
        if (!nk || !ck) { std::printf("FAIL: gemm2d compile (native=%p compiled=%p): %s\n", (void*)nk.get(), (void*)ck.get(), err.c_str()); return 1; }
        std::vector<float> A(H * K), B(K * W), Cn(H * W, -1.f), Cc(H * W, -2.f);
        for (int t = 0; t < H * K; ++t) A[t] = randFloat();
        for (int t = 0; t < K * W; ++t) B[t] = randFloat();
        float* Ap = A.data(); float* Bp = B.data(); float* Cnp = Cn.data(); float* Ccp = Cc.data();
        int Wv = W, Hv = H, Kv = K;
        Extent g{2, 2, 1}, bl{8, 8, 1};   // 2-D grid/block → 16x16 threads
        void* an[] = {&Ap, &Bp, &Cnp, &Wv, &Hv, &Kv}; if (!nk->launch(g, bl, an, 6)) { std::printf("FAIL: gemm2d native launch\n"); return 1; }
        void* ac[] = {&Ap, &Bp, &Ccp, &Wv, &Hv, &Kv}; if (!ck->launch(g, bl, ac, 6)) { std::printf("FAIL: gemm2d compiled launch\n"); return 1; }
        int bad = 0; for (int t = 0; t < H * W; ++t) if (Cn[t] != Cc[t]) ++bad;
        if (bad) { std::printf("FAIL: gemm2d native vs compiled has %d mismatches\n", bad); return 1; }
        std::printf("  gemm2d (TRUE 2-D: threadIdx.y + compound guard + 2-D launch) native == compiled tier (%dx%d)\n", H, W);
    }

    // Correctness: general array indexing — a reverse gather x[n-1-i].
    {
        const char* k = "extern \"C\" __global__ void rev(const float* x, const float* y, float* out, int n){"
                        " int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n){ out[i] = x[n-1-i] + y[i]; } }";
        auto nk = NativeKernel::compileSource(k, "rev", err);
        if (!nk) { std::printf("FAIL: rev native compile: %s\n", err.c_str()); return 1; }
        std::vector<float> x(N), y(N), out(N, -5.f);
        for (int i = 0; i < N; ++i) { x[i] = randFloat(); y[i] = randFloat(); }
        float* xp = x.data(); float* yp = y.data(); float* op = out.data();
        void* args[] = {&xp, &yp, &op, &N};
        Extent g{(uint32_t)grid, 1, 1}, b{(uint32_t)block, 1, 1};
        if (!nk->launch(g, b, args, 4)) { std::printf("FAIL: rev native launch\n"); return 1; }
        int bad = 0; for (int i = 0; i < N; ++i) if (out[i] != x[N - 1 - i] + y[i]) ++bad;
        if (bad) { std::printf("FAIL: rev native has %d mismatches vs reference\n", bad); return 1; }
        std::printf("  rev (general index x[n-1-i]) native == reference (%d elems)\n", N);
    }

    // Correctness: sqrtf / fabsf math intrinsics (L2-normalize term shape).
    {
        const char* k = "extern \"C\" __global__ void norm(const float* x, const float* y, float* out, int n){"
                        " int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n){ out[i] = sqrtf(fabsf(x[i])) + fabsf(y[i]); } }";
        auto nk = NativeKernel::compileSource(k, "norm", err);
        if (!nk) { std::printf("FAIL: norm native compile: %s\n", err.c_str()); return 1; }
        std::vector<float> x(N), y(N), out(N, -1.f);
        for (int i = 0; i < N; ++i) { x[i] = randFloat() - 8.f; y[i] = randFloat() - 8.f; }
        float* xp = x.data(); float* yp = y.data(); float* op = out.data();
        void* args[] = {&xp, &yp, &op, &N};
        Extent g{(uint32_t)grid, 1, 1}, b{(uint32_t)block, 1, 1};
        if (!nk->launch(g, b, args, 4)) { std::printf("FAIL: norm native launch\n"); return 1; }
        int bad = 0; for (int i = 0; i < N; ++i) if (out[i] != std::sqrt(std::fabs(x[i])) + std::fabs(y[i])) ++bad;
        if (bad) { std::printf("FAIL: norm native has %d mismatches vs reference\n", bad); return 1; }
        std::printf("  norm (sqrtf/fabsf) native == reference (%d elems)\n", N);
    }

    // Correctness: bare comparisons as values (predicate masks) — 1.0f/0.0f.
    {
        const char* k = "extern \"C\" __global__ void mask(const float* x, const float* y, float* out, int n){"
                        " int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n){ out[i] = (x[i] > y[i]) + (x[i] < 0.0f) * 2.0f; } }";
        auto nk = NativeKernel::compileSource(k, "mask", err);
        if (!nk) { std::printf("FAIL: mask native compile: %s\n", err.c_str()); return 1; }
        std::vector<float> x(N), y(N), out(N, -1.f);
        for (int i = 0; i < N; ++i) { x[i] = randFloat() - 4.f; y[i] = randFloat() - 4.f; }
        float* xp = x.data(); float* yp = y.data(); float* op = out.data();
        void* args[] = {&xp, &yp, &op, &N};
        Extent g{(uint32_t)grid, 1, 1}, b{(uint32_t)block, 1, 1};
        if (!nk->launch(g, b, args, 4)) { std::printf("FAIL: mask native launch\n"); return 1; }
        int bad = 0;
        for (int i = 0; i < N; ++i) { float r = (float)(x[i] > y[i]) + (float)(x[i] < 0.0f) * 2.0f; if (out[i] != r) ++bad; }
        if (bad) { std::printf("FAIL: mask native has %d mismatches vs reference\n", bad); return 1; }
        std::printf("  mask (bare comparisons) native == reference (%d elems)\n", N);
    }

    // Correctness: fmaxf/fminf clamp to [0,1] (ReLU6-style), exercising the tricky
    // NaN / ±inf / ±0 operands. The oracle is the COMPILED TIER, not a std::fmax
    // reference: a literal (fmaxf(x,0.0f)) lets clang constant-specialise fmax to a
    // different ±0 tie-break, but the compiled tier calls fmax with two runtime Cell
    // values (no folding) — exactly what native must match.
    {
        const char* k = "extern \"C\" __global__ void clamp01(const float* x, float* out, int n){"
                        " int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n){ out[i] = fminf(fmaxf(x[i], 0.0f), 1.0f); } }";
        auto nk = NativeKernel::compileSource(k, "clamp01", err);
        auto ck = CompiledKernel::compileSource(k, "clamp01", err);
        if (!nk || !ck) { std::printf("FAIL: clamp01 compile (native=%p compiled=%p): %s\n", (void*)nk.get(), (void*)ck.get(), err.c_str()); return 1; }
        std::vector<float> x(N), on(N, -9.f), oc(N, -8.f);
        for (int i = 0; i < N; ++i) x[i] = randFloat() - 4.f;
        x[0] = 0.0f / 0.0f; x[1] = 1.0f / 0.0f; x[2] = -1.0f / 0.0f; x[3] = -0.0f; x[4] = 0.5f;
        float* xp = x.data(); float* onp = on.data(); float* ocp = oc.data();
        Extent g{(uint32_t)grid, 1, 1}, b{(uint32_t)block, 1, 1};
        void* an[] = {&xp, &onp, &N}; if (!nk->launch(g, b, an, 3)) { std::printf("FAIL: clamp01 native launch\n"); return 1; }
        void* ac[] = {&xp, &ocp, &N}; if (!ck->launch(g, b, ac, 3)) { std::printf("FAIL: clamp01 compiled launch\n"); return 1; }
        int bad = 0;
        for (int i = 0; i < N; ++i) {
            uint32_t a, c; std::memcpy(&a, &on[i], 4); std::memcpy(&c, &oc[i], 4);
            const bool nan = (a & 0x7fffffff) > 0x7f800000 && (c & 0x7fffffff) > 0x7f800000;
            if (a != c && !nan) { if (bad < 4) std::printf("  clamp01 diff i=%d x=%.9g native=%08x compiled=%08x\n", i, (double)x[i], a, c); ++bad; }
        }
        if (bad) { std::printf("FAIL: clamp01 native vs compiled has %d mismatches\n", bad); return 1; }
        std::printf("  clamp01 (fmaxf/fminf, incl NaN/inf/-0) native == compiled tier (%d elems)\n", N);
    }

    // Correctness: rsqrtf — the RMSNorm/LayerNorm core (1/sqrt computed in double,
    // like the compiled tier). Oracle is the compiled tier.
    {
        const char* k = "extern \"C\" __global__ void rms(const float* x, float* out, int n){"
                        " int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n){ out[i] = x[i] * rsqrtf(fabsf(x[i]) + 9.9999997e-07f); } }";
        auto nk = NativeKernel::compileSource(k, "rms", err);
        auto ck = CompiledKernel::compileSource(k, "rms", err);
        if (!nk || !ck) { std::printf("FAIL: rms compile (native=%p compiled=%p): %s\n", (void*)nk.get(), (void*)ck.get(), err.c_str()); return 1; }
        std::vector<float> x(N), on(N, -9.f), oc(N, -8.f);
        for (int i = 0; i < N; ++i) x[i] = randFloat() - 4.f;
        x[0] = 0.0f; x[1] = 1e30f; x[2] = -1e30f;
        float* xp = x.data(); float* onp = on.data(); float* ocp = oc.data();
        Extent g{(uint32_t)grid, 1, 1}, b{(uint32_t)block, 1, 1};
        void* an[] = {&xp, &onp, &N}; if (!nk->launch(g, b, an, 3)) { std::printf("FAIL: rms native launch\n"); return 1; }
        void* ac[] = {&xp, &ocp, &N}; if (!ck->launch(g, b, ac, 3)) { std::printf("FAIL: rms compiled launch\n"); return 1; }
        int bad = 0;
        for (int i = 0; i < N; ++i) {
            uint32_t a, c; std::memcpy(&a, &on[i], 4); std::memcpy(&c, &oc[i], 4);
            const bool nan = (a & 0x7fffffff) > 0x7f800000 && (c & 0x7fffffff) > 0x7f800000;
            if (a != c && !nan) ++bad;
        }
        if (bad) { std::printf("FAIL: rms native vs compiled has %d mismatches\n", bad); return 1; }
        std::printf("  rms (rsqrtf, double 1/sqrt) native == compiled tier (%d elems)\n", N);
    }

    // Correctness: libm transcendentals (expf/logf/sinf/cosf/floorf/ceilf) via calls
    // into the same libm the compiled tier uses (softmax/GELU/activation math).
    {
        const char* k = "extern \"C\" __global__ void trig(const float* x, const float* y, float* out, int n){"
                        " int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n){"
                        " out[i] = expf(x[i]*0.5f) + logf(fabsf(y[i]) + 1.0f) + sinf(x[i])*cosf(y[i]) + floorf(x[i]*3.0f) + ceilf(y[i]); } }";
        auto nk = NativeKernel::compileSource(k, "trig", err);
        auto ck = CompiledKernel::compileSource(k, "trig", err);
        if (!nk || !ck) { std::printf("FAIL: trig compile (native=%p compiled=%p): %s\n", (void*)nk.get(), (void*)ck.get(), err.c_str()); return 1; }
        std::vector<float> x(N), y(N), on(N, -9.f), oc(N, -8.f);
        for (int i = 0; i < N; ++i) { x[i] = randFloat() - 4.f; y[i] = randFloat() - 4.f; }
        float* xp = x.data(); float* yp = y.data(); float* onp = on.data(); float* ocp = oc.data();
        Extent g{(uint32_t)grid, 1, 1}, b{(uint32_t)block, 1, 1};
        void* an[] = {&xp, &yp, &onp, &N}; if (!nk->launch(g, b, an, 4)) { std::printf("FAIL: trig native launch\n"); return 1; }
        void* ac[] = {&xp, &yp, &ocp, &N}; if (!ck->launch(g, b, ac, 4)) { std::printf("FAIL: trig compiled launch\n"); return 1; }
        int bad = 0;
        for (int i = 0; i < N; ++i) {
            uint32_t a, c; std::memcpy(&a, &on[i], 4); std::memcpy(&c, &oc[i], 4);
            const bool nan = (a & 0x7fffffff) > 0x7f800000 && (c & 0x7fffffff) > 0x7f800000;
            if (a != c && !nan) ++bad;
        }
        if (bad) { std::printf("FAIL: trig native vs compiled has %d mismatches\n", bad); return 1; }
        std::printf("  trig (expf/logf/sinf/cosf/floorf/ceilf via libm calls) native == compiled tier (%d elems)\n", N);
    }

    // Correctness: powf (2-arg libm call) + float/int min/max vs the compiled tier.
    {
        const char* k = "extern \"C\" __global__ void pmm(const float* x, const float* y, float* out, int n){"
                        " int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n){"
                        " int a=(int)x[i]; int b=(int)y[i];"
                        " out[i] = powf(fabsf(x[i])+0.25f, y[i]) + max(x[i],y[i]) + min(x[i],3.0f) + (float)(min(a,b)+max(a,b*2)); } }";
        auto nk = NativeKernel::compileSource(k, "pmm", err);
        auto ck = CompiledKernel::compileSource(k, "pmm", err);
        if (!nk || !ck) { std::printf("FAIL: pmm compile (native=%p compiled=%p): %s\n", (void*)nk.get(), (void*)ck.get(), err.c_str()); return 1; }
        std::vector<float> x(N), y(N), on(N, -9.f), oc(N, -8.f);
        for (int i = 0; i < N; ++i) { x[i] = randFloat() - 4.f; y[i] = randFloat() - 4.f; }
        float* xp = x.data(); float* yp = y.data(); float* onp = on.data(); float* ocp = oc.data();
        Extent g{(uint32_t)grid, 1, 1}, b{(uint32_t)block, 1, 1};
        void* an[] = {&xp, &yp, &onp, &N}; if (!nk->launch(g, b, an, 4)) { std::printf("FAIL: pmm native launch\n"); return 1; }
        void* ac[] = {&xp, &yp, &ocp, &N}; if (!ck->launch(g, b, ac, 4)) { std::printf("FAIL: pmm compiled launch\n"); return 1; }
        int bad = 0;
        for (int i = 0; i < N; ++i) {
            uint32_t a, c; std::memcpy(&a, &on[i], 4); std::memcpy(&c, &oc[i], 4);
            const bool nan = (a & 0x7fffffff) > 0x7f800000 && (c & 0x7fffffff) > 0x7f800000;
            if (a != c && !nan) ++bad;
        }
        if (bad) { std::printf("FAIL: pmm native vs compiled has %d mismatches\n", bad); return 1; }
        std::printf("  pmm (powf + float/int min/max) native == compiled tier (%d elems)\n", N);
    }

    // Correctness: GELU (both tanh-approx and exact-erf forms) + exp2/log2 — the
    // activation/normalisation math AI models need, now on the fast tier.
    {
        const char* k = "extern \"C\" __global__ void gelu(const float* x, float* out, int n){"
                        " int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n){ float v=x[i];"
                        " float g1 = 0.5f*v*(1.0f + tanhf(0.7978845608f*(v + 0.044715f*v*v*v)));"
                        " float g2 = 0.5f*v*(1.0f + erff(v*0.70710678f));"
                        " out[i] = g1 + g2 + exp2f(v) - log2f(fabsf(v)+1.0f); } }";
        auto nk = NativeKernel::compileSource(k, "gelu", err);
        auto ck = CompiledKernel::compileSource(k, "gelu", err);
        if (!nk || !ck) { std::printf("FAIL: gelu compile (native=%p compiled=%p): %s\n", (void*)nk.get(), (void*)ck.get(), err.c_str()); return 1; }
        std::vector<float> x(N), on(N, -9.f), oc(N, -8.f);
        for (int i = 0; i < N; ++i) x[i] = randFloat() - 4.f;
        float* xp = x.data(); float* onp = on.data(); float* ocp = oc.data();
        Extent g{(uint32_t)grid, 1, 1}, b{(uint32_t)block, 1, 1};
        void* an[] = {&xp, &onp, &N}; if (!nk->launch(g, b, an, 3)) { std::printf("FAIL: gelu native launch\n"); return 1; }
        void* ac[] = {&xp, &ocp, &N}; if (!ck->launch(g, b, ac, 3)) { std::printf("FAIL: gelu compiled launch\n"); return 1; }
        int bad = 0;
        for (int i = 0; i < N; ++i) {
            uint32_t a, c; std::memcpy(&a, &on[i], 4); std::memcpy(&c, &oc[i], 4);
            const bool nan = (a & 0x7fffffff) > 0x7f800000 && (c & 0x7fffffff) > 0x7f800000;
            if (a != c && !nan) ++bad;
        }
        if (bad) { std::printf("FAIL: gelu native vs compiled has %d mismatches\n", bad); return 1; }
        std::printf("  gelu (tanhf/erff/exp2f/log2f) native == compiled tier (%d elems)\n", N);
    }

    // Correctness: a real per-row SOFTMAX (max-reduce, exp-sum, normalize — three
    // sequential loops + locals + general index) — the attention building block.
    {
        const int rows = 64, cols = 16;
        const char* k = "extern \"C\" __global__ void softmax(const float* x, float* out, int rows, int cols){"
                        " int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<rows){"
                        " float m=-1.0e30f; for(int j=0;j<cols;++j){ m = fmaxf(m, x[i*cols+j]); }"
                        " float s=0.0f;     for(int j=0;j<cols;++j){ s = s + expf(x[i*cols+j]-m); }"
                        " for(int j=0;j<cols;++j){ out[i*cols+j] = expf(x[i*cols+j]-m)/s; } } }";
        auto nk = NativeKernel::compileSource(k, "softmax", err);
        auto ck = CompiledKernel::compileSource(k, "softmax", err);
        if (!nk) { std::printf("FAIL: softmax NOT native-eligible: %s\n", err.c_str()); return 1; }
        if (!ck) { std::printf("FAIL: softmax compiled: %s\n", err.c_str()); return 1; }
        std::vector<float> x(rows * cols), on(rows * cols, -9.f), oc(rows * cols, -8.f);
        for (int t = 0; t < rows * cols; ++t) x[t] = randFloat() - 4.f;
        float* xp = x.data(); float* onp = on.data(); float* ocp = oc.data(); int rv = rows, cv = cols;
        Extent g{(uint32_t)grid, 1, 1}, b{(uint32_t)block, 1, 1};
        void* an[] = {&xp, &onp, &rv, &cv}; if (!nk->launch(g, b, an, 4)) { std::printf("FAIL: softmax native launch\n"); return 1; }
        void* ac[] = {&xp, &ocp, &rv, &cv}; if (!ck->launch(g, b, ac, 4)) { std::printf("FAIL: softmax compiled launch\n"); return 1; }
        int bad = 0; for (int t = 0; t < rows * cols; ++t) if (on[t] != oc[t]) ++bad;
        if (bad) { std::printf("FAIL: softmax native vs compiled has %d mismatches\n", bad); return 1; }
        std::printf("  softmax (3-loop attention row) native == compiled tier (%dx%d)\n", rows, cols);
    }

    // Correctness: a real per-row LAYERNORM (mean, variance, rsqrt normalize).
    {
        const int rows = 64, cols = 16;
        const char* k = "extern \"C\" __global__ void layernorm(const float* x, float* out, int rows, int cols){"
                        " int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<rows){"
                        " float mean=0.0f; for(int j=0;j<cols;++j){ mean = mean + x[i*cols+j]; } mean = mean/(float)cols;"
                        " float var=0.0f; for(int j=0;j<cols;++j){ var = var + (x[i*cols+j]-mean)*(x[i*cols+j]-mean); } var = var/(float)cols;"
                        " float inv = rsqrtf(var + 1.0e-5f);"
                        " for(int j=0;j<cols;++j){ out[i*cols+j] = (x[i*cols+j]-mean)*inv; } } }";
        auto nk = NativeKernel::compileSource(k, "layernorm", err);
        auto ck = CompiledKernel::compileSource(k, "layernorm", err);
        if (!nk) { std::printf("FAIL: layernorm NOT native-eligible: %s\n", err.c_str()); return 1; }
        if (!ck) { std::printf("FAIL: layernorm compiled: %s\n", err.c_str()); return 1; }
        std::vector<float> x(rows * cols), on(rows * cols, -9.f), oc(rows * cols, -8.f);
        for (int t = 0; t < rows * cols; ++t) x[t] = randFloat() - 4.f;
        float* xp = x.data(); float* onp = on.data(); float* ocp = oc.data(); int rv = rows, cv = cols;
        Extent g{(uint32_t)grid, 1, 1}, b{(uint32_t)block, 1, 1};
        void* an[] = {&xp, &onp, &rv, &cv}; if (!nk->launch(g, b, an, 4)) { std::printf("FAIL: layernorm native launch\n"); return 1; }
        void* ac[] = {&xp, &ocp, &rv, &cv}; if (!ck->launch(g, b, ac, 4)) { std::printf("FAIL: layernorm compiled launch\n"); return 1; }
        int bad = 0; for (int t = 0; t < rows * cols; ++t) if (on[t] != oc[t]) ++bad;
        if (bad) { std::printf("FAIL: layernorm native vs compiled has %d mismatches\n", bad); return 1; }
        std::printf("  layernorm (mean/var/rsqrt row) native == compiled tier (%dx%d)\n", rows, cols);
    }

    // Correctness: a per-row dot product (GEMV inner) — a bounded for-loop with an
    // accumulator and general indexing a[i*K+j] * b[j].
    {
        const int K = 5;
        const char* k = "extern \"C\" __global__ void gemv(const float* a, const float* b, float* out, int n, int K){"
                        " int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n){"
                        " float acc = 0.0f; for(int j=0;j<K;++j){ acc += a[i*K+j]*b[j]; } out[i] = acc; } }";
        auto nk = NativeKernel::compileSource(k, "gemv", err);
        if (!nk) { std::printf("FAIL: gemv native compile: %s\n", err.c_str()); return 1; }
        std::vector<float> a(N * K), b(K), out(N, -9.f);
        for (int t = 0; t < N * K; ++t) a[t] = randFloat();
        for (int t = 0; t < K; ++t) b[t] = randFloat();
        float* ap = a.data(); float* bp = b.data(); float* op = out.data(); int Kv = K;
        void* args[] = {&ap, &bp, &op, &N, &Kv};
        Extent g{(uint32_t)grid, 1, 1}, bl{(uint32_t)block, 1, 1};
        if (!nk->launch(g, bl, args, 5)) { std::printf("FAIL: gemv native launch\n"); return 1; }
        int bad = 0;
        for (int i = 0; i < N; ++i) { float acc = 0.f; for (int j = 0; j < K; ++j) acc += a[i * K + j] * b[j]; if (out[i] != acc) ++bad; }
        if (bad) { std::printf("FAIL: gemv native has %d mismatches vs reference\n", bad); return 1; }
        std::printf("  gemv (for-loop dot product) native == reference (%d rows, K=%d)\n", N, K);
    }

    // Differential fuzz: random elementwise kernels, native vs the compiled tier.
    const int kIters = 800;
    int both = 0, mismatches = 0;
    for (int it = 0; it < kIters; ++it) {
        std::string expr = src(gen(rint(1, 4)).get());
        std::string k =
            "extern \"C\" __global__ void fz(float a, float b, const float* x, const float* y, float* out, int n) {\n"
            "  int i = blockIdx.x*blockDim.x+threadIdx.x;\n"
            "  if (i < n) { out[i] = (" + expr + "); }\n}";

        auto nk = NativeKernel::compileSource(k, "fz", err);
        if (!nk) continue;   // outside the native subset — fine
        auto ck = CompiledKernel::compileSource(k, "fz", err);
        if (!ck) continue;
        ++both;

        float a = randFloat(), b = randFloat();
        std::vector<float> x(N), y(N), on(N, -1.f), oc(N, -2.f);
        for (int i = 0; i < N; ++i) { x[i] = randFloat(); y[i] = randFloat(); }
        float* xp = x.data(); float* yp = y.data(); float* onp = on.data(); float* ocp = oc.data();
        Extent g{(uint32_t)grid, 1, 1}, bl{(uint32_t)block, 1, 1};

        void* an[] = {&a, &b, &xp, &yp, &onp, &N};
        if (!nk->launch(g, bl, an, 6)) { std::printf("FAIL: native launch\n  %s\n", k.c_str()); ++mismatches; if (mismatches > 8) break; continue; }
        void* ac[] = {&a, &b, &xp, &yp, &ocp, &N};
        if (!ck->launch(g, bl, ac, 6)) { std::printf("FAIL: compiled launch\n"); ++mismatches; if (mismatches > 8) break; continue; }

        for (int i = 0; i < N; ++i) {
            uint32_t bn, bc; std::memcpy(&bn, &on[i], 4); std::memcpy(&bc, &oc[i], 4);
            const bool nan = (bn & 0x7fffffff) > 0x7f800000 && (bc & 0x7fffffff) > 0x7f800000;
            if (on[i] != oc[i] && !nan) {
                std::printf("NATIVE/COMPILED MISMATCH it=%d i=%d  native=%.9g compiled=%.9g\n  %s\n",
                            it, i, (double)on[i], (double)oc[i], k.c_str());
                ++mismatches; break;
            }
        }
        if (mismatches > 8) break;
    }

    std::printf("native float differential: %d elementwise kernels, %d mismatches\n", both, mismatches);
    if (both < 200) { std::printf("FAIL: too few native float kernels compiled (%d)\n", both); return 1; }
    if (mismatches) { std::printf("FAIL: %d native/compiled float mismatches\n", mismatches); return 1; }

    // Differential fuzz: random int32 elementwise kernels, native vs compiled tier.
    int iboth = 0, imis = 0;
    for (int it = 0; it < kIters; ++it) {
        std::string expr = srcI(genI(rint(1, 4)).get());
        std::string k =
            "extern \"C\" __global__ void fz(int a, int b, const int* x, const int* y, int* out, int n) {\n"
            "  int i = blockIdx.x*blockDim.x+threadIdx.x;\n"
            "  if (i < n) { out[i] = (" + expr + "); }\n}";

        auto nk = NativeKernel::compileSource(k, "fz", err);
        if (!nk) continue;
        auto ck = CompiledKernel::compileSource(k, "fz", err);
        if (!ck) continue;
        ++iboth;

        int a = (int)rnd(), b = (int)rnd();
        std::vector<int> x(N), y(N), on(N, 123456), oc(N, -654321);
        for (int i = 0; i < N; ++i) { x[i] = (int)rnd(); y[i] = (int)rnd(); }
        int* xp = x.data(); int* yp = y.data(); int* onp = on.data(); int* ocp = oc.data();
        Extent g{(uint32_t)grid, 1, 1}, bl{(uint32_t)block, 1, 1};

        void* an[] = {&a, &b, &xp, &yp, &onp, &N};
        if (!nk->launch(g, bl, an, 6)) { std::printf("FAIL: native int launch\n  %s\n", k.c_str()); ++imis; if (imis > 8) break; continue; }
        void* ac[] = {&a, &b, &xp, &yp, &ocp, &N};
        if (!ck->launch(g, bl, ac, 6)) { std::printf("FAIL: compiled int launch\n"); ++imis; if (imis > 8) break; continue; }

        for (int i = 0; i < N; ++i) {
            if (on[i] != oc[i]) {
                std::printf("NATIVE/COMPILED INT MISMATCH it=%d i=%d  native=%d compiled=%d\n  %s\n",
                            it, i, on[i], oc[i], k.c_str());
                ++imis; break;
            }
        }
        if (imis > 8) break;
    }

    std::printf("native int differential: %d elementwise kernels, %d mismatches\n", iboth, imis);
    if (iboth < 200) { std::printf("FAIL: too few native int kernels compiled (%d)\n", iboth); return 1; }
    if (imis) { std::printf("FAIL: %d native/compiled int mismatches\n", imis); return 1; }

    // Differential fuzz: random float exprs cast to int (quantization) — exercises
    // the saturating float→int path across the full float surface, native vs Tier-1.
    int qboth = 0, qmis = 0;
    for (int it = 0; it < kIters; ++it) {
        std::string expr = src(gen(rint(1, 4)).get());
        std::string k =
            "extern \"C\" __global__ void fz(float a, float b, const float* x, const float* y, int* out, int n) {\n"
            "  int i = blockIdx.x*blockDim.x+threadIdx.x;\n"
            "  if (i < n) { out[i] = (int)(" + expr + "); }\n}";

        auto nk = NativeKernel::compileSource(k, "fz", err);
        if (!nk) continue;
        auto ck = CompiledKernel::compileSource(k, "fz", err);
        if (!ck) continue;
        ++qboth;

        float a = randFloat(), b = randFloat();
        std::vector<float> x(N), y(N);
        std::vector<int> on(N, 111), oc(N, 222);
        for (int i = 0; i < N; ++i) { x[i] = randFloat(); y[i] = randFloat(); }
        float* xp = x.data(); float* yp = y.data(); int* onp = on.data(); int* ocp = oc.data();
        Extent g{(uint32_t)grid, 1, 1}, bl{(uint32_t)block, 1, 1};

        void* an[] = {&a, &b, &xp, &yp, &onp, &N};
        if (!nk->launch(g, bl, an, 6)) { std::printf("FAIL: native quant launch\n  %s\n", k.c_str()); ++qmis; if (qmis > 8) break; continue; }
        void* ac[] = {&a, &b, &xp, &yp, &ocp, &N};
        if (!ck->launch(g, bl, ac, 6)) { std::printf("FAIL: compiled quant launch\n"); ++qmis; if (qmis > 8) break; continue; }

        for (int i = 0; i < N; ++i) {
            if (on[i] != oc[i]) {
                std::printf("NATIVE/COMPILED QUANT MISMATCH it=%d i=%d  native=%d compiled=%d\n  %s\n",
                            it, i, on[i], oc[i], k.c_str());
                ++qmis; break;
            }
        }
        if (qmis > 8) break;
    }

    std::printf("native quant differential: %d elementwise kernels, %d mismatches\n", qboth, qmis);
    if (qboth < 200) { std::printf("FAIL: too few native quant kernels compiled (%d)\n", qboth); return 1; }
    if (qmis) { std::printf("FAIL: %d native/compiled quant mismatches\n", qmis); return 1; }

    // Differential fuzz: kernels with 1-3 scalar float locals feeding the store,
    // native vs compiled tier (compute-once-reuse shape).
    int lboth = 0, lmis = 0;
    for (int it = 0; it < kIters; ++it) {
        int nloc = rint(1, 3);
        std::string k =
            "extern \"C\" __global__ void fz(float a, float b, const float* x, const float* y, float* out, int n) {\n"
            "  int i = blockIdx.x*blockDim.x+threadIdx.x;\n"
            "  if (i < n) {\n";
        for (int j = 0; j < nloc; ++j)
            k += "    float t" + std::to_string(j) + " = " + genLocExpr(rint(1, 3), j) + ";\n";
        k += "    out[i] = " + genLocExpr(rint(1, 3), nloc) + ";\n  }\n}";

        auto nk = NativeKernel::compileSource(k, "fz", err);
        if (!nk) continue;
        auto ck = CompiledKernel::compileSource(k, "fz", err);
        if (!ck) continue;
        ++lboth;

        float a = randFloat(), b = randFloat();
        std::vector<float> x(N), y(N), on(N, -1.f), oc(N, -2.f);
        for (int i = 0; i < N; ++i) { x[i] = randFloat(); y[i] = randFloat(); }
        float* xp = x.data(); float* yp = y.data(); float* onp = on.data(); float* ocp = oc.data();
        Extent g{(uint32_t)grid, 1, 1}, bl{(uint32_t)block, 1, 1};

        void* an[] = {&a, &b, &xp, &yp, &onp, &N};
        if (!nk->launch(g, bl, an, 6)) { std::printf("FAIL: native locals launch\n  %s\n", k.c_str()); ++lmis; if (lmis > 8) break; continue; }
        void* ac[] = {&a, &b, &xp, &yp, &ocp, &N};
        if (!ck->launch(g, bl, ac, 6)) { std::printf("FAIL: compiled locals launch\n"); ++lmis; if (lmis > 8) break; continue; }

        for (int i = 0; i < N; ++i) {
            uint32_t bn, bc; std::memcpy(&bn, &on[i], 4); std::memcpy(&bc, &oc[i], 4);
            const bool nan = (bn & 0x7fffffff) > 0x7f800000 && (bc & 0x7fffffff) > 0x7f800000;
            if (on[i] != oc[i] && !nan) {
                std::printf("NATIVE/COMPILED LOCALS MISMATCH it=%d i=%d  native=%.9g compiled=%.9g\n  %s\n",
                            it, i, (double)on[i], (double)oc[i], k.c_str());
                ++lmis; break;
            }
        }
        if (lmis > 8) break;
    }

    std::printf("native locals differential: %d elementwise kernels, %d mismatches\n", lboth, lmis);
    if (lboth < 200) { std::printf("FAIL: too few native locals kernels compiled (%d)\n", lboth); return 1; }
    if (lmis) { std::printf("FAIL: %d native/compiled locals mismatches\n", lmis); return 1; }

    // Differential fuzz: general (in-range) array indexing — gather kernels, native
    // vs compiled tier. Arrays are sized N+PAD so every generated index is valid.
    const int PAD = 64;
    int gboth = 0, gmis = 0;
    for (int it = 0; it < kIters; ++it) {
        std::string expr = genGatherExpr(rint(1, 4), N, PAD);
        std::string k =
            "extern \"C\" __global__ void fz(float a, float b, const float* x, const float* y, float* out, int n) {\n"
            "  int i = blockIdx.x*blockDim.x+threadIdx.x;\n"
            "  if (i < n) { out[i] = (" + expr + "); }\n}";

        auto nk = NativeKernel::compileSource(k, "fz", err);
        if (!nk) continue;
        auto ck = CompiledKernel::compileSource(k, "fz", err);
        if (!ck) continue;
        ++gboth;

        float a = randFloat(), b = randFloat();
        std::vector<float> x(N + PAD), y(N + PAD), on(N, -1.f), oc(N, -2.f);
        for (int i = 0; i < N + PAD; ++i) { x[i] = randFloat(); y[i] = randFloat(); }
        float* xp = x.data(); float* yp = y.data(); float* onp = on.data(); float* ocp = oc.data();
        Extent g{(uint32_t)grid, 1, 1}, bl{(uint32_t)block, 1, 1};

        void* an[] = {&a, &b, &xp, &yp, &onp, &N};
        if (!nk->launch(g, bl, an, 6)) { std::printf("FAIL: native gather launch\n  %s\n", k.c_str()); ++gmis; if (gmis > 8) break; continue; }
        void* ac[] = {&a, &b, &xp, &yp, &ocp, &N};
        if (!ck->launch(g, bl, ac, 6)) { std::printf("FAIL: compiled gather launch\n"); ++gmis; if (gmis > 8) break; continue; }

        for (int i = 0; i < N; ++i) {
            uint32_t bn, bc; std::memcpy(&bn, &on[i], 4); std::memcpy(&bc, &oc[i], 4);
            const bool nan = (bn & 0x7fffffff) > 0x7f800000 && (bc & 0x7fffffff) > 0x7f800000;
            if (on[i] != oc[i] && !nan) {
                std::printf("NATIVE/COMPILED GATHER MISMATCH it=%d i=%d  native=%.9g compiled=%.9g\n  %s\n",
                            it, i, (double)on[i], (double)oc[i], k.c_str());
                ++gmis; break;
            }
        }
        if (gmis > 8) break;
    }

    std::printf("native gather differential: %d elementwise kernels, %d mismatches\n", gboth, gmis);
    if (gboth < 200) { std::printf("FAIL: too few native gather kernels compiled (%d)\n", gboth); return 1; }
    if (gmis) { std::printf("FAIL: %d native/compiled gather mismatches\n", gmis); return 1; }

    // Differential fuzz: general-index STORES (scatter) — out[n-1-i] = <expr>, a
    // bijective in-range permutation, native vs compiled tier.
    int sboth = 0, smis = 0;
    for (int it = 0; it < kIters; ++it) {
        std::string expr = genGatherExpr(rint(1, 4), N, PAD);
        std::string k =
            "extern \"C\" __global__ void fz(float a, float b, const float* x, const float* y, float* out, int n) {\n"
            "  int i = blockIdx.x*blockDim.x+threadIdx.x;\n"
            "  if (i < n) { out[n-1-i] = (" + expr + "); }\n}";

        auto nk = NativeKernel::compileSource(k, "fz", err);
        if (!nk) continue;
        auto ck = CompiledKernel::compileSource(k, "fz", err);
        if (!ck) continue;
        ++sboth;

        float a = randFloat(), b = randFloat();
        std::vector<float> x(N + PAD), y(N + PAD), on(N, -1.f), oc(N, -2.f);
        for (int i = 0; i < N + PAD; ++i) { x[i] = randFloat(); y[i] = randFloat(); }
        float* xp = x.data(); float* yp = y.data(); float* onp = on.data(); float* ocp = oc.data();
        Extent g{(uint32_t)grid, 1, 1}, bl{(uint32_t)block, 1, 1};

        void* an[] = {&a, &b, &xp, &yp, &onp, &N};
        if (!nk->launch(g, bl, an, 6)) { std::printf("FAIL: native scatter launch\n  %s\n", k.c_str()); ++smis; if (smis > 8) break; continue; }
        void* ac[] = {&a, &b, &xp, &yp, &ocp, &N};
        if (!ck->launch(g, bl, ac, 6)) { std::printf("FAIL: compiled scatter launch\n"); ++smis; if (smis > 8) break; continue; }

        for (int i = 0; i < N; ++i) {
            uint32_t bn, bc; std::memcpy(&bn, &on[i], 4); std::memcpy(&bc, &oc[i], 4);
            const bool nan = (bn & 0x7fffffff) > 0x7f800000 && (bc & 0x7fffffff) > 0x7f800000;
            if (on[i] != oc[i] && !nan) {
                std::printf("NATIVE/COMPILED SCATTER MISMATCH it=%d i=%d  native=%.9g (0x%08x) compiled=%.9g (0x%08x)"
                            "  a=%.9g b=%.9g\n  %s\n", it, i, (double)on[i], bn, (double)oc[i], bc, (double)a,
                            (double)b, k.c_str());
                ++smis; break;
            }
        }
        if (smis > 8) break;
    }
    std::printf("native scatter differential: %d elementwise kernels, %d mismatches\n", sboth, smis);
    if (sboth < 200) { std::printf("FAIL: too few native scatter kernels compiled (%d)\n", sboth); return 1; }
    if (smis) { std::printf("FAIL: %d native/compiled scatter mismatches\n", smis); return 1; }

    // Differential fuzz: TRUE 2-D elementwise kernels (row from threadIdx.y, compound
    // guard, 2-D launch, general store C[row*W+col]), native vs compiled tier.
    const int W2 = 16, H2 = 16;
    int dboth = 0, dmis = 0;
    for (int it = 0; it < kIters; ++it) {
        std::string expr = gen2dExpr(rint(1, 4));
        std::string k =
            "extern \"C\" __global__ void fz(const float* A, const float* B, float a, float* C, int W, int H) {\n"
            "  int col = blockIdx.x*blockDim.x+threadIdx.x;\n"
            "  int row = blockIdx.y*blockDim.y+threadIdx.y;\n"
            "  if (col < W && row < H) { C[row*W+col] = (" + expr + "); }\n}";

        auto nk = NativeKernel::compileSource(k, "fz", err);
        if (!nk) continue;
        auto ck = CompiledKernel::compileSource(k, "fz", err);
        if (!ck) continue;
        ++dboth;

        float a = randFloat();
        std::vector<float> A(H2 * W2), B(H2 * W2), Cn(H2 * W2, -1.f), Cc(H2 * W2, -2.f);
        for (int t = 0; t < H2 * W2; ++t) { A[t] = randFloat(); B[t] = randFloat(); }
        float* Ap = A.data(); float* Bp = B.data(); float* Cnp = Cn.data(); float* Ccp = Cc.data();
        int Wv = W2, Hv = H2;
        Extent g{2, 2, 1}, bl{8, 8, 1};
        void* an[] = {&Ap, &Bp, &a, &Cnp, &Wv, &Hv};
        if (!nk->launch(g, bl, an, 6)) { std::printf("FAIL: native 2d launch\n  %s\n", k.c_str()); ++dmis; if (dmis > 8) break; continue; }
        void* ac[] = {&Ap, &Bp, &a, &Ccp, &Wv, &Hv};
        if (!ck->launch(g, bl, ac, 6)) { std::printf("FAIL: compiled 2d launch\n"); ++dmis; if (dmis > 8) break; continue; }
        for (int t = 0; t < H2 * W2; ++t) {
            uint32_t bn, bc; std::memcpy(&bn, &Cn[t], 4); std::memcpy(&bc, &Cc[t], 4);
            const bool nan = (bn & 0x7fffffff) > 0x7f800000 && (bc & 0x7fffffff) > 0x7f800000;
            if (Cn[t] != Cc[t] && !nan) { ++dmis; break; }
        }
        if (dmis > 8) break;
    }
    std::printf("native 2-D differential: %d kernels, %d mismatches\n", dboth, dmis);
    if (dboth < 200) { std::printf("FAIL: too few native 2-D kernels compiled (%d)\n", dboth); return 1; }
    if (dmis) { std::printf("FAIL: %d native/compiled 2-D mismatches\n", dmis); return 1; }

    // Differential fuzz: per-row reduction kernels (bounded for-loop + accumulator
    // + general indexing a[i*K+j], b[j]), native vs compiled tier. a is sized
    // N*Kmax and b sized Kmax so every a[i*K+j]/b[j] with K<=Kmax is in range.
    const int Kmax = 8;
    int rboth = 0, rmis = 0;
    for (int it = 0; it < kIters; ++it) {
        int K = rint(2, Kmax);
        std::string bodyE = genReduceExpr(rint(1, 3));
        char initc[40]; std::snprintf(initc, sizeof initc, "(%.9ef)", (double)randFloat());
        std::string k =
            "extern \"C\" __global__ void fz(const float* a, const float* b, float s, float* out, int n, int K) {\n"
            "  int i = blockIdx.x*blockDim.x+threadIdx.x;\n"
            "  if (i < n) {\n"
            "    float acc = " + std::string(initc) + ";\n"
            "    for (int j = 0; j < K; ++j) { acc = (" + bodyE + "); }\n"
            "    out[i] = acc;\n  }\n}";

        auto nk = NativeKernel::compileSource(k, "fz", err);
        if (!nk) continue;
        auto ck = CompiledKernel::compileSource(k, "fz", err);
        if (!ck) continue;
        ++rboth;

        float s = randFloat();
        std::vector<float> a(N * Kmax), b(Kmax), on(N, -1.f), oc(N, -2.f);
        for (int t = 0; t < N * Kmax; ++t) a[t] = randFloat();
        for (int t = 0; t < Kmax; ++t) b[t] = randFloat();
        float* ap = a.data(); float* bp = b.data(); float* onp = on.data(); float* ocp = oc.data();
        Extent g{(uint32_t)grid, 1, 1}, bl{(uint32_t)block, 1, 1};

        void* an[] = {&ap, &bp, &s, &onp, &N, &K};
        if (!nk->launch(g, bl, an, 6)) { std::printf("FAIL: native reduce launch\n  %s\n", k.c_str()); ++rmis; if (rmis > 8) break; continue; }
        void* ac[] = {&ap, &bp, &s, &ocp, &N, &K};
        if (!ck->launch(g, bl, ac, 6)) { std::printf("FAIL: compiled reduce launch\n"); ++rmis; if (rmis > 8) break; continue; }

        for (int i = 0; i < N; ++i) {
            uint32_t bn, bc; std::memcpy(&bn, &on[i], 4); std::memcpy(&bc, &oc[i], 4);
            const bool nan = (bn & 0x7fffffff) > 0x7f800000 && (bc & 0x7fffffff) > 0x7f800000;
            if (on[i] != oc[i] && !nan) {
                std::printf("NATIVE/COMPILED REDUCE MISMATCH it=%d i=%d K=%d  native=%.9g compiled=%.9g\n  %s\n",
                            it, i, K, (double)on[i], (double)oc[i], k.c_str());
                ++rmis; break;
            }
        }
        if (rmis > 8) break;
    }

    std::printf("native reduce differential: %d loop kernels, %d mismatches\n", rboth, rmis);
    if (rboth < 200) { std::printf("FAIL: too few native reduce kernels compiled (%d)\n", rboth); return 1; }
    if (rmis) { std::printf("FAIL: %d native/compiled reduce mismatches\n", rmis); return 1; }

    // ── Lane-vectorized thread loop (4 threads per SSE pass) ──────────────────
    // The same kernel compiled with VGRE_NATIVE_VECTOR=0 (scalar loop only) is the
    // reference: every output must match bit for bit (NaN payloads included), with
    // lengths that leave 1-3 leftover threads, guards below the launch size, inputs
    // full of NaN / ±0 / ±inf / subnormals, 1-D and 2-D, and kernels split across
    // the thread pool's spans. Kernels outside the vector set must report 1 lane.
    {
        // setVec(1): the width this run tests (the host's widest, or VGRE_NATIVE_VECTOR=8
        // as the test was started with — CudaNativeAvx2 checks 8 lanes on AVX-512 hosts);
        // setVec(0): scalar only; setVec(4): SSE even on wider hosts.
        static const std::string startVec = std::getenv("VGRE_NATIVE_VECTOR") ? std::getenv("VGRE_NATIVE_VECTOR") : "";
        auto setVec = [](int mode) {
            const char* v = mode == 0 ? "0" : mode == 4 ? "4" : startVec.c_str();
#if defined(_WIN32)
            _putenv_s("VGRE_NATIVE_VECTOR", v);
#else
            if (!*v) unsetenv("VGRE_NATIVE_VECTOR"); else setenv("VGRE_NATIVE_VECTOR", v, 1);
#endif
        };
        const bool avx512 = vgre::cpu::supports("avx512f") && vgre::cpu::supports("avx512dq");
        const int hostW = avx512 ? 16 : vgre::cpu::supports("avx2") ? 8 : 4;
        // The width this run tests (CudaNativeSse: an SSE-only host, as under Rosetta 2).
        const int VW = startVec == "4" ? 4 : startVec == "8" ? std::min(hostW, 8) : hostW;
        std::printf("native vector width under test: %d lanes\n", VW);
        auto special = [](int i) -> float {
            static const uint32_t bits[] = {0x7fc00000u, 0xffc00001u, 0x80000000u, 0x00000000u, 0x7f800000u,
                                            0xff800000u, 0x00000001u, 0x807fffffu, 0x3f800000u, 0xbf800000u};
            if (i % 3 == 0) { float f; std::memcpy(&f, &bits[(i / 3) % 10], 4); return f; }
            return randFloat();
        };
        // Lane counts reported for hand-picked kernels: 4 = vectorized at every width,
        // 8 = only with masked loads/stores (AVX and up), 1 = scalar.
        struct Want { const char* body; int lanes; };
        const Want wants[] = {
            {"out[i] = a * x[i] + y[i];", 4},
            {"float t = x[i] - b; t *= t; t += sqrtf(fabsf(y[i])); out[i] = t / a;", 4},
            {"out[i] = (x[i] > y[i]) ? fmaxf(x[i], a) : fminf(y[i], -b);", 4},
            {"out[i] = (x[i] <= 0.5f) + max(x[i], y[i]) - min(a, y[i]);", 4},
            {"out[i] = expf(x[i]);", 4},              // libm call: once per lane, the same function
            {"float t = tanhf(x[i] * a) + powf(fabsf(y[i]), b); out[i] = logf(fabsf(t) + 1.0f) * erff(t);", 4},
            {"out[i] = x[i] + (float)i;", 4},          // the thread index as a value: col + lane
            {"out[i] = (float)((int)x[i]);", 4},       // float→int, saturating per lane
            {"out[i] = (float)((n << (i & 7)) >> (i & 3));", 4},   // shifts by a per-lane count (per lane on SSE)
            {"out[i] = x[(i * 7) & 31] + y[n - 1 - (i & 3)];", 4},  // gathers (one load per lane on SSE)
            {"if (x[i] > 0.0f) out[i] = y[(int)x[i] & 31];", 8},   // a gather under a mask
            {"out[i] = (float)(n / (i + 1));", 4},     // int division, per lane through double
            {"int r = i / 7; int c = i % 7; out[i] = x[r * 7 + c] * (float)(c - r);", 4},   // 2-D index math, then a gather
            {"int t = (i << 3) ^ n; t += min(i, n); out[i] = (float)t * a;", 4},   // int lanes
            {"out[i] = x[(i + 1) % n];", 4},          // a gather at a modulo index
            {"out[i] = x[(i % 7) * (n / 7 + 1) + i / 7];", 4},   // transpose index: `n / 7 + 1` computed once, broadcast
            {"out[i] = x[i + (i / 3) * (i % 5)];", 4},   // the deeper operand of `+` evaluated first, or it runs out of registers
            {"float s = 0.0f; for (int j = 0; j < 3; ++j) s += x[i]; out[i] = s;", 4},   // a loop with the same trip count in every lane
            {"float s = 0.0f; for (int j = 0; j < i; ++j) s += x[j]; out[i] = s;", 8},   // trip count varies by lane: masked loop
            {"float s = 0.0f; for (int j = 0; j < n; ++j) s += x[j] * y[i + j]; out[i] = s;", 4},   // x[j] broadcast, y[i + j] contiguous
            {"out[i] = rsqrtf(x[i]);", 1},            // computed in double: scalar
            {"out[i + 2] = x[1 + i] - y[i + n];", 4}, // invariant offsets: contiguous lanes
            {"out[i * 2] = x[i];", 1},                // strided: scalar
        };
        for (const Want& w : wants) {
            const std::string k = std::string("extern \"C\" __global__ void fz(float a, float b, const float* x, const float* y, float* out, int n) {"
                                              " int i = blockIdx.x*blockDim.x+threadIdx.x; if (i < n) { ") + w.body + " } }";
            auto nk = NativeKernel::compileSource(k, "fz", err);
            if (!nk) { std::printf("FAIL: vector lanes kernel did not compile: %s\n  %s\n", err.c_str(), w.body); return 1; }
            const int expect = w.lanes == 4 || (w.lanes == 8 && VW >= 8) ? VW : 1;
            if (nk->lanes() != expect) {
                std::printf("FAIL: '%s' runs %d lanes, expected %d\n", w.body, nk->lanes(), expect); return 1;
            }
            setVec(4);
            auto qk = NativeKernel::compileSource(k, "fz", err);
            setVec(1);
            if (!qk || qk->lanes() != (w.lanes == 4 ? 4 : 1)) { std::printf("FAIL: '%s' with VGRE_NATIVE_VECTOR=4 must run %d lanes\n", w.body, w.lanes == 4 ? 4 : 1); return 1; }
            setVec(0);
            auto sk = NativeKernel::compileSource(k, "fz", err);
            setVec(1);
            if (!sk || sk->lanes() != 1) { std::printf("FAIL: VGRE_NATIVE_VECTOR=0 must give a scalar kernel\n"); return 1; }
        }
        // Edge cases the fuzzers keep away from, vector loop vs scalar loop bit for bit: shift
        // counts of 32 and more (both loops mask them to 5 bits, as the CPU masks cl), float→int
        // casts of NaN, ±inf and values past ±2^31 (saturating), and gathers under a mask whose
        // inactive lanes' indices point far outside the data (they must read nothing).
        {
            struct Edge { const char* body; bool needsAvx2; };
            const Edge edges[] = {
                {"out[i] = (float)((n << (i + 27)) ^ (-n >> (i + 29)) ^ (n << (i * 5)));", false},
                {"out[i] = (float)(int)(x[i] * 1.0e10f) + (float)(int)(x[i] / 0.0f) + (float)(int)x[i];", false},
                {"if (i < 1) out[i] = y[i * 100000000];", true},
                // division and modulo by 0, -1 and others, of INT_MIN / INT_MAX and ordinary values
                {"int d = (i % 5) - 2; int v = (i % 3 == 0) * (-2147483647 - 1) + (i % 3 == 1) * 2147483647 + (i % 3 == 2) * (n * i - 900);"
                 " out[i] = (float)(v / d) + (float)(v % d) * 0.5f + (float)(n / (d + 2)) * 0.25f;", false},
                {"if (i < 2 && x[i] < 1.0e30f) out[i] = y[(i - 1) * 100000000 + 50];", true},
            };
            for (const Edge& ed : edges) {
                const std::string k = std::string("extern \"C\" __global__ void fz(float a, float b, const float* x, const float* y, float* out, int n) {"
                                                  " int i = blockIdx.x*blockDim.x+threadIdx.x; if (i < n) { ") + ed.body + " } }";
                auto vk = NativeKernel::compileSource(k, "fz", err);
                setVec(0);
                auto sk = NativeKernel::compileSource(k, "fz", err);
                setVec(1);
                if (!vk || !sk) { std::printf("FAIL: edge kernel did not compile: %s\n  %s\n", err.c_str(), ed.body); return 1; }
                if (vk->lanes() != (ed.needsAvx2 && VW < 8 ? 1 : VW)) {
                    std::printf("FAIL: edge kernel '%s' runs %d lanes, expected %d\n", ed.body, vk->lanes(), ed.needsAvx2 && VW < 8 ? 1 : VW);
                    return 1;
                }
                const int n = 77, blk = 32, grd = (n + blk - 1) / blk;
                std::vector<float> x(n), y(n), ov(n, 7.f), os(n, 7.f);
                for (int i = 0; i < n; ++i) { x[(size_t)i] = i % 4 == 0 ? special(i) : (float)(i - 30) * 1.3e8f; y[(size_t)i] = (float)i + 0.5f; }
                // The masked gathers read y[0] and y[50] only: x[0] is NaN, so lane 0 of the second is inactive.
                x[0] = std::numeric_limits<float>::quiet_NaN();
                float a = 1.f, b = 2.f;
                const float* xp = x.data(); const float* yp = y.data();
                float* ovp = ov.data(); float* osp = os.data();
                int nn = n;
                void* av[] = {&a, &b, &xp, &yp, &ovp, &nn};
                void* as[] = {&a, &b, &xp, &yp, &osp, &nn};
                Extent g{(uint32_t)grd, 1, 1}, bl{(uint32_t)blk, 1, 1};
                if (!vk->launch(g, bl, av, 6) || !sk->launch(g, bl, as, 6)) { std::printf("FAIL: edge kernel launch\n"); return 1; }
                for (int i = 0; i < n; ++i)
                    if (std::memcmp(&ov[(size_t)i], &os[(size_t)i], 4)) {
                        std::printf("FAIL: edge kernel '%s' (%d lanes): element %d is %.9g, scalar %.9g\n", ed.body, vk->lanes(), i,
                                    (double)ov[(size_t)i], (double)os[(size_t)i]);
                        return 1;
                    }
            }
            std::printf("native vector edge cases (shift counts >= 32, saturating casts, masked gathers, division by 0 and -1): %d lanes == scalar\n", VW);
        }
        // Bitwise differential: vector vs scalar native code over random expressions.
        int vboth = 0, vvec = 0, vvec4 = 0, vfall = 0, vmis = 0;
        const int lens[] = {1, 3, 4, 5, 7, 31, 33, 257, 1021, 9001};
        for (int it = 0; it < 600 && vmis == 0; ++it) {
            const int nloc = rint(0, 2);
            std::string k = "extern \"C\" __global__ void fz(float a, float b, const float* x, const float* y, float* out, int n) {\n"
                            "  int i = blockIdx.x*blockDim.x+threadIdx.x;\n  if (i < n) {\n";
            for (int j = 0; j < nloc; ++j)
                k += "    float t" + std::to_string(j) + " = " + genLocExpr(rint(1, 3), j) + ";\n";
            static const char* cops[] = {"+=", "-=", "*=", "/="};
            if (nloc && rint(0, 1)) k += "    t0 " + std::string(cops[rnd() % 4]) + " " + src(gen(rint(1, 2)).get()) + ";\n";
            k += "    out[i] = " + (nloc ? genLocExpr(rint(1, 3), nloc) : src(gen(rint(1, 4)).get())) + ";\n  }\n}";
            if (it % 2) {   // half the kernels read and write at call-invariant offsets of i
                static const char* ix[] = {"i", "i + 1", "2 + i", "i + 3", "n + i", "i + n"};
                for (const char* load : {"x[i]", "y[i]"})
                    for (size_t p = k.find(load); p != std::string::npos; p = k.find(load, p + 1)) {
                        const std::string r = std::string(1, load[0]) + "[" + ix[rnd() % 6] + "]";
                        k.replace(p, 4, r);
                    }
                if (rnd() % 2) k.replace(k.find("out[i] ="), 8, rnd() % 2 ? "out[i + 1] =" : "out[n + i] =");
            }
            auto vk = NativeKernel::compileSource(k, "fz", err);
            setVec(4);
            auto qk = NativeKernel::compileSource(k, "fz", err);
            setVec(0);
            auto sk = NativeKernel::compileSource(k, "fz", err);
            setVec(1);
            if (!vk || !qk || !sk) continue;
            ++vboth;
            if (vk->lanes() == VW) ++vvec;
            if (qk->lanes() == 4) ++vvec4;
            if (VW > 4 && vk->lanes() < VW && vk->lanes() > 1) ++vfall;   // a narrower width instead
            const int n = lens[it % 10];
            const int blk = (it % 4 == 0) ? 64 : 32;
            const int grd = (n + 8 + blk - 1) / blk;   // more threads than n: the guard trims
            const int total = grd * blk;
            float a = special(it), b = special(it + 1);
            const int alloc = total + n + 4;   // room for the offset accesses (largest: n + i, i + 3)
            std::vector<float> x(alloc), y(alloc), ov(alloc, 7.f), oq(alloc, 7.f), os(alloc, 7.f);
            for (int i = 0; i < alloc; ++i) { x[i] = special(i + it); y[i] = special(2 * i + it + 1); }
            float* xp = x.data(); float* yp = y.data(); float* ovp = ov.data(); float* oqp = oq.data(); float* osp = os.data();
            int nn = n;
            void* av[] = {&a, &b, &xp, &yp, &ovp, &nn};
            void* aq[] = {&a, &b, &xp, &yp, &oqp, &nn};
            void* as[] = {&a, &b, &xp, &yp, &osp, &nn};
            Extent g{(uint32_t)grd, 1, 1}, bl{(uint32_t)blk, 1, 1};
            if (!vk->launch(g, bl, av, 6) || !qk->launch(g, bl, aq, 6) || !sk->launch(g, bl, as, 6)) {
                std::printf("FAIL: vector differential launch\n"); return 1;
            }
            for (const std::vector<float>* o : {&ov, &oq})
                if (std::memcmp(o->data(), os.data(), sizeof(float) * alloc) != 0) {
                    for (int i = 0; i < alloc; ++i)
                        if (std::memcmp(&(*o)[i], &os[i], 4) != 0) {
                            std::printf("VECTOR(%d lanes)/SCALAR MISMATCH it=%d n=%d i=%d vector=%.9g scalar=%.9g\n%s\n",
                                        o == &ov ? vk->lanes() : qk->lanes(), it, n, i, (double)(*o)[i], (double)os[i], k.c_str());
                            break;
                        }
                    ++vmis;
                }
        }
        // Int lanes: random int kernels (int locals, compound updates, ++, offsets, the
        // thread index, an int→float store), vector vs forced SSE vs scalar, bitwise.
        int iv = 0, ivv = 0, ivq = 0;
        for (int it = 0; it < 500 && vmis == 0; ++it) {
            const int nloc = rint(0, 2);
            std::string k = "extern \"C\" __global__ void fz(int a, int b, const int* x, const int* y, int* out, float* fo, int n) {\n"
                            "  int i = blockIdx.x*blockDim.x+threadIdx.x;\n  if (i < n) {\n";
            for (int j = 0; j < nloc; ++j) k += "    int t" + std::to_string(j) + " = " + genIV(rint(1, 3), j) + ";\n";
            if (nloc && rnd() % 2) { static const char* c[] = {"+=", "-=", "*="}; k += "    t0 " + std::string(c[rnd() % 3]) + " " + genIV(rint(1, 2), nloc) + ";\n"; }
            if (nloc && rnd() % 3 == 0) k += (rnd() & 1) ? "    t0++;\n" : "    --t0;\n";
            k += std::string("    out[") + ((rnd() % 3) ? "i" : "i + 2") + "] = " + genIV(rint(1, 4), nloc) + ";\n";
            if (rnd() % 2) k += "    fo[i] = (float)(" + genIV(rint(1, 3), nloc) + ") * 0.5f;\n";
            k += "  }\n}";
            auto vk = NativeKernel::compileSource(k, "fz", err);
            setVec(4);
            auto qk = NativeKernel::compileSource(k, "fz", err);
            setVec(0);
            auto sk = NativeKernel::compileSource(k, "fz", err);
            setVec(1);
            if (!vk || !qk || !sk) continue;
            ++iv;
            if (vk->lanes() > 1) ++ivv;
            if (qk->lanes() == 4) ++ivq;
            const int n = lens[it % 10];
            const int blk = 32, grd = (n + 8 + blk - 1) / blk, total = grd * blk, alloc = total + n + 4;
            int a = (int)rnd(), b = (int)(rnd() % 64) - 32;
            std::vector<int> x(alloc), y(alloc), ov(alloc, 5), oq(alloc, 5), os(alloc, 5);
            std::vector<float> fv(alloc, 7.f), fq(alloc, 7.f), fs(alloc, 7.f);
            for (int i = 0; i < alloc; ++i) {
                x[i] = (i % 7 == 0) ? INT_MIN + i : (i % 5 == 0) ? INT_MAX - i : (int)rnd();
                y[i] = (int)rnd() >> (rnd() % 31);
            }
            const int* xp = x.data(); const int* yp = y.data();
            int* ovp = ov.data(); int* oqp = oq.data(); int* osp = os.data();
            float* fvp = fv.data(); float* fqp = fq.data(); float* fsp = fs.data();
            int nn = n;
            void* av[] = {&a, &b, &xp, &yp, &ovp, &fvp, &nn};
            void* aq[] = {&a, &b, &xp, &yp, &oqp, &fqp, &nn};
            void* as[] = {&a, &b, &xp, &yp, &osp, &fsp, &nn};
            Extent g{(uint32_t)grd, 1, 1}, bl{(uint32_t)blk, 1, 1};
            if (!vk->launch(g, bl, av, 7) || !qk->launch(g, bl, aq, 7) || !sk->launch(g, bl, as, 7)) { std::printf("FAIL: int vector launch\n"); return 1; }
            if (ov != os || oq != os || std::memcmp(fv.data(), fs.data(), 4 * alloc) || std::memcmp(fq.data(), fs.data(), 4 * alloc)) {
                for (int i = 0; i < alloc; ++i)
                    if (ov[i] != os[i] || oq[i] != os[i] || std::memcmp(&fv[i], &fs[i], 4) || std::memcmp(&fq[i], &fs[i], 4)) {
                        std::printf("INT VECTOR/SCALAR MISMATCH it=%d n=%d i=%d (%d lanes): out %d/%d/%d fo %.9g/%.9g/%.9g\n%s\n",
                                    it, n, i, vk->lanes(), ov[i], oq[i], os[i], (double)fv[i], (double)fq[i], (double)fs[i], k.c_str());
                        break;
                    }
                ++vmis;
            }
        }
        std::printf("native int vector differential: %d kernels (%d vectorized, %d on forced SSE), %d mismatches\n", iv, ivv, ivq, vmis);
        if (vmis) { std::printf("FAIL: int vector/scalar mismatches\n"); return 1; }
        if (ivv < 150 || ivq < 150) { std::printf("FAIL: too few int kernels vectorized (%d of %d)\n", ivv, iv); return 1; }
        // Conditional bodies: `if` / `else` (nested, short-circuit && / ||, !) over float
        // and int conditions — the native code (default width, forced SSE, scalar)
        // bitwise among itself and against the compiled tier.
        int cboth = 0, cvec = 0, cmis = 0;
        for (int it = 0; it < 500 && cmis == 0; ++it) {
            const int nloc = rint(0, 2);
            std::string k = "extern \"C\" __global__ void fz(float a, float b, const float* x, const float* y, float* out, int n, const int* m, int* c, float* o2) {\n"
                            "  int i = blockIdx.x*blockDim.x+threadIdx.x;\n  if (i < n) {\n";
            for (int j = 0; j < nloc; ++j) k += "    float t" + std::to_string(j) + " = " + genLocExpr(rint(1, 2), j) + ";\n";
            k += "    if (" + genCond(rint(0, 2), nloc) + ") { " + genBranch(nloc, 1) + "}";
            if (rnd() % 2) k += " else { " + genBranch(nloc, 1) + "}";
            k += "\n";
            if (nloc && rnd() % 2) k += "    out[i] = " + genLocExpr(rint(1, 2), nloc) + ";\n";
            k += "  }\n}";
            auto vk = NativeKernel::compileSource(k, "fz", err);
            if (!vk) { std::printf("FAIL: conditional kernel did not compile natively: %s\n%s\n", err.c_str(), k.c_str()); return 1; }
            setVec(4);
            auto qk = NativeKernel::compileSource(k, "fz", err);
            setVec(0);
            auto sk = NativeKernel::compileSource(k, "fz", err);
            setVec(1);
            auto ck = CompiledKernel::compileSource(k, "fz", err);
            if (!qk || !sk || !ck) { std::printf("FAIL: conditional kernel compile (%s)\n%s\n", err.c_str(), k.c_str()); return 1; }
            ++cboth;
            if (vk->lanes() > 1) ++cvec;
            const int n = lens[it % 10];
            const int blk = 32, grd = (n + 8 + blk - 1) / blk, total = grd * blk, alloc = total + 4;
            float a = special(it), b = special(it + 1);
            std::vector<float> x(alloc), y(alloc);
            std::vector<int> m(alloc);
            for (int i = 0; i < alloc; ++i) { x[i] = special(i + it); y[i] = special(3 * i + it); m[i] = (int)(rnd() % 7) - 3; }
            std::vector<std::vector<float>> outs(4, std::vector<float>(alloc, 7.f));
            std::vector<std::vector<int>> cs(4, std::vector<int>(alloc, -9));
            std::vector<std::vector<float>> o2s(4, std::vector<float>(alloc, 3.f));
            const float* xp = x.data(); const float* yp = y.data(); const int* mp = m.data(); int nn = n;
            Extent g{(uint32_t)grd, 1, 1}, bl{(uint32_t)blk, 1, 1};
            for (int v = 0; v < 4; ++v) {
                float* op = outs[v].data(); int* cp = cs[v].data(); float* o2p = o2s[v].data();
                void* av[] = {&a, &b, &xp, &yp, &op, &nn, &mp, &cp, &o2p};
                const bool okl = v == 0 ? vk->launch(g, bl, av, 9) : v == 1 ? qk->launch(g, bl, av, 9)
                               : v == 2 ? sk->launch(g, bl, av, 9) : ck->launch(g, bl, av, 9);
                if (!okl) { std::printf("FAIL: conditional launch %d\n", v); return 1; }
            }
            for (int i = 0; i < alloc && !cmis; ++i)
                for (int v = 0; v < 4; ++v) {
                    auto eq = [&](float p, float q) {
                        return v < 3 ? std::memcmp(&p, &q, 4) == 0 : (p == q || (std::isnan(p) && std::isnan(q)));
                    };
                    if (!eq(outs[v][i], outs[2][i]) || !eq(o2s[v][i], o2s[2][i]) || cs[v][i] != cs[2][i]) {
                        std::printf("CONDITIONAL MISMATCH it=%d n=%d i=%d variant=%d (%d lanes): %.9g vs scalar %.9g, c %d vs %d\n%s\n",
                                    it, n, i, v, vk->lanes(), (double)outs[v][i], (double)outs[2][i], cs[v][i], cs[2][i], k.c_str());
                        ++cmis; break;
                    }
                }
        }
        // Loads behind a branch or behind `&&` must not be performed for lanes whose
        // thread does not reach them: x ends at an inaccessible page, so the last
        // lanes' x[i + 1] / x[i + 3] would fault.
        for (int n : {1, 7, 8, 9, 1021, 1024, 4093}) {
            float* xg = guardedFloats(n);
            for (int i = 0; i < n; ++i) xg[i] = special(i);
            const char* ks[] = {
                "extern \"C\" __global__ void fz(const float* x, float* out, int n) { int i = blockIdx.x*blockDim.x+threadIdx.x;"
                " if (i < n) { float t = x[i]; if (i + 1 < n && x[i + 1] > t) t = x[i + 1]; out[i] = t; } }",
                "extern \"C\" __global__ void fz(const float* x, float* out, int n) { int i = blockIdx.x*blockDim.x+threadIdx.x;"
                " if (i < n) { if (i + 3 < n) { out[i] = x[i + 3] - x[i]; } else { out[i] = -x[i]; } } }",
                "extern \"C\" __global__ void fz(const float* x, float* out, int n) { int i = blockIdx.x*blockDim.x+threadIdx.x;"
                " if (i < n) { out[i] = 0.0f; if (!(i + 2 >= n || x[i + 2] <= 0.0f)) out[i] = x[i + 2]; } }",
                // A trip count per lane: lane i reads x[i .. n-1] and no further.
                "extern \"C\" __global__ void fz(const float* x, float* out, int n) { int i = blockIdx.x*blockDim.x+threadIdx.x;"
                " if (i < n) { float s = 0.0f; for (int j = 0; j < min(n - i, 9); ++j) { s += x[i + j] * x[n - 1 - j]; } out[i] = s; } }",
            };
            for (const char* kk : ks) {
                auto vk = NativeKernel::compileSource(kk, "fz", err);
                setVec(0);
                auto sk = NativeKernel::compileSource(kk, "fz", err);
                setVec(1);
                if (!vk || !sk || (VW >= 8 && vk->lanes() != VW)) { std::printf("FAIL: guarded-load kernel (%s, %d lanes)\n%s\n", err.c_str(), vk ? vk->lanes() : 0, kk); return 1; }
                std::vector<float> ov(n + 8, 5.f), os(n + 8, 5.f);
                float* ovp = ov.data(); float* osp = os.data(); int nn = n;
                void* av[] = {&xg, &ovp, &nn}; void* as[] = {&xg, &osp, &nn};
                Extent g{(uint32_t)((n + 63) / 64), 1, 1}, bl{64, 1, 1};
                if (!vk->launch(g, bl, av, 3) || !sk->launch(g, bl, as, 3)) { std::printf("FAIL: guarded-load launch\n"); return 1; }
                if (std::memcmp(ov.data(), os.data(), 4 * (n + 8))) { std::printf("FAIL: guarded-load mismatch n=%d\n%s\n", n, kk); return 1; }
            }
        }
        std::printf("native conditional differential: %d kernels (%d vectorized), %d mismatches\n", cboth, cvec, cmis);
        if (cmis) { std::printf("FAIL: conditional-body mismatches\n"); return 1; }
        // Loops in the body: random stencils / dot products over a loop variable that is
        // the same in every lane (x[i + j] contiguous, w[j] broadcast), with branches and
        // loop-carried locals, vector vs forced SSE vs scalar vs the compiled tier.
        int lboth2 = 0, lvec = 0;
        for (int it = 0; it < 300; ++it) {
            const int j0 = rint(-3, 1), j1 = rint(0, 5);
            std::string k = "extern \"C\" __global__ void fz(float a, float b, const float* x, const float* y, float* out, int n, const float* w, int K) {\n"
                            "  int i = blockIdx.x*blockDim.x+threadIdx.x;\n  if (i < n) {\n"
                            "    float t0 = " + genLocExpr(rint(0, 2), 0) + ";\n";
            // The bound: a constant, a parameter, or one that differs between lanes
            // (masked iterations at 8+ lanes) -- among them `j - (j & 4) * (i & 1) < ...`,
            // whose test fails for a lane at j = 3 and holds again at j = 4: that lane must
            // stay out, as its scalar loop has exited. Sometimes inside an `if`, whose mask
            // the loop's lanes start from.
            const int bk = rnd() % 5;
            const std::string bound = bk == 0 ? std::string("K") : bk == 1 ? std::string("(i & 7) - 2")
                                    : bk == 2 ? std::string("((i ^ K) & 3) + 1") : std::to_string(j1);
            const bool inIf = rnd() % 3 == 0;
            if (inIf) k += "    if (x[i] > a) {\n";
            k += "    for (int j = " + std::to_string(j0) + "; " + (bk == 4 ? "j - (j & 4) * (i & 1)" : "j") + " " +
                 ((rnd() & 1) ? "<" : "<=") + " " + (bk == 4 ? std::string("(i & 2) + 3") : bound) +
                 "; " + ((rnd() % 4) ? "++j" : "j += 2") + ") {\n";
            k += "      t0 " + std::string((rnd() & 1) ? "+=" : "-=") + " x[i + j] * w[j + 3]" + ((rnd() & 1) ? " - y[j + 3 + i]" : "") + ";\n";
            const bool innerIf = rnd() % 2;
            if (innerIf) k += "      if (x[i + j] > t0 || (j & 1) == 1) { t0 = t0 * " + genLocExpr(0, 1) + "; }\n";
            k += std::string("    }\n") + (inIf ? "    }\n" : "") + "    out[i] = t0" + std::string((rnd() & 1) ? " + (float)K" : "") + ";\n  }\n}";
            auto vk = NativeKernel::compileSource(k, "fz", err);
            setVec(4);
            auto qk = NativeKernel::compileSource(k, "fz", err);
            setVec(0);
            auto sk = NativeKernel::compileSource(k, "fz", err);
            setVec(1);
            auto ck = CompiledKernel::compileSource(k, "fz", err);
            if (!vk || !qk || !sk || !ck) { std::printf("FAIL: loop kernel did not compile (%s)\n%s\n", err.c_str(), k.c_str()); return 1; }
            ++lboth2;
            if (vk->lanes() > 1) ++lvec;
            // Branches and lane-varying trip counts need masked stores (AVX and up);
            // everything else vectorizes at every width.
            const bool needsMask = inIf || innerIf || bk == 1 || bk == 2 || bk == 4;
            if (vk->lanes() != (needsMask && VW < 8 ? 1 : VW) || qk->lanes() != (needsMask ? 1 : 4)) {
                std::printf("FAIL: loop kernel runs %d lanes (%d forced SSE), expected %d\n%s\n", vk->lanes(), qk->lanes(),
                            needsMask && VW < 8 ? 1 : VW, k.c_str());
                return 1;
            }
            const int n = lens[it % 10];
            const int blk = 32, grd = (n + 8 + blk - 1) / blk, total = grd * blk, pad = 8;
            float a = special(it), b = special(it + 1);
            int K = rint(-1, 5);
            std::vector<float> xs(total + 2 * pad + 8), ys(total + 2 * pad + 16), w(16);
            for (size_t i = 0; i < xs.size(); ++i) xs[i] = special((int)i + it);
            for (size_t i = 0; i < ys.size(); ++i) ys[i] = special(3 * (int)i + it);
            for (int i = 0; i < 16; ++i) w[i] = special(5 * i + it);
            const float* xp = xs.data() + pad; const float* yp = ys.data() + pad; const float* wp = w.data(); int nn = n;
            std::vector<std::vector<float>> outs(4, std::vector<float>(total, 7.f));
            Extent g{(uint32_t)grd, 1, 1}, bl{(uint32_t)blk, 1, 1};
            for (int v = 0; v < 4; ++v) {
                float* op = outs[v].data();
                void* av[] = {&a, &b, &xp, &yp, &op, &nn, &wp, &K};
                const bool okl = v == 0 ? vk->launch(g, bl, av, 8) : v == 1 ? qk->launch(g, bl, av, 8)
                               : v == 2 ? sk->launch(g, bl, av, 8) : ck->launch(g, bl, av, 8);
                if (!okl) { std::printf("FAIL: loop kernel launch %d\n", v); return 1; }
            }
            for (int i = 0; i < total; ++i)
                for (int v = 0; v < 4; ++v) {
                    const float p = outs[v][i], q = outs[2][i];
                    const bool same = v < 3 ? std::memcmp(&p, &q, 4) == 0 : (p == q || (std::isnan(p) && std::isnan(q)));
                    if (!same) {
                        std::printf("LOOP MISMATCH it=%d n=%d K=%d i=%d variant=%d (%d lanes): %.9g vs scalar %.9g\n%s\n",
                                    it, n, K, i, v, vk->lanes(), (double)p, (double)q, k.c_str());
                        return 1;
                    }
                }
        }
        // C = A x B, one thread per output column of a row: A[row*K + k] the same in every
        // lane, B[k*N + col] contiguous.
        for (int N : {1, 7, 8, 13, 64, 67}) for (int K : {1, 5, 32}) {
            const char* kk = "extern \"C\" __global__ void mm(const float* A, const float* B, float* C, int M, int N, int K) {"
                             " int col = blockIdx.x*blockDim.x+threadIdx.x; int row = blockIdx.y*blockDim.y+threadIdx.y;"
                             " if (col < N && row < M) { float acc = 0.0f;"
                             " for (int k = 0; k < K; ++k) acc += A[row * K + k] * B[k * N + col];"
                             " C[row * N + col] = acc; } }";
            auto vk = NativeKernel::compileSource(kk, "mm", err);
            setVec(0);
            auto sk = NativeKernel::compileSource(kk, "mm", err);
            setVec(1);
            if (!vk || !sk || vk->lanes() != VW) { std::printf("FAIL: matmul kernel not vectorized (%s)\n", err.c_str()); return 1; }
            const int M = 5;
            std::vector<float> A(M * K), B(K * N), Cv(M * N, 1.f), Cs(M * N, 1.f);
            for (int i = 0; i < M * K; ++i) A[i] = randFloat();
            for (int i = 0; i < K * N; ++i) B[i] = randFloat();
            const float* Ap = A.data(); const float* Bp = B.data(); float* Cvp = Cv.data(); float* Csp = Cs.data();
            int Mv = M, Nv = N, Kv = K;
            void* av[] = {&Ap, &Bp, &Cvp, &Mv, &Nv, &Kv}; void* as[] = {&Ap, &Bp, &Csp, &Mv, &Nv, &Kv};
            Extent g{(uint32_t)((N + 15) / 16), (uint32_t)((M + 3) / 4), 1}, bl{16, 4, 1};
            if (!vk->launch(g, bl, av, 6) || !sk->launch(g, bl, as, 6)) { std::printf("FAIL: matmul launch\n"); return 1; }
            if (std::memcmp(Cv.data(), Cs.data(), 4 * M * N)) { std::printf("FAIL: matmul vector/scalar mismatch N=%d K=%d\n", N, K); return 1; }
        }
        // Negative C indices (x points into the middle of its buffer): `int` index
        // arithmetic is sign-extended, scalar and vector, loads and stores.
        for (int vec : {0, 1}) {
            setVec(vec);
            const char* kk = "extern \"C\" __global__ void fz(const float* x, float* out, int n, int s) {"
                             " int i = blockIdx.x*blockDim.x+threadIdx.x; if (i < n) { out[i - 4] = x[i - 3] * 2.0f + x[s + i]; } }";
            auto nk = NativeKernel::compileSource(kk, "fz", err);
            setVec(1);
            if (!nk) { std::printf("FAIL: negative-index kernel (%s)\n", err.c_str()); return 1; }
            const int n = 37; std::vector<float> xb(n + 16), ob(n + 16, 9.f);
            for (int i = 0; i < n + 16; ++i) xb[i] = (float)(i * 3 - 7);
            const float* xp = xb.data() + 8; float* op = ob.data() + 8; int nn = n, sv = -5;
            void* av[] = {&xp, &op, &nn, &sv};
            if (!nk->launch(Extent{2, 1, 1}, Extent{32, 1, 1}, av, 4)) { std::printf("FAIL: negative-index launch\n"); return 1; }
            for (int i = 0; i < n; ++i)
                if (op[i - 4] != xp[i - 3] * 2.0f + xp[i - 5]) { std::printf("FAIL: negative index (vec=%d) at %d\n", vec, i); return 1; }
        }
        std::printf("native loop differential: %d kernels (%d vectorized), 0 mismatches; matmul 18 shapes\n", lboth2, lvec);
        // 2-D, indexed row*W + col: rows that fail `row < H` skip the vector loop (and
        // must not write their row); columns leave tails.
        int v2 = 0;
        for (int W : {5, 8, 13, 64, 67}) for (int H : {1, 3, 6}) {
            const char* k = "extern \"C\" __global__ void fz(const float* A, const float* B, float s, float* C, int W, int H) {"
                            " int col = blockIdx.x*blockDim.x+threadIdx.x; int row = blockIdx.y*blockDim.y+threadIdx.y;"
                            " if (col < W && row < H) { float t = A[row * W + col] * s;"
                            " C[col + row * W] = (t > B[col]) ? t - B[row * W + col] : fmaxf(t, -s); } }";
            auto vk = NativeKernel::compileSource(k, "fz", err);
            setVec(4);
            auto qk = NativeKernel::compileSource(k, "fz", err);
            setVec(0);
            auto sk = NativeKernel::compileSource(k, "fz", err);
            setVec(1);
            if (!vk || !qk || !sk || vk->lanes() != VW || qk->lanes() != 4) { std::printf("FAIL: 2-D vector kernel (%s)\n", err.c_str()); return 1; }
            const int bx = 16, by = 4, gx = (W + bx - 1) / bx + 1, gy = (H + by - 1) / by + 1;
            const int cols = gx * bx * gy * by + gx * bx;   // room for every row the launch covers
            std::vector<float> A(cols), B(cols), Cv(cols, 3.f), Cq(cols, 3.f), Cs(cols, 3.f);
            for (int i = 0; i < cols; ++i) { A[i] = special(i); B[i] = special(i + 5); }
            float s = 1.5f; const float* Ap = A.data(); const float* Bp = B.data();
            float* Cvp = Cv.data(); float* Cqp = Cq.data(); float* Csp = Cs.data();
            int Wv = W, Hv = H;
            void* av[] = {&Ap, &Bp, &s, &Cvp, &Wv, &Hv};
            void* aq[] = {&Ap, &Bp, &s, &Cqp, &Wv, &Hv};
            void* as[] = {&Ap, &Bp, &s, &Csp, &Wv, &Hv};
            Extent g{(uint32_t)gx, (uint32_t)gy, 1}, bl{(uint32_t)bx, (uint32_t)by, 1};
            if (!vk->launch(g, bl, av, 6) || !qk->launch(g, bl, aq, 6) || !sk->launch(g, bl, as, 6)) { std::printf("FAIL: 2-D vector launch\n"); return 1; }
            if (std::memcmp(Cv.data(), Cs.data(), sizeof(float) * cols) != 0 || std::memcmp(Cq.data(), Cs.data(), sizeof(float) * cols) != 0) {
                std::printf("FAIL: 2-D vector/scalar mismatch W=%d H=%d\n", W, H); return 1;
            }
            ++v2;
        }
        // Many threads: spans split across the pool, each starting mid-array.
        {
            const char* k = "extern \"C\" __global__ void fz(float a, const float* x, float* y, int n) {"
                            " int i = blockIdx.x*blockDim.x+threadIdx.x; if (i < n) { y[i] = a * x[i] + y[i]; } }";
            auto vk = NativeKernel::compileSource(k, "fz", err);
            if (!vk || vk->lanes() != VW) { std::printf("FAIL: saxpy is not vectorized\n"); return 1; }
            const int n = 1 << 20 | 3, blk = 256, grd = (n + blk - 1) / blk;
            std::vector<float> x(n), y0(n);
            for (int i = 0; i < n; ++i) { x[i] = special(i); y0[i] = special(i + 7); }
            std::vector<float> y = y0;
            float a = -2.5f; float* xp = x.data(); float* yp = y.data(); int nn = n;
            void* av[] = {&a, &xp, &yp, &nn};
            if (!vk->launch(Extent{(uint32_t)grd, 1, 1}, Extent{(uint32_t)blk, 1, 1}, av, 4)) { std::printf("FAIL: big saxpy launch\n"); return 1; }
            for (int i = 0; i < n; ++i) {
                const float want = a * x[i] + y0[i];
                if (std::memcmp(&y[i], &want, 4) != 0 && !(std::isnan(y[i]) && std::isnan(want))) {
                    std::printf("FAIL: vector saxpy at %d: %.9g vs %.9g\n", i, (double)y[i], (double)want); return 1;
                }
            }
        }
        std::printf("native vector differential: %d kernels (%d on %d lanes, %d on 4 lanes forced, %d fell back to 4), "
                    "%d mismatches; 2-D %d shapes\n", vboth, vvec, VW, vvec4, vfall, vmis, v2);
        if (vmis) { std::printf("FAIL: vector/scalar mismatches\n"); return 1; }
        if (vvec < 150 || vvec4 < 150) { std::printf("FAIL: too few vectorized kernels (%d / %d)\n", vvec, vvec4); return 1; }
    }

    std::printf("PASS: native x86-64 JIT matches the compiled tier on %d float + %d int + %d quant + %d locals + %d gather + %d reduce kernels\n",
                both, iboth, qboth, lboth, gboth, rboth);
    return 0;
}
