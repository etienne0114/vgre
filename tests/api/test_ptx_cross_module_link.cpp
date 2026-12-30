/**
 * Test: Cross-module PTX linking (cuLinkCreate / cuLinkAddData / cuLinkComplete)
 *
 * Verifies that cuLinkComplete correctly deduplicates .extern .func declarations
 * when two PTX modules cross-reference each other's symbols: module A forward-
 * declares helper() as extern and calls it; module B defines helper().
 * After linking, the merged PTX must contain exactly one definition of helper
 * and zero remaining .extern .func declarations for it.
 */

#include <iostream>
#include <cstring>
#include <string>

// ── Minimal CUDA Driver API types ────────────────────────────────────────────
extern "C" {

typedef int    CUresult;
typedef void*  CUlinkState;

static constexpr CUresult CUDA_SUCCESS              = 0;
static constexpr CUresult CUDA_ERROR_INVALID_VALUE  = 1;

// Options type (unused, but part of the signature)
enum CUjit_option { CU_JIT_MAX_REGISTERS = 0 };

CUresult cuLinkCreate(unsigned int numOptions, int *options, void **optionValues,
                      CUlinkState *stateOut);
CUresult cuLinkAddData(CUlinkState state, int type, void *data, size_t size,
                       const char *name, unsigned int numOptions,
                       int *options, void **optionValues);
CUresult cuLinkComplete(CUlinkState state, void **cubinOut, size_t *sizeOut);
CUresult cuLinkDestroy(CUlinkState state);
CUresult cuModuleLoadData(void **mod, const void *image);
CUresult cuModuleGetFunction(void **fn, void *mod, const char *name);
CUresult cuModuleUnload(void *mod);
CUresult cuLaunchKernel(void *, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void *, void **, void **);
CUresult cuCtxSynchronize();


} // extern "C"

static int g_pass = 0, g_total = 0;

static void check(const char *name, bool ok) {
    ++g_total;
    if (ok) { ++g_pass; std::cout << "PASS [" << g_total << "] " << name << "\n"; }
    else    { std::cerr << "FAIL [" << g_total << "] " << name << "\n"; }
}

// ── PTX snippets ──────────────────────────────────────────────────────────────
//
// Module A: declares helper as .extern .func, defines entry_a that calls it.
static const char kPtxA[] =
    ".version 7.0\n"
    ".target sm_80\n"
    ".address_size 64\n"
    "\n"
    ".extern .func helper (.param .u32 p);\n"
    "\n"
    ".visible .entry entry_a (.param .u32 val)\n"
    "{\n"
    "    .reg .u32 %r0;\n"
    "    ld.param.u32 %r0, [val];\n"
    "    { .param .u32 pval;\n"
    "      st.param.u32 [pval], %r0;\n"
    "      call.uni helper, (pval);\n"
    "    }\n"
    "    ret;\n"
    "}\n";

// Module B: defines helper(), forward-declares entry_a as .extern .func.
static const char kPtxB[] =
    ".version 7.0\n"
    ".target sm_80\n"
    ".address_size 64\n"
    "\n"
    ".extern .func entry_a (.param .u32 p);\n"
    "\n"
    ".visible .func helper (.param .u32 p)\n"
    "{\n"
    "    .reg .u32 %r1;\n"
    "    ld.param.u32 %r1, [p];\n"
    "    ret;\n"
    "}\n";

// ── Sub-tests ─────────────────────────────────────────────────────────────────

static void test_lifecycle() {
    CUlinkState state = nullptr;
    bool ok = (cuLinkCreate(0, nullptr, nullptr, &state) == CUDA_SUCCESS);
    ok &= (state != nullptr);
    ok &= (cuLinkDestroy(state) == CUDA_SUCCESS);
    ok &= (cuLinkCreate(0, nullptr, nullptr, nullptr) == CUDA_ERROR_INVALID_VALUE);
    check("cuLinkCreate / cuLinkDestroy lifecycle", ok);
}

static void test_null_rejection() {
    CUlinkState state = nullptr;
    cuLinkCreate(0, nullptr, nullptr, &state);
    // null data
    bool ok = (cuLinkAddData(state, 0, nullptr, 10, "a", 0, nullptr, nullptr)
               != CUDA_SUCCESS);
    // zero size
    char dummy[] = "dummy";
    ok &= (cuLinkAddData(state, 0, dummy, 0, "b", 0, nullptr, nullptr)
           != CUDA_SUCCESS);
    cuLinkDestroy(state);
    check("cuLinkAddData rejects null/zero inputs", ok);
}

static void test_cross_module_dedup() {
    CUlinkState state = nullptr;
    cuLinkCreate(0, nullptr, nullptr, &state);

    // Add module A first, then module B
    char ptxA[sizeof(kPtxA)];
    char ptxB[sizeof(kPtxB)];
    memcpy(ptxA, kPtxA, sizeof(kPtxA));
    memcpy(ptxB, kPtxB, sizeof(kPtxB));

    bool ok = (cuLinkAddData(state, 0, ptxA, strlen(ptxA), "moduleA",
                             0, nullptr, nullptr) == CUDA_SUCCESS);
    ok &= (cuLinkAddData(state, 0, ptxB, strlen(ptxB), "moduleB",
                         0, nullptr, nullptr) == CUDA_SUCCESS);

    void   *cubin  = nullptr;
    size_t  cusize = 0;
    ok &= (cuLinkComplete(state, &cubin, &cusize) == CUDA_SUCCESS);
    ok &= (cubin != nullptr && cusize > 0);

    if (ok) {
        std::string merged(static_cast<const char*>(cubin), cusize);

        // helper must appear as a definition (.func helper), not only as extern
        bool hasHelperDef = (merged.find(".func helper") != std::string::npos);

        // The .extern .func helper declaration should have been stripped
        // (still may appear as .func entry_a extern since entry_a IS defined)
        // Specifically: ".extern .func helper" should not exist after merge
        bool externHelperGone =
            (merged.find(".extern .func helper") == std::string::npos);

        ok = hasHelperDef && externHelperGone;
        if (!ok) {
            std::cerr << "  hasHelperDef=" << hasHelperDef
                      << " externHelperGone=" << externHelperGone << "\n";
        }
    }

    cuLinkDestroy(state);
    check("cuLinkComplete deduplicates .extern .func for cross-module symbols", ok);
}

static void test_merged_contains_both_entries() {
    CUlinkState state = nullptr;
    cuLinkCreate(0, nullptr, nullptr, &state);

    char ptxA[sizeof(kPtxA)];
    char ptxB[sizeof(kPtxB)];
    memcpy(ptxA, kPtxA, sizeof(kPtxA));
    memcpy(ptxB, kPtxB, sizeof(kPtxB));

    cuLinkAddData(state, 0, ptxA, strlen(ptxA), "A", 0, nullptr, nullptr);
    cuLinkAddData(state, 0, ptxB, strlen(ptxB), "B", 0, nullptr, nullptr);

    void *cubin = nullptr; size_t sz = 0;
    cuLinkComplete(state, &cubin, &sz);

    bool ok = false;
    if (cubin && sz > 0) {
        std::string merged(static_cast<const char*>(cubin), sz);
        // Both entry_a and helper must be present in merged output
        ok = (merged.find("entry_a") != std::string::npos) &&
             (merged.find("helper")  != std::string::npos);
    }

    cuLinkDestroy(state);
    check("merged PTX contains both entry_a and helper symbols", ok);
}

static void test_empty_link() {
    CUlinkState state = nullptr;
    cuLinkCreate(0, nullptr, nullptr, &state);
    void *cubin = nullptr; size_t sz = 999;
    bool ok = (cuLinkComplete(state, &cubin, &sz) == CUDA_SUCCESS);
    ok &= (sz == 0);
    cuLinkDestroy(state);
    check("cuLinkComplete on empty state returns empty output", ok);
}

// A module with an entry, a string `$str` and a weak function that every module has, and `callee`,
// which the other module defines.
static std::string moduleText(const char *entry, const char *text, const char *callee, const char *defines, int factor) {
    std::string bytes;
    for (const char *p = text; *p; ++p) bytes += (p == text ? "" : ", ") + std::to_string(int(*p));
    const std::string signature = " (.param .b32 func_retval0) ";
    return ".version 7.0\n.target sm_80\n.address_size 64\n"
           ".extern .func" + signature + callee + " (.param .b32 a);\n"
           ".global .align 1 .b8 $str[4] = {" + bytes + ", 0};\n"
           ".weak .func" + signature + "common (.param .b32 a)\n{\n .reg .b32 %r<3>;\n ld.param.u32 %r1, [a];\n add.s32 %r2, %r1, 1000;\n"
           " st.param.b32 [func_retval0+0], %r2;\n ret;\n}\n"
           ".visible .func" + signature + defines + " (.param .b32 a)\n{\n .reg .b32 %r<3>;\n ld.param.u32 %r1, [a];\n mul.lo.s32 %r2, %r1, " + std::to_string(factor) + ";\n"
           " st.param.b32 [func_retval0+0], %r2;\n ret;\n}\n"
           ".visible .entry " + entry + " (.param .u64 out)\n{\n .reg .b32 %r<9>;\n .reg .b64 %rd<5>;\n ld.param.u64 %rd1, [out];\n"
           " mov.u64 %rd2, $str;\n ld.global.u8 %r1, [%rd2+1];\n"
           " { .param .b32 p0; .param .b32 r0;\n st.param.b32 [p0+0], %r1;\n call.uni (r0), " + callee + ", (p0);\n ld.param.b32 %r2, [r0+0];\n }\n"
           " { .param .b32 p0; .param .b32 r0;\n st.param.b32 [p0+0], %r2;\n call.uni (r0), common, (p0);\n ld.param.b32 %r3, [r0+0];\n }\n"
           " st.global.u32 [%rd1], %r3;\n ret;\n}\n";
}

static int runEntry(void *mod, const char *name) {
    void *fn = nullptr;
    int out = -1, *p = &out;
    void *args[] = {&p};
    if (cuModuleGetFunction(&fn, mod, name) != CUDA_SUCCESS || cuLaunchKernel(fn, 1, 1, 1, 1, 1, 1, 0, nullptr, args, nullptr) != CUDA_SUCCESS ||
        cuCtxSynchronize() != CUDA_SUCCESS) return -1;
    return out;
}

static void test_linked_module_runs() {
    std::string a = moduleText("first", "abc", "times5", "times3", 3), b = moduleText("second", "xyz", "times3", "times5", 5);
    CUlinkState state = nullptr;
    cuLinkCreate(0, nullptr, nullptr, &state);
    bool ok = cuLinkAddData(state, 1, &a[0], a.size(), "a", 0, nullptr, nullptr) == CUDA_SUCCESS &&
              cuLinkAddData(state, 1, &b[0], b.size() + 1, "b", 0, nullptr, nullptr) == CUDA_SUCCESS;
    void *cubin = nullptr, *mod = nullptr;
    size_t size = 0;
    ok = ok && cuLinkComplete(state, &cubin, &size) == CUDA_SUCCESS && cuModuleLoadData(&mod, cubin) == CUDA_SUCCESS;
    const std::string text = ok ? static_cast<const char *>(cubin) : "";
    const auto count = [&](const char *what) {
        int n = 0;
        for (size_t at = text.find(what); at != std::string::npos; at = text.find(what, at + 1)) ++n;
        return n;
    };
    check("linked module: one header, one of the weak definitions", count(".version") == 1 && count(".weak") == 1 && count(".extern") == 0);
    cuLinkDestroy(state);
    // Each module keeps its own `$str`; the functions are found across the modules.
    check("linked module: calls cross modules, local names stay apart",
          ok && runEntry(mod, "first") == 'b' * 5 + 1000 && runEntry(mod, "second") == 'y' * 3 + 1000);
    if (mod) cuModuleUnload(mod);
}

static void test_link_errors_are_logged() {
    std::string a = moduleText("first", "abc", "times5", "times3", 3), b = moduleText("second", "xyz", "times5", "times3", 5);
    char log[200] = "?";
    int options[] = {5 /* CU_JIT_ERROR_LOG_BUFFER */, 6 /* …_SIZE_BYTES */};
    void *values[] = {log, reinterpret_cast<void *>(sizeof log)};
    CUlinkState state = nullptr;
    cuLinkCreate(2, options, values, &state);
    cuLinkAddData(state, 1, &a[0], a.size(), "a", 0, nullptr, nullptr);
    cuLinkAddData(state, 1, &b[0], b.size(), "b", 0, nullptr, nullptr);
    void *cubin = nullptr;
    size_t size = 0;
    const CUresult twice = cuLinkComplete(state, &cubin, &size);
    const bool named = std::strstr(log, "times3") && reinterpret_cast<size_t>(values[1]) == std::strlen(log) + 1;
    char junk[] = "not an object file";
    const CUresult object = cuLinkAddData(state, 3, junk, sizeof junk, "junk.o", 0, nullptr, nullptr);
    const bool file = std::strstr(log, "junk.o") != nullptr;
    const CUresult nvvm = cuLinkAddData(state, 5, junk, sizeof junk, "x", 0, nullptr, nullptr);
    cuLinkDestroy(state);
    check("a symbol defined twice is an error, named in the log", twice != CUDA_SUCCESS && !cubin && named);
    check("unusable inputs are refused with a log", object == 200 && file && nvvm == 801);
}

// ── Main ──────────────────────────────────────────────────────────────────────

int main()
{
    std::cout << "=== Test: Cross-module PTX Linking ===\n";

    test_lifecycle();
    test_null_rejection();
    test_cross_module_dedup();
    test_merged_contains_both_entries();
    test_empty_link();
    test_linked_module_runs();
    test_link_errors_are_logged();

    std::cout << "\nResult: " << g_pass << "/" << g_total << " passed\n";
    return (g_pass == g_total) ? 0 : 1;
}
