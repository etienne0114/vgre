// __shared__ declarations of every shape through the runtime, with the LLVM JIT selected
// (ctest sets VGRE_EXEC_BACKEND=llvm in LLVM builds): each thread reads what another thread
// of its block wrote before __syncthreads(). The JIT lays out one-dimensional arrays of
// fundamental types, bool, __half and __half2; a __shared__ scalar, a multi-dimensional
// array or an array of a struct / vector type ran there as a per-thread variable (a read of
// another thread's element returned garbage) and now runs on the from-scratch tiers.
#undef NDEBUG
#include "vgre/api/vgre_c_api.h"
#if defined(VGRE_ENABLE_JIT)
#include "vgre/compiler/llvm_translation_engine.h"
#endif

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static int g_fail = 0;
#define CHECK(c, m) do { if (!(c)) { std::printf("FAIL: %s (line %d)\n", std::string(m).c_str(), __LINE__); ++g_fail; } } while (0)

struct Case { const char* name; const char* body; };

// Each kernel writes out[i] for i in [0, 256) from a neighbour's shared slot; the expected
// value is computed below by `want`.
static const Case kCases[] = {
    {"int[64]", "__shared__ int sh[64]; sh[threadIdx.x] = i * 3; __syncthreads(); out[i] = sh[threadIdx.x ^ 1];"},
    {"int[8][8]", "__shared__ int sh[8][8]; sh[threadIdx.x / 8][threadIdx.x % 8] = i * 3; __syncthreads();"
                  " int j = threadIdx.x ^ 1; out[i] = sh[j / 8][j % 8];"},
    {"int scalar", "__shared__ int s; if (threadIdx.x == 1) s = i * 3; __syncthreads();"
                   " out[i] = s + (int)(threadIdx.x ^ 1) * 3 - 3;"},
    {"float4[64]", "__shared__ float4 sh[64]; sh[threadIdx.x] = make_float4((float)(i * 3), 0.0f, 0.0f, 0.0f);"
                   " __syncthreads(); out[i] = (int)sh[threadIdx.x ^ 1].x;"},
    {"struct[64]", "__shared__ P sh[64]; sh[threadIdx.x].a = i * 3; sh[threadIdx.x].b = 1.0f; __syncthreads();"
                   " out[i] = sh[threadIdx.x ^ 1].a;"},
    {"bool[64]", "__shared__ bool sh[64]; sh[threadIdx.x] = true; __syncthreads();"
                 " out[i] = sh[threadIdx.x ^ 1] ? ((i ^ 1) * 3) : -1;"},
    {"__half[64]", "__shared__ __half sh[64]; sh[threadIdx.x] = __float2half((float)(i * 3)); __syncthreads();"
                   " out[i] = (int)__half2float(sh[threadIdx.x ^ 1]);"},
};

int main() {
    const char* tier = std::getenv("VGRE_EXEC_BACKEND");
    std::printf("tier: %s\n", tier && *tier ? tier : "(default)");

#if defined(VGRE_ENABLE_JIT)
    {   // which declarations the JIT lays out itself
        namespace c = vgre::compiler;
        CHECK(c::llvmJitLaysOutShared("__global__ void k(float* o) { __shared__ float a[64]; extern __shared__ int d[]; }"),
              "1-D float array and extern array are laid out");
        CHECK(c::llvmJitLaysOutShared("__global__ void k() { __shared__ __half h[8]; __shared__ const bool b[4]; }"),
              "__half and bool arrays are laid out");
        CHECK(c::llvmJitLaysOutShared("__global__ void k(float* o) { o[0] = 1.0f; }"), "no shared memory");
        CHECK(!c::llvmJitLaysOutShared("__global__ void k() { __shared__ int s; }"), "a scalar is not");
        CHECK(!c::llvmJitLaysOutShared("__global__ void k() { __shared__ int s[8][8]; }"), "a 2-D array is not");
        CHECK(!c::llvmJitLaysOutShared("__global__ void k() { __shared__ float4 s[8]; }"), "a vector-type array is not");
        CHECK(!c::llvmJitLaysOutShared("struct P { int a; };\n__global__ void k() { __shared__ P s[8]; __shared__ int t[4]; }"),
              "a struct array is not, beside one that is");
    }
#endif

    CHECK(vgre_init() == VGRE_SUCCESS, "vgre_init");
    const int n = 256;
    void* d = nullptr;
    CHECK(vgre_malloc(&d, n * 4) == VGRE_SUCCESS, "malloc");
    for (size_t k = 0; k < sizeof(kCases) / sizeof(kCases[0]); ++k) {
        const std::string name = "jsh" + std::to_string(k);
        const std::string src = std::string("struct P { int a; float b; };\nextern \"C\" __global__ void ") + name +
                                "(int* out) {\n  int i = blockIdx.x * blockDim.x + threadIdx.x;\n  " + kCases[k].body + "\n}\n";
        uint64_t kid = 0;
        CHECK(vgre_register_kernel(name.c_str(), src.c_str(), &kid) == VGRE_SUCCESS, std::string("register ") + kCases[k].name);
        std::vector<int32_t> h(n, -7);
        vgre_memcpy(d, h.data(), n * 4, VGRE_MEMCPY_HOST_TO_DEVICE);
        void* args[] = {&d};
        uint32_t grid[3] = {n / 64, 1, 1}, block[3] = {64, 1, 1};
        CHECK(vgre_launch_kernel(kid, grid, block, args, 1, 0, 0) == VGRE_SUCCESS, std::string("launch ") + kCases[k].name);
        vgre_synchronize();
        vgre_memcpy(h.data(), d, n * 4, VGRE_MEMCPY_DEVICE_TO_HOST);
        int bad = 0;
        for (int i = 0; i < n; ++i) bad += h[(size_t)i] != (i ^ 1) * 3;
        std::printf("  %-12s %d/%d wrong (out[0] = %d)\n", kCases[k].name, bad, n, h[0]);
        CHECK(bad == 0, std::string("__shared__ ") + kCases[k].name + " is shared by the block");
    }
    vgre_free(d);
    vgre_shutdown();
    if (g_fail) { std::printf("%d failure(s)\n", g_fail); return 1; }
    std::printf("PASS\n");
    return 0;
}
