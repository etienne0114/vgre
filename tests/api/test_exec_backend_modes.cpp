// VGRE_EXEC_BACKEND selects where the tier ladder starts, per registration:
//   unset          → fastest tier that accepts the kernel
//   cp / compiled  → the compiled tier (skips both native-code tiers)
//   interp         → only the PTX interpreter (the reference oracle)
// Every mode must still compute the same, correct result.
#undef NDEBUG
#include "vgre/api/vgre_c_api.h"
#include "vgre/core/runtime_engine.h"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

static int g_fail = 0;
#define CHECK(c, m) do { if (!(c)) { std::printf("FAIL: %s (line %d)\n", m, __LINE__); ++g_fail; } } while (0)

static void setMode(const char* m) {
#if defined(_WIN32)
    _putenv_s("VGRE_EXEC_BACKEND", m ? m : "");
#else
    if (m) setenv("VGRE_EXEC_BACKEND", m, 1); else unsetenv("VGRE_EXEC_BACKEND");
#endif
}

static int runMode(const char* mode, const std::string& name) {
    setMode(mode);
    const std::string src = "extern \"C\" __global__ void " + name +
        "(float a, const float* x, float* y, int n) {"
        " int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) { y[i] = a * x[i] + y[i]; } }";
    uint64_t kid = 0;
    CHECK(vgre_register_kernel(name.c_str(), src.c_str(), &kid) == VGRE_SUCCESS, "register");
    const int N = 300;
    std::vector<float> hx(N), hy(N), out(N);
    for (int i = 0; i < N; ++i) { hx[i] = 0.5f * i; hy[i] = 1.0f - i; }
    void *dx = nullptr, *dy = nullptr;
    vgre_malloc(&dx, N * sizeof(float)); vgre_malloc(&dy, N * sizeof(float));
    vgre_memcpy(dx, hx.data(), N * sizeof(float), VGRE_MEMCPY_HOST_TO_DEVICE);
    vgre_memcpy(dy, hy.data(), N * sizeof(float), VGRE_MEMCPY_HOST_TO_DEVICE);
    float a = 3.0f; int n = N;
    void* args[] = {&a, &dx, &dy, &n};
    uint32_t grid[3] = {(N + 63) / 64, 1, 1}, block[3] = {64, 1, 1};
    CHECK(vgre_launch_kernel(kid, grid, block, args, 4, 0, 0) == VGRE_SUCCESS, "launch");
    vgre_synchronize();
    vgre_memcpy(out.data(), dy, N * sizeof(float), VGRE_MEMCPY_DEVICE_TO_HOST);
    for (int i = 0; i < N; ++i)
        if (out[i] != a * hx[i] + hy[i]) { CHECK(false, "result"); break; }
    vgre_free(dx); vgre_free(dy);
    return vgre::core::RuntimeEngine::instance().backendKernelTierByName(name);
}

int main() {
    CHECK(vgre_init() == VGRE_SUCCESS, "init");
    const int tAuto = runMode(nullptr, "k_auto");
    const int tCp = runMode("cp", "k_cp");
    const int tInterp = runMode("interp", "k_interp");
    std::printf("tiers: auto=%d cp=%d interp=%d (3 ssa, 2 native, 1 compiled, 0 interpreter)\n",
                tAuto, tCp, tInterp);
#if defined(__x86_64__) || defined(_M_X64) || defined(__aarch64__)
    CHECK(tAuto >= 2, "auto mode reaches a native-code tier on x86-64/AArch64");
#endif
    CHECK(tCp == 1, "cp mode uses the compiled tier");
    CHECK(tInterp == 0, "interp mode uses only the interpreter");
    setMode(nullptr);
    vgre_shutdown();
    if (g_fail == 0) std::printf("PASS: VGRE_EXEC_BACKEND modes select the tier and agree\n");
    return g_fail == 0 ? 0 : 1;
}
