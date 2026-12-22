// Conversions to bool and the truth of floating values follow C on every tier:
// `bool b = x` is `x != 0` (0.5 and NaN are true, -0.0 is false) and stores 0 or 1,
// an integer converts the same way (256 or 1 << 33 is true, not its low byte),
// `!x` is `x == 0`, and a floating condition (`if (x)`, `while (x)`, `x ? a : b`)
// is true for NaN. Each execution mode runs the same kernel against the C answer.
// (The tiers once truncated a float before testing it, left a bool holding 2, 127
// or 300, read a float condition's bits as an integer, or treated NaN as false.)
#undef NDEBUG
#include "vgre/api/vgre_c_api.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static int g_fail = 0;

static const char* kSrc = R"(
__device__ int asInt(bool b) { return b ? 1 : 0; }
extern "C" __global__ void NAME(const float* x, const double* d, int* o, bool* ob, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
  bool b = x[i];
  bool c = d[i];
  o[8 * i] = b;
  o[8 * i + 1] = (bool)x[i];
  o[8 * i + 2] = c;
  o[8 * i + 3] = asInt(x[i]);
  o[8 * i + 4] = (int)(bool)d[i] + 2 * (int)(!x[i]);
  bool e = false; e = d[i];
  o[8 * i + 5] = e;
  ob[i] = x[i];
  int k = (int)(x[i] * 4.0f); long long L = (long long)k << 33; unsigned char uc = (unsigned char)(k * 64);
  bool p = k, q = L, r = uc, s2 = (bool)k, t = !L, u = (bool)(x[i] * 0.25f), v = !(x[i] * 0.25f);
  int w = p + 2 * q + 4 * r + 8 * s2 + 16 * t + 32 * u + 64 * v;
  if (x[i] * 0.25f) w += 128;
  w += (d[i] * 0.5 ? 256 : 0);
  int it = 0; float z = x[i] * 0.25f; while (z && it < 3) { ++it; z = 0.0f; } w += it << 9;
  o[8 * i + 6] = w;
  o[8 * i + 7] = (x[i] && d[i]) + 2 * (x[i] || 0.0f) + 4 * !d[i];
})";

static void setMode(const char* m) {
#if defined(_WIN32)
    _putenv_s("VGRE_EXEC_BACKEND", m ? m : "");
#else
    if (m && *m) setenv("VGRE_EXEC_BACKEND", m, 1); else unsetenv("VGRE_EXEC_BACKEND");
#endif
}

int main() {
    if (vgre_init() != VGRE_SUCCESS) { std::printf("FAIL: init\n"); return 1; }
    const float xs[] = {0.5f, -0.25f, 0.0f, -0.0f, NAN, 2.0f, 1e30f, INFINITY, 1e-40f, 300.0f, -0.125f, 64.0f};
    const int n = (int)(sizeof xs / sizeof *xs);
    std::vector<double> ds(n);
    for (int i = 0; i < n; ++i) ds[(size_t)i] = xs[i] == 1e-40f ? 1e-310 : (double)xs[i];

    // the C answer
    std::vector<int> want((size_t)8 * n);
    std::vector<unsigned char> wantB((size_t)n);
    for (int i = 0; i < n; ++i) {
        const float x = xs[i];
        const double dd = ds[(size_t)i];
        const int tx = x != 0.0f, td = dd != 0.0;
        // (int)(x * 4) as the tiers convert: toward zero, saturated, NaN -> 0
        const float x4 = x * 4.0f;
        const int k = std::isnan(x4) ? 0 : x4 >= 2147483647.0f ? 2147483647 : x4 <= -2147483648.0f ? (-2147483647 - 1) : (int)x4;
        const long long L = (long long)k * (1ll << 33);
        const unsigned char uc = (unsigned char)(unsigned)(k * 64u);
        const float q = x * 0.25f;
        const int tq = q != 0.0f;
        int* o = &want[(size_t)8 * i];
        o[0] = o[1] = tx; o[2] = td; o[3] = tx; o[4] = td + 2 * !tx; o[5] = td;
        o[6] = (k != 0) + 2 * (L != 0) + 4 * (uc != 0) + 8 * (k != 0) + 16 * (L == 0) + 32 * tq + 64 * !tq +
               128 * tq + 256 * (dd * 0.5 != 0.0) + 512 * tq;
        o[7] = (tx && td) + 2 * tx + 4 * !td;
        wantB[(size_t)i] = (unsigned char)tx;
    }

    const char* modes[] = {"interp", "cp", "ssa", "native", "", "llvm"};
    for (const char* m : modes) {
        setMode(m);
        const std::string name = std::string("boolconv_") + (*m ? m : "auto");
        std::string src = kSrc;
        src.replace(src.find("NAME"), 4, name);
        uint64_t kid = 0;
        if (vgre_register_kernel(name.c_str(), src.c_str(), &kid) != VGRE_SUCCESS) {
            std::printf("FAIL: %s: register\n", name.c_str());
            ++g_fail;
            continue;
        }
        void *dx = nullptr, *dd = nullptr, *dout = nullptr, *dob = nullptr;
        vgre_malloc(&dx, sizeof(float) * n);
        vgre_malloc(&dd, sizeof(double) * n);
        vgre_malloc(&dout, sizeof(int) * 8 * n);
        vgre_malloc(&dob, (size_t)n);
        vgre_memcpy(dx, xs, sizeof(float) * n, VGRE_MEMCPY_HOST_TO_DEVICE);
        vgre_memcpy(dd, ds.data(), sizeof(double) * n, VGRE_MEMCPY_HOST_TO_DEVICE);
        int nn = n;
        void* args[] = {&dx, &dd, &dout, &dob, &nn};
        uint32_t grid[3] = {1, 1, 1}, block[3] = {32, 1, 1};
        const bool ran = vgre_launch_kernel(kid, grid, block, args, 5, 0, 0) == VGRE_SUCCESS;
        vgre_synchronize();
        std::vector<int> got((size_t)8 * n, -7);
        std::vector<unsigned char> gotB((size_t)n, 7);
        vgre_memcpy(got.data(), dout, sizeof(int) * 8 * n, VGRE_MEMCPY_DEVICE_TO_HOST);
        vgre_memcpy(gotB.data(), dob, (size_t)n, VGRE_MEMCPY_DEVICE_TO_HOST);
        int bad = 0;
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < 8; ++j)
                if (got[(size_t)8 * i + j] != want[(size_t)8 * i + j] && bad++ < 4)
                    std::printf("  %s x=%g o[%d]: got %d want %d\n", name.c_str(), (double)xs[i], j,
                                got[(size_t)8 * i + j], want[(size_t)8 * i + j]);
            if (gotB[(size_t)i] != wantB[(size_t)i] && bad++ < 4)
                std::printf("  %s x=%g bool store: got %d want %d\n", name.c_str(), (double)xs[i], gotB[(size_t)i],
                            wantB[(size_t)i]);
        }
        std::printf("%-18s %s, %d mismatches\n", name.c_str(), ran ? "ran" : "LAUNCH FAILED", bad);
        if (!ran || bad) ++g_fail;
        vgre_free(dx);
        vgre_free(dd);
        vgre_free(dout);
        vgre_free(dob);
    }
    setMode(nullptr);
    vgre_shutdown();
    if (g_fail == 0) std::printf("PASS: conversions to bool and floating truth values follow C on every tier\n");
    return g_fail == 0 ? 0 : 1;
}
