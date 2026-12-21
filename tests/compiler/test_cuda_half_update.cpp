// Updates of __half and narrow variables on the tier VGRE_EXEC_BACKEND selects (ctest runs
// it on the compiled, interpreter, SSA and default tiers), against a host reference: every
// assignment, compound assignment, ++ and -- of a __half rounds its float result to half
// (CUDA's `++h` is `h = __hadd(h, 1)`), a float expression stored to __half memory is
// rounded, ++ on char / unsigned char / short wraps and on float rounds, and a float
// converted to char / short saturates to its range on the from-scratch tiers. The Metal tier's run of the same forms
// (test_metal_backend halfconv) exposed that the interpreter stepped a __half's bits and
// never wrapped char / short values, the compiled tier did not narrow after ++/--, the SSA
// tier treated __half values as 16-bit integers, and LLVM builds' Clang prelude declared no
// __half operators (such kernels failed to register).
#undef NDEBUG
#include "vgre/api/vgre_c_api.h"
#include "vgre/xla/half.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using vgre::xla::f16_to_f32;
using vgre::xla::f32_to_f16;

static int g_fail = 0;
#define CHECK(c, m) do { if (!(c)) { std::printf("FAIL: %s (line %d)\n", m, __LINE__); ++g_fail; } } while (0)

static float R(float v) { return f16_to_f32(f32_to_f16(v)); }

// No intrinsics: the SSA tier accepts the kernel's shape, so its run checks that the tier
// declines __half values rather than miscomputing them.
static const char* kHalf = R"(
extern "C" __global__ void hupd(__half* o, const __half* x, int n) {
  __shared__ __half sh[64];
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  __half s = x[2 * i], t = x[2 * i + 1];
  __half c = s;
  c += t; o[10 * i] = c;
  c *= 0.75f; o[10 * i + 1] = c;
  c -= 1; o[10 * i + 2] = c;
  c /= t; o[10 * i + 3] = c;
  ++c; o[10 * i + 4] = c;
  o[10 * i + 5] = c--;
  o[10 * i + 6] = c;
  o[10 * i + 7] = s + t;
  sh[threadIdx.x] = s * t;
  __syncthreads();
  o[10 * i + 8] = sh[threadIdx.x ^ 1] - t;
  __half d = t; d--; --d; d++;
  o[10 * i + 9] = d;
}
)";

static const char* kNarrow = R"(
extern "C" __global__ void nupd(int* o, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  char c = (char)(120 + (i & 15)); c++; ++c;
  unsigned char uc = (unsigned char)(250 + (i & 7)); uc++; uc++;
  short sh = (short)(32760 + (i & 15)); sh++;
  unsigned short us = (unsigned short)(i & 3); us--;
  float f = 16777216.0f + (float)(2 * (i & 3)); f++; ++f;
  o[5 * i] = c; o[5 * i + 1] = uc; o[5 * i + 2] = sh; o[5 * i + 3] = us; o[5 * i + 4] = __float_as_int(f);
}
)";

// An out-of-range float converted to char / short is undefined in C++; VGRE's from-scratch
// tiers saturate it to the type's range (PTX cvt.rzi) so they agree with each other. The
// LLVM tier compiles the kernel as C++, so this is checked only on an explicit tier.
static const char* kSat = R"(
extern "C" __global__ void nsat(int* o, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float big = 250.5f + (float)(i & 15);
  unsigned char sa = big; char sb = -big; short sc = big * 200.0f;
  o[3 * i] = sa; o[3 * i + 1] = sb; o[3 * i + 2] = sc;
}
)";

int main() {
    const char* tier = std::getenv("VGRE_EXEC_BACKEND");
    std::printf("tier: %s\n", tier && *tier ? tier : "(default)");
    CHECK(vgre_init() == VGRE_SUCCESS, "vgre_init");
    const int n = 4096;
    uint32_t grid[3] = {n / 64, 1, 1}, block[3] = {64, 1, 1};

    {   // __half updates
        uint64_t kid = 0;
        CHECK(vgre_register_kernel("hupd", kHalf, &kid) == VGRE_SUCCESS, "register hupd");
        // finite, nonzero halves of every magnitude (sums and products may overflow to inf)
        std::vector<uint16_t> hx(2 * n);
        uint32_t r = 7;
        for (auto& h : hx) {
            do { r = r * 1664525u + 1013904223u; h = (uint16_t)(r >> 16); }
            while ((h & 0x7c00u) == 0x7c00u || (h & 0x7fffu) == 0);
        }
        void *dx = nullptr, *dout = nullptr;
        CHECK(vgre_malloc(&dx, hx.size() * 2) == VGRE_SUCCESS && vgre_malloc(&dout, 10 * n * 2) == VGRE_SUCCESS, "malloc");
        vgre_memcpy(dx, hx.data(), hx.size() * 2, VGRE_MEMCPY_HOST_TO_DEVICE);
        int nn = n;
        void* args[] = {&dout, &dx, &nn};
        CHECK(vgre_launch_kernel(kid, grid, block, args, 3, 0, 0) == VGRE_SUCCESS, "launch hupd");
        vgre_synchronize();
        std::vector<uint16_t> o(10 * n);
        vgre_memcpy(o.data(), dout, o.size() * 2, VGRE_MEMCPY_DEVICE_TO_HOST);
        const char* names[10] = {"c += t", "c *= 0.75f", "c -= 1", "c /= t", "++c", "c-- (old)", "after c--",
                                 "store s + t", "__shared__ s*t - t", "d--, --d, d++"};
        int bad[10] = {0};
        for (int i = 0; i < n; ++i) {
            const float s = f16_to_f32(hx[2 * (size_t)i]), t = f16_to_f32(hx[2 * (size_t)i + 1]);
            const float nb = f16_to_f32(hx[2 * (size_t)(i ^ 1)]), nt = f16_to_f32(hx[2 * (size_t)(i ^ 1) + 1]);
            float w[10];
            float c = R(s + t); w[0] = c;
            c = R(c * 0.75f); w[1] = c;
            c = R(c - 1.0f); w[2] = c;
            c = R(c / t); w[3] = c;
            c = R(c + 1.0f); w[4] = c;
            w[5] = c;
            c = R(c - 1.0f); w[6] = c;
            w[7] = R(s + t);
            w[8] = R(R(nb * nt) - t);
            float d = t;
            d = R(d - 1.0f); d = R(d - 1.0f); d = R(d + 1.0f);
            w[9] = d;
            for (int k = 0; k < 10; ++k) {
                const uint16_t want = f32_to_f16(w[k]), got = o[10 * (size_t)i + (size_t)k];
                const bool nan = (want & 0x7c00u) == 0x7c00u && (want & 0x3ffu) && (got & 0x7c00u) == 0x7c00u && (got & 0x3ffu);
                if (want != got && !nan && bad[k]++ < 2)
                    std::printf("  %s i=%d s=%a t=%a: want 0x%04x got 0x%04x\n", names[k], i, s, t, want, got);
            }
        }
        for (int k = 0; k < 10; ++k) {
            std::printf("  %-20s %d/%d wrong\n", names[k], bad[k], n);
            CHECK(bad[k] == 0, names[k]);
        }
        vgre_free(dx);
        vgre_free(dout);
    }

    {   // narrow ints and float
        uint64_t kid = 0;
        CHECK(vgre_register_kernel("nupd", kNarrow, &kid) == VGRE_SUCCESS, "register nupd");
        void* dout = nullptr;
        CHECK(vgre_malloc(&dout, 5 * n * 4) == VGRE_SUCCESS, "malloc");
        int nn = n;
        void* args[] = {&dout, &nn};
        CHECK(vgre_launch_kernel(kid, grid, block, args, 2, 0, 0) == VGRE_SUCCESS, "launch nupd");
        vgre_synchronize();
        std::vector<int32_t> o(5 * n);
        vgre_memcpy(o.data(), dout, o.size() * 4, VGRE_MEMCPY_DEVICE_TO_HOST);
        int bad = 0;
        for (int i = 0; i < n; ++i) {
            const int32_t c = (int8_t)(uint8_t)(120 + (i & 15) + 2);
            const int32_t uc = (uint8_t)(250 + (i & 7) + 2);
            const int32_t sh = (int16_t)(uint16_t)(32760 + (i & 15) + 1);
            const int32_t us = (uint16_t)((i & 3) - 1);
            float f = 16777216.0f + (float)(2 * (i & 3));
            f = f + 1.0f;
            f = f + 1.0f;
            int32_t fb;
            std::memcpy(&fb, &f, 4);
            const int32_t want[5] = {c, uc, sh, us, fb};
            for (int k = 0; k < 5; ++k)
                if (o[5 * (size_t)i + (size_t)k] != want[k] && bad++ < 4)
                    std::printf("  narrow i=%d field %d: want %d got %d\n", i, k, want[k], o[5 * (size_t)i + (size_t)k]);
        }
        std::printf("  %-20s %d/%d wrong\n", "narrow ++/--", bad, 5 * n);
        CHECK(bad == 0, "narrow ++/-- wrap and float ++ rounds");
        vgre_free(dout);
    }

    const std::string t = tier ? tier : "";
    if (t == "compiled" || t == "interp" || t == "ssa" || t == "native") {   // float -> char / short saturation
        uint64_t kid = 0;
        CHECK(vgre_register_kernel("nsat", kSat, &kid) == VGRE_SUCCESS, "register nsat");
        void* dout = nullptr;
        CHECK(vgre_malloc(&dout, 3 * n * 4) == VGRE_SUCCESS, "malloc");
        int nn = n;
        void* args[] = {&dout, &nn};
        CHECK(vgre_launch_kernel(kid, grid, block, args, 2, 0, 0) == VGRE_SUCCESS, "launch nsat");
        vgre_synchronize();
        std::vector<int32_t> o(3 * n);
        vgre_memcpy(o.data(), dout, o.size() * 4, VGRE_MEMCPY_DEVICE_TO_HOST);
        int bad = 0;
        for (int i = 0; i < n; ++i) {
            const float big = 250.5f + (float)(i & 15);
            const int32_t want[3] = {big >= 255.0f ? 255 : (int32_t)big, -big <= -128.0f ? -128 : (int32_t)-big,
                                     big * 200.0f >= 32767.0f ? 32767 : (int32_t)(big * 200.0f)};
            for (int k = 0; k < 3; ++k)
                if (o[3 * (size_t)i + (size_t)k] != want[k] && bad++ < 4)
                    std::printf("  saturation i=%d field %d: want %d got %d\n", i, k, want[k], o[3 * (size_t)i + (size_t)k]);
        }
        std::printf("  %-20s %d/%d wrong\n", "float saturation", bad, 3 * n);
        CHECK(bad == 0, "float -> char / short saturates");
        vgre_free(dout);
    }

    vgre_shutdown();
    if (g_fail) { std::printf("%d failure(s)\n", g_fail); return 1; }
    std::printf("PASS\n");
    return 0;
}
