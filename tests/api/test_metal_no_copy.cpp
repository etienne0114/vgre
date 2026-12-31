// Zero copy on the Metal tier (VGRE_EXEC_BACKEND=metal): an allocation's own pages become its
// Metal buffer (newBufferWithBytesNoCopy over the whole pages that hold it), so the host and
// the GPU use the same bytes and nothing is uploaded or downloaded:
//   - a chain of launches gives the right result with no copies either way
//   - host writes between launches (a partial H2D copy, a memset) reach the GPU, and what
//     the GPU wrote is what the host reads, with no hook copying anything
//   - pointers into an allocation at an offset (the allocation's slack in its first page
//     plus the pointer's own offset)
//   - an allocation freed and a new one (possibly at its address) — the old buffer is dropped
// Run twice by ctest: with allocations kept in place between launches (each wrapped once),
// and with VGRE_METAL_RESIDENT=0 (each launch wraps its allocations). Exits 77 (skipped)
// without a Metal device (every platform but Apple's).
#undef NDEBUG
#include "vgre/api/vgre_c_api.h"
#include "vgre/compiler/frontend/metal_kernel.h"
#include "vgre/core/memory_manager.h"
#include "vgre/core/runtime_engine.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

namespace fe = vgre::compiler::frontend;

static int g_fail = 0;
#define CHECK(c, m) do { if (!(c)) { std::printf("FAIL: %s (line %d)\n", m, __LINE__); ++g_fail; } } while (0)

static void setEnv(const char* k, const char* v) {
#if defined(_WIN32)
    _putenv_s(k, v);
#else
    setenv(k, v, 1);
#endif
}

static const char* kSaxpy = R"(
extern "C" __global__ void mnc_saxpy(float a, const float* x, float* y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a * x[i] + y[i];
})";

// 4400 bytes: allocators that round blocks to a 512-byte quantum (macOS's small zone) place
// consecutive ones 4608 bytes apart, so most start inside a page (a 4000-byte one rounds to
// 4096 and every block lands on a page boundary).
static const int N = 1100;
static const size_t kBytes = N * sizeof(float);
static uint64_t g_saxpy = 0;

static bool saxpy(float a, void* x, void* y, int n = N) {
    void* args[] = {&a, &x, &y, &n};
    uint32_t grid[3] = {(uint32_t)(n + 127) / 128, 1, 1}, block[3] = {128, 1, 1};
    return vgre_launch_kernel(g_saxpy, grid, block, args, 4, 0, 0) == VGRE_SUCCESS;
}
static std::vector<float> d2h(void* d) {
    std::vector<float> h(N, -7.0f);
    CHECK(vgre_memcpy(h.data(), d, kBytes, VGRE_MEMCPY_DEVICE_TO_HOST) == VGRE_SUCCESS, "D2H");
    return h;
}
static void h2d(void* d, const std::vector<float>& h) {
    CHECK(vgre_memcpy(d, h.data(), h.size() * sizeof(float), VGRE_MEMCPY_HOST_TO_DEVICE) == VGRE_SUCCESS, "H2D");
}
static bool same(const std::vector<float>& got, const std::vector<float>& want, const char* what) {
    for (int i = 0; i < N; ++i)
        if (got[(size_t)i] != want[(size_t)i]) {
            std::printf("  %s: element %d is %g, expected %g\n", what, i, got[(size_t)i], want[(size_t)i]);
            return false;
        }
    return true;
}

int main() {
    std::string dev;
    if (!fe::MetalKernel::deviceAvailable(&dev)) {
        std::printf("SKIP: no Metal device (%s)\n", dev.c_str());
        return 77;
    }
    if (!fe::MetalKernel::noCopyActive()) {
        std::printf("SKIP: zero copy is off on %s (VGRE_METAL_NO_COPY=0)\n", dev.c_str());
        return 77;
    }
    const bool kept = fe::MetalKernel::residencyActive();
    std::printf("Metal device: %s; allocations %s\n", dev.c_str(),
                kept ? "kept in place between launches" : "wrapped per launch (VGRE_METAL_RESIDENT=0)");
    CHECK(vgre_init() == VGRE_SUCCESS, "init");
    setEnv("VGRE_EXEC_BACKEND", "metal");
    CHECK(vgre_register_kernel("mnc_saxpy", kSaxpy, &g_saxpy) == VGRE_SUCCESS, "register saxpy");
    CHECK(vgre::core::RuntimeEngine::instance().backendKernelTierByName("mnc_saxpy") == 5, "saxpy is on the Metal tier");

    std::vector<float> hx(N), hy(N);
    for (int i = 0; i < N; ++i) { hx[(size_t)i] = 0.25f * (float)(i % 97); hy[(size_t)i] = 3.0f - (float)(i % 13); }
    // y, which the kernels write, starts inside a page, so the launches exercise the offset of an
    // allocation in its first page: an allocation has pages of its own, but external memory is
    // mapped at any offset, and this is how it becomes device memory.
    void *dx = nullptr, *dy = nullptr;
    {
        std::shared_ptr<char> outside(new char[kBytes + 8192], std::default_delete<char[]>());
        char* inside = outside.get();
        while ((uintptr_t)inside % 4096 != 256) ++inside;
        auto& engine = vgre::core::RuntimeEngine::instance();
        CHECK(engine.getMemoryManager().adopt(std::shared_ptr<void>(outside, inside), kBytes, engine.getDeviceId()) ==
                  vgre::VGREResult::SUCCESS, "memory that starts inside a page");
        dy = inside;
    }
    CHECK(vgre_malloc(&dx, kBytes) == VGRE_SUCCESS, "malloc");
    h2d(dx, hx);
    h2d(dy, hy);
    std::vector<float> want = hy;
    auto step = [&](float a, int from = 0) {
        for (int i = from; i < N; ++i) want[(size_t)i] = a * hx[(size_t)(i - from)] + want[(size_t)i];
    };

    // 1. A chain: no uploads, no downloads; x and y given to the GPU in place.
    uint64_t up0, down0, held0, bufs0, launches0;
    fe::MetalKernel::residencyStats(up0, down0, held0);
    fe::MetalKernel::stats(bufs0, launches0);
    const uint64_t nc0 = fe::MetalKernel::noCopyAllocations();
    for (float a : {2.0f, -0.5f, 1.25f}) { CHECK(saxpy(a, dx, dy), "chain launch"); step(a); }
    uint64_t up1, down1, held1, bufs1, launches1;
    fe::MetalKernel::residencyStats(up1, down1, held1);
    fe::MetalKernel::stats(bufs1, launches1);
    const uint64_t nc1 = fe::MetalKernel::noCopyAllocations();
    std::printf("chain of 3 launches: %llu uploads, %llu downloads, %llu allocations given in place, %llu GPU launches\n",
                (unsigned long long)(up1 - up0), (unsigned long long)(down1 - down0),
                (unsigned long long)(nc1 - nc0), (unsigned long long)(launches1 - launches0));
    CHECK(launches1 - launches0 == 3, "the chain ran on the Metal GPU");
    CHECK(up1 == up0 && down1 == down0, "nothing was copied");
    CHECK(nc1 - nc0 == (kept ? 2u : 6u), kept ? "x and y wrapped once" : "x and y wrapped by every launch");
    // per launch, every buffer made is an allocation's own pages (none is a copy)
    CHECK(bufs1 - bufs0 == (kept ? 0u : nc1 - nc0), "no per-launch copies");
    CHECK(same(d2h(dy), want, "chain"), "chain result");

    // 2. Host writes between launches reach the GPU: a partial H2D copy and a memset.
    std::vector<float> part(100, 9.5f);
    CHECK(vgre_memcpy(static_cast<float*>(dy) + 200, part.data(), 100 * sizeof(float), VGRE_MEMCPY_HOST_TO_DEVICE) ==
              VGRE_SUCCESS, "partial H2D");
    for (int i = 200; i < 300; ++i) want[(size_t)i] = 9.5f;
    CHECK(vgre_memset(static_cast<char*>(dy) + 40 * sizeof(float), 0, 10 * sizeof(float)) == VGRE_SUCCESS, "memset");
    for (int i = 40; i < 50; ++i) want[(size_t)i] = 0.0f;
    CHECK(saxpy(0.5f, dx, dy), "launch after host writes"); step(0.5f);
    CHECK(same(d2h(dy), want, "after host writes"), "host writes reach the GPU");

    // 3. Pointers at an offset into the allocations: y[5..] += 3 * x[0..].
    CHECK(saxpy(3.0f, dx, static_cast<float*>(dy) + 5, N - 5), "launch at an offset"); step(3.0f, 5);
    CHECK(same(d2h(dy), want, "offset pointers"), "offset pointers");

    // 4. Freed and allocated again: the new allocation (perhaps at the old address) is used.
    CHECK(vgre_free(dy) == VGRE_SUCCESS, "free");
    void* dy2 = nullptr;
    CHECK(vgre_malloc(&dy2, kBytes) == VGRE_SUCCESS, "malloc again");
    h2d(dy2, hy);
    want = hy;
    CHECK(saxpy(1.0f, dx, dy2), "launch on the new allocation"); step(1.0f);
    CHECK(same(d2h(dy2), want, "new allocation"), "a new allocation after a free");
    uint64_t up2, down2, held2;
    fe::MetalKernel::residencyStats(up2, down2, held2);
    CHECK(up2 == up0 && down2 == down0, "still nothing copied");

    vgre_free(dy2);
    vgre_free(dx);
    if (g_fail) { std::printf("FAIL: %d checks\n", g_fail); return 1; }
    std::printf("PASS: Metal zero copy — the GPU uses device memory in place\n");
    return 0;
}
