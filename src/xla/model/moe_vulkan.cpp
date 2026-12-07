// Routed MoE experts on the Vulkan compute tier (see include/vgre/xla/moe_gpu.h).
//
// Two CUDA-C kernels, lowered to SPIR-V in-tree by the same front-end as every
// other GPU-tier kernel and run through VulkanKernel:
//   vgre_moe_up   — one thread per (slot, hidden unit): the gate and up dot
//                   products over the slot's expert, the activation, and the
//                   optional bf16 rounding of the hidden value;
//   vgre_moe_down — one thread per (slot, output unit): the down projection.
// The activations use the CPU tier's exact formulas (SiLU as x/(1+e^-x), GELU
// as x·sigmoid(2u)); results differ from the CPU only by the order of the dot
// product sums and Vulkan's exp precision.
#include "vgre/xla/moe_gpu.h"

#include "vgre/compiler/frontend/vulkan_kernel.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace vgre {
namespace xla {
namespace moe_gpu {
namespace {

namespace fe = vgre::compiler::frontend;

const char* kSource = R"CUDA(
__device__ float vgre_bf16_round(float v) {
    unsigned int x = __float_as_uint(v);
    if (((x >> 23) & 255u) == 255u && (x & 8388607u) != 0u)      // NaN stays a quiet NaN
        return __uint_as_float((x & ~65535u) | 4194304u);
    x = x + 32767u + ((x >> 16) & 1u);                             // round to nearest even
    return __uint_as_float(x & ~65535u);
}

__global__ void vgre_moe_up(const float* X, const int* eid, const float* Wg, const float* Sg,
                            const float* Wu, const float* Su, float* Hd,
                            int S, int ED, int FE, int act, int bf16h) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= S * FE) return;
    int s = i / FE;
    int f = i - s * FE;
    int e = eid[s];
    int xb = s * ED;
    int wb = e * ED * FE + f;
    float u = 0.0f;
    for (int d = 0; d < ED; ++d) u += X[xb + d] * Wu[wb + d * FE];
    u = u * Su[e * FE + f];
    float h;
    if (act == 2) {
        float r = u > 0.0f ? u : 0.0f;
        h = r * r;
    } else {
        float g = 0.0f;
        for (int d = 0; d < ED; ++d) g += X[xb + d] * Wg[wb + d * FE];
        g = g * Sg[e * FE + f];
        if (act == 1) {
            float u2 = 1.5957691216057308f * (g + 0.044715f * g * g * g);
            h = g / (1.0f + expf(-u2)) * u;
        } else {
            h = g / (1.0f + expf(-g)) * u;
        }
    }
    if (bf16h != 0) h = vgre_bf16_round(h);
    Hd[i] = h;
}

__global__ void vgre_moe_down(const float* Hd, const int* eid, const float* Wd, const float* Sd,
                              float* Y, int S, int ED, int FE) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= S * ED) return;
    int s = i / ED;
    int o = i - s * ED;
    int e = eid[s];
    int hb = s * FE;
    int wb = e * FE * ED + o;
    float y = 0.0f;
    for (int f = 0; f < FE; ++f) y += Hd[hb + f] * Wd[wb + f * ED];
    Y[i] = y * Sd[e * ED + o];
}
)CUDA";

struct Kernels {
    std::unique_ptr<fe::VulkanKernel> up, down;
    std::string err;
};

std::mutex& gpuMutex() { static std::mutex m; return m; }

// Compiled once per process (and only when first asked for).
Kernels& kernels() {
    static Kernels k;
    static std::once_flag once;
    std::call_once(once, [] {
        std::string e1, e2;
        k.up = fe::VulkanKernel::compileSource(kSource, "vgre_moe_up", e1);
        if (k.up) k.down = fe::VulkanKernel::compileSource(kSource, "vgre_moe_down", e2);
        if (!k.up) k.err = e1;
        else if (!k.down) k.err = e2;
    });
    return k;
}

bool available(std::string* desc) {
    if (!fe::VulkanKernel::deviceAvailable(desc)) return false;
    Kernels& k = kernels();
    if (!k.up || !k.down) {
        if (desc) *desc = "the MoE expert kernels did not lower to SPIR-V: " + k.err;
        return false;
    }
    return true;
}

bool run(const Batch& b, std::string* why) {
    if (b.S <= 0) return true;
    Kernels& k = kernels();
    if (!k.up || !k.down) {
        if (why) *why = k.err.empty() ? "no Vulkan device" : k.err;
        return false;
    }
    // 32-bit indexing in the kernels: every flat index must fit.
    const int64_t lim = INT32_MAX;
    if ((int64_t)b.NE * b.ED * b.FE > lim || (int64_t)b.S * b.FE > lim || (int64_t)b.S * b.ED > lim) {
        if (why) *why = "expert batch exceeds 32-bit indexing";
        return false;
    }
    std::vector<float> Hd((size_t)b.S * b.FE);
    std::vector<float> Y((size_t)b.S * b.ED);
    // ReLU² reads no gate weights; give the gate parameters their own one-float
    // allocations so no argument aliases another.
    const float dummyW = 0.0f, dummyS = 0.0f;
    const float* Wg = b.act == kRelu2 ? &dummyW : b.Wg;
    const float* Sg = b.act == kRelu2 ? &dummyS : b.Sg;
    const size_t wEl = (size_t)b.NE * b.ED * b.FE;
    std::vector<std::pair<const void*, size_t>> ranges = {
        {b.X, (size_t)b.S * b.ED * 4}, {b.eid, (size_t)b.S * 4},
        {Wg, b.act == kRelu2 ? 4 : wEl * 4}, {Sg, b.act == kRelu2 ? 4 : (size_t)b.NE * b.FE * 4},
        {b.Wu, wEl * 4}, {b.Su, (size_t)b.NE * b.FE * 4},
        {b.Wd, wEl * 4}, {b.Sd, (size_t)b.NE * b.ED * 4},
        {Hd.data(), Hd.size() * 4}, {Y.data(), Y.size() * 4}};
    auto resolve = [&](const void* p, const void*& base, size_t& bytes) {
        const uintptr_t address = reinterpret_cast<uintptr_t>(p);
        for (const auto& r : ranges) {
            const uintptr_t lo = reinterpret_cast<uintptr_t>(r.first);
            if (address >= lo && address - lo < r.second) {
                base = r.first; bytes = r.second; return true;
            }
        }
        return false;
    };
    const unsigned TB = 128;
    std::lock_guard<std::mutex> lock(gpuMutex());
    {
        const float* X = b.X; const int* eid = b.eid;
        const float* Wu = b.Wu; const float* Su = b.Su;
        float* H = Hd.data();
        int S = b.S, ED = b.ED, FE = b.FE, act = b.act, bf = b.bf16Hidden ? 1 : 0;
        void* args[] = {&X, &eid, &Wg, &Sg, &Wu, &Su, &H, &S, &ED, &FE, &act, &bf};
        const unsigned n = (unsigned)((int64_t)b.S * b.FE);
        if (!k.up->launch(fe::Extent{(n + TB - 1) / TB, 1, 1}, fe::Extent{TB, 1, 1}, args, 12, resolve, why))
            return false;
    }
    {
        const float* H = Hd.data(); const int* eid = b.eid;
        const float* Wd = b.Wd; const float* Sd = b.Sd;
        float* Yp = Y.data();
        int S = b.S, ED = b.ED, FE = b.FE;
        void* args[] = {&H, &eid, &Wd, &Sd, &Yp, &S, &ED, &FE};
        const unsigned n = (unsigned)((int64_t)b.S * b.ED);
        if (!k.down->launch(fe::Extent{(n + TB - 1) / TB, 1, 1}, fe::Extent{TB, 1, 1}, args, 8, resolve, why))
            return false;
    }
    std::copy(Y.begin(), Y.end(), b.Y);
    return true;
}

// Registered before main(): builds that link this file get the GPU expert tier.
[[maybe_unused]] const bool kRegistered = [] {
    Runner r;
    r.available = &available;
    r.run = &run;
    register_runner(r);
    return true;
}();

}  // namespace
}  // namespace moe_gpu
}  // namespace xla
}  // namespace vgre
