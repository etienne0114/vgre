// Routed mixture-of-experts on a GPU tier: the interface between the model
// (GPT::moeRows, in every build) and a GPU runner (the Vulkan compute tier,
// src/xla/model/moe_vulkan.cpp, only in builds that carry the CUDA-C front-end).
//
// A runner registers itself at static-initialisation time; a build without one
// (the lightweight libvgre_nn) reports the GPU expert backend as unavailable and
// keeps the experts on the CPU.
//
// One call runs S routed rows ("slots"), each through one expert's gated MLP:
//   G = X·Wg, U = X·Wu (each column n scaled by Sg[n] / Su[n] after the sum),
//   H = act(G, U), optionally rounded to bf16,
//   Y = H·Wd (column n scaled by Sd[n]).
// The per-column scales carry the int8 and ternary weight formats (integer codes
// in W, the channel scale in S, exactly how the CPU kernels apply them); fp32 and
// bf16 weights pass a scale of 1. Weights are packed per expert, row-major:
// Wg/Wu [NE, ED, FE], Wd [NE, FE, ED]; scales Sg/Su [NE, FE], Sd [NE, ED].
#ifndef VGRE_XLA_MOE_GPU_H
#define VGRE_XLA_MOE_GPU_H

#include <string>

namespace vgre {
namespace xla {
namespace moe_gpu {

enum Act { kSilu = 0, kGeluTanh = 1, kRelu2 = 2 };

struct Batch {
    int S = 0, ED = 0, FE = 0, NE = 0;
    int act = kSilu;              // Act; kRelu2 reads no gate weights (Wg/Sg unused)
    bool bf16Hidden = false;      // round H to bf16 before the down projection
    const float* X = nullptr;     // [S, ED]
    const int*   eid = nullptr;   // [S], expert of each slot in [0, NE)
    const float* Wg = nullptr;  const float* Sg = nullptr;
    const float* Wu = nullptr;  const float* Su = nullptr;
    const float* Wd = nullptr;  const float* Sd = nullptr;
    float* Y = nullptr;           // [S, ED] output
};

struct Runner {
    // True when a device is present; `desc` names it (or why there is none).
    bool (*available)(std::string* desc) = nullptr;
    // Run one batch. False (with `why`) when it did not run; Y is then untouched.
    bool (*run)(const Batch& b, std::string* why) = nullptr;
};

void register_runner(const Runner& r);
// The registered runner, or nullptr when this build has no GPU expert tier.
const Runner* runner();

}  // namespace moe_gpu
}  // namespace xla
}  // namespace vgre

#endif  // VGRE_XLA_MOE_GPU_H
