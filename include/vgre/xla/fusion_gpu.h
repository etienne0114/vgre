#ifndef VGRE_XLA_FUSION_GPU_H
#define VGRE_XLA_FUSION_GPU_H

// Fused HLO regions on the Vulkan compute tier. A region whose elementwise nodes all
// share the root's indices (one group of fusion_jit.h's expression DAG), reading
// materialized values at those indices, as scalars, or through a layout map (a GEMM's
// bias broadcast along its rows, a transposed or sliced weight), is written as a
// CUDA-C kernel — one thread per element, the evaluator's scalar operations in the same
// order (hlo_evaluator.cpp detail::), VGRE's own exp / tanh / log / logistic / erf
// spelled out from + − × ÷, compares and bit casts — and lowered to SPIR-V in exact-math
// mode (compiler/frontend/vulkan_kernel.h): IEEE operations never contracted, division
// and sqrt correctly rounded on every device. The results are the CPU's bits. Regions
// using an operation Vulkan does not compute exactly (pow, fmod, erfc, erfinv, sin, cos)
// stay on the CPU.
//
// Which tier runs a region follows VGRE_EXEC_BACKEND as for CUDA kernels: `vulkan`
// runs every eligible region on the GPU; `auto` (any Vulkan device) and the variable
// unset (a hardware GPU only) choose per region and size by measured time
// (core/tier_chooser.h: first evaluation on the CPU, second on the GPU, then the faster,
// re-measuring the other now and then); any other value keeps regions on the CPU.

#include "vgre/xla/fusion_jit.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace vgre {
namespace xla {
namespace fusion_gpu {

// How a non-scalar input is read: at the element's own index (dims empty), or through
// the affine map of a Broadcast / Transpose / Slice / Reverse / DynamicSlice over a
// materialized value — input index = offset + Σ_d coordinate_d(i) · coef[d], the
// coordinates of the element's index i in `dims` (row-major). The offset is passed at
// each run (a DynamicSlice's start is a run-time value).
struct InputMap {
    std::vector<int64_t> dims, coef;
};

// The CUDA-C source of the region kernel `vgre_region(<inputs>, float* out, int n)`:
// input k is `const float* a<k>` (plus `int o<k>`, its offset, when it is mapped) or,
// for a scalar input, `float s<k>`. `maps` (one per input, or null: none mapped). Empty
// (with `why`) when a node's operation is not exact on Vulkan.
std::string kernelSource(const std::vector<fusion_jit::Node>& nodes, int numInputs,
                         const std::vector<InputMap>* maps = nullptr, std::string* why = nullptr);

enum class Mode { Off, Measured, Always };

// A region's GPU kernel and, per size, its CPU-or-GPU choice.
class Region {
public:
    virtual ~Region() = default;
    // Where the next evaluation of `elements` elements should run.
    virtual bool chooseGpu(int64_t elements) = 0;
    // A CPU evaluation of `elements` elements took `ns` (when the choice was the CPU).
    virtual void recordCpu(int64_t elements, double ns) = 0;
    // Run on the GPU: out[i] = the region at element i, i in [0, n). inputs[k] is the
    // whole materialized array of input k (`inputElems[k]` elements; read at index i, or
    // through its map with offset offsets[k]) or, for a scalar input, its one value. out
    // may be one of the inputs read at index i (each element is read before it is
    // written). True when it ran; false (with `why`) when the GPU declined and nothing
    // was written. Records the time for the choice.
    virtual bool run(const float* const* inputs, const int64_t* inputElems, const int64_t* offsets,
                     float* out, int64_t n, std::string* why = nullptr) = 0;
};

// The Vulkan implementation registers itself (src/xla/fusion_gpu.cpp, linked into libvgre
// with the CUDA-C front-end); the lean libvgre_nn has none, and regions stay on the CPU.
struct Provider {
    Mode (*mode)() = nullptr;
    std::shared_ptr<Region> (*regionFor)(const std::vector<fusion_jit::Node>& nodes, int numInputs,
                                         const std::vector<InputMap>& maps) = nullptr;
};
void registerProvider(const Provider& provider);

// From VGRE_EXEC_BACKEND and the Vulkan device (see above); Off without a provider.
Mode mode();
// The region for this expression (cached process-wide by its kernel source; the SPIR-V
// is compiled when the GPU is first chosen). nullptr when mode() is Off, the expression
// is not exact on Vulkan, or there is no provider.
std::shared_ptr<Region> regionFor(const std::vector<fusion_jit::Node>& nodes, int numInputs,
                                  const std::vector<InputMap>& maps);

// Regions evaluated on the GPU in this process (how tests see that the GPU ran; defined
// with the Vulkan implementation).
uint64_t regionsRun();

}  // namespace fusion_gpu
}  // namespace xla
}  // namespace vgre

#endif  // VGRE_XLA_FUSION_GPU_H
