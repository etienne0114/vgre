// Vulkan compute tier: runs CUDA-C kernels on a real GPU (any Vulkan 1.1 device:
// NVIDIA, AMD, Intel, Apple via MoltenVK, Arm/Qualcomm, or Mesa's lavapipe on
// the CPU) by lowering them to SPIR-V in-tree (spirv_codegen.h).
//
// Nothing is linked: the Vulkan loader is opened at run time, so a build with
// this tier still runs on machines without Vulkan — compileSource() simply
// reports that no device is available and the kernel stays on the CPU tiers.
//
// Memory model: each pointer argument must point into an allocation the caller
// can describe (RangeResolver — the engine resolves VGRE device allocations).
// A launch uses each distinct allocation in place where the device imports host
// memory; otherwise it copies it into one host-visible GPU buffer (pointers into the
// same allocation share it, at their element offsets, so aliasing behaves as on a
// CUDA device), dispatches, and copies back the allocations the kernel may write —
// or, for the runtime's launches, keeps them resident in device memory (residencyActive). If anything prevents a faithful GPU run (no
// device, a block shape over the device limits, an unknown or misaligned
// pointer, a kernel outside the GPU subset) launch() returns false WITHOUT
// touching host memory, and the caller runs the kernel on the CPU.
//
// Floating-point results follow Vulkan's precision rules (e.g. exp/log/sin are
// not correctly rounded), so this tier is close to — not bit-identical with —
// the CPU tiers. It is opt-in (VGRE_EXEC_BACKEND=vulkan).
#ifndef VGRE_COMPILER_FRONTEND_VULKAN_KERNEL_H
#define VGRE_COMPILER_FRONTEND_VULKAN_KERNEL_H

#include "vgre/compiler/frontend/compiled_kernel.h"   // Extent

#include <cstddef>
#include <functional>
#include <memory>
#include <string>

namespace vgre {
namespace compiler {
namespace frontend {

class VulkanKernel {
public:
    // Maps a pointer to the allocation containing it: base address and size.
    using RangeResolver = std::function<bool(const void* ptr, const void*& base, size_t& bytes)>;

    // True when a Vulkan compute device was found and initialised. `description`
    // receives "<device name> (<type>)" or the reason there is none. The device is
    // chosen discrete > integrated > virtual > CPU; VGRE_VULKAN_DEVICE=<index or
    // name substring> overrides. The Vulkan loader is found on the usual paths
    // (VGRE_VULKAN_LOADER overrides); VGRE_VULKAN_ICD=<driver library> instead
    // drives a Vulkan driver directly through the loader–ICD interface.
    static bool deviceAvailable(std::string* description = nullptr);

    // Parse `source` and check kernel `name` lowers to SPIR-V. nullptr + `err`
    // when there is no device or the kernel is outside the GPU subset.
    static std::unique_ptr<VulkanKernel> compileSource(const std::string& source,
                                                       const std::string& name,
                                                       std::string& err, bool exactMath = false);

    // The selected device is real hardware (a discrete, integrated or virtual GPU — not a
    // CPU implementation such as lavapipe).
    static bool deviceIsHardware();

    // Kernels use host allocations in place (VK_EXT_external_memory_host; off with
    // VGRE_VULKAN_HOST_IMPORT=0) instead of copying them in and out at each launch.
    static bool hostImportAvailable();
    // Whether the device's kernels carry 64-bit integers as 32-bit pairs (Apple GPUs,
    // devices without shaderInt64, VGRE_VULKAN_INT64_EMULATION=1).
    static bool int64Emulated();
    // Buffers of caller memory (pointer arguments, surfaces) and printf records bound so
    // far, process-wide: used in place / copied in and out. Texture texels are snapshots
    // and count as neither.
    static void bufferStats(uint64_t& imported, uint64_t& copied);
    // After a launch on this thread returned false: true when the GPU ran (part of) it on
    // imported host allocations it may have written — host memory no longer holds its
    // inputs, so the caller reports a launch failure rather than running the kernel on
    // another tier.
    static bool lastFailureWroteInPlace();
    // Resident device memory: on a device without host import, launches given a
    // ResidentFilter keep the allocations it accepts in device-local GPU memory between
    // launches, under CUDA's rule (vgre/core/device_residency.h); VGRE_VULKAN_RESIDENT=0
    // turns it off. residencyActive() says whether launches use it; residencyStats()
    // counts allocation uploads and downloads so far and the allocations held now.
    static bool residencyActive();
    static void residencyStats(uint64_t& uploads, uint64_t& downloads, uint64_t& resident);
    using ResidentFilter = std::function<bool(const void* base)>;

    ~VulkanKernel();

    // Run on the GPU. Returns true when the kernel ran and host memory holds the
    // results; false (with `why`) when it did not run and nothing was modified.
    // `resident` (optional) names the allocations that may stay resident on the GPU
    // (the runtime's own, not managed memory); without it every allocation is copied
    // in and out (or used in place), as for callers that read results directly.
    bool launch(const Extent& grid, const Extent& block, void* const* args, int numArgs,
                const RangeResolver& resolve, std::string* why = nullptr,
                const ResidentFilter& resident = nullptr);

    int numParams() const;

    struct Impl;

private:
    friend bool warpLanesLinear(const Extent& block, std::string& why);
    explicit VulkanKernel(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

}  // namespace frontend
}  // namespace compiler
}  // namespace vgre

#endif  // VGRE_COMPILER_FRONTEND_VULKAN_KERNEL_H
