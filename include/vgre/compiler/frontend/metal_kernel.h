// Metal compute tier: runs CUDA-C kernels on an Apple GPU through Metal directly,
// without MoltenVK. The kernel is translated to Metal Shading Language in-tree
// (msl_codegen.h) and compiled by the system's Metal compiler at load time.
//
// Nothing is linked: Metal.framework and the Objective-C runtime are opened at
// run time and driven through objc_msgSend, so the tier builds on every platform;
// off Apple platforms (or on a Mac without a Metal device) compileSource()
// reports that no device is available and kernels stay on the CPU tiers.
//
// Memory model: each pointer argument must point into an allocation the caller
// can describe (RangeResolver). A launch copies every distinct allocation into a
// shared-storage Metal buffer (pointers into one allocation share it, at their
// byte offsets, so aliasing behaves as on a CUDA device), dispatches, waits, and
// copies back the allocations a non-const pointer refers to — or, for the runtime's
// launches, keeps them in their buffers between launches (residencyActive). If anything prevents
// a faithful GPU run (no device, a block shape or threadgroup memory over the
// pipeline's limits, an unknown pointer, a GPU error) launch() returns false
// WITHOUT touching host memory, and the caller runs the kernel on the CPU.
//
// Math runs with fast math off (IEEE rounding of +, −, ×, conversions; MSL's
// precise transcendental functions), so results are close to — not bit-identical
// with — the CPU tiers'. It is opt-in (VGRE_EXEC_BACKEND=metal).
#ifndef VGRE_COMPILER_FRONTEND_METAL_KERNEL_H
#define VGRE_COMPILER_FRONTEND_METAL_KERNEL_H

#include "vgre/compiler/frontend/compiled_kernel.h"   // Extent

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>

namespace vgre {
namespace compiler {
namespace frontend {

class MetalKernel {
public:
    using RangeResolver = std::function<bool(const void* ptr, const void*& base, size_t& bytes)>;

    // True when a Metal device was found (MTLCreateSystemDefaultDevice). `description`
    // receives the device's name or the reason there is none.
    static bool deviceAvailable(std::string* description = nullptr);

    // Parse `source` and translate kernel `name` (empty: the first __global__) to MSL,
    // without compiling it — on any platform. False + `err` outside the Metal subset.
    static bool translate(const std::string& source, const std::string& name,
                          std::string& msl, std::string& err);

    // Translate and compile with the Metal compiler. nullptr + `err` when there is no
    // device, the kernel is outside the Metal subset or the compiler rejects it.
    static std::unique_ptr<MetalKernel> compileSource(const std::string& source,
                                                      const std::string& name, std::string& err);

    // Per-launch buffers made so far, process-wide, and launches that ran.
    static void stats(uint64_t& buffers, uint64_t& launches);
    // Resident memory: launches given a ResidentFilter keep the allocations it accepts in
    // shared-storage Metal buffers between launches, under CUDA's rule
    // (vgre/core/device_residency.h); VGRE_METAL_RESIDENT=0 turns it off.
    // residencyStats() counts allocation uploads and downloads so far and the allocations
    // held now.
    static bool residencyActive();
    static void residencyStats(uint64_t& uploads, uint64_t& downloads, uint64_t& resident);
    // Zero copy: an allocation's own pages become its Metal buffer (newBufferWithBytesNoCopy
    // over the whole pages that hold it), so neither the launch nor the residency rule ever
    // copies it; VGRE_METAL_NO_COPY=0 turns it off (then the copies above). The count is of
    // allocations given to the GPU in place so far (kept ones once, per-launch ones per launch).
    static bool noCopyActive();
    static uint64_t noCopyAllocations();
    // After a launch on this thread returned false: true when the GPU ran (part of) it with
    // in-place allocations it may have written — host memory no longer holds its inputs, so
    // the caller reports a launch failure rather than running the kernel on another tier.
    static bool lastFailureWroteInPlace();
    using ResidentFilter = std::function<bool(const void* base)>;

    ~MetalKernel();

    // Run on the GPU. True when the kernel ran and host memory holds the results;
    // false (with `why`) when it did not run and nothing was modified.
    // `sharedBytes`: the launch's dynamic shared memory (extern __shared__).
    // `resident` (optional) names the allocations that may stay in Metal buffers between
    // launches (the runtime's own, not managed memory); without it every allocation is
    // copied in and out.
    bool launch(const Extent& grid, const Extent& block, void* const* args, int numArgs,
                size_t sharedBytes, const RangeResolver& resolve, std::string* why = nullptr,
                const ResidentFilter& resident = nullptr);

    int numParams() const;
    const std::string& mslSource() const;

    struct Impl;

private:
    explicit MetalKernel(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

}  // namespace frontend
}  // namespace compiler
}  // namespace vgre

#endif  // VGRE_COMPILER_FRONTEND_METAL_KERNEL_H
