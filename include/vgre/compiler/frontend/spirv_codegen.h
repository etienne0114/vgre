// SPIR-V code generator for VGRE's CUDA-C front-end: lowers a kernel's AST to a
// Vulkan GLCompute shader module (SPIR-V 1.3), written word by word in-tree — no
// glslang, no SPIRV-Tools, no Vulkan SDK.
//
// Mapping (the "Vulkan compute tier", see vulkan_kernel.h):
//   * each pointer parameter (float*, int*, unsigned*, double*) → a storage
//     buffer at descriptor set 0, binding = pointer-parameter ordinal, bound to
//     the allocation it points into, plus a push-constant element offset (so
//     pointers into the same allocation share one buffer, as CUDA aliasing needs);
//   * scalar parameters → a push-constant block after a 24-byte launch header
//     (gridDim.xyz, then the blockIdx base of the current dispatch chunk);
//   * threadIdx / blockIdx → LocalInvocationId / WorkgroupId (+ chunk base),
//     blockDim → the compile-time LocalSize, gridDim → the push constants;
//   * fixed-size __shared__ arrays/scalars → Workgroup variables,
//     __syncthreads() → OpControlBarrier, integer atomics → OpAtomic*, float
//     atomics → compare-and-swap on the bits, warp intrinsics → subgroup
//     operations (when SpirvTarget::subgroups);
//   * locals, per-thread arrays, full structured control flow (if / for /
//     while / do-while / break / continue / return, short-circuit && || and ?:),
//     __device__ helpers with scalar parameters → SPIR-V functions, and the
//     float math library → GLSL.std.450.
// Anything outside that subset (pointer arithmetic, structs, 64-bit integers,
// dynamic shared memory, printf, textures, …) is rejected with
// a reason, and the caller keeps the kernel on the CPU execution tiers.
#ifndef VGRE_COMPILER_FRONTEND_SPIRV_CODEGEN_H
#define VGRE_COMPILER_FRONTEND_SPIRV_CODEGEN_H

#include "vgre/compiler/frontend/ast.h"
#include "vgre/compiler/frontend/compiled_kernel.h"   // Extent

#include <cstdint>
#include <string>
#include <vector>

namespace vgre {
namespace compiler {
namespace frontend {

// Push-constant launch header (bytes): gridDim.xyz at 0, blockIdx base at 12, and a word
// that is always 0 at 24 (the launch zero-fills the block): exact-math kernels read their
// float zero literals from it, so a driver cannot see them as constants (see emitSpirv).
constexpr uint32_t kSpirvPcGridOffset = 0;
constexpr uint32_t kSpirvPcBaseOffset = 12;
constexpr uint32_t kSpirvPcZeroOffset = 24;
constexpr uint32_t kSpirvPcUserOffset = 28;

struct SpirvTarget {
    Extent block;            // the launch's block shape → LocalSize
    bool float64 = false;    // the device supports shaderFloat64
    bool int64 = false;      // the device supports shaderInt64
    bool atomic64 = false;   // 64-bit integer atomics on storage buffers (shaderBufferInt64Atomics)
    bool atomic64Shared = false;   // … and on __shared__ memory (shaderSharedInt64Atomics)
    bool subgroups = false;  // warp intrinsics may lower to 32-wide subgroup operations
    // 64-bit integers as pairs of 32-bit words (uvec2: low, high) with every operation in
    // 32-bit arithmetic — on Apple GPUs (MoltenVK: Metal's compiler fails pipelines with
    // 64-bit integer arithmetic inside loops, and then later pipelines too), on devices
    // without shaderInt64, or when forced (VGRE_VULKAN_INT64_EMULATION=1). Same memory
    // layout; 64-bit atomics need native 64-bit integers.
    bool int64Emulated = false;
    // Exact-math mode (automatic GPU selection): accept only kernels whose GPU results are
    // bit-identical to the CPU tiers' — IEEE +, −, × (never contracted into a fused
    // multiply-add), exact conversions and integer operations; decline division, square
    // roots, transcendental and fused functions, float atomics, atomics whose returned
    // value is used (thread order), printf (line order), and non-point texture sampling.
    bool exactMath = false;
    std::string subgroupWhy; // why not, when !subgroups
    // VK_KHR_shader_float_controls: the device keeps fp32 subnormals / ±0, Inf and NaN
    // when a shader asks. Exact-math kernels ask; a device that flushes subnormals
    // cannot run their float arithmetic exactly (they are declined).
    bool floatControls = false, denormPreserve32 = false, signedZeroInfNan32 = false;
    // Exact float arithmetic is possible: subnormals are kept (reported and requested, or
    // measured on the device by a probe kernel). Without it exact-math kernels run no float
    // arithmetic on the GPU.
    bool subnormalsKept = false;
};

struct SpirvParam {
    bool buffer = false;     // pointer parameter → storage buffer
    uint32_t binding = 0;    // buffer: descriptor binding
    uint32_t pcOffset = 0;   // scalar: its byte offset in the push-constant block;
                             // buffer: the byte offset of its element-offset word
    uint32_t bytes = 0;      // scalar: size; buffer: element size
    uint32_t align = 0;      // buffer: required byte alignment of the pointer (0: `bytes`)
    // A texture object (cudaTextureObject_t) the kernel samples: its texels are bound as
    // a read-only storage buffer at `texBinding`, and its descriptor fills the 8 push
    // words at `texPcOffset`: width, height, depth, element size, element type, address
    // mode, filter, flags (bit 0 normalized coordinates), the border colour's bits, layers.
    bool texture = false;
    bool texLod = false;     // texture: sampled with an explicit LOD (mipmapped ones run on the CPU)
    // A surface object (cudaSurfaceObject_t) the kernel reads or writes: its elements are
    // bound at `texBinding` (copied back when `written`) and its descriptor fills 4 push
    // words at `texPcOffset`: width, height, element size, element type.
    bool surface = false;
    uint32_t texBinding = 0;
    uint32_t texPcOffset = 0;
    bool written = false;    // buffer: the kernel may store to it
};

struct SpirvKernel {
    std::vector<uint32_t> words;      // the SPIR-V module
    std::vector<SpirvParam> params;   // one per kernel parameter
    uint32_t numBuffers = 0;
    uint32_t pushConstantBytes = 0;
    bool usesSubgroups = false;       // warp intrinsics → subgroup operations
    uint32_t sharedBytes = 0;         // static __shared__ footprint
    bool usesFloat64 = false;
    // Device printf: calls append records to an extra storage buffer at `printfBinding`
    // (word 0 the word count, then per record its call index and argument words, in the
    // order the device's atomic gave them); the launch formats them on the host.
    struct PrintfCall {
        std::string fmt;
        // per argument: 0 int, 1 unsigned, 2 long long, 3 unsigned long long, 4 float (its
        // bits, widened to double on the host), 6 double, 7 a string literal (index into
        // `literals`, no words)
        std::vector<uint8_t> kinds;
        std::vector<std::string> literals;
    };
    std::vector<PrintfCall> printfs;
    bool exactMath = false;           // compiled in exact-math mode (launch declines inexact textures)
    int printfBinding = -1;
    // 64-bit atomics the device has no 64-bit atomic for (emulated 64-bit integers, or no
    // shaderBuffer/SharedInt64Atomics) run under spin locks: a zeroed buffer of
    // kSpirvLockWords words at `lockBinding` (the launch supplies it).
    int lockBinding = -1;
};

// Locks for 64-bit atomics without device support: one per 64-bit word of global
// memory (hashed by its index), then one per workgroup (hashed) for __shared__ memory.
constexpr uint32_t kSpirvGlobalLocks = 4096, kSpirvGroupLocks = 1024;
constexpr uint32_t kSpirvLockWords = kSpirvGlobalLocks + kSpirvGroupLocks;

// Lower kernel `k` of module `m`. On failure returns false with `err` naming the
// construct the GPU tier does not support.
bool emitSpirv(const Module& m, const Kernel& k, const SpirvTarget& target, SpirvKernel& out,
               std::string& err);

}  // namespace frontend
}  // namespace compiler
}  // namespace vgre

#endif  // VGRE_COMPILER_FRONTEND_SPIRV_CODEGEN_H
