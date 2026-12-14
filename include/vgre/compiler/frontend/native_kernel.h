#ifndef VGRE_COMPILER_FRONTEND_NATIVE_KERNEL_H
#define VGRE_COMPILER_FRONTEND_NATIVE_KERNEL_H

// Native execution tier (the zero-burden "speed" step): a from-scratch, LLVM-free
// machine-code JIT. Unlike the Tier-1 compiled backend (which runs bound closures
// per thread), this emits real host machine code for a kernel and executes it —
// the foundation of the copy-and-patch / SSA backends on the roadmap.
//
// It is a direct x86-64 emitter (Linux, macOS and Windows; System V and Win64
// ABIs) for the elementwise idiom that dominates real compute kernels:
//
//     int i = blockIdx.x*blockDim.x + threadIdx.x;
//     if (i < n) { p[i] = <float expression over q[i], scalars, literals>; ... }
//
// Anything outside that subset — or a non-x86-64 host (AArch64 uses the SSA
// tier's native backend instead) — makes
// compileSource return nullptr, so callers fall back to the compiled/interpreter
// tiers. It shares the parser + AST with the other tiers, so correctness is
// checked by differential tests against them.

#include "vgre/compiler/frontend/ast.h"
#include "vgre/compiler/frontend/compiled_kernel.h"   // Extent

#include <memory>
#include <string>

namespace vgre {
namespace compiler {
namespace frontend {

class NativeKernel {
public:
    virtual ~NativeKernel() = default;

    // Compile the elementwise subset of kernel `name` (first `__global__` if empty)
    // to native code. Returns nullptr (and sets `err`) when the kernel isn't in the
    // supported subset or the host isn't a supported target — callers then fall
    // back to a slower tier.
    static std::unique_ptr<NativeKernel> compileSource(const std::string& source,
                                                       const std::string& name,
                                                       std::string& err);

    // Execute over a 1-D grid/block (grid.x * block.x threads). `args` is
    // CUDA-style: one pointer per kernel parameter, dereferenced to its value.
    virtual bool launch(const Extent& grid, const Extent& block,
                        void* const* args, int numArgs) = 0;

    virtual int numParams() const = 0;

    // Threads run per pass of the generated thread loop: 16 (AVX-512F+DQ hosts), 8 (AVX,
    // on AVX2 hosts) or 4 (SSE) when the body is in the lane-vectorized set (float data, see
    // native_kernel_x64.cpp; one lane per thread, bit-identical to the scalar loop,
    // which still runs the leftover threads), else 1. VGRE_NATIVE_VECTOR=0 keeps
    // every kernel scalar; VGRE_NATIVE_VECTOR=4 keeps to SSE, =8 to AVX.
    virtual int lanes() const = 0;

    // The calling convention generated code uses on this host: "sysv", "win64",
    // or "none" when the host is not x86-64. VGRE_NATIVE_ABI=win64 selects the
    // Win64 shape on System V hosts (for cross-ABI testing).
    static const char* abi();

    // Compares every packed (vector-loop) instruction encoder, at 4, 8 and 16 lanes,
    // byte for byte with llvm-mc's encoding of the intended instruction. True on
    // non-x86-64 hosts (nothing is emitted there).
    static bool vectorEncodingSelfTest(std::string& err);
};

}  // namespace frontend
}  // namespace compiler
}  // namespace vgre

#endif  // VGRE_COMPILER_FRONTEND_NATIVE_KERNEL_H
