// Metal Shading Language (MSL) code generation from VGRE's CUDA-C AST — the Metal
// tier's front half (metal_kernel.h runs the result on an Apple GPU).
//
// CUDA-C and MSL are both C++ dialects, so the kernel is emitted as source text
// statement for statement, with the differences made explicit:
//   * every pointer carries its address space (device / threadgroup / thread),
//     inferred from what it points into; __device__ helpers are instantiated once
//     per combination of pointer-argument spaces, and read the thread's built-in
//     indices from a context argument (MSL has them only on the kernel);
//   * __shared__ variables become threadgroup variables at kernel scope, and
//     `extern __shared__` arrays view the launch's threadgroup memory;
//   * structs (user structs and CUDA vector types) keep the front-end's byte layout
//     through explicit padding, checked by static_assert at compile time;
//   * atomics map to MSL's relaxed atomics (float add / exchange and
//     compare-and-swap through compare-exchange loops on the bits); 64-bit atomics run
//     on the value's two 32-bit words — add/sub/and/or/xor statements as two atomics,
//     every other one under a spin lock (see atomic64Prelude in msl_codegen.cpp);
//   * math functions use MSL's precise (non fast-math) variants.
//   * warp intrinsics (shuffles, votes, ballots, reductions, __syncwarp, __match_*_sync,
//     __activemask) map to SIMD-group functions — Apple GPUs run 32-wide SIMD-groups.
//   * __half and double (Metal has neither as arithmetic types here) are structs of their
//     bits computed on by prelude functions: binary16 through float, binary64 in software
//     with correctly rounded + - * / sqrt fma (dblPrelude in msl_codegen.cpp).
// Anything outside this subset — double transcendentals (exp, sin, pow, ...), recursion,
// printf of a pointer — is rejected with a reason, and the kernel stays on the CPU tiers.
#ifndef VGRE_COMPILER_FRONTEND_MSL_CODEGEN_H
#define VGRE_COMPILER_FRONTEND_MSL_CODEGEN_H

#include "vgre/common/device_printf.h"
#include "vgre/compiler/frontend/ast.h"

#include <cstddef>
#include <string>
#include <vector>

namespace vgre {
namespace compiler {
namespace frontend {

// How the host binds kernel parameter i.
struct MslParam {
    bool pointer = false;   // a buffer: bound at index `buffer`, its byte offset in the argument block
    bool writable = false;  // pointer to non-const memory (copied back after a launch)
    int buffer = -1;        // buffer index (pointers)
    size_t offset = 0;      // byte offset in the argument block: the value (scalars, structs) or
                            // the pointer's byte offset into its buffer (a 64-bit word)
    size_t bytes = 0;       // the value's size (scalars, structs)
    // A texture object (cudaTextureObject_t) passed straight to texture fetches, or a surface
    // object (cudaSurfaceObject_t) to surf2Dread / surf2Dwrite: its handle is the scalar at
    // `offset`; the host binds the texels / elements at buffer `buffer` and fills the
    // descriptor at `descOffset` in the argument block (texture: width, height, depth,
    // element bytes, element type, address mode, filter, flags (bit 0 normalized
    // coordinates, bit 1 sRGB), border colour, layers, max anisotropy, mip levels, a
    // layered mip chain's layer stride, 0, 0, 0; surface: width, height, element bytes,
    // element type).
    bool texture = false, surface = false;
    bool texLod = false;    // texture: sampled at an explicit LOD (a mipmapped one: its mip chain is bound)
    bool texBase = false;   // texture: sampled without a LOD (its base level is bound)
    size_t descOffset = 0;
};

struct MslKernel {
    std::string source;          // MSL translation unit
    std::string entry;           // kernel function name in `source`
    std::vector<MslParam> params;
    size_t argBytes = 0;         // size of the argument block (bound with setBytes)
    int argBuffer = 30;          // buffer index of the argument block
    bool dynamicShared = false;  // uses `extern __shared__` (threadgroup memory index 0)
    bool warp = false;           // uses warp intrinsics: needs 32-wide SIMD-groups
    int lockBuffer = -1;         // buffer index of the 64-bit atomics' lock words (kMslLockWords
                                 // zeroed 32-bit words, shared by every launch), or -1
    // With lock words, the byte offset in the argument block of six 32-bit words: the first
    // block of this dispatch and the launch's grid (the launch runs in several dispatches, see
    // mslNextBatch); else -1.
    int gridOffset = -1;
    // Device printf: buffer index of the record buffer (word 0: the words reserved, word 1:
    // the words available for records, records from word 2; see common::DevicePrintfCall),
    // or -1; the calls, indexed by a record's first word - 1.
    int printfBuffer = -1;
    std::vector<common::DevicePrintfCall> printfs;
};

// The argument block's buffer index; pointer parameters take indices 0, 1, … below it.
constexpr int kMslArgBuffer = 30;
// Lock words for 64-bit atomics: kMslGlobalLocks hashed from device addresses, then
// kMslGroupLocks hashed from the threadgroup (threadgroup memory).
constexpr unsigned kMslGlobalLocks = 4096, kMslGroupLocks = 1024;
constexpr unsigned kMslLockWords = kMslGlobalLocks + kMslGroupLocks;
// Most waits (relaxed loads) of a SIMD-group that failed to take a 64-bit atomic's lock in
// device memory, doubling from 1 after each failed attempt.
constexpr unsigned kMslBackoffCap = 1023;

// A launch with locked 64-bit atomics runs in several command buffers, blocks of the grid at a
// time: blocks may run in any order, the threads that contend for a lock are fewer (a contended
// compare-and-swap loop costs far more than its share with more of them), and none runs into
// the GPU's watchdog. The next box of blocks: at most `budget` of them (at least one), `done`
// blocks in x-major order being behind.
struct MslBatch {
    uint32_t base[3];
    uint32_t size[3];
    uint64_t blocks() const { return (uint64_t)size[0] * size[1] * size[2]; }
};
inline MslBatch mslNextBatch(uint32_t gx, uint32_t gy, uint32_t gz, uint64_t done, uint64_t budget) {
    const uint64_t slice = (uint64_t)gx * gy;
    MslBatch b{{(uint32_t)(done % gx), (uint32_t)(done / gx % gy), (uint32_t)(done / slice)}, {1, 1, 1}};
    if (budget < 1) budget = 1;
    auto least = [](uint64_t a, uint64_t c) { return (uint32_t)(a < c ? a : c); };
    if (b.base[0] == 0 && b.base[1] == 0 && budget >= slice) {
        b.size[0] = gx;
        b.size[1] = gy;
        b.size[2] = least(budget / slice, gz - b.base[2]);
    } else if (b.base[0] == 0 && budget >= gx) {
        b.size[0] = gx;
        b.size[1] = least(budget / gx, gy - b.base[1]);
    } else {
        b.size[0] = least(budget, gx - b.base[0]);
    }
    return b;
}
// Threads of the first command buffer; the next ones are larger or smaller by its time.
constexpr uint64_t kMslFirstBatchThreads = 8192;

bool emitMsl(const Module& m, const Kernel& k, MslKernel& out, std::string& err);

}  // namespace frontend
}  // namespace compiler
}  // namespace vgre

#endif  // VGRE_COMPILER_FRONTEND_MSL_CODEGEN_H
