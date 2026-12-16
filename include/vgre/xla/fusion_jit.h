#ifndef VGRE_XLA_FUSION_JIT_H
#define VGRE_XLA_FUSION_JIT_H

// Native code for fused HLO regions: a from-scratch, LLVM-free JIT (x86-64 and
// AArch64) that compiles an elementwise group of a fused region into one vectorized
// loop. Every element is computed with the same IEEE operations, in the same order,
// as the evaluator's scalar code (applyUnary / applyBinary in hlo_evaluator.cpp), so
// results are bit-identical: arithmetic, min/max, compares, select, logic, abs/neg,
// sqrt, rsqrt, rounding and VGRE's own exp / tanh / log / logistic / erf run as
// packed SSE / AVX / NEON instructions with values kept in registers; the operations
// whose scalar form is a libm call (pow, sin, erfc, ...) call that very scalar code
// once per vector.
//
// x86-64 (System V and Win64) and AArch64 (Linux, macOS) hosts; elsewhere compile()
// returns nullptr and the evaluator keeps its block program.

#include "vgre/xla/hlo.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace vgre {
namespace xla {

namespace detail {
// The evaluator's scalar elementwise semantics (defined in hlo_evaluator.cpp).
float applyUnary(HloOp op, float a);
float applyBinary(HloOp op, float a, float b);
// VGRE's own exp / tanh / log / erf (the same bits on every host; see hlo_evaluator.cpp).
float vexp(float x);
float vtanh(float x);
float vlog(float x);
float verf(float x);
}  // namespace detail

namespace fusion_jit {

enum class Cmp : uint8_t { EQ, NE, LT, LE, GT, GE };

// One node of an elementwise expression DAG, listed operands-first (the last node
// is the result). An Input reads argument `input` at the element's index, or
// (scalar) its single value at every index.
struct Node {
    bool isInput = false;
    int input = -1;
    bool scalar = false;
    HloOp op = HloOp::Add;   // an elementwise op (isElementwiseFusionOp's math ops)
    Cmp dir = Cmp::EQ;       // Compare
    int operands[3] = {-1, -1, -1};
    int numOperands = 0;
};

struct Target {
    int lanes = 0;         // 8 (AVX on AVX2 hosts), 4 (SSE, NEON), 0: no native code on this host
    bool sse41 = false;    // roundps at 4 lanes (else floor / ceil / nearbyint call the scalar code)
    bool win64 = false;    // the Win64 calling convention (System V otherwise)
    bool neon = false;     // AArch64 NEON code (4 lanes; an AArch64 host's only shape)
};
// What this host runs. On a System V x86-64 host, a Win64-shaped kernel also runs
// (its scalar callbacks are reached through ms_abi thunks): tests use that to
// execute the Windows code shape on every x86-64 CI lane.
Target hostTarget();

class Kernel {
public:
    virtual ~Kernel() = default;
    // out[i] = the expression at element i, for i in [0, n); n must be a multiple of
    // lanes(). Contiguous inputs are read at inputs[k][i], scalar inputs at inputs[k][0].
    // out may alias a contiguous input (each element is read before it is written).
    virtual void run(const float* const* inputs, float* out, int64_t n) const = 0;
    virtual int lanes() const = 0;
    virtual size_t codeBytes() const = 0;
};

// Compile for `target`. nullptr (with `why`) when the expression is outside the
// subset (more than kMaxInputs inputs, register pressure beyond the six volatile
// vector registers, too many shared values) or the host has no code generator.
constexpr int kMaxInputs = 64;
std::shared_ptr<const Kernel> compile(const std::vector<Node>& nodes, int numInputs,
                                      const Target& target, std::string* why = nullptr);
// compile() for hostTarget(), memoized by the expression's structure (a process-wide
// cache, so a region evaluated again — the next call, a While iteration — reuses its code).
std::shared_ptr<const Kernel> compileCached(const std::vector<Node>& nodes, int numInputs);

// Fused regions the evaluator has run through native code in this process (a
// region evaluated again counts again): how tests see that the native path ran.
uint64_t regionsRun();
void noteRegionRun();
// Fused regions evaluated in 2-D tiles (regions that transpose their innermost
// dimension; every host, native code or not).
uint64_t tiledRegionsRun();
void noteTiledRegionRun();

// Byte-exact check of the encoders only this JIT uses (x86-64: roundps, lea, movabs,
// ...; AArch64: every instruction word) against llvm-mc's encodings, on every host.
bool encodingSelfTest(std::string& err);

}  // namespace fusion_jit
}  // namespace xla
}  // namespace vgre

#endif  // VGRE_XLA_FUSION_JIT_H
