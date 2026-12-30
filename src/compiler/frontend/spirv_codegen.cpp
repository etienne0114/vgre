// CUDA-C AST → SPIR-V 1.3 GLCompute module. See spirv_codegen.h for the mapping.
//
// Structure: one pass over the AST writes instructions into per-section word
// vectors (capabilities, entry point, decorations, types/constants/globals,
// functions), deduplicating types and constants, and the sections are joined at
// the end in the order the SPIR-V logical layout requires. Locals live in
// Function-storage variables (declared in the entry block), so no phi nodes are
// needed; drivers promote them to registers. Control flow is emitted directly in
// the structured form Vulkan requires (OpSelectionMerge / OpLoopMerge).
//
// Unsupported constructs throw an internal Reject that emitSpirv() turns into
// an error string — the kernel then stays on the CPU tiers.

#include "vgre/compiler/frontend/spirv_codegen.h"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <unordered_set>
#include <string>
#include <unordered_map>
#include <vector>

namespace vgre {
namespace compiler {
namespace frontend {
namespace {

// ── SPIR-V numbering (SPIR-V 1.3 unified spec, GLSL.std.450 extended set) ──────
enum Op : uint16_t {
    OpExtInstImport = 11, OpExtInst = 12, OpMemoryModel = 14, OpEntryPoint = 15,
    OpExecutionMode = 16, OpCapability = 17, OpTypeVoid = 19, OpTypeBool = 20, OpTypeInt = 21,
    OpTypeFloat = 22, OpTypeVector = 23, OpTypeArray = 28, OpTypeRuntimeArray = 29,
    OpTypeStruct = 30, OpTypePointer = 32, OpTypeFunction = 33, OpConstantTrue = 41,
    OpConstantFalse = 42, OpConstant = 43, OpFunction = 54, OpFunctionParameter = 55,
    OpFunctionEnd = 56, OpFunctionCall = 57, OpVariable = 59, OpLoad = 61, OpStore = 62,
    OpCompositeConstruct = 80, OpAccessChain = 65, OpDecorate = 71, OpMemberDecorate = 72, OpCompositeExtract = 81,
    OpConvertFToU = 109, OpConvertFToS = 110, OpConvertSToF = 111, OpConvertUToF = 112,
    OpUConvert = 113, OpSConvert = 114, OpFConvert = 115, OpBitcast = 124, OpSNegate = 126, OpFNegate = 127, OpIAdd = 128, OpFAdd = 129,
    OpISub = 130, OpFSub = 131, OpIMul = 132, OpFMul = 133, OpUDiv = 134, OpSDiv = 135,
    OpFDiv = 136, OpUMod = 137, OpSRem = 138, OpFRem = 140, OpLogicalNotEqual = 165, OpLogicalOr = 166,
    OpLogicalAnd = 167, OpLogicalNot = 168, OpSelect = 169, OpIEqual = 170, OpINotEqual = 171,
    OpUGreaterThan = 172, OpSGreaterThan = 173, OpUGreaterThanEqual = 174,
    OpSGreaterThanEqual = 175, OpULessThan = 176, OpSLessThan = 177, OpULessThanEqual = 178,
    OpSLessThanEqual = 179, OpFOrdEqual = 180, OpFUnordNotEqual = 183, OpFOrdLessThan = 184,
    OpFOrdGreaterThan = 186, OpFOrdLessThanEqual = 188, OpFOrdGreaterThanEqual = 190,
    OpShiftRightLogical = 194, OpShiftRightArithmetic = 195, OpShiftLeftLogical = 196,
    OpBitwiseOr = 197, OpBitwiseXor = 198, OpBitwiseAnd = 199, OpNot = 200,
    OpControlBarrier = 224, OpMemoryBarrier = 225, OpAtomicLoad = 227, OpAtomicStore = 228, OpAtomicExchange = 229,
    OpAtomicCompareExchange = 230, OpAtomicIAdd = 234, OpAtomicISub = 235, OpAtomicSMin = 236,
    OpAtomicUMin = 237, OpAtomicSMax = 238, OpAtomicUMax = 239, OpAtomicAnd = 240,
    OpAtomicOr = 241, OpAtomicXor = 242, OpLoopMerge = 246, OpSelectionMerge = 247,
    OpArrayLength = 68, OpLabel = 248, OpBranch = 249, OpBranchConditional = 250, OpReturn = 253,
    OpReturnValue = 254, OpUnreachable = 255, OpSwitch = 251,
    OpGroupNonUniformElect = 333, OpGroupNonUniformBallot = 339, OpGroupNonUniformShuffle = 345, OpGroupNonUniformIAdd = 349,
    OpGroupNonUniformSMin = 353, OpGroupNonUniformUMin = 354, OpGroupNonUniformSMax = 356,
    OpGroupNonUniformUMax = 357, OpGroupNonUniformBitwiseAnd = 359, OpGroupNonUniformBitwiseOr = 360,
    OpGroupNonUniformBitwiseXor = 361,
};
enum : uint32_t {
    SC_Input = 1, SC_Workgroup = 4, SC_Function = 7, SC_PushConstant = 9, SC_StorageBuffer = 12,
    Dec_Block = 2, Dec_ArrayStride = 6, Dec_Aliased = 20, Dec_BuiltIn = 11, Dec_Binding = 33,
    Dec_DescriptorSet = 34, Dec_Offset = 35,
    BuiltIn_WorkgroupId = 26, BuiltIn_LocalInvocationId = 27, BuiltIn_SubgroupLocalInvocationId = 41,
    Cap_Shader = 1, Cap_Float64 = 10, Cap_Int64 = 11, Cap_Int64Atomics = 12, Cap_GroupNonUniform = 61, Cap_GroupNonUniformArithmetic = 63,
    Cap_GroupNonUniformBallot = 64, Cap_GroupNonUniformShuffle = 65,
    Scope_Device = 1, Scope_Workgroup = 2, Scope_Subgroup = 3, GroupOp_Reduce = 0,
    Sem_AcqRel = 0x8, Sem_Uniform = 0x40, Sem_Workgroup = 0x100,
};
enum Glsl : uint32_t {
    G_RoundEven = 2, G_Trunc = 3, G_FAbs = 4, G_SAbs = 5, G_Floor = 8, G_Ceil = 9, G_Sin = 13,
    G_Cos = 14, G_Tan = 15, G_Asin = 16, G_Acos = 17, G_Atan = 18, G_Sinh = 19, G_Cosh = 20,
    G_Tanh = 21, G_Atan2 = 25, G_Pow = 26, G_Exp = 27, G_Log = 28, G_Exp2 = 29, G_Log2 = 30,
    G_Sqrt = 31, G_InverseSqrt = 32, G_UMin = 38, G_SMin = 39, G_UMax = 41, G_SMax = 42,
    G_FClamp = 43, G_Fma = 50, G_Ldexp = 53, G_FindUMsb = 75, G_NMin = 79, G_NMax = 80,
};

struct Reject { std::string why; };
[[noreturn]] void reject(const std::string& why) { throw Reject{why}; }

// Value kinds. I32 and U32 share one SPIR-V integer type; the C signedness
// selects the opcode (SDiv vs UDiv, SLessThan vs ULessThan, …).
enum class VK : uint8_t { Void, Bool, I32, U32, F32, F64, I64, U64 };
bool isInt(VK k) { return k == VK::I32 || k == VK::U32 || k == VK::I64 || k == VK::U64; }
bool is64(VK k) { return k == VK::I64 || k == VK::U64 || k == VK::F64; }
bool isSigned(VK k) { return k == VK::I32 || k == VK::I64; }
uint32_t bytesOf(VK k) { return is64(k) ? 8u : 4u; }
// The byte width of an 8/16-bit C scalar type (char, short, __half), else 0: such values
// are held in 32-bit registers and wrapped (or rounded) to their width on every store.
uint32_t narrowBytes(const Type& t) {
    if (t.ptr != 0) return 0;
    if (t.base == Type::Char) return 1;
    if (t.base == Type::Short || t.base == Type::Half) return 2;
    return 0;
}
// The integer kind that holds a float's bits (bits storage, float atomics).
VK bitsKind(VK k) { return k == VK::F64 ? VK::U64 : VK::U32; }
bool isFloat(VK k) { return k == VK::F32 || k == VK::F64; }

struct Val { uint32_t id = 0; VK k = VK::Void; };

// A named storage location.
struct Var {
    // Ptr: a pointer local — a fixed base (buffer or array, `base`) plus an element
    // offset held in the Function variable `var` (SPIR-V's logical addressing has
    // no free pointers, so `p + i` becomes (base, offset)).
    // StructVar: a struct (or CUDA vector type) local / __shared__ scalar, held as an
    // array of 32-bit words (an Array of structs is W·N words).
    enum Kind { Scalar, Array, Buffer, PushScalar, Ptr, StructVar } kind = Scalar;
    uint32_t var = 0;      // OpVariable id
    uint32_t sc = SC_Function;
    VK k = VK::I32;        // value / element kind
    Type ctype;            // declared C type (bool normalisation)
    int param = -1;        // Buffer / PushScalar: kernel parameter index
    uint32_t member = 0;   // PushScalar: member of the push-constant block
    std::shared_ptr<Var> base;   // Ptr: what it points into
    bool bits = false;     // F32 held as its 32-bit pattern (uint storage) — __shared__ floats,
                           // so float atomics can run on them as integer atomics
    uint32_t narrow = 0;   // Buffer of char/short/__half: elements are packed 1/2-byte fields
                           // of the buffer's 32-bit words
};

// A pointer value: an element offset into a buffer or array, and the C type it
// points to (`elem`). Offsets count the base's elements (32-bit words for every
// 4-byte base); a struct element spans SLay::words of them.
struct PtrVal { Var base; Val off; Type elem; };

// A struct as a run of 32-bit words (its size / 4, padding included): member i
// starts at word woff[i]; a 64-bit member (wide) spans two words, an 8/16-bit or
// __half member (nb = 1/2) is a field of its word at byte `byte`.
struct SLay {
    std::string name;
    std::vector<std::string> names;
    std::vector<Type> types;
    std::vector<uint32_t> woff, nb, byte;
    std::vector<bool> wide;
    uint32_t words = 0;
    uint32_t size = 0;      // sizeof
    uint32_t align = 4;     // alignment (the largest member's size)
    bool packed = false;    // size not a multiple of 4 (char2, uchar3, short3, …): only 8/16-bit
                            // members; in a buffer its elements are size bytes apart (byte-
                            // addressed), in private / __shared__ storage each takes `words`
    VK uniform = VK::U32;   // storage kind for a buffer of them: F32 when every member is float
};

// An addressable element: a pointer id + what it holds.
struct LRef {
    uint32_t ptr = 0;
    VK k = VK::I32;
    Type ctype;
    uint32_t sc = SC_Function;
    int bufParam = -1;     // storage buffer → kernel parameter (write tracking)
    uint32_t bufVar = 0;   // storage buffer: its variable and the element index
    uint32_t bufIdx = 0;
    bool bits = false;     // the storage holds the F32 value's bits as a uint (see Var::bits)
    uint32_t narrow = 0;   // a packed 1/2-byte field of the word at `ptr`, at bit `shift`
    uint32_t shift = 0;    //   (a U32 value id)
    uint32_t ptrHi = 0;    // a 64-bit struct member: its low word at `ptr`, high word here
};

// A breakable construct: a loop, or a switch (cont == 0; `continue` passes through it).
struct LoopCtx {
    uint32_t merge = 0, cont = 0;
    bool breakUsed = false, contUsed = false;
    bool wrapper = false;   // predicated emission: the one-pass loop around a guarded statement
    bool escape = false;    // some lanes left it to leave the enclosing guarded statement
};

struct FnState {
    std::vector<uint32_t> head;     // OpFunction + OpFunctionParameter
    std::vector<uint32_t> vars;     // entry-block OpVariables
    std::vector<uint32_t> body;     // everything after them
    uint32_t entryLabel = 0;
    bool open = false;              // the current block has no terminator yet
    bool isKernel = false;
    VK ret = VK::Void;
    Type retType;
    std::vector<std::map<std::string, Var>> scopes;
    std::vector<LoopCtx> loops;
};

// ── Block-uniform control flow ─────────────────────────────────────────────────
// Warp intrinsics on a device without 32-wide subgroups exchange values through
// workgroup memory between workgroup barriers, which is only defined when every
// invocation of the block reaches each barrier together. This conservative analysis
// accepts a kernel only if every warp intrinsic (and every call to a helper that uses
// one) sits in block-uniform control flow: no enclosing condition, loop or switch
// depends on per-thread values, and no thread has left early (a return, or a break /
// continue out of the loop, under a per-thread condition). Uniform values are
// literals, blockIdx / blockDim / gridDim / warpSize, kernel parameters, and locals
// only ever assigned uniform values in uniform control flow; loads are not.
bool isWarpIntrinsicName(const std::string& n) {
    static const std::set<std::string> k = {
        "__shfl_sync", "__shfl_up_sync", "__shfl_down_sync", "__shfl_xor_sync",
        "__shfl", "__shfl_up", "__shfl_down", "__shfl_xor",
        "__ballot_sync", "__any_sync", "__all_sync", "__ballot", "__any", "__all",
        "__activemask", "__syncwarp",
        "__reduce_add_sync", "__reduce_min_sync", "__reduce_max_sync",
        "__reduce_and_sync", "__reduce_or_sync", "__reduce_xor_sync",
        "__match_any_sync", "__match_all_sync"};
    return k.count(n) != 0;
}

class Uniformity {
public:
    explicit Uniformity(const Module& m) : mod_(m) {}

    // Does `k` (or a helper it calls) use a warp intrinsic?
    bool usesWarp(const Kernel& k) { return fnInfo(k).warp; }
    // Empty if every warp intrinsic `k` reaches is in block-uniform control flow; else why not.
    std::string check(const Kernel& k) { return fnInfo(k).why; }

private:
    struct Info { bool warp = false; std::string why; };
    struct Walk {
        std::set<std::string> uniformParams;
        std::map<std::string, bool> nonUniform;    // local scalar → ever non-uniform
        std::set<std::string> locals;              // declared scalar locals
        std::set<const Stmt*> divergent;           // loops / switches some threads leave early
        std::vector<const Stmt*> breakable;        // enclosing loops and switches
        std::vector<const Stmt*> loops;            // enclosing loops (continue targets)
        int order = 0, divergeFrom = -1;           // statements after a divergent return
        bool record = false, changed = false, warp = false;
        std::string why;
    };

    const Module& mod_;
    std::map<std::string, Info> infos_;
    std::set<std::string> busy_;

    const Kernel* findFn(const std::string& n) const {
        for (const auto& kp : mod_.kernels)
            if (kp->name == n && !kp->isGlobal) return kp.get();
        return nullptr;
    }

    const Info& fnInfo(const Kernel& k) {
        auto it = infos_.find(k.name);
        if (it != infos_.end()) return it->second;
        Info info;
        if (busy_.count(k.name)) return infos_[k.name] = info;   // recursion: rejected elsewhere
        busy_.insert(k.name);
        Walk w;
        if (k.isGlobal)                 // a kernel's parameters are the same in every thread
            for (const Param& p : k.params) w.uniformParams.insert(p.name);
        for (int pass = 0; pass < 64; ++pass) {   // to a fixed point (flags only ever turn on)
            w.changed = false;
            w.order = 0;
            w.why.clear();
            w.warp = false;
            walk(k.body, true, w);
            if (!w.changed) break;
        }
        w.record = true;
        w.order = 0;
        w.why.clear();
        w.warp = false;
        walk(k.body, true, w);
        info.warp = w.warp;
        info.why = w.why;
        busy_.erase(k.name);
        return infos_[k.name] = info;
    }

    void markNonUniform(const std::string& n, Walk& w) {
        bool& f = w.nonUniform[n];
        if (!f) { f = true; w.changed = true; }
    }
    void markDivergent(const Stmt* s, Walk& w) {
        if (s && w.divergent.insert(s).second) w.changed = true;
    }
    void fail(const std::string& what, int line, Walk& w) {
        if (w.record && w.why.empty())
            w.why = what + " at line " + std::to_string(line) + " is not in block-uniform control flow";
    }

    bool uniform(const Expr& e, Walk& w) const {
        switch (e.kind) {
            case Expr::IntLit: case Expr::FloatLit: return true;
            case Expr::Ident:
                if (e.str == "warpSize") return true;
                if (w.uniformParams.count(e.str)) return true;
                if (w.locals.count(e.str)) {
                    auto f = w.nonUniform.find(e.str);
                    return f == w.nonUniform.end() || !f->second;
                }
                return false;
            case Expr::Member:
                if (e.args[0]->kind == Expr::Ident) {
                    const std::string& o = e.args[0]->str;
                    if (o == "blockIdx" || o == "blockDim" || o == "gridDim") return true;
                }
                return false;
            case Expr::Unary:
                if (e.str == "&" || e.str == "*" || e.str.find("++") != std::string::npos ||
                    e.str.find("--") != std::string::npos || e.str == "pre++" || e.str == "post++")
                    return false;
                return uniform(*e.args[0], w);
            case Expr::Binary: return uniform(*e.args[0], w) && uniform(*e.args[1], w);
            case Expr::Cast: return uniform(*e.args[0], w);
            case Expr::Ternary:
                return uniform(*e.args[0], w) && uniform(*e.args[1], w) && uniform(*e.args[2], w);
            case Expr::Call: {
                // pure math on uniform arguments; anything else (atomics, warp results,
                // helpers, which may read memory) is per-thread
                if (isWarpIntrinsicName(e.str) || e.str.rfind("atomic", 0) == 0 || findFn(e.str)) return false;
                if (e.str.rfind("__syncthreads", 0) == 0 || e.str == "clock" || e.str == "clock64") return false;
                for (const auto& a : e.args) if (!uniform(*a, w)) return false;
                return true;
            }
            default: return false;
        }
    }

    // Visit an expression evaluated under `flow` (true = block-uniform).
    void expr(const Expr& e, bool flow, Walk& w) {
        switch (e.kind) {
            case Expr::Assign: {
                expr(*e.args[1], flow, w);
                const Expr& l = *e.args[0];
                if (l.kind == Expr::Ident) {
                    const bool u = flow && uniform(*e.args[1], w) && (e.str == "=" || uniform(l, w));
                    if (!u) markNonUniform(l.str, w);
                } else {
                    expr(l, flow, w);
                }
                return;
            }
            case Expr::Unary:
                if ((e.str.find("++") != std::string::npos || e.str.find("--") != std::string::npos) &&
                    e.args[0]->kind == Expr::Ident && !flow)
                    markNonUniform(e.args[0]->str, w);
                expr(*e.args[0], flow, w);
                return;
            case Expr::Binary:
                expr(*e.args[0], flow, w);
                if (e.str == "&&" || e.str == "||") expr(*e.args[1], flow && uniform(*e.args[0], w), w);
                else expr(*e.args[1], flow, w);
                return;
            case Expr::Ternary: {
                expr(*e.args[0], flow, w);
                const bool f = flow && uniform(*e.args[0], w);
                expr(*e.args[1], f, w);
                expr(*e.args[2], f, w);
                return;
            }
            case Expr::Call: {
                for (const auto& a : e.args) expr(*a, flow, w);
                bool warp = isWarpIntrinsicName(e.str);
                if (!warp) {
                    if (const Kernel* h = findFn(e.str)) {
                        const Info& hi = fnInfo(*h);
                        if (hi.warp) {
                            warp = true;
                            if (w.record && w.why.empty() && !hi.why.empty()) w.why = hi.why;
                        }
                    }
                }
                if (warp) {
                    w.warp = true;
                    if (!flow) fail("'" + e.str + "'", e.line, w);
                }
                return;
            }
            default:
                for (const auto& a : e.args) if (a) expr(*a, flow, w);
                return;
        }
    }

    void walk(const std::vector<StmtPtr>& b, bool flow, Walk& w) {
        for (const auto& s : b) stmt(*s, flow, w);
    }

    void stmt(const Stmt& s, bool flowIn, Walk& w) {
        const int my = w.order++;
        const bool flow = flowIn && (w.divergeFrom < 0 || my <= w.divergeFrom);
        switch (s.kind) {
            case Stmt::VarDecl:
                if (s.expr) expr(*s.expr, flow, w);
                if (!s.isShared && s.arraySize == 0 && s.type.ptr == 0 && !s.type.isStruct()) {
                    w.locals.insert(s.name);
                    if (!flow || (s.expr && !uniform(*s.expr, w))) markNonUniform(s.name, w);
                }
                return;
            case Stmt::ExprStmt: if (s.expr) expr(*s.expr, flow, w); return;
            case Stmt::Block: walk(s.body, flow, w); return;
            case Stmt::If: {
                expr(*s.expr, flow, w);
                const bool f = flow && uniform(*s.expr, w);
                walk(s.body, f, w);
                walk(s.elseBody, f, w);
                return;
            }
            case Stmt::For: case Stmt::While: case Stmt::DoWhile: {
                if (s.forInit) stmt(*s.forInit, flow, w);
                const Expr* cond = s.kind == Stmt::For ? s.forCond.get() : s.expr.get();
                const bool f = flow && !w.divergent.count(&s) && (!cond || uniform(*cond, w));
                if (cond) expr(*cond, f, w);
                w.breakable.push_back(&s);
                w.loops.push_back(&s);
                walk(s.body, f, w);
                if (s.forIncr) expr(*s.forIncr, f, w);
                w.loops.pop_back();
                w.breakable.pop_back();
                return;
            }
            case Stmt::Switch: {
                expr(*s.expr, flow, w);
                const bool f = flow && !w.divergent.count(&s) && uniform(*s.expr, w);
                w.breakable.push_back(&s);
                walk(s.body, f, w);
                w.breakable.pop_back();
                return;
            }
            case Stmt::Break:
                if (!flow && !w.breakable.empty()) markDivergent(w.breakable.back(), w);
                return;
            case Stmt::Continue:
                if (!flow && !w.loops.empty()) markDivergent(w.loops.back(), w);
                return;
            case Stmt::Return:
                if (s.expr) expr(*s.expr, flow, w);
                if (!flow) {
                    // every later statement — and every enclosing loop's next iteration — is
                    // reached by only some threads
                    if (w.divergeFrom < 0 || my < w.divergeFrom) { w.divergeFrom = my; w.changed = true; }
                    for (const Stmt* l : w.loops) markDivergent(l, w);
                }
                return;
            default: return;
        }
    }
};

struct HelperFn { uint32_t id = 0; VK ret = VK::Void; Type retType; std::vector<Type> params; };

class Emitter {
public:
    Emitter(const Module& m, const SpirvTarget& t, bool lockAll64 = false) : mod_(m), target_(t), lockAll64_(lockAll64) {}
    // Emulated 64-bit atomics: split into two 32-bit atomics / run under a lock. A kernel
    // with both is generated again with every one under the lock (a split update is not
    // atomic with respect to a locked read-modify-write of the same word).
    bool usedSplit64_ = false, usedLocked64_ = false;

    void run(const Kernel& k, SpirvKernel& out) {
        out_ = &out;
        if (target_.block.x == 0 || target_.block.y == 0 || target_.block.z == 0)
            reject("empty block shape");
        if (!k.tparams.empty()) reject("uninstantiated template kernel");
        out = SpirvKernel{};
        tVoid_ = newId(); emit(globals_, OpTypeVoid, {tVoid_});
        tBool_ = newId(); emit(globals_, OpTypeBool, {tBool_});
        tInt_ = newId(); emit(globals_, OpTypeInt, {tInt_, 32, 0});
        tF32_ = newId(); emit(globals_, OpTypeFloat, {tF32_, 32});
        tUvec3_ = newId(); emit(globals_, OpTypeVector, {tUvec3_, tInt_, 3});
        glsl_ = newId();

        // Parameters: buffers (descriptor bindings) and push-constant scalars.
        out.params.resize(k.params.size());
        std::vector<uint32_t> pcMembers = {tInt_, tInt_, tInt_, tInt_, tInt_, tInt_, tInt_};
        std::vector<uint32_t> pcOffsets = {0, 4, 8, 12, 16, 20, kSpirvPcZeroOffset};
        uint32_t pcBytes = kSpirvPcUserOffset;
        struct PendingPush { std::string name; int param; uint32_t member; VK k; Type t; };
        std::vector<PendingPush> pushes;
        struct StructPush { std::string name; Type t; uint32_t member; };
        std::vector<StructPush> structPushes;   // by-value struct params: one word per member
        const std::set<std::string> texNames = textureParams(k);
        const std::set<std::string> surfNames = surfaceParams(k);
        struct TexPush { std::string name; uint32_t member; uint32_t binding; int param = -1; };
        std::vector<TexPush> texPushes, surfPushes;
        for (size_t i = 0; i < k.params.size(); ++i) {
            const Param& p = k.params[i];
            SpirvParam& sp = out.params[i];
            if (surfNames.count(p.name)) {   // a surface object: handle + descriptor + elements
                if (texNames.count(p.name)) reject("'" + p.name + "' is used as both a texture and a surface");
                if (!(p.type.ptr == 0 && p.type.base == Type::Long))
                    reject("surface '" + p.name + "' must be a cudaSurfaceObject_t parameter");
                pcBytes = (pcBytes + 7) / 8 * 8;
                sp.pcOffset = pcBytes;
                sp.bytes = 8;
                pushes.push_back({p.name, (int)i, (uint32_t)pcMembers.size(), VK::U64, p.type});
                pcMembers.push_back(i64Type());
                pcOffsets.push_back(pcBytes);
                pcBytes += 8;
                sp.surface = true;
                sp.texBinding = out.numBuffers++;
                sp.texPcOffset = pcBytes;
                surfPushes.push_back({p.name, (uint32_t)pcMembers.size(), sp.texBinding, (int)i});
                for (int w = 0; w < 5; ++w) {   // width, height, element bytes, element type, first byte
                    pcMembers.push_back(tInt_);
                    pcOffsets.push_back(pcBytes);
                    pcBytes += 4;
                }
                continue;
            }
            if (texNames.count(p.name)) {   // a sampled texture object: handle + descriptor + texels
                if (!(p.type.ptr == 0 && p.type.base == Type::Long))
                    reject("texture '" + p.name + "' must be a cudaTextureObject_t parameter");
                pcBytes = (pcBytes + 7) / 8 * 8;
                sp.pcOffset = pcBytes;   // the handle (read by the host to find the texture)
                sp.bytes = 8;
                pushes.push_back({p.name, (int)i, (uint32_t)pcMembers.size(), VK::U64, p.type});
                pcMembers.push_back(i64Type());
                pcOffsets.push_back(pcBytes);
                pcBytes += 8;
                sp.texture = true;
                sp.texBinding = out.numBuffers++;
                sp.texPcOffset = pcBytes;
                texPushes.push_back({p.name, (uint32_t)pcMembers.size(), sp.texBinding, (int)i});
                for (int w = 0; w < 1; ++w) {   // the descriptor's word index in the texel buffer
                    pcMembers.push_back(tInt_);
                    pcOffsets.push_back(pcBytes);
                    pcBytes += 4;
                }
                continue;
            }
            if (p.type.ptr == 1) {
                Type pointee = p.type; pointee.ptr = 0;
                const VK ek = isStructType(pointee) ? layout(pointee).uniform : scalarKind(p.type, /*pointee=*/true);
                if (ek == VK::Bool) reject("bool* parameters are not supported on the GPU tier");
                uint32_t nb = narrowBytes(pointee);   // char/short/__half: packed in 32-bit words
                if (isStructType(pointee) && layout(pointee).packed) nb = 1;   // byte-addressed structs
                sp.buffer = true;
                sp.binding = out.numBuffers++;
                sp.bytes = nb ? nb : bytesOf(ek);
                if (isStructType(pointee)) {   // the pointer's alignment: 64-bit members' words must be
                    const SLay& L = layout(pointee);   // even, 16-bit fields must not straddle words
                    if (L.align == 8 || (L.packed && L.align > 1)) sp.align = L.align;
                }
                Var v;
                v.kind = Var::Buffer;
                v.sc = SC_StorageBuffer;
                v.k = ek;
                v.narrow = nb;
                v.ctype = p.type; v.ctype.ptr = 0;
                v.param = (int)i;
                v.var = newId();
                emit(globals_, OpVariable, {pointer(SC_StorageBuffer, bufferStruct(nb ? VK::U32 : ek)), v.var, SC_StorageBuffer});
                emit(annots_, OpDecorate, {v.var, Dec_DescriptorSet, 0});
                emit(annots_, OpDecorate, {v.var, Dec_Binding, sp.binding});
                // Several pointer arguments may share one allocation (CUDA has no
                // restrict by default): the buffers are declared Aliased, and each
                // pointer's element offset into its allocation is a push constant.
                emit(annots_, OpDecorate, {v.var, Dec_Aliased});
                bufBinding_[v.var] = sp.binding;
                sp.pcOffset = pcBytes;
                v.member = (uint32_t)pcMembers.size();
                pcMembers.push_back(tInt_);
                pcOffsets.push_back(pcBytes);
                pcBytes += 4;
                kparams_[p.name] = v;
            } else if (p.type.ptr == 0 && p.type.base == Type::Struct) {
                const SLay& L = layout(p.type);
                pcBytes = (pcBytes + 3) / 4 * 4;
                sp.pcOffset = pcBytes;
                sp.bytes = L.size;   // the struct's bytes, copied as they are (zero-padded to words)
                structPushes.push_back({p.name, p.type, (uint32_t)pcMembers.size()});
                for (uint32_t w = 0; w < L.words; ++w) {   // raw words (members are read through the copy)
                    pcMembers.push_back(tInt_);
                    pcOffsets.push_back(pcBytes);
                    pcBytes += 4;
                }
            } else if (p.type.ptr == 0) {
                const VK sk = scalarKind(p.type, false);
                const uint32_t sz = bytesOf(sk);
                const uint32_t nb = narrowBytes(p.type);   // 1/2 bytes from the host in a 32-bit slot
                pcBytes = (pcBytes + sz - 1) / sz * sz;
                sp.pcOffset = pcBytes;
                sp.bytes = p.type.base == Type::Bool ? 1 : nb ? nb : sz;
                pushes.push_back({p.name, (int)i, (uint32_t)pcMembers.size(), sk, p.type});
                pcMembers.push_back(nb ? tInt_ : typeOf(sk == VK::Bool ? VK::I32 : sk));
                pcOffsets.push_back(pcBytes);
                pcBytes += sz;
            } else {
                reject("pointer-to-pointer parameters are not supported on the GPU tier");
            }
        }
        out.pushConstantBytes = (pcBytes + 7) / 8 * 8;
        const uint32_t pcStruct = newId();
        {
            std::vector<uint32_t> ops = {pcStruct};
            ops.insert(ops.end(), pcMembers.begin(), pcMembers.end());
            emitv(globals_, OpTypeStruct, ops);
            emit(annots_, OpDecorate, {pcStruct, Dec_Block});
            for (uint32_t m = 0; m < pcOffsets.size(); ++m)
                emit(annots_, OpMemberDecorate, {pcStruct, m, Dec_Offset, pcOffsets[m]});
        }
        pcVar_ = newId();
        emit(globals_, OpVariable, {pointer(SC_PushConstant, pcStruct), pcVar_, SC_PushConstant});
        for (const auto& tp : surfPushes) {
            TexParam t;
            t.member = tp.member;
            t.param = tp.param;
            t.var = newId();
            emit(globals_, OpVariable, {pointer(SC_StorageBuffer, bufferStruct(VK::U32)), t.var, SC_StorageBuffer});
            emit(annots_, OpDecorate, {t.var, Dec_DescriptorSet, 0});
            emit(annots_, OpDecorate, {t.var, Dec_Binding, tp.binding});
            emit(annots_, OpDecorate, {t.var, Dec_Aliased});
            surfParams_[tp.name] = t;
        }
        for (const auto& tp : texPushes) {
            TexParam t;
            t.member = tp.member;
            t.param = tp.param;
            t.var = newId();
            emit(globals_, OpVariable, {pointer(SC_StorageBuffer, bufferStruct(VK::U32)), t.var, SC_StorageBuffer});
            emit(annots_, OpDecorate, {t.var, Dec_DescriptorSet, 0});
            emit(annots_, OpDecorate, {t.var, Dec_Binding, tp.binding});
            texParams_[tp.name] = t;
        }
        for (const auto& pp : pushes) {
            Var v;
            v.kind = Var::PushScalar;
            v.sc = SC_PushConstant;
            v.k = pp.k == VK::Bool ? VK::I32 : pp.k;
            v.ctype = pp.t;
            v.param = pp.param;
            v.member = pp.member;
            kparams_[pp.name] = v;
        }

        // Built-in inputs.
        localId_ = newId();
        emit(globals_, OpVariable, {pointer(SC_Input, tUvec3_), localId_, SC_Input});
        emit(annots_, OpDecorate, {localId_, Dec_BuiltIn, BuiltIn_LocalInvocationId});
        groupId_ = newId();
        emit(globals_, OpVariable, {pointer(SC_Input, tUvec3_), groupId_, SC_Input});
        emit(annots_, OpDecorate, {groupId_, Dec_BuiltIn, BuiltIn_WorkgroupId});

        // Warp intrinsics without 32-wide subgroups: exchange through workgroup memory,
        // where the kernel's control flow allows it (see Uniformity).
        if (!target_.subgroups) {
            Uniformity u(mod_);
            // block-uniform: every call exchanges directly; otherwise the kernel is emitted
            // predicated (see pstmt) so that every call is reached by the whole block
            if (u.usesWarp(k)) { emuWhy_ = u.check(k); emu_ = true; pred_ = !emuWhy_.empty(); }
        }

        // The kernel body → the entry point.
        const uint32_t mainId = newId();
        fn_ = FnState{};
        fn_.isKernel = true;
        emit(fn_.head, OpFunction, {tVoid_, mainId, 0, functionType(tVoid_, {})});
        startFunction();
        for (const auto& sp : structPushes) {   // a by-value struct param → a local copy
            const SLay& L = layout(sp.t);
            Var v;
            v.kind = Var::StructVar;
            v.k = VK::U32;
            v.ctype = sp.t;
            v.var = localVar(arrayType(tInt_, L.words));
            SLoc d;
            d.p = {v, {constU(0), VK::I32}, sp.t};
            d.lay = &L;
            for (uint32_t w = 0; w < L.words; ++w) {
                const uint32_t pp = newId();
                body(OpAccessChain, {pointer(SC_PushConstant, tInt_), pp, pcVar_, constU(sp.member + w)});
                const uint32_t id = newId();
                body(OpLoad, {tInt_, id, pp});
                const uint32_t lp = newId();
                body(OpAccessChain, {pointer(SC_Function, tInt_), lp, v.var, constU(w)});
                body(OpStore, {lp, id});
            }
            fn_.scopes.back()[sp.name] = v;
        }
        if (pred_) {
            activeVar_ = localVar(tBool_);
            aliveVar_ = localVar(tBool_);
            body(OpStore, {activeVar_, constBool(true)});
            body(OpStore, {aliveVar_, constBool(true)});
            for (const auto& s : k.body) pstmt(*s);
        } else {
            for (const auto& s : k.body) stmt(*s);
        }
        finishFunction();

        // Assemble.
        std::vector<uint32_t>& w = out.words;
        w = {0x07230203u, 0x00010300u, 0u, 0u /* bound */, 0u};
        emit(w, OpCapability, {Cap_Shader});
        if (usesF64_) emit(w, OpCapability, {Cap_Float64});
        if (tI64_) emit(w, OpCapability, {Cap_Int64});
        const bool preserve = target_.exactMath && target_.floatControls && target_.denormPreserve32;
        if (preserve) {
            emit(w, OpCapability, {4464 /*DenormPreserve*/});
            if (target_.signedZeroInfNan32) emit(w, OpCapability, {4466 /*SignedZeroInfNanPreserve*/});
        }
        if (usesI64Atomics_) emit(w, OpCapability, {Cap_Int64Atomics});
        for (uint32_t cap : subgroupCaps_) emit(w, OpCapability, {cap});
        if (usedLocked64_ && !subgroupCaps_.count(Cap_GroupNonUniform))   // OpGroupNonUniformElect (Vulkan 1.1 core)
            emit(w, OpCapability, {Cap_GroupNonUniform});
        if (preserve) {
            std::vector<uint32_t> ops;
            appendString(ops, "SPV_KHR_float_controls");
            emitv(w, 10 /*OpExtension*/, ops);
        }
        {
            std::vector<uint32_t> ops = {glsl_};
            appendString(ops, "GLSL.std.450");
            emitv(w, OpExtInstImport, ops);
        }
        emit(w, OpMemoryModel, {0 /*Logical*/, 1 /*GLSL450*/});
        {
            std::vector<uint32_t> ops = {5 /*GLCompute*/, mainId};
            appendString(ops, "main");
            ops.push_back(localId_);
            ops.push_back(groupId_);
            if (laneVar_) ops.push_back(laneVar_);
            emitv(w, OpEntryPoint, ops);
        }
        emit(w, OpExecutionMode, {mainId, 17 /*LocalSize*/, target_.block.x, target_.block.y, target_.block.z});
        if (preserve) {   // keep fp32 (and fp64, used for exact division) subnormals; IEEE ±0/Inf/NaN
            emit(w, OpExecutionMode, {mainId, 4459 /*DenormPreserve*/, 32});
            if (target_.signedZeroInfNan32) emit(w, OpExecutionMode, {mainId, 4461 /*SignedZeroInfNanPreserve*/, 32});
        }
        w.insert(w.end(), annots_.begin(), annots_.end());
        w.insert(w.end(), globals_.begin(), globals_.end());
        w.insert(w.end(), functions_.begin(), functions_.end());
        w[3] = nextId_;

        for (size_t i = 0; i < out.params.size(); ++i)
            if (out.params[i].buffer || out.params[i].surface) out.params[i].written = written_.count((int)i) != 0;
        out.sharedBytes = sharedBytes_;
        out.usesFloat64 = usesF64_;
        out.printfBinding = printfBinding_;
        out.lockBinding = lockBinding_;
        out.exactMath = target_.exactMath;
        out.usesSubgroups = !subgroupCaps_.empty();
    }

private:
    const Module& mod_;
    SpirvTarget target_;
    uint32_t nextId_ = 1;
    std::vector<uint32_t> annots_, globals_, functions_;
    uint32_t tVoid_ = 0, tBool_ = 0, tInt_ = 0, tF32_ = 0, tF64_ = 0, tUvec3_ = 0, glsl_ = 0, tI64_ = 0;
    uint32_t pcVar_ = 0, localId_ = 0, groupId_ = 0;
    std::map<std::pair<uint32_t, uint32_t>, uint32_t> ptrTypes_, arrTypes_;
    std::map<VK, uint32_t> bufStructs_;
    std::map<std::string, uint32_t> fnTypes_;
    std::map<std::pair<uint32_t, uint64_t>, uint32_t> consts_;
    std::map<std::string, Var> kparams_;
    std::map<std::string, HelperFn> helpers_;
    std::set<std::string> generating_;
    std::set<int> written_;
    uint32_t sharedBytes_ = 0;
    bool usesF64_ = false;
    std::map<std::string, SLay> lays_;           // struct layouts by name
    std::set<uint32_t> subgroupCaps_;            // GroupNonUniform* capabilities used
    uint32_t laneVar_ = 0, tUvec4_ = 0;          // SubgroupLocalInvocationId; ballot's uvec4
    bool emu_ = false;          // warp intrinsics exchange values through workgroup memory
    bool pred_ = false;         // … from predicated code: warp code in divergent control flow
    uint32_t activeVar_ = 0, aliveVar_ = 0, anyVar_ = 0;
    struct PredLoop { uint32_t brk = 0, cnt = 0; };
    std::vector<PredLoop> predLoops_;
    std::map<const Expr*, Val> preVal_;            // warp calls (and their arguments) already evaluated
    std::map<std::string, int> syncFns_;           // helper → uses warp intrinsics / __syncthreads (2 = visiting)
    std::string emuWhy_;        // why that emulation cannot run this kernel
    uint32_t xch_[2] = {0, 0};  // Workgroup uint[block threads]: one word per thread (two for 64-bit)
    uint32_t tUvec2_ = 0;
    std::map<uint32_t, uint32_t> bufBinding_;   // buffer variable → descriptor binding
    bool usesI64Atomics_ = false;
    struct TexParam { uint32_t var = 0, member = 0; int param = -1; };
    std::map<std::string, TexParam> texParams_, surfParams_;
    SpirvKernel* out_ = nullptr;
    const Expr* discarded_ = nullptr;   // the expression statement being emitted
    std::unordered_set<uint32_t> wideIds_;   // values that are emulated 64-bit integers (uvec2)
    int printfBinding_ = -1;
    uint32_t printfVar_ = 0;
    const bool lockAll64_ = false;
    int lockBinding_ = -1;
    uint32_t lockVar_ = 0;
    std::map<uint64_t, uint32_t> uintAlias_;    // (buffer, 64-bit?) → its integer view
    FnState fn_;

    // ── Words ──────────────────────────────────────────────────────────────────
    uint32_t newId() { return nextId_++; }
    static void emit(std::vector<uint32_t>& s, uint16_t op, std::initializer_list<uint32_t> ops) {
        s.push_back(((uint32_t)(ops.size() + 1) << 16) | op);
        s.insert(s.end(), ops.begin(), ops.end());
    }
    static void emitv(std::vector<uint32_t>& s, uint16_t op, const std::vector<uint32_t>& ops) {
        s.push_back(((uint32_t)(ops.size() + 1) << 16) | op);
        s.insert(s.end(), ops.begin(), ops.end());
    }
    static void appendString(std::vector<uint32_t>& ops, const char* str) {
        const size_t n = std::strlen(str) + 1;   // with the terminating NUL
        for (size_t i = 0; i < n; i += 4) {
            uint32_t word = 0;
            for (size_t b = 0; b < 4 && i + b < n; ++b) word |= (uint32_t)(uint8_t)str[i + b] << (8 * b);
            ops.push_back(word);
        }
    }
    void body(uint16_t op, std::initializer_list<uint32_t> ops) {
        if (tUvec2_ && ops.size() >= 2 && *ops.begin() == tUvec2_) wideIds_.insert(*(ops.begin() + 1));
        emit(fn_.body, op, ops);
    }
    void bodyv(uint16_t op, const std::vector<uint32_t>& ops) {
        if (tUvec2_ && ops.size() >= 2 && ops[0] == tUvec2_) wideIds_.insert(ops[1]);
        emitv(fn_.body, op, ops);
    }

    // ── Types and constants ────────────────────────────────────────────────────
    uint32_t f64Type() {
        if (!target_.float64) reject("double precision needs a device with shaderFloat64");
        if (!tF64_) { tF64_ = newId(); emit(globals_, OpTypeFloat, {tF64_, 64}); }
        usesF64_ = true;
        return tF64_;
    }
    uint32_t i64Type() {
        if (target_.int64Emulated) return uvec2();   // low and high 32-bit words
        if (!target_.int64) reject("64-bit integers need a device with shaderInt64");
        if (!tI64_) { tI64_ = newId(); emit(globals_, OpTypeInt, {tI64_, 64, 0}); }
        return tI64_;
    }
    uint32_t typeOf(VK k) {
        switch (k) {
            case VK::Bool: return tBool_;
            case VK::I32: case VK::U32: return tInt_;
            case VK::I64: case VK::U64: return i64Type();
            case VK::F32: return tF32_;
            case VK::F64: return f64Type();
            case VK::Void: return tVoid_;
        }
        return tInt_;
    }
    uint32_t pointer(uint32_t sc, uint32_t pointee) {
        auto key = std::make_pair(sc, pointee);
        auto it = ptrTypes_.find(key);
        if (it != ptrTypes_.end()) return it->second;
        const uint32_t id = newId();
        emit(globals_, OpTypePointer, {id, sc, pointee});
        ptrTypes_[key] = id;
        return id;
    }
    uint32_t arrayType(uint32_t elem, uint32_t len) {
        auto key = std::make_pair(elem, len);
        auto it = arrTypes_.find(key);
        if (it != arrTypes_.end()) return it->second;
        const uint32_t lenId = constU(len);
        const uint32_t id = newId();
        emit(globals_, OpTypeArray, {id, elem, lenId});
        arrTypes_[key] = id;
        return id;
    }
    uint32_t bufferStruct(VK ek) {
        auto it = bufStructs_.find(ek);
        if (it != bufStructs_.end()) return it->second;
        const uint32_t elem = typeOf(ek);
        const uint32_t rt = newId();
        emit(globals_, OpTypeRuntimeArray, {rt, elem});
        emit(annots_, OpDecorate, {rt, Dec_ArrayStride, bytesOf(ek)});
        const uint32_t st = newId();
        emit(globals_, OpTypeStruct, {st, rt});
        emit(annots_, OpDecorate, {st, Dec_Block});
        emit(annots_, OpMemberDecorate, {st, 0, Dec_Offset, 0});
        bufStructs_[ek] = st;
        return st;
    }
    uint32_t functionType(uint32_t ret, const std::vector<uint32_t>& params) {
        std::string key = std::to_string(ret);
        for (uint32_t p : params) key += "," + std::to_string(p);
        auto it = fnTypes_.find(key);
        if (it != fnTypes_.end()) return it->second;
        const uint32_t id = newId();
        std::vector<uint32_t> ops = {id, ret};
        ops.insert(ops.end(), params.begin(), params.end());
        emitv(globals_, OpTypeFunction, ops);
        fnTypes_[key] = id;
        return id;
    }
    uint32_t constBits(uint32_t type, uint64_t bits, bool wide) {
        auto key = std::make_pair(type, bits);
        auto it = consts_.find(key);
        if (it != consts_.end()) return it->second;
        if (wide && type == tUvec2_ && tUvec2_) {   // an emulated 64-bit integer: two words
            const uint32_t l = constU((uint32_t)bits), h = constU((uint32_t)(bits >> 32));
            const uint32_t id = newId();
            emit(globals_, 44 /*OpConstantComposite*/, {type, id, l, h});
            wideIds_.insert(id);
            consts_[key] = id;
            return id;
        }
        const uint32_t id = newId();
        if (wide) emit(globals_, OpConstant, {type, id, (uint32_t)bits, (uint32_t)(bits >> 32)});
        else emit(globals_, OpConstant, {type, id, (uint32_t)bits});
        consts_[key] = id;
        return id;
    }
    uint32_t constU(uint32_t v) { return constBits(tInt_, v, false); }
    uint32_t constF(float f) { uint32_t b; std::memcpy(&b, &f, 4); return constBits(tF32_, b, false); }
    uint32_t constD(double d) { uint64_t b; std::memcpy(&b, &d, 8); return constBits(f64Type(), b, true); }
    uint32_t constBool(bool v) {
        auto key = std::make_pair(tBool_, (uint64_t)v);
        auto it = consts_.find(key);
        if (it != consts_.end()) return it->second;
        const uint32_t id = newId();
        emit(globals_, v ? OpConstantTrue : OpConstantFalse, {tBool_, id});
        consts_[key] = id;
        return id;
    }
    Val constOf(VK k, double v) {
        switch (k) {
            case VK::F32: return {constF((float)v), k};
            case VK::F64: return {constD(v), k};
            case VK::Bool: return {constBool(v != 0), k};
            case VK::I64: case VK::U64: return {constBits(i64Type(), (uint64_t)(int64_t)v, true), k};
            default: return {constU((uint32_t)(int64_t)v), k};
        }
    }

    // C scalar type → value kind. `pointee`: classifying a pointer's element.
    VK scalarKind(const Type& t, bool pointee) {
        switch (t.base) {
            case Type::Int: case Type::Char: case Type::Short: return t.isUnsigned ? VK::U32 : VK::I32;
            case Type::Half: return VK::F32;   // the value, rounded to half precision on every store
            case Type::Long: i64Type(); return t.isUnsigned ? VK::U64 : VK::I64;
            case Type::Float: return VK::F32;
            case Type::Double: f64Type(); return VK::F64;
            case Type::Bool: return VK::Bool;
            default: break;
        }
        reject(std::string(pointee ? "pointer element type" : "scalar type") +
               " is not supported on the GPU tier");
    }
    // The storage kind of a C object type (bool objects hold 0/1 in an int).
    VK storageKind(const Type& t) {
        const VK k = scalarKind(t, false);
        return k == VK::Bool ? VK::I32 : k;
    }

    // ── Structs and CUDA vector types ─────────────────────────────────────────
    static bool isStructType(const Type& t) { return t.ptr == 0 && t.base == Type::Struct; }
    const SLay& layout(const Type& t) {
        auto it = lays_.find(t.structName);
        if (it != lays_.end()) return it->second;
        const StructDef* d = mod_.findStruct(t.structName);
        if (!d) reject("unknown struct '" + t.structName + "'");
        SLay L;
        L.name = d->name;
        bool allFloat = !d->members.empty();
        for (size_t i = 0; i < d->members.size(); ++i) {
            const StructMember& m = d->members[i];
            const Type& t = m.type;
            const bool scalar = t.ptr == 0 && (t.base == Type::Int || t.base == Type::Float || t.base == Type::Long ||
                                               t.base == Type::Double || narrowBytes(t));
            if (!scalar)
                reject("struct '" + d->name + "': member '" + m.name +
                       "' is not an integer or floating-point scalar (not supported on the GPU tier)");
            const uint32_t nb = narrowBytes(t);
            const bool wide = !nb && is64(scalarKind(t, false));   // rejects 64-bit types the device lacks
            const uint32_t align = nb ? nb : wide ? 8 : 4;
            if (m.offset < 0 || m.offset % (int)align != 0)
                reject("struct '" + d->name + "': member '" + m.name + "' is not naturally aligned");
            L.names.push_back(m.name);
            L.types.push_back(t);
            L.woff.push_back((uint32_t)m.offset / 4);
            L.nb.push_back(nb);
            L.byte.push_back((uint32_t)m.offset % 4);
            L.wide.push_back(wide);
            allFloat = allFloat && t.base == Type::Float;
        }
        if (d->members.empty() || d->size <= 0) reject("struct '" + d->name + "' is empty");
        L.size = (uint32_t)d->size;
        L.align = 1;
        for (size_t i = 0; i < L.types.size(); ++i)
            L.align = std::max(L.align, L.nb[i] ? L.nb[i] : L.wide[i] ? 8u : 4u);
        L.packed = d->size % 4 != 0;
        if (L.packed)
            for (size_t i = 0; i < L.types.size(); ++i)
                if (!L.nb[i]) reject("struct '" + d->name + "' (" + std::to_string(d->size) + " bytes) has a member wider than 16 bits");
        L.words = ((uint32_t)d->size + 3) / 4;
        L.uniform = allFloat ? VK::F32 : VK::U32;
        return lays_.emplace(t.structName, std::move(L)).first->second;
    }
    // How many base elements one `t` spans.
    uint32_t words(const Type& t) { return isStructType(t) ? layout(t).words : 1; }
    // Make `r` (a word of `base`) the C object of type `t` it holds: the same kind,
    // or a float held as the bits of an integer word.
    void adapt(LRef& r, const Var& base, const Type& t) {
        const uint32_t nbT = narrowBytes(t), nbB = narrowBytes(base.ctype);
        if (nbT != nbB || (nbT && (t.base == Type::Half) != (base.ctype.base == Type::Half)))
            reject("a pointer cast between 8/16-bit (or __half) and other data is not supported on the GPU tier");
        const VK k = storageKind(t);
        r.ctype = t;
        if (k == base.k && !base.bits) return;
        const bool intStorage = base.bits || isInt(base.k);
        if (is64(base.k) || is64(k)) {
            if (base.k == k || (isInt(base.k) && isInt(k) && is64(base.k) && is64(k))) { r.k = k; return; }   // long ↔ unsigned long
            reject("a pointer cast between 64-bit and other data is not supported on the GPU tier");
        }
        if (!intStorage && k != VK::F32) reject("an integer view of float memory is not supported on the GPU tier");
        r.k = k;
        r.bits = intStorage && k == VK::F32;
    }

    // ── Functions and blocks ───────────────────────────────────────────────────
    void startFunction() {
        fn_.entryLabel = newId();
        fn_.open = true;
        fn_.scopes.emplace_back();
    }
    void finishFunction() {
        if (fn_.open) {
            if (fn_.ret == VK::Void) body(OpReturn, {});
            else body(OpReturnValue, {constOf(fn_.ret, 0).id});
            fn_.open = false;
        }
        functions_.insert(functions_.end(), fn_.head.begin(), fn_.head.end());
        emit(functions_, OpLabel, {fn_.entryLabel});
        functions_.insert(functions_.end(), fn_.vars.begin(), fn_.vars.end());
        functions_.insert(functions_.end(), fn_.body.begin(), fn_.body.end());
        emit(functions_, OpFunctionEnd, {});
    }
    void label(uint32_t id) { body(OpLabel, {id}); fn_.open = true; }
    void branch(uint32_t target) { body(OpBranch, {target}); fn_.open = false; }
    // An unreachable block (e.g. the merge of an if whose arms both return).
    void deadLabel(uint32_t id) { body(OpLabel, {id}); body(OpUnreachable, {}); fn_.open = false; }
    uint32_t localVar(uint32_t type) {
        const uint32_t id = newId();
        emit(fn_.vars, OpVariable, {pointer(SC_Function, type), id, SC_Function});
        return id;
    }

    // ── Values ─────────────────────────────────────────────────────────────────
    Val load(const LRef& r) {
        if (r.ptrHi) {   // a 64-bit struct member: two 32-bit words, low first
            const uint32_t lo = newId(), hi = newId();
            body(OpLoad, {tInt_, lo, r.ptr});
            body(OpLoad, {tInt_, hi, r.ptrHi});
            return fromWords({{lo, VK::U32}, {hi, VK::U32}}, r.k);
        }
        if (r.narrow) {   // a packed field: shift it down, then widen (or decode the half)
            const uint32_t w = newId();
            body(OpLoad, {tInt_, w, r.ptr});
            const Val f = bin(OpShiftRightLogical, VK::U32, w, r.shift);
            if (r.ctype.base == Type::Half) return halfBitsToF32(bin(OpBitwiseAnd, VK::U32, f.id, constU(0xffff)));
            return wrapNarrow(f, r.narrow, !r.ctype.isUnsigned);
        }
        const uint32_t id = newId();
        if (r.bits) {
            body(OpLoad, {typeOf(bitsKind(r.k)), id, r.ptr});
            return un(OpBitcast, r.k, id);
        }
        body(OpLoad, {typeOf(r.k), id, r.ptr});
        return {id, r.k};
    }
    void store(const LRef& r, Val v) {
        if (r.ptrHi) {
            v = toCType(v, r.ctype, r.k);
            const std::vector<Val> w = toWords(v);
            body(OpStore, {r.ptr, w[0].id});
            body(OpStore, {r.ptrHi, w[1].id});
            if (r.bufParam >= 0) written_.insert(r.bufParam);
            return;
        }
        if (r.narrow && r.sc == SC_Function) {   // private memory: no other thread shares the word
            v = toCType(v, r.ctype, r.k);
            const Val bits = r.ctype.base == Type::Half ? f32ToHalfBits(v)
                                                         : bin(OpBitwiseAnd, VK::U32, conv(v, VK::U32).id,
                                                               constU((1u << (8 * r.narrow)) - 1));
            const Val mask = bin(OpShiftLeftLogical, VK::U32, constU((1u << (8 * r.narrow)) - 1), r.shift);
            const uint32_t w = newId();
            body(OpLoad, {tInt_, w, r.ptr});
            const Val kept = bin(OpBitwiseAnd, VK::U32, w, un(OpNot, VK::U32, mask.id).id);
            const Val nw = bin(OpBitwiseOr, VK::U32, kept.id, bin(OpShiftLeftLogical, VK::U32, bits.id, r.shift).id);
            body(OpStore, {r.ptr, nw.id});
            return;
        }
        if (r.narrow) {
            // Neighbouring fields of the word may belong to other threads: clear and set
            // this field's bits with two atomics, leaving the rest of the word alone.
            v = toCType(v, r.ctype, r.k);
            const Val bits = r.ctype.base == Type::Half ? f32ToHalfBits(v)
                                                         : bin(OpBitwiseAnd, VK::U32, conv(v, VK::U32).id,
                                                               constU((1u << (8 * r.narrow)) - 1));
            const Val mask = bin(OpShiftLeftLogical, VK::U32, constU((1u << (8 * r.narrow)) - 1), r.shift);
            const Val keep = un(OpNot, VK::U32, mask.id);
            const Val put = bin(OpShiftLeftLogical, VK::U32, bits.id, r.shift);
            const uint32_t scope = constU(Scope_Device), sem = constU(0);
            body(OpAtomicAnd, {tInt_, newId(), r.ptr, scope, sem, keep.id});
            body(OpAtomicOr, {tInt_, newId(), r.ptr, scope, sem, put.id});
            if (r.bufParam >= 0) written_.insert(r.bufParam);
            return;
        }
        v = toCType(v, r.ctype, r.k);
        if (r.bits) v = un(OpBitcast, bitsKind(r.k), v.id);
        body(OpStore, {r.ptr, v.id});
        if (r.bufParam >= 0) written_.insert(r.bufParam);
    }
    Val un(uint16_t op, VK k, uint32_t a) {
        if (target_.int64Emulated && (wide(a) || (isInt(k) && is64(k)))) return un64(op, k, a);
        const uint32_t id = newId();
        body(op, {typeOf(k), id, a});
        // exact math: float conversions and negation must not be folded or re-associated
        if (target_.exactMath && (op == OpConvertFToU || op == OpConvertFToS || op == OpConvertSToF ||
                                  op == OpConvertUToF || op == OpFConvert || op == OpFNegate))
            emit(annots_, OpDecorate, {id, 42 /*NoContraction*/});
        return {id, k};
    }
    Val bin(uint16_t op, VK k, uint32_t a, uint32_t b) {
        if (target_.int64Emulated && (wide(a) || (isInt(k) && is64(k)))) return bin64(op, k, a, b);
        if (wide(b)) b = word64(b, 0).id;   // a 32-bit value shifted by a 64-bit amount
        if (target_.exactMath && k == VK::F32 && op == OpFDiv)
            return divExact({a, VK::F32}, {b, VK::F32});
        if (target_.exactMath && isFloat(k) && !target_.subnormalsKept)
            reject("this device flushes float subnormals (not reported kept, and the probe saw them flushed): float arithmetic is not exact (exact-math mode)");
        if (target_.exactMath && isFloat(k) && (op == OpFDiv || op == OpFRem))
            reject("double/half division and the float remainder are not exact on Vulkan (exact-math mode)");
        const uint32_t id = newId();
        body(op, {typeOf(k), id, a, b});
        // exact math: float arithmetic and comparisons are "exact" (NoContraction → NIR's exact
        // flag): never fused, re-associated, or rewritten in a NaN-unsafe way
        if (target_.exactMath && ((isFloat(k) && (op == OpFAdd || op == OpFSub || op == OpFMul)) ||
                                  (op >= OpFOrdEqual && op <= 191 /*OpFUnordGreaterThanEqual*/)))
            emit(annots_, OpDecorate, {id, 42 /*NoContraction*/});
        return {id, k};
    }
    Val ext(uint32_t inst, VK k, std::initializer_list<uint32_t> args) {
        if (target_.exactMath && inst == G_Sqrt && k == VK::F32)
            return sqrtExact({*args.begin(), VK::F32});
        if (target_.int64Emulated && isInt(k) && is64(k)) return ext64(inst, k, args);
        if (target_.exactMath) {   // GLSL.std.450 functions that are exact
            static const std::set<uint32_t> kExact = {G_RoundEven, G_Trunc, G_FAbs, G_SAbs, G_Floor, G_Ceil,
                                                      G_UMin, G_SMin, G_UMax, G_SMax, G_FClamp, G_NMin, G_NMax,
                                                      G_Ldexp, G_FindUMsb};
            if (!kExact.count(inst)) reject("a math function that is not exact on Vulkan (exact-math mode)");
        }
        const uint32_t id = newId();
        std::vector<uint32_t> ops = {typeOf(k), id, glsl_, inst};
        ops.insert(ops.end(), args.begin(), args.end());
        bodyv(OpExtInst, ops);
        return {id, k};
    }

    Val conv(Val v, VK to) {
        if (v.k == to) return v;
        if (v.k == VK::Void || to == VK::Void) reject("a void value is used");
        if (to == VK::Bool) {
            if (isFloat(v.k)) return bin(OpFUnordNotEqual, VK::Bool, v.id, constOf(v.k, 0).id);
            return bin(OpINotEqual, VK::Bool, v.id, constOf(v.k, 0).id);
        }
        if (v.k == VK::Bool) return select(v, constOf(to, 1), constOf(to, 0));
        if (isInt(v.k) && isInt(to)) {
            if (is64(v.k) == is64(to)) return {v.id, to};       // same width: the same SPIR-V type
            if (is64(to)) return un(isSigned(v.k) ? OpSConvert : OpUConvert, to, v.id);   // widen by the source's sign
            return un(OpUConvert, to, v.id);                     // narrow: keep the low 32 bits
        }
        if (target_.exactMath && isInt(v.k) && (to == VK::F32 || to == VK::F64) &&
            v.id == (is64(v.k) ? constBits(i64Type(), 0, true) : constU(0)))
            return opaqueZero(to);   // an integer 0 used as a float (`c ? -1.0f : 0`, `float z = 0`)
        if (isInt(v.k) && is64(v.k)) return int64ToFloat(v, to);
        if (isInt(v.k)) return un(isSigned(v.k) ? OpConvertSToF : OpConvertUToF, to, v.id);
        if (isInt(to) && is64(to) && target_.int64Emulated) return floatTo64(v, to);
        if (isInt(to)) return un(isSigned(to) ? OpConvertFToS : OpConvertFToU, to, v.id);
        // (exact math marks it NoContraction in un(): lavapipe's NIR folded an unmarked
        // f2f64(f2f32(q)) back to q, breaking exact division)
        return un(OpFConvert, to, v.id);                          // F32 <-> F64
    }
    Val truth(Val v) { return conv(v, VK::Bool); }
    // Exact math: +0.0 read from the launch header's zero word, not a constant. Mesa's
    // shader compiler (Intel ANV, lavapipe) matches a float select between -1.0 and ±0.0
    // (or 1.0 and -0.0) by value and rewrites it to ±(float)c, which is -0 where +0 is due
    // (and +0 where -0 is), signed-zero-preserving execution mode or not; the constants
    // reach the select through ?:, if / else and variables alike. A zero the driver
    // cannot see is never part of such a select.
    Val opaqueZero(VK k) {
        const uint32_t p = newId();
        body(OpAccessChain, {pointer(SC_PushConstant, tInt_), p, pcVar_, constU(kSpirvPcZeroOffset / 4)});
        const uint32_t w = newId();
        body(OpLoad, {tInt_, w, p});
        const Val z = un(OpBitcast, VK::F32, w);
        return k == VK::F64 ? un(OpFConvert, VK::F64, z.id) : z;
    }
    // A 64-bit integer to float or double, rounded to nearest even as C (and the CPU
    // tiers) do. Drivers may lower OpConvert[SU]ToF on 64-bit integers by converting
    // the two halves and adding them, which rounds twice (Mesa does); here the
    // value's top mantissa bits are rounded in integer arithmetic and then scaled by
    // a power of two, both exact.
    Val int64ToFloat(Val v, VK to) {
        const bool sgn = isSigned(v.k);
        const uint32_t mant = to == VK::F64 ? 53 : 24;
        Val a{v.id, VK::U64};
        Val neg{};
        if (sgn) {
            neg = bin(OpSLessThan, VK::Bool, v.id, constOf(VK::I64, 0).id);
            a = select(neg, bin(OpISub, VK::U64, constOf(VK::U64, 0).id, v.id), a);   // |v| (2^63 for INT64_MIN)
        }
        const Val lo = un(OpUConvert, VK::U32, a.id);
        const Val hi = un(OpUConvert, VK::U32, bin(OpShiftRightLogical, VK::U64, a.id, constU(32)).id);
        const Val hasHi = bin(OpINotEqual, VK::Bool, hi.id, constU(0));
        const Val msb = select(hasHi, bin(OpIAdd, VK::I32, ext(G_FindUMsb, VK::I32, {hi.id}).id, constU(32)),
                               ext(G_FindUMsb, VK::I32, {lo.id}));   // -1 for 0
        // a value < 2^mant converts exactly as its two halves: hi · 2^32 + lo
        auto exact = [&](Val x) {
            const Val xl = un(OpUConvert, VK::U32, x.id);
            const Val xh = un(OpUConvert, VK::U32, bin(OpShiftRightLogical, VK::U64, x.id, constU(32)).id);
            const Val fl = un(OpConvertUToF, to, xl.id), fh = un(OpConvertUToF, to, xh.id);
            return bin(OpFAdd, to, ext(G_Ldexp, to, {fh.id, constU(32)}).id, fl.id);
        };
        // otherwise keep `mant` bits: m = a >> sh, rounded to nearest even on the rest
        const Val sh = ext(G_SMax, VK::I32, {bin(OpISub, VK::I32, msb.id, constU(mant - 1)).id, constU(1)});
        const Val sh64 = un(OpSConvert, VK::U64, sh.id);
        const Val m = bin(OpShiftRightLogical, VK::U64, a.id, sh.id);
        const Val one = constOf(VK::U64, 1);
        const Val rem = bin(OpBitwiseAnd, VK::U64, a.id,
                            bin(OpISub, VK::U64, bin(OpShiftLeftLogical, VK::U64, one.id, sh64.id).id, one.id).id);
        const Val half = bin(OpShiftLeftLogical, VK::U64, one.id, bin(OpISub, VK::U64, sh64.id, one.id).id);
        const Val odd = bin(OpINotEqual, VK::Bool, bin(OpBitwiseAnd, VK::U64, m.id, one.id).id, constOf(VK::U64, 0).id);
        const Val up = bin(OpLogicalOr, VK::Bool, bin(OpUGreaterThan, VK::Bool, rem.id, half.id).id,
                           bin(OpLogicalAnd, VK::Bool, bin(OpIEqual, VK::Bool, rem.id, half.id).id, odd.id).id);
        const Val mr = bin(OpIAdd, VK::U64, m.id, select(up, one, constOf(VK::U64, 0)).id);   // ≤ 2^mant: exact
        const Val rounded = ext(G_Ldexp, to, {exact(mr).id, sh.id});
        const Val small = bin(OpSLessThan, VK::Bool, msb.id, constU(mant));
        Val r = select(small, exact(a), rounded);
        if (sgn) r = select(neg, un(OpFNegate, to, r.id), r);
        return r;
    }
    // ── 64-bit integers as 32-bit pairs (SpirvTarget::int64Emulated) ──────────
    // A value is a uvec2 (low word, high word) — the bytes of a 64-bit integer, so buffers,
    // push constants and shared memory keep their layout. Bitwise operations and loads /
    // stores run on the vector; everything else is lowered here to 32-bit arithmetic.
    bool wide(uint32_t id) const { return target_.int64Emulated && wideIds_.count(id) != 0; }
    Val word64(uint32_t v, uint32_t c) {
        const uint32_t id = newId();
        body(OpCompositeExtract, {tInt_, id, v, c});
        return {id, VK::U32};
    }
    Val pack64(Val lo, Val hi, VK k) {
        const uint32_t id = newId();
        body(OpCompositeConstruct, {uvec2(), id, lo.id, hi.id});
        return {id, k};
    }
    Val u32op(uint16_t op, Val a, Val b) { return bin(op, VK::U32, a.id, b.id); }
    Val u32c(uint32_t v) { return {constU(v), VK::U32}; }
    Val boolTo32(Val c) { return select(c, u32c(1), u32c(0)); }
    Val add64(Val a, Val b, VK k) {
        const Val al = word64(a.id, 0), bl = word64(b.id, 0);
        const Val lo = u32op(OpIAdd, al, bl);
        const Val carry = boolTo32(bin(OpULessThan, VK::Bool, lo.id, al.id));
        const Val hi = u32op(OpIAdd, u32op(OpIAdd, word64(a.id, 1), word64(b.id, 1)), carry);
        return pack64(lo, hi, k);
    }
    Val sub64(Val a, Val b, VK k) {
        const Val al = word64(a.id, 0), bl = word64(b.id, 0);
        const Val borrow = boolTo32(bin(OpULessThan, VK::Bool, al.id, bl.id));
        const Val hi = u32op(OpISub, u32op(OpISub, word64(a.id, 1), word64(b.id, 1)), borrow);
        return pack64(u32op(OpISub, al, bl), hi, k);
    }
    // The high 32 bits of a 32 × 32-bit product, from 16-bit halves.
    Val mulHi32(Val a, Val b) {
        const Val m16 = u32c(0xffffu), s16 = u32c(16);
        const Val a0 = u32op(OpBitwiseAnd, a, m16), a1 = u32op(OpShiftRightLogical, a, s16);
        const Val b0 = u32op(OpBitwiseAnd, b, m16), b1 = u32op(OpShiftRightLogical, b, s16);
        const Val p00 = u32op(OpIMul, a0, b0), p01 = u32op(OpIMul, a0, b1);
        const Val p10 = u32op(OpIMul, a1, b0), p11 = u32op(OpIMul, a1, b1);
        const Val mid = u32op(OpIAdd, u32op(OpIAdd, u32op(OpShiftRightLogical, p00, s16), u32op(OpBitwiseAnd, p01, m16)),
                              u32op(OpBitwiseAnd, p10, m16));
        return u32op(OpIAdd, u32op(OpIAdd, p11, u32op(OpShiftRightLogical, p01, s16)),
                     u32op(OpIAdd, u32op(OpShiftRightLogical, p10, s16), u32op(OpShiftRightLogical, mid, s16)));
    }
    Val mul64(Val a, Val b, VK k) {
        const Val al = word64(a.id, 0), ah = word64(a.id, 1), bl = word64(b.id, 0), bh = word64(b.id, 1);
        const Val hi = u32op(OpIAdd, mulHi32(al, bl), u32op(OpIAdd, u32op(OpIMul, al, bh), u32op(OpIMul, ah, bl)));
        return pack64(u32op(OpIMul, al, bl), hi, k);
    }
    // Shifts by s (taken modulo 64, as x86 does); no 32-bit shift by 32 or more is emitted.
    Val shift64(uint16_t op, Val v, Val s, VK k) {
        s = u32op(OpBitwiseAnd, s, u32c(63));
        const Val t = u32op(OpBitwiseAnd, s, u32c(31));
        const Val big = bin(OpUGreaterThanEqual, VK::Bool, s.id, constU(32));
        const Val zeroT = bin(OpIEqual, VK::Bool, t.id, constU(0));
        const Val back = u32op(OpBitwiseAnd, u32op(OpISub, u32c(32), t), u32c(31));   // 32 − t (unused when t = 0)
        const Val lo = word64(v.id, 0), hi = word64(v.id, 1);
        Val nlo, nhi;
        if (op == OpShiftLeftLogical) {
            const Val spill = select(zeroT, u32c(0), u32op(OpShiftRightLogical, lo, back));
            nlo = select(big, u32c(0), u32op(OpShiftLeftLogical, lo, t));
            nhi = select(big, u32op(OpShiftLeftLogical, lo, t), u32op(OpBitwiseOr, u32op(OpShiftLeftLogical, hi, t), spill));
        } else {
            const bool arith = op == OpShiftRightArithmetic;
            const uint16_t sr = arith ? OpShiftRightArithmetic : OpShiftRightLogical;
            const Val spill = select(zeroT, u32c(0), u32op(OpShiftLeftLogical, hi, back));
            const Val fill = arith ? u32op(OpShiftRightArithmetic, hi, u32c(31)) : u32c(0);
            nhi = select(big, fill, u32op(sr, hi, t));
            nlo = select(big, u32op(sr, hi, t), u32op(OpBitwiseOr, u32op(OpShiftRightLogical, lo, t), spill));
        }
        return pack64(nlo, nhi, k);
    }
    Val eq64(Val a, Val b) {
        return bin(OpLogicalAnd, VK::Bool, bin(OpIEqual, VK::Bool, word64(a.id, 0).id, word64(b.id, 0).id).id,
                   bin(OpIEqual, VK::Bool, word64(a.id, 1).id, word64(b.id, 1).id).id);
    }
    Val lt64(Val a, Val b, bool sgn) {   // a < b
        const Val ah = word64(a.id, 1), bh = word64(b.id, 1);
        const Val hiLt = bin(sgn ? OpSLessThan : OpULessThan, VK::Bool, ah.id, bh.id);
        const Val hiEq = bin(OpIEqual, VK::Bool, ah.id, bh.id);
        const Val loLt = bin(OpULessThan, VK::Bool, word64(a.id, 0).id, word64(b.id, 0).id);
        return bin(OpLogicalOr, VK::Bool, hiLt.id, bin(OpLogicalAnd, VK::Bool, hiEq.id, loLt.id).id);
    }
    Val not1(Val c) { return un(OpLogicalNot, VK::Bool, c.id); }
    Val neg64(Val v) { return sub64(constOf(v.k, 0), v, v.k); }
    // Unsigned 64-bit division: 64 steps of shift-and-subtract in a loop (a divisor of 0
    // gives all-ones and the dividend, as no hardware traps here).
    void udivmod64(Val n, Val d, Val& q, Val& r) {
        const uint32_t nVar = localVar(uvec2()), qVar = localVar(uvec2()), rVar = localVar(uvec2()), iVar = localVar(tInt_);
        const Val zero = constOf(VK::U64, 0);
        body(OpStore, {nVar, n.id});
        body(OpStore, {qVar, zero.id});
        body(OpStore, {rVar, zero.id});
        body(OpStore, {iVar, constU(0)});
        const uint32_t header = newId(), condL = newId(), bodyL = newId(), cont = newId(), merge = newId();
        branch(header);
        label(header);
        body(OpLoopMerge, {merge, cont, 0});
        branch(condL);
        label(condL);
        const uint32_t i = newId();
        body(OpLoad, {tInt_, i, iVar});
        body(OpBranchConditional, {bin(OpULessThan, VK::Bool, i, constU(64)).id, bodyL, merge});
        label(bodyL);
        {
            auto load = [&](uint32_t var) { const uint32_t id = newId(); body(OpLoad, {uvec2(), id, var}); return Val{id, VK::U64}; };
            const Val nv = load(nVar), qv = load(qVar), rv0 = load(rVar);
            const Val one = u32c(1);
            // r < 2^63 before each shift: it is a prefix of n shorter than 64 bits, or what
            // is left after subtracting d — and d ≤ r < 2^64 only at the last step
            const Val top = u32op(OpShiftRightLogical, word64(nv.id, 1), u32c(31));          // n's top bit
            Val rs = shift64(OpShiftLeftLogical, rv0, one, VK::U64);
            rs = pack64(u32op(OpBitwiseOr, word64(rs.id, 0), top), word64(rs.id, 1), VK::U64);
            const Val take = not1(lt64(rs, d, false));
            const Val rn = select(take, sub64(rs, d, VK::U64), rs);
            const Val qs = shift64(OpShiftLeftLogical, qv, one, VK::U64);
            const Val qn = pack64(u32op(OpBitwiseOr, word64(qs.id, 0), boolTo32(take)), word64(qs.id, 1), VK::U64);
            body(OpStore, {nVar, shift64(OpShiftLeftLogical, nv, one, VK::U64).id});
            body(OpStore, {qVar, qn.id});
            body(OpStore, {rVar, rn.id});
        }
        branch(cont);
        label(cont);
        body(OpStore, {iVar, bin(OpIAdd, VK::U32, i, constU(1)).id});
        branch(header);
        label(merge);
        const uint32_t qi = newId(), ri = newId();
        body(OpLoad, {uvec2(), qi, qVar});
        body(OpLoad, {uvec2(), ri, rVar});
        q = {qi, VK::U64};
        r = {ri, VK::U64};
    }
    Val divmod64(uint16_t op, Val a, Val b, VK k) {
        const bool sgn = op == OpSDiv || op == OpSRem;
        Val na{}, nb{};
        if (sgn) {   // C: the quotient truncates toward zero, the remainder takes a's sign
            na = bin(OpSLessThan, VK::Bool, word64(a.id, 1).id, constU(0));
            nb = bin(OpSLessThan, VK::Bool, word64(b.id, 1).id, constU(0));
            a = select(na, neg64(Val{a.id, VK::U64}), Val{a.id, VK::U64});
            b = select(nb, neg64(Val{b.id, VK::U64}), Val{b.id, VK::U64});
        }
        Val q, r;
        udivmod64({a.id, VK::U64}, {b.id, VK::U64}, q, r);
        Val res = (op == OpSDiv || op == OpUDiv) ? q : r;
        if (sgn) {
            const Val flip = op == OpSDiv ? bin(OpLogicalNotEqual, VK::Bool, na.id, nb.id) : na;
            res = select(flip, neg64(res), res);
        }
        return {res.id, k};
    }
    Val bin64(uint16_t op, VK k, uint32_t a, uint32_t b) {
        const Val A{a, VK::U64}, B{b, VK::U64};
        switch (op) {
            case OpIAdd: return add64(A, B, k);
            case OpISub: return sub64(A, B, k);
            case OpIMul: return mul64(A, B, k);
            case OpUDiv: case OpSDiv: case OpUMod: case OpSRem: return divmod64(op, A, B, k);
            case OpShiftLeftLogical: case OpShiftRightLogical: case OpShiftRightArithmetic:
                return shift64(op, A, wide(b) ? word64(b, 0) : Val{b, VK::U32}, k);
            case OpBitwiseAnd: case OpBitwiseOr: case OpBitwiseXor: {   // componentwise on the pair
                const uint32_t id = newId();
                body(op, {uvec2(), id, a, b});
                return {id, k};
            }
            case OpIEqual: return eq64(A, B);
            case OpINotEqual: return not1(eq64(A, B));
            case OpULessThan: return lt64(A, B, false);
            case OpSLessThan: return lt64(A, B, true);
            case OpUGreaterThan: return lt64(B, A, false);
            case OpSGreaterThan: return lt64(B, A, true);
            case OpULessThanEqual: return not1(lt64(B, A, false));
            case OpSLessThanEqual: return not1(lt64(B, A, true));
            case OpUGreaterThanEqual: return not1(lt64(A, B, false));
            case OpSGreaterThanEqual: return not1(lt64(A, B, true));
            default: break;
        }
        reject("a 64-bit integer operation (SPIR-V opcode " + std::to_string(op) + ") has no 32-bit emulation");
    }
    // A float or double, truncated toward zero, to a 64-bit integer (in range, as C requires).
    Val floatTo64(Val f, VK k) {
        const bool dbl = f.k == VK::F64;
        Val hiW, loW;
        if (dbl) {
            const uint32_t vec = newId();
            body(OpBitcast, {uvec2(), vec, f.id});
            loW = word64(vec, 0);
            hiW = word64(vec, 1);
        } else {
            hiW = un(OpBitcast, VK::U32, f.id);
        }
        const uint32_t mbits = dbl ? 52 : 23, bias = dbl ? 1023 : 127;
        const Val e = u32op(OpBitwiseAnd, u32op(OpShiftRightLogical, hiW, u32c(dbl ? 20 : 23)), u32c(dbl ? 0x7ff : 0xff));
        const Val neg = bin(OpINotEqual, VK::Bool, u32op(OpShiftRightLogical, hiW, u32c(31)).id, constU(0));
        const Val mhi = dbl ? u32op(OpBitwiseOr, u32op(OpBitwiseAnd, hiW, u32c(0xfffff)), u32c(0x100000)) : u32c(0);
        const Val mlo = dbl ? loW : u32op(OpBitwiseOr, u32op(OpBitwiseAnd, hiW, u32c(0x7fffff)), u32c(0x800000));
        const Val m = pack64(mlo, mhi, VK::U64);
        // |f| = m · 2^(e − bias − mbits)
        const Val sh = bin(OpISub, VK::I32, e.id, constU(bias + mbits));
        const Val left = bin(OpSGreaterThanEqual, VK::Bool, sh.id, constU(0));
        const Val l = shift64(OpShiftLeftLogical, m, sh, VK::U64);
        const Val rsh = bin(OpISub, VK::I32, constU(0), sh.id);
        const Val r = shift64(OpShiftRightLogical, m, rsh, VK::U64);
        Val mag = select(left, l, r);
        // below 1 (including zero and subnormals): 0; the right shift would wrap past 63
        mag = select(bin(OpULessThan, VK::Bool, e.id, constU(bias)), constOf(VK::U64, 0), mag);
        if (isSigned(k)) mag = select(neg, neg64(mag), mag);
        return {mag.id, k};
    }
    Val un64(uint16_t op, VK k, uint32_t a) {
        switch (op) {
            case OpSConvert: case OpUConvert:
                if (wide(a)) return is64(k) ? Val{a, k} : Val{word64(a, 0).id, k};   // narrow: the low word
                // widen a 32-bit value: sign- or zero-extend
                return pack64({a, VK::U32}, op == OpSConvert ? u32op(OpShiftRightArithmetic, {a, VK::U32}, u32c(31)) : u32c(0), k);
            case OpSNegate: return neg64({a, k});
            case OpNot: {
                const uint32_t id = newId();
                body(OpNot, {uvec2(), id, a});
                return {id, k};
            }
            case OpBitcast: {   // double ↔ 64-bit integer: the same 64 bits
                const uint32_t id = newId();
                body(OpBitcast, {typeOf(k), id, a});
                return {id, k};
            }
            default: break;
        }
        reject("a 64-bit integer conversion (SPIR-V opcode " + std::to_string(op) + ") has no 32-bit emulation");
    }
    Val ext64(uint32_t inst, VK k, std::initializer_list<uint32_t> args) {
        std::vector<uint32_t> v(args);
        const Val a{v[0], k};
        switch (inst) {
            case G_SAbs: return select(bin(OpSLessThan, VK::Bool, word64(a.id, 1).id, constU(0)), neg64(a), a);
            case G_SMin: case G_UMin: case G_SMax: case G_UMax: {
                const Val b{v[1], k};
                const bool sgn = inst == G_SMin || inst == G_SMax, mn = inst == G_SMin || inst == G_UMin;
                const Val lt = lt64(a, b, sgn);
                return mn ? select(lt, a, b) : select(lt, b, a);
            }
            default: break;
        }
        reject("a 64-bit integer function (GLSL.std.450 " + std::to_string(inst) + ") has no 32-bit emulation");
    }

    // Convert to an object's C type: bool objects normalise to 0/1.
    Val toCType(Val v, const Type& ct, VK storage) {
        if (ct.ptr == 0 && ct.base == Type::Bool) return conv(truth(v), VK::I32);
        if (ct.ptr == 0 && ct.base == Type::Half) return halfRound(conv(v, VK::F32));
        if (const uint32_t nb = narrowBytes(ct)) return wrapNarrow(conv(v, storage), nb, !ct.isUnsigned);
        return conv(v, storage);
    }
    // An 8/16-bit integer: the low bits of a 32-bit value, sign- or zero-extended.
    Val wrapNarrow(Val v, uint32_t nb, bool sgn) {
        const uint32_t sh = 32 - 8 * nb;
        if (!sgn) return bin(OpBitwiseAnd, VK::U32, v.id, constU((1u << (8 * nb)) - 1));
        const Val up = bin(OpShiftLeftLogical, VK::I32, v.id, constU(sh));
        return bin(OpShiftRightArithmetic, VK::I32, up.id, constU(sh));
    }
    // IEEE binary16 ↔ binary32, bit-exact with the CPU tiers' codec (xla/half.h):
    // round to nearest even, overflow to infinity, subnormals, NaN → 0x7e00-style.
    Val f32ToHalfBits(Val f) {
        auto U = [&](uint32_t c) { return Val{constU(c), VK::U32}; };
        auto band = [&](Val a, uint32_t c) { return bin(OpBitwiseAnd, VK::U32, a.id, constU(c)); };
        auto shr = [&](Val a, Val n) { return bin(OpShiftRightLogical, VK::U32, a.id, n.id); };
        auto bor = [&](Val a, Val b) { return bin(OpBitwiseOr, VK::U32, a.id, b.id); };
        auto add = [&](Val a, Val b) { return bin(OpIAdd, VK::U32, a.id, b.id); };
        auto ugt = [&](Val a, Val b) { return bin(OpUGreaterThan, VK::Bool, a.id, b.id); };
        auto ueq = [&](Val a, Val b) { return bin(OpIEqual, VK::Bool, a.id, b.id); };
        auto land = [&](Val a, Val b) { return bin(OpLogicalAnd, VK::Bool, a.id, b.id); };
        auto lor = [&](Val a, Val b) { return bin(OpLogicalOr, VK::Bool, a.id, b.id); };
        auto b2u = [&](Val c) { return select(c, U(1), U(0)); };
        const Val x = un(OpBitcast, VK::U32, conv(f, VK::F32).id);
        const Val sign = band(shr(x, U(16)), 0x8000);
        const Val E = band(shr(x, U(23)), 0xff);
        const Val man = band(x, 0x7fffff);
        const Val m = bor(man, U(0x800000));
        // normal
        const Val q = shr(m, U(13)), rem = band(m, 0x1fff);
        const Val up = lor(ugt(rem, U(0x1000)), land(ueq(rem, U(0x1000)), ueq(band(q, 1), U(1))));
        const Val q1 = add(q, b2u(up));
        const Val he = bin(OpISub, VK::U32, E.id, constU(112));
        const Val carry = ueq(band(q1, 0x800), U(0x800));
        const Val q2 = select(carry, shr(q1, U(1)), q1);
        const Val he2 = add(he, b2u(carry));
        const Val inf = bor(sign, U(0x7c00));
        const Val normal = select(bin(OpUGreaterThanEqual, VK::Bool, he2.id, constU(31)), inf,
                                  bor(sign, bor(bin(OpShiftLeftLogical, VK::U32, he2.id, constU(10)), band(q2, 0x3ff))));
        // subnormal: shift 14..24 for E 112..102
        Val sh = bin(OpISub, VK::I32, constU(126), E.id);
        sh = ext(G_SMax, VK::I32, {ext(G_SMin, VK::I32, {sh.id, constU(24)}).id, constU(14)});
        const Val qs = shr(m, sh);
        const Val rems = bin(OpBitwiseAnd, VK::U32, m.id,
                             bin(OpISub, VK::U32, bin(OpShiftLeftLogical, VK::U32, constU(1), sh.id).id, constU(1)).id);
        const Val halfs = bin(OpShiftLeftLogical, VK::U32, constU(1), bin(OpISub, VK::U32, sh.id, constU(1)).id);
        const Val ups = lor(ugt(rems, halfs), land(ueq(rems, halfs), ueq(band(qs, 1), U(1))));
        const Val sub = bor(sign, add(qs, b2u(ups)));
        const Val nanInf = bor(inf, select(ueq(man, U(0)), U(0), U(0x200)));
        Val r = select(bin(OpUGreaterThanEqual, VK::Bool, E.id, constU(102)), sub, sign);
        r = select(bin(OpUGreaterThanEqual, VK::Bool, E.id, constU(113)), normal, r);
        r = select(ugt(E, U(142)), inf, r);
        return select(ueq(E, U(255)), nanInf, r);
    }
    Val halfBitsToF32(Val h) {
        h = conv(h, VK::U32);
        const Val sign = bin(OpShiftLeftLogical, VK::U32, bin(OpBitwiseAnd, VK::U32, h.id, constU(0x8000)).id, constU(16));
        const Val e = bin(OpBitwiseAnd, VK::U32, bin(OpShiftRightLogical, VK::U32, h.id, constU(10)).id, constU(0x1f));
        const Val man = bin(OpBitwiseAnd, VK::U32, h.id, constU(0x3ff));
        const Val manHi = bin(OpShiftLeftLogical, VK::U32, man.id, constU(13));
        const Val normal = bin(OpBitwiseOr, VK::U32, sign.id,
                               bin(OpBitwiseOr, VK::U32, bin(OpShiftLeftLogical, VK::U32,
                                                             bin(OpIAdd, VK::U32, e.id, constU(112)).id, constU(23)).id,
                                   manHi.id).id);
        // a NaN comes out quiet, as an IEEE format conversion (and the CPU tiers, which
        // widen through double) make it
        const Val quiet = select(bin(OpIEqual, VK::Bool, man.id, constU(0)), Val{constU(0), VK::U32},
                                 Val{constU(0x400000), VK::U32});
        const Val infNan = bin(OpBitwiseOr, VK::U32, sign.id,
                               bin(OpBitwiseOr, VK::U32, constU(0x7f800000),
                                   bin(OpBitwiseOr, VK::U32, manHi.id, quiet.id).id).id);
        // zero / subnormal: man · 2^-24, exact in binary32 (a normal float)
        const Val sf = bin(OpFMul, VK::F32, conv({man.id, VK::U32}, VK::F32).id, constF(5.9604644775390625e-8f));
        const Val subBits = bin(OpBitwiseOr, VK::U32, un(OpBitcast, VK::U32, sf.id).id, sign.id);
        Val r = select(bin(OpIEqual, VK::Bool, e.id, constU(31)), infNan, normal);
        r = select(bin(OpIEqual, VK::Bool, e.id, constU(0)), subBits, r);
        return un(OpBitcast, VK::F32, r.id);
    }
    Val halfRound(Val f) { return halfBitsToF32(f32ToHalfBits(f)); }
    static VK promote(VK k) { return k == VK::Bool ? VK::I32 : k; }
    static VK common(VK a, VK b) {
        a = promote(a); b = promote(b);
        if (a == VK::F64 || b == VK::F64) return VK::F64;
        if (a == VK::F32 || b == VK::F32) return VK::F32;
        if (a == VK::U64 || b == VK::U64) return VK::U64;
        if (a == VK::I64 || b == VK::I64) return VK::I64;   // long holds every unsigned int
        if (a == VK::U32 || b == VK::U32) return VK::U32;
        return VK::I32;
    }

    // The kind an expression evaluates to, found by emitting it and discarding
    // the code (used where a type is needed before the value — `?:`).
    VK kindOf(const Expr& e) {
        const size_t bodySize = fn_.body.size(), varsSize = fn_.vars.size();
        const bool open = fn_.open;
        const auto writtenSave = written_;
        const VK k = rv(e).k;
        fn_.body.resize(bodySize);
        fn_.vars.resize(varsSize);
        fn_.open = open;
        written_ = writtenSave;
        return k;
    }

    // ── Names ──────────────────────────────────────────────────────────────────
    const Var* lookup(const std::string& n) const {
        for (auto it = fn_.scopes.rbegin(); it != fn_.scopes.rend(); ++it) {
            auto f = it->find(n);
            if (f != it->end()) return &f->second;
        }
        if (fn_.isKernel) {
            auto f = kparams_.find(n);
            if (f != kparams_.end()) return &f->second;
        }
        return nullptr;
    }

    Val builtin(const std::string& obj, int comp) {
        auto extract = [&](uint32_t var) {
            const uint32_t vec = newId();
            body(OpLoad, {tUvec3_, vec, var});
            const uint32_t id = newId();
            body(OpCompositeExtract, {tInt_, id, vec, (uint32_t)comp});
            return Val{id, VK::U32};
        };
        auto pushHeader = [&](uint32_t member) {
            const uint32_t p = newId();
            body(OpAccessChain, {pointer(SC_PushConstant, tInt_), p, pcVar_, constU(member)});
            const uint32_t id = newId();
            body(OpLoad, {tInt_, id, p});
            return Val{id, VK::U32};
        };
        if (obj == "threadIdx") return extract(localId_);
        if (obj == "blockIdx") {
            Val g = extract(groupId_);
            Val base = pushHeader(3 + (uint32_t)comp);
            return bin(OpIAdd, VK::U32, g.id, base.id);
        }
        if (obj == "blockDim") {
            const uint32_t d = comp == 0 ? target_.block.x : comp == 1 ? target_.block.y : target_.block.z;
            return {constU(d), VK::U32};
        }
        return pushHeader((uint32_t)comp);   // gridDim
    }

    // An index or element count as a 32-bit integer (buffers and offsets are 32-bit).
    Val index32(Val v) {
        v = conv(v, promote(v.k));
        return is64(v.k) ? conv(v, VK::I32) : v;
    }

    // ── L-values ───────────────────────────────────────────────────────────────
    // A `width`-byte field at unit index `idx` of a byte/short-addressed buffer (unit
    // = v.narrow bytes): its word and bit position.
    LRef narrowField(const Var& v, Val idx, uint32_t width) {
        LRef r = element(v, idx);   // the unit's word (and the offset push constant applied)
        if (width == v.narrow) return r;
        // re-derive from the byte index for a field of another width
        Val byteIdx = elementByte(v, idx);
        const Val word = bin(OpShiftRightLogical, VK::U32, byteIdx.id, constU(2));
        r.shift = bin(OpIMul, VK::U32, bin(OpBitwiseAnd, VK::U32, byteIdx.id, constU(3)).id, constU(8)).id;
        r.narrow = width;
        r.ptr = newId();
        body(OpAccessChain, {pointer(SC_StorageBuffer, tInt_), r.ptr, v.var, constU(0), word.id});
        return r;
    }
    Val elementByte(const Var& v, Val idx) {
        idx = index32(idx);
        const uint32_t offPtr = newId();
        body(OpAccessChain, {pointer(SC_PushConstant, tInt_), offPtr, pcVar_, constU(v.member)});
        const uint32_t off = newId();
        body(OpLoad, {tInt_, off, offPtr});
        const Val unit = bin(OpIAdd, VK::U32, idx.id, off);
        return v.narrow == 1 ? unit : bin(OpIMul, VK::U32, unit.id, constU(v.narrow));
    }
    LRef element(const Var& v, Val idx) {
        if (!isInt(promote(idx.k))) reject("array index must be an integer");
        idx = index32(idx);
        LRef r;
        r.k = v.k;
        r.ctype = v.ctype;
        r.sc = v.sc;
        r.bits = v.bits;
        const uint32_t elemType = v.bits ? typeOf(bitsKind(v.k)) : typeOf(v.k);
        if (v.kind == Var::Buffer) {
            const uint32_t offPtr = newId();
            body(OpAccessChain, {pointer(SC_PushConstant, tInt_), offPtr, pcVar_, constU(v.member)});
            const uint32_t off = newId();
            body(OpLoad, {tInt_, off, offPtr});
            idx = bin(OpIAdd, idx.k, idx.id, off);
            if (v.narrow) {   // field (idx mod per-word) of word idx / per-word
                const uint32_t lg = v.narrow == 1 ? 2 : 1;
                const Val word = bin(OpShiftRightLogical, VK::U32, idx.id, constU(lg));
                const Val slot = bin(OpBitwiseAnd, VK::U32, idx.id, constU((1u << lg) - 1));
                r.shift = bin(OpIMul, VK::U32, slot.id, constU(8 * v.narrow)).id;
                r.narrow = v.narrow;
                r.ptr = newId();
                body(OpAccessChain, {pointer(SC_StorageBuffer, tInt_), r.ptr, v.var, constU(0), word.id});
                r.bufParam = v.param;
                return r;   // no bufVar: no atomics or word views on packed fields
            }
            r.ptr = newId();
            body(OpAccessChain, {pointer(SC_StorageBuffer, elemType), r.ptr, v.var, constU(0), idx.id});
            r.bufParam = v.param;
            r.bufVar = v.var;
            r.bufIdx = idx.id;
        } else {
            r.ptr = newId();
            body(OpAccessChain, {pointer(v.sc, elemType), r.ptr, v.var, idx.id});
        }
        return r;
    }
    LRef element(const PtrVal& p, Val idx) {
        if (isStructType(p.elem)) reject("a struct value is used as a scalar");
        if (!isInt(promote(idx.k))) reject("array index must be an integer");
        idx = index32(idx);
        LRef r = element(p.base, bin(OpIAdd, VK::I32, p.off.id, idx.id));
        adapt(r, p.base, p.elem);
        return r;
    }
    // Scale an element count by the words one `elem` spans.
    Val scaled(Val n, const Type& elem, const Var& base) {
        // a struct spans its words, or in a byte/short-addressed buffer its size in units
        const uint32_t w = isStructType(elem) && base.narrow ? layout(elem).size / base.narrow : words(elem);
        return w == 1 ? n : bin(OpIMul, VK::I32, n.id, constU(w));
    }

    // A struct-valued place: its first word.
    struct SLoc { PtrVal p; const SLay* lay = nullptr; };
    // Static type queries (no code emitted).
    bool isStructExpr(const Expr& e) const {
        switch (e.kind) {
            case Expr::Ident: { const Var* v = lookup(e.str); return v && v->kind == Var::StructVar; }
            case Expr::Index: return isPointerExpr(*e.args[0]) && isStructType(pointee(*e.args[0]));
            case Expr::Unary: return e.str == "*" && isStructType(pointee(*e.args[0]));
            case Expr::Call: return e.str.rfind("make_", 0) == 0 && mod_.findStruct(e.str.substr(5));
            default: return false;
        }
    }
    Type structTypeOf(const Expr& e) const {
        if (e.kind == Expr::Ident) return lookup(e.str)->ctype;
        if (e.kind == Expr::Call) { Type t; t.base = Type::Struct; t.structName = e.str.substr(5); return t; }
        return pointee(*e.args[0]);
    }
    // The C type a pointer expression points to.
    Type pointee(const Expr& e) const {
        switch (e.kind) {
            case Expr::Ident: { const Var* v = lookup(e.str); if (v) return v->ctype; break; }
            case Expr::Binary: return pointee(*e.args[isPointerExpr(*e.args[0]) ? 0 : 1]);
            case Expr::Cast: { Type t = e.castType; if (t.ptr > 0) t.ptr--; return t; }
            case Expr::Unary:
                if (e.str == "&") {
                    const Expr& t = *e.args[0];
                    if (t.kind == Expr::Index) return pointee(*t.args[0]);
                    if (t.kind == Expr::Unary && t.str == "*") return pointee(*t.args[0]);
                    if (t.kind == Expr::Member) {
                        const Expr& o = *t.args[0];
                        const Type st = isStructExpr(o) ? structTypeOf(o) : pointee(o);
                        if (const StructDef* d = mod_.findStruct(st.structName))
                            if (const StructMember* m = d->find(t.str)) return m->type;
                    }
                }
                break;
            default: break;
        }
        return Type{};
    }
    SLoc structLoc(const Expr& e) {
        SLoc l;
        if (e.kind == Expr::Ident) {
            const Var* v = lookup(e.str);
            l.p = {*v, {constU(0), VK::I32}, v->ctype};
        } else if (e.kind == Expr::Index) {
            l.p = ptrOf(*e.args[0]);
            Val i = rv(*e.args[1]);
            if (!isInt(promote(i.k))) reject("array index must be an integer");
            i = index32(i);
            l.p.off = bin(OpIAdd, VK::I32, l.p.off.id, scaled(i, l.p.elem, l.p.base).id);
        } else if (e.kind == Expr::Unary && e.str == "*") {
            l.p = ptrOf(*e.args[0]);
        } else {
            reject("unsupported struct expression");
        }
        if (!isStructType(l.p.elem)) reject("not a struct");
        l.lay = &layout(l.p.elem);
        return l;
    }
    LRef memberRef(const SLoc& l, uint32_t i) {
        const SLay& L = *l.lay;
        const Type& t = L.types[i];
        if (l.p.base.narrow) {   // a byte/short-addressed buffer: the member's field at its byte offset
            const uint32_t unit = l.p.base.narrow, byteOff = 4 * L.woff[i] + L.byte[i];
            if (!L.nb[i] || byteOff % unit || L.size % unit)
                reject("struct '" + L.name + "' viewed over 8/16-bit memory (its members must be 8/16-bit and unit-aligned)");
            LRef r = narrowField(l.p.base, bin(OpIAdd, VK::I32, l.p.off.id, constU(byteOff / unit)), L.nb[i]);
            r.ctype = t;
            r.k = storageKind(t);
            r.bits = false;
            r.bufVar = 0;
            return r;
        }
        const Val word = bin(OpIAdd, VK::I32, l.p.off.id, constU(L.woff[i]));
        if (!L.nb[i] && !L.wide[i]) {
            LRef r = element(l.p.base, word);
            adapt(r, l.p.base, t);
            return r;
        }
        // 8/16-bit and 64-bit members live in integer words
        if (!l.p.base.bits && !isInt(l.p.base.k))
            reject("struct '" + L.name + "' viewed over float memory (its 8/16/64-bit members need integer words)");
        if (is64(l.p.base.k)) reject("struct '" + L.name + "' viewed over 64-bit memory is not supported on the GPU tier");
        LRef r = element(l.p.base, word);
        r.ctype = t;
        r.k = storageKind(t);
        r.bits = false;
        if (L.nb[i]) {
            r.narrow = L.nb[i];
            r.shift = constU(8 * L.byte[i]);
            r.bufVar = 0;   // no atomics on packed fields
            return r;
        }
        const LRef hi = element(l.p.base, bin(OpIAdd, VK::I32, word.id, constU(1)));
        r.ptrHi = hi.ptr;
        if (r.bufVar) r.bufIdx = bin(OpShiftRightLogical, VK::U32, r.bufIdx, constU(1)).id;   // its 64-bit word
        return r;
    }
    uint32_t memberIndex(const SLay& L, const std::string& name) {
        for (uint32_t i = 0; i < L.names.size(); ++i) if (L.names[i] == name) return i;
        reject("no member '" + name + "' in '" + L.name + "'");
    }
    // `obj.f` or `ptr->f`.
    LRef memberLv(const Expr& e) {
        const Expr& obj = *e.args[0];
        SLoc l;
        if (isStructExpr(obj) && obj.kind != Expr::Call) {
            l = structLoc(obj);
        } else if (isPointerExpr(obj) && isStructType(pointee(obj))) {
            l.p = ptrOf(obj);
            l.lay = &layout(l.p.elem);
        } else {
            reject("struct member access is not supported here on the GPU tier");
        }
        return memberRef(l, memberIndex(*l.lay, e.str));
    }
    // dst = src for a whole struct: a struct place, or make_<type>(…).
    void structAssign(const SLoc& dst, const Expr& src) {
        const SLay& L = *dst.lay;
        std::vector<Val> vals;
        if (src.kind == Expr::Call && src.str.rfind("make_", 0) == 0) {
            if (src.str.substr(5) != L.name) reject(src.str + " assigned to a '" + L.name + "'");
            if (src.args.size() != L.names.size()) reject(src.str + ": wrong number of arguments");
            for (uint32_t i = 0; i < L.names.size(); ++i) vals.push_back(rv(*src.args[i]));
        } else if (src.kind == Expr::Call && isTextureFetchName(src.str)) {   // V v = tex2D<V>(…)
            if (!src.targs.empty() && !(src.targs[0].isType && src.targs[0].type.base == Type::Struct &&
                                        src.targs[0].type.structName == L.name))
                reject(src.str + ": the fetched type is not '" + L.name + "'");
            vals = textureFetchVec(src, L);
        } else {
            if (!isStructExpr(src)) reject("a non-struct value assigned to a '" + L.name + "'");
            const SLoc s = structLoc(src);
            if (s.lay->name != L.name) reject("a '" + s.lay->name + "' assigned to a '" + L.name + "'");
            for (uint32_t i = 0; i < L.names.size(); ++i) vals.push_back(load(memberRef(s, i)));
        }
        for (uint32_t i = 0; i < L.names.size(); ++i) store(memberRef(dst, i), vals[i]);   // after every read (overlap)
    }

    // Is `e` a pointer-valued expression (decided without emitting code)?
    bool isPointerExpr(const Expr& e) const {
        switch (e.kind) {
            case Expr::Ident: {
                const Var* v = lookup(e.str);
                return v && (v->kind == Var::Buffer || v->kind == Var::Array || v->kind == Var::Ptr);
            }
            case Expr::Binary:
                return (e.str == "+" && (isPointerExpr(*e.args[0]) || isPointerExpr(*e.args[1]))) ||
                       (e.str == "-" && isPointerExpr(*e.args[0]) && !isPointerExpr(*e.args[1]));
            case Expr::Unary: return e.str == "&";
            case Expr::Cast: return e.castType.ptr > 0;
            default: return false;
        }
    }
    // Evaluate a pointer expression to (base, element offset).
    PtrVal ptrOf(const Expr& e) {
        switch (e.kind) {
            case Expr::Ident: {
                const Var* v = lookup(e.str);
                if (v && (v->kind == Var::Buffer || v->kind == Var::Array)) return {*v, {constU(0), VK::I32}, v->ctype};
                if (v && v->kind == Var::Ptr) {
                    const uint32_t id = newId();
                    body(OpLoad, {tInt_, id, v->var});
                    return {*v->base, {id, VK::I32}, v->ctype};
                }
                break;
            }
            case Expr::Binary: {
                const bool leftPtr = isPointerExpr(*e.args[0]);
                if (leftPtr && isPointerExpr(*e.args[1])) reject("pointer differences are not supported on the GPU tier");
                PtrVal p = ptrOf(*e.args[leftPtr ? 0 : 1]);
                Val n = rv(*e.args[leftPtr ? 1 : 0]);
                if (!isInt(promote(n.k))) reject("pointer offset must be an integer");
                n = index32(n);
                p.off = bin(e.str == "+" ? OpIAdd : OpISub, VK::I32, p.off.id, scaled(n, p.elem, p.base).id);
                return p;
            }
            case Expr::Unary:
                if (e.str == "&") {
                    const Expr& t = *e.args[0];
                    if (t.kind == Expr::Index) {
                        PtrVal p = ptrOf(*t.args[0]);
                        Val i = rv(*t.args[1]);
                        if (!isInt(promote(i.k))) reject("array index must be an integer");
                        i = index32(i);
                        p.off = bin(OpIAdd, VK::I32, p.off.id, scaled(i, p.elem, p.base).id);
                        return p;
                    }
                    if (t.kind == Expr::Unary && t.str == "*") return ptrOf(*t.args[0]);
                    if (t.kind == Expr::Member) {   // &s.f / &p->f: the member's word
                        const Expr& o = *t.args[0];
                        SLoc l;
                        if (isStructExpr(o) && o.kind != Expr::Call) l = structLoc(o);
                        else if (isPointerExpr(o) && isStructType(pointee(o))) { l.p = ptrOf(o); l.lay = &layout(l.p.elem); }
                        else reject("the address of a scalar variable is not supported on the GPU tier");
                        const uint32_t m = memberIndex(*l.lay, t.str);
                        if (l.lay->nb[m] || l.lay->wide[m])
                            reject("the address of an 8/16-bit or 64-bit struct member ('" + t.str +
                                   "') is not supported on the GPU tier");
                        PtrVal p = l.p;
                        p.off = bin(OpIAdd, VK::I32, p.off.id, constU(l.lay->woff[m]));
                        p.elem = l.lay->types[m];
                        return p;
                    }
                    reject("the address of a scalar variable is not supported on the GPU tier");
                }
                break;
            case Expr::Cast: {   // a view of the same words as another element type
                PtrVal p = ptrOf(*e.args[0]);
                Type want = e.castType;
                want.ptr = 0;
                if (e.castType.ptr != 1) reject("pointer-to-pointer casts are not supported on the GPU tier");
                checkView(p.base, want);
                p.elem = want;
                return p;
            }
            default: break;
        }
        reject("unsupported pointer expression");
    }
    // Can `base`'s elements be viewed as `t` (each 32-bit word as an int or float)?
    void checkView(const Var& base, const Type& t) {
        if (isStructType(t)) {
            const SLay& L = layout(t);
            for (size_t i = 0; i < L.types.size(); ++i) {
                if (base.narrow) {   // over 8/16-bit memory: unit-aligned 8/16-bit members only
                    if (!L.nb[i] || (4 * L.woff[i] + L.byte[i]) % base.narrow || L.size % base.narrow)
                        reject("struct '" + L.name + "' viewed over 8/16-bit memory (its members must be 8/16-bit and unit-aligned)");
                    continue;
                }
                if (L.nb[i] || L.wide[i]) {
                    if ((!base.bits && !isInt(base.k)) || is64(base.k))
                        reject("struct '" + L.name + "' viewed over memory of another element type");
                    continue;
                }
                LRef r; r.k = base.k; adapt(r, base, L.types[i]);
            }
            return;
        }
        LRef r; r.k = base.k;
        adapt(r, base, t);
    }
    LRef lv(const Expr& e) {
        if (e.kind == Expr::Ident) {
            const Var* v = lookup(e.str);
            if (!v) reject("unknown identifier '" + e.str + "'");
            if (v->kind == Var::Scalar) { LRef r; r.ptr = v->var; r.k = v->k; r.ctype = v->ctype; r.sc = v->sc; r.bits = v->bits; return r; }
            if (v->kind == Var::PushScalar) reject("kernel parameters are read-only on the GPU tier");
            reject("'" + e.str + "' is not assignable as a scalar");
        }
        if (e.kind == Expr::Index) {
            if (!isPointerExpr(*e.args[0])) reject("indexing a non-pointer");
            const PtrVal p = ptrOf(*e.args[0]);
            return element(p, rv(*e.args[1]));
        }
        if (e.kind == Expr::Unary && e.str == "*") return element(ptrOf(*e.args[0]), {constU(0), VK::I32});
        if (e.kind == Expr::Member) return memberLv(e);
        reject("unsupported assignment target");
    }
    // The address argument of an atomic / pointer intrinsic.
    LRef address(const Expr& a) {
        if (a.kind == Expr::Unary && a.str == "&") return lv(*a.args[0]);
        return element(ptrOf(a), {constU(0), VK::I32});
    }
    // Assignments to a pointer local: p = <pointer>, p += n, p -= n, ++p, p++, …
    // Returns false when `target` is not a pointer local.
    bool pointerUpdate(const Expr& target, const std::string& op, const Expr* rhs) {
        if (target.kind != Expr::Ident) return false;
        const Var* v = lookup(target.str);
        if (!v || v->kind != Var::Ptr) return false;
        const Var pv = *v;
        uint32_t nv = 0;
        if (op == "=") {
            const PtrVal p = ptrOf(*rhs);
            if (p.base.var != pv.base->var) reject("a pointer variable must keep pointing into the same buffer on the GPU tier");
            checkView(p.base, pv.ctype);
            nv = p.off.id;
        } else {
            const uint32_t cur = newId();
            body(OpLoad, {tInt_, cur, pv.var});
            Val n = {constU(1), VK::I32};
            if (rhs) {
                n = rv(*rhs);
                if (!isInt(promote(n.k))) reject("pointer offset must be an integer");
                n = index32(n);
            }
            n = scaled(n, pv.ctype, *pv.base);
            const bool add = op == "+=" || op == "++";
            nv = bin(add ? OpIAdd : OpISub, VK::I32, cur, n.id).id;
        }
        body(OpStore, {pv.var, nv});
        return true;
    }

    // ── Expressions ────────────────────────────────────────────────────────────
    Val rv(const Expr& e) {
        if (!preVal_.empty()) {
            auto it = preVal_.find(&e);
            if (it != preVal_.end()) return it->second;
        }
        switch (e.kind) {
            case Expr::IntLit:
                if (e.u32) return {constU((uint32_t)e.ival), VK::U32};
                if (e.wide) return {constBits(i64Type(), (uint64_t)e.ival, true), e.u64 ? VK::U64 : VK::I64};
                return {constU((uint32_t)e.ival), VK::I32};
            case Expr::FloatLit:
                if (target_.exactMath && e.fval == 0.0) {   // ±0: not a constant the driver sees
                    const Val z = opaqueZero(e.wide ? VK::F64 : VK::F32);
                    return std::signbit(e.fval) ? un(OpFNegate, z.k, z.id) : z;
                }
                if (e.wide) return {constD(e.fval), VK::F64};
                return {constF((float)e.fval), VK::F32};
            case Expr::Ident: {
                const Var* v = lookup(e.str);
                if (!v) {
                    if (e.str == "warpSize") return {constU(32), VK::I32};
                    reject("unknown identifier '" + e.str + "'");
                }
                if (v->kind == Var::Scalar) {
                    LRef r; r.ptr = v->var; r.k = v->k; r.ctype = v->ctype; r.sc = v->sc; r.bits = v->bits;
                    return load(r);
                }
                if (v->kind == Var::StructVar) reject("a struct value is used as a scalar");
                if (v->kind == Var::PushScalar) {
                    const uint32_t nb = narrowBytes(v->ctype);
                    const uint32_t t = nb ? tInt_ : typeOf(v->k);
                    const uint32_t p = newId();
                    body(OpAccessChain, {pointer(SC_PushConstant, t), p, pcVar_, constU(v->member)});
                    const uint32_t id = newId();
                    body(OpLoad, {t, id, p});
                    if (nb && v->ctype.base == Type::Half) return halfBitsToF32(bin(OpBitwiseAnd, VK::U32, id, constU(0xffff)));
                    if (nb) return wrapNarrow({id, VK::U32}, nb, !v->ctype.isUnsigned);
                    return {id, v->k};
                }
                reject("'" + e.str + "' used as a pointer value (pointer arithmetic is not supported on the GPU tier)");
            }
            case Expr::Member: {
                const Expr& obj = *e.args[0];
                const int comp = e.str == "x" ? 0 : e.str == "y" ? 1 : e.str == "z" ? 2 : -1;
                if (obj.kind == Expr::Ident && comp >= 0 &&
                    (obj.str == "threadIdx" || obj.str == "blockIdx" || obj.str == "blockDim" || obj.str == "gridDim") &&
                    !lookup(obj.str))
                    return builtin(obj.str, comp);
                return load(memberLv(e));
            }
            case Expr::Index: return load(lv(e));
            case Expr::Unary: return unary(e);
            case Expr::Binary: return binary(e);
            case Expr::Assign: return assign(e);
            case Expr::Call: return call(e);
            case Expr::Cast: {
                const Type& t = e.castType;
                if (t.ptr != 0) reject("pointer casts are not supported on the GPU tier");
                if (t.base == Type::Void) { rv(*e.args[0]); return {0, VK::Void}; }
                Val v = rv(*e.args[0]);
                return toCType(v, t, scalarKind(t, false));   // bool → 0/1; 8/16-bit wrap; __half rounds
            }
            case Expr::Ternary: return ternary(e);
            case Expr::StrLit: reject("string literals (printf) are not supported on the GPU tier");
        }
        reject("unsupported expression");
    }

    Val unary(const Expr& e) {
        const std::string& op = e.str;
        if (op == "pre++" || op == "pre--" || op == "post++" || op == "post--") {
            if (pointerUpdate(*e.args[0], op[op.size() - 1] == '+' ? "++" : "--", nullptr))
                return {0, VK::Void};   // pointer step (its value is not usable as an integer)
            const LRef r = lv(*e.args[0]);
            const Val old = load(r);
            const bool inc = op[op.size() - 1] == '+';
            const Val one = constOf(r.k, 1);
            Val nv = isFloat(r.k) ? bin(inc ? OpFAdd : OpFSub, r.k, old.id, one.id)
                                  : bin(inc ? OpIAdd : OpISub, r.k, old.id, one.id);
            store(r, nv);
            nv = toCType(nv, r.ctype, r.k);
            return op[1] == 'r' ? nv : old;   // "pre…" vs "post…"
        }
        if (op == "*") return load(lv(e));
        if (op == "&") reject("taking an address is only supported as an atomic argument");
        Val v = rv(*e.args[0]);
        if (op == "!") return un(OpLogicalNot, VK::Bool, truth(v).id);
        v = conv(v, promote(v.k));
        if (op == "+") return v;
        if (op == "-") return un(isFloat(v.k) ? OpFNegate : OpSNegate, v.k, v.id);
        if (op == "~") {
            if (!isInt(v.k)) reject("~ on a non-integer");
            return un(OpNot, v.k, v.id);
        }
        reject("unsupported unary operator " + op);
    }

    // a <op> b for every non-short-circuit binary operator.
    Val arith(const std::string& op, Val a, Val b) {
        if (op == "<<" || op == ">>") {
            const VK k = promote(a.k);
            if (!isInt(k) || !isInt(promote(b.k))) reject("shift of a non-integer");
            a = conv(a, k);
            b = conv(b, promote(b.k));
            if (op == "<<") return bin(OpShiftLeftLogical, k, a.id, b.id);
            return bin(isSigned(k) ? OpShiftRightArithmetic : OpShiftRightLogical, k, a.id, b.id);
        }
        const VK k = common(a.k, b.k);
        a = conv(a, k);
        b = conv(b, k);
        const bool f = isFloat(k), u = isInt(k) && !isSigned(k);
        if (op == "+") return bin(f ? OpFAdd : OpIAdd, k, a.id, b.id);
        if (op == "-") return bin(f ? OpFSub : OpISub, k, a.id, b.id);
        if (op == "*") return bin(f ? OpFMul : OpIMul, k, a.id, b.id);
        if (op == "/") return bin(f ? OpFDiv : u ? OpUDiv : OpSDiv, k, a.id, b.id);
        if (op == "%") {
            if (f) reject("% on floating-point operands");
            return bin(u ? OpUMod : OpSRem, k, a.id, b.id);
        }
        if (op == "&" || op == "|" || op == "^") {
            if (f) reject("bitwise operator on floating-point operands");
            return bin(op == "&" ? OpBitwiseAnd : op == "|" ? OpBitwiseOr : OpBitwiseXor, k, a.id, b.id);
        }
        uint16_t c = 0;
        if (op == "==") c = f ? OpFOrdEqual : OpIEqual;
        else if (op == "!=") c = f ? OpFUnordNotEqual : OpINotEqual;
        else if (op == "<") c = f ? OpFOrdLessThan : u ? OpULessThan : OpSLessThan;
        else if (op == ">") c = f ? OpFOrdGreaterThan : u ? OpUGreaterThan : OpSGreaterThan;
        else if (op == "<=") c = f ? OpFOrdLessThanEqual : u ? OpULessThanEqual : OpSLessThanEqual;
        else if (op == ">=") c = f ? OpFOrdGreaterThanEqual : u ? OpUGreaterThanEqual : OpSGreaterThanEqual;
        else reject("unsupported binary operator " + op);
        return bin(c, VK::Bool, a.id, b.id);
    }

    Val binary(const Expr& e) {
        if (e.str == "&&" || e.str == "||") {
            const bool isAnd = e.str == "&&";
            const Val a = truth(rv(*e.args[0]));
            const uint32_t tmp = localVar(tBool_);
            body(OpStore, {tmp, a.id});
            const uint32_t rhs = newId(), merge = newId();
            body(OpSelectionMerge, {merge, 0});
            body(OpBranchConditional, {a.id, isAnd ? rhs : merge, isAnd ? merge : rhs});
            fn_.open = false;
            label(rhs);
            const Val b = truth(rv(*e.args[1]));
            body(OpStore, {tmp, b.id});
            branch(merge);
            label(merge);
            const uint32_t id = newId();
            body(OpLoad, {tBool_, id, tmp});
            return {id, VK::Bool};
        }
        const Val a = rv(*e.args[0]);
        const Val b = rv(*e.args[1]);
        return arith(e.str, a, b);
    }

    Val assign(const Expr& e) {
        if (pointerUpdate(*e.args[0], e.str, e.args[1].get())) return {0, VK::Void};
        if (isStructExpr(*e.args[0])) {
            if (e.str != "=") reject("compound assignment to a struct");
            structAssign(structLoc(*e.args[0]), *e.args[1]);
            return {0, VK::Void};
        }
        const LRef r = lv(*e.args[0]);
        Val v;
        if (e.str == "=") {
            v = rv(*e.args[1]);
        } else {
            const std::string op = e.str.substr(0, e.str.size() - 1);   // "+=" → "+"
            const Val old = load(r);
            v = arith(op, old, rv(*e.args[1]));
        }
        store(r, v);
        return toCType(v, r.ctype, r.k);
    }

    Val ternary(const Expr& e) {
        const Val c = truth(rv(*e.args[0]));
        VK k;
        const VK kt = kindOf(*e.args[1]), kf = kindOf(*e.args[2]);
        if (kt == VK::Void || kf == VK::Void) reject("void operand of ?:");
        k = (kt == VK::Bool && kf == VK::Bool) ? VK::Bool : common(kt, kf);
        const uint32_t tmp = localVar(typeOf(k));
        const uint32_t lt = newId(), lf = newId(), merge = newId();
        body(OpSelectionMerge, {merge, 0});
        body(OpBranchConditional, {c.id, lt, lf});
        fn_.open = false;
        label(lt);
        body(OpStore, {tmp, conv(rv(*e.args[1]), k).id});
        branch(merge);
        label(lf);
        body(OpStore, {tmp, conv(rv(*e.args[2]), k).id});
        branch(merge);
        label(merge);
        const uint32_t id = newId();
        body(OpLoad, {typeOf(k), id, tmp});
        return {id, k};
    }

    // ── Calls ──────────────────────────────────────────────────────────────────
    Val call(const Expr& e) {
        const std::string& n = e.str;
        const size_t argc = e.args.size();
        if (n == "printf") {
            if (target_.exactMath) reject("printf's line order differs from the CPU tiers' (exact-math mode)");
            return printfCall(e);
        }
        if (isTextureFetchName(n)) return textureFetch(e);
        static const std::set<std::string> kSurf = {"surf1Dread", "surf1Dwrite", "surf2Dread", "surf2Dwrite",
                                                    "surf3Dread", "surf3Dwrite", "surf1DLayeredread", "surf1DLayeredwrite",
                                                    "surf2DLayeredread", "surf2DLayeredwrite", "surfCubemapread", "surfCubemapwrite"};
        if (kSurf.count(n)) return surfaceAccess(e);
        if (n == "__syncthreads") {
            body(OpControlBarrier, {constU(Scope_Workgroup), constU(Scope_Workgroup),
                                    constU(Sem_AcqRel | Sem_Workgroup | Sem_Uniform)});
            return {0, VK::Void};
        }
        if (n == "__threadfence" || n == "__threadfence_block") {
            body(OpMemoryBarrier, {constU(n == "__threadfence" ? Scope_Device : Scope_Workgroup),
                                   constU(Sem_AcqRel | Sem_Workgroup | Sem_Uniform)});
            return {0, VK::Void};
        }
        if (n.rfind("atomic", 0) == 0) return atomic(e);
        if (Val w; warpIntrinsic(e, w)) return w;

        // A __device__ helper defined in the module.
        for (const auto& kp : mod_.kernels)
            if (kp->name == n && kp->isDeviceCallable() && !kp->isGlobal) return helperCall(*kp, e);

        // Math library.
        struct M { const char* name; uint32_t inst; int arity; bool f64ok; };
        static const M kMath[] = {
            {"sqrt", G_Sqrt, 1, true}, {"rsqrt", G_InverseSqrt, 1, true}, {"fabs", G_FAbs, 1, true},
            {"floor", G_Floor, 1, true}, {"ceil", G_Ceil, 1, true}, {"trunc", G_Trunc, 1, true},
            {"rint", G_RoundEven, 1, true}, {"nearbyint", G_RoundEven, 1, true},
            {"fmin", G_NMin, 2, true}, {"fmax", G_NMax, 2, true}, {"fma", G_Fma, 3, true},
            {"exp", G_Exp, 1, false}, {"exp2", G_Exp2, 1, false}, {"log", G_Log, 1, false},
            {"log2", G_Log2, 1, false}, {"sin", G_Sin, 1, false}, {"cos", G_Cos, 1, false},
            {"tan", G_Tan, 1, false}, {"tanh", G_Tanh, 1, false}, {"sinh", G_Sinh, 1, false},
            {"cosh", G_Cosh, 1, false}, {"asin", G_Asin, 1, false}, {"acos", G_Acos, 1, false},
            {"atan", G_Atan, 1, false}, {"atan2", G_Atan2, 2, false}, {"pow", G_Pow, 2, false},
        };
        std::string base = n;
        bool fsuffix = false;
        if (base.size() > 2 && base.compare(0, 2, "__") == 0 &&
            (base == "__expf" || base == "__logf" || base == "__sinf" || base == "__cosf" ||
             base == "__powf" || base == "__exp2f" || base == "__log2f" || base == "__tanf"))
            base = base.substr(2);   // fast intrinsics → the same GLSL.std.450 op
        for (const M& m : kMath) {
            const std::string mn = m.name;
            if (base == mn || base == mn + "f") {
                fsuffix = base != mn;
                if ((int)argc != m.arity) reject(n + " expects " + std::to_string(m.arity) + " arguments");
                std::vector<Val> a;
                for (const auto& x : e.args) a.push_back(rv(*x));
                VK k = VK::F32;
                if (!fsuffix) {
                    k = VK::F32;
                    for (const Val& v : a) if (v.k == VK::F64 || isInt(promote(v.k))) k = VK::F64;
                    bool anyF32 = false;
                    for (const Val& v : a) anyF32 |= v.k == VK::F32;
                    if (anyF32 && k == VK::F64) {
                        bool anyF64 = false;
                        for (const Val& v : a) anyF64 |= v.k == VK::F64;
                        if (!anyF64) k = VK::F32;   // float overloads (CUDA C++ math)
                    }
                }
                if (k == VK::F64 && !m.f64ok)
                    reject(n + " in double precision is not available in GLSL.std.450");
                for (Val& v : a) v = conv(v, k);
                if (m.arity == 1) return ext(m.inst, k, {a[0].id});
                if (m.arity == 2) return ext(m.inst, k, {a[0].id, a[1].id});
                return ext(m.inst, k, {a[0].id, a[1].id, a[2].id});
            }
        }
        if (n == "__fdividef" && argc == 2) {
            const Val a = conv(rv(*e.args[0]), VK::F32), b = conv(rv(*e.args[1]), VK::F32);
            return bin(OpFDiv, VK::F32, a.id, b.id);
        }
        if (n == "__saturatef" && argc == 1) {
            const Val a = conv(rv(*e.args[0]), VK::F32);
            return ext(G_FClamp, VK::F32, {a.id, constF(0.0f), constF(1.0f)});
        }
        if ((n == "min" || n == "max") && argc == 2) {
            Val a = rv(*e.args[0]), b = rv(*e.args[1]);
            const VK k = common(a.k, b.k);
            a = conv(a, k); b = conv(b, k);
            const bool mn = n == "min";
            const uint32_t inst = isFloat(k) ? (mn ? G_NMin : G_NMax)
                                 : !isSigned(k) ? (mn ? G_UMin : G_UMax) : (mn ? G_SMin : G_SMax);
            return ext(inst, k, {a.id, b.id});
        }
        if ((n == "abs") && argc == 1) {
            Val a = rv(*e.args[0]);
            a = conv(a, promote(a.k));
            if (isInt(a.k) && !isSigned(a.k)) return a;
            return ext(isFloat(a.k) ? G_FAbs : G_SAbs, a.k, {a.id});
        }
        if (argc == 1 && (n == "__float2int_rz" || n == "__float2uint_rz" || n == "__float2int_rn" ||
                          n == "__float2int_rd" || n == "__float2int_ru")) {
            Val a = conv(rv(*e.args[0]), VK::F32);
            if (n == "__float2int_rn") a = ext(G_RoundEven, VK::F32, {a.id});
            else if (n == "__float2int_rd") a = ext(G_Floor, VK::F32, {a.id});
            else if (n == "__float2int_ru") a = ext(G_Ceil, VK::F32, {a.id});
            return conv(a, n == "__float2uint_rz" ? VK::U32 : VK::I32);
        }
        if (argc == 1 && (n == "__float_as_int" || n == "__float_as_uint")) {   // reinterpret bits
            const Val a = conv(rv(*e.args[0]), VK::F32);
            return un(OpBitcast, n == "__float_as_int" ? VK::I32 : VK::U32, a.id);
        }
        if (Val hv; halfIntrinsic(e, hv)) return hv;
        if (argc == 1 && n == "__double_as_longlong") {
            const Val a = conv(rv(*e.args[0]), VK::F64);
            return un(OpBitcast, VK::I64, a.id);
        }
        if (argc == 1 && n == "__longlong_as_double") {
            const Val a = conv(rv(*e.args[0]), VK::I64);
            return un(OpBitcast, VK::F64, a.id);
        }
        if (argc == 1 && (n == "__int_as_float" || n == "__uint_as_float")) {
            const Val a = conv(rv(*e.args[0]), n == "__int_as_float" ? VK::I32 : VK::U32);
            return un(OpBitcast, VK::F32, a.id);
        }
        if (argc == 1 && (n == "__int2float_rn" || n == "__uint2float_rn")) {
            Val a = rv(*e.args[0]);
            a = conv(a, n == "__int2float_rn" ? VK::I32 : VK::U32);
            return conv(a, VK::F32);
        }
        reject("call to '" + n + "' is not supported on the GPU tier");
    }

    // ── Warp intrinsics → subgroup operations ──────────────────────────────────
    // The device runs 32-wide subgroups whose lanes are the CUDA warp's lanes (the
    // runtime checks both before it accepts such a kernel), so each intrinsic maps
    // onto the CPU tiers' semantics: an inactive or out-of-segment source lane
    // gives the caller's own value, and mask arguments restrict ballots, votes,
    // reductions and matches to the named lanes.
    void needSubgroups(uint32_t cap) {
        if (emu_) return;
        if (!target_.subgroups)
            reject("warp intrinsics need 32-wide subgroups (" +
                   (target_.subgroupWhy.empty() ? std::string("not available on this device") : target_.subgroupWhy) +
                   ") or their emulation through shared memory, which this kernel's use of them does not reach");
        subgroupCaps_.insert(Cap_GroupNonUniform);
        if (cap) subgroupCaps_.insert(cap);
    }
    // __half intrinsics: a __half value is held as the float it represents; each
    // operation computes in float and rounds to half (as the CPU tiers do).
    bool halfIntrinsic(const Expr& e, Val& out) {
        const std::string& n = e.str;
        const size_t argc = e.args.size();
        auto A = [&](size_t i) { return conv(rv(*e.args[i]), VK::F32); };
        if (argc == 1 && (n == "__float2half" || n == "__float2half_rn")) { out = halfRound(A(0)); return true; }
        if (argc == 1 && n == "__half2float") { out = A(0); return true; }
        static const std::map<std::string, uint16_t> kBin = {
            {"__hadd", OpFAdd}, {"__hsub", OpFSub}, {"__hmul", OpFMul}, {"__hdiv", OpFDiv}};
        if (auto it = kBin.find(n); it != kBin.end() && argc == 2) {
            const Val a = A(0), b = A(1);
            out = halfRound(bin(it->second, VK::F32, a.id, b.id));
            return true;
        }
        if (argc == 2 && (n == "__hmax" || n == "__hmin")) {
            const Val a = A(0), b = A(1);
            out = halfRound(ext(n == "__hmax" ? G_NMax : G_NMin, VK::F32, {a.id, b.id}));
            return true;
        }
        static const std::map<std::string, uint16_t> kCmp = {
            {"__heq", OpFOrdEqual}, {"__hne", OpFUnordNotEqual}, {"__hlt", OpFOrdLessThan},
            {"__hle", OpFOrdLessThanEqual}, {"__hgt", OpFOrdGreaterThan}, {"__hge", OpFOrdGreaterThanEqual}};
        if (auto it = kCmp.find(n); it != kCmp.end() && argc == 2) {
            const Val a = A(0), b = A(1);
            out = conv(bin(it->second, VK::Bool, a.id, b.id), VK::I32);
            return true;
        }
        if (argc == 3 && n == "__hfma") {
            const Val a = A(0), b = A(1), c = A(2);
            out = halfRound(ext(G_Fma, VK::F32, {a.id, b.id, c.id}));
            return true;
        }
        if (argc != 1) return false;
        static const std::map<std::string, uint32_t> kOne = {
            {"hsqrt", G_Sqrt}, {"hrsqrt", G_InverseSqrt}, {"__habs", G_FAbs}, {"hceil", G_Ceil},
            {"hfloor", G_Floor}, {"htrunc", G_Trunc}, {"hrint", G_RoundEven}, {"hexp2", G_Exp2},
            {"hlog2", G_Log2}, {"hsin", G_Sin}, {"hcos", G_Cos}};
        if (n == "__hneg") { out = halfRound(un(OpFNegate, VK::F32, A(0).id)); return true; }
        if (n == "hrcp") { out = halfRound(bin(OpFDiv, VK::F32, constF(1.0f), A(0).id)); return true; }
        if (auto it = kOne.find(n); it != kOne.end()) { out = halfRound(ext(it->second, VK::F32, {A(0).id})); return true; }
        if (n == "hexp" || n == "hexp10") {   // exp2(x · log2 e) / exp2(x · log2 10), as the CPU tiers
            const float k = n == "hexp" ? 1.4426950408889634f : 3.3219280948873623f;
            out = halfRound(ext(G_Exp2, VK::F32, {bin(OpFMul, VK::F32, A(0).id, constF(k)).id}));
            return true;
        }
        if (n == "hlog" || n == "hlog10") {   // log2(x) · ln 2 / log2(x) · log10 2
            const float k = n == "hlog" ? 0.6931471805599453f : 0.3010299956639812f;
            out = halfRound(bin(OpFMul, VK::F32, ext(G_Log2, VK::F32, {A(0).id}).id, constF(k)));
            return true;
        }
        return false;
    }

    // Device printf: one record per call — reserve its words with an atomic add on
    // the buffer's word count, then write the call index and the argument words
    // (dropped whole when the buffer is full, as CUDA drops output past its FIFO).
    Val printfCall(const Expr& e) {
        if (e.args.empty() || e.args[0]->kind != Expr::StrLit)
            reject("printf needs a string-literal format as its first argument");
        SpirvKernel::PrintfCall pc;
        pc.fmt = e.args[0]->str;
        std::vector<Val> words;
        for (size_t i = 1; i < e.args.size(); ++i) {
            const Expr& a = *e.args[i];
            if (a.kind == Expr::StrLit) {   // "%s" of a literal: known on the host
                pc.kinds.push_back(7);
                pc.literals.push_back(a.str);
                continue;
            }
            if (isPointerExpr(a)) reject("printf of a pointer is not supported on the GPU tier");
            Val v = rv(a);
            if (v.k == VK::Bool) v = conv(v, VK::I32);
            switch (v.k) {
                case VK::I32: pc.kinds.push_back(0); words.push_back(v); break;
                case VK::U32: pc.kinds.push_back(1); words.push_back(v); break;
                case VK::F32: pc.kinds.push_back(4); words.push_back(un(OpBitcast, VK::U32, v.id)); break;
                case VK::I64: case VK::U64: case VK::F64: {
                    pc.kinds.push_back(v.k == VK::I64 ? 2 : v.k == VK::U64 ? 3 : 6);
                    for (const Val& w : toWords(v)) words.push_back(w);
                    break;
                }
                default: reject("printf argument of an unsupported type on the GPU tier");
            }
        }
        if (printfBinding_ < 0) {
            printfBinding_ = (int)out_->numBuffers++;
            printfVar_ = newId();
            emit(globals_, OpVariable, {pointer(SC_StorageBuffer, bufferStruct(VK::U32)), printfVar_, SC_StorageBuffer});
            emit(annots_, OpDecorate, {printfVar_, Dec_DescriptorSet, 0});
            emit(annots_, OpDecorate, {printfVar_, Dec_Binding, (uint32_t)printfBinding_});
        }
        const uint32_t callIdx = (uint32_t)out_->printfs.size();
        const size_t nargs = pc.kinds.size();
        out_->printfs.push_back(std::move(pc));
        auto slotPtr = [&](uint32_t idx) {
            const uint32_t p = newId();
            body(OpAccessChain, {pointer(SC_StorageBuffer, tInt_), p, printfVar_, constU(0), idx});
            return p;
        };
        const uint32_t n = (uint32_t)words.size() + 1;
        const uint32_t base = newId();
        body(OpAtomicIAdd, {tInt_, base, slotPtr(constU(0)), constU(Scope_Device), constU(0), constU(n)});
        // room: words 1 .. capacity-1 hold records (the buffer's word count is a push-free
        // spec: the host sizes it, and the record must end inside it)
        const uint32_t lenId = newId();
        body(OpArrayLength, {tInt_, lenId, printfVar_, 0});
        const Val end = bin(OpIAdd, VK::U32, base, constU(n + 1));   // +1: word 0 is the count
        const Val fits = bin(OpULessThanEqual, VK::Bool, end.id, lenId);
        const uint32_t write = newId(), merge = newId();
        body(OpSelectionMerge, {merge, 0});
        body(OpBranchConditional, {fits.id, write, merge});
        label(write);
        const Val first = bin(OpIAdd, VK::U32, base, constU(1));
        body(OpStore, {slotPtr(first.id), constU(callIdx + 1)});   // 0: a record never written
        for (size_t j = 0; j < words.size(); ++j)
            body(OpStore, {slotPtr(bin(OpIAdd, VK::U32, first.id, constU((uint32_t)j + 1)).id), words[j].id});
        branch(merge);
        label(merge);
        return {constU((uint32_t)nargs), VK::I32};   // CUDA's printf returns the argument count
    }

    // ── Textures ───────────────────────────────────────────────────────────────
    void noContract(const Val& v) { emit(annots_, OpDecorate, {v.id, 42 /*NoContraction*/}); }
    static bool isTextureFetchName(const std::string& n) {
        return n.rfind("tex", 0) == 0 && (n == "tex1D" || n == "tex2D" || n == "tex3D" || n == "tex1Dfetch" ||
                                          n == "tex2DLod" || n == "tex1DLayered" || n == "tex2DLayered" ||
                                          n == "tex2DLayeredLod" || n == "texCubemap" || n == "texCubemapLayered");
    }
    // Kernel parameters passed straight to surf2Dread (first argument) / surf2Dwrite (second).
    std::set<std::string> surfaceParams(const Kernel& k) {
        std::set<std::string> params, out;
        for (const Param& p : k.params) params.insert(p.name);
        std::function<void(const Expr&)> ex = [&](const Expr& e) {
            if (e.kind == Expr::Call && (e.str == "surf2Dread" || e.str == "surf2Dwrite")) {
                const size_t a = e.str == "surf2Dread" ? 0 : 1;
                if (e.args.size() > a && e.args[a]->kind == Expr::Ident && params.count(e.args[a]->str))
                    out.insert(e.args[a]->str);
            }
            for (const auto& a : e.args) if (a) ex(*a);
        };
        std::function<void(const Stmt&)> st = [&](const Stmt& s) {
            if (s.expr) ex(*s.expr);
            if (s.forCond) ex(*s.forCond);
            if (s.forIncr) ex(*s.forIncr);
            if (s.forInit) st(*s.forInit);
            for (const auto& c : s.body) st(*c);
            for (const auto& c : s.elseBody) st(*c);
        };
        for (const auto& s : k.body) st(*s);
        return out;
    }
    // surf2Dread<float>(s, x, y) / surf2Dwrite(v, s, x, y), as TextureManager: element
    // (x, y) of a width × height surface, converted from / to float by its element type;
    // outside the surface a read gives 0 and a write does nothing.
    Val surfaceAccess(const Expr& e) {
        const std::string& n = e.str;
        const bool write = n == "surf2Dwrite";
        if (!write && n != "surf2Dread") reject(n + " is not supported on the GPU tier (surf2Dread / surf2Dwrite are)");
        if (e.args.size() != (write ? 4u : 3u)) reject(n + ": wrong number of arguments");
        const Expr& h = *e.args[write ? 1 : 0];
        if (h.kind != Expr::Ident || !surfParams_.count(h.str)) reject(n + ": the surface must be a kernel parameter on the GPU tier");
        if (!write && !e.targs.empty() && !(e.targs[0].isType && e.targs[0].type.ptr == 0 && e.targs[0].type.base == Type::Float))
            reject("surf2Dread<…> other than <float> is not supported on the GPU tier");
        const TexParam& t = surfParams_.at(h.str);
        auto pw = [&](uint32_t i) {
            const uint32_t p = newId();
            body(OpAccessChain, {pointer(SC_PushConstant, tInt_), p, pcVar_, constU(t.member + i)});
            const uint32_t id = newId();
            body(OpLoad, {tInt_, id, p});
            return Val{id, VK::I32};
        };
        const Val value = write ? conv(rv(*e.args[0]), VK::F32) : Val{};
        const Val x = conv(rv(*e.args[write ? 2 : 1]), VK::I32), y = conv(rv(*e.args[write ? 3 : 2]), VK::I32);
        const Val w = pw(0), hh = pw(1), esize = pw(2), type = pw(3), base = pw(4);
        auto ieq = [&](Val a, uint32_t c) { return bin(OpIEqual, VK::Bool, a.id, constU(c)); };
        const Val inside = bin(OpLogicalAnd, VK::Bool,
            bin(OpLogicalAnd, VK::Bool, bin(OpSGreaterThanEqual, VK::Bool, x.id, constU(0)).id,
                bin(OpSLessThan, VK::Bool, x.id, w.id).id).id,
            bin(OpLogicalAnd, VK::Bool, bin(OpSGreaterThanEqual, VK::Bool, y.id, constU(0)).id,
                bin(OpSLessThan, VK::Bool, y.id, hh.id).id).id);
        const Val lin = bin(OpIAdd, VK::I32, bin(OpIMul, VK::I32, y.id, w.id).id, x.id);
        // the elements start `base` bytes into the buffer (where the host bound it)
        const Val byte = bin(OpIAdd, VK::U32, base.id,
                             select(inside, bin(OpIMul, VK::U32, lin.id, esize.id), Val{constU(0), VK::U32}).id);
        const Val word = bin(OpShiftRightLogical, VK::U32, byte.id, constU(2));
        const Val sh = bin(OpIMul, VK::U32, bin(OpBitwiseAnd, VK::U32, byte.id, constU(3)).id, constU(8));
        const uint32_t wp = newId();
        body(OpAccessChain, {pointer(SC_StorageBuffer, tInt_), wp, t.var, constU(0), word.id});
        if (!write) {
            const uint32_t wv = newId();
            body(OpLoad, {tInt_, wv, wp});
            const Val f = bin(OpShiftRightLogical, VK::U32, wv, sh.id);
            const Val u16 = bin(OpBitwiseAnd, VK::U32, f.id, constU(0xffff)), u8 = bin(OpBitwiseAnd, VK::U32, f.id, constU(0xff));
            Val v = un(OpBitcast, VK::F32, wv);
            const std::pair<uint32_t, Val> byType[] = {
                {2, halfBitsToF32(u16)}, {3, un(OpConvertSToF, VK::F32, wrapNarrow(f, 1, true).id)},
                {4, un(OpConvertSToF, VK::F32, wrapNarrow(f, 2, true).id)}, {5, un(OpConvertSToF, VK::F32, wv)},
                {6, un(OpConvertUToF, VK::F32, u8.id)}, {7, un(OpConvertUToF, VK::F32, u16.id)},
                {8, un(OpConvertUToF, VK::F32, wv)}};
            for (const auto& bt : byType) v = select(ieq(type, bt.first), bt.second, v);
            return select(inside, v, Val{constF(0.0f), VK::F32});
        }
        if (t.param >= 0) written_.insert(t.param);
        // float → the element's bits: half rounds to nearest even; integers truncate toward
        // zero through a 32-bit integer (as the host's static_cast does for in-range values),
        // unsigned 32-bit values at or above 2^31 convert unsigned
        const Val asInt = un(OpConvertFToS, VK::I32, value.id);
        const Val big = bin(OpFOrdGreaterThanEqual, VK::Bool, value.id, constF(2147483648.0f));
        const Val asU32 = select(big, un(OpConvertFToU, VK::U32, value.id), Val{asInt.id, VK::U32});
        Val bits = un(OpBitcast, VK::U32, value.id);
        bits = select(ieq(type, 2), f32ToHalfBits(value), bits);
        for (uint32_t ty : {3u, 4u, 5u, 6u, 7u}) bits = select(ieq(type, ty), Val{asInt.id, VK::U32}, bits);
        bits = select(ieq(type, 8), asU32, bits);
        // the element's mask within its word (a whole word for 4-byte elements)
        const Val fieldMask = select(bin(OpUGreaterThanEqual, VK::Bool, esize.id, constU(4)), Val{constU(0xffffffffu), VK::U32},
                                     select(ieq(esize, 2), Val{constU(0xffffu), VK::U32}, Val{constU(0xffu), VK::U32}));
        const Val mask = bin(OpShiftLeftLogical, VK::U32, fieldMask.id, sh.id);
        const Val put = bin(OpShiftLeftLogical, VK::U32, bin(OpBitwiseAnd, VK::U32, bits.id, fieldMask.id).id, sh.id);
        const uint32_t doW = newId(), merge = newId();
        body(OpSelectionMerge, {merge, 0});
        body(OpBranchConditional, {inside.id, doW, merge});
        label(doW);
        const uint32_t scope = constU(Scope_Device), sem = constU(0);
        body(OpAtomicAnd, {tInt_, newId(), wp, scope, sem, un(OpNot, VK::U32, mask.id).id});
        body(OpAtomicOr, {tInt_, newId(), wp, scope, sem, put.id});
        branch(merge);
        label(merge);
        return {constU(0), VK::I32};
    }
    // Kernel parameters passed straight to a texture fetch.
    std::set<std::string> textureParams(const Kernel& k) {
        std::set<std::string> params, out;
        for (const Param& p : k.params) params.insert(p.name);
        std::function<void(const Expr&)> ex = [&](const Expr& e) {
            if (e.kind == Expr::Call && isTextureFetchName(e.str) && !e.args.empty() &&
                e.args[0]->kind == Expr::Ident && params.count(e.args[0]->str))
                out.insert(e.args[0]->str);
            for (const auto& a : e.args) if (a) ex(*a);
        };
        std::function<void(const Stmt&)> st = [&](const Stmt& s) {
            if (s.expr) ex(*s.expr);
            if (s.forCond) ex(*s.forCond);
            if (s.forIncr) ex(*s.forIncr);
            if (s.forInit) st(*s.forInit);
            for (const auto& c : s.body) st(*c);
            for (const auto& c : s.elseBody) st(*c);
        };
        for (const auto& s : k.body) st(*s);
        return out;
    }
    // The texture's texel (x, y, z) after its address mode, as float: TextureManager::
    // sampleTexel (border colour outside a BORDER texture, element types as
    // readElementValue: integers converted exactly, half decoded).
    // channel ≥ 0: that channel of the texel, 0 if the texture does not have it
    // (TextureManager::sample).
    Val texel(const TexParam& t, Val x, Val y, Val z, int channel = -1, Val layer = Val{}) {
        auto pw = [&](uint32_t i) { return texWord(t, i); };
        const Val w = pw(0), h = pw(1), d = pw(2), esize = pw(3), type = pw(4), mode = pw(5), border = pw(8);
        auto ieq = [&](Val a, uint32_t c) { return bin(OpIEqual, VK::Bool, a.id, constU(c)); };
        auto addr = [&](Val c, Val size, Val& outside) {
            const Val one = {constU(1), VK::I32};
            const Val last = bin(OpISub, VK::I32, size.id, one.id);
            const Val clamp = ext(G_SMax, VK::I32, {ext(G_SMin, VK::I32, {c.id, last.id}).id, constU(0)});
            Val wrap = bin(OpSRem, VK::I32, c.id, size.id);
            wrap = select(bin(OpSLessThan, VK::Bool, wrap.id, constU(0)), bin(OpIAdd, VK::I32, wrap.id, size.id), wrap);
            // mirror: reflect negatives, then fold the period 2·size
            Val m = select(bin(OpSLessThan, VK::Bool, c.id, constU(0)),
                           bin(OpISub, VK::I32, bin(OpISub, VK::I32, constU(0), c.id).id, one.id), c);   // -(c + 1)
            const Val period = bin(OpIMul, VK::I32, size.id, constU(2));
            m = bin(OpSRem, VK::I32, m.id, period.id);
            m = select(bin(OpSGreaterThanEqual, VK::Bool, m.id, size.id),
                       bin(OpISub, VK::I32, bin(OpISub, VK::I32, period.id, m.id).id, one.id), m);
            m = ext(G_SMax, VK::I32, {ext(G_SMin, VK::I32, {m.id, last.id}).id, constU(0)});
            const Val out = bin(OpLogicalOr, VK::Bool, bin(OpSLessThan, VK::Bool, c.id, constU(0)).id,
                                bin(OpSGreaterThanEqual, VK::Bool, c.id, size.id).id);
            outside = bin(OpLogicalOr, VK::Bool, outside.id, bin(OpLogicalAnd, VK::Bool, ieq(mode, 3).id, out.id).id);
            Val r = select(ieq(mode, 1), wrap, clamp);
            r = select(ieq(mode, 2), m, r);
            return select(ieq(mode, 3), c, r);   // BORDER: in range (else `outside`)
        };
        Val outside{constBool(false), VK::Bool};
        const Val rx = addr(x, w, outside), ry = addr(y, h, outside);
        // a layered fetch: the layer's w·h block, no addressing in z (sampleLayer2D)
        const Val rz = layer.id ? layer : addr(z, d, outside);
        const Val lin = bin(OpIAdd, VK::I32, bin(OpIMul, VK::I32, bin(OpIAdd, VK::I32,
                                     bin(OpIMul, VK::I32, rz.id, h.id).id, ry.id).id, w.id).id, rx.id);
        Val byte = bin(OpIMul, VK::U32, lin.id, esize.id);
        Val has{constBool(true), VK::Bool};
        if (channel > 0) {   // the channel's bytes: 1 (INT8, UINT8), 2 (FP16, INT16, UINT16), 8 (FLOAT64), else 4
            Val bytes{constU(4), VK::U32};
            for (uint32_t ty : {3u, 6u}) bytes = select(ieq(type, ty), Val{constU(1), VK::U32}, bytes);
            for (uint32_t ty : {2u, 4u, 7u}) bytes = select(ieq(type, ty), Val{constU(2), VK::U32}, bytes);
            bytes = select(ieq(type, 1), Val{constU(8), VK::U32}, bytes);
            const Val at = bin(OpIMul, VK::U32, bytes.id, constU((uint32_t)channel));
            has = bin(OpUGreaterThanEqual, VK::Bool, esize.id, bin(OpIAdd, VK::U32, at.id, bytes.id).id);
            byte = select(has, bin(OpIAdd, VK::U32, byte.id, at.id), byte);
        }
        // stay inside the uploaded texels for the outside (border) case
        const Val safeByte = select(outside, Val{constU(0), VK::U32}, byte);
        const uint32_t wp = newId();
        body(OpAccessChain, {pointer(SC_StorageBuffer, tInt_), wp, t.var, constU(0),
                             bin(OpShiftRightLogical, VK::U32, safeByte.id, constU(2)).id});
        const uint32_t word = newId();
        body(OpLoad, {tInt_, word, wp});
        const Val sh = bin(OpIMul, VK::U32, bin(OpBitwiseAnd, VK::U32, safeByte.id, constU(3)).id, constU(8));
        const Val f = bin(OpShiftRightLogical, VK::U32, word, sh.id);
        const Val u16 = bin(OpBitwiseAnd, VK::U32, f.id, constU(0xffff)), u8 = bin(OpBitwiseAnd, VK::U32, f.id, constU(0xff));
        const Val vF32 = un(OpBitcast, VK::F32, word);
        const Val vF16 = halfBitsToF32(u16);
        const Val vI8 = un(OpConvertSToF, VK::F32, wrapNarrow(f, 1, true).id);
        const Val vI16 = un(OpConvertSToF, VK::F32, wrapNarrow(f, 2, true).id);
        const Val vI32 = un(OpConvertSToF, VK::F32, word);
        const Val vU8 = un(OpConvertUToF, VK::F32, u8.id), vU16 = un(OpConvertUToF, VK::F32, u16.id);
        const Val vU32 = un(OpConvertUToF, VK::F32, word);
        // TextureElementType: FLOAT32, FLOAT64 (where the device has shaderFloat64; else
        // declined at launch), FP16, INT8, INT16, INT32, UINT8, UINT16, UINT32
        Val v = vF32;
        if (target_.float64) {   // a double texel: its two words, rounded to float
            const uint32_t wp2 = newId();
            body(OpAccessChain, {pointer(SC_StorageBuffer, tInt_), wp2, t.var, constU(0),
                                 bin(OpIAdd, VK::U32, bin(OpShiftRightLogical, VK::U32, safeByte.id, constU(2)).id, constU(1)).id});
            const uint32_t hiW = newId();
            body(OpLoad, {tInt_, hiW, wp2});
            const Val d = fromWords({{word, VK::U32}, {hiW, VK::U32}}, VK::F64);
            v = select(ieq(type, 1), conv(d, VK::F32), v);
        }
        const std::pair<uint32_t, Val> byType[] = {{2, vF16}, {3, vI8}, {4, vI16}, {5, vI32}, {6, vU8}, {7, vU16}, {8, vU32}};
        for (const auto& bt : byType) v = select(ieq(type, bt.first), bt.second, v);
        if (channel != 3 && !target_.exactMath) {   // sRGB decode of 8/16-bit unsigned texels (flags bit 1), as readElementValue
            auto pw = [&](uint32_t i) { return texWord(t, i); };
            const Val srgb = bin(OpINotEqual, VK::Bool, bin(OpBitwiseAnd, VK::U32, pw(7).id, constU(2)).id, constU(0));
            auto decode = [&](Val raw, float scale) {
                const Val x = bin(OpFDiv, VK::F32, raw.id, constF(scale));
                const Val low = bin(OpFDiv, VK::F32, x.id, constF(12.92f));
                const Val high = ext(G_Pow, VK::F32, {bin(OpFDiv, VK::F32, bin(OpFAdd, VK::F32, x.id, constF(0.055f)).id,
                                                          constF(1.055f)).id, constF(2.4f)});
                const Val lin = select(bin(OpFOrdLessThanEqual, VK::Bool, x.id, constF(0.04045f)), low, high);
                return bin(OpFMul, VK::F32, lin.id, constF(scale));
            };
            v = select(bin(OpLogicalAnd, VK::Bool, srgb.id, ieq(type, 6).id), decode(vU8, 255.0f), v);
            v = select(bin(OpLogicalAnd, VK::Bool, srgb.id, ieq(type, 7).id), decode(vU16, 65535.0f), v);
        }
        v = select(outside, un(OpBitcast, VK::F32, border.id), v);
        return channel > 0 ? select(has, v, Val{constF(0.0f), VK::F32}) : v;
    }
    // `V v = tex1D/2D/3D<V>(t, …)` (a float2/float4/int4… fetch): each member is the
    // TextureManager::tex*Chan channel: the nearest texel, or the 2/4/8 neighbours blended
    // in float under linear filtering.
    std::vector<Val> textureFetchVec(const Expr& e, const SLay& L) {
        const std::string& n = e.str;
        if (e.args.empty() || e.args[0]->kind != Expr::Ident || !texParams_.count(e.args[0]->str))
            reject(n + ": the texture must be a kernel parameter on the GPU tier");
        const size_t want = n == "tex1D" ? 2 : n == "tex2D" ? 3 : n == "tex3D" ? 4 : 0;
        if (!want) reject(n + "<" + L.name + "> is not supported on the GPU tier (tex1D/2D/3D are)");
        if (e.args.size() != want) reject(n + ": wrong number of arguments");
        const TexParam& t = texParams_.at(e.args[0]->str);
        const uint32_t dims = (uint32_t)want - 1;
        auto pw = [&](uint32_t i) { return texWord(t, i); };
        Val c[3];
        for (uint32_t i = 0; i < dims; ++i) c[i] = conv(rv(*e.args[1 + i]), VK::F32);
        const Val norm = bin(OpINotEqual, VK::Bool, bin(OpBitwiseAnd, VK::U32, pw(7).id, constU(1)).id, constU(0));
        for (uint32_t i = 0; i < dims; ++i)
            c[i] = select(norm, bin(OpFMul, VK::F32, c[i].id, un(OpConvertSToF, VK::F32, pw(i).id).id), c[i]);
        auto ifloor = [&](Val f) { return conv(ext(G_Floor, VK::F32, {f.id}), VK::I32); };
        const Val zero{constU(0), VK::I32};
        Val pi[3] = {zero, zero, zero};
        for (uint32_t i = 0; i < dims; ++i) pi[i] = ifloor(c[i]);
        Val i0[3] = {zero, zero, zero}, fr[3];
        for (uint32_t i = 0; i < dims; ++i) {
            const Val fc = bin(OpFSub, VK::F32, c[i].id, constF(0.5f));
            i0[i] = ifloor(fc);
            fr[i] = bin(OpFSub, VK::F32, fc.id, un(OpConvertSToF, VK::F32, i0[i].id).id);
        }
        const Val point = bin(OpIEqual, VK::Bool, pw(6).id, constU(0));
        std::vector<Val> vals;
        for (uint32_t m = 0; m < L.names.size(); ++m) {
            auto at = [&](uint32_t dx, uint32_t dy, uint32_t dz) {
                auto off = [&](uint32_t i, uint32_t d) { return d ? bin(OpIAdd, VK::I32, i0[i].id, constU(1)) : i0[i]; };
                return texel(t, off(0, dx), dims > 1 ? off(1, dy) : zero, dims > 2 ? off(2, dz) : zero, (int)m);
            };
            auto lerp = [&](Val a, Val b, Val f) {
                const Val l = bin(OpFMul, VK::F32, a.id, bin(OpFSub, VK::F32, constF(1.0f), f.id).id);
                const Val r = bin(OpFMul, VK::F32, b.id, f.id);
                const Val sum = bin(OpFAdd, VK::F32, l.id, r.id);
                noContract(l); noContract(r); noContract(sum);
                return sum;
            };
            auto row = [&](uint32_t dy, uint32_t dz) { return lerp(at(0, dy, dz), at(1, dy, dz), fr[0]); };
            auto plane = [&](uint32_t dz) { return dims > 1 ? lerp(row(0, dz), row(1, dz), fr[1]) : row(0, dz); };
            const Val lin = dims > 2 ? lerp(plane(0), plane(1), fr[2]) : plane(0);
            vals.push_back(select(point, texel(t, pi[0], pi[1], pi[2], (int)m), lin));
        }
        return vals;
    }
    // x / y rounded to nearest even, as the host's float division (OpFDiv is only
    // accurate to 2.5 ulp on Vulkan): in double where the device has it (exact: double
    // holds more than twice float's bits), else by choosing, among the approximate
    // quotient and its neighbours, the one whose product with y is closest to x —
    // products and differences evaluated exactly (Veltkamp split, two-product).
    Val divRN(Val x, Val y) {
        if (target_.float64)
            return conv(bin(OpFDiv, VK::F64, conv(x, VK::F64).id, conv(y, VK::F64).id), VK::F32);
        auto mul = [&](Val a, Val b) { const Val r = bin(OpFMul, VK::F32, a.id, b.id); noContract(r); return r; };
        auto add = [&](Val a, Val b) { const Val r = bin(OpFAdd, VK::F32, a.id, b.id); noContract(r); return r; };
        auto sub = [&](Val a, Val b) { const Val r = bin(OpFSub, VK::F32, a.id, b.id); noContract(r); return r; };
        auto split = [&](Val a, Val& hi, Val& lo) {   // a = hi + lo, 12 bits each
            const Val c = mul(Val{constF(4097.0f), VK::F32}, a);
            hi = sub(c, sub(c, a));
            lo = sub(a, hi);
        };
        Val yh, yl;
        split(y, yh, yl);
        // |c·y − x| exactly enough to compare neighbours: c·y = p + e (two-product)
        auto resid = [&](Val c) {
            Val ch, cl;
            split(c, ch, cl);
            const Val p = mul(c, y);
            const Val e = add(add(add(sub(mul(ch, yh), p), mul(ch, yl)), mul(cl, yh)), mul(cl, yl));
            return ext(G_FAbs, VK::F32, {add(sub(p, x), e).id});
        };
        const Val q0 = bin(OpFDiv, VK::F32, x.id, y.id);
        const Val bits = un(OpBitcast, VK::I32, q0.id);
        Val best = q0, bestR = resid(q0);
        for (int d : {-2, -1, 1, 2}) {   // neighbouring floats (same sign; q0 not 0/inf in use)
            const Val c = un(OpBitcast, VK::F32, bin(OpIAdd, VK::I32, bits.id, constU((uint32_t)d)).id);
            const Val r = resid(c);
            // closer, or as close with an even mantissa (ties to even)
            const Val even = bin(OpIEqual, VK::Bool, bin(OpBitwiseAnd, VK::U32,
                                 bin(OpIAdd, VK::I32, bits.id, constU((uint32_t)d)).id, constU(1)).id, constU(0));
            const Val better = bin(OpLogicalOr, VK::Bool, bin(OpFOrdLessThan, VK::Bool, r.id, bestR.id).id,
                                   bin(OpLogicalAnd, VK::Bool, bin(OpFOrdEqual, VK::Bool, r.id, bestR.id).id, even.id).id);
            best = select(better, c, best);
            bestR = select(better, r, bestR);
        }
        // zero, infinities and NaN keep the plain quotient
        const Val finiteNZ = bin(OpLogicalAnd, VK::Bool,
            bin(OpFOrdLessThan, VK::Bool, ext(G_FAbs, VK::F32, {q0.id}).id, constF(3.0e38f)).id,
            bin(OpFOrdGreaterThan, VK::Bool, ext(G_FAbs, VK::F32, {q0.id}).id, constF(1.0e-30f)).id);
        return select(finiteNZ, best, q0);
    }
    // TextureManager::sampleLayer2D: (sx, sy) in texel space of layer `layer` (clamped to
    // the texture's layers), nearest or a float bilinear blend.
    // No `sy` (Val{}): a layer is one row, interpolated along x only (blending in a second row with
    // weight 0 would turn an infinite texel into a NaN).
    Val sampleLayer2D(const TexParam& t, Val sx, Val sy, Val layer) {
        auto pw = [&](uint32_t i) { return texWord(t, i); };
        const Val L = ext(G_SMax, VK::I32, {pw(9).id, constU(1)});
        layer = ext(G_SMax, VK::I32, {ext(G_SMin, VK::I32, {layer.id, bin(OpISub, VK::I32, L.id, constU(1)).id}).id, constU(0)});
        auto ifloor = [&](Val f) { return conv(ext(G_Floor, VK::F32, {f.id}), VK::I32); };
        const Val zero{constU(0), VK::I32};
        const Val point = texel(t, ifloor(sx), sy.id ? ifloor(sy) : zero, zero, -1, layer);
        const Val fx = bin(OpFSub, VK::F32, sx.id, constF(0.5f));
        const Val x0 = ifloor(fx), x1 = bin(OpIAdd, VK::I32, x0.id, constU(1));
        const Val frX = bin(OpFSub, VK::F32, fx.id, un(OpConvertSToF, VK::F32, x0.id).id);
        auto lerp = [&](Val a, Val b, Val f) {
            const Val l = bin(OpFMul, VK::F32, a.id, bin(OpFSub, VK::F32, constF(1.0f), f.id).id);
            const Val rr = bin(OpFMul, VK::F32, b.id, f.id);
            const Val sum = bin(OpFAdd, VK::F32, l.id, rr.id);
            noContract(l); noContract(rr); noContract(sum);
            return sum;
        };
        auto row = [&](Val y) { return lerp(texel(t, x0, y, zero, -1, layer), texel(t, x1, y, zero, -1, layer), frX); };
        Val bl;
        if (sy.id) {
            const Val fy = bin(OpFSub, VK::F32, sy.id, constF(0.5f));
            const Val y0 = ifloor(fy), y1 = bin(OpIAdd, VK::I32, y0.id, constU(1));
            const Val frY = bin(OpFSub, VK::F32, fy.id, un(OpConvertSToF, VK::F32, y0.id).id);
            const Val top = row(y0), bottom = row(y1);
            bl = lerp(top, bottom, frY);
        } else {
            bl = row(zero);
        }
        return select(bin(OpIEqual, VK::Bool, pw(6).id, constU(0)), point, bl);
    }
    // Word `i` of a texture's descriptor, which the launch appends to its texel buffer at
    // the word index held in its push constant (descriptors in push constants would
    // overflow the 128 guaranteed bytes with a few textures).
    Val texWord(const TexParam& t, uint32_t i) {
        const uint32_t p = newId();
        body(OpAccessChain, {pointer(SC_PushConstant, tInt_), p, pcVar_, constU(t.member)});
        const uint32_t base = newId();
        body(OpLoad, {tInt_, base, p});
        const uint32_t q = newId();
        body(OpAccessChain, {pointer(SC_StorageBuffer, tInt_), q, t.var, constU(0), bin(OpIAdd, VK::U32, base, constU(i)).id});
        const uint32_t id = newId();
        body(OpLoad, {tInt_, id, q});
        return Val{id, VK::I32};
    }
    // A float texel of a mip chain: TextureManager's level views — the level's
    // width/height (≥ 1), the texture's address mode, the border colour outside —
    // at float index `base` (+ level offset from the header) of the uploaded chain.
    Val mipTexel(const TexParam& t, Val lvl, Val layerFloats, Val x, Val y, Val& lw, Val& lh) {
        auto pw = [&](uint32_t i) { return texWord(t, i); };
        auto word = [&](Val idx) {
            const uint32_t p = newId();
            body(OpAccessChain, {pointer(SC_StorageBuffer, tInt_), p, t.var, constU(0), idx.id});
            const uint32_t id = newId();
            body(OpLoad, {tInt_, id, p});
            return Val{id, VK::U32};
        };
        lw = ext(G_SMax, VK::I32, {bin(OpShiftRightLogical, VK::U32, pw(0).id, lvl.id).id, constU(1)});
        lh = ext(G_SMax, VK::I32, {bin(OpShiftRightLogical, VK::U32, pw(1).id, lvl.id).id, constU(1)});
        const Val mode = pw(5);
        Val outside{constBool(false), VK::Bool};
        const Val rx = addrMode(x, lw, mode, outside), ry = addrMode(y, lh, mode, outside);
        const Val levelOff = word(bin(OpIAdd, VK::U32, pw(11).id, lvl.id));
        Val idx = bin(OpIAdd, VK::U32, bin(OpIAdd, VK::U32, levelOff.id, layerFloats.id).id,
                      bin(OpIAdd, VK::U32, bin(OpIMul, VK::U32, ry.id, lw.id).id, rx.id).id);
        idx = select(outside, Val{constU(0), VK::U32}, idx);
        const Val v = un(OpBitcast, VK::F32, word(idx).id);
        return select(outside, un(OpBitcast, VK::F32, pw(8).id), v);
    }
    // TextureManager::applyAddressMode (clamp / wrap / mirror / border), noting in
    // `outside` a coordinate outside a border-mode texture.
    Val addrMode(Val c, Val size, Val mode, Val& outside) {
        auto ieq = [&](Val a, uint32_t k) { return bin(OpIEqual, VK::Bool, a.id, constU(k)); };
        const Val one = {constU(1), VK::I32};
        const Val last = bin(OpISub, VK::I32, size.id, one.id);
        const Val clamp = ext(G_SMax, VK::I32, {ext(G_SMin, VK::I32, {c.id, last.id}).id, constU(0)});
        Val wrap = bin(OpSRem, VK::I32, c.id, size.id);
        wrap = select(bin(OpSLessThan, VK::Bool, wrap.id, constU(0)), bin(OpIAdd, VK::I32, wrap.id, size.id), wrap);
        Val m = select(bin(OpSLessThan, VK::Bool, c.id, constU(0)),
                       bin(OpISub, VK::I32, bin(OpISub, VK::I32, constU(0), c.id).id, one.id), c);
        const Val period = bin(OpIMul, VK::I32, size.id, constU(2));
        m = bin(OpSRem, VK::I32, m.id, period.id);
        m = select(bin(OpSGreaterThanEqual, VK::Bool, m.id, size.id),
                   bin(OpISub, VK::I32, bin(OpISub, VK::I32, period.id, m.id).id, one.id), m);
        m = ext(G_SMax, VK::I32, {ext(G_SMin, VK::I32, {m.id, last.id}).id, constU(0)});
        const Val out = bin(OpLogicalOr, VK::Bool, bin(OpSLessThan, VK::Bool, c.id, constU(0)).id,
                            bin(OpSGreaterThanEqual, VK::Bool, c.id, size.id).id);
        outside = bin(OpLogicalOr, VK::Bool, outside.id, bin(OpLogicalAnd, VK::Bool, ieq(mode, 3).id, out.id).id);
        Val r = select(ieq(mode, 1), wrap, clamp);
        r = select(ieq(mode, 2), m, r);
        return select(ieq(mode, 3), c, r);
    }
    // tex2DLod / tex2DLayeredLod on a mip chain, as TextureManager: the LOD clamped to
    // the levels, its two levels sampled bilinearly and blended (tex2DLod in double
    // where available, with its early-out for a blend under 1e−5; the layered form in
    // float through its point/bilinear filter).
    Val mipLod(const TexParam& t, Val x, Val y, Val lod, bool layered, Val layer) {
        auto pw = [&](uint32_t i) { return texWord(t, i); };
        auto fsub = [&](Val a, Val b) { const Val r = bin(OpFSub, VK::F32, a.id, b.id); noContract(r); return r; };
        auto fmul = [&](Val a, Val b) { const Val r = bin(OpFMul, VK::F32, a.id, b.id); noContract(r); return r; };
        auto fadd = [&](Val a, Val b) { const Val r = bin(OpFAdd, VK::F32, a.id, b.id); noContract(r); return r; };
        auto ifloor = [&](Val f) { return conv(ext(G_Floor, VK::F32, {f.id}), VK::I32); };
        const Val mips = pw(12);
        const Val norm = bin(OpINotEqual, VK::Bool, bin(OpBitwiseAnd, VK::U32, pw(7).id, constU(1)).id, constU(0));
        const Val maxL = un(OpConvertSToF, VK::F32, bin(OpISub, VK::I32, mips.id, constU(1)).id);
        const Val clod = ext(G_NMax, VK::F32, {constF(0.0f), ext(G_NMin, VK::F32, {lod.id, maxL.id}).id});
        const Val l0 = ifloor(clod);
        const Val l1 = ext(G_SMin, VK::I32, {bin(OpIAdd, VK::I32, l0.id, constU(1)).id, bin(OpISub, VK::I32, mips.id, constU(1)).id});
        const Val blend = fsub(clod, un(OpConvertSToF, VK::F32, l0.id));
        Val layerFloats{constU(0), VK::U32};
        if (layered) {
            const Val L = ext(G_SMax, VK::I32, {pw(9).id, constU(1)});
            const Val lay = ext(G_SMax, VK::I32, {ext(G_SMin, VK::I32, {layer.id, bin(OpISub, VK::I32, L.id, constU(1)).id}).id, constU(0)});
            // the layer stride (floats) follows the level offsets in the header
            const uint32_t sp = newId();
            body(OpAccessChain, {pointer(SC_StorageBuffer, tInt_), sp, t.var, constU(0), bin(OpIAdd, VK::U32, pw(11).id, mips.id).id});
            const uint32_t stride = newId();
            body(OpLoad, {tInt_, stride, sp});
            layerFloats = bin(OpIMul, VK::U32, lay.id, stride);
        }
        const VK bk = (!layered && target_.float64) ? VK::F64 : VK::F32;
        auto lerp = [&](Val a, Val b, Val f) {
            a = conv(a, bk); b = conv(b, bk); f = conv(f, bk);
            const Val l = bin(OpFMul, bk, a.id, bin(OpFSub, bk, constOf(bk, 1.0).id, f.id).id);
            const Val r = bin(OpFMul, bk, b.id, f.id);
            const Val sum = bin(OpFAdd, bk, l.id, r.id);
            noContract(l); noContract(r); noContract(sum);
            return sum;
        };
        const Val wf = un(OpConvertSToF, VK::F32, pw(0).id), hf = un(OpConvertSToF, VK::F32, pw(1).id);
        auto sampleLevel = [&](Val lvl) {
            Val lw, lh;
            mipTexel(t, lvl, layerFloats, Val{constU(0), VK::I32}, Val{constU(0), VK::I32}, lw, lh);   // the level's size
            const Val lwf = un(OpConvertSToF, VK::F32, lw.id), lhf = un(OpConvertSToF, VK::F32, lh.id);
            Val sx, sy;
            if (layered) {   // nx·lw with nx = x / W (texel coordinates) or x (normalized)
                const Val nx = select(norm, x, divRN(x, wf)), ny = select(norm, y, divRN(y, hf));
                sx = fmul(nx, lwf); sy = fmul(ny, lhf);
            } else {         // normalized: x·lw; texel coordinates: x / 2^lvl (exact)
                const Val inv = un(OpBitcast, VK::F32, bin(OpShiftLeftLogical, VK::U32,
                                   bin(OpISub, VK::I32, constU(127), lvl.id).id, constU(23)).id);   // 2^−lvl
                sx = select(norm, fmul(x, lwf), fmul(x, inv));
                sy = select(norm, fmul(y, lhf), fmul(y, inv));
            }
            const Val fx = fsub(sx, Val{constF(0.5f), VK::F32}), fy = fsub(sy, Val{constF(0.5f), VK::F32});
            const Val x0 = ifloor(fx), y0 = ifloor(fy);
            const Val frX = fsub(fx, un(OpConvertSToF, VK::F32, x0.id)), frY = fsub(fy, un(OpConvertSToF, VK::F32, y0.id));
            auto at = [&](Val px, Val py) { Val a, b; return mipTexel(t, lvl, layerFloats, px, py, a, b); };
            const Val x1 = bin(OpIAdd, VK::I32, x0.id, constU(1)), y1 = bin(OpIAdd, VK::I32, y0.id, constU(1));
            const Val bil = lerp(lerp(at(x0, y0), at(x1, y0), frX), lerp(at(x0, y1), at(x1, y1), frX), frY);
            if (!layered) return bil;
            // sampleLayer2D: point under POINT filtering
            const Val point = at(ifloor(sx), ifloor(sy));
            return select(bin(OpIEqual, VK::Bool, pw(6).id, constU(0)), point, bil);
        };
        const Val s0 = sampleLevel(l0), s1 = sampleLevel(l1);
        if (layered) {   // float: s0·(1 − blend) + s1·blend
            return fadd(fmul(s0, fsub(Val{constF(1.0f), VK::F32}, blend)), fmul(s1, blend));
        }
        const Val mixed = conv(lerp(s0, s1, blend), VK::F32);
        const Val early = bin(OpLogicalOr, VK::Bool, bin(OpFOrdLessThan, VK::Bool, blend.id, constF(1e-5f)).id,
                              bin(OpIEqual, VK::Bool, l0.id, l1.id).id);
        return select(early, conv(s0, VK::F32), mixed);
    }
    // tex1DLayered / tex2DLayered / texCubemap(Layered) / tex2DLod / tex2DLayeredLod, as
    // TextureManager does them on a texture without mip levels (a mipmapped one is
    // declined at launch, when a LOD fetch samples it).
    Val layeredFetch(const Expr& e) {
        const std::string& n = e.str;
        if (target_.exactMath) reject(n + " blends or divides inexactly on Vulkan (exact-math mode)");
        const size_t want = n == "tex1DLayered" ? 3 : n == "tex2DLayered" ? 4 : n == "texCubemap" ? 4
                          : n == "texCubemapLayered" ? 5 : n == "tex2DLod" ? 4 : 5;
        if (e.args.size() != want) reject(n + ": wrong number of arguments");
        TexParam& t = texParams_.at(e.args[0]->str);
        auto pw = [&](uint32_t i) { return texWord(t, i); };
        auto f = [&](size_t i) { return conv(rv(*e.args[i]), VK::F32); };
        auto ii = [&](size_t i) { return conv(rv(*e.args[i]), VK::I32); };
        const Val wf = un(OpConvertSToF, VK::F32, pw(0).id), hf = un(OpConvertSToF, VK::F32, pw(1).id);
        const Val norm = bin(OpINotEqual, VK::Bool, bin(OpBitwiseAnd, VK::U32, pw(7).id, constU(1)).id, constU(0));
        auto scaled = [&](Val c, Val size) { return select(norm, bin(OpFMul, VK::F32, c.id, size.id), c); };
        // these read the layers as if they followed one another: not a layered mip chain's
        if (t.param >= 0 && n != "tex2DLod" && n != "tex2DLayeredLod") out_->params[(size_t)t.param].texLayered = true;
        if (n == "tex1DLayered") return sampleLayer2D(t, scaled(f(1), wf), Val{}, ii(2));
        if (n == "tex2DLayered") return sampleLayer2D(t, scaled(f(1), wf), scaled(f(2), hf), ii(3));
        const Val mipped = bin(OpINotEqual, VK::Bool, bin(OpBitwiseAnd, VK::U32, pw(7).id, constU(4)).id, constU(0));
        if (n == "tex2DLayeredLod") {   // base level: x / W · W for texel coordinates (as written)
            const Val nx = select(norm, f(1), divRN(f(1), wf));
            const Val ny = select(norm, f(2), divRN(f(2), hf));
            if (t.param >= 0) out_->params[(size_t)t.param].texLod = true;
            const Val base = sampleLayer2D(t, bin(OpFMul, VK::F32, nx.id, wf.id), bin(OpFMul, VK::F32, ny.id, hf.id), ii(3));
            const Val layeredChain = bin(OpINotEqual, VK::Bool, bin(OpBitwiseAnd, VK::U32, pw(7).id, constU(8)).id, constU(0));
            return select(layeredChain, mipLod(t, f(1), f(2), f(4), true, ii(3)), base);
        }
        if (n == "tex2DLod") {   // base level, always bilinear (blended in double where available)
            if (t.param >= 0) out_->params[(size_t)t.param].texLod = true;
            const Val sx = scaled(f(1), wf), sy = scaled(f(2), hf);
            const Val zero{constU(0), VK::I32};
            Val i0[2], fr[2];
            const Val c[2] = {sx, sy};
            for (int i = 0; i < 2; ++i) {
                const Val fc = bin(OpFSub, VK::F32, c[i].id, constF(0.5f));
                i0[i] = conv(ext(G_Floor, VK::F32, {fc.id}), VK::I32);
                fr[i] = bin(OpFSub, VK::F32, fc.id, un(OpConvertSToF, VK::F32, i0[i].id).id);
            }
            const VK bk = target_.float64 ? VK::F64 : VK::F32;
            auto lerp = [&](Val a, Val b, Val fq) {
                a = conv(a, bk); b = conv(b, bk); fq = conv(fq, bk);
                const Val l = bin(OpFMul, bk, a.id, bin(OpFSub, bk, constOf(bk, 1.0).id, fq.id).id);
                const Val rr = bin(OpFMul, bk, b.id, fq.id);
                const Val sum = bin(OpFAdd, bk, l.id, rr.id);
                noContract(l); noContract(rr); noContract(sum);
                return sum;
            };
            auto at = [&](uint32_t dx, uint32_t dy) {
                return texel(t, dx ? bin(OpIAdd, VK::I32, i0[0].id, constU(1)) : i0[0],
                             dy ? bin(OpIAdd, VK::I32, i0[1].id, constU(1)) : i0[1], zero);
            };
            const Val base = conv(lerp(lerp(at(0, 0), at(1, 0), fr[0]), lerp(at(0, 1), at(1, 1), fr[0]), fr[1]), VK::F32);
            return select(mipped, mipLod(t, f(1), f(2), f(3), false, Val{}), base);
        }
        // cubemaps: TextureManager's cubeFaceCoords, then the face's layer
        const Val x = f(1), y = f(2), z = f(3);
        const Val ax = ext(G_FAbs, VK::F32, {x.id}), ay = ext(G_FAbs, VK::F32, {y.id}), az = ext(G_FAbs, VK::F32, {z.id});
        auto ge = [&](Val a, Val b) { return bin(OpFOrdGreaterThanEqual, VK::Bool, a.id, b.id); };
        auto neg = [&](Val a) { return un(OpFNegate, VK::F32, a.id); };
        auto C = [&](uint32_t c) { return Val{constU(c), VK::I32}; };
        const Val zf{constF(0.0f), VK::F32};
        const Val isX = bin(OpLogicalAnd, VK::Bool, ge(ax, ay).id, ge(ax, az).id), isY = ge(ay, az);
        const Val xp = ge(x, zf), yp = ge(y, zf), zp = ge(z, zf);
        // per major axis: face, uc, vc, ma
        const Val faceX = select(xp, C(0), C(1)), ucX = select(xp, neg(z), z), vcX = neg(y);
        const Val faceY = select(yp, C(2), C(3)), ucY = x, vcY = select(yp, z, neg(z));
        const Val faceZ = select(zp, C(4), C(5)), ucZ = select(zp, x, neg(x)), vcZ = neg(y);
        const Val face = select(isX, faceX, select(isY, faceY, faceZ));
        const Val uc = select(isX, ucX, select(isY, ucY, ucZ));
        const Val vc = select(isX, vcX, select(isY, vcY, vcZ));
        const Val ma = select(isX, ax, select(isY, ay, az));
        auto st = [&](Val c) {   // 0.5·(c / ma + 1)
            return bin(OpFMul, VK::F32, constF(0.5f), bin(OpFAdd, VK::F32, divRN(c, ma).id, constF(1.0f)).id);
        };
        const Val s = st(uc), tt = st(vc);
        Val layer = face;
        if (n == "texCubemapLayered") layer = bin(OpIAdd, VK::I32, bin(OpIMul, VK::I32, ii(4).id, constU(6)).id, face.id);
        const Val v = sampleLayer2D(t, bin(OpFMul, VK::F32, s.id, wf.id), bin(OpFMul, VK::F32, tt.id, hf.id), layer);
        const Val border = un(OpBitcast, VK::F32, pw(8).id);
        return select(bin(OpFOrdEqual, VK::Bool, ma.id, constF(0.0f)), border, v);
    }
    Val textureFetch(const Expr& e) {
        const std::string& n = e.str;
        if (e.args.empty() || e.args[0]->kind != Expr::Ident || !texParams_.count(e.args[0]->str))
            reject(n + ": the texture must be a kernel parameter on the GPU tier");
        if (n == "tex1DLayered" || n == "tex2DLayered" || n == "texCubemap" || n == "texCubemapLayered" ||
            n == "tex2DLod" || n == "tex2DLayeredLod")
            return layeredFetch(e);
        const size_t want = n == "tex1Dfetch" || n == "tex1D" ? 2 : n == "tex2D" ? 3 : n == "tex3D" ? 4 : 0;
        if (!want) reject(n + " is not supported on the GPU tier");
        if (e.args.size() != want) reject(n + ": wrong number of arguments");
        if (!e.targs.empty()) {   // tex2D<float> only: vector fetches stay on the CPU tiers
            const TemplateArg& ta = e.targs[0];
            if (!(ta.isType && ta.type.ptr == 0 && ta.type.base == Type::Float))
                reject(n + "<…> other than <float> is not supported on the GPU tier");
        }
        const TexParam& t = texParams_.at(e.args[0]->str);
        const Val zero{constU(0), VK::I32};
        if (n == "tex1Dfetch") return texel(t, conv(rv(*e.args[1]), VK::I32), zero, zero);
        const uint32_t dims = (uint32_t)want - 1;
        Val c[3];
        for (uint32_t i = 0; i < dims; ++i) c[i] = conv(rv(*e.args[1 + i]), VK::F32);
        auto pw = [&](uint32_t i) { return texWord(t, i); };
        const Val flags = pw(7), filter = pw(6);
        const Val norm = bin(OpINotEqual, VK::Bool, bin(OpBitwiseAnd, VK::U32, flags.id, constU(1)).id, constU(0));
        for (uint32_t i = 0; i < dims; ++i) {   // normalized coordinates scale by the size
            const Val size = un(OpConvertSToF, VK::F32, pw(i).id);
            c[i] = select(norm, bin(OpFMul, VK::F32, c[i].id, size.id), c[i]);
        }
        auto ifloor = [&](Val f) { return conv(ext(G_Floor, VK::F32, {f.id}), VK::I32); };
        // POINT: the texel holding the coordinate
        Val pi[3] = {zero, zero, zero};
        for (uint32_t i = 0; i < dims; ++i) pi[i] = ifloor(c[i]);
        const Val point = texel(t, pi[0], pi[1], pi[2]);
        // LINEAR: blend the 2/4/8 neighbours of (c − 0.5), x first, then y, then z
        Val i0[3] = {zero, zero, zero}, fr[3];
        for (uint32_t i = 0; i < dims; ++i) {
            const Val fc = bin(OpFSub, VK::F32, c[i].id, constF(0.5f));
            i0[i] = ifloor(fc);
            fr[i] = bin(OpFSub, VK::F32, fc.id, un(OpConvertSToF, VK::F32, i0[i].id).id);
        }
        // a·(1 − f) + b·f, in double where the device has it (as TextureManager blends:
        // bit-exact), else in float (texels of very different magnitudes then cancel with
        // float's error)
        const VK bk = target_.float64 ? VK::F64 : VK::F32;
        auto lerp = [&](Val a, Val b, Val f) {
            a = conv(a, bk); b = conv(b, bk); f = conv(f, bk);
            const Val one = constOf(bk, 1.0);
            const Val l = bin(OpFMul, bk, a.id, bin(OpFSub, bk, one.id, f.id).id);
            const Val r = bin(OpFMul, bk, b.id, f.id);
            noContract(l); noContract(r);
            const Val sum = bin(OpFAdd, bk, l.id, r.id);
            noContract(sum);
            return sum;
        };
        auto at = [&](uint32_t dx, uint32_t dy, uint32_t dz) {
            auto off = [&](uint32_t i, uint32_t d) { return d ? bin(OpIAdd, VK::I32, i0[i].id, constU(1)) : i0[i]; };
            return texel(t, off(0, dx), dims > 1 ? off(1, dy) : zero, dims > 2 ? off(2, dz) : zero);
        };
        Val lin;
        if (dims == 1) lin = lerp(at(0, 0, 0), at(1, 0, 0), fr[0]);
        else {
            auto plane = [&](uint32_t dz) {
                return lerp(lerp(at(0, 0, dz), at(1, 0, dz), fr[0]), lerp(at(0, 1, dz), at(1, 1, dz), fr[0]), fr[1]);
            };
            lin = dims == 2 ? plane(0) : lerp(plane(0), plane(1), fr[2]);
        }
        lin = conv(lin, VK::F32);
        Val result = select(bin(OpIEqual, VK::Bool, filter.id, constU(0)), point, lin);   // POINT = 0, LINEAR = 1
        if (dims == 3 || target_.exactMath) return result;   // exact mode: the launch declines other filters   // tex3D: point, else trilinear (TextureManager::tex3D)
        // CUBIC (2), and ANISOTROPIC (3): TextureManager's Catmull-Rom (tex1D: also for
        // anisotropic) and, for tex2D, its multi-sample average of bilinear samples
        auto fmul = [&](Val a, Val b) { const Val r = bin(OpFMul, VK::F32, a.id, b.id); noContract(r); return r; };
        auto fadd = [&](Val a, Val b) { const Val r = bin(OpFAdd, VK::F32, a.id, b.id); noContract(r); return r; };
        auto fsub = [&](Val a, Val b) { const Val r = bin(OpFSub, VK::F32, a.id, b.id); noContract(r); return r; };
        auto F = [&](float v) { return Val{constF(v), VK::F32}; };
        auto cubicWeight = [&](Val x) {   // (3|x|³ − 5|x|² + 2)/2 on [0,1), (−|x|³ + 5|x|² − 8|x| + 4)/2 on [1,2)
            // the C expressions' evaluation order: 3·ax·ax·ax is ((3·ax)·ax)·ax, sums left to
            // right (a different order rounds differently — and an infinite texel times a
            // weight of 0 rather than a tiny one gives NaN instead of infinity)
            const Val ax = ext(G_FAbs, VK::F32, {x.id});
            const Val nax = un(OpFNegate, VK::F32, ax.id);
            const Val w0 = fmul(fadd(fsub(fmul(fmul(fmul(F(3.0f), ax), ax), ax), fmul(fmul(F(5.0f), ax), ax)), F(2.0f)), F(0.5f));
            const Val w1 = fmul(fadd(fsub(fadd(fmul(fmul(nax, ax), ax), fmul(fmul(F(5.0f), ax), ax)), fmul(F(8.0f), ax)), F(4.0f)), F(0.5f));
            return select(bin(OpFOrdLessThan, VK::Bool, ax.id, constF(1.0f)), w0,
                          select(bin(OpFOrdLessThan, VK::Bool, ax.id, constF(2.0f)), w1, F(0.0f)));
        };
        auto dmul = [&](Val a, Val b) { const Val r = bin(OpFMul, bk, conv(a, bk).id, conv(b, bk).id); noContract(r); return r; };
        auto dadd = [&](Val a, Val b) { const Val r = bin(OpFAdd, bk, conv(a, bk).id, conv(b, bk).id); noContract(r); return r; };
        auto plus = [&](Val i, int d) { return bin(OpIAdd, VK::I32, i.id, constU((uint32_t)d)); };
        // The cubic and anisotropic paths run only for their filter (structured branches
        // over a result variable): every thread computing all of them made the shaders slow.
        const uint32_t resVar = localVar(tF32_);
        body(OpStore, {resVar, result.id});
        auto onlyIf = [&](Val cond, const std::function<void()>& emitBody) {
            const uint32_t yes = newId(), merge = newId();
            body(OpSelectionMerge, {merge, 0});
            body(OpBranchConditional, {cond.id, yes, merge});
            label(yes);
            emitBody();
            branch(merge);
            label(merge);
        };
        auto cubic1D = [&] {
            Val sum{};
            for (int dx = -1; dx <= 2; ++dx) {
                const Val term = dmul(texel(t, plus(i0[0], dx), zero, zero), cubicWeight(fsub(fr[0], F((float)dx))));
                sum = sum.id ? dadd(sum, term) : term;
            }
            body(OpStore, {resVar, conv(sum, VK::F32).id});
        };
        if (dims == 1) {   // tex1D: anisotropic is cubic too
            onlyIf(bin(OpUGreaterThanEqual, VK::Bool, filter.id, constU(2)), cubic1D);
            const uint32_t r = newId();
            body(OpLoad, {tF32_, r, resVar});
            return {r, VK::F32};
        }
        onlyIf(bin(OpIEqual, VK::Bool, filter.id, constU(2)), [&] {
            Val res{};
            for (int dy = -1; dy <= 2; ++dy) {
                Val row = constOf(bk, 0.0);
                const Val wy = cubicWeight(fsub(fr[1], F((float)dy)));
                for (int dx = -1; dx <= 2; ++dx)
                    row = dadd(row, dmul(texel(t, plus(i0[0], dx), plus(i0[1], dy), zero), cubicWeight(fsub(fr[0], F((float)dx)))));
                const Val term = dmul(row, wy);
                res = res.id ? dadd(res, term) : dadd(constOf(bk, 0.0), term);
            }
            body(OpStore, {resVar, conv(res, VK::F32).id});
        });
        // anisotropic: N = clamp(maxAnisotropy, 1, 16) bilinear samples along x and along y,
        // spaced 1/N texel apart around (sx, sy), averaged (N = 1: plain bilinear) — a loop
        onlyIf(bin(OpIEqual, VK::Bool, filter.id, constU(3)), [&] {
            auto bilinear = [&](Val bx, Val by) {
                const Val fx = fsub(bx, F(0.5f)), fy = fsub(by, F(0.5f));
                const Val x0 = ifloor(fx), y0 = ifloor(fy);
                const Val frX = fsub(fx, un(OpConvertSToF, VK::F32, x0.id)), frY = fsub(fy, un(OpConvertSToF, VK::F32, y0.id));
                auto tx = [&](int dx, int dy) { return texel(t, plus(x0, dx), plus(y0, dy), zero); };
                return lerp(lerp(tx(0, 0), tx(1, 0), frX), lerp(tx(0, 1), tx(1, 1), frX), frY);
            };
            const Val N = ext(G_SMax, VK::I32, {ext(G_SMin, VK::I32, {pw(10).id, constU(16)}).id, constU(1)});
            const Val Nd = un(OpConvertSToF, bk, N.id);
            const Val step = bin(OpFDiv, bk, constOf(bk, 1.0).id, Nd.id);
            auto start = [&](Val sc) {   // sc − 0.5·step·(N − 1)
                const Val half = dmul(dmul(constOf(bk, 0.5), step), bin(OpFSub, bk, Nd.id, constOf(bk, 1.0).id));
                const Val r = bin(OpFSub, bk, conv(sc, bk).id, half.id);
                noContract(r);
                return r;
            };
            const Val sxs = start(c[0]), sys = start(c[1]);
            const uint32_t kVar = localVar(tInt_), axVar = localVar(typeOf(bk)), ayVar = localVar(typeOf(bk));
            body(OpStore, {kVar, constU(0)});
            body(OpStore, {axVar, constOf(bk, 0.0).id});
            body(OpStore, {ayVar, constOf(bk, 0.0).id});
            const uint32_t header = newId(), condL = newId(), bodyL = newId(), cont = newId(), merge = newId();
            branch(header);
            label(header);
            body(OpLoopMerge, {merge, cont, 0});
            branch(condL);
            label(condL);
            const uint32_t k = newId();
            body(OpLoad, {tInt_, k, kVar});
            body(OpBranchConditional, {bin(OpSLessThan, VK::Bool, k, N.id).id, bodyL, merge});
            label(bodyL);
            {
                const Val off = dmul(step, un(OpConvertSToF, bk, k));
                const Val px = conv(dadd(sxs, off), VK::F32), py = conv(dadd(sys, off), VK::F32);
                const uint32_t ax = newId(), ay = newId();
                body(OpLoad, {typeOf(bk), ax, axVar});
                body(OpLoad, {typeOf(bk), ay, ayVar});
                body(OpStore, {axVar, dadd(Val{ax, bk}, bilinear(px, c[1])).id});
                body(OpStore, {ayVar, dadd(Val{ay, bk}, bilinear(c[0], py)).id});
            }
            branch(cont);
            label(cont);
            body(OpStore, {kVar, bin(OpIAdd, VK::I32, k, constU(1)).id});
            branch(header);
            label(merge);
            const uint32_t ax = newId(), ay = newId();
            body(OpLoad, {typeOf(bk), ax, axVar});
            body(OpLoad, {typeOf(bk), ay, ayVar});
            const Val avg = conv(bin(OpFDiv, bk, dadd(Val{ax, bk}, Val{ay, bk}).id, dmul(constOf(bk, 2.0), Nd).id), VK::F32);
            const Val aniso = select(bin(OpIEqual, VK::Bool, N.id, constU(1)), conv(bilinear(c[0], c[1]), VK::F32), avg);
            body(OpStore, {resVar, aniso.id});
        });
        const uint32_t r = newId();
        body(OpLoad, {tF32_, r, resVar});
        return {r, VK::F32};
    }

    // Correctly rounded float division and square root (exact-math mode; Vulkan's own are
    // accurate only to 2.5 ulp / 3 ulp). Computed in 32-bit integer arithmetic on the bit
    // patterns — restoring long division and digit-by-digit square root, round to nearest
    // even with a sticky bit, gradual underflow — so they need neither shaderFloat64 nor a
    // device that keeps float subnormals, and their results are the same on every device.
    struct SoftF32 { Val neg, mant, exp, nan, inf, zero; };   // mant in [2^23, 2^24), exp unbiased
    SoftF32 unpack(Val f) {
        auto u = [&](uint16_t op, Val a, uint32_t b) { return bin(op, VK::U32, a.id, b); };
        const Val bits = un(OpBitcast, VK::U32, f.id);
        const Val mag = u(OpBitwiseAnd, bits, constU(0x7fffffffu));
        const Val e = u(OpShiftRightLogical, mag, constU(23));
        const Val frac = u(OpBitwiseAnd, mag, constU(0x7fffffu));
        // a subnormal is normalised: its leading 1 moved to bit 23
        const Val msb = ext(G_FindUMsb, VK::U32, {frac.id});
        const Val lz = bin(OpISub, VK::U32, constU(23), msb.id);
        const Val sub = bin(OpIEqual, VK::Bool, e.id, constU(0));
        SoftF32 r;
        r.neg = bin(OpINotEqual, VK::Bool, u(OpBitwiseAnd, bits, constU(0x80000000u)).id, constU(0));
        r.mant = select(sub, u(OpShiftLeftLogical, frac, select(sub, lz, Val{constU(0), VK::U32}).id),
                        u(OpBitwiseOr, frac, constU(0x800000u)));
        r.exp = select(sub, bin(OpISub, VK::I32, constU((uint32_t)-126), lz.id), bin(OpISub, VK::I32, e.id, constU(127)));
        r.nan = bin(OpUGreaterThan, VK::Bool, mag.id, constU(0x7f800000u));
        r.inf = bin(OpIEqual, VK::Bool, mag.id, constU(0x7f800000u));
        r.zero = bin(OpIEqual, VK::Bool, mag.id, constU(0));
        return r;
    }
    // q: the result's significand with its leading 1 at bit 24 (24 bits, then the rounding
    // bit), `inexact`: whether anything nonzero lies below; the value is q·2^(E−24). Rounds
    // to nearest even into float bits (no sign); subnormal / zero below 2^−126, ∞ above.
    Val roundPack(Val q, Val E, Val inexact) {
        auto u = [&](uint16_t op, Val a, Val b) { return bin(op, VK::U32, a.id, b.id); };
        const Val be = bin(OpIAdd, VK::I32, E.id, constU(127));   // biased exponent
        const Val normal = bin(OpSGreaterThanEqual, VK::Bool, be.id, constU(1));
        // shift right by 1 (normal) or 2 − be (subnormal), at most 31
        Val s = select(normal, Val{constU(1), VK::U32}, bin(OpISub, VK::I32, constU(2), be.id));
        s = select(bin(OpSGreaterThan, VK::Bool, s.id, constU(31)), Val{constU(31), VK::U32}, s);
        const Val one{constU(1), VK::U32};
        const Val mant = u(OpShiftRightLogical, q, s);
        const Val sm1 = bin(OpISub, VK::U32, s.id, constU(1));
        const Val rbit = u(OpBitwiseAnd, u(OpShiftRightLogical, q, sm1), one);
        const Val below = u(OpBitwiseAnd, q, bin(OpISub, VK::U32, u(OpShiftLeftLogical, one, sm1).id, constU(1)));
        const Val sticky = bin(OpLogicalOr, VK::Bool, inexact.id, bin(OpINotEqual, VK::Bool, below.id, constU(0)).id);
        const Val up = bin(OpLogicalAnd, VK::Bool, bin(OpINotEqual, VK::Bool, rbit.id, constU(0)).id,
            bin(OpLogicalOr, VK::Bool, sticky.id,
                bin(OpINotEqual, VK::Bool, u(OpBitwiseAnd, mant, one).id, constU(0)).id).id);
        const Val rounded = bin(OpIAdd, VK::U32, mant.id, select(up, one, Val{constU(0), VK::U32}).id);
        // (be − 1) << 23 plus the significand with its leading 1: a rounding carry moves into
        // the exponent, and past the largest float into the ∞ pattern
        const Val hi = select(normal, u(OpShiftLeftLogical, bin(OpISub, VK::U32, be.id, constU(1)), Val{constU(23), VK::U32}),
                              Val{constU(0), VK::U32});
        // (be ≤ 403 here: no wrap-around; any pattern above ∞'s is an overflow)
        const Val packed = bin(OpIAdd, VK::U32, hi.id, rounded.id);
        return select(bin(OpUGreaterThan, VK::Bool, packed.id, constU(0x7f800000u)), Val{constU(0x7f800000u), VK::U32}, packed);
    }
    Val divExact(Val x, Val y) {
        auto u = [&](uint16_t op, Val a, Val b) { return bin(op, VK::U32, a.id, b.id); };
        const SoftF32 X = unpack(x), Y = unpack(y);
        // significands: mx / my in [1, 2) after doubling mx below my
        const Val lt = bin(OpULessThan, VK::Bool, X.mant.id, Y.mant.id);
        Val r = select(lt, u(OpShiftLeftLogical, X.mant, Val{constU(1), VK::U32}), X.mant);
        const Val E = bin(OpISub, VK::I32, bin(OpISub, VK::I32, X.exp.id, Y.exp.id).id,
                          select(lt, Val{constU(1), VK::U32}, Val{constU(0), VK::U32}).id);
        // restoring division, 25 quotient bits (r < 2·my < 2^25 throughout)
        Val q{constU(0), VK::U32};
        for (int i = 0; i < 25; ++i) {
            const Val ge = bin(OpUGreaterThanEqual, VK::Bool, r.id, Y.mant.id);
            q = u(OpBitwiseOr, u(OpShiftLeftLogical, q, Val{constU(1), VK::U32}),
                  select(ge, Val{constU(1), VK::U32}, Val{constU(0), VK::U32}));
            r = select(ge, bin(OpISub, VK::U32, r.id, Y.mant.id), r);
            r = u(OpShiftLeftLogical, r, Val{constU(1), VK::U32});
        }
        Val mag = roundPack(q, E, bin(OpINotEqual, VK::Bool, r.id, constU(0)));
        // special operands, as IEEE
        const Val zeroB{constU(0), VK::U32}, infB{constU(0x7f800000u), VK::U32};
        mag = select(Y.inf, zeroB, mag);
        mag = select(X.inf, infB, mag);
        mag = select(Y.zero, infB, mag);
        mag = select(X.zero, zeroB, mag);
        const Val sign = select(bin(OpLogicalNotEqual, VK::Bool, X.neg.id, Y.neg.id), Val{constU(0x80000000u), VK::U32}, zeroB);
        const Val isNaN = bin(OpLogicalOr, VK::Bool, bin(OpLogicalOr, VK::Bool, X.nan.id, Y.nan.id).id,
            bin(OpLogicalOr, VK::Bool, bin(OpLogicalAnd, VK::Bool, X.zero.id, Y.zero.id).id,
                bin(OpLogicalAnd, VK::Bool, X.inf.id, Y.inf.id).id).id);
        const Val bits = select(isNaN, Val{constU(0x7fc00000u), VK::U32}, u(OpBitwiseOr, mag, sign));
        return un(OpBitcast, VK::F32, bits.id);
    }
    Val sqrtExact(Val x) {
        auto u = [&](uint16_t op, Val a, Val b) { return bin(op, VK::U32, a.id, b.id); };
        const SoftF32 X = unpack(x);
        // x = M·2^(2t) with M = mant << (25 or 26) in [2^48, 2^50): √M has 25 bits
        const Val odd = bin(OpINotEqual, VK::Bool, u(OpBitwiseAnd, X.exp, Val{constU(1), VK::U32}).id, constU(0));
        const Val sh = select(odd, Val{constU(26), VK::U32}, Val{constU(25), VK::U32});
        // digit by digit: two bits of M per step (root < 2^25, rem ≤ 2·root < 2^26)
        Val root{constU(0), VK::U32}, rem{constU(0), VK::U32};
        for (int j = 0; j < 25; ++j) {
            // bits 48 − 2j, 49 − 2j of M: the mantissa shifted right by 48 − 2j − sh (or left)
            const Val k = bin(OpISub, VK::I32, constU((uint32_t)(48 - 2 * j)), sh.id);
            const Val right = bin(OpSGreaterThanEqual, VK::Bool, k.id, constU(0));
            const Val two = u(OpBitwiseAnd,
                select(right, u(OpShiftRightLogical, X.mant, select(right, k, Val{constU(0), VK::U32})),
                       u(OpShiftLeftLogical, X.mant, select(right, Val{constU(0), VK::U32},
                                                            bin(OpISub, VK::I32, constU(0), k.id)))),
                Val{constU(3), VK::U32});
            rem = u(OpBitwiseOr, u(OpShiftLeftLogical, rem, Val{constU(2), VK::U32}), two);
            const Val trial = u(OpBitwiseOr, u(OpShiftLeftLogical, root, Val{constU(2), VK::U32}), Val{constU(1), VK::U32});
            const Val ge = bin(OpUGreaterThanEqual, VK::Bool, rem.id, trial.id);
            rem = select(ge, bin(OpISub, VK::U32, rem.id, trial.id), rem);
            root = u(OpBitwiseOr, u(OpShiftLeftLogical, root, Val{constU(1), VK::U32}),
                     select(ge, Val{constU(1), VK::U32}, Val{constU(0), VK::U32}));
        }
        // √x = root·2^(t) with t = (exp − 23 − sh) / 2; leading 1 at bit 24: E = t + 24
        const Val t = bin(OpShiftRightArithmetic, VK::I32, bin(OpISub, VK::I32, X.exp.id,
                          bin(OpIAdd, VK::I32, sh.id, constU(23)).id).id, constU(1));
        const Val bits = roundPack(root, bin(OpIAdd, VK::I32, t.id, constU(24)), bin(OpINotEqual, VK::Bool, rem.id, constU(0)));
        // NaN and negatives → NaN; ±0 and +∞ → themselves
        const Val xb = un(OpBitcast, VK::U32, x.id);
        Val res = select(bin(OpLogicalOr, VK::Bool, X.zero.id, X.inf.id), xb, bits);
        res = select(bin(OpLogicalOr, VK::Bool, X.nan.id, bin(OpLogicalAnd, VK::Bool, X.neg.id,
                         un(OpLogicalNot, VK::Bool, X.zero.id).id).id),
                     Val{constU(0x7fc00000u), VK::U32}, res);
        return un(OpBitcast, VK::F32, res.id);
    }

    // ── Warp emulation through workgroup memory ────────────────────────────────
    // Each exchange: barrier; every thread stores its value at its linear index;
    // barrier; then any lane of the thread's warp (32 consecutive linear ids) can be
    // read. The barriers are why the kernel must be in block-uniform control flow.
    uint32_t blockThreads() const { return target_.block.x * target_.block.y * target_.block.z; }
    Val linearId() {
        const Val x = builtin("threadIdx", 0), y = builtin("threadIdx", 1), z = builtin("threadIdx", 2);
        const Val xy = bin(OpIAdd, VK::U32, x.id, bin(OpIMul, VK::U32, y.id, constU(target_.block.x)).id);
        return bin(OpIAdd, VK::U32, xy.id, bin(OpIMul, VK::U32, z.id, constU(target_.block.x * target_.block.y)).id);
    }
    void wgBarrier() {
        body(OpControlBarrier, {constU(Scope_Workgroup), constU(Scope_Workgroup),
                                constU(Sem_AcqRel | Sem_Workgroup | Sem_Uniform)});
    }
    uint32_t xchArray(int w) {
        if (!xch_[w]) {
            xch_[w] = newId();
            emit(globals_, OpVariable, {pointer(SC_Workgroup, arrayType(tInt_, blockThreads())), xch_[w], SC_Workgroup});
            sharedBytes_ += 4 * blockThreads();
        }
        return xch_[w];
    }
    uint32_t uvec2() {
        if (!tUvec2_) { tUvec2_ = newId(); emit(globals_, OpTypeVector, {tUvec2_, tInt_, 2}); }
        return tUvec2_;
    }
    uint32_t tBvec2_ = 0;
    std::vector<Val> toWords(Val v) {
        if (v.k == VK::Bool) v = conv(v, VK::U32);
        if (v.k == VK::F32) return {un(OpBitcast, VK::U32, v.id)};
        if (v.k == VK::F64) {
            const uint32_t vec = newId();
            body(OpBitcast, {uvec2(), vec, v.id});
            std::vector<Val> r;
            for (uint32_t c = 0; c < 2; ++c) {
                const uint32_t id = newId();
                body(OpCompositeExtract, {tInt_, id, vec, c});
                r.push_back({id, VK::U32});
            }
            return r;
        }
        if (is64(v.k)) {
            const Val hi = bin(OpShiftRightLogical, v.k, v.id, constU(32));
            return {conv(v, VK::U32), conv(hi, VK::U32)};
        }
        return {{v.id, VK::U32}};
    }
    Val fromWords(const std::vector<Val>& w, VK k) {
        if (k == VK::F32) return un(OpBitcast, VK::F32, w[0].id);
        if (k == VK::F64) {
            const uint32_t vec = newId();
            body(OpCompositeConstruct, {uvec2(), vec, w[0].id, w[1].id});
            return un(OpBitcast, VK::F64, vec);
        }
        if (is64(k)) {
            const Val hi = bin(OpShiftLeftLogical, VK::U64, conv(w[1], VK::U64).id, constU(32));
            const Val r = bin(OpBitwiseOr, VK::U64, conv(w[0], VK::U64).id, hi.id);
            return {r.id, k};
        }
        return {w[0].id, k == VK::Bool ? VK::U32 : k};
    }
    void publish(Val v) {
        if (!emu_) return;
        const std::vector<Val> ws = toWords(v);
        const Val lin = linearId();
        wgBarrier();   // the previous exchange's reads are done
        for (size_t i = 0; i < ws.size(); ++i) {
            const uint32_t ptr = newId();
            body(OpAccessChain, {pointer(SC_Workgroup, tInt_), ptr, xchArray((int)i), lin.id});
            body(OpStore, {ptr, ws[i].id});
        }
        wgBarrier();
    }
    // `v` as published by lane `src` (0..31) of this thread's warp (after publish(v)).
    Val fetch(Val v, Val src) {
        if (!emu_) return shuffleRaw(v, src);
        const Val lin = linearId();
        const Val base = bin(OpBitwiseAnd, VK::U32, lin.id, constU(~31u));
        Val idx = bin(OpIAdd, VK::U32, base.id, conv(src, VK::U32).id);
        idx = select(bin(OpULessThan, VK::Bool, idx.id, constU(blockThreads())), idx, lin);   // a lane past the block
        const size_t nw = toWordCount(v.k);
        std::vector<Val> ws;
        for (size_t i = 0; i < nw; ++i) {
            const uint32_t ptr = newId();
            body(OpAccessChain, {pointer(SC_Workgroup, tInt_), ptr, xchArray((int)i), idx.id});
            const uint32_t id = newId();
            body(OpLoad, {tInt_, id, ptr});
            ws.push_back({id, VK::U32});
        }
        return fromWords(ws, v.k);
    }
    static size_t toWordCount(VK k) { return is64(k) ? 2 : 1; }
    // The warp's lanes that exist (a block's last warp may be partial).
    Val emuActive() {
        const Val lin = linearId();
        const Val base = bin(OpBitwiseAnd, VK::U32, lin.id, constU(~31u));
        const Val cnt = bin(OpISub, VK::U32, constU(blockThreads()), base.id);
        const Val small = bin(OpISub, VK::U32,
                              bin(OpShiftLeftLogical, VK::U32, constU(1),
                                  ext(G_UMin, VK::U32, {cnt.id, constU(31)}).id).id, constU(1));
        return select(bin(OpUGreaterThanEqual, VK::Bool, cnt.id, constU(32)), {constU(0xffffffffu), VK::U32}, small);
    }

    Val lane() {
        if (emu_) return conv(bin(OpBitwiseAnd, VK::U32, linearId().id, constU(31)), VK::I32);
        if (!laneVar_) {
            laneVar_ = newId();
            emit(globals_, OpVariable, {pointer(SC_Input, tInt_), laneVar_, SC_Input});
            emit(annots_, OpDecorate, {laneVar_, Dec_BuiltIn, BuiltIn_SubgroupLocalInvocationId});
        }
        const uint32_t id = newId();
        body(OpLoad, {tInt_, id, laneVar_});
        return {id, VK::I32};
    }
    // The 32-bit ballot of `pred` over the subgroup's active lanes.
    Val ballot(Val pred) {
        needSubgroups(Cap_GroupNonUniformBallot);
        if (emu_) {
            if (pred.k == VK::Bool && pred.id == constBool(true) && !pred_) return emuActive();
            Val pb = truth(pred);
            if (pred_) pb = bin(OpLogicalAnd, VK::Bool, pb.id, laneActive().id);   // inactive lanes: 0
            const Val p = conv(pb, VK::U32);
            publish(p);
            Val acc = {constU(0), VK::U32};
            for (uint32_t l = 0; l < 32; ++l) {
                const Val o = fetch(p, {constU(l), VK::I32});
                const Val b = select(bin(OpINotEqual, VK::Bool, o.id, constU(0)), {constU(1u << l), VK::U32},
                                     {constU(0), VK::U32});
                acc = bin(OpBitwiseOr, VK::U32, acc.id, b.id);
            }
            return bin(OpBitwiseAnd, VK::U32, acc.id, emuActive().id);
        }
        if (!tUvec4_) { tUvec4_ = newId(); emit(globals_, OpTypeVector, {tUvec4_, tInt_, 4}); }
        const uint32_t v = newId();
        body(OpGroupNonUniformBallot, {tUvec4_, v, constU(Scope_Subgroup), truth(pred).id});
        const uint32_t x = newId();
        body(OpCompositeExtract, {tInt_, x, v, 0});
        return {x, VK::U32};
    }
    Val bit(Val mask, Val l) {   // (mask >> l) & 1 != 0
        const Val sh = bin(OpShiftRightLogical, VK::U32, conv(mask, VK::U32).id, l.id);
        return bin(OpINotEqual, VK::Bool, bin(OpBitwiseAnd, VK::U32, sh.id, constU(1)).id, constU(0));
    }
    Val select(Val c, Val a, Val b) {
        uint32_t cond = c.id;
        if (wide(a.id)) {   // SPIR-V 1.3: a vector select takes a vector condition
            if (!tBvec2_) { tBvec2_ = newId(); emit(globals_, OpTypeVector, {tBvec2_, tBool_, 2}); }
            cond = newId();
            body(OpCompositeConstruct, {tBvec2_, cond, c.id, c.id});
        }
        const uint32_t id = newId();
        body(OpSelect, {typeOf(a.k), id, cond, a.id, b.id});
        return {id, a.k};
    }
    Val shuffleRaw(Val v, Val src) {   // v from lane `src` (must be active)
        needSubgroups(Cap_GroupNonUniformShuffle);
        if (isInt(v.k) && is64(v.k)) {
            // 64-bit integers in subgroup operations need shaderSubgroupExtendedTypes:
            // shuffle the two 32-bit halves instead (works on every device).
            const Val c32 = {constU(32), VK::U32};
            const Val lo = shuffleRaw(conv(v, VK::U32), src);
            const Val hi = shuffleRaw(conv(bin(OpShiftRightLogical, v.k, v.id, c32.id), VK::U32), src);
            const Val hi64 = bin(OpShiftLeftLogical, VK::U64, conv(hi, VK::U64).id, c32.id);
            const Val r = bin(OpBitwiseOr, VK::U64, conv(lo, VK::U64).id, hi64.id);
            return {r.id, v.k};
        }
        const uint32_t id = newId();
        body(OpGroupNonUniformShuffle, {typeOf(v.k), id, constU(Scope_Subgroup), v.id, src.id});
        return {id, v.k};
    }

    bool warpIntrinsic(const Expr& e, Val& out) {
        const std::string& n = e.str;
        const size_t argc = e.args.size();
        auto arg = [&](size_t i, VK k) { return conv(rv(*e.args[i]), k); };
        static const std::map<std::string, int> kShfl = {
            {"__shfl_sync", 0}, {"__shfl_up_sync", 1}, {"__shfl_down_sync", 2}, {"__shfl_xor_sync", 3}};
        if (auto it = kShfl.find(n); it != kShfl.end()) {
            if (argc != 3 && argc != 4) reject(n + ": wrong number of arguments");
            needSubgroups(Cap_GroupNonUniformShuffle);
            (void)rv(*e.args[0]);                              // the mask (lanes must be active)
            Val v = rv(*e.args[1]);
            if (v.k == VK::Bool) v = conv(v, VK::I32);
            const Val b = arg(2, VK::I32);
            Val w = argc == 4 ? arg(3, VK::I32) : Val{constU(32), VK::I32};
            // width outside 1..32 → 32 (as the CPU tiers)
            const Val wOk = bin(OpLogicalAnd, VK::Bool, bin(OpSGreaterThan, VK::Bool, w.id, constU(0)).id,
                                bin(OpSLessThanEqual, VK::Bool, w.id, constU(32)).id);
            w = select(wOk, w, {constU(32), VK::I32});
            const Val ln = lane();
            const Val inSub = bin(OpSRem, VK::I32, ln.id, w.id);
            const Val base = bin(OpISub, VK::I32, ln.id, inSub.id);
            Val srcSub, own = {constBool(false), VK::Bool};
            switch (it->second) {
                case 0: srcSub = bin(OpSRem, VK::I32, b.id, w.id); break;
                case 1: srcSub = bin(OpISub, VK::I32, inSub.id, b.id);
                        own = bin(OpSLessThan, VK::Bool, srcSub.id, constU(0)); break;
                case 2: srcSub = bin(OpIAdd, VK::I32, inSub.id, b.id);
                        own = bin(OpSGreaterThanEqual, VK::Bool, srcSub.id, w.id); break;
                default: {   // PTX: lane ^ b[4:0] (an earlier segment is readable), own value
                             // past the segment's end
                    const Val j = bin(OpBitwiseXor, VK::I32, ln.id, bin(OpBitwiseAnd, VK::I32, b.id, constU(31)).id);
                    srcSub = bin(OpISub, VK::I32, j.id, base.id);
                    own = bin(OpSGreaterThanEqual, VK::Bool, srcSub.id, w.id);
                    break;
                }
            }
            const Val src = bin(OpIAdd, VK::I32, base.id, srcSub.id);
            const Val inRange = bin(OpLogicalAnd, VK::Bool, bin(OpSGreaterThanEqual, VK::Bool, src.id, constU(0)).id,
                                    bin(OpSLessThan, VK::Bool, src.id, constU(32)).id);
            const Val active = ballot({constBool(true), VK::Bool});
            // a lane id in 0..31 for the bit test even when src is out of range
            const Val srcC = bin(OpBitwiseAnd, VK::I32, src.id, constU(31));
            Val ok = bin(OpLogicalAnd, VK::Bool, inRange.id, bit(active, srcC).id);
            ok = bin(OpLogicalAnd, VK::Bool, ok.id, un(OpLogicalNot, VK::Bool, own.id).id);
            publish(v);
            const Val got = fetch(v, select(ok, srcC, ln));
            out = select(ok, got, v);
            return true;
        }
        if (n == "__ballot_sync" || n == "__any_sync" || n == "__all_sync") {
            if (argc != 2) reject(n + ": wrong number of arguments");
            const Val m = arg(0, VK::U32);
            const Val bl = bin(OpBitwiseAnd, VK::U32, ballot(rv(*e.args[1])).id, m.id);
            if (n == "__ballot_sync") { out = bl; return true; }
            Val r;
            if (n == "__any_sync") r = bin(OpINotEqual, VK::Bool, bl.id, constU(0));
            else {
                const Val act = bin(OpBitwiseAnd, VK::U32, ballot({constBool(true), VK::Bool}).id, m.id);
                r = bin(OpIEqual, VK::Bool, bl.id, act.id);
            }
            out = conv(r, VK::I32);
            return true;
        }
        if (n == "__activemask" && argc == 0) { out = ballot({constBool(true), VK::Bool}); return true; }
        if (n == "__syncwarp" && argc <= 1) {
            needSubgroups(0);
            if (argc) (void)rv(*e.args[0]);
            if (emu_) wgBarrier();
            else body(OpControlBarrier, {constU(Scope_Subgroup), constU(Scope_Subgroup),
                                         constU(Sem_AcqRel | Sem_Workgroup | Sem_Uniform)});
            out = {0, VK::Void};
            return true;
        }
        static const std::map<std::string, int> kRed = {
            {"__reduce_add_sync", 0}, {"__reduce_min_sync", 1}, {"__reduce_max_sync", 2},
            {"__reduce_and_sync", 3}, {"__reduce_or_sync", 4}, {"__reduce_xor_sync", 5}};
        if (auto it = kRed.find(n); it != kRed.end()) {
            if (argc != 2) reject(n + ": wrong number of arguments");
            needSubgroups(Cap_GroupNonUniformArithmetic);
            const Val m = arg(0, VK::U32);
            Val v = rv(*e.args[1]);
            if (isFloat(v.k)) reject(n + " takes an integer value");
            v = conv(v, v.k == VK::U32 ? VK::U32 : VK::I32);
            const bool sgn = v.k == VK::I32;
            const int op = it->second;
            // lanes outside the mask contribute the operation's identity
            uint32_t ident = 0;
            if (op == 1) ident = sgn ? 0x7fffffffu : 0xffffffffu;
            else if (op == 2) ident = sgn ? 0x80000000u : 0u;
            else if (op == 3) ident = 0xffffffffu;
            Val in = bit(m, lane());
            if (pred_) in = bin(OpLogicalAnd, VK::Bool, in.id, laneActive().id);
            const Val mine = select(in, v, {constU(ident), v.k});
            if (emu_) {   // fold the published values of the warp's existing lanes
                publish(mine);
                const Val act = emuActive();
                Val acc = {constU(ident), v.k};
                for (uint32_t l = 0; l < 32; ++l) {
                    Val x = fetch(mine, {constU(l), VK::I32});
                    x = select(bit(act, {constU(l), VK::I32}), x, {constU(ident), v.k});
                    switch (op) {
                        case 0: acc = bin(OpIAdd, v.k, acc.id, x.id); break;
                        case 1: acc = ext(sgn ? G_SMin : G_UMin, v.k, {acc.id, x.id}); break;
                        case 2: acc = ext(sgn ? G_SMax : G_UMax, v.k, {acc.id, x.id}); break;
                        case 3: acc = bin(OpBitwiseAnd, v.k, acc.id, x.id); break;
                        case 4: acc = bin(OpBitwiseOr, v.k, acc.id, x.id); break;
                        default: acc = bin(OpBitwiseXor, v.k, acc.id, x.id); break;
                    }
                }
                out = acc;
                return true;
            }
            static const uint16_t kOp[] = {OpGroupNonUniformIAdd, OpGroupNonUniformSMin, OpGroupNonUniformSMax,
                                           OpGroupNonUniformBitwiseAnd, OpGroupNonUniformBitwiseOr,
                                           OpGroupNonUniformBitwiseXor};
            uint16_t sop = kOp[op];
            if (!sgn && op == 1) sop = OpGroupNonUniformUMin;
            if (!sgn && op == 2) sop = OpGroupNonUniformUMax;
            const uint32_t id = newId();
            body(sop, {tInt_, id, constU(Scope_Subgroup), GroupOp_Reduce, mine.id});
            out = {id, v.k};
            return true;
        }
        if (n == "__match_any_sync" || n == "__match_all_sync") {
            const bool all = n == "__match_all_sync";
            if (argc != (all ? 3u : 2u)) reject(n + ": wrong number of arguments");
            needSubgroups(Cap_GroupNonUniformShuffle);
            const Val m = arg(0, VK::U32);
            Val v = rv(*e.args[1]);
            // compares the value's bit pattern at its own width
            if (isFloat(v.k)) v = un(OpBitcast, bitsKind(v.k), v.id);
            if (!is64(v.k)) v = conv(v, VK::U32);
            const Val part = bin(OpBitwiseAnd, VK::U32, ballot({constBool(true), VK::Bool}).id, m.id);
            // same = OR over lanes l of (part bit l && v@l == v) << l — 32 shuffles (or reads)
            const uint32_t acc = localVar(tInt_);
            body(OpStore, {acc, constU(0)});
            publish(v);
            for (uint32_t l = 0; l < 32; ++l) {
                const Val other = fetch(v, {constU(l), VK::I32});
                const Val eq = bin(OpLogicalAnd, VK::Bool, bit(part, {constU(l), VK::I32}).id,
                                   bin(OpIEqual, VK::Bool, other.id, v.id).id);
                const uint32_t cur = newId();
                body(OpLoad, {tInt_, cur, acc});
                const Val add = select(eq, {constU(1u << l), VK::U32}, {constU(0), VK::U32});
                body(OpStore, {acc, bin(OpBitwiseOr, VK::U32, cur, add.id).id});
            }
            const uint32_t same = newId();
            body(OpLoad, {tInt_, same, acc});
            if (!all) { out = {same, VK::U32}; return true; }
            const Val allSame = bin(OpIEqual, VK::Bool, same, part.id);
            const Expr& pe = *e.args[2];
            if (pe.kind != Expr::Unary || pe.str != "&") reject(n + ": the predicate argument must be &variable");
            if (pred_) guardIf([&] { store(lv(*pe.args[0]), conv(allSame, VK::I32)); });
            else store(lv(*pe.args[0]), conv(allSame, VK::I32));
            out = select(allSame, part, {constU(0), VK::U32});
            return true;
        }
        return false;
    }

    Val atomic(const Expr& e) {
        if (target_.exactMath && discarded_ != &e)
            reject(e.str + "'s returned value depends on thread order (exact-math mode)");
        const std::string& n = e.str;
        static const std::map<std::string, int> kOps = {
            {"atomicAdd", 0}, {"atomicSub", 1}, {"atomicMin", 2}, {"atomicMax", 3}, {"atomicAnd", 4},
            {"atomicOr", 5}, {"atomicXor", 6}, {"atomicExch", 7}, {"atomicCAS", 8}};
        auto it = kOps.find(n);
        if (it == kOps.end()) reject("'" + n + "' is not supported on the GPU tier");
        const int which = it->second;
        if (e.args.size() != (which == 8 ? 3u : 2u)) reject(n + ": wrong number of arguments");
        LRef r = address(*e.args[0]);
        if (r.narrow || narrowBytes(r.ctype)) reject(n + " on 8/16-bit or __half data is not supported on the GPU tier");
        if (target_.int64Emulated && isInt(r.k) && is64(r.k)) {
            if (lockAll64_ || which == 2 || which == 3 || which == 7 || which == 8 || discarded_ != &e)
                return lockedAtomic64(e, which, r);
            usedSplit64_ = true;
            return splitAtomic64(e, which, r);
        }
        if (is64(r.k) && !target_.int64Emulated && lock64(r))   // no 64-bit atomics here: under a lock
            return isInt(r.k) ? lockedAtomic64(e, which, r) : floatAtomic(e, which, r);
        if (r.ptrHi && target_.int64Emulated && !isInt(r.k)) return floatAtomic(e, which, r);   // a double member, locked
        if (r.ptrHi) {   // a 64-bit struct member: through the buffer's 64-bit view
            if (!r.bufVar) reject(n + " on a 64-bit struct member outside global memory is not supported on the GPU tier");
            need64Atomics(n, r);
            r.ptr = newId();
            body(OpAccessChain, {pointer(SC_StorageBuffer, typeOf(VK::U64)), r.ptr, uintView(r.bufVar, VK::F64), constU(0), r.bufIdx});
            r.ptrHi = 0;
            if (!isInt(r.k)) { r.bits = true; return floatAtomic(e, which, r); }   // a double: CAS on the bits at r.ptr
        }
        if (!isInt(r.k)) return floatAtomic(e, which, r);
        if (is64(r.k)) need64Atomics(n, r);
        if (r.bufParam >= 0) written_.insert(r.bufParam);
        const uint32_t scope = constU(r.sc == SC_Workgroup ? Scope_Workgroup : Scope_Device);
        const uint32_t sem = constU(0);
        const Val v = conv(rv(*e.args[1]), r.k);
        const uint32_t id = newId();
        const uint32_t t = typeOf(r.k);
        if (which == 8) {
            const Val nv = conv(rv(*e.args[2]), r.k);
            body(OpAtomicCompareExchange, {t, id, r.ptr, scope, sem, sem, nv.id, v.id});
            return {id, r.k};
        }
        static const uint16_t kS[] = {OpAtomicIAdd, OpAtomicISub, OpAtomicSMin, OpAtomicSMax,
                                      OpAtomicAnd, OpAtomicOr, OpAtomicXor, OpAtomicExchange};
        uint16_t op = kS[which];
        if (!isSigned(r.k) && which == 2) op = OpAtomicUMin;
        if (!isSigned(r.k) && which == 3) op = OpAtomicUMax;
        body(op, {t, id, r.ptr, scope, sem, v.id});
        return {id, r.k};
    }

    // A 64-bit atomic the device has no 64-bit atomic for — 64-bit integers emulated as
    // 32-bit pairs (Apple GPUs, no shaderInt64), or native 64-bit integers without
    // shaderBufferInt64Atomics / shaderSharedInt64Atomics for that memory — runs under a
    // spin lock: a word of the lock buffer (hashed from the 64-bit word's index in global
    // memory, from the workgroup for __shared__ memory). A thread takes it with a
    // compare-and-swap (acquire), reads the value, writes the result and releases it
    // (release) in the same loop iteration as it won, so threads of one subgroup that lose
    // simply retry — no thread waits on another that cannot run. The old value is one
    // snapshot, so every atomic (min, max, exchange, compare-and-swap, add/sub/and/or/xor
    // whose value is used, double add/exchange) is exact.
    uint32_t lockBuffer() {
        if (lockBinding_ < 0) {
            lockBinding_ = (int)out_->numBuffers++;
            lockVar_ = newId();
            emit(globals_, OpVariable, {pointer(SC_StorageBuffer, bufferStruct(VK::U32)), lockVar_, SC_StorageBuffer});
            emit(annots_, OpDecorate, {lockVar_, Dec_DescriptorSet, 0});
            emit(annots_, OpDecorate, {lockVar_, Dec_Binding, (uint32_t)lockBinding_});
        }
        return lockVar_;
    }
    // Where a locked 64-bit value lives: its two 32-bit words (lo, hi) — accessed with
    // 32-bit atomic loads and stores — or, in native __shared__ memory (no 32-bit view of
    // it), the whole 64-bit element (`whole`, of kind `wholeK`), accessed plainly under
    // the lock (workgroup memory, ordered by the lock's acquire and release).
    struct Loc64 { uint32_t lo = 0, hi = 0, whole = 0; VK wholeK = VK::U64; uint32_t sc = SC_Function; uint32_t bufIdx = 0; };
    Loc64 loc64(const LRef& r) {
        Loc64 L;
        L.sc = r.sc;
        L.bufIdx = r.bufVar ? r.bufIdx : 0;
        if (r.ptrHi) { L.lo = r.ptr; L.hi = r.ptrHi; return L; }   // a struct member's words
        auto chain = [&](uint32_t base, std::vector<uint32_t> idx) {
            const uint32_t id = newId();
            std::vector<uint32_t> ops = {pointer(r.sc, tInt_), id, base};
            ops.insert(ops.end(), idx.begin(), idx.end());
            bodyv(OpAccessChain, ops);
            return id;
        };
        if (r.bufVar && !r.bits && (!target_.int64Emulated || r.k == VK::F64)) {   // its words in the 32-bit view
            const uint32_t view = uintView(r.bufVar, VK::F32);
            const Val w = bin(OpIMul, VK::U32, r.bufIdx, constU(2));
            L.lo = chain(view, {constU(0), w.id});
            L.hi = chain(view, {constU(0), bin(OpIAdd, VK::U32, w.id, constU(1)).id});
        } else if (target_.int64Emulated) {   // a uvec2 element
            L.lo = chain(r.ptr, {constU(0)});
            L.hi = chain(r.ptr, {constU(1)});
        } else {
            L.whole = r.ptr;
            L.wholeK = r.bits ? bitsKind(r.k) : r.k;
        }
        return L;
    }
    // The value of kind k (64-bit) from its words / its words from the value.
    Val fromWords(Val lo, Val hi, VK k) {
        const Val uv = pack64(lo, hi, k);
        if (typeOf(k) == uvec2()) return uv;
        return un(OpBitcast, k, uv.id);
    }
    Val asWords(Val v) {
        if (typeOf(v.k) == uvec2()) return v;
        const uint32_t id = newId();
        body(OpBitcast, {uvec2(), id, v.id});
        return {id, VK::U64};
    }
    Val lockedAtomic64(const Expr& e, int which, LRef& r) {
        const Val v = conv(rv(*e.args[1]), r.k);
        const Val nv = which == 8 ? conv(rv(*e.args[2]), r.k) : Val{};
        const Loc64 L = loc64(r);
        if (r.bufParam >= 0) written_.insert(r.bufParam);
        const bool sgn = isSigned(r.k);
        const bool emu = target_.int64Emulated;
        return lockedRMW64(L, r.k, [&](Val old) -> Val {
            switch (which) {
            case 0: return emu ? add64(old, v, r.k) : bin(OpIAdd, r.k, old.id, v.id);
            case 1: return emu ? sub64(old, v, r.k) : bin(OpISub, r.k, old.id, v.id);
            case 2: return select(emu ? lt64(v, old, sgn) : bin(sgn ? OpSLessThan : OpULessThan, VK::Bool, v.id, old.id), v, old);
            case 3: return select(emu ? lt64(old, v, sgn) : bin(sgn ? OpSLessThan : OpULessThan, VK::Bool, old.id, v.id), v, old);
            case 4: return bin(OpBitwiseAnd, r.k, old.id, v.id);
            case 5: return bin(OpBitwiseOr, r.k, old.id, v.id);
            case 6: return bin(OpBitwiseXor, r.k, old.id, v.id);
            case 7: return v;
            default: return select(emu ? eq64(old, v) : bin(OpIEqual, VK::Bool, old.id, v.id), nv, old);
            }
        });
    }
    // Read-modify-write of the 64-bit value at L (of kind k) under its lock; returns the
    // old value.
    Val lockedRMW64(const Loc64& L, VK k, const std::function<Val(Val)>& result) {
        usedLocked64_ = true;
        const uint32_t tk = typeOf(k);
        auto plainLoad = [&]() {
            if (L.whole) {
                const uint32_t id = newId();
                body(OpLoad, {typeOf(L.wholeK), id, L.whole});
                return L.wholeK == k ? Val{id, k} : un(OpBitcast, k, id);
            }
            return fromWords(loadU(L.lo), loadU(L.hi), k);
        };
        auto plainStore = [&](Val nw) {
            if (L.whole) {
                body(OpStore, {L.whole, L.wholeK == k ? nw.id : un(OpBitcast, L.wholeK, nw.id).id});
                return;
            }
            const Val w = asWords(nw);
            body(OpStore, {L.lo, word64(w.id, 0).id});
            body(OpStore, {L.hi, word64(w.id, 1).id});
        };
        if (L.sc != SC_StorageBuffer && L.sc != SC_Workgroup) {   // per-thread memory: no other thread sees it
            const Val old = plainLoad();
            plainStore(result(old));
            return old;
        }
        const uint32_t locks = lockBuffer();
        Val idx;
        if (L.sc == SC_StorageBuffer) {
            idx = bin(OpBitwiseAnd, VK::U32, L.bufIdx, constU(kSpirvGlobalLocks - 1));
        } else {   // __shared__: one lock per workgroup (hashed)
            const uint32_t g = newId();
            body(OpLoad, {tUvec3_, g, groupId_});
            auto comp = [&](uint32_t c) { const uint32_t id = newId(); body(OpCompositeExtract, {tInt_, id, g, c}); return Val{id, VK::U32}; };
            Val hsh = u32op(OpIAdd, comp(0), u32op(OpIMul, comp(1), u32c(0x9E3779B1u)));
            hsh = u32op(OpIAdd, hsh, u32op(OpIMul, comp(2), u32c(0x85EBCA77u)));
            hsh = u32op(OpBitwiseXor, hsh, u32op(OpShiftRightLogical, hsh, u32c(15)));
            idx = u32op(OpIAdd, u32op(OpBitwiseAnd, hsh, u32c(kSpirvGroupLocks - 1)), u32c(kSpirvGlobalLocks));
        }
        const uint32_t lp = newId();
        body(OpAccessChain, {pointer(SC_StorageBuffer, tInt_), lp, locks, constU(0), idx.id});
        const uint32_t dataScope = constU(L.sc == SC_Workgroup ? Scope_Workgroup : Scope_Device);
        const uint32_t dev = constU(Scope_Device), relaxed = constU(0);
        // Acquire / Release | UniformMemory | WorkgroupMemory
        const uint32_t acq = constU(0x2 | 0x40 | 0x100), rel = constU(0x4 | 0x40 | 0x100);
        const uint32_t oldVar = localVar(tk), doneVar = localVar(typeOf(VK::Bool));
        body(OpStore, {doneVar, constBool(false)});
        body(OpStore, {oldVar, constOf(k, 0).id});
        const uint32_t header = newId(), bodyL = newId(), crit = newId(), after = newId(), cont = newId(), merge = newId();
        branch(header);
        label(header);
        body(OpLoopMerge, {merge, cont, 0});
        branch(bodyL);
        label(bodyL);
        // One lane of the subgroup tries at a time (the elected lane; the others loop):
        // a lane never spins against a lane of its own subgroup, which devices that run
        // a subgroup in lockstep without forward-progress guarantees (Apple GPUs) hang on.
        const uint32_t gotVar = localVar(tInt_), tryL = newId(), tried = newId();
        body(OpStore, {gotVar, constU(1)});
        const uint32_t elected = newId();
        body(OpGroupNonUniformElect, {typeOf(VK::Bool), elected, constU(Scope_Subgroup)});
        body(OpSelectionMerge, {tried, 0});
        body(OpBranchConditional, {elected, tryL, tried});
        fn_.open = false;
        label(tryL);
        const uint32_t got = newId();
        body(OpAtomicCompareExchange, {tInt_, got, lp, dev, acq, relaxed, constU(1), constU(0)});
        body(OpStore, {gotVar, got});
        branch(tried);
        label(tried);
        const Val won = bin(OpIEqual, VK::Bool, loadU(gotVar).id, constU(0));
        body(OpSelectionMerge, {after, 0});
        body(OpBranchConditional, {won.id, crit, after});
        fn_.open = false;
        label(crit);
        // Device-scope fences after taking the lock and before releasing it order the critical
        // section's reads and writes against the lock: the CAS's Acquire and the store's Release
        // alone are lost where atomics are only relaxed (Metal, under MoltenVK), and the next
        // holder then reads a value from before the last update (a lost update). The Metal tier's
        // VGRE_FENCE64 is the same pair.
        const uint32_t fenceSem = constU(0x8 | 0x40 | 0x100);   // AcquireRelease | Uniform | Workgroup memory
        body(OpMemoryBarrier, {dev, fenceSem});
        Val old;
        if (L.whole) {
            old = plainLoad();
            plainStore(result(old));
        } else {
            auto aload = [&](uint32_t ptr) { const uint32_t id = newId(); body(OpAtomicLoad, {tInt_, id, ptr, dataScope, relaxed}); return Val{id, VK::U32}; };
            old = fromWords(aload(L.lo), aload(L.hi), k);
            const Val w = asWords(result(old));
            body(OpAtomicStore, {L.lo, dataScope, relaxed, word64(w.id, 0).id});
            body(OpAtomicStore, {L.hi, dataScope, relaxed, word64(w.id, 1).id});
        }
        body(OpMemoryBarrier, {dev, fenceSem});
        body(OpAtomicStore, {lp, dev, rel, constU(0)});
        body(OpStore, {oldVar, old.id});
        body(OpStore, {doneVar, constBool(true)});
        branch(after);
        label(after);
        const uint32_t done = newId();
        body(OpLoad, {typeOf(VK::Bool), done, doneVar});
        body(OpBranchConditional, {done, merge, cont});
        fn_.open = false;
        label(cont);
        branch(header);
        label(merge);
        const uint32_t res = newId();
        body(OpLoad, {tk, res, oldVar});
        return {res, k};
    }
    Val loadU(uint32_t ptr) { const uint32_t id = newId(); body(OpLoad, {tInt_, id, ptr}); return {id, VK::U32}; }

    // A 64-bit integer atomic on emulated 64-bit integers used as a statement, as two
    // 32-bit atomics on its words: add (sub) carries (borrows) into the high word what its
    // own low-word update carried, so the words end up holding the exact 64-bit result
    // whatever the order; and/or/xor act on each word. (Plain loads of the location while
    // other threads update it may see one word updated and not the other.)
    Val splitAtomic64(const Expr& e, int which, LRef& r) {
        uint32_t lo = r.ptr, hi = r.ptrHi;
        if (!hi) {
            lo = newId();
            hi = newId();
            body(OpAccessChain, {pointer(r.sc, tInt_), lo, r.ptr, constU(0)});
            body(OpAccessChain, {pointer(r.sc, tInt_), hi, r.ptr, constU(1)});
        }
        if (r.bufParam >= 0) written_.insert(r.bufParam);
        const uint32_t scope = constU(r.sc == SC_Workgroup ? Scope_Workgroup : Scope_Device);
        const uint32_t sem = constU(0);
        const Val v = conv(rv(*e.args[1]), r.k);
        const Val vlo = word64(v.id, 0), vhi = word64(v.id, 1);
        auto at = [&](uint16_t op, uint32_t ptr, Val x) {
            const uint32_t id = newId();
            body(op, {tInt_, id, ptr, scope, sem, x.id});
            return Val{id, VK::U32};
        };
        Val oldLo, oldHi;
        if (which == 0) {
            oldLo = at(OpAtomicIAdd, lo, vlo);
            const Val carry = boolTo32(bin(OpULessThan, VK::Bool, u32op(OpIAdd, oldLo, vlo).id, oldLo.id));
            oldHi = at(OpAtomicIAdd, hi, u32op(OpIAdd, vhi, carry));
        } else if (which == 1) {
            oldLo = at(OpAtomicISub, lo, vlo);
            const Val borrow = boolTo32(bin(OpULessThan, VK::Bool, oldLo.id, vlo.id));
            oldHi = at(OpAtomicISub, hi, u32op(OpIAdd, vhi, borrow));
        } else {
            const uint16_t op = which == 4 ? OpAtomicAnd : which == 5 ? OpAtomicOr : OpAtomicXor;
            oldLo = at(op, lo, vlo);
            oldHi = at(op, hi, vhi);
        }
        return pack64(oldLo, oldHi, r.k);   // (a statement: never read)
    }

    // The same storage buffer seen as 32-bit words: a second variable on the
    // binding (both are Aliased), so float atomics can run on the bits.
    uint32_t uintView(uint32_t floatVar, VK fk) {
        const uint64_t key = (uint64_t)floatVar << 1 | (is64(fk) ? 1u : 0u);   // a 32- and a 64-bit view may coexist
        auto it = uintAlias_.find(key);
        if (it != uintAlias_.end()) return it->second;
        const uint32_t v = newId();
        emit(globals_, OpVariable, {pointer(SC_StorageBuffer, bufferStruct(bitsKind(fk))), v, SC_StorageBuffer});
        emit(annots_, OpDecorate, {v, Dec_DescriptorSet, 0});
        emit(annots_, OpDecorate, {v, Dec_Binding, bufBinding_.at(floatVar)});
        emit(annots_, OpDecorate, {v, Dec_Aliased});
        uintAlias_[key] = v;
        return v;
    }

    // atomicAdd / atomicExch on a float in global memory. Exchange swaps the bits;
    // add is a compare-and-swap loop on the bits (the portable form of
    // VK_EXT_shader_atomic_float, available on every Vulkan device).
    Val floatAtomic(const Expr& e, int which, const LRef& r) {
        const std::string& n = e.str;
        if (target_.exactMath) reject(n + " on floating point depends on thread order (exact-math mode)");
        if (which != 0 && which != 7) reject(n + " is not defined for floating point (CUDA has atomicAdd/atomicExch)");
        if (!r.bufVar && !r.bits) reject(n + " on a float in per-thread memory is not supported on the GPU tier");
        const VK fk = r.k, bk = bitsKind(fk);
        if (fk == VK::F64 && lock64(r)) {   // under the 64-bit word's lock
            const Loc64 L = loc64(r);
            if (r.bufParam >= 0) written_.insert(r.bufParam);
            const Val v = conv(rv(*e.args[1]), fk);
            return lockedRMW64(L, fk, [&](Val o) -> Val { return which == 7 ? v : bin(OpFAdd, fk, o.id, v.id); });
        }
        if (fk == VK::F64) need64Atomics(n, r);
        if (r.bufParam >= 0) written_.insert(r.bufParam);
        const uint32_t scope = constU(r.sc == SC_Workgroup ? Scope_Workgroup : Scope_Device), sem = constU(0);
        const uint32_t tb = typeOf(bk);
        uint32_t up = r.ptr;   // a __shared__ float is already integer storage
        if (!r.bits) {
            up = newId();
            body(OpAccessChain, {pointer(SC_StorageBuffer, tb), up, uintView(r.bufVar, fk), constU(0), r.bufIdx});
        }
        const Val v = conv(rv(*e.args[1]), fk);
        if (which == 7) {
            const Val vb = un(OpBitcast, bk, v.id);
            const uint32_t old = newId();
            body(OpAtomicExchange, {tb, old, up, scope, sem, vb.id});
            return un(OpBitcast, fk, old);
        }
        const uint32_t cur = localVar(tb);
        const uint32_t first = newId();
        body(OpLoad, {tb, first, up});
        body(OpStore, {cur, first});
        const uint32_t header = newId(), bodyL = newId(), cont = newId(), merge = newId();
        branch(header);
        label(header);
        body(OpLoopMerge, {merge, cont, 0});
        branch(bodyL);
        label(bodyL);
        const uint32_t expect = newId();
        body(OpLoad, {tb, expect, cur});
        const Val sum = bin(OpFAdd, fk, un(OpBitcast, fk, expect).id, v.id);
        const Val sb = un(OpBitcast, bk, sum.id);
        const uint32_t prev = newId();
        body(OpAtomicCompareExchange, {tb, prev, up, scope, sem, sem, sb.id, expect});
        body(OpStore, {cur, prev});
        const Val done = bin(OpIEqual, VK::Bool, prev, expect);
        body(OpBranchConditional, {done.id, merge, cont});
        fn_.open = false;
        label(cont);
        branch(header);
        label(merge);
        const uint32_t got = newId();
        body(OpLoad, {tb, got, cur});
        return un(OpBitcast, fk, got);
    }

    // Whether a 64-bit atomic on `r`'s memory runs under a lock: always where 64-bit
    // integers are emulated, else where the device has no 64-bit atomics for that memory.
    bool lock64(const LRef& r) const {
        if (target_.int64Emulated) return true;
        if (r.sc == SC_Workgroup) return !target_.atomic64Shared;
        if (r.sc == SC_StorageBuffer) return !target_.atomic64 && (r.bufVar || r.ptrHi);
        return true;   // per-thread memory
    }
    // A 64-bit atomic on `r`'s memory: the device must support it there.
    void need64Atomics(const std::string& n, const LRef& r) {
        const bool shared = r.sc == SC_Workgroup;
        if (target_.int64Emulated)
            reject(n + " on 64-bit data needs native 64-bit integers with " +
                   (shared ? "shaderSharedInt64Atomics" : "shaderBufferInt64Atomics") +
                   " (64-bit integers are emulated with 32-bit pairs on this device)");
        if (shared ? !target_.atomic64Shared : !target_.atomic64)
            reject(n + " on 64-bit data in " + (shared ? "__shared__" : "global") +
                   " memory needs a device with " + (shared ? "shaderSharedInt64Atomics" : "shaderBufferInt64Atomics"));
        usesI64Atomics_ = true;
    }

    Val helperCall(const Kernel& h, const Expr& e) {
        if (!h.tparams.empty()) reject("template helper '" + h.name + "' was not instantiated");
        if (h.params.size() != e.args.size()) reject("'" + h.name + "': wrong number of arguments");
        auto found = helpers_.find(h.name);
        if (found == helpers_.end()) {
            if (generating_.count(h.name)) reject("recursive __device__ functions are not supported on the GPU tier");
            generateHelper(h);
            found = helpers_.find(h.name);
        }
        const HelperFn& hf = found->second;
        std::vector<uint32_t> ops = {typeOf(hf.ret), 0, hf.id};
        for (size_t i = 0; i < e.args.size(); ++i) {
            const Type& pt = hf.params[i];
            ops.push_back(toCType(rv(*e.args[i]), pt, storageKind(pt)).id);
        }
        const uint32_t id = newId();
        ops[1] = id;
        bodyv(OpFunctionCall, ops);
        return {hf.ret == VK::Void ? 0 : id, hf.ret};
    }

    void generateHelper(const Kernel& h) {
        generating_.insert(h.name);
        HelperFn hf;
        hf.id = newId();
        hf.retType = h.returnType;
        if (h.returnType.ptr != 0) reject("helpers returning pointers are not supported on the GPU tier");
        hf.ret = h.returnType.base == Type::Void ? VK::Void : storageKind(h.returnType);
        std::vector<uint32_t> ptypes;
        for (const Param& p : h.params) {
            if (p.type.ptr != 0) reject("helper '" + h.name + "' takes a pointer (not supported on the GPU tier)");
            ptypes.push_back(typeOf(storageKind(p.type)));
            hf.params.push_back(p.type);
        }
        FnState saved = std::move(fn_);
        fn_ = FnState{};
        fn_.ret = hf.ret;
        fn_.retType = h.returnType;
        emit(fn_.head, OpFunction, {typeOf(hf.ret), hf.id, 0, functionType(typeOf(hf.ret), ptypes)});
        std::vector<uint32_t> pids;
        for (uint32_t pt : ptypes) {
            const uint32_t pid = newId();
            emit(fn_.head, OpFunctionParameter, {pt, pid});
            pids.push_back(pid);
        }
        startFunction();
        for (size_t i = 0; i < h.params.size(); ++i) {   // parameters are mutable locals in C
            Var v;
            v.kind = Var::Scalar;
            v.k = storageKind(h.params[i].type);
            v.ctype = h.params[i].type;
            v.var = localVar(typeOf(v.k));
            body(OpStore, {v.var, pids[i]});
            fn_.scopes.back()[h.params[i].name] = v;
        }
        helpers_[h.name] = hf;   // visible before the body (calls are resolved by name)
        for (const auto& s : h.body) stmt(*s);
        finishFunction();
        fn_ = std::move(saved);
        generating_.erase(h.name);
    }

    // ── Statements ─────────────────────────────────────────────────────────────
    void stmts(const std::vector<StmtPtr>& list) {
        fn_.scopes.emplace_back();
        for (const auto& s : list) stmt(*s);
        fn_.scopes.pop_back();
    }

    void stmt(const Stmt& s) {
        if (!fn_.open) return;   // unreachable code after break/continue/return
        switch (s.kind) {
            case Stmt::Empty: return;
            case Stmt::Block: {
                // `T a = …, b = …;` parses as a block of declarations that belong
                // to the enclosing scope; any other block opens a scope.
                bool declGroup = !s.body.empty();
                for (const auto& c : s.body) declGroup &= c->kind == Stmt::VarDecl;
                if (declGroup) { for (const auto& c : s.body) stmt(*c); }
                else stmts(s.body);
                return;
            }
            case Stmt::ExprStmt:
                if (s.expr) {   // a call whose value is discarded (an atomic's old value unused)
                    discarded_ = s.expr.get();
                    rv(*s.expr);
                    discarded_ = nullptr;
                }
                return;
            case Stmt::VarDecl: declare(s); return;
            case Stmt::If: ifStmt(s); return;
            case Stmt::For: case Stmt::While: forStmt(s); return;
            case Stmt::DoWhile: doWhile(s); return;
            case Stmt::Break: {
                if (pred_ && fn_.isKernel && !fn_.loops.empty() && fn_.loops.back().wrapper) {   // the predicated loop's
                    if (predLoops_.empty()) reject("break out of a switch that contains warp intrinsics or __syncthreads");
                    storeB(predLoops_.back().brk, true);
                    storeB(activeVar_, false);
                    escape();
                    return;
                }
                if (fn_.loops.empty()) reject("break outside a loop or switch");
                fn_.loops.back().breakUsed = true;
                branch(fn_.loops.back().merge);
                return;
            }
            case Stmt::Continue: {
                LoopCtx* loop = nullptr;
                for (auto it = fn_.loops.rbegin(); it != fn_.loops.rend() && !loop; ++it)
                    if (it->cont) loop = &*it;
                if (!loop) reject("continue outside a loop");
                if (pred_ && fn_.isKernel && loop->wrapper) {   // the predicated loop's
                    if (predLoops_.empty()) reject("continue outside a loop");
                    storeB(predLoops_.back().cnt, true);
                    storeB(activeVar_, false);
                    escape();
                    return;
                }
                loop->contUsed = true;
                branch(loop->cont);
                return;
            }
            case Stmt::Return: {
                if (pred_ && fn_.isKernel) {   // the thread is done: inactive from here on
                    // (in an inlined helper: done with the helper, its result stored)
                    if (s.expr) { if (helperCtx_.empty()) rv(*s.expr); else storeReturn(*s.expr); }
                    storeB(aliveVar_, false);
                    storeB(activeVar_, false);
                    escape();
                    return;
                }
                if (fn_.ret == VK::Void) {
                    if (s.expr) rv(*s.expr);
                    body(OpReturn, {});
                } else {
                    if (!s.expr) reject("return without a value in a non-void helper");
                    body(OpReturnValue, {toCType(rv(*s.expr), fn_.retType, fn_.ret).id});
                }
                fn_.open = false;
                return;
            }
            case Stmt::Switch: switchStmt(s); return;
            case Stmt::Case: case Stmt::Default: reject("case label outside a switch");
        }
        reject("unsupported statement");
    }

    void declare(const Stmt& s) {
        if (s.isExternShared) reject("dynamic extern __shared__ memory is not supported on the GPU tier");
        if (s.type.ptr != 0) {
            if (s.type.ptr != 1 || s.arraySize > 0 || s.isShared) reject("this pointer variable is not supported on the GPU tier");
            if (!s.expr) reject("pointer variables must be initialised on the GPU tier");
            const PtrVal p = ptrOf(*s.expr);
            Type elem = s.type;
            elem.ptr = 0;
            checkView(p.base, elem);
            Var v;
            v.kind = Var::Ptr;
            v.k = p.base.k;
            v.ctype = elem;
            v.base = std::make_shared<Var>(p.base);
            v.var = localVar(tInt_);
            body(OpStore, {v.var, p.off.id});
            fn_.scopes.back()[s.name] = v;
            return;
        }
        if (s.arrayDims.size() > 1) reject("multi-dimensional arrays are not supported on the GPU tier");
        if (isStructType(s.type)) {   // words: W for a struct, W·N for an array of them
            const SLay& L = layout(s.type);
            const uint32_t n = s.arraySize > 0 ? (uint32_t)s.arraySize : 1;
            Var v;
            v.kind = s.arraySize > 0 ? Var::Array : Var::StructVar;
            v.k = VK::U32;
            v.ctype = s.type;
            const uint32_t objType = arrayType(tInt_, L.words * n);
            if (s.isShared) {
                if (s.expr) reject("__shared__ variables cannot have initialisers");
                v.sc = SC_Workgroup;
                v.var = newId();
                emit(globals_, OpVariable, {pointer(SC_Workgroup, objType), v.var, SC_Workgroup});
                sharedBytes_ += L.words * n * 4;
            } else {
                v.sc = SC_Function;
                v.var = localVar(objType);
            }
            if (s.expr) {
                if (s.arraySize > 0) reject("array initialisers are not supported on the GPU tier");
                SLoc d;
                d.p = {v, {constU(0), VK::I32}, v.ctype};
                d.lay = &L;
                structAssign(d, *s.expr);
            }
            fn_.scopes.back()[s.name] = v;
            return;
        }
        Var v;
        v.k = storageKind(s.type);
        v.ctype = s.type;
        // a shared float (and, with 64-bit integers, a shared double) is stored as its bits (float atomics)
        v.bits = s.isShared && (v.k == VK::F32 || (v.k == VK::F64 && target_.int64));
        const uint32_t elem = v.bits ? typeOf(bitsKind(v.k)) : typeOf(v.k);
        const bool isArray = s.arraySize > 0;
        const uint32_t objType = isArray ? arrayType(elem, (uint32_t)s.arraySize) : elem;
        v.kind = isArray ? Var::Array : Var::Scalar;
        if (s.isShared) {
            if (s.expr) reject("__shared__ variables cannot have initialisers");
            v.sc = SC_Workgroup;
            v.var = newId();
            emit(globals_, OpVariable, {pointer(SC_Workgroup, objType), v.var, SC_Workgroup});
            sharedBytes_ += (uint32_t)(isArray ? s.arraySize : 1) * bytesOf(v.k);
        } else {
            v.sc = SC_Function;
            v.var = localVar(objType);
            if (s.expr) {
                if (isArray) reject("array initialisers are not supported on the GPU tier");
                LRef r; r.ptr = v.var; r.k = v.k; r.ctype = v.ctype;
                store(r, rv(*s.expr));
            }
        }
        fn_.scopes.back()[s.name] = v;
    }

    void ifStmt(const Stmt& s) {
        const Val c = truth(rv(*s.expr));
        const bool hasElse = !s.elseBody.empty();
        const uint32_t lt = newId(), lf = hasElse ? newId() : 0, merge = newId();
        body(OpSelectionMerge, {merge, 0});
        body(OpBranchConditional, {c.id, lt, hasElse ? lf : merge});
        fn_.open = false;
        bool reach = !hasElse;
        label(lt);
        stmts(s.body);
        if (fn_.open) { branch(merge); reach = true; }
        if (hasElse) {
            label(lf);
            stmts(s.elseBody);
            if (fn_.open) { branch(merge); reach = true; }
        }
        if (reach) label(merge); else deadLabel(merge);
    }

    void forStmt(const Stmt& s) {
        fn_.scopes.emplace_back();   // the init declaration's scope
        if (s.kind == Stmt::For && s.forInit) stmt(*s.forInit);
        const Expr* cond = s.kind == Stmt::For ? s.forCond.get() : s.expr.get();
        const uint32_t header = newId(), condL = newId(), bodyL = newId(), cont = newId(), merge = newId();
        branch(header);
        label(header);
        body(OpLoopMerge, {merge, cont, 0});
        branch(condL);
        label(condL);
        if (cond) {
            const Val c = truth(rv(*cond));
            body(OpBranchConditional, {c.id, bodyL, merge});
            fn_.open = false;
        } else {
            branch(bodyL);
        }
        fn_.loops.push_back({merge, cont});
        label(bodyL);
        stmts(s.body);
        const bool fellThrough = fn_.open;
        if (fn_.open) branch(cont);
        const LoopCtx lc = fn_.loops.back();
        fn_.loops.pop_back();
        label(cont);
        if ((fellThrough || lc.contUsed) && s.kind == Stmt::For && s.forIncr) rv(*s.forIncr);
        branch(header);
        if (cond || lc.breakUsed) label(merge); else deadLabel(merge);
        if (lc.escape) escapeCheck();
        fn_.scopes.pop_back();
    }

    static bool constInt(const Expr& e, int64_t& v) {
        switch (e.kind) {
            case Expr::IntLit: v = e.ival; return true;
            case Expr::Cast: return !e.args.empty() && constInt(*e.args[0], v);
            case Expr::Unary: {
                int64_t a;
                if (e.args.empty() || !constInt(*e.args[0], a)) return false;
                if (e.str == "-") v = -a; else if (e.str == "+") v = a;
                else if (e.str == "~") v = ~a; else if (e.str == "!") v = !a;
                else return false;
                return true;
            }
            case Expr::Binary: {
                int64_t a, b;
                if (e.args.size() != 2 || !constInt(*e.args[0], a) || !constInt(*e.args[1], b)) return false;
                const std::string& o = e.str;
                if (o == "+") v = a + b; else if (o == "-") v = a - b; else if (o == "*") v = a * b;
                else if (o == "/") { if (!b) return false; v = a / b; }
                else if (o == "%") { if (!b) return false; v = a % b; }
                else if (o == "<<") v = a << b; else if (o == ">>") v = a >> b;
                else if (o == "&") v = a & b; else if (o == "|") v = a | b; else if (o == "^") v = a ^ b;
                else return false;
                return true;
            }
            default: return false;
        }
    }

    // switch → OpSwitch. Consecutive labels share one case block; C fall-through
    // becomes a branch to the next case block (the next OpSwitch target).
    void switchStmt(const Stmt& s) {
        Val sel = rv(*s.expr);
        sel = conv(sel, promote(sel.k));
        if (!isInt(sel.k)) reject("switch on a non-integer");
        const bool wide = is64(sel.k);                     // 64-bit selector: two-word literals
        std::vector<uint32_t> blockOf(s.body.size(), 0);   // statement → case block starting there
        std::vector<std::pair<uint64_t, uint32_t>> cases; // literal (converted to the selector's type) → block
        std::vector<uint32_t> order;                       // case blocks in source order
        uint32_t pending = 0, dflt = 0;
        std::set<uint64_t> seen;
        auto pendingBlock = [&] {
            if (!pending) { pending = newId(); order.push_back(pending); }
            return pending;
        };
        for (size_t i = 0; i < s.body.size(); ++i) {
            const Stmt& st = *s.body[i];
            if (st.kind == Stmt::Case) {
                int64_t v = 0;
                if (!constInt(*st.expr, v)) reject("case label must be a constant integer");
                const uint64_t lit = wide ? (uint64_t)v : (uint64_t)(uint32_t)v;
                if (!seen.insert(lit).second) reject("duplicate case label");
                cases.push_back({lit, pendingBlock()});
            } else if (st.kind == Stmt::Default) {
                if (dflt) reject("multiple default labels");
                dflt = pendingBlock();
            } else if (pending) {
                blockOf[i] = pending;
                pending = 0;
            }
        }
        const uint32_t trailing = pending;   // labels with no statement after them
        // A 64-bit selector switches on the 32-bit index of its matching label (one past
        // the last for none): Metal (through MoltenVK) rejects a switch on a 64-bit value.
        if (wide) {
            Val idx{constU((uint32_t)cases.size()), VK::U32};
            for (size_t j = 0; j < cases.size(); ++j) {
                const Val hit = bin(OpIEqual, VK::Bool, sel.id, constBits(i64Type(), cases[j].first, true));
                idx = select(hit, Val{constU((uint32_t)j), VK::U32}, idx);
            }
            sel = idx;
        }
        const uint32_t merge = newId();
        body(OpSelectionMerge, {merge, 0});
        std::vector<uint32_t> ops = {sel.id, dflt ? dflt : merge};
        for (uint32_t blk : order)            // targets in source order (fall-through rule)
            for (size_t j = 0; j < cases.size(); ++j)
                if (cases[j].second == blk) {
                    ops.push_back(wide ? (uint32_t)j : (uint32_t)cases[j].first);
                    ops.push_back(cases[j].second);
                }
        bodyv(OpSwitch, ops);
        fn_.open = false;
        fn_.loops.push_back({merge, 0});
        fn_.scopes.emplace_back();
        for (size_t i = 0; i < s.body.size(); ++i) {
            if (blockOf[i]) {
                if (fn_.open) branch(blockOf[i]);   // fall through
                label(blockOf[i]);
            }
            const Stmt& st = *s.body[i];
            if (st.kind != Stmt::Case && st.kind != Stmt::Default) stmt(st);
        }
        if (trailing) {
            if (fn_.open) branch(trailing);
            label(trailing);
        }
        const bool fellOut = fn_.open;
        if (fn_.open) branch(merge);
        fn_.scopes.pop_back();
        const LoopCtx lc = fn_.loops.back();
        fn_.loops.pop_back();
        if (!dflt || fellOut || lc.breakUsed) label(merge); else deadLabel(merge);
        if (lc.escape) escapeCheck();
    }

    void doWhile(const Stmt& s) {
        const uint32_t header = newId(), bodyL = newId(), cont = newId(), merge = newId();
        branch(header);
        label(header);
        body(OpLoopMerge, {merge, cont, 0});
        branch(bodyL);
        fn_.loops.push_back({merge, cont});
        label(bodyL);
        stmts(s.body);
        const bool fellThrough = fn_.open;
        if (fn_.open) branch(cont);
        const LoopCtx lc = fn_.loops.back();
        fn_.loops.pop_back();
        label(cont);
        const bool contReach = fellThrough || lc.contUsed;
        if (contReach) {
            const Val c = truth(rv(*s.expr));
            body(OpBranchConditional, {c.id, header, merge});
            fn_.open = false;
        } else {
            branch(header);
        }
        if (contReach || lc.breakUsed) label(merge); else deadLabel(merge);
        if (lc.escape) escapeCheck();
    }

    // ── Predicated emission ────────────────────────────────────────────────────
    // Warp intrinsics (and __syncthreads) in divergent control flow on a device without
    // 32-wide subgroups: the warp exchange through workgroup memory needs every thread of
    // the block at each call, so the kernel body is emitted with the control flow around
    // such calls made block-uniform. Each thread carries `active` (it would be executing
    // this statement) and `alive` (it has not returned); per predicated loop, `brk` and
    // `cnt` (it left the loop / this iteration). A statement without such calls runs
    // inside `if (active)` (a one-pass loop around it lets its break / continue / return
    // leave it: they set the flags and clear `active`); an if, loop or block that contains
    // one runs for every thread with `active` narrowed to the threads taking it (a loop
    // repeats while any thread of the block still runs it); and in a statement with such
    // a call, the call's arguments are evaluated by the active threads, the call by all
    // of them (inactive lanes contribute nothing: not in ballots, votes, reductions or
    // matches, and not a shuffle source) and the rest of the statement by the active
    // threads again.
    void storeB(uint32_t var, bool v) { body(OpStore, {var, constBool(v)}); }
    void storeB(uint32_t var, Val v) { body(OpStore, {var, v.id}); }
    Val loadB(uint32_t var) {
        const uint32_t id = newId();
        body(OpLoad, {tBool_, id, var});
        return {id, VK::Bool};
    }
    Val laneActive() { return pred_ ? loadB(activeVar_) : Val{constBool(true), VK::Bool}; }
    Val andB(Val a, Val b) { return bin(OpLogicalAnd, VK::Bool, a.id, b.id); }
    // the thread has neither returned nor left the innermost predicated loop's iteration
    Val stillIn() {
        Val r = loadB(aliveVar_);
        if (!predLoops_.empty()) {
            const Val out = bin(OpLogicalOr, VK::Bool, loadB(predLoops_.back().brk).id, loadB(predLoops_.back().cnt).id);
            r = andB(r, not1(out));
        }
        return r;
    }
    // Leave the enclosing guarded statement (through every construct inside it).
    void escape() {
        LoopCtx& l = fn_.loops.back();
        l.breakUsed = true;
        if (!l.wrapper) l.escape = true;
        branch(l.merge);
    }
    void escapeCheck() {   // after an inner construct some threads left: leave the next one too
        const uint32_t out = newId(), m = newId();
        const Val a = laneActive();
        body(OpSelectionMerge, {m, 0});
        body(OpBranchConditional, {a.id, m, out});
        fn_.open = false;
        label(out);
        escape();
        label(m);
    }
    template <typename F> void guardIf(F f) {
        const Val a = laneActive();
        const uint32_t t = newId(), m = newId();
        body(OpSelectionMerge, {m, 0});
        body(OpBranchConditional, {a.id, t, m});
        fn_.open = false;
        label(t);
        f();
        if (fn_.open) branch(m);
        label(m);
    }
    // `e` evaluated by the active threads (the others get 0 / false).
    Val guardedEval(const Expr& e, bool asTruth) {
        const Val a = laneActive();
        const uint32_t t = newId(), f = newId(), m = newId();
        body(OpSelectionMerge, {m, 0});
        body(OpBranchConditional, {a.id, t, f});
        fn_.open = false;
        label(t);
        Val v = rv(e);
        if (asTruth) v = truth(v);
        if (v.k == VK::Void || !v.id) reject("a value is needed here");
        const uint32_t ty = v.k == VK::Bool ? tBool_ : typeOf(v.k);
        const uint32_t var = localVar(ty);
        body(OpStore, {var, v.id});
        branch(m);
        label(f);
        body(OpStore, {var, v.k == VK::Bool ? constBool(false) : constOf(v.k, 0).id});
        branch(m);
        label(m);
        const uint32_t id = newId();
        body(OpLoad, {ty, id, var});
        return {id, v.k};
    }
    static bool syncName(const std::string& n) { return isWarpIntrinsicName(n) || n.rfind("__syncthreads", 0) == 0; }
    const Kernel* helperNamed(const std::string& n) const {
        for (const auto& kp : mod_.kernels)
            if (kp->name == n && !kp->isGlobal) return kp.get();
        return nullptr;
    }
    bool helperSyncs(const Kernel& h) {
        auto it = syncFns_.find(h.name);
        if (it != syncFns_.end()) return it->second == 1;
        syncFns_[h.name] = 2;   // recursion is rejected elsewhere
        bool r = false;
        for (const auto& st : h.body) r = r || usesSync(*st);
        syncFns_[h.name] = r ? 1 : 0;
        return r;
    }
    bool usesSync(const Expr& e) {
        if (e.kind == Expr::Call) {
            if (syncName(e.str)) return true;
            if (const Kernel* h = helperNamed(e.str); h && helperSyncs(*h)) return true;
        }
        for (const auto& a : e.args) if (a && usesSync(*a)) return true;
        return false;
    }
    bool usesSync(const Stmt& s) {
        if (s.expr && usesSync(*s.expr)) return true;
        if (s.forCond && usesSync(*s.forCond)) return true;
        if (s.forIncr && usesSync(*s.forIncr)) return true;
        if (s.forInit && usesSync(*s.forInit)) return true;
        for (const auto& c : s.body) if (usesSync(*c)) return true;
        for (const auto& c : s.elseBody) if (usesSync(*c)) return true;
        return false;
    }
    // Evaluate the warp intrinsics / __syncthreads in `e` with every thread (their
    // arguments by the active ones), recording their values for the rest of the statement.
    void hoist(const Expr& e) {
        if (e.kind == Expr::Binary && (e.str == "&&" || e.str == "||")) {
            hoist(*e.args[0]);
            if (!usesSync(*e.args[1])) return;
            // The right side runs on the lanes the left side does not decide: its warp
            // calls are made by every thread with only those lanes taking part. The left
            // side's value is recorded so the statement does not evaluate it again.
            const Val L = guardedEval(*e.args[0], false);
            preVal_[e.args[0].get()] = L;
            const Val lt = truth(L);
            narrowed(e.str == "&&" ? lt : not1(lt), [&] { hoist(*e.args[1]); });
            return;
        }
        if (e.kind == Expr::Ternary) {
            hoist(*e.args[0]);
            if (!usesSync(*e.args[1]) && !usesSync(*e.args[2])) return;
            // Each branch's warp calls with the lanes that take that branch.
            const Val C = guardedEval(*e.args[0], false);
            preVal_[e.args[0].get()] = C;
            const Val ct = truth(C);
            narrowed(ct, [&] { hoist(*e.args[1]); });
            narrowed(not1(ct), [&] { hoist(*e.args[2]); });
            return;
        }
        if (e.kind == Expr::Call && !syncName(e.str)) {
            if (const Kernel* h = helperNamed(e.str); h && helperSyncs(*h)) {
                for (const auto& a : e.args) if (a) hoist(*a);
                preVal_[&e] = inlineHelper(*h, e);
                return;
            }
        }
        for (const auto& a : e.args) if (a) hoist(*a);
        if (e.kind != Expr::Call || !syncName(e.str)) return;
        for (size_t i = 0; i < e.args.size(); ++i) {
            const Expr& a = *e.args[i];
            if (a.kind == Expr::Unary && a.str == "&") continue;   // __match_all_sync's &pred: stored by active lanes
            if (!preVal_.count(&a)) preVal_[&a] = guardedEval(a, false);
        }
        preVal_[&e] = rv(e);   // the call itself, by every thread
    }
    // Run `f` with the active lanes narrowed to those where `c` holds, then restore them.
    template <typename F> void narrowed(Val c, F f) {
        const Val E = laneActive();
        storeB(activeVar_, andB(E, c));
        f();
        storeB(activeVar_, E);
    }
    // A switch containing warp intrinsics or barriers, predicated: each lane runs the
    // statements from the case label its selector matches (or `default`) on, until a
    // break; `break` leaves the switch, `continue` the enclosing loop.
    void predSwitch(const Stmt& s) {
        hoist(*s.expr);
        Val sel = guardedEval(*s.expr, false);
        preVal_.clear();
        sel = conv(sel, promote(sel.k));
        if (!isInt(sel.k)) reject("switch on a non-integer");
        const bool wide = is64(sel.k);
        auto hits = [&](const Stmt& st) {
            int64_t v = 0;
            if (!constInt(*st.expr, v)) reject("case label must be a constant integer");
            const uint32_t lit = wide ? constBits(i64Type(), (uint64_t)v, true) : constU((uint32_t)v);
            return bin(OpIEqual, VK::Bool, sel.id, lit);
        };
        Val any{constBool(false), VK::Bool};
        int defaults = 0;
        for (const auto& st : s.body) {
            if (st->kind == Stmt::Case) any = bin(OpLogicalOr, VK::Bool, any.id, hits(*st).id);
            if (st->kind == Stmt::Default && ++defaults > 1) reject("multiple default labels");
        }
        const Val E = laneActive();
        const uint32_t run = localVar(tBool_);
        storeB(run, false);
        PredLoop pl;
        pl.brk = localVar(tBool_);
        storeB(pl.brk, false);
        if (!predLoops_.empty()) pl.cnt = predLoops_.back().cnt;   // continue: the enclosing loop's
        else { pl.cnt = localVar(tBool_); storeB(pl.cnt, false); }
        predLoops_.push_back(pl);
        fn_.scopes.emplace_back();
        for (const auto& st : s.body) {
            if (st->kind == Stmt::Case) { storeB(run, bin(OpLogicalOr, VK::Bool, loadB(run).id, hits(*st).id)); continue; }
            if (st->kind == Stmt::Default) { storeB(run, bin(OpLogicalOr, VK::Bool, loadB(run).id, not1(any).id)); continue; }
            storeB(activeVar_, andB(andB(E, loadB(run)), stillIn()));
            pstmt(*st);
        }
        fn_.scopes.pop_back();
        predLoops_.pop_back();
        storeB(activeVar_, andB(E, stillIn()));
    }
    // A __device__ helper with warp intrinsics or barriers, called from predicated code:
    // its body is emitted inline as predicated statements, run by the calling lanes. Its
    // parameters are locals holding the arguments (evaluated by those lanes), a `return`
    // stores the lane's result and ends the helper for that lane only (the helper has its
    // own `alive` flag and loop stack), and the result is the call's value.
    struct HelperCtx { uint32_t retVar = 0; VK k = VK::Void; Type type; };
    std::vector<HelperCtx> helperCtx_;
    std::set<std::string> inlining_;
    void storeReturn(const Expr& x) {
        const Val v = rv(x);
        const HelperCtx& hc = helperCtx_.back();
        if (hc.retVar) body(OpStore, {hc.retVar, toCType(v, hc.type, hc.k).id});
    }
    Val inlineHelper(const Kernel& h, const Expr& e) {
        if (!h.tparams.empty()) reject("template helper '" + h.name + "' was not instantiated");
        if (h.params.size() != e.args.size()) reject("'" + h.name + "': wrong number of arguments");
        if (h.returnType.ptr != 0) reject("helpers returning pointers are not supported on the GPU tier");
        if (inlining_.count(h.name)) reject("recursive __device__ functions are not supported on the GPU tier");
        std::vector<Val> args;
        for (size_t i = 0; i < e.args.size(); ++i) {
            const Type& pt = h.params[i].type;
            if (pt.ptr != 0) reject("helper '" + h.name + "' takes a pointer (not supported on the GPU tier)");
            args.push_back(toCType(guardedEval(*e.args[i], false), pt, storageKind(pt)));
        }
        HelperCtx hc;
        hc.k = h.returnType.base == Type::Void ? VK::Void : storageKind(h.returnType);
        hc.type = h.returnType;
        if (hc.k != VK::Void) { hc.retVar = localVar(typeOf(hc.k)); body(OpStore, {hc.retVar, constOf(hc.k, 0).id}); }
        const Val E = laneActive();
        auto savedPre = std::move(preVal_);
        preVal_.clear();
        auto savedScopes = std::move(fn_.scopes);
        fn_.scopes.clear();
        fn_.scopes.emplace_back();
        auto savedLoops = std::move(predLoops_);
        predLoops_.clear();
        const uint32_t savedAlive = aliveVar_;
        aliveVar_ = localVar(tBool_);
        storeB(aliveVar_, E);
        helperCtx_.push_back(hc);
        inlining_.insert(h.name);
        for (size_t i = 0; i < h.params.size(); ++i) {   // parameters are mutable locals in C
            Var v;
            v.kind = Var::Scalar;
            v.k = storageKind(h.params[i].type);
            v.ctype = h.params[i].type;
            v.var = localVar(typeOf(v.k));
            body(OpStore, {v.var, args[i].id});
            fn_.scopes.back()[h.params[i].name] = v;
        }
        pstmts(h.body);
        inlining_.erase(h.name);
        helperCtx_.pop_back();
        aliveVar_ = savedAlive;
        predLoops_ = std::move(savedLoops);
        fn_.scopes = std::move(savedScopes);
        preVal_ = std::move(savedPre);
        storeB(activeVar_, E);
        if (hc.k == VK::Void) return {0, VK::Void};
        const uint32_t id = newId();
        body(OpLoad, {typeOf(hc.k), id, hc.retVar});
        return {id, hc.k};
    }
    void pstmts(const std::vector<StmtPtr>& list) {
        fn_.scopes.emplace_back();
        for (const auto& s : list) pstmt(*s);
        fn_.scopes.pop_back();
    }
    // A statement of the predicated kernel body.
    void pstmt(const Stmt& s) {
        switch (s.kind) {
            case Stmt::Empty: return;
            // Only the active lanes return / leave: a lane that is not executing this
            // statement (it took another branch, an earlier continue, another case
            // section) keeps its flags.
            case Stmt::Return: {
                if (s.expr) guardIf([&] { if (helperCtx_.empty()) rv(*s.expr); else storeReturn(*s.expr); });
                const Val a = laneActive();
                storeB(aliveVar_, andB(loadB(aliveVar_), not1(a)));
                storeB(activeVar_, false);
                return;
            }
            case Stmt::Break: case Stmt::Continue: {
                if (predLoops_.empty()) reject("break out of a switch that contains warp intrinsics or __syncthreads");
                const uint32_t flag = s.kind == Stmt::Break ? predLoops_.back().brk : predLoops_.back().cnt;
                storeB(flag, bin(OpLogicalOr, VK::Bool, loadB(flag).id, laneActive().id));
                storeB(activeVar_, false);
                return;
            }
            default: break;
        }
        if (!usesSync(s)) { guarded(s); return; }
        switch (s.kind) {
            case Stmt::Block: {
                bool declGroup = !s.body.empty();
                for (const auto& c : s.body) declGroup &= c->kind == Stmt::VarDecl;
                if (declGroup) { for (const auto& c : s.body) pstmt(*c); }
                else pstmts(s.body);
                return;
            }
            case Stmt::ExprStmt:
                hoist(*s.expr);
                guardIf([&] {
                    discarded_ = s.expr.get();
                    rv(*s.expr);
                    discarded_ = nullptr;
                });
                preVal_.clear();
                return;
            case Stmt::VarDecl:
                if (s.expr) hoist(*s.expr);
                guardIf([&] { declare(s); });
                preVal_.clear();
                return;
            case Stmt::If: {
                hoist(*s.expr);
                const Val c = guardedEval(*s.expr, true);
                preVal_.clear();
                const Val E = laneActive();
                storeB(activeVar_, andB(E, c));
                pstmts(s.body);
                if (!s.elseBody.empty()) {
                    storeB(activeVar_, andB(E, not1(c)));
                    pstmts(s.elseBody);
                }
                storeB(activeVar_, andB(E, stillIn()));
                return;
            }
            case Stmt::For: case Stmt::While: case Stmt::DoWhile: predLoop(s); return;
            case Stmt::Switch: predSwitch(s); return;
            default: reject("unsupported statement");
        }
    }
    // A statement without warp intrinsics or barriers: run by the active threads.
    void guarded(const Stmt& s) {
        const uint32_t header = newId(), bodyL = newId(), t = newId(), sm = newId(), cont = newId(), merge = newId();
        branch(header);
        label(header);
        body(OpLoopMerge, {merge, cont, 0});
        branch(bodyL);
        label(bodyL);
        const Val a = laneActive();
        body(OpSelectionMerge, {sm, 0});
        body(OpBranchConditional, {a.id, t, sm});
        fn_.open = false;
        label(t);
        LoopCtx w{merge, cont};
        w.wrapper = true;
        fn_.loops.push_back(w);
        stmt(s);
        if (fn_.open) branch(sm);
        fn_.loops.pop_back();
        label(sm);
        branch(merge);
        label(cont);
        branch(header);
        label(merge);
    }
    // 1 in every thread when `p` holds in any thread of the block (a uniform value).
    Val blockAny(Val p) {
        if (!anyVar_) {
            anyVar_ = newId();
            emit(globals_, OpVariable, {pointer(SC_Workgroup, tInt_), anyVar_, SC_Workgroup});
            sharedBytes_ += 4;
        }
        const uint32_t wg = constU(Scope_Workgroup), relaxed = constU(0);
        wgBarrier();
        {
            const Val first = bin(OpIEqual, VK::Bool, linearId().id, constU(0));
            const uint32_t t = newId(), m = newId();
            body(OpSelectionMerge, {m, 0});
            body(OpBranchConditional, {first.id, t, m});
            fn_.open = false;
            label(t);
            body(OpAtomicStore, {anyVar_, wg, relaxed, constU(0)});
            branch(m);
            label(m);
        }
        wgBarrier();
        {
            const uint32_t t = newId(), m = newId();
            body(OpSelectionMerge, {m, 0});
            body(OpBranchConditional, {p.id, t, m});
            fn_.open = false;
            label(t);
            body(OpAtomicOr, {tInt_, newId(), anyVar_, wg, relaxed, constU(1)});
            branch(m);
            label(m);
        }
        wgBarrier();
        const uint32_t id = newId();
        body(OpAtomicLoad, {tInt_, id, anyVar_, wg, relaxed});
        return bin(OpINotEqual, VK::Bool, id, constU(0));
    }
    void predLoop(const Stmt& s) {
        fn_.scopes.emplace_back();
        if (s.kind == Stmt::For && s.forInit) pstmt(*s.forInit);
        const Val E = laneActive();
        PredLoop pl;
        pl.brk = localVar(tBool_);
        pl.cnt = localVar(tBool_);
        storeB(pl.brk, false);
        storeB(pl.cnt, false);
        predLoops_.push_back(pl);
        const uint32_t header = newId(), condL = newId(), bodyL = newId(), cont = newId(), merge = newId();
        auto inLoop = [&](Val base) { return andB(andB(base, loadB(aliveVar_)), not1(loadB(pl.brk))); };
        if (s.kind == Stmt::DoWhile) {
            const uint32_t go = localVar(tBool_);
            storeB(go, E);
            branch(header);
            label(header);
            body(OpLoopMerge, {merge, cont, 0});
            branch(bodyL);
            label(bodyL);
            storeB(activeVar_, inLoop(loadB(go)));
            pstmts(s.body);
            branch(cont);
            label(cont);
            storeB(pl.cnt, false);
            storeB(activeVar_, inLoop(loadB(go)));
            hoist(*s.expr);
            const Val c = guardedEval(*s.expr, true);
            preVal_.clear();
            const Val g = andB(laneActive(), c);
            storeB(go, g);
            storeB(activeVar_, g);
            const Val any = blockAny(g);
            body(OpBranchConditional, {any.id, header, merge});
            fn_.open = false;
            label(merge);
        } else {
            const Expr* cond = s.kind == Stmt::For ? s.forCond.get() : s.expr.get();
            branch(header);
            label(header);
            body(OpLoopMerge, {merge, cont, 0});
            branch(condL);
            label(condL);
            storeB(activeVar_, inLoop(E));
            Val go = laneActive();
            if (cond) {
                hoist(*cond);
                const Val c = guardedEval(*cond, true);
                preVal_.clear();
                go = andB(go, c);
            }
            storeB(activeVar_, go);
            const Val any = blockAny(go);
            body(OpBranchConditional, {any.id, bodyL, merge});
            fn_.open = false;
            label(bodyL);
            pstmts(s.body);
            branch(cont);
            label(cont);
            storeB(pl.cnt, false);
            storeB(activeVar_, inLoop(E));
            if (s.kind == Stmt::For && s.forIncr) {
                hoist(*s.forIncr);
                guardIf([&] { rv(*s.forIncr); });
                preVal_.clear();
            }
            branch(header);
            label(merge);
        }
        predLoops_.pop_back();
        storeB(activeVar_, andB(E, stillIn()));
        fn_.scopes.pop_back();
    }
};

}  // namespace

bool emitSpirv(const Module& m, const Kernel& k, const SpirvTarget& target, SpirvKernel& out,
               std::string& err) {
    try {
        Emitter em(m, target);
        em.run(k, out);
        if (em.usedSplit64_ && em.usedLocked64_) {   // every emulated 64-bit atomic under the lock
            out = SpirvKernel{};
            Emitter all(m, target, /*lockAll64=*/true);
            all.run(k, out);
        }
        return true;
    } catch (const Reject& r) {
        err = r.why;
        out = SpirvKernel{};
        return false;
    }
}

}  // namespace frontend
}  // namespace compiler
}  // namespace vgre
