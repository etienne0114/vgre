#ifndef VGRE_DEBUG_PTX_PROGRAM_H
#define VGRE_DEBUG_PTX_PROGRAM_H
// A PTX kernel decoded for execution: opcodes and modifiers as enums, registers as slots,
// names as addresses. Internal to src/debug (made by ptx_decode.cpp, run by ptx_interpreter.cpp).

#include "vgre/debug/ptx_interpreter.h"
#include "vgre/debug/ptx_module.h"

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace vgre {
namespace debug {

enum class Ty : uint8_t { None, B8, B16, B32, B64, U8, U16, U32, U64, S8, S16, S32, S64,
                          F16, BF16, F32, F64, Pred, F16x2, BF16x2, U16x2, S16x2 };
Ty ptxType(const std::string& name);
int tyBytes(Ty t);
inline bool tyFloat(Ty t) { return t == Ty::F16 || t == Ty::BF16 || t == Ty::F32 || t == Ty::F64; }
inline Ty tyHalf(Ty t) { return t == Ty::F16x2 ? Ty::F16 : t == Ty::BF16x2 ? Ty::BF16 : Ty::None; }   // of a packed pair
inline bool tySigned(Ty t) { return t == Ty::S8 || t == Ty::S16 || t == Ty::S32 || t == Ty::S64; }

enum class Op : uint8_t {
    Nop, Ret, Exit, Trap, Bra, BrxIdx, Call,
    BarSync, BarWarp, BarRed, Fence, Shfl, Vote, Redux, Match, ActiveMask,
    Mov, CvtaShared, CvtaLocal, Isspacep, Ld, St, Atom, Multimem, Alloca, StackSave, StackRestore,
    Add, Sub, Mul, Mad, Mul24, Mad24, Div, Rem, Min, Max, Sad, Neg, Abs,
    Popc, Clz, Brev, Bfind, Fns, Bfe, Bfi, Bmsk, Szext, Dp4a, Dp2a, Prmt, Video,
    And, Or, Xor, Not, Cnot, Lop3, Shl, Shr, Shf,
    Set, Setp, Selp, Slct, Cvt, Copysign, Testp,
    Sqrt, Rsqrt, Rcp, Ex2, Lg2, Sin, Cos, Tanh, Atan, Asin, Acos, Cbrt, Erf, Atan2,
    Tex, Tld4, Txq, Suq, Suld, Sust, Getctarank, Nanosleep,
    VgrePrintf, VgreTex,        // the in-tree code generator's own operations
};
enum class Space : uint8_t { Generic, Global, Const, Shared, Local, Param };
enum class Cmp : uint8_t { Eq, Ne, Lt, Le, Gt, Ge, Equ, Neu, Ltu, Leu, Gtu, Geu, Num, Nan };
enum class Bool : uint8_t { None, And, Or, Xor };
enum class Rnd : uint8_t { None, N, Z, M, P };                    // nearest, zero, down, up
enum class Rmw : uint8_t { Add, Exch, Cas, And, Or, Xor, Min, Max, Inc, Dec };

enum : uint32_t {
    kFtz = 1u << 0, kSat = 1u << 1, kHi = 1u << 2, kWide = 1u << 3, kCcOut = 1u << 4, kCcIn = 1u << 5,
    kLeft = 1u << 6, kWrap = 1u << 7, kNanMode = 1u << 8, kAbsMode = 1u << 9, kShiftAmt = 1u << 10,
    kTo = 1u << 11, kInt = 1u << 12, kAny = 1u << 13, kAll = 1u << 14, kUni = 1u << 15, kPopc = 1u << 16,
    kBlock = 1u << 17, kAcquire = 1u << 18, kRelease = 1u << 19, kUnified = 1u << 20, kCube = 1u << 21,
    kArray = 1u << 22, kLevel = 1u << 23, kGrad = 1u << 24, kTrapMode = 1u << 25, kZeroMode = 1u << 26,
    kRelu = 1u << 27, kApprox = 1u << 28,
};

struct Operand {
    enum Kind : uint8_t { None, Reg, NotReg, Imm, Special, Variable, Local, FrameParam, EntryParam };
    Kind kind = None;
    uint8_t axis = 0;                   // of a special register
    int32_t slot = 0;                   // register, or which special register
    uint64_t imm = 0;                   // value, or the offset from the address below
    PtxModule::Variable* var = nullptr;
};
enum SpecialReg : int32_t { kTid, kNtid, kCtaid, kNctaid, kLaneid, kWarpid, kNwarpid, kSmid, kNsmid, kGridid,
                            kLanemaskEq, kLanemaskLe, kLanemaskLt, kLanemaskGe, kLanemaskGt, kClock, kClockHi,
                            kTimer, kTimerHi, kOne, kZero };

// A video instruction: 32-bit lanes of 32 (one lane), 16 or 8 bits, each lane's operands
// selected from the bytes and halves of a and b.
enum class VideoOp : uint8_t { Add, Sub, AbsDiff, Avrg, Min, Max, Shl, Shr, Mad, Set };
struct PtxVideo {
    VideoOp op = VideoOp::Add;
    uint8_t lanes = 1;
    bool aSigned = false, bSigned = false, dSigned = false, sat = false, clamp = false;
    bool negA = false, negB = false, negC = false, plusOne = false;
    uint8_t shift = 0;                  // vmad's .shr7 / .shr15
    // Per lane, for a and b: the first byte within {b, a}, and the width in bits.
    uint8_t aFrom[4] = {0, 1, 2, 3}, bFrom[4] = {4, 5, 6, 7}, aBits = 32, bBits = 32;
    uint8_t mask = 0;                   // the lanes written; one lane: 0 all of d, else 1 + its first byte, `dBits` wide
    uint8_t dBits = 32;
    enum Second : uint8_t { None, Sum, Least, Greatest } second = None;   // the operation with c
};

struct PtxOp {
    Op op = Op::Nop;
    Ty ty = Ty::None, ty2 = Ty::None;   // of the result / operands; the source's of a two-type operation
    Space space = Space::Generic;
    Cmp cmp = Cmp::Eq;
    Bool boolOp = Bool::None;
    Rnd rnd = Rnd::None;
    Rmw rmw = Rmw::Add;
    uint8_t mode = 0;                   // shfl / prmt / txq / testp selector
    uint8_t dims = 0, coords = 0;       // tex / suld / sust
    bool hasMem = false, predNeg = false;
    int32_t pred = -1;                  // guarding register, -1: none
    int32_t target = -1;                // pc, or index into calls / tables
    uint32_t flags = 0;
    std::vector<Operand> d, s;          // written / read
    Operand base;                       // [base + off]
    int64_t off = 0;
    PtxVideo video;
};

struct PtxFormal {
    std::string name;
    bool param = true;                  // `.param` memory; else a register
    int off = 0, size = 0, slot = -1;
};
struct PtxFunctionCode {
    std::string name;
    int entry = 0;                      // pc
    std::vector<std::string> regNames;
    std::vector<bool> regPred, regWide;     // a predicate; 64 bits wide
    std::unordered_map<std::string, int> regs;
    std::vector<PtxFormal> params, returns;
    int paramBytes = 0, localBytes = 0;
};
struct PtxCallSite {
    enum Callee : int { Indirect = -1, Vprintf = -2, Malloc = -3, Free = -4, AssertFail = -5, SetConditional = -6 };
    int callee = Indirect;              // index of a function, or one of the above
    Operand through;
    std::vector<PtxFormal> args, returns;
    std::vector<Operand> argValues;     // of register / immediate arguments
};

struct PtxProgram {
    std::shared_ptr<PtxModule> module;
    std::vector<PtxOp> code;            // the entry's, then the functions'
    std::vector<PtxFunctionCode> functions;   // [0] is the entry
    std::vector<PtxCallSite> calls;
    std::vector<std::vector<int>> tables;     // brx.idx targets
    std::unordered_map<uint64_t, int> byAddress;   // address of a function → index
    int sharedBytes = 0;                // where the launch's `extern __shared__` memory starts
    size_t frameParamBytes = 0, frameLocalBytes = 0;   // a thread's call stack needs at most this
    int entryParamBytes = 0;
};

// Decodes kernel `entry` of `module`. False, with the reason, if it is not there or uses
// something PTX does not have (or this executor does not do).
bool decodePtx(const std::shared_ptr<PtxModule>& module, const std::string& entry,
               PtxKernel& kernel, std::string& err);

}  // namespace debug
}  // namespace vgre

#endif  // VGRE_DEBUG_PTX_PROGRAM_H
