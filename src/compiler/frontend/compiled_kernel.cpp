// Tier-1 compiled execution — see include/vgre/compiler/frontend/compiled_kernel.h.
//
// One compile pass turns the AST into std::function closures bound to register
// slots; launch() runs them per-thread with no string parsing. Portable, no LLVM.

// macOS gates the POSIX ucontext routines (used by the cooperative fiber executor
// below) behind _XOPEN_SOURCE; _DARWIN_C_SOURCE re-enables the BSD extensions that
// _XOPEN_SOURCE would otherwise hide in the system headers. Both must be defined
// before the first system header is pulled in, so they live at the top of the file.
#if defined(__APPLE__)
#  ifndef _XOPEN_SOURCE
#    define _XOPEN_SOURCE 700
#  endif
#  ifndef _DARWIN_C_SOURCE
#    define _DARWIN_C_SOURCE 1
#  endif
#endif

#include "vgre/compiler/frontend/compiled_kernel.h"
#include "vgre/common/device_printf.h"

#include "vgre/compiler/frontend/parser.h"

#include "vgre/common/atomic_rmw.h"
#include "vgre/core/texture_manager.h"
#include "vgre/xla/thread_pool.h"
#include "vgre/xla/half.h"   // IEEE binary16 codec shared with the interpreter

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

// Cooperative (`__shared__`/`__syncthreads`) kernels run each CUDA thread as a
// stackful fiber; a per-block scheduler round-robins them and releases the barrier
// once every live fiber reaches it — see the cooperative launch path below. This
// runs on EVERY host, with no interpreter fallback: POSIX (Linux + macOS) uses the
// ucontext routines (macOS needs the feature-test macros set at the top of this
// file), and Windows uses its native Fibers API (CreateFiber/SwitchToFiber).
#define VGRE_COOP_FIBERS 1
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX   // keep windows.h from clobbering std::min/std::max
#endif
#include <windows.h>
#define VGRE_COOP_WIN 1
#else
#include <ucontext.h>
#define VGRE_COOP_WIN 0
#endif

namespace vgre {
namespace compiler {
namespace frontend {

namespace {

// A runtime value: an int/pointer (i) or a float (f).
struct Cell {
    bool isFloat = false;
    int64_t i = 0;
    double f = 0.0;
    static Cell I(int64_t v) { Cell c; c.i = v; return c; }
    static Cell F(double v) { Cell c; c.isFloat = true; c.f = v; return c; }
    double  asF() const { return isFloat ? f : static_cast<double>(i); }
    int64_t asI() const { return isFloat ? static_cast<int64_t>(f) : i; }
    // C truthiness: a float is true iff != 0.0 (NOT its int truncation — 0<|x|<1
    // is true), an int/pointer iff != 0.
    bool truthy() const { return isFloat ? f != 0.0 : i != 0; }
};

// Per-thread execution state.
struct TS {
    std::vector<Cell> regs;
    uint32_t tid[3] = {0, 0, 0}, ctaid[3] = {0, 0, 0};
    uint32_t ntid[3] = {1, 1, 1}, nctaid[3] = {1, 1, 1};
    void* const* args = nullptr;
    bool returned = false;
    uint8_t jump = 0;          // pending `break` (1) / `continue` (2) unwinding to its loop or switch
    Cell* shared = nullptr;    // block-wide `__shared__` storage (cooperative kernels)
    Cell* dynShared = nullptr; // block-wide dynamic `extern __shared__` storage (launch-sized)
    int64_t dynCount = 0;      // its element count
    void* fiber = nullptr;     // Fiber* while running cooperatively; __syncthreads yields it
    uint32_t lintid = 0;       // linear thread id in the block (for warp = /32, lane = %32)
    Cell* shflPub = nullptr;   // per-CTA warp-shuffle/vote publish buffer (numWarps*32 Cells)
    Cell* shflSnap = nullptr;  // its snapshot, taken at each warp release
    uint32_t* shflActive = nullptr;  // per lane: the warp lanes released with it (its group)
    uint32_t* shflMask = nullptr;    // per lane: the member mask of the warp op it is parked at
    uint32_t* blkVote = nullptr;     // block-vote result [count, any, all], filled at __syncthreads_* release
    void* fiberArr = nullptr;        // base of the CTA's Fiber array (for __activemask's live-lane query)
    uint32_t nthreads = 0;           // threads in the block (bt)
    // Arrays of structs live as bytes in real memory (so struct pointers, members,
    // whole-struct copies and atomics use the ordinary memory paths): this thread's
    // per-thread ones, and the block's __shared__ ones.
    std::vector<uint8_t> localBytes;
    uint8_t* sharedBytes = nullptr;
};

using ExprFn = std::function<Cell(TS&)>;
using StmtFn = std::function<void(TS&)>;

#if VGRE_COOP_FIBERS
// One CUDA thread as a fiber: its own stack + context; the block scheduler round-
// robins them, releasing __syncthreads once every live fiber has reached it.
// wait kinds a fiber parks with: NONE=runnable, BLOCK=__syncthreads (block-wide),
// WARP=a warp-shuffle (released per 32-lane warp).
enum { WAIT_NONE = 0, WAIT_BLOCK = 1, WAIT_WARP = 2 };
struct Fiber {
#if VGRE_COOP_WIN
    void* wf = nullptr;          // Win32 fiber handle (CreateFiber)
    void** sched = nullptr;      // &scheduler fiber handle (one per CTA)
#else
    ucontext_t ctx;
    ucontext_t* sched = nullptr; // scheduler context (one per CTA)
    std::vector<char> stack;
#endif
    const std::vector<StmtFn>* body = nullptr;
    TS* ts = nullptr;
    bool done = false;
    int wait = WAIT_NONE;
};
#if VGRE_COOP_WIN
// Win32 fibers pass their argument, so the trampoline reads it directly. Returning
// from a fiber's entry terminates the OS thread, so once the body finishes we park
// forever on the scheduler — the scheduler never resumes a fiber marked done.
static void CALLBACK fiberTrampoline(void* p) {
    Fiber* f = static_cast<Fiber*>(p);
    for (const StmtFn& s : *f->body) { s(*f->ts); if (f->ts->returned) break; }
    f->done = true;
    for (;;) SwitchToFiber(*f->sched);   // must never return
}
inline void fiberYield(TS& ts, int kind) {
    Fiber* f = static_cast<Fiber*>(ts.fiber);
    f->wait = kind;
    SwitchToFiber(*f->sched);            // back to the scheduler; resumed later
}
#else
// Set by the scheduler just before a fiber's FIRST resume so the trampoline (which
// takes no args under makecontext) can find its work. Thread-local: one worker per CTA.
thread_local Fiber* g_startFiber = nullptr;
inline void fiberTrampoline() {
    Fiber* f = g_startFiber;
    for (const StmtFn& s : *f->body) { s(*f->ts); if (f->ts->returned) break; }
    f->done = true;   // returns to uc_link (the scheduler)
}
inline void fiberYield(TS& ts, int kind) {
    Fiber* f = static_cast<Fiber*>(ts.fiber);
    f->wait = kind;
    swapcontext(&f->ctx, f->sched);
}
#endif
// __syncthreads(): block-wide barrier.
inline void coopBarrier(TS& ts) { if (ts.fiber) fiberYield(ts, WAIT_BLOCK); }

// Park at a warp op with member mask `mask`: the scheduler releases together the lanes
// parked with the same mask once every live lane of that mask is parked (see
// runCoopCTA), as on a GPU where lanes taking different branches synchronise separately.
// (A lane outside its own mask joins the lanes parked with that mask.)
inline void warpPark(TS& ts, uint32_t mask) {
    ts.shflMask[ts.lintid] = mask;
    fiberYield(ts, WAIT_WARP);
}

// Warp shuffle: publish `var`, warp-barrier-yield, then read the source lane's
// value from the snapshot. mode 0=idx 1=up 2=down 3=xor; matches the interpreter
// (subgroup `width`, up/down/xor out-of-range → own value, inactive src → own).
inline Cell coopShuffle(TS& ts, Cell var, int mode, int laneArg, int width, uint32_t mask) {
    if (!ts.fiber) return var;
    if (width <= 0 || width > 32) width = 32;
    const uint32_t warp = ts.lintid >> 5, lane = ts.lintid & 31u;
    ts.shflPub[warp * 32 + lane] = var;
    warpPark(ts, mask);                        // released with the mask's lanes
    const int laneInSub = (int)lane % width;
    const int subBase = ((int)lane / width) * width;
    int srcSub = laneInSub; bool own = false;
    if (mode == 0)      srcSub = width ? (laneArg % width) : 0;
    else if (mode == 1) { srcSub = laneInSub - laneArg; if (srcSub < 0) own = true; }
    else if (mode == 2) { srcSub = laneInSub + laneArg; if (srcSub >= width) own = true; }
    else {   // PTX: lane ^ b[4:0] (an earlier segment is readable), own value past the segment's end
        const int j = (int)lane ^ (laneArg & 31);
        if (j > subBase + width - 1) own = true; else srcSub = j - subBase;
    }
    const int src = subBase + srcSub;
    if (own || src < 0 || src >= 32 || !(ts.shflActive[ts.lintid] & (1u << src))) return var;
    return ts.shflSnap[warp * 32 + (uint32_t)src];
}

// __syncwarp(): a warp-scoped barrier (no data exchanged).
inline void coopSyncwarp(TS& ts, uint32_t mask) { if (ts.fiber) warpPark(ts, mask); }

// __activemask(): the warp's mask of non-exited lanes, read at this instant with
// NO rendezvous — exactly the interpreter's semantics. The scheduler resumes fibers
// in lane order, so lanes already run-to-completion read as done and later lanes as
// live, reproducing the interpreter's sequential done-state bit-for-bit.
inline Cell coopActivemask(TS& ts) {
    if (!ts.fiber) return Cell::I(-1);
    const Fiber* fib = static_cast<const Fiber*>(ts.fiberArr);
    const uint32_t base = (ts.lintid >> 5) * 32;
    uint32_t mask = 0;
    for (uint32_t l = 0; l < 32; ++l) {
        const uint32_t t = base + l;
        if (t < ts.nthreads && !fib[t].done) mask |= (1u << l);
    }
    return Cell::I((int64_t)mask);
}

// Block vote (__syncthreads_{count,and,or}) — op 0=count 1=or(any) 2=and(all). Each
// thread publishes its predicate, then the block barrier release computes the
// block-wide reduction (see runCoopCTA) which every thread reads back.
inline Cell coopBlockVote(TS& ts, bool pred, int op) {
    if (!ts.fiber) return Cell::I(0);
    ts.shflPub[ts.lintid] = Cell::I(pred ? 1 : 0);
    fiberYield(ts, WAIT_BLOCK);
    if (op == 0) return Cell::I((int64_t)ts.blkVote[0]);       // count
    if (op == 1) return Cell::I(ts.blkVote[1] ? 1 : 0);        // or  → any
    return Cell::I(ts.blkVote[2] ? 1 : 0);                     // and → all
}

// Warp vote — op 0=ballot 1=any 2=all. Each lane publishes its predicate; after the
// warp rendezvous, every lane reads the whole ballot (matches the interpreter).
inline Cell coopVote(TS& ts, bool pred, uint32_t memMask, int op) {
    if (!ts.fiber) return Cell::I(0);
    const uint32_t warp = ts.lintid >> 5, lane = ts.lintid & 31u;
    ts.shflPub[warp * 32 + lane] = Cell::I(pred ? 1 : 0);
    warpPark(ts, memMask);
    const uint32_t active = ts.shflActive[ts.lintid];
    uint32_t ballot = 0;
    for (uint32_t l = 0; l < 32; ++l)
        if ((active & (1u << l)) && ts.shflSnap[warp * 32 + l].asI() != 0) ballot |= (1u << l);
    const uint32_t masked = ballot & memMask;
    if (op == 0) return Cell::I((int64_t)masked);                       // ballot
    if (op == 1) return Cell::I(masked != 0 ? 1 : 0);                   // any
    return Cell::I(masked == (memMask & active) ? 1 : 0);              // all
}

// Warp reduce (__reduce_<op>_sync) — op 0=add 1=min 2=max 3=and 4=or 5=xor. Folds
// `value` over the warp's participating lanes (active ∩ memMask); every lane gets it.
inline Cell coopReduce(TS& ts, Cell value, uint32_t memMask, int op, bool sgn) {
    if (!ts.fiber) return value;
    const uint32_t warp = ts.lintid >> 5, lane = ts.lintid & 31u;
    ts.shflPub[warp * 32 + lane] = value;
    warpPark(ts, memMask);
    const uint32_t active = ts.shflActive[ts.lintid];
    bool first = true; int64_t acc = 0;
    for (uint32_t l = 0; l < 32; ++l) {
        if (!(active & (1u << l)) || !(memMask & (1u << l))) continue;
        const uint32_t raw = (uint32_t)ts.shflSnap[warp * 32 + l].asI();
        const int64_t v = sgn ? (int64_t)(int32_t)raw : (int64_t)raw;
        if (first) { acc = v; first = false; continue; }
        if (op == 0) acc = v + acc; else if (op == 1) acc = acc < v ? acc : v;
        else if (op == 2) acc = acc > v ? acc : v; else if (op == 3) acc &= v;
        else if (op == 4) acc |= v; else acc ^= v;
    }
    return Cell::I((int64_t)(uint32_t)acc);
}

// Warp match (__match_any_sync / __match_all_sync) — sm_70+. Each participating lane
// (active ∩ memMask) publishes `value`; after the rendezvous every lane compares the
// 32-bit snapshots. `any`: return the mask of participating lanes whose value equals
// this lane's. `all`: if EVERY participating lane holds the same value, return the
// participant mask and set *pred=1; otherwise return 0 and *pred=0. `outPred` is null
// for the any variant. Mirrors PTX match.{any,all}.sync.{b32,b64} and the interpreter:
// lanes compare the value's bit pattern at its own width (`kind`: 0 = 32-bit integer,
// 1 = 64-bit integer, 2 = float, 3 = double).
inline uint64_t matchKey(const Cell& v, int kind) {
    if (kind == 2) { const float f = (float)v.asF(); uint32_t b; std::memcpy(&b, &f, 4); return b; }
    if (kind == 3) { const double d = v.asF(); uint64_t b; std::memcpy(&b, &d, 8); return b; }
    return kind == 1 ? (uint64_t)v.asI() : (uint64_t)(uint32_t)v.asI();
}
inline Cell coopMatch(TS& ts, Cell value, uint32_t memMask, bool all, int* outPred, int kind) {
    if (!ts.fiber) { if (outPred) *outPred = 1; return all ? Cell::I((int64_t)memMask) : value; }
    const uint32_t warp = ts.lintid >> 5, lane = ts.lintid & 31u;
    ts.shflPub[warp * 32 + lane] = value;
    warpPark(ts, memMask);
    const uint32_t part = ts.shflActive[ts.lintid] & memMask;  // participating lanes
    const uint64_t mine = matchKey(ts.shflSnap[warp * 32 + lane], kind);
    uint32_t same = 0;
    for (uint32_t l = 0; l < 32; ++l)
        if ((part & (1u << l)) && matchKey(ts.shflSnap[warp * 32 + l], kind) == mine) same |= (1u << l);
    if (!all) return Cell::I((int64_t)same);                   // __match_any_sync
    const bool allSame = (same == part);                       // every participant equal
    if (outPred) *outPred = allSame ? 1 : 0;
    return Cell::I(allSame ? (int64_t)part : 0);               // __match_all_sync
}
#endif  // VGRE_COOP_FIBERS

// atomicAdd over the Cell/byte-width convention, returning the OLD value. The
// compiled tier runs a grid's CTAs on parallel OS threads (see
// CompiledKernelImpl::launch), so these dispatch to the shared lock-free RMW
// primitives in <vgre/common/atomic_rmw.h>.
inline int64_t atomicAddInt(void* addr, int bytes, int64_t v) {
    if (bytes == 8) return static_cast<int64_t>(common::atomicAddU64(addr, static_cast<uint64_t>(v)));
    return static_cast<int64_t>(static_cast<int32_t>(
        common::atomicAddU32(addr, static_cast<uint32_t>(v))));
}
inline double atomicAddFloat(void* addr, int bytes, double v) {
    if (bytes == 8) return common::atomicAddF64(addr, v);
    return static_cast<double>(common::atomicAddF32(addr, static_cast<float>(v)));
}

// PTX float→int (cvt.rzi): round toward zero, then SATURATE to the destination
// range, NaN → 0 — not a plain C cast (which is undefined out of range). Mirrors
// the Tier-0 interpreter so the two tiers agree.
int64_t satFloatToInt(double d, const Type& t) {
    const double r = std::trunc(d);
    if (std::isnan(r)) return 0;
    const int bits = t.elemBytes() * 8;
    if (!t.isUnsigned) {
        const int64_t hi = bits >= 64 ? INT64_MAX : (((int64_t)1 << (bits - 1)) - 1);
        const int64_t lo = bits >= 64 ? INT64_MIN : -((int64_t)1 << (bits - 1));
        return r >= (double)hi ? hi : r <= (double)lo ? lo : (int64_t)r;
    }
    const uint64_t hi = bits >= 64 ? UINT64_MAX : (((uint64_t)1 << bits) - 1);
    return (int64_t)(r <= 0.0 ? 0 : r >= (double)hi ? hi : (uint64_t)r);
}

// Narrow a value to the exact scalar type `t` — the compiled tier holds every
// float in a double Cell and every int in an int64 Cell, so without this an
// intermediate `float` op would keep double precision and a 32-bit int op would
// keep 64 bits (both diverging from the PTX interpreter / real hardware, which
// round/wrap at the operand width). Pointers keep the full 64 bits.
// A __half value is held as the float it represents (always fp16-exact): narrow
// through float to binary16 with round-to-nearest-even — the interpreter's
// `cvt.rn.f16.f32` — and back.
inline double roundHalf(double v) {
    return (double)vgre::xla::f16_to_f32(vgre::xla::f32_to_f16((float)v));
}

Cell coerce(const Cell& v, const Type& t) {
    if (t.isPointer()) return Cell::I(v.asI());
    if (t.base == Type::Half) return Cell::F(roundHalf(v.asF()));
    if (t.isFloating())
        return t.base == Type::Double ? Cell::F(v.asF())
                                      : Cell::F(static_cast<double>(static_cast<float>(v.asF())));
    // → bool: C's `v != 0` (0.5 and NaN are true), as 0 / 1
    if (t.base == Type::Bool) return Cell::I(v.isFloat ? (v.f != 0.0 || std::isnan(v.f) ? 1 : 0) : (v.i != 0 ? 1 : 0));
    // float → int saturates (PTX semantics); int → int wraps to the target width.
    const int64_t iv = v.isFloat ? satFloatToInt(v.f, t) : v.i;
    switch (t.base) {
        case Type::Bool:  return Cell::I(iv != 0 ? 1 : 0);
        case Type::Char:  return Cell::I(t.isUnsigned ? (int64_t)(uint8_t)iv  : (int64_t)(int8_t)iv);
        case Type::Short: return Cell::I(t.isUnsigned ? (int64_t)(uint16_t)iv : (int64_t)(int16_t)iv);
        case Type::Int:   return Cell::I(t.isUnsigned ? (int64_t)(uint32_t)iv : (int64_t)(int32_t)iv);
        default:          return Cell::I(iv);   // Long / 64-bit / other: full width
    }
}

// Pointers into __shared__ / per-thread / dynamic-shared arrays. This tier keeps
// those arrays as typed Cells, not bytes, so such a pointer is a tagged
// "cell-space address": kCellTag | space << 56 | (cell index × element size).
// Pointer arithmetic (element-size steps) works on it unchanged, and loads and
// stores resolve it against the running thread's state (tl_ts, set before each
// thread or fiber runs). Host addresses never have bit 62 set.
constexpr int64_t kCellTag = int64_t(1) << 62;
constexpr int64_t kCellOffMask = (int64_t(1) << 56) - 1;
enum CellSpace : int64_t { kSpaceShared = 0, kSpaceRegs = 1, kSpaceDyn = 2 };
thread_local TS* tl_ts = nullptr;

inline int64_t cellAddress(CellSpace space, size_t index, int elemBytes) {
    return kCellTag | ((int64_t)space << 56) | (int64_t)(index * (size_t)elemBytes);
}
inline bool isCellAddress(int64_t a) { return (a & kCellTag) != 0; }
inline Cell* cellAt(int64_t a, int elemBytes) {
    TS* ts = tl_ts;
    const int64_t space = (a >> 56) & 0x3F;
    const size_t index = (size_t)((a & kCellOffMask) / (elemBytes > 0 ? elemBytes : 1));
    Cell* base = space == kSpaceShared ? ts->shared : space == kSpaceRegs ? ts->regs.data() : ts->dynShared;
    return base + index;
}

// Scalar load/store of a value of type `t` at a raw host address — used for
// struct-pointer members (`p->field`), width- and sign-correct (1/2/4/8 bytes).
Cell memLoad(int64_t addr, const Type& t) {
    if (isCellAddress(addr)) return coerce(*cellAt(addr, t.isPointer() ? 8 : t.elemBytes()), t);
    void* p = reinterpret_cast<void*>(addr);
    if (t.isPointer()) { int64_t v; std::memcpy(&v, p, 8); return Cell::I(v); }
    if (t.base == Type::Half) {              // binary16 storage → its float value
        uint16_t h; std::memcpy(&h, p, 2);
        return Cell::F((double)vgre::xla::f16_to_f32(h));
    }
    if (t.isFloating()) {
        if (t.elemBytes() == 8) { double d; std::memcpy(&d, p, 8); return Cell::F(d); }
        float f; std::memcpy(&f, p, 4); return Cell::F(static_cast<double>(f));
    }
    switch (t.elemBytes()) {
        case 1: if (t.isUnsigned) { uint8_t v; std::memcpy(&v, p, 1); return Cell::I(v); }
                { int8_t v;  std::memcpy(&v, p, 1); return Cell::I(v); }
        case 2: if (t.isUnsigned) { uint16_t v; std::memcpy(&v, p, 2); return Cell::I(v); }
                { int16_t v; std::memcpy(&v, p, 2); return Cell::I(v); }
        case 8: { int64_t v; std::memcpy(&v, p, 8); return Cell::I(v); }
        default: if (t.isUnsigned) { uint32_t v; std::memcpy(&v, p, 4); return Cell::I(v); }
                { int32_t v; std::memcpy(&v, p, 4); return Cell::I(static_cast<int64_t>(v)); }
    }
}
void memStore(int64_t addr, const Type& t, const Cell& v) {
    if (isCellAddress(addr)) { *cellAt(addr, t.isPointer() ? 8 : t.elemBytes()) = coerce(v, t); return; }
    void* p = reinterpret_cast<void*>(addr);
    if (t.isPointer()) { int64_t x = v.asI(); std::memcpy(p, &x, 8); return; }
    if (t.base == Type::Half) {
        const uint16_t h = vgre::xla::f32_to_f16((float)v.asF());
        std::memcpy(p, &h, 2);
        return;
    }
    if (t.isFloating()) {
        if (t.elemBytes() == 8) { double d = v.asF(); std::memcpy(p, &d, 8); }
        else { float f = static_cast<float>(v.asF()); std::memcpy(p, &f, 4); }
        return;
    }
    const int64_t x = v.asI();
    switch (t.elemBytes()) {
        case 1: { uint8_t b = (uint8_t)x;  std::memcpy(p, &b, 1); break; }
        case 2: { uint16_t b = (uint16_t)x; std::memcpy(p, &b, 2); break; }
        case 8: { std::memcpy(p, &x, 8); break; }
        default: { int32_t b = (int32_t)x; std::memcpy(p, &b, 4); break; }
    }
}

// Usual arithmetic conversions for the compiled tier's scalar subset — mirrors
// the codegen/interpreter promote(): pointer wins, else double, else float, else
// long/int with the unsigned-at-result-rank rule.
Type promoteT(const Type& a, const Type& b) {
    if (a.isPointer()) return a;
    if (b.isPointer()) return b;
    Type r;
    if (a.base == Type::Double || b.base == Type::Double) { r.base = Type::Double; return r; }
    if (a.isFloating() || b.isFloating() || a.base == Type::Half || b.base == Type::Half) {
        r.base = Type::Float; return r;
    }
    const bool resultLong = (a.base == Type::Long || b.base == Type::Long);
    r.base = resultLong ? Type::Long : Type::Int;
    auto atRank = [&](const Type& t) { return (t.base == Type::Long) == resultLong; };
    if ((a.isUnsigned && atRank(a)) || (b.isUnsigned && atRank(b))) r.isUnsigned = true;
    return r;
}

// One kernel parameter's slot layout. A scalar/pointer param occupies one slot
// (`base`); a by-value struct param occupies one slot per member starting at
// `base`, its bytes read at each member's offset from the arg pointer. The member
// list is COPIED (not a StructDef* into the parsed module, which is freed once
// compilation finishes) so loadParams stays valid for the kernel's lifetime.
struct ParamInfo { Type type; size_t base = 0; std::vector<StructMember> members; };

class CompiledKernelImpl : public CompiledKernel {
public:
    int numParams() const override { return static_cast<int>(params_.size()); }

    bool launch(const Extent& grid, const Extent& block, void* const* args, int numArgs,
                size_t dynSharedBytes = 0) override {
        if (numArgs != numParams()) return false;
        // Dynamic extern __shared__: launch-sized, in elements of the declared type.
        const int64_t dynCount = dynSharedBytes_ > 0 ? (int64_t)(dynSharedBytes / (size_t)dynSharedBytes_) : 0;
        const uint32_t gt = grid.x * grid.y * grid.z;
        const uint32_t bt = block.x * block.y * block.z;

        auto initTS = [&](TS& ts, uint32_t t, uint32_t cx, uint32_t cy, uint32_t cz, Cell* shared,
                          Cell* dynShared) {
            ts.dynShared = dynShared; ts.dynCount = dynCount;
            ts.regs.resize(numSlots_);
            if (localBytes_) ts.localBytes.assign(localBytes_, 0);
            ts.args = args;
            ts.tid[0] = t % block.x; ts.tid[1] = (t / block.x) % block.y; ts.tid[2] = t / (block.x * block.y);
            ts.ctaid[0] = cx; ts.ctaid[1] = cy; ts.ctaid[2] = cz;
            ts.ntid[0] = block.x; ts.ntid[1] = block.y; ts.ntid[2] = block.z;
            ts.nctaid[0] = grid.x; ts.nctaid[1] = grid.y; ts.nctaid[2] = grid.z;
            ts.shared = shared;
            loadParams(ts);
        };

        // One CTA's worth of work. Barrier-free kernels run each thread to
        // completion in turn (independent, so distinct CTAs run concurrently — the
        // only cross-CTA sharing is atomicAdd, a real atomic RMW). Cooperative
        // kernels (`__shared__`/`__syncthreads`) instead run each thread as a fiber
        // that yields at the barrier; a block scheduler releases them together.
        auto runCTA = [&](uint32_t cta) {
            uint32_t cx = cta % grid.x, cy = (cta / grid.x) % grid.y, cz = cta / (grid.x * grid.y);
            if (!coop_) {
                for (uint32_t t = 0; t < bt; ++t) {
                    TS ts; initTS(ts, t, cx, cy, cz, nullptr, nullptr);
                    tl_ts = &ts;
                    for (auto& s : body_) { s(ts); if (ts.returned) break; }
                }
                return;
            }
            runCoopCTA(cta, cx, cy, cz, bt, dynCount, initTS);
        };

        auto& pool = xla::ThreadPool::global();
        if (gt <= 1 || pool.concurrency() <= 1) {
            for (uint32_t cta = 0; cta < gt; ++cta) runCTA(cta);
        } else {
            // Chunk the grid so each worker gets a few CTAs — amortises task
            // overhead while keeping the load balanced across cores.
            int64_t grain = std::max<int64_t>(1, static_cast<int64_t>(gt) /
                                                     (static_cast<int64_t>(pool.concurrency()) * 4));
            pool.parallelFor(static_cast<int64_t>(gt), grain,
                             [&](int64_t cta) { runCTA(static_cast<uint32_t>(cta)); });
        }
        return true;
    }

    // Cooperative CTA execution: one fiber per thread; a round-robin scheduler
    // resumes each fiber until it reaches __syncthreads() (or finishes), then
    // releases them all together — correct for barriers anywhere (loops, ifs),
    // no kernel transformation. Threads share one block-wide `shared` buffer.
    template <class Init>
    void runCoopCTA(uint32_t /*cta*/, uint32_t cx, uint32_t cy, uint32_t cz, uint32_t bt,
                    int64_t dynCount, Init&& initTS) {
#if VGRE_COOP_FIBERS
        const uint32_t nwarps = (bt + 31) / 32;
        std::vector<Cell> shared(sharedSlots_ ? sharedSlots_ : 1);
        std::vector<uint64_t> sharedBytes((sharedBytes_ + 7) / 8 + 1, 0);   // 8-byte aligned
        std::vector<Cell> dynShared(dynCount > 0 ? (size_t)dynCount : 1);
        std::vector<Cell> shflPub(nwarps * 32), shflSnap(nwarps * 32);
        std::vector<uint32_t> shflActive(bt, 0), shflMask(bt, 0xffffffffu);
        uint32_t blkVote[3] = {0, 0, 0};   // [count, any, all] for __syncthreads_{count,or,and}
        std::vector<TS> ts(bt);
        std::vector<Fiber> fibers(bt);
#if VGRE_COOP_WIN
        // The worker thread becomes a fiber so it can switch to the work fibers; it
        // is the scheduler. (A thread-pool worker may already be a fiber from an
        // earlier CTA, in which case we reuse it and don't convert back.)
        const bool wasFiber = IsThreadAFiber() != FALSE;
        void* schedFiber = wasFiber ? GetCurrentFiber() : ConvertThreadToFiber(nullptr);
#else
        ucontext_t sched;
#endif
        for (uint32_t t = 0; t < bt; ++t) {
            initTS(ts[t], t, cx, cy, cz, shared.data(), dynShared.data());
            ts[t].lintid = t; ts[t].shflPub = shflPub.data(); ts[t].shflSnap = shflSnap.data();
            ts[t].shflActive = shflActive.data(); ts[t].shflMask = shflMask.data(); ts[t].blkVote = blkVote;
            ts[t].fiberArr = fibers.data(); ts[t].nthreads = bt;
            ts[t].sharedBytes = reinterpret_cast<uint8_t*>(sharedBytes.data());
            Fiber& f = fibers[t];
            f.body = &body_; f.ts = &ts[t];
#if VGRE_COOP_WIN
            f.sched = &schedFiber;
            f.wf = CreateFiber(1 << 17, fiberTrampoline, &f);   // 128 KiB stack
#else
            f.sched = &sched;
            f.stack.resize(1 << 17);   // 128 KiB per fiber (kernels are shallow)
            getcontext(&f.ctx);
            f.ctx.uc_stack.ss_sp = f.stack.data();
            f.ctx.uc_stack.ss_size = f.stack.size();
            f.ctx.uc_link = &sched;    // returning from the body lands back in the scheduler
            makecontext(&f.ctx, fiberTrampoline, 0);
#endif
            ts[t].fiber = &f;
        }
        // Drive to completion: resume every runnable fiber (to its next barrier or
        // finish), then release whatever is satisfied — the block barrier when all
        // live fibers are at __syncthreads, and each warp independently when all its
        // live lanes are at a shuffle (snapshotting the published values first so a
        // fast lane racing ahead can't clobber a value another lane hasn't read).
        auto laneLive = [&](uint32_t w, uint32_t l) {
            uint32_t t = w * 32 + l; return t < bt && !fibers[t].done;
        };
        for (;;) {
            bool ranAny = false, allDone = true;
            for (uint32_t t = 0; t < bt; ++t) {
                if (fibers[t].done) continue;
                allDone = false;
                if (fibers[t].wait != WAIT_NONE) continue;
                ranAny = true;
                tl_ts = fibers[t].ts;                 // cell-space pointers resolve against it
#if VGRE_COOP_WIN
                SwitchToFiber(fibers[t].wf);           // runs until barrier/shuffle or done
#else
                g_startFiber = &fibers[t];
                swapcontext(&sched, &fibers[t].ctx);   // runs until barrier/shuffle or done
#endif
            }
            if (allDone) break;

            bool released = false;
            // Block barrier: every live fiber parked at __syncthreads.
            bool allBlock = true;
            for (uint32_t t = 0; t < bt; ++t) if (!fibers[t].done && fibers[t].wait != WAIT_BLOCK) { allBlock = false; break; }
            if (allBlock) {
                // Compute the block vote over the participants, in case this barrier
                // is a __syncthreads_{count,and,or} (harmless for a plain __syncthreads).
                uint32_t count = 0; bool any = false, all = true, anyPart = false;
                for (uint32_t t = 0; t < bt; ++t) {
                    if (fibers[t].done || fibers[t].wait != WAIT_BLOCK) continue;
                    anyPart = true;
                    if (shflPub[t].asI() != 0) { ++count; any = true; } else all = false;
                }
                blkVote[0] = count; blkVote[1] = any ? 1 : 0; blkVote[2] = (anyPart && all) ? 1 : 0;
                for (uint32_t t = 0; t < bt; ++t) if (!fibers[t].done) fibers[t].wait = WAIT_NONE;
                released = true;
            } else {
                // Warp ops: in each warp, the lanes parked with the same member mask are
                // released together once every live lane of that mask is parked with it
                // (lanes of other branches synchronise among themselves); when every live
                // lane is parked and no such group is complete (masks naming lanes that
                // took another path), all of them are released as one.
                for (uint32_t w = 0; w < nwarps; ++w) {
                    uint32_t live = 0, parked = 0;
                    for (uint32_t l = 0; l < 32; ++l) {
                        if (!laneLive(w, l)) continue;
                        live |= 1u << l;
                        if (fibers[w * 32 + l].wait == WAIT_WARP) parked |= 1u << l;
                    }
                    if (!parked) continue;
                    auto release = [&](uint32_t group) {
                        for (uint32_t l = 0; l < 32; ++l) if (group & (1u << l)) {
                            shflSnap[w * 32 + l] = shflPub[w * 32 + l];   // snapshot before any reads
                            shflActive[w * 32 + l] = group;
                            fibers[w * 32 + l].wait = WAIT_NONE;
                        }
                        released = true;
                    };
                    bool any = false;
                    for (uint32_t todo = parked; todo;) {
                        uint32_t l0 = 0;
                        while (!((todo >> l0) & 1u)) ++l0;
                        const uint32_t m = shflMask[w * 32 + l0];
                        uint32_t group = 0;
                        for (uint32_t l = 0; l < 32; ++l)
                            if ((parked & (1u << l)) && shflMask[w * 32 + l] == m) group |= 1u << l;
                        todo &= ~group;
                        if ((m & live & ~group) == 0) { release(group); any = true; }
                    }
                    if (!any && parked == live) release(parked);
                }
            }
            if (!released && !ranAny) break;   // no progress possible (divergent/UB) — avoid a hang
        }
#if VGRE_COOP_WIN
        for (uint32_t t = 0; t < bt; ++t) if (fibers[t].wf) DeleteFiber(fibers[t].wf);
        if (!wasFiber) ConvertFiberToThread();   // restore the worker for the pool
#endif
#endif  // VGRE_COOP_FIBERS
    }

    // Populated by Compiler (friend-like via public setters kept minimal).
    std::vector<ParamInfo> params_;
    std::vector<StmtFn> body_;
    // Recursive __device__ bodies, owned for the kernel's lifetime (call closures
    // hold raw pointers into these — keeping them here avoids a shared_ptr self-cycle).
    std::vector<std::shared_ptr<StmtFn>> recBodies_;
    size_t numSlots_ = 0;
    size_t sharedSlots_ = 0;   // block-wide __shared__ Cell count
    size_t localBytes_ = 0, sharedBytes_ = 0;   // per-thread / block-wide arrays of structs
    int dynSharedBytes_ = 0;   // element size of dynamic extern __shared__ (0: none)
    bool coop_ = false;        // uses __shared__/__syncthreads → fiber scheduler

    void loadParams(TS& ts) const {
        for (size_t k = 0; k < params_.size(); ++k) {
            const ParamInfo& pi = params_[k];
            const char* ap = reinterpret_cast<const char*>(ts.args[k]);
            if (!pi.members.empty()) {   // by-value struct: load each member at its offset
                for (size_t i = 0; i < pi.members.size(); ++i)
                    ts.regs[pi.base + i] = memLoad(reinterpret_cast<int64_t>(ap + pi.members[i].offset), pi.members[i].type);
            } else {                     // scalar / pointer: the arg points at the value
                ts.regs[pi.base] = memLoad(reinterpret_cast<int64_t>(ap), pi.type);
            }
        }
    }
};

// Lowers the AST to closures. Fails (sets err) on unsupported constructs.
struct Compiler {
    std::unordered_map<std::string, size_t> slot;   // var name -> register slot
    std::unordered_map<std::string, Type> vtype;    // var name -> type
    // Per-thread local arrays (`float acc[8];`, `float t[4][4];`): a contiguous
    // run of Cell slots [base, base+size). Indexed by slot, not by memory address
    // — private to the thread, so no barriers/atomics are needed and these stay
    // on the fast tier. `dims` are the per-dimension sizes for row-major flatten.
    struct LocalArr { size_t base; Type elem; int size; std::vector<int> dims; bool isShared = false;
                      bool isDyn = false;      // isDyn: dynamic extern __shared__ (size from the launch)
                      bool isBytes = false; }; // an array of structs: `base` is a byte offset into
                                               // TS::localBytes / TS::sharedBytes
    size_t localBytesNext = 0, sharedBytesNext = 0;
    // Reserve `n` structs of type `t` in a byte area; false (after fail) if unknown.
    bool reserveStructArray(const std::string& name, const Stmt& s, bool shared) {
        const StructDef* def = findStruct(s.type.structName);
        if (!def) { fail("unknown struct '" + s.type.structName + "'"); return false; }
        if (s.arrayDims.size() > 1) { fail("multi-dimensional arrays of structs are not supported"); return false; }
        size_t& next = shared ? sharedBytesNext : localBytesNext;
        next = (next + 15) / 16 * 16;
        LocalArr la{next, s.type, s.arraySize, std::vector<int>{s.arraySize}, shared};
        la.isBytes = true;
        arrays[name] = la;
        next += (size_t)def->size * (size_t)s.arraySize;
        return true;
    }
    struct SharedScalar { size_t base; Type type; };
    std::unordered_map<std::string, SharedScalar> sharedScalars;   // `__shared__ T x;`
    Type dynSharedElem;            // element type of the dynamic extern __shared__ arrays
    bool hasDynShared = false;
    std::unordered_map<std::string, LocalArr> arrays;
    size_t nextSlot = 0;
    size_t sharedNext = 0;        // block-wide `__shared__` element count (separate address space)
    bool hasBarrier = false;      // kernel calls __syncthreads() → needs cooperative execution
    bool failed = false;
    std::string err;
    int line = 0, col = 0;
    int loopDepth = 0, switchDepth = 0;   // statically enclosing loops / switches (break & continue checks)

    // A case label: an integer constant expression.
    static bool constInt(const Expr& e, int64_t& v) {
        switch (e.kind) {
            case Expr::IntLit: v = e.ival; return true;
            case Expr::Cast: return !e.args.empty() && constInt(*e.args[0], v);
            case Expr::Unary: {
                int64_t a;
                if (e.args.empty() || !constInt(*e.args[0], a)) return false;
                if (e.str == "-") { v = -a; return true; }
                if (e.str == "+") { v = a; return true; }
                if (e.str == "~") { v = ~a; return true; }
                if (e.str == "!") { v = !a; return true; }
                return false;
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

    // `__device__` helper functions callable from this kernel (name -> definition),
    // inlined at each call site (see inlineDeviceCall). `retCtx` is the per-inline
    // return context (the slot the value lands in + its type); `inlining` guards
    // against recursion (unsupported when inlining).
    std::unordered_map<std::string, const Kernel*> deviceFns;
    struct RetCtx { size_t retSlot; Type retType; };
    std::vector<RetCtx> retCtx;
    std::unordered_map<std::string, int> inlining;

    // Recursion: a `__device__` function that can transitively reach itself is NOT
    // inlined (that would loop forever at compile time). It is compiled once into a
    // shared body callable over a fixed slot frame; each call saves that frame, runs
    // the body, then restores it — so the native C++ stack carries the nested frames.
    struct RecFn {
        std::shared_ptr<StmtFn> body;     // filled after the body compiles (forward ref for self-calls)
        std::vector<size_t> pslots;       // parameter slots
        std::vector<Type> ptypes;
        size_t frameLo = 0, frameHi = 0;  // the callee's slot range [lo,hi) to save/restore
        size_t retSlot = 0;
        Type rt;
    };
    std::unordered_map<std::string, std::shared_ptr<RecFn>> recFns_;
    std::set<std::string> recursiveFns_;   // fns on a call cycle (computed once)

    // Struct layouts (member offsets/types) come from the parsed module.
    const Module* mod = nullptr;
    const StructDef* findStruct(const std::string& n) { return mod ? mod->findStruct(n) : nullptr; }

    // A struct **value** (a local `V v;` or a by-value struct param): a contiguous
    // run of Cell slots, one per member, like a small named array.
    struct StructVar { size_t base; const StructDef* def; };
    std::unordered_map<std::string, StructVar> structVars;

    // Reserve one slot per member for a struct variable/param.
    void declareStructVar(const std::string& name, const Type& t) {
        const StructDef* def = findStruct(t.structName);
        if (!def) { fail("unknown struct '" + t.structName + "'"); return; }
        size_t base = nextSlot;
        nextSlot += def->members.size();
        structVars[name] = {base, def};
        vtype[name] = t;   // so estimateType(Ident) sees the struct type
    }

    // `v.field` on a struct value → the member's slot and type. `.ok` false (no
    // fail) when `obj` isn't a known struct value.
    struct ValMember { size_t slot; Type type; bool ok = false; };
    ValMember structValueMember(const Expr& obj, const std::string& field) {
        if (obj.kind != Expr::Ident) return {};
        auto it = structVars.find(obj.str);
        if (it == structVars.end()) return {};
        const StructDef* def = it->second.def;
        for (size_t i = 0; i < def->members.size(); ++i)
            if (def->members[i].name == field) return { it->second.base + i, def->members[i].type, true };
        fail("no member '." + field + "' in struct '" + def->name + "'");
        return {};
    }

    // A struct member accessed in memory. Two forms, matching the interpreter:
    //   `p->field`     — obj a struct-pointer expression; struct is at p.
    //   `arr[i].field` — obj is `arr[i]` with arr a struct array (struct*); the
    //                    element is at arr + i*sizeof(struct).
    // Returns the member's address closure + type; `.ok` false (no fail) when obj
    // isn't a struct member reference in memory.
    struct MemAcc { ExprFn addr; Type type; bool ok = false; };
    MemAcc structPtrMember(const Expr& member) {
        const Expr& obj = *member.args[0];
        std::function<int64_t(TS&)> base;
        const StructDef* def = nullptr;
        Type ot = estimateType(obj);
        if (ot.isPointer() && ot.base == Type::Struct && ot.ptr == 1) {   // p->field
            def = findStruct(ot.structName);
            ExprFn pv = compileExpr(obj); if (failed) return {};
            base = [pv](TS& ts) { return pv(ts).asI(); };
        } else if (obj.kind == Expr::Index) {                            // arr[i].field
            Type at = estimateType(*obj.args[0]);
            if (!(at.isPointer() && at.base == Type::Struct && at.ptr == 1)) return {};
            def = findStruct(at.structName);
            if (!def) { fail("unknown struct '" + at.structName + "'"); return {}; }
            const int64_t stride = def->size;
            ExprFn arr = compileExpr(*obj.args[0]);
            ExprFn idx = compileExpr(*obj.args[1]);
            if (failed) return {};
            base = [arr, idx, stride](TS& ts) { return arr(ts).asI() + idx(ts).asI() * stride; };
        } else {
            return {};
        }
        const StructMember* m = def ? def->find(member.str) : nullptr;
        if (!m) { fail("no member '" + member.str + "' in struct '" + (def ? def->name : "?") + "'"); return {}; }
        const int off = m->offset;
        MemAcc r; r.type = m->type; r.ok = true;
        r.addr = [base, off](TS& ts) { return Cell::I(base(ts) + off); };
        return r;
    }

    void fail(const std::string& m) {
        if (failed) return;
        failed = true;
        err = std::to_string(line) + ":" + std::to_string(col) + ": " + m;
    }

    size_t declare(const std::string& name, const Type& t) {
        auto it = slot.find(name);
        if (it != slot.end()) { vtype[name] = t; return it->second; }
        size_t s = nextSlot++;
        slot[name] = s; vtype[name] = t;
        return s;
    }

    // Pre-scan: reject barriers/shared, and allocate a slot for every local.
    void scan(const Stmt& s) {
        if (failed) return;
        if (s.kind == Stmt::VarDecl) {
            if (s.isShared) {
                // `__shared__` array → block-wide storage (its own address space).
                // A dynamic `extern __shared__` (arraySize 0) or scalar shared still
                // defers to the interpreter.
                if (s.isExternShared) {
                    // Dynamic `extern __shared__ T name[];` — every such array aliases the
                    // same launch-sized block buffer (CUDA semantics), so they must agree
                    // on the element type to be representable as typed cells.
                    if (s.type.ptr != 0 || s.type.isStruct() || s.type.base == Type::Half) {
                        fail("dynamic __shared__ of this element type runs on the interpreter tier"); return;
                    }
                    if (hasDynShared && (dynSharedElem.base != s.type.base ||
                                         dynSharedElem.isUnsigned != s.type.isUnsigned)) {
                        fail("dynamic __shared__ arrays of different element types run on the interpreter tier"); return;
                    }
                    hasDynShared = true; dynSharedElem = s.type;
                    LocalArr la{0, s.type, -1, std::vector<int>{-1}, true};
                    la.isDyn = true;
                    arrays[s.name] = la;
                    return;
                }
                if (s.arraySize <= 0) {                       // scalar `__shared__ T x;`
                    if (s.expr) { fail("a __shared__ variable cannot have an initializer"); return; }
                    if (s.type.isStruct() || s.type.base == Type::Half) {
                        fail("scalar __shared__ of this type runs on the interpreter tier"); return;
                    }
                    sharedScalars[s.name] = SharedScalar{sharedNext, s.type};
                    vtype[s.name] = s.type;
                    sharedNext += 1;
                    return;
                }
                if (s.type.isStruct() && s.type.ptr == 0) { reserveStructArray(s.name, s, true); return; }
                size_t base = sharedNext;
                sharedNext += (size_t)s.arraySize;
                std::vector<int> dims = s.arrayDims.empty()
                                            ? std::vector<int>{s.arraySize} : s.arrayDims;
                arrays[s.name] = LocalArr{base, s.type, s.arraySize, std::move(dims), true};
                return;
            }
            if (s.arraySize > 0 && s.type.isStruct() && s.type.ptr == 0) { reserveStructArray(s.name, s, false); return; }
            if (s.arraySize > 0) {
                // Reserve a contiguous slot run for the per-thread local array.
                size_t base = nextSlot;
                nextSlot += (size_t)s.arraySize;
                std::vector<int> dims = s.arrayDims.empty()
                                            ? std::vector<int>{s.arraySize} : s.arrayDims;
                arrays[s.name] = LocalArr{base, s.type, s.arraySize, std::move(dims), false};
                return;
            }
            if (s.type.isStruct()) { declareStructVar(s.name, s.type); return; }   // local struct value
            declare(s.name, s.type);
        }
        scanExprBarriers(s.expr.get());
        for (auto& c : s.body) scan(*c);
        for (auto& c : s.elseBody) scan(*c);
        if (s.forInit) scan(*s.forInit);
        scanExprBarriers(s.forCond.get());
        scanExprBarriers(s.forIncr.get());
    }
    void scanExprBarriers(const Expr* e) {
        if (!e || failed) return;
        if (e->kind == Expr::Call &&
            (e->str == "__syncthreads" || e->str == "__syncwarp" ||
             e->str == "__shfl_sync" || e->str == "__shfl_up_sync" ||
             e->str == "__shfl_down_sync" || e->str == "__shfl_xor_sync" ||
             e->str == "__ballot_sync" || e->str == "__any_sync" || e->str == "__all_sync" ||
             e->str == "__reduce_add_sync" || e->str == "__reduce_min_sync" || e->str == "__reduce_max_sync" ||
             e->str == "__reduce_and_sync" || e->str == "__reduce_or_sync" || e->str == "__reduce_xor_sync" ||
             e->str == "__syncthreads_count" || e->str == "__syncthreads_and" || e->str == "__syncthreads_or" ||
             e->str == "__match_any_sync" || e->str == "__match_all_sync" ||
             e->str == "__activemask")) {
            hasBarrier = true;   // cooperative — run each thread as a fiber, released at the barrier/warp op
        }
        for (auto& a : e->args) scanExprBarriers(a.get());
    }

    static const char* sreg(const std::string& obj) { return obj.c_str(); }

    ExprFn compileExpr(const Expr& e) {
        line = e.line; col = e.col;
        switch (e.kind) {
            case Expr::IntLit: { int64_t v = e.ival; return [v](TS&) { return Cell::I(v); }; }
            // A float literal (`1.5f`, no `wide`) holds its float-rounded value, not
            // the full double text — matching the constant the codegen emits.
            case Expr::FloatLit: {
                double v = e.wide ? e.fval : static_cast<double>(static_cast<float>(e.fval));
                return [v](TS&) { return Cell::F(v); };
            }
            case Expr::Ident: {
                auto ss = sharedScalars.find(e.str);
                if (ss != sharedScalars.end()) {           // `__shared__ T x;` — the block cell
                    const size_t b = ss->second.base;
                    return [b](TS& ts) { return ts.shared[b]; };
                }
                auto it = slot.find(e.str);
                if (it == slot.end()) {
                    if (auto ai = arrays.find(e.str); ai != arrays.end()) {
                        // The array as a pointer value: a cell-space address of element 0.
                        const LocalArr la = ai->second;
                        if (la.isBytes) {   // an array of structs: its real address
                            const size_t off = la.base;
                            if (la.isShared) return [off](TS& ts) { return Cell::I((int64_t)(intptr_t)(ts.sharedBytes + off)); };
                            return [off](TS& ts) { return Cell::I((int64_t)(intptr_t)(ts.localBytes.data() + off)); };
                        }
                        const int eb = la.elem.isPointer() ? 8 : la.elem.elemBytes();
                        if (eb <= 0) { fail("a pointer to an array of structs is not supported"); return {}; }
                        const CellSpace sp = la.isDyn ? kSpaceDyn : la.isShared ? kSpaceShared : kSpaceRegs;
                        const size_t base = la.base;
                        return [sp, base, eb](TS&) { return Cell::I(cellAddress(sp, base, eb)); };
                    }
                    fail("undeclared identifier '" + e.str + "'");
                    return {};
                }
                size_t s = it->second;
                return [s](TS& ts) { return ts.regs[s]; };
            }
            case Expr::Member: return compileMember(e);
            case Expr::Index:  return compileLoad(e);
            // Narrow compound-op results to their static type so intermediate
            // float ops round to float and 32-bit int ops wrap at 32 bits — the
            // Cell otherwise carries double/int64 and would diverge from the
            // interpreter. (Cast/Assign already narrow via coerce.)
            case Expr::Unary:  return narrowResult(compileUnary(e), e);
            case Expr::Binary: return narrowResult(compileBinary(e), e);
            case Expr::Assign: return compileAssign(e);
            case Expr::Call:   return narrowResult(compileCall(e), e);
            case Expr::Cast:   return compileCast(e);
            case Expr::Ternary: return narrowResult(compileTernary(e), e);
            case Expr::StrLit:
                fail("a string literal is only supported as the format argument of printf");
                return {};
        }
        fail("unsupported expression");
        return {};
    }

    ExprFn compileCast(const Expr& e) {
        ExprFn a = compileExpr(*e.args[0]);
        if (failed) return {};
        Type t = e.castType;
        const Type from = estimateType(*e.args[0]);
        if (t.isFloating() && !from.isPointer() && from.base == Type::Long && from.isUnsigned)   // u64 → float: unsigned value
            return [a, t](TS& ts) {
                const Cell v = a(ts);
                return coerce(v.isFloat ? v : Cell::F((double)(uint64_t)v.i), t);
            };
        return [a, t](TS& ts) { return coerce(a(ts), t); };
    }

    ExprFn compileTernary(const Expr& e) {
        ExprFn c = compileExpr(*e.args[0]);
        ExprFn t = compileExpr(*e.args[1]);
        ExprFn f = compileExpr(*e.args[2]);
        if (failed) return {};
        return [c, t, f](TS& ts) -> Cell { return c(ts).truthy() ? t(ts) : f(ts); };
    }

    ExprFn compileMember(const Expr& e) {
        const Expr& obj = *e.args[0];
        int comp = e.str == "x" ? 0 : e.str == "y" ? 1 : e.str == "z" ? 2 : -1;
        if (obj.kind == Expr::Ident && comp >= 0) {
            const std::string& o = obj.str;
            if (o == "threadIdx") return [comp](TS& ts) { return Cell::I(ts.tid[comp]); };
            if (o == "blockIdx")  return [comp](TS& ts) { return Cell::I(ts.ctaid[comp]); };
            if (o == "blockDim")  return [comp](TS& ts) { return Cell::I(ts.ntid[comp]); };
            if (o == "gridDim")   return [comp](TS& ts) { return Cell::I(ts.nctaid[comp]); };
        }
        // v.field on a struct value (local / by-value param): read the member slot.
        ValMember vm = structValueMember(*e.args[0], e.str);
        if (failed) return {};
        if (vm.ok) { size_t sl = vm.slot; return [sl](TS& ts) { return ts.regs[sl]; }; }
        // p->field on a pointer-to-struct: load the member from memory.
        MemAcc ma = structPtrMember(e);
        if (failed) return {};
        if (ma.ok) {
            ExprFn addr = std::move(ma.addr); Type mt = ma.type;
            return [addr, mt](TS& ts) { return memLoad(addr(ts).asI(), mt); };
        }
        fail("unsupported member access");
        return {};
    }

    // Peel nested Index nodes (`A[i][j]` → Index(Index(A,i),j)). Returns the
    // innermost base expr; fills `idxs` outer-dimension-first ([i, j]).
    static const Expr* peelIndex(const Expr& index, std::vector<const Expr*>& idxs) {
        std::vector<const Expr*> rev;
        const Expr* cur = &index;
        while (cur->kind == Expr::Index) { rev.push_back(cur->args[1].get()); cur = cur->args[0].get(); }
        for (auto it = rev.rbegin(); it != rev.rend(); ++it) idxs.push_back(*it);
        return cur;
    }

    // If `index` (possibly nested A[i][j]) targets a local array, returns it and
    // compiles the row-major flattened element index into `flatOut`; else null.
    const LocalArr* localArrayAccess(const Expr& index, ExprFn& flatOut) {
        std::vector<const Expr*> idxs;
        const Expr* root = peelIndex(index, idxs);
        if (root->kind != Expr::Ident) return nullptr;
        auto it = arrays.find(root->str);
        if (it == arrays.end()) return nullptr;
        const LocalArr& la = it->second;
        if (la.isBytes) return nullptr;   // arrays of structs are addressed as memory
        if (idxs.size() != la.dims.size()) {
            fail("array '" + root->str + "' expects " + std::to_string(la.dims.size()) +
                 " index(es), got " + std::to_string(idxs.size()));
            return nullptr;
        }
        ExprFn flat = compileExpr(*idxs[0]);
        if (failed) return nullptr;
        for (size_t d = 1; d < idxs.size(); ++d) {
            int dim = la.dims[d];
            ExprFn prev = flat, ik = compileExpr(*idxs[d]);
            if (failed) return nullptr;
            flat = [prev, dim, ik](TS& ts) { return Cell::I(prev(ts).asI() * dim + ik(ts).asI()); };
        }
        flatOut = std::move(flat);
        return &it->second;
    }

    // The pointee (element) type of an index base — for load/store width.
    Type pointee(const Expr& index) {
        std::vector<const Expr*> idxs;
        const Expr* root = peelIndex(index, idxs);
        if (root->kind == Expr::Ident) {
            auto la = arrays.find(root->str);
            if (la != arrays.end()) return la->second.elem;
            auto it = vtype.find(root->str);
            if (it != vtype.end() && it->second.isPointer()) { Type t = it->second; t.ptr -= 1; return t; }
        }
        Type t; t.base = Type::Int; return t;
    }

    static Type scalar(Type::Base b) { Type t; t.base = b; return t; }

    // Static type of an expression — enough to know the width/precision each
    // result must be narrowed to. Mirrors the codegen's estimateType over the
    // subset the compiled tier accepts (no structs/half beyond pass-through).
    Type estimateType(const Expr& e) {
        switch (e.kind) {
            case Expr::FloatLit: return scalar(e.wide ? Type::Double : Type::Float);
            case Expr::IntLit: return intLiteralType(e);
            case Expr::Ident: {
                auto it = vtype.find(e.str);
                if (it != vtype.end()) return it->second;
                auto ar = arrays.find(e.str);
                if (ar != arrays.end()) { Type t = ar->second.elem; t.ptr += 1; return t; }
                return scalar(Type::Int);
            }
            case Expr::Member: {
                const Expr& obj = *e.args[0];
                if (obj.kind == Expr::Ident) {                       // v.field on a struct value
                    auto sv = structVars.find(obj.str);
                    if (sv != structVars.end()) {
                        const StructMember* m = sv->second.def->find(e.str);
                        if (m) return m->type;
                    }
                }
                Type ot = estimateType(obj);                          // p->field on a struct pointer
                if (ot.isPointer() && ot.base == Type::Struct && ot.ptr == 1) {
                    const StructDef* def = findStruct(ot.structName);
                    const StructMember* m = def ? def->find(e.str) : nullptr;
                    if (m) return m->type;
                }
                if (obj.kind == Expr::Index) {                         // arr[i].field on a struct array
                    Type at = estimateType(*obj.args[0]);
                    if (at.isPointer() && at.base == Type::Struct && at.ptr == 1) {
                        const StructDef* def = findStruct(at.structName);
                        const StructMember* m = def ? def->find(e.str) : nullptr;
                        if (m) return m->type;
                    }
                }
                return scalar(Type::Int);   // threadIdx/blockIdx/… builtins
            }
            case Expr::Index:   return pointee(e);
            case Expr::Cast:    return e.castType;
            case Expr::Unary:
                if (e.str == "!") return scalar(Type::Int);
                if (e.str == "*") { Type t = estimateType(*e.args[0]); if (t.ptr > 0) t.ptr--; return t; }
                if (e.str == "&") { Type t = estimateType(*e.args[0]); t.ptr++; return t; }
                return estimateType(*e.args[0]);
            case Expr::Binary: {
                const std::string& o = e.str;
                if (o == "<" || o == "<=" || o == ">" || o == ">=" || o == "==" || o == "!=" ||
                    o == "&&" || o == "||") return scalar(Type::Int);
                return opType(o, estimateType(*e.args[0]), estimateType(*e.args[1]));
            }
            case Expr::Assign:  return estimateType(*e.args[0]);
            case Expr::Ternary: return promoteT(estimateType(*e.args[1]), estimateType(*e.args[2]));
            case Expr::StrLit: { Type t = scalar(Type::Char); t.ptr = 1; t.isConst = true; return t; }
            case Expr::Call: {
                const std::string& fn = e.str;
                if (fn == "printf") return scalar(Type::Int);
                if (isHalfResultIntrinsic(fn)) return scalar(Type::Half);
                if (fn == "__half2float") return scalar(Type::Float);
                if (fn == "__float_as_int") return scalar(Type::Int);
                if (fn == "__float_as_uint") { Type t = scalar(Type::Int); t.isUnsigned = true; return t; }
                if (fn == "__int_as_float" || fn == "__uint_as_float") return scalar(Type::Float);
                if (fn == "__double_as_longlong") return scalar(Type::Long);
                if (fn == "__longlong_as_double") return scalar(Type::Double);
                if (fn == "__heq" || fn == "__hne" || fn == "__hlt" || fn == "__hle" ||
                    fn == "__hgt" || fn == "__hge") return scalar(Type::Int);
                auto df = deviceFns.find(fn);
                if (df != deviceFns.end()) return df->second->returnType;   // user __device__ helper
                if (fn == "min" || fn == "max")
                    return e.args.size() < 2 ? scalar(Type::Int) : promoteT(estimateType(*e.args[0]), estimateType(*e.args[1]));
                if (fn == "abs")       return e.args.empty() ? scalar(Type::Int) : estimateType(*e.args[0]);
                if (fn == "atomicAdd" || fn == "atomicSub" || fn == "atomicExch" || fn == "atomicMin" ||
                    fn == "atomicMax" || fn == "atomicAnd" || fn == "atomicOr" || fn == "atomicXor" ||
                    fn == "atomicCAS")
                    return e.args.size() < 2 ? scalar(Type::Int) : estimateType(*e.args[1]);
                // Warp shuffle returns the shuffled variable's type; vote/reduce/count
                // return int (not the default-double for a non-`f` name).
                if ((fn == "__shfl_sync" || fn == "__shfl_up_sync" || fn == "__shfl_down_sync" ||
                     fn == "__shfl_xor_sync") && e.args.size() >= 2) return estimateType(*e.args[1]);
                // CUDA: masks are unsigned; add/min/max reductions follow the value's signedness
                if (fn == "__ballot_sync" || fn == "__activemask" || fn == "__match_any_sync" ||
                    fn == "__match_all_sync" || fn == "__reduce_and_sync" || fn == "__reduce_or_sync" ||
                    fn == "__reduce_xor_sync") {
                    Type t = scalar(Type::Int); t.isUnsigned = true; return t;
                }
                if ((fn == "__reduce_add_sync" || fn == "__reduce_min_sync" || fn == "__reduce_max_sync") &&
                    e.args.size() == 2) {
                    Type t = scalar(Type::Int); t.isUnsigned = estimateType(*e.args[1]).isUnsigned; return t;
                }
                if (fn == "__any_sync" || fn == "__all_sync" ||
                    fn == "__syncthreads_count" || fn == "__syncthreads_and" || fn == "__syncthreads_or")
                    return scalar(Type::Int);
                // Texture/surface fetches return a float sample (VGRE's scalar path).
                if (fn == "tex1D" || fn == "tex2D" || fn == "tex3D" || fn == "tex1Dfetch" ||
                    fn == "tex2DLod" || fn == "tex1DLayered" || fn == "tex2DLayered" ||
                    fn == "tex2DLayeredLod" || fn == "texCubemap" || fn == "texCubemapLayered" ||
                    fn == "surf2Dread")
                    return scalar(Type::Float);
                // Math intrinsic: the `f`-suffixed spelling returns float, else double.
                return scalar(!fn.empty() && fn.back() == 'f' ? Type::Float : Type::Double);
            }
        }
        return scalar(Type::Int);
    }

    // Wrap a compound-op closure so its result is narrowed to the op's static
    // type. Only floats and sub-64-bit ints need it (double/long/pointer are
    // already the Cell's full width), so we skip the rest to avoid overhead.
    ExprFn narrowResult(ExprFn fn, const Expr& e) {
        if (failed || !fn) return fn;
        Type t = estimateType(e);
        const bool needs = t.ptr == 0 &&
            (t.base == Type::Float || t.base == Type::Half || t.base == Type::Bool ||
             t.base == Type::Char || t.base == Type::Short || t.base == Type::Int);
        if (!needs) return fn;
        return [fn, t](TS& ts) { return coerce(fn(ts), t); };
    }

    ExprFn compileLoad(const Expr& e) {
        ExprFn flat;
        if (const LocalArr* la = localArrayAccess(e, flat)) {  // acc[i] / t[i][j] — slot access
            if (failed) return {};
            size_t base = la->base; int sz = la->size; bool sh = la->isShared; bool dyn = la->isDyn;
            return [base, flat, sz, sh, dyn](TS& ts) -> Cell {
                int64_t i = flat(ts).asI();
                const int64_t lim = dyn ? ts.dynCount : sz;
                if (i < 0 || i >= lim) return Cell::I(0);    // OOB → 0 (no fault)
                return (dyn ? ts.dynShared : sh ? ts.shared : ts.regs.data())[base + (size_t)i];
            };
        }
        ExprFn base = compileExpr(*e.args[0]);
        ExprFn idx  = compileExpr(*e.args[1]);
        if (failed) return {};
        Type pt = pointee(e);
        const int bytes = pt.isPointer() ? 8 : pt.elemBytes();
        // Width- and sign-exact: 1/2-byte elements (char, uint8_t, short, bool) and
        // `unsigned int` (zero-extended) load exactly as the interpreter/hardware do.
        if (pt.isFloating() || pt.isPointer() || bytes == 8 || (bytes == 4 && !pt.isUnsigned)) {
            const bool fp = pt.isFloating();
            return [base, idx, bytes, fp, pt](TS& ts) -> Cell {
                int64_t addr = base(ts).asI() + idx(ts).asI() * bytes;
                if (isCellAddress(addr)) return coerce(*cellAt(addr, bytes), pt);
                if (fp) {
                    if (bytes == 8) { double d; std::memcpy(&d, reinterpret_cast<void*>(addr), 8); return Cell::F(d); }
                    float f; std::memcpy(&f, reinterpret_cast<void*>(addr), 4); return Cell::F(f);
                }
                if (bytes == 8) { int64_t v; std::memcpy(&v, reinterpret_cast<void*>(addr), 8); return Cell::I(v); }
                int32_t v; std::memcpy(&v, reinterpret_cast<void*>(addr), 4); return Cell::I(static_cast<int64_t>(v));
            };
        }
        return [base, idx, bytes, pt](TS& ts) -> Cell {
            return memLoad(base(ts).asI() + idx(ts).asI() * bytes, pt);
        };
    }

    // Store `value` to index-expr `lhs`.
    StmtFn compileStore(const Expr& lhs, ExprFn value) {
        ExprFn flat;
        if (const LocalArr* la = localArrayAccess(lhs, flat)) {  // acc[i] / t[i][j] = v — slot access
            if (failed) return {};
            size_t base = la->base; int sz = la->size; Type pt = la->elem; bool sh = la->isShared; bool dyn = la->isDyn;
            return [base, flat, value, sz, pt, sh, dyn](TS& ts) {
                int64_t i = flat(ts).asI();
                const int64_t lim = dyn ? ts.dynCount : sz;
                if (i < 0 || i >= lim) return;               // OOB → drop (no fault)
                (dyn ? ts.dynShared : sh ? ts.shared : ts.regs.data())[base + (size_t)i] = coerce(value(ts), pt);
            };
        }
        ExprFn base = compileExpr(*lhs.args[0]);
        ExprFn idx  = compileExpr(*lhs.args[1]);
        if (failed) return {};
        Type pt = pointee(lhs);
        const int bytes = pt.isPointer() ? 8 : pt.elemBytes();
        if (bytes == 1 || bytes == 2) {
            // Sub-word element: store exactly its width (a 4-byte store would
            // overwrite the neighbouring elements).
            return [base, idx, value, bytes, pt](TS& ts) {
                memStore(base(ts).asI() + idx(ts).asI() * bytes, pt, coerce(value(ts), pt));
            };
        }
        bool fp = pt.isFloating();
        return [base, idx, value, bytes, fp, pt](TS& ts) {
            int64_t addr = base(ts).asI() + idx(ts).asI() * bytes;
            Cell v = value(ts);
            if (isCellAddress(addr)) { *cellAt(addr, bytes) = coerce(v, pt); return; }
            if (fp) {
                if (bytes == 8) { double d = v.asF(); std::memcpy(reinterpret_cast<void*>(addr), &d, 8); }
                else { float f = static_cast<float>(v.asF()); std::memcpy(reinterpret_cast<void*>(addr), &f, 4); }
            } else {
                if (bytes == 8) { int64_t x = v.asI(); std::memcpy(reinterpret_cast<void*>(addr), &x, 8); }
                else { int32_t x = static_cast<int32_t>(v.asI()); std::memcpy(reinterpret_cast<void*>(addr), &x, 4); }
            }
        };
    }

    // Element size a pointer to `pointee` strides by (struct size from the layout
    // table; the scalar/pointer width otherwise).
    int64_t strideOf(const Type& pointee) {
        if (pointee.base == Type::Struct && pointee.ptr == 0) {
            const StructDef* def = findStruct(pointee.structName);
            return def ? def->size : 1;
        }
        return pointee.isPointer() ? 8 : pointee.elemBytes();
    }

    ExprFn compileUnary(const Expr& e) {
        if (e.str == "pre++" || e.str == "pre--" || e.str == "post++" || e.str == "post--")
            return compileIncDec(e);
        // `*p` — dereference: load the pointee value at the pointer's address.
        if (e.str == "*") {
            Type pt = estimateType(*e.args[0]);
            if (!pt.isPointer()) { fail("cannot dereference a non-pointer"); return {}; }
            ExprFn a = compileExpr(*e.args[0]);
            if (failed) return {};
            Type pointee = pt; pointee.ptr -= 1;
            return [a, pointee](TS& ts) { return memLoad(a(ts).asI(), pointee); };
        }
        // `&x` — an address. Global memory only: `&p[i]`, `&*p`, `&p->field`.
        // (Shared/local storage is held as typed cells, not addressable bytes.)
        if (e.str == "&") {
            const Expr& t = *e.args[0];
            if (t.kind == Expr::Unary && t.str == "*") return compileExpr(*t.args[0]);
            if (t.kind == Expr::Index) {
                ExprFn flat;
                if (const LocalArr* la = localArrayAccess(t, flat)) {   // &shared[i] / &local[i]
                    const int eb = la->elem.isPointer() ? 8 : la->elem.elemBytes();
                    if (eb <= 0) { fail("'&' of a struct array element is not supported"); return {}; }
                    const CellSpace sp = la->isDyn ? kSpaceDyn : la->isShared ? kSpaceShared : kSpaceRegs;
                    const size_t base = la->base;
                    return [sp, base, eb, flat](TS& ts) {
                        return Cell::I(cellAddress(sp, base + (size_t)flat(ts).asI(), eb));
                    };
                }
                if (failed) return {};
                const Type bt = estimateType(*t.args[0]);
                if (!bt.isPointer()) { fail("'&' of an element of a non-pointer"); return {}; }
                Type pt = bt; pt.ptr -= 1;
                const int64_t stride = strideOf(pt);
                ExprFn base = compileExpr(*t.args[0]);
                ExprFn idx = compileExpr(*t.args[1]);
                if (failed) return {};
                return [base, idx, stride](TS& ts) { return Cell::I(base(ts).asI() + idx(ts).asI() * stride); };
            }
            if (t.kind == Expr::Member) {
                MemAcc ma = structPtrMember(t);
                if (failed) return {};
                if (ma.ok) return ma.addr;
            }
            fail("'&' is only supported on global memory (&p[i], &*p, &p->field)");
            return {};
        }
        ExprFn a = compileExpr(*e.args[0]);
        if (failed) return {};
        if (e.str == "+") return a;
        std::string op = e.str;
        return [a, op](TS& ts) -> Cell {
            Cell v = a(ts);
            if (op == "-") return v.isFloat ? Cell::F(-v.f) : Cell::I(-v.i);
            if (op == "!") return Cell::I(v.truthy() ? 0 : 1);
            if (op == "~") return Cell::I(~v.asI());
            return v;
        };
    }

    ExprFn compileIncDec(const Expr& e) {
        const Expr& operand = *e.args[0];
        if (operand.kind != Expr::Ident) { fail("'++'/'--' requires a variable"); return {}; }
        auto ss = sharedScalars.find(operand.str);
        if (ss != sharedScalars.end()) {                   // ++/-- on a `__shared__` scalar
            const size_t b = ss->second.base; const Type vt = ss->second.type;
            const bool inc = e.str.find("++") != std::string::npos;
            const bool pre = e.str.compare(0, 3, "pre") == 0;
            return [b, vt, inc, pre](TS& ts) -> Cell {
                const Cell before = ts.shared[b];
                const Cell after = coerce(before.isFloat ? Cell::F(before.f + (inc ? 1.0 : -1.0))
                                                         : Cell::I(before.i + (inc ? 1 : -1)), vt);
                ts.shared[b] = after;
                return pre ? after : before;
            };
        }
        auto it = slot.find(operand.str);
        if (it == slot.end()) { fail("'++'/'--' of undeclared variable"); return {}; }
        size_t s = it->second;
        bool inc = e.str.find("++") != std::string::npos;
        bool pre = e.str.compare(0, 3, "pre") == 0;
        int64_t step = 1;                                      // a pointer steps one element
        Type t;
        t.base = Type::Int;
        bool typed = false;
        if (auto vt = vtype.find(operand.str); vt != vtype.end()) {
            t = vt->second;
            typed = true;
            if (t.isPointer()) { Type pt = t; pt.ptr -= 1; step = strideOf(pt); }
        }
        // The result has the variable's type: a float or __half rounds, a narrow int wraps.
        return [s, inc, pre, step, t, typed](TS& ts) -> Cell {
            Cell before = ts.regs[s];
            Cell& r = ts.regs[s];
            if (r.isFloat) r.f += inc ? 1.0 : -1.0; else r.i += inc ? step : -step;
            if (typed && !t.isPointer()) r = coerce(r, t);
            return pre ? r : before;
        };
    }

    ExprFn compileBinary(const Expr& e) {
        const std::string& op = e.str;
        ExprFn a = compileExpr(*e.args[0]);
        ExprFn b = compileExpr(*e.args[1]);
        if (failed) return {};
        // Logical &&/|| test each side's truthiness — no arithmetic coercion.
        if (op == "&&" || op == "||") {
            const bool isAnd = (op == "&&");
            return [a, b, isAnd](TS& ts) -> Cell {
                return Cell::I((isAnd ? (a(ts).truthy() && b(ts).truthy())
                                      : (a(ts).truthy() || b(ts).truthy())) ? 1 : 0);
            };
        }
        // Pointer arithmetic: `p ± i` scales the integer index by the pointee size
        // (element-scaled 64-bit addressing), and `p - q` is the element-count
        // difference — matching C and the interpreter (a raw byte add would be
        // silently wrong).
        Type ta = estimateType(*e.args[0]), tb = estimateType(*e.args[1]);
        if ((op == "+" || op == "-") && (ta.isPointer() || tb.isPointer())) {
            if (op == "-" && ta.isPointer() && tb.isPointer()) {          // p - q → ptrdiff
                Type pointee = ta; pointee.ptr -= 1;
                const int64_t stride = strideOf(pointee);
                return [a, b, stride](TS& ts) -> Cell { return Cell::I((a(ts).asI() - b(ts).asI()) / stride); };
            }
            const bool aPtr = ta.isPointer();
            if (op == "-" && !aPtr) { fail("cannot subtract a pointer from an integer"); return {}; }
            ExprFn ptr = aPtr ? a : b, idx = aPtr ? b : a;              // i + p is commutative
            Type pointee = (aPtr ? ta : tb); pointee.ptr -= 1;
            const int64_t stride = strideOf(pointee);
            const bool sub = (op == "-");
            return [ptr, idx, stride, sub](TS& ts) -> Cell {
                int64_t off = (int64_t)(int32_t)idx(ts).asI() * stride;   // index is 32-bit (mul.wide.s32)
                return Cell::I(sub ? ptr(ts).asI() - off : ptr(ts).asI() + off);
            };
        }
        // Compute at the operands' common type (comparisons compare there but
        // yield int, handled by binop); narrowResult wraps the result to its own
        // static type.
        // A shift has the (promoted) type of its left operand.
        const Type ct = opType(op, ta, tb);
        return makeBinary(a, b, op, ct);
    }

    // Assignment as an expression (also used by ExprStmt); returns the stored value.
    // Whole-struct store `p[i] = rhs` / `*p = rhs` (p : S*), where rhs is a struct
    // variable of the same type or a `make_<vectype>(...)` constructor. Stores each
    // member to global memory. Returns a null ExprFn if this isn't a struct store.
    ExprFn compileStructStore(const Expr& lhs, const Expr& rhs) {
        ExprFn baseP, idxE; bool indexed;
        Type bt;
        if (lhs.kind == Expr::Index && lhs.args.size() == 2) {
            bt = estimateType(*lhs.args[0]);
            if (!(bt.base == Type::Struct && bt.ptr == 1)) return {};
            baseP = compileExpr(*lhs.args[0]); idxE = compileExpr(*lhs.args[1]); indexed = true;
        } else if (lhs.kind == Expr::Unary && lhs.str == "*" && lhs.args.size() == 1) {
            bt = estimateType(*lhs.args[0]);
            if (!(bt.base == Type::Struct && bt.ptr == 1)) return {};
            baseP = compileExpr(*lhs.args[0]); indexed = false;
        } else return {};
        const StructDef* def = findStruct(bt.structName);
        if (!def || failed) { if (!def) fail("unknown struct '" + bt.structName + "'"); return {}; }
        const size_t cnt = def->members.size();
        const int structSize = def->size;
        std::vector<int> offs; std::vector<Type> mts;
        for (const auto& m : def->members) { offs.push_back(m.offset); mts.push_back(m.type); }
        std::vector<ExprFn> comps;
        if (rhs.kind == Expr::Ident) {                        // = a struct variable
            auto sit = structVars.find(rhs.str);
            if (sit == structVars.end() || sit->second.def != def) { fail("struct store type mismatch"); return {}; }
            for (size_t i = 0; i < cnt; ++i) { size_t si = sit->second.base + i; comps.push_back([si](TS& ts) { return ts.regs[si]; }); }
        } else if (rhs.kind == Expr::Call && rhs.str.rfind("make_", 0) == 0) {   // = make_T(...)
            if (rhs.args.size() != cnt) { fail("'" + rhs.str + "' expects " + std::to_string(cnt) + " components"); return {}; }
            for (size_t i = 0; i < cnt; ++i) comps.push_back(compileExpr(*rhs.args[i]));
        } else {
            // = p[j] / *q: a whole-struct copy through memory. Read every member into
            // scratch slots first, so overlapping source and destination copy as a value.
            const Type rt = estimateType(rhs);
            if (!(rt.base == Type::Struct && rt.ptr == 0 && rt.structName == bt.structName)) {
                fail("unsupported whole-struct assignment (expected make_*, a struct variable, p[i] or *p of the same struct)");
                return {};
            }
            const size_t tmp = nextSlot; nextSlot += cnt;
            StmtFn ld = compileStructLoadInit(rhs, def, tmp);
            if (failed) return {};
            if (!ld) { fail("unsupported whole-struct assignment source"); return {}; }
            for (size_t i = 0; i < cnt; ++i) { const size_t si = tmp + i; comps.push_back([si](TS& ts) { return ts.regs[si]; }); }
            comps[0] = [ld, tmp](TS& ts) { ld(ts); return ts.regs[tmp]; };   // load all, then member 0
        }
        if (failed) return {};
        // Every component is evaluated before any member is stored, so
        // `p[i] = make_float2(p[i].y, p[i].x)` swaps.
        const size_t vt = nextSlot; nextSlot += cnt;
        if (indexed)
            return [baseP, idxE, structSize, offs, mts, comps, cnt, vt](TS& ts) -> Cell {
                for (size_t i = 0; i < cnt; ++i) ts.regs[vt + i] = coerce(comps[i](ts), mts[i]);
                int64_t addr = baseP(ts).asI() + idxE(ts).asI() * structSize;
                for (size_t i = 0; i < cnt; ++i) memStore(addr + offs[i], mts[i], ts.regs[vt + i]);
                return Cell::I(0);
            };
        return [baseP, offs, mts, comps, cnt, vt](TS& ts) -> Cell {
            for (size_t i = 0; i < cnt; ++i) ts.regs[vt + i] = coerce(comps[i](ts), mts[i]);
            int64_t addr = baseP(ts).asI();
            for (size_t i = 0; i < cnt; ++i) memStore(addr + offs[i], mts[i], ts.regs[vt + i]);
            return Cell::I(0);
        };
    }

    ExprFn compileAssign(const Expr& e) {
        const Expr& lhs = *e.args[0];
        const std::string& op = e.str;
        if (op == "=") {                                      // whole-struct store?
            if (ExprFn ss = compileStructStore(lhs, *e.args[1])) return ss;
            if (failed) return {};
        }
        if (lhs.kind == Expr::Ident) {
            if (auto sv = structVars.find(lhs.str); sv != structVars.end()) {   // v = <struct>
                if (op != "=") { fail("compound assignment to a struct"); return {}; }
                const StructDef* def = sv->second.def;
                const size_t db = sv->second.base, cnt = def->members.size();
                // Evaluate the whole value into scratch slots, then copy (so `v = make_T(v.y, v.x)`
                // and `v = p[i]` read every source member before any is overwritten).
                const size_t tmp = nextSlot; nextSlot += cnt;
                const Expr& src = *e.args[1];
                StmtFn fill;
                if (src.kind == Expr::Call && src.str.rfind("make_", 0) == 0) {
                    if (src.args.size() != cnt) { fail("'" + src.str + "' expects " + std::to_string(cnt) + " components"); return {}; }
                    std::vector<ExprFn> comps; std::vector<Type> mt;
                    for (size_t i = 0; i < cnt; ++i) { comps.push_back(compileExpr(*src.args[i])); mt.push_back(def->members[i].type); }
                    if (failed) return {};
                    fill = [tmp, comps, mt, cnt](TS& ts) { for (size_t i = 0; i < cnt; ++i) ts.regs[tmp + i] = coerce(comps[i](ts), mt[i]); };
                } else if (src.kind == Expr::Ident) {
                    auto sit = structVars.find(src.str);
                    if (sit == structVars.end() || sit->second.def != def) { fail("struct copy type mismatch"); return {}; }
                    const size_t sb = sit->second.base;
                    fill = [tmp, sb, cnt](TS& ts) { for (size_t i = 0; i < cnt; ++i) ts.regs[tmp + i] = ts.regs[sb + i]; };
                } else {
                    const Type rt = estimateType(src);
                    if (!(rt.base == Type::Struct && rt.ptr == 0 && rt.structName == def->name)) {
                        fail("unsupported struct assignment (expected make_*, a struct variable, p[i] or *p of the same struct)");
                        return {};
                    }
                    fill = compileStructLoadInit(src, def, tmp);
                    if (failed) return {};
                    if (!fill) { fail("unsupported struct assignment source"); return {}; }
                }
                return [fill, tmp, db, cnt](TS& ts) -> Cell {
                    fill(ts);
                    for (size_t i = 0; i < cnt; ++i) ts.regs[db + i] = ts.regs[tmp + i];
                    return Cell::I(0);
                };
            }
        }
        ExprFn rhs = compileExpr(*e.args[1]);
        if (failed) return {};

        if (lhs.kind == Expr::Ident) {
            auto ss = sharedScalars.find(lhs.str);
            if (ss != sharedScalars.end()) {               // `x = v` / `x op= v` on a shared scalar
                const size_t b = ss->second.base; const Type vt = ss->second.type;
                ExprFn value = rhs;
                if (op != "=") {
                    std::string bop = op.substr(0, op.size() - 1);
                    Type ct = opType(bop, vt, estimateType(*e.args[1]));
                    ExprFn cur = [b](TS& ts) { return ts.shared[b]; };
                    value = makeBinary(cur, rhs, bop, ct);
                }
                return [b, value, vt](TS& ts) -> Cell { ts.shared[b] = coerce(value(ts), vt); return ts.shared[b]; };
            }
            auto it = slot.find(lhs.str);
            if (it == slot.end()) { fail("assignment to undeclared '" + lhs.str + "'"); return {}; }
            size_t s = it->second;
            Type vt = vtype[lhs.str];
            // `x op= rhs` is `x = (x op rhs)` computed at the common type of x and
            // rhs (usual arithmetic conversions), then narrowed back to x's type.
            ExprFn value = rhs;
            if (vt.isPointer() && (op == "+=" || op == "-=")) {   // p ± n steps n elements
                Type pt = vt; pt.ptr -= 1;
                const int64_t stride = strideOf(pt) * (op == "+=" ? 1 : -1);
                value = [s, rhs, stride](TS& ts) { return Cell::I(ts.regs[s].asI() + rhs(ts).asI() * stride); };
            } else if (op != "=") {
                std::string bop = op.substr(0, op.size() - 1);   // "+=" -> "+", "<<=" -> "<<"
                Type ct = opType(bop, vt, estimateType(*e.args[1]));
                ExprFn cur = [s](TS& ts) { return ts.regs[s]; };
                value = makeBinary(cur, rhs, bop, ct);
            }
            return [s, value, vt](TS& ts) -> Cell { ts.regs[s] = coerce(value(ts), vt); return ts.regs[s]; };
        }
        if (lhs.kind == Expr::Index) {
            Type pt = pointee(lhs);
            ExprFn value;
            if (op == "=") value = rhs;
            else {
                std::string bop = op.substr(0, op.size() - 1);
                Type ct = opType(bop, pt, estimateType(*e.args[1]));
                value = makeBinary(compileLoad(lhs), rhs, bop, ct);
            }
            // Evaluate the right-hand side ONCE (it may have side effects: an atomic,
            // `j++`, a call) into a scratch slot; the store and the expression
            // result both read that slot.
            const size_t tmp = nextSlot++;
            StmtFn st = compileStore(lhs, [tmp](TS& ts) { return ts.regs[tmp]; });
            if (failed) return {};
            return [st, value, pt, tmp](TS& ts) -> Cell {
                ts.regs[tmp] = coerce(value(ts), pt);
                st(ts);
                return ts.regs[tmp];
            };
        }
        if (lhs.kind == Expr::Member) {
            // `v.field = …` on a struct value → write the member slot.
            ValMember vm = structValueMember(*lhs.args[0], lhs.str);
            if (failed) return {};
            if (vm.ok) {
                size_t sl = vm.slot; Type mt = vm.type;
                ExprFn value = rhs;
                if (op != "=") {
                    std::string bop = op.substr(0, op.size() - 1);
                    Type ct = opType(bop, mt, estimateType(*e.args[1]));
                    ExprFn cur = [sl](TS& ts) { return ts.regs[sl]; };
                    value = makeBinary(cur, rhs, bop, ct);
                }
                return [sl, mt, value](TS& ts) -> Cell { ts.regs[sl] = coerce(value(ts), mt); return ts.regs[sl]; };
            }
            // `p->field = …` on a struct pointer → store the member at (pointer + offset).
            MemAcc ma = structPtrMember(lhs);
            if (failed) return {};
            if (!ma.ok) { fail("unsupported assignment target (member)"); return {}; }
            ExprFn addr = std::move(ma.addr); Type mt = ma.type;
            ExprFn value = rhs;
            if (op != "=") {
                std::string bop = op.substr(0, op.size() - 1);
                Type ct = opType(bop, mt, estimateType(*e.args[1]));
                ExprFn cur = [addr, mt](TS& ts) { return memLoad(addr(ts).asI(), mt); };
                value = makeBinary(cur, rhs, bop, ct);
            }
            return [addr, mt, value](TS& ts) -> Cell {
                Cell v = coerce(value(ts), mt);
                memStore(addr(ts).asI(), mt, v);
                return v;
            };
        }
        if (lhs.kind == Expr::Unary && lhs.str == "*") {
            // `*p = …` (and compound) — store the pointee value at p's address.
            Type pt = estimateType(*lhs.args[0]);
            if (!pt.isPointer()) { fail("cannot dereference a non-pointer"); return {}; }
            Type pointee = pt; pointee.ptr -= 1;
            ExprFn pv = compileExpr(*lhs.args[0]);
            if (failed) return {};
            ExprFn value = rhs;
            if (op != "=") {
                std::string bop = op.substr(0, op.size() - 1);
                Type ct = opType(bop, pointee, estimateType(*e.args[1]));
                ExprFn cur = [pv, pointee](TS& ts) { return memLoad(pv(ts).asI(), pointee); };
                value = makeBinary(cur, rhs, bop, ct);
            }
            return [pv, pointee, value](TS& ts) -> Cell {
                Cell v = coerce(value(ts), pointee);
                memStore(pv(ts).asI(), pointee, v);
                return v;
            };
        }
        fail("invalid assignment target");
        return {};
    }

    // Build a closure applying `op` to operands `a`,`b` at their common type `ct`
    // — the usual-arithmetic-conversion rule the interpreter follows: coerce both
    // operands to `ct` first (so an int operand of a float op rounds to float),
    // and compute float32 arithmetic in float (single rounding). Shared by
    // compileBinary and compound assignment so both convert identically.
    // The type `a op b` computes at: a shift has its left operand's promoted type,
    // everything else the usual arithmetic conversions.
    static Type opType(const std::string& op, const Type& a, const Type& b) {
        return (op == "<<" || op == ">>") ? promoteT(a, a) : promoteT(a, b);
    }
    static ExprFn makeBinary(ExprFn a, ExprFn b, const std::string& op, const Type& ct) {
        const bool arith = (op == "+" || op == "-" || op == "*" || op == "/");
        if (arith && !ct.isPointer() && ct.base == Type::Float) {
            return [a, b, op](TS& ts) -> Cell {
                float x = static_cast<float>(a(ts).asF()), y = static_cast<float>(b(ts).asF()), r;
                if (op == "+") r = x + y; else if (op == "-") r = x - y;
                else if (op == "*") r = x * y; else r = x / y;
                return Cell::F(static_cast<double>(r));
            };
        }
        if (ct.isPointer()) return [a, b, op](TS& ts) -> Cell { return binop(op, a(ts), b(ts)); };
        // unsigned 64-bit: compares, division and right shift on the unsigned value
        // (the int64 Cell holds the bits; narrower unsigned values are zero-extended
        // and need no special case)
        if (ct.base == Type::Long && ct.isUnsigned &&
            (op == "<" || op == "<=" || op == ">" || op == ">=" || op == "/" || op == "%" || op == ">>"))
            return [a, b, op, ct](TS& ts) -> Cell {
                const Cell x = coerce(a(ts), ct), y = coerce(b(ts), ct);
                if (x.isFloat || y.isFloat) return binop(op, x, y);
                const uint64_t u = (uint64_t)x.i, v = (uint64_t)y.i;
                if (op == "<")  return Cell::I(u < v);
                if (op == "<=") return Cell::I(u <= v);
                if (op == ">")  return Cell::I(u > v);
                if (op == ">=") return Cell::I(u >= v);
                if (op == "/")  return Cell::I(v ? (int64_t)(u / v) : 0);
                if (op == "%")  return Cell::I(v ? (int64_t)(u % v) : 0);
                return Cell::I((int64_t)(u >> (v & 63)));
            };
        return [a, b, op, ct](TS& ts) -> Cell { return binop(op, coerce(a(ts), ct), coerce(b(ts), ct)); };
    }

    // Apply `op` to two already-coerced operands (callers narrow to the common
    // type first). Floating ops run in double here; the caller's float32 path
    // computes those in float, and narrowResult wraps every result to its width.
    static Cell binop(const std::string& op, const Cell& x, const Cell& y) {
        const bool fp = x.isFloat || y.isFloat;
        if (op == "+") return fp ? Cell::F(x.asF() + y.asF()) : Cell::I(x.asI() + y.asI());
        if (op == "-") return fp ? Cell::F(x.asF() - y.asF()) : Cell::I(x.asI() - y.asI());
        if (op == "*") return fp ? Cell::F(x.asF() * y.asF()) : Cell::I(x.asI() * y.asI());
        if (op == "/") return fp ? Cell::F(x.asF() / y.asF()) : Cell::I(y.asI() ? x.asI() / y.asI() : 0);
        if (op == "%") return Cell::I(y.asI() ? x.asI() % y.asI() : 0);
        if (op == "<")  return Cell::I((fp ? x.asF() <  y.asF() : x.asI() <  y.asI()) ? 1 : 0);
        if (op == "<=") return Cell::I((fp ? x.asF() <= y.asF() : x.asI() <= y.asI()) ? 1 : 0);
        if (op == ">")  return Cell::I((fp ? x.asF() >  y.asF() : x.asI() >  y.asI()) ? 1 : 0);
        if (op == ">=") return Cell::I((fp ? x.asF() >= y.asF() : x.asI() >= y.asI()) ? 1 : 0);
        if (op == "==") return Cell::I((fp ? x.asF() == y.asF() : x.asI() == y.asI()) ? 1 : 0);
        if (op == "!=") return Cell::I((fp ? x.asF() != y.asF() : x.asI() != y.asI()) ? 1 : 0);
        if (op == "&&") return Cell::I((x.truthy() && y.truthy()) ? 1 : 0);
        if (op == "||") return Cell::I((x.truthy() || y.truthy()) ? 1 : 0);
        if (op == "&")  return Cell::I(x.asI() & y.asI());
        if (op == "|")  return Cell::I(x.asI() | y.asI());
        if (op == "^")  return Cell::I(x.asI() ^ y.asI());
        if (op == "<<") return Cell::I(x.asI() << y.asI());
        if (op == ">>") return Cell::I(x.asI() >> y.asI());
        return Cell::I(0);
    }

    // atomicAdd(&arr[i], val): read-modify-write returning the old value.
    // Apply an atomic op to a Cell in-place (the local-array / shared path, where the
    // cooperative fiber scheduler already serialises RMWs). Returns the OLD value.
    static Cell atomicApplyCell(const std::string& op, Cell* cell, Cell v, Cell cmp, const Type& pt) {
        const Cell old = *cell;
        const bool u = pt.isUnsigned, w64 = pt.elemBytes() == 8;
        auto lt = [&](int64_t a, int64_t b) {
            if (!u) return (w64 ? a : (int64_t)(int32_t)a) < (w64 ? b : (int64_t)(int32_t)b);
            return (w64 ? (uint64_t)a : (uint32_t)a) < (w64 ? (uint64_t)b : (uint32_t)b);
        };
        Cell nv;
        if (op == "add")       nv = binop("+", old, v);
        else if (op == "sub")  nv = binop("-", old, v);
        else if (op == "and")  nv = binop("&", old, v);
        else if (op == "or")   nv = binop("|", old, v);
        else if (op == "xor")  nv = binop("^", old, v);
        else if (op == "exch") nv = v;
        else if (op == "min")  nv = lt(old.asI(), v.asI()) ? old : v;
        else if (op == "max")  nv = lt(v.asI(), old.asI()) ? old : v;
        else /* cas */         nv = (old.asI() == cmp.asI()) ? v : old;
        *cell = coerce(nv, pt);
        return old;
    }

    ExprFn compileAtomicAdd(const Expr& e) { return compileAtomic(e, "add"); }

    // atomic<Op>(&array[index], value [, value2 for CAS]) — returns the OLD value.
    // Ops: add/sub/exch/and/or/xor/min/max/cas. Integer for and/or/xor/min/max/cas;
    // add/sub/exch also allow float. Mirrors the interpreter (same atomic_rmw.h prims).
    ExprFn compileAtomic(const Expr& e, const std::string& op) {
        const bool isCas = (op == "cas");
        if (e.args.size() != (isCas ? 3u : 2u)) { fail("atomic" + op + ": wrong argument count"); return {}; }
        const Expr& a0 = *e.args[0];
        ExprFn cmp = isCas ? compileExpr(*e.args[1]) : ExprFn();
        ExprFn val = compileExpr(isCas ? *e.args[2] : *e.args[1]);
        if (failed) return {};
        // atomic<Op>(&sharedScalar, v): the block-wide cell (fibers serialise RMWs).
        if (a0.kind == Expr::Unary && a0.str == "&" && !a0.args.empty() &&
            a0.args[0]->kind == Expr::Ident) {
            auto ss = sharedScalars.find(a0.args[0]->str);
            if (ss == sharedScalars.end()) {
                fail("atomic" + op + ": '&" + a0.args[0]->str + "' is not a __shared__ variable or global address");
                return {};
            }
            const size_t base = ss->second.base; const Type pt = ss->second.type;
            return [base, val, cmp, pt, op, isCas](TS& ts) -> Cell {
                Cell cv = isCas ? cmp(ts) : Cell::I(0);
                return atomicApplyCell(op, &ts.shared[base], val(ts), cv, pt);
            };
        }
        // atomic<Op>(ptr, v) / atomic<Op>(p + i, v): any global pointer expression.
        const bool isAddrOfIndex = a0.kind == Expr::Unary && a0.str == "&" && !a0.args.empty() &&
                                   a0.args[0]->kind == Expr::Index;
        if (!isAddrOfIndex) {
            const Type ptrT = estimateType(a0);
            if (!ptrT.isPointer()) { fail("atomic" + op + " needs a pointer or &array[index] target"); return {}; }
            ExprFn ptr = compileExpr(a0);
            if (failed) return {};
            Type pt = ptrT; pt.ptr -= 1;
            return globalAtomic(op, isCas, [ptr](TS& ts) { return ptr(ts).asI(); }, pt, val, cmp);
        }
        const Expr& index = *a0.args[0];
        ExprFn flat;
        if (const LocalArr* la = localArrayAccess(index, flat)) {  // atomic on a per-thread/shared slot
            size_t base = la->base; int sz = la->size; Type pt = la->elem; bool sh = la->isShared; bool dyn = la->isDyn;
            return [base, flat, val, cmp, sz, pt, sh, dyn, op, isCas](TS& ts) -> Cell {
                int64_t i = flat(ts).asI();
                const int64_t lim = dyn ? ts.dynCount : sz;
                if (i < 0 || i >= lim) return Cell::I(0);
                Cell* store = dyn ? ts.dynShared : sh ? ts.shared : ts.regs.data();
                Cell cv = isCas ? cmp(ts) : Cell::I(0);
                return atomicApplyCell(op, &store[base + (size_t)i], val(ts), cv, pt);
            };
        }
        ExprFn base = compileExpr(*index.args[0]);
        ExprFn idx  = compileExpr(*index.args[1]);
        if (failed) return {};
        Type pt = pointee(index);
        const int64_t stride = pt.isPointer() ? 8 : pt.elemBytes();
        return globalAtomic(op, isCas,
                            [base, idx, stride](TS& ts) { return base(ts).asI() + idx(ts).asI() * stride; },
                            pt, val, cmp);
    }

    // A real lock-free RMW on global memory at the address `addrOf` yields
    // (correct under CTAs running on parallel host threads). Returns the OLD value.
    ExprFn globalAtomic(const std::string& op, bool isCas, std::function<int64_t(TS&)> addrOf,
                        const Type& pt, ExprFn val, ExprFn cmp) {
        int bytes = pt.isPointer() ? 8 : pt.elemBytes();
        bool fp = pt.isFloating();
        if (fp && !(op == "add" || op == "sub" || op == "exch")) { fail("atomic" + op + " is integer-only"); return {}; }
        if (bytes != 4 && bytes != 8) { fail("atomic" + op + " needs a 32- or 64-bit element"); return {}; }
        const bool uns = pt.isUnsigned;
        const Type ptCopy = pt;
        return [addrOf, val, cmp, bytes, fp, uns, op, isCas, ptCopy](TS& ts) -> Cell {
            const int64_t raw = addrOf(ts);
            if (isCellAddress(raw)) {   // a pointer into shared/local cells (RMWs serialise per block)
                Cell cv = isCas ? cmp(ts) : Cell::I(0);
                return atomicApplyCell(op, cellAt(raw, bytes), val(ts), cv, ptCopy);
            }
            void* addr = reinterpret_cast<void*>(raw);
            // Sign/zero-extend a raw old-value back into an int64 Cell per the type.
            auto ret = [&](uint64_t o) -> Cell {
                if (bytes == 8) return Cell::I((int64_t)o);
                return Cell::I(uns ? (int64_t)(uint32_t)o : (int64_t)(int32_t)o);
            };
            if (fp) {
                double d = val(ts).asF();
                if (op == "add") return Cell::F(atomicAddFloat(addr, bytes, d));
                if (op == "sub") return Cell::F(atomicAddFloat(addr, bytes, -d));
                // exch: reinterpret bits through the integer exchange.
                if (bytes == 8) { uint64_t b; double dd = d; std::memcpy(&b, &dd, 8); uint64_t o = common::atomicExchU64(addr, b); double r; std::memcpy(&r, &o, 8); return Cell::F(r); }
                float f = (float)d; uint32_t b; std::memcpy(&b, &f, 4); uint32_t o = common::atomicExchU32(addr, b); float r; std::memcpy(&r, &o, 4); return Cell::F((double)r);
            }
            int64_t vi = val(ts).asI();
            if (op == "add") return Cell::I(atomicAddInt(addr, bytes, vi));
            if (op == "sub") return Cell::I(atomicAddInt(addr, bytes, -vi));
            if (bytes == 8) {
                uint64_t x = (uint64_t)vi, o;
                if (op == "exch") o = common::atomicExchU64(addr, x);
                else if (op == "and") o = common::atomicAndU64(addr, x);
                else if (op == "or")  o = common::atomicOrU64(addr, x);
                else if (op == "xor") o = common::atomicXorU64(addr, x);
                else if (op == "min") o = uns ? common::atomicMinU64(addr, x) : (uint64_t)common::atomicMinS64(addr, (int64_t)x);
                else if (op == "max") o = uns ? common::atomicMaxU64(addr, x) : (uint64_t)common::atomicMaxS64(addr, (int64_t)x);
                else /* cas */        o = common::atomicCasU64(addr, (uint64_t)cmp(ts).asI(), x);
                return ret(o);
            }
            uint32_t x = (uint32_t)vi, o;
            if (op == "exch") o = common::atomicExchU32(addr, x);
            else if (op == "and") o = common::atomicAndU32(addr, x);
            else if (op == "or")  o = common::atomicOrU32(addr, x);
            else if (op == "xor") o = common::atomicXorU32(addr, x);
            else if (op == "min") o = uns ? common::atomicMinU32(addr, x) : (uint32_t)common::atomicMinS32(addr, (int32_t)x);
            else if (op == "max") o = uns ? common::atomicMaxU32(addr, x) : (uint32_t)common::atomicMaxS32(addr, (int32_t)x);
            else /* cas */        o = common::atomicCasU32(addr, (uint32_t)cmp(ts).asI(), x);
            return ret(o);
        };
    }

    // Collect the names of __device__ helpers called (transitively at this level)
    // anywhere in an expression / statement subtree.
    void collectCalleesExpr(const Expr* e, std::set<std::string>& out) {
        if (!e) return;
        if (e->kind == Expr::Call && deviceFns.count(e->str)) out.insert(e->str);
        for (auto& a : e->args) collectCalleesExpr(a.get(), out);
    }
    void collectCalleesStmt(const Stmt* s, std::set<std::string>& out) {
        if (!s) return;
        collectCalleesExpr(s->expr.get(), out);        // VarDecl init / ExprStmt / Return / If&While cond / Switch value
        collectCalleesExpr(s->forCond.get(), out);
        collectCalleesExpr(s->forIncr.get(), out);
        if (s->forInit) collectCalleesStmt(s->forInit.get(), out);
        for (auto& st : s->body) collectCalleesStmt(st.get(), out);
        for (auto& st : s->elseBody) collectCalleesStmt(st.get(), out);
    }

    // Mark every __device__ fn that can transitively reach itself (direct or mutual
    // recursion). Those are compiled as call frames instead of inlined.
    void computeRecursiveFns() {
        std::unordered_map<std::string, std::set<std::string>> adj;
        for (auto& kv : deviceFns) {
            std::set<std::string> callees;
            for (auto& s : kv.second->body) collectCalleesStmt(s.get(), callees);
            adj[kv.first] = std::move(callees);
        }
        for (auto& kv : adj) {
            std::set<std::string> seen;
            std::vector<std::string> stack(kv.second.begin(), kv.second.end());
            while (!stack.empty()) {
                std::string n = stack.back(); stack.pop_back();
                if (n == kv.first) { recursiveFns_.insert(kv.first); break; }
                if (!seen.insert(n).second) continue;
                auto it = adj.find(n);
                if (it != adj.end()) for (auto& c : it->second) stack.push_back(c);
            }
        }
    }

    // Compile a recursive __device__ fn ONCE into a shared body over a fixed slot
    // frame. Inserted into recFns_ before its body compiles, so self-calls resolve to
    // the same (forward-referenced) body pointer.
    std::shared_ptr<RecFn> compileRecursiveDeviceFn(const Kernel& fn) {
        auto found = recFns_.find(fn.name);
        if (found != recFns_.end()) return found->second;      // forward reference
        auto rf = std::make_shared<RecFn>();
        rf->body = std::make_shared<StmtFn>();
        rf->rt = fn.returnType;
        recFns_[fn.name] = rf;                                  // register before compiling the body

        auto savedSlot = std::move(slot);     slot.clear();
        auto savedVtype = std::move(vtype);   vtype.clear();
        auto savedArrays = std::move(arrays); arrays.clear();
        auto savedStructs = std::move(structVars); structVars.clear();

        rf->frameLo = nextSlot;
        for (auto& p : fn.params) { rf->pslots.push_back(declare(p.name, p.type)); rf->ptypes.push_back(p.type); }
        const size_t lb0 = localBytesNext;
        for (auto& s : fn.body) { scan(*s); if (failed) break; }
        // the frame saved around each recursive call is slots only
        if (localBytesNext != lb0) fail("an array of structs in recursive __device__ function '" + fn.name + "' is not supported");
        rf->retSlot = nextSlot++;
        rf->frameHi = nextSlot;
        StmtFn body;
        if (!failed) {
            retCtx.push_back({rf->retSlot, rf->rt});
            {   // a callee's break/continue cannot reach the caller's loops
                const int sl = loopDepth, ss = switchDepth;
                loopDepth = switchDepth = 0;
                body = compileBody(fn.body);
                loopDepth = sl; switchDepth = ss;
            }
            retCtx.pop_back();
        }
        slot = std::move(savedSlot);
        vtype = std::move(savedVtype);
        arrays = std::move(savedArrays);
        structVars = std::move(savedStructs);
        if (!failed) *rf->body = std::move(body);
        return rf;
    }

    // A call to a recursive __device__ fn: save the callee frame, bind args, run the
    // shared body, read the return slot, restore the frame. Nested (recursive) calls
    // nest naturally on the native C++ stack via `saved`.
    ExprFn recursiveDeviceCall(const Kernel& fn, const Expr& call) {
        if (call.args.size() != fn.params.size()) { fail("wrong argument count for '" + fn.name + "'"); return {}; }
        std::vector<ExprFn> args;
        for (auto& a : call.args) { args.push_back(compileExpr(*a)); if (failed) return {}; }
        auto rf = compileRecursiveDeviceFn(fn);
        if (failed) return {};
        const bool isVoid = (rf->rt.base == Type::Void);
        const Cell zero = rf->rt.isFloating() ? Cell::F(0.0) : Cell::I(0);
        auto pslots = rf->pslots; auto ptypes = rf->ptypes;
        const size_t frameLo = rf->frameLo, frameHi = rf->frameHi, retSlot = rf->retSlot;
        // Non-owning pointer to the (heap-stable) body — the CompiledKernel owns the
        // RecFn bodies (impl->recBodies_), so capturing the shared_ptr here would make
        // the body reference itself through self-calls (a cycle → leak).
        StmtFn* bodyRaw = rf->body.get();
        return [args, pslots, ptypes, frameLo, frameHi, retSlot, isVoid, zero, bodyRaw](TS& ts) -> Cell {
            std::vector<Cell> av; av.reserve(args.size());
            for (auto& a : args) av.push_back(a(ts));                                  // eval args in the current frame
            std::vector<Cell> saved(ts.regs.begin() + frameLo, ts.regs.begin() + frameHi);   // save callee frame
            for (size_t i = 0; i < pslots.size(); ++i) ts.regs[pslots[i]] = coerce(av[i], ptypes[i]);
            ts.regs[retSlot] = zero;
            const bool savedRet = ts.returned; ts.returned = false;
            if (bodyRaw && *bodyRaw) (*bodyRaw)(ts);
            ts.returned = savedRet;
            Cell r = isVoid ? Cell::I(0) : ts.regs[retSlot];
            std::copy(saved.begin(), saved.end(), ts.regs.begin() + frameLo);          // restore
            return r;
        };
    }

    // Inline a call to a __device__ helper: bind arg closures to fresh param slots,
    // compile the body in a fresh name scope (disjoint slot range) with a return
    // context, then run it with ts.returned save/restored so the callee's `return`
    // unwinds only its own body — not the caller's control flow. Non-recursive.
    ExprFn inlineDeviceCall(const Kernel& fn, const Expr& call) {
        if (inlining.count(fn.name)) { fail("recursive __device__ function '" + fn.name + "' unsupported on the compiled tier"); return {}; }
        if (inlining.size() > 64) { fail("__device__ inline depth exceeded (recursion?)"); return {}; }
        if (call.args.size() != fn.params.size()) { fail("wrong argument count for '" + fn.name + "'"); return {}; }

        // Args are compiled in the CALLER's scope.
        std::vector<ExprFn> args;
        for (auto& a : call.args) { args.push_back(compileExpr(*a)); if (failed) return {}; }
        std::vector<Type> ptypes; for (auto& p : fn.params) ptypes.push_back(p.type);

        // Fresh name scope for the callee's params + locals (their slots are a fresh,
        // disjoint range in the same per-thread register file).
        auto savedSlot = std::move(slot);     slot.clear();
        auto savedVtype = std::move(vtype);   vtype.clear();
        auto savedArrays = std::move(arrays); arrays.clear();

        std::vector<size_t> pslots;
        for (auto& p : fn.params) pslots.push_back(declare(p.name, p.type));
        for (auto& s : fn.body) { scan(*s); if (failed) break; }   // reserve callee local/array slots; rejects __shared__/barriers

        const size_t retSlot = nextSlot++;
        const Type rt = fn.returnType;
        StmtFn bodyFn;
        if (!failed) {
            retCtx.push_back({retSlot, rt});
            inlining[fn.name] = 1;
            {   // a callee's break/continue cannot reach the caller's loops
                const int sl = loopDepth, ss = switchDepth;
                loopDepth = switchDepth = 0;
                bodyFn = compileBody(fn.body);
                loopDepth = sl; switchDepth = ss;
            }
            inlining.erase(fn.name);
            retCtx.pop_back();
        }

        // Restore the caller's scope.
        slot = std::move(savedSlot);
        vtype = std::move(savedVtype);
        arrays = std::move(savedArrays);
        if (failed) return {};

        const bool isVoid = (rt.base == Type::Void);
        const Cell zero = rt.isFloating() ? Cell::F(0.0) : Cell::I(0);
        return [args, pslots, ptypes, bodyFn, retSlot, rt, isVoid, zero](TS& ts) -> Cell {
            std::vector<Cell> av; av.reserve(args.size());
            for (auto& a : args) av.push_back(a(ts));
            for (size_t i = 0; i < pslots.size(); ++i) ts.regs[pslots[i]] = coerce(av[i], ptypes[i]);
            ts.regs[retSlot] = zero;                     // defined value if the body falls through
            const bool saved = ts.returned; ts.returned = false;
            if (bodyFn) bodyFn(ts);
            ts.returned = saved;
            return isVoid ? Cell::I(0) : ts.regs[retSlot];
        };
    }

    // Device printf: evaluate each argument with its static C type (promoted as C
    // variadics promote it) and hand the set to the shared formatter, which writes
    // the whole call to stdout as one unit. Returns the argument count, as CUDA does.
    ExprFn compilePrintf(const Expr& e) {
        if (e.args.empty() || e.args[0]->kind != Expr::StrLit) {
            fail("printf needs a string-literal format as its first argument"); return {};
        }
        using ::vgre::common::PrintfArg;
        const std::string fmt = e.args[0]->str;
        std::vector<ExprFn> vals;
        std::vector<int> kinds;   // 0 s32, 1 u32, 2 s64, 3 u64, 4 f64, 5 ptr
        auto literals = std::make_shared<std::vector<std::string>>();   // %s literals, kernel lifetime
        for (size_t i = 1; i < e.args.size(); ++i) {
            if (e.args[i]->kind == Expr::StrLit) {               // printf("%s", "literal")
                literals->push_back(e.args[i]->str);
                const size_t li = literals->size() - 1;
                vals.push_back([literals, li](TS&) -> Cell {
                    return Cell::I((int64_t)(uintptr_t)(*literals)[li].c_str());
                });
                kinds.push_back(5);
                continue;
            }
            const Type t = estimateType(*e.args[i]);
            int k;
            if (t.isPointer()) k = 5;
            else if (t.base == Type::Struct) { fail("printf cannot format a struct argument"); return {}; }
            else if (t.isFloating() || t.base == Type::Half) k = 4;
            else if (t.base == Type::Long) k = t.isUnsigned ? 3 : 2;
            else k = (t.base == Type::Int && t.isUnsigned) ? 1 : 0;
            vals.push_back(compileExpr(*e.args[i]));
            if (failed) return {};
            kinds.push_back(k);
        }
        const int64_t nargs = (int64_t)vals.size();
        return [fmt, vals, kinds, nargs](TS& ts) -> Cell {
            std::vector<PrintfArg> av;
            av.reserve(vals.size());
            for (size_t i = 0; i < vals.size(); ++i) {
                const Cell c = vals[i](ts);
                const int64_t iv = c.isFloat ? (int64_t)c.f : c.i;
                switch (kinds[i]) {
                    case 0: av.push_back(PrintfArg::i32((int32_t)iv)); break;
                    case 1: av.push_back(PrintfArg::u32((uint32_t)iv)); break;
                    case 2: av.push_back(PrintfArg::i64(iv)); break;
                    case 3: av.push_back(PrintfArg::u64((uint64_t)iv)); break;
                    case 4: av.push_back(PrintfArg::f64(c.isFloat ? c.f : (double)c.i)); break;
                    default: av.push_back(PrintfArg::ptr((uint64_t)c.i)); break;
                }
            }
            ::vgre::common::devicePrintf(fmt, av.data(), av.size());
            return Cell::I(nargs);
        };
    }

    static bool isHalfResultIntrinsic(const std::string& fn) {
        static const std::set<std::string> k = {
            "__float2half", "__float2half_rn", "__hadd", "__hsub", "__hmul", "__hdiv", "__hmax",
            "__hmin", "__hfma", "__hneg", "hsqrt", "hrsqrt", "hrcp", "__habs", "hceil", "hfloor",
            "htrunc", "hrint", "hexp", "hexp2", "hexp10", "hlog", "hlog2", "hlog10", "hsin", "hcos"};
        return k.count(fn) != 0;
    }

    // __half intrinsics, bit-exact with the interpreter: each promotes its
    // operands to float, computes exactly what the PTX the codegen emits computes
    // (the f32 result rounded from the double evaluation), then narrows to fp16.
    ExprFn compileHalfIntrinsic(const Expr& e) {
        const std::string& fn = e.str;
        const size_t n = e.args.size();
        std::vector<ExprFn> a;
        for (const auto& arg : e.args) { a.push_back(compileExpr(*arg)); if (failed) return {}; }
        auto f32 = [](double v) { return (double)(float)v; };
        auto H = [](double v) { return Cell::F(roundHalf((double)(float)v)); };
        if (fn == "__float2half" || fn == "__float2half_rn") {
            if (n != 1) { fail(fn + " expects one argument"); return {}; }
            return [a, H](TS& ts) { return H(a[0](ts).asF()); };
        }
        if (fn == "__half2float") {
            if (n != 1) { fail(fn + " expects one argument"); return {}; }
            return [a, f32](TS& ts) { return Cell::F(f32(a[0](ts).asF())); };
        }
        if (n == 2 && (fn == "__hadd" || fn == "__hsub" || fn == "__hmul" || fn == "__hdiv" ||
                       fn == "__hmax" || fn == "__hmin")) {
            const char op = fn == "__hadd" ? '+' : fn == "__hsub" ? '-' : fn == "__hmul" ? '*'
                          : fn == "__hdiv" ? '/' : fn == "__hmax" ? 'M' : 'm';
            return [a, op, f32, H](TS& ts) {
                const double x = f32(a[0](ts).asF()), y = f32(a[1](ts).asF());
                const double r = op == '+' ? x + y : op == '-' ? x - y : op == '*' ? x * y
                               : op == '/' ? x / y : op == 'M' ? std::fmax(x, y) : std::fmin(x, y);
                return H(r);
            };
        }
        if (n == 2 && (fn == "__heq" || fn == "__hne" || fn == "__hlt" || fn == "__hle" ||
                       fn == "__hgt" || fn == "__hge")) {
            const std::string c = fn.substr(3);
            return [a, c, f32](TS& ts) {
                const double x = f32(a[0](ts).asF()), y = f32(a[1](ts).asF());
                const bool r = c == "eq" ? x == y : c == "ne" ? x != y : c == "lt" ? x < y
                             : c == "le" ? x <= y : c == "gt" ? x > y : x >= y;
                return Cell::I(r ? 1 : 0);
            };
        }
        if (n == 3 && fn == "__hfma")
            return [a, H](TS& ts) {
                return H((double)std::fmaf((float)a[0](ts).asF(), (float)a[1](ts).asF(),
                                           (float)a[2](ts).asF()));
            };
        if (n == 1 && fn == "__hneg") return [a, H](TS& ts) { return H(-a[0](ts).asF()); };
        if (n == 1) {
            const double kLog2e = (double)(float)1.4426950408889634, kLog210 = (double)(float)3.3219280948873623;
            const double kLn2 = (double)(float)0.6931471805599453, kLg2 = (double)(float)0.3010299956639812;
            std::function<double(double)> g;
            if (fn == "hsqrt")       g = [](double x) { return std::sqrt(x); };
            else if (fn == "hrsqrt") g = [](double x) { return 1.0 / std::sqrt(x); };
            else if (fn == "hrcp")   g = [](double x) { return 1.0 / x; };
            else if (fn == "__habs") g = [](double x) { return std::fabs(x); };
            else if (fn == "hceil")  g = [](double x) { return std::ceil(x); };
            else if (fn == "hfloor") g = [](double x) { return std::floor(x); };
            else if (fn == "htrunc") g = [](double x) { return std::trunc(x); };
            else if (fn == "hrint")  g = [](double x) { return std::nearbyint(x); };
            else if (fn == "hexp2")  g = [](double x) { return std::exp2(x); };
            else if (fn == "hlog2")  g = [](double x) { return std::log2(x); };
            else if (fn == "hsin")   g = [](double x) { return std::sin(x); };
            else if (fn == "hcos")   g = [](double x) { return std::cos(x); };
            else if (fn == "hexp" || fn == "hexp10") {
                const double k = fn == "hexp" ? kLog2e : kLog210;
                g = [k](double x) { return std::exp2((double)(float)(x * k)); };
            } else if (fn == "hlog" || fn == "hlog10") {
                const double k = fn == "hlog" ? kLn2 : kLg2;
                g = [k](double x) { return (double)(float)std::log2(x) * k; };
            }
            if (g) return [a, g, f32, H](TS& ts) { return H(g(f32(a[0](ts).asF()))); };
        }
        fail("unsupported use of '" + fn + "'");
        return {};
    }

    // How __match_*_sync compares a value of type `t` (see matchKey).
    static int matchKind(const Type& t) {
        if (t.isPointer()) return 1;
        if (t.base == Type::Double) return 3;
        if (t.isFloating()) return 2;
        return t.base == Type::Long ? 1 : 0;
    }

    ExprFn compileCall(const Expr& e) {
        const std::string& fn = e.str;
        if (fn == "printf") return compilePrintf(e);
        if (isHalfResultIntrinsic(fn) || fn == "__half2float" || fn == "__heq" || fn == "__hne" ||
            fn == "__hlt" || fn == "__hle" || fn == "__hgt" || fn == "__hge")
            return compileHalfIntrinsic(e);
        if (fn == "__syncthreads") return [](TS& ts) -> Cell { coopBarrier(ts); return Cell::I(0); };
        // Warp shuffle: __shfl[_up|_down|_xor]_sync(mask, var, laneArg[, width]).
        if ((fn == "__shfl_sync" || fn == "__shfl_up_sync" || fn == "__shfl_down_sync" || fn == "__shfl_xor_sync") &&
            (e.args.size() == 3 || e.args.size() == 4)) {
            int mode = fn == "__shfl_sync" ? 0 : fn == "__shfl_up_sync" ? 1 : fn == "__shfl_down_sync" ? 2 : 3;
            ExprFn maskE = compileExpr(*e.args[0]);
            ExprFn var = compileExpr(*e.args[1]);
            ExprFn laneArg = compileExpr(*e.args[2]);
            ExprFn widthE = e.args.size() == 4 ? compileExpr(*e.args[3]) : ExprFn{};
            if (failed) return {};
            return [maskE, var, laneArg, widthE, mode](TS& ts) -> Cell {
                const uint32_t m = (uint32_t)maskE(ts).asI();
                Cell v = var(ts);
                int la = static_cast<int>(laneArg(ts).asI());
                int w = widthE ? static_cast<int>(widthE(ts).asI()) : 32;
                return coopShuffle(ts, v, mode, la, w, m);
            };
        }
        if (fn == "__syncwarp") {
            ExprFn maskE = e.args.empty() ? ExprFn{} : compileExpr(*e.args[0]);
            if (failed) return {};
            return [maskE](TS& ts) -> Cell { coopSyncwarp(ts, maskE ? (uint32_t)maskE(ts).asI() : 0xffffffffu); return Cell::I(0); };
        }
        if (fn == "__activemask" && e.args.empty()) return [](TS& ts) -> Cell { return coopActivemask(ts); };
        // Block vote: __syncthreads_count / __syncthreads_and / __syncthreads_or(pred).
        if ((fn == "__syncthreads_count" || fn == "__syncthreads_and" || fn == "__syncthreads_or") && e.args.size() == 1) {
            int op = fn == "__syncthreads_count" ? 0 : fn == "__syncthreads_or" ? 1 : 2;
            ExprFn pred = compileExpr(*e.args[0]);
            if (failed) return {};
            return [pred, op](TS& ts) -> Cell { return coopBlockVote(ts, pred(ts).truthy(), op); };
        }
        // Warp vote: __ballot_sync / __any_sync / __all_sync(mask, pred).
        if ((fn == "__ballot_sync" || fn == "__any_sync" || fn == "__all_sync") && e.args.size() == 2) {
            int op = fn == "__ballot_sync" ? 0 : fn == "__any_sync" ? 1 : 2;
            ExprFn mask = compileExpr(*e.args[0]);
            ExprFn pred = compileExpr(*e.args[1]);
            if (failed) return {};
            return [mask, pred, op](TS& ts) -> Cell {
                return coopVote(ts, pred(ts).truthy(), (uint32_t)mask(ts).asI(), op);
            };
        }
        // Warp reduce: __reduce_<op>_sync(mask, value).
        if ((fn == "__reduce_add_sync" || fn == "__reduce_min_sync" || fn == "__reduce_max_sync" ||
             fn == "__reduce_and_sync" || fn == "__reduce_or_sync" || fn == "__reduce_xor_sync") && e.args.size() == 2) {
            int op = fn == "__reduce_add_sync" ? 0 : fn == "__reduce_min_sync" ? 1 : fn == "__reduce_max_sync" ? 2
                   : fn == "__reduce_and_sync" ? 3 : fn == "__reduce_or_sync" ? 4 : 5;
            const bool sgn = !estimateType(*e.args[1]).isUnsigned;
            ExprFn mask = compileExpr(*e.args[0]);
            ExprFn val = compileExpr(*e.args[1]);
            if (failed) return {};
            return [mask, val, op, sgn](TS& ts) -> Cell {
                return coopReduce(ts, val(ts), (uint32_t)mask(ts).asI(), op, sgn);
            };
        }
        // Warp match: __match_any_sync(mask, value) → mask of same-valued lanes;
        // __match_all_sync(mask, value, &pred) → the participant mask if every lane
        // agrees (and *pred=1), else 0 (and *pred=0). See coopMatch.
        if (fn == "__match_any_sync" && e.args.size() == 2) {
            ExprFn mask = compileExpr(*e.args[0]);
            ExprFn val  = compileExpr(*e.args[1]);
            if (failed) return {};
            const int kind = matchKind(estimateType(*e.args[1]));
            return [mask, val, kind](TS& ts) -> Cell {
                return coopMatch(ts, val(ts), (uint32_t)mask(ts).asI(), false, nullptr, kind);
            };
        }
        if (fn == "__match_all_sync" && e.args.size() == 3) {
            const Expr& pe = *e.args[2];   // int* pred: &localInt (natural) or &global[i]
            if (pe.kind != Expr::Unary || pe.str != "&" || pe.args.empty()) {
                fail("__match_all_sync expects &pred as its third argument"); return {};
            }
            ExprFn mask = compileExpr(*e.args[0]);
            ExprFn val  = compileExpr(*e.args[1]);
            if (failed) return {};
            const int kind = matchKind(estimateType(*e.args[1]));
            if (pe.args[0]->kind == Expr::Ident) {                 // &pred — a local int slot
                auto sit = slot.find(pe.args[0]->str);
                if (sit == slot.end()) { fail("__match_all_sync: unknown predicate variable '" + pe.args[0]->str + "'"); return {}; }
                size_t pslot = sit->second;
                return [mask, val, pslot, kind](TS& ts) -> Cell {
                    int pr = 0;
                    Cell r = coopMatch(ts, val(ts), (uint32_t)mask(ts).asI(), true, &pr, kind);
                    ts.regs[pslot] = Cell::I(pr);
                    return r;
                };
            }
            if (pe.args[0]->kind == Expr::Index) {                 // &out[i] — a global int address
                const Expr& index = *pe.args[0];
                ExprFn pbase = compileExpr(*index.args[0]);
                ExprFn pidx  = compileExpr(*index.args[1]);
                if (failed) return {};
                Type ppt = pointee(index); int pbytes = ppt.isPointer() ? 8 : ppt.elemBytes();
                return [mask, val, pbase, pidx, ppt, pbytes, kind](TS& ts) -> Cell {
                    int pr = 0;
                    Cell r = coopMatch(ts, val(ts), (uint32_t)mask(ts).asI(), true, &pr, kind);
                    memStore(pbase(ts).asI() + pidx(ts).asI() * pbytes, ppt, Cell::I(pr));
                    return r;
                };
            }
            fail("__match_all_sync: &pred must be &localInt or &global[i]"); return {};
        }
        // Texture / surface fetches — dispatch to the shared TextureManager (the same
        // sampler the LLVM tier uses). Handles are opaque uint64 ids passed as params.
        // The `<T>` template spelling (tex2D<float>) leaves targs behind; ignored (the
        // scalar-float path). tex1Dfetch/surf coords are int; tex1D/2D/3D coords float.
        {
            using TM = ::vgre::core::TextureManager;
            if (fn == "tex1D" && e.args.size() == 2) {
                ExprFn h = compileExpr(*e.args[0]); ExprFn x = compileExpr(*e.args[1]); if (failed) return {};
                return [h, x](TS& ts) -> Cell { return Cell::F(TM::instance().tex1D((uint64_t)h(ts).asI(), (float)x(ts).asF())); };
            }
            if (fn == "tex1Dfetch" && e.args.size() == 2) {
                ExprFn h = compileExpr(*e.args[0]); ExprFn x = compileExpr(*e.args[1]); if (failed) return {};
                return [h, x](TS& ts) -> Cell { return Cell::F(TM::instance().tex1Dfetch((uint64_t)h(ts).asI(), (int)x(ts).asI())); };
            }
            if (fn == "tex2D" && e.args.size() == 3) {
                ExprFn h = compileExpr(*e.args[0]); ExprFn x = compileExpr(*e.args[1]); ExprFn y = compileExpr(*e.args[2]); if (failed) return {};
                return [h, x, y](TS& ts) -> Cell { return Cell::F(TM::instance().tex2D((uint64_t)h(ts).asI(), (float)x(ts).asF(), (float)y(ts).asF())); };
            }
            if (fn == "tex3D" && e.args.size() == 4) {
                ExprFn h = compileExpr(*e.args[0]); ExprFn x = compileExpr(*e.args[1]);
                ExprFn y = compileExpr(*e.args[2]); ExprFn z = compileExpr(*e.args[3]); if (failed) return {};
                return [h, x, y, z](TS& ts) -> Cell { return Cell::F(TM::instance().tex3D((uint64_t)h(ts).asI(), (float)x(ts).asF(), (float)y(ts).asF(), (float)z(ts).asF())); };
            }
            if (fn == "tex2DLod" && e.args.size() == 4) {     // explicit-LOD 2D fetch
                ExprFn h = compileExpr(*e.args[0]); ExprFn x = compileExpr(*e.args[1]);
                ExprFn y = compileExpr(*e.args[2]); ExprFn lod = compileExpr(*e.args[3]); if (failed) return {};
                return [h, x, y, lod](TS& ts) -> Cell { return Cell::F(TM::instance().tex2DLod((uint64_t)h(ts).asI(), (float)x(ts).asF(), (float)y(ts).asF(), (float)lod(ts).asF())); };
            }
            if (fn == "tex2DLayered" && e.args.size() == 4) {  // layered (array) 2D fetch
                ExprFn h = compileExpr(*e.args[0]); ExprFn x = compileExpr(*e.args[1]);
                ExprFn y = compileExpr(*e.args[2]); ExprFn ly = compileExpr(*e.args[3]); if (failed) return {};
                return [h, x, y, ly](TS& ts) -> Cell { return Cell::F(TM::instance().tex2DLayered((uint64_t)h(ts).asI(), (float)x(ts).asF(), (float)y(ts).asF(), (int)ly(ts).asI())); };
            }
            if (fn == "tex1DLayered" && e.args.size() == 3) {  // layered (array) 1D fetch
                ExprFn h = compileExpr(*e.args[0]); ExprFn x = compileExpr(*e.args[1]); ExprFn ly = compileExpr(*e.args[2]); if (failed) return {};
                return [h, x, ly](TS& ts) -> Cell { return Cell::F(TM::instance().tex1DLayered((uint64_t)h(ts).asI(), (float)x(ts).asF(), (int)ly(ts).asI())); };
            }
            if (fn == "tex2DLayeredLod" && e.args.size() == 5) {  // layered + explicit-LOD fetch
                ExprFn h = compileExpr(*e.args[0]); ExprFn x = compileExpr(*e.args[1]); ExprFn y = compileExpr(*e.args[2]);
                ExprFn ly = compileExpr(*e.args[3]); ExprFn lod = compileExpr(*e.args[4]); if (failed) return {};
                return [h, x, y, ly, lod](TS& ts) -> Cell { return Cell::F(TM::instance().tex2DLayeredLod((uint64_t)h(ts).asI(), (float)x(ts).asF(), (float)y(ts).asF(), (int)ly(ts).asI(), (float)lod(ts).asF())); };
            }
            if (fn == "texCubemap" && e.args.size() == 4) {    // cubemap direction fetch
                ExprFn h = compileExpr(*e.args[0]); ExprFn x = compileExpr(*e.args[1]);
                ExprFn y = compileExpr(*e.args[2]); ExprFn z = compileExpr(*e.args[3]); if (failed) return {};
                return [h, x, y, z](TS& ts) -> Cell { return Cell::F(TM::instance().texCubemap((uint64_t)h(ts).asI(), (float)x(ts).asF(), (float)y(ts).asF(), (float)z(ts).asF())); };
            }
            if (fn == "texCubemapLayered" && e.args.size() == 5) {  // cubemap-array fetch
                ExprFn h = compileExpr(*e.args[0]); ExprFn x = compileExpr(*e.args[1]);
                ExprFn y = compileExpr(*e.args[2]); ExprFn z = compileExpr(*e.args[3]); ExprFn ly = compileExpr(*e.args[4]); if (failed) return {};
                return [h, x, y, z, ly](TS& ts) -> Cell { return Cell::F(TM::instance().texCubemapLayered((uint64_t)h(ts).asI(), (float)x(ts).asF(), (float)y(ts).asF(), (float)z(ts).asF(), (int)ly(ts).asI())); };
            }
            if (fn == "surf2Dread" && e.args.size() == 3) {   // T v = surf2Dread<T>(surf, x, y)
                ExprFn h = compileExpr(*e.args[0]); ExprFn x = compileExpr(*e.args[1]); ExprFn y = compileExpr(*e.args[2]); if (failed) return {};
                return [h, x, y](TS& ts) -> Cell { float v = 0.0f; TM::instance().surf2Dread((uint64_t)h(ts).asI(), v, (int)x(ts).asI(), (int)y(ts).asI()); return Cell::F(v); };
            }
            if (fn == "surf2Dwrite" && e.args.size() == 4) {  // surf2Dwrite(val, surf, x, y)
                ExprFn v = compileExpr(*e.args[0]); ExprFn h = compileExpr(*e.args[1]);
                ExprFn x = compileExpr(*e.args[2]); ExprFn y = compileExpr(*e.args[3]); if (failed) return {};
                return [v, h, x, y](TS& ts) -> Cell { TM::instance().surf2Dwrite((uint64_t)h(ts).asI(), (float)v(ts).asF(), (int)x(ts).asI(), (int)y(ts).asI()); return Cell::I(0); };
            }
        }
        if (fn == "atomicAdd"  && e.args.size() == 2) return compileAtomic(e, "add");
        if (fn == "atomicSub"  && e.args.size() == 2) return compileAtomic(e, "sub");
        if (fn == "atomicExch" && e.args.size() == 2) return compileAtomic(e, "exch");
        if (fn == "atomicMin"  && e.args.size() == 2) return compileAtomic(e, "min");
        if (fn == "atomicMax"  && e.args.size() == 2) return compileAtomic(e, "max");
        if (fn == "atomicAnd"  && e.args.size() == 2) return compileAtomic(e, "and");
        if (fn == "atomicOr"   && e.args.size() == 2) return compileAtomic(e, "or");
        if (fn == "atomicXor"  && e.args.size() == 2) return compileAtomic(e, "xor");
        if (fn == "atomicCAS"  && e.args.size() == 3) return compileAtomic(e, "cas");
        auto dfit = deviceFns.find(fn);
        if (dfit != deviceFns.end())                                             // user __device__ helper
            return recursiveFns_.count(fn) ? recursiveDeviceCall(*dfit->second, e)   // recursive → call frame
                                           : inlineDeviceCall(*dfit->second, e);     // else inline
        if (e.args.size() == 1) {
            ExprFn a = compileExpr(*e.args[0]); if (failed) return {};
            // Intrinsics compute in double; narrowResult rounds the f32 spellings
            // (sqrtf/fabsf/…) back to float via estimateType, so f32 and f64 differ
            // only in the final rounding, as they should.
            if (fn == "abs")   return [a](TS& ts) { Cell v = a(ts); return v.isFloat ? Cell::F(std::fabs(v.f)) : Cell::I(std::llabs((long long)v.i)); };
            if (fn == "sqrtf"  || fn == "sqrt")  return [a](TS& ts) { return Cell::F(std::sqrt(a(ts).asF())); };
            if (fn == "fabsf"  || fn == "fabs")  return [a](TS& ts) { return Cell::F(std::fabs(a(ts).asF())); };
            if (fn == "rsqrtf" || fn == "rsqrt") return [a](TS& ts) { return Cell::F(1.0 / std::sqrt(a(ts).asF())); };
            if (fn == "sinf"   || fn == "sin")   return [a](TS& ts) { return Cell::F(std::sin(a(ts).asF())); };
            if (fn == "cosf"   || fn == "cos")   return [a](TS& ts) { return Cell::F(std::cos(a(ts).asF())); };
            if (fn == "floorf" || fn == "floor") return [a](TS& ts) { return Cell::F(std::floor(a(ts).asF())); };
            if (fn == "ceilf"  || fn == "ceil")  return [a](TS& ts) { return Cell::F(std::ceil(a(ts).asF())); };
            if (fn == "__expf" || fn == "expf" || fn == "exp") return [a](TS& ts) { return Cell::F(std::exp(a(ts).asF())); };
            if (fn == "__logf" || fn == "logf" || fn == "log") return [a](TS& ts) { return Cell::F(std::log(a(ts).asF())); };
            if (fn == "exp2f"  || fn == "exp2")  return [a](TS& ts) { return Cell::F(std::exp2(a(ts).asF())); };
            if (fn == "log2f"  || fn == "log2")  return [a](TS& ts) { return Cell::F(std::log2(a(ts).asF())); };
            if (fn == "tanhf"  || fn == "tanh")  return [a](TS& ts) { return Cell::F(std::tanh(a(ts).asF())); };
            if (fn == "erff"   || fn == "erf")   return [a](TS& ts) { return Cell::F(std::erf(a(ts).asF())); };
            if (fn == "__float_as_int" || fn == "__float_as_uint") {        // reinterpret the f32 bits
                const bool u = fn == "__float_as_uint";
                return [a, u](TS& ts) {
                    const float f = (float)a(ts).asF();
                    uint32_t b; std::memcpy(&b, &f, 4);
                    return Cell::I(u ? (int64_t)b : (int64_t)(int32_t)b);
                };
            }
            if (fn == "__double_as_longlong")                                // reinterpret the f64 bits
                return [a](TS& ts) {
                    const double d = a(ts).asF();
                    int64_t b; std::memcpy(&b, &d, 8);
                    return Cell::I(b);
                };
            if (fn == "__longlong_as_double")
                return [a](TS& ts) {
                    const int64_t b = a(ts).asI();
                    double d; std::memcpy(&d, &b, 8);
                    return Cell::F(d);
                };
            if (fn == "__int_as_float" || fn == "__uint_as_float")
                return [a](TS& ts) {
                    const uint32_t b = (uint32_t)a(ts).asI();
                    float f; std::memcpy(&f, &b, 4);
                    return Cell::F(f);
                };
        } else if (e.args.size() == 2) {
            ExprFn a = compileExpr(*e.args[0]); ExprFn b = compileExpr(*e.args[1]); if (failed) return {};
            if (fn == "fminf" || fn == "fmin") return [a, b](TS& ts) { return Cell::F(std::fmin(a(ts).asF(), b(ts).asF())); };
            if (fn == "fmaxf" || fn == "fmax") return [a, b](TS& ts) { return Cell::F(std::fmax(a(ts).asF(), b(ts).asF())); };
            if (fn == "powf"  || fn == "pow")  return [a, b](TS& ts) { return Cell::F(std::pow(a(ts).asF(), b(ts).asF())); };
            if (fn == "min" || fn == "max") {
                // integers compare in the arguments' common type: unsigned (a u64 at or above
                // 2^63, or an int converted to unsigned) compares as unsigned
                const Type ct = promoteT(estimateType(*e.args[0]), estimateType(*e.args[1]));
                const bool mx = fn == "max", uns = ct.isUnsigned && !ct.isFloating();
                return [a, b, ct, mx, uns](TS& ts) {
                    Cell x = a(ts), y = b(ts);
                    if (x.isFloat || y.isFloat) return Cell::F(mx ? std::fmax(x.asF(), y.asF()) : std::fmin(x.asF(), y.asF()));
                    x = coerce(x, ct); y = coerce(y, ct);
                    const bool lt = uns ? (uint64_t)x.asI() < (uint64_t)y.asI() : x.asI() < y.asI();
                    return mx ? (lt ? y : x) : (lt ? x : y);
                };
            }
        } else if (e.args.size() == 3 && (fn == "fmaf" || fn == "fma")) {
            ExprFn a = compileExpr(*e.args[0]); ExprFn b = compileExpr(*e.args[1]); ExprFn c = compileExpr(*e.args[2]);
            if (failed) return {};
            return [a, b, c](TS& ts) { return Cell::F(std::fma(a(ts).asF(), b(ts).asF(), c(ts).asF())); };
        }
        fail("unsupported call to '" + fn + "'");
        return {};
    }

    // Whole-struct load from a struct pointer: `V v = p[i]` (Index) or `V v = *p`
    // (Deref). Returns a StmtFn that memLoads each member into v's slot range [db..),
    // or a null StmtFn if `e` is not such a load (so the caller tries other forms).
    StmtFn compileStructLoadInit(const Expr& e, const StructDef* def, size_t db) {
        ExprFn baseP, idxE; bool indexed;
        if (e.kind == Expr::Index && e.args.size() == 2) {
            Type bt = estimateType(*e.args[0]);
            if (!(bt.base == Type::Struct && bt.ptr == 1)) return {};
            baseP = compileExpr(*e.args[0]); idxE = compileExpr(*e.args[1]); indexed = true;
        } else if (e.kind == Expr::Unary && e.str == "*" && e.args.size() == 1) {
            Type bt = estimateType(*e.args[0]);
            if (!(bt.base == Type::Struct && bt.ptr == 1)) return {};
            baseP = compileExpr(*e.args[0]); indexed = false;
        } else return {};
        if (failed) return {};
        const int structSize = def->size;
        std::vector<int> offs; std::vector<Type> mts;
        for (const auto& m : def->members) { offs.push_back(m.offset); mts.push_back(m.type); }
        const size_t cnt = def->members.size();
        if (indexed)
            return [db, baseP, idxE, structSize, offs, mts, cnt](TS& ts) {
                int64_t addr = baseP(ts).asI() + idxE(ts).asI() * structSize;
                for (size_t i = 0; i < cnt; ++i) ts.regs[db + i] = memLoad(addr + offs[i], mts[i]);
            };
        return [db, baseP, offs, mts, cnt](TS& ts) {
            int64_t addr = baseP(ts).asI();
            for (size_t i = 0; i < cnt; ++i) ts.regs[db + i] = memLoad(addr + offs[i], mts[i]);
        };
    }

    // `V v = texND<V>(tex, coords…)` — set member i from texture channel i (member
    // slots are contiguous from `db`). Returns an empty StmtFn if `e` isn't a vector
    // texture fetch (tex1D/2D/3D), so the caller falls through.
    StmtFn compileVecTexInit(const Expr& e, const StructDef* def, size_t db) {
        if (e.kind != Expr::Call) return {};
        const std::string& fn = e.str;
        int ncoord;
        if      (fn == "tex1D" && e.args.size() == 2) ncoord = 1;
        else if (fn == "tex2D" && e.args.size() == 3) ncoord = 2;
        else if (fn == "tex3D" && e.args.size() == 4) ncoord = 3;
        else return {};
        ExprFn h = compileExpr(*e.args[0]);
        std::vector<ExprFn> coords;
        for (int c = 0; c < ncoord; ++c) coords.push_back(compileExpr(*e.args[1 + c]));
        if (failed) return {};
        const size_t cnt = def->members.size();
        std::vector<Type> mt; for (const auto& m : def->members) mt.push_back(m.type);
        return [db, h, coords, ncoord, cnt, mt](TS& ts) {
            using TM = ::vgre::core::TextureManager;
            const uint64_t handle = (uint64_t)h(ts).asI();
            for (size_t i = 0; i < cnt; ++i) {
                float v;
                if (ncoord == 1)
                    v = TM::instance().tex1DChan(handle, (float)coords[0](ts).asF(), (unsigned)i);
                else if (ncoord == 2)
                    v = TM::instance().tex2DChan(handle, (float)coords[0](ts).asF(),
                                                 (float)coords[1](ts).asF(), (unsigned)i);
                else
                    v = TM::instance().tex3DChan(handle, (float)coords[0](ts).asF(),
                                                 (float)coords[1](ts).asF(),
                                                 (float)coords[2](ts).asF(), (unsigned)i);
                ts.regs[db + i] = coerce(Cell::F(v), mt[i]);
            }
        };
    }

    StmtFn compileStmt(const Stmt& s) {
        line = s.line; col = s.col;
        switch (s.kind) {
            case Stmt::VarDecl: {
                if (s.isShared) return [](TS&) {};       // block storage reserved in scan()
                if (s.arraySize > 0) {
                    // Local array: slots reserved in scan(), zeroed by regs.resize().
                    return [](TS&) {};
                }
                if (s.type.isStruct()) {
                    // `V v;`               — members default-zero (regs zero-initialised).
                    // `V v = make_T(...)`  — a vector-type constructor: one arg per member.
                    // `V v = p[i]` / `*p`  — a whole-struct load from global memory.
                    // `V q = v;`           — copy each member slot from the source struct.
                    auto dit = structVars.find(s.name);
                    if (dit == structVars.end()) { fail("struct variable not reserved"); return {}; }
                    const StructDef* def = dit->second.def;
                    const size_t db = dit->second.base, cnt = def->members.size();
                    if (!s.expr) return [](TS&) {};
                    // Vector texture fetch: `V v = texND<V>(tex, coords…)`.
                    if (StmtFn tx = compileVecTexInit(*s.expr, def, db)) return tx;
                    if (failed) return {};
                    // Constructor make_<vectype>(c0, c1, …): set each member from an arg.
                    if (s.expr->kind == Expr::Call && s.expr->str.rfind("make_", 0) == 0) {
                        if (s.expr->args.size() != cnt) { fail("'" + s.expr->str + "' expects " + std::to_string(cnt) + " components"); return {}; }
                        std::vector<ExprFn> comps; std::vector<Type> mt;
                        for (size_t i = 0; i < cnt; ++i) { comps.push_back(compileExpr(*s.expr->args[i])); mt.push_back(def->members[i].type); }
                        if (failed) return {};
                        return [db, comps, mt, cnt](TS& ts) { for (size_t i = 0; i < cnt; ++i) ts.regs[db + i] = coerce(comps[i](ts), mt[i]); };
                    }
                    // Whole-struct load from a struct pointer: `V v = p[i]` or `V v = *p`.
                    if (StmtFn ld = compileStructLoadInit(*s.expr, def, db)) return ld;
                    if (failed) return {};
                    // Copy from another struct variable of the same type.
                    if (s.expr->kind != Expr::Ident) { fail("unsupported struct initialiser (expected make_*, a load p[i], or a struct variable)"); return {}; }
                    auto sit = structVars.find(s.expr->str);
                    if (sit == structVars.end()) { fail("use of undeclared struct '" + s.expr->str + "'"); return {}; }
                    if (sit->second.def != def) { fail("struct copy type mismatch"); return {}; }
                    size_t sb = sit->second.base;
                    return [db, sb, cnt](TS& ts) { for (size_t i = 0; i < cnt; ++i) ts.regs[db + i] = ts.regs[sb + i]; };
                }
                size_t sl = slot[s.name];
                Type vt = s.type;
                if (s.expr) {
                    ExprFn init = compileExpr(*s.expr);
                    if (failed) return {};
                    return [sl, init, vt](TS& ts) { ts.regs[sl] = coerce(init(ts), vt); };
                }
                return [sl](TS& ts) { ts.regs[sl] = Cell::I(0); };
            }
            case Stmt::ExprStmt: {
                if (!s.expr) return [](TS&) {};
                ExprFn ex = compileExpr(*s.expr);
                if (failed) return {};
                return [ex](TS& ts) { ex(ts); };
            }
            case Stmt::Block: return compileBody(s.body);
            case Stmt::Return: {
                // At kernel level, `return` just stops the thread. Inside an inlined
                // __device__ body, stash the returned value in the call's slot first
                // (the call closure saves/restores ts.returned so only the callee's
                // body unwinds, not the caller's control flow).
                if (retCtx.empty()) return [](TS& ts) { ts.returned = true; };
                RetCtx ctx = retCtx.back();
                ExprFn re = s.expr ? compileExpr(*s.expr) : ExprFn();
                if (failed) return {};
                return [ctx, re](TS& ts) {
                    if (re) ts.regs[ctx.retSlot] = coerce(re(ts), ctx.retType);
                    ts.returned = true;
                };
            }
            case Stmt::Empty: return [](TS&) {};
            case Stmt::If: {
                ExprFn cond = compileExpr(*s.expr);
                StmtFn then_ = compileBody(s.body);
                StmtFn else_ = s.elseBody.empty() ? StmtFn() : compileBody(s.elseBody);
                if (failed) return {};
                return [cond, then_, else_](TS& ts) {
                    if (cond(ts).truthy()) then_(ts);
                    else if (else_) else_(ts);
                };
            }
            // Loops consume a pending break (leave the loop) or continue (go on to
            // the increment / condition); `return` unwinds through them.
            case Stmt::While: {
                ExprFn cond = compileExpr(*s.expr);
                ++loopDepth;
                StmtFn body = compileBody(s.body);
                --loopDepth;
                if (failed) return {};
                return [cond, body](TS& ts) {
                    while (!ts.returned && cond(ts).truthy()) {
                        body(ts);
                        const uint8_t j = ts.jump;
                        ts.jump = 0;
                        if (j == 1) break;
                    }
                };
            }
            case Stmt::For: {
                StmtFn init = s.forInit ? compileStmt(*s.forInit) : StmtFn();
                ExprFn cond = s.forCond ? compileExpr(*s.forCond) : ExprFn();
                ExprFn incr = s.forIncr ? compileExpr(*s.forIncr) : ExprFn();
                ++loopDepth;
                StmtFn body = compileBody(s.body);
                --loopDepth;
                if (failed) return {};
                return [init, cond, incr, body](TS& ts) {
                    if (init) init(ts);
                    while (!ts.returned && (!cond || cond(ts).truthy())) {
                        body(ts);
                        const uint8_t j = ts.jump;
                        ts.jump = 0;
                        if (j == 1 || ts.returned) break;
                        if (incr) incr(ts);
                    }
                };
            }
            case Stmt::DoWhile: {
                ++loopDepth;
                StmtFn body = compileBody(s.body);
                --loopDepth;
                ExprFn cond = compileExpr(*s.expr);
                if (failed) return {};
                return [cond, body](TS& ts) {
                    do {
                        body(ts);
                        const uint8_t j = ts.jump;
                        ts.jump = 0;
                        if (j == 1 || ts.returned) break;
                    } while (cond(ts).truthy());
                };
            }
            case Stmt::Break:
                if (loopDepth == 0 && switchDepth == 0) { fail("'break' outside a loop or switch"); return {}; }
                return [](TS& ts) { ts.jump = 1; };
            case Stmt::Continue:
                if (loopDepth == 0) { fail("'continue' outside a loop"); return {}; }
                return [](TS& ts) { ts.jump = 2; };
            case Stmt::Switch: {
                // C semantics: jump to the matching case (compared at the selector's
                // promoted width: 32 bits, or 64 for a long selector), else to default,
                // else past the end; fall through until `break`. A `continue` passes on
                // to the loop.
                ExprFn cond = compileExpr(*s.expr);
                if (failed) return {};
                const Type selT = estimateType(*s.expr);
                const bool wide = !selT.isPointer() && selT.base == Type::Long;
                std::vector<StmtFn> fns;
                std::vector<std::pair<int64_t, size_t>> cases;   // value → first statement index
                long dflt = -1;
                std::set<int64_t> seen;
                ++switchDepth;
                for (const auto& st : s.body) {
                    if (st->kind == Stmt::Case) {
                        int64_t v = 0;
                        line = st->line; col = st->col;
                        if (!constInt(*st->expr, v)) { fail("case label must be a constant integer"); break; }
                        if (!wide) v = (int32_t)v;   // the label converts to the selector's type
                        if (!seen.insert(v).second) { fail("duplicate case label '" + std::to_string(v) + "'"); break; }
                        cases.push_back({v, fns.size()});
                    } else if (st->kind == Stmt::Default) {
                        if (dflt >= 0) { fail("multiple 'default' labels in one switch"); break; }
                        dflt = (long)fns.size();
                    } else {
                        StmtFn f = compileStmt(*st);
                        if (failed) break;
                        fns.push_back(std::move(f));
                    }
                }
                --switchDepth;
                if (failed) return {};
                return [cond, fns, cases, dflt, wide](TS& ts) {
                    const int64_t raw = cond(ts).asI();
                    const int64_t v = wide ? raw : (int64_t)(int32_t)raw;
                    size_t start = dflt >= 0 ? (size_t)dflt : fns.size();
                    for (const auto& c : cases) if (c.first == v) { start = c.second; break; }
                    for (size_t i = start; i < fns.size(); ++i) {
                        fns[i](ts);
                        if (ts.returned) return;
                        if (ts.jump == 1) { ts.jump = 0; return; }
                        if (ts.jump == 2) return;
                    }
                };
            }
            default: break;
        }
        fail("unsupported statement");
        return {};
    }

    StmtFn compileBody(const std::vector<StmtPtr>& stmts) {
        std::vector<StmtFn> fns;
        for (auto& s : stmts) { StmtFn f = compileStmt(*s); if (failed) return {}; fns.push_back(std::move(f)); }
        return [fns](TS& ts) { for (auto& f : fns) { f(ts); if (ts.returned || ts.jump) return; } };
    }
};

// Shared driver: params occupy the first slots, scan reserves local/array slots,
// then each top-level statement is lowered to a closure.
static std::unique_ptr<CompiledKernel> finishCompile(Compiler& c, const Kernel& k, std::string& err) {
    auto impl = std::unique_ptr<CompiledKernelImpl>(new CompiledKernelImpl());
    for (const Param& p : k.params) {
        std::string nm = p.name.empty() ? ("__arg" + std::to_string(c.nextSlot)) : p.name;
        ParamInfo pi; pi.type = p.type;
        if (p.type.isStruct()) {                    // by-value struct param → member slots
            c.declareStructVar(nm, p.type);
            if (c.failed) { err = c.err; return nullptr; }
            pi.base = c.structVars[nm].base;
            pi.members = c.structVars[nm].def->members;   // copy (module is freed after compile)
        } else {
            pi.base = c.declare(nm, p.type);
        }
        impl->params_.push_back(pi);
    }
    for (auto& s : k.body) c.scan(*s);
    if (c.failed) { err = c.err; return nullptr; }

    for (auto& s : k.body) {
        StmtFn f = c.compileStmt(*s);
        if (c.failed) { err = c.err; return nullptr; }
        impl->body_.push_back(std::move(f));
    }
    impl->numSlots_ = c.nextSlot;
    impl->sharedSlots_ = c.sharedNext;
    impl->dynSharedBytes_ = c.hasDynShared ? std::max(1, c.dynSharedElem.elemBytes()) : 0;
    impl->localBytes_ = c.localBytesNext;
    impl->sharedBytes_ = c.sharedBytesNext;
    impl->coop_ = (c.sharedNext > 0 || c.sharedBytesNext > 0 || c.hasBarrier || c.hasDynShared);   // fiber executor (every host)
    for (auto& kv : c.recFns_) impl->recBodies_.push_back(kv.second->body);   // own recursive bodies
    return impl;
}

}  // namespace

std::unique_ptr<CompiledKernel> CompiledKernel::compile(const Kernel& k, std::string& err) {
    Compiler c;   // no module context: calls to __device__ helpers won't resolve
    return finishCompile(c, k, err);
}

std::unique_ptr<CompiledKernel> CompiledKernel::compileSource(const std::string& source,
                                                             const std::string& name,
                                                             std::string& err) {
    ParseResult pr = parse(source);
    if (!pr.ok) { err = pr.error; return nullptr; }
    lowerSharedScalarsToArrays(*pr.module);   // __shared__ struct / __half scalars → [1] arrays
    const Kernel* target = nullptr;
    if (!name.empty()) {
        for (auto& kp : pr.module->kernels) if (kp->name == name) { target = kp.get(); break; }
    } else {
        for (auto& kp : pr.module->kernels) if (kp->isGlobal) { target = kp.get(); break; }  // entry point
        if (!target && !pr.module->kernels.empty()) target = pr.module->kernels.front().get();
    }
    if (!target) { err = "kernel not found"; return nullptr; }

    Compiler c;
    c.mod = pr.module.get();              // struct layouts for p->field
    for (auto& kp : pr.module->kernels)   // __device__ helpers this kernel may call
        if (kp->isDeviceCallable() && kp.get() != target) c.deviceFns[kp->name] = kp.get();
    c.computeRecursiveFns();              // fns on a call cycle are compiled as frames, not inlined
    return finishCompile(c, *target, err);
}

}  // namespace frontend
}  // namespace compiler
}  // namespace vgre
