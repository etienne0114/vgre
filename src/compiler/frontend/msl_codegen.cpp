// CUDA-C AST → Metal Shading Language source (see msl_codegen.h).
#include "vgre/compiler/frontend/msl_codegen.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <set>
#include <stdexcept>
#include <utility>

namespace vgre {
namespace compiler {
namespace frontend {

namespace {

struct Reject : std::runtime_error {
    explicit Reject(const std::string& m) : std::runtime_error(m) {}
};
[[noreturn]] void reject(const std::string& m) { throw Reject(m); }

// Where a value lives (an lvalue's storage) or, for a pointer, what it points into.
enum class Sp { Thread, Threadgroup, Device };
const char* spName(Sp s) {
    switch (s) {
        case Sp::Thread: return "thread";
        case Sp::Threadgroup: return "threadgroup";
        case Sp::Device: return "device";
    }
    return "thread";
}
char spCode(Sp s) { return s == Sp::Thread ? 't' : s == Sp::Threadgroup ? 'g' : 'd'; }

// An identifier made safe for MSL: template instances carry '$' and type spellings.
std::string sanitize(const std::string& n) {
    std::string r;
    for (unsigned char c : n) {
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_') r += (char)c;
        else { char b[8]; std::snprintf(b, sizeof b, "_%02x", c); r += b; }
    }
    return r;
}

// The type of an emitted expression: `dims` > 0 for a (partly indexed) array;
// `sp` is a pointer's target space, or the storage of an array or other lvalue.
struct EI {
    Type t;
    int dims = 0;
    Sp sp = Sp::Thread;
    bool dim3 = false;   // threadIdx / blockIdx / blockDim / gridDim
};
struct R { std::string s; EI e; };

struct Var { std::string emit; Type t; int dims = 0; Sp sp = Sp::Thread; };

Type mk(Type::Base b, bool u = false) { Type t; t.base = b; t.isUnsigned = u; return t; }

bool isIntBase(Type::Base b) { return b == Type::Bool || b == Type::Char || b == Type::Short || b == Type::Int || b == Type::Long; }

Type promote(Type t) {
    t.isConst = false;
    if (t.ptr) return t;
    if (t.base == Type::Bool || t.base == Type::Char || t.base == Type::Short) return mk(Type::Int);
    return t;
}

// C's usual arithmetic conversions over the Metal subset's scalar types.
Type common(Type a, Type b) {
    a = promote(a); b = promote(b);
    if (a.ptr || b.ptr || a.base == Type::Struct || b.base == Type::Struct)
        reject("arithmetic on a struct or pointer operand");
    if (a.base == Type::Float || b.base == Type::Float || a.base == Type::Half || b.base == Type::Half)
        return mk(Type::Float);
    if (a.base == Type::Long || b.base == Type::Long)
        return mk(Type::Long, (a.base == Type::Long && a.isUnsigned) || (b.base == Type::Long && b.isUnsigned));
    return mk(Type::Int, a.isUnsigned || b.isUnsigned);
}

class Gen {
public:
    explicit Gen(const Module& m, bool lockAll64 = false) : m_(m), lockAll64_(lockAll64) {}
    // 64-bit atomics: split statements into two 32-bit atomics / ran some under a lock. A
    // kernel with both is generated again with every one under the lock (a split update is
    // not atomic with respect to a locked read-modify-write of the same word).
    bool usedSplit64() const { return usedSplit64_; }
    bool usedLocked64() const { return usedLocked64_; }

    void run(const Kernel& k, MslKernel& out) {
        out_ = &out;
        if (!k.isGlobal) reject("'" + k.name + "' is not a __global__ kernel");
        if (k.params.size() > (size_t)kMslArgBuffer) reject("more than 30 kernel parameters");
        inKernel_ = true;
        retType_ = mk(Type::Void);
        scopes_.assign(1, {});
        std::string decls;
        size_t off = 0;
        int buffers = 0;
        auto align8 = [](size_t v) { return (v + 7) & ~size_t(7); };
        for (const Param& p : k.params) {
            MslParam mp;
            const std::string name = "v_" + sanitize(p.name);
            if (p.type.isTemplateParam()) reject("an uninstantiated template parameter");
            if (p.type.ptr > 1) reject("a pointer-to-pointer kernel parameter");
            if (p.type.ptr == 1) {
                if (p.type.base == Type::Void) reject("a void* kernel parameter");
                mp.pointer = true;
                mp.writable = !p.type.isConst;
                mp.buffer = buffers++;
                off = align8(off);
                mp.offset = off;
                off += 8;
                const std::string t = typeName(p.type, Sp::Device);
                decls += "    " + t + " " + name + " = (" + t + ")(vgre_b" + std::to_string(mp.buffer) +
                         " + *(constant ulong*)(vgre_args + " + std::to_string(mp.offset) + "));\n";
                declare(p.name, Var{name, p.type, 0, Sp::Device});
            } else {
                mp.bytes = valueBytes(p.type);
                off = align8(off);
                mp.offset = off;
                off += mp.bytes;
                const std::string t = typeName(p.type, Sp::Thread);
                decls += "    " + t + " " + name + " = *(constant " + t + "*)(vgre_args + " +
                         std::to_string(mp.offset) + ");\n";
                declare(p.name, Var{name, p.type, 0, Sp::Thread});
            }
            out.params.push_back(mp);
        }
        out.argBytes = std::max<size_t>(align8(off), 8);
        out.argBuffer = kMslArgBuffer;

        std::string body;
        for (const auto& s : k.body) stmt(*s, body, 1);

        std::string sig = "kernel void vgre_k(";
        for (int i = 0; i < buffers; ++i)
            sig += "device uchar* vgre_b" + std::to_string(i) + " [[buffer(" + std::to_string(i) + ")]], ";
        sig += "constant uchar* vgre_args [[buffer(" + std::to_string(kMslArgBuffer) + ")]], ";
        if (dynShared_) sig += "threadgroup uchar* vgre_dynsmem [[threadgroup(0)]], ";
        if (usedLocked64_) {   // the lock words of locked 64-bit atomics: the next buffer index
            if (buffers >= kMslArgBuffer) reject("no buffer index left for the 64-bit atomics' locks");
            out.lockBuffer = buffers;
            sig += "device atomic_uint* vgre_locks [[buffer(" + std::to_string(buffers) + ")]], ";
        }
        if (!out.printfs.empty()) {   // device printf's record buffer: the index after those
            const int idx = buffers + (usedLocked64_ ? 1 : 0);
            if (idx >= kMslArgBuffer) reject("no buffer index left for printf's records");
            out.printfBuffer = idx;
            sig += "device atomic_uint* vgre_pf [[buffer(" + std::to_string(idx) + ")]], ";
        }
        sig += "uint3 vgre_tid [[thread_position_in_threadgroup]], uint3 vgre_bid [[threadgroup_position_in_grid]], "
               "uint3 vgre_bdim [[threads_per_threadgroup]], uint3 vgre_gdim [[threadgroups_per_grid]], "
               "uint vgre_lane [[thread_index_in_simdgroup]])";

        out.source = prelude() + structs_ + makers_ + printfFns_ + protos_ + bodies_ + sig + " {\n" +
                     "    const vgre_ctx ctx = {vgre_tid, vgre_bid, vgre_bdim, vgre_gdim, vgre_lane, " +
                     (usedLocked64_ ? "vgre_locks" : "nullptr") + ", " + (out.printfs.empty() ? "nullptr" : "vgre_pf") +
                     "};\n" +
                     hoisted_ + decls + body + "}\n";
        out.entry = "vgre_k";
        out.dynamicShared = dynShared_;
        out.warp = warp_;
    }

private:
    const Module& m_;
    std::string structs_, makers_, printfFns_, protos_, bodies_, hoisted_;
    MslKernel* out_ = nullptr;
    std::set<std::string> structDone_, makerDone_;
    std::map<std::string, std::pair<bool, std::string>> helpers_;   // key → (finished, emitted name)
    std::vector<std::map<std::string, Var>> scopes_;
    bool inKernel_ = true;
    bool dynShared_ = false;
    bool warp_ = false;   // uses warp intrinsics (SIMD-group functions)
    int sharedCount_ = 0;
    const bool lockAll64_ = false;
    bool usedSplit64_ = false, usedLocked64_ = false;
    const Expr* discarded_ = nullptr;   // the expression of the current expression statement
    Type retType_;

    static std::string prelude() {
        return
            "#include <metal_stdlib>\n"
            "#include <metal_atomic>\n"
            "using namespace metal;\n"
            "struct vgre_ctx { uint3 threadIdx; uint3 blockIdx; uint3 blockDim; uint3 gridDim; uint lane;"
            " device atomic_uint* locks; device atomic_uint* pf; };\n"
            // CUDA's shuffles over `w`-lane segments of a 32-lane SIMD-group: a source lane
            // outside the caller's segment leaves the caller's own value (PTX shfl.sync)
            "template <typename T> inline T vgre_shfl(T v, uint src, uint w, uint lane) {\n"
            "    return simd_shuffle(v, ushort(((lane & ~(w - 1u)) | (src & (w - 1u))) & 31u));\n"
            "}\n"
            "template <typename T> inline T vgre_shfl_up(T v, uint d, uint w, uint lane) {\n"
            "    T r = simd_shuffle(v, ushort((lane - d) & 31u));\n"
            "    return (int)lane - (int)d >= (int)(lane & ~(w - 1u)) ? r : v;\n"
            "}\n"
            "template <typename T> inline T vgre_shfl_down(T v, uint d, uint w, uint lane) {\n"
            "    T r = simd_shuffle(v, ushort((lane + d) & 31u));\n"
            "    return lane + d <= ((lane & ~(w - 1u)) | (w - 1u)) ? r : v;\n"
            "}\n"
            "template <typename T> inline T vgre_shfl_xor(T v, uint m, uint w, uint lane) {\n"
            "    uint j = lane ^ (m & 31u);\n"
            "    T r = simd_shuffle(v, ushort(j));\n"
            "    return j <= ((lane & ~(w - 1u)) | (w - 1u)) ? r : v;\n"
            "}\n"
            // __activemask, __match_any_sync, __match_all_sync over the lanes executing the call
            // (the SIMD-group's active lanes) that are in the mask; lanes compare the value's bits
            // (uint, or uint2 for a 64-bit value: loops carry only 32-bit values on Apple GPUs).
            // __match_any_sync takes one group of equal values per pass: the lowest lane not yet
            // matched broadcasts its value and every lane holding it gets the group's mask.
            "inline uint vgre_ballot(bool b) { return uint(static_cast<simd_vote::vote_t>(simd_ballot(b))); }\n"
            "inline uint vgre_activemask() { return vgre_ballot(true); }\n"
            "inline bool vgre_same(uint a, uint b) { return a == b; }\n"
            "inline bool vgre_same(uint2 a, uint2 b) { return a.x == b.x && a.y == b.y; }\n"
            "template <typename T> inline uint vgre_match_any(uint mask, T v) {\n"
            "    const uint part = vgre_activemask() & mask;\n"
            "    uint rem = part, same = 0u;\n"
            "    while (rem != 0u) {\n"
            "        const bool eq = vgre_same(simd_shuffle(v, ushort(ctz(rem))), v);\n"
            "        const uint group = vgre_ballot(eq) & part;\n"
            "        if (eq) same = group;\n"
            "        rem &= ~group;\n"
            "    }\n"
            "    return same;\n"
            "}\n"
            "template <typename T, typename P> inline uint vgre_match_all(uint mask, T v, P pred) {\n"
            "    const uint part = vgre_activemask() & mask;\n"
            "    const bool eq = vgre_same(simd_shuffle(v, ushort(ctz(part) & 31u)), v);\n"
            "    const bool ok = (vgre_ballot(eq) & part) == part;\n"
            "    *pred = ok ? 1 : 0;\n"
            "    return ok ? part : 0u;\n"
            "}\n"
            // CUDA's atomicCAS: the strong compare-and-swap, from MSL's weak one
            "template <typename P, typename T> inline T vgre_atomic_cas(P p, T cmp, T val) {\n"
            "    T e = cmp;\n"
            "    while (!atomic_compare_exchange_weak_explicit(p, &e, val, memory_order_relaxed, memory_order_relaxed))\n"
            "        if (e != cmp) break;\n"
            "    return e;\n"
            "}\n"
            "template <typename P> inline float vgre_atomic_fadd(P p, float v) {\n"
            "    uint old = atomic_load_explicit(p, memory_order_relaxed);\n"
            "    while (!atomic_compare_exchange_weak_explicit(p, &old, as_type<uint>(as_type<float>(old) + v),\n"
            "                                                  memory_order_relaxed, memory_order_relaxed)) {}\n"
            "    return as_type<float>(old);\n"
            "}\n"
            "template <typename P> inline uint vgre_atomic_inc(P p, uint lim) {\n"
            "    uint old = atomic_load_explicit(p, memory_order_relaxed);\n"
            "    while (!atomic_compare_exchange_weak_explicit(p, &old, old >= lim ? 0u : old + 1u,\n"
            "                                                  memory_order_relaxed, memory_order_relaxed)) {}\n"
            "    return old;\n"
            "}\n"
            "template <typename P> inline uint vgre_atomic_dec(P p, uint lim) {\n"
            "    uint old = atomic_load_explicit(p, memory_order_relaxed);\n"
            "    while (!atomic_compare_exchange_weak_explicit(p, &old, (old == 0u || old > lim) ? lim : old - 1u,\n"
            "                                                  memory_order_relaxed, memory_order_relaxed)) {}\n"
            "    return old;\n"
            "}\n"
            "inline int vgre_ffs(int x) { return x == 0 ? 0 : int(ctz(x)) + 1; }\n"
            "inline int vgre_ffsll(long x) { return x == 0 ? 0 : int(ctz(x)) + 1; }\n" + std::string(halfPrelude()) +
            atomic64Prelude();
    }

public:
    // __half: a binary16 value in a struct of its bits, so that only these functions convert
    // it (a missed conversion fails the Metal compiler instead of computing something else);
    // the CPU tiers' codec (xla/half.h) — round to nearest even, subnormals, overflow to
    // infinity, NaN → quiet with its sign — in integer operations, bit-exact on every GPU.
    static const char* halfPrelude() {
        return
            "struct vgre_half { ushort b; };\n"
            "inline float vgre_h2f(vgre_half h) {\n"
            "    uint s = uint(h.b & 0x8000u) << 16, e = (uint(h.b) >> 10) & 0x1fu, m = uint(h.b) & 0x3ffu;\n"
            "    if (e == 0u) {\n"
            "        if (m == 0u) return as_type<float>(s);\n"
            "        uint k = 11u - (32u - clz(m));\n"
            "        return as_type<float>(s | ((113u - k) << 23) | (((m << k) & 0x3ffu) << 13));\n"
            "    }\n"
            "    if (e == 31u) return as_type<float>(s | 0x7f800000u | (m << 13));\n"
            "    return as_type<float>(s | ((e + 112u) << 23) | (m << 13));\n"
            "}\n"
            "inline vgre_half vgre_f2h(float f) {\n"
            "    uint x = as_type<uint>(f);\n"
            "    uint s = (x >> 16) & 0x8000u, E = (x >> 23) & 0xffu, man = x & 0x7fffffu;\n"
            "    vgre_half r;\n"
            "    int e = int(E) - 127;\n"
            "    if (E == 0xffu) r.b = ushort(s | 0x7c00u | (man != 0u ? 0x200u : 0u));\n"
            "    else if (e > 15) r.b = ushort(s | 0x7c00u);\n"
            "    else if (e < -25) r.b = ushort(s);\n"
            "    else {\n"
            "        uint m = man | 0x800000u;\n"
            "        uint sh = e >= -14 ? 13u : uint(13 - 14 - e);\n"
            "        uint q = m >> sh, rem = m & ((1u << sh) - 1u), hf = 1u << (sh - 1u);\n"
            "        if (rem > hf || (rem == hf && (q & 1u) != 0u)) ++q;\n"
            "        if (e >= -14) {\n"
            "            uint he = uint(e + 15);\n"
            "            if ((q & 0x800u) != 0u) { q >>= 1; ++he; }\n"
            "            r.b = he >= 31u ? ushort(s | 0x7c00u) : ushort(s | (he << 10) | (q & 0x3ffu));\n"
            "        } else r.b = ushort(s | q);\n"
            "    }\n"
            "    return r;\n"
            "}\n"
            // compound assignments and ++/-- of a __half lvalue: its address taken once
            "template <typename P> inline vgre_half vgre_hop(P p, int op, float v) {\n"
            "    float a = vgre_h2f(*p);\n"
            "    *p = vgre_f2h(op == 0 ? a + v : op == 1 ? a - v : op == 2 ? a * v : a / v);\n"
            "    return *p;\n"
            "}\n"
            "template <typename P> inline vgre_half vgre_hpost(P p, float d) {\n"
            "    vgre_half o = *p;\n"
            "    *p = vgre_f2h(vgre_h2f(o) + d);\n"
            "    return o;\n"
            "}\n";
    }

    // 64-bit atomics (Metal has none to rely on across Apple GPUs), on the value's two 32-bit
    // words (little-endian: low first):
    //  * add / sub / and / or / xor whose value is unused: two 32-bit atomics, the carry or
    //    borrow passed to the high word (vgre_split64);
    //  * every other one: a read-modify-write under a spin lock, a word of the lock buffer
    //    (hashed from the address in device memory; per threadgroup for threadgroup memory).
    //    Only the first active lane of a SIMD-group (simd_is_first) tries at a time, and it
    //    takes, uses and releases the lock in the same loop iteration, so a lane never waits
    //    on a lane of its own SIMD-group (Apple GPUs give those no forward-progress
    //    guarantee). The loop carries the value as two 32-bit words and computes on them
    //    (Apple's Metal compiler fails loops that carry 64-bit integers). The old value is
    //    one snapshot, so min, max, exchange, compare-and-swap and used old values are
    //    exact. Device-scope fences after taking and before releasing the lock order the
    //    critical sections (relaxed atomics alone lost an update under contention on the CI
    //    GPU). Per-thread memory needs no lock (vgre_plain64).
    static std::string atomic64Prelude() {
        return
            "inline ulong vgre_op64(uint op, ulong o, ulong v, ulong nv, bool sgn) {\n"
            "    switch (op) {\n"
            "        case 0: return o + v;\n"
            "        case 1: return o - v;\n"
            "        case 2: return (sgn ? as_type<long>(v) < as_type<long>(o) : v < o) ? v : o;\n"
            "        case 3: return (sgn ? as_type<long>(o) < as_type<long>(v) : o < v) ? v : o;\n"
            "        case 4: return o & v;\n"
            "        case 5: return o | v;\n"
            "        case 6: return o ^ v;\n"
            "        case 7: return v;\n"
            "        default: return o == v ? nv : o;\n"
            "    }\n"
            "}\n"
            "inline uint vgre_lock_dev(thread const vgre_ctx& ctx, device const uchar* p) {\n"
            "    return uint(ulong(p - (device const uchar*)ctx.locks) >> 3) & " + std::to_string(kMslGlobalLocks - 1) + "u;\n"
            "}\n"
            "inline uint vgre_lock_grp(thread const vgre_ctx& ctx) {\n"
            "    uint h = ctx.blockIdx.x + ctx.blockIdx.y * 0x9E3779B1u + ctx.blockIdx.z * 0x85EBCA77u;\n"
            "    h ^= h >> 15;\n"
            "    return " + std::to_string(kMslGlobalLocks) + "u + (h & " + std::to_string(kMslGroupLocks - 1) + "u);\n"
            "}\n"
            // the locked loop carries only 32-bit values (Apple's Metal compiler fails loops
            // that carry 64-bit integers): the value as its two words, the operation on them
            "inline bool vgre_lt64w(uint2 a, uint2 b, bool sgn) {\n"
            "    return (sgn ? as_type<int>(a.y) < as_type<int>(b.y) : a.y < b.y) || (a.y == b.y && a.x < b.x);\n"
            "}\n"
            "inline uint2 vgre_op64w(uint op, uint2 o, uint2 v, uint2 nv, bool sgn) {\n"
            "    switch (op) {\n"
            "        case 0: { const uint lo = o.x + v.x; return uint2(lo, o.y + v.y + (lo < o.x ? 1u : 0u)); }\n"
            "        case 1: return uint2(o.x - v.x, o.y - v.y - (o.x < v.x ? 1u : 0u));\n"
            "        case 2: return vgre_lt64w(v, o, sgn) ? v : o;\n"
            "        case 3: return vgre_lt64w(o, v, sgn) ? v : o;\n"
            "        case 4: return o & v;\n"
            "        case 5: return o | v;\n"
            "        case 6: return o ^ v;\n"
            "        case 7: return v;\n"
            "        default: return (o.x == v.x && o.y == v.y) ? nv : o;\n"
            "    }\n"
            "}\n"
            // The lock orders the critical sections: a device-scope fence after taking it and
            // before releasing it (MSL 3.2), so the next holder reads what the last one wrote.
            "#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 320\n"
            "#define VGRE_FENCE64() atomic_thread_fence(mem_flags::mem_device | mem_flags::mem_threadgroup,"
            " memory_order_seq_cst, thread_scope_device)\n"
            "#else\n"
            "#define VGRE_FENCE64()\n"
            "#endif\n"
            "template <typename W> inline uint2 vgre_rmw64w(device atomic_uint* lk, W w, uint op, uint2 v, uint2 nv, bool sgn) {\n"
            "    uint2 old = uint2(0u);\n"
            "    bool done = false;\n"
            "    while (!done) {\n"
            // (no test-and-test-and-set: a relaxed load of the lock can be served from a cache
            // that does not see the release for a long time — on the CI GPU it turned a 6000-
            // thread kernel into a watchdog timeout; the compare-and-swap reaches the lock word)
            "        if (simd_is_first()) {\n"
            "            uint e = 0u;\n"
            "            if (atomic_compare_exchange_weak_explicit(lk, &e, 1u, memory_order_relaxed, memory_order_relaxed)) {\n"
            "                VGRE_FENCE64();\n"
            "                old = uint2(atomic_load_explicit(w, memory_order_relaxed), atomic_load_explicit(w + 1, memory_order_relaxed));\n"
            "                const uint2 n = vgre_op64w(op, old, v, nv, sgn);\n"
            "                atomic_store_explicit(w, n.x, memory_order_relaxed);\n"
            "                atomic_store_explicit(w + 1, n.y, memory_order_relaxed);\n"
            "                VGRE_FENCE64();\n"
            "                atomic_store_explicit(lk, 0u, memory_order_relaxed);\n"
            "                done = true;\n"
            "            }\n"
            "        }\n"
            "    }\n"
            "    return old;\n"
            "}\n"
            "template <typename W> inline ulong vgre_rmw64(thread const vgre_ctx& ctx, uint li, W w, uint op, ulong v,"
            " ulong nv, bool sgn) {\n"
            "    return as_type<ulong>(vgre_rmw64w(ctx.locks + li, w, op, as_type<uint2>(v), as_type<uint2>(nv), sgn));\n"
            "}\n"
            "template <typename W> inline void vgre_split64(W w, uint op, ulong v) {\n"
            "    const uint lo = uint(v), hi = uint(v >> 32);\n"
            "    if (op == 0) {\n"
            "        const uint o = atomic_fetch_add_explicit(w, lo, memory_order_relaxed);\n"
            "        atomic_fetch_add_explicit(w + 1, hi + (o + lo < o ? 1u : 0u), memory_order_relaxed);\n"
            "    } else if (op == 1) {\n"
            "        const uint o = atomic_fetch_sub_explicit(w, lo, memory_order_relaxed);\n"
            "        atomic_fetch_sub_explicit(w + 1, hi + (o < lo ? 1u : 0u), memory_order_relaxed);\n"
            "    } else if (op == 4) {\n"
            "        atomic_fetch_and_explicit(w, lo, memory_order_relaxed);\n"
            "        atomic_fetch_and_explicit(w + 1, hi, memory_order_relaxed);\n"
            "    } else if (op == 5) {\n"
            "        atomic_fetch_or_explicit(w, lo, memory_order_relaxed);\n"
            "        atomic_fetch_or_explicit(w + 1, hi, memory_order_relaxed);\n"
            "    } else {\n"
            "        atomic_fetch_xor_explicit(w, lo, memory_order_relaxed);\n"
            "        atomic_fetch_xor_explicit(w + 1, hi, memory_order_relaxed);\n"
            "    }\n"
            "}\n"
            "inline ulong vgre_plain64(thread ulong* p, uint op, ulong v, ulong nv, bool sgn) {\n"
            "    const ulong o = *p;\n"
            "    *p = vgre_op64(op, o, v, nv, sgn);\n"
            "    return o;\n"
            "}\n";
    }

private:
    // ── types ────────────────────────────────────────────────────────────────
    std::string scalarName(const Type& t) {
        switch (t.base) {
            case Type::Void:  return "void";
            case Type::Bool:  return "bool";
            case Type::Char:  return t.isUnsigned ? "uchar" : "char";
            case Type::Short: return t.isUnsigned ? "ushort" : "short";
            case Type::Int:   return t.isUnsigned ? "uint" : "int";
            case Type::Long:  return t.isUnsigned ? "ulong" : "long";
            case Type::Float: return "float";
            case Type::Double: reject("double (Metal has no 64-bit floating point)");
            case Type::Half:  return "vgre_half";
            case Type::Struct: ensureStruct(t.structName); return "S_" + sanitize(t.structName);
        }
        reject("unknown type");
    }
    std::string typeName(const Type& t, Sp sp) {
        if (t.isTemplateParam()) reject("an uninstantiated template type");
        if (t.ptr > 1) reject("pointers to pointers");
        if (t.ptr == 1) {
            if (t.base == Type::Void) reject("void pointers");
            return std::string(spName(sp)) + (t.isConst ? " const " : " ") + scalarName(t) + "*";
        }
        return scalarName(t);
    }
    size_t valueBytes(const Type& t) {
        if (t.ptr) return 8;
        if (t.base == Type::Struct) {
            const StructDef* d = m_.findStruct(t.structName);
            if (!d) reject("unknown struct '" + t.structName + "'");
            ensureStruct(t.structName);
            return (size_t)d->size;
        }
        scalarName(t);   // rejects double
        return (size_t)t.elemBytes();
    }

    // A struct with the front-end's layout: explicit padding, size checked by the compiler.
    void ensureStruct(const std::string& name) {
        if (structDone_.count(name)) return;
        const StructDef* d = m_.findStruct(name);
        if (!d) reject("unknown struct '" + name + "'");
        structDone_.insert(name);
        std::string s = "struct S_" + sanitize(name) + " {\n";
        size_t cur = 0;
        int pad = 0;
        for (const auto& mem : d->members) {
            if (mem.type.ptr) reject("a struct with a pointer member ('" + name + "." + mem.name + "')");
            const std::string tn = scalarName(mem.type);   // ensures nested structs first
            if ((size_t)mem.offset > cur)
                s += "    uchar vgre_pad" + std::to_string(pad++) + "[" + std::to_string(mem.offset - cur) + "];\n";
            s += "    " + tn + " m_" + sanitize(mem.name) + ";\n";
            cur = (size_t)mem.offset + valueBytes(mem.type);
        }
        if ((size_t)d->size > cur)
            s += "    uchar vgre_pad" + std::to_string(pad++) + "[" + std::to_string(d->size - cur) + "];\n";
        s += "};\nstatic_assert(sizeof(S_" + sanitize(name) + ") == " + std::to_string(d->size) +
             ", \"struct layout\");\n";
        structs_ += s;
    }

    // ── scopes ───────────────────────────────────────────────────────────────
    void declare(const std::string& n, Var v) { scopes_.back()[n] = std::move(v); }
    const Var* lookup(const std::string& n) const {
        for (auto it = scopes_.rbegin(); it != scopes_.rend(); ++it) {
            auto f = it->find(n);
            if (f != it->end()) return &f->second;
        }
        return nullptr;
    }

    // ── expressions ──────────────────────────────────────────────────────────
    static bool isPtrLike(const EI& e) { return e.t.ptr > 0 || e.dims == 1; }
    // An array operand decays to a pointer to its element.
    static EI decay(EI e) {
        if (e.dims > 1) reject("a multi-dimensional array used as a pointer");
        if (e.dims == 1) { e.dims = 0; e.t.ptr += 1; }
        return e;
    }
    Type valueType(const EI& e) {
        if (e.dims) reject("an array used as a value");
        if (e.dim3) reject("threadIdx/blockIdx/blockDim/gridDim used as a value");
        return e.t;
    }

    static bool isHalf(const Type& t) { return t.base == Type::Half && t.ptr == 0; }
    static bool isHalfValue(const EI& e) { return !e.dims && !e.dim3 && isHalf(e.t); }
    // A value used in arithmetic: a __half is the float it holds.
    static R arith(R v) {
        if (!isHalfValue(v.e)) return v;
        v.s = "vgre_h2f(" + v.s + ")";
        v.e.t = mk(Type::Float);
        return v;
    }
    // The text of `v` converted to `to` where it is stored, passed or returned: to a
    // __half rounded by the codec, from one through its float.
    std::string conv(const R& v, const Type& to) {
        if (to.ptr || to.base == Type::Struct || isPtrLike(v.e)) return v.s;
        const Type from = valueType(v.e);
        if (isHalf(to)) return isHalf(from) ? v.s : "vgre_f2h(" + asFloat(v) + ")";
        if (isHalf(from)) return "vgre_h2f(" + v.s + ")";
        return v.s;
    }

    R intLit(const Expr& e) {
        char b[64];
        R r;
        r.e.t = intLiteralType(e);
        if (e.u64) std::snprintf(b, sizeof b, "((ulong)0x%llxul)", (unsigned long long)e.ival);
        else if (e.wide) std::snprintf(b, sizeof b, "((long)(%lld))", (long long)e.ival);
        else if (e.u32) std::snprintf(b, sizeof b, "((uint)0x%llxu)", (unsigned long long)(uint32_t)e.ival);
        else std::snprintf(b, sizeof b, e.ival < 0 ? "((int)(%lld))" : "%lld", (long long)e.ival);
        r.s = b;
        return r;
    }

    R floatLit(const Expr& e) {
        if (e.wide) reject("a double literal (Metal has no 64-bit floating point; write it with an f suffix)");
        const float f = (float)e.fval;
        if (!std::isfinite(f)) reject("a non-finite float literal");
        char b[64];
        std::snprintf(b, sizeof b, "%.9g", (double)f);
        std::string s = b;
        if (s.find_first_of(".eE") == std::string::npos) s += ".0";
        R r;
        r.s = "(" + s + "f)";
        r.e.t = mk(Type::Float);
        return r;
    }

    R ident(const Expr& e) {
        R r;
        if (e.str == "threadIdx" || e.str == "blockIdx" || e.str == "blockDim" || e.str == "gridDim") {
            r.s = "ctx." + e.str;
            r.e.dim3 = true;
            return r;
        }
        if (e.str == "warpSize") { r.s = "32"; r.e.t = mk(Type::Int); return r; }
        const Var* v = lookup(e.str);
        if (!v) reject("unknown identifier '" + e.str + "' (globals and __constant__ memory are not in the Metal subset)");
        r.s = v->emit;
        r.e.t = v->t;
        r.e.dims = v->dims;
        r.e.sp = v->sp;
        return r;
    }

    R member(const Expr& e) {
        R o = expr(*e.args[0]);
        R r;
        if (o.e.dim3) {
            if (e.str != "x" && e.str != "y" && e.str != "z") reject("unknown member '" + e.str + "' of a built-in index");
            r.s = o.s + "." + e.str;
            r.e.t = mk(Type::Int, true);
            return r;
        }
        if (o.e.dims) reject("member access on an array");
        Type st = o.e.t;
        std::string acc = ".";
        if (st.ptr == 1) { st.ptr = 0; acc = "->"; }
        else if (st.ptr) reject("member access through a pointer to a pointer");
        if (st.base != Type::Struct) reject("member '" + e.str + "' of a non-struct value");
        const StructDef* d = m_.findStruct(st.structName);
        if (!d) reject("unknown struct '" + st.structName + "'");
        const StructMember* mem = d->find(e.str);
        if (!mem) reject("struct '" + st.structName + "' has no member '" + e.str + "'");
        r.s = "(" + o.s + ")" + acc + "m_" + sanitize(e.str);
        r.e.t = mem->type;
        r.e.sp = o.e.sp;
        return r;
    }

    R index(const Expr& e) {
        R b = expr(*e.args[0]);
        R i = expr(*e.args[1]);
        R r;
        r.s = "(" + b.s + ")[" + i.s + "]";
        r.e = b.e;
        if (b.e.dims > 0) r.e.dims = b.e.dims - 1;
        else if (b.e.t.ptr > 0) r.e.t.ptr -= 1;
        else reject("indexing a non-pointer value");
        return r;
    }

    R unary(const Expr& e) {
        const std::string& op = e.str;
        R a = expr(*e.args[0]);
        R r;
        if (op == "&") {
            if (a.e.dims) reject("the address of an array (use its first element)");
            if (a.e.dim3) reject("the address of a built-in index");
            r.s = "(&" + a.s + ")";
            r.e = a.e;
            r.e.t.ptr += 1;
            return r;
        }
        if (op == "*") {
            EI p = decay(a.e);
            if (p.t.ptr == 0) reject("dereferencing a non-pointer value");
            r.s = "(*" + a.s + ")";
            r.e = p;
            r.e.t.ptr -= 1;
            return r;
        }
        if (op == "pre++" || op == "pre--" || op == "post++" || op == "post--") {
            valueType(a.e);
            const std::string o = op.substr(op.size() - 2);
            if (isHalf(a.e.t)) {   // through its float, rounded back
                const std::string d = o == "++" ? "1.0f" : "-1.0f";
                r.s = op[1] == 'r' ? "vgre_hop(&(" + a.s + "), 0, " + d + ")" : "vgre_hpost(&(" + a.s + "), " + d + ")";
                r.e = a.e;
                return r;
            }
            r.s = op[1] == 'r' ? "(" + o + a.s + ")" : "(" + a.s + o + ")";
            r.e = a.e;
            return r;
        }
        a = arith(a);
        const Type t = valueType(a.e);
        if (op == "!") { r.s = "(!" + a.s + ")"; r.e.t = mk(Type::Bool); return r; }
        if (op == "-" || op == "+" || op == "~") {
            if (t.ptr || t.base == Type::Struct) reject("unary " + op + " on a pointer or struct");
            r.s = "(" + op + a.s + ")";
            r.e.t = promote(t);
            return r;
        }
        reject("unary operator '" + op + "'");
    }

    R binary(const Expr& e) {
        const std::string& op = e.str;
        R a = arith(expr(*e.args[0]));
        R b = arith(expr(*e.args[1]));
        R r;
        r.s = "(" + a.s + " " + op + " " + b.s + ")";
        if (op == "&&" || op == "||" || op == "==" || op == "!=" || op == "<" || op == "<=" || op == ">" || op == ">=") {
            if (!isPtrLike(a.e)) valueType(a.e);
            if (!isPtrLike(b.e)) valueType(b.e);
            r.e.t = mk(Type::Bool);
            return r;
        }
        if ((op == "+" || op == "-") && (isPtrLike(a.e) || isPtrLike(b.e))) {
            if (isPtrLike(a.e) && isPtrLike(b.e)) {
                if (op != "-") reject("adding two pointers");
                r.e.t = mk(Type::Long);
                return r;
            }
            r.e = decay(isPtrLike(a.e) ? a.e : b.e);
            return r;
        }
        const Type ta = valueType(a.e), tb = valueType(b.e);
        if (op == "<<" || op == ">>") {
            if (!isIntBase(ta.base) || !isIntBase(tb.base) || ta.ptr || tb.ptr) reject("a shift of a non-integer");
            r.e.t = promote(ta);
            return r;
        }
        r.e.t = common(ta, tb);
        if ((op == "%" || op == "&" || op == "|" || op == "^") && r.e.t.base == Type::Float)
            reject("operator " + op + " on a float");
        return r;
    }

    R assign(const Expr& e) {
        R l = expr(*e.args[0]);
        R v = expr(*e.args[1]);
        if (l.e.dims || l.e.dim3) reject("assignment to an array or built-in index");
        R r;
        r.e = l.e;
        if (isHalf(l.e.t)) {
            if (e.str == "=") { r.s = "(" + l.s + " = " + conv(v, l.e.t) + ")"; return r; }
            static const std::map<std::string, int> kOp = {{"+=", 0}, {"-=", 1}, {"*=", 2}, {"/=", 3}};
            auto it = kOp.find(e.str);
            if (it == kOp.end()) reject("operator " + e.str + " on a __half");
            r.s = "vgre_hop(&(" + l.s + "), " + std::to_string(it->second) + ", " + asFloat(arith(v)) + ")";
            return r;
        }
        if (!isPtrLike(v.e)) v = arith(v);
        r.s = "(" + l.s + " " + e.str + " " + v.s + ")";
        return r;
    }

    R cast(const Expr& e) {
        R a = expr(*e.args[0]);
        const Type& t = e.castType;
        R r;
        if (t.ptr) {
            if (!isPtrLike(a.e)) reject("a cast from an integer to a pointer");
            EI p = decay(a.e);
            r.s = "((" + typeName(t, p.sp) + ")(" + a.s + "))";
            r.e.t = t;
            r.e.sp = p.sp;
            return r;
        }
        const Type from = valueType(a.e);
        if (from.ptr) reject("a cast from a pointer to an integer");
        if (t.base == Type::Struct || from.base == Type::Struct) {
            if (t.base != from.base || t.structName != from.structName) reject("a struct conversion");
            return a;
        }
        if (isHalf(t)) {
            r.s = conv(a, t);
            r.e.t = t;
            r.e.t.isConst = false;
            return r;
        }
        a = arith(a);
        r.s = "((" + typeName(t, Sp::Thread) + ")(" + a.s + "))";
        r.e.t = t;
        r.e.t.isConst = false;
        return r;
    }

    R ternary(const Expr& e) {
        R c = arith(expr(*e.args[0]));
        R a = arith(expr(*e.args[1]));
        R b = arith(expr(*e.args[2]));
        R r;
        r.s = "(" + c.s + " ? " + a.s + " : " + b.s + ")";
        if (isPtrLike(a.e)) { r.e = decay(a.e); return r; }
        if (isPtrLike(b.e)) { r.e = decay(b.e); return r; }
        const Type ta = valueType(a.e), tb = valueType(b.e);
        if (ta.base == Type::Struct || tb.base == Type::Struct) {
            if (ta.structName != tb.structName) reject("?: over different structs");
            r.e.t = ta;
            return r;
        }
        r.e.t = common(ta, tb);
        return r;
    }

    // ── calls ────────────────────────────────────────────────────────────────
    std::vector<R> args(const Expr& e) {
        std::vector<R> v;
        for (const auto& a : e.args) v.push_back(arith(expr(*a)));
        return v;
    }
    std::vector<R> rawArgs(const Expr& e) {
        std::vector<R> v;
        for (const auto& a : e.args) v.push_back(expr(*a));
        return v;
    }
    void arity(const Expr& e, size_t n) {
        if (e.args.size() != n) reject("'" + e.str + "' takes " + std::to_string(n) + " argument(s)");
    }
    std::string asFloat(const R& a) {
        const Type t = valueType(a.e);
        if (t.ptr || t.base == Type::Struct) reject("a pointer or struct where a float is expected");
        if (isHalf(t)) return "vgre_h2f(" + a.s + ")";
        return t.base == Type::Float ? a.s : "float(" + a.s + ")";
    }

    // The atomic object behind `p`: "<space> atomic_int*" or "<space> atomic_uint*".
    std::string atomicPtr(const R& p, Type& elem, bool bits) {
        EI e = decay(p.e);
        if (e.t.ptr != 1) reject("an atomic on a non-pointer");
        elem = e.t;
        elem.ptr = 0;
        elem.isConst = false;
        if (elem.base == Type::Long) reject("64-bit atomics (not in the Metal subset)");
        if (elem.base == Type::Float && !bits) reject("this atomic on a float");
        if (elem.base != Type::Int && elem.base != Type::Float) reject("an atomic on an 8/16-bit or struct value");
        const bool u = bits || elem.isUnsigned;
        return std::string("(") + spName(e.sp) + (u ? " atomic_uint*)(" : " atomic_int*)(") + p.s + ")";
    }

    bool atomic64(const Expr& e, const std::string& an, const std::vector<R>& v, const EI& pe, R& r) {
        static const std::map<std::string, uint32_t> kOps = {
            {"atomicAdd", 0}, {"atomicSub", 1}, {"atomicMin", 2}, {"atomicMax", 3}, {"atomicAnd", 4},
            {"atomicOr", 5}, {"atomicXor", 6}, {"atomicExch", 7}, {"atomicCAS", 8}};
        auto it = kOps.find(an);
        if (it == kOps.end()) reject("'" + e.str + "' on a 64-bit value");
        const uint32_t op = it->second;
        arity(e, op == 8 ? 3 : 2);
        if (pe.t.isConst) reject("an atomic on const memory");
        Type elem = pe.t;
        elem.ptr = 0;
        elem.isConst = false;
        const std::string T = elem.isUnsigned ? "ulong" : "long";
        auto bits = [&](const R& x) { return "as_type<ulong>((" + T + ")(" + x.s + "))"; };
        const std::string val = bits(v[1]), nv = op == 8 ? bits(v[2]) : std::string("0ul");
        const std::string sgn = elem.isUnsigned ? "false" : "true";
        const std::string tail = std::to_string(op) + "u, " + val + ", " + nv + ", " + sgn + ")";
        r.e.t = elem;
        if (pe.sp == Sp::Thread) {   // per-thread memory: no other thread sees it
            r.s = "as_type<" + T + ">(vgre_plain64((thread ulong*)(" + v[0].s + "), " + tail + ")";
            return true;
        }
        const std::string words = std::string("(") + spName(pe.sp) + " atomic_uint*)(" + v[0].s + ")";
        if (!lockAll64_ && discarded_ == &e && (op <= 1 || (op >= 4 && op <= 6))) {
            usedSplit64_ = true;
            r.s = "vgre_split64(" + words + ", " + std::to_string(op) + "u, " + val + ")";
            r.e.t = mk(Type::Void);
            return true;
        }
        usedLocked64_ = true;
        const std::string li = pe.sp == Sp::Device
            ? "vgre_lock_dev(ctx, (device const uchar*)(" + v[0].s + "))" : std::string("vgre_lock_grp(ctx)");
        r.s = "as_type<" + T + ">(vgre_rmw64(ctx, " + li + ", " + words + ", " + tail + ")";
        return true;
    }

    bool builtin(const Expr& e, R& r) {
        const std::string& n = e.str;
        // atomics (the _block / _system scopes are the same on one GPU)
        std::string an = n;
        for (const char* suf : {"_block", "_system"}) {
            const size_t L = std::strlen(suf);
            if (an.size() > L && an.compare(an.size() - L, L, suf) == 0 && an.rfind("atomic", 0) == 0) an.resize(an.size() - L);
        }
        if (an.rfind("atomic", 0) == 0) {
            static const std::map<std::string, std::string> kInt = {
                {"atomicAdd", "atomic_fetch_add_explicit"}, {"atomicSub", "atomic_fetch_sub_explicit"},
                {"atomicMin", "atomic_fetch_min_explicit"}, {"atomicMax", "atomic_fetch_max_explicit"},
                {"atomicAnd", "atomic_fetch_and_explicit"}, {"atomicOr", "atomic_fetch_or_explicit"},
                {"atomicXor", "atomic_fetch_xor_explicit"}, {"atomicExch", "atomic_exchange_explicit"}};
            auto v = args(e);
            Type elem;
            {
                const EI pe = decay(v[0].e);
                if (pe.t.ptr == 1 && pe.t.base == Type::Long) return atomic64(e, an, v, pe, r);
            }
            if (an == "atomicCAS") {
                arity(e, 3);
                const std::string p = atomicPtr(v[0], elem, false);
                if (elem.base == Type::Float) reject("atomicCAS on a float");
                const std::string t = elem.isUnsigned ? "uint" : "int";
                r.s = "vgre_atomic_cas(" + p + ", (" + t + ")(" + v[1].s + "), (" + t + ")(" + v[2].s + "))";
                r.e.t = elem;
                return true;
            }
            if (an == "atomicInc" || an == "atomicDec") {
                arity(e, 2);
                const std::string p = atomicPtr(v[0], elem, false);
                if (elem.base != Type::Int || !elem.isUnsigned) reject(an + " on a non-unsigned value");
                r.s = std::string(an == "atomicInc" ? "vgre_atomic_inc(" : "vgre_atomic_dec(") + p + ", (uint)(" + v[1].s + "))";
                r.e.t = elem;
                return true;
            }
            auto it = kInt.find(an);
            if (it == kInt.end()) reject("'" + n + "' is not in the Metal subset");
            arity(e, 2);
            {   // floats: add and exchange through the bits
                EI pe = decay(v[0].e);
                if (pe.t.ptr == 1 && pe.t.base == Type::Float) {
                    const std::string p = atomicPtr(v[0], elem, true);
                    if (an == "atomicAdd") r.s = "vgre_atomic_fadd(" + p + ", " + asFloat(v[1]) + ")";
                    else if (an == "atomicExch")
                        r.s = "as_type<float>(atomic_exchange_explicit(" + p + ", as_type<uint>(" + asFloat(v[1]) +
                              "), memory_order_relaxed))";
                    else reject(an + " on a float");
                    r.e.t = mk(Type::Float);
                    return true;
                }
            }
            const std::string p = atomicPtr(v[0], elem, false);
            const std::string t = elem.isUnsigned ? "uint" : "int";
            r.s = it->second + "(" + p + ", (" + t + ")(" + v[1].s + "), memory_order_relaxed)";
            r.e.t = elem;
            return true;
        }
        if (warpBuiltin(e, r)) { warp_ = true; return true; }
        if (n == "printf") { r = printfCall(e); return true; }
        if (n == "__syncthreads") {
            arity(e, 0);
            r.s = "threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup)";
            r.e.t = mk(Type::Void);
            return true;
        }
        if (halfBuiltin(e, r)) return true;
        // float math: f-suffixed and unsuffixed spellings, and the __ fast intrinsics
        struct M { const char* msl; int n; };
        static const std::map<std::string, M> kMath = {
            {"sqrt", {"precise::sqrt", 1}}, {"rsqrt", {"precise::rsqrt", 1}}, {"exp", {"precise::exp", 1}},
            {"exp2", {"precise::exp2", 1}}, {"exp10", {"precise::exp10", 1}}, {"log", {"precise::log", 1}},
            {"log2", {"precise::log2", 1}}, {"log10", {"precise::log10", 1}}, {"pow", {"precise::pow", 2}},
            {"sin", {"precise::sin", 1}}, {"cos", {"precise::cos", 1}}, {"tan", {"precise::tan", 1}},
            {"asin", {"precise::asin", 1}}, {"acos", {"precise::acos", 1}}, {"atan", {"precise::atan", 1}},
            {"atan2", {"precise::atan2", 2}}, {"sinh", {"precise::sinh", 1}}, {"cosh", {"precise::cosh", 1}},
            {"tanh", {"precise::tanh", 1}}, {"asinh", {"precise::asinh", 1}}, {"acosh", {"precise::acosh", 1}},
            {"atanh", {"precise::atanh", 1}}, {"fmod", {"precise::fmod", 2}},
            {"floor", {"floor", 1}}, {"ceil", {"ceil", 1}}, {"round", {"round", 1}}, {"trunc", {"trunc", 1}},
            {"rint", {"rint", 1}}, {"fabs", {"fabs", 1}}, {"fmin", {"fmin", 2}}, {"fmax", {"fmax", 2}},
            {"fma", {"fma", 3}}, {"copysign", {"copysign", 2}}, {"fdim", {"fdim", 2}}};
        std::string mn = n;
        if (mn == "__expf" || mn == "__logf" || mn == "__sinf" || mn == "__cosf" || mn == "__tanf" ||
            mn == "__powf" || mn == "__exp10f" || mn == "__log2f" || mn == "__log10f")
            mn = mn.substr(2);
        auto mi = kMath.find(mn);
        if (mi == kMath.end() && mn.size() > 1 && mn.back() == 'f') mi = kMath.find(mn.substr(0, mn.size() - 1));
        if (mi != kMath.end()) {
            arity(e, (size_t)mi->second.n);
            auto v = args(e);
            r.s = std::string(mi->second.msl) + "(";
            for (size_t i = 0; i < v.size(); ++i) r.s += (i ? ", " : "") + asFloat(v[i]);
            r.s += ")";
            r.e.t = mk(Type::Float);
            return true;
        }
        if (n == "__fdividef" || n == "fdividef") {
            arity(e, 2);
            auto v = args(e);
            r.s = "(" + asFloat(v[0]) + " / " + asFloat(v[1]) + ")";
            r.e.t = mk(Type::Float);
            return true;
        }
        if (n == "isnan" || n == "isinf" || n == "isfinite" || n == "signbit") {
            arity(e, 1);
            auto v = args(e);
            r.s = n + "(" + asFloat(v[0]) + ")";
            r.e.t = mk(Type::Bool);
            return true;
        }
        if (n == "min" || n == "max" || n == "umin" || n == "umax" || n == "llmin" || n == "llmax" ||
            n == "ullmin" || n == "ullmax") {
            arity(e, 2);
            auto v = args(e);
            Type t = common(valueType(v[0].e), valueType(v[1].e));
            if (n[0] == 'u') t = mk(Type::Int, true);
            if (n.rfind("ll", 0) == 0) t = mk(Type::Long);
            if (n.rfind("ull", 0) == 0) t = mk(Type::Long, true);
            const bool mx = n.find("max") != std::string::npos;
            const std::string tn = scalarName(t);
            r.s = (t.base == Type::Float ? (mx ? "fmax(" : "fmin(") : (mx ? "max(" : "min(")) +
                  tn + "(" + v[0].s + "), " + tn + "(" + v[1].s + "))";
            r.e.t = t;
            return true;
        }
        if (n == "abs" || n == "labs" || n == "llabs") {
            arity(e, 1);
            auto v = args(e);
            Type t = promote(valueType(v[0].e));
            if (n != "abs") t = mk(Type::Long);
            if (t.base == Type::Float) r.s = "fabs(" + v[0].s + ")";
            else r.s = "((" + scalarName(t) + ")abs(" + scalarName(t) + "(" + v[0].s + ")))";
            r.e.t = t;
            return true;
        }
        struct B { const char* pre; const char* post; Type t; };
        static const std::map<std::string, B> kBits = {
            {"__popc", {"int(popcount(uint(", ")))", mk(Type::Int)}},
            {"__popcll", {"int(popcount(ulong(", ")))", mk(Type::Int)}},
            {"__clz", {"int(clz(int(", ")))", mk(Type::Int)}},
            {"__clzll", {"int(clz(long(", ")))", mk(Type::Int)}},
            {"__ffs", {"vgre_ffs(int(", "))", mk(Type::Int)}},
            {"__ffsll", {"vgre_ffsll(long(", "))", mk(Type::Int)}},
            {"__brev", {"reverse_bits(uint(", "))", mk(Type::Int, true)}},
            {"__brevll", {"reverse_bits(ulong(", "))", mk(Type::Long, true)}},
            {"__float_as_int", {"as_type<int>(float(", "))", mk(Type::Int)}},
            {"__float_as_uint", {"as_type<uint>(float(", "))", mk(Type::Int, true)}},
            {"__int_as_float", {"as_type<float>(int(", "))", mk(Type::Float)}},
            {"__uint_as_float", {"as_type<float>(uint(", "))", mk(Type::Float)}}};
        auto bi = kBits.find(n);
        if (bi != kBits.end()) {
            arity(e, 1);
            auto v = args(e);
            r.s = std::string(bi->second.pre) + v[0].s + bi->second.post;
            r.e.t = bi->second.t;
            return true;
        }
        struct H { const char* t; Type rt; };
        static const std::map<std::string, H> kHi = {
            {"__mulhi", {"int", mk(Type::Int)}}, {"__umulhi", {"uint", mk(Type::Int, true)}},
            {"__mul64hi", {"long", mk(Type::Long)}}, {"__umul64hi", {"ulong", mk(Type::Long, true)}}};
        auto hi = kHi.find(n);
        if (hi != kHi.end()) {
            arity(e, 2);
            auto v = args(e);
            const std::string t = hi->second.t;
            r.s = "mulhi(" + t + "(" + v[0].s + "), " + t + "(" + v[1].s + "))";
            r.e.t = hi->second.rt;
            return true;
        }
        return false;
    }

    // The __half intrinsics the CPU tiers offer: computed in float (MSL's precise math,
    // fast math off) and rounded to half by the codec, as the CPU tiers and the Vulkan tier.
    bool halfBuiltin(const Expr& e, R& r) {
        const std::string& n = e.str;
        auto H = [&](const std::string& f) { r.s = "vgre_f2h(" + f + ")"; r.e.t = mk(Type::Half); return true; };
        auto F = [](float k) {
            char b[48];
            std::snprintf(b, sizeof b, "%.9gf", (double)k);
            return std::string(b);
        };
        if (n == "__float2half" || n == "__float2half_rn") { arity(e, 1); return H(asFloat(args(e)[0])); }
        if (n == "__half2float") {
            arity(e, 1);
            r.s = asFloat(args(e)[0]);
            r.e.t = mk(Type::Float);
            return true;
        }
        static const std::map<std::string, std::string> kBin = {
            {"__hadd", "+"}, {"__hsub", "-"}, {"__hmul", "*"}, {"__hdiv", "/"}};
        if (auto it = kBin.find(n); it != kBin.end()) {
            arity(e, 2);
            auto v = args(e);
            return H("(" + asFloat(v[0]) + " " + it->second + " " + asFloat(v[1]) + ")");
        }
        if (n == "__hmax" || n == "__hmin") {
            arity(e, 2);
            auto v = args(e);
            return H(std::string(n == "__hmax" ? "fmax(" : "fmin(") + asFloat(v[0]) + ", " + asFloat(v[1]) + ")");
        }
        static const std::map<std::string, std::string> kCmp = {
            {"__heq", "=="}, {"__hne", "!="}, {"__hlt", "<"}, {"__hle", "<="}, {"__hgt", ">"}, {"__hge", ">="}};
        if (auto it = kCmp.find(n); it != kCmp.end()) {
            arity(e, 2);
            auto v = args(e);
            r.s = "(" + asFloat(v[0]) + " " + it->second + " " + asFloat(v[1]) + ")";
            r.e.t = mk(Type::Bool);
            return true;
        }
        if (n == "__hfma") {
            arity(e, 3);
            auto v = args(e);
            return H("fma(" + asFloat(v[0]) + ", " + asFloat(v[1]) + ", " + asFloat(v[2]) + ")");
        }
        static const std::map<std::string, std::string> kOne = {
            {"hsqrt", "precise::sqrt"}, {"hrsqrt", "precise::rsqrt"}, {"__habs", "fabs"}, {"hceil", "ceil"},
            {"hfloor", "floor"}, {"htrunc", "trunc"}, {"hrint", "rint"}, {"hexp2", "precise::exp2"},
            {"hlog2", "precise::log2"}, {"hsin", "precise::sin"}, {"hcos", "precise::cos"}};
        if (n == "__hneg" || n == "hrcp" || n == "hexp" || n == "hexp10" || n == "hlog" || n == "hlog10" || kOne.count(n)) {
            arity(e, 1);
            const std::string x = asFloat(args(e)[0]);
            if (n == "__hneg") return H("(-" + x + ")");
            if (n == "hrcp") return H("(1.0f / " + x + ")");
            // exp(x) = exp2(x · log2 e), log(x) = log2(x) · ln 2, … as the CPU tiers compute them
            if (n == "hexp" || n == "hexp10")
                return H("precise::exp2(" + x + " * " + F(n == "hexp" ? 1.4426950408889634f : 3.3219280948873623f) + ")");
            if (n == "hlog" || n == "hlog10")
                return H("(precise::log2(" + x + ") * " + F(n == "hlog" ? 0.6931471805599453f : 0.3010299956639812f) + ")");
            return H(kOne.at(n) + "(" + x + ")");
        }
        return false;
    }

    // Device printf: a function per call reserves the record's words with an atomic add on
    // the buffer's count and, when the record fits, writes the call's index + 1 and the
    // argument words (a record that does not fit is dropped whole, as CUDA drops output past
    // its FIFO); the host formats the records after the launch with the CPU tiers' printf.
    // Arguments are promoted as C variadics promote them (to int, unsigned, 64-bit, and
    // float or __half sent as the float's bits, widened to double on the host); a string
    // literal stays on the host.
    R printfCall(const Expr& e) {
        if (e.args.empty() || e.args[0]->kind != Expr::StrLit)
            reject("printf needs a string-literal format as its first argument");
        common::DevicePrintfCall pc;
        pc.fmt = e.args[0]->str;
        std::string params, words, call;
        int nw = 0, na = 0;
        for (size_t i = 1; i < e.args.size(); ++i) {
            const Expr& a = *e.args[i];
            if (a.kind == Expr::StrLit) {
                pc.kinds.push_back(7);
                pc.literals.push_back(a.str);
                continue;
            }
            const R v = arith(expr(a));   // a __half: its float value, as on the CPU tiers
            if (isPtrLike(v.e)) reject("printf of a pointer (a GPU buffer offset, not an address)");
            const Type t = valueType(v.e);
            if (t.base == Type::Struct) reject("printf of a struct");
            const std::string an = "a" + std::to_string(na++);
            std::string pt;
            auto word = [&](const std::string& w) {
                words += "        atomic_store_explicit(r + " + std::to_string(++nw) + ", " + w + ", memory_order_relaxed);\n";
            };
            if (t.base == Type::Float) {
                pc.kinds.push_back(4);
                pt = "float";
                word("as_type<uint>(" + an + ")");
            } else if (t.base == Type::Long) {
                pc.kinds.push_back(t.isUnsigned ? 3 : 2);
                pt = t.isUnsigned ? "ulong" : "long";
                word("uint(as_type<ulong>(" + an + "))");
                word("uint(as_type<ulong>(" + an + ") >> 32)");
            } else if (t.base == Type::Int && t.isUnsigned) {
                pc.kinds.push_back(1);
                pt = "uint";
                word(an);
            } else if (isIntBase(t.base)) {   // bool, char, short (either signedness), int: int
                pc.kinds.push_back(0);
                pt = "int";
                word("as_type<uint>(" + an + ")");
            } else {
                reject("printf of a value of this type");
            }
            params += ", " + pt + " " + an;
            call += ", (" + pt + ")(" + v.s + ")";
        }
        const size_t idx = out_->printfs.size();
        const std::string f = "vgre_printf" + std::to_string(idx);
        const std::string n = std::to_string(nw + 1) + "u";
        printfFns_ += "inline int " + f + "(device atomic_uint* pf" + params + ") {\n"
                      "    const uint base = atomic_fetch_add_explicit(pf, " + n + ", memory_order_relaxed);\n"
                      "    const uint cap = atomic_load_explicit(pf + 1, memory_order_relaxed);\n"
                      "    if (base <= cap && " + n + " <= cap - base) {\n"
                      "        device atomic_uint* r = pf + 2 + base;\n"
                      "        atomic_store_explicit(r, " + std::to_string(idx + 1) + "u, memory_order_relaxed);\n" +
                      words + "    }\n"
                      "    return " + std::to_string(pc.kinds.size()) + ";\n"
                      "}\n";
        out_->printfs.push_back(std::move(pc));
        R r;
        r.s = f + "(ctx.pf" + call + ")";
        r.e.t = mk(Type::Int);
        return r;
    }

    // Warp intrinsics as SIMD-group functions (Apple GPUs run 32-wide SIMD-groups, formed
    // from consecutive linear thread indices like CUDA warps; the host checks the width).
    bool warpBuiltin(const Expr& e, R& r) {
        const std::string& n = e.str;
        auto scalar32 = [&](const R& v) {
            const Type t = valueType(v.e);
            if (t.ptr || (t.base != Type::Int && t.base != Type::Float))
                reject("'" + n + "' on a value that is not a 32-bit int or float");
            Type u = t;
            u.isConst = false;
            return u;
        };
        if (n == "__shfl_sync" || n == "__shfl_up_sync" || n == "__shfl_down_sync" || n == "__shfl_xor_sync") {
            if (e.args.size() != 3 && e.args.size() != 4) reject("'" + n + "' takes 3 or 4 arguments");
            auto v = args(e);
            const Type t = scalar32(v[1]);
            const std::string w = e.args.size() == 4 ? "(uint)(" + v[3].s + ")" : std::string("32u");
            const std::string f = n == "__shfl_sync" ? "vgre_shfl" : n == "__shfl_up_sync" ? "vgre_shfl_up"
                                : n == "__shfl_down_sync" ? "vgre_shfl_down" : "vgre_shfl_xor";
            r.s = f + "((" + scalarName(t) + ")(" + v[1].s + "), (uint)(" + v[2].s + "), " + w + ", ctx.lane)";
            r.e.t = t;
            return true;
        }
        if (n == "__ballot_sync") {
            arity(e, 2);
            auto v = args(e);
            r.s = "(uint(static_cast<simd_vote::vote_t>(simd_ballot(bool(" + v[1].s + ")))) & (uint)(" + v[0].s + "))";
            r.e.t = mk(Type::Int, true);
            return true;
        }
        if (n == "__any_sync" || n == "__all_sync") {
            arity(e, 2);
            auto v = args(e);
            r.s = std::string(n == "__any_sync" ? "int(simd_any(bool(" : "int(simd_all(bool(") + v[1].s + ")))";
            r.e.t = mk(Type::Int);
            return true;
        }
        if (n == "__activemask") {
            arity(e, 0);
            r.s = "vgre_activemask()";
            r.e.t = mk(Type::Int, true);
            return true;
        }
        if (n == "__match_any_sync" || n == "__match_all_sync") {
            const bool all = n == "__match_all_sync";
            arity(e, all ? 3 : 2);
            auto v = args(e);
            Type t = valueType(v[1].e);
            if (t.ptr || (t.base != Type::Int && t.base != Type::Float && t.base != Type::Long))
                reject("'" + n + "' on a value that is not a 32-bit int, float or 64-bit int");
            t.isConst = false;
            const std::string bits = std::string(t.base == Type::Long ? "as_type<uint2>" : "as_type<uint>") +
                                     "((" + scalarName(t) + ")(" + v[1].s + "))";
            if (all) {
                const Type pt = valueType(v[2].e);
                if (pt.ptr != 1 || pt.base != Type::Int || pt.isUnsigned || pt.isConst)
                    reject("'__match_all_sync' whose predicate is not an int*");
            }
            r.s = std::string(all ? "vgre_match_all(" : "vgre_match_any(") + "(uint)(" + v[0].s + "), " + bits +
                  (all ? ", " + v[2].s : std::string()) + ")";
            r.e.t = mk(Type::Int, true);
            return true;
        }
        if (n == "__syncwarp") {
            if (e.args.size() > 1) reject("'__syncwarp' takes at most 1 argument");
            args(e);
            r.s = "simdgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup)";
            r.e.t = mk(Type::Void);
            return true;
        }
        static const std::map<std::string, std::string> kReduce = {
            {"__reduce_add_sync", "simd_sum"}, {"__reduce_min_sync", "simd_min"}, {"__reduce_max_sync", "simd_max"},
            {"__reduce_and_sync", "simd_and"}, {"__reduce_or_sync", "simd_or"}, {"__reduce_xor_sync", "simd_xor"}};
        auto it = kReduce.find(n);
        if (it != kReduce.end()) {
            arity(e, 2);
            auto v = args(e);
            const Type t = scalar32(v[1]);
            if (t.base != Type::Int) reject("'" + n + "' on a float");
            const bool bitwise = n == "__reduce_and_sync" || n == "__reduce_or_sync" || n == "__reduce_xor_sync";
            const Type rt = bitwise ? mk(Type::Int, true) : t;
            r.s = it->second + "((" + scalarName(rt) + ")(" + v[1].s + "))";
            r.e.t = rt;
            return true;
        }
        return false;
    }

    // make_float4(…), make_int2(…), …: a constructor function per vector type used.
    R maker(const Expr& e) {
        const std::string sn = e.str.substr(5);
        const StructDef* d = m_.findStruct(sn);
        if (!d) reject("unknown constructor '" + e.str + "'");
        if (e.args.size() != d->members.size()) reject("'" + e.str + "' takes " + std::to_string(d->members.size()) + " arguments");
        ensureStruct(sn);
        const std::string S = "S_" + sanitize(sn), f = "vgre_make_" + sanitize(sn);
        if (makerDone_.insert(sn).second) {
            std::string s = "inline " + S + " " + f + "(";
            for (size_t i = 0; i < d->members.size(); ++i)
                s += (i ? ", " : "") + scalarName(d->members[i].type) + " a" + std::to_string(i);
            s += ") {\n    " + S + " r;\n";
            for (size_t i = 0; i < d->members.size(); ++i)
                s += "    r.m_" + sanitize(d->members[i].name) + " = a" + std::to_string(i) + ";\n";
            s += "    return r;\n}\n";
            makers_ += s;
        }
        auto v = rawArgs(e);
        R r;
        r.s = f + "(";
        for (size_t i = 0; i < v.size(); ++i) { valueType(v[i].e); r.s += (i ? ", " : "") + conv(v[i], d->members[i].type); }
        r.s += ")";
        r.e.t = mk(Type::Struct);
        r.e.t.structName = sn;
        return r;
    }

    const Kernel* findHelper(const std::string& n) const {
        for (const auto& k : m_.kernels)
            if (k->name == n && k->tparams.empty() && k->isDeviceCallable()) return k.get();
        return nullptr;
    }

    R call(const Expr& e) {
        R r;
        if (builtin(e, r)) return r;
        if (const Kernel* f = findHelper(e.str)) {
            if (e.args.size() != f->params.size()) reject("wrong argument count calling '" + e.str + "'");
            auto v = rawArgs(e);
            std::vector<Sp> spaces;
            for (size_t i = 0; i < v.size(); ++i) {
                if (f->params[i].type.ptr) {
                    if (isPtrLike(v[i].e)) spaces.push_back(decay(v[i].e).sp);
                    else spaces.push_back(Sp::Device);   // a null pointer constant
                } else {
                    valueType(v[i].e);
                }
            }
            r.s = instantiate(*f, spaces) + "(ctx";
            for (size_t i = 0; i < v.size(); ++i) r.s += ", " + conv(v[i], f->params[i].type);
            r.s += ")";
            r.e.t = f->returnType;
            return r;
        }
        if (e.str.rfind("make_", 0) == 0) return maker(e);
        reject("call to '" + e.str + "' (not in the Metal subset)");
    }

    // One instance of a __device__ helper per combination of pointer-argument spaces.
    std::string instantiate(const Kernel& f, const std::vector<Sp>& spaces) {
        std::string key = f.name + "|";
        for (Sp s : spaces) key += spCode(s);
        auto it = helpers_.find(key);
        if (it != helpers_.end()) {
            if (!it->second.first) reject("recursion ('" + f.name + "'; Metal has no recursive functions)");
            return it->second.second;
        }
        std::string name = "f_" + sanitize(f.name);
        if (!spaces.empty()) { name += "_"; for (Sp s : spaces) name += spCode(s); }
        helpers_[key] = {false, name};

        if (f.returnType.ptr) reject("a __device__ helper returning a pointer");
        // generate with a fresh function state
        auto savedScopes = std::move(scopes_);
        const bool savedKernel = inKernel_;
        const Type savedRet = retType_;
        scopes_.assign(1, {});
        inKernel_ = false;
        retType_ = f.returnType;
        std::string sig = typeName(f.returnType, Sp::Thread) + " " + name + "(thread const vgre_ctx& ctx";
        size_t pi = 0;
        for (const Param& p : f.params) {
            const std::string vn = "v_" + sanitize(p.name);
            Sp sp = Sp::Thread;
            if (p.type.ptr) sp = spaces[pi++];
            sig += ", " + typeName(p.type, sp) + " " + vn;
            declare(p.name, Var{vn, p.type, 0, sp});
        }
        sig += ")";
        std::string body;
        for (const auto& s : f.body) stmt(*s, body, 1);
        protos_ += sig + ";\n";
        bodies_ += sig + " {\n" + body + "}\n";
        scopes_ = std::move(savedScopes);
        inKernel_ = savedKernel;
        retType_ = savedRet;
        helpers_[key].first = true;
        return name;
    }

    R expr(const Expr& e) {
        switch (e.kind) {
            case Expr::IntLit:   return intLit(e);
            case Expr::FloatLit: return floatLit(e);
            case Expr::Ident:    return ident(e);
            case Expr::Member:   return member(e);
            case Expr::Index:    return index(e);
            case Expr::Unary:    return unary(e);
            case Expr::Binary:   return binary(e);
            case Expr::Assign:   return assign(e);
            case Expr::Call:     return call(e);
            case Expr::Cast:     return cast(e);
            case Expr::Ternary:  return ternary(e);
            case Expr::StrLit:   reject("a string literal outside printf");
        }
        reject("unknown expression");
    }

    // ── statements ───────────────────────────────────────────────────────────
    static std::string ind(int d) { return std::string((size_t)d * 4, ' '); }

    // A declaration's text without the trailing ';' (also used in for-headers).
    std::string varDecl(const Stmt& s) {
        const std::string vn = "v_" + sanitize(s.name);
        if (s.isShared) {
            if (!inKernel_) reject("__shared__ in a __device__ helper (Metal declares threadgroup memory in the kernel)");
            if (s.expr) reject("an initialised __shared__ variable");
            if (s.isExternShared) {
                dynShared_ = true;
                Type pt = s.type;
                pt.ptr += 1;
                const std::string t = typeName(pt, Sp::Threadgroup);
                declare(s.name, Var{vn, pt, 0, Sp::Threadgroup});
                return t + " " + vn + " = (" + t + ")vgre_dynsmem";
            }
            if (s.type.ptr) reject("a __shared__ pointer");
            const std::string hn = "vgre_sh" + std::to_string(sharedCount_++) + "_" + sanitize(s.name);
            std::string d = "    threadgroup " + scalarName(s.type) + " " + hn;
            for (int dim : s.arrayDims) d += "[" + std::to_string(dim) + "]";
            hoisted_ += d + ";\n";
            declare(s.name, Var{hn, s.type, (int)s.arrayDims.size(), Sp::Threadgroup});
            return std::string();
        }
        if (!s.arrayDims.empty()) {
            if (s.expr) reject("an array initialiser");
            if (s.type.ptr) reject("an array of pointers");
            std::string d = scalarName(s.type) + " " + vn;
            for (int dim : s.arrayDims) d += "[" + std::to_string(dim) + "]";
            declare(s.name, Var{vn, s.type, (int)s.arrayDims.size(), Sp::Thread});
            return d;
        }
        if (s.type.ptr) {
            if (!s.expr) reject("a pointer declared without an initialiser");
            R init = expr(*s.expr);
            Sp sp = Sp::Device;   // a null pointer constant
            if (isPtrLike(init.e)) sp = decay(init.e).sp;
            const std::string t = typeName(s.type, sp);
            declare(s.name, Var{vn, s.type, 0, sp});
            return t + " " + vn + " = " + init.s;
        }
        std::string d = typeName(s.type, Sp::Thread) + " " + vn;
        if (s.expr) {
            R init = expr(*s.expr);
            valueType(init.e);
            d += " = " + conv(init, s.type);
        }
        declare(s.name, Var{vn, s.type, 0, Sp::Thread});
        return d;
    }

    void scoped(const std::vector<StmtPtr>& b, std::string& out, int d) {
        scopes_.emplace_back();
        out += ind(d - 1) + "{\n";
        for (const auto& s : b) stmt(*s, out, d);
        out += ind(d - 1) + "}\n";
        scopes_.pop_back();
    }

    // `(x)` → `x` when the outer parentheses enclose the whole text (no `if ((a == b))`).
    static std::string bare(const std::string& s) {
        if (s.size() < 2 || s.front() != '(' || s.back() != ')') return s;
        int depth = 0;
        for (size_t i = 0; i + 1 < s.size(); ++i) {
            depth += s[i] == '(' ? 1 : s[i] == ')' ? -1 : 0;
            if (depth == 0) return s;   // the first '(' closes before the end
        }
        return s.substr(1, s.size() - 2);
    }

    std::string cond(const Expr& e) {
        R c = expr(e);
        if (!isPtrLike(c.e)) { valueType(c.e); c = arith(c); }
        return bare(c.s);
    }

    void stmt(const Stmt& s, std::string& out, int d) {
        switch (s.kind) {
            case Stmt::VarDecl: {
                const std::string t = varDecl(s);
                if (!t.empty()) out += ind(d) + t + ";\n";
                return;
            }
            case Stmt::ExprStmt:
                if (s.expr) {
                    discarded_ = s.expr.get();   // an atomic here has its value unused
                    const std::string t = bare(expr(*s.expr).s);
                    discarded_ = nullptr;
                    out += ind(d) + t + ";\n";
                }
                return;
            case Stmt::If:
                out += ind(d) + "if (" + cond(*s.expr) + ")\n";
                scoped(s.body, out, d + 1);
                if (!s.elseBody.empty()) {
                    out += ind(d) + "else\n";
                    scoped(s.elseBody, out, d + 1);
                }
                return;
            case Stmt::While:
                out += ind(d) + "while (" + cond(*s.expr) + ")\n";
                scoped(s.body, out, d + 1);
                return;
            case Stmt::DoWhile: {
                out += ind(d) + "do\n";
                scoped(s.body, out, d + 1);
                out += ind(d) + "while (" + cond(*s.expr) + ");\n";
                return;
            }
            case Stmt::For: {
                // { init; for (; cond; incr) body } — the same scoping and `continue` target
                scopes_.emplace_back();
                out += ind(d) + "{\n";
                if (s.forInit) stmt(*s.forInit, out, d + 1);
                const std::string c = s.forCond ? cond(*s.forCond) : std::string();
                const std::string inc = s.forIncr ? expr(*s.forIncr).s : std::string();
                out += ind(d + 1) + "for (; " + c + "; " + inc + ")\n";
                scoped(s.body, out, d + 2);
                out += ind(d) + "}\n";
                scopes_.pop_back();
                return;
            }
            case Stmt::Switch: {
                R v = expr(*s.expr);
                const Type t = valueType(v.e);
                if (t.ptr || t.base == Type::Struct || t.base == Type::Float || t.base == Type::Half)
                    reject("switch on a non-integer");
                out += ind(d) + "switch (" + v.s + ")\n";
                scoped(s.body, out, d + 1);
                return;
            }
            case Stmt::Case:
                out += ind(d - 1) + "case " + expr(*s.expr).s + ":\n";
                return;
            case Stmt::Default:
                out += ind(d - 1) + "default:\n";
                return;
            case Stmt::Block: {
                // `T a = …, b = …;` parses as a block of declarations that belong to the
                // enclosing scope (as on the other tiers); any other block opens a scope.
                bool declGroup = !s.body.empty();
                for (const auto& c : s.body) declGroup &= c->kind == Stmt::VarDecl;
                if (declGroup) { for (const auto& c : s.body) stmt(*c, out, d); }
                else scoped(s.body, out, d + 1);
                return;
            }
            case Stmt::Return:
                if (s.expr) {
                    if (retType_.base == Type::Void && !retType_.ptr) reject("returning a value from a void function");
                    R v = expr(*s.expr);
                    valueType(v.e);
                    out += ind(d) + "return " + conv(v, retType_) + ";\n";
                } else {
                    out += ind(d) + "return;\n";
                }
                return;
            case Stmt::Break: out += ind(d) + "break;\n"; return;
            case Stmt::Continue: out += ind(d) + "continue;\n"; return;
            case Stmt::Empty: return;
        }
        reject("unknown statement");
    }
};

}  // namespace

bool emitMsl(const Module& m, const Kernel& k, MslKernel& out, std::string& err) {
    out = MslKernel{};
    try {
        Gen g(m);
        g.run(k, out);
        if (g.usedSplit64() && g.usedLocked64()) {   // both kinds: every 64-bit atomic under the lock
            out = MslKernel{};
            Gen all(m, /*lockAll64=*/true);
            all.run(k, out);
        }
        return true;
    } catch (const Reject& r) {
        err = std::string("outside the Metal subset: ") + r.what();
        out = MslKernel{};
        return false;
    }
}

}  // namespace frontend
}  // namespace compiler
}  // namespace vgre
