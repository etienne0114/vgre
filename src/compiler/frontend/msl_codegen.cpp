// CUDA-C AST → Metal Shading Language source (see msl_codegen.h).
#include "vgre/compiler/frontend/msl_codegen.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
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
        const std::set<std::string> texNames = fetchParams(k, false), surfNames = fetchParams(k, true);
        for (const Param& p : k.params) {
            MslParam mp;
            const std::string name = "v_" + sanitize(p.name);
            if (p.type.isTemplateParam()) reject("an uninstantiated template parameter");
            if (texNames.count(p.name) || surfNames.count(p.name)) {
                const bool surf = surfNames.count(p.name) > 0;
                if (surf && texNames.count(p.name)) reject("'" + p.name + "' used as both a texture and a surface");
                if (p.type.ptr || p.type.base != Type::Long)
                    reject("'" + p.name + "' must be a cudaTextureObject_t / cudaSurfaceObject_t parameter");
                mp.texture = !surf;
                mp.surface = surf;
                mp.buffer = buffers++;
                mp.bytes = 8;
                off = align8(off);
                mp.offset = off;
                off += 8;
                mp.descOffset = off;
                off += surf ? 16 : 64;
                mp.texLod = !surf && lodParams_.count(p.name) > 0;
                mp.texBase = !surf && baseParams_.count(p.name) > 0;
                mp.writable = surf && writtenSurfaces_.count(p.name) > 0;
                const std::string b = "vgre_b" + std::to_string(mp.buffer), o = std::to_string(mp.descOffset);
                decls += "    ulong " + name + " = *(constant ulong*)(vgre_args + " + std::to_string(mp.offset) + ");\n";
                decls += surf ? "    constant vgre_surf& " + name + "_d = *(constant vgre_surf*)(vgre_args + " + o + ");\n"
                              : "    constant vgre_tex& " + name + "_d = *(constant vgre_tex*)(vgre_args + " + o + ");\n";
                (surf ? surfVars_ : texVars_)[p.name] = {b, name + "_d"};
                declare(p.name, Var{name, p.type, 0, Sp::Thread});
                texUsed_ = true;
                out.params.push_back(mp);
                continue;
            }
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

        out.source = prelude() + (texUsed_ ? std::string(texPrelude()) : std::string()) + structs_ + makers_ + printfFns_ + protos_ + bodies_ + sig + " {\n" +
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
    // texture / surface kernel parameters: name → (buffer, descriptor) in the kernel
    std::map<std::string, std::pair<std::string, std::string>> texVars_, surfVars_;
    std::set<std::string> lodParams_, baseParams_, writtenSurfaces_;
    bool texUsed_ = false;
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
        if (isTexFetch(n)) { r = textureFetch(e); return true; }
        if (n == "surf2Dread" || n == "surf2Dwrite") { r = surfaceAccess(e); return true; }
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

    // TextureManager's sampling (texture_manager_*.cpp) in MSL, for textures bound as buffers
    // of texels: address modes, element types (half by the codec above, sRGB decoding),
    // point / linear / cubic / anisotropic filtering, layered and cubemap textures, vector
    // channels and surfaces. Blends in float (Metal has no double; the CPU tiers blend in
    // double), so filtered results agree within float rounding.
    static const char* texPrelude() {
        return
            "struct vgre_tex { uint w, h, d, esize, type, mode, filter, flags; float border; uint layers, aniso, mips, stride, pad0, pad1, pad2; };\n"
            "struct vgre_surf { uint w, h, esize, type; };\n"
            "inline int vgre_tex_addr(int c, int size, uint mode) {\n"
            "    if (size <= 0) return 0;\n"
            "    if (mode == 1u) { c = c % size; if (c < 0) c += size; return c; }\n"
            "    if (mode == 2u) {\n"
            "        if (c < 0) c = -(c + 1);\n"
            "        const int period = 2 * size;\n"
            "        c = c % period;\n"
            "        if (c >= size) c = period - c - 1;\n"
            "        return clamp(c, 0, size - 1);\n"
            "    }\n"
            "    if (mode == 3u) return (c < 0 || c >= size) ? -1 : c;\n"
            "    return clamp(c, 0, size - 1);\n"
            "}\n"
            "inline float vgre_srgb(float v) { return v <= 0.04045f ? v / 12.92f : precise::pow((v + 0.055f) / 1.055f, 2.4f); }\n"
            "inline float vgre_tex_value(device const uchar* p, constant vgre_tex& t, uint i, bool srgb) {\n"
            "    device const uchar* e = p + ulong(i) * t.esize;\n"
            "    switch (t.type) {\n"
            "        case 0u: return *(device const float*)e;\n"
            "        case 2u: { vgre_half h; h.b = *(device const ushort*)e; return vgre_h2f(h); }\n"
            "        case 3u: return float(*(device const char*)e);\n"
            "        case 4u: return float(*(device const short*)e);\n"
            "        case 5u: return float(*(device const int*)e);\n"
            "        case 6u: { const float v = float(*e); return srgb && (t.flags & 2u) != 0u ? vgre_srgb(v / 255.0f) * 255.0f : v; }\n"
            "        case 7u: { const float v = float(*(device const ushort*)e); return srgb && (t.flags & 2u) != 0u ? vgre_srgb(v / 65535.0f) * 65535.0f : v; }\n"
            "        default: return float(*(device const uint*)e);\n"
            "    }\n"
            "}\n"
            "inline float vgre_texel(device const uchar* p, constant vgre_tex& t, int x, int y, int z) {\n"
            "    if (t.w == 0u || t.h == 0u || t.d == 0u) return t.border;\n"
            "    const int rx = vgre_tex_addr(x, int(t.w), t.mode), ry = vgre_tex_addr(y, int(t.h), t.mode), rz = vgre_tex_addr(z, int(t.d), t.mode);\n"
            "    if (rx < 0 || ry < 0 || rz < 0) return t.border;\n"
            "    return vgre_tex_value(p, t, (uint(rz) * t.h + uint(ry)) * t.w + uint(rx), true);\n"
            "}\n"
            "inline float vgre_texelc(device const uchar* p, constant vgre_tex& t, int x, int y, int z, uint ch) {\n"
            "    if (t.w == 0u) return 0.0f;\n"
            "    const int rx = vgre_tex_addr(x, int(t.w), t.mode), ry = vgre_tex_addr(y, int(t.h), t.mode), rz = vgre_tex_addr(z, int(t.d), t.mode);\n"
            "    if (rx < 0 || ry < 0 || rz < 0) return t.border;\n"
            "    const uint i = (uint(rz) * t.h + uint(ry)) * t.w + uint(rx);\n"
            "    if (t.type == 0u) {\n"
            "        const uint n = max(t.esize / 4u, 1u);\n"
            "        return ch < n ? ((device const float*)(p + ulong(i) * t.esize))[ch] : 0.0f;\n"
            "    }\n"
            "    if (ch > 0u || i >= t.w * t.h * t.d) return 0.0f;\n"
            "    return vgre_tex_value(p, t, i, false);\n"
            "}\n"
            "inline float vgre_lerp(float a, float b, float f) { return a * (1.0f - f) + b * f; }\n"
            "inline float vgre_cubicw(float x) {\n"
            "    const float ax = fabs(x);\n"
            "    if (ax < 1.0f) return (3.0f * ax * ax * ax - 5.0f * ax * ax + 2.0f) / 2.0f;\n"
            "    if (ax < 2.0f) return (-ax * ax * ax + 5.0f * ax * ax - 8.0f * ax + 4.0f) / 2.0f;\n"
            "    return 0.0f;\n"
            "}\n"
            "inline float vgre_bilinear(device const uchar* p, constant vgre_tex& t, float bx, float by) {\n"
            "    const float fx = bx - 0.5f, fy = by - 0.5f;\n"
            "    const int x0 = int(floor(fx)), y0 = int(floor(fy));\n"
            "    const float frX = fx - float(x0), frY = fy - float(y0);\n"
            "    const float top = vgre_lerp(vgre_texel(p, t, x0, y0, 0), vgre_texel(p, t, x0 + 1, y0, 0), frX);\n"
            "    const float bot = vgre_lerp(vgre_texel(p, t, x0, y0 + 1, 0), vgre_texel(p, t, x0 + 1, y0 + 1, 0), frX);\n"
            "    return vgre_lerp(top, bot, frY);\n"
            "}\n"
            // float → int as the CPU tiers convert (PTX cvt.rzi.sat): toward zero, saturated, NaN → 0
            "inline int vgre_sat_i(float f) { return isnan(f) ? 0 : f >= 2147483648.0f ? 2147483647 : f <= -2147483648.0f ? int(0x80000000u) : int(f); }\n"
            "inline uint vgre_sat_u(float f) { return isnan(f) || f <= 0.0f ? 0u : f >= 4294967296.0f ? 0xffffffffu : uint(f); }\n"
            "inline float vgre_tex1Dfetch(device const uchar* p, constant vgre_tex& t, int x) { return vgre_texel(p, t, x, 0, 0); }\n"
            "inline float vgre_tex1D(device const uchar* p, constant vgre_tex& t, float x) {\n"
            "    if ((t.flags & 1u) != 0u) x *= float(int(t.w));\n"
            "    if (t.filter == 0u) return vgre_texel(p, t, int(floor(x)), 0, 0);\n"
            "    const float fx = x - 0.5f;\n"
            "    const int x1 = int(floor(fx));\n"
            "    const float fr = fx - float(x1);\n"
            "    if (t.filter == 1u) return vgre_lerp(vgre_texel(p, t, x1, 0, 0), vgre_texel(p, t, x1 + 1, 0, 0), fr);\n"
            "    return vgre_texel(p, t, x1 - 1, 0, 0) * vgre_cubicw(fr + 1.0f) + vgre_texel(p, t, x1, 0, 0) * vgre_cubicw(fr) +\n"
            "           vgre_texel(p, t, x1 + 1, 0, 0) * vgre_cubicw(fr - 1.0f) + vgre_texel(p, t, x1 + 2, 0, 0) * vgre_cubicw(fr - 2.0f);\n"
            "}\n"
            "inline float vgre_tex2D(device const uchar* p, constant vgre_tex& t, float x, float y) {\n"
            "    if ((t.flags & 1u) != 0u) { x *= float(int(t.w)); y *= float(int(t.h)); }\n"
            "    if (t.filter == 0u) return vgre_texel(p, t, int(floor(x)), int(floor(y)), 0);\n"
            "    if (t.filter == 1u) return vgre_bilinear(p, t, x, y);\n"
            "    if (t.filter == 3u) {   // anisotropic: N bilinear samples along x and N along y, averaged\n"
            "        const uint N = clamp(t.aniso, 1u, 16u);\n"
            "        if (N == 1u) return vgre_bilinear(p, t, x, y);\n"
            "        const float step = 1.0f / float(N);\n"
            "        const float sx = x - 0.5f * step * float(N - 1u), sy = y - 0.5f * step * float(N - 1u);\n"
            "        float ax = 0.0f, ay = 0.0f;\n"
            "        for (uint i = 0u; i < N; ++i) {\n"
            "            ax += vgre_bilinear(p, t, sx + step * float(i), y);\n"
            "            ay += vgre_bilinear(p, t, x, sy + step * float(i));\n"
            "        }\n"
            "        return (ax + ay) / (2.0f * float(N));\n"
            "    }\n"
            "    const float fx = x - 0.5f, fy = y - 0.5f;   // Catmull-Rom over the 4×4 neighbourhood\n"
            "    const int x1 = int(floor(fx)), y1 = int(floor(fy));\n"
            "    const float frX = fx - float(x1), frY = fy - float(y1);\n"
            "    float res = 0.0f;\n"
            "    for (int dy = -1; dy <= 2; ++dy) {\n"
            "        float row = 0.0f;\n"
            "        const float wy = vgre_cubicw(frY - float(dy));\n"
            "        for (int dx = -1; dx <= 2; ++dx) row += vgre_texel(p, t, x1 + dx, y1 + dy, 0) * vgre_cubicw(frX - float(dx));\n"
            "        res += row * wy;\n"
            "    }\n"
            "    return res;\n"
            "}\n"
            "inline float vgre_tex3D(device const uchar* p, constant vgre_tex& t, float x, float y, float z) {\n"
            "    if ((t.flags & 1u) != 0u) { x *= float(int(t.w)); y *= float(int(t.h)); z *= float(int(t.d)); }\n"
            "    if (t.filter == 0u) return vgre_texel(p, t, int(floor(x)), int(floor(y)), int(floor(z)));\n"
            "    const float fx = x - 0.5f, fy = y - 0.5f, fz = z - 0.5f;\n"
            "    const int x0 = int(floor(fx)), y0 = int(floor(fy)), z0 = int(floor(fz));\n"
            "    const float frX = fx - float(x0), frY = fy - float(y0), frZ = fz - float(z0);\n"
            "    float pl[2];\n"
            "    for (int k = 0; k < 2; ++k) {\n"
            "        const float a = vgre_lerp(vgre_texel(p, t, x0, y0, z0 + k), vgre_texel(p, t, x0 + 1, y0, z0 + k), frX);\n"
            "        const float b = vgre_lerp(vgre_texel(p, t, x0, y0 + 1, z0 + k), vgre_texel(p, t, x0 + 1, y0 + 1, z0 + k), frX);\n"
            "        pl[k] = vgre_lerp(a, b, frY);\n"
            "    }\n"
            "    return vgre_lerp(pl[0], pl[1], frZ);\n"
            "}\n"
            // a 2-D plane of texels from element `base` (a layer, or a mip level's view)
            "inline float vgre_pltexel(device const uchar* p, constant vgre_tex& t, uint base, int w, int h, int ix, int iy) {\n"
            "    const int rx = vgre_tex_addr(ix, w, t.mode), ry = vgre_tex_addr(iy, h, t.mode);\n"
            "    if (rx < 0 || ry < 0) return t.border;\n"
            "    return vgre_tex_value(p, t, base + uint(ry) * uint(w) + uint(rx), true);\n"
            "}\n"
            "inline float vgre_plane(device const uchar* p, constant vgre_tex& t, uint base, int w, int h, float sx, float sy) {\n"
            "    if (t.filter == 0u) return vgre_pltexel(p, t, base, w, h, int(floor(sx)), int(floor(sy)));\n"
            "    const float fx = sx - 0.5f, fy = sy - 0.5f;\n"
            "    const int x0 = int(floor(fx)), y0 = int(floor(fy));\n"
            "    const float frX = fx - float(x0), frY = fy - float(y0);\n"
            "    const float top = vgre_lerp(vgre_pltexel(p, t, base, w, h, x0, y0), vgre_pltexel(p, t, base, w, h, x0 + 1, y0), frX);\n"
            "    const float bot = vgre_lerp(vgre_pltexel(p, t, base, w, h, x0, y0 + 1), vgre_pltexel(p, t, base, w, h, x0 + 1, y0 + 1), frX);\n"
            "    return vgre_lerp(top, bot, frY);\n"
            "}\n"
            "inline float vgre_layer2D(device const uchar* p, constant vgre_tex& t, float sx, float sy, int layer) {\n"
            "    const int L = t.layers > 0u ? int(t.layers) : 1;\n"
            "    layer = clamp(layer, 0, L - 1);\n"
            "    return vgre_plane(p, t, uint(layer) * t.w * t.h, int(t.w), int(t.h), sx, sy);\n"
            "}\n"
            // A mipmapped texture sampled at a LOD (t.mips > 1): the buffer holds a table of the
            // levels' byte offsets (16 words) and then TextureManager's mip chain (float texels;
            // a layered chain repeats every t.stride bytes)
            "inline device const uchar* vgre_mip(device const uchar* p, uint level, uint layer, constant vgre_tex& t) {\n"
            "    return p + 64u + ulong(layer) * t.stride + ((device const uint*)p)[level];\n"
            "}\n"
            "inline float vgre_miptexel(device const uchar* q, constant vgre_tex& t, int lw, int lh, int px, int py) {\n"
            "    px = vgre_tex_addr(px, lw, t.mode);\n"
            "    py = vgre_tex_addr(py, lh, t.mode);\n"
            "    if (px < 0 || py < 0 || px >= lw || py >= lh) return t.border;\n"
            "    return ((device const float*)q)[uint(py) * uint(lw) + uint(px)];\n"
            "}\n"
            "inline float vgre_miplevel(device const uchar* p, constant vgre_tex& t, int lvl, float bx, float by) {\n"
            "    const int lw = max(1, int(t.w) >> lvl), lh = max(1, int(t.h) >> lvl);\n"
            "    device const uchar* q = vgre_mip(p, uint(lvl), 0u, t);\n"
            "    const float fx = bx - 0.5f, fy = by - 0.5f;\n"
            "    const int x0 = int(floor(fx)), y0 = int(floor(fy));\n"
            "    const float frX = fx - float(x0), frY = fy - float(y0);\n"
            "    const float top = vgre_lerp(vgre_miptexel(q, t, lw, lh, x0, y0), vgre_miptexel(q, t, lw, lh, x0 + 1, y0), frX);\n"
            "    const float bot = vgre_lerp(vgre_miptexel(q, t, lw, lh, x0, y0 + 1), vgre_miptexel(q, t, lw, lh, x0 + 1, y0 + 1), frX);\n"
            "    return vgre_lerp(top, bot, frY);\n"
            "}\n"
            // tex2DLod: bilinear in the base level of a texture without mip levels; otherwise
            // trilinear between the two levels around the LOD (clamped to the chain)
            "inline float vgre_tex2DLod(device const uchar* p, constant vgre_tex& t, float x, float y, float lod) {\n"
            "    const bool n = (t.flags & 1u) != 0u;\n"
            "    if (t.mips <= 1u) return vgre_bilinear(p, t, n ? x * float(int(t.w)) : x, n ? y * float(int(t.h)) : y);\n"
            "    const float c = max(0.0f, min(lod, float(t.mips - 1u)));\n"
            "    const int l0 = int(floor(c)), l1 = min(l0 + 1, int(t.mips) - 1);\n"
            "    const float blend = c - float(l0);\n"
            "    const float sc0 = float(1u << uint(l0));\n"
            "    const float s0 = vgre_miplevel(p, t, l0, n ? x * float(max(1u, t.w >> uint(l0))) : x / sc0,\n"
            "                                   n ? y * float(max(1u, t.h >> uint(l0))) : y / sc0);\n"
            "    if (blend < 1e-5f || l0 == l1) return s0;\n"
            "    const float sc1 = float(1u << uint(l1));\n"
            "    const float s1 = vgre_miplevel(p, t, l1, n ? x * float(max(1u, t.w >> uint(l1))) : x / sc1,\n"
            "                                   n ? y * float(max(1u, t.h >> uint(l1))) : y / sc1);\n"
            "    return s0 * (1.0f - blend) + s1 * blend;\n"
            "}\n"
            "inline float vgre_tex1DLayered(device const uchar* p, constant vgre_tex& t, float x, int layer) {\n"
            "    const int L = t.layers > 0u ? int(t.layers) : 1;\n"
            "    layer = clamp(layer, 0, L - 1);\n"
            "    const float sx = (t.flags & 1u) != 0u ? x * float(int(t.w)) : x;\n"
            "    const int rx = vgre_tex_addr(int(floor(sx)), int(t.w), t.mode);\n"
            "    if (rx < 0) return t.border;\n"
            "    return vgre_tex_value(p, t, uint(layer) * t.w + uint(rx), true);\n"
            "}\n"
            "inline float vgre_tex2DLayered(device const uchar* p, constant vgre_tex& t, float x, float y, int layer) {\n"
            "    const bool n = (t.flags & 1u) != 0u;\n"
            "    return vgre_layer2D(p, t, n ? x * float(t.w) : x, n ? y * float(t.h) : y, layer);\n"
            "}\n"
            // tex2DLayeredLod: the base level of a texture without mip levels; otherwise the
            // layer's two levels around the LOD, each sampled as its own texture, blended
            "inline float vgre_tex2DLayeredLod(device const uchar* p, constant vgre_tex& t, float x, float y, int layer, float lod) {\n"
            "    const bool n = (t.flags & 1u) != 0u;\n"
            "    const int W = int(t.w), H = int(t.h);\n"
            "    const float nx = n ? x : x / float(W), ny = n ? y : y / float(H);\n"
            "    if (t.mips <= 1u) return vgre_layer2D(p, t, nx * float(W), ny * float(H), layer);\n"
            "    const int nL = int(t.mips);\n"
            "    const float c = max(0.0f, min(lod, float(nL - 1)));\n"
            "    const int l0 = int(floor(c)), l1 = min(l0 + 1, nL - 1);\n"
            "    const float blend = c - float(l0);\n"
            "    const uint lay = uint(clamp(layer, 0, int(t.layers) - 1));\n"
            "    const int w0 = max(1, W >> l0), h0 = max(1, H >> l0), w1 = max(1, W >> l1), h1 = max(1, H >> l1);\n"
            "    const float s0 = vgre_plane(vgre_mip(p, uint(l0), lay, t), t, 0u, w0, h0, nx * float(w0), ny * float(h0));\n"
            "    const float s1 = vgre_plane(vgre_mip(p, uint(l1), lay, t), t, 0u, w1, h1, nx * float(w1), ny * float(h1));\n"
            "    return s0 * (1.0f - blend) + s1 * blend;\n"
            "}\n"
            // the cube face of direction (x, y, z) and its face coordinates in [0, 1]
            "inline bool vgre_cube(float x, float y, float z, thread int& face, thread float& s, thread float& tc) {\n"
            "    const float ax = fabs(x), ay = fabs(y), az = fabs(z);\n"
            "    float uc, vc, ma;\n"
            "    if (ax >= ay && ax >= az) { ma = ax; if (x >= 0.0f) { face = 0; uc = -z; vc = -y; } else { face = 1; uc = z; vc = -y; } }\n"
            "    else if (ay >= az) { ma = ay; if (y >= 0.0f) { face = 2; uc = x; vc = z; } else { face = 3; uc = x; vc = -z; } }\n"
            "    else { ma = az; if (z >= 0.0f) { face = 4; uc = x; vc = -y; } else { face = 5; uc = -x; vc = -y; } }\n"
            "    if (ma == 0.0f) return false;\n"
            "    s = 0.5f * (uc / ma + 1.0f);\n"
            "    tc = 0.5f * (vc / ma + 1.0f);\n"
            "    return true;\n"
            "}\n"
            "inline float vgre_texCubemap(device const uchar* p, constant vgre_tex& t, float x, float y, float z) {\n"
            "    int face; float s, tc;\n"
            "    if (!vgre_cube(x, y, z, face, s, tc)) return t.border;\n"
            "    return vgre_layer2D(p, t, s * float(t.w), tc * float(t.h), face);\n"
            "}\n"
            "inline float vgre_texCubemapLayered(device const uchar* p, constant vgre_tex& t, float x, float y, float z, int layer) {\n"
            "    int face; float s, tc;\n"
            "    if (!vgre_cube(x, y, z, face, s, tc)) return t.border;\n"
            "    return vgre_layer2D(p, t, s * float(t.w), tc * float(t.h), layer * 6 + face);\n"
            "}\n"
            // vector fetches: channel `ch` (TextureManager::tex1DChan / tex2DChan / tex3DChan)
            "inline float vgre_tex1Dc(device const uchar* p, constant vgre_tex& t, float x, uint ch) {\n"
            "    const float sx = (t.flags & 1u) != 0u ? x * float(int(t.w)) : x;\n"
            "    return vgre_texelc(p, t, int(floor(sx)), 0, 0, ch);\n"
            "}\n"
            "inline float vgre_tex2Dc(device const uchar* p, constant vgre_tex& t, float x, float y, uint ch) {\n"
            "    if ((t.flags & 1u) != 0u) { x *= float(int(t.w)); y *= float(int(t.h)); }\n"
            "    if (t.filter == 0u) return vgre_texelc(p, t, int(floor(x)), int(floor(y)), 0, ch);\n"
            "    const float fx = x - 0.5f, fy = y - 0.5f;\n"
            "    const int x0 = int(floor(fx)), y0 = int(floor(fy));\n"
            "    const float frX = fx - float(x0), frY = fy - float(y0);\n"
            "    const float top = vgre_lerp(vgre_texelc(p, t, x0, y0, 0, ch), vgre_texelc(p, t, x0 + 1, y0, 0, ch), frX);\n"
            "    const float bot = vgre_lerp(vgre_texelc(p, t, x0, y0 + 1, 0, ch), vgre_texelc(p, t, x0 + 1, y0 + 1, 0, ch), frX);\n"
            "    return vgre_lerp(top, bot, frY);\n"
            "}\n"
            "inline float vgre_tex3Dc(device const uchar* p, constant vgre_tex& t, float x, float y, float z, uint ch) {\n"
            "    if ((t.flags & 1u) != 0u) { x *= float(int(t.w)); y *= float(int(t.h)); z *= float(int(t.d)); }\n"
            "    return vgre_texelc(p, t, int(floor(x)), int(floor(y)), int(floor(z)), ch);\n"
            "}\n"
            "inline float vgre_surf2Dread(device const uchar* p, constant vgre_surf& s, int x, int y) {\n"
            "    if (x < 0 || x >= int(s.w) || y < 0 || y >= int(s.h)) return 0.0f;\n"
            "    device const uchar* e = p + (ulong(y) * s.w + uint(x)) * s.esize;\n"
            "    switch (s.type) {\n"
            "        case 0u: return *(device const float*)e;\n"
            "        case 2u: { vgre_half h; h.b = *(device const ushort*)e; return vgre_h2f(h); }\n"
            "        case 3u: return float(*(device const char*)e);\n"
            "        case 4u: return float(*(device const short*)e);\n"
            "        case 5u: return float(*(device const int*)e);\n"
            "        case 6u: return float(*e);\n"
            "        case 7u: return float(*(device const ushort*)e);\n"
            "        default: return float(*(device const uint*)e);\n"
            "    }\n"
            "}\n"
            // float → the element: half rounds to nearest even; integers truncate toward zero through a
            // 32-bit integer (the host's static_cast for in-range values), unsigned at 2^31 and above unsigned
            "inline void vgre_surf2Dwrite(device uchar* p, constant vgre_surf& s, float v, int x, int y) {\n"
            "    if (x < 0 || x >= int(s.w) || y < 0 || y >= int(s.h)) return;\n"
            "    device uchar* e = p + (ulong(y) * s.w + uint(x)) * s.esize;\n"
            "    switch (s.type) {\n"
            "        case 0u: *(device float*)e = v; break;\n"
            "        case 2u: *(device ushort*)e = vgre_f2h(v).b; break;\n"
            "        case 3u: *(device char*)e = char(int(v)); break;\n"
            "        case 4u: *(device short*)e = short(int(v)); break;\n"
            "        case 5u: *(device int*)e = int(v); break;\n"
            "        case 6u: *e = uchar(int(v)); break;\n"
            "        case 7u: *(device ushort*)e = ushort(int(v)); break;\n"
            "        default: *(device uint*)e = v >= 2147483648.0f ? uint(v) : uint(int(v)); break;\n"
            "    }\n"
            "}\n";
    }

    // ── textures and surfaces ────────────────────────────────────────────────
    static bool isTexFetch(const std::string& n) {
        return n == "tex1Dfetch" || n == "tex1D" || n == "tex2D" || n == "tex3D" || n == "tex2DLod" ||
               n == "tex1DLayered" || n == "tex2DLayered" || n == "tex2DLayeredLod" || n == "texCubemap" ||
               n == "texCubemapLayered";
    }
    // The kernel parameters passed straight to texture fetches (surfaces: to surf2Dread's
    // first / surf2Dwrite's second argument); notes those sampled at a LOD and the
    // surfaces written.
    std::set<std::string> fetchParams(const Kernel& k, bool surfaces) {
        std::set<std::string> params, out;
        for (const Param& p : k.params) params.insert(p.name);
        std::function<void(const Expr&)> ex = [&](const Expr& e) {
            if (e.kind == Expr::Call) {
                size_t a = (size_t)-1;
                if (!surfaces && isTexFetch(e.str)) a = 0;
                if (surfaces && e.str == "surf2Dread") a = 0;
                if (surfaces && e.str == "surf2Dwrite") a = 1;
                if (a != (size_t)-1 && e.args.size() > a && e.args[a]->kind == Expr::Ident && params.count(e.args[a]->str)) {
                    out.insert(e.args[a]->str);
                    if (e.str == "tex2DLod" || e.str == "tex2DLayeredLod") lodParams_.insert(e.args[a]->str);
                    else if (!surfaces) baseParams_.insert(e.args[a]->str);
                    if (e.str == "surf2Dwrite") writtenSurfaces_.insert(e.args[a]->str);
                }
            }
            for (const auto& x : e.args) if (x) ex(*x);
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
    // The buffer and descriptor of the texture (surface) a fetch names: a kernel parameter.
    std::pair<std::string, std::string> texOf(const Expr& e, size_t a, bool surface) {
        const auto& vars = surface ? surfVars_ : texVars_;
        if (e.args.size() <= a || e.args[a]->kind != Expr::Ident || !inKernel_ || !vars.count(e.args[a]->str))
            reject(e.str + ": the " + (surface ? "surface" : "texture") + " must be a kernel parameter");
        const Var* v = lookup(e.args[a]->str);
        if (!v || v->emit != "v_" + sanitize(e.args[a]->str))
            reject(e.str + ": the " + (surface ? "surface" : "texture") + " must be a kernel parameter");
        return vars.at(e.args[a]->str);
    }
    // TextureManager's fetches, as the CPU tiers compute them (texPrelude); a vector fetch
    // (tex1D/tex2D/tex3D<float2|float4|…>) takes each float channel as TextureManager's
    // tex*Chan does.
    R textureFetch(const Expr& e) {
        const std::string& n = e.str;
        static const std::map<std::string, std::vector<char>> kArgs = {   // f: float coordinate, i: int
            {"tex1Dfetch", {'i'}}, {"tex1D", {'f'}}, {"tex2D", {'f', 'f'}}, {"tex3D", {'f', 'f', 'f'}},
            {"tex2DLod", {'f', 'f', 'f'}}, {"tex1DLayered", {'f', 'i'}}, {"tex2DLayered", {'f', 'f', 'i'}},
            {"tex2DLayeredLod", {'f', 'f', 'i', 'f'}}, {"texCubemap", {'f', 'f', 'f'}},
            {"texCubemapLayered", {'f', 'f', 'f', 'i'}}};
        const std::vector<char>& kinds = kArgs.at(n);
        arity(e, kinds.size() + 1);
        const auto t = texOf(e, 0, false);
        std::string call;
        for (size_t i = 0; i < kinds.size(); ++i) {
            const R v = arith(expr(*e.args[i + 1]));
            const Type vt = valueType(v.e);
            if (vt.ptr || vt.base == Type::Struct) reject(n + ": a pointer or struct coordinate");
            call += std::string(", (") + (kinds[i] == 'f' ? "float" : "int") + ")(" + v.s + ")";
        }
        const std::string head = "(" + t.first + ", " + t.second;
        R r;
        const StructDef* vec = nullptr;
        if (!e.targs.empty()) {
            const TemplateArg& ta = e.targs[0];
            if (!ta.isType || ta.type.ptr) reject(n + "<…>: not a value type");
            if (ta.type.base == Type::Struct) {
                vec = m_.findStruct(ta.type.structName);
                if (!vec || (n != "tex1D" && n != "tex2D" && n != "tex3D"))
                    reject(n + "<" + ta.type.structName + ">: vector fetches are tex1D / tex2D / tex3D");
                for (const auto& m : vec->members)
                    if (m.type.ptr || (m.type.base != Type::Float && m.type.base != Type::Int))
                        reject(n + "<" + ta.type.structName + ">: a vector of other than float or 32-bit int");
            } else if (ta.type.base != Type::Float) {
                reject(n + "<…> other than float or a float vector");
            }
        }
        if (!vec) {
            r.s = "vgre_" + n + head + call + ")";
            r.e.t = mk(Type::Float);
            return r;
        }
        const std::string sn = vec->name, S = "S_" + sanitize(sn), f = "vgre_" + n + "_" + sanitize(sn);
        ensureStruct(sn);
        if (makerDone_.insert("tex:" + f).second) {
            const int dims = n == "tex1D" ? 1 : n == "tex2D" ? 2 : 3;
            static const char* const cn[3] = {"x", "y", "z"};
            std::string ps, as;
            for (int i = 0; i < dims; ++i) { ps += std::string(", float ") + cn[i]; as += std::string(", ") + cn[i]; }
            std::string s = "inline " + S + " " + f + "(device const uchar* p, constant vgre_tex& t" + ps + ") {\n    " + S + " r;\n";
            for (size_t i = 0; i < vec->members.size(); ++i) {   // to an int member as the CPU tiers convert
                const Type& mt = vec->members[i].type;
                const std::string ch = "vgre_" + n + "c(p, t" + as + ", " + std::to_string(i) + "u)";
                s += "    r.m_" + sanitize(vec->members[i].name) + " = " +
                     (mt.base == Type::Float ? ch : (mt.isUnsigned ? "vgre_sat_u(" : "vgre_sat_i(") + ch + ")") + ";\n";
            }
            makers_ += s + "    return r;\n}\n";
        }
        r.s = f + head + call + ")";
        r.e.t = Type{};
        r.e.t.base = Type::Struct;
        r.e.t.structName = sn;
        return r;
    }
    // surf2Dread<float>(s, x, y) / surf2Dwrite(v, s, x, y) as TextureManager: element
    // (x, y), converted from / to float by its element type; outside the surface a read
    // gives 0 and a write does nothing.
    R surfaceAccess(const Expr& e) {
        const bool write = e.str == "surf2Dwrite";
        arity(e, write ? 4 : 3);
        if (!write && !e.targs.empty() && !(e.targs[0].isType && e.targs[0].type.ptr == 0 && e.targs[0].type.base == Type::Float))
            reject("surf2Dread<…> other than <float>");
        const auto s = texOf(e, write ? 1 : 0, true);
        auto num = [&](size_t i, const char* ty) {
            const R v = arith(expr(*e.args[i]));
            const Type vt = valueType(v.e);
            if (vt.ptr || vt.base == Type::Struct) reject(e.str + ": a pointer or struct argument");
            return std::string("(") + ty + ")(" + v.s + ")";
        };
        R r;
        if (write) {
            r.s = "vgre_surf2Dwrite(" + s.first + ", " + s.second + ", " + num(0, "float") + ", " + num(2, "int") + ", " + num(3, "int") + ")";
            r.e.t = mk(Type::Void);
        } else {
            r.s = "vgre_surf2Dread(" + s.first + ", " + s.second + ", " + num(1, "int") + ", " + num(2, "int") + ")";
            r.e.t = mk(Type::Float);
        }
        return r;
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
