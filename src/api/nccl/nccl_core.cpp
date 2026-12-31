// VGRE's NCCL engine: cliques, the matching of each rank's part of an operation, and the
// chunked execution of ready operations; between processes, the exchange of the parts through
// the TCP cluster (nccl_internal.h describes the model).

#include "vgre/api/nccl_internal.h"
#include "vgre/advanced/tcp_cluster.h"
#include "vgre/advanced/tcp_cluster/internal/collective_ops_manager.h"
#include "vgre/common/os_backend.h"
#include "vgre/core/math/fp_quant_gemm.h"
#include "vgre/core/scheduler.h"
#include "vgre/xla/half.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <type_traits>
#include <unordered_map>

namespace vgre_nccl {

size_t elemSize(ncclDataType_t dt) {
    switch (dt) {
        case ncclInt8: case ncclUint8: case ncclFloat8e4m3: case ncclFloat8e5m2: return 1;
        case ncclFloat16: case ncclBfloat16: return 2;
        case ncclInt32: case ncclUint32: case ncclFloat32: return 4;
        case ncclInt64: case ncclUint64: case ncclFloat64: return 8;
        default: return 0;
    }
}

bool validType(int dt) { return dt >= 0 && dt < ncclNumTypes; }

namespace {

// ── element codecs: the computation type C, loads, stores, and C's arithmetic in the
//    element type (integers wrap; 16- and 8-bit floats round after every operation) ──
template <class T>
struct Int {
    using C = T;
    using U = typename std::make_unsigned<T>::type;
    static C ld(const void* p, size_t i) { return static_cast<const T*>(p)[i]; }
    static void st(void* p, size_t i, C v) { static_cast<T*>(p)[i] = v; }
    static C add(C a, C b) { return static_cast<C>(static_cast<U>(static_cast<U>(a) + static_cast<U>(b))); }
    static C mul(C a, C b) { return static_cast<C>(static_cast<U>(static_cast<U>(a) * static_cast<U>(b))); }
    static C max(C a, C b) { return a < b ? b : a; }
    static C min(C a, C b) { return b < a ? b : a; }
    static C div(C a, int n) { return static_cast<C>(a / static_cast<C>(n)); }
};
template <class T>
struct Flt {
    using C = T;
    static C ld(const void* p, size_t i) { return static_cast<const T*>(p)[i]; }
    static void st(void* p, size_t i, C v) { static_cast<T*>(p)[i] = v; }
    static C add(C a, C b) { return a + b; }
    static C mul(C a, C b) { return a * b; }
    static C max(C a, C b) { return std::fmax(a, b); }
    static C min(C a, C b) { return std::fmin(a, b); }
    static C div(C a, int n) { return a / static_cast<C>(n); }
};
// a narrow float: computed in float, rounded to the type after every operation
template <class Bits, float (*Dec)(Bits), Bits (*Enc)(float)>
struct Narrow {
    using C = float;
    static C rnd(float v) { return Dec(Enc(v)); }
    static C ld(const void* p, size_t i) { return Dec(static_cast<const Bits*>(p)[i]); }
    static void st(void* p, size_t i, C v) { static_cast<Bits*>(p)[i] = Enc(v); }
    static C add(C a, C b) { return rnd(a + b); }
    static C mul(C a, C b) { return rnd(a * b); }
    static C max(C a, C b) { return std::fmax(a, b); }
    static C min(C a, C b) { return std::fmin(a, b); }
    static C div(C a, int n) { return rnd(a / static_cast<float>(n)); }
};
float decH(uint16_t b) { return vgre::xla::f16_to_f32(b); }
uint16_t encH(float v) { return vgre::xla::f32_to_f16(v); }
float decB(uint16_t b) { return vgre::xla::bf16_to_f32(b); }
uint16_t encB(float v) { return vgre::xla::f32_to_bf16(v); }
float dec43(uint8_t b) { return vgre::quant::e4m3_to_f32(b); }
uint8_t enc43(float v) { return vgre::quant::f32_to_e4m3(v); }   // saturating, as __nv_fp8_e4m3(float)
float dec52(uint8_t b) { return vgre::quant::e5m2_to_f32(b); }
uint8_t enc52(float v) {   // saturating to ±57344 for finite values, as __nv_fp8_e5m2(float)
    uint8_t r = vgre::quant::f32_to_e5m2(v);
    if (std::isfinite(v) && (r & 0x7Fu) == 0x7Cu) r = static_cast<uint8_t>((r & 0x80u) | 0x7Bu);
    return r;
}
using H = Narrow<uint16_t, decH, encH>;
using B = Narrow<uint16_t, decB, encB>;
using E43 = Narrow<uint8_t, dec43, enc43>;
using E52 = Narrow<uint8_t, dec52, enc52>;

template <class F>
void dispatch(ncclDataType_t dt, F&& f) {
    switch (dt) {
        case ncclInt8: f(Int<int8_t>{}); break;
        case ncclUint8: f(Int<uint8_t>{}); break;
        case ncclInt32: f(Int<int32_t>{}); break;
        case ncclUint32: f(Int<uint32_t>{}); break;
        case ncclInt64: f(Int<int64_t>{}); break;
        case ncclUint64: f(Int<uint64_t>{}); break;
        case ncclFloat16: f(H{}); break;
        case ncclFloat32: f(Flt<float>{}); break;
        case ncclFloat64: f(Flt<double>{}); break;
        case ncclBfloat16: f(B{}); break;
        case ncclFloat8e4m3: f(E43{}); break;
        case ncclFloat8e5m2: f(E52{}); break;
        default: break;
    }
}

template <class K>
typename K::C combine(Red r, typename K::C a, typename K::C b) {
    switch (r) {
        case Red::Prod: return K::mul(a, b);
        case Red::Max: return K::max(a, b);
        case Red::Min: return K::min(a, b);
        default: return K::add(a, b);
    }
}

// out[i] = reduce over ranks q of in_q[i] (each rank's PreMulSum scalar applied to its input)
template <class K>
void reduceInto(const Op& op, int n, size_t srcOff, size_t len, std::vector<typename K::C>& acc) {
    using C = typename K::C;
    acc.resize(len);
    const Red red = op.parts[0].op.red;
    for (int q = 0; q < n; ++q) {
        const Part& p = op.parts[static_cast<size_t>(q)];
        C s{};
        if (red == Red::PreMulSum) s = K::ld(p.op.deviceScalar ? p.op.scalarPtr : static_cast<const void*>(p.op.imm), 0);
        for (size_t i = 0; i < len; ++i) {
            C x = K::ld(p.send, srcOff + i);
            if (red == Red::PreMulSum) x = K::mul(x, s);
            acc[i] = q == 0 ? x : combine<K>(red, acc[i], x);
        }
    }
    if (red == Red::SumPostDiv)
        for (auto& v : acc) v = K::div(v, n);
}

void reduceChunk(Op& op, int n, size_t a, size_t len) {
    const Part& p0 = op.parts[0];
    dispatch(p0.dt, [&](auto k) {
        using K = decltype(k);
        thread_local std::vector<typename K::C> acc;
        const size_t count = p0.count;
        // AllReduce / Reduce: elements [a, a+len) of every rank; ReduceScatter: the flattened
        // (rank r, element i) range, in segments of one r
        size_t f = a, end = a + len;
        while (f < end) {
            const size_t r = op.kind == Kind::ReduceScatter ? f / count : 0;
            const size_t i = op.kind == Kind::ReduceScatter ? f % count : f;
            const size_t seg = std::min(end - f, op.kind == Kind::ReduceScatter ? count - i : end - f);
            // the ranks this segment's result goes to: all, the root, or r
            const int dst = op.kind == Kind::AllReduce ? -1 : op.kind == Kind::Reduce ? p0.root : static_cast<int>(r);
            if (op.self >= 0 && dst >= 0 && dst != op.self) {
                f += seg;
                continue;
            }
            reduceInto<K>(op, n, op.kind == Kind::ReduceScatter ? r * count + i : i, seg, acc);
            for (int q = dst < 0 ? 0 : dst, e = dst < 0 ? n : dst + 1; q < e; ++q)
                if (op.self < 0 || q == op.self)
                    for (size_t j = 0; j < seg; ++j) K::st(op.parts[static_cast<size_t>(q)].recv, i + j, acc[j]);
            f += seg;
        }
    });
}

// a copy operation: segment s of `count` elements goes from src(s) to dst(s)
void copyChunk(Op& op, int n, size_t a, size_t len) {
    const Part& p0 = op.parts[0];
    const size_t esz = elemSize(p0.dt), count = p0.count;
    size_t f = a, end = a + len;
    while (f < end) {
        const size_t s = f / count, i = f % count, seg = std::min(end - f, count - i);
        if (op.self >= 0) {   // the rank whose output this segment is
            const int to = op.kind == Kind::Gather ? p0.root
                           : op.kind == Kind::AllGather || op.kind == Kind::AlltoAll ? static_cast<int>(s / static_cast<size_t>(n))
                           : op.kind == Kind::P2P ? 1
                                                  : static_cast<int>(s);
            if (to != op.self) {
                f += seg;
                continue;
            }
        }
        const unsigned char* src = nullptr;
        unsigned char* dst = nullptr;
        auto S = [&](int q) { return static_cast<const unsigned char*>(op.parts[static_cast<size_t>(q)].send); };
        auto D = [&](int q) { return static_cast<unsigned char*>(op.parts[static_cast<size_t>(q)].recv); };
        const int root = p0.root;
        switch (op.kind) {
            case Kind::Broadcast: src = S(root); dst = D(static_cast<int>(s)); break;
            case Kind::AllGather: {   // segment (r, q): recv_r[q] = send_q
                const int r = static_cast<int>(s / static_cast<size_t>(n)), q = static_cast<int>(s % static_cast<size_t>(n));
                src = S(q);
                dst = D(r) + static_cast<size_t>(q) * count * esz;
                break;
            }
            case Kind::AlltoAll: {    // segment (r, q): recv_r[q] = send_q[r]
                const int r = static_cast<int>(s / static_cast<size_t>(n)), q = static_cast<int>(s % static_cast<size_t>(n));
                src = S(q) + static_cast<size_t>(r) * count * esz;
                dst = D(r) + static_cast<size_t>(q) * count * esz;
                break;
            }
            case Kind::Gather: src = S(static_cast<int>(s)); dst = D(root) + s * count * esz; break;
            case Kind::Scatter: src = S(root) + s * count * esz; dst = D(static_cast<int>(s)); break;
            default: src = static_cast<const unsigned char*>(op.parts[0].send); dst = static_cast<unsigned char*>(op.parts[1].recv); break;
        }
        src += i * esz;
        dst += i * esz;
        if (src != dst) std::memmove(dst, src, seg * esz);   // in place: the rank's own data stays
        f += seg;
    }
}

void exec(Op& op, int n, size_t k) {
    const size_t a = k * op.chunkElems;
    size_t total = 0;
    const size_t count = op.parts[0].count;
    switch (op.kind) {
        case Kind::AllReduce: case Kind::Reduce: case Kind::P2P: total = count; break;
        case Kind::ReduceScatter: case Kind::Broadcast: case Kind::Gather: case Kind::Scatter: total = count * static_cast<size_t>(n); break;
        default: total = count * static_cast<size_t>(n) * static_cast<size_t>(n); break;
    }
    const size_t len = std::min(op.chunkElems, total - a);
    if (op.kind == Kind::AllReduce || op.kind == Kind::Reduce || op.kind == Kind::ReduceScatter)
        reduceChunk(op, n, a, len);
    else
        copyChunk(op, n, a, len);
}

// ── between processes: keys and the wire form of a part ──────────────────────────────
using Key = std::pair<uint64_t, uint64_t>;
enum Space : uint64_t { kJoin = 1, kColl, kShrink, kWindow, kP2P, kNewClique };

uint64_t mix(uint64_t h, uint64_t v) {   // splitmix64's finalizer over a running state
    h = (h ^ v) + 0x9E3779B97F4A7C15ull;
    h = (h ^ (h >> 30)) * 0xBF58476D1CE4E5B9ull;
    h = (h ^ (h >> 27)) * 0x94D049BB133111EBull;
    return h ^ (h >> 31);
}
Key subKey(const Key& k, uint64_t space, uint64_t a, uint64_t b = 0, uint64_t c = 0) {
    Key r{mix(k.first, 1), mix(k.second, 2)};
    for (uint64_t v : {k.second, space, a, b, c}) {
        r.first = mix(r.first, v);
        r.second = mix(r.second, ~v);
    }
    return r;
}
Key idToKey(const std::string& id) {
    Key r{1, 2};
    for (size_t i = 0; i < id.size(); i += 8) {
        uint64_t v = 0;
        std::memcpy(&v, id.data() + i, std::min<size_t>(8, id.size() - i));
        r.first = mix(r.first, v);
        r.second = mix(r.second, ~v);
    }
    return r;
}

// this process (a child forked after the first use differs by its pid)
Key processId() {
    static const Key r = [] {
        std::random_device rd;
        auto u = [&] { return (static_cast<uint64_t>(rd()) << 32) | rd(); };
        return Key{u(), u()};
    }();
#if defined(_WIN32)
    const uint64_t pid = GetCurrentProcessId();
#else
    const uint64_t pid = static_cast<uint64_t>(::getpid());
#endif
    return Key{mix(r.first, pid), mix(r.second, pid)};
}

struct WirePart {   // then nExclude ints, then the data
    uint64_t process[2];
    uint64_t count, size;
    int32_t kind, dt, red, root, color, key, flags, nranks;
    uint32_t nExclude, reserved;
    unsigned char imm[8];
};

// what other ranks read of this rank's send buffer
size_t sentBytes(Kind kind, int n, int slot, const Part& p) {
    const size_t one = p.count * elemSize(p.dt), all = one * static_cast<size_t>(n);
    switch (kind) {
        case Kind::AllReduce: case Kind::Reduce: case Kind::AllGather: case Kind::Gather: return one;
        case Kind::ReduceScatter: case Kind::AlltoAll: return all;
        case Kind::Broadcast: return slot == p.root ? one : 0;
        case Kind::Scatter: return slot == p.root ? all : 0;
        case Kind::P2P: return slot == 0 ? one : 0;
        default: return 0;
    }
}

int remoteTimeoutMs() {   // NCCL waits without limit; a rank whose process ends is noticed at once
    if (const char* e = vgre_get_config("VGRE_REDUCTION_TIMEOUT_MS"))
        if (const int v = std::atoi(e); v > 0) return v;
    return 600 * 1000;
}

// VGRE_NCCL_INIT_TIMEOUT: seconds a communicator's creation waits for the other ranks
// (default 600, 0 for no limit)
int joinTimeoutMs() {
    long s = 600;
    if (const char* e = vgre_get_config("VGRE_NCCL_INIT_TIMEOUT")) {
        char* end = nullptr;
        const long v = std::strtol(e, &end, 10);
        if (end != e && v >= 0) s = v;
    }
    return s == 0 || s > INT_MAX / 1000 ? INT_MAX : static_cast<int>(s * 1000);
}

// this rank's part, sent to the processes of the other ranks
std::shared_ptr<Op> postRemote(Clique& cl, const Key& key, uint64_t k, Kind kind, int expected, int slots, int slot, const Part& part,
                               int timeoutMs) {
    auto op = std::make_shared<Op>();
    op->kind = kind;
    op->expected = expected;
    op->self = slot;
    op->k = k;
    op->parts.resize(static_cast<size_t>(slots));
    op->present.assign(static_cast<size_t>(slots), 0);
    op->parts[static_cast<size_t>(slot)] = part;
    WirePart w{};
    const Key me = processId();
    w.process[0] = me.first;
    w.process[1] = me.second;
    w.count = part.count;
    w.size = part.size;
    w.kind = static_cast<int32_t>(kind);
    w.dt = static_cast<int32_t>(part.dt);
    w.red = static_cast<int32_t>(part.op.red);
    w.root = part.root;
    w.color = part.color;
    w.key = part.key;
    w.flags = part.flags;
    w.nranks = cl.n;
    w.nExclude = static_cast<uint32_t>(part.exclude.size());
    if (part.op.deviceScalar) std::memcpy(w.imm, part.op.scalarPtr, elemSize(part.dt));
    else std::memcpy(w.imm, part.op.imm, sizeof w.imm);
    const size_t ex = part.exclude.size() * sizeof(int), data = sentBytes(kind, cl.n, slot, part);
    std::vector<uint8_t> msg(sizeof w + ex + data);
    std::memcpy(msg.data(), &w, sizeof w);
    if (ex) std::memcpy(msg.data() + sizeof w, part.exclude.data(), ex);
    if (data) std::memcpy(msg.data() + sizeof w + ex, part.send, data);
    // (a shrink's ranks go on without processes that are gone)
    op->gather = vgre::advanced::TCPClusterManager::instance().gatherPost(
        key, kind == Kind::Join ? key : kind == Kind::Shrink ? Key{0, 0} : cl.session, static_cast<uint32_t>(expected), static_cast<uint32_t>(slot), std::move(msg), timeoutMs);
    if (kind == Kind::Shrink) return op;   // goes on when the communicator is revoked or aborted
    std::lock_guard<std::mutex> lk(cl.mu);
    cl.gathers.erase(std::remove_if(cl.gathers.begin(), cl.gathers.end(), [](const auto& g) { return g.expired(); }), cl.gathers.end());
    cl.gathers.push_back(op->gather);
    return op;
}

bool sameRed(const RedUse& a, const RedUse& b) { return a.red == b.red; }

// the operation's parts are all in: check they agree, size the work, or do it (split,
// shrink, window, join). Called under the clique's lock.
void prepare(Clique& cl, Op& op) {
    const int n = cl.n;
    auto finishNow = [&](ncclResult_t r) {
        op.result = r;
        op.done = true;
    };
    switch (op.kind) {
        case Kind::Join: case Kind::Window: finishNow(ncclSuccess); return;
        case Kind::Split: {
            std::map<int, std::vector<int>> byColor;
            for (int r = 0; r < n; ++r)
                if (op.parts[static_cast<size_t>(r)].color != NCCL_SPLIT_NOCOLOR) byColor[op.parts[static_cast<size_t>(r)].color].push_back(r);
            op.outClique.assign(static_cast<size_t>(n), nullptr);
            op.outRank.assign(static_cast<size_t>(n), -1);
            for (auto& kv : byColor) {
                auto& v = kv.second;
                std::stable_sort(v.begin(), v.end(), [&](int x, int y) {
                    return op.parts[static_cast<size_t>(x)].key < op.parts[static_cast<size_t>(y)].key;
                });
                auto nc = std::make_shared<Clique>(static_cast<int>(v.size()));
                if (cl.remote) nc->key = subKey(cl.key, kNewClique, op.k, static_cast<uint64_t>(kv.first));
                for (size_t i = 0; i < v.size(); ++i) {
                    op.outClique[static_cast<size_t>(v[i])] = nc;
                    op.outRank[static_cast<size_t>(v[i])] = static_cast<int>(i);
                }
            }
            finishNow(ncclSuccess);
            return;
        }
        case Kind::Shrink: {
            const std::vector<int>* ex = nullptr;
            for (int r = 0; r < n; ++r)
                if (op.present[static_cast<size_t>(r)]) {
                    if (ex && *ex != op.parts[static_cast<size_t>(r)].exclude) return finishNow(ncclInvalidUsage);
                    ex = &op.parts[static_cast<size_t>(r)].exclude;
                }
            auto nc = std::make_shared<Clique>(op.expected);
            if (cl.remote) nc->key = subKey(cl.key, kNewClique, op.k, UINT64_MAX);
            op.outClique.assign(static_cast<size_t>(n), nullptr);
            op.outRank.assign(static_cast<size_t>(n), -1);
            int next = 0;
            for (int r = 0; r < n; ++r)
                if (op.present[static_cast<size_t>(r)]) {
                    op.outClique[static_cast<size_t>(r)] = nc;
                    op.outRank[static_cast<size_t>(r)] = next++;
                }
            finishNow(ncclSuccess);
            return;
        }
        case Kind::P2P: {
            const Part &s = op.parts[0], &r = op.parts[1];
            if (s.count * elemSize(s.dt) != r.count * elemSize(r.dt)) return finishNow(ncclInvalidUsage);
            break;
        }
        default: {
            const Part& p0 = op.parts[0];
            for (int r = 1; r < n; ++r) {
                const Part& p = op.parts[static_cast<size_t>(r)];
                if (p.count != p0.count || p.dt != p0.dt || p.root != p0.root || !sameRed(p.op, p0.op))
                    return finishNow(ncclInvalidUsage);
            }
        }
    }
    const Part& p0 = op.parts[0];
    size_t total = p0.count;
    if (op.kind == Kind::ReduceScatter || op.kind == Kind::Broadcast || op.kind == Kind::Gather || op.kind == Kind::Scatter)
        total *= static_cast<size_t>(n);
    else if (op.kind == Kind::AllGather || op.kind == Kind::AlltoAll)
        total *= static_cast<size_t>(n) * static_cast<size_t>(n);
    const size_t esz = std::max<size_t>(1, elemSize(p0.dt));
    op.chunkElems = std::max<size_t>(1, (size_t{256} << 10) / esz);   // 256 KiB of elements per chunk
    op.nChunks = (total + op.chunkElems - 1) / op.chunkElems;
    if (op.nChunks == 0) finishNow(ncclSuccess);
}

std::shared_ptr<Op> failed(ncclResult_t r) {
    auto op = std::make_shared<Op>();
    op->done = true;
    op->result = r;
    return op;
}

// the part is in; if it was the last, the operation is prepared and (if it has work) ready
void arrive(Clique& cl, Op& op, int slot, const Part& part) {
    op.parts[static_cast<size_t>(slot)] = part;
    op.present[static_cast<size_t>(slot)] = 1;
    if (++op.posted < op.expected) return;
    prepare(cl, op);
    if (!op.done) op.ready = true;
    cl.cv.notify_all();
}

std::shared_ptr<Op> newOp(Kind kind, int expected, int slots) {
    auto op = std::make_shared<Op>();
    op->kind = kind;
    op->expected = expected;
    op->parts.resize(static_cast<size_t>(slots));
    op->present.assign(static_cast<size_t>(slots), 0);
    return op;
}

// the master of a cluster, or a worker connected to one
bool clusterUp() {
    auto& tcm = vgre::advanced::TCPClusterManager::instance();
    return tcm.isEnabled() && (tcm.isMaster() || tcm.hasMaster());
}

// every rank's part is here: the operation as if they had been posted in this process
void takeParts(Clique& cl, Op& op) {
    std::lock_guard<std::mutex> lk(cl.mu);
    bool ok = true, local = true;
    const Key me = processId();
    for (const auto& kv : op.gather->parts) {
        const auto& msg = kv.second;
        WirePart w;
        if (kv.first >= op.parts.size() || msg.size() < sizeof w) {
            ok = false;
            break;
        }
        std::memcpy(&w, msg.data(), sizeof w);
        Part p;
        p.count = static_cast<size_t>(w.count);
        p.size = static_cast<size_t>(w.size);
        p.dt = static_cast<ncclDataType_t>(w.dt);
        p.op.red = static_cast<Red>(w.red);
        std::memcpy(p.op.imm, w.imm, sizeof w.imm);
        p.root = w.root;
        p.color = w.color;
        p.key = w.key;
        p.flags = w.flags;
        const size_t ex = size_t{w.nExclude} * sizeof(int);
        if (w.kind != static_cast<int32_t>(op.kind) || w.nranks != cl.n || msg.size() - sizeof w < ex ||
            msg.size() - sizeof w - ex != sentBytes(op.kind, cl.n, static_cast<int>(kv.first), p)) {
            ok = false;   // the ranks called different operations
            break;
        }
        if (ex) {
            p.exclude.resize(w.nExclude);
            std::memcpy(p.exclude.data(), msg.data() + sizeof w, ex);
        }
        p.send = msg.data() + sizeof w + ex;
        if (static_cast<int>(kv.first) == op.self) p.recv = op.parts[kv.first].recv;
        local = local && w.process[0] == me.first && w.process[1] == me.second;
        op.parts[kv.first] = std::move(p);
        op.present[kv.first] = 1;
    }
    if (!ok) {
        op.result = ncclInvalidUsage;
        op.done = true;
        return;
    }
    if (op.kind == Kind::Join) cl.remote = !local;
    prepare(cl, op);
    if (!op.done) op.ready = true;
}

}  // namespace

std::shared_ptr<Op> post(Clique& cl, std::map<uint64_t, std::shared_ptr<Op>>& slots, uint64_t k, Kind kind, int expected,
                         int rank, const Part& part) {
    std::unique_lock<std::mutex> lk(cl.mu);
    if (cl.failure != ncclSuccess && kind != Kind::Shrink) return failed(ncclInvalidUsage);
    if (cl.remote) {
        lk.unlock();
        const Space space = &slots == &cl.shrinks ? kShrink : &slots == &cl.windows ? kWindow : kColl;
        return postRemote(cl, subKey(cl.key, space, k), k, kind, expected, cl.n, rank, part, remoteTimeoutMs());
    }
    auto& s = slots[k];
    if (!s) s = newOp(kind, expected, cl.n);
    auto op = s;
    // a rank whose k-th call differs from the others' k-th (or a rank posting twice): the
    // operation fails on every rank
    if (op->kind != kind || op->expected != expected || op->present[static_cast<size_t>(rank)]) {
        op->result = ncclInvalidUsage;
        op->done = true;
        slots.erase(k);
        cl.cv.notify_all();
        return op;
    }
    arrive(cl, *op, rank, part);
    if (op->posted == op->expected) slots.erase(k);
    return op;
}

std::shared_ptr<Op> postP2P(Clique& cl, int src, int dst, uint64_t k, int side, const Part& part) {
    std::unique_lock<std::mutex> lk(cl.mu);
    if (cl.failure != ncclSuccess) return failed(ncclInvalidUsage);
    if (cl.remote) {
        lk.unlock();
        return postRemote(cl, subKey(cl.key, kP2P, k, static_cast<uint64_t>(src), static_cast<uint64_t>(dst)), k, Kind::P2P, 2, 2, side, part,
                          remoteTimeoutMs());
    }
    const auto key = std::make_tuple(src, dst, k);
    auto& s = cl.p2p[key];
    if (!s) s = newOp(Kind::P2P, 2, 2);
    auto op = s;
    arrive(cl, *op, side, part);
    if (op->posted == 2) cl.p2p.erase(key);
    return op;
}

// In a cluster the ranks may be in any of its processes, so they meet there; if all turn out
// to be in this one, the clique is an ordinary one.
std::shared_ptr<Op> postJoin(Clique& cl, int rank, const std::string& id) {
    const int timeoutMs = joinTimeoutMs();
    if (clusterUp()) {
        const Key key = idToKey(id);
        {
            std::lock_guard<std::mutex> lk(cl.mu);
            cl.key = key;
            cl.session = subKey(key, kJoin, 0);
        }
        return postRemote(cl, subKey(key, kJoin, 0), 0, Kind::Join, cl.n, cl.n, rank, Part{}, timeoutMs);
    }
    std::lock_guard<std::mutex> lk(cl.mu);
    if (!cl.join) {
        cl.join = newOp(Kind::Join, cl.n, cl.n);
        if (timeoutMs != INT_MAX) cl.join->deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeoutMs);
    }
    auto op = cl.join;
    if (op->present[static_cast<size_t>(rank)]) return nullptr;
    if (cl.failure != ncclSuccess && !op->done) {
        op->done = true;
        op->result = cl.failure;
    }
    if (op->done) return op;
    arrive(cl, *op, rank, Part{});
    return op;
}

namespace {
// A new communicator's ranks join as any communicator's do: they may all be in one process,
// and it must not fail with a process that only its parent had.
void joinChild(Op& op) {
    auto& child = op.outClique[static_cast<size_t>(op.self)];
    if (!child) return;   // NCCL_SPLIT_NOCOLOR
    op.childId.assign(16, '\0');
    std::memcpy(&op.childId[0], &child->key.first, 8);
    std::memcpy(&op.childId[8], &child->key.second, 8);
    bool mismatch = false;
    auto shared = cliqueFor(op.childId, child->n, mismatch);   // this process's ranks share it
    op.childJoin = postJoin(*shared, op.outRank[static_cast<size_t>(op.self)], op.childId);
    child = shared;
}
}  // namespace

ncclResult_t run(Clique& cl, Op& op, bool wait) {
    if (op.gather && !op.gathered) {
        switch (vgre::advanced::TCPClusterManager::instance().gatherWait(op.gather, wait)) {
            case vgre::VGREResult::SUCCESS:
                takeParts(cl, op);
                if (op.done && op.result == ncclSuccess && !op.outClique.empty()) joinChild(op);
                break;
            case vgre::VGREResult::ERR_BUSY: return ncclInProgress;
            case vgre::VGREResult::ERR_INVALID_VALUE: op.result = ncclInvalidUsage; op.done = true; break;
            case vgre::VGREResult::ERR_TIMEOUT:
                warn("timed out waiting for the communicator's other ranks");
                op.result = ncclSystemError;
                op.done = true;
                break;
            default: op.result = ncclRemoteError; op.done = true; break;   // a process ended, or aborted
        }
        op.gathered = true;
    }
    if (op.childJoin) {
        auto& child = op.outClique[static_cast<size_t>(op.self)];
        const ncclResult_t r = run(*child, *op.childJoin, wait);
        if (r == ncclInProgress) return r;
        cliqueJoined(op.childId);
        op.childJoin.reset();
        op.result = r;
    }
    for (;;) {
        if (op.ready.load()) {
            for (size_t k; (k = op.next.fetch_add(1)) < op.nChunks;) {
                exec(op, cl.n, k);
                if (op.finished.fetch_add(1) + 1 == op.nChunks) {
                    std::lock_guard<std::mutex> lk(cl.mu);
                    op.done = true;
                    cl.cv.notify_all();
                }
            }
        }
        std::unique_lock<std::mutex> lk(cl.mu);
        if (op.done) return op.result;
        const auto more = [&] { return op.done || (op.ready.load() && op.next.load() < op.nChunks); };
        if (op.deadline != std::chrono::steady_clock::time_point::max() && !op.ready.load()) {
            bool came = false;   // another rank's node may need this worker thread
            if (wait) vgre::core::Scheduler::blockOn([&] { came = cl.cv.wait_until(lk, op.deadline, more); });
            if (wait ? came : std::chrono::steady_clock::now() < op.deadline) {
                if (!wait) return ncclInProgress;
                continue;
            }
            // not every rank came: the ranks that did all fail
            warn("the communicator's other ranks did not join within VGRE_NCCL_INIT_TIMEOUT");
            op.done = true;
            op.result = cl.failure = ncclSystemError;
            cl.cv.notify_all();
            return op.result;
        }
        if (!wait) return ncclInProgress;
        vgre::core::Scheduler::blockOn([&] { cl.cv.wait(lk, more); });
    }
}

void fail(Clique& cl, ncclResult_t why) {
    std::vector<std::weak_ptr<vgre::advanced::CollectiveGather>> gathers;
    bool remote;
    {
        std::lock_guard<std::mutex> lk(cl.mu);
        if (cl.failure == ncclSuccess) cl.failure = why;
        gathers.swap(cl.gathers);
        remote = cl.remote;
    }
    if (remote) vgre::advanced::TCPClusterManager::instance().gatherSessionCancel(cl.session);   // the other processes' ranks too
    for (auto& w : gathers)
        if (auto g = w.lock()) vgre::advanced::TCPClusterManager::instance().gatherCancel(g, vgre::VGREResult::ERR_IO);
    std::lock_guard<std::mutex> lk(cl.mu);
    if (cl.failure == ncclSuccess) cl.failure = why;
    auto stop = [&](const std::shared_ptr<Op>& op) {
        if (op && !op->done && !op->ready.load()) {
            op->done = true;
            op->result = why;
        }
    };
    for (auto& kv : cl.colls) stop(kv.second);
    for (auto& kv : cl.windows) stop(kv.second);
    for (auto& kv : cl.p2p) stop(kv.second);
    stop(cl.join);
    cl.colls.clear();
    cl.windows.clear();
    cl.p2p.clear();
    cl.cv.notify_all();
}

// ── cliques of ncclCommInitRank*, by unique id, until every rank has joined ──────────
namespace {
std::mutex& registryMutex() {
    static std::mutex mu;
    return mu;
}
std::unordered_map<std::string, std::shared_ptr<Clique>>& registry() {
    static auto* r = new std::unordered_map<std::string, std::shared_ptr<Clique>>();   // outlives every communicator
    return *r;
}
}  // namespace

std::shared_ptr<Clique> cliqueFor(const std::string& key, int nranks, bool& mismatch) {
    std::lock_guard<std::mutex> lk(registryMutex());
    auto& slot = registry()[key];
    if (!slot) slot = std::make_shared<Clique>(nranks);
    mismatch = slot->n != nranks;
    return slot;
}

void cliqueJoined(const std::string& key) {
    std::lock_guard<std::mutex> lk(registryMutex());
    registry().erase(key);
}

void storeAs(ncclDataType_t dt, void* p, double v) {
    dispatch(dt, [&](auto k) {
        using K = decltype(k);
        K::st(p, 0, static_cast<typename K::C>(v));
    });
}

// ── NCCL_DEBUG ──────────────────────────────────────────────────────────────────
namespace {
std::atomic<int> gDebug{-1};   // -1 unread, 0 off, 1 WARN and above
int debugLevel() {
    int l = gDebug.load();
    if (l < 0) {
        const char* e = std::getenv("NCCL_DEBUG");
        std::string s = e ? e : "";
        for (auto& ch : s) ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
        l = (s == "WARN" || s == "INFO" || s == "TRACE" || s == "ABORT") ? 1 : 0;
        gDebug.store(l);
    }
    return l;
}
}  // namespace

void resetDebug() { gDebug.store(-1); }

void warn(const std::string& msg) {
    if (debugLevel() > 0) std::fprintf(stderr, "NCCL WARN %s\n", msg.c_str());
}

}  // namespace vgre_nccl
