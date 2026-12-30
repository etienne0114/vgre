// NCCL (nccl.h 2.28) against definitions: every collective over every datatype, reduction
// and rank count, in place and across chunks, with ranks on threads and with one thread
// driving all ranks in a group; point-to-point ordering; communicator creation, split,
// shrink, abort, revoke, finalize, non-blocking communicators; PreMulSum; registration
// and windows; ncclMemAlloc; the error results NCCL documents.
#undef NDEBUG
#include "nccl.h"
#include "vgre/core/math/fp_quant_gemm.h"
#include "vgre/xla/half.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

static int gChecks = 0, gFails = 0;
#define CHECK(c, msg)                                                                   \
    do {                                                                                \
        ++gChecks;                                                                      \
        if (!(c)) {                                                                     \
            ++gFails;                                                                   \
            if (gFails < 40) std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, std::string(msg).c_str()); \
        }                                                                               \
    } while (0)
#define OK(x) CHECK((x) == ncclSuccess, #x)
#define RES(x, want) CHECK((x) == (want), #x " -> " #want)

static std::mt19937 rng(7);

// ── element codecs (the definition of each type's rounding) ───────────────────────────
static size_t esz(ncclDataType_t t) {
    switch (t) {
        case ncclInt8: case ncclUint8: case ncclFloat8e4m3: case ncclFloat8e5m2: return 1;
        case ncclFloat16: case ncclBfloat16: return 2;
        case ncclInt32: case ncclUint32: case ncclFloat32: return 4;
        default: return 8;
    }
}
static bool isInt(ncclDataType_t t) { return t <= ncclUint64; }
static bool isSigned(ncclDataType_t t) { return t == ncclInt8 || t == ncclInt32 || t == ncclInt64; }
static uint8_t e52(float v) {
    uint8_t r = vgre::quant::f32_to_e5m2(v);
    if (std::isfinite(v) && (r & 0x7F) == 0x7C) r = (r & 0x80) | 0x7B;
    return r;
}
// a value as the type's bits (integers: two's complement in 64 bits)
static double ldD(ncclDataType_t t, const void* p, size_t i) {
    switch (t) {
        case ncclInt8: return static_cast<const int8_t*>(p)[i];
        case ncclUint8: return static_cast<const uint8_t*>(p)[i];
        case ncclInt32: return static_cast<const int32_t*>(p)[i];
        case ncclUint32: return static_cast<const uint32_t*>(p)[i];
        case ncclInt64: return static_cast<double>(static_cast<const int64_t*>(p)[i]);
        case ncclUint64: return static_cast<double>(static_cast<const uint64_t*>(p)[i]);
        case ncclFloat16: return vgre::xla::f16_to_f32(static_cast<const uint16_t*>(p)[i]);
        case ncclBfloat16: return vgre::xla::bf16_to_f32(static_cast<const uint16_t*>(p)[i]);
        case ncclFloat8e4m3: return vgre::quant::e4m3_to_f32(static_cast<const uint8_t*>(p)[i]);
        case ncclFloat8e5m2: return vgre::quant::e5m2_to_f32(static_cast<const uint8_t*>(p)[i]);
        case ncclFloat32: return static_cast<const float*>(p)[i];
        default: return static_cast<const double*>(p)[i];
    }
}
static void stD(ncclDataType_t t, void* p, size_t i, double v) {
    switch (t) {
        case ncclInt8: static_cast<int8_t*>(p)[i] = static_cast<int8_t>(v); break;
        case ncclUint8: static_cast<uint8_t*>(p)[i] = static_cast<uint8_t>(v); break;
        case ncclInt32: static_cast<int32_t*>(p)[i] = static_cast<int32_t>(v); break;
        case ncclUint32: static_cast<uint32_t*>(p)[i] = static_cast<uint32_t>(v); break;
        case ncclInt64: static_cast<int64_t*>(p)[i] = static_cast<int64_t>(v); break;
        case ncclUint64: static_cast<uint64_t*>(p)[i] = static_cast<uint64_t>(v); break;
        case ncclFloat16: static_cast<uint16_t*>(p)[i] = vgre::xla::f32_to_f16(static_cast<float>(v)); break;
        case ncclBfloat16: static_cast<uint16_t*>(p)[i] = vgre::xla::f32_to_bf16(static_cast<float>(v)); break;
        case ncclFloat8e4m3: static_cast<uint8_t*>(p)[i] = vgre::quant::f32_to_e4m3(static_cast<float>(v)); break;
        case ncclFloat8e5m2: static_cast<uint8_t*>(p)[i] = e52(static_cast<float>(v)); break;
        case ncclFloat32: static_cast<float*>(p)[i] = static_cast<float>(v); break;
        default: static_cast<double*>(p)[i] = v; break;
    }
}
static double rnd(ncclDataType_t t, double v) {   // v as the type holds it
    unsigned char b[8];
    stD(t, b, 0, v);
    return ldD(t, b, 0);
}
// integer arithmetic in the type (wrapping)
static int64_t wrapI(ncclDataType_t t, int64_t v) {
    switch (t) {
        case ncclInt8: return static_cast<int8_t>(v);
        case ncclUint8: return static_cast<uint8_t>(v);
        case ncclInt32: return static_cast<int32_t>(v);
        case ncclUint32: return static_cast<uint32_t>(v);
        default: return v;
    }
}

enum RedKind { kSum, kProd, kMax, kMin, kAvg, kPreHost, kPreDev };
static const char* redName(int r) {
    static const char* n[] = {"sum", "prod", "max", "min", "avg", "premul-host", "premul-dev"};
    return n[r];
}

// the reference: rank 0's element, then each rank's combined in rank order, rounded to the
// type after every operation (PreMulSum: each rank's input times its scalar first; avg:
// integers summed then divided, floats each times 1/n)
static double refReduce(ncclDataType_t t, int red, const std::vector<double>& xs, const std::vector<double>& scal) {
    const int n = static_cast<int>(xs.size());
    if (isInt(t)) {
        // exact in int64 (unsigned 64-bit values here stay below 2^53)
        int64_t acc = 0;
        for (int q = 0; q < n; ++q) {
            int64_t x = static_cast<int64_t>(xs[static_cast<size_t>(q)]);
            if (red == kPreHost || red == kPreDev) x = wrapI(t, x * static_cast<int64_t>(scal[static_cast<size_t>(q)]));
            if (q == 0) acc = x;
            else if (red == kProd) acc = wrapI(t, acc * x);
            else if (red == kMax) acc = std::max(acc, x);
            else if (red == kMin) acc = std::min(acc, x);
            else acc = wrapI(t, acc + x);
        }
        if (red == kAvg) acc = acc / n;
        return static_cast<double>(acc);
    }
    const bool f64 = t == ncclFloat64;
    auto R = [&](double v) { return f64 ? v : t == ncclFloat32 ? static_cast<double>(static_cast<float>(v)) : rnd(t, static_cast<float>(v)); };
    double acc = 0;
    const double inv = R(1.0 / n);
    for (int q = 0; q < n; ++q) {
        double x = xs[static_cast<size_t>(q)];
        if (red == kPreHost || red == kPreDev) x = R(x * scal[static_cast<size_t>(q)]);
        if (red == kAvg) x = R(x * inv);
        if (q == 0) acc = x;
        else if (red == kProd) acc = R(acc * x);
        else if (red == kMax) acc = std::fmax(acc, x);
        else if (red == kMin) acc = std::fmin(acc, x);
        else acc = R(acc + x);
    }
    return acc;
}

static double randomValue(ncclDataType_t t, int red) {
    std::uniform_int_distribution<int> small(-3, 3), pos(0, 6);
    if (isInt(t)) {
        if (red == kProd) return isSigned(t) ? small(rng) : pos(rng) % 3;
        if (!isSigned(t)) return std::uniform_int_distribution<int>(0, 100)(rng);
        return std::uniform_int_distribution<int>(-100, 100)(rng);
    }
    std::uniform_real_distribution<double> u(-2, 2);
    return rnd(t, red == kProd ? u(rng) * 0.6 + 1.0 : u(rng));
}

// ── ranks: on threads, or all driven by this thread inside a group ──────────────────
struct Comms {
    std::vector<ncclComm_t> c;
    explicit Comms(int n) : c(static_cast<size_t>(n)) {
        ncclUniqueId id;
        ncclGetUniqueId(&id);
        ncclGroupStart();
        for (int r = 0; r < n; ++r) ncclCommInitRank(&c[static_cast<size_t>(r)], n, id, r);
        ncclGroupEnd();
    }
    ~Comms() {
        for (auto x : c)
            if (x) ncclCommDestroy(x);
    }
    int n() const { return static_cast<int>(c.size()); }
};
static void onRanks(int n, bool threads, const std::function<ncclResult_t(int)>& f, std::vector<ncclResult_t>& res) {
    res.assign(static_cast<size_t>(n), ncclInternalError);
    if (threads) {
        std::vector<std::thread> th;
        for (int r = 0; r < n; ++r) th.emplace_back([&, r] { res[static_cast<size_t>(r)] = f(r); });
        for (auto& t : th) t.join();
    } else {
        ncclGroupStart();
        for (int r = 0; r < n; ++r) res[static_cast<size_t>(r)] = f(r);
        const ncclResult_t e = ncclGroupEnd();
        for (auto& x : res)
            if (x == ncclSuccess) x = e;
    }
}
static bool allOk(const std::vector<ncclResult_t>& r) {
    for (auto x : r)
        if (x != ncclSuccess) return false;
    return true;
}

static const ncclDataType_t kTypes[] = {ncclInt8, ncclUint8, ncclInt32, ncclUint32, ncclInt64, ncclUint64,
                                        ncclFloat16, ncclFloat32, ncclFloat64, ncclBfloat16, ncclFloat8e4m3, ncclFloat8e5m2};
static const char* tname(ncclDataType_t t) {
    static const char* n[] = {"i8", "u8", "i32", "u32", "i64", "u64", "f16", "f32", "f64", "bf16", "e4m3", "e5m2"};
    return n[t];
}

// ── reductions: AllReduce, Reduce, ReduceScatter ─────────────────────────────────────
enum ColKind { kAllReduce, kReduce, kReduceScatter };
static void testReduction(int n, bool threads, ColKind ck, ncclDataType_t t, int red, size_t count, bool inPlace) {
    Comms C(n);
    const size_t e = esz(t), total = ck == kReduceScatter ? count * static_cast<size_t>(n) : count;
    std::vector<std::vector<unsigned char>> send(static_cast<size_t>(n), std::vector<unsigned char>(total * e)),
        recv(static_cast<size_t>(n), std::vector<unsigned char>(total * e, 0xAB));
    std::vector<double> scal(static_cast<size_t>(n));
    for (int r = 0; r < n; ++r) {
        for (size_t i = 0; i < total; ++i) stD(t, send[static_cast<size_t>(r)].data(), i, randomValue(t, red));
        scal[static_cast<size_t>(r)] = isInt(t) ? (isSigned(t) ? r - 1 : r + 1) : rnd(t, 0.5 + 0.25 * r);
    }
    const std::vector<std::vector<unsigned char>> orig = send;
    // PreMulSum: each rank its own scalar (host immediate, or a device scalar read when the operation runs)
    std::vector<ncclRedOp_t> ops(static_cast<size_t>(n), static_cast<ncclRedOp_t>(red == kAvg ? ncclAvg : red));
    std::vector<std::vector<unsigned char>> dev(static_cast<size_t>(n), std::vector<unsigned char>(8));
    if (red == kPreHost || red == kPreDev)
        for (int r = 0; r < n; ++r) {
            unsigned char host[8];
            auto& d = dev[static_cast<size_t>(r)];
            if (red == kPreHost) {
                stD(t, host, 0, scal[static_cast<size_t>(r)]);
                OK(ncclRedOpCreatePreMulSum(&ops[static_cast<size_t>(r)], host, t, ncclScalarHostImmediate, C.c[static_cast<size_t>(r)]));
                stD(t, host, 0, 99);   // copied at creation: changing it later changes nothing
            } else {
                stD(t, d.data(), 0, 99);
                OK(ncclRedOpCreatePreMulSum(&ops[static_cast<size_t>(r)], d.data(), t, ncclScalarDevice, C.c[static_cast<size_t>(r)]));
                stD(t, d.data(), 0, scal[static_cast<size_t>(r)]);   // read when the operation runs
            }
        }
    const int root = n - 1;
    std::vector<ncclResult_t> res;
    onRanks(n, threads, [&](int r) {
        unsigned char* s = send[static_cast<size_t>(r)].data();
        unsigned char* d = inPlace ? s : recv[static_cast<size_t>(r)].data();
        const ncclComm_t c = C.c[static_cast<size_t>(r)];
        const ncclRedOp_t op = ops[static_cast<size_t>(r)];
        switch (ck) {
            case kAllReduce: return ncclAllReduce(s, d, count, t, op, c, nullptr);
            case kReduce: return ncclReduce(s, d, count, t, op, root, c, nullptr);
            default: return ncclReduceScatter(s, inPlace ? s + static_cast<size_t>(r) * count * e : d, count, t, op, c, nullptr);
        }
    }, res);
    const std::string tag = std::string(ck == kAllReduce ? "AllReduce" : ck == kReduce ? "Reduce" : "ReduceScatter") + " " + tname(t) +
                            " " + redName(red) + " n=" + std::to_string(n) + (threads ? " threads" : " group") + (inPlace ? " in place" : "") +
                            " count=" + std::to_string(count);
    CHECK(allOk(res), tag + " result");
    bool good = true;
    for (int r = 0; r < n && good; ++r) {
        if (ck == kReduce && r != root) {   // only the root's output is written
            if (!inPlace)
                for (auto b : recv[static_cast<size_t>(r)]) good &= b == 0xAB;
            continue;
        }
        const unsigned char* out = inPlace ? send[static_cast<size_t>(r)].data() : recv[static_cast<size_t>(r)].data();
        const size_t base = ck == kReduceScatter ? static_cast<size_t>(r) * count : 0;
        const size_t outOff = ck == kReduceScatter && inPlace ? base : 0;
        for (size_t i = 0; i < count && good; ++i) {
            std::vector<double> xs;
            for (int q = 0; q < n; ++q) xs.push_back(ldD(t, orig[static_cast<size_t>(q)].data(), base + i));
            const double want = rnd(t, refReduce(t, red, xs, scal)), got = ldD(t, out, outOff + i);
            if (!(want == got || (std::isnan(want) && std::isnan(got)))) {
                good = false;
                std::printf("  %s rank %d [%zu]: got %g want %g\n", tag.c_str(), r, i, got, want);
            }
        }
    }
    CHECK(good, tag);
    if (red == kPreHost || red == kPreDev)
        for (int r = 0; r < n; ++r) OK(ncclRedOpDestroy(ops[static_cast<size_t>(r)], C.c[static_cast<size_t>(r)]));
}

// ── copies: Broadcast, Bcast, AllGather, AlltoAll, Gather, Scatter ────────────────────
enum CopyKind { kBroadcast, kBcast, kAllGather, kAlltoAll, kGather, kScatter };
static void testCopy(int n, bool threads, CopyKind ck, size_t count, bool inPlace) {
    Comms C(n);
    const ncclDataType_t t = ncclInt32;
    const size_t big = count * static_cast<size_t>(n);
    std::vector<std::vector<int32_t>> send(static_cast<size_t>(n), std::vector<int32_t>(big)), recv(static_cast<size_t>(n), std::vector<int32_t>(big, -7));
    for (int r = 0; r < n; ++r)
        for (size_t i = 0; i < big; ++i) send[static_cast<size_t>(r)][i] = static_cast<int32_t>(r * 1000003 + i);
    // in place: the layouts NCCL defines (AllGather: send = recv + rank*count, Gather at the
    // root likewise, Scatter at the root: recv = send + root*count, Broadcast at the root: the same buffer)
    if (inPlace)
        for (int r = 0; r < n; ++r)
            for (size_t i = 0; i < count; ++i) recv[static_cast<size_t>(r)][static_cast<size_t>(r) * count + i] = send[static_cast<size_t>(r)][i];
    const int root = n > 1 ? 1 : 0;
    if (inPlace && ck == kBroadcast)   // the root broadcasts from its receive buffer
        for (size_t i = 0; i < count; ++i) recv[static_cast<size_t>(root)][i] = send[static_cast<size_t>(root)][i];
    const auto orig = send;
    const auto before = recv;   // what the operation does not write stays
    std::vector<ncclResult_t> res;
    onRanks(n, threads, [&](int r) {
        int32_t* s = send[static_cast<size_t>(r)].data();
        int32_t* d = recv[static_cast<size_t>(r)].data();
        const ncclComm_t c = C.c[static_cast<size_t>(r)];
        const size_t off = static_cast<size_t>(r) * count;
        switch (ck) {
            case kBroadcast: return ncclBroadcast(inPlace && r == root ? d : s, d, count, t, root, c, nullptr);
            case kBcast: return ncclBcast(s, count, t, root, c, nullptr);
            case kAllGather: return ncclAllGather(inPlace ? d + off : s, d, count, t, c, nullptr);
            case kAlltoAll: return ncclAlltoAll(s, d, count, t, c, nullptr);
            case kGather: return ncclGather(inPlace && r == root ? d + off : s, r == root ? d : nullptr, count, t, root, c, nullptr);
            default: return ncclScatter(r == root ? s : nullptr, inPlace && r == root ? s + off : d, count, t, root, c, nullptr);
        }
    }, res);
    static const char* names[] = {"Broadcast", "Bcast", "AllGather", "AlltoAll", "Gather", "Scatter"};
    const std::string tag = std::string(names[ck]) + " n=" + std::to_string(n) + (threads ? " threads" : " group") +
                            (inPlace ? " in place" : "") + " count=" + std::to_string(count);
    CHECK(allOk(res), tag + " result");
    bool good = true;
    for (int r = 0; r < n; ++r)
        for (size_t i = 0; i < big; ++i) {
            const size_t q = i / count, j = i % count;
            int32_t want = before[static_cast<size_t>(r)][i];
            const int32_t* got = recv[static_cast<size_t>(r)].data();
            switch (ck) {
                case kBroadcast: if (q == 0) want = orig[static_cast<size_t>(root)][j]; break;
                case kBcast:
                    got = send[static_cast<size_t>(r)].data();
                    want = q == 0 ? orig[static_cast<size_t>(root)][j] : orig[static_cast<size_t>(r)][i];
                    break;
                case kAllGather: want = orig[q][j]; break;
                case kAlltoAll: want = orig[q][static_cast<size_t>(r) * count + j]; break;
                case kGather: if (r == root) want = orig[q][j]; break;
                default:
                    if (inPlace && r == root) {   // the root's data stays where it is
                        got = send[static_cast<size_t>(r)].data();
                        want = orig[static_cast<size_t>(r)][i];
                    } else if (q == 0) {
                        want = orig[static_cast<size_t>(root)][static_cast<size_t>(r) * count + j];
                    }
                    break;
            }
            good &= got[i] == want;
        }
    CHECK(good, tag);
}

// ── point to point ───────────────────────────────────────────────────────────────────
static void testP2P() {
    for (bool threads : {false, true}) {
        const int n = 4;
        Comms C(n);
        const size_t count = 70000;   // more than one chunk
        std::vector<std::vector<float>> a(n, std::vector<float>(count)), b(n, std::vector<float>(count)), x(n, std::vector<float>(count, -1)),
            y(n, std::vector<float>(count, -1)), self(n, std::vector<float>(3, -1));
        for (int r = 0; r < n; ++r)
            for (size_t i = 0; i < count; ++i) {
                a[r][i] = static_cast<float>(r * 10 + i % 97);
                b[r][i] = static_cast<float>(-r - static_cast<float>(i % 13));
            }
        // a ring both ways, two messages to the same peer (matched in order), a send to self
        std::vector<ncclResult_t> res;
        onRanks(n, false, [&](int r) {
            const ncclComm_t c = C.c[static_cast<size_t>(r)];
            const int right = (r + 1) % n, left = (r + n - 1) % n;
            ncclResult_t e = ncclSuccess;
            auto acc = [&](ncclResult_t v) { if (e == ncclSuccess) e = v; };
            acc(ncclSend(a[r].data(), count, ncclFloat32, right, c, nullptr));
            acc(ncclSend(b[r].data(), count, ncclFloat32, right, c, nullptr));
            acc(ncclRecv(x[r].data(), count, ncclFloat32, left, c, nullptr));
            acc(ncclRecv(y[r].data(), count, ncclFloat32, left, c, nullptr));
            acc(ncclSend(a[r].data(), 3, ncclFloat32, r, c, nullptr));
            acc(ncclRecv(self[r].data(), 3, ncclFloat32, r, c, nullptr));
            return e;
        }, res);
        CHECK(allOk(res), "p2p group results");
        bool good = true;
        for (int r = 0; r < n; ++r) {
            const int left = (r + n - 1) % n;
            good &= x[r] == a[left] && y[r] == b[left];
            for (int i = 0; i < 3; ++i) good &= self[r][i] == a[r][i];
        }
        CHECK(good, "p2p ring in order, self");
        if (threads) {   // a rank on each thread, each call outside a group: 0 -> 1 only
            std::vector<float> got(5, 0), msg = {1, 2, 3, 4, 5};
            ncclResult_t r0 = ncclInternalError, r1 = ncclInternalError;
            std::thread t1([&] { r1 = ncclRecv(got.data(), 5, ncclFloat32, 0, C.c[1], nullptr); });
            r0 = ncclSend(msg.data(), 5, ncclFloat32, 1, C.c[0], nullptr);
            t1.join();
            CHECK(r0 == ncclSuccess && r1 == ncclSuccess && got == msg, "p2p on threads");
        }
    }
    // a send and a receive of different sizes fail on both sides; zero-count messages match
    {
        Comms C(2);
        std::vector<int> s(4, 1), d(4, 0);
        std::vector<ncclResult_t> res;
        onRanks(2, false, [&](int r) {
            return r == 0 ? ncclSend(s.data(), 4, ncclInt32, 1, C.c[0], nullptr) : ncclRecv(d.data(), 3, ncclInt32, 0, C.c[1], nullptr);
        }, res);
        CHECK(res[0] == ncclInvalidUsage && res[1] == ncclInvalidUsage, "p2p size mismatch");
        onRanks(2, false, [&](int r) {
            return r == 0 ? ncclSend(nullptr, 0, ncclInt32, 1, C.c[0], nullptr) : ncclRecv(nullptr, 0, ncclInt32, 0, C.c[1], nullptr);
        }, res);
        CHECK(allOk(res), "p2p zero count");
        RES(ncclSend(s.data(), 4, ncclInt32, 2, C.c[0], nullptr), ncclInvalidArgument);
        RES(ncclRecv(nullptr, 4, ncclInt32, 1, C.c[0], nullptr), ncclInvalidArgument);
    }
}

// ── communicators ────────────────────────────────────────────────────────────────────
static void testComms() {
    int v = 0;
    OK(ncclGetVersion(&v));
    CHECK(v == 22809 && v == NCCL_VERSION_CODE && NCCL_VERSION(2, 28, 9) == 22809, "version");
    RES(ncclGetVersion(nullptr), ncclInvalidArgument);
    ncclUniqueId a, b;
    OK(ncclGetUniqueId(&a));
    OK(ncclGetUniqueId(&b));
    CHECK(std::memcmp(&a, &b, sizeof a) != 0, "unique ids differ");
    CHECK(std::string(ncclGetErrorString(ncclSuccess)) == "no error" &&
              std::string(ncclGetErrorString(ncclInvalidUsage)) == "invalid usage (run with NCCL_DEBUG=WARN for details)" &&
              std::string(ncclGetErrorString(ncclRemoteError)) == "remote process exited or there was a network error" &&
              std::string(ncclGetErrorString(static_cast<ncclResult_t>(42))) == "unknown result code",
          "error strings");

    // InitAll with a device list; count / rank / device
    {
        int ndev = 0;
        ncclComm_t c[2];
        const int devs[2] = {0, 0};
        RES(ncclCommInitAll(c, 2, devs), ncclInvalidUsage);   // the same device twice
        const int bad[1] = {-1};
        RES(ncclCommInitAll(c, 1, bad), ncclInvalidArgument);
        RES(ncclCommInitAll(nullptr, 2, nullptr), ncclInvalidArgument);
        OK(ncclCommInitAll(c, 2, nullptr));
        for (int r = 0; r < 2; ++r) {
            int cnt = 0, rk = -1, dev = -1;
            OK(ncclCommCount(c[r], &cnt));
            OK(ncclCommUserRank(c[r], &rk));
            OK(ncclCommCuDevice(c[r], &dev));
            CHECK(cnt == 2 && rk == r && dev == r, "InitAll count / rank / device");
        }
        RES(ncclCommCount(nullptr, &ndev), ncclInvalidArgument);
        RES(ncclCommUserRank(c[0], nullptr), ncclInvalidArgument);
        OK(ncclCommDestroy(c[0]));
        OK(ncclCommDestroy(c[1]));
        RES(ncclCommDestroy(nullptr), ncclInvalidArgument);
    }
    // InitRank on threads; a rank twice, a mismatched rank count, bad arguments
    {
        ncclUniqueId id;
        ncclGetUniqueId(&id);
        ncclComm_t c[3] = {};
        std::vector<std::thread> th;
        std::vector<ncclResult_t> res(3);
        for (int r = 0; r < 3; ++r) th.emplace_back([&, r] { res[r] = ncclCommInitRank(&c[r], 3, id, r); });
        for (auto& t : th) t.join();
        CHECK(allOk(res), "InitRank on threads");
        for (auto x : c) ncclCommDestroy(x);
        ncclComm_t d = nullptr;
        RES(ncclCommInitRank(&d, 3, id, 3), ncclInvalidArgument);
        RES(ncclCommInitRank(nullptr, 3, id, 0), ncclInvalidArgument);
        ncclUniqueId id2;
        ncclGetUniqueId(&id2);
        ncclComm_t e[2] = {};
        ncclConfig_t nbc = NCCL_CONFIG_INITIALIZER;
        nbc.blocking = 0;
        RES(ncclCommInitRankConfig(&e[0], 2, id2, 0, &nbc), ncclInProgress);
        RES(ncclCommInitRank(&e[1], 3, id2, 1), ncclInvalidUsage);   // the id is in use with 2 ranks
        CHECK(e[1] == nullptr, "no communicator after a failed init");
        RES(ncclCommInitRankConfig(&e[1], 2, id2, 0, &nbc), ncclInvalidUsage);   // rank 0 again
        RES(ncclCommInitRankConfig(&e[1], 2, id2, 1, &nbc), ncclSuccess);         // the last rank: done
        ncclResult_t st = ncclInProgress;
        OK(ncclCommGetAsyncError(e[0], &st));
        CHECK(st == ncclSuccess, "the first rank's init is done");
        ncclCommDestroy(e[0]);
        ncclCommDestroy(e[1]);
    }
    // config: a wrong magic, a bad value; non-blocking initialization polled with GetAsyncError
    {
        ncclUniqueId id;
        ncclGetUniqueId(&id);
        ncclConfig_t cfg = NCCL_CONFIG_INITIALIZER;
        cfg.magic = 1;
        ncclComm_t c = nullptr;
        RES(ncclCommInitRankConfig(&c, 1, id, 0, &cfg), ncclInvalidArgument);
        cfg = NCCL_CONFIG_INITIALIZER;
        cfg.blocking = 2;
        RES(ncclCommInitRankConfig(&c, 1, id, 0, &cfg), ncclInvalidArgument);
        cfg = NCCL_CONFIG_INITIALIZER;
        cfg.minCTAs = 4;
        cfg.maxCTAs = 2;
        RES(ncclCommInitRankConfig(&c, 1, id, 0, &cfg), ncclInvalidArgument);
        cfg = NCCL_CONFIG_INITIALIZER;
        cfg.blocking = 0;
        ncclComm_t nb[2] = {};
        std::vector<ncclResult_t> first(2), state(2, ncclInProgress);
        std::vector<std::vector<float>> s(2, std::vector<float>(8)), d(2, std::vector<float>(8, 0));
        std::vector<std::thread> th;
        for (int r = 0; r < 2; ++r)
            th.emplace_back([&, r] {
                for (auto& x : s[r]) x = static_cast<float>(r + 1);
                first[r] = ncclCommInitRankConfig(&nb[r], 2, id, r, &cfg);
                ncclResult_t st = ncclInProgress;
                while (st == ncclInProgress) ncclCommGetAsyncError(nb[r], &st);
                // a collective on a non-blocking communicator: in progress until done
                ncclResult_t cr = ncclAllReduce(s[r].data(), d[r].data(), 8, ncclFloat32, ncclSum, nb[r], nullptr);
                if (cr == ncclInProgress) {
                    st = ncclInProgress;
                    while (st == ncclInProgress) ncclCommGetAsyncError(nb[r], &st);
                    cr = st;
                }
                state[r] = cr;
            });
        for (auto& t : th) t.join();
        CHECK((first[0] == ncclInProgress || first[0] == ncclSuccess) && (first[1] == ncclInProgress || first[1] == ncclSuccess),
              "non-blocking init returns in progress or success");
        CHECK(allOk(state) && d[0] == std::vector<float>(8, 3.0f) && d[1] == d[0], "non-blocking all-reduce");
        // a non-blocking rank alone: its all-reduce stays in progress until the other posts
        std::vector<float> one(4, 1), out(4, 0), one2(4, 2), out2(4, 0);
        RES(ncclAllReduce(one.data(), out.data(), 4, ncclFloat32, ncclSum, nb[0], nullptr), ncclInProgress);
        ncclResult_t st = ncclSuccess;
        OK(ncclCommGetAsyncError(nb[0], &st));
        CHECK(st == ncclInProgress && out[0] == 0, "in progress until every rank posted");
        RES(ncclAllReduce(one2.data(), out2.data(), 4, ncclFloat32, ncclSum, nb[1], nullptr), ncclSuccess);   // the last: done
        OK(ncclCommGetAsyncError(nb[0], &st));
        CHECK(st == ncclSuccess && out[0] == 3 && out2[3] == 3, "done after the last rank");
        // the same in a group: ncclGroupEnd returns in progress
        ncclGroupStart();
        OK(ncclAllReduce(one.data(), out.data(), 4, ncclFloat32, ncclMax, nb[0], nullptr));
        RES(ncclGroupEnd(), ncclInProgress);
        RES(ncclAllReduce(one2.data(), out2.data(), 4, ncclFloat32, ncclMax, nb[1], nullptr), ncclSuccess);
        OK(ncclCommGetAsyncError(nb[0], &st));
        CHECK(st == ncclSuccess && out[0] == 2, "a non-blocking group");
        RES(ncclCommFinalize(nb[0]), ncclSuccess);
        RES(ncclCommFinalize(nb[0]), ncclInvalidUsage);
        RES(ncclAllReduce(one.data(), out.data(), 4, ncclFloat32, ncclSum, nb[0], nullptr), ncclInvalidUsage);   // finalized
        OK(ncclCommDestroy(nb[0]));
        OK(ncclCommDestroy(nb[1]));
    }
    // InitRankScalable: several ids name one communicator
    {
        ncclUniqueId ids[2];
        ncclGetUniqueId(&ids[0]);
        ncclGetUniqueId(&ids[1]);
        ncclComm_t c[3] = {};
        ncclGroupStart();
        for (int r = 0; r < 3; ++r) OK(ncclCommInitRankScalable(&c[r], 3, r, 2, ids, nullptr));
        OK(ncclGroupEnd());
        int cnt = 0;
        OK(ncclCommCount(c[2], &cnt));
        CHECK(cnt == 3, "scalable count");
        RES(ncclCommInitRankScalable(&c[0], 3, 0, 0, ids, nullptr), ncclInvalidArgument);
        for (auto x : c) ncclCommDestroy(x);
    }
}

static void testSplitShrink() {
    const int n = 5;
    Comms C(n);
    // split by parity, key reversing the order; rank 4 opts out
    std::vector<ncclComm_t> sub(n, nullptr);
    std::vector<ncclResult_t> res;
    onRanks(n, true, [&](int r) {
        return ncclCommSplit(C.c[r], r == 4 ? NCCL_SPLIT_NOCOLOR : r % 2, -r, &sub[r], nullptr);
    }, res);
    CHECK(allOk(res), "split results");
    CHECK(sub[4] == nullptr, "NOCOLOR: no communicator");
    // evens {0, 2} in key order -r: rank 2 first; odds {1, 3}: 3 first
    int rk[4] = {-1, -1, -1, -1}, cnt[4] = {};
    for (int r = 0; r < 4; ++r) {
        ncclCommUserRank(sub[r], &rk[r]);
        ncclCommCount(sub[r], &cnt[r]);
    }
    CHECK(rk[0] == 1 && rk[2] == 0 && rk[1] == 1 && rk[3] == 0 && cnt[0] == 2 && cnt[1] == 2, "split ranks by key");
    std::vector<int> v(4), o(4);
    for (int r = 0; r < 4; ++r) v[r] = r + 1;
    std::vector<int> out(4, 0);
    onRanks(4, true, [&](int r) { return ncclAllReduce(&v[r], &out[r], 1, ncclInt32, ncclSum, sub[r], nullptr); }, res);
    CHECK(allOk(res) && out[0] == 1 + 3 && out[2] == 4 && out[1] == 2 + 4 && out[3] == 6, "all-reduce in each split");
    for (int r = 0; r < 4; ++r) ncclCommDestroy(sub[r]);
    RES(ncclCommSplit(C.c[0], -5, 0, &sub[0], nullptr), ncclInvalidArgument);
    RES(ncclCommSplit(C.c[0], 0, 0, nullptr, nullptr), ncclInvalidArgument);

    // shrink: rank 2 is gone (it never calls); the others agree on the exclusion
    std::vector<ncclComm_t> sh(n, nullptr);
    int ex[1] = {2};
    std::vector<std::thread> th;
    std::vector<ncclResult_t> sr(n, ncclSuccess);
    for (int r = 0; r < n; ++r)
        if (r != 2) th.emplace_back([&, r] { sr[r] = ncclCommShrink(C.c[r], ex, 1, &sh[r], nullptr, NCCL_SHRINK_DEFAULT); });
    for (auto& t : th) t.join();
    CHECK(allOk(sr), "shrink results");
    bool order = true;
    for (int r = 0; r < n; ++r)
        if (r != 2) {
            int k = -1, c = 0;
            ncclCommUserRank(sh[r], &k);
            ncclCommCount(sh[r], &c);
            order &= k == (r < 2 ? r : r - 1) && c == 4;
        }
    CHECK(order, "shrink keeps the order of the remaining ranks");
    RES(ncclCommShrink(C.c[2], ex, 1, &sh[2], nullptr, NCCL_SHRINK_DEFAULT), ncclInvalidArgument);   // excluded
    int bad[1] = {9};
    RES(ncclCommShrink(C.c[0], bad, 1, &sh[0], nullptr, NCCL_SHRINK_DEFAULT), ncclInvalidArgument);
    RES(ncclCommShrink(C.c[0], ex, 1, &sh[0], nullptr, 7), ncclInvalidArgument);
    for (int r = 0; r < n; ++r)
        if (sh[r]) ncclCommDestroy(sh[r]);
}

// ranks that shrink with different exclusion lists: the call fails on each of them
static void testShrinkMismatch() {
    Comms C(4);
    int two[1] = {2}, three[1] = {3};
    ncclComm_t sh[4] = {};
    ncclResult_t r[4] = {};
    ncclConfig_t* cfg = nullptr;
    std::vector<std::thread> th;
    for (int k : {0, 1, 3})
        th.emplace_back([&, k] { r[k] = ncclCommShrink(C.c[static_cast<size_t>(k)], k == 1 ? three : two, 1, &sh[k], cfg, NCCL_SHRINK_DEFAULT); });
    for (auto& t : th) t.join();
    CHECK(r[0] == ncclInvalidUsage && r[1] == ncclInvalidUsage && r[3] == ncclInvalidUsage && !sh[0] && !sh[1] && !sh[3],
          "shrink with different exclusion lists");
}

static void testAbortRevoke() {
    // a rank waiting in an all-reduce while its peer aborts: the wait ends with ncclRemoteError
    {
        ncclUniqueId id;
        ncclGetUniqueId(&id);
        ncclComm_t c[2];
        ncclGroupStart();
        ncclCommInitRank(&c[0], 2, id, 0);
        ncclCommInitRank(&c[1], 2, id, 1);
        ncclGroupEnd();
        std::vector<float> s(4, 1), d(4, 0);
        std::atomic<int> state{0};
        ncclResult_t r0 = ncclSuccess;
        std::thread t0([&] {
            state = 1;
            r0 = ncclAllReduce(s.data(), d.data(), 4, ncclFloat32, ncclSum, c[0], nullptr);
        });
        while (state.load() == 0) std::this_thread::yield();
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        OK(ncclCommAbort(c[1]));
        t0.join();
        CHECK(r0 == ncclRemoteError, "the waiting rank sees the abort");
        ncclResult_t st = ncclSuccess;
        OK(ncclCommGetAsyncError(c[0], &st));
        CHECK(st == ncclRemoteError, "async error after a peer's abort");
        CHECK(std::string(ncclGetLastError(c[0])).find("ncclAllReduce") != std::string::npos, "last error names the call");
        OK(ncclCommAbort(c[0]));
        OK(ncclCommAbort(nullptr));
    }
    // revoke: further collectives fail, shrink still works
    {
        Comms C(3);
        RES(ncclCommRevoke(C.c[0], 1), ncclInvalidArgument);
        OK(ncclCommRevoke(C.c[0], NCCL_REVOKE_DEFAULT));
        int x = 1, y = 0;
        RES(ncclAllReduce(&x, &y, 1, ncclInt32, ncclSum, C.c[0], nullptr), ncclInvalidUsage);
        RES(ncclAllReduce(&x, &y, 1, ncclInt32, ncclSum, C.c[1], nullptr), ncclInvalidUsage);   // the peers' too
        std::vector<ncclComm_t> sh(3, nullptr);
        std::vector<ncclResult_t> res;
        onRanks(3, true, [&](int r) { return ncclCommShrink(C.c[r], nullptr, 0, &sh[r], nullptr, NCCL_SHRINK_DEFAULT); }, res);
        CHECK(allOk(res), "shrink after revoke");
        std::vector<int> v = {1, 2, 3}, o(3, 0);
        onRanks(3, false, [&](int r) { return ncclAllReduce(&v[r], &o[r], 1, ncclInt32, ncclSum, sh[r], nullptr); }, res);
        CHECK(allOk(res) && o == std::vector<int>(3, 6), "all-reduce on the shrunk communicator");
        for (auto c : sh) ncclCommDestroy(c);
    }
}

static void testErrors() {
    Comms C(2);
    std::vector<float> s(4, 1), d(4);
    RES(ncclAllReduce(s.data(), d.data(), 4, ncclFloat32, ncclSum, nullptr, nullptr), ncclInvalidArgument);
    RES(ncclAllReduce(s.data(), d.data(), 4, static_cast<ncclDataType_t>(12), ncclSum, C.c[0], nullptr), ncclInvalidArgument);
    RES(ncclAllReduce(s.data(), d.data(), 4, ncclFloat32, static_cast<ncclRedOp_t>(5), C.c[0], nullptr), ncclInvalidArgument);
    RES(ncclAllReduce(s.data(), d.data(), 4, ncclFloat32, static_cast<ncclRedOp_t>(-1), C.c[0], nullptr), ncclInvalidArgument);
    RES(ncclAllReduce(nullptr, d.data(), 4, ncclFloat32, ncclSum, C.c[0], nullptr), ncclInvalidArgument);
    RES(ncclBroadcast(s.data(), d.data(), 4, ncclFloat32, 2, C.c[0], nullptr), ncclInvalidArgument);
    RES(ncclReduce(s.data(), d.data(), 4, ncclFloat32, ncclSum, -1, C.c[0], nullptr), ncclInvalidArgument);
    RES(ncclGroupEnd(), ncclInvalidUsage);
    // a PreMulSum operation is for its datatype and communicator only
    ncclRedOp_t op;
    float sc = 2;
    RES(ncclRedOpCreatePreMulSum(&op, &sc, ncclFloat32, static_cast<ncclScalarResidence_t>(3), C.c[0]), ncclInvalidArgument);
    RES(ncclRedOpCreatePreMulSum(&op, nullptr, ncclFloat32, ncclScalarHostImmediate, C.c[0]), ncclInvalidArgument);
    OK(ncclRedOpCreatePreMulSum(&op, &sc, ncclFloat32, ncclScalarHostImmediate, C.c[0]));
    CHECK(static_cast<int>(op) == ncclNumOps, "the first PreMulSum is ncclNumOps");
    RES(ncclAllReduce(s.data(), d.data(), 4, ncclFloat64, op, C.c[0], nullptr), ncclInvalidArgument);
    RES(ncclAllReduce(s.data(), d.data(), 4, ncclFloat32, op, C.c[1], nullptr), ncclInvalidArgument);
    RES(ncclRedOpDestroy(ncclSum, C.c[0]), ncclInvalidArgument);
    RES(ncclRedOpDestroy(op, C.c[1]), ncclInvalidArgument);
    OK(ncclRedOpDestroy(op, C.c[0]));
    RES(ncclRedOpDestroy(op, C.c[0]), ncclInvalidArgument);
    // ranks that disagree on the count: the collective fails on both
    std::vector<ncclResult_t> res;
    onRanks(2, false, [&](int r) { return ncclAllReduce(s.data(), d.data(), r ? 3 : 4, ncclFloat32, ncclSum, C.c[r], nullptr); }, res);
    CHECK(res[0] == ncclInvalidUsage && res[1] == ncclInvalidUsage, "mismatched counts");
    // max / min ignore a NaN (fmaxf / fminf); E5M2 sums saturate at 57344 instead of reaching infinity
    {
        const float nan = std::nanf("");
        float in[2][2] = {{1, nan}, {nan, 2}}, out[2][2] = {};
        for (ncclRedOp_t mm : {ncclMax, ncclMin}) {
            onRanks(2, false, [&](int r) { return ncclAllReduce(in[r], out[r], 2, ncclFloat32, mm, C.c[r], nullptr); }, res);
            CHECK(allOk(res) && out[0][0] == 1 && out[0][1] == 2 && out[1][0] == 1 && out[1][1] == 2, "max / min with a NaN");
        }
        uint8_t big[2] = {0x7B, 0x7B}, sum[2] = {0, 0};   // 57344 + 57344
        onRanks(2, false, [&](int r) { return ncclAllReduce(&big[r], &sum[r], 1, ncclFloat8e5m2, ncclSum, C.c[r], nullptr); }, res);
        CHECK(allOk(res) && sum[0] == 0x7B && sum[1] == 0x7B, "e5m2 sum saturates");
    }
    // zero elements: nothing to do, still matched
    onRanks(2, false, [&](int r) { return ncclAllReduce(nullptr, nullptr, 0, ncclFloat32, ncclSum, C.c[r], nullptr); }, res);
    CHECK(allOk(res), "zero-count all-reduce");
}

static void testMemoryAndWindows() {
    void* p = nullptr;
    RES(ncclMemAlloc(nullptr, 64), ncclInvalidArgument);
    RES(ncclMemAlloc(&p, 0), ncclInvalidArgument);
    OK(ncclMemAlloc(&p, 10000));
    if (!p) return;
    CHECK(reinterpret_cast<uintptr_t>(p) % NCCL_WIN_REQUIRED_ALIGNMENT == 0, "ncclMemAlloc aligned for windows");
    int local = 0;
    RES(ncclMemFree(&local), ncclInvalidArgument);
    Comms C(2);
    void* h = nullptr;
    OK(ncclCommRegister(C.c[0], p, 10000, &h));
    RES(ncclCommRegister(C.c[0], p, 10000, nullptr), ncclInvalidArgument);
    RES(ncclCommDeregister(C.c[1], h), ncclInvalidArgument);
    OK(ncclCommDeregister(C.c[0], h));
    RES(ncclCommDeregister(C.c[0], h), ncclInvalidArgument);
    // windows are collective: every rank registers
    std::vector<void*> bufs(2);
    OK(ncclMemAlloc(&bufs[1], 4096));
    bufs[0] = p;
    std::vector<ncclWindow_t> w(2, nullptr);
    std::vector<ncclResult_t> res;
    onRanks(2, false, [&](int r) { return ncclCommWindowRegister(C.c[r], bufs[r], 4096, &w[r], NCCL_WIN_COLL_SYMMETRIC); }, res);
    CHECK(allOk(res) && w[0] && w[1] && w[0] != w[1], "window register");
    RES(ncclCommWindowRegister(C.c[0], static_cast<char*>(p) + 8, 64, &w[0], NCCL_WIN_COLL_SYMMETRIC), ncclInvalidArgument);
    RES(ncclCommWindowRegister(C.c[0], p, 64, &w[0], 5), ncclInvalidArgument);
    RES(ncclCommWindowDeregister(C.c[1], w[0]), ncclInvalidArgument);
    OK(ncclCommWindowDeregister(C.c[0], w[0]));
    OK(ncclCommWindowDeregister(C.c[1], w[1]));
    OK(ncclMemFree(bufs[1]));
    OK(ncclMemFree(p));
    OK(ncclMemFree(nullptr));
}

static void testSimulate() {
    Comms C(2);
    std::vector<float> s(1 << 20, 1), d(1 << 20, 0);
    ncclSimInfo_t si = NCCL_SIM_INFO_INITIALIZER;
    RES(ncclGroupSimulateEnd(&si), ncclInvalidUsage);   // no group
    ncclGroupStart();
    for (int r = 0; r < 2; ++r) OK(ncclAllReduce(s.data(), d.data(), s.size(), ncclFloat32, ncclSum, C.c[r], nullptr));
    ncclSimInfo_t bad = si;
    bad.magic = 0;
    RES(ncclGroupSimulateEnd(&bad), ncclInvalidArgument);
    OK(ncclGroupSimulateEnd(&si));
    CHECK(si.estimatedTime > 0 && d[0] == 0, "simulated: an estimate, nothing run");
    // a group of one small all-reduce is estimated shorter
    ncclSimInfo_t small = NCCL_SIM_INFO_INITIALIZER;
    ncclGroupStart();
    for (int r = 0; r < 2; ++r) OK(ncclAllReduce(s.data(), d.data(), 16, ncclFloat32, ncclSum, C.c[r], nullptr));
    OK(ncclGroupSimulateEnd(&small));
    CHECK(small.estimatedTime < si.estimatedTime, "estimate grows with the bytes");
    // one rank simulates a call its peer never makes: had it been posted, the next would not match
    ncclGroupStart();
    OK(ncclAllReduce(s.data(), d.data(), 3, ncclFloat32, ncclSum, C.c[0], nullptr));
    OK(ncclGroupSimulateEnd(&small));
    // the communicators still work (the simulated operations were not posted)
    std::vector<ncclResult_t> res;
    onRanks(2, false, [&](int r) { return ncclAllReduce(s.data(), d.data(), 8, ncclFloat32, ncclSum, C.c[r], nullptr); }, res);
    CHECK(allOk(res) && d[0] == 2, "group after a simulation");
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
    ncclResetDebugInit();   // deprecated in nccl.h, still exported
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif
}

// a rank that never comes: the ranks that did are told, and the id can be used again
static void testJoinTimeout() {
#if defined(_WIN32)
    _putenv_s("VGRE_NCCL_INIT_TIMEOUT", "1");
#else
    setenv("VGRE_NCCL_INIT_TIMEOUT", "1", 1);
#endif
    ncclUniqueId id;
    ncclGetUniqueId(&id);
    ncclComm_t c[3] = {};
    ncclResult_t r[3] = {};
    std::thread a([&] { r[0] = ncclCommInitRank(&c[0], 3, id, 0); });
    r[1] = ncclCommInitRank(&c[1], 3, id, 1);
    a.join();
    CHECK(r[0] == ncclSystemError && r[1] == ncclSystemError && !c[0] && !c[1], "a rank is missing: creation times out on the others");
    ncclConfig_t cfg = NCCL_CONFIG_INITIALIZER;
    cfg.blocking = 0;
    CHECK(ncclCommInitRankConfig(&c[0], 2, id, 0, &cfg) == ncclInProgress, "non-blocking creation returns");
    ncclResult_t e = ncclInProgress;
    for (int i = 0; i < 5000 && e == ncclInProgress; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        ncclCommGetAsyncError(c[0], &e);
    }
    CHECK(e == ncclSystemError, "and reports the time-out");
    ncclCommDestroy(c[0]);
    c[0] = nullptr;
#if defined(_WIN32)
    _putenv_s("VGRE_NCCL_INIT_TIMEOUT", "");
#else
    unsetenv("VGRE_NCCL_INIT_TIMEOUT");
#endif
    ncclGetUniqueId(&id);
    std::thread b([&] { r[0] = ncclCommInitRank(&c[0], 2, id, 0); });
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    r[1] = ncclCommInitRank(&c[1], 2, id, 1);
    b.join();
    CHECK(r[0] == ncclSuccess && r[1] == ncclSuccess, "a late rank within the limit");
    ncclCommDestroy(c[0]);
    ncclCommDestroy(c[1]);
}

int main() {
    // reductions: every type and reduction, threads and groups, in place and not
    for (ncclDataType_t t : kTypes)
        for (int red = kSum; red <= kPreDev; ++red)
            for (ColKind ck : {kAllReduce, kReduce, kReduceScatter}) {
                testReduction(3, false, ck, t, red, 37, false);
                testReduction(4, true, ck, t, red, 21, red % 2 == 0);
            }
    // several chunks (256 KiB each), counts not a multiple of the chunk, one rank
    for (ColKind ck : {kAllReduce, kReduce, kReduceScatter}) {
        testReduction(3, true, ck, ncclFloat32, kSum, 200003, false);
        testReduction(2, false, ck, ncclFloat64, kAvg, 70001, true);
        testReduction(1, false, ck, ncclInt32, kMax, 9, false);
        testReduction(5, true, ck, ncclFloat16, kPreDev, 140001, false);
    }
    for (int ck = kBroadcast; ck <= kScatter; ++ck)
        for (bool inPlace : {false, true}) {
            testCopy(3, false, static_cast<CopyKind>(ck), 29, inPlace);
            testCopy(4, true, static_cast<CopyKind>(ck), 65537 + 3, inPlace);   // segments across chunks
            testCopy(1, false, static_cast<CopyKind>(ck), 5, inPlace);
        }
    testP2P();
    testComms();
    testSplitShrink();
    testShrinkMismatch();
    testAbortRevoke();
    testErrors();
    testMemoryAndWindows();
    testSimulate();
    testJoinTimeout();
    std::printf("NCCL: %d checks, %d failed\n", gChecks, gFails);
    return gFails ? 1 : 0;
}
