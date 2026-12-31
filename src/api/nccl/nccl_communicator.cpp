// NCCL's API (nccl.h 2.28) over VGRE's engine (nccl_core.cpp): communicators, groups, memory,
// windows, errors, configuration. Collectives: nccl_collectives.cpp; send/recv, all-to-all,
// gather and scatter: nccl_p2p.cpp.

#include "vgre/api/nccl_internal.h"
#include "vgre/api/cuda_interceptor.h"
#include "vgre/common/os_backend.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <wincrypt.h>
#elif defined(__linux__)
#include <fcntl.h>
#include <sys/random.h>
#include <unistd.h>
#include <cerrno>
#else
#include <fcntl.h>
#include <unistd.h>
#include <cerrno>
#endif

using namespace vgre_nccl;

namespace {

constexpr unsigned kConfigMagic = 0xcafebeefu;
constexpr unsigned kSimMagic = 0x74685283u;

// ── groups: the calls between ncclGroupStart and the outermost ncclGroupEnd ───────────
struct Deferred {
    ncclComm* c;
    std::function<std::shared_ptr<Op>()> post;
    std::function<void(Op&)> after;   // on success (split / shrink / window: the new objects)
    double bytes;                      // for ncclGroupSimulateEnd
};
thread_local int gDepth = 0;
thread_local std::vector<Deferred> gDeferred;
thread_local ncclResult_t gGroupError = ncclSuccess;

std::mutex gErrMu;
std::string gLastError;

}  // namespace

namespace vgre_nccl {
bool inGroup() { return gDepth > 0; }
ncclResult_t err(ncclComm* c, ncclResult_t r, const std::string& msg) {
    if (r == ncclSuccess || r == ncclInProgress) return r;
    {
        std::lock_guard<std::mutex> lk(gErrMu);
        gLastError = msg;
    }
    if (c) c->lastError = msg;
    warn(msg);
    if (gDepth > 0 && gGroupError == ncclSuccess) gGroupError = r;
    return r;
}
}  // namespace vgre_nccl

namespace {

// a non-blocking communicator's operations that were not done when their call returned
struct Outstanding {
    std::shared_ptr<Op> op;
    std::function<void(Op&)> after;
};
std::mutex gOutMu;
std::map<ncclComm*, std::vector<Outstanding>>& outstanding() {
    static auto* m = new std::map<ncclComm*, std::vector<Outstanding>>();
    return *m;
}

// progress the communicator's outstanding operations; ncclInProgress while any is not done
ncclResult_t progress(ncclComm* c, bool wait) {
    std::vector<Outstanding> mine;
    {
        std::lock_guard<std::mutex> lk(gOutMu);
        auto it = outstanding().find(c);
        if (it == outstanding().end()) return ncclSuccess;
        mine.swap(it->second);
        outstanding().erase(it);
    }
    ncclResult_t res = ncclSuccess;
    std::vector<Outstanding> left;
    for (auto& o : mine) {
        const ncclResult_t r = run(*c->cl, *o.op, wait);
        if (r == ncclInProgress) {
            left.push_back(std::move(o));
        } else if (r == ncclSuccess) {
            if (o.after) o.after(*o.op);
        } else if (c->asyncError == ncclSuccess) {
            c->asyncError = r;
        }
    }
    if (!left.empty()) {
        std::lock_guard<std::mutex> lk(gOutMu);
        auto& v = outstanding()[c];
        v.insert(v.begin(), std::make_move_iterator(left.begin()), std::make_move_iterator(left.end()));
        res = ncclInProgress;
    }
    return res;
}

// a posted operation: a blocking communicator waits for it, a non-blocking one returns
// ncclInProgress until it is done
ncclResult_t complete(ncclComm* c, const std::shared_ptr<Op>& op, const std::function<void(Op&)>& after, const char* what) {
    const ncclResult_t r = run(*c->cl, *op, c->blocking);
    if (r == ncclInProgress) {
        std::lock_guard<std::mutex> lk(gOutMu);
        outstanding()[c].push_back({op, after});
        return r;
    }
    if (r == ncclSuccess) {
        if (after) after(*op);
        return r;
    }
    return err(c, r, std::string(what) + ": the operation failed (" + ncclGetErrorString(r) + ")");
}

}  // namespace

namespace vgre_nccl {
ncclResult_t submit(ncclComm* c, std::function<std::shared_ptr<Op>()> post, std::function<void(Op&)> after, double bytes,
                    const char* what) {
    if (gDepth > 0) {
        gDeferred.push_back({c, std::move(post), std::move(after), bytes});
        return ncclSuccess;
    }
    return complete(c, post(), after, what);
}
}  // namespace vgre_nccl

namespace vgre_nccl {
ncclResult_t checkComm(ncclComm* c, const char* what) {
    if (!c) return err(nullptr, ncclInvalidArgument, std::string(what) + ": comm is NULL");
    if (!c->usable()) return err(c, ncclInvalidUsage, std::string(what) + ": the communicator is finalized or revoked");
    return ncclSuccess;
}
}  // namespace vgre_nccl

namespace {

// ── configuration ────────────────────────────────────────────────────────────────
ncclResult_t readConfig(const ncclConfig_t* in, ncclConfig_t& out, const ncclConfig_t* inherit) {
    ncclConfig_t d = NCCL_CONFIG_INITIALIZER;
    if (inherit) d = *inherit;
    if (in) {
        if (in->magic != kConfigMagic || in->size < offsetof(ncclConfig_t, cgaClusterSize)) return ncclInvalidArgument;
        // a config from an older header has fewer fields: take what it has
        const size_t n = std::min(in->size, sizeof(ncclConfig_t));
        ncclConfig_t tmp = d;
        std::memcpy(&tmp, in, n);
        auto keep = [](int v, int dflt) { return v == NCCL_CONFIG_UNDEF_INT ? dflt : v; };
        d.blocking = keep(tmp.blocking, d.blocking);
        d.cgaClusterSize = keep(tmp.cgaClusterSize, d.cgaClusterSize);
        d.minCTAs = keep(tmp.minCTAs, d.minCTAs);
        d.maxCTAs = keep(tmp.maxCTAs, d.maxCTAs);
        if (tmp.netName) d.netName = tmp.netName;
        d.splitShare = keep(tmp.splitShare, d.splitShare);
        d.trafficClass = keep(tmp.trafficClass, d.trafficClass);
        if (tmp.commName) d.commName = tmp.commName;
        d.collnetEnable = keep(tmp.collnetEnable, d.collnetEnable);
        d.CTAPolicy = keep(tmp.CTAPolicy, d.CTAPolicy);
        if (n > offsetof(ncclConfig_t, shrinkShare)) d.shrinkShare = keep(tmp.shrinkShare, d.shrinkShare);
        if (n > offsetof(ncclConfig_t, nvlsCTAs)) d.nvlsCTAs = keep(tmp.nvlsCTAs, d.nvlsCTAs);
        if (n > offsetof(ncclConfig_t, nChannelsPerNetPeer)) d.nChannelsPerNetPeer = keep(tmp.nChannelsPerNetPeer, d.nChannelsPerNetPeer);
        if (n > offsetof(ncclConfig_t, nvlinkCentricSched)) d.nvlinkCentricSched = keep(tmp.nvlinkCentricSched, d.nvlinkCentricSched);
    }
    // NCCL's checks: booleans 0/1, CTA counts positive, minCTAs <= maxCTAs, the CTA policy one of the three
    auto boolOk = [](int v) { return v == NCCL_CONFIG_UNDEF_INT || v == 0 || v == 1; };
    auto posOk = [](int v) { return v == NCCL_CONFIG_UNDEF_INT || v > 0; };
    if (!boolOk(d.blocking) || !boolOk(d.splitShare) || !boolOk(d.collnetEnable) || !boolOk(d.shrinkShare) ||
        !posOk(d.minCTAs) || !posOk(d.maxCTAs) || (d.cgaClusterSize != NCCL_CONFIG_UNDEF_INT && d.cgaClusterSize < 0) ||
        (d.minCTAs != NCCL_CONFIG_UNDEF_INT && d.maxCTAs != NCCL_CONFIG_UNDEF_INT && d.minCTAs > d.maxCTAs) ||
        (d.CTAPolicy != NCCL_CONFIG_UNDEF_INT && (d.CTAPolicy < NCCL_CTA_POLICY_DEFAULT || d.CTAPolicy > NCCL_CTA_POLICY_ZERO)))
        return ncclInvalidArgument;
    out = d;
    return ncclSuccess;
}

ncclComm* makeComm(const ncclConfig_t& cfg, int rank, int device) {
    auto* c = new ncclComm();
    c->config = cfg;
    c->blocking = cfg.blocking != 0;   // undefined: blocking
    c->rank = rank;
    c->device = device;
    return c;
}

int currentDevice() {
    int d = 0;
    if (vgre::api::CUDAInterceptor::instance().getDevice(&d) != vgre::api::cudaSuccess) d = 0;
    return d;
}

// a new communicator joining the clique of `key`
ncclResult_t initRank(const char* what, ncclComm_t* comm, int nranks, const std::string& key, int rank, ncclConfig_t* config,
                      int device) {
    if (!comm) return err(nullptr, ncclInvalidArgument, std::string(what) + ": comm is NULL");
    if (nranks < 1 || rank < 0 || rank >= nranks)
        return err(nullptr, ncclInvalidArgument, std::string(what) + ": invalid rank " + std::to_string(rank) + " of " + std::to_string(nranks));
    ncclConfig_t cfg;
    if (readConfig(config, cfg, nullptr) != ncclSuccess) return err(nullptr, ncclInvalidArgument, std::string(what) + ": invalid config");
    bool mismatch = false;
    auto cl = cliqueFor(key, nranks, mismatch);
    if (mismatch) return err(nullptr, ncclInvalidUsage, std::string(what) + ": the unique id is in use with another number of ranks");
    ncclComm* c = makeComm(cfg, rank, device);
    c->cl = cl;
    c->key = key;
    *comm = c;
    const ncclResult_t r = submit(
        c,
        [c] {
            auto op = postJoin(*c->cl, c->rank, c->key);
            if (!op) {   // this rank already joined
                op = std::make_shared<Op>();
                op->done = true;
                op->result = ncclInvalidUsage;
            }
            return op;
        },
        [c](Op&) { cliqueJoined(c->key); }, 0, what);
    if (r != ncclSuccess && r != ncclInProgress && gDepth == 0) {   // no communicator
        if (r != ncclInvalidUsage) cliqueJoined(key);   // the clique failed: the id can be used again
        delete c;
        *comm = nullptr;
    }
    return r;
}

std::string idKey(const ncclUniqueId* ids, int n) {
    std::string k;
    for (int i = 0; i < n; ++i) k.append(ids[i].internal, NCCL_UNIQUE_ID_BYTES);
    return k;
}

void fillRandom(char* p, size_t n) {
#if defined(_WIN32)
    HCRYPTPROV prov = 0;
    if (CryptAcquireContextA(&prov, nullptr, nullptr, PROV_RSA_FULL, CRYPT_VERIFYCONTEXT)) {
        CryptGenRandom(prov, static_cast<DWORD>(n), reinterpret_cast<BYTE*>(p));
        CryptReleaseContext(prov, 0);
    }
#else
    size_t got = 0;
#if defined(__linux__)
    while (got < n) {
        const ssize_t r = ::getrandom(p + got, n - got, 0);
        if (r > 0) got += static_cast<size_t>(r);
        else if (!(r < 0 && errno == EINTR)) break;
    }
#endif
    if (got < n) {
        const int fd = ::open("/dev/urandom", O_RDONLY);
        if (fd >= 0) {
            while (got < n) {
                const ssize_t r = ::read(fd, p + got, n - got);
                if (r > 0) got += static_cast<size_t>(r);
                else if (!(r < 0 && errno == EINTR)) break;
            }
            ::close(fd);
        }
    }
#endif
}

// the in-process engine's cost: one operation's fixed cost and the copy bandwidth, measured once
void costModel(double& usPerOp, double& bytesPerUs) {
    static double op = 0, bw = 0;
    static std::once_flag once;
    std::call_once(once, [] {
        std::vector<char> a(size_t{8} << 20, 1), b(size_t{8} << 20);
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 4; ++i) std::memcpy(b.data(), a.data(), a.size());
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        bw = 4.0 * static_cast<double>(a.size()) / std::max(us, 1.0);
        std::mutex m;
        std::condition_variable cv;
        const auto t1 = std::chrono::steady_clock::now();
        for (int i = 0; i < 1000; ++i) {   // a post: lock, notify
            std::lock_guard<std::mutex> lk(m);
            cv.notify_all();
        }
        op = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t1).count() / 1000.0;
    });
    usPerOp = op;
    bytesPerUs = bw;
}

struct Registration {
    void* buff;
    size_t size;
};

std::mutex gMemMu;
std::map<void*, void*>& memAllocs() {   // aligned pointer -> allocation
    static auto* m = new std::map<void*, void*>();
    return *m;
}

}  // namespace

extern "C" {

ncclResult_t ncclMemAlloc(void** ptr, size_t size) {
    VGRE_HOST_ACCESS();
    if (!ptr || size == 0) return err(nullptr, ncclInvalidArgument, "ncclMemAlloc: ptr is NULL or size is 0");
    // aligned for symmetric windows (NCCL_WIN_REQUIRED_ALIGNMENT)
    void* raw = nullptr;
    if (vgre::api::CUDAInterceptor::instance().malloc(&raw, size + NCCL_WIN_REQUIRED_ALIGNMENT) != vgre::api::cudaSuccess || !raw)
        return err(nullptr, ncclSystemError, "ncclMemAlloc: out of memory");
    const uintptr_t a = (reinterpret_cast<uintptr_t>(raw) + NCCL_WIN_REQUIRED_ALIGNMENT - 1) & ~uintptr_t(NCCL_WIN_REQUIRED_ALIGNMENT - 1);
    *ptr = reinterpret_cast<void*>(a);
    std::lock_guard<std::mutex> lk(gMemMu);
    memAllocs()[*ptr] = raw;
    return ncclSuccess;
}

ncclResult_t ncclMemFree(void* ptr) {
    VGRE_HOST_ACCESS();
    if (!ptr) return ncclSuccess;
    void* raw = nullptr;
    {
        std::lock_guard<std::mutex> lk(gMemMu);
        auto it = memAllocs().find(ptr);
        if (it == memAllocs().end()) return err(nullptr, ncclInvalidArgument, "ncclMemFree: not a pointer from ncclMemAlloc");
        raw = it->second;
        memAllocs().erase(it);
    }
    vgre::api::CUDAInterceptor::instance().free(raw);
    return ncclSuccess;
}

ncclResult_t ncclGetVersion(int* version) {
    VGRE_HOST_ARGS(version);
    if (!version) return err(nullptr, ncclInvalidArgument, "ncclGetVersion: version is NULL");
    *version = NCCL_VERSION_CODE;
    return ncclSuccess;
}

ncclResult_t ncclGetUniqueId(ncclUniqueId* uniqueId) {
    VGRE_HOST_ACCESS();
    if (!uniqueId) return err(nullptr, ncclInvalidArgument, "ncclGetUniqueId: uniqueId is NULL");
    std::memset(uniqueId->internal, 0, NCCL_UNIQUE_ID_BYTES);
    fillRandom(uniqueId->internal, NCCL_UNIQUE_ID_BYTES - 8);
    // a process-wide counter in the last bytes: two ids of this process always differ
    static std::atomic<uint64_t> counter{0};
    const uint64_t k = counter.fetch_add(1) + 1;
    std::memcpy(uniqueId->internal + NCCL_UNIQUE_ID_BYTES - 8, &k, 8);
    return ncclSuccess;
}

ncclResult_t ncclCommInitRankConfig(ncclComm_t* comm, int nranks, ncclUniqueId commId, int rank, ncclConfig_t* config) {
    VGRE_HOST_ACCESS();
    return initRank("ncclCommInitRankConfig", comm, nranks, idKey(&commId, 1), rank, config, currentDevice());
}

ncclResult_t ncclCommInitRank(ncclComm_t* comm, int nranks, ncclUniqueId commId, int rank) {
    VGRE_HOST_ACCESS();
    return initRank("ncclCommInitRank", comm, nranks, idKey(&commId, 1), rank, nullptr, currentDevice());
}

ncclResult_t ncclCommInitRankScalable(ncclComm_t* newcomm, int nranks, int myrank, int nId, ncclUniqueId* commIds,
                                      ncclConfig_t* config) {
    VGRE_HOST_ACCESS();
    if (nId < 1 || !commIds) return err(nullptr, ncclInvalidArgument, "ncclCommInitRankScalable: invalid unique ids");
    return initRank("ncclCommInitRankScalable", newcomm, nranks, idKey(commIds, nId), myrank, config, currentDevice());
}

ncclResult_t ncclCommInitAll(ncclComm_t* comms, int ndev, const int* devlist) {
    VGRE_HOST_ACCESS();
    if (!comms || ndev < 1) return err(nullptr, ncclInvalidArgument, "ncclCommInitAll: invalid arguments");
    if (devlist) {
        int count = 0;
        if (vgre::api::CUDAInterceptor::instance().getDeviceCount(&count) != vgre::api::cudaSuccess) count = 0;
        for (int i = 0; i < ndev; ++i) {
            if (devlist[i] < 0 || devlist[i] >= count)
                return err(nullptr, ncclInvalidArgument, "ncclCommInitAll: invalid device " + std::to_string(devlist[i]));
            for (int j = 0; j < i; ++j)
                if (devlist[j] == devlist[i])
                    return err(nullptr, ncclInvalidUsage, "ncclCommInitAll: duplicate device " + std::to_string(devlist[i]));
        }
    }
    ncclUniqueId id;
    ncclGetUniqueId(&id);
    const std::string key = idKey(&id, 1);
    ncclGroupStart();
    ncclResult_t res = ncclSuccess;
    for (int i = 0; i < ndev && res == ncclSuccess; ++i)
        res = initRank("ncclCommInitAll", &comms[i], ndev, key, i, nullptr, devlist ? devlist[i] : i);
    const ncclResult_t e = ncclGroupEnd();
    return res != ncclSuccess ? res : e;
}

ncclResult_t ncclCommFinalize(ncclComm_t comm) {
    VGRE_NCCL_OPERANDS(vgre_nccl::comm(comm));
    if (!comm) return err(nullptr, ncclInvalidArgument, "ncclCommFinalize: comm is NULL");
    if (comm->finalized) return err(comm, ncclInvalidUsage, "ncclCommFinalize: already finalized");
    comm->finalized = true;
    const ncclResult_t r = progress(comm, comm->blocking);
    if (r == ncclInProgress) return r;
    return comm->asyncError;
}

ncclResult_t ncclCommDestroy(ncclComm_t comm) {
    VGRE_NCCL_OPERANDS(vgre_nccl::comm(comm));
    if (!comm) return err(nullptr, ncclInvalidArgument, "ncclCommDestroy: comm is NULL");
    progress(comm, true);   // its operations finish first
    for (ncclWindow_t w : comm->windows) delete reinterpret_cast<Window*>(w);
    for (void* r : comm->registrations) delete static_cast<Registration*>(r);
    delete comm;
    return ncclSuccess;
}

ncclResult_t ncclCommAbort(ncclComm_t comm) {
    VGRE_NCCL_OPERANDS(vgre_nccl::comm(comm));
    if (!comm) return ncclSuccess;   // NCCL: aborting NULL is a no-op
    fail(*comm->cl, ncclRemoteError);   // the other ranks' pending operations fail
    {
        std::lock_guard<std::mutex> lk(gOutMu);
        outstanding().erase(comm);
    }
    cliqueJoined(comm->key);
    for (ncclWindow_t w : comm->windows) delete reinterpret_cast<Window*>(w);
    for (void* r : comm->registrations) delete static_cast<Registration*>(r);
    delete comm;
    return ncclSuccess;
}

ncclResult_t ncclCommRevoke(ncclComm_t comm, int revokeFlags) {
    VGRE_NCCL_OPERANDS(vgre_nccl::comm(comm));
    if (!comm) return err(nullptr, ncclInvalidArgument, "ncclCommRevoke: comm is NULL");
    if (revokeFlags != NCCL_REVOKE_DEFAULT) return err(comm, ncclInvalidArgument, "ncclCommRevoke: revokeFlags must be 0");
    comm->revoked = true;
    fail(*comm->cl, ncclRemoteError);   // in-flight operations stop; only shrink, finalize, destroy and abort remain
    return ncclSuccess;
}

ncclResult_t ncclCommSplit(ncclComm_t comm, int color, int key, ncclComm_t* newcomm, ncclConfig_t* config) {
    VGRE_HOST_ACCESS();
    if (const ncclResult_t r = checkComm(comm, "ncclCommSplit")) return r;
    if (!newcomm) return err(comm, ncclInvalidArgument, "ncclCommSplit: newcomm is NULL");
    if (color < 0 && color != NCCL_SPLIT_NOCOLOR) return err(comm, ncclInvalidArgument, "ncclCommSplit: invalid color");
    ncclConfig_t cfg;
    if (readConfig(config, cfg, &comm->config) != ncclSuccess) return err(comm, ncclInvalidArgument, "ncclCommSplit: invalid config");
    *newcomm = nullptr;
    Part p;
    p.color = color;
    p.key = key;
    ncclComm* c = comm;
    return submit(
        c, [c, p] { return post(*c->cl, c->cl->colls, c->collSeq++, Kind::Split, c->cl->n, c->rank, p); },
        [c, cfg, newcomm](Op& op) {
            auto& cl = op.outClique[static_cast<size_t>(c->rank)];
            if (!cl) return;   // NCCL_SPLIT_NOCOLOR
            ncclComm* nc = makeComm(cfg, op.outRank[static_cast<size_t>(c->rank)], c->device);
            nc->cl = cl;
            *newcomm = nc;
        },
        0, "ncclCommSplit");
}

ncclResult_t ncclCommShrink(ncclComm_t comm, int* excludeRanksList, int excludeRanksCount, ncclComm_t* newcomm, ncclConfig_t* config,
                            int shrinkFlags) {
    VGRE_HOST_ACCESS();
    if (!comm) return err(nullptr, ncclInvalidArgument, "ncclCommShrink: comm is NULL");
    if (comm->finalized) return err(comm, ncclInvalidUsage, "ncclCommShrink: the communicator is finalized");
    if (!newcomm || excludeRanksCount < 0 || (excludeRanksCount > 0 && !excludeRanksList) ||
        (shrinkFlags != NCCL_SHRINK_DEFAULT && shrinkFlags != NCCL_SHRINK_ABORT))
        return err(comm, ncclInvalidArgument, "ncclCommShrink: invalid arguments");
    const int n = comm->cl->n;
    std::vector<int> ex(excludeRanksList, excludeRanksList + excludeRanksCount);
    std::sort(ex.begin(), ex.end());
    for (size_t i = 0; i < ex.size(); ++i)
        if (ex[i] < 0 || ex[i] >= n || (i && ex[i] == ex[i - 1]))
            return err(comm, ncclInvalidArgument, "ncclCommShrink: invalid excluded rank");
    if (std::binary_search(ex.begin(), ex.end(), comm->rank))
        return err(comm, ncclInvalidArgument, "ncclCommShrink: this rank is excluded");
    if (static_cast<int>(ex.size()) >= n) return err(comm, ncclInvalidArgument, "ncclCommShrink: every rank excluded");
    ncclConfig_t cfg;
    if (readConfig(config, cfg, &comm->config) != ncclSuccess) return err(comm, ncclInvalidArgument, "ncclCommShrink: invalid config");
    if (shrinkFlags == NCCL_SHRINK_ABORT) fail(*comm->cl, ncclRemoteError);   // the parent's in-flight operations end first
    *newcomm = nullptr;
    Part p;
    p.exclude = ex;
    ncclComm* c = comm;
    const int expected = n - static_cast<int>(ex.size());
    return submit(
        c, [c, p, expected] { return post(*c->cl, c->cl->shrinks, c->shrinkSeq++, Kind::Shrink, expected, c->rank, p); },
        [c, cfg, newcomm](Op& op) {
            ncclComm* nc = makeComm(cfg, op.outRank[static_cast<size_t>(c->rank)], c->device);
            nc->cl = op.outClique[static_cast<size_t>(c->rank)];
            *newcomm = nc;
        },
        0, "ncclCommShrink");
}

const char* ncclGetErrorString(ncclResult_t result) {
    VGRE_HOST_ARGS();
    switch (result) {
        case ncclSuccess: return "no error";
        case ncclUnhandledCudaError: return "unhandled cuda error (run with NCCL_DEBUG=INFO for details)";
        case ncclSystemError: return "unhandled system error (run with NCCL_DEBUG=INFO for details)";
        case ncclInternalError: return "internal error - please report this issue to the NCCL developers";
        case ncclInvalidArgument: return "invalid argument (run with NCCL_DEBUG=WARN for details)";
        case ncclInvalidUsage: return "invalid usage (run with NCCL_DEBUG=WARN for details)";
        case ncclRemoteError: return "remote process exited or there was a network error";
        case ncclInProgress: return "NCCL operation in progress";
        default: return "unknown result code";
    }
}

const char* ncclGetLastError(ncclComm_t comm) {
    VGRE_NCCL_OPERANDS(vgre_nccl::comm(comm));
    if (comm && !comm->lastError.empty()) return comm->lastError.c_str();
    std::lock_guard<std::mutex> lk(gErrMu);
    return gLastError.c_str();
}

void ncclResetDebugInit(void) {
    VGRE_HOST_ARGS();
    resetDebug();
}

ncclResult_t ncclCommGetAsyncError(ncclComm_t comm, ncclResult_t* asyncError) {
    VGRE_HOST_ACCESS();
    if (!comm || !asyncError) return err(comm, ncclInvalidArgument, "ncclCommGetAsyncError: invalid arguments");
    const ncclResult_t r = progress(comm, false);
    if (comm->asyncError != ncclSuccess) {
        *asyncError = comm->asyncError;
    } else if (r == ncclInProgress) {
        *asyncError = ncclInProgress;
    } else {
        ncclResult_t f;
        {
            std::lock_guard<std::mutex> lk(comm->cl->mu);
            f = comm->cl->failure;
        }
        *asyncError = (f != ncclSuccess && !comm->revoked) ? f : ncclSuccess;   // a peer aborted
    }
    return ncclSuccess;
}

ncclResult_t ncclCommCount(const ncclComm_t comm, int* count) {
    VGRE_NCCL_OPERANDS(vgre_nccl::comm(comm), count);
    if (!comm || !count) return err(comm, ncclInvalidArgument, "ncclCommCount: invalid arguments");
    *count = comm->cl->n;
    return ncclSuccess;
}

ncclResult_t ncclCommCuDevice(const ncclComm_t comm, int* device) {
    VGRE_NCCL_OPERANDS(vgre_nccl::comm(comm), device);
    if (!comm || !device) return err(comm, ncclInvalidArgument, "ncclCommCuDevice: invalid arguments");
    *device = comm->device;
    return ncclSuccess;
}

ncclResult_t ncclCommUserRank(const ncclComm_t comm, int* rank) {
    VGRE_NCCL_OPERANDS(vgre_nccl::comm(comm), rank);
    if (!comm || !rank) return err(comm, ncclInvalidArgument, "ncclCommUserRank: invalid arguments");
    *rank = comm->rank;
    return ncclSuccess;
}

ncclResult_t ncclCommRegister(const ncclComm_t comm, void* buff, size_t size, void** handle) {
    VGRE_HOST_ACCESS();
    if (const ncclResult_t r = checkComm(comm, "ncclCommRegister")) return r;
    if (!handle || (!buff && size)) return err(comm, ncclInvalidArgument, "ncclCommRegister: invalid arguments");
    auto* reg = new Registration{buff, size};
    comm->registrations.insert(reg);
    *handle = reg;
    return ncclSuccess;
}

ncclResult_t ncclCommDeregister(const ncclComm_t comm, void* handle) {
    VGRE_HOST_ACCESS();
    if (!comm) return err(nullptr, ncclInvalidArgument, "ncclCommDeregister: comm is NULL");
    if (!comm->registrations.erase(handle)) return err(comm, ncclInvalidArgument, "ncclCommDeregister: unknown handle");
    delete static_cast<Registration*>(handle);
    return ncclSuccess;
}

ncclResult_t ncclCommWindowRegister(ncclComm_t comm, void* buff, size_t size, ncclWindow_t* win, int winFlags) {
    VGRE_HOST_ACCESS();
    if (const ncclResult_t r = checkComm(comm, "ncclCommWindowRegister")) return r;
    if (!win || (!buff && size) || (winFlags != NCCL_WIN_DEFAULT && winFlags != NCCL_WIN_COLL_SYMMETRIC))
        return err(comm, ncclInvalidArgument, "ncclCommWindowRegister: invalid arguments");
    if (winFlags == NCCL_WIN_COLL_SYMMETRIC && reinterpret_cast<uintptr_t>(buff) % NCCL_WIN_REQUIRED_ALIGNMENT)
        return err(comm, ncclInvalidArgument, "ncclCommWindowRegister: a symmetric window needs NCCL_WIN_REQUIRED_ALIGNMENT");
    *win = nullptr;
    Part p;
    p.size = size;
    p.flags = winFlags;
    ncclComm* c = comm;
    // collective: every rank registers its window
    return submit(
        c, [c, p] { return post(*c->cl, c->cl->windows, c->winSeq++, Kind::Window, c->cl->n, c->rank, p); },
        [c, buff, size, winFlags, win](Op&) {
            auto* w = new Window{c, buff, size, winFlags};
            auto h = reinterpret_cast<ncclWindow_t>(w);
            c->windows.insert(h);
            *win = h;
        },
        0, "ncclCommWindowRegister");
}

ncclResult_t ncclCommWindowDeregister(ncclComm_t comm, ncclWindow_t win) {
    VGRE_HOST_ACCESS();
    if (!comm) return err(nullptr, ncclInvalidArgument, "ncclCommWindowDeregister: comm is NULL");
    if (!comm->windows.erase(win)) return err(comm, ncclInvalidArgument, "ncclCommWindowDeregister: unknown window");
    delete reinterpret_cast<Window*>(win);
    return ncclSuccess;
}

ncclResult_t ncclRedOpCreatePreMulSum(ncclRedOp_t* op, void* scalar, ncclDataType_t datatype, ncclScalarResidence_t residence,
                                      ncclComm_t comm) {
    VGRE_HOST_ACCESS();
    if (const ncclResult_t r = checkComm(comm, "ncclRedOpCreatePreMulSum")) return r;
    if (!op || !scalar || !validType(datatype) || (residence != ncclScalarDevice && residence != ncclScalarHostImmediate))
        return err(comm, ncclInvalidArgument, "ncclRedOpCreatePreMulSum: invalid arguments");
    auto p = std::unique_ptr<PreMul>(new PreMul{datatype, residence == ncclScalarDevice, scalar, {}});
    if (!p->device) std::memcpy(p->imm, scalar, elemSize(datatype));   // read now
    size_t i = 0;
    while (i < comm->preMul.size() && comm->preMul[i]) ++i;
    if (i == comm->preMul.size()) comm->preMul.emplace_back();
    comm->preMul[i] = std::move(p);
    *op = static_cast<ncclRedOp_t>(ncclNumOps + static_cast<int>(i));
    return ncclSuccess;
}

ncclResult_t ncclRedOpDestroy(ncclRedOp_t op, ncclComm_t comm) {
    VGRE_NCCL_OPERANDS(vgre_nccl::comm(comm));
    if (!comm) return err(nullptr, ncclInvalidArgument, "ncclRedOpDestroy: comm is NULL");
    const int i = static_cast<int>(op) - ncclNumOps;
    if (i < 0 || i >= static_cast<int>(comm->preMul.size()) || !comm->preMul[static_cast<size_t>(i)])
        return err(comm, ncclInvalidArgument, "ncclRedOpDestroy: not a PreMulSum operation of this communicator");
    comm->preMul[static_cast<size_t>(i)].reset();
    return ncclSuccess;
}

ncclResult_t ncclGroupStart(void) {
    VGRE_HOST_ARGS();
    ++gDepth;
    return ncclSuccess;
}

ncclResult_t ncclGroupEnd(void) {
    VGRE_HOST_ARGS();
    if (gDepth == 0) return err(nullptr, ncclInvalidUsage, "ncclGroupEnd: no group started");
    if (--gDepth > 0) return ncclSuccess;
    std::vector<Deferred> list;
    list.swap(gDeferred);
    ncclResult_t res = gGroupError;
    gGroupError = ncclSuccess;
    // every operation posted first (in call order), then waited for: an operation never
    // waits for one of this thread's that is not posted yet
    std::vector<std::shared_ptr<Op>> ops;
    ops.reserve(list.size());
    for (auto& d : list) ops.push_back(d.post());
    bool inProgress = false;
    for (size_t i = 0; i < list.size(); ++i) {
        const ncclResult_t r = complete(list[i].c, ops[i], list[i].after, "ncclGroupEnd");
        if (r == ncclInProgress) inProgress = true;
        else if (r != ncclSuccess && res == ncclSuccess) res = r;
    }
    if (res == ncclSuccess && inProgress) res = ncclInProgress;
    return res;
}

ncclResult_t ncclGroupSimulateEnd(ncclSimInfo_t* simInfo) {
    VGRE_HOST_ACCESS();
    if (!simInfo || simInfo->magic != kSimMagic) return err(nullptr, ncclInvalidArgument, "ncclGroupSimulateEnd: invalid simInfo");
    if (gDepth == 0) return err(nullptr, ncclInvalidUsage, "ncclGroupSimulateEnd: no group started");
    // the group's estimated time on this engine: per operation its fixed cost plus the bytes
    // each rank moves at the measured copy bandwidth; the operations are not run
    double usPerOp, bytesPerUs;
    costModel(usPerOp, bytesPerUs);
    double us = 0;
    for (auto& d : gDeferred) us += usPerOp + d.bytes / bytesPerUs;
    simInfo->estimatedTime = static_cast<float>(us);
    if (--gDepth == 0) {
        gDeferred.clear();
        gGroupError = ncclSuccess;
    }
    return ncclSuccess;
}

// ── NCCL's profiling entry points: the same functions under pncclX ─────────────────
ncclResult_t pncclMemAlloc(void** ptr, size_t size) { return ncclMemAlloc(ptr, size); }
ncclResult_t pncclMemFree(void* ptr) { return ncclMemFree(ptr); }
ncclResult_t pncclGetVersion(int* version) { return ncclGetVersion(version); }
ncclResult_t pncclGetUniqueId(ncclUniqueId* uniqueId) { return ncclGetUniqueId(uniqueId); }
ncclResult_t pncclCommInitRankConfig(ncclComm_t* comm, int nranks, ncclUniqueId commId, int rank, ncclConfig_t* config) {
    return ncclCommInitRankConfig(comm, nranks, commId, rank, config);
}
ncclResult_t pncclCommInitRank(ncclComm_t* comm, int nranks, ncclUniqueId commId, int rank) {
    return ncclCommInitRank(comm, nranks, commId, rank);
}
ncclResult_t pncclCommInitAll(ncclComm_t* comm, int ndev, const int* devlist) { return ncclCommInitAll(comm, ndev, devlist); }
ncclResult_t pncclCommFinalize(ncclComm_t comm) { return ncclCommFinalize(comm); }
ncclResult_t pncclCommDestroy(ncclComm_t comm) { return ncclCommDestroy(comm); }
ncclResult_t pncclCommAbort(ncclComm_t comm) { return ncclCommAbort(comm); }
ncclResult_t pncclCommRevoke(ncclComm_t comm, int revokeFlags) { return ncclCommRevoke(comm, revokeFlags); }
ncclResult_t pncclCommSplit(ncclComm_t comm, int color, int key, ncclComm_t* newcomm, ncclConfig_t* config) {
    return ncclCommSplit(comm, color, key, newcomm, config);
}
ncclResult_t pncclCommShrink(ncclComm_t comm, int* excludeRanksList, int excludeRanksCount, ncclComm_t* newcomm, ncclConfig_t* config,
                             int shrinkFlags) {
    return ncclCommShrink(comm, excludeRanksList, excludeRanksCount, newcomm, config, shrinkFlags);
}
ncclResult_t pncclCommInitRankScalable(ncclComm_t* newcomm, int nranks, int myrank, int nId, ncclUniqueId* commIds,
                                       ncclConfig_t* config) {
    return ncclCommInitRankScalable(newcomm, nranks, myrank, nId, commIds, config);
}
const char* pncclGetErrorString(ncclResult_t result) { return ncclGetErrorString(result); }
const char* pncclGetLastError(ncclComm_t comm) { return ncclGetLastError(comm); }
void pncclResetDebugInit(void) { resetDebug(); }
ncclResult_t pncclCommGetAsyncError(ncclComm_t comm, ncclResult_t* asyncError) { return ncclCommGetAsyncError(comm, asyncError); }
ncclResult_t pncclCommCount(const ncclComm_t comm, int* count) { return ncclCommCount(comm, count); }
ncclResult_t pncclCommCuDevice(const ncclComm_t comm, int* device) { return ncclCommCuDevice(comm, device); }
ncclResult_t pncclCommUserRank(const ncclComm_t comm, int* rank) { return ncclCommUserRank(comm, rank); }
ncclResult_t pncclCommRegister(const ncclComm_t comm, void* buff, size_t size, void** handle) {
    return ncclCommRegister(comm, buff, size, handle);
}
ncclResult_t pncclCommDeregister(const ncclComm_t comm, void* handle) { return ncclCommDeregister(comm, handle); }
ncclResult_t pncclCommWindowRegister(ncclComm_t comm, void* buff, size_t size, ncclWindow_t* win, int winFlags) {
    return ncclCommWindowRegister(comm, buff, size, win, winFlags);
}
ncclResult_t pncclCommWindowDeregister(ncclComm_t comm, ncclWindow_t win) { return ncclCommWindowDeregister(comm, win); }
ncclResult_t pncclRedOpCreatePreMulSum(ncclRedOp_t* op, void* scalar, ncclDataType_t datatype, ncclScalarResidence_t residence,
                                       ncclComm_t comm) {
    return ncclRedOpCreatePreMulSum(op, scalar, datatype, residence, comm);
}
ncclResult_t pncclRedOpDestroy(ncclRedOp_t op, ncclComm_t comm) { return ncclRedOpDestroy(op, comm); }
ncclResult_t pncclReduce(const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype, ncclRedOp_t op, int root,
                         ncclComm_t comm, cudaStream_t stream) {
    return ncclReduce(sendbuff, recvbuff, count, datatype, op, root, comm, stream);
}
ncclResult_t pncclBcast(void* buff, size_t count, ncclDataType_t datatype, int root, ncclComm_t comm, cudaStream_t stream) {
    return ncclBcast(buff, count, datatype, root, comm, stream);
}
ncclResult_t pncclBroadcast(const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype, int root, ncclComm_t comm,
                            cudaStream_t stream) {
    return ncclBroadcast(sendbuff, recvbuff, count, datatype, root, comm, stream);
}
ncclResult_t pncclAllReduce(const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype, ncclRedOp_t op,
                            ncclComm_t comm, cudaStream_t stream) {
    return ncclAllReduce(sendbuff, recvbuff, count, datatype, op, comm, stream);
}
ncclResult_t pncclReduceScatter(const void* sendbuff, void* recvbuff, size_t recvcount, ncclDataType_t datatype, ncclRedOp_t op,
                                ncclComm_t comm, cudaStream_t stream) {
    return ncclReduceScatter(sendbuff, recvbuff, recvcount, datatype, op, comm, stream);
}
ncclResult_t pncclAllGather(const void* sendbuff, void* recvbuff, size_t sendcount, ncclDataType_t datatype, ncclComm_t comm,
                            cudaStream_t stream) {
    return ncclAllGather(sendbuff, recvbuff, sendcount, datatype, comm, stream);
}
ncclResult_t pncclAlltoAll(const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype, ncclComm_t comm,
                           cudaStream_t stream) {
    return ncclAlltoAll(sendbuff, recvbuff, count, datatype, comm, stream);
}
ncclResult_t pncclGather(const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype, int root, ncclComm_t comm,
                         cudaStream_t stream) {
    return ncclGather(sendbuff, recvbuff, count, datatype, root, comm, stream);
}
ncclResult_t pncclScatter(const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype, int root, ncclComm_t comm,
                          cudaStream_t stream) {
    return ncclScatter(sendbuff, recvbuff, count, datatype, root, comm, stream);
}
ncclResult_t pncclSend(const void* sendbuff, size_t count, ncclDataType_t datatype, int peer, ncclComm_t comm, cudaStream_t stream) {
    return ncclSend(sendbuff, count, datatype, peer, comm, stream);
}
ncclResult_t pncclRecv(void* recvbuff, size_t count, ncclDataType_t datatype, int peer, ncclComm_t comm, cudaStream_t stream) {
    return ncclRecv(recvbuff, count, datatype, peer, comm, stream);
}
ncclResult_t pncclGroupStart(void) { return ncclGroupStart(); }
ncclResult_t pncclGroupEnd(void) { return ncclGroupEnd(); }
ncclResult_t pncclGroupSimulateEnd(ncclSimInfo_t* simInfo) { return ncclGroupSimulateEnd(simInfo); }

}  // extern "C"
