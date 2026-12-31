#ifndef VGRE_API_NCCL_INTERNAL_H
#define VGRE_API_NCCL_INTERNAL_H

// VGRE's NCCL engine. Ranks of a communicator are threads of this process, or one thread
// driving several communicators inside ncclGroupStart/End, or, when VGRE's TCP cluster is up,
// in any of its processes. Every call posts its part of an operation to the clique the
// communicator belongs to:
//   * a collective is the communicator's k-th collective, matched with the other ranks' k-th;
//   * a send to peer p is matched with p's k-th receive from this rank (NCCL's ordering).
// When the last part arrives the operation is ready; the threads waiting on it (the poster
// included) share its work in chunks of elements, each chunk reading every rank's input
// and writing the outputs it determines, so a chunk never reads what another chunk writes
// (in-place calls included). A blocking communicator's call returns when the operation is
// done (inside a group: ncclGroupEnd waits for all of the group's operations, posted in
// call order first); a non-blocking communicator's call returns ncclInProgress until then
// and ncclCommGetAsyncError reports it.
//
// Between processes (a remote clique: its ranks' join found them in more than one) a part is
// sent to the cluster under a key made of the communicator, the operation's kind and its k;
// each rank gets every part, checks and matches them as above, and computes its own outputs.
// Every rank reduces the same inputs in the same order, so all results agree bit for bit.

#include "nccl.h"
#include "vgre/api/library_call.h"
#include "vgre/core/device_residency.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <tuple>
#include <vector>

namespace vgre {
namespace advanced {
struct CollectiveGather;
}  // namespace advanced
}  // namespace vgre

namespace vgre_nccl {

struct Clique;

// a reduction as one rank applies it: PreMulSum multiplies this rank's input by its scalar
enum class Red { Sum, Prod, Max, Min, PreMulSum, SumPostDiv };
struct RedUse {
    Red red = Red::Sum;
    bool deviceScalar = false;
    const void* scalarPtr = nullptr;   // device-resident scalar, read when the operation runs
    unsigned char imm[8] = {};         // host-immediate scalar (or the avg's 1/n), in the datatype
};

enum class Kind { Join, AllReduce, Reduce, Broadcast, AllGather, ReduceScatter, AlltoAll, Gather, Scatter, P2P, Split, Shrink, Window };

// one rank's part of an operation
struct Part {
    const void* send = nullptr;
    void* recv = nullptr;
    size_t count = 0;
    ncclDataType_t dt = ncclFloat32;
    RedUse op;
    int root = 0;
    int color = 0, key = 0;          // split
    std::vector<int> exclude;        // shrink (sorted)
    size_t size = 0;                 // window
    int flags = 0;                   // window
};

struct Op {
    Kind kind = Kind::Join;
    int expected = 0;
    int posted = 0;
    std::vector<Part> parts;         // by rank (P2P: [0] the send, [1] the receive)
    std::vector<char> present;
    std::atomic<bool> ready{false};
    bool done = false;                // under the clique's lock
    ncclResult_t result = ncclSuccess;
    size_t nChunks = 0, chunkElems = 1;
    std::atomic<size_t> next{0}, finished{0};
    // split / shrink: each rank's new clique and rank (no clique: NCCL_SPLIT_NOCOLOR)
    std::vector<std::shared_ptr<Clique>> outClique;
    std::vector<int> outRank;
    std::chrono::steady_clock::time_point deadline = std::chrono::steady_clock::time_point::max();   // a join's
    // between processes: the parts being gathered, and the slot this process computes for
    std::shared_ptr<vgre::advanced::CollectiveGather> gather;
    bool gathered = false;
    int self = -1;
    uint64_t k = 0;
    std::string childId;
    std::shared_ptr<Op> childJoin;    // split / shrink: then the new communicator's ranks join
};

struct Clique {
    explicit Clique(int n_) : n(n_) {}
    const int n;
    std::mutex mu;
    std::condition_variable cv;
    std::shared_ptr<Op> join;                                   // the communicators' creation
    std::map<uint64_t, std::shared_ptr<Op>> colls, shrinks, windows;
    std::map<std::tuple<int, int, uint64_t>, std::shared_ptr<Op>> p2p;   // (src, dst, k)
    ncclResult_t failure = ncclSuccess;                          // set by abort / revoke
    // ranks in several processes: operations go through the cluster, under keys made from `key`
    bool remote = false;
    std::pair<uint64_t, uint64_t> key{0, 0}, session{0, 0};   // session: the join's gather
    std::vector<std::weak_ptr<vgre::advanced::CollectiveGather>> gathers;   // in flight, for abort / revoke
};

struct PreMul {
    ncclDataType_t dt;
    bool device;
    const void* ptr;
    unsigned char imm[8];
};

struct Window {
    ncclComm_t comm;
    void* buff;
    size_t size;
    int flags;
};

// element type helpers
size_t elemSize(ncclDataType_t dt);
bool validType(int dt);
void storeAs(ncclDataType_t dt, void* p, double v);   // one element of the type, rounded

// operations
std::shared_ptr<Op> post(Clique& cl, std::map<uint64_t, std::shared_ptr<Op>>& slots, uint64_t k, Kind kind, int expected,
                         int rank, const Part& part);
std::shared_ptr<Op> postP2P(Clique& cl, int src, int dst, uint64_t k, int side, const Part& part);
// `key`: the communicator's unique id
std::shared_ptr<Op> postJoin(Clique& cl, int rank, const std::string& key);
// run the operation's chunks while it has any; wait for it if `wait`. Returns its result,
// or ncclInProgress if not waiting and it is not done.
ncclResult_t run(Clique& cl, Op& op, bool wait);
void fail(Clique& cl, ncclResult_t why);

std::shared_ptr<Clique> cliqueFor(const std::string& key, int nranks, bool& mismatch);
void cliqueJoined(const std::string& key);

// NCCL_DEBUG (WARN / INFO / …): warnings printed as NCCL does; ncclResetDebugInit re-reads it
void resetDebug();
void warn(const std::string& msg);

// the API's shared parts: an error (recorded for ncclGetLastError and, inside a group, for its
// end); the usability check of a communicator; posting an operation, deferred inside a group;
// a collective's argument checks and posting
ncclResult_t err(ncclComm* c, ncclResult_t r, const std::string& msg);
ncclResult_t checkComm(ncclComm* c, const char* what);
ncclResult_t submit(ncclComm* c, std::function<std::shared_ptr<Op>()> post, std::function<void(Op&)> after, double bytes,
                    const char* what);
enum Need { kNone = 0, kSend = 1, kRecv = 2 };
ncclResult_t collective(const char* what, Kind kind, ncclComm* c, const void* send, void* recv, size_t count,
                        ncclDataType_t dt, int op, int root, int need, double bytes);
// bytes per rank each kind moves, per element of the call's count (ncclGroupSimulateEnd)
inline double ringFactor(int n) { return n > 1 ? static_cast<double>(n - 1) / n : 0.0; }

struct CommOperand {};
inline CommOperand comm(ncclComm_t) { return {}; }
inline void hostOperand(const CommOperand&) {}
template <typename T>
inline void hostOperand(T* p) { ::vgre::core::residency::hostPointer(p); }
template <typename... A>
inline void hostOperands(const A&... a) {
    if (!::vgre::core::residency::anyInstalled()) return;
    (void)std::initializer_list<int>{(hostOperand(a), 0)...};
}

}  // namespace vgre_nccl

struct ncclComm {
    std::shared_ptr<vgre_nccl::Clique> cl;
    std::string key;                       // registry key until every rank has joined
    int rank = 0;
    int device = 0;
    bool blocking = true;
    ncclConfig_t config{};
    uint64_t collSeq = 0, shrinkSeq = 0, winSeq = 0;
    std::map<int, uint64_t> sendSeq, recvSeq;
    std::shared_ptr<vgre_nccl::Op> joinOp;
    std::vector<std::shared_ptr<vgre_nccl::Op>> outstanding;   // a non-blocking communicator's operations
    ncclResult_t asyncError = ncclSuccess;
    bool finalized = false, revoked = false;
    std::vector<std::unique_ptr<vgre_nccl::PreMul>> preMul;   // ncclNumOps + i
    std::set<void*> registrations;
    std::set<ncclWindow_t> windows;
    std::string lastError;
    bool usable() const { return !finalized && !revoked; }
};

// GPU-resident memory (vgre/core/device_residency.h) at a collective or point-to-point
// call: the call syncs only its own buffers. A communicator reaches the other ranks'
// buffers too, but each rank's own call syncs its buffers before it posts them to the
// clique, and every rank's outputs are written only by the operation it posted, so the
// communicator itself needs no sync.
#define VGRE_NCCL_OPERANDS(...) ::vgre_nccl::hostOperands(__VA_ARGS__)

// The place of a call on its stream (vgre/api/library_call.h). The calls of a group become one
// operation when the group ends, so a group cannot be captured.
VGRE_SHARED_ARGUMENT(ncclComm);
namespace vgre_nccl { bool inGroup(); }
#define VGRE_NCCL_CALL(function, ...)                                                          \
    if (::vgre_nccl::inGroup() && !::vgre::api::libraryTurnOnly(stream)) return ncclInvalidUsage; \
    VGRE_LIBRARY_CALL(stream, ncclInvalidUsage, function, __VA_ARGS__)

#endif  // VGRE_API_NCCL_INTERNAL_H
