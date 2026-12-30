#ifndef VGRE_ADVANCED_TCP_CLUSTER_COLLECTIVE_OPS_MANAGER_H
#define VGRE_ADVANCED_TCP_CLUSTER_COLLECTIVE_OPS_MANAGER_H

#include "vgre/common/error_codes.h"
#include "vgre/advanced/tcp_cluster_protocol.h"
#include <cstdint>
#include <cstddef>
#include <chrono>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <utility>
#include <vector>
#include <mutex>
#include <condition_variable>
#include <atomic>

namespace vgre {
namespace advanced {

// Forward declarations
class TCPClusterManager;

// One gather: `expected` participants, spread over the cluster's processes, each post their
// data under the same key; when all are in, every process that posted has all of them.
struct CollectiveGather {
  using Key = std::pair<uint64_t, uint64_t>;
  Key key;
  Key session; // see gatherPost
  uint32_t expected = 0;
  std::map<uint32_t, std::vector<uint8_t>> parts; // by rank; read once gatherWait succeeded

private:
  friend class CollectiveOpsManager;
  enum class State { Pending, Done, Failed };
  struct Incoming { // a part still arriving
    std::shared_ptr<void> conn;
    std::vector<uint8_t> data;
    uint64_t total = 0;
  };
  State state = State::Pending;
  VGREResult error = VGREResult::SUCCESS;
  std::chrono::steady_clock::time_point deadline{}; // of this process's participants
  std::map<uint32_t, Incoming> incoming;
  std::map<uint32_t, std::shared_ptr<void>> from; // master: the connection a part came by
};

/**
 * CollectiveOpsManager - Handles distributed collective operations
 * 
 * This module encapsulates all collective operation functionality including:
 * - allReduce (sum reduction across all nodes)
 * - barrier synchronization
 * - SIMD-optimized reduction algorithms
 * - gathers of keyed data among any participants (what NCCL's collectives run on)
 *
 * Workers are connected to the master only, so every participant's data goes to the master,
 * which completes a collective and sends each worker process what it does not have.
 */
class CollectiveOpsManager {
public:
  explicit CollectiveOpsManager(TCPClusterManager* parent);
  ~CollectiveOpsManager() = default;

  // Collective operations
  VGREResult allReduce(void* ptr, size_t count, int datatype,
                       ReductionOp op = ReductionOp::Sum);
  VGREResult barrier();

  // Post participant `rank`'s data; several participants of one process may post to a key.
  // `session` names an earlier gather of the same participants, or this one: when a process
  // that took part in it is gone, this gather fails at once, whether or not that process had
  // posted. {0, 0}: only processes that posted are watched.
  std::shared_ptr<CollectiveGather> gatherPost(const CollectiveGather::Key& key, const CollectiveGather::Key& session,
                                               uint32_t expected, uint32_t rank, std::vector<uint8_t> data, int timeoutMs);
  // SUCCESS when every part is in; ERR_BUSY if not and !wait. ERR_TIMEOUT past the deadline,
  // ERR_IO if a participant's connection is gone, ERR_INVALID_VALUE if two participants posted
  // the same rank or disagree on `expected`: the other processes' waits then fail as well.
  VGREResult gatherWait(const std::shared_ptr<CollectiveGather>& g, bool wait);
  void gatherCancel(const std::shared_ptr<CollectiveGather>& g, VGREResult why);
  // The session's gathers fail with ERR_IO on every process, those not posted yet included.
  void sessionCancel(const CollectiveGather::Key& session);

  // a COLLECTIVE_PART packet's payload; conn: the master's connection it came by
  void onPart(const std::shared_ptr<void>& conn, const uint8_t* payload, size_t size);
  void sweep(); // master, from the server loop: fail the gathers of connections that are gone
  void reset(); // the cluster is down: pending collectives fail

  // SIMD-optimized reduction (supports Sum, Prod, Max, Min)
  template<typename T>
  void applyReduce(T* dst, const T* src, size_t count, ReductionOp op);

  // FP16/BF16 reduction: upcasts to float for Sum, accumulates, then downcasts.
  // dst and src point to raw uint16_t buffers (2 bytes per element).
  // datatype should be ArgType::FLOAT16 or ArgType::BFLOAT16.
  void applyReduceFp16(uint8_t* dst, const uint8_t* src, size_t count, ReductionOp op, int datatype);

private:
  using Combine = std::function<void(uint8_t* acc, const uint8_t* in)>;
  // A collective of every node: the workers' data combined into the master's, the result on all.
  VGREResult nodeCollective(uint8_t* data, size_t bytes, uint64_t signature, const Combine& combine);
  VGREResult masterCollective(uint8_t* data, size_t bytes, uint64_t signature, const Combine& combine, int timeoutMs);
  VGREResult workerCollective(uint8_t* data, size_t bytes, uint64_t signature, int timeoutMs);

  struct NodeMessage {
    uint64_t seq = 0, signature = 0, total = 0;
    std::vector<uint8_t> data;
    bool complete = false;
  };
  struct NodeInbox {
    std::shared_ptr<void> conn;
    std::deque<NodeMessage> queue;
    int skip = 0; // collectives that failed before this worker's data came: refuse that data
  };

  bool sendPart(const std::shared_ptr<void>& conn, CollectivePartPacket header, const uint8_t* data, size_t bytes);
  void sendFailure(const std::shared_ptr<void>& conn, const CollectiveGather::Key& key, uint32_t flags, VGREResult why);
  void onNodePart(const std::shared_ptr<void>& conn, const CollectivePartPacket& header, const uint8_t* data, size_t n);
  bool connected(const std::shared_ptr<void>& conn) const;
  std::vector<std::shared_ptr<void>> workers() const;
  VGREResult refusalLocked(const CollectiveGather::Key& key, const CollectiveGather::Key& session) const;
  void failLocked(CollectiveGather& g, VGREResult why);
  void tellFailure(const CollectiveGather& g);
  void deliver(const CollectiveGather& g);
  void finishLocked(CollectiveGather& g);

  // Locks: a caller may hold the cluster's clients_mutex_ when taking mu_, never the reverse.
  std::mutex mu_;
  std::condition_variable cv_;
  std::map<CollectiveGather::Key, std::shared_ptr<CollectiveGather>> gathers_;
  std::map<CollectiveGather::Key, std::vector<std::shared_ptr<void>>> sessions_; // master: their connections
  std::set<CollectiveGather::Key> broken_;                     // sessions cancelled
  // master: gathers that failed, for participants whose data is still to come (the latest 4096)
  std::map<CollectiveGather::Key, VGREResult> failed_;
  std::deque<CollectiveGather::Key> failedOrder_;
  std::mutex nodeCallMu_;              // one node-wide collective at a time in this process
  std::map<void*, NodeInbox> inbox_;   // master: by connection
  uint64_t nodeSeq_ = 0;               // worker: this call's number, and its reply
  NodeMessage reply_;
  VGREResult replyError_ = VGREResult::SUCCESS;

  TCPClusterManager* parent_;
};

} // namespace advanced
} // namespace vgre

#endif // VGRE_ADVANCED_TCP_CLUSTER_COLLECTIVE_OPS_MANAGER_H
