#include "vgre/core/scheduler.h"

#include <chrono>
#include <algorithm>  // std::sort/min_element/find_if/... (don't rely on transitive includes)
#include "vgre/common/logger.h"

#include <sstream>
#include <cstring>

#include "vgre/common/os_backend.h"
#include "vgre/common/cpu_barriers.h"

namespace vgre {
namespace core {

extern thread_local int t_workerIdx;
extern thread_local Scheduler *t_scheduler;

// ── Worker loop ────────────────────────────────────────────────────────────
void Scheduler::workerLoop(int workerIdx) {
  t_workerIdx = workerIdx;
  t_scheduler = this;
  // workerNumaNodes_ is a per-worker NUMA-locality hint written once by
  // buildNumaTopology() (which runs after the workers are spawned because
  // affinity pinning needs the live thread handles).  Reading it here therefore
  // races that write — but it is a benign perf hint (worst case: a steal targets
  // a non-local node during the first microseconds).  Use atomic load/store
  // (acquire/release) on the individual ints so the access is well-defined and
  // race-detector-clean, WITHOUT a topology barrier (a blocking/spinning barrier
  // here livelocks the constructor thread under CPU oversubscription).
  int myNode = (workerIdx >= 0 && workerIdx < static_cast<int>(workerNumaNodes_.size()))
               ? VGRE_ATOMIC_LOAD_ACQUIRE(&workerNumaNodes_[workerIdx])
               : -1;

  while (true) {
    WorkItem item;
    bool gotItem = false;

    // 1. Pop from own deque (lock-free, O(1))
    {
      WorkItem* p = nullptr;
      if (workerDeques_[workerIdx]->pop(p) && p) {
        item = std::move(*p);
        delete p;
        gotItem = true;
      }
    }

    // 2. Heterogeneous Workload Balancing — NUMA-aware work stealing.
    // Prefer stealing from workers on the SAME NUMA node (data is cache-local).
    // Fall back to remote-NUMA workers only after exhausting local options.
    // This reduces cross-NUMA cache invalidation under large-scale workloads.
    if (!gotItem) {
      // Two-phase steal: first try same-NUMA workers, then any worker
      for (int phase = 0; phase < 2 && !gotItem; ++phase) {
        for (int i = 1; i < numThreads_; ++i) {
          int targetIdx = (workerIdx + i) % numThreads_;
          bool sameNuma = (myNode >= 0 &&
                           targetIdx < static_cast<int>(workerNumaNodes_.size()) &&
                           VGRE_ATOMIC_LOAD_ACQUIRE(&workerNumaNodes_[targetIdx]) == myNode);
          if (phase == 0 && !sameNuma) continue; // phase 0: same NUMA only
          if (phase == 1 && sameNuma)  continue; // phase 1: remote NUMA only
          WorkItem* p = nullptr;
          if (workerDeques_[targetIdx]->steal(p) && p) {
            item = std::move(*p);
            delete p;
            gotItem = true;
            break;
          }
        }
      }
    }

    // 2b. Drain own per-worker SPSC ring (lock-free, single consumer).
#ifdef ENABLE_VGRE_SPSC
    if (!gotItem) {
        if (workerRings_[workerIdx]->pop(item)) gotItem = true;
    }
#endif

    // 2c. Exponential backoff with jitter before blocking (Fix 4).
    // Spinning briefly before entering cv_.wait() reduces wakeup latency for
    // bursty workloads without burning CPU when truly idle.
    // The spin count is randomised (jitter) to avoid thundering-herd synchronisation
    // between workers all waking at the same time after a burst.
    // Implementation: simple PRNG using the worker index as a seed component —
    // no shared state, no synchronisation, deterministic per-thread distribution.
    if (!gotItem) {
        // Per-thread xorshift64 state (initialised once, evolves per iteration)
        static thread_local uint64_t t_spin_rng = static_cast<uint64_t>(workerIdx + 1) * 6364136223846793005ULL;
        // Xorshift64 step — period 2^64-1, state never zero
        t_spin_rng ^= t_spin_rng << 13;
        t_spin_rng ^= t_spin_rng >> 7;
        t_spin_rng ^= t_spin_rng << 17;
        // Jittered spin count: 4 to 68 iterations (low range keeps latency tight)
        const int spinCount = 4 + static_cast<int>(t_spin_rng & 63);
        for (int s = 0; s < spinCount && !gotItem; ++s) {
#ifdef ENABLE_VGRE_SPSC
            if (workerRings_[workerIdx]->pop(item)) { gotItem = true; break; }
#endif
            // Yield the hyperthreading slot — cheaper than a full sleep and
            // keeps the core available for the OS scheduler.
            VGRE_CPU_PAUSE();
        }
    }

    // 3. Fallback: wait on global / NUMA-local priority queue
    if (!gotItem) {
      std::unique_lock<std::mutex> lock(mutex_);
      // Work in another worker's deque counts too: it can be stolen. Pushing there does not
      // take the mutex, so its notification can fall between this check and the wait; looking
      // again every 100 ms turns that into a short delay instead of a stranded task. (The
      // interval is what an idle process costs: every worker wakes that often.)
      cv_.wait_for(lock, std::chrono::milliseconds(100), [this, myNode, workerIdx] {
        if (shutdown_) return true;
        if (!queue_.empty()) return true;
        for (const auto &deque : workerDeques_)
          if (deque->size() > 0) return true;
#ifdef ENABLE_VGRE_SPSC
        if (!workerRings_[workerIdx]->empty()) return true;
#endif
        if (myNode >= 0) {
          auto it = numaQueues_.find(myNode);
          if (it != numaQueues_.end() && !it->second.empty()) return true;
        }
        return false;
      });

      bool allEmpty = queue_.empty();
      if (allEmpty && myNode >= 0) {
        auto it = numaQueues_.find(myNode);
        if (it != numaQueues_.end() && !it->second.empty()) allEmpty = false;
      }
      if (shutdown_ && allEmpty) return;

      if (myNode >= 0) {
        auto it = numaQueues_.find(myNode);
        if (it != numaQueues_.end() && !it->second.empty()) {
          item = std::move(const_cast<WorkItem&>(it->second.top()));
          it->second.pop();
          gotItem = true;
        } else if (!queue_.empty()) {
          item = std::move(const_cast<WorkItem&>(queue_.top()));
          queue_.pop();
          gotItem = true;
        }
      } else if (!queue_.empty()) {
        item = std::move(const_cast<WorkItem&>(queue_.top()));
        queue_.pop();
        gotItem = true;
      }
    }

    if (!gotItem) continue;

    runItem(item);
  }
}

// ── Running one item ───────────────────────────────────────────────────────
void Scheduler::runItem(WorkItem &item) {
  try {
    if (item.execute) {
      bool affinityShifted = false;
#if defined(__linux__)
      cpu_set_t oldAffinity;
      if (pthread_getaffinity_np(pthread_self(), sizeof(cpu_set_t), &oldAffinity) == 0) {
          cpu_set_t allCores;
          CPU_ZERO(&allCores);
          for (int k = 0; k < CPU_SETSIZE; k++) CPU_SET(k, &allCores);
          if (pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &allCores) == 0) {
              affinityShifted = true;
          }
      }
#endif

      item.execute();

      if (affinityShifted) {
#if defined(__linux__)
          pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &oldAffinity);
#endif
      }
    }
  } catch (...) {
    VGRE_LOG_ERROR("Scheduler", "Unhandled exception in scheduled task");
  }

  pending_.fetch_sub(1, std::memory_order_acq_rel);
  completed_.fetch_add(1, std::memory_order_relaxed);
  cv_.notify_all();
}

// ── Spare threads ──────────────────────────────────────────────────────────
bool Scheduler::takeQueued(WorkItem &item) {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!queue_.empty()) {
      item = std::move(const_cast<WorkItem &>(queue_.top()));
      queue_.pop();
      return true;
    }
    for (auto &[node, heap] : numaQueues_) {
      (void)node;
      if (heap.empty()) continue;
      item = std::move(const_cast<WorkItem &>(heap.top()));
      heap.pop();
      return true;
    }
  }
  for (auto &deque : workerDeques_) {
    WorkItem *p = nullptr;
    if (deque->steal(p) && p) {
      item = std::move(*p);
      delete p;
      return true;
    }
  }
  return false;
}

void Scheduler::spareLoop(int spareIdx) {
  // Past the last worker's index: what this thread enqueues goes to the shared queue.
  t_workerIdx = numThreads_ + spareIdx;
  t_scheduler = this;
  while (true) {
    {
      std::unique_lock<std::mutex> lock(mutex_);
      if (blockedWorkers_ <= spareIdx) {   // not needed now
        if (shutdown_) return;
        cv_.wait_for(lock, std::chrono::milliseconds(100),
                     [&]() { return shutdown_ || blockedWorkers_ > spareIdx; });
        continue;
      }
    }
    WorkItem item;
    if (takeQueued(item)) {
      runItem(item);
      continue;
    }
    // Pushes to the workers' own deques are not announced under the mutex: look again soon.
    std::unique_lock<std::mutex> lock(mutex_);
    if (queue_.empty())
      cv_.wait_for(lock, std::chrono::milliseconds(5));
  }
}

} // namespace core
} // namespace vgre
