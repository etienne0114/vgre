#include "vgre/core/scheduler.h"
#include <algorithm>  // std::sort/min_element/find_if/... (don't rely on transitive includes)
#include "vgre/common/logger.h"
#include <future>
#include <memory>

namespace vgre {
namespace core {

thread_local int t_workerIdx = -1;
thread_local Scheduler *t_scheduler = nullptr;         // whose worker or spare this thread is
thread_local const void *t_streamQueue = nullptr;      // the stream whose task is running here

// ── Helper functions shared across split implementation files ─────────────
bool Scheduler::enqueueWithWorkerFallback(int workerIdx,
                                        WorkItem&& item,
                                        std::vector<std::unique_ptr<ChaseLevDeque<WorkItem*>>>& workerDeques,
                                        IndexedHeap& globalQueue,
                                        std::mutex& queueMutex) {
  if (workerIdx >= 0 && workerIdx < static_cast<int>(workerDeques.size())) {
    WorkItem* localItem = new WorkItem(std::move(item));
    if (workerDeques[workerIdx]->push(localItem)) {
      return true;
    }
    WorkItem movedBack = std::move(*localItem);
    delete localItem;
    std::lock_guard<std::mutex> lock(queueMutex);
    globalQueue.push(std::move(movedBack));
    return true;
  }
  std::lock_guard<std::mutex> lock(queueMutex);
  globalQueue.push(std::move(item));
  return true;
}

bool Scheduler::hasNumaNode(int numaNode) const {
  if (numaNode < 0) {
    return false;
  }
  // Use unordered_set for O(1) lookup instead of O(n) linear search
  return workerNumaNodeSet_.find(numaNode) != workerNumaNodeSet_.end();
}

// ── Constructor ────────────────────────────────────────────────────────────
Scheduler::Scheduler(int numThreads) : numThreads_(numThreads) {
  if (numThreads_ <= 0) {
    numThreads_ = static_cast<int>(std::thread::hardware_concurrency());
    if (numThreads_ <= 0)
      numThreads_ = 4;
  }

  workerNumaNodes_.resize(numThreads_, -1);
  workerNumaNodeSet_.clear();
  workerDeques_.resize(numThreads_);
  for (int i = 0; i < numThreads_; ++i) {
    workerDeques_[i] = std::make_unique<ChaseLevDeque<WorkItem*>>();
  }
#ifdef ENABLE_VGRE_SPSC
  workerRings_.resize(numThreads_);
  for (int i = 0; i < numThreads_; ++i) {
    workerRings_[i] = std::make_unique<SPSCRing<WorkItem>>();
  }
#endif

  for (int i = 0; i < numThreads_; ++i) {
    workers_.emplace_back([this, i]() {
      this->workerLoop(i);
    });
  }

  buildNumaTopology();

  VGRE_LOG_INFO("Scheduler", "Started thread pool with " +
                                 std::to_string(numThreads_) + " workers");
}

// ── Destructor ─────────────────────────────────────────────────────────────
Scheduler::~Scheduler() {
  // Phase 1: signal shutdown so workers exit their cv_.wait loops. The flag is
  // set under the wait mutex: a worker between evaluating its wait predicate
  // and blocking would otherwise miss the notify and sleep forever (lost
  // wakeup), hanging the join.
  {
    std::lock_guard<std::mutex> lock(mutex_);
    shutdown_ = true;
  }
  cv_.notify_all();

  // Phase 2: drain all per-worker deques and SPSC rings.
  // Workers are waking up right now. Any tasks they haven't popped yet
  // are still in their Chase-Lev deques or SPSC rings.  Execute them on
  // the calling thread so they are never silently dropped.
  {
    WorkItem item;
    for (int i = 0; i < numThreads_; ++i) {
      // Drain Chase-Lev deque
      while (true) {
        WorkItem *p = nullptr;
        if (!workerDeques_[i]->steal(p) || !p) break;   // pop() is the owner's alone
        if (p->execute) {
          try { p->execute(); } catch (...) {}
        }
        pending_.fetch_sub(1, std::memory_order_acq_rel);
        completed_.fetch_add(1, std::memory_order_relaxed);
        delete p;
      }
#ifdef ENABLE_VGRE_SPSC
      // Drain SPSC ring
      while (workerRings_[i]->pop(item)) {
        if (item.execute) {
          try { item.execute(); } catch (...) {}
        }
        pending_.fetch_sub(1, std::memory_order_acq_rel);
        completed_.fetch_add(1, std::memory_order_relaxed);
      }
#endif
    }
    // Drain global priority queue
    {
      while (true) {
        WorkItem qi;
        {
          // Not held while the item runs: a stream task queues its successor here.
          std::lock_guard<std::mutex> lk(mutex_);
          if (queue_.empty()) break;
          qi = std::move(const_cast<WorkItem&>(queue_.top()));
          queue_.pop();
        }
        if (qi.execute) {
          try { qi.execute(); } catch (...) {}
        }
        pending_.fetch_sub(1, std::memory_order_acq_rel);
        completed_.fetch_add(1, std::memory_order_relaxed);
      }
    }
  }
  cv_.notify_all(); // wake workers so they see shutdown_ and exit

  // Phase 3: join workers directly. Phases 1-2 already guarantee shutdown_
  // is set and every queue is drained, so workerLoop's cv_.wait predicate
  // (shutdown_ && allEmpty) is satisfied and each worker returns promptly —
  // no timeout wrapper is needed. A prior version joined via a spawned
  // "joiner" thread to add a timeout, but this destructor can run during
  // static-storage teardown at process exit, where creating a new OS thread
  // is unsafe (Windows explicitly documents CreateThread as unsafe from
  // DLL/CRT-teardown context — the observed symptom was a hard crash inside
  // ucrtbase.dll's exit-handler dispatch, not a hang, so the timeout this
  // was guarding against was never the actual risk).
  for (auto &w : workers_) {
    if (w.joinable()) w.join();
  }
  for (auto &t : spares_) {
    if (t.joinable()) t.join();
  }
  VGRE_LOG_DEBUG("Scheduler", "Shut down — completed " +
                                  std::to_string(completed_.load()) + " tasks");
}

} // namespace core
} // namespace vgre
