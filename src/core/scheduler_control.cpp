#include "vgre/core/scheduler.h"
#include "vgre/core/virtual_gpu_device.h"   // resolveStream
#include <algorithm>  // std::sort/min_element/find_if/... (don't rely on transitive includes)
#include "vgre/common/logger.h"
#include "vgre/api/vgre_c_api.h"
#include <thread>
#include <chrono>
#include "vgre/common/cpu_barriers.h"

namespace vgre {
namespace core {

// ── Control ────────────────────────────────────────────────────────────────
extern thread_local int t_workerIdx;
extern thread_local Scheduler *t_scheduler;
extern thread_local const void *t_streamQueue;

bool Scheduler::onWorkerThread() { return t_workerIdx >= 0; }

VGREResult Scheduler::waitStream(StreamId stream) {
  stream = resolveStream(stream);
  VGRE_LOG_DEBUG("Scheduler", "Waiting for stream " + std::to_string(stream));
  std::shared_ptr<StreamQueue> sq;
  bool own = false;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (const auto it = streamQueues_.find(stream); it != streamQueues_.end()) sq = it->second;
    own = t_streamQueue && sq.get() == t_streamQueue;
    if (stream == 0)   // which waits for the others too
      for (const auto &entry : streamQueues_) own = own || (entry.second.get() == t_streamQueue && !entry.second->independent);
  }
  if (own) {
    VGRE_LOG_ERROR("Scheduler", "A task of stream " + std::to_string(stream) +
                                    " tried to wait for its own stream");
    return VGREResult::ERR_BUSY;
  }
  // What the program waits for on stream 0 is all it has to follow.
  std::vector<std::shared_future<void>> before;
  if (stream == 0) before = others(stream);
  // mutex_ is released first: submitting takes streamMutex, then mutex_.
  blockOn([&sq, &before]() {
    for (const auto &end : before) end.wait();
    if (!sq) return;
    std::unique_lock<std::mutex> lock(sq->streamMutex);
    sq->idle.wait(lock, [&sq]() { return !sq->isProcessing && sq->pendingTasks.empty(); });
  });
  VGRE_LOG_DEBUG("Scheduler", "Stream " + std::to_string(stream) + " synchronization complete");
  return VGREResult::SUCCESS;
}

void Scheduler::waitTurn(StreamId stream) {
  if (onWorkerThread() || pending_.load(std::memory_order_acquire) == 0) return;
  stream = resolveStream(stream);
  for (const auto &end : others(stream)) end.wait();
  (void)waitStream(stream);
}

void Scheduler::releaseStream(StreamId stream) {
  const auto idle = [](const std::shared_ptr<StreamQueue> &queue) {
    std::lock_guard<std::mutex> lock(queue->streamMutex);
    return !queue->isProcessing && queue->pendingTasks.empty();
  };
  std::shared_ptr<StreamQueue> queue;
  std::vector<std::shared_ptr<StreamQueue>> released;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (const auto it = streamQueues_.find(stream); it != streamQueues_.end()) {
      if (!it->second->independent) queue = it->second;
      streamQueues_.erase(it);
    }
    if (queue) released_.push_back(queue);   // before it is looked at: stream 0 must not miss it
    released = released_;
  }
  // streamMutex is never taken inside mutex_.
  released.erase(std::remove_if(released.begin(), released.end(), [&](const auto &q) { return !idle(q); }), released.end());
  std::lock_guard<std::mutex> lock(mutex_);
  released_.erase(std::remove_if(released_.begin(), released_.end(),
                                 [&](const auto &q) { return std::find(released.begin(), released.end(), q) != released.end(); }),
                  released_.end());
}

bool Scheduler::isStreamIdle(StreamId stream) {
  stream = resolveStream(stream);
  if (stream == 0 && !others(stream).empty()) return false;
  std::shared_ptr<StreamQueue> sq;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = streamQueues_.find(stream);
    if (it == streamQueues_.end())
      return true;
    sq = it->second;
  }
  std::lock_guard<std::mutex> lock(sq->streamMutex);
  return !sq->isProcessing && sq->pendingTasks.empty();
}

VGREResult Scheduler::waitAll() {
  if (t_scheduler == this) {
    VGRE_LOG_ERROR("Scheduler", "A task tried to wait for all tasks, itself among them");
    return VGREResult::ERR_BUSY;
  }
  blockOn([this]() {
    while (!waitAllFor(std::chrono::seconds(1))) {
    }
  });
  return VGREResult::SUCCESS;
}

bool Scheduler::waitAllFor(std::chrono::milliseconds limit) {
  const auto start = std::chrono::steady_clock::now();
  // Spin for up to 2 ms: short work ends without the cost of the condition variable.
  const auto spinDeadline = start + std::min(limit, std::chrono::milliseconds(2));
  while (std::chrono::steady_clock::now() < spinDeadline) {
    if (pending_.load(std::memory_order_acquire) == 0) return true;
    VGRE_CPU_PAUSE();
  }
  // Workers count down pending_ without the mutex, so a notification can be missed: look again
  // every 10 ms.
  std::unique_lock<std::mutex> lock(mutex_);
  while (pending_.load(std::memory_order_acquire) != 0) {
    if (std::chrono::steady_clock::now() - start >= limit) return false;
    cv_.wait_for(lock, std::chrono::milliseconds(10));
  }
  return true;
}

void Scheduler::blockOn(const std::function<void()> &wait) {
  Scheduler *const s = t_scheduler;
  if (!s) {
    wait();
    return;
  }
  {
    std::lock_guard<std::mutex> lock(s->mutex_);
    if (++s->blockedWorkers_ > static_cast<int>(s->spares_.size()) && !s->shutdown_) {
      const int idx = static_cast<int>(s->spares_.size());
      s->spares_.emplace_back([s, idx]() { s->spareLoop(idx); });
    }
  }
  s->cv_.notify_all();
  struct Unblock {
    Scheduler *s;
    ~Unblock() {
      std::lock_guard<std::mutex> lock(s->mutex_);
      --s->blockedWorkers_;
    }
  } unblock{s};
  wait();
}

int Scheduler::getThreadCount() const { return numThreads_; }

void Scheduler::setThreadCount(int n) {
  if (n <= 0) {
    // Configurable default thread count via VGRE_DEFAULT_THREAD_COUNT
    const char* e = vgre_get_config("VGRE_DEFAULT_THREAD_COUNT");
    if (e) {
        try {
            int v = std::stoi(e);
            if (v > 0 && v <= 256) { n = v; }
        } catch (...) {}
    }
    if (n <= 0) {
        n = static_cast<int>(std::thread::hardware_concurrency());
        if (n <= 0)
            n = 4;
    }
  }
  if (n == numThreads_)
    return;
  if (t_scheduler == this) {
    VGRE_LOG_ERROR("Scheduler", "A task cannot resize the pool it runs on");
    return;
  }

  VGRE_LOG_INFO("Scheduler", "Resizing thread pool from " +
                                 std::to_string(numThreads_) + " to " +
                                 std::to_string(n) + " workers");

  waitAll();

  {
    std::lock_guard<std::mutex> lock(mutex_);   // no lost wakeup (see ~Scheduler)
    shutdown_ = true;
  }
  cv_.notify_all();
  for (auto &w : workers_) {
    if (w.joinable())
      w.join();
  }
  workers_.clear();
  for (auto &t : spares_) {
    if (t.joinable())
      t.join();
  }
  spares_.clear();

  shutdown_ = false;
  numThreads_ = n;
  workerNumaNodes_.assign(numThreads_, -1);
  workerNumaNodeSet_.clear();
  workerDeques_.clear();
  workerDeques_.resize(numThreads_);
  for (int i = 0; i < numThreads_; ++i) {
    workerDeques_[i] = std::make_unique<ChaseLevDeque<WorkItem*>>();
  }
#ifdef ENABLE_VGRE_SPSC
  workerRings_.clear();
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

  VGRE_LOG_INFO("Scheduler", "Thread pool resized to " +
                                 std::to_string(numThreads_) + " workers");
}

uint64_t Scheduler::getCompletedTasks() const { return completed_.load(); }
uint64_t Scheduler::getPendingTasks() const { return pending_.load(); }

void Scheduler::updateStreamPriority(StreamId stream, int newPriority) {
  stream = resolveStream(stream);
  std::lock_guard<std::mutex> lock(mutex_);
  queue_.updatePriority(stream, newPriority);
  for (auto& [node, heap] : numaQueues_)
    heap.updatePriority(stream, newPriority);
}

Scheduler &Scheduler::instance() {
  static Scheduler inst;
  return inst;
}

} // namespace core
} // namespace vgre
