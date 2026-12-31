#include "vgre/core/event.h"
#include <algorithm>  // std::sort/min_element/find_if/... (don't rely on transitive includes)
#include "vgre/core/runtime_engine.h"
#include "vgre/core/virtual_gpu_device.h"
#include "vgre/core/scheduler.h"
#include "vgre/core/stream_dep_tracker.h"
#include "vgre/core/device_residency.h"
#include "vgre/core/shm_manager.h"
#include "vgre/common/logger.h"
#include "vgre/common/os_backend.h"
#include <atomic>
#include <thread>

namespace vgre {
namespace core {

namespace {
// What the processes sharing an event know of its recordings, which are numbered from 1.
struct SharedRecordings {
  std::atomic<uint64_t> last{0};
  // done[n % 64] is n once recording n has completed: recordings on different streams
  // complete in any order
  std::atomic<uint64_t> done[64]{};

  bool completed(uint64_t n) const { return done[n % 64].load(std::memory_order_acquire) >= n; }
  void complete(uint64_t n) {
    residency::hostAccess();   // the other processes cannot see what a GPU holds
    auto &at = done[n % 64];
    for (uint64_t was = at.load(); was < n && !at.compare_exchange_weak(was, n, std::memory_order_acq_rel);) {}
  }
};
static_assert(std::atomic<uint64_t>::is_always_lock_free, "shared between processes");

SharedRecordings &recordings(const ShmManager &segment) { return *static_cast<SharedRecordings *>(segment.getBasePtr()); }
} // namespace

Event::Event() : recorded_(false), flags_(kEventDefault) {}

// Constructor respecting CUDA event creation flags.
// kEventBlockingSync: synchronize() always sleeps on the future, so it changes nothing here.
// kEventDisableTiming: record() skips timestamp capture (faster, no allocation).
Event::Event(unsigned int flags) : recorded_(false), flags_(flags) {
  if (!(flags & kEventInterprocess)) return;
  static std::atomic<uint64_t> next{1};
  auto segment = std::make_shared<ShmManager>();
  if (segment->open("/vgre_ev_" + std::to_string(vgre::os::getpid()) + "_" + std::to_string(next.fetch_add(1)),
                    sizeof(SharedRecordings)) != VGREResult::SUCCESS)
    throw VGREException(VGREResult::ERR_OUT_OF_MEMORY, "no shared memory for an interprocess event");
  new (segment->getBasePtr()) SharedRecordings{};
  shared_ = std::move(segment);
}

std::unique_ptr<Event> Event::open(const std::string &name) {
  auto segment = std::make_shared<ShmManager>();
  if (segment->open(name, sizeof(SharedRecordings), false) != VGREResult::SUCCESS) return nullptr;
  auto event = std::make_unique<Event>(kEventDisableTiming);
  event->shared_ = std::move(segment);
  return event;
}

std::string Event::sharedName() const { return shared_ ? shared_->getName() : std::string(); }

bool Event::isRecorded() const {
  if (shared_) return recordings(*shared_).last.load(std::memory_order_acquire) != 0;
  std::lock_guard<std::mutex> lock(mutex_);
  return recorded_;
}

VGREResult Event::record(StreamId stream) {
  std::lock_guard<std::mutex> lock(mutex_);

  // kEventDisableTiming: skip timestamp capture entirely — use a sentinel
  // future that resolves immediately with the epoch. This avoids the overhead
  // of steady_clock::now() on the hot path when timing is not needed.
  const bool timing = !(flags_ & kEventDisableTiming);

  auto sharedPromise = std::make_shared<std::promise<TimePoint>>();
  future_ = sharedPromise->get_future().share();
  const uint64_t number = shared_ ? recordings(*shared_).last.fetch_add(1, std::memory_order_acq_rel) + 1 : 0;

  auto task = [sharedPromise, timing, number, shared = shared_]() {
    if (shared) recordings(*shared).complete(number);
    try {
      sharedPromise->set_value(timing ? std::chrono::steady_clock::now() : TimePoint{});
    } catch (...) {
    }
  };

  VGREResult res = VGREResult::SUCCESS;
  int priority = 0;
  auto &engine = vgre::core::RuntimeEngine::instance();
  (void)engine.getDevice().getStreamPriority(stream, priority);

  try {
    auto fut = engine.getScheduler().submitStreamTask(stream, task, priority);
    // A scheduler that is shutting down refuses the task: complete the event now, or a later
    // synchronize() would wait for good.
    if (!fut.valid() || (fut.wait_for(std::chrono::seconds(0)) == std::future_status::ready &&
                         fut.get() != VGREResult::SUCCESS))
      task();
  } catch (...) {
    res = VGREResult::ERR_LAUNCH_FAILURE;
  }

  if (res == VGREResult::SUCCESS) {
    recorded_ = true;
    // Snapshot the stream's completion counter so waitEventSatisfied() can
    // determine when all work enqueued before this record() has finished.
    // O(1): reads the leaf counter and stores it in the event snapshot map.
    StreamDepTracker::instance().recordEventCounter(this, stream);
  } else {
    recorded_ = false;
  }
  return res;
}

void Event::recordNow() {
  if (shared_) recordings(*shared_).complete(recordings(*shared_).last.fetch_add(1, std::memory_order_acq_rel) + 1);
  std::promise<TimePoint> now;
  now.set_value(flags_ & kEventDisableTiming ? TimePoint{} : std::chrono::steady_clock::now());
  std::lock_guard<std::mutex> lock(mutex_);
  future_ = now.get_future().share();
  recorded_ = true;
}

std::shared_future<Event::TimePoint> Event::pending() const {
  if (shared_) {   // the latest recording may be another process's
    const uint64_t number = recordings(*shared_).last.load(std::memory_order_acquire);
    if (number == 0) return {};
    return std::async(std::launch::deferred, [shared = shared_, number]() {
             for (int spins = 0; !recordings(*shared).completed(number); ++spins) {
               if (spins < 128) std::this_thread::yield();
               else std::this_thread::sleep_for(std::chrono::microseconds(20));
             }
             residency::hostAccess();   // a GPU copy of what the other process wrote is stale
             return TimePoint{};
           }).share();
  }
  std::lock_guard<std::mutex> lock(mutex_);
  return recorded_ ? future_ : std::shared_future<TimePoint>();
}

VGREResult Event::synchronize() const {
  auto fut = pending();
  if (!fut.valid()) return VGREResult::ERR_INVALID_VALUE;
  Scheduler::blockOn([&fut]() { fut.wait(); });
  return VGREResult::SUCCESS;
}

VGREResult Event::elapsedTime(const Event &start, float &outMs) const {
  if (&start == this) {
    outMs = 0.0f;
    return VGREResult::SUCCESS;
  }

  // Synchronize both events to ensure they have timestamps
  if (start.synchronize() != VGREResult::SUCCESS ||
      this->synchronize() != VGREResult::SUCCESS) {
    return VGREResult::ERR_INVALID_VALUE;
  }

  std::shared_future<TimePoint> startFuture;
  std::shared_future<TimePoint> endFuture;
  {
    std::scoped_lock lock(start.mutex_, mutex_);
    startFuture = start.future_;
    endFuture = future_;
  }
  if (!startFuture.valid() || !endFuture.valid()) {
    return VGREResult::ERR_INVALID_VALUE;
  }

  // Both are valid and resolved at this point
  TimePoint tStart = startFuture.get();
  TimePoint tEnd = endFuture.get();

  std::chrono::duration<float, std::milli> diff = tEnd - tStart;
  outMs = diff.count();

  return VGREResult::SUCCESS;
}

bool Event::isQueryReady() const {
  if (shared_) {
    const auto &r = recordings(*shared_);
    const uint64_t number = r.last.load(std::memory_order_acquire);
    if (number == 0 || !r.completed(number)) return false;
    residency::hostAccess();
    return true;
  }
  std::lock_guard<std::mutex> lock(mutex_);
  if (!recorded_ || !future_.valid())
    return false;

  // Check if the future is ready
  return future_.wait_for(std::chrono::seconds(0)) == std::future_status::ready;
}

} // namespace core
} // namespace vgre
