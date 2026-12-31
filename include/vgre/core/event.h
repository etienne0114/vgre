#ifndef VGRE_CORE_EVENT_H
#define VGRE_CORE_EVENT_H

#include "vgre/common/error_codes.h"
#include "vgre/common/types.h"

#include <chrono>
#include <future>
#include <memory>
#include <mutex>
#include <string>

namespace vgre {
namespace core {

/**
 * @brief Represents a synchronization point in a VGRE stream.
 *
 * Modeled after CUDA Events, this class allows measuring elapsed time
 * and synchronizing host threads against specific points in a stream's
 * execution timeline.
 */
// CUDA event creation flags — subset supported by VGRE.
static constexpr unsigned kEventDefault       = 0x00;
static constexpr unsigned kEventBlockingSync  = 0x01;  // sleep while waiting (always the case here)
static constexpr unsigned kEventDisableTiming = 0x02;  // skip timestamp recording
static constexpr unsigned kEventInterprocess  = 0x04;  // other processes can open it (Event::open)

class ShmManager;

class Event {
public:
  using TimePoint = std::chrono::time_point<std::chrono::steady_clock>;

  Event();
  explicit Event(unsigned int flags);
  ~Event() = default;

  /**
   * @brief The event another process shares under this name: recording it in one process is seen
   *        by queries and waits in all of them. Null if there is no such event.
   */
  static std::unique_ptr<Event> open(const std::string &name);

  /** @brief The name to open() this event by; empty unless it was created with kEventInterprocess. */
  std::string sharedName() const;

  bool isTimed() const { return !(flags_ & kEventDisableTiming); }
  bool isRecorded() const;

  // ── Modifiers ────────────────────────────────────────────────────────────

  /**
   * @brief Submits this event to be recorded by the given stream.
   *
   * When the stream's worker thread reaches this point in its queue, it will
   * capture the current timestamp and resolve the internal future.
   *
   * @param stream The stream on which to record the event.
   * @return VGREResult SUCCESS on success.
   */
  VGREResult record(StreamId stream);

  /**
   * @brief Completes the event on the calling thread: for a task that has already waited for
   *        everything the event stands for (a graph's event-record node).
   */
  void recordNow();

  // ── Operations ───────────────────────────────────────────────────────────

  /**
   * @brief Blocks the calling thread until the event has been recorded.
   * @return VGREResult SUCCESS or an error code if recording failed.
   */
  VGREResult synchronize() const;

  /**
   * @brief The latest recording, invalid if there is none. It stays usable when the event is
   *        recorded again or destroyed, as CUDA requires of cudaStreamWaitEvent.
   */
  std::shared_future<TimePoint> pending() const;

  /**
   * @brief Calculates the elapsed time in milliseconds between a start event
   *        and this (end) event.
   *
   * Both events must be recorded (resolved) before calling this. If either
   * is not yet recorded, this will block until they are.
   *
   * @param start The starting event.
   * @param outMs Output parameter for elapsed milliseconds.
   * @return VGREResult SUCCESS on success, ERROR_NOT_READY if unrecorded
   *         events shouldn't block (though this implementation blocks).
   */
  VGREResult elapsedTime(const Event &start, float &outMs) const;

  /**
   * @brief Queries if the event has been recorded yet (non-blocking).
   * @return true if recorded, false otherwise.
   */
  bool isQueryReady() const;

private:
  mutable std::mutex mutex_;
  std::shared_future<TimePoint> future_;
  bool recorded_;
  unsigned int flags_ = kEventDefault;  // creation flags
  std::shared_ptr<ShmManager> shared_;  // the recordings of an interprocess event
};

} // namespace core
} // namespace vgre

#endif // VGRE_CORE_EVENT_H
