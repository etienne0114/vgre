#include "vgre/api/cuda_interceptor.h"
#include "vgre/common/platform.h"
#include "vgre/api/vgre_c_api.h"
#include "vgre/common/logger.h"
#include "vgre/common/input_validation.h"
#include "vgre/core/memory_manager.h"
#include "vgre/core/runtime_engine.h"
#include "vgre/core/scheduler.h"
#include "vgre/core/texture_manager.h"
#include "vgre/core/virtual_gpu_device.h"
#include "vgre/advanced/runtime_profiler.h"

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#include "vgre/common/os_backend.h"
#if defined(_WIN32)
#include <malloc.h>
#endif

namespace vgre {
namespace api {


namespace {
static thread_local cudaError_t g_lastError = cudaSuccess;
}

CUDAInterceptor::CUDAInterceptor() = default;
CUDAInterceptor::~CUDAInterceptor() = default;

// ── Init ───────────────────────────────────────────────────────────────────
cudaError_t CUDAInterceptor::init() {
  if (initialized_ && core::RuntimeEngine::instance().isInitialized())
    return cudaSuccess;

  auto r = core::RuntimeEngine::instance().initialize();
  if (r != VGREResult::SUCCESS) {
    g_lastError = convertResult(r);
    return g_lastError;
  }

  initialized_ = true;
  VGRE_LOG_INFO("CUDAInterceptor", "CUDA compatibility layer initialized");
  return cudaSuccess;
}

// ── Device Management ──────────────────────────────────────────────────────
cudaError_t CUDAInterceptor::getDeviceCount(int *count) {
  if (!initialized_ || !core::RuntimeEngine::instance().isInitialized()) {
    auto err = init();
    if (err != cudaSuccess)
      return err;
  }
  if (!count)
    return cudaErrorInvalidValue;
  *count = core::RuntimeEngine::instance().getDeviceCount();
  return cudaSuccess;
}

cudaError_t CUDAInterceptor::setDevice(int device) {
  if (!initialized_ || !core::RuntimeEngine::instance().isInitialized()) {
    auto err = init();
    if (err != cudaSuccess)
      return err;
  }
  auto r = core::RuntimeEngine::instance().setDevice(device);
  g_lastError = convertResult(r);
  return g_lastError;
}

cudaError_t CUDAInterceptor::getDevice(int *device) {
  if (!initialized_ || !core::RuntimeEngine::instance().isInitialized()) {
    auto err = init();
    if (err != cudaSuccess)
      return err;
  }
  if (!device)
    return cudaErrorInvalidValue;
  *device = core::RuntimeEngine::instance().getDeviceId();
  return cudaSuccess;
}

cudaError_t CUDAInterceptor::getDeviceProperties(cudaDeviceProp_t *prop,
                                                 int device) {
  if (!initialized_ || !core::RuntimeEngine::instance().isInitialized()) {
    auto err = init();
    if (err != cudaSuccess)
      return err;
  }
  if (!prop)
    return cudaErrorInvalidValue;

  vgre::DeviceProperties dp;
  auto r = core::RuntimeEngine::instance().getDeviceProperties(device, dp);
  if (r != VGREResult::SUCCESS) {
    return convertResult(r);
  }

  ::memset(prop, 0, sizeof(cudaDeviceProp_t));
  std::snprintf(prop->name, sizeof(prop->name), "%s", dp.name);
  prop->totalGlobalMem = dp.totalGlobalMem;
  prop->sharedMemPerBlock = dp.sharedMemPerBlock;
  prop->maxThreadsPerBlock = dp.maxThreadsPerBlock;
  ::memcpy(prop->maxThreadsDim, dp.maxThreadsDim, sizeof(dp.maxThreadsDim));
  ::memcpy(prop->maxGridSize, dp.maxGridSize, sizeof(dp.maxGridSize));
  prop->warpSize = dp.warpSize;
  prop->multiProcessorCount = dp.multiProcessorCount;
  prop->major = dp.major;
  prop->minor = dp.minor;
  prop->clockRate = dp.clockRate;
  prop->totalConstMem = dp.totalConstMem;

  return cudaSuccess;
}

cudaError_t CUDAInterceptor::deviceSynchronize() {
  if (!initialized_ || !core::RuntimeEngine::instance().isInitialized()) {
    auto err = init();
    if (err != cudaSuccess)
      return err;
  }
  auto r = core::RuntimeEngine::instance().synchronize();
  g_lastError = convertResult(r);
  return g_lastError;
}

cudaError_t CUDAInterceptor::deviceReset() {
  if (!initialized_ || !core::RuntimeEngine::instance().isInitialized()) {
    auto err = init();
    if (err != cudaSuccess)
      return err;
  }
  auto r = core::RuntimeEngine::instance().shutdown();
  if (r != VGREResult::SUCCESS) {
    g_lastError = convertResult(r);
    return g_lastError;
  }
  initialized_ = false;
  return init();
}

cudaError_t CUDAInterceptor::setDeviceFlags(unsigned int flags) {
  deviceFlags_ = flags;
  return cudaSuccess;
}

cudaError_t CUDAInterceptor::getDeviceFlags(unsigned int *flags) {
  if (!flags)
    return cudaErrorInvalidValue;
  *flags = deviceFlags_;
  return cudaSuccess;
}

cudaError_t CUDAInterceptor::deviceGetPCIBusId(char *pciBusId, int len,
                                               int device) {
  if (!pciBusId || len <= 0)
    return cudaErrorInvalidValue;

  vgre::DeviceProperties dp;
  auto r = core::RuntimeEngine::instance().getDeviceProperties(device, dp);
  if (r != VGREResult::SUCCESS) {
    return convertResult(r);
  }

  std::snprintf(pciBusId, static_cast<size_t>(len), "%04x:%02x:%02x.0",
                dp.pciDomainId, dp.pciBusId, dp.pciDeviceId);
  return cudaSuccess;
}

cudaError_t CUDAInterceptor::deviceGetByPCIBusId(int *device,
                                                 const char *pciBusId) {
  if (!device || !pciBusId)
    return cudaErrorInvalidValue;

  int count = 0;
  auto err = getDeviceCount(&count);
  if (err != cudaSuccess)
    return err;

  for (int i = 0; i < count; ++i) {
    char buf[32] = {0};
    if (deviceGetPCIBusId(buf, sizeof(buf), i) == cudaSuccess) {
      if (std::strncmp(buf, pciBusId, sizeof(buf)) == 0) {
        *device = i;
        return cudaSuccess;
      }
    }
  }
  return cudaErrorInvalidDevice;
}

cudaError_t CUDAInterceptor::deviceCanAccessPeer(int *canAccessPeer,
                                                 int device, int peerDevice) {
  if (!canAccessPeer)
    return cudaErrorInvalidValue;
  int can = 0;
  auto r = core::RuntimeEngine::instance().deviceCanAccessPeer(device,
                                                               peerDevice, &can);
  if (r != VGREResult::SUCCESS) {
    return convertResult(r);
  }
  *canAccessPeer = can;
  return cudaSuccess;
}

cudaError_t CUDAInterceptor::deviceEnablePeerAccess(int peerDevice,
                                                    unsigned int flags) {
  (void)flags;
  auto r = core::RuntimeEngine::instance().deviceEnablePeerAccess(peerDevice);
  return convertResult(r);
}

cudaError_t CUDAInterceptor::deviceDisablePeerAccess(int peerDevice) {
  auto r = core::RuntimeEngine::instance().deviceDisablePeerAccess(peerDevice);
  return convertResult(r);
}

// ── Stream Management ──────────────────────────────────────────────────────
cudaError_t CUDAInterceptor::streamCreate(cudaStream_t *stream) {
  if (!initialized_ || !core::RuntimeEngine::instance().isInitialized()) {
    auto err = init();
    if (err != cudaSuccess)
      return err;
  }
  if (!stream)
    return cudaErrorInvalidValue;

  StreamId id;
  auto r = core::RuntimeEngine::instance().getDevice().createStream(id, 0, 0);
  if (r != VGREResult::SUCCESS) {
    g_lastError = convertResult(r);
    return g_lastError;
  }
  *stream = id;
  return cudaSuccess;
}

cudaError_t CUDAInterceptor::streamCreateWithFlags(cudaStream_t *stream,
                                                   unsigned int flags) {
  if (!initialized_ || !core::RuntimeEngine::instance().isInitialized()) {
    auto err = init();
    if (err != cudaSuccess)
      return err;
  }
  if (!stream)
    return cudaErrorInvalidValue;

  StreamId id;
  auto r = core::RuntimeEngine::instance().getDevice().createStream(id, 0, flags);
  if (r != VGREResult::SUCCESS) {
    g_lastError = convertResult(r);
    return g_lastError;
  }
  *stream = id;
  return cudaSuccess;
}

cudaError_t CUDAInterceptor::streamCreateWithPriority(cudaStream_t *stream,
                                                      unsigned int flags,
                                                      int priority) {
  if (!initialized_ || !core::RuntimeEngine::instance().isInitialized()) {
    auto err = init();
    if (err != cudaSuccess)
      return err;
  }
  if (!stream)
    return cudaErrorInvalidValue;

  StreamId id;
  auto r = core::RuntimeEngine::instance().getDevice().createStream(
      id, priority, flags);
  if (r != VGREResult::SUCCESS) {
    g_lastError = convertResult(r);
    return g_lastError;
  }
  *stream = id;
  return cudaSuccess;
}

cudaError_t CUDAInterceptor::streamDestroy(cudaStream_t stream) {
  if (!initialized_ || !core::RuntimeEngine::instance().isInitialized()) {
    auto err = init();
    if (err != cudaSuccess)
      return err;
  }
  auto r = core::RuntimeEngine::instance().getDevice().destroyStream(stream);
  g_lastError = convertResult(r);
  return g_lastError;
}

cudaError_t CUDAInterceptor::streamSynchronize(cudaStream_t stream) {
  if (!initialized_ || !core::RuntimeEngine::instance().isInitialized()) {
    auto err = init();
    if (err != cudaSuccess)
      return err;
  }
  stream = core::resolveStream(stream);
  if (stream == 0) {
    auto r = core::RuntimeEngine::instance().streamSynchronize(stream);
    g_lastError = convertResult(r);
    return g_lastError;
  }

  auto r = core::RuntimeEngine::instance().getDevice().synchronizeStream(stream);
  g_lastError = convertResult(r);
  return g_lastError;
}

cudaError_t CUDAInterceptor::streamQuery(cudaStream_t stream) {
  if (!initialized_ || !core::RuntimeEngine::instance().isInitialized()) {
    auto err = init();
    if (err != cudaSuccess)
      return err;
  }
  auto &sched = core::RuntimeEngine::instance().getScheduler();
  stream = core::resolveStream(stream);
  if (stream == 0) {
    return sched.getPendingTasks() == 0 ? cudaSuccess : cudaErrorNotReady;
  }
  return sched.isStreamIdle(stream) ? cudaSuccess : cudaErrorNotReady;
}

cudaError_t CUDAInterceptor::streamWaitEvent(cudaStream_t stream,
                                             cudaEvent_t event,
                                             unsigned int flags) {
  (void)flags;
  if (!initialized_ || !core::RuntimeEngine::instance().isInitialized()) {
    auto err = init();
    if (err != cudaSuccess)
      return err;
  }
  if (!event)
    return cudaErrorInvalidValue;

  // We submit a task to the stream that waits for the event to be resolved.
  // This ensures all subsequent tasks in this stream wait for the event.
  int priority = 0;
  (void)core::RuntimeEngine::instance().getDevice().getStreamPriority(stream,
                                                                       priority);

  // The recording as of this call: recording the event again, or destroying it, changes nothing.
  auto recording = event->pending();
  if (!recording.valid())
    return cudaSuccess;   // never recorded: nothing to wait for
  (void)core::RuntimeEngine::instance().getScheduler().submitStreamTask(
      stream,
      [recording]() { core::Scheduler::blockOn([&recording]() { recording.wait(); }); },
      priority);

  // We don't wait for the submission itself to complete here (async).
  return cudaSuccess;
}

cudaError_t CUDAInterceptor::streamAddCallback(
    cudaStream_t stream,
    void (*callback)(cudaStream_t, cudaError_t, void *),
    void *userData, unsigned int flags) {
  (void)flags;
  if (!initialized_ || !core::RuntimeEngine::instance().isInitialized()) {
    auto err = init();
    if (err != cudaSuccess)
      return err;
  }
  if (!callback)
    return cudaErrorInvalidValue;

  int priority = 0;
  (void)core::RuntimeEngine::instance().getDevice().getStreamPriority(stream,
                                                                       priority);

  // Enqueue a task that executes the callback after all prior stream work.
  // By the time this task runs, all previous tasks in the stream have
  // completed, so the status is cudaSuccess.
  (void)core::RuntimeEngine::instance().getScheduler().submitStreamTask(
      stream,
      [stream, callback, userData]() {
        callback(stream, cudaSuccess, userData);
      },
      priority);

  return cudaSuccess;
}

cudaError_t CUDAInterceptor::launchHostFunc(cudaStream_t stream,
                                            void (*fn)(void *),
                                            void *userData) {
  if (!initialized_ || !core::RuntimeEngine::instance().isInitialized()) {
    auto err = init();
    if (err != cudaSuccess)
      return err;
  }
  if (!fn)
    return cudaErrorInvalidValue;

  int priority = 0;
  (void)core::RuntimeEngine::instance().getDevice().getStreamPriority(stream,
                                                                       priority);

  // Enqueue a host-function task that runs after all prior stream work.
  (void)core::RuntimeEngine::instance().getScheduler().submitStreamTask(
      stream,
      [fn, userData]() { fn(userData); },
      priority);

  return cudaSuccess;
}

cudaError_t CUDAInterceptor::deviceGetStreamPriorityRange(
    int *leastPriority, int *greatestPriority) {
  if (!initialized_ || !core::RuntimeEngine::instance().isInitialized()) {
    auto err = init();
    if (err != cudaSuccess)
      return err;
  }
  if (!leastPriority || !greatestPriority)
    return cudaErrorInvalidValue;

  // VGRE supports a small priority range; higher values are more urgent.
  // Use a conservative default range that most callers expect (-2..2).
  *leastPriority = -2;
  *greatestPriority = 2;
  return cudaSuccess;
}

// ── Event Management ───────────────────────────────────────────────────
cudaError_t CUDAInterceptor::eventCreate(cudaEvent_t *event) {
  if (!initialized_ || !core::RuntimeEngine::instance().isInitialized()) {
    auto err = init();
    if (err != cudaSuccess)
      return err;
  }
  if (!event)
    return cudaErrorInvalidValue;

  *event = new core::Event();
  return cudaSuccess;
}

cudaError_t CUDAInterceptor::eventCreateWithFlags(cudaEvent_t *event,
                                                  unsigned int flags) {
  if (!event) return cudaErrorInvalidValue;
  // Map CUDA flags to VGRE Event flags.
  // cudaEventBlockingSync = 0x01, cudaEventDisableTiming = 0x02.
  unsigned int vgre_flags = 0;
  if (flags & 0x01) vgre_flags |= vgre::core::kEventBlockingSync;
  if (flags & 0x02) vgre_flags |= vgre::core::kEventDisableTiming;
  auto *ev = new vgre::core::Event(vgre_flags);
  *event = reinterpret_cast<cudaEvent_t>(ev);
  return cudaSuccess;
}

cudaError_t CUDAInterceptor::eventRecord(cudaEvent_t event,
                                         cudaStream_t stream) {
  if (!initialized_ || !core::RuntimeEngine::instance().isInitialized()) {
    auto err = init();
    if (err != cudaSuccess)
      return err;
  }
  if (!event)
    return cudaErrorInvalidValue;

  VGREResult r = event->record(stream);
  return convertResult(r);
}

cudaError_t CUDAInterceptor::eventQuery(cudaEvent_t event) {
  if (!initialized_ || !core::RuntimeEngine::instance().isInitialized()) {
    auto err = init();
    if (err != cudaSuccess)
      return err;
  }
  if (!event)
    return cudaErrorInvalidValue;

  return event->isQueryReady() ? cudaSuccess : cudaErrorNotReady;
}

cudaError_t CUDAInterceptor::eventSynchronize(cudaEvent_t event) {
  if (!initialized_ || !core::RuntimeEngine::instance().isInitialized()) {
    auto err = init();
    if (err != cudaSuccess)
      return err;
  }
  if (!event)
    return cudaErrorInvalidValue;

  VGREResult r = event->synchronize();
  return convertResult(r);
}

cudaError_t CUDAInterceptor::eventElapsedTime(float *ms, cudaEvent_t start,
                                              cudaEvent_t end) {
  if (!initialized_ || !core::RuntimeEngine::instance().isInitialized()) {
    auto err = init();
    if (err != cudaSuccess)
      return err;
  }
  if (!ms || !start || !end)
    return cudaErrorInvalidValue;

  VGREResult r = end->elapsedTime(*start, *ms);
  return convertResult(r);
}

cudaError_t CUDAInterceptor::eventDestroy(cudaEvent_t event) {
  if (!initialized_ || !core::RuntimeEngine::instance().isInitialized()) {
    auto err = init();
    if (err != cudaSuccess)
      return err;
  }
  if (!event)
    return cudaSuccess;

  delete event;
  return cudaSuccess;
}

// ── Kernel Launch ──────────────────────────────────────────────────────────
cudaError_t CUDAInterceptor::launchKernel(const std::string &name,
                                          const std::string &source,
                                          dim3 gridDim, dim3 blockDim,
                                          void **args, size_t sharedMem,
                                          cudaStream_t stream) {
  if (!initialized_ || !core::RuntimeEngine::instance().isInitialized()) {
    auto err = init();
    if (err != cudaSuccess)
      return err;
  }

  vgre::advanced::ScopedProfileApi profileApi(vgre::advanced::ProfileApi::CudaRuntime);
  auto r = core::RuntimeEngine::instance().launchKernel(
      name, source, gridDim, blockDim, args, sharedMem, stream);
  g_lastError = convertResult(r);
  return g_lastError;
}

cudaError_t CUDAInterceptor::launchCooperativeKernel(const std::string &name,
                                                      const std::string &source,
                                                      dim3 gridDim,
                                                      dim3 blockDim,
                                                      void **args,
                                                      size_t sharedMem,
                                                      cudaStream_t stream) {
  if (!initialized_ || !core::RuntimeEngine::instance().isInitialized()) {
    auto err = init();
    if (err != cudaSuccess)
      return err;
  }

  vgre::advanced::ScopedProfileApi profileApi(vgre::advanced::ProfileApi::CudaRuntime);
  auto r = core::RuntimeEngine::instance().launchCooperativeKernel(
      name, source, gridDim, blockDim, args, sharedMem, stream);
  g_lastError = convertResult(r);
  return g_lastError;
}

// ── Error Handling ─────────────────────────────────────────────────────────
const char *CUDAInterceptor::getErrorString(cudaError_t error) {
  switch (error) {
#define VGRE_CUDA_ERROR(name, value, message) case value: return message;
#include "vgre/api/cuda_errors.def"
  }
  return "unrecognized error code";
}

const char *CUDAInterceptor::getErrorName(cudaError_t error) {
  switch (error) {
#define VGRE_CUDA_ERROR(name, value, message) case value: return #name;
#include "vgre/api/cuda_errors.def"
  }
  return "unrecognized error code";
}

cudaError_t CUDAInterceptor::getLastError() {
  cudaError_t e = g_lastError;
  g_lastError = cudaSuccess;
  return e;
}

cudaError_t CUDAInterceptor::peekLastError() const { return g_lastError; }

// ── Result conversion ──────────────────────────────────────────────────────
cudaError_t CUDAInterceptor::convertResult(VGREResult r) {
  switch (r) {
  case VGREResult::SUCCESS:
    return cudaSuccess;
  case VGREResult::ERR_OUT_OF_MEMORY:
    return cudaErrorMemoryAllocation;
  case VGREResult::ERR_INVALID_VALUE:
    return cudaErrorInvalidValue;
  case VGREResult::ERR_INVALID_DEVICE:
    return cudaErrorInvalidDevice;
  case VGREResult::ERR_INVALID_KERNEL:
    return cudaErrorInvalidDeviceFunction;
  case VGREResult::ERR_NOT_INITIALIZED:
    return cudaErrorNotInitialized;
  case VGREResult::ERR_LAUNCH_FAILURE:
    return cudaErrorLaunchFailure;
  case VGREResult::ERR_BUSY:   // a stream callback waiting for its own stream
    return cudaErrorNotPermitted;
  case VGREResult::ERR_IO:
    return cudaErrorFileNotFound;
  default:
    return cudaErrorLaunchFailure;
  }
}

int CUDAInterceptor::convertMemcpyKind(cudaMemcpyKind_t kind) {
  switch (kind) {
  case cudaMemcpyHostToDevice:
    return VGRE_MEMCPY_HOST_TO_DEVICE;
  case cudaMemcpyDeviceToHost:
    return VGRE_MEMCPY_DEVICE_TO_HOST;
  case cudaMemcpyDeviceToDevice:
    return VGRE_MEMCPY_DEVICE_TO_DEVICE;
  default:
    return -1; // Invalid for graph node
  }
}

// ── Singleton ──────────────────────────────────────────────────────────────
CUDAInterceptor &CUDAInterceptor::instance() {
  static CUDAInterceptor inst;
  return inst;
}


} // namespace api
} // namespace vgre
