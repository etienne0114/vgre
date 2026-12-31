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

#include <algorithm>
#include <cstddef>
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
    return convertResult(r);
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
  if (r != VGREResult::SUCCESS) return convertResult(r);
  Context *context = nullptr;   // CUDA's rule: the primary context becomes current
  if (auto err = primaryContext(&context, device)) return err;
  context->runtimeUses = context->up = true;
  return setContext(context);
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
  if (auto err = deviceGetUuid(prop->uuid, device)) return err;
  prop->totalGlobalMem = dp.totalGlobalMem;
  // The rest are the device's attributes; what the device does not model stays 0.
  using P = cudaDeviceProp_t;
  static const struct { size_t at; bool wide; int attribute; } kFields[] = {
#define VGRE_PROP(field, attribute) {offsetof(P, field), sizeof(P::field) == sizeof(size_t), attribute}
#define VGRE_PROP_AT(field, i, attribute) {offsetof(P, field) + (i) * sizeof(int), false, attribute}
      VGRE_PROP(sharedMemPerBlock, 8), VGRE_PROP(regsPerBlock, 12), VGRE_PROP(warpSize, 10), VGRE_PROP(memPitch, 11),
      VGRE_PROP(maxThreadsPerBlock, 1), VGRE_PROP_AT(maxThreadsDim, 0, 2), VGRE_PROP_AT(maxThreadsDim, 1, 3),
      VGRE_PROP_AT(maxThreadsDim, 2, 4), VGRE_PROP_AT(maxGridSize, 0, 5), VGRE_PROP_AT(maxGridSize, 1, 6),
      VGRE_PROP_AT(maxGridSize, 2, 7), VGRE_PROP(clockRate, 13), VGRE_PROP(totalConstMem, 9), VGRE_PROP(major, 75),
      VGRE_PROP(minor, 76), VGRE_PROP(textureAlignment, 14), VGRE_PROP(texturePitchAlignment, 51),
      VGRE_PROP(deviceOverlap, 15), VGRE_PROP(multiProcessorCount, 16), VGRE_PROP(kernelExecTimeoutEnabled, 17),
      VGRE_PROP(integrated, 18), VGRE_PROP(canMapHostMemory, 19), VGRE_PROP(computeMode, 20), VGRE_PROP(maxTexture1D, 21),
      VGRE_PROP(maxTexture1DMipmap, 77), VGRE_PROP(maxTexture1DLinear, 69), VGRE_PROP_AT(maxTexture2D, 0, 22),
      VGRE_PROP_AT(maxTexture2D, 1, 23), VGRE_PROP_AT(maxTexture2DMipmap, 0, 73), VGRE_PROP_AT(maxTexture2DMipmap, 1, 74),
      VGRE_PROP_AT(maxTexture2DLinear, 0, 70), VGRE_PROP_AT(maxTexture2DLinear, 1, 71),
      VGRE_PROP_AT(maxTexture2DLinear, 2, 72), VGRE_PROP_AT(maxTexture2DGather, 0, 45),
      VGRE_PROP_AT(maxTexture2DGather, 1, 46), VGRE_PROP_AT(maxTexture3D, 0, 24), VGRE_PROP_AT(maxTexture3D, 1, 25),
      VGRE_PROP_AT(maxTexture3D, 2, 26), VGRE_PROP_AT(maxTexture3DAlt, 0, 47), VGRE_PROP_AT(maxTexture3DAlt, 1, 48),
      VGRE_PROP_AT(maxTexture3DAlt, 2, 49), VGRE_PROP(maxTextureCubemap, 52), VGRE_PROP_AT(maxTexture1DLayered, 0, 42),
      VGRE_PROP_AT(maxTexture1DLayered, 1, 43), VGRE_PROP_AT(maxTexture2DLayered, 0, 27),
      VGRE_PROP_AT(maxTexture2DLayered, 1, 28), VGRE_PROP_AT(maxTexture2DLayered, 2, 29),
      VGRE_PROP_AT(maxTextureCubemapLayered, 0, 53), VGRE_PROP_AT(maxTextureCubemapLayered, 1, 54),
      VGRE_PROP(maxSurface1D, 55), VGRE_PROP_AT(maxSurface2D, 0, 56), VGRE_PROP_AT(maxSurface2D, 1, 57),
      VGRE_PROP_AT(maxSurface3D, 0, 58), VGRE_PROP_AT(maxSurface3D, 1, 59), VGRE_PROP_AT(maxSurface3D, 2, 60),
      VGRE_PROP_AT(maxSurface1DLayered, 0, 61), VGRE_PROP_AT(maxSurface1DLayered, 1, 62),
      VGRE_PROP_AT(maxSurface2DLayered, 0, 63), VGRE_PROP_AT(maxSurface2DLayered, 1, 64),
      VGRE_PROP_AT(maxSurface2DLayered, 2, 65), VGRE_PROP(maxSurfaceCubemap, 66),
      VGRE_PROP_AT(maxSurfaceCubemapLayered, 0, 67), VGRE_PROP_AT(maxSurfaceCubemapLayered, 1, 68),
      VGRE_PROP(surfaceAlignment, 30), VGRE_PROP(concurrentKernels, 31), VGRE_PROP(ECCEnabled, 32), VGRE_PROP(pciBusID, 33),
      VGRE_PROP(pciDeviceID, 34), VGRE_PROP(pciDomainID, 50), VGRE_PROP(tccDriver, 35), VGRE_PROP(asyncEngineCount, 40),
      VGRE_PROP(unifiedAddressing, 41), VGRE_PROP(memoryClockRate, 36), VGRE_PROP(memoryBusWidth, 37),
      VGRE_PROP(l2CacheSize, 38), VGRE_PROP(persistingL2CacheMaxSize, 108), VGRE_PROP(maxThreadsPerMultiProcessor, 39),
      VGRE_PROP(streamPrioritiesSupported, 78), VGRE_PROP(globalL1CacheSupported, 79), VGRE_PROP(localL1CacheSupported, 80),
      VGRE_PROP(sharedMemPerMultiprocessor, 81), VGRE_PROP(regsPerMultiprocessor, 82), VGRE_PROP(managedMemory, 83),
      VGRE_PROP(isMultiGpuBoard, 84), VGRE_PROP(multiGpuBoardGroupID, 85), VGRE_PROP(hostNativeAtomicSupported, 86),
      VGRE_PROP(singleToDoublePrecisionPerfRatio, 87), VGRE_PROP(pageableMemoryAccess, 88),
      VGRE_PROP(concurrentManagedAccess, 89), VGRE_PROP(computePreemptionSupported, 90),
      VGRE_PROP(canUseHostPointerForRegisteredMem, 91), VGRE_PROP(cooperativeLaunch, 95),
      VGRE_PROP(cooperativeMultiDeviceLaunch, 96), VGRE_PROP(sharedMemPerBlockOptin, 97),
      VGRE_PROP(pageableMemoryAccessUsesHostPageTables, 100), VGRE_PROP(directManagedMemAccessFromHost, 101),
      VGRE_PROP(maxBlocksPerMultiProcessor, 106), VGRE_PROP(accessPolicyMaxWindowSize, 109),
      VGRE_PROP(reservedSharedMemPerBlock, 111), VGRE_PROP(hostRegisterSupported, 99), VGRE_PROP(sparseCudaArraySupported, 112),
      VGRE_PROP(hostRegisterReadOnlySupported, 113), VGRE_PROP(timelineSemaphoreInteropSupported, 114),
      VGRE_PROP(memoryPoolsSupported, 115), VGRE_PROP(gpuDirectRDMASupported, 116),
      VGRE_PROP(gpuDirectRDMAFlushWritesOptions, 117), VGRE_PROP(gpuDirectRDMAWritesOrdering, 118),
      VGRE_PROP(memoryPoolSupportedHandleTypes, 119), VGRE_PROP(deferredMappingCudaArraySupported, 121),
      VGRE_PROP(ipcEventSupported, 125), VGRE_PROP(clusterLaunch, 120),
#undef VGRE_PROP
#undef VGRE_PROP_AT
  };
  for (const auto &f : kFields) {
    int value = 0;
    if (deviceGetAttribute(&value, f.attribute, device) != cudaSuccess) continue;
    const size_t wide = static_cast<size_t>(value);
    ::memcpy(reinterpret_cast<char *>(prop) + f.at, f.wide ? static_cast<const void *>(&wide) : &value,
             f.wide ? sizeof wide : sizeof value);
  }
  return cudaSuccess;
}

cudaError_t CUDAInterceptor::deviceGetUuid(unsigned char uuid[16], int device) {
  int count = 0;
  if (auto err = getDeviceCount(&count)) return err;
  if (!uuid) return cudaErrorInvalidValue;
  if (device < 0 || device >= count) return cudaErrorInvalidDevice;
  // "VGRE", then the ordinal, most significant byte first
  ::memset(uuid, 0, 16);
  ::memcpy(uuid, "VGRE", 4);
  for (int i = 0; i < 4; ++i) uuid[4 + i] = static_cast<unsigned char>(static_cast<uint32_t>(device) >> (24 - 8 * i));
  return cudaSuccess;
}

cudaError_t CUDAInterceptor::chooseDevice(int *device, const cudaDeviceProp_t &want) {
  int count = 0, fewest = 0;
  if (!device) return cudaErrorInvalidValue;
  if (auto err = getDeviceCount(&count)) return err;
  for (int d = 0; d < count; ++d) {
    cudaDeviceProp_t has;
    if (auto err = getDeviceProperties(&has, d)) return err;
    const int missing = (has.totalGlobalMem < want.totalGlobalMem) + (has.sharedMemPerBlock < want.sharedMemPerBlock) +
                        (has.maxThreadsPerBlock < want.maxThreadsPerBlock) + (has.totalConstMem < want.totalConstMem) +
                        (has.major * 100 + has.minor < want.major * 100 + want.minor) + (has.clockRate < want.clockRate) +
                        (has.multiProcessorCount < want.multiProcessorCount) + (has.textureAlignment < want.textureAlignment);
    if (d == 0 || missing < fewest) {
      fewest = missing;
      *device = d;
    }
  }
  return cudaSuccess;
}

cudaError_t CUDAInterceptor::deviceSynchronize() {
  if (!initialized_ || !core::RuntimeEngine::instance().isInitialized()) {
    auto err = init();
    if (err != cudaSuccess)
      return err;
  }
  auto r = core::RuntimeEngine::instance().refuseAnyCapture();
  if (r == VGREResult::SUCCESS) r = core::RuntimeEngine::instance().synchronize();
  if (r == VGREResult::SUCCESS) settle();
  return convertResult(r);
}

cudaError_t CUDAInterceptor::deviceReset() {
  if (!initialized_ || !core::RuntimeEngine::instance().isInitialized()) {
    auto err = init();
    if (err != cudaSuccess)
      return err;
  }
  auto r = core::RuntimeEngine::instance().shutdown();
  if (r != VGREResult::SUCCESS) {
    return convertResult(r);
  }
  initialized_ = false;
  {
    std::lock_guard<std::mutex> lock(poolMutex_);
    pools_.clear();
    defaultPools_.clear();
    currentPools_.clear();
    pooled_.clear();
    cachedBlocks_ = 0;
  }
  {
    std::lock_guard<std::mutex> lock(contextMutex_);
    contextMemory_.clear();
    for (Context *primary : primaryContexts_) primary->runtimeUses = primary->up = false;
  }
  return init();
}

cudaError_t CUDAInterceptor::setDeviceFlags(unsigned int flags) {
  int device = 0;
  if (auto err = getDevice(&device)) return err;
  Context *context = nullptr;
  if (auto err = primaryContext(&context, device)) return err;
  context->flags = flags;
  return cudaSuccess;
}

cudaError_t CUDAInterceptor::getDeviceFlags(unsigned int *flags) {
  if (!flags)
    return cudaErrorInvalidValue;
  if (auto err = useDevice()) return err;
  *flags = currentContext()->flags;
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
  if (auto err = useDevice()) return err;
  if (!stream)
    return cudaErrorInvalidValue;

  StreamId id;
  auto r = core::RuntimeEngine::instance().getDevice().createStream(id, 0, 0);
  if (r != VGREResult::SUCCESS) {
    return convertResult(r);
  }
  *stream = id;
  return cudaSuccess;
}

cudaError_t CUDAInterceptor::streamCreateWithFlags(cudaStream_t *stream,
                                                   unsigned int flags) {
  if (auto err = useDevice()) return err;
  if (!stream)
    return cudaErrorInvalidValue;

  StreamId id;
  auto r = core::RuntimeEngine::instance().getDevice().createStream(id, 0, flags);
  if (r != VGREResult::SUCCESS) {
    return convertResult(r);
  }
  *stream = id;
  return cudaSuccess;
}

// CUDA's priorities: 0 is the least urgent, lower numbers are more urgent, and one out of range is
// taken as the nearest in it. The scheduler's: higher is more urgent.
static constexpr int kGreatestStreamPriority = -2;
static int streamUrgency(int priority) { return -std::clamp(priority, kGreatestStreamPriority, 0); }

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
      id, streamUrgency(priority), flags);
  if (r != VGREResult::SUCCESS) {
    return convertResult(r);
  }
  *stream = id;
  return cudaSuccess;
}

cudaError_t CUDAInterceptor::streamSetPriority(cudaStream_t stream, int priority) {
  if (auto err = useDevice()) return err;
  return convertResult(core::RuntimeEngine::instance().getDevice().setStreamPriority(stream, streamUrgency(priority)));
}

int CUDAInterceptor::getStreamPriority(cudaStream_t stream) const {
  int priority = 0;
  core::RuntimeEngine::instance().getDevice().getStreamPriority(stream, priority);
  return -priority;   // the scheduler counts the other way
}

unsigned int CUDAInterceptor::getStreamFlags(cudaStream_t stream) const {
  unsigned int flags = 0;
  (void)core::RuntimeEngine::instance().getDevice().getStreamFlags(stream, flags);
  return flags;
}

cudaError_t CUDAInterceptor::streamAttribute(cudaStream_t stream, int id, const void *value, void *out) {
  constexpr int kAccessPolicyWindow = 1, kSyncPolicy = 3, kPriority = 8, kDomainMap = 9, kDomain = 10;
  if (auto err = useDevice()) return err;
  if (id != kAccessPolicyWindow && id != kSyncPolicy && id != kPriority && id != kDomainMap && id != kDomain)
    return cudaErrorInvalidValue;
  stream = core::resolveStream(stream);
  if (stream && !core::RuntimeEngine::instance().getDevice().hasStream(stream)) return cudaErrorInvalidResourceHandle;
  int number = 0;
  if (value) std::memcpy(&number, value, sizeof number);
  if (id == kPriority) {
    if (value) return streamSetPriority(stream, number);
    *static_cast<int *>(out) = getStreamPriority(stream);
    return cudaSuccess;
  }
  if (value && id == kSyncPolicy && number != 1 && number != 2 && number != 4 && number != 8) return cudaErrorInvalidValue;
  if (value && id == kDomain && number != 0 && number != 1) return cudaErrorInvalidValue;
  std::lock_guard<std::mutex> lock(streamAttributesMutex_);
  auto &known = streamAttributes_[stream];
  if (value) {
    std::memcpy(known[id].data(), value, 64);
    return cudaSuccess;
  }
  const auto it = known.find(id);
  if (it != known.end()) {
    std::memcpy(out, it->second.data(), 64);
    return cudaSuccess;
  }
  ::memset(out, 0, 64);
  if (id == kSyncPolicy) *static_cast<int *>(out) = 1;               // cudaSyncPolicyAuto
  if (id == kDomainMap) static_cast<unsigned char *>(out)[1] = 1;    // each domain is itself
  return cudaSuccess;
}

cudaError_t CUDAInterceptor::streamCopyAttributes(cudaStream_t dst, cudaStream_t src) {
  if (auto err = useDevice()) return err;
  dst = core::resolveStream(dst);
  src = core::resolveStream(src);
  auto &device = core::RuntimeEngine::instance().getDevice();
  if ((dst && !device.hasStream(dst)) || (src && !device.hasStream(src))) return cudaErrorInvalidResourceHandle;
  if (dst == src) return cudaSuccess;
  if (dst)
    if (auto err = streamSetPriority(dst, getStreamPriority(src))) return err;
  std::lock_guard<std::mutex> lock(streamAttributesMutex_);
  const auto attributes = streamAttributes_[src];
  streamAttributes_[dst] = attributes;
  return cudaSuccess;
}

cudaError_t CUDAInterceptor::streamDestroy(cudaStream_t stream) {
  if (!initialized_ || !core::RuntimeEngine::instance().isInitialized()) {
    auto err = init();
    if (err != cudaSuccess)
      return err;
  }
  auto r = core::RuntimeEngine::instance().getDevice().destroyStream(stream);
  if (r == VGREResult::SUCCESS) {
    std::lock_guard<std::mutex> lock(streamAttributesMutex_);
    streamAttributes_.erase(stream);
  }
  return convertResult(r);
}

cudaError_t CUDAInterceptor::streamSynchronize(cudaStream_t stream) {
  if (!initialized_ || !core::RuntimeEngine::instance().isInitialized()) {
    auto err = init();
    if (err != cudaSuccess)
      return err;
  }
  if (auto err = convertResult(core::RuntimeEngine::instance().refuseCapture(stream))) return err;
  stream = core::resolveStream(stream);
  if (stream == 0) {
    auto r = core::RuntimeEngine::instance().streamSynchronize(stream);
    if (r == VGREResult::SUCCESS) settle();
    return convertResult(r);
  }

  auto r = core::RuntimeEngine::instance().getDevice().synchronizeStream(stream);
  if (r == VGREResult::SUCCESS) settle();
  return convertResult(r);
}

cudaError_t CUDAInterceptor::streamQuery(cudaStream_t stream) {
  if (!initialized_ || !core::RuntimeEngine::instance().isInitialized()) {
    auto err = init();
    if (err != cudaSuccess)
      return err;
  }
  if (auto err = convertResult(core::RuntimeEngine::instance().refuseCapture(stream))) return err;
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
  if (!initialized_ || !core::RuntimeEngine::instance().isInitialized()) {
    auto err = init();
    if (err != cudaSuccess)
      return err;
  }
  if (!event || (flags & ~1u))
    return cudaErrorInvalidValue;

  // 1: cudaEventWaitExternal, a node of a captured graph
  bool captured = false;
  if (auto err = convertResult(core::RuntimeEngine::instance().captureEventWait(stream, event, flags == 1, captured))) return err;
  if (captured) return cudaSuccess;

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
  if (!initialized_ || !core::RuntimeEngine::instance().isInitialized()) {
    auto err = init();
    if (err != cudaSuccess)
      return err;
  }
  if (!callback || flags)
    return cudaErrorInvalidValue;
  if (auto err = convertResult(core::RuntimeEngine::instance().refuseCapture(stream))) return err;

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
  GraphNode node;
  if (auto err = hostNode(fn, userData, node)) return err;
  return captureOrRun(stream, std::move(node), [fn, userData]() { fn(userData); });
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

  *leastPriority = 0;
  *greatestPriority = kGreatestStreamPriority;
  return cudaSuccess;
}

// ── Event Management ───────────────────────────────────────────────────
cudaError_t CUDAInterceptor::eventCreate(cudaEvent_t *event) {
  if (auto err = useDevice()) return err;
  if (!event)
    return cudaErrorInvalidValue;

  *event = new core::Event();
  return cudaSuccess;
}

cudaError_t CUDAInterceptor::eventCreateWithFlags(cudaEvent_t *event,
                                                  unsigned int flags) {
  if (auto err = useDevice()) return err;
  // the engine's flags are CUDA's; an interprocess event cannot be timed
  constexpr unsigned kAll = core::kEventBlockingSync | core::kEventDisableTiming | core::kEventInterprocess;
  if (!event || (flags & ~kAll) || ((flags & core::kEventInterprocess) && !(flags & core::kEventDisableTiming)))
    return cudaErrorInvalidValue;
  try {
    *event = new core::Event(flags);
  } catch (const VGREException &e) {
    return convertResult(e.code());
  }
  return cudaSuccess;
}

cudaError_t CUDAInterceptor::eventRecord(cudaEvent_t event,
                                         cudaStream_t stream, unsigned int flags) {
  if (!initialized_ || !core::RuntimeEngine::instance().isInitialized()) {
    auto err = init();
    if (err != cudaSuccess)
      return err;
  }
  if (!event || (flags & ~1u))
    return cudaErrorInvalidValue;

  // 1: cudaEventRecordExternal, a node of a captured graph
  bool captured = false;
  VGREResult r = core::RuntimeEngine::instance().captureEventRecord(stream, event, flags == 1, captured);
  if (r != VGREResult::SUCCESS || captured) return convertResult(r);
  r = event->record(stream);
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

  if (auto err = convertResult(core::RuntimeEngine::instance().refuseCapturedEvent(event))) return err;
  // an event that was never recorded stands for no work
  return !event->isRecorded() || event->isQueryReady() ? cudaSuccess : cudaErrorNotReady;
}

cudaError_t CUDAInterceptor::eventSynchronize(cudaEvent_t event) {
  if (!initialized_ || !core::RuntimeEngine::instance().isInitialized()) {
    auto err = init();
    if (err != cudaSuccess)
      return err;
  }
  if (!event)
    return cudaErrorInvalidValue;

  if (auto err = convertResult(core::RuntimeEngine::instance().refuseCapturedEvent(event))) return err;
  if (!event->isRecorded()) return cudaSuccess;
  const VGREResult r = event->synchronize();
  if (r == VGREResult::SUCCESS) settle();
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

  for (cudaEvent_t event : {start, end})
    if (auto err = convertResult(core::RuntimeEngine::instance().refuseCapturedEvent(event))) return err;
  if (!start->isRecorded() || !end->isRecorded() || !start->isTimed() || !end->isTimed())
    return cudaErrorInvalidResourceHandle;
  if (!start->isQueryReady() || !end->isQueryReady()) return cudaErrorNotReady;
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

  core::RuntimeEngine::instance().forgetEvent(event);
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
  return convertResult(r);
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
  return convertResult(r);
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

cudaError_t recordError(cudaError_t error) {
  if (error != cudaSuccess) g_lastError = error;
  return error;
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
  case VGREResult::ERR_NOT_SUPPORTED:
    return cudaErrorNotSupported;
  case VGREResult::ERR_CAPTURE_UNSUPPORTED:
  case VGREResult::ERR_CAPTURE_INVALIDATED:
  case VGREResult::ERR_CAPTURE_MERGE:
  case VGREResult::ERR_CAPTURE_UNMATCHED:
  case VGREResult::ERR_CAPTURE_UNJOINED:
  case VGREResult::ERR_CAPTURE_ISOLATION:
  case VGREResult::ERR_CAPTURE_IMPLICIT:
  case VGREResult::ERR_CAPTURED_EVENT:
  case VGREResult::ERR_CAPTURE_WRONG_THREAD:
    return static_cast<cudaError_t>(r);   // CUDA's numbers
  default:
    return cudaErrorLaunchFailure;
  }
}

// ── Singleton ──────────────────────────────────────────────────────────────
CUDAInterceptor &CUDAInterceptor::instance() {
  static CUDAInterceptor inst;
  return inst;
}


} // namespace api
} // namespace vgre
