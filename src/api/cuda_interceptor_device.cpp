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
#include "vgre/mig/mig_manager.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#include "vgre/common/os_backend.h"

namespace vgre {
namespace api {

namespace {
constexpr int kVgreCudaVersion = 13000;   // the API the libraries follow
}

// ── Device Attributes / Version / Memory Info ─────────────────────────────
cudaError_t CUDAInterceptor::deviceGetAttribute(int *value, int attr,
                                                int device) {
  if (!initialized_ || !core::RuntimeEngine::instance().isInitialized()) {
    auto err = init();
    if (err != cudaSuccess)
      return err;
  }
  if (!value)
    return cudaErrorInvalidValue;

  vgre::DeviceProperties dp;
  auto r = core::RuntimeEngine::instance().getDeviceProperties(device, dp);
  if (r != VGREResult::SUCCESS) {
    return convertResult(r);
  }

  // The values of cudaDeviceAttr in CUDA 13. IDs it does not have fall through to
  // cudaErrorInvalidValue; cuDeviceGetAttribute answers those only the driver has.
  switch (attr) {
  case 1: // cudaDevAttrMaxThreadsPerBlock
    *value = dp.maxThreadsPerBlock;
    return cudaSuccess;
  case 2: // cudaDevAttrMaxThreadsDimX
    *value = dp.maxThreadsDim[0];
    return cudaSuccess;
  case 3: // cudaDevAttrMaxThreadsDimY
    *value = dp.maxThreadsDim[1];
    return cudaSuccess;
  case 4: // cudaDevAttrMaxThreadsDimZ
    *value = dp.maxThreadsDim[2];
    return cudaSuccess;
  case 5: // cudaDevAttrMaxGridDimX
    *value = dp.maxGridSize[0];
    return cudaSuccess;
  case 6: // cudaDevAttrMaxGridDimY
    *value = dp.maxGridSize[1];
    return cudaSuccess;
  case 7: // cudaDevAttrMaxGridDimZ
    *value = dp.maxGridSize[2];
    return cudaSuccess;
  case 8: // cudaDevAttrMaxSharedMemoryPerBlock
    *value = static_cast<int>(dp.sharedMemPerBlock);
    return cudaSuccess;
  case 11: // cudaDevAttrMaxPitch
    *value = 1 << 27; // 128MB conservative pitch
    return cudaSuccess;
  case 9: // cudaDevAttrTotalConstantMemory
    *value = static_cast<int>(dp.totalConstMem);
    return cudaSuccess;
  case 10: // cudaDevAttrWarpSize
    *value = dp.warpSize;
    return cudaSuccess;
  case 12: // cudaDevAttrMaxRegistersPerBlock
    *value = dp.maxRegsPerSM;
    return cudaSuccess;
  case 13: // cudaDevAttrClockRate
    *value = dp.clockRate;
    return cudaSuccess;
  case 14: // cudaDevAttrTextureAlignment
    *value = 256;
    return cudaSuccess;
  case 15: // cudaDevAttrGpuOverlap
    *value = 1;
    return cudaSuccess;
  case 16: // cudaDevAttrMultiprocessorCount
    *value = dp.multiProcessorCount;
    return cudaSuccess;
  case 17: // cudaDevAttrKernelExecTimeout
    *value = 0;
    return cudaSuccess;
  case 18: // cudaDevAttrIntegrated
    *value = 1;
    return cudaSuccess;
  case 19: // cudaDevAttrCanMapHostMemory
    *value = 1;
    return cudaSuccess;
  case 20: // cudaDevAttrComputeMode
    *value = 0;
    return cudaSuccess;
  case 21: // cudaDevAttrMaxTexture1DWidth
    *value = 1 << 20;
    return cudaSuccess;
  case 22: // cudaDevAttrMaxTexture2DWidth
    *value = 1 << 15;
    return cudaSuccess;
  case 23: // cudaDevAttrMaxTexture2DHeight
    *value = 1 << 15;
    return cudaSuccess;
  case 24: // cudaDevAttrMaxTexture3DWidth
    *value = 1 << 12;
    return cudaSuccess;
  case 25: // cudaDevAttrMaxTexture3DHeight
    *value = 1 << 12;
    return cudaSuccess;
  case 26: // cudaDevAttrMaxTexture3DDepth
    *value = 1 << 12;
    return cudaSuccess;
  case 27: // cudaDevAttrMaxTexture2DLayeredWidth
    *value = 1 << 15;
    return cudaSuccess;
  case 28: // cudaDevAttrMaxTexture2DLayeredHeight
    *value = 1 << 15;
    return cudaSuccess;
  case 29: // cudaDevAttrMaxTexture2DLayeredLayers
    *value = 2048;
    return cudaSuccess;
  case 30: // cudaDevAttrSurfaceAlignment
    *value = 256;
    return cudaSuccess;
  case 31: // cudaDevAttrConcurrentKernels
    *value = 1;
    return cudaSuccess;
  case 32: // cudaDevAttrECCEnabled
    *value = (dp.major >= 7) ? 1 : 0;
    return cudaSuccess;
  case 33: // cudaDevAttrPciBusId
    *value = dp.pciBusId;
    return cudaSuccess;
  case 34: // cudaDevAttrPciDeviceId
    *value = dp.pciDeviceId;
    return cudaSuccess;
  case 35: // cudaDevAttrTccDriver
    *value = 0;
    return cudaSuccess;
  case 36: // cudaDevAttrMemoryClockRate (kHz): no dedicated VRAM clock is modeled.
  case 37: // cudaDevAttrGlobalMemoryBusWidth: the virtual device has no GPU memory bus.
  case 38: // cudaDevAttrL2CacheSize: the virtual device has no modeled GPU L2 cache.
    return cudaErrorNotSupported;
  case 75: // cudaDevAttrComputeCapabilityMajor
    *value = dp.major;
    return cudaSuccess;
  case 76: // cudaDevAttrComputeCapabilityMinor
    *value = dp.minor;
    return cudaSuccess;
  case 39: // cudaDevAttrMaxThreadsPerMultiProcessor
    // Threads per SM (not per device). Must use maxThreadsPerSM, not the
    // product maxThreadsPerBlock×multiProcessorCount which gives per-GPU total.
    *value = dp.maxThreadsPerSM;
    return cudaSuccess;
  case 40: // cudaDevAttrAsyncEngineCount
    *value = 1;
    return cudaSuccess;
  case 41: // cudaDevAttrUnifiedAddressing
    *value = 1;
    return cudaSuccess;
  case 42: // cudaDevAttrMaxTexture1DLayeredWidth
    *value = 1 << 20;
    return cudaSuccess;
  case 43: // cudaDevAttrMaxTexture1DLayeredLayers
    *value = 2048;
    return cudaSuccess;
  case 45: // cudaDevAttrMaxTexture2DGatherWidth
    *value = 1 << 15;
    return cudaSuccess;
  case 46: // cudaDevAttrMaxTexture2DGatherHeight
    *value = 1 << 15;
    return cudaSuccess;
  case 47: // cudaDevAttrMaxTexture3DWidthAlt
    *value = 1 << 12;
    return cudaSuccess;
  case 48: // cudaDevAttrMaxTexture3DHeightAlt
    *value = 1 << 12;
    return cudaSuccess;
  case 49: // cudaDevAttrMaxTexture3DDepthAlt
    *value = 1 << 12;
    return cudaSuccess;
  case 50: // cudaDevAttrPciDomainId
    *value = dp.pciDomainId;
    return cudaSuccess;
  case 51: // cudaDevAttrTexturePitchAlignment
    *value = 256;
    return cudaSuccess;
  case 52: // cudaDevAttrMaxTextureCubemapWidth
    *value = 1 << 14;
    return cudaSuccess;
  case 53: // cudaDevAttrMaxTextureCubemapLayeredWidth
    *value = 1 << 14;
    return cudaSuccess;
  case 54: // cudaDevAttrMaxTextureCubemapLayeredLayers
    *value = 2046;
    return cudaSuccess;
  case 55: // cudaDevAttrMaxSurface1DWidth
    *value = 1 << 20;
    return cudaSuccess;
  case 56: // cudaDevAttrMaxSurface2DWidth
    *value = 1 << 15;
    return cudaSuccess;
  case 57: // cudaDevAttrMaxSurface2DHeight
    *value = 1 << 15;
    return cudaSuccess;
  case 58: // cudaDevAttrMaxSurface3DWidth
    *value = 1 << 12;
    return cudaSuccess;
  case 59: // cudaDevAttrMaxSurface3DHeight
    *value = 1 << 12;
    return cudaSuccess;
  case 60: // cudaDevAttrMaxSurface3DDepth
    *value = 1 << 12;
    return cudaSuccess;
  case 61: // cudaDevAttrMaxSurface1DLayeredWidth
    *value = 1 << 20;
    return cudaSuccess;
  case 62: // cudaDevAttrMaxSurface1DLayeredLayers
    *value = 2048;
    return cudaSuccess;
  case 63: // cudaDevAttrMaxSurface2DLayeredWidth
    *value = 1 << 15;
    return cudaSuccess;
  case 64: // cudaDevAttrMaxSurface2DLayeredHeight
    *value = 1 << 15;
    return cudaSuccess;
  case 65: // cudaDevAttrMaxSurface2DLayeredLayers
    *value = 2048;
    return cudaSuccess;
  case 66: // cudaDevAttrMaxSurfaceCubemapWidth
    *value = 1 << 14;
    return cudaSuccess;
  case 67: // cudaDevAttrMaxSurfaceCubemapLayeredWidth
    *value = 1 << 14;
    return cudaSuccess;
  case 68: // cudaDevAttrMaxSurfaceCubemapLayeredLayers
    *value = 2046;
    return cudaSuccess;
  case 69: // cudaDevAttrMaxTexture1DLinearWidth
    *value = 1 << 27;
    return cudaSuccess;
  case 70: // cudaDevAttrMaxTexture2DLinearWidth
    *value = 1 << 15;
    return cudaSuccess;
  case 71: // cudaDevAttrMaxTexture2DLinearHeight
    *value = 1 << 15;
    return cudaSuccess;
  case 72: // cudaDevAttrMaxTexture2DLinearPitch
    *value = 1 << 27;
    return cudaSuccess;
  case 73: // cudaDevAttrMaxTexture2DMipmappedWidth
    *value = 1 << 15;
    return cudaSuccess;
  case 74: // cudaDevAttrMaxTexture2DMipmappedHeight
    *value = 1 << 15;
    return cudaSuccess;
  case 77: // cudaDevAttrMaxTexture1DMipmappedWidth
    *value = 1 << 20;
    return cudaSuccess;
  case 78: // cudaDevAttrStreamPrioritiesSupported
    *value = 1;
    return cudaSuccess;
  case 79: // cudaDevAttrGlobalL1CacheSupported
    *value = 1;
    return cudaSuccess;
  case 80: // cudaDevAttrLocalL1CacheSupported
    *value = 1;
    return cudaSuccess;
  case 81: // cudaDevAttrMaxSharedMemoryPerMultiprocessor
    // maxSharedMemPerSM is populated in DeviceProperties with the correct Ampere value.
    *value = dp.maxSharedMemPerSM;
    return cudaSuccess;
  case 82: // cudaDevAttrMaxRegistersPerMultiprocessor
    *value = dp.maxRegsPerSM;
    return cudaSuccess;
  case 83: // cudaDevAttrManagedMemory
    *value = 1;
    return cudaSuccess;
  case 84: // cudaDevAttrIsMultiGpuBoard
    *value = 0;
    return cudaSuccess;
  case 85: // cudaDevAttrMultiGpuBoardGroupID
    *value = 0;
    return cudaSuccess;
  case 86: // cudaDevAttrHostNativeAtomicSupported
    *value = 1;
    return cudaSuccess;
  case 87: // cudaDevAttrSingleToDoublePrecisionPerfRatio: not measured by this backend.
    return cudaErrorNotSupported;
  case 88: // cudaDevAttrPageableMemoryAccess
    *value = 0;
    return cudaSuccess;
  case 89: // cudaDevAttrConcurrentManagedAccess
    *value = 1;
    return cudaSuccess;
  case 90: // cudaDevAttrComputePreemptionSupported
    *value = 1;
    return cudaSuccess;
  case 91: // cudaDevAttrCanUseHostPointerForRegisteredMem
    *value = 1;
    return cudaSuccess;
  case 95: // cudaDevAttrCooperativeLaunch
    *value = 1;
    return cudaSuccess;
  case 96: // cudaDevAttrCooperativeMultiDeviceLaunch
    *value = 0;
    return cudaSuccess;
  case 97: // cudaDevAttrMaxSharedMemoryPerBlockOptin (with cudaFuncSetAttribute opt-in)
    *value = static_cast<int>(dp.sharedMemPerBlock);
    return cudaSuccess;
  case 98: // cudaDevAttrCanFlushRemoteWrites
    *value = 0;
    return cudaSuccess;
  case 99: // cudaDevAttrHostRegisterSupported
    *value = 1;
    return cudaSuccess;
  case 100: // cudaDevAttrPageableMemoryAccessUsesHostPageTables
    *value = 0;
    return cudaSuccess;
  case 101: // cudaDevAttrDirectManagedMemAccessFromHost
    *value = 0;
    return cudaSuccess;
  case 106: // cudaDevAttrMaxBlocksPerMultiprocessor
    *value = dp.maxBlocksPerSM;
    return cudaSuccess;
  case 113: // cudaDevAttrHostRegisterReadOnlySupported
  case 115: // cudaDevAttrMemoryPoolsSupported
  case 125: // cudaDevAttrIpcEventSupport
  case 126: // cudaDevAttrMemSyncDomainCount
    *value = 1;
    return cudaSuccess;
  case 119: // cudaDevAttrMemoryPoolSupportedHandleTypes
#if defined(_WIN32)
    *value = 0;
#else
    *value = 1;   // POSIX file descriptors
#endif
    return cudaSuccess;
  case 131: // cudaDevAttrNumaId: the memory is the host's, not a node of its own
    *value = -1;
    return cudaSuccess;
  case 134: // cudaDevAttrHostNumaId: no node is closer than another
    *value = 0;
    return cudaSuccess;
  case 108: // cudaDevAttrMaxPersistingL2CacheSize
  case 109: // cudaDevAttrMaxAccessPolicyWindowSize
  case 111: // cudaDevAttrReservedSharedMemoryPerBlock
  case 112: // cudaDevAttrSparseCudaArraySupported
  case 114: // cudaDevAttrTimelineSemaphoreInteropSupported
  case 116: // cudaDevAttrGPUDirectRDMASupported
  case 117: // cudaDevAttrGPUDirectRDMAFlushWritesOptions
  case 118: // cudaDevAttrGPUDirectRDMAWritesOrdering
  case 120: // cudaDevAttrClusterLaunch
  case 121: // cudaDevAttrDeferredMappingCudaArraySupported
  case 130: // cudaDevAttrNumaConfig: cudaDeviceNumaConfigNone
  case 133: // cudaDevAttrMpsEnabled
  case 135: // cudaDevAttrD3D12CigSupported
  case 138: // cudaDevAttrVulkanCigSupported
  case 139: // cudaDevAttrGpuPciDeviceId
  case 140: // cudaDevAttrGpuPciSubsystemId
  case 142: // cudaDevAttrHostNumaMemoryPoolsSupported
  case 143: // cudaDevAttrHostNumaMultinodeIpcSupported
  case 144: // cudaDevAttrHostMemoryPoolsSupported
  case 147: // cudaDevAttrOnlyPartialHostNativeAtomicSupported
    *value = 0;
    return cudaSuccess;
  default:
    return cudaErrorInvalidValue;
  }
}

cudaError_t CUDAInterceptor::driverGetVersion(int *version) {
  if (!version)
    return cudaErrorInvalidValue;
  *version = kVgreCudaVersion;
  return cudaSuccess;
}

cudaError_t CUDAInterceptor::runtimeGetVersion(int *version) {
  if (!version)
    return cudaErrorInvalidValue;
  *version = kVgreCudaVersion;
  return cudaSuccess;
}

cudaError_t CUDAInterceptor::memGetInfo(size_t *freeBytes,
                                        size_t *totalBytes) {
  if (!initialized_ || !core::RuntimeEngine::instance().isInitialized()) {
    auto err = init();
    if (err != cudaSuccess)
      return err;
  }
  if (!freeBytes || !totalBytes)
    return cudaErrorInvalidValue;

  auto &mm = core::RuntimeEngine::instance().getMemoryManager();
  size_t total = mm.getTotalMemory();
  const size_t used = mm.getUsedMemory();
  // Honor MIG partitioning: a process pinned to an instance (VGRE_MIG_DEVICE)
  // sees that instance's memory budget, not the whole physical device.
  auto &mig = vgre::mig::MigManager::instance();
  mig.configureDevice(total, 7, 8);
  total = mig.effectiveDeviceMemory(total);
  *totalBytes = total;
  *freeBytes = (used >= total) ? 0 : (total - used);
  return cudaSuccess;
}

// ── Contexts ────────────────────────────────────────────────────────────────
static thread_local std::vector<Context *> t_contexts;

Context *CUDAInterceptor::currentContext() const { return t_contexts.empty() ? nullptr : t_contexts.back(); }

bool CUDAInterceptor::isContext(const Context *context) const {
  std::lock_guard<std::mutex> lock(contextMutex_);
  return std::any_of(contexts_.begin(), contexts_.end(), [&](const auto &c) { return c.get() == context; });
}

cudaError_t CUDAInterceptor::primaryContext(Context **context, int device) {
  int count = 0;
  if (auto err = getDeviceCount(&count)) return err;
  if (device < 0 || device >= count) return cudaErrorInvalidDevice;
  std::lock_guard<std::mutex> lock(contextMutex_);
  if (primaryContexts_.size() < static_cast<size_t>(count)) primaryContexts_.resize(static_cast<size_t>(count));
  Context *&primary = primaryContexts_[static_cast<size_t>(device)];
  if (!primary) {
    contexts_.push_back(std::make_unique<Context>());
    primary = contexts_.back().get();
    primary->id = contexts_.size();
    primary->device = device;
    primary->primary = true;
  }
  *context = primary;
  return cudaSuccess;
}

cudaError_t CUDAInterceptor::useDevice() {
  if (auto err = ensureInitialized()) return err;
  if (Context *current = currentContext()) {
    if (current->destroyed) return cudaErrorContextIsDestroyed;
    if (!current->active()) current->runtimeUses = current->up = true;   // reset since
    return cudaSuccess;
  }
  Context *primary = nullptr;
  if (auto err = primaryContext(&primary, core::RuntimeEngine::instance().getDeviceId())) return err;
  primary->runtimeUses = primary->up = true;
  t_contexts.push_back(primary);
  return cudaSuccess;
}

cudaError_t CUDAInterceptor::pushContext(Context *context) {
  if (!context) return cudaErrorInvalidValue;
  if (!isContext(context)) return cudaErrorDeviceUninitialized;
  if (context->destroyed) return cudaErrorContextIsDestroyed;
  if (const auto r = core::RuntimeEngine::instance().setDevice(context->device); r != VGREResult::SUCCESS)
    return convertResult(r);
  t_contexts.push_back(context);
  return cudaSuccess;
}

cudaError_t CUDAInterceptor::popContext(Context **context) {
  if (t_contexts.empty()) return cudaErrorDeviceUninitialized;
  if (context) *context = t_contexts.back();
  t_contexts.pop_back();
  if (Context *next = currentContext()) return convertResult(core::RuntimeEngine::instance().setDevice(next->device));
  return cudaSuccess;
}

cudaError_t CUDAInterceptor::setContext(Context *context) {
  if (!context) return t_contexts.empty() ? cudaSuccess : popContext(nullptr);
  if (context == currentContext() && !context->destroyed)
    return convertResult(core::RuntimeEngine::instance().setDevice(context->device));
  const size_t before = t_contexts.size();
  if (auto err = pushContext(context)) return err;
  if (before) t_contexts.erase(t_contexts.end() - 2);
  return cudaSuccess;
}

cudaError_t CUDAInterceptor::createContext(Context **context, unsigned int flags, int device) {
  const unsigned int schedule = flags & 7u;
  if (!context || (flags & ~0xFFu) || (schedule & (schedule - 1))) return cudaErrorInvalidValue;
  int count = 0;
  if (auto err = getDeviceCount(&count)) return err;
  if (device < 0 || device >= count) return cudaErrorInvalidDevice;
  Context *made = nullptr;
  {
    std::lock_guard<std::mutex> lock(contextMutex_);
    contexts_.push_back(std::make_unique<Context>());
    made = contexts_.back().get();
    made->id = contexts_.size();
    made->device = device;
    made->flags = flags;
    made->users = 1;
  }
  if (auto err = pushContext(made)) return err;
  *context = made;
  return cudaSuccess;
}

cudaError_t CUDAInterceptor::releaseContextMemory(Context *context) {
  if (auto err = deviceSynchronize()) return err;
  std::vector<void *> mine, pages, registered;
  {
    std::lock_guard<std::mutex> lock(contextMutex_);
    for (const auto &[ptr, owner] : contextMemory_)
      if (owner == context) mine.push_back(ptr);
  }
  {
    std::lock_guard<std::mutex> lock(pinnedMutex_);
    for (const auto &[at, p] : pinned_)
      if (p.context == context) (p.registered ? registered : pages).push_back(p.base);
  }
  for (void *ptr : mine) (void)free(ptr);
  for (void *ptr : pages) (void)freeHost(ptr);
  for (void *ptr : registered) (void)hostUnregister(ptr);
  return cudaSuccess;
}

cudaError_t CUDAInterceptor::destroyContext(Context *context) {
  if (!context) return cudaErrorInvalidValue;
  if (!isContext(context) || context->primary) return cudaErrorDeviceUninitialized;
  if (context->destroyed) return cudaErrorContextIsDestroyed;
  if (auto err = releaseContextMemory(context)) return err;
  context->destroyed = true;
  return currentContext() == context ? popContext(nullptr) : cudaSuccess;
}

cudaError_t CUDAInterceptor::retainPrimaryContext(Context **context, int device) {
  if (!context) return cudaErrorInvalidValue;
  if (auto err = primaryContext(context, device)) return err;
  ++(*context)->users;
  (*context)->up = true;
  return cudaSuccess;
}

cudaError_t CUDAInterceptor::releasePrimaryContext(int device) {
  Context *primary = nullptr;
  if (auto err = primaryContext(&primary, device)) return err;
  unsigned int users = primary->users;
  do {
    if (users == 0) return cudaErrorDeviceUninitialized;
  } while (!primary->users.compare_exchange_weak(users, users - 1));
  return users == 1 && !primary->runtimeUses && primary->up ? resetPrimaryContext(device) : cudaSuccess;
}

cudaError_t CUDAInterceptor::resetPrimaryContext(int device) {
  Context *primary = nullptr;
  if (auto err = primaryContext(&primary, device)) return err;
  if (primary->up)
    if (auto err = releaseContextMemory(primary)) return err;
  primary->runtimeUses = primary->up = false;
  return cudaSuccess;
}


} // namespace api
} // namespace vgre
