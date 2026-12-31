// Memory and events shared with other processes: cudaIpc* and cuIpc*.
//
// cudaIpcGetMemHandle makes the pages of the allocation those of a shared memory segment
// (MemoryManager::exportAllocation); the process that opens the handle maps the same pages, so
// what one writes the other reads. An interprocess event keeps its recordings in a segment too
// (core::Event). A handle holds the segment's name.
//
// Windows cannot put a segment where an allocation already is: memory handles are
// cudaErrorNotSupported there, events work.

#include "vgre/api/cuda_interceptor.h"
#include "vgre/common/os_backend.h"
#include "vgre/core/device_residency.h"
#include "vgre/core/memory_manager.h"
#include "vgre/core/runtime_engine.h"
#include "vgre/core/shm_manager.h"
#include <cstring>
#include <map>
#include <mutex>

using namespace vgre::api;

namespace {

constexpr uint64_t kMemoryMagic = 0x5647524549504300ull, kEventMagic = 0x5647524549504345ull;

struct IpcHandle {     // cudaIpcMemHandle_t, cudaIpcEventHandle_t, CUipcMemHandle, CUipcEventHandle
  uint64_t magic;
  uint64_t size;
  char segment[48];
};
static_assert(sizeof(IpcHandle) == 64, "CUDA_IPC_HANDLE_SIZE");

bool name(IpcHandle &handle, const std::string &segment) {
  if (segment.empty() || segment.size() >= sizeof(handle.segment)) return false;
  std::memcpy(handle.segment, segment.c_str(), segment.size() + 1);
  return true;
}
bool valid(const IpcHandle &h, uint64_t magic) {
  return h.magic == magic && h.segment[0] && std::memchr(h.segment, 0, sizeof(h.segment));
}

// Opening a handle again gives the same address.
struct Opened {
  void *ptr;
  int uses;
};
std::mutex g_mutex;
std::map<std::string, Opened> &opened() {
  static std::map<std::string, Opened> segments;
  return segments;
}

cudaError_t getMemHandle(IpcHandle *handle, const void *ptr) {
  auto &api = CUDAInterceptor::instance();
  if (auto err = api.useDevice()) return err;
  CUDAInterceptor::PointerInfo info;
  if (!handle || !api.pointerInfo(ptr, info) || info.host || info.managed || info.imported || info.pool)
    return cudaErrorInvalidValue;
  if (auto err = api.deviceSynchronize()) return err;   // no kernel may write the pages that are replaced
  void *base = nullptr;
  size_t size = 0;
  std::string segment;
  const auto r = vgre::core::RuntimeEngine::instance()
                     .memoryManagerForHandle(const_cast<void *>(ptr))
                     .exportAllocation(ptr, base, size, segment);
  if (r != vgre::VGREResult::SUCCESS) return CUDAInterceptor::convertResult(r);
  IpcHandle h{kMemoryMagic, size, {}};
  if (!name(h, segment)) return cudaErrorInvalidValue;
  *handle = h;
  return cudaSuccess;
}

cudaError_t openMemHandle(void **ptr, const IpcHandle &h, unsigned int flags) {
  auto &api = CUDAInterceptor::instance();
  if (auto err = api.useDevice()) return err;
  if (!ptr || (flags & ~1u) || !valid(h, kMemoryMagic) || h.size == 0) return cudaErrorInvalidValue;
  std::lock_guard<std::mutex> lock(g_mutex);
  const auto known = opened().find(h.segment);
  if (known != opened().end()) {
    ++known->second.uses;
    *ptr = known->second.ptr;
    return cudaSuccess;
  }
  auto segment = std::make_shared<vgre::core::ShmManager>();
  if (segment->open(h.segment, static_cast<size_t>(h.size), false) != vgre::VGREResult::SUCCESS)
    return cudaErrorMapBufferObjectFailed;
  void *base = segment->getBasePtr();
  auto &engine = vgre::core::RuntimeEngine::instance();
  const auto r = engine.getMemoryManager().adopt({base, [segment](void *) {}}, static_cast<size_t>(h.size), engine.getDeviceId());
  if (r != vgre::VGREResult::SUCCESS) return CUDAInterceptor::convertResult(r);
  opened()[h.segment] = {base, 1};
  *ptr = base;
  return cudaSuccess;
}

cudaError_t closeMemHandle(void *ptr) {
  auto &api = CUDAInterceptor::instance();
  if (auto err = api.useDevice()) return err;
  std::lock_guard<std::mutex> lock(g_mutex);
  for (auto it = opened().begin(); it != opened().end(); ++it) {
    if (it->second.ptr != ptr) continue;
    if (--it->second.uses) return cudaSuccess;
    opened().erase(it);
    (void)api.deviceSynchronize();
    return api.free(ptr);
  }
  return cudaErrorInvalidValue;
}

cudaError_t getEventHandle(IpcHandle *handle, cudaEvent_t event) {
  if (!handle || !event) return cudaErrorInvalidValue;
  IpcHandle h{kEventMagic, 0, {}};
  if (!name(h, event->sharedName())) return cudaErrorInvalidResourceHandle;   // no interprocess event
  *handle = h;
  return cudaSuccess;
}

cudaError_t openEventHandle(cudaEvent_t *event, const IpcHandle &h) {
  if (auto err = CUDAInterceptor::instance().useDevice()) return err;
  if (!event || !valid(h, kEventMagic)) return cudaErrorInvalidValue;
  auto made = vgre::core::Event::open(h.segment);
  if (!made) return cudaErrorMapBufferObjectFailed;
  *event = made.release();
  return cudaSuccess;
}

} // namespace

extern "C" {

cudaError_t cudaIpcGetMemHandle(IpcHandle *handle, void *devPtr) {
  VGRE_HOST_ACCESS();
  return recordError(getMemHandle(handle, devPtr));
}
cudaError_t cudaIpcOpenMemHandle(void **devPtr, IpcHandle handle, unsigned int flags) {
  VGRE_HOST_ACCESS();
  return recordError(openMemHandle(devPtr, handle, flags));
}
cudaError_t cudaIpcCloseMemHandle(void *devPtr) {
  VGRE_HOST_ACCESS();
  return recordError(closeMemHandle(devPtr));
}
cudaError_t cudaIpcGetEventHandle(IpcHandle *handle, cudaEvent_t event) {
  VGRE_HOST_ACCESS();
  return recordError(getEventHandle(handle, event));
}
cudaError_t cudaIpcOpenEventHandle(cudaEvent_t *event, IpcHandle handle) {
  VGRE_HOST_ACCESS();
  return recordError(openEventHandle(event, handle));
}

} // extern "C"
