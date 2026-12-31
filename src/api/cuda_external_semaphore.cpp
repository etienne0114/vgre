// Semaphores of other APIs and processes (cudaImportExternalSemaphore and cuImportExternalSemaphore).
//
// A signal or a wait runs in its stream's order, on the object the other side uses:
//   Linux    an opaque or timeline descriptor of a graphics driver is a DRM sync object, which any
//            render node can open; an eventfd, for programs without one, is a binary semaphore
//   Windows  a D3D12 or D3D11 fence through D3D12, and an event object as an opaque handle
//   macOS    has no object of these kinds that is shared by a descriptor

#include "vgre/api/cuda_interceptor.h"
#include "vgre/common/os_backend.h"
#include "vgre/common/platform.h"
#include "vgre/core/device_residency.h"
#include "vgre/core/scheduler.h"

#include <mutex>
#include <string>
#include <unordered_map>

#if defined(__linux__)
#include <cerrno>
#include <fcntl.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <time.h>
#include <unistd.h>
#if __has_include(<drm/drm.h>)
#include <drm/drm.h>
#endif
#elif defined(_WIN32)
#include <d3d12.h>
#include <dxgi1_4.h>
#endif

namespace vgre {
namespace api {

namespace {

// cudaExternalSemaphoreHandleType
enum HandleType {
  kOpaqueFd = 1, kOpaqueWin32 = 2, kOpaqueWin32Kmt = 3, kD3D12Fence = 4, kD3D11Fence = 5, kNvSciSync = 6,
  kKeyedMutex = 7, kKeyedMutexKmt = 8, kTimelineFd = 9, kTimelineWin32 = 10,
};

struct Semaphore {
  virtual ~Semaphore() = default;
  virtual void signal(uint64_t value) = 0;
  virtual void wait(uint64_t value) = 0;   // blocks
};

#if defined(__linux__)

struct EventSemaphore : Semaphore {
  int fd;
  explicit EventSemaphore(int f) : fd(f) {}
  ~EventSemaphore() override { ::close(fd); }
  void signal(uint64_t) override {
    const uint64_t one = 1;
    while (::write(fd, &one, sizeof one) < 0 && errno == EINTR) {}
  }
  void wait(uint64_t) override {
    uint64_t count = 0;
    while (::read(fd, &count, sizeof count) != static_cast<ssize_t>(sizeof count)) {
      if (errno != EAGAIN && errno != EINTR) return;
      pollfd ready{fd, POLLIN, 0};   // the descriptor does not block
      (void)::poll(&ready, 1, -1);
    }
  }
};

#if defined(DRM_IOCTL_SYNCOBJ_TIMELINE_SIGNAL)
int retried(int device, unsigned long request, void *arg) {
  int r;
  do r = ::ioctl(device, request, arg);
  while (r < 0 && (errno == EINTR || errno == EAGAIN));
  return r;
}

struct SyncObject : Semaphore {
  int device;
  uint32_t handle;
  bool timeline;
  SyncObject(int d, uint32_t h, bool t) : device(d), handle(h), timeline(t) {}
  ~SyncObject() override {
    drm_syncobj_destroy gone{};
    gone.handle = handle;
    (void)retried(device, DRM_IOCTL_SYNCOBJ_DESTROY, &gone);
    ::close(device);
  }
  void signal(uint64_t value) override {
    if (timeline) {
      drm_syncobj_timeline_array points{};
      points.handles = reinterpret_cast<uintptr_t>(&handle);
      points.points = reinterpret_cast<uintptr_t>(&value);
      points.count_handles = 1;
      (void)retried(device, DRM_IOCTL_SYNCOBJ_TIMELINE_SIGNAL, &points);
      return;
    }
    each(DRM_IOCTL_SYNCOBJ_SIGNAL);
  }
  void wait(uint64_t value) override {
    for (;;) {
      timespec now{};
      ::clock_gettime(CLOCK_MONOTONIC, &now);
      const int64_t until = (static_cast<int64_t>(now.tv_sec) + 1) * 1000000000 + now.tv_nsec;
      int r;
      if (timeline) {
        drm_syncobj_timeline_wait on{};
        on.handles = reinterpret_cast<uintptr_t>(&handle);
        on.points = reinterpret_cast<uintptr_t>(&value);
        on.timeout_nsec = until;
        on.count_handles = 1;
        on.flags = DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT;
        r = retried(device, DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT, &on);
      } else {
        drm_syncobj_wait on{};
        on.handles = reinterpret_cast<uintptr_t>(&handle);
        on.timeout_nsec = until;
        on.count_handles = 1;
        on.flags = DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT;
        r = retried(device, DRM_IOCTL_SYNCOBJ_WAIT, &on);
      }
      if (r < 0 && errno == ETIME) continue;
      if (r == 0 && !timeline) each(DRM_IOCTL_SYNCOBJ_RESET);   // a wait takes a binary semaphore's signal
      return;
    }
  }
  void each(unsigned long request) {
    drm_syncobj_array one{};
    one.handles = reinterpret_cast<uintptr_t>(&handle);
    one.count_handles = 1;
    (void)retried(device, request, &one);
  }
};

std::shared_ptr<Semaphore> openSyncObject(int fd, bool timeline) {
  for (int node = 128; node < 192; ++node) {
    const int device = ::open(("/dev/dri/renderD" + std::to_string(node)).c_str(), O_RDWR | O_CLOEXEC);
    if (device < 0) continue;
    drm_syncobj_handle import{};
    import.fd = fd;
    if (retried(device, DRM_IOCTL_SYNCOBJ_FD_TO_HANDLE, &import) == 0)
      return std::make_shared<SyncObject>(device, import.handle, timeline);
    ::close(device);
  }
  return nullptr;
}
#else
std::shared_ptr<Semaphore> openSyncObject(int, bool) { return nullptr; }
#endif

std::shared_ptr<Semaphore> openDescriptor(int fd, bool timeline) {
  char target[64] = {};
  const ssize_t n = ::readlink(("/proc/self/fd/" + std::to_string(fd)).c_str(), target, sizeof target - 1);
  if (n > 0 && std::string(target) == "anon_inode:[eventfd]") {
    if (timeline) return nullptr;   // has no value two sides could both wait for
    const int flags = ::fcntl(fd, F_GETFL);
    if (flags < 0 || ::fcntl(fd, F_SETFL, flags | O_NONBLOCK) < 0) return nullptr;
    return std::make_shared<EventSemaphore>(fd);
  }
  auto opened = openSyncObject(fd, timeline);
  if (opened) ::close(fd);   // the descriptor is CUDA's once it is imported
  return opened;
}

#elif defined(_WIN32)

struct EventSemaphore : Semaphore {
  HANDLE event;
  explicit EventSemaphore(HANDLE e) : event(e) {}
  ~EventSemaphore() override { ::CloseHandle(event); }
  void signal(uint64_t) override { ::SetEvent(event); }
  void wait(uint64_t) override { ::WaitForSingleObject(event, INFINITE); }
};

struct Fence : Semaphore {
  ID3D12Device *device;
  ID3D12Fence *fence;
  Fence(ID3D12Device *d, ID3D12Fence *f) : device(d), fence(f) {}
  ~Fence() override {
    fence->Release();
    device->Release();
  }
  void signal(uint64_t value) override { (void)fence->Signal(value); }
  // Without an event the call returns when the fence has the value.
  void wait(uint64_t value) override { (void)fence->SetEventOnCompletion(value, nullptr); }
};

// Only an event object can be signaled as one: the check has no effect on it.
bool isEvent(HANDLE handle) {
  using Query = LONG(WINAPI *)(HANDLE, int, void *, ULONG, ULONG *);
  const auto query = reinterpret_cast<Query>(reinterpret_cast<void *>(::GetProcAddress(::GetModuleHandleW(L"ntdll.dll"), "NtQueryEvent")));
  struct { LONG type, state; } basic{};
  return query && query(handle, 0, &basic, sizeof basic, nullptr) == 0;
}

std::shared_ptr<Semaphore> openEvent(HANDLE handle, const wchar_t *name) {
  HANDLE own = nullptr;
  if (name) own = ::OpenEventW(SYNCHRONIZE | EVENT_MODIFY_STATE, FALSE, name);
  else if (isEvent(handle))
    (void)::DuplicateHandle(::GetCurrentProcess(), handle, ::GetCurrentProcess(), &own, 0, FALSE, DUPLICATE_SAME_ACCESS);
  return own ? std::make_shared<EventSemaphore>(own) : nullptr;
}

// The fence is of one adapter: ask each, and the software one last.
std::shared_ptr<Semaphore> openFence(HANDLE handle, const wchar_t *name) {
  static const HMODULE d3d12 = ::LoadLibraryW(L"d3d12.dll"), dxgi = ::LoadLibraryW(L"dxgi.dll");
  if (!d3d12 || !dxgi) return nullptr;
  using CreateFactory = HRESULT(WINAPI *)(REFIID, void **);
  const auto createFactory = reinterpret_cast<CreateFactory>(reinterpret_cast<void *>(::GetProcAddress(dxgi, "CreateDXGIFactory1")));
  const auto createDevice = reinterpret_cast<PFN_D3D12_CREATE_DEVICE>(reinterpret_cast<void *>(::GetProcAddress(d3d12, "D3D12CreateDevice")));
  IDXGIFactory4 *factory = nullptr;
  if (!createFactory || !createDevice || FAILED(createFactory(__uuidof(IDXGIFactory4), reinterpret_cast<void **>(&factory))))
    return nullptr;
  std::shared_ptr<Semaphore> found;
  const auto tryAdapter = [&](IDXGIAdapter1 *adapter) {
    ID3D12Device *device = nullptr;
    if (SUCCEEDED(createDevice(adapter, D3D_FEATURE_LEVEL_11_0, __uuidof(ID3D12Device), reinterpret_cast<void **>(&device)))) {
      HANDLE shared = handle;
      ID3D12Fence *fence = nullptr;
      if (name && FAILED(device->OpenSharedHandleByName(name, GENERIC_ALL, &shared))) shared = nullptr;
      if (shared && SUCCEEDED(device->OpenSharedHandle(shared, __uuidof(ID3D12Fence), reinterpret_cast<void **>(&fence))))
        found = std::make_shared<Fence>(device, fence);
      else
        device->Release();
      if (name && shared) ::CloseHandle(shared);
    }
    adapter->Release();
  };
  IDXGIAdapter1 *adapter = nullptr;
  for (UINT i = 0; !found && factory->EnumAdapters1(i, &adapter) != DXGI_ERROR_NOT_FOUND; ++i) tryAdapter(adapter);
  if (!found && SUCCEEDED(factory->EnumWarpAdapter(__uuidof(IDXGIAdapter1), reinterpret_cast<void **>(&adapter)))) tryAdapter(adapter);
  factory->Release();
  return found;
}

#endif

struct Semaphores {
  std::mutex mutex;
  std::unordered_map<uint64_t, std::shared_ptr<Semaphore>> known;
  uint64_t next = 1;
};
Semaphores &semaphores() {
  static Semaphores all;
  return all;
}

} // namespace

cudaError_t CUDAInterceptor::importExternalSemaphore(uint64_t *semaphore, int handleType, int fd, void *win32Handle,
                                                     const void *win32Name, unsigned int flags) {
  if (auto err = ensureInitialized()) return err;
  if (!semaphore || flags || handleType < kOpaqueFd || handleType > kTimelineWin32) return cudaErrorInvalidValue;
  std::shared_ptr<Semaphore> opened;
#if defined(__linux__)
  (void)win32Handle;
  (void)win32Name;
  if (handleType != kOpaqueFd && handleType != kTimelineFd) return cudaErrorNotSupported;
  if (fd < 0) return cudaErrorInvalidValue;
  opened = openDescriptor(fd, handleType == kTimelineFd);
#elif defined(_WIN32)
  (void)fd;
  const auto *name = static_cast<const wchar_t *>(win32Name);
  if (handleType != kOpaqueWin32 && handleType != kD3D12Fence && handleType != kD3D11Fence && handleType != kTimelineWin32)
    return cudaErrorNotSupported;
  if (!win32Handle == !name) return cudaErrorInvalidValue;
  opened = handleType == kOpaqueWin32 ? openEvent(win32Handle, name) : openFence(win32Handle, name);
#else
  (void)fd;
  (void)win32Handle;
  (void)win32Name;
  return cudaErrorNotSupported;
#endif
  if (!opened) return cudaErrorOperatingSystem;
  auto &all = semaphores();
  std::lock_guard<std::mutex> lock(all.mutex);
  *semaphore = all.next++;
  all.known.emplace(*semaphore, std::move(opened));
  return cudaSuccess;
}

cudaError_t CUDAInterceptor::destroyExternalSemaphore(uint64_t semaphore) {
  auto &all = semaphores();
  std::shared_ptr<Semaphore> gone;   // closed without the lock, and once no queued work has it
  std::lock_guard<std::mutex> lock(all.mutex);
  const auto it = all.known.find(semaphore);
  if (it == all.known.end()) return cudaErrorInvalidResourceHandle;
  gone = std::move(it->second);
  all.known.erase(it);
  return cudaSuccess;
}

cudaError_t CUDAInterceptor::semaphoreAction(GraphNodeType type, const std::vector<uint64_t> &ids,
                                             const std::vector<ExternalSemaphoreParams> &params, std::function<void()> &out) {
  struct Point { std::shared_ptr<Semaphore> semaphore; uint64_t value; };
  std::vector<Point> points;
  {
    auto &all = semaphores();
    std::lock_guard<std::mutex> lock(all.mutex);
    for (size_t i = 0; i < ids.size(); ++i) {
      const auto it = all.known.find(ids[i]);
      if (it == all.known.end()) return cudaErrorInvalidResourceHandle;
      if (params[i].flags) return cudaErrorInvalidValue;   // the only flags are for NvSciBuf memory
      points.push_back({it->second, params[i].params.fence.value});
    }
  }
  if (type == GraphNodeType::SEMAPHORE_SIGNAL) {
    out = [points] {
      vgre::core::residency::hostAccess();   // the other side reads what the stream wrote
      for (const auto &point : points) point.semaphore->signal(point.value);
    };
  } else {
    out = [points] {
      core::Scheduler::blockOn([&] {
        for (const auto &point : points) point.semaphore->wait(point.value);
      });
      vgre::core::residency::hostAccess();   // and the stream what the other side wrote
    };
  }
  return cudaSuccess;
}

} // namespace api
} // namespace vgre

// ── The runtime API ─────────────────────────────────────────────────────────

using namespace vgre::api;
using cudaExternalSemaphore_t = uint64_t;
using SemaphoreParams = CUDAInterceptor::ExternalSemaphoreParams;

struct cudaExternalSemaphoreHandleDesc {
  int type;
  union {
    int fd;
    struct { void *handle; const void *name; } win32;
    const void *nvSciSyncObj;
  } handle;
  unsigned int flags;
  unsigned int reserved[16];
};
static_assert(sizeof(cudaExternalSemaphoreHandleDesc) == 96, "driver_types.h's struct");

extern "C" {

VGRE_PUBLIC_API
cudaError_t cudaImportExternalSemaphore(cudaExternalSemaphore_t *extSem_out, const cudaExternalSemaphoreHandleDesc *desc) {
  VGRE_HOST_ACCESS();
  if (!desc) return recordError(cudaErrorInvalidValue);
  const auto &h = desc->handle;
  const bool fd = desc->type == 1 || desc->type == 9;
  return recordError(CUDAInterceptor::instance().importExternalSemaphore(
      extSem_out, desc->type, fd ? h.fd : -1, fd ? nullptr : h.win32.handle, fd ? nullptr : h.win32.name, desc->flags));
}

VGRE_PUBLIC_API
cudaError_t cudaDestroyExternalSemaphore(cudaExternalSemaphore_t extSem) {
  VGRE_HOST_ACCESS();
  return recordError(CUDAInterceptor::instance().destroyExternalSemaphore(extSem));
}

VGRE_PUBLIC_API
cudaError_t cudaSignalExternalSemaphoresAsync(const cudaExternalSemaphore_t *extSems, const SemaphoreParams *params,
                                              unsigned int numExtSems, cudaStream_t stream) {
  VGRE_HOST_ACCESS();
  return recordError(CUDAInterceptor::instance().externalSemaphoresAsync(
      vgre::core::GraphNodeType::SEMAPHORE_SIGNAL, extSems, params, numExtSems, stream));
}

VGRE_PUBLIC_API
cudaError_t cudaWaitExternalSemaphoresAsync(const cudaExternalSemaphore_t *extSems, const SemaphoreParams *params,
                                            unsigned int numExtSems, cudaStream_t stream) {
  VGRE_HOST_ACCESS();
  return recordError(CUDAInterceptor::instance().externalSemaphoresAsync(
      vgre::core::GraphNodeType::SEMAPHORE_WAIT, extSems, params, numExtSems, stream));
}

} // extern "C"
