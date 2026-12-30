// CUDA Driver API — external memory & semaphore
//
// Memory is mapped by CUDAInterceptor, for this and the runtime API alike. Semaphores mirror
// cuda_external_semaphore.cpp, using CU* types and CUresult returns, on the same OS
// primitives (eventfd on Linux).

#include "vgre/core/device_residency.h"
#include "cuda_driver_internal.h"
#include "vgre/common/logger.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <unordered_map>

#include "vgre/common/os_backend.h"
#if defined(__linux__)
#include <sys/eventfd.h>  // eventfd() — POSIX opaque FD semaphore
#elif defined(__APPLE__)
#include <dispatch/dispatch.h>
#endif

extern "C" {

// ── External Memory ───────────────────────────────────────────────────────────

using CUexternalMemory = uint64_t;

struct CUDA_EXTERNAL_MEMORY_HANDLE_DESC {
  int     type;
  union {
    int   fd;
    struct { void *handle; const void *name; } win32;
    const void *nvSciBufObject;
  } handle;
  unsigned long long size;
  unsigned int       flags;
  unsigned int       reserved[16];
};

struct CUDA_EXTERNAL_MEMORY_BUFFER_DESC {
  unsigned long long offset;
  unsigned long long size;
  unsigned int       flags;
  unsigned int       reserved[16];
};

struct CUDA_EXTERNAL_MEMORY_MIPMAPPED_ARRAY_DESC {
  unsigned long long offset;
  CUDA_ARRAY3D_DESCRIPTOR arrayDesc;
  unsigned int numLevels;
  unsigned int reserved[16];
};

CUresult cuImportExternalMemory(CUexternalMemory *extMemOut, const CUDA_EXTERNAL_MEMORY_HANDLE_DESC *desc) {
  if (!desc) return CUDA_ERROR_INVALID_VALUE;
  return toCU(vgre::api::CUDAInterceptor::instance().importExternalMemory(
      extMemOut, desc->type, desc->handle.fd, desc->handle.win32.handle, desc->handle.win32.name, desc->size, desc->flags));
}

CUresult cuDestroyExternalMemory(CUexternalMemory extMem) {
  return toCU(vgre::api::CUDAInterceptor::instance().destroyExternalMemory(extMem));
}

CUresult cuExternalMemoryGetMappedBuffer(CUdeviceptr *devPtr, CUexternalMemory extMem,
                                         const CUDA_EXTERNAL_MEMORY_BUFFER_DESC *desc) {
  if (!desc || desc->flags) return CUDA_ERROR_INVALID_VALUE;
  return toCU(vgre::api::CUDAInterceptor::instance().externalMemoryBuffer(devPtr, extMem, desc->offset, desc->size));
}

CUresult cuExternalMemoryGetMappedMipmappedArray(CUmipmappedArray *mipmapOut, CUexternalMemory extMem,
                                                 const CUDA_EXTERNAL_MEMORY_MIPMAPPED_ARRAY_DESC *desc) {
  if (!desc) return CUDA_ERROR_INVALID_VALUE;
  const auto &a = desc->arrayDesc;
  vgre::api::cudaChannelFormatDesc channels;
  if (auto err = vgreChannelDesc(a.Format, a.NumChannels, channels)) return err;
  return toCU(vgre::api::CUDAInterceptor::instance().externalMemoryArray(
      mipmapOut, extMem, desc->offset, channels, {a.Width, a.Height, a.Depth}, desc->numLevels, a.Flags));
}

// ── External Semaphore ───────────────────────────────────────────────────────

struct CUextSem_st {
  int type = 0;
#if defined(__linux__)
  int efd = -1;
#elif defined(__APPLE__)
  dispatch_semaphore_t dsem = nullptr;
#elif defined(_WIN32)
  void *hEvent = nullptr;
#endif
  std::atomic<uint64_t> timelineValue{0};
};

using CUexternalSemaphore = uint64_t;

static std::mutex            g_cuExtSemMu;
static std::unordered_map<uint64_t, CUextSem_st*> g_cuExtSems;
static std::atomic<uint64_t> g_cuNextExtSemHandle{1};

struct CUexternalSemaphoreHandleDesc {
  int type;
  union {
    int fd;
    struct { void *handle; const void *name; } win32;
  } handle;
  unsigned int flags;
};

struct CUexternalSemaphoreSignalParams {
  struct { unsigned long long value; } fence;
};

struct CUexternalSemaphoreWaitParams {
  struct { unsigned long long value; } fence;
};

CUresult cuImportExternalSemaphore(CUexternalSemaphore *extSemOut,
                                   const CUexternalSemaphoreHandleDesc *semHandleDesc) {
  VGRE_HOST_ACCESS();
  if (!extSemOut || !semHandleDesc) return CUDA_ERROR_INVALID_VALUE;

  auto *s = new CUextSem_st();
  s->type = semHandleDesc->type;

#if defined(__linux__)
  if (semHandleDesc->type == 1) { // opaque fd
    s->efd = dup(semHandleDesc->handle.fd);
    if (s->efd < 0) s->efd = eventfd(0, EFD_NONBLOCK | EFD_SEMAPHORE);
  } else if (semHandleDesc->type == 4) { // timeline fd
    s->efd = dup(semHandleDesc->handle.fd);
    if (s->efd < 0) s->efd = eventfd(0, EFD_NONBLOCK);
  } else {
    s->efd = eventfd(0, EFD_NONBLOCK | EFD_SEMAPHORE);
    VGRE_LOG_WARN("DriverExt",
        "cuImportExternalSemaphore: unsupported type " +
        std::to_string(semHandleDesc->type) + " — using local eventfd");
  }
#elif defined(_WIN32)
  s->hEvent = CreateEvent(nullptr, FALSE, FALSE, nullptr);
#elif defined(__APPLE__)
  s->dsem = dispatch_semaphore_create(0);
  if (!s->dsem) { delete s; return CUDA_ERROR_INVALID_VALUE; }
#endif

  uint64_t h = g_cuNextExtSemHandle.fetch_add(1, std::memory_order_relaxed);
  {
    std::lock_guard<std::mutex> lk(g_cuExtSemMu);
    g_cuExtSems[h] = s;
  }
  *extSemOut = h;
  return CUDA_SUCCESS;
}

CUresult cuDestroyExternalSemaphore(CUexternalSemaphore extSem) {
  VGRE_HOST_ACCESS();
  std::lock_guard<std::mutex> lk(g_cuExtSemMu);
  auto it = g_cuExtSems.find(extSem);
  if (it == g_cuExtSems.end()) return CUDA_ERROR_INVALID_VALUE;
  auto *s = it->second;
#if defined(__linux__)
  if (s->efd >= 0) close(s->efd);
#elif defined(_WIN32)
  if (s->hEvent) CloseHandle(static_cast<HANDLE>(s->hEvent));
#elif defined(__APPLE__)
  if (s->dsem) dispatch_release(s->dsem);
#endif
  delete s;
  g_cuExtSems.erase(it);
  return CUDA_SUCCESS;
}

CUresult cuSignalExternalSemaphoresAsync(const CUexternalSemaphore *extSems,
                                         const CUexternalSemaphoreSignalParams *paramsArray,
                                         unsigned int numExtSems,
                                         CUstream /*hStream*/) {
  VGRE_HOST_ACCESS();
  if (!extSems || numExtSems == 0) return CUDA_ERROR_INVALID_VALUE;
  std::lock_guard<std::mutex> lk(g_cuExtSemMu);
  for (unsigned i = 0; i < numExtSems; ++i) {
    auto it = g_cuExtSems.find(extSems[i]);
    if (it == g_cuExtSems.end()) continue;
    auto *s = it->second;
#if defined(__linux__)
    if (s->efd >= 0) {
      uint64_t v = paramsArray ? paramsArray[i].fence.value : 1ULL;
      if (v == 0) v = 1;
      ssize_t wr;
      do { wr = write(s->efd, &v, sizeof(v)); } while (wr < 0 && errno == EINTR);
    }
#elif defined(_WIN32)
    if (s->hEvent) SetEvent(static_cast<HANDLE>(s->hEvent));
#elif defined(__APPLE__)
    if (s->dsem) dispatch_semaphore_signal(s->dsem);
#endif
    if (paramsArray) s->timelineValue.store(paramsArray[i].fence.value);
  }
  return CUDA_SUCCESS;
}

CUresult cuWaitExternalSemaphoresAsync(const CUexternalSemaphore *extSems,
                                       const CUexternalSemaphoreWaitParams *paramsArray,
                                       unsigned int numExtSems,
                                       CUstream /*hStream*/) {
  VGRE_HOST_ACCESS();
  if (!extSems || numExtSems == 0) return CUDA_ERROR_INVALID_VALUE;
  for (unsigned i = 0; i < numExtSems; ++i) {
    CUextSem_st *s = nullptr;
    {
      std::lock_guard<std::mutex> lk(g_cuExtSemMu);
      auto it = g_cuExtSems.find(extSems[i]);
      if (it == g_cuExtSems.end()) continue;
      s = it->second;
    }
    if (!s) continue;

    [[maybe_unused]] uint64_t waitVal = paramsArray ? paramsArray[i].fence.value : 1ULL;
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);

#if defined(__linux__)
    if (s->efd >= 0) {
      while (std::chrono::steady_clock::now() < deadline) {
        struct pollfd pfd{s->efd, POLLIN, 0};
        int ret = poll(&pfd, 1, 5);
        if (ret > 0 && (pfd.revents & POLLIN)) {
          uint64_t val = 0;
          if (read(s->efd, &val, sizeof(val)) == sizeof(val)) {
            if (val >= waitVal) break;
          }
        }
      }
    }
#elif defined(_WIN32)
    if (s->hEvent) WaitForSingleObject(static_cast<HANDLE>(s->hEvent), 30000);
#elif defined(__APPLE__)
    if (s->dsem) {
      while (std::chrono::steady_clock::now() < deadline) {
        if (dispatch_semaphore_wait(s->dsem,
                dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_MSEC)) == 0)
          break;
      }
    }
#endif
  }
  return CUDA_SUCCESS;
}

} // extern "C"
