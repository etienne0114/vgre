// CUDA Driver API — external memory & semaphore
//
// Both are CUDAInterceptor's, for this and the runtime API alike.

#include "vgre/core/device_residency.h"
#include "cuda_driver_internal.h"

#include <cstdint>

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

using CUexternalSemaphore = uint64_t;
using SemaphoreParams = vgre::api::CUDAInterceptor::ExternalSemaphoreParams;   // to signal and to wait
using vgre::core::GraphNodeType;

struct CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC {
  int type;
  union {
    int fd;
    struct { void *handle; const void *name; } win32;
    const void *nvSciSyncObj;
  } handle;
  unsigned int flags;
  unsigned int reserved[16];
};
static_assert(sizeof(CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC) == 96, "cuda.h's struct");

CUresult cuImportExternalSemaphore(CUexternalSemaphore *extSem_out, const CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC *desc) {
  VGRE_HOST_ACCESS();
  if (!desc) return CUDA_ERROR_INVALID_VALUE;
  const auto &h = desc->handle;
  const bool fd = desc->type == 1 || desc->type == 9;
  return toCU(vgre::api::CUDAInterceptor::instance().importExternalSemaphore(
      extSem_out, desc->type, fd ? h.fd : -1, fd ? nullptr : h.win32.handle, fd ? nullptr : h.win32.name, desc->flags));
}

CUresult cuDestroyExternalSemaphore(CUexternalSemaphore extSem) {
  VGRE_HOST_ACCESS();
  return toCU(vgre::api::CUDAInterceptor::instance().destroyExternalSemaphore(extSem));
}

CUresult cuSignalExternalSemaphoresAsync(const CUexternalSemaphore *extSems, const SemaphoreParams *params,
                                         unsigned int numExtSems, CUstream stream) {
  VGRE_HOST_ACCESS();
  return toCU(vgre::api::CUDAInterceptor::instance().externalSemaphoresAsync(GraphNodeType::SEMAPHORE_SIGNAL, extSems, params,
                                                                             numExtSems, stream));
}

CUresult cuWaitExternalSemaphoresAsync(const CUexternalSemaphore *extSems, const SemaphoreParams *params,
                                       unsigned int numExtSems, CUstream stream) {
  VGRE_HOST_ACCESS();
  return toCU(vgre::api::CUDAInterceptor::instance().externalSemaphoresAsync(GraphNodeType::SEMAPHORE_WAIT, extSems, params,
                                                                             numExtSems, stream));
}

} // extern "C"
