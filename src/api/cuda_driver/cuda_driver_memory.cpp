// CUDA Driver API — cuda driver memory

#include "vgre/core/device_residency.h"
#include "cuda_driver_internal.h"
#include "vgre/common/platform.h"
#include <cstdint>
#include <mutex>
#include <unordered_map>

extern "C" {

VGRE_PUBLIC_API
CUresult cuMemAlloc(CUdeviceptr *dptr, size_t bytesize) {
  if (!dptr) return CUDA_ERROR_INVALID_VALUE;
  auto err = vgre::api::CUDAInterceptor::instance().malloc(dptr, bytesize);
  return toCU(err);
}

VGRE_PUBLIC_API
CUresult cuMemFree(CUdeviceptr dptr) {
  auto err = vgre::api::CUDAInterceptor::instance().free(dptr);
  return toCU(err);
}

VGRE_PUBLIC_API
CUresult cuMemcpyHtoD(CUdeviceptr dstDevice, const void *srcHost, size_t ByteCount) {
  auto err = vgre::api::CUDAInterceptor::instance().memcpy(dstDevice, srcHost, ByteCount,
                                                          vgre::api::cudaMemcpyHostToDevice);
  return toCU(err);
}

VGRE_PUBLIC_API
CUresult cuMemcpyDtoH(void *dstHost, CUdeviceptr srcDevice, size_t ByteCount) {
  auto err = vgre::api::CUDAInterceptor::instance().memcpy(dstHost, srcDevice, ByteCount,
                                                          vgre::api::cudaMemcpyDeviceToHost);
  return toCU(err);
}

VGRE_PUBLIC_API
CUresult cuMemcpyDtoD(CUdeviceptr dstDevice, CUdeviceptr srcDevice, size_t ByteCount) {
  auto err = vgre::api::CUDAInterceptor::instance().memcpy(dstDevice, srcDevice, ByteCount,
                                                          vgre::api::cudaMemcpyDeviceToDevice);
  return toCU(err);
}

CUresult cuMemAllocManaged(CUdeviceptr *dptr, size_t bytesize, unsigned int flags) {
  if (!dptr) return CUDA_ERROR_INVALID_VALUE;
  auto err = vgre::api::CUDAInterceptor::instance().mallocManaged(dptr, bytesize, flags);
  return toCU(err);
}

CUresult cuMemHostAlloc(void **pp, size_t bytesize, unsigned int flags) {
  VGRE_HOST_ACCESS();
  if (!pp) return CUDA_ERROR_INVALID_VALUE;
  auto err = vgre::api::CUDAInterceptor::instance().hostAlloc(pp, bytesize, flags);
  return toCU(err);
}

CUresult cuMemFreeHost(void *p) {
  auto err = vgre::api::CUDAInterceptor::instance().freeHost(p);
  return toCU(err);
}

CUresult cuMemHostGetDevicePointer(CUdeviceptr *pdptr, void *p, unsigned int flags) {
  if (flags) return CUDA_ERROR_INVALID_VALUE;
  return toCU(vgre::api::CUDAInterceptor::instance().hostGetDevicePointer(pdptr, p));
}

CUresult cuMemHostGetDevicePointer_v2(CUdeviceptr *pdptr, void *p, unsigned int flags) {
  return cuMemHostGetDevicePointer(pdptr, p, flags);
}

CUresult cuMemHostGetFlags(unsigned int *pFlags, void *p) {
  return toCU(vgre::api::CUDAInterceptor::instance().hostGetFlags(pFlags, p));
}

CUresult cuMemHostRegister(void *p, size_t bytesize, unsigned int flags) {
  if (!p || bytesize == 0) return CUDA_ERROR_INVALID_VALUE;
  auto err = vgre::api::CUDAInterceptor::instance().hostRegister(p, bytesize, flags);
  return toCU(err);
}

CUresult cuMemHostRegister_v2(void *p, size_t bytesize, unsigned int flags) {
  return cuMemHostRegister(p, bytesize, flags);
}

CUresult cuMemHostUnregister(void *p) {
  auto err = vgre::api::CUDAInterceptor::instance().hostUnregister(p);
  return toCU(err);
}

CUresult cuMemAllocPitch(CUdeviceptr *dptr, size_t *pPitch, size_t widthInBytes,
                         size_t height, unsigned int elementSizeBytes) {
  if (!dptr || !pPitch) return CUDA_ERROR_INVALID_VALUE;
  (void)elementSizeBytes;
  auto err = vgre::api::CUDAInterceptor::instance().mallocPitch(dptr, pPitch, widthInBytes, height);
  return toCU(err);
}

} // extern "C"

// ── cuMemAllocAsync / cuMemFreeAsync / Memory Pool APIs ───────────────────────
// In VGRE all streams execute serially, so stream-ordered allocation reduces to
// immediate allocation. Pool objects are thin wrappers — all allocations route
// through the central MemoryManager.

namespace {

// A minimal pool descriptor: tracks pool-level release threshold and usage metrics.
struct CUmemoryPool_st {
  uint64_t releaseThreshold = UINT64_MAX;  // bytes; UINT64_MAX = never release
  uint64_t reservedMemCurrent = 0;        // bytes currently reserved by the pool
  uint64_t usedMemCurrent = 0;            // bytes currently in use from the pool
  uint64_t reservedMemHigh = 0;            // high watermark of reserved memory
  uint64_t usedMemHigh = 0;                // high watermark of used memory
};

static CUmemoryPool_st g_defaultPool;
static std::mutex       g_poolMu;
static std::unordered_map<CUdeviceptr, CUmemoryPool_st*> g_ptrToPool;
static std::unordered_map<CUdeviceptr, size_t>           g_ptrToSize;

} // namespace

using CUmemoryPool   = CUmemoryPool_st*;
using CUmemPool_attribute = int;
static constexpr CUmemPool_attribute CU_MEMPOOL_ATTR_RELEASE_THRESHOLD = 0;
static constexpr CUmemPool_attribute CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT = 1;
static constexpr CUmemPool_attribute CU_MEMPOOL_ATTR_USED_MEM_CURRENT = 2;
static constexpr CUmemPool_attribute CU_MEMPOOL_ATTR_RESERVED_MEM_HIGH = 3;
static constexpr CUmemPool_attribute CU_MEMPOOL_ATTR_USED_MEM_HIGH = 4;

struct CUmemPoolProps {
  int  allocType;
  int  handleTypes;
  int  location_type;
  int  location_id;
  unsigned char reserved[64];
};

extern "C" {

CUresult cuMemAllocAsync(CUdeviceptr *dptr, size_t bytesize, CUstream /*hStream*/) {
  if (!dptr) return CUDA_ERROR_INVALID_VALUE;
  auto err = vgre::api::CUDAInterceptor::instance().malloc(dptr, bytesize);
  if (err == vgre::api::cudaSuccess) {
    std::lock_guard<std::mutex> lk(g_poolMu);
    g_ptrToPool[*dptr] = &g_defaultPool;
    g_ptrToSize[*dptr] = bytesize;
    g_defaultPool.usedMemCurrent += bytesize;
    g_defaultPool.reservedMemCurrent += bytesize;
    if (g_defaultPool.usedMemCurrent > g_defaultPool.usedMemHigh) {
      g_defaultPool.usedMemHigh = g_defaultPool.usedMemCurrent;
    }
    if (g_defaultPool.reservedMemCurrent > g_defaultPool.reservedMemHigh) {
      g_defaultPool.reservedMemHigh = g_defaultPool.reservedMemCurrent;
    }
  }
  return toCU(err);
}

CUresult cuMemFreeAsync(CUdeviceptr dptr, CUstream /*hStream*/) {
  size_t allocSize = 0;
  {
    std::lock_guard<std::mutex> lk(g_poolMu);
    auto it = g_ptrToPool.find(dptr);
    if (it != g_ptrToPool.end()) {
      CUmemoryPool_st* pool = it->second;
      auto szIt = g_ptrToSize.find(dptr);
      allocSize = (szIt != g_ptrToSize.end()) ? szIt->second : 0;
      pool->usedMemCurrent     = (pool->usedMemCurrent     > allocSize) ? pool->usedMemCurrent     - allocSize : 0;
      pool->reservedMemCurrent = (pool->reservedMemCurrent > allocSize) ? pool->reservedMemCurrent - allocSize : 0;
      g_ptrToPool.erase(it);
      g_ptrToSize.erase(dptr);
    }
  }
  auto err = vgre::api::CUDAInterceptor::instance().free(dptr);
  return toCU(err);
}

CUresult cuMemPoolCreate(CUmemoryPool *pool, const CUmemPoolProps * /*poolProps*/) {
  VGRE_HOST_ACCESS();
  if (!pool) return CUDA_ERROR_INVALID_VALUE;
  auto* p = new CUmemoryPool_st();
  *pool = p;
  return CUDA_SUCCESS;
}

CUresult cuMemPoolDestroy(CUmemoryPool pool) {
  VGRE_HOST_ACCESS();
  if (pool && pool != &g_defaultPool) delete pool;
  return CUDA_SUCCESS;
}

CUresult cuDeviceGetDefaultMemPool(CUmemoryPool *pool_out, CUdevice /*dev*/) {
  if (!pool_out) return CUDA_ERROR_INVALID_VALUE;
  *pool_out = &g_defaultPool;
  return CUDA_SUCCESS;
}

CUresult cuMemPoolSetAttribute(CUmemoryPool pool, CUmemPool_attribute attr, void *value) {
  VGRE_HOST_ACCESS();
  if (!pool || !value) return CUDA_ERROR_INVALID_VALUE;
  std::lock_guard<std::mutex> lk(g_poolMu);
  switch (attr) {
    case CU_MEMPOOL_ATTR_RELEASE_THRESHOLD:
      pool->releaseThreshold = *reinterpret_cast<const uint64_t*>(value);
      break;
    case CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT:
    case CU_MEMPOOL_ATTR_USED_MEM_CURRENT:
    case CU_MEMPOOL_ATTR_RESERVED_MEM_HIGH:
    case CU_MEMPOOL_ATTR_USED_MEM_HIGH:
      // These are read-only attributes; cannot be set
      return CUDA_ERROR_NOT_SUPPORTED;
    default:
      break;
  }
  return CUDA_SUCCESS;
}

CUresult cuMemPoolGetAttribute(CUmemoryPool pool, CUmemPool_attribute attr, void *value) {
  VGRE_HOST_ACCESS();
  if (!pool || !value) return CUDA_ERROR_INVALID_VALUE;
  std::lock_guard<std::mutex> lk(g_poolMu);
  switch (attr) {
    case CU_MEMPOOL_ATTR_RELEASE_THRESHOLD:
      *reinterpret_cast<uint64_t*>(value) = pool->releaseThreshold;
      break;
    case CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT:
      *reinterpret_cast<uint64_t*>(value) = pool->reservedMemCurrent;
      break;
    case CU_MEMPOOL_ATTR_USED_MEM_CURRENT:
      *reinterpret_cast<uint64_t*>(value) = pool->usedMemCurrent;
      break;
    case CU_MEMPOOL_ATTR_RESERVED_MEM_HIGH:
      *reinterpret_cast<uint64_t*>(value) = pool->reservedMemHigh;
      break;
    case CU_MEMPOOL_ATTR_USED_MEM_HIGH:
      *reinterpret_cast<uint64_t*>(value) = pool->usedMemHigh;
      break;
    default:
      *reinterpret_cast<uint64_t*>(value) = 0;
      break;
  }
  return CUDA_SUCCESS;
}

CUresult cuMemAllocFromPoolAsync(CUdeviceptr *dptr, size_t bytesize,
                                  CUmemoryPool pool, CUstream hStream) {
  if (!dptr) return CUDA_ERROR_INVALID_VALUE;
  if (!pool) pool = &g_defaultPool;
  // Stream-ordered allocation: synchronize with stream before allocating
  if (hStream) {
    auto syncErr = vgre::api::CUDAInterceptor::instance().streamSynchronize(hStream);
    if (syncErr != vgre::api::cudaSuccess) return toCU(syncErr);
  }
  auto err = vgre::api::CUDAInterceptor::instance().malloc(dptr, bytesize);
  if (err == vgre::api::cudaSuccess) {
    std::lock_guard<std::mutex> lk(g_poolMu);
    g_ptrToPool[*dptr] = pool;
    pool->usedMemCurrent += bytesize;
    pool->reservedMemCurrent += bytesize;
    if (pool->usedMemCurrent > pool->usedMemHigh) {
      pool->usedMemHigh = pool->usedMemCurrent;
    }
    if (pool->reservedMemCurrent > pool->reservedMemHigh) {
      pool->reservedMemHigh = pool->reservedMemCurrent;
    }
  }
  return toCU(err);
}

CUresult cuMemPoolTrimTo(CUmemoryPool /*pool*/, size_t /*minBytesToKeep*/) {
  VGRE_HOST_ACCESS();
  // No pool-specific memory to trim; MemoryManager handles its own pool.
  return CUDA_SUCCESS;
}

} // extern "C" (pool section)
