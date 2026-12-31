// CUDA Driver API — cuda driver memory

#include "vgre/core/device_residency.h"
#include "cuda_driver_internal.h"
#include "vgre/common/platform.h"
#include "vgre/core/memory_manager.h"
#include <cstdint>
#include <cstring>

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

CUresult cuMemAlloc_v2(CUdeviceptr *dptr, size_t bytesize) { return cuMemAlloc(dptr, bytesize); }
CUresult cuMemFree_v2(CUdeviceptr dptr) { return cuMemFree(dptr); }
CUresult cuMemAllocPitch_v2(CUdeviceptr *dptr, size_t *pPitch, size_t widthInBytes, size_t height, unsigned int elementSizeBytes) {
  return cuMemAllocPitch(dptr, pPitch, widthInBytes, height, elementSizeBytes);
}
CUresult cuMemAllocHost(void **pp, size_t bytesize) { return cuMemHostAlloc(pp, bytesize, 0); }
CUresult cuMemAllocHost_v2(void **pp, size_t bytesize) { return cuMemHostAlloc(pp, bytesize, 0); }

CUresult cuMemGetInfo(size_t *free, size_t *total) {
  return toCU(vgre::api::CUDAInterceptor::instance().memGetInfo(free, total));
}
CUresult cuMemGetInfo_v2(size_t *free, size_t *total) { return cuMemGetInfo(free, total); }

CUresult cuMemcpyHtoD_v2(CUdeviceptr dst, const void *src, size_t n) { return cuMemcpyHtoD(dst, src, n); }
CUresult cuMemcpyDtoH_v2(void *dst, CUdeviceptr src, size_t n) { return cuMemcpyDtoH(dst, src, n); }
CUresult cuMemcpyDtoD_v2(CUdeviceptr dst, CUdeviceptr src, size_t n) { return cuMemcpyDtoD(dst, src, n); }

// ── What a pointer points into ──────────────────────────────────────────────

using PointerInfo = vgre::api::CUDAInterceptor::PointerInfo;

CUresult cuMemGetAddressRange(CUdeviceptr *pbase, size_t *psize, CUdeviceptr dptr) {
  PointerInfo info;
  if (!vgre::api::CUDAInterceptor::instance().pointerInfo(dptr, info)) return CUDA_ERROR_NOT_FOUND;
  if (pbase) *pbase = info.base;
  if (psize) *psize = info.size;
  return CUDA_SUCCESS;
}
CUresult cuMemGetAddressRange_v2(CUdeviceptr *pbase, size_t *psize, CUdeviceptr dptr) {
  return cuMemGetAddressRange(pbase, psize, dptr);
}

} // extern "C"

namespace {
enum : int {   // CUpointer_attribute
  kContext = 1, kMemoryType, kDevicePointer, kHostPointer, kP2PTokens, kSyncMemops, kBufferId, kIsManaged, kDeviceOrdinal,
  kIsIpcCapable, kRangeStart, kRangeSize, kMapped, kAllowedHandleTypes, kIsRdmaCapable, kAccessFlags, kMempool,
  kMappingSize, kMappingBase, kMemoryBlockId, kIsHwDecompressCapable
};

template <typename T> void put(void *data, T value) { std::memcpy(data, &value, sizeof(value)); }

// `info` is null for a pointer CUDA does not know: the attributes are 0 then, or an error if there
// is no such value.
CUresult pointerAttribute(void *data, int attribute, void *ptr, const PointerInfo *info) {
  const bool host = info && (info->host || info->managed);
  const auto number = [&](bool yes) { put(data, static_cast<int>(info && yes)); return CUDA_SUCCESS; };
  switch (attribute) {
  case kContext:       put(data, info ? info->context : nullptr); break;
  case kMemoryType:    put(data, !info ? 0u : info->host ? unsigned{CU_MEMORYTYPE_HOST} : unsigned{CU_MEMORYTYPE_DEVICE}); break;
  case kDevicePointer: put(data, info ? ptr : nullptr); break;
  case kHostPointer:   // a program must not touch cuMemAlloc's memory on the host
    put(data, host ? ptr : nullptr);
    return !info || host ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
  case kP2PTokens:     return CUDA_ERROR_NOT_SUPPORTED;   // for a Linux driver of NVIDIA's
  case kBufferId:      put(data, info ? static_cast<unsigned long long>(info->serial) : 0ull); break;
  case kMemoryBlockId:   // of the physical memory
    put(data, !info ? 0ull : static_cast<unsigned long long>(info->mapping ? info->mapping->physical : info->serial));
    break;
  case kDeviceOrdinal: put(data, info ? info->device : -2); break;
  case kRangeStart:
  case kMappingBase:   put(data, info ? info->base : nullptr); break;
  case kRangeSize:
  case kMappingSize:   put(data, info ? info->size : size_t{0}); break;
  case kMempool:       put(data, info ? info->pool : nullptr); break;
  case kAllowedHandleTypes:
    put(data, info && info->pool ? static_cast<unsigned long long>(info->pool->props.handleTypes)
              : info && info->mapping ? static_cast<unsigned long long>(info->mapping->handleTypes) : 0ull);
    break;
  case kAccessFlags:   put(data, !info ? 0u : info->mapping ? info->mapping->access : 3u); break;  // 1: read, 3: and write
  case kSyncMemops:    return number(true);               // synchronous copies always are
  case kIsManaged:     return number(info && info->managed);
  case kMapped:        return number(true);
  case kIsRdmaCapable:
  case kIsHwDecompressCapable: return number(false);
  case kIsIpcCapable:
#if defined(_WIN32)
    return number(false);
#else
    return number(info && !info->host && !info->managed && !info->imported && !info->pool && !info->mapping);
#endif
  default: return CUDA_ERROR_INVALID_VALUE;
  }
  return CUDA_SUCCESS;
}
} // namespace

extern "C" {

CUresult cuPointerGetAttribute(void *data, int attribute, CUdeviceptr ptr) {
  if (!data) return CUDA_ERROR_INVALID_VALUE;
  PointerInfo info;
  if (!vgre::api::CUDAInterceptor::instance().pointerInfo(ptr, info)) {
    if (attribute != kMapped) return CUDA_ERROR_INVALID_VALUE;
    return pointerAttribute(data, attribute, ptr, nullptr);
  }
  return pointerAttribute(data, attribute, ptr, &info);
}

CUresult cuPointerGetAttributes(unsigned int numAttributes, int *attributes, void **data, CUdeviceptr ptr) {
  if (!attributes || !data) return CUDA_ERROR_INVALID_VALUE;
  PointerInfo info;
  const bool known = vgre::api::CUDAInterceptor::instance().pointerInfo(ptr, info);
  for (unsigned int i = 0; i < numAttributes; ++i) {
    if (!data[i]) return CUDA_ERROR_INVALID_VALUE;
    // no host address is a value here, not an error
    const auto err = pointerAttribute(data[i], attributes[i], ptr, known ? &info : nullptr);
    if (err && attributes[i] != kHostPointer) return err;
  }
  return CUDA_SUCCESS;
}

CUresult cuPointerSetAttribute(const void *value, int attribute, CUdeviceptr ptr) {
  VGRE_HOST_ACCESS();
  PointerInfo info;
  if (!value || attribute != kSyncMemops || !vgre::api::CUDAInterceptor::instance().pointerInfo(ptr, info))
    return CUDA_ERROR_INVALID_VALUE;
  return CUDA_SUCCESS;   // synchronous copies always are
}

// ── Memory of other processes (cuda_ipc_memory.cpp) ─────────────────────────

struct CUipcHandle { char reserved[64]; };
int cudaIpcGetMemHandle(CUipcHandle *handle, void *devPtr);
int cudaIpcOpenMemHandle(void **devPtr, CUipcHandle handle, unsigned int flags);
int cudaIpcCloseMemHandle(void *devPtr);
int cudaIpcGetEventHandle(CUipcHandle *handle, CUevent event);
int cudaIpcOpenEventHandle(CUevent *event, CUipcHandle handle);

CUresult cuIpcGetMemHandle(CUipcHandle *pHandle, CUdeviceptr dptr) {
  VGRE_HOST_ACCESS();
  return toCU(cudaIpcGetMemHandle(pHandle, dptr));
}
CUresult cuIpcOpenMemHandle(CUdeviceptr *pdptr, CUipcHandle handle, unsigned int Flags) {
  VGRE_HOST_ACCESS();
  return toCU(cudaIpcOpenMemHandle(pdptr, handle, Flags));
}
CUresult cuIpcOpenMemHandle_v2(CUdeviceptr *pdptr, CUipcHandle handle, unsigned int Flags) {
  VGRE_HOST_ACCESS();
  return cuIpcOpenMemHandle(pdptr, handle, Flags);
}
CUresult cuIpcCloseMemHandle(CUdeviceptr dptr) {
  VGRE_HOST_ACCESS();
  return toCU(cudaIpcCloseMemHandle(dptr));
}
CUresult cuIpcGetEventHandle(CUipcHandle *pHandle, CUevent event) {
  VGRE_HOST_ACCESS();
  return toCU(cudaIpcGetEventHandle(pHandle, event));
}
CUresult cuIpcOpenEventHandle(CUevent *phEvent, CUipcHandle handle) {
  VGRE_HOST_ACCESS();
  return toCU(cudaIpcOpenEventHandle(phEvent, handle));
}

// ── Memory pools (cuda_interceptor_pools.cpp) ───────────────────────────────

using CUmemoryPool = vgre::api::cudaMemPool_t;
using CUmemPoolProps = vgre::api::cudaMemPoolProps;
using CUmemLocation = vgre::api::cudaMemLocation;
using CUmemAccessDesc = vgre::api::cudaMemAccessDesc;
using CUmemPoolPtrExportData = vgre::api::cudaMemPoolPtrExportData;

static vgre::api::CUDAInterceptor &pools() { return vgre::api::CUDAInterceptor::instance(); }

CUresult cuMemAllocAsync(CUdeviceptr *dptr, size_t bytesize, CUstream hStream) {
  return toCU(pools().mallocAsync(dptr, bytesize, nullptr, hStream));
}
CUresult cuMemAllocFromPoolAsync(CUdeviceptr *dptr, size_t bytesize, CUmemoryPool pool, CUstream hStream) {
  return pool ? toCU(pools().mallocAsync(dptr, bytesize, pool, hStream)) : CUDA_ERROR_INVALID_VALUE;
}
CUresult cuMemFreeAsync(CUdeviceptr dptr, CUstream hStream) { return toCU(pools().freeAsync(dptr, hStream)); }

CUresult cuMemPoolCreate(CUmemoryPool *pool, const CUmemPoolProps *poolProps) {
  return toCU(pools().memPoolCreate(pool, poolProps));
}
CUresult cuMemPoolDestroy(CUmemoryPool pool) {
  return toCU(pools().memPoolDestroy(pool));
}
CUresult cuDeviceGetDefaultMemPool(CUmemoryPool *pool_out, CUdevice dev) {
  return toCU(pools().deviceGetDefaultMemPool(pool_out, dev));
}
CUresult cuDeviceGetMemPool(CUmemoryPool *pool, CUdevice dev) { return toCU(pools().deviceGetMemPool(pool, dev)); }
CUresult cuDeviceSetMemPool(CUdevice dev, CUmemoryPool pool) { return toCU(pools().deviceSetMemPool(dev, pool)); }

int cudaMemGetDefaultMemPool(CUmemoryPool *pool, CUmemLocation *location, int type);
int cudaMemGetMemPool(CUmemoryPool *pool, CUmemLocation *location, int type);
int cudaMemSetMemPool(CUmemLocation *location, int type, CUmemoryPool pool);
CUresult cuMemGetDefaultMemPool(CUmemoryPool *pool_out, CUmemLocation *location, int type) {
  return toCU(cudaMemGetDefaultMemPool(pool_out, location, type));
}
CUresult cuMemGetMemPool(CUmemoryPool *pool, CUmemLocation *location, int type) {
  return toCU(cudaMemGetMemPool(pool, location, type));
}
CUresult cuMemSetMemPool(CUmemLocation *location, int type, CUmemoryPool pool) {
  return toCU(cudaMemSetMemPool(location, type, pool));
}

CUresult cuMemPoolSetAttribute(CUmemoryPool pool, int attr, void *value) {
  return toCU(pools().memPoolSetAttribute(pool, attr, value));
}
CUresult cuMemPoolGetAttribute(CUmemoryPool pool, int attr, void *value) {
  return toCU(pools().memPoolGetAttribute(pool, attr, value));
}
CUresult cuMemPoolTrimTo(CUmemoryPool pool, size_t minBytesToKeep) {
  return toCU(pools().memPoolTrimTo(pool, minBytesToKeep));
}
CUresult cuMemPoolSetAccess(CUmemoryPool pool, const CUmemAccessDesc *map, size_t count) {
  return toCU(pools().memPoolSetAccess(pool, map, count));
}
CUresult cuMemPoolGetAccess(int *flags, CUmemoryPool memPool, CUmemLocation *location) {
  return toCU(pools().memPoolGetAccess(flags, memPool, location));
}
CUresult cuMemPoolExportToShareableHandle(void *handle_out, CUmemoryPool pool, int handleType, unsigned long long flags) {
  return flags ? CUDA_ERROR_INVALID_VALUE : toCU(pools().memPoolExport(handle_out, pool, handleType, 0));
}
CUresult cuMemPoolImportFromShareableHandle(CUmemoryPool *pool_out, void *handle, int handleType, unsigned long long flags) {
  return flags ? CUDA_ERROR_INVALID_VALUE : toCU(pools().memPoolImport(pool_out, handle, handleType, 0));
}
CUresult cuMemPoolExportPointer(CUmemPoolPtrExportData *shareData_out, CUdeviceptr ptr) {
  return toCU(pools().memPoolExportPointer(shareData_out, ptr));
}
CUresult cuMemPoolImportPointer(CUdeviceptr *ptr_out, CUmemoryPool pool, CUmemPoolPtrExportData *shareData) {
  return toCU(pools().memPoolImportPointer(ptr_out, pool, shareData));
}

} // extern "C"
