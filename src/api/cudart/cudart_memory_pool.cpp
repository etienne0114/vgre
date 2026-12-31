// cudaMallocAsync, cudaFreeAsync and the cudaMemPool calls (cuda_interceptor_pools.cpp has the pools).

#include "vgre/api/cuda_interceptor.h"

using namespace vgre::api;

static CUDAInterceptor &api() { return CUDAInterceptor::instance(); }

extern "C" {

cudaError_t cudaMallocAsync(void **devPtr, size_t size, cudaStream_t stream) {
  return recordError(api().mallocAsync(devPtr, size, nullptr, stream));
}

cudaError_t cudaMallocFromPoolAsync(void **ptr, size_t size, cudaMemPool_t memPool, cudaStream_t stream) {
  return recordError(memPool ? api().mallocAsync(ptr, size, memPool, stream) : cudaErrorInvalidValue);
}

cudaError_t cudaFreeAsync(void *devPtr, cudaStream_t stream) { return recordError(api().freeAsync(devPtr, stream)); }

cudaError_t cudaDeviceGetDefaultMemPool(cudaMemPool_t *memPool, int device) {
  return recordError(api().deviceGetDefaultMemPool(memPool, device));
}

cudaError_t cudaDeviceGetMemPool(cudaMemPool_t *memPool, int device) { return recordError(api().deviceGetMemPool(memPool, device)); }

cudaError_t cudaDeviceSetMemPool(int device, cudaMemPool_t memPool) { return recordError(api().deviceSetMemPool(device, memPool)); }

// The pools of a location rather than a device: only devices have them here.
cudaError_t cudaMemGetDefaultMemPool(cudaMemPool_t *memPool, cudaMemLocation *location, int type) {
  if (!location || type != 1) return recordError(cudaErrorInvalidValue);
  return recordError(location->type == 1 ? api().deviceGetDefaultMemPool(memPool, location->id) : cudaErrorNotSupported);
}

cudaError_t cudaMemGetMemPool(cudaMemPool_t *memPool, cudaMemLocation *location, int type) {
  if (!location || type != 1) return recordError(cudaErrorInvalidValue);
  return recordError(location->type == 1 ? api().deviceGetMemPool(memPool, location->id) : cudaErrorNotSupported);
}

cudaError_t cudaMemSetMemPool(cudaMemLocation *location, int type, cudaMemPool_t memPool) {
  if (!location || type != 1) return recordError(cudaErrorInvalidValue);
  return recordError(location->type == 1 ? api().deviceSetMemPool(location->id, memPool) : cudaErrorNotSupported);
}

cudaError_t cudaMemPoolCreate(cudaMemPool_t *memPool, const cudaMemPoolProps *poolProps) {
  return recordError(api().memPoolCreate(memPool, poolProps));
}

cudaError_t cudaMemPoolDestroy(cudaMemPool_t memPool) { return recordError(api().memPoolDestroy(memPool)); }

cudaError_t cudaMemPoolTrimTo(cudaMemPool_t memPool, size_t minBytesToKeep) {
  return recordError(api().memPoolTrimTo(memPool, minBytesToKeep));
}

cudaError_t cudaMemPoolSetAttribute(cudaMemPool_t memPool, cudaMemPoolAttr attr, void *value) {
  return recordError(api().memPoolSetAttribute(memPool, attr, value));
}

cudaError_t cudaMemPoolGetAttribute(cudaMemPool_t memPool, cudaMemPoolAttr attr, void *value) {
  return recordError(api().memPoolGetAttribute(memPool, attr, value));
}

cudaError_t cudaMemPoolSetAccess(cudaMemPool_t memPool, const cudaMemAccessDesc *descList, size_t count) {
  return recordError(api().memPoolSetAccess(memPool, descList, count));
}

cudaError_t cudaMemPoolGetAccess(int *flags, cudaMemPool_t memPool, cudaMemLocation *location) {
  return recordError(api().memPoolGetAccess(flags, memPool, location));
}

cudaError_t cudaMemPoolExportToShareableHandle(void *shareableHandle, cudaMemPool_t memPool, int handleType,
                                               unsigned int flags) {
  return recordError(api().memPoolExport(shareableHandle, memPool, handleType, flags));
}

cudaError_t cudaMemPoolImportFromShareableHandle(cudaMemPool_t *memPool, void *shareableHandle, int handleType,
                                                 unsigned int flags) {
  return recordError(api().memPoolImport(memPool, shareableHandle, handleType, flags));
}

cudaError_t cudaMemPoolExportPointer(cudaMemPoolPtrExportData *exportData, void *ptr) {
  return recordError(api().memPoolExportPointer(exportData, ptr));
}

cudaError_t cudaMemPoolImportPointer(void **ptr, cudaMemPool_t memPool, cudaMemPoolPtrExportData *exportData) {
  return recordError(api().memPoolImportPointer(ptr, memPool, exportData));
}

} // extern "C"
