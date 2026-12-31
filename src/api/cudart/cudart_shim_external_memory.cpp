// CUDA runtime API: memory another API or process shares, as buffers and mipmapped arrays,
// and the parameters of external semaphore nodes. The memory is mapped by
// CUDAInterceptor, which the driver API uses as well.

#include "vgre/api/cuda_interceptor.h"

using namespace vgre::api;
using cudaGraphNode_t = uint64_t;
using cudaExternalMemory_t = uint64_t;

// Forward declarations for external semaphore node params (opaque in this file).
struct cudaExternalSemaphoreSignalNodeParams;
struct cudaExternalSemaphoreWaitNodeParams;

struct cudaExternalMemoryHandleDesc {
    int     type;
    union {
        int   fd;
        struct { void *handle; const void *name; } win32;
        const void *nvSciBufObject;
    } handle;
    unsigned long long size;
    unsigned int       flags;
};

struct cudaExternalMemoryBufferDesc {
    unsigned long long offset;
    unsigned long long size;
    unsigned int       flags;
};

struct cudaExternalMemoryMipmappedArrayDesc {
    unsigned long long          offset;
    cudaChannelFormatDesc       formatDesc;
    cudaExtent                  extent;
    unsigned int                flags;
    unsigned int                numLevels;
};

extern "C" cudaError_t cudaImportExternalMemory(cudaExternalMemory_t *extMem, const cudaExternalMemoryHandleDesc *desc) {
    if (!desc) return recordError(cudaErrorInvalidValue);
    return recordError(CUDAInterceptor::instance().importExternalMemory(extMem, desc->type, desc->handle.fd, desc->handle.win32.handle,
                                                            desc->handle.win32.name, desc->size, desc->flags));
}

extern "C" cudaError_t cudaDestroyExternalMemory(cudaExternalMemory_t extMem) {
    return recordError(CUDAInterceptor::instance().destroyExternalMemory(extMem));
}

extern "C" cudaError_t cudaExternalMemoryGetMappedBuffer(void **devPtr, cudaExternalMemory_t extMem,
                                                         const cudaExternalMemoryBufferDesc *desc) {
    if (!desc || desc->flags) return recordError(cudaErrorInvalidValue);
    return recordError(CUDAInterceptor::instance().externalMemoryBuffer(devPtr, extMem, desc->offset, desc->size));
}

extern "C" cudaError_t cudaExternalMemoryGetMappedMipmappedArray(cudaArray_t *mipmap, cudaExternalMemory_t extMem,
                                                                 const cudaExternalMemoryMipmappedArrayDesc *desc) {
    if (!desc) return recordError(cudaErrorInvalidValue);
    return recordError(CUDAInterceptor::instance().externalMemoryArray(mipmap, extMem, desc->offset, desc->formatDesc, desc->extent,
                                                           desc->numLevels, desc->flags));
}

// ── External semaphore node param query ───────────────────────────────────────
// These return the parameters stored in the external-semaphore node state
// that was recorded at cudaGraphAddExternalSemaphoreSignalNode time.
// Those node states are tracked in cuda_external_semaphore.cpp via the
// GraphExtSemNodeState registry; we access it through the public CUDART API.


// Forward declarations of exposed helpers from cudart_shim.cpp
extern "C" cudaError_t vgreGraphExtSemGetSignalNodeParams(
        cudaGraphNode_t node, cudaExternalSemaphoreSignalNodeParams *params_out);
extern "C" cudaError_t vgreGraphExtSemGetWaitNodeParams(
        cudaGraphNode_t node, cudaExternalSemaphoreWaitNodeParams *params_out);

extern "C" cudaError_t cudaExternalSemaphoreGetSignalNodeParams(
        cudaGraphNode_t node,
        cudaExternalSemaphoreSignalNodeParams *params_out) {
    return recordError(vgreGraphExtSemGetSignalNodeParams(node, params_out));
}

extern "C" cudaError_t cudaExternalSemaphoreGetWaitNodeParams(
        cudaGraphNode_t node,
        cudaExternalSemaphoreWaitNodeParams *params_out) {
    return recordError(vgreGraphExtSemGetWaitNodeParams(node, params_out));
}
