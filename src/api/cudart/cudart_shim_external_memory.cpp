// CUDA runtime API: memory another API or process shares, as buffers and mipmapped arrays.
// It is mapped by CUDAInterceptor, which the driver API uses as well.

#include "vgre/api/cuda_interceptor.h"

using namespace vgre::api;
using cudaExternalMemory_t = uint64_t;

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
