// CUDA runtime API: mipmapped arrays. A handle is a TextureManager id; a level is an array of
// its own over the same memory.

#include "vgre/core/device_residency.h"
#include "vgre/api/cuda_interceptor.h"
#include "vgre/core/texture_manager.h"

using namespace vgre::api;
using vgre::core::TextureManager;
using ArrayInfo = TextureManager::ArrayInfo;
using cudaMipmappedArray_t = cudaArray_t;
using cudaMipmappedArray_const_t = cudaArray_t;

static bool mipmapped(cudaMipmappedArray_t array, ArrayInfo &info) {
    return TextureManager::instance().getCudaArrayInfo(array, info) && info.mipmapped;
}

extern "C" {

cudaError_t cudaMallocMipmappedArray(cudaMipmappedArray_t *mipmappedArray, const cudaChannelFormatDesc *desc,
                                     cudaExtent extent, unsigned int numLevels, unsigned int flags) {
    return recordError(CUDAInterceptor::instance().mallocMipmappedArray(mipmappedArray, desc, extent, numLevels, flags));
}

cudaError_t cudaFreeMipmappedArray(cudaMipmappedArray_t mipmappedArray) {
    ArrayInfo info;
    if (mipmappedArray && !mipmapped(mipmappedArray, info)) return recordError(cudaErrorInvalidResourceHandle);
    return recordError(CUDAInterceptor::instance().freeArray(mipmappedArray));
}

// The array of one level: the same memory; it is not freed.
cudaError_t cudaGetMipmappedArrayLevel(cudaArray_t *levelArray, cudaMipmappedArray_const_t mipmappedArray,
                                       unsigned int level) {
    ArrayInfo info;
    if (!levelArray) return recordError(cudaErrorInvalidValue);
    if (!mipmapped(mipmappedArray, info)) return recordError(cudaErrorInvalidResourceHandle);
    vgre::core::TextureId id = 0;
    if (TextureManager::instance().arrayLevel(mipmappedArray, level, id) != vgre::VGREResult::SUCCESS) return recordError(cudaErrorInvalidValue);
    *levelArray = id;
    return cudaSuccess;
}

// VGRE extension: levels 1 on, each averaged from the one before.
cudaError_t cudaGenerateMipmaps(cudaMipmappedArray_t mipmappedArray) {
    VGRE_HOST_ACCESS();
    return recordError(TextureManager::instance().generateMipmaps(mipmappedArray) == vgre::VGREResult::SUCCESS ? cudaSuccess : cudaErrorInvalidValue);
}

} // extern "C"
