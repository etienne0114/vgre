// CUDA runtime API: arrays (mipmapped ones are in cudart_mipmap.cpp), channel descriptions, and the 2-D, 3-D and
// array copies. The handles are TextureManager ids; the work is CUDAInterceptor's.

#include "vgre/core/device_residency.h"
#include "vgre/api/cuda_interceptor.h"
#include "vgre/core/memory_manager.h"
#include "vgre/core/runtime_engine.h"
#include "vgre/core/texture_manager.h"
#include <cstring>

using namespace vgre::api;
using cudaArray_const_t = cudaArray_t;
using cudaMipmappedArray_t = cudaArray_t;
using CopySide = CUDAInterceptor::CopySide;
using ArrayInfo = vgre::core::TextureManager::ArrayInfo;

namespace {

vgre::core::TextureManager &arrays() { return vgre::core::TextureManager::instance(); }

bool arrayInfo(cudaArray_t array, bool mipmapped, ArrayInfo &info) {
    return array && arrays().getCudaArrayInfo(array, info) && info.mipmapped == mipmapped;
}

CopySide pointer(const void *p, size_t pitch = 0) {
    CopySide s;
    s.ptr = const_cast<void *>(p);
    s.pitch = pitch;
    return s;
}
CopySide rows(cudaArray_t array, size_t x, size_t y) {
    CopySide s;
    s.array = array;
    s.x = x;
    s.y = y;
    return s;
}
CopySide run(cudaArray_t array, size_t x, size_t y) {
    CopySide s = rows(array, x, y);
    s.run = true;
    return s;
}

}  // namespace

extern "C" {

// ── Allocation ───────────────────────────────────────────────────────────────

cudaError_t cudaMallocArray(cudaArray_t *array, const cudaChannelFormatDesc *desc, size_t width, size_t height,
                            unsigned int flags) {
    return recordError(CUDAInterceptor::instance().mallocArray(array, desc, width, height, flags));
}

cudaError_t cudaMalloc3DArray(cudaArray_t *array, const cudaChannelFormatDesc *desc, cudaExtent extent,
                              unsigned int flags) {
    return recordError(CUDAInterceptor::instance().malloc3DArray(array, desc, extent, flags));
}

cudaError_t cudaFreeArray(cudaArray_t array) {
    ArrayInfo info;
    if (array && !arrayInfo(array, false, info)) return recordError(cudaErrorInvalidResourceHandle);
    return recordError(CUDAInterceptor::instance().freeArray(array));
}

// cudaArrayDestroy is the legacy CUDA 1.x alias for cudaFreeArray.
cudaError_t cudaArrayDestroy(cudaArray_t array) { return recordError(cudaFreeArray(array)); }

// ── cudaMalloc3D ─────────────────────────────────────────────────────────────

cudaError_t cudaMalloc3D(struct cudaPitchedPtr *pitchedDevPtr,
                          struct cudaExtent     extent) {
    if (!pitchedDevPtr || extent.width == 0 || extent.height == 0 || extent.depth == 0)
        return recordError(cudaErrorInvalidValue);

    // Pitch must be a multiple of 512 bytes for alignment compatibility.
    // Round the width (in bytes) up to the next 512-byte boundary.
    const size_t kPitchAlign = 512;
    size_t pitch = (extent.width + kPitchAlign - 1) & ~(kPitchAlign - 1);
    size_t totalBytes = pitch * extent.height * extent.depth;

    void *ptr = nullptr;
    cudaError_t err = CUDAInterceptor::instance().malloc(&ptr, totalBytes);
    if (err != cudaSuccess) return recordError(err);

    pitchedDevPtr->ptr   = ptr;
    pitchedDevPtr->pitch = pitch;
    pitchedDevPtr->xsize = extent.width;
    pitchedDevPtr->ysize = extent.height;
    return cudaSuccess;
}

// ── What an array is ─────────────────────────────────────────────────────────

cudaError_t cudaArrayGetInfo(cudaChannelFormatDesc *desc, cudaExtent *extent, unsigned int *flags, cudaArray_t array) {
    ArrayInfo info;
    if (!arrayInfo(array, false, info)) return recordError(cudaErrorInvalidResourceHandle);
    if (desc) *desc = CUDAInterceptor::channelDesc(info);
    if (extent) *extent = {info.width, info.height, info.layers ? info.layers : info.depth};
    if (flags) *flags = info.flags;
    return cudaSuccess;
}

cudaError_t cudaGetChannelDesc(cudaChannelFormatDesc *desc, cudaArray_const_t array) {
    if (!desc) return recordError(cudaErrorInvalidValue);
    return recordError(cudaArrayGetInfo(desc, nullptr, nullptr, array));
}

cudaChannelFormatDesc cudaCreateChannelDesc(int x, int y, int z, int w, int f) { return {x, y, z, w, f}; }

// One plane of a planar (video) format; the formats supported have none.
cudaError_t cudaArrayGetPlane(cudaArray_t *pPlaneArray, cudaArray_t hArray, unsigned int planeIdx) {
    ArrayInfo info;
    (void)planeIdx;
    if (!pPlaneArray) return recordError(cudaErrorInvalidValue);
    return recordError(arrayInfo(hArray, false, info) ? cudaErrorInvalidValue : cudaErrorInvalidResourceHandle);
}

struct cudaArrayMemoryRequirements {
    size_t       size;
    size_t       alignment;
    unsigned int reserved[4];
};

static cudaError_t memoryRequirements(cudaArrayMemoryRequirements *out, cudaArray_t array, bool mipmapped, int device) {
    ArrayInfo info;
    if (!out || device < 0 || device >= vgre::core::RuntimeEngine::instance().getDeviceCount()) return cudaErrorInvalidValue;
    if (!arrayInfo(array, mipmapped, info)) return cudaErrorInvalidResourceHandle;
    // memory is only given to an array later if it was created for that
    if (!(info.flags & cudaArrayDeferredMapping)) return cudaErrorInvalidValue;
    *out = {info.bytes, 65536, {0, 0, 0, 0}};
    return cudaSuccess;
}

cudaError_t cudaArrayGetMemoryRequirements(cudaArrayMemoryRequirements *memoryRequirements, cudaArray_t array, int device) {
    return recordError(::memoryRequirements(memoryRequirements, array, false, device));
}
cudaError_t cudaMipmappedArrayGetMemoryRequirements(cudaArrayMemoryRequirements *memoryRequirements,
                                                    cudaMipmappedArray_t mipmap, int device) {
    return recordError(::memoryRequirements(memoryRequirements, mipmap, true, device));
}

// Sparse arrays are refused when they are created, so no array has these.
struct cudaArraySparseProperties;
cudaError_t cudaArrayGetSparseProperties(cudaArraySparseProperties *sparseProperties, cudaArray_t array) {
    ArrayInfo info;
    if (!sparseProperties) return recordError(cudaErrorInvalidValue);
    return recordError(arrayInfo(array, false, info) ? cudaErrorInvalidValue : cudaErrorInvalidResourceHandle);
}
cudaError_t cudaMipmappedArrayGetSparseProperties(cudaArraySparseProperties *sparseProperties, cudaMipmappedArray_t mipmap) {
    ArrayInfo info;
    if (!sparseProperties) return recordError(cudaErrorInvalidValue);
    return recordError(arrayInfo(mipmap, true, info) ? cudaErrorInvalidValue : cudaErrorInvalidResourceHandle);
}

// ── Page-locked memory ───────────────────────────────────────────────────────

cudaError_t cudaHostGetDevicePointer(void **pDevice, void *pHost, unsigned int flags) {
  if (flags) return recordError(cudaErrorInvalidValue);
  return recordError(CUDAInterceptor::instance().hostGetDevicePointer(pDevice, pHost));
}

cudaError_t cudaHostGetFlags(unsigned int *pFlags, void *pHost) {
  return recordError(CUDAInterceptor::instance().hostGetFlags(pFlags, pHost));
}

// ── 3-D copies ───────────────────────────────────────────────────────────────

cudaError_t cudaMemcpy3D(const cudaMemcpy3DParms *p) { return recordError(CUDAInterceptor::instance().memcpy3D(p)); }

cudaError_t cudaMemcpy3DAsync(const cudaMemcpy3DParms *p, cudaStream_t stream) {
    return recordError(CUDAInterceptor::instance().memcpy3DAsync(p, stream));
}

struct cudaMemcpy3DPeerParms {
    cudaArray_t srcArray;
    cudaPos srcPos;
    cudaPitchedPtr srcPtr;
    int srcDevice;
    cudaArray_t dstArray;
    cudaPos dstPos;
    cudaPitchedPtr dstPtr;
    int dstDevice;
    cudaExtent extent;
};

// Every device's memory is in one address space: the devices only have to exist.
static cudaError_t peerParms(const cudaMemcpy3DPeerParms *p, cudaMemcpy3DParms &out) {
    if (!p) return cudaErrorInvalidValue;
    const int devices = vgre::core::RuntimeEngine::instance().getDeviceCount();
    if (p->srcDevice < 0 || p->srcDevice >= devices || p->dstDevice < 0 || p->dstDevice >= devices)
        return cudaErrorInvalidDevice;
    out = {p->srcArray, p->srcPos, p->srcPtr, p->dstArray, p->dstPos, p->dstPtr, p->extent, cudaMemcpyDeviceToDevice};
    return cudaSuccess;
}
cudaError_t cudaMemcpy3DPeer(const cudaMemcpy3DPeerParms *p) {
    cudaMemcpy3DParms q;
    if (auto err = peerParms(p, q)) return recordError(err);
    return recordError(cudaMemcpy3D(&q));
}
cudaError_t cudaMemcpy3DPeerAsync(const cudaMemcpy3DPeerParms *p, cudaStream_t stream) {
    cudaMemcpy3DParms q;
    if (auto err = peerParms(p, q)) return recordError(err);
    return recordError(cudaMemcpy3DAsync(&q, stream));
}

// ── Array copies ─────────────────────────────────────────────────────────────
// Offsets and widths are in bytes.

cudaError_t cudaMemcpyToArray(cudaArray_t dst, size_t wOffset, size_t hOffset, const void *src, size_t count, int kind) {
    return recordError(CUDAInterceptor::instance().copySides(run(dst, wOffset, hOffset), pointer(src), count, 1,
                                                 static_cast<cudaMemcpyKind_t>(kind)));
}
cudaError_t cudaMemcpyToArrayAsync(cudaArray_t dst, size_t wOffset, size_t hOffset, const void *src, size_t count,
                                   int kind, cudaStream_t stream) {
    return recordError(CUDAInterceptor::instance().copySides(run(dst, wOffset, hOffset), pointer(src), count, 1,
                                                 static_cast<cudaMemcpyKind_t>(kind), &stream));
}
cudaError_t cudaMemcpyFromArray(void *dst, cudaArray_const_t src, size_t wOffset, size_t hOffset, size_t count, int kind) {
    return recordError(CUDAInterceptor::instance().copySides(pointer(dst), run(src, wOffset, hOffset), count, 1,
                                                 static_cast<cudaMemcpyKind_t>(kind)));
}
cudaError_t cudaMemcpyFromArrayAsync(void *dst, cudaArray_const_t src, size_t wOffset, size_t hOffset, size_t count,
                                     int kind, cudaStream_t stream) {
    return recordError(CUDAInterceptor::instance().copySides(pointer(dst), run(src, wOffset, hOffset), count, 1,
                                                 static_cast<cudaMemcpyKind_t>(kind), &stream));
}
cudaError_t cudaMemcpyArrayToArray(cudaArray_t dst, size_t wOffsetDst, size_t hOffsetDst, cudaArray_const_t src,
                                   size_t wOffsetSrc, size_t hOffsetSrc, size_t count, int kind) {
    return recordError(CUDAInterceptor::instance().copySides(run(dst, wOffsetDst, hOffsetDst), run(src, wOffsetSrc, hOffsetSrc),
                                                 count, 1, static_cast<cudaMemcpyKind_t>(kind)));
}

cudaError_t cudaMemcpy2DToArray(cudaArray_t dst, size_t wOffset, size_t hOffset, const void *src, size_t spitch,
                                size_t width, size_t height, int kind) {
    return recordError(CUDAInterceptor::instance().copySides(rows(dst, wOffset, hOffset), pointer(src, spitch), width, height,
                                                 static_cast<cudaMemcpyKind_t>(kind)));
}
cudaError_t cudaMemcpy2DToArrayAsync(cudaArray_t dst, size_t wOffset, size_t hOffset, const void *src, size_t spitch,
                                     size_t width, size_t height, int kind, cudaStream_t stream) {
    return recordError(CUDAInterceptor::instance().copySides(rows(dst, wOffset, hOffset), pointer(src, spitch), width, height,
                                                 static_cast<cudaMemcpyKind_t>(kind), &stream));
}
cudaError_t cudaMemcpy2DFromArray(void *dst, size_t dpitch, cudaArray_const_t src, size_t wOffset, size_t hOffset,
                                  size_t width, size_t height, int kind) {
    return recordError(CUDAInterceptor::instance().copySides(pointer(dst, dpitch), rows(src, wOffset, hOffset), width, height,
                                                 static_cast<cudaMemcpyKind_t>(kind)));
}
cudaError_t cudaMemcpy2DFromArrayAsync(void *dst, size_t dpitch, cudaArray_const_t src, size_t wOffset, size_t hOffset,
                                       size_t width, size_t height, int kind, cudaStream_t stream) {
    return recordError(CUDAInterceptor::instance().copySides(pointer(dst, dpitch), rows(src, wOffset, hOffset), width, height,
                                                 static_cast<cudaMemcpyKind_t>(kind), &stream));
}
cudaError_t cudaMemcpy2DArrayToArray(cudaArray_t dst, size_t wOffsetDst, size_t hOffsetDst, cudaArray_const_t src,
                                     size_t wOffsetSrc, size_t hOffsetSrc, size_t width, size_t height, int kind) {
    return recordError(CUDAInterceptor::instance().copySides(rows(dst, wOffsetDst, hOffsetDst), rows(src, wOffsetSrc, hOffsetSrc),
                                                 width, height, static_cast<cudaMemcpyKind_t>(kind)));
}

} // extern "C"
