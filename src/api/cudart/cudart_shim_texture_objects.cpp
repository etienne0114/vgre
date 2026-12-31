/**
 * VGRE CUDART Shim — Texture & Surface Object APIs
 *
 * P1.20: cudaCreateTextureObject / cudaDestroyTextureObject (existing in
 *         CUDAInterceptor; here we expose the introspection counterparts),
 *         cudaGetTextureObjectResourceDesc / TextureDesc / ResourceViewDesc,
 *         cudaCreateSurfaceObject / cudaDestroySurfaceObject (existing),
 *         cudaGetSurfaceObjectResourceDesc,
 *         cudaGetTextureReference / cudaGetSurfaceReference (legacy),
 *         cudaBindTexture / cudaUnbindTexture / cudaBindTextureToArray /
 *         cudaBindTexture2D / cudaBindSurfaceToArray (legacy).
 *
 * The descriptors a texture or surface object was created with are kept beside it
 * and returned as given by the introspection calls.
 */

#include "vgre/api/cuda_interceptor.h"
#include "vgre/core/texture_manager.h"
#include "vgre/core/runtime_engine.h"
#include "vgre/common/logger.h"

#include <cstddef>
#include <cstring>
#include <mutex>
#include <unordered_map>

using namespace vgre::api;
using cudaResourceDesc   = vgre::api::CUDAInterceptor::cudaResourceDesc;
using cudaTextureDesc    = vgre::api::CUDAInterceptor::cudaTextureDesc;
using cudaTextureObject_t = vgre::api::CUDAInterceptor::cudaTextureObject_t;
using cudaSurfaceObject_t = vgre::api::CUDAInterceptor::cudaSurfaceObject_t;

// A resource view is the runtime API's cudaResourceViewDesc: before CUDA 13 it ended where
// CUDA_RESOURCE_VIEW_DESC has reserved words, so those are neither read nor written.
using ViewDesc = CUDAInterceptor::CUDA_RESOURCE_VIEW_DESC;
constexpr size_t kViewBytes = offsetof(ViewDesc, reserved);

extern "C" cudaError_t cudaCreateTextureObject(cudaTextureObject_t *pTexObject, const cudaResourceDesc *pResDesc,
                                               const cudaTextureDesc *pTexDesc, const void *pResViewDesc) {
    return recordError(CUDAInterceptor::instance().createTextureObject(pTexObject, pResDesc, pTexDesc, pResViewDesc));
}

extern "C" cudaError_t cudaDestroyTextureObject(cudaTextureObject_t texObject) {
    return recordError(CUDAInterceptor::instance().destroyTextureObject(texObject));
}

extern "C" cudaError_t cudaGetTextureObjectResourceDesc(cudaResourceDesc *pResDesc, cudaTextureObject_t texObject) {
    CUDAInterceptor::ObjectDescs d;
    if (!pResDesc || !CUDAInterceptor::instance().textureObjectDescs(texObject, d)) return recordError(cudaErrorInvalidValue);
    *pResDesc = d.res;
    return cudaSuccess;
}

extern "C" cudaError_t cudaGetTextureObjectTextureDesc(cudaTextureDesc *pTexDesc, cudaTextureObject_t texObject) {
    CUDAInterceptor::ObjectDescs d;
    if (!pTexDesc || !CUDAInterceptor::instance().textureObjectDescs(texObject, d)) return recordError(cudaErrorInvalidValue);
    *pTexDesc = d.tex;
    return cudaSuccess;
}

extern "C" cudaError_t cudaGetTextureObjectResourceViewDesc(ViewDesc *pResViewDesc, cudaTextureObject_t texObject) {
    CUDAInterceptor::ObjectDescs d;
    // CUDA: no resource view was given for the object -> cudaErrorInvalidValue
    if (!pResViewDesc || !CUDAInterceptor::instance().textureObjectDescs(texObject, d) || !d.hasView)
        return recordError(cudaErrorInvalidValue);
    std::memcpy(pResViewDesc, &d.view, kViewBytes);
    return cudaSuccess;
}

extern "C" cudaError_t cudaCreateSurfaceObject(cudaSurfaceObject_t *pSurfObject, const cudaResourceDesc *pResDesc) {
    return recordError(CUDAInterceptor::instance().createSurfaceObject(pSurfObject, pResDesc));
}

extern "C" cudaError_t cudaDestroySurfaceObject(cudaSurfaceObject_t surfObject) {
    return recordError(CUDAInterceptor::instance().destroySurfaceObject(surfObject));
}

extern "C" cudaError_t cudaGetSurfaceObjectResourceDesc(cudaResourceDesc *pResDesc, cudaSurfaceObject_t surfObject) {
    CUDAInterceptor::ObjectDescs d;
    if (!pResDesc || !CUDAInterceptor::instance().surfaceObjectDescs(surfObject, d)) return recordError(cudaErrorInvalidValue);
    *pResDesc = d.res;
    return cudaSuccess;
}

// ── Legacy texture reference APIs ─────────────────────────────────────────────
// cudaGetTextureReference / cudaGetSurfaceReference return a pointer to a
// statically-defined texref/surfref structure stored in module metadata.
// VGRE doesn't model static texrefs the same way as hardware, so we return
// an error that is handled gracefully by frameworks falling back to object APIs.

extern "C" cudaError_t cudaGetTextureReference(
        const void **texref, const void *symbol) {
    (void)texref; (void)symbol;
    return recordError(cudaErrorInvalidValue);
}

extern "C" cudaError_t cudaGetSurfaceReference(
        const void **surfref, const void *symbol) {
    (void)surfref; (void)symbol;
    return recordError(cudaErrorInvalidValue);
}

// ── Legacy texture binding ────────────────────────────────────────────────────
// A bound reference holds a texture object over the memory or array, made here.

namespace {

std::mutex g_texBindMu;
std::unordered_map<const void *, cudaTextureObject_t> g_texBindings;   // by texture reference

cudaError_t bindReference(const void *texref, const cudaResourceDesc &res) {
    cudaTextureDesc td{};
    td.addressMode[0] = td.addressMode[1] = td.addressMode[2] = 1;   // clamp; points; elements
    cudaTextureObject_t object = 0;
    if (auto err = CUDAInterceptor::instance().createTextureObject(&object, &res, &td, nullptr)) return err;
    std::lock_guard<std::mutex> lk(g_texBindMu);
    auto &bound = g_texBindings[texref];
    if (bound) CUDAInterceptor::instance().destroyTextureObject(bound);
    bound = object;
    return cudaSuccess;
}

} // namespace

extern "C" cudaError_t cudaBindTexture(size_t *offset, const void *texref, const void *devPtr,
                                       const cudaChannelFormatDesc *desc, size_t size) {
    if (!texref || !devPtr || !desc || size == 0) return recordError(cudaErrorInvalidValue);
    cudaResourceDesc res{};
    res.resType = CUDAInterceptor::cudaResourceTypeLinear;
    res.res.linear = {const_cast<void *>(devPtr), *desc, size};
    if (offset) *offset = 0;
    return recordError(bindReference(texref, res));
}

extern "C" cudaError_t cudaBindTexture2D(size_t *offset, const void *texref, const void *devPtr,
                                         const cudaChannelFormatDesc *desc, size_t width, size_t height, size_t pitch) {
    if (!texref || !devPtr || !desc || width == 0 || height == 0) return recordError(cudaErrorInvalidValue);
    cudaResourceDesc res{};
    res.resType = CUDAInterceptor::cudaResourceTypePitch2D;
    res.res.pitch2D = {const_cast<void *>(devPtr), *desc, width, height, pitch};
    if (offset) *offset = 0;
    return recordError(bindReference(texref, res));
}

extern "C" cudaError_t cudaBindTextureToArray(const void *texref, cudaArray_t array, const cudaChannelFormatDesc *desc) {
    if (!texref || !array || !desc) return recordError(cudaErrorInvalidValue);
    cudaResourceDesc res{};
    res.resType = CUDAInterceptor::cudaResourceTypeArray;
    res.res.array.array = array;
    return recordError(bindReference(texref, res));
}

extern "C" cudaError_t cudaUnbindTexture(const void *texref) {
    if (!texref) return recordError(cudaErrorInvalidValue);
    std::lock_guard<std::mutex> lk(g_texBindMu);
    auto it = g_texBindings.find(texref);
    if (it != g_texBindings.end()) {
        CUDAInterceptor::instance().destroyTextureObject(it->second);
        g_texBindings.erase(it);
    }
    return cudaSuccess;
}

// Surface references (`surface<>` in device code) went with CUDA 12 and no tier parses
// them: kernels use surface objects.
extern "C" cudaError_t cudaBindSurfaceToArray(const void *surfref, cudaArray_t array, const cudaChannelFormatDesc *desc) {
    (void)surfref; (void)array; (void)desc;
    return recordError(cudaErrorNotSupported);
}
