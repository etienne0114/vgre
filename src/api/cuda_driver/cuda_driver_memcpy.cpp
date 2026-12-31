// CUDA Driver API — memcpy variants (1D/2D/3D, sync/async, peer)

#include "vgre/core/device_residency.h"
#include "cuda_driver_internal.h"

extern "C" {

// ── 1D Async copies ─────────────────────────────────────────────────────────

CUresult cuMemcpyAsync(CUdeviceptr dst, CUdeviceptr src, size_t ByteCount,
                       CUstream hStream) {
  VGRE_HOST_ACCESS();
  auto err = vgre::api::CUDAInterceptor::instance().memcpyAsync(
      reinterpret_cast<void*>(dst), reinterpret_cast<void*>(src), ByteCount,
      vgre::api::cudaMemcpyDefault, hStream);
  return toCU(err);
}

CUresult cuMemcpyHtoDAsync(CUdeviceptr dstDevice, const void *srcHost,
                           size_t ByteCount, CUstream hStream) {
  auto err = vgre::api::CUDAInterceptor::instance().memcpyAsync(
      reinterpret_cast<void*>(dstDevice), srcHost, ByteCount,
      vgre::api::cudaMemcpyHostToDevice, hStream);
  return toCU(err);
}

CUresult cuMemcpyDtoHAsync(void *dstHost, CUdeviceptr srcDevice,
                           size_t ByteCount, CUstream hStream) {
  auto err = vgre::api::CUDAInterceptor::instance().memcpyAsync(
      dstHost, reinterpret_cast<void*>(srcDevice), ByteCount,
      vgre::api::cudaMemcpyDeviceToHost, hStream);
  return toCU(err);
}

CUresult cuMemcpyDtoDAsync(CUdeviceptr dstDevice, CUdeviceptr srcDevice,
                           size_t ByteCount, CUstream hStream) {
  auto err = vgre::api::CUDAInterceptor::instance().memcpyAsync(
      reinterpret_cast<void*>(dstDevice), reinterpret_cast<void*>(srcDevice),
      ByteCount, vgre::api::cudaMemcpyDeviceToDevice, hStream);
  return toCU(err);
}

CUresult cuMemcpyHtoDAsync_v2(CUdeviceptr dst, const void *src, size_t n, CUstream s) { return cuMemcpyHtoDAsync(dst, src, n, s); }
CUresult cuMemcpyDtoHAsync_v2(void *dst, CUdeviceptr src, size_t n, CUstream s) { return cuMemcpyDtoHAsync(dst, src, n, s); }
CUresult cuMemcpyDtoDAsync_v2(CUdeviceptr dst, CUdeviceptr src, size_t n, CUstream s) { return cuMemcpyDtoDAsync(dst, src, n, s); }

CUresult cuMemcpy(CUdeviceptr dst, CUdeviceptr src, size_t ByteCount) {
  VGRE_HOST_ACCESS();
  return toCU(vgre::api::CUDAInterceptor::instance().memcpy(dst, src, ByteCount, vgre::api::cudaMemcpyDefault));
}

// ── Peer copies ──────────────────────────────────────────────────────────────

CUresult cuMemcpyPeer(CUdeviceptr dstDevice, CUcontext dstContext, CUdeviceptr srcDevice, CUcontext srcContext, size_t ByteCount) {
  VGRE_HOST_ACCESS();
  auto &api = vgre::api::CUDAInterceptor::instance();
  if (!api.isContext(dstContext) || !api.isContext(srcContext)) return CUDA_ERROR_INVALID_CONTEXT;
  return toCU(api.memcpyPeer(dstDevice, dstContext->device, srcDevice, srcContext->device, ByteCount));
}

CUresult cuMemcpyPeerAsync(CUdeviceptr dstDevice, CUcontext dstContext, CUdeviceptr srcDevice, CUcontext srcContext,
                           size_t ByteCount, CUstream hStream) {
  VGRE_HOST_ACCESS();
  auto &api = vgre::api::CUDAInterceptor::instance();
  if (!api.isContext(dstContext) || !api.isContext(srcContext)) return CUDA_ERROR_INVALID_CONTEXT;
  return toCU(api.memcpyPeerAsync(dstDevice, dstContext->device, srcDevice, srcContext->device, ByteCount, hStream));
}

// ── 2D and 3D copies ─────────────────────────────────────────────────────────

struct CUDA_MEMCPY2D {
  size_t srcXInBytes, srcY;
  CUmemorytype srcMemoryType;
  const void *srcHost;
  CUdeviceptr srcDevice;
  CUarray srcArray;
  size_t srcPitch;
  size_t dstXInBytes, dstY;
  CUmemorytype dstMemoryType;
  void *dstHost;
  CUdeviceptr dstDevice;
  CUarray dstArray;
  size_t dstPitch;
  size_t WidthInBytes;
  size_t Height;
};

struct CUDA_MEMCPY3D {
  size_t srcXInBytes, srcY, srcZ;
  size_t srcLOD;
  CUmemorytype srcMemoryType;
  const void *srcHost;
  CUdeviceptr srcDevice;
  CUarray srcArray;
  void *srcContext;         // CUDA_MEMCPY3D: reserved0; CUDA_MEMCPY3D_PEER: a CUcontext
  size_t srcPitch;
  size_t srcHeight;
  size_t dstXInBytes, dstY, dstZ;
  size_t dstLOD;
  CUmemorytype dstMemoryType;
  void *dstHost;
  CUdeviceptr dstDevice;
  CUarray dstArray;
  void *dstContext;
  size_t dstPitch;
  size_t dstHeight;
  size_t WidthInBytes;
  size_t Height;
  size_t Depth;
};
using CUDA_MEMCPY3D_PEER = CUDA_MEMCPY3D;   // every context's memory is in one address space

using CopySide = vgre::api::CUDAInterceptor::CopySide;

static bool copySide(CUmemorytype type, const void *host, CUdeviceptr device, CUarray array, size_t lod, CopySide &out) {
  switch (type) {
  case CU_MEMORYTYPE_HOST: out.ptr = const_cast<void *>(host); break;
  case CU_MEMORYTYPE_DEVICE: out.device = true; out.ptr = device; break;
  case CU_MEMORYTYPE_UNIFIED: out.ptr = device; break;    // the pointer says which
  case CU_MEMORYTYPE_ARRAY: out.array = array; break;
  default: return false;
  }
  return lod == 0 && (out.array || out.ptr);
}

static CUresult copy3D(const CUDA_MEMCPY3D *p, const CUstream *stream) {
  if (!p) return CUDA_ERROR_INVALID_VALUE;
  auto &api = vgre::api::CUDAInterceptor::instance();
  if (auto err = api.ensureInitialized()) return toCU(err);
  if (p->WidthInBytes == 0 || p->Height == 0 || p->Depth == 0) return CUDA_SUCCESS;
  CopySide src, dst;
  if (!copySide(p->srcMemoryType, p->srcHost, p->srcDevice, p->srcArray, p->srcLOD, src) ||
      !copySide(p->dstMemoryType, p->dstHost, p->dstDevice, p->dstArray, p->dstLOD, dst))
    return CUDA_ERROR_INVALID_VALUE;
  src.x = p->srcXInBytes; src.y = p->srcY; src.z = p->srcZ; src.pitch = p->srcPitch; src.rows = p->srcHeight;
  dst.x = p->dstXInBytes; dst.y = p->dstY; dst.z = p->dstZ; dst.pitch = p->dstPitch; dst.rows = p->dstHeight;
  vgre::core::PitchedCopy c;
  if (auto err = api.resolveCopy(dst, src, p->WidthInBytes, p->Height, p->Depth, c)) return toCU(err);
  return toCU(stream ? api.copyAsync(c, *stream) : api.copy(c));
}

static CUresult copy2D(const CUDA_MEMCPY2D *p, const CUstream *stream) {
  if (!p) return CUDA_ERROR_INVALID_VALUE;
  CUDA_MEMCPY3D q{};
  q.srcXInBytes = p->srcXInBytes; q.srcY = p->srcY; q.srcMemoryType = p->srcMemoryType;
  q.srcHost = p->srcHost; q.srcDevice = p->srcDevice; q.srcArray = p->srcArray; q.srcPitch = p->srcPitch;
  q.dstXInBytes = p->dstXInBytes; q.dstY = p->dstY; q.dstMemoryType = p->dstMemoryType;
  q.dstHost = p->dstHost; q.dstDevice = p->dstDevice; q.dstArray = p->dstArray; q.dstPitch = p->dstPitch;
  q.WidthInBytes = p->WidthInBytes; q.Height = p->Height; q.Depth = 1;
  return copy3D(&q, stream);
}

CUresult cuMemcpy2D(const CUDA_MEMCPY2D *pCopy) { return copy2D(pCopy, nullptr); }
CUresult cuMemcpy2DUnaligned(const CUDA_MEMCPY2D *pCopy) { return copy2D(pCopy, nullptr); }
CUresult cuMemcpy2DAsync(const CUDA_MEMCPY2D *pCopy, CUstream hStream) { return copy2D(pCopy, &hStream); }
CUresult cuMemcpy3D(const CUDA_MEMCPY3D *pCopy) { return copy3D(pCopy, nullptr); }
CUresult cuMemcpy3DAsync(const CUDA_MEMCPY3D *pCopy, CUstream hStream) { return copy3D(pCopy, &hStream); }
CUresult cuMemcpy3DPeer(const CUDA_MEMCPY3D_PEER *pCopy) { return copy3D(pCopy, nullptr); }
CUresult cuMemcpy3DPeerAsync(const CUDA_MEMCPY3D_PEER *pCopy, CUstream hStream) { return copy3D(pCopy, &hStream); }

// ── Copies of a run of bytes to and from an array ────────────────────────────

static CopySide arrayRun(CUarray array, size_t offset) {
  CopySide s;
  s.array = array;
  s.x = offset;
  s.run = true;
  return s;
}
static CopySide memory(const void *p) {
  CopySide s;
  s.ptr = const_cast<void *>(p);
  return s;
}
static CUresult copyRun(const CopySide &dst, const CopySide &src, size_t bytes, vgre::api::cudaMemcpyKind_t kind,
                        const CUstream *stream = nullptr) {
  return toCU(vgre::api::CUDAInterceptor::instance().copySides(dst, src, bytes, 1, kind, stream));
}

CUresult cuMemcpyHtoA(CUarray dstArray, size_t dstOffset, const void *srcHost, size_t ByteCount) {
  return copyRun(arrayRun(dstArray, dstOffset), memory(srcHost), ByteCount, vgre::api::cudaMemcpyHostToDevice);
}
CUresult cuMemcpyHtoAAsync(CUarray dstArray, size_t dstOffset, const void *srcHost, size_t ByteCount, CUstream hStream) {
  return copyRun(arrayRun(dstArray, dstOffset), memory(srcHost), ByteCount, vgre::api::cudaMemcpyHostToDevice, &hStream);
}
CUresult cuMemcpyAtoH(void *dstHost, CUarray srcArray, size_t srcOffset, size_t ByteCount) {
  return copyRun(memory(dstHost), arrayRun(srcArray, srcOffset), ByteCount, vgre::api::cudaMemcpyDeviceToHost);
}
CUresult cuMemcpyAtoHAsync(void *dstHost, CUarray srcArray, size_t srcOffset, size_t ByteCount, CUstream hStream) {
  return copyRun(memory(dstHost), arrayRun(srcArray, srcOffset), ByteCount, vgre::api::cudaMemcpyDeviceToHost, &hStream);
}
CUresult cuMemcpyDtoA(CUarray dstArray, size_t dstOffset, CUdeviceptr srcDevice, size_t ByteCount) {
  return copyRun(arrayRun(dstArray, dstOffset), memory(srcDevice), ByteCount, vgre::api::cudaMemcpyDeviceToDevice);
}
CUresult cuMemcpyAtoD(CUdeviceptr dstDevice, CUarray srcArray, size_t srcOffset, size_t ByteCount) {
  return copyRun(memory(dstDevice), arrayRun(srcArray, srcOffset), ByteCount, vgre::api::cudaMemcpyDeviceToDevice);
}
CUresult cuMemcpyAtoA(CUarray dstArray, size_t dstOffset, CUarray srcArray, size_t srcOffset, size_t ByteCount) {
  return copyRun(arrayRun(dstArray, dstOffset), arrayRun(srcArray, srcOffset), ByteCount, vgre::api::cudaMemcpyDeviceToDevice);
}

// The names cuda.h gives them.
CUresult cuMemcpy2D_v2(const CUDA_MEMCPY2D *pCopy) { return cuMemcpy2D(pCopy); }
CUresult cuMemcpy2DUnaligned_v2(const CUDA_MEMCPY2D *pCopy) { return cuMemcpy2D(pCopy); }
CUresult cuMemcpy2DAsync_v2(const CUDA_MEMCPY2D *pCopy, CUstream hStream) { return cuMemcpy2DAsync(pCopy, hStream); }
CUresult cuMemcpy3D_v2(const CUDA_MEMCPY3D *pCopy) { return cuMemcpy3D(pCopy); }
CUresult cuMemcpy3DAsync_v2(const CUDA_MEMCPY3D *pCopy, CUstream hStream) { return cuMemcpy3DAsync(pCopy, hStream); }
CUresult cuMemcpyHtoA_v2(CUarray a, size_t offset, const void *p, size_t bytes) { return cuMemcpyHtoA(a, offset, p, bytes); }
CUresult cuMemcpyHtoAAsync_v2(CUarray a, size_t offset, const void *p, size_t bytes, CUstream s) { return cuMemcpyHtoAAsync(a, offset, p, bytes, s); }
CUresult cuMemcpyAtoH_v2(void *p, CUarray a, size_t offset, size_t bytes) { return cuMemcpyAtoH(p, a, offset, bytes); }
CUresult cuMemcpyAtoHAsync_v2(void *p, CUarray a, size_t offset, size_t bytes, CUstream s) { return cuMemcpyAtoHAsync(p, a, offset, bytes, s); }
CUresult cuMemcpyDtoA_v2(CUarray a, size_t offset, CUdeviceptr p, size_t bytes) { return cuMemcpyDtoA(a, offset, p, bytes); }
CUresult cuMemcpyAtoD_v2(CUdeviceptr p, CUarray a, size_t offset, size_t bytes) { return cuMemcpyAtoD(p, a, offset, bytes); }
CUresult cuMemcpyAtoA_v2(CUarray d, size_t dOffset, CUarray a, size_t offset, size_t bytes) { return cuMemcpyAtoA(d, dOffset, a, offset, bytes); }

} // extern "C"
