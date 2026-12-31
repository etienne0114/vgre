// cudaMemset2D, cudaMemset3D and the Async forms: rows `pitch` bytes apart, slices `ysize` rows
// apart (CUDAInterceptor::fill).

#include "vgre/api/cuda_interceptor.h"

using namespace vgre::api;

static CUDAInterceptor::Fill plane(void *ptr, size_t pitch, int value, size_t width, size_t height) {
  return {ptr, pitch, pitch * height, static_cast<unsigned char>(value), 1, width, height};
}

static CUDAInterceptor::Fill volume(const cudaPitchedPtr &p, int value, const cudaExtent &e) {
  return {p.ptr, p.pitch, p.pitch * (p.ysize ? p.ysize : e.height), static_cast<unsigned char>(value), 1,
          e.width, e.height, e.depth};
}

extern "C" {

cudaError_t cudaMemset2D(void *devPtr, size_t pitch, int value, size_t width, size_t height) {
  return recordError(CUDAInterceptor::instance().fill(plane(devPtr, pitch, value, width, height)));
}

cudaError_t cudaMemset2DAsync(void *devPtr, size_t pitch, int value, size_t width, size_t height, cudaStream_t stream) {
  return recordError(CUDAInterceptor::instance().fill(plane(devPtr, pitch, value, width, height), true, stream));
}

cudaError_t cudaMemset3D(cudaPitchedPtr pitchedDevPtr, int value, cudaExtent extent) {
  return recordError(CUDAInterceptor::instance().fill(volume(pitchedDevPtr, value, extent)));
}

cudaError_t cudaMemset3DAsync(cudaPitchedPtr pitchedDevPtr, int value, cudaExtent extent, cudaStream_t stream) {
  return recordError(CUDAInterceptor::instance().fill(volume(pitchedDevPtr, value, extent), true, stream));
}

} // extern "C"
