// CUDA Driver API — memset: 8, 16 and 32 bits wide, 1-D and pitched, now or on a stream.

#include "cuda_driver_internal.h"

static CUresult fill(CUdeviceptr ptr, size_t pitch, unsigned int value, unsigned int bytes, size_t width, size_t height,
                     bool async = false, CUstream stream = 0) {
  return toCU(vgre::api::CUDAInterceptor::instance().fill({ptr, pitch, pitch * height, value, bytes, width, height}, async, stream));
}

extern "C" {

CUresult cuMemsetD8(CUdeviceptr dstDevice, unsigned char uc, size_t N) { return fill(dstDevice, N, uc, 1, N, 1); }
CUresult cuMemsetD16(CUdeviceptr dstDevice, unsigned short us, size_t N) { return fill(dstDevice, 0, us, 2, N, 1); }
CUresult cuMemsetD32(CUdeviceptr dstDevice, unsigned int ui, size_t N) { return fill(dstDevice, 0, ui, 4, N, 1); }

CUresult cuMemsetD2D8(CUdeviceptr dstDevice, size_t dstPitch, unsigned char uc, size_t Width, size_t Height) {
  return fill(dstDevice, dstPitch, uc, 1, Width, Height);
}
CUresult cuMemsetD2D16(CUdeviceptr dstDevice, size_t dstPitch, unsigned short us, size_t Width, size_t Height) {
  return fill(dstDevice, dstPitch, us, 2, Width, Height);
}
CUresult cuMemsetD2D32(CUdeviceptr dstDevice, size_t dstPitch, unsigned int ui, size_t Width, size_t Height) {
  return fill(dstDevice, dstPitch, ui, 4, Width, Height);
}

CUresult cuMemsetD8Async(CUdeviceptr dstDevice, unsigned char uc, size_t N, CUstream hStream) {
  return fill(dstDevice, N, uc, 1, N, 1, true, hStream);
}
CUresult cuMemsetD16Async(CUdeviceptr dstDevice, unsigned short us, size_t N, CUstream hStream) {
  return fill(dstDevice, 0, us, 2, N, 1, true, hStream);
}
CUresult cuMemsetD32Async(CUdeviceptr dstDevice, unsigned int ui, size_t N, CUstream hStream) {
  return fill(dstDevice, 0, ui, 4, N, 1, true, hStream);
}

CUresult cuMemsetD2D8Async(CUdeviceptr dstDevice, size_t dstPitch, unsigned char uc, size_t Width, size_t Height,
                           CUstream hStream) {
  return fill(dstDevice, dstPitch, uc, 1, Width, Height, true, hStream);
}
CUresult cuMemsetD2D16Async(CUdeviceptr dstDevice, size_t dstPitch, unsigned short us, size_t Width, size_t Height,
                            CUstream hStream) {
  return fill(dstDevice, dstPitch, us, 2, Width, Height, true, hStream);
}
CUresult cuMemsetD2D32Async(CUdeviceptr dstDevice, size_t dstPitch, unsigned int ui, size_t Width, size_t Height,
                            CUstream hStream) {
  return fill(dstDevice, dstPitch, ui, 4, Width, Height, true, hStream);
}

CUresult cuMemsetD8_v2(CUdeviceptr d, unsigned char v, size_t n) { return cuMemsetD8(d, v, n); }
CUresult cuMemsetD16_v2(CUdeviceptr d, unsigned short v, size_t n) { return cuMemsetD16(d, v, n); }
CUresult cuMemsetD32_v2(CUdeviceptr d, unsigned int v, size_t n) { return cuMemsetD32(d, v, n); }
CUresult cuMemsetD2D8_v2(CUdeviceptr d, size_t p, unsigned char v, size_t w, size_t h) { return cuMemsetD2D8(d, p, v, w, h); }
CUresult cuMemsetD2D16_v2(CUdeviceptr d, size_t p, unsigned short v, size_t w, size_t h) { return cuMemsetD2D16(d, p, v, w, h); }
CUresult cuMemsetD2D32_v2(CUdeviceptr d, size_t p, unsigned int v, size_t w, size_t h) { return cuMemsetD2D32(d, p, v, w, h); }

} // extern "C"
