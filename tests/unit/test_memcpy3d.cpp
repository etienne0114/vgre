/**
 * VGRE Unit Tests — cudaMemcpy3D / cudaMemcpy3DAsync (QUEUE-21)
 *
 * Verifies that CUDAInterceptor::memcpy3D / memcpy3DAsync correctly transfer
 * data for all four direction variants and respect row/slice pitch layout.
 *
 * Layout invariant (CUDA 3-D pitched memory spec):
 *   byte offset of element (x, y, z) = z*slicePitch + y*rowPitch + x
 *   where slicePitch = rowPitch * height
 *   Total bytes = extent.width * extent.height * extent.depth
 */

#include "vgre/api/cuda_interceptor.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstring>
#include <iostream>
#include <thread>
#include <vector>

using namespace vgre::api;

static int g_pass = 0;
static int g_fail = 0;

#define ASSERT_EQ(a, b, msg)                                                    \
  do {                                                                          \
    if ((a) != (b)) {                                                           \
      std::cerr << "[FAIL] " << msg << " (expected " << (b) << ", got " << (a) \
                << ")\n";                                                       \
      ++g_fail;                                                                 \
      return;                                                                   \
    }                                                                           \
  } while (0)

#define ASSERT_TRUE(cond, msg)                                                  \
  do {                                                                          \
    if (!(cond)) {                                                               \
      std::cerr << "[FAIL] " << msg << "\n";                                    \
      ++g_fail;                                                                 \
      return;                                                                   \
    }                                                                           \
  } while (0)

#define PASS(name)                                                              \
  do {                                                                          \
    std::cout << "[PASS] " << name << "\n";                                     \
    ++g_pass;                                                                   \
  } while (0)

// ── Helpers ──────────────────────────────────────────────────────────────────

// Build a cudaMemcpy3DParms for a plain host pointer (no cudaArray).
// srcPos / dstPos default to {0,0,0}; pitch defaults to extent.width.
static cudaMemcpy3DParms makeParms(void *dstPtr, size_t dstPitch,
                                   size_t dstYSize,
                                   const void *srcPtr, size_t srcPitch,
                                   size_t srcYSize,
                                   cudaExtent ext, cudaMemcpyKind_t kind) {
  cudaMemcpy3DParms p{};
  p.dstPtr.ptr   = dstPtr;
  p.dstPtr.pitch = dstPitch;
  p.dstPtr.xsize = ext.width;
  p.dstPtr.ysize = dstYSize;
  p.dstPos       = {0, 0, 0};
  p.dstArray     = 0;

  p.srcPtr.ptr   = const_cast<void *>(srcPtr);
  p.srcPtr.pitch = srcPitch;
  p.srcPtr.xsize = ext.width;
  p.srcPtr.ysize = srcYSize;
  p.srcPos       = {0, 0, 0};
  p.srcArray     = 0;

  p.extent = ext;
  p.kind   = kind;
  return p;
}

// ── Test 1: H→H contiguous 2×3×4 float array ────────────────────────────────
// Invariant: width=2*sizeof(float), height=3, depth=4 →
//   slicePitch = width*height, total = width*height*depth bytes.
void test_memcpy3d_hth() {
  // Dimensions: 2 floats wide, 3 rows tall, 4 slices deep = 24 floats total.
  const size_t W = 2, H = 3, D = 4;
  const size_t rowBytes = W * sizeof(float);

  std::vector<float> src(W * H * D);
  std::vector<float> dst(W * H * D, 0.0f);

  // Fill src with unique values so any mis-copy is detectable.
  for (size_t i = 0; i < W * H * D; ++i)
    src[i] = static_cast<float>(i + 1);

  cudaExtent ext{rowBytes, H, D};
  auto p = makeParms(dst.data(), rowBytes, H,
                     src.data(), rowBytes, H,
                     ext, cudaMemcpyHostToHost);

  auto &ci = CUDAInterceptor::instance();
  cudaError_t err = ci.memcpy3D(&p);
  ASSERT_EQ(err, cudaSuccess, "memcpy3d_hth: expected cudaSuccess");

  // Verify all 24 elements match.
  for (size_t i = 0; i < W * H * D; ++i) {
    ASSERT_TRUE(dst[i] == src[i], "memcpy3d_hth: element mismatch at index " +
                                      std::to_string(i));
  }
  PASS("test_memcpy3d_hth: 2x3x4 float H->H copy, all 24 elements equal src");
}

// ── Test 2: srcPos.x offset ───────────────────────────────────────────────────
// Invariant: srcPos={offsetBytes,0,0} shifts the source base pointer by
//   offsetBytes before the inner loop, so only (width - offsetBytes) bytes
//   are read per row.
void test_memcpy3d_srcpos_offset() {
  const size_t W = 4, H = 2, D = 2;          // 4 floats wide
  const size_t rowBytes   = W * sizeof(float);
  const size_t xOff       = sizeof(float);    // skip first float per row
  const size_t copyWidth  = rowBytes - xOff;  // 3 floats per row

  std::vector<float> src(W * H * D);
  for (size_t i = 0; i < W * H * D; ++i)
    src[i] = static_cast<float>(i + 10);

  // dst is sized for the reduced-width copy.
  const size_t dstRowBytes = copyWidth;
  std::vector<float> dst(dstRowBytes / sizeof(float) * H * D, -1.0f);

  cudaExtent ext{copyWidth, H, D};
  cudaMemcpy3DParms p{};
  p.srcPtr.ptr   = src.data();
  p.srcPtr.pitch = rowBytes;
  p.srcPtr.xsize = rowBytes;
  p.srcPtr.ysize = H;
  p.srcPos       = {xOff, 0, 0};  // srcBase advances by xOff
  p.srcArray     = 0;

  p.dstPtr.ptr   = dst.data();
  p.dstPtr.pitch = dstRowBytes;
  p.dstPtr.xsize = dstRowBytes;
  p.dstPtr.ysize = H;
  p.dstPos       = {0, 0, 0};
  p.dstArray     = 0;

  p.extent = ext;
  p.kind   = cudaMemcpyHostToHost;

  auto &ci = CUDAInterceptor::instance();
  cudaError_t err = ci.memcpy3D(&p);
  ASSERT_EQ(err, cudaSuccess, "memcpy3d_srcpos_offset: expected cudaSuccess");

  // Verify: for each (y, z), dst row should match src row starting at xOff.
  // slicePitch = rowBytes * H; offset(y,z) = z*slicePitch + y*rowBytes
  size_t dstSlice = dstRowBytes * H;
  size_t srcSlice = rowBytes * H;
  for (size_t z = 0; z < D; ++z) {
    for (size_t y = 0; y < H; ++y) {
      const float *srcRow =
          reinterpret_cast<const float *>(
              reinterpret_cast<const uint8_t *>(src.data()) +
              z * srcSlice + y * rowBytes + xOff);
      const float *dstRow =
          reinterpret_cast<const float *>(
              reinterpret_cast<const uint8_t *>(dst.data()) +
              z * dstSlice + y * dstRowBytes);
      for (size_t x = 0; x < (copyWidth / sizeof(float)); ++x) {
        ASSERT_TRUE(dstRow[x] == srcRow[x],
                    "memcpy3d_srcpos_offset: element mismatch");
      }
    }
  }
  PASS("test_memcpy3d_srcpos_offset: srcPos.x offset respected, data correct");
}

// ── Test 3: cudaMemcpy3DAsync H→H ────────────────────────────────────────────
// Invariant: async variant must complete synchronously in VGRE's CPU model and
//   deliver identical results to the synchronous variant.
void test_memcpy3d_async() {
  const size_t W = 2, H = 3, D = 4;
  const size_t rowBytes = W * sizeof(float);

  std::vector<float> src(W * H * D);
  std::vector<float> dst(W * H * D, 0.0f);
  for (size_t i = 0; i < W * H * D; ++i)
    src[i] = static_cast<float>(i * 2 + 1);

  cudaExtent ext{rowBytes, H, D};
  auto p = makeParms(dst.data(), rowBytes, H,
                     src.data(), rowBytes, H,
                     ext, cudaMemcpyHostToHost);

  auto &ci = CUDAInterceptor::instance();
  // stream=0 is the default (null) stream, always valid in VGRE.
  cudaError_t err = ci.memcpy3DAsync(&p, 0);
  ASSERT_EQ(err, cudaSuccess, "memcpy3d_async: expected cudaSuccess");

  for (size_t i = 0; i < W * H * D; ++i) {
    ASSERT_TRUE(dst[i] == src[i],
                "memcpy3d_async: data mismatch at index " + std::to_string(i));
  }
  PASS("test_memcpy3d_async: 2x3x4 H->H via Async, cudaSuccess + data correct");
}

// ── Test 4: Row pitch > width (padded rows) ───────────────────────────────────
// Invariant: stride/pitch separates rows; only `extent.width` bytes per row are
//   copied, leaving the padding bytes untouched in the source.
//   offset(y, z) = z * (pitch * height) + y * pitch  (not y * width).
void test_memcpy3d_pitched() {
  const size_t W = 2, H = 3, D = 2;
  const size_t elemBytes = sizeof(float);
  const size_t rowBytes  = W * elemBytes;        // data bytes per row
  const size_t srcPitch  = rowBytes + 8;         // 8-byte padding per row

  // Allocate source with padded rows, fill data region only.
  std::vector<uint8_t> srcBuf(srcPitch * H * D, 0xAB);
  for (size_t z = 0; z < D; ++z) {
    for (size_t y = 0; y < H; ++y) {
      float *rowPtr = reinterpret_cast<float *>(
          srcBuf.data() + z * (srcPitch * H) + y * srcPitch);
      for (size_t x = 0; x < W; ++x)
        rowPtr[x] = static_cast<float>(z * H * W + y * W + x + 1);
    }
  }

  // Destination is tight (no padding).
  std::vector<float> dst(W * H * D, 0.0f);

  cudaExtent ext{rowBytes, H, D};
  cudaMemcpy3DParms p{};
  p.srcPtr.ptr   = srcBuf.data();
  p.srcPtr.pitch = srcPitch;
  p.srcPtr.xsize = rowBytes;
  p.srcPtr.ysize = H;
  p.srcPos       = {0, 0, 0};
  p.srcArray     = 0;

  p.dstPtr.ptr   = dst.data();
  p.dstPtr.pitch = rowBytes;   // tight destination
  p.dstPtr.xsize = rowBytes;
  p.dstPtr.ysize = H;
  p.dstPos       = {0, 0, 0};
  p.dstArray     = 0;

  p.extent = ext;
  p.kind   = cudaMemcpyHostToHost;

  auto &ci = CUDAInterceptor::instance();
  cudaError_t err = ci.memcpy3D(&p);
  ASSERT_EQ(err, cudaSuccess, "memcpy3d_pitched: expected cudaSuccess");

  // Verify: each (z,y,x) element in dst matches the source data region.
  // dst is tight: offset = z*rowBytes*H + y*rowBytes + x*elemBytes
  for (size_t z = 0; z < D; ++z) {
    for (size_t y = 0; y < H; ++y) {
      for (size_t x = 0; x < W; ++x) {
        float expected = static_cast<float>(z * H * W + y * W + x + 1);
        float actual   = dst[z * H * W + y * W + x];
        ASSERT_TRUE(actual == expected,
                    "memcpy3d_pitched: stride mismatch at (z=" +
                        std::to_string(z) + ",y=" + std::to_string(y) +
                        ",x=" + std::to_string(x) + ")");
      }
    }
  }
  PASS("test_memcpy3d_pitched: padded src pitch respected, data correct in dst");
}

// ── Test 5: arrays, positions, slices taller than the copy ───────────────────
// With an array on either side the extent and the array's position count elements; a
// pointer's position counts bytes, and its slices are ysize rows apart.
void test_memcpy3d_arrays() {
  auto &ci = CUDAInterceptor::instance();
  const cudaChannelFormatDesc fmt{32, 32, 0, 0, cudaChannelFormatKindFloat};   // float2
  cudaArray_t a = 0, b = 0;
  ASSERT_EQ(ci.malloc3DArray(&a, &fmt, {4, 3, 2}, 0), cudaSuccess, "3-D array");
  ASSERT_EQ(ci.malloc3DArray(&b, &fmt, {4, 3, 2}, 0), cudaSuccess, "3-D array");
  // host memory: rows of 6 float2, 5 rows a slice, 3 slices
  std::vector<float> host(6 * 2 * 5 * 3), back(host.size(), -1.0f);
  for (size_t i = 0; i < host.size(); ++i) host[i] = static_cast<float>(i);
  cudaMemcpy3DParms p{};
  p.srcPtr = {host.data(), 48, 6, 5};
  p.srcPos = {8, 1, 1};              // the second element of the second row of the second slice
  p.dstArray = a;
  p.dstPos = {1, 0, 0};
  p.extent = {3, 2, 2};
  p.kind = cudaMemcpyHostToDevice;
  ASSERT_EQ(ci.memcpy3D(&p), cudaSuccess, "host to array");
  p = {};
  p.srcArray = a;
  p.srcPos = {1, 0, 0};
  p.dstArray = b;
  p.dstPos = {0, 1, 0};
  p.extent = {3, 2, 2};
  p.kind = cudaMemcpyDeviceToDevice;
  ASSERT_EQ(ci.memcpy3D(&p), cudaSuccess, "array to array");
  p = {};
  p.srcArray = b;
  p.srcPos = {0, 1, 0};
  p.dstPtr = {back.data(), 48, 6, 5};
  p.dstPos = {8, 1, 1};
  p.extent = {3, 2, 2};
  p.kind = cudaMemcpyDeviceToHost;
  ASSERT_EQ(ci.memcpy3D(&p), cudaSuccess, "array to host");
  for (size_t z = 0; z < 3; ++z)
    for (size_t y = 0; y < 5; ++y)
      for (size_t x = 0; x < 12; ++x) {
        const size_t i = (z * 5 + y) * 12 + x;
        const bool in = z >= 1 && y >= 1 && y < 3 && x >= 2 && x < 8;
        ASSERT_EQ(back[i], in ? host[i] : -1.0f, "the box came back to its place, nothing else changed");
      }

  // Outside the array, or with no or two sources: refused, and nothing is written.
  auto bad = p;
  bad.srcPos = {2, 1, 0};
  ASSERT_EQ(ci.memcpy3D(&bad), cudaErrorInvalidValue, "a box past the array's width");
  bad = p;
  bad.srcPos = {0, 0, 1};
  ASSERT_EQ(ci.memcpy3D(&bad), cudaErrorInvalidValue, "a box past the array's depth");
  bad = p;
  bad.srcPtr = {host.data(), 48, 6, 5};
  ASSERT_EQ(ci.memcpy3D(&bad), cudaErrorInvalidValue, "two sources");
  bad = p;
  bad.srcArray = 0;
  ASSERT_EQ(ci.memcpy3D(&bad), cudaErrorInvalidValue, "no source");
  bad = p;
  bad.srcArray = 0x7fffffff;
  ASSERT_EQ(ci.memcpy3D(&bad), cudaErrorInvalidResourceHandle, "an unknown array");
  bad = p;
  bad.dstPtr.pitch = 16;
  ASSERT_EQ(ci.memcpy3D(&bad), cudaErrorInvalidPitchValue, "rows wider than the pitch");
  bad = p;
  bad.kind = static_cast<cudaMemcpyKind_t>(5);
  ASSERT_EQ(ci.memcpy3D(&bad), cudaErrorInvalidMemcpyDirection, "no such direction");
  bad = p;
  bad.extent.height = 0;
  ASSERT_EQ(ci.memcpy3D(&bad), cudaSuccess, "nothing to copy");
  void *device = nullptr;
  ASSERT_EQ(ci.malloc(&device, 128), cudaSuccess, "device memory");
  p = {};
  p.srcPtr = {host.data(), 64, 64, 200};
  p.dstPtr = {device, 64, 64, 200};
  p.extent = {64, 200, 1};
  p.kind = cudaMemcpyHostToDevice;
  ASSERT_EQ(ci.memcpy3D(&p), cudaErrorInvalidValue, "more than the allocation holds");
  p = {};
  p.srcPtr = {host.data(), 16, 16, 1};
  p.dstPtr = {back.data(), 16, 16, 1};
  p.extent = {16, 1, 1};
  p.kind = cudaMemcpyHostToDevice;
  ASSERT_EQ(ci.memcpy3D(&p), cudaErrorInvalidValue, "plain host memory is not the device's");
  p.kind = cudaMemcpyDefault;
  ASSERT_EQ(ci.memcpy3D(&p), cudaSuccess, "host to host");
  const cudaChannelFormatDesc small{8, 0, 0, 0, cudaChannelFormatKindUnsigned};
  cudaArray_t c = 0;
  ASSERT_EQ(ci.malloc3DArray(&c, &small, {32, 3, 2}, 0), cudaSuccess, "3-D array");
  p = {};
  p.srcArray = c;
  p.dstArray = b;
  p.extent = {1, 1, 1};
  p.kind = cudaMemcpyDeviceToDevice;
  ASSERT_EQ(ci.memcpy3D(&p), cudaErrorInvalidValue, "arrays of elements of different sizes");
  ci.free(device);
  ci.freeArray(a);
  ci.freeArray(b);
  ci.freeArray(c);
  PASS("test_memcpy3d_arrays: positions and extents in elements, checked against the array");
}

// ── Test 6: a stream runs its copies in order, a graph when it is launched ───
void test_memcpy3d_order() {
  auto &ci = CUDAInterceptor::instance();
  const cudaChannelFormatDesc fmt{32, 0, 0, 0, cudaChannelFormatKindSigned};
  cudaArray_t a = 0;
  ASSERT_EQ(ci.mallocArray(&a, &fmt, 4, 2, 0), cudaSuccess, "array");
  std::vector<int> src(8), dst(8, -1);
  for (int i = 0; i < 8; ++i) src[i] = i + 1;
  cudaMemcpy3DParms in{}, out{};
  in.srcPtr = {src.data(), 16, 4, 2};
  in.dstArray = a;
  in.extent = {4, 2, 1};
  in.kind = cudaMemcpyHostToDevice;
  out.srcArray = a;
  out.dstPtr = {dst.data(), 16, 4, 2};
  out.extent = {4, 2, 1};
  out.kind = cudaMemcpyDeviceToHost;
  cudaStream_t s{};
  ASSERT_EQ(ci.streamCreate(&s), cudaSuccess, "stream");
  ASSERT_EQ(ci.memcpy3DAsync(&in, s), cudaSuccess, "queued");
  ASSERT_EQ(ci.memcpy3DAsync(&out, s), cudaSuccess, "queued");
  ASSERT_EQ(ci.streamSynchronize(s), cudaSuccess, "ran");
  ASSERT_TRUE(dst == src, "the second copy saw the first");
  // work queued before the copy is done before it (page-locked memory: a copy out of the program's
  // own memory may take the bytes when it is called)
  void *pinned = nullptr;
  ASSERT_EQ(ci.hostAlloc(&pinned, sizeof(int) * 8, 0), cudaSuccess, "page-locked memory");
  std::copy(src.begin(), src.end(), static_cast<int *>(pinned));
  in.srcPtr.ptr = pinned;
  ASSERT_EQ(ci.launchHostFunc(s, [](void *v) {
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    static_cast<int *>(v)[0] = 77;
  }, pinned), cudaSuccess, "host function");
  ASSERT_EQ(ci.memcpy3DAsync(&in, s), cudaSuccess, "queued");
  ASSERT_EQ(ci.memcpy3DAsync(&out, s), cudaSuccess, "queued");
  ASSERT_EQ(ci.streamSynchronize(s), cudaSuccess, "ran");
  ASSERT_EQ(dst[0], 77, "the copy waited for the host function");
  ASSERT_EQ(ci.freeHost(pinned), cudaSuccess, "page-locked memory");
  in.srcPtr.ptr = src.data();
  dst[0] = 1;

  cudaGraph_t g{};
  cudaGraphExec_t exec{};
  ASSERT_EQ(ci.streamBeginCapture(s), cudaSuccess, "capture");
  ASSERT_EQ(ci.memcpy3DAsync(&in, s), cudaSuccess, "captured");
  ASSERT_EQ(ci.memcpy3DAsync(&out, s), cudaSuccess, "captured");
  ASSERT_EQ(ci.streamEndCapture(s, &g), cudaSuccess, "captured");
  for (int &v : src) v += 100;
  ASSERT_TRUE(dst[0] == 1, "nothing ran during the capture");
  ASSERT_EQ(ci.graphInstantiate(&exec, g), cudaSuccess, "instantiate");
  for (int round = 0; round < 2; ++round) {
    for (int &v : src) ++v;
    ASSERT_EQ(ci.graphLaunch(exec, s), cudaSuccess, "launch");
    ASSERT_EQ(ci.streamSynchronize(s), cudaSuccess, "ran");
    ASSERT_TRUE(dst == src, "the graph copied through the array");
  }
  ci.graphExecDestroy(exec);
  ci.graphDestroy(g);
  ci.streamDestroy(s);
  ci.freeArray(a);
  PASS("test_memcpy3d_order: copies queued on a stream and captured in a graph");
}

// ── Main ──────────────────────────────────────────────────────────────────────

int main() {
  std::cout << "=== QUEUE-21: cudaMemcpy3D / cudaMemcpy3DAsync unit tests ===\n";

  // Initialize the interceptor once before all tests.
  auto &ci = CUDAInterceptor::instance();
  cudaError_t initErr = ci.init();
  if (initErr != cudaSuccess) {
    std::cerr << "FATAL: CUDAInterceptor::init() failed (" << initErr << ")\n";
    return 1;
  }

  test_memcpy3d_hth();
  test_memcpy3d_srcpos_offset();
  test_memcpy3d_async();
  test_memcpy3d_pitched();
  test_memcpy3d_arrays();
  test_memcpy3d_order();

  std::cout << "\nResults: " << g_pass << " passed, " << g_fail << " failed.\n";
  return (g_fail == 0) ? 0 : 1;
}
