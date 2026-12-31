#include "vgre/core/device_residency.h"
#include "vgre/api/cuda_interceptor.h"
#include "vgre/common/platform.h"
#include "vgre/common/logger.h"
#include "vgre/common/input_validation.h"
#include "vgre/core/memory_manager.h"
#include "vgre/core/runtime_engine.h"
#include "vgre/core/scheduler.h"
#include "vgre/core/texture_manager.h"
#include "vgre/core/virtual_gpu_device.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <stdexcept>

#include "vgre/common/os_backend.h"
#if defined(_WIN32)
#include <malloc.h>
#endif

namespace vgre {
namespace api {

// ── Memory Management ──────────────────────────────────────────────────────
cudaError_t CUDAInterceptor::malloc(void **devPtr, size_t size) {
  if (auto err = useDevice()) return err;

  // CRITICAL: Validate pointer
  if (common::InputValidator::validatePointer(devPtr) != VGREResult::SUCCESS) {
    return cudaErrorInvalidValue;
  }

  // CRITICAL: Validate allocation size
  if (common::InputValidator::validateAllocationSize(size) != VGREResult::SUCCESS) {
    return cudaErrorInvalidValue;
  }

  MemoryHandle handle;
  auto r =
      core::RuntimeEngine::instance().getMemoryManager().allocate(size, handle);
  if (r != VGREResult::SUCCESS) {
    cudaError_t err = convertResult(r);
    return err;
  }

  *devPtr = handle;
  std::lock_guard<std::mutex> lock(contextMutex_);
  contextMemory_[handle] = currentContext();
  return cudaSuccess;
}

cudaError_t CUDAInterceptor::mallocManaged(void **devPtr, size_t size,
                                           unsigned int flags) {
  if (auto err = useDevice()) return err;
  if (!devPtr || size == 0)
    return cudaErrorInvalidValue;

  MemoryHandle handle;
  auto r = core::RuntimeEngine::instance().mallocManaged(size, handle, flags);
  if (r != VGREResult::SUCCESS) {
    cudaError_t err = convertResult(r);
    return err;
  }

  *devPtr = handle;
  std::lock_guard<std::mutex> lock(contextMutex_);
  contextMemory_[handle] = currentContext();
  return cudaSuccess;
}

cudaError_t CUDAInterceptor::memAdvise(const void *devPtr, size_t count, int advice, int device) {
  if (!initialized_ || !core::RuntimeEngine::instance().isInitialized())
    return cudaErrorNotInitialized;
  auto r = core::RuntimeEngine::instance()
               .memoryManagerForHandle(const_cast<void *>(devPtr))
               .memAdvise(devPtr, count, advice, device);
  return convertResult(r);
}

cudaError_t CUDAInterceptor::memPrefetchAsync(const void *devPtr, size_t count, int dstDevice, cudaStream_t stream) {
  if (!initialized_ || !core::RuntimeEngine::instance().isInitialized())
    return cudaErrorNotInitialized;
  (void)stream; // CPU page fault prefetch is immediate.
  auto r = core::RuntimeEngine::instance()
               .memoryManagerForHandle(const_cast<void *>(devPtr))
               .memPrefetchAsync(devPtr, count, dstDevice);
  return convertResult(r);
}

cudaError_t CUDAInterceptor::free(void *devPtr) {
  if (!initialized_ || !core::RuntimeEngine::instance().isInitialized()) {
    auto err = init();
    if (err != cudaSuccess)
      return err;
  }
  if (!devPtr)
    return cudaSuccess; // cudaFree(NULL) is valid

  {   // of a launched graph, which left it to the program
    auto &graphs = *core::RuntimeEngine::instance().graphs();
    std::shared_ptr<core::GraphMemory> held;
    VGREResult r = VGREResult::SUCCESS;
    if (graphs.freeMemory(devPtr, r, held)) {
      if (r != VGREResult::SUCCESS) return convertResult(r);
      const auto err = deviceSynchronize();
      graphs.finishLaunch({held});
      return err == cudaErrorNotPermitted ? cudaSuccess : err;
    }
  }

  if (memPoolOf(devPtr)) {   // back to its pool, once the device is done with it
    const auto err = deviceSynchronize();
    return err && err != cudaErrorNotPermitted ? err : freeAsync(devPtr, 0);
  }
  {
    std::lock_guard<std::mutex> lock(contextMutex_);
    contextMemory_.erase(devPtr);
  }

  // What the device still does with the memory comes first.
  core::RuntimeEngine::instance().waitDevices();

  // Resolve the owning device: cudaFree must work regardless of which device is
  // current (the pointer may have been allocated under a different device).
  auto r = core::RuntimeEngine::instance().memoryManagerForHandle(devPtr).free(devPtr);
  cudaError_t err = convertResult(r);
  return err;
}

cudaError_t CUDAInterceptor::legacyTurn() {
  if (core::Scheduler::onWorkerThread()) return cudaSuccess;
  auto &engine = core::RuntimeEngine::instance();
  if (auto err = convertResult(engine.refuseCapture(0))) return err;   // it would follow the stream that captures
  engine.getScheduler().waitTurn(0);
  return cudaSuccess;
}

cudaError_t CUDAInterceptor::memcpy(void *dst, const void *src, size_t count,
                                    cudaMemcpyKind_t kind) {
  if (!initialized_ || !core::RuntimeEngine::instance().isInitialized()) {
    auto err = init();
    if (err != cudaSuccess)
      return err;
  }

  // CRITICAL: Validate memcpy parameters
  if (common::InputValidator::validateMemcpyParams(dst, src, count) != VGREResult::SUCCESS) {
    return cudaErrorInvalidValue;
  }

  if (auto err = legacyTurn()) return err;

  // Route to the MemoryManager owning the device-side pointer so copies work
  // regardless of the current device (multi-device correctness).
  auto &eng = core::RuntimeEngine::instance();
  VGREResult r;

  if (kind == cudaMemcpyDefault) {
    const bool toDevice = eng.memoryManagerForHandle(dst).isValidHandle(dst);
    const bool fromDevice = eng.memoryManagerForHandle(const_cast<void *>(src)).isValidHandle(const_cast<void *>(src));
    kind = toDevice ? (fromDevice ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice)
                    : (fromDevice ? cudaMemcpyDeviceToHost : cudaMemcpyHostToHost);
  }
  // Page-locked host memory is a device address too, but the copy is the host's.
  PinnedMemory pinned;
  const bool toDevice = (kind == cudaMemcpyHostToDevice || kind == cudaMemcpyDeviceToDevice) && !pinnedMemory(dst, pinned, count);
  const bool fromDevice = (kind == cudaMemcpyDeviceToHost || kind == cudaMemcpyDeviceToDevice) && !pinnedMemory(src, pinned, count);
  if (kind >= cudaMemcpyHostToHost && kind <= cudaMemcpyDeviceToDevice)
    kind = toDevice ? (fromDevice ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice)
                    : (fromDevice ? cudaMemcpyDeviceToHost : cudaMemcpyHostToHost);
  switch (kind) {
  case cudaMemcpyHostToDevice:
    r = eng.memoryManagerForHandle(dst).copyHostToDevice(
        const_cast<void *>(static_cast<const void *>(dst)), src, count);
    break;
  case cudaMemcpyDeviceToHost:
    r = eng.memoryManagerForHandle(const_cast<MemoryHandle>(src))
            .copyDeviceToHost(
                dst, const_cast<MemoryHandle>(static_cast<const void *>(src)),
                count);
    break;
  case cudaMemcpyDeviceToDevice:
    r = eng.memoryManagerForHandle(dst).copyDeviceToDevice(dst, const_cast<void *>(src), count,
                                                           &eng.memoryManagerForHandle(const_cast<void *>(src)));
    break;
  case cudaMemcpyHostToHost:
    core::residency::hostRange(src, count, false);
    core::residency::hostRange(dst, count, true);
    ::memcpy(dst, src, count);
    r = VGREResult::SUCCESS;
    break;
  default:
    return cudaErrorInvalidMemcpyDirection;
  }

  cudaError_t err = convertResult(r);
  return err;
}

cudaError_t CUDAInterceptor::memcpyAsync(void *dst, const void *src,
                                         size_t count, cudaMemcpyKind_t kind,
                                         cudaStream_t stream) {
  if (!initialized_ || !core::RuntimeEngine::instance().isInitialized()) {
    auto err = init();
    if (err != cudaSuccess)
      return err;
  }

  // CRITICAL: Validate memcpy parameters
  if (common::InputValidator::validateMemcpyParams(dst, src, count) != VGREResult::SUCCESS) {
    return cudaErrorInvalidValue;
  }

  if (kind < cudaMemcpyHostToHost || kind > cudaMemcpyDefault) return cudaErrorInvalidMemcpyDirection;

  // Check if this stream is currently capturing a graph
  if (core::RuntimeEngine::instance().isStreamCapturing(stream)) {
    GraphNode node;
    bool captured = false;
    if (auto err = copyNode(dst, src, count, kind, node)) return err;
    return convertResult(core::RuntimeEngine::instance().captureNode(stream, std::move(node), captured));
  }

  // In a stream callback the stream cannot get to the copy before the callback returns: copy now.
  if (core::Scheduler::onWorkerThread())
    return this->memcpy(dst, src, count, kind);

  // Out of the program's own memory the bytes leave before the call returns, so the program may
  // reuse it; a copy into it is done when the call returns. Page-locked memory waits for no one.
  std::shared_ptr<uint8_t> staged;
  const bool toDevice = onDevice(dst, count), fromDevice = onDevice(src, count);
  if (toDevice && !fromDevice && kind != cudaMemcpyDeviceToHost && kind != cudaMemcpyDeviceToDevice) {
    staged = stagingMemory(count);
    if (staged) ::memcpy(staged.get(), src, count);
  }
  const bool wait = !toDevice || (!fromDevice && !staged);
  return onStream(stream, [this, dst, src, count, kind, staged] {
    return this->memcpy(dst, staged ? staged.get() : src, count, kind);
  }, wait);
}

bool CUDAInterceptor::onDevice(const void *ptr, size_t bytes) {
  PointerInfo info;
  if (!pointerInfo(ptr, info)) return false;
  if (info.mapping)   // what cannot be accessed is an error the copy will find
    return bytes <= std::max(info.size, core::RuntimeEngine::instance().memoryManagerForHandle(const_cast<void *>(ptr))
                                            .accessibleBytes(ptr, false));
  return bytes <= info.size - static_cast<size_t>(static_cast<const uint8_t *>(ptr) - static_cast<const uint8_t *>(info.base));
}

std::shared_ptr<uint8_t> CUDAInterceptor::stagingMemory(size_t bytes) {
  return std::shared_ptr<uint8_t>(new (std::nothrow) uint8_t[bytes], std::default_delete<uint8_t[]>());
}

cudaError_t CUDAInterceptor::onStream(cudaStream_t stream, std::function<cudaError_t()> work, bool wait) {
  auto &engine = core::RuntimeEngine::instance();
  int priority = 0;
  (void)engine.getDevice().getStreamPriority(stream, priority);
  auto result = std::make_shared<cudaError_t>(cudaSuccess);
  auto done = engine.getScheduler().submitStreamTask(stream, [work = std::move(work), result] {
    *result = work();
    if (*result) VGRE_LOG_ERROR("CUDAInterceptor", "a copy on a stream failed: error " + std::to_string(*result));
  }, priority);
  // A scheduler that refuses the task has answered already.
  if (!wait && done.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return cudaSuccess;
  const auto r = done.get();
  return r == VGREResult::SUCCESS ? *result : convertResult(r);
}

cudaError_t CUDAInterceptor::memcpy2D(void *dst, size_t dpitch,
                                      const void *src, size_t spitch,
                                      size_t width, size_t height,
                                      cudaMemcpyKind_t kind) {
  core::PitchedCopy c;
  if (auto err = resolveCopy2D(dst, dpitch, src, spitch, width, height, kind, c)) return err;
  return copy(c);
}

cudaError_t CUDAInterceptor::memcpy2DAsync(void *dst, size_t dpitch,
                                           const void *src, size_t spitch,
                                           size_t width, size_t height,
                                           cudaMemcpyKind_t kind,
                                           cudaStream_t stream) {
  core::PitchedCopy c;
  if (auto err = resolveCopy2D(dst, dpitch, src, spitch, width, height, kind, c)) return err;
  cudaMemcpy3DParms p{};
  p.srcPtr = {const_cast<void *>(src), spitch, width, height};
  p.dstPtr = {dst, dpitch, width, height};
  p.extent = {width, height, 1};
  p.kind = kind;
  return copyAsync(c, stream, &p);
}

// ── Pitched copies ──────────────────────────────────────────────────────────
cudaError_t CUDAInterceptor::ensureInitialized() {
  return initialized_ && core::RuntimeEngine::instance().isInitialized() ? cudaSuccess : init();
}

cudaError_t CUDAInterceptor::resolveCopy(const CopySide &dst, const CopySide &src, size_t width, size_t height,
                                         size_t depth, core::PitchedCopy &out) {
  out = core::PitchedCopy{};
  out.width = width;
  out.height = height;
  out.depth = depth;
  // Nothing to copy is not an error, whatever the pointers are.
  if (width == 0 || height == 0 || depth == 0) return cudaSuccess;

  auto side = [&](const CopySide &s, uint8_t *&data, size_t &pitch, size_t &slice,
                  std::shared_ptr<const core::ArrayStorage> &storage) -> cudaError_t {
    if (s.array) {
      bool known = false;
      if (s.run) {   // height and depth are 1
        core::TextureManager::ArrayInfo info;
        auto &tm = core::TextureManager::instance();
        if (!tm.getCudaArrayInfo(s.array, info) || info.mipmapped) return cudaErrorInvalidResourceHandle;
        const size_t row = info.width * info.elementSize, rows = std::max<size_t>(info.height, 1);
        const bool inside = tm.arrayRegion(s.array, s.x, s.y, s.z, 1, 1, 1, data, pitch, slice, storage, known);
        return inside && width <= (rows - s.y) * row - s.x ? cudaSuccess : cudaErrorInvalidValue;
      }
      if (core::TextureManager::instance().arrayRegion(s.array, s.x, s.y, s.z, width, height, depth, data, pitch,
                                                       slice, storage, known))
        return cudaSuccess;
      return known ? cudaErrorInvalidValue : cudaErrorInvalidResourceHandle;
    }
    if (!s.ptr) return cudaErrorInvalidValue;
    pitch = s.pitch ? s.pitch : s.x + width;
    if ((height > 1 || depth > 1) && pitch < s.x + width) return cudaErrorInvalidPitchValue;
    const size_t rows = s.rows ? s.rows : s.y + height;
    if (depth > 1 && rows < s.y + height) return cudaErrorInvalidValue;
    slice = pitch * rows;
    data = static_cast<uint8_t *>(s.ptr) + s.z * slice + s.y * pitch + s.x;
    // the allocation has to hold it all
    const auto &memory = core::RuntimeEngine::instance().memoryManagerForHandle(data);
    if (memory.isValidHandle(data)) {
      const size_t span = (depth - 1) * slice + (height - 1) * pitch + width;
      if (span > memory.accessibleBytes(data, &s == &dst)) return cudaErrorInvalidValue;
    } else if (s.device) {
      PinnedMemory pinned;      // page-locked host memory is a device address too
      if (!pinnedMemory(data, pinned, (depth - 1) * slice + (height - 1) * pitch + width)) return cudaErrorInvalidValue;
    }
    return cudaSuccess;
  };
  uint8_t *from = nullptr;
  if (auto err = side(src, from, out.srcPitch, out.srcSlice, out.srcStorage)) return err;
  out.src = from;
  return side(dst, out.dst, out.dstPitch, out.dstSlice, out.dstStorage);
}

cudaError_t CUDAInterceptor::resolveCopy2D(void *dst, size_t dpitch, const void *src, size_t spitch, size_t width,
                                           size_t height, cudaMemcpyKind_t kind, core::PitchedCopy &out) {
  if (auto err = ensureInitialized()) return err;
  if (kind < cudaMemcpyHostToHost || kind > cudaMemcpyDefault) return cudaErrorInvalidMemcpyDirection;
  CopySide from, to;
  from.ptr = const_cast<void *>(src);
  from.pitch = spitch;
  from.device = kind == cudaMemcpyDeviceToHost || kind == cudaMemcpyDeviceToDevice;
  to.ptr = dst;
  to.pitch = dpitch;
  to.device = kind == cudaMemcpyHostToDevice || kind == cudaMemcpyDeviceToDevice;
  return resolveCopy(to, from, width, height, 1, out);
}

cudaError_t CUDAInterceptor::resolveCopy(const cudaMemcpy3DParms *p, core::PitchedCopy &out) {
  if (!p) return cudaErrorInvalidValue;
  if (auto err = ensureInitialized()) return err;
  if (p->kind < cudaMemcpyHostToHost || p->kind > cudaMemcpyDefault) return cudaErrorInvalidMemcpyDirection;
  // each side is an array or a pointer
  if ((p->srcArray != 0) == (p->srcPtr.ptr != nullptr) || (p->dstArray != 0) == (p->dstPtr.ptr != nullptr))
    return cudaErrorInvalidValue;

  // The extent and an array's position count the array's elements; without an array, bytes.
  size_t element = 0;
  for (cudaArray_t a : {p->srcArray, p->dstArray}) {
    core::TextureManager::ArrayInfo info;
    if (!a) continue;
    if (!core::TextureManager::instance().getCudaArrayInfo(a, info)) return cudaErrorInvalidResourceHandle;
    if (element && element != info.elementSize) return cudaErrorInvalidValue;
    element = info.elementSize;
  }
  if (!element) element = 1;
  auto side = [&](cudaArray_t array, const cudaPitchedPtr &ptr, const cudaPos &pos, bool device) {
    CopySide s;
    s.array = array;
    s.ptr = ptr.ptr;
    s.pitch = ptr.pitch;
    s.rows = ptr.ysize;
    s.x = array ? pos.x * element : pos.x;
    s.y = pos.y;
    s.z = pos.z;
    s.device = device;
    return s;
  };
  const bool toDevice = p->kind == cudaMemcpyHostToDevice || p->kind == cudaMemcpyDeviceToDevice;
  const bool fromDevice = p->kind == cudaMemcpyDeviceToHost || p->kind == cudaMemcpyDeviceToDevice;
  return resolveCopy(side(p->dstArray, p->dstPtr, p->dstPos, toDevice),
                     side(p->srcArray, p->srcPtr, p->srcPos, fromDevice), p->extent.width * element, p->extent.height,
                     p->extent.depth, out);
}

cudaError_t CUDAInterceptor::copySides(CopySide dst, CopySide src, size_t width, size_t height, cudaMemcpyKind_t kind,
                                       const cudaStream_t *stream) {
  if (auto err = ensureInitialized()) return err;
  if (kind < cudaMemcpyHostToHost || kind > cudaMemcpyDefault) return cudaErrorInvalidMemcpyDirection;
  src.device = !src.array && (kind == cudaMemcpyDeviceToHost || kind == cudaMemcpyDeviceToDevice);
  dst.device = !dst.array && (kind == cudaMemcpyHostToDevice || kind == cudaMemcpyDeviceToDevice);
  core::PitchedCopy c;
  if (auto err = resolveCopy(dst, src, width, height, 1, c)) return err;
  return stream ? copyAsync(c, *stream) : copy(c);
}

cudaError_t CUDAInterceptor::copy(const core::PitchedCopy &c) {
  if (auto err = legacyTurn()) return err;
  const auto start = std::chrono::steady_clock::now();
  c.run();
  const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  if (ms > 0.0 && c.bytes()) core::RuntimeEngine::instance().getMemoryManager().recordMemoryBandwidth(c.bytes(), ms);
  return cudaSuccess;
}

cudaError_t CUDAInterceptor::copyAsync(const core::PitchedCopy &c, cudaStream_t stream, const cudaMemcpy3DParms *params) {
  if (auto err = ensureInitialized()) return err;
  if (c.bytes() == 0) return cudaSuccess;
  auto &engine = core::RuntimeEngine::instance();
  if (engine.isStreamCapturing(stream)) {
    GraphNode node;
    bool captured = false;
    node.type = GraphNodeType::MEMCPY;
    node.pitched.copy = std::make_shared<core::PitchedCopy>(c);
    if (params) node.pitched.params = *params;
    node.dst = c.dst;
    node.src = const_cast<uint8_t *>(c.src);
    node.count = c.bytes();
    return convertResult(engine.captureNode(stream, std::move(node), captured));
  }
  // In a stream callback the stream cannot get to the copy before the callback returns: copy now.
  if (core::Scheduler::onWorkerThread()) return copy(c);
  // As memcpyAsync: the program's own memory is read before the call returns, or waited for.
  const auto end = [](size_t pitch, size_t slice, const core::PitchedCopy &p) {
    return (p.depth - 1) * slice + (p.height - 1) * pitch + p.width;
  };
  const bool toDevice = c.dstStorage || onDevice(c.dst, end(c.dstPitch, c.dstSlice, c));
  const bool fromDevice = c.srcStorage || onDevice(c.src, end(c.srcPitch, c.srcSlice, c));
  core::PitchedCopy work = c;
  std::shared_ptr<uint8_t> staged;
  if (toDevice && !fromDevice && (staged = stagingMemory(c.bytes()))) {
    work.dst = staged.get();
    work.dstStorage = nullptr;
    work.dstPitch = c.width;
    work.dstSlice = c.width * c.height;
    work.run();
    work = c;
    work.src = staged.get();
    work.srcPitch = c.width;
    work.srcSlice = c.width * c.height;
  }
  return onStream(stream, [this, work, staged] { return copy(work); }, !toDevice || (!fromDevice && !staged));
}

cudaError_t CUDAInterceptor::memcpy3D(const cudaMemcpy3DParms *p) {
  core::PitchedCopy c;
  if (auto err = resolveCopy(p, c)) return err;
  return copy(c);
}

cudaError_t CUDAInterceptor::memcpy3DAsync(const cudaMemcpy3DParms *p, cudaStream_t stream) {
  core::PitchedCopy c;
  if (auto err = resolveCopy(p, c)) return err;
  return copyAsync(c, stream, p);
}

cudaError_t CUDAInterceptor::memcpyBatchAsync(void **dstPtr, const void **srcPtr,
                                               size_t *size, size_t count,
                                               cudaMemcpyKind_t kind,
                                               cudaStream_t stream) {
  if (!dstPtr || !srcPtr || !size || count == 0)
    return cudaErrorInvalidValue;
  for (size_t i = 0; i < count; ++i)
    if (auto err = memcpyAsync(dstPtr[i], srcPtr[i], size[i], kind, stream)) return err;
  return cudaSuccess;
}

cudaError_t CUDAInterceptor::memcpyPeer(void *dst, int dstDevice,
                                        const void *src, int srcDevice,
                                        size_t count) {
  if (!dst || !src || count == 0) return cudaErrorInvalidValue;
  // In VGRE all virtual devices share the same host address space.
  // Verify both device IDs are in-range, then route through the P2P copy path
  // in MemoryManager which handles cross-NUMA placement correctly.
  auto& engine = core::RuntimeEngine::instance();
  int devCount = engine.getDeviceCount();
  if (dstDevice < 0 || dstDevice >= devCount ||
      srcDevice < 0 || srcDevice >= devCount)
    return cudaErrorInvalidDevice;

  if (auto err = legacyTurn()) return err;
  auto& mm = engine.memoryManagerForHandle(dst);
  // P2P: copy data and then advise the memory manager about the destination device.
  VGREResult r = mm.copyDeviceToDevice(dst, const_cast<void*>(src), count, &engine.memoryManagerForHandle(const_cast<void*>(src)));
  if (r != VGREResult::SUCCESS) return convertResult(r);
  // cudaMemAdviseSetPreferredLocation = 3 (matches CUDA enum value).
  if (dstDevice != srcDevice)
    mm.memAdvise(dst, count, 3 /* SetPreferredLocation */, dstDevice);
  return cudaSuccess;
}

cudaError_t CUDAInterceptor::memcpyPeerAsync(void *dst, int dstDevice,
                                             const void *src, int srcDevice,
                                             size_t count,
                                             cudaStream_t stream) {
  if (!dst || !src || count == 0) return cudaErrorInvalidValue;
  auto& engine = core::RuntimeEngine::instance();
  int devCount = engine.getDeviceCount();
  if (dstDevice < 0 || dstDevice >= devCount ||
      srcDevice < 0 || srcDevice >= devCount)
    return cudaErrorInvalidDevice;

  // Every device's memory is the process's: a copy like any other, also in a capture.
  return memcpyAsync(dst, src, count, cudaMemcpyDeviceToDevice, stream);
}

cudaError_t CUDAInterceptor::fill(const Fill &f, bool async, cudaStream_t stream) {
  if (auto err = ensureInitialized()) return err;
  if (!f.ptr) return cudaErrorInvalidValue;
  if (f.width == 0 || f.height == 0 || f.depth == 0) return cudaSuccess;
  // the bytes from the first to the last; `fits` is false if a size_t cannot count them
  bool fits = f.elementSize != 0;
  const auto times = [&fits](size_t a, size_t b) { return !b || a <= SIZE_MAX / b ? a * b : (fits = false, size_t{0}); };
  const auto plus = [&fits](size_t a, size_t b) { return a <= SIZE_MAX - b ? a + b : (fits = false, size_t{0}); };
  const size_t row = times(f.width, f.elementSize);
  const size_t bytes = plus(plus(times(f.depth - 1, f.slice), times(f.height - 1, f.pitch)), row);
  if (!fits || (f.height > 1 && f.pitch < row) || reinterpret_cast<uintptr_t>(f.ptr) % f.elementSize ||
      (f.height > 1 && f.pitch % f.elementSize) || (f.depth > 1 && f.slice % f.elementSize))
    return cudaErrorInvalidValue;

  // The memory may be of any device, and page-locked host memory is a device address too.
  PinnedMemory pinned;
  const auto &memory = core::RuntimeEngine::instance().memoryManagerForHandle(f.ptr);
  if (memory.isValidHandle(f.ptr)) {
    if (bytes > memory.accessibleBytes(f.ptr, true)) return cudaErrorInvalidValue;
  } else if (!pinnedMemory(f.ptr, pinned, bytes)) {
    return cudaErrorInvalidValue;
  }

  auto write = [f, bytes] {
    core::residency::hostRange(f.ptr, bytes, true);   // CUDA's rule: the GPU copy is stale now
    const unsigned int byte = f.value & 0xFFu;
    const unsigned int mask = f.elementSize >= 4 ? ~0u : (1u << (8 * f.elementSize)) - 1;
    const bool sameBytes = ((byte * 0x01010101u) & mask) == (f.value & mask);
    for (size_t z = 0; z < f.depth; ++z)
      for (size_t y = 0; y < f.height; ++y) {
        auto *line = static_cast<uint8_t *>(f.ptr) + z * f.slice + y * f.pitch;
        if (sameBytes) ::memset(line, static_cast<int>(byte), f.width * f.elementSize);
        else if (f.elementSize == 2) std::fill_n(reinterpret_cast<uint16_t *>(line), f.width, static_cast<uint16_t>(f.value));
        else std::fill_n(reinterpret_cast<uint32_t *>(line), f.width, f.value);
      }
  };
  if (!async) {
    if (auto err = legacyTurn()) return err;
    write();
    return cudaSuccess;
  }
  GraphNode node;
  node.type = GraphNodeType::MEMSET;
  node.dst = f.ptr;
  node.memsetValue = f.value;
  node.memsetElement = static_cast<unsigned int>(f.elementSize);
  node.memsetPitch = f.pitch;
  node.memsetWidth = f.width;
  node.memsetHeight = f.height;
  node.memsetDepth = f.depth;
  node.memsetSlice = f.slice;
  return captureOrRun(stream, std::move(node), write);
}

cudaError_t CUDAInterceptor::memset(void *devPtr, int value, size_t count) {
  return count == 0 ? cudaErrorInvalidValue : fill({devPtr, count, count, static_cast<unsigned char>(value), 1, count});
}

cudaError_t CUDAInterceptor::memsetAsync(void *devPtr, int value, size_t count, cudaStream_t stream) {
  return count == 0 ? cudaErrorInvalidValue
                    : fill({devPtr, count, count, static_cast<unsigned char>(value), 1, count}, true, stream);
}

cudaError_t CUDAInterceptor::mallocPitch(void **devPtr, size_t *pitch,
                                         size_t width, size_t height) {
  if (!devPtr || !pitch || width == 0 || height == 0)
    return cudaErrorInvalidValue;

  const size_t align = 256;
  size_t rowPitch = (width + (align - 1)) & ~(align - 1);
  size_t total = rowPitch * height;
  auto err = malloc(devPtr, total);
  if (err != cudaSuccess)
    return err;
  *pitch = rowPitch;
  return cudaSuccess;
}

cudaError_t CUDAInterceptor::hostAlloc(void **pHost, size_t size,
                                       unsigned int flags) {
  if (!pHost || size == 0)
    return cudaErrorInvalidValue;
  if (auto err = useDevice()) return err;
#if defined(_WIN32)
  void *ptr = _aligned_malloc(((size + 63) / 64) * 64, 64);
#else
  void *ptr = std::aligned_alloc(64, ((size + 63) / 64) * 64);
#endif
  if (!ptr)
    return cudaErrorMemoryAllocation;
  ::memset(ptr, 0, size);
  *pHost = ptr;
  int device = 0;
  (void)getDevice(&device);
  std::lock_guard<std::mutex> lk(pinnedMutex_);
  pinned_[reinterpret_cast<uintptr_t>(ptr)] = {ptr, size, flags, device, currentContext(), core::MemoryManager::nextSerial(), false};
  return cudaSuccess;
}

cudaError_t CUDAInterceptor::freeHost(void *pHost) {
  if (!pHost)
    return cudaSuccess;
  {
    std::lock_guard<std::mutex> lk(pinnedMutex_);
    const auto it = pinned_.find(reinterpret_cast<uintptr_t>(pHost));
    if (it == pinned_.end() || it->second.registered) return cudaErrorInvalidValue;   // not hostAlloc's
    pinned_.erase(it);
  }
  core::RuntimeEngine::instance().waitDevices();   // a copy may still use it
#if defined(_WIN32)
  _aligned_free(pHost);
#else
  std::free(pHost);
#endif
  return cudaSuccess;
}

cudaError_t CUDAInterceptor::hostRegister(void *pHost, size_t size,
                                          unsigned int flags) {
  if (!pHost || size == 0) return cudaErrorInvalidValue;
  if (auto err = useDevice()) return err;
  int device = 0;
  (void)getDevice(&device);
  {
    std::lock_guard<std::mutex> lk(pinnedMutex_);
    const uintptr_t at = reinterpret_cast<uintptr_t>(pHost);
    if (size > UINTPTR_MAX - at) return cudaErrorInvalidValue;
    const auto next = pinned_.lower_bound(at + size);      // the first range that starts after it
    if (next != pinned_.begin()) {
      const auto &before = *std::prev(next);
      if (before.first + before.second.size > at) return cudaErrorHostMemoryAlreadyRegistered;
    }
    pinned_[at] = {pHost, size, flags, device, currentContext(), core::MemoryManager::nextSerial(), true};
  }
#if defined(_WIN32)
  // Windows: VirtualLock pins pages (requires SeLockMemoryPrivilege or small sizes)
  if (!VirtualLock(pHost, size)) {
    // VirtualLock can fail for large buffers or insufficient privilege;
    // downgrade silently — UVM semantics still hold via SIGSEGV handler.
    VGRE_LOG_WARN("CUDAInterceptor",
        "cudaHostRegister: VirtualLock failed (size=" + std::to_string(size) +
        ") — memory is NOT page-locked; this may affect DMA performance");
  }
#elif defined(__linux__) || defined(__APPLE__)
  if (mlock(pHost, size) != 0) {
    VGRE_LOG_WARN("CUDAInterceptor",
        "cudaHostRegister: mlock failed (size=" + std::to_string(size) +
        ", errno=" + std::to_string(errno) + ") — memory is NOT page-locked");
  }
#endif
  return cudaSuccess;
}

cudaError_t CUDAInterceptor::hostUnregister(void *pHost) {
  if (!pHost) return cudaErrorInvalidValue;
  size_t size = 0;
  {
    std::lock_guard<std::mutex> lk(pinnedMutex_);
    const auto it = pinned_.find(reinterpret_cast<uintptr_t>(pHost));
    if (it == pinned_.end() || !it->second.registered) return cudaErrorHostMemoryNotRegistered;
    size = it->second.size;
    pinned_.erase(it);
  }
  // Fails, harmlessly, if the pages could not be locked.
#if defined(_WIN32)
  VirtualUnlock(pHost, size);
#elif defined(__linux__) || defined(__APPLE__)
  (void)munlock(pHost, size);
#else
  (void)size;
#endif
  return cudaSuccess;
}

bool CUDAInterceptor::pinnedMemory(const void *p, PinnedMemory &out, size_t bytes) const {
  const uintptr_t at = reinterpret_cast<uintptr_t>(p);
  std::lock_guard<std::mutex> lk(pinnedMutex_);
  auto it = pinned_.upper_bound(at);
  if (it == pinned_.begin()) return false;
  --it;
  const size_t offset = at - it->first;
  if (offset >= it->second.size || bytes > it->second.size - offset) return false;
  out = it->second;
  return true;
}

cudaError_t CUDAInterceptor::hostGetDevicePointer(void **pDevice, void *pHost) {
  if (!pDevice || !pHost) return cudaErrorInvalidValue;
  if (auto err = ensureInitialized()) return err;
  PinnedMemory pinned;
  // managed memory has one address as well
  if (!pinnedMemory(pHost, pinned) && !core::RuntimeEngine::instance().memoryManagerForHandle(pHost).isValidHandle(pHost))
    return cudaErrorInvalidValue;
  *pDevice = pHost;
  return cudaSuccess;
}

cudaError_t CUDAInterceptor::hostGetFlags(unsigned int *pFlags, void *pHost) {
  PinnedMemory pinned;
  if (!pFlags || !pinnedMemory(pHost, pinned)) return cudaErrorInvalidValue;
  *pFlags = pinned.flags;
  return cudaSuccess;
}

// ── Arrays ──────────────────────────────────────────────────────────────────
cudaError_t CUDAInterceptor::channelFormat(const cudaChannelFormatDesc &cd, core::TextureElementType &type,
                                           size_t &elementSize, bool &normalized) {
  using ET = core::TextureElementType;
  const int bits = cd.x;
  int channels = 0;
  if (cd.w) channels = cd.y == bits && cd.z == bits && cd.w == bits ? 4 : 0;
  else if (cd.z) channels = 0;
  else channels = cd.y ? (cd.y == bits ? 2 : 0) : 1;
  if (channels == 0 || (bits != 8 && bits != 16 && bits != 32)) return cudaErrorInvalidChannelDescriptor;
  elementSize = static_cast<size_t>(channels) * static_cast<size_t>(bits) / 8;
  normalized = false;
  switch (cd.f) {
  case cudaChannelFormatKindSigned:
    type = bits == 8 ? ET::INT8 : bits == 16 ? ET::INT16 : ET::INT32;
    return cudaSuccess;
  case cudaChannelFormatKindUnsigned:
    type = bits == 8 ? ET::UINT8 : bits == 16 ? ET::UINT16 : ET::UINT32;
    return cudaSuccess;
  case cudaChannelFormatKindFloat:
    type = bits == 16 ? ET::FP16 : ET::FLOAT32;
    return bits == 8 ? cudaErrorInvalidChannelDescriptor : cudaSuccess;
  default: break;
  }
  // the normalized-integer kinds name their size and channel count
  if (cd.f < cudaChannelFormatKindUnsignedNormalized8X1 || cd.f > cudaChannelFormatKindSignedNormalized16X1 + 2)
    return cudaErrorInvalidChannelDescriptor;
  const int which = cd.f - cudaChannelFormatKindUnsignedNormalized8X1;
  const bool wide = (which / 3) % 2 == 1, isSigned = which / 6 == 1;
  if (bits != (wide ? 16 : 8) || channels != 1 << (which % 3)) return cudaErrorInvalidChannelDescriptor;
  type = isSigned ? (wide ? ET::INT16 : ET::INT8) : (wide ? ET::UINT16 : ET::UINT8);
  normalized = true;
  return cudaSuccess;
}

cudaChannelFormatDesc CUDAInterceptor::channelDesc(const core::TextureManager::ArrayInfo &array) {
  using ET = core::TextureElementType;
  const int bits = static_cast<int>(core::elementTypeBytes(array.elementType)) * 8;
  const int channels = static_cast<int>(array.elementSize) * 8 / bits;
  cudaChannelFormatDesc d = {bits, channels > 1 ? bits : 0, channels > 2 ? bits : 0, channels > 3 ? bits : 0, 0};
  const ET t = array.elementType;
  const bool isFloat = t == ET::FP16 || t == ET::FLOAT32 || t == ET::FLOAT64;
  const bool isSigned = t == ET::INT8 || t == ET::INT16 || t == ET::INT32;
  d.f = isFloat ? cudaChannelFormatKindFloat : isSigned ? cudaChannelFormatKindSigned : cudaChannelFormatKindUnsigned;
  if (array.normalized)
    d.f = (isSigned ? (bits == 16 ? cudaChannelFormatKindSignedNormalized16X1 : cudaChannelFormatKindSignedNormalized8X1)
                    : (bits == 16 ? cudaChannelFormatKindUnsignedNormalized16X1 : cudaChannelFormatKindUnsignedNormalized8X1)) +
          (channels == 4 ? 2 : channels - 1);
  return d;
}

cudaError_t CUDAInterceptor::createArray(cudaArray_t *array, const cudaChannelFormatDesc &desc, cudaExtent extent,
                                         unsigned int numLevels, bool mipmapped, unsigned int flags, void *memory,
                                         size_t memoryBytes, std::shared_ptr<void> keep) {
  if (auto err = ensureInitialized()) return err;
  if (!array || extent.width == 0) return cudaErrorInvalidValue;
  constexpr unsigned known = cudaArrayLayered | cudaArraySurfaceLoadStore | cudaArrayCubemap | cudaArrayTextureGather |
                             cudaArrayColorAttachment | cudaArraySparse | cudaArrayDeferredMapping;
  if (flags & ~known) return cudaErrorInvalidValue;
  // Their memory would be mapped tile by tile, or later, with cuMemMapArrayAsync.
  if (flags & (cudaArraySparse | cudaArrayDeferredMapping)) return cudaErrorNotSupported;

  core::TextureManager::ArrayInfo info;
  if (auto err = channelFormat(desc, info.elementType, info.elementSize, info.normalized)) return err;
  const bool layered = (flags & cudaArrayLayered) != 0, cube = (flags & cudaArrayCubemap) != 0;
  if (cube) {
    // six square faces; a layered one is whole cubes
    if (extent.width != extent.height || (layered ? extent.depth == 0 || extent.depth % 6 != 0 : extent.depth != 6))
      return cudaErrorInvalidValue;
  } else if (layered ? extent.depth == 0 : extent.depth != 0 && extent.height == 0) {
    return cudaErrorInvalidValue;
  }
  if ((flags & cudaArrayTextureGather) && (extent.height == 0 || (extent.depth != 0 && !layered && !cube)))
    return cudaErrorInvalidValue;   // 2-D only
  info.width = extent.width;
  info.height = extent.height;
  if (layered || cube) {
    if (extent.depth > 0xffffffffu) return cudaErrorInvalidValue;
    info.layers = static_cast<unsigned>(extent.depth);
  } else {
    info.depth = extent.depth;
  }
  info.levels = mipmapped ? std::max(numLevels, 1u) : 1;
  info.mipmapped = mipmapped;
  info.flags = flags;
  core::TextureDescriptor td;
  td.elementType = info.elementType;
  core::TextureId id = 0;
  const auto r = core::TextureManager::instance().createArray(id, info, td, memory, memoryBytes, std::move(keep));
  if (r == VGREResult::SUCCESS) *array = id;
  return convertResult(r);
}

cudaError_t CUDAInterceptor::mallocArray(cudaArray_t *array, const cudaChannelFormatDesc *desc, size_t width,
                                         size_t height, unsigned int flags) {
  if (!desc || (flags & (cudaArrayLayered | cudaArrayCubemap))) return cudaErrorInvalidValue;
  return createArray(array, *desc, {width, height, 0}, 1, false, flags);
}

cudaError_t CUDAInterceptor::malloc3DArray(cudaArray_t *array, const cudaChannelFormatDesc *desc, cudaExtent extent,
                                           unsigned int flags) {
  if (!desc) return cudaErrorInvalidValue;
  return createArray(array, *desc, extent, 1, false, flags);
}

cudaError_t CUDAInterceptor::mallocMipmappedArray(cudaArray_t *array, const cudaChannelFormatDesc *desc,
                                                  cudaExtent extent, unsigned int numLevels, unsigned int flags) {
  if (!desc) return cudaErrorInvalidValue;
  return createArray(array, *desc, extent, numLevels, true, flags);
}

// ── Texture/Surface Memory API ──────────────────────────────────────────
bool CUDAInterceptor::viewFormat(CUresourceViewFormat format, core::TextureElementType &type, unsigned &channels) {
  using ET = core::TextureElementType;
  static const ET types[] = {ET::UINT8, ET::INT8, ET::UINT16, ET::INT16, ET::UINT32, ET::INT32, ET::FP16, ET::FLOAT32};
  if (format < CU_RES_VIEW_FORMAT_UINT_8X1 || format > CU_RES_VIEW_FORMAT_FLOAT_32X4) return false;
  const int which = format - CU_RES_VIEW_FORMAT_UINT_8X1;
  type = types[which / 3];
  channels = 1u << (which % 3);
  return true;
}

cudaError_t CUDAInterceptor::newTextureObject(
    cudaTextureObject_t *pTexObject, const cudaResourceDesc *pResDesc,
    const cudaTextureDesc *pTexDesc, const void *pResViewDesc) {
  if (auto err = ensureInitialized()) return err;
  if (!pTexObject || !pResDesc || !pTexDesc) return cudaErrorInvalidValue;
  auto &tm = core::TextureManager::instance();
  using ET = core::TextureElementType;
  using AM = core::TextureAddressMode;

  // ── The elements ───────────────────────────────────────────────────────
  const int resType = pResDesc->resType;
  const bool overArray = resType == cudaResourceTypeArray || resType == cudaResourceTypeMipmappedArray;
  if (resType < cudaResourceTypeArray || resType > cudaResourceTypePitch2D) return cudaErrorInvalidValue;
  if (pResViewDesc && !overArray) return cudaErrorInvalidValue;   // a view is of an array
  const auto &res = pResDesc->res;
  core::TextureManager::ArrayInfo info;
  if (overArray) {
    const cudaArray_t array = resType == cudaResourceTypeArray ? res.array.array : res.mipmap.mipmap;
    if (!array) return cudaErrorInvalidValue;
    if (!tm.getCudaArrayInfo(array, info) || info.mipmapped != (resType == cudaResourceTypeMipmappedArray))
      return cudaErrorInvalidResourceHandle;
  } else if (auto err = channelFormat(resType == cudaResourceTypeLinear ? res.linear.desc : res.pitch2D.desc,
                                      info.elementType, info.elementSize, info.normalized)) {
    return err;
  }

  core::ResourceViewDescriptor view;
  if (pResViewDesc) {
    const auto &v = *static_cast<const CUDA_RESOURCE_VIEW_DESC *>(pResViewDesc);
    if (v.format == CU_RES_VIEW_FORMAT_NONE) {
      view.format = info.elementType;
      view.channels = static_cast<unsigned>(info.elementSize / core::elementTypeBytes(info.elementType));
    } else if (!viewFormat(v.format, view.format, view.channels)) {
      return v.format <= CU_RES_VIEW_FORMAT_UNSIGNED_BC7 ? cudaErrorNotSupported : cudaErrorInvalidValue;
    }
    view.width = v.width;
    view.height = v.height;
    view.depth = v.depth;
    view.firstMipmapLevel = v.firstMipmapLevel;
    view.lastMipmapLevel = v.lastMipmapLevel;
    view.firstLayer = v.firstLayer;
    view.lastLayer = v.lastLayer;
    info.elementType = view.format;
  }

  // ── How they are sampled ───────────────────────────────────────────────
  core::TextureDescriptor desc;
  desc.elementType = info.elementType;
  const ET t = info.elementType;
  const bool smallInteger = t == ET::UINT8 || t == ET::INT8 || t == ET::UINT16 || t == ET::INT16;
  desc.normalizedRead = smallInteger && (pTexDesc->readMode == 1 || info.normalized);
  desc.srgbDecode = pTexDesc->sRGB != 0 && t == ET::UINT8 && desc.normalizedRead;
  desc.normalizedCoords = pTexDesc->normalizedCoords != 0;
  desc.maxAnisotropy = std::min(std::max(pTexDesc->maxAnisotropy, 1u), 16u);
  desc.borderColor = pTexDesc->borderColor[0];
  desc.perChannelBorder = true;
  for (int c = 0; c < 3; ++c) desc.borderRest[c] = pTexDesc->borderColor[c + 1];
  desc.mipLinear = pTexDesc->mipmapFilterMode == 1;
  desc.mipBias = pTexDesc->mipmapLevelBias;
  desc.mipMin = pTexDesc->minMipmapLevelClamp;
  desc.mipMax = pTexDesc->maxMipmapLevelClamp;

  if (resType == cudaResourceTypeLinear) {
    // fetched by element index, never filtered: 0 outside
    desc.addressMode = AM::BORDER;
    desc.borderColor = 0.0f;
    desc.perChannelBorder = false;
    desc.normalizedCoords = false;
    if (!res.linear.devPtr || res.linear.sizeInBytes < info.elementSize) return cudaErrorInvalidValue;
    return convertResult(tm.createTexture(*pTexObject, res.linear.devPtr, res.linear.sizeInBytes / info.elementSize, 1,
                                          info.elementSize, desc));
  }
  if (pTexDesc->filterMode == 1) {
    // only numbers can be blended
    if (t != ET::FLOAT32 && t != ET::FP16 && !desc.normalizedRead) return cudaErrorInvalidFilterSetting;
    desc.filterMode = core::TextureFilterMode::LINEAR;
  }
  AM modes[3];
  for (int d = 0; d < 3; ++d) {
    static const AM kModes[4] = {AM::WRAP, AM::CLAMP, AM::MIRROR, AM::BORDER};
    if (pTexDesc->addressMode[d] < 0 || pTexDesc->addressMode[d] > 3) return cudaErrorInvalidValue;
    modes[d] = kModes[pTexDesc->addressMode[d]];
    // repeating patterns need coordinates in [0, 1)
    if (!desc.normalizedCoords && (modes[d] == AM::WRAP || modes[d] == AM::MIRROR)) modes[d] = AM::CLAMP;
  }
  const int dims = resType == cudaResourceTypePitch2D || info.height ? (info.depth ? 3 : 2) : 1;
  desc.addressMode = modes[0];
  desc.perDimension = true;
  for (int d = 1; d < 3; ++d) desc.addressYZ[d - 1] = d < dims ? modes[d] : modes[0];

  if (resType == cudaResourceTypePitch2D) {
    const auto &p = res.pitch2D;
    if (!p.devPtr || p.width == 0 || p.height == 0) return cudaErrorInvalidValue;
    if (p.pitchInBytes < p.width * info.elementSize) return cudaErrorInvalidPitchValue;
    return convertResult(tm.createTexture(*pTexObject, p.devPtr, p.width, p.height, info.elementSize, desc, 1, p.pitchInBytes));
  }
  return convertResult(tm.createArrayTexture(*pTexObject,
                                             resType == cudaResourceTypeArray ? res.array.array : res.mipmap.mipmap, desc,
                                             pResViewDesc ? &view : nullptr));
}

cudaError_t CUDAInterceptor::createTextureObject(cudaTextureObject_t *pTexObject, const cudaResourceDesc *pResDesc,
                                                 const cudaTextureDesc *pTexDesc, const void *pResViewDesc) {
  if (auto err = newTextureObject(pTexObject, pResDesc, pTexDesc, pResViewDesc)) return err;
  ObjectDescs d;
  d.res = *pResDesc;
  d.tex = *pTexDesc;
  d.hasView = pResViewDesc != nullptr;
  if (d.hasView) std::memcpy(&d.view, pResViewDesc, offsetof(CUDA_RESOURCE_VIEW_DESC, reserved));
  std::lock_guard<std::mutex> lock(objectDescsMutex_);
  textureDescs_[*pTexObject] = d;
  return cudaSuccess;
}

bool CUDAInterceptor::textureObjectDescs(cudaTextureObject_t object, ObjectDescs &out) {
  std::lock_guard<std::mutex> lock(objectDescsMutex_);
  auto it = textureDescs_.find(object);
  if (it == textureDescs_.end()) return false;
  out = it->second;
  return true;
}

bool CUDAInterceptor::surfaceObjectDescs(cudaSurfaceObject_t object, ObjectDescs &out) {
  std::lock_guard<std::mutex> lock(objectDescsMutex_);
  auto it = surfaceDescs_.find(object);
  if (it == surfaceDescs_.end()) return false;
  out = it->second;
  return true;
}

cudaError_t
CUDAInterceptor::destroyTextureObject(cudaTextureObject_t texObject) {
  if (!initialized_ || !core::RuntimeEngine::instance().isInitialized()) {
    auto err = init();
    if (err != cudaSuccess)
      return err;
  }

  if (texObject == 0) return cudaSuccess;
  std::lock_guard<std::mutex> lock(objectDescsMutex_);
  // (an array has an id of the same kind, which is not a texture object's)
  if (!textureDescs_.erase(texObject)) return cudaErrorInvalidResourceHandle;
  return convertResult(core::TextureManager::instance().destroyTexture(texObject));
}

cudaError_t CUDAInterceptor::createSurfaceObject(cudaSurfaceObject_t *pSurfObject,
                                                const cudaResourceDesc *pResDesc) {
  if (!initialized_ || !core::RuntimeEngine::instance().isInitialized()) {
    auto err = init();
    if (err != cudaSuccess)
      return err;
  }
  if (!pSurfObject || !pResDesc)
    return cudaErrorInvalidValue;

  // a surface is over an array that was made for it
  if (pResDesc->resType != cudaResourceTypeArray || !pResDesc->res.array.array) return cudaErrorInvalidValue;
  core::TextureManager::ArrayInfo info;
  if (!core::TextureManager::instance().getCudaArrayInfo(pResDesc->res.array.array, info))
    return cudaErrorInvalidResourceHandle;
  if (!(info.flags & cudaArraySurfaceLoadStore)) return cudaErrorInvalidValue;
  const auto r = core::TextureManager::instance().createArraySurface(*pSurfObject, pResDesc->res.array.array);
  if (r == VGREResult::SUCCESS) {
    std::lock_guard<std::mutex> lock(objectDescsMutex_);
    surfaceDescs_[*pSurfObject].res = *pResDesc;
  }
  return convertResult(r);
}

cudaError_t CUDAInterceptor::destroySurfaceObject(cudaSurfaceObject_t surfObject) {
  if (!initialized_ || !core::RuntimeEngine::instance().isInitialized()) {
    auto err = init();
    if (err != cudaSuccess)
      return err;
  }

  if (surfObject == 0) return cudaSuccess;
  std::lock_guard<std::mutex> lock(objectDescsMutex_);
  if (!surfaceDescs_.erase(surfObject)) return cudaErrorInvalidResourceHandle;
  return convertResult(core::TextureManager::instance().destroySurface(surfObject));
}

cudaError_t CUDAInterceptor::freeArray(cudaArray_t array) {
  if (!array) return cudaSuccess;
  return convertResult(core::TextureManager::instance().destroyCudaArray(array));
}

bool CUDAInterceptor::pointerInfo(const void *ptr, PointerInfo &out) {
  if (!ptr || ensureInitialized()) return false;
  core::Allocation a;
  PinnedMemory pinned;
  auto *p = const_cast<void *>(ptr);
  if (core::RuntimeEngine::instance().memoryManagerForHandle(p).findAllocation(p, a)) {
    out = {a.ptr, a.requested ? a.requested : a.size, static_cast<int>(a.deviceId), false, a.isManaged, a.imported != nullptr, a.serial, nullptr, memPoolOf(a.ptr)};
    out.mapping = a.mapping;
    if (a.mapping) out.host = a.mapping->host;
    std::lock_guard<std::mutex> lock(contextMutex_);
    const auto owner = contextMemory_.find(a.ptr);
    if (owner != contextMemory_.end()) out.context = owner->second;
  } else if (pinnedMemory(p, pinned)) {
    out = {pinned.base, pinned.size, pinned.device, true, false, false, pinned.serial, pinned.context, nullptr};
  } else {
    return false;
  }
  if (!out.context) (void)primaryContext(&out.context, out.device);   // a pool's memory is no context's
  return true;
}

cudaError_t CUDAInterceptor::pointerGetAttributes(
    cudaPointerAttributes *attributes, const void *ptr) {
  if (!initialized_ || !core::RuntimeEngine::instance().isInitialized()) {
    auto err = init();
    if (err != cudaSuccess) return err;
  }
  if (!attributes)
    return cudaErrorInvalidValue;

  auto *p = const_cast<void *>(ptr);
  size_t size = 0;
  bool isManaged = false;
  vgre::DeviceId device = 0;
  unsigned int attachmentFlags = 0;
  PinnedMemory pinned;
  if (core::RuntimeEngine::instance().memoryManagerForHandle(p).getPointerAttributes(p, size, isManaged, device,
                                                                                     attachmentFlags))
    // a program must not touch cudaMalloc's memory on the host: a GPU may hold the current bytes
    *attributes = {isManaged ? 3 : 2, static_cast<int>(device), p, isManaged ? p : nullptr};
  else if (pinnedMemory(p, pinned))
    *attributes = {1, pinned.device, p, p};
  else
    *attributes = {0, -2 /* cudaInvalidDeviceId */, nullptr, p};   // unregistered host memory
  return cudaSuccess;
}

cudaError_t CUDAInterceptor::memcpyToArray(cudaArray_t dst, size_t wOffset, size_t hOffset, const void *src,
                                           size_t count, cudaMemcpyKind_t kind) {
  CopySide from, to;
  from.ptr = const_cast<void *>(src);
  to.array = dst;
  to.x = wOffset;
  to.y = hOffset;
  to.run = true;
  return copySides(to, from, count, 1, kind);
}

cudaError_t CUDAInterceptor::memcpyFromArray(void *dst, cudaArray_t src, size_t wOffset, size_t hOffset, size_t count,
                                             cudaMemcpyKind_t kind) {
  CopySide from, to;
  from.array = src;
  from.x = wOffset;
  from.y = hOffset;
  from.run = true;
  to.ptr = dst;
  return copySides(to, from, count, 1, kind);
}

// ── Memory shared by another API or process ─────────────────────────────────
cudaError_t CUDAInterceptor::importExternalMemory(uint64_t *id, int handleType, int fd, void *win32Handle,
                                                  const void *win32Name, unsigned long long size, unsigned int flags) {
  if (auto err = ensureInitialized()) return err;
  constexpr int kOpaqueFd = 1, kOpaqueWin32 = 2, kDmaBufFd = 9;   // cudaExternalMemoryHandleType
  if (!id || size == 0 || (flags & ~1u) || handleType < kOpaqueFd || handleType > kDmaBufFd) return cudaErrorInvalidValue;
  auto memory = std::make_shared<os::SharedMemory>();
#if defined(_WIN32)
  (void)fd;
  if (handleType != kOpaqueWin32) return cudaErrorNotSupported;
  if ((win32Handle != nullptr) == (win32Name != nullptr)) return cudaErrorInvalidValue;
  if (!memory->open(win32Handle, static_cast<const wchar_t *>(win32Name))) return cudaErrorInvalidValue;
#else
  (void)win32Handle;
  (void)win32Name;
  (void)kOpaqueWin32;
  if (handleType != kOpaqueFd && handleType != kDmaBufFd) return cudaErrorNotSupported;
  if (!memory->open(fd, size)) return cudaErrorInvalidValue;
#endif
  std::lock_guard<std::mutex> lock(externalMemoryMutex_);
  *id = nextExternalMemory_++;
  externalMemory_[*id] = {std::move(memory), size};
  return cudaSuccess;
}

cudaError_t CUDAInterceptor::destroyExternalMemory(uint64_t id) {
  std::lock_guard<std::mutex> lock(externalMemoryMutex_);
  return externalMemory_.erase(id) ? cudaSuccess : cudaErrorInvalidResourceHandle;
}

bool CUDAInterceptor::externalMemory(uint64_t id, unsigned long long offset, unsigned long long size,
                                     ExternalMemory &out) {
  std::lock_guard<std::mutex> lock(externalMemoryMutex_);
  auto it = externalMemory_.find(id);
  if (it == externalMemory_.end() || offset > it->second.size || size > it->second.size - offset) return false;
  out = it->second;
  return true;
}

cudaError_t CUDAInterceptor::externalMemoryBuffer(void **devPtr, uint64_t id, unsigned long long offset,
                                                  unsigned long long size) {
  ExternalMemory from;
  if (!devPtr || size == 0 || !externalMemory(id, offset, size, from)) return cudaErrorInvalidValue;
  auto view = from.memory->map(offset, static_cast<size_t>(size));
  if (!view) return cudaErrorOperatingSystem;
  auto &engine = core::RuntimeEngine::instance();
  void *ptr = view.get();
  const auto r = engine.getMemoryManager().adopt(std::move(view), static_cast<size_t>(size), engine.getDeviceId());
  if (r == VGREResult::SUCCESS) *devPtr = ptr;
  return convertResult(r);
}

cudaError_t CUDAInterceptor::externalMemoryArray(cudaArray_t *array, uint64_t id, unsigned long long offset,
                                                 const cudaChannelFormatDesc &desc, cudaExtent extent,
                                                 unsigned int numLevels, unsigned int flags) {
  ExternalMemory from;
  if (!array || !externalMemory(id, offset, 0, from) || offset == from.size) return cudaErrorInvalidValue;
  const size_t bytes = static_cast<size_t>(from.size - offset);
  auto view = from.memory->map(offset, bytes);
  if (!view) return cudaErrorOperatingSystem;
  void *memory = view.get();
  return createArray(array, desc, extent, numLevels, true, flags, memory, bytes, std::move(view));
}

} // namespace api
} // namespace vgre
