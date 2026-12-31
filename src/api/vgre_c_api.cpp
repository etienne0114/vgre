/**
 * VGRE C API — Implementation
 *
 * Delegates all calls to the C++ RuntimeEngine, MemoryManager, and Scheduler
 * singletons. This file is compiled into libvgre.so and provides the flat
 * extern "C" interface that Python (ctypes) and other FFI consumers use.
 */

#include "vgre/core/device_residency.h"
#include "vgre/api/vgre_c_api.h"
#include "vgre/api/kernel_backend_dispatch.h"
#include "vgre/advanced/adaptive_execution_engine.h"
#include "vgre/advanced/ipc_manager.h"
#include "vgre/advanced/resource_ledger.h"
#include "vgre/advanced/runtime_profiler.h"
#include "vgre/runtime/gpu_cache.h"
#include "vgre/advanced/tcp_cluster.h"
#include "vgre/advanced/vgre_workload_engine.h"
#include "vgre/common/error_codes.h"
#include "vgre/common/logger.h"
#include "vgre/core/memory_manager.h"
#include "vgre/core/runtime_engine.h"
#include "vgre/core/scheduler.h"
#include "vgre/core/virtual_gpu_device.h"
#include "../core/math/mixed_precision.h"      // FP16/BF16/FP8 codecs + converters
#include "../core/math/tensor_core_emulation.h" // accelerated INT8 tensor-core GEMM
#include "../core/math/block_sparse.h"          // CSR -> block-sparse SpMV
#include "../core/math/cache_oblivious.h"       // cache-oblivious dense GEMM

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <limits>
#include <mutex>
#include <sstream>
#include <thread>
#include <vector>
#if defined(__linux__)
#include <malloc.h>
#endif

// ── Helper: convert VGREResult to C status code ────────────────────────────
static int to_status(vgre::VGREResult r) {
  switch (r) {
  case vgre::VGREResult::SUCCESS:
    return VGRE_SUCCESS;
  case vgre::VGREResult::ERR_OUT_OF_MEMORY:
    return VGRE_ERROR_OUT_OF_MEMORY;
  case vgre::VGREResult::ERR_INVALID_VALUE:
    return VGRE_ERROR_INVALID_VALUE;
  case vgre::VGREResult::ERR_INVALID_KERNEL:
    return VGRE_ERROR_INVALID_KERNEL;
  case vgre::VGREResult::ERR_LAUNCH_FAILURE:
    return VGRE_ERROR_LAUNCH_FAILURE;
  case vgre::VGREResult::ERR_IO:
    return VGRE_ERROR_IO;
  case vgre::VGREResult::ERR_NOT_INITIALIZED:
    return VGRE_ERROR_NOT_INIT;
  case vgre::VGREResult::ERR_AUTH_FAILED:
    return VGRE_ERROR_AUTH_FAILED;
  case vgre::VGREResult::ERR_CRYPTO:
    return VGRE_ERROR_CRYPTO;
  case vgre::VGREResult::ERR_INVALID_DEVICE:
    return VGRE_ERROR_INVALID_DEVICE;
  case vgre::VGREResult::ERR_NOT_SUPPORTED:
    return VGRE_ERROR_NOT_SUPPORTED;
  case vgre::VGREResult::ERR_COMPILATION:
    return VGRE_ERROR_COMPILATION;
  case vgre::VGREResult::ERR_TIMEOUT:
    return VGRE_ERROR_TIMEOUT;
  case vgre::VGREResult::ERR_NOT_FOUND:
    return VGRE_ERROR_NOT_FOUND;
  case vgre::VGREResult::ERR_BUSY:
    return VGRE_ERROR_BUSY;
  case vgre::VGREResult::ERR_NETWORK:
    return VGRE_ERROR_NETWORK;
  default:
    return VGRE_ERROR_GENERIC;
  }
}

static bool to_arg_types(const uint8_t *types, int count,
                         std::vector<vgre::ArgType> &out) {
  out.clear();
  if (count < 0)
    return false;
  out.reserve(static_cast<size_t>(count));
  for (int i = 0; i < count; ++i) {
    uint8_t t = types ? types[i] : VGRE_ARG_POINTER;
    switch (t) {
    case VGRE_ARG_POINTER:
      out.push_back(vgre::ArgType::POINTER);
      break;
    case VGRE_ARG_INT32:
      out.push_back(vgre::ArgType::INT32);
      break;
    case VGRE_ARG_INT64:
      out.push_back(vgre::ArgType::INT64);
      break;
    case VGRE_ARG_FLOAT32:
      out.push_back(vgre::ArgType::FLOAT32);
      break;
    case VGRE_ARG_FLOAT64:
      out.push_back(vgre::ArgType::FLOAT64);
      break;
    case VGRE_ARG_UINT32:
      out.push_back(vgre::ArgType::UINT32);
      break;
    case VGRE_ARG_UINT64:
      out.push_back(vgre::ArgType::UINT64);
      break;
    case VGRE_ARG_STRUCT:
      out.push_back(vgre::ArgType::STRUCT);
      break;
    default:
      return false;
    }
  }
  return true;
}

static int require_initialized() {
  if (!vgre::core::RuntimeEngine::instance().isInitialized()) {
    return VGRE_ERROR_NOT_INIT;
  }
  return VGRE_SUCCESS;
}

// ── Configuration Store (thread-safe, replaces setenv/getenv race) ───────────

namespace {

std::mutex& getConfigMutex() {
    static std::mutex m;
    return m;
}

// Per-key storage that guarantees lifetime across FFI boundaries.
// We store a copy of the string so Dart does not need to keep the
// native pointer alive after the call returns.
std::unordered_map<std::string, std::string>& getConfigMap() {
    static std::unordered_map<std::string, std::string> m;
    return m;
}

} // namespace

extern "C" {

VGRE_EXPORT int vgre_set_config(const char *key, const char *value) {
  if (!key || !key[0]) return VGRE_ERROR_INVALID_VALUE;
  std::lock_guard<std::mutex> lk(getConfigMutex());
  if (value && value[0]) {
    getConfigMap()[key] = value;
  } else {
    getConfigMap().erase(key);
  }
  return VGRE_SUCCESS;
}

VGRE_EXPORT const char *vgre_get_config(const char *key) {
  if (!key || !key[0]) return nullptr;
  {
    std::lock_guard<std::mutex> lk(getConfigMutex());
    auto it = getConfigMap().find(key);
    if (it != getConfigMap().end()) {
      return it->second.c_str();
    }
  }
  // Fall back to process environment (safe because we never call setenv).
  return std::getenv(key);
}

} // extern "C"

// ── Initialization ─────────────────────────────────────────────────────────

int vgre_init(void) {
  auto result = vgre::core::RuntimeEngine::instance().initialize();
  return to_status(result);
}

int vgre_shutdown(void) {
  VGRE_HOST_ACCESS();
  auto r = vgre::core::RuntimeEngine::instance().shutdown();
  return to_status(r);
}

// ── Device Management ──────────────────────────────────────────────────────

int vgre_get_device_count(int *count) {
  if (!count)
    return VGRE_ERROR_INVALID_VALUE;
  if (int s = require_initialized(); s != VGRE_SUCCESS)
    return s;
  *count = vgre::core::RuntimeEngine::instance().getDeviceCount();
  return VGRE_SUCCESS;
}

int vgre_set_device(int device_id) {
  if (int s = require_initialized(); s != VGRE_SUCCESS)
    return s;
  auto r = vgre::core::RuntimeEngine::instance().setDevice(device_id);
  return to_status(r);
}

int vgre_get_device(int *device_id) {
  if (!device_id)
    return VGRE_ERROR_INVALID_VALUE;
  if (int s = require_initialized(); s != VGRE_SUCCESS)
    return s;
  *device_id = vgre::core::RuntimeEngine::instance().getDeviceId();
  return VGRE_SUCCESS;
}

int vgre_get_device_properties(int device_id, vgre_device_properties_t *props) {
  if (!props)
    return VGRE_ERROR_INVALID_VALUE;
  if (int s = require_initialized(); s != VGRE_SUCCESS)
    return s;

  vgre::DeviceProperties dp;
  auto r =
      vgre::core::RuntimeEngine::instance().getDeviceProperties(device_id, dp);
  if (r != vgre::VGREResult::SUCCESS) {
    VGRE_LOG_ERROR("C_API", "getDeviceProperties failed for ID " + std::to_string(device_id) + " with code " + std::to_string(static_cast<int>(r)));
    return to_status(r);
  }

  memset(props, 0, sizeof(vgre_device_properties_t));
  std::snprintf(props->name, sizeof(props->name), "%s", dp.name);
  props->total_global_mem = dp.totalGlobalMem;
  props->shared_mem_per_block = dp.sharedMemPerBlock;
  props->max_threads_per_block = dp.maxThreadsPerBlock;
  memcpy(props->max_threads_dim, dp.maxThreadsDim,
              sizeof(dp.maxThreadsDim));
  memcpy(props->max_grid_size, dp.maxGridSize, sizeof(dp.maxGridSize));
  props->warp_size = dp.warpSize;
  props->multi_processor_count = dp.multiProcessorCount;
  props->major = dp.major;
  props->minor = dp.minor;
  props->clock_rate = dp.clockRate;
  props->total_const_mem = dp.totalConstMem;

  return VGRE_SUCCESS;
}

int vgre_synchronize(void) {
  if (int s = require_initialized(); s != VGRE_SUCCESS)
    return s;
  auto r = vgre::core::RuntimeEngine::instance().synchronize();
  return to_status(r);
}

// Graceful drain (Track 4): flip readiness to not-ready so an orchestrator stops
// routing new work to this instance, then block until all in-flight kernels have
// completed. Safe to call when uninitialised (nothing to drain). Used by the
// worker CLI on SIGTERM so a rolling restart loses no work.
int vgre_drain(void) {
  vgre_metrics_set_ready(0);                       // /readyz → 503, LB drains us
  if (require_initialized() != VGRE_SUCCESS)
    return VGRE_SUCCESS;                           // not initialised → nothing in flight
  auto r = vgre::core::RuntimeEngine::instance().synchronize();
  return to_status(r);
}

// ── Memory Management ──────────────────────────────────────────────────────

int vgre_malloc(void **ptr, size_t size) {
  if (!ptr || size == 0)
    return VGRE_ERROR_INVALID_VALUE;
  if (int s = require_initialized(); s != VGRE_SUCCESS)
    return s;

  vgre::MemoryHandle handle;
  auto r = vgre::core::RuntimeEngine::instance().malloc(size, handle);
  if (r != vgre::VGREResult::SUCCESS)
    return to_status(r);

  *ptr = handle;
  return VGRE_SUCCESS;
}

int vgre_malloc_managed(void **ptr, size_t size) {
  if (!ptr || size == 0)
    return VGRE_ERROR_INVALID_VALUE;
  if (int s = require_initialized(); s != VGRE_SUCCESS)
    return s;

  vgre::MemoryHandle handle;
  // flags=2 (cudaMemAttachHost semantic) maps memory R/W immediately so
  // application code can write without triggering the SIGSEGV handler.
  auto r = vgre::core::RuntimeEngine::instance().mallocManaged(size, handle, 2);
  if (r != vgre::VGREResult::SUCCESS)
    return to_status(r);

  *ptr = handle;
  return VGRE_SUCCESS;
}

int vgre_free(void *ptr) {
  if (!ptr)
    return VGRE_SUCCESS; // freeing NULL is valid
  if (int s = require_initialized(); s != VGRE_SUCCESS)
    return s;
  auto &engine = vgre::core::RuntimeEngine::instance();
  engine.waitDevices();   // a kernel may still use it
  auto r = engine.memoryManagerForHandle(ptr).free(ptr);
  return to_status(r);
}

int vgre_memcpy(void *dst, const void *src, size_t count, int direction) {
  if (!dst || !src || count == 0)
    return VGRE_ERROR_INVALID_VALUE;
  if (int s = require_initialized(); s != VGRE_SUCCESS)
    return s;

  auto &engine = vgre::core::RuntimeEngine::instance();
  engine.getScheduler().waitTurn(0);
  vgre::VGREResult r;

  switch (direction) {
  case VGRE_MEMCPY_HOST_TO_DEVICE:
    r = engine.memoryManagerForHandle(dst).copyHostToDevice(dst, src, count);
    break;
  case VGRE_MEMCPY_DEVICE_TO_HOST:
    r = engine.memoryManagerForHandle(const_cast<void *>(src)).copyDeviceToHost(dst, const_cast<void *>(src), count);
    break;
  case VGRE_MEMCPY_DEVICE_TO_DEVICE:
    r = engine.memoryManagerForHandle(dst).copyDeviceToDevice(dst, const_cast<void *>(src), count,
                                                              &engine.memoryManagerForHandle(const_cast<void *>(src)));
    break;
  default:
    return VGRE_ERROR_INVALID_VALUE;
  }

  return to_status(r);
}

int vgre_memset(void *ptr, int value, size_t count) {
  if (!ptr || count == 0)
    return VGRE_ERROR_INVALID_VALUE;
  if (int s = require_initialized(); s != VGRE_SUCCESS)
    return s;

  auto &mm = vgre::core::RuntimeEngine::instance().getMemoryManager();
  if (!mm.isValidHandle(ptr))
    return VGRE_ERROR_INVALID_VALUE;
  size_t allocSize = mm.getAllocationSize(ptr);
  if (count > allocSize)
    return VGRE_ERROR_INVALID_VALUE;
  void *raw = mm.getPointer(ptr);
  if (!raw)
    return VGRE_ERROR_INVALID_VALUE;
  vgre::core::RuntimeEngine::instance().getScheduler().waitTurn(0);
  vgre::core::residency::hostRange(raw, count, true);   // CUDA's rule: the GPU copy is stale now
  memset(raw, value, count);
  return VGRE_SUCCESS;
}

int vgre_device_can_access_peer(int *can_access, int device, int peer_device) {
  if (!can_access)
    return VGRE_ERROR_INVALID_VALUE;
  if (int s = require_initialized(); s != VGRE_SUCCESS)
    return s;
  auto r = vgre::core::RuntimeEngine::instance().deviceCanAccessPeer(
      device, peer_device, can_access);
  return to_status(r);
}

int vgre_device_enable_peer_access(int peer_device) {
  if (int s = require_initialized(); s != VGRE_SUCCESS)
    return s;
  auto r =
      vgre::core::RuntimeEngine::instance().deviceEnablePeerAccess(peer_device);
  return to_status(r);
}

int vgre_device_disable_peer_access(int peer_device) {
  if (int s = require_initialized(); s != VGRE_SUCCESS)
    return s;
  auto r = vgre::core::RuntimeEngine::instance().deviceDisablePeerAccess(
      peer_device);
  return to_status(r);
}

// ── Kernel Registration & Launch ───────────────────────────────────────────

int vgre_register_kernel(const char *name, const char *source,
                         uint64_t *out_kernel_id) {
  if (!name || !source || !out_kernel_id)
    return VGRE_ERROR_INVALID_VALUE;
  if (int s = require_initialized(); s != VGRE_SUCCESS)
    return s;

#ifdef VGRE_ENABLE_JIT
  // JIT build: when VGRE_EXEC_BACKEND selects a non-JIT backend, compile with
  // VGRE's own CUDA-C front-end and run on the execution backend; kernels outside
  // the supported subset fall through to the JIT below. In a no-LLVM build we
  // skip this side registry entirely — the engine itself routes to the backend
  // (a single kernel registry), so C-API graphs and cudaLaunchKernel resolve the
  // same kernels.
  {
    uint64_t backendId = 0;
    if (vgre::api::tryRegisterBackendKernel(std::string(name), std::string(source), backendId)) {
      *out_kernel_id = backendId;
      return VGRE_SUCCESS;
    }
  }
#endif

  // Register with the engine. No-LLVM build: registerKernel compiles via the
  // front-end into a backend kernel (or returns ERR_NOT_SUPPORTED). JIT build:
  // the LLVM ORC path.
  vgre::KernelId kid = 0;
  auto r = vgre::core::RuntimeEngine::instance().registerKernel(
      std::string(name), std::string(source), kid);
  if (r != vgre::VGREResult::SUCCESS)
    return to_status(r);

  // Broadcast to cluster if enabled
  vgre::advanced::TCPClusterManager::instance().broadcastKernelRegistration(kid, std::string(name), std::string(source));

  *out_kernel_id = kid;
  return VGRE_SUCCESS;
}

int vgre_module_load(void **module, const char *path) {
  if (!module || !path)
    return VGRE_ERROR_INVALID_VALUE;
  if (int s = require_initialized(); s != VGRE_SUCCESS)
    return s;

  auto r = vgre::core::RuntimeEngine::instance().loadModule(path, *module);
  return to_status(r);
}

int vgre_module_get_function(uint64_t *kernel, void *module, const char *name) {
  if (!kernel || !module || !name)
    return VGRE_ERROR_INVALID_VALUE;
  if (int s = require_initialized(); s != VGRE_SUCCESS)
    return s;

  vgre::KernelId kid;
  auto r = vgre::core::RuntimeEngine::instance().getKernelFromModule(
      module, name, kid);
  if (r != vgre::VGREResult::SUCCESS)
    return to_status(r);

  *kernel = kid;
  return VGRE_SUCCESS;
}

int vgre_module_get_global(void *module, const char *name, void **dptr,
                           size_t *bytes) {
  if (!module || !name || !dptr || !bytes)
    return VGRE_ERROR_INVALID_VALUE;
  if (int s = require_initialized(); s != VGRE_SUCCESS)
    return s;

  void *addr = nullptr;
  size_t size = 0;
  auto r = vgre::core::RuntimeEngine::instance().getModuleGlobal(module, name,
                                                                 addr, size);
  if (r != vgre::VGREResult::SUCCESS)
    return to_status(r);

  *dptr = addr;
  *bytes = size;
  return VGRE_SUCCESS;
}

int vgre_module_unload(void *module) {
  if (!module)
    return VGRE_ERROR_INVALID_VALUE;
  if (int s = require_initialized(); s != VGRE_SUCCESS)
    return s;

  auto r = vgre::core::RuntimeEngine::instance().unloadModule(module);
  return to_status(r);
}

int vgre_launch_kernel(uint64_t kernel_id, const uint32_t grid_dim[3],
                       const uint32_t block_dim[3], void **args, int num_args,
                       size_t shared_mem, uint64_t stream_id) {
  if (!grid_dim || !block_dim)
    return VGRE_ERROR_INVALID_VALUE;
  if (int s = require_initialized(); s != VGRE_SUCCESS)
    return s;
  if (num_args < 0)
    return VGRE_ERROR_INVALID_VALUE;
  if (num_args > 0 && !args)
    return VGRE_ERROR_INVALID_VALUE;
  if (grid_dim[0] == 0 || block_dim[0] == 0)
    return VGRE_ERROR_INVALID_VALUE;
  if ((grid_dim[1] == 0 && grid_dim[2] != 0) ||
      (block_dim[1] == 0 && block_dim[2] != 0)) {
    return VGRE_ERROR_INVALID_VALUE;
  }

#ifdef VGRE_ENABLE_JIT
  // JIT build: a kernel registered on the side backend dispatch (via
  // VGRE_EXEC_BACKEND) launches there. -1 means "not a dispatch kernel" → engine.
  // No-LLVM build skips this — the engine routes backend kernels itself.
  {
    int bd = vgre::api::tryLaunchBackendKernel(kernel_id, grid_dim, block_dim,
                                               args, num_args, shared_mem);
    if (bd == 0) return VGRE_SUCCESS;
    if (bd == 1) return VGRE_ERROR_LAUNCH_FAILURE;
  }
#endif

  vgre::dim3 gd(grid_dim[0], grid_dim[1], grid_dim[2]);
  vgre::dim3 bd(block_dim[0], block_dim[1], block_dim[2]);

  auto r = vgre::core::RuntimeEngine::instance().launchKernel(
      static_cast<vgre::KernelId>(kernel_id), gd, bd, args, shared_mem,
      static_cast<vgre::StreamId>(stream_id));
  return to_status(r);
}

int vgre_launch_kernel_typed(uint64_t kernel_id, const uint32_t grid_dim[3],
                             const uint32_t block_dim[3], void **args, int num_args,
                             const uint8_t *arg_types, size_t shared_mem, uint64_t stream_id) {
  if (!grid_dim || !block_dim)
    return VGRE_ERROR_INVALID_VALUE;
  if (int s = require_initialized(); s != VGRE_SUCCESS)
    return s;
  if (num_args < 0)
    return VGRE_ERROR_INVALID_VALUE;
  if (num_args > 0 && !args)
    return VGRE_ERROR_INVALID_VALUE;
  if (grid_dim[0] == 0 || block_dim[0] == 0)
    return VGRE_ERROR_INVALID_VALUE;
  if ((grid_dim[1] == 0 && grid_dim[2] != 0) ||
      (block_dim[1] == 0 && block_dim[2] != 0)) {
    return VGRE_ERROR_INVALID_VALUE;
  }

  // Convert argument types using to_arg_types
  std::vector<vgre::ArgType> types;
  if (!to_arg_types(arg_types, num_args, types)) {
    return VGRE_ERROR_INVALID_VALUE;
  }

  vgre::dim3 gd(grid_dim[0], grid_dim[1], grid_dim[2]);
  vgre::dim3 bd(block_dim[0], block_dim[1], block_dim[2]);

  // For now, launch without type information (types can be used for validation in future)
  auto r = vgre::core::RuntimeEngine::instance().launchKernel(
      static_cast<vgre::KernelId>(kernel_id), gd, bd, args, shared_mem,
      static_cast<vgre::StreamId>(stream_id));
  return to_status(r);
}

// ── Stream Management ──────────────────────────────────────────────────────

int vgre_stream_create(uint64_t *out_stream_id) {
  if (!out_stream_id)
    return VGRE_ERROR_INVALID_VALUE;
  if (int s = require_initialized(); s != VGRE_SUCCESS)
    return s;

  vgre::StreamId id;
  auto r = vgre::core::RuntimeEngine::instance().getDevice().createStream(id);
  if (r != vgre::VGREResult::SUCCESS)
    return to_status(r);

  *out_stream_id = id;
  return VGRE_SUCCESS;
}

int vgre_stream_create_with_priority(uint64_t *out_stream_id, int priority) {
  if (!out_stream_id)
    return VGRE_ERROR_INVALID_VALUE;
  if (int s = require_initialized(); s != VGRE_SUCCESS)
    return s;

  vgre::StreamId id;
  auto r = vgre::core::RuntimeEngine::instance().getDevice().createStream(
      id, priority);
  if (r != vgre::VGREResult::SUCCESS)
    return to_status(r);

  *out_stream_id = id;
  return VGRE_SUCCESS;
}

int vgre_stream_synchronize(uint64_t stream_id) {
  if (int s = require_initialized(); s != VGRE_SUCCESS)
    return s;
  auto r = vgre::core::RuntimeEngine::instance().streamSynchronize(
      static_cast<vgre::StreamId>(stream_id));
  return to_status(r);
}

int vgre_stream_destroy(uint64_t stream_id) {
  if (int s = require_initialized(); s != VGRE_SUCCESS)
    return s;
  auto r = vgre::core::RuntimeEngine::instance().getDevice().destroyStream(
      static_cast<vgre::StreamId>(stream_id));
  return to_status(r);
}

// ── Async Memory Pool C-API ───────────────────────────────────────────────

int vgre_malloc_async(void **ptr, size_t size, uint64_t pool, uint64_t stream) {
  (void)stream; // Pool alloc is synchronous, submitted to stream context
  if (!ptr || size == 0)
    return VGRE_ERROR_INVALID_VALUE;
  if (int s = require_initialized(); s != VGRE_SUCCESS)
    return s;

  vgre::MemoryHandle handle;
  auto r =
      vgre::core::RuntimeEngine::instance().getMemoryManager().allocateFromPool(
          static_cast<vgre::core::PoolHandle>(pool), size, handle);
  if (r != vgre::VGREResult::SUCCESS)
    return to_status(r);

  *ptr = handle;
  return VGRE_SUCCESS;
}

int vgre_free_async(void *ptr, uint64_t pool, uint64_t stream) {
  (void)stream;
  if (!ptr)
    return VGRE_SUCCESS; // freeing NULL is valid
  if (int s = require_initialized(); s != VGRE_SUCCESS)
    return s;

  auto r =
      vgre::core::RuntimeEngine::instance().getMemoryManager().freeToPool(
          static_cast<vgre::core::PoolHandle>(pool), ptr);
  return to_status(r);
}

// ── Mixed-precision math ───────────────────────────────────────────────────
// Backed by vgre::math (mixed_precision). Reachable from host code, emulated
// device kernels, and cluster workers; each op picks the widest ISA the running
// CPU has (AVX-512 via CPUID) with a scalar fallback, so it is correct anywhere.

int vgre_convert_precision(const void *src, void *dst, size_t n,
                           int src_type, int dst_type) {
  VGRE_HOST_ACCESS();
  using namespace vgre::math;
  if (!src || !dst) return VGRE_ERROR_INVALID_VALUE;
  if (n == 0) return VGRE_SUCCESS;

  if (src_type == VGRE_PREC_F32) {  // F32 → reduced precision
    const float *s = static_cast<const float *>(src);
    switch (dst_type) {
      case VGRE_PREC_F16:  float_to_fp16(s, static_cast<FP16 *>(dst), n); return VGRE_SUCCESS;
      case VGRE_PREC_BF16: float_to_bf16(s, static_cast<BF16 *>(dst), n); return VGRE_SUCCESS;
      case VGRE_PREC_FP8_E4M3: {
        uint8_t *d = static_cast<uint8_t *>(dst);
        for (size_t i = 0; i < n; ++i) d[i] = FP8::from_float(s[i], FP8Format::E4M3).bits;
        return VGRE_SUCCESS;
      }
      case VGRE_PREC_FP8_E5M2: {
        uint8_t *d = static_cast<uint8_t *>(dst);
        for (size_t i = 0; i < n; ++i) d[i] = FP8::from_float(s[i], FP8Format::E5M2).bits;
        return VGRE_SUCCESS;
      }
      default: return VGRE_ERROR_NOT_SUPPORTED;
    }
  }
  if (dst_type == VGRE_PREC_F32) {  // reduced precision → F32
    float *d = static_cast<float *>(dst);
    switch (src_type) {
      case VGRE_PREC_F16:  fp16_to_float(static_cast<const FP16 *>(src), d, n); return VGRE_SUCCESS;
      case VGRE_PREC_BF16: bf16_to_float(static_cast<const BF16 *>(src), d, n); return VGRE_SUCCESS;
      case VGRE_PREC_FP8_E4M3: {
        const uint8_t *s = static_cast<const uint8_t *>(src);
        for (size_t i = 0; i < n; ++i) d[i] = FP8(s[i], FP8Format::E4M3).to_float();
        return VGRE_SUCCESS;
      }
      case VGRE_PREC_FP8_E5M2: {
        const uint8_t *s = static_cast<const uint8_t *>(src);
        for (size_t i = 0; i < n; ++i) d[i] = FP8(s[i], FP8Format::E5M2).to_float();
        return VGRE_SUCCESS;
      }
      default: return VGRE_ERROR_NOT_SUPPORTED;
    }
  }
  return VGRE_ERROR_NOT_SUPPORTED;  // exactly one side must be F32
}

int vgre_quantize_affine(const float *src, void *dst, size_t n,
                         float scale, float zero_point, int dst_type) {
  VGRE_HOST_ACCESS();
  using namespace vgre::math;
  if (!src || !dst) return VGRE_ERROR_INVALID_VALUE;
  QuantizationParams<float> p(scale, zero_point);
  if (dst_type == VGRE_PREC_INT8)  { quantize<float, int8_t>(src, static_cast<int8_t *>(dst), n, p);  return VGRE_SUCCESS; }
  if (dst_type == VGRE_PREC_UINT8) { quantize<float, uint8_t>(src, static_cast<uint8_t *>(dst), n, p); return VGRE_SUCCESS; }
  return VGRE_ERROR_NOT_SUPPORTED;
}

int vgre_dequantize_affine(const void *src, float *dst, size_t n,
                           float scale, float zero_point, int src_type) {
  VGRE_HOST_ACCESS();
  if (!src || !dst) return VGRE_ERROR_INVALID_VALUE;
  if (src_type == VGRE_PREC_INT8) {
    const int8_t *s = static_cast<const int8_t *>(src);
    for (size_t i = 0; i < n; ++i) dst[i] = (static_cast<float>(s[i]) - zero_point) * scale;
    return VGRE_SUCCESS;
  }
  if (src_type == VGRE_PREC_UINT8) {
    const uint8_t *s = static_cast<const uint8_t *>(src);
    for (size_t i = 0; i < n; ++i) dst[i] = (static_cast<float>(s[i]) - zero_point) * scale;
    return VGRE_SUCCESS;
  }
  return VGRE_ERROR_NOT_SUPPORTED;
}

int vgre_mixed_precision_gemm(const void *A, const void *B, float *C,
                              size_t m, size_t n, size_t k, int in_type) {
  VGRE_HOST_ACCESS();
  using namespace vgre::math;
  if (!A || !B || !C) return VGRE_ERROR_INVALID_VALUE;
  // C[m×k] = A[m×n] · B[n×k], row-major, FP32 accumulation.
  switch (in_type) {
    case VGRE_PREC_F16:
      mixedPrecisionMatmul<FP16, float, float>(
          static_cast<const FP16 *>(A), static_cast<const FP16 *>(B), C, m, n, k, n, k, k);
      return VGRE_SUCCESS;
    case VGRE_PREC_BF16:
      mixedPrecisionMatmul<BF16, float, float>(
          static_cast<const BF16 *>(A), static_cast<const BF16 *>(B), C, m, n, k, n, k, k);
      return VGRE_SUCCESS;
    case VGRE_PREC_FP8_E4M3:
    case VGRE_PREC_FP8_E5M2: {
      // FP8 storage is one byte/elem; wrap into FP8 objects (which carry format).
      const FP8Format fmt = (in_type == VGRE_PREC_FP8_E4M3) ? FP8Format::E4M3 : FP8Format::E5M2;
      const uint8_t *a = static_cast<const uint8_t *>(A);
      const uint8_t *b = static_cast<const uint8_t *>(B);
      std::vector<FP8> Af(m * n), Bf(n * k);
      for (size_t i = 0; i < m * n; ++i) Af[i] = FP8(a[i], fmt);
      for (size_t i = 0; i < n * k; ++i) Bf[i] = FP8(b[i], fmt);
      mixedPrecisionMatmul<FP8, float, float>(Af.data(), Bf.data(), C, m, n, k, n, k, k);
      return VGRE_SUCCESS;
    }
    default: return VGRE_ERROR_NOT_SUPPORTED;
  }
}

// ── Tensor-core / sparse / cache-oblivious compute ─────────────────────────

int vgre_tensor_core_caps(int *has_avx512vnni, int *has_avx512bf16, int *has_amx) {
  if (has_avx512vnni) *has_avx512vnni = vgre::math::hasAVX512VNNI() ? 1 : 0;
  if (has_avx512bf16) *has_avx512bf16 = vgre::math::hasAVX512BF16() ? 1 : 0;
  if (has_amx)        *has_amx        = vgre::math::hasAMX() ? 1 : 0;
  return VGRE_SUCCESS;
}

int vgre_tensor_core_gemm_int8(const int8_t *A, const int8_t *B, int32_t *C,
                               size_t m, size_t n, size_t k) {
  VGRE_HOST_ACCESS();
  if (!A || !B || !C) return VGRE_ERROR_INVALID_VALUE;
  if (m == 0 || n == 0 || k == 0) return VGRE_SUCCESS;
  // C[m×n] = A[m×k]·B[k×n]; the INT8 path routes to VectorEngine (AVX-VNNI/AMX).
  vgre::math::TensorCoreConfig cfg(vgre::math::TensorOp::GEMM,
                                   vgre::math::TensorPrecision::INT8, m, n, k);
  vgre::math::tensorCoreMatmul<int8_t, int32_t, int32_t>(A, B, C, cfg);
  return VGRE_SUCCESS;
}

int vgre_block_sparse_spmv(const float *values, const int32_t *col_indices,
                           const int32_t *row_offsets, int32_t num_rows,
                           int32_t num_cols, int32_t block_size,
                           const float *x, float *y) {
  VGRE_HOST_ACCESS();
  if (!values || !col_indices || !row_offsets || !x || !y)
    return VGRE_ERROR_INVALID_VALUE;
  if (num_rows <= 0 || num_cols <= 0 || block_size <= 0) return VGRE_ERROR_INVALID_VALUE;
  vgre::math::BlockSparseMatrix<float, int32_t> bsm;  // RAII: frees on scope exit
  vgre::math::csrToBlockSparse<float, int32_t>(values, col_indices, row_offsets,
                                               num_rows, num_cols, block_size, bsm);
  vgre::math::blockSparseMV<float, int32_t>(bsm, x, y);
  return VGRE_SUCCESS;
}

int vgre_cache_oblivious_matmul(const float *A, const float *B, float *C,
                                size_t m, size_t n, size_t p) {
  VGRE_HOST_ACCESS();
  if (!A || !B || !C) return VGRE_ERROR_INVALID_VALUE;
  if (m == 0 || n == 0 || p == 0) return VGRE_SUCCESS;
  // C[m×p] = A[m×n]·B[n×p], contiguous row-major (leading dims = row lengths).
  vgre::math::cacheObliviousMatmul<float>(A, B, C, m, n, p, n, p, p);
  return VGRE_SUCCESS;
}

// ── Version Info ───────────────────────────────────────────────────────────

const char *vgre_get_version(void) { return "0.1.2"; }
