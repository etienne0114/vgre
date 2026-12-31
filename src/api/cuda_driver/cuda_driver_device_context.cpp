// CUDA Driver API — cuda driver device context

#include "cuda_driver_internal.h"
#include "vgre/common/platform.h"
#include "vgre/mig/mig_manager.h"
#include "vgre/core/virtual_gpu_device.h"
#include <algorithm>
#include <map>
#include <unordered_map>
#include <mutex>

extern "C" {

VGRE_PUBLIC_API
CUresult cuInit(unsigned int flags) {
  (void)flags;
  auto err = vgre::api::CUDAInterceptor::instance().init();
  return toCU(err);
}

VGRE_PUBLIC_API
CUresult cuDeviceGetCount(int *count) {
  if (!count) return CUDA_ERROR_INVALID_VALUE;
  auto err = vgre::api::CUDAInterceptor::instance().getDeviceCount(count);
  return toCU(err);
}

VGRE_PUBLIC_API
CUresult cuDeviceGet(CUdevice *device, int ordinal) {
  if (!device) return CUDA_ERROR_INVALID_VALUE;
  int count = 0;
  auto err = vgre::api::CUDAInterceptor::instance().getDeviceCount(&count);
  if (err != vgre::api::cudaSuccess) return toCU(err);
  if (ordinal < 0 || ordinal >= count) return CUDA_ERROR_INVALID_DEVICE;
  *device = ordinal;
  return CUDA_SUCCESS;
}

VGRE_PUBLIC_API
CUresult cuDeviceGetName(char *name, int len, CUdevice dev) {
  if (!name || len <= 0) return CUDA_ERROR_INVALID_VALUE;
  vgre::api::cudaDeviceProp_t prop{};
  auto err = vgre::api::CUDAInterceptor::instance().getDeviceProperties(&prop, dev);
  if (err != vgre::api::cudaSuccess) return toCU(err);
  std::snprintf(name, static_cast<size_t>(len), "%s", prop.name);
  return CUDA_SUCCESS;
}

VGRE_PUBLIC_API
CUresult cuDeviceTotalMem(size_t *bytes, CUdevice dev) {
  if (!bytes) return CUDA_ERROR_INVALID_VALUE;
  vgre::api::cudaDeviceProp_t prop{};
  auto err = vgre::api::CUDAInterceptor::instance().getDeviceProperties(&prop, dev);
  if (err != vgre::api::cudaSuccess) return toCU(err);
  // When this process is pinned to a MIG instance (VGRE_MIG_DEVICE), report the
  // instance's memory budget rather than the whole device — real MIG behaviour.
  vgre::mig::MigManager::instance().configureDevice(prop.totalGlobalMem, 7, 8);
  *bytes = vgre::mig::MigManager::instance().effectiveDeviceMemory(prop.totalGlobalMem);
  return CUDA_SUCCESS;
}
CUresult cuDeviceTotalMem_v2(size_t *bytes, CUdevice dev) { return cuDeviceTotalMem(bytes, dev); }

CUresult cuDeviceGetAttribute(int *pi, int attrib, CUdevice dev);

CUresult cuDriverGetVersion(int *driverVersion) {
  return toCU(vgre::api::CUDAInterceptor::instance().driverGetVersion(driverVersion));
}

CUresult cuDeviceGetPCIBusId(char *pciBusId, int len, CUdevice dev) {
  return toCU(vgre::api::CUDAInterceptor::instance().deviceGetPCIBusId(pciBusId, len, dev));
}

CUresult cuDeviceGetByPCIBusId(CUdevice *dev, const char *pciBusId) {
  return toCU(vgre::api::CUDAInterceptor::instance().deviceGetByPCIBusId(dev, pciBusId));
}

CUresult cuDeviceComputeCapability(int *major, int *minor, CUdevice dev) {
  if (!major || !minor) return CUDA_ERROR_INVALID_VALUE;
  if (auto err = cuDeviceGetAttribute(major, 75, dev)) return err;
  return cuDeviceGetAttribute(minor, 76, dev);
}

struct CUdevprop {
  int maxThreadsPerBlock, maxBlockDim[3], maxGridDim[3], sharedMemPerBlock, totalConstantMemory, SIMDWidth, memPitch,
      regsPerBlock, clockRate, textureAlign;
};

CUresult cuDeviceGetProperties(CUdevprop *prop, CUdevice dev) {
  if (!prop) return CUDA_ERROR_INVALID_VALUE;
  int *fields[] = {&prop->maxThreadsPerBlock, prop->maxBlockDim, prop->maxBlockDim + 1, prop->maxBlockDim + 2,
                   prop->maxGridDim, prop->maxGridDim + 1, prop->maxGridDim + 2, &prop->sharedMemPerBlock,
                   &prop->totalConstantMemory, &prop->SIMDWidth, &prop->memPitch, &prop->regsPerBlock,
                   &prop->clockRate, &prop->textureAlign};
  for (int attribute = 1; attribute <= 14; ++attribute)   // CUdevice_attribute has them in this order
    if (auto err = cuDeviceGetAttribute(fields[attribute - 1], attribute, dev)) return err;
  return CUDA_SUCCESS;
}

VGRE_PUBLIC_API
CUresult cuDeviceGetAttribute(int *pi, int attrib, CUdevice dev) {
  if (!pi) return CUDA_ERROR_INVALID_VALUE;
  auto &api = vgre::api::CUDAInterceptor::instance();
  int own = -1;
  switch (attrib) {   // what cudaDeviceGetAttribute has no name for
  case 44:    // CAN_TEX2D_GATHER
  case 92: case 93: case 94:      // CAN_USE_STREAM_MEM_OPS, 64_BIT_STREAM_MEM_OPS, STREAM_WAIT_VALUE_NOR of the first version
  case 102:   // VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED
#if defined(_WIN32)
  case 104:   // HANDLE_TYPE_WIN32_HANDLE
#else
  case 103:   // HANDLE_TYPE_POSIX_FILE_DESCRIPTOR
#endif
  case 122:   // CAN_USE_64_BIT_STREAM_MEM_OPS
  case 123:   // CAN_USE_STREAM_WAIT_VALUE_NOR
  case 132:   // MULTICAST
    own = 1;
    break;
#if defined(_WIN32)
  case 103:   // HANDLE_TYPE_POSIX_FILE_DESCRIPTOR
#else
  case 104:   // HANDLE_TYPE_WIN32_HANDLE
#endif
  case 105:                       // HANDLE_TYPE_WIN32_KMT_HANDLE
  case 107: case 110:             // GENERIC_COMPRESSION, GPU_DIRECT_RDMA_WITH_CUDA_VMM
  case 124: case 127: case 128:   // DMA_BUF, TENSOR_MAP_ACCESS, HANDLE_TYPE_FABRIC
  case 129:                       // UNIFIED_FUNCTION_POINTERS
  case 136: case 137:             // MEM_DECOMPRESS_ALGORITHM_MASK, _MAXIMUM_LENGTH
    own = 0;
    break;
  default: break;
  }
  if (own < 0) return toCU(api.deviceGetAttribute(pi, attrib, dev));
  int count = 0;
  if (auto err = api.getDeviceCount(&count)) return toCU(err);
  if (dev < 0 || dev >= count) return CUDA_ERROR_INVALID_DEVICE;
  *pi = own;
  return CUDA_SUCCESS;
}
// ── Contexts ────────────────────────────────────────────────────────────────
// CUDAInterceptor keeps them: a stack for each thread, shared with the runtime API.

static vgre::api::CUDAInterceptor &api() { return vgre::api::CUDAInterceptor::instance(); }

// The context meant by `ctx`, or by a call without one.
static CUresult contextOf(CUcontext ctx, CUcontext &out) {
  out = ctx ? ctx : api().currentContext();
  if (!out || !api().isContext(out)) return CUDA_ERROR_INVALID_CONTEXT;
  return out->destroyed ? CUDA_ERROR_CONTEXT_IS_DESTROYED : CUDA_SUCCESS;
}

CUresult cuCtxCreate(CUcontext *pctx, unsigned int flags, CUdevice dev) { return toCU(api().createContext(pctx, flags, dev)); }
CUresult cuCtxCreate_v2(CUcontext *pctx, unsigned int flags, CUdevice dev) { return cuCtxCreate(pctx, flags, dev); }

struct CUexecAffinityParam {
  int type;            // 0: a number of SMs
  unsigned int smCount;
};

// A context uses the whole device: a limit is refused rather than ignored.
CUresult cuCtxCreate_v3(CUcontext *pctx, CUexecAffinityParam *paramsArray, int numParams, unsigned int flags, CUdevice dev) {
  if (numParams < 0 || (numParams && !paramsArray)) return CUDA_ERROR_INVALID_VALUE;
  return numParams ? CUDA_ERROR_UNSUPPORTED_EXEC_AFFINITY : cuCtxCreate(pctx, flags, dev);
}

struct CUctxCreateParams {
  CUexecAffinityParam *execAffinityParams;
  int numExecAffinityParams;
  void *cigParams;
};

CUresult cuCtxCreate_v4(CUcontext *pctx, CUctxCreateParams *params, unsigned int flags, CUdevice dev) {
  if (params && params->cigParams) return CUDA_ERROR_NOT_SUPPORTED;
  return params ? cuCtxCreate_v3(pctx, params->execAffinityParams, params->numExecAffinityParams, flags, dev)
                : cuCtxCreate(pctx, flags, dev);
}

CUresult cuCtxDestroy(CUcontext ctx) { return toCU(api().destroyContext(ctx)); }
CUresult cuCtxDestroy_v2(CUcontext ctx) { return cuCtxDestroy(ctx); }
CUresult cuCtxPushCurrent(CUcontext ctx) { return toCU(api().pushContext(ctx)); }
CUresult cuCtxPushCurrent_v2(CUcontext ctx) { return cuCtxPushCurrent(ctx); }
CUresult cuCtxPopCurrent(CUcontext *pctx) { return toCU(api().popContext(pctx)); }
CUresult cuCtxPopCurrent_v2(CUcontext *pctx) { return cuCtxPopCurrent(pctx); }
CUresult cuCtxSetCurrent(CUcontext ctx) { return toCU(api().setContext(ctx)); }

CUresult cuCtxGetCurrent(CUcontext *pctx) {
  if (!pctx) return CUDA_ERROR_INVALID_VALUE;
  *pctx = api().currentContext();
  return CUDA_SUCCESS;
}

CUresult cuCtxAttach(CUcontext *pctx, unsigned int flags) {
  if (!pctx || flags) return CUDA_ERROR_INVALID_VALUE;
  if (auto err = contextOf(nullptr, *pctx)) return err;
  ++(*pctx)->users;
  return CUDA_SUCCESS;
}

CUresult cuCtxDetach(CUcontext ctx) {
  if (!ctx || ctx != api().currentContext() || ctx->primary) return CUDA_ERROR_INVALID_CONTEXT;
  if (ctx->destroyed) return CUDA_ERROR_CONTEXT_IS_DESTROYED;
  return --ctx->users ? CUDA_SUCCESS : cuCtxDestroy(ctx);
}

CUresult cuCtxGetDevice_v2(CUdevice *device, CUcontext ctx) {
  if (!device) return CUDA_ERROR_INVALID_VALUE;
  if (auto err = contextOf(ctx, ctx)) return err;
  *device = ctx->device;
  return CUDA_SUCCESS;
}
CUresult cuCtxGetDevice(CUdevice *device) { return cuCtxGetDevice_v2(device, nullptr); }

CUresult cuCtxGetFlags(unsigned int *flags) {
  if (!flags) return CUDA_ERROR_INVALID_VALUE;
  CUcontext ctx = nullptr;
  if (auto err = contextOf(nullptr, ctx)) return err;
  *flags = ctx->flags;
  return CUDA_SUCCESS;
}

static bool validFlags(unsigned int flags) {
  const unsigned int schedule = flags & 7u;
  return !(flags & ~0xFFu) && !(schedule & (schedule - 1));
}

CUresult cuCtxSetFlags(unsigned int flags) {
  if (!validFlags(flags)) return CUDA_ERROR_INVALID_VALUE;
  CUcontext ctx = nullptr;
  if (auto err = contextOf(nullptr, ctx)) return err;
  ctx->flags = flags;
  return CUDA_SUCCESS;
}

CUresult cuCtxGetId(CUcontext ctx, unsigned long long *ctxId) {
  if (!ctxId) return CUDA_ERROR_INVALID_VALUE;
  if (auto err = contextOf(ctx, ctx)) return err;
  *ctxId = ctx->id;
  return CUDA_SUCCESS;
}

CUresult cuCtxGetApiVersion(CUcontext ctx, unsigned int *version) {
  if (!version) return CUDA_ERROR_INVALID_VALUE;
  if (auto err = contextOf(ctx, ctx)) return err;
  *version = 3020;   // what cuCtxCreate_v2 and later make
  return CUDA_SUCCESS;
}

CUresult cuCtxGetExecAffinity(CUexecAffinityParam *pExecAffinity, int type) {
  (void)type;
  return pExecAffinity ? CUDA_ERROR_UNSUPPORTED_EXEC_AFFINITY : CUDA_ERROR_INVALID_VALUE;
}

CUresult cuDeviceGetExecAffinitySupport(int *pi, int type, CUdevice dev) {
  vgre::api::Context *primary = nullptr;
  if (!pi || type != 0) return CUDA_ERROR_INVALID_VALUE;
  if (auto err = api().primaryContext(&primary, dev)) return toCU(err);
  *pi = 0;
  return CUDA_SUCCESS;
}

CUresult cuCtxSynchronize(void) { return toCU(api().deviceSynchronize()); }

CUresult cuCtxSynchronize_v2(CUcontext ctx) {
  if (auto err = contextOf(ctx, ctx)) return err;
  if (ctx == api().currentContext()) return cuCtxSynchronize();
  if (auto err = cuCtxPushCurrent(ctx)) return err;
  const auto done = cuCtxSynchronize();
  const auto back = cuCtxPopCurrent(nullptr);
  return done ? done : back;
}

// ── What a context is set to ────────────────────────────────────────────────

vgre::api::cudaError_t cudaDeviceGetLimit(size_t *pValue, int limit);
vgre::api::cudaError_t cudaDeviceSetLimit(int limit, size_t value);

// The limits are the device's, whichever context or API sets them.
CUresult cuCtxGetLimit(size_t *pvalue, int limit) {
  if (!pvalue) return CUDA_ERROR_INVALID_VALUE;
  CUcontext ctx = nullptr;
  if (auto err = contextOf(nullptr, ctx)) return err;
  return toCU(cudaDeviceGetLimit(pvalue, limit));
}

CUresult cuCtxSetLimit(int limit, size_t value) {
  CUcontext ctx = nullptr;
  if (auto err = contextOf(nullptr, ctx)) return err;
  return toCU(cudaDeviceSetLimit(limit, value));
}

// Preferences between caches a CPU does not have: kept and answered.
CUresult cuCtxGetCacheConfig(int *pconfig) {
  if (!pconfig) return CUDA_ERROR_INVALID_VALUE;
  CUcontext ctx = nullptr;
  if (auto err = contextOf(nullptr, ctx)) return err;
  *pconfig = ctx->cacheConfig;
  return CUDA_SUCCESS;
}

CUresult cuCtxSetCacheConfig(int config) {
  if (config < 0 || config > 3) return CUDA_ERROR_INVALID_VALUE;
  CUcontext ctx = nullptr;
  if (auto err = contextOf(nullptr, ctx)) return err;
  ctx->cacheConfig = config;
  return CUDA_SUCCESS;
}

CUresult cuCtxGetSharedMemConfig(int *pConfig) {
  if (!pConfig) return CUDA_ERROR_INVALID_VALUE;
  CUcontext ctx = nullptr;
  if (auto err = contextOf(nullptr, ctx)) return err;
  *pConfig = ctx->sharedConfig;
  return CUDA_SUCCESS;
}

CUresult cuCtxSetSharedMemConfig(int config) {
  if (config < 0 || config > 2) return CUDA_ERROR_INVALID_VALUE;
  CUcontext ctx = nullptr;
  if (auto err = contextOf(nullptr, ctx)) return err;
  ctx->sharedConfig = config;
  return CUDA_SUCCESS;
}

// No L2 line is kept from being replaced, so there is none to reset.
CUresult cuCtxResetPersistingL2Cache(void) {
  CUcontext ctx = nullptr;
  return contextOf(nullptr, ctx);
}

CUresult cuCtxGetStreamPriorityRange(int *leastPriority, int *greatestPriority) {
  return toCU(api().deviceGetStreamPriorityRange(leastPriority, greatestPriority));
}

// ── Primary contexts ────────────────────────────────────────────────────────

CUresult cuDevicePrimaryCtxRetain(CUcontext *pctx, CUdevice dev) { return toCU(api().retainPrimaryContext(pctx, dev)); }
CUresult cuDevicePrimaryCtxRelease(CUdevice dev) { return toCU(api().releasePrimaryContext(dev)); }
CUresult cuDevicePrimaryCtxRelease_v2(CUdevice dev) { return cuDevicePrimaryCtxRelease(dev); }
CUresult cuDevicePrimaryCtxReset(CUdevice dev) { return toCU(api().resetPrimaryContext(dev)); }
CUresult cuDevicePrimaryCtxReset_v2(CUdevice dev) { return cuDevicePrimaryCtxReset(dev); }

CUresult cuDevicePrimaryCtxSetFlags(CUdevice dev, unsigned int flags) {
  if (!validFlags(flags)) return CUDA_ERROR_INVALID_VALUE;
  vgre::api::Context *primary = nullptr;
  if (auto err = api().primaryContext(&primary, dev)) return toCU(err);
  primary->flags = flags;
  return CUDA_SUCCESS;
}
CUresult cuDevicePrimaryCtxSetFlags_v2(CUdevice dev, unsigned int flags) { return cuDevicePrimaryCtxSetFlags(dev, flags); }

CUresult cuDevicePrimaryCtxGetState(CUdevice dev, unsigned int *flags, int *active) {
  if (!flags || !active) return CUDA_ERROR_INVALID_VALUE;
  vgre::api::Context *primary = nullptr;
  if (auto err = api().primaryContext(&primary, dev)) return toCU(err);
  *flags = primary->flags;
  *active = primary->active();
  return CUDA_SUCCESS;
}

// ── Peers ───────────────────────────────────────────────────────────────────

CUresult cuDeviceCanAccessPeer(int *canAccessPeer, CUdevice dev, CUdevice peerDev) {
  return toCU(api().deviceCanAccessPeer(canAccessPeer, dev, peerDev));
}

CUresult cuCtxEnablePeerAccess(CUcontext peerContext, unsigned int flags) {
  if (flags) return CUDA_ERROR_INVALID_VALUE;
  if (!peerContext) return CUDA_ERROR_INVALID_CONTEXT;
  if (auto err = contextOf(peerContext, peerContext)) return err;
  return toCU(api().deviceEnablePeerAccess(peerContext->device, 0));
}

CUresult cuCtxDisablePeerAccess(CUcontext peerContext) {
  if (!peerContext) return CUDA_ERROR_INVALID_CONTEXT;
  if (auto err = contextOf(peerContext, peerContext)) return err;
  return toCU(api().deviceDisablePeerAccess(peerContext->device));
}

// ── Device queries ─────────────────────────────────────────────────────────

CUresult cuDeviceGetUuid(unsigned char *uuid, CUdevice dev) {
  return toCU(vgre::api::CUDAInterceptor::instance().deviceGetUuid(uuid, dev));
}
CUresult cuDeviceGetUuid_v2(unsigned char *uuid, CUdevice dev) { return cuDeviceGetUuid(uuid, dev); }

CUresult cuDeviceGetTexture1DLinearMaxWidth(size_t *maxWidth,
                                            int fmt, int numChannels,
                                            CUdevice dev) {
  (void)dev;
  if (!maxWidth) return CUDA_ERROR_INVALID_VALUE;
  // Conservative limit for CPU emulation
  size_t bytesPerElement = 0;
  switch (fmt) {
    case 0x01: bytesPerElement = 1; break;  // 8-bit unsigned
    case 0x02: bytesPerElement = 2; break;  // 16-bit unsigned
    case 0x03: bytesPerElement = 4; break;  // 32-bit unsigned
    case 0x20: bytesPerElement = 4; break;  // float
    default:   bytesPerElement = 4; break;
  }
  *maxWidth = (1024ULL * 1024 * 1024) / (bytesPerElement * std::max(1, numChannels));
  return CUDA_SUCCESS;
}

CUresult cuDeviceGetP2PAttribute(int *value, int attrib, int srcDevice, int dstDevice) {
  (void)srcDevice; (void)dstDevice;
  if (!value) return CUDA_ERROR_INVALID_VALUE;
  // In single-node CPU emulation, P2P is always possible between any devices
  if (attrib == 1) { // CU_DEVICE_P2P_ATTRIBUTE_PERFORMANCE_RANK
    *value = 0; // Best rank (same node)
  } else if (attrib == 2) { // CU_DEVICE_P2P_ATTRIBUTE_ACCESS_SUPPORTED
    *value = 1; // Supported
  } else if (attrib == 3) { // CU_DEVICE_P2P_ATTRIBUTE_NATIVE_ATOMIC_SUPPORTED
    *value = 0; // Not supported in CPU emulation
  } else {
    *value = 0;
  }
  return CUDA_SUCCESS;
}

CUresult cuDeviceGetGraphMemAttribute(CUdevice device, int attr, void *value) {
  return toCU(vgre::api::CUDAInterceptor::instance().graphMemAttribute(device, attr, value, false));
}

CUresult cuDeviceSetGraphMemAttribute(CUdevice device, int attr, void *value) {
  return toCU(vgre::api::CUDAInterceptor::instance().graphMemAttribute(device, attr, value, true));
}

CUresult cuDeviceGraphMemTrim(CUdevice device) { return toCU(vgre::api::CUDAInterceptor::instance().graphMemTrim(device)); }

CUresult cuDeviceFlushGPUDirectRDMAWrites(int scope) {
  (void)scope;
  return CUDA_SUCCESS; // No-op: no RDMA in CPU emulation
}

// ── cuFuncGetAttribute / cuFuncSetAttribute ────────────────────────────────────
// Driver-level function attribute query/set. Mirrors the runtime-level
// cudaFuncGetAttributes / cudaFuncSetAttribute; here CUfunction is the
// JIT-compiled function handle (CUfunction = vgre::api::CUfunction).

enum CUfunction_attribute {
    CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK       = 0,
    CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES           = 1,
    CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES            = 2,
    CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES            = 3,
    CU_FUNC_ATTRIBUTE_NUM_REGS                    = 4,
    CU_FUNC_ATTRIBUTE_PTX_VERSION                 = 5,
    CU_FUNC_ATTRIBUTE_BINARY_VERSION              = 6,
    CU_FUNC_ATTRIBUTE_CACHE_MODE_CA               = 7,
    CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8,
    CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT = 9,
    CU_FUNC_ATTRIBUTE_CLUSTER_SIZE_MUST_BE_SET    = 10,
    CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_WIDTH      = 11,
    CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_HEIGHT     = 12,
    CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_DEPTH      = 13,
    CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED = 14,
    CU_FUNC_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE = 15,
};

namespace {
std::mutex g_functionAttributeMutex;
std::map<CUfunction, std::map<int, int>> g_functionAttributes;   // set by cuFuncSetAttribute
}

CUresult cuFuncGetAttribute(int *pi, int attrib, CUfunction hfunc) {
  if (!pi || attrib < 0 || attrib > CU_FUNC_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE) return CUDA_ERROR_INVALID_VALUE;
  auto &engine = vgre::core::RuntimeEngine::instance();
  if (!engine.isInitialized()) return CUDA_ERROR_NOT_INITIALIZED;
  vgre::core::RuntimeEngine::KernelAttributes k;
  if (!engine.kernelAttributes(hfunc, k)) return CUDA_ERROR_INVALID_HANDLE;
  {
    std::lock_guard<std::mutex> lock(g_functionAttributeMutex);
    const auto f = g_functionAttributes.find(hfunc);
    if (f != g_functionAttributes.end()) {
      const auto set = f->second.find(attrib);
      if (set != f->second.end()) { *pi = set->second; return CUDA_SUCCESS; }
    }
  }
  const int device = engine.getDevice().getProperties().computeCapability;
  switch (attrib) {
  case CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK: *pi = k.maxThreadsPerBlock; break;
  case CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES:     *pi = static_cast<int>(k.sharedBytes); break;
  case CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES:      *pi = static_cast<int>(k.constBytes); break;
  case CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES:      *pi = static_cast<int>(k.localBytes); break;
  case CU_FUNC_ATTRIBUTE_NUM_REGS:              *pi = k.registers; break;
  case CU_FUNC_ATTRIBUTE_PTX_VERSION:           *pi = k.computeCapability ? k.computeCapability : device; break;
  case CU_FUNC_ATTRIBUTE_BINARY_VERSION:        *pi = device; break;   // translated for this device
  case CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: *pi = 49152 - static_cast<int>(std::min<size_t>(k.sharedBytes, 49152)); break;
  case CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT: *pi = -1; break;   // the driver's choice
  default: *pi = 0; break;                      // no cache preference, no cluster requirements
  }
  return CUDA_SUCCESS;
}

// Deprecated; a preference between caches a CPU does not have.
CUresult cuFuncSetCacheConfig(CUfunction hfunc, int config) {
  vgre::core::RuntimeEngine::KernelAttributes k;
  if (config < 0 || config > 3) return CUDA_ERROR_INVALID_VALUE;
  return vgre::core::RuntimeEngine::instance().kernelAttributes(hfunc, k) ? CUDA_SUCCESS : CUDA_ERROR_INVALID_HANDLE;
}

CUresult cuFuncSetAttribute(CUfunction hfunc, int attrib, int val) {
  const bool carveout = attrib == CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT;
  if (attrib < CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES || attrib > CU_FUNC_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE)
    return CUDA_ERROR_INVALID_VALUE;            // the others are the compiler's to say
  if (val < (carveout ? -1 : 0) || (carveout && val > 100)) return CUDA_ERROR_INVALID_VALUE;
  vgre::core::RuntimeEngine::KernelAttributes k;
  if (!vgre::core::RuntimeEngine::instance().kernelAttributes(hfunc, k)) return CUDA_ERROR_INVALID_HANDLE;
  std::lock_guard<std::mutex> lock(g_functionAttributeMutex);
  g_functionAttributes[hfunc][attrib] = val;
  return CUDA_SUCCESS;
}

} // extern "C"
