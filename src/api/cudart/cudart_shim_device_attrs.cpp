/**
 * VGRE CUDART Shim — Device & Function Attributes
 *
 * P1.21: cudaFuncGetAttributes, cudaFuncSetCacheConfig, cudaFuncSetSharedMemConfig,
 *         cudaDeviceGetLimit / SetLimit, cudaDeviceGetCacheConfig / SetCacheConfig,
 *         cudaDeviceGetSharedMemConfig / SetSharedMemConfig, cudaChooseDevice,
 *         cudaThreadExit / Synchronize / SetLimit / GetLimit,
 *         cudaDeviceGetP2PAttribute, cudaDeviceFlushGPUDirectRDMAWrites,
 *         cudaDeviceGetGraphMemAttribute / SetGraphMemAttribute,
 *         cudaLaunchKernelExC / cudaLaunchConfig.
 */

#include "vgre/core/device_residency.h"
#include "vgre/api/cuda_interceptor.h"
#include "vgre/core/runtime_engine.h"
#include "vgre/core/virtual_gpu_device.h"
#include "vgre/common/logger.h"
#include "vgre/common/platform.h"
#include "vgre/common/types.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <map>
#include <unordered_map>
#if defined(_WIN32)
#include <windows.h>  // MEMORYSTATUSEX, GlobalMemoryStatusEx
#else
#include <unistd.h>   // sysconf
#endif

using namespace vgre::api;

// ── cudaFuncAttributes ────────────────────────────────────────────────────────

struct cudaFuncAttributes {
    size_t sharedSizeBytes;      // static shared memory per block
    size_t constSizeBytes;       // constant memory usage
    size_t localSizeBytes;       // local memory per thread
    int    maxThreadsPerBlock;   // max block size
    int    numRegs;              // registers per thread
    int    ptxVersion;           // PTX version (compute capability minor*10+major)
    int    binaryVersion;        // cubin version
    int    cacheModeCA;          // cache mode set for function
    int    maxDynamicSharedSizeBytes; // max allowed dynamic smem per block
    int    preferredShmemCarveout;    // shared memory / L1 split preference
    int    clusterDimMustBeSet;       // thread block clusters (sm_90)
    int    requiredClusterWidth, requiredClusterHeight, requiredClusterDepth;
    int    clusterSchedulingPolicyPreference;
    int    nonPortableClusterSizeAllowed;
};

// Forward declarations from cudart_shim.cpp (same library).
std::string vgre_lookup_kernel_name(const void *hostFn);
std::string vgre_lookup_kernel_source(const void *hostFn);

// ── Per-device limit tracking ─────────────────────────────────────────────────

namespace {

// Detect available physical RAM pages.  Returns 0 on unsupported platforms.
static size_t hostPhysicalRamBytes() {
#if defined(_WIN32)
    MEMORYSTATUSEX ms; ms.dwLength = sizeof(ms);
    return GlobalMemoryStatusEx(&ms) ? static_cast<size_t>(ms.ullTotalPhys) : 0;
#elif defined(_SC_PHYS_PAGES) && defined(_SC_PAGE_SIZE)
    long pages = sysconf(_SC_PHYS_PAGES);
    long psize = sysconf(_SC_PAGE_SIZE);
    if (pages > 0 && psize > 0)
        return static_cast<size_t>(pages) * static_cast<size_t>(psize);
    return 0;
#else
    return 0;
#endif
}

// Compute the default malloc heap as min(totalRam/16, 512MB), but at least 8MB.
static size_t defaultMallocHeapSize() {
    size_t ram = hostPhysicalRamBytes();
    if (ram > 0) {
        size_t proposed = ram / 16;
        constexpr size_t kMax = 512ULL << 20;  // 512 MB cap
        constexpr size_t kMin = 8ULL << 20;    // 8 MB floor
        return std::min(std::max(proposed, kMin), kMax);
    }
    return 8ULL << 20;  // safe default when detection fails
}

struct DeviceLimits {
    size_t stackSize         = 8192;                    // cudaLimitStackSize (8 KB)
    size_t printfFifoSize    = 1 << 20;                 // cudaLimitPrintfFifoSize (1 MB)
    size_t mallocHeapSize    = defaultMallocHeapSize(); // cudaLimitMallocHeapSize — dynamic
    size_t devRuntimeSyncDepth = 2;       // cudaLimitDevRuntimeSyncDepth
    size_t devRuntimePendingLaunchCount = 2048; // cudaLimitDevRuntimePendingLaunchCount
    size_t maxL2FetchGranularity = 128;   // cudaLimitMaxL2FetchGranularity
    size_t persistingL2CacheSize = 0;     // cudaLimitPersistingL2CacheSize
};

std::mutex g_limitMu;
DeviceLimits g_limits[4];  // indexed by device id

// cudaLimit enum values (matching CUDA headers)
constexpr int cudaLimitStackSize                        = 0x00;
constexpr int cudaLimitPrintfFifoSize                   = 0x01;
constexpr int cudaLimitMallocHeapSize                   = 0x02;
constexpr int cudaLimitDevRuntimeSyncDepth              = 0x03;
constexpr int cudaLimitDevRuntimePendingLaunchCount     = 0x04;
constexpr int cudaLimitMaxL2FetchGranularity            = 0x05;
constexpr int cudaLimitPersistingL2CacheSize            = 0x06;

// cudaCacheConfig enum
constexpr int cudaFuncCachePreferNone   = 0;
constexpr int cudaFuncCachePreferShared = 1;
constexpr int cudaFuncCachePreferL1     = 2;
constexpr int cudaFuncCachePreferEqual  = 3;

// cudaSharedMemConfig enum
constexpr int cudaSharedMemBankSizeDefault  = 0;
constexpr int cudaSharedMemBankSizeFourByte = 1;
constexpr int cudaSharedMemBankSizeEightByte = 2;

// Per-device cache and shared-mem config (not meaningfully enforced on CPU)
int g_cacheConfig[4]     = {cudaFuncCachePreferNone, cudaFuncCachePreferNone,
                             cudaFuncCachePreferNone, cudaFuncCachePreferNone};
int g_sharedMemConfig[4] = {cudaSharedMemBankSizeDefault, cudaSharedMemBankSizeDefault,
                             cudaSharedMemBankSizeDefault, cudaSharedMemBankSizeDefault};

// Per-function attributes set by cudaFuncSetAttribute, by enum cudaFuncAttribute.
enum : int { kMaxDynamicShared = 8, kCarveout, kClusterDimMustBeSet, kClusterWidth, kClusterHeight, kClusterDepth,
             kNonPortableCluster, kClusterPolicy, kFuncAttributeEnd };
std::unordered_map<const void *, std::map<int, int>> g_funcAttributes;

// Per-device graph memory pool attribute: graph pool reserved memory (bytes).
std::unordered_map<int, size_t> g_graphMemReserved;
std::unordered_map<int, size_t> g_graphMemUsed;

size_t *getLimitField(int device, int limit) {
    if (device < 0 || device >= 4) return nullptr;
    auto &l = g_limits[device];
    switch (limit) {
    case cudaLimitStackSize:                    return &l.stackSize;
    case cudaLimitPrintfFifoSize:               return &l.printfFifoSize;
    case cudaLimitMallocHeapSize:               return &l.mallocHeapSize;
    case cudaLimitDevRuntimeSyncDepth:          return &l.devRuntimeSyncDepth;
    case cudaLimitDevRuntimePendingLaunchCount: return &l.devRuntimePendingLaunchCount;
    case cudaLimitMaxL2FetchGranularity:        return &l.maxL2FetchGranularity;
    case cudaLimitPersistingL2CacheSize:        return &l.persistingL2CacheSize;
    default: return nullptr;
    }
}

} // namespace

// ── cudaFuncGetAttributes ─────────────────────────────────────────────────────

extern "C" cudaError_t cudaFuncGetAttributes(
        cudaFuncAttributes *attr, const void *func) {
    if (!attr || !func) return recordError(cudaErrorInvalidValue);

    const std::string name = vgre_lookup_kernel_name(func);
    if (name.empty()) return recordError(cudaErrorInvalidDeviceFunction);
    int device = 0;
    if (const cudaError_t e = CUDAInterceptor::instance().getDevice(&device); e != cudaSuccess) return recordError(e);   // initializes, too
    auto &re = vgre::core::RuntimeEngine::instance();
    vgre::core::RuntimeEngine::KernelAttributes k;
    if (!re.kernelAttributes(name, vgre_lookup_kernel_source(func), k)) return recordError(cudaErrorInvalidDeviceFunction);

    memset(attr, 0, sizeof(*attr));
    attr->sharedSizeBytes    = k.sharedBytes;
    attr->constSizeBytes     = k.constBytes;
    attr->localSizeBytes     = k.localBytes;
    attr->maxThreadsPerBlock = k.maxThreadsPerBlock;
    attr->numRegs            = k.registers;
    attr->binaryVersion      = re.getDevice(device).getProperties().computeCapability;   // translated for this device
    attr->ptxVersion         = k.computeCapability ? k.computeCapability : attr->binaryVersion;
    std::lock_guard<std::mutex> lk(g_limitMu);
    attr->cacheModeCA        = g_cacheConfig[device >= 0 && device < 4 ? device : 0];
    const auto &set = g_funcAttributes[func];
    const auto value = [&set](int which, int otherwise) {
        const auto it = set.find(which);
        return recordError(it != set.end() ? it->second : otherwise);
    };
    attr->maxDynamicSharedSizeBytes = value(kMaxDynamicShared, 49152 - (int)std::min<size_t>(k.sharedBytes, 49152));
    attr->preferredShmemCarveout    = value(kCarveout, -1);      // -1: the driver's choice
    attr->clusterDimMustBeSet       = value(kClusterDimMustBeSet, 0);
    attr->requiredClusterWidth      = value(kClusterWidth, 0);
    attr->requiredClusterHeight     = value(kClusterHeight, 0);
    attr->requiredClusterDepth      = value(kClusterDepth, 0);
    attr->clusterSchedulingPolicyPreference = value(kClusterPolicy, 0);
    attr->nonPortableClusterSizeAllowed     = value(kNonPortableCluster, 0);
    return cudaSuccess;
}

// ── cudaFuncSetCacheConfig / cudaFuncSetSharedMemConfig ───────────────────────
// On CPU these are no-ops; we record the requested configuration so queries return it.

// ── cudaFuncSetAttribute ──────────────────────────────────────────────────────
// Kept per function and reported by cudaFuncGetAttributes. A launch's shared memory is
// allocated as it asks, so neither attribute changes what runs.

extern "C" cudaError_t cudaFuncSetAttribute(
        const void *func, int attr, int value) {
    if (!func || vgre_lookup_kernel_name(func).empty()) return recordError(cudaErrorInvalidDeviceFunction);
    if (attr < kMaxDynamicShared || attr >= kFuncAttributeEnd) return recordError(cudaErrorInvalidValue);
    if (value < (attr == kCarveout ? -1 : 0) || (attr == kCarveout && value > 100)) return recordError(cudaErrorInvalidValue);
    std::lock_guard<std::mutex> lk(g_limitMu);
    g_funcAttributes[func][attr] = value;
    return cudaSuccess;
}

extern "C" cudaError_t cudaFuncSetCacheConfig(
        const void *func, int cacheConfig) {
    (void)func;
    int device = 0;
    CUDAInterceptor::instance().getDevice(&device);
    if (device >= 0 && device < 4) {
        std::lock_guard<std::mutex> lk(g_limitMu);
        g_cacheConfig[device] = cacheConfig;
    }
    return cudaSuccess;
}

extern "C" cudaError_t cudaFuncSetSharedMemConfig(
        const void *func, int config) {
    (void)func;
    int device = 0;
    CUDAInterceptor::instance().getDevice(&device);
    if (device >= 0 && device < 4) {
        std::lock_guard<std::mutex> lk(g_limitMu);
        g_sharedMemConfig[device] = config;
    }
    return cudaSuccess;
}

// ── cudaDeviceGetLimit / SetLimit ─────────────────────────────────────────────

extern "C" cudaError_t cudaDeviceGetLimit(size_t *pValue, int limit) {
    if (!pValue) return recordError(cudaErrorInvalidValue);
    int device = 0;
    CUDAInterceptor::instance().getDevice(&device);
    std::lock_guard<std::mutex> lk(g_limitMu);
    size_t *f = getLimitField(device, limit);
    if (!f) return recordError(cudaErrorUnsupportedLimit);
    *pValue = *f;
    return cudaSuccess;
}

extern "C" cudaError_t cudaDeviceSetLimit(int limit, size_t value) {
    int device = 0;
    CUDAInterceptor::instance().getDevice(&device);
    std::lock_guard<std::mutex> lk(g_limitMu);
    size_t *f = getLimitField(device, limit);
    if (!f) return recordError(cudaErrorUnsupportedLimit);
    *f = value;
    return cudaSuccess;
}

// ── cudaThreadSetLimit / GetLimit (legacy 1.x wrappers) ───────────────────────

extern "C" cudaError_t cudaThreadSetLimit(int limit, size_t value) {
    return recordError(cudaDeviceSetLimit(limit, value));
}

extern "C" cudaError_t cudaThreadGetLimit(size_t *pValue, int limit) {
    return recordError(cudaDeviceGetLimit(pValue, limit));
}

// ── cudaDeviceGetCacheConfig / SetCacheConfig ─────────────────────────────────

extern "C" cudaError_t cudaDeviceGetCacheConfig(int *pCacheConfig) {
    if (!pCacheConfig) return recordError(cudaErrorInvalidValue);
    int device = 0;
    CUDAInterceptor::instance().getDevice(&device);
    std::lock_guard<std::mutex> lk(g_limitMu);
    *pCacheConfig = (device >= 0 && device < 4) ? g_cacheConfig[device]
                                                 : cudaFuncCachePreferNone;
    return cudaSuccess;
}

extern "C" cudaError_t cudaDeviceSetCacheConfig(int cacheConfig) {
    int device = 0;
    CUDAInterceptor::instance().getDevice(&device);
    if (device >= 0 && device < 4) {
        std::lock_guard<std::mutex> lk(g_limitMu);
        g_cacheConfig[device] = cacheConfig;
    }
    return cudaSuccess;
}

// ── cudaDeviceGetSharedMemConfig / SetSharedMemConfig ────────────────────────

extern "C" cudaError_t cudaDeviceGetSharedMemConfig(int *pConfig) {
    if (!pConfig) return recordError(cudaErrorInvalidValue);
    int device = 0;
    CUDAInterceptor::instance().getDevice(&device);
    std::lock_guard<std::mutex> lk(g_limitMu);
    *pConfig = (device >= 0 && device < 4) ? g_sharedMemConfig[device]
                                            : cudaSharedMemBankSizeDefault;
    return cudaSuccess;
}

extern "C" cudaError_t cudaDeviceSetSharedMemConfig(int config) {
    int device = 0;
    CUDAInterceptor::instance().getDevice(&device);
    if (device >= 0 && device < 4) {
        std::lock_guard<std::mutex> lk(g_limitMu);
        g_sharedMemConfig[device] = config;
    }
    return cudaSuccess;
}

// ── Device properties ─────────────────────────────────────────────────────────
// Two structs go by the name of cudaDeviceProp: CUDA 12's headers call the _v2 function, CUDA
// 13's, whose struct lost eight fields, the one without a suffix. (CUDA 11 used that name for
// the longer struct; a program built for it has to be rebuilt.)

namespace {
struct cudaDeviceProp13 {
    char name[256];
    unsigned char uuid[16];
    char luid[8];
    unsigned int luidDeviceNodeMask;
    size_t totalGlobalMem, sharedMemPerBlock;
    int regsPerBlock, warpSize;
    size_t memPitch;
    int maxThreadsPerBlock, maxThreadsDim[3], maxGridSize[3];
    size_t totalConstMem;
    int major, minor;
    size_t textureAlignment, texturePitchAlignment;
    int multiProcessorCount, integrated, canMapHostMemory;
    int maxTexture1D, maxTexture1DMipmap, maxTexture2D[2], maxTexture2DMipmap[2], maxTexture2DLinear[3], maxTexture2DGather[2];
    int maxTexture3D[3], maxTexture3DAlt[3], maxTextureCubemap, maxTexture1DLayered[2], maxTexture2DLayered[3], maxTextureCubemapLayered[2];
    int maxSurface1D, maxSurface2D[2], maxSurface3D[3], maxSurface1DLayered[2], maxSurface2DLayered[3], maxSurfaceCubemap, maxSurfaceCubemapLayered[2];
    size_t surfaceAlignment;
    int concurrentKernels, ECCEnabled, pciBusID, pciDeviceID, pciDomainID, tccDriver, asyncEngineCount, unifiedAddressing;
    int memoryBusWidth, l2CacheSize, persistingL2CacheMaxSize, maxThreadsPerMultiProcessor;
    int streamPrioritiesSupported, globalL1CacheSupported, localL1CacheSupported;
    size_t sharedMemPerMultiprocessor;
    int regsPerMultiprocessor, managedMemory, isMultiGpuBoard, multiGpuBoardGroupID, hostNativeAtomicSupported;
    int pageableMemoryAccess, concurrentManagedAccess, computePreemptionSupported, canUseHostPointerForRegisteredMem, cooperativeLaunch;
    size_t sharedMemPerBlockOptin;
    int pageableMemoryAccessUsesHostPageTables, directManagedMemAccessFromHost, maxBlocksPerMultiProcessor, accessPolicyMaxWindowSize;
    size_t reservedSharedMemPerBlock;
    int hostRegisterSupported, sparseCudaArraySupported, hostRegisterReadOnlySupported, timelineSemaphoreInteropSupported;
    int memoryPoolsSupported, gpuDirectRDMASupported;
    unsigned int gpuDirectRDMAFlushWritesOptions;
    int gpuDirectRDMAWritesOrdering;
    unsigned int memoryPoolSupportedHandleTypes;
    int deferredMappingCudaArraySupported, ipcEventSupported, clusterLaunch, unifiedFunctionPointers;
    int deviceNumaConfig, deviceNumaId, mpsEnabled, hostNumaId;
    unsigned int gpuPciDeviceID, gpuPciSubsystemID;
    int hostNumaMultinodeIpcSupported;
    int reserved[56];
};
#if INTPTR_MAX == INT64_MAX
static_assert(sizeof(cudaDeviceProp_t) == 1032 && offsetof(cudaDeviceProp_t, multiProcessorCount) == 388 &&
              offsetof(cudaDeviceProp_t, unifiedFunctionPointers) == 776, "CUDA 12's struct");
static_assert(sizeof(cudaDeviceProp13) == 1008 && offsetof(cudaDeviceProp13, multiProcessorCount) == 384 &&
              offsetof(cudaDeviceProp13, unifiedFunctionPointers) == 752, "CUDA 13's struct");
#endif

// Every field the two structs have in common; `f(to, from)` for each.
template <class A, class B, class F> void commonFields(A &a, B &b, F f) {
#define VGRE_FIELDS(X)                                                                                                 \
    X(name) X(uuid) X(luid) X(luidDeviceNodeMask) X(totalGlobalMem) X(sharedMemPerBlock) X(regsPerBlock) X(warpSize)   \
    X(memPitch) X(maxThreadsPerBlock) X(maxThreadsDim) X(maxGridSize) X(totalConstMem) X(major) X(minor)               \
    X(textureAlignment) X(texturePitchAlignment) X(multiProcessorCount) X(integrated) X(canMapHostMemory)              \
    X(maxTexture1D) X(maxTexture1DMipmap) X(maxTexture2D) X(maxTexture2DMipmap) X(maxTexture2DLinear)                  \
    X(maxTexture2DGather) X(maxTexture3D) X(maxTexture3DAlt) X(maxTextureCubemap) X(maxTexture1DLayered)               \
    X(maxTexture2DLayered) X(maxTextureCubemapLayered) X(maxSurface1D) X(maxSurface2D) X(maxSurface3D)                 \
    X(maxSurface1DLayered) X(maxSurface2DLayered) X(maxSurfaceCubemap) X(maxSurfaceCubemapLayered) X(surfaceAlignment) \
    X(concurrentKernels) X(ECCEnabled) X(pciBusID) X(pciDeviceID) X(pciDomainID) X(tccDriver) X(asyncEngineCount)      \
    X(unifiedAddressing) X(memoryBusWidth) X(l2CacheSize) X(persistingL2CacheMaxSize) X(maxThreadsPerMultiProcessor)   \
    X(streamPrioritiesSupported) X(globalL1CacheSupported) X(localL1CacheSupported) X(sharedMemPerMultiprocessor)      \
    X(regsPerMultiprocessor) X(managedMemory) X(isMultiGpuBoard) X(multiGpuBoardGroupID) X(hostNativeAtomicSupported)  \
    X(pageableMemoryAccess) X(concurrentManagedAccess) X(computePreemptionSupported)                                   \
    X(canUseHostPointerForRegisteredMem) X(cooperativeLaunch) X(sharedMemPerBlockOptin)                                \
    X(pageableMemoryAccessUsesHostPageTables) X(directManagedMemAccessFromHost) X(maxBlocksPerMultiProcessor)          \
    X(accessPolicyMaxWindowSize) X(reservedSharedMemPerBlock) X(hostRegisterSupported) X(sparseCudaArraySupported)     \
    X(hostRegisterReadOnlySupported) X(timelineSemaphoreInteropSupported) X(memoryPoolsSupported)                      \
    X(gpuDirectRDMASupported) X(gpuDirectRDMAFlushWritesOptions) X(gpuDirectRDMAWritesOrdering)                        \
    X(memoryPoolSupportedHandleTypes) X(deferredMappingCudaArraySupported) X(ipcEventSupported) X(clusterLaunch)       \
    X(unifiedFunctionPointers)
#define VGRE_FIELD(field)                                                                                              \
    static_assert(sizeof(a.field) == sizeof(b.field), "the same field");                                               \
    f(&a.field, &b.field, sizeof(a.field));
    VGRE_FIELDS(VGRE_FIELD)
#undef VGRE_FIELD
#undef VGRE_FIELDS
}
const auto kCopyField = [](void *to, const void *from, size_t bytes) { std::memcpy(to, from, bytes); };
}  // namespace

extern "C" VGRE_PUBLIC_API cudaError_t cudaGetDeviceProperties_v2(cudaDeviceProp_t *prop, int device) {
    return recordError(CUDAInterceptor::instance().getDeviceProperties(prop, device));
}

extern "C" VGRE_PUBLIC_API cudaError_t cudaGetDeviceProperties(cudaDeviceProp13 *prop, int device) {
    auto &api = CUDAInterceptor::instance();
    cudaDeviceProp_t p;
    if (!prop) return recordError(cudaErrorInvalidValue);
    if (auto err = api.getDeviceProperties(&p, device)) return recordError(err);
    std::memset(prop, 0, sizeof *prop);
    commonFields(*prop, p, kCopyField);
    api.deviceGetAttribute(&prop->deviceNumaConfig, 130, device);
    api.deviceGetAttribute(&prop->deviceNumaId, 131, device);
    api.deviceGetAttribute(&prop->mpsEnabled, 133, device);
    api.deviceGetAttribute(&prop->hostNumaId, 134, device);
    return cudaSuccess;
}

extern "C" VGRE_PUBLIC_API cudaError_t cudaChooseDevice(int *device, const cudaDeviceProp13 *prop) {
    if (!device || !prop) return recordError(cudaErrorInvalidValue);
    cudaDeviceProp_t p{};
    commonFields(p, *prop, kCopyField);
    return recordError(CUDAInterceptor::instance().chooseDevice(device, p));
}

// ── cudaThreadExit / Synchronize (legacy) ────────────────────────────────────

extern "C" cudaError_t cudaThreadExit(void) {
    // Equivalent to cudaDeviceReset() for the calling thread.
    return recordError(CUDAInterceptor::instance().deviceReset());
}

extern "C" cudaError_t cudaThreadSynchronize(void) {
    return recordError(CUDAInterceptor::instance().deviceSynchronize());
}

// ── cudaDeviceGetP2PAttribute ─────────────────────────────────────────────────

// cudaDevP2PAttr enum values
constexpr int cudaDevP2PAttrPerformanceRank              = 1;
constexpr int cudaDevP2PAttrAccessSupported              = 2;
constexpr int cudaDevP2PAttrNativeAtomicSupported        = 3;
constexpr int cudaDevP2PAttrCudaArrayAccessSupported     = 4;

extern "C" cudaError_t cudaDeviceGetP2PAttribute(
        int *value, int attr, int srcDevice, int dstDevice) {
    if (!value) return recordError(cudaErrorInvalidValue);
    int count = 0;
    CUDAInterceptor::instance().getDeviceCount(&count);
    if (srcDevice < 0 || srcDevice >= count ||
        dstDevice < 0 || dstDevice >= count)
        return recordError(cudaErrorInvalidDevice);

    switch (attr) {
    case cudaDevP2PAttrPerformanceRank:
        *value = 0;   // all devices have the same rank in CPU emulation
        break;
    case cudaDevP2PAttrAccessSupported: {
        // Check if peer access is enabled via MemoryManager.
        auto &re = vgre::core::RuntimeEngine::instance();
        int can = 0;
        re.deviceCanAccessPeer(srcDevice, dstDevice, &can);
        *value = can;
        break;
    }
    case cudaDevP2PAttrNativeAtomicSupported:
    case cudaDevP2PAttrCudaArrayAccessSupported:
        *value = 0;   // conservative: not supported in CPU model
        break;
    default:
        return recordError(cudaErrorInvalidValue);
    }
    return cudaSuccess;
}

// ── cudaDeviceFlushGPUDirectRDMAWrites ────────────────────────────────────────
// What other devices wrote to the memory is there already; after the call the host's view of it is
// what kernels on a GPU see.

extern "C" cudaError_t cudaDeviceFlushGPUDirectRDMAWrites(int target, int scope) {
    VGRE_HOST_ACCESS();
    if (target != 0 || (scope != 100 && scope != 200)) return recordError(cudaErrorInvalidValue);
    if (auto err = CUDAInterceptor::instance().useDevice()) return recordError(err);
    return cudaSuccess;
}

// ── cudaDeviceGetGraphMemAttribute / SetGraphMemAttribute ─────────────────────

// cudaGraphMemAttr enum values
constexpr int cudaGraphMemAttrUsedMemCurrent  = 0;
constexpr int cudaGraphMemAttrUsedMemHigh     = 1;
constexpr int cudaGraphMemAttrReservedMemCurrent = 2;
constexpr int cudaGraphMemAttrReservedMemHigh = 3;

extern "C" cudaError_t cudaDeviceGetGraphMemAttribute(
        int device, int attr, void *value) {
    if (!value) return recordError(cudaErrorInvalidValue);
    int count = 0;
    CUDAInterceptor::instance().getDeviceCount(&count);
    if (device < 0 || device >= count) return recordError(cudaErrorInvalidDevice);

    std::lock_guard<std::mutex> lk(g_limitMu);
    uint64_t v = 0;
    switch (attr) {
    case cudaGraphMemAttrUsedMemCurrent:
    case cudaGraphMemAttrUsedMemHigh: {
        auto it = g_graphMemUsed.find(device);
        v = (it != g_graphMemUsed.end()) ? it->second : 0;
        break;
    }
    case cudaGraphMemAttrReservedMemCurrent:
    case cudaGraphMemAttrReservedMemHigh: {
        auto it = g_graphMemReserved.find(device);
        v = (it != g_graphMemReserved.end()) ? it->second : 0;
        break;
    }
    default:
        return recordError(cudaErrorInvalidValue);
    }
    *static_cast<uint64_t *>(value) = v;
    return cudaSuccess;
}

extern "C" cudaError_t cudaDeviceSetGraphMemAttribute(
        int device, int attr, void *value) {
    if (!value) return recordError(cudaErrorInvalidValue);
    int count = 0;
    CUDAInterceptor::instance().getDeviceCount(&count);
    if (device < 0 || device >= count) return recordError(cudaErrorInvalidDevice);

    uint64_t v = *static_cast<uint64_t *>(value);
    std::lock_guard<std::mutex> lk(g_limitMu);
    switch (attr) {
    case cudaGraphMemAttrReservedMemCurrent:
    case cudaGraphMemAttrReservedMemHigh:
        g_graphMemReserved[device] = v;
        break;
    default:
        return recordError(cudaErrorInvalidValue);
    }
    return cudaSuccess;
}

// ── cudaLaunchKernelExC / cudaLaunchConfig ─────────────────────────────────────
// Extended kernel launch with configuration struct.  Converts to the existing
// launch path.

struct cudaLaunchConfig_t {
    struct { unsigned int x, y, z; } gridDim;
    struct { unsigned int x, y, z; } blockDim;
    unsigned int  dynamicSmemBytes;
    cudaStream_t  stream;
    void         *attrs;     // cudaLaunchAttribute array (unused in VGRE)
    unsigned int  numAttrs;
};

extern "C" cudaError_t cudaLaunchKernelExC(
        const cudaLaunchConfig_t *config,
        const void *func,
        void **args) {
    if (!config || !func) return recordError(cudaErrorInvalidValue);

    std::string kname  = vgre_lookup_kernel_name(func);
    std::string ksrc   = vgre_lookup_kernel_source(func);
    if (kname.empty() || ksrc.empty())
        return recordError(cudaErrorInvalidDeviceFunction);

    vgre::dim3 grid(config->gridDim.x, config->gridDim.y, config->gridDim.z);
    vgre::dim3 block(config->blockDim.x, config->blockDim.y, config->blockDim.z);
    if (grid.x == 0)  grid.x  = 1;
    if (block.x == 0) block.x = 1;

    return recordError(CUDAInterceptor::instance().launchKernel(
        kname, ksrc, grid, block, args,
        static_cast<size_t>(config->dynamicSmemBytes),
        static_cast<vgre::StreamId>(config->stream)));
}

