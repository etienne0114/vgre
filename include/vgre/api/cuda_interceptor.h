#ifndef VGRE_API_CUDA_INTERCEPTOR_H
#define VGRE_API_CUDA_INTERCEPTOR_H

#include "vgre/common/error_codes.h"
#include "vgre/common/types.h"
#include "vgre/core/event.h"
#include "vgre/core/graph_manager.h"
#include "vgre/core/texture_manager.h"
#include <cstddef>
#include <array>
#include <atomic>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <map>
#include <unordered_map>
#include <vector>
#include <unordered_set>

namespace vgre {
namespace os { class SharedMemory; }
namespace core { struct Mapping; }
namespace api {

// ── CUDA-compatible error type ─────────────────────────────────────────────
using cudaError_t = int;
#define VGRE_CUDA_ERROR(name, value, message) constexpr cudaError_t name = value;
#include "vgre/api/cuda_errors.def"
constexpr cudaError_t cudaErrorNotInitialized = cudaErrorInitializationError;

// ── CUDA Driver API Types ──────────────────────────────────────────────────
using CUmodule = ModuleHandle;
using CUfunction = KernelId;

// ── CUDA memcpy direction ──────────────────────────────────────────────────
enum cudaMemcpyKind_t {
  cudaMemcpyHostToHost = 0,
  cudaMemcpyHostToDevice = 1,
  cudaMemcpyDeviceToHost = 2,
  cudaMemcpyDeviceToDevice = 3,
  cudaMemcpyDefault = 4   // the direction follows from the pointers
};

// ── CUDA-compatible device properties ──────────────────────────────────────
// CUDA 11's and 12's cudaDeviceProp, which cudaGetDeviceProperties_v2 fills. CUDA 13's, without
// the fields it dropped, is in cudart_shim_device_attrs.cpp.
struct cudaDeviceProp_t {
  char name[256];
  unsigned char uuid[16];
  char luid[8];
  unsigned int luidDeviceNodeMask;
  size_t totalGlobalMem;
  size_t sharedMemPerBlock;
  int regsPerBlock;
  int warpSize;
  size_t memPitch;
  int maxThreadsPerBlock;
  int maxThreadsDim[3];
  int maxGridSize[3];
  int clockRate;
  size_t totalConstMem;
  int major;
  int minor;
  size_t textureAlignment;
  size_t texturePitchAlignment;
  int deviceOverlap;
  int multiProcessorCount;
  int kernelExecTimeoutEnabled;
  int integrated;
  int canMapHostMemory;
  int computeMode;
  int maxTexture1D;
  int maxTexture1DMipmap;
  int maxTexture1DLinear;
  int maxTexture2D[2];
  int maxTexture2DMipmap[2];
  int maxTexture2DLinear[3];
  int maxTexture2DGather[2];
  int maxTexture3D[3];
  int maxTexture3DAlt[3];
  int maxTextureCubemap;
  int maxTexture1DLayered[2];
  int maxTexture2DLayered[3];
  int maxTextureCubemapLayered[2];
  int maxSurface1D;
  int maxSurface2D[2];
  int maxSurface3D[3];
  int maxSurface1DLayered[2];
  int maxSurface2DLayered[3];
  int maxSurfaceCubemap;
  int maxSurfaceCubemapLayered[2];
  size_t surfaceAlignment;
  int concurrentKernels;
  int ECCEnabled;
  int pciBusID;
  int pciDeviceID;
  int pciDomainID;
  int tccDriver;
  int asyncEngineCount;
  int unifiedAddressing;
  int memoryClockRate;
  int memoryBusWidth;
  int l2CacheSize;
  int persistingL2CacheMaxSize;
  int maxThreadsPerMultiProcessor;
  int streamPrioritiesSupported;
  int globalL1CacheSupported;
  int localL1CacheSupported;
  size_t sharedMemPerMultiprocessor;
  int regsPerMultiprocessor;
  int managedMemory;
  int isMultiGpuBoard;
  int multiGpuBoardGroupID;
  int hostNativeAtomicSupported;
  int singleToDoublePrecisionPerfRatio;
  int pageableMemoryAccess;
  int concurrentManagedAccess;
  int computePreemptionSupported;
  int canUseHostPointerForRegisteredMem;
  int cooperativeLaunch;
  int cooperativeMultiDeviceLaunch;
  size_t sharedMemPerBlockOptin;
  int pageableMemoryAccessUsesHostPageTables;
  int directManagedMemAccessFromHost;
  int maxBlocksPerMultiProcessor;
  int accessPolicyMaxWindowSize;
  size_t reservedSharedMemPerBlock;
  int hostRegisterSupported;
  int sparseCudaArraySupported;
  int hostRegisterReadOnlySupported;
  int timelineSemaphoreInteropSupported;
  int memoryPoolsSupported;
  int gpuDirectRDMASupported;
  unsigned int gpuDirectRDMAFlushWritesOptions;
  int gpuDirectRDMAWritesOrdering;
  unsigned int memoryPoolSupportedHandleTypes;
  int deferredMappingCudaArraySupported;
  int ipcEventSupported;
  int clusterLaunch;
  int unifiedFunctionPointers;
  int reserved[63];
};

using cudaStream_t = StreamId;
using cudaGraph_t = GraphId;
using cudaGraphExec_t = GraphExecId;

// ── CUDA event handle ─────────────────────────────────────────────────────
using cudaEvent_t = vgre::core::Event *;

// ── CUDA channel format & array types (used by both interceptor and shims) ──
struct cudaChannelFormatDesc {
  int x, y, z, w;   // bits of each channel
  int f;            // cudaChannelFormatKind
};
// cudaChannelFormatKind
constexpr int cudaChannelFormatKindSigned = 0;
constexpr int cudaChannelFormatKindUnsigned = 1;
constexpr int cudaChannelFormatKindFloat = 2;
constexpr int cudaChannelFormatKindNone = 3;
constexpr int cudaChannelFormatKindUnsignedNormalized8X1 = 5;    // 8X2, 8X4: 6, 7
constexpr int cudaChannelFormatKindUnsignedNormalized16X1 = 8;   // 16X2, 16X4: 9, 10
constexpr int cudaChannelFormatKindSignedNormalized8X1 = 11;     // 8X2, 8X4: 12, 13
constexpr int cudaChannelFormatKindSignedNormalized16X1 = 14;    // 16X2, 16X4: 15, 16

// Array creation flags
constexpr unsigned cudaArrayLayered = 0x01;
constexpr unsigned cudaArraySurfaceLoadStore = 0x02;
constexpr unsigned cudaArrayCubemap = 0x04;
constexpr unsigned cudaArrayTextureGather = 0x08;
constexpr unsigned cudaArrayColorAttachment = 0x20;
constexpr unsigned cudaArraySparse = 0x40;
constexpr unsigned cudaArrayDeferredMapping = 0x80;

struct cudaPitchedPtr {
  void   *ptr;
  size_t  pitch;
  size_t  xsize;
  size_t  ysize;
};
struct cudaPos { size_t x, y, z; };
struct cudaExtent { size_t width, height, depth; };
using cudaArray_t = uint64_t;

struct cudaMemcpy3DParms {
  cudaArray_t            srcArray;
  struct cudaPos         srcPos;
  struct cudaPitchedPtr  srcPtr;
  cudaArray_t            dstArray;
  struct cudaPos         dstPos;
  struct cudaPitchedPtr  dstPtr;
  struct cudaExtent      extent;
  cudaMemcpyKind_t       kind;
};

// ── Memory pools ──────────────────────────────────────────────────────────
struct cudaMemLocation {
  int type;   // cudaMemLocationType: 1 device, 2 host, 3 host NUMA node, 4 the current one
  int id;
};
struct cudaMemAccessDesc {
  cudaMemLocation location;
  int flags;  // cudaMemAccessFlags: 0 none, 1 read, 3 read and write
};
struct cudaMemPoolProps {
  int allocType;     // cudaMemAllocationType: 1 pinned
  int handleTypes;   // cudaMemAllocationHandleType: 0 none, 1 POSIX file descriptor
  cudaMemLocation location;
  void *win32SecurityAttributes;
  size_t maxSize;    // 0: no limit
  unsigned short usage;
  unsigned char reserved[54];
};
static_assert(sizeof(cudaMemPoolProps) == 88, "driver_types.h's struct");
struct cudaMemPoolPtrExportData { unsigned char reserved[64]; };
enum cudaMemPoolAttr : int {
  cudaMemPoolReuseFollowEventDependencies = 1,
  cudaMemPoolReuseAllowOpportunistic = 2,
  cudaMemPoolReuseAllowInternalDependencies = 3,
  cudaMemPoolAttrReleaseThreshold = 4,
  cudaMemPoolAttrReservedMemCurrent = 5,
  cudaMemPoolAttrReservedMemHigh = 6,
  cudaMemPoolAttrUsedMemCurrent = 7,
  cudaMemPoolAttrUsedMemHigh = 8,
};
// Stream-ordered allocation. A freed block stays with its pool: the stream it was freed on can
// have it again at once, any other once that stream got to the free. Synchronizing gives back what
// the pool holds beyond its release threshold.
struct MemPool {
  struct Block {
    void *ptr = nullptr;
    cudaStream_t stream = 0;                 // it was freed on
    std::shared_future<VGREResult> freed;    // the stream got there
  };
  cudaMemPoolProps props{};
  bool isDefault = false;
  bool imported = false;                     // another process allocates from it
  bool destroyed = false;                    // goes with its last allocation
  uint64_t releaseThreshold = 0;
  bool reuse[4] = {false, true, true, true}; // by attribute number
  std::map<int, int> access;                 // cudaMemAccessFlags of the other devices
  uint64_t reserved = 0, reservedHigh = 0, used = 0, usedHigh = 0;
  std::multimap<size_t, Block> cache;
  std::unordered_map<void *, size_t> live;
  // The memory of a pool other processes can import, which only grows, and where in it a block is.
  std::shared_ptr<vgre::os::SharedMemory> file;
  uint64_t fileEnd = 0;
  std::unordered_map<void *, uint64_t> offsets;
};
using cudaMemPool_t = MemPool *;

// ── Contexts ──────────────────────────────────────────────────────────────
// Every device has a primary context, which the runtime API uses; the driver API can make more.
struct Context {
  uint64_t id = 0;
  int device = 0;
  bool primary = false;
  std::atomic<unsigned int> flags{0};
  std::atomic<bool> destroyed{false};
  std::atomic<unsigned int> users{0};      // cuDevicePrimaryCtxRetain, cuCtxAttach
  std::atomic<bool> runtimeUses{false};    // the runtime API made this primary context active
  std::atomic<bool> up{false};             // a primary context between its first use and its reset
  std::atomic<int> cacheConfig{0};
  std::atomic<int> sharedConfig{0};
  bool active() const { return primary ? up.load() : !destroyed.load(); }
};

// What a call of the runtime API returns: a failure is also what cudaGetLastError reports next. It
// stays so until asked for, whichever calls succeed in between. The driver API keeps no such record.
cudaError_t recordError(cudaError_t error);

// ── CUDA Runtime API Interceptor ──────────────────────────────────────────
class CUDAInterceptor {
public:
  CUDAInterceptor();
  ~CUDAInterceptor();

  // Initialize the interceptor (call before any CUDA API)
  cudaError_t init();

  // ── Device Management ──────────────────────────────────────────────────
  cudaError_t getDeviceCount(int *count);
  cudaError_t setDevice(int device);
  cudaError_t getDevice(int *device);
  cudaError_t getDeviceProperties(cudaDeviceProp_t *prop, int device);
  cudaError_t deviceGetUuid(unsigned char uuid[16], int device);
  // The device that lacks the least of what `prop` asks for (its fields that are not 0).
  cudaError_t chooseDevice(int *device, const cudaDeviceProp_t &prop);
  cudaError_t deviceSynchronize();
  cudaError_t deviceReset();
  cudaError_t setDeviceFlags(unsigned int flags);
  cudaError_t getDeviceFlags(unsigned int *flags);
  cudaError_t deviceGetPCIBusId(char *pciBusId, int len, int device);
  cudaError_t deviceGetByPCIBusId(int *device, const char *pciBusId);
  cudaError_t deviceCanAccessPeer(int *canAccessPeer, int device,
                                  int peerDevice);
  cudaError_t deviceEnablePeerAccess(int peerDevice, unsigned int flags);
  cudaError_t deviceDisablePeerAccess(int peerDevice);

  // ── Memory Management ──────────────────────────────────────────────────
  cudaError_t malloc(void **devPtr, size_t size);
  cudaError_t mallocManaged(void **devPtr, size_t size, unsigned int flags = 0);
  cudaError_t free(void *devPtr);
  cudaError_t memcpy(void *dst, const void *src, size_t count,
                     cudaMemcpyKind_t kind);
  cudaError_t memcpyAsync(void *dst, const void *src, size_t count,
                          cudaMemcpyKind_t kind, cudaStream_t stream);
  cudaError_t memcpy2D(void *dst, size_t dpitch, const void *src, size_t spitch,
                       size_t width, size_t height, cudaMemcpyKind_t kind);
  cudaError_t memcpy2DAsync(void *dst, size_t dpitch, const void *src,
                            size_t spitch, size_t width, size_t height,
                            cudaMemcpyKind_t kind, cudaStream_t stream);
  cudaError_t memcpy3D(const cudaMemcpy3DParms *p);
  cudaError_t memcpy3DAsync(const cudaMemcpy3DParms *p, cudaStream_t stream);

  // Sets width x height x depth elements of 1, 2 or 4 bytes: `pitch` bytes from row to row, `slice`
  // from one 2-D slice to the next. On a stream if `async`, else before it returns.
  struct Fill {
    void *ptr = nullptr;
    size_t pitch = 0, slice = 0;
    unsigned int value = 0, elementSize = 1;
    size_t width = 0, height = 1, depth = 1;
  };
  cudaError_t fill(const Fill &f, bool async = false, cudaStream_t stream = 0);

  // Starts the runtime if nothing has yet.
  cudaError_t ensureInitialized();
  // The same, and a thread without a context gets the primary one of its device.
  cudaError_t useDevice();
  // What every synchronization does once the work is done: memory freed to pools beyond their
  // release threshold goes, and memory shared with other processes is up to date on the host.
  void settle();
  // Before an operation the calling thread does at once on the legacy stream (cudaMemcpy and the
  // like): that stream's turn. Nothing on a worker thread, whose task is in its turn already.
  static cudaError_t legacyTurn();
  // Queues a copy on the stream; with `wait` the call answers for it, otherwise it is on its way.
  cudaError_t onStream(cudaStream_t stream, std::function<cudaError_t()> work, bool wait);
  static std::shared_ptr<uint8_t> stagingMemory(size_t bytes);   // null if there is not enough

  // ── Contexts ───────────────────────────────────────────────────────────
  Context *currentContext() const;                       // of this thread; null if it has none
  cudaError_t primaryContext(Context **context, int device);
  bool isContext(const Context *context) const;          // made, and not forgotten
  cudaError_t createContext(Context **context, unsigned int flags, int device);   // and pushes it
  cudaError_t destroyContext(Context *context);
  cudaError_t pushContext(Context *context);
  cudaError_t popContext(Context **context);
  cudaError_t setContext(Context *context);              // replaces the top; null pops it
  cudaError_t retainPrimaryContext(Context **context, int device);
  cudaError_t releasePrimaryContext(int device);
  cudaError_t resetPrimaryContext(int device);

  // ── Memory pools ───────────────────────────────────────────────────────
  cudaError_t memPoolCreate(cudaMemPool_t *pool, const cudaMemPoolProps *props);
  cudaError_t memPoolDestroy(cudaMemPool_t pool);
  cudaError_t deviceGetDefaultMemPool(cudaMemPool_t *pool, int device);
  cudaError_t deviceGetMemPool(cudaMemPool_t *pool, int device);
  cudaError_t deviceSetMemPool(int device, cudaMemPool_t pool);
  cudaError_t memPoolSetAttribute(cudaMemPool_t pool, int attr, const void *value);
  cudaError_t memPoolGetAttribute(cudaMemPool_t pool, int attr, void *value);
  cudaError_t memPoolTrimTo(cudaMemPool_t pool, size_t minBytesToKeep);
  cudaError_t memPoolSetAccess(cudaMemPool_t pool, const cudaMemAccessDesc *descs, size_t count);
  cudaError_t memPoolGetAccess(int *flags, cudaMemPool_t pool, const cudaMemLocation *location);
  cudaError_t memPoolExport(void *handle, cudaMemPool_t pool, int handleType, unsigned int flags);
  cudaError_t memPoolImport(cudaMemPool_t *pool, void *handle, int handleType, unsigned int flags);
  cudaError_t memPoolExportPointer(cudaMemPoolPtrExportData *data, const void *ptr);
  cudaError_t memPoolImportPointer(void **ptr, cudaMemPool_t pool, const cudaMemPoolPtrExportData *data);
  // From `pool`, or the current pool of the current device if it is null.
  cudaError_t mallocAsync(void **ptr, size_t size, cudaMemPool_t pool, cudaStream_t stream);
  cudaError_t freeAsync(void *ptr, cudaStream_t stream);
  cudaMemPool_t memPoolOf(const void *ptr);   // null if `ptr` is not a pool's

  // ── What a pointer points into ─────────────────────────────────────────
  struct PointerInfo {
    void *base = nullptr;
    size_t size = 0;
    int device = 0;
    bool host = false;       // page-locked host memory
    bool managed = false;
    bool imported = false;   // another process's or API's
    uint64_t serial = 0;
    Context *context = nullptr;
    cudaMemPool_t pool = nullptr;
    std::shared_ptr<const core::Mapping> mapping{};   // of cuMemMap
  };
  bool pointerInfo(const void *ptr, PointerInfo &out);
  // `bytes` from here on are a device's, managed or page-locked: a copy need not wait for the program.
  bool onDevice(const void *ptr, size_t bytes);

  // ── Pitched copies ─────────────────────────────────────────────────────
  // One side of a copy: an array, or pitched memory whose slices are `rows` rows apart
  // (`device`: the call says it is device memory). x counts bytes.
  struct CopySide {
    cudaArray_t array = 0;
    void *ptr = nullptr;
    size_t pitch = 0, rows = 0;
    size_t x = 0, y = 0, z = 0;
    bool device = false;
    bool run = false;   // the array's rows as one run of bytes, from byte x of row y on
  };
  // The copy of `width` bytes × `height` rows × `depth` slices, checked against the arrays
  // and allocations it touches.
  cudaError_t resolveCopy(const CopySide &dst, const CopySide &src, size_t width, size_t height, size_t depth,
                          vgre::core::PitchedCopy &out);
  // Checks and runs (or queues) a copy whose `kind` says which pointers are device memory.
  cudaError_t copySides(CopySide dst, CopySide src, size_t width, size_t height, cudaMemcpyKind_t kind,
                        const cudaStream_t *stream = nullptr);
  cudaError_t resolveCopy2D(void *dst, size_t dpitch, const void *src, size_t spitch, size_t width, size_t height,
                            cudaMemcpyKind_t kind, vgre::core::PitchedCopy &out);
  cudaError_t resolveCopy(const cudaMemcpy3DParms *p, vgre::core::PitchedCopy &out);
  // Runs it now, or in a stream's order; on a capturing stream it becomes a graph node
  // (`params`: the call's own description, for the node's queries).
  cudaError_t copy(const vgre::core::PitchedCopy &c);
  cudaError_t copyAsync(const vgre::core::PitchedCopy &c, cudaStream_t stream, const cudaMemcpy3DParms *params = nullptr);
  cudaError_t memcpyBatchAsync(void **dstPtr, const void **srcPtr,
                               size_t *size, size_t count,
                               cudaMemcpyKind_t kind, cudaStream_t stream);
  cudaError_t memcpyPeer(void *dst, int dstDevice, const void *src,
                         int srcDevice, size_t count);
  cudaError_t memcpyPeerAsync(void *dst, int dstDevice, const void *src,
                              int srcDevice, size_t count,
                              cudaStream_t stream);
  cudaError_t memcpyToSymbol(const void *symbol, const void *src, size_t count,
                             size_t offset, cudaMemcpyKind_t kind);
  cudaError_t memcpyToSymbolAsync(const void *symbol, const void *src,
                                  size_t count, size_t offset,
                                  cudaMemcpyKind_t kind, cudaStream_t stream);
  cudaError_t memcpyFromSymbol(void *dst, const void *symbol, size_t count,
                               size_t offset, cudaMemcpyKind_t kind);
  cudaError_t memcpyFromSymbolAsync(void *dst, const void *symbol,
                                    size_t count, size_t offset,
                                    cudaMemcpyKind_t kind, cudaStream_t stream);
  cudaError_t memset(void *devPtr, int value, size_t count);
  cudaError_t memsetAsync(void *devPtr, int value, size_t count,
                          cudaStream_t stream);
  cudaError_t mallocPitch(void **devPtr, size_t *pitch, size_t width,
                          size_t height);
  cudaError_t hostAlloc(void **pHost, size_t size, unsigned int flags);
  cudaError_t freeHost(void *pHost);
  cudaError_t hostRegister(void *pHost, size_t size, unsigned int flags);
  struct PinnedMemory {
    void *base = nullptr;
    size_t size = 0;
    unsigned int flags = 0;
    int device = 0;              // current when it was made
    Context *context = nullptr;
    uint64_t serial = 0;
    bool registered = false;     // the program's own memory, by hostRegister
  };
  // The page-locked memory `p` is in; `bytes` of it from there on have to be in it too.
  bool pinnedMemory(const void *p, PinnedMemory &out, size_t bytes = 1) const;
  cudaError_t hostGetDevicePointer(void **pDevice, void *pHost);
  cudaError_t hostGetFlags(unsigned int *pFlags, void *pHost);
  cudaError_t hostUnregister(void *pHost);

  // ── UVM Migration Hints ────────────────────────────────────────────────
  cudaError_t memAdvise(const void *devPtr, size_t count, int advice, int device);
  cudaError_t memPrefetchAsync(const void *devPtr, size_t count, int dstDevice, cudaStream_t stream);

  // ── Stream Management ──────────────────────────────────────────────────
  cudaError_t streamCreate(cudaStream_t *stream);
  cudaError_t streamCreateWithFlags(cudaStream_t *stream, unsigned int flags);
  cudaError_t streamCreateWithPriority(cudaStream_t *stream, unsigned int flags,
                                       int priority);
  cudaError_t streamDestroy(cudaStream_t stream);
  cudaError_t streamSynchronize(cudaStream_t stream);
  cudaError_t streamQuery(cudaStream_t stream);
  cudaError_t streamWaitEvent(cudaStream_t stream, cudaEvent_t event,
                              unsigned int flags);
  cudaError_t streamAddCallback(cudaStream_t stream,
                                void (*callback)(cudaStream_t, cudaError_t, void *),
                                void *userData, unsigned int flags);
  cudaError_t launchHostFunc(cudaStream_t stream,
                             void (*fn)(void *), void *userData);
  cudaError_t streamSetPriority(cudaStream_t stream, int priority);
  cudaError_t deviceGetStreamPriorityRange(int *leastPriority,
                                           int *greatestPriority);

  // ── Event Management ───────────────────────────────────────────────────
  cudaError_t eventCreate(cudaEvent_t *event);
  cudaError_t eventCreateWithFlags(cudaEvent_t *event, unsigned int flags);
  cudaError_t eventRecord(cudaEvent_t event, cudaStream_t stream, unsigned int flags = 0);
  cudaError_t eventQuery(cudaEvent_t event);
  cudaError_t eventSynchronize(cudaEvent_t event);
  cudaError_t eventElapsedTime(float *ms, cudaEvent_t start, cudaEvent_t end);
  cudaError_t eventDestroy(cudaEvent_t event);

  // ── Kernel Launch ──────────────────────────────────────────────────────
  cudaError_t launchKernel(const std::string &name, const std::string &source,
                           dim3 gridDim, dim3 blockDim, void **args,
                           size_t sharedMem = 0, cudaStream_t stream = 0);
  cudaError_t launchCooperativeKernel(const std::string &name,
                                      const std::string &source,
                                      dim3 gridDim, dim3 blockDim,
                                      void **args, size_t sharedMem = 0,
                                      cudaStream_t stream = 0);

  // ── Module Management (Driver API style) ───────────────────────────────
  cudaError_t moduleLoad(CUmodule *module, const char *fname);
  cudaError_t moduleGetFunction(CUfunction *hfunc, CUmodule hmod,
                                const char *name);
  cudaError_t moduleUnload(CUmodule hmod);

  // ── Device Attributes / Version / Memory Info ─────────────────────────
  cudaError_t deviceGetAttribute(int *value, int attr, int device);
  cudaError_t driverGetVersion(int *version);
  cudaError_t runtimeGetVersion(int *version);
  cudaError_t memGetInfo(size_t *freeBytes, size_t *totalBytes);

  // ── Error Handling ─────────────────────────────────────────────────────
  const char *getErrorString(cudaError_t error);
  const char *getErrorName(cudaError_t error);
  cudaError_t getLastError();        // Returns and clears last error
  cudaError_t peekLastError() const; // Returns last error without clearing

  // ── Texture/Surface Memory API ──────────────────────────────────────────
  using cudaTextureObject_t = uint64_t;
  using cudaSurfaceObject_t = uint64_t;

  enum CUresourceViewFormat {
    CU_RES_VIEW_FORMAT_NONE = 0x00,
    CU_RES_VIEW_FORMAT_UINT_8X1 = 0x01,
    CU_RES_VIEW_FORMAT_UINT_8X2 = 0x02,
    CU_RES_VIEW_FORMAT_UINT_8X4 = 0x03,
    CU_RES_VIEW_FORMAT_SINT_8X1 = 0x04,
    CU_RES_VIEW_FORMAT_SINT_8X2 = 0x05,
    CU_RES_VIEW_FORMAT_SINT_8X4 = 0x06,
    CU_RES_VIEW_FORMAT_UINT_16X1 = 0x07,
    CU_RES_VIEW_FORMAT_UINT_16X2 = 0x08,
    CU_RES_VIEW_FORMAT_UINT_16X4 = 0x09,
    CU_RES_VIEW_FORMAT_SINT_16X1 = 0x0a,
    CU_RES_VIEW_FORMAT_SINT_16X2 = 0x0b,
    CU_RES_VIEW_FORMAT_SINT_16X4 = 0x0c,
    CU_RES_VIEW_FORMAT_UINT_32X1 = 0x0d,
    CU_RES_VIEW_FORMAT_UINT_32X2 = 0x0e,
    CU_RES_VIEW_FORMAT_UINT_32X4 = 0x0f,
    CU_RES_VIEW_FORMAT_SINT_32X1 = 0x10,
    CU_RES_VIEW_FORMAT_SINT_32X2 = 0x11,
    CU_RES_VIEW_FORMAT_SINT_32X4 = 0x12,
    CU_RES_VIEW_FORMAT_FLOAT_16X1 = 0x13,
    CU_RES_VIEW_FORMAT_FLOAT_16X2 = 0x14,
    CU_RES_VIEW_FORMAT_FLOAT_16X4 = 0x15,
    CU_RES_VIEW_FORMAT_FLOAT_32X1 = 0x16,
    CU_RES_VIEW_FORMAT_FLOAT_32X2 = 0x17,
    CU_RES_VIEW_FORMAT_FLOAT_32X4 = 0x18,
    CU_RES_VIEW_FORMAT_UNSIGNED_BC1 = 0x19,
    CU_RES_VIEW_FORMAT_UNSIGNED_BC2 = 0x1a,
    CU_RES_VIEW_FORMAT_UNSIGNED_BC3 = 0x1b,
    CU_RES_VIEW_FORMAT_UNSIGNED_BC4 = 0x1c,
    CU_RES_VIEW_FORMAT_SIGNED_BC4 = 0x1d,
    CU_RES_VIEW_FORMAT_UNSIGNED_BC5 = 0x1e,
    CU_RES_VIEW_FORMAT_SIGNED_BC5 = 0x1f,
    CU_RES_VIEW_FORMAT_UNSIGNED_BC6H = 0x20,
    CU_RES_VIEW_FORMAT_SIGNED_BC6H = 0x21,
    CU_RES_VIEW_FORMAT_UNSIGNED_BC7 = 0x22
  };

  struct CUDA_RESOURCE_VIEW_DESC {
    CUresourceViewFormat format;
    size_t width;
    size_t height;
    size_t depth;
    unsigned int firstMipmapLevel;
    unsigned int lastMipmapLevel;
    unsigned int firstLayer;
    unsigned int lastLayer;
    unsigned int reserved[16];
  };

  // cudaResourceType
  static constexpr int cudaResourceTypeArray = 0;
  static constexpr int cudaResourceTypeMipmappedArray = 1;
  static constexpr int cudaResourceTypeLinear = 2;
  static constexpr int cudaResourceTypePitch2D = 3;

  struct cudaResourceDesc {
    int resType;
    union {
      struct { cudaArray_t array; } array;
      struct { cudaArray_t mipmap; } mipmap;
      struct {
        void *devPtr;
        cudaChannelFormatDesc desc;
        size_t sizeInBytes;
      } linear;
      struct {
        void *devPtr;
        cudaChannelFormatDesc desc;
        size_t width;
        size_t height;
        size_t pitchInBytes;
      } pitch2D;
      struct { int reserved[32]; } reserved;
    } res;
    unsigned int flags;
  };

  struct cudaTextureDesc {
    int addressMode[3];         // 0 wrap, 1 clamp, 2 mirror, 3 border
    int filterMode;             // 0 point, 1 linear
    int readMode;               // 0 the element, 1 a normalized float
    int sRGB;
    float borderColor[4];
    int normalizedCoords;
    unsigned int maxAnisotropy;
    int mipmapFilterMode;
    float mipmapLevelBias;
    float minMipmapLevelClamp;
    float maxMipmapLevelClamp;
    int disableTrilinearOptimization;
    int seamlessCubemap;
  };

  // What an object was created with, as given.
  struct ObjectDescs {
    cudaResourceDesc res{};
    cudaTextureDesc tex{};
    bool hasView = false;
    CUDA_RESOURCE_VIEW_DESC view{};   // without its reserved words
  };
  bool textureObjectDescs(cudaTextureObject_t object, ObjectDescs &out);
  bool surfaceObjectDescs(cudaSurfaceObject_t object, ObjectDescs &out);
  cudaError_t createTextureObject(cudaTextureObject_t *pTexObject,
                                  const cudaResourceDesc *pResDesc,
                                  const cudaTextureDesc *pTexDesc,
                                  const void *pResViewDesc);
  cudaError_t destroyTextureObject(cudaTextureObject_t texObject);

  cudaError_t createSurfaceObject(cudaSurfaceObject_t *pSurfObject,
                                  const cudaResourceDesc *pResDesc);
  cudaError_t destroySurfaceObject(cudaSurfaceObject_t surfObject);

  // ── cudaArray Lifecycle (backed by TextureManager) ──────────────────────
  cudaError_t mallocArray(cudaArray_t *array, const cudaChannelFormatDesc *desc,
                          size_t width, size_t height, unsigned int flags);
  cudaError_t malloc3DArray(cudaArray_t *array,
                            const cudaChannelFormatDesc *desc,
                            cudaExtent extent, unsigned int flags);
  cudaError_t freeArray(cudaArray_t array);
  cudaError_t mallocMipmappedArray(cudaArray_t *array, const cudaChannelFormatDesc *desc, cudaExtent extent,
                                   unsigned int numLevels, unsigned int flags);
  // Any array: over `memory` (which `keep` keeps valid) instead of memory of its own, if given.
  cudaError_t createArray(cudaArray_t *array, const cudaChannelFormatDesc &desc, cudaExtent extent, unsigned int numLevels,
                          bool mipmapped, unsigned int flags, void *memory = nullptr, size_t memoryBytes = 0,
                          std::shared_ptr<void> keep = nullptr);
  // The element type and size a channel description stands for: 1, 2 or 4 channels of one
  // size. cudaErrorInvalidChannelDescriptor for anything else.
  static cudaError_t channelFormat(const cudaChannelFormatDesc &cd, vgre::core::TextureElementType &type,
                                   size_t &elementSize, bool &normalized);
  // ── Memory shared by another API or process ────────────────────────────
  // handleType: cudaExternalMemoryHandleType. Buffers and arrays mapped from it are the
  // shared bytes; they are freed with free() and freeArray(), before or after the object.
  cudaError_t importExternalMemory(uint64_t *id, int handleType, int fd, void *win32Handle, const void *win32Name,
                                   unsigned long long size, unsigned int flags);
  cudaError_t destroyExternalMemory(uint64_t id);
  cudaError_t externalMemoryBuffer(void **devPtr, uint64_t id, unsigned long long offset, unsigned long long size);
  cudaError_t externalMemoryArray(cudaArray_t *array, uint64_t id, unsigned long long offset,
                                  const cudaChannelFormatDesc &desc, cudaExtent extent, unsigned int numLevels,
                                  unsigned int flags);

  static cudaChannelFormatDesc channelDesc(const vgre::core::TextureManager::ArrayInfo &array);

  // ── Pointer Attributes ─────────────────────────────────────────────────
  // CUDA 12's 24 bytes (13 adds a reserved tail): nothing may be written past them.
  struct cudaPointerAttributes {
    int memoryType;      // cudaMemoryType: 0 unregistered, 1 host, 2 device, 3 managed
    int device;
    void *devicePointer;
    void *hostPointer;
  };
  cudaError_t pointerGetAttributes(cudaPointerAttributes *attributes,
                                    const void *ptr);
  cudaError_t memcpyToArray(cudaArray_t dst, size_t wOffset, size_t hOffset,
                            const void *src, size_t count, cudaMemcpyKind_t kind);
  cudaError_t memcpyFromArray(void *dst, cudaArray_t src, size_t wOffset,
                              size_t hOffset, size_t count, cudaMemcpyKind_t kind);

  // Stream attribute queries
  int          getStreamPriority(cudaStream_t stream) const;
  unsigned int getStreamFlags(cudaStream_t stream) const;
  // cudaStreamAttrID's numbers and 64-byte values: sets it to `value`, or tells what it is.
  cudaError_t streamAttribute(cudaStream_t stream, int id, const void *value, void *out);
  cudaError_t streamCopyAttributes(cudaStream_t dst, cudaStream_t src);

  // ── Graphs ────────────────────────────────────────────────────────────────
  // The runtime and the driver API describe nodes by structs of their own; both make a
  // core::GraphNode of them, whose parts that mean the same in both are made here. Whatever a
  // query returns pointers into belongs to the node, and stays until the node is changed.
  using cudaGraphNode_t = uint64_t;
  using GraphNode = vgre::core::GraphNode;
  using GraphNodeType = vgre::core::GraphNodeType;
  using GraphEdge = vgre::core::GraphEdgeData;

  cudaError_t graphCreate(cudaGraph_t *graph, unsigned int flags);
  cudaError_t graphClone(cudaGraph_t *pGraphClone, cudaGraph_t originalGraph);
  cudaError_t graphDestroy(cudaGraph_t graph);
  cudaError_t graphDebugDotPrint(cudaGraph_t graph, const char *path, unsigned int flags);
  cudaError_t graphInstantiate(cudaGraphExec_t *exec, cudaGraph_t graph, unsigned long long flags = 0,
                               vgre::core::GraphInstantiateInfo *info = nullptr);
  // `info` may be null. cudaErrorGraphExecUpdateFailure: it tells why.
  cudaError_t graphExecUpdate(cudaGraphExec_t exec, cudaGraph_t graph, vgre::core::GraphUpdateInfo *info);
  cudaError_t graphExecGetFlags(cudaGraphExec_t exec, unsigned long long *flags);
  cudaError_t graphUpload(cudaGraphExec_t exec, cudaStream_t stream);
  cudaError_t graphLaunch(cudaGraphExec_t exec, cudaStream_t stream);
  cudaError_t graphExecDestroy(cudaGraphExec_t exec);

  // Adds the node after others; `edges` may be null.
  cudaError_t graphAddNode(cudaGraphNode_t *pNode, cudaGraph_t graph, const cudaGraphNode_t *deps, const GraphEdge *edges,
                           size_t numDeps, GraphNode node, bool moveBody = false);
  cudaError_t graphDestroyNode(cudaGraphNode_t node);
  cudaError_t graphNode(cudaGraphNode_t node, GraphNode &out);
  cudaError_t graphNode(cudaGraphNode_t node, GraphNodeType type, GraphNode &out);   // an error for other types
  cudaError_t graphSetNode(cudaGraphNode_t node, const GraphNode &params);
  cudaError_t graphExecSetNode(cudaGraphExec_t exec, cudaGraphNode_t node, const GraphNode &params);
  cudaError_t graphNodeSetEnabled(cudaGraphExec_t exec, cudaGraphNode_t node, unsigned int enabled);
  cudaError_t graphNodeGetEnabled(cudaGraphExec_t exec, cudaGraphNode_t node, unsigned int *enabled);

  // Lists: without arrays the number, otherwise as many as asked for (the rest set to 0) and
  // the number written. cudaErrorLossyQuery: there is edge data and nowhere to put it.
  cudaError_t graphGetNodes(cudaGraph_t graph, cudaGraphNode_t *nodes, size_t *count, bool rootsOnly = false);
  cudaError_t graphGetEdges(cudaGraph_t graph, cudaGraphNode_t *from, cudaGraphNode_t *to, GraphEdge *edges, size_t *count);
  cudaError_t graphNodeGetDependencies(cudaGraphNode_t node, cudaGraphNode_t *nodes, GraphEdge *edges, size_t *count);
  cudaError_t graphNodeGetDependentNodes(cudaGraphNode_t node, cudaGraphNode_t *nodes, GraphEdge *edges, size_t *count);
  cudaError_t graphNodeFindInClone(cudaGraphNode_t *pNode, cudaGraphNode_t original, cudaGraph_t clone);
  cudaError_t graphAddDependencies(cudaGraph_t graph, const cudaGraphNode_t *from, const cudaGraphNode_t *to,
                                   const GraphEdge *edges, size_t count);
  cudaError_t graphRemoveDependencies(cudaGraph_t graph, const cudaGraphNode_t *from, const cudaGraphNode_t *to,
                                      const GraphEdge *edges, size_t count);

  // A launch's arguments, given either way: `extra` is a list of CU_LAUNCH_PARAM_* and values,
  // which name one buffer. `storage` holds what `params` then points to.
  cudaError_t kernelArguments(KernelId kernel, void **&params, void **extra, std::vector<void *> &storage);
  cudaError_t kernelNode(KernelId kernel, const vgre::dim3 &grid, const vgre::dim3 &block, size_t sharedMem, void **params,
                         void **extra, GraphNode &out);
  cudaError_t kernelNodeArguments(cudaGraphNode_t node, void **&params);
  // cudaLaunchAttributeID's numbers and 64-byte values.
  cudaError_t kernelNodeAttribute(cudaGraphNode_t node, int id, const void *value, void *out);
  cudaError_t kernelNodeCopyAttributes(cudaGraphNode_t dst, cudaGraphNode_t src);
  cudaError_t copyNode(const cudaMemcpy3DParms *params, GraphNode &out);
  cudaError_t copyNode(void *dst, const void *src, size_t count, cudaMemcpyKind_t kind, GraphNode &out);
  cudaMemcpy3DParms copyNodeParams(const GraphNode &node);   // of a node made by either API, or captured
  cudaError_t memsetNode(void *dst, size_t pitch, unsigned int value, unsigned int elementSize, size_t width, size_t height,
                         GraphNode &out);
  cudaError_t hostNode(void (*fn)(void *), void *userData, GraphNode &out);
  cudaError_t eventNode(GraphNodeType type, cudaEvent_t event, GraphNode &out);
  cudaError_t childNode(cudaGraph_t child, GraphNode &out);

  // cudaMemAllocNodeParams, which is CUDA_MEM_ALLOC_NODE_PARAMS
  struct GraphAllocation {
    cudaMemPoolProps poolProps;
    const cudaMemAccessDesc *accessDescs;
    size_t accessDescCount;
    size_t bytesize;
    void *dptr;
  };
  // The node allocates now; `params` gets the address.
  cudaError_t allocationNode(GraphAllocation *params, GraphNode &out);
  cudaError_t graphAddAllocation(cudaGraphNode_t *pNode, cudaGraph_t graph, const cudaGraphNode_t *deps,
                                 const GraphEdge *edges, size_t numDeps, GraphAllocation *params);
  cudaError_t graphAllocation(cudaGraphNode_t node, GraphAllocation *out);
  cudaError_t graphAddFree(cudaGraphNode_t *pNode, cudaGraph_t graph, const cudaGraphNode_t *deps, const GraphEdge *edges,
                           size_t numDeps, void *ptr);
  // cudaGraphMemAttributeType; setting is only for the highs, to 0.
  cudaError_t graphMemAttribute(int device, int attribute, void *value, bool set);
  cudaError_t graphMemTrim(int device);

  cudaError_t graphConditionalHandle(uint64_t *handle, cudaGraph_t graph, unsigned int defaultValue, unsigned int flags);
  // `bodies` gets an array of `size` graphs.
  cudaError_t graphAddConditional(cudaGraphNode_t *pNode, cudaGraph_t graph, const cudaGraphNode_t *deps,
                                  const GraphEdge *edges, size_t numDeps, uint64_t handle, int type, unsigned int size,
                                  cudaGraph_t **bodies);

  cudaError_t userObjectCreate(uint64_t *object, void *ptr, void (*destroy)(void *), unsigned int count, unsigned int flags);
  cudaError_t userObjectRetain(uint64_t object, unsigned int count);
  cudaError_t userObjectRelease(uint64_t object, unsigned int count);
  cudaError_t graphRetainUserObject(cudaGraph_t graph, uint64_t object, unsigned int count, unsigned int flags);
  cudaError_t graphReleaseUserObject(cudaGraph_t graph, uint64_t object, unsigned int count);

  // ── Stream capture ────────────────────────────────────────────────────────
  cudaError_t streamBeginCapture(cudaStream_t stream, int mode = 0);
  cudaError_t streamBeginCaptureToGraph(cudaStream_t stream, cudaGraph_t graph, const cudaGraphNode_t *deps,
                                        const GraphEdge *edges, size_t numDeps, int mode);
  cudaError_t streamEndCapture(cudaStream_t stream, cudaGraph_t *graph);
  // Any out-parameter but `status` may be null. The arrays stay until the thread's next call.
  cudaError_t streamCaptureInfo(cudaStream_t stream, int *status, unsigned long long *id = nullptr,
                                cudaGraph_t *graph = nullptr, const cudaGraphNode_t **deps = nullptr,
                                const GraphEdge **edges = nullptr, size_t *numDeps = nullptr);
  cudaError_t streamUpdateCaptureDependencies(cudaStream_t stream, const cudaGraphNode_t *deps, const GraphEdge *edges,
                                              size_t numDeps, unsigned int flags);
  cudaError_t exchangeCaptureMode(int *mode);
  // On a capturing stream the node joins the capture; otherwise its work is queued on the stream.
  cudaError_t captureOrRun(cudaStream_t stream, GraphNode node, std::function<void()> work);

  // ── Semaphores of other APIs and processes ────────────────────────────────
  // cudaExternalSemaphoreSignalParams and ...WaitParams, which only differ in the keyed mutex's timeout.
  struct ExternalSemaphoreParams {
    struct {
      struct { unsigned long long value; } fence;
      union { void *fence; unsigned long long reserved; } nvSciSync;
      struct { unsigned long long key; unsigned int timeoutMs; } keyedMutex;
      unsigned int reserved[10];
    } params;
    unsigned int flags;
    unsigned int reserved[16];
  };
  static_assert(sizeof(ExternalSemaphoreParams) == 144, "driver_types.h's structs");
  // cudaExternalSemaphoreSignalNodeParams and ...WaitNodeParams
  struct ExternalSemaphoreNodeParams {
    const uint64_t *extSemArray;
    const ExternalSemaphoreParams *paramsArray;
    unsigned int numExtSems;
  };
  cudaError_t importExternalSemaphore(uint64_t *semaphore, int handleType, int fd, void *win32Handle, const void *win32Name,
                                      unsigned int flags);
  cudaError_t destroyExternalSemaphore(uint64_t semaphore);
  // What signals the semaphores, or waits for them; it keeps them, destroyed or not.
  cudaError_t semaphoreAction(GraphNodeType type, const std::vector<uint64_t> &semaphores,
                              const std::vector<ExternalSemaphoreParams> &params, std::function<void()> &out);
  cudaError_t semaphoreNode(GraphNodeType type, const ExternalSemaphoreNodeParams *params, GraphNode &out);
  cudaError_t semaphoreNodeParams(cudaGraphNode_t node, GraphNodeType type, ExternalSemaphoreNodeParams *out);
  cudaError_t externalSemaphoresAsync(GraphNodeType type, const uint64_t *semaphores, const ExternalSemaphoreParams *params,
                                      unsigned int count, cudaStream_t stream);

  // Singleton
  static CUDAInterceptor &instance();

  // The API's name for an engine result.
  static cudaError_t convertResult(VGREResult r);

private:
  static bool viewFormat(CUresourceViewFormat format, vgre::core::TextureElementType &type, unsigned &channels);

  bool initialized_ = false;

  std::mutex streamAttributesMutex_;
  std::unordered_map<cudaStream_t, std::map<int, std::array<unsigned char, 64>>> streamAttributes_;   // but the priority

  cudaError_t releaseContextMemory(Context *context);
  mutable std::mutex contextMutex_;
  std::vector<std::unique_ptr<Context>> contexts_;       // stay: other threads may still hold them
  std::vector<Context *> primaryContexts_;               // by device
  std::unordered_map<void *, Context *> contextMemory_;  // who allocated what

  // Frees what the pool holds beyond `keep` bytes and no stream still uses. poolMutex_ is held.
  void releaseBlocks(MemPool &pool, uint64_t keep);
  cudaError_t defaultPool(cudaMemPool_t *pool, int device);
  std::mutex poolMutex_;
  std::vector<std::unique_ptr<MemPool>> pools_;
  std::unordered_map<int, cudaMemPool_t> defaultPools_, currentPools_;
  std::unordered_map<void *, cudaMemPool_t> pooled_;     // the blocks of all pools
  std::atomic<size_t> cachedBlocks_{0};

  cudaError_t newTextureObject(cudaTextureObject_t *pTexObject, const cudaResourceDesc *pResDesc,
                               const cudaTextureDesc *pTexDesc, const void *pResViewDesc);
  std::mutex objectDescsMutex_;
  std::unordered_map<uint64_t, ObjectDescs> textureDescs_, surfaceDescs_;

  struct ExternalMemory {
    std::shared_ptr<vgre::os::SharedMemory> memory;
    unsigned long long size = 0;
  };
  bool externalMemory(uint64_t id, unsigned long long offset, unsigned long long size, ExternalMemory &out);
  std::mutex externalMemoryMutex_;
  std::unordered_map<uint64_t, ExternalMemory> externalMemory_;
  uint64_t nextExternalMemory_ = 1;

  // Page-locked host memory: of cudaHostAlloc, or registered by the program. Keyed by address.
  mutable std::mutex pinnedMutex_;
  std::map<uintptr_t, PinnedMemory> pinned_;
};

} // namespace api
} // namespace vgre

#endif // VGRE_API_CUDA_INTERCEPTOR_H
