#ifndef VGRE_CORE_RUNTIME_ENGINE_H
#define VGRE_CORE_RUNTIME_ENGINE_H

#include "vgre/common/error_codes.h"
#include "vgre/common/types.h"
#include "vgre/core/graph_manager.h"
#include "vgre/core/robin_hood_hash_table.h"

#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>

namespace vgre {

// Forward declarations
namespace compiler {
class KernelParser;
class LLVMTranslationEngine;
} // namespace compiler
namespace core {
class Event;
class Scheduler;
class MemoryManager;
class VirtualGPUDevice;
class GraphManager;
} // namespace core
namespace runtime {
class CPUParallelExecutor;
class VectorEngine;
} // namespace runtime

namespace core {

/**
 * @brief Top-level orchestrator for the VGRE Engine.
 *
 * The RuntimeEngine manages device lifecycle, kernel compilation/dispatch,
 * and unified virtual memory across iGPU and CPU backends.
 */
class RuntimeEngine {
public:
  RuntimeEngine();
  ~RuntimeEngine();

  /**
   * @brief Bootstraps the VGRE environment, sensing hardware and initializing backends.
   * @return VGREResult::SUCCESS on success.
   */
  VGREResult initialize();

  /**
   * @brief Synchronously shuts down all executors and releases hardware resources.
   * @param isProcessExit True when called from the atexit-driven final
   *     teardown (the process is terminating regardless, so the OS reclaims
   *     everything) rather than a caller's mid-process vgre_shutdown() that
   *     might reinitialize later. See the comment at its one call site in
   *     the .cpp for why this distinction exists.
   */
  VGREResult shutdown(bool isProcessExit = false);
  
  bool isInitialized() const;

  /**
   * @brief Transpiles and JIT-compiles a CUDA kernel for the current backend.
   * @param name Symbolic name of the kernel.
   * @param source CUDA C++ source code.
   * @param outId Handle to the registered kernel.
   */
  VGREResult registerKernel(const std::string &name, const std::string &source,
                            KernelId &outId);

  VGREResult loadModule(const std::string &path, ModuleHandle &outModule);

  // Register an already-JIT-compiled kernel function directly (Track N bitcode path).
  VGREResult registerPrecompiledKernel(const std::string &name,
                                        CompiledKernelFn fn, KernelId &outId);

  VGREResult getKernelFromModule(ModuleHandle module, const std::string &name,
                                 KernelId &outId);

  VGREResult getModuleGlobal(ModuleHandle module, const std::string &name,
                             void *&outAddr, size_t &outSize);

  VGREResult getKernelArgTypes(KernelId id, std::vector<ArgType> &outTypes);
  const KernelIR *getKernelIR(KernelId id) const;
  // Look up KernelIR by compiled function pointer (used for iGPU fallback).
  const KernelIR *getKernelIRByFn(CompiledKernelFn fn) const;
  // CDP: look up a kernel by name (returns 0 if not found).
  KernelId lookupKernelIdByName(const char* name) const;
  // CDP: look up by compiled function address (scans kernelFnAddrMap_).
  KernelId lookupKernelIdByFn(void* fnPtr) const;

  /**
   * @brief Dynamically fuses multiple kernels into a single JIT unit.
   * @param ids Ordered list of kernel IDs to fuse.
   * @param outFusedId New kernel ID representing the fused unit.
   */
  VGREResult fuseKernels(const std::vector<KernelId> &ids, KernelId &outFusedId, std::string* outName = nullptr);

  VGREResult unloadModule(ModuleHandle module);

  // Block until JIT compilation for kernel `id` completes and the compiled
  // function is stored in kernelCache_. Safe to call concurrently; idempotent.
  // Used by the cluster dispatch path to pre-compile before sending LAUNCH_KERNEL
  // to workers — eliminates cold-JIT latency from the cluster wait critical path.
  VGREResult ensureKernelCompiled(KernelId id);

  VGREResult launchKernel(KernelId id, const dim3 &gridDim,
                          const dim3 &blockDim, void **args,
                          size_t sharedMem = 0, StreamId stream = 0,
                          const dim3 &gridOffset = dim3(0, 0, 0));

  // Which execution tier holds a registered backend kernel (for tests/diagnostics):
  //   5  Metal GPU   4  Vulkan GPU (forced)   3  Tier-2 SSA   2  native x86-64 JIT
  //   1  Tier-1 compiled   0  Tier-0 interpreter   -1 unknown.
  int backendKernelTierByName(const std::string &name);
  // Launches of `name` that ran on the GPU tier, and whether it has an automatically
  // selected (exact-math) GPU tier; -1 if `name` is not a from-source backend kernel.
  int64_t backendKernelGpuLaunchesByName(const std::string &name);
  // Automatic GPU selection is on (VGRE_EXEC_BACKEND=auto, or unset with a hardware GPU).
  static bool autoGpuSelection();
  int backendKernelAutoGpuByName(const std::string &name);

  // True for a raw PTX module (".version" + ".target" + an ".entry"), which runs
  // on the PTX interpreter in every build.
  static bool isPtxModuleSource(const std::string &source);
  // What cudaFuncGetAttributes and cuFuncGetAttribute report of a kernel. `source` is PTX
  // or CUDA C; an unknown kernel is false.
  struct KernelAttributes {
    size_t sharedBytes = 0, constBytes = 0, localBytes = 0;
    int maxThreadsPerBlock = 1024, registers = 0;
    int computeCapability = 0;   // it was compiled for (70: sm_70); 0: for the device it runs on
  };
  bool kernelAttributes(const std::string &name, const std::string &source, KernelAttributes &out);
  bool kernelAttributes(KernelId id, KernelAttributes &out);
  // Where each parameter lies in a launch's parameter buffer, and the buffer's size.
  bool kernelParameterOffsets(KernelId id, std::vector<size_t> &offsets, size_t &size);
  // Fill `ir` (name, source, per-parameter ArgType/size) from the `.entry name(…)`
  // signature of a PTX module. False if the entry is missing or malformed.
  static bool parsePtxEntrySignature(const std::string &ptx, const std::string &name,
                                     KernelIR &ir);

  // Convenience: register + launch in one call
  VGREResult launchKernel(const std::string &name, const std::string &source,
                          const dim3 &gridDim, const dim3 &blockDim,
                          void **args, size_t sharedMem = 0,
                          StreamId stream = 0,
                          const dim3 &gridOffset = dim3(0, 0, 0));

  // Cooperative kernel launch: grid-wide barrier via serialized block phases.
  // clusterDim > {1,1,1} routes to the thread-block-cluster path (P3-6): the
  // grid is tiled into clusters whose CTAs run concurrently with a shared cluster
  // barrier + Distributed Shared Memory (executor executeClustered).
  VGREResult launchCooperativeKernel(KernelId id, const dim3 &gridDim,
                                     const dim3 &blockDim, void **args,
                                     size_t sharedMem = 0, StreamId stream = 0,
                                     const dim3 &gridOffset = dim3(0, 0, 0),
                                     const dim3 &clusterDim = dim3(1, 1, 1));

  // Thread-block-cluster launch (Hopper, P3-6): convenience entry that routes to
  // the cooperative path with the given cluster shape.
  VGREResult launchClusteredKernel(KernelId id, const dim3 &gridDim,
                                    const dim3 &blockDim, const dim3 &clusterDim,
                                    void **args, size_t sharedMem = 0,
                                    StreamId stream = 0);
  VGREResult launchCooperativeKernel(const std::string &name,
                                     const std::string &source,
                                     const dim3 &gridDim, const dim3 &blockDim,
                                     void **args, size_t sharedMem = 0,
                                     StreamId stream = 0);

  // Multi-device cooperative launch — all devices execute concurrently with
  // independent per-device grid-wide barriers (this_grid().sync() works within
  // each device). A start-gate ensures all devices begin at the same instant,
  // mirroring hardware behaviour where all GPUs dispatch simultaneously.
  struct CoopMultiLaunchParams {
    std::string name;          ///< Kernel symbol name
    std::string source;        ///< CUDA C++ source for JIT compilation
    dim3        gridDim;       ///< Grid dimensions for this device
    dim3        blockDim;      ///< Block dimensions for this device
    void      **args    = nullptr; ///< Kernel arguments
    size_t      sharedMem = 0;    ///< Dynamic shared memory in bytes
    StreamId    stream    = 0;    ///< Target stream (0 = default)
  };
  VGREResult launchCooperativeKernelMultiDevice(
      const std::vector<CoopMultiLaunchParams> &launchList);

  // Runs what an executable graph's launch prepared, in the stream's order and after the
  // graph's previous launch (GraphManager::launch calls it).
  VGREResult dispatchGraph(const std::shared_ptr<GraphExec> &exec, const std::shared_ptr<const Graph> &plan,
                           std::vector<std::shared_ptr<GraphMemory>> memory, StreamId stream);

  // Device management
  int getDeviceCount() const;
  VGREResult setDevice(DeviceId id);
  DeviceId getDeviceId() const;
  VGREResult getDeviceProperties(DeviceId id, DeviceProperties &outProps);

  // Synchronization
  VGREResult synchronize();
  VGREResult streamSynchronize(StreamId stream);
  /// Until no device has work left: before memory is freed. On a worker thread it does nothing.
  void waitDevices();
  /// The schedulers forget a destroyed stream; work already submitted to it still runs.
  void releaseStream(StreamId stream);
  /// A new stream that stream 0 does not wait for, nor it for stream 0 (cudaStreamNonBlocking).
  void independentStream(StreamId stream);

  // Unified Virtual Memory
  VGREResult malloc(size_t size, MemoryHandle &outHandle);
  VGREResult mallocManaged(size_t size, MemoryHandle &outHandle,
                           unsigned int flags = 0);

  // Peer-to-Peer (P2P)
  VGREResult deviceCanAccessPeer(DeviceId device, DeviceId peerDevice,
                                 int *canAccess);
  VGREResult deviceEnablePeerAccess(DeviceId peerDevice);
  VGREResult deviceDisablePeerAccess(DeviceId peerDevice);

  // ── Graphs ───────────────────────────────────────────────────────────────
  // Everything about graphs but what needs the engine: null if it is not initialized.
  GraphManager *graphs() const;

  // Kernel nodes: the arguments are copied, by the kernel's parameter sizes. id 0: by `name`.
  VGREResult makeKernelNode(KernelId id, const dim3 &grid, const dim3 &block, void **args, size_t sharedMem,
                            GraphNode &out, const std::string &name = {});
  // Allocation nodes: the memory is there from now on, at the address the program is told.
  VGREResult makeMemoryNode(size_t bytes, DeviceId device, GraphNode &out);
  // A condition for a node of the graph, or of one that it runs.
  VGREResult makeCondition(GraphId graph, unsigned int defaultValue, bool assignDefault, uint64_t &outHandle);

  VGREResult graphCreate(GraphId &outGraph);
  VGREResult graphClone(GraphId srcGraph, GraphId &outCloneGraph);
  VGREResult graphInstantiate(GraphId graph, GraphExecId &outExec);
  VGREResult graphLaunch(GraphExecId exec, StreamId stream);
  VGREResult graphDestroy(GraphId graph);
  VGREResult graphExecDestroy(GraphExecId exec);
  VGREResult graphAddKernelNode(GraphId graph, KernelId kernelId, const std::string &name, const dim3 &grid,
                                const dim3 &block, void **args, const std::vector<ArgType> &argTypes,
                                const std::vector<uint64_t> &deps, uint64_t &outNodeId);
  VGREResult graphAddMemcpyNode(GraphId graph, void *dst, void *src, size_t count, int kind,
                                const std::vector<uint64_t> &deps, uint64_t &outNodeId);
  VGREResult graphAddMemsetNode(GraphId graph, void *dst, int value, size_t pitch, size_t width, size_t height,
                                size_t depth, const std::vector<uint64_t> &deps, uint64_t &outNodeId);
  VGREResult graphAddHostNode(GraphId graph, void (*fn)(void *), void *userData, const std::vector<uint64_t> &deps,
                              uint64_t &outNodeId, std::shared_ptr<void> owner = nullptr);
  // A conditional node that asks a host function, with a body that stays the program's own
  // graph until the graph is instantiated.
  VGREResult graphAddConditionalNode(GraphId graph, int (*condFn)(void *), void *condCtx, GraphId bodyGraph,
                                     GraphCondType condType, unsigned int maxIterations,
                                     const std::vector<uint64_t> &deps, uint64_t &outNodeId);
  VGREResult graphAddDependency(GraphId graph, uint64_t nodeId, uint64_t dependsOn);
  VGREResult graphUpdateKernelNode(GraphId graph, uint64_t nodeId, void **args, const std::vector<ArgType> &argTypes);
  VGREResult graphUpdateMemcpyNode(GraphId graph, uint64_t nodeId, void *dst, void *src, size_t count, int kind);

  // ── Stream capture ───────────────────────────────────────────────────────
  // What the next node captured on a stream depends on.
  struct CaptureFrontier {
    std::vector<uint64_t> nodes;
    std::vector<GraphEdgeData> edges;   // of nodes[i]
  };
  enum class CaptureMode { Global = 0, ThreadLocal = 1, Relaxed = 2 };
  enum class CaptureStatus { None = 0, Active = 1, Invalidated = 2 };
  struct CaptureInfo {
    CaptureStatus status = CaptureStatus::None;
    uint64_t id = 0;
    GraphId graph = 0;
    CaptureFrontier frontier;
  };
  // Into a new graph, or, with `graph`, into that one after the nodes given.
  VGREResult streamBeginCapture(StreamId stream, CaptureMode mode = CaptureMode::Global, GraphId graph = 0,
                                CaptureFrontier after = {});
  // outGraph 0: the capture had been invalidated.
  VGREResult streamEndCapture(StreamId stream, GraphId &outGraph);
  VGREResult streamCaptureInfo(StreamId stream, CaptureInfo &out) const;
  bool isStreamCapturing(StreamId stream) const;
  VGREResult streamUpdateCaptureDependencies(StreamId stream, const CaptureFrontier &nodes, bool replace);
  // If the stream is capturing, the node joins the graph, after what the stream captured last,
  // and `captured` is set. Otherwise the caller goes on; an error means that it may not.
  VGREResult captureNode(StreamId stream, GraphNode node, bool &captured, uint64_t *outNodeId = nullptr);
  // For what cannot be captured: ERR_CAPTURE_UNSUPPORTED on a capturing stream, which it invalidates.
  VGREResult refuseCapture(StreamId stream);
  VGREResult refuseAnyCapture();   // for what concerns all streams
  // Events: a recording on a capturing stream stands for the nodes so far, and a wait for it
  // makes the waiting stream part of the capture. `external`: nodes of their own instead.
  VGREResult captureEventRecord(StreamId stream, Event *event, bool external, bool &captured);
  VGREResult captureEventWait(StreamId stream, Event *event, bool external, bool &captured);
  // ERR_CAPTURED_EVENT if the event was last recorded in a capture, which that invalidates.
  VGREResult refuseCapturedEvent(const Event *event);
  void forgetEvent(const Event *event);

  // Access sub-systems
  MemoryManager &getMemoryManager();
  MemoryManager &getMemoryManager(DeviceId device);
  // Returns the MemoryManager of the device that actually owns `handle`,
  // regardless of the calling thread's current device.  CUDA pointer operations
  // (cudaFree, cudaMemcpy, …) work on a pointer no matter which device is
  // current, so they must resolve the owning device rather than assuming the
  // current one.  Falls back to the current device's manager if no device owns
  // the handle (so the caller still gets a well-defined error).
  MemoryManager &memoryManagerForHandle(MemoryHandle handle);
  Scheduler &getScheduler();
  VirtualGPUDevice &getDevice();
  VirtualGPUDevice &getDevice(DeviceId id);

  // Singleton
  static RuntimeEngine &instance();

  // Per-device helpers (returns scheduler/memory manager for the calling
  // thread's current device; must be called with initialized_ == true).
  Scheduler &currentScheduler();
  MemoryManager &currentMemoryManager();

private:
  bool initialized_ = false;
  std::vector<std::unique_ptr<VirtualGPUDevice>> devices_;

  // Thread-local current device: each OS thread has its own binding so that
  // cudaSetDevice(i) in one thread does not affect other threads.
  static thread_local DeviceId tlCurrentDeviceId_;

  // Per-device MemoryManagers (index == device id).
  std::vector<std::unique_ptr<MemoryManager>> deviceMemManagers_;

  // Per-device Scheduler raw pointers (index == device id).
  // deviceSchedulers_[0] == &Scheduler::instance() (global singleton).
  // deviceSchedulers_[1..N-1] point into ownedDeviceSchedulers_.
  std::vector<Scheduler*> deviceSchedulers_;
  // Owned schedulers for devices 1..N (device 0 uses the global singleton).
  std::vector<std::unique_ptr<Scheduler>> ownedDeviceSchedulers_;

  // Kept for backwards compat; always == deviceSchedulers_[0].
  Scheduler *scheduler_ = nullptr;
  std::unique_ptr<compiler::KernelParser> parser_;
  std::unique_ptr<compiler::LLVMTranslationEngine> translator_;

  // Backend kernels: compiled by the from-scratch CUDA-C front-end (every kernel
  // in a build without LLVM) or prepared for the PTX interpreter (raw PTX module
  // kernels, every build). Keyed by KernelId; launchKernel routes direct
  // (non-graph-captured) launches here. Defined in runtime_engine_backend.cpp.
  struct BackendKernel;
  std::unordered_map<KernelId, std::shared_ptr<BackendKernel>> backendKernels_;
  std::shared_ptr<BackendKernel> makeBackendKernel(const std::string &name,
                                                   const std::string &source);
  std::shared_ptr<BackendKernel> makeCpuBackendKernel(const std::string &name,
                                                      const std::string &source);
  static bool backendKernelHasAutoGpu(const std::shared_ptr<BackendKernel> &bk);
  VGREResult launchBackendKernel(const std::shared_ptr<BackendKernel> &bk,
                                 const dim3 &gridDim, const dim3 &blockDim,
                                 void **args, size_t sharedMem,
                                 const std::string &kernelName,
                                 bool recordProfile, StreamId stream = 0);
  std::unique_ptr<runtime::CPUParallelExecutor> executor_;
  std::unique_ptr<runtime::VectorEngine> vectorEngine_;
  std::unique_ptr<GraphManager> graphManager_;

  // ── Stream capture ──
  struct StreamCapture {
    uint64_t id = 0;
    GraphId graph = 0;
    StreamId origin = 0;
    std::thread::id thread;
    CaptureMode mode = CaptureMode::Global;
    bool ownsGraph = false;
    VGREResult error = VGREResult::SUCCESS;       // why it is invalid
    std::map<StreamId, CaptureFrontier> streams;  // those in the capture
  };
  std::shared_ptr<StreamCapture> captureOf(StreamId stream) const;
  std::shared_ptr<StreamCapture> blockingCapture() const;
  // The legacy stream may not be used while one that it waits for is capturing.
  VGREResult refuseImplicit(StreamId stream);
  std::unordered_map<StreamId, std::shared_ptr<StreamCapture>> captures_;
  struct CapturedEvent { std::weak_ptr<StreamCapture> capture; CaptureFrontier frontier; };
  std::unordered_map<const Event *, CapturedEvent> capturedEvents_;
  uint64_t nextCaptureId_ = 1;

  // ── Launching ──
  // A launch on a capturing stream becomes a node; the second value says whether it did.
  std::pair<VGREResult, bool> captureKernel(KernelId id, const dim3 &grid, const dim3 &block, void **args, size_t sharedMem,
                                            StreamId stream, bool cooperative = false, const dim3 &cluster = dim3(1, 1, 1));
  // The kernel's code and description, once its compilation has finished. mutex_ is held.
  VGREResult resolveKernel(KernelId id, KernelIR *&ir, CompiledKernelFn &fn);
  // Copies of the arguments; a null one is an error, or zeros if `optional`.
  static VGREResult copyKernelArgs(const KernelIR &ir, void **args, bool optional,
                                   std::vector<std::vector<uint8_t>> &out);
  static uint64_t kernelFlopsPerBlock(const KernelIR &ir, const dim3 &blockDim);
  struct GraphOp;
  using GraphOps = std::vector<GraphOp>;
  VGREResult prepareGraph(const Graph &graph, GraphOps &ops);
  void runGraph(const GraphOps &ops, MemoryManager &mm);
  void runGraphKernel(const GraphOp &op);

  // Kernel caches
  std::unordered_map<KernelId, CompiledKernelFn> kernelCache_;
  std::unordered_map<KernelId, KernelIR> kernelIRCache_;
  std::unordered_map<void*, KernelId> kernelFnAddrMap_; // reverse map for CDP
  std::unordered_map<KernelId, JITFuture> pendingKernels_;
  RobinHoodHashTable<std::string, KernelId, vgre::common::SipHash24> kernelNames_;
  // Which kernel a (name, source) pair is; an empty source marks a name registered from one.
  std::unordered_map<std::string, KernelId> kernelsBySource_;
  static std::string kernelKey(const std::string &name, const std::string &source) {
    return name + '\n' + (source.empty() ? std::string() : std::to_string(source.size()) + '/' + std::to_string(std::hash<std::string>{}(source)));
  }
  KernelId nextKernelId_ = 1;
  std::unordered_set<KernelId> warnedSyncthreads_;
  std::thread benchmarkThread_;
  mutable std::recursive_mutex mutex_;
};

} // namespace core
} // namespace vgre

#endif // VGRE_CORE_RUNTIME_ENGINE_H
