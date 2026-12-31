// Running graphs: GraphManager::launch hands over a plan (the nodes in dependency order), which
// becomes one task of the stream. The nodes of child and conditional graphs run inside it.
//
// GPU-resident memory (vgre/core/device_residency.h) is synced per node, when the node runs:
// backend kernels go through the engine's launch (the GPU tiers keep their data, a CPU tier
// syncs), copies and fills through their hooks, JIT kernels (CPU) sync everything. Host functions
// follow CUDA's rule: they may not read cudaMalloc memory on the host.

#include "vgre/core/runtime_engine.h"
#include "vgre/advanced/adaptive_execution_engine.h"
#include "vgre/advanced/runtime_profiler.h"
#include "vgre/common/logger.h"
#include "vgre/core/device_residency.h"
#include "vgre/core/event.h"
#include "vgre/core/memory_manager.h"
#include "vgre/core/scheduler.h"
#include "vgre/core/virtual_gpu_device.h"
#include "vgre/runtime/cpu_parallel_executor.h"

#include <chrono>
#include <cstring>

namespace vgre {
namespace core {

struct RuntimeEngine::GraphOp {
  const GraphNode *node = nullptr;   // the plan's
  std::vector<GraphOps> bodies;

  // KERNEL
  std::shared_ptr<BackendKernel> backend;
  CompiledKernelFn fn;               // if there is no backend kernel
  std::string name;
  std::vector<std::vector<uint8_t>> args;
  size_t staticSharedMem = 0;
  uint64_t flopsPerBlock = 0;
  uint64_t memBytes = 0;
  bool usesSyncthreads = false;
};

// mutex_ is held.
VGREResult RuntimeEngine::prepareGraph(const Graph &graph, GraphOps &ops) {
  ops.reserve(graph.nodes.size());
  for (const GraphNode &node : graph.nodes) {
    GraphOp op;
    op.node = &node;
    for (const auto &body : node.bodies) {
      op.bodies.emplace_back();
      if (auto r = prepareGraph(*body, op.bodies.back()); r != VGREResult::SUCCESS) return r;
    }
    if (node.type == GraphNodeType::KERNEL) {
      KernelId id = node.kernelId;
      if (id == 0) {
        const auto named = kernelNames_.find(node.kernelName);
        if (named != kernelNames_.end()) id = named->second;
      }
      const auto backend = backendKernels_.find(id);
      const KernelIR *ir = nullptr;
      if (backend != backendKernels_.end()) {
        op.backend = backend->second;
        const auto known = kernelIRCache_.find(id);
        if (known != kernelIRCache_.end()) ir = &known->second;
      } else {
        KernelIR *resolved = nullptr;
        if (auto r = resolveKernel(id, resolved, op.fn); r != VGREResult::SUCCESS) {
          VGRE_LOG_ERROR("RuntimeEngine", "Graph launch: no code for kernel '" + node.kernelName + "'");
          return r;
        }
        ir = resolved;
      }
      op.args = node.capturedArgs;   // a kernel may write its parameters: each launch has its own
      op.name = ir ? ir->name : node.kernelName;
      if (ir) {
        op.staticSharedMem = ir->sharedMemSize;
        op.usesSyncthreads = ir->usesSyncthreads;
        op.flopsPerBlock = kernelFlopsPerBlock(*ir, node.blockDim);
        for (size_t i = 0; i < ir->argTypes.size() && i < op.args.size(); ++i) {
          void *ptr = nullptr;
          if (ir->argTypes[i] != ArgType::POINTER || op.args[i].size() != sizeof ptr) continue;
          std::memcpy(&ptr, op.args[i].data(), sizeof ptr);
          if (ptr && currentMemoryManager().isValidHandle(ptr)) op.memBytes += currentMemoryManager().getAllocationSize(ptr);
        }
      }
    }
    ops.push_back(std::move(op));
  }
  return VGREResult::SUCCESS;
}

void RuntimeEngine::runGraphKernel(const GraphOp &op) {
  const GraphNode &node = *op.node;
  std::vector<void *> args;
  for (const auto &arg : op.args) args.push_back(const_cast<uint8_t *>(arg.data()));
  const uint64_t blocks = node.gridDim.total();
  const auto start = std::chrono::steady_clock::now();
  VGREResult result = VGREResult::SUCCESS;
  if (op.backend) {
    result = launchBackendKernel(op.backend, node.gridDim, node.blockDim, args.data(), node.sharedMemBytes, op.name, false);
  } else {
    VGRE_HOST_ACCESS();   // a CPU kernel reads and writes device memory on the host
    const size_t shared = node.sharedMemBytes + op.staticSharedMem;
    const uint64_t bytesPerBlock = blocks ? op.memBytes / blocks : 0;
    if (node.clusterDim.total() > 1)
      result = executor_->executeClustered(op.fn, node.gridDim, node.blockDim, node.clusterDim, args.data(), shared,
                                           op.flopsPerBlock, bytesPerBlock);
    else if (node.cooperative)
      result = executor_->executeCooperative(op.fn, node.gridDim, node.blockDim, args.data(), shared, op.flopsPerBlock,
                                             bytesPerBlock);
    else
      result = executor_->execute(op.fn, node.gridDim, node.blockDim, args.data(), shared, op.flopsPerBlock, bytesPerBlock,
                                  dim3(0, 0, 0), op.usesSyncthreads);
  }
  const auto end = std::chrono::steady_clock::now();
  if (result != VGREResult::SUCCESS) {
    VGRE_LOG_ERROR("RuntimeEngine", "Graph kernel '" + op.name + "' failed: " + resultToString(result));
    return;
  }
  const double ms = std::chrono::duration<double, std::milli>(end - start).count();
  const uint64_t flops = op.flopsPerBlock * blocks;
  auto &profiler = vgre::advanced::RuntimeProfiler::instance();
  if (profiler.isEnabled()) {
    vgre::advanced::ProfileEvent event;
    event.kernelName = op.name;
    event.durationMs = ms;
    event.memoryBytes = op.memBytes;
    event.flops = flops;
    event.gridDim = node.gridDim;
    event.blockDim = node.blockDim;
    event.staticSharedMemoryBytes = op.staticSharedMem;
    event.dynamicSharedMemoryBytes = node.sharedMemBytes;
    event.threadsUsed = static_cast<int>(node.blockDim.total());
    event.timestamp = end;
    event.isKernelLaunch = true;
    profiler.recordEvent(event);
  }
  vgre::advanced::AdaptiveExecutionEngine::instance().recordExecution(op.name, node.blockDim.total(), 8, ms, op.memBytes, flops);
}

static uint64_t fill(const GraphNode &node) {
  const size_t row = node.memsetWidth * node.memsetElement, rows = node.memsetHeight * node.memsetDepth;
  const size_t slice = node.memsetSlice ? node.memsetSlice : node.memsetHeight * node.memsetPitch;
  auto *base = static_cast<uint8_t *>(node.dst);
  // the fill's whole extent: GPU-resident copies of it are stale afterwards
  residency::hostRange(base, (node.memsetDepth - 1) * slice + (node.memsetHeight - 1) * node.memsetPitch + row, true);
  for (size_t r = 0; r < rows; ++r) {
    uint8_t *at = base + r / node.memsetHeight * slice + r % node.memsetHeight * node.memsetPitch;
    if (node.memsetElement == 1) std::memset(at, static_cast<int>(node.memsetValue), row);
    else if (node.memsetElement == 2) std::fill_n(reinterpret_cast<uint16_t *>(at), node.memsetWidth, static_cast<uint16_t>(node.memsetValue));
    else std::fill_n(reinterpret_cast<uint32_t *>(at), node.memsetWidth, node.memsetValue);
  }
  return row * rows;
}

static unsigned int conditionValue(const GraphCondition &condition) {
  unsigned int value = 0;
  residency::hostRange(condition.cell.get(), sizeof value, false);   // a kernel set it, maybe on a GPU
  std::memcpy(&value, condition.cell.get(), sizeof value);
  return value;
}

void RuntimeEngine::runGraph(const GraphOps &ops, MemoryManager &mm) {
  for (const GraphOp &op : ops) {
    const GraphNode &node = *op.node;
    const auto start = std::chrono::steady_clock::now();
    uint64_t bytes = 0;
    switch (node.type) {
    case GraphNodeType::KERNEL:
      runGraphKernel(op);
      continue;   // records its own profile
    case GraphNodeType::MEMCPY:
      if (node.pitched.copy) node.pitched.copy->run();
      else if (node.kind == VGRE_MEMCPY_HOST_TO_DEVICE) memoryManagerForHandle(node.dst).copyHostToDevice(node.dst, node.src, node.count);
      else if (node.kind == VGRE_MEMCPY_DEVICE_TO_HOST) memoryManagerForHandle(node.src).copyDeviceToHost(node.dst, node.src, node.count);
      else memoryManagerForHandle(node.dst).copyDeviceToDevice(node.dst, node.src, node.count, &memoryManagerForHandle(node.src));
      continue;   // so do copies
    case GraphNodeType::MEMSET:
      bytes = fill(node);
      break;
    case GraphNodeType::HOST:
      node.hostFn(node.hostUserData);
      break;
    case GraphNodeType::CHILD:
      runGraph(op.bodies[0], mm);
      break;
    case GraphNodeType::CONDITIONAL: {
      const auto value = [&]() -> int64_t {
        return node.condition ? static_cast<int64_t>(conditionValue(*node.condition)) : node.condFn(node.condCtx);
      };
      if (node.condType == GraphCondType::WHILE) {
        // Only a host function's loop has a limit.
        for (unsigned int i = 0; (node.condition || i < node.maxIterations) && value() != 0; ++i) runGraph(op.bodies[0], mm);
      } else if (node.condType == GraphCondType::IF || node.condFn) {
        const size_t body = value() != 0 ? 0 : 1;
        if (body < op.bodies.size()) runGraph(op.bodies[body], mm);
      } else {
        const auto body = static_cast<uint64_t>(value());
        if (body < op.bodies.size()) runGraph(op.bodies[body], mm);
      }
      break;
    }
    case GraphNodeType::EVENT_RECORD:   // every node it depends on has run
      static_cast<Event *>(node.eventHandle)->recordNow();
      break;
    case GraphNodeType::EVENT_WAIT:
      if (auto recording = static_cast<Event *>(node.eventHandle)->pending(); recording.valid())
        Scheduler::blockOn([&recording]() { recording.wait(); });
      break;
    case GraphNodeType::SEMAPHORE_SIGNAL:
    case GraphNodeType::SEMAPHORE_WAIT:
    case GraphNodeType::BATCH_MEM_OP:
      (*node.action)();
      break;
    case GraphNodeType::EMPTY:
    case GraphNodeType::MEMALLOC:   // the launch has done these, in the program's order
    case GraphNodeType::MEMFREE:
      continue;
    }
    auto &profiler = vgre::advanced::RuntimeProfiler::instance();
    if (!profiler.isEnabled()) continue;
    const auto end = std::chrono::steady_clock::now();
    vgre::advanced::ProfileEvent event;
    event.kernelName = std::string("graph::") + graphNodeTypeName(node.type);
    event.durationMs = std::chrono::duration<double, std::milli>(end - start).count();
    event.memoryBytes = bytes;
    if (bytes && event.durationMs > 0) {
      event.throughputGBps = static_cast<double>(bytes) / 1e6 / event.durationMs;
      mm.recordMemoryBandwidth(bytes, event.durationMs);
    }
    event.timestamp = end;
    profiler.recordEvent(event);
  }
}

static void assignDefaults(const Graph &graph) {
  for (const auto &condition : graph.conditions)
    if (condition->assignDefault) {
      residency::hostRange(condition->cell.get(), sizeof condition->defaultValue, true);
      std::memcpy(condition->cell.get(), &condition->defaultValue, sizeof condition->defaultValue);
    }
  for (const auto &node : graph.nodes)
    for (const auto &body : node.bodies) assignDefaults(*body);
}

VGREResult RuntimeEngine::dispatchGraph(const std::shared_ptr<GraphExec> &exec, const std::shared_ptr<const Graph> &plan,
                                        std::vector<std::shared_ptr<GraphMemory>> memory, StreamId stream) {
  stream = resolveStream(stream);
  auto ops = std::make_shared<GraphOps>();
  MemoryManager *mm = nullptr;
  Scheduler *scheduler = nullptr;
  int priority = 0;
  {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    if (!initialized_) return VGREResult::ERR_NOT_INITIALIZED;
    if (auto r = prepareGraph(*plan, *ops); r != VGREResult::SUCCESS) return r;
    mm = &currentMemoryManager();
    scheduler = &currentScheduler();
    if (stream != 0) (void)devices_[static_cast<size_t>(tlCurrentDeviceId_)]->getStreamPriority(stream, priority);
  }
  // One executable graph runs once at a time: this launch waits for the one before, which on
  // another stream may still be running.
  std::shared_future<VGREResult> before;
  if (exec->lastLaunch.valid() && exec->lastStream != stream) before = exec->lastLaunch;
  auto launched = scheduler->submitStreamTask(
      stream,
      // The task keeps what it uses: the program may destroy the graphs meanwhile.
      [this, exec, plan, ops, mm, before, memory = std::move(memory)]() {
        if (before.valid()) Scheduler::blockOn([&before]() { before.wait(); });
        assignDefaults(*plan);
        runGraph(*ops, *mm);
        if (GraphManager *manager = graphs()) manager->finishLaunch(memory);
      },
      priority).share();
  if (!launched.valid()) return VGREResult::ERR_LAUNCH_FAILURE;
  if (launched.wait_for(std::chrono::seconds(0)) == std::future_status::ready && launched.get() != VGREResult::SUCCESS)
    return launched.get();   // refused: the scheduler is shutting down
  exec->lastStream = stream;
  exec->lastLaunch = launched;
  return VGREResult::SUCCESS;
}

} // namespace core
} // namespace vgre
