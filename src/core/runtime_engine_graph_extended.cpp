// The engine's part in building graphs: the nodes of its kernels and memory, and stream capture.

#include "vgre/advanced/adaptive_execution_engine.h"
#include "vgre/common/logger.h"
#include "vgre/core/event.h"
#include "vgre/core/graph_manager.h"
#include "vgre/core/memory_manager.h"
#include "vgre/core/runtime_engine.h"
#include "vgre/core/virtual_gpu_device.h"

#include <algorithm>
#include <cstring>

namespace vgre {
namespace core {

GraphManager *RuntimeEngine::graphs() const {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  return initialized_ ? graphManager_.get() : nullptr;
}

// ── Nodes ───────────────────────────────────────────────────────────────────

static size_t argTypeSize(ArgType type) {
  switch (type) {
  case ArgType::INT32: case ArgType::UINT32: case ArgType::FLOAT32: return 4;
  case ArgType::FLOAT16: case ArgType::BFLOAT16: return 2;
  case ArgType::STRUCT: return 0;   // only the kernel's description says
  default: return 8;
  }
}

VGREResult RuntimeEngine::copyKernelArgs(const KernelIR &ir, void **args, bool optional,
                                         std::vector<std::vector<uint8_t>> &out) {
  out.clear();
  for (size_t i = 0; i < ir.argTypes.size(); ++i) {
    const size_t size = i < ir.argSizes.size() && ir.argSizes[i] ? ir.argSizes[i] : argTypeSize(ir.argTypes[i]);
    if (size == 0 || size > 64 * 1024) {
      VGRE_LOG_ERROR("RuntimeEngine", "Kernel '" + ir.name + "': no usable size for argument " + std::to_string(i));
      return VGREResult::ERR_INVALID_VALUE;
    }
    out.emplace_back(size, uint8_t{0});
    if (args && args[i]) std::memcpy(out.back().data(), args[i], size);
    else if (!optional) return VGREResult::ERR_INVALID_VALUE;
  }
  return VGREResult::SUCCESS;
}

// staticFlopCount weighs the kernel's floating-point instructions. Where the analysis could not
// run, the calibrated share of all instructions stands in for it.
uint64_t RuntimeEngine::kernelFlopsPerBlock(const KernelIR &ir, const dim3 &blockDim) {
  uint64_t perThread = 1;   // a minimum, so that throughput is never a division by zero
  if (ir.staticFlopCount > 0) {
    perThread = ir.staticFlopCount;
  } else if (!ir.flopCountVerified && ir.estimatedInstructionCount > 0) {
    const double share = advanced::AdaptiveExecutionEngine::instance().getFlopPerInstruction();
    const auto n = static_cast<double>(ir.estimatedInstructionCount);
    perThread = std::max<uint64_t>(1, share > 0.0 ? static_cast<uint64_t>(n * share) : ir.estimatedInstructionCount / 4);
  }
  return blockDim.total() * perThread;
}

VGREResult RuntimeEngine::makeKernelNode(KernelId id, const dim3 &grid, const dim3 &block, void **args,
                                         size_t sharedMem, GraphNode &out, const std::string &name) {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  if (!initialized_) return VGREResult::ERR_NOT_INITIALIZED;
  if (id == 0) {
    const auto named = kernelNames_.find(name);
    if (named != kernelNames_.end()) id = named->second;
  }
  const auto known = kernelIRCache_.find(id);
  if (known == kernelIRCache_.end()) return VGREResult::ERR_INVALID_KERNEL;
  KernelIR *ir = &known->second;
  bool sized = true;   // the size of a struct may be known only when the kernel is compiled
  for (size_t i = 0; i < ir->argTypes.size(); ++i)
    sized = sized && (ir->argTypes[i] != ArgType::STRUCT || (i < ir->argSizes.size() && ir->argSizes[i]));
  if (!sized && !backendKernels_.count(id)) {
    CompiledKernelFn fn;
    if (auto r = resolveKernel(id, ir, fn); r != VGREResult::SUCCESS) return r;
  }
  out.type = GraphNodeType::KERNEL;
  out.kernelId = id;
  out.kernelName = ir->name;
  out.gridDim = grid;
  out.blockDim = block;
  out.sharedMemBytes = sharedMem;
  out.params.reset();   // described the arguments it had
  return copyKernelArgs(*ir, args, false, out.capturedArgs);
}

// Device memory that the last reference frees, if the engine that has it is still there.
static std::shared_ptr<void> deviceBlock(MemoryHandle memory) {
  return {memory, [](void *p) {
            auto &engine = RuntimeEngine::instance();
            if (engine.isInitialized()) (void)engine.memoryManagerForHandle(p).free(p);
          }};
}

VGREResult RuntimeEngine::makeMemoryNode(size_t bytes, DeviceId device, GraphNode &out) {
  GraphManager *manager = graphs();
  if (!manager) return VGREResult::ERR_NOT_INITIALIZED;
  if (bytes == 0) return VGREResult::ERR_INVALID_VALUE;
  if (device < 0 || device >= getDeviceCount()) return VGREResult::ERR_INVALID_DEVICE;
  MemoryHandle memory = nullptr;
  if (auto r = deviceMemManagers_[static_cast<size_t>(device)]->allocate(bytes, memory, device); r != VGREResult::SUCCESS)
    return r;
  out.type = GraphNodeType::MEMALLOC;
  out.memory = manager->adoptMemory(deviceBlock(memory), bytes, device);
  return VGREResult::SUCCESS;
}

VGREResult RuntimeEngine::makeCondition(GraphId graph, unsigned int defaultValue, bool assignDefault, uint64_t &outHandle) {
  GraphManager *manager = graphs();
  if (!manager) return VGREResult::ERR_NOT_INITIALIZED;
  MemoryHandle cell = nullptr;
  if (auto r = malloc(sizeof defaultValue, cell); r != VGREResult::SUCCESS) return r;
  auto condition = std::make_shared<GraphCondition>();
  condition->cell = deviceBlock(cell);
  condition->defaultValue = defaultValue;
  condition->assignDefault = assignDefault;
  if (auto r = manager->addCondition(graph, condition); r != VGREResult::SUCCESS) return r;
  outHandle = reinterpret_cast<uintptr_t>(cell);
  return VGREResult::SUCCESS;
}

// ── The graph functions of the C API and of libraries ───────────────────────

VGREResult RuntimeEngine::graphCreate(GraphId &outGraph) {
  GraphManager *manager = graphs();
  return manager ? manager->createGraph(outGraph) : VGREResult::ERR_NOT_INITIALIZED;
}

VGREResult RuntimeEngine::graphClone(GraphId srcGraph, GraphId &outCloneGraph) {
  GraphManager *manager = graphs();
  return manager ? manager->cloneGraph(srcGraph, outCloneGraph) : VGREResult::ERR_NOT_INITIALIZED;
}

VGREResult RuntimeEngine::graphInstantiate(GraphId graph, GraphExecId &outExec) {
  GraphManager *manager = graphs();
  return manager ? manager->instantiate(graph, outExec) : VGREResult::ERR_NOT_INITIALIZED;
}

VGREResult RuntimeEngine::graphLaunch(GraphExecId exec, StreamId stream) {
  GraphManager *manager = graphs();
  if (!manager) return VGREResult::ERR_NOT_INITIALIZED;
  if (auto r = refuseCapture(stream); r != VGREResult::SUCCESS) return r;   // a child node is how a graph gets into another
  return manager->launch(exec, stream);
}

VGREResult RuntimeEngine::graphDestroy(GraphId graph) {
  GraphManager *manager = graphs();
  return manager ? manager->destroyGraph(graph) : VGREResult::ERR_NOT_INITIALIZED;
}

VGREResult RuntimeEngine::graphExecDestroy(GraphExecId exec) {
  GraphManager *manager = graphs();
  return manager ? manager->destroyGraphExec(exec) : VGREResult::ERR_NOT_INITIALIZED;
}

// The caller's types say how large the arguments are, where the kernel is not known yet or
// takes none.
static VGREResult copyTypedArgs(void **args, const std::vector<ArgType> &types, std::vector<std::vector<uint8_t>> &out) {
  out.clear();
  for (size_t i = 0; i < types.size(); ++i) {
    const size_t size = argTypeSize(types[i]);
    if (!size || !args || !args[i]) return VGREResult::ERR_INVALID_VALUE;
    const auto *from = static_cast<const uint8_t *>(args[i]);
    out.emplace_back(from, from + size);
  }
  return VGREResult::SUCCESS;
}

VGREResult RuntimeEngine::graphAddKernelNode(GraphId graph, KernelId kernelId, const std::string &name,
                                             const dim3 &grid, const dim3 &block, void **args,
                                             const std::vector<ArgType> &argTypes, const std::vector<uint64_t> &deps,
                                             uint64_t &outNodeId) {
  GraphManager *manager = graphs();
  if (!manager) return VGREResult::ERR_NOT_INITIALIZED;
  GraphNode node;
  auto r = makeKernelNode(kernelId, grid, block, args, 0, node, name);
  if (r == VGREResult::ERR_INVALID_KERNEL) {   // by name: it may be registered before the launch
    node.type = GraphNodeType::KERNEL;
    node.kernelId = kernelId;
    node.kernelName = name;
    node.gridDim = grid;
    node.blockDim = block;
    r = copyTypedArgs(args, argTypes, node.capturedArgs);
  }
  if (r != VGREResult::SUCCESS) return r;
  node.deps = deps;
  return manager->addNode(graph, std::move(node), outNodeId);
}

static GraphNode memcpyNode(void *dst, void *src, size_t count, int kind) {
  GraphNode node;
  node.type = GraphNodeType::MEMCPY;
  node.dst = dst;
  node.src = src;
  node.count = count;
  node.kind = kind;
  return node;
}

VGREResult RuntimeEngine::graphAddMemcpyNode(GraphId graph, void *dst, void *src, size_t count, int kind,
                                             const std::vector<uint64_t> &deps, uint64_t &outNodeId) {
  GraphManager *manager = graphs();
  if (!manager) return VGREResult::ERR_NOT_INITIALIZED;
  GraphNode node = memcpyNode(dst, src, count, kind);
  node.deps = deps;
  return manager->addNode(graph, std::move(node), outNodeId);
}

VGREResult RuntimeEngine::graphAddMemsetNode(GraphId graph, void *dst, int value, size_t pitch, size_t width,
                                             size_t height, size_t depth, const std::vector<uint64_t> &deps,
                                             uint64_t &outNodeId) {
  GraphManager *manager = graphs();
  if (!manager) return VGREResult::ERR_NOT_INITIALIZED;
  GraphNode node;
  node.type = GraphNodeType::MEMSET;
  node.deps = deps;
  node.dst = dst;
  node.memsetValue = static_cast<uint8_t>(value);
  node.memsetPitch = pitch;
  node.memsetWidth = width;
  node.memsetHeight = height;
  node.memsetDepth = depth;
  return manager->addNode(graph, std::move(node), outNodeId);
}

VGREResult RuntimeEngine::graphAddHostNode(GraphId graph, void (*fn)(void *), void *userData,
                                           const std::vector<uint64_t> &deps, uint64_t &outNodeId,
                                           std::shared_ptr<void> owner) {
  GraphManager *manager = graphs();
  if (!manager) return VGREResult::ERR_NOT_INITIALIZED;
  GraphNode node;
  node.type = GraphNodeType::HOST;
  node.deps = deps;
  node.hostFn = fn;
  node.hostUserData = userData;
  node.hostOwner = std::move(owner);
  return manager->addNode(graph, std::move(node), outNodeId);
}

VGREResult RuntimeEngine::graphAddConditionalNode(GraphId graph, int (*condFn)(void *), void *condCtx, GraphId bodyGraph,
                                                  GraphCondType condType, unsigned int maxIterations,
                                                  const std::vector<uint64_t> &deps, uint64_t &outNodeId) {
  GraphManager *manager = graphs();
  if (!manager) return VGREResult::ERR_NOT_INITIALIZED;
  GraphNode node;
  node.type = GraphNodeType::CONDITIONAL;
  node.deps = deps;
  node.condFn = condFn;
  node.condCtx = condCtx;
  node.condType = condType;
  node.maxIterations = maxIterations;
  node.bodies.push_back(manager->getGraph(bodyGraph));
  return manager->addNode(graph, std::move(node), outNodeId);
}

VGREResult RuntimeEngine::graphAddDependency(GraphId graph, uint64_t nodeId, uint64_t dependsOn) {
  GraphManager *manager = graphs();
  return manager ? manager->addDependencies(graph, &dependsOn, &nodeId, nullptr, 1) : VGREResult::ERR_NOT_INITIALIZED;
}

VGREResult RuntimeEngine::graphUpdateKernelNode(GraphId graph, uint64_t nodeId, void **args,
                                                const std::vector<ArgType> &argTypes) {
  GraphManager *manager = graphs();
  if (!manager) return VGREResult::ERR_NOT_INITIALIZED;
  GraphNode node, updated;
  GraphId of = 0;
  if (manager->getNode(nodeId, node, &of) != VGREResult::SUCCESS || of != graph || node.type != GraphNodeType::KERNEL)
    return VGREResult::ERR_INVALID_VALUE;
  updated = node;
  auto r = makeKernelNode(node.kernelId, node.gridDim, node.blockDim, args, node.sharedMemBytes, updated, node.kernelName);
  if (r == VGREResult::ERR_INVALID_KERNEL) r = copyTypedArgs(args, argTypes, updated.capturedArgs);
  return r == VGREResult::SUCCESS ? manager->setNode(nodeId, updated) : r;
}

VGREResult RuntimeEngine::graphUpdateMemcpyNode(GraphId graph, uint64_t nodeId, void *dst, void *src, size_t count, int kind) {
  GraphManager *manager = graphs();
  if (!manager) return VGREResult::ERR_NOT_INITIALIZED;
  GraphNode node;
  GraphId of = 0;
  if (manager->getNode(nodeId, node, &of) != VGREResult::SUCCESS || of != graph) return VGREResult::ERR_INVALID_VALUE;
  return manager->setNode(nodeId, memcpyNode(dst, src, count, kind));
}

// ── Stream capture ──────────────────────────────────────────────────────────

std::shared_ptr<RuntimeEngine::StreamCapture> RuntimeEngine::captureOf(StreamId stream) const {
  const auto it = captures_.find(stream);
  return it == captures_.end() ? nullptr : it->second;
}

// The legacy stream waits for the streams that are not cudaStreamNonBlocking.
std::shared_ptr<RuntimeEngine::StreamCapture> RuntimeEngine::blockingCapture() const {
  for (const auto &[stream, capture] : captures_) {
    unsigned int flags = 0;
    if (devices_[static_cast<size_t>(tlCurrentDeviceId_)]->getStreamFlags(stream, flags) == VGREResult::SUCCESS && !(flags & 1))
      return capture;
  }
  return nullptr;
}

VGREResult RuntimeEngine::refuseImplicit(StreamId stream) {
  if (stream != 0) return VGREResult::SUCCESS;
  const auto capture = blockingCapture();
  if (!capture) return VGREResult::SUCCESS;
  capture->error = VGREResult::ERR_CAPTURE_IMPLICIT;
  return capture->error;
}

static void joinFrontier(RuntimeEngine::CaptureFrontier &to, const RuntimeEngine::CaptureFrontier &from) {
  to.edges.resize(to.nodes.size());
  for (size_t i = 0; i < from.nodes.size(); ++i) {
    const GraphEdgeData edge = i < from.edges.size() ? from.edges[i] : GraphEdgeData{};
    bool there = false;
    for (size_t j = 0; j < to.nodes.size() && !there; ++j) there = to.nodes[j] == from.nodes[i] && to.edges[j] == edge;
    if (there) continue;
    to.nodes.push_back(from.nodes[i]);
    to.edges.push_back(edge);
  }
}

VGREResult RuntimeEngine::streamBeginCapture(StreamId stream, CaptureMode mode, GraphId graph, CaptureFrontier after) {
  stream = resolveStream(stream);
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  if (!initialized_) return VGREResult::ERR_NOT_INITIALIZED;
  // Not the legacy stream; and no stream that captures already.
  if (stream == 0 || captures_.count(stream) || mode < CaptureMode::Global || mode > CaptureMode::Relaxed)
    return VGREResult::ERR_INVALID_VALUE;
  auto capture = std::make_shared<StreamCapture>();
  if (graph) {
    for (uint64_t node : after.nodes)
      if (!graphManager_->runsAfter(graph, node, node)) return VGREResult::ERR_INVALID_VALUE;   // not its node
    if (!graphManager_->graphExists(graph)) return VGREResult::ERR_INVALID_VALUE;
  } else {
    if (!after.nodes.empty()) return VGREResult::ERR_INVALID_VALUE;
    if (auto r = graphManager_->createGraph(graph); r != VGREResult::SUCCESS) return r;
    capture->ownsGraph = true;
  }
  capture->id = nextCaptureId_++;
  capture->graph = graph;
  capture->origin = stream;
  capture->thread = std::this_thread::get_id();
  capture->mode = mode;
  joinFrontier(capture->streams[stream], after);
  captures_[stream] = std::move(capture);
  return VGREResult::SUCCESS;
}

VGREResult RuntimeEngine::streamEndCapture(StreamId stream, GraphId &outGraph) {
  stream = resolveStream(stream);
  outGraph = 0;
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  if (!initialized_) return VGREResult::ERR_NOT_INITIALIZED;
  const auto capture = captureOf(stream);
  if (!capture || capture->origin != stream) return VGREResult::ERR_CAPTURE_UNMATCHED;
  if (capture->mode != CaptureMode::Relaxed && capture->thread != std::this_thread::get_id())
    return VGREResult::ERR_CAPTURE_WRONG_THREAD;
  // Whatever other streams captured has to be something the first one waited for.
  const CaptureFrontier &last = capture->streams.at(stream);
  VGREResult result = capture->error == VGREResult::SUCCESS ? VGREResult::SUCCESS : VGREResult::ERR_CAPTURE_INVALIDATED;
  for (const auto &[other, frontier] : capture->streams)
    for (uint64_t node : frontier.nodes)
      if (result == VGREResult::SUCCESS &&
          std::none_of(last.nodes.begin(), last.nodes.end(),
                       [&](uint64_t end) { return graphManager_->runsAfter(capture->graph, end, node); }))
        result = VGREResult::ERR_CAPTURE_UNJOINED;
  for (const auto &entry : capture->streams) captures_.erase(entry.first);
  if (result == VGREResult::SUCCESS) outGraph = capture->graph;
  else if (capture->ownsGraph) (void)graphManager_->destroyGraph(capture->graph);
  return result;
}

VGREResult RuntimeEngine::streamCaptureInfo(StreamId stream, CaptureInfo &out) const {
  stream = resolveStream(stream);
  out = {};
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  if (!initialized_) return VGREResult::ERR_NOT_INITIALIZED;
  // The legacy stream is unusable while a stream it would wait for is capturing.
  if (stream == 0) return blockingCapture() ? VGREResult::ERR_CAPTURE_IMPLICIT : VGREResult::SUCCESS;
  const auto capture = captureOf(stream);
  if (!capture) return VGREResult::SUCCESS;
  out.status = capture->error == VGREResult::SUCCESS ? CaptureStatus::Active : CaptureStatus::Invalidated;
  out.id = capture->id;
  out.graph = capture->graph;
  out.frontier = capture->streams.at(stream);
  return VGREResult::SUCCESS;
}

bool RuntimeEngine::isStreamCapturing(StreamId stream) const {
  stream = resolveStream(stream);
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  return captures_.count(stream) > 0;
}

VGREResult RuntimeEngine::streamUpdateCaptureDependencies(StreamId stream, const CaptureFrontier &nodes, bool replace) {
  stream = resolveStream(stream);
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  if (!initialized_) return VGREResult::ERR_NOT_INITIALIZED;
  const auto capture = captureOf(stream);
  if (!capture) return VGREResult::ERR_CAPTURE_UNMATCHED;
  if (capture->error != VGREResult::SUCCESS) return VGREResult::ERR_CAPTURE_INVALIDATED;
  for (uint64_t node : nodes.nodes)
    if (!graphManager_->runsAfter(capture->graph, node, node)) return VGREResult::ERR_INVALID_VALUE;   // not its node
  CaptureFrontier &frontier = capture->streams.at(stream);
  if (replace) frontier = {};
  joinFrontier(frontier, nodes);
  return VGREResult::SUCCESS;
}

VGREResult RuntimeEngine::captureNode(StreamId stream, GraphNode node, bool &captured, uint64_t *outNodeId) {
  captured = false;
  stream = resolveStream(stream);
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  if (!initialized_) return VGREResult::ERR_NOT_INITIALIZED;
  const auto capture = captureOf(stream);
  if (!capture) return refuseImplicit(stream);
  captured = true;
  if (capture->error != VGREResult::SUCCESS) return VGREResult::ERR_CAPTURE_INVALIDATED;
  CaptureFrontier &frontier = capture->streams.at(stream);
  node.deps = frontier.nodes;
  node.edges = frontier.edges;
  node.streamId = stream;
  uint64_t id = 0;
  if (auto r = graphManager_->addNode(capture->graph, std::move(node), id); r != VGREResult::SUCCESS) return r;
  frontier.nodes.assign(1, id);
  frontier.edges.assign(1, {});
  if (outNodeId) *outNodeId = id;
  return VGREResult::SUCCESS;
}

std::pair<VGREResult, bool> RuntimeEngine::captureKernel(KernelId id, const dim3 &grid, const dim3 &block, void **args,
                                                         size_t sharedMem, StreamId stream, bool cooperative,
                                                         const dim3 &cluster) {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  if (!captureOf(resolveStream(stream))) return {refuseImplicit(resolveStream(stream)), false};
  GraphNode node;
  if (auto r = makeKernelNode(id, grid, block, args, sharedMem, node); r != VGREResult::SUCCESS) return {r, true};
  node.cooperative = cooperative;
  node.clusterDim = cluster;
  bool captured = false;
  const VGREResult result = captureNode(stream, std::move(node), captured);
  return {result, true};
}

VGREResult RuntimeEngine::refuseCapture(StreamId stream) {
  stream = resolveStream(stream);
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  const auto capture = captureOf(stream);
  if (!capture) return refuseImplicit(stream);
  capture->error = VGREResult::ERR_CAPTURE_UNSUPPORTED;
  return capture->error;
}

VGREResult RuntimeEngine::refuseAnyCapture() {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  for (const auto &entry : captures_) entry.second->error = VGREResult::ERR_CAPTURE_UNSUPPORTED;
  return captures_.empty() ? VGREResult::SUCCESS : VGREResult::ERR_CAPTURE_UNSUPPORTED;
}

static GraphNode eventNode(GraphNodeType type, Event *event) {
  GraphNode node;
  node.type = type;
  node.eventHandle = event;
  return node;
}

VGREResult RuntimeEngine::captureEventRecord(StreamId stream, Event *event, bool external, bool &captured) {
  captured = false;
  stream = resolveStream(stream);
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  if (!initialized_) return VGREResult::ERR_NOT_INITIALIZED;
  if (external && !captureOf(stream)) return VGREResult::ERR_INVALID_VALUE;   // only for captures
  if (external) {
    auto r = captureNode(stream, eventNode(GraphNodeType::EVENT_RECORD, event), captured);
    if (r == VGREResult::SUCCESS) capturedEvents_.erase(event);
    return r;
  }
  const auto capture = captureOf(stream);
  if (!capture) {
    if (auto r = refuseImplicit(stream); r != VGREResult::SUCCESS) return r;
    capturedEvents_.erase(event);
    return VGREResult::SUCCESS;
  }
  captured = true;
  if (capture->error != VGREResult::SUCCESS) return VGREResult::ERR_CAPTURE_INVALIDATED;
  capturedEvents_[event] = {capture, capture->streams.at(stream)};
  return VGREResult::SUCCESS;
}

VGREResult RuntimeEngine::captureEventWait(StreamId stream, Event *event, bool external, bool &captured) {
  captured = false;
  stream = resolveStream(stream);
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  if (!initialized_) return VGREResult::ERR_NOT_INITIALIZED;
  const auto capture = captureOf(stream);
  if (external) {
    if (!capture) return VGREResult::ERR_INVALID_VALUE;
    return captureNode(stream, eventNode(GraphNodeType::EVENT_WAIT, event), captured);
  }
  const auto known = capturedEvents_.find(event);
  if (known == capturedEvents_.end()) {
    if (!capture) return refuseImplicit(stream);
    captured = true;
    if (capture->error != VGREResult::SUCCESS) return VGREResult::ERR_CAPTURE_INVALIDATED;
    if (!event->isRecorded()) return VGREResult::SUCCESS;   // stands for no work
    capture->error = VGREResult::ERR_CAPTURE_ISOLATION;
    return capture->error;
  }
  captured = true;
  const auto recorded = known->second.capture.lock();
  if (!recorded || !captures_.count(recorded->origin) || captures_.at(recorded->origin) != recorded)
    return VGREResult::ERR_CAPTURED_EVENT;   // that capture has ended
  if (recorded->error != VGREResult::SUCCESS) return VGREResult::ERR_CAPTURE_INVALIDATED;
  if (capture && capture != recorded) {
    capture->error = recorded->error = VGREResult::ERR_CAPTURE_MERGE;
    return recorded->error;
  }
  if (stream == 0) {
    recorded->error = VGREResult::ERR_CAPTURE_IMPLICIT;
    return recorded->error;
  }
  captures_[stream] = recorded;
  joinFrontier(recorded->streams[stream], known->second.frontier);
  return VGREResult::SUCCESS;
}

VGREResult RuntimeEngine::refuseCapturedEvent(const Event *event) {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  const auto known = capturedEvents_.find(event);
  if (known == capturedEvents_.end()) return VGREResult::SUCCESS;
  if (const auto capture = known->second.capture.lock()) capture->error = VGREResult::ERR_CAPTURED_EVENT;
  return VGREResult::ERR_CAPTURED_EVENT;
}

void RuntimeEngine::forgetEvent(const Event *event) {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  capturedEvents_.erase(event);
}

} // namespace core
} // namespace vgre
