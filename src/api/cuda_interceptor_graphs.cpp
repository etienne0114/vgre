#include "vgre/api/cuda_interceptor.h"
#include "vgre/api/library_call.h"
#include "vgre/api/vgre_c_api.h"
#include "vgre/common/logger.h"
#include "vgre/common/platform.h"
#include "vgre/core/memory_manager.h"
#include "vgre/core/runtime_engine.h"
#include "vgre/core/texture_manager.h"
#include "vgre/core/virtual_gpu_device.h"

#include "vgre/core/scheduler.h"

#include <algorithm>
#include <climits>
#include <cstring>
#include <vector>

namespace vgre {
namespace api {

// ── Module Management (Driver API style) ───────────────────────────────────
cudaError_t CUDAInterceptor::moduleLoad(CUmodule *module, const char *fname) {
  if (!initialized_ || !core::RuntimeEngine::instance().isInitialized()) {
    auto err = init();
    if (err != cudaSuccess)
      return err;
  }
  if (!module || !fname)
    return cudaErrorInvalidValue;

  auto r = core::RuntimeEngine::instance().loadModule(fname, *module);
  cudaError_t err = convertResult(r);
  return err;
}

cudaError_t CUDAInterceptor::moduleGetFunction(CUfunction *hfunc, CUmodule hmod,
                                               const char *name) {
  if (!initialized_ || !core::RuntimeEngine::instance().isInitialized()) {
    auto err = init();
    if (err != cudaSuccess)
      return err;
  }
  if (!hfunc || !hmod || !name)
    return cudaErrorInvalidValue;

  auto r =
      core::RuntimeEngine::instance().getKernelFromModule(hmod, name, *hfunc);
  cudaError_t err = convertResult(r);
  return err;
}

cudaError_t CUDAInterceptor::moduleUnload(CUmodule hmod) {
  if (!initialized_ || !core::RuntimeEngine::instance().isInitialized()) {
    auto err = init();
    if (err != cudaSuccess)
      return err;
  }
  auto r = core::RuntimeEngine::instance().unloadModule(hmod);
  cudaError_t err = convertResult(r);
  return err;
}

// ── Graphs ──────────────────────────────────────────────────────────────────

static core::GraphManager &graphs() { return *core::RuntimeEngine::instance().graphs(); }

cudaError_t CUDAInterceptor::graphCreate(cudaGraph_t *graph, unsigned int flags) {
  if (auto err = ensureInitialized()) return err;
  if (!graph || flags) return cudaErrorInvalidValue;
  return convertResult(graphs().createGraph(*graph));
}

cudaError_t CUDAInterceptor::graphClone(cudaGraph_t *pGraphClone, cudaGraph_t originalGraph) {
  if (auto err = ensureInitialized()) return err;
  if (!pGraphClone) return cudaErrorInvalidValue;
  return convertResult(graphs().cloneGraph(originalGraph, *pGraphClone));
}

cudaError_t CUDAInterceptor::graphDestroy(cudaGraph_t graph) {
  if (auto err = ensureInitialized()) return err;
  return convertResult(graphs().destroyGraph(graph));
}

cudaError_t CUDAInterceptor::graphDebugDotPrint(cudaGraph_t graph, const char *path, unsigned int flags) {
  if (auto err = ensureInitialized()) return err;
  return path ? convertResult(graphs().debugDotPrint(graph, path, flags)) : cudaErrorInvalidValue;
}

cudaError_t CUDAInterceptor::graphInstantiate(cudaGraphExec_t *exec, cudaGraph_t graph, unsigned long long flags,
                                              core::GraphInstantiateInfo *info) {
  if (info) *info = {core::GraphInstantiateResult::Error, 0};
  if (auto err = ensureInitialized()) return err;
  if (!exec) return cudaErrorInvalidValue;
  return convertResult(graphs().instantiate(graph, *exec, flags, info));
}

cudaError_t CUDAInterceptor::graphExecUpdate(cudaGraphExec_t exec, cudaGraph_t graph, core::GraphUpdateInfo *info) {
  core::GraphUpdateInfo why;
  why.result = core::GraphUpdateResult::Error;
  if (info) *info = why;
  if (auto err = ensureInitialized()) return err;
  const auto r = graphs().updateExec(exec, graph, why);
  if (info) *info = why;
  if (r == VGREResult::SUCCESS || why.result == core::GraphUpdateResult::Error) return convertResult(r);
  return cudaErrorGraphExecUpdateFailure;
}

cudaError_t CUDAInterceptor::graphExecGetFlags(cudaGraphExec_t exec, unsigned long long *flags) {
  if (auto err = ensureInitialized()) return err;
  uint64_t value = 0;
  if (!flags) return cudaErrorInvalidValue;
  if (auto err = convertResult(graphs().getExecFlags(exec, value))) return err;
  *flags = value;
  return cudaSuccess;
}

// An executable graph is ready for its launch once it exists.
cudaError_t CUDAInterceptor::graphUpload(cudaGraphExec_t exec, cudaStream_t stream) {
  unsigned long long flags = 0;
  if (auto err = graphExecGetFlags(exec, &flags)) return err;
  return convertResult(core::RuntimeEngine::instance().refuseCapture(stream));
}

cudaError_t CUDAInterceptor::graphLaunch(cudaGraphExec_t exec, cudaStream_t stream) {
  if (auto err = ensureInitialized()) return err;
  auto &engine = core::RuntimeEngine::instance();
  return convertResult(engine.graphLaunch(exec, stream));
}

cudaError_t CUDAInterceptor::graphExecDestroy(cudaGraphExec_t exec) {
  if (auto err = ensureInitialized()) return err;
  return convertResult(graphs().destroyGraphExec(exec));
}

// ── Nodes ───────────────────────────────────────────────────────────────────

cudaError_t CUDAInterceptor::graphAddNode(cudaGraphNode_t *pNode, cudaGraph_t graph, const cudaGraphNode_t *deps,
                                          const GraphEdge *edges, size_t numDeps, GraphNode node, bool moveBody) {
  if (auto err = ensureInitialized()) return err;
  if (!pNode || (numDeps && !deps)) return cudaErrorInvalidValue;
  node.deps.assign(deps, deps + numDeps);
  if (edges) node.edges.assign(edges, edges + numDeps);
  return convertResult(graphs().addNode(graph, std::move(node), *pNode, moveBody));
}

cudaError_t CUDAInterceptor::graphDestroyNode(cudaGraphNode_t node) {
  if (auto err = ensureInitialized()) return err;
  return convertResult(graphs().removeNode(node));
}

cudaError_t CUDAInterceptor::graphNode(cudaGraphNode_t node, GraphNode &out) {
  if (auto err = ensureInitialized()) return err;
  return convertResult(graphs().getNode(node, out));
}

cudaError_t CUDAInterceptor::graphNode(cudaGraphNode_t node, GraphNodeType type, GraphNode &out) {
  if (auto err = graphNode(node, out)) return err;
  return out.type == type ? cudaSuccess : cudaErrorInvalidValue;
}

cudaError_t CUDAInterceptor::graphSetNode(cudaGraphNode_t node, const GraphNode &params) {
  if (auto err = ensureInitialized()) return err;
  return convertResult(graphs().setNode(node, params));
}

cudaError_t CUDAInterceptor::graphExecSetNode(cudaGraphExec_t exec, cudaGraphNode_t node, const GraphNode &params) {
  if (auto err = ensureInitialized()) return err;
  return convertResult(graphs().execSetNode(exec, node, params));
}

cudaError_t CUDAInterceptor::graphNodeSetEnabled(cudaGraphExec_t exec, cudaGraphNode_t node, unsigned int enabled) {
  if (auto err = ensureInitialized()) return err;
  return convertResult(graphs().nodeSetEnabled(exec, node, enabled != 0));
}

cudaError_t CUDAInterceptor::graphNodeGetEnabled(cudaGraphExec_t exec, cudaGraphNode_t node, unsigned int *enabled) {
  if (auto err = ensureInitialized()) return err;
  bool is = true;
  if (!enabled) return cudaErrorInvalidValue;
  if (auto err = convertResult(graphs().nodeGetEnabled(exec, node, is))) return err;
  *enabled = is ? 1 : 0;
  return cudaSuccess;
}

// ── Lists ───────────────────────────────────────────────────────────────────

template <typename T>
static void give(const std::vector<T> &all, T *out, size_t room) {
  for (size_t i = 0; out && i < room; ++i) out[i] = i < all.size() ? all[i] : T{};
}

static cudaError_t giveNodes(const std::vector<uint64_t> &all, const std::vector<core::GraphEdgeData> &edges,
                             uint64_t *nodes, core::GraphEdgeData *edgesOut, size_t *count) {
  if (!nodes) {
    if (edgesOut) return cudaErrorInvalidValue;
    *count = all.size();
    return cudaSuccess;
  }
  const size_t room = *count, given = std::min(room, all.size());
  for (size_t i = 0; i < given && !edgesOut; ++i)
    if (i < edges.size() && !edges[i].plain()) return cudaErrorLossyQuery;
  give(all, nodes, room);
  give(edges, edgesOut, room);
  *count = given;
  return cudaSuccess;
}

cudaError_t CUDAInterceptor::graphGetNodes(cudaGraph_t graph, cudaGraphNode_t *nodes, size_t *count, bool rootsOnly) {
  if (auto err = ensureInitialized()) return err;
  std::vector<GraphNode> all;
  if (!count) return cudaErrorInvalidValue;
  if (auto err = convertResult(graphs().getGraphNodes(graph, all))) return err;
  std::vector<uint64_t> ids;
  for (const auto &node : all)
    if (!rootsOnly || node.deps.empty()) ids.push_back(node.nodeId);
  return giveNodes(ids, {}, nodes, nullptr, count);
}

cudaError_t CUDAInterceptor::graphGetEdges(cudaGraph_t graph, cudaGraphNode_t *from, cudaGraphNode_t *to, GraphEdge *edges,
                                           size_t *count) {
  if (auto err = ensureInitialized()) return err;
  std::vector<GraphNode> all;
  if (!count || !from != !to) return cudaErrorInvalidValue;
  if (auto err = convertResult(graphs().getGraphNodes(graph, all))) return err;
  std::vector<uint64_t> starts, ends;
  std::vector<GraphEdge> data;
  for (const auto &node : all)
    for (size_t i = 0; i < node.deps.size(); ++i) {
      starts.push_back(node.deps[i]);
      ends.push_back(node.nodeId);
      data.push_back(node.edge(i));
    }
  const size_t room = *count;
  if (auto err = giveNodes(starts, data, from, edges, count)) return err;
  give(ends, to, room);
  return cudaSuccess;
}

cudaError_t CUDAInterceptor::graphNodeGetDependencies(cudaGraphNode_t node, cudaGraphNode_t *nodes, GraphEdge *edges,
                                                      size_t *count) {
  GraphNode of;
  if (!count) return cudaErrorInvalidValue;
  if (auto err = graphNode(node, of)) return err;
  of.edges.resize(of.deps.size());
  return giveNodes(of.deps, of.edges, nodes, edges, count);
}

cudaError_t CUDAInterceptor::graphNodeGetDependentNodes(cudaGraphNode_t node, cudaGraphNode_t *nodes, GraphEdge *edges,
                                                        size_t *count) {
  if (auto err = ensureInitialized()) return err;
  std::vector<uint64_t> after;
  std::vector<GraphEdge> data;
  if (!count) return cudaErrorInvalidValue;
  if (auto err = convertResult(graphs().getDependents(node, after, data))) return err;
  return giveNodes(after, data, nodes, edges, count);
}

cudaError_t CUDAInterceptor::graphNodeFindInClone(cudaGraphNode_t *pNode, cudaGraphNode_t original, cudaGraph_t clone) {
  if (auto err = ensureInitialized()) return err;
  return pNode ? convertResult(graphs().findNodeInClone(original, clone, *pNode)) : cudaErrorInvalidValue;
}

cudaError_t CUDAInterceptor::graphAddDependencies(cudaGraph_t graph, const cudaGraphNode_t *from, const cudaGraphNode_t *to,
                                                  const GraphEdge *edges, size_t count) {
  if (auto err = ensureInitialized()) return err;
  if (count && (!from || !to)) return cudaErrorInvalidValue;
  return convertResult(graphs().addDependencies(graph, from, to, edges, count));
}

cudaError_t CUDAInterceptor::graphRemoveDependencies(cudaGraph_t graph, const cudaGraphNode_t *from,
                                                     const cudaGraphNode_t *to, const GraphEdge *edges, size_t count) {
  if (auto err = ensureInitialized()) return err;
  if (count && (!from || !to)) return cudaErrorInvalidValue;
  return convertResult(graphs().removeDependencies(graph, from, to, edges, count));
}

// ── Kernel nodes ────────────────────────────────────────────────────────────

cudaError_t CUDAInterceptor::kernelArguments(KernelId kernel, void **&params, void **extra, std::vector<void *> &storage) {
  if (!extra) return cudaSuccess;
  if (params) return cudaErrorInvalidValue;
  uint8_t *buffer = nullptr;
  size_t size = 0, need = 0;
  for (; *extra; extra += 2) {
    if (*extra == reinterpret_cast<void *>(1)) buffer = static_cast<uint8_t *>(extra[1]);            // CU_LAUNCH_PARAM_BUFFER_POINTER
    else if (*extra == reinterpret_cast<void *>(2)) size = *static_cast<const size_t *>(extra[1]);   // CU_LAUNCH_PARAM_BUFFER_SIZE
    else return cudaErrorInvalidValue;
  }
  std::vector<size_t> offsets;   // of the kernel's `.param` space
  if (!core::RuntimeEngine::instance().kernelParameterOffsets(kernel, offsets, need)) return cudaErrorInvalidResourceHandle;
  if (need > size || (need && !buffer)) return cudaErrorInvalidValue;
  storage.clear();
  for (size_t at : offsets) storage.push_back(buffer + at);
  params = storage.data();
  return cudaSuccess;
}

cudaError_t CUDAInterceptor::kernelNode(KernelId kernel, const vgre::dim3 &grid, const vgre::dim3 &block, size_t sharedMem,
                                        void **params, void **extra, GraphNode &out) {
  if (auto err = ensureInitialized()) return err;
  std::vector<void *> storage;
  if (auto err = kernelArguments(kernel, params, extra, storage)) return err;
  return convertResult(core::RuntimeEngine::instance().makeKernelNode(kernel, grid, block, params, sharedMem, out));
}

namespace {
struct NodeArguments {
  std::vector<std::vector<uint8_t>> values;
  std::vector<void *> at;
};
struct NodeAllocation {
  CUDAInterceptor::GraphAllocation params;
  std::vector<cudaMemAccessDesc> access;
};
struct NodeSemaphores {
  std::vector<uint64_t> semaphores;
  std::vector<CUDAInterceptor::ExternalSemaphoreParams> params;
};
template <typename T>
std::shared_ptr<T> heldBy(const core::GraphNode &node) {
  const auto *held = std::any_cast<std::shared_ptr<T>>(&node.params);
  return held ? *held : nullptr;
}
} // namespace

cudaError_t CUDAInterceptor::kernelNodeArguments(cudaGraphNode_t id, void **&params) {
  GraphNode node;
  if (auto err = graphNode(id, GraphNodeType::KERNEL, node)) return err;
  auto held = heldBy<NodeArguments>(node);
  if (!held) {
    held = std::make_shared<NodeArguments>();
    held->values = node.capturedArgs;
    for (auto &value : held->values) held->at.push_back(value.data());
    node.params = held;
    if (auto err = graphSetNode(id, node)) return err;
  }
  params = held->at.data();
  return cudaSuccess;
}

// The attributes a node can have; the others describe one launch.
static bool nodeAttribute(int id) { return (id >= 1 && id <= 5) || (id >= 8 && id <= 11) || id == 14 || id == 16; }

cudaError_t CUDAInterceptor::kernelNodeAttribute(cudaGraphNode_t id, int attribute, const void *value, void *out) {
  if (!nodeAttribute(attribute)) return attribute == 13 ? cudaErrorNotSupported : cudaErrorInvalidValue;   // 13: kernels that update nodes
  GraphNode node;
  if (!value && !out) return cudaErrorInvalidValue;
  if (auto err = graphNode(id, GraphNodeType::KERNEL, node)) return err;
  if (value) {
    std::array<uint8_t, 64> bytes{};
    std::memcpy(bytes.data(), value, bytes.size());
    return convertResult(graphs().setAttribute(id, attribute, bytes));
  }
  const auto known = node.attributes.find(attribute);
  if (known != node.attributes.end()) {
    std::memcpy(out, known->second.data(), known->second.size());
    return cudaSuccess;
  }
  std::memset(out, 0, 64);
  if (attribute == 2) *static_cast<int *>(out) = node.cooperative;
  if (attribute == 4 && node.clusterDim.total() > 1) std::memcpy(out, &node.clusterDim, 3 * sizeof(unsigned int));
  return cudaSuccess;
}

cudaError_t CUDAInterceptor::kernelNodeCopyAttributes(cudaGraphNode_t dst, cudaGraphNode_t src) {
  if (auto err = ensureInitialized()) return err;
  return convertResult(graphs().copyAttributes(dst, src));
}

// ── Copies and fills ────────────────────────────────────────────────────────

cudaError_t CUDAInterceptor::copyNode(const cudaMemcpy3DParms *params, GraphNode &out) {
  if (auto err = ensureInitialized()) return err;
  if (!params) return cudaErrorInvalidValue;
  core::PitchedCopy c;
  if (auto err = resolveCopy(params, c)) return err;
  if (c.bytes() == 0) return cudaErrorInvalidValue;
  out.type = GraphNodeType::MEMCPY;
  out.pitched.copy = std::make_shared<core::PitchedCopy>(c);
  out.pitched.params = *params;
  out.dst = c.dst;
  out.src = const_cast<uint8_t *>(c.src);
  out.count = c.bytes();
  return cudaSuccess;
}

cudaError_t CUDAInterceptor::copyNode(void *dst, const void *src, size_t count, cudaMemcpyKind_t kind, GraphNode &out) {
  if (auto err = ensureInitialized()) return err;
  if (!dst || !src || count == 0) return cudaErrorInvalidValue;
  if (kind < cudaMemcpyHostToHost || kind > cudaMemcpyDefault) return cudaErrorInvalidMemcpyDirection;
  PinnedMemory pinned;
  // the engine's own copies are between a host and a device
  if (kind == cudaMemcpyHostToHost || kind == cudaMemcpyDefault || pinnedMemory(dst, pinned) || pinnedMemory(src, pinned)) {
    cudaMemcpy3DParms p{};
    p.srcPtr = {const_cast<void *>(src), count, count, 1};
    p.dstPtr = {dst, count, count, 1};
    p.extent = {count, 1, 1};
    p.kind = kind;
    return copyNode(&p, out);
  }
  out.type = GraphNodeType::MEMCPY;
  out.dst = dst;
  out.src = const_cast<void *>(src);
  out.count = count;
  out.kind = kind == cudaMemcpyHostToDevice   ? VGRE_MEMCPY_HOST_TO_DEVICE
             : kind == cudaMemcpyDeviceToHost ? VGRE_MEMCPY_DEVICE_TO_HOST
                                              : VGRE_MEMCPY_DEVICE_TO_DEVICE;
  return cudaSuccess;
}

cudaMemcpy3DParms CUDAInterceptor::copyNodeParams(const GraphNode &node) {
  if (const auto *given = std::any_cast<cudaMemcpy3DParms>(&node.pitched.params)) return *given;
  cudaMemcpy3DParms p{};
  if (const auto &c = node.pitched.copy) {   // captured from a call that took no such description
    p.srcPtr = {const_cast<uint8_t *>(c->src), c->srcPitch, c->width, c->srcPitch ? c->srcSlice / c->srcPitch : c->height};
    p.dstPtr = {c->dst, c->dstPitch, c->width, c->dstPitch ? c->dstSlice / c->dstPitch : c->height};
    p.extent = {c->width, c->height, c->depth};
    p.kind = cudaMemcpyDefault;
    return p;
  }
  p.srcPtr = {node.src, node.count, node.count, 1};
  p.dstPtr = {node.dst, node.count, node.count, 1};
  p.extent = {node.count, 1, 1};
  p.kind = node.kind == VGRE_MEMCPY_HOST_TO_DEVICE   ? cudaMemcpyHostToDevice
           : node.kind == VGRE_MEMCPY_DEVICE_TO_HOST ? cudaMemcpyDeviceToHost
                                                     : cudaMemcpyDeviceToDevice;
  return p;
}

cudaError_t CUDAInterceptor::memsetNode(void *dst, size_t pitch, unsigned int value, unsigned int elementSize, size_t width,
                                        size_t height, GraphNode &out) {
  out.type = GraphNodeType::MEMSET;
  out.dst = dst;
  out.memsetValue = value;
  out.memsetElement = elementSize;
  out.memsetPitch = pitch;
  out.memsetWidth = width;
  out.memsetHeight = height;
  out.memsetDepth = 1;
  return convertResult(core::GraphManager::validateNode(out));
}

cudaError_t CUDAInterceptor::hostNode(void (*fn)(void *), void *userData, GraphNode &out) {
  out.type = GraphNodeType::HOST;
  out.hostFn = fn;
  out.hostUserData = userData;
  return fn ? cudaSuccess : cudaErrorInvalidValue;
}

cudaError_t CUDAInterceptor::eventNode(GraphNodeType type, cudaEvent_t event, GraphNode &out) {
  out.type = type;
  out.eventHandle = event;
  return event ? cudaSuccess : cudaErrorInvalidValue;
}

cudaError_t CUDAInterceptor::childNode(cudaGraph_t child, GraphNode &out) {
  if (auto err = ensureInitialized()) return err;
  out.type = GraphNodeType::CHILD;
  out.bodies.assign(1, graphs().getGraph(child));
  return out.bodies[0] ? cudaSuccess : cudaErrorInvalidValue;
}

// ── Memory of graphs ────────────────────────────────────────────────────────

cudaError_t CUDAInterceptor::allocationNode(GraphAllocation *params, GraphNode &out) {
  constexpr int kPinned = 1, kDevice = 1;
  if (auto err = ensureInitialized()) return err;
  auto &engine = core::RuntimeEngine::instance();
  if (!params || params->bytesize == 0 || (params->accessDescCount && !params->accessDescs)) return cudaErrorInvalidValue;
  if (params->poolProps.allocType != kPinned || params->poolProps.handleTypes || params->poolProps.location.type != kDevice)
    return cudaErrorInvalidValue;
  auto held = std::make_shared<NodeAllocation>();
  held->access.assign(params->accessDescs, params->accessDescs + params->accessDescCount);
  for (const auto &access : held->access) {
    if (access.location.type != kDevice) return cudaErrorInvalidValue;
    if (access.location.id < 0 || access.location.id >= engine.getDeviceCount()) return cudaErrorInvalidDevice;
  }
  if (auto err = convertResult(engine.makeMemoryNode(params->bytesize, params->poolProps.location.id, out))) return err;
  params->dptr = out.memory->block.get();
  held->params = *params;
  held->params.accessDescs = held->access.empty() ? nullptr : held->access.data();
  out.params = std::move(held);
  return cudaSuccess;
}

cudaError_t CUDAInterceptor::graphAddAllocation(cudaGraphNode_t *pNode, cudaGraph_t graph, const cudaGraphNode_t *deps,
                                                const GraphEdge *edges, size_t numDeps, GraphAllocation *params) {
  GraphNode node;
  if (auto err = allocationNode(params, node)) return err;
  const auto err = graphAddNode(pNode, graph, deps, edges, numDeps, std::move(node));
  if (err) params->dptr = nullptr;
  return err;
}

cudaError_t CUDAInterceptor::graphAllocation(cudaGraphNode_t id, GraphAllocation *out) {
  GraphNode node;
  if (!out) return cudaErrorInvalidValue;
  if (auto err = graphNode(id, GraphNodeType::MEMALLOC, node)) return err;
  const auto held = heldBy<NodeAllocation>(node);
  if (!held) return cudaErrorInvalidValue;
  *out = held->params;
  return cudaSuccess;
}

cudaError_t CUDAInterceptor::graphAddFree(cudaGraphNode_t *pNode, cudaGraph_t graph, const cudaGraphNode_t *deps,
                                          const GraphEdge *edges, size_t numDeps, void *ptr) {
  GraphNode node;
  node.type = GraphNodeType::MEMFREE;
  node.dst = ptr;
  return graphAddNode(pNode, graph, deps, edges, numDeps, std::move(node));
}

cudaError_t CUDAInterceptor::graphMemAttribute(int device, int attribute, void *value, bool set) {
  if (auto err = ensureInitialized()) return err;
  if (device < 0 || device >= core::RuntimeEngine::instance().getDeviceCount()) return cudaErrorInvalidDevice;
  if (!value || attribute < core::kGraphMemUsed || attribute > core::kGraphMemReservedHigh) return cudaErrorInvalidValue;
  const auto which = static_cast<core::GraphMemoryAttribute>(attribute);
  auto *bytes = static_cast<unsigned long long *>(value);
  if (!set) {
    *bytes = graphs().memoryAttribute(device, which);
    return cudaSuccess;
  }
  if (*bytes || which == core::kGraphMemUsed || which == core::kGraphMemReserved) return cudaErrorInvalidValue;
  graphs().resetMemoryHigh(device, which);
  return cudaSuccess;
}

cudaError_t CUDAInterceptor::graphMemTrim(int device) {
  if (auto err = ensureInitialized()) return err;
  if (device < 0 || device >= core::RuntimeEngine::instance().getDeviceCount()) return cudaErrorInvalidDevice;
  graphs().trimMemory(device);
  return cudaSuccess;
}

// ── Conditional nodes ───────────────────────────────────────────────────────

cudaError_t CUDAInterceptor::graphConditionalHandle(uint64_t *handle, cudaGraph_t graph, unsigned int defaultValue,
                                                    unsigned int flags) {
  if (auto err = ensureInitialized()) return err;
  if (!handle || flags > 1) return cudaErrorInvalidValue;   // 1: the default is assigned at every launch
  return convertResult(core::RuntimeEngine::instance().makeCondition(graph, defaultValue, flags == 1, *handle));
}

cudaError_t CUDAInterceptor::graphAddConditional(cudaGraphNode_t *pNode, cudaGraph_t graph, const cudaGraphNode_t *deps,
                                                 const GraphEdge *edges, size_t numDeps, uint64_t handle, int type,
                                                 unsigned int size, cudaGraph_t **bodies) {
  if (auto err = ensureInitialized()) return err;
  GraphNode node;
  node.type = GraphNodeType::CONDITIONAL;
  node.condition = graphs().findCondition(handle);
  if (!bodies || !node.condition || type < 0 || type > 2 || size > 65536) return cudaErrorInvalidValue;
  node.condType = static_cast<core::GraphCondType>(type);
  node.bodies.resize(size);
  auto ids = std::make_shared<std::vector<cudaGraph_t>>(size);
  node.params = ids;
  if (auto err = graphAddNode(pNode, graph, deps, edges, numDeps, std::move(node))) return err;
  if (auto err = graphNode(*pNode, node)) return err;
  for (size_t i = 0; i < size; ++i) (*ids)[i] = node.bodies[i]->id;
  *bodies = ids->data();
  return cudaSuccess;
}

// ── User objects ────────────────────────────────────────────────────────────

cudaError_t CUDAInterceptor::userObjectCreate(uint64_t *object, void *ptr, void (*destroy)(void *), unsigned int count,
                                              unsigned int flags) {
  if (auto err = ensureInitialized()) return err;
  if (!object || flags != 1) return cudaErrorInvalidValue;   // cudaUserObjectNoDestructorSync, which is required
  const uint64_t made = graphs().createUserObject(ptr, destroy, count);
  if (made) *object = made;
  return made ? cudaSuccess : cudaErrorInvalidValue;
}

cudaError_t CUDAInterceptor::userObjectRetain(uint64_t object, unsigned int count) {
  if (auto err = ensureInitialized()) return err;
  return convertResult(graphs().retainUserObject(object, count));
}

cudaError_t CUDAInterceptor::userObjectRelease(uint64_t object, unsigned int count) {
  if (auto err = ensureInitialized()) return err;
  return convertResult(graphs().releaseUserObject(object, count));
}

cudaError_t CUDAInterceptor::graphRetainUserObject(cudaGraph_t graph, uint64_t object, unsigned int count,
                                                   unsigned int flags) {
  if (auto err = ensureInitialized()) return err;
  if (flags > 1) return cudaErrorInvalidValue;   // 1: cudaGraphUserObjectMove
  return convertResult(graphs().graphRetainUserObject(graph, object, count, flags == 1));
}

cudaError_t CUDAInterceptor::graphReleaseUserObject(cudaGraph_t graph, uint64_t object, unsigned int count) {
  if (auto err = ensureInitialized()) return err;
  return convertResult(graphs().graphReleaseUserObject(graph, object, count));
}

// ── Stream capture ──────────────────────────────────────────────────────────

using CaptureMode = core::RuntimeEngine::CaptureMode;
using CaptureFrontier = core::RuntimeEngine::CaptureFrontier;

static CaptureFrontier frontierOf(const uint64_t *deps, const core::GraphEdgeData *edges, size_t count) {
  CaptureFrontier frontier;
  frontier.nodes.assign(deps, deps + count);
  if (edges) frontier.edges.assign(edges, edges + count);
  return frontier;
}

cudaError_t CUDAInterceptor::streamBeginCapture(cudaStream_t stream, int mode) {
  if (auto err = ensureInitialized()) return err;
  return convertResult(core::RuntimeEngine::instance().streamBeginCapture(stream, static_cast<CaptureMode>(mode)));
}

cudaError_t CUDAInterceptor::streamBeginCaptureToGraph(cudaStream_t stream, cudaGraph_t graph, const cudaGraphNode_t *deps,
                                                       const GraphEdge *edges, size_t numDeps, int mode) {
  if (auto err = ensureInitialized()) return err;
  if (!graph || (numDeps && !deps)) return cudaErrorInvalidValue;
  return convertResult(core::RuntimeEngine::instance().streamBeginCapture(stream, static_cast<CaptureMode>(mode), graph,
                                                                          frontierOf(deps, edges, numDeps)));
}

cudaError_t CUDAInterceptor::streamEndCapture(cudaStream_t stream, cudaGraph_t *graph) {
  if (auto err = ensureInitialized()) return err;
  return graph ? convertResult(core::RuntimeEngine::instance().streamEndCapture(stream, *graph)) : cudaErrorInvalidValue;
}

cudaError_t CUDAInterceptor::streamCaptureInfo(cudaStream_t stream, int *status, unsigned long long *id, cudaGraph_t *graph,
                                               const cudaGraphNode_t **deps, const GraphEdge **edges, size_t *numDeps) {
  if (auto err = ensureInitialized()) return err;
  if (!status) return cudaErrorInvalidValue;
  thread_local core::RuntimeEngine::CaptureInfo info;
  if (auto err = convertResult(core::RuntimeEngine::instance().streamCaptureInfo(stream, info))) return err;
  auto &frontier = info.frontier;
  frontier.edges.resize(frontier.nodes.size());
  if (deps && !edges && std::any_of(frontier.edges.begin(), frontier.edges.end(), [](const GraphEdge &e) { return !e.plain(); }))
    return cudaErrorLossyQuery;
  *status = static_cast<int>(info.status);
  if (id) *id = info.id;
  if (graph) *graph = info.graph;
  if (deps) *deps = frontier.nodes.data();
  if (edges) *edges = frontier.edges.data();
  if (numDeps) *numDeps = frontier.nodes.size();
  return cudaSuccess;
}

cudaError_t CUDAInterceptor::streamUpdateCaptureDependencies(cudaStream_t stream, const cudaGraphNode_t *deps,
                                                             const GraphEdge *edges, size_t numDeps, unsigned int flags) {
  if (auto err = ensureInitialized()) return err;
  if (flags > 1 || (numDeps && !deps)) return cudaErrorInvalidValue;   // 0: add, 1: replace
  return convertResult(core::RuntimeEngine::instance().streamUpdateCaptureDependencies(stream, frontierOf(deps, edges, numDeps),
                                                                                       flags == 1));
}

// The mode decides in CUDA which calls a thread may make while streams are capturing. Those it
// guards against (cudaMalloc, for one) do no harm here, and are never refused.
cudaError_t CUDAInterceptor::exchangeCaptureMode(int *mode) {
  thread_local int current = 0;
  if (!mode || *mode < 0 || *mode > 2) return cudaErrorInvalidValue;
  std::swap(current, *mode);
  return cudaSuccess;
}

cudaError_t CUDAInterceptor::captureOrRun(cudaStream_t stream, GraphNode node, std::function<void()> work) {
  if (auto err = ensureInitialized()) return err;
  auto &engine = core::RuntimeEngine::instance();
  bool captured = false;
  const auto r = engine.captureNode(stream, std::move(node), captured);
  if (captured || r != VGREResult::SUCCESS) return convertResult(r);
  int priority = 0;
  (void)engine.getDevice().getStreamPriority(stream, priority);
  (void)engine.getScheduler().submitStreamTask(stream, std::move(work), priority);
  return cudaSuccess;
}

// ── Library calls ───────────────────────────────────────────────────────────

static StreamId streamId(const void *stream) { return static_cast<StreamId>(reinterpret_cast<uintptr_t>(stream)); }

LibraryTurn libraryTurn(const void *stream) {
  // A node of a graph calls the library on a worker thread, as a stream callback can.
  if (core::Scheduler::onWorkerThread()) return LibraryTurn::Run;
  auto &engine = core::RuntimeEngine::instance();
  if (!engine.isInitialized()) return LibraryTurn::Run;
  if (engine.isStreamCapturing(streamId(stream))) return LibraryTurn::Record;
  if (engine.refuseCapture(streamId(stream)) != VGREResult::SUCCESS) return LibraryTurn::Refused;   // the legacy stream, during a capture
  engine.getScheduler().waitTurn(streamId(stream));
  return LibraryTurn::Run;
}

bool libraryTurnOnly(const void *stream) {
  const auto turn = libraryTurn(stream);
  return turn == LibraryTurn::Run || (turn == LibraryTurn::Record && refuseLibraryCall(stream, "a library call"));
}

bool refuseLibraryCall(const void *stream, const char *name) {
  VGRE_LOG_ERROR("CUDAInterceptor", std::string(name) + " cannot be captured: it returns results to the program");
  (void)core::RuntimeEngine::instance().refuseCapture(streamId(stream));
  return false;
}

bool deviceMemory(const void *p) {
  CUDAInterceptor::PointerInfo info;
  return CUDAInterceptor::instance().pointerInfo(p, info);
}

bool recordLibraryCall(const void *stream, const char *name, std::function<bool()> call) {
  struct Call {
    std::string name;
    std::function<bool()> run;
  };
  auto owner = std::make_shared<Call>(Call{name, std::move(call)});
  core::GraphNode node;
  node.type = core::GraphNodeType::HOST;
  node.hostFn = [](void *p) {
    const auto &c = *static_cast<const Call *>(p);
    if (!c.run()) VGRE_LOG_ERROR("CUDAInterceptor", c.name + " failed in a graph");
  };
  node.hostUserData = owner.get();
  node.hostOwner = owner;
  bool captured = false;
  return core::RuntimeEngine::instance().captureNode(streamId(stream), std::move(node), captured) == VGREResult::SUCCESS && captured;
}

// ── Nodes of external semaphores ────────────────────────────────────────────

cudaError_t CUDAInterceptor::semaphoreNode(GraphNodeType type, const ExternalSemaphoreNodeParams *params, GraphNode &out) {
  if (auto err = ensureInitialized()) return err;
  if (!params || !params->numExtSems || !params->extSemArray || !params->paramsArray) return cudaErrorInvalidValue;
  auto held = std::make_shared<NodeSemaphores>();
  held->semaphores.assign(params->extSemArray, params->extSemArray + params->numExtSems);
  held->params.assign(params->paramsArray, params->paramsArray + params->numExtSems);
  std::function<void()> action;
  if (auto err = semaphoreAction(type, held->semaphores, held->params, action)) return err;
  out.type = type;
  out.action = std::make_shared<const std::function<void()>>(std::move(action));
  out.params = std::move(held);
  return cudaSuccess;
}

cudaError_t CUDAInterceptor::semaphoreNodeParams(cudaGraphNode_t id, GraphNodeType type, ExternalSemaphoreNodeParams *out) {
  GraphNode node;
  if (!out) return cudaErrorInvalidValue;
  if (auto err = graphNode(id, type, node)) return err;
  const auto held = heldBy<NodeSemaphores>(node);
  if (!held) return cudaErrorInvalidValue;
  *out = {held->semaphores.data(), held->params.data(), static_cast<unsigned int>(held->semaphores.size())};
  return cudaSuccess;
}

cudaError_t CUDAInterceptor::externalSemaphoresAsync(GraphNodeType type, const uint64_t *semaphores,
                                                     const ExternalSemaphoreParams *params, unsigned int count,
                                                     cudaStream_t stream) {
  const ExternalSemaphoreNodeParams given{semaphores, params, count};
  GraphNode node;
  if (auto err = semaphoreNode(type, &given, node)) return err;
  const auto action = node.action;
  return captureOrRun(stream, std::move(node), [action] { (*action)(); });
}

} // namespace api
} // namespace vgre
