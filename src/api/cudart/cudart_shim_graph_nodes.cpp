// CUDA runtime API — adding nodes to graphs.

#include "cudart_graph_internal.h"
#include "vgre/api/fatbinary_utils.h"

extern "C" cudaError_t cudaGetSymbolAddress(void **devPtr, const void *symbol);
extern "C" cudaError_t cudaGetSymbolSize(size_t *size, const void *symbol);

cudaError_t vgreKernelNode(const cudaKernelNodeParams *p, GraphNode &out) {
  if (!p || !p->func) return cudaErrorInvalidValue;
  if (auto err = api().ensureInitialized()) return err;
  const std::string name = vgre_lookup_kernel_name(p->func);
  const std::string source = vgre_lookup_kernel_source(p->func);
  if (name.empty() || source.empty()) return cudaErrorInvalidDeviceFunction;
  if (source == vgre::fatbin::kSassOnlyMarker) return cudaErrorNoKernelImageForDevice;
  vgre::KernelId kernel = 0;
  if (auto err = CUDAInterceptor::convertResult(vgre::core::RuntimeEngine::instance().registerKernel(name, source, kernel)))
    return err;
  out.function = reinterpret_cast<uintptr_t>(p->func);
  return api().kernelNode(kernel, {p->gridDim.x, p->gridDim.y, p->gridDim.z}, {p->blockDim.x, p->blockDim.y, p->blockDim.z},
                          p->sharedMemBytes, p->kernelParams, p->extra, out);
}

cudaError_t vgreMemsetNode(const cudaMemsetParams *p, GraphNode &out) {
  return p ? api().memsetNode(p->dst, p->pitch, p->value, p->elementSize, p->width, p->height, out) : cudaErrorInvalidValue;
}

cudaError_t vgreHostNode(const cudaHostNodeParams *p, GraphNode &out) {
  return p ? api().hostNode(p->fn, p->userData, out) : cudaErrorInvalidValue;
}

// `count` bytes of a device variable.
static cudaError_t partOfSymbol(const void *symbol, size_t offset, size_t count, uint8_t *&out) {
  void *at = nullptr;
  size_t size = 0;
  if (auto err = cudaGetSymbolAddress(&at, symbol)) return err;
  if (auto err = cudaGetSymbolSize(&size, symbol)) return err;
  if (offset > size || count > size - offset) return cudaErrorInvalidValue;
  out = static_cast<uint8_t *>(at) + offset;
  return cudaSuccess;
}

cudaError_t vgreCopyToSymbolNode(const void *symbol, const void *src, size_t count, size_t offset, cudaMemcpyKind_t kind,
                                 GraphNode &out) {
  uint8_t *at = nullptr;
  if (auto err = partOfSymbol(symbol, offset, count, at)) return err;
  return api().copyNode(at, src, count, kind, out);
}

cudaError_t vgreCopyFromSymbolNode(void *dst, const void *symbol, size_t count, size_t offset, cudaMemcpyKind_t kind,
                                   GraphNode &out) {
  uint8_t *at = nullptr;
  if (auto err = partOfSymbol(symbol, offset, count, at)) return err;
  return api().copyNode(dst, at, count, kind, out);
}

cudaError_t vgreNodeOf(const cudaGraphNodeParams *p, GraphNode &out) {
  if (!p) return cudaErrorInvalidValue;
  switch (p->type) {
  case cudaGraphNodeTypeKernel: return vgreKernelNode(&p->kernel, out);
  case cudaGraphNodeTypeMemcpy: return p->memcpy.flags ? cudaErrorInvalidValue : api().copyNode(&p->memcpy.copyParams, out);
  case cudaGraphNodeTypeMemset: return vgreMemsetNode(&p->memset, out);
  case cudaGraphNodeTypeHost: return vgreHostNode(&p->host, out);
  case cudaGraphNodeTypeGraph: return api().childNode(p->graph.graph, out);
  case cudaGraphNodeTypeEmpty: return cudaSuccess;
  case cudaGraphNodeTypeWaitEvent: return api().eventNode(GraphNodeType::EVENT_WAIT, p->eventWait.event, out);
  case cudaGraphNodeTypeEventRecord: return api().eventNode(GraphNodeType::EVENT_RECORD, p->eventRecord.event, out);
  case cudaGraphNodeTypeExtSemaphoreSignal: return api().semaphoreNode(GraphNodeType::SEMAPHORE_SIGNAL, &p->extSemSignal, out);
  case cudaGraphNodeTypeExtSemaphoreWait: return api().semaphoreNode(GraphNodeType::SEMAPHORE_WAIT, &p->extSemWait, out);
  case cudaGraphNodeTypeMemFree:
    out.type = GraphNodeType::MEMFREE;
    out.dst = p->free.dptr;
    return cudaSuccess;
  default: return cudaErrorInvalidValue;
  }
}

static cudaError_t add(cudaError_t made, cudaGraphNode_t *pNode, cudaGraph_t graph, const cudaGraphNode_t *deps, size_t n,
                       GraphNode &node) {
  return recordError(made ? made : api().graphAddNode(pNode, graph, deps, nullptr, n, std::move(node)));
}

extern "C" {

VGRE_PUBLIC_API
cudaError_t cudaGraphAddNode(cudaGraphNode_t *pGraphNode, cudaGraph_t graph, const cudaGraphNode_t *deps,
                             const cudaGraphEdgeData *edges, size_t numDeps, cudaGraphNodeParams *params) {
  VGRE_HOST_ACCESS();
  if (!params) return recordError(cudaErrorInvalidValue);
  if (params->type == cudaGraphNodeTypeMemAlloc)
    return recordError(api().graphAddAllocation(pGraphNode, graph, deps, edges, numDeps, &params->alloc));
  if (params->type == cudaGraphNodeTypeConditional) {
    auto &c = params->conditional;
    return recordError(api().graphAddConditional(pGraphNode, graph, deps, edges, numDeps, c.handle, c.type, c.size, &c.phGraph_out));
  }
  GraphNode node;
  if (auto err = vgreNodeOf(params, node)) return recordError(err);
  const bool child = params->type == cudaGraphNodeTypeGraph;
  if (child && (params->graph.ownership < 0 || params->graph.ownership > 1)) return recordError(cudaErrorInvalidValue);
  return recordError(api().graphAddNode(pGraphNode, graph, deps, edges, numDeps, std::move(node), child && params->graph.ownership == 1));
}
VGRE_PUBLIC_API
cudaError_t cudaGraphAddNode_v2(cudaGraphNode_t *pGraphNode, cudaGraph_t graph, const cudaGraphNode_t *deps,
                                const cudaGraphEdgeData *edges, size_t numDeps, cudaGraphNodeParams *params) {
  VGRE_HOST_ACCESS();
  return cudaGraphAddNode(pGraphNode, graph, deps, edges, numDeps, params);
}

VGRE_PUBLIC_API
cudaError_t cudaGraphAddKernelNode(cudaGraphNode_t *pGraphNode, cudaGraph_t graph, const cudaGraphNode_t *deps, size_t numDeps,
                                   const cudaKernelNodeParams *params) {
  VGRE_HOST_ACCESS();
  GraphNode node;
  return add(vgreKernelNode(params, node), pGraphNode, graph, deps, numDeps, node);
}

VGRE_PUBLIC_API
cudaError_t cudaGraphAddMemcpyNode(cudaGraphNode_t *pGraphNode, cudaGraph_t graph, const cudaGraphNode_t *deps, size_t numDeps,
                                   const cudaMemcpy3DParms *params) {
  VGRE_HOST_ACCESS();
  GraphNode node;
  return add(api().copyNode(params, node), pGraphNode, graph, deps, numDeps, node);
}

VGRE_PUBLIC_API
cudaError_t cudaGraphAddMemcpyNode1D(cudaGraphNode_t *pGraphNode, cudaGraph_t graph, const cudaGraphNode_t *deps, size_t numDeps,
                                     void *dst, const void *src, size_t count, cudaMemcpyKind_t kind) {
  VGRE_HOST_ACCESS();
  GraphNode node;
  return add(api().copyNode(dst, src, count, kind, node), pGraphNode, graph, deps, numDeps, node);
}

VGRE_PUBLIC_API
cudaError_t cudaGraphAddMemcpyNodeToSymbol(cudaGraphNode_t *pGraphNode, cudaGraph_t graph, const cudaGraphNode_t *deps,
                                           size_t numDeps, const void *symbol, const void *src, size_t count, size_t offset,
                                           cudaMemcpyKind_t kind) {
  VGRE_HOST_ACCESS();
  GraphNode node;
  return add(vgreCopyToSymbolNode(symbol, src, count, offset, kind, node), pGraphNode, graph, deps, numDeps, node);
}

VGRE_PUBLIC_API
cudaError_t cudaGraphAddMemcpyNodeFromSymbol(cudaGraphNode_t *pGraphNode, cudaGraph_t graph, const cudaGraphNode_t *deps,
                                             size_t numDeps, void *dst, const void *symbol, size_t count, size_t offset,
                                             cudaMemcpyKind_t kind) {
  VGRE_HOST_ACCESS();
  GraphNode node;
  return add(vgreCopyFromSymbolNode(dst, symbol, count, offset, kind, node), pGraphNode, graph, deps, numDeps, node);
}

VGRE_PUBLIC_API
cudaError_t cudaGraphAddMemsetNode(cudaGraphNode_t *pGraphNode, cudaGraph_t graph, const cudaGraphNode_t *deps, size_t numDeps,
                                   const cudaMemsetParams *params) {
  VGRE_HOST_ACCESS();
  GraphNode node;
  return add(vgreMemsetNode(params, node), pGraphNode, graph, deps, numDeps, node);
}

VGRE_PUBLIC_API
cudaError_t cudaGraphAddHostNode(cudaGraphNode_t *pGraphNode, cudaGraph_t graph, const cudaGraphNode_t *deps, size_t numDeps,
                                 const cudaHostNodeParams *params) {
  VGRE_HOST_ACCESS();
  GraphNode node;
  return add(vgreHostNode(params, node), pGraphNode, graph, deps, numDeps, node);
}

VGRE_PUBLIC_API
cudaError_t cudaGraphAddChildGraphNode(cudaGraphNode_t *pGraphNode, cudaGraph_t graph, const cudaGraphNode_t *deps,
                                       size_t numDeps, cudaGraph_t childGraph) {
  VGRE_HOST_ACCESS();
  GraphNode node;
  return add(api().childNode(childGraph, node), pGraphNode, graph, deps, numDeps, node);
}

VGRE_PUBLIC_API
cudaError_t cudaGraphAddEmptyNode(cudaGraphNode_t *pGraphNode, cudaGraph_t graph, const cudaGraphNode_t *deps, size_t numDeps) {
  VGRE_HOST_ACCESS();
  GraphNode node;
  return add(cudaSuccess, pGraphNode, graph, deps, numDeps, node);
}

VGRE_PUBLIC_API
cudaError_t cudaGraphAddEventRecordNode(cudaGraphNode_t *pGraphNode, cudaGraph_t graph, const cudaGraphNode_t *deps,
                                        size_t numDeps, cudaEvent_t event) {
  VGRE_HOST_ACCESS();
  GraphNode node;
  return add(api().eventNode(GraphNodeType::EVENT_RECORD, event, node), pGraphNode, graph, deps, numDeps, node);
}

VGRE_PUBLIC_API
cudaError_t cudaGraphAddEventWaitNode(cudaGraphNode_t *pGraphNode, cudaGraph_t graph, const cudaGraphNode_t *deps,
                                      size_t numDeps, cudaEvent_t event) {
  VGRE_HOST_ACCESS();
  GraphNode node;
  return add(api().eventNode(GraphNodeType::EVENT_WAIT, event, node), pGraphNode, graph, deps, numDeps, node);
}

VGRE_PUBLIC_API
cudaError_t cudaGraphAddExternalSemaphoresSignalNode(cudaGraphNode_t *pGraphNode, cudaGraph_t graph,
                                                     const cudaGraphNode_t *deps, size_t numDeps,
                                                     const cudaExternalSemaphoreNodeParams *params) {
  VGRE_HOST_ACCESS();
  GraphNode node;
  return add(api().semaphoreNode(GraphNodeType::SEMAPHORE_SIGNAL, params, node), pGraphNode, graph, deps, numDeps, node);
}

VGRE_PUBLIC_API
cudaError_t cudaGraphAddExternalSemaphoresWaitNode(cudaGraphNode_t *pGraphNode, cudaGraph_t graph,
                                                   const cudaGraphNode_t *deps, size_t numDeps,
                                                   const cudaExternalSemaphoreNodeParams *params) {
  VGRE_HOST_ACCESS();
  GraphNode node;
  return add(api().semaphoreNode(GraphNodeType::SEMAPHORE_WAIT, params, node), pGraphNode, graph, deps, numDeps, node);
}

VGRE_PUBLIC_API
cudaError_t cudaGraphAddMemAllocNode(cudaGraphNode_t *pGraphNode, cudaGraph_t graph, const cudaGraphNode_t *deps,
                                     size_t numDeps, cudaMemAllocNodeParams *params) {
  VGRE_HOST_ACCESS();
  return recordError(api().graphAddAllocation(pGraphNode, graph, deps, nullptr, numDeps, params));
}

VGRE_PUBLIC_API
cudaError_t cudaGraphAddMemFreeNode(cudaGraphNode_t *pGraphNode, cudaGraph_t graph, const cudaGraphNode_t *deps, size_t numDeps,
                                    void *dptr) {
  VGRE_HOST_ACCESS();
  return recordError(api().graphAddFree(pGraphNode, graph, deps, nullptr, numDeps, dptr));
}

VGRE_PUBLIC_API
cudaError_t cudaGraphConditionalHandleCreate(cudaGraphConditionalHandle *pHandle_out, cudaGraph_t graph,
                                             unsigned int defaultLaunchValue, unsigned int flags) {
  VGRE_HOST_ACCESS();
  uint64_t handle = 0;
  if (!pHandle_out) return recordError(cudaErrorInvalidValue);
  if (auto err = api().graphConditionalHandle(&handle, graph, defaultLaunchValue, flags)) return recordError(err);
  *pHandle_out = handle;
  return cudaSuccess;
}

VGRE_PUBLIC_API
cudaError_t cudaGraphDestroyNode(cudaGraphNode_t node) {
  VGRE_HOST_ACCESS();
  return recordError(api().graphDestroyNode(node));
}

} // extern "C"
