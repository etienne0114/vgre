// CUDA runtime API — what a graph and its nodes are made of.

#include "cudart_graph_internal.h"

extern "C" {

VGRE_PUBLIC_API
cudaError_t cudaGraphGetNodes(cudaGraph_t graph, cudaGraphNode_t *nodes, size_t *numNodes) {
  VGRE_HOST_ACCESS();
  return recordError(api().graphGetNodes(graph, nodes, numNodes));
}

VGRE_PUBLIC_API
cudaError_t cudaGraphGetRootNodes(cudaGraph_t graph, cudaGraphNode_t *pRootNodes, size_t *pNumRootNodes) {
  VGRE_HOST_ACCESS();
  return recordError(api().graphGetNodes(graph, pRootNodes, pNumRootNodes, true));
}

VGRE_PUBLIC_API
cudaError_t cudaGraphGetEdges(cudaGraph_t graph, cudaGraphNode_t *from, cudaGraphNode_t *to, cudaGraphEdgeData *edgeData,
                              size_t *numEdges) {
  VGRE_HOST_ACCESS();
  return recordError(api().graphGetEdges(graph, from, to, edgeData, numEdges));
}
VGRE_PUBLIC_API
cudaError_t cudaGraphGetEdges_v2(cudaGraph_t graph, cudaGraphNode_t *from, cudaGraphNode_t *to, cudaGraphEdgeData *edgeData,
                                 size_t *numEdges) {
  VGRE_HOST_ACCESS();
  return cudaGraphGetEdges(graph, from, to, edgeData, numEdges);
}

VGRE_PUBLIC_API
cudaError_t cudaGraphNodeGetDependencies(cudaGraphNode_t node, cudaGraphNode_t *pDependencies, cudaGraphEdgeData *edgeData,
                                         size_t *pNumDependencies) {
  VGRE_HOST_ACCESS();
  return recordError(api().graphNodeGetDependencies(node, pDependencies, edgeData, pNumDependencies));
}
VGRE_PUBLIC_API
cudaError_t cudaGraphNodeGetDependencies_v2(cudaGraphNode_t node, cudaGraphNode_t *pDependencies, cudaGraphEdgeData *edgeData,
                                            size_t *pNumDependencies) {
  VGRE_HOST_ACCESS();
  return cudaGraphNodeGetDependencies(node, pDependencies, edgeData, pNumDependencies);
}

VGRE_PUBLIC_API
cudaError_t cudaGraphNodeGetDependentNodes(cudaGraphNode_t node, cudaGraphNode_t *pDependentNodes, cudaGraphEdgeData *edgeData,
                                           size_t *pNumDependentNodes) {
  VGRE_HOST_ACCESS();
  return recordError(api().graphNodeGetDependentNodes(node, pDependentNodes, edgeData, pNumDependentNodes));
}
VGRE_PUBLIC_API
cudaError_t cudaGraphNodeGetDependentNodes_v2(cudaGraphNode_t node, cudaGraphNode_t *pDependentNodes,
                                              cudaGraphEdgeData *edgeData, size_t *pNumDependentNodes) {
  VGRE_HOST_ACCESS();
  return cudaGraphNodeGetDependentNodes(node, pDependentNodes, edgeData, pNumDependentNodes);
}

VGRE_PUBLIC_API
cudaError_t cudaGraphNodeFindInClone(cudaGraphNode_t *pNode, cudaGraphNode_t originalNode, cudaGraph_t clonedGraph) {
  VGRE_HOST_ACCESS();
  return recordError(api().graphNodeFindInClone(pNode, originalNode, clonedGraph));
}

VGRE_PUBLIC_API
cudaError_t cudaGraphNodeGetType(cudaGraphNode_t node, cudaGraphNodeType *pType) {
  VGRE_HOST_ACCESS();
  GraphNode n;
  if (!pType) return recordError(cudaErrorInvalidValue);
  if (auto err = api().graphNode(node, n)) return recordError(err);
  switch (n.type) {
  case GraphNodeType::KERNEL: *pType = cudaGraphNodeTypeKernel; break;
  case GraphNodeType::MEMCPY: *pType = cudaGraphNodeTypeMemcpy; break;
  case GraphNodeType::MEMSET: *pType = cudaGraphNodeTypeMemset; break;
  case GraphNodeType::HOST: *pType = cudaGraphNodeTypeHost; break;
  case GraphNodeType::CHILD: *pType = cudaGraphNodeTypeGraph; break;
  case GraphNodeType::EMPTY: *pType = cudaGraphNodeTypeEmpty; break;
  case GraphNodeType::EVENT_WAIT: *pType = cudaGraphNodeTypeWaitEvent; break;
  case GraphNodeType::EVENT_RECORD: *pType = cudaGraphNodeTypeEventRecord; break;
  case GraphNodeType::SEMAPHORE_SIGNAL: *pType = cudaGraphNodeTypeExtSemaphoreSignal; break;
  case GraphNodeType::SEMAPHORE_WAIT: *pType = cudaGraphNodeTypeExtSemaphoreWait; break;
  case GraphNodeType::MEMALLOC: *pType = cudaGraphNodeTypeMemAlloc; break;
  case GraphNodeType::MEMFREE: *pType = cudaGraphNodeTypeMemFree; break;
  case GraphNodeType::BATCH_MEM_OP: *pType = cudaGraphNodeTypeBatchMemOp; break;
  case GraphNodeType::CONDITIONAL: *pType = cudaGraphNodeTypeConditional; break;
  }
  return cudaSuccess;
}

VGRE_PUBLIC_API
cudaError_t cudaGraphKernelNodeGetParams(cudaGraphNode_t node, cudaKernelNodeParams *params) {
  VGRE_HOST_ACCESS();
  GraphNode n;
  if (!params) return recordError(cudaErrorInvalidValue);
  if (auto err = api().graphNode(node, GraphNodeType::KERNEL, n)) return recordError(err);
  void **arguments = nullptr;
  if (auto err = api().kernelNodeArguments(node, arguments)) return recordError(err);
  // a captured launch is only known by its kernel
  const void *function = n.function ? reinterpret_cast<const void *>(n.function) : vgre_lookup_host_function_by_name(n.kernelName.c_str());
  *params = {function, {n.gridDim.x, n.gridDim.y, n.gridDim.z}, {n.blockDim.x, n.blockDim.y, n.blockDim.z},
             static_cast<unsigned int>(n.sharedMemBytes), arguments, nullptr};
  return cudaSuccess;
}

VGRE_PUBLIC_API
cudaError_t cudaGraphKernelNodeGetAttribute(cudaGraphNode_t node, int attr, void *value_out) {
  VGRE_HOST_ACCESS();
  return recordError(value_out ? api().kernelNodeAttribute(node, attr, nullptr, value_out) : cudaErrorInvalidValue);
}

VGRE_PUBLIC_API
cudaError_t cudaGraphMemcpyNodeGetParams(cudaGraphNode_t node, cudaMemcpy3DParms *params) {
  VGRE_HOST_ACCESS();
  GraphNode n;
  if (!params) return recordError(cudaErrorInvalidValue);
  if (auto err = api().graphNode(node, GraphNodeType::MEMCPY, n)) return recordError(err);
  *params = api().copyNodeParams(n);
  return cudaSuccess;
}

VGRE_PUBLIC_API
cudaError_t cudaGraphMemsetNodeGetParams(cudaGraphNode_t node, cudaMemsetParams *params) {
  VGRE_HOST_ACCESS();
  GraphNode n;
  if (!params) return recordError(cudaErrorInvalidValue);
  if (auto err = api().graphNode(node, GraphNodeType::MEMSET, n)) return recordError(err);
  *params = {n.dst, n.memsetPitch, n.memsetValue, n.memsetElement, n.memsetWidth, n.memsetHeight};
  return cudaSuccess;
}

VGRE_PUBLIC_API
cudaError_t cudaGraphHostNodeGetParams(cudaGraphNode_t node, cudaHostNodeParams *params) {
  VGRE_HOST_ACCESS();
  GraphNode n;
  if (!params) return recordError(cudaErrorInvalidValue);
  if (auto err = api().graphNode(node, GraphNodeType::HOST, n)) return recordError(err);
  *params = {n.hostFn, n.hostUserData};
  return cudaSuccess;
}

VGRE_PUBLIC_API
cudaError_t cudaGraphChildGraphNodeGetGraph(cudaGraphNode_t node, cudaGraph_t *pGraph) {
  VGRE_HOST_ACCESS();
  GraphNode n;
  if (!pGraph) return recordError(cudaErrorInvalidValue);
  if (auto err = api().graphNode(node, GraphNodeType::CHILD, n)) return recordError(err);
  *pGraph = n.bodies[0]->id;
  return cudaSuccess;
}

VGRE_PUBLIC_API
cudaError_t cudaGraphEventRecordNodeGetEvent(cudaGraphNode_t node, cudaEvent_t *event_out) {
  VGRE_HOST_ACCESS();
  GraphNode n;
  if (!event_out) return recordError(cudaErrorInvalidValue);
  if (auto err = api().graphNode(node, GraphNodeType::EVENT_RECORD, n)) return recordError(err);
  *event_out = static_cast<cudaEvent_t>(n.eventHandle);
  return cudaSuccess;
}

VGRE_PUBLIC_API
cudaError_t cudaGraphEventWaitNodeGetEvent(cudaGraphNode_t node, cudaEvent_t *event_out) {
  VGRE_HOST_ACCESS();
  GraphNode n;
  if (!event_out) return recordError(cudaErrorInvalidValue);
  if (auto err = api().graphNode(node, GraphNodeType::EVENT_WAIT, n)) return recordError(err);
  *event_out = static_cast<cudaEvent_t>(n.eventHandle);
  return cudaSuccess;
}

VGRE_PUBLIC_API
cudaError_t cudaGraphExternalSemaphoresSignalNodeGetParams(cudaGraphNode_t node, cudaExternalSemaphoreNodeParams *params_out) {
  VGRE_HOST_ACCESS();
  return recordError(api().semaphoreNodeParams(node, GraphNodeType::SEMAPHORE_SIGNAL, params_out));
}

VGRE_PUBLIC_API
cudaError_t cudaGraphExternalSemaphoresWaitNodeGetParams(cudaGraphNode_t node, cudaExternalSemaphoreNodeParams *params_out) {
  VGRE_HOST_ACCESS();
  return recordError(api().semaphoreNodeParams(node, GraphNodeType::SEMAPHORE_WAIT, params_out));
}

VGRE_PUBLIC_API
cudaError_t cudaGraphMemAllocNodeGetParams(cudaGraphNode_t node, cudaMemAllocNodeParams *params_out) {
  VGRE_HOST_ACCESS();
  return recordError(api().graphAllocation(node, params_out));
}

VGRE_PUBLIC_API
cudaError_t cudaGraphMemFreeNodeGetParams(cudaGraphNode_t node, void *dptr_out) {
  VGRE_HOST_ACCESS();
  GraphNode n;
  if (!dptr_out) return recordError(cudaErrorInvalidValue);
  if (auto err = api().graphNode(node, GraphNodeType::MEMFREE, n)) return recordError(err);
  *static_cast<void **>(dptr_out) = n.dst;
  return cudaSuccess;
}

VGRE_PUBLIC_API
cudaError_t cudaGraphDebugDotPrint(cudaGraph_t graph, const char *path, unsigned int flags) {
  VGRE_HOST_ACCESS();
  return recordError(api().graphDebugDotPrint(graph, path, flags));
}

} // extern "C"
