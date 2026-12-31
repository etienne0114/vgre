// CUDA runtime API — changing the parameters of nodes, in graphs and in executable graphs.

#include "cudart_graph_internal.h"

static cudaError_t set(cudaError_t made, cudaGraphNode_t node, const GraphNode &params) {
  return recordError(made ? made : api().graphSetNode(node, params));
}
static cudaError_t set(cudaError_t made, cudaGraphExec_t exec, cudaGraphNode_t node, const GraphNode &params) {
  return recordError(made ? made : api().graphExecSetNode(exec, node, params));
}

extern "C" {

// ── Of graphs ───────────────────────────────────────────────────────────────

VGRE_PUBLIC_API
cudaError_t cudaGraphNodeSetParams(cudaGraphNode_t node, cudaGraphNodeParams *params) {
  VGRE_HOST_ACCESS();
  GraphNode n;
  return set(vgreNodeOf(params, n), node, n);
}

VGRE_PUBLIC_API
cudaError_t cudaGraphKernelNodeSetParams(cudaGraphNode_t node, const cudaKernelNodeParams *params) {
  VGRE_HOST_ACCESS();
  GraphNode n;
  return set(vgreKernelNode(params, n), node, n);
}

VGRE_PUBLIC_API
cudaError_t cudaGraphKernelNodeSetAttribute(cudaGraphNode_t node, int attr, const void *value) {
  VGRE_HOST_ACCESS();
  return recordError(value ? api().kernelNodeAttribute(node, attr, value, nullptr) : cudaErrorInvalidValue);
}

VGRE_PUBLIC_API
cudaError_t cudaGraphKernelNodeCopyAttributes(cudaGraphNode_t hDst, cudaGraphNode_t hSrc) {
  VGRE_HOST_ACCESS();
  return recordError(api().kernelNodeCopyAttributes(hDst, hSrc));
}

VGRE_PUBLIC_API
cudaError_t cudaGraphMemcpyNodeSetParams(cudaGraphNode_t node, const cudaMemcpy3DParms *params) {
  VGRE_HOST_ACCESS();
  GraphNode n;
  return set(api().copyNode(params, n), node, n);
}

VGRE_PUBLIC_API
cudaError_t cudaGraphMemcpyNodeSetParams1D(cudaGraphNode_t node, void *dst, const void *src, size_t count, cudaMemcpyKind_t kind) {
  VGRE_HOST_ACCESS();
  GraphNode n;
  return set(api().copyNode(dst, src, count, kind, n), node, n);
}

VGRE_PUBLIC_API
cudaError_t cudaGraphMemcpyNodeSetParamsToSymbol(cudaGraphNode_t node, const void *symbol, const void *src, size_t count,
                                                 size_t offset, cudaMemcpyKind_t kind) {
  VGRE_HOST_ACCESS();
  GraphNode n;
  return set(vgreCopyToSymbolNode(symbol, src, count, offset, kind, n), node, n);
}

VGRE_PUBLIC_API
cudaError_t cudaGraphMemcpyNodeSetParamsFromSymbol(cudaGraphNode_t node, void *dst, const void *symbol, size_t count,
                                                   size_t offset, cudaMemcpyKind_t kind) {
  VGRE_HOST_ACCESS();
  GraphNode n;
  return set(vgreCopyFromSymbolNode(dst, symbol, count, offset, kind, n), node, n);
}

VGRE_PUBLIC_API
cudaError_t cudaGraphMemsetNodeSetParams(cudaGraphNode_t node, const cudaMemsetParams *params) {
  VGRE_HOST_ACCESS();
  GraphNode n;
  return set(vgreMemsetNode(params, n), node, n);
}

VGRE_PUBLIC_API
cudaError_t cudaGraphHostNodeSetParams(cudaGraphNode_t node, const cudaHostNodeParams *params) {
  VGRE_HOST_ACCESS();
  GraphNode n;
  return set(vgreHostNode(params, n), node, n);
}

VGRE_PUBLIC_API
cudaError_t cudaGraphEventRecordNodeSetEvent(cudaGraphNode_t node, cudaEvent_t event) {
  VGRE_HOST_ACCESS();
  GraphNode n;
  return set(api().eventNode(GraphNodeType::EVENT_RECORD, event, n), node, n);
}

VGRE_PUBLIC_API
cudaError_t cudaGraphEventWaitNodeSetEvent(cudaGraphNode_t node, cudaEvent_t event) {
  VGRE_HOST_ACCESS();
  GraphNode n;
  return set(api().eventNode(GraphNodeType::EVENT_WAIT, event, n), node, n);
}

VGRE_PUBLIC_API
cudaError_t cudaGraphExternalSemaphoresSignalNodeSetParams(cudaGraphNode_t node, const cudaExternalSemaphoreNodeParams *params) {
  VGRE_HOST_ACCESS();
  GraphNode n;
  return set(api().semaphoreNode(GraphNodeType::SEMAPHORE_SIGNAL, params, n), node, n);
}

VGRE_PUBLIC_API
cudaError_t cudaGraphExternalSemaphoresWaitNodeSetParams(cudaGraphNode_t node, const cudaExternalSemaphoreNodeParams *params) {
  VGRE_HOST_ACCESS();
  GraphNode n;
  return set(api().semaphoreNode(GraphNodeType::SEMAPHORE_WAIT, params, n), node, n);
}

// ── Of executable graphs ────────────────────────────────────────────────────

VGRE_PUBLIC_API
cudaError_t cudaGraphExecNodeSetParams(cudaGraphExec_t exec, cudaGraphNode_t node, cudaGraphNodeParams *params) {
  VGRE_HOST_ACCESS();
  GraphNode n;
  return set(vgreNodeOf(params, n), exec, node, n);
}

VGRE_PUBLIC_API
cudaError_t cudaGraphExecKernelNodeSetParams(cudaGraphExec_t exec, cudaGraphNode_t node, const cudaKernelNodeParams *params) {
  VGRE_HOST_ACCESS();
  GraphNode n;
  return set(vgreKernelNode(params, n), exec, node, n);
}

VGRE_PUBLIC_API
cudaError_t cudaGraphExecMemcpyNodeSetParams(cudaGraphExec_t exec, cudaGraphNode_t node, const cudaMemcpy3DParms *params) {
  VGRE_HOST_ACCESS();
  GraphNode n;
  return set(api().copyNode(params, n), exec, node, n);
}

VGRE_PUBLIC_API
cudaError_t cudaGraphExecMemcpyNodeSetParams1D(cudaGraphExec_t exec, cudaGraphNode_t node, void *dst, const void *src,
                                               size_t count, cudaMemcpyKind_t kind) {
  VGRE_HOST_ACCESS();
  GraphNode n;
  return set(api().copyNode(dst, src, count, kind, n), exec, node, n);
}

VGRE_PUBLIC_API
cudaError_t cudaGraphExecMemcpyNodeSetParamsToSymbol(cudaGraphExec_t exec, cudaGraphNode_t node, const void *symbol,
                                                     const void *src, size_t count, size_t offset, cudaMemcpyKind_t kind) {
  VGRE_HOST_ACCESS();
  GraphNode n;
  return set(vgreCopyToSymbolNode(symbol, src, count, offset, kind, n), exec, node, n);
}

VGRE_PUBLIC_API
cudaError_t cudaGraphExecMemcpyNodeSetParamsFromSymbol(cudaGraphExec_t exec, cudaGraphNode_t node, void *dst,
                                                       const void *symbol, size_t count, size_t offset, cudaMemcpyKind_t kind) {
  VGRE_HOST_ACCESS();
  GraphNode n;
  return set(vgreCopyFromSymbolNode(dst, symbol, count, offset, kind, n), exec, node, n);
}

VGRE_PUBLIC_API
cudaError_t cudaGraphExecMemsetNodeSetParams(cudaGraphExec_t exec, cudaGraphNode_t node, const cudaMemsetParams *params) {
  VGRE_HOST_ACCESS();
  GraphNode n;
  return set(vgreMemsetNode(params, n), exec, node, n);
}

VGRE_PUBLIC_API
cudaError_t cudaGraphExecHostNodeSetParams(cudaGraphExec_t exec, cudaGraphNode_t node, const cudaHostNodeParams *params) {
  VGRE_HOST_ACCESS();
  GraphNode n;
  return set(vgreHostNode(params, n), exec, node, n);
}

VGRE_PUBLIC_API
cudaError_t cudaGraphExecChildGraphNodeSetParams(cudaGraphExec_t exec, cudaGraphNode_t node, cudaGraph_t childGraph) {
  VGRE_HOST_ACCESS();
  GraphNode n;
  return set(api().childNode(childGraph, n), exec, node, n);
}

VGRE_PUBLIC_API
cudaError_t cudaGraphExecEventRecordNodeSetEvent(cudaGraphExec_t exec, cudaGraphNode_t node, cudaEvent_t event) {
  VGRE_HOST_ACCESS();
  GraphNode n;
  return set(api().eventNode(GraphNodeType::EVENT_RECORD, event, n), exec, node, n);
}

VGRE_PUBLIC_API
cudaError_t cudaGraphExecEventWaitNodeSetEvent(cudaGraphExec_t exec, cudaGraphNode_t node, cudaEvent_t event) {
  VGRE_HOST_ACCESS();
  GraphNode n;
  return set(api().eventNode(GraphNodeType::EVENT_WAIT, event, n), exec, node, n);
}

VGRE_PUBLIC_API
cudaError_t cudaGraphExecExternalSemaphoresSignalNodeSetParams(cudaGraphExec_t exec, cudaGraphNode_t node,
                                                               const cudaExternalSemaphoreNodeParams *params) {
  VGRE_HOST_ACCESS();
  GraphNode n;
  return set(api().semaphoreNode(GraphNodeType::SEMAPHORE_SIGNAL, params, n), exec, node, n);
}

VGRE_PUBLIC_API
cudaError_t cudaGraphExecExternalSemaphoresWaitNodeSetParams(cudaGraphExec_t exec, cudaGraphNode_t node,
                                                             const cudaExternalSemaphoreNodeParams *params) {
  VGRE_HOST_ACCESS();
  GraphNode n;
  return set(api().semaphoreNode(GraphNodeType::SEMAPHORE_WAIT, params, n), exec, node, n);
}

VGRE_PUBLIC_API
cudaError_t cudaGraphNodeSetEnabled(cudaGraphExec_t exec, cudaGraphNode_t node, unsigned int isEnabled) {
  VGRE_HOST_ACCESS();
  return recordError(api().graphNodeSetEnabled(exec, node, isEnabled));
}

VGRE_PUBLIC_API
cudaError_t cudaGraphNodeGetEnabled(cudaGraphExec_t exec, cudaGraphNode_t node, unsigned int *isEnabled) {
  VGRE_HOST_ACCESS();
  return recordError(api().graphNodeGetEnabled(exec, node, isEnabled));
}

} // extern "C"
