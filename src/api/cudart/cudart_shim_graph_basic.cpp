// CUDA runtime API — graphs and executable graphs: making, launching, updating, destroying.

#include "cudart_graph_internal.h"

struct cudaGraphInstantiateParams {
  unsigned long long flags;
  cudaStream_t uploadStream;
  cudaGraphNode_t errNode_out;
  int result_out;   // cudaGraphInstantiateResult
};
struct cudaGraphExecUpdateResultInfo {
  int result;       // cudaGraphExecUpdateResult
  cudaGraphNode_t errorNode;
  cudaGraphNode_t errorFromNode;
};
static_assert(sizeof(cudaGraphInstantiateParams) == 32 && sizeof(cudaGraphExecUpdateResultInfo) == 24, "driver_types.h's structs");

extern "C" {

VGRE_PUBLIC_API
cudaError_t cudaGraphCreate(cudaGraph_t *pGraph, unsigned int flags) {
  VGRE_HOST_ACCESS();
  return recordError(api().graphCreate(pGraph, flags));
}

VGRE_PUBLIC_API
cudaError_t cudaGraphClone(cudaGraph_t *pGraphClone, cudaGraph_t originalGraph) {
  VGRE_HOST_ACCESS();
  return recordError(api().graphClone(pGraphClone, originalGraph));
}

VGRE_PUBLIC_API
cudaError_t cudaGraphDestroy(cudaGraph_t graph) {
  VGRE_HOST_ACCESS();
  return recordError(api().graphDestroy(graph));
}

VGRE_PUBLIC_API
cudaError_t cudaGraphInstantiate(cudaGraphExec_t *pGraphExec, cudaGraph_t graph, unsigned long long flags) {
  VGRE_HOST_ACCESS();
  // uploading needs the stream of cudaGraphInstantiateWithParams
  if (flags & vgre::core::kGraphUpload) return recordError(cudaErrorInvalidValue);
  return recordError(api().graphInstantiate(pGraphExec, graph, flags));
}

VGRE_PUBLIC_API
cudaError_t cudaGraphInstantiateWithFlags(cudaGraphExec_t *pGraphExec, cudaGraph_t graph, unsigned long long flags) {
  VGRE_HOST_ACCESS();
  return cudaGraphInstantiate(pGraphExec, graph, flags);
}

VGRE_PUBLIC_API
cudaError_t cudaGraphInstantiateWithParams(cudaGraphExec_t *pGraphExec, cudaGraph_t graph, cudaGraphInstantiateParams *params) {
  VGRE_HOST_ACCESS();
  if (!params) return recordError(cudaErrorInvalidValue);
  vgre::core::GraphInstantiateInfo info;
  auto err = api().graphInstantiate(pGraphExec, graph, params->flags, &info);
  if (!err && (params->flags & vgre::core::kGraphUpload)) err = api().graphUpload(*pGraphExec, params->uploadStream);
  params->result_out = static_cast<int>(info.result);
  params->errNode_out = info.errorNode;
  return recordError(err);
}

VGRE_PUBLIC_API
cudaError_t cudaGraphExecGetFlags(cudaGraphExec_t graphExec, unsigned long long *flags) {
  VGRE_HOST_ACCESS();
  return recordError(api().graphExecGetFlags(graphExec, flags));
}

VGRE_PUBLIC_API
cudaError_t cudaGraphExecUpdate(cudaGraphExec_t hGraphExec, cudaGraph_t hGraph, cudaGraphExecUpdateResultInfo *resultInfo) {
  VGRE_HOST_ACCESS();
  vgre::core::GraphUpdateInfo info;
  const auto err = api().graphExecUpdate(hGraphExec, hGraph, &info);
  if (resultInfo) *resultInfo = {static_cast<int>(info.result), info.errorNode, info.errorFromNode};
  return recordError(err);
}

VGRE_PUBLIC_API
cudaError_t cudaGraphUpload(cudaGraphExec_t graphExec, cudaStream_t stream) {
  VGRE_HOST_ACCESS();
  return recordError(api().graphUpload(graphExec, stream));
}

VGRE_PUBLIC_API
cudaError_t cudaGraphLaunch(cudaGraphExec_t graphExec, cudaStream_t stream) {
  return recordError(api().graphLaunch(graphExec, stream));
}

VGRE_PUBLIC_API
cudaError_t cudaGraphExecDestroy(cudaGraphExec_t graphExec) {
  VGRE_HOST_ACCESS();
  return recordError(api().graphExecDestroy(graphExec));
}

} // extern "C"
