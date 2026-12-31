// CUDA runtime API — dependencies between nodes, and the program's objects that graphs keep alive.

#include "cudart_graph_internal.h"

using cudaUserObject_t = uint64_t;

extern "C" {

VGRE_PUBLIC_API
cudaError_t cudaGraphAddDependencies(cudaGraph_t graph, const cudaGraphNode_t *from, const cudaGraphNode_t *to,
                                     const cudaGraphEdgeData *edgeData, size_t numDependencies) {
  VGRE_HOST_ACCESS();
  return recordError(api().graphAddDependencies(graph, from, to, edgeData, numDependencies));
}
VGRE_PUBLIC_API
cudaError_t cudaGraphAddDependencies_v2(cudaGraph_t graph, const cudaGraphNode_t *from, const cudaGraphNode_t *to,
                                        const cudaGraphEdgeData *edgeData, size_t numDependencies) {
  VGRE_HOST_ACCESS();
  return cudaGraphAddDependencies(graph, from, to, edgeData, numDependencies);
}

VGRE_PUBLIC_API
cudaError_t cudaGraphRemoveDependencies(cudaGraph_t graph, const cudaGraphNode_t *from, const cudaGraphNode_t *to,
                                        const cudaGraphEdgeData *edgeData, size_t numDependencies) {
  VGRE_HOST_ACCESS();
  return recordError(api().graphRemoveDependencies(graph, from, to, edgeData, numDependencies));
}
VGRE_PUBLIC_API
cudaError_t cudaGraphRemoveDependencies_v2(cudaGraph_t graph, const cudaGraphNode_t *from, const cudaGraphNode_t *to,
                                           const cudaGraphEdgeData *edgeData, size_t numDependencies) {
  VGRE_HOST_ACCESS();
  return cudaGraphRemoveDependencies(graph, from, to, edgeData, numDependencies);
}

VGRE_PUBLIC_API
cudaError_t cudaUserObjectCreate(cudaUserObject_t *object_out, void *ptr, void (*destroy)(void *), unsigned int initialRefcount,
                                 unsigned int flags) {
  VGRE_HOST_ACCESS();
  return recordError(api().userObjectCreate(object_out, ptr, destroy, initialRefcount, flags));
}

VGRE_PUBLIC_API
cudaError_t cudaUserObjectRetain(cudaUserObject_t object, unsigned int count) {
  VGRE_HOST_ACCESS();
  return recordError(api().userObjectRetain(object, count));
}

VGRE_PUBLIC_API
cudaError_t cudaUserObjectRelease(cudaUserObject_t object, unsigned int count) {
  VGRE_HOST_ACCESS();
  return recordError(api().userObjectRelease(object, count));
}

VGRE_PUBLIC_API
cudaError_t cudaGraphRetainUserObject(cudaGraph_t graph, cudaUserObject_t object, unsigned int count, unsigned int flags) {
  VGRE_HOST_ACCESS();
  return recordError(api().graphRetainUserObject(graph, object, count, flags));
}

VGRE_PUBLIC_API
cudaError_t cudaGraphReleaseUserObject(cudaGraph_t graph, cudaUserObject_t object, unsigned int count) {
  VGRE_HOST_ACCESS();
  return recordError(api().graphReleaseUserObject(graph, object, count));
}

} // extern "C"
