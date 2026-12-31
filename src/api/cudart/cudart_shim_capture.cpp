// CUDA runtime API — stream capture.

#include "cudart_graph_internal.h"

// cudaStreamCaptureMode: 0 global, 1 thread-local, 2 relaxed.
// cudaStreamCaptureStatus: 0 none, 1 active, 2 invalidated.

extern "C" {

VGRE_PUBLIC_API
cudaError_t cudaStreamBeginCapture(cudaStream_t stream, int mode) {
  return recordError(api().streamBeginCapture(stream, mode));
}

VGRE_PUBLIC_API
cudaError_t cudaStreamBeginCaptureToGraph(cudaStream_t stream, cudaGraph_t graph, const cudaGraphNode_t *dependencies,
                                          const cudaGraphEdgeData *dependencyData, size_t numDependencies, int mode) {
  return recordError(api().streamBeginCaptureToGraph(stream, graph, dependencies, dependencyData, numDependencies, mode));
}

VGRE_PUBLIC_API
cudaError_t cudaStreamEndCapture(cudaStream_t stream, cudaGraph_t *pGraph) {
  return recordError(api().streamEndCapture(stream, pGraph));
}

VGRE_PUBLIC_API
cudaError_t cudaStreamIsCapturing(cudaStream_t stream, int *pCaptureStatus) {
  return recordError(api().streamCaptureInfo(stream, pCaptureStatus));
}

VGRE_PUBLIC_API
cudaError_t cudaStreamGetCaptureInfo(cudaStream_t stream, int *captureStatus_out, unsigned long long *id_out,
                                     cudaGraph_t *graph_out, const cudaGraphNode_t **dependencies_out,
                                     const cudaGraphEdgeData **edgeData_out, size_t *numDependencies_out) {
  return recordError(api().streamCaptureInfo(stream, captureStatus_out, id_out, graph_out, dependencies_out, edgeData_out,
                                             numDependencies_out));
}

// CUDA 12's
VGRE_PUBLIC_API
cudaError_t cudaStreamGetCaptureInfo_v2(cudaStream_t stream, int *captureStatus_out, unsigned long long *id_out,
                                        cudaGraph_t *graph_out, const cudaGraphNode_t **dependencies_out,
                                        size_t *numDependencies_out) {
  return recordError(api().streamCaptureInfo(stream, captureStatus_out, id_out, graph_out, dependencies_out, nullptr,
                                             numDependencies_out));
}
VGRE_PUBLIC_API
cudaError_t cudaStreamGetCaptureInfo_v3(cudaStream_t stream, int *captureStatus_out, unsigned long long *id_out,
                                        cudaGraph_t *graph_out, const cudaGraphNode_t **dependencies_out,
                                        const cudaGraphEdgeData **edgeData_out, size_t *numDependencies_out) {
  return cudaStreamGetCaptureInfo(stream, captureStatus_out, id_out, graph_out, dependencies_out, edgeData_out, numDependencies_out);
}

VGRE_PUBLIC_API
cudaError_t cudaStreamUpdateCaptureDependencies(cudaStream_t stream, cudaGraphNode_t *dependencies,
                                                const cudaGraphEdgeData *dependencyData, size_t numDependencies,
                                                unsigned int flags) {
  return recordError(api().streamUpdateCaptureDependencies(stream, dependencies, dependencyData, numDependencies, flags));
}
VGRE_PUBLIC_API
cudaError_t cudaStreamUpdateCaptureDependencies_v2(cudaStream_t stream, cudaGraphNode_t *dependencies,
                                                   const cudaGraphEdgeData *dependencyData, size_t numDependencies,
                                                   unsigned int flags) {
  return cudaStreamUpdateCaptureDependencies(stream, dependencies, dependencyData, numDependencies, flags);
}

VGRE_PUBLIC_API
cudaError_t cudaThreadExchangeStreamCaptureMode(int *mode) { return recordError(api().exchangeCaptureMode(mode)); }

} // extern "C"
