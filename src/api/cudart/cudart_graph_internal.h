// The runtime API's description of graph nodes (driver_types.h), shared by the cudart_shim_graph_*
// files. Private to src/api/.
#pragma once

#include "vgre/api/cuda_interceptor.h"
#include "vgre/common/platform.h"
#include "vgre/core/device_residency.h"
#include "vgre/core/runtime_engine.h"

#include <string>

using namespace vgre::api;

using cudaGraphNode_t = CUDAInterceptor::cudaGraphNode_t;
using cudaGraphEdgeData = CUDAInterceptor::GraphEdge;
using cudaMemAllocNodeParams = CUDAInterceptor::GraphAllocation;
using cudaExternalSemaphoreNodeParams = CUDAInterceptor::ExternalSemaphoreNodeParams;   // signal and wait
using cudaGraphConditionalHandle = unsigned long long;
using GraphNode = vgre::core::GraphNode;
using GraphNodeType = vgre::core::GraphNodeType;

struct cudaKernelNodeParams {
  const void *func;
  struct { unsigned int x, y, z; } gridDim, blockDim;
  unsigned int sharedMemBytes;
  void **kernelParams;
  void **extra;
};
struct cudaMemsetParams {
  void *dst;
  size_t pitch;
  unsigned int value;
  unsigned int elementSize;
  size_t width;
  size_t height;
};
struct cudaHostNodeParams {
  void (*fn)(void *);
  void *userData;
};

enum cudaGraphNodeType : int {
  cudaGraphNodeTypeKernel = 0, cudaGraphNodeTypeMemcpy = 1, cudaGraphNodeTypeMemset = 2, cudaGraphNodeTypeHost = 3,
  cudaGraphNodeTypeGraph = 4, cudaGraphNodeTypeEmpty = 5, cudaGraphNodeTypeWaitEvent = 6, cudaGraphNodeTypeEventRecord = 7,
  cudaGraphNodeTypeExtSemaphoreSignal = 8, cudaGraphNodeTypeExtSemaphoreWait = 9, cudaGraphNodeTypeMemAlloc = 10,
  cudaGraphNodeTypeMemFree = 11, cudaGraphNodeTypeBatchMemOp = 12 /* the driver API's */, cudaGraphNodeTypeConditional = 13,
};

struct cudaMemcpyNodeParams {
  int flags;
  int reserved[3];
  cudaMemcpy3DParms copyParams;
};
struct cudaChildGraphNodeParams {
  cudaGraph_t graph;
  int ownership;   // 1: the graph becomes the node's
};
struct cudaEventNodeParams {
  cudaEvent_t event;
};
struct cudaMemFreeNodeParams {
  void *dptr;
};
struct cudaConditionalNodeParams {
  cudaGraphConditionalHandle handle;
  int type;
  unsigned int size;
  cudaGraph_t *phGraph_out;
};
struct cudaGraphNodeParams {
  cudaGraphNodeType type;
  int reserved0[3];
  union {
    long long reserved1[29];
    cudaKernelNodeParams kernel;
    cudaMemcpyNodeParams memcpy;
    cudaMemsetParams memset;
    cudaHostNodeParams host;
    cudaChildGraphNodeParams graph;
    cudaEventNodeParams eventWait, eventRecord;
    cudaExternalSemaphoreNodeParams extSemSignal, extSemWait;
    cudaMemAllocNodeParams alloc;
    cudaMemFreeNodeParams free;
    cudaConditionalNodeParams conditional;
  };
  long long reserved2;
};
static_assert(sizeof(cudaGraphNodeParams) == 256, "driver_types.h's struct");
static_assert(sizeof(cudaKernelNodeParams) == 56 && sizeof(cudaMemsetParams) == 40, "driver_types.h's structs");

inline CUDAInterceptor &api() { return CUDAInterceptor::instance(); }

// The kernels of the program's fat binaries (cudart_shim.cpp).
std::string vgre_lookup_kernel_name(const void *hostFn);
std::string vgre_lookup_kernel_source(const void *hostFn);
extern "C" const void *vgre_lookup_host_function_by_name(const char *name);

// A node of the parameters (cudart_shim_graph_nodes.cpp).
cudaError_t vgreKernelNode(const cudaKernelNodeParams *params, GraphNode &out);
cudaError_t vgreMemsetNode(const cudaMemsetParams *params, GraphNode &out);
cudaError_t vgreHostNode(const cudaHostNodeParams *params, GraphNode &out);
cudaError_t vgreCopyToSymbolNode(const void *symbol, const void *src, size_t count, size_t offset, cudaMemcpyKind_t kind,
                                 GraphNode &out);
cudaError_t vgreCopyFromSymbolNode(void *dst, const void *symbol, size_t count, size_t offset, cudaMemcpyKind_t kind,
                                   GraphNode &out);
// Of any type but allocations and conditional nodes.
cudaError_t vgreNodeOf(const cudaGraphNodeParams *params, GraphNode &out);
