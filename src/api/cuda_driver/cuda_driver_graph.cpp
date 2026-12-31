// CUDA Driver API — graphs and stream capture.

#include "cuda_driver_internal.h"
#include "vgre/core/device_residency.h"

#include <cstdio>

using vgre::api::CUDAInterceptor;
using vgre::core::GraphNode;
using vgre::core::GraphNodeType;
using CUgraph = vgre::api::cudaGraph_t;
using CUgraphExec = vgre::api::cudaGraphExec_t;
using CUgraphNode = CUDAInterceptor::cudaGraphNode_t;
using CUgraphEdgeData = CUDAInterceptor::GraphEdge;
using CUgraphConditionalHandle = uint64_t;
using CUuserObject = uint64_t;
using CUkernel = struct CUkernel_st *;
using CUDA_MEM_ALLOC_NODE_PARAMS = CUDAInterceptor::GraphAllocation;
using CUDA_EXT_SEM_NODE_PARAMS = CUDAInterceptor::ExternalSemaphoreNodeParams;   // signal and wait

struct CUDA_KERNEL_NODE_PARAMS_v1 {
  CUfunction func;
  unsigned int gridDimX, gridDimY, gridDimZ;
  unsigned int blockDimX, blockDimY, blockDimZ;
  unsigned int sharedMemBytes;
  void **kernelParams;
  void **extra;
};
struct CUDA_KERNEL_NODE_PARAMS {   // _v2 and _v3
  CUDA_KERNEL_NODE_PARAMS_v1 v1;
  CUkernel kern;                   // instead of a function
  CUcontext ctx;
};
struct CUDA_MEMSET_NODE_PARAMS {
  CUdeviceptr dst;
  size_t pitch;
  unsigned int value;
  unsigned int elementSize;
  size_t width;
  size_t height;
};
struct CUDA_HOST_NODE_PARAMS {
  void (*fn)(void *);
  void *userData;
};
struct CUDA_GRAPH_INSTANTIATE_PARAMS {
  unsigned long long flags;
  CUstream hUploadStream;
  CUgraphNode hErrNode_out;
  int result_out;
};
struct CUgraphExecUpdateResultInfo {
  int result;
  CUgraphNode errorNode;
  CUgraphNode errorFromNode;
};
struct CUDA_MEMCPY_NODE_PARAMS {
  int flags;
  int reserved;
  CUcontext copyCtx;
  CUDA_MEMCPY3D copyParams;
};
struct CUDA_MEMSET_NODE_PARAMS_v2 {
  CUDA_MEMSET_NODE_PARAMS v1;
  CUcontext ctx;
};
struct CUDA_CHILD_GRAPH_NODE_PARAMS {
  CUgraph graph;
  int ownership;   // 1: the graph becomes the node's
};
struct CUDA_EVENT_NODE_PARAMS {
  CUevent event;
};
struct CUDA_MEM_FREE_NODE_PARAMS {
  CUdeviceptr dptr;
};
struct CUDA_CONDITIONAL_NODE_PARAMS {
  CUgraphConditionalHandle handle;
  int type;
  unsigned int size;
  CUgraph *phGraph_out;
  CUcontext ctx;
};
struct CUgraphNodeParams {
  int type;   // CUgraphNodeType
  int reserved0[3];
  union {
    long long reserved1[29];
    CUDA_KERNEL_NODE_PARAMS kernel;
    CUDA_MEMCPY_NODE_PARAMS memcpy;
    CUDA_MEMSET_NODE_PARAMS_v2 memset;
    CUDA_HOST_NODE_PARAMS host;
    CUDA_CHILD_GRAPH_NODE_PARAMS graph;
    CUDA_EVENT_NODE_PARAMS eventWait, eventRecord;
    CUDA_EXT_SEM_NODE_PARAMS extSemSignal, extSemWait;
    CUDA_MEM_ALLOC_NODE_PARAMS alloc;
    CUDA_MEM_FREE_NODE_PARAMS free;
    CUDA_BATCH_MEM_OP_NODE_PARAMS memOp;
    CUDA_CONDITIONAL_NODE_PARAMS conditional;
  };
  long long reserved2;
};
static_assert(sizeof(CUDA_KERNEL_NODE_PARAMS_v1) == 56 && sizeof(CUDA_KERNEL_NODE_PARAMS) == 72 &&
                  sizeof(CUgraphNodeParams) == 256,
              "cuda.h's structs");

extern "C" CUresult cuKernelGetFunction(CUfunction *pFunc, CUkernel kernel);

static CUDAInterceptor &api() { return CUDAInterceptor::instance(); }

// ── A node of the parameters ─────────────────────────────────────────────────

static CUresult validContext(CUcontext ctx) {
  return !ctx || api().isContext(ctx) ? CUDA_SUCCESS : CUDA_ERROR_INVALID_CONTEXT;
}

static CUresult kernelNode(const CUDA_KERNEL_NODE_PARAMS_v1 *p, GraphNode &out) {
  if (!p) return CUDA_ERROR_INVALID_VALUE;
  if (!p->func) return CUDA_ERROR_INVALID_HANDLE;
  return toCU(api().kernelNode(p->func, {p->gridDimX, p->gridDimY, p->gridDimZ}, {p->blockDimX, p->blockDimY, p->blockDimZ},
                               p->sharedMemBytes, p->kernelParams, p->extra, out));
}
static CUresult kernelNode(const CUDA_KERNEL_NODE_PARAMS *p, GraphNode &out) {
  if (!p || (p->v1.func && p->kern)) return CUDA_ERROR_INVALID_VALUE;
  if (auto err = validContext(p->ctx)) return err;
  CUDA_KERNEL_NODE_PARAMS_v1 v1 = p->v1;
  if (p->kern)
    if (auto err = cuKernelGetFunction(&v1.func, p->kern)) return err;
  return kernelNode(&v1, out);
}
static CUresult copyNode(const CUDA_MEMCPY3D *p, CUcontext ctx, GraphNode &out) {
  vgre::api::cudaMemcpy3DParms params;
  if (auto err = validContext(ctx)) return err;
  if (auto err = vgreRuntimeCopy(p, params)) return err;
  return toCU(api().copyNode(&params, out));
}
static CUresult memsetNode(const CUDA_MEMSET_NODE_PARAMS *p, CUcontext ctx, GraphNode &out) {
  if (!p) return CUDA_ERROR_INVALID_VALUE;
  if (auto err = validContext(ctx)) return err;
  return toCU(api().memsetNode(p->dst, p->pitch, p->value, p->elementSize, p->width, p->height, out));
}
static CUresult hostNode(const CUDA_HOST_NODE_PARAMS *p, GraphNode &out) {
  return p ? toCU(api().hostNode(p->fn, p->userData, out)) : CUDA_ERROR_INVALID_VALUE;
}
static CUresult eventNode(GraphNodeType type, CUevent event, GraphNode &out) { return toCU(api().eventNode(type, event, out)); }
static CUresult childNode(CUgraph child, GraphNode &out) { return toCU(api().childNode(child, out)); }
static CUresult semaphoreNode(GraphNodeType type, const CUDA_EXT_SEM_NODE_PARAMS *p, GraphNode &out) {
  return toCU(api().semaphoreNode(type, p, out));
}

// CUgraphNodeType's numbers, which are the runtime's
static int typeOf(GraphNodeType type) {
  switch (type) {
  case GraphNodeType::KERNEL: return 0;
  case GraphNodeType::MEMCPY: return 1;
  case GraphNodeType::MEMSET: return 2;
  case GraphNodeType::HOST: return 3;
  case GraphNodeType::CHILD: return 4;
  case GraphNodeType::EMPTY: return 5;
  case GraphNodeType::EVENT_WAIT: return 6;
  case GraphNodeType::EVENT_RECORD: return 7;
  case GraphNodeType::SEMAPHORE_SIGNAL: return 8;
  case GraphNodeType::SEMAPHORE_WAIT: return 9;
  case GraphNodeType::MEMALLOC: return 10;
  case GraphNodeType::MEMFREE: return 11;
  case GraphNodeType::BATCH_MEM_OP: return 12;
  case GraphNodeType::CONDITIONAL: return 13;
  }
  return -1;
}

// Of any type but allocations and conditional nodes.
static CUresult nodeOf(const CUgraphNodeParams *p, GraphNode &out) {
  if (!p) return CUDA_ERROR_INVALID_VALUE;
  switch (p->type) {
  case 0: return kernelNode(&p->kernel, out);
  case 1: return p->memcpy.flags ? CUDA_ERROR_INVALID_VALUE : copyNode(&p->memcpy.copyParams, p->memcpy.copyCtx, out);
  case 2: return memsetNode(&p->memset.v1, p->memset.ctx, out);
  case 3: return hostNode(&p->host, out);
  case 4: return childNode(p->graph.graph, out);
  case 5: return CUDA_SUCCESS;
  case 6: return eventNode(GraphNodeType::EVENT_WAIT, p->eventWait.event, out);
  case 7: return eventNode(GraphNodeType::EVENT_RECORD, p->eventRecord.event, out);
  case 8: return semaphoreNode(GraphNodeType::SEMAPHORE_SIGNAL, &p->extSemSignal, out);
  case 9: return semaphoreNode(GraphNodeType::SEMAPHORE_WAIT, &p->extSemWait, out);
  case 11:
    out.type = GraphNodeType::MEMFREE;
    out.dst = p->free.dptr;
    return CUDA_SUCCESS;
  case 12: return vgreBatchMemOpNode(&p->memOp, out);
  default: return CUDA_ERROR_INVALID_VALUE;
  }
}

static CUresult add(CUresult made, CUgraphNode *phNode, CUgraph graph, const CUgraphNode *deps, size_t n, GraphNode &node) {
  return made ? made : toCU(api().graphAddNode(phNode, graph, deps, nullptr, n, std::move(node)));
}
static CUresult set(CUresult made, CUgraphNode hNode, const GraphNode &node) {
  return made ? made : toCU(api().graphSetNode(hNode, node));
}
static CUresult set(CUresult made, CUgraphExec exec, CUgraphNode hNode, const GraphNode &node) {
  return made ? made : toCU(api().graphExecSetNode(exec, hNode, node));
}

// What a node is, if it is of the type and there is somewhere to tell it.
static CUresult get(CUgraphNode hNode, GraphNodeType type, const void *out, GraphNode &node) {
  return out ? toCU(api().graphNode(hNode, type, node)) : CUDA_ERROR_INVALID_VALUE;
}

extern "C" {

// ── Graphs ───────────────────────────────────────────────────────────────────

CUresult cuGraphCreate(CUgraph *phGraph, unsigned int flags) {
  VGRE_HOST_ACCESS();
  return toCU(api().graphCreate(phGraph, flags));
}

CUresult cuGraphClone(CUgraph *phGraphClone, CUgraph originalGraph) {
  VGRE_HOST_ACCESS();
  return toCU(api().graphClone(phGraphClone, originalGraph));
}

CUresult cuGraphDestroy(CUgraph hGraph) {
  VGRE_HOST_ACCESS();
  return toCU(api().graphDestroy(hGraph));
}

CUresult cuGraphDebugDotPrint(CUgraph hGraph, const char *path, unsigned int flags) {
  VGRE_HOST_ACCESS();
  return toCU(api().graphDebugDotPrint(hGraph, path, flags));
}

// ── Executable graphs ────────────────────────────────────────────────────────

CUresult cuGraphInstantiateWithFlags(CUgraphExec *phGraphExec, CUgraph hGraph, unsigned long long flags) {
  VGRE_HOST_ACCESS();
  // uploading needs the stream of cuGraphInstantiateWithParams
  if (flags & vgre::core::kGraphUpload) return CUDA_ERROR_INVALID_VALUE;
  return toCU(api().graphInstantiate(phGraphExec, hGraph, flags));
}

CUresult cuGraphInstantiateWithParams(CUgraphExec *phGraphExec, CUgraph hGraph, CUDA_GRAPH_INSTANTIATE_PARAMS *params) {
  VGRE_HOST_ACCESS();
  if (!params) return CUDA_ERROR_INVALID_VALUE;
  vgre::core::GraphInstantiateInfo info;
  auto err = api().graphInstantiate(phGraphExec, hGraph, params->flags, &info);
  if (!err && (params->flags & vgre::core::kGraphUpload)) err = api().graphUpload(*phGraphExec, params->hUploadStream);
  params->result_out = static_cast<int>(info.result);
  params->hErrNode_out = info.errorNode;
  return toCU(err);
}

CUresult cuGraphInstantiate_v2(CUgraphExec *phGraphExec, CUgraph hGraph, CUgraphNode *phErrorNode, char *logBuffer, size_t bufferSize) {
  VGRE_HOST_ACCESS();
  vgre::core::GraphInstantiateInfo info;
  const auto err = api().graphInstantiate(phGraphExec, hGraph, 0, &info);
  if (phErrorNode) *phErrorNode = info.errorNode;
  if (logBuffer && bufferSize)
    std::snprintf(logBuffer, bufferSize, "%s", !err ? "" : info.errorNode ? "A node cannot be launched as it is" : "The graph cannot be launched");
  return toCU(err);
}

CUresult cuGraphInstantiate(CUgraphExec *phGraphExec, CUgraph hGraph, CUgraphNode *phErrorNode, char *logBuffer, size_t bufferSize) {
  VGRE_HOST_ACCESS();
  return cuGraphInstantiate_v2(phGraphExec, hGraph, phErrorNode, logBuffer, bufferSize);
}

CUresult cuGraphExecGetFlags(CUgraphExec hGraphExec, unsigned long long *flags) {
  VGRE_HOST_ACCESS();
  return toCU(api().graphExecGetFlags(hGraphExec, flags));
}

CUresult cuGraphExecUpdate_v2(CUgraphExec hGraphExec, CUgraph hGraph, CUgraphExecUpdateResultInfo *resultInfo) {
  VGRE_HOST_ACCESS();
  vgre::core::GraphUpdateInfo info;
  const auto err = api().graphExecUpdate(hGraphExec, hGraph, &info);
  if (resultInfo) *resultInfo = {static_cast<int>(info.result), info.errorNode, info.errorFromNode};
  return toCU(err);
}

CUresult cuGraphExecUpdate(CUgraphExec hGraphExec, CUgraph hGraph, CUgraphNode *hErrorNode_out, int *updateResult_out) {
  VGRE_HOST_ACCESS();
  CUgraphExecUpdateResultInfo info{};
  const auto err = cuGraphExecUpdate_v2(hGraphExec, hGraph, &info);
  if (hErrorNode_out) *hErrorNode_out = info.errorNode;
  if (updateResult_out) *updateResult_out = info.result;
  return err;
}

CUresult cuGraphUpload(CUgraphExec hGraphExec, CUstream hStream) {
  VGRE_HOST_ACCESS();
  return toCU(api().graphUpload(hGraphExec, hStream));
}

CUresult cuGraphLaunch(CUgraphExec hGraphExec, CUstream hStream) {
  return toCU(api().graphLaunch(hGraphExec, hStream));
}

CUresult cuGraphExecDestroy(CUgraphExec hGraphExec) {
  VGRE_HOST_ACCESS();
  return toCU(api().graphExecDestroy(hGraphExec));
}

CUresult cuGraphNodeSetEnabled(CUgraphExec hGraphExec, CUgraphNode hNode, unsigned int isEnabled) {
  VGRE_HOST_ACCESS();
  return toCU(api().graphNodeSetEnabled(hGraphExec, hNode, isEnabled));
}

CUresult cuGraphNodeGetEnabled(CUgraphExec hGraphExec, CUgraphNode hNode, unsigned int *isEnabled) {
  VGRE_HOST_ACCESS();
  return toCU(api().graphNodeGetEnabled(hGraphExec, hNode, isEnabled));
}

// ── Nodes of every type ──────────────────────────────────────────────────────

CUresult cuGraphAddNode_v2(CUgraphNode *phGraphNode, CUgraph hGraph, const CUgraphNode *deps, const CUgraphEdgeData *edges,
                           size_t numDeps, CUgraphNodeParams *params) {
  VGRE_HOST_ACCESS();
  if (!params) return CUDA_ERROR_INVALID_VALUE;
  if (params->type == 10) return toCU(api().graphAddAllocation(phGraphNode, hGraph, deps, edges, numDeps, &params->alloc));
  if (params->type == 13) {
    auto &c = params->conditional;
    if (auto err = validContext(c.ctx)) return err;
    return toCU(api().graphAddConditional(phGraphNode, hGraph, deps, edges, numDeps, c.handle, c.type, c.size, &c.phGraph_out));
  }
  GraphNode node;
  if (auto err = nodeOf(params, node)) return err;
  const bool child = params->type == 4;
  if (child && (params->graph.ownership < 0 || params->graph.ownership > 1)) return CUDA_ERROR_INVALID_VALUE;
  return toCU(api().graphAddNode(phGraphNode, hGraph, deps, edges, numDeps, std::move(node), child && params->graph.ownership == 1));
}

CUresult cuGraphAddNode(CUgraphNode *phGraphNode, CUgraph hGraph, const CUgraphNode *deps, size_t numDeps, CUgraphNodeParams *params) {
  VGRE_HOST_ACCESS();
  return cuGraphAddNode_v2(phGraphNode, hGraph, deps, nullptr, numDeps, params);
}

CUresult cuGraphNodeSetParams(CUgraphNode hNode, CUgraphNodeParams *params) {
  VGRE_HOST_ACCESS();
  GraphNode node;
  return set(nodeOf(params, node), hNode, node);
}

CUresult cuGraphExecNodeSetParams(CUgraphExec hGraphExec, CUgraphNode hNode, CUgraphNodeParams *params) {
  VGRE_HOST_ACCESS();
  GraphNode node;
  return set(nodeOf(params, node), hGraphExec, hNode, node);
}

CUresult cuGraphNodeGetType(CUgraphNode hNode, int *type) {
  VGRE_HOST_ACCESS();
  GraphNode node;
  if (!type) return CUDA_ERROR_INVALID_VALUE;
  if (auto err = api().graphNode(hNode, node)) return toCU(err);
  *type = typeOf(node.type);
  return CUDA_SUCCESS;
}

CUresult cuGraphDestroyNode(CUgraphNode hNode) {
  VGRE_HOST_ACCESS();
  return toCU(api().graphDestroyNode(hNode));
}

CUresult cuGraphNodeFindInClone(CUgraphNode *phNode, CUgraphNode hOriginalNode, CUgraph hClonedGraph) {
  VGRE_HOST_ACCESS();
  return toCU(api().graphNodeFindInClone(phNode, hOriginalNode, hClonedGraph));
}

CUresult cuGraphGetNodes(CUgraph hGraph, CUgraphNode *nodes, size_t *numNodes) {
  VGRE_HOST_ACCESS();
  return toCU(api().graphGetNodes(hGraph, nodes, numNodes));
}

CUresult cuGraphGetRootNodes(CUgraph hGraph, CUgraphNode *rootNodes, size_t *numRootNodes) {
  VGRE_HOST_ACCESS();
  return toCU(api().graphGetNodes(hGraph, rootNodes, numRootNodes, true));
}

CUresult cuGraphGetEdges_v2(CUgraph hGraph, CUgraphNode *from, CUgraphNode *to, CUgraphEdgeData *edgeData, size_t *numEdges) {
  VGRE_HOST_ACCESS();
  return toCU(api().graphGetEdges(hGraph, from, to, edgeData, numEdges));
}

CUresult cuGraphGetEdges(CUgraph hGraph, CUgraphNode *from, CUgraphNode *to, size_t *numEdges) {
  VGRE_HOST_ACCESS();
  return toCU(api().graphGetEdges(hGraph, from, to, nullptr, numEdges));
}

CUresult cuGraphNodeGetDependencies_v2(CUgraphNode hNode, CUgraphNode *nodes, CUgraphEdgeData *edgeData, size_t *count) {
  VGRE_HOST_ACCESS();
  return toCU(api().graphNodeGetDependencies(hNode, nodes, edgeData, count));
}

CUresult cuGraphNodeGetDependencies(CUgraphNode hNode, CUgraphNode *nodes, size_t *count) {
  VGRE_HOST_ACCESS();
  return toCU(api().graphNodeGetDependencies(hNode, nodes, nullptr, count));
}

CUresult cuGraphNodeGetDependentNodes_v2(CUgraphNode hNode, CUgraphNode *nodes, CUgraphEdgeData *edgeData, size_t *count) {
  VGRE_HOST_ACCESS();
  return toCU(api().graphNodeGetDependentNodes(hNode, nodes, edgeData, count));
}

CUresult cuGraphNodeGetDependentNodes(CUgraphNode hNode, CUgraphNode *nodes, size_t *count) {
  VGRE_HOST_ACCESS();
  return toCU(api().graphNodeGetDependentNodes(hNode, nodes, nullptr, count));
}

CUresult cuGraphAddDependencies_v2(CUgraph hGraph, const CUgraphNode *from, const CUgraphNode *to, const CUgraphEdgeData *edgeData,
                                   size_t count) {
  VGRE_HOST_ACCESS();
  return toCU(api().graphAddDependencies(hGraph, from, to, edgeData, count));
}

CUresult cuGraphAddDependencies(CUgraph hGraph, const CUgraphNode *from, const CUgraphNode *to, size_t count) {
  VGRE_HOST_ACCESS();
  return toCU(api().graphAddDependencies(hGraph, from, to, nullptr, count));
}

CUresult cuGraphRemoveDependencies_v2(CUgraph hGraph, const CUgraphNode *from, const CUgraphNode *to, const CUgraphEdgeData *edgeData,
                                   size_t count) {
  VGRE_HOST_ACCESS();
  return toCU(api().graphRemoveDependencies(hGraph, from, to, edgeData, count));
}

CUresult cuGraphRemoveDependencies(CUgraph hGraph, const CUgraphNode *from, const CUgraphNode *to, size_t count) {
  VGRE_HOST_ACCESS();
  return toCU(api().graphRemoveDependencies(hGraph, from, to, nullptr, count));
}

// ── Kernels ────────────────────────────────────────────────────────────────────

CUresult cuGraphAddKernelNode_v2(CUgraphNode *phGraphNode, CUgraph hGraph, const CUgraphNode *deps, size_t numDeps,
    const CUDA_KERNEL_NODE_PARAMS *params) {
  VGRE_HOST_ACCESS();
  GraphNode node;
  return add(kernelNode(params, node), phGraphNode, hGraph, deps, numDeps, node);
}

CUresult cuGraphKernelNodeSetParams_v2(CUgraphNode hNode, const CUDA_KERNEL_NODE_PARAMS *params) {
  VGRE_HOST_ACCESS();
  GraphNode node;
  return set(kernelNode(params, node), hNode, node);
}

CUresult cuGraphExecKernelNodeSetParams_v2(CUgraphExec hGraphExec, CUgraphNode hNode, const CUDA_KERNEL_NODE_PARAMS *params) {
  VGRE_HOST_ACCESS();
  GraphNode node;
  return set(kernelNode(params, node), hGraphExec, hNode, node);
}

CUresult cuGraphKernelNodeGetParams_v2(CUgraphNode hNode, CUDA_KERNEL_NODE_PARAMS *params) {
  VGRE_HOST_ACCESS();
  GraphNode node;
  void **arguments = nullptr;
  if (auto err = get(hNode, GraphNodeType::KERNEL, params, node)) return err;
  if (auto err = api().kernelNodeArguments(hNode, arguments)) return toCU(err);
  params->v1 = {node.kernelId, node.gridDim.x, node.gridDim.y, node.gridDim.z, node.blockDim.x, node.blockDim.y, node.blockDim.z,
             static_cast<unsigned int>(node.sharedMemBytes), arguments, nullptr};
  params->kern = nullptr;
  params->ctx = api().currentContext();
  return CUDA_SUCCESS;
}

CUresult cuGraphAddKernelNode(CUgraphNode *phGraphNode, CUgraph hGraph, const CUgraphNode *deps, size_t numDeps,
    const CUDA_KERNEL_NODE_PARAMS_v1 *params) {
  VGRE_HOST_ACCESS();
  GraphNode node;
  return add(kernelNode(params, node), phGraphNode, hGraph, deps, numDeps, node);
}

CUresult cuGraphKernelNodeSetParams(CUgraphNode hNode, const CUDA_KERNEL_NODE_PARAMS_v1 *params) {
  VGRE_HOST_ACCESS();
  GraphNode node;
  return set(kernelNode(params, node), hNode, node);
}

CUresult cuGraphExecKernelNodeSetParams(CUgraphExec hGraphExec, CUgraphNode hNode, const CUDA_KERNEL_NODE_PARAMS_v1 *params) {
  VGRE_HOST_ACCESS();
  GraphNode node;
  return set(kernelNode(params, node), hGraphExec, hNode, node);
}

CUresult cuGraphKernelNodeGetParams(CUgraphNode hNode, CUDA_KERNEL_NODE_PARAMS_v1 *params) {
  VGRE_HOST_ACCESS();
  GraphNode node;
  void **arguments = nullptr;
  if (auto err = get(hNode, GraphNodeType::KERNEL, params, node)) return err;
  if (auto err = api().kernelNodeArguments(hNode, arguments)) return toCU(err);
  *params = {node.kernelId, node.gridDim.x, node.gridDim.y, node.gridDim.z, node.blockDim.x, node.blockDim.y, node.blockDim.z,
             static_cast<unsigned int>(node.sharedMemBytes), arguments, nullptr};
  return CUDA_SUCCESS;
}

CUresult cuGraphKernelNodeCopyAttributes(CUgraphNode dst, CUgraphNode src) {
  VGRE_HOST_ACCESS();
  return toCU(api().kernelNodeCopyAttributes(dst, src));
}

CUresult cuGraphKernelNodeGetAttribute(CUgraphNode hNode, int attr, void *value_out) {
  VGRE_HOST_ACCESS();
  return value_out ? toCU(api().kernelNodeAttribute(hNode, attr, nullptr, value_out)) : CUDA_ERROR_INVALID_VALUE;
}

CUresult cuGraphKernelNodeSetAttribute(CUgraphNode hNode, int attr, const void *value) {
  VGRE_HOST_ACCESS();
  return value ? toCU(api().kernelNodeAttribute(hNode, attr, value, nullptr)) : CUDA_ERROR_INVALID_VALUE;
}

// ── Copies and fills ───────────────────────────────────────────────────────────

CUresult cuGraphAddMemcpyNode(CUgraphNode *phGraphNode, CUgraph hGraph, const CUgraphNode *deps, size_t numDeps,
    const CUDA_MEMCPY3D *params, CUcontext ctx) {
  VGRE_HOST_ACCESS();
  GraphNode node;
  return add(copyNode(params, ctx, node), phGraphNode, hGraph, deps, numDeps, node);
}

CUresult cuGraphMemcpyNodeSetParams(CUgraphNode hNode, const CUDA_MEMCPY3D *params) {
  VGRE_HOST_ACCESS();
  GraphNode node;
  return set(copyNode(params, nullptr, node), hNode, node);
}

CUresult cuGraphExecMemcpyNodeSetParams(CUgraphExec hGraphExec, CUgraphNode hNode, const CUDA_MEMCPY3D *params, CUcontext ctx) {
  VGRE_HOST_ACCESS();
  GraphNode node;
  return set(copyNode(params, ctx, node), hGraphExec, hNode, node);
}

CUresult cuGraphMemcpyNodeGetParams(CUgraphNode hNode, CUDA_MEMCPY3D *params) {
  VGRE_HOST_ACCESS();
  GraphNode node;
  if (auto err = get(hNode, GraphNodeType::MEMCPY, params, node)) return err;
  *params = vgreDriverCopy(api().copyNodeParams(node));
  return CUDA_SUCCESS;
}

CUresult cuGraphAddMemsetNode(CUgraphNode *phGraphNode, CUgraph hGraph, const CUgraphNode *deps, size_t numDeps,
    const CUDA_MEMSET_NODE_PARAMS *params, CUcontext ctx) {
  VGRE_HOST_ACCESS();
  GraphNode node;
  return add(memsetNode(params, ctx, node), phGraphNode, hGraph, deps, numDeps, node);
}

CUresult cuGraphMemsetNodeSetParams(CUgraphNode hNode, const CUDA_MEMSET_NODE_PARAMS *params) {
  VGRE_HOST_ACCESS();
  GraphNode node;
  return set(memsetNode(params, nullptr, node), hNode, node);
}

CUresult cuGraphExecMemsetNodeSetParams(CUgraphExec hGraphExec, CUgraphNode hNode, const CUDA_MEMSET_NODE_PARAMS *params, CUcontext ctx) {
  VGRE_HOST_ACCESS();
  GraphNode node;
  return set(memsetNode(params, ctx, node), hGraphExec, hNode, node);
}

CUresult cuGraphMemsetNodeGetParams(CUgraphNode hNode, CUDA_MEMSET_NODE_PARAMS *params) {
  VGRE_HOST_ACCESS();
  GraphNode node;
  if (auto err = get(hNode, GraphNodeType::MEMSET, params, node)) return err;
  *params = {node.dst, node.memsetPitch, node.memsetValue, node.memsetElement, node.memsetWidth, node.memsetHeight};
  return CUDA_SUCCESS;
}

// ── Host functions, graphs, events ─────────────────────────────────────────────

CUresult cuGraphAddHostNode(CUgraphNode *phGraphNode, CUgraph hGraph, const CUgraphNode *deps, size_t numDeps,
    const CUDA_HOST_NODE_PARAMS *params) {
  VGRE_HOST_ACCESS();
  GraphNode node;
  return add(hostNode(params, node), phGraphNode, hGraph, deps, numDeps, node);
}

CUresult cuGraphHostNodeSetParams(CUgraphNode hNode, const CUDA_HOST_NODE_PARAMS *params) {
  VGRE_HOST_ACCESS();
  GraphNode node;
  return set(hostNode(params, node), hNode, node);
}

CUresult cuGraphExecHostNodeSetParams(CUgraphExec hGraphExec, CUgraphNode hNode, const CUDA_HOST_NODE_PARAMS *params) {
  VGRE_HOST_ACCESS();
  GraphNode node;
  return set(hostNode(params, node), hGraphExec, hNode, node);
}

CUresult cuGraphHostNodeGetParams(CUgraphNode hNode, CUDA_HOST_NODE_PARAMS *params) {
  VGRE_HOST_ACCESS();
  GraphNode node;
  if (auto err = get(hNode, GraphNodeType::HOST, params, node)) return err;
  *params = {node.hostFn, node.hostUserData};
  return CUDA_SUCCESS;
}

CUresult cuGraphAddChildGraphNode(CUgraphNode *phGraphNode, CUgraph hGraph, const CUgraphNode *deps, size_t numDeps,
    CUgraph childGraph) {
  VGRE_HOST_ACCESS();
  GraphNode node;
  return add(childNode(childGraph, node), phGraphNode, hGraph, deps, numDeps, node);
}

CUresult cuGraphExecChildGraphNodeSetParams(CUgraphExec hGraphExec, CUgraphNode hNode, CUgraph childGraph) {
  VGRE_HOST_ACCESS();
  GraphNode node;
  return set(childNode(childGraph, node), hGraphExec, hNode, node);
}

CUresult cuGraphChildGraphNodeGetGraph(CUgraphNode hNode, CUgraph *phGraph) {
  VGRE_HOST_ACCESS();
  GraphNode node;
  if (auto err = get(hNode, GraphNodeType::CHILD, phGraph, node)) return err;
  *phGraph = node.bodies[0]->id;
  return CUDA_SUCCESS;
}

CUresult cuGraphAddEmptyNode(CUgraphNode *phGraphNode, CUgraph hGraph, const CUgraphNode *deps, size_t numDeps) {
  VGRE_HOST_ACCESS();
  GraphNode node;
  return add(CUDA_SUCCESS, phGraphNode, hGraph, deps, numDeps, node);
}

CUresult cuGraphAddEventRecordNode(CUgraphNode *phGraphNode, CUgraph hGraph, const CUgraphNode *deps, size_t numDeps,
    CUevent event) {
  VGRE_HOST_ACCESS();
  GraphNode node;
  return add(eventNode(GraphNodeType::EVENT_RECORD, event, node), phGraphNode, hGraph, deps, numDeps, node);
}

CUresult cuGraphEventRecordNodeSetEvent(CUgraphNode hNode, CUevent event) {
  VGRE_HOST_ACCESS();
  GraphNode node;
  return set(eventNode(GraphNodeType::EVENT_RECORD, event, node), hNode, node);
}

CUresult cuGraphExecEventRecordNodeSetEvent(CUgraphExec hGraphExec, CUgraphNode hNode, CUevent event) {
  VGRE_HOST_ACCESS();
  GraphNode node;
  return set(eventNode(GraphNodeType::EVENT_RECORD, event, node), hGraphExec, hNode, node);
}

CUresult cuGraphEventRecordNodeGetEvent(CUgraphNode hNode, CUevent *event_out) {
  VGRE_HOST_ACCESS();
  GraphNode node;
  if (auto err = get(hNode, GraphNodeType::EVENT_RECORD, event_out, node)) return err;
  *event_out = static_cast<CUevent>(node.eventHandle);
  return CUDA_SUCCESS;
}

CUresult cuGraphAddEventWaitNode(CUgraphNode *phGraphNode, CUgraph hGraph, const CUgraphNode *deps, size_t numDeps,
    CUevent event) {
  VGRE_HOST_ACCESS();
  GraphNode node;
  return add(eventNode(GraphNodeType::EVENT_WAIT, event, node), phGraphNode, hGraph, deps, numDeps, node);
}

CUresult cuGraphEventWaitNodeSetEvent(CUgraphNode hNode, CUevent event) {
  VGRE_HOST_ACCESS();
  GraphNode node;
  return set(eventNode(GraphNodeType::EVENT_WAIT, event, node), hNode, node);
}

CUresult cuGraphExecEventWaitNodeSetEvent(CUgraphExec hGraphExec, CUgraphNode hNode, CUevent event) {
  VGRE_HOST_ACCESS();
  GraphNode node;
  return set(eventNode(GraphNodeType::EVENT_WAIT, event, node), hGraphExec, hNode, node);
}

CUresult cuGraphEventWaitNodeGetEvent(CUgraphNode hNode, CUevent *event_out) {
  VGRE_HOST_ACCESS();
  GraphNode node;
  if (auto err = get(hNode, GraphNodeType::EVENT_WAIT, event_out, node)) return err;
  *event_out = static_cast<CUevent>(node.eventHandle);
  return CUDA_SUCCESS;
}

// ── Semaphores and memory operations ─────────────────────────────────────────

CUresult cuGraphAddExternalSemaphoresSignalNode(CUgraphNode *phGraphNode, CUgraph hGraph, const CUgraphNode *deps, size_t numDeps,
    const CUDA_EXT_SEM_NODE_PARAMS *params) {
  VGRE_HOST_ACCESS();
  GraphNode node;
  return add(semaphoreNode(GraphNodeType::SEMAPHORE_SIGNAL, params, node), phGraphNode, hGraph, deps, numDeps, node);
}

CUresult cuGraphExternalSemaphoresSignalNodeSetParams(CUgraphNode hNode, const CUDA_EXT_SEM_NODE_PARAMS *params) {
  VGRE_HOST_ACCESS();
  GraphNode node;
  return set(semaphoreNode(GraphNodeType::SEMAPHORE_SIGNAL, params, node), hNode, node);
}

CUresult cuGraphExecExternalSemaphoresSignalNodeSetParams(CUgraphExec hGraphExec, CUgraphNode hNode, const CUDA_EXT_SEM_NODE_PARAMS *params) {
  VGRE_HOST_ACCESS();
  GraphNode node;
  return set(semaphoreNode(GraphNodeType::SEMAPHORE_SIGNAL, params, node), hGraphExec, hNode, node);
}

CUresult cuGraphExternalSemaphoresSignalNodeGetParams(CUgraphNode hNode, CUDA_EXT_SEM_NODE_PARAMS *params_out) {
  VGRE_HOST_ACCESS();
  return toCU(api().semaphoreNodeParams(hNode, GraphNodeType::SEMAPHORE_SIGNAL, params_out));
}

CUresult cuGraphAddExternalSemaphoresWaitNode(CUgraphNode *phGraphNode, CUgraph hGraph, const CUgraphNode *deps, size_t numDeps,
    const CUDA_EXT_SEM_NODE_PARAMS *params) {
  VGRE_HOST_ACCESS();
  GraphNode node;
  return add(semaphoreNode(GraphNodeType::SEMAPHORE_WAIT, params, node), phGraphNode, hGraph, deps, numDeps, node);
}

CUresult cuGraphExternalSemaphoresWaitNodeSetParams(CUgraphNode hNode, const CUDA_EXT_SEM_NODE_PARAMS *params) {
  VGRE_HOST_ACCESS();
  GraphNode node;
  return set(semaphoreNode(GraphNodeType::SEMAPHORE_WAIT, params, node), hNode, node);
}

CUresult cuGraphExecExternalSemaphoresWaitNodeSetParams(CUgraphExec hGraphExec, CUgraphNode hNode, const CUDA_EXT_SEM_NODE_PARAMS *params) {
  VGRE_HOST_ACCESS();
  GraphNode node;
  return set(semaphoreNode(GraphNodeType::SEMAPHORE_WAIT, params, node), hGraphExec, hNode, node);
}

CUresult cuGraphExternalSemaphoresWaitNodeGetParams(CUgraphNode hNode, CUDA_EXT_SEM_NODE_PARAMS *params_out) {
  VGRE_HOST_ACCESS();
  return toCU(api().semaphoreNodeParams(hNode, GraphNodeType::SEMAPHORE_WAIT, params_out));
}

CUresult cuGraphAddBatchMemOpNode(CUgraphNode *phGraphNode, CUgraph hGraph, const CUgraphNode *deps, size_t numDeps,
    const CUDA_BATCH_MEM_OP_NODE_PARAMS *params) {
  VGRE_HOST_ACCESS();
  GraphNode node;
  return add(vgreBatchMemOpNode(params, node), phGraphNode, hGraph, deps, numDeps, node);
}

CUresult cuGraphBatchMemOpNodeSetParams(CUgraphNode hNode, const CUDA_BATCH_MEM_OP_NODE_PARAMS *params) {
  VGRE_HOST_ACCESS();
  GraphNode node;
  return set(vgreBatchMemOpNode(params, node), hNode, node);
}

CUresult cuGraphExecBatchMemOpNodeSetParams(CUgraphExec hGraphExec, CUgraphNode hNode, const CUDA_BATCH_MEM_OP_NODE_PARAMS *params) {
  VGRE_HOST_ACCESS();
  GraphNode node;
  return set(vgreBatchMemOpNode(params, node), hGraphExec, hNode, node);
}

CUresult cuGraphBatchMemOpNodeGetParams(CUgraphNode hNode, CUDA_BATCH_MEM_OP_NODE_PARAMS *params_out) {
  VGRE_HOST_ACCESS();
  GraphNode node;
  if (auto err = get(hNode, GraphNodeType::BATCH_MEM_OP, params_out, node)) return err;
  return vgreBatchMemOpNodeParams(node, *params_out);
}

// ── Memory, conditions, user objects ─────────────────────────────────────────

CUresult cuGraphAddMemAllocNode(CUgraphNode *phGraphNode, CUgraph hGraph, const CUgraphNode *deps, size_t numDeps,
    CUDA_MEM_ALLOC_NODE_PARAMS *params) {
  VGRE_HOST_ACCESS();
  return toCU(api().graphAddAllocation(phGraphNode, hGraph, deps, nullptr, numDeps, params));
}

CUresult cuGraphMemAllocNodeGetParams(CUgraphNode hNode, CUDA_MEM_ALLOC_NODE_PARAMS *params_out) {
  VGRE_HOST_ACCESS();
  return toCU(api().graphAllocation(hNode, params_out));
}

CUresult cuGraphAddMemFreeNode(CUgraphNode *phGraphNode, CUgraph hGraph, const CUgraphNode *deps, size_t numDeps,
    CUdeviceptr dptr) {
  VGRE_HOST_ACCESS();
  return toCU(api().graphAddFree(phGraphNode, hGraph, deps, nullptr, numDeps, dptr));
}

CUresult cuGraphMemFreeNodeGetParams(CUgraphNode hNode, CUdeviceptr *dptr_out) {
  VGRE_HOST_ACCESS();
  GraphNode node;
  if (auto err = get(hNode, GraphNodeType::MEMFREE, dptr_out, node)) return err;
  *dptr_out = node.dst;
  return CUDA_SUCCESS;
}

CUresult cuGraphConditionalHandleCreate(CUgraphConditionalHandle *pHandle_out, CUgraph hGraph, CUcontext ctx,
    unsigned int defaultLaunchValue, unsigned int flags) {
  VGRE_HOST_ACCESS();
  if (auto err = validContext(ctx)) return err;
  return toCU(api().graphConditionalHandle(pHandle_out, hGraph, defaultLaunchValue, flags));
}

CUresult cuUserObjectCreate(CUuserObject *object_out, void *ptr, void (*destroy)(void *), unsigned int initialRefcount,
                            unsigned int flags) {
  VGRE_HOST_ACCESS();
  return toCU(api().userObjectCreate(object_out, ptr, destroy, initialRefcount, flags));
}

CUresult cuUserObjectRetain(CUuserObject object, unsigned int count) {
  VGRE_HOST_ACCESS();
  return toCU(api().userObjectRetain(object, count));
}

CUresult cuUserObjectRelease(CUuserObject object, unsigned int count) {
  VGRE_HOST_ACCESS();
  return toCU(api().userObjectRelease(object, count));
}

CUresult cuGraphRetainUserObject(CUgraph graph, CUuserObject object, unsigned int count, unsigned int flags) {
  VGRE_HOST_ACCESS();
  return toCU(api().graphRetainUserObject(graph, object, count, flags));
}

CUresult cuGraphReleaseUserObject(CUgraph graph, CUuserObject object, unsigned int count) {
  VGRE_HOST_ACCESS();
  return toCU(api().graphReleaseUserObject(graph, object, count));
}

// ── Stream capture ───────────────────────────────────────────────────────────

CUresult cuStreamBeginCapture_v2(CUstream hStream, int mode) {
  return toCU(api().streamBeginCapture(hStream, mode));
}

CUresult cuStreamBeginCapture(CUstream hStream) {
  return cuStreamBeginCapture_v2(hStream, 0);
}

CUresult cuStreamBeginCaptureToGraph(CUstream hStream, CUgraph hGraph, const CUgraphNode *deps, const CUgraphEdgeData *edges,
                                     size_t numDeps, int mode) {
  return toCU(api().streamBeginCaptureToGraph(hStream, hGraph, deps, edges, numDeps, mode));
}

CUresult cuStreamEndCapture(CUstream hStream, CUgraph *phGraph) {
  return toCU(api().streamEndCapture(hStream, phGraph));
}

CUresult cuThreadExchangeStreamCaptureMode(int *mode) {
  return toCU(api().exchangeCaptureMode(mode));
}

CUresult cuStreamIsCapturing(CUstream hStream, int *captureStatus) {
  return toCU(api().streamCaptureInfo(hStream, captureStatus));
}

CUresult cuStreamGetCaptureInfo_v3(CUstream hStream, int *status, unsigned long long *id, CUgraph *graph, const CUgraphNode **deps,
                                   const CUgraphEdgeData **edges, size_t *numDeps) {
  return toCU(api().streamCaptureInfo(hStream, status, id, graph, deps, edges, numDeps));
}

CUresult cuStreamGetCaptureInfo_v2(CUstream hStream, int *status, unsigned long long *id, CUgraph *graph, const CUgraphNode **deps,
                                   size_t *numDeps) {
  return toCU(api().streamCaptureInfo(hStream, status, id, graph, deps, nullptr, numDeps));
}

CUresult cuStreamGetCaptureInfo(CUstream hStream, int *status, unsigned long long *id) {
  return toCU(api().streamCaptureInfo(hStream, status, id));
}

CUresult cuStreamUpdateCaptureDependencies_v2(CUstream hStream, CUgraphNode *deps, const CUgraphEdgeData *edges, size_t numDeps,
                                              unsigned int flags) {
  return toCU(api().streamUpdateCaptureDependencies(hStream, deps, edges, numDeps, flags));
}

CUresult cuStreamUpdateCaptureDependencies(CUstream hStream, CUgraphNode *deps, size_t numDeps, unsigned int flags) {
  return toCU(api().streamUpdateCaptureDependencies(hStream, deps, nullptr, numDeps, flags));
}

} // extern "C"
