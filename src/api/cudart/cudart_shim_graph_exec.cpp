/**
 * VGRE CUDART Shim — Graph Exec Mutation & Instantiation (P1.18)
 *
 * Template graph node param setters:
 *   cudaGraphKernelNodeSetParams, cudaGraphMemsetNodeSetParams,
 *   cudaGraphHostNodeSetParams
 *
 * Executable graph (exec) mutation — operates on the deep-cloned working copy
 * that GraphManager::instantiate() creates so the template graph is unchanged:
 *   cudaGraphExecKernelNodeSetParams, cudaGraphExecMemcpyNodeSetParams,
 *   cudaGraphExecMemsetNodeSetParams, cudaGraphExecHostNodeSetParams,
 *   cudaGraphExecChildGraphNodeSetParams,
 *   cudaGraphExecEventRecordNodeSetEvent, cudaGraphExecEventWaitNodeSetEvent
 *
 * Exec-level state:
 *   cudaGraphNodeSetEnabled / GetEnabled, cudaGraphExecGetFlags
 *   cudaGraphExecNodeSetParams (generic type-dispatch)
 *
 * Instantiation and upload:
 *   cudaGraphInstantiateWithFlags, cudaGraphUpload
 */

#include "vgre/core/device_residency.h"
#include "cudart_graph_internal.h"

extern "C" {

// ── Template-graph node param setters ────────────────────────────────────────

cudaError_t cudaGraphKernelNodeSetParams(
        cudaGraphNode_t node, cudaGraph_t graph,
        const cudaKernelNodeParams *pNodeParams) {
  VGRE_HOST_ACCESS();
    if (!pNodeParams || !pNodeParams->func) return recordError(cudaErrorInvalidValue);
    if (!RE().isInitialized()) return recordError(cudaErrorNotInitialized);

    std::string kname = vgre_lookup_kernel_name(pNodeParams->func);
    std::string ksrc  = vgre_lookup_kernel_source(pNodeParams->func);
    if (kname.empty()) return recordError(cudaErrorInvalidDeviceFunction);

    vgre::KernelId kid = 0;
    RE().registerKernel(kname, ksrc, kid);
    std::vector<vgre::ArgType> argTypes;
    RE().getKernelArgTypes(kid, argTypes);

    return recordError(RE().graphKernelNodeSetParams(
        static_cast<vgre::GraphId>(graph), node,
        pNodeParams->kernelParams, argTypes)
        == vgre::VGREResult::SUCCESS ? cudaSuccess : cudaErrorInvalidValue);
}

cudaError_t cudaGraphMemsetNodeSetParams(
        cudaGraphNode_t node, cudaGraph_t graph,
        const cudaMemsetParams *pNodeParams) {
  VGRE_HOST_ACCESS();
    if (!pNodeParams || !pNodeParams->dst) return recordError(cudaErrorInvalidValue);
    if (!RE().isInitialized()) return recordError(cudaErrorNotInitialized);

    return recordError(RE().graphMemsetNodeSetParams(
        static_cast<vgre::GraphId>(graph), node,
        pNodeParams->dst,
        static_cast<int>(pNodeParams->value & 0xFF),
        pNodeParams->pitch, pNodeParams->width, pNodeParams->height, 1)
        == vgre::VGREResult::SUCCESS ? cudaSuccess : cudaErrorInvalidValue);
}

cudaError_t cudaGraphHostNodeSetParams(
        cudaGraphNode_t node, cudaGraph_t graph,
        const cudaHostNodeParams *pNodeParams) {
  VGRE_HOST_ACCESS();
    if (!pNodeParams || !pNodeParams->fn) return recordError(cudaErrorInvalidValue);
    if (!RE().isInitialized()) return recordError(cudaErrorNotInitialized);

    return recordError(RE().graphHostNodeSetParams(
        static_cast<vgre::GraphId>(graph), node,
        pNodeParams->fn, pNodeParams->userData)
        == vgre::VGREResult::SUCCESS ? cudaSuccess : cudaErrorInvalidValue);
}

// ── Exec-level kernel mutation ────────────────────────────────────────────────

cudaError_t cudaGraphExecKernelNodeSetParams(
        cudaGraphExec_t graphExec, cudaGraphNode_t node,
        const cudaKernelNodeParams *pNodeParams) {
  VGRE_HOST_ACCESS();
    if (!pNodeParams || !pNodeParams->func) return recordError(cudaErrorInvalidValue);
    if (!RE().isInitialized()) return recordError(cudaErrorNotInitialized);

    std::string kname = vgre_lookup_kernel_name(pNodeParams->func);
    std::string ksrc  = vgre_lookup_kernel_source(pNodeParams->func);
    if (kname.empty()) return recordError(cudaErrorInvalidDeviceFunction);

    vgre::KernelId kid = 0;
    RE().registerKernel(kname, ksrc, kid);
    std::vector<vgre::ArgType> argTypes;
    RE().getKernelArgTypes(kid, argTypes);

    return recordError(RE().graphExecKernelNodeSetParams(
        static_cast<vgre::GraphExecId>(graphExec), node,
        pNodeParams->kernelParams, argTypes)
        == vgre::VGREResult::SUCCESS ? cudaSuccess : cudaErrorInvalidValue);
}

cudaError_t cudaGraphExecMemcpyNodeSetParams(
        cudaGraphExec_t graphExec, cudaGraphNode_t node,
        const cudaMemcpy3DParms *pNodeParams) {
  VGRE_HOST_ACCESS();
    if (!pNodeParams) return recordError(cudaErrorInvalidValue);
    if (!RE().isInitialized()) return recordError(cudaErrorNotInitialized);

    return recordError(CUDAInterceptor::instance().graphExecMemcpyNodeSetParams(graphExec, node, pNodeParams));
}

cudaError_t cudaGraphExecMemsetNodeSetParams(
        cudaGraphExec_t graphExec, cudaGraphNode_t node,
        const cudaMemsetParams *pNodeParams) {
  VGRE_HOST_ACCESS();
    if (!pNodeParams || !pNodeParams->dst) return recordError(cudaErrorInvalidValue);
    if (!RE().isInitialized()) return recordError(cudaErrorNotInitialized);

    return recordError(RE().graphExecMemsetNodeSetParams(
        static_cast<vgre::GraphExecId>(graphExec), node,
        pNodeParams->dst,
        static_cast<int>(pNodeParams->value & 0xFF),
        pNodeParams->pitch, pNodeParams->width, pNodeParams->height, 1)
        == vgre::VGREResult::SUCCESS ? cudaSuccess : cudaErrorInvalidValue);
}

cudaError_t cudaGraphExecHostNodeSetParams(
        cudaGraphExec_t graphExec, cudaGraphNode_t node,
        const cudaHostNodeParams *pNodeParams) {
  VGRE_HOST_ACCESS();
    if (!pNodeParams || !pNodeParams->fn) return recordError(cudaErrorInvalidValue);
    if (!RE().isInitialized()) return recordError(cudaErrorNotInitialized);

    return recordError(RE().graphExecHostNodeSetParams(
        static_cast<vgre::GraphExecId>(graphExec), node,
        pNodeParams->fn, pNodeParams->userData)
        == vgre::VGREResult::SUCCESS ? cudaSuccess : cudaErrorInvalidValue);
}

cudaError_t cudaGraphExecChildGraphNodeSetParams(
        cudaGraphExec_t graphExec, cudaGraphNode_t node,
        cudaGraph_t childGraph) {
  VGRE_HOST_ACCESS();
    if (graphExec == 0 || childGraph == 0) return recordError(cudaErrorInvalidValue);
    if (!RE().isInitialized()) return recordError(cudaErrorNotInitialized);

    return recordError(RE().graphExecChildGraphNodeSetParams(
        static_cast<vgre::GraphExecId>(graphExec), node,
        static_cast<vgre::GraphId>(childGraph))
        == vgre::VGREResult::SUCCESS ? cudaSuccess : cudaErrorInvalidValue);
}

cudaError_t cudaGraphExecEventRecordNodeSetEvent(
        cudaGraphExec_t graphExec, cudaGraphNode_t node, cudaEvent_t event) {
  VGRE_HOST_ACCESS();
    if (!event) return recordError(cudaErrorInvalidValue);
    if (!RE().isInitialized()) return recordError(cudaErrorNotInitialized);

    return recordError(RE().graphExecEventRecordNodeSetEvent(
        static_cast<vgre::GraphExecId>(graphExec), node,
        static_cast<void *>(event))
        == vgre::VGREResult::SUCCESS ? cudaSuccess : cudaErrorInvalidValue);
}

cudaError_t cudaGraphExecEventWaitNodeSetEvent(
        cudaGraphExec_t graphExec, cudaGraphNode_t node, cudaEvent_t event) {
  VGRE_HOST_ACCESS();
    if (!event) return recordError(cudaErrorInvalidValue);
    if (!RE().isInitialized()) return recordError(cudaErrorNotInitialized);

    return recordError(RE().graphExecEventWaitNodeSetEvent(
        static_cast<vgre::GraphExecId>(graphExec), node,
        static_cast<void *>(event))
        == vgre::VGREResult::SUCCESS ? cudaSuccess : cudaErrorInvalidValue);
}

// ── Exec node enable/disable and flags ───────────────────────────────────────

cudaError_t cudaGraphNodeSetEnabled(
        cudaGraphExec_t graphExec, cudaGraphNode_t node,
        unsigned int isEnabled) {
  VGRE_HOST_ACCESS();
    if (!RE().isInitialized()) return recordError(cudaErrorNotInitialized);
    return recordError(RE().graphNodeSetEnabled(
        static_cast<vgre::GraphExecId>(graphExec), node, isEnabled != 0)
        == vgre::VGREResult::SUCCESS ? cudaSuccess : cudaErrorInvalidValue);
}

cudaError_t cudaGraphNodeGetEnabled(
        cudaGraphExec_t graphExec, cudaGraphNode_t node,
        unsigned int *isEnabled) {
  VGRE_HOST_ACCESS();
    if (!isEnabled) return recordError(cudaErrorInvalidValue);
    if (!RE().isInitialized()) return recordError(cudaErrorNotInitialized);

    bool en = true;
    auto r = RE().graphNodeGetEnabled(
        static_cast<vgre::GraphExecId>(graphExec), node, en);
    if (r != vgre::VGREResult::SUCCESS) return recordError(cudaErrorInvalidValue);
    *isEnabled = en ? 1u : 0u;
    return cudaSuccess;
}

cudaError_t cudaGraphExecGetFlags(
        cudaGraphExec_t graphExec, unsigned int *flags) {
  VGRE_HOST_ACCESS();
    if (!flags) return recordError(cudaErrorInvalidValue);
    if (!RE().isInitialized()) return recordError(cudaErrorNotInitialized);
    return recordError(RE().graphExecGetFlags(
        static_cast<vgre::GraphExecId>(graphExec), *flags)
        == vgre::VGREResult::SUCCESS ? cudaSuccess : cudaErrorInvalidValue);
}

// ── cudaGraphInstantiateWithFlags ─────────────────────────────────────────────

cudaError_t cudaGraphInstantiateWithFlags(
        cudaGraphExec_t *pGraphExec, cudaGraph_t graph,
        unsigned long long flags) {
  VGRE_HOST_ACCESS();
    if (!pGraphExec) return recordError(cudaErrorInvalidValue);
    if (!RE().isInitialized()) return recordError(cudaErrorNotInitialized);

    vgre::GraphExecId execId = 0;
    auto r = RE().graphInstantiate(static_cast<vgre::GraphId>(graph), execId);
    if (r != vgre::VGREResult::SUCCESS) return recordError(cudaErrorInvalidValue);

    RE().graphExecSetFlags(execId, static_cast<unsigned int>(flags));
    *pGraphExec = static_cast<cudaGraphExec_t>(execId);
    return cudaSuccess;
}

// cudaGraphUpload: no DMA transfer needed in CPU emulation — graph is already
// resident in host memory.  Return SUCCESS so call sequences that upload before
// launch work unmodified.
cudaError_t cudaGraphUpload(cudaGraphExec_t graphExec, cudaStream_t stream) {
  VGRE_HOST_ACCESS();
    (void)graphExec; (void)stream;
    if (!RE().isInitialized()) return recordError(cudaErrorNotInitialized);
    return cudaSuccess;
}

// ── Missing node param structs (defined here for generic dispatcher) ─────────
struct cudaEventRecordNodeParams { cudaEvent_t event; };
struct cudaEventWaitNodeParams  { cudaEvent_t event; };

// Forward declarations for external semaphore node params (defined in cudart_shim.cpp)
struct cudaExternalSemaphoreSignalNodeParams;
struct cudaExternalSemaphoreWaitNodeParams;
extern "C" cudaError_t vgreGraphExtSemGetSignalNodeParams(
        uint64_t node, cudaExternalSemaphoreSignalNodeParams *params_out);
extern "C" cudaError_t vgreGraphExtSemGetWaitNodeParams(
        uint64_t node, cudaExternalSemaphoreWaitNodeParams *params_out);

// ── cudaGraphExecNodeSetParams (generic dispatcher) ───────────────────────────

cudaError_t cudaGraphExecNodeSetParams(
        cudaGraphExec_t graphExec, cudaGraphNode_t node,
        const void *pNodeParams) {
  VGRE_HOST_ACCESS();
    if (!pNodeParams) return recordError(cudaErrorInvalidValue);
    if (!RE().isInitialized()) return recordError(cudaErrorNotInitialized);

    vgre::core::GraphNodeType nodeType;
    auto r = RE().graphExecGetNodeType(
        static_cast<vgre::GraphExecId>(graphExec), node, nodeType);
    if (r != vgre::VGREResult::SUCCESS) return recordError(cudaErrorInvalidValue);

    switch (nodeType) {
    case vgre::core::GraphNodeType::KERNEL:
        return recordError(cudaGraphExecKernelNodeSetParams(
            graphExec, node,
            static_cast<const cudaKernelNodeParams *>(pNodeParams)));
    case vgre::core::GraphNodeType::MEMCPY:
        return recordError(cudaGraphExecMemcpyNodeSetParams(
            graphExec, node,
            static_cast<const cudaMemcpy3DParms *>(pNodeParams)));
    case vgre::core::GraphNodeType::MEMSET:
        return recordError(cudaGraphExecMemsetNodeSetParams(
            graphExec, node,
            static_cast<const cudaMemsetParams *>(pNodeParams)));
    case vgre::core::GraphNodeType::HOST:
        return recordError(cudaGraphExecHostNodeSetParams(
            graphExec, node,
            static_cast<const cudaHostNodeParams *>(pNodeParams)));
    case vgre::core::GraphNodeType::CHILD:
        return recordError(cudaGraphExecChildGraphNodeSetParams(
            graphExec, node,
            *static_cast<const cudaGraph_t *>(pNodeParams)));
    case vgre::core::GraphNodeType::EVENT_RECORD: {
        auto *pr = static_cast<const cudaEventRecordNodeParams *>(pNodeParams);
        return recordError(cudaGraphExecEventRecordNodeSetEvent(graphExec, node, pr->event));
    }
    case vgre::core::GraphNodeType::EVENT_WAIT: {
        auto *pw = static_cast<const cudaEventWaitNodeParams *>(pNodeParams);
        return recordError(cudaGraphExecEventWaitNodeSetEvent(graphExec, node, pw->event));
    }
    case vgre::core::GraphNodeType::EMPTY:
        return cudaSuccess;
    default:
        return recordError(cudaErrorNotSupported);
    }
}

} // extern "C"
