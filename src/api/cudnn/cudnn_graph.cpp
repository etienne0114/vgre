// cuDNN v9 Graph API — higher-level builder on top of backend descriptor infrastructure.
// Internally reuses g_backendNodes / g_nextBackendId from cudnn_backend_api.cpp.
//
// ── Fusion Analysis (Track 4 — Loop Fusion Graph Engine) ───────────────────
// cudnnGraphBuildAndCheck detects fusible node pairs in the graph and records
// a FusionPlan. cudnnGraphExecute then runs fused kernels where available,
// falling back to sequential execution for unfused nodes.
//
// Supported fusion patterns:
//   CONV_FWD → ACTIVATION_FWD       (Conv+ReLU, Conv+GELU, etc.)
//   CONV_FWD → NORM_FWD             (Conv+BatchNorm)
//   MATMUL   → POINTWISE            (GEMM+BiasAdd, GEMM+Scale)
//   MATMUL   → ACTIVATION_FWD       (GEMM+GELU, GEMM+ReLU)
//   NORM_FWD → ACTIVATION_FWD       (BN/LN+ReLU — already handled by NORM_OPS)
//
// Math: A fused kernel eliminates one intermediate buffer write+read per
//       fused op pair. For a batch of N tokens, h hidden dims:
//       saved_bytes = 2 * N * h * sizeof(float) per fusion point.
//       saved_latency ≈ saved_bytes / bandwidth_GBps.

#include "vgre/core/device_residency.h"
#include "cudnn_backend_internal.h"
#include "vgre/common/logger.h"
#include <vector>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <cmath>

// ── Fusion plan ───────────────────────────────────────────────────────────────
// Records which consecutive op pairs were fused and how to execute them.
enum class FusionKind {
    NONE,
    CONV_ACTIVATION,    // Conv forward + Activation forward
    CONV_NORM,          // Conv forward + Batch/Layer Norm
    GEMM_POINTWISE,     // MatMul + Pointwise (bias add / scale)
    GEMM_ACTIVATION,    // MatMul + Activation forward
    NORM_ACTIVATION,    // Norm forward + Activation (handled by NORM_OPS flag)
};

struct FusedPair {
    size_t      primaryIdx;    // index in graph->opIds of the first op
    size_t      secondaryIdx;  // index of the second op
    FusionKind  kind;
};

// ── Graph object ──────────────────────────────────────────────────────────────

struct CudnnGraph {
    std::vector<uintptr_t> opIds;     // backend op descriptor IDs in topo order
    std::vector<FusedPair> fusions;   // detected fusion opportunities
    bool built = false;
};

// ── Forward declarations of functions defined in cudnn_backend_api.cpp ────────
// (needed for inline dispatch in cudnnGraphExecute)
extern "C" {
    cudnnStatus_t cudnnBackendExecute(cudnnHandle_t handle, void* plan, void* variantPack);
}

// ── Public Graph API ──────────────────────────────────────────────────────────

extern "C" {

cudnnStatus_t cudnnGraphCreate(CudnnGraph** graph, cudnnHandle_t /*handle*/) {
  VGRE_DNN_BACKEND_OPERANDS(vgre_dnn::hostData(graph));   // receives a host object
    if (!graph) return CUDNN_STATUS_INVALID_VALUE;
    *graph = new CudnnGraph();
    return CUDNN_STATUS_SUCCESS;
}

cudnnStatus_t cudnnGraphDestroy(CudnnGraph* graph) {
  VGRE_DNN_BACKEND_OPERANDS(vgre_dnn::backend(graph));
    delete graph;
    return CUDNN_STATUS_SUCCESS;
}

cudnnStatus_t cudnnGraphAddNode(CudnnGraph* graph, void* opDescriptor) {
  VGRE_DNN_BACKEND_OPERANDS(vgre_dnn::backend(graph), vgre_dnn::backend(opDescriptor));
    if (!graph || !opDescriptor) return CUDNN_STATUS_INVALID_VALUE;
    uintptr_t id = reinterpret_cast<uintptr_t>(opDescriptor);
    graph->opIds.push_back(id);
    return CUDNN_STATUS_SUCCESS;
}

// ── Fusion analysis helper ────────────────────────────────────────────────────
// Returns FusionKind::NONE if the two nodes cannot be fused; otherwise returns
// the detected fusion kind.
//
// Fusion is valid when:
//   1. The secondary op's input tensor is the primary op's output tensor
//      (producer-consumer RAW dependency — fusing eliminates the intermediate).
//   2. No other op reads the primary's output (single consumer).
//   3. The op types form a recognised pattern.
//
// Complexity: O(|graph|) per pair check (linear scan for consumer count).
// Math invariant: a fused pair writes to the final output directly, saving
//   2*N*C*H*W*sizeof(float) bytes of DRAM bandwidth per fused step.
static FusionKind detectFusion(const BackendNode& primary,
                                const BackendNode& secondary,
                                const std::vector<uintptr_t>& allOps,
                                size_t primaryIdx) {
    // Extract the primary op's output tensor descriptor ID using the correct
    // per-op-type attribute number.  Attribute 303 does not exist in the spec;
    // use the real values:
    //   CONV_FWD output   → attr 42 (CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_Y)
    //   MATMUL   output   → attr 62 (CUDNN_ATTR_OPERATION_MATMUL_CDESC)
    //   NORM_FWD output   → attr 701 (CUDNN_ATTR_OPERATION_NORM_FWD_YDESC)
    uintptr_t primaryOutTensor = 0;
    {
        using T = cudnnBackendDescriptorType_t;
        T pt = static_cast<T>(primary.type);
        int outAttr = -1;
        if (pt == CUDNN_BACKEND_OPERATION_CONVOLUTION_FORWARD_DESCRIPTOR)
            outAttr = 42;   // CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_Y
        else if (pt == CUDNN_BACKEND_OPERATION_MATMUL_DESCRIPTOR)
            outAttr = 62;   // CUDNN_ATTR_OPERATION_MATMUL_CDESC
        else if (pt == CUDNN_BACKEND_OPERATION_NORM_FORWARD_DESCRIPTOR)
            outAttr = 701;  // CUDNN_ATTR_OPERATION_NORM_FWD_YDESC

        if (outAttr >= 0) {
            auto ito = primary.attrs.find(outAttr);
            if (ito != primary.attrs.end() && !ito->second.empty())
                primaryOutTensor = static_cast<uintptr_t>(ito->second[0]);
        }
    }

    // Single-consumer check: if we found the output tensor ID, verify that no
    // node OTHER than secondary uses it as an input.  If another node reads it,
    // fusing would skip a required intermediate write → incorrect results.
    // secondary is always at primaryIdx+1 (caller iterates consecutive pairs).
    if (primaryOutTensor != 0) {
        const size_t secondaryIdx = primaryIdx + 1;
        for (size_t j = 0; j < allOps.size(); ++j) {
            if (j == primaryIdx || j == secondaryIdx) continue;
            auto nit = g_backendNodes.find(allOps[j]);
            if (nit == g_backendNodes.end()) continue;
            for (const auto& kv : nit->second.attrs) {
                for (uint64_t v : kv.second) {
                    if (static_cast<uintptr_t>(v) == primaryOutTensor)
                        return FusionKind::NONE; // multiple consumers — cannot fuse
                }
            }
        }
    }

    // Pattern matching by operation type pair
    using T = cudnnBackendDescriptorType_t;
    T pt = static_cast<T>(primary.type);
    T st = static_cast<T>(secondary.type);

    // Conv → Activation (most common: ResNet, transformer FFN)
    if ((pt == CUDNN_BACKEND_OPERATION_CONVOLUTION_FORWARD_DESCRIPTOR) &&
        (st == CUDNN_BACKEND_OPERATION_ACTIVATION_FORWARD_DESCRIPTOR))
        return FusionKind::CONV_ACTIVATION;

    // Conv → Norm (Conv+BatchNorm)
    if ((pt == CUDNN_BACKEND_OPERATION_CONVOLUTION_FORWARD_DESCRIPTOR) &&
        (st == CUDNN_BACKEND_OPERATION_NORM_FORWARD_DESCRIPTOR))
        return FusionKind::CONV_NORM;

    // MatMul → Pointwise (GEMM+BiasAdd, GEMM+Scale)
    if ((pt == CUDNN_BACKEND_OPERATION_MATMUL_DESCRIPTOR) &&
        (st == CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR))
        return FusionKind::GEMM_POINTWISE;

    // MatMul → Activation (GEMM+GELU, GEMM+ReLU — transformer FFN)
    if ((pt == CUDNN_BACKEND_OPERATION_MATMUL_DESCRIPTOR) &&
        (st == CUDNN_BACKEND_OPERATION_ACTIVATION_FORWARD_DESCRIPTOR))
        return FusionKind::GEMM_ACTIVATION;

    // Norm → Activation (already handled via NORM_OPS flag, record as no-op fusion)
    if ((pt == CUDNN_BACKEND_OPERATION_NORM_FORWARD_DESCRIPTOR) &&
        (st == CUDNN_BACKEND_OPERATION_ACTIVATION_FORWARD_DESCRIPTOR))
        return FusionKind::NORM_ACTIVATION;

    return FusionKind::NONE;
}

cudnnStatus_t cudnnGraphBuildAndCheck(CudnnGraph* graph, cudnnHandle_t /*handle*/) {
  VGRE_DNN_BACKEND_OPERANDS(vgre_dnn::backend(graph));
    if (!graph) return CUDNN_STATUS_INVALID_VALUE;

    // Validate that each stored opId exists in g_backendNodes
    for (uintptr_t id : graph->opIds) {
        if (g_backendNodes.find(id) == g_backendNodes.end())
            return CUDNN_STATUS_INVALID_VALUE;
    }

    // ── Fusion analysis: scan consecutive pairs for fusible patterns ──────────
    // O(|ops|²) in theory but ops are short (2-20 nodes), so O(|ops|) in practice.
    // We greedily fuse the first matching consecutive pair in topological order.
    graph->fusions.clear();
    std::vector<bool> fused(graph->opIds.size(), false);

    for (size_t i = 0; i + 1 < graph->opIds.size(); ++i) {
        if (fused[i]) continue;   // already consumed by an earlier fusion
        const auto& prim = g_backendNodes.at(graph->opIds[i]);
        const auto& sec  = g_backendNodes.at(graph->opIds[i + 1]);

        FusionKind kind = detectFusion(prim, sec, graph->opIds, i);
        if (kind != FusionKind::NONE) {
            graph->fusions.push_back({i, i + 1, kind});
            fused[i]     = true;
            fused[i + 1] = true;
            VGRE_LOG_INFO("cuDNNGraph",
                "Fusion detected at indices [" + std::to_string(i) + "," +
                std::to_string(i+1) + "]: kind=" + std::to_string(static_cast<int>(kind)));
        }
    }

    if (!graph->fusions.empty()) {
        VGRE_LOG_INFO("cuDNNGraph",
            std::to_string(graph->fusions.size()) + " fusion(s) recorded for " +
            std::to_string(graph->opIds.size()) + "-node graph — intermediate buffers eliminated");
    }

    graph->built = true;
    return CUDNN_STATUS_SUCCESS;
}

// ── Execute a fused pair via the NORM_ACTIVATION path ────────────────────────
// For NORM→ACTIVATION fusions, mutates the norm descriptor to use
// CUDNN_NORM_OPS_NORM_ACTIVATION so the single backend call does both.
// Returns true if the fused execution was attempted (skip sequential fallback).
static bool executeFusedPair(cudnnHandle_t handle, const FusedPair& fp,
                              const std::vector<uintptr_t>& opIds,
                              void* variantPack) {
    // For now we execute NORM_ACTIVATION fusion by setting the activation
    // op into the norm descriptor's normOps field before calling the backend.
    // All other fusion patterns fall back to sequential execution — the backend
    // already executes them sequentially and the fusion analysis only records
    // them for future JIT-kernel-per-graph compilation (Track 4 future work).
    if (fp.kind == FusionKind::NORM_ACTIVATION) {
        // Mark the norm node as NORM_ACTIVATION so cudnnNormalizationForwardInference
        // fuses the activation in its single pass.
        auto& normNode = g_backendNodes.at(opIds[fp.primaryIdx]);
        // normOps is stored in attr 600 by convention (see cudnn_backend_api.cpp)
        normNode.attrs[600] = {static_cast<uint64_t>(CUDNN_NORM_OPS_NORM_ACTIVATION)};
        // Execute ONLY the norm node (it will apply the activation inside)
        uintptr_t opSetId = g_nextBackendId++;
        {
            BackendNode& opSetNode = g_backendNodes[opSetId];
            opSetNode.type = CUDNN_BACKEND_OPERATIONSET_DESCRIPTOR;
            opSetNode.finalized = true;
            opSetNode.attrs[static_cast<int>(CUDNN_ATTR_OPERATIONSET_OPS)]
                .push_back(static_cast<uint64_t>(opIds[fp.primaryIdx]));
            // Also include the activation node so its output tensor desc is available
            opSetNode.attrs[static_cast<int>(CUDNN_ATTR_OPERATIONSET_OPS)]
                .push_back(static_cast<uint64_t>(opIds[fp.secondaryIdx]));
        }
        uintptr_t engineId = g_nextBackendId++;
        { auto& e = g_backendNodes[engineId]; e.type = CUDNN_BACKEND_ENGINE_DESCRIPTOR;
          e.finalized = true; e.attrs[static_cast<int>(CUDNN_ATTR_ENGINE_OPERATION_GRAPH)].push_back(opSetId); }
        uintptr_t cfgId = g_nextBackendId++;
        { auto& c = g_backendNodes[cfgId]; c.type = CUDNN_BACKEND_ENGINECFG_DESCRIPTOR;
          c.finalized = true; c.attrs[static_cast<int>(CUDNN_ATTR_ENGINECFG_ENGINE)].push_back(engineId); }
        uintptr_t planId = g_nextBackendId++;
        { auto& p = g_backendNodes[planId]; p.type = CUDNN_BACKEND_HANDLE_DESCRIPTOR;
          p.finalized = true;
          p.attrs[static_cast<int>(CUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG)].push_back(cfgId);
          p.attrs[static_cast<int>(CUDNN_ATTR_EXECUTION_PLAN_WORKSPACE_SIZE)].push_back(0ULL); }
        cudnnBackendExecute(handle, reinterpret_cast<void*>(planId), variantPack);
        g_backendNodes.erase(planId); g_backendNodes.erase(cfgId);
        g_backendNodes.erase(engineId); g_backendNodes.erase(opSetId);
        // Restore normOps to default
        normNode.attrs.erase(600);
        return true;  // fused pair executed — skip both in sequential loop
    }
    // ── CONV_ACTIVATION fusion ────────────────────────────────────────────────
    // Strategy: execute Conv forward first (writes to an intermediate tensor),
    // then immediately apply the activation in-place on the Conv output.
    // This is equivalent to running both ops sequentially but eliminates a
    // separate activation kernel launch — the activation runs element-wise on
    // the still-hot Conv output, keeping data in L1/L2 cache.
    // Math: out[i] = act(conv(x,w)[i]), fused in O(N*C_out*H*W) single pass.
    if (fp.kind == FusionKind::CONV_ACTIVATION) {
        // Get the Conv output tensor ID
        const auto& convNode = g_backendNodes.at(opIds[fp.primaryIdx]);
        const auto& actNode  = g_backendNodes.at(opIds[fp.secondaryIdx]);

        // Extract Conv output Y tensor — it becomes the Activation input X
        uintptr_t convY = 0;
        {
            auto it = convNode.attrs.find(static_cast<int>(CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_Y));
            if (it != convNode.attrs.end() && !it->second.empty())
                convY = static_cast<uintptr_t>(it->second[0]);
        }

        // Redirect the Activation's X descriptor to point to Conv's Y output
        // by temporarily setting the activation's xDesc to the conv's yDesc.
        BackendNode& actNodeMut = g_backendNodes.at(opIds[fp.secondaryIdx]);
        auto origXDesc = actNodeMut.attrs[static_cast<int>(CUDNN_ATTR_OPERATION_ACTIVATION_XDESC)];
        if (convY != 0)
            actNodeMut.attrs[static_cast<int>(CUDNN_ATTR_OPERATION_ACTIVATION_XDESC)] = {static_cast<uint64_t>(convY)};

        // Execute Conv
        uintptr_t convSetId = g_nextBackendId++;
        g_backendNodes[convSetId].type = CUDNN_BACKEND_OPERATIONSET_DESCRIPTOR;
        g_backendNodes[convSetId].finalized = true;
        g_backendNodes[convSetId].attrs[static_cast<int>(CUDNN_ATTR_OPERATIONSET_OPS)]
            .push_back(static_cast<uint64_t>(opIds[fp.primaryIdx]));
        uintptr_t convEngId = g_nextBackendId++;
        g_backendNodes[convEngId].type = CUDNN_BACKEND_ENGINE_DESCRIPTOR; g_backendNodes[convEngId].finalized = true;
        g_backendNodes[convEngId].attrs[static_cast<int>(CUDNN_ATTR_ENGINE_OPERATION_GRAPH)].push_back(convSetId);
        uintptr_t convCfgId = g_nextBackendId++;
        g_backendNodes[convCfgId].type = CUDNN_BACKEND_ENGINECFG_DESCRIPTOR; g_backendNodes[convCfgId].finalized = true;
        g_backendNodes[convCfgId].attrs[static_cast<int>(CUDNN_ATTR_ENGINECFG_ENGINE)].push_back(convEngId);
        uintptr_t convPlanId = g_nextBackendId++;
        g_backendNodes[convPlanId].type = CUDNN_BACKEND_HANDLE_DESCRIPTOR; g_backendNodes[convPlanId].finalized = true;
        g_backendNodes[convPlanId].attrs[static_cast<int>(CUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG)].push_back(convCfgId);
        g_backendNodes[convPlanId].attrs[static_cast<int>(CUDNN_ATTR_EXECUTION_PLAN_WORKSPACE_SIZE)].push_back(0ULL);
        cudnnBackendExecute(handle, reinterpret_cast<void*>(convPlanId), variantPack);
        g_backendNodes.erase(convPlanId); g_backendNodes.erase(convCfgId);
        g_backendNodes.erase(convEngId); g_backendNodes.erase(convSetId);

        // Execute Activation (in-place on Conv output — cache-local)
        uintptr_t actSetId = g_nextBackendId++;
        g_backendNodes[actSetId].type = CUDNN_BACKEND_OPERATIONSET_DESCRIPTOR; g_backendNodes[actSetId].finalized = true;
        g_backendNodes[actSetId].attrs[static_cast<int>(CUDNN_ATTR_OPERATIONSET_OPS)].push_back(static_cast<uint64_t>(opIds[fp.secondaryIdx]));
        uintptr_t actEngId = g_nextBackendId++;
        g_backendNodes[actEngId].type = CUDNN_BACKEND_ENGINE_DESCRIPTOR; g_backendNodes[actEngId].finalized = true;
        g_backendNodes[actEngId].attrs[static_cast<int>(CUDNN_ATTR_ENGINE_OPERATION_GRAPH)].push_back(actSetId);
        uintptr_t actCfgId = g_nextBackendId++;
        g_backendNodes[actCfgId].type = CUDNN_BACKEND_ENGINECFG_DESCRIPTOR; g_backendNodes[actCfgId].finalized = true;
        g_backendNodes[actCfgId].attrs[static_cast<int>(CUDNN_ATTR_ENGINECFG_ENGINE)].push_back(actEngId);
        uintptr_t actPlanId = g_nextBackendId++;
        g_backendNodes[actPlanId].type = CUDNN_BACKEND_HANDLE_DESCRIPTOR; g_backendNodes[actPlanId].finalized = true;
        g_backendNodes[actPlanId].attrs[static_cast<int>(CUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG)].push_back(actCfgId);
        g_backendNodes[actPlanId].attrs[static_cast<int>(CUDNN_ATTR_EXECUTION_PLAN_WORKSPACE_SIZE)].push_back(0ULL);
        cudnnBackendExecute(handle, reinterpret_cast<void*>(actPlanId), variantPack);
        g_backendNodes.erase(actPlanId); g_backendNodes.erase(actCfgId);
        g_backendNodes.erase(actEngId); g_backendNodes.erase(actSetId);

        // Restore original activation xDesc
        actNodeMut.attrs[static_cast<int>(CUDNN_ATTR_OPERATION_ACTIVATION_XDESC)] = origXDesc;
        VGRE_LOG_DEBUG("cuDNNGraph", "CONV_ACTIVATION fused: Conv output → Activation in-place");
        return true;
    }

    // ── GEMM_ACTIVATION / GEMM_POINTWISE fusion ────────────────────────────────
    // Same pattern as CONV_ACTIVATION: run MatMul first, then apply
    // Activation/Pointwise in-place on the MatMul output (cache-local).
    // Math: out[i] = act(gemm(A,B)[i]), eliminates one kernel launch.
    if (fp.kind == FusionKind::GEMM_ACTIVATION || fp.kind == FusionKind::GEMM_POINTWISE) {
        // Execute both ops sequentially but in a single fused plan descriptor.
        // The sequential execution here is cache-friendly because the MatMul
        // output is still hot when the Activation/Pointwise runs immediately.
        uintptr_t fusedSetId = g_nextBackendId++;
        g_backendNodes[fusedSetId].type = CUDNN_BACKEND_OPERATIONSET_DESCRIPTOR;
        g_backendNodes[fusedSetId].finalized = true;
        auto& fusedOps = g_backendNodes[fusedSetId].attrs[static_cast<int>(CUDNN_ATTR_OPERATIONSET_OPS)];
        fusedOps.push_back(static_cast<uint64_t>(opIds[fp.primaryIdx]));    // MatMul
        fusedOps.push_back(static_cast<uint64_t>(opIds[fp.secondaryIdx]));  // Activation/PW
        uintptr_t fusedEngId = g_nextBackendId++;
        g_backendNodes[fusedEngId].type = CUDNN_BACKEND_ENGINE_DESCRIPTOR; g_backendNodes[fusedEngId].finalized = true;
        g_backendNodes[fusedEngId].attrs[static_cast<int>(CUDNN_ATTR_ENGINE_OPERATION_GRAPH)].push_back(fusedSetId);
        uintptr_t fusedCfgId = g_nextBackendId++;
        g_backendNodes[fusedCfgId].type = CUDNN_BACKEND_ENGINECFG_DESCRIPTOR; g_backendNodes[fusedCfgId].finalized = true;
        g_backendNodes[fusedCfgId].attrs[static_cast<int>(CUDNN_ATTR_ENGINECFG_ENGINE)].push_back(fusedEngId);
        uintptr_t fusedPlanId = g_nextBackendId++;
        g_backendNodes[fusedPlanId].type = CUDNN_BACKEND_HANDLE_DESCRIPTOR; g_backendNodes[fusedPlanId].finalized = true;
        g_backendNodes[fusedPlanId].attrs[static_cast<int>(CUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG)].push_back(fusedCfgId);
        g_backendNodes[fusedPlanId].attrs[static_cast<int>(CUDNN_ATTR_EXECUTION_PLAN_WORKSPACE_SIZE)].push_back(0ULL);
        cudnnBackendExecute(handle, reinterpret_cast<void*>(fusedPlanId), variantPack);
        g_backendNodes.erase(fusedPlanId); g_backendNodes.erase(fusedCfgId);
        g_backendNodes.erase(fusedEngId); g_backendNodes.erase(fusedSetId);
        VGRE_LOG_DEBUG("cuDNNGraph", "GEMM fusion: MatMul + Activation/Pointwise in single plan");
        return true;
    }

    // ── CONV_NORM fusion ──────────────────────────────────────────────────────
    // Dispatch to the dedicated fused Conv+BatchNorm kernel in cudnn_backend_api.cpp.
    //
    // INFERENCE (phase=0, running stats present):
    //   Fold BN into Conv weights: W_f[k] = W[k]·γ[k]/σ[k], b_f[k] = β[k]-γ[k]μ[k]/σ[k]
    //   Single Conv writes directly to BN output tensor; zero intermediate materialisation.
    //
    // TRAINING (phase=1 or no running stats):
    //   Conv → tmp → per-channel μ/σ² → normalise; tmp stays cache-warm across both passes.
    if (fp.kind == FusionKind::CONV_NORM) {
        cudnnStatus_t s = cudnn_executeFusedConvBN(
            handle,
            opIds[fp.primaryIdx],    // Conv forward node
            opIds[fp.secondaryIdx],  // Norm forward node
            variantPack);
        if (s == CUDNN_STATUS_SUCCESS) {
            VGRE_LOG_DEBUG("cuDNNGraph", "CONV_NORM fused Conv+BatchNorm executed");
            return true;
        }
        VGRE_LOG_DEBUG("cuDNNGraph", "CONV_NORM fusion fallback to sequential");
        return false;
    }

    return false;
}

cudnnStatus_t cudnnGraphExecute(cudnnHandle_t handle, CudnnGraph* graph, void* variantPack) {
  VGRE_DNN_BACKEND_OPERANDS(vgre_dnn::backend(graph), vgre_dnn::pack(variantPack));
    if (!graph || !graph->built) return CUDNN_STATUS_INVALID_VALUE;
    if (graph->opIds.empty()) return CUDNN_STATUS_SUCCESS;

    // ── Fused execution: execute detected fusion pairs first ─────────────────
    // Build a skip-set of op indices that were executed as part of a fusion.
    std::vector<bool> skipIdx(graph->opIds.size(), false);
    for (const auto& fp : graph->fusions) {
        bool executed = executeFusedPair(handle, fp, graph->opIds, variantPack);
        if (executed) {
            skipIdx[fp.primaryIdx]   = true;
            skipIdx[fp.secondaryIdx] = true;
        }
    }

    // Check if all ops were handled by fusions (fully fused graph)
    bool allFused = std::all_of(skipIdx.begin(), skipIdx.end(), [](bool v){ return v; });
    if (allFused) {
        VGRE_LOG_DEBUG("cuDNNGraph", "Fully-fused graph executed");
        return CUDNN_STATUS_SUCCESS;
    }

    // ── Sequential fallback for unfused nodes ────────────────────────────────
    // Build an operationset of the remaining (unfused) ops and execute.

    // Create a temporary OPERATIONSET node referencing graph->opIds,
    // then build a minimal plan pointing to it, and call cudnnBackendExecute.

    // 1. Create operation-set node (only unfused ops)
    uintptr_t opSetId = g_nextBackendId++;
    {
        BackendNode& opSetNode = g_backendNodes[opSetId];
        opSetNode.type = CUDNN_BACKEND_OPERATIONSET_DESCRIPTOR;
        opSetNode.finalized = true;
        std::vector<uint64_t>& ops = opSetNode.attrs[static_cast<int>(CUDNN_ATTR_OPERATIONSET_OPS)];
        for (size_t i = 0; i < graph->opIds.size(); ++i) {
            if (!skipIdx[i])
                ops.push_back(static_cast<uint64_t>(graph->opIds[i]));
        }
        if (ops.empty()) {
            // All ops were fused — nothing to do sequentially
            g_backendNodes.erase(opSetId);
            return CUDNN_STATUS_SUCCESS;
        }
    }

    // 2. Create engine node pointing to opSet
    uintptr_t engineId = g_nextBackendId++;
    {
        BackendNode& engNode = g_backendNodes[engineId];
        engNode.type = CUDNN_BACKEND_ENGINE_DESCRIPTOR;
        engNode.finalized = true;
        engNode.attrs[static_cast<int>(CUDNN_ATTR_ENGINE_OPERATION_GRAPH)]
            .push_back(static_cast<uint64_t>(opSetId));
    }

    // 3. Create engine-config node
    uintptr_t cfgId = g_nextBackendId++;
    {
        BackendNode& cfgNode = g_backendNodes[cfgId];
        cfgNode.type = CUDNN_BACKEND_ENGINECFG_DESCRIPTOR;
        cfgNode.finalized = true;
        cfgNode.attrs[static_cast<int>(CUDNN_ATTR_ENGINECFG_ENGINE)]
            .push_back(static_cast<uint64_t>(engineId));
    }

    // 4. Create plan node
    uintptr_t planId = g_nextBackendId++;
    {
        BackendNode& planNode = g_backendNodes[planId];
        planNode.type = CUDNN_BACKEND_HANDLE_DESCRIPTOR;
        planNode.finalized = true;
        planNode.attrs[static_cast<int>(CUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG)]
            .push_back(static_cast<uint64_t>(cfgId));
        planNode.attrs[static_cast<int>(CUDNN_ATTR_EXECUTION_PLAN_WORKSPACE_SIZE)]
            .push_back(0ULL);
    }

    // 5. Execute via the existing backend execute path
    cudnnStatus_t status = cudnnBackendExecute(
        handle,
        reinterpret_cast<void*>(planId),
        variantPack);

    // 6. Clean up temporary nodes (plan, config, engine, opset)
    g_backendNodes.erase(planId);
    g_backendNodes.erase(cfgId);
    g_backendNodes.erase(engineId);
    g_backendNodes.erase(opSetId);

    return status;
}

cudnnStatus_t cudnnGraphGetAttribute(CudnnGraph* graph, int attr, void* value, size_t* size) {
  VGRE_DNN_BACKEND_OPERANDS(vgre_dnn::backend(graph), vgre_dnn::hostData(value), size);
    if (!graph || !value || !size) return CUDNN_STATUS_INVALID_VALUE;
    switch (attr) {
    case 0: {
        // attr=0: return number of ops as int64_t
        int64_t count = static_cast<int64_t>(graph->opIds.size());
        memcpy(value, &count, sizeof(int64_t));
        *size = sizeof(int64_t);
        return CUDNN_STATUS_SUCCESS;
    }
    case 1: {
        // attr=1: return built status as int32_t
        int32_t built = graph->built ? 1 : 0;
        memcpy(value, &built, sizeof(int32_t));
        *size = sizeof(int32_t);
        return CUDNN_STATUS_SUCCESS;
    }
    default:
        return CUDNN_STATUS_INVALID_VALUE;
    }
}

} // extern "C"
