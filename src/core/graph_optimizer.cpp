#include "vgre/core/graph_optimizer.h"
#include "vgre/core/graph_manager.h"
#include "vgre/core/memory_manager.h"
#include "vgre/core/runtime_engine.h"
#include "vgre/common/cpu_features.h"  // vgre::cpu::supports — runtime ISA estimate
#include "vgre/common/logger.h"
#include "vgre/common/os_backend.h"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <functional>
#include <queue>
#include <regex>
#include <vector>

namespace vgre {
namespace core {

VGREResult GraphOptimizer::optimize(Graph& graph) {
    if (graph.nodes.size() < 2) return VGREResult::SUCCESS;

    bool changed = true;
    int fusionCount = 0;

    while (changed) {
        changed = false;
        
        // Build dependency map to find single-successor chains
        std::unordered_map<uint64_t, std::vector<size_t>> successors;
        for (size_t i = 0; i < graph.nodes.size(); ++i) {
            for (uint64_t depId : graph.nodes[i].deps) {
                successors[depId].push_back(i);
            }
        }

        for (size_t i = 0; i < graph.nodes.size(); ++i) {
            const auto& nodeA = graph.nodes[i];
            if (nodeA.type != GraphNodeType::KERNEL) continue;

            auto it = successors.find(nodeA.nodeId);
            if (it == successors.end() || it->second.size() != 1) continue;

            size_t nextIdx = it->second[0];
            const auto& nodeB = graph.nodes[nextIdx];

            if (nodeB.type == GraphNodeType::KERNEL && areFusible(nodeA, nodeB)) {
                VGRE_LOG_INFO("GraphOptimizer", "Fusing nodes: " + nodeA.kernelName + " (" + std::to_string(nodeA.nodeId) + 
                             ") -> " + nodeB.kernelName + " (" + std::to_string(nodeB.nodeId) + ")");
                
                if (fuseNodes(graph, i, nextIdx) == VGREResult::SUCCESS) {
                    fusionCount++;
                    changed = true;
                    break; // Restart pass to rebuild dependency map
                }
            }
        }
    }

    if (fusionCount > 0) {
        VGRE_LOG_INFO("GraphOptimizer", "Optimization complete. Fused " + std::to_string(fusionCount) + " kernel pairs.");
        // Re-sort graph to maintain topological order after node replacements
        return sortTopologically(graph);
    }
    return VGREResult::SUCCESS;
}

VGREResult GraphOptimizer::sortTopologically(Graph& graph) {
    const size_t n = graph.nodes.size();
    graph.reindex();
    std::vector<size_t> waitsFor(n, 0);
    std::vector<std::vector<size_t>> dependents(n);
    for (size_t i = 0; i < n; ++i)
        for (uint64_t dep : graph.nodes[i].deps) {
            const auto it = graph.nodeIndex.find(dep);
            if (it == graph.nodeIndex.end()) return VGREResult::ERR_INVALID_VALUE;
            dependents[it->second].push_back(i);
            ++waitsFor[i];
        }
    std::priority_queue<size_t, std::vector<size_t>, std::greater<size_t>> ready;
    for (size_t i = 0; i < n; ++i)
        if (waitsFor[i] == 0) ready.push(i);
    std::vector<GraphNode> sorted;
    sorted.reserve(n);
    while (!ready.empty()) {
        const size_t at = ready.top();
        ready.pop();
        sorted.push_back(graph.nodes[at]);
        for (size_t next : dependents[at])
            if (--waitsFor[next] == 0) ready.push(next);
    }
    if (sorted.size() != n) {
        VGRE_LOG_ERROR("GraphOptimizer", "Graph " + std::to_string(graph.id) + " has a dependency cycle");
        return VGREResult::ERR_INVALID_VALUE;
    }
    graph.nodes = std::move(sorted);
    graph.reindex();
    return VGREResult::SUCCESS;
}

// The allocations a kernel's arguments lead to: pointers, addresses in integers, and those in
// the fields of structs. False if memory it uses could be missed.
static bool allocationsOf(const GraphNode& node, const KernelIR& ir, std::unordered_set<void*>& bases) {
    if (node.capturedArgs.size() != ir.argTypes.size()) return false;
    auto& engine = RuntimeEngine::instance();
    for (size_t i = 0; i < ir.argTypes.size(); ++i) {
        const ArgType type = ir.argTypes[i];
        const auto& bytes = node.capturedArgs[i];
        if (type == ArgType::POINTER) {
            // What it points to must hold no pointers: numbers, that is.
            static const std::regex numbers(
                R"(\s*((const|volatile|unsigned|signed|char|short|int|long|float|double|bool|size_t|u?int(8|16|32|64)_t|u?(char|short|int|long)[1-4]|(float|double|longlong|ulonglong)[1-4])\s*)+\*\s*(const|volatile|__restrict__|__restrict|restrict|\s)*)");
            if (i >= ir.argTypeNames.size() || !std::regex_match(ir.argTypeNames[i], numbers)) return false;
        } else if (type != ArgType::INT64 && type != ArgType::UINT64 && type != ArgType::STRUCT) {
            continue;
        }
        for (size_t at = 0; at + sizeof(void*) <= bytes.size(); at += sizeof(void*)) {
            void *ptr = nullptr, *base = nullptr;
            size_t size = 0;
            std::memcpy(&ptr, bytes.data() + at, sizeof ptr);
            if (!ptr) continue;
            if (engine.memoryManagerForHandle(ptr).findAllocationRange(ptr, base, size)) bases.insert(base);
            else if (type == ArgType::POINTER) return false;   // memory the engine does not know
        }
    }
    return true;
}

// Variables of the module are memory no argument shows.
static bool usesModuleVariables(const std::string& source) {
    for (const char* word : {"__constant__", "__managed__", "__device__"})
        for (size_t at = source.find(word); at != std::string::npos; at = source.find(word, at + 1)) {
            const size_t end = source.find_first_of("(;={", at);
            if (end != std::string::npos && source[end] != '(') return true;
        }
    return false;
}

bool GraphOptimizer::areFusible(const GraphNode& a, const GraphNode& b) {
    // 0. Kernels of one stream, with nothing but the grid between their blocks.
    if (a.streamId != b.streamId || a.cooperative || b.cooperative || a.clusterDim.total() > 1 ||
        b.clusterDim.total() > 1 || a.sharedMemBytes || b.sharedMemBytes)
        return false;

    // 1. The same threads.
    if (a.gridDim.x != b.gridDim.x || a.gridDim.y != b.gridDim.y || a.gridDim.z != b.gridDim.z ||
        a.blockDim.x != b.blockDim.x || a.blockDim.y != b.blockDim.y || a.blockDim.z != b.blockDim.z)
        return false;

    const auto* irA = RuntimeEngine::instance().getKernelIR(a.kernelId);
    const auto* irB = RuntimeEngine::instance().getKernelIR(b.kernelId);
    if (!irA || !irB) return false;

    // 2. No memory in common. A thread of the fused kernel is in the second one while others
    //    are still in the first, so what they share, the second could see too early or change
    //    too soon.
    std::unordered_set<void*> memoryA, memoryB;
    if (!allocationsOf(a, *irA, memoryA) || !allocationsOf(b, *irB, memoryB)) return false;
    for (void* base : memoryB)
        if (memoryA.count(base)) return false;
    if (usesModuleVariables(irA->source) || usesModuleVariables(irB->source)) return false;

    // 3. Shared memory check (authoritative hardware limit).
    DeviceProperties props;
    if (RuntimeEngine::instance().getDeviceProperties(0, props) == VGREResult::SUCCESS) {
        if (irA->sharedMemSize + irB->sharedMemSize > props.sharedMemPerBlock) return false;
    } else {
        if (irA->sharedMemSize + irB->sharedMemSize > 48 * 1024) return false;
    }

    // 4. Register pressure analysis — improved model.
    // Counts typed arguments + arithmetic temporaries estimated from operator density.
    // Each pointer arg = 1 reg; each scalar (float/double/int) = 1-2 regs.
    // Arithmetic temporaries: each binary operator (+,-,*,/) in a function body
    // requires one temporary register. This over-estimates for expression reuse
    // (which is safe — it may block some valid fusions but never permits unsafe ones).
    auto estimateRegs = [](const KernelIR* ir) -> int {
        int regs = 0;
        // Pointer args: each takes 1 register for the address
        for (size_t i = 0; i < ir->argTypes.size(); ++i)
            regs += (ir->argTypes[i] == ArgType::POINTER) ? 1 : 1;
        // Scan source for typed local declarations
        const std::string& src = ir->source;
        // Count each distinct typed declaration inside the function body
        // Use a simple state machine: after '{', count 'type name;' patterns
        auto countDecls = [&src](const char* typeName, int weight) {
            int n = 0; size_t pos = 0;
            const std::string t(typeName);
            while ((pos = src.find(t, pos)) != std::string::npos) {
                // Must be followed by space (not part of another identifier)
                if (pos + t.size() < src.size() && src[pos + t.size()] == ' ') ++n;
                ++pos;
            }
            return n * weight;
        };
        regs += countDecls("float ",  1);
        regs += countDecls("double ", 2); // doubles take 2 regs in VGRE's FP32/64 model
        regs += countDecls("int ",    1);
        regs += countDecls("uint32_t",1);
        // Add operator-density estimate: each +-*/ in the source body requires ~1 temp
        for (char op : {'+','-','*','/'}) {
            size_t p = 0;
            while ((p = src.find(op, p)) != std::string::npos) { ++regs; ++p; }
        }
        regs /= 3; // dampen operator over-count (operators share temporaries)
        return regs;
    };

    const int combinedRegs = estimateRegs(irA) + estimateRegs(irB);
    // IR register-pressure threshold: configurable via VGRE_FUSION_REG_LIMIT.
    // Default 200 represents the heuristic point where fused IR becomes too wide
    // for efficient instruction scheduling on typical 16-wide SIMD CPUs.
    static const int kRegLimit = []() -> int {
        const char* e = ::getenv("VGRE_FUSION_REG_LIMIT");
        if (e) { try { int v = std::stoi(e); if (v > 0) return v; } catch (...) {} }
        return 200;
    }();
    if (combinedRegs > kRegLimit) {
        VGRE_LOG_DEBUG("GraphOptimizer",
            "Fusion blocked: register pressure " + std::to_string(combinedRegs) +
            " > " + std::to_string(kRegLimit) + " for nodes " +
            std::to_string(a.nodeId) + "/" + std::to_string(b.nodeId));
        return false;
    }

    // 5. Whether it pays, by the roofline model: a kernel takes the longer of the time for its
    //    operations and the time for its memory. Fused, one limit can hide behind the other.
    {
        // Compute peak GFLOP/s: cores × FMAs/cycle × FP32/FMA-width × GHz.
        // AVX2 FMA: 2 × 256-bit (8 FP32) per cycle = 16 FP32 FMAs/core/cycle.
        // Conservative 2.5 GHz base: 16 FP32/cycle × 2.5e9 = 40 GFLOPs/core/s.
        // Non-AVX2 fallback: 2 FP32/cycle × 2.5 GHz = 5 GFLOPs/core/s.
        static const float kPeakComputeGFLOPs = []() -> float {
            int cores = vgre::os::get_cpu_count();
            if (cores <= 0) cores = 1;
            // Per-core throughput from the RUNNING CPU's widest ISA (CPUID), not
            // the compiler's -m flags, so the roofline estimate matches the host.
            float perCore = 5.0f;                                   // scalar/NEON
            if (vgre::cpu::supports("avx512f"))   perCore = 64.0f;  // 2×512-bit FMA
            else if (vgre::cpu::supports("avx2")) perCore = 40.0f;  // 16 FP32/cycle
            else if (vgre::cpu::supports("avx"))  perCore = 20.0f;  // 8 FP32/cycle
            return static_cast<float>(cores) * perCore;
        }();

        // Measure system memory bandwidth via a STREAM-style copy benchmark.
        static const float kBandwidthGBps = []() -> float {
            constexpr size_t kN = 8 * 1024 * 1024;  // 8M floats = 32 MB per array
            constexpr int    kR = 3;
            try {
                std::vector<float> src(kN, 1.0f), dst(kN, 0.0f);
                std::memcpy(dst.data(), src.data(), kN * sizeof(float));  // warmup
                auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < kR; ++i)
                    std::memcpy(dst.data(), src.data(), kN * sizeof(float));
                auto t1 = std::chrono::steady_clock::now();
                double ns = static_cast<double>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
                double gbps = (ns > 0.0) ? (2.0 * kN * sizeof(float) * kR / (ns * 1e-9) / 1e9) : 0.0;
                if (gbps > 0.5 && gbps < 5000.0) return static_cast<float>(gbps);
            } catch (...) {}
            return 40.0f;  // fallback: typical dual-channel DDR4
        }();

        auto rooflineMs = [&](float flops, float bytes) -> float {
            float t_compute  = flops  / (kPeakComputeGFLOPs * 1e9f) * 1e3f; // ms
            float t_memory   = bytes  / (kBandwidthGBps     * 1e9f) * 1e3f; // ms
            return std::max(t_compute, t_memory);
        };

        const float threads = static_cast<float>(a.gridDim.total()) * static_cast<float>(a.blockDim.total());
        const auto bytesOf = [&](const KernelIR* ir) {   // one element of each buffer for a thread
            size_t bytes = 0;
            for (size_t i = 0; i < ir->argTypes.size(); ++i)
                if (ir->argTypes[i] == ArgType::POINTER) bytes += i < ir->argSizes.size() ? ir->argSizes[i] : 8;
            return static_cast<float>(bytes) * threads;
        };
        const float flopsA = static_cast<float>(irA->staticFlopCount) * threads, bytesA = bytesOf(irA);
        const float flopsB = static_cast<float>(irB->staticFlopCount) * threads, bytesB = bytesOf(irB);
        const float separate = rooflineMs(flopsA, bytesA) + rooflineMs(flopsB, bytesB);
        const float fused = rooflineMs(flopsA + flopsB, bytesA + bytesB);
        if (separate > 0.f && separate < 1.05f * fused) return false;
    }

    return true;
}

VGREResult GraphOptimizer::fuseNodes(Graph& graph, size_t idxA, size_t idxB) {
    const auto& nodeA = graph.nodes[idxA];
    const auto& nodeB = graph.nodes[idxB];
    
    std::vector<KernelId> ids = {nodeA.kernelId, nodeB.kernelId};
    KernelId fusedId = 0;
    std::string fusedName;
    auto r = RuntimeEngine::instance().fuseKernels(ids, fusedId, &fusedName);
    if (r != VGREResult::SUCCESS) return r;

    // Create a new fused node
    GraphNode fused;
    fused.type = GraphNodeType::KERNEL;
    fused.nodeId = GraphManager::newNodeId();
    fused.streamId = nodeA.streamId;
    fused.kernelId = fusedId;
    fused.kernelName = fusedName;
    fused.gridDim = nodeA.gridDim;
    fused.blockDim = nodeA.blockDim;
    
    // Concatenate arguments
    fused.capturedArgs = nodeA.capturedArgs;
    fused.capturedArgs.insert(fused.capturedArgs.end(), nodeB.capturedArgs.begin(), nodeB.capturedArgs.end());
    
    // Dependencies: union of A's deps and B's deps (excluding A)
    fused.deps = nodeA.deps;
    for (auto d : nodeB.deps) {
        if (d != nodeA.nodeId) {
            bool found = false;
            for (auto ad : fused.deps) if (ad == d) { found = true; break; }
            if (!found) fused.deps.push_back(d);
        }
    }

    // Capture ids before mutating graph.nodes (references and indices into the
    // vector are invalidated by the push_back/erase below).
    const uint64_t idA     = nodeA.nodeId;
    const uint64_t idB     = nodeB.nodeId;
    const uint64_t idFused = fused.nodeId;

    // Rewire EVERY consumer of A or B onto the fused node. The previous code
    // redirected only B's consumers, so any node that depended on A (other than
    // B) was left pointing at a node about to be erased — a dangling edge that
    // drops a live consumer. After rewiring, dedup (a node that consumed both A
    // and B would otherwise list the fused node twice) and strip any self-edge.
    for (auto& n : graph.nodes) {
        if (n.nodeId == idA || n.nodeId == idB) continue;  // A/B are erased below
        bool touched = false;
        for (auto& d : n.deps) {
            if (d == idA || d == idB) { d = idFused; touched = true; }
        }
        if (touched) {
            // Every edge orders whole nodes, so one for each predecessor is enough.
            n.edges.clear();
            std::sort(n.deps.begin(), n.deps.end());
            n.deps.erase(std::unique(n.deps.begin(), n.deps.end()), n.deps.end());
            n.deps.erase(std::remove(n.deps.begin(), n.deps.end(), n.nodeId),
                         n.deps.end());
        }
    }

    // Insert the fused node, then remove A and B (erase the larger index first so
    // the smaller index stays valid).
    graph.nodes.push_back(std::move(fused));
    graph.nodes.erase(graph.nodes.begin() + std::max(idxA, idxB));
    graph.nodes.erase(graph.nodes.begin() + std::min(idxA, idxB));

    graph.reindex();
    return VGREResult::SUCCESS;
}

} // namespace core
} // namespace vgre
