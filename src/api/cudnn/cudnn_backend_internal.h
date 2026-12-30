// The cuDNN backend (graph) API: what a cudnnBackendDescriptor_t points to, and the operation
// graph an execution plan runs. cudnn_backend_api.cpp holds the descriptors, their attributes,
// engines, heuristics, plans and serialization; cudnn_graph.cpp checks and executes operations.
#pragma once

#include "cudnn_internal.h"

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

namespace vgre_dnn {

using Dims = std::vector<int64_t>;
struct BackendNode;
using NodePtr = std::shared_ptr<BackendNode>;

// One attribute as set: `count` elements of `type` in `bytes`; descriptors in `nodes`.
struct BackendAttr {
    cudnnBackendAttributeType_t type = CUDNN_TYPE_INT64;
    int64_t count = 0;
    std::vector<uint8_t> bytes;
    std::vector<NodePtr> nodes;
};

struct GraphPlan;
// The keys of the operation graphs whose plans were built with a kernel cache.
struct KernelCache {
    std::mutex mu;
    std::set<std::string> keys;
};

// A descriptor's content. A handle holds a reference to it, and so does every descriptor it was
// set into: a client may destroy a descriptor it has already bound. It does not change once
// finalized (a kernel cache's keys apart), so plans may execute concurrently.
struct BackendNode {
    explicit BackendNode(cudnnBackendDescriptorType_t t) : type(t) {}
    cudnnBackendDescriptorType_t type;
    std::map<int, BackendAttr> attrs;
    bool finalized = false;
    std::shared_ptr<GraphPlan> graph;     // a finalized operation graph
    std::shared_ptr<KernelCache> cache;   // a finalized kernel cache

    bool has(int name) const { return attrs.count(name) != 0; }
    // The attribute's descriptor (its i-th), nullptr when it has none.
    const BackendNode* node(int name, size_t i = 0) const {
        const auto it = attrs.find(name);
        return it == attrs.end() || i >= it->second.nodes.size() ? nullptr : it->second.nodes[i].get();
    }
    size_t nodeCount(int name) const {
        const auto it = attrs.find(name);
        return it == attrs.end() ? 0 : it->second.nodes.size();
    }
    int64_t integer(int name, int64_t def) const;   // INT64, INT32, BOOLEAN and the enumerations
    double real(int name, double def) const;        // FLOAT and DOUBLE
    Dims integers(int name) const;                  // INT64 and INT32
    template <typename E> E mode(int name, E def) const { return static_cast<E>(integer(name, static_cast<int64_t>(def))); }
};

// The node a handle refers to, nullptr for anything that is not a live descriptor.
NodePtr backendNode(cudnnBackendDescriptor_t handle);

// A tensor descriptor. `dims` counts elements; a vectorized dim (NCHW_VECT_C in the legacy API) is
// stored `vecCount` elements at a time, and its descriptor counts and strides vectors.
struct BackendTensor {
    int64_t uid = 0;
    cudnnDataType_t type = CUDNN_DATA_FLOAT;
    Dims dims, strides;
    int64_t vecCount = 1;
    int vecDim = -1;
    bool isVirtual = false, byValue = false;
    bool ragged = false;      // batch i starts at element offsets[i] of the tensor raggedUid
    int64_t raggedUid = 0;
    int64_t count() const { int64_t n = 1; for (int64_t d : dims) n *= d; return n; }
    // Elements from the first to the last one stored (of one batch when ragged).
    int64_t span() const;
    bool operator==(const BackendTensor& o) const {
        return uid == o.uid && type == o.type && dims == o.dims && strides == o.strides && vecCount == o.vecCount &&
               (vecCount == 1 || vecDim == o.vecDim) && isVirtual == o.isVirtual && byValue == o.byValue &&
               ragged == o.ragged && raggedUid == o.raggedUid;
    }
};
BackendTensor tensorOf(const BackendNode& desc);
int backendTypeBits(cudnnDataType_t t);   // of one element; 0 for a type tensors cannot have here

// A finalized operation graph: the operations in an order that respects their dependencies.
struct GraphPlan {
    std::vector<NodePtr> ops;
    std::unordered_map<int64_t, BackendTensor> tensors;   // by unique id
    std::string key;                                      // of its topology, for the kernel cache
};

// An operation's attributes against the documented shape rules (at cudnnBackendFinalize).
cudnnStatus_t checkOperation(const BackendNode& op);
bool isOperation(cudnnBackendDescriptorType_t t);
// Whether an operation's attribute names a tensor, and must be set.
enum class TensorPort { None, Optional, Required };
TensorPort tensorPort(cudnnBackendDescriptorType_t op, int attr);
cudnnStatus_t buildGraph(const std::vector<NodePtr>& ops, GraphPlan& out);

// What one execution reads and writes: a variant pack resolved against a graph.
struct PlanBinding {
    std::unordered_map<int64_t, void*> pointers;
    std::unordered_map<int64_t, BackendTensor> tensors;   // the graph's, with the pack's overrides
    std::vector<std::vector<uint8_t>> values;             // copies of by-value scalars (CUDA graphs)
};
cudnnStatus_t bindPlan(const GraphPlan& g, const BackendNode& variantPack, bool copyValues, PlanBinding& out);
cudnnStatus_t executeGraph(const GraphPlan& g, const PlanBinding& b);

// GPU-resident memory (vgre/core/device_residency.h) at a backend API call: a descriptor and the
// arrays attributes are set from and read into are host memory (backend(d), hostData(p)); a
// variant pack names the device memory an execution reads and writes, so pack(vp) syncs every
// pointer in it.
struct BackendOperand {};
inline BackendOperand backend(const void*) { return {}; }
inline BackendOperand hostData(const void*) { return {}; }
inline void hostOperand(const BackendOperand&) {}
struct PackOperand { cudnnBackendDescriptor_t vp; };
inline PackOperand pack(cudnnBackendDescriptor_t vp) { return {vp}; }
void hostOperand(const PackOperand& o);
struct BindingOperand { const PlanBinding* b; };
inline BindingOperand binding(const PlanBinding* b) { return {b}; }
void hostOperand(const BindingOperand& o);

}  // namespace vgre_dnn
#define VGRE_DNN_BACKEND_OPERANDS(...) ::vgre_dnn::hostOperands(__VA_ARGS__)
