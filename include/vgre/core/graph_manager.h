#ifndef VGRE_CORE_GRAPH_MANAGER_H
#define VGRE_CORE_GRAPH_MANAGER_H

#include "vgre/api/vgre_c_api.h"
#include "vgre/common/error_codes.h"
#include "vgre/common/types.h"
#include "vgre/core/texture_manager.h"
#include <any>
#include <array>
#include <atomic>
#include <functional>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

// CUDA graphs: templates made of nodes, and the executable copies that are launched.
//
// A node is known by its id alone, as in CUDA, whose calls name the node and not its graph: ids
// are unique in the process. An executable graph is a copy of its template whose nodes answer to
// the template's ids. The manager only keeps this data. The engine makes the nodes of its kernels
// and memory, and runs the graphs (runtime_engine_graph.cpp).

namespace vgre {
namespace core {

enum class GraphNodeType {
    KERNEL,
    MEMCPY,
    CONDITIONAL,
    MEMSET,
    HOST,
    CHILD,
    EMPTY,
    EVENT_RECORD,
    EVENT_WAIT,
    MEMALLOC,
    MEMFREE,
    SEMAPHORE_SIGNAL,
    SEMAPHORE_WAIT,
    BATCH_MEM_OP,
};
const char *graphNodeTypeName(GraphNodeType type);

// Condition type for conditional nodes (cudaGraphConditionalNodeType)
enum class GraphCondType : uint8_t {
    IF     = 0,  // bodies[0] runs once if the value is not zero, bodies[1] (if any) if it is
    WHILE  = 1,  // bodies[0] runs again and again while the value is not zero
    SWITCH = 2,  // bodies[value] runs, if there is one
};

// Which part of a node an edge starts and ends at (cudaGraphEdgeData). Every edge orders whole
// nodes here, which is more than any port asks for.
struct GraphEdgeData {
  uint8_t fromPort = 0, toPort = 0, type = 0, reserved[5] = {};
  bool plain() const { return !fromPort && !toPort && !type; }
  bool operator==(const GraphEdgeData &o) const { return fromPort == o.fromPort && toPort == o.toPort && type == o.type; }
};
static_assert(sizeof(GraphEdgeData) == 8, "cudaGraphEdgeData");

// A MEMCPY node that is more than one run of bytes (2-D, 3-D, or of an array): the copy to
// run, and the API's description of it, which the node's parameter queries return.
struct GraphCopy {
  std::shared_ptr<const PitchedCopy> copy;
  std::any params;
};

// What an allocation node allocates. The address stays the same for every launch; between the
// free and the next launch the memory holds nothing.
struct GraphMemory {
  std::shared_ptr<void> block;   // frees it
  size_t bytes = 0;
  DeviceId device = 0;
  bool live = false;             // allocated by a launch and not freed since
  bool resident = false;         // used by a launch, and its pages not given back since (trimMemory)
  int launches = 0;              // that are not finished
  GraphId owner = 0;             // the graph of its allocation node
  std::vector<GraphId> freedBy;  // the graphs with a free node: the owner alone, or others
};

// The value a conditional node decides by: a cell of device memory, whose address is the handle
// kernels give to cudaGraphSetConditional.
struct GraphCondition {
  std::shared_ptr<void> cell;    // unsigned int
  unsigned int defaultValue = 0;
  bool assignDefault = false;    // at every launch
  GraphId graph = 0;             // its node is in this one, or in one that this one runs
  bool used = false;             // by a node: there is one for each handle
};

class Graph;

struct GraphNode {
  GraphNodeType type = GraphNodeType::EMPTY;
  uint64_t nodeId = 0;
  std::vector<uint64_t> deps;
  std::vector<GraphEdgeData> edges;   // of deps[i]; shorter than deps: the rest are plain

  // Stream this node was captured on.  Fusion is only permitted between nodes
  // captured on the same stream (different streams imply independent ordering
  // that a fused kernel would inadvertently serialise).  0 = default stream.
  StreamId streamId = 0;

  // KERNEL
  KernelId kernelId = 0;
  std::string kernelName;
  dim3 gridDim = {1, 1, 1};
  dim3 blockDim = {1, 1, 1};
  std::vector<std::vector<uint8_t>> capturedArgs;  // deep-copied arg data
  size_t sharedMemBytes = 0;                       // dynamic shared memory
  bool cooperative = false;                        // its blocks synchronize with each other
  dim3 clusterDim = {1, 1, 1};
  uint64_t function = 0;                           // the API's handle of the kernel
  std::map<int, std::array<uint8_t, 64>> attributes;

  // MEMCPY
  void *dst = nullptr;      // MEMSET: what to fill; MEMFREE: what to free
  void *src = nullptr;
  size_t count = 0;
  int kind = VGRE_MEMCPY_HOST_TO_DEVICE;
  GraphCopy pitched;        // set: what the node copies (dst, src and count only describe it)

  // CONDITIONAL: by a condition a kernel sets, or by the result of a host function
  std::shared_ptr<GraphCondition> condition;
  int (*condFn)(void *) = nullptr;
  void *condCtx = nullptr;
  GraphCondType condType = GraphCondType::IF;
  unsigned int maxIterations = 65536;  // safety limit for WHILE loops with a host function

  // CONDITIONAL, CHILD: the graphs it runs
  std::vector<std::shared_ptr<Graph>> bodies;

  // MEMSET (pitched 2D/3D fill)
  unsigned int memsetValue = 0;
  unsigned int memsetElement = 1;  // bytes: 1, 2 or 4
  size_t memsetPitch = 0;          // row stride in bytes (>= memsetWidth elements)
  size_t memsetWidth = 0;          // elements to write per row
  size_t memsetHeight = 0;         // number of rows
  size_t memsetDepth = 1;          // number of depth slices (1 = 2D, >1 = 3D)
  size_t memsetSlice = 0;          // bytes from one slice to the next; 0: memsetHeight rows

  // HOST
  void (*hostFn)(void *) = nullptr;
  void *hostUserData = nullptr;
  // Keeps hostUserData alive for a library that allocated it: every graph and executable
  // graph holding a copy of the node holds a reference.
  std::shared_ptr<void> hostOwner;

  // EVENT_RECORD, EVENT_WAIT
  void *eventHandle = nullptr;  // Event *

  // MEMALLOC
  std::shared_ptr<GraphMemory> memory;

  // SEMAPHORE_SIGNAL, SEMAPHORE_WAIT, BATCH_MEM_OP: what the node runs
  std::shared_ptr<const std::function<void()>> action;
  std::any params;    // the API's description of it, and of a MEMALLOC node

  GraphEdgeData edge(size_t dep) const { return dep < edges.size() ? edges[dep] : GraphEdgeData{}; }
};

// The program's object a graph keeps alive (cudaUserObject_t): destroyed with its last reference.
struct GraphUserObject {
  uint64_t id = 0;
  void *object = nullptr;
  void (*destroy)(void *) = nullptr;
  ~GraphUserObject() { if (destroy) destroy(object); }
};

class Graph {
public:
  GraphId id = 0;
  std::vector<GraphNode> nodes;
  // Index map for O(1) node lookup by nodeId instead of O(n) linear search
  std::unordered_map<uint64_t, size_t> nodeIndex;

  GraphId parent = 0;          // set: a child or conditional node of that graph owns this one
  GraphId clonedFrom = 0;
  std::unordered_map<uint64_t, uint64_t> cloneOf;   // the original's node -> this graph's

  struct Held { std::shared_ptr<GraphUserObject> object; unsigned int count = 0; };
  std::map<uint64_t, Held> userObjects;
  std::vector<std::shared_ptr<GraphCondition>> conditions;   // made for this graph

  GraphNode *find(uint64_t nodeId) {
    const auto it = nodeIndex.find(nodeId);
    return it == nodeIndex.end() ? nullptr : &nodes[it->second];
  }
  void reindex() {
    nodeIndex.clear();
    for (size_t i = 0; i < nodes.size(); ++i) nodeIndex[nodes[i].nodeId] = i;
  }
};

// cudaGraphInstantiateFlags
static constexpr uint64_t kGraphAutoFreeOnLaunch = 1, kGraphUpload = 2, kGraphDeviceLaunch = 4, kGraphUseNodePriority = 8;

class GraphExec {
public:
  GraphExecId id = 0;
  std::shared_ptr<Graph> graph;      // the working copy; its nodes have the template's ids
  uint64_t flags = 0;
  // Per-node enabled/disabled state. Nodes not in this map are enabled.
  std::unordered_map<uint64_t, bool> nodeEnabled;

  GraphId source = 0;                // the template, if it still exists

  // What a launch runs: a copy in dependency order, disabled nodes made empty and kernels
  // fused. Null after a change.
  std::shared_ptr<const Graph> plan;
  uint64_t changes = 0;

  // Launches of one executable graph run one after the other, whatever their streams.
  std::mutex launchMutex;
  StreamId lastStream = 0;
  std::shared_future<VGREResult> lastLaunch;
};

// Why an executable graph could not be updated (cudaGraphExecUpdateResult's numbers).
enum class GraphUpdateResult {
  Success = 0, Error = 1, TopologyChanged = 2, NodeTypeChanged = 3, FunctionChanged = 4, ParametersChanged = 5,
  NotSupported = 6, UnsupportedFunctionChange = 7, AttributesChanged = 8,
};
struct GraphUpdateInfo {
  GraphUpdateResult result = GraphUpdateResult::Success;
  uint64_t errorNode = 0, errorFromNode = 0;   // of the graph it was to take over
};
// Why a graph could not be instantiated (cudaGraphInstantiateResult's numbers).
enum class GraphInstantiateResult {
  Success = 0, Error = 1, InvalidStructure = 2, NodeOperationNotSupported = 3, MultipleDevices = 4, HandleUnused = 5,
};
struct GraphInstantiateInfo {
  GraphInstantiateResult result = GraphInstantiateResult::Success;
  uint64_t errorNode = 0;
};

// What launches of graphs hold on a device (cudaGraphMemAttributeType's numbers).
enum GraphMemoryAttribute { kGraphMemUsed = 0, kGraphMemUsedHigh = 1, kGraphMemReserved = 2, kGraphMemReservedHigh = 3 };

class GraphManager {
public:
  // ── Graphs ────────────────────────────────────────────────────────────────
  VGREResult createGraph(GraphId &outId);
  // Not for the graph of a child or conditional node, which goes with its node.
  VGREResult destroyGraph(GraphId id);
  bool graphExists(GraphId id) const;
  std::shared_ptr<Graph> getGraph(GraphId id) const;   // null: there is none
  VGREResult cloneGraph(GraphId srcId, GraphId &outCloneId);
  VGREResult findNodeInClone(uint64_t originalNode, GraphId clone, uint64_t &outNode) const;

  // Serialize a graph to a JSON string.  Only the topology (node types, kernel
  // names, grid/block dims, deps, the graphs nodes run) is persisted — raw pointer
  // args and live memory regions are process-specific.
  VGREResult serializeGraph(GraphId id, std::string &outJson) const;
  // A new graph (and new node ids) from what serializeGraph wrote. Its kernels have
  // to be registered, and its nodes' parameters set, before it can be launched.
  VGREResult deserializeGraph(const std::string &json, GraphId &outId);
  // DOT format (cudaGraphDebugDotPrint), to a file or, without a path, the log.
  VGREResult debugDotPrint(GraphId id, const char *path, unsigned int flags) const;

  // ── Nodes ─────────────────────────────────────────────────────────────────
  // Adds the node with its deps and edges, which have to be nodes of the graph. A CHILD
  // node's body is copied unless `moveBody`, or the graph becomes the node's own.
  VGREResult addNode(GraphId id, GraphNode node, uint64_t &outNodeId, bool moveBody = false);
  VGREResult removeNode(uint64_t nodeId);
  VGREResult getNode(uint64_t nodeId, GraphNode &out, GraphId *graph = nullptr) const;
  // Gives a node (of a graph, or of an executable graph) the other's parameters: its type stays,
  // and allocation, free and conditional nodes cannot be changed.
  VGREResult setNode(uint64_t nodeId, const GraphNode &params);
  VGREResult execSetNode(GraphExecId exec, uint64_t nodeId, const GraphNode &params);
  VGREResult execGetNode(GraphExecId exec, uint64_t nodeId, GraphNode &out) const;
  // A kernel node's launch attributes, by cudaLaunchAttributeID's numbers.
  VGREResult setAttribute(uint64_t nodeId, int attribute, const std::array<uint8_t, 64> &value);
  VGREResult copyAttributes(uint64_t to, uint64_t from);
  // Parameters no launch could run.
  static VGREResult validateNode(const GraphNode &node);

  VGREResult getGraphNodes(GraphId id, std::vector<GraphNode> &outNodes) const;
  VGREResult getDependents(uint64_t nodeId, std::vector<uint64_t> &nodes, std::vector<GraphEdgeData> &edges) const;

  // Whether one node runs only after the other (or is it).
  bool runsAfter(GraphId id, uint64_t node, uint64_t before) const;

  // All or nothing. `edges` may be null (plain). Removing needs the edge as it was added.
  VGREResult addDependencies(GraphId id, const uint64_t *from, const uint64_t *to, const GraphEdgeData *edges, size_t count);
  VGREResult removeDependencies(GraphId id, const uint64_t *from, const uint64_t *to, const GraphEdgeData *edges, size_t count);

  // ── Executable graphs ─────────────────────────────────────────────────────
  VGREResult instantiate(GraphId id, GraphExecId &outExecId, uint64_t flags = 0, GraphInstantiateInfo *info = nullptr);
  // All nodes take over the parameters of the graph's, which has to have the same shape:
  // nodes and dependencies correspond in the order they were added.
  VGREResult updateExec(GraphExecId execId, GraphId graph, GraphUpdateInfo &info);
  VGREResult destroyGraphExec(GraphExecId id);
  VGREResult nodeSetEnabled(GraphExecId execId, uint64_t nodeId, bool enabled);
  VGREResult nodeGetEnabled(GraphExecId execId, uint64_t nodeId, bool &outEnabled) const;
  VGREResult getExecFlags(GraphExecId execId, uint64_t &outFlags) const;
  VGREResult launch(GraphExecId execId, StreamId stream);

  // ── Memory of allocation nodes ────────────────────────────────────────────
  std::shared_ptr<GraphMemory> adoptMemory(std::shared_ptr<void> block, size_t bytes, DeviceId device);
  void finishLaunch(const std::vector<std::shared_ptr<GraphMemory>> &held);
  // cudaFree and cudaFreeAsync of it: false if `ptr` is not of a graph. finishLaunch({held}) once
  // the stream is done with it.
  bool freeMemory(void *ptr, VGREResult &result, std::shared_ptr<GraphMemory> &held);
  uint64_t memoryAttribute(DeviceId device, GraphMemoryAttribute which) const;
  void resetMemoryHigh(DeviceId device, GraphMemoryAttribute which);
  void trimMemory(DeviceId device);   // gives back the pages no launch and no program uses

  // ── Conditions ────────────────────────────────────────────────────────────
  VGREResult addCondition(GraphId graph, std::shared_ptr<GraphCondition> condition);
  std::shared_ptr<GraphCondition> findCondition(uint64_t handle) const;

  // ── User objects ──────────────────────────────────────────────────────────
  uint64_t createUserObject(void *object, void (*destroy)(void *), unsigned int count);
  VGREResult retainUserObject(uint64_t id, unsigned int count);
  VGREResult releaseUserObject(uint64_t id, unsigned int count);
  // `move`: the caller's references become the graph's.
  VGREResult graphRetainUserObject(GraphId graph, uint64_t id, unsigned int count, bool move);
  VGREResult graphReleaseUserObject(GraphId graph, uint64_t id, unsigned int count);

  static uint64_t newNodeId();

private:
  using GraphPtr = std::shared_ptr<Graph>;
  GraphPtr graphOf(GraphId id) const;
  const GraphNode *nodeOf(uint64_t nodeId, GraphPtr *graph = nullptr) const;
  // Makes the graph and those its nodes run known by their ids, or forgets them.
  void enter(const GraphPtr &graph);
  void forget(const GraphPtr &graph);
  // A deep copy with the ids given by newIds, or the same ones.
  GraphPtr copyGraph(const Graph &from, bool newIds);
  std::shared_ptr<GraphExec> execOf(GraphExecId id) const;
  static GraphNode *execNode(Graph &graph, uint64_t nodeId);
  static bool reaches(const Graph &graph, uint64_t from, uint64_t to);
  static bool runs(const Graph &graph, bool (*what)(const GraphNode &));
  static void takeParams(GraphNode &node, const GraphNode &params);
  static bool sameShape(const Graph &graph, const Graph &from, GraphUpdateInfo &info);
  static void takeGraph(Graph &graph, const Graph &from);
  VGREResult planOf(GraphExec &exec, std::shared_ptr<const Graph> &plan);
  VGREResult allocateForLaunch(const GraphExec &exec, const Graph &plan, std::vector<std::shared_ptr<GraphMemory>> &held);
  void releaseLaunch(const std::vector<std::shared_ptr<GraphMemory>> &held);
  uint64_t memoryBytes(DeviceId device, bool resident) const;

  mutable std::recursive_mutex mutex_;
  std::unordered_map<GraphId, GraphPtr> graphs_;
  std::unordered_map<uint64_t, GraphId> nodeGraph_;
  std::unordered_map<GraphExecId, std::shared_ptr<GraphExec>> executables_;
  GraphId nextGraphId_ = 1;
  GraphExecId nextExecId_ = 1;

  std::unordered_map<void *, std::weak_ptr<GraphMemory>> memory_;
  std::unordered_map<void *, std::shared_ptr<GraphMemory>> liveMemory_;   // outlives its graphs
  std::unordered_map<DeviceId, std::array<uint64_t, 2>> memoryHigh_;      // used, reserved

  std::unordered_map<uint64_t, std::weak_ptr<GraphCondition>> conditions_;

  struct UserReferences { std::shared_ptr<GraphUserObject> object; unsigned int count = 0; };
  std::unordered_map<uint64_t, UserReferences> userReferences_;           // the program's own
  std::unordered_map<uint64_t, std::weak_ptr<GraphUserObject>> userObjects_;
  uint64_t nextUserObject_ = 1;
};

} // namespace core
} // namespace vgre

#endif // VGRE_CORE_GRAPH_MANAGER_H
