// Executable graphs: instantiating, updating and launching them.

#include "vgre/core/graph_manager.h"
#include "vgre/common/logger.h"
#include "vgre/core/graph_optimizer.h"
#include "vgre/core/runtime_engine.h"
#include <algorithm>
#include <functional>

namespace vgre {
namespace core {

static bool memoryNode(const GraphNode &n) {
  return n.type == GraphNodeType::MEMALLOC || n.type == GraphNodeType::MEMFREE;
}

std::shared_ptr<GraphExec> GraphManager::execOf(GraphExecId id) const {
  const auto it = executables_.find(id);
  return it == executables_.end() ? nullptr : it->second;
}

GraphNode *GraphManager::execNode(Graph &graph, uint64_t nodeId) {
  if (GraphNode *node = graph.find(nodeId)) return node;
  for (auto &node : graph.nodes)
    for (auto &body : node.bodies)
      if (GraphNode *inside = execNode(*body, nodeId)) return inside;
  return nullptr;
}

VGREResult GraphManager::instantiate(GraphId id, GraphExecId &outExecId, uint64_t flags, GraphInstantiateInfo *info) {
  GraphInstantiateInfo unused;
  GraphInstantiateInfo &why = info ? *info : unused;
  why = {};
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  const GraphPtr graph = graphOf(id);
  const auto fail = [&](GraphInstantiateResult result, VGREResult r, uint64_t node = 0) {
    why.result = result;
    why.errorNode = node;
    return r;
  };
  if (!graph) return fail(GraphInstantiateResult::Error, VGREResult::ERR_INVALID_VALUE);
  if (flags & ~(kGraphAutoFreeOnLaunch | kGraphUpload | kGraphDeviceLaunch | kGraphUseNodePriority))
    return fail(GraphInstantiateResult::Error, VGREResult::ERR_INVALID_VALUE);
  // Kernels have no cudaGraphLaunch to call here.
  if (flags & kGraphDeviceLaunch)
    return fail(GraphInstantiateResult::NodeOperationNotSupported,
                flags & kGraphAutoFreeOnLaunch ? VGREResult::ERR_INVALID_VALUE : VGREResult::ERR_NOT_SUPPORTED);
  // The memory of a graph is there once, so it can be used by one executable graph at a time.
  if (runs(*graph, memoryNode))
    for (const auto &[execId, other] : executables_)
      if (other->source == id) return fail(GraphInstantiateResult::Error, VGREResult::ERR_INVALID_VALUE);
  for (const auto &condition : graph->conditions)
    if (!condition->used)
      return fail(GraphInstantiateResult::HandleUnused, VGREResult::ERR_INVALID_VALUE);

  auto exec = std::make_shared<GraphExec>();
  exec->graph = copyGraph(*graph, false);
  // A graph that another node still shares with the program can have got a cycle meanwhile.
  std::function<bool(const Graph &)> valid = [&](const Graph &g) {
    Graph sorted;
    sorted.id = g.id;
    sorted.nodes = g.nodes;
    if (GraphOptimizer::sortTopologically(sorted) != VGREResult::SUCCESS) {
      fail(GraphInstantiateResult::InvalidStructure, VGREResult::ERR_INVALID_VALUE);
      return false;
    }
    for (const auto &node : g.nodes) {
      if (validateNode(node) != VGREResult::SUCCESS) {
        fail(GraphInstantiateResult::InvalidStructure, VGREResult::ERR_INVALID_VALUE, node.nodeId);
        return false;
      }
      for (const auto &body : node.bodies)
        if (!valid(*body)) return false;
    }
    return true;
  };
  if (!valid(*exec->graph)) return VGREResult::ERR_INVALID_VALUE;
  exec->source = id;
  exec->flags = flags;
  outExecId = exec->id = nextExecId_++;
  executables_.emplace(outExecId, std::move(exec));
  return VGREResult::SUCCESS;
}

VGREResult GraphManager::destroyGraphExec(GraphExecId id) {
  std::shared_ptr<GraphExec> exec;   // freed without the lock; a launch that runs keeps its own
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  exec = execOf(id);
  if (!exec) return VGREResult::ERR_INVALID_VALUE;
  executables_.erase(id);
  return VGREResult::SUCCESS;
}

// ── Updates ─────────────────────────────────────────────────────────────────

static size_t rowsOf(const GraphNode &n) {
  return n.pitched.copy ? n.pitched.copy->height * n.pitched.copy->depth : 1;
}

// Whether an executable graph's node can take over the parameters of `from`, of the same type.
static bool updatable(const GraphNode &node, const GraphNode &from) {
  switch (node.type) {
  case GraphNodeType::MEMCPY:   // runs of bytes only
    if (rowsOf(node) == 1 && rowsOf(from) == 1) return true;
    return rowsOf(node) > 1 && rowsOf(from) > 1 && node.pitched.copy->sameAs(*from.pitched.copy);
  case GraphNodeType::MEMSET:
    if (node.memsetHeight != from.memsetHeight || node.memsetDepth != from.memsetDepth) return false;
    return node.memsetHeight * node.memsetDepth == 1 ||
           (node.memsetWidth == from.memsetWidth && node.memsetPitch == from.memsetPitch &&
            node.memsetSlice == from.memsetSlice &&
            node.memsetElement == from.memsetElement);
  case GraphNodeType::MEMALLOC:
  case GraphNodeType::MEMFREE:
    return node.memory == from.memory;
  case GraphNodeType::CONDITIONAL:
    return node.condition == from.condition && node.condType == from.condType &&
           node.bodies.size() == from.bodies.size();
  default:
    return true;
  }
}

bool GraphManager::sameShape(const Graph &graph, const Graph &from, GraphUpdateInfo &info) {
  const auto differ = [&](GraphUpdateResult why, uint64_t node = 0, uint64_t dep = 0) {
    info.result = why;
    info.errorNode = node;
    info.errorFromNode = dep;
    return false;
  };
  if (graph.nodes.size() != from.nodes.size()) return differ(GraphUpdateResult::TopologyChanged);
  for (size_t i = 0; i < graph.nodes.size(); ++i) {
    const GraphNode &a = graph.nodes[i], &b = from.nodes[i];
    if (a.type != b.type) return differ(GraphUpdateResult::NodeTypeChanged, b.nodeId);
    if (a.deps.size() != b.deps.size()) return differ(GraphUpdateResult::TopologyChanged, b.nodeId);
    for (size_t d = 0; d < b.deps.size(); ++d) {
      const size_t position = from.nodeIndex.at(b.deps[d]);
      bool same = false;
      for (size_t e = 0; e < a.deps.size() && !same; ++e)
        same = graph.nodeIndex.at(a.deps[e]) == position && a.edge(e) == b.edge(d);
      if (!same) return differ(GraphUpdateResult::TopologyChanged, b.nodeId, b.deps[d]);
    }
    if (!updatable(a, b))
      return differ(memoryNode(a) ? GraphUpdateResult::NotSupported : GraphUpdateResult::ParametersChanged, b.nodeId);
    if (a.bodies.size() != b.bodies.size()) return differ(GraphUpdateResult::TopologyChanged, b.nodeId);
    for (size_t j = 0; j < a.bodies.size(); ++j)
      if (!sameShape(*a.bodies[j], *b.bodies[j], info)) return false;
  }
  return true;
}

void GraphManager::takeGraph(Graph &graph, const Graph &from) {
  for (size_t i = 0; i < graph.nodes.size(); ++i) {
    GraphNode &node = graph.nodes[i];
    auto bodies = node.bodies;
    for (size_t j = 0; j < bodies.size(); ++j) takeGraph(*bodies[j], *from.nodes[i].bodies[j]);
    takeParams(node, from.nodes[i]);
    node.attributes = from.nodes[i].attributes;
    node.cooperative = from.nodes[i].cooperative;
    node.clusterDim = from.nodes[i].clusterDim;
    node.bodies = std::move(bodies);
  }
}

VGREResult GraphManager::updateExec(GraphExecId execId, GraphId graph, GraphUpdateInfo &info) {
  std::map<uint64_t, Graph::Held> released;   // freed without the lock
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  info = {};
  const auto exec = execOf(execId);
  const GraphPtr from = graphOf(graph);
  if (!exec || !from) {
    info.result = GraphUpdateResult::Error;
    return VGREResult::ERR_INVALID_VALUE;
  }
  if (!sameShape(*exec->graph, *from, info)) return VGREResult::ERR_INVALID_VALUE;
  takeGraph(*exec->graph, *from);
  released = std::move(exec->graph->userObjects);
  exec->graph->userObjects = from->userObjects;
  exec->plan = nullptr;
  ++exec->changes;
  return VGREResult::SUCCESS;
}

VGREResult GraphManager::execSetNode(GraphExecId execId, uint64_t nodeId, const GraphNode &params) {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  const auto exec = execOf(execId);
  GraphNode *node = exec ? execNode(*exec->graph, nodeId) : nullptr;
  if (!node || node->type != params.type) return VGREResult::ERR_INVALID_VALUE;
  if (memoryNode(*node) || node->type == GraphNodeType::CONDITIONAL) return VGREResult::ERR_NOT_SUPPORTED;
  if (auto r = validateNode(params); r != VGREResult::SUCCESS) return r;
  if (!updatable(*node, params)) return VGREResult::ERR_INVALID_VALUE;
  if (node->type == GraphNodeType::CHILD) {
    GraphUpdateInfo info;
    if (!sameShape(*node->bodies[0], *params.bodies[0], info)) return VGREResult::ERR_INVALID_VALUE;
    takeGraph(*node->bodies[0], *params.bodies[0]);
  } else {
    takeParams(*node, params);
  }
  exec->plan = nullptr;
  ++exec->changes;
  return VGREResult::SUCCESS;
}

VGREResult GraphManager::execGetNode(GraphExecId execId, uint64_t nodeId, GraphNode &out) const {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  const auto exec = execOf(execId);
  const GraphNode *node = exec ? execNode(*exec->graph, nodeId) : nullptr;
  if (!node) return VGREResult::ERR_INVALID_VALUE;
  out = *node;
  return VGREResult::SUCCESS;
}

VGREResult GraphManager::nodeSetEnabled(GraphExecId execId, uint64_t nodeId, bool enabled) {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  const auto exec = execOf(execId);
  const GraphNode *node = exec ? execNode(*exec->graph, nodeId) : nullptr;
  if (!node || (node->type != GraphNodeType::KERNEL && node->type != GraphNodeType::MEMCPY &&
                node->type != GraphNodeType::MEMSET))
    return VGREResult::ERR_INVALID_VALUE;
  exec->nodeEnabled[nodeId] = enabled;
  exec->plan = nullptr;
  ++exec->changes;
  return VGREResult::SUCCESS;
}

VGREResult GraphManager::nodeGetEnabled(GraphExecId execId, uint64_t nodeId, bool &outEnabled) const {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  const auto exec = execOf(execId);
  if (!exec || !execNode(*exec->graph, nodeId)) return VGREResult::ERR_INVALID_VALUE;
  const auto it = exec->nodeEnabled.find(nodeId);
  outEnabled = it == exec->nodeEnabled.end() || it->second;
  return VGREResult::SUCCESS;
}

VGREResult GraphManager::getExecFlags(GraphExecId execId, uint64_t &outFlags) const {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  const auto exec = execOf(execId);
  if (!exec) return VGREResult::ERR_INVALID_VALUE;
  outFlags = exec->flags & ~kGraphUpload;   // that one is not kept
  return VGREResult::SUCCESS;
}

// ── Launch ──────────────────────────────────────────────────────────────────

static VGREResult preparePlan(Graph &graph, const std::unordered_map<uint64_t, bool> &enabled) {
  for (auto &node : graph.nodes) {
    const auto it = enabled.find(node.nodeId);
    if (it != enabled.end() && !it->second) node.type = GraphNodeType::EMPTY;
    for (auto &body : node.bodies)
      if (auto r = preparePlan(*body, enabled); r != VGREResult::SUCCESS) return r;
  }
  if (auto r = GraphOptimizer::optimize(graph); r != VGREResult::SUCCESS) return r;
  return GraphOptimizer::sortTopologically(graph);
}

VGREResult GraphManager::planOf(GraphExec &exec, std::shared_ptr<const Graph> &plan) {
  GraphPtr copy;
  std::unordered_map<uint64_t, bool> enabled;
  uint64_t changes = 0;
  {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    if ((plan = exec.plan)) return VGREResult::SUCCESS;
    copy = copyGraph(*exec.graph, false);
    enabled = exec.nodeEnabled;
    changes = exec.changes;
  }
  // The optimizer asks the engine about kernels: not under this lock, which the engine takes
  // while it holds its own.
  if (auto r = preparePlan(*copy, enabled); r != VGREResult::SUCCESS) return r;
  plan = std::move(copy);
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  if (exec.changes == changes) exec.plan = plan;
  return VGREResult::SUCCESS;
}

VGREResult GraphManager::launch(GraphExecId execId, StreamId stream) {
  std::shared_ptr<GraphExec> exec;
  {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    exec = execOf(execId);
  }
  if (!exec) return VGREResult::ERR_INVALID_VALUE;
  std::lock_guard<std::mutex> one(exec->launchMutex);
  std::shared_ptr<const Graph> plan;
  if (auto r = planOf(*exec, plan); r != VGREResult::SUCCESS) return r;
  std::vector<std::shared_ptr<GraphMemory>> memory;
  if (auto r = allocateForLaunch(*exec, *plan, memory); r != VGREResult::SUCCESS) return r;
  const VGREResult result = RuntimeEngine::instance().dispatchGraph(exec, plan, memory, stream);
  if (result != VGREResult::SUCCESS) releaseLaunch(memory);
  return result;
}

} // namespace core
} // namespace vgre
