// The nodes of graphs: adding, removing, reading and changing them.

#include "vgre/core/graph_manager.h"
#include "vgre/common/logger.h"
#include <algorithm>
#include <cstring>

namespace vgre {
namespace core {

VGREResult GraphManager::validateNode(const GraphNode &n) {
  const auto bad = VGREResult::ERR_INVALID_VALUE;
  switch (n.type) {
  case GraphNodeType::KERNEL:
    if (n.gridDim.x == 0 || n.gridDim.y == 0 || n.gridDim.z == 0 || n.blockDim.x == 0 || n.blockDim.y == 0 ||
        n.blockDim.z == 0)
      return bad;
    break;
  case GraphNodeType::MEMCPY:
    if (n.pitched.copy) break;
    if (!n.dst || !n.src || n.count == 0) return bad;
    if (n.kind != VGRE_MEMCPY_HOST_TO_DEVICE && n.kind != VGRE_MEMCPY_DEVICE_TO_HOST &&
        n.kind != VGRE_MEMCPY_DEVICE_TO_DEVICE)
      return bad;
    break;
  case GraphNodeType::MEMSET:
    if (!n.dst || n.memsetWidth == 0 || n.memsetHeight == 0 || n.memsetDepth == 0) return bad;
    if (n.memsetElement != 1 && n.memsetElement != 2 && n.memsetElement != 4) return bad;
    if (n.memsetElement < 4 && n.memsetValue >> (8 * n.memsetElement)) return bad;
    if (reinterpret_cast<uintptr_t>(n.dst) % n.memsetElement) return bad;
    if (n.memsetHeight * n.memsetDepth > 1 &&
        (n.memsetPitch % n.memsetElement || n.memsetPitch / n.memsetElement < n.memsetWidth ||
         n.memsetSlice % n.memsetElement))
      return bad;
    break;
  case GraphNodeType::HOST:
    if (!n.hostFn) return bad;
    break;
  case GraphNodeType::EVENT_RECORD:
  case GraphNodeType::EVENT_WAIT:
    if (!n.eventHandle) return bad;
    break;
  case GraphNodeType::CHILD:
    if (n.bodies.size() != 1 || !n.bodies[0]) return bad;
    break;
  case GraphNodeType::CONDITIONAL:
    if (!n.condition == !n.condFn || n.bodies.empty()) return bad;
    if (n.condType == GraphCondType::WHILE && n.bodies.size() != 1) return bad;
    if (n.condType == GraphCondType::IF && n.bodies.size() > 2) return bad;
    if (n.condType > GraphCondType::SWITCH || (n.condFn && !n.bodies[0])) return bad;
    break;
  case GraphNodeType::MEMALLOC:
    if (!n.memory) return bad;
    break;
  case GraphNodeType::MEMFREE:
    if (!n.dst) return bad;
    break;
  case GraphNodeType::SEMAPHORE_SIGNAL:
  case GraphNodeType::SEMAPHORE_WAIT:
  case GraphNodeType::BATCH_MEM_OP:
    if (!n.action) return bad;
    break;
  case GraphNodeType::EMPTY:
    break;
  }
  return VGREResult::SUCCESS;
}

static bool contains(const Graph &graph, const Graph &other) {
  if (&graph == &other) return true;
  for (const auto &node : graph.nodes)
    for (const auto &body : node.bodies)
      if (contains(*body, other)) return true;
  return false;
}

static bool memoryNode(const GraphNode &n) {
  return n.type == GraphNodeType::MEMALLOC || n.type == GraphNodeType::MEMFREE;
}

VGREResult GraphManager::addNode(GraphId id, GraphNode node, uint64_t &outNodeId, bool moveBody) {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  const GraphPtr graph = graphOf(id);
  if (!graph) return VGREResult::ERR_INVALID_VALUE;

  if (node.edges.size() > node.deps.size()) return VGREResult::ERR_INVALID_VALUE;
  for (size_t i = 0; i < node.deps.size(); ++i) {
    if (!graph->find(node.deps[i])) return VGREResult::ERR_INVALID_VALUE;
    // The same node twice is an error, unless other ports are meant.
    for (size_t j = 0; j < i; ++j)
      if (node.deps[j] == node.deps[i] && node.edge(j) == node.edge(i)) return VGREResult::ERR_INVALID_VALUE;
  }

  // A conditional node by handle comes with empty graphs for the program to fill.
  const bool conditional = node.type == GraphNodeType::CONDITIONAL && node.condition;
  if (conditional) {
    if (node.condition->used) return VGREResult::ERR_INVALID_VALUE;
    bool above = false;   // the handle's graph is this one, or runs this one
    for (GraphPtr g = graph; g && !above; g = graphOf(g->parent)) above = g->id == node.condition->graph;
    if (!above) return VGREResult::ERR_INVALID_VALUE;
  }
  if (auto r = validateNode(node); r != VGREResult::SUCCESS) return r;

  if (memoryNode(node) && graph->parent) return VGREResult::ERR_INVALID_VALUE;
  if (node.type == GraphNodeType::MEMFREE) {
    const auto known = memory_.find(node.dst);
    const auto memory = known == memory_.end() ? nullptr : known->second.lock();
    if (!memory) return VGREResult::ERR_INVALID_VALUE;   // not the address of an allocation node
    // Once in a graph; and in the graph that allocates it, or in others, not both.
    for (GraphId by : memory->freedBy)
      if (by == id || by == memory->owner || id == memory->owner) return VGREResult::ERR_INVALID_VALUE;
    memory->freedBy.push_back(id);
    node.memory = memory;
  }

  if (!conditional)
    for (const auto &body : node.bodies)
      for (GraphPtr g = graph; g; g = graphOf(g->parent))
        if (contains(*body, *g)) return VGREResult::ERR_INVALID_VALUE;   // it would run itself

  if (node.type == GraphNodeType::CHILD) {
    const GraphPtr body = node.bodies[0];
    if (moveBody) {
      if (body->parent || graphOf(body->id) != body) return VGREResult::ERR_INVALID_VALUE;
    } else {
      if (runs(*body, [](const GraphNode &n) { return memoryNode(n) || n.condition != nullptr; }))
        return VGREResult::ERR_NOT_SUPPORTED;
      node.bodies[0] = copyGraph(*body, true);
    }
  } else if (conditional) {
    for (auto &body : node.bodies) {
      body = std::make_shared<Graph>();
      body->id = nextGraphId_++;
    }
    node.condition->used = true;
  }
  if (node.type == GraphNodeType::CHILD || conditional)
    for (auto &body : node.bodies) {
      body->parent = id;
      enter(body);
    }

  outNodeId = node.nodeId = newNodeId();
  if (node.type == GraphNodeType::MEMALLOC) node.memory->owner = id;
  graph->nodeIndex[outNodeId] = graph->nodes.size();
  graph->nodes.push_back(std::move(node));
  nodeGraph_[outNodeId] = id;
  return VGREResult::SUCCESS;
}

VGREResult GraphManager::removeNode(uint64_t nodeId) {
  GraphNode removed;   // freed without the lock
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  GraphPtr graph;
  if (!nodeOf(nodeId, &graph)) return VGREResult::ERR_INVALID_VALUE;
  if (runs(*graph, memoryNode)) return VGREResult::ERR_NOT_SUPPORTED;
  const size_t at = graph->nodeIndex.at(nodeId);
  removed = std::move(graph->nodes[at]);
  graph->nodes.erase(graph->nodes.begin() + static_cast<std::ptrdiff_t>(at));
  for (auto &node : graph->nodes)
    for (size_t i = node.deps.size(); i-- > 0;)
      if (node.deps[i] == nodeId) {
        node.deps.erase(node.deps.begin() + static_cast<std::ptrdiff_t>(i));
        if (i < node.edges.size()) node.edges.erase(node.edges.begin() + static_cast<std::ptrdiff_t>(i));
      }
  graph->reindex();
  nodeGraph_.erase(nodeId);
  if (removed.condition) removed.condition->used = false;
  for (const auto &body : removed.bodies)
    if (body->parent == graph->id) forget(body);
  return VGREResult::SUCCESS;
}

VGREResult GraphManager::getNode(uint64_t nodeId, GraphNode &out, GraphId *graph) const {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  GraphPtr of;
  const GraphNode *node = nodeOf(nodeId, &of);
  if (!node) return VGREResult::ERR_INVALID_VALUE;
  out = *node;
  if (graph) *graph = of->id;
  return VGREResult::SUCCESS;
}

// Everything but what makes it this node of this graph.
void GraphManager::takeParams(GraphNode &node, const GraphNode &params) {
  GraphNode taken = params;
  taken.nodeId = node.nodeId;
  taken.deps = std::move(node.deps);
  taken.edges = std::move(node.edges);
  taken.streamId = node.streamId;
  taken.attributes = std::move(node.attributes);   // have calls of their own
  if (node.type == GraphNodeType::KERNEL) {
    taken.cooperative = node.cooperative;
    taken.clusterDim = node.clusterDim;
  }
  node = std::move(taken);
}

VGREResult GraphManager::setNode(uint64_t nodeId, const GraphNode &params) {
  GraphPtr was;   // freed without the lock
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  GraphPtr graph;
  if (!nodeOf(nodeId, &graph)) return VGREResult::ERR_INVALID_VALUE;
  GraphNode &node = *graph->find(nodeId);
  if (node.type != params.type) return VGREResult::ERR_INVALID_VALUE;
  if (memoryNode(node) || node.type == GraphNodeType::CONDITIONAL) return VGREResult::ERR_NOT_SUPPORTED;
  if (auto r = validateNode(params); r != VGREResult::SUCCESS) return r;
  if (node.type != GraphNodeType::CHILD) {
    takeParams(node, params);
    return VGREResult::SUCCESS;
  }
  const GraphPtr from = params.bodies[0];
  for (GraphPtr g = graph; g; g = graphOf(g->parent))
    if (contains(*from, *g)) return VGREResult::ERR_INVALID_VALUE;
  if (runs(*from, [](const GraphNode &n) { return memoryNode(n) || n.condition != nullptr; }))
    return VGREResult::ERR_NOT_SUPPORTED;
  was = node.bodies[0];
  forget(was);
  node.bodies[0] = copyGraph(*from, true);
  node.bodies[0]->parent = graph->id;
  enter(node.bodies[0]);
  return VGREResult::SUCCESS;
}

VGREResult GraphManager::setAttribute(uint64_t nodeId, int attribute, const std::array<uint8_t, 64> &value) {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  GraphPtr graph;
  if (!nodeOf(nodeId, &graph)) return VGREResult::ERR_INVALID_VALUE;
  GraphNode &node = *graph->find(nodeId);
  if (node.type != GraphNodeType::KERNEL) return VGREResult::ERR_INVALID_VALUE;
  uint32_t v[3];
  std::memcpy(v, value.data(), sizeof v);
  if (attribute == 2) node.cooperative = v[0] != 0;
  if (attribute == 4) {
    const dim3 cluster(std::max(v[0], 1u), std::max(v[1], 1u), std::max(v[2], 1u));
    if (node.gridDim.x % cluster.x || node.gridDim.y % cluster.y || node.gridDim.z % cluster.z)
      return VGREResult::ERR_INVALID_VALUE;
    node.clusterDim = cluster;
  }
  node.attributes[attribute] = value;
  return VGREResult::SUCCESS;
}

VGREResult GraphManager::copyAttributes(uint64_t to, uint64_t from) {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  GraphPtr toGraph, fromGraph;
  if (!nodeOf(to, &toGraph) || !nodeOf(from, &fromGraph)) return VGREResult::ERR_INVALID_VALUE;
  GraphNode &a = *toGraph->find(to);
  const GraphNode &b = *fromGraph->find(from);
  if (a.type != GraphNodeType::KERNEL || b.type != GraphNodeType::KERNEL) return VGREResult::ERR_INVALID_VALUE;
  a.attributes = b.attributes;
  a.cooperative = b.cooperative;
  a.clusterDim = b.clusterDim;
  return VGREResult::SUCCESS;
}

} // namespace core
} // namespace vgre
