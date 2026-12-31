// Graphs: creation, copies, destruction, and the index from node ids to graphs.

#include "vgre/core/graph_manager.h"
#include "vgre/common/logger.h"

namespace vgre {
namespace core {

const char *graphNodeTypeName(GraphNodeType type) {
  switch (type) {
  case GraphNodeType::KERNEL: return "KERNEL";
  case GraphNodeType::MEMCPY: return "MEMCPY";
  case GraphNodeType::CONDITIONAL: return "CONDITIONAL";
  case GraphNodeType::MEMSET: return "MEMSET";
  case GraphNodeType::HOST: return "HOST";
  case GraphNodeType::CHILD: return "CHILD";
  case GraphNodeType::EMPTY: return "EMPTY";
  case GraphNodeType::EVENT_RECORD: return "EVENT_RECORD";
  case GraphNodeType::EVENT_WAIT: return "EVENT_WAIT";
  case GraphNodeType::MEMALLOC: return "MEMALLOC";
  case GraphNodeType::MEMFREE: return "MEMFREE";
  case GraphNodeType::SEMAPHORE_SIGNAL: return "SEMAPHORE_SIGNAL";
  case GraphNodeType::SEMAPHORE_WAIT: return "SEMAPHORE_WAIT";
  case GraphNodeType::BATCH_MEM_OP: return "BATCH_MEM_OP";
  }
  return "UNKNOWN";
}

uint64_t GraphManager::newNodeId() {
  static std::atomic<uint64_t> next{1};
  return next.fetch_add(1, std::memory_order_relaxed);
}

GraphManager::GraphPtr GraphManager::graphOf(GraphId id) const {
  const auto it = graphs_.find(id);
  return it == graphs_.end() ? nullptr : it->second;
}

const GraphNode *GraphManager::nodeOf(uint64_t nodeId, GraphPtr *graph) const {
  const auto it = nodeGraph_.find(nodeId);
  if (it == nodeGraph_.end()) return nullptr;
  const GraphPtr g = graphOf(it->second);
  if (!g) return nullptr;
  if (graph) *graph = g;
  return g->find(nodeId);
}

void GraphManager::enter(const GraphPtr &graph) {
  if (!graphs_.emplace(graph->id, graph).second) return;
  for (const auto &node : graph->nodes) {
    nodeGraph_[node.nodeId] = graph->id;
    for (const auto &body : node.bodies) enter(body);
  }
}

void GraphManager::forget(const GraphPtr &graph) {
  if (!graphs_.erase(graph->id)) return;
  for (const auto &node : graph->nodes) {
    nodeGraph_.erase(node.nodeId);
    if (node.type == GraphNodeType::MEMFREE) {
      const auto memory = memory_.find(node.dst);
      if (memory != memory_.end())
        if (const auto m = memory->second.lock())
          for (size_t i = m->freedBy.size(); i-- > 0;)
            if (m->freedBy[i] == graph->id) m->freedBy.erase(m->freedBy.begin() + i);
    }
    for (const auto &body : node.bodies)
      if (body->parent == graph->id) forget(body);   // not one that is still the program's
  }
}

GraphManager::GraphPtr GraphManager::copyGraph(const Graph &from, bool newIds) {
  auto graph = std::make_shared<Graph>();
  graph->id = newIds ? nextGraphId_++ : from.id;
  graph->nodes = from.nodes;
  graph->userObjects = from.userObjects;
  graph->conditions = from.conditions;
  if (newIds) {
    graph->clonedFrom = from.id;
    for (auto &node : graph->nodes) {
      const uint64_t id = newNodeId();
      graph->cloneOf[node.nodeId] = id;
      node.nodeId = id;
    }
    for (auto &node : graph->nodes)
      for (auto &dep : node.deps) dep = graph->cloneOf.at(dep);
  }
  for (auto &node : graph->nodes)
    for (auto &body : node.bodies) {
      body = copyGraph(*body, newIds);
      body->parent = graph->id;
    }
  graph->reindex();
  return graph;
}

VGREResult GraphManager::createGraph(GraphId &outId) {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  auto graph = std::make_shared<Graph>();
  outId = graph->id = nextGraphId_++;
  graphs_.emplace(outId, std::move(graph));
  return VGREResult::SUCCESS;
}

bool GraphManager::graphExists(GraphId id) const {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  return graphs_.count(id) > 0;
}

std::shared_ptr<Graph> GraphManager::getGraph(GraphId id) const {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  return graphOf(id);
}

VGREResult GraphManager::destroyGraph(GraphId id) {
  GraphPtr graph;   // freed without the lock: that may run the destructors of user objects
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  graph = graphOf(id);
  if (!graph || graph->parent) return VGREResult::ERR_INVALID_VALUE;
  forget(graph);
  return VGREResult::SUCCESS;
}

bool GraphManager::runs(const Graph &graph, bool (*what)(const GraphNode &)) {
  for (const auto &node : graph.nodes) {
    if (what(node)) return true;
    for (const auto &body : node.bodies)
      if (runs(*body, what)) return true;
  }
  return false;
}

VGREResult GraphManager::cloneGraph(GraphId srcId, GraphId &outCloneId) {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  const GraphPtr from = graphOf(srcId);
  if (!from) return VGREResult::ERR_INVALID_VALUE;
  // CUDA clones no graph with nodes that stand for one thing: memory, or a condition's handle.
  if (runs(*from, [](const GraphNode &n) {
        return n.type == GraphNodeType::MEMALLOC || n.type == GraphNodeType::MEMFREE || n.condition != nullptr;
      }))
    return VGREResult::ERR_NOT_SUPPORTED;
  const GraphPtr graph = copyGraph(*from, true);
  enter(graph);
  outCloneId = graph->id;
  return VGREResult::SUCCESS;
}

VGREResult GraphManager::findNodeInClone(uint64_t originalNode, GraphId clone, uint64_t &outNode) const {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  const GraphPtr graph = graphOf(clone);
  if (!graph || !graph->clonedFrom) return VGREResult::ERR_INVALID_VALUE;
  const auto it = graph->cloneOf.find(originalNode);
  if (it == graph->cloneOf.end() || !graph->find(it->second)) return VGREResult::ERR_INVALID_VALUE;
  outNode = it->second;
  return VGREResult::SUCCESS;
}

} // namespace core
} // namespace vgre
