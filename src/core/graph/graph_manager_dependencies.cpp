// The edges of graphs.

#include "vgre/core/graph_manager.h"
#include <algorithm>
#include <unordered_set>

namespace vgre {
namespace core {

// Whether `to` depends on `from`, over any number of edges.
bool GraphManager::reaches(const Graph &graph, uint64_t from, uint64_t to) {
  std::vector<uint64_t> open{to};
  std::unordered_set<uint64_t> seen{to};
  while (!open.empty()) {
    const uint64_t at = open.back();
    open.pop_back();
    if (at == from) return true;
    for (uint64_t dep : graph.nodes[graph.nodeIndex.at(at)].deps)
      if (seen.insert(dep).second) open.push_back(dep);
  }
  return false;
}

bool GraphManager::runsAfter(GraphId id, uint64_t node, uint64_t before) const {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  const GraphPtr graph = graphOf(id);
  return graph && graph->find(node) && graph->find(before) && reaches(*graph, before, node);
}

static size_t findEdge(const GraphNode &node, uint64_t from, const GraphEdgeData &edge) {
  for (size_t i = 0; i < node.deps.size(); ++i)
    if (node.deps[i] == from && node.edge(i) == edge) return i;
  return node.deps.size();
}

VGREResult GraphManager::addDependencies(GraphId id, const uint64_t *from, const uint64_t *to,
                                         const GraphEdgeData *edges, size_t count) {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  const GraphPtr graph = graphOf(id);
  if (!graph || (count && (!from || !to))) return VGREResult::ERR_INVALID_VALUE;
  VGREResult result = VGREResult::SUCCESS;
  size_t added = 0;
  for (; added < count; ++added) {
    const GraphEdgeData edge = edges ? edges[added] : GraphEdgeData{};
    GraphNode *node = graph->find(to[added]);
    if (!node || !graph->find(from[added]) || findEdge(*node, from[added], edge) != node->deps.size() ||
        reaches(*graph, to[added], from[added])) {
      result = VGREResult::ERR_INVALID_VALUE;   // no such node, there already, or a cycle
      break;
    }
    node->edges.resize(node->deps.size());
    node->deps.push_back(from[added]);
    node->edges.push_back(edge);
  }
  if (result != VGREResult::SUCCESS)
    while (added-- > 0) {   // they are the last ones of their nodes
      GraphNode *node = graph->find(to[added]);
      node->deps.pop_back();
      node->edges.pop_back();
    }
  return result;
}

VGREResult GraphManager::removeDependencies(GraphId id, const uint64_t *from, const uint64_t *to,
                                            const GraphEdgeData *edges, size_t count) {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  const GraphPtr graph = graphOf(id);
  if (!graph || (count && (!from || !to))) return VGREResult::ERR_INVALID_VALUE;
  if (runs(*graph, [](const GraphNode &n) {
        return n.type == GraphNodeType::MEMALLOC || n.type == GraphNodeType::MEMFREE;
      }))
    return VGREResult::ERR_NOT_SUPPORTED;
  std::unordered_map<uint64_t, GraphNode> changed;   // the nodes afterwards, if it all works
  for (size_t i = 0; i < count; ++i) {
    const GraphNode *node = graph->find(to[i]);
    if (!node) return VGREResult::ERR_INVALID_VALUE;
    GraphNode &after = changed.try_emplace(to[i], *node).first->second;
    const size_t at = findEdge(after, from[i], edges ? edges[i] : GraphEdgeData{});
    if (at == after.deps.size()) return VGREResult::ERR_INVALID_VALUE;
    after.edges.resize(after.deps.size());
    after.deps.erase(after.deps.begin() + static_cast<std::ptrdiff_t>(at));
    after.edges.erase(after.edges.begin() + static_cast<std::ptrdiff_t>(at));
  }
  for (auto &[nodeId, after] : changed) *graph->find(nodeId) = std::move(after);
  return VGREResult::SUCCESS;
}

VGREResult GraphManager::getDependents(uint64_t nodeId, std::vector<uint64_t> &nodes,
                                       std::vector<GraphEdgeData> &edges) const {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  nodes.clear();
  edges.clear();
  GraphPtr graph;
  if (!nodeOf(nodeId, &graph)) return VGREResult::ERR_INVALID_VALUE;
  for (const auto &node : graph->nodes)
    for (size_t i = 0; i < node.deps.size(); ++i)
      if (node.deps[i] == nodeId) {
        nodes.push_back(node.nodeId);
        edges.push_back(node.edge(i));
      }
  return VGREResult::SUCCESS;
}

} // namespace core
} // namespace vgre
