// What a graph looks like: its nodes, and a DOT description of it.

#include "vgre/core/graph_manager.h"
#include "vgre/common/logger.h"
#include <cstdio>
#include <sstream>

namespace vgre {
namespace core {

VGREResult GraphManager::getGraphNodes(GraphId id, std::vector<GraphNode> &outNodes) const {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  const GraphPtr graph = graphOf(id);
  if (!graph) return VGREResult::ERR_INVALID_VALUE;
  outNodes = graph->nodes;
  return VGREResult::SUCCESS;
}

static std::string dimensions(const dim3 &d) {
  return "(" + std::to_string(d.x) + "," + std::to_string(d.y) + "," + std::to_string(d.z) + ")";
}

static std::string address(const void *p) {
  std::ostringstream s;
  s << "0x" << std::hex << reinterpret_cast<uintptr_t>(p);
  return s.str();
}

static std::string escaped(const std::string &text) {
  std::string out;
  for (char c : text) {
    if (c == '"' || c == '\\') out += '\\';
    out += c;
  }
  return out;
}

static std::string describe(const GraphNode &n, bool verbose) {
  std::string label = graphNodeTypeName(n.type);
  switch (n.type) {
  case GraphNodeType::KERNEL:
    label += "\\n" + escaped(n.kernelName) + "\\ngrid" + dimensions(n.gridDim) + " block" + dimensions(n.blockDim);
    if (verbose) label += "\\n" + std::to_string(n.capturedArgs.size()) + " arguments, " + std::to_string(n.sharedMemBytes) + " bytes of shared memory";
    break;
  case GraphNodeType::MEMCPY:
    if (n.pitched.copy) {
      label += "\\n" + std::to_string(n.pitched.copy->width) + "x" + std::to_string(n.pitched.copy->height) + "x" +
               std::to_string(n.pitched.copy->depth) + " bytes";
      if (verbose) label += "\\n" + address(n.pitched.copy->src) + " to " + address(n.pitched.copy->dst);
    } else {
      label += n.kind == VGRE_MEMCPY_HOST_TO_DEVICE ? " host to device" : n.kind == VGRE_MEMCPY_DEVICE_TO_HOST ? " device to host" : " device to device";
      label += "\\n" + std::to_string(n.count) + " bytes";
      if (verbose) label += "\\n" + address(n.src) + " to " + address(n.dst);
    }
    break;
  case GraphNodeType::MEMSET:
    label += "\\nvalue " + std::to_string(n.memsetValue) + ", " + std::to_string(n.memsetWidth) + "x" +
             std::to_string(n.memsetHeight) + " elements of " + std::to_string(n.memsetElement) + " bytes";
    if (verbose) label += "\\n" + address(n.dst) + ", pitch " + std::to_string(n.memsetPitch);
    break;
  case GraphNodeType::MEMALLOC:
    label += "\\n" + std::to_string(n.memory->bytes) + " bytes";
    if (verbose) label += "\\n" + address(n.memory->block.get());
    break;
  case GraphNodeType::MEMFREE:
    if (verbose) label += "\\n" + address(n.dst);
    break;
  case GraphNodeType::HOST:
    if (verbose) label += "\\n" + address(reinterpret_cast<void *>(n.hostFn)) + "(" + address(n.hostUserData) + ")";
    break;
  case GraphNodeType::EVENT_RECORD:
  case GraphNodeType::EVENT_WAIT:
    if (verbose) label += "\\n" + address(n.eventHandle);
    break;
  case GraphNodeType::CONDITIONAL:
    label += n.condType == GraphCondType::IF ? " IF" : n.condType == GraphCondType::WHILE ? " WHILE" : " SWITCH";
    break;
  default:
    break;
  }
  return label;
}

static void writeDot(std::ostream &dot, const Graph &graph, bool verbose, const std::string &indent) {
  for (const auto &node : graph.nodes) {
    dot << indent << "node" << node.nodeId << " [label=\"[" << node.nodeId << "] " << describe(node, verbose) << "\"];\n";
    for (size_t i = 0; i < node.deps.size(); ++i) {
      dot << indent << "node" << node.deps[i] << " -> node" << node.nodeId;
      const GraphEdgeData edge = node.edge(i);
      if (!edge.plain()) dot << " [label=\"" << int(edge.fromPort) << " to " << int(edge.toPort) << "\"]";
      dot << ";\n";
    }
    for (size_t i = 0; i < node.bodies.size(); ++i) {
      const Graph &body = *node.bodies[i];
      dot << indent << "subgraph cluster_" << node.nodeId << "_" << i << " {\n"
          << indent << "  label=\"graph " << body.id << " of node " << node.nodeId << "\";\n";
      writeDot(dot, body, verbose, indent + "  ");
      dot << indent << "}\n";
      if (!body.nodes.empty())
        dot << indent << "node" << node.nodeId << " -> node" << body.nodes.front().nodeId << " [style=dashed];\n";
    }
  }
}

VGREResult GraphManager::debugDotPrint(GraphId id, const char *path, unsigned int flags) const {
  std::ostringstream dot;
  {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    const GraphPtr graph = graphOf(id);
    if (!graph) return VGREResult::ERR_INVALID_VALUE;
    dot << "digraph graph_" << id << " {\n  rankdir=TB;\n  node [shape=box];\n";
    writeDot(dot, *graph, flags != 0, "  ");
    dot << "}\n";
  }
  if (!path || !path[0]) {
    VGRE_LOG_INFO("GraphManager", "Graph " + std::to_string(id) + ":\n" + dot.str());
    return VGREResult::SUCCESS;
  }
  std::FILE *file = std::fopen(path, "w");
  if (!file) return VGREResult::ERR_INVALID_VALUE;
  const bool written = std::fputs(dot.str().c_str(), file) >= 0;
  return std::fclose(file) == 0 && written ? VGREResult::SUCCESS : VGREResult::ERR_IO;
}

} // namespace core
} // namespace vgre
