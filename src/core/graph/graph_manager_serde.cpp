// Graphs as JSON: the nodes' types, kernels, sizes and dependencies, with the graphs that child
// and conditional nodes run. Addresses belong to one process and are not written.

#include "vgre/core/graph_manager.h"
#include "vgre/common/logger.h"
#include <cctype>
#include <cstdlib>
#include <sstream>

namespace vgre {
namespace core {

namespace {

std::string quoted(const std::string &s) {
  std::string out = "\"";
  for (char c : s) {
    if (c == '"' || c == '\\') (out += '\\') += c;
    else if (c == '\n') out += "\\n";
    else if (c == '\r') out += "\\r";
    else if (c == '\t') out += "\\t";
    else out += c;
  }
  return out + "\"";
}

void write(std::ostream &j, const dim3 &d) { j << "[" << d.x << "," << d.y << "," << d.z << "]"; }

void write(std::ostream &j, const Graph &graph) {
  j << "{\"nodes\":[";
  const char *comma = "";
  for (const auto &n : graph.nodes) {
    j << comma << "{\"id\":" << n.nodeId << ",\"type\":" << quoted(graphNodeTypeName(n.type)) << ",\"deps\":[";
    comma = ",";
    for (size_t i = 0; i < n.deps.size(); ++i) {
      const GraphEdgeData e = n.edge(i);
      j << (i ? "," : "") << "[" << n.deps[i] << "," << int(e.fromPort) << "," << int(e.toPort) << "," << int(e.type) << "]";
    }
    j << "]";
    if (n.type == GraphNodeType::KERNEL) {
      j << ",\"kernel\":" << quoted(n.kernelName) << ",\"grid\":";
      write(j, n.gridDim);
      j << ",\"block\":";
      write(j, n.blockDim);
      j << ",\"sharedBytes\":" << n.sharedMemBytes;
    } else if (n.type == GraphNodeType::MEMCPY) {
      j << ",\"bytes\":" << n.count << ",\"kind\":" << n.kind;
    } else if (n.type == GraphNodeType::MEMSET) {
      j << ",\"value\":" << n.memsetValue << ",\"element\":" << n.memsetElement << ",\"pitch\":" << n.memsetPitch
        << ",\"width\":" << n.memsetWidth << ",\"height\":" << n.memsetHeight << ",\"depth\":" << n.memsetDepth
        << ",\"slice\":" << n.memsetSlice;
    } else if (n.type == GraphNodeType::CONDITIONAL) {
      j << ",\"condition\":" << int(n.condType) << ",\"maxIterations\":" << n.maxIterations;
    }
    if (!n.bodies.empty()) {
      j << ",\"graphs\":[";
      for (size_t i = 0; i < n.bodies.size(); ++i) {
        if (i) j << ",";
        write(j, *n.bodies[i]);
      }
      j << "]";
    }
    j << "}";
  }
  j << "]}";
}

struct Reader {
  const std::string &s;
  size_t at = 0;
  int depth = 0;

  bool take(char c) {
    while (at < s.size() && std::isspace(static_cast<unsigned char>(s[at]))) ++at;
    if (at >= s.size() || s[at] != c) return false;
    ++at;
    return true;
  }
  bool text(std::string &out) {
    out.clear();
    if (!take('"')) return false;
    for (; at < s.size() && s[at] != '"'; ++at) {
      if (s[at] != '\\') { out += s[at]; continue; }
      if (++at >= s.size()) return false;
      out += s[at] == 'n' ? '\n' : s[at] == 'r' ? '\r' : s[at] == 't' ? '\t' : s[at];
    }
    return at < s.size() && s[at++] == '"';
  }
  template <typename T> bool number(T &out) {
    while (at < s.size() && std::isspace(static_cast<unsigned char>(s[at]))) ++at;
    if (at >= s.size() || !std::isdigit(static_cast<unsigned char>(s[at]))) return false;
    char *end = nullptr;
    out = static_cast<T>(std::strtoull(s.c_str() + at, &end, 10));
    at = static_cast<size_t>(end - s.c_str());
    return true;
  }
  // '[' items ']' and '{' "key": items '}'
  template <typename F> bool list(F item) {
    if (!take('[')) return false;
    if (take(']')) return true;
    do if (!item()) return false; while (take(','));
    return take(']');
  }
  template <typename F> bool object(F field) {
    if (!take('{')) return false;
    if (take('}')) return true;
    do {
      std::string key;
      if (!text(key) || !take(':') || !field(key)) return false;
    } while (take(','));
    return take('}');
  }
  bool dims(dim3 &d) {
    return take('[') && number(d.x) && take(',') && number(d.y) && take(',') && number(d.z) && take(']');
  }

  bool node(GraphNode &n) {
    return object([&](const std::string &key) {
      if (key == "id") return number(n.nodeId);
      if (key == "type") {
        std::string name;
        if (!text(name)) return false;
        for (int t = 0; t <= static_cast<int>(GraphNodeType::BATCH_MEM_OP); ++t)
          if (name == graphNodeTypeName(static_cast<GraphNodeType>(t))) {
            n.type = static_cast<GraphNodeType>(t);
            return true;
          }
        return false;
      }
      if (key == "deps")
        return list([&] {
          uint64_t dep = 0;
          GraphEdgeData e;
          if (!(take('[') && number(dep) && take(',') && number(e.fromPort) && take(',') && number(e.toPort) && take(',') &&
                number(e.type) && take(']')))
            return false;
          n.deps.push_back(dep);
          n.edges.push_back(e);
          return true;
        });
      if (key == "kernel") return text(n.kernelName);
      if (key == "grid") return dims(n.gridDim);
      if (key == "block") return dims(n.blockDim);
      if (key == "sharedBytes") return number(n.sharedMemBytes);
      if (key == "bytes") return number(n.count);
      if (key == "kind") return number(n.kind);
      if (key == "value") return number(n.memsetValue);
      if (key == "element") return number(n.memsetElement);
      if (key == "pitch") return number(n.memsetPitch);
      if (key == "width") return number(n.memsetWidth);
      if (key == "height") return number(n.memsetHeight);
      if (key == "depth") return number(n.memsetDepth);
      if (key == "slice") return number(n.memsetSlice);
      if (key == "maxIterations") return number(n.maxIterations);
      if (key == "condition") {
        int type = 0;
        if (!number(type) || type > 2) return false;
        n.condType = static_cast<GraphCondType>(type);
        return true;
      }
      if (key == "graphs")
        return list([&] {
          n.bodies.push_back(std::make_shared<Graph>());
          return graph(*n.bodies.back());
        });
      return false;
    });
  }

  bool graph(Graph &g) {
    if (++depth > 64) return false;
    const bool ok = object([&](const std::string &key) {
      return key == "nodes" && list([&] {
        g.nodes.emplace_back();
        return node(g.nodes.back());
      });
    });
    --depth;
    if (!ok) return false;
    g.reindex();
    if (g.nodeIndex.size() != g.nodes.size()) return false;
    for (const auto &n : g.nodes)
      for (uint64_t dep : n.deps)
        if (!g.find(dep)) return false;
    return true;
  }
};

} // namespace

VGREResult GraphManager::serializeGraph(GraphId id, std::string &outJson) const {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  const GraphPtr graph = graphOf(id);
  if (!graph) return VGREResult::ERR_INVALID_VALUE;
  std::ostringstream json;
  write(json, *graph);
  outJson = json.str();
  return VGREResult::SUCCESS;
}

VGREResult GraphManager::deserializeGraph(const std::string &json, GraphId &outId) {
  Graph read;
  if (!Reader{json}.graph(read)) return VGREResult::ERR_INVALID_VALUE;
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  const GraphPtr graph = copyGraph(read, true);   // with ids of this process
  graph->clonedFrom = 0;
  graph->cloneOf.clear();
  enter(graph);
  outId = graph->id;
  return VGREResult::SUCCESS;
}

} // namespace core
} // namespace vgre
