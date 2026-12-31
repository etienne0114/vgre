#ifndef VGRE_CORE_GRAPH_OPTIMIZER_H
#define VGRE_CORE_GRAPH_OPTIMIZER_H

#include "vgre/common/error_codes.h"

namespace vgre {
namespace core {

class Graph;
struct GraphNode;

// Makes one kernel of two that run one after the other on the same grid, where that changes no
// result and the roofline model expects it to pay. For the copy of a graph a launch runs: the
// nodes it leaves no longer correspond to the program's.
class GraphOptimizer {
public:
    static VGREResult optimize(Graph& graph);
    // Nodes after the ones they depend on; otherwise in the order they were added.
    static VGREResult sortTopologically(Graph& graph);

private:
    static bool areFusible(const GraphNode& a, const GraphNode& b);
    static VGREResult fuseNodes(Graph& graph, size_t idxA, size_t idxB);
};

} // namespace core
} // namespace vgre

#endif // VGRE_CORE_GRAPH_OPTIMIZER_H
