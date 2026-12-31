#undef NDEBUG
#include "vgre/core/runtime_engine.h"
#include <iostream>
#include <cassert>

using namespace vgre;
using namespace vgre::core;

void test_graph_cycle() {
    auto& engine = RuntimeEngine::instance();
    engine.initialize();
    
    GraphId gid;
    engine.graphCreate(gid);
    
    // Create nodes
    uint64_t n1, n2;
    std::vector<ArgType> types;
    engine.graphAddKernelNode(gid, 0, "k1", {1,1,1}, {1,1,1}, nullptr, types, {}, n1);
    engine.graphAddKernelNode(gid, 0, "k2", {1,1,1}, {1,1,1}, nullptr, types, {}, n2);
    
    // Create a cycle: n1 -> n2 -> n1
    // n2 depends on n1
    engine.graphAddDependency(gid, n2, n1);
    
    std::cout << "--- Test: Graph Cycle Detection ---\n";
    
    GraphExecId execId;
    // This should pass (no cycle yet)
    VGREResult res = engine.graphInstantiate(gid, execId);
    assert(res == VGREResult::SUCCESS);
    std::cout << "  ✓ DAG instantiation passed (linear chain).\n";

    // Now the edge that would close the cycle, n1 after n2: refused, and the graph is as before
    res = engine.graphAddDependency(gid, n1, n2);
    if (res != VGREResult::ERR_INVALID_VALUE || engine.graphAddDependency(gid, n1, n1) != VGREResult::ERR_INVALID_VALUE) {
        std::cout << "  ✗ FAILURE: Cycle was NOT detected!\n";
        exit(1);
    }
    std::cout << "  ✓ Cycle detected and the edge rejected as expected.\n";
    if (engine.graphInstantiate(gid, execId) != VGREResult::SUCCESS) {
        std::cout << "  ✗ FAILURE: the rejected edge changed the graph\n";
        exit(1);
    }

    std::cout << "[PASS] Graph Cycle Detection\n";
    engine.shutdown();
}

int main() {
    test_graph_cycle();
    return 0;
}
