// Thread-pool sizing and NUMA placement: the worker → node plan spreads
// workers over nodes in proportion to their CPUs, the default size follows the
// CPUs this process may use, and the pool still computes correctly with its
// placement applied (on a single-node machine nothing is pinned).
#undef NDEBUG
#include "vgre/xla/thread_pool.h"

#include <atomic>
#include <cstdio>
#include <vector>

using vgre::xla::ThreadPool;

static int g_fail = 0;
#define CHECK(c, m) do { if (!(c)) { std::printf("FAIL: %s (line %d)\n", m, __LINE__); ++g_fail; } } while (0)

static std::vector<unsigned> count(const std::vector<int>& plan, size_t nodes) {
    std::vector<unsigned> c(nodes, 0);
    for (int n : plan) ++c[(size_t)n];
    return c;
}

int main() {
    {   // two equal nodes: alternate, balanced
        auto plan = ThreadPool::planNodes({8, 8}, 16);
        CHECK(plan.size() == 16, "every worker is placed");
        auto c = count(plan, 2);
        CHECK(c[0] == 8 && c[1] == 8, "equal nodes get equal workers");
        CHECK(plan[0] == 0 && plan[1] == 1, "ties go to the lower node, then alternate");
    }
    {   // unequal nodes: proportional to CPUs
        auto c = count(ThreadPool::planNodes({12, 4}, 16), 2);
        CHECK(c[0] == 12 && c[1] == 4, "workers proportional to node CPUs");
    }
    {   // more workers than CPUs still spreads proportionally
        auto c = count(ThreadPool::planNodes({2, 2, 4}, 16), 3);
        CHECK(c[0] == 4 && c[1] == 4 && c[2] == 8, "oversubscription stays proportional");
    }
    {   // fewer workers than nodes; a node with no usable CPU gets none
        auto plan = ThreadPool::planNodes({4, 0, 4}, 2);
        CHECK(plan.size() == 2 && plan[0] == 0 && plan[1] == 2, "empty nodes are skipped");
        CHECK(ThreadPool::planNodes({}, 4).empty(), "no topology → no plan");
    }

    const unsigned cpus = ThreadPool::availableCpus();
    CHECK(cpus >= 1, "at least one CPU");
    ThreadPool& pool = ThreadPool::global();
    std::printf("available CPUs %u, pool concurrency %u\n", cpus, pool.concurrency());
    CHECK(pool.concurrency() <= cpus, "the pool never exceeds the CPUs it may use");
    const auto nodes = pool.workerNodes();
    CHECK(nodes.size() + 1 == pool.concurrency(), "one placement entry per worker");
    int pinned = 0;
    for (int n : nodes) pinned += n >= 0;
    std::printf("workers pinned to NUMA nodes: %d\n", pinned);

    std::vector<std::atomic<int>> hits(100000);
    pool.parallelFor((int64_t)hits.size(), 64, [&](int64_t i) { hits[(size_t)i].fetch_add(1); });
    bool once = true;
    for (auto& h : hits) once &= h.load() == 1;
    CHECK(once, "parallelFor visits every index exactly once");

    if (g_fail == 0) std::printf("PASS: thread-pool sizing and NUMA placement\n");
    return g_fail == 0 ? 0 : 1;
}
