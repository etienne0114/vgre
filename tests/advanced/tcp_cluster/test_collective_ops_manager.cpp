/**
 * Unit tests for CollectiveOpsManager module (Task 39.4)
 *
 * Tests SIMD-optimized applyReduce (Sum) correctness for float, double, int32, int64.
 * allReduce/barrier return an error when the cluster is not running, and between a
 * connected master and worker (two managers over loopback TCP) give both the result:
 * every datatype and operation, either side first, data of many chunks both ways,
 * calls that do not match, time-outs, and a node that goes away. The same for gathers.
 */

#include "vgre/advanced/tcp_cluster/internal/collective_ops_manager.h"
#include "vgre/advanced/tcp_cluster.h"
#include "vgre/api/vgre_c_api.h"
#include "vgre/common/error_codes.h"
#include "vgre/common/types.h"
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdlib>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <cmath>
#include <cstring>
#include <iostream>
#include <vector>
#include <limits>

using namespace vgre::advanced;
using namespace vgre;

static void pass(const char* name) {
    std::cout << "[PASS] " << name << "\n";
}

// ─── applyReduce correctness ───────────────────────────────────────────────────

void test_applyReduce_float_small() {
    TCPClusterManager& mgr = TCPClusterManager::instance();
    CollectiveOpsManager cop(&mgr);

    float src[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    float dst[4] = {10.0f, 20.0f, 30.0f, 40.0f};
    cop.applyReduce(dst, src, 4, ReductionOp::Sum);

    assert(dst[0] == 11.0f);
    assert(dst[1] == 22.0f);
    assert(dst[2] == 33.0f);
    assert(dst[3] == 44.0f);
    pass("applyReduce_float_small");
}

void test_applyReduce_float_avx2_width() {
    // 8 floats = one AVX2 lane
    TCPClusterManager& mgr = TCPClusterManager::instance();
    CollectiveOpsManager cop(&mgr);

    float src[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    float dst[8] = {0};
    cop.applyReduce(dst, src, 8, ReductionOp::Sum);

    for (int i = 0; i < 8; ++i)
        assert(dst[i] == static_cast<float>(i + 1));
    pass("applyReduce_float_avx2_width");
}

void test_applyReduce_float_large_with_tail() {
    // 17 elements = 2 AVX2 lanes (16) + 1 tail
    TCPClusterManager& mgr = TCPClusterManager::instance();
    CollectiveOpsManager cop(&mgr);

    const size_t N = 17;
    float src[N], dst[N];
    for (size_t i = 0; i < N; ++i) { src[i] = static_cast<float>(i); dst[i] = 100.0f; }
    cop.applyReduce(dst, src, N, ReductionOp::Sum);

    for (size_t i = 0; i < N; ++i)
        assert(dst[i] == static_cast<float>(i) + 100.0f);
    pass("applyReduce_float_large_with_tail");
}

void test_applyReduce_double() {
    TCPClusterManager& mgr = TCPClusterManager::instance();
    CollectiveOpsManager cop(&mgr);

    double src[4] = {0.1, 0.2, 0.3, 0.4};
    double dst[4] = {1.0, 1.0, 1.0, 1.0};
    cop.applyReduce(dst, src, 4, ReductionOp::Sum);

    for (int i = 0; i < 4; ++i)
        assert(std::abs(dst[i] - (1.0 + src[i])) < 1e-10);
    pass("applyReduce_double");
}

void test_applyReduce_int32() {
    TCPClusterManager& mgr = TCPClusterManager::instance();
    CollectiveOpsManager cop(&mgr);

    int32_t src[8] = {1, -2, 3, -4, 5, -6, 7, -8};
    int32_t dst[8] = {100, 100, 100, 100, 100, 100, 100, 100};
    cop.applyReduce(dst, src, 8, ReductionOp::Sum);

    for (int i = 0; i < 8; ++i)
        assert(dst[i] == 100 + src[i]);
    pass("applyReduce_int32");
}

void test_applyReduce_int64() {
    TCPClusterManager& mgr = TCPClusterManager::instance();
    CollectiveOpsManager cop(&mgr);

    int64_t src[4] = {1000000LL, -2000000LL, 3000000LL, -4000000LL};
    int64_t dst[4] = {0, 0, 0, 0};
    cop.applyReduce(dst, src, 4, ReductionOp::Sum);

    for (int i = 0; i < 4; ++i)
        assert(dst[i] == src[i]);
    pass("applyReduce_int64");
}

void test_applyReduce_zero_elements() {
    // Reducing 0 elements must not crash
    TCPClusterManager& mgr = TCPClusterManager::instance();
    CollectiveOpsManager cop(&mgr);

    float src[1] = {999.0f};
    float dst[1] = {0.0f};
    cop.applyReduce(dst, src, 0, ReductionOp::Sum); // should be no-op
    assert(dst[0] == 0.0f);
    pass("applyReduce_zero_elements");
}

// ─── allReduce / barrier API linkage ──────────────────────────────────────────

void test_allReduce_not_initialized_returns_error() {
    TCPClusterManager& mgr = TCPClusterManager::instance();
    // Not initialized — must not crash and must return a non-SUCCESS error
    float data[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    VGREResult r = mgr.allReduce(data, 4, static_cast<int>(ArgType::FLOAT32));
    assert(r != VGREResult::SUCCESS);
    pass("allReduce_not_initialized_returns_error");
}

void test_barrier_not_initialized_returns_error() {
    TCPClusterManager& mgr = TCPClusterManager::instance();
    CollectiveOpsManager cop(&mgr);
    VGREResult r = cop.barrier();
    // Not initialized — must return an error
    assert(r != VGREResult::SUCCESS);
    pass("barrier_not_initialized_returns_error");
}

// ─── a connected master and worker ─────────────────────────────────────────────

static int g_failed = 0;
static void check(bool ok, const std::string& what) {
    if (ok) return;
    ++g_failed;
    std::cout << "[FAIL] " << what << std::endl;
}
static void setEnv(const char* k, const char* v) {
#if defined(_WIN32)
    _putenv_s(k, v);
#else
    setenv(k, v, 1);
#endif
}

struct Pair {
    TCPClusterManager master, worker;
    bool up = false;
    int port = 21711;
    Pair() {
        for (; port < 21731; ++port)
            if (master.initialize(true, "127.0.0.1", port) == VGREResult::SUCCESS) {
                worker.initialize(false, "127.0.0.1", port);
                break;
            }
        for (int i = 0; i < 600 && !up; ++i) {
            std::vector<TCPClusterManager::ClusterNodeInfo> nodes;
            master.getConnectedNodes(nodes);
            for (const auto& n : nodes) up = up || (!n.is_authenticating && worker.hasMaster());
            if (!up) std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
    }
    ~Pair() {
        worker.shutdown();
        master.shutdown();
    }
    // f on both sides at once, one of them later
    template <class F> void both(bool masterFirst, F f) {
        std::thread t([&] {
            if (masterFirst) std::this_thread::sleep_for(std::chrono::milliseconds(20));
            f(worker, 1);
        });
        if (!masterFirst) std::this_thread::sleep_for(std::chrono::milliseconds(20));
        f(master, 0);
        t.join();
    }
};

template <class T> static void reduceType(Pair& p, ArgType t, T a, T b, const T want[4], const char* name) {
    const ReductionOp ops[4] = {ReductionOp::Sum, ReductionOp::Prod, ReductionOp::Max, ReductionOp::Min};
    for (int o = 0; o < 4; ++o)
        p.both(o % 2 == 0, [&](TCPClusterManager& m, int side) {
            std::vector<T> v(1003, side ? b : a);
            const VGREResult r = m.allReduce(v.data(), v.size(), static_cast<int>(t), ops[o]);
            check(r == VGREResult::SUCCESS && v == std::vector<T>(1003, want[o]),
                  std::string("allReduce ") + name + " op " + std::to_string(o) + " side " + std::to_string(side) + " -> " + std::to_string(static_cast<int>(r)));
        });
}

void test_connected_pair(bool masterGoes) {
    Pair p;
    check(p.up, "the worker connects");
    const char* token = vgre_get_config("VGRE_TCP_AUTH_TOKEN");
    check(p.master.isSecurityEnabled() == (token && token[0]), "encrypted as configured");
    if (!p.up) return;
    { const float w[4] = {7, 12, 4, 3}; reduceType<float>(p, ArgType::FLOAT32, 3, 4, w, "f32"); }
    { const double w[4] = {7, 12, 4, 3}; reduceType<double>(p, ArgType::FLOAT64, 3, 4, w, "f64"); }
    { const int32_t w[4] = {-1, -12, 3, -4}; reduceType<int32_t>(p, ArgType::INT32, 3, -4, w, "i32"); }
    { const int64_t w[4] = {-1, -12, 3, -4}; reduceType<int64_t>(p, ArgType::INT64, 3, -4, w, "i64"); }
    { const uint32_t w[4] = {0xF0000002u, 0xE0000000u, 0xF0000000u, 2}; reduceType<uint32_t>(p, ArgType::UINT32, 0xF0000000u, 2, w, "u32"); }
    { const uint64_t w[4] = {0xF000000000000002ull, 0xE000000000000000ull, 0xF000000000000000ull, 2};
      reduceType<uint64_t>(p, ArgType::UINT64, 0xF000000000000000ull, 2, w, "u64"); }
    { const uint16_t w[4] = {0x4700, 0x4A00, 0x4400, 0x4200}; reduceType<uint16_t>(p, ArgType::FLOAT16, 0x4200, 0x4400, w, "f16"); }
    { const uint16_t w[4] = {0x40E0, 0x4140, 0x4080, 0x4040}; reduceType<uint16_t>(p, ArgType::BFLOAT16, 0x4040, 0x4080, w, "bf16"); }
    pass("allReduce_every_type_between_nodes");

    p.both(true, [](TCPClusterManager& m, int side) {
        std::vector<float> v(6000001);
        for (size_t i = 0; i < v.size(); ++i) v[i] = static_cast<float>(i % 1000) + static_cast<float>(side);
        const VGREResult r = m.allReduce(v.data(), v.size(), static_cast<int>(ArgType::FLOAT32));
        bool ok = r == VGREResult::SUCCESS;
        for (size_t i = 0; ok && i < v.size(); ++i) ok = v[i] == static_cast<float>(2 * (i % 1000) + 1);
        check(ok, "24 MB allReduce side " + std::to_string(side));
        check(m.allReduce(v.data(), 4, static_cast<int>(ArgType::POINTER)) == VGREResult::ERR_INVALID_VALUE, "pointers do not reduce");
        check(m.allReduce(v.data(), 0, static_cast<int>(ArgType::FLOAT32)) == VGREResult::SUCCESS, "no elements");
    });
    pass("allReduce_many_chunks");

    std::atomic<int> in{0};
    for (int k = 0; k < 6; ++k)
        p.both(k % 2 == 0, [&](TCPClusterManager& m, int side) {
            ++in;
            check(m.barrier() == VGREResult::SUCCESS && in >= 2 * k + 2, "barrier " + std::to_string(k) + " side " + std::to_string(side));
        });
    pass("barrier_between_nodes");

    // calls that do not match fail on both sides, and the next ones work
    p.both(true, [](TCPClusterManager& m, int side) {
        float v[8] = {};
        check(m.allReduce(v, side ? 8 : 4, static_cast<int>(ArgType::FLOAT32)) == VGREResult::ERR_INVALID_VALUE, "different counts");
        check(m.allReduce(v, 4, static_cast<int>(side ? ArgType::INT32 : ArgType::FLOAT32)) == VGREResult::ERR_INVALID_VALUE, "different types");
        v[0] = 1;
        check(m.allReduce(v, 4, static_cast<int>(ArgType::FLOAT32)) == VGREResult::SUCCESS && v[0] == 2, "after the mismatches");
    });
    // the master gives up; the worker's late data is refused, not taken for the next call's
    setEnv("VGRE_REDUCTION_TIMEOUT_MS", "300");
    {
        float v = 1;
        check(p.master.allReduce(&v, 1, static_cast<int>(ArgType::FLOAT32)) == VGREResult::ERR_TIMEOUT, "master times out");
    }
    setEnv("VGRE_REDUCTION_TIMEOUT_MS", "20000");
    {
        float v = 100;
        check(p.worker.allReduce(&v, 1, static_cast<int>(ArgType::FLOAT32)) == VGREResult::ERR_TIMEOUT, "the late worker is told");
    }
    p.both(false, [](TCPClusterManager& m, int) {
        float v = 5;
        check(m.allReduce(&v, 1, static_cast<int>(ArgType::FLOAT32)) == VGREResult::SUCCESS && v == 10, "after the time-out");
    });
    // the worker gives up: the master's next call meets its old data, and the answer to that
    // is not taken for the answer to the worker's next call
    setEnv("VGRE_REDUCTION_TIMEOUT_MS", "300");
    {
        float v = 100;
        check(p.worker.allReduce(&v, 1, static_cast<int>(ArgType::FLOAT32)) == VGREResult::ERR_TIMEOUT, "worker times out");
    }
    setEnv("VGRE_REDUCTION_TIMEOUT_MS", "20000");
    {
        float w = 7, a = 1, b = 2;
        std::thread t([&] { check(p.worker.allReduce(&w, 1, static_cast<int>(ArgType::FLOAT32)) == VGREResult::SUCCESS, "worker's next call"); });
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        check(p.master.allReduce(&a, 1, static_cast<int>(ArgType::FLOAT32)) == VGREResult::SUCCESS && a == 101, "old data");
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        check(p.master.allReduce(&b, 1, static_cast<int>(ArgType::FLOAT32)) == VGREResult::SUCCESS && b == 9, "new data");
        t.join();
        check(w == 9, "the worker's own answer");
    }
    pass("allReduce_mismatch_and_timeout");

    // gathers: two participants on the master's side, one on the worker's
    const std::pair<uint64_t, uint64_t> none{0, 0}, session{9, 9};
    auto bytes = [](int rank, size_t n) {
        std::vector<uint8_t> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = static_cast<uint8_t>(i * 7 + static_cast<size_t>(rank));
        return v;
    };
    for (int k = 0; k < 4; ++k) {
        const size_t n = k == 0 ? 0 : k == 1 ? 10 : 3000000;
        p.both(k % 2 == 0, [&](TCPClusterManager& m, int side) {
            const std::pair<uint64_t, uint64_t> key{100 + static_cast<uint64_t>(k), 1};
            std::vector<std::shared_ptr<CollectiveGather>> g;
            for (int r = side; r < 3; r += side ? 9 : 2) g.push_back(m.gatherPost(key, none, 3, static_cast<uint32_t>(r), bytes(r, n), 20000));
            for (auto& x : g) {
                const VGREResult r = m.gatherWait(x, true);
                bool ok = r == VGREResult::SUCCESS && x->parts.size() == 3;
                for (int q = 0; ok && q < 3; ++q) ok = x->parts[static_cast<uint32_t>(q)] == bytes(q, n);
                check(ok, "gather of " + std::to_string(n) + " bytes side " + std::to_string(side));
            }
        });
    }
    p.both(true, [&](TCPClusterManager& m, int side) {
        auto g = m.gatherPost({200, 1}, none, 2, 0, bytes(0, 5), 20000);   // both are rank 0
        check(m.gatherWait(g, true) == VGREResult::ERR_INVALID_VALUE, "two participants of one rank, side " + std::to_string(side));
        auto d = m.gatherPost({210 + static_cast<uint64_t>(side), 1}, none, 3, 0, bytes(0, 5), 20000);   // twice here
        auto e = m.gatherPost({210 + static_cast<uint64_t>(side), 1}, none, 3, 0, bytes(0, 5), 20000);
        check(m.gatherWait(d, true) == VGREResult::ERR_INVALID_VALUE && m.gatherWait(e, true) == VGREResult::ERR_INVALID_VALUE,
              "two participants of one rank in one process, side " + std::to_string(side));
        auto h = m.gatherPost({201, 1}, none, side ? 2 : 3, static_cast<uint32_t>(side), bytes(0, 5), 20000);
        check(m.gatherWait(h, true) == VGREResult::ERR_INVALID_VALUE, "participant counts differ, side " + std::to_string(side));
    });
    {
        auto g = p.worker.gatherPost({202, 1}, none, 3, 0, bytes(0, 5), 300);
        auto h = p.master.gatherPost({202, 1}, none, 3, 1, bytes(1, 5), 20000);
        check(p.worker.gatherWait(g, false) == VGREResult::ERR_BUSY, "not all in: busy");
        check(p.worker.gatherWait(g, true) == VGREResult::ERR_TIMEOUT, "a gather times out");
        check(p.master.gatherWait(h, true) == VGREResult::ERR_TIMEOUT, "and does on the other side");
        g = p.worker.gatherPost({203, 1}, none, 3, 0, bytes(0, 5), 20000);
        h = p.master.gatherPost({203, 1}, none, 3, 1, bytes(1, 5), 20000);
        p.master.gatherCancel(h, VGREResult::ERR_IO);
        check(p.worker.gatherWait(g, true) == VGREResult::ERR_IO, "a cancel reaches the other side");
        h = p.master.gatherPost({205, 1}, none, 2, 1, bytes(1, 5), 20000);
        p.master.gatherCancel(h, VGREResult::ERR_IO);
        const auto t0 = std::chrono::steady_clock::now();
        g = p.worker.gatherPost({205, 1}, none, 2, 0, bytes(0, 3000000), 20000);
        check(p.worker.gatherWait(g, true) == VGREResult::ERR_IO, "a part that comes after the cancel");
        // a session cancelled by the worker: what is pending and what is posted later
        g = p.master.gatherPost({206, 1}, {8, 8}, 2, 0, bytes(0, 5), 20000);
        p.worker.gatherSessionCancel({8, 8});
        check(p.master.gatherWait(g, true) == VGREResult::ERR_IO, "a pending gather of a cancelled session");
        g = p.master.gatherPost({207, 1}, {8, 8}, 2, 0, bytes(0, 5), 20000);
        check(p.master.gatherWait(g, true) == VGREResult::ERR_IO, "a later gather of a cancelled session");
        p.master.gatherSessionCancel({7, 7});
        g = p.worker.gatherPost({208, 1}, {7, 7}, 2, 1, bytes(0, 5), 20000);
        check(p.worker.gatherWait(g, true) == VGREResult::ERR_IO, "cancelled by the master, posted by the worker");
        check(std::chrono::steady_clock::now() - t0 < std::chrono::seconds(10), "told at once");
    }
    p.both(true, [&](TCPClusterManager& m, int side) {
        auto g = m.gatherPost(session, session, 2, static_cast<uint32_t>(side), {}, 20000);
        check(m.gatherWait(g, true) == VGREResult::SUCCESS, "session gather");
    });
    pass("gathers_between_nodes");

    if (masterGoes) {
        auto g = p.worker.gatherPost({204, 1}, session, 2, 0, bytes(0, 5), 60000);
        const auto t0 = std::chrono::steady_clock::now();
        p.master.shutdown();
        check(p.worker.gatherWait(g, true) == VGREResult::ERR_IO, "the master is gone");
        float v = 3;
        check(p.worker.allReduce(&v, 1, static_cast<int>(ArgType::FLOAT32)) != VGREResult::SUCCESS, "no all-reduce without it");
        check(std::chrono::steady_clock::now() - t0 < std::chrono::seconds(10), "noticed without the time-out");
        pass("master_gone");
        return;
    }
    // the worker goes away: what it took part in fails at once, a node-wide call goes on
    auto g = p.master.gatherPost({204, 1}, session, 2, 0, bytes(0, 5), 60000);
    const auto t0 = std::chrono::steady_clock::now();
    p.worker.shutdown();
    check(p.master.gatherWait(g, true) == VGREResult::ERR_IO, "the peer is gone");
    float v = 3;
    check(p.master.allReduce(&v, 1, static_cast<int>(ArgType::FLOAT32)) == VGREResult::SUCCESS && v == 3, "the master alone");
    check(std::chrono::steady_clock::now() - t0 < std::chrono::seconds(10), "noticed without the time-out");
    pass("worker_gone");
}

// Two workers: what one sends reaches the other, through the master.
void test_two_workers() {
    Pair p;
    check(p.up, "the first worker connects");
    TCPClusterManager second;
    const int port = p.port;
    check(second.initialize(false, "127.0.0.1", port) == VGREResult::SUCCESS, "the second worker starts");
    size_t ready = 0;
    for (int i = 0; i < 600 && ready < 2; ++i) {
        std::vector<TCPClusterManager::ClusterNodeInfo> nodes;
        p.master.getConnectedNodes(nodes);
        ready = 0;
        for (const auto& n : nodes) ready += !n.is_authenticating;
        if (!second.hasMaster() || !p.worker.hasMaster()) ready = 0;
        if (ready < 2) std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    check(ready == 2, "two workers connected");
    if (ready != 2) { second.shutdown(); return; }
    TCPClusterManager* nodes[3] = {&p.master, &p.worker, &second};
    auto all = [&](const std::function<void(TCPClusterManager&, int)>& f) {
        std::vector<std::thread> t;
        for (int i = 0; i < 3; ++i) t.emplace_back([&, i] { f(*nodes[i], i); });
        for (auto& x : t) x.join();
    };
    all([](TCPClusterManager& m, int node) {
        for (int k = 0; k < 5; ++k) {
            std::vector<int32_t> v(300001, (node + 1) * (k + 1));
            check(m.allReduce(v.data(), v.size(), static_cast<int>(ArgType::INT32)) == VGREResult::SUCCESS &&
                      v == std::vector<int32_t>(300001, 6 * (k + 1)), "allReduce of three nodes, node " + std::to_string(node));
            check(m.barrier() == VGREResult::SUCCESS, "barrier of three nodes");
        }
        for (uint64_t k = 0; k < 4; ++k) {   // each node one part, all to all
            auto g = m.gatherPost({300 + k, 1}, {0, 0}, 3, static_cast<uint32_t>(node), std::vector<uint8_t>(1200000 * k + 3, static_cast<uint8_t>(node + 1)), 20000);
            bool ok = m.gatherWait(g, true) == VGREResult::SUCCESS && g->parts.size() == 3;
            for (uint32_t q = 0; ok && q < 3; ++q) ok = g->parts[q] == std::vector<uint8_t>(1200000 * k + 3, static_cast<uint8_t>(q + 1));
            check(ok, "gather of three nodes, node " + std::to_string(node));
        }
        // only the workers take part: the master passes it on
        if (node) {
            auto g = m.gatherPost({310, 1}, {0, 0}, 2, static_cast<uint32_t>(node - 1), {static_cast<uint8_t>(node)}, 20000);
            check(m.gatherWait(g, true) == VGREResult::SUCCESS && g->parts[0][0] == 1 && g->parts[1][0] == 2, "gather between two workers");
        }
    });
    second.shutdown();
    pass("two_workers");
}

// ─── main ─────────────────────────────────────────────────────────────────────

int main() {
    std::cout << "=== CollectiveOpsManager Unit Tests ===\n";

    test_applyReduce_float_small();
    test_applyReduce_float_avx2_width();
    test_applyReduce_float_large_with_tail();
    test_applyReduce_double();
    test_applyReduce_int32();
    test_applyReduce_int64();
    test_applyReduce_zero_elements();
    test_allReduce_not_initialized_returns_error();
    test_barrier_not_initialized_returns_error();
    setEnv("VGRE_CLUSTER_DISCOVERY", "OFF");
    setEnv("VGRE_REDUCTION_TIMEOUT_MS", "20000");
    setEnv("VGRE_TCP_AUTH_TOKEN_FILE", "no_such_token_file");   // not this machine's
    for (const char* token : {"a_long_token_for_the_collective_ops_test", ""}) {   // encrypted, plain
        vgre_set_config("VGRE_TCP_AUTH_TOKEN", token);
        test_connected_pair(token[0] == 0);
        test_two_workers();
    }
    if (g_failed) {
        std::cout << g_failed << " checks FAILED\n";
        return 1;
    }

    std::cout << "\nAll CollectiveOpsManager unit tests PASSED.\n";
    return 0;
}
