// Work-stealing fork-join thread pool — impl. See include/vgre/xla/thread_pool.h.

#include "vgre/xla/thread_pool.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>

#if defined(_WIN32)
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#elif defined(__linux__)
#  include <pthread.h>
#  include <sched.h>
#endif

namespace vgre {
namespace xla {

namespace {
// Which pool worker the current thread is (-1 = an external/caller thread).
// Used to push a job's tasks onto the submitter's own deque for locality.
thread_local int g_worker_index = -1;

// One NUMA node's CPUs (only those this process may use).
struct NumaNode {
#if defined(_WIN32)
    GROUP_AFFINITY affinity{};
#else
    std::vector<int> cpus;
#endif
    unsigned count = 0;
};

#if defined(__linux__)
// "0-3,8,10-11" → {0,1,2,3,8,10,11}
std::vector<int> parseCpuList(const std::string& text) {
    std::vector<int> out;
    std::stringstream ss(text);
    std::string part;
    while (std::getline(ss, part, ',')) {
        if (part.empty()) continue;
        const size_t dash = part.find('-');
        const int lo = std::atoi(part.c_str());
        const int hi = dash == std::string::npos ? lo : std::atoi(part.c_str() + dash + 1);
        for (int c = lo; c <= hi && c >= 0; ++c) out.push_back(c);
    }
    return out;
}
#endif

// The machine's NUMA nodes that hold CPUs this process may run on. Fewer than
// two → nothing to place.
std::vector<NumaNode> numaNodes() {
    std::vector<NumaNode> nodes;
#if defined(__linux__)
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    if (sched_getaffinity(0, sizeof(allowed), &allowed) != 0) return nodes;
    for (int n = 0; n < 1024; ++n) {
        std::ifstream f("/sys/devices/system/node/node" + std::to_string(n) + "/cpulist");
        if (!f) {
            if (n > 0) {   // node ids can be sparse; stop after a long gap
                bool any = false;
                for (int k = n + 1; k < n + 64 && !any; ++k)
                    any = (bool)std::ifstream("/sys/devices/system/node/node" + std::to_string(k) + "/cpulist");
                if (!any) break;
            }
            continue;
        }
        std::string list;
        std::getline(f, list);
        NumaNode node;
        for (int c : parseCpuList(list))
            if (c < CPU_SETSIZE && CPU_ISSET(c, &allowed)) node.cpus.push_back(c);
        node.count = (unsigned)node.cpus.size();
        if (node.count) nodes.push_back(std::move(node));
    }
#elif defined(_WIN32)
    ULONG highest = 0;
    if (!GetNumaHighestNodeNumber(&highest)) return nodes;
    for (USHORT n = 0; n <= (USHORT)highest; ++n) {
        NumaNode node;
        if (!GetNumaNodeProcessorMaskEx(n, &node.affinity) || node.affinity.Mask == 0) continue;
        KAFFINITY m = node.affinity.Mask;
        while (m) { node.count += (unsigned)(m & 1); m >>= 1; }
        nodes.push_back(node);
    }
#endif
    if (nodes.size() < 2) nodes.clear();
    return nodes;
}
}  // namespace

unsigned ThreadPool::availableCpus() {
#if defined(__linux__)
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    if (sched_getaffinity(0, sizeof(allowed), &allowed) == 0) {
        const int n = CPU_COUNT(&allowed);
        if (n > 0) return (unsigned)n;
    }
#endif
    return std::max(1u, std::thread::hardware_concurrency());
}

std::vector<int> ThreadPool::planNodes(const std::vector<unsigned>& nodeCpus, unsigned workers) {
    std::vector<int> plan;
    if (nodeCpus.empty()) return plan;
    std::vector<unsigned> load(nodeCpus.size(), 0);
    for (unsigned w = 0; w < workers; ++w) {
        int best = -1;
        for (size_t n = 0; n < nodeCpus.size(); ++n) {
            if (!nodeCpus[n]) continue;
            // compare load[n]/cpus[n] < load[best]/cpus[best] without division
            if (best < 0 || (uint64_t)load[n] * nodeCpus[(size_t)best] < (uint64_t)load[(size_t)best] * nodeCpus[n])
                best = (int)n;
        }
        if (best < 0) break;
        ++load[(size_t)best];
        plan.push_back(best);
    }
    return plan;
}

void ThreadPool::pinToNumaNodes() {
    workerNode_.assign(threads_.size(), -1);
    if (const char* e = std::getenv("VGRE_XLA_NUMA"); e && e[0] == '0') return;
    const std::vector<NumaNode> nodes = numaNodes();
    if (nodes.empty()) return;
    std::vector<unsigned> sizes;
    for (const auto& n : nodes) sizes.push_back(n.count);
    // The caller thread is worker "−1" and stays where the OS put it; plan the
    // pool's workers plus one slot for it so the split covers every thread.
    const std::vector<int> plan = planNodes(sizes, (unsigned)threads_.size() + 1);
    for (size_t i = 0; i < threads_.size() && i + 1 < plan.size(); ++i) {
        const NumaNode& node = nodes[(size_t)plan[i + 1]];
#if defined(__linux__)
        cpu_set_t set;
        CPU_ZERO(&set);
        for (int c : node.cpus) CPU_SET(c, &set);
        if (pthread_setaffinity_np(threads_[i].native_handle(), sizeof(set), &set) == 0)
            workerNode_[i] = plan[i + 1];
#elif defined(_WIN32)
        GROUP_AFFINITY ga = node.affinity;
        if (SetThreadGroupAffinity((HANDLE)threads_[i].native_handle(), &ga, nullptr))
            workerNode_[i] = plan[i + 1];
#else
        (void)node;
#endif
    }
}

ThreadPool::ThreadPool(unsigned workers) {
    workers_.reserve(workers);
    for (unsigned i = 0; i < workers; ++i) workers_.push_back(std::make_unique<Worker>());
    threads_.reserve(workers);
    for (unsigned i = 0; i < workers; ++i)
        threads_.emplace_back([this, i] { workerLoop(static_cast<int>(i)); });
    pinToNumaNodes();
}

ThreadPool::~ThreadPool() {
    stop_.store(true, std::memory_order_release);
    wake_cv_.notify_all();
    for (auto& t : threads_)
        if (t.joinable()) t.join();
}

void ThreadPool::push(int worker, std::function<void()> task) {
    {
        Worker& w = *workers_[worker];
        std::lock_guard<std::mutex> lk(w.m);
        w.dq.push_back(std::move(task));
    }
    pending_.fetch_add(1, std::memory_order_release);
    wake_cv_.notify_one();
}

bool ThreadPool::tryRunOne(int self) {
    std::function<void()> task;
    {
        Worker& w = *workers_[self];
        std::lock_guard<std::mutex> lk(w.m);
        if (!w.dq.empty()) {
            task = std::move(w.dq.back());  // own: LIFO (cache-warm)
            w.dq.pop_back();
        }
    }
    if (!task) {
        const int n = static_cast<int>(workers_.size());
        for (int k = 1; k <= n; ++k) {           // steal from others: FIFO
            int v = (self + k) % n;
            Worker& w = *workers_[v];
            std::lock_guard<std::mutex> lk(w.m);
            if (!w.dq.empty()) {
                task = std::move(w.dq.front());
                w.dq.pop_front();
                break;
            }
        }
    }
    if (task) {
        pending_.fetch_sub(1, std::memory_order_acq_rel);
        task();
        return true;
    }
    return false;
}

void ThreadPool::workerLoop(int index) {
    g_worker_index = index;
    while (!stop_.load(std::memory_order_acquire)) {
        if (!tryRunOne(index)) {
            std::unique_lock<std::mutex> lk(wake_m_);
            wake_cv_.wait_for(lk, std::chrono::milliseconds(2), [this] {
                return stop_.load(std::memory_order_acquire) ||
                       pending_.load(std::memory_order_acquire) > 0;
            });
        }
    }
}

void ThreadPool::parallelFor(int64_t count, int64_t grain,
                             const std::function<void(int64_t)>& body) {
    if (count <= 0) return;
    if (grain < 1) grain = 1;
    int64_t chunks = (count + grain - 1) / grain;
    if (workers_.empty() || chunks <= 1) {        // serial fallback
        for (int64_t i = 0; i < count; ++i) body(i);
        return;
    }
    // The submitter pushes onto its own deque (worker 0 for external threads),
    // spreading chunks round-robin; a shared counter tracks completion. `body`
    // and `done` outlive every task because we block below until done == 0.
    auto done = std::make_shared<std::atomic<int64_t>>(chunks);
    int self = g_worker_index < 0 ? 0 : g_worker_index;
    const int nw = static_cast<int>(workers_.size());
    for (int64_t c = 0; c < chunks; ++c) {
        int64_t lo = c * grain, hi = std::min(count, lo + grain);
        push(static_cast<int>((self + c) % nw), [&body, lo, hi, done] {
            for (int64_t i = lo; i < hi; ++i) body(i);
            done->fetch_sub(1, std::memory_order_acq_rel);
        });
    }
    // Participate until *this* job is finished (may also run others' tasks).
    while (done->load(std::memory_order_acquire) > 0) {
        if (!tryRunOne(self)) std::this_thread::yield();
    }
}

ThreadPool& ThreadPool::global() {
    // Worker count from VGRE_XLA_THREADS (total threads incl. caller). The pool
    // holds total-1 workers; total==1 → 0 workers → everything runs serially.
    static ThreadPool pool([] {
        const unsigned hw = availableCpus();
        unsigned total = hw;
        if (const char* e = std::getenv("VGRE_XLA_THREADS")) {
            long v = std::strtol(e, nullptr, 10);
            if (v >= 1) total = std::min<unsigned>(static_cast<unsigned>(v), hw);
        }
        return total > 0 ? total - 1 : 0;
    }());
    return pool;
}

}  // namespace xla
}  // namespace vgre
