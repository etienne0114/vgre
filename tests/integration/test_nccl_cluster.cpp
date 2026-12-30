// NCCL across two real processes joined by VGRE's TCP cluster (the master, and a forked
// worker), two ranks in each: every collective in every datatype and reduction, send and
// receive, groups with large transfers both ways, non-blocking communicators, split, shrink,
// windows, calls that do not match, an abort, a missing rank, and a process that ends.
#include <cstdio>
#if defined(_WIN32)
int main() { std::printf("SKIP (no fork on Windows)\n"); return 77; }
#else
#include "nccl.h"
#include "vgre/advanced/tcp_cluster.h"
#include "vgre/core/math/fp_quant_gemm.h"
#include "vgre/xla/half.h"

#include <arpa/inet.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <netinet/in.h>
#include <string>
#include <sys/socket.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

static std::atomic<int> gFails{0}, gChecks{0};
static thread_local int gRank = 0;
static void check(bool ok, const std::string& what) {
    ++gChecks;
    if (!ok) { ++gFails; std::printf("FAIL rank %d: %s\n", gRank, what.c_str()); }
}
static void ok(ncclResult_t r, const std::string& what) { check(r == ncclSuccess, what + " -> " + std::to_string(r)); }

static size_t esz(int t) { return t == 6 || t == 9 ? 2 : t == 2 || t == 3 || t == 7 ? 4 : t == 4 || t == 5 || t == 8 ? 8 : 1; }
static void st(int t, void* p, size_t i, double v) {
    switch (t) {
        case 0: static_cast<int8_t*>(p)[i] = static_cast<int8_t>(v); break;
        case 1: static_cast<uint8_t*>(p)[i] = static_cast<uint8_t>(v); break;
        case 2: static_cast<int32_t*>(p)[i] = static_cast<int32_t>(v); break;
        case 3: static_cast<uint32_t*>(p)[i] = static_cast<uint32_t>(v); break;
        case 4: static_cast<int64_t*>(p)[i] = static_cast<int64_t>(v); break;
        case 5: static_cast<uint64_t*>(p)[i] = static_cast<uint64_t>(v); break;
        case 6: static_cast<uint16_t*>(p)[i] = vgre::xla::f32_to_f16(static_cast<float>(v)); break;
        case 7: static_cast<float*>(p)[i] = static_cast<float>(v); break;
        case 8: static_cast<double*>(p)[i] = v; break;
        case 9: static_cast<uint16_t*>(p)[i] = vgre::xla::f32_to_bf16(static_cast<float>(v)); break;
        case 10: static_cast<uint8_t*>(p)[i] = vgre::quant::f32_to_e4m3(static_cast<float>(v)); break;
        default: static_cast<uint8_t*>(p)[i] = vgre::quant::f32_to_e5m2(static_cast<float>(v)); break;
    }
}

constexpr int N = 4;
static ncclUniqueId idOf(int k) {   // the same in both processes, as an application would send it
    ncclUniqueId id;
    std::memset(&id, k, sizeof id);
    return id;
}
using Buf = std::vector<unsigned char>;
// rank r's element i: 1 or 2, so that sums, products and averages of four are exact in every type
static double val(int r, size_t i) { return 1.0 + static_cast<double>((i >> r) & 1); }
static Buf make(int t, size_t n, const std::function<double(size_t)>& f) {
    Buf b(n * esz(t));
    for (size_t i = 0; i < n; ++i) st(t, b.data(), i, f(i));
    return b;
}
static double reduced(int t, int op, size_t i) {
    double x = val(0, i);
    for (int q = 1; q < N; ++q) {
        const double y = val(q, i);
        x = op == 1 ? x * y : op == 2 ? std::max(x, y) : op == 3 ? std::min(x, y) : x + y;
    }
    if (op == 4) x = t <= 5 ? static_cast<double>(static_cast<int>(x) / N) : x / N;
    return x;
}

static void collectives(ncclComm_t c, int r) {
    const size_t n = 257;
    for (int t = 0; t < ncclNumTypes; ++t) {
        const auto T = static_cast<ncclDataType_t>(t);
        const std::string tn = " type " + std::to_string(t);
        const Buf mine = make(t, n, [&](size_t i) { return val(r, i); });
        for (int op = 0; op < ncclNumOps; ++op) {
            const auto O = static_cast<ncclRedOp_t>(op);
            const std::string on = tn + " op " + std::to_string(op);
            const Buf want = make(t, n, [&](size_t i) { return reduced(t, op, i); });
            if (op == r) std::this_thread::sleep_for(std::chrono::milliseconds(2));   // each rank is late once
            Buf d(want.size(), 0xCD);
            ok(ncclAllReduce(mine.data(), d.data(), n, T, O, c, nullptr), "all-reduce" + on);
            check(d == want, "all-reduce result" + on);
            Buf ip = mine;
            ok(ncclAllReduce(ip.data(), ip.data(), n, T, O, c, nullptr), "all-reduce in place" + on);
            check(ip == want, "all-reduce in place result" + on);
            Buf rd(want.size(), 0xCD);
            const int root = op % N;
            ok(ncclReduce(mine.data(), rd.data(), n, T, O, root, c, nullptr), "reduce" + on);
            check(rd == (r == root ? want : Buf(want.size(), 0xCD)), "reduce result" + on);
            // reduce-scatter: 64 elements to each rank
            const size_t m = 64;
            const Buf rs = make(t, m * N, [&](size_t i) { return val(r, i); });
            const Buf rw = make(t, m, [&](size_t i) { return reduced(t, op, static_cast<size_t>(r) * m + i); });
            Buf ro(rw.size(), 0xCD);
            ok(ncclReduceScatter(rs.data(), ro.data(), m, T, O, c, nullptr), "reduce-scatter" + on);
            check(ro == rw, "reduce-scatter result" + on);
        }
        const size_t e = esz(t) * n;
        auto of = [&](int q) { return make(t, n, [&](size_t i) { return val(q, i); }); };
        for (int root = 0; root < N; ++root) {
            Buf b = r == root ? mine : Buf(e, 0xCD);
            ok(ncclBcast(b.data(), n, T, root, c, nullptr), "bcast" + tn);
            check(b == of(root), "bcast result" + tn);
            Buf o(e, 0xCD);
            ok(ncclBroadcast(r == root ? mine.data() : nullptr, o.data(), n, T, root, c, nullptr), "broadcast" + tn);
            check(o == of(root), "broadcast result" + tn);
            Buf ga(r == root ? e * N : 1, 0xCD), gw;
            ok(ncclGather(mine.data(), r == root ? ga.data() : nullptr, n, T, root, c, nullptr), "gather" + tn);
            for (int q = 0; q < N; ++q) { const Buf x = of(q); gw.insert(gw.end(), x.begin(), x.end()); }
            check(r != root || ga == gw, "gather result" + tn);
            Buf sc(e, 0xCD);
            ok(ncclScatter(r == root ? gw.data() : nullptr, sc.data(), n, T, root, c, nullptr), "scatter" + tn);
            check(sc == mine, "scatter result" + tn);
        }
        Buf all(e * N, 0xCD), want;
        for (int q = 0; q < N; ++q) { const Buf x = of(q); want.insert(want.end(), x.begin(), x.end()); }
        ok(ncclAllGather(mine.data(), all.data(), n, T, c, nullptr), "all-gather" + tn);
        check(all == want, "all-gather result" + tn);
        // all-to-all: rank a's block for rank b holds bytes 16 a + b
        Buf as(e * N), ar(e * N, 0xCD), aw(e * N);
        for (int q = 0; q < N; ++q) {
            std::memset(as.data() + static_cast<size_t>(q) * e, 16 * r + q, e);
            std::memset(aw.data() + static_cast<size_t>(q) * e, 16 * q + r, e);
        }
        ok(ncclAlltoAll(as.data(), ar.data(), n, T, c, nullptr), "all-to-all" + tn);
        check(ar == aw, "all-to-all result" + tn);
    }
    uint32_t a = r == 2 ? 0xF0000000u : 5u, b = 0;
    ok(ncclAllReduce(&a, &b, 1, ncclUint32, ncclMax, c, nullptr), "uint32 max");
    check(b == 0xF0000000u, "uint32 max above 2^31");
    ncclRedOp_t pm;
    float k = static_cast<float>(r + 1), x = 10, y = 0;
    ok(ncclRedOpCreatePreMulSum(&pm, &k, ncclFloat32, ncclScalarHostImmediate, c), "premul create");
    ok(ncclAllReduce(&x, &y, 1, ncclFloat32, pm, c, nullptr), "premul");
    check(y == 100, "premul: each rank's own scalar");
    ok(ncclRedOpCreatePreMulSum(&pm, &k, ncclFloat32, ncclScalarDevice, c), "premul create, device scalar");
    k = static_cast<float>(2 * r + 2);
    ok(ncclAllReduce(&x, &y, 1, ncclFloat32, pm, c, nullptr), "premul, device scalar");
    check(y == 200, "premul: the scalar as it is at the call");
    ok(ncclAllReduce(&x, &y, 0, ncclFloat32, ncclSum, c, nullptr), "no elements");
    check(y == 200, "no elements: nothing written");
}

static void groups(ncclComm_t c, int r) {
    // a ring of 6 MB messages, every rank sending and receiving at once, and an all-reduce
    const size_t n = 1500000;
    const int next = (r + 1) % N, prev = (r + N - 1) % N;
    std::vector<int> s(n), d(n, -1), t(n, r), u(n, -1);
    for (size_t i = 0; i < n; ++i) s[i] = static_cast<int>(i) * 4 + r;
    ncclGroupStart();
    ok(ncclSend(s.data(), n, ncclInt32, next, c, nullptr), "send");
    ok(ncclAllReduce(t.data(), u.data(), n, ncclInt32, ncclSum, c, nullptr), "all-reduce in a group");
    ok(ncclRecv(d.data(), n, ncclInt32, prev, c, nullptr), "recv");
    ok(ncclGroupEnd(), "group end");
    bool same = true;
    for (size_t i = 0; i < n; ++i) same = same && d[i] == static_cast<int>(i) * 4 + prev && u[i] == 6;
    check(same, "ring and all-reduce in a group");
    // two messages between one pair arrive in order
    int m[2] = {10 + r, 20 + r}, g[2] = {};
    const int peer = N - 1 - r;   // in the other process
    ncclGroupStart();
    for (int i = 0; i < 2; ++i) { ncclSend(&m[i], 1, ncclInt32, peer, c, nullptr); ncclRecv(&g[i], 1, ncclInt32, peer, c, nullptr); }
    ok(ncclGroupEnd(), "ordered messages");
    check(g[0] == 10 + peer && g[1] == 20 + peer, "messages in order");
    // outside a group: a blocking send meets its receive
    int v = r, w = -1;
    if (r < 2) { ok(ncclSend(&v, 1, ncclInt32, peer, c, nullptr), "send alone"); ok(ncclRecv(&w, 1, ncclInt32, peer, c, nullptr), "recv alone"); }
    else { ok(ncclRecv(&w, 1, ncclInt32, peer, c, nullptr), "recv alone"); ok(ncclSend(&v, 1, ncclInt32, peer, c, nullptr), "send alone"); }
    check(w == peer, "send and recv alone");
}

static void sumOver(ncclComm_t c, int want, const std::string& what, int mine) {
    int o = -1;
    ok(ncclAllReduce(&mine, &o, 1, ncclInt32, ncclSum, c, nullptr), what);
    check(o == want, what + " result " + std::to_string(o));
}

static void communicators(ncclComm_t c, int r) {
    int n = 0, q = -1;
    ncclComm_t s = nullptr;
    ok(ncclCommSplit(c, r % 2, -r, &s, nullptr), "split across processes");   // ranks {2, 0} and {3, 1}
    ncclCommCount(s, &n);
    ncclCommUserRank(s, &q);
    check(n == 2 && q == (r < 2 ? 1 : 0), "split: count and rank by key");
    sumOver(s, r % 2 ? 4 : 2, "all-reduce on a split", r);
    ok(ncclCommDestroy(s), "destroy split");
    s = nullptr;
    ok(ncclCommSplit(c, r / 2, r, &s, nullptr), "split within processes");
    sumOver(s, r < 2 ? 1 : 5, "all-reduce on a process's split", r);
    ok(ncclCommDestroy(s), "destroy split 2");
    s = c;
    ok(ncclCommSplit(c, r == 3 ? NCCL_SPLIT_NOCOLOR : 0, r, &s, nullptr), "split without rank 3");
    check((s == nullptr) == (r == 3), "no color, no communicator");
    if (s) { sumOver(s, 3, "all-reduce without rank 3", r); ncclCommDestroy(s); }

    ncclWindow_t w = nullptr;
    char mem[64];
    ok(ncclCommWindowRegister(c, mem, sizeof mem, &w, NCCL_WIN_DEFAULT), "window");
    check(w != nullptr, "window handle");
    ok(ncclCommWindowDeregister(c, w), "window deregister");

    // the ranks do not agree: every one of them is told, and the communicator goes on
    float a[8] = {}, b[8];
    check(ncclAllReduce(a, b, r == 1 ? 8 : 4, ncclFloat32, ncclSum, c, nullptr) == ncclInvalidUsage, "different counts");
    check((r == 2 ? ncclBroadcast(a, b, 4, ncclFloat32, 0, c, nullptr) : ncclAllReduce(a, b, 4, ncclFloat32, ncclSum, c, nullptr)) == ncclInvalidUsage,
          "different operations");
    float ga[16];   // as many bytes from every rank, but not the same operation
    check((r == 3 ? ncclGather(a, ga, 4, ncclFloat32, 0, c, nullptr) : ncclAllGather(a, ga, 4, ncclFloat32, c, nullptr)) == ncclInvalidUsage,
          "gather and all-gather");
    sumOver(c, 6, "after the mismatches", r);

    // non-blocking
    ncclConfig_t cfg = NCCL_CONFIG_INITIALIZER;
    cfg.blocking = 0;
    ncclComm_t nb = nullptr;
    auto settle = [](ncclComm_t x) {
        ncclResult_t e = ncclInProgress;
        for (int i = 0; i < 20000 && e == ncclInProgress; ++i) {
            ncclCommGetAsyncError(x, &e);
            if (e == ncclInProgress) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        return e;
    };
    ncclResult_t e = ncclCommInitRankConfig(&nb, N, idOf(41), r, &cfg);
    check((e == ncclInProgress || e == ncclSuccess) && nb && settle(nb) == ncclSuccess, "non-blocking creation");
    int x = r, y = -1;
    e = ncclAllReduce(&x, &y, 1, ncclInt32, ncclSum, nb, nullptr);
    check((e == ncclInProgress || e == ncclSuccess) && settle(nb) == ncclSuccess && y == 6, "non-blocking all-reduce");
    ok(ncclCommDestroy(nb), "destroy non-blocking");

    // a communicator whose ranks are all in this process
    ncclComm_t own = nullptr;
    ok(ncclCommInitRank(&own, 2, idOf(50 + r / 2), r % 2), "both ranks in one process");
    sumOver(own, r < 2 ? 1 : 5, "all-reduce in one process", r);
    ncclCommDestroy(own);
}

static void failures(int r) {
    // rank 0 aborts: the others' operation, posted before or after, ends
    ncclComm_t c = nullptr;
    ok(ncclCommInitRank(&c, N, idOf(60), r), "communicator to abort");
    int x = r, y = -1;
    const auto t0 = std::chrono::steady_clock::now();
    if (r == 0) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        ok(ncclCommAbort(c), "abort");
    } else {
        if (r == 3) std::this_thread::sleep_for(std::chrono::milliseconds(300));
        const ncclResult_t e = ncclAllReduce(&x, &y, 1, ncclInt32, ncclSum, c, nullptr);
        check(e == ncclRemoteError || (r == 1 && e == ncclInvalidUsage), "all-reduce of an aborted communicator -> " + std::to_string(e));
        ncclCommDestroy(c);
    }
    // an abort while nothing is in flight: what the others call later fails too
    ok(ncclCommInitRank(&c, N, idOf(62), r), "idle communicator to abort");
    if (r == 0) {
        ok(ncclCommAbort(c), "abort when idle");
    } else {
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        const ncclResult_t e = ncclAllReduce(&x, &y, 1, ncclInt32, ncclSum, c, nullptr);
        check(e == ncclRemoteError || (r == 1 && e == ncclInvalidUsage), "all-reduce after an abort -> " + std::to_string(e));
        ncclCommDestroy(c);
    }
    // a communicator's calls, windows and shrinks are counted apart: a failed first call is
    // not taken for the first shrink
    ok(ncclCommInitRank(&c, N, idOf(63), r), "communicator with a failed call");
    check(ncclAllReduce(&x, &y, r == 1 ? 0 : 1, ncclInt32, ncclSum, c, nullptr) == ncclInvalidUsage, "its first call fails");
    ncclWindow_t w = nullptr;
    ok(ncclCommWindowRegister(c, &x, sizeof x, &w, NCCL_WIN_DEFAULT), "its first window");
    ok(ncclCommWindowDeregister(c, w), "window deregister");
    if (r != 3) {
        ncclComm_t s = nullptr;
        int ex[1] = {3};
        ok(ncclCommShrink(c, ex, 1, &s, nullptr, NCCL_SHRINK_DEFAULT), "its first shrink");
        if (s) { sumOver(s, 3, "all-reduce after the first shrink", r); ncclCommDestroy(s); }
    }
    ncclCommDestroy(c);
    // revoke, then go on without rank 3
    ok(ncclCommInitRank(&c, N, idOf(61), r), "communicator to shrink");
    if (r != 3) {
        ncclComm_t s = nullptr;
        int ex[1] = {3};
        // rank 1 revokes when rank 0, of its process, already waits in the shrink
        if (r == 1) std::this_thread::sleep_for(std::chrono::milliseconds(200));
        // rank 2's first call waits when it revokes: it ends, and is not taken for the first shrink
        std::thread waits;
        if (r == 2) {
            waits = std::thread([&] {
                int a = 1, b = 0;
                check(ncclAllReduce(&a, &b, 1, ncclInt32, ncclSum, c, nullptr) != ncclSuccess, "a revoked call");
            });
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        ok(ncclCommRevoke(c, NCCL_REVOKE_DEFAULT), "revoke");
        if (waits.joinable()) waits.join();
        ok(ncclCommShrink(c, ex, 1, &s, nullptr, NCCL_SHRINK_ABORT), "shrink");
        if (s) { sumOver(s, 3, "all-reduce after the shrink", r); ncclCommDestroy(s); }
    }
    ncclCommDestroy(c);
    check(std::chrono::steady_clock::now() - t0 < std::chrono::seconds(20), "failures are noticed without a time-out");
}

static int run(int process, int port) {
    auto& tcm = vgre::advanced::TCPClusterManager::instance();
    if (tcm.initialize(process == 0, "127.0.0.1", port) != vgre::VGREResult::SUCCESS) { std::printf("process %d: cluster init failed\n", process); return 1; }
    for (int i = 0; process == 1 && i < 600 && !tcm.hasMaster(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(50));
    auto ranks = [&](const std::function<void(int)>& f) {
        std::vector<std::thread> t;
        for (int r = 2 * process; r < 2 * process + 2; ++r) t.emplace_back([&f, r] { gRank = r; f(r); });
        for (auto& x : t) x.join();
    };
    ranks([](int r) {
        ncclComm_t c = nullptr;
        ok(ncclCommInitRank(&c, N, idOf(7), r), "ncclCommInitRank across processes");
        if (!c) return;
        collectives(c, r);
        groups(c, r);
        communicators(c, r);
        ok(ncclCommDestroy(c), "destroy");
        failures(r);
    });
    // rank 4 of five never comes
    setenv("VGRE_NCCL_INIT_TIMEOUT", "1", 1);
    ranks([](int r) {
        ncclComm_t c = nullptr;
        const ncclResult_t e = ncclCommInitRank(&c, N + 1, idOf(70), r);
        check(e == ncclSystemError && !c, "a rank is missing -> " + std::to_string(e));
    });
    setenv("VGRE_NCCL_INIT_TIMEOUT", "60", 1);
    // the worker's process ends without a word while the master's ranks wait for it
    std::vector<ncclComm_t> last(2, nullptr);
    ranks([&](int r) { ok(ncclCommInitRank(&last[static_cast<size_t>(r % 2)], N, idOf(80), r), "last communicator"); });
    if (process == 1) {
        std::printf("process 1: %d checks, %d failed\n", gChecks.load(), gFails.load());
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        std::fflush(stdout);
        _exit(gFails ? 1 : 0);
    }
    std::vector<ncclComm_t> own(2, nullptr);   // of this process's ranks only
    ranks([&](int r) { ok(ncclCommInitRank(&own[static_cast<size_t>(r)], 2, idOf(81), r), "communicator of one process"); });
    const auto t0 = std::chrono::steady_clock::now();
    ranks([&](int r) {
        int x = r, y = -1;
        check(ncclAllReduce(&x, &y, 1, ncclInt32, ncclSum, last[static_cast<size_t>(r)], nullptr) == ncclRemoteError, "the other process is gone");
        check(!std::string(ncclGetLastError(last[static_cast<size_t>(r)])).empty(), "and the error is described");
        ncclCommDestroy(last[static_cast<size_t>(r)]);
    });
    check(std::chrono::steady_clock::now() - t0 < std::chrono::seconds(20), "its end is noticed without a time-out");
    tcm.shutdown();
    ranks([&](int r) {
        sumOver(own[static_cast<size_t>(r)], 1, "one process's communicator needs no cluster", r);
        ok(ncclCommDestroy(own[static_cast<size_t>(r)]), "destroy");
    });
    std::printf("process 0: %d checks, %d failed\n", gChecks.load(), gFails.load());
    return gFails ? 1 : 0;
}

int main() {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    setenv("VGRE_CLUSTER_DISCOVERY", "OFF", 1);
    setenv("VGRE_TCP_AUTH_TOKEN_FILE", "no_such_token_file", 1);
    setenv("VGRE_TCP_AUTH_TOKEN", "a_long_token_for_the_nccl_cluster_test", 1);
    setenv("VGRE_NCCL_INIT_TIMEOUT", "60", 1);
    setenv("VGRE_REDUCTION_TIMEOUT_MS", "60000", 1);
    // a free port, so that parallel test runs do not meet
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    socklen_t len = sizeof a;
    if (fd < 0 || bind(fd, reinterpret_cast<sockaddr*>(&a), sizeof a) || getsockname(fd, reinterpret_cast<sockaddr*>(&a), &len)) { std::perror("port"); return 1; }
    const int port = ntohs(a.sin_port);
    close(fd);
    const pid_t pid = fork();
    if (pid < 0) { std::perror("fork"); return 1; }
    if (pid == 0) {
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        _exit(run(1, port));
    }
    const int r0 = run(0, port);
    int status = 0;
    waitpid(pid, &status, 0);
    const int r1 = WIFEXITED(status) ? WEXITSTATUS(status) : 1;
    std::printf("NCCL cluster: %s\n", r0 == 0 && r1 == 0 ? "PASS" : "FAIL");
    return r0 || r1;
}
#endif
