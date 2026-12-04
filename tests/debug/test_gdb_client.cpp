// End-to-end CUDA-GDB stepping with a real, unmodified `gdb` client (§6.1).
//
// Boots the RSP server on a saxpy PTX kernel, then drives a stock gdb in batch
// mode over TCP: connect, list lanes as threads, set a breakpoint on the store
// instruction, continue to it, inspect rip and the PTX fma register, read the
// not-yet-written output element, stepi over the store, re-read the memory to
// see the store land, then continue to grid exit. Every assertion greps gdb's
// own output — if the stub misbehaves at the protocol level, gdb (not this
// test) is the judge.
//
// The debugger is VGRE_DEBUGGER if set, else the first of gdb-multiarch, gdb
// and lldb found on PATH (lldb speaks the same gdb-remote protocol — it is the
// debugger available on Apple Silicon). CI installs one on every platform.
#undef NDEBUG

#include "vgre/debug/gdb_rsp_server.h"
#include "vgre/debug/ptx_interpreter.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

using vgre::debug::GdbRspServer;
using vgre::debug::PtxInterpreter;

static int g_fail = 0;
#define CHECK(cond, msg)                                                   \
    do {                                                                   \
        if (!(cond)) {                                                     \
            std::printf("FAIL: %s  (%s:%d)\n", (msg), __FILE__, __LINE__); \
            ++g_fail;                                                      \
        }                                                                  \
    } while (0)

static const char* kSaxpy = R"(
.version 7.0
.target sm_52
.address_size 64
.visible .entry saxpy(
    .param .f32 saxpy_param_0,
    .param .u64 saxpy_param_1,
    .param .u64 saxpy_param_2,
    .param .u32 saxpy_param_3
)
{
    .reg .pred  %p<2>;
    .reg .f32   %f<5>;
    .reg .b32   %r<6>;
    .reg .b64   %rd<8>;
    ld.param.f32    %f1, [saxpy_param_0];
    ld.param.u64    %rd1, [saxpy_param_1];
    ld.param.u64    %rd2, [saxpy_param_2];
    ld.param.u32    %r2, [saxpy_param_3];
    cvta.to.global.u64  %rd3, %rd1;
    cvta.to.global.u64  %rd4, %rd2;
    mov.u32         %r3, %ctaid.x;
    mov.u32         %r4, %ntid.x;
    mov.u32         %r5, %tid.x;
    mad.lo.s32      %r1, %r3, %r4, %r5;
    setp.ge.s32     %p1, %r1, %r2;
    @%p1 bra        $L__BB0_2;
    mul.wide.s32    %rd5, %r1, 4;
    add.s64         %rd6, %rd3, %rd5;
    ld.global.f32   %f2, [%rd6];
    add.s64         %rd7, %rd4, %rd5;
    ld.global.f32   %f3, [%rd7];
    fma.rn.f32      %f4, %f2, %f1, %f3;
    st.global.f32   [%rd7], %f4;
$L__BB0_2:
    ret;
}
)";

static std::string run(const std::string& cmd) {
    std::string out;
#if defined(_WIN32)
    FILE* f = _popen((cmd + " 2>&1").c_str(), "r");
#else
    FILE* f = popen((cmd + " 2>&1").c_str(), "r");
#endif
    if (!f) return out;
    char buf[512];
    while (fgets(buf, sizeof(buf), f)) out += buf;
#if defined(_WIN32)
    _pclose(f);
#else
    pclose(f);
#endif
    return out;
}

static bool onPath(const std::string& tool) {
#if defined(_WIN32)
    return run("where " + tool).find(tool) != std::string::npos &&
           run("where " + tool).find("Could not find") == std::string::npos;
#else
    return run("command -v " + tool).find(tool) != std::string::npos;
#endif
}

// The debugger to drive: "gdb"-family or "lldb", plus its command.
struct Debugger { std::string cmd; bool lldb = false; };
static bool findDebugger(Debugger& d) {
    if (const char* e = std::getenv("VGRE_DEBUGGER"); e && e[0]) {
        d.cmd = e;
        d.lldb = d.cmd.find("lldb") != std::string::npos;
        return true;
    }
    for (const char* t : {"gdb-multiarch", "gdb"})
        if (onPath(t)) { d.cmd = t; return true; }
    if (onPath("lldb")) { d.cmd = "lldb"; d.lldb = true; return true; }
    return false;
}

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);   // keep output if anything goes wrong mid-session
    Debugger dbg;
    if (!findDebugger(dbg)) {
        std::printf("SKIP: no gdb or lldb on PATH (set VGRE_DEBUGGER)\n");
        return 77;
    }
    std::printf("debugger: %s\n", dbg.cmd.c_str());

    const int N = 8;
    std::vector<float> x(N), y(N), y0(N);
    for (int i = 0; i < N; ++i) { x[i] = 1.0f + i; y[i] = y0[i] = 4.0f * i; }
    float a = 2.0f;
    float* xp = x.data(); float* yp = y.data(); int n = N;
    void* args[] = {&a, &xp, &yp, &n};

    PtxInterpreter in(kSaxpy, "saxpy");
    int stPc = -1;
    for (int i = 0; i < (int)in.kernel().code.size(); ++i)
        if (in.kernel().code[i].op.rfind("st.global", 0) == 0) stPc = i;
    CHECK(stPc > 0, "found st.global pc");
    in.launch(1, N, args, 4);

    GdbRspServer srv(in);
    int port = srv.listen(0);
    CHECK(port > 0, "server listening");
    std::thread th([&] { srv.serve(); });

    // Expected values for the greps.
    const float f4 = 2.0f * x[0] + y0[0];      // fma result, thread 0
    uint32_t f4bits, y00bits, y0newbits;
    std::memcpy(&f4bits, &f4, 4);
    std::memcpy(&y00bits, &y0[0], 4);
    const float y0new = f4;
    std::memcpy(&y0newbits, &y0new, 4);

    // Double quotes work in both POSIX sh and cmd.exe; addresses are explicit hex.
    const unsigned long long yaddr = (unsigned long long)(uintptr_t)yp;
    char cmd[2048];
    if (!dbg.lldb) {
        std::snprintf(cmd, sizeof(cmd),
            "%s -nx -q -batch"
            " -ex \"set confirm off\" -ex \"set pagination off\""
            " -ex \"target remote 127.0.0.1:%d\""
            " -ex \"info threads\""
            " -ex \"break *0x%x\""
            " -ex \"continue\""
            " -ex \"info registers rip\""
            " -ex \"info registers ptx_f4\""
            " -ex \"x/1xw 0x%llx\""
            " -ex \"stepi\""
            " -ex \"x/1xw 0x%llx\""
            " -ex \"delete\""
            " -ex \"continue\"",
            dbg.cmd.c_str(), port, stPc, yaddr, yaddr);
    } else {
        std::snprintf(cmd, sizeof(cmd),
            "%s -b --no-lldbinit"
            " -o \"gdb-remote 127.0.0.1:%d\""
            " -o \"thread list\""
            " -o \"breakpoint set -a 0x%x\""
            " -o \"continue\""
            " -o \"register read rip\""
            " -o \"register read ptx_f4\""
            " -o \"memory read -s4 -fx -c1 0x%llx\""
            " -o \"thread step-inst\""
            " -o \"memory read -s4 -fx -c1 0x%llx\""
            " -o \"breakpoint delete -f\""
            " -o \"continue\"",
            dbg.cmd.c_str(), port, stPc, yaddr, yaddr);
    }
    std::printf("command: %s\n", cmd);
    std::string out = run(cmd);
    std::printf("--- debugger output ---\n%s\n--- end ---\n", out.c_str());

    CHECK(out.find("CTA 0 lane 0") != std::string::npos, "lanes shown as debugger threads");
    CHECK(out.find("lane 7") != std::string::npos, "all 8 lanes listed");
    CHECK(out.find(dbg.lldb ? "Breakpoint 1:" : "Breakpoint 1") != std::string::npos, "breakpoint planted");
    {
        char pat[64];
        std::snprintf(pat, sizeof(pat), "0x%x", stPc);
        char pat16[64];
        std::snprintf(pat16, sizeof(pat16), "0x%016x", stPc);   // lldb prints 64-bit registers zero-padded
        CHECK(out.find("rip") != std::string::npos &&
              (out.find(pat) != std::string::npos || out.find(pat16) != std::string::npos),
              "stopped rip == store pc");
    }
    {
        char pat[32];
        std::snprintf(pat, sizeof(pat), "0x%x", f4bits);
        char pat8[32];
        std::snprintf(pat8, sizeof(pat8), "0x%08x", f4bits);
        CHECK(out.find(pat) != std::string::npos || out.find(pat8) != std::string::npos,
              "ptx_f4 register readable in the debugger");
    }
    {
        char pre[32], post[32];
        std::snprintf(pre, sizeof(pre), "0x%08x", y00bits);
        std::snprintf(post, sizeof(post), "0x%08x", y0newbits);
        size_t first = out.find(pre);
        size_t after = out.find(post);
        CHECK(first != std::string::npos, "pre-store memory value visible");
        CHECK(after != std::string::npos && after > first, "post-stepi store visible");
    }
    CHECK(out.find("exited normally") != std::string::npos ||
          out.find("W00") != std::string::npos ||
          out.find("exited with status = 0") != std::string::npos ||
          out.find("Remote connection closed") != std::string::npos ||
          out.find("The program has no registers now") != std::string::npos,
          "grid ran to completion under the debugger");

    // The kernel finished under a real debugger session: results must be exact.
    bool exact = true;
    for (int i = 0; i < N; ++i)
        if (y[i] != a * x[i] + y0[i]) exact = false;
    CHECK(exact, "saxpy exact after the debugger session");

    srv.closeListener();
    th.join();

    if (g_fail == 0) { std::printf("test_gdb_client: ALL CHECKS PASSED (%s)\n", dbg.cmd.c_str()); return 0; }
    std::printf("test_gdb_client: %d FAILURE(S)\n", g_fail);
    return 1;
}
