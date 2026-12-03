// IPCManager cross-process authentication.
//
// Two separate OS processes must be able to share the authenticated VGRE global
// state: the first process initializes a fresh segment, the second attaches and
// verifies its HMAC with the shared per-user secret. (Before the per-user secret,
// every process used its own random key, so the second process always rejected
// the state as "possible hijacking" and cross-process telemetry never worked.)
#undef NDEBUG
#include "vgre/advanced/ipc_manager.h"

#include <cstdio>
#include <cstdlib>
#include <string>

#if defined(_WIN32)
#include <process.h>
#include <windows.h>
#else
#include <unistd.h>
#endif

using vgre::advanced::IPCManager;

static void setEnv(const char* k, const std::string& v) {
#if defined(_WIN32)
    _putenv_s(k, v.c_str());
#else
    setenv(k, v.c_str(), 1);
#endif
}

static int pid() {
#if defined(_WIN32)
    return _getpid();
#else
    return (int)getpid();
#endif
}

int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "child") {
        // Attach to the segment the parent created (same VGRE_SHM_SUFFIX, inherited).
        const bool ok = IPCManager::instance().initialize(false);
        std::printf("child: initialize(client) = %s\n", ok ? "ok" : "FAILED");
        IPCManager::instance().shutdown();
        return ok ? 0 : 1;
    }

    // A private segment for this test run.
    setEnv("VGRE_SHM_SUFFIX", "ipctest_" + std::to_string(pid()));

    const bool parentOk = IPCManager::instance().initialize(false);
    std::printf("parent: initialize(client) on a fresh segment = %s\n", parentOk ? "ok" : "FAILED");
    if (!parentOk) return 1;

    // Second process, same user: must authenticate the state the parent wrote.
    std::string cmd = std::string("\"") + argv[0] + "\" child";
#if defined(_WIN32)
    cmd = "\"" + cmd + "\"";   // cmd.exe strips one level of outer quotes
#endif
    const int rc = std::system(cmd.c_str());
    std::printf("parent: child exit status = %d\n", rc);

    IPCManager::instance().shutdown();
    if (rc != 0) {
        std::printf("FAIL: a second VGRE process could not authenticate the shared state\n");
        return 1;
    }
    std::printf("PASS: two processes share authenticated VGRE IPC state\n");
    return 0;
}
