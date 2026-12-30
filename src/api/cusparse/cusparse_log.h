// cuSPARSE's logger (cusparseLogger*, CUSPARSE_LOG_LEVEL / CUSPARSE_LOG_MASK / CUSPARSE_LOG_FILE):
// the generic API's calls log their status at level 5 (API trace) and their failures at level
// 1 (error), to the callback, the file, or stdout. NVIDIA's legacy API does not log.
#pragma once

#include "vgre/api/cusparse_shim.h"

#include <atomic>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>

#ifdef _WIN32
#include <process.h>
#define VGRE_SP_PID _getpid()
#else
#include <unistd.h>
#define VGRE_SP_PID getpid()
#endif

namespace vgre_sps {
struct Logger {
    std::mutex mu;
    std::atomic<int> mask{0};
    bool disabled = false;
    FILE* file = nullptr;
    bool ownFile = false;
    cusparseLoggerCallback_t callback = nullptr;
};
inline bool openLogFileLocked(Logger& L, const char* name) {
    std::string path;
    for (const char* p = name; *p; ++p) {
        if (p[0] == '%' && p[1] == 'i') {
            path += std::to_string(static_cast<long>(VGRE_SP_PID));
            ++p;
        } else {
            path += *p;
        }
    }
    FILE* f = std::fopen(path.c_str(), "a");
    if (!f) return false;
    if (L.ownFile && L.file) std::fclose(L.file);
    L.file = f;
    L.ownFile = true;
    return true;
}
inline Logger& logger() {
    static Logger* l = [] {   // kept alive past static destruction; the environment read once
        Logger* x = new Logger;
        if (const char* lv = std::getenv("CUSPARSE_LOG_LEVEL")) {
            const int level = std::atoi(lv);
            x->mask = level <= 0 ? 0 : (1 << (level > 5 ? 5 : level)) - 1;
        }
        if (const char* m = std::getenv("CUSPARSE_LOG_MASK")) x->mask = std::atoi(m) & 31;
        if (const char* f = std::getenv("CUSPARSE_LOG_FILE")) openLogFileLocked(*x, f);
        return x;
    }();
    return *l;
}
inline void loggerSetCallback(cusparseLoggerCallback_t cb) {
    Logger& L = logger();
    std::lock_guard<std::mutex> lk(L.mu);
    L.callback = cb;
}
inline void loggerSetFile(FILE* f) {
    Logger& L = logger();
    std::lock_guard<std::mutex> lk(L.mu);
    if (L.ownFile && L.file) std::fclose(L.file);
    L.file = f;
    L.ownFile = false;
}
inline bool loggerOpenFile(const char* name) {
    Logger& L = logger();
    std::lock_guard<std::mutex> lk(L.mu);
    return openLogFileLocked(L, name);
}
inline void loggerSetMask(int mask) { logger().mask = mask; }
inline void loggerDisable() {
    Logger& L = logger();
    std::lock_guard<std::mutex> lk(L.mu);
    L.disabled = true;
}
inline void spLog(int level, const char* fn, const char* fmt, ...) {
    Logger& L = logger();
    if (!(L.mask.load(std::memory_order_relaxed) & (1 << (level - 1)))) return;
    char msg[256];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(msg, sizeof msg, fmt, ap);
    va_end(ap);
    cusparseLoggerCallback_t cb;
    {
        std::lock_guard<std::mutex> lk(L.mu);
        if (L.disabled) return;
        cb = L.callback;
        if (!cb) {
            static const char* names[] = {"", "Error", "Trace", "Hints", "Info", "API"};
            FILE* f = L.file ? L.file : stdout;
            std::fprintf(f, "[cuSPARSE][%ld][%s][%s] %s\n", static_cast<long>(VGRE_SP_PID), names[level], fn, msg);
            std::fflush(f);
            return;
        }
    }
    cb(level, fn, msg);
}
// a generic-API call's status, logged
inline cusparseStatus_t traced(const char* fn, cusparseStatus_t st) {
    if (logger().mask.load(std::memory_order_relaxed)) {
        spLog(5, fn, "status=%s", cusparseGetErrorName(st));
        if (st != CUSPARSE_STATUS_SUCCESS) spLog(1, fn, "failed: %s", cusparseGetErrorString(st));
    }
    return st;
}
}  // namespace vgre_sps
