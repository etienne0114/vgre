/**
 * @file nsight_exporter.cpp
 * @brief Track Q — export the VGRE telemetry timeline to NVIDIA Nsight Systems'
 *        SQLite-based .nsys-rep format so traces open in familiar tooling.
 *
 * The .nsys-rep container is a SQLite database.  We emit the minimum viable
 * schema documented by Nsight Systems:
 *   - StringIds(id, value)             : interned kernel / API names
 *   - KernelLaunches(...)              : kernel name id, start/end ns, grid/block
 *   - MemcpyOps(...)                   : direction, size, start/end ns
 *   - NvtxEvents(...)                  : domain, range name, start/end ns
 *
 * SQLite is resolved at runtime from the copy the OS ships (see
 * vgre/common/sqlite_runtime.h) — VGRE has no link-time SQLite dependency.
 */

#include "vgre/api/vgre_c_api.h"
#include "vgre/common/logger.h"
#include "vgre/advanced/runtime_profiler.h"

#include <chrono>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "vgre/common/sqlite_runtime.h"

// SQLite is resolved at RUNTIME (dlopen/LoadLibrary) instead of being linked:
// the library carries no SQLite dependency, yet the export works on every host
// that ships SQLite — macOS (always, /usr/lib/libsqlite3.dylib), Windows 10+
// (system winsqlite3.dll), and Linux (libsqlite3.so.0, present on virtually
// every distribution). Only the ABI-stable subset of the C API is used.

#define SQLITE_OK    0
#define SQLITE_ROW   100
#define SQLITE_DONE  101
// SQLITE_TRANSIENT tells SQLite to copy the bound string.
#define SQLITE_TRANSIENT_FN reinterpret_cast<void (*)(void *)>(-1)

namespace {

bool execOrLog(const vgre::common::SqliteApi &sq, sqlite3 *db, const char *sql) {
    char *err = nullptr;
    if (sq.exec(db, sql, nullptr, nullptr, &err) != SQLITE_OK) {
        VGRE_LOG_ERROR("nsight_exporter",
                       std::string("SQL failed: ") + (err ? err : "?"));
        if (err) sq.free(err);
        return false;
    }
    return true;
}

uint64_t toNs(const std::chrono::steady_clock::time_point &tp) {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            tp.time_since_epoch()).count());
}

} // namespace

extern "C" VGRE_EXPORT int vgre_export_nsight_trace(const char *output_path) {
    if (!output_path) return VGRE_ERROR_INVALID_VALUE;

    const vgre::common::SqliteApi *api = vgre::common::sqliteApi();
    if (!api) {
        VGRE_LOG_ERROR("nsight_exporter",
                       "Nsight .nsys-rep export needs the system SQLite library "
                       "(libsqlite3 / winsqlite3.dll), which could not be loaded; "
                       "set VGRE_SQLITE_LIBRARY to its path.");
        return VGRE_ERROR_NOT_SUPPORTED;
    }
    const vgre::common::SqliteApi &sq = *api;

    auto &prof = vgre::advanced::RuntimeProfiler::instance();
    std::vector<vgre::advanced::ProfileEvent> events = prof.getAllEvents();

    sqlite3 *db = nullptr;
    if (sq.open(output_path, &db) != SQLITE_OK || !db) {
        VGRE_LOG_ERROR("nsight_exporter",
                       std::string("Cannot open .nsys-rep for write: ") + output_path);
        if (db) sq.close(db);
        return VGRE_ERROR_IO;
    }

    // Schema (Nsight Systems minimum viable subset).
    const char *schema =
        "PRAGMA journal_mode=MEMORY;"
        "BEGIN;"
        "CREATE TABLE StringIds(id INTEGER PRIMARY KEY, value TEXT);"
        "CREATE TABLE KernelLaunches("
        " nameId INTEGER, start INTEGER, end INTEGER,"
        " gridX INTEGER, gridY INTEGER, gridZ INTEGER,"
        " blockX INTEGER, blockY INTEGER, blockZ INTEGER);"
        "CREATE TABLE MemcpyOps("
        " direction INTEGER, bytes INTEGER, start INTEGER, end INTEGER);"
        "CREATE TABLE NvtxEvents("
        " domain TEXT, rangeName TEXT, start INTEGER, end INTEGER);";
    if (!execOrLog(sq, db, schema)) { sq.close(db); return VGRE_ERROR_IO; }

    uint64_t base_ns = events.empty() ? 0 : toNs(events[0].timestamp);

    // Intern names into StringIds.
    std::unordered_map<std::string, int64_t> stringIds;
    sqlite3_stmt *insStr = nullptr;
    sq.prepare_v2(db, "INSERT INTO StringIds(id,value) VALUES(?,?);", -1, &insStr, nullptr);
    auto internString = [&](const std::string &s) -> int64_t {
        auto it = stringIds.find(s);
        if (it != stringIds.end()) return it->second;
        int64_t id = static_cast<int64_t>(stringIds.size());
        stringIds[s] = id;
        sq.reset(insStr);
        sq.bind_int64(insStr, 1, id);
        sq.bind_text(insStr, 2, s.c_str(), -1, SQLITE_TRANSIENT_FN);
        sq.step(insStr);
        return id;
    };

    sqlite3_stmt *insKernel = nullptr;
    sq.prepare_v2(db,
        "INSERT INTO KernelLaunches(nameId,start,end,gridX,gridY,gridZ,blockX,blockY,blockZ)"
        " VALUES(?,?,?,?,?,?,?,?,?);", -1, &insKernel, nullptr);
    sqlite3_stmt *insMemcpy = nullptr;
    sq.prepare_v2(db,
        "INSERT INTO MemcpyOps(direction,bytes,start,end) VALUES(?,?,?,?);",
        -1, &insMemcpy, nullptr);
    if (!insStr || !insKernel || !insMemcpy) {
        VGRE_LOG_ERROR("nsight_exporter", "Cannot prepare Nsight trace inserts");
        if (insStr) sq.finalize(insStr);
        if (insKernel) sq.finalize(insKernel);
        if (insMemcpy) sq.finalize(insMemcpy);
        sq.close(db);
        return VGRE_ERROR_IO;
    }

    size_t nKernels = 0, nMemcpys = 0;
    for (const auto &ev : events) {
        uint64_t start = toNs(ev.timestamp) - base_ns;
        uint64_t end   = start + static_cast<uint64_t>(ev.durationMs * 1e6);

        if (ev.gridDim.x > 0) {
            int64_t nameId = internString(ev.kernelName.empty() ? "kernel" : ev.kernelName);
            sq.reset(insKernel);
            sq.bind_int64(insKernel, 1, nameId);
            sq.bind_int64(insKernel, 2, static_cast<long long>(start));
            sq.bind_int64(insKernel, 3, static_cast<long long>(end));
            sq.bind_int64(insKernel, 4, ev.gridDim.x);
            sq.bind_int64(insKernel, 5, ev.gridDim.y);
            sq.bind_int64(insKernel, 6, ev.gridDim.z);
            sq.bind_int64(insKernel, 7, ev.blockDim.x);
            sq.bind_int64(insKernel, 8, ev.blockDim.y);
            sq.bind_int64(insKernel, 9, ev.blockDim.z);
            sq.step(insKernel);
            ++nKernels;
        } else if (ev.memoryBytes > 0) {
            // Direction is not tracked per-event; derive a hint from the name
            // (0=unknown, 1=H2D, 2=D2H, 3=D2D) so the column is still meaningful.
            int64_t dir = 0;
            const std::string &n = ev.kernelName;
            if      (n.find("H2D") != std::string::npos) dir = 1;
            else if (n.find("D2H") != std::string::npos) dir = 2;
            else if (n.find("D2D") != std::string::npos) dir = 3;
            sq.reset(insMemcpy);
            sq.bind_int64(insMemcpy, 1, dir);
            sq.bind_int64(insMemcpy, 2, static_cast<long long>(ev.memoryBytes));
            sq.bind_int64(insMemcpy, 3, static_cast<long long>(start));
            sq.bind_int64(insMemcpy, 4, static_cast<long long>(end));
            sq.step(insMemcpy);
            ++nMemcpys;
        }
    }

    sq.finalize(insStr);
    sq.finalize(insKernel);
    sq.finalize(insMemcpy);
    execOrLog(sq, db, "COMMIT;");
    sq.close(db);

    VGRE_LOG_INFO("nsight_exporter",
                  "Exported " + std::to_string(nKernels) + " kernels, " +
                  std::to_string(nMemcpys) + " memcpys to Nsight trace: " +
                  output_path);
    return VGRE_SUCCESS;
}

