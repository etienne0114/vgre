/**
 * @file sqlite_runtime.h
 * @brief Runtime-resolved SQLite C API (no link-time dependency).
 *
 * VGRE uses SQLite only to write Nsight-style trace databases. Linking it would
 * add a hard shared-library dependency to every build and every wheel, so the
 * small ABI-stable subset we need is resolved at first use with
 * dlopen/LoadLibrary from the copy the operating system already ships:
 *
 *   - macOS   : /usr/lib/libsqlite3.dylib (always present)
 *   - Windows : winsqlite3.dll (system DLL since Windows 10), or a sqlite3.dll on PATH
 *   - Linux   : libsqlite3.so.0 (present on virtually every distribution)
 *
 * VGRE_SQLITE_LIBRARY overrides the search with an explicit path.
 */
#pragma once

#include "vgre/common/library_loader.h"

#include <cstdlib>

extern "C" {
typedef struct sqlite3 sqlite3;
typedef struct sqlite3_stmt sqlite3_stmt;
}

namespace vgre {
namespace common {

struct SqliteApi {
    int (*open)(const char *, sqlite3 **) = nullptr;
    int (*close)(sqlite3 *) = nullptr;
    int (*exec)(sqlite3 *, const char *, int (*)(void *, int, char **, char **),
                void *, char **) = nullptr;
    int (*prepare_v2)(sqlite3 *, const char *, int, sqlite3_stmt **,
                      const char **) = nullptr;
    int (*bind_int64)(sqlite3_stmt *, int, long long) = nullptr;
    int (*bind_text)(sqlite3_stmt *, int, const char *, int, void (*)(void *)) = nullptr;
    int (*step)(sqlite3_stmt *) = nullptr;
    int (*reset)(sqlite3_stmt *) = nullptr;
    int (*finalize)(sqlite3_stmt *) = nullptr;
    long long (*column_int64)(sqlite3_stmt *, int) = nullptr;
    const unsigned char *(*column_text)(sqlite3_stmt *, int) = nullptr;
    void (*free)(void *) = nullptr;

    bool complete() const noexcept {
        return open && close && exec && prepare_v2 && bind_int64 && bind_text &&
               step && reset && finalize && column_int64 && column_text && free;
    }
};

/// The process-wide SQLite API, or nullptr when no SQLite library is available.
inline const SqliteApi *sqliteApi() noexcept {
    struct Holder {
        LibraryLoader lib;
        SqliteApi api;
        bool ok = false;
        Holder() {
            if (const char *p = std::getenv("VGRE_SQLITE_LIBRARY"); p && *p)
                lib = LibraryLoader(p);
            if (!lib.isLoaded())
                lib = LibraryLoader::tryLoad({
#if defined(_WIN32)
                    "winsqlite3.dll", "sqlite3.dll",
#elif defined(__APPLE__)
                    "/usr/lib/libsqlite3.dylib", "libsqlite3.dylib",
                    "libsqlite3.0.dylib",
#else
                    "libsqlite3.so.0", "libsqlite3.so",
#endif
                });
            if (!lib.isLoaded()) return;
            api.open = lib.getFunc<decltype(api.open)>("sqlite3_open");
            api.close = lib.getFunc<decltype(api.close)>("sqlite3_close");
            api.exec = lib.getFunc<decltype(api.exec)>("sqlite3_exec");
            api.prepare_v2 = lib.getFunc<decltype(api.prepare_v2)>("sqlite3_prepare_v2");
            api.bind_int64 = lib.getFunc<decltype(api.bind_int64)>("sqlite3_bind_int64");
            api.bind_text = lib.getFunc<decltype(api.bind_text)>("sqlite3_bind_text");
            api.step = lib.getFunc<decltype(api.step)>("sqlite3_step");
            api.reset = lib.getFunc<decltype(api.reset)>("sqlite3_reset");
            api.finalize = lib.getFunc<decltype(api.finalize)>("sqlite3_finalize");
            api.column_int64 = lib.getFunc<decltype(api.column_int64)>("sqlite3_column_int64");
            api.column_text = lib.getFunc<decltype(api.column_text)>("sqlite3_column_text");
            api.free = lib.getFunc<decltype(api.free)>("sqlite3_free");
            ok = api.complete();
        }
    };
    // Intentionally leaked: keeps the library mapped through static destruction.
    static Holder *h = new Holder();
    return h->ok ? &h->api : nullptr;
}

} // namespace common
} // namespace vgre
