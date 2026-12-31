// CUDA runtime and driver versioned symbol resolution.
//
// cudaGetProcAddress (CUDA 12.4+): resolves any CUDA runtime or driver symbol
// by name at the requested API version. Frameworks compiled with CUDA 12.4+
// call this instead of statically linking every function.
//
// cuGetProcAddress (driver-level equivalent): same but for driver API symbols.
//
// Implementation: delegate to the dynamic linker (dlsym on POSIX, GetProcAddress
// on Windows) so any symbol exported by the VGRE shared library is resolved
// automatically — no manual symbol table needed.

#include "vgre/api/cuda_interceptor.h"
#include "vgre/common/logger.h"
#include <cstring>

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#else
#  include <dlfcn.h>
#endif

// cudaDriverEntryPointQueryResult values
enum cudaDriverEntryPointQueryResult {
    cudaDriverEntryPointSuccess           = 0,
    cudaDriverEntryPointSymbolNotFound    = 1,
    cudaDriverEntryPointVersionNotSufficent = 2
};

using cudaError_t = vgre::api::cudaError_t;
using vgre::api::recordError;
static constexpr cudaError_t cudaSuccess            = vgre::api::cudaSuccess;
static constexpr cudaError_t cudaErrorSymbolNotFound = static_cast<cudaError_t>(500);

// The symbol of the library this code is in, which may not be the one a global search finds first
// (or be loaded where a global search does not look).
static void* vgre_resolve_symbol(const char* symbol) {
#if defined(_WIN32)
    HMODULE self = nullptr;
    GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                       reinterpret_cast<LPCSTR>(&vgre_resolve_symbol), &self);
    return self ? reinterpret_cast<void*>(GetProcAddress(self, symbol)) : nullptr;
#else
    static void* const self = [] {
        Dl_info info{};
        return dladdr(reinterpret_cast<void*>(&vgre_resolve_symbol), &info) && info.dli_fname
                   ? dlopen(info.dli_fname, RTLD_LAZY | RTLD_NOLOAD) : nullptr;
    }();
    void* p = self ? dlsym(self, symbol) : nullptr;
    return p ? p : dlsym(RTLD_DEFAULT, symbol);
#endif
}

// cuda.h names some calls by macro: a program that asks for "cuMemAlloc" means the one its header
// calls cuMemAlloc_v2. The unsuffixed names are exported with the same signature, except these.
static void* resolveDriver(const char* symbol, int cudaVersion) {
    static const struct { const char* name; int since; const char* versioned; } kRenamed[] = {
        {"cuCtxCreate", 13000, "cuCtxCreate_v4"},
        {"cuGetProcAddress", 12000, "cuGetProcAddress_v2"},
        {"cuStreamBeginCapture", 10010, "cuStreamBeginCapture_v2"},
        {"cuGraphInstantiate", 12000, "cuGraphInstantiateWithFlags"},
        {"cuGraphExecUpdate", 12000, "cuGraphExecUpdate_v2"},
        {"cuGraphAddKernelNode", 12000, "cuGraphAddKernelNode_v2"},
        {"cuGraphKernelNodeGetParams", 12000, "cuGraphKernelNodeGetParams_v2"},
        {"cuGraphKernelNodeSetParams", 12000, "cuGraphKernelNodeSetParams_v2"},
        {"cuGraphExecKernelNodeSetParams", 12000, "cuGraphExecKernelNodeSetParams_v2"},
        {"cuStreamGetCaptureInfo", 13000, "cuStreamGetCaptureInfo_v3"},
        {"cuStreamGetCaptureInfo", 11030, "cuStreamGetCaptureInfo_v2"},
        {"cuStreamUpdateCaptureDependencies", 13000, "cuStreamUpdateCaptureDependencies_v2"},
        {"cuGraphGetEdges", 13000, "cuGraphGetEdges_v2"},
        {"cuGraphNodeGetDependencies", 13000, "cuGraphNodeGetDependencies_v2"},
        {"cuGraphNodeGetDependentNodes", 13000, "cuGraphNodeGetDependentNodes_v2"},
        {"cuGraphAddDependencies", 13000, "cuGraphAddDependencies_v2"},
        {"cuGraphRemoveDependencies", 13000, "cuGraphRemoveDependencies_v2"},
        {"cuGraphAddNode", 13000, "cuGraphAddNode_v2"},
    };
    for (const auto& r : kRenamed)
        if (cudaVersion >= r.since && !std::strcmp(symbol, r.name)) return vgre_resolve_symbol(r.versioned);
    return vgre_resolve_symbol(symbol);
}

static cudaError_t driverEntryPoint(const char* symbol, void** pfn, int cudaVersion, unsigned long long flags,
                                    cudaDriverEntryPointQueryResult* status) {
    if (!symbol || !pfn || flags > 2) return vgre::api::cudaErrorInvalidValue;
    *pfn = resolveDriver(symbol, cudaVersion);
    if (status) *status = *pfn ? cudaDriverEntryPointSuccess : cudaDriverEntryPointSymbolNotFound;
    // with `status` the call says there how it went
    return *pfn || status ? cudaSuccess : cudaErrorSymbolNotFound;
}

extern "C" {

// ── cudaGetProcAddress (CUDA 12.4+) ───────────────────────────────────────────
cudaError_t cudaGetProcAddress(const char* symbol,
                                void** pfn,
                                int    cudaVersion,
                                uint64_t flags,
                                cudaDriverEntryPointQueryResult* driverStatus) {
    (void)cudaVersion;
    (void)flags;
    if (!symbol || !pfn) return recordError(static_cast<cudaError_t>(1 /*cudaErrorInvalidValue*/));

    *pfn = vgre_resolve_symbol(symbol);

    if (!*pfn) {
        VGRE_LOG_WARN("cudaGetProcAddress",
            std::string("Symbol not found: ") + symbol);
        if (driverStatus) *driverStatus = cudaDriverEntryPointSymbolNotFound;
        return recordError(cudaErrorSymbolNotFound);
    }
    if (driverStatus) *driverStatus = cudaDriverEntryPointSuccess;
    return cudaSuccess;
}

cudaError_t cudaGetDriverEntryPointByVersion(const char* symbol, void** funcPtr, unsigned int cudaVersion,
                                             unsigned long long flags, cudaDriverEntryPointQueryResult* driverStatus) {
    return recordError(driverEntryPoint(symbol, funcPtr, static_cast<int>(cudaVersion), flags, driverStatus));
}

cudaError_t cudaGetDriverEntryPoint(const char* symbol, void** funcPtr, unsigned long long flags,
                                    cudaDriverEntryPointQueryResult* driverStatus) {
    return recordError(driverEntryPoint(symbol, funcPtr, 13000, flags, driverStatus));
}

// The driver's own form of the same, before and since CUDA 12.
int cuGetProcAddress(const char* symbol, void** pfn, int cudaVersion, unsigned long long flags) {
    return driverEntryPoint(symbol, pfn, cudaVersion, flags, nullptr);
}

int cuGetProcAddress_v2(const char* symbol, void** pfn, int cudaVersion, unsigned long long flags,
                        cudaDriverEntryPointQueryResult* driverStatus) {
    return driverEntryPoint(symbol, pfn, cudaVersion, flags, driverStatus);
}

} // extern "C"
