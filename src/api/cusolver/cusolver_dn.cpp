// cuSolverDN's handle, parameter, logger, 64-bit (X) and IRS functions on NVIDIA's signatures
// (cusolverDn.h, cusolver_common.h). The S/D/C/Z routines are generated (cusolver_dn_api.cpp);
// both run the engine in dn_engine.h / dn_irs.h.

#include "vgre/core/device_residency.h"
#include "dn_irs.h"

#include <atomic>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>

#ifdef _WIN32
#include <process.h>
#define VGRE_DN_PID _getpid()
#else
#include <unistd.h>
#define VGRE_DN_PID getpid()
#endif

struct cusolverDnParams {
    cusolverAlgMode_t alg[3] = {CUSOLVER_ALG_0, CUSOLVER_ALG_0, CUSOLVER_ALG_0};
};
struct cusolverDnIRSParams {
    cusolverPrecType_t mainPrec = static_cast<cusolverPrecType_t>(0), lowPrec = static_cast<cusolverPrecType_t>(0);
    cusolverIRSRefinement_t refine = CUSOLVER_IRS_REFINE_NOT_SET;
    double tol = 0, tolInner = 1e-4;
    int maxIters = 50, maxItersInner = 50;
    bool fallback = true;
    std::atomic<int> liveInfos{0};
};
struct cusolverDnIRSInfos {
    cusolverDnIRSParams* params = nullptr;
    int niters = 0, outer = 0, maxIters = 0;
    bool wantResidual = false, haveResidual = false;
    std::vector<double> histD;
    std::vector<float> histF;
};

namespace vgre_dn {
// ── logger ──────────────────────────────────────────────────────────────────
namespace {
struct Logger {
    std::mutex mu;
    std::atomic<int> mask{0};
    bool disabled = false;
    FILE* file = nullptr;
    bool ownFile = false;
    cusolverDnLoggerCallback_t callback = nullptr;
};
int maskForLevel(int level) { return level <= 0 ? 0 : (1 << std::min(level, 5)) - 1; }
void openLogFile(Logger& L, const char* name) {
    std::string path;
    for (const char* p = name; *p; ++p) {
        if (p[0] == '%' && p[1] == 'i') {
            path += std::to_string(static_cast<long>(VGRE_DN_PID));
            ++p;
        } else {
            path += *p;
        }
    }
    if (FILE* f = std::fopen(path.c_str(), "a")) {
        if (L.ownFile && L.file) std::fclose(L.file);
        L.file = f;
        L.ownFile = true;
    }
}
Logger& logger() {
    static Logger* l = [] {   // kept alive past static destruction; the environment read once
        Logger* x = new Logger;
        if (const char* lv = std::getenv("CUSOLVERDN_LOG_LEVEL")) x->mask = maskForLevel(std::atoi(lv));
        if (const char* m = std::getenv("CUSOLVERDN_LOG_MASK")) x->mask = std::atoi(m);
        if (const char* f = std::getenv("CUSOLVERDN_LOG_FILE")) openLogFile(*x, f);
        return x;
    }();
    return *l;
}
const char* levelName(int level) {
    static const char* n[] = {"", "Error", "Trace", "Hints", "Info", "Api"};
    return level >= 1 && level <= 5 ? n[level] : "";
}
void dnLog(int level, const char* fn, const char* fmt, ...) {
    Logger& L = logger();
    if (!(L.mask.load(std::memory_order_relaxed) & (1 << (level - 1)))) return;
    char msg[256];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(msg, sizeof msg, fmt, ap);
    va_end(ap);
    cusolverDnLoggerCallback_t cb;
    {
        std::lock_guard<std::mutex> lk(L.mu);
        if (L.disabled) return;
        cb = L.callback;
        if (!cb) {
            FILE* f = L.file ? L.file : stdout;
            std::fprintf(f, "[cusolverDn][%ld][%s][%s] %s\n", static_cast<long>(VGRE_DN_PID), levelName(level), fn, msg);
            std::fflush(f);
            return;
        }
    }
    cb(level, fn, msg);
}
}   // namespace

cusolverStatus_t traced(const char* function, cusolverStatus_t st) {
    if (logger().mask.load(std::memory_order_relaxed)) {
        dnLog(5, function, "status=%d", static_cast<int>(st));
        if (st != CUSOLVER_STATUS_SUCCESS) dnLog(1, function, "failed with status %d", static_cast<int>(st));
    }
    return st;
}

// ── the X API's data types ──────────────────────────────────────────────────
template <class T> constexpr cudaDataType typeOf() {
    if constexpr (std::is_same<T, float>::value) return CUDA_R_32F;
    else if constexpr (std::is_same<T, double>::value) return CUDA_R_64F;
    else if constexpr (std::is_same<T, std::complex<float>>::value) return CUDA_C_32F;
    else return CUDA_C_64F;
}
template <class T> constexpr cudaDataType realTypeOf() { return typeOf<real_t<T>>(); }
// f(T{}) for the four types cuSOLVER's X routines compute in
template <class F> cusolverStatus_t onType(cudaDataType t, F&& f) {
    switch (t) {
    case CUDA_R_32F: return f(float{});
    case CUDA_R_64F: return f(double{});
    case CUDA_C_32F: return f(std::complex<float>{});
    case CUDA_C_64F: return f(std::complex<double>{});
    default: return CUSOLVER_STATUS_NOT_SUPPORTED;
    }
}
cusolverStatus_t setSizes(size_t* dev, size_t* host, size_t d) {
    if (!dev || !host) return CUSOLVER_STATUS_INVALID_VALUE;
    *dev = std::max<size_t>(d, 1);
    *host = 0;
    return CUSOLVER_STATUS_SUCCESS;
}
template <class T> size_t elems(idx count) { return static_cast<size_t>(std::max<idx>(count, 1)) * sizeof(T); }
template <class T> std::complex<double> asCx(T x) {
    return {static_cast<double>(vgre_la::re(x)), static_cast<double>(vgre_la::im(x))};
}

// IRS precisions: the main and lowest precisions a params structure selects
bool irsMain(cusolverPrecType_t p, cudaDataType* t) {
    switch (p) {
    case CUSOLVER_R_64F: *t = CUDA_R_64F; return true;
    case CUSOLVER_R_32F: *t = CUDA_R_32F; return true;
    case CUSOLVER_C_64F: *t = CUDA_C_64F; return true;
    case CUSOLVER_C_32F: *t = CUDA_C_32F; return true;
    default: return false;
    }
}
// the lowest precision allowed for a main precision (Table: Supported combinations)
bool irsLow(cusolverPrecType_t main, cusolverPrecType_t low, Low* out) {
    const bool cx = main == CUSOLVER_C_64F || main == CUSOLVER_C_32F;
    const bool dbl = main == CUSOLVER_R_64F || main == CUSOLVER_C_64F;
    const int off = cx ? 10 : 0;   // CUSOLVER_C_* = CUSOLVER_R_* + 10
    const int l = static_cast<int>(low) - off;
    if (low == main) { *out = Low::Same; return true; }
    if (l == CUSOLVER_R_32F && dbl) { *out = Low::Single; return true; }
    if (l == CUSOLVER_R_16F) { *out = Low::Half; return true; }
    if (l == CUSOLVER_R_16BF) { *out = Low::BF16; return true; }
    if (l == CUSOLVER_R_TF32) { *out = Low::TF32; return true; }
    return false;
}
bool irsRefine(cusolverIRSRefinement_t r, Refine* out) {
    switch (r) {
    case CUSOLVER_IRS_REFINE_NONE: *out = Refine::None; return true;
    case CUSOLVER_IRS_REFINE_CLASSICAL: *out = Refine::Classical; return true;
    case CUSOLVER_IRS_REFINE_CLASSICAL_GMRES: *out = Refine::ClassicalGmres; return true;
    case CUSOLVER_IRS_REFINE_GMRES: *out = Refine::Gmres; return true;
    case CUSOLVER_IRS_REFINE_GMRES_GMRES: *out = Refine::GmresGmres; return true;
    case CUSOLVER_IRS_REFINE_GMRES_NOPCOND: *out = Refine::GmresNoPcond; return true;
    default: return false;
    }
}
// the configuration of an IRSX call, or the status refusing it
cusolverStatus_t irsConfig(const cusolverDnIRSParams* p, idx nrhs, IrsConfig* c, cudaDataType* t) {
    if (!p) return CUSOLVER_STATUS_IRS_PARAMS_NOT_INITIALIZED;
    if (!irsMain(p->mainPrec, t) || !irsLow(p->mainPrec, p->lowPrec, &c->low)) return CUSOLVER_STATUS_IRS_PARAMS_INVALID_PREC;
    if (!irsRefine(p->refine, &c->how)) return CUSOLVER_STATUS_IRS_PARAMS_INVALID_REFINE;
    if (p->maxIters < 1 || p->maxItersInner < 1) return CUSOLVER_STATUS_IRS_PARAMS_INVALID_MAXITER;
    if (nrhs > 1 && (c->how == Refine::Gmres || c->how == Refine::GmresGmres || c->how == Refine::GmresNoPcond ||
                     c->how == Refine::ClassicalGmres))
        return CUSOLVER_STATUS_IRS_NRHS_NOT_SUPPORTED_FOR_REFINE_GMRES;
    c->maxIters = p->maxIters;
    c->maxInner = std::min(p->maxItersInner, p->maxIters);
    c->tol = p->tol;
    c->tolInner = p->tolInner;
    c->fallback = p->fallback;
    return CUSOLVER_STATUS_SUCCESS;
}
cusolverStatus_t irsX(cusolverDnHandle_t h, cusolverDnIRSParams* p, cusolverDnIRSInfos* infos, bool qr, idx m, idx n, idx nrhs, void* a,
                      idx lda, void* b, idx ldb, void* x, idx ldx, size_t lworkBytes, int* niters, int* dinfo) {
    VGRE_DN_HANDLE(h);
    IrsConfig cfg;
    cudaDataType t;
    const cusolverStatus_t cs = irsConfig(p, nrhs, &cfg, &t);
    if (cs != CUSOLVER_STATUS_SUCCESS) return cs;
    if (!infos) return CUSOLVER_STATUS_IRS_INFOS_NOT_INITIALIZED;
    // the positions of m / n, nrhs, ldda, lddb, lddx (gels counts m first)
    const int o = qr ? 1 : 0;
    if (qr && m < 0) return invalid(dinfo, 3);
    if (n < 0 || (qr && n > m)) return invalid(dinfo, 3 + o);
    if (nrhs < 0) return invalid(dinfo, 4 + o);
    if (ldBad(lda, m)) return invalid(dinfo, 6 + o);
    if (ldBad(ldb, m)) return invalid(dinfo, 8 + o);
    if (ldBad(ldx, n)) return invalid(dinfo, 10 + o);
    if (infos->params != p) {
        if (infos->params) --infos->params->liveInfos;
        infos->params = p;
        ++p->liveInfos;
    }
    return onType(t, [&](auto z) {
        using T = decltype(z);
        if (lworkBytes < irsBytes<T>(qr, m, n, nrhs, cfg)) return CUSOLVER_STATUS_INVALID_WORKSPACE;
        vgre_irs::Report rep;
        const cusolverStatus_t st = irsSolve<T>(cfg, qr, m, n, nrhs, static_cast<T*>(a), lda, nullptr, static_cast<T*>(b), ldb,
                                                static_cast<T*>(x), ldx, niters, dinfo, &rep);
        infos->niters = static_cast<int>(rep.niters);
        infos->outer = static_cast<int>(rep.outer);
        infos->maxIters = static_cast<int>(cfg.maxIters);
        infos->haveResidual = infos->wantResidual && !rep.history.empty();
        if (infos->haveResidual) {
            infos->histD = rep.history;
            infos->histF.assign(rep.history.begin(), rep.history.end());
            infos->histD.resize(static_cast<size_t>(2 * (cfg.maxIters + 1)), 0.0);
            infos->histF.resize(infos->histD.size(), 0.0f);
        }
        return st;
    });
}
}   // namespace vgre_dn

using namespace vgre_dn;

extern "C" {

// ── library ─────────────────────────────────────────────────────────────────
cusolverStatus_t cusolverGetProperty(libraryPropertyType type, int* value) {
    VGRE_HOST_ARGS(value);
    if (!value) return CUSOLVER_STATUS_INVALID_VALUE;
    switch (type) {
    case MAJOR_VERSION: *value = CUSOLVER_VER_MAJOR; return CUSOLVER_STATUS_SUCCESS;
    case MINOR_VERSION: *value = CUSOLVER_VER_MINOR; return CUSOLVER_STATUS_SUCCESS;
    case PATCH_LEVEL: *value = CUSOLVER_VER_PATCH; return CUSOLVER_STATUS_SUCCESS;
    default: return CUSOLVER_STATUS_INVALID_VALUE;
    }
}
cusolverStatus_t cusolverGetVersion(int* version) {
    VGRE_HOST_ARGS(version);
    if (!version) return CUSOLVER_STATUS_INVALID_VALUE;
    *version = CUSOLVER_VERSION;
    return CUSOLVER_STATUS_SUCCESS;
}

// ── handle ──────────────────────────────────────────────────────────────────
cusolverStatus_t cusolverDnCreate(cusolverDnHandle_t* handle) {
    VGRE_HOST_ACCESS();
    if (!handle) return CUSOLVER_STATUS_INVALID_VALUE;
    *handle = new cusolverDnContext();
    return traced("cusolverDnCreate", CUSOLVER_STATUS_SUCCESS);
}
cusolverStatus_t cusolverDnDestroy(cusolverDnHandle_t handle) {
    VGRE_HOST_ACCESS();
    if (!handle) return CUSOLVER_STATUS_NOT_INITIALIZED;
    delete handle;
    return traced("cusolverDnDestroy", CUSOLVER_STATUS_SUCCESS);
}
cusolverStatus_t cusolverDnSetStream(cusolverDnHandle_t handle, cudaStream_t streamId) {
    VGRE_HOST_ACCESS();
    if (!handle) return CUSOLVER_STATUS_NOT_INITIALIZED;
    handle->stream = streamId;
    return CUSOLVER_STATUS_SUCCESS;
}
cusolverStatus_t cusolverDnGetStream(cusolverDnHandle_t handle, cudaStream_t* streamId) {
    VGRE_HOST_ACCESS();
    if (!handle) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (!streamId) return CUSOLVER_STATUS_INVALID_VALUE;
    *streamId = handle->stream;
    return CUSOLVER_STATUS_SUCCESS;
}
cusolverStatus_t cusolverDnSetMathMode(cusolverDnHandle_t handle, cusolverMathMode_t mode) {
    VGRE_HOST_ACCESS();
    if (!handle) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (mode != CUSOLVER_DEFAULT_MATH && mode != CUSOLVER_FP32_EMULATED_BF16X9_MATH) return CUSOLVER_STATUS_INVALID_VALUE;
    handle->math = mode;   // FP32 results either way: the engine computes in float or wider
    return CUSOLVER_STATUS_SUCCESS;
}
cusolverStatus_t cusolverDnGetMathMode(cusolverDnHandle_t handle, cusolverMathMode_t* mode) {
    VGRE_HOST_ACCESS();
    if (!handle) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (!mode) return CUSOLVER_STATUS_INVALID_VALUE;
    *mode = handle->math;
    return CUSOLVER_STATUS_SUCCESS;
}
cusolverStatus_t cusolverDnSetDeterministicMode(cusolverDnHandle_t handle, cusolverDeterministicMode_t mode) {
    VGRE_HOST_ACCESS();
    if (!handle) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (mode != CUSOLVER_DETERMINISTIC_RESULTS && mode != CUSOLVER_ALLOW_NON_DETERMINISTIC_RESULTS) return CUSOLVER_STATUS_INVALID_VALUE;
    handle->det = mode;   // every routine here is deterministic
    return CUSOLVER_STATUS_SUCCESS;
}
cusolverStatus_t cusolverDnGetDeterministicMode(cusolverDnHandle_t handle, cusolverDeterministicMode_t* mode) {
    VGRE_HOST_ACCESS();
    if (!handle) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (!mode) return CUSOLVER_STATUS_INVALID_VALUE;
    *mode = handle->det;
    return CUSOLVER_STATUS_SUCCESS;
}
cusolverStatus_t cusolverDnSetEmulationStrategy(cusolverDnHandle_t handle, cudaEmulationStrategy_t strategy) {
    VGRE_HOST_ACCESS();
    if (!handle) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (strategy != CUDA_EMULATION_STRATEGY_DEFAULT && strategy != CUDA_EMULATION_STRATEGY_PERFORMANT &&
        strategy != CUDA_EMULATION_STRATEGY_EAGER)
        return CUSOLVER_STATUS_INVALID_VALUE;
    handle->emu = strategy;
    return CUSOLVER_STATUS_SUCCESS;
}
cusolverStatus_t cusolverDnGetEmulationStrategy(cusolverDnHandle_t handle, cudaEmulationStrategy_t* strategy) {
    VGRE_HOST_ACCESS();
    if (!handle) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (!strategy) return CUSOLVER_STATUS_INVALID_VALUE;
    *strategy = handle->emu;
    return CUSOLVER_STATUS_SUCCESS;
}

// ── params ──────────────────────────────────────────────────────────────────
cusolverStatus_t cusolverDnCreateParams(cusolverDnParams_t* params) {
    VGRE_HOST_ACCESS();
    if (!params) return CUSOLVER_STATUS_INVALID_VALUE;
    *params = new cusolverDnParams();
    return CUSOLVER_STATUS_SUCCESS;
}
cusolverStatus_t cusolverDnDestroyParams(cusolverDnParams_t params) {
    VGRE_HOST_ACCESS();
    if (!params) return CUSOLVER_STATUS_INVALID_VALUE;
    delete params;
    return CUSOLVER_STATUS_SUCCESS;
}
cusolverStatus_t cusolverDnSetAdvOptions(cusolverDnParams_t params, cusolverDnFunction_t function, cusolverAlgMode_t algo) {
    VGRE_HOST_ACCESS();
    if (!params) return CUSOLVER_STATUS_INVALID_VALUE;
    // GETRF: ALG_0 / ALG_1; POTRF: ALG_0; SYEVBATCHED: ALG_0 / ALG_1
    const bool ok = (function == CUSOLVERDN_GETRF && (algo == CUSOLVER_ALG_0 || algo == CUSOLVER_ALG_1)) ||
                    (function == CUSOLVERDN_POTRF && algo == CUSOLVER_ALG_0) ||
                    (function == CUSOLVERDN_SYEVBATCHED && (algo == CUSOLVER_ALG_0 || algo == CUSOLVER_ALG_1));
    if (!ok) return CUSOLVER_STATUS_INVALID_VALUE;
    params->alg[function] = algo;
    return CUSOLVER_STATUS_SUCCESS;
}

// ── syevj / gesvdj controls ─────────────────────────────────────────────────
cusolverStatus_t cusolverDnCreateSyevjInfo(syevjInfo_t* info) {
    VGRE_HOST_ACCESS();
    if (!info) return CUSOLVER_STATUS_INVALID_VALUE;
    *info = new syevjInfo();
    return CUSOLVER_STATUS_SUCCESS;
}
cusolverStatus_t cusolverDnDestroySyevjInfo(syevjInfo_t info) {
    VGRE_HOST_ACCESS();
    if (!info) return CUSOLVER_STATUS_INVALID_VALUE;
    delete info;
    return CUSOLVER_STATUS_SUCCESS;
}
cusolverStatus_t cusolverDnXsyevjSetTolerance(syevjInfo_t info, double tolerance) {
    VGRE_HOST_ACCESS();
    if (!info) return CUSOLVER_STATUS_INVALID_VALUE;
    info->tol = tolerance;
    return CUSOLVER_STATUS_SUCCESS;
}
cusolverStatus_t cusolverDnXsyevjSetMaxSweeps(syevjInfo_t info, int max_sweeps) {
    VGRE_HOST_ACCESS();
    if (!info || max_sweeps < 1) return CUSOLVER_STATUS_INVALID_VALUE;
    info->maxSweeps = max_sweeps;
    return CUSOLVER_STATUS_SUCCESS;
}
cusolverStatus_t cusolverDnXsyevjSetSortEig(syevjInfo_t info, int sort_eig) {
    VGRE_HOST_ACCESS();
    if (!info) return CUSOLVER_STATUS_INVALID_VALUE;
    info->sort = sort_eig;
    return CUSOLVER_STATUS_SUCCESS;
}
cusolverStatus_t cusolverDnXsyevjGetResidual(cusolverDnHandle_t handle, syevjInfo_t info, double* residual) {
    VGRE_HOST_ARGS(residual);
    if (!handle) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (!info || !residual) return CUSOLVER_STATUS_INVALID_VALUE;
    if (info->batched) return CUSOLVER_STATUS_NOT_SUPPORTED;   // "syevjBatched cannot report residual"
    *residual = info->residual;
    return CUSOLVER_STATUS_SUCCESS;
}
cusolverStatus_t cusolverDnXsyevjGetSweeps(cusolverDnHandle_t handle, syevjInfo_t info, int* executed_sweeps) {
    VGRE_HOST_ARGS(executed_sweeps);
    if (!handle) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (!info || !executed_sweeps) return CUSOLVER_STATUS_INVALID_VALUE;
    if (info->batched) return CUSOLVER_STATUS_NOT_SUPPORTED;
    *executed_sweeps = info->sweeps;
    return CUSOLVER_STATUS_SUCCESS;
}
cusolverStatus_t cusolverDnCreateGesvdjInfo(gesvdjInfo_t* info) {
    VGRE_HOST_ACCESS();
    if (!info) return CUSOLVER_STATUS_INVALID_VALUE;
    *info = new gesvdjInfo();
    return CUSOLVER_STATUS_SUCCESS;
}
cusolverStatus_t cusolverDnDestroyGesvdjInfo(gesvdjInfo_t info) {
    VGRE_HOST_ACCESS();
    if (!info) return CUSOLVER_STATUS_INVALID_VALUE;
    delete info;
    return CUSOLVER_STATUS_SUCCESS;
}
cusolverStatus_t cusolverDnXgesvdjSetTolerance(gesvdjInfo_t info, double tolerance) {
    VGRE_HOST_ACCESS();
    if (!info) return CUSOLVER_STATUS_INVALID_VALUE;
    info->tol = tolerance;
    return CUSOLVER_STATUS_SUCCESS;
}
cusolverStatus_t cusolverDnXgesvdjSetMaxSweeps(gesvdjInfo_t info, int max_sweeps) {
    VGRE_HOST_ACCESS();
    if (!info || max_sweeps < 1) return CUSOLVER_STATUS_INVALID_VALUE;
    info->maxSweeps = max_sweeps;
    return CUSOLVER_STATUS_SUCCESS;
}
cusolverStatus_t cusolverDnXgesvdjSetSortEig(gesvdjInfo_t info, int sort_svd) {
    VGRE_HOST_ACCESS();
    if (!info) return CUSOLVER_STATUS_INVALID_VALUE;
    info->sort = sort_svd;
    return CUSOLVER_STATUS_SUCCESS;
}
cusolverStatus_t cusolverDnXgesvdjGetResidual(cusolverDnHandle_t handle, gesvdjInfo_t info, double* residual) {
    VGRE_HOST_ARGS(residual);
    if (!handle) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (!info || !residual) return CUSOLVER_STATUS_INVALID_VALUE;
    if (info->batched) return CUSOLVER_STATUS_NOT_SUPPORTED;
    *residual = info->residual;
    return CUSOLVER_STATUS_SUCCESS;
}
cusolverStatus_t cusolverDnXgesvdjGetSweeps(cusolverDnHandle_t handle, gesvdjInfo_t info, int* executed_sweeps) {
    VGRE_HOST_ARGS(executed_sweeps);
    if (!handle) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (!info || !executed_sweeps) return CUSOLVER_STATUS_INVALID_VALUE;
    if (info->batched) return CUSOLVER_STATUS_NOT_SUPPORTED;
    *executed_sweeps = info->sweeps;
    return CUSOLVER_STATUS_SUCCESS;
}

// ── logger ──────────────────────────────────────────────────────────────────
cusolverStatus_t cusolverDnLoggerSetCallback(cusolverDnLoggerCallback_t callback) {
    VGRE_HOST_ACCESS();
    Logger& L = logger();
    std::lock_guard<std::mutex> lk(L.mu);
    L.callback = callback;
    return CUSOLVER_STATUS_SUCCESS;
}
cusolverStatus_t cusolverDnLoggerSetFile(FILE* file) {
    VGRE_HOST_ARGS(file);
    Logger& L = logger();
    std::lock_guard<std::mutex> lk(L.mu);
    if (L.ownFile && L.file) std::fclose(L.file);
    L.file = file;
    L.ownFile = false;
    return CUSOLVER_STATUS_SUCCESS;
}
cusolverStatus_t cusolverDnLoggerOpenFile(const char* logFile) {
    VGRE_HOST_ARGS(logFile);
    if (!logFile) return CUSOLVER_STATUS_INVALID_VALUE;
    Logger& L = logger();
    std::lock_guard<std::mutex> lk(L.mu);
    openLogFile(L, logFile);
    return CUSOLVER_STATUS_SUCCESS;
}
cusolverStatus_t cusolverDnLoggerSetLevel(int level) {
    VGRE_HOST_ACCESS();
    if (level < 0 || level > 5) return CUSOLVER_STATUS_INVALID_VALUE;
    logger().mask = maskForLevel(level);
    return CUSOLVER_STATUS_SUCCESS;
}
cusolverStatus_t cusolverDnLoggerSetMask(int mask) {
    VGRE_HOST_ACCESS();
    if (mask < 0 || mask > 31) return CUSOLVER_STATUS_INVALID_VALUE;
    logger().mask = mask;
    return CUSOLVER_STATUS_SUCCESS;
}
cusolverStatus_t cusolverDnLoggerForceDisable(void) {
    VGRE_HOST_ACCESS();
    Logger& L = logger();
    std::lock_guard<std::mutex> lk(L.mu);
    L.disabled = true;
    return CUSOLVER_STATUS_SUCCESS;
}

// ── IRS params / infos ──────────────────────────────────────────────────────
cusolverStatus_t cusolverDnIRSParamsCreate(cusolverDnIRSParams_t* params_ptr) {
    VGRE_HOST_ACCESS();
    if (!params_ptr) return CUSOLVER_STATUS_INVALID_VALUE;
    *params_ptr = new cusolverDnIRSParams();
    return CUSOLVER_STATUS_SUCCESS;
}
cusolverStatus_t cusolverDnIRSParamsDestroy(cusolverDnIRSParams_t params) {
    VGRE_HOST_ACCESS();
    if (!params) return CUSOLVER_STATUS_IRS_PARAMS_NOT_INITIALIZED;
    if (params->liveInfos > 0) return CUSOLVER_STATUS_IRS_INFOS_NOT_DESTROYED;
    delete params;
    return CUSOLVER_STATUS_SUCCESS;
}
cusolverStatus_t cusolverDnIRSParamsSetSolverMainPrecision(cusolverDnIRSParams_t params, cusolverPrecType_t solver_main_precision) {
    VGRE_HOST_ACCESS();
    if (!params) return CUSOLVER_STATUS_IRS_PARAMS_NOT_INITIALIZED;
    params->mainPrec = solver_main_precision;
    return CUSOLVER_STATUS_SUCCESS;
}
cusolverStatus_t cusolverDnIRSParamsSetSolverLowestPrecision(cusolverDnIRSParams_t params, cusolverPrecType_t solver_lowest_precision) {
    VGRE_HOST_ACCESS();
    if (!params) return CUSOLVER_STATUS_IRS_PARAMS_NOT_INITIALIZED;
    params->lowPrec = solver_lowest_precision;
    return CUSOLVER_STATUS_SUCCESS;
}
cusolverStatus_t cusolverDnIRSParamsSetSolverPrecisions(cusolverDnIRSParams_t params, cusolverPrecType_t solver_main_precision,
                                                        cusolverPrecType_t solver_lowest_precision) {
    VGRE_HOST_ACCESS();
    if (!params) return CUSOLVER_STATUS_IRS_PARAMS_NOT_INITIALIZED;
    params->mainPrec = solver_main_precision;
    params->lowPrec = solver_lowest_precision;
    return CUSOLVER_STATUS_SUCCESS;
}
cusolverStatus_t cusolverDnIRSParamsSetRefinementSolver(cusolverDnIRSParams_t params, cusolverIRSRefinement_t refinement_solver) {
    VGRE_HOST_ACCESS();
    if (!params) return CUSOLVER_STATUS_IRS_PARAMS_NOT_INITIALIZED;
    params->refine = refinement_solver;
    return CUSOLVER_STATUS_SUCCESS;
}
cusolverStatus_t cusolverDnIRSParamsSetTol(cusolverDnIRSParams_t params, double val) {
    VGRE_HOST_ACCESS();
    if (!params) return CUSOLVER_STATUS_IRS_PARAMS_NOT_INITIALIZED;
    params->tol = val;
    return CUSOLVER_STATUS_SUCCESS;
}
cusolverStatus_t cusolverDnIRSParamsSetTolInner(cusolverDnIRSParams_t params, double val) {
    VGRE_HOST_ACCESS();
    if (!params) return CUSOLVER_STATUS_IRS_PARAMS_NOT_INITIALIZED;
    params->tolInner = val;
    return CUSOLVER_STATUS_SUCCESS;
}
cusolverStatus_t cusolverDnIRSParamsSetMaxIters(cusolverDnIRSParams_t params, cusolver_int_t maxiters) {
    VGRE_HOST_ACCESS();
    if (!params) return CUSOLVER_STATUS_IRS_PARAMS_NOT_INITIALIZED;
    params->maxIters = maxiters;
    params->maxItersInner = std::min(params->maxItersInner, maxiters);
    return CUSOLVER_STATUS_SUCCESS;
}
cusolverStatus_t cusolverDnIRSParamsSetMaxItersInner(cusolverDnIRSParams_t params, cusolver_int_t maxiters_inner) {
    VGRE_HOST_ACCESS();
    if (!params) return CUSOLVER_STATUS_IRS_PARAMS_NOT_INITIALIZED;
    if (maxiters_inner > params->maxIters) return CUSOLVER_STATUS_IRS_PARAMS_INVALID;
    params->maxItersInner = maxiters_inner;
    return CUSOLVER_STATUS_SUCCESS;
}
cusolverStatus_t cusolverDnIRSParamsGetMaxIters(cusolverDnIRSParams_t params, cusolver_int_t* maxiters) {
    VGRE_HOST_ARGS(maxiters);
    if (!params) return CUSOLVER_STATUS_IRS_PARAMS_NOT_INITIALIZED;
    if (!maxiters) return CUSOLVER_STATUS_INVALID_VALUE;
    *maxiters = params->maxIters;
    return CUSOLVER_STATUS_SUCCESS;
}
cusolverStatus_t cusolverDnIRSParamsEnableFallback(cusolverDnIRSParams_t params) {
    VGRE_HOST_ACCESS();
    if (!params) return CUSOLVER_STATUS_IRS_PARAMS_NOT_INITIALIZED;
    params->fallback = true;
    return CUSOLVER_STATUS_SUCCESS;
}
cusolverStatus_t cusolverDnIRSParamsDisableFallback(cusolverDnIRSParams_t params) {
    VGRE_HOST_ACCESS();
    if (!params) return CUSOLVER_STATUS_IRS_PARAMS_NOT_INITIALIZED;
    params->fallback = false;
    return CUSOLVER_STATUS_SUCCESS;
}
cusolverStatus_t cusolverDnIRSInfosCreate(cusolverDnIRSInfos_t* infos_ptr) {
    VGRE_HOST_ACCESS();
    if (!infos_ptr) return CUSOLVER_STATUS_INVALID_VALUE;
    *infos_ptr = new cusolverDnIRSInfos();
    return CUSOLVER_STATUS_SUCCESS;
}
cusolverStatus_t cusolverDnIRSInfosDestroy(cusolverDnIRSInfos_t infos) {
    VGRE_HOST_ACCESS();
    if (!infos) return CUSOLVER_STATUS_IRS_INFOS_NOT_INITIALIZED;
    if (infos->params) --infos->params->liveInfos;
    delete infos;
    return CUSOLVER_STATUS_SUCCESS;
}
cusolverStatus_t cusolverDnIRSInfosGetMaxIters(cusolverDnIRSInfos_t infos, cusolver_int_t* maxiters) {
    VGRE_HOST_ARGS(maxiters);
    if (!infos) return CUSOLVER_STATUS_IRS_INFOS_NOT_INITIALIZED;
    if (!maxiters) return CUSOLVER_STATUS_INVALID_VALUE;
    *maxiters = infos->maxIters;
    return CUSOLVER_STATUS_SUCCESS;
}
cusolverStatus_t cusolverDnIRSInfosGetNiters(cusolverDnIRSInfos_t infos, cusolver_int_t* niters) {
    VGRE_HOST_ARGS(niters);
    if (!infos) return CUSOLVER_STATUS_IRS_INFOS_NOT_INITIALIZED;
    if (!niters) return CUSOLVER_STATUS_INVALID_VALUE;
    *niters = infos->niters;
    return CUSOLVER_STATUS_SUCCESS;
}
cusolverStatus_t cusolverDnIRSInfosGetOuterNiters(cusolverDnIRSInfos_t infos, cusolver_int_t* outer_niters) {
    VGRE_HOST_ARGS(outer_niters);
    if (!infos) return CUSOLVER_STATUS_IRS_INFOS_NOT_INITIALIZED;
    if (!outer_niters) return CUSOLVER_STATUS_INVALID_VALUE;
    *outer_niters = infos->outer;
    return CUSOLVER_STATUS_SUCCESS;
}
cusolverStatus_t cusolverDnIRSInfosRequestResidual(cusolverDnIRSInfos_t infos) {
    VGRE_HOST_ACCESS();
    if (!infos) return CUSOLVER_STATUS_IRS_INFOS_NOT_INITIALIZED;
    infos->wantResidual = true;
    return CUSOLVER_STATUS_SUCCESS;
}
cusolverStatus_t cusolverDnIRSInfosGetResidualHistory(cusolverDnIRSInfos_t infos, void** residual_history) {
    VGRE_HOST_ACCESS();
    if (!infos) return CUSOLVER_STATUS_IRS_INFOS_NOT_INITIALIZED;
    if (!residual_history) return CUSOLVER_STATUS_INVALID_VALUE;
    if (!infos->haveResidual) return CUSOLVER_STATUS_INVALID_VALUE;   // RequestResidual was not called before the solve
    const bool single = infos->params && (infos->params->mainPrec == CUSOLVER_R_32F || infos->params->mainPrec == CUSOLVER_C_32F);
    *residual_history = single ? static_cast<void*>(infos->histF.data()) : static_cast<void*>(infos->histD.data());
    return CUSOLVER_STATUS_SUCCESS;
}

// ── IRSX ────────────────────────────────────────────────────────────────────
cusolverStatus_t cusolverDnIRSXgesv_bufferSize(cusolverDnHandle_t handle, cusolverDnIRSParams_t params, cusolver_int_t n,
                                               cusolver_int_t nrhs, size_t* lwork_bytes) {
    VGRE_HOST_ARGS(lwork_bytes);
    if (!handle) return CUSOLVER_STATUS_NOT_INITIALIZED;
    IrsConfig cfg;
    cudaDataType t;
    const cusolverStatus_t cs = irsConfig(params, nrhs, &cfg, &t);
    if (cs != CUSOLVER_STATUS_SUCCESS) return cs;
    if (n < 0 || nrhs < 0 || !lwork_bytes) return CUSOLVER_STATUS_INVALID_VALUE;
    return onType(t, [&](auto z) {
        *lwork_bytes = irsBytes<decltype(z)>(false, n, n, nrhs, cfg);
        return CUSOLVER_STATUS_SUCCESS;
    });
}
cusolverStatus_t cusolverDnIRSXgesv(cusolverDnHandle_t handle, cusolverDnIRSParams_t gesv_irs_params, cusolverDnIRSInfos_t gesv_irs_infos,
                                    cusolver_int_t n, cusolver_int_t nrhs, void* dA, cusolver_int_t ldda, void* dB, cusolver_int_t lddb,
                                    void* dX, cusolver_int_t lddx, void* dWorkspace, size_t lwork_bytes, cusolver_int_t* niters,
                                    cusolver_int_t* d_info) {
    VGRE_SOLVER_CALL(cusolverDnIRSXgesv, handle, gesv_irs_params, gesv_irs_infos, n, nrhs, dA, ldda, dB, lddb, dX,
        lddx, dWorkspace, lwork_bytes, niters, d_info);
    VGRE_HOST_ARGS(dA, dB, dX, dWorkspace, niters, d_info);
    return traced("cusolverDnIRSXgesv", irsX(handle, gesv_irs_params, gesv_irs_infos, false, n, n, nrhs, dA, ldda, dB, lddb, dX, lddx,
                                             lwork_bytes, niters, d_info));
}
cusolverStatus_t cusolverDnIRSXgels_bufferSize(cusolverDnHandle_t handle, cusolverDnIRSParams_t params, cusolver_int_t m, cusolver_int_t n,
                                               cusolver_int_t nrhs, size_t* lwork_bytes) {
    VGRE_HOST_ARGS(lwork_bytes);
    if (!handle) return CUSOLVER_STATUS_NOT_INITIALIZED;
    IrsConfig cfg;
    cudaDataType t;
    const cusolverStatus_t cs = irsConfig(params, nrhs, &cfg, &t);
    if (cs != CUSOLVER_STATUS_SUCCESS) return cs;
    if (m < 0 || n < 0 || n > m || nrhs < 0 || !lwork_bytes) return CUSOLVER_STATUS_INVALID_VALUE;
    return onType(t, [&](auto z) {
        *lwork_bytes = irsBytes<decltype(z)>(true, m, n, nrhs, cfg);
        return CUSOLVER_STATUS_SUCCESS;
    });
}
cusolverStatus_t cusolverDnIRSXgels(cusolverDnHandle_t handle, cusolverDnIRSParams_t gels_irs_params, cusolverDnIRSInfos_t gels_irs_infos,
                                    cusolver_int_t m, cusolver_int_t n, cusolver_int_t nrhs, void* dA, cusolver_int_t ldda, void* dB,
                                    cusolver_int_t lddb, void* dX, cusolver_int_t lddx, void* dWorkspace, size_t lwork_bytes,
                                    cusolver_int_t* niters, cusolver_int_t* d_info) {
    VGRE_SOLVER_CALL(cusolverDnIRSXgels, handle, gels_irs_params, gels_irs_infos, m, n, nrhs, dA, ldda, dB, lddb, dX,
        lddx, dWorkspace, lwork_bytes, niters, d_info);
    VGRE_HOST_ARGS(dA, dB, dX, dWorkspace, niters, d_info);
    return traced("cusolverDnIRSXgels", irsX(handle, gels_irs_params, gels_irs_infos, true, m, n, nrhs, dA, ldda, dB, lddb, dX, lddx,
                                             lwork_bytes, niters, d_info));
}

// ── 64-bit API ──────────────────────────────────────────────────────────────
cusolverStatus_t cusolverDnXpotrf_bufferSize(cusolverDnHandle_t handle, cusolverDnParams_t, cublasFillMode_t uplo, int64_t n,
                                             cudaDataType dataTypeA, const void* A, int64_t lda, cudaDataType computeType,
                                             size_t* workspaceInBytesOnDevice, size_t* workspaceInBytesOnHost) {
    VGRE_HOST_ARGS(A, workspaceInBytesOnDevice, workspaceInBytesOnHost);
    if (!handle) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (dataTypeA != computeType) return CUSOLVER_STATUS_NOT_SUPPORTED;
    if (fillBad(uplo) || n < 0 || ldBad(lda, n)) return CUSOLVER_STATUS_INVALID_VALUE;
    return onType(dataTypeA, [&](auto z) { return setSizes(workspaceInBytesOnDevice, workspaceInBytesOnHost, elems<decltype(z)>(n)); });
}
cusolverStatus_t cusolverDnXpotrf(cusolverDnHandle_t handle, cusolverDnParams_t params, cublasFillMode_t uplo, int64_t n, cudaDataType dataTypeA,
                                  void* A, int64_t lda, cudaDataType computeType, void* bufferOnDevice, size_t workspaceInBytesOnDevice,
                                  void* bufferOnHost, size_t workspaceInBytesOnHost, int* info) {
    VGRE_SOLVER_CALL(cusolverDnXpotrf, handle, params, uplo, n, dataTypeA, A, lda, computeType,
        bufferOnDevice, workspaceInBytesOnDevice, vgre::api::scratch(bufferOnHost, workspaceInBytesOnHost),
        workspaceInBytesOnHost, info);
    VGRE_HOST_ARGS(A, bufferOnDevice, bufferOnHost, info);
    (void)workspaceInBytesOnDevice;
    (void)workspaceInBytesOnHost;
    if (!handle) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (dataTypeA != computeType) return CUSOLVER_STATUS_NOT_SUPPORTED;
    if (fillBad(uplo)) return invalid(info, 2);
    if (n < 0) return invalid(info, 3);
    if (ldBad(lda, n)) return invalid(info, 6);
    return traced("cusolverDnXpotrf", onType(dataTypeA, [&](auto z) {
                      using T = decltype(z);
                      setInfo(info, vgre_la::potrf(lowerOf(uplo), n, static_cast<T*>(A), lda));
                      return CUSOLVER_STATUS_SUCCESS;
                  }));
}
cusolverStatus_t cusolverDnXpotrs(cusolverDnHandle_t handle, cusolverDnParams_t params, cublasFillMode_t uplo, int64_t n, int64_t nrhs,
                                  cudaDataType dataTypeA, const void* A, int64_t lda, cudaDataType dataTypeB, void* B, int64_t ldb,
                                  int* info) {
    VGRE_SOLVER_CALL(cusolverDnXpotrs, handle, params, uplo, n, nrhs, dataTypeA, A, lda, dataTypeB, B,
        ldb, info);
    VGRE_HOST_ARGS(A, B, info);
    if (!handle) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (dataTypeA != dataTypeB) return CUSOLVER_STATUS_NOT_SUPPORTED;
    if (fillBad(uplo)) return invalid(info, 2);
    if (n < 0) return invalid(info, 3);
    if (nrhs < 0) return invalid(info, 4);
    if (ldBad(lda, n)) return invalid(info, 7);
    if (ldBad(ldb, n)) return invalid(info, 10);
    return traced("cusolverDnXpotrs", onType(dataTypeA, [&](auto z) {
                      using T = decltype(z);
                      vgre_la::potrs(lowerOf(uplo), n, nrhs, static_cast<const T*>(A), lda, static_cast<T*>(B), ldb);
                      setInfo(info, 0);
                      return CUSOLVER_STATUS_SUCCESS;
                  }));
}
cusolverStatus_t cusolverDnXgetrf_bufferSize(cusolverDnHandle_t handle, cusolverDnParams_t, int64_t m, int64_t n, cudaDataType dataTypeA,
                                             const void* A, int64_t lda, cudaDataType computeType, size_t* workspaceInBytesOnDevice,
                                             size_t* workspaceInBytesOnHost) {
    VGRE_HOST_ARGS(A, workspaceInBytesOnDevice, workspaceInBytesOnHost);
    if (!handle) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (dataTypeA != computeType) return CUSOLVER_STATUS_NOT_SUPPORTED;
    if (m < 0 || n < 0 || ldBad(lda, m)) return CUSOLVER_STATUS_INVALID_VALUE;
    return onType(dataTypeA, [&](auto z) { return setSizes(workspaceInBytesOnDevice, workspaceInBytesOnHost, elems<decltype(z)>(m * n)); });
}
cusolverStatus_t cusolverDnXgetrf(cusolverDnHandle_t handle, cusolverDnParams_t params, int64_t m, int64_t n, cudaDataType dataTypeA, void* A,
                                  int64_t lda, int64_t* ipiv, cudaDataType computeType, void* bufferOnDevice,
                                  size_t workspaceInBytesOnDevice, void* bufferOnHost, size_t workspaceInBytesOnHost, int* info) {
    VGRE_SOLVER_CALL(cusolverDnXgetrf, handle, params, m, n, dataTypeA, A, lda, ipiv, computeType,
        bufferOnDevice, workspaceInBytesOnDevice, vgre::api::scratch(bufferOnHost, workspaceInBytesOnHost),
        workspaceInBytesOnHost, info);
    VGRE_HOST_ARGS(A, ipiv, bufferOnDevice, bufferOnHost, info);
    (void)workspaceInBytesOnDevice;
    (void)workspaceInBytesOnHost;
    if (!handle) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (dataTypeA != computeType) return CUSOLVER_STATUS_NOT_SUPPORTED;
    if (m < 0) return invalid(info, 2);
    if (n < 0) return invalid(info, 3);
    if (ldBad(lda, m)) return invalid(info, 6);
    return traced("cusolverDnXgetrf", onType(dataTypeA, [&](auto z) {
                      using T = decltype(z);
                      setInfo(info, vgre_la::getrf(m, n, static_cast<T*>(A), lda, ipiv));
                      return CUSOLVER_STATUS_SUCCESS;
                  }));
}
cusolverStatus_t cusolverDnXgetrs(cusolverDnHandle_t handle, cusolverDnParams_t params, cublasOperation_t trans, int64_t n, int64_t nrhs,
                                  cudaDataType dataTypeA, const void* A, int64_t lda, const int64_t* ipiv, cudaDataType dataTypeB, void* B,
                                  int64_t ldb, int* info) {
    VGRE_SOLVER_CALL(cusolverDnXgetrs, handle, params, trans, n, nrhs, dataTypeA, A, lda, ipiv,
        dataTypeB, B, ldb, info);
    VGRE_HOST_ARGS(A, ipiv, B, info);
    if (!handle) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (dataTypeA != dataTypeB) return CUSOLVER_STATUS_NOT_SUPPORTED;
    if (trans != CUBLAS_OP_N && trans != CUBLAS_OP_T && trans != CUBLAS_OP_C) return invalid(info, 2);
    if (n < 0) return invalid(info, 3);
    if (nrhs < 0) return invalid(info, 4);
    if (ldBad(lda, n)) return invalid(info, 7);
    if (ldBad(ldb, n)) return invalid(info, 11);
    return traced("cusolverDnXgetrs", onType(dataTypeA, [&](auto z) {
                      using T = decltype(z);
                      vgre_la::getrs(static_cast<int>(trans), n, nrhs, static_cast<const T*>(A), lda, ipiv, static_cast<T*>(B), ldb);
                      setInfo(info, 0);
                      return CUSOLVER_STATUS_SUCCESS;
                  }));
}
cusolverStatus_t cusolverDnXgeqrf_bufferSize(cusolverDnHandle_t handle, cusolverDnParams_t, int64_t m, int64_t n, cudaDataType dataTypeA,
                                             const void* A, int64_t lda, cudaDataType dataTypeTau, const void* tau, cudaDataType computeType,
                                             size_t* workspaceInBytesOnDevice, size_t* workspaceInBytesOnHost) {
    VGRE_HOST_ARGS(A, tau, workspaceInBytesOnDevice, workspaceInBytesOnHost);
    if (!handle) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (dataTypeA != computeType || dataTypeTau != dataTypeA) return CUSOLVER_STATUS_NOT_SUPPORTED;
    if (m < 0 || n < 0 || ldBad(lda, m)) return CUSOLVER_STATUS_INVALID_VALUE;
    return onType(dataTypeA, [&](auto z) { return setSizes(workspaceInBytesOnDevice, workspaceInBytesOnHost, elems<decltype(z)>(n)); });
}
cusolverStatus_t cusolverDnXgeqrf(cusolverDnHandle_t handle, cusolverDnParams_t params, int64_t m, int64_t n, cudaDataType dataTypeA, void* A,
                                  int64_t lda, cudaDataType dataTypeTau, void* tau, cudaDataType computeType, void* bufferOnDevice,
                                  size_t workspaceInBytesOnDevice, void* bufferOnHost, size_t workspaceInBytesOnHost, int* info) {
    VGRE_SOLVER_CALL(cusolverDnXgeqrf, handle, params, m, n, dataTypeA, A, lda, dataTypeTau, tau,
        computeType, bufferOnDevice, workspaceInBytesOnDevice, vgre::api::scratch(bufferOnHost,
        workspaceInBytesOnHost), workspaceInBytesOnHost, info);
    VGRE_HOST_ARGS(A, tau, bufferOnDevice, bufferOnHost, info);
    (void)workspaceInBytesOnDevice;
    (void)workspaceInBytesOnHost;
    if (!handle) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (dataTypeA != computeType || dataTypeTau != dataTypeA) return CUSOLVER_STATUS_NOT_SUPPORTED;
    if (m < 0) return invalid(info, 2);
    if (n < 0) return invalid(info, 3);
    if (ldBad(lda, m)) return invalid(info, 6);
    return traced("cusolverDnXgeqrf", onType(dataTypeA, [&](auto z) {
                      using T = decltype(z);
                      vgre_la::geqrf(m, n, static_cast<T*>(A), lda, static_cast<T*>(tau));
                      setInfo(info, 0);
                      return CUSOLVER_STATUS_SUCCESS;
                  }));
}
cusolverStatus_t cusolverDnXtrtri_bufferSize(cusolverDnHandle_t handle, cublasFillMode_t uplo, cublasDiagType_t diag, int64_t n,
                                             cudaDataType dataTypeA, void* A, int64_t lda, size_t* workspaceInBytesOnDevice,
                                             size_t* workspaceInBytesOnHost) {
    VGRE_HOST_ARGS(A, workspaceInBytesOnDevice, workspaceInBytesOnHost);
    if (!handle) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (fillBad(uplo) || (diag != CUBLAS_DIAG_NON_UNIT && diag != CUBLAS_DIAG_UNIT) || n < 0 || ldBad(lda, n))
        return CUSOLVER_STATUS_INVALID_VALUE;
    return onType(dataTypeA, [&](auto z) { return setSizes(workspaceInBytesOnDevice, workspaceInBytesOnHost, elems<decltype(z)>(n)); });
}
cusolverStatus_t cusolverDnXtrtri(cusolverDnHandle_t handle, cublasFillMode_t uplo, cublasDiagType_t diag, int64_t n, cudaDataType dataTypeA,
                                  void* A, int64_t lda, void* bufferOnDevice, size_t workspaceInBytesOnDevice, void* bufferOnHost,
                                  size_t workspaceInBytesOnHost, int* devInfo) {
    VGRE_SOLVER_CALL(cusolverDnXtrtri, handle, uplo, diag, n, dataTypeA, A, lda, bufferOnDevice,
        workspaceInBytesOnDevice, vgre::api::scratch(bufferOnHost, workspaceInBytesOnHost), workspaceInBytesOnHost,
        devInfo);
    VGRE_HOST_ARGS(A, bufferOnDevice, bufferOnHost, devInfo);
    (void)workspaceInBytesOnDevice;
    (void)workspaceInBytesOnHost;
    return traced("cusolverDnXtrtri", onType(dataTypeA, [&](auto z) {
                      using T = decltype(z);
                      return vgre_dn::trtri<T>(handle, uplo, diag, n, static_cast<T*>(A), lda, devInfo);
                  }));
}
cusolverStatus_t cusolverDnXsytrs_bufferSize(cusolverDnHandle_t handle, cublasFillMode_t uplo, int64_t n, int64_t nrhs,
                                             cudaDataType dataTypeA, const void* A, int64_t lda, const int64_t* ipiv, cudaDataType dataTypeB,
                                             void* B, int64_t ldb, size_t* workspaceInBytesOnDevice, size_t* workspaceInBytesOnHost) {
    VGRE_HOST_ARGS(A, ipiv, B, workspaceInBytesOnDevice, workspaceInBytesOnHost);
    if (!handle) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (dataTypeA != dataTypeB) return CUSOLVER_STATUS_NOT_SUPPORTED;
    if (fillBad(uplo) || n < 0 || nrhs < 0 || ldBad(lda, n) || ldBad(ldb, n)) return CUSOLVER_STATUS_INVALID_VALUE;
    return onType(dataTypeA, [&](auto z) { return setSizes(workspaceInBytesOnDevice, workspaceInBytesOnHost, elems<decltype(z)>(n)); });
}
cusolverStatus_t cusolverDnXsytrs(cusolverDnHandle_t handle, cublasFillMode_t uplo, int64_t n, int64_t nrhs, cudaDataType dataTypeA,
                                  const void* A, int64_t lda, const int64_t* ipiv, cudaDataType dataTypeB, void* B, int64_t ldb,
                                  void* bufferOnDevice, size_t workspaceInBytesOnDevice, void* bufferOnHost, size_t workspaceInBytesOnHost,
                                  int* info) {
    VGRE_SOLVER_CALL(cusolverDnXsytrs, handle, uplo, n, nrhs, dataTypeA, A, lda, ipiv, dataTypeB, B, ldb,
        bufferOnDevice, workspaceInBytesOnDevice, vgre::api::scratch(bufferOnHost, workspaceInBytesOnHost),
        workspaceInBytesOnHost, info);
    VGRE_HOST_ARGS(A, ipiv, B, bufferOnDevice, bufferOnHost, info);
    (void)workspaceInBytesOnDevice;
    (void)workspaceInBytesOnHost;
    if (dataTypeA != dataTypeB) return CUSOLVER_STATUS_NOT_SUPPORTED;
    return traced("cusolverDnXsytrs", onType(dataTypeA, [&](auto z) {
                      using T = decltype(z);
                      return vgre_dn::sytrs<T, int64_t>(handle, uplo, n, nrhs, static_cast<const T*>(A), lda, ipiv, static_cast<T*>(B), ldb,
                                                        info);
                  }));
}
cusolverStatus_t cusolverDnXlarft_bufferSize(cusolverDnHandle_t handle, cusolverDnParams_t, cusolverDirectMode_t direct,
                                             cusolverStorevMode_t storev, int64_t n, int64_t k, cudaDataType dataTypeV, const void* V,
                                             int64_t ldv, cudaDataType dataTypeTau, const void* tau, cudaDataType dataTypeT, void* T,
                                             int64_t ldt, cudaDataType computeType, size_t* workspaceInBytesOnDevice,
                                             size_t* workspaceInBytesOnHost) {
    VGRE_HOST_ARGS(V, tau, T, workspaceInBytesOnDevice, workspaceInBytesOnHost);
    if (!handle) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (dataTypeV != computeType || dataTypeTau != computeType || dataTypeT != computeType) return CUSOLVER_STATUS_NOT_SUPPORTED;
    if ((direct != CUBLAS_DIRECT_FORWARD && direct != CUBLAS_DIRECT_BACKWARD) || storev != CUBLAS_STOREV_COLUMNWISE || k < 1 || n < k ||
        ldBad(ldv, n) || ldt < k)
        return CUSOLVER_STATUS_INVALID_VALUE;
    return onType(computeType, [&](auto z) { return setSizes(workspaceInBytesOnDevice, workspaceInBytesOnHost, elems<decltype(z)>(k)); });
}
cusolverStatus_t cusolverDnXlarft(cusolverDnHandle_t handle, cusolverDnParams_t params, cusolverDirectMode_t direct, cusolverStorevMode_t storev,
                                  int64_t n, int64_t k, cudaDataType dataTypeV, const void* V, int64_t ldv, cudaDataType dataTypeTau,
                                  const void* tau, cudaDataType dataTypeT, void* T, int64_t ldt, cudaDataType computeType,
                                  void* bufferOnDevice, size_t workspaceInBytesOnDevice, void* bufferOnHost, size_t workspaceInBytesOnHost) {
    VGRE_SOLVER_CALL(cusolverDnXlarft, handle, params, direct, storev, n, k, dataTypeV, V, ldv,
        dataTypeTau, tau, dataTypeT, T, ldt, computeType, bufferOnDevice, workspaceInBytesOnDevice,
        vgre::api::scratch(bufferOnHost, workspaceInBytesOnHost), workspaceInBytesOnHost);
    VGRE_HOST_ARGS(V, tau, T, bufferOnDevice, bufferOnHost);
    (void)workspaceInBytesOnDevice;
    (void)workspaceInBytesOnHost;
    if (!handle) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (dataTypeV != computeType || dataTypeTau != computeType || dataTypeT != computeType) return CUSOLVER_STATUS_NOT_SUPPORTED;
    // "Only storev == CUBLAS_STOREV_COLUMNWISE is supported", "only n >= k"
    if ((direct != CUBLAS_DIRECT_FORWARD && direct != CUBLAS_DIRECT_BACKWARD) || storev != CUBLAS_STOREV_COLUMNWISE || k < 1 || n < k ||
        ldBad(ldv, n) || ldt < k)
        return CUSOLVER_STATUS_INVALID_VALUE;
    return traced("cusolverDnXlarft", onType(computeType, [&](auto z) {
                      using S = decltype(z);
                      vgre_la::larft(direct == CUBLAS_DIRECT_FORWARD, true, n, k, static_cast<const S*>(V), ldv, static_cast<const S*>(tau),
                                     static_cast<S*>(T), ldt);
                      return CUSOLVER_STATUS_SUCCESS;
                  }));
}
cusolverStatus_t cusolverDnXsyevd_bufferSize(cusolverDnHandle_t handle, cusolverDnParams_t, cusolverEigMode_t jobz, cublasFillMode_t uplo,
                                             int64_t n, cudaDataType dataTypeA, const void* A, int64_t lda, cudaDataType dataTypeW,
                                             const void* W, cudaDataType computeType, size_t* workspaceInBytesOnDevice,
                                             size_t* workspaceInBytesOnHost) {
    VGRE_HOST_ARGS(A, W, workspaceInBytesOnDevice, workspaceInBytesOnHost);
    if (!handle) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (jobBad(jobz) || fillBad(uplo) || n < 0 || ldBad(lda, n)) return CUSOLVER_STATUS_INVALID_VALUE;
    if (dataTypeA != computeType) return CUSOLVER_STATUS_NOT_SUPPORTED;
    return onType(dataTypeA, [&](auto z) {
        using T = decltype(z);
        if (dataTypeW != realTypeOf<T>()) return CUSOLVER_STATUS_NOT_SUPPORTED;
        return setSizes(workspaceInBytesOnDevice, workspaceInBytesOnHost, elems<T>(2 * n * n + 6 * n));
    });
}
cusolverStatus_t cusolverDnXsyevd(cusolverDnHandle_t handle, cusolverDnParams_t params, cusolverEigMode_t jobz, cublasFillMode_t uplo, int64_t n,
                                  cudaDataType dataTypeA, void* A, int64_t lda, cudaDataType dataTypeW, void* W, cudaDataType computeType,
                                  void* bufferOnDevice, size_t workspaceInBytesOnDevice, void* bufferOnHost, size_t workspaceInBytesOnHost,
                                  int* info) {
    VGRE_SOLVER_CALL(cusolverDnXsyevd, handle, params, jobz, uplo, n, dataTypeA, A, lda, dataTypeW, W,
        computeType, bufferOnDevice, workspaceInBytesOnDevice, vgre::api::scratch(bufferOnHost,
        workspaceInBytesOnHost), workspaceInBytesOnHost, info);
    VGRE_HOST_ARGS(A, W, bufferOnDevice, bufferOnHost, info);
    (void)workspaceInBytesOnDevice;
    (void)workspaceInBytesOnHost;
    if (!handle) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (dataTypeA != computeType) return CUSOLVER_STATUS_NOT_SUPPORTED;
    if (jobBad(jobz)) return invalid(info, 2);
    if (fillBad(uplo)) return invalid(info, 3);
    if (n < 0) return invalid(info, 4);
    if (ldBad(lda, n)) return invalid(info, 7);
    return traced("cusolverDnXsyevd", onType(dataTypeA, [&](auto z) {
                      using T = decltype(z);
                      if (dataTypeW != realTypeOf<T>()) return CUSOLVER_STATUS_NOT_SUPPORTED;
                      setInfo(info, vgre_la::syevd(vec(jobz), lowerOf(uplo), n, static_cast<T*>(A), lda, static_cast<real_t<T>*>(W)));
                      return CUSOLVER_STATUS_SUCCESS;
                  }));
}
cusolverStatus_t cusolverDnXsyevdx_bufferSize(cusolverDnHandle_t handle, cusolverDnParams_t, cusolverEigMode_t jobz, cusolverEigRange_t range,
                                              cublasFillMode_t uplo, int64_t n, cudaDataType dataTypeA, const void* A, int64_t lda, void* vl,
                                              void* vu, int64_t il, int64_t iu, int64_t* h_meig, cudaDataType dataTypeW, const void* W,
                                              cudaDataType computeType, size_t* workspaceInBytesOnDevice, size_t* workspaceInBytesOnHost) {
    VGRE_HOST_ARGS(A, vl, vu, h_meig, W, workspaceInBytesOnDevice, workspaceInBytesOnHost);
    if (!handle) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (dataTypeA != computeType) return CUSOLVER_STATUS_NOT_SUPPORTED;
    return onType(dataTypeA, [&](auto z) {
        using T = decltype(z);
        using R = real_t<T>;
        if (dataTypeW != realTypeOf<T>()) return CUSOLVER_STATUS_NOT_SUPPORTED;
        const R lo = vl ? *static_cast<const R*>(vl) : R(0), hi = vu ? *static_cast<const R*>(vu) : R(0);
        if (jobBad(jobz) || fillBad(uplo) || n < 0 || ldBad(lda, n) || rangeBad(range, n, lo, hi, il, iu))
            return CUSOLVER_STATUS_INVALID_VALUE;
        return setSizes(workspaceInBytesOnDevice, workspaceInBytesOnHost, elems<T>(2 * n * n + 6 * n));
    });
}
cusolverStatus_t cusolverDnXsyevdx(cusolverDnHandle_t handle, cusolverDnParams_t params, cusolverEigMode_t jobz, cusolverEigRange_t range,
                                   cublasFillMode_t uplo, int64_t n, cudaDataType dataTypeA, void* A, int64_t lda, void* vl, void* vu,
                                   int64_t il, int64_t iu, int64_t* meig64, cudaDataType dataTypeW, void* W, cudaDataType computeType,
                                   void* bufferOnDevice, size_t workspaceInBytesOnDevice, void* bufferOnHost, size_t workspaceInBytesOnHost,
                                   int* info) {
    VGRE_SOLVER_CALL(cusolverDnXsyevdx, handle, params, jobz, range, uplo, n, dataTypeA, A, lda,
        vgre::api::input(vl, vgre_dn_valueBytes(dataTypeW)), vgre::api::input(vu, vgre_dn_valueBytes(dataTypeW)), il,
        iu, meig64, dataTypeW, W, computeType, bufferOnDevice, workspaceInBytesOnDevice,
        vgre::api::scratch(bufferOnHost, workspaceInBytesOnHost), workspaceInBytesOnHost, info);
    VGRE_HOST_ARGS(A, vl, vu, meig64, W, bufferOnDevice, bufferOnHost, info);
    (void)workspaceInBytesOnDevice;
    (void)workspaceInBytesOnHost;
    if (!handle) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (dataTypeA != computeType) return CUSOLVER_STATUS_NOT_SUPPORTED;
    return traced("cusolverDnXsyevdx", onType(dataTypeA, [&](auto z) {
                      using T = decltype(z);
                      using R = real_t<T>;
                      if (dataTypeW != realTypeOf<T>()) return CUSOLVER_STATUS_NOT_SUPPORTED;
                      if (jobBad(jobz)) return invalid(info, 2);
                      const int rc = rangeCode(range);
                      if (rc < 0) return invalid(info, 3);
                      if (fillBad(uplo)) return invalid(info, 4);
                      if (n < 0) return invalid(info, 5);
                      if (ldBad(lda, n)) return invalid(info, 8);
                      if (rc == 1 && (!vl || !vu)) return invalid(info, vl ? 10 : 9);
                      const R lo = vl ? *static_cast<const R*>(vl) : R(0), hi = vu ? *static_cast<const R*>(vu) : R(0);
                      const int rb = rangeBad(range, n, lo, hi, il, iu);
                      if (rb > 0) return invalid(info, 8 + rb);
                      if (!meig64) return invalid(info, 13);
                      idx m = 0;
                      setInfo(info, vgre_la::syevdx(vec(jobz), rc, lo, hi, il, iu, lowerOf(uplo), n, static_cast<T*>(A), lda,
                                                    static_cast<R*>(W), &m));
                      *meig64 = m;
                      return CUSOLVER_STATUS_SUCCESS;
                  }));
}
cusolverStatus_t cusolverDnXsyevBatched_bufferSize(cusolverDnHandle_t handle, cusolverDnParams_t, cusolverEigMode_t jobz,
                                                   cublasFillMode_t uplo, int64_t n, cudaDataType dataTypeA, const void* A, int64_t lda,
                                                   cudaDataType dataTypeW, const void* W, cudaDataType computeType,
                                                   size_t* workspaceInBytesOnDevice, size_t* workspaceInBytesOnHost, int64_t batchSize) {
    VGRE_HOST_ARGS(A, W, workspaceInBytesOnDevice, workspaceInBytesOnHost);
    if (!handle) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (jobBad(jobz) || fillBad(uplo) || n < 0 || ldBad(lda, n) || batchSize < 0) return CUSOLVER_STATUS_INVALID_VALUE;
    if (dataTypeA != computeType) return CUSOLVER_STATUS_NOT_SUPPORTED;
    return onType(dataTypeA, [&](auto z) {
        using T = decltype(z);
        if (dataTypeW != realTypeOf<T>()) return CUSOLVER_STATUS_NOT_SUPPORTED;
        return setSizes(workspaceInBytesOnDevice, workspaceInBytesOnHost, elems<T>(2 * n * n + 6 * n));
    });
}
cusolverStatus_t cusolverDnXsyevBatched(cusolverDnHandle_t handle, cusolverDnParams_t params, cusolverEigMode_t jobz, cublasFillMode_t uplo,
                                        int64_t n, cudaDataType dataTypeA, void* A, int64_t lda, cudaDataType dataTypeW, void* W,
                                        cudaDataType computeType, void* bufferOnDevice, size_t workspaceInBytesOnDevice, void* bufferOnHost,
                                        size_t workspaceInBytesOnHost, int* info, int64_t batchSize) {
    VGRE_SOLVER_CALL(cusolverDnXsyevBatched, handle, params, jobz, uplo, n, dataTypeA, A, lda, dataTypeW,
        W, computeType, bufferOnDevice, workspaceInBytesOnDevice, vgre::api::scratch(bufferOnHost,
        workspaceInBytesOnHost), workspaceInBytesOnHost, info, batchSize);
    VGRE_HOST_ARGS(A, W, bufferOnDevice, bufferOnHost, info);
    (void)workspaceInBytesOnDevice;
    (void)workspaceInBytesOnHost;
    if (!handle) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (dataTypeA != computeType) return CUSOLVER_STATUS_NOT_SUPPORTED;
    if (jobBad(jobz)) return invalid(info, 2);
    if (fillBad(uplo)) return invalid(info, 3);
    if (n < 0) return invalid(info, 4);
    if (ldBad(lda, n)) return invalid(info, 7);
    if (batchSize < 0) return invalid(info, 16);
    return traced("cusolverDnXsyevBatched", onType(dataTypeA, [&](auto z) {
                      using T = decltype(z);
                      if (dataTypeW != realTypeOf<T>()) return CUSOLVER_STATUS_NOT_SUPPORTED;
                      for (int64_t b = 0; b < batchSize; ++b)
                          info[b] = static_cast<int>(vgre_la::syevd(vec(jobz), lowerOf(uplo), n, static_cast<T*>(A) + b * lda * n, lda,
                                                                    static_cast<real_t<T>*>(W) + b * n));
                      return CUSOLVER_STATUS_SUCCESS;
                  }));
}
cusolverStatus_t cusolverDnXgesvd_bufferSize(cusolverDnHandle_t handle, cusolverDnParams_t, signed char jobu, signed char jobvt, int64_t m,
                                             int64_t n, cudaDataType dataTypeA, const void* A, int64_t lda, cudaDataType dataTypeS,
                                             const void* S, cudaDataType dataTypeU, const void* U, int64_t ldu, cudaDataType dataTypeVT,
                                             const void* VT, int64_t ldvt, cudaDataType computeType, size_t* workspaceInBytesOnDevice,
                                             size_t* workspaceInBytesOnHost) {
    VGRE_HOST_ARGS(A, S, U, VT, workspaceInBytesOnDevice, workspaceInBytesOnHost);
    if (!handle) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (svdJobBad(jobu) || svdJobBad(jobvt) || (jobu == 'O' && jobvt == 'O') || m < 0 || n < 0 || m < n || ldBad(lda, m) ||
        ((jobu == 'A' || jobu == 'S') && ldBad(ldu, m)) || (jobvt == 'A' && ldBad(ldvt, n)) ||
        (jobvt == 'S' && ldBad(ldvt, std::min(m, n))))
        return CUSOLVER_STATUS_INVALID_VALUE;
    if (dataTypeA != computeType || dataTypeU != dataTypeA || dataTypeVT != dataTypeA) return CUSOLVER_STATUS_NOT_SUPPORTED;
    return onType(dataTypeA, [&](auto z) {
        using T = decltype(z);
        if (dataTypeS != realTypeOf<T>()) return CUSOLVER_STATUS_NOT_SUPPORTED;
        return setSizes(workspaceInBytesOnDevice, workspaceInBytesOnHost, elems<T>(m * n + 5 * std::max(m, n)));
    });
}
cusolverStatus_t cusolverDnXgesvd(cusolverDnHandle_t handle, cusolverDnParams_t params, signed char jobu, signed char jobvt, int64_t m, int64_t n,
                                  cudaDataType dataTypeA, void* A, int64_t lda, cudaDataType dataTypeS, void* S, cudaDataType dataTypeU,
                                  void* U, int64_t ldu, cudaDataType dataTypeVT, void* VT, int64_t ldvt, cudaDataType computeType,
                                  void* bufferOnDevice, size_t workspaceInBytesOnDevice, void* bufferOnHost, size_t workspaceInBytesOnHost,
                                  int* info) {
    VGRE_SOLVER_CALL(cusolverDnXgesvd, handle, params, jobu, jobvt, m, n, dataTypeA, A, lda, dataTypeS,
        S, dataTypeU, U, ldu, dataTypeVT, VT, ldvt, computeType, bufferOnDevice, workspaceInBytesOnDevice,
        vgre::api::scratch(bufferOnHost, workspaceInBytesOnHost), workspaceInBytesOnHost, info);
    VGRE_HOST_ARGS(A, S, U, VT, bufferOnDevice, bufferOnHost, info);
    (void)workspaceInBytesOnDevice;
    (void)workspaceInBytesOnHost;
    if (!handle) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (dataTypeA != computeType || dataTypeU != dataTypeA || dataTypeVT != dataTypeA) return CUSOLVER_STATUS_NOT_SUPPORTED;
    if (svdJobBad(jobu)) return invalid(info, 2);
    if (svdJobBad(jobvt) || (jobu == 'O' && jobvt == 'O')) return invalid(info, 3);
    if (m < 0) return invalid(info, 4);
    if (n < 0 || m < n) return invalid(info, 5);
    if (ldBad(lda, m)) return invalid(info, 8);
    if ((jobu == 'A' || jobu == 'S') && ldBad(ldu, m)) return invalid(info, 13);
    if ((jobvt == 'A' && ldBad(ldvt, n)) || (jobvt == 'S' && ldBad(ldvt, std::min(m, n)))) return invalid(info, 16);
    return traced("cusolverDnXgesvd", onType(dataTypeA, [&](auto z) {
                      using T = decltype(z);
                      if (dataTypeS != realTypeOf<T>()) return CUSOLVER_STATUS_NOT_SUPPORTED;
                      vgre_la::gesvd(static_cast<char>(jobu), static_cast<char>(jobvt), m, n, static_cast<T*>(A), lda,
                                     static_cast<real_t<T>*>(S), static_cast<T*>(U), ldu, static_cast<T*>(VT), ldvt);
                      setInfo(info, 0);
                      return CUSOLVER_STATUS_SUCCESS;
                  }));
}
cusolverStatus_t cusolverDnXgesvdp_bufferSize(cusolverDnHandle_t handle, cusolverDnParams_t, cusolverEigMode_t jobz, int econ, int64_t m,
                                              int64_t n, cudaDataType dataTypeA, const void* A, int64_t lda, cudaDataType dataTypeS,
                                              const void* S, cudaDataType dataTypeU, const void* U, int64_t ldu, cudaDataType dataTypeV,
                                              const void* V, int64_t ldv, cudaDataType computeType, size_t* workspaceInBytesOnDevice,
                                              size_t* workspaceInBytesOnHost) {
    VGRE_HOST_ARGS(A, S, U, V, workspaceInBytesOnDevice, workspaceInBytesOnHost);
    (void)econ;
    if (!handle) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (gesvdjBad(jobz, m, n, lda, ldu, ldv)) return CUSOLVER_STATUS_INVALID_VALUE;
    if (dataTypeA != computeType || dataTypeU != dataTypeA || dataTypeV != dataTypeA) return CUSOLVER_STATUS_NOT_SUPPORTED;
    return onType(dataTypeA, [&](auto z) {
        using T = decltype(z);
        if (dataTypeS != realTypeOf<T>()) return CUSOLVER_STATUS_NOT_SUPPORTED;
        return setSizes(workspaceInBytesOnDevice, workspaceInBytesOnHost, elems<T>(m * n + m * m + n * n));
    });
}
cusolverStatus_t cusolverDnXgesvdp(cusolverDnHandle_t handle, cusolverDnParams_t params, cusolverEigMode_t jobz, int econ, int64_t m, int64_t n,
                                   cudaDataType dataTypeA, void* A, int64_t lda, cudaDataType dataTypeS, void* S, cudaDataType dataTypeU,
                                   void* U, int64_t ldu, cudaDataType dataTypeV, void* V, int64_t ldv, cudaDataType computeType,
                                   void* bufferOnDevice, size_t workspaceInBytesOnDevice, void* bufferOnHost, size_t workspaceInBytesOnHost,
                                   int* d_info, double* h_err_sigma) {
    VGRE_SOLVER_CALL(cusolverDnXgesvdp, handle, params, jobz, econ, m, n, dataTypeA, A, lda, dataTypeS,
        S, dataTypeU, U, ldu, dataTypeV, V, ldv, computeType, bufferOnDevice, workspaceInBytesOnDevice,
        vgre::api::scratch(bufferOnHost, workspaceInBytesOnHost), workspaceInBytesOnHost, d_info, h_err_sigma);
    VGRE_HOST_ARGS(A, S, U, V, bufferOnDevice, bufferOnHost, d_info, h_err_sigma);
    (void)workspaceInBytesOnDevice;
    (void)workspaceInBytesOnHost;
    if (!handle) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (dataTypeA != computeType || dataTypeU != dataTypeA || dataTypeV != dataTypeA) return CUSOLVER_STATUS_NOT_SUPPORTED;
    if (jobBad(jobz)) return invalid(d_info, 2);
    if (m < 0) return invalid(d_info, 4);
    if (n < 0) return invalid(d_info, 5);
    if (ldBad(lda, m)) return invalid(d_info, 8);
    if (vec(jobz) && ldBad(ldu, m)) return invalid(d_info, 13);
    if (vec(jobz) && ldBad(ldv, n)) return invalid(d_info, 16);
    return traced("cusolverDnXgesvdp", onType(dataTypeA, [&](auto z) {
                      using T = decltype(z);
                      if (dataTypeS != realTypeOf<T>()) return CUSOLVER_STATUS_NOT_SUPPORTED;
                      gesvdjOne(vec(jobz), econ != 0, m, n, static_cast<const T*>(A), lda, static_cast<real_t<T>*>(S), static_cast<T*>(U), ldu,
                                static_cast<T*>(V), ldv, nullptr);
                      setInfo(d_info, 0);
                      if (h_err_sigma) *h_err_sigma = 0;   // "Always 0. Retained for API compatibility."
                      return CUSOLVER_STATUS_SUCCESS;
                  }));
}
static int gesvdrBad(signed char jobu, signed char jobv, int64_t m, int64_t n, int64_t k, int64_t p, int64_t niters, int64_t lda,
                     int64_t ldu, int64_t ldv) {
    if (jobu != 'S' && jobu != 'N') return 2;
    if (jobv != 'S' && jobv != 'N') return 3;
    if (m < 0) return 4;
    if (n < 0) return 5;
    if (k < 1 || k > std::min(m, n)) return 6;
    if (p < 0 || k + p > std::min(m, n)) return 7;
    if (niters < 0) return 8;
    if (ldBad(lda, m)) return 11;
    if (jobu == 'S' && ldBad(ldu, m)) return 16;
    if (jobv == 'S' && ldBad(ldv, n)) return 19;
    return 0;
}
cusolverStatus_t cusolverDnXgesvdr_bufferSize(cusolverDnHandle_t handle, cusolverDnParams_t params, signed char jobu, signed char jobv,
                                              int64_t m, int64_t n, int64_t k, int64_t p, int64_t niters, cudaDataType dataTypeA,
                                              const void* A, int64_t lda, cudaDataType dataTypeSrand, const void* Srand,
                                              cudaDataType dataTypeUrand, const void* Urand, int64_t ldUrand, cudaDataType dataTypeVrand,
                                              const void* Vrand, int64_t ldVrand, cudaDataType computeType, size_t* workspaceInBytesOnDevice,
                                              size_t* workspaceInBytesOnHost) {
    VGRE_HOST_ARGS(A, Srand, Urand, Vrand, workspaceInBytesOnDevice, workspaceInBytesOnHost);
    if (!handle) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (!params || gesvdrBad(jobu, jobv, m, n, k, p, niters, lda, ldUrand, ldVrand)) return CUSOLVER_STATUS_INVALID_VALUE;
    if (dataTypeA != computeType || dataTypeUrand != dataTypeA || dataTypeVrand != dataTypeA) return CUSOLVER_STATUS_NOT_SUPPORTED;
    return onType(dataTypeA, [&](auto z) {
        using T = decltype(z);
        if (dataTypeSrand != realTypeOf<T>()) return CUSOLVER_STATUS_NOT_SUPPORTED;
        return setSizes(workspaceInBytesOnDevice, workspaceInBytesOnHost, elems<T>((m + n) * (k + p) * 2));
    });
}
cusolverStatus_t cusolverDnXgesvdr(cusolverDnHandle_t handle, cusolverDnParams_t params, signed char jobu, signed char jobv, int64_t m,
                                   int64_t n, int64_t k, int64_t p, int64_t niters, cudaDataType dataTypeA, void* A, int64_t lda,
                                   cudaDataType dataTypeSrand, void* Srand, cudaDataType dataTypeUrand, void* Urand, int64_t ldUrand,
                                   cudaDataType dataTypeVrand, void* Vrand, int64_t ldVrand, cudaDataType computeType, void* bufferOnDevice,
                                   size_t workspaceInBytesOnDevice, void* bufferOnHost, size_t workspaceInBytesOnHost, int* d_info) {
    VGRE_SOLVER_CALL(cusolverDnXgesvdr, handle, params, jobu, jobv, m, n, k, p, niters, dataTypeA, A, lda,
        dataTypeSrand, Srand, dataTypeUrand, Urand, ldUrand, dataTypeVrand, Vrand, ldVrand, computeType,
        bufferOnDevice, workspaceInBytesOnDevice, vgre::api::scratch(bufferOnHost, workspaceInBytesOnHost),
        workspaceInBytesOnHost, d_info);
    VGRE_HOST_ARGS(A, Srand, Urand, Vrand, bufferOnDevice, bufferOnHost, d_info);
    (void)workspaceInBytesOnDevice;
    (void)workspaceInBytesOnHost;
    if (!handle) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (!params) return invalid(d_info, 1);   // "params must be non-NULL"
    if (dataTypeA != computeType || dataTypeUrand != dataTypeA || dataTypeVrand != dataTypeA) return CUSOLVER_STATUS_NOT_SUPPORTED;
    if (const int bad = gesvdrBad(jobu, jobv, m, n, k, p, niters, lda, ldUrand, ldVrand)) return invalid(d_info, bad);
    return traced("cusolverDnXgesvdr", onType(dataTypeA, [&](auto z) {
                      using T = decltype(z);
                      if (dataTypeSrand != realTypeOf<T>()) return CUSOLVER_STATUS_NOT_SUPPORTED;
                      vgre_la::gesvdr(jobu == 'S', jobv == 'S', m, n, k, p, niters, static_cast<const T*>(A), lda,
                                      static_cast<real_t<T>*>(Srand), static_cast<T*>(Urand), ldUrand, static_cast<T*>(Vrand), ldVrand);
                      setInfo(d_info, 0);
                      return CUSOLVER_STATUS_SUCCESS;
                  }));
}
// Xgeev's type combinations: S / D (W real 2n or complex n, vectors real), C / Z
static bool geevTypes(cudaDataType a, cudaDataType w, cudaDataType vl, cudaDataType vr, cudaDataType c) {
    if (a != c || vl != a || vr != a) return false;
    if (a == CUDA_R_32F) return w == CUDA_R_32F || w == CUDA_C_32F;
    if (a == CUDA_R_64F) return w == CUDA_R_64F || w == CUDA_C_64F;
    return (a == CUDA_C_32F || a == CUDA_C_64F) && w == a;
}
static int geevBad(cusolverEigMode_t jobvl, cusolverEigMode_t jobvr, int64_t n, int64_t lda, int64_t ldvl, int64_t ldvr) {
    if (jobBad(jobvl)) return 2;
    if (jobBad(jobvr)) return 3;
    if (n < 0) return 4;
    if (ldBad(lda, n)) return 7;
    if (vec(jobvl) && ldvl < n) return 12;
    if (vec(jobvr) && ldvr < n) return 15;
    return 0;
}
cusolverStatus_t cusolverDnXgeev_bufferSize(cusolverDnHandle_t handle, cusolverDnParams_t, cusolverEigMode_t jobvl, cusolverEigMode_t jobvr,
                                            int64_t n, cudaDataType dataTypeA, const void* A, int64_t lda, cudaDataType dataTypeW,
                                            const void* W, cudaDataType dataTypeVL, const void* VL, int64_t ldvl, cudaDataType dataTypeVR,
                                            const void* VR, int64_t ldvr, cudaDataType computeType, size_t* workspaceInBytesOnDevice,
                                            size_t* workspaceInBytesOnHost) {
    VGRE_HOST_ARGS(A, W, VL, VR, workspaceInBytesOnDevice, workspaceInBytesOnHost);
    if (!handle) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (geevBad(jobvl, jobvr, n, lda, ldvl, ldvr)) return CUSOLVER_STATUS_INVALID_VALUE;
    if (!geevTypes(dataTypeA, dataTypeW, dataTypeVL, dataTypeVR, computeType)) return CUSOLVER_STATUS_NOT_SUPPORTED;
    return onType(dataTypeA, [&](auto z) {
        using T = decltype(z);
        return setSizes(workspaceInBytesOnDevice, workspaceInBytesOnHost, elems<std::complex<real_t<T>>>(3 * n * n + 4 * n));
    });
}
cusolverStatus_t cusolverDnXgeev(cusolverDnHandle_t handle, cusolverDnParams_t params, cusolverEigMode_t jobvl, cusolverEigMode_t jobvr, int64_t n,
                                 cudaDataType dataTypeA, void* A, int64_t lda, cudaDataType dataTypeW, void* W, cudaDataType dataTypeVL,
                                 void* VL, int64_t ldvl, cudaDataType dataTypeVR, void* VR, int64_t ldvr, cudaDataType computeType,
                                 void* bufferOnDevice, size_t workspaceInBytesOnDevice, void* bufferOnHost, size_t workspaceInBytesOnHost,
                                 int* info) {
    VGRE_SOLVER_CALL(cusolverDnXgeev, handle, params, jobvl, jobvr, n, dataTypeA, A, lda, dataTypeW, W,
        dataTypeVL, VL, ldvl, dataTypeVR, VR, ldvr, computeType, bufferOnDevice, workspaceInBytesOnDevice,
        vgre::api::scratch(bufferOnHost, workspaceInBytesOnHost), workspaceInBytesOnHost, info);
    VGRE_HOST_ARGS(A, W, VL, VR, bufferOnDevice, bufferOnHost, info);
    (void)workspaceInBytesOnDevice;
    (void)workspaceInBytesOnHost;
    if (!handle) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (!geevTypes(dataTypeA, dataTypeW, dataTypeVL, dataTypeVR, computeType)) return CUSOLVER_STATUS_NOT_SUPPORTED;
    if (const int bad = geevBad(jobvl, jobvr, n, lda, ldvl, ldvr)) return invalid(info, bad);
    const bool wl = vec(jobvl), wr = vec(jobvr);
    return traced("cusolverDnXgeev", onType(dataTypeA, [&](auto z) {
                      using T = decltype(z);
                      using R = real_t<T>;
                      using C = std::complex<R>;
                      if constexpr (kCx<T>) {
                          const vgre_la::Geev<C> g = vgre_la::geevComplex(n, static_cast<const C*>(A), lda, wl, wr);
                          C* w = static_cast<C*>(W);
                          for (int64_t i = 0; i < n; ++i) w[i] = g.w[static_cast<size_t>(i)];
                          if (!g.info)
                              for (int64_t j = 0; j < n; ++j)
                                  for (int64_t i = 0; i < n; ++i) {
                                      if (wl) static_cast<C*>(VL)[i + j * ldvl] = g.vl[static_cast<size_t>(i + j * n)];
                                      if (wr) static_cast<C*>(VR)[i + j * ldvr] = g.vr[static_cast<size_t>(i + j * n)];
                                  }
                          setInfo(info, g.info);
                      } else {
                          const vgre_la::GeevReal<R> g = vgre_la::geevReal(n, static_cast<const R*>(A), lda, wl, wr);
                          if (dataTypeW == realTypeOf<T>()) {
                              R* w = static_cast<R*>(W);   // real parts, then imaginary parts
                              for (int64_t i = 0; i < n; ++i) {
                                  w[i] = g.wr[static_cast<size_t>(i)];
                                  w[n + i] = g.wi[static_cast<size_t>(i)];
                              }
                          } else {
                              C* w = static_cast<C*>(W);
                              for (int64_t i = 0; i < n; ++i) w[i] = C(g.wr[static_cast<size_t>(i)], g.wi[static_cast<size_t>(i)]);
                          }
                          if (!g.info)
                              for (int64_t j = 0; j < n; ++j)
                                  for (int64_t i = 0; i < n; ++i) {
                                      if (wl) static_cast<R*>(VL)[i + j * ldvl] = g.vl[static_cast<size_t>(i + j * n)];
                                      if (wr) static_cast<R*>(VR)[i + j * ldvr] = g.vr[static_cast<size_t>(i + j * n)];
                                  }
                          setInfo(info, g.info);
                      }
                      return CUSOLVER_STATUS_SUCCESS;
                  }));
}

}   // extern "C"
