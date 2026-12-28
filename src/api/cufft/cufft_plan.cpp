#include "vgre/core/device_residency.h"
#include "cufft_internal.h"

#include <climits>
#include <cstring>

namespace vgre_cufft {

std::mutex g_planMutex;
std::unordered_map<uint64_t, CufftPlan> g_plans;
uint64_t g_nextPlanId = 1;

uint64_t allocPlanId() {
    constexpr uint64_t kMax = 0x7fffffff;
    if (g_plans.size() >= kMax) return 0;
    for (;;) {
        if (g_nextPlanId == 0 || g_nextPlanId > kMax) g_nextPlanId = 1;
        const uint64_t id = g_nextPlanId++;
        if (!g_plans.count(id)) return id;
    }
}

bool lookupPlan(cufftHandle plan, CufftPlan &out) {
    std::lock_guard<std::mutex> lk(g_planMutex);
    auto it = g_plans.find(plan);
    if (it == g_plans.end()) return false;
    out = it->second;
    return true;
}

// The checks and layout of a plan of these parameters (cufftMakePlan* / cufftGetSize* /
// cufftEstimate*); a plan made with gpus set must fit cuFFT's multi-GPU layouts.
cufftResult_t shapePlan(CufftPlan &p, int rank, const long long *n, const long long *inembed,
                        long long istride, long long idist, const long long *onembed,
                        long long ostride, long long odist, cufftType_t type, long long batch) {
    if (!n || rank < 1 || rank > 3) return CUFFT_INVALID_VALUE;
    if (!isValidType(type)) return CUFFT_INVALID_TYPE;
    if (batch <= 0) return CUFFT_INVALID_VALUE;
    if (batch > INT_MAX) return CUFFT_INVALID_SIZE;
    for (int d = 0; d < rank; ++d) {
        if (n[d] <= 0) return CUFFT_INVALID_SIZE;
        if (n[d] > INT_MAX / 2) return CUFFT_INVALID_SIZE;
    }
    if ((type == CUFFT_DCT2 || type == CUFFT_DCT3) && (rank != 1 || (inembed && onembed)))
        return CUFFT_INVALID_VALUE;
    CufftPlan q;
    q.stream = p.stream;
    q.gpus = p.gpus;
    q.autoAllocate = p.autoAllocate;
    q.workAreas = p.workAreas;
    q.minimalWorkArea = p.minimalWorkArea;
    q.patientJit = p.patientJit;
    q.maxHostThreads = p.maxHostThreads;
    q.rank = rank;
    q.nx = static_cast<int>(n[0]);
    q.ny = rank >= 2 ? static_cast<int>(n[1]) : 0;
    q.nz = rank >= 3 ? static_cast<int>(n[2]) : 0;
    q.type = type;
    q.batch = static_cast<int>(batch);
    // inembed / onembed NULL: the basic layout, the other advanced parameters ignored
    q.advanced = inembed && onembed;
    if (q.advanced) {
        if (istride <= 0 || ostride <= 0 || idist <= 0 || odist <= 0) return CUFFT_INVALID_VALUE;
        for (int d = 1; d < rank; ++d) {
            // each side's own extents: the complex side of a real transform halves the last dim
            const long long last = n[d] / 2 + 1;
            const long long inN = (d == rank - 1 && isComplexToReal(type)) ? last : n[d];
            const long long outN = (d == rank - 1 && isRealToComplex(type)) ? last : n[d];
            if (inembed[d] < inN || onembed[d] < outN) return CUFFT_INVALID_VALUE;
        }
        q.istride = istride;
        q.ostride = ostride;
        q.idist = idist;
        q.odist = odist;
        for (int d = 0; d < rank; ++d) { q.inembed[d] = inembed[d]; q.onembed[d] = onembed[d]; }
    }
    if (!q.gpus.empty()) {
        // cuFFT: no multi-GPU half / bfloat16 transforms; data in the basic layout
        if (isHalfType(type) || type == CUFFT_DCT2 || type == CUFFT_DCT3) return CUFFT_INVALID_TYPE;
        if (q.advanced) return CUFFT_INVALID_VALUE;
        // a single 1-d transform over GPUs (cuFFT's string / substring data order) is not
        // implemented; batched 1-d and single 2-d / 3-d transforms are
        if (rank == 1 && batch == 1) return CUFFT_NOT_SUPPORTED;
        const long long split = batch > 1 ? batch : n[0];
        if (split < static_cast<long long>(q.gpus.size())) return CUFFT_INVALID_SIZE;
    }
    int ni[3] = {q.nx, q.ny, q.nz};
    q.workSize = q.minimalWorkArea ? 0 : estimateWorkspaceBytesFor(rank, ni, type, q.batch);
    p = q;
    return CUFFT_SUCCESS;
}

// cufftMakePlan* on handle `plan`.
cufftResult_t makePlan(cufftHandle plan, int rank, const long long *n, const long long *inembed,
                       long long istride, long long idist, const long long *onembed,
                       long long ostride, long long odist, cufftType_t type, long long batch,
                       size_t *workSize) {
    std::lock_guard<std::mutex> lk(g_planMutex);
    auto it = g_plans.find(plan);
    if (it == g_plans.end()) return CUFFT_INVALID_PLAN;
    CufftPlan p = it->second;
    cufftResult_t st = shapePlan(p, rank, n, inembed, istride, idist, onembed, ostride, odist, type, batch);
    if (st != CUFFT_SUCCESS) return st;
    it->second = p;
    if (workSize) {
        if (p.gpus.empty()) workSize[0] = p.workSize;
        else for (size_t g = 0; g < p.gpus.size(); ++g) workSize[g] = p.workSize / p.gpus.size();
    }
    return CUFFT_SUCCESS;
}

// The work size a plan of these parameters would report.
cufftResult_t sizeFor(cufftHandle plan, int rank, const long long *n, const long long *inembed,
                      long long istride, long long idist, const long long *onembed,
                      long long ostride, long long odist, cufftType_t type, long long batch,
                      size_t *workSize) {
    if (!workSize) return CUFFT_INVALID_VALUE;
    CufftPlan p;
    if (plan >= 0 && !lookupPlan(plan, p)) return CUFFT_INVALID_PLAN;
    cufftResult_t st = shapePlan(p, rank, n, inembed, istride, idist, onembed, ostride, odist, type, batch);
    if (st != CUFFT_SUCCESS) return st;
    *workSize = p.workSize;
    return CUFFT_SUCCESS;
}

// int arrays widened (nullptr stays nullptr).
struct Wide {
    long long v[3] = {0, 0, 0};
    const long long *p = nullptr;
    Wide(int rank, const int *a) {
        if (!a || rank < 1 || rank > 3) return;
        for (int i = 0; i < rank; ++i) v[i] = a[i];
        p = v;
    }
};

cufftResult_t newPlan(cufftHandle *plan, int rank, const long long *n, const long long *inembed,
                      long long istride, long long idist, const long long *onembed,
                      long long ostride, long long odist, cufftType_t type, long long batch) {
    if (!plan) return CUFFT_INVALID_VALUE;
    CufftPlan p;
    cufftResult_t st = shapePlan(p, rank, n, inembed, istride, idist, onembed, ostride, odist, type, batch);
    if (st != CUFFT_SUCCESS) return st;
    std::lock_guard<std::mutex> lk(g_planMutex);
    uint64_t id = allocPlanId();
    if (!id) return CUFFT_ALLOC_FAILED;
    g_plans[id] = p;
    *plan = static_cast<cufftHandle>(id);
    return CUFFT_SUCCESS;
}

} // namespace vgre_cufft

using namespace vgre_cufft;

extern "C" {

cufftResult_t cufftCreate(cufftHandle *handle) {
  VGRE_HOST_ACCESS();
    if (!handle) return CUFFT_INVALID_VALUE;
    std::lock_guard<std::mutex> lk(g_planMutex);
    uint64_t id = allocPlanId();
    if (!id) return CUFFT_ALLOC_FAILED;
    g_plans[id] = CufftPlan{};
    *handle = static_cast<cufftHandle>(id);
    return CUFFT_SUCCESS;
}

cufftResult_t cufftPlan1d(cufftHandle *plan, int nx, cufftType_t type, int batch) {
  VGRE_HOST_ACCESS();
    const long long n[1] = {nx};
    return newPlan(plan, 1, n, nullptr, 1, 0, nullptr, 1, 0, type, batch);
}

cufftResult_t cufftPlan2d(cufftHandle *plan, int nx, int ny, cufftType_t type) {
  VGRE_HOST_ACCESS();
    const long long n[2] = {nx, ny};
    return newPlan(plan, 2, n, nullptr, 1, 0, nullptr, 1, 0, type, 1);
}

cufftResult_t cufftPlan3d(cufftHandle *plan, int nx, int ny, int nz, cufftType_t type) {
  VGRE_HOST_ACCESS();
    const long long n[3] = {nx, ny, nz};
    return newPlan(plan, 3, n, nullptr, 1, 0, nullptr, 1, 0, type, 1);
}

cufftResult_t cufftPlanMany(cufftHandle *plan, int rank, int *n, int *inembed,
                            int istride, int idist, int *onembed, int ostride,
                            int odist, cufftType_t type, int batch) {
  VGRE_HOST_ACCESS();
    Wide wn(rank, n), wi(rank, inembed), wo(rank, onembed);
    if (!wn.p) return CUFFT_INVALID_VALUE;
    return newPlan(plan, rank, wn.p, wi.p, istride, idist, wo.p, ostride, odist, type, batch);
}

cufftResult_t cufftMakePlan1d(cufftHandle plan, int nx, cufftType_t type, int batch, size_t *workSize) {
  VGRE_HOST_ARGS(workSize);
    const long long n[1] = {nx};
    return makePlan(plan, 1, n, nullptr, 1, 0, nullptr, 1, 0, type, batch, workSize);
}

cufftResult_t cufftMakePlan2d(cufftHandle plan, int nx, int ny, cufftType_t type, size_t *workSize) {
  VGRE_HOST_ARGS(workSize);
    const long long n[2] = {nx, ny};
    return makePlan(plan, 2, n, nullptr, 1, 0, nullptr, 1, 0, type, 1, workSize);
}

cufftResult_t cufftMakePlan3d(cufftHandle plan, int nx, int ny, int nz, cufftType_t type, size_t *workSize) {
  VGRE_HOST_ARGS(workSize);
    const long long n[3] = {nx, ny, nz};
    return makePlan(plan, 3, n, nullptr, 1, 0, nullptr, 1, 0, type, 1, workSize);
}

cufftResult_t cufftMakePlanMany(cufftHandle plan, int rank, int *n, int *inembed,
                                int istride, int idist, int *onembed, int ostride,
                                int odist, cufftType_t type, int batch, size_t *workSize) {
  VGRE_HOST_ARGS(n, inembed, onembed, workSize);
    Wide wn(rank, n), wi(rank, inembed), wo(rank, onembed);
    if (!wn.p) return CUFFT_INVALID_VALUE;
    return makePlan(plan, rank, wn.p, wi.p, istride, idist, wo.p, ostride, odist, type, batch, workSize);
}

cufftResult_t cufftMakePlanMany64(cufftHandle plan, int rank, long long int *n,
                                  long long int *inembed, long long int istride, long long int idist,
                                  long long int *onembed, long long int ostride, long long int odist,
                                  cufftType_t type, long long int batch, size_t *workSize) {
  VGRE_HOST_ARGS(n, inembed, onembed, workSize);
    return makePlan(plan, rank, n, inembed, istride, idist, onembed, ostride, odist, type, batch, workSize);
}

cufftResult_t cufftDestroy(cufftHandle plan) {
  VGRE_HOST_ACCESS();
    std::lock_guard<std::mutex> lk(g_planMutex);
    return g_plans.erase(plan) ? CUFFT_SUCCESS : CUFFT_INVALID_PLAN;
}

cufftResult_t cufftSetStream(cufftHandle plan, void *stream) {
  VGRE_HOST_ARGS(stream);
    std::lock_guard<std::mutex> lk(g_planMutex);
    auto it = g_plans.find(plan);
    if (it == g_plans.end()) return CUFFT_INVALID_PLAN;
    it->second.stream = stream;
    return CUFFT_SUCCESS;
}

cufftResult_t cufftGetStream(cufftHandle plan, void **stream) {
  VGRE_HOST_ACCESS();
    if (!stream) return CUFFT_INVALID_VALUE;
    std::lock_guard<std::mutex> lk(g_planMutex);
    auto it = g_plans.find(plan);
    if (it == g_plans.end()) return CUFFT_INVALID_PLAN;
    *stream = it->second.stream;
    return CUFFT_SUCCESS;
}

// The transforms run in host temporaries: a work area is recorded, never needed.
cufftResult_t cufftSetWorkArea(cufftHandle plan, void *workArea) {
  VGRE_HOST_ARGS(workArea);
    std::lock_guard<std::mutex> lk(g_planMutex);
    auto it = g_plans.find(plan);
    if (it == g_plans.end()) return CUFFT_INVALID_PLAN;
    it->second.workAreas.assign(1, workArea);
    return CUFFT_SUCCESS;
}

cufftResult_t cufftSetAutoAllocation(cufftHandle plan, int autoAllocate) {
  VGRE_HOST_ACCESS();
    std::lock_guard<std::mutex> lk(g_planMutex);
    auto it = g_plans.find(plan);
    if (it == g_plans.end()) return CUFFT_INVALID_PLAN;
    it->second.autoAllocate = autoAllocate != 0;
    return CUFFT_SUCCESS;
}

cufftResult_t cufftGetVersion(int *version) {
  VGRE_HOST_ARGS(version);
    if (!version) return CUFFT_INVALID_VALUE;
    *version = CUFFT_VERSION;
    return CUFFT_SUCCESS;
}

cufftResult_t cufftGetProperty(int type, int *value) {
  VGRE_HOST_ARGS(value);
    if (!value) return CUFFT_INVALID_VALUE;
    switch (type) {
    case 0: *value = CUFFT_VER_MAJOR; return CUFFT_SUCCESS;   // MAJOR_VERSION
    case 1: *value = CUFFT_VER_MINOR; return CUFFT_SUCCESS;   // MINOR_VERSION
    case 2: *value = CUFFT_VER_PATCH; return CUFFT_SUCCESS;   // PATCH_LEVEL
    default: return CUFFT_INVALID_TYPE;
    }
}

cufftResult_t cufftSetPlanPropertyInt64(cufftHandle plan, int property, const long long int inputValueInt) {
  VGRE_HOST_ACCESS();
    std::lock_guard<std::mutex> lk(g_planMutex);
    auto it = g_plans.find(plan);
    if (it == g_plans.end()) return CUFFT_INVALID_PLAN;
    switch (property) {
    case NVFFT_PLAN_PROPERTY_INT64_PATIENT_JIT:
        if (inputValueInt != 0 && inputValueInt != 1) return CUFFT_INVALID_VALUE;
        it->second.patientJit = inputValueInt;
        return CUFFT_SUCCESS;
    case NVFFT_PLAN_PROPERTY_INT64_MAX_NUM_HOST_THREADS:
        if (inputValueInt < 1) return CUFFT_INVALID_VALUE;
        it->second.maxHostThreads = inputValueInt;
        return CUFFT_SUCCESS;
    default:
        return CUFFT_NOT_SUPPORTED;
    }
}

cufftResult_t cufftGetPlanPropertyInt64(cufftHandle plan, int property, long long int *returnPtrValue) {
  VGRE_HOST_ARGS(returnPtrValue);
    if (!returnPtrValue) return CUFFT_INVALID_VALUE;
    std::lock_guard<std::mutex> lk(g_planMutex);
    auto it = g_plans.find(plan);
    if (it == g_plans.end()) return CUFFT_INVALID_PLAN;
    switch (property) {
    case NVFFT_PLAN_PROPERTY_INT64_PATIENT_JIT: *returnPtrValue = it->second.patientJit; return CUFFT_SUCCESS;
    case NVFFT_PLAN_PROPERTY_INT64_MAX_NUM_HOST_THREADS: *returnPtrValue = it->second.maxHostThreads; return CUFFT_SUCCESS;
    default: return CUFFT_NOT_SUPPORTED;
    }
}

cufftResult_t cufftResetPlanProperty(cufftHandle plan, int property) {
  VGRE_HOST_ACCESS();
    std::lock_guard<std::mutex> lk(g_planMutex);
    auto it = g_plans.find(plan);
    if (it == g_plans.end()) return CUFFT_INVALID_PLAN;
    switch (property) {
    case NVFFT_PLAN_PROPERTY_INT64_PATIENT_JIT: it->second.patientJit = 0; return CUFFT_SUCCESS;
    case NVFFT_PLAN_PROPERTY_INT64_MAX_NUM_HOST_THREADS: it->second.maxHostThreads = 0; return CUFFT_SUCCESS;
    default: return CUFFT_NOT_SUPPORTED;
    }
}

cufftResult_t cufftEstimate1d(int nx, cufftType_t type, int batch, size_t *workSize) {
  VGRE_HOST_ARGS(workSize);
    const long long n[1] = {nx};
    return sizeFor(-1, 1, n, nullptr, 1, 0, nullptr, 1, 0, type, batch, workSize);
}

cufftResult_t cufftEstimate2d(int nx, int ny, cufftType_t type, size_t *workSize) {
  VGRE_HOST_ARGS(workSize);
    const long long n[2] = {nx, ny};
    return sizeFor(-1, 2, n, nullptr, 1, 0, nullptr, 1, 0, type, 1, workSize);
}

cufftResult_t cufftEstimate3d(int nx, int ny, int nz, cufftType_t type, size_t *workSize) {
  VGRE_HOST_ARGS(workSize);
    const long long n[3] = {nx, ny, nz};
    return sizeFor(-1, 3, n, nullptr, 1, 0, nullptr, 1, 0, type, 1, workSize);
}

cufftResult_t cufftEstimateMany(int rank, int *n, int *inembed, int istride, int idist,
                                int *onembed, int ostride, int odist, cufftType_t type,
                                int batch, size_t *workSize) {
  VGRE_HOST_ARGS(n, inembed, onembed, workSize);
    Wide wn(rank, n), wi(rank, inembed), wo(rank, onembed);
    if (!wn.p) return CUFFT_INVALID_VALUE;
    return sizeFor(-1, rank, wn.p, wi.p, istride, idist, wo.p, ostride, odist, type, batch, workSize);
}

cufftResult_t cufftGetSize1d(cufftHandle plan, int nx, cufftType_t type, int batch, size_t *workSize) {
  VGRE_HOST_ARGS(workSize);
    const long long n[1] = {nx};
    return sizeFor(plan, 1, n, nullptr, 1, 0, nullptr, 1, 0, type, batch, workSize);
}

cufftResult_t cufftGetSize2d(cufftHandle plan, int nx, int ny, cufftType_t type, size_t *workSize) {
  VGRE_HOST_ARGS(workSize);
    const long long n[2] = {nx, ny};
    return sizeFor(plan, 2, n, nullptr, 1, 0, nullptr, 1, 0, type, 1, workSize);
}

cufftResult_t cufftGetSize3d(cufftHandle plan, int nx, int ny, int nz, cufftType_t type, size_t *workSize) {
  VGRE_HOST_ARGS(workSize);
    const long long n[3] = {nx, ny, nz};
    return sizeFor(plan, 3, n, nullptr, 1, 0, nullptr, 1, 0, type, 1, workSize);
}

cufftResult_t cufftGetSizeMany(cufftHandle plan, int rank, int *n, int *inembed,
                               int istride, int idist, int *onembed, int ostride,
                               int odist, cufftType_t type, int batch, size_t *workSize) {
  VGRE_HOST_ARGS(n, inembed, onembed, workSize);
    Wide wn(rank, n), wi(rank, inembed), wo(rank, onembed);
    if (!wn.p) return CUFFT_INVALID_VALUE;
    return sizeFor(plan, rank, wn.p, wi.p, istride, idist, wo.p, ostride, odist, type, batch, workSize);
}

cufftResult_t cufftGetSizeMany64(cufftHandle plan, int rank, long long int *n,
                                 long long int *inembed, long long int istride, long long int idist,
                                 long long int *onembed, long long int ostride, long long int odist,
                                 cufftType_t type, long long int batch, size_t *workSize) {
  VGRE_HOST_ARGS(n, inembed, onembed, workSize);
    return sizeFor(plan, rank, n, inembed, istride, idist, onembed, ostride, odist, type, batch, workSize);
}

cufftResult_t cufftGetSize(cufftHandle handle, size_t *workSize) {
  VGRE_HOST_ARGS(workSize);
    if (!workSize) return CUFFT_INVALID_VALUE;
    CufftPlan p;
    if (!lookupPlan(handle, p)) return CUFFT_INVALID_PLAN;
    *workSize = p.workSize;
    return CUFFT_SUCCESS;
}

static_assert(sizeof(vgre_cufft_ipc_handle_t) == 64,
              "cuFFT IPC handle must be exactly 64 bytes");

cufftResult_t cufftGetPlanIpcHandle(cufftHandle plan, vgre_cufft_ipc_handle_t *handle) {
  VGRE_HOST_ACCESS();
    if (!handle) return CUFFT_INVALID_VALUE;
    std::lock_guard<std::mutex> lk(g_planMutex);
    auto it = g_plans.find(static_cast<uint64_t>(plan));
    if (it == g_plans.end()) return CUFFT_INVALID_PLAN;
    const CufftPlan &p = it->second;
    handle->rank = p.rank;
    handle->nx = p.nx;
    handle->ny = p.ny;
    handle->nz = p.nz;
    handle->batch = p.batch;
    handle->type = static_cast<int32_t>(p.type);
    memset(handle->reserved, 0, sizeof(handle->reserved));
    return CUFFT_SUCCESS;
}

cufftResult_t cufftCreatePlanFromIpcHandle(cufftHandle *plan,
                                           const vgre_cufft_ipc_handle_t *handle) {
  VGRE_HOST_ACCESS();
    if (!plan || !handle || handle->rank < 1 || handle->rank > 3)
        return CUFFT_INVALID_VALUE;

    const long long n[3] = {handle->nx, handle->ny, handle->nz};
    return newPlan(plan, handle->rank, n, nullptr, 1, 0, nullptr, 1, 0,
                   static_cast<cufftType_t>(handle->type), handle->batch);
}

} // extern "C"
