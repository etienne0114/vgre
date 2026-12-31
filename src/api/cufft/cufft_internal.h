#pragma once

#include "vgre/api/library_call.h"
#include "vgre/api/cufft_shim.h"

#include <algorithm>
#include <complex>
#include <cstdint>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace vgre_cufft {

inline int nextPow2(int n) {
    int p = 1;
    while (p < n) p <<= 1;
    return p;
}

inline bool isPow2(int n) { return n > 0 && (n & (n - 1)) == 0; }

// n is a power of 4 iff it is a power of 2 with its single set bit at an
// even bit position (bit 0, 2, 4, …): 4^k = 2^{2k} for k = 0,1,2,…
// Mask 0x55555555 selects even-position bits in a 32-bit integer.
inline bool isPow4(int n) {
    return n > 0 && (n & (n - 1)) == 0 && (n & 0x55555555) != 0;
}

inline bool isValidType(cufftType_t type) {
    return type == CUFFT_C2C || type == CUFFT_R2C || type == CUFFT_C2R ||
           type == CUFFT_Z2Z || type == CUFFT_D2Z || type == CUFFT_Z2D ||
           type == CUFFT_R16C || type == CUFFT_C16R || type == CUFFT_C16C ||
           type == CUFFT_C16BFC || type == CUFFT_R16BFC || type == CUFFT_C16BFR ||
           type == CUFFT_DCT2 || type == CUFFT_DCT3;
}

inline bool isValidDirection(int direction) {
    return direction == CUFFT_FORWARD || direction == CUFFT_INVERSE;
}

inline size_t complexElementSize(cufftType_t type) {
    switch (type) {
    case CUFFT_Z2Z:
    case CUFFT_D2Z:
    case CUFFT_Z2D:
        return sizeof(std::complex<double>);
    case CUFFT_R16C:
    case CUFFT_C16R:
    case CUFFT_C16C:
    case CUFFT_C16BFC:
    case CUFFT_R16BFC:
    case CUFFT_C16BFR:
        return sizeof(cufftHalfComplex);
    default:
        return sizeof(std::complex<float>);
    }
}

struct CufftPlan {
    int rank = 0;              // 0: made by cufftCreate, no cufftMakePlan* yet
    int nx = 0, ny = 0, nz = 0;  // n[0] (slowest) .. n[rank-1]
    int batch = 1;
    cufftType_t type = CUFFT_C2C;
    // advanced: the layout given by inembed / onembed, strides and distances (a plan made
    // with both embeddings); otherwise cuFFT's basic layout (see cufft_core.cpp).
    bool advanced = false;
    int64_t istride = 1, ostride = 1, idist = 0, odist = 0;
    int64_t inembed[3] = {0, 0, 0};
    int64_t onembed[3] = {0, 0, 0};
    // cufftSetStream: a transform follows the work queued on it, or becomes a node of its capture.
    void *stream = nullptr;
    // cufftXtSetGPUs: the devices a multi-GPU plan spreads its data over (2 or more);
    // empty for a plan on the current device.
    std::vector<int> gpus;
    bool autoAllocate = true;
    std::vector<void *> workAreas;   // cufftSetWorkArea / cufftXtSetWorkArea (not needed)
    size_t workSize = 0;             // reported by cufftGetSize / cufftMakePlan*
    bool minimalWorkArea = false;    // cufftXtSetWorkAreaPolicy(CUFFT_WORKAREA_MINIMAL)
    long long patientJit = 0;        // NVFFT_PLAN_PROPERTY_INT64_PATIENT_JIT (stored)
    long long maxHostThreads = 0;    // NVFFT_PLAN_PROPERTY_INT64_MAX_NUM_HOST_THREADS, 0: any
};

extern std::mutex g_planMutex;
extern std::unordered_map<uint64_t, CufftPlan> g_plans;
extern uint64_t g_nextPlanId;
// A free plan id in [1, INT_MAX] (cufftHandle is an int), 0 when every one is taken;
// call with g_planMutex held.
uint64_t allocPlanId();
namespace vgre_fft {   // the place of a call on its plan's stream (vgre/api/library_call.h)
inline void *streamOf(int plan) {
    std::lock_guard<std::mutex> lk(g_planMutex);
    const auto it = g_plans.find(static_cast<uint64_t>(plan));
    return it == g_plans.end() ? nullptr : it->second.stream;
}
}  // namespace vgre_fft

inline int64_t logicalElementCount(const CufftPlan &p) {
    int64_t total = std::max(1, p.nx);
    if (p.rank >= 2) total *= std::max(1, p.ny);
    if (p.rank >= 3) total *= std::max(1, p.nz);
    return total;
}

inline bool isRealToComplex(cufftType_t t) {
    return t == CUFFT_R2C || t == CUFFT_D2Z || t == CUFFT_R16C || t == CUFFT_R16BFC;
}
inline bool isComplexToReal(cufftType_t t) {
    return t == CUFFT_C2R || t == CUFFT_Z2D || t == CUFFT_C16R || t == CUFFT_C16BFR;
}
inline bool isHalfType(cufftType_t t) {
    return t == CUFFT_R16C || t == CUFFT_C16R || t == CUFFT_C16C ||
           t == CUFFT_R16BFC || t == CUFFT_C16BFR || t == CUFFT_C16BFC;
}

inline size_t estimateWorkspaceBytesFor(int rank, const int *n, cufftType_t type, int batch) {
    if (!n || rank < 1 || rank > 3 || !isValidType(type) || batch <= 0) return 0;
    int64_t logical = 1;
    bool anyBluestein = false;
    for (int i = 0; i < rank; ++i) {
        if (n[i] <= 0) return 0;
        logical *= n[i];
        anyBluestein = anyBluestein || !isPow2(n[i]);
    }
    size_t elem = complexElementSize(type);
    size_t workspace = 0;
    if (rank == 1) {
        if (anyBluestein) {
            int m = nextPow2(2 * n[0] - 1);
            workspace = (static_cast<size_t>(n[0]) + 2u * static_cast<size_t>(m)) * elem;
        }
    } else if (rank == 2) {
        workspace = static_cast<size_t>(logical) * elem;
        workspace += static_cast<size_t>(std::max(n[0], n[1])) * elem * 2u;
    } else {
        workspace = static_cast<size_t>(logical) * elem * 2u;
        workspace += static_cast<size_t>(std::max({n[0], n[1], n[2]})) * elem * 2u;
    }
    return workspace * static_cast<size_t>(batch);
}

bool lookupPlan(cufftHandle plan, CufftPlan &out);

// The transform of a made plan on single-device data (cufft_core.cpp).
cufftResult_t runPlan(const CufftPlan &p, const void *in, void *out, int direction);
// The transform of a plan on cufftXtMalloc descriptors (cufft_xt.cpp).
cufftResult_t runDescriptors(const CufftPlan &p, cudaLibXtDesc *in, cudaLibXtDesc *out, int direction);

} // namespace vgre_cufft

// GPU-resident memory (vgre/core/device_residency.h) at a cufftXt call: a cudaLibXtDesc
// names device allocations (cufftXtMalloc makes them with cudaMalloc), so the call names
// each descriptor as vgre_xt::desc(d), which syncs the allocations it holds; they may be
// read and written.
#include "vgre/core/device_residency.h"
#include <initializer_list>
namespace vgre_xt {
struct DescOperand { const cudaLibXtDesc* d; };
inline DescOperand desc(const cudaLibXtDesc* d) { return {d}; }
inline void hostOperand(const DescOperand& o) {
    if (!o.d || !o.d->descriptor) return;
    const cudaXtDesc* x = o.d->descriptor;
    const int n = x->nGPUs < 0 ? 0 : (x->nGPUs > MAX_CUDA_DESCRIPTOR_GPUS ? MAX_CUDA_DESCRIPTOR_GPUS : x->nGPUs);
    for (int i = 0; i < n; ++i) ::vgre::core::residency::hostPointer(static_cast<char*>(x->data[i]));
}
// cufftXtMemcpy's pointers: a descriptor or plain memory depending on the copy kind.
struct CopyOperand { const void* p; cufftXtCopyType_t type; bool dst; };
inline CopyOperand copyDst(cufftXtCopyType_t type, const void* p) { return {p, type, true}; }
inline CopyOperand copySrc(cufftXtCopyType_t type, const void* p) { return {p, type, false}; }
inline void hostOperand(const CopyOperand& o) {
    const bool known = o.type == CUFFT_COPY_HOST_TO_DEVICE || o.type == CUFFT_COPY_DEVICE_TO_HOST ||
                       o.type == CUFFT_COPY_DEVICE_TO_DEVICE;
    if (!known || !o.p) return;   // rejected before any memory is touched
    const bool descriptor = o.type == CUFFT_COPY_DEVICE_TO_DEVICE ||
                            (o.dst ? o.type == CUFFT_COPY_HOST_TO_DEVICE : o.type == CUFFT_COPY_DEVICE_TO_HOST);
    if (descriptor)
        hostOperand(desc(static_cast<const cudaLibXtDesc*>(o.p)));
    else if (o.dst)
        ::vgre::core::residency::hostPointer(static_cast<char*>(const_cast<void*>(o.p)));
    else
        ::vgre::core::residency::hostPointer(static_cast<const char*>(o.p));
}
template <typename T>
inline void hostOperand(T* p) { ::vgre::core::residency::hostPointer(p); }
template <typename... A>
inline void hostOperands(const A&... a) {
    if (!::vgre::core::residency::anyInstalled()) return;
    (void)std::initializer_list<int>{(hostOperand(a), 0)...};
}
}  // namespace vgre_xt
#define VGRE_XT_OPERANDS(...) ::vgre_xt::hostOperands(__VA_ARGS__)
