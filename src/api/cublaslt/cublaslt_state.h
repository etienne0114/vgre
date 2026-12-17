// Internal shared state for cuBLASLt shim — included by cublaslt_core.cpp and
// cublaslt_matmul.cpp only. Never include from public headers.
#pragma once

#include "vgre/api/cublaslt_shim.h"
#include "vgre/core/device_residency.h"

#include <cstdint>
#include <cstring>
#include <list>
#include <mutex>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace vgre_lt {

// ── Layout descriptor ─────────────────────────────────────────────────────────
struct MatrixLayout {
    cublasLtDatatype_t type = CUDA_R_32F;
    uint64_t rows = 0, cols = 0;
    int64_t ld = 0;
    uint32_t batchCount = 1;
    int64_t batchStride = 0;
    cublasLtOrder_t order = CUBLASLT_ORDER_COL;
};

// ── Matmul descriptor ─────────────────────────────────────────────────────────
struct MatmulDesc {
    cublasComputeType_t   computeType  = CUBLAS_COMPUTE_32F;
    cublasLtDatatype_t    scaleType    = CUDA_R_32F;
    cublasLtEpilogue_t    epilogue     = CUBLASLT_EPILOGUE_DEFAULT;
    cublasLtPointerMode_t pointerMode  = CUBLASLT_POINTER_MODE_HOST;
    int transA = 0;
    int transB = 0;
    const void *biasPtr       = nullptr;
    const void *aScalePtr     = nullptr;
    const void *bScalePtr     = nullptr;
    const void *cScalePtr     = nullptr;
    const void *dScalePtr     = nullptr;
    int        aScaleBlock    = 0;   // FP4 micro-scale block size along K (0 = scalar)
    int        bScaleBlock    = 0;
    void       *amaxDPtr      = nullptr;
    void       *epilogueAuxPtr = nullptr;
    int64_t    epilogueAuxLd  = 0;
    cublasLtDatatype_t biasDataType = CUDA_R_32F;
};

// ── Algorithm result cache ────────────────────────────────────────────────────
static constexpr size_t kAlgoCacheMax = 128;

struct AlgoCacheKey {
    int m, n, k;
    int dtypeA, dtypeB, dtypeC;
    int epilogue, transA, transB;
    bool operator==(const AlgoCacheKey &o) const {
        return m==o.m && n==o.n && k==o.k &&
               dtypeA==o.dtypeA && dtypeB==o.dtypeB && dtypeC==o.dtypeC &&
               epilogue==o.epilogue && transA==o.transA && transB==o.transB;
    }
};
struct AlgoCacheKeyHash {
    size_t operator()(const AlgoCacheKey &k) const {
        size_t h = std::hash<int>{}(k.m);
        auto combine = [&](int v) { h ^= std::hash<int>{}(v) + 0x9e3779b9 + (h << 6) + (h >> 2); };
        combine(k.n); combine(k.k); combine(k.dtypeA); combine(k.dtypeB);
        combine(k.dtypeC); combine(k.epilogue); combine(k.transA); combine(k.transB);
        return h;
    }
};

struct AlgoCache {
    std::list<AlgoCacheKey>                              lruList;
    std::unordered_map<AlgoCacheKey, std::list<AlgoCacheKey>::iterator, AlgoCacheKeyHash> map;
    mutable std::mutex mtx;

    bool get(const AlgoCacheKey &k) const {
        std::lock_guard<std::mutex> lk(mtx);
        return map.count(k) != 0;
    }
    void put(const AlgoCacheKey &k) {
        std::lock_guard<std::mutex> lk(mtx);
        auto it = map.find(k);
        if (it != map.end()) { lruList.splice(lruList.begin(), lruList, it->second); return; }
        if (lruList.size() >= kAlgoCacheMax) {
            map.erase(lruList.back());
            lruList.pop_back();
        }
        lruList.push_front(k);
        map[k] = lruList.begin();
    }
};

struct MatmulPref { size_t maxWorkspaceBytes = 0; };

// ── Shared globals (defined in cublaslt_core.cpp) ─────────────────────────────
extern std::mutex g_ltMutex;
extern std::unordered_map<uintptr_t, bool>           g_handles;
extern uintptr_t                                     g_nextHandle;
extern std::unordered_map<uintptr_t, MatrixLayout>   g_layouts;
extern uintptr_t                                     g_nextLayout;
extern std::unordered_map<uintptr_t, MatmulDesc>     g_matmulDescs;
extern uintptr_t                                     g_nextMatmulDesc;
extern AlgoCache                                     g_algoCache;
extern std::unordered_map<uintptr_t, MatmulPref>     g_prefs;
extern std::mutex                                    g_prefMutex;

// ── Handle helpers ────────────────────────────────────────────────────────────
inline uintptr_t allocHandle() {
    std::lock_guard<std::mutex> lk(g_ltMutex);
    return g_nextHandle++;
}
inline void freeHandle(uintptr_t h) {
    std::lock_guard<std::mutex> lk(g_ltMutex);
    g_handles.erase(h);
}

// ── GPU-resident memory (vgre/core/device_residency.h) ────────────────────────
// cublasLtMatmul's operands: its pointer arguments and the pointers its matmul descriptor
// carries — bias and the A/B/C/D scales are read, the amax and epilogue-aux outputs may be
// written (a backward epilogue reads its aux input: syncing it as written covers that).
// VGRE_LT_OPERANDS(alpha, A, ..., vgre_lt::desc(matmulDesc)) syncs exactly those
// allocations; ApiHostAccessHooks checks every named pointer and the descriptor are listed.
struct DescOperand { uintptr_t id; };
inline DescOperand desc(cublasLtMatmulDesc_t d) { return {reinterpret_cast<uintptr_t>(d)}; }
inline void hostOperand(const DescOperand& o) {
    const void* reads[5] = {};
    const void* writes[2] = {};
    {
        std::lock_guard<std::mutex> lk(g_ltMutex);
        auto it = g_matmulDescs.find(o.id);
        if (it == g_matmulDescs.end()) return;
        const MatmulDesc& d = it->second;
        reads[0] = d.biasPtr; reads[1] = d.aScalePtr; reads[2] = d.bScalePtr;
        reads[3] = d.cScalePtr; reads[4] = d.dScalePtr;
        writes[0] = d.amaxDPtr; writes[1] = d.epilogueAuxPtr;
    }
    for (const void* p : reads) if (p) ::vgre::core::residency::callRange(p, 1, false);
    for (const void* p : writes) if (p) ::vgre::core::residency::callRange(p, 1, true);
}
template <typename T>
inline void hostOperand(T* p) {
    static_assert(!std::is_same<typename std::remove_cv<T>::type,
                                typename std::remove_pointer<cublasLtMatmulDesc_t>::type>::value,
                  "name a matmul descriptor as vgre_lt::desc(d)");
    ::vgre::core::residency::hostPointer(p);
}
template <typename... A>
inline void hostOperands(const A&... a) {
    if (!::vgre::core::residency::anyInstalled()) return;
    (void)std::initializer_list<int>{(hostOperand(a), 0)...};
}

} // namespace vgre_lt

#define VGRE_LT_OPERANDS(...) ::vgre_lt::hostOperands(__VA_ARGS__)
