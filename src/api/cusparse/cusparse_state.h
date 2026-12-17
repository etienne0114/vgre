// Internal shared state for cuSPARSE shim — included by all cusparse_*.cpp files.
// Never include from public headers.
#pragma once

#include "vgre/api/cusparse_shim.h"
#include "vgre/common/openmp_helper.h"
#include "vgre/compiler/cpu_cuda_fp16.h"
#include "vgre/core/device_residency.h"

#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace vgre_sp {

// ── Descriptor structs ────────────────────────────────────────────────────────

struct CsrMat {
    int64_t rows = 0, cols = 0, nnz = 0;
    void *rowOffsets = nullptr;
    void *colInd = nullptr;
    void *values = nullptr;
    cusparseIndexType_t rowOffsetType = CUSPARSE_INDEX_32I;
    cusparseIndexType_t colIndType    = CUSPARSE_INDEX_32I;
    cusparseIndexBase_t idxBase       = CUSPARSE_INDEX_BASE_ZERO;
    cudaDataType_t      valueType     = CUDA_R_32F;
    cusparseFillMode_t  fillMode      = CUSPARSE_FILL_MODE_LOWER;
    cusparseDiagType_t  diagType      = CUSPARSE_DIAG_TYPE_NON_UNIT;
    bool isCSC = false;
    std::vector<int64_t> d2sRowCounts;
    // Owned backing storage for converted matrices (e.g. COO→CSR reorder). Keeps
    // the arrays alive for the descriptor's lifetime; null for pure views. Held
    // as shared_ptr<void> so any element type can be retained type-erased.
    std::shared_ptr<void> ownedRowOffsets;
    std::shared_ptr<void> ownedColInd;
    std::shared_ptr<void> ownedValues;
};

struct DnVec {
    int64_t size = 0;
    void *values = nullptr;
    cudaDataType_t valueType = CUDA_R_32F;
};

struct DnMat {
    int64_t rows = 0, cols = 0, ld = 0;
    void *values = nullptr;
    cudaDataType_t  valueType = CUDA_R_32F;
    cusparseOrder_t order     = CUSPARSE_ORDER_COL;
};

struct SpSVState { bool analyzed = false; };

// ── ELL (ELLPACK) descriptor ───────────────────────────────────────────────────
// Column indices and values are stored row-major: element [i,k] is at index i*ellWidth+k.
// Padding slots use col_idx = -1 (zero-based) or 0 (one-based); skip them during compute.
struct EllMat {
    int64_t rows = 0, cols = 0, ellWidth = 0;
    void *colInd = nullptr;
    void *values = nullptr;
    cusparseIndexType_t colIndType = CUSPARSE_INDEX_32I;
    cusparseIndexBase_t idxBase    = CUSPARSE_INDEX_BASE_ZERO;
    cudaDataType_t      valueType  = CUDA_R_32F;
};

// ── BSR (Block Sparse Row) descriptor ─────────────────────────────────────────
struct BsrMat {
    int64_t mb = 0, nb = 0, nnzb = 0;  // block-row count, block-col count, non-zero blocks
    int64_t blockDim = 1;                // square block dimension
    void *bsrRowPtr = nullptr;
    void *bsrColInd = nullptr;
    void *values = nullptr;
    cusparseIndexType_t rowPtrType = CUSPARSE_INDEX_32I;
    cusparseIndexType_t colIndType = CUSPARSE_INDEX_32I;
    cusparseIndexBase_t idxBase = CUSPARSE_INDEX_BASE_ZERO;
    cudaDataType_t valueType = CUDA_R_32F;
    cusparseDirection_t dir = CUSPARSE_DIRECTION_ROW;
};

// ── Shared globals (defined in cusparse_core.cpp) ─────────────────────────────
extern std::mutex g_handleMutex;
extern std::unordered_map<uintptr_t, bool>    g_handles;
extern uintptr_t g_nextHandle;

extern std::mutex g_descrMutex;
extern std::unordered_map<uintptr_t, CsrMat>  g_csrMats;
extern std::unordered_map<uintptr_t, EllMat>  g_ellMats;
extern std::unordered_map<uintptr_t, BsrMat>  g_bsrMats;
extern std::unordered_map<uintptr_t, DnVec>   g_dnVecs;
extern std::unordered_map<uintptr_t, DnMat>   g_dnMats;
extern std::unordered_map<uintptr_t, std::vector<int32_t>> g_cooRowOffsets;
extern uintptr_t g_nextDescr;

extern std::unordered_map<uintptr_t, SpSVState> g_spsvDescrs;
extern uintptr_t g_nextSpSV;

struct SpSMState { bool analyzed = false; };
extern std::unordered_map<uintptr_t, SpSMState> g_spsmDescrs;
extern uintptr_t g_nextSpSM;

// ── Shared helpers ────────────────────────────────────────────────────────────
inline uintptr_t allocHandle() {
    std::lock_guard<std::mutex> lk(g_handleMutex);
    return g_nextHandle++;
}
inline void freeHandle(uintptr_t h) {
    std::lock_guard<std::mutex> lk(g_handleMutex);
    g_handles.erase(h);
}
inline int64_t getIdx(const void *arr, cusparseIndexType_t t, int64_t i) {
    if (t == CUSPARSE_INDEX_64I) return static_cast<const int64_t*>(arr)[i];
    return static_cast<const int32_t*>(arr)[i];
}

// ── GPU-resident memory (vgre/core/device_residency.h) ────────────────────────
// A generic-API call's operands: its pointer arguments and the device arrays its
// descriptors refer to. VGRE_SPARSE_OPERANDS(alpha, in(matA), in(vecX), out(vecY), ...)
// syncs exactly those allocations (`in`: read; `out`: may be written, so also read).
// ApiHostAccessHooks checks every named pointer and descriptor parameter is listed.
enum class DescrKind { SpMat, DnVec, DnMat, SpVec };
struct Operand { DescrKind kind; uintptr_t id; bool write; };
inline Operand operand(cusparseSpMatDescr_t d, bool w) { return {DescrKind::SpMat, reinterpret_cast<uintptr_t>(d), w}; }
inline Operand operand(cusparseDnVecDescr_t d, bool w) { return {DescrKind::DnVec, reinterpret_cast<uintptr_t>(d), w}; }
inline Operand operand(cusparseDnMatDescr_t d, bool w) { return {DescrKind::DnMat, reinterpret_cast<uintptr_t>(d), w}; }
inline Operand operand(cusparseSpVecDescr_t d, bool w) { return {DescrKind::SpVec, reinterpret_cast<uintptr_t>(d), w}; }
template <typename D> Operand in(D d) { return operand(d, false); }
template <typename D> Operand out(D d) { return operand(d, true); }

// The device arrays of a sparse vector (defined with its map in cusparse_spvec.cpp).
void spVecArrays(uintptr_t id, std::vector<const void*>& out);

inline void hostOperand(const Operand& o) {
    std::vector<const void*> arrays;
    if (o.kind == DescrKind::SpVec) {
        spVecArrays(o.id, arrays);
    } else {
        std::lock_guard<std::mutex> lk(g_descrMutex);
        if (o.kind == DescrKind::SpMat) {
            if (auto it = g_csrMats.find(o.id); it != g_csrMats.end())
                arrays.insert(arrays.end(), {it->second.rowOffsets, it->second.colInd, it->second.values});
            if (auto it = g_ellMats.find(o.id); it != g_ellMats.end())
                arrays.insert(arrays.end(), {it->second.colInd, it->second.values});
            if (auto it = g_bsrMats.find(o.id); it != g_bsrMats.end())
                arrays.insert(arrays.end(), {it->second.bsrRowPtr, it->second.bsrColInd, it->second.values});
        } else if (o.kind == DescrKind::DnVec) {
            if (auto it = g_dnVecs.find(o.id); it != g_dnVecs.end()) arrays.push_back(it->second.values);
        } else if (auto it = g_dnMats.find(o.id); it != g_dnMats.end()) {
            arrays.push_back(it->second.values);
        }
    }
    for (const void* a : arrays)
        if (a) ::vgre::core::residency::callRange(a, 1, o.write);
}
template <typename T>
inline void hostOperand(T* p) {
    // a descriptor passed bare would be taken for a data pointer: wrap it in in() / out()
    static_assert(!std::is_same<typename std::remove_cv<T>::type, cusparseSpMatDescr>::value &&
                      !std::is_same<typename std::remove_cv<T>::type, cusparseDnVecDescr>::value &&
                      !std::is_same<typename std::remove_cv<T>::type, cusparseDnMatDescr>::value &&
                      !std::is_same<typename std::remove_cv<T>::type, cusparseSpVecDescr>::value,
                  "name a cuSPARSE descriptor as vgre_sp::in(d) or vgre_sp::out(d)");
    ::vgre::core::residency::hostPointer(p);
}
template <typename... A>
inline void hostOperands(const A&... a) {
    if (!::vgre::core::residency::anyInstalled()) return;
    (void)std::initializer_list<int>{(hostOperand(a), 0)...};
}

} // namespace vgre_sp

#define VGRE_SPARSE_OPERANDS(...) ::vgre_sp::hostOperands(__VA_ARGS__)
