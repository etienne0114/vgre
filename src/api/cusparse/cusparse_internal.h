// cuSPARSE's state on NVIDIA's ABI: the handle, the legacy matrix descriptor and info objects,
// the generic API's descriptors (real structs: a descriptor is a pointer to one), and what every
// source shares — element loads and stores for every cudaDataType through complex<double>,
// index arrays of either width, the entries of a sparse matrix in each format, the residency
// operands. Never included from a public header.
#pragma once

#include "vgre/api/library_call.h"
#include "vgre/api/cusparse_shim.h"
#include "vgre/core/device_residency.h"
#include "vgre/xla/half.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <memory>
#include <type_traits>
#include <vector>

// ── handle and legacy objects ───────────────────────────────────────────────
struct cusparseContext {
    cudaStream_t stream = nullptr;
    cusparsePointerMode_t pointerMode = CUSPARSE_POINTER_MODE_HOST;
};
struct cusparseMatDescr {
    cusparseMatrixType_t type = CUSPARSE_MATRIX_TYPE_GENERAL;
    cusparseFillMode_t fill = CUSPARSE_FILL_MODE_LOWER;
    cusparseDiagType_t diag = CUSPARSE_DIAG_TYPE_NON_UNIT;
    cusparseIndexBase_t base = CUSPARSE_INDEX_BASE_ZERO;
};

// ── generic API descriptors ─────────────────────────────────────────────────
struct cusparseDnVecDescr {
    int64_t size = 0;
    void* values = nullptr;
    cudaDataType type = CUDA_R_32F;
};
struct cusparseSpVecDescr {
    int64_t size = 0, nnz = 0;
    void* indices = nullptr;
    void* values = nullptr;
    cusparseIndexType_t idxType = CUSPARSE_INDEX_32I;
    cusparseIndexBase_t base = CUSPARSE_INDEX_BASE_ZERO;
    cudaDataType type = CUDA_R_32F;
};
struct cusparseDnMatDescr {
    int64_t rows = 0, cols = 0, ld = 0;
    void* values = nullptr;
    cudaDataType type = CUDA_R_32F;
    cusparseOrder_t order = CUSPARSE_ORDER_COL;
    int batchCount = 1;
    int64_t batchStride = 0;
};
// One struct for every sparse format. `offsets` / `indices` / `values` are the format's three
// arrays: CSR row offsets / column indices; CSC column offsets / row indices; COO row / column
// indices; BSR block-row offsets / block-column indices; Sliced-ELL slice offsets / column
// indices; Blocked-ELL (no offsets) block-column indices. rows / cols are in elements.
struct cusparseSpMatDescr {
    cusparseFormat_t format = CUSPARSE_FORMAT_CSR;
    int64_t rows = 0, cols = 0, nnz = 0;   // nnz: stored entries (BSR: blocks)
    void* offsets = nullptr;
    void* indices = nullptr;
    void* values = nullptr;
    cusparseIndexType_t offType = CUSPARSE_INDEX_32I, idxType = CUSPARSE_INDEX_32I;
    cusparseIndexBase_t base = CUSPARSE_INDEX_BASE_ZERO;
    cudaDataType type = CUDA_R_32F;
    int64_t rowBlock = 1, colBlock = 1;        // BSR
    cusparseOrder_t blockOrder = CUSPARSE_ORDER_ROW;
    int64_t ellBlock = 0, ellCols = 0;         // Blocked-ELL
    int64_t sliceSize = 0, sellValuesSize = 0; // Sliced-ELL
    int batchCount = 1;
    int64_t offStride = 0, idxStride = 0, valStride = 0;   // element strides between batches
    cusparseFillMode_t fill = CUSPARSE_FILL_MODE_LOWER;
    cusparseDiagType_t diag = CUSPARSE_DIAG_TYPE_NON_UNIT;
    bool isConst = false;
};

namespace vgre_sps {
using cd = std::complex<double>;
using St = cusparseStatus_t;
constexpr St kOk = CUSPARSE_STATUS_SUCCESS, kBad = CUSPARSE_STATUS_INVALID_VALUE, kNo = CUSPARSE_STATUS_NOT_SUPPORTED,
             kNoInit = CUSPARSE_STATUS_NOT_INITIALIZED;

// ── element types ───────────────────────────────────────────────────────────
inline bool isComplex(int t) { return t == CUDA_C_32F || t == CUDA_C_64F || t == CUDA_C_16F || t == CUDA_C_16BF || t == CUDA_C_8I || t == CUDA_C_32I; }
inline size_t realSize(int t) {
    switch (t) {
    case CUDA_R_64F: case CUDA_C_64F: return 8;
    case CUDA_R_32F: case CUDA_C_32F: case CUDA_R_32I: case CUDA_C_32I: case CUDA_R_32U: return 4;
    case CUDA_R_16F: case CUDA_C_16F: case CUDA_R_16BF: case CUDA_C_16BF: return 2;
    case CUDA_R_8I: case CUDA_C_8I: case CUDA_R_8U: return 1;
    default: return 0;
    }
}
inline size_t elemSize(int t) { return realSize(t) * (isComplex(t) ? 2 : 1); }
inline double ldReal(int t, const void* p, int64_t i) {
    switch (t) {
    case CUDA_R_32F: case CUDA_C_32F: return static_cast<const float*>(p)[i];
    case CUDA_R_64F: case CUDA_C_64F: return static_cast<const double*>(p)[i];
    case CUDA_R_16F: case CUDA_C_16F: return vgre::xla::f16_to_f32(static_cast<const uint16_t*>(p)[i]);
    case CUDA_R_16BF: case CUDA_C_16BF: return vgre::xla::bf16_to_f32(static_cast<const uint16_t*>(p)[i]);
    case CUDA_R_8I: case CUDA_C_8I: return static_cast<const int8_t*>(p)[i];
    case CUDA_R_8U: return static_cast<const uint8_t*>(p)[i];
    case CUDA_R_32I: case CUDA_C_32I: return static_cast<const int32_t*>(p)[i];
    case CUDA_R_32U: return static_cast<const uint32_t*>(p)[i];
    default: return 0;
    }
}
template <class V> inline V satInt(double v, double lo, double hi) {
    if (!(v == v)) return 0;
    return static_cast<V>(std::nearbyint(std::min(hi, std::max(lo, v))));
}
inline void stReal(int t, void* p, int64_t i, double v) {
    switch (t) {
    case CUDA_R_32F: case CUDA_C_32F: static_cast<float*>(p)[i] = static_cast<float>(v); break;
    case CUDA_R_64F: case CUDA_C_64F: static_cast<double*>(p)[i] = v; break;
    case CUDA_R_16F: case CUDA_C_16F: static_cast<uint16_t*>(p)[i] = vgre::xla::f32_to_f16(static_cast<float>(v)); break;
    case CUDA_R_16BF: case CUDA_C_16BF: static_cast<uint16_t*>(p)[i] = vgre::xla::f32_to_bf16(static_cast<float>(v)); break;
    case CUDA_R_8I: case CUDA_C_8I: static_cast<int8_t*>(p)[i] = satInt<int8_t>(v, -128, 127); break;
    case CUDA_R_8U: static_cast<uint8_t*>(p)[i] = satInt<uint8_t>(v, 0, 255); break;
    case CUDA_R_32I: case CUDA_C_32I: static_cast<int32_t*>(p)[i] = satInt<int32_t>(v, INT32_MIN, INT32_MAX); break;
    case CUDA_R_32U: static_cast<uint32_t*>(p)[i] = satInt<uint32_t>(v, 0, 4294967295.0); break;
    default: break;
    }
}
// element i (a complex element is two reals)
inline cd ld(int t, const void* p, int64_t i) {
    return isComplex(t) ? cd(ldReal(t, p, 2 * i), ldReal(t, p, 2 * i + 1)) : cd(ldReal(t, p, i), 0);
}
inline void st(int t, void* p, int64_t i, cd v) {
    if (isComplex(t)) {
        stReal(t, p, 2 * i, v.real());
        stReal(t, p, 2 * i + 1, v.imag());
    } else {
        stReal(t, p, i, v.real());
    }
}
// a value computed in `compute` precision: rounded to it (float for 32F, half for 16F, ...)
inline cd roundTo(int compute, cd v) {
    unsigned char b[16];
    st(compute, b, 0, v);
    return ld(compute, b, 0);
}
inline void copyElem(int t, const void* src, int64_t i, void* dst, int64_t j) {
    const size_t s = elemSize(t);
    std::memcpy(static_cast<unsigned char*>(dst) + j * s, static_cast<const unsigned char*>(src) + i * s, s);
}
inline bool knownValueType(int t) {
    switch (t) {
    case CUDA_R_32F: case CUDA_R_64F: case CUDA_C_32F: case CUDA_C_64F: case CUDA_R_16F: case CUDA_C_16F:
    case CUDA_R_16BF: case CUDA_C_16BF: case CUDA_R_8I: case CUDA_R_32I: case CUDA_R_8U: case CUDA_R_32U:
    case CUDA_C_8I: case CUDA_C_32I:
        return true;
    default: return false;
    }
}
inline bool uniformType(int t) { return t == CUDA_R_32F || t == CUDA_R_64F || t == CUDA_C_32F || t == CUDA_C_64F; }
// a scalar argument of type `t` (host or device memory: both readable here)
inline cd scalar(int t, const void* p) { return p ? ld(t, p, 0) : cd(0); }
inline cd opv(cusparseOperation_t op, cd v) { return op == CUSPARSE_OPERATION_CONJUGATE_TRANSPOSE ? std::conj(v) : v; }

// ── index arrays ────────────────────────────────────────────────────────────
struct Idx {
    const void* p = nullptr;
    bool wide = false;
    int64_t base = 0;
    int64_t operator[](int64_t i) const {
        return (wide ? static_cast<const int64_t*>(p)[i] : static_cast<const int32_t*>(p)[i]) - base;
    }
};
inline void setIdx(void* p, bool wide, int64_t i, int64_t v) {
    if (wide) static_cast<int64_t*>(p)[i] = v;
    else static_cast<int32_t*>(p)[i] = static_cast<int32_t>(v);
}
inline bool validIndexType(cusparseIndexType_t t) { return t == CUSPARSE_INDEX_32I || t == CUSPARSE_INDEX_64I; }
inline bool validBase(cusparseIndexBase_t b) { return b == CUSPARSE_INDEX_BASE_ZERO || b == CUSPARSE_INDEX_BASE_ONE; }
inline bool validOp(cusparseOperation_t o) {
    return o == CUSPARSE_OPERATION_NON_TRANSPOSE || o == CUSPARSE_OPERATION_TRANSPOSE || o == CUSPARSE_OPERATION_CONJUGATE_TRANSPOSE;
}
inline size_t idxBytes(cusparseIndexType_t t) { return t == CUSPARSE_INDEX_64I ? 8 : 4; }

// ── a sparse matrix's entries ───────────────────────────────────────────────
// batch b's arrays
struct Arrays {
    Idx off, idx;
    const void* val;
};
inline Arrays arraysOf(const cusparseSpMatDescr& A, int b) {
    Arrays r;
    const int64_t base = A.base == CUSPARSE_INDEX_BASE_ONE ? 1 : 0;
    r.off.p = A.offsets ? static_cast<const unsigned char*>(A.offsets) + b * A.offStride * idxBytes(A.offType) : nullptr;
    r.off.wide = A.offType == CUSPARSE_INDEX_64I;
    r.idx.p = A.indices ? static_cast<const unsigned char*>(A.indices) + b * A.idxStride * idxBytes(A.idxType) : nullptr;
    r.idx.wide = A.idxType == CUSPARSE_INDEX_64I;
    r.val = A.values ? static_cast<const unsigned char*>(A.values) + b * A.valStride * elemSize(A.type) : nullptr;
    // offsets are positions, not indices: only the COO row array carries the index base, and
    // the CSR / CSC / BSR / SELL offsets are base-shifted by it
    r.off.base = base;
    r.idx.base = base;
    return r;
}
// f(row, col, k): every stored entry of batch b, k its position in the values array
template <class F> void forEachEntry(const cusparseSpMatDescr& A, int b, F&& f) {
    const Arrays a = arraysOf(A, b);
    switch (A.format) {
    case CUSPARSE_FORMAT_CSR:
        for (int64_t i = 0; i < A.rows; ++i)
            for (int64_t k = a.off[i]; k < a.off[i + 1]; ++k) f(i, a.idx[k], k);
        break;
    case CUSPARSE_FORMAT_CSC:
        for (int64_t j = 0; j < A.cols; ++j)
            for (int64_t k = a.off[j]; k < a.off[j + 1]; ++k) f(a.idx[k], j, k);
        break;
    case CUSPARSE_FORMAT_COO:
        for (int64_t k = 0; k < A.nnz; ++k) f(a.off[k], a.idx[k], k);
        break;
    case CUSPARSE_FORMAT_BSR: {
        const int64_t rb = A.rowBlock, cb = A.colBlock, mb = A.rows / rb;
        for (int64_t I = 0; I < mb; ++I)
            for (int64_t K = a.off[I]; K < a.off[I + 1]; ++K) {
                const int64_t J = a.idx[K];
                for (int64_t r = 0; r < rb; ++r)
                    for (int64_t c = 0; c < cb; ++c)
                        f(I * rb + r, J * cb + c, K * rb * cb + (A.blockOrder == CUSPARSE_ORDER_ROW ? r * cb + c : c * rb + r));
            }
        break;
    }
    case CUSPARSE_FORMAT_SLICED_ELLPACK: {
        const int64_t S = A.sliceSize, ns = (A.rows + S - 1) / S;
        Idx col = a.idx;
        col.base = 0;   // -1 marks padding before the base is removed
        const int64_t base = A.base == CUSPARSE_INDEX_BASE_ONE ? 1 : 0;
        for (int64_t s = 0; s < ns; ++s) {
            const int64_t o = a.off[s], width = (a.off[s + 1] - o) / S;
            for (int64_t w = 0; w < width; ++w)
                for (int64_t r = 0; r < S; ++r) {
                    const int64_t k = o + w * S + r, j = col[k];
                    if (j < 0 || s * S + r >= A.rows) continue;
                    f(s * S + r, j - base, k);
                }
        }
        break;
    }
    case CUSPARSE_FORMAT_BLOCKED_ELL: {
        const int64_t bs = A.ellBlock, nslots = A.ellCols / bs, mb = A.rows / bs;
        Idx col = a.idx;
        col.base = 0;
        const int64_t base = A.base == CUSPARSE_INDEX_BASE_ONE ? 1 : 0;
        for (int64_t I = 0; I < mb; ++I)
            for (int64_t s = 0; s < nslots; ++s) {
                const int64_t J = col[I * nslots + s];
                if (J < 0 || J - base < 0) continue;
                for (int64_t r = 0; r < bs; ++r)
                    for (int64_t c = 0; c < bs; ++c) f(I * bs + r, (J - base) * bs + c, (I * bs + r) * A.ellCols + s * bs + c);
            }
        break;
    }
    default: break;
    }
}
// the stored entries' count (BSR: elements of the blocks)
inline int64_t storedCount(const cusparseSpMatDescr& A) {
    switch (A.format) {
    case CUSPARSE_FORMAT_BSR: return A.nnz * A.rowBlock * A.colBlock;
    case CUSPARSE_FORMAT_BLOCKED_ELL: return A.rows * A.ellCols;
    case CUSPARSE_FORMAT_SLICED_ELLPACK: return A.sellValuesSize;
    default: return A.nnz;
    }
}

// ── dense matrices ──────────────────────────────────────────────────────────
// element (i, j) of batch b
inline int64_t dnAt(const cusparseDnMatDescr& M, int64_t i, int64_t j, int b) {
    return b * M.batchStride + (M.order == CUSPARSE_ORDER_COL ? j * M.ld + i : i * M.ld + j);
}
inline bool validDnMat(const cusparseDnMatDescr* M) {
    if (!M) return false;
    return M->order == CUSPARSE_ORDER_COL ? M->ld >= std::max<int64_t>(1, M->rows) : M->ld >= std::max<int64_t>(1, M->cols);
}

// ── residency: the device arrays a descriptor refers to ─────────────────────
struct Operand {
    int kind;   // 0 SpMat, 1 DnVec, 2 DnMat, 3 SpVec
    const void* d;
    bool write;
};
inline Operand operand(const cusparseSpMatDescr* d, bool w) { return {0, d, w}; }
inline Operand operand(const cusparseDnVecDescr* d, bool w) { return {1, d, w}; }
inline Operand operand(const cusparseDnMatDescr* d, bool w) { return {2, d, w}; }
inline Operand operand(const cusparseSpVecDescr* d, bool w) { return {3, d, w}; }
template <typename D> Operand in(D d) { return operand(d, false); }
template <typename D> Operand out(D d) { return operand(d, true); }
inline void hostOperand(const Operand& o) {
    using ::vgre::core::residency::callRange;
    if (!o.d) return;
    switch (o.kind) {
    case 0: {
        auto* m = static_cast<const cusparseSpMatDescr*>(o.d);
        if (m->offsets) callRange(m->offsets, 1, o.write);
        if (m->indices) callRange(m->indices, 1, o.write);
        if (m->values) callRange(m->values, 1, o.write);
        break;
    }
    case 1: if (auto* v = static_cast<const cusparseDnVecDescr*>(o.d); v->values) callRange(v->values, 1, o.write); break;
    case 2: if (auto* m = static_cast<const cusparseDnMatDescr*>(o.d); m->values) callRange(m->values, 1, o.write); break;
    default: {
        auto* v = static_cast<const cusparseSpVecDescr*>(o.d);
        if (v->indices) callRange(v->indices, 1, o.write);
        if (v->values) callRange(v->values, 1, o.write);
    }
    }
}
template <typename T> inline void hostOperand(T* p) {
    static_assert(!std::is_same<typename std::remove_cv<T>::type, cusparseSpMatDescr>::value &&
                      !std::is_same<typename std::remove_cv<T>::type, cusparseDnVecDescr>::value &&
                      !std::is_same<typename std::remove_cv<T>::type, cusparseDnMatDescr>::value &&
                      !std::is_same<typename std::remove_cv<T>::type, cusparseSpVecDescr>::value,
                  "name a cuSPARSE descriptor as vgre_sp::in(d) or vgre_sp::out(d)");
    ::vgre::core::residency::hostPointer(p);
}
template <typename... A> inline void hostOperands(const A&... a) {
    if (!::vgre::core::residency::anyInstalled()) return;
    (void)std::initializer_list<int>{(hostOperand(a), 0)...};
}
}  // namespace vgre_sps

namespace vgre_sp {   // the operand macro's wrappers (tests/unit/test_api_host_access_hooks.cpp)
using vgre_sps::in;
using vgre_sps::out;
}  // namespace vgre_sp

#define VGRE_SPARSE_OPERANDS(...) ::vgre_sps::hostOperands(__VA_ARGS__)

// ── the place of a call on its handle's stream (vgre/api/library_call.h) ─────
VGRE_COPIED_ARGUMENT(cusparseContext);
VGRE_COPIED_ARGUMENT(cusparseMatDescr);
VGRE_COPIED_ARGUMENT(cusparseDnVecDescr);
VGRE_COPIED_ARGUMENT(cusparseSpVecDescr);
VGRE_COPIED_ARGUMENT(cusparseDnMatDescr);
VGRE_COPIED_ARGUMENT(cusparseSpMatDescr);
VGRE_SHARED_ARGUMENT(cusparseSpSVDescr);   // what an analysis leaves for the solves
VGRE_SHARED_ARGUMENT(cusparseSpSMDescr);
VGRE_SHARED_ARGUMENT(bsrsv2Info);
VGRE_SHARED_ARGUMENT(bsrsm2Info);
VGRE_SHARED_ARGUMENT(csric02Info);
VGRE_SHARED_ARGUMENT(bsric02Info);
VGRE_SHARED_ARGUMENT(csrilu02Info);
VGRE_SHARED_ARGUMENT(bsrilu02Info);
VGRE_SHARED_ARGUMENT(csru2csrInfo);
VGRE_SHARED_ARGUMENT(cusparseColorInfo);
VGRE_SHARED_ARGUMENT(pruneInfo);
namespace vgre_sps {
inline size_t valueBytes(int type) { return type == CUDA_C_64F ? 16 : type == CUDA_R_64F || type == CUDA_C_32F ? 8 : type == CUDA_R_16F || type == CUDA_R_16BF ? 2 : 4; }
}  // namespace vgre_sps
#define VGRE_SPARSE_CALL(function, handle, ...)                                                           \
    VGRE_LIBRARY_CALL(handle ? handle->stream : nullptr, CUSPARSE_STATUS_INTERNAL_ERROR, function, handle, __VA_ARGS__)
