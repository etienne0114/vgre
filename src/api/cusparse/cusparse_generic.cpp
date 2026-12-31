// cuSPARSE's generic API on NVIDIA's signatures and definitions: Axpby, Gather, Scatter, Rot,
// SpVV, SpMV, SpSV, SpMM, SpSM, SDDMM, SpGEMM (and SpGEMMreuse), SparseToDense,
// DenseToSparse and Csr2cscEx2, for every documented format, index width, operation, batch mode
// and data-type combination; combinations the documentation does not list are
// CUSPARSE_STATUS_NOT_SUPPORTED. SpMMOp compiles the caller's device functions from NVVM
// LTO-IR, which VGRE cannot read: CUSPARSE_STATUS_NOT_SUPPORTED.
//
// Each operation visits the stored entries (cusparse_internal.h, forEachEntry) and accumulates
// op(A) times the dense operand in the compute type; the result is scaled and written once, so
// beta == 0 never reads the output (NaN there does not propagate). Uniform float / double /
// complex calls run on their own type; the others load and store through complex<double> and
// round each product's sum to the compute type.

#include "cusparse_internal.h"
#include "cusparse_log.h"

#include <map>
#include <new>
#include <set>

using namespace vgre_sps;

// ── opaque algorithm descriptors ────────────────────────────────────────────
// a triangular solve's analysis: op(A)'s triangle as CSR rows (positions into A's values kept
// for cusparseSpSV_updateMatrix / cusparseSpSM_updateMatrix)
struct TriSolve {
    bool analyzed = false;
    int64_t n = 0;
    bool forward = true;   // solve rows 0..n-1 (op(A) lower) or n-1..0
    bool unit = false;
    cudaDataType type = CUDA_R_32F;
    int64_t nnzA = 0;
    std::vector<int64_t> rp;            // n + 1
    std::vector<int64_t> ci, pos;       // strictly off-diagonal entries of op(A)'s triangle
    std::vector<cd> v;
    std::vector<int64_t> diagPos;       // per row: positions of A's diagonal entries
    std::vector<std::vector<int64_t>> diagAll;
    std::vector<cd> diag;
    bool conj = false;
};
struct cusparseSpSVDescr { TriSolve t; };
struct cusparseSpSMDescr { TriSolve t; };
struct cusparseSpGEMMDescr {
    int stage = 0;   // 1 work estimated, 2 computed (or reuse: 2 nnz known, 3 structure copied)
    bool reuse = false;
    int64_t numProducts = 0;
    int64_t m = 0, n = 0;
    std::vector<int64_t> rp, ci;   // C's pattern, columns sorted per row
    std::vector<cd> val;           // alpha * op(A) op(B) on that pattern (non-reuse)
    size_t need2 = 0;
};
struct cusparseSpMMOpPlan { int unused = 0; };

namespace {
// ── data-type combinations from the documentation ───────────────────────────
struct Combo { int a, b, c, compute; };
bool listed(const std::initializer_list<Combo>& l, int a, int b, int c, int compute) {
    for (const Combo& x : l)
        if (x.a == a && x.b == b && x.c == c && x.compute == compute) return true;
    return false;
}
bool uniform4(int a, int b, int c, int compute) { return a == b && b == c && c == compute && uniformType(a); }
// SpMV: A, X, Y, compute
bool spmvTypes(int a, int x, int y, int c, cusparseFormat_t f) {
    if (uniform4(a, x, y, c)) return true;
    if (listed({{CUDA_R_8I, CUDA_R_8I, CUDA_R_32I, CUDA_R_32I}, {CUDA_R_8I, CUDA_R_8I, CUDA_R_32F, CUDA_R_32F},
                {CUDA_R_16F, CUDA_R_16F, CUDA_R_32F, CUDA_R_32F}, {CUDA_R_16BF, CUDA_R_16BF, CUDA_R_32F, CUDA_R_32F},
                {CUDA_R_16F, CUDA_R_16F, CUDA_R_16F, CUDA_R_32F}, {CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_32F},
                {CUDA_C_16F, CUDA_C_16F, CUDA_C_16F, CUDA_C_32F}, {CUDA_C_16BF, CUDA_C_16BF, CUDA_C_16BF, CUDA_C_32F},
                {CUDA_R_32F, CUDA_R_64F, CUDA_R_64F, CUDA_R_64F}, {CUDA_R_32F, CUDA_C_32F, CUDA_C_32F, CUDA_C_32F},
                {CUDA_R_64F, CUDA_C_64F, CUDA_C_64F, CUDA_C_64F}},
               a, x, y, c))
        return true;
    // half / bfloat16 A with single-precision vectors: CSR and CSC only
    return (a == CUDA_R_16F || a == CUDA_R_16BF) && x == CUDA_R_32F && y == CUDA_R_32F && c == CUDA_R_32F &&
           (f == CUSPARSE_FORMAT_CSR || f == CUSPARSE_FORMAT_CSC);
}
// SpMM (COO / CSR / CSC / BSR): A = B, C, compute
bool spmmTypes(int a, int b, int c, int compute) {
    if (a != b) return false;
    if (uniform4(a, b, c, compute)) return true;
    return listed({{CUDA_R_8I, CUDA_R_8I, CUDA_R_32I, CUDA_R_32I}, {CUDA_R_8I, CUDA_R_8I, CUDA_R_32F, CUDA_R_32F},
                   {CUDA_R_16F, CUDA_R_16F, CUDA_R_32F, CUDA_R_32F}, {CUDA_R_16BF, CUDA_R_16BF, CUDA_R_32F, CUDA_R_32F},
                   {CUDA_R_16F, CUDA_R_16F, CUDA_R_16F, CUDA_R_32F}, {CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_32F},
                   {CUDA_C_16F, CUDA_C_16F, CUDA_C_16F, CUDA_C_32F}, {CUDA_C_16BF, CUDA_C_16BF, CUDA_C_16BF, CUDA_C_32F}},
                  a, b, c, compute);
}
// SpMM with Blocked-ELL
bool bellTypes(int a, int b, int c, int compute) {
    if (a != b) return false;
    return listed({{CUDA_R_16F, CUDA_R_16F, CUDA_R_16F, CUDA_R_16F}, {CUDA_R_16F, CUDA_R_16F, CUDA_R_16F, CUDA_R_32F},
                   {CUDA_R_16F, CUDA_R_16F, CUDA_R_32F, CUDA_R_32F}, {CUDA_R_8I, CUDA_R_8I, CUDA_R_32I, CUDA_R_32I},
                   {CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_32F}, {CUDA_R_16BF, CUDA_R_16BF, CUDA_R_32F, CUDA_R_32F},
                   {CUDA_R_32F, CUDA_R_32F, CUDA_R_32F, CUDA_R_32F}, {CUDA_R_64F, CUDA_R_64F, CUDA_R_64F, CUDA_R_64F}},
                  a, b, c, compute);
}
// SpVV: X = Y, compute (= result)
bool spvvTypes(int x, int y, int c) {
    if (x != y) return false;
    if (uniformType(x) && c == x) return true;
    return listed({{CUDA_R_8I, CUDA_R_8I, CUDA_R_32I, 0}, {CUDA_R_8I, CUDA_R_8I, CUDA_R_32F, 0}, {CUDA_R_16F, CUDA_R_16F, CUDA_R_32F, 0},
                   {CUDA_R_16BF, CUDA_R_16BF, CUDA_R_32F, 0}, {CUDA_C_16F, CUDA_C_16F, CUDA_C_32F, 0},
                   {CUDA_C_16BF, CUDA_C_16BF, CUDA_C_32F, 0}},
                  x, y, c, 0);
}
// Axpby / Rot: the scalars' type for a vector type, or -1
int axpbyScalarType(int t) {
    if (uniformType(t)) return t;
    if (t == CUDA_R_16F || t == CUDA_R_16BF) return CUDA_R_32F;
    if (t == CUDA_C_16F || t == CUDA_C_16BF) return CUDA_C_32F;
    return -1;
}
bool gatherType(int t, bool scatter) {
    return uniformType(t) || t == CUDA_R_16F || t == CUDA_R_16BF || t == CUDA_C_16F || t == CUDA_C_16BF || (scatter && t == CUDA_R_8I);
}
bool convertType(int t) { return gatherType(t, true); }
bool sddmmTypes(int a, int b, int c, int compute, cusparseFormat_t f) {
    if (a != b) return false;
    if (uniform4(a, b, c, compute)) return true;
    if (listed({{CUDA_R_16F, CUDA_R_16F, CUDA_R_32F, CUDA_R_32F}, {CUDA_R_16F, CUDA_R_16F, CUDA_R_16F, CUDA_R_32F}}, a, b, c, compute))
        return true;
    return f == CUSPARSE_FORMAT_BSR &&
           listed({{CUDA_R_16BF, CUDA_R_16BF, CUDA_R_32F, CUDA_R_32F}, {CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_32F}}, a, b, c, compute);
}
bool spgemmTypes(int a, int b, int c, int compute) {
    return a == b && b == c && c == compute &&
           (uniformType(a) || a == CUDA_R_16F || a == CUDA_R_16BF || a == CUDA_C_16F || a == CUDA_C_16BF);
}
bool spgemmReuseTypes(int a, int b, int c, int compute) {
    if (a == b && b == c && c == compute && (uniformType(a) || a == CUDA_C_16F || a == CUDA_C_16BF)) return true;
    return listed({{CUDA_R_16F, CUDA_R_16F, CUDA_R_16F, CUDA_R_32F}, {CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_32F}}, a, b, c, compute);
}

// a sparse matrix's arrays present for its format
bool spMatReady(const cusparseSpMatDescr* A) {
    if (A->rows == 0 || A->cols == 0) return true;
    switch (A->format) {
    case CUSPARSE_FORMAT_COO: return A->nnz == 0 || (A->offsets && A->indices && A->values);
    case CUSPARSE_FORMAT_BLOCKED_ELL: return A->ellCols == 0 || (A->indices && A->values);
    default: return A->offsets && (A->nnz == 0 || (A->indices && A->values));
    }
}
int64_t opRows(const cusparseSpMatDescr* A, cusparseOperation_t op) { return op == CUSPARSE_OPERATION_NON_TRANSPOSE ? A->rows : A->cols; }
int64_t opCols(const cusparseSpMatDescr* A, cusparseOperation_t op) { return op == CUSPARSE_OPERATION_NON_TRANSPOSE ? A->cols : A->rows; }

// ── vector operations ───────────────────────────────────────────────────────
St axpby(cusparseHandle_t h, const void* alpha, const cusparseSpVecDescr* X, const void* beta, cusparseDnVecDescr* Y) {
    if (!h) return kNoInit;
    if (!X || !Y) return kNoInit;
    if (!alpha || !beta) return kBad;
    if (X->type != Y->type || X->size != Y->size) return X->type != Y->type ? kNo : kBad;
    const int s = axpbyScalarType(X->type);
    if (s < 0) return kNo;
    const cd a = scalar(s, alpha), b = scalar(s, beta);
    Idx ix{X->indices, X->idxType == CUSPARSE_INDEX_64I, X->base == CUSPARSE_INDEX_BASE_ONE ? 1 : 0};
    for (int64_t i = 0; i < Y->size; ++i) st(Y->type, Y->values, i, b == cd(0) ? cd(0) : roundTo(s, b * ld(Y->type, Y->values, i)));
    for (int64_t k = 0; k < X->nnz; ++k) {
        const int64_t i = ix[k];
        st(Y->type, Y->values, i, roundTo(s, ld(Y->type, Y->values, i) + a * ld(X->type, X->values, k)));
    }
    return kOk;
}
St gather(cusparseHandle_t h, const cusparseDnVecDescr* Y, cusparseSpVecDescr* X) {
    if (!h) return kNoInit;
    if (!X || !Y) return kNoInit;
    if (X->type != Y->type || !gatherType(X->type, false)) return kNo;
    if (X->size != Y->size) return kBad;
    Idx ix{X->indices, X->idxType == CUSPARSE_INDEX_64I, X->base == CUSPARSE_INDEX_BASE_ONE ? 1 : 0};
    for (int64_t k = 0; k < X->nnz; ++k) copyElem(X->type, Y->values, ix[k], X->values, k);
    return kOk;
}
St scatter(cusparseHandle_t h, const cusparseSpVecDescr* X, cusparseDnVecDescr* Y) {
    if (!h) return kNoInit;
    if (!X || !Y) return kNoInit;
    if (X->type != Y->type || !gatherType(X->type, true)) return kNo;
    if (X->size != Y->size) return kBad;
    Idx ix{X->indices, X->idxType == CUSPARSE_INDEX_64I, X->base == CUSPARSE_INDEX_BASE_ONE ? 1 : 0};
    for (int64_t k = 0; k < X->nnz; ++k) copyElem(X->type, X->values, k, Y->values, ix[k]);
    return kOk;
}
St rot(cusparseHandle_t h, const void* c, const void* s, cusparseSpVecDescr* X, cusparseDnVecDescr* Y) {
    if (!h) return kNoInit;
    if (!X || !Y) return kNoInit;
    if (!c || !s) return kBad;
    if (X->type != Y->type) return kNo;
    if (X->size != Y->size) return kBad;
    const int t = axpbyScalarType(X->type);
    if (t < 0) return kNo;
    const cd cc = scalar(t, c), ss = scalar(t, s);
    Idx ix{X->indices, X->idxType == CUSPARSE_INDEX_64I, X->base == CUSPARSE_INDEX_BASE_ONE ? 1 : 0};
    for (int64_t k = 0; k < X->nnz; ++k) {
        const int64_t i = ix[k];
        const cd x = ld(X->type, X->values, k), y = ld(Y->type, Y->values, i);
        st(Y->type, Y->values, i, roundTo(t, cc * y - ss * x));
        st(X->type, X->values, k, roundTo(t, cc * x + ss * y));
    }
    return kOk;
}
St spvvCheck(cusparseHandle_t h, cusparseOperation_t opX, const cusparseSpVecDescr* X, const cusparseDnVecDescr* Y, const void* result,
             cudaDataType compute) {
    if (!h) return kNoInit;
    if (!X || !Y) return kNoInit;
    if (opX != CUSPARSE_OPERATION_NON_TRANSPOSE && opX != CUSPARSE_OPERATION_CONJUGATE_TRANSPOSE) return kBad;
    if (!result) return kBad;
    if (!spvvTypes(X->type, Y->type, compute)) return kNo;
    if (X->size != Y->size) return kBad;
    return kOk;
}
St spvv(cusparseHandle_t h, cusparseOperation_t opX, const cusparseSpVecDescr* X, const cusparseDnVecDescr* Y, void* result,
        cudaDataType compute) {
    if (const St s = spvvCheck(h, opX, X, Y, result, compute)) return s;
    Idx ix{X->indices, X->idxType == CUSPARSE_INDEX_64I, X->base == CUSPARSE_INDEX_BASE_ONE ? 1 : 0};
    cd acc = 0;
    for (int64_t k = 0; k < X->nnz; ++k) acc += opv(opX, ld(X->type, X->values, k)) * ld(Y->type, Y->values, ix[k]);
    st(compute, result, 0, acc);
    return kOk;
}

// ── SpMV ────────────────────────────────────────────────────────────────────
bool spmvAlgFits(cusparseSpMVAlg_t alg, cusparseFormat_t f) {
    switch (alg) {
    case CUSPARSE_SPMV_ALG_DEFAULT: return true;
    case CUSPARSE_SPMV_COO_ALG1: case CUSPARSE_SPMV_COO_ALG2: return f == CUSPARSE_FORMAT_COO;
    case CUSPARSE_SPMV_CSR_ALG1: case CUSPARSE_SPMV_CSR_ALG2: return f == CUSPARSE_FORMAT_CSR || f == CUSPARSE_FORMAT_CSC;
    case CUSPARSE_SPMV_SELL_ALG1: return f == CUSPARSE_FORMAT_SLICED_ELLPACK;
    default: return static_cast<int>(alg) == 6 && f == CUSPARSE_FORMAT_BSR;   // CUSPARSE_SPMV_BSR_ALG1
    }
}
St spmvCheck(cusparseHandle_t h, cusparseOperation_t op, const void* alpha, const cusparseSpMatDescr* A, const cusparseDnVecDescr* X,
             const void* beta, const cusparseDnVecDescr* Y, cudaDataType compute, cusparseSpMVAlg_t alg) {
    if (!h) return kNoInit;
    if (!A || !X || !Y) return kNoInit;
    if (!alpha || !beta || !validOp(op) || !spmvAlgFits(alg, A->format)) return kBad;
    if (A->format == CUSPARSE_FORMAT_BLOCKED_ELL || (A->format == CUSPARSE_FORMAT_BSR && op != CUSPARSE_OPERATION_NON_TRANSPOSE)) return kNo;
    if (!spmvTypes(A->type, X->type, Y->type, compute, A->format)) return kNo;
    if (X->size != opCols(A, op) || Y->size != opRows(A, op) || !spMatReady(A)) return kBad;
    if ((X->size && !X->values) || (Y->size && !Y->values)) return kBad;
    return kOk;
}
// SpMV reads op(A) straight from the caller's arrays: no workspace (a NULL buffer is fine)
size_t spmvBuffer(const cusparseSpMatDescr*, cusparseSpMVAlg_t) { return 0; }
// y = alpha op(A) x + beta y in compute type C; la / lx / ly / sy load and store
template <class C, class LA, class LX, class LY, class SY>
void spmvRun(const cusparseSpMatDescr* A, cusparseOperation_t op, C alpha, C beta, LA la, LX lx, LY ly, SY sy, int64_t m) {
    std::vector<C> acc(static_cast<size_t>(m), C(0));
    const bool conj = op == CUSPARSE_OPERATION_CONJUGATE_TRANSPOSE;
    if (op == CUSPARSE_OPERATION_NON_TRANSPOSE) {
        forEachEntry(*A, 0, [&](int64_t i, int64_t j, int64_t k) { acc[static_cast<size_t>(i)] += la(k) * lx(j); });
    } else {
        forEachEntry(*A, 0, [&](int64_t i, int64_t j, int64_t k) {
            C a = la(k);
            if constexpr (!std::is_floating_point<C>::value) {
                if (conj) a = std::conj(a);
            }
            acc[static_cast<size_t>(j)] += a * lx(i);
        });
    }
    for (int64_t i = 0; i < m; ++i) sy(i, beta == C(0) ? alpha * acc[static_cast<size_t>(i)] : alpha * acc[static_cast<size_t>(i)] + beta * ly(i));
}
template <class T> void spmvNative(const cusparseSpMatDescr* A, cusparseOperation_t op, const void* alpha, const void* beta,
                                   const cusparseDnVecDescr* X, cusparseDnVecDescr* Y) {
    const T* av = static_cast<const T*>(A->values);
    const T* xv = static_cast<const T*>(X->values);
    T* yv = static_cast<T*>(Y->values);
    spmvRun<T>(A, op, *static_cast<const T*>(alpha), *static_cast<const T*>(beta), [av](int64_t k) { return av[k]; },
               [xv](int64_t j) { return xv[j]; }, [yv](int64_t i) { return yv[i]; }, [yv](int64_t i, T v) { yv[i] = v; }, Y->size);
}
St spmv(cusparseHandle_t h, cusparseOperation_t op, const void* alpha, const cusparseSpMatDescr* A, const cusparseDnVecDescr* X,
        const void* beta, cusparseDnVecDescr* Y, cudaDataType compute, cusparseSpMVAlg_t alg, const void* buffer) {
    if (const St s = spmvCheck(h, op, alpha, A, X, beta, Y, compute, alg)) return s;
    (void)buffer;
    if (Y->size == 0) return kOk;
    if (A->type == X->type && X->type == Y->type && Y->type == compute) {
        switch (compute) {
        case CUDA_R_32F: spmvNative<float>(A, op, alpha, beta, X, Y); return kOk;
        case CUDA_R_64F: spmvNative<double>(A, op, alpha, beta, X, Y); return kOk;
        case CUDA_C_32F: spmvNative<std::complex<float>>(A, op, alpha, beta, X, Y); return kOk;
        case CUDA_C_64F: spmvNative<std::complex<double>>(A, op, alpha, beta, X, Y); return kOk;
        default: break;
        }
    }
    const int at = A->type, xt = X->type, yt = Y->type;
    const void *av = A->values, *xv = X->values;
    void* yv = Y->values;
    spmvRun<cd>(
        A, op, scalar(compute, alpha), scalar(compute, beta), [=](int64_t k) { return ld(at, av, k); }, [=](int64_t j) { return ld(xt, xv, j); },
        [=](int64_t i) { return ld(yt, yv, i); }, [=](int64_t i, cd v) { st(yt, yv, i, roundTo(compute, v)); }, Y->size);
    return kOk;
}

// ── SpMM ────────────────────────────────────────────────────────────────────
bool spmmAlgFits(cusparseSpMMAlg_t alg, cusparseFormat_t f) {
    switch (alg) {
    case CUSPARSE_SPMM_ALG_DEFAULT: return true;
    case CUSPARSE_SPMM_COO_ALG1: case CUSPARSE_SPMM_COO_ALG2: case CUSPARSE_SPMM_COO_ALG3: case CUSPARSE_SPMM_COO_ALG4:
        return f == CUSPARSE_FORMAT_COO;
    case CUSPARSE_SPMM_CSR_ALG1: case CUSPARSE_SPMM_CSR_ALG2: case CUSPARSE_SPMM_CSR_ALG3:
        return f == CUSPARSE_FORMAT_CSR || f == CUSPARSE_FORMAT_CSC;
    case CUSPARSE_SPMM_BLOCKED_ELL_ALG1: return f == CUSPARSE_FORMAT_BLOCKED_ELL;
    case CUSPARSE_SPMM_BSR_ALG1: return f == CUSPARSE_FORMAT_BSR;
    default: return false;
    }
}
// the batch count of C_i = A_i op B_i with one side possibly shared
bool batchesFit(int a, int b, int c) { return c == std::max(a, b) && (a == 1 || a == c) && (b == 1 || b == c) && c <= 65535; }
St spmmCheck(cusparseHandle_t h, cusparseOperation_t opA, cusparseOperation_t opB, const void* alpha, const cusparseSpMatDescr* A,
             const cusparseDnMatDescr* B, const void* beta, const cusparseDnMatDescr* C, cudaDataType compute, cusparseSpMMAlg_t alg) {
    if (!h) return kNoInit;
    if (!A || !B || !C) return kNoInit;
    if (!alpha || !beta || !validOp(opA) || !validOp(opB) || !spmmAlgFits(alg, A->format)) return kBad;
    if (A->format == CUSPARSE_FORMAT_SLICED_ELLPACK) return kNo;
    const bool uniform = uniform4(A->type, B->type, C->type, compute);
    if (A->format == CUSPARSE_FORMAT_BLOCKED_ELL) {
        if (!bellTypes(A->type, B->type, C->type, compute) || opA != CUSPARSE_OPERATION_NON_TRANSPOSE ||
            opB == CUSPARSE_OPERATION_CONJUGATE_TRANSPOSE || A->idxType != CUSPARSE_INDEX_32I || h->pointerMode != CUSPARSE_POINTER_MODE_HOST)
            return kNo;
        if (A->type == CUDA_R_8I &&
            !((opB == CUSPARSE_OPERATION_NON_TRANSPOSE && B->order == CUSPARSE_ORDER_COL) ||
              (opB == CUSPARSE_OPERATION_TRANSPOSE && B->order == CUSPARSE_ORDER_ROW)))
            return kNo;
    } else {
        if (!spmmTypes(A->type, B->type, C->type, compute)) return kNo;
        if (A->format == CUSPARSE_FORMAT_BSR && opA != CUSPARSE_OPERATION_NON_TRANSPOSE) return kNo;
        // mixed precision runs on CSR_ALG3 / COO_ALG2, whose limits the documentation lists
        if (!uniform && (A->format == CUSPARSE_FORMAT_CSR || A->format == CUSPARSE_FORMAT_CSC) &&
            (A->format == CUSPARSE_FORMAT_CSC || opA != CUSPARSE_OPERATION_NON_TRANSPOSE || opB == CUSPARSE_OPERATION_CONJUGATE_TRANSPOSE ||
             A->type == CUDA_C_16F || A->type == CUDA_C_16BF))
            return kNo;
    }
    const int64_t m = opRows(A, opA), k = opCols(A, opA);
    const int64_t bk = opB == CUSPARSE_OPERATION_NON_TRANSPOSE ? B->rows : B->cols, n = opB == CUSPARSE_OPERATION_NON_TRANSPOSE ? B->cols : B->rows;
    if (bk != k || C->rows != m || C->cols != n || !spMatReady(A)) return kBad;
    if (!batchesFit(A->batchCount, B->batchCount, C->batchCount)) return kBad;
    if ((B->rows * B->cols != 0 && !B->values) || (C->rows * C->cols != 0 && !C->values)) return kBad;
    return kOk;
}
size_t spmmBuffer(const cusparseSpMatDescr*, cusparseSpMMAlg_t) { return 0; }
template <class C, class LA, class LB, class LC, class SC>
void spmmRun(const cusparseSpMatDescr* A, cusparseOperation_t opA, cusparseOperation_t opB, C alpha, C beta, const cusparseDnMatDescr* B,
             const cusparseDnMatDescr* Cm, LA la, LB lb, LC lc, SC sc) {
    const int64_t m = Cm->rows, n = Cm->cols;
    const int nb = Cm->batchCount;
    std::vector<C> acc(static_cast<size_t>(m * n));
    const bool cjA = opA == CUSPARSE_OPERATION_CONJUGATE_TRANSPOSE, cjB = opB == CUSPARSE_OPERATION_CONJUGATE_TRANSPOSE;
    auto conjIf = [](C v, bool c) {
        if constexpr (!std::is_floating_point<C>::value && !std::is_integral<C>::value) return c ? std::conj(v) : v;
        else { (void)c; return v; }
    };
    for (int b = 0; b < nb; ++b) {
        const int ba = A->batchCount == 1 ? 0 : b, bb = B->batchCount == 1 ? 0 : b;
        std::fill(acc.begin(), acc.end(), C(0));
        // op(B)(r, c)
        auto opBat = [&](int64_t r, int64_t c) {
            return opB == CUSPARSE_OPERATION_NON_TRANSPOSE ? lb(dnAt(*B, r, c, bb)) : conjIf(lb(dnAt(*B, c, r, bb)), cjB);
        };
        const int64_t valOff = ba * A->valStride;
        forEachEntry(*A, ba, [&](int64_t i, int64_t j, int64_t k) {
            const C a = conjIf(la(valOff + k), cjA);
            int64_t r = i, s = j;   // op(A)(r, s)
            if (opA != CUSPARSE_OPERATION_NON_TRANSPOSE) std::swap(r, s);
            C* row = &acc[static_cast<size_t>(r * n)];
            for (int64_t c = 0; c < n; ++c) row[c] += a * opBat(s, c);
        });
        for (int64_t i = 0; i < m; ++i)
            for (int64_t c = 0; c < n; ++c) {
                const int64_t at = dnAt(*Cm, i, c, b);
                const C v = acc[static_cast<size_t>(i * n + c)];
                sc(at, beta == C(0) ? alpha * v : alpha * v + beta * lc(at));
            }
    }
}
template <class T> void spmmNative(const cusparseSpMatDescr* A, cusparseOperation_t opA, cusparseOperation_t opB, const void* alpha,
                                   const cusparseDnMatDescr* B, const void* beta, cusparseDnMatDescr* C) {
    const T* av = static_cast<const T*>(A->values);
    const T* bv = static_cast<const T*>(B->values);
    T* cv = static_cast<T*>(C->values);
    spmmRun<T>(A, opA, opB, *static_cast<const T*>(alpha), *static_cast<const T*>(beta), B, C, [av](int64_t k) { return av[k]; },
               [bv](int64_t k) { return bv[k]; }, [cv](int64_t k) { return cv[k]; }, [cv](int64_t k, T v) { cv[k] = v; });
}
St spmm(cusparseHandle_t h, cusparseOperation_t opA, cusparseOperation_t opB, const void* alpha, const cusparseSpMatDescr* A,
        const cusparseDnMatDescr* B, const void* beta, cusparseDnMatDescr* C, cudaDataType compute, cusparseSpMMAlg_t alg, const void* buffer) {
    if (const St s = spmmCheck(h, opA, opB, alpha, A, B, beta, C, compute, alg)) return s;
    (void)buffer;
    if (C->rows == 0 || C->cols == 0) return kOk;
    if (uniform4(A->type, B->type, C->type, compute)) {
        switch (compute) {
        case CUDA_R_32F: spmmNative<float>(A, opA, opB, alpha, B, beta, C); return kOk;
        case CUDA_R_64F: spmmNative<double>(A, opA, opB, alpha, B, beta, C); return kOk;
        case CUDA_C_32F: spmmNative<std::complex<float>>(A, opA, opB, alpha, B, beta, C); return kOk;
        default: spmmNative<std::complex<double>>(A, opA, opB, alpha, B, beta, C); return kOk;
        }
    }
    const int at = A->type, bt = B->type, ct = C->type;
    const void *av = A->values, *bv = B->values;
    void* cv = C->values;
    spmmRun<cd>(
        A, opA, opB, scalar(compute, alpha), scalar(compute, beta), B, C, [=](int64_t k) { return ld(at, av, k); },
        [=](int64_t k) { return ld(bt, bv, k); }, [=](int64_t k) { return ld(ct, cv, k); },
        [=](int64_t k, cd v) { st(ct, cv, k, roundTo(compute, v)); });
    return kOk;
}

// ── triangular solves (SpSV, SpSM) ──────────────────────────────────────────
St triAnalyze(TriSolve& t, cusparseOperation_t op, const cusparseSpMatDescr* A) {
    const int64_t n = A->rows;
    const bool lower = A->fill == CUSPARSE_FILL_MODE_LOWER;
    t = TriSolve{};
    t.n = n;
    t.forward = (op == CUSPARSE_OPERATION_NON_TRANSPOSE) == lower;
    t.unit = A->diag == CUSPARSE_DIAG_TYPE_UNIT;
    t.conj = op == CUSPARSE_OPERATION_CONJUGATE_TRANSPOSE;
    t.type = A->type;
    t.nnzA = storedCount(*A);
    std::vector<std::vector<std::pair<int64_t, int64_t>>> rows(static_cast<size_t>(n));   // (col, pos) of op(A)
    t.diagAll.assign(static_cast<size_t>(n), {});
    forEachEntry(*A, 0, [&](int64_t i, int64_t j, int64_t k) {
        if (i == j) {
            t.diagAll[static_cast<size_t>(i)].push_back(k);
            return;
        }
        if (lower ? j > i : j < i) return;   // outside the triangle
        if (op == CUSPARSE_OPERATION_NON_TRANSPOSE) rows[static_cast<size_t>(i)].push_back({j, k});
        else rows[static_cast<size_t>(j)].push_back({i, k});
    });
    t.rp.assign(static_cast<size_t>(n) + 1, 0);
    for (int64_t i = 0; i < n; ++i) {
        t.rp[static_cast<size_t>(i) + 1] = t.rp[static_cast<size_t>(i)] + static_cast<int64_t>(rows[static_cast<size_t>(i)].size());
        for (auto& e : rows[static_cast<size_t>(i)]) {
            t.ci.push_back(e.first);
            t.pos.push_back(e.second);
        }
    }
    t.v.resize(t.pos.size());
    t.diag.assign(static_cast<size_t>(n), cd(0));
    for (size_t q = 0; q < t.pos.size(); ++q) {
        const cd a = ld(t.type, A->values, t.pos[q]);
        t.v[q] = t.conj ? std::conj(a) : a;
    }
    for (int64_t i = 0; i < n; ++i) {
        cd d = 0;
        for (int64_t k : t.diagAll[static_cast<size_t>(i)]) d += ld(t.type, A->values, k);
        t.diag[static_cast<size_t>(i)] = t.conj ? std::conj(d) : d;
    }
    t.analyzed = true;
    return kOk;
}
St triUpdate(TriSolve& t, const void* newValues, bool diagonalOnly) {
    if (!t.analyzed || !newValues) return kBad;
    if (diagonalOnly) {
        for (int64_t i = 0; i < t.n; ++i) {
            const cd d = ld(t.type, newValues, i);
            t.diag[static_cast<size_t>(i)] = t.conj ? std::conj(d) : d;
        }
        return kOk;
    }
    for (size_t q = 0; q < t.pos.size(); ++q) {
        const cd a = ld(t.type, newValues, t.pos[q]);
        t.v[q] = t.conj ? std::conj(a) : a;
    }
    for (int64_t i = 0; i < t.n; ++i) {
        cd d = 0;
        for (int64_t k : t.diagAll[static_cast<size_t>(i)]) d += ld(t.type, newValues, k);
        t.diag[static_cast<size_t>(i)] = t.conj ? std::conj(d) : d;
    }
    return kOk;
}
// solve op(A) y = rhs in place on y (rhs already scaled)
void triSolve(const TriSolve& t, std::vector<cd>& y, int compute) {
    const int64_t n = t.n;
    for (int64_t s = 0; s < n; ++s) {
        const int64_t i = t.forward ? s : n - 1 - s;
        cd acc = y[static_cast<size_t>(i)];
        for (int64_t q = t.rp[static_cast<size_t>(i)]; q < t.rp[static_cast<size_t>(i) + 1]; ++q)
            acc -= t.v[static_cast<size_t>(q)] * y[static_cast<size_t>(t.ci[static_cast<size_t>(q)])];
        y[static_cast<size_t>(i)] = roundTo(compute, t.unit ? acc : acc / t.diag[static_cast<size_t>(i)]);
    }
}
St spsvCheck(cusparseHandle_t h, cusparseOperation_t op, const void* alpha, const cusparseSpMatDescr* A, const cusparseDnVecDescr* X,
             const cusparseDnVecDescr* Y, cudaDataType compute, cusparseSpSVAlg_t alg, const void* d, bool needVecs) {
    if (!h) return kNoInit;
    if (!A || (needVecs && (!X || !Y))) return kNoInit;
    if (!alpha || !d || !validOp(op) || alg != CUSPARSE_SPSV_ALG_DEFAULT) return kBad;
    if (A->format != CUSPARSE_FORMAT_CSR && A->format != CUSPARSE_FORMAT_CSC && A->format != CUSPARSE_FORMAT_COO &&
        A->format != CUSPARSE_FORMAT_SLICED_ELLPACK)
        return kNo;
    if (!uniformType(A->type) || A->type != compute) return kNo;
    if (X && X->type != compute) return kNo;
    if (Y && Y->type != compute) return kNo;
    if (A->rows != A->cols || !spMatReady(A)) return kBad;
    if (X && X->size != A->rows) return kBad;
    if (Y && Y->size != A->rows) return kBad;
    return kOk;
}
St spsmCheck(cusparseHandle_t h, cusparseOperation_t opA, cusparseOperation_t opB, const void* alpha, const cusparseSpMatDescr* A,
             const cusparseDnMatDescr* B, const cusparseDnMatDescr* C, cudaDataType compute, cusparseSpSMAlg_t alg, const void* d) {
    if (!h) return kNoInit;
    if (!A || !B || !C) return kNoInit;
    if (!alpha || !d || !validOp(opA) || !validOp(opB) || static_cast<int>(alg) != 0) return kBad;
    if (A->format != CUSPARSE_FORMAT_CSR && A->format != CUSPARSE_FORMAT_CSC && A->format != CUSPARSE_FORMAT_COO) return kNo;
    if (!uniformType(A->type) || A->type != compute || B->type != compute || C->type != compute) return kNo;
    const int64_t brows = opB == CUSPARSE_OPERATION_NON_TRANSPOSE ? B->rows : B->cols, bcols = opB == CUSPARSE_OPERATION_NON_TRANSPOSE ? B->cols : B->rows;
    if (A->rows != A->cols || brows != A->rows || C->rows != A->rows || C->cols != bcols || !spMatReady(A)) return kBad;
    return kOk;
}

// ── SDDMM ───────────────────────────────────────────────────────────────────
St sddmmCheck(cusparseHandle_t h, cusparseOperation_t opA, cusparseOperation_t opB, const void* alpha, const cusparseDnMatDescr* A,
              const cusparseDnMatDescr* B, const void* beta, const cusparseSpMatDescr* C, cudaDataType compute, cusparseSDDMMAlg_t alg) {
    if (!h) return kNoInit;
    if (!A || !B || !C) return kNoInit;
    if (!alpha || !beta || !validOp(opA) || !validOp(opB) || alg != CUSPARSE_SDDMM_ALG_DEFAULT) return kBad;
    if (C->format != CUSPARSE_FORMAT_CSR && C->format != CUSPARSE_FORMAT_BSR) return kNo;
    if (!sddmmTypes(A->type, B->type, C->type, compute, C->format)) return kNo;
    if (C->format == CUSPARSE_FORMAT_BSR) {
        const int64_t bs = C->rowBlock;
        if (C->rowBlock != C->colBlock || (bs != 2 && bs != 4 && bs != 8 && bs != 16 && bs != 32 && bs != 64 && bs != 128)) return kNo;
    }
    const int64_t m = opA == CUSPARSE_OPERATION_NON_TRANSPOSE ? A->rows : A->cols, k = opA == CUSPARSE_OPERATION_NON_TRANSPOSE ? A->cols : A->rows;
    const int64_t bk = opB == CUSPARSE_OPERATION_NON_TRANSPOSE ? B->rows : B->cols, n = opB == CUSPARSE_OPERATION_NON_TRANSPOSE ? B->cols : B->rows;
    if (k != bk || C->rows != m || C->cols != n || !spMatReady(C)) return kBad;
    if (C->batchCount != std::max(A->batchCount, B->batchCount) && !(A->batchCount == 1 && B->batchCount == 1)) return kBad;
    if ((A->batchCount != 1 && A->batchCount != C->batchCount) || (B->batchCount != 1 && B->batchCount != C->batchCount) ||
        C->batchCount > 65535)
        return kBad;
    return kOk;
}
St sddmm(cusparseHandle_t h, cusparseOperation_t opA, cusparseOperation_t opB, const void* alpha, const cusparseDnMatDescr* A,
         const cusparseDnMatDescr* B, const void* beta, cusparseSpMatDescr* C, cudaDataType compute, cusparseSDDMMAlg_t alg) {
    if (const St s = sddmmCheck(h, opA, opB, alpha, A, B, beta, C, compute, alg)) return s;
    const cd a = scalar(compute, alpha), b = scalar(compute, beta);
    const int64_t k = opA == CUSPARSE_OPERATION_NON_TRANSPOSE ? A->cols : A->rows;
    for (int bt = 0; bt < C->batchCount; ++bt) {
        const int ba = A->batchCount == 1 ? 0 : bt, bb = B->batchCount == 1 ? 0 : bt;
        const int64_t vo = bt * C->valStride;
        forEachEntry(*C, bt, [&](int64_t i, int64_t j, int64_t q) {
            cd s = 0;
            for (int64_t p = 0; p < k; ++p) {
                const cd x = opA == CUSPARSE_OPERATION_NON_TRANSPOSE ? ld(A->type, A->values, dnAt(*A, i, p, ba))
                                                                       : opv(opA, ld(A->type, A->values, dnAt(*A, p, i, ba)));
                const cd y = opB == CUSPARSE_OPERATION_NON_TRANSPOSE ? ld(B->type, B->values, dnAt(*B, p, j, bb))
                                                                       : opv(opB, ld(B->type, B->values, dnAt(*B, j, p, bb)));
                s += x * y;
            }
            s = roundTo(compute, s);
            const cd old = b == cd(0) ? cd(0) : ld(C->type, C->values, vo + q);
            st(C->type, C->values, vo + q, roundTo(compute, a * s + b * old));
        });
    }
    return kOk;
}

// ── SpGEMM ──────────────────────────────────────────────────────────────────
St spgemmCheck(cusparseHandle_t h, cusparseOperation_t opA, cusparseOperation_t opB, const cusparseSpMatDescr* A, const cusparseSpMatDescr* B,
               const cusparseSpMatDescr* C, cudaDataType compute, cusparseSpGEMMAlg_t alg, const void* d, bool reuse) {
    if (!h) return kNoInit;
    if (!A || !B || !C) return kNoInit;
    if (!d || !validOp(opA) || !validOp(opB)) return kBad;
    const int a = static_cast<int>(alg);
    if (reuse ? (a != CUSPARSE_SPGEMM_DEFAULT && a != CUSPARSE_SPGEMM_CSR_ALG_DETERMINITIC && a != CUSPARSE_SPGEMM_CSR_ALG_NONDETERMINITIC)
              : (a != CUSPARSE_SPGEMM_DEFAULT && a != CUSPARSE_SPGEMM_ALG1 && a != CUSPARSE_SPGEMM_ALG2 && a != CUSPARSE_SPGEMM_ALG3 &&
                 a != CUSPARSE_SPGEMM_CSR_ALG_DETERMINITIC && a != CUSPARSE_SPGEMM_CSR_ALG_NONDETERMINITIC))
        return kBad;
    if (A->format != CUSPARSE_FORMAT_CSR || B->format != CUSPARSE_FORMAT_CSR || C->format != CUSPARSE_FORMAT_CSR) return kNo;
    if (opA != CUSPARSE_OPERATION_NON_TRANSPOSE || opB != CUSPARSE_OPERATION_NON_TRANSPOSE) return kNo;
    if (A->offType != A->idxType || B->offType != A->offType || B->idxType != A->idxType || C->offType != A->offType || C->idxType != A->idxType)
        return kNo;
    if (reuse && A->idxType != CUSPARSE_INDEX_32I) return kNo;
    if (reuse ? !spgemmReuseTypes(A->type, B->type, C->type, compute) : !spgemmTypes(A->type, B->type, C->type, compute)) return kNo;
    if (A->cols != B->rows || C->rows != A->rows || C->cols != B->cols || !spMatReady(A) || !spMatReady(B)) return kBad;
    return kOk;
}
// C's pattern (sorted per row) and, with values, alpha A B on it
void product(const cusparseSpMatDescr* A, const cusparseSpMatDescr* B, cd alpha, int compute, cusparseSpGEMMDescr& d, bool values) {
    const int64_t m = A->rows, n = B->cols;
    const Arrays a = arraysOf(*A, 0), b = arraysOf(*B, 0);
    d.m = m;
    d.n = n;
    d.rp.assign(static_cast<size_t>(m) + 1, 0);
    d.ci.clear();
    d.val.clear();
    d.numProducts = 0;
    std::vector<cd> acc(static_cast<size_t>(n));
    std::vector<int64_t> mark(static_cast<size_t>(n), -1), cols;
    for (int64_t i = 0; i < m; ++i) {
        cols.clear();
        for (int64_t p = a.off[i]; p < a.off[i + 1]; ++p) {
            const int64_t kk = a.idx[p];
            const cd av = values ? ld(A->type, a.val, p) : cd(0);
            for (int64_t q = b.off[kk]; q < b.off[kk + 1]; ++q) {
                const int64_t j = b.idx[q];
                ++d.numProducts;
                if (mark[static_cast<size_t>(j)] != i) {
                    mark[static_cast<size_t>(j)] = i;
                    cols.push_back(j);
                    acc[static_cast<size_t>(j)] = 0;
                }
                if (values) acc[static_cast<size_t>(j)] += av * ld(B->type, b.val, q);
            }
        }
        std::sort(cols.begin(), cols.end());
        for (int64_t j : cols) {
            d.ci.push_back(j);
            if (values) d.val.push_back(roundTo(compute, alpha * acc[static_cast<size_t>(j)]));
        }
        d.rp[static_cast<size_t>(i) + 1] = static_cast<int64_t>(d.ci.size());
    }
}
// write C's offsets and columns (in C's index base)
void writePattern(const cusparseSpGEMMDescr& d, cusparseSpMatDescr* C) {
    const bool wide = C->offType == CUSPARSE_INDEX_64I;
    const int64_t base = C->base == CUSPARSE_INDEX_BASE_ONE ? 1 : 0;
    for (int64_t i = 0; i <= d.m; ++i) setIdx(C->offsets, wide, i, d.rp[static_cast<size_t>(i)] + base);
    for (size_t q = 0; q < d.ci.size(); ++q) setIdx(C->indices, C->idxType == CUSPARSE_INDEX_64I, static_cast<int64_t>(q), d.ci[q] + base);
}
}  // namespace

extern "C" {

// ── vector operations ───────────────────────────────────────────────────────
cusparseStatus_t cusparseAxpby(cusparseHandle_t handle, const void* alpha, cusparseConstSpVecDescr_t vecX, const void* beta,
                               cusparseDnVecDescr_t vecY) {
    VGRE_SPARSE_CALL(cusparseAxpby, handle, vgre::api::scalar(alpha,
        vgre_sps::valueBytes(vecX ? vecX->type : CUDA_R_32F)), vecX, vgre::api::scalar(beta,
        vgre_sps::valueBytes(vecX ? vecX->type : CUDA_R_32F)), vecY);
    VGRE_SPARSE_OPERANDS(alpha, vgre_sp::in(vecX), beta, vgre_sp::out(vecY));
    return traced("cusparseAxpby", axpby(handle, alpha, vecX, beta, vecY));
}
cusparseStatus_t cusparseGather(cusparseHandle_t handle, cusparseConstDnVecDescr_t vecY, cusparseSpVecDescr_t vecX) {
    VGRE_SPARSE_CALL(cusparseGather, handle, vecY, vecX);
    VGRE_SPARSE_OPERANDS(vgre_sp::in(vecY), vgre_sp::out(vecX));
    return traced("cusparseGather", gather(handle, vecY, vecX));
}
cusparseStatus_t cusparseScatter(cusparseHandle_t handle, cusparseConstSpVecDescr_t vecX, cusparseDnVecDescr_t vecY) {
    VGRE_SPARSE_CALL(cusparseScatter, handle, vecX, vecY);
    VGRE_SPARSE_OPERANDS(vgre_sp::in(vecX), vgre_sp::out(vecY));
    return traced("cusparseScatter", scatter(handle, vecX, vecY));
}
cusparseStatus_t cusparseRot(cusparseHandle_t handle, const void* c_coeff, const void* s_coeff, cusparseSpVecDescr_t vecX,
                             cusparseDnVecDescr_t vecY) {
    VGRE_SPARSE_CALL(cusparseRot, handle, vgre::api::scalar(c_coeff,
        vgre_sps::valueBytes(vecX ? vecX->type : CUDA_R_32F)), vgre::api::scalar(s_coeff,
        vgre_sps::valueBytes(vecX ? vecX->type : CUDA_R_32F)), vecX, vecY);
    VGRE_SPARSE_OPERANDS(c_coeff, s_coeff, vgre_sp::out(vecX), vgre_sp::out(vecY));
    return traced("cusparseRot", rot(handle, c_coeff, s_coeff, vecX, vecY));
}
cusparseStatus_t cusparseSpVV_bufferSize(cusparseHandle_t handle, cusparseOperation_t opX, cusparseConstSpVecDescr_t vecX,
                                         cusparseConstDnVecDescr_t vecY, const void* result, cudaDataType computeType, size_t* bufferSize) {
    VGRE_SPARSE_OPERANDS(vgre_sp::in(vecX), vgre_sp::in(vecY), result, bufferSize);
    St s = spvvCheck(handle, opX, vecX, vecY, result, computeType);
    if (s == kOk && !bufferSize) s = kBad;
    if (s == kOk) *bufferSize = 0;
    return traced("cusparseSpVV_bufferSize", s);
}
cusparseStatus_t cusparseSpVV(cusparseHandle_t handle, cusparseOperation_t opX, cusparseConstSpVecDescr_t vecX, cusparseConstDnVecDescr_t vecY,
                              void* result, cudaDataType computeType, void* externalBuffer) {
    VGRE_SPARSE_CALL(cusparseSpVV, handle, opX, vecX, vecY, result, computeType, externalBuffer);
    VGRE_SPARSE_OPERANDS(vgre_sp::in(vecX), vgre_sp::in(vecY), result, externalBuffer);
    return traced("cusparseSpVV", spvv(handle, opX, vecX, vecY, result, computeType));
}

// ── SpMV ────────────────────────────────────────────────────────────────────
cusparseStatus_t cusparseSpMV_bufferSize(cusparseHandle_t handle, cusparseOperation_t opA, const void* alpha, cusparseConstSpMatDescr_t matA,
                                         cusparseConstDnVecDescr_t vecX, const void* beta, cusparseDnVecDescr_t vecY,
                                         cudaDataType computeType, cusparseSpMVAlg_t alg, size_t* bufferSize) {
    VGRE_SPARSE_OPERANDS(alpha, vgre_sp::in(matA), vgre_sp::in(vecX), beta, vgre_sp::in(vecY), bufferSize);
    St s = spmvCheck(handle, opA, alpha, matA, vecX, beta, vecY, computeType, alg);
    if (s == kOk && !bufferSize) s = kBad;
    if (s == kOk) *bufferSize = spmvBuffer(matA, alg);
    return traced("cusparseSpMV_bufferSize", s);
}
cusparseStatus_t cusparseSpMV_preprocess(cusparseHandle_t handle, cusparseOperation_t opA, const void* alpha, cusparseConstSpMatDescr_t matA,
                                         cusparseConstDnVecDescr_t vecX, const void* beta, cusparseDnVecDescr_t vecY,
                                         cudaDataType computeType, cusparseSpMVAlg_t alg, void* externalBuffer) {
    VGRE_SPARSE_CALL(cusparseSpMV_preprocess, handle, opA, vgre::api::scalar(alpha,
        vgre_sps::valueBytes(computeType)), matA, vecX, vgre::api::scalar(beta, vgre_sps::valueBytes(computeType)),
        vecY, computeType, alg, externalBuffer);
    VGRE_SPARSE_OPERANDS(alpha, vgre_sp::in(matA), vgre_sp::in(vecX), beta, vgre_sp::in(vecY), externalBuffer);
    St s = spmvCheck(handle, opA, alpha, matA, vecX, beta, vecY, computeType, alg);
    return traced("cusparseSpMV_preprocess", s);   // nothing to precompute: SpMV reads the matrix directly
}
cusparseStatus_t cusparseSpMV(cusparseHandle_t handle, cusparseOperation_t opA, const void* alpha, cusparseConstSpMatDescr_t matA,
                              cusparseConstDnVecDescr_t vecX, const void* beta, cusparseDnVecDescr_t vecY, cudaDataType computeType,
                              cusparseSpMVAlg_t alg, void* externalBuffer) {
    VGRE_SPARSE_CALL(cusparseSpMV, handle, opA, vgre::api::scalar(alpha, vgre_sps::valueBytes(computeType)), matA,
        vecX, vgre::api::scalar(beta, vgre_sps::valueBytes(computeType)), vecY, computeType, alg, externalBuffer);
    VGRE_SPARSE_OPERANDS(alpha, vgre_sp::in(matA), vgre_sp::in(vecX), beta, vgre_sp::out(vecY), externalBuffer);
    return traced("cusparseSpMV", spmv(handle, opA, alpha, matA, vecX, beta, vecY, computeType, alg, externalBuffer));
}

// ── SpSV ────────────────────────────────────────────────────────────────────
cusparseStatus_t cusparseSpSV_createDescr(cusparseSpSVDescr_t* descr) {
    VGRE_HOST_ACCESS();
    if (!descr) return traced("cusparseSpSV_createDescr", kBad);
    *descr = new (std::nothrow) cusparseSpSVDescr();
    return traced("cusparseSpSV_createDescr", *descr ? kOk : CUSPARSE_STATUS_ALLOC_FAILED);
}
cusparseStatus_t cusparseSpSV_destroyDescr(cusparseSpSVDescr_t descr) {
    VGRE_HOST_ACCESS();
    delete descr;
    return traced("cusparseSpSV_destroyDescr", kOk);
}
cusparseStatus_t cusparseSpSV_bufferSize(cusparseHandle_t handle, cusparseOperation_t opA, const void* alpha, cusparseConstSpMatDescr_t matA,
                                         cusparseConstDnVecDescr_t vecX, cusparseDnVecDescr_t vecY, cudaDataType computeType,
                                         cusparseSpSVAlg_t alg, cusparseSpSVDescr_t spsvDescr, size_t* bufferSize) {
    VGRE_SPARSE_OPERANDS(alpha, vgre_sp::in(matA), vgre_sp::in(vecX), vgre_sp::in(vecY), bufferSize);
    St s = spsvCheck(handle, opA, alpha, matA, vecX, vecY, computeType, alg, spsvDescr, false);
    if (s == kOk && !bufferSize) s = kBad;
    if (s == kOk) *bufferSize = static_cast<size_t>(storedCount(*matA) + matA->rows + 1) * (elemSize(matA->type) + 8);
    return traced("cusparseSpSV_bufferSize", s);
}
cusparseStatus_t cusparseSpSV_analysis(cusparseHandle_t handle, cusparseOperation_t opA, const void* alpha, cusparseConstSpMatDescr_t matA,
                                       cusparseConstDnVecDescr_t vecX, cusparseDnVecDescr_t vecY, cudaDataType computeType,
                                       cusparseSpSVAlg_t alg, cusparseSpSVDescr_t spsvDescr, void* externalBuffer) {
    VGRE_SPARSE_CALL(cusparseSpSV_analysis, handle, opA, vgre::api::scalar(alpha, vgre_sps::valueBytes(computeType)),
        matA, vecX, vecY, computeType, alg, spsvDescr, externalBuffer);
    VGRE_SPARSE_OPERANDS(alpha, vgre_sp::in(matA), vgre_sp::in(vecX), vgre_sp::in(vecY), externalBuffer);
    St s = spsvCheck(handle, opA, alpha, matA, vecX, vecY, computeType, alg, spsvDescr, false);
    if (s == kOk && !externalBuffer) s = kBad;
    if (s == kOk) s = triAnalyze(spsvDescr->t, opA, matA);
    return traced("cusparseSpSV_analysis", s);
}
cusparseStatus_t cusparseSpSV_solve(cusparseHandle_t handle, cusparseOperation_t opA, const void* alpha, cusparseConstSpMatDescr_t matA,
                                    cusparseConstDnVecDescr_t vecX, cusparseDnVecDescr_t vecY, cudaDataType computeType, cusparseSpSVAlg_t alg,
                                    cusparseSpSVDescr_t spsvDescr) {
    VGRE_SPARSE_CALL(cusparseSpSV_solve, handle, opA, vgre::api::scalar(alpha, vgre_sps::valueBytes(computeType)),
        matA, vecX, vecY, computeType, alg, spsvDescr);
    VGRE_SPARSE_OPERANDS(alpha, vgre_sp::in(matA), vgre_sp::in(vecX), vgre_sp::out(vecY));
    St s = spsvCheck(handle, opA, alpha, matA, vecX, vecY, computeType, alg, spsvDescr, true);
    if (s == kOk && (!spsvDescr->t.analyzed || spsvDescr->t.n != matA->rows)) s = kBad;
    if (s == kOk && matA->rows && (!vecX->values || !vecY->values)) s = kBad;
    if (s == kOk) {
        const cd a = scalar(computeType, alpha);
        std::vector<cd> y(static_cast<size_t>(matA->rows));
        for (int64_t i = 0; i < matA->rows; ++i) y[static_cast<size_t>(i)] = a * ld(vecX->type, vecX->values, i);   // in place: read X first
        triSolve(spsvDescr->t, y, computeType);
        for (int64_t i = 0; i < matA->rows; ++i) st(vecY->type, vecY->values, i, y[static_cast<size_t>(i)]);
    }
    return traced("cusparseSpSV_solve", s);
}
cusparseStatus_t cusparseSpSV_updateMatrix(cusparseHandle_t handle, cusparseSpSVDescr_t spsvDescr, void* newValues,
                                           cusparseSpSVUpdate_t updatePart) {
    VGRE_SPARSE_CALL(cusparseSpSV_updateMatrix, handle, spsvDescr, newValues, updatePart);
    VGRE_HOST_ARGS(newValues);
    St s = kOk;
    if (!handle) s = kNoInit;
    else if (!spsvDescr || (updatePart != CUSPARSE_SPSV_UPDATE_GENERAL && updatePart != CUSPARSE_SPSV_UPDATE_DIAGONAL)) s = kBad;
    else s = triUpdate(spsvDescr->t, newValues, updatePart == CUSPARSE_SPSV_UPDATE_DIAGONAL);
    return traced("cusparseSpSV_updateMatrix", s);
}

// ── SpMM ────────────────────────────────────────────────────────────────────
cusparseStatus_t cusparseSpMM_bufferSize(cusparseHandle_t handle, cusparseOperation_t opA, cusparseOperation_t opB, const void* alpha,
                                         cusparseConstSpMatDescr_t matA, cusparseConstDnMatDescr_t matB, const void* beta,
                                         cusparseDnMatDescr_t matC, cudaDataType computeType, cusparseSpMMAlg_t alg, size_t* bufferSize) {
    VGRE_SPARSE_OPERANDS(alpha, vgre_sp::in(matA), vgre_sp::in(matB), beta, vgre_sp::in(matC), bufferSize);
    St s = spmmCheck(handle, opA, opB, alpha, matA, matB, beta, matC, computeType, alg);
    if (s == kOk && !bufferSize) s = kBad;
    if (s == kOk) *bufferSize = spmmBuffer(matA, alg);
    return traced("cusparseSpMM_bufferSize", s);
}
cusparseStatus_t cusparseSpMM_preprocess(cusparseHandle_t handle, cusparseOperation_t opA, cusparseOperation_t opB, const void* alpha,
                                         cusparseConstSpMatDescr_t matA, cusparseConstDnMatDescr_t matB, const void* beta,
                                         cusparseDnMatDescr_t matC, cudaDataType computeType, cusparseSpMMAlg_t alg, void* externalBuffer) {
    VGRE_SPARSE_CALL(cusparseSpMM_preprocess, handle, opA, opB, vgre::api::scalar(alpha,
        vgre_sps::valueBytes(computeType)), matA, matB, vgre::api::scalar(beta, vgre_sps::valueBytes(computeType)),
        matC, computeType, alg, externalBuffer);
    VGRE_SPARSE_OPERANDS(alpha, vgre_sp::in(matA), vgre_sp::in(matB), beta, vgre_sp::in(matC), externalBuffer);
    St s = spmmCheck(handle, opA, opB, alpha, matA, matB, beta, matC, computeType, alg);
    return traced("cusparseSpMM_preprocess", s);
}
cusparseStatus_t cusparseSpMM(cusparseHandle_t handle, cusparseOperation_t opA, cusparseOperation_t opB, const void* alpha,
                              cusparseConstSpMatDescr_t matA, cusparseConstDnMatDescr_t matB, const void* beta, cusparseDnMatDescr_t matC,
                              cudaDataType computeType, cusparseSpMMAlg_t alg, void* externalBuffer) {
    VGRE_SPARSE_CALL(cusparseSpMM, handle, opA, opB, vgre::api::scalar(alpha, vgre_sps::valueBytes(computeType)),
        matA, matB, vgre::api::scalar(beta, vgre_sps::valueBytes(computeType)), matC, computeType, alg,
        externalBuffer);
    VGRE_SPARSE_OPERANDS(alpha, vgre_sp::in(matA), vgre_sp::in(matB), beta, vgre_sp::out(matC), externalBuffer);
    return traced("cusparseSpMM", spmm(handle, opA, opB, alpha, matA, matB, beta, matC, computeType, alg, externalBuffer));
}
// SpMMOp: the add / multiply / epilogue operations arrive as NVVM LTO-IR for nvJitLink
cusparseStatus_t cusparseSpMMOp_createPlan(cusparseHandle_t handle, cusparseSpMMOpPlan_t* plan, cusparseOperation_t opA, cusparseOperation_t opB,
                                           cusparseConstSpMatDescr_t matA, cusparseConstDnMatDescr_t matB, cusparseDnMatDescr_t matC,
                                           cudaDataType computeType, cusparseSpMMOpAlg_t alg, const void* addOperationNvvmBuffer,
                                           size_t addOperationBufferSize, const void* mulOperationNvvmBuffer, size_t mulOperationBufferSize,
                                           const void* epilogueNvvmBuffer, size_t epilogueBufferSize, size_t* SpMMWorkspaceSize) {
    VGRE_HOST_ACCESS();
    (void)opA; (void)opB; (void)matA; (void)matB; (void)matC; (void)computeType; (void)alg; (void)addOperationNvvmBuffer;
    (void)addOperationBufferSize; (void)mulOperationNvvmBuffer; (void)mulOperationBufferSize; (void)epilogueNvvmBuffer;
    (void)epilogueBufferSize; (void)SpMMWorkspaceSize;
    if (!handle) return traced("cusparseSpMMOp_createPlan", kNoInit);
    if (!plan) return traced("cusparseSpMMOp_createPlan", kBad);
    *plan = nullptr;
    return traced("cusparseSpMMOp_createPlan", kNo);
}
cusparseStatus_t cusparseSpMMOp(cusparseSpMMOpPlan_t plan, void* externalBuffer) {
    VGRE_HOST_ARGS(externalBuffer);
    return traced("cusparseSpMMOp", plan ? kNo : kBad);
}
cusparseStatus_t cusparseSpMMOp_destroyPlan(cusparseSpMMOpPlan_t plan) {
    VGRE_HOST_ACCESS();
    delete plan;
    return traced("cusparseSpMMOp_destroyPlan", kOk);
}

// ── SpSM ────────────────────────────────────────────────────────────────────
cusparseStatus_t cusparseSpSM_createDescr(cusparseSpSMDescr_t* descr) {
    VGRE_HOST_ACCESS();
    if (!descr) return traced("cusparseSpSM_createDescr", kBad);
    *descr = new (std::nothrow) cusparseSpSMDescr();
    return traced("cusparseSpSM_createDescr", *descr ? kOk : CUSPARSE_STATUS_ALLOC_FAILED);
}
cusparseStatus_t cusparseSpSM_destroyDescr(cusparseSpSMDescr_t descr) {
    VGRE_HOST_ACCESS();
    delete descr;
    return traced("cusparseSpSM_destroyDescr", kOk);
}
cusparseStatus_t cusparseSpSM_bufferSize(cusparseHandle_t handle, cusparseOperation_t opA, cusparseOperation_t opB, const void* alpha,
                                         cusparseConstSpMatDescr_t matA, cusparseConstDnMatDescr_t matB, cusparseDnMatDescr_t matC,
                                         cudaDataType computeType, cusparseSpSMAlg_t alg, cusparseSpSMDescr_t spsmDescr, size_t* bufferSize) {
    VGRE_SPARSE_OPERANDS(alpha, vgre_sp::in(matA), vgre_sp::in(matB), vgre_sp::in(matC), bufferSize);
    St s = spsmCheck(handle, opA, opB, alpha, matA, matB, matC, computeType, alg, spsmDescr);
    if (s == kOk && !bufferSize) s = kBad;
    if (s == kOk) *bufferSize = static_cast<size_t>(storedCount(*matA) + matA->rows + 1) * (elemSize(matA->type) + 8);
    return traced("cusparseSpSM_bufferSize", s);
}
cusparseStatus_t cusparseSpSM_analysis(cusparseHandle_t handle, cusparseOperation_t opA, cusparseOperation_t opB, const void* alpha,
                                       cusparseConstSpMatDescr_t matA, cusparseConstDnMatDescr_t matB, cusparseDnMatDescr_t matC,
                                       cudaDataType computeType, cusparseSpSMAlg_t alg, cusparseSpSMDescr_t spsmDescr, void* externalBuffer) {
    VGRE_SPARSE_CALL(cusparseSpSM_analysis, handle, opA, opB, vgre::api::scalar(alpha,
        vgre_sps::valueBytes(computeType)), matA, matB, matC, computeType, alg, spsmDescr, externalBuffer);
    VGRE_SPARSE_OPERANDS(alpha, vgre_sp::in(matA), vgre_sp::in(matB), vgre_sp::in(matC), externalBuffer);
    St s = spsmCheck(handle, opA, opB, alpha, matA, matB, matC, computeType, alg, spsmDescr);
    if (s == kOk && !externalBuffer) s = kBad;
    if (s == kOk) s = triAnalyze(spsmDescr->t, opA, matA);
    return traced("cusparseSpSM_analysis", s);
}
cusparseStatus_t cusparseSpSM_solve(cusparseHandle_t handle, cusparseOperation_t opA, cusparseOperation_t opB, const void* alpha,
                                    cusparseConstSpMatDescr_t matA, cusparseConstDnMatDescr_t matB, cusparseDnMatDescr_t matC,
                                    cudaDataType computeType, cusparseSpSMAlg_t alg, cusparseSpSMDescr_t spsmDescr) {
    VGRE_SPARSE_CALL(cusparseSpSM_solve, handle, opA, opB, vgre::api::scalar(alpha,
        vgre_sps::valueBytes(computeType)), matA, matB, matC, computeType, alg, spsmDescr);
    VGRE_SPARSE_OPERANDS(alpha, vgre_sp::in(matA), vgre_sp::in(matB), vgre_sp::out(matC));
    St s = spsmCheck(handle, opA, opB, alpha, matA, matB, matC, computeType, alg, spsmDescr);
    if (s == kOk && (!spsmDescr->t.analyzed || spsmDescr->t.n != matA->rows)) s = kBad;
    if (s == kOk && matC->rows && matC->cols && (!matB->values || !matC->values)) s = kBad;
    if (s == kOk) {
        const cd a = scalar(computeType, alpha);
        const int64_t n = matA->rows, nrhs = matC->cols;
        // op(B) read whole before C is written (B and C may share their values)
        std::vector<std::vector<cd>> cols(static_cast<size_t>(nrhs), std::vector<cd>(static_cast<size_t>(n)));
        for (int64_t c = 0; c < nrhs; ++c)
            for (int64_t i = 0; i < n; ++i)
                cols[static_cast<size_t>(c)][static_cast<size_t>(i)] =
                    a * (opB == CUSPARSE_OPERATION_NON_TRANSPOSE ? ld(matB->type, matB->values, dnAt(*matB, i, c, 0))
                                                                 : opv(opB, ld(matB->type, matB->values, dnAt(*matB, c, i, 0))));
        for (auto& y : cols) triSolve(spsmDescr->t, y, computeType);
        for (int64_t c = 0; c < nrhs; ++c)
            for (int64_t i = 0; i < n; ++i) st(matC->type, matC->values, dnAt(*matC, i, c, 0), cols[static_cast<size_t>(c)][static_cast<size_t>(i)]);
    }
    return traced("cusparseSpSM_solve", s);
}
cusparseStatus_t cusparseSpSM_updateMatrix(cusparseHandle_t handle, cusparseSpSMDescr_t spsmDescr, void* newValues,
                                           cusparseSpSMUpdate_t updatePart) {
    VGRE_SPARSE_CALL(cusparseSpSM_updateMatrix, handle, spsmDescr, newValues, updatePart);
    VGRE_HOST_ARGS(newValues);
    St s = kOk;
    if (!handle) s = kNoInit;
    else if (!spsmDescr || (updatePart != CUSPARSE_SPSM_UPDATE_GENERAL && updatePart != CUSPARSE_SPSM_UPDATE_DIAGONAL)) s = kBad;
    else s = triUpdate(spsmDescr->t, newValues, updatePart == CUSPARSE_SPSM_UPDATE_DIAGONAL);
    return traced("cusparseSpSM_updateMatrix", s);
}

// ── SDDMM ───────────────────────────────────────────────────────────────────
cusparseStatus_t cusparseSDDMM_bufferSize(cusparseHandle_t handle, cusparseOperation_t opA, cusparseOperation_t opB, const void* alpha,
                                          cusparseConstDnMatDescr_t matA, cusparseConstDnMatDescr_t matB, const void* beta,
                                          cusparseSpMatDescr_t matC, cudaDataType computeType, cusparseSDDMMAlg_t alg, size_t* bufferSize) {
    VGRE_SPARSE_OPERANDS(alpha, vgre_sp::in(matA), vgre_sp::in(matB), beta, vgre_sp::in(matC), bufferSize);
    St s = sddmmCheck(handle, opA, opB, alpha, matA, matB, beta, matC, computeType, alg);
    if (s == kOk && !bufferSize) s = kBad;
    if (s == kOk) *bufferSize = 0;   // no extra storage
    return traced("cusparseSDDMM_bufferSize", s);
}
cusparseStatus_t cusparseSDDMM_preprocess(cusparseHandle_t handle, cusparseOperation_t opA, cusparseOperation_t opB, const void* alpha,
                                          cusparseConstDnMatDescr_t matA, cusparseConstDnMatDescr_t matB, const void* beta,
                                          cusparseSpMatDescr_t matC, cudaDataType computeType, cusparseSDDMMAlg_t alg, void* externalBuffer) {
    VGRE_SPARSE_CALL(cusparseSDDMM_preprocess, handle, opA, opB, vgre::api::scalar(alpha,
        vgre_sps::valueBytes(computeType)), matA, matB, vgre::api::scalar(beta, vgre_sps::valueBytes(computeType)),
        matC, computeType, alg, externalBuffer);
    VGRE_SPARSE_OPERANDS(alpha, vgre_sp::in(matA), vgre_sp::in(matB), beta, vgre_sp::in(matC), externalBuffer);
    return traced("cusparseSDDMM_preprocess", sddmmCheck(handle, opA, opB, alpha, matA, matB, beta, matC, computeType, alg));
}
cusparseStatus_t cusparseSDDMM(cusparseHandle_t handle, cusparseOperation_t opA, cusparseOperation_t opB, const void* alpha,
                               cusparseConstDnMatDescr_t matA, cusparseConstDnMatDescr_t matB, const void* beta, cusparseSpMatDescr_t matC,
                               cudaDataType computeType, cusparseSDDMMAlg_t alg, void* externalBuffer) {
    VGRE_SPARSE_CALL(cusparseSDDMM, handle, opA, opB, vgre::api::scalar(alpha, vgre_sps::valueBytes(computeType)),
        matA, matB, vgre::api::scalar(beta, vgre_sps::valueBytes(computeType)), matC, computeType, alg,
        externalBuffer);
    VGRE_SPARSE_OPERANDS(alpha, vgre_sp::in(matA), vgre_sp::in(matB), beta, vgre_sp::out(matC), externalBuffer);
    return traced("cusparseSDDMM", sddmm(handle, opA, opB, alpha, matA, matB, beta, matC, computeType, alg));
}

// ── SpGEMM ──────────────────────────────────────────────────────────────────
cusparseStatus_t cusparseSpGEMM_createDescr(cusparseSpGEMMDescr_t* descr) {
    VGRE_HOST_ACCESS();
    if (!descr) return traced("cusparseSpGEMM_createDescr", kBad);
    *descr = new (std::nothrow) cusparseSpGEMMDescr();
    return traced("cusparseSpGEMM_createDescr", *descr ? kOk : CUSPARSE_STATUS_ALLOC_FAILED);
}
cusparseStatus_t cusparseSpGEMM_destroyDescr(cusparseSpGEMMDescr_t descr) {
    VGRE_HOST_ACCESS();
    delete descr;
    return traced("cusparseSpGEMM_destroyDescr", kOk);
}
cusparseStatus_t cusparseSpGEMM_workEstimation(cusparseHandle_t handle, cusparseOperation_t opA, cusparseOperation_t opB, const void* alpha,
                                               cusparseConstSpMatDescr_t matA, cusparseConstSpMatDescr_t matB, const void* beta,
                                               cusparseSpMatDescr_t matC, cudaDataType computeType, cusparseSpGEMMAlg_t alg,
                                               cusparseSpGEMMDescr_t spgemmDescr, size_t* bufferSize1, void* externalBuffer1) {
    VGRE_LIBRARY_TURN(handle ? handle->stream : nullptr, CUSPARSE_STATUS_INTERNAL_ERROR);
    VGRE_SPARSE_OPERANDS(alpha, vgre_sp::in(matA), vgre_sp::in(matB), beta, vgre_sp::in(matC), bufferSize1, externalBuffer1);
    St s = spgemmCheck(handle, opA, opB, matA, matB, matC, computeType, alg, spgemmDescr, false);
    if (s == kOk && (!alpha || !beta || !bufferSize1)) s = kBad;
    if (s == kOk) {
        const size_t need = static_cast<size_t>(matA->rows + 1) * 8 + 16;
        if (!externalBuffer1) {
            *bufferSize1 = need;
        } else if (*bufferSize1 < need) {
            s = CUSPARSE_STATUS_INSUFFICIENT_RESOURCES;
        } else {
            product(matA, matB, 0, computeType, *spgemmDescr, false);   // the products' count
            spgemmDescr->reuse = false;
            spgemmDescr->stage = 1;
        }
    }
    return traced("cusparseSpGEMM_workEstimation", s);
}
cusparseStatus_t cusparseSpGEMM_getNumProducts(cusparseSpGEMMDescr_t spgemmDescr, int64_t* num_prods) {
    VGRE_HOST_ARGS(num_prods);
    if (!spgemmDescr || !num_prods || spgemmDescr->stage < 1) return traced("cusparseSpGEMM_getNumProducts", kBad);
    *num_prods = spgemmDescr->numProducts;
    return traced("cusparseSpGEMM_getNumProducts", kOk);
}
cusparseStatus_t cusparseSpGEMM_estimateMemory(cusparseHandle_t handle, cusparseOperation_t opA, cusparseOperation_t opB, const void* alpha,
                                               cusparseConstSpMatDescr_t matA, cusparseConstSpMatDescr_t matB, const void* beta,
                                               cusparseSpMatDescr_t matC, cudaDataType computeType, cusparseSpGEMMAlg_t alg,
                                               cusparseSpGEMMDescr_t spgemmDescr, float chunk_fraction, size_t* bufferSize3,
                                               void* externalBuffer3, size_t* bufferSize2) {
    VGRE_SPARSE_OPERANDS(alpha, vgre_sp::in(matA), vgre_sp::in(matB), beta, vgre_sp::in(matC), bufferSize3, externalBuffer3, bufferSize2);
    St s = spgemmCheck(handle, opA, opB, matA, matB, matC, computeType, alg, spgemmDescr, false);
    if (s == kOk && (!alpha || !beta || !bufferSize3 || spgemmDescr->stage < 1)) s = kBad;
    if (s == kOk && (alg != CUSPARSE_SPGEMM_ALG2 && alg != CUSPARSE_SPGEMM_ALG3)) s = kBad;
    if (s == kOk && alg == CUSPARSE_SPGEMM_ALG3 && !(chunk_fraction > 0.f && chunk_fraction <= 1.f)) s = kBad;
    if (s == kOk) {
        const size_t need3 = static_cast<size_t>(matA->rows + 1) * 8 + 16;
        if (!externalBuffer3) {
            *bufferSize3 = need3;
        } else if (*bufferSize3 < need3 || !bufferSize2) {
            s = !bufferSize2 ? kBad : CUSPARSE_STATUS_INSUFFICIENT_RESOURCES;
        } else {
            // ALG3 computes a chunk of the products at a time
            const double frac = alg == CUSPARSE_SPGEMM_ALG3 ? static_cast<double>(chunk_fraction) : 1.0;
            *bufferSize2 = static_cast<size_t>(std::ceil(static_cast<double>(spgemmDescr->numProducts) * frac)) * 16 +
                           static_cast<size_t>(matA->rows + 1) * 8 + 16;
        }
    }
    return traced("cusparseSpGEMM_estimateMemory", s);
}
cusparseStatus_t cusparseSpGEMM_compute(cusparseHandle_t handle, cusparseOperation_t opA, cusparseOperation_t opB, const void* alpha,
                                        cusparseConstSpMatDescr_t matA, cusparseConstSpMatDescr_t matB, const void* beta,
                                        cusparseSpMatDescr_t matC, cudaDataType computeType, cusparseSpGEMMAlg_t alg,
                                        cusparseSpGEMMDescr_t spgemmDescr, size_t* bufferSize2, void* externalBuffer2) {
    VGRE_LIBRARY_TURN(handle ? handle->stream : nullptr, CUSPARSE_STATUS_INTERNAL_ERROR);
    VGRE_SPARSE_OPERANDS(alpha, vgre_sp::in(matA), vgre_sp::in(matB), beta, vgre_sp::in(matC), bufferSize2, externalBuffer2);
    St s = spgemmCheck(handle, opA, opB, matA, matB, matC, computeType, alg, spgemmDescr, false);
    if (s == kOk && (!alpha || !beta || !bufferSize2 || spgemmDescr->stage < 1 || spgemmDescr->reuse)) s = kBad;
    if (s == kOk) {
        // ALG1's first call gives an upper bound: every product kept
        const size_t need = static_cast<size_t>(alg == CUSPARSE_SPGEMM_ALG3 ? 1 : spgemmDescr->numProducts) * 16 +
                            static_cast<size_t>(matA->rows + 1) * 8 + 16;
        if (!externalBuffer2) {
            *bufferSize2 = need;
        } else if (*bufferSize2 < need && alg != CUSPARSE_SPGEMM_ALG2 && alg != CUSPARSE_SPGEMM_ALG3) {
            s = CUSPARSE_STATUS_INSUFFICIENT_RESOURCES;
        } else {
            product(matA, matB, scalar(computeType, alpha), computeType, *spgemmDescr, true);
            matC->nnz = static_cast<int64_t>(spgemmDescr->ci.size());
            spgemmDescr->stage = 2;
        }
    }
    return traced("cusparseSpGEMM_compute", s);
}
cusparseStatus_t cusparseSpGEMM_copy(cusparseHandle_t handle, cusparseOperation_t opA, cusparseOperation_t opB, const void* alpha,
                                     cusparseConstSpMatDescr_t matA, cusparseConstSpMatDescr_t matB, const void* beta, cusparseSpMatDescr_t matC,
                                     cudaDataType computeType, cusparseSpGEMMAlg_t alg, cusparseSpGEMMDescr_t spgemmDescr) {
    VGRE_LIBRARY_TURN(handle ? handle->stream : nullptr, CUSPARSE_STATUS_INTERNAL_ERROR);
    VGRE_SPARSE_OPERANDS(alpha, vgre_sp::in(matA), vgre_sp::in(matB), beta, vgre_sp::out(matC));
    St s = spgemmCheck(handle, opA, opB, matA, matB, matC, computeType, alg, spgemmDescr, false);
    if (s == kOk && (!alpha || !beta || spgemmDescr->stage < 2 || spgemmDescr->reuse)) s = kBad;
    if (s == kOk && (!matC->offsets || (!spgemmDescr->ci.empty() && (!matC->indices || !matC->values)))) s = kBad;
    if (s == kOk) {
        // C' = alpha op(A) op(B) + beta C, C on the product's pattern (its values filled by the caller when beta != 0)
        const cd b = scalar(computeType, beta);
        writePattern(*spgemmDescr, matC);
        for (size_t q = 0; q < spgemmDescr->ci.size(); ++q) {
            const cd old = b == cd(0) ? cd(0) : ld(matC->type, matC->values, static_cast<int64_t>(q));
            st(matC->type, matC->values, static_cast<int64_t>(q), roundTo(computeType, spgemmDescr->val[q] + b * old));
        }
        matC->nnz = static_cast<int64_t>(spgemmDescr->ci.size());
    }
    return traced("cusparseSpGEMM_copy", s);
}
// the reuse workflow: the structure once (workEstimation, nnz, copy), the values as often as wanted (compute)
cusparseStatus_t cusparseSpGEMMreuse_workEstimation(cusparseHandle_t handle, cusparseOperation_t opA, cusparseOperation_t opB,
                                                    cusparseConstSpMatDescr_t matA, cusparseConstSpMatDescr_t matB, cusparseSpMatDescr_t matC,
                                                    cusparseSpGEMMAlg_t alg, cusparseSpGEMMDescr_t spgemmDescr, size_t* bufferSize1,
                                                    void* externalBuffer1) {
    VGRE_LIBRARY_TURN(handle ? handle->stream : nullptr, CUSPARSE_STATUS_INTERNAL_ERROR);
    VGRE_SPARSE_OPERANDS(vgre_sp::in(matA), vgre_sp::in(matB), vgre_sp::in(matC), bufferSize1, externalBuffer1);
    St s = spgemmCheck(handle, opA, opB, matA, matB, matC, matC ? matC->type : CUDA_R_32F, alg, spgemmDescr, true);
    if (s == kNo && matA && matB && matC && spgemmReuseTypes(matA->type, matB->type, matC->type, CUDA_R_32F)) s = kOk;   // mixed: compute given later
    if (s == kOk && !bufferSize1) s = kBad;
    if (s == kOk) {
        const size_t need = static_cast<size_t>(matA->rows + 1) * 8 + 16;
        if (!externalBuffer1) {
            *bufferSize1 = need;
        } else if (*bufferSize1 < need) {
            s = CUSPARSE_STATUS_INSUFFICIENT_RESOURCES;
        } else {
            product(matA, matB, 0, CUDA_R_64F, *spgemmDescr, false);
            if (spgemmDescr->numProducts > INT32_MAX) s = CUSPARSE_STATUS_INSUFFICIENT_RESOURCES;
            spgemmDescr->reuse = true;
            spgemmDescr->stage = 1;
        }
    }
    return traced("cusparseSpGEMMreuse_workEstimation", s);
}
cusparseStatus_t cusparseSpGEMMreuse_nnz(cusparseHandle_t handle, cusparseOperation_t opA, cusparseOperation_t opB, cusparseConstSpMatDescr_t matA,
                                         cusparseConstSpMatDescr_t matB, cusparseSpMatDescr_t matC, cusparseSpGEMMAlg_t alg,
                                         cusparseSpGEMMDescr_t spgemmDescr, size_t* bufferSize2, void* externalBuffer2, size_t* bufferSize3,
                                         void* externalBuffer3, size_t* bufferSize4, void* externalBuffer4) {
    VGRE_LIBRARY_TURN(handle ? handle->stream : nullptr, CUSPARSE_STATUS_INTERNAL_ERROR);
    VGRE_SPARSE_OPERANDS(vgre_sp::in(matA), vgre_sp::in(matB), vgre_sp::in(matC), bufferSize2, externalBuffer2, bufferSize3, externalBuffer3,
                         bufferSize4, externalBuffer4);
    St s = spgemmCheck(handle, opA, opB, matA, matB, matC, matC ? matC->type : CUDA_R_32F, alg, spgemmDescr, true);
    if (s == kNo && matA && matB && matC && spgemmReuseTypes(matA->type, matB->type, matC->type, CUDA_R_32F)) s = kOk;
    if (s == kOk && (!bufferSize2 || !bufferSize3 || !bufferSize4 || spgemmDescr->stage < 1 || !spgemmDescr->reuse)) s = kBad;
    if (s == kOk) {
        const size_t need = static_cast<size_t>(spgemmDescr->numProducts) * 8 + static_cast<size_t>(matA->rows + 1) * 8 + 16;
        if (!externalBuffer2 || !externalBuffer3 || !externalBuffer4) {
            *bufferSize2 = *bufferSize3 = *bufferSize4 = need;
        } else if (*bufferSize2 < need || *bufferSize3 < need || *bufferSize4 < need) {
            s = CUSPARSE_STATUS_INSUFFICIENT_RESOURCES;
        } else {
            product(matA, matB, 0, CUDA_R_64F, *spgemmDescr, false);
            matC->nnz = static_cast<int64_t>(spgemmDescr->ci.size());
            spgemmDescr->stage = 2;
        }
    }
    return traced("cusparseSpGEMMreuse_nnz", s);
}
cusparseStatus_t cusparseSpGEMMreuse_copy(cusparseHandle_t handle, cusparseOperation_t opA, cusparseOperation_t opB, cusparseConstSpMatDescr_t matA,
                                          cusparseConstSpMatDescr_t matB, cusparseSpMatDescr_t matC, cusparseSpGEMMAlg_t alg,
                                          cusparseSpGEMMDescr_t spgemmDescr, size_t* bufferSize5, void* externalBuffer5) {
    VGRE_LIBRARY_TURN(handle ? handle->stream : nullptr, CUSPARSE_STATUS_INTERNAL_ERROR);
    VGRE_SPARSE_OPERANDS(vgre_sp::in(matA), vgre_sp::in(matB), vgre_sp::out(matC), bufferSize5, externalBuffer5);
    St s = spgemmCheck(handle, opA, opB, matA, matB, matC, matC ? matC->type : CUDA_R_32F, alg, spgemmDescr, true);
    if (s == kNo && matA && matB && matC && spgemmReuseTypes(matA->type, matB->type, matC->type, CUDA_R_32F)) s = kOk;
    if (s == kOk && (!bufferSize5 || spgemmDescr->stage < 2 || !spgemmDescr->reuse)) s = kBad;
    if (s == kOk) {
        const size_t need = static_cast<size_t>(spgemmDescr->ci.size() + 1) * 8 + 16;
        if (!externalBuffer5) {
            *bufferSize5 = need;
        } else if (*bufferSize5 < need) {
            s = CUSPARSE_STATUS_INSUFFICIENT_RESOURCES;
        } else if (!matC->offsets || (!spgemmDescr->ci.empty() && !matC->indices)) {
            s = kBad;
        } else {
            writePattern(*spgemmDescr, matC);   // sorted by column within each row
            spgemmDescr->stage = 3;
        }
    }
    return traced("cusparseSpGEMMreuse_copy", s);
}
cusparseStatus_t cusparseSpGEMMreuse_compute(cusparseHandle_t handle, cusparseOperation_t opA, cusparseOperation_t opB, const void* alpha,
                                             cusparseConstSpMatDescr_t matA, cusparseConstSpMatDescr_t matB, const void* beta,
                                             cusparseSpMatDescr_t matC, cudaDataType computeType, cusparseSpGEMMAlg_t alg,
                                             cusparseSpGEMMDescr_t spgemmDescr) {
    VGRE_LIBRARY_TURN(handle ? handle->stream : nullptr, CUSPARSE_STATUS_INTERNAL_ERROR);
    VGRE_SPARSE_OPERANDS(alpha, vgre_sp::in(matA), vgre_sp::in(matB), beta, vgre_sp::out(matC));
    St s = spgemmCheck(handle, opA, opB, matA, matB, matC, computeType, alg, spgemmDescr, true);
    if (s == kOk && (!alpha || !beta || spgemmDescr->stage < 3 || !spgemmDescr->reuse)) s = kBad;
    if (s == kOk && !spgemmDescr->ci.empty() && !matC->values) s = kBad;
    if (s == kOk) {
        // new values of A and B on the patterns given to the structure calls
        cusparseSpGEMMDescr fresh;
        product(matA, matB, scalar(computeType, alpha), computeType, fresh, true);
        if (fresh.rp != spgemmDescr->rp || fresh.ci != spgemmDescr->ci) {
            s = kBad;
        } else {
            const cd b = scalar(computeType, beta);
            for (size_t q = 0; q < fresh.ci.size(); ++q) {
                const cd old = b == cd(0) ? cd(0) : ld(matC->type, matC->values, static_cast<int64_t>(q));
                st(matC->type, matC->values, static_cast<int64_t>(q), roundTo(computeType, fresh.val[q] + b * old));
            }
        }
    }
    return traced("cusparseSpGEMMreuse_compute", s);
}

// ── sparse <-> dense ────────────────────────────────────────────────────────
static St s2dCheck(cusparseHandle_t h, const cusparseSpMatDescr* A, const cusparseDnMatDescr* B, cusparseSparseToDenseAlg_t alg) {
    if (!h) return kNoInit;
    if (!A || !B) return kNoInit;
    if (alg != CUSPARSE_SPARSETODENSE_ALG_DEFAULT) return kBad;
    if (A->format != CUSPARSE_FORMAT_CSR && A->format != CUSPARSE_FORMAT_CSC && A->format != CUSPARSE_FORMAT_COO) return kNo;
    if (A->type != B->type || !convertType(A->type)) return kNo;
    if (A->rows != B->rows || A->cols != B->cols || !spMatReady(A) || (A->rows * A->cols != 0 && !B->values)) return kBad;
    return kOk;
}
cusparseStatus_t cusparseSparseToDense_bufferSize(cusparseHandle_t handle, cusparseConstSpMatDescr_t matA, cusparseDnMatDescr_t matB,
                                                  cusparseSparseToDenseAlg_t alg, size_t* bufferSize) {
    VGRE_SPARSE_OPERANDS(vgre_sp::in(matA), vgre_sp::in(matB), bufferSize);
    St s = s2dCheck(handle, matA, matB, alg);
    if (s == kOk && !bufferSize) s = kBad;
    if (s == kOk) *bufferSize = 0;
    return traced("cusparseSparseToDense_bufferSize", s);
}
cusparseStatus_t cusparseSparseToDense(cusparseHandle_t handle, cusparseConstSpMatDescr_t matA, cusparseDnMatDescr_t matB,
                                       cusparseSparseToDenseAlg_t alg, void* externalBuffer) {
    VGRE_SPARSE_CALL(cusparseSparseToDense, handle, matA, matB, alg, externalBuffer);
    VGRE_SPARSE_OPERANDS(vgre_sp::in(matA), vgre_sp::out(matB), externalBuffer);
    St s = s2dCheck(handle, matA, matB, alg);
    if (s == kOk) {
        for (int64_t i = 0; i < matB->rows; ++i)
            for (int64_t j = 0; j < matB->cols; ++j) st(matB->type, matB->values, dnAt(*matB, i, j, 0), cd(0));
        // duplicates sum, as a dense matrix of the stored entries
        forEachEntry(*matA, 0, [&](int64_t i, int64_t j, int64_t k) {
            const int64_t at = dnAt(*matB, i, j, 0);
            st(matB->type, matB->values, at, ld(matB->type, matB->values, at) + ld(matA->type, matA->values, k));
        });
    }
    return traced("cusparseSparseToDense", s);
}
static St d2sCheck(cusparseHandle_t h, const cusparseDnMatDescr* A, const cusparseSpMatDescr* B, cusparseDenseToSparseAlg_t alg) {
    if (!h) return kNoInit;
    if (!A || !B) return kNoInit;
    if (alg != CUSPARSE_DENSETOSPARSE_ALG_DEFAULT) return kBad;
    if (B->format != CUSPARSE_FORMAT_CSR && B->format != CUSPARSE_FORMAT_CSC && B->format != CUSPARSE_FORMAT_COO &&
        B->format != CUSPARSE_FORMAT_BLOCKED_ELL)
        return kNo;
    if (A->type != B->type || !convertType(A->type)) return kNo;
    if (A->rows != B->rows || A->cols != B->cols || (A->rows * A->cols != 0 && !A->values)) return kBad;
    return kOk;
}
cusparseStatus_t cusparseDenseToSparse_bufferSize(cusparseHandle_t handle, cusparseConstDnMatDescr_t matA, cusparseSpMatDescr_t matB,
                                                  cusparseDenseToSparseAlg_t alg, size_t* bufferSize) {
    VGRE_SPARSE_OPERANDS(vgre_sp::in(matA), vgre_sp::in(matB), bufferSize);
    St s = d2sCheck(handle, matA, matB, alg);
    if (s == kOk && !bufferSize) s = kBad;
    if (s == kOk) *bufferSize = static_cast<size_t>(std::max(matA->rows, matA->cols) + 1) * 8;
    return traced("cusparseDenseToSparse_bufferSize", s);
}
cusparseStatus_t cusparseDenseToSparse_analysis(cusparseHandle_t handle, cusparseConstDnMatDescr_t matA, cusparseSpMatDescr_t matB,
                                                cusparseDenseToSparseAlg_t alg, void* externalBuffer) {
    VGRE_LIBRARY_TURN(handle ? handle->stream : nullptr, CUSPARSE_STATUS_INTERNAL_ERROR);
    VGRE_SPARSE_OPERANDS(vgre_sp::in(matA), vgre_sp::out(matB), externalBuffer);
    St s = d2sCheck(handle, matA, matB, alg);
    if (s == kOk && !externalBuffer) s = kBad;
    if (s == kOk && matB->format != CUSPARSE_FORMAT_BLOCKED_ELL) {
        // the nonzeros' count; CSR / CSC also get their offsets now
        const bool csc = matB->format == CUSPARSE_FORMAT_CSC;
        const int64_t outer = csc ? matA->cols : matA->rows, inner = csc ? matA->rows : matA->cols;
        const int64_t base = matB->base == CUSPARSE_INDEX_BASE_ONE ? 1 : 0;
        int64_t nnz = 0;
        if (matB->format != CUSPARSE_FORMAT_COO && !matB->offsets && outer) return traced("cusparseDenseToSparse_analysis", kBad);
        for (int64_t o = 0; o < outer; ++o) {
            if (matB->format != CUSPARSE_FORMAT_COO) setIdx(matB->offsets, matB->offType == CUSPARSE_INDEX_64I, o, nnz + base);
            for (int64_t q = 0; q < inner; ++q)
                if (ld(matA->type, matA->values, csc ? dnAt(*matA, q, o, 0) : dnAt(*matA, o, q, 0)) != cd(0)) ++nnz;
        }
        if (matB->format != CUSPARSE_FORMAT_COO && matB->offsets) setIdx(matB->offsets, matB->offType == CUSPARSE_INDEX_64I, outer, nnz + base);
        matB->nnz = nnz;
    }
    return traced("cusparseDenseToSparse_analysis", s);
}
cusparseStatus_t cusparseDenseToSparse_convert(cusparseHandle_t handle, cusparseConstDnMatDescr_t matA, cusparseSpMatDescr_t matB,
                                               cusparseDenseToSparseAlg_t alg, void* externalBuffer) {
    VGRE_SPARSE_CALL(cusparseDenseToSparse_convert, handle, matA, matB, alg, externalBuffer);
    VGRE_SPARSE_OPERANDS(vgre_sp::in(matA), vgre_sp::out(matB), externalBuffer);
    St s = d2sCheck(handle, matA, matB, alg);
    if (s == kOk && !externalBuffer) s = kBad;
    if (s != kOk) return traced("cusparseDenseToSparse_convert", s);
    const int64_t base = matB->base == CUSPARSE_INDEX_BASE_ONE ? 1 : 0;
    const bool wideI = matB->idxType == CUSPARSE_INDEX_64I, wideO = matB->offType == CUSPARSE_INDEX_64I;
    if (matB->format == CUSPARSE_FORMAT_BLOCKED_ELL) {
        // each block row's nonzero blocks in column order, the rest of its slots empty (-1)
        const int64_t bs = matB->ellBlock, slots = bs ? matB->ellCols / bs : 0, mb = bs ? matA->rows / bs : 0, nb = bs ? matA->cols / bs : 0;
        if (slots && (!matB->indices || !matB->values)) return traced("cusparseDenseToSparse_convert", kBad);
        for (int64_t I = 0; I < mb; ++I) {
            int64_t used = 0;
            for (int64_t J = 0; J < nb; ++J) {
                bool any = false;
                for (int64_t r = 0; r < bs && !any; ++r)
                    for (int64_t c = 0; c < bs && !any; ++c) any = ld(matA->type, matA->values, dnAt(*matA, I * bs + r, J * bs + c, 0)) != cd(0);
                if (!any) continue;
                if (used == slots) return traced("cusparseDenseToSparse_convert", kBad);   // more nonzero blocks than ellCols holds
                setIdx(matB->indices, wideI, I * slots + used, J + base);
                for (int64_t r = 0; r < bs; ++r)
                    for (int64_t c = 0; c < bs; ++c)
                        copyElem(matA->type, matA->values, dnAt(*matA, I * bs + r, J * bs + c, 0), matB->values,
                                 (I * bs + r) * matB->ellCols + used * bs + c);
                ++used;
            }
            for (; used < slots; ++used) {
                setIdx(matB->indices, wideI, I * slots + used, -1);
                for (int64_t r = 0; r < bs; ++r)
                    for (int64_t c = 0; c < bs; ++c) st(matB->type, matB->values, (I * bs + r) * matB->ellCols + used * bs + c, cd(0));
            }
        }
        return traced("cusparseDenseToSparse_convert", kOk);
    }
    const bool csc = matB->format == CUSPARSE_FORMAT_CSC;
    const int64_t outer = csc ? matA->cols : matA->rows, inner = csc ? matA->rows : matA->cols;
    if (matB->nnz && (!matB->indices || !matB->values || !matB->offsets)) return traced("cusparseDenseToSparse_convert", kBad);
    int64_t q = 0;
    for (int64_t o = 0; o < outer; ++o) {
        if (matB->format != CUSPARSE_FORMAT_COO && matB->offsets) setIdx(matB->offsets, wideO, o, q + base);
        for (int64_t p = 0; p < inner; ++p) {
            const int64_t at = csc ? dnAt(*matA, p, o, 0) : dnAt(*matA, o, p, 0);
            if (ld(matA->type, matA->values, at) == cd(0)) continue;
            if (q >= matB->nnz) return traced("cusparseDenseToSparse_convert", kBad);   // analysis not run on this matrix
            if (matB->format == CUSPARSE_FORMAT_COO) {
                setIdx(matB->offsets, wideO, q, o + base);
                setIdx(matB->indices, wideI, q, p + base);
            } else {
                setIdx(matB->indices, wideI, q, p + base);
            }
            copyElem(matA->type, matA->values, at, matB->values, q);
            ++q;
        }
    }
    if (matB->format != CUSPARSE_FORMAT_COO && matB->offsets) setIdx(matB->offsets, wideO, outer, q + base);
    return traced("cusparseDenseToSparse_convert", q == matB->nnz ? kOk : kBad);
}

// ── CSR to CSC (any value type) ─────────────────────────────────────────────
static St csr2cscCheck(cusparseHandle_t h, int m, int n, int nnz, const void* csrVal, const int* rp, const int* ci, void* cscVal, int* cp,
                       int* ri, cudaDataType t, cusparseAction_t act, cusparseIndexBase_t base, cusparseCsr2CscAlg_t alg) {
    if (!h) return kNoInit;
    if (m < 0 || n < 0 || nnz < 0 || !validBase(base) || (act != CUSPARSE_ACTION_SYMBOLIC && act != CUSPARSE_ACTION_NUMERIC)) return kBad;
    if (alg != CUSPARSE_CSR2CSC_ALG1 && alg != CUSPARSE_CSR2CSC_ALG_DEFAULT) return kBad;
    if (!knownValueType(t)) return kNo;
    if ((m && !rp) || (n && !cp) || (nnz && (!ci || !ri))) return kBad;
    if (act == CUSPARSE_ACTION_NUMERIC && nnz && (!csrVal || !cscVal)) return kBad;
    return kOk;
}
cusparseStatus_t cusparseCsr2cscEx2_bufferSize(cusparseHandle_t handle, int m, int n, int nnz, const void* csrVal, const int* csrRowPtr,
                                               const int* csrColInd, void* cscVal, int* cscColPtr, int* cscRowInd, cudaDataType valType,
                                               cusparseAction_t copyValues, cusparseIndexBase_t idxBase, cusparseCsr2CscAlg_t alg,
                                               size_t* bufferSize) {
    VGRE_HOST_ARGS(csrVal, csrRowPtr, csrColInd, cscVal, cscColPtr, cscRowInd, bufferSize);
    St s = csr2cscCheck(handle, m, n, nnz, csrVal, csrRowPtr, csrColInd, cscVal, cscColPtr, cscRowInd, valType, copyValues, idxBase, alg);
    if (s == kOk && !bufferSize) s = kBad;
    if (s == kOk) *bufferSize = static_cast<size_t>(n + 1) * sizeof(int) + 16;
    return s;
}
cusparseStatus_t cusparseCsr2cscEx2(cusparseHandle_t handle, int m, int n, int nnz, const void* csrVal, const int* csrRowPtr, const int* csrColInd,
                                    void* cscVal, int* cscColPtr, int* cscRowInd, cudaDataType valType, cusparseAction_t copyValues,
                                    cusparseIndexBase_t idxBase, cusparseCsr2CscAlg_t alg, void* buffer) {
    VGRE_SPARSE_CALL(cusparseCsr2cscEx2, handle, m, n, nnz, csrVal, csrRowPtr, csrColInd, cscVal, cscColPtr,
        cscRowInd, valType, copyValues, idxBase, alg, buffer);
    VGRE_HOST_ARGS(csrVal, csrRowPtr, csrColInd, cscVal, cscColPtr, cscRowInd, buffer);
    St s = csr2cscCheck(handle, m, n, nnz, csrVal, csrRowPtr, csrColInd, cscVal, cscColPtr, cscRowInd, valType, copyValues, idxBase, alg);
    if (s == kOk && !buffer) s = kBad;
    if (s != kOk) return s;
    const int b = idxBase == CUSPARSE_INDEX_BASE_ONE ? 1 : 0;
    std::vector<int> count(static_cast<size_t>(n) + 1, 0);
    for (int q = 0; q < nnz; ++q) ++count[static_cast<size_t>(csrColInd[q] - b) + 1];
    for (int j = 0; j < n; ++j) count[static_cast<size_t>(j) + 1] += count[static_cast<size_t>(j)];
    for (int j = 0; j <= n; ++j) cscColPtr[j] = count[static_cast<size_t>(j)] + b;
    // rows visited in order: each column's row indices come out sorted
    for (int i = 0; i < m; ++i)
        for (int q = csrRowPtr[i] - b; q < csrRowPtr[i + 1] - b; ++q) {
            const int p = count[static_cast<size_t>(csrColInd[q] - b)]++;
            cscRowInd[p] = i + b;
            if (copyValues == CUSPARSE_ACTION_NUMERIC) copyElem(valType, csrVal, q, cscVal, p);
        }
    return kOk;
}

}  // extern "C"
