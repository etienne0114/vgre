// What cuSolverSP's two sources share: the handle, the QR info object (the batched QR's
// analysis and the low-level QR's state, as NVIDIA's csrqrInfo_t serves both), the low-level
// API's state, and the argument checks every call makes.
#pragma once

#include "vgre/api/library_call.h"
#include "vgre/api/cusolver_shim.h"
#include "../cusparse/cusparse_internal.h"   // cusparseMatDescr, which a recorded call copies
#include "sp_engine.h"

#include <algorithm>
#include <complex>
#include <iterator>
#include <memory>
#include <vector>

namespace vgre_spll {
// A low-level factorization's state: the analyzed pattern (0-based), the size its symbolic
// analysis predicts, then (QR) the matrix set up with its shift, then the factors, typed by
// the element type of the call that made them.
enum Stage { kCreated = 0, kAnalyzed = 1, kSetup = 2, kFactored = 3 };
struct LowState {
    int stage = kCreated;
    int m = 0, n = 0, nnz = 0;
    std::vector<int> rp, ci;
    size_t symbolicNnz = 0;    // L (Cholesky), R (QR), a bound on L + U (LU)
    int type = -1;             // the element type of the matrix / factors held
    std::shared_ptr<void> matrix;   // QR: the set-up Csr<T>
    std::shared_ptr<void> factors;  // Lu<T> / Chol<T> / Qr<T>
    std::vector<unsigned char> mu;  // QR: the shift (a T)
};
}  // namespace vgre_spll

struct cusolverSpContext {
    cudaStream_t stream = nullptr;
};
// the batched QR's analysis and size query, and the low-level device QR
struct csrqrInfo {
    bool analyzed = false;
    int m = 0, n = 0, nnz = 0;
    std::vector<int> rp, ci;   // the analyzed pattern (0-based)
    size_t nnzR = 0;           // R's nonzeros from the symbolic merge
    int maxBatch = 0;          // set by csrqrBufferInfoBatched
    vgre_spll::LowState low;   // cusolverSpXcsrqrAnalysis and the calls after it
};

VGRE_COPIED_ARGUMENT(cusolverSpContext);
VGRE_SHARED_ARGUMENT(csrqrInfo);
VGRE_SHARED_ARGUMENT(csrcholInfo);
#ifndef VGRE_SOLVER_CALL   // the place of a call on its handle's stream (vgre/api/library_call.h)
#define VGRE_SOLVER_CALL(function, handle, ...)                                                           \
    VGRE_LIBRARY_CALL(handle ? handle->stream : nullptr, CUSOLVER_STATUS_INTERNAL_ERROR, function, handle, __VA_ARGS__)
#endif

namespace vgre_spapi {
using vgre_la::real_t;
template <class T> using Csr = vgre_sp::Csr<T>;

// the checks every cuSolverSP call makes: handle, sizes, descriptor (index base, general type)
inline cusolverStatus_t checkDescr(cusolverSpHandle_t h, int m, int n, int nnz, const cusparseMatDescr_t d) {
    if (!h) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (m <= 0 || n <= 0 || nnz <= 0 || !d) return CUSOLVER_STATUS_INVALID_VALUE;
    const cusparseIndexBase_t b = cusparseGetMatIndexBase(d);
    if (b != CUSPARSE_INDEX_BASE_ZERO && b != CUSPARSE_INDEX_BASE_ONE) return CUSOLVER_STATUS_INVALID_VALUE;
    if (cusparseGetMatType(d) != CUSPARSE_MATRIX_TYPE_GENERAL) return CUSOLVER_STATUS_MATRIX_TYPE_NOT_SUPPORTED;
    return CUSOLVER_STATUS_SUCCESS;
}
inline int baseOf(const cusparseMatDescr_t d) { return cusparseGetMatIndexBase(d) == CUSPARSE_INDEX_BASE_ONE ? 1 : 0; }
// A's pattern 0-based, or false when the arrays are inconsistent
inline bool pattern(int m, int n, int nnz, const cusparseMatDescr_t d, const int* rowPtr, const int* colInd, std::vector<int>& rp,
                    std::vector<int>& ci) {
    if (!rowPtr || !colInd) return false;
    const int base = baseOf(d);
    if (rowPtr[m] - rowPtr[0] != nnz) return false;
    rp.resize(static_cast<size_t>(m) + 1);
    for (int r = 0; r <= m; ++r) {
        rp[static_cast<size_t>(r)] = rowPtr[r] - rowPtr[0];
        if (r > 0 && rp[static_cast<size_t>(r)] < rp[static_cast<size_t>(r) - 1]) return false;
    }
    ci.resize(static_cast<size_t>(nnz));
    for (int q = 0; q < nnz; ++q) {
        ci[static_cast<size_t>(q)] = colInd[q] - base;
        if (ci[static_cast<size_t>(q)] < 0 || ci[static_cast<size_t>(q)] >= n) return false;
    }
    return true;
}
template <class T, class C> cusolverStatus_t load(int m, int n, int nnz, const cusparseMatDescr_t d, const C* val, const int* rowPtr,
                                                  const int* colInd, Csr<T>& A) {
    if (!val || !pattern(m, n, nnz, d, rowPtr, colInd, A.rp, A.ci)) return CUSOLVER_STATUS_INVALID_VALUE;
    A.m = m;
    A.n = n;
    const T* v = reinterpret_cast<const T*>(val);
    A.v.assign(v, v + nnz);
    return CUSOLVER_STATUS_SUCCESS;
}

// the symbolic Givens merge: R's pattern size for a pattern (also the structure of the
// Cholesky factor of A^H A, which holds the fill of LU with partial pivoting: George and Ng)
inline size_t symbolicR(int m, int n, const std::vector<int>& rp, const std::vector<int>& ci) {
    std::vector<std::vector<int>> R(static_cast<size_t>(n));
    std::vector<int> row, un;
    for (int r = 0; r < m; ++r) {
        row.assign(ci.begin() + rp[static_cast<size_t>(r)], ci.begin() + rp[static_cast<size_t>(r) + 1]);
        std::sort(row.begin(), row.end());
        row.erase(std::unique(row.begin(), row.end()), row.end());
        while (!row.empty()) {
            auto& Rc = R[static_cast<size_t>(row.front())];
            if (Rc.empty()) {
                Rc = row;
                break;
            }
            un.clear();
            std::set_union(Rc.begin(), Rc.end(), row.begin(), row.end(), std::back_inserter(un));
            Rc = un;
            row.assign(un.begin() + 1, un.end());
        }
    }
    size_t s = 0;
    for (auto& r : R) s += r.size();
    return s;
}
}  // namespace vgre_spapi
