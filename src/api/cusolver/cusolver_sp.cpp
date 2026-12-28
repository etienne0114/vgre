// cuSolverSP on NVIDIA's signatures (cusolverSp.h): the handle, the sparse direct solves over the
// in-tree Gilbert-Peierls LU (sparse_lu.cpp) and the shift-inverse eigenvalue iteration.

#include "vgre/core/device_residency.h"
#include "vgre/api/cusolver_shim.h"
#include "vgre/api/cusparse_shim.h"
#include "la_dense.h"
#include "sparse_lu.h"

#include <cmath>
#include <vector>

struct cusolverSpContext {
    cudaStream_t stream = nullptr;
};

namespace {
using vgre_la::idx;
// A's CSR with 0-based indices (the descriptor's base), or false when it is malformed
bool csr0(int m, int n, int nnz, const cusparseMatDescr_t descr, const int* rowPtr, const int* colInd, std::vector<int>& rp,
          std::vector<int>& ci) {
    if (!descr || !rowPtr || !colInd || m < 0 || nnz < 0) return false;
    const int base = cusparseGetMatIndexBase(descr) == CUSPARSE_INDEX_BASE_ONE ? 1 : 0;
    if (rowPtr[m] - rowPtr[0] != nnz) return false;
    rp.resize(static_cast<size_t>(m) + 1);
    ci.resize(static_cast<size_t>(nnz));
    for (int r = 0; r <= m; ++r) rp[r] = rowPtr[r] - rowPtr[0];
    for (int q = 0; q < nnz; ++q) {
        ci[q] = colInd[q] - base;
        if (ci[q] < 0 || ci[q] >= n) return false;
    }
    return true;
}
template <class T> cusolverStatus_t solve(cusolverSpHandle_t h, int m, int nnz, const cusparseMatDescr_t descr, const T* val,
                                          const int* rowPtr, const int* colInd, const T* b, T tol, int reorder, T* x, int* singularity,
                                          vgre::cusolver_sparse::Pivoting piv) {
    if (!h) return CUSOLVER_STATUS_NOT_INITIALIZED;
    std::vector<int> rp, ci;
    if (!val || !b || !x || !singularity || tol < T(0) || reorder < 0 || reorder > 3 || !csr0(m, m, nnz, descr, rowPtr, colInd, rp, ci))
        return CUSOLVER_STATUS_INVALID_VALUE;
    if (cusparseGetMatType(descr) != CUSPARSE_MATRIX_TYPE_GENERAL) return CUSOLVER_STATUS_MATRIX_TYPE_NOT_SUPPORTED;
    *singularity = m == 0 ? -1 : vgre::cusolver_sparse::solveCsr<T>(m, val, rp.data(), ci.data(), b, tol, reorder, piv, x);
    return CUSOLVER_STATUS_SUCCESS;
}
// shift-inverse power iteration: the eigenvalue of A closest to mu0 and its eigenvector
template <class T> cusolverStatus_t eigvsi(cusolverSpHandle_t h, int m, int nnz, const cusparseMatDescr_t descr, const T* val,
                                           const int* rowPtr, const int* colInd, T mu0, const T* x0, int maxite, T eps, T* mu, T* x) {
    if (!h) return CUSOLVER_STATUS_NOT_INITIALIZED;
    std::vector<int> rp, ci;
    if (!val || !x0 || !mu || !x || maxite < 0 || !csr0(m, m, nnz, descr, rowPtr, colInd, rp, ci)) return CUSOLVER_STATUS_INVALID_VALUE;
    if (cusparseGetMatType(descr) != CUSPARSE_MATRIX_TYPE_GENERAL) return CUSOLVER_STATUS_MATRIX_TYPE_NOT_SUPPORTED;
    std::vector<T> S(static_cast<size_t>(m) * m, T(0));   // A - mu0 I, factored
    for (int r = 0; r < m; ++r)
        for (int q = rp[r]; q < rp[r + 1]; ++q) S[r + static_cast<size_t>(ci[q]) * m] += val[q];
    for (int i = 0; i < m; ++i) S[i + static_cast<size_t>(i) * m] -= mu0;
    std::vector<int> piv(static_cast<size_t>(std::max(m, 1)));
    std::vector<T> v(x0, x0 + m);
    T nv = vgre_la::nrm2(m, v.data());
    if (nv > T(0))
        for (auto& e : v) e /= nv;
    T cur = mu0;
    if (vgre_la::getrf(m, m, S.data(), m, piv.data()) == 0) {   // singular: mu0 is an eigenvalue
        for (int it = 0; it < std::max(1, maxite); ++it) {
            std::vector<T> y = v;
            vgre_la::getrs(0, m, 1, S.data(), m, piv.data(), y.data(), m);
            T vy = 0;
            for (int i = 0; i < m; ++i) vy += v[i] * y[i];
            const T ny = vgre_la::nrm2(m, y.data());
            if (!(ny > T(0))) break;
            for (int i = 0; i < m; ++i) v[i] = y[i] / ny;
            const T next = vy != T(0) ? mu0 + T(1) / vy : cur;
            const bool done = std::fabs(next - cur) <= eps * std::max(T(1), std::fabs(next));
            cur = next;
            if (done) break;
        }
    }
    *mu = cur;
    for (int i = 0; i < m; ++i) x[i] = v[i];
    return CUSOLVER_STATUS_SUCCESS;
}
}   // namespace

extern "C" {

cusolverStatus_t cusolverSpCreate(cusolverSpHandle_t* handle) {
    VGRE_HOST_ACCESS();
    if (!handle) return CUSOLVER_STATUS_INVALID_VALUE;
    *handle = new cusolverSpContext();
    return CUSOLVER_STATUS_SUCCESS;
}
cusolverStatus_t cusolverSpDestroy(cusolverSpHandle_t handle) {
    VGRE_HOST_ACCESS();
    if (!handle) return CUSOLVER_STATUS_NOT_INITIALIZED;
    delete handle;
    return CUSOLVER_STATUS_SUCCESS;
}
cusolverStatus_t cusolverSpSetStream(cusolverSpHandle_t handle, cudaStream_t streamId) {
    VGRE_HOST_ACCESS();
    if (!handle) return CUSOLVER_STATUS_NOT_INITIALIZED;
    handle->stream = streamId;
    return CUSOLVER_STATUS_SUCCESS;
}
cusolverStatus_t cusolverSpGetStream(cusolverSpHandle_t handle, cudaStream_t* streamId) {
    VGRE_HOST_ACCESS();
    if (!handle) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (!streamId) return CUSOLVER_STATUS_INVALID_VALUE;
    *streamId = handle->stream;
    return CUSOLVER_STATUS_SUCCESS;
}

cusolverStatus_t cusolverSpScsrlsvluHost(cusolverSpHandle_t handle, int n, int nnzA, const cusparseMatDescr_t descrA, const float* csrValA,
                                         const int* csrRowPtrA, const int* csrColIndA, const float* b, float tol, int reorder, float* x,
                                         int* singularity) {
    VGRE_HOST_ARGS(csrValA, csrRowPtrA, csrColIndA, b, x, singularity);
    return solve(handle, n, nnzA, descrA, csrValA, csrRowPtrA, csrColIndA, b, tol, reorder, x, singularity,
                 vgre::cusolver_sparse::Pivoting::Partial);
}
cusolverStatus_t cusolverSpDcsrlsvluHost(cusolverSpHandle_t handle, int n, int nnzA, const cusparseMatDescr_t descrA, const double* csrValA,
                                         const int* csrRowPtrA, const int* csrColIndA, const double* b, double tol, int reorder, double* x,
                                         int* singularity) {
    VGRE_HOST_ARGS(csrValA, csrRowPtrA, csrColIndA, b, x, singularity);
    return solve(handle, n, nnzA, descrA, csrValA, csrRowPtrA, csrColIndA, b, tol, reorder, x, singularity,
                 vgre::cusolver_sparse::Pivoting::Partial);
}
cusolverStatus_t cusolverSpScsrlsvchol(cusolverSpHandle_t handle, int m, int nnz, const cusparseMatDescr_t descrA, const float* csrVal,
                                       const int* csrRowPtr, const int* csrColInd, const float* b, float tol, int reorder, float* x,
                                       int* singularity) {
    VGRE_HOST_ARGS(csrVal, csrRowPtr, csrColInd, b, x, singularity);
    return solve(handle, m, nnz, descrA, csrVal, csrRowPtr, csrColInd, b, tol, reorder, x, singularity,
                 vgre::cusolver_sparse::Pivoting::Diagonal);
}
cusolverStatus_t cusolverSpDcsrlsvchol(cusolverSpHandle_t handle, int m, int nnz, const cusparseMatDescr_t descrA, const double* csrVal,
                                       const int* csrRowPtr, const int* csrColInd, const double* b, double tol, int reorder, double* x,
                                       int* singularity) {
    VGRE_HOST_ARGS(csrVal, csrRowPtr, csrColInd, b, x, singularity);
    return solve(handle, m, nnz, descrA, csrVal, csrRowPtr, csrColInd, b, tol, reorder, x, singularity,
                 vgre::cusolver_sparse::Pivoting::Diagonal);
}
cusolverStatus_t cusolverSpScsrlsvcholHost(cusolverSpHandle_t handle, int m, int nnz, const cusparseMatDescr_t descrA, const float* csrVal,
                                           const int* csrRowPtr, const int* csrColInd, const float* b, float tol, int reorder, float* x,
                                           int* singularity) {
    VGRE_HOST_ARGS(csrVal, csrRowPtr, csrColInd, b, x, singularity);
    return solve(handle, m, nnz, descrA, csrVal, csrRowPtr, csrColInd, b, tol, reorder, x, singularity,
                 vgre::cusolver_sparse::Pivoting::Diagonal);
}
cusolverStatus_t cusolverSpDcsrlsvcholHost(cusolverSpHandle_t handle, int m, int nnz, const cusparseMatDescr_t descrA, const double* csrVal,
                                           const int* csrRowPtr, const int* csrColInd, const double* b, double tol, int reorder, double* x,
                                           int* singularity) {
    VGRE_HOST_ARGS(csrVal, csrRowPtr, csrColInd, b, x, singularity);
    return solve(handle, m, nnz, descrA, csrVal, csrRowPtr, csrColInd, b, tol, reorder, x, singularity,
                 vgre::cusolver_sparse::Pivoting::Diagonal);
}
cusolverStatus_t cusolverSpScsreigvsi(cusolverSpHandle_t handle, int m, int nnz, const cusparseMatDescr_t descrA, const float* csrValA,
                                      const int* csrRowPtrA, const int* csrColIndA, float mu0, const float* x0, int maxite, float eps,
                                      float* mu, float* x) {
    VGRE_HOST_ARGS(csrValA, csrRowPtrA, csrColIndA, x0, mu, x);
    return eigvsi(handle, m, nnz, descrA, csrValA, csrRowPtrA, csrColIndA, mu0, x0, maxite, eps, mu, x);
}
cusolverStatus_t cusolverSpDcsreigvsi(cusolverSpHandle_t handle, int m, int nnz, const cusparseMatDescr_t descrA, const double* csrValA,
                                      const int* csrRowPtrA, const int* csrColIndA, double mu0, const double* x0, int maxite, double eps,
                                      double* mu, double* x) {
    VGRE_HOST_ARGS(csrValA, csrRowPtrA, csrColIndA, x0, mu, x);
    return eigvsi(handle, m, nnz, descrA, csrValA, csrRowPtrA, csrColIndA, mu0, x0, maxite, eps, mu, x);
}

}   // extern "C"
