// cuSolverDN's routines over vgre_la (la_dense.h, la_eig.h): one template per family, called by
// the generated S/D/C/Z entry points (cusolver_dn_api.cpp, tools/gen_cusolver_api.py) and by
// the 64-bit X API (cusolver_dn.cpp). Argument checks and info values follow NVIDIA's
// documentation: a bad argument returns CUSOLVER_STATUS_INVALID_VALUE and sets info = -i (the
// i-th argument, not counting the handle); a NULL handle returns CUSOLVER_STATUS_NOT_INITIALIZED.
// Workspaces are accepted and not used (the engine allocates what it needs on the host).
#pragma once

#include "vgre/api/library_call.h"
#include "vgre/api/cusolver_shim.h"
#include "la_eig.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <complex>
#include <limits>
#include <vector>

struct cusolverDnContext {
    cudaStream_t stream = nullptr;
    cusolverMathMode_t math = CUSOLVER_DEFAULT_MATH;
    cusolverDeterministicMode_t det = CUSOLVER_DETERMINISTIC_RESULTS;
    cudaEmulationStrategy_t emu = CUDA_EMULATION_STRATEGY_DEFAULT;
};
// syevj / gesvdj controls and the last call's report
struct vgreJacobiParams {
    double tol = 0;   // 0: machine accuracy
    int maxSweeps = 100;
    int sort = 1;
    double residual = 0;
    int sweeps = 0;
    bool batched = false;   // the last call was a batched one (no residual / sweeps)
};
struct syevjInfo : vgreJacobiParams {};
struct gesvdjInfo : vgreJacobiParams {};

VGRE_COPIED_ARGUMENT(cusolverDnContext);
VGRE_SHARED_ARGUMENT(syevjInfo);   // the call's report goes there
VGRE_SHARED_ARGUMENT(gesvdjInfo);
VGRE_SHARED_ARGUMENT(cusolverDnParams);
VGRE_SHARED_ARGUMENT(cusolverDnIRSParams);
VGRE_SHARED_ARGUMENT(cusolverDnIRSInfos);
inline size_t vgre_dn_valueBytes(int type) { return type == CUDA_R_64F ? 8 : 4; }
#ifndef VGRE_SOLVER_CALL   // the place of a call on its handle's stream (vgre/api/library_call.h)
#define VGRE_SOLVER_CALL(function, handle, ...)                                                           \
    VGRE_LIBRARY_CALL(handle ? handle->stream : nullptr, CUSOLVER_STATUS_INTERNAL_ERROR, function, handle, __VA_ARGS__)
#endif

namespace vgre_dn {
using vgre_la::idx;
template <class T> using real_t = vgre_la::real_t<T>;
template <class T> constexpr bool kCx = vgre_la::IsCx<T>::value;

inline cusolverStatus_t invalid(int* info, int i) {
    if (info) *info = -i;
    return CUSOLVER_STATUS_INVALID_VALUE;
}
inline bool ldBad(idx ld, idx rows) { return ld < std::max<idx>(1, rows); }
inline bool fillBad(cublasFillMode_t u) { return u != CUBLAS_FILL_MODE_LOWER && u != CUBLAS_FILL_MODE_UPPER; }
inline bool jobBad(cusolverEigMode_t j) { return j != CUSOLVER_EIG_MODE_NOVECTOR && j != CUSOLVER_EIG_MODE_VECTOR; }
inline bool sideBad(cublasSideMode_t s) { return s != CUBLAS_SIDE_LEFT && s != CUBLAS_SIDE_RIGHT; }
inline bool lowerOf(cublasFillMode_t u) { return u == CUBLAS_FILL_MODE_LOWER; }
inline bool vec(cusolverEigMode_t j) { return j == CUSOLVER_EIG_MODE_VECTOR; }
// an op for a real (N, T; C means T) or complex (N, C) orthogonal / unitary factor
template <class T> bool opBad(cublasOperation_t t) {
    if (kCx<T>) return t != CUBLAS_OP_N && t != CUBLAS_OP_C;
    return t != CUBLAS_OP_N && t != CUBLAS_OP_T && t != CUBLAS_OP_C;
}
inline cusolverStatus_t setLwork(int* lwork, idx v) {
    if (!lwork) return CUSOLVER_STATUS_INVALID_VALUE;
    *lwork = static_cast<int>(std::min<idx>(std::max<idx>(v, 1), INT_MAX));
    return CUSOLVER_STATUS_SUCCESS;
}
inline void setInfo(int* info, idx v) {
    if (info) *info = static_cast<int>(v);
}
// the cuSolverDN logger (CUSOLVERDN_LOG_LEVEL / _MASK / _FILE, cusolverDnLogger*): an API-trace
// line per call, an error line for a failing status; returns st
cusolverStatus_t traced(const char* function, cusolverStatus_t st);
#define VGRE_DN_HANDLE(h) \
    if (!(h)) return CUSOLVER_STATUS_NOT_INITIALIZED

// ── Cholesky ────────────────────────────────────────────────────────────────
template <class T> cusolverStatus_t potrf_bufferSize(cusolverDnHandle_t h, cublasFillMode_t uplo, idx n, const T*, idx lda,
                                                     int* lwork) {
    VGRE_DN_HANDLE(h);
    if (fillBad(uplo) || n < 0 || ldBad(lda, n)) return CUSOLVER_STATUS_INVALID_VALUE;
    return setLwork(lwork, n);
}
template <class T> cusolverStatus_t potrf(cusolverDnHandle_t h, cublasFillMode_t uplo, idx n, T* a, idx lda, T*, int, int* info) {
    VGRE_DN_HANDLE(h);
    if (fillBad(uplo)) return invalid(info, 1);
    if (n < 0) return invalid(info, 2);
    if (ldBad(lda, n)) return invalid(info, 4);
    setInfo(info, vgre_la::potrf(lowerOf(uplo), n, a, lda));
    return CUSOLVER_STATUS_SUCCESS;
}
template <class T> cusolverStatus_t potrs(cusolverDnHandle_t h, cublasFillMode_t uplo, idx n, idx nrhs, const T* a, idx lda,
                                          T* b, idx ldb, int* info) {
    VGRE_DN_HANDLE(h);
    if (fillBad(uplo)) return invalid(info, 1);
    if (n < 0) return invalid(info, 2);
    if (nrhs < 0) return invalid(info, 3);
    if (ldBad(lda, n)) return invalid(info, 5);
    if (ldBad(ldb, n)) return invalid(info, 7);
    vgre_la::potrs(lowerOf(uplo), n, nrhs, a, lda, b, ldb);
    setInfo(info, 0);
    return CUSOLVER_STATUS_SUCCESS;
}
template <class T> cusolverStatus_t potrfBatched(cusolverDnHandle_t h, cublasFillMode_t uplo, idx n, T** A, idx lda, int* info,
                                                 idx batch) {
    VGRE_DN_HANDLE(h);
    if (fillBad(uplo)) return invalid(info, 1);
    if (n < 0) return invalid(info, 2);
    if (ldBad(lda, n)) return invalid(info, 4);
    if (batch < 0) return invalid(info, 6);
    for (idx b = 0; b < batch; ++b) info[b] = static_cast<int>(vgre_la::potrf(lowerOf(uplo), n, A[b], lda));
    return CUSOLVER_STATUS_SUCCESS;
}
template <class T> cusolverStatus_t potrsBatched(cusolverDnHandle_t h, cublasFillMode_t uplo, idx n, idx nrhs, T** A, idx lda,
                                                 T** B, idx ldb, int* info, idx batch) {
    VGRE_DN_HANDLE(h);
    if (fillBad(uplo)) return invalid(info, 1);
    if (n < 0) return invalid(info, 2);
    if (nrhs != 1) return invalid(info, 3);   // "only nrhs=1 is supported"
    if (ldBad(lda, n)) return invalid(info, 5);
    if (ldBad(ldb, n)) return invalid(info, 7);
    if (batch < 0) return invalid(info, 9);
    for (idx b = 0; b < batch; ++b) vgre_la::potrs(lowerOf(uplo), n, nrhs, A[b], lda, B[b], ldb);
    setInfo(info, 0);
    return CUSOLVER_STATUS_SUCCESS;
}
template <class T> cusolverStatus_t potri_bufferSize(cusolverDnHandle_t h, cublasFillMode_t uplo, idx n, const T* a, idx lda,
                                                     int* lwork) {
    return potrf_bufferSize<T>(h, uplo, n, a, lda, lwork);
}
template <class T> cusolverStatus_t potri(cusolverDnHandle_t h, cublasFillMode_t uplo, idx n, T* a, idx lda, T*, int, int* info) {
    VGRE_DN_HANDLE(h);
    if (fillBad(uplo)) return invalid(info, 1);
    if (n < 0) return invalid(info, 2);
    if (ldBad(lda, n)) return invalid(info, 4);
    setInfo(info, vgre_la::potri(lowerOf(uplo), n, a, lda));
    return CUSOLVER_STATUS_SUCCESS;
}
template <class T> cusolverStatus_t lauum_bufferSize(cusolverDnHandle_t h, cublasFillMode_t uplo, idx n, const T* a, idx lda,
                                                     int* lwork) {
    return potrf_bufferSize<T>(h, uplo, n, a, lda, lwork);
}
template <class T> cusolverStatus_t lauum(cusolverDnHandle_t h, cublasFillMode_t uplo, idx n, T* a, idx lda, T*, int, int* info) {
    VGRE_DN_HANDLE(h);
    if (fillBad(uplo)) return invalid(info, 1);
    if (n < 0) return invalid(info, 2);
    if (ldBad(lda, n)) return invalid(info, 4);
    vgre_la::lauum(lowerOf(uplo), n, a, lda);
    setInfo(info, 0);
    return CUSOLVER_STATUS_SUCCESS;
}
template <class T> cusolverStatus_t trtri(cusolverDnHandle_t h, cublasFillMode_t uplo, cublasDiagType_t diag, idx n, T* a, idx lda,
                                          int* info) {
    VGRE_DN_HANDLE(h);
    if (fillBad(uplo)) return invalid(info, 1);
    if (diag != CUBLAS_DIAG_NON_UNIT && diag != CUBLAS_DIAG_UNIT) return invalid(info, 2);
    if (n < 0) return invalid(info, 3);
    if (ldBad(lda, n)) return invalid(info, 6);
    setInfo(info, vgre_la::trtri(lowerOf(uplo), diag == CUBLAS_DIAG_UNIT, n, a, lda));
    return CUSOLVER_STATUS_SUCCESS;
}

// ── LU ──────────────────────────────────────────────────────────────────────
template <class T> cusolverStatus_t getrf_bufferSize(cusolverDnHandle_t h, idx m, idx n, const T*, idx lda, int* lwork) {
    VGRE_DN_HANDLE(h);
    if (m < 0 || n < 0 || ldBad(lda, m)) return CUSOLVER_STATUS_INVALID_VALUE;
    return setLwork(lwork, m * n);
}
template <class T, class I> cusolverStatus_t getrf(cusolverDnHandle_t h, idx m, idx n, T* a, idx lda, T*, I* ipiv, int* info) {
    VGRE_DN_HANDLE(h);
    if (m < 0) return invalid(info, 1);
    if (n < 0) return invalid(info, 2);
    if (ldBad(lda, m)) return invalid(info, 4);
    setInfo(info, vgre_la::getrf(m, n, a, lda, ipiv));
    return CUSOLVER_STATUS_SUCCESS;
}
template <class T, class I> cusolverStatus_t getrs(cusolverDnHandle_t h, cublasOperation_t trans, idx n, idx nrhs, const T* a,
                                                   idx lda, const I* ipiv, T* b, idx ldb, int* info) {
    VGRE_DN_HANDLE(h);
    if (trans != CUBLAS_OP_N && trans != CUBLAS_OP_T && trans != CUBLAS_OP_C) return invalid(info, 1);
    if (n < 0) return invalid(info, 2);
    if (nrhs < 0) return invalid(info, 3);
    if (ldBad(lda, n)) return invalid(info, 5);
    if (ldBad(ldb, n)) return invalid(info, 8);
    vgre_la::getrs(static_cast<int>(trans), n, nrhs, a, lda, ipiv, b, ldb);
    setInfo(info, 0);
    return CUSOLVER_STATUS_SUCCESS;
}
template <class T> cusolverStatus_t laswp(cusolverDnHandle_t h, idx n, T* a, idx lda, idx k1, idx k2, const int* ipiv, idx incx) {
    VGRE_DN_HANDLE(h);
    if (n < 0 || lda < 1 || k1 < 1 || k2 < k1 || incx == 0) return CUSOLVER_STATUS_INVALID_VALUE;
    vgre_la::laswp(n, a, lda, k1, k2, ipiv, incx);
    return CUSOLVER_STATUS_SUCCESS;
}

// ── QR and the orthogonal / unitary factors ─────────────────────────────────
template <class T> cusolverStatus_t geqrf_bufferSize(cusolverDnHandle_t h, idx m, idx n, const T*, idx lda, int* lwork) {
    VGRE_DN_HANDLE(h);
    if (m < 0 || n < 0 || ldBad(lda, m)) return CUSOLVER_STATUS_INVALID_VALUE;
    return setLwork(lwork, n);
}
template <class T> cusolverStatus_t geqrf(cusolverDnHandle_t h, idx m, idx n, T* a, idx lda, T* tau, T*, int, int* info) {
    VGRE_DN_HANDLE(h);
    if (m < 0) return invalid(info, 1);
    if (n < 0) return invalid(info, 2);
    if (ldBad(lda, m)) return invalid(info, 4);
    vgre_la::geqrf(m, n, a, lda, tau);
    setInfo(info, 0);
    return CUSOLVER_STATUS_SUCCESS;
}
inline int orgqrBad(idx m, idx n, idx k, idx lda) {
    if (m < 0) return 1;
    if (n < 0 || n > m) return 2;
    if (k < 0 || k > n) return 3;
    if (ldBad(lda, m)) return 5;
    return 0;
}
template <class T> cusolverStatus_t orgqr_bufferSize(cusolverDnHandle_t h, idx m, idx n, idx k, const T*, idx lda, const T*,
                                                     int* lwork) {
    VGRE_DN_HANDLE(h);
    if (orgqrBad(m, n, k, lda)) return CUSOLVER_STATUS_INVALID_VALUE;
    return setLwork(lwork, n);
}
template <class T> cusolverStatus_t orgqr(cusolverDnHandle_t h, idx m, idx n, idx k, T* a, idx lda, const T* tau, T*, int,
                                          int* info) {
    VGRE_DN_HANDLE(h);
    if (const int bad = orgqrBad(m, n, k, lda)) return invalid(info, bad);
    vgre_la::orgqr(m, n, k, a, lda, tau);
    setInfo(info, 0);
    return CUSOLVER_STATUS_SUCCESS;
}
template <class T> int ormqrBad(cublasSideMode_t side, cublasOperation_t trans, idx m, idx n, idx k, idx lda, idx ldc) {
    if (sideBad(side)) return 1;
    if (opBad<T>(trans)) return 2;
    if (m < 0) return 3;
    if (n < 0) return 4;
    const idx nq = side == CUBLAS_SIDE_LEFT ? m : n;
    if (k < 0 || k > nq) return 5;
    if (ldBad(lda, nq)) return 7;
    if (ldBad(ldc, m)) return 10;
    return 0;
}
template <class T> cusolverStatus_t ormqr_bufferSize(cusolverDnHandle_t h, cublasSideMode_t side, cublasOperation_t trans, idx m,
                                                     idx n, idx k, const T*, idx lda, const T*, const T*, idx ldc, int* lwork) {
    VGRE_DN_HANDLE(h);
    if (ormqrBad<T>(side, trans, m, n, k, lda, ldc)) return CUSOLVER_STATUS_INVALID_VALUE;
    return setLwork(lwork, std::max(m, n));
}
template <class T> cusolverStatus_t ormqr(cusolverDnHandle_t h, cublasSideMode_t side, cublasOperation_t trans, idx m, idx n,
                                          idx k, const T* a, idx lda, const T* tau, T* c, idx ldc, T*, int, int* info) {
    VGRE_DN_HANDLE(h);
    if (const int bad = ormqrBad<T>(side, trans, m, n, k, lda, ldc)) return invalid(info, bad);
    // the reflectors' unit diagonal is written and restored: A is left as it came
    vgre_la::ormqr(side == CUBLAS_SIDE_LEFT, trans != CUBLAS_OP_N, m, n, k, const_cast<T*>(a), lda, tau, c, ldc);
    setInfo(info, 0);
    return CUSOLVER_STATUS_SUCCESS;
}
inline int orgbrBad(cublasSideMode_t side, idx m, idx n, idx k, idx lda) {
    if (sideBad(side)) return 1;
    if (m < 0) return 2;
    const bool q = side == CUBLAS_SIDE_LEFT;
    if (n < 0 || (q && (n > m || n < std::min(m, k))) || (!q && (m > n || m < std::min(n, k)))) return 3;
    if (k < 0) return 4;
    if (ldBad(lda, m)) return 6;
    return 0;
}
template <class T> cusolverStatus_t orgbr_bufferSize(cusolverDnHandle_t h, cublasSideMode_t side, idx m, idx n, idx k, const T*,
                                                     idx lda, const T*, int* lwork) {
    VGRE_DN_HANDLE(h);
    if (orgbrBad(side, m, n, k, lda)) return CUSOLVER_STATUS_INVALID_VALUE;
    return setLwork(lwork, std::max(m, n));
}
template <class T> cusolverStatus_t orgbr(cusolverDnHandle_t h, cublasSideMode_t side, idx m, idx n, idx k, T* a, idx lda,
                                          const T* tau, T*, int, int* info) {
    VGRE_DN_HANDLE(h);
    if (const int bad = orgbrBad(side, m, n, k, lda)) return invalid(info, bad);
    vgre_la::orgbr(side == CUBLAS_SIDE_LEFT, m, n, k, a, lda, tau);
    setInfo(info, 0);
    return CUSOLVER_STATUS_SUCCESS;
}
template <class T> cusolverStatus_t orgtr_bufferSize(cusolverDnHandle_t h, cublasFillMode_t uplo, idx n, const T*, idx lda,
                                                     const T*, int* lwork) {
    VGRE_DN_HANDLE(h);
    if (fillBad(uplo) || n < 0 || ldBad(lda, n)) return CUSOLVER_STATUS_INVALID_VALUE;
    return setLwork(lwork, n);
}
template <class T> cusolverStatus_t orgtr(cusolverDnHandle_t h, cublasFillMode_t uplo, idx n, T* a, idx lda, const T* tau, T*, int,
                                          int* info) {
    VGRE_DN_HANDLE(h);
    if (fillBad(uplo)) return invalid(info, 1);
    if (n < 0) return invalid(info, 2);
    if (ldBad(lda, n)) return invalid(info, 4);
    vgre_la::orgtr(lowerOf(uplo), n, a, lda, tau);
    setInfo(info, 0);
    return CUSOLVER_STATUS_SUCCESS;
}
template <class T> int ormtrBad(cublasSideMode_t side, cublasFillMode_t uplo, cublasOperation_t trans, idx m, idx n, idx lda,
                                idx ldc) {
    if (sideBad(side)) return 1;
    if (fillBad(uplo)) return 2;
    if (opBad<T>(trans)) return 3;
    if (m < 0) return 4;
    if (n < 0) return 5;
    if (ldBad(lda, side == CUBLAS_SIDE_LEFT ? m : n)) return 7;
    if (ldBad(ldc, m)) return 10;
    return 0;
}
template <class T> cusolverStatus_t ormtr_bufferSize(cusolverDnHandle_t h, cublasSideMode_t side, cublasFillMode_t uplo,
                                                     cublasOperation_t trans, idx m, idx n, const T*, idx lda, const T*, const T*,
                                                     idx ldc, int* lwork) {
    VGRE_DN_HANDLE(h);
    if (ormtrBad<T>(side, uplo, trans, m, n, lda, ldc)) return CUSOLVER_STATUS_INVALID_VALUE;
    return setLwork(lwork, std::max(m, n));
}
template <class T> cusolverStatus_t ormtr(cusolverDnHandle_t h, cublasSideMode_t side, cublasFillMode_t uplo, cublasOperation_t trans,
                                          idx m, idx n, T* a, idx lda, T* tau, T* c, idx ldc, T*, int, int* info) {
    VGRE_DN_HANDLE(h);
    if (const int bad = ormtrBad<T>(side, uplo, trans, m, n, lda, ldc)) return invalid(info, bad);
    vgre_la::ormtr(side == CUBLAS_SIDE_LEFT, lowerOf(uplo), trans != CUBLAS_OP_N, m, n, a, lda, tau, c, ldc);
    setInfo(info, 0);
    return CUSOLVER_STATUS_SUCCESS;
}

// ── reductions: bidiagonal, tridiagonal ─────────────────────────────────────
template <class T> cusolverStatus_t gebrd_bufferSize(cusolverDnHandle_t h, idx m, idx n, int* lwork) {
    VGRE_DN_HANDLE(h);
    if (m < 0 || n < 0 || m < n) return CUSOLVER_STATUS_INVALID_VALUE;
    return setLwork(lwork, m + n);
}
template <class T> cusolverStatus_t gebrd(cusolverDnHandle_t h, idx m, idx n, T* a, idx lda, real_t<T>* d, real_t<T>* e, T* tauq,
                                          T* taup, T*, int, int* info) {
    VGRE_DN_HANDLE(h);
    if (m < 0) return invalid(info, 1);
    if (n < 0 || m < n) return invalid(info, 2);   // "gebrd only supports m>=n"
    if (ldBad(lda, m)) return invalid(info, 4);
    vgre_la::gebrd(m, n, a, lda, d, e, tauq, taup);
    setInfo(info, 0);
    return CUSOLVER_STATUS_SUCCESS;
}
template <class T> cusolverStatus_t sytrd_bufferSize(cusolverDnHandle_t h, cublasFillMode_t uplo, idx n, const T*, idx lda,
                                                     const real_t<T>*, const real_t<T>*, const T*, int* lwork) {
    VGRE_DN_HANDLE(h);
    if (fillBad(uplo) || n < 0 || ldBad(lda, n)) return CUSOLVER_STATUS_INVALID_VALUE;
    return setLwork(lwork, n);
}
template <class T> cusolverStatus_t sytrd(cusolverDnHandle_t h, cublasFillMode_t uplo, idx n, T* a, idx lda, real_t<T>* d,
                                          real_t<T>* e, T* tau, T*, int, int* info) {
    VGRE_DN_HANDLE(h);
    if (fillBad(uplo)) return invalid(info, 1);
    if (n < 0) return invalid(info, 2);
    if (ldBad(lda, n)) return invalid(info, 4);
    vgre_la::sytrd(lowerOf(uplo), n, a, lda, d, e, tau);
    setInfo(info, 0);
    return CUSOLVER_STATUS_SUCCESS;
}

// ── symmetric indefinite (Bunch-Kaufman) ────────────────────────────────────
template <class T> cusolverStatus_t sytrf_bufferSize(cusolverDnHandle_t h, idx n, const T*, idx lda, int* lwork) {
    VGRE_DN_HANDLE(h);
    if (n < 0 || ldBad(lda, n)) return CUSOLVER_STATUS_INVALID_VALUE;
    return setLwork(lwork, n * 64);
}
template <class T, class I> cusolverStatus_t sytrf(cusolverDnHandle_t h, cublasFillMode_t uplo, idx n, T* a, idx lda, I* ipiv, T*,
                                                   int, int* info) {
    VGRE_DN_HANDLE(h);
    if (fillBad(uplo)) return invalid(info, 1);
    if (n < 0) return invalid(info, 2);
    if (ldBad(lda, n)) return invalid(info, 4);
    setInfo(info, vgre_la::sytrf(lowerOf(uplo), n, a, lda, ipiv));
    return CUSOLVER_STATUS_SUCCESS;
}
template <class T, class I> cusolverStatus_t sytrs(cusolverDnHandle_t h, cublasFillMode_t uplo, idx n, idx nrhs, const T* a, idx lda,
                                                   const I* ipiv, T* b, idx ldb, int* info) {
    VGRE_DN_HANDLE(h);
    if (fillBad(uplo)) return invalid(info, 1);
    if (n < 0) return invalid(info, 2);
    if (nrhs < 0) return invalid(info, 3);
    if (ldBad(lda, n)) return invalid(info, 6);
    if (ldBad(ldb, n)) return invalid(info, 10);
    vgre_la::sytrs(lowerOf(uplo), n, nrhs, a, lda, ipiv, b, ldb);
    setInfo(info, 0);
    return CUSOLVER_STATUS_SUCCESS;
}
template <class T> cusolverStatus_t sytri_bufferSize(cusolverDnHandle_t h, cublasFillMode_t uplo, idx n, const T*, idx lda,
                                                     const int*, int* lwork) {
    VGRE_DN_HANDLE(h);
    if (fillBad(uplo) || n < 0 || ldBad(lda, n)) return CUSOLVER_STATUS_INVALID_VALUE;
    return setLwork(lwork, 2 * n);
}
template <class T> cusolverStatus_t sytri(cusolverDnHandle_t h, cublasFillMode_t uplo, idx n, T* a, idx lda, const int* ipiv, T*, int,
                                          int* info) {
    VGRE_DN_HANDLE(h);
    if (fillBad(uplo)) return invalid(info, 1);
    if (n < 0) return invalid(info, 2);
    if (ldBad(lda, n)) return invalid(info, 4);
    setInfo(info, vgre_la::sytri(lowerOf(uplo), n, a, lda, ipiv));
    return CUSOLVER_STATUS_SUCCESS;
}

// ── symmetric / Hermitian eigenproblems ─────────────────────────────────────
template <class T> cusolverStatus_t syevd_bufferSize(cusolverDnHandle_t h, cusolverEigMode_t jobz, cublasFillMode_t uplo, idx n,
                                                     const T*, idx lda, const real_t<T>*, int* lwork) {
    VGRE_DN_HANDLE(h);
    if (jobBad(jobz) || fillBad(uplo) || n < 0 || ldBad(lda, n)) return CUSOLVER_STATUS_INVALID_VALUE;
    return setLwork(lwork, 2 * n * n + 6 * n);
}
template <class T> cusolverStatus_t syevd(cusolverDnHandle_t h, cusolverEigMode_t jobz, cublasFillMode_t uplo, idx n, T* a, idx lda,
                                          real_t<T>* w, T*, int, int* info) {
    VGRE_DN_HANDLE(h);
    if (jobBad(jobz)) return invalid(info, 1);
    if (fillBad(uplo)) return invalid(info, 2);
    if (n < 0) return invalid(info, 3);
    if (ldBad(lda, n)) return invalid(info, 5);
    setInfo(info, vgre_la::syevd(vec(jobz), lowerOf(uplo), n, a, lda, w));
    return CUSOLVER_STATUS_SUCCESS;
}
inline int rangeCode(cusolverEigRange_t r) {
    return r == CUSOLVER_EIG_RANGE_ALL ? 0 : r == CUSOLVER_EIG_RANGE_V ? 1 : r == CUSOLVER_EIG_RANGE_I ? 2 : -1;
}
// the range arguments' check: 0 or the position of the bad one relative to range's
template <class R> int rangeBad(cusolverEigRange_t range, idx n, R vl, R vu, idx il, idx iu) {
    const int rc = rangeCode(range);
    if (rc < 0) return -1;
    if (rc == 1 && !(vl < vu)) return 1;
    if (rc == 2) {
        if (il < 1 || il > std::max<idx>(1, n)) return 3;
        if (iu < std::min(n, il) || iu > n) return 4;
    }
    return 0;
}
template <class T> cusolverStatus_t syevdx_bufferSize(cusolverDnHandle_t h, cusolverEigMode_t jobz, cusolverEigRange_t range,
                                                      cublasFillMode_t uplo, idx n, const T*, idx lda, real_t<T> vl, real_t<T> vu,
                                                      idx il, idx iu, int*, const real_t<T>*, int* lwork) {
    VGRE_DN_HANDLE(h);
    if (jobBad(jobz) || fillBad(uplo) || n < 0 || ldBad(lda, n) || rangeBad(range, n, vl, vu, il, iu))
        return CUSOLVER_STATUS_INVALID_VALUE;
    return setLwork(lwork, 2 * n * n + 6 * n);
}
template <class T, class I> cusolverStatus_t syevdx(cusolverDnHandle_t h, cusolverEigMode_t jobz, cusolverEigRange_t range,
                                                    cublasFillMode_t uplo, idx n, T* a, idx lda, real_t<T> vl, real_t<T> vu, idx il,
                                                    idx iu, I* meig, real_t<T>* w, int* info) {
    VGRE_DN_HANDLE(h);
    if (jobBad(jobz)) return invalid(info, 1);
    const int rb = rangeBad(range, n, vl, vu, il, iu);
    if (rb < 0) return invalid(info, 2);
    if (fillBad(uplo)) return invalid(info, 3);
    if (n < 0) return invalid(info, 4);
    if (ldBad(lda, n)) return invalid(info, 6);
    if (rb > 0) return invalid(info, 6 + rb);
    if (!meig) return invalid(info, 11);
    idx m = 0;
    setInfo(info, vgre_la::syevdx(vec(jobz), rangeCode(range), vl, vu, il, iu, lowerOf(uplo), n, a, lda, w, &m));
    *meig = static_cast<I>(m);
    return CUSOLVER_STATUS_SUCCESS;
}
template <class T> cusolverStatus_t syevdx(cusolverDnHandle_t h, cusolverEigMode_t jobz, cusolverEigRange_t range, cublasFillMode_t uplo,
                                           idx n, T* a, idx lda, real_t<T> vl, real_t<T> vu, idx il, idx iu, int* meig, real_t<T>* w,
                                           T*, int, int* info) {
    return syevdx<T, int>(h, jobz, range, uplo, n, a, lda, vl, vu, il, iu, meig, w, info);
}
inline bool itypeBad(cusolverEigType_t t) { return t != CUSOLVER_EIG_TYPE_1 && t != CUSOLVER_EIG_TYPE_2 && t != CUSOLVER_EIG_TYPE_3; }
template <class T> cusolverStatus_t sygvd_bufferSize(cusolverDnHandle_t h, cusolverEigType_t itype, cusolverEigMode_t jobz,
                                                     cublasFillMode_t uplo, idx n, const T*, idx lda, const T*, idx ldb,
                                                     const real_t<T>*, int* lwork) {
    VGRE_DN_HANDLE(h);
    if (itypeBad(itype) || jobBad(jobz) || fillBad(uplo) || n < 0 || ldBad(lda, n) || ldBad(ldb, n))
        return CUSOLVER_STATUS_INVALID_VALUE;
    return setLwork(lwork, 3 * n * n + 6 * n);
}
template <class T> cusolverStatus_t sygvd(cusolverDnHandle_t h, cusolverEigType_t itype, cusolverEigMode_t jobz, cublasFillMode_t uplo,
                                          idx n, T* a, idx lda, T* b, idx ldb, real_t<T>* w, T*, int, int* info) {
    VGRE_DN_HANDLE(h);
    if (itypeBad(itype)) return invalid(info, 1);
    if (jobBad(jobz)) return invalid(info, 2);
    if (fillBad(uplo)) return invalid(info, 3);
    if (n < 0) return invalid(info, 4);
    if (ldBad(lda, n)) return invalid(info, 6);
    if (ldBad(ldb, n)) return invalid(info, 8);
    idx m = 0;
    setInfo(info, vgre_la::sygvdx(static_cast<int>(itype), vec(jobz), 0, real_t<T>(0), real_t<T>(0), 0, 0, lowerOf(uplo), n, a, lda,
                                  b, ldb, w, &m));
    return CUSOLVER_STATUS_SUCCESS;
}
template <class T> cusolverStatus_t sygvdx_bufferSize(cusolverDnHandle_t h, cusolverEigType_t itype, cusolverEigMode_t jobz,
                                                      cusolverEigRange_t range, cublasFillMode_t uplo, idx n, const T*, idx lda,
                                                      const T*, idx ldb, real_t<T> vl, real_t<T> vu, idx il, idx iu, int*,
                                                      const real_t<T>*, int* lwork) {
    VGRE_DN_HANDLE(h);
    if (itypeBad(itype) || jobBad(jobz) || fillBad(uplo) || n < 0 || ldBad(lda, n) || ldBad(ldb, n) ||
        rangeBad(range, n, vl, vu, il, iu))
        return CUSOLVER_STATUS_INVALID_VALUE;
    return setLwork(lwork, 3 * n * n + 6 * n);
}
template <class T> cusolverStatus_t sygvdx(cusolverDnHandle_t h, cusolverEigType_t itype, cusolverEigMode_t jobz,
                                           cusolverEigRange_t range, cublasFillMode_t uplo, idx n, T* a, idx lda, T* b, idx ldb,
                                           real_t<T> vl, real_t<T> vu, idx il, idx iu, int* meig, real_t<T>* w, T*, int, int* info) {
    VGRE_DN_HANDLE(h);
    if (itypeBad(itype)) return invalid(info, 1);
    if (jobBad(jobz)) return invalid(info, 2);
    const int rb = rangeBad(range, n, vl, vu, il, iu);
    if (rb < 0) return invalid(info, 3);
    if (fillBad(uplo)) return invalid(info, 4);
    if (n < 0) return invalid(info, 5);
    if (ldBad(lda, n)) return invalid(info, 7);
    if (ldBad(ldb, n)) return invalid(info, 9);
    if (rb > 0) return invalid(info, 9 + rb);
    if (!meig) return invalid(info, 14);
    idx m = 0;
    setInfo(info, vgre_la::sygvdx(static_cast<int>(itype), vec(jobz), rangeCode(range), vl, vu, il, iu, lowerOf(uplo), n, a, lda, b,
                                  ldb, w, &m));
    *meig = static_cast<int>(m);
    return CUSOLVER_STATUS_SUCCESS;
}

// ── Jacobi ──────────────────────────────────────────────────────────────────
template <class T> double jacobiTol(const vgreJacobiParams* p) {
    return p && p->tol > 0 ? p->tol : static_cast<double>(std::numeric_limits<real_t<T>>::epsilon());
}
inline int jacobiSweeps(const vgreJacobiParams* p) { return p ? p->maxSweeps : 100; }
inline bool jacobiSort(const vgreJacobiParams* p) { return p ? p->sort != 0 : true; }
inline void jacobiReport(vgreJacobiParams* p, const vgre_la::JacobiResult& r, bool batched) {
    if (!p) return;
    p->residual = batched ? 0 : r.residual;
    p->sweeps = batched ? 0 : r.sweeps;
    p->batched = batched;
}
// one Hermitian matrix: W and (vectors) A := V; info n + 1 when not converged
template <class T> idx syevjOne(bool vectors, bool lower, idx n, T* a, idx lda, real_t<T>* w, vgreJacobiParams* p,
                                vgre_la::JacobiResult* res) {
    std::vector<T> H = vgre_la::fullHermitian(lower, n, a, lda), V;
    *res = vgre_la::jacobiEig(n, H, vectors ? &V : nullptr, jacobiTol<T>(p), jacobiSweeps(p), jacobiSort(p), w);
    if (vectors)
        for (idx j = 0; j < n; ++j)
            for (idx i = 0; i < n; ++i) a[i + j * lda] = V[i + j * n];
    return res->converged ? 0 : n + 1;
}
template <class T> cusolverStatus_t syevj_bufferSize(cusolverDnHandle_t h, cusolverEigMode_t jobz, cublasFillMode_t uplo, idx n,
                                                     const T*, idx lda, const real_t<T>*, int* lwork, syevjInfo_t) {
    VGRE_DN_HANDLE(h);
    if (jobBad(jobz) || fillBad(uplo) || n < 0 || ldBad(lda, n)) return CUSOLVER_STATUS_INVALID_VALUE;
    return setLwork(lwork, 2 * n * n);
}
template <class T> cusolverStatus_t syevj(cusolverDnHandle_t h, cusolverEigMode_t jobz, cublasFillMode_t uplo, idx n, T* a, idx lda,
                                          real_t<T>* w, T*, int, int* info, syevjInfo_t params) {
    VGRE_DN_HANDLE(h);
    if (jobBad(jobz)) return invalid(info, 1);
    if (fillBad(uplo)) return invalid(info, 2);
    if (n < 0) return invalid(info, 3);
    if (ldBad(lda, n)) return invalid(info, 5);
    vgre_la::JacobiResult r;
    setInfo(info, syevjOne(vec(jobz), lowerOf(uplo), n, a, lda, w, params, &r));
    jacobiReport(params, r, false);
    return CUSOLVER_STATUS_SUCCESS;
}
template <class T> cusolverStatus_t syevjBatched_bufferSize(cusolverDnHandle_t h, cusolverEigMode_t jobz, cublasFillMode_t uplo,
                                                            idx n, const T*, idx lda, const real_t<T>*, int* lwork, syevjInfo_t,
                                                            idx batch) {
    VGRE_DN_HANDLE(h);
    if (jobBad(jobz) || fillBad(uplo) || n < 0 || n > 32 || ldBad(lda, n) || batch < 0) return CUSOLVER_STATUS_INVALID_VALUE;
    return setLwork(lwork, 2 * n * n * std::max<idx>(batch, 1));
}
template <class T> cusolverStatus_t syevjBatched(cusolverDnHandle_t h, cusolverEigMode_t jobz, cublasFillMode_t uplo, idx n, T* a,
                                                 idx lda, real_t<T>* w, T*, int, int* info, syevjInfo_t params, idx batch) {
    VGRE_DN_HANDLE(h);
    if (jobBad(jobz)) return invalid(info, 1);
    if (fillBad(uplo)) return invalid(info, 2);
    if (n < 0 || n > 32) return invalid(info, 3);   // "n <= 32"
    if (ldBad(lda, n)) return invalid(info, 5);
    if (batch < 0) return invalid(info, 11);
    vgre_la::JacobiResult r;
    for (idx b = 0; b < batch; ++b)
        info[b] = static_cast<int>(syevjOne(vec(jobz), lowerOf(uplo), n, a + b * lda * n, lda, w + b * n, params, &r));
    jacobiReport(params, r, true);
    return CUSOLVER_STATUS_SUCCESS;
}
template <class T> cusolverStatus_t sygvj_bufferSize(cusolverDnHandle_t h, cusolverEigType_t itype, cusolverEigMode_t jobz,
                                                     cublasFillMode_t uplo, idx n, const T*, idx lda, const T*, idx ldb,
                                                     const real_t<T>*, int* lwork, syevjInfo_t) {
    VGRE_DN_HANDLE(h);
    if (itypeBad(itype) || jobBad(jobz) || fillBad(uplo) || n < 0 || ldBad(lda, n) || ldBad(ldb, n))
        return CUSOLVER_STATUS_INVALID_VALUE;
    return setLwork(lwork, 3 * n * n);
}
template <class T> cusolverStatus_t sygvj(cusolverDnHandle_t h, cusolverEigType_t itype, cusolverEigMode_t jobz, cublasFillMode_t uplo,
                                          idx n, T* a, idx lda, T* b, idx ldb, real_t<T>* w, T*, int, int* info, syevjInfo_t params) {
    VGRE_DN_HANDLE(h);
    if (itypeBad(itype)) return invalid(info, 1);
    if (jobBad(jobz)) return invalid(info, 2);
    if (fillBad(uplo)) return invalid(info, 3);
    if (n < 0) return invalid(info, 4);
    if (ldBad(lda, n)) return invalid(info, 6);
    if (ldBad(ldb, n)) return invalid(info, 8);
    vgre_la::Gen<T> g;
    const idx binfo = vgre_la::genSetup(g, static_cast<int>(itype), lowerOf(uplo), n, b, ldb);
    if (binfo) {   // "info = i: B is not positive definite"
        setInfo(info, binfo - n);
        return CUSOLVER_STATUS_SUCCESS;
    }
    std::vector<T> C = g.reduce(vgre_la::fullHermitian(lowerOf(uplo), n, a, lda)), V;
    const vgre_la::JacobiResult r =
        vgre_la::jacobiEig(n, C, vec(jobz) ? &V : nullptr, jacobiTol<T>(params), jacobiSweeps(params), jacobiSort(params), w);
    if (vec(jobz)) {
        g.back(V, n);
        for (idx j = 0; j < n; ++j)
            for (idx i = 0; i < n; ++i) a[i + j * lda] = V[i + j * n];
    }
    jacobiReport(params, r, false);
    setInfo(info, r.converged ? 0 : n + 1);
    return CUSOLVER_STATUS_SUCCESS;
}

// ── SVD ─────────────────────────────────────────────────────────────────────
inline bool svdJobBad(signed char j) { return j != 'A' && j != 'S' && j != 'O' && j != 'N'; }
template <class T> cusolverStatus_t gesvd_bufferSize(cusolverDnHandle_t h, idx m, idx n, int* lwork) {
    VGRE_DN_HANDLE(h);
    if (m < 0 || n < 0 || m < n) return CUSOLVER_STATUS_INVALID_VALUE;
    return setLwork(lwork, m * n + 5 * std::max(m, n));
}
template <class T> cusolverStatus_t gesvd(cusolverDnHandle_t h, signed char jobu, signed char jobvt, idx m, idx n, T* a, idx lda,
                                          real_t<T>* s, T* u, idx ldu, T* vt, idx ldvt, T*, int, real_t<T>* rwork, int* info) {
    VGRE_DN_HANDLE(h);
    if (svdJobBad(jobu)) return invalid(info, 1);
    if (svdJobBad(jobvt) || (jobu == 'O' && jobvt == 'O')) return invalid(info, 2);
    if (m < 0) return invalid(info, 3);
    if (n < 0 || m < n) return invalid(info, 4);   // "gesvd only supports m>=n"
    if (ldBad(lda, m)) return invalid(info, 6);
    if ((jobu == 'A' || jobu == 'S') && ldBad(ldu, m)) return invalid(info, 9);
    if ((jobvt == 'A' && ldBad(ldvt, n)) || (jobvt == 'S' && ldBad(ldvt, std::min(m, n)))) return invalid(info, 11);
    vgre_la::gesvd(static_cast<char>(jobu), static_cast<char>(jobvt), m, n, a, lda, s, u, ldu, vt, ldvt);
    if (rwork)
        for (idx i = 0; i + 1 < std::min(m, n); ++i) rwork[i] = 0;   // no unconverged superdiagonal
    setInfo(info, 0);
    return CUSOLVER_STATUS_SUCCESS;
}
// one gesvdj: U m x m (econ: m x k), V n x n (n x k)
template <class T> vgre_la::JacobiResult gesvdjOne(bool vectors, bool econ, idx m, idx n, const T* a, idx lda, real_t<T>* s, T* u,
                                                   idx ldu, T* v, idx ldv, const vgreJacobiParams* p) {
    const idx k = std::min(m, n);
    std::vector<T> U, V;
    const vgre_la::JacobiResult r =
        vgre_la::jacobiSvd(m, n, a, lda, s, vectors ? &U : nullptr, vectors ? &V : nullptr, jacobiTol<T>(p), jacobiSweeps(p), jacobiSort(p));
    if (vectors) {
        const std::vector<T> Uf = econ ? U : vgre_la::extendUnitary(m, k, U);
        const std::vector<T> Vf = econ ? V : vgre_la::extendUnitary(n, k, V);
        const idx uc = econ ? k : m, vc = econ ? k : n;
        for (idx j = 0; j < uc; ++j)
            for (idx i = 0; i < m; ++i) u[i + j * ldu] = Uf[i + j * m];
        for (idx j = 0; j < vc; ++j)
            for (idx i = 0; i < n; ++i) v[i + j * ldv] = Vf[i + j * n];
    }
    return r;
}
inline int gesvdjBad(cusolverEigMode_t jobz, idx m, idx n, idx lda, idx ldu, idx ldv) {
    if (jobBad(jobz)) return 1;
    if (m < 0) return 3;
    if (n < 0) return 4;
    if (ldBad(lda, m)) return 6;
    if (vec(jobz) && ldBad(ldu, m)) return 9;
    if (vec(jobz) && ldBad(ldv, n)) return 11;
    return 0;
}
template <class T> cusolverStatus_t gesvdj_bufferSize(cusolverDnHandle_t h, cusolverEigMode_t jobz, int, idx m, idx n, const T*,
                                                      idx lda, const real_t<T>*, const T*, idx ldu, const T*, idx ldv, int* lwork,
                                                      gesvdjInfo_t) {
    VGRE_DN_HANDLE(h);
    if (gesvdjBad(jobz, m, n, lda, ldu, ldv)) return CUSOLVER_STATUS_INVALID_VALUE;
    return setLwork(lwork, m * n + m * m + n * n);
}
template <class T> cusolverStatus_t gesvdj(cusolverDnHandle_t h, cusolverEigMode_t jobz, int econ, idx m, idx n, T* a, idx lda,
                                           real_t<T>* s, T* u, idx ldu, T* v, idx ldv, T*, int, int* info, gesvdjInfo_t params) {
    VGRE_DN_HANDLE(h);
    if (const int bad = gesvdjBad(jobz, m, n, lda, ldu, ldv)) return invalid(info, bad);
    const vgre_la::JacobiResult r = gesvdjOne(vec(jobz), econ != 0, m, n, a, lda, s, u, ldu, v, ldv, params);
    jacobiReport(params, r, false);
    setInfo(info, r.converged ? 0 : std::min(m, n) + 1);
    return CUSOLVER_STATUS_SUCCESS;
}
template <class T> cusolverStatus_t gesvdjBatched_bufferSize(cusolverDnHandle_t h, cusolverEigMode_t jobz, idx m, idx n, const T*,
                                                             idx lda, const real_t<T>*, const T*, idx ldu, const T*, idx ldv,
                                                             int* lwork, gesvdjInfo_t, idx batch) {
    VGRE_DN_HANDLE(h);
    if (gesvdjBad(jobz, m, n, lda, ldu, ldv) || m > 32 || n > 32 || batch < 0) return CUSOLVER_STATUS_INVALID_VALUE;
    return setLwork(lwork, (m * n + m * m + n * n) * std::max<idx>(batch, 1));
}
template <class T> cusolverStatus_t gesvdjBatched(cusolverDnHandle_t h, cusolverEigMode_t jobz, idx m, idx n, T* a, idx lda,
                                                  real_t<T>* s, T* u, idx ldu, T* v, idx ldv, T*, int, int* info, gesvdjInfo_t params,
                                                  idx batch) {
    VGRE_DN_HANDLE(h);
    if (jobBad(jobz)) return invalid(info, 1);
    if (m < 0 || m > 32) return invalid(info, 2);   // "m,n <= 32"
    if (n < 0 || n > 32) return invalid(info, 3);
    if (ldBad(lda, m)) return invalid(info, 5);
    if (vec(jobz) && ldBad(ldu, m)) return invalid(info, 8);
    if (vec(jobz) && ldBad(ldv, n)) return invalid(info, 10);
    if (batch < 0) return invalid(info, 15);
    const idx k = std::min(m, n);
    vgre_la::JacobiResult r;
    for (idx b = 0; b < batch; ++b) {
        r = gesvdjOne(vec(jobz), false, m, n, a + b * lda * n, lda, s + b * k, u + (vec(jobz) ? b * ldu * m : 0), ldu,
                      v + (vec(jobz) ? b * ldv * n : 0), ldv, params);
        info[b] = r.converged ? 0 : static_cast<int>(k + 1);
    }
    jacobiReport(params, r, true);
    return CUSOLVER_STATUS_SUCCESS;
}
inline int gesvdaBad(cusolverEigMode_t jobz, idx rank, idx m, idx n, idx lda, long long sA, long long sS, idx ldu, long long sU,
                     idx ldv, long long sV, idx batch) {
    if (jobBad(jobz)) return 1;
    if (rank < 1 || rank > n) return 2;
    if (m < 0) return 3;
    if (n < 0 || m < n) return 4;   // "only supports m >= n"
    if (ldBad(lda, m)) return 6;
    if (sA < lda * n) return 7;
    if (sS < rank) return 9;
    if (ldBad(ldu, m)) return 11;
    if (sU < ldu * rank) return 12;
    if (ldBad(ldv, n)) return 14;
    if (sV < ldv * rank) return 15;
    if (batch < 0) return 20;
    return 0;
}
template <class T> cusolverStatus_t gesvdaStridedBatched_bufferSize(cusolverDnHandle_t h, cusolverEigMode_t jobz, idx rank, idx m,
                                                                    idx n, const T*, idx lda, long long sA, const real_t<T>*,
                                                                    long long sS, const T*, idx ldu, long long sU, const T*, idx ldv,
                                                                    long long sV, int* lwork, idx batch) {
    VGRE_DN_HANDLE(h);
    if (gesvdaBad(jobz, rank, m, n, lda, sA, sS, ldu, sU, ldv, sV, batch)) return CUSOLVER_STATUS_INVALID_VALUE;
    return setLwork(lwork, (m * n + n * n) * std::max<idx>(batch, 1));
}
template <class T> cusolverStatus_t gesvdaStridedBatched(cusolverDnHandle_t h, cusolverEigMode_t jobz, idx rank, idx m, idx n,
                                                         const T* a, idx lda, long long sA, real_t<T>* s, long long sS, T* u, idx ldu,
                                                         long long sU, T* v, idx ldv, long long sV, T*, int, int* info,
                                                         double* hRnrmF, idx batch) {
    VGRE_DN_HANDLE(h);
    if (const int bad = gesvdaBad(jobz, rank, m, n, lda, sA, sS, ldu, sU, ldv, sV, batch)) return invalid(info, bad);
    using R = real_t<T>;
    for (idx b = 0; b < batch; ++b) {
        const T* ab = a + b * sA;
        std::vector<R> sv(static_cast<size_t>(n));
        std::vector<T> U, V;
        const vgre_la::JacobiResult r = vgre_la::jacobiSvd(m, n, ab, lda, sv.data(), &U, &V, 0.0, 100);
        for (idx i = 0; i < rank; ++i) s[b * sS + i] = sv[i];
        if (vec(jobz))
            for (idx j = 0; j < rank; ++j) {
                for (idx i = 0; i < m; ++i) u[b * sU + i + j * ldu] = U[i + j * m];
                for (idx i = 0; i < n; ++i) v[b * sV + i + j * ldv] = V[i + j * n];
            }
        if (info) info[b] = r.converged ? 0 : static_cast<int>(n + 1);
        if (hRnrmF && info) {
            // rank == n: ||A - U S V^H||_F; otherwise ||U S V^H||_F - ||S||_F
            double e = 0, f = 0, sn = 0;
            for (idx j = 0; j < n; ++j)
                for (idx i = 0; i < m; ++i) {
                    std::complex<double> x = 0;
                    for (idx c = 0; c < rank; ++c) {
                        const T t = U[i + c * m] * T(sv[c]) * vgre_la::cj(V[j + c * n]);
                        x += std::complex<double>(static_cast<double>(vgre_la::re(t)), static_cast<double>(vgre_la::im(t)));
                    }
                    f += std::norm(x);
                    const std::complex<double> aij(static_cast<double>(vgre_la::re(ab[i + j * lda])),
                                                   static_cast<double>(vgre_la::im(ab[i + j * lda])));
                    e += std::norm(aij - x);
                }
            for (idx c = 0; c < rank; ++c) sn += static_cast<double>(sv[c]) * static_cast<double>(sv[c]);
            hRnrmF[b] = rank == n ? std::sqrt(e) : std::sqrt(f) - std::sqrt(sn);
        }
    }
    return CUSOLVER_STATUS_SUCCESS;
}

}   // namespace vgre_dn
