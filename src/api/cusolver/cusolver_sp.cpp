// cuSolverSP on NVIDIA's signatures (cusolverSp.h), over the in-tree sparse engine
// (sp_engine.h, sp_order.h): the handle; the high-level solves csrlsvlu (LU with partial
// pivoting), csrlsvqr (Givens QR), csrlsvchol (Cholesky of the lower triangle), csrlsqvqr
// (rank-revealing least squares, minimum-norm solution), csreigvsi (shift-inverse), csreigs (the
// argument principle on the box's boundary); the orderings symrcm / symmdq / symamd / metisnd
// (nested dissection: METIS's options are not interpreted), MC21's zero-free diagonal, csrperm,
// csrissym; and the batched QR. The "device" and "Host" variants compute the same thing; device
// pointers are host-accessible allocations, synced by the residency hooks.

#include "vgre/core/device_residency.h"
#include "vgre/api/cusolver_shim.h"
#include "vgre/api/cusparse_shim.h"
#include "sp_engine.h"
#include "sp_order.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <iterator>
#include <limits>
#include <vector>

struct cusolverSpContext {
    cudaStream_t stream = nullptr;
};
// the batched QR's analysis and size query
struct csrqrInfo {
    bool analyzed = false;
    int m = 0, n = 0, nnz = 0;
    std::vector<int> rp, ci;   // the analyzed pattern (0-based)
    size_t nnzR = 0;           // R's nonzeros from the symbolic merge
    int maxBatch = 0;          // set by csrqrBufferInfoBatched
};

namespace {
using vgre_la::real_t;
template <class T> using Csr = vgre_sp::Csr<T>;

// the checks every cuSolverSP call makes: handle, sizes, descriptor (index base, general type)
cusolverStatus_t checkDescr(cusolverSpHandle_t h, int m, int n, int nnz, const cusparseMatDescr_t d) {
    if (!h) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (m <= 0 || n <= 0 || nnz <= 0 || !d) return CUSOLVER_STATUS_INVALID_VALUE;
    const cusparseIndexBase_t b = cusparseGetMatIndexBase(d);
    if (b != CUSPARSE_INDEX_BASE_ZERO && b != CUSPARSE_INDEX_BASE_ONE) return CUSOLVER_STATUS_INVALID_VALUE;
    if (cusparseGetMatType(d) != CUSPARSE_MATRIX_TYPE_GENERAL) return CUSOLVER_STATUS_MATRIX_TYPE_NOT_SUPPORTED;
    return CUSOLVER_STATUS_SUCCESS;
}
int baseOf(const cusparseMatDescr_t d) { return cusparseGetMatIndexBase(d) == CUSPARSE_INDEX_BASE_ONE ? 1 : 0; }
// A's pattern 0-based, or false when the arrays are inconsistent
bool pattern(int m, int n, int nnz, const cusparseMatDescr_t d, const int* rowPtr, const int* colInd, std::vector<int>& rp,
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
template <class R> R nonneg(R tol) { return tol > R(0) ? tol : R(0); }

enum class Method { Lu, Qr, Chol };
// csrlsvlu / csrlsvqr / csrlsvchol: P A P^T from the reordering, then the factorization
template <class T, class C> cusolverStatus_t lsv(Method how, cusolverSpHandle_t h, int n, int nnz, const cusparseMatDescr_t d, const C* val,
                                                 const int* rowPtr, const int* colInd, const C* bC, real_t<T> tol, int reorder, C* xC,
                                                 int* singularity) {
    if (const cusolverStatus_t st = checkDescr(h, n, n, nnz, d)) return st;
    if (reorder < 0 || reorder > 3 || !bC || !xC || !singularity) return CUSOLVER_STATUS_INVALID_VALUE;
    Csr<T> A;
    if (const cusolverStatus_t st = load<T>(n, n, nnz, d, val, rowPtr, colInd, A)) return st;
    tol = nonneg(tol);
    const std::vector<int> p = vgre_sp::ordering(reorder, n, A.rp.data(), A.ci.data());
    const Csr<T> B = reorder ? vgre_sp::permuteSym(A, p) : A;
    const T* b = reinterpret_cast<const T*>(bC);
    T* x = reinterpret_cast<T*>(xC);
    std::vector<T> bp(static_cast<size_t>(n)), y(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) bp[static_cast<size_t>(i)] = b[p[static_cast<size_t>(i)]];
    int sing;
    if (how == Method::Lu) {
        vgre_sp::Lu<T> f;
        f.factor(vgre_sp::toCsc(B), real_t<T>(1));
        sing = f.singular(tol);
        if (sing < 0) f.solve(bp.data(), y.data());
    } else if (how == Method::Qr) {
        vgre_sp::Qr<T> f;
        f.factor(B);
        sing = f.singular(tol);
        if (sing < 0) f.solve(bp.data(), y.data());
    } else {
        vgre_sp::Chol<T> f;
        f.factor(B);
        sing = f.singular(tol);
        if (sing < 0) f.solve(bp.data(), y.data());
    }
    *singularity = sing;
    if (sing < 0)
        for (int i = 0; i < n; ++i) x[p[static_cast<size_t>(i)]] = y[static_cast<size_t>(i)];
    return CUSOLVER_STATUS_SUCCESS;
}

template <class T, class C> cusolverStatus_t lsqvqr(cusolverSpHandle_t h, int m, int n, int nnz, const cusparseMatDescr_t d, const C* val,
                                                    const int* rowPtr, const int* colInd, const C* b, real_t<T> tol, int* rankA, C* x, int* p,
                                                    real_t<T>* minNorm) {
    if (const cusolverStatus_t st = checkDescr(h, m, n, nnz, d)) return st;
    if (m < n || !b || !rankA || !x || !p || !minNorm) return CUSOLVER_STATUS_INVALID_VALUE;
    Csr<T> A;
    if (const cusolverStatus_t st = load<T>(m, n, nnz, d, val, rowPtr, colInd, A)) return st;
    *rankA = vgre_sp::lsqr(A, reinterpret_cast<const T*>(b), nonneg(tol), reinterpret_cast<T*>(x), p, minNorm);
    return CUSOLVER_STATUS_SUCCESS;
}

// A - shift I as CSR (the diagonal added where missing)
template <class T, class U> Csr<U> shifted(const Csr<T>& A, U shift) {
    Csr<U> S;
    S.m = A.m;
    S.n = A.n;
    S.rp.assign(1, 0);
    for (int r = 0; r < A.m; ++r) {
        bool diag = false;
        for (int q = A.rp[static_cast<size_t>(r)]; q < A.rp[static_cast<size_t>(r) + 1]; ++q) {
            const int c = A.ci[static_cast<size_t>(q)];
            S.ci.push_back(c);
            S.v.push_back(U(A.v[static_cast<size_t>(q)]) - (c == r && !diag ? shift : U(0)));
            diag |= c == r;
        }
        if (!diag) {
            S.ci.push_back(r);
            S.v.push_back(-shift);
        }
        S.rp.push_back(static_cast<int>(S.ci.size()));
    }
    return S;
}
template <class T> void spmv(const Csr<T>& A, const T* x, T* y) {
    for (int r = 0; r < A.m; ++r) {
        T s = T(0);
        for (int q = A.rp[static_cast<size_t>(r)]; q < A.rp[static_cast<size_t>(r) + 1]; ++q)
            s += A.v[static_cast<size_t>(q)] * x[A.ci[static_cast<size_t>(q)]];
        y[r] = s;
    }
}

// shift-inverse iteration as cuSolverSP documents it: (A - mu0 I) x_{k+1} = x_k, normalized;
// mu = x^H A x; stop when ||A x - mu x|| < tol or after maxite steps. An exact eigenvalue as the
// shift makes A - mu0 I singular; the shift then moves by sqrt(eps) max(1, |mu0|), as inverse
// iteration does
template <class T> cusolverStatus_t eigvsi(cusolverSpHandle_t h, int m, int nnz, const cusparseMatDescr_t d, const T* val, const int* rowPtr,
                                           const int* colInd, T mu0, const T* x0, int maxite, real_t<T> tol, T* mu, T* x) {
    if (const cusolverStatus_t st = checkDescr(h, m, m, nnz, d)) return st;
    if (!x0 || !mu || !x || maxite < 0) return CUSOLVER_STATUS_INVALID_VALUE;
    Csr<T> A;
    if (const cusolverStatus_t st = load<T>(m, m, nnz, d, val, rowPtr, colInd, A)) return st;
    const real_t<T> n0 = vgre_la::nrm2(m, x0);
    if (!(n0 > 0)) return CUSOLVER_STATUS_INVALID_VALUE;
    tol = nonneg(tol);
    vgre_sp::Lu<T> f;
    T shift = mu0;
    for (int attempt = 1; attempt <= 4; ++attempt) {
        f.factor(vgre_sp::toCsc(shifted(A, shift)), real_t<T>(1));
        if (f.singular(real_t<T>(0)) < 0) break;
        const real_t<T> mag = std::max(real_t<T>(1), vgre_la::absv(mu0));
        shift = mu0 + T(std::sqrt(std::numeric_limits<real_t<T>>::epsilon()) * mag * real_t<T>(attempt));
    }
    std::vector<T> v(x0, x0 + m), y(static_cast<size_t>(m)), Av(static_cast<size_t>(m));
    for (auto& e : v) e /= T(n0);
    T cur = T(0);
    auto rayleigh = [&] {   // cur = v^H A v; returns ||A v - cur v||
        spmv(A, v.data(), Av.data());
        T s = T(0);
        for (int i = 0; i < m; ++i) s += vgre_la::cj(v[static_cast<size_t>(i)]) * Av[static_cast<size_t>(i)];
        cur = s;
        real_t<T> r2 = 0;
        for (int i = 0; i < m; ++i) {
            const T e = Av[static_cast<size_t>(i)] - cur * v[static_cast<size_t>(i)];
            r2 += vgre_la::re(e * vgre_la::cj(e));
        }
        return std::sqrt(r2);
    };
    if (maxite == 0) rayleigh();
    for (int it = 0; it < maxite; ++it) {
        f.solve(v.data(), y.data());
        const real_t<T> ny = vgre_la::nrm2(m, y.data());
        if (!(ny > 0) || !std::isfinite(static_cast<double>(ny))) break;
        for (int i = 0; i < m; ++i) v[static_cast<size_t>(i)] = y[static_cast<size_t>(i)] / T(ny);
        if (rayleigh() < tol) break;
    }
    *mu = cur;
    for (int i = 0; i < m; ++i) x[i] = v[static_cast<size_t>(i)];
    return CUSOLVER_STATUS_SUCCESS;
}

// the number of eigenvalues in the box: the winding of det(A - z I) along its boundary,
// counter-clockwise, at 1200 points spaced uniformly
template <class T, class Z> cusolverStatus_t eigs(cusolverSpHandle_t h, int m, int nnz, const cusparseMatDescr_t d, const T* val,
                                                  const int* rowPtr, const int* colInd, Z lb, Z ru, int* num) {
    if (const cusolverStatus_t st = checkDescr(h, m, m, nnz, d)) return st;
    if (!num) return CUSOLVER_STATUS_INVALID_VALUE;
    Csr<T> A;
    if (const cusolverStatus_t st = load<T>(m, m, nnz, d, val, rowPtr, colInd, A)) return st;
    using R = real_t<T>;
    using CR = std::complex<R>;
    // the box the two corners span (corners given the other way round describe the same box)
    const R x0 = std::min<R>(lb.x, ru.x), y0 = std::min<R>(lb.y, ru.y), x1 = std::max<R>(lb.x, ru.x), y1 = std::max<R>(lb.y, ru.y);
    if (!(x1 > x0) || !(y1 > y0)) {   // a box without interior holds no eigenvalue
        *num = 0;
        return CUSOLVER_STATUS_SUCCESS;
    }
    const int N = 1200;
    const R w = x1 - x0, hgt = y1 - y0, per = 2 * (w + hgt);
    auto point = [&](int k) {   // arc length k/N of the perimeter from the left bottom corner
        R s = per * R(k) / R(N);
        if (s < w) return CR(x0 + s, y0);
        s -= w;
        if (s < hgt) return CR(x1, y0 + s);
        s -= hgt;
        if (s < w) return CR(x1 - s, y1);
        s -= w;
        return CR(x0, y1 - s);
    };
    const double twoPi = 2 * 3.14159265358979323846;
    vgre_sp::Lu<CR> f;
    double total = 0, prev = 0;
    for (int k = 0; k <= N; ++k) {
        f.factor(vgre_sp::toCsc(shifted(A, point(k % N))), R(1));
        double logAbs, ph;
        f.logDet(logAbs, ph);
        if (k > 0) total += std::remainder(ph - prev, twoPi);
        prev = ph;
    }
    *num = static_cast<int>(std::lround(total / twoPi));
    return CUSOLVER_STATUS_SUCCESS;
}

template <class T, class C> cusolverStatus_t zfd(cusolverSpHandle_t h, int n, int nnz, const cusparseMatDescr_t d, const C* val,
                                                 const int* rowPtr, const int* colInd, int* P, int* numnz) {
    if (const cusolverStatus_t st = checkDescr(h, n, n, nnz, d)) return st;
    if (!P || !numnz) return CUSOLVER_STATUS_INVALID_VALUE;
    Csr<T> A;
    if (const cusolverStatus_t st = load<T>(n, n, nnz, d, val, rowPtr, colInd, A)) return st;
    *numnz = vgre_sp::zeroFreeDiagonal(A, P);
    return CUSOLVER_STATUS_SUCCESS;
}

enum class Order { Rcm, Mdq, Amd, Nd };
cusolverStatus_t order(Order o, cusolverSpHandle_t h, int n, int nnz, const cusparseMatDescr_t d, const int* rowPtr, const int* colInd,
                       int* p) {
    if (const cusolverStatus_t st = checkDescr(h, n, n, nnz, d)) return st;
    std::vector<int> rp, ci;
    if (!p || !pattern(n, n, nnz, d, rowPtr, colInd, rp, ci)) return CUSOLVER_STATUS_INVALID_VALUE;
    const vgre_sp::Graph g = vgre_sp::symGraph(n, rp.data(), ci.data());
    const std::vector<int> perm = o == Order::Rcm   ? vgre_sp::rcm(g)
                                  : o == Order::Mdq ? vgre_sp::minimumDegree(g, false)
                                  : o == Order::Amd ? vgre_sp::minimumDegree(g, true)
                                                    : vgre_sp::nestedDissection(g);
    for (int i = 0; i < n; ++i) p[i] = perm[static_cast<size_t>(i)];
    return CUSOLVER_STATUS_SUCCESS;
}

bool isPermutation(const int* p, int n) {
    if (!p) return false;
    std::vector<char> seen(static_cast<size_t>(n), 0);
    for (int i = 0; i < n; ++i) {
        if (p[i] < 0 || p[i] >= n || seen[static_cast<size_t>(p[i])]) return false;
        seen[static_cast<size_t>(p[i])] = 1;
    }
    return true;
}

// the symbolic Givens merge: R's pattern size for the analyzed pattern
size_t symbolicR(int m, int n, const std::vector<int>& rp, const std::vector<int>& ci) {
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

template <class T, class C> cusolverStatus_t qrBufferInfo(cusolverSpHandle_t h, int m, int n, int nnz, const cusparseMatDescr_t d, const C* val,
                                                          const int* rowPtr, const int* colInd, int batch, csrqrInfo_t info,
                                                          size_t* internal, size_t* workspace) {
    if (const cusolverStatus_t st = checkDescr(h, m, n, nnz, d)) return st;
    if (!info || !internal || !workspace || batch <= 0 || !info->analyzed || m != info->m || n != info->n || nnz != info->nnz || !val ||
        !rowPtr || !colInd)
        return CUSOLVER_STATUS_INVALID_VALUE;
    info->maxBatch = batch;
    *internal = static_cast<size_t>(batch) * (info->nnzR + static_cast<size_t>(m)) * sizeof(T);
    *workspace = (info->nnzR + static_cast<size_t>(m) + static_cast<size_t>(n)) * sizeof(T) + 128;
    return CUSOLVER_STATUS_SUCCESS;
}
template <class T, class C> cusolverStatus_t qrsvBatched(cusolverSpHandle_t h, int m, int n, int nnz, const cusparseMatDescr_t d, const C* val,
                                                         const int* rowPtr, const int* colInd, const C* bC, C* xC, int batch, csrqrInfo_t info,
                                                         void* pBuffer) {
    if (const cusolverStatus_t st = checkDescr(h, m, n, nnz, d)) return st;
    if (!info || !bC || !xC || !pBuffer || batch <= 0 || !info->analyzed || info->maxBatch == 0 || batch > info->maxBatch || m != info->m ||
        n != info->n || nnz != info->nnz)
        return CUSOLVER_STATUS_INVALID_VALUE;
    Csr<T> A;
    if (const cusolverStatus_t st = load<T>(m, n, nnz, d, val, rowPtr, colInd, A)) return st;
    if (A.rp != info->rp || A.ci != info->ci) return CUSOLVER_STATUS_INVALID_VALUE;   // not the analyzed pattern
    const T* all = reinterpret_cast<const T*>(val);
    const T* b = reinterpret_cast<const T*>(bC);
    T* x = reinterpret_cast<T*>(xC);
    vgre_sp::Qr<T> f;
    for (int j = 0; j < batch; ++j) {
        A.v.assign(all + static_cast<size_t>(j) * nnz, all + static_cast<size_t>(j + 1) * nnz);
        f.factor(A);
        f.solve(b + static_cast<size_t>(j) * m, x + static_cast<size_t>(j) * n);
    }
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

cusolverStatus_t cusolverSpXcsrissymHost(cusolverSpHandle_t handle, int m, int nnzA, const cusparseMatDescr_t descrA, const int* csrRowPtrA,
                                         const int* csrEndPtrA, const int* csrColIndA, int* issym) {
    VGRE_HOST_ARGS(csrRowPtrA, csrEndPtrA, csrColIndA, issym);
    if (const cusolverStatus_t st = checkDescr(handle, m, m, nnzA, descrA)) return st;
    if (!csrRowPtrA || !csrEndPtrA || !csrColIndA || !issym) return CUSOLVER_STATUS_INVALID_VALUE;
    const int base = baseOf(descrA);
    std::vector<std::pair<int, int>> e, t;
    for (int r = 0; r < m; ++r)
        for (int q = csrRowPtrA[r] - base; q < csrEndPtrA[r] - base; ++q) {
            if (q < 0 || q >= nnzA) return CUSOLVER_STATUS_INVALID_VALUE;
            const int c = csrColIndA[q] - base;
            if (c < 0 || c >= m) return CUSOLVER_STATUS_INVALID_VALUE;
            e.push_back({r, c});
            t.push_back({c, r});
        }
    std::sort(e.begin(), e.end());
    e.erase(std::unique(e.begin(), e.end()), e.end());
    std::sort(t.begin(), t.end());
    t.erase(std::unique(t.begin(), t.end()), t.end());
    *issym = e == t ? 1 : 0;
    return CUSOLVER_STATUS_SUCCESS;
}

cusolverStatus_t cusolverSpXcsrsymrcmHost(cusolverSpHandle_t handle, int n, int nnzA, const cusparseMatDescr_t descrA, const int* csrRowPtrA,
                                          const int* csrColIndA, int* p) {
    VGRE_HOST_ARGS(csrRowPtrA, csrColIndA, p);
    return order(Order::Rcm, handle, n, nnzA, descrA, csrRowPtrA, csrColIndA, p);
}
cusolverStatus_t cusolverSpXcsrsymmdqHost(cusolverSpHandle_t handle, int n, int nnzA, const cusparseMatDescr_t descrA, const int* csrRowPtrA,
                                          const int* csrColIndA, int* p) {
    VGRE_HOST_ARGS(csrRowPtrA, csrColIndA, p);
    return order(Order::Mdq, handle, n, nnzA, descrA, csrRowPtrA, csrColIndA, p);
}
cusolverStatus_t cusolverSpXcsrsymamdHost(cusolverSpHandle_t handle, int n, int nnzA, const cusparseMatDescr_t descrA, const int* csrRowPtrA,
                                          const int* csrColIndA, int* p) {
    VGRE_HOST_ARGS(csrRowPtrA, csrColIndA, p);
    return order(Order::Amd, handle, n, nnzA, descrA, csrRowPtrA, csrColIndA, p);
}
cusolverStatus_t cusolverSpXcsrmetisndHost(cusolverSpHandle_t handle, int n, int nnzA, const cusparseMatDescr_t descrA, const int* csrRowPtrA,
                                           const int* csrColIndA, const int64_t* options, int* p) {
    VGRE_HOST_ARGS(csrRowPtrA, csrColIndA, options, p);
    return order(Order::Nd, handle, n, nnzA, descrA, csrRowPtrA, csrColIndA, p);
}

cusolverStatus_t cusolverSpXcsrperm_bufferSizeHost(cusolverSpHandle_t handle, int m, int n, int nnzA, const cusparseMatDescr_t descrA,
                                                   const int* csrRowPtrA, const int* csrColIndA, const int* p, const int* q,
                                                   size_t* bufferSizeInBytes) {
    VGRE_HOST_ARGS(csrRowPtrA, csrColIndA, p, q, bufferSizeInBytes);
    if (const cusolverStatus_t st = checkDescr(handle, m, n, nnzA, descrA)) return st;
    if (!csrRowPtrA || !csrColIndA || !p || !q || !bufferSizeInBytes) return CUSOLVER_STATUS_INVALID_VALUE;
    *bufferSizeInBytes = (static_cast<size_t>(m) + static_cast<size_t>(n) + 3 * static_cast<size_t>(nnzA) + 1) * sizeof(int) + 128;
    return CUSOLVER_STATUS_SUCCESS;
}
// B = A(p, q) in place: the pattern, and map permuted the same way (csrValB = csrValA(map))
cusolverStatus_t cusolverSpXcsrpermHost(cusolverSpHandle_t handle, int m, int n, int nnzA, const cusparseMatDescr_t descrA, int* csrRowPtrA,
                                        int* csrColIndA, const int* p, const int* q, int* map, void* pBuffer) {
    VGRE_HOST_ARGS(csrRowPtrA, csrColIndA, p, q, map, pBuffer);
    if (const cusolverStatus_t st = checkDescr(handle, m, n, nnzA, descrA)) return st;
    if (!pBuffer || reinterpret_cast<uintptr_t>(pBuffer) % 128 != 0 || !isPermutation(p, m) || !isPermutation(q, n))
        return CUSOLVER_STATUS_INVALID_VALUE;
    std::vector<int> rp, ci;
    if (!pattern(m, n, nnzA, descrA, csrRowPtrA, csrColIndA, rp, ci)) return CUSOLVER_STATUS_INVALID_VALUE;
    const int base = baseOf(descrA);
    std::vector<int> qinv(static_cast<size_t>(n)), newCol(static_cast<size_t>(nnzA)), newMap(static_cast<size_t>(nnzA));
    for (int j = 0; j < n; ++j) qinv[static_cast<size_t>(q[j])] = j;
    std::vector<std::pair<int, int>> row;   // (new column, old position)
    int out = 0;
    csrRowPtrA[0] = base;
    for (int i = 0; i < m; ++i) {
        const int r = p[i];
        row.clear();
        for (int k = rp[static_cast<size_t>(r)]; k < rp[static_cast<size_t>(r) + 1]; ++k)
            row.push_back({qinv[static_cast<size_t>(ci[static_cast<size_t>(k)])], k});
        std::stable_sort(row.begin(), row.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        for (auto& e : row) {
            newCol[static_cast<size_t>(out)] = e.first + base;
            newMap[static_cast<size_t>(out)] = map ? map[e.second] : e.second;
            ++out;
        }
        csrRowPtrA[i + 1] = out + base;
    }
    for (int k = 0; k < nnzA; ++k) {
        csrColIndA[k] = newCol[static_cast<size_t>(k)];
        if (map) map[k] = newMap[static_cast<size_t>(k)];
    }
    return CUSOLVER_STATUS_SUCCESS;
}

cusolverStatus_t cusolverSpCreateCsrqrInfo(csrqrInfo_t* info) {
    VGRE_HOST_ACCESS();
    if (!info) return CUSOLVER_STATUS_INVALID_VALUE;
    *info = new csrqrInfo();
    return CUSOLVER_STATUS_SUCCESS;
}
cusolverStatus_t cusolverSpDestroyCsrqrInfo(csrqrInfo_t info) {
    VGRE_HOST_ACCESS();
    if (!info) return CUSOLVER_STATUS_INVALID_VALUE;
    delete info;
    return CUSOLVER_STATUS_SUCCESS;
}
cusolverStatus_t cusolverSpXcsrqrAnalysisBatched(cusolverSpHandle_t handle, int m, int n, int nnzA, const cusparseMatDescr_t descrA,
                                                 const int* csrRowPtrA, const int* csrColIndA, csrqrInfo_t info) {
    VGRE_HOST_ARGS(csrRowPtrA, csrColIndA);
    if (const cusolverStatus_t st = checkDescr(handle, m, n, nnzA, descrA)) return st;
    if (!info || m < n) return CUSOLVER_STATUS_INVALID_VALUE;
    if (!pattern(m, n, nnzA, descrA, csrRowPtrA, csrColIndA, info->rp, info->ci)) return CUSOLVER_STATUS_INVALID_VALUE;
    info->m = m;
    info->n = n;
    info->nnz = nnzA;
    info->nnzR = symbolicR(m, n, info->rp, info->ci);
    info->analyzed = true;
    info->maxBatch = 0;
    return CUSOLVER_STATUS_SUCCESS;
}

// ── the typed entry points ──────────────────────────────────────────────────

cusolverStatus_t cusolverSpScsrlsvluHost(cusolverSpHandle_t handle, int n, int nnzA, const cusparseMatDescr_t descrA, const float* csrValA,
                                             const int* csrRowPtrA, const int* csrColIndA, const float* b, float tol, int reorder, float* x,
                                             int* singularity) {
    VGRE_HOST_ARGS(csrValA, csrRowPtrA, csrColIndA, b, x, singularity);
    return lsv<float>(Method::Lu, handle, n, nnzA, descrA, csrValA, csrRowPtrA, csrColIndA, b, tol, reorder, x, singularity);
}
cusolverStatus_t cusolverSpScsrlsvqr(cusolverSpHandle_t handle, int m, int nnz, const cusparseMatDescr_t descrA, const float* csrVal,
                                         const int* csrRowPtr, const int* csrColInd, const float* b, float tol, int reorder, float* x,
                                         int* singularity) {
    VGRE_HOST_ARGS(csrVal, csrRowPtr, csrColInd, b, x, singularity);
    return lsv<float>(Method::Qr, handle, m, nnz, descrA, csrVal, csrRowPtr, csrColInd, b, tol, reorder, x, singularity);
}
cusolverStatus_t cusolverSpScsrlsvqrHost(cusolverSpHandle_t handle, int m, int nnz, const cusparseMatDescr_t descrA, const float* csrValA,
                                             const int* csrRowPtrA, const int* csrColIndA, const float* b, float tol, int reorder, float* x,
                                             int* singularity) {
    VGRE_HOST_ARGS(csrValA, csrRowPtrA, csrColIndA, b, x, singularity);
    return lsv<float>(Method::Qr, handle, m, nnz, descrA, csrValA, csrRowPtrA, csrColIndA, b, tol, reorder, x, singularity);
}
cusolverStatus_t cusolverSpScsrlsvchol(cusolverSpHandle_t handle, int m, int nnz, const cusparseMatDescr_t descrA, const float* csrVal,
                                           const int* csrRowPtr, const int* csrColInd, const float* b, float tol, int reorder, float* x,
                                           int* singularity) {
    VGRE_HOST_ARGS(csrVal, csrRowPtr, csrColInd, b, x, singularity);
    return lsv<float>(Method::Chol, handle, m, nnz, descrA, csrVal, csrRowPtr, csrColInd, b, tol, reorder, x, singularity);
}
cusolverStatus_t cusolverSpScsrlsvcholHost(cusolverSpHandle_t handle, int m, int nnz, const cusparseMatDescr_t descrA, const float* csrVal,
                                               const int* csrRowPtr, const int* csrColInd, const float* b, float tol, int reorder, float* x,
                                               int* singularity) {
    VGRE_HOST_ARGS(csrVal, csrRowPtr, csrColInd, b, x, singularity);
    return lsv<float>(Method::Chol, handle, m, nnz, descrA, csrVal, csrRowPtr, csrColInd, b, tol, reorder, x, singularity);
}
cusolverStatus_t cusolverSpScsrlsqvqrHost(cusolverSpHandle_t handle, int m, int n, int nnz, const cusparseMatDescr_t descrA,
                                              const float* csrValA, const int* csrRowPtrA, const int* csrColIndA, const float* b, float tol,
                                              int* rankA, float* x, int* p, float* min_norm) {
    VGRE_HOST_ARGS(csrValA, csrRowPtrA, csrColIndA, b, rankA, x, p, min_norm);
    return lsqvqr<float>(handle, m, n, nnz, descrA, csrValA, csrRowPtrA, csrColIndA, b, tol, rankA, x, p, min_norm);
}
cusolverStatus_t cusolverSpScsreigsHost(cusolverSpHandle_t handle, int m, int nnz, const cusparseMatDescr_t descrA, const float* csrValA,
                                            const int* csrRowPtrA, const int* csrColIndA, cuComplex left_bottom_corner, cuComplex right_upper_corner,
                                            int* num_eigs) {
    VGRE_HOST_ARGS(csrValA, csrRowPtrA, csrColIndA, num_eigs);
    return eigs<float>(handle, m, nnz, descrA, reinterpret_cast<const float*>(csrValA), csrRowPtrA, csrColIndA, left_bottom_corner,
                   right_upper_corner, num_eigs);
}
cusolverStatus_t cusolverSpScsrzfdHost(cusolverSpHandle_t handle, int n, int nnz, const cusparseMatDescr_t descrA, const float* csrValA,
                                           const int* csrRowPtrA, const int* csrColIndA, int* P, int* numnz) {
    VGRE_HOST_ARGS(csrValA, csrRowPtrA, csrColIndA, P, numnz);
    return zfd<float>(handle, n, nnz, descrA, csrValA, csrRowPtrA, csrColIndA, P, numnz);
}
cusolverStatus_t cusolverSpScsrqrBufferInfoBatched(cusolverSpHandle_t handle, int m, int n, int nnz, const cusparseMatDescr_t descrA,
                                                       const float* csrVal, const int* csrRowPtr, const int* csrColInd, int batchSize,
                                                       csrqrInfo_t info, size_t* internalDataInBytes, size_t* workspaceInBytes) {
    VGRE_HOST_ARGS(csrVal, csrRowPtr, csrColInd, internalDataInBytes, workspaceInBytes);
    return qrBufferInfo<float>(handle, m, n, nnz, descrA, csrVal, csrRowPtr, csrColInd, batchSize, info, internalDataInBytes,
                           workspaceInBytes);
}
cusolverStatus_t cusolverSpScsrqrsvBatched(cusolverSpHandle_t handle, int m, int n, int nnz, const cusparseMatDescr_t descrA,
                                               const float* csrValA, const int* csrRowPtrA, const int* csrColIndA, const float* b, float* x,
                                               int batchSize, csrqrInfo_t info, void* pBuffer) {
    VGRE_HOST_ARGS(csrValA, csrRowPtrA, csrColIndA, b, x, pBuffer);
    return qrsvBatched<float>(handle, m, n, nnz, descrA, csrValA, csrRowPtrA, csrColIndA, b, x, batchSize, info, pBuffer);
}

cusolverStatus_t cusolverSpDcsrlsvluHost(cusolverSpHandle_t handle, int n, int nnzA, const cusparseMatDescr_t descrA, const double* csrValA,
                                             const int* csrRowPtrA, const int* csrColIndA, const double* b, double tol, int reorder, double* x,
                                             int* singularity) {
    VGRE_HOST_ARGS(csrValA, csrRowPtrA, csrColIndA, b, x, singularity);
    return lsv<double>(Method::Lu, handle, n, nnzA, descrA, csrValA, csrRowPtrA, csrColIndA, b, tol, reorder, x, singularity);
}
cusolverStatus_t cusolverSpDcsrlsvqr(cusolverSpHandle_t handle, int m, int nnz, const cusparseMatDescr_t descrA, const double* csrVal,
                                         const int* csrRowPtr, const int* csrColInd, const double* b, double tol, int reorder, double* x,
                                         int* singularity) {
    VGRE_HOST_ARGS(csrVal, csrRowPtr, csrColInd, b, x, singularity);
    return lsv<double>(Method::Qr, handle, m, nnz, descrA, csrVal, csrRowPtr, csrColInd, b, tol, reorder, x, singularity);
}
cusolverStatus_t cusolverSpDcsrlsvqrHost(cusolverSpHandle_t handle, int m, int nnz, const cusparseMatDescr_t descrA, const double* csrValA,
                                             const int* csrRowPtrA, const int* csrColIndA, const double* b, double tol, int reorder, double* x,
                                             int* singularity) {
    VGRE_HOST_ARGS(csrValA, csrRowPtrA, csrColIndA, b, x, singularity);
    return lsv<double>(Method::Qr, handle, m, nnz, descrA, csrValA, csrRowPtrA, csrColIndA, b, tol, reorder, x, singularity);
}
cusolverStatus_t cusolverSpDcsrlsvchol(cusolverSpHandle_t handle, int m, int nnz, const cusparseMatDescr_t descrA, const double* csrVal,
                                           const int* csrRowPtr, const int* csrColInd, const double* b, double tol, int reorder, double* x,
                                           int* singularity) {
    VGRE_HOST_ARGS(csrVal, csrRowPtr, csrColInd, b, x, singularity);
    return lsv<double>(Method::Chol, handle, m, nnz, descrA, csrVal, csrRowPtr, csrColInd, b, tol, reorder, x, singularity);
}
cusolverStatus_t cusolverSpDcsrlsvcholHost(cusolverSpHandle_t handle, int m, int nnz, const cusparseMatDescr_t descrA, const double* csrVal,
                                               const int* csrRowPtr, const int* csrColInd, const double* b, double tol, int reorder, double* x,
                                               int* singularity) {
    VGRE_HOST_ARGS(csrVal, csrRowPtr, csrColInd, b, x, singularity);
    return lsv<double>(Method::Chol, handle, m, nnz, descrA, csrVal, csrRowPtr, csrColInd, b, tol, reorder, x, singularity);
}
cusolverStatus_t cusolverSpDcsrlsqvqrHost(cusolverSpHandle_t handle, int m, int n, int nnz, const cusparseMatDescr_t descrA,
                                              const double* csrValA, const int* csrRowPtrA, const int* csrColIndA, const double* b, double tol,
                                              int* rankA, double* x, int* p, double* min_norm) {
    VGRE_HOST_ARGS(csrValA, csrRowPtrA, csrColIndA, b, rankA, x, p, min_norm);
    return lsqvqr<double>(handle, m, n, nnz, descrA, csrValA, csrRowPtrA, csrColIndA, b, tol, rankA, x, p, min_norm);
}
cusolverStatus_t cusolverSpDcsreigsHost(cusolverSpHandle_t handle, int m, int nnz, const cusparseMatDescr_t descrA, const double* csrValA,
                                            const int* csrRowPtrA, const int* csrColIndA, cuDoubleComplex left_bottom_corner, cuDoubleComplex right_upper_corner,
                                            int* num_eigs) {
    VGRE_HOST_ARGS(csrValA, csrRowPtrA, csrColIndA, num_eigs);
    return eigs<double>(handle, m, nnz, descrA, reinterpret_cast<const double*>(csrValA), csrRowPtrA, csrColIndA, left_bottom_corner,
                   right_upper_corner, num_eigs);
}
cusolverStatus_t cusolverSpDcsrzfdHost(cusolverSpHandle_t handle, int n, int nnz, const cusparseMatDescr_t descrA, const double* csrValA,
                                           const int* csrRowPtrA, const int* csrColIndA, int* P, int* numnz) {
    VGRE_HOST_ARGS(csrValA, csrRowPtrA, csrColIndA, P, numnz);
    return zfd<double>(handle, n, nnz, descrA, csrValA, csrRowPtrA, csrColIndA, P, numnz);
}
cusolverStatus_t cusolverSpDcsrqrBufferInfoBatched(cusolverSpHandle_t handle, int m, int n, int nnz, const cusparseMatDescr_t descrA,
                                                       const double* csrVal, const int* csrRowPtr, const int* csrColInd, int batchSize,
                                                       csrqrInfo_t info, size_t* internalDataInBytes, size_t* workspaceInBytes) {
    VGRE_HOST_ARGS(csrVal, csrRowPtr, csrColInd, internalDataInBytes, workspaceInBytes);
    return qrBufferInfo<double>(handle, m, n, nnz, descrA, csrVal, csrRowPtr, csrColInd, batchSize, info, internalDataInBytes,
                           workspaceInBytes);
}
cusolverStatus_t cusolverSpDcsrqrsvBatched(cusolverSpHandle_t handle, int m, int n, int nnz, const cusparseMatDescr_t descrA,
                                               const double* csrValA, const int* csrRowPtrA, const int* csrColIndA, const double* b, double* x,
                                               int batchSize, csrqrInfo_t info, void* pBuffer) {
    VGRE_HOST_ARGS(csrValA, csrRowPtrA, csrColIndA, b, x, pBuffer);
    return qrsvBatched<double>(handle, m, n, nnz, descrA, csrValA, csrRowPtrA, csrColIndA, b, x, batchSize, info, pBuffer);
}

cusolverStatus_t cusolverSpCcsrlsvluHost(cusolverSpHandle_t handle, int n, int nnzA, const cusparseMatDescr_t descrA, const cuComplex* csrValA,
                                             const int* csrRowPtrA, const int* csrColIndA, const cuComplex* b, float tol, int reorder, cuComplex* x,
                                             int* singularity) {
    VGRE_HOST_ARGS(csrValA, csrRowPtrA, csrColIndA, b, x, singularity);
    return lsv<std::complex<float>>(Method::Lu, handle, n, nnzA, descrA, csrValA, csrRowPtrA, csrColIndA, b, tol, reorder, x, singularity);
}
cusolverStatus_t cusolverSpCcsrlsvqr(cusolverSpHandle_t handle, int m, int nnz, const cusparseMatDescr_t descrA, const cuComplex* csrVal,
                                         const int* csrRowPtr, const int* csrColInd, const cuComplex* b, float tol, int reorder, cuComplex* x,
                                         int* singularity) {
    VGRE_HOST_ARGS(csrVal, csrRowPtr, csrColInd, b, x, singularity);
    return lsv<std::complex<float>>(Method::Qr, handle, m, nnz, descrA, csrVal, csrRowPtr, csrColInd, b, tol, reorder, x, singularity);
}
cusolverStatus_t cusolverSpCcsrlsvqrHost(cusolverSpHandle_t handle, int m, int nnz, const cusparseMatDescr_t descrA, const cuComplex* csrValA,
                                             const int* csrRowPtrA, const int* csrColIndA, const cuComplex* b, float tol, int reorder, cuComplex* x,
                                             int* singularity) {
    VGRE_HOST_ARGS(csrValA, csrRowPtrA, csrColIndA, b, x, singularity);
    return lsv<std::complex<float>>(Method::Qr, handle, m, nnz, descrA, csrValA, csrRowPtrA, csrColIndA, b, tol, reorder, x, singularity);
}
cusolverStatus_t cusolverSpCcsrlsvchol(cusolverSpHandle_t handle, int m, int nnz, const cusparseMatDescr_t descrA, const cuComplex* csrVal,
                                           const int* csrRowPtr, const int* csrColInd, const cuComplex* b, float tol, int reorder, cuComplex* x,
                                           int* singularity) {
    VGRE_HOST_ARGS(csrVal, csrRowPtr, csrColInd, b, x, singularity);
    return lsv<std::complex<float>>(Method::Chol, handle, m, nnz, descrA, csrVal, csrRowPtr, csrColInd, b, tol, reorder, x, singularity);
}
cusolverStatus_t cusolverSpCcsrlsvcholHost(cusolverSpHandle_t handle, int m, int nnz, const cusparseMatDescr_t descrA, const cuComplex* csrVal,
                                               const int* csrRowPtr, const int* csrColInd, const cuComplex* b, float tol, int reorder, cuComplex* x,
                                               int* singularity) {
    VGRE_HOST_ARGS(csrVal, csrRowPtr, csrColInd, b, x, singularity);
    return lsv<std::complex<float>>(Method::Chol, handle, m, nnz, descrA, csrVal, csrRowPtr, csrColInd, b, tol, reorder, x, singularity);
}
cusolverStatus_t cusolverSpCcsrlsqvqrHost(cusolverSpHandle_t handle, int m, int n, int nnz, const cusparseMatDescr_t descrA,
                                              const cuComplex* csrValA, const int* csrRowPtrA, const int* csrColIndA, const cuComplex* b, float tol,
                                              int* rankA, cuComplex* x, int* p, float* min_norm) {
    VGRE_HOST_ARGS(csrValA, csrRowPtrA, csrColIndA, b, rankA, x, p, min_norm);
    return lsqvqr<std::complex<float>>(handle, m, n, nnz, descrA, csrValA, csrRowPtrA, csrColIndA, b, tol, rankA, x, p, min_norm);
}
cusolverStatus_t cusolverSpCcsreigsHost(cusolverSpHandle_t handle, int m, int nnz, const cusparseMatDescr_t descrA, const cuComplex* csrValA,
                                            const int* csrRowPtrA, const int* csrColIndA, cuComplex left_bottom_corner, cuComplex right_upper_corner,
                                            int* num_eigs) {
    VGRE_HOST_ARGS(csrValA, csrRowPtrA, csrColIndA, num_eigs);
    return eigs<std::complex<float>>(handle, m, nnz, descrA, reinterpret_cast<const std::complex<float>*>(csrValA), csrRowPtrA, csrColIndA, left_bottom_corner,
                   right_upper_corner, num_eigs);
}
cusolverStatus_t cusolverSpCcsrzfdHost(cusolverSpHandle_t handle, int n, int nnz, const cusparseMatDescr_t descrA, const cuComplex* csrValA,
                                           const int* csrRowPtrA, const int* csrColIndA, int* P, int* numnz) {
    VGRE_HOST_ARGS(csrValA, csrRowPtrA, csrColIndA, P, numnz);
    return zfd<std::complex<float>>(handle, n, nnz, descrA, csrValA, csrRowPtrA, csrColIndA, P, numnz);
}
cusolverStatus_t cusolverSpCcsrqrBufferInfoBatched(cusolverSpHandle_t handle, int m, int n, int nnz, const cusparseMatDescr_t descrA,
                                                       const cuComplex* csrVal, const int* csrRowPtr, const int* csrColInd, int batchSize,
                                                       csrqrInfo_t info, size_t* internalDataInBytes, size_t* workspaceInBytes) {
    VGRE_HOST_ARGS(csrVal, csrRowPtr, csrColInd, internalDataInBytes, workspaceInBytes);
    return qrBufferInfo<std::complex<float>>(handle, m, n, nnz, descrA, csrVal, csrRowPtr, csrColInd, batchSize, info, internalDataInBytes,
                           workspaceInBytes);
}
cusolverStatus_t cusolverSpCcsrqrsvBatched(cusolverSpHandle_t handle, int m, int n, int nnz, const cusparseMatDescr_t descrA,
                                               const cuComplex* csrValA, const int* csrRowPtrA, const int* csrColIndA, const cuComplex* b, cuComplex* x,
                                               int batchSize, csrqrInfo_t info, void* pBuffer) {
    VGRE_HOST_ARGS(csrValA, csrRowPtrA, csrColIndA, b, x, pBuffer);
    return qrsvBatched<std::complex<float>>(handle, m, n, nnz, descrA, csrValA, csrRowPtrA, csrColIndA, b, x, batchSize, info, pBuffer);
}

cusolverStatus_t cusolverSpZcsrlsvluHost(cusolverSpHandle_t handle, int n, int nnzA, const cusparseMatDescr_t descrA, const cuDoubleComplex* csrValA,
                                             const int* csrRowPtrA, const int* csrColIndA, const cuDoubleComplex* b, double tol, int reorder, cuDoubleComplex* x,
                                             int* singularity) {
    VGRE_HOST_ARGS(csrValA, csrRowPtrA, csrColIndA, b, x, singularity);
    return lsv<std::complex<double>>(Method::Lu, handle, n, nnzA, descrA, csrValA, csrRowPtrA, csrColIndA, b, tol, reorder, x, singularity);
}
cusolverStatus_t cusolverSpZcsrlsvqr(cusolverSpHandle_t handle, int m, int nnz, const cusparseMatDescr_t descrA, const cuDoubleComplex* csrVal,
                                         const int* csrRowPtr, const int* csrColInd, const cuDoubleComplex* b, double tol, int reorder, cuDoubleComplex* x,
                                         int* singularity) {
    VGRE_HOST_ARGS(csrVal, csrRowPtr, csrColInd, b, x, singularity);
    return lsv<std::complex<double>>(Method::Qr, handle, m, nnz, descrA, csrVal, csrRowPtr, csrColInd, b, tol, reorder, x, singularity);
}
cusolverStatus_t cusolverSpZcsrlsvqrHost(cusolverSpHandle_t handle, int m, int nnz, const cusparseMatDescr_t descrA, const cuDoubleComplex* csrValA,
                                             const int* csrRowPtrA, const int* csrColIndA, const cuDoubleComplex* b, double tol, int reorder, cuDoubleComplex* x,
                                             int* singularity) {
    VGRE_HOST_ARGS(csrValA, csrRowPtrA, csrColIndA, b, x, singularity);
    return lsv<std::complex<double>>(Method::Qr, handle, m, nnz, descrA, csrValA, csrRowPtrA, csrColIndA, b, tol, reorder, x, singularity);
}
cusolverStatus_t cusolverSpZcsrlsvchol(cusolverSpHandle_t handle, int m, int nnz, const cusparseMatDescr_t descrA, const cuDoubleComplex* csrVal,
                                           const int* csrRowPtr, const int* csrColInd, const cuDoubleComplex* b, double tol, int reorder, cuDoubleComplex* x,
                                           int* singularity) {
    VGRE_HOST_ARGS(csrVal, csrRowPtr, csrColInd, b, x, singularity);
    return lsv<std::complex<double>>(Method::Chol, handle, m, nnz, descrA, csrVal, csrRowPtr, csrColInd, b, tol, reorder, x, singularity);
}
cusolverStatus_t cusolverSpZcsrlsvcholHost(cusolverSpHandle_t handle, int m, int nnz, const cusparseMatDescr_t descrA, const cuDoubleComplex* csrVal,
                                               const int* csrRowPtr, const int* csrColInd, const cuDoubleComplex* b, double tol, int reorder, cuDoubleComplex* x,
                                               int* singularity) {
    VGRE_HOST_ARGS(csrVal, csrRowPtr, csrColInd, b, x, singularity);
    return lsv<std::complex<double>>(Method::Chol, handle, m, nnz, descrA, csrVal, csrRowPtr, csrColInd, b, tol, reorder, x, singularity);
}
cusolverStatus_t cusolverSpZcsrlsqvqrHost(cusolverSpHandle_t handle, int m, int n, int nnz, const cusparseMatDescr_t descrA,
                                              const cuDoubleComplex* csrValA, const int* csrRowPtrA, const int* csrColIndA, const cuDoubleComplex* b, double tol,
                                              int* rankA, cuDoubleComplex* x, int* p, double* min_norm) {
    VGRE_HOST_ARGS(csrValA, csrRowPtrA, csrColIndA, b, rankA, x, p, min_norm);
    return lsqvqr<std::complex<double>>(handle, m, n, nnz, descrA, csrValA, csrRowPtrA, csrColIndA, b, tol, rankA, x, p, min_norm);
}
cusolverStatus_t cusolverSpZcsreigsHost(cusolverSpHandle_t handle, int m, int nnz, const cusparseMatDescr_t descrA, const cuDoubleComplex* csrValA,
                                            const int* csrRowPtrA, const int* csrColIndA, cuDoubleComplex left_bottom_corner, cuDoubleComplex right_upper_corner,
                                            int* num_eigs) {
    VGRE_HOST_ARGS(csrValA, csrRowPtrA, csrColIndA, num_eigs);
    return eigs<std::complex<double>>(handle, m, nnz, descrA, reinterpret_cast<const std::complex<double>*>(csrValA), csrRowPtrA, csrColIndA, left_bottom_corner,
                   right_upper_corner, num_eigs);
}
cusolverStatus_t cusolverSpZcsrzfdHost(cusolverSpHandle_t handle, int n, int nnz, const cusparseMatDescr_t descrA, const cuDoubleComplex* csrValA,
                                           const int* csrRowPtrA, const int* csrColIndA, int* P, int* numnz) {
    VGRE_HOST_ARGS(csrValA, csrRowPtrA, csrColIndA, P, numnz);
    return zfd<std::complex<double>>(handle, n, nnz, descrA, csrValA, csrRowPtrA, csrColIndA, P, numnz);
}
cusolverStatus_t cusolverSpZcsrqrBufferInfoBatched(cusolverSpHandle_t handle, int m, int n, int nnz, const cusparseMatDescr_t descrA,
                                                       const cuDoubleComplex* csrVal, const int* csrRowPtr, const int* csrColInd, int batchSize,
                                                       csrqrInfo_t info, size_t* internalDataInBytes, size_t* workspaceInBytes) {
    VGRE_HOST_ARGS(csrVal, csrRowPtr, csrColInd, internalDataInBytes, workspaceInBytes);
    return qrBufferInfo<std::complex<double>>(handle, m, n, nnz, descrA, csrVal, csrRowPtr, csrColInd, batchSize, info, internalDataInBytes,
                           workspaceInBytes);
}
cusolverStatus_t cusolverSpZcsrqrsvBatched(cusolverSpHandle_t handle, int m, int n, int nnz, const cusparseMatDescr_t descrA,
                                               const cuDoubleComplex* csrValA, const int* csrRowPtrA, const int* csrColIndA, const cuDoubleComplex* b, cuDoubleComplex* x,
                                               int batchSize, csrqrInfo_t info, void* pBuffer) {
    VGRE_HOST_ARGS(csrValA, csrRowPtrA, csrColIndA, b, x, pBuffer);
    return qrsvBatched<std::complex<double>>(handle, m, n, nnz, descrA, csrValA, csrRowPtrA, csrColIndA, b, x, batchSize, info, pBuffer);
}

// csreigvsi: the shift and the eigenvalue are of the element type
cusolverStatus_t cusolverSpScsreigvsi(cusolverSpHandle_t handle, int m, int nnz, const cusparseMatDescr_t descrA,
                                                  const float* csrValA, const int* csrRowPtrA, const int* csrColIndA, float mu0, const float* x0,
                                                  int maxite, float eps, float* mu, float* x) {
    VGRE_HOST_ARGS(csrValA, csrRowPtrA, csrColIndA, x0, mu, x);
    return eigvsi<float>(handle, m, nnz, descrA, csrValA, csrRowPtrA, csrColIndA, mu0, x0, maxite, eps, mu, x);
}

cusolverStatus_t cusolverSpScsreigvsiHost(cusolverSpHandle_t handle, int m, int nnz, const cusparseMatDescr_t descrA,
                                                  const float* csrValA, const int* csrRowPtrA, const int* csrColIndA, float mu0, const float* x0,
                                                  int maxite, float tol, float* mu, float* x) {
    VGRE_HOST_ARGS(csrValA, csrRowPtrA, csrColIndA, x0, mu, x);
    return eigvsi<float>(handle, m, nnz, descrA, csrValA, csrRowPtrA, csrColIndA, mu0, x0, maxite, tol, mu, x);
}

cusolverStatus_t cusolverSpDcsreigvsi(cusolverSpHandle_t handle, int m, int nnz, const cusparseMatDescr_t descrA,
                                                  const double* csrValA, const int* csrRowPtrA, const int* csrColIndA, double mu0, const double* x0,
                                                  int maxite, double eps, double* mu, double* x) {
    VGRE_HOST_ARGS(csrValA, csrRowPtrA, csrColIndA, x0, mu, x);
    return eigvsi<double>(handle, m, nnz, descrA, csrValA, csrRowPtrA, csrColIndA, mu0, x0, maxite, eps, mu, x);
}

cusolverStatus_t cusolverSpDcsreigvsiHost(cusolverSpHandle_t handle, int m, int nnz, const cusparseMatDescr_t descrA,
                                                  const double* csrValA, const int* csrRowPtrA, const int* csrColIndA, double mu0, const double* x0,
                                                  int maxite, double tol, double* mu, double* x) {
    VGRE_HOST_ARGS(csrValA, csrRowPtrA, csrColIndA, x0, mu, x);
    return eigvsi<double>(handle, m, nnz, descrA, csrValA, csrRowPtrA, csrColIndA, mu0, x0, maxite, tol, mu, x);
}

cusolverStatus_t cusolverSpCcsreigvsi(cusolverSpHandle_t handle, int m, int nnz, const cusparseMatDescr_t descrA,
                                                  const cuComplex* csrValA, const int* csrRowPtrA, const int* csrColIndA, cuComplex mu0, const cuComplex* x0,
                                                  int maxite, float eps, cuComplex* mu, cuComplex* x) {
    VGRE_HOST_ARGS(csrValA, csrRowPtrA, csrColIndA, x0, mu, x);
    return eigvsi<std::complex<float>>(handle, m, nnz, descrA, reinterpret_cast<const std::complex<float>*>(csrValA), csrRowPtrA, csrColIndA, std::complex<float>(mu0.x, mu0.y),
                     reinterpret_cast<const std::complex<float>*>(x0), maxite, eps, reinterpret_cast<std::complex<float>*>(mu), reinterpret_cast<std::complex<float>*>(x));
}

cusolverStatus_t cusolverSpCcsreigvsiHost(cusolverSpHandle_t handle, int m, int nnz, const cusparseMatDescr_t descrA,
                                                  const cuComplex* csrValA, const int* csrRowPtrA, const int* csrColIndA, cuComplex mu0, const cuComplex* x0,
                                                  int maxite, float tol, cuComplex* mu, cuComplex* x) {
    VGRE_HOST_ARGS(csrValA, csrRowPtrA, csrColIndA, x0, mu, x);
    return eigvsi<std::complex<float>>(handle, m, nnz, descrA, reinterpret_cast<const std::complex<float>*>(csrValA), csrRowPtrA, csrColIndA, std::complex<float>(mu0.x, mu0.y),
                     reinterpret_cast<const std::complex<float>*>(x0), maxite, tol, reinterpret_cast<std::complex<float>*>(mu), reinterpret_cast<std::complex<float>*>(x));
}

cusolverStatus_t cusolverSpZcsreigvsi(cusolverSpHandle_t handle, int m, int nnz, const cusparseMatDescr_t descrA,
                                                  const cuDoubleComplex* csrValA, const int* csrRowPtrA, const int* csrColIndA, cuDoubleComplex mu0, const cuDoubleComplex* x0,
                                                  int maxite, double eps, cuDoubleComplex* mu, cuDoubleComplex* x) {
    VGRE_HOST_ARGS(csrValA, csrRowPtrA, csrColIndA, x0, mu, x);
    return eigvsi<std::complex<double>>(handle, m, nnz, descrA, reinterpret_cast<const std::complex<double>*>(csrValA), csrRowPtrA, csrColIndA, std::complex<double>(mu0.x, mu0.y),
                     reinterpret_cast<const std::complex<double>*>(x0), maxite, eps, reinterpret_cast<std::complex<double>*>(mu), reinterpret_cast<std::complex<double>*>(x));
}

cusolverStatus_t cusolverSpZcsreigvsiHost(cusolverSpHandle_t handle, int m, int nnz, const cusparseMatDescr_t descrA,
                                                  const cuDoubleComplex* csrValA, const int* csrRowPtrA, const int* csrColIndA, cuDoubleComplex mu0, const cuDoubleComplex* x0,
                                                  int maxite, double tol, cuDoubleComplex* mu, cuDoubleComplex* x) {
    VGRE_HOST_ARGS(csrValA, csrRowPtrA, csrColIndA, x0, mu, x);
    return eigvsi<std::complex<double>>(handle, m, nnz, descrA, reinterpret_cast<const std::complex<double>*>(csrValA), csrRowPtrA, csrColIndA, std::complex<double>(mu0.x, mu0.y),
                     reinterpret_cast<const std::complex<double>*>(x0), maxite, tol, reinterpret_cast<std::complex<double>*>(mu), reinterpret_cast<std::complex<double>*>(x));
}

}   // extern "C"
