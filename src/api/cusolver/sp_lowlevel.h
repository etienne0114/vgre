// cuSolverSP's low-level preview (cusolverSp_LOWLEVEL_PREVIEW.h): the staged sparse LU (host),
// Cholesky (host and device) and QR (host and device). Each info object keeps the pattern given
// to the analysis; the size query, factorization and setup take values on that same pattern
// (a different one is CUSOLVER_STATUS_INVALID_VALUE), and the factors stay in the info object:
//  - LU: Gilbert-Peierls with threshold partial pivoting (the diagonal is the pivot when
//    |a_kk| >= pivot_threshold * max |a_ik|; 1 is partial pivoting, 0 keeps the diagonal unless
//    it is zero); no column reordering (Q is the identity: the caller reorders, as NVIDIA's
//    samples do). Extract returns P, Q, L with its unit diagonal stored and U, with
//    A(P, Q) = L U (P[i] the row of A that is row i; 0-based), in each descriptor's index base.
//  - Cholesky: G G^H for the Hermitian matrix whose lower triangle is A's (the upper part is not
//    read); Diag gives G's diagonal.
//  - QR: Setup takes the values and a shift mu (the factorization is of A - mu I); Factor
//    factors it (Givens, George-Heath) and, given b and x, also solves; Solve gives the
//    least-squares solution of (A - mu I) x = b for m >= n. b is not modified.
// ZeroPivot: the first k with |pivot k| <= tol (for Cholesky also the first k where the matrix
// is not positive definite), or -1; it returns CUSOLVER_STATUS_SUCCESS either way.
// BufferInfo reports the factors' size from the symbolic analysis (exact for Cholesky and QR;
// for LU the bound of George and Ng, twice R's pattern) and a workspace of m + n elements; a
// NULL pBuffer is invalid. Calls out of order (a size query, factorization or solve before
// the step it needs, or with factors of another element type) are CUSOLVER_STATUS_INVALID_VALUE.
#pragma once

#include "sp_api.h"

#include <complex>
#include <cstring>
#include <type_traits>

struct csrluInfoHost { vgre_spll::LowState s; };
struct csrqrInfoHost { vgre_spll::LowState s; };
struct csrcholInfoHost { vgre_spll::LowState s; };
struct csrcholInfo { vgre_spll::LowState s; };

namespace vgre_spll {
using vgre_la::real_t;
template <class T> using Csr = vgre_sp::Csr<T>;
using St = cusolverStatus_t;
constexpr St kOk = CUSOLVER_STATUS_SUCCESS, kBad = CUSOLVER_STATUS_INVALID_VALUE;

template <class T> constexpr int typeId() {
    return std::is_same<T, float>::value ? 0 : std::is_same<T, double>::value ? 1 : std::is_same<T, std::complex<float>>::value ? 2 : 3;
}
enum Kind { kLu, kChol, kQr };

// nnz of the Cholesky factor of the lower triangle's pattern: row k of L is the union of the
// elimination-tree paths from each j < k with A(k, j) != 0 up to k
inline size_t cholCount(int n, const std::vector<int>& rp, const std::vector<int>& ci) {
    std::vector<int> parent(static_cast<size_t>(n), -1), anc(static_cast<size_t>(n), -1), mark(static_cast<size_t>(n), -1);
    for (int k = 0; k < n; ++k)
        for (int q = rp[static_cast<size_t>(k)]; q < rp[static_cast<size_t>(k) + 1]; ++q)
            for (int j = ci[static_cast<size_t>(q)]; j != -1 && j < k;) {
                const int next = anc[static_cast<size_t>(j)];
                anc[static_cast<size_t>(j)] = k;
                if (next == -1) { parent[static_cast<size_t>(j)] = k; break; }
                j = next;
            }
    size_t count = 0;
    for (int k = 0; k < n; ++k) {
        mark[static_cast<size_t>(k)] = k;
        ++count;   // the diagonal
        for (int q = rp[static_cast<size_t>(k)]; q < rp[static_cast<size_t>(k) + 1]; ++q)
            for (int j = ci[static_cast<size_t>(q)]; j < k && mark[static_cast<size_t>(j)] != k; j = parent[static_cast<size_t>(j)]) {
                mark[static_cast<size_t>(j)] = k;
                ++count;
            }
    }
    return count;
}

inline St analyze(LowState* s, cusolverSpHandle_t h, int m, int n, int nnz, const cusparseMatDescr_t d, const int* rowPtr,
                  const int* colInd, Kind kind) {
    if (const St st = vgre_spapi::checkDescr(h, m, n, nnz, d)) return st;
    if (!s || (kind != kQr && m != n) || (kind == kQr && m < n)) return kBad;
    std::vector<int> rp, ci;
    if (!vgre_spapi::pattern(m, n, nnz, d, rowPtr, colInd, rp, ci)) return kBad;
    *s = LowState{};
    s->m = m;
    s->n = n;
    s->nnz = nnz;
    s->rp = std::move(rp);
    s->ci = std::move(ci);
    s->symbolicNnz = kind == kChol ? cholCount(n, s->rp, s->ci)
                     : kind == kQr ? vgre_spapi::symbolicR(m, n, s->rp, s->ci)
                                   : 2 * vgre_spapi::symbolicR(m, n, s->rp, s->ci);
    s->stage = kAnalyzed;
    return kOk;
}

// values on the analyzed pattern
template <class T, class C> St values(const LowState* s, cusolverSpHandle_t h, int m, int n, int nnz, const cusparseMatDescr_t d,
                                      const C* val, const int* rowPtr, const int* colInd, Csr<T>& A) {
    if (const St st = vgre_spapi::checkDescr(h, m, n, nnz, d)) return st;
    if (!s || s->stage < kAnalyzed || m != s->m || n != s->n || nnz != s->nnz) return kBad;
    if (const St st = vgre_spapi::load<T>(m, n, nnz, d, val, rowPtr, colInd, A)) return st;
    if (A.rp != s->rp || A.ci != s->ci) return kBad;
    return kOk;
}

template <class T, class C> St bufferInfo(const LowState* s, cusolverSpHandle_t h, int m, int n, int nnz, const cusparseMatDescr_t d,
                                          const C* val, const int* rowPtr, const int* colInd, size_t* internalBytes, size_t* workBytes) {
    Csr<T> A;
    if (const St st = values<T>(s, h, m, n, nnz, d, val, rowPtr, colInd, A)) return st;
    if (!internalBytes || !workBytes) return kBad;
    *internalBytes = s->symbolicNnz * (sizeof(T) + sizeof(int)) + (static_cast<size_t>(n) + 1) * sizeof(int) * 3;
    *workBytes = (static_cast<size_t>(m) + static_cast<size_t>(n)) * sizeof(T);
    return kOk;
}

// the factors of type T, or null (out of order / another type)
template <class F, class T> F* factorsOf(LowState* s) {
    if (!s || s->stage < kFactored || s->type != typeId<T>() || !s->factors) return nullptr;
    return static_cast<F*>(s->factors.get());
}

// ── LU (host) ───────────────────────────────────────────────────────────────
template <class T, class C, class R> St luFactor(LowState* s, cusolverSpHandle_t h, int n, int nnz, const cusparseMatDescr_t d, const C* val,
                                                 const int* rowPtr, const int* colInd, R threshold, void* buffer) {
    Csr<T> A;
    if (const St st = values<T>(s, h, n, n, nnz, d, val, rowPtr, colInd, A)) return st;
    if (!(threshold >= R(0) && threshold <= R(1)) || !buffer) return kBad;
    auto f = std::make_shared<vgre_sp::Lu<T>>();
    f->factor(vgre_sp::toCsc(A), threshold);
    s->factors = f;
    s->type = typeId<T>();
    s->stage = kFactored;
    return kOk;
}
template <class T, class R> St luZeroPivot(LowState* s, cusolverSpHandle_t h, R tol, int* position) {
    if (!h) return CUSOLVER_STATUS_NOT_INITIALIZED;
    auto* f = factorsOf<vgre_sp::Lu<T>, T>(s);
    if (!f || !position) return kBad;
    *position = f->singular(tol > R(0) ? tol : R(0));
    return kOk;
}
template <class T, class C> St luSolve(LowState* s, cusolverSpHandle_t h, int n, const C* b, C* x, void* buffer) {
    if (!h) return CUSOLVER_STATUS_NOT_INITIALIZED;
    auto* f = factorsOf<vgre_sp::Lu<T>, T>(s);
    if (!f || n != s->n || !b || !x || !buffer) return kBad;
    f->solve(reinterpret_cast<const T*>(b), reinterpret_cast<T*>(x));
    return kOk;
}
inline St luNnz(LowState* s, cusolverSpHandle_t h, int* nnzL, int* nnzU) {
    if (!h) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (!s || s->stage < kFactored || !s->factors || !nnzL || !nnzU) return kBad;
    // the factors' sizes do not depend on the element type: read them through any Lu<T>
    size_t li = 0, ui = 0;
    switch (s->type) {
    case 0: { auto* f = static_cast<vgre_sp::Lu<float>*>(s->factors.get()); li = f->Li.size(); ui = f->Ui.size(); break; }
    case 1: { auto* f = static_cast<vgre_sp::Lu<double>*>(s->factors.get()); li = f->Li.size(); ui = f->Ui.size(); break; }
    case 2: { auto* f = static_cast<vgre_sp::Lu<std::complex<float>>*>(s->factors.get()); li = f->Li.size(); ui = f->Ui.size(); break; }
    default: { auto* f = static_cast<vgre_sp::Lu<std::complex<double>>*>(s->factors.get()); li = f->Li.size(); ui = f->Ui.size(); break; }
    }
    *nnzL = static_cast<int>(li) + s->n;   // with the unit diagonal
    *nnzU = static_cast<int>(ui);
    return kOk;
}
// P, Q (0-based), L (unit diagonal stored, last in each row) and U (diagonal first) as CSR
template <class T, class C> St luExtract(LowState* s, cusolverSpHandle_t h, int* P, int* Q, const cusparseMatDescr_t dL, C* valL, int* rpL,
                                         int* ciL, const cusparseMatDescr_t dU, C* valU, int* rpU, int* ciU, void* buffer) {
    if (!h) return CUSOLVER_STATUS_NOT_INITIALIZED;
    auto* f = factorsOf<vgre_sp::Lu<T>, T>(s);
    if (!f || !P || !Q || !dL || !dU || !valL || !rpL || !ciL || !valU || !rpU || !ciU || !buffer) return kBad;
    for (const cusparseMatDescr_t d : {dL, dU}) {
        const cusparseIndexBase_t b = cusparseGetMatIndexBase(d);
        if (b != CUSPARSE_INDEX_BASE_ZERO && b != CUSPARSE_INDEX_BASE_ONE) return kBad;
    }
    const int n = f->n, bL = vgre_spapi::baseOf(dL), bU = vgre_spapi::baseOf(dU);
    for (int r = 0; r < n; ++r) P[f->pinv[static_cast<size_t>(r)]] = r;
    for (int j = 0; j < n; ++j) Q[j] = j;
    // L: columns (rows in pivot order) to rows, then the unit diagonal; visiting the columns in
    // order leaves each row's entries sorted
    std::vector<std::vector<std::pair<int, T>>> Lr(static_cast<size_t>(n)), Ur(static_cast<size_t>(n));
    for (int j = 0; j < n; ++j) {
        for (int q = f->Lp[static_cast<size_t>(j)]; q < f->Lp[static_cast<size_t>(j) + 1]; ++q)
            Lr[static_cast<size_t>(f->Li[static_cast<size_t>(q)])].push_back({j, f->Lx[static_cast<size_t>(q)]});
        for (int q = f->Up[static_cast<size_t>(j)]; q < f->Up[static_cast<size_t>(j) + 1]; ++q)
            Ur[static_cast<size_t>(f->Ui[static_cast<size_t>(q)])].push_back({j, f->Ux[static_cast<size_t>(q)]});
    }
    T* lv = reinterpret_cast<T*>(valL);
    T* uv = reinterpret_cast<T*>(valU);
    int nl = 0, nu = 0;
    for (int i = 0; i < n; ++i) {
        auto& l = Lr[static_cast<size_t>(i)];
        auto& u = Ur[static_cast<size_t>(i)];
        rpL[i] = nl + bL;
        for (const auto& e : l) { ciL[nl] = e.first + bL; lv[nl++] = e.second; }
        ciL[nl] = i + bL;
        lv[nl++] = T(1);
        rpU[i] = nu + bU;
        for (const auto& e : u) { ciU[nu] = e.first + bU; uv[nu++] = e.second; }
    }
    rpL[n] = nl + bL;
    rpU[n] = nu + bU;
    return kOk;
}

// ── Cholesky (host and device) ──────────────────────────────────────────────
template <class T, class C> St cholFactor(LowState* s, cusolverSpHandle_t h, int n, int nnz, const cusparseMatDescr_t d, const C* val,
                                          const int* rowPtr, const int* colInd, void* buffer) {
    Csr<T> A;
    if (const St st = values<T>(s, h, n, n, nnz, d, val, rowPtr, colInd, A)) return st;
    if (!buffer) return kBad;
    auto f = std::make_shared<vgre_sp::Chol<T>>();
    f->factor(A);
    s->factors = f;
    s->type = typeId<T>();
    s->stage = kFactored;
    return kOk;
}
template <class T, class R> St cholZeroPivot(LowState* s, cusolverSpHandle_t h, R tol, int* position) {
    if (!h) return CUSOLVER_STATUS_NOT_INITIALIZED;
    auto* f = factorsOf<vgre_sp::Chol<T>, T>(s);
    if (!f || !position) return kBad;
    *position = f->singular(tol > R(0) ? tol : R(0));
    return kOk;
}
template <class T, class C> St cholSolve(LowState* s, cusolverSpHandle_t h, int n, const C* b, C* x, void* buffer) {
    if (!h) return CUSOLVER_STATUS_NOT_INITIALIZED;
    auto* f = factorsOf<vgre_sp::Chol<T>, T>(s);
    if (!f || f->notPD >= 0 || n != s->n || !b || !x || !buffer) return kBad;
    f->solve(reinterpret_cast<const T*>(b), reinterpret_cast<T*>(x));
    return kOk;
}
// G's diagonal (real); entries past a failed step are 0
template <class T, class R> St cholDiag(LowState* s, cusolverSpHandle_t h, R* diag) {
    if (!h) return CUSOLVER_STATUS_NOT_INITIALIZED;
    auto* f = factorsOf<vgre_sp::Chol<T>, T>(s);
    if (!f || !diag) return kBad;
    for (int k = 0; k < f->n; ++k)
        diag[k] = !f->G[static_cast<size_t>(k)].empty() && f->G[static_cast<size_t>(k)][0].first == k ? f->gdiag(k) : R(0);
    return kOk;
}

// ── QR (host and device) ────────────────────────────────────────────────────
template <class T, class C> St qrSetup(LowState* s, cusolverSpHandle_t h, int m, int n, int nnz, const cusparseMatDescr_t d, const C* val,
                                       const int* rowPtr, const int* colInd, C mu) {
    auto A = std::make_shared<Csr<T>>();
    if (const St st = values<T>(s, h, m, n, nnz, d, val, rowPtr, colInd, *A)) return st;
    s->matrix = A;
    s->mu.resize(sizeof(T));
    std::memcpy(s->mu.data(), &mu, sizeof(T));
    s->factors.reset();
    s->type = typeId<T>();
    s->stage = kSetup;
    return kOk;
}
template <class T> T shiftOf(const LowState& s) {
    T mu;
    std::memcpy(&mu, s.mu.data(), sizeof(T));
    return mu;
}
template <class T, class C> St qrSolveWith(vgre_sp::Qr<T>& f, int m, const C* b, C* x) {
    (void)m;
    f.solve(reinterpret_cast<const T*>(b), reinterpret_cast<T*>(x));
    return kOk;
}
// factor A - mu I; with b and x, also x = argmin ||(A - mu I) x - b||
template <class T, class C> St qrFactor(LowState* s, cusolverSpHandle_t h, int m, int n, int nnz, C* b, C* x, void* buffer) {
    if (!h) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (!s || s->stage < kSetup || s->type != typeId<T>() || m != s->m || n != s->n || nnz != s->nnz || !buffer || (!b != !x))
        return kBad;
    auto f = std::make_shared<vgre_sp::Qr<T>>();
    f->factor(*static_cast<const Csr<T>*>(s->matrix.get()), shiftOf<T>(*s));
    s->factors = f;
    s->stage = kFactored;
    if (b) return qrSolveWith(*f, m, b, x);
    return kOk;
}
template <class T, class R> St qrZeroPivot(LowState* s, cusolverSpHandle_t h, R tol, int* position) {
    if (!h) return CUSOLVER_STATUS_NOT_INITIALIZED;
    auto* f = factorsOf<vgre_sp::Qr<T>, T>(s);
    if (!f || !position) return kBad;
    *position = f->singular(tol > R(0) ? tol : R(0));
    return kOk;
}
template <class T, class C> St qrSolve(LowState* s, cusolverSpHandle_t h, int m, int n, C* b, C* x, void* buffer) {
    if (!h) return CUSOLVER_STATUS_NOT_INITIALIZED;
    auto* f = factorsOf<vgre_sp::Qr<T>, T>(s);
    if (!f || m != s->m || n != s->n || !b || !x || !buffer) return kBad;
    return qrSolveWith(*f, m, b, x);
}

// ── info objects ────────────────────────────────────────────────────────────
template <class I> St create(I** info) {
    if (!info) return kBad;
    *info = new I();
    return kOk;
}
template <class I> St destroy(I* info) {
    if (!info) return kBad;
    delete info;
    return kOk;
}
}  // namespace vgre_spll
