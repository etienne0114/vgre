// cuSolverRF against its definition: every function of cusolverRf.h. The factors of A(P, Q)
// (P from partial pivoting of a random sparse matrix, Q a random column order) are built here
// with their symbolic fill; each refactorization of new values in the same pattern is compared
// entry by entry with an independent dense LU without pivoting of the new A(P, Q) — Doolittle
// for the unit-L diagonal settings, Crout for the unit-U ones — and each solve with the residual
// of A x = f. Both matrix formats, the four unit-diagonal settings, host and device setup, the
// bundled and split extractions, the device factors the handle keeps current, zero pivots and
// boosting, the algorithm pairs, the reset checks and fast mode, the batched calls with a
// matrix failing at a known row, and the documented statuses.

#include "vgre/api/cusolver_shim.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <set>
#include <vector>

extern "C" {
int cudaMalloc(void** p, size_t n);
int cudaFree(void* p);
int cudaMemcpy(void* dst, const void* src, size_t n, int kind);   // 1 host->device, 2 device->host
}

static int g_checks = 0, g_fail = 0;
#define CHECK(c, ...)                                \
    do {                                             \
        ++g_checks;                                  \
        if (!(c)) {                                  \
            ++g_fail;                                \
            std::printf("FAIL line %d: ", __LINE__); \
            std::printf(__VA_ARGS__);                \
            std::printf("\n");                       \
        }                                            \
    } while (0)

static std::mt19937 rng(20261228);
static double urand(double a, double b) { return std::uniform_real_distribution<double>(a, b)(rng); }

using Dense = std::vector<double>;   // row-major n x n
struct Problem {
    int n = 0;
    std::vector<std::set<int>> aPat;   // A's pattern by row
    std::vector<int> P, Q;             // M(i, j) = A(P[i], Q[j])
    std::vector<std::set<int>> mPat;   // A(P, Q) closed under fill
    Dense a;                           // A's first values
};

// x = A^{-1} b, Gaussian elimination with partial pivoting
static std::vector<double> denseSolve(int n, Dense A, std::vector<double> b) {
    for (int k = 0; k < n; ++k) {
        int p = k;
        for (int i = k + 1; i < n; ++i)
            if (std::fabs(A[i * n + k]) > std::fabs(A[p * n + k])) p = i;
        for (int j = 0; j < n; ++j) std::swap(A[k * n + j], A[p * n + j]);
        std::swap(b[k], b[p]);
        for (int i = k + 1; i < n; ++i) {
            const double f = A[i * n + k] / A[k * n + k];
            for (int j = k; j < n; ++j) A[i * n + j] -= f * A[k * n + j];
            b[i] -= f * b[k];
        }
    }
    for (int i = n - 1; i >= 0; --i) {
        double s = b[i];
        for (int j = i + 1; j < n; ++j) s -= A[i * n + j] * b[j];
        b[i] = s / A[i * n + i];
    }
    return b;
}

static Dense permuted(const Problem& p, const Dense& a) {
    const int n = p.n;
    Dense m(static_cast<size_t>(n) * n);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) m[i * n + j] = a[p.P[i] * n + p.Q[j]];
    return m;
}

// L U = M without pivoting: Doolittle (unit L) or Crout (unit U)
static void denseLU(int n, const Dense& M, bool unitL, Dense& L, Dense& U) {
    Dense W = M;
    for (int k = 0; k < n; ++k)
        for (int i = k + 1; i < n; ++i) {
            const double f = W[i * n + k] / W[k * n + k];
            W[i * n + k] = f;
            for (int j = k + 1; j < n; ++j) W[i * n + j] -= f * W[k * n + j];
        }
    L.assign(static_cast<size_t>(n) * n, 0.0);
    U.assign(static_cast<size_t>(n) * n, 0.0);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < i; ++j) L[i * n + j] = W[i * n + j];
        L[i * n + i] = 1;
        for (int j = i; j < n; ++j) U[i * n + j] = W[i * n + j];
    }
    if (!unitL)   // L D, D^{-1} U with D = diag(U)
        for (int i = 0; i < n; ++i) {
            const double d = U[i * n + i];
            for (int r = i; r < n; ++r) L[r * n + i] *= d;
            for (int c = i; c < n; ++c) U[i * n + c] /= d;
        }
}

static Problem makeProblem(int n) {
    Problem p;
    p.n = n;
    p.aPat.assign(n, {});
    p.a.assign(static_cast<size_t>(n) * n, 0.0);
    for (int i = 0; i < n; ++i) {
        p.aPat[i].insert(i);
        for (int t = 0; t < 3; ++t) p.aPat[i].insert(static_cast<int>(rng() % n));
        for (int j : p.aPat[i]) p.a[i * n + j] = urand(-1, 1) + (j == i ? (urand(0, 1) < 0.5 ? 0.05 : 2.0) : 0.0);
    }
    p.Q.resize(n);
    std::iota(p.Q.begin(), p.Q.end(), 0);
    std::shuffle(p.Q.begin(), p.Q.end(), rng);
    // P: the row order partial pivoting chooses on A(:, Q)
    Dense B(static_cast<size_t>(n) * n);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) B[i * n + j] = p.a[i * n + p.Q[j]];
    std::vector<int> rows(n);
    std::iota(rows.begin(), rows.end(), 0);
    for (int k = 0; k < n; ++k) {
        int piv = k;
        for (int i = k + 1; i < n; ++i)
            if (std::fabs(B[i * n + k]) > std::fabs(B[piv * n + k])) piv = i;
        for (int j = 0; j < n; ++j) std::swap(B[k * n + j], B[piv * n + j]);
        std::swap(rows[k], rows[piv]);
        for (int i = k + 1; i < n; ++i) {
            const double f = B[i * n + k] / B[k * n + k];
            for (int j = k; j < n; ++j) B[i * n + j] -= f * B[k * n + j];
        }
    }
    p.P = rows;
    // the symbolic fill of A(P, Q)
    std::vector<int> pinv(n), qinv(n);
    for (int i = 0; i < n; ++i) { pinv[p.P[i]] = i; qinv[p.Q[i]] = i; }
    p.mPat.assign(n, {});
    for (int r = 0; r < n; ++r)
        for (int c : p.aPat[r]) p.mPat[pinv[r]].insert(qinv[c]);
    for (int i = 0; i < n; ++i)
        for (auto it = p.mPat[i].begin(); it != p.mPat[i].end() && *it < i; ++it)
            for (int j : p.mPat[*it])
                if (j > *it) p.mPat[i].insert(j);   // set iteration stays valid; later columns are visited
    return p;
}

// new values on A's pattern
static Dense revalue(const Problem& p, double spread) {
    Dense a(p.a.size(), 0.0);
    for (int i = 0; i < p.n; ++i)
        for (int j : p.aPat[i]) a[i * p.n + j] = p.a[i * p.n + j] * (1 + urand(-spread, spread));
    return a;
}

struct Compressed {
    std::vector<int> ptr, idx;
    std::vector<double> val;
    int nnz() const { return static_cast<int>(val.size()); }
};
// the entries of `pat` (by row) with values from `v` (row-major), as CSR or CSC
static Compressed compress(int n, const std::vector<std::set<int>>& pat, const Dense& v, bool csc) {
    Compressed c;
    c.ptr.assign(n + 1, 0);
    for (int o = 0; o < n; ++o) {
        for (int k = 0; k < n; ++k) {
            const int i = csc ? k : o, j = csc ? o : k;
            if (pat[i].count(j)) { c.idx.push_back(k); c.val.push_back(v[i * n + j]); }
        }
        c.ptr[o + 1] = static_cast<int>(c.val.size());
    }
    return c;
}
static Compressed compressA(const Problem& p, const Dense& a, bool csc) { return compress(p.n, p.aPat, a, csc); }

// the patterns of L and U for a unit-diagonal setting
static void factorPatterns(const Problem& p, cusolverRfUnitDiagonal_t d, std::vector<std::set<int>>& lp,
                           std::vector<std::set<int>>& up) {
    const bool unitL = d == CUSOLVERRF_UNIT_DIAGONAL_STORED_L || d == CUSOLVERRF_UNIT_DIAGONAL_ASSUMED_L;
    const bool stored = d == CUSOLVERRF_UNIT_DIAGONAL_STORED_L || d == CUSOLVERRF_UNIT_DIAGONAL_STORED_U;
    lp.assign(p.n, {});
    up.assign(p.n, {});
    for (int i = 0; i < p.n; ++i)
        for (int j : p.mPat[i]) {
            if (j < i) lp[i].insert(j);
            if (j > i) up[i].insert(j);
        }
    for (int i = 0; i < p.n; ++i) {
        if (!unitL || stored) lp[i].insert(i);
        if (unitL || stored) up[i].insert(i);
    }
}

static int setupHost(cusolverRfHandle_t h, const Problem& p, const Compressed& A, Compressed& L, Compressed& U) {
    std::vector<int> P = p.P, Q = p.Q;
    return cusolverRfSetupHost(p.n, A.nnz(), const_cast<int*>(A.ptr.data()), const_cast<int*>(A.idx.data()),
                               const_cast<double*>(A.val.data()), L.nnz(), L.ptr.data(), L.idx.data(), L.val.data(),
                               U.nnz(), U.ptr.data(), U.idx.data(), U.val.data(), P.data(), Q.data(), h);
}

// a host copy in device memory
template <class T> static T* dev(const std::vector<T>& v) {
    void* p = nullptr;
    cudaMalloc(&p, std::max<size_t>(1, v.size()) * sizeof(T));
    cudaMemcpy(p, v.data(), v.size() * sizeof(T), 1);
    return static_cast<T*>(p);
}

// the dense matrix of a compressed one
static Dense expand(int n, const int* ptr, const int* idx, const double* val, bool csc) {
    Dense d(static_cast<size_t>(n) * n, 0.0);
    for (int o = 0; o < n; ++o)
        for (int k = ptr[o]; k < ptr[o + 1]; ++k) d[csc ? idx[k] * n + o : o * n + idx[k]] = val[k];
    return d;
}
static bool sortedCompressed(int n, const int* ptr, const int* idx) {
    for (int o = 0; o < n; ++o)
        for (int k = ptr[o] + 1; k < ptr[o + 1]; ++k)
            if (idx[k] <= idx[k - 1]) return false;
    return ptr[0] == 0;
}
static double maxDiff(const Dense& a, const Dense& b) {
    double m = 0;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
    return m;
}
static double relResidual(int n, const Dense& A, const double* x, const double* f) {
    double r = 0, s = 0;
    for (int i = 0; i < n; ++i) {
        double t = -f[i];
        for (int j = 0; j < n; ++j) t += A[i * n + j] * x[j];
        r = std::max(r, std::fabs(t));
        s = std::max(s, std::fabs(f[i]));
    }
    return r / s;
}

// the extracted split factors against the dense LU of A(P, Q); the unit diagonal stored or not
static void checkSplit(cusolverRfHandle_t h, const Problem& p, const Dense& a, cusolverRfUnitDiagonal_t d, bool csc,
                       const char* what) {
    const int n = p.n;
    int nl = 0, nu = 0, *lp = nullptr, *li = nullptr, *up = nullptr, *ui = nullptr;
    double *lx = nullptr, *ux = nullptr;
    CHECK(cusolverRfExtractSplitFactorsHost(h, &nl, &lp, &li, &lx, &nu, &up, &ui, &ux) == CUSOLVER_STATUS_SUCCESS, "%s split",
          what);
    if (!lp) return;
    const bool unitL = d == CUSOLVERRF_UNIT_DIAGONAL_STORED_L || d == CUSOLVERRF_UNIT_DIAGONAL_ASSUMED_L;
    std::vector<std::set<int>> lpat, upat;
    factorPatterns(p, d, lpat, upat);
    int el = 0, eu = 0;
    for (int i = 0; i < n; ++i) { el += static_cast<int>(lpat[i].size()); eu += static_cast<int>(upat[i].size()); }
    CHECK(nl == el && nu == eu && lp[n] == nl && up[n] == nu, "%s nnz L %d/%d U %d/%d", what, nl, el, nu, eu);
    CHECK(sortedCompressed(n, lp, li) && sortedCompressed(n, up, ui), "%s sorted", what);
    Dense L, U;
    denseLU(n, permuted(p, a), unitL, L, U);
    Dense gotL = expand(n, lp, li, lx, csc), gotU = expand(n, up, ui, ux, csc);
    // an assumed unit diagonal is not in the arrays
    for (int i = 0; i < n; ++i) {
        if (unitL && gotL[i * n + i] == 0) gotL[i * n + i] = 1;
        if (!unitL && gotU[i * n + i] == 0) gotU[i * n + i] = 1;
    }
    double scale = 0;
    for (double v : L) scale = std::max(scale, std::fabs(v));
    for (double v : U) scale = std::max(scale, std::fabs(v));
    const double eL = maxDiff(gotL, L), eU = maxDiff(gotU, U);
    CHECK(eL <= 1e-10 * scale && eU <= 1e-10 * scale, "%s L err %.3g U err %.3g (scale %.3g)", what, eL, eU, scale);
    std::free(lp); std::free(li); std::free(lx); std::free(up); std::free(ui); std::free(ux);
}

// bundled factors: M = (L - I) + U or L + (U - I), host extraction (in the format) and device
static void checkBundled(cusolverRfHandle_t h, const Problem& p, const Dense& a, bool unitL, bool csc, const char* what) {
    const int n = p.n;
    Dense L, U;
    denseLU(n, permuted(p, a), unitL, L, U);
    Dense want(static_cast<size_t>(n) * n);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) want[i * n + j] = j < i ? L[i * n + j] : j > i ? U[i * n + j] : unitL ? U[i * n + i] : L[i * n + i];
    int nm = 0, *mp = nullptr, *mi = nullptr;
    double* mx = nullptr;
    CHECK(cusolverRfExtractBundledFactorsHost(h, &nm, &mp, &mi, &mx) == CUSOLVER_STATUS_SUCCESS, "%s bundled", what);
    if (!mp) return;
    int expect = 0;
    for (int i = 0; i < n; ++i) expect += static_cast<int>(p.mPat[i].size() + (p.mPat[i].count(i) ? 0 : 1));
    CHECK(nm == expect && mp[n] == nm && sortedCompressed(n, mp, mi), "%s bundled nnz %d/%d", what, nm, expect);
    double scale = 0;
    for (double v : want) scale = std::max(scale, std::fabs(v));
    const double e = maxDiff(expand(n, mp, mi, mx, csc), want);
    CHECK(e <= 1e-10 * scale, "%s bundled err %.3g", what, e);
    std::free(mp); std::free(mi); std::free(mx);
}

static std::vector<double> rhs(int n, int cols, int ld) {
    std::vector<double> f(static_cast<size_t>(ld) * cols, 7.0);   // padding rows must stay
    for (int c = 0; c < cols; ++c)
        for (int i = 0; i < n; ++i) f[c * ld + i] = urand(-1, 1);
    return f;
}

static void checkSolve(cusolverRfHandle_t h, const Problem& p, const Dense& a, const char* what) {
    const int n = p.n, nrhs = 2, ldxf = n + 3, ldt = n + 1;
    std::vector<double> f = rhs(n, nrhs, ldxf), x = f, temp(static_cast<size_t>(ldt) * nrhs);
    std::vector<int> P = p.P, Q = p.Q;
    CHECK(cusolverRfSolve(h, P.data(), Q.data(), nrhs, temp.data(), ldt, x.data(), ldxf) == CUSOLVER_STATUS_SUCCESS,
          "%s solve", what);
    for (int c = 0; c < nrhs; ++c) {
        const double r = relResidual(n, a, &x[c * ldxf], &f[c * ldxf]);
        CHECK(r < 1e-10, "%s residual col %d %.3g", what, c, r);
        const std::vector<double> ref = denseSolve(n, a, std::vector<double>(f.begin() + c * ldxf, f.begin() + c * ldxf + n));
        double e = 0;
        for (int i = 0; i < n; ++i) e = std::max(e, std::fabs(ref[i] - x[c * ldxf + i]));
        CHECK(e < 1e-8, "%s vs dense solve %.3g", what, e);
        for (int i = n; i < ldxf; ++i) CHECK(x[c * ldxf + i] == 7.0, "%s padding touched", what);
    }
}

// the whole single-matrix flow for one format / unit-diagonal setting, host or device setup
static void testFlow(cusolverRfMatrixFormat_t fmt, cusolverRfUnitDiagonal_t d, bool device, int n) {
    char what[96];
    std::snprintf(what, sizeof what, "flow fmt %d diag %d %s n %d", fmt, d, device ? "device" : "host", n);
    const bool csc = fmt == CUSOLVERRF_MATRIX_FORMAT_CSC;
    const bool unitL = d == CUSOLVERRF_UNIT_DIAGONAL_STORED_L || d == CUSOLVERRF_UNIT_DIAGONAL_ASSUMED_L;
    Problem p = makeProblem(n);
    std::vector<std::set<int>> lpat, upat;
    factorPatterns(p, d, lpat, upat);
    Dense L1, U1;
    denseLU(n, permuted(p, p.a), unitL, L1, U1);
    Compressed A = compressA(p, p.a, csc), L = compress(n, lpat, L1, csc), U = compress(n, upat, U1, csc);
    cusolverRfHandle_t h = nullptr;
    CHECK(cusolverRfCreate(&h) == CUSOLVER_STATUS_SUCCESS && h, "%s create", what);
    CHECK(cusolverRfSetMatrixFormat(h, fmt, d) == CUSOLVER_STATUS_SUCCESS, "%s format", what);
    if (!device) {
        CHECK(setupHost(h, p, A, L, U) == CUSOLVER_STATUS_SUCCESS, "%s setup", what);
    } else {
        int *ap = dev(A.ptr), *ai = dev(A.idx), *lp = dev(L.ptr), *li = dev(L.idx), *up = dev(U.ptr), *ui = dev(U.idx);
        int *P = dev(p.P), *Q = dev(p.Q);
        double *ax = dev(A.val), *lx = dev(L.val), *ux = dev(U.val);
        CHECK(cusolverRfSetupDevice(n, A.nnz(), ap, ai, ax, L.nnz(), lp, li, lx, U.nnz(), up, ui, ux, P, Q, h) ==
                  CUSOLVER_STATUS_SUCCESS,
              "%s setup device", what);
        for (void* q : {(void*)ap, (void*)ai, (void*)lp, (void*)li, (void*)up, (void*)ui, (void*)P, (void*)Q, (void*)ax,
                        (void*)lx, (void*)ux})
            cudaFree(q);
    }
    // before any refactorization the handle holds the factors it was given
    checkSplit(h, p, p.a, d, csc, what);
    CHECK(cusolverRfAnalyze(h) == CUSOLVER_STATUS_SUCCESS, "%s analyze", what);
    CHECK(cusolverRfRefactor(h) == CUSOLVER_STATUS_SUCCESS, "%s refactor 1", what);
    checkSplit(h, p, p.a, d, csc, what);
    checkSolve(h, p, p.a, what);
    int nm = 0, *dMp = nullptr, *dMi = nullptr;
    double* dMx = nullptr;
    CHECK(cusolverRfAccessBundledFactorsDevice(h, &nm, &dMp, &dMi, &dMx) == CUSOLVER_STATUS_SUCCESS && dMx, "%s access",
          what);
    for (int round = 0; round < 3; ++round) {
        const Dense a2 = revalue(p, 0.3);
        Compressed A2 = compressA(p, a2, csc);
        std::vector<int> P = p.P, Q = p.Q;
        CHECK(cusolverRfResetValues(n, A2.nnz(), A2.ptr.data(), A2.idx.data(), A2.val.data(), P.data(), Q.data(), h) ==
                  CUSOLVER_STATUS_SUCCESS,
              "%s reset", what);
        CHECK(cusolverRfRefactor(h) == CUSOLVER_STATUS_SUCCESS, "%s refactor", what);
        checkSplit(h, p, a2, d, csc, what);
        checkBundled(h, p, a2, unitL, csc, what);
        checkSolve(h, p, a2, what);
        // the device factors follow each refactorization (always CSR)
        std::vector<int> mp(n + 1), mi(nm);
        std::vector<double> mx(nm);
        cudaMemcpy(mp.data(), dMp, mp.size() * sizeof(int), 2);
        cudaMemcpy(mi.data(), dMi, mi.size() * sizeof(int), 2);
        cudaMemcpy(mx.data(), dMx, mx.size() * sizeof(double), 2);
        Dense Lr, Ur;
        denseLU(n, permuted(p, a2), unitL, Lr, Ur);
        double e = 0;
        bool ok = mp[n] == nm && sortedCompressed(n, mp.data(), mi.data());
        for (int i = 0; ok && i < n; ++i)
            for (int k = mp[i]; k < mp[i + 1]; ++k) {
                const int j = mi[k];
                const double w = j < i ? Lr[i * n + j] : j > i ? Ur[i * n + j] : unitL ? Ur[i * n + i] : Lr[i * n + i];
                e = std::max(e, std::fabs(mx[k] - w) / std::max(1.0, std::fabs(w)));
            }
        CHECK(ok && e < 1e-10, "%s device factors round %d err %.3g", what, round, e);
    }
    CHECK(cusolverRfDestroy(h) == CUSOLVER_STATUS_SUCCESS, "%s destroy", what);
}

static void testDefaultsAndSetters() {
    cusolverRfHandle_t h = nullptr;
    CHECK(cusolverRfCreate(&h) == CUSOLVER_STATUS_SUCCESS, "create");
    CHECK(cusolverRfCreate(nullptr) == CUSOLVER_STATUS_INVALID_VALUE, "create null");
    cusolverRfMatrixFormat_t f;
    cusolverRfUnitDiagonal_t d;
    CHECK(cusolverRfGetMatrixFormat(h, &f, &d) == CUSOLVER_STATUS_SUCCESS && f == CUSOLVERRF_MATRIX_FORMAT_CSR &&
              d == CUSOLVERRF_UNIT_DIAGONAL_STORED_L,
          "default format");
    double z = -1, b = -1;
    CHECK(cusolverRfGetNumericProperties(h, &z, &b) == CUSOLVER_STATUS_SUCCESS && z == 0 && b == 0, "default numeric");
    cusolverRfNumericBoostReport_t r;
    CHECK(cusolverRfGetNumericBoostReport(h, &r) == CUSOLVER_STATUS_SUCCESS && r == CUSOLVERRF_NUMERIC_BOOST_NOT_USED,
          "default report");
    cusolverRfResetValuesFastMode_t fm;
    CHECK(cusolverRfGetResetValuesFastMode(h, &fm) == CUSOLVER_STATUS_SUCCESS && fm == CUSOLVERRF_RESET_VALUES_FAST_MODE_OFF,
          "default fast");
    cusolverRfFactorization_t fa;
    cusolverRfTriangularSolve_t sa;
    CHECK(cusolverRfGetAlgs(h, &fa, &sa) == CUSOLVER_STATUS_SUCCESS && fa == CUSOLVERRF_FACTORIZATION_ALG0 &&
              sa == CUSOLVERRF_TRIANGULAR_SOLVE_ALG1,
          "default algs");
    CHECK(cusolverRfSetMatrixFormat(h, CUSOLVERRF_MATRIX_FORMAT_CSC, CUSOLVERRF_UNIT_DIAGONAL_ASSUMED_U) ==
                  CUSOLVER_STATUS_SUCCESS &&
              cusolverRfGetMatrixFormat(h, &f, &d) == CUSOLVER_STATUS_SUCCESS && f == CUSOLVERRF_MATRIX_FORMAT_CSC &&
              d == CUSOLVERRF_UNIT_DIAGONAL_ASSUMED_U,
          "set format");
    CHECK(cusolverRfSetMatrixFormat(h, (cusolverRfMatrixFormat_t)2, CUSOLVERRF_UNIT_DIAGONAL_STORED_L) ==
              CUSOLVER_STATUS_INVALID_VALUE,
          "bad format");
    CHECK(cusolverRfSetMatrixFormat(h, CUSOLVERRF_MATRIX_FORMAT_CSR, (cusolverRfUnitDiagonal_t)4) ==
              CUSOLVER_STATUS_INVALID_VALUE,
          "bad diag");
    CHECK(cusolverRfGetMatrixFormat(h, &f, &d) == CUSOLVER_STATUS_SUCCESS && f == CUSOLVERRF_MATRIX_FORMAT_CSC,
          "bad format leaves setting");
    CHECK(cusolverRfSetNumericProperties(h, 1e-9, 1e-4) == CUSOLVER_STATUS_SUCCESS &&
              cusolverRfGetNumericProperties(h, &z, &b) == CUSOLVER_STATUS_SUCCESS && z == 1e-9 && b == 1e-4,
          "numeric");
    CHECK(cusolverRfSetResetValuesFastMode(h, CUSOLVERRF_RESET_VALUES_FAST_MODE_ON) == CUSOLVER_STATUS_SUCCESS &&
              cusolverRfGetResetValuesFastMode(h, &fm) == CUSOLVER_STATUS_SUCCESS && fm == CUSOLVERRF_RESET_VALUES_FAST_MODE_ON,
          "fast");
    CHECK(cusolverRfSetResetValuesFastMode(h, (cusolverRfResetValuesFastMode_t)2) == CUSOLVER_STATUS_INVALID_VALUE, "bad fast");
    CHECK(cusolverRfSetAlgs(h, CUSOLVERRF_FACTORIZATION_ALG2, CUSOLVERRF_TRIANGULAR_SOLVE_ALG3) == CUSOLVER_STATUS_SUCCESS &&
              cusolverRfGetAlgs(h, &fa, &sa) == CUSOLVER_STATUS_SUCCESS && fa == CUSOLVERRF_FACTORIZATION_ALG2 &&
              sa == CUSOLVERRF_TRIANGULAR_SOLVE_ALG3,
          "algs");
    // NULL handle: not initialized, everywhere
    cusolverRfHandle_t n0 = nullptr;
    int i0 = 0, *ip = nullptr;
    double* dp = nullptr;
    CHECK(cusolverRfDestroy(n0) == CUSOLVER_STATUS_NOT_INITIALIZED, "null destroy");
    CHECK(cusolverRfGetMatrixFormat(n0, &f, &d) == CUSOLVER_STATUS_NOT_INITIALIZED, "null");
    CHECK(cusolverRfSetMatrixFormat(n0, f, d) == CUSOLVER_STATUS_NOT_INITIALIZED, "null");
    CHECK(cusolverRfSetNumericProperties(n0, 0, 0) == CUSOLVER_STATUS_NOT_INITIALIZED, "null");
    CHECK(cusolverRfGetNumericProperties(n0, &z, &b) == CUSOLVER_STATUS_NOT_INITIALIZED, "null");
    CHECK(cusolverRfGetNumericBoostReport(n0, &r) == CUSOLVER_STATUS_NOT_INITIALIZED, "null");
    CHECK(cusolverRfSetAlgs(n0, fa, sa) == CUSOLVER_STATUS_NOT_INITIALIZED, "null");
    CHECK(cusolverRfGetAlgs(n0, &fa, &sa) == CUSOLVER_STATUS_NOT_INITIALIZED, "null");
    CHECK(cusolverRfSetResetValuesFastMode(n0, fm) == CUSOLVER_STATUS_NOT_INITIALIZED, "null");
    CHECK(cusolverRfGetResetValuesFastMode(n0, &fm) == CUSOLVER_STATUS_NOT_INITIALIZED, "null");
    CHECK(cusolverRfAnalyze(n0) == CUSOLVER_STATUS_NOT_INITIALIZED, "null");
    CHECK(cusolverRfRefactor(n0) == CUSOLVER_STATUS_NOT_INITIALIZED, "null");
    CHECK(cusolverRfSolve(n0, &i0, &i0, 1, dp, 1, dp, 1) == CUSOLVER_STATUS_NOT_INITIALIZED, "null");
    CHECK(cusolverRfAccessBundledFactorsDevice(n0, &i0, &ip, &ip, &dp) == CUSOLVER_STATUS_NOT_INITIALIZED, "null");
    CHECK(cusolverRfExtractBundledFactorsHost(n0, &i0, &ip, &ip, &dp) == CUSOLVER_STATUS_NOT_INITIALIZED, "null");
    CHECK(cusolverRfExtractSplitFactorsHost(n0, &i0, &ip, &ip, &dp, &i0, &ip, &ip, &dp) == CUSOLVER_STATUS_NOT_INITIALIZED,
          "null");
    CHECK(cusolverRfBatchAnalyze(n0) == CUSOLVER_STATUS_NOT_INITIALIZED, "null");
    CHECK(cusolverRfBatchRefactor(n0) == CUSOLVER_STATUS_NOT_INITIALIZED, "null");
    CHECK(cusolverRfBatchZeroPivot(n0, &i0) == CUSOLVER_STATUS_NOT_INITIALIZED, "null");
    CHECK(cusolverRfBatchSolve(n0, &i0, &i0, 1, dp, 1, &dp, 1) == CUSOLVER_STATUS_NOT_INITIALIZED, "null");
    // a handle with nothing set up
    CHECK(cusolverRfAnalyze(h) == CUSOLVER_STATUS_NOT_INITIALIZED, "analyze before setup");
    CHECK(cusolverRfRefactor(h) == CUSOLVER_STATUS_NOT_INITIALIZED, "refactor before setup");
    CHECK(cusolverRfExtractBundledFactorsHost(h, &i0, &ip, &ip, &dp) == CUSOLVER_STATUS_NOT_INITIALIZED, "extract before setup");
    CHECK(cusolverRfDestroy(h) == CUSOLVER_STATUS_SUCCESS, "destroy");
}

// setup's checks, the state order, the reset checks and fast mode, the algorithm pairs
static void testChecks() {
    const int n = 30;
    Problem p = makeProblem(n);
    const auto d = CUSOLVERRF_UNIT_DIAGONAL_STORED_L;
    std::vector<std::set<int>> lpat, upat;
    factorPatterns(p, d, lpat, upat);
    Dense L1, U1;
    denseLU(n, permuted(p, p.a), true, L1, U1);
    Compressed A = compressA(p, p.a, false), L = compress(n, lpat, L1, false), U = compress(n, upat, U1, false);
    cusolverRfHandle_t h = nullptr;
    cusolverRfCreate(&h);
    std::vector<int> P = p.P, Q = p.Q;
    auto setupWith = [&](int nn, const Compressed& a, Compressed& l, Compressed& u, std::vector<int>& pp,
                         std::vector<int>& qq, int nnzA) {
        return cusolverRfSetupHost(nn, nnzA, const_cast<int*>(a.ptr.data()), const_cast<int*>(a.idx.data()),
                                   const_cast<double*>(a.val.data()), l.nnz(), l.ptr.data(), l.idx.data(), l.val.data(),
                                   u.nnz(), u.ptr.data(), u.idx.data(), u.val.data(), pp.data(), qq.data(), h);
    };
    CHECK(cusolverRfSetupHost(n, A.nnz(), A.ptr.data(), A.idx.data(), A.val.data(), L.nnz(), L.ptr.data(), L.idx.data(),
                              L.val.data(), U.nnz(), U.ptr.data(), U.idx.data(), U.val.data(), P.data(), Q.data(),
                              nullptr) == CUSOLVER_STATUS_NOT_INITIALIZED,
          "setup null handle");
    CHECK(setupWith(0, A, L, U, P, Q, A.nnz()) == CUSOLVER_STATUS_INVALID_VALUE, "n 0");
    CHECK(setupWith(n, A, L, U, P, Q, A.nnz() - 1) == CUSOLVER_STATUS_INVALID_VALUE, "nnzA mismatch");
    {
        std::vector<int> bad = P;
        bad[1] = bad[0];
        CHECK(setupWith(n, A, L, U, bad, Q, A.nnz()) == CUSOLVER_STATUS_INVALID_VALUE, "P not a permutation");
        CHECK(setupWith(n, A, L, U, P, bad, A.nnz()) == CUSOLVER_STATUS_INVALID_VALUE, "Q not a permutation");
    }
    CHECK(setupWith(n, A, U, L, P, Q, A.nnz()) == CUSOLVER_STATUS_INVALID_VALUE, "L and U swapped");
    {   // an entry above L's diagonal (U itself is fine)
        std::vector<std::set<int>> l2 = lpat;
        int r = 0;
        while (r < n - 1 && l2[r].count(r + 1)) ++r;
        l2[r].insert(r + 1);
        Compressed Lb = compress(n, l2, L1, false);
        CHECK(setupWith(n, A, Lb, U, P, Q, A.nnz()) == CUSOLVER_STATUS_INVALID_VALUE, "L not lower");
        std::vector<std::set<int>> u2 = upat;
        r = 1;
        while (r < n - 1 && u2[r].count(r - 1)) ++r;
        u2[r].insert(r - 1);
        Compressed Ub = compress(n, u2, U1, false);
        CHECK(setupWith(n, A, L, Ub, P, Q, A.nnz()) == CUSOLVER_STATUS_INVALID_VALUE, "U not upper");
    }
    {   // a duplicated entry
        Compressed a2 = A;
        int r = 0;
        while (a2.ptr[r + 1] - a2.ptr[r] < 2) ++r;
        a2.idx[a2.ptr[r] + 1] = a2.idx[a2.ptr[r]];
        CHECK(setupWith(n, a2, L, U, P, Q, A.nnz()) == CUSOLVER_STATUS_INVALID_VALUE, "duplicate");
    }
    {   // stored unit diagonal missing / assumed one present
        std::vector<std::set<int>> la, ua;
        factorPatterns(p, CUSOLVERRF_UNIT_DIAGONAL_ASSUMED_L, la, ua);
        Compressed Lno = compress(n, la, L1, false);
        CHECK(setupWith(n, A, Lno, U, P, Q, A.nnz()) == CUSOLVER_STATUS_INVALID_VALUE, "stored L diag missing");
        cusolverRfSetMatrixFormat(h, CUSOLVERRF_MATRIX_FORMAT_CSR, CUSOLVERRF_UNIT_DIAGONAL_ASSUMED_L);
        CHECK(setupWith(n, A, L, U, P, Q, A.nnz()) == CUSOLVER_STATUS_INVALID_VALUE, "assumed L diag present");
        CHECK(setupWith(n, A, Lno, U, P, Q, A.nnz()) == CUSOLVER_STATUS_SUCCESS, "assumed L");
        cusolverRfSetMatrixFormat(h, CUSOLVERRF_MATRIX_FORMAT_CSR, d);
    }
    {   // an entry of A(P, Q) outside the factors' pattern
        int bi = -1, bj = -1;
        for (int i = 0; i < n && bi < 0; ++i)
            for (int j = 0; j < n; ++j)
                if (!p.mPat[i].count(j)) { bi = i; bj = j; break; }
        CHECK(bi >= 0, "pattern not full");
        Problem q = p;
        q.aPat[p.P[bi]].insert(p.Q[bj]);
        Dense a = p.a;
        a[p.P[bi] * n + p.Q[bj]] = 0.5;
        Compressed Ab = compressA(q, a, false);
        CHECK(setupWith(n, Ab, L, U, P, Q, Ab.nnz()) == CUSOLVER_STATUS_INVALID_VALUE, "A outside the factors");
    }
    {   // the factors' pattern missing a fill entry
        std::vector<int> pinv(n), qinv(n);
        for (int i = 0; i < n; ++i) { pinv[p.P[i]] = i; qinv[p.Q[i]] = i; }
        int fi = -1, fj = -1;
        for (int i = 0; i < n && fi < 0; ++i)
            for (int j : p.mPat[i])
                if (j > i && !p.aPat[p.P[i]].count(p.Q[j])) { fi = i; fj = j; break; }
        CHECK(fi >= 0, "the problem has fill in U");
        if (fi >= 0) {
            std::vector<std::set<int>> u2 = upat;
            u2[fi].erase(fj);
            Compressed Ub = compress(n, u2, U1, false);
            CHECK(setupWith(n, A, L, Ub, P, Q, A.nnz()) == CUSOLVER_STATUS_INVALID_VALUE, "fill missing");
        }
    }
    CHECK(setupWith(n, A, L, U, P, Q, A.nnz()) == CUSOLVER_STATUS_SUCCESS, "setup");
    CHECK(cusolverRfRefactor(h) == CUSOLVER_STATUS_NOT_INITIALIZED, "refactor before analyze");
    std::vector<double> x(n, 1.0), t(n);
    CHECK(cusolverRfSolve(h, P.data(), Q.data(), 1, t.data(), n, x.data(), n) == CUSOLVER_STATUS_NOT_INITIALIZED,
          "solve before refactor");
    CHECK(cusolverRfBatchAnalyze(h) == CUSOLVER_STATUS_NOT_INITIALIZED, "batch call on a single handle");
    CHECK(cusolverRfAnalyze(h) == CUSOLVER_STATUS_SUCCESS, "analyze");
    // the algorithm pairs: the documented ones work alike, the others are refused
    const int pairs[][2] = {{0, 1}, {1, 2}, {1, 3}, {2, 2}, {2, 3}, {0, 2}, {0, 3}, {1, 1}, {2, 1}, {3, 1}};
    for (const auto& pr : pairs) {
        const bool ok = (pr[0] == 0 && pr[1] == 1) || ((pr[0] == 1 || pr[0] == 2) && (pr[1] == 2 || pr[1] == 3));
        cusolverRfSetAlgs(h, (cusolverRfFactorization_t)pr[0], (cusolverRfTriangularSolve_t)pr[1]);
        const cusolverStatus_t s = cusolverRfRefactor(h);
        CHECK(s == (ok ? CUSOLVER_STATUS_SUCCESS : CUSOLVER_STATUS_INVALID_VALUE), "algs %d %d status %d", pr[0], pr[1], s);
        if (ok) {
            checkSplit(h, p, p.a, d, false, "algs");
            checkSolve(h, p, p.a, "algs");
        } else {
            std::vector<double> y(n, 1.0);
            CHECK(cusolverRfSolve(h, P.data(), Q.data(), 1, t.data(), n, y.data(), n) == CUSOLVER_STATUS_INVALID_VALUE,
                  "solve algs %d %d", pr[0], pr[1]);
        }
    }
    cusolverRfSetAlgs(h, CUSOLVERRF_FACTORIZATION_ALG0, CUSOLVERRF_TRIANGULAR_SOLVE_ALG1);
    CHECK(cusolverRfRefactor(h) == CUSOLVER_STATUS_SUCCESS, "refactor");
    CHECK(cusolverRfSolve(h, P.data(), Q.data(), 1, t.data(), n - 1, x.data(), n) == CUSOLVER_STATUS_INVALID_VALUE, "ldt < n");
    CHECK(cusolverRfSolve(h, P.data(), Q.data(), 1, t.data(), n, x.data(), n - 1) == CUSOLVER_STATUS_INVALID_VALUE, "ldxf < n");
    CHECK(cusolverRfSolve(h, P.data(), Q.data(), 0, t.data(), n, x.data(), n) == CUSOLVER_STATUS_INVALID_VALUE, "nrhs 0");
    {
        std::vector<int> bad = P;
        bad[0] = bad[1];
        CHECK(cusolverRfSolve(h, bad.data(), Q.data(), 1, t.data(), n, x.data(), n) == CUSOLVER_STATUS_INVALID_VALUE, "bad P");
    }
    // reset: the sizes and, without fast mode, the pattern and permutations must be setup's
    const Dense a2 = revalue(p, 0.3);
    Compressed A2 = compressA(p, a2, false);
    CHECK(cusolverRfResetValues(n + 1, A2.nnz(), A2.ptr.data(), A2.idx.data(), A2.val.data(), P.data(), Q.data(), h) ==
              CUSOLVER_STATUS_INVALID_VALUE,
          "reset n");
    CHECK(cusolverRfResetValues(n, A2.nnz() + 1, A2.ptr.data(), A2.idx.data(), A2.val.data(), P.data(), Q.data(), h) ==
              CUSOLVER_STATUS_INVALID_VALUE,
          "reset nnz");
    {
        Compressed moved = A2;
        int r = 0;
        while (moved.ptr[r + 1] - moved.ptr[r] < 2 || moved.idx[moved.ptr[r]] + 1 == moved.idx[moved.ptr[r] + 1]) ++r;
        ++moved.idx[moved.ptr[r]];   // another (still sorted) pattern
        std::vector<int> Pb = P;
        std::swap(Pb[0], Pb[1]);
        CHECK(cusolverRfResetValues(n, moved.nnz(), moved.ptr.data(), moved.idx.data(), moved.val.data(), P.data(), Q.data(),
                                    h) == CUSOLVER_STATUS_INVALID_VALUE,
              "reset with another pattern");
        CHECK(cusolverRfResetValues(n, A2.nnz(), A2.ptr.data(), A2.idx.data(), A2.val.data(), Pb.data(), Q.data(), h) ==
                  CUSOLVER_STATUS_INVALID_VALUE,
              "reset with another P");
        // fast mode trusts the caller: the values are taken in setup's order
        cusolverRfSetResetValuesFastMode(h, CUSOLVERRF_RESET_VALUES_FAST_MODE_ON);
        CHECK(cusolverRfResetValues(n, moved.nnz(), moved.ptr.data(), moved.idx.data(), A2.val.data(), P.data(), Q.data(),
                                    h) == CUSOLVER_STATUS_SUCCESS,
              "fast reset");
        CHECK(cusolverRfRefactor(h) == CUSOLVER_STATUS_SUCCESS, "fast refactor");
        checkSplit(h, p, a2, d, false, "fast mode");
        cusolverRfSetResetValuesFastMode(h, CUSOLVERRF_RESET_VALUES_FAST_MODE_OFF);
    }
    // a values array that is not A's is rejected; the earlier values stay
    CHECK(cusolverRfResetValues(n, A2.nnz(), A2.ptr.data(), A2.idx.data(), nullptr, P.data(), Q.data(), h) ==
              CUSOLVER_STATUS_INVALID_VALUE,
          "reset null values");
    CHECK(cusolverRfRefactor(h) == CUSOLVER_STATUS_SUCCESS, "refactor again");
    checkSplit(h, p, a2, d, false, "after rejected reset");
    cusolverRfDestroy(h);
}

// a pivot at or below `zero`: CUSOLVER_STATUS_ZERO_PIVOT, or `boost` in its place
static void testZeroPivot(bool unitL) {
    const int n = 25;
    const char* what = unitL ? "zero pivot (unit L)" : "zero pivot (unit U)";
    const auto d = unitL ? CUSOLVERRF_UNIT_DIAGONAL_STORED_L : CUSOLVERRF_UNIT_DIAGONAL_STORED_U;
    Problem p = makeProblem(n);
    std::vector<std::set<int>> lpat, upat;
    factorPatterns(p, d, lpat, upat);
    Dense L1, U1;
    denseLU(n, permuted(p, p.a), unitL, L1, U1);
    Compressed A = compressA(p, p.a, false), L = compress(n, lpat, L1, false), U = compress(n, upat, U1, false);
    cusolverRfHandle_t h = nullptr;
    cusolverRfCreate(&h);
    cusolverRfSetMatrixFormat(h, CUSOLVERRF_MATRIX_FORMAT_CSR, d);
    CHECK(setupHost(h, p, A, L, U) == CUSOLVER_STATUS_SUCCESS, "%s setup", what);
    cusolverRfAnalyze(h);
    std::vector<int> P = p.P, Q = p.Q;
    auto refactorWith = [&](const Dense& a) {
        Compressed c = compressA(p, a, false);
        cusolverRfResetValues(n, c.nnz(), c.ptr.data(), c.idx.data(), c.val.data(), P.data(), Q.data(), h);
        return cusolverRfRefactor(h);
    };
    auto pivot0 = [&]() {
        int nm, *mp, *mi;
        double* mx;
        cusolverRfExtractBundledFactorsHost(h, &nm, &mp, &mi, &mx);
        const double v = mi[0] == 0 ? mx[0] : NAN;   // row 0 starts with its diagonal
        std::free(mp); std::free(mi); std::free(mx);
        return v;
    };
    cusolverRfNumericBoostReport_t rep;
    Dense a = p.a;
    a[p.P[0] * n + p.Q[0]] = 0;   // M(0, 0): the first pivot
    CHECK(refactorWith(a) == CUSOLVER_STATUS_ZERO_PIVOT, "%s exact zero", what);
    a[p.P[0] * n + p.Q[0]] = 1e-16;   // the thresholds stay below every other pivot
    cusolverRfSetNumericProperties(h, 1e-14, 0);
    CHECK(refactorWith(a) == CUSOLVER_STATUS_ZERO_PIVOT, "%s below threshold", what);
    cusolverRfSetNumericProperties(h, 1e-16, 0);
    CHECK(refactorWith(a) == CUSOLVER_STATUS_ZERO_PIVOT, "%s at the threshold", what);
    cusolverRfSetNumericProperties(h, 1e-17, 0);
    CHECK(refactorWith(a) == CUSOLVER_STATUS_SUCCESS && pivot0() == 1e-16, "%s above threshold", what);
    cusolverRfGetNumericBoostReport(h, &rep);
    CHECK(rep == CUSOLVERRF_NUMERIC_BOOST_NOT_USED, "%s no boost", what);
    cusolverRfSetNumericProperties(h, 1e-14, 1e-3);
    CHECK(refactorWith(a) == CUSOLVER_STATUS_SUCCESS, "%s boosted", what);
    CHECK(pivot0() == 1e-3, "%s boosted pivot %g", what, pivot0());
    cusolverRfGetNumericBoostReport(h, &rep);
    CHECK(rep == CUSOLVERRF_NUMERIC_BOOST_USED, "%s report used", what);
    {   // the boosted factorization is the one of the matrix with the boosted pivot
        Dense ab = a;
        ab[p.P[0] * n + p.Q[0]] = 1e-3;
        checkSplit(h, p, ab, d, false, what);
    }
    cusolverRfSetNumericProperties(h, 1e-14, 1e-3);
    CHECK(refactorWith(p.a) == CUSOLVER_STATUS_SUCCESS, "%s healthy", what);
    cusolverRfGetNumericBoostReport(h, &rep);
    CHECK(rep == CUSOLVERRF_NUMERIC_BOOST_NOT_USED, "%s report reset", what);
    checkSplit(h, p, p.a, d, false, what);
    cusolverRfDestroy(h);
}

// a row k whose pivot is zero after elimination: A(P[k], Q[k]) lowered by the pivot
static Dense singularAt(const Problem& p, const Dense& a, int k) {
    const int n = p.n;
    Dense L, U;
    denseLU(n, permuted(p, a), true, L, U);
    Dense s = a;
    s[p.P[k] * n + p.Q[k]] -= U[k * n + k];
    return s;
}

static void testBatch() {
    const int n = 40, batch = 5;
    Problem p = makeProblem(n);
    std::vector<int> pinv(n), qinv(n);
    for (int i = 0; i < n; ++i) { pinv[p.P[i]] = i; qinv[p.Q[i]] = i; }
    int k = n / 2;   // a row whose diagonal is an entry of A(P, Q), past its first L entry
    while (k < n - 1 && (!p.aPat[p.P[k]].count(p.Q[k]) || *p.mPat[k].begin() >= k)) ++k;
    const auto d = CUSOLVERRF_UNIT_DIAGONAL_STORED_L;
    std::vector<std::set<int>> lpat, upat;
    factorPatterns(p, d, lpat, upat);
    Dense L1, U1;
    denseLU(n, permuted(p, p.a), true, L1, U1);
    Compressed A = compressA(p, p.a, false), L = compress(n, lpat, L1, false), U = compress(n, upat, U1, false);
    std::vector<Dense> as(batch);
    std::vector<Compressed> cs(batch);
    std::vector<double*> vals(batch);
    for (int b = 0; b < batch; ++b) {
        as[b] = b == 0 ? p.a : revalue(p, 0.3);
        cs[b] = compressA(p, as[b], false);
        vals[b] = cs[b].val.data();
    }
    std::vector<int> P = p.P, Q = p.Q;
    cusolverRfHandle_t h = nullptr;
    cusolverRfCreate(&h);
    auto setupB = [&](int bs) {
        return cusolverRfBatchSetupHost(bs, n, A.nnz(), A.ptr.data(), A.idx.data(), vals.data(), L.nnz(), L.ptr.data(),
                                        L.idx.data(), L.val.data(), U.nnz(), U.ptr.data(), U.idx.data(), U.val.data(),
                                        P.data(), Q.data(), h);
    };
    cusolverRfSetMatrixFormat(h, CUSOLVERRF_MATRIX_FORMAT_CSC, d);
    CHECK(setupB(batch) == CUSOLVER_STATUS_INVALID_VALUE, "batch CSC");
    cusolverRfSetMatrixFormat(h, CUSOLVERRF_MATRIX_FORMAT_CSR, d);
    CHECK(setupB(0) == CUSOLVER_STATUS_INVALID_VALUE, "batch 0");
    CHECK(setupB(batch) == CUSOLVER_STATUS_SUCCESS, "batch setup");
    CHECK(cusolverRfAnalyze(h) == CUSOLVER_STATUS_NOT_INITIALIZED, "single call on a batch handle");
    CHECK(cusolverRfBatchRefactor(h) == CUSOLVER_STATUS_NOT_INITIALIZED, "batch refactor before analyze");
    CHECK(cusolverRfBatchAnalyze(h) == CUSOLVER_STATUS_SUCCESS, "batch analyze");
    CHECK(cusolverRfRefactor(h) == CUSOLVER_STATUS_NOT_INITIALIZED, "single refactor on a batch handle");
    std::vector<int> pos(batch, 99);
    CHECK(cusolverRfBatchZeroPivot(h, pos.data()) == CUSOLVER_STATUS_NOT_INITIALIZED, "zero pivot before refactor");
    auto solveAll = [&](const char* what, int skip) {
        std::vector<std::vector<double>> f(batch), x(batch);
        std::vector<double*> xp(batch);
        std::vector<double> temp(n + 2);
        for (int b = 0; b < batch; ++b) {
            f[b] = rhs(n, 1, n + 2);
            x[b] = f[b];
            xp[b] = x[b].data();
        }
        CHECK(cusolverRfBatchSolve(h, P.data(), Q.data(), 1, temp.data(), n + 2, xp.data(), n + 2) == CUSOLVER_STATUS_SUCCESS,
              "%s batch solve", what);
        for (int b = 0; b < batch; ++b) {
            if (b == skip) continue;
            const double r = relResidual(n, as[b], x[b].data(), f[b].data());
            CHECK(r < 1e-10, "%s batch %d residual %.3g", what, b, r);
            CHECK(x[b][n] == 7.0 && x[b][n + 1] == 7.0, "%s padding", what);
        }
    };
    CHECK(cusolverRfBatchRefactor(h) == CUSOLVER_STATUS_SUCCESS, "batch refactor");
    CHECK(cusolverRfBatchZeroPivot(h, pos.data()) == CUSOLVER_STATUS_SUCCESS, "no zero pivot");
    CHECK(std::all_of(pos.begin(), pos.end(), [](int v) { return v == -1; }), "positions -1");
    solveAll("first", -1);
    // new values, matrix 3 singular at row k
    for (int b = 0; b < batch; ++b) {
        as[b] = b == 3 ? singularAt(p, revalue(p, 0.3), k) : revalue(p, 0.3);
        cs[b] = compressA(p, as[b], false);
        vals[b] = cs[b].val.data();
    }
    cusolverRfSetNumericProperties(h, 1e-12, 0);
    CHECK(cusolverRfBatchResetValues(batch, n, A.nnz(), A.ptr.data(), A.idx.data(), vals.data(), P.data(), Q.data(), h) ==
              CUSOLVER_STATUS_SUCCESS,
          "batch reset");
    CHECK(cusolverRfBatchResetValues(batch - 1, n, A.nnz(), A.ptr.data(), A.idx.data(), vals.data(), P.data(), Q.data(), h) ==
              CUSOLVER_STATUS_INVALID_VALUE,
          "batch reset size");
    CHECK(cusolverRfBatchRefactor(h) == CUSOLVER_STATUS_SUCCESS, "batch refactor reports nothing");
    CHECK(cusolverRfBatchZeroPivot(h, pos.data()) == CUSOLVER_STATUS_ZERO_PIVOT, "zero pivot reported");
    for (int b = 0; b < batch; ++b) CHECK(pos[b] == (b == 3 ? k : -1), "position[%d] = %d (k %d)", b, pos[b], k);
    solveAll("second", 3);
    {
        std::vector<double> temp(n), x0(n);
        std::vector<double*> xp(batch, x0.data());
        CHECK(cusolverRfBatchSolve(h, P.data(), Q.data(), 2, temp.data(), n, xp.data(), n) == CUSOLVER_STATUS_INVALID_VALUE,
              "batch nrhs 2");
        CHECK(cusolverRfBatchSolve(h, P.data(), Q.data(), 1, temp.data(), n - 1, xp.data(), n) == CUSOLVER_STATUS_INVALID_VALUE,
              "batch ldt");
    }
    {   // several zero pivots: the first row is reported (diag(0, 1, 0), every row its own level)
        std::vector<int> rp = {0, 1, 2, 3}, ci = {0, 1, 2}, id = {0, 1, 2};
        std::vector<double> one = {1, 1, 1}, v0 = {2, 3, 4}, v1 = {0, 1, 0};
        std::vector<double*> vs = {v0.data(), v1.data()};
        CHECK(cusolverRfBatchSetupHost(2, 3, 3, rp.data(), ci.data(), vs.data(), 3, rp.data(), ci.data(), one.data(), 3,
                                       rp.data(), ci.data(), v0.data(), id.data(), id.data(), h) == CUSOLVER_STATUS_SUCCESS,
              "diagonal batch");
        cusolverRfBatchAnalyze(h);
        cusolverRfBatchRefactor(h);
        std::vector<int> ps(2, 99);
        CHECK(cusolverRfBatchZeroPivot(h, ps.data()) == CUSOLVER_STATUS_ZERO_PIVOT && ps[0] == -1 && ps[1] == 0,
              "first zero pivot %d %d", ps[0], ps[1]);
    }
    // a batch of one is still the batched API
    CHECK(setupB(1) == CUSOLVER_STATUS_SUCCESS, "batch of one");
    CHECK(cusolverRfAnalyze(h) == CUSOLVER_STATUS_NOT_INITIALIZED, "batch of one, single call");
    cusolverRfDestroy(h);
}

int main() {
    testDefaultsAndSetters();
    const cusolverRfUnitDiagonal_t diags[] = {CUSOLVERRF_UNIT_DIAGONAL_STORED_L, CUSOLVERRF_UNIT_DIAGONAL_ASSUMED_L,
                                              CUSOLVERRF_UNIT_DIAGONAL_STORED_U, CUSOLVERRF_UNIT_DIAGONAL_ASSUMED_U};
    for (auto fmt : {CUSOLVERRF_MATRIX_FORMAT_CSR, CUSOLVERRF_MATRIX_FORMAT_CSC})
        for (auto d : diags) testFlow(fmt, d, false, 36);
    testFlow(CUSOLVERRF_MATRIX_FORMAT_CSR, CUSOLVERRF_UNIT_DIAGONAL_STORED_L, true, 50);
    testFlow(CUSOLVERRF_MATRIX_FORMAT_CSC, CUSOLVERRF_UNIT_DIAGONAL_ASSUMED_U, true, 20);
    testFlow(CUSOLVERRF_MATRIX_FORMAT_CSR, CUSOLVERRF_UNIT_DIAGONAL_STORED_L, false, 1);
    testChecks();
    testZeroPivot(true);
    testZeroPivot(false);
    testBatch();
    std::printf("cusolverRf: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
