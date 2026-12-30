// cuSolverSP's low-level preview (cusolverSp_LOWLEVEL_PREVIEW.h) against its definitions, for
// float / double / complex<float> / complex<double>: every function, host and device variants.
// LU: A(P, Q) = L U from the extracted factors (unit diagonal stored), solves by residual, both
// pivot thresholds, the zero pivot of a singular matrix, and the factors driving cuSolverRF as
// NVIDIA's refactorization sample does. Cholesky: the lower triangle only (garbage above), the
// solve's residual against the Hermitian matrix, the diagonal against a dense Cholesky, the size
// query against an independent count of the factor, a matrix that is not positive definite.
// QR: least squares by the normal equations, a shifted square system, a rank-deficient matrix.
// Then the order of the calls, patterns that differ from the analyzed one, the element type of
// the factors, and the documented statuses.

#include "vgre/api/cusolver_shim.h"
#include "vgre/api/cusparse_shim.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstring>
#include <random>
#include <set>
#include <string>
#include <type_traits>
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

static std::mt19937 rng(20261230);
static cusolverSpHandle_t H;
static cusparseMatDescr_t D0, D1;   // general, base 0 / base 1

template <class T> struct RealOf { using type = T; };
template <class T> struct RealOf<std::complex<T>> { using type = T; };
template <class T> using R_ = typename RealOf<T>::type;
template <class T> constexpr bool kCx = !std::is_same<T, R_<T>>::value;
template <class T> T cj(T x) {
    if constexpr (kCx<T>) return std::conj(x);
    else return x;
}
template <class T> T rnd() {
    std::uniform_real_distribution<double> u(-1, 1);
    if constexpr (kCx<T>) return T(static_cast<R_<T>>(u(rng)), static_cast<R_<T>>(u(rng)));
    else return T(static_cast<T>(u(rng)));
}
template <class T> double tolOf() { return std::is_same<R_<T>, float>::value ? 2e-3 : 1e-10; }
template <class T> const char* tn() {
    return std::is_same<T, float>::value ? "S" : std::is_same<T, double>::value ? "D" : std::is_same<T, std::complex<float>>::value ? "C" : "Z";
}
template <class T> std::complex<double> c64(T v) { return std::complex<double>(v); }
using CD = std::complex<double>;

// a CSR matrix with its dense copy (row-major)
template <class T> struct Sp {
    int m = 0, n = 0;
    std::vector<int> rp, ci;
    std::vector<T> v;
    std::vector<T> dense;
    int nnz() const { return static_cast<int>(v.size()); }
    std::vector<int> rp1() const { std::vector<int> r = rp; for (int& x : r) ++x; return r; }
    std::vector<int> ci1() const { std::vector<int> r = ci; for (int& x : r) ++x; return r; }
};
template <class T> Sp<T> fromDense(int m, int n, const std::vector<T>& d) {
    Sp<T> s;
    s.m = m;
    s.n = n;
    s.dense = d;
    s.rp.assign(1, 0);
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j)
            if (d[i * n + j] != T(0)) { s.ci.push_back(j); s.v.push_back(d[i * n + j]); }
        s.rp.push_back(static_cast<int>(s.v.size()));
    }
    return s;
}
// general sparse n x n with a weak diagonal (pivoting matters)
template <class T> Sp<T> general(int n) {
    std::vector<T> d(static_cast<size_t>(n) * n, T(0));
    for (int i = 0; i < n; ++i) {
        d[i * n + i] = rnd<T>() * T(0.1f);
        for (int t = 0; t < 3; ++t) d[i * n + static_cast<int>(rng() % n)] = rnd<T>();
        d[i * n + (i + 1) % n] = T(2) + rnd<T>();
    }
    return fromDense(n, n, d);
}
// Hermitian positive definite in the lower triangle; the strict upper part holds garbage
template <class T> Sp<T> hpdLower(int n, std::vector<T>& full) {
    full.assign(static_cast<size_t>(n) * n, T(0));
    for (int i = 0; i < n; ++i)
        for (int t = 0; t < 2; ++t) {
            const int j = static_cast<int>(rng() % n);
            if (j == i) continue;
            const T a = rnd<T>();
            full[i * n + j] += a;
            full[j * n + i] += cj(a);
        }
    for (int i = 0; i < n; ++i) {
        double s = 0;
        for (int j = 0; j < n; ++j) s += std::abs(c64(full[i * n + j]));
        full[i * n + i] = T(static_cast<R_<T>>(s + 1));
    }
    std::vector<T> d(static_cast<size_t>(n) * n, T(0));
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            if (j <= i) d[i * n + j] = full[i * n + j];
            else if (full[i * n + j] != T(0)) d[i * n + j] = T(77);   // not read
        }
    return fromDense(n, n, d);
}
template <class T> double residual(const std::vector<T>& dense, int m, int n, const T* x, const T* b) {
    double r = 0, s = 0;
    for (int i = 0; i < m; ++i) {
        CD t = -c64(b[i]);
        for (int j = 0; j < n; ++j) t += c64(dense[i * n + j]) * c64(x[j]);
        r = std::max(r, std::abs(t));
        s = std::max(s, std::abs(c64(b[i])));
    }
    return r / std::max(s, 1e-300);
}
template <class T> std::vector<T> rvec(int n) {
    std::vector<T> b(static_cast<size_t>(n));
    for (auto& x : b) x = rnd<T>();
    return b;
}
template <class T> using Api = typename std::conditional<
    std::is_same<T, float>::value, float,
    typename std::conditional<std::is_same<T, double>::value, double,
                              typename std::conditional<std::is_same<T, std::complex<float>>::value, cuComplex, cuDoubleComplex>::type>::type>::type;
template <class T> const Api<T>* api(const T* p) { return reinterpret_cast<const Api<T>*>(p); }
template <class T> Api<T>* api(T* p) { return reinterpret_cast<Api<T>*>(p); }

// ── per-type dispatch of the typed entry points ─────────────────────────────
#define DISPATCH(name, ...)                                                                          \
    if constexpr (std::is_same<T, float>::value) return cusolverSpS##name(__VA_ARGS__);            \
    else if constexpr (std::is_same<T, double>::value) return cusolverSpD##name(__VA_ARGS__);      \
    else if constexpr (std::is_same<T, std::complex<float>>::value) return cusolverSpC##name(__VA_ARGS__); \
    else return cusolverSpZ##name(__VA_ARGS__)

template <class T> cusolverStatus_t luBuf(int n, const Sp<T>& A, cusparseMatDescr_t d, const int* rp, const int* ci, csrluInfoHost_t info,
                                          size_t* in, size_t* wk) {
    DISPATCH(csrluBufferInfoHost, H, n, A.nnz(), d, api(A.v.data()), rp, ci, info, in, wk);
}
template <class T> cusolverStatus_t luFac(int n, const Sp<T>& A, cusparseMatDescr_t d, const int* rp, const int* ci, csrluInfoHost_t info,
                                          R_<T> thr, void* buf) {
    DISPATCH(csrluFactorHost, H, n, A.nnz(), d, api(A.v.data()), rp, ci, info, thr, buf);
}
template <class T> cusolverStatus_t luZp(csrluInfoHost_t info, R_<T> tol, int* pos) { DISPATCH(csrluZeroPivotHost, H, info, tol, pos); }
template <class T> cusolverStatus_t luSol(int n, const T* b, T* x, csrluInfoHost_t info, void* buf) {
    DISPATCH(csrluSolveHost, H, n, api(b), api(x), info, buf);
}
template <class T> cusolverStatus_t luExt(int* P, int* Q, cusparseMatDescr_t dl, T* lv, int* lp, int* li, cusparseMatDescr_t du, T* uv, int* up,
                                          int* ui, csrluInfoHost_t info, void* buf) {
    DISPATCH(csrluExtractHost, H, P, Q, dl, api(lv), lp, li, du, api(uv), up, ui, info, buf);
}
template <class T, class I> cusolverStatus_t chBuf(const Sp<T>& A, I info, size_t* in, size_t* wk) {
    if constexpr (std::is_same<I, csrcholInfo_t>::value) { DISPATCH(csrcholBufferInfo, H, A.n, A.nnz(), D0, api(A.v.data()), A.rp.data(), A.ci.data(), info, in, wk); }
    else { DISPATCH(csrcholBufferInfoHost, H, A.n, A.nnz(), D0, api(A.v.data()), A.rp.data(), A.ci.data(), info, in, wk); }
}
template <class T, class I> cusolverStatus_t chFac(const Sp<T>& A, const T* vals, I info, void* buf) {
    if constexpr (std::is_same<I, csrcholInfo_t>::value) { DISPATCH(csrcholFactor, H, A.n, A.nnz(), D0, api(vals), A.rp.data(), A.ci.data(), info, buf); }
    else { DISPATCH(csrcholFactorHost, H, A.n, A.nnz(), D0, api(vals), A.rp.data(), A.ci.data(), info, buf); }
}
template <class T, class I> cusolverStatus_t chZp(I info, R_<T> tol, int* pos) {
    if constexpr (std::is_same<I, csrcholInfo_t>::value) { DISPATCH(csrcholZeroPivot, H, info, tol, pos); }
    else { DISPATCH(csrcholZeroPivotHost, H, info, tol, pos); }
}
template <class T, class I> cusolverStatus_t chSol(int n, const T* b, T* x, I info, void* buf) {
    if constexpr (std::is_same<I, csrcholInfo_t>::value) { DISPATCH(csrcholSolve, H, n, api(b), api(x), info, buf); }
    else { DISPATCH(csrcholSolveHost, H, n, api(b), api(x), info, buf); }
}
template <class T> cusolverStatus_t chDiag(csrcholInfo_t info, R_<T>* d) { DISPATCH(csrcholDiag, H, info, d); }
template <class T, class I> cusolverStatus_t qrBuf(const Sp<T>& A, I info, size_t* in, size_t* wk) {
    if constexpr (std::is_same<I, csrqrInfo_t>::value) { DISPATCH(csrqrBufferInfo, H, A.m, A.n, A.nnz(), D0, api(A.v.data()), A.rp.data(), A.ci.data(), info, in, wk); }
    else { DISPATCH(csrqrBufferInfoHost, H, A.m, A.n, A.nnz(), D0, api(A.v.data()), A.rp.data(), A.ci.data(), info, in, wk); }
}
template <class T, class I> cusolverStatus_t qrSet(const Sp<T>& A, T mu, I info) {
    Api<T> m;
    std::memcpy(&m, &mu, sizeof m);
    if constexpr (std::is_same<I, csrqrInfo_t>::value) { DISPATCH(csrqrSetup, H, A.m, A.n, A.nnz(), D0, api(A.v.data()), A.rp.data(), A.ci.data(), m, info); }
    else { DISPATCH(csrqrSetupHost, H, A.m, A.n, A.nnz(), D0, api(A.v.data()), A.rp.data(), A.ci.data(), m, info); }
}
template <class T, class I> cusolverStatus_t qrFac(const Sp<T>& A, T* b, T* x, I info, void* buf) {
    if constexpr (std::is_same<I, csrqrInfo_t>::value) { DISPATCH(csrqrFactor, H, A.m, A.n, A.nnz(), api(b), api(x), info, buf); }
    else { DISPATCH(csrqrFactorHost, H, A.m, A.n, A.nnz(), api(b), api(x), info, buf); }
}
template <class T, class I> cusolverStatus_t qrZp(I info, R_<T> tol, int* pos) {
    if constexpr (std::is_same<I, csrqrInfo_t>::value) { DISPATCH(csrqrZeroPivot, H, info, tol, pos); }
    else { DISPATCH(csrqrZeroPivotHost, H, info, tol, pos); }
}
template <class T, class I> cusolverStatus_t qrSol(int m, int n, T* b, T* x, I info, void* buf) {
    if constexpr (std::is_same<I, csrqrInfo_t>::value) { DISPATCH(csrqrSolve, H, m, n, api(b), api(x), info, buf); }
    else { DISPATCH(csrqrSolveHost, H, m, n, api(b), api(x), info, buf); }
}

// the nonzeros of R in A = QR by symbolic row merging (each row joins the R row of its first
// column; the union, less that column, carries on): George and Ng's bound is twice this
template <class T> size_t rowMergeR(const Sp<T>& A) {
    std::vector<std::set<int>> R(A.n);
    for (int i = 0; i < A.m; ++i) {
        std::set<int> row(A.ci.begin() + A.rp[i], A.ci.begin() + A.rp[i + 1]);
        while (!row.empty()) {
            const int c = *row.begin();
            if (R[c].empty()) { R[c] = row; break; }
            std::set<int> u = R[c];
            u.insert(row.begin(), row.end());
            R[c] = u;
            u.erase(c);
            row = u;
        }
    }
    size_t s = 0;
    for (auto& r : R) s += r.size();
    return s;
}

// ── LU ──────────────────────────────────────────────────────────────────────
template <class T> void testLu() {
    const int n = 40;
    const double tol = tolOf<T>();
    Sp<T> A = general<T>(n);
    csrluInfoHost_t info = nullptr;
    CHECK(cusolverSpCreateCsrluInfoHost(&info) == CUSOLVER_STATUS_SUCCESS && info, "%s create lu", tn<T>());
    size_t in = 0, wk = 0;
    CHECK(luBuf(n, A, D0, A.rp.data(), A.ci.data(), info, &in, &wk) == CUSOLVER_STATUS_INVALID_VALUE, "%s lu size before analysis", tn<T>());
    CHECK(cusolverSpXcsrluAnalysisHost(H, n, A.nnz(), D0, A.rp.data(), A.ci.data(), info) == CUSOLVER_STATUS_SUCCESS, "%s lu analysis", tn<T>());
    CHECK(luBuf(n, A, D0, A.rp.data(), A.ci.data(), info, &in, &wk) == CUSOLVER_STATUS_SUCCESS && in > 0 && wk >= 2 * n * sizeof(T),
          "%s lu buffer %zu %zu", tn<T>(), in, wk);
    CHECK(in == 2 * rowMergeR(A) * (sizeof(T) + sizeof(int)) + (n + 1) * sizeof(int) * 3, "%s lu internal size %zu", tn<T>(), in);
    std::vector<char> buf(wk);
    int pos = 7;
    std::vector<T> x(n), b = rvec<T>(n);
    CHECK(luZp<T>(info, 0, &pos) == CUSOLVER_STATUS_INVALID_VALUE, "%s zero pivot before factor", tn<T>());
    CHECK(luSol(n, b.data(), x.data(), info, buf.data()) == CUSOLVER_STATUS_INVALID_VALUE, "%s solve before factor", tn<T>());
    CHECK(luFac(n, A, D0, A.rp.data(), A.ci.data(), info, R_<T>(1.5), buf.data()) == CUSOLVER_STATUS_INVALID_VALUE, "%s threshold 1.5", tn<T>());
    CHECK(luFac(n, A, D0, A.rp.data(), A.ci.data(), info, R_<T>(1), nullptr) == CUSOLVER_STATUS_INVALID_VALUE, "%s null buffer", tn<T>());
    for (R_<T> thr : {R_<T>(1), R_<T>(0.1)}) {
        CHECK(luFac(n, A, D0, A.rp.data(), A.ci.data(), info, thr, buf.data()) == CUSOLVER_STATUS_SUCCESS, "%s lu factor", tn<T>());
        CHECK(luZp<T>(info, R_<T>(0), &pos) == CUSOLVER_STATUS_SUCCESS && pos == -1, "%s zero pivot %d", tn<T>(), pos);
        CHECK(luSol(n, b.data(), x.data(), info, buf.data()) == CUSOLVER_STATUS_SUCCESS, "%s lu solve", tn<T>());
        const double r = residual(A.dense, n, n, x.data(), b.data());
        CHECK(r < 100 * tol, "%s lu threshold %g residual %.3g", tn<T>(), (double)thr, r);
        // the factors: A(P, Q) = L U, L unit lower with its diagonal stored last, U upper diagonal first
        int nl = 0, nu = 0;
        CHECK(cusolverSpXcsrluNnzHost(H, &nl, &nu, info) == CUSOLVER_STATUS_SUCCESS && nl >= n && nu >= n, "%s lu nnz", tn<T>());
        std::vector<int> P(n), Q(n), lp(n + 1), li(nl), up(n + 1), ui(nu);
        std::vector<T> lv(nl), uv(nu);
        CHECK(luExt(P.data(), Q.data(), D1, lv.data(), lp.data(), li.data(), D0, uv.data(), up.data(), ui.data(), info, buf.data()) ==
                  CUSOLVER_STATUS_SUCCESS,
              "%s lu extract", tn<T>());
        bool shape = lp[0] == 1 && lp[n] == nl + 1 && up[0] == 0 && up[n] == nu;
        std::vector<char> seenP(n, 0);
        for (int i = 0; i < n; ++i) {
            shape &= P[i] >= 0 && P[i] < n && !seenP[P[i]] && Q[i] == i;
            if (P[i] >= 0 && P[i] < n) seenP[P[i]] = 1;
            shape &= li[lp[i + 1] - 2] == i + 1 && lv[lp[i + 1] - 2] == T(1);   // unit diagonal last (base 1)
            for (int q = lp[i] - 1; q < lp[i + 1] - 1; ++q) shape &= li[q] - 1 <= i && (q == lp[i] - 1 || li[q] > li[q - 1]);
            shape &= up[i] < up[i + 1] && ui[up[i]] == i;
            for (int q = up[i]; q < up[i + 1]; ++q) shape &= ui[q] >= i && (q == up[i] || ui[q] > ui[q - 1]);
        }
        CHECK(shape, "%s lu extracted shape", tn<T>());
        CHECK(static_cast<size_t>(nl - n + nu) <= 2 * rowMergeR(A), "%s nnz(L) + nnz(U) within George and Ng's bound", tn<T>());
        {   // the bases the other way round; a descriptor with no valid base
            std::vector<int> P2(n), Q2(n), lp2(n + 1), li2(nl), up2(n + 1), ui2(nu);
            std::vector<T> lv2(nl), uv2(nu);
            CHECK(luExt(P2.data(), Q2.data(), D0, lv2.data(), lp2.data(), li2.data(), D1, uv2.data(), up2.data(), ui2.data(), info, buf.data()) ==
                      CUSOLVER_STATUS_SUCCESS,
                  "%s lu extract bases swapped", tn<T>());
            bool same = P2 == P && Q2 == Q && lv2 == lv && uv2 == uv;
            for (int i = 0; i <= n; ++i) same &= lp2[i] == lp[i] - 1 && up2[i] == up[i] + 1;
            for (int q = 0; q < nl; ++q) same &= li2[q] == li[q] - 1;
            for (int q = 0; q < nu; ++q) same &= ui2[q] == ui[q] + 1;
            CHECK(same, "%s lu extract in each descriptor's base", tn<T>());
            cusparseMatDescr_t bad = nullptr;
            cusparseCreateMatDescr(&bad);
            // cuSPARSE refuses an index base other than 0 / 1, so a descriptor never has one
            CHECK(cusparseSetMatIndexBase(bad, static_cast<cusparseIndexBase_t>(7)) == CUSPARSE_STATUS_INVALID_VALUE &&
                      cusparseGetMatIndexBase(bad) == CUSPARSE_INDEX_BASE_ZERO,
                  "%s base 7 refused", tn<T>());
            cusparseDestroyMatDescr(bad);
        }
        double e = 0, sc = 0;
        if (shape)
            for (int i = 0; i < n; ++i)
                for (int j = 0; j < n; ++j) {
                    CD s = 0;
                    for (int q = lp[i] - 1; q < lp[i + 1] - 1; ++q) {
                        const int k = li[q] - 1;
                        for (int t = up[k]; t < up[k + 1]; ++t)
                            if (ui[t] == j) s += c64(lv[q]) * c64(uv[t]);
                    }
                    const CD a = c64(A.dense[P[i] * n + Q[j]]);
                    e = std::max(e, std::abs(s - a));
                    sc = std::max(sc, std::abs(a));
                }
        CHECK(e <= 50 * tol * sc, "%s thr %g A(P,Q) - L U %.3g", tn<T>(), (double)thr, e);
        if (thr == R_<T>(1)) {   // partial pivoting: |L| <= 1
            bool bounded = true;
            for (const T& l : lv) bounded &= std::abs(c64(l)) <= 1 + 1e-6;
            CHECK(bounded, "%s partial pivoting bounds L", tn<T>());
        }
    }
    // the threshold: [[0.5, 1], [1, 1]] keeps its diagonal pivot when 0.5 >= threshold * 1
    {
        const std::vector<T> d2 = {T(0.5f), T(1), T(1), T(1)};
        Sp<T> M = fromDense(2, 2, d2);
        csrluInfoHost_t i2 = nullptr;
        cusolverSpCreateCsrluInfoHost(&i2);
        cusolverSpXcsrluAnalysisHost(H, 2, M.nnz(), D0, M.rp.data(), M.ci.data(), i2);
        for (R_<T> thr : {R_<T>(0), R_<T>(0.4), R_<T>(0.6), R_<T>(1)}) {
            CHECK(luFac(2, M, D0, M.rp.data(), M.ci.data(), i2, thr, buf.data()) == CUSOLVER_STATUS_SUCCESS, "%s 2x2 factor", tn<T>());
            int nl = 0, nu = 0;
            cusolverSpXcsrluNnzHost(H, &nl, &nu, i2);
            CHECK(nl == 3 && nu == 3, "%s 2x2 nnz %d %d", tn<T>(), nl, nu);
            std::vector<int> P(2), Q(2), lp(3), li(3), up(3), ui(3);
            std::vector<T> lv(3), uv(3);
            luExt(P.data(), Q.data(), D0, lv.data(), lp.data(), li.data(), D0, uv.data(), up.data(), ui.data(), i2, buf.data());
            const bool keep = thr <= R_<T>(0.5);
            CHECK(P[0] == (keep ? 0 : 1) && P[1] == (keep ? 1 : 0), "%s threshold %g: P = %d %d", tn<T>(), (double)thr, P[0], P[1]);
            CHECK(std::abs(c64(lv[1]) - (keep ? 2.0 : 0.5)) < tol && std::abs(c64(uv[0]) - (keep ? 0.5 : 1.0)) < tol, "%s threshold %g: L, U",
                  tn<T>(), (double)thr);
            std::vector<T> b2 = {T(1), T(2)}, x2(2);
            luSol(2, b2.data(), x2.data(), i2, buf.data());
            CHECK(residual(d2, 2, 2, x2.data(), b2.data()) < 10 * tol, "%s 2x2 solve", tn<T>());
        }
        cusolverSpDestroyCsrluInfoHost(i2);
    }
    // the same pattern given 1-based
    {
        const std::vector<int> rp1 = A.rp1(), ci1 = A.ci1();
        CHECK(luFac(n, A, D1, rp1.data(), ci1.data(), info, R_<T>(1), buf.data()) == CUSOLVER_STATUS_SUCCESS, "%s base 1", tn<T>());
        luSol(n, b.data(), x.data(), info, buf.data());
        CHECK(residual(A.dense, n, n, x.data(), b.data()) < 100 * tol, "%s base 1 solve", tn<T>());
    }
    // another pattern than the analyzed one; factors of another element type
    {
        Sp<T> B = general<T>(n);
        CHECK(luFac(n, B, D0, B.rp.data(), B.ci.data(), info, R_<T>(1), buf.data()) == CUSOLVER_STATUS_INVALID_VALUE, "%s other pattern",
              tn<T>());
        if constexpr (!std::is_same<T, double>::value) {
            double bd[1] = {1}, xd[1];
            int pp;
            CHECK(cusolverSpDcsrluSolveHost(H, n, bd, xd, info, buf.data()) == CUSOLVER_STATUS_INVALID_VALUE, "%s solve as D", tn<T>());
            CHECK(cusolverSpDcsrluZeroPivotHost(H, info, 0.0, &pp) == CUSOLVER_STATUS_INVALID_VALUE, "%s zero pivot as D", tn<T>());
        }
    }
    // a singular matrix: an exactly zero column
    {
        std::vector<T> d = A.dense;
        for (int i = 0; i < n; ++i) d[i * n + 5] = T(0);
        d[5 * n + 5] = T(0);
        Sp<T> S = fromDense(n, n, d);
        cusolverSpXcsrluAnalysisHost(H, n, S.nnz(), D0, S.rp.data(), S.ci.data(), info);
        CHECK(luFac(n, S, D0, S.rp.data(), S.ci.data(), info, R_<T>(1), buf.data()) == CUSOLVER_STATUS_SUCCESS, "%s singular factor", tn<T>());
        CHECK(luZp<T>(info, R_<T>(0), &pos) == CUSOLVER_STATUS_SUCCESS && pos >= 0 && pos <= 5, "%s singular at %d", tn<T>(), pos);
        CHECK(luZp<T>(info, R_<T>(1e30), &pos) == CUSOLVER_STATUS_SUCCESS && pos == 0, "%s huge tol %d", tn<T>(), pos);
    }
    CHECK(cusolverSpDestroyCsrluInfoHost(info) == CUSOLVER_STATUS_SUCCESS, "%s destroy lu", tn<T>());
}

// the extracted LU driving cuSolverRF, as NVIDIA's refactorization sample does
static void testLuToRf() {
    const int n = 30;
    Sp<double> A = general<double>(n);
    csrluInfoHost_t info = nullptr;
    cusolverSpCreateCsrluInfoHost(&info);
    cusolverSpXcsrluAnalysisHost(H, n, A.nnz(), D0, A.rp.data(), A.ci.data(), info);
    size_t in = 0, wk = 0;
    cusolverSpDcsrluBufferInfoHost(H, n, A.nnz(), D0, A.v.data(), A.rp.data(), A.ci.data(), info, &in, &wk);
    std::vector<char> buf(wk);
    cusolverSpDcsrluFactorHost(H, n, A.nnz(), D0, A.v.data(), A.rp.data(), A.ci.data(), info, 1.0, buf.data());
    int nl = 0, nu = 0;
    cusolverSpXcsrluNnzHost(H, &nl, &nu, info);
    std::vector<int> P(n), Q(n), lp(n + 1), li(nl), up(n + 1), ui(nu);
    std::vector<double> lv(nl), uv(nu);
    CHECK(cusolverSpDcsrluExtractHost(H, P.data(), Q.data(), D0, lv.data(), lp.data(), li.data(), D0, uv.data(), up.data(), ui.data(), info,
                                      buf.data()) == CUSOLVER_STATUS_SUCCESS,
          "rf extract");
    cusolverRfHandle_t rf = nullptr;
    cusolverRfCreate(&rf);
    CHECK(cusolverRfSetupHost(n, A.nnz(), A.rp.data(), A.ci.data(), A.v.data(), nl, lp.data(), li.data(), lv.data(), nu, up.data(), ui.data(),
                              uv.data(), P.data(), Q.data(), rf) == CUSOLVER_STATUS_SUCCESS,
          "rf setup from the extracted factors");
    CHECK(cusolverRfAnalyze(rf) == CUSOLVER_STATUS_SUCCESS, "rf analyze");
    // new values in the same pattern
    Sp<double> A2 = A;
    for (int i = 0; i < n; ++i)
        for (int q = A2.rp[i]; q < A2.rp[i + 1]; ++q) {
            A2.v[q] *= 1 + 0.2 * std::uniform_real_distribution<double>(-1, 1)(rng);
            A2.dense[i * n + A2.ci[q]] = A2.v[q];
        }
    CHECK(cusolverRfResetValues(n, A2.nnz(), A2.rp.data(), A2.ci.data(), A2.v.data(), P.data(), Q.data(), rf) == CUSOLVER_STATUS_SUCCESS,
          "rf reset");
    CHECK(cusolverRfRefactor(rf) == CUSOLVER_STATUS_SUCCESS, "rf refactor");
    std::vector<double> b = rvec<double>(n), x = b, t(n);
    CHECK(cusolverRfSolve(rf, P.data(), Q.data(), 1, t.data(), n, x.data(), n) == CUSOLVER_STATUS_SUCCESS, "rf solve");
    const double r = residual(A2.dense, n, n, x.data(), b.data());
    CHECK(r < 1e-9, "rf from extracted LU: residual %.3g", r);
    cusolverRfDestroy(rf);
    cusolverSpDestroyCsrluInfoHost(info);
}

// ── Cholesky ────────────────────────────────────────────────────────────────
// the number of nonzeros of the Cholesky factor of the lower triangle's pattern, by dense
// symbolic elimination
template <class T> size_t denseCholCount(const Sp<T>& A) {
    const int n = A.n;
    std::vector<std::set<int>> col(n);   // rows of column j below the diagonal
    for (int i = 0; i < n; ++i)
        for (int q = A.rp[i]; q < A.rp[i + 1]; ++q)
            if (A.ci[q] < i) col[A.ci[q]].insert(i);
    size_t count = 0;
    for (int j = 0; j < n; ++j) {
        count += 1 + col[j].size();
        if (!col[j].empty()) {
            const int p = *col[j].begin();   // the parent receives the rest
            for (int r : col[j])
                if (r != p) col[p].insert(r);
        }
    }
    return count;
}
template <class T, class I> void testChol(bool device) {
    const int n = 36;
    const double tol = tolOf<T>();
    std::vector<T> full;
    Sp<T> A = hpdLower<T>(n, full);
    I info = nullptr;
    if constexpr (std::is_same<I, csrcholInfo_t>::value) CHECK(cusolverSpCreateCsrcholInfo(&info) == CUSOLVER_STATUS_SUCCESS, "create");
    else CHECK(cusolverSpCreateCsrcholInfoHost(&info) == CUSOLVER_STATUS_SUCCESS, "create");
    cusolverStatus_t st;
    if constexpr (std::is_same<I, csrcholInfo_t>::value) st = cusolverSpXcsrcholAnalysis(H, n, A.nnz(), D0, A.rp.data(), A.ci.data(), info);
    else st = cusolverSpXcsrcholAnalysisHost(H, n, A.nnz(), D0, A.rp.data(), A.ci.data(), info);
    CHECK(st == CUSOLVER_STATUS_SUCCESS, "%s chol analysis", tn<T>());
    size_t in = 0, wk = 0;
    CHECK(chBuf(A, info, &in, &wk) == CUSOLVER_STATUS_SUCCESS, "%s chol buffer", tn<T>());
    const size_t nnzL = denseCholCount(A);
    CHECK(in == nnzL * (sizeof(T) + sizeof(int)) + (n + 1) * sizeof(int) * 3, "%s chol internal size %zu for nnz(L) %zu", tn<T>(), in, nnzL);
    // device or host memory for the workspace and vectors
    void* buf = nullptr;
    std::vector<char> hbuf(wk);
    if (device) cudaMalloc(&buf, wk); else buf = hbuf.data();
    CHECK(chFac(A, A.v.data(), info, buf) == CUSOLVER_STATUS_SUCCESS, "%s chol factor", tn<T>());
    int pos = 7;
    CHECK(chZp<T>(info, R_<T>(0), &pos) == CUSOLVER_STATUS_SUCCESS && pos == -1, "%s chol zero pivot %d", tn<T>(), pos);
    std::vector<T> b = rvec<T>(n), x(n);
    CHECK(chSol(n, b.data(), x.data(), info, buf) == CUSOLVER_STATUS_SUCCESS, "%s chol solve", tn<T>());
    const double r = residual(full, n, n, x.data(), b.data());
    CHECK(r < 100 * tol, "%s chol residual %.3g (upper triangle not read)", tn<T>(), r);
    if constexpr (std::is_same<I, csrcholInfo_t>::value) {   // the diagonal of G against a dense Cholesky
        std::vector<R_<T>> dg(n);
        CHECK(chDiag<T>(info, dg.data()) == CUSOLVER_STATUS_SUCCESS, "%s chol diag", tn<T>());
        std::vector<CD> g(static_cast<size_t>(n) * n);
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j) g[i * n + j] = c64(full[i * n + j]);
        double e = 0;
        for (int k = 0; k < n; ++k) {
            double d = g[k * n + k].real();
            for (int j = 0; j < k; ++j) d -= std::norm(g[k * n + j]);
            d = std::sqrt(d);
            g[k * n + k] = d;
            for (int i = k + 1; i < n; ++i) {
                CD s = g[i * n + k];
                for (int j = 0; j < k; ++j) s -= g[i * n + j] * std::conj(g[k * n + j]);
                g[i * n + k] = s / d;
            }
            e = std::max(e, std::fabs(d - static_cast<double>(dg[k])));
        }
        CHECK(e < 50 * tol * n, "%s chol diag vs dense %.3g", tn<T>(), e);
    }
    // not positive definite at step 9 (values only: the same pattern)
    std::vector<T> np = A.v;
    for (int q = A.rp[9]; q < A.rp[10]; ++q)
        if (A.ci[q] == 9) np[q] = T(-1);
    CHECK(chFac(A, np.data(), info, buf) == CUSOLVER_STATUS_SUCCESS, "%s chol factor not PD", tn<T>());
    CHECK(chZp<T>(info, R_<T>(0), &pos) == CUSOLVER_STATUS_SUCCESS && pos == 9, "%s not PD at %d", tn<T>(), pos);
    CHECK(chSol(n, b.data(), x.data(), info, buf) == CUSOLVER_STATUS_INVALID_VALUE, "%s solve without factors", tn<T>());
    CHECK(chFac(A, A.v.data(), info, buf) == CUSOLVER_STATUS_SUCCESS, "%s chol refactor", tn<T>());
    CHECK(chZp<T>(info, R_<T>(1e30), &pos) == CUSOLVER_STATUS_SUCCESS && pos == 0, "%s chol huge tol", tn<T>());
    CHECK(chFac(A, A.v.data(), info, nullptr) == CUSOLVER_STATUS_INVALID_VALUE, "%s null buffer", tn<T>());
    if (device) cudaFree(buf);
    if constexpr (std::is_same<I, csrcholInfo_t>::value) CHECK(cusolverSpDestroyCsrcholInfo(info) == CUSOLVER_STATUS_SUCCESS, "destroy");
    else CHECK(cusolverSpDestroyCsrcholInfoHost(info) == CUSOLVER_STATUS_SUCCESS, "destroy");
}

// ── QR ──────────────────────────────────────────────────────────────────────
template <class T, class I> void testQr() {
    const int m = 50, n = 30;
    const double tol = tolOf<T>();
    std::vector<T> d(static_cast<size_t>(m) * n, T(0));
    for (int i = 0; i < m; ++i)
        for (int t = 0; t < 3; ++t) d[i * n + static_cast<int>(rng() % n)] = rnd<T>();
    for (int j = 0; j < n; ++j) d[j * n + j] += T(3);
    Sp<T> A = fromDense(m, n, d);
    I info = nullptr;
    cusolverStatus_t st;
    if constexpr (std::is_same<I, csrqrInfo_t>::value) cusolverSpCreateCsrqrInfo(&info);
    else cusolverSpCreateCsrqrInfoHost(&info);
    auto analysis = [&](const Sp<T>& M) {
        if constexpr (std::is_same<I, csrqrInfo_t>::value) return cusolverSpXcsrqrAnalysis(H, M.m, M.n, M.nnz(), D0, M.rp.data(), M.ci.data(), info);
        else return cusolverSpXcsrqrAnalysisHost(H, M.m, M.n, M.nnz(), D0, M.rp.data(), M.ci.data(), info);
    };
    {   // m < n
        Sp<T> wide = fromDense(10, 20, std::vector<T>(200, T(1)));
        CHECK(analysis(wide) == CUSOLVER_STATUS_INVALID_VALUE, "%s qr m < n", tn<T>());
    }
    st = analysis(A);
    CHECK(st == CUSOLVER_STATUS_SUCCESS, "%s qr analysis", tn<T>());
    size_t in = 0, wk = 0;
    CHECK(qrBuf(A, info, &in, &wk) == CUSOLVER_STATUS_SUCCESS && wk >= (m + n) * sizeof(T), "%s qr buffer", tn<T>());
    std::vector<char> buf(wk);
    std::vector<T> b = rvec<T>(m), b0 = b, x(n);
    CHECK(qrFac(A, b.data(), x.data(), info, buf.data()) == CUSOLVER_STATUS_INVALID_VALUE, "%s factor before setup", tn<T>());
    CHECK(qrSet(A, T(0), info) == CUSOLVER_STATUS_SUCCESS, "%s qr setup", tn<T>());
    CHECK(qrFac(A, b.data(), x.data(), info, buf.data()) == CUSOLVER_STATUS_SUCCESS, "%s qr factor + solve", tn<T>());
    // the normal equations: A^H (A x - b) = 0
    auto normal = [&](const std::vector<T>& dd, const std::vector<T>& xx, const std::vector<T>& bb, T mu) {
        std::vector<CD> r(m);
        for (int i = 0; i < m; ++i) {
            r[i] = -c64(bb[i]);
            for (int j = 0; j < n; ++j) r[i] += (c64(dd[i * n + j]) - (i == j ? c64(mu) : CD(0))) * c64(xx[j]);
        }
        double e = 0, s = 0;
        for (int j = 0; j < n; ++j) {
            CD t = 0;
            for (int i = 0; i < m; ++i) t += std::conj(c64(dd[i * n + j]) - (i == j ? c64(mu) : CD(0))) * r[i];
            e = std::max(e, std::abs(t));
        }
        for (const T& v : bb) s = std::max(s, std::abs(c64(v)));
        return e / s;
    };
    CHECK(normal(d, x, b0, T(0)) < 100 * tol * n, "%s qr least squares %.3g", tn<T>(), normal(d, x, b0, T(0)));
    CHECK(b == b0, "%s b not modified", tn<T>());
    int pos = 7;
    CHECK(qrZp<T>(info, R_<T>(0), &pos) == CUSOLVER_STATUS_SUCCESS && pos == -1, "%s qr zero pivot %d", tn<T>(), pos);
    std::vector<T> b2 = rvec<T>(m), x2(n);
    CHECK(qrSol(m, n, b2.data(), x2.data(), info, buf.data()) == CUSOLVER_STATUS_SUCCESS, "%s qr solve", tn<T>());
    CHECK(normal(d, x2, b2, T(0)) < 100 * tol * n, "%s qr second solve", tn<T>());
    CHECK(qrFac<T>(A, nullptr, nullptr, info, buf.data()) == CUSOLVER_STATUS_SUCCESS, "%s factor only", tn<T>());
    CHECK(qrFac<T>(A, b.data(), nullptr, info, buf.data()) == CUSOLVER_STATUS_INVALID_VALUE, "%s b without x", tn<T>());
    CHECK(qrSol(m, n + 1, b2.data(), x2.data(), info, buf.data()) == CUSOLVER_STATUS_INVALID_VALUE, "%s solve other size", tn<T>());
    // a shift: (A - mu I) on a square matrix
    {
        const int k = 25;
        std::vector<T> sq(static_cast<size_t>(k) * k, T(0));
        for (int i = 0; i < k; ++i) {
            for (int t = 0; t < 3; ++t) sq[i * k + static_cast<int>(rng() % k)] = rnd<T>();
            sq[i * k + i] = T(4) + rnd<T>();
        }
        Sp<T> S = fromDense(k, k, sq);
        T mu = T(static_cast<R_<T>>(0.75));
        if constexpr (kCx<T>) mu = T(static_cast<R_<T>>(0.5), static_cast<R_<T>>(0.25));
        analysis(S);
        CHECK(qrSet(S, mu, info) == CUSOLVER_STATUS_SUCCESS, "%s shifted setup", tn<T>());
        std::vector<T> bs = rvec<T>(k), xs(k);
        CHECK(qrFac(S, bs.data(), xs.data(), info, buf.data()) == CUSOLVER_STATUS_SUCCESS, "%s shifted factor", tn<T>());
        std::vector<T> shifted = sq;
        for (int i = 0; i < k; ++i) shifted[i * k + i] -= mu;
        CHECK(residual(shifted, k, k, xs.data(), bs.data()) < 100 * tol, "%s (A - mu I) x = b %.3g", tn<T>(),
              residual(shifted, k, k, xs.data(), bs.data()));
    }
    // rank deficient: column 7 equal to column 3
    {
        std::vector<T> rd = d;
        for (int i = 0; i < m; ++i) {
            if (rd[i * n + 3] != T(0)) rd[i * n + 7] = rd[i * n + 3];
            else rd[i * n + 7] = T(0);
        }
        Sp<T> Rk = fromDense(m, n, rd);
        analysis(Rk);
        qrSet(Rk, T(0), info);
        CHECK(qrFac<T>(Rk, nullptr, nullptr, info, buf.data()) == CUSOLVER_STATUS_SUCCESS, "%s rank deficient factor", tn<T>());
        CHECK(qrZp<T>(info, R_<T>(std::is_same<R_<T>, float>::value ? 1e-4 : 1e-10), &pos) == CUSOLVER_STATUS_SUCCESS && pos == 7,
              "%s rank deficient at %d", tn<T>(), pos);
        Sp<T> other = A;
        CHECK(qrSet(other, T(0), info) == CUSOLVER_STATUS_INVALID_VALUE, "%s setup with another pattern", tn<T>());
    }
    if constexpr (std::is_same<I, csrqrInfo_t>::value) cusolverSpDestroyCsrqrInfo(info);
    else CHECK(cusolverSpDestroyCsrqrInfoHost(info) == CUSOLVER_STATUS_SUCCESS, "destroy");
}

static void testStatuses() {
    Sp<double> A = general<double>(8);
    csrluInfoHost_t lu = nullptr;
    cusolverSpCreateCsrluInfoHost(&lu);
    CHECK(cusolverSpXcsrluAnalysisHost(nullptr, 8, A.nnz(), D0, A.rp.data(), A.ci.data(), lu) == CUSOLVER_STATUS_NOT_INITIALIZED, "null handle");
    CHECK(cusolverSpXcsrluAnalysisHost(H, 8, A.nnz(), D0, A.rp.data(), A.ci.data(), nullptr) == CUSOLVER_STATUS_INVALID_VALUE, "null info");
    CHECK(cusolverSpXcsrluAnalysisHost(H, 0, A.nnz(), D0, A.rp.data(), A.ci.data(), lu) == CUSOLVER_STATUS_INVALID_VALUE, "n 0");
    CHECK(cusolverSpXcsrluAnalysisHost(H, 8, A.nnz() + 1, D0, A.rp.data(), A.ci.data(), lu) == CUSOLVER_STATUS_INVALID_VALUE, "nnz mismatch");
    cusparseMatDescr_t sym = nullptr;
    cusparseCreateMatDescr(&sym);
    cusparseSetMatType(sym, CUSPARSE_MATRIX_TYPE_SYMMETRIC);
    CHECK(cusolverSpXcsrluAnalysisHost(H, 8, A.nnz(), sym, A.rp.data(), A.ci.data(), lu) == CUSOLVER_STATUS_MATRIX_TYPE_NOT_SUPPORTED, "symmetric");
    int a = 0, b = 0;
    CHECK(cusolverSpXcsrluNnzHost(H, &a, &b, lu) == CUSOLVER_STATUS_INVALID_VALUE, "nnz before factor");
    CHECK(cusolverSpXcsrluNnzHost(nullptr, &a, &b, lu) == CUSOLVER_STATUS_NOT_INITIALIZED, "nnz null handle");
    CHECK(cusolverSpCreateCsrluInfoHost(nullptr) == CUSOLVER_STATUS_INVALID_VALUE, "create null");
    CHECK(cusolverSpDestroyCsrqrInfoHost(nullptr) == CUSOLVER_STATUS_INVALID_VALUE, "destroy null");
    cusolverSpDestroyCsrluInfoHost(lu);
    cusparseDestroyMatDescr(sym);
}

template <class T> void allTypes() {
    testLu<T>();
    testChol<T, csrcholInfoHost_t>(false);
    testChol<T, csrcholInfo_t>(true);
    testQr<T, csrqrInfoHost_t>();
    testQr<T, csrqrInfo_t>();
}

int main() {
    cusolverSpCreate(&H);
    cusparseCreateMatDescr(&D0);
    cusparseCreateMatDescr(&D1);
    cusparseSetMatIndexBase(D1, CUSPARSE_INDEX_BASE_ONE);
    allTypes<float>();
    allTypes<double>();
    allTypes<std::complex<float>>();
    allTypes<std::complex<double>>();
    testLuToRf();
    testStatuses();
    cusolverSpDestroy(H);
    std::printf("cusolverSp low-level: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
