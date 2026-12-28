// cuSolverSP against its definitions, for float / double / complex<float> / complex<double>:
// every function of cusolverSp.h. Solutions are checked by their residuals (A x = b, the normal
// equations, A x = mu x), the minimum-norm solution of a rank-deficient problem against its closed
// form, eigenvalue counts against known spectra, orderings against the fill and bandwidth they
// exist to reduce, MC21 against the diagonal it promises, csrperm against the documentation's
// example, and the statuses the documentation lists.

#include "vgre/api/cusolver_shim.h"
#include "vgre/api/cusparse_shim.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <random>
#include <set>
#include <string>
#include <type_traits>
#include <vector>

static int g_checks = 0, g_fail = 0;
#define CHECK(c, ...)                                     \
    do {                                                  \
        ++g_checks;                                       \
        if (!(c)) {                                       \
            ++g_fail;                                     \
            std::printf("FAIL line %d: ", __LINE__);      \
            std::printf(__VA_ARGS__);                     \
            std::printf("\n");                            \
        }                                                 \
    } while (0)

static cusolverSpHandle_t H;
static cusparseMatDescr_t D0, D1, DSYM;   // general base 0, general base 1, symmetric
static std::mt19937 rng(20261228);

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
    else return T(u(rng));
}
template <class T> double tolOf() { return std::is_same<R_<T>, float>::value ? 2e-3 : 1e-9; }
template <class T> std::string tn() {
    return std::is_same<T, float>::value ? "S" : std::is_same<T, double>::value ? "D" : std::is_same<T, std::complex<float>>::value ? "C" : "Z";
}

// a CSR matrix with its dense copy
template <class T> struct Sp {
    int m = 0, n = 0;
    std::vector<int> rp, ci;
    std::vector<T> v;
    int nnz() const { return static_cast<int>(ci.size()); }
    std::vector<T> dense() const {
        std::vector<T> A(static_cast<size_t>(m) * n, T(0));
        for (int r = 0; r < m; ++r)
            for (int q = rp[r]; q < rp[r + 1]; ++q) A[static_cast<size_t>(r) + static_cast<size_t>(ci[q]) * m] += v[q];
        return A;
    }
    Sp based(int b) const {   // the same matrix with index base b
        Sp s = *this;
        for (int& x : s.rp) x += b;
        for (int& x : s.ci) x += b;
        return s;
    }
};
template <class T> Sp<T> fromDense(int m, int n, const std::vector<T>& A) {
    Sp<T> s;
    s.m = m;
    s.n = n;
    s.rp.push_back(0);
    for (int r = 0; r < m; ++r) {
        for (int c = 0; c < n; ++c)
            if (A[static_cast<size_t>(r) + static_cast<size_t>(c) * m] != T(0)) {
                s.ci.push_back(c);
                s.v.push_back(A[static_cast<size_t>(r) + static_cast<size_t>(c) * m]);
            }
        s.rp.push_back(static_cast<int>(s.ci.size()));
    }
    return s;
}
// a random nonsymmetric sparse matrix that needs pivoting: density d, a weak diagonal
template <class T> Sp<T> randomSparse(int m, int n, double d, double diag) {
    std::vector<T> A(static_cast<size_t>(m) * n, T(0));
    std::uniform_real_distribution<double> u(0, 1);
    for (int c = 0; c < n; ++c)
        for (int r = 0; r < m; ++r)
            if (u(rng) < d || r == c) A[static_cast<size_t>(r) + static_cast<size_t>(c) * m] = rnd<T>() + (r == c ? T(diag) : T(0));
    return fromDense(m, n, A);
}
// the 2-d Laplacian on a g x g grid plus shift I (SPD for shift > 0); complex: Hermitian off-diagonals
template <class T> Sp<T> laplace2d(int g, double shift) {
    const int n = g * g;
    std::vector<T> A(static_cast<size_t>(n) * n, T(0));
    auto at = [&](int i, int j) -> T& { return A[static_cast<size_t>(i) + static_cast<size_t>(j) * n]; };
    T off = T(-1);
    if constexpr (kCx<T>) off = T(R_<T>(-0.6), R_<T>(0.8));   // |off| = 1
    for (int y = 0; y < g; ++y)
        for (int x = 0; x < g; ++x) {
            const int i = y * g + x;
            at(i, i) = T(4 + shift);
            if (x + 1 < g) { at(i, i + 1) = off; at(i + 1, i) = cj(off); }
            if (y + 1 < g) { at(i, i + g) = off; at(i + g, i) = cj(off); }
        }
    return fromDense(n, n, A);
}
template <class T> std::vector<T> mv(const Sp<T>& A, const std::vector<T>& x) {
    std::vector<T> y(static_cast<size_t>(A.m), T(0));
    for (int r = 0; r < A.m; ++r)
        for (int q = A.rp[r]; q < A.rp[r + 1]; ++q) y[static_cast<size_t>(r)] += A.v[q] * x[static_cast<size_t>(A.ci[q])];
    return y;
}
template <class T> double nrm(const std::vector<T>& x) {
    double s = 0;
    for (auto& e : x) s += static_cast<double>(std::norm(std::complex<double>(std::real(e), std::imag(e))));
    return std::sqrt(s);
}
template <class T> double relres(const Sp<T>& A, const std::vector<T>& x, const std::vector<T>& b) {
    std::vector<T> r = mv(A, x);
    for (size_t i = 0; i < r.size(); ++i) r[i] -= b[i];
    return nrm(r) / std::max(1e-300, nrm(b));
}
template <class T> std::vector<T> rvec(int n) {
    std::vector<T> x(static_cast<size_t>(n));
    for (auto& e : x) e = rnd<T>();
    return x;
}

// ── the API per type ────────────────────────────────────────────────────────
template <class T> struct Api;
#define SP_API(T, L, C, Rt, Zt)                                                                                                   \
    template <> struct Api<T> {                                                                                                   \
        using CT = C;                                                                                                             \
        using Z = Zt;                                                                                                             \
        static constexpr auto lsvluHost = cusolverSp##L##csrlsvluHost;                                                            \
        static constexpr auto lsvqr = cusolverSp##L##csrlsvqr;                                                                    \
        static constexpr auto lsvqrHost = cusolverSp##L##csrlsvqrHost;                                                            \
        static constexpr auto lsvchol = cusolverSp##L##csrlsvchol;                                                                \
        static constexpr auto lsvcholHost = cusolverSp##L##csrlsvcholHost;                                                        \
        static constexpr auto lsqvqrHost = cusolverSp##L##csrlsqvqrHost;                                                          \
        static constexpr auto eigvsi = cusolverSp##L##csreigvsi;                                                                  \
        static constexpr auto eigvsiHost = cusolverSp##L##csreigvsiHost;                                                          \
        static constexpr auto eigsHost = cusolverSp##L##csreigsHost;                                                              \
        static constexpr auto zfdHost = cusolverSp##L##csrzfdHost;                                                                \
        static constexpr auto qrBufferInfoBatched = cusolverSp##L##csrqrBufferInfoBatched;                                        \
        static constexpr auto qrsvBatched = cusolverSp##L##csrqrsvBatched;                                                        \
    }
SP_API(float, S, float, float, cuComplex);
SP_API(double, D, double, double, cuDoubleComplex);
SP_API(std::complex<float>, C, cuComplex, float, cuComplex);
SP_API(std::complex<double>, Z, cuDoubleComplex, double, cuDoubleComplex);
template <class T> auto P(const T* p) { return reinterpret_cast<const typename Api<T>::CT*>(p); }
template <class T> auto P(T* p) { return reinterpret_cast<typename Api<T>::CT*>(p); }
template <class T> typename Api<T>::CT toC(T x) {
    if constexpr (kCx<T>) return {x.real(), x.imag()};
    else return x;
}
template <class T> T fromC(typename Api<T>::CT x) {
    if constexpr (kCx<T>) return T(x.x, x.y);
    else return x;
}
template <class T> typename Api<T>::Z corner(double re, double im) { return {static_cast<R_<T>>(re), static_cast<R_<T>>(im)}; }

// ── linear solves ───────────────────────────────────────────────────────────
template <class T> void testLsv() {
    using A_ = Api<T>;
    const double tol = tolOf<T>();
    const int n = 60;
    const Sp<T> A = randomSparse<T>(n, n, 0.06, 0.05);
    const std::vector<T> b = rvec<T>(n);
    for (int base = 0; base < 2; ++base) {
        const Sp<T> Ab = A.based(base);
        const cusparseMatDescr_t d = base ? D1 : D0;
        for (int reorder = 0; reorder <= 3; ++reorder) {
            std::vector<T> x(static_cast<size_t>(n));
            int sing = -7;
            CHECK(A_::lsvluHost(H, n, A.nnz(), d, P(Ab.v.data()), Ab.rp.data(), Ab.ci.data(), P(b.data()), R_<T>(0), reorder, P(x.data()), &sing) ==
                          CUSOLVER_STATUS_SUCCESS &&
                      sing == -1,
                  "%s lsvluHost base %d reorder %d: singularity %d", tn<T>().c_str(), base, reorder, sing);
            CHECK(relres(A, x, b) < tol, "%s lsvluHost base %d reorder %d: residual %g", tn<T>().c_str(), base, reorder, relres(A, x, b));
            for (int dev = 0; dev < 2; ++dev) {
                std::vector<T> xq(static_cast<size_t>(n));
                sing = -7;
                const auto f = dev ? A_::lsvqr : A_::lsvqrHost;
                CHECK(f(H, n, A.nnz(), d, P(Ab.v.data()), Ab.rp.data(), Ab.ci.data(), P(b.data()), R_<T>(0), reorder, P(xq.data()), &sing) ==
                              CUSOLVER_STATUS_SUCCESS &&
                          sing == -1 && relres(A, xq, b) < tol,
                      "%s lsvqr%s base %d reorder %d: residual %g", tn<T>().c_str(), dev ? "" : "Host", base, reorder, relres(A, xq, b));
            }
        }
    }
    // in place (x and b the same array)
    {
        std::vector<T> xb = b;
        int sing = -7;
        A_::lsvluHost(H, n, A.nnz(), D0, P(A.v.data()), A.rp.data(), A.ci.data(), P(xb.data()), R_<T>(0), 1, P(xb.data()), &sing);
        CHECK(sing == -1 && relres(A, xb, b) < tol, "%s lsvluHost in place", tn<T>().c_str());
    }
    // the documentation's example: the 2nd column equal to the 1st gives singularity = 1
    {
        std::vector<T> M(static_cast<size_t>(n) * n, T(0));
        for (int c = 0; c < n; ++c)
            for (int r = 0; r < n; ++r)
                if (r == c || (r * 7 + c * 3) % 11 == 0) M[static_cast<size_t>(r) + static_cast<size_t>(c) * n] = T(1 + (r + 2 * c) % 5);
        for (int r = 0; r < n; ++r) M[static_cast<size_t>(r) + static_cast<size_t>(1) * n] = M[static_cast<size_t>(r)];
        const Sp<T> S = fromDense(n, n, M);
        std::vector<T> x(static_cast<size_t>(n), T(42));
        int s1 = -7, s2 = -7;
        A_::lsvluHost(H, n, S.nnz(), D0, P(S.v.data()), S.rp.data(), S.ci.data(), P(b.data()), R_<T>(1e-4), 0, P(x.data()), &s1);
        A_::lsvqrHost(H, n, S.nnz(), D0, P(S.v.data()), S.rp.data(), S.ci.data(), P(b.data()), R_<T>(1e-4), 0, P(x.data()), &s2);
        CHECK(s1 == 1 && s2 == 1, "%s singular: lu %d qr %d (expected 1)", tn<T>().c_str(), s1, s2);
    }
    // statuses
    std::vector<T> x(static_cast<size_t>(n));
    int sing;
    CHECK(A_::lsvluHost(nullptr, n, A.nnz(), D0, P(A.v.data()), A.rp.data(), A.ci.data(), P(b.data()), R_<T>(0), 0, P(x.data()), &sing) ==
              CUSOLVER_STATUS_NOT_INITIALIZED,
          "NULL handle");
    CHECK(A_::lsvqr(H, 0, A.nnz(), D0, P(A.v.data()), A.rp.data(), A.ci.data(), P(b.data()), R_<T>(0), 0, P(x.data()), &sing) ==
              CUSOLVER_STATUS_INVALID_VALUE,
          "n = 0");
    CHECK(A_::lsvluHost(H, n, A.nnz(), D0, P(A.v.data()), A.rp.data(), A.ci.data(), P(b.data()), R_<T>(0), 4, P(x.data()), &sing) ==
              CUSOLVER_STATUS_INVALID_VALUE,
          "reorder 4");
    CHECK(A_::lsvchol(H, n, A.nnz(), DSYM, P(A.v.data()), A.rp.data(), A.ci.data(), P(b.data()), R_<T>(0), 0, P(x.data()), &sing) ==
              CUSOLVER_STATUS_MATRIX_TYPE_NOT_SUPPORTED,
          "symmetric descriptor");
    CHECK(A_::lsvqrHost(H, n, A.nnz() + 1, D0, P(A.v.data()), A.rp.data(), A.ci.data(), P(b.data()), R_<T>(0), 0, P(x.data()), &sing) ==
              CUSOLVER_STATUS_INVALID_VALUE,
          "nnz inconsistent with the row pointers");
}

template <class T> void testChol() {
    using A_ = Api<T>;
    const double tol = tolOf<T>();
    const Sp<T> A = laplace2d<T>(7, 0.5);
    const int n = A.m;
    const std::vector<T> b = rvec<T>(n);
    // reorder 0: only the lower triangle is read; garbage in the strict upper part must not matter
    {
        Sp<T> Lg = A;
        for (int r = 0; r < n; ++r)
            for (int q = Lg.rp[r]; q < Lg.rp[r + 1]; ++q)
                if (Lg.ci[q] > r) Lg.v[q] = T(1000);
        for (int dev = 0; dev < 2; ++dev) {
            std::vector<T> x(static_cast<size_t>(n));
            int sing = -7;
            const auto f = dev ? A_::lsvchol : A_::lsvcholHost;
            CHECK(f(H, n, Lg.nnz(), D0, P(Lg.v.data()), Lg.rp.data(), Lg.ci.data(), P(b.data()), R_<T>(0), 0, P(x.data()), &sing) ==
                          CUSOLVER_STATUS_SUCCESS &&
                      sing == -1 && relres(A, x, b) < tol,
                  "%s lsvchol%s lower triangle only: residual %g", tn<T>().c_str(), dev ? "" : "Host", relres(A, x, b));
        }
        // just the lower triangle as input
        std::vector<T> Dn = A.dense();
        for (int c = 0; c < n; ++c)
            for (int r = 0; r < c; ++r) Dn[static_cast<size_t>(r) + static_cast<size_t>(c) * n] = T(0);
        const Sp<T> L = fromDense(n, n, Dn);
        std::vector<T> x(static_cast<size_t>(n));
        int sing = -7;
        A_::lsvcholHost(H, n, L.nnz(), D0, P(L.v.data()), L.rp.data(), L.ci.data(), P(b.data()), R_<T>(0), 0, P(x.data()), &sing);
        CHECK(sing == -1 && relres(A, x, b) < tol, "%s lsvcholHost from the lower triangle", tn<T>().c_str());
    }
    for (int reorder = 1; reorder <= 3; ++reorder) {   // reordered: the full matrix
        std::vector<T> x(static_cast<size_t>(n));
        int sing = -7;
        A_::lsvcholHost(H, n, A.nnz(), D0, P(A.v.data()), A.rp.data(), A.ci.data(), P(b.data()), R_<T>(0), reorder, P(x.data()), &sing);
        CHECK(sing == -1 && relres(A, x, b) < tol, "%s lsvcholHost reorder %d: residual %g", tn<T>().c_str(), reorder, relres(A, x, b));
    }
    // not positive definite from row k on: singularity = k
    {
        Sp<T> N = A;
        const int k = 9;
        for (int q = N.rp[k]; q < N.rp[k + 1]; ++q)
            if (N.ci[q] == k) N.v[q] = T(-3);
        std::vector<T> x(static_cast<size_t>(n));
        int sing = -7;
        A_::lsvcholHost(H, n, N.nnz(), D0, P(N.v.data()), N.rp.data(), N.ci.data(), P(b.data()), R_<T>(0), 0, P(x.data()), &sing);
        CHECK(sing == k, "%s lsvchol not positive definite: singularity %d (expected %d)", tn<T>().c_str(), sing, k);
        // near singular under the tolerance: G(0,0) = sqrt(4.5) <= tol = 3
        A_::lsvcholHost(H, n, A.nnz(), D0, P(A.v.data()), A.rp.data(), A.ci.data(), P(b.data()), R_<T>(3), 0, P(x.data()), &sing);
        CHECK(sing == 0, "%s lsvchol tolerance: singularity %d", tn<T>().c_str(), sing);
    }
}

// ── least squares ───────────────────────────────────────────────────────────
template <class T> void testLsq() {
    using A_ = Api<T>;
    const double tol = tolOf<T>();
    const int m = 40, n = 15;
    const Sp<T> A = randomSparse<T>(m, n, 0.15, 1.0);
    const std::vector<T> b = rvec<T>(m);
    auto normalEq = [&](const Sp<T>& M, const std::vector<T>& x) {   // ||M^H (b - M x)|| / (||M||^2 ||x|| + ...)
        std::vector<T> r = mv(M, x);
        for (int i = 0; i < M.m; ++i) r[static_cast<size_t>(i)] = b[static_cast<size_t>(i)] - r[static_cast<size_t>(i)];
        std::vector<T> g(static_cast<size_t>(M.n), T(0));
        for (int i = 0; i < M.m; ++i)
            for (int q = M.rp[i]; q < M.rp[i + 1]; ++q) g[static_cast<size_t>(M.ci[q])] += cj(M.v[q]) * r[static_cast<size_t>(i)];
        return nrm(g) / nrm(b);
    };
    {   // full rank: P = I, rank n, min_norm = ||b - A x||
        std::vector<T> x(static_cast<size_t>(n));
        std::vector<int> p(static_cast<size_t>(n), -1);
        int rank = -1;
        R_<T> mn = -1;
        CHECK(A_::lsqvqrHost(H, m, n, A.nnz(), D0, P(A.v.data()), A.rp.data(), A.ci.data(), P(b.data()), R_<T>(1e-6), &rank, P(x.data()), p.data(),
                             &mn) == CUSOLVER_STATUS_SUCCESS,
              "lsqvqrHost");
        bool ident = true;
        for (int i = 0; i < n; ++i) ident &= p[static_cast<size_t>(i)] == i;
        std::vector<T> r = mv(A, x);
        for (int i = 0; i < m; ++i) r[static_cast<size_t>(i)] -= b[static_cast<size_t>(i)];
        CHECK(rank == n && ident && normalEq(A, x) < tol && std::fabs(double(mn) - nrm(r)) < tol * nrm(b),
              "%s lsqvqrHost full rank: rank %d, normal equations %g, min_norm %g vs %g", tn<T>().c_str(), rank, normalEq(A, x), double(mn), nrm(r));
    }
    {   // rank deficient: column 4 repeated as column 11 -> rank n - 1, p ends with 11, x(4) = x(11)
        std::vector<T> Dn = A.dense();
        for (int i = 0; i < m; ++i) Dn[static_cast<size_t>(i) + 11 * static_cast<size_t>(m)] = Dn[static_cast<size_t>(i) + 4 * static_cast<size_t>(m)];
        const Sp<T> B = fromDense(m, n, Dn);
        std::vector<T> x(static_cast<size_t>(n));
        std::vector<int> p(static_cast<size_t>(n), -1);
        int rank = -1;
        R_<T> mn = -1;
        A_::lsqvqrHost(H, m, n, B.nnz(), D0, P(B.v.data()), B.rp.data(), B.ci.data(), P(b.data()), R_<T>(1e-4), &rank, P(x.data()), p.data(), &mn);
        // the reference: the same problem without column 11, its coefficient split evenly
        std::vector<T> Dr;
        for (int c = 0; c < n; ++c)
            if (c != 11) Dr.insert(Dr.end(), Dn.begin() + static_cast<long>(c) * m, Dn.begin() + static_cast<long>(c + 1) * m);
        const Sp<T> Br = fromDense(m, n - 1, Dr);
        std::vector<T> xr(static_cast<size_t>(n - 1));
        std::vector<int> pr(static_cast<size_t>(n - 1));
        int rr;
        R_<T> mr;
        A_::lsqvqrHost(H, m, n - 1, Br.nnz(), D0, P(Br.v.data()), Br.rp.data(), Br.ci.data(), P(b.data()), R_<T>(1e-4), &rr, P(xr.data()), pr.data(),
                       &mr);
        std::vector<T> want(static_cast<size_t>(n));
        for (int c = 0, k = 0; c < n; ++c) want[static_cast<size_t>(c)] = c == 11 ? T(0) : xr[static_cast<size_t>(k++)];
        want[4] /= T(2);
        want[11] = want[4];
        double e = 0;
        for (int c = 0; c < n; ++c) e = std::max(e, double(std::abs(x[static_cast<size_t>(c)] - want[static_cast<size_t>(c)])));
        CHECK(rank == n - 1 && p[static_cast<size_t>(n - 1)] == 11 && e < tol * 10 && std::fabs(double(mn) - double(mr)) < tol * nrm(b),
              "%s lsqvqrHost rank deficient: rank %d, p[last] %d, min-norm error %g", tn<T>().c_str(), rank, p[static_cast<size_t>(n - 1)], e);
    }
    std::vector<T> x(static_cast<size_t>(n));
    std::vector<int> p(static_cast<size_t>(n));
    int rank;
    R_<T> mn;
    CHECK(A_::lsqvqrHost(H, n - 1, n, A.nnz(), D0, P(A.v.data()), A.rp.data(), A.ci.data(), P(b.data()), R_<T>(0), &rank, P(x.data()), p.data(), &mn) ==
              CUSOLVER_STATUS_INVALID_VALUE,
          "lsqvqr m < n");
}

// ── eigenvalues ─────────────────────────────────────────────────────────────
// the tridiagonal (-1, 2, -1) of order n: eigenvalues 2 - 2 cos(k pi / (n + 1))
template <class T> Sp<T> tridiag(int n) {
    std::vector<T> A(static_cast<size_t>(n) * n, T(0));
    T off = T(-1);
    if constexpr (kCx<T>) off = T(R_<T>(0), R_<T>(-1));   // Hermitian, same spectrum
    for (int i = 0; i < n; ++i) {
        A[static_cast<size_t>(i) * (n + 1)] = T(2);
        if (i + 1 < n) {
            A[static_cast<size_t>(i + 1) + static_cast<size_t>(i) * n] = off;
            A[static_cast<size_t>(i) + static_cast<size_t>(i + 1) * n] = cj(off);
        }
    }
    return fromDense(n, n, A);
}
template <class T> void testEig() {
    using A_ = Api<T>;
    const int n = 30;
    const Sp<T> A = tridiag<T>(n);
    const double pi = 3.14159265358979323846;
    auto lam = [&](int k) { return 2 - 2 * std::cos(k * pi / (n + 1)); };
    std::vector<T> x0 = rvec<T>(n);
    for (int dev = 0; dev < 2; ++dev) {   // nearest to lam(7) + 0.01
        std::vector<T> x(static_cast<size_t>(n));
        typename Api<T>::CT mu{};
        const auto f = dev ? A_::eigvsi : A_::eigvsiHost;
        const T mu0 = T(lam(7) + 0.01);
        CHECK(f(H, n, A.nnz(), D0, P(A.v.data()), A.rp.data(), A.ci.data(), toC(mu0), P(x0.data()), 100, R_<T>(tolOf<T>() * 1e-2), &mu, P(x.data())) ==
                  CUSOLVER_STATUS_SUCCESS,
              "eigvsi");
        const T m_ = fromC<T>(mu);
        std::vector<T> r = mv(A, x);
        for (int i = 0; i < n; ++i) r[static_cast<size_t>(i)] -= m_ * x[static_cast<size_t>(i)];
        CHECK(std::abs(m_ - T(lam(7))) < tolOf<T>() && nrm(r) < tolOf<T>() && std::fabs(nrm(x) - 1) < tolOf<T>(),
              "%s eigvsi%s: mu %g (want %g), residual %g", tn<T>().c_str(), dev ? "" : "Host", double(std::real(m_)), lam(7), nrm(r));
    }
    {   // the shift an exact eigenvalue: diag(1..n), mu0 = 3
        std::vector<T> Dg(static_cast<size_t>(n) * n, T(0));
        for (int i = 0; i < n; ++i) Dg[static_cast<size_t>(i) * (n + 1)] = T(i + 1);
        const Sp<T> S = fromDense(n, n, Dg);
        std::vector<T> x(static_cast<size_t>(n));
        typename Api<T>::CT mu{};
        A_::eigvsiHost(H, n, S.nnz(), D0, P(S.v.data()), S.rp.data(), S.ci.data(), toC(T(3)), P(x0.data()), 20, R_<T>(1e-3), &mu, P(x.data()));
        CHECK(std::abs(fromC<T>(mu) - T(3)) < tolOf<T>() && std::abs(std::abs(x[2]) - 1) < tolOf<T>(), "%s eigvsi at an exact eigenvalue: mu %g",
              tn<T>().c_str(), double(std::real(fromC<T>(mu))));
    }
    {   // counts: eigenvalues in [lam(5) - d, lam(12) + d] are k = 5..12
        const double dl = 0.5 * (lam(6) - lam(5));
        int num = -1;
        CHECK(A_::eigsHost(H, n, A.nnz(), D0, P(A.v.data()), A.rp.data(), A.ci.data(), corner<T>(lam(5) - dl, -0.05), corner<T>(lam(12) + dl, 0.05),
                           &num) == CUSOLVER_STATUS_SUCCESS &&
                  num == 8,
              "%s eigsHost: %d eigenvalues in the box (expected 8)", tn<T>().c_str(), num);
        A_::eigsHost(H, n, A.nnz(), D0, P(A.v.data()), A.rp.data(), A.ci.data(), corner<T>(-1, -1), corner<T>(5, 1), &num);
        CHECK(num == n, "%s eigsHost: all %d (expected %d)", tn<T>().c_str(), num, n);
        A_::eigsHost(H, n, A.nnz(), D0, P(A.v.data()), A.rp.data(), A.ci.data(), corner<T>(5, -1), corner<T>(6, 1), &num);
        CHECK(num == 0, "%s eigsHost: none in an empty box (%d)", tn<T>().c_str(), num);
        A_::eigsHost(H, n, A.nnz(), D0, P(A.v.data()), A.rp.data(), A.ci.data(), corner<T>(5, 1), corner<T>(-1, -1), &num);
        CHECK(num == n, "%s eigsHost: corners given the other way round (%d)", tn<T>().c_str(), num);
        A_::eigsHost(H, n, A.nnz(), D0, P(A.v.data()), A.rp.data(), A.ci.data(), corner<T>(-1, 0), corner<T>(5, 0), &num);
        CHECK(num == 0, "%s eigsHost: a box of zero height (%d)", tn<T>().c_str(), num);
    }
    if constexpr (kCx<T>) {   // non-Hermitian: eigenvalues off the real axis
        const int k = 6;
        std::vector<T> M(static_cast<size_t>(k) * k, T(0));
        const T ev[k] = {T(1, 1), T(1, -1), T(-2, 0.5), T(0.3, 2), T(3, -2), T(0, 0)};
        for (int i = 0; i < k; ++i) {
            M[static_cast<size_t>(i) * (k + 1)] = ev[i];
            if (i + 1 < k) M[static_cast<size_t>(i) + static_cast<size_t>(i + 1) * k] = T(0.7, 0.2);   // upper triangular: same eigenvalues
        }
        const Sp<T> S = fromDense(k, k, M);
        int num = -1;
        A_::eigsHost(H, k, S.nnz(), D0, P(S.v.data()), S.rp.data(), S.ci.data(), corner<T>(0.5, 0.5), corner<T>(1.5, 2.5), &num);
        CHECK(num == 1, "%s eigsHost non-Hermitian upper half: %d", tn<T>().c_str(), num);
        A_::eigsHost(H, k, S.nnz(), D0, P(S.v.data()), S.rp.data(), S.ci.data(), corner<T>(-0.5, -3), corner<T>(3.5, 0.2), &num);
        CHECK(num == 3, "%s eigsHost non-Hermitian lower box: %d (expected 3)", tn<T>().c_str(), num);
    }
}

// ── MC21 ────────────────────────────────────────────────────────────────────
template <class T> void testZfd() {
    using A_ = Api<T>;
    const int n = 40;
    // a row permutation of a matrix with a full diagonal, zero diagonal after permuting, plus noise
    std::vector<int> perm(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) perm[static_cast<size_t>(i)] = i;
    std::shuffle(perm.begin(), perm.end(), rng);
    std::vector<T> M(static_cast<size_t>(n) * n, T(0));
    std::uniform_real_distribution<double> u(0, 1);
    for (int c = 0; c < n; ++c) {
        M[static_cast<size_t>(perm[static_cast<size_t>(c)]) + static_cast<size_t>(c) * n] = rnd<T>() + T(2);
        for (int r = 0; r < n; ++r)
            if (u(rng) < 0.04 && r != c) M[static_cast<size_t>(r) + static_cast<size_t>(c) * n] = rnd<T>() + T(2);
    }
    for (int i = 0; i < n; ++i) M[static_cast<size_t>(i) * (n + 1)] = T(0);
    for (int c = 0; c < n; ++c) M[static_cast<size_t>(perm[static_cast<size_t>(c)]) + static_cast<size_t>(c) * n] = T(3);
    Sp<T> S = fromDense(n, n, M);
    // an explicit zero entry is not a nonzero: store one in row 0 at column 1 if absent
    std::vector<int> p(static_cast<size_t>(n), -1);
    int numnz = -1;
    CHECK(A_::zfdHost(H, n, S.nnz(), D0, P(S.v.data()), S.rp.data(), S.ci.data(), p.data(), &numnz) == CUSOLVER_STATUS_SUCCESS, "zfdHost");
    std::set<int> rows(p.begin(), p.end());
    bool diag = rows.size() == static_cast<size_t>(n);
    for (int j = 0; j < n; ++j) diag &= M[static_cast<size_t>(p[static_cast<size_t>(j)]) + static_cast<size_t>(j) * n] != T(0);
    CHECK(numnz == n && diag, "%s zfdHost: numnz %d, zero-free diagonal %d", tn<T>().c_str(), numnz, int(diag));
    // a zero row: structurally singular, numnz = n - 1, p still a permutation
    for (int c = 0; c < n; ++c) M[static_cast<size_t>(5) + static_cast<size_t>(c) * n] = T(0);
    M[5] = T(1);   // keep row 5 with one entry ...
    S = fromDense(n, n, M);
    for (int q = S.rp[5]; q < S.rp[6]; ++q) S.v[q] = T(0);   // ... stored as an explicit zero
    A_::zfdHost(H, n, S.nnz(), D0, P(S.v.data()), S.rp.data(), S.ci.data(), p.data(), &numnz);
    rows = std::set<int>(p.begin(), p.end());
    CHECK(numnz == n - 1 && rows.size() == static_cast<size_t>(n), "%s zfdHost structurally singular: numnz %d", tn<T>().c_str(), numnz);
    {   // the identity with one diagonal entry stored as an explicit zero: that entry does not count
        std::vector<T> I(static_cast<size_t>(n) * n, T(0));
        for (int i = 0; i < n; ++i) I[static_cast<size_t>(i) * (n + 1)] = T(1);
        Sp<T> E = fromDense(n, n, I);
        E.v[7] = T(0);
        A_::zfdHost(H, n, E.nnz(), D0, P(E.v.data()), E.rp.data(), E.ci.data(), p.data(), &numnz);
        CHECK(numnz == n - 1, "%s zfdHost: an explicit zero is not a nonzero (numnz %d)", tn<T>().c_str(), numnz);
    }
}

// ── batched QR ──────────────────────────────────────────────────────────────
template <class T> void testQrBatched() {
    using A_ = Api<T>;
    const double tol = tolOf<T>();
    for (int tall = 0; tall < 2; ++tall) {
        const int m = tall ? 30 : 20, n = 20, batch = 3;
        const Sp<T> A0 = randomSparse<T>(m, n, 0.12, 1.5);
        std::vector<T> vals, bs, xs(static_cast<size_t>(n) * batch);
        std::vector<Sp<T>> mats;
        for (int j = 0; j < batch; ++j) {
            Sp<T> Aj = A0;
            for (auto& v : Aj.v) v = v + T(0.1 * j) * rnd<T>();
            mats.push_back(Aj);
            vals.insert(vals.end(), Aj.v.begin(), Aj.v.end());
            const std::vector<T> b = rvec<T>(m);
            bs.insert(bs.end(), b.begin(), b.end());
        }
        csrqrInfo_t info = nullptr;
        CHECK(cusolverSpCreateCsrqrInfo(&info) == CUSOLVER_STATUS_SUCCESS, "CreateCsrqrInfo");
        size_t internal = 0, ws = 0;
        CHECK(A_::qrBufferInfoBatched(H, m, n, A0.nnz(), D1, P(vals.data()), A0.based(1).rp.data(), A0.based(1).ci.data(), batch, info, &internal, &ws) ==
                  CUSOLVER_STATUS_INVALID_VALUE,
              "BufferInfo before analysis");
        const Sp<T> A1 = A0.based(1);
        CHECK(cusolverSpXcsrqrAnalysisBatched(H, m, n, A0.nnz(), D1, A1.rp.data(), A1.ci.data(), info) == CUSOLVER_STATUS_SUCCESS, "AnalysisBatched");
        std::vector<char> buf(1);
        CHECK(A_::qrsvBatched(H, m, n, A0.nnz(), D1, P(vals.data()), A1.rp.data(), A1.ci.data(), P(bs.data()), P(xs.data()), batch, info, buf.data()) ==
                  CUSOLVER_STATUS_INVALID_VALUE,
              "svBatched before BufferInfo");
        CHECK(A_::qrBufferInfoBatched(H, m, n, A0.nnz(), D1, P(vals.data()), A1.rp.data(), A1.ci.data(), batch, info, &internal, &ws) ==
                      CUSOLVER_STATUS_SUCCESS &&
                  internal > 0 && ws > 0,
              "BufferInfoBatched");
        buf.resize(ws);
        CHECK(A_::qrsvBatched(H, m, n, A0.nnz(), D1, P(vals.data()), A1.rp.data(), A1.ci.data(), P(bs.data()), P(xs.data()), batch, info, buf.data()) ==
                  CUSOLVER_STATUS_SUCCESS,
              "svBatched");
        for (int j = 0; j < batch; ++j) {
            const std::vector<T> x(xs.begin() + j * n, xs.begin() + (j + 1) * n), b(bs.begin() + j * m, bs.begin() + (j + 1) * m);
            std::vector<T> r = mv(mats[static_cast<size_t>(j)], x);
            for (int i = 0; i < m; ++i) r[static_cast<size_t>(i)] = b[static_cast<size_t>(i)] - r[static_cast<size_t>(i)];
            std::vector<T> g(static_cast<size_t>(n), T(0));   // A^H r = 0
            const Sp<T>& Aj = mats[static_cast<size_t>(j)];
            for (int i = 0; i < m; ++i)
                for (int q = Aj.rp[i]; q < Aj.rp[i + 1]; ++q) g[static_cast<size_t>(Aj.ci[q])] += cj(Aj.v[q]) * r[static_cast<size_t>(i)];
            CHECK(nrm(g) / nrm(b) < tol * 10, "%s csrqrsvBatched %s matrix %d: %g", tn<T>().c_str(), tall ? "least squares" : "square", j,
                  nrm(g) / nrm(b));
        }
        {   // a different pattern with the same sizes is not the analyzed one
            Sp<T> A2 = A1;
            std::swap(A2.ci[0], A2.ci[1]);
            if (A2.rp[1] - A2.rp[0] < 2) A2.ci[0] = A2.ci[0] % n + 1;
            CHECK(A_::qrsvBatched(H, m, n, A0.nnz(), D1, P(vals.data()), A2.rp.data(), A2.ci.data(), P(bs.data()), P(xs.data()), batch, info,
                                  buf.data()) == CUSOLVER_STATUS_INVALID_VALUE,
                  "svBatched with another pattern");
        }
        CHECK(A_::qrsvBatched(H, m, n, A0.nnz(), D1, P(vals.data()), A1.rp.data(), A1.ci.data(), P(bs.data()), P(xs.data()), batch + 1, info,
                              buf.data()) == CUSOLVER_STATUS_INVALID_VALUE,
              "svBatched beyond the queried batch size");
        CHECK(cusolverSpDestroyCsrqrInfo(info) == CUSOLVER_STATUS_SUCCESS, "DestroyCsrqrInfo");
    }
}

// ── type-independent calls ──────────────────────────────────────────────────
// fill of the Cholesky factor of A(p, p) (symbolic, dense boolean elimination)
static long fillOf(int n, const std::vector<int>& rp, const std::vector<int>& ci, const std::vector<int>& p) {
    std::vector<int> inv(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) inv[static_cast<size_t>(p[static_cast<size_t>(i)])] = i;
    std::vector<std::vector<char>> S(static_cast<size_t>(n), std::vector<char>(static_cast<size_t>(n), 0));
    for (int r = 0; r < n; ++r)
        for (int q = rp[static_cast<size_t>(r)]; q < rp[static_cast<size_t>(r) + 1]; ++q) {
            const int a = inv[static_cast<size_t>(r)], b = inv[static_cast<size_t>(ci[static_cast<size_t>(q)])];
            S[static_cast<size_t>(a)][static_cast<size_t>(b)] = S[static_cast<size_t>(b)][static_cast<size_t>(a)] = 1;
        }
    long fill = 0;
    for (int k = 0; k < n; ++k) {
        std::vector<int> nb;
        for (int j = k + 1; j < n; ++j)
            if (S[static_cast<size_t>(k)][static_cast<size_t>(j)]) nb.push_back(j);
        fill += static_cast<long>(nb.size());
        for (int a : nb)
            for (int b : nb) S[static_cast<size_t>(a)][static_cast<size_t>(b)] = 1;
    }
    return fill;
}
static int bandwidthOf(int n, const std::vector<int>& rp, const std::vector<int>& ci, const std::vector<int>& p) {
    std::vector<int> inv(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) inv[static_cast<size_t>(p[static_cast<size_t>(i)])] = i;
    int bw = 0;
    for (int r = 0; r < n; ++r)
        for (int q = rp[static_cast<size_t>(r)]; q < rp[static_cast<size_t>(r) + 1]; ++q)
            bw = std::max(bw, std::abs(inv[static_cast<size_t>(r)] - inv[static_cast<size_t>(ci[static_cast<size_t>(q)])]));
    return bw;
}
// the envelope (profile) of A(p, p) + A(p, p)^T: the sum over rows of the distance to the first entry
static long envelopeOf(int n, const std::vector<int>& rp, const std::vector<int>& ci, const std::vector<int>& p) {
    std::vector<int> inv(static_cast<size_t>(n)), first(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) inv[static_cast<size_t>(p[static_cast<size_t>(i)])] = i;
    for (int i = 0; i < n; ++i) first[static_cast<size_t>(i)] = i;
    for (int r = 0; r < n; ++r)
        for (int q = rp[static_cast<size_t>(r)]; q < rp[static_cast<size_t>(r) + 1]; ++q) {
            const int a = inv[static_cast<size_t>(r)], b = inv[static_cast<size_t>(ci[static_cast<size_t>(q)])];
            first[static_cast<size_t>(std::max(a, b))] = std::min(first[static_cast<size_t>(std::max(a, b))], std::min(a, b));
        }
    long e = 0;
    for (int i = 0; i < n; ++i) e += i - first[static_cast<size_t>(i)];
    return e;
}
static bool isPerm(const std::vector<int>& p) {
    std::vector<int> s = p;
    std::sort(s.begin(), s.end());
    for (size_t i = 0; i < s.size(); ++i)
        if (s[i] != static_cast<int>(i)) return false;
    return true;
}

static void testOrderings() {
    // a 14 x 14 grid, its vertices scrambled, given as the lower triangle only (the orderings
    // work on A + A^T)
    const int g = 14, n = g * g;
    std::vector<int> scr(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) scr[static_cast<size_t>(i)] = i;
    std::shuffle(scr.begin(), scr.end(), rng);
    std::vector<std::set<int>> rows(static_cast<size_t>(n));
    for (int y = 0; y < g; ++y)
        for (int x = 0; x < g; ++x) {
            const int i = scr[static_cast<size_t>(y * g + x)];
            rows[static_cast<size_t>(i)].insert(i);
            auto link = [&](int j) { rows[static_cast<size_t>(std::max(i, j))].insert(std::min(i, j)); };
            if (x + 1 < g) link(scr[static_cast<size_t>(y * g + x + 1)]);
            if (y + 1 < g) link(scr[static_cast<size_t>((y + 1) * g + x)]);
        }
    std::vector<int> rp{0}, ci;
    for (auto& r : rows) {
        ci.insert(ci.end(), r.begin(), r.end());
        rp.push_back(static_cast<int>(ci.size()));
    }
    const int nnz = static_cast<int>(ci.size());
    std::vector<int> natural(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) natural[static_cast<size_t>(i)] = i;
    std::vector<int> gridOrder(static_cast<size_t>(n));   // the grid's own row-by-row numbering
    for (int i = 0; i < n; ++i) gridOrder[static_cast<size_t>(i)] = scr[static_cast<size_t>(i)];
    const long fillNat = fillOf(n, rp, ci, natural), fillGrid = fillOf(n, rp, ci, gridOrder);
    std::vector<int> p(static_cast<size_t>(n));
    CHECK(cusolverSpXcsrsymrcmHost(H, n, nnz, D0, rp.data(), ci.data(), p.data()) == CUSOLVER_STATUS_SUCCESS && isPerm(p), "symrcm");
    const int bwScr = bandwidthOf(n, rp, ci, natural), bwRcm = bandwidthOf(n, rp, ci, p);
    CHECK(bwRcm <= g + 1 && bwRcm < bwScr, "symrcm bandwidth %d (scrambled %d, grid %d)", bwRcm, bwScr, g);
    {   // reversing Cuthill-McKee is what lowers the envelope (Liu and Sherman): a random graph of 120
        const Sp<double> Rg = randomSparse<double>(120, 120, 0.02, 1);
        std::vector<int> pr(120);
        cusolverSpXcsrsymrcmHost(H, 120, Rg.nnz(), D0, Rg.rp.data(), Rg.ci.data(), pr.data());
        const std::vector<int> cm(pr.rbegin(), pr.rend());
        CHECK(envelopeOf(120, Rg.rp, Rg.ci, pr) < envelopeOf(120, Rg.rp, Rg.ci, cm), "symrcm envelope %ld vs Cuthill-McKee %ld",
              envelopeOf(120, Rg.rp, Rg.ci, pr), envelopeOf(120, Rg.rp, Rg.ci, cm));
    }
    CHECK(cusolverSpXcsrsymmdqHost(H, n, nnz, D0, rp.data(), ci.data(), p.data()) == CUSOLVER_STATUS_SUCCESS && isPerm(p), "symmdq");
    const long fMdq = fillOf(n, rp, ci, p);
    CHECK(cusolverSpXcsrsymamdHost(H, n, nnz, D0, rp.data(), ci.data(), p.data()) == CUSOLVER_STATUS_SUCCESS && isPerm(p), "symamd");
    const long fAmd = fillOf(n, rp, ci, p);
    CHECK(cusolverSpXcsrmetisndHost(H, n, nnz, D0, rp.data(), ci.data(), nullptr, p.data()) == CUSOLVER_STATUS_SUCCESS && isPerm(p), "metisnd");
    const long fNd = fillOf(n, rp, ci, p);
    CHECK(fMdq * 10 < fillGrid * 6 && fAmd * 10 < fillGrid * 6 && fNd * 10 < fillGrid * 7 && fMdq < fillNat / 2,
          "fill: mdq %ld, amd %ld, nd %ld; banded grid %ld, scrambled %ld", fMdq, fAmd, fNd, fillGrid, fillNat);
    // base 1 gives the same (0-based) permutation
    std::vector<int> rp1 = rp, ci1 = ci, p1(static_cast<size_t>(n));
    for (int& x : rp1) ++x;
    for (int& x : ci1) ++x;
    cusolverSpXcsrsymamdHost(H, n, nnz, D0, rp.data(), ci.data(), p.data());
    cusolverSpXcsrsymamdHost(H, n, nnz, D1, rp1.data(), ci1.data(), p1.data());
    CHECK(p == p1, "symamd base 1");
    CHECK(cusolverSpXcsrsymrcmHost(H, n, nnz, DSYM, rp.data(), ci.data(), p.data()) == CUSOLVER_STATUS_MATRIX_TYPE_NOT_SUPPORTED, "symrcm type");
    CHECK(cusolverSpXcsrsymrcmHost(H, 0, nnz, D0, rp.data(), ci.data(), p.data()) == CUSOLVER_STATUS_INVALID_VALUE, "symrcm n = 0");
    // a disconnected graph: two blocks
    std::vector<int> rp2{0}, ci2;
    for (int i = 0; i < 10; ++i) {
        ci2.push_back(i);
        if (i != 4 && i != 9) ci2.push_back(i + 1);
        rp2.push_back(static_cast<int>(ci2.size()));
    }
    std::vector<int> p2(10);
    for (auto f : {cusolverSpXcsrsymrcmHost, cusolverSpXcsrsymmdqHost, cusolverSpXcsrsymamdHost}) {
        f(H, 10, static_cast<int>(ci2.size()), D0, rp2.data(), ci2.data(), p2.data());
        CHECK(isPerm(p2), "ordering of a disconnected graph");
    }
    cusolverSpXcsrmetisndHost(H, 10, static_cast<int>(ci2.size()), D0, rp2.data(), ci2.data(), nullptr, p2.data());
    CHECK(isPerm(p2), "metisnd of a disconnected graph");
}

static void testPermAndSym() {
    // the documentation's example: p = (0, 2, 1), q = (2, 1, 0) on [1 2 3; 4 5 6; 7 8 9]
    for (int base = 0; base < 2; ++base) {
        std::vector<int> rp{0, 3, 6, 9}, ci{0, 1, 2, 0, 1, 2, 0, 1, 2}, map(9);
        for (int& x : rp) x += base;
        for (int& x : ci) x += base;
        const double val[9] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
        for (int k = 0; k < 9; ++k) map[static_cast<size_t>(k)] = k;
        const int p[3] = {0, 2, 1}, q[3] = {2, 1, 0};
        size_t bytes = 0;
        const cusparseMatDescr_t d = base ? D1 : D0;
        CHECK(cusolverSpXcsrperm_bufferSizeHost(H, 3, 3, 9, d, rp.data(), ci.data(), p, q, &bytes) == CUSOLVER_STATUS_SUCCESS && bytes > 0,
              "csrperm_bufferSizeHost");
        std::vector<char> raw(bytes + 256);
        void* buf = raw.data() + (128 - reinterpret_cast<uintptr_t>(raw.data()) % 128) % 128;
        CHECK(cusolverSpXcsrpermHost(H, 3, 3, 9, d, rp.data(), ci.data(), p, q, map.data(), static_cast<char*>(buf) + 8) ==
                  CUSOLVER_STATUS_INVALID_VALUE,
              "csrperm: a buffer not 128-byte aligned");
        CHECK(cusolverSpXcsrpermHost(H, 3, 3, 9, d, rp.data(), ci.data(), p, q, map.data(), buf) == CUSOLVER_STATUS_SUCCESS, "csrpermHost");
        std::vector<double> B;
        for (int k = 0; k < 9; ++k) B.push_back(val[map[static_cast<size_t>(k)]]);
        const std::vector<double> want{3, 2, 1, 9, 8, 7, 6, 5, 4};
        bool pat = rp[0] == base && rp[3] == 9 + base;
        for (int k = 0; k < 9; ++k) pat &= ci[static_cast<size_t>(k)] == k % 3 + base;
        CHECK(B == want && pat, "csrpermHost base %d: the documented example", base);
        const int bad[3] = {0, 0, 1};
        CHECK(cusolverSpXcsrpermHost(H, 3, 3, 9, d, rp.data(), ci.data(), bad, q, map.data(), buf) == CUSOLVER_STATUS_INVALID_VALUE,
              "csrperm: p not a permutation");
    }
    {   // a rectangular permutation keeps rows sorted
        std::vector<int> rp{0, 2, 3}, ci{0, 3, 1}, map{0, 1, 2};
        const int p[2] = {1, 0}, q[4] = {3, 2, 1, 0};
        std::vector<char> raw(1024);
        void* buf = raw.data() + (128 - reinterpret_cast<uintptr_t>(raw.data()) % 128) % 128;
        cusolverSpXcsrpermHost(H, 2, 4, 3, D0, rp.data(), ci.data(), p, q, map.data(), buf);
        CHECK(rp == std::vector<int>({0, 1, 3}) && ci == std::vector<int>({2, 0, 3}) && map == std::vector<int>({2, 1, 0}), "csrperm 2 x 4");
    }
    // csrissym with separate start and end pointers (a gap between rows)
    {
        std::vector<int> start{0, 3, 7}, end{2, 6, 9}, ci{0, 1, -9, 0, 1, 2, -9, 1, 2};
        int s = -1;
        CHECK(cusolverSpXcsrissymHost(H, 3, 9, D0, start.data(), end.data(), ci.data(), &s) == CUSOLVER_STATUS_SUCCESS && s == 1, "csrissymHost symmetric");
        ci[5] = 0;   // row 1: (1,0) (1,1) (1,0) -> (1,2) gone, (2,1) unmatched
        cusolverSpXcsrissymHost(H, 3, 9, D0, start.data(), end.data(), ci.data(), &s);
        CHECK(s == 0, "csrissymHost unsymmetric");
        std::vector<int> s1{1, 4, 8}, e1{3, 7, 10}, c1{1, 2, -9, 1, 2, 3, -9, 2, 3};
        cusolverSpXcsrissymHost(H, 3, 9, D1, s1.data(), e1.data(), c1.data(), &s);
        CHECK(s == 1, "csrissymHost base 1");
    }
}

static void testHandle() {
    cudaStream_t s = reinterpret_cast<cudaStream_t>(0x77), got = nullptr;
    CHECK(cusolverSpSetStream(H, s) == CUSOLVER_STATUS_SUCCESS && cusolverSpGetStream(H, &got) == CUSOLVER_STATUS_SUCCESS && got == s, "stream");
    cusolverSpSetStream(H, nullptr);
    CHECK(cusolverSpSetStream(nullptr, s) == CUSOLVER_STATUS_NOT_INITIALIZED && cusolverSpDestroy(nullptr) == CUSOLVER_STATUS_NOT_INITIALIZED,
          "NULL handle");
    CHECK(cusolverSpCreate(nullptr) == CUSOLVER_STATUS_INVALID_VALUE, "Create(NULL)");
}

template <class T> void all() {
    testLsv<T>();
    testChol<T>();
    testLsq<T>();
    testEig<T>();
    testZfd<T>();
    testQrBatched<T>();
}

int main() {
    CHECK(cusolverSpCreate(&H) == CUSOLVER_STATUS_SUCCESS, "create");
    cusparseCreateMatDescr(&D0);
    cusparseCreateMatDescr(&D1);
    cusparseSetMatIndexBase(D1, CUSPARSE_INDEX_BASE_ONE);
    cusparseCreateMatDescr(&DSYM);
    cusparseSetMatType(DSYM, CUSPARSE_MATRIX_TYPE_SYMMETRIC);
    all<float>();
    all<double>();
    all<std::complex<float>>();
    all<std::complex<double>>();
    testOrderings();
    testPermAndSym();
    testHandle();
    cusparseDestroyMatDescr(D0);
    cusparseDestroyMatDescr(D1);
    cusparseDestroyMatDescr(DSYM);
    cusolverSpDestroy(H);
    std::printf("cuSolverSP reference: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
