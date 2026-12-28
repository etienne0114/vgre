// cuSolverDN against the definitions of its routines (column-major, NVIDIA's argument values):
// every factorization is multiplied back, every solve is checked by its residual, every
// eigen / singular decomposition by A V = V W (A = U S V^H) and orthonormality, the info / status
// rules on bad arguments, the 64-bit X API, the mixed-precision IRS solvers and the handle,
// params, Jacobi-info, IRS-params / infos and logger calls.
#undef NDEBUG
#include "vgre/api/cusolver_shim.h"
#ifdef _WIN32
#include <process.h>
#define TEST_PID _getpid
#else
#include <unistd.h>
#define TEST_PID getpid
#endif

#include <algorithm>
#include <cmath>
#include <complex>
#include <functional>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <type_traits>
#include <vector>

static int g_fail = 0, g_checks = 0;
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

using idx = long long;
template <class T> struct Re { using type = T; };
template <class T> struct Re<std::complex<T>> { using type = T; };
template <class T> using R_ = typename Re<T>::type;
template <class T> constexpr bool kCx = !std::is_same<T, R_<T>>::value;
template <class T> T cj(T x) {
    if constexpr (kCx<T>) return std::conj(x);
    else return x;
}
template <class T> double tolOf() { return std::is_same<R_<T>, float>::value ? 2e-3 : 1e-9; }

std::mt19937 g_rng(12345);
template <class T> T rnd() {
    std::uniform_real_distribution<double> u(-1, 1);
    if constexpr (kCx<T>) return T(R_<T>(u(g_rng)), R_<T>(u(g_rng)));
    else return T(u(g_rng));
}
template <class T> using Mat = std::vector<T>;
template <class T> Mat<T> randm(idx m, idx n) {
    Mat<T> a(static_cast<size_t>(m * n));
    for (auto& x : a) x = rnd<T>();
    return a;
}
template <class T> Mat<T> eye(idx n) {
    Mat<T> I(static_cast<size_t>(n * n), T(0));
    for (idx i = 0; i < n; ++i) I[i + i * n] = T(1);
    return I;
}
// C = op(A) op(B), A m x k after op, column-major with leading dimensions
template <class T> Mat<T> mul(idx m, idx k, idx n, const T* A, idx lda, bool ha, const T* B, idx ldb, bool hb) {
    Mat<T> C(static_cast<size_t>(m * n), T(0));
    for (idx j = 0; j < n; ++j)
        for (idx i = 0; i < m; ++i) {
            T s = 0;
            for (idx l = 0; l < k; ++l) s += (ha ? cj(A[l + i * lda]) : A[i + l * lda]) * (hb ? cj(B[j + l * ldb]) : B[l + j * ldb]);
            C[i + j * m] = s;
        }
    return C;
}
template <class T> Mat<T> mul(idx m, idx k, idx n, const Mat<T>& A, const Mat<T>& B, bool ha = false, bool hb = false) {
    return mul(m, k, n, A.data(), ha ? k : m, ha, B.data(), hb ? n : k, hb);
}
template <class T> double diff(const Mat<T>& a, const Mat<T>& b) {
    double s = 0;
    for (size_t i = 0; i < a.size(); ++i) s = std::max(s, static_cast<double>(std::abs(a[i] - b[i])));
    return s;
}
template <class T> Mat<T> herm(idx n) {
    Mat<T> a = randm<T>(n, n), h(static_cast<size_t>(n * n));
    for (idx j = 0; j < n; ++j)
        for (idx i = 0; i < n; ++i) h[i + j * n] = (a[i + j * n] + cj(a[j + i * n])) / T(2);
    for (idx i = 0; i < n; ++i) h[i + i * n] = T(std::real(h[i + i * n]));
    return h;
}
template <class T> Mat<T> hpd(idx n) {
    Mat<T> a = randm<T>(n, n), r = mul(n, n, n, a, a, false, true);
    for (idx i = 0; i < n; ++i) r[i + i * n] += T(static_cast<double>(n));
    return r;
}
template <class T> Mat<T> full(bool lower, idx n, const Mat<T>& a) {   // Hermitian from a triangle
    Mat<T> f(static_cast<size_t>(n * n));
    for (idx j = 0; j < n; ++j)
        for (idx i = 0; i < n; ++i) f[i + j * n] = (lower ? i >= j : i <= j) ? a[i + j * n] : cj(a[j + i * n]);
    return f;
}
template <class T> Mat<T> tri(bool lower, idx n, const Mat<T>& a, bool unitDiag = false) {
    Mat<T> t(static_cast<size_t>(n * n), T(0));
    for (idx j = 0; j < n; ++j)
        for (idx i = 0; i < n; ++i)
            if (lower ? i >= j : i <= j) t[i + j * n] = (unitDiag && i == j) ? T(1) : a[i + j * n];
    return t;
}
template <class T> Mat<T> diagm(idx m, idx n, const std::vector<R_<T>>& d) {
    Mat<T> D(static_cast<size_t>(m * n), T(0));
    for (size_t i = 0; i < d.size(); ++i) D[i + i * m] = T(d[i]);
    return D;
}
template <class T> T* cu(T* p) { return p; }

// ── the C API by type ────────────────────────────────────────────────────────
template <class T> struct Api;
#define CX(T) std::conditional_t<std::is_same<T, std::complex<float>>::value, cuComplex, \
                                 std::conditional_t<std::is_same<T, std::complex<double>>::value, cuDoubleComplex, T>>
#define DN_API(T, L, SY, OR)                                                       \
    template <> struct Api<T> {                                                    \
        using C = CX(T);                                                           \
        static constexpr cudaDataType type = cudaDataType(DT);                     \
        static constexpr auto potrf_bufferSize = cusolverDn##L##potrf_bufferSize;  \
        static constexpr auto potrf = cusolverDn##L##potrf;                        \
        static constexpr auto potrs = cusolverDn##L##potrs;                        \
        static constexpr auto potri = cusolverDn##L##potri;                        \
        static constexpr auto lauum = cusolverDn##L##lauum;                        \
        static constexpr auto potrfBatched = cusolverDn##L##potrfBatched;          \
        static constexpr auto potrsBatched = cusolverDn##L##potrsBatched;          \
        static constexpr auto getrf_bufferSize = cusolverDn##L##getrf_bufferSize;  \
        static constexpr auto getrf = cusolverDn##L##getrf;                        \
        static constexpr auto getrs = cusolverDn##L##getrs;                        \
        static constexpr auto laswp = cusolverDn##L##laswp;                        \
        static constexpr auto geqrf = cusolverDn##L##geqrf;                        \
        static constexpr auto orgqr = cusolverDn##L##OR##gqr;                      \
        static constexpr auto ormqr = cusolverDn##L##OR##mqr;                      \
        static constexpr auto gebrd = cusolverDn##L##gebrd;                        \
        static constexpr auto orgbr = cusolverDn##L##OR##gbr;                      \
        static constexpr auto sytrd = cusolverDn##L##SY##trd;                      \
        static constexpr auto orgtr = cusolverDn##L##OR##gtr;                      \
        static constexpr auto ormtr = cusolverDn##L##OR##mtr;                      \
        static constexpr auto sytrf = cusolverDn##L##sytrf;                        \
        static constexpr auto sytri = cusolverDn##L##sytri;                        \
        static constexpr auto syevd = cusolverDn##L##SY##evd;                      \
        static constexpr auto syevd_bufferSize = cusolverDn##L##SY##evd_bufferSize;\
        static constexpr auto syevdx = cusolverDn##L##SY##evdx;                    \
        static constexpr auto sygvd = cusolverDn##L##SY##gvd;                      \
        static constexpr auto sygvdx = cusolverDn##L##SY##gvdx;                    \
        static constexpr auto syevj = cusolverDn##L##SY##evj;                      \
        static constexpr auto syevjBatched = cusolverDn##L##SY##evjBatched;        \
        static constexpr auto sygvj = cusolverDn##L##SY##gvj;                      \
        static constexpr auto gesvd = cusolverDn##L##gesvd;                        \
        static constexpr auto gesvdj = cusolverDn##L##gesvdj;                      \
        static constexpr auto gesvdjBatched = cusolverDn##L##gesvdjBatched;        \
        static constexpr auto gesvda = cusolverDn##L##gesvdaStridedBatched;        \
        static constexpr auto potri_bs = cusolverDn##L##potri_bufferSize;       \
        static constexpr auto lauum_bs = cusolverDn##L##lauum_bufferSize;       \
        static constexpr auto geqrf_bs = cusolverDn##L##geqrf_bufferSize;       \
        static constexpr auto orgqr_bs = cusolverDn##L##OR##gqr_bufferSize;     \
        static constexpr auto ormqr_bs = cusolverDn##L##OR##mqr_bufferSize;     \
        static constexpr auto sytrf_bs = cusolverDn##L##sytrf_bufferSize;       \
        static constexpr auto sytri_bs = cusolverDn##L##sytri_bufferSize;       \
        static constexpr auto gebrd_bs = cusolverDn##L##gebrd_bufferSize;       \
        static constexpr auto orgbr_bs = cusolverDn##L##OR##gbr_bufferSize;     \
        static constexpr auto sytrd_bs = cusolverDn##L##SY##trd_bufferSize;     \
        static constexpr auto orgtr_bs = cusolverDn##L##OR##gtr_bufferSize;     \
        static constexpr auto ormtr_bs = cusolverDn##L##OR##mtr_bufferSize;     \
        static constexpr auto gesvd_bs = cusolverDn##L##gesvd_bufferSize;       \
        static constexpr auto syevdx_bs = cusolverDn##L##SY##evdx_bufferSize;   \
        static constexpr auto sygvd_bs = cusolverDn##L##SY##gvd_bufferSize;     \
        static constexpr auto sygvdx_bs = cusolverDn##L##SY##gvdx_bufferSize;   \
        static constexpr auto syevj_bs = cusolverDn##L##SY##evj_bufferSize;     \
        static constexpr auto syevjBatched_bs = cusolverDn##L##SY##evjBatched_bufferSize;\
        static constexpr auto sygvj_bs = cusolverDn##L##SY##gvj_bufferSize;     \
        static constexpr auto gesvdj_bs = cusolverDn##L##gesvdj_bufferSize;     \
        static constexpr auto gesvdjBatched_bs = cusolverDn##L##gesvdjBatched_bufferSize;\
        static constexpr auto gesvda_bs = cusolverDn##L##gesvdaStridedBatched_bufferSize;\
    }
#define DT CUDA_R_32F
DN_API(float, S, sy, or);
#undef DT
#define DT CUDA_R_64F
DN_API(double, D, sy, or);
#undef DT
#define DT CUDA_C_32F
DN_API(std::complex<float>, C, he, un);
#undef DT
#define DT CUDA_C_64F
DN_API(std::complex<double>, Z, he, un);
#undef DT
template <class T> auto P(T* p) { return reinterpret_cast<typename Api<std::remove_const_t<T>>::C*>(p); }
template <class T> auto P(const T* p) { return reinterpret_cast<const typename Api<T>::C*>(p); }
template <class T> auto PP(T** p) { return reinterpret_cast<typename Api<T>::C**>(p); }
template <class T> std::string tn() {
    return std::is_same<T, float>::value ? "S" : std::is_same<T, double>::value ? "D" : std::is_same<T, std::complex<float>>::value ? "C" : "Z";
}

cusolverDnHandle_t H;

// ── Cholesky, LU, QR ─────────────────────────────────────────────────────────
template <class T> void testCholesky() {
    using A = Api<T>;
    const double tol = tolOf<T>();
    const idx n = 7;
    int lw = 0, info = -7;
    for (cublasFillMode_t uplo : {CUBLAS_FILL_MODE_LOWER, CUBLAS_FILL_MODE_UPPER}) {
        const bool lo = uplo == CUBLAS_FILL_MODE_LOWER;
        Mat<T> M = hpd<T>(n), F = M;
        CHECK(A::potrf_bufferSize(H, uplo, n, P(F.data()), n, &lw) == CUSOLVER_STATUS_SUCCESS && lw > 0, "%s potrf_bufferSize", tn<T>().c_str());
        Mat<T> work(static_cast<size_t>(lw));
        CHECK(A::potrf(H, uplo, n, P(F.data()), n, P(work.data()), lw, &info) == CUSOLVER_STATUS_SUCCESS && info == 0, "%s potrf", tn<T>().c_str());
        const Mat<T> K = tri(lo, n, F);
        CHECK(diff(lo ? mul(n, n, n, K, K, false, true) : mul(n, n, n, K, K, true, false), M) < tol * 10, "%s potrf %s: factor product",
              tn<T>().c_str(), lo ? "L L^H" : "U^H U");
        // the other triangle is not referenced: it is left as it was
        bool kept = true;
        for (idx j = 0; j < n; ++j)
            for (idx i = 0; i < n; ++i)
                if ((lo ? i < j : i > j) && F[i + j * n] != M[i + j * n]) kept = false;
        CHECK(kept, "%s potrf leaves the other triangle", tn<T>().c_str());
        Mat<T> B = randm<T>(n, 3), X = B;
        CHECK(A::potrs(H, uplo, n, 3, P(F.data()), n, P(X.data()), n, &info) == CUSOLVER_STATUS_SUCCESS && info == 0, "potrs");
        CHECK(diff(mul(n, n, 3, M, X), B) < tol * 10, "%s potrs: A X = B", tn<T>().c_str());
        Mat<T> Inv = F;
        CHECK(A::potri(H, uplo, n, P(Inv.data()), n, P(work.data()), lw, &info) == CUSOLVER_STATUS_SUCCESS && info == 0, "potri");
        CHECK(diff(mul(n, n, n, M, full(lo, n, Inv)), eye<T>(n)) < tol * 10, "%s potri: A A^-1 = I", tn<T>().c_str());
        // lauum: U U^H (upper) or L^H L (lower) of the triangle
        Mat<T> Lm = randm<T>(n, n), Lu = Lm;
        CHECK(A::lauum(H, uplo, n, P(Lu.data()), n, P(work.data()), lw, &info) == CUSOLVER_STATUS_SUCCESS && info == 0, "lauum");
        const Mat<T> Tm = tri(lo, n, Lm);
        const Mat<T> want = lo ? mul(n, n, n, Tm, Tm, true, false) : mul(n, n, n, Tm, Tm, false, true);
        CHECK(diff(full(lo, n, Lu), want) < tol, "%s lauum", tn<T>().c_str());
        // not positive definite: info = the order of the failed leading minor
        Mat<T> N = M;
        N[3 + 3 * n] = T(-100);
        A::potrf(H, uplo, n, P(N.data()), n, P(work.data()), lw, &info);
        CHECK(info == 4, "%s potrf not positive definite: info %d", tn<T>().c_str(), info);
    }
    // batched: info per matrix; potrsBatched (nrhs 1)
    const int batch = 3;
    std::vector<Mat<T>> Ms, Fs, Bs, Xs;
    std::vector<T*> fa, xa;
    for (int b = 0; b < batch; ++b) {
        Ms.push_back(hpd<T>(n));
        Fs.push_back(Ms.back());
        Bs.push_back(randm<T>(n, 1));
        Xs.push_back(Bs.back());
    }
    Fs[1][0] = T(-1);
    for (int b = 0; b < batch; ++b) {
        fa.push_back(Fs[b].data());
        xa.push_back(Xs[b].data());
    }
    std::vector<int> infos(batch, -9);
    CHECK(A::potrfBatched(H, CUBLAS_FILL_MODE_LOWER, n, PP(fa.data()), n, infos.data(), batch) == CUSOLVER_STATUS_SUCCESS, "potrfBatched");
    CHECK(infos[0] == 0 && infos[1] == 1 && infos[2] == 0, "%s potrfBatched infos %d %d %d", tn<T>().c_str(), infos[0], infos[1], infos[2]);
    std::vector<T*> fa2 = {fa[0], fa[2]}, xa2 = {xa[0], xa[2]};
    CHECK(A::potrsBatched(H, CUBLAS_FILL_MODE_LOWER, n, 1, PP(fa2.data()), n, PP(xa2.data()), n, &info, 2) == CUSOLVER_STATUS_SUCCESS, "potrsB");
    CHECK(diff(mul(n, n, 1, Ms[0], Xs[0]), Bs[0]) < tol * 10 && diff(mul(n, n, 1, Ms[2], Xs[2]), Bs[2]) < tol * 10, "%s potrsBatched",
          tn<T>().c_str());
    CHECK(A::potrsBatched(H, CUBLAS_FILL_MODE_LOWER, n, 2, PP(fa2.data()), n, PP(xa2.data()), n, &info, 2) == CUSOLVER_STATUS_INVALID_VALUE &&
              info == -3,
          "potrsBatched nrhs != 1");
    // argument checks: bad uplo / n / lda -> INVALID_VALUE, info = -i; NULL handle
    Mat<T> F = hpd<T>(n);
    CHECK(A::potrf(H, cublasFillMode_t(7), n, P(F.data()), n, nullptr, 0, &info) == CUSOLVER_STATUS_INVALID_VALUE && info == -1, "uplo");
    CHECK(A::potrf(H, CUBLAS_FILL_MODE_LOWER, -1, P(F.data()), n, nullptr, 0, &info) == CUSOLVER_STATUS_INVALID_VALUE && info == -2, "n");
    CHECK(A::potrf(H, CUBLAS_FILL_MODE_LOWER, n, P(F.data()), n - 1, nullptr, 0, &info) == CUSOLVER_STATUS_INVALID_VALUE && info == -4, "lda");
    CHECK(A::potrf(nullptr, CUBLAS_FILL_MODE_LOWER, n, P(F.data()), n, nullptr, 0, &info) == CUSOLVER_STATUS_NOT_INITIALIZED, "handle");
    // n = 0 succeeds
    CHECK(A::potrf(H, CUBLAS_FILL_MODE_LOWER, 0, P(F.data()), 1, nullptr, 0, &info) == CUSOLVER_STATUS_SUCCESS && info == 0, "n = 0");
}

template <class T> void testLU() {
    using A = Api<T>;
    const double tol = tolOf<T>();
    const idx m = 9, n = 6;
    int lw = 0, info = -1;
    Mat<T> M = randm<T>(m, n), F = M;
    std::vector<int> ipiv(static_cast<size_t>(n));
    A::getrf_bufferSize(H, m, n, P(F.data()), m, &lw);
    Mat<T> work(static_cast<size_t>(std::max(lw, 1)));
    CHECK(A::getrf(H, m, n, P(F.data()), m, P(work.data()), ipiv.data(), &info) == CUSOLVER_STATUS_SUCCESS && info == 0, "getrf");
    // P A = L U: apply the interchanges to A in order
    Mat<T> PA = M;
    for (idx k = 0; k < n; ++k)
        for (idx j = 0; j < n; ++j) std::swap(PA[k + j * m], PA[(ipiv[k] - 1) + j * m]);
    Mat<T> L(static_cast<size_t>(m * n), T(0)), U(static_cast<size_t>(n * n), T(0));
    for (idx j = 0; j < n; ++j)
        for (idx i = 0; i < m; ++i) {
            if (i > j) L[i + j * m] = F[i + j * m];
            if (i == j) L[i + j * m] = T(1);
            if (i <= j) U[i + j * n] = F[i + j * m];
        }
    CHECK(diff(mul(m, n, n, L, U), PA) < tol, "%s getrf: P A = L U", tn<T>().c_str());
    bool piv1 = true;   // 1-based partial pivoting on |Re| + |Im| (izamax): |L| <= 1, or sqrt(2) for complex
    for (idx k = 0; k < n; ++k) piv1 &= ipiv[k] >= k + 1 && ipiv[k] <= m;
    for (auto& x : L) piv1 &= std::abs(x) <= (kCx<T> ? std::sqrt(2.0) : 1.0) + 1e-6;
    CHECK(piv1, "%s getrf pivots", tn<T>().c_str());
    // getrs for N, T, C
    const idx s = 7;
    Mat<T> Q = randm<T>(s, s), G = Q;
    std::vector<int> pq(static_cast<size_t>(s));
    A::getrf(H, s, s, P(G.data()), s, P(work.data()), pq.data(), &info);
    for (cublasOperation_t op : {CUBLAS_OP_N, CUBLAS_OP_T, CUBLAS_OP_C}) {
        Mat<T> B = randm<T>(s, 2), X = B;
        CHECK(A::getrs(H, op, s, 2, P(G.data()), s, pq.data(), P(X.data()), s, &info) == CUSOLVER_STATUS_SUCCESS && info == 0, "getrs");
        const Mat<T> AX = mul(s, s, 2, Q.data(), s, op != CUBLAS_OP_N, X.data(), s, false);
        Mat<T> AXt = AX;
        if (op == CUBLAS_OP_T && kCx<T>) AXt = mul(s, s, 2, [&] { Mat<T> t(Q.size()); for (idx j = 0; j < s; ++j) for (idx i = 0; i < s; ++i) t[i + j * s] = Q[j + i * s]; return t; }(), X);
        CHECK(diff(AXt, B) < tol * 50, "%s getrs op %d", tn<T>().c_str(), int(op));
    }
    // no pivoting (devIpiv NULL) on a diagonally dominant matrix
    Mat<T> D = hpd<T>(s), Dn = D;
    CHECK(A::getrf(H, s, s, P(Dn.data()), s, P(work.data()), nullptr, &info) == CUSOLVER_STATUS_SUCCESS && info == 0, "getrf nopiv");
    Mat<T> Ln(static_cast<size_t>(s * s), T(0)), Un = tri(false, s, Dn);
    for (idx j = 0; j < s; ++j)
        for (idx i = j; i < s; ++i) Ln[i + j * s] = i == j ? T(1) : Dn[i + j * s];
    CHECK(diff(mul(s, s, s, Ln, Un), D) < tol * 10, "%s getrf without pivoting: A = L U", tn<T>().c_str());
    // singular: info = the first zero pivot (1-based)
    Mat<T> Z = randm<T>(s, s);
    for (idx i = 0; i < s; ++i) Z[i + 2 * s] = T(0);   // an exactly zero column: U(3,3) = 0
    A::getrf(H, s, s, P(Z.data()), s, P(work.data()), pq.data(), &info);
    CHECK(info == 3, "%s getrf singular: info %d", tn<T>().c_str(), info);
    // laswp: rows k1..k2 interchanged with ipiv, forward and backward
    Mat<T> W = randm<T>(s, 3), W0 = W;
    std::vector<int> sw = {3, 1, 7, 4};
    A::laswp(H, 3, P(W.data()), s, 1, 4, sw.data(), 1);
    Mat<T> Wr = W0;
    for (int k = 0; k < 4; ++k)
        for (idx j = 0; j < 3; ++j) std::swap(Wr[k + j * s], Wr[(sw[k] - 1) + j * s]);
    CHECK(diff(W, Wr) == 0, "%s laswp", tn<T>().c_str());
    A::laswp(H, 3, P(W.data()), s, 1, 4, sw.data(), -1);
    CHECK(diff(W, W0) == 0, "%s laswp incx -1 undoes it", tn<T>().c_str());
    CHECK(A::getrs(H, cublasOperation_t(5), s, 1, P(G.data()), s, pq.data(), P(W.data()), s, &info) == CUSOLVER_STATUS_INVALID_VALUE &&
              info == -1,
          "getrs bad op");
}

template <class T> void testQR() {
    using A = Api<T>;
    const double tol = tolOf<T>();
    const idx m = 9, n = 5;
    int info = -1;
    Mat<T> M = randm<T>(m, n), F = M, tau(static_cast<size_t>(n)), work(64);
    CHECK(A::geqrf(H, m, n, P(F.data()), m, P(tau.data()), P(work.data()), 64, &info) == CUSOLVER_STATUS_SUCCESS && info == 0, "geqrf");
    Mat<T> Q(static_cast<size_t>(m * n));
    std::copy(F.begin(), F.end(), Q.begin());
    CHECK(A::orgqr(H, m, n, n, P(Q.data()), m, P(tau.data()), P(work.data()), 64, &info) == CUSOLVER_STATUS_SUCCESS, "orgqr");
    Mat<T> R(static_cast<size_t>(n * n), T(0));
    for (idx j = 0; j < n; ++j)
        for (idx i = 0; i <= j; ++i) R[i + j * n] = F[i + j * m];
    CHECK(diff(mul(m, n, n, Q, R), M) < tol, "%s geqrf + orgqr: A = Q R", tn<T>().c_str());
    CHECK(diff(mul(n, m, n, Q, Q, true, false), eye<T>(n)) < tol, "%s orgqr: Q^H Q = I", tn<T>().c_str());
    // the full Q (m x m) for ormqr
    Mat<T> Qf(static_cast<size_t>(m * m), T(0));
    for (idx j = 0; j < n; ++j)
        for (idx i = 0; i < m; ++i) Qf[i + j * m] = F[i + j * m];
    A::orgqr(H, m, m, n, P(Qf.data()), m, P(tau.data()), P(work.data()), 64, &info);
    const cublasOperation_t H_ = kCx<T> ? CUBLAS_OP_C : CUBLAS_OP_T;
    for (cublasSideMode_t side : {CUBLAS_SIDE_LEFT, CUBLAS_SIDE_RIGHT})
        for (cublasOperation_t op : {CUBLAS_OP_N, H_}) {
            const bool left = side == CUBLAS_SIDE_LEFT;
            const idx cm = left ? m : 4, cn = left ? 4 : m;
            Mat<T> C = randm<T>(cm, cn), C2 = C;
            CHECK(A::ormqr(H, side, op, cm, cn, n, P(F.data()), m, P(tau.data()), P(C2.data()), cm, P(work.data()), 64, &info) ==
                          CUSOLVER_STATUS_SUCCESS &&
                      info == 0,
                  "ormqr");
            const Mat<T> ref = left ? mul(m, m, cn, Qf.data(), m, op != CUBLAS_OP_N, C.data(), cm, false)
                                    : mul(cm, m, m, C.data(), cm, false, Qf.data(), m, op != CUBLAS_OP_N);
            CHECK(diff(C2, ref) < tol, "%s ormqr side %d op %d", tn<T>().c_str(), int(side), int(op));
        }
    if (kCx<T>) {
        Mat<T> C = randm<T>(m, 2);
        CHECK(A::ormqr(H, CUBLAS_SIDE_LEFT, CUBLAS_OP_T, m, 2, n, P(F.data()), m, P(tau.data()), P(C.data()), m, P(work.data()), 64, &info) ==
                      CUSOLVER_STATUS_INVALID_VALUE &&
                  info == -2,
              "unmqr takes N or C");
    }
    CHECK(A::orgqr(H, m, n, n + 1, P(Q.data()), m, P(tau.data()), P(work.data()), 64, &info) == CUSOLVER_STATUS_INVALID_VALUE && info == -3,
          "orgqr k > n");
}

template <class T> void testReductions() {
    using A = Api<T>;
    using R = R_<T>;
    const double tol = tolOf<T>();
    int info = -1;
    Mat<T> work(256);
    {   // gebrd (m >= n) + orgbr: A = Q B P^H
        const idx m = 8, n = 5;
        Mat<T> M = randm<T>(m, n), F = M, tq(static_cast<size_t>(n)), tp(static_cast<size_t>(n));
        std::vector<R> d(static_cast<size_t>(n)), e(static_cast<size_t>(n));
        CHECK(A::gebrd(H, m, n, P(F.data()), m, d.data(), e.data(), P(tq.data()), P(tp.data()), P(work.data()), 256, &info) ==
                      CUSOLVER_STATUS_SUCCESS &&
                  info == 0,
              "gebrd");
        Mat<T> Q(F.begin(), F.end()), PT(static_cast<size_t>(n * n));
        CHECK(A::orgbr(H, CUBLAS_SIDE_LEFT, m, n, n, P(Q.data()), m, P(tq.data()), P(work.data()), 256, &info) == CUSOLVER_STATUS_SUCCESS,
              "orgbr Q");
        for (idx j = 0; j < n; ++j)
            for (idx i = 0; i < n; ++i) PT[i + j * n] = F[i + j * m];
        CHECK(A::orgbr(H, CUBLAS_SIDE_RIGHT, n, n, m, P(PT.data()), n, P(tp.data()), P(work.data()), 256, &info) == CUSOLVER_STATUS_SUCCESS,
              "orgbr P^T");
        Mat<T> B(static_cast<size_t>(n * n), T(0));
        for (idx i = 0; i < n; ++i) {
            B[i + i * n] = T(d[i]);
            if (i + 1 < n) B[i + (i + 1) * n] = T(e[i]);
        }
        CHECK(diff(mul(m, n, n, mul(m, n, n, Q, B), PT), M) < tol, "%s gebrd + orgbr: A = Q B P^H", tn<T>().c_str());
        CHECK(A::gebrd(H, 4, 6, P(F.data()), 8, d.data(), e.data(), P(tq.data()), P(tp.data()), P(work.data()), 256, &info) ==
                      CUSOLVER_STATUS_INVALID_VALUE &&
                  info == -2,
              "gebrd m < n is refused");
    }
    const idx n = 7;
    for (cublasFillMode_t uplo : {CUBLAS_FILL_MODE_LOWER, CUBLAS_FILL_MODE_UPPER}) {   // sytrd + orgtr + ormtr
        const bool lo = uplo == CUBLAS_FILL_MODE_LOWER;
        Mat<T> M = herm<T>(n), F = M, tau(static_cast<size_t>(n));
        std::vector<R> d(static_cast<size_t>(n)), e(static_cast<size_t>(n));
        CHECK(A::sytrd(H, uplo, n, P(F.data()), n, d.data(), e.data(), P(tau.data()), P(work.data()), 256, &info) == CUSOLVER_STATUS_SUCCESS,
              "sytrd");
        Mat<T> Q = F;
        CHECK(A::orgtr(H, uplo, n, P(Q.data()), n, P(tau.data()), P(work.data()), 256, &info) == CUSOLVER_STATUS_SUCCESS, "orgtr");
        Mat<T> Tt(static_cast<size_t>(n * n), T(0));
        for (idx i = 0; i < n; ++i) {
            Tt[i + i * n] = T(d[i]);
            if (i + 1 < n) Tt[i + 1 + i * n] = Tt[i + (i + 1) * n] = T(e[i]);
        }
        CHECK(diff(mul(n, n, n, mul(n, n, n, Q, Tt), Q, false, true), M) < tol, "%s sytrd + orgtr %d: A = Q T Q^H", tn<T>().c_str(), lo);
        const cublasOperation_t H_ = kCx<T> ? CUBLAS_OP_C : CUBLAS_OP_T;
        for (cublasSideMode_t side : {CUBLAS_SIDE_LEFT, CUBLAS_SIDE_RIGHT})
            for (cublasOperation_t op : {CUBLAS_OP_N, H_}) {
                Mat<T> C = randm<T>(n, n), C2 = C, Fa = F;
                A::ormtr(H, side, uplo, op, n, n, P(Fa.data()), n, P(tau.data()), P(C2.data()), n, P(work.data()), 256, &info);
                const Mat<T> ref = side == CUBLAS_SIDE_LEFT ? mul(n, n, n, Q.data(), n, op != CUBLAS_OP_N, C.data(), n, false)
                                                            : mul(n, n, n, C.data(), n, false, Q.data(), n, op != CUBLAS_OP_N);
                CHECK(diff(C2, ref) < tol, "%s ormtr side %d uplo %d op %d", tn<T>().c_str(), int(side), lo, int(op));
            }
    }
    for (cublasFillMode_t uplo : {CUBLAS_FILL_MODE_LOWER, CUBLAS_FILL_MODE_UPPER}) {   // sytrf + sytri (symmetric, not Hermitian)
        const bool lo = uplo == CUBLAS_FILL_MODE_LOWER;
        Mat<T> M = randm<T>(n, n);
        for (idx j = 0; j < n; ++j)
            for (idx i = 0; i < j; ++i) M[i + j * n] = M[j + i * n];
        for (idx i = 0; i < n; ++i) M[i + i * n] = T(0);   // zero diagonal: Bunch-Kaufman must take a 2 x 2 pivot
        Mat<T> F = M;
        std::vector<int> ipiv(static_cast<size_t>(n));
        CHECK(A::sytrf(H, uplo, n, P(F.data()), n, ipiv.data(), P(work.data()), 256, &info) == CUSOLVER_STATUS_SUCCESS && info == 0, "sytrf");
        bool twoByTwo = false;
        for (int p : ipiv) twoByTwo |= p < 0;
        CHECK(twoByTwo, "%s sytrf used a 2 x 2 pivot", tn<T>().c_str());
        CHECK(A::sytri(H, uplo, n, P(F.data()), n, ipiv.data(), P(work.data()), 256, &info) == CUSOLVER_STATUS_SUCCESS && info == 0, "sytri");
        Mat<T> S(static_cast<size_t>(n * n));
        for (idx j = 0; j < n; ++j)
            for (idx i = 0; i < n; ++i) S[i + j * n] = (lo ? i >= j : i <= j) ? F[i + j * n] : F[j + i * n];
        CHECK(diff(mul(n, n, n, M, S), eye<T>(n)) < tol * 100, "%s sytrf + sytri %d: A A^-1 = I", tn<T>().c_str(), lo);
    }
}

// ── eigenproblems and SVD ────────────────────────────────────────────────────
template <class T> double eigResidual(idx n, const Mat<T>& M, const T* V, idx ldv, const R_<T>* w, idx cnt) {
    double e = 0;
    for (idx k = 0; k < cnt; ++k)
        for (idx i = 0; i < n; ++i) {
            T s = 0;
            for (idx j = 0; j < n; ++j) s += M[i + j * n] * V[j + k * ldv];
            e = std::max(e, static_cast<double>(std::abs(s - T(w[k]) * V[i + k * ldv])));
        }
    return e;
}
template <class T> double orthoErr(idx m, idx k, const T* V, idx ldv) {
    double e = 0;
    for (idx a = 0; a < k; ++a)
        for (idx b = 0; b < k; ++b) {
            T s = 0;
            for (idx i = 0; i < m; ++i) s += cj(V[i + a * ldv]) * V[i + b * ldv];
            e = std::max(e, static_cast<double>(std::abs(s - T(a == b ? 1 : 0))));
        }
    return e;
}
template <class T> void testEig() {
    using A = Api<T>;
    using R = R_<T>;
    const double tol = tolOf<T>();
    const idx n = 8;
    int info = -1, lw = 0;
    Mat<T> work(4096);
    for (cublasFillMode_t uplo : {CUBLAS_FILL_MODE_LOWER, CUBLAS_FILL_MODE_UPPER}) {
        const bool lo = uplo == CUBLAS_FILL_MODE_LOWER;
        Mat<T> M = herm<T>(n), V = M, V2 = M;
        std::vector<R> w(static_cast<size_t>(n)), w2(static_cast<size_t>(n));
        CHECK(A::syevd_bufferSize(H, CUSOLVER_EIG_MODE_VECTOR, uplo, n, P(V.data()), n, w.data(), &lw) == CUSOLVER_STATUS_SUCCESS, "bs");
        CHECK(A::syevd(H, CUSOLVER_EIG_MODE_VECTOR, uplo, n, P(V.data()), n, w.data(), P(work.data()), 4096, &info) == CUSOLVER_STATUS_SUCCESS &&
                  info == 0,
              "syevd");
        CHECK(eigResidual(n, M, V.data(), n, w.data(), n) < tol * 10 && orthoErr(n, n, V.data(), n) < tol, "%s syevd %d: A V = V W", tn<T>().c_str(),
              lo);
        CHECK(std::is_sorted(w.begin(), w.end()), "%s syevd ascending", tn<T>().c_str());
        A::syevd(H, CUSOLVER_EIG_MODE_NOVECTOR, uplo, n, P(V2.data()), n, w2.data(), P(work.data()), 4096, &info);
        CHECK(std::memcmp(w.data(), w2.data(), sizeof(R) * n) == 0, "%s syevd W bitwise identical without vectors", tn<T>().c_str());
        // syevdx: index range 3..5, value range around them
        Mat<T> X = M;
        std::vector<R> wx(static_cast<size_t>(n));
        int meig = -1;
        CHECK(A::syevdx(H, CUSOLVER_EIG_MODE_VECTOR, CUSOLVER_EIG_RANGE_I, uplo, n, P(X.data()), n, R(0), R(0), 3, 5, &meig, wx.data(),
                        P(work.data()), 4096, &info) == CUSOLVER_STATUS_SUCCESS &&
                  meig == 3,
              "syevdx I");
        CHECK(std::fabs(wx[0] - w[2]) < tol && std::fabs(wx[2] - w[4]) < tol && eigResidual(n, M, X.data(), n, wx.data(), 3) < tol * 10,
              "%s syevdx index range", tn<T>().c_str());
        X = M;
        const R vl = (w[1] + w[2]) / 2, vu = (w[5] + w[6]) / 2;
        A::syevdx(H, CUSOLVER_EIG_MODE_VECTOR, CUSOLVER_EIG_RANGE_V, uplo, n, P(X.data()), n, vl, vu, 0, 0, &meig, wx.data(), P(work.data()),
                  4096, &info);
        CHECK(meig == 4 && std::fabs(wx[0] - w[2]) < tol && eigResidual(n, M, X.data(), n, wx.data(), 4) < tol * 10, "%s syevdx value range (%d)",
              tn<T>().c_str(), meig);
        CHECK(A::syevdx(H, CUSOLVER_EIG_MODE_VECTOR, CUSOLVER_EIG_RANGE_V, uplo, n, P(X.data()), n, vu, vl, 0, 0, &meig, wx.data(),
                        P(work.data()), 4096, &info) == CUSOLVER_STATUS_INVALID_VALUE,
              "syevdx vl >= vu");
        // generalized, three types
        for (cusolverEigType_t it : {CUSOLVER_EIG_TYPE_1, CUSOLVER_EIG_TYPE_2, CUSOLVER_EIG_TYPE_3}) {
            const Mat<T> Bm = hpd<T>(n);
            Mat<T> Ag = M, Bg = Bm;
            std::vector<R> wg(static_cast<size_t>(n));
            CHECK(A::sygvd(H, it, CUSOLVER_EIG_MODE_VECTOR, uplo, n, P(Ag.data()), n, P(Bg.data()), n, wg.data(), P(work.data()), 4096, &info) ==
                          CUSOLVER_STATUS_SUCCESS &&
                      info == 0,
                  "sygvd");
            const Mat<T> W = diagm<T>(n, n, wg);
            Mat<T> lhs, rhs;
            if (it == CUSOLVER_EIG_TYPE_1) { lhs = mul(n, n, n, M, Ag); rhs = mul(n, n, n, mul(n, n, n, Bm, Ag), W); }
            else if (it == CUSOLVER_EIG_TYPE_2) { lhs = mul(n, n, n, M, mul(n, n, n, Bm, Ag)); rhs = mul(n, n, n, Ag, W); }
            else { lhs = mul(n, n, n, Bm, mul(n, n, n, M, Ag)); rhs = mul(n, n, n, Ag, W); }
            CHECK(diff(lhs, rhs) < tol * 100, "%s sygvd itype %d uplo %d", tn<T>().c_str(), int(it), lo);
            // sygvdx index range 2..4
            Ag = M;
            Bg = Bm;
            std::vector<R> wgx(static_cast<size_t>(n));
            A::sygvdx(H, it, CUSOLVER_EIG_MODE_VECTOR, CUSOLVER_EIG_RANGE_I, uplo, n, P(Ag.data()), n, P(Bg.data()), n, R(0), R(0), 2, 4, &meig,
                      wgx.data(), P(work.data()), 4096, &info);
            CHECK(meig == 3 && std::fabs(wgx[0] - wg[1]) < tol * 10 && std::fabs(wgx[2] - wg[3]) < tol * 10, "%s sygvdx", tn<T>().c_str());
            // sygvj: the same eigenvalues by Jacobi
            Ag = M;
            Bg = Bm;
            syevjInfo_t sj;
            cusolverDnCreateSyevjInfo(&sj);
            std::vector<R> wj(static_cast<size_t>(n));
            CHECK(A::sygvj(H, it, CUSOLVER_EIG_MODE_VECTOR, uplo, n, P(Ag.data()), n, P(Bg.data()), n, wj.data(), P(work.data()), 4096, &info,
                           sj) == CUSOLVER_STATUS_SUCCESS &&
                      info == 0,
                  "sygvj");
            double ew = 0;
            for (idx i = 0; i < n; ++i) ew = std::max(ew, static_cast<double>(std::fabs(wj[i] - wg[i])));
            CHECK(ew < tol * 100, "%s sygvj = sygvd (itype %d)", tn<T>().c_str(), int(it));
            cusolverDnDestroySyevjInfo(sj);
        }
        // B not positive definite
        Mat<T> Ag = M, Bn = hpd<T>(n);
        Bn[2 + 2 * n] = T(-1000);
        std::vector<R> wg(static_cast<size_t>(n));
        A::sygvd(H, CUSOLVER_EIG_TYPE_1, CUSOLVER_EIG_MODE_VECTOR, uplo, n, P(Ag.data()), n, P(Bn.data()), n, wg.data(), P(work.data()), 4096,
                 &info);
        CHECK(info == n + 3, "%s sygvd B not positive definite: info %d", tn<T>().c_str(), info);
        // syevj: tolerance, sweeps, residual
        syevjInfo_t sj;
        cusolverDnCreateSyevjInfo(&sj);
        cusolverDnXsyevjSetTolerance(sj, 1e-12);
        cusolverDnXsyevjSetMaxSweeps(sj, 30);
        Mat<T> J = M;
        std::vector<R> wj(static_cast<size_t>(n));
        CHECK(A::syevj(H, CUSOLVER_EIG_MODE_VECTOR, uplo, n, P(J.data()), n, wj.data(), P(work.data()), 4096, &info, sj) == CUSOLVER_STATUS_SUCCESS &&
                  info == 0,
              "syevj");
        double res = -1;
        int sweeps = -1;
        cusolverDnXsyevjGetResidual(H, sj, &res);
        cusolverDnXsyevjGetSweeps(H, sj, &sweeps);
        CHECK(eigResidual(n, M, J.data(), n, wj.data(), n) < tol * 10 && std::is_sorted(wj.begin(), wj.end()) && sweeps >= 1 && sweeps <= 30 &&
                  res >= 0 && res < tol,
              "%s syevj: A V = V W, sweeps %d, residual %g", tn<T>().c_str(), sweeps, res);
        // one sweep cannot converge: info = n + 1
        cusolverDnXsyevjSetMaxSweeps(sj, 1);
        J = M;
        A::syevj(H, CUSOLVER_EIG_MODE_VECTOR, uplo, n, P(J.data()), n, wj.data(), P(work.data()), 4096, &info, sj);
        CHECK(info == n + 1, "%s syevj max sweeps: info %d", tn<T>().c_str(), info);
        // batched: no residual afterwards
        cusolverDnXsyevjSetMaxSweeps(sj, 100);
        const int batch = 3;
        Mat<T> Bt(static_cast<size_t>(n * n * batch));
        std::vector<Mat<T>> each;
        for (int b = 0; b < batch; ++b) {
            each.push_back(herm<T>(n));
            std::copy(each.back().begin(), each.back().end(), Bt.begin() + b * n * n);
        }
        std::vector<R> wb(static_cast<size_t>(n * batch));
        std::vector<int> ib(batch, -1);
        CHECK(A::syevjBatched(H, CUSOLVER_EIG_MODE_VECTOR, uplo, n, P(Bt.data()), n, wb.data(), P(work.data()), 4096, ib.data(), sj, batch) ==
                  CUSOLVER_STATUS_SUCCESS,
              "syevjBatched");
        bool okb = true;
        for (int b = 0; b < batch; ++b) okb &= ib[b] == 0 && eigResidual(n, each[b], Bt.data() + b * n * n, n, wb.data() + b * n, n) < tol * 10;
        CHECK(okb, "%s syevjBatched", tn<T>().c_str());
        CHECK(cusolverDnXsyevjGetResidual(H, sj, &res) == CUSOLVER_STATUS_NOT_SUPPORTED, "batched: no residual");
        Mat<T> Big = herm<T>(33);
        CHECK(A::syevjBatched(H, CUSOLVER_EIG_MODE_VECTOR, uplo, 33, P(Big.data()), 33, wb.data(), P(work.data()), 4096, ib.data(), sj, 1) ==
                  CUSOLVER_STATUS_INVALID_VALUE,
              "syevjBatched n > 32");
        cusolverDnDestroySyevjInfo(sj);
    }
    CHECK(A::syevd(H, cusolverEigMode_t(9), CUBLAS_FILL_MODE_LOWER, n, nullptr, n, nullptr, nullptr, 0, &info) == CUSOLVER_STATUS_INVALID_VALUE &&
              info == -1,
          "syevd bad jobz");
}

template <class T> void testSvd() {
    using A = Api<T>;
    using R = R_<T>;
    const double tol = tolOf<T>();
    int info = -1;
    Mat<T> work(4096);
    {   // gesvd: m >= n, U, VT; all jobu / jobvt combinations
        const idx m = 8, n = 5;
        const Mat<T> M = randm<T>(m, n);
        for (signed char ju : {'A', 'S', 'O', 'N'})
            for (signed char jv : {'A', 'S', 'O', 'N'}) {
                if (ju == 'O' && jv == 'O') continue;
                Mat<T> F = M, U(static_cast<size_t>(m * m), T(7)), VT(static_cast<size_t>(n * n), T(7));
                std::vector<R> S(static_cast<size_t>(n)), rw(static_cast<size_t>(n), R(9));
                CHECK(A::gesvd(H, ju, jv, m, n, P(F.data()), m, S.data(), P(U.data()), m, P(VT.data()), n, P(work.data()), 4096, rw.data(), &info) ==
                              CUSOLVER_STATUS_SUCCESS &&
                          info == 0,
                      "gesvd");
                CHECK(std::is_sorted(S.rbegin(), S.rend()) && rw[0] == 0, "%s gesvd S descending", tn<T>().c_str());
                // the left and right factors where they were asked for
                const T* u = ju == 'O' ? F.data() : U.data();
                const idx ucols = ju == 'A' ? m : n;
                const bool haveU = ju != 'N', haveV = jv != 'N';
                Mat<T> Vt(static_cast<size_t>(n * n));
                if (jv == 'O')
                    for (idx j = 0; j < n; ++j)
                        for (idx i = 0; i < n; ++i) Vt[i + j * n] = F[i + j * m];
                else Vt = VT;
                if (haveU) CHECK(orthoErr(m, ucols, u, m) < tol, "%s gesvd U %c orthonormal", tn<T>().c_str(), ju);
                if (haveU && haveV) {
                    double e = 0;
                    for (idx j = 0; j < n; ++j)
                        for (idx i = 0; i < m; ++i) {
                            T s = 0;
                            for (idx k = 0; k < n; ++k) s += u[i + k * m] * T(S[k]) * Vt[k + j * n];
                            e = std::max(e, static_cast<double>(std::abs(s - M[i + j * m])));
                        }
                    CHECK(e < tol * 10, "%s gesvd %c%c: A = U S VT", tn<T>().c_str(), ju, jv);
                }
            }
        Mat<T> F = M;
        std::vector<R> S(static_cast<size_t>(n));
        CHECK(A::gesvd(H, 'O', 'O', m, n, P(F.data()), m, S.data(), nullptr, m, nullptr, n, P(work.data()), 4096, nullptr, &info) ==
                      CUSOLVER_STATUS_INVALID_VALUE &&
                  info == -2,
              "gesvd OO");
        CHECK(A::gesvd(H, 'N', 'N', n, m, P(F.data()), m, S.data(), nullptr, m, nullptr, n, P(work.data()), 4096, nullptr, &info) ==
                  CUSOLVER_STATUS_INVALID_VALUE,
              "gesvd m < n");
    }
    for (int wide = 0; wide < 2; ++wide)
        for (int econ = 0; econ < 2; ++econ) {   // gesvdj: any shape, V
            const idx m = wide ? 4 : 7, n = wide ? 6 : 5, k = std::min(m, n);
            const Mat<T> M = randm<T>(m, n);
            Mat<T> F = M, U(static_cast<size_t>(m * m)), V(static_cast<size_t>(n * n));
            std::vector<R> S(static_cast<size_t>(k));
            gesvdjInfo_t gj;
            cusolverDnCreateGesvdjInfo(&gj);
            CHECK(A::gesvdj(H, CUSOLVER_EIG_MODE_VECTOR, econ, m, n, P(F.data()), m, S.data(), P(U.data()), m, P(V.data()), n, P(work.data()), 4096,
                            &info, gj) == CUSOLVER_STATUS_SUCCESS &&
                      info == 0,
                  "gesvdj");
            const idx uc = econ ? k : m, vc = econ ? k : n;
            double e = 0;
            for (idx j = 0; j < n; ++j)
                for (idx i = 0; i < m; ++i) {
                    T s = 0;
                    for (idx c = 0; c < k; ++c) s += U[i + c * m] * T(S[c]) * cj(V[j + c * n]);
                    e = std::max(e, static_cast<double>(std::abs(s - M[i + j * m])));
                }
            double res = -1;
            int sw = -1;
            cusolverDnXgesvdjGetResidual(H, gj, &res);
            cusolverDnXgesvdjGetSweeps(H, gj, &sw);
            CHECK(e < tol * 10 && orthoErr(m, uc, U.data(), m) < tol && orthoErr(n, vc, V.data(), n) < tol && std::is_sorted(S.rbegin(), S.rend()) &&
                      sw >= 1 && res >= 0,
                  "%s gesvdj %s econ %d", tn<T>().c_str(), wide ? "wide" : "tall", econ);
            cusolverDnDestroyGesvdjInfo(gj);
        }
    {   // gesvdjBatched (full U, V) and gesvdaStridedBatched (rank, V, residual norm)
        const idx m = 6, n = 4;
        const int batch = 2;
        Mat<T> As = randm<T>(m, n * batch), F = As, U(static_cast<size_t>(m * m * batch)), V(static_cast<size_t>(n * n * batch));
        std::vector<R> S(static_cast<size_t>(n * batch));
        std::vector<int> ib(batch, -1);
        gesvdjInfo_t gj;
        cusolverDnCreateGesvdjInfo(&gj);
        CHECK(A::gesvdjBatched(H, CUSOLVER_EIG_MODE_VECTOR, m, n, P(F.data()), m, S.data(), P(U.data()), m, P(V.data()), n, P(work.data()), 4096,
                               ib.data(), gj, batch) == CUSOLVER_STATUS_SUCCESS,
              "gesvdjBatched");
        bool ok = true;
        for (int b = 0; b < batch; ++b) {
            const T* a = As.data() + b * m * n;
            for (idx j = 0; j < n; ++j)
                for (idx i = 0; i < m; ++i) {
                    T s = 0;
                    for (idx c = 0; c < n; ++c) s += U[b * m * m + i + c * m] * T(S[b * n + c]) * cj(V[b * n * n + j + c * n]);
                    ok &= std::abs(s - a[i + j * m]) < tol * 10;
                }
            ok &= ib[b] == 0 && orthoErr(m, m, U.data() + b * m * m, m) < tol;
        }
        CHECK(ok, "%s gesvdjBatched", tn<T>().c_str());
        cusolverDnDestroyGesvdjInfo(gj);
        const int rank = 2;
        Mat<T> Ua(static_cast<size_t>(m * rank * batch)), Va(static_cast<size_t>(n * rank * batch));
        std::vector<R> Sa(static_cast<size_t>(rank * batch));
        std::vector<double> rn(batch, -1), rnFull(batch, -1);
        CHECK(A::gesvda(H, CUSOLVER_EIG_MODE_VECTOR, rank, m, n, P(As.data()), m, m * n, Sa.data(), rank, P(Ua.data()), m, m * rank, P(Va.data()), n,
                        n * rank, P(work.data()), 4096, ib.data(), rn.data(), batch) == CUSOLVER_STATUS_SUCCESS,
              "gesvda");
        bool oka = true;
        for (int b = 0; b < batch; ++b)
            for (int c = 0; c < rank; ++c) oka &= std::fabs(Sa[b * rank + c] - S[b * n + c]) < tol * 10;
        oka &= orthoErr(m, rank, Ua.data(), m) < tol && std::fabs(rn[0]) < tol * 10;   // ||U S V^H|| - ||S||: U unitary
        Mat<T> Uf(static_cast<size_t>(m * n * batch)), Vf(static_cast<size_t>(n * n * batch));
        std::vector<R> Sf(static_cast<size_t>(n * batch));
        A::gesvda(H, CUSOLVER_EIG_MODE_VECTOR, n, m, n, P(As.data()), m, m * n, Sf.data(), n, P(Uf.data()), m, m * n, P(Vf.data()), n, n * n,
                  P(work.data()), 4096, ib.data(), rnFull.data(), batch);
        oka &= rnFull[0] >= 0 && rnFull[0] < tol * 10 && rnFull[1] < tol * 10;   // ||A - U S V^H||_F
        CHECK(oka, "%s gesvdaStridedBatched (residuals %g %g)", tn<T>().c_str(), rn[0], rnFull[0]);
        CHECK(A::gesvda(H, CUSOLVER_EIG_MODE_VECTOR, n + 1, m, n, P(As.data()), m, m * n, Sa.data(), rank, P(Ua.data()), m, m * rank, P(Va.data()), n,
                        n * rank, P(work.data()), 4096, ib.data(), rn.data(), batch) == CUSOLVER_STATUS_INVALID_VALUE &&
                  ib[0] == -2,
              "gesvda rank > n");
    }
}

// ── the 64-bit API ───────────────────────────────────────────────────────────
template <class T> void testX() {
    using R = R_<T>;
    using C = std::complex<R>;
    const double tol = tolOf<T>();
    const cudaDataType t = Api<T>::type, rt = Api<R>::type, ct = Api<C>::type;
    cusolverDnParams_t prm;
    cusolverDnCreateParams(&prm);
    size_t dev = 0, host = 0;
    int info = -1;
    std::vector<char> bufD(1 << 16), bufH(1 << 10);
    const int64_t n = 7;
    {   // potrf / potrs
        Mat<T> M = hpd<T>(n), F = M, B = randm<T>(n, 2), X = B;
        CHECK(cusolverDnXpotrf_bufferSize(H, prm, CUBLAS_FILL_MODE_UPPER, n, t, F.data(), n, t, &dev, &host) == CUSOLVER_STATUS_SUCCESS, "Xpotrf bs");
        CHECK(cusolverDnXpotrf(H, prm, CUBLAS_FILL_MODE_UPPER, n, t, F.data(), n, t, bufD.data(), dev, bufH.data(), host, &info) ==
                      CUSOLVER_STATUS_SUCCESS &&
                  info == 0,
              "Xpotrf");
        CHECK(cusolverDnXpotrs(H, prm, CUBLAS_FILL_MODE_UPPER, n, 2, t, F.data(), n, t, X.data(), n, &info) == CUSOLVER_STATUS_SUCCESS, "Xpotrs");
        CHECK(diff(mul(n, n, 2, M, X), B) < tol * 10, "%s Xpotrf + Xpotrs", tn<T>().c_str());
        CHECK(cusolverDnXpotrf(H, prm, CUBLAS_FILL_MODE_UPPER, n, t, F.data(), n, t == CUDA_R_32F ? CUDA_R_64F : CUDA_R_32F, bufD.data(), dev,
                               bufH.data(), host, &info) == CUSOLVER_STATUS_NOT_SUPPORTED,
              "Xpotrf mixed types");
    }
    {   // getrf (int64 pivots) / getrs
        Mat<T> M = randm<T>(n, n), F = M, B = randm<T>(n, 3), X = B;
        std::vector<int64_t> ipiv(static_cast<size_t>(n));
        cusolverDnSetAdvOptions(prm, CUSOLVERDN_GETRF, CUSOLVER_ALG_1);
        cusolverDnXgetrf_bufferSize(H, prm, n, n, t, F.data(), n, t, &dev, &host);
        CHECK(cusolverDnXgetrf(H, prm, n, n, t, F.data(), n, ipiv.data(), t, bufD.data(), dev, bufH.data(), host, &info) == CUSOLVER_STATUS_SUCCESS &&
                  info == 0,
              "Xgetrf");
        CHECK(cusolverDnXgetrs(H, prm, CUBLAS_OP_N, n, 3, t, F.data(), n, ipiv.data(), t, X.data(), n, &info) == CUSOLVER_STATUS_SUCCESS, "Xgetrs");
        CHECK(diff(mul(n, n, 3, M, X), B) < tol * 50, "%s Xgetrf + Xgetrs", tn<T>().c_str());
    }
    {   // geqrf
        const int64_t m = 9;
        Mat<T> M = randm<T>(m, n), F = M, tau(static_cast<size_t>(n));
        CHECK(cusolverDnXgeqrf(H, prm, m, n, t, F.data(), m, t, tau.data(), t, bufD.data(), dev, bufH.data(), host, &info) == CUSOLVER_STATUS_SUCCESS,
              "Xgeqrf");
        Mat<T> Q = F, work(64);
        Api<T>::orgqr(H, m, n, n, P(Q.data()), m, P(tau.data()), P(work.data()), 64, &info);
        Mat<T> Rm(static_cast<size_t>(n * n), T(0));
        for (int64_t j = 0; j < n; ++j)
            for (int64_t i = 0; i <= j; ++i) Rm[i + j * n] = F[i + j * m];
        CHECK(diff(mul(m, n, n, Q, Rm), M) < tol, "%s Xgeqrf", tn<T>().c_str());
    }
    {   // syevd, syevdx, syevBatched
        Mat<T> M = herm<T>(n), V = M;
        std::vector<R> w(static_cast<size_t>(n));
        CHECK(cusolverDnXsyevd(H, prm, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n, t, V.data(), n, rt, w.data(), t, bufD.data(), dev, bufH.data(),
                               host, &info) == CUSOLVER_STATUS_SUCCESS &&
                  info == 0,
              "Xsyevd");
        CHECK(eigResidual(n, M, V.data(), n, w.data(), n) < tol * 10, "%s Xsyevd", tn<T>().c_str());
        CHECK(cusolverDnXsyevd(H, prm, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n, t, V.data(), n, t == rt ? ct : t, w.data(), t, bufD.data(),
                               dev, bufH.data(), host, &info) == CUSOLVER_STATUS_NOT_SUPPORTED,
              "Xsyevd W type");
        Mat<T> X = M;
        std::vector<R> wx(static_cast<size_t>(n));
        R vl = (w[0] + w[1]) / 2, vu = w[n - 1] + 1;
        int64_t meig = -1;
        CHECK(cusolverDnXsyevdx(H, prm, CUSOLVER_EIG_MODE_VECTOR, CUSOLVER_EIG_RANGE_V, CUBLAS_FILL_MODE_UPPER, n, t, X.data(), n, &vl, &vu, 0, 0, &meig,
                                rt, wx.data(), t, bufD.data(), dev, bufH.data(), host, &info) == CUSOLVER_STATUS_SUCCESS &&
                  meig == n - 1,
              "Xsyevdx");
        CHECK(eigResidual(n, M, X.data(), n, wx.data(), meig) < tol * 10 && std::fabs(wx[0] - w[1]) < tol, "%s Xsyevdx value range",
              tn<T>().c_str());
        const int64_t batch = 2;
        Mat<T> Bt(static_cast<size_t>(n * n * batch)), M2 = herm<T>(n);
        std::copy(M.begin(), M.end(), Bt.begin());
        std::copy(M2.begin(), M2.end(), Bt.begin() + n * n);
        std::vector<R> wb(static_cast<size_t>(n * batch));
        std::vector<int> ib(2, -1);
        CHECK(cusolverDnXsyevBatched(H, prm, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n, t, Bt.data(), n, rt, wb.data(), t, bufD.data(), dev,
                                     bufH.data(), host, ib.data(), batch) == CUSOLVER_STATUS_SUCCESS &&
                  ib[0] == 0 && ib[1] == 0,
              "XsyevBatched");
        CHECK(eigResidual(n, M, Bt.data(), n, wb.data(), n) < tol * 10 && eigResidual(n, M2, Bt.data() + n * n, n, wb.data() + n, n) < tol * 10,
              "%s XsyevBatched", tn<T>().c_str());
    }
    {   // gesvd (VT), gesvdp (V, any shape), gesvdr (randomized, a low-rank matrix)
        const int64_t m = 8, k = 5;
        Mat<T> M = randm<T>(m, k), F = M, U(static_cast<size_t>(m * m)), VT(static_cast<size_t>(k * k));
        std::vector<R> S(static_cast<size_t>(k));
        CHECK(cusolverDnXgesvd(H, prm, 'A', 'A', m, k, t, F.data(), m, rt, S.data(), t, U.data(), m, t, VT.data(), k, t, bufD.data(), dev, bufH.data(),
                               host, &info) == CUSOLVER_STATUS_SUCCESS,
              "Xgesvd");
        Mat<T> SD = diagm<T>(m, k, S);
        CHECK(diff(mul(m, k, k, mul(m, m, k, U, SD), VT), M) < tol * 10, "%s Xgesvd", tn<T>().c_str());
        Mat<T> W = randm<T>(4, 6), Fw = W, Up(16), Vp(36);
        std::vector<R> Sp(4);
        double es = -1;
        CHECK(cusolverDnXgesvdp(H, prm, CUSOLVER_EIG_MODE_VECTOR, 0, 4, 6, t, Fw.data(), 4, rt, Sp.data(), t, Up.data(), 4, t, Vp.data(), 6, t, bufD.data(),
                                dev, bufH.data(), host, &info, &es) == CUSOLVER_STATUS_SUCCESS &&
                  es == 0,
              "Xgesvdp");
        Mat<T> Sd = diagm<T>(4, 6, Sp);
        CHECK(diff(mul(4, 6, 6, mul(4, 4, 6, Up, Sd), Vp, false, true), W) < tol * 10 && orthoErr(6, 6, Vp.data(), 6) < tol, "%s Xgesvdp wide",
              tn<T>().c_str());
        const int64_t mr = 30, nr = 20, kr = 3;
        Mat<T> Ur = randm<T>(mr, kr), Vr = randm<T>(nr, kr), work(64);
        for (Mat<T>* q : {&Ur, &Vr}) {   // orthonormal columns
            const int64_t rows = q == &Ur ? mr : nr;
            Mat<T> tau(kr);
            Api<T>::geqrf(H, rows, kr, P(q->data()), rows, P(tau.data()), P(work.data()), 64, &info);
            Api<T>::orgqr(H, rows, kr, kr, P(q->data()), rows, P(tau.data()), P(work.data()), 64, &info);
        }
        const double sv[3] = {5, 2, 1};
        Mat<T> L(static_cast<size_t>(mr * nr), T(0));
        for (int64_t c = 0; c < kr; ++c)
            for (int64_t j = 0; j < nr; ++j)
                for (int64_t i = 0; i < mr; ++i) L[i + j * mr] += T(sv[c]) * Ur[i + c * mr] * cj(Vr[j + c * nr]);
        Mat<T> Lc = L, Ug(static_cast<size_t>(mr * kr)), Vg(static_cast<size_t>(nr * kr));
        std::vector<R> Sg(kr);
        CHECK(cusolverDnXgesvdr(H, prm, 'S', 'S', mr, nr, kr, 4, 2, t, Lc.data(), mr, rt, Sg.data(), t, Ug.data(), mr, t, Vg.data(), nr, t, bufD.data(),
                                dev, bufH.data(), host, &info) == CUSOLVER_STATUS_SUCCESS,
              "Xgesvdr");
        Mat<T> Sk = diagm<T>(kr, kr, Sg);
        CHECK(std::fabs(Sg[0] - 5) < tol * 10 && std::fabs(Sg[2] - 1) < tol * 10 &&
                  diff(mul(mr, kr, nr, mul(mr, kr, kr, Ug, Sk), Vg, false, true), L) < tol * 10,
              "%s Xgesvdr", tn<T>().c_str());
        CHECK(cusolverDnXgesvdr(H, prm, 'S', 'S', mr, nr, kr, nr, 2, t, Lc.data(), mr, rt, Sg.data(), t, Ug.data(), mr, t, Vg.data(), nr, t, bufD.data(),
                                dev, bufH.data(), host, &info) == CUSOLVER_STATUS_INVALID_VALUE &&
                  info == -7,
              "Xgesvdr k + p > min(m, n)");
    }
    {   // geev: A v = w v, u^H A = w u^H; real A with real (2n) or complex W
        const int64_t g = 8;
        Mat<T> M = randm<T>(g, g);
        const bool real = !kCx<T>;
        for (int wComplex = 0; wComplex < (real ? 2 : 1); ++wComplex) {
            Mat<T> F = M, VL(static_cast<size_t>(g * g)), VR(static_cast<size_t>(g * g));
            std::vector<C> wc(static_cast<size_t>(g));
            std::vector<R> wr(static_cast<size_t>(2 * g));
            const cudaDataType wt = real ? (wComplex ? ct : rt) : t;
            void* W = real && !wComplex ? static_cast<void*>(wr.data()) : static_cast<void*>(wc.data());
            CHECK(cusolverDnXgeev_bufferSize(H, prm, CUSOLVER_EIG_MODE_VECTOR, CUSOLVER_EIG_MODE_VECTOR, g, t, F.data(), g, wt, W, t, VL.data(), g, t,
                                             VR.data(), g, t, &dev, &host) == CUSOLVER_STATUS_SUCCESS,
                  "Xgeev bs");
            CHECK(cusolverDnXgeev(H, prm, CUSOLVER_EIG_MODE_VECTOR, CUSOLVER_EIG_MODE_VECTOR, g, t, F.data(), g, wt, W, t, VL.data(), g, t, VR.data(), g, t,
                                  bufD.data(), dev, bufH.data(), host, &info) == CUSOLVER_STATUS_SUCCESS &&
                      info == 0,
                  "Xgeev");
            if (real && !wComplex)
                for (int64_t i = 0; i < g; ++i) wc[i] = C(wr[i], wr[g + i]);
            double er = 0, el = 0, nrm = 0;
            for (int64_t k = 0; k < g; ++k) {
                std::vector<C> v(g), u(g);
                for (int64_t i = 0; i < g; ++i) {
                    if (!real) { v[i] = C(VR[i + k * g]); u[i] = C(VL[i + k * g]); continue; }
                    if (wc[k].imag() == 0) { v[i] = C(VR[i + k * g]); u[i] = C(VL[i + k * g]); }
                    else if (wc[k].imag() > 0) { v[i] = C(std::real(VR[i + k * g]), std::real(VR[i + (k + 1) * g])); u[i] = C(std::real(VL[i + k * g]), std::real(VL[i + (k + 1) * g])); }
                    else { v[i] = C(std::real(VR[i + (k - 1) * g]), -std::real(VR[i + k * g])); u[i] = C(std::real(VL[i + (k - 1) * g]), -std::real(VL[i + k * g])); }
                }
                double vn = 0;
                for (auto& x : v) vn += std::norm(x);
                nrm = std::max(nrm, std::fabs(std::sqrt(vn) - (real && wc[k].imag() != 0 ? 1.0 : 1.0)));
                for (int64_t i = 0; i < g; ++i) {
                    C s = 0, sl = 0;
                    for (int64_t j = 0; j < g; ++j) {
                        s += C(M[i + j * g]) * v[j];
                        sl += std::conj(u[j]) * C(M[j + i * g]);
                    }
                    er = std::max(er, static_cast<double>(std::abs(s - wc[k] * v[i])));
                    el = std::max(el, static_cast<double>(std::abs(sl - wc[k] * std::conj(u[i]))));
                }
            }
            CHECK(er < tol * 20 && el < tol * 20 && nrm < tol, "%s Xgeev (W %s): right %g left %g norm %g", tn<T>().c_str(),
                  real && !wComplex ? "2n real" : "complex", er, el, nrm);
        }
    }
    {   // larft: forward / backward, H = I - V T V^H equals the product of the reflectors
        const int64_t m = 7, k = 3;
        for (cusolverDirectMode_t dir : {CUBLAS_DIRECT_FORWARD, CUBLAS_DIRECT_BACKWARD}) {
            const bool fwd = dir == CUBLAS_DIRECT_FORWARD;
            Mat<T> V = randm<T>(m, k), tau(k), Tm(static_cast<size_t>(k * k), T(0));
            for (int64_t j = 0; j < k; ++j) {   // unit at row j (forward) or m - k + j (backward), zeros past it
                const int64_t one = fwd ? j : m - k + j;
                for (int64_t i = 0; i < m; ++i) {
                    if (i == one) V[i + j * m] = T(1);
                    else if (fwd ? i < one : i > one) V[i + j * m] = T(0);
                }
                tau[j] = T(R(0.3 + 0.2 * j));
            }
            CHECK(cusolverDnXlarft(H, prm, dir, CUBLAS_STOREV_COLUMNWISE, m, k, t, V.data(), m, t, tau.data(), t, Tm.data(), k, t, bufD.data(), dev,
                                   bufH.data(), host) == CUSOLVER_STATUS_SUCCESS,
                  "Xlarft");
            Mat<T> Hp = eye<T>(m);
            for (int64_t s = 0; s < k; ++s) {   // forward: H(1) H(2) ... H(k); backward: H(k) ... H(1)
                const int64_t j = fwd ? s : k - 1 - s;
                Mat<T> Hj = eye<T>(m);
                for (int64_t c = 0; c < m; ++c)
                    for (int64_t r = 0; r < m; ++r) Hj[r + c * m] -= tau[j] * V[r + j * m] * cj(V[c + j * m]);
                Hp = mul(m, m, m, Hp, Hj);
            }
            Mat<T> Hb = eye<T>(m), VT = mul(m, k, k, V, Tm), VTV = mul(m, k, m, VT, V, false, true);
            for (size_t i = 0; i < Hb.size(); ++i) Hb[i] -= VTV[i];
            CHECK(diff(Hb, Hp) < tol, "%s Xlarft %s", tn<T>().c_str(), fwd ? "forward" : "backward");
        }
        Mat<T> V = randm<T>(m, k), tau(k), Tm(9);
        CHECK(cusolverDnXlarft(H, prm, CUBLAS_DIRECT_FORWARD, CUBLAS_STOREV_ROWWISE, m, k, t, V.data(), m, t, tau.data(), t, Tm.data(), k, t, bufD.data(),
                               dev, bufH.data(), host) == CUSOLVER_STATUS_INVALID_VALUE,
              "Xlarft rowwise is refused");
    }
    {   // sytrs with sytrf's pivots as int64; trtri
        Mat<T> M = randm<T>(n, n), work(256);
        for (int64_t j = 0; j < n; ++j)
            for (int64_t i = 0; i < j; ++i) M[i + j * n] = M[j + i * n];
        Mat<T> F = M;
        std::vector<int> ip(n);
        Api<T>::sytrf(H, CUBLAS_FILL_MODE_LOWER, n, P(F.data()), n, ip.data(), P(work.data()), 256, &info);
        std::vector<int64_t> ip64(ip.begin(), ip.end());
        Mat<T> B = randm<T>(n, 2), X = B;
        CHECK(cusolverDnXsytrs(H, CUBLAS_FILL_MODE_LOWER, n, 2, t, F.data(), n, ip64.data(), t, X.data(), n, bufD.data(), dev, bufH.data(), host, &info) ==
                  CUSOLVER_STATUS_SUCCESS,
              "Xsytrs");
        CHECK(diff(mul(n, n, 2, M, X), B) < tol * 100, "%s Xsytrs", tn<T>().c_str());
        for (cublasDiagType_t dg : {CUBLAS_DIAG_NON_UNIT, CUBLAS_DIAG_UNIT}) {
            Mat<T> Tr = randm<T>(n, n);
            for (int64_t i = 0; i < n; ++i) Tr[i + i * n] += T(3);
            Mat<T> Ti = Tr;
            CHECK(cusolverDnXtrtri(H, CUBLAS_FILL_MODE_UPPER, dg, n, t, Ti.data(), n, bufD.data(), dev, bufH.data(), host, &info) == CUSOLVER_STATUS_SUCCESS &&
                      info == 0,
                  "Xtrtri");
            const bool unit = dg == CUBLAS_DIAG_UNIT;
            CHECK(diff(mul(n, n, n, tri(false, n, Tr, unit), tri(false, n, Ti, unit)), eye<T>(n)) < tol * 10, "%s Xtrtri diag %d", tn<T>().c_str(),
                  int(dg));
        }
    }
    cusolverDnDestroyParams(prm);
}

// ── mixed-precision iterative refinement ─────────────────────────────────────
template <class T> double backwardOk(idx n, idx nrhs, const Mat<T>& A, const Mat<T>& B, const Mat<T>& X) {   // max_j RNRM / (XNRM ANRM)
    double anrm = 0;
    for (idx i = 0; i < n; ++i) {
        double s = 0;
        for (idx j = 0; j < n; ++j) s += std::abs(A[i + j * n]);
        anrm = std::max(anrm, s);
    }
    double worst = 0;
    for (idx c = 0; c < nrhs; ++c) {
        double r = 0, x = 0;
        for (idx i = 0; i < n; ++i) {
            T s = 0;
            for (idx j = 0; j < n; ++j) s += A[i + j * n] * X[j + c * n];
            r = std::max(r, static_cast<double>(std::abs(B[i + c * n] - s)));
            x = std::max(x, static_cast<double>(std::abs(X[i + c * n])));
        }
        worst = std::max(worst, r / (x * anrm));
    }
    return worst;
}
template <class T> using IrsFn = cusolverStatus_t (*)(cusolverDnHandle_t, int, int, typename Api<T>::C*, int, int*, typename Api<T>::C*, int,
                                                      typename Api<T>::C*, int, void*, size_t, int*, int*);
template <class T> using IrsBs = cusolverStatus_t (*)(cusolverDnHandle_t, int, int, typename Api<T>::C*, int, int*, typename Api<T>::C*, int,
                                                      typename Api<T>::C*, int, void*, size_t*);
template <class T> void irsCase(const char* name, IrsBs<T> bs, IrsFn<T> fn, bool same) {
    const idx n = 40, nrhs = 2;
    Mat<T> M = randm<T>(n, n);
    for (idx i = 0; i < n; ++i) M[i + i * n] += T(static_cast<double>(n) / 4);
    Mat<T> A = M, B = randm<T>(n, nrhs), X(static_cast<size_t>(n * nrhs));
    size_t bytes = 0;
    CHECK(bs(H, n, nrhs, nullptr, n, nullptr, nullptr, n, nullptr, n, nullptr, &bytes) == CUSOLVER_STATUS_SUCCESS && bytes > 0, "%s bufferSize", name);
    std::vector<char> ws(bytes);
    std::vector<int> ipiv(n);
    int iter = -99, dinfo = -99;
    CHECK(fn(H, n, nrhs, P(A.data()), n, ipiv.data(), P(B.data()), n, P(X.data()), n, ws.data(), bytes, &iter, &dinfo) == CUSOLVER_STATUS_SUCCESS &&
              dinfo == 0,
          "%s", name);
    const double eps = std::numeric_limits<R_<T>>::epsilon() / 2;
    CHECK(backwardOk(n, nrhs, M, B, X) < std::sqrt(double(n)) * eps * 1.0001, "%s: backward error %g (iter %d)", name, backwardOk(n, nrhs, M, B, X),
          iter);
    CHECK(same ? iter >= 0 : iter > 0, "%s: refinement iterations %d", name, iter);
    CHECK(diff(A, M) == 0, "%s leaves A when it converges", name);
    CHECK(fn(H, n, nrhs, P(A.data()), n, ipiv.data(), P(B.data()), n, P(X.data()), n, ws.data(), bytes - 1, &iter, &dinfo) ==
              CUSOLVER_STATUS_INVALID_WORKSPACE,
          "%s small workspace", name);
    {   // dipiv: the pivots of the low-precision LU, those of P A = L U on a matrix that needs row interchanges
        const idx k = 12;
        Mat<T> G = randm<T>(k, k), Gf = G, Gb = randm<T>(k, 1), Gx(k), w(static_cast<size_t>(k * k));
        std::vector<int> ref(k), got(k, 0);
        int inf = -1;
        Api<T>::getrf(H, k, k, P(Gf.data()), k, P(w.data()), ref.data(), &inf);
        size_t kb = 0;
        bs(H, k, 1, nullptr, k, nullptr, nullptr, k, nullptr, k, nullptr, &kb);
        std::vector<char> kw(kb);
        fn(H, k, 1, P(G.data()), k, got.data(), P(Gb.data()), k, P(Gx.data()), k, kw.data(), kb, &iter, &dinfo);
        bool moved = false;
        for (idx i = 0; i < k; ++i) moved |= ref[i] != i + 1;
        CHECK(moved && got == ref, "%s dipiv: the LU's row interchanges (iter %d)", name, iter);
    }
}
// the low formats' resolution: 1 + 2^-9 is exact in half and TF32 (11 bits) but rounds to 1 in bfloat16 (8 bits),
// so on diag(1 + 2^-9) the half / TF32 factor solves exactly and bfloat16 needs refinement steps
void testIrsResolution() {
    const idx n = 4;
    auto run = [&](IrsBs<double> bs, IrsFn<double> fn, int e = 0) {
        const double v = std::ldexp(1.0 + std::ldexp(1.0, -9), e);
        Mat<double> A(static_cast<size_t>(n * n), 0.0), B(n, v), X(n);
        for (idx i = 0; i < n; ++i) A[i + i * n] = v;
        size_t bytes = 0;
        bs(H, n, 1, nullptr, n, nullptr, nullptr, n, nullptr, n, nullptr, &bytes);
        std::vector<char> ws(bytes);
        std::vector<int> ipiv(n);
        int iter = -99, dinfo = -99;
        fn(H, n, 1, A.data(), n, ipiv.data(), B.data(), n, X.data(), n, ws.data(), bytes, &iter, &dinfo);
        return iter;
    };
    const int h = run(cusolverDnDHgesv_bufferSize, cusolverDnDHgesv), x = run(cusolverDnDXgesv_bufferSize, cusolverDnDXgesv),
              b = run(cusolverDnDBgesv_bufferSize, cusolverDnDBgesv);
    CHECK(h >= 0 && x >= 0 && h < b && x < b, "IRS format resolution: half %d, tf32 %d, bf16 %d iterations", h, x, b);
    // 2^-20 (1 + 2^-9) is a half subnormal (4 significant bits left): no longer exact in half, still in TF32
    const int hs = run(cusolverDnDHgesv_bufferSize, cusolverDnDHgesv, -20), xs = run(cusolverDnDXgesv_bufferSize, cusolverDnDXgesv, -20);
    CHECK(hs > h && xs == x, "IRS half subnormals: half %d, tf32 %d iterations at 2^-20", hs, xs);
}
template <class T> void testIrsGels(const char* name,
                                    cusolverStatus_t (*bs)(cusolverDnHandle_t, int, int, int, typename Api<T>::C*, int, typename Api<T>::C*, int,
                                                           typename Api<T>::C*, int, void*, size_t*),
                                    cusolverStatus_t (*fn)(cusolverDnHandle_t, int, int, int, typename Api<T>::C*, int, typename Api<T>::C*, int,
                                                           typename Api<T>::C*, int, void*, size_t, int*, int*)) {
    const idx m = 30, n = 12;
    Mat<T> M = randm<T>(m, n), A = M, B = randm<T>(m, 1), X(n);
    size_t bytes = 0;
    bs(H, m, n, 1, nullptr, m, nullptr, m, nullptr, n, nullptr, &bytes);
    std::vector<char> ws(bytes);
    int iter = -99, dinfo = -99;
    CHECK(fn(H, m, n, 1, P(A.data()), m, P(B.data()), m, P(X.data()), n, ws.data(), bytes, &iter, &dinfo) == CUSOLVER_STATUS_SUCCESS && dinfo == 0, "%s",
          name);
    // the least-squares solution: A^H (B - A X) = 0
    Mat<T> r = B;
    for (idx j = 0; j < n; ++j)
        for (idx i = 0; i < m; ++i) r[i] -= M[i + j * m] * X[j];
    double g = 0;
    for (idx j = 0; j < n; ++j) {
        T s = 0;
        for (idx i = 0; i < m; ++i) s += cj(M[i + j * m]) * r[i];
        g = std::max(g, static_cast<double>(std::abs(s)));
    }
    CHECK(g < tolOf<T>() * 10, "%s: normal-equation residual %g (iter %d)", name, g, iter);
    CHECK(fn(H, n, m, 1, P(A.data()), m, P(B.data()), m, P(X.data()), n, ws.data(), bytes, &iter, &dinfo) == CUSOLVER_STATUS_INVALID_VALUE && dinfo == -2,
          "%s n > m", name);
}
void testIrs() {
    testIrsResolution();
    irsCase<double>("DDgesv", cusolverDnDDgesv_bufferSize, cusolverDnDDgesv, true);
    irsCase<double>("DSgesv", cusolverDnDSgesv_bufferSize, cusolverDnDSgesv, false);
    irsCase<double>("DHgesv", cusolverDnDHgesv_bufferSize, cusolverDnDHgesv, false);
    irsCase<double>("DBgesv", cusolverDnDBgesv_bufferSize, cusolverDnDBgesv, false);
    irsCase<double>("DXgesv", cusolverDnDXgesv_bufferSize, cusolverDnDXgesv, false);
    irsCase<float>("SSgesv", cusolverDnSSgesv_bufferSize, cusolverDnSSgesv, true);
    irsCase<float>("SHgesv", cusolverDnSHgesv_bufferSize, cusolverDnSHgesv, false);
    irsCase<float>("SBgesv", cusolverDnSBgesv_bufferSize, cusolverDnSBgesv, false);
    irsCase<float>("SXgesv", cusolverDnSXgesv_bufferSize, cusolverDnSXgesv, false);
    irsCase<std::complex<double>>("ZZgesv", cusolverDnZZgesv_bufferSize, cusolverDnZZgesv, true);
    irsCase<std::complex<double>>("ZCgesv", cusolverDnZCgesv_bufferSize, cusolverDnZCgesv, false);
    irsCase<std::complex<double>>("ZKgesv", cusolverDnZKgesv_bufferSize, cusolverDnZKgesv, false);
    irsCase<std::complex<double>>("ZEgesv", cusolverDnZEgesv_bufferSize, cusolverDnZEgesv, false);
    irsCase<std::complex<double>>("ZYgesv", cusolverDnZYgesv_bufferSize, cusolverDnZYgesv, false);
    irsCase<std::complex<float>>("CCgesv", cusolverDnCCgesv_bufferSize, cusolverDnCCgesv, true);
    irsCase<std::complex<float>>("CKgesv", cusolverDnCKgesv_bufferSize, cusolverDnCKgesv, false);
    irsCase<std::complex<float>>("CEgesv", cusolverDnCEgesv_bufferSize, cusolverDnCEgesv, false);
    irsCase<std::complex<float>>("CYgesv", cusolverDnCYgesv_bufferSize, cusolverDnCYgesv, false);
    testIrsGels<double>("DDgels", cusolverDnDDgels_bufferSize, cusolverDnDDgels);
    testIrsGels<double>("DSgels", cusolverDnDSgels_bufferSize, cusolverDnDSgels);
    testIrsGels<double>("DHgels", cusolverDnDHgels_bufferSize, cusolverDnDHgels);
    testIrsGels<double>("DBgels", cusolverDnDBgels_bufferSize, cusolverDnDBgels);
    testIrsGels<double>("DXgels", cusolverDnDXgels_bufferSize, cusolverDnDXgels);
    testIrsGels<float>("SSgels", cusolverDnSSgels_bufferSize, cusolverDnSSgels);
    testIrsGels<float>("SHgels", cusolverDnSHgels_bufferSize, cusolverDnSHgels);
    testIrsGels<float>("SBgels", cusolverDnSBgels_bufferSize, cusolverDnSBgels);
    testIrsGels<float>("SXgels", cusolverDnSXgels_bufferSize, cusolverDnSXgels);
    testIrsGels<std::complex<double>>("ZZgels", cusolverDnZZgels_bufferSize, cusolverDnZZgels);
    testIrsGels<std::complex<double>>("ZCgels", cusolverDnZCgels_bufferSize, cusolverDnZCgels);
    testIrsGels<std::complex<double>>("ZKgels", cusolverDnZKgels_bufferSize, cusolverDnZKgels);
    testIrsGels<std::complex<double>>("ZEgels", cusolverDnZEgels_bufferSize, cusolverDnZEgels);
    testIrsGels<std::complex<double>>("ZYgels", cusolverDnZYgels_bufferSize, cusolverDnZYgels);
    testIrsGels<std::complex<float>>("CCgels", cusolverDnCCgels_bufferSize, cusolverDnCCgels);
    testIrsGels<std::complex<float>>("CKgels", cusolverDnCKgels_bufferSize, cusolverDnCKgels);
    testIrsGels<std::complex<float>>("CEgels", cusolverDnCEgels_bufferSize, cusolverDnCEgels);
    testIrsGels<std::complex<float>>("CYgels", cusolverDnCYgels_bufferSize, cusolverDnCYgels);
    {   // singular: the fallback factors A in the main precision, dinfo = the zero U(i,i)
        const idx n = 6;
        Mat<double> A = randm<double>(n, n), B = randm<double>(n, 1), X(n);
        for (idx i = 0; i < n; ++i) A[i + 3 * n] = 0;
        size_t bytes = 0;
        cusolverDnDHgesv_bufferSize(H, n, 1, nullptr, n, nullptr, nullptr, n, nullptr, n, nullptr, &bytes);
        std::vector<char> ws(bytes);
        std::vector<int> ipiv(n);
        int iter = 0, dinfo = 0;
        cusolverDnDHgesv(H, n, 1, A.data(), n, ipiv.data(), B.data(), n, X.data(), n, ws.data(), bytes, &iter, &dinfo);
        CHECK(iter < 0 && dinfo == 4, "DHgesv singular: iter %d dinfo %d", iter, dinfo);
        // half's range: an entry past 65504 overflows (-2), and the fallback still solves
        Mat<double> Big = randm<double>(n, n);
        for (idx i = 0; i < n; ++i) Big[i + i * n] = 1e6;
        Mat<double> Bc = Big;
        cusolverDnDHgesv(H, n, 1, Bc.data(), n, ipiv.data(), B.data(), n, X.data(), n, ws.data(), bytes, &iter, &dinfo);
        CHECK(iter == -2 && dinfo == 0 && backwardOk(n, 1, Big, B, X) < 1e-14, "DHgesv overflow: iter %d", iter);
    }
    // IRSX: every refinement solver and lowest precision, the infos and residual history
    cusolverDnIRSParams_t prm;
    cusolverDnIRSInfos_t inf;
    cusolverDnIRSParamsCreate(&prm);
    const idx n = 30;
    Mat<double> M = randm<double>(n, n);
    for (idx i = 0; i < n; ++i) M[i + i * n] += 6;
    Mat<double> B = randm<double>(n, 1), X(n), A = M;
    int niters = 0, dinfo = 0;
    size_t bytes = 0;
    CHECK(cusolverDnIRSXgesv_bufferSize(H, prm, n, 1, &bytes) == CUSOLVER_STATUS_IRS_PARAMS_INVALID_PREC, "IRSX precisions not set");
    cusolverDnIRSParamsSetSolverPrecisions(prm, CUSOLVER_R_64F, CUSOLVER_R_16F);
    CHECK(cusolverDnIRSXgesv_bufferSize(H, prm, n, 1, &bytes) == CUSOLVER_STATUS_IRS_PARAMS_INVALID_REFINE, "IRSX refinement not set");
    cusolverDnIRSParamsSetSolverLowestPrecision(prm, CUSOLVER_C_32F);
    cusolverDnIRSParamsSetRefinementSolver(prm, CUSOLVER_IRS_REFINE_CLASSICAL);
    CHECK(cusolverDnIRSXgesv_bufferSize(H, prm, n, 1, &bytes) == CUSOLVER_STATUS_IRS_PARAMS_INVALID_PREC, "IRSX real main, complex lowest");
    for (cusolverPrecType_t low : {CUSOLVER_R_64F, CUSOLVER_R_32F, CUSOLVER_R_16F, CUSOLVER_R_16BF, CUSOLVER_R_TF32})
        for (cusolverIRSRefinement_t ref : {CUSOLVER_IRS_REFINE_CLASSICAL, CUSOLVER_IRS_REFINE_GMRES, CUSOLVER_IRS_REFINE_CLASSICAL_GMRES,
                                            CUSOLVER_IRS_REFINE_GMRES_GMRES, CUSOLVER_IRS_REFINE_GMRES_NOPCOND}) {
            cusolverDnIRSParamsSetSolverPrecisions(prm, CUSOLVER_R_64F, low);
            cusolverDnIRSParamsSetRefinementSolver(prm, ref);
            cusolverDnIRSInfosCreate(&inf);
            cusolverDnIRSInfosRequestResidual(inf);
            cusolverDnIRSXgesv_bufferSize(H, prm, n, 1, &bytes);
            std::vector<char> ws(bytes);
            A = M;
            CHECK(cusolverDnIRSXgesv(H, prm, inf, n, 1, A.data(), n, B.data(), n, X.data(), n, ws.data(), bytes, &niters, &dinfo) == CUSOLVER_STATUS_SUCCESS &&
                      dinfo == 0,
                  "IRSXgesv");
            int ni = -9, outer = -9, mi = -9;
            cusolverDnIRSInfosGetNiters(inf, &ni);
            cusolverDnIRSInfosGetOuterNiters(inf, &outer);
            cusolverDnIRSInfosGetMaxIters(inf, &mi);
            void* hist = nullptr;
            CHECK(cusolverDnIRSInfosGetResidualHistory(inf, &hist) == CUSOLVER_STATUS_SUCCESS && hist, "residual history");
            const double* h = static_cast<const double*>(hist);
            const bool twoLevel = ref == CUSOLVER_IRS_REFINE_CLASSICAL_GMRES || ref == CUSOLVER_IRS_REFINE_GMRES_GMRES;
            const bool histOk = h[0] == 0 && h[mi + 1] > 0 && (outer == 0 || h[outer] == ni) && (outer == 0 || h[mi + 1 + outer] < h[mi + 1]);
            CHECK(backwardOk(n, 1, M, B, X) < std::sqrt(double(n)) * 1.2e-16 && ni == niters && mi == 50 && (twoLevel ? outer <= ni : outer == ni) && histOk,
                  "IRSXgesv lowest %d refine %d: niters %d outer %d, backward %g", int(low), int(ref), niters, outer, backwardOk(n, 1, M, B, X));
            cusolverDnIRSInfosDestroy(inf);
        }
    // GMRES takes one right-hand side
    cusolverDnIRSParamsSetRefinementSolver(prm, CUSOLVER_IRS_REFINE_GMRES);
    CHECK(cusolverDnIRSXgesv_bufferSize(H, prm, n, 2, &bytes) == CUSOLVER_STATUS_IRS_NRHS_NOT_SUPPORTED_FOR_REFINE_GMRES, "GMRES nrhs 2");
    // fallback disabled and an unreachable tolerance: OUT_OF_RANGE, niters = -maxIters
    cusolverDnIRSParamsSetRefinementSolver(prm, CUSOLVER_IRS_REFINE_CLASSICAL);
    cusolverDnIRSParamsSetSolverPrecisions(prm, CUSOLVER_R_64F, CUSOLVER_R_16F);
    cusolverDnIRSParamsSetTol(prm, 1e-40);
    cusolverDnIRSParamsSetMaxIters(prm, 7);
    cusolverDnIRSParamsDisableFallback(prm);
    int mx = 0;
    cusolverDnIRSParamsGetMaxIters(prm, &mx);
    CHECK(mx == 7, "IRSParamsGetMaxIters");
    CHECK(cusolverDnIRSParamsSetMaxItersInner(prm, 8) == CUSOLVER_STATUS_IRS_PARAMS_INVALID, "inner > max");
    cusolverDnIRSInfosCreate(&inf);
    cusolverDnIRSXgesv_bufferSize(H, prm, n, 1, &bytes);
    std::vector<char> ws(bytes);
    A = M;
    CHECK(cusolverDnIRSXgesv(H, prm, inf, n, 1, A.data(), n, B.data(), n, X.data(), n, ws.data(), bytes, &niters, &dinfo) == CUSOLVER_STATUS_IRS_OUT_OF_RANGE &&
              niters == -7,
          "IRSX without fallback: niters %d", niters);
    void* hist = nullptr;
    CHECK(cusolverDnIRSInfosGetResidualHistory(inf, &hist) == CUSOLVER_STATUS_INVALID_VALUE, "no residual history unless requested");
    CHECK(cusolverDnIRSParamsDestroy(prm) == CUSOLVER_STATUS_IRS_INFOS_NOT_DESTROYED, "params with live infos");
    cusolverDnIRSInfosDestroy(inf);
    // gels through IRSX, complex single main with tf32
    CHECK(cusolverDnIRSParamsSetSolverMainPrecision(prm, CUSOLVER_C_32F) == CUSOLVER_STATUS_SUCCESS &&
              cusolverDnIRSParamsSetSolverLowestPrecision(prm, CUSOLVER_C_TF32) == CUSOLVER_STATUS_SUCCESS &&
              cusolverDnIRSParamsSetTolInner(prm, 1e-2) == CUSOLVER_STATUS_SUCCESS &&
              cusolverDnIRSParamsSetTolInner(nullptr, 1e-2) == CUSOLVER_STATUS_IRS_PARAMS_NOT_INITIALIZED &&
              cusolverDnIRSParamsSetSolverMainPrecision(nullptr, CUSOLVER_C_32F) == CUSOLVER_STATUS_IRS_PARAMS_NOT_INITIALIZED,
          "IRS main / lowest precision and inner tolerance setters");
    cusolverDnIRSParamsSetTol(prm, 0);
    cusolverDnIRSParamsSetMaxIters(prm, 50);
    cusolverDnIRSParamsEnableFallback(prm);
    cusolverDnIRSInfosCreate(&inf);
    const idx gm = 20, gn = 8;
    using CF = std::complex<float>;
    Mat<CF> G = randm<CF>(gm, gn), Gc = G, GB = randm<CF>(gm, 1), GX(gn);
    CHECK(cusolverDnIRSXgels_bufferSize(H, prm, gm, gn, 1, &bytes) == CUSOLVER_STATUS_SUCCESS, "IRSXgels bs");
    std::vector<char> ws2(bytes);
    CHECK(cusolverDnIRSXgels(H, prm, inf, gm, gn, 1, Gc.data(), gm, GB.data(), gm, GX.data(), gn, ws2.data(), bytes, &niters, &dinfo) == CUSOLVER_STATUS_SUCCESS,
          "IRSXgels");
    double g = 0;
    for (idx j = 0; j < gn; ++j) {
        CF s = 0;
        for (idx i = 0; i < gm; ++i) {
            CF r = GB[i];
            for (idx k = 0; k < gn; ++k) r -= G[i + k * gm] * GX[k];
            s += std::conj(G[i + j * gm]) * r;
        }
        g = std::max(g, static_cast<double>(std::abs(s)));
    }
    CHECK(g < 1e-3, "IRSXgels: normal-equation residual %g", g);
    cusolverDnIRSInfosDestroy(inf);
    CHECK(cusolverDnIRSParamsDestroy(prm) == CUSOLVER_STATUS_SUCCESS, "IRSParamsDestroy");
    CHECK(cusolverDnIRSParamsDestroy(nullptr) == CUSOLVER_STATUS_IRS_PARAMS_NOT_INITIALIZED, "NULL params");
    CHECK(cusolverDnIRSInfosGetNiters(nullptr, &niters) == CUSOLVER_STATUS_IRS_INFOS_NOT_INITIALIZED, "NULL infos");
}

// ── handle, params, logger, version ──────────────────────────────────────────
static std::vector<std::string> g_log;
static void logCb(int level, const char* fn, const char* msg) { g_log.push_back(std::to_string(level) + ":" + fn + ":" + msg); }
void testHandle() {
    cudaStream_t s = reinterpret_cast<cudaStream_t>(0x1234), got = nullptr;
    CHECK(cusolverDnSetStream(H, s) == CUSOLVER_STATUS_SUCCESS && cusolverDnGetStream(H, &got) == CUSOLVER_STATUS_SUCCESS && got == s, "stream");
    cusolverDnSetStream(H, nullptr);
    cusolverMathMode_t mm;
    cusolverDnGetMathMode(H, &mm);
    CHECK(mm == CUSOLVER_DEFAULT_MATH, "default math mode");
    cusolverDnSetMathMode(H, CUSOLVER_FP32_EMULATED_BF16X9_MATH);
    cusolverDnGetMathMode(H, &mm);
    CHECK(mm == CUSOLVER_FP32_EMULATED_BF16X9_MATH && cusolverDnSetMathMode(H, cusolverMathMode_t(9)) == CUSOLVER_STATUS_INVALID_VALUE, "math mode");
    cusolverDnSetMathMode(H, CUSOLVER_DEFAULT_MATH);
    cusolverDeterministicMode_t dm;
    cusolverDnGetDeterministicMode(H, &dm);
    CHECK(dm == CUSOLVER_DETERMINISTIC_RESULTS, "deterministic by default");
    CHECK(cusolverDnSetDeterministicMode(H, CUSOLVER_ALLOW_NON_DETERMINISTIC_RESULTS) == CUSOLVER_STATUS_SUCCESS &&
              cusolverDnGetDeterministicMode(H, &dm) == CUSOLVER_STATUS_SUCCESS && dm == CUSOLVER_ALLOW_NON_DETERMINISTIC_RESULTS &&
              cusolverDnSetDeterministicMode(H, cusolverDeterministicMode_t(7)) == CUSOLVER_STATUS_INVALID_VALUE,
          "deterministic mode");
    cusolverDnSetDeterministicMode(H, CUSOLVER_DETERMINISTIC_RESULTS);
    cudaEmulationStrategy_t es;
    cusolverDnSetEmulationStrategy(H, CUDA_EMULATION_STRATEGY_EAGER);
    cusolverDnGetEmulationStrategy(H, &es);
    CHECK(es == CUDA_EMULATION_STRATEGY_EAGER, "emulation strategy");
    cusolverDnParams_t prm;
    cusolverDnCreateParams(&prm);
    CHECK(cusolverDnSetAdvOptions(prm, CUSOLVERDN_GETRF, CUSOLVER_ALG_1) == CUSOLVER_STATUS_SUCCESS &&
              cusolverDnSetAdvOptions(prm, CUSOLVERDN_POTRF, CUSOLVER_ALG_1) == CUSOLVER_STATUS_INVALID_VALUE &&
              cusolverDnSetAdvOptions(prm, CUSOLVERDN_SYEVBATCHED, CUSOLVER_ALG_1) == CUSOLVER_STATUS_SUCCESS &&
              cusolverDnSetAdvOptions(prm, CUSOLVERDN_GETRF, CUSOLVER_ALG_2) == CUSOLVER_STATUS_INVALID_VALUE,
          "SetAdvOptions combinations");
    cusolverDnDestroyParams(prm);
    int v = 0, mj = -1, mn = -1, pl = -1;
    cusolverGetVersion(&v);
    cusolverGetProperty(MAJOR_VERSION, &mj);
    cusolverGetProperty(MINOR_VERSION, &mn);
    cusolverGetProperty(PATCH_LEVEL, &pl);
    CHECK(v == CUSOLVER_VERSION && v == mj * 1000 + mn * 100 + pl && mj == CUSOLVER_VER_MAJOR, "version %d", v);
    // logger: API trace (level 5) lines through the callback; errors at level 1
    cusolverDnLoggerSetCallback(logCb);
    CHECK(cusolverDnLoggerSetLevel(6) == CUSOLVER_STATUS_INVALID_VALUE, "log level range");
    cusolverDnLoggerSetLevel(5);
    Mat<double> A = hpd<double>(3);
    int info;
    cusolverDnDpotrf(H, CUBLAS_FILL_MODE_LOWER, 3, A.data(), 3, nullptr, 0, &info);
    cusolverDnDpotrf(H, cublasFillMode_t(9), 3, A.data(), 3, nullptr, 0, &info);
    cusolverDnLoggerSetLevel(0);
    cusolverDnDpotrf(H, CUBLAS_FILL_MODE_LOWER, 3, A.data(), 3, nullptr, 0, &info);
    CHECK(g_log.size() == 3 && g_log[0] == "5:cusolverDnDpotrf:status=0" && g_log[1] == "5:cusolverDnDpotrf:status=3" &&
              g_log[2].rfind("1:cusolverDnDpotrf:", 0) == 0,
          "logger lines (%zu)", g_log.size());
    // a caller's FILE, then a file the library opens (%i -> the process id); the callback takes precedence, so clear it
    cusolverDnLoggerSetCallback(nullptr);
    if (FILE* f = std::tmpfile()) {
        cusolverDnLoggerSetFile(f);
        cusolverDnLoggerSetLevel(5);
        cusolverDnDpotrf(H, CUBLAS_FILL_MODE_LOWER, 3, A.data(), 3, nullptr, 0, &info);
        cusolverDnLoggerSetLevel(0);
        std::rewind(f);
        char line[512] = {};
        CHECK(std::fgets(line, sizeof line, f) && std::strstr(line, "[cusolverDn][") == line && std::strstr(line, "[Api][cusolverDnDpotrf] status=0"),
              "logger SetFile line: %s", line);
        cusolverDnLoggerSetFile(nullptr);
        std::fclose(f);
    }
    CHECK(cusolverDnLoggerOpenFile(nullptr) == CUSOLVER_STATUS_INVALID_VALUE, "OpenFile(NULL)");
    CHECK(cusolverDnLoggerOpenFile("cusolverdn_test_%i.log") == CUSOLVER_STATUS_SUCCESS, "OpenFile");
    cusolverDnLoggerSetLevel(1);
    cusolverDnDpotrf(H, cublasFillMode_t(9), 3, A.data(), 3, nullptr, 0, &info);
    cusolverDnLoggerSetLevel(0);
    cusolverDnLoggerSetFile(nullptr);   // closes the library's file
    const std::string logName = "cusolverdn_test_" + std::to_string(static_cast<long>(TEST_PID())) + ".log";
    if (FILE* f = std::fopen(logName.c_str(), "r")) {
        char line[512] = {};
        CHECK(std::fgets(line, sizeof line, f) && std::strstr(line, "[Error][cusolverDnDpotrf] failed with status 3"), "logger OpenFile line: %s", line);
        std::fclose(f);
        std::remove(logName.c_str());
    } else {
        CHECK(false, "logger OpenFile: %s not written", logName.c_str());
    }
    cusolverDnLoggerSetCallback(logCb);
    cusolverDnLoggerSetMask(16);
    cusolverDnLoggerForceDisable();
    cusolverDnDpotrf(H, CUBLAS_FILL_MODE_LOWER, 3, A.data(), 3, nullptr, 0, &info);
    CHECK(g_log.size() == 3, "ForceDisable");
    cusolverDnLoggerSetMask(0);
    CHECK(cusolverDnDestroy(nullptr) == CUSOLVER_STATUS_NOT_INITIALIZED, "Destroy(NULL)");
}

// every legacy _bufferSize: valid arguments give a positive size, a NULL handle NOT_INITIALIZED, a short lda
// INVALID_VALUE; the routine then runs with exactly that size
template <class T> void testBufferSizes() {
    using A = Api<T>;
    using R = R_<T>;
    const idx n = 6;
    const int bt = 2;
    Mat<T> M = hpd<T>(n), Bm = hpd<T>(n), tau(static_cast<size_t>(n)), C = randm<T>(n, n);
    std::vector<R> w(static_cast<size_t>(n)), d(static_cast<size_t>(n)), e(static_cast<size_t>(n));
    std::vector<int> ipiv(static_cast<size_t>(n));
    syevjInfo_t sj;
    gesvdjInfo_t gj;
    cusolverDnCreateSyevjInfo(&sj);
    cusolverDnCreateGesvdjInfo(&gj);
    int meig = 0;
    const auto lo = CUBLAS_FILL_MODE_LOWER;
    const auto V = CUSOLVER_EIG_MODE_VECTOR;
    const auto I1 = CUSOLVER_EIG_TYPE_1;
    const auto ALL = CUSOLVER_EIG_RANGE_ALL;
    const auto L = CUBLAS_SIDE_LEFT;
    const cublasOperation_t N = CUBLAS_OP_N;
    struct Case {
        const char* name;
        std::function<cusolverStatus_t(cusolverDnHandle_t, idx, int*)> q;   // (handle, lda, lwork)
    };
    T* a = M.data();
    const Case cases[] = {
        {"potri", [&](cusolverDnHandle_t h, idx ld, int* l) { return A::potri_bs(h, lo, n, P(a), ld, l); }},
        {"lauum", [&](cusolverDnHandle_t h, idx ld, int* l) { return A::lauum_bs(h, lo, n, P(a), ld, l); }},
        {"geqrf", [&](cusolverDnHandle_t h, idx ld, int* l) { return A::geqrf_bs(h, n, n, P(a), ld, l); }},
        {"orgqr", [&](cusolverDnHandle_t h, idx ld, int* l) { return A::orgqr_bs(h, n, n, n, P(a), ld, P(tau.data()), l); }},
        {"ormqr", [&](cusolverDnHandle_t h, idx ld, int* l) { return A::ormqr_bs(h, L, N, n, n, n, P(a), ld, P(tau.data()), P(C.data()), n, l); }},
        {"sytrf", [&](cusolverDnHandle_t h, idx ld, int* l) { return A::sytrf_bs(h, n, P(a), ld, l); }},
        {"sytri", [&](cusolverDnHandle_t h, idx ld, int* l) { return A::sytri_bs(h, lo, n, P(a), ld, ipiv.data(), l); }},
        {"orgbr", [&](cusolverDnHandle_t h, idx ld, int* l) { return A::orgbr_bs(h, L, n, n, n, P(a), ld, P(tau.data()), l); }},
        {"sytrd", [&](cusolverDnHandle_t h, idx ld, int* l) { return A::sytrd_bs(h, lo, n, P(a), ld, d.data(), e.data(), P(tau.data()), l); }},
        {"orgtr", [&](cusolverDnHandle_t h, idx ld, int* l) { return A::orgtr_bs(h, lo, n, P(a), ld, P(tau.data()), l); }},
        {"ormtr", [&](cusolverDnHandle_t h, idx ld, int* l) { return A::ormtr_bs(h, L, lo, N, n, n, P(a), ld, P(tau.data()), P(C.data()), n, l); }},
        {"syevdx", [&](cusolverDnHandle_t h, idx ld, int* l) { return A::syevdx_bs(h, V, ALL, lo, n, P(a), ld, R(0), R(0), 0, 0, &meig, w.data(), l); }},
        {"sygvd", [&](cusolverDnHandle_t h, idx ld, int* l) { return A::sygvd_bs(h, I1, V, lo, n, P(a), ld, P(Bm.data()), n, w.data(), l); }},
        {"sygvdx", [&](cusolverDnHandle_t h, idx ld, int* l) {
             return A::sygvdx_bs(h, I1, V, ALL, lo, n, P(a), ld, P(Bm.data()), n, R(0), R(0), 0, 0, &meig, w.data(), l);
         }},
        {"syevj", [&](cusolverDnHandle_t h, idx ld, int* l) { return A::syevj_bs(h, V, lo, n, P(a), ld, w.data(), l, sj); }},
        {"syevjBatched", [&](cusolverDnHandle_t h, idx ld, int* l) { return A::syevjBatched_bs(h, V, lo, n, P(a), ld, w.data(), l, sj, 1); }},
        {"sygvj", [&](cusolverDnHandle_t h, idx ld, int* l) { return A::sygvj_bs(h, I1, V, lo, n, P(a), ld, P(Bm.data()), n, w.data(), l, sj); }},
        {"gesvdj", [&](cusolverDnHandle_t h, idx ld, int* l) {
             return A::gesvdj_bs(h, V, 0, n, n, P(a), ld, w.data(), P(C.data()), n, P(C.data()), n, l, gj);
         }},
        {"gesvdjBatched", [&](cusolverDnHandle_t h, idx ld, int* l) {
             return A::gesvdjBatched_bs(h, V, n, n, P(a), ld, w.data(), P(C.data()), n, P(C.data()), n, l, gj, bt);
         }},
        {"gesvda", [&](cusolverDnHandle_t h, idx ld, int* l) {
             return A::gesvda_bs(h, V, n, n, n, P(a), ld, n * n, w.data(), n, P(C.data()), n, n * n, P(C.data()), n, n * n, l, 1);
         }},
    };
    for (const Case& c : cases) {
        int lw = -1, lw2 = -1;
        CHECK(c.q(H, n, &lw) == CUSOLVER_STATUS_SUCCESS && lw >= 1, "%s %s_bufferSize (%d)", tn<T>().c_str(), c.name, lw);
        CHECK(c.q(nullptr, n, &lw2) == CUSOLVER_STATUS_NOT_INITIALIZED, "%s %s_bufferSize NULL handle", tn<T>().c_str(), c.name);
        CHECK(c.q(H, n - 1, &lw2) == CUSOLVER_STATUS_INVALID_VALUE, "%s %s_bufferSize lda < n", tn<T>().c_str(), c.name);
    }
    int lw = -1;
    CHECK(A::gebrd_bs(H, n, n, &lw) == CUSOLVER_STATUS_SUCCESS && lw >= 1 && A::gebrd_bs(H, n, n + 1, &lw) == CUSOLVER_STATUS_INVALID_VALUE,
          "%s gebrd_bufferSize", tn<T>().c_str());
    CHECK(A::gesvd_bs(H, n, n, &lw) == CUSOLVER_STATUS_SUCCESS && lw >= 1 && A::gesvd_bs(nullptr, n, n, &lw) == CUSOLVER_STATUS_NOT_INITIALIZED,
          "%s gesvd_bufferSize", tn<T>().c_str());
    {   // the queried sizes are enough: Cholesky inverse, sytrf/sytri and syevj with exactly lwork
        Mat<T> F = M;
        int info = -1;
        A::potrf(H, lo, n, P(F.data()), n, nullptr, 0, &info);
        A::potri_bs(H, lo, n, P(F.data()), n, &lw);
        Mat<T> work(static_cast<size_t>(lw));
        CHECK(A::potri(H, lo, n, P(F.data()), n, P(work.data()), lw, &info) == CUSOLVER_STATUS_SUCCESS && info == 0, "%s potri with its lwork",
              tn<T>().c_str());
        Mat<T> G = M;
        A::syevj_bs(H, V, lo, n, P(G.data()), n, w.data(), &lw, sj);
        work.assign(static_cast<size_t>(lw), T(0));
        CHECK(A::syevj(H, V, lo, n, P(G.data()), n, w.data(), P(work.data()), lw, &info, sj) == CUSOLVER_STATUS_SUCCESS && info == 0,
              "%s syevj with its lwork", tn<T>().c_str());
    }
    cusolverDnDestroySyevjInfo(sj);
    cusolverDnDestroyGesvdjInfo(gj);
}

// the X API's size queries
template <class T> void testXBufferSizes() {
    using R = R_<T>;
    const cudaDataType t = Api<T>::type, rt = Api<R>::type;
    cusolverDnParams_t prm;
    cusolverDnCreateParams(&prm);
    const int64_t n = 6;
    Mat<T> A = hpd<T>(n), tau(static_cast<size_t>(n)), U(static_cast<size_t>(n * n)), Vt(static_cast<size_t>(n * n));
    std::vector<R> w(static_cast<size_t>(n));
    std::vector<int64_t> ipiv(static_cast<size_t>(n));
    R vl = 0, vu = 0;
    int64_t meig = 0;
    struct Case {
        const char* name;
        std::function<cusolverStatus_t(cusolverDnHandle_t, int64_t, size_t*, size_t*)> q;
    };
    const auto lo = CUBLAS_FILL_MODE_LOWER;
    const auto V = CUSOLVER_EIG_MODE_VECTOR;
    const Case cases[] = {
        {"Xgeqrf", [&](cusolverDnHandle_t h, int64_t ld, size_t* d, size_t* o) { return cusolverDnXgeqrf_bufferSize(h, prm, n, n, t, A.data(), ld, t, tau.data(), t, d, o); }},
        {"Xtrtri", [&](cusolverDnHandle_t h, int64_t ld, size_t* d, size_t* o) {
             return cusolverDnXtrtri_bufferSize(h, lo, CUBLAS_DIAG_NON_UNIT, n, t, A.data(), ld, d, o);
         }},
        {"Xsytrs", [&](cusolverDnHandle_t h, int64_t ld, size_t* d, size_t* o) {
             return cusolverDnXsytrs_bufferSize(h, lo, n, 1, t, A.data(), ld, ipiv.data(), t, U.data(), n, d, o);
         }},
        {"Xsyevd", [&](cusolverDnHandle_t h, int64_t ld, size_t* d, size_t* o) { return cusolverDnXsyevd_bufferSize(h, prm, V, lo, n, t, A.data(), ld, rt, w.data(), t, d, o); }},
        {"Xsyevdx", [&](cusolverDnHandle_t h, int64_t ld, size_t* d, size_t* o) {
             return cusolverDnXsyevdx_bufferSize(h, prm, V, CUSOLVER_EIG_RANGE_ALL, lo, n, t, A.data(), ld, &vl, &vu, 0, 0, &meig, rt, w.data(), t, d, o);
         }},
        {"XsyevBatched", [&](cusolverDnHandle_t h, int64_t ld, size_t* d, size_t* o) {
             return cusolverDnXsyevBatched_bufferSize(h, prm, V, lo, n, t, A.data(), ld, rt, w.data(), t, d, o, 1);
         }},
        {"Xgesvd", [&](cusolverDnHandle_t h, int64_t ld, size_t* d, size_t* o) {
             return cusolverDnXgesvd_bufferSize(h, prm, 'A', 'A', n, n, t, A.data(), ld, rt, w.data(), t, U.data(), n, t, Vt.data(), n, t, d, o);
         }},
        {"Xgesvdp", [&](cusolverDnHandle_t h, int64_t ld, size_t* d, size_t* o) {
             return cusolverDnXgesvdp_bufferSize(h, prm, V, 0, n, n, t, A.data(), ld, rt, w.data(), t, U.data(), n, t, Vt.data(), n, t, d, o);
         }},
        {"Xgesvdr", [&](cusolverDnHandle_t h, int64_t ld, size_t* d, size_t* o) {
             return cusolverDnXgesvdr_bufferSize(h, prm, 'S', 'S', n, n, 3, 2, 2, t, A.data(), ld, rt, w.data(), t, U.data(), n, t, Vt.data(), n, t, d, o);
         }},
        {"Xlarft", [&](cusolverDnHandle_t h, int64_t ld, size_t* d, size_t* o) {
             return cusolverDnXlarft_bufferSize(h, prm, CUBLAS_DIRECT_FORWARD, CUBLAS_STOREV_COLUMNWISE, n, 3, t, A.data(), ld, t, tau.data(), t,
                                                U.data(), 3, t, d, o);
         }},
    };
    for (const Case& c : cases) {
        size_t d = 12345, o = 12345;
        CHECK(c.q(H, n, &d, &o) == CUSOLVER_STATUS_SUCCESS && d != 12345 && o != 12345, "%s %s_bufferSize", tn<T>().c_str(), c.name);
        CHECK(c.q(nullptr, n, &d, &o) == CUSOLVER_STATUS_NOT_INITIALIZED, "%s %s_bufferSize NULL handle", tn<T>().c_str(), c.name);
        CHECK(c.q(H, n - 1, &d, &o) == CUSOLVER_STATUS_INVALID_VALUE, "%s %s_bufferSize lda < n", tn<T>().c_str(), c.name);
    }
    cusolverDnDestroyParams(prm);
}

// Jacobi options: with sorting off an already-diagonal input keeps its order; with it on, W ascends and S descends
template <class T> void testJacobiOptions() {
    using A = Api<T>;
    using R = R_<T>;
    const idx n = 3;
    const R dg[3] = {3, 1, 2};
    Mat<T> D(static_cast<size_t>(n * n), T(0)), work(256);
    std::vector<R> w(static_cast<size_t>(n));
    int info = -1;
    syevjInfo_t sj;
    cusolverDnCreateSyevjInfo(&sj);
    for (int sort = 0; sort < 2; ++sort) {
        for (idx i = 0; i < n; ++i) D[i + i * n] = T(dg[i]);
        CHECK(cusolverDnXsyevjSetSortEig(sj, sort) == CUSOLVER_STATUS_SUCCESS, "XsyevjSetSortEig");
        A::syevj(H, CUSOLVER_EIG_MODE_NOVECTOR, CUBLAS_FILL_MODE_LOWER, n, P(D.data()), n, w.data(), P(work.data()), 256, &info, sj);
        CHECK(info == 0 && (sort ? (w[0] == 1 && w[1] == 2 && w[2] == 3) : (w[0] == 3 && w[1] == 1 && w[2] == 2)), "%s syevj sort %d: %g %g %g",
              tn<T>().c_str(), sort, double(w[0]), double(w[1]), double(w[2]));
    }
    cusolverDnDestroySyevjInfo(sj);
    gesvdjInfo_t gj;
    cusolverDnCreateGesvdjInfo(&gj);
    Mat<T> U(static_cast<size_t>(n * n)), Vm(static_cast<size_t>(n * n));
    for (int sort = 0; sort < 2; ++sort) {
        std::fill(D.begin(), D.end(), T(0));
        for (idx i = 0; i < n; ++i) D[i + i * n] = T(dg[i]);
        CHECK(cusolverDnXgesvdjSetSortEig(gj, sort) == CUSOLVER_STATUS_SUCCESS, "XgesvdjSetSortEig");
        A::gesvdj(H, CUSOLVER_EIG_MODE_VECTOR, 0, n, n, P(D.data()), n, w.data(), P(U.data()), n, P(Vm.data()), n, P(work.data()), 256, &info, gj);
        CHECK(info == 0 && (sort ? (w[0] == 3 && w[1] == 2 && w[2] == 1) : (w[0] == 3 && w[1] == 1 && w[2] == 2)), "%s gesvdj sort %d: %g %g %g",
              tn<T>().c_str(), sort, double(w[0]), double(w[1]), double(w[2]));
    }
    // one sweep and a tolerance below the precision: not converged, info min(m, n) + 1, one sweep reported
    const idx m = 8, k = 6;
    Mat<T> G = randm<T>(m, k), Ug(static_cast<size_t>(m * m)), Vg(static_cast<size_t>(k * k)), wk(4096);
    std::vector<R> s(static_cast<size_t>(k));
    CHECK(cusolverDnXgesvdjSetMaxSweeps(gj, 1) == CUSOLVER_STATUS_SUCCESS && cusolverDnXgesvdjSetTolerance(gj, 1e-300) == CUSOLVER_STATUS_SUCCESS,
          "gesvdj setters");
    A::gesvdj(H, CUSOLVER_EIG_MODE_VECTOR, 0, m, k, P(G.data()), m, s.data(), P(Ug.data()), m, P(Vg.data()), k, P(wk.data()), 4096, &info, gj);
    int sw = -1;
    cusolverDnXgesvdjGetSweeps(H, gj, &sw);
    CHECK(info == k + 1 && sw == 1, "%s gesvdj one sweep: info %d sweeps %d", tn<T>().c_str(), info, sw);
    cusolverDnDestroyGesvdjInfo(gj);
}

template <class T> void all() {
    testCholesky<T>();
    testLU<T>();
    testQR<T>();
    testReductions<T>();
    testEig<T>();
    testSvd<T>();
    testX<T>();
    testBufferSizes<T>();
    testXBufferSizes<T>();
    testJacobiOptions<T>();
}

int main() {
    CHECK(cusolverDnCreate(&H) == CUSOLVER_STATUS_SUCCESS, "create");
    all<float>();
    all<double>();
    all<std::complex<float>>();
    all<std::complex<double>>();
    testIrs();
    testHandle();
    cusolverDnDestroy(H);
    std::printf("cuSolverDN reference: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
