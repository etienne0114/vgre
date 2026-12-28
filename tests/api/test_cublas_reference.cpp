// cuBLAS against its definitions: every BLAS routine of the S/D/C/Z families, the batched and
// mixed-precision forms, the 64-bit and legacy (cublas.h) entry points, computed here from the
// cuBLAS documentation's formulas with dense column-major matrices in complex<double> —
// independent of src/api/cublas — over transposes, fill modes, sides, unit diagonals, band
// widths, padded leading dimensions and negative / non-unit increments.
#undef NDEBUG
#include "vgre/api/cublas_shim.h"

#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <type_traits>
#include <vector>

using cd = std::complex<double>;
using cf = std::complex<float>;
using zd = std::complex<double>;

static int g_checks = 0, g_fails = 0;
static void fail(const std::string& what) {
    ++g_fails;
    if (g_fails <= 60) std::printf("FAIL %s\n", what.c_str());
}
static void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) fail(what);
}

// ── element types ──────────────────────────────────────────────────────────────
template <class T> struct Ty;
template <> struct Ty<float> { static constexpr bool cx = false; static constexpr double eps = 1.2e-7; static constexpr const char* n = "S"; using R = float; };
template <> struct Ty<double> { static constexpr bool cx = false; static constexpr double eps = 2.3e-16; static constexpr const char* n = "D"; using R = double; };
template <> struct Ty<cf> { static constexpr bool cx = true; static constexpr double eps = 1.2e-7; static constexpr const char* n = "C"; using R = float; };
template <> struct Ty<zd> { static constexpr bool cx = true; static constexpr double eps = 2.3e-16; static constexpr const char* n = "Z"; using R = double; };

template <class T> cd Z(T v) { return cd(std::real(v), std::imag(v)); }
template <class T> T fromZ(cd v) {
    if constexpr (Ty<T>::cx) return T(static_cast<typename Ty<T>::R>(v.real()), static_cast<typename Ty<T>::R>(v.imag()));
    else return static_cast<T>(v.real());
}

static uint64_t g_seed = 0x9E3779B97F4A7C15ull;
static double urand() {   // in [-1, 1)
    g_seed = g_seed * 6364136223846793005ull + 1442695040888963407ull;
    return static_cast<double>(g_seed >> 11) / 4503599627370496.0 - 1.0;
}
template <class T> T rnd() { return fromZ<T>(Ty<T>::cx ? cd(urand(), urand()) : cd(urand(), 0)); }
template <class T> std::vector<T> rvec(size_t n) { std::vector<T> v(n); for (auto& e : v) e = rnd<T>(); return v; }

// |got - want| within tol of the scale of the values
template <class T> bool close(const std::vector<T>& got, const std::vector<cd>& want, double tol) {
    double scale = 1;
    for (const cd& w : want) scale = std::max(scale, std::abs(w));
    for (size_t i = 0; i < got.size(); ++i)
        if (!(std::abs(Z(got[i]) - want[i]) <= tol * scale)) return false;
    return true;
}
template <class T> std::vector<cd> toZ(const std::vector<T>& v) { std::vector<cd> o(v.size()); for (size_t i = 0; i < v.size(); ++i) o[i] = Z(v[i]); return o; }

// a dense matrix (column-major)
struct Mat {
    int r = 0, c = 0;
    std::vector<cd> a;
    Mat(int r_, int c_) : r(r_), c(c_), a(static_cast<size_t>(r_) * c_) {}
    cd& operator()(int i, int j) { return a[i + static_cast<size_t>(j) * r]; }
    cd operator()(int i, int j) const { return a[i + static_cast<size_t>(j) * r]; }
};
template <class T> Mat general(const std::vector<T>& A, int m, int n, int lda) {
    Mat M(m, n);
    for (int j = 0; j < n; ++j) for (int i = 0; i < m; ++i) M(i, j) = Z(A[i + static_cast<size_t>(j) * lda]);
    return M;
}
static Mat op(const Mat& M, int t) {   // N, T, C
    if (t == 0) return M;
    Mat o(M.c, M.r);
    for (int j = 0; j < M.c; ++j) for (int i = 0; i < M.r; ++i) o(j, i) = t == 2 ? std::conj(M(i, j)) : M(i, j);
    return o;
}
static Mat mul(const Mat& A, const Mat& B) {
    Mat C(A.r, B.c);
    for (int j = 0; j < B.c; ++j) for (int l = 0; l < A.c; ++l) for (int i = 0; i < A.r; ++i) C(i, j) += A(i, l) * B(l, j);
    return C;
}
// stored element (i, j) of a triangle in full / band / packed storage
enum Store { FULL, BAND, PACKED };
template <class T> bool inTri(int uplo, int st, int k, int i, int j) {
    if (uplo == 1 ? i > j : i < j) return false;
    if (st == BAND) return uplo == 1 ? j - i <= k : i - j <= k;
    return true;
}
template <class T> size_t triIdx(int uplo, int st, int n, int lda, int k, int i, int j) {
    if (st == FULL) return i + static_cast<size_t>(j) * lda;
    if (st == BAND) return uplo == 1 ? static_cast<size_t>(k + i - j) + static_cast<size_t>(j) * lda : static_cast<size_t>(i - j) + static_cast<size_t>(j) * lda;
    return uplo == 1 ? i + static_cast<size_t>(j) * (j + 1) / 2 : i + static_cast<size_t>(2 * n - j - 1) * j / 2;
}
// the symmetric (Hermitian) matrix a stored triangle stands for
template <class T> Mat symFull(const std::vector<T>& A, int uplo, int st, int n, int lda, int k, bool herm) {
    Mat M(n, n);
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i) {
            if (inTri<T>(uplo, st, k, i, j)) {
                cd v = Z(A[triIdx<T>(uplo, st, n, lda, k, i, j)]);
                M(i, j) = (herm && i == j) ? cd(v.real(), 0) : v;
            } else if (inTri<T>(uplo, st, k, j, i)) {
                cd v = Z(A[triIdx<T>(uplo, st, n, lda, k, j, i)]);
                M(i, j) = herm ? std::conj(v) : v;
            }
        }
    return M;
}
// the triangular matrix (unit: ones on the diagonal)
template <class T> Mat triFull(const std::vector<T>& A, int uplo, int st, int n, int lda, int k, bool unit) {
    Mat M(n, n);
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i)
            if (i == j && unit) M(i, j) = 1;
            else if (inTri<T>(uplo, st, k, i, j)) M(i, j) = Z(A[triIdx<T>(uplo, st, n, lda, k, i, j)]);
    return M;
}
// vector element i of n at increment inc (negative: from the end)
static size_t vi(int n, int inc, int i) { return inc >= 0 ? static_cast<size_t>(i) * inc : static_cast<size_t>(n - 1 - i) * -inc; }
static size_t vlen(int n, int inc) { return n <= 0 ? 1 : 1 + static_cast<size_t>(n - 1) * std::abs(inc == 0 ? 1 : inc); }
template <class T> std::vector<cd> getv(const std::vector<T>& x, int n, int inc) {
    std::vector<cd> o(n);
    for (int i = 0; i < n; ++i) o[i] = Z(x[vi(n, inc, i)]);
    return o;
}
// an inverse by Gauss-Jordan (reference solves)
static Mat inverse(Mat A) {
    const int n = A.r;
    Mat I(n, n);
    for (int i = 0; i < n; ++i) I(i, i) = 1;
    for (int c = 0; c < n; ++c) {
        int p = c;
        for (int r = c; r < n; ++r) if (std::abs(A(r, c)) > std::abs(A(p, c))) p = r;
        for (int j = 0; j < n; ++j) { std::swap(A(c, j), A(p, j)); std::swap(I(c, j), I(p, j)); }
        const cd d = A(c, c);
        for (int j = 0; j < n; ++j) { A(c, j) /= d; I(c, j) /= d; }
        for (int r = 0; r < n; ++r)
            if (r != c) {
                const cd f = A(r, c);
                for (int j = 0; j < n; ++j) { A(r, j) -= f * A(c, j); I(r, j) -= f * I(c, j); }
            }
    }
    return I;
}

static cublasHandle_t g_h;

// ── the cuBLAS calls, by element type ────────────────────────────────────────────
template <class T> struct B;
#define CAST(T, CT, p) reinterpret_cast<CT*>(p)
#define CCAST(T, CT, p) reinterpret_cast<const CT*>(p)

// the families every type has
#define COMMON(T, CT, P)                                                                                                  \
    static int axpy(int n, T a, const T* x, int ix, T* y, int iy) { return cublas##P##axpy_v2(g_h, n, CCAST(T, CT, &a), CCAST(T, CT, x), ix, CAST(T, CT, y), iy); } \
    static int copy(int n, const T* x, int ix, T* y, int iy) { return cublas##P##copy_v2(g_h, n, CCAST(T, CT, x), ix, CAST(T, CT, y), iy); } \
    static int swap(int n, T* x, int ix, T* y, int iy) { return cublas##P##swap_v2(g_h, n, CAST(T, CT, x), ix, CAST(T, CT, y), iy); } \
    static int scal(int n, T a, T* x, int ix) { return cublas##P##scal_v2(g_h, n, CCAST(T, CT, &a), CAST(T, CT, x), ix); } \
    static int gemv(int t, int m, int n, T a, const T* A, int lda, const T* x, int ix, T b, T* y, int iy) {                   \
        return cublas##P##gemv_v2(g_h, (cublasOperation_t)t, m, n, CCAST(T, CT, &a), CCAST(T, CT, A), lda, CCAST(T, CT, x), ix, CCAST(T, CT, &b), CAST(T, CT, y), iy); } \
    static int gbmv(int t, int m, int n, int kl, int ku, T a, const T* A, int lda, const T* x, int ix, T b, T* y, int iy) { \
        return cublas##P##gbmv_v2(g_h, (cublasOperation_t)t, m, n, kl, ku, CCAST(T, CT, &a), CCAST(T, CT, A), lda, CCAST(T, CT, x), ix, CCAST(T, CT, &b), CAST(T, CT, y), iy); } \
    static int symv(int u, int n, T a, const T* A, int lda, const T* x, int ix, T b, T* y, int iy) {                        \
        return cublas##P##symv_v2(g_h, (cublasFillMode_t)u, n, CCAST(T, CT, &a), CCAST(T, CT, A), lda, CCAST(T, CT, x), ix, CCAST(T, CT, &b), CAST(T, CT, y), iy); } \
    static int syr(int u, int n, T a, const T* x, int ix, T* A, int lda) { return cublas##P##syr_v2(g_h, (cublasFillMode_t)u, n, CCAST(T, CT, &a), CCAST(T, CT, x), ix, CAST(T, CT, A), lda); } \
    static int syr2(int u, int n, T a, const T* x, int ix, const T* y, int iy, T* A, int lda) {                            \
        return cublas##P##syr2_v2(g_h, (cublasFillMode_t)u, n, CCAST(T, CT, &a), CCAST(T, CT, x), ix, CCAST(T, CT, y), iy, CAST(T, CT, A), lda); } \
    static int trmv(int u, int t, int d, int n, const T* A, int lda, T* x, int ix) { return cublas##P##trmv_v2(g_h, (cublasFillMode_t)u, (cublasOperation_t)t, (cublasDiagType_t)d, n, CCAST(T, CT, A), lda, CAST(T, CT, x), ix); } \
    static int trsv(int u, int t, int d, int n, const T* A, int lda, T* x, int ix) { return cublas##P##trsv_v2(g_h, (cublasFillMode_t)u, (cublasOperation_t)t, (cublasDiagType_t)d, n, CCAST(T, CT, A), lda, CAST(T, CT, x), ix); } \
    static int tbmv(int u, int t, int d, int n, int k, const T* A, int lda, T* x, int ix) { return cublas##P##tbmv_v2(g_h, (cublasFillMode_t)u, (cublasOperation_t)t, (cublasDiagType_t)d, n, k, CCAST(T, CT, A), lda, CAST(T, CT, x), ix); } \
    static int tbsv(int u, int t, int d, int n, int k, const T* A, int lda, T* x, int ix) { return cublas##P##tbsv_v2(g_h, (cublasFillMode_t)u, (cublasOperation_t)t, (cublasDiagType_t)d, n, k, CCAST(T, CT, A), lda, CAST(T, CT, x), ix); } \
    static int tpmv(int u, int t, int d, int n, const T* A, int, T* x, int ix) { return cublas##P##tpmv_v2(g_h, (cublasFillMode_t)u, (cublasOperation_t)t, (cublasDiagType_t)d, n, CCAST(T, CT, A), CAST(T, CT, x), ix); } \
    static int tpsv(int u, int t, int d, int n, const T* A, int, T* x, int ix) { return cublas##P##tpsv_v2(g_h, (cublasFillMode_t)u, (cublasOperation_t)t, (cublasDiagType_t)d, n, CCAST(T, CT, A), CAST(T, CT, x), ix); } \
    static int gemm(int ta, int tb, int m, int n, int k, T a, const T* A, int lda, const T* Bm, int ldb, T b, T* C, int ldc) { \
        return cublas##P##gemm_v2(g_h, (cublasOperation_t)ta, (cublasOperation_t)tb, m, n, k, CCAST(T, CT, &a), CCAST(T, CT, A), lda, CCAST(T, CT, Bm), ldb, CCAST(T, CT, &b), CAST(T, CT, C), ldc); } \
    static int gemm64(int ta, int tb, int64_t m, int64_t n, int64_t k, T a, const T* A, int64_t lda, const T* Bm, int64_t ldb, T b, T* C, int64_t ldc) { \
        return cublas##P##gemm_v2_64(g_h, (cublasOperation_t)ta, (cublasOperation_t)tb, m, n, k, CCAST(T, CT, &a), CCAST(T, CT, A), lda, CCAST(T, CT, Bm), ldb, CCAST(T, CT, &b), CAST(T, CT, C), ldc); } \
    static int symm(int s, int u, int m, int n, T a, const T* A, int lda, const T* Bm, int ldb, T b, T* C, int ldc) {       \
        return cublas##P##symm_v2(g_h, (cublasSideMode_t)s, (cublasFillMode_t)u, m, n, CCAST(T, CT, &a), CCAST(T, CT, A), lda, CCAST(T, CT, Bm), ldb, CCAST(T, CT, &b), CAST(T, CT, C), ldc); } \
    static int syrk(int u, int t, int n, int k, T a, const T* A, int lda, T b, T* C, int ldc) {                             \
        return cublas##P##syrk_v2(g_h, (cublasFillMode_t)u, (cublasOperation_t)t, n, k, CCAST(T, CT, &a), CCAST(T, CT, A), lda, CCAST(T, CT, &b), CAST(T, CT, C), ldc); } \
    static int syr2k(int u, int t, int n, int k, T a, const T* A, int lda, const T* Bm, int ldb, T b, T* C, int ldc) {     \
        return cublas##P##syr2k_v2(g_h, (cublasFillMode_t)u, (cublasOperation_t)t, n, k, CCAST(T, CT, &a), CCAST(T, CT, A), lda, CCAST(T, CT, Bm), ldb, CCAST(T, CT, &b), CAST(T, CT, C), ldc); } \
    static int syrkx(int u, int t, int n, int k, T a, const T* A, int lda, const T* Bm, int ldb, T b, T* C, int ldc) {     \
        return cublas##P##syrkx(g_h, (cublasFillMode_t)u, (cublasOperation_t)t, n, k, CCAST(T, CT, &a), CCAST(T, CT, A), lda, CCAST(T, CT, Bm), ldb, CCAST(T, CT, &b), CAST(T, CT, C), ldc); } \
    static int trmm(int s, int u, int t, int d, int m, int n, T a, const T* A, int lda, const T* Bm, int ldb, T* C, int ldc) { \
        return cublas##P##trmm_v2(g_h, (cublasSideMode_t)s, (cublasFillMode_t)u, (cublasOperation_t)t, (cublasDiagType_t)d, m, n, CCAST(T, CT, &a), CCAST(T, CT, A), lda, CCAST(T, CT, Bm), ldb, CAST(T, CT, C), ldc); } \
    static int trsm(int s, int u, int t, int d, int m, int n, T a, const T* A, int lda, T* Bm, int ldb) {                    \
        return cublas##P##trsm_v2(g_h, (cublasSideMode_t)s, (cublasFillMode_t)u, (cublasOperation_t)t, (cublasDiagType_t)d, m, n, CCAST(T, CT, &a), CCAST(T, CT, A), lda, CAST(T, CT, Bm), ldb); } \
    static int geam(int ta, int tb, int m, int n, T a, const T* A, int lda, T b, const T* Bm, int ldb, T* C, int ldc) {      \
        return cublas##P##geam(g_h, (cublasOperation_t)ta, (cublasOperation_t)tb, m, n, CCAST(T, CT, &a), CCAST(T, CT, A), lda, CCAST(T, CT, &b), CCAST(T, CT, Bm), ldb, CAST(T, CT, C), ldc); } \
    static int dgmm(int s, int m, int n, const T* A, int lda, const T* x, int ix, T* C, int ldc) {                          \
        return cublas##P##dgmm(g_h, (cublasSideMode_t)s, m, n, CCAST(T, CT, A), lda, CCAST(T, CT, x), ix, CAST(T, CT, C), ldc); } \
    static int tpttr(int u, int n, const T* AP, T* A, int lda) { return cublas##P##tpttr(g_h, (cublasFillMode_t)u, n, CCAST(T, CT, AP), CAST(T, CT, A), lda); } \
    static int trttp(int u, int n, const T* A, int lda, T* AP) { return cublas##P##trttp(g_h, (cublasFillMode_t)u, n, CCAST(T, CT, A), lda, CAST(T, CT, AP)); } \
    static int gemmBatched(int ta, int tb, int m, int n, int k, T a, const T* const* A, int lda, const T* const* Bm, int ldb, T b, T* const* C, int ldc, int cnt) { \
        return cublas##P##gemmBatched(g_h, (cublasOperation_t)ta, (cublasOperation_t)tb, m, n, k, CCAST(T, CT, &a), reinterpret_cast<const CT* const*>(A), lda, reinterpret_cast<const CT* const*>(Bm), ldb, CCAST(T, CT, &b), reinterpret_cast<CT* const*>(C), ldc, cnt); } \
    static int gemmStrided(int ta, int tb, int m, int n, int k, T a, const T* A, int lda, long long sa, const T* Bm, int ldb, long long sb, T b, T* C, int ldc, long long sc, int cnt) { \
        return cublas##P##gemmStridedBatched(g_h, (cublasOperation_t)ta, (cublasOperation_t)tb, m, n, k, CCAST(T, CT, &a), CCAST(T, CT, A), lda, sa, CCAST(T, CT, Bm), ldb, sb, CCAST(T, CT, &b), CAST(T, CT, C), ldc, sc, cnt); } \
    static int gemvStrided(int t, int m, int n, T a, const T* A, int lda, long long sa, const T* x, int ix, long long sx, T b, T* y, int iy, long long sy, int cnt) { \
        return cublas##P##gemvStridedBatched(g_h, (cublasOperation_t)t, m, n, CCAST(T, CT, &a), CCAST(T, CT, A), lda, sa, CCAST(T, CT, x), ix, sx, CCAST(T, CT, &b), CAST(T, CT, y), iy, sy, cnt); } \
    static int gemvBatched(int t, int m, int n, T a, const T* const* A, int lda, const T* const* x, int ix, T b, T* const* y, int iy, int cnt) { \
        return cublas##P##gemvBatched(g_h, (cublasOperation_t)t, m, n, CCAST(T, CT, &a), reinterpret_cast<const CT* const*>(A), lda, reinterpret_cast<const CT* const*>(x), ix, CCAST(T, CT, &b), reinterpret_cast<CT* const*>(y), iy, cnt); } \
    static int trsmBatched(int s, int u, int t, int d, int m, int n, T a, const T* const* A, int lda, T* const* Bm, int ldb, int cnt) { \
        return cublas##P##trsmBatched(g_h, (cublasSideMode_t)s, (cublasFillMode_t)u, (cublasOperation_t)t, (cublasDiagType_t)d, m, n, CCAST(T, CT, &a), reinterpret_cast<const CT* const*>(A), lda, reinterpret_cast<CT* const*>(Bm), ldb, cnt); } \
    static int getrf(int n, T* const* A, int lda, int* piv, int* info, int cnt) { return cublas##P##getrfBatched(g_h, n, reinterpret_cast<CT* const*>(A), lda, piv, info, cnt); } \
    static int getrs(int t, int n, int nrhs, const T* const* A, int lda, const int* piv, T* const* Bm, int ldb, int* info, int cnt) { \
        return cublas##P##getrsBatched(g_h, (cublasOperation_t)t, n, nrhs, reinterpret_cast<const CT* const*>(A), lda, piv, reinterpret_cast<CT* const*>(Bm), ldb, info, cnt); } \
    static int getri(int n, const T* const* A, int lda, const int* piv, T* const* C, int ldc, int* info, int cnt) { \
        return cublas##P##getriBatched(g_h, n, reinterpret_cast<const CT* const*>(A), lda, piv, reinterpret_cast<CT* const*>(C), ldc, info, cnt); } \
    static int matinv(int n, const T* const* A, int lda, T* const* Ai, int ldi, int* info, int cnt) { \
        return cublas##P##matinvBatched(g_h, n, reinterpret_cast<const CT* const*>(A), lda, reinterpret_cast<CT* const*>(Ai), ldi, info, cnt); } \
    static int geqrf(int m, int n, T* const* A, int lda, T* const* tau, int* info, int cnt) { \
        return cublas##P##geqrfBatched(g_h, m, n, reinterpret_cast<CT* const*>(A), lda, reinterpret_cast<CT* const*>(tau), info, cnt); } \
    static int gels(int m, int n, int nrhs, T* const* A, int lda, T* const* C, int ldc, int* info, int* dinfo, int cnt) { \
        return cublas##P##gelsBatched(g_h, CUBLAS_OP_N, m, n, nrhs, reinterpret_cast<CT* const*>(A), lda, reinterpret_cast<CT* const*>(C), ldc, info, dinfo, cnt); }

template <> struct B<float> {
    COMMON(float, float, S)
    static int dot(int n, const float* x, int ix, const float* y, int iy, float* r) { return cublasSdot_v2(g_h, n, x, ix, y, iy, r); }
    static int nrm2(int n, const float* x, int ix, float* r) { return cublasSnrm2_v2(g_h, n, x, ix, r); }
    static int asum(int n, const float* x, int ix, float* r) { return cublasSasum_v2(g_h, n, x, ix, r); }
    static int iamax(int n, const float* x, int ix, int* r) { return cublasIsamax_v2(g_h, n, x, ix, r); }
    static int iamin(int n, const float* x, int ix, int* r) { return cublasIsamin_v2(g_h, n, x, ix, r); }
    static int rot(int n, float* x, int ix, float* y, int iy, float c, float s) { return cublasSrot_v2(g_h, n, x, ix, y, iy, &c, &s); }
    static int sbmv(int u, int n, int k, float a, const float* A, int lda, const float* x, int ix, float b, float* y, int iy) { return cublasSsbmv_v2(g_h, (cublasFillMode_t)u, n, k, &a, A, lda, x, ix, &b, y, iy); }
    static int spmv(int u, int n, float a, const float* A, const float* x, int ix, float b, float* y, int iy) { return cublasSspmv_v2(g_h, (cublasFillMode_t)u, n, &a, A, x, ix, &b, y, iy); }
    static int spr(int u, int n, float a, const float* x, int ix, float* A) { return cublasSspr_v2(g_h, (cublasFillMode_t)u, n, &a, x, ix, A); }
    static int spr2(int u, int n, float a, const float* x, int ix, const float* y, int iy, float* A) { return cublasSspr2_v2(g_h, (cublasFillMode_t)u, n, &a, x, ix, y, iy, A); }
    static int ger(int m, int n, float a, const float* x, int ix, const float* y, int iy, float* A, int lda, bool) { return cublasSger_v2(g_h, m, n, &a, x, ix, y, iy, A, lda); }
};
template <> struct B<double> {
    COMMON(double, double, D)
    static int dot(int n, const double* x, int ix, const double* y, int iy, double* r) { return cublasDdot_v2(g_h, n, x, ix, y, iy, r); }
    static int nrm2(int n, const double* x, int ix, double* r) { return cublasDnrm2_v2(g_h, n, x, ix, r); }
    static int asum(int n, const double* x, int ix, double* r) { return cublasDasum_v2(g_h, n, x, ix, r); }
    static int iamax(int n, const double* x, int ix, int* r) { return cublasIdamax_v2(g_h, n, x, ix, r); }
    static int iamin(int n, const double* x, int ix, int* r) { return cublasIdamin_v2(g_h, n, x, ix, r); }
    static int rot(int n, double* x, int ix, double* y, int iy, double c, double s) { return cublasDrot_v2(g_h, n, x, ix, y, iy, &c, &s); }
    static int sbmv(int u, int n, int k, double a, const double* A, int lda, const double* x, int ix, double b, double* y, int iy) { return cublasDsbmv_v2(g_h, (cublasFillMode_t)u, n, k, &a, A, lda, x, ix, &b, y, iy); }
    static int spmv(int u, int n, double a, const double* A, const double* x, int ix, double b, double* y, int iy) { return cublasDspmv_v2(g_h, (cublasFillMode_t)u, n, &a, A, x, ix, &b, y, iy); }
    static int spr(int u, int n, double a, const double* x, int ix, double* A) { return cublasDspr_v2(g_h, (cublasFillMode_t)u, n, &a, x, ix, A); }
    static int spr2(int u, int n, double a, const double* x, int ix, const double* y, int iy, double* A) { return cublasDspr2_v2(g_h, (cublasFillMode_t)u, n, &a, x, ix, y, iy, A); }
    static int ger(int m, int n, double a, const double* x, int ix, const double* y, int iy, double* A, int lda, bool) { return cublasDger_v2(g_h, m, n, &a, x, ix, y, iy, A, lda); }
};
#define COMPLEX(T, CT, R, P, PR, PI)                                                                                       \
    COMMON(T, CT, P)                                                                                                      \
    static int dot(int n, const T* x, int ix, const T* y, int iy, T* r) { return cublas##P##dotu_v2(g_h, n, CCAST(T, CT, x), ix, CCAST(T, CT, y), iy, CAST(T, CT, r)); } \
    static int dotc(int n, const T* x, int ix, const T* y, int iy, T* r) { return cublas##P##dotc_v2(g_h, n, CCAST(T, CT, x), ix, CCAST(T, CT, y), iy, CAST(T, CT, r)); } \
    static int nrm2(int n, const T* x, int ix, R* r) { return cublas##PR##nrm2_v2(g_h, n, CCAST(T, CT, x), ix, r); }       \
    static int asum(int n, const T* x, int ix, R* r) { return cublas##PR##asum_v2(g_h, n, CCAST(T, CT, x), ix, r); }       \
    static int iamax(int n, const T* x, int ix, int* r) { return cublasI##PI##amax_v2(g_h, n, CCAST(T, CT, x), ix, r); }   \
    static int iamin(int n, const T* x, int ix, int* r) { return cublasI##PI##amin_v2(g_h, n, CCAST(T, CT, x), ix, r); }   \
    static int rot(int n, T* x, int ix, T* y, int iy, R c, T s) { return cublas##P##rot_v2(g_h, n, CAST(T, CT, x), ix, CAST(T, CT, y), iy, &c, CCAST(T, CT, &s)); } \
    static int ger(int m, int n, T a, const T* x, int ix, const T* y, int iy, T* A, int lda, bool conj) {                 \
        return conj ? cublas##P##gerc_v2(g_h, m, n, CCAST(T, CT, &a), CCAST(T, CT, x), ix, CCAST(T, CT, y), iy, CAST(T, CT, A), lda) \
                    : cublas##P##geru_v2(g_h, m, n, CCAST(T, CT, &a), CCAST(T, CT, x), ix, CCAST(T, CT, y), iy, CAST(T, CT, A), lda); } \
    static int hemv(int u, int n, T a, const T* A, int lda, const T* x, int ix, T b, T* y, int iy) { return cublas##P##hemv_v2(g_h, (cublasFillMode_t)u, n, CCAST(T, CT, &a), CCAST(T, CT, A), lda, CCAST(T, CT, x), ix, CCAST(T, CT, &b), CAST(T, CT, y), iy); } \
    static int sbmv(int u, int n, int k, T a, const T* A, int lda, const T* x, int ix, T b, T* y, int iy) { return cublas##P##hbmv_v2(g_h, (cublasFillMode_t)u, n, k, CCAST(T, CT, &a), CCAST(T, CT, A), lda, CCAST(T, CT, x), ix, CCAST(T, CT, &b), CAST(T, CT, y), iy); } \
    static int spmv(int u, int n, T a, const T* A, const T* x, int ix, T b, T* y, int iy) { return cublas##P##hpmv_v2(g_h, (cublasFillMode_t)u, n, CCAST(T, CT, &a), CCAST(T, CT, A), CCAST(T, CT, x), ix, CCAST(T, CT, &b), CAST(T, CT, y), iy); } \
    static int her(int u, int n, R a, const T* x, int ix, T* A, int lda) { return cublas##P##her_v2(g_h, (cublasFillMode_t)u, n, &a, CCAST(T, CT, x), ix, CAST(T, CT, A), lda); } \
    static int her2(int u, int n, T a, const T* x, int ix, const T* y, int iy, T* A, int lda) { return cublas##P##her2_v2(g_h, (cublasFillMode_t)u, n, CCAST(T, CT, &a), CCAST(T, CT, x), ix, CCAST(T, CT, y), iy, CAST(T, CT, A), lda); } \
    static int spr(int u, int n, R a, const T* x, int ix, T* A) { return cublas##P##hpr_v2(g_h, (cublasFillMode_t)u, n, &a, CCAST(T, CT, x), ix, CAST(T, CT, A)); } \
    static int spr2(int u, int n, T a, const T* x, int ix, const T* y, int iy, T* A) { return cublas##P##hpr2_v2(g_h, (cublasFillMode_t)u, n, CCAST(T, CT, &a), CCAST(T, CT, x), ix, CCAST(T, CT, y), iy, CAST(T, CT, A)); } \
    static int hemm(int s, int u, int m, int n, T a, const T* A, int lda, const T* Bm, int ldb, T b, T* C, int ldc) { return cublas##P##hemm_v2(g_h, (cublasSideMode_t)s, (cublasFillMode_t)u, m, n, CCAST(T, CT, &a), CCAST(T, CT, A), lda, CCAST(T, CT, Bm), ldb, CCAST(T, CT, &b), CAST(T, CT, C), ldc); } \
    static int herk(int u, int t, int n, int k, R a, const T* A, int lda, R b, T* C, int ldc) { return cublas##P##herk_v2(g_h, (cublasFillMode_t)u, (cublasOperation_t)t, n, k, &a, CCAST(T, CT, A), lda, &b, CAST(T, CT, C), ldc); } \
    static int her2k(int u, int t, int n, int k, T a, const T* A, int lda, const T* Bm, int ldb, R b, T* C, int ldc) { return cublas##P##her2k_v2(g_h, (cublasFillMode_t)u, (cublasOperation_t)t, n, k, CCAST(T, CT, &a), CCAST(T, CT, A), lda, CCAST(T, CT, Bm), ldb, &b, CAST(T, CT, C), ldc); } \
    static int herkx(int u, int t, int n, int k, T a, const T* A, int lda, const T* Bm, int ldb, R b, T* C, int ldc) { return cublas##P##herkx(g_h, (cublasFillMode_t)u, (cublasOperation_t)t, n, k, CCAST(T, CT, &a), CCAST(T, CT, A), lda, CCAST(T, CT, Bm), ldb, &b, CAST(T, CT, C), ldc); } \
    static int gemm3m(int ta, int tb, int m, int n, int k, T a, const T* A, int lda, const T* Bm, int ldb, T b, T* C, int ldc) { \
        return cublas##P##gemm3m(g_h, (cublasOperation_t)ta, (cublasOperation_t)tb, m, n, k, CCAST(T, CT, &a), CCAST(T, CT, A), lda, CCAST(T, CT, Bm), ldb, CCAST(T, CT, &b), CAST(T, CT, C), ldc); }
template <> struct B<cf> {
    COMPLEX(cf, cuComplex, float, C, Sc, c)
    static int rotReal(int n, cf* x, int ix, cf* y, int iy, float c, float s) { return cublasCsrot_v2(g_h, n, CAST(cf, cuComplex, x), ix, CAST(cf, cuComplex, y), iy, &c, &s); }
    static int scalReal(int n, float a, cf* x, int ix) { return cublasCsscal_v2(g_h, n, &a, CAST(cf, cuComplex, x), ix); }
};
template <> struct B<zd> {
    COMPLEX(zd, cuDoubleComplex, double, Z, Dz, z)
    static int rotReal(int n, zd* x, int ix, zd* y, int iy, double c, double s) { return cublasZdrot_v2(g_h, n, CAST(zd, cuDoubleComplex, x), ix, CAST(zd, cuDoubleComplex, y), iy, &c, &s); }
    static int scalReal(int n, double a, zd* x, int ix) { return cublasZdscal_v2(g_h, n, &a, CAST(zd, cuDoubleComplex, x), ix); }
};

template <class T> std::string tag(const char* f, std::initializer_list<int> v) {
    std::string s = std::string(Ty<T>::n) + f;
    for (int x : v) s += " " + std::to_string(x);
    return s;
}
template <class T> double tol(int work) { return 40.0 * Ty<T>::eps * (work + 4); }

// ── Level 1 ──────────────────────────────────────────────────────────────────
template <class T> void level1() {
    using R = typename Ty<T>::R;
    const int n = 7;
    for (int ix : {1, 2, -1, -3})
        for (int iy : {1, -2, 3}) {
            auto x = rvec<T>(vlen(n, ix)), y = rvec<T>(vlen(n, iy));
            const T a = rnd<T>();
            // axpy
            {
                auto yy = y;
                auto want = toZ(y);
                for (int i = 0; i < n; ++i) want[vi(n, iy, i)] += Z(a) * Z(x[vi(n, ix, i)]);
                check(B<T>::axpy(n, a, x.data(), ix, yy.data(), iy) == 0 && close(yy, want, tol<T>(2)), tag<T>("axpy", {ix, iy}));
            }
            // copy, swap
            {
                auto yy = y;
                auto want = toZ(y);
                for (int i = 0; i < n; ++i) want[vi(n, iy, i)] = Z(x[vi(n, ix, i)]);
                check(B<T>::copy(n, x.data(), ix, yy.data(), iy) == 0 && close(yy, want, 0), tag<T>("copy", {ix, iy}));
                auto xx = x;
                yy = y;
                auto wx = toZ(x), wy = toZ(y);
                for (int i = 0; i < n; ++i) std::swap(wx[vi(n, ix, i)], wy[vi(n, iy, i)]);
                check(B<T>::swap(n, xx.data(), ix, yy.data(), iy) == 0 && close(xx, wx, 0) && close(yy, wy, 0), tag<T>("swap", {ix, iy}));
            }
            // dot (dotu), dotc
            {
                cd want = 0, wantc = 0;
                for (int i = 0; i < n; ++i) {
                    want += Z(x[vi(n, ix, i)]) * Z(y[vi(n, iy, i)]);
                    wantc += std::conj(Z(x[vi(n, ix, i)])) * Z(y[vi(n, iy, i)]);
                }
                T r{};
                check(B<T>::dot(n, x.data(), ix, y.data(), iy, &r) == 0 && std::abs(Z(r) - want) <= tol<T>(n) * (1 + std::abs(want)), tag<T>("dot", {ix, iy}));
                if constexpr (Ty<T>::cx) {
                    check(B<T>::dotc(n, x.data(), ix, y.data(), iy, &r) == 0 && std::abs(Z(r) - wantc) <= tol<T>(n) * (1 + std::abs(wantc)), tag<T>("dotc", {ix, iy}));
                }
            }
            // rot: x' = c x + s y, y' = c y - conj(s) x
            {
                const R c = static_cast<R>(urand());
                const T s = rnd<T>();
                auto xx = x, yy = y;
                auto wx = toZ(x), wy = toZ(y);
                for (int i = 0; i < n; ++i) {
                    const cd xv = Z(x[vi(n, ix, i)]), yv = Z(y[vi(n, iy, i)]);
                    wx[vi(n, ix, i)] = double(c) * xv + Z(s) * yv;
                    wy[vi(n, iy, i)] = double(c) * yv - std::conj(Z(s)) * xv;
                }
                check(B<T>::rot(n, xx.data(), ix, yy.data(), iy, c, s) == 0 && close(xx, wx, tol<T>(2)) && close(yy, wy, tol<T>(2)), tag<T>("rot", {ix, iy}));
                if constexpr (Ty<T>::cx) {
                    const R sr = static_cast<R>(urand());
                    xx = x, yy = y;
                    wx = toZ(x), wy = toZ(y);
                    for (int i = 0; i < n; ++i) {
                        const cd xv = Z(x[vi(n, ix, i)]), yv = Z(y[vi(n, iy, i)]);
                        wx[vi(n, ix, i)] = double(c) * xv + double(sr) * yv;
                        wy[vi(n, iy, i)] = double(c) * yv - double(sr) * xv;
                    }
                    check(B<T>::rotReal(n, xx.data(), ix, yy.data(), iy, c, sr) == 0 && close(xx, wx, tol<T>(2)) && close(yy, wy, tol<T>(2)), tag<T>("rot(real s)", {ix, iy}));
                }
            }
        }
    // scal, nrm2, asum, iamax, iamin: positive increments (BLAS: nothing / 0 for incx <= 0)
    for (int ix : {1, 3}) {
        auto x = rvec<T>(vlen(n, ix));
        x[vi(n, ix, 4)] = fromZ<T>(cd(3.5, Ty<T>::cx ? -2 : 0));   // the largest |Re| + |Im|
        x[vi(n, ix, 2)] = fromZ<T>(cd(0.01, 0));                     // the smallest
        const T a = rnd<T>();
        auto xx = x;
        auto want = toZ(x);
        for (int i = 0; i < n; ++i) want[vi(n, ix, i)] *= Z(a);
        check(B<T>::scal(n, a, xx.data(), ix) == 0 && close(xx, want, tol<T>(1)), tag<T>("scal", {ix}));
        if constexpr (Ty<T>::cx) {
            const R ar = static_cast<R>(urand());
            xx = x;
            want = toZ(x);
            for (int i = 0; i < n; ++i) want[vi(n, ix, i)] *= double(ar);
            check(B<T>::scalReal(n, ar, xx.data(), ix) == 0 && close(xx, want, tol<T>(1)), tag<T>("scal(real)", {ix}));
        }
        double s2 = 0, s1 = 0;
        for (int i = 0; i < n; ++i) { const cd v = Z(x[vi(n, ix, i)]); s2 += std::norm(v); s1 += std::fabs(v.real()) + std::fabs(v.imag()); }
        R r = 0;
        check(B<T>::nrm2(n, x.data(), ix, &r) == 0 && std::fabs(r - std::sqrt(s2)) <= tol<T>(n) * std::sqrt(s2), tag<T>("nrm2", {ix}));
        check(B<T>::asum(n, x.data(), ix, &r) == 0 && std::fabs(r - s1) <= tol<T>(n) * s1, tag<T>("asum", {ix}));
        int k = 0;
        check(B<T>::iamax(n, x.data(), ix, &k) == 0 && k == 5, tag<T>("iamax", {ix, k}));
        check(B<T>::iamin(n, x.data(), ix, &k) == 0 && k == 3, tag<T>("iamin", {ix, k}));
    }
    {   // nrm2 without overflow
        std::vector<T> big(3, fromZ<T>(cd(1e30, 0)));
        if (std::is_same<R, double>::value) big.assign(3, fromZ<T>(cd(1e300, 0)));
        R r = 0;
        const double v = std::is_same<R, double>::value ? 1e300 : 1e30;
        check(B<T>::nrm2(3, big.data(), 1, &r) == 0 && std::isfinite(double(r)) && std::fabs(r / v - std::sqrt(3.0)) < 1e-5, tag<T>("nrm2 no overflow", {}));
        int k = -1;
        check(B<T>::iamax(3, big.data(), -1, &k) == 0 && k == 0, tag<T>("iamax incx<0 -> 0", {k}));
    }
}

// ── Level 2 ──────────────────────────────────────────────────────────────────
template <class T> void level2() {
    using R = typename Ty<T>::R;
    const int m = 6, n = 5;
    // gemv / gbmv
    for (int t : {0, 1, 2})
        for (int ix : {1, -2})
            for (int iy : {2, -1}) {
                const int lda = m + 2, lx = t == 0 ? n : m, ly = t == 0 ? m : n;
                auto A = rvec<T>(static_cast<size_t>(lda) * n);
                auto x = rvec<T>(vlen(lx, ix)), y = rvec<T>(vlen(ly, iy));
                const T a = rnd<T>(), b = rnd<T>();
                Mat opA = op(general(A, m, n, lda), t);
                auto want = toZ(y);
                for (int i = 0; i < ly; ++i) {
                    cd s = 0;
                    for (int j = 0; j < lx; ++j) s += opA(i, j) * Z(x[vi(lx, ix, j)]);
                    want[vi(ly, iy, i)] = Z(a) * s + Z(b) * Z(y[vi(ly, iy, i)]);
                }
                auto yy = y;
                check(B<T>::gemv(t, m, n, a, A.data(), lda, x.data(), ix, b, yy.data(), iy) == 0 && close(yy, want, tol<T>(n)), tag<T>("gemv", {t, ix, iy}));
                // beta == 0: y not read (NaN there must not leak)
                yy.assign(yy.size(), fromZ<T>(cd(NAN, 0)));
                for (int i = 0; i < ly; ++i) want[vi(ly, iy, i)] -= Z(b) * Z(y[vi(ly, iy, i)]);
                std::vector<cd> w0(yy.size(), cd(NAN, 0));
                for (int i = 0; i < ly; ++i) w0[vi(ly, iy, i)] = want[vi(ly, iy, i)];
                bool ok = B<T>::gemv(t, m, n, a, A.data(), lda, x.data(), ix, T(0), yy.data(), iy) == 0;
                for (int i = 0; i < ly; ++i) ok = ok && std::abs(Z(yy[vi(ly, iy, i)]) - w0[vi(ly, iy, i)]) <= tol<T>(n) * 8;
                check(ok, tag<T>("gemv beta=0", {t, ix, iy}));
                // band
                for (int kl : {0, 2})
                    for (int ku : {1, 3}) {
                        const int ldb = kl + ku + 2;
                        auto Ab = rvec<T>(static_cast<size_t>(ldb) * n);
                        Mat G(m, n);
                        for (int j = 0; j < n; ++j)
                            for (int i = std::max(0, j - ku); i <= std::min(m - 1, j + kl); ++i) G(i, j) = Z(Ab[ku + i - j + static_cast<size_t>(j) * ldb]);
                        Mat oG = op(G, t);
                        auto wb = toZ(y);
                        for (int i = 0; i < ly; ++i) {
                            cd s = 0;
                            for (int j = 0; j < lx; ++j) s += oG(i, j) * Z(x[vi(lx, ix, j)]);
                            wb[vi(ly, iy, i)] = Z(a) * s + Z(b) * Z(y[vi(ly, iy, i)]);
                        }
                        yy = y;
                        check(B<T>::gbmv(t, m, n, kl, ku, a, Ab.data(), ldb, x.data(), ix, b, yy.data(), iy) == 0 && close(yy, wb, tol<T>(n)), tag<T>("gbmv", {t, kl, ku, ix, iy}));
                    }
            }
    // symmetric / Hermitian matrix-vector, full / band / packed
    for (int u : {0, 1})
        for (int ix : {1, -2})
            for (int iy : {1, 3}) {
                const T a = rnd<T>(), b = rnd<T>();
                auto x = rvec<T>(vlen(n, ix)), y = rvec<T>(vlen(n, iy));
                auto run = [&](const char* name, const Mat& S, auto call) {
                    auto want = toZ(y);
                    for (int i = 0; i < n; ++i) {
                        cd s = 0;
                        for (int j = 0; j < n; ++j) s += S(i, j) * Z(x[vi(n, ix, j)]);
                        want[vi(n, iy, i)] = Z(a) * s + Z(b) * Z(y[vi(n, iy, i)]);
                    }
                    auto yy = y;
                    check(call(yy.data()) == 0 && close(yy, want, tol<T>(n)), tag<T>(name, {u, ix, iy}));
                };
                const int lda = n + 1;
                auto A = rvec<T>(static_cast<size_t>(lda) * n);
                run("symv", symFull(A, u, FULL, n, lda, 0, false), [&](T* yy) { return B<T>::symv(u, n, a, A.data(), lda, x.data(), ix, b, yy, iy); });
                auto AP = rvec<T>(static_cast<size_t>(n) * (n + 1) / 2);
                for (int k : {0, 2}) {
                    const int ldb = k + 2;
                    auto Ab = rvec<T>(static_cast<size_t>(ldb) * n);
                    run(Ty<T>::cx ? "hbmv" : "sbmv", symFull(Ab, u, BAND, n, ldb, k, Ty<T>::cx), [&](T* yy) { return B<T>::sbmv(u, n, k, a, Ab.data(), ldb, x.data(), ix, b, yy, iy); });
                }
                run(Ty<T>::cx ? "hpmv" : "spmv", symFull(AP, u, PACKED, n, 0, 0, Ty<T>::cx), [&](T* yy) { return B<T>::spmv(u, n, a, AP.data(), x.data(), ix, b, yy, iy); });
                if constexpr (Ty<T>::cx)
                    run("hemv", symFull(A, u, FULL, n, lda, 0, true), [&](T* yy) { return B<T>::hemv(u, n, a, A.data(), lda, x.data(), ix, b, yy, iy); });
            }
    // ger / geru / gerc
    for (int ix : {1, -2})
        for (int iy : {2, -1})
            for (bool cj : {false, true}) {
                if (cj && !Ty<T>::cx) continue;
                const int lda = m + 1;
                auto A = rvec<T>(static_cast<size_t>(lda) * n);
                auto x = rvec<T>(vlen(m, ix)), y = rvec<T>(vlen(n, iy));
                const T a = rnd<T>();
                auto want = toZ(A);
                for (int j = 0; j < n; ++j)
                    for (int i = 0; i < m; ++i) {
                        const cd yv = Z(y[vi(n, iy, j)]);
                        want[i + static_cast<size_t>(j) * lda] += Z(a) * Z(x[vi(m, ix, i)]) * (cj ? std::conj(yv) : yv);
                    }
                check(B<T>::ger(m, n, a, x.data(), ix, y.data(), iy, A.data(), lda, cj) == 0 && close(A, want, tol<T>(2)), tag<T>(cj ? "gerc" : "ger", {ix, iy}));
            }
    // rank-1 / rank-2 updates of a stored triangle (full and packed): only the triangle changes
    for (int u : {0, 1})
        for (int ix : {1, -2}) {
            const int lda = n + 2, iy = -ix;
            auto x = rvec<T>(vlen(n, ix)), y = rvec<T>(vlen(n, iy));
            auto upd = [&](const char* name, auto A, int st, bool herm, bool two, cd a, auto call) {
                auto want = toZ(A);
                for (int j = 0; j < n; ++j)
                    for (int i = 0; i < n; ++i) {
                        if (!inTri<T>(u, st, 0, i, j)) continue;
                        const cd xi = Z(x[vi(n, ix, i)]), xj = Z(x[vi(n, ix, j)]);
                        const cd yi = Z(y[vi(n, iy, i)]), yj = Z(y[vi(n, iy, j)]);
                        cd v;
                        if (!two) v = a * xi * (herm ? std::conj(xj) : xj);
                        else v = herm ? a * xi * std::conj(yj) + std::conj(a) * yi * std::conj(xj) : a * (xi * yj + yi * xj);
                        cd& e = want[triIdx<T>(u, st, n, lda, 0, i, j)];
                        e += v;
                        if (herm && i == j) e = cd(e.real(), 0);
                    }
                check(call(A.data()) == 0 && close(A, want, tol<T>(4)), tag<T>(name, {u, ix}));
            };
            const T a = rnd<T>();
            const R ar = static_cast<R>(urand());
            auto A = rvec<T>(static_cast<size_t>(lda) * n);
            auto AP = rvec<T>(static_cast<size_t>(n) * (n + 1) / 2);
            upd("syr", A, FULL, false, false, Z(a), [&](T* p) { return B<T>::syr(u, n, a, x.data(), ix, p, lda); });
            upd("syr2", A, FULL, false, true, Z(a), [&](T* p) { return B<T>::syr2(u, n, a, x.data(), ix, y.data(), iy, p, lda); });
            if constexpr (Ty<T>::cx) {
                upd("her", A, FULL, true, false, cd(ar, 0), [&](T* p) { return B<T>::her(u, n, ar, x.data(), ix, p, lda); });
                upd("her2", A, FULL, true, true, Z(a), [&](T* p) { return B<T>::her2(u, n, a, x.data(), ix, y.data(), iy, p, lda); });
                upd("hpr", AP, PACKED, true, false, cd(ar, 0), [&](T* p) { return B<T>::spr(u, n, ar, x.data(), ix, p); });
                upd("hpr2", AP, PACKED, true, true, Z(a), [&](T* p) { return B<T>::spr2(u, n, a, x.data(), ix, y.data(), iy, p); });
            } else {
                upd("spr", AP, PACKED, false, false, Z(a), [&](T* p) { return B<T>::spr(u, n, a, x.data(), ix, p); });
                upd("spr2", AP, PACKED, false, true, Z(a), [&](T* p) { return B<T>::spr2(u, n, a, x.data(), ix, y.data(), iy, p); });
            }
        }
    // triangular multiply / solve: full, band, packed
    for (int u : {0, 1})
        for (int t : {0, 1, 2})
            for (int d : {0, 1})
                for (int ix : {1, -2}) {
                    auto tri = [&](const char* mv, const char* sv, int st, int k, int lda, auto A, auto mcall, auto scall) {
                        // well conditioned: a heavy diagonal
                        for (int i = 0; i < n; ++i)
                            if (inTri<T>(u, st, k, i, i)) A[triIdx<T>(u, st, n, lda, k, i, i)] = fromZ<T>(cd(4 + urand(), Ty<T>::cx ? urand() : 0));
                        const Mat O = op(triFull(A, u, st, n, lda, k, d == 1), t);
                        auto x = rvec<T>(vlen(n, ix));
                        auto want = toZ(x);
                        for (int i = 0; i < n; ++i) {
                            cd s = 0;
                            for (int j = 0; j < n; ++j) s += O(i, j) * Z(x[vi(n, ix, j)]);
                            want[vi(n, ix, i)] = s;
                        }
                        auto xx = x;
                        check(mcall(A.data(), xx.data()) == 0 && close(xx, want, tol<T>(n)), tag<T>(mv, {u, t, d, k, ix}));
                        // solve: op(A) x = b
                        const Mat Oi = inverse(O);
                        for (int i = 0; i < n; ++i) {
                            cd s = 0;
                            for (int j = 0; j < n; ++j) s += Oi(i, j) * Z(x[vi(n, ix, j)]);
                            want[vi(n, ix, i)] = s;
                        }
                        xx = x;
                        check(scall(A.data(), xx.data()) == 0 && close(xx, want, tol<T>(n * n)), tag<T>(sv, {u, t, d, k, ix}));
                    };
                    const int lda = n + 1;
                    tri("trmv", "trsv", FULL, 0, lda, rvec<T>(static_cast<size_t>(lda) * n),
                        [&](const T* A, T* xx) { return B<T>::trmv(u, t, d, n, A, lda, xx, ix); },
                        [&](const T* A, T* xx) { return B<T>::trsv(u, t, d, n, A, lda, xx, ix); });
                    for (int k : {1, 3}) {
                        const int ldb = k + 2;
                        tri("tbmv", "tbsv", BAND, k, ldb, rvec<T>(static_cast<size_t>(ldb) * n),
                            [&](const T* A, T* xx) { return B<T>::tbmv(u, t, d, n, k, A, ldb, xx, ix); },
                            [&](const T* A, T* xx) { return B<T>::tbsv(u, t, d, n, k, A, ldb, xx, ix); });
                    }
                    tri("tpmv", "tpsv", PACKED, 0, 0, rvec<T>(static_cast<size_t>(n) * (n + 1) / 2),
                        [&](const T* A, T* xx) { return B<T>::tpmv(u, t, d, n, A, 0, xx, ix); },
                        [&](const T* A, T* xx) { return B<T>::tpsv(u, t, d, n, A, 0, xx, ix); });
                }
    // argument checks
    {
        T one = fromZ<T>(1);
        auto A = rvec<T>(64), x = rvec<T>(8), y = rvec<T>(8);
        check(B<T>::gemv(3, 2, 2, one, A.data(), 2, x.data(), 1, one, y.data(), 1) == CUBLAS_STATUS_INVALID_VALUE, tag<T>("gemv bad trans", {}));
        check(B<T>::gemv(0, 4, 2, one, A.data(), 3, x.data(), 1, one, y.data(), 1) == CUBLAS_STATUS_INVALID_VALUE, tag<T>("gemv lda<m", {}));
        check(B<T>::gemv(0, 2, 2, one, A.data(), 2, x.data(), 0, one, y.data(), 1) == CUBLAS_STATUS_INVALID_VALUE, tag<T>("gemv incx=0", {}));
        check(B<T>::gemv(0, 0, 2, one, nullptr, 1, nullptr, 1, one, nullptr, 1) == 0, tag<T>("gemv m=0", {}));
        check(B<T>::symv(2, 2, one, A.data(), 2, x.data(), 1, one, y.data(), 1) == CUBLAS_STATUS_INVALID_VALUE, tag<T>("symv bad uplo", {}));
        check(B<T>::trsv(0, 0, 2, 2, A.data(), 2, x.data(), 1) == CUBLAS_STATUS_INVALID_VALUE, tag<T>("trsv bad diag", {}));
        check(B<T>::gbmv(0, 3, 3, 1, 1, one, A.data(), 2, x.data(), 1, one, y.data(), 1) == CUBLAS_STATUS_INVALID_VALUE, tag<T>("gbmv lda<kl+ku+1", {}));
    }
}

// ── Level 3 ──────────────────────────────────────────────────────────────────
template <class T> void level3() {
    using R = typename Ty<T>::R;
    const int m = 5, n = 4, k = 3;
    // gemm (and gemm3m, the 64-bit entry point)
    for (int ta : {0, 1, 2})
        for (int tb : {0, 1, 2}) {
            const int lda = (ta == 0 ? m : k) + 1, ldb = (tb == 0 ? k : n) + 2, ldc = m + 1;
            auto A = rvec<T>(static_cast<size_t>(lda) * (ta == 0 ? k : m));
            auto Bm = rvec<T>(static_cast<size_t>(ldb) * (tb == 0 ? n : k));
            auto C = rvec<T>(static_cast<size_t>(ldc) * n);
            const T a = rnd<T>(), b = rnd<T>();
            const Mat P = mul(op(general(A, ta == 0 ? m : k, ta == 0 ? k : m, lda), ta), op(general(Bm, tb == 0 ? k : n, tb == 0 ? n : k, ldb), tb));
            auto want = toZ(C);
            for (int j = 0; j < n; ++j) for (int i = 0; i < m; ++i) want[i + static_cast<size_t>(j) * ldc] = Z(a) * P(i, j) + Z(b) * Z(C[i + static_cast<size_t>(j) * ldc]);
            auto CC = C;
            check(B<T>::gemm(ta, tb, m, n, k, a, A.data(), lda, Bm.data(), ldb, b, CC.data(), ldc) == 0 && close(CC, want, tol<T>(k)), tag<T>("gemm", {ta, tb}));
            CC = C;
            check(B<T>::gemm64(ta, tb, m, n, k, a, A.data(), lda, Bm.data(), ldb, b, CC.data(), ldc) == 0 && close(CC, want, tol<T>(k)), tag<T>("gemm_64", {ta, tb}));
            if constexpr (Ty<T>::cx) {
                CC = C;
                check(B<T>::gemm3m(ta, tb, m, n, k, a, A.data(), lda, Bm.data(), ldb, b, CC.data(), ldc) == 0 && close(CC, want, tol<T>(k)), tag<T>("gemm3m", {ta, tb}));
            }
            // beta == 0 with NaN in C; k == 0 scales C only
            CC.assign(C.size(), fromZ<T>(cd(NAN, 0)));
            bool ok = B<T>::gemm(ta, tb, m, n, k, a, A.data(), lda, Bm.data(), ldb, T(0), CC.data(), ldc) == 0;
            for (int j = 0; j < n; ++j) for (int i = 0; i < m; ++i) ok = ok && std::abs(Z(CC[i + static_cast<size_t>(j) * ldc]) - Z(a) * P(i, j)) <= tol<T>(k) * 8;
            check(ok, tag<T>("gemm beta=0", {ta, tb}));
            CC = C;
            want = toZ(C);
            for (int j = 0; j < n; ++j) for (int i = 0; i < m; ++i) want[i + static_cast<size_t>(j) * ldc] *= Z(b);
            check(B<T>::gemm(ta, tb, m, n, 0, a, nullptr, lda, nullptr, ldb, b, CC.data(), ldc) == 0 && close(CC, want, tol<T>(1)), tag<T>("gemm k=0", {ta, tb}));
        }
    // larger float / double GEMM (the blocked kernels): 70 x 65 x 67
    {
        const int M = 70, N = 65, K = 67;
        for (int ta : {0, 1})
            for (int tb : {0, 2}) {
                const int lda = (ta == 0 ? M : K) + 3, ldb = (tb == 0 ? K : N) + 1, ldc = M + 2;
                auto A = rvec<T>(static_cast<size_t>(lda) * (ta == 0 ? K : M));
                auto Bm = rvec<T>(static_cast<size_t>(ldb) * (tb == 0 ? N : K));
                auto C = rvec<T>(static_cast<size_t>(ldc) * N);
                const T a = rnd<T>(), b = rnd<T>();
                const Mat P = mul(op(general(A, ta == 0 ? M : K, ta == 0 ? K : M, lda), ta), op(general(Bm, tb == 0 ? K : N, tb == 0 ? N : K, ldb), tb));
                auto want = toZ(C);
                for (int j = 0; j < N; ++j) for (int i = 0; i < M; ++i) want[i + static_cast<size_t>(j) * ldc] = Z(a) * P(i, j) + Z(b) * Z(C[i + static_cast<size_t>(j) * ldc]);
                check(B<T>::gemm(ta, tb, M, N, K, a, A.data(), lda, Bm.data(), ldb, b, C.data(), ldc) == 0 && close(C, want, tol<T>(K)), tag<T>("gemm large", {ta, tb}));
            }
    }
    // symm / hemm
    for (int s : {0, 1})
        for (int u : {0, 1}) {
            const int ka = s == 0 ? m : n, lda = ka + 1, ldb = m + 2, ldc = m;
            auto A = rvec<T>(static_cast<size_t>(lda) * ka), Bm = rvec<T>(static_cast<size_t>(ldb) * n), C = rvec<T>(static_cast<size_t>(ldc) * n);
            const T a = rnd<T>(), b = rnd<T>();
            for (bool herm : {false, true}) {
                if (herm && !Ty<T>::cx) continue;
                const Mat S = symFull(A, u, FULL, ka, lda, 0, herm), G = general(Bm, m, n, ldb);
                const Mat P = s == 0 ? mul(S, G) : mul(G, S);
                auto want = toZ(C);
                for (int j = 0; j < n; ++j) for (int i = 0; i < m; ++i) want[i + static_cast<size_t>(j) * ldc] = Z(a) * P(i, j) + Z(b) * Z(C[i + static_cast<size_t>(j) * ldc]);
                auto CC = C;
                int st;
                if constexpr (Ty<T>::cx) st = herm ? B<T>::hemm(s, u, m, n, a, A.data(), lda, Bm.data(), ldb, b, CC.data(), ldc)
                                                    : B<T>::symm(s, u, m, n, a, A.data(), lda, Bm.data(), ldb, b, CC.data(), ldc);
                else st = B<T>::symm(s, u, m, n, a, A.data(), lda, Bm.data(), ldb, b, CC.data(), ldc);
                check(st == 0 && close(CC, want, tol<T>(ka)), tag<T>(herm ? "hemm" : "symm", {s, u}));
            }
        }
    // syrk / syr2k / syrkx and the Hermitian forms: only the uplo triangle of C is written
    for (int u : {0, 1})
        for (int t : {0, 1, 2}) {
            const int rows = t == 0 ? n : k, cols = t == 0 ? k : n, lda = rows + 1, ldc = n + 2;
            auto A = rvec<T>(static_cast<size_t>(lda) * cols), Bm = rvec<T>(static_cast<size_t>(lda) * cols), C = rvec<T>(static_cast<size_t>(ldc) * n);
            const T a = rnd<T>(), b = rnd<T>();
            const R ar = static_cast<R>(urand()), br = static_cast<R>(urand());
            auto rank = [&](const char* name, int kind, bool herm, cd al, cd be, auto call) {
                // op(X) = X (N) or X^T (T, or X^H for the Hermitian forms); syrk's C on complex is X^T
                const int oT = t == 0 ? 0 : (herm ? 2 : 1);
                const Mat OA = op(general(A, rows, cols, lda), oT), OB = op(general(Bm, rows, cols, lda), oT);
                const int h = herm ? 2 : 1;
                Mat P = kind == 0 ? mul(OA, op(OA, h)) : mul(OA, op(OB, h));
                if (kind == 1) {
                    const Mat Q = mul(OB, op(OA, h));
                    for (int j = 0; j < n; ++j) for (int i = 0; i < n; ++i) P(i, j) = al * P(i, j) + (herm ? std::conj(al) : al) * Q(i, j);
                } else {
                    for (auto& v : P.a) v *= al;
                }
                auto want = toZ(C);
                for (int j = 0; j < n; ++j)
                    for (int i = 0; i < n; ++i)
                        if (u == 1 ? i <= j : i >= j) {
                            cd& w = want[i + static_cast<size_t>(j) * ldc];
                            w = P(i, j) + be * w;
                            if (herm && i == j) w = cd(w.real(), 0);
                        }
                auto CC = C;
                check(call(CC.data()) == 0 && close(CC, want, tol<T>(2 * k)), tag<T>(name, {u, t}));
            };
            rank("syrk", 0, false, Z(a), Z(b), [&](T* c) { return B<T>::syrk(u, t, n, k, a, A.data(), lda, b, c, ldc); });
            rank("syr2k", 1, false, Z(a), Z(b), [&](T* c) { return B<T>::syr2k(u, t, n, k, a, A.data(), lda, Bm.data(), lda, b, c, ldc); });
            rank("syrkx", 2, false, Z(a), Z(b), [&](T* c) { return B<T>::syrkx(u, t, n, k, a, A.data(), lda, Bm.data(), lda, b, c, ldc); });
            if constexpr (Ty<T>::cx) {
                if (t == 1) continue;   // the Hermitian forms: N or C
                rank("herk", 0, true, cd(ar, 0), cd(br, 0), [&](T* c) { return B<T>::herk(u, t, n, k, ar, A.data(), lda, br, c, ldc); });
                rank("her2k", 1, true, Z(a), cd(br, 0), [&](T* c) { return B<T>::her2k(u, t, n, k, a, A.data(), lda, Bm.data(), lda, br, c, ldc); });
                rank("herkx", 2, true, Z(a), cd(br, 0), [&](T* c) { return B<T>::herkx(u, t, n, k, a, A.data(), lda, Bm.data(), lda, br, c, ldc); });
            }
        }
    // trmm (out of place and in place) / trsm, every side, fill, op, diagonal
    for (int s : {0, 1})
        for (int u : {0, 1})
            for (int t : {0, 1, 2})
                for (int d : {0, 1}) {
                    const int ka = s == 0 ? m : n, lda = ka + 1, ldb = m + 1, ldc = m + 3;
                    auto A = rvec<T>(static_cast<size_t>(lda) * ka);
                    for (int i = 0; i < ka; ++i) A[i + static_cast<size_t>(i) * lda] = fromZ<T>(cd(4 + urand(), Ty<T>::cx ? urand() : 0));
                    auto Bm = rvec<T>(static_cast<size_t>(ldb) * n), C = rvec<T>(static_cast<size_t>(ldc) * n);
                    const T a = rnd<T>();
                    const Mat O = op(triFull(A, u, FULL, ka, lda, 0, d == 1), t), G = general(Bm, m, n, ldb);
                    const Mat P = s == 0 ? mul(O, G) : mul(G, O);
                    auto want = toZ(C);
                    for (int j = 0; j < n; ++j) for (int i = 0; i < m; ++i) want[i + static_cast<size_t>(j) * ldc] = Z(a) * P(i, j);
                    auto CC = C;
                    check(B<T>::trmm(s, u, t, d, m, n, a, A.data(), lda, Bm.data(), ldb, CC.data(), ldc) == 0 && close(CC, want, tol<T>(ka)), tag<T>("trmm", {s, u, t, d}));
                    auto BB = Bm;
                    auto wantB = toZ(Bm);
                    for (int j = 0; j < n; ++j) for (int i = 0; i < m; ++i) wantB[i + static_cast<size_t>(j) * ldb] = Z(a) * P(i, j);
                    check(B<T>::trmm(s, u, t, d, m, n, a, A.data(), lda, BB.data(), ldb, BB.data(), ldb) == 0 && close(BB, wantB, tol<T>(ka)), tag<T>("trmm in place", {s, u, t, d}));
                    // trsm: X = alpha op(A)^-1 B (left) or alpha B op(A)^-1 (right)
                    const Mat Oi = inverse(O);
                    const Mat X = s == 0 ? mul(Oi, G) : mul(G, Oi);
                    BB = Bm;
                    for (int j = 0; j < n; ++j) for (int i = 0; i < m; ++i) wantB[i + static_cast<size_t>(j) * ldb] = Z(a) * X(i, j);
                    check(B<T>::trsm(s, u, t, d, m, n, a, A.data(), lda, BB.data(), ldb) == 0 && close(BB, wantB, tol<T>(ka * ka)), tag<T>("trsm", {s, u, t, d}));
                    // trsmBatched over 3 copies
                    std::vector<std::vector<T>> Bs(3, Bm);
                    std::vector<const T*> Ap(3, A.data());
                    std::vector<T*> Bp;
                    for (auto& v : Bs) Bp.push_back(v.data());
                    bool ok = B<T>::trsmBatched(s, u, t, d, m, n, a, Ap.data(), lda, Bp.data(), ldb, 3) == 0;
                    for (auto& v : Bs) ok = ok && close(v, wantB, tol<T>(ka * ka));
                    check(ok, tag<T>("trsmBatched", {s, u, t, d}));
                }
    // geam (incl. in place and B == NULL with beta == 0), dgmm
    for (int ta : {0, 1, 2})
        for (int tb : {0, 1, 2}) {
            const int lda = (ta == 0 ? m : n) + 1, ldb = (tb == 0 ? m : n) + 2, ldc = m + 1;
            auto A = rvec<T>(static_cast<size_t>(lda) * (ta == 0 ? n : m)), Bm = rvec<T>(static_cast<size_t>(ldb) * (tb == 0 ? n : m));
            auto C = rvec<T>(static_cast<size_t>(ldc) * n);
            const T a = rnd<T>(), b = rnd<T>();
            const Mat OA = op(general(A, ta == 0 ? m : n, ta == 0 ? n : m, lda), ta), OB = op(general(Bm, tb == 0 ? m : n, tb == 0 ? n : m, ldb), tb);
            auto want = toZ(C);
            for (int j = 0; j < n; ++j) for (int i = 0; i < m; ++i) want[i + static_cast<size_t>(j) * ldc] = Z(a) * OA(i, j) + Z(b) * OB(i, j);
            auto CC = C;
            check(B<T>::geam(ta, tb, m, n, a, A.data(), lda, b, Bm.data(), ldb, CC.data(), ldc) == 0 && close(CC, want, tol<T>(2)), tag<T>("geam", {ta, tb}));
            for (int j = 0; j < n; ++j) for (int i = 0; i < m; ++i) want[i + static_cast<size_t>(j) * ldc] = Z(a) * OA(i, j);
            CC = C;
            check(B<T>::geam(ta, tb, m, n, a, A.data(), lda, T(0), nullptr, ldb, CC.data(), ldc) == 0 && close(CC, want, tol<T>(2)), tag<T>("geam B=NULL", {ta, tb}));
            if (ta == 0) {   // C == A
                auto AA = A;
                auto wA = toZ(A);
                for (int j = 0; j < n; ++j) for (int i = 0; i < m; ++i) wA[i + static_cast<size_t>(j) * lda] = Z(a) * OA(i, j) + Z(b) * OB(i, j);
                check(B<T>::geam(ta, tb, m, n, a, AA.data(), lda, b, Bm.data(), ldb, AA.data(), lda) == 0 && close(AA, wA, tol<T>(2)), tag<T>("geam in place", {tb}));
            }
        }
    for (int s : {0, 1})
        for (int ix : {1, -2, 0}) {
            const int lda = m + 1, ldc = m + 2, lx = s == 0 ? m : n;
            auto A = rvec<T>(static_cast<size_t>(lda) * n), x = rvec<T>(vlen(lx, ix)), C = rvec<T>(static_cast<size_t>(ldc) * n);
            auto want = toZ(C);
            for (int j = 0; j < n; ++j)
                for (int i = 0; i < m; ++i) {
                    const int e = s == 0 ? i : j;
                    const cd xe = ix == 0 ? Z(x[0]) : Z(x[vi(lx, ix, e)]);
                    want[i + static_cast<size_t>(j) * ldc] = Z(A[i + static_cast<size_t>(j) * lda]) * xe;
                }
            check(B<T>::dgmm(s, m, n, A.data(), lda, x.data(), ix, C.data(), ldc) == 0 && close(C, want, tol<T>(1)), tag<T>("dgmm", {s, ix}));
        }
    // packed <-> full triangle
    for (int u : {0, 1}) {
        const int lda = n + 2;
        auto AP = rvec<T>(static_cast<size_t>(n) * (n + 1) / 2), A = rvec<T>(static_cast<size_t>(lda) * n);
        auto want = toZ(A);
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i)
                if (u == 1 ? i <= j : i >= j) want[i + static_cast<size_t>(j) * lda] = Z(AP[triIdx<T>(u, PACKED, n, 0, 0, i, j)]);
        auto AA = A;
        check(B<T>::tpttr(u, n, AP.data(), AA.data(), lda) == 0 && close(AA, want, 0), tag<T>("tpttr", {u}));
        std::vector<T> back(AP.size());
        check(B<T>::trttp(u, n, AA.data(), lda, back.data()) == 0 && close(back, toZ(AP), 0), tag<T>("trttp", {u}));
    }
    // argument checks
    {
        T one = fromZ<T>(1);
        auto A = rvec<T>(64), Bm = rvec<T>(64), C = rvec<T>(64);
        check(B<T>::gemm(0, 0, 4, 2, 2, one, A.data(), 3, Bm.data(), 2, one, C.data(), 4) == CUBLAS_STATUS_INVALID_VALUE, tag<T>("gemm lda<m", {}));
        check(B<T>::gemm(0, 0, -1, 2, 2, one, A.data(), 3, Bm.data(), 2, one, C.data(), 4) == CUBLAS_STATUS_INVALID_VALUE, tag<T>("gemm m<0", {}));
        check(B<T>::gemm(0, 5, 2, 2, 2, one, A.data(), 3, Bm.data(), 2, one, C.data(), 4) == CUBLAS_STATUS_INVALID_VALUE, tag<T>("gemm bad transb", {}));
        check(B<T>::trsm(2, 0, 0, 0, 2, 2, one, A.data(), 2, Bm.data(), 2) == CUBLAS_STATUS_INVALID_VALUE, tag<T>("trsm bad side", {}));
        check(B<T>::syrk(0, 0, 3, 2, one, A.data(), 2, one, C.data(), 3) == CUBLAS_STATUS_INVALID_VALUE, tag<T>("syrk lda<n", {}));
        check(B<T>::trmm(0, 0, 0, 0, 2, 2, one, A.data(), 2, Bm.data(), 2, C.data(), 1) == CUBLAS_STATUS_INVALID_VALUE, tag<T>("trmm ldc<m", {}));
        check(B<T>::geam(1, 0, 2, 2, one, A.data(), 2, one, Bm.data(), 2, A.data(), 2) == CUBLAS_STATUS_INVALID_VALUE, tag<T>("geam C==A with A^T", {}));
    }
}

// ── batched forms and the LAPACK-like routines ───────────────────────────────
template <class T> void batched() {
    const int m = 4, n = 3, k = 5, cnt = 3;
    const int lda = m + 1, ldb = k + 1, ldc = m + 2;
    const long long sa = static_cast<long long>(lda) * k + 3, sb = static_cast<long long>(ldb) * n + 1, sc = static_cast<long long>(ldc) * n + 2;
    auto A = rvec<T>(sa * cnt), Bm = rvec<T>(sb * cnt), C = rvec<T>(sc * cnt);
    const T a = rnd<T>(), b = rnd<T>();
    auto want = toZ(C);
    for (int q = 0; q < cnt; ++q) {
        const Mat P = mul(general(std::vector<T>(A.begin() + q * sa, A.begin() + q * sa + lda * k), m, k, lda),
                          general(std::vector<T>(Bm.begin() + q * sb, Bm.begin() + q * sb + ldb * n), k, n, ldb));
        for (int j = 0; j < n; ++j) for (int i = 0; i < m; ++i) {
            cd& w = want[q * sc + i + static_cast<size_t>(j) * ldc];
            w = Z(a) * P(i, j) + Z(b) * w;
        }
    }
    auto CC = C;
    check(B<T>::gemmStrided(0, 0, m, n, k, a, A.data(), lda, sa, Bm.data(), ldb, sb, b, CC.data(), ldc, sc, cnt) == 0 && close(CC, want, tol<T>(k)), tag<T>("gemmStridedBatched", {}));
    CC = C;
    std::vector<const T*> Ap, Bp;
    std::vector<T*> Cp;
    for (int q = 0; q < cnt; ++q) { Ap.push_back(A.data() + q * sa); Bp.push_back(Bm.data() + q * sb); Cp.push_back(CC.data() + q * sc); }
    check(B<T>::gemmBatched(0, 0, m, n, k, a, Ap.data(), lda, Bp.data(), ldb, b, Cp.data(), ldc, cnt) == 0 && close(CC, want, tol<T>(k)), tag<T>("gemmBatched", {}));
    check(B<T>::gemmBatched(0, 0, m, n, k, a, Ap.data(), lda, Bp.data(), ldb, b, Cp.data(), ldc, -1) == CUBLAS_STATUS_INVALID_VALUE, tag<T>("gemmBatched count<0", {}));
    // gemv batched: y_q = a op(A_q) x_q + b y_q
    for (int t : {0, 2}) {
        const int lx = t == 0 ? k : m, ly = t == 0 ? m : k;
        const long long sx = lx * 2 + 1, sy = ly + 2;
        auto x = rvec<T>(sx * cnt), y = rvec<T>(sy * cnt);
        auto wy = toZ(y);
        for (int q = 0; q < cnt; ++q) {
            const Mat O = op(general(std::vector<T>(A.begin() + q * sa, A.begin() + q * sa + lda * k), m, k, lda), t);
            for (int i = 0; i < ly; ++i) {
                cd s = 0;
                for (int j = 0; j < lx; ++j) s += O(i, j) * Z(x[q * sx + j * 2]);
                wy[q * sy + i] = Z(a) * s + Z(b) * Z(y[q * sy + i]);
            }
        }
        auto yy = y;
        check(B<T>::gemvStrided(t, m, k, a, A.data(), lda, sa, x.data(), 2, sx, b, yy.data(), 1, sy, cnt) == 0 && close(yy, wy, tol<T>(k)), tag<T>("gemvStridedBatched", {t}));
        yy = y;
        std::vector<const T*> xp;
        std::vector<T*> yp;
        for (int q = 0; q < cnt; ++q) { xp.push_back(x.data() + q * sx); yp.push_back(yy.data() + q * sy); }
        check(B<T>::gemvBatched(t, m, k, a, Ap.data(), lda, xp.data(), 2, b, yp.data(), 1, cnt) == 0 && close(yy, wy, tol<T>(k)), tag<T>("gemvBatched", {t}));
    }
    // LU: getrf (pivoted and not), getrs (N/T/C), getri, matinv
    {
        const int N = 5, ld = 7, nrhs = 2, ldB = 6;
        std::vector<std::vector<T>> As(cnt), LU(cnt);
        std::vector<T*> LUp;
        for (int q = 0; q < cnt; ++q) {
            As[q] = rvec<T>(static_cast<size_t>(ld) * N);
            for (int i = 0; i < N; ++i) As[q][i + static_cast<size_t>(i) * ld] = fromZ<T>(Z(As[q][i + static_cast<size_t>(i) * ld]) + cd(q == 1 ? 0 : 2, 0));
            LU[q] = As[q];
            LUp.push_back(LU[q].data());
        }
        std::vector<int> piv(N * cnt), info(cnt, -7);
        check(B<T>::getrf(N, LUp.data(), ld, piv.data(), info.data(), cnt) == 0, tag<T>("getrfBatched status", {}));
        bool ok = true;
        for (int q = 0; q < cnt; ++q) {
            // P A = L U, P from the 1-based pivots in order
            Mat L(N, N), U(N, N), PA = general(As[q], N, N, ld);
            for (int j = 0; j < N; ++j) for (int i = 0; i < N; ++i) {
                const cd v = Z(LU[q][i + static_cast<size_t>(j) * ld]);
                if (i > j) L(i, j) = v; else U(i, j) = v;
                if (i == j) L(i, j) = 1;
            }
            for (int i = 0; i < N; ++i) {
                const int p = piv[q * N + i] - 1;
                ok = ok && p >= i && p < N;
                if (p >= 0 && p < N) for (int j = 0; j < N; ++j) std::swap(PA(i, j), PA(p, j));
            }
            const Mat LUm = mul(L, U);
            for (int j = 0; j < N; ++j) for (int i = 0; i < N; ++i) ok = ok && std::abs(LUm(i, j) - PA(i, j)) <= tol<T>(N * N) * 8;
            ok = ok && info[q] == 0;
        }
        check(ok, tag<T>("getrfBatched P A = L U", {}));
        for (int t : {0, 1, 2}) {
            std::vector<std::vector<T>> Bs(cnt);
            std::vector<T*> Bp2;
            std::vector<std::vector<cd>> wants(cnt);
            for (int q = 0; q < cnt; ++q) {
                Bs[q] = rvec<T>(static_cast<size_t>(ldB) * nrhs);
                const Mat X = mul(inverse(op(general(As[q], N, N, ld), t)), general(Bs[q], N, nrhs, ldB));
                wants[q] = toZ(Bs[q]);
                for (int j = 0; j < nrhs; ++j) for (int i = 0; i < N; ++i) wants[q][i + static_cast<size_t>(j) * ldB] = X(i, j);
                Bp2.push_back(Bs[q].data());
            }
            int inf = -9;
            std::vector<const T*> LUc(LUp.begin(), LUp.end());
            ok = B<T>::getrs(t, N, nrhs, LUc.data(), ld, piv.data(), Bp2.data(), ldB, &inf, cnt) == 0 && inf == 0;
            for (int q = 0; q < cnt; ++q) ok = ok && close(Bs[q], wants[q], tol<T>(N * N * 4));
            check(ok, tag<T>("getrsBatched", {t}));
        }
        std::vector<std::vector<T>> Inv(cnt, std::vector<T>(static_cast<size_t>(ld) * N)), Inv2 = Inv;
        std::vector<T*> Ip, Ip2;
        for (int q = 0; q < cnt; ++q) { Ip.push_back(Inv[q].data()); Ip2.push_back(Inv2[q].data()); }
        std::vector<const T*> LUc(LUp.begin(), LUp.end()), Ac;
        for (auto& v : As) Ac.push_back(v.data());
        info.assign(cnt, -7);
        ok = B<T>::getri(N, LUc.data(), ld, piv.data(), Ip.data(), ld, info.data(), cnt) == 0;
        std::vector<int> info2(cnt, -7);
        ok = ok && B<T>::matinv(N, Ac.data(), ld, Ip2.data(), ld, info2.data(), cnt) == 0;
        bool ok2 = ok;
        for (int q = 0; q < cnt; ++q) {
            const Mat W = inverse(general(As[q], N, N, ld));
            for (int j = 0; j < N; ++j) for (int i = 0; i < N; ++i) {
                ok = ok && std::abs(Z(Inv[q][i + static_cast<size_t>(j) * ld]) - W(i, j)) <= tol<T>(N * N * 4) * (1 + std::abs(W(i, j))) * 4;
                ok2 = ok2 && std::abs(Z(Inv2[q][i + static_cast<size_t>(j) * ld]) - W(i, j)) <= tol<T>(N * N * 4) * (1 + std::abs(W(i, j))) * 4;
            }
            ok = ok && info[q] == 0;
            ok2 = ok2 && info2[q] == 0;
        }
        check(ok, tag<T>("getriBatched", {}));
        check(ok2, tag<T>("matinvBatched", {}));
        check(B<T>::matinv(33, Ac.data(), 33, Ip2.data(), 33, info2.data(), cnt) == CUBLAS_STATUS_INVALID_VALUE, tag<T>("matinvBatched n>32", {}));
        // a singular matrix: info = the first zero pivot (1-based), no pivoting when P is NULL
        std::vector<T> S(static_cast<size_t>(ld) * N, T(0));
        for (int i = 0; i < N; ++i) for (int j = 0; j < N; ++j) S[i + static_cast<size_t>(j) * ld] = (j == 2) ? T(0) : rnd<T>();
        std::vector<T*> Sp{S.data()};
        int sinfo = -1;
        std::vector<int> sp(N);
        check(B<T>::getrf(N, Sp.data(), ld, sp.data(), &sinfo, 1) == 0 && sinfo == 3, tag<T>("getrf singular info", {sinfo}));
        std::vector<T> D(static_cast<size_t>(ld) * N, T(0)), D0;
        for (int i = 0; i < N; ++i) for (int j = 0; j < N; ++j) D[i + static_cast<size_t>(j) * ld] = fromZ<T>(i == j ? cd(5 + i, 0) : cd(urand(), 0));
        D0 = D;
        std::vector<T*> Dp{D.data()};
        sinfo = -1;
        ok = B<T>::getrf(N, Dp.data(), ld, nullptr, &sinfo, 1) == 0 && sinfo == 0;
        {   // no pivoting: L U = A
            Mat L(N, N), U(N, N);
            for (int j = 0; j < N; ++j) for (int i = 0; i < N; ++i) {
                const cd v = Z(D[i + static_cast<size_t>(j) * ld]);
                if (i > j) L(i, j) = v; else U(i, j) = v;
                if (i == j) L(i, j) = 1;
            }
            const Mat P = mul(L, U), A0 = general(D0, N, N, ld);
            for (int j = 0; j < N; ++j) for (int i = 0; i < N; ++i) ok = ok && std::abs(P(i, j) - A0(i, j)) <= tol<T>(N * N) * 8;
        }
        check(ok, tag<T>("getrf no pivoting", {}));
    }
    // QR: geqrf, then gels (least squares)
    {
        const int M = 6, N = 4, ld = 8, nrhs = 2, ldC = 7;
        std::vector<std::vector<T>> As(cnt), Q(cnt), taus(cnt, std::vector<T>(N));
        std::vector<T*> Qp, Tp;
        for (int q = 0; q < cnt; ++q) { As[q] = rvec<T>(static_cast<size_t>(ld) * N); Q[q] = As[q]; Qp.push_back(Q[q].data()); Tp.push_back(taus[q].data()); }
        int inf = -9;
        bool ok = B<T>::geqrf(M, N, Qp.data(), ld, Tp.data(), &inf, cnt) == 0 && inf == 0;
        for (int q = 0; q < cnt && ok; ++q) {
            // Q = H1 ... Hn, H_i = I - tau_i v_i v_i^H; check Q R = A
            Mat Qm(M, M);
            for (int i = 0; i < M; ++i) Qm(i, i) = 1;
            for (int i = 0; i < N; ++i) {
                std::vector<cd> v(M, 0);
                v[i] = 1;
                for (int r = i + 1; r < M; ++r) v[r] = Z(Q[q][r + static_cast<size_t>(i) * ld]);
                Mat H(M, M);
                for (int c = 0; c < M; ++c) for (int r = 0; r < M; ++r) H(r, c) = (r == c ? 1.0 : 0.0) - Z(taus[q][i]) * v[r] * std::conj(v[c]);
                Qm = mul(Qm, H);
            }
            Mat Rm(M, N);
            for (int j = 0; j < N; ++j) for (int i = 0; i <= std::min(j, M - 1); ++i) Rm(i, j) = Z(Q[q][i + static_cast<size_t>(j) * ld]);
            const Mat QR = mul(Qm, Rm), A0 = general(As[q], M, N, ld);
            for (int j = 0; j < N; ++j) for (int i = 0; i < M; ++i) ok = ok && std::abs(QR(i, j) - A0(i, j)) <= tol<T>(M * N) * 8;
        }
        check(ok, tag<T>("geqrfBatched Q R = A", {}));
        // gels: x minimizes ||C - A x||: the normal equations A^H A x = A^H C
        std::vector<std::vector<T>> Cs(cnt), Ag(cnt);
        std::vector<T*> Cp2, Agp;
        std::vector<std::vector<cd>> wants(cnt);
        for (int q = 0; q < cnt; ++q) {
            Ag[q] = As[q];
            Cs[q] = rvec<T>(static_cast<size_t>(ldC) * nrhs);
            const Mat A0 = general(As[q], M, N, ld), AH = op(A0, 2);
            const Mat X = mul(inverse(mul(AH, A0)), mul(AH, general(Cs[q], M, nrhs, ldC)));
            wants[q] = toZ(Cs[q]);
            for (int j = 0; j < nrhs; ++j) for (int i = 0; i < N; ++i) wants[q][i + static_cast<size_t>(j) * ldC] = X(i, j);
            Cp2.push_back(Cs[q].data());
            Agp.push_back(Ag[q].data());
        }
        std::vector<int> dinfo(cnt, -5);
        inf = -9;
        ok = B<T>::gels(M, N, nrhs, Agp.data(), ld, Cp2.data(), ldC, &inf, dinfo.data(), cnt) == 0 && inf == 0;
        for (int q = 0; q < cnt; ++q) {
            ok = ok && dinfo[q] == 0;
            for (int j = 0; j < nrhs; ++j) for (int i = 0; i < N; ++i)
                ok = ok && std::abs(Z(Cs[q][i + static_cast<size_t>(j) * ldC]) - wants[q][i + static_cast<size_t>(j) * ldC]) <= tol<T>(M * N * 8) * 16;
        }
        check(ok, tag<T>("gelsBatched", {}));
        inf = 0;
        check(B<T>::gels(3, 4, 1, Agp.data(), ld, Cp2.data(), ldC, &inf, dinfo.data(), cnt) == CUBLAS_STATUS_INVALID_VALUE && inf == -4, tag<T>("gelsBatched m<n", {inf}));
    }
}

// ── rotg, rotm, rotmg ────────────────────────────────────────────────────────
static void givens() {
    for (auto ab : {std::pair<float, float>{3, 4}, {-5, 2}, {0, 2}, {0, 0}, {1e-20f, 1}}) {
        float a = ab.first, b = ab.second, c, s;
        check(cublasSrotg_v2(g_h, &a, &b, &c, &s) == 0, "Srotg status");
        // [c s; -s c] [a0; b0] = [r; 0], c^2 + s^2 = 1
        const float r = a;
        check(std::fabs(c * ab.first + s * ab.second - r) <= 1e-5f * (1 + std::fabs(r)) && std::fabs(-s * ab.first + c * ab.second) <= 1e-5f * (1 + std::fabs(r)) &&
                  std::fabs(c * c + s * s - 1) <= 1e-6f,
              "Srotg " + std::to_string(ab.first) + "," + std::to_string(ab.second));
    }
    for (auto ab : {std::pair<zd, zd>{{1, 2}, {3, -1}}, {{0, 0}, {2, 1}}, {{-2, 0.5}, {0, 0}}}) {
        zd a = ab.first, b = ab.second, s;
        double c;
        check(cublasZrotg_v2(g_h, reinterpret_cast<cuDoubleComplex*>(&a), reinterpret_cast<cuDoubleComplex*>(&b), &c, reinterpret_cast<cuDoubleComplex*>(&s)) == 0, "Zrotg status");
        // [c s; -conj(s) c] [a0; b0] = [r; 0]; r = (a0/|a0|) ||(a0, b0)|| (a0 != 0), b0 (a0 == 0)
        const zd r = a;
        const zd want = std::abs(ab.first) == 0 ? ab.second : ab.first / std::abs(ab.first) * std::sqrt(std::norm(ab.first) + std::norm(ab.second));
        check(std::abs(c * ab.first + s * ab.second - r) < 1e-12 && std::abs(-std::conj(s) * ab.first + c * ab.second) < 1e-12 && std::abs(r - want) < 1e-12,
              "Zrotg");
    }
    // rotmg then rotm: H [sqrt(d1) x1; sqrt(d2) y1] zeroes the second component
    for (auto v : {std::array<double, 4>{2, 3, 1.5, -0.7}, {1, 1, 0.1, 5}, {4, 0.5, -2, 0.3}}) {
        double d1 = v[0], d2 = v[1], x1 = v[2], y1 = v[3], p[5] = {};
        check(cublasDrotmg_v2(g_h, &d1, &d2, &x1, &y1, p) == 0, "Drotmg status");
        double h11, h12, h21, h22;
        if (p[0] == -1) { h11 = p[1]; h21 = p[2]; h12 = p[3]; h22 = p[4]; }
        else if (p[0] == 0) { h11 = 1; h21 = p[2]; h12 = p[3]; h22 = 1; }
        else if (p[0] == 1) { h11 = p[1]; h21 = -1; h12 = 1; h22 = p[4]; }
        else { h11 = 1; h21 = 0; h12 = 0; h22 = 1; }
        check(std::fabs(h21 * v[2] + h22 * v[3]) < 1e-12 && std::fabs(h11 * v[2] + h12 * v[3] - x1) < 1e-12, "Drotmg zeroes y");
        double x[3] = {v[2], 1, 2}, y[3] = {v[3], -1, 0.5};
        check(cublasDrotm_v2(g_h, 3, x, 1, y, 1, p) == 0 && std::fabs(y[0]) < 1e-12 && std::fabs(x[1] - (h11 * 1 + h12 * -1)) < 1e-12 &&
                  std::fabs(y[2] - (h21 * 2 + h22 * 0.5)) < 1e-12,
              "Drotm applies H");
    }
}

// ── half / bfloat16 / int8 and the Ex calls ─────────────────────────────────────
static uint16_t f2h(float f) {   // round to nearest even, normal range
    uint32_t u; std::memcpy(&u, &f, 4);
    const uint32_t s = (u >> 16) & 0x8000u;
    int e = static_cast<int>((u >> 23) & 0xff) - 127 + 15;
    uint32_t mnt = u & 0x7fffffu;
    if (f == 0) return static_cast<uint16_t>(s);
    uint32_t h = s | (static_cast<uint32_t>(e) << 10) | (mnt >> 13);
    const uint32_t rem = mnt & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1))) ++h;
    return static_cast<uint16_t>(h);
}
static float h2f(uint16_t h) {
    const uint32_t s = (h & 0x8000u) << 16, e = (h >> 10) & 0x1f, mnt = h & 0x3ff;
    if (e == 0) { float v = std::ldexp(static_cast<float>(mnt), -24); return s ? -v : v; }
    const uint32_t u = s | ((e - 15 + 127) << 23) | (mnt << 13);
    float f; std::memcpy(&f, &u, 4); return f;
}
static uint16_t f2bf(float f) { uint32_t u; std::memcpy(&u, &f, 4); return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1)) >> 16); }
static float bf2f(uint16_t b) { const uint32_t u = static_cast<uint32_t>(b) << 16; float f; std::memcpy(&f, &u, 4); return f; }

static void mixed() {
    const int m = 5, n = 4, k = 6, lda = m, ldb = k, ldc = m;
    std::vector<uint16_t> Ah(lda * k), Bh(ldb * n), Ab(lda * k), Bb(ldb * n);
    std::vector<int8_t> Ai(lda * k), Bi(ldb * n);
    for (auto& v : Ah) v = f2h(static_cast<float>(urand()));
    for (auto& v : Bh) v = f2h(static_cast<float>(urand()));
    for (auto& v : Ab) v = f2bf(static_cast<float>(urand()));
    for (auto& v : Bb) v = f2bf(static_cast<float>(urand()));
    for (auto& v : Ai) v = static_cast<int8_t>(static_cast<int>(urand() * 120));
    for (auto& v : Bi) v = static_cast<int8_t>(static_cast<int>(urand() * 120));
    auto ref = [&](auto ga, auto gb, double al) {
        std::vector<double> C(ldc * n);
        for (int j = 0; j < n; ++j) for (int i = 0; i < m; ++i) {
            double s = 0;
            for (int l = 0; l < k; ++l) s += ga(i + l * lda) * gb(l + j * ldb);
            C[i + j * ldc] = al * s;
        }
        return C;
    };
    {   // half in, float out, float compute
        std::vector<float> C(ldc * n, NAN);
        const float al = 1.5f, be = 0;
        check(cublasGemmEx(g_h, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &al, Ah.data(), CUDA_R_16F, lda, Bh.data(), CUDA_R_16F, ldb, &be, C.data(), CUDA_R_32F, ldc,
                           CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) == 0,
              "GemmEx f16->f32 status");
        const auto W = ref([&](int i) { return double(h2f(Ah[i])); }, [&](int i) { return double(h2f(Bh[i])); }, 1.5);
        bool ok = true;
        for (size_t i = 0; i < C.size(); ++i) ok = ok && std::fabs(C[i] - W[i]) < 1e-5;
        check(ok, "GemmEx f16->f32");
        // half out: rounded once
        std::vector<uint16_t> Ch(ldc * n, 0);
        check(cublasGemmEx(g_h, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &al, Ah.data(), CUDA_R_16F, lda, Bh.data(), CUDA_R_16F, ldb, &be, Ch.data(), CUDA_R_16F, ldc,
                           CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) == 0,
              "GemmEx f16->f16 status");
        ok = true;
        for (size_t i = 0; i < Ch.size(); ++i) ok = ok && std::fabs(h2f(Ch[i]) - W[i]) <= std::fabs(W[i]) * 1e-3 + 1e-4;
        check(ok, "GemmEx f16->f16");
        // Hgemm: half scalars, half compute
        const uint16_t alh = f2h(1.5f), beh = f2h(0);
        std::vector<uint16_t> Ch2(ldc * n, 0);
        check(cublasHgemm(g_h, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, reinterpret_cast<const __half*>(&alh), reinterpret_cast<const __half*>(Ah.data()), lda,
                          reinterpret_cast<const __half*>(Bh.data()), ldb, reinterpret_cast<const __half*>(&beh), reinterpret_cast<__half*>(Ch2.data()), ldc) == 0,
              "Hgemm status");
        ok = true;
        for (size_t i = 0; i < Ch2.size(); ++i) ok = ok && std::fabs(h2f(Ch2[i]) - W[i]) <= std::fabs(W[i]) * 2e-3 + 2e-3;
        check(ok, "Hgemm");
    }
    {   // bfloat16 in, float out, transposed A
        std::vector<float> C(ldc * n, 0);
        const float al = 1, be = 0;
        // op(A) = A^T: A stored k x m
        check(cublasGemmEx(g_h, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &al, Ab.data(), CUDA_R_16BF, k, Bb.data(), CUDA_R_16BF, ldb, &be, C.data(), CUDA_R_32F, ldc,
                           CUBLAS_COMPUTE_32F_FAST_16BF, CUBLAS_GEMM_DEFAULT) == 0,
              "GemmEx bf16 status");
        bool ok = true;
        for (int j = 0; j < n; ++j) for (int i = 0; i < m; ++i) {
            double s = 0;
            for (int l = 0; l < k; ++l) s += double(bf2f(Ab[l + i * k])) * bf2f(Bb[l + j * ldb]);
            ok = ok && std::fabs(C[i + j * ldc] - s) < 1e-5;
        }
        check(ok, "GemmEx bf16 A^T");
    }
    {   // int8 in, int32 out, int32 compute with int32 scalars: exact
        std::vector<int32_t> C(ldc * n, 7);
        const int32_t al = 2, be = 3;
        check(cublasGemmEx(g_h, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &al, Ai.data(), CUDA_R_8I, lda, Bi.data(), CUDA_R_8I, ldb, &be, C.data(), CUDA_R_32I, ldc,
                           CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT) == 0,
              "GemmEx int8 status");
        bool ok = true;
        for (int j = 0; j < n; ++j) for (int i = 0; i < m; ++i) {
            int64_t s = 0;
            for (int l = 0; l < k; ++l) s += int64_t(Ai[i + l * lda]) * Bi[l + j * ldb];
            ok = ok && C[i + j * ldc] == static_cast<int32_t>(2 * s + 21);
        }
        check(ok, "GemmEx int8 exact");
    }
    {   // the float path of GemmEx and its strided-batched form
        auto A = rvec<float>(lda * k), Bm = rvec<float>(ldb * n);
        std::vector<float> C(ldc * n * 2, 0);
        const float al = 1, be = 0;
        check(cublasGemmStridedBatchedEx(g_h, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &al, A.data(), CUDA_R_32F, lda, 0, Bm.data(), CUDA_R_32F, ldb, 0, &be, C.data(),
                                         CUDA_R_32F, ldc, ldc * n, 2, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) == 0,
              "GemmStridedBatchedEx status");
        bool ok = true;
        for (int q = 0; q < 2; ++q)
            for (int j = 0; j < n; ++j) for (int i = 0; i < m; ++i) {
                double s = 0;
                for (int l = 0; l < k; ++l) s += double(A[i + l * lda]) * Bm[l + j * ldb];
                ok = ok && std::fabs(C[q * ldc * n + i + j * ldc] - s) < 1e-5;
            }
        check(ok, "GemmStridedBatchedEx f32");
    }
    {   // HSS gemv batched: half A, x; float y
        const float al = 2, be = 0.5f;
        std::vector<uint16_t> x(k);
        for (auto& v : x) v = f2h(static_cast<float>(urand()));
        std::vector<float> y(m, 1.0f);
        check(cublasHSSgemvStridedBatched(g_h, CUBLAS_OP_N, m, k, &al, reinterpret_cast<const __half*>(Ah.data()), lda, 0, reinterpret_cast<const __half*>(x.data()),
                                          1, 0, &be, y.data(), 1, m, 1) == 0,
              "HSSgemv status");
        bool ok = true;
        for (int i = 0; i < m; ++i) {
            double s = 0;
            for (int l = 0; l < k; ++l) s += double(h2f(Ah[i + l * lda])) * h2f(x[l]);
            ok = ok && std::fabs(y[i] - (2 * s + 0.5)) < 1e-5;
        }
        check(ok, "HSSgemvStridedBatched");
    }
    {   // the level-1 Ex calls over half data
        std::vector<uint16_t> x(6), y(6);
        for (auto& v : x) v = f2h(static_cast<float>(urand()));
        for (auto& v : y) v = f2h(static_cast<float>(urand()));
        float dot = 0, nrm = 0;
        check(cublasDotEx(g_h, 6, x.data(), CUDA_R_16F, 1, y.data(), CUDA_R_16F, 1, &dot, CUDA_R_32F, CUDA_R_32F) == 0, "DotEx status");
        check(cublasNrm2Ex(g_h, 6, x.data(), CUDA_R_16F, 1, &nrm, CUDA_R_32F, CUDA_R_32F) == 0, "Nrm2Ex status");
        double d = 0, s2 = 0;
        for (int i = 0; i < 6; ++i) { d += double(h2f(x[i])) * h2f(y[i]); s2 += double(h2f(x[i])) * h2f(x[i]); }
        check(std::fabs(dot - d) < 1e-5 && std::fabs(nrm - std::sqrt(s2)) < 1e-5, "DotEx / Nrm2Ex f16");
        const float al = 0.5f;
        auto y2 = y;
        check(cublasAxpyEx(g_h, 6, &al, CUDA_R_32F, x.data(), CUDA_R_16F, 1, y2.data(), CUDA_R_16F, 1, CUDA_R_32F) == 0, "AxpyEx status");
        bool ok = true;
        for (int i = 0; i < 6; ++i) ok = ok && y2[i] == f2h(h2f(y[i]) + 0.5f * h2f(x[i]));
        check(ok, "AxpyEx f16 (rounded once)");
        int idx = 0;
        x[3] = f2h(9.0f);
        check(cublasIamaxEx(g_h, 6, x.data(), CUDA_R_16F, 1, &idx) == 0 && idx == 4, "IamaxEx");
    }
    {   // RotEx on NVIDIA's signature (x, y, c, s, csType, executiontype)
        float x[2] = {1, 2}, y[2] = {3, -1}, c = 0.6f, s = 0.8f;
        check(cublasRotEx(g_h, 2, x, CUDA_R_32F, 1, y, CUDA_R_32F, 1, &c, &s, CUDA_R_32F, CUDA_R_32F) == 0 && std::fabs(x[0] - (0.6f + 2.4f)) < 1e-6f &&
                  std::fabs(y[1] - (-0.6f - 1.6f)) < 1e-6f,
              "RotEx");
    }
    {   // Cherk3mEx / CsyrkEx: complex in, complex out
        const int N = 3, K = 2;
        std::vector<cf> A(N * K), C(N * N, cf(0, 0));
        for (auto& v : A) v = rnd<cf>();
        const float al = 1, be = 0;
        check(cublasCherkEx(g_h, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, N, K, &al, A.data(), CUDA_C_32F, N, &be, C.data(), CUDA_C_32F, N) == 0, "CherkEx status");
        bool ok = true;
        for (int j = 0; j < N; ++j) for (int i = j; i < N; ++i) {
            cd s = 0;
            for (int l = 0; l < K; ++l) s += Z(A[i + l * N]) * std::conj(Z(A[j + l * N]));
            ok = ok && std::abs(Z(C[i + j * N]) - s) < 1e-5;
        }
        check(ok, "CherkEx");
    }
}

// ── helpers, handle state, 64-bit and legacy entry points ─────────────────────────
static int g_logLines = 0;
static void logCb(const char* msg) { if (std::strstr(msg, "cublas")) ++g_logLines; }

static void misc() {
    // Set/GetMatrix: column-major sub-matrix copies with their own leading dimensions
    {
        const int rows = 3, cols = 4, lda = 5, ldb = 4;
        std::vector<double> A(lda * cols), Bv(ldb * cols, -1), C(lda * cols, -2);
        for (size_t i = 0; i < A.size(); ++i) A[i] = double(i);
        check(cublasSetMatrix(rows, cols, sizeof(double), A.data(), lda, Bv.data(), ldb) == 0, "SetMatrix status");
        check(cublasGetMatrix(rows, cols, sizeof(double), Bv.data(), ldb, C.data(), lda) == 0, "GetMatrix status");
        bool ok = true;
        for (int j = 0; j < cols; ++j) for (int i = 0; i < lda; ++i) {
            ok = ok && C[i + j * lda] == (i < rows ? A[i + j * lda] : -2);
            if (i < ldb) ok = ok && Bv[i + j * ldb] == (i < rows ? A[i + j * lda] : -1);
        }
        check(ok, "Set/GetMatrix");
        check(cublasSetMatrix(rows, cols, sizeof(double), A.data(), 2, Bv.data(), ldb) == CUBLAS_STATUS_INVALID_VALUE, "SetMatrix lda<rows");
        check(cublasSetMatrixAsync(rows, cols, sizeof(double), A.data(), lda, Bv.data(), ldb, nullptr) == 0, "SetMatrixAsync");
        float x[6] = {1, 2, 3, 4, 5, 6}, y[9] = {};
        check(cublasSetVector(3, sizeof(float), x, 2, y, 3) == 0 && y[0] == 1 && y[3] == 3 && y[6] == 5 && y[1] == 0, "SetVector strides");
        check(cublasGetVector_64(2, sizeof(float), y, 3, x, 1) == 0 && x[0] == 1 && x[1] == 3, "GetVector_64");
        check(cublasSetVector(3, sizeof(float), x, 0, y, 1) == CUBLAS_STATUS_INVALID_VALUE, "SetVector incx=0");
    }
    // status names / strings, properties, versions
    check(std::strcmp(cublasGetStatusName(CUBLAS_STATUS_INVALID_VALUE), "CUBLAS_STATUS_INVALID_VALUE") == 0, "GetStatusName");
    check(std::strlen(cublasGetStatusString(CUBLAS_STATUS_NOT_SUPPORTED)) > 0, "GetStatusString");
    int v = 0;
    check(cublasGetProperty(MAJOR_VERSION, &v) == 0 && v == CUBLAS_VER_MAJOR, "GetProperty major");
    check(cublasGetProperty(MINOR_VERSION, &v) == 0 && v == CUBLAS_VER_MINOR, "GetProperty minor");
    check(cublasGetVersion_v2(g_h, &v) == 0 && v == CUBLAS_VERSION, "GetVersion_v2");
    check(cublasGetCudartVersion() > 0, "GetCudartVersion");
    // SM count target, emulation settings
    check(cublasSetSmCountTarget(g_h, 8) == 0 && cublasGetSmCountTarget(g_h, &v) == 0 && v == 8, "SmCountTarget");
    check(cublasSetSmCountTarget(g_h, -1) == CUBLAS_STATUS_INVALID_VALUE, "SmCountTarget < 0");
    cublasEmulationStrategy_t es;
    check(cublasSetEmulationStrategy(g_h, CUBLAS_EMULATION_STRATEGY_EAGER) == 0 && cublasGetEmulationStrategy(g_h, &es) == 0 && es == CUBLAS_EMULATION_STRATEGY_EAGER, "EmulationStrategy");
    cudaEmulationSpecialValuesSupport sv;
    check(cublasGetEmulationSpecialValuesSupport(g_h, &sv) == 0 && sv == CUDA_EMULATION_SPECIAL_VALUES_SUPPORT_DEFAULT, "EmulationSpecialValuesSupport default");
    // pointer mode through the _v2 names cublas_v2.h maps to
    cublasPointerMode_t pm;
    check(cublasSetPointerMode_v2(g_h, CUBLAS_POINTER_MODE_DEVICE) == 0 && cublasGetPointerMode_v2(g_h, &pm) == 0 && pm == CUBLAS_POINTER_MODE_DEVICE, "PointerMode_v2");
    cublasSetPointerMode_v2(g_h, CUBLAS_POINTER_MODE_HOST);
    // the null handle
    float f = 0, xs[2] = {1, 2};
    check(cublasSasum_v2(nullptr, 2, xs, 1, &f) == CUBLAS_STATUS_NOT_INITIALIZED, "null handle");
    check(cublasSasum_v2(g_h, 2, nullptr, 1, &f) == CUBLAS_STATUS_INVALID_VALUE, "null x");
    // the 64-bit interface: an int64 index result
    {
        std::vector<double> x(10, 1.0);
        x[7] = -9;
        int64_t r = 0;
        check(cublasIdamax_v2_64(g_h, 10, x.data(), 1, &r) == 0 && r == 8, "Idamax_v2_64");
        double s = 0;
        check(cublasDasum_v2_64(g_h, 10, x.data(), 1, &s) == 0 && s == 18, "Dasum_v2_64");
    }
    // Uint8gemmBias is deprecated and its definition is not documented
    check(cublasUint8gemmBias(g_h, CUBLAS_OP_N, CUBLAS_OP_N, CUBLAS_OP_N, 1, 1, 1, nullptr, 0, 1, nullptr, 0, 1, nullptr, 0, 1, 1, 0) == CUBLAS_STATUS_NOT_SUPPORTED,
          "Uint8gemmBias");
    // the logger callback sees each call
    check(cublasSetLoggerCallback(logCb) == 0, "SetLoggerCallback");
    cublasSasum_v2(g_h, 2, xs, 1, &f);
    float al = 1, be = 0, C[4];
    cublasSgemm_v2(g_h, CUBLAS_OP_N, CUBLAS_OP_N, 2, 2, 1, &al, xs, 2, xs, 1, &be, C, 2);
    cublasLogCallback cb = nullptr;
    check(cublasGetLoggerCallback(&cb) == 0 && cb == logCb, "GetLoggerCallback");
    cublasSetLoggerCallback(nullptr);
    check(g_logLines == 2, "logger saw 2 calls (" + std::to_string(g_logLines) + ")");
}

float* xs_dummy();

static void legacyApi() {
    check(cublasInit() == 0, "cublasInit");
    // legacy Sgemm: characters, scalars by value, errors read back with cublasGetError
    const int m = 3, n = 2, k = 4;
    auto A = rvec<float>(k * m), Bm = rvec<float>(k * n);
    std::vector<float> C(m * n, 0);
    cublasSgemm('t', 'N', m, n, k, 2.0f, A.data(), k, Bm.data(), k, 0.0f, C.data(), m);
    check(cublasGetError() == CUBLAS_STATUS_SUCCESS, "legacy Sgemm error");
    bool ok = true;
    for (int j = 0; j < n; ++j) for (int i = 0; i < m; ++i) {
        double s = 0;
        for (int l = 0; l < k; ++l) s += double(A[l + i * k]) * Bm[l + j * k];
        ok = ok && std::fabs(C[i + j * m] - 2 * s) < 1e-5;
    }
    check(ok, "legacy Sgemm");
    cublasSgemm('x', 'n', m, n, k, 1.0f, A.data(), k, Bm.data(), k, 0.0f, C.data(), m);
    check(cublasGetError() == CUBLAS_STATUS_INVALID_VALUE && cublasGetError() == CUBLAS_STATUS_SUCCESS, "legacy bad char -> INVALID_VALUE, then reset");
    // a complex result by value
    std::vector<cf> x = {cf(1, 2), cf(3, -1)}, y = {cf(0, 1), cf(2, 2)};
    cuComplex d = cublasCdotc(2, reinterpret_cast<const cuComplex*>(x.data()), 1, reinterpret_cast<const cuComplex*>(y.data()), 1);
    const cd want = std::conj(Z(x[0])) * Z(y[0]) + std::conj(Z(x[1])) * Z(y[1]);
    check(std::fabs(d.x - want.real()) < 1e-5 && std::fabs(d.y - want.imag()) < 1e-5, "legacy Cdotc");
    check(cublasIsamax(3, A.data(), 1) >= 1, "legacy Isamax");
    // legacy trmm is in place
    float T2[4] = {2, 0, 1, 3}, B2[4] = {1, 0, 0, 1};
    cublasStrmm('L', 'U', 'N', 'N', 2, 2, 1.0f, T2, 2, B2, 2);
    check(cublasGetError() == 0 && B2[0] == 2 && B2[1] == 0 && B2[2] == 1 && B2[3] == 3, "legacy Strmm in place");
    void* p = nullptr;
    check(cublasAlloc(16, 8, &p) == 0 && p && cublasFree(p) == 0, "legacy Alloc / Free");
    check(cublasShutdown() == 0, "cublasShutdown");
    cublasSscal(2, 2.0f, xs_dummy(), 1);
    check(cublasGetError() == CUBLAS_STATUS_NOT_INITIALIZED, "legacy call after shutdown");
}

int main() {
    if (cublasCreate_v2(&g_h) != CUBLAS_STATUS_SUCCESS) { std::printf("FAIL create\n"); return 1; }
    level1<float>(); level1<double>(); level1<cf>(); level1<zd>();
    level2<float>(); level2<double>(); level2<cf>(); level2<zd>();
    level3<float>(); level3<double>(); level3<cf>(); level3<zd>();
    batched<float>(); batched<double>(); batched<cf>(); batched<zd>();
    givens();
    mixed();
    misc();
    legacyApi();
    cublasDestroy_v2(g_h);
    std::printf("%d / %d checks passed\n", g_checks - g_fails, g_checks);
    return g_fails == 0 ? 0 : 1;
}

float* xs_dummy() { static float v[2] = {1, 2}; return v; }
