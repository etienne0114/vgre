// The BLAS operations behind the cuBLAS API, as the reference BLAS / cuBLAS define them:
// column-major matrices (element (i, j) of A at A[i + j * lda]), op(A) = A, A^T or A^H,
// negative increments addressing a vector from its end (element i of x at
// x[(n - 1 - i) * |incx|]), the band and packed storage of the reference BLAS, beta == 0
// writing the output without reading it. Templates over float, double, std::complex<float>,
// std::complex<double> (cuComplex / cuDoubleComplex share their layout) with 64-bit sizes, so
// the `_64` entry points are the same code.
//
// Each operation checks its arguments as cuBLAS does and returns a cublasStatus_t value.

#pragma once

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace vgre_blas {

using I = int64_t;

enum Status : int { kOk = 0, kInvalid = 7, kNotSupported = 15, kExecFailed = 13 };
enum Op : int { N = 0, Tr = 1, C = 2 };
enum Fill : int { Lower = 0, Upper = 1, Full = 2 };
enum Diag : int { NonUnit = 0, Unit = 1 };
enum Side : int { Left = 0, Right = 1 };

template <class T> struct Real { using type = T; };
template <class R> struct Real<std::complex<R>> { using type = R; };
template <class T> using real_t = typename Real<T>::type;
template <class T> constexpr bool isCx = !std::is_same<T, real_t<T>>::value;

template <class T> inline T cj(T v) { return v; }
template <class R> inline std::complex<R> cj(std::complex<R> v) { return std::conj(v); }
template <class T> inline real_t<T> re(T v) { return v; }
template <class R> inline R re(std::complex<R> v) { return v.real(); }
template <class T> inline real_t<T> absre(T v) { return std::fabs(v); }
template <class R> inline R absre(std::complex<R> v) { return std::fabs(v.real()) + std::fabs(v.imag()); }
template <class T> inline T realOnly(T v) { return v; }
template <class R> inline std::complex<R> realOnly(std::complex<R> v) { return {v.real(), R(0)}; }

inline bool okOp(int t) { return t == N || t == Tr || t == C; }
inline bool okFill(int u) { return u == Lower || u == Upper; }
inline bool okDiag(int d) { return d == NonUnit || d == Unit; }
inline bool okSide(int s) { return s == Left || s == Right; }

// Vector element i of n at increment inc.
template <class T> struct Vec {
    T* p; I inc, n;
    T& operator[](I i) const { return inc >= 0 ? p[i * inc] : p[(n - 1 - i) * -inc]; }
};
template <class T> inline Vec<T> vec(T* p, I n, I inc) { return {p, inc, n}; }
template <class T> inline Vec<const T> cvec(const T* p, I n, I inc) { return {p, inc, n}; }

// op(A)(i, j) of a general column-major matrix
template <class T> inline T opAt(const T* A, I lda, int op, I i, I j) {
    if (op == N) return A[i + j * lda];
    return op == Tr ? A[j + i * lda] : cj(A[j + i * lda]);
}

inline int threads(I work) {
#ifdef _OPENMP
    return work > (I(1) << 15) ? omp_get_max_threads() : 1;
#else
    (void)work;
    return 1;
#endif
}

// ── triangular / symmetric storage ───────────────────────────────────────────
// A triangle of an n x n matrix: full (lda), band (k super- or sub-diagonals, lda), or packed.
enum class Store { Full, Band, Packed };
template <class T> struct Tri {
    const T* a; I n, lda, k; Store s; int uplo;
    bool in(I i, I j) const {   // (i, j) in the stored triangle (and band)
        if (uplo == Upper ? i > j : i < j) return false;
        if (s == Store::Band) return uplo == Upper ? j - i <= k : i - j <= k;
        return true;
    }
    T at(I i, I j) const {      // stored element (i, j); (i, j) in the triangle
        switch (s) {
        case Store::Full: return a[i + j * lda];
        case Store::Band: return uplo == Upper ? a[k + i - j + j * lda] : a[i - j + j * lda];
        default: return uplo == Upper ? a[i + j * (j + 1) / 2] : a[i + (2 * n - j - 1) * j / 2];
        }
    }
    I band() const { return s == Store::Band ? k : n - 1; }
};
template <class T> struct TriW {   // writable triangle (full or packed)
    T* a; I n, lda; Store s; int uplo;
    T& at(I i, I j) const {
        if (s == Store::Full) return a[i + j * lda];
        return uplo == Upper ? a[i + j * (j + 1) / 2] : a[i + (2 * n - j - 1) * j / 2];
    }
};

// Symmetric / Hermitian matrix element (i, j) from its stored triangle.
template <class T> inline T symAt(const Tri<T>& t, bool herm, I i, I j) {
    if (t.in(i, j)) return (herm && i == j) ? realOnly(t.at(i, j)) : t.at(i, j);
    if (!t.in(j, i)) return T(0);
    return herm ? cj(t.at(j, i)) : t.at(j, i);
}

// ── Level 1 ──────────────────────────────────────────────────────────────────
template <class T, class S> inline int scal(I n, S alpha, T* x, I incx) {
    if (n <= 0 || incx <= 0) return kOk;
    for (I i = 0; i < n; ++i) x[i * incx] *= alpha;
    return kOk;
}
template <class T> inline int axpy(I n, T alpha, const T* x, I incx, T* y, I incy) {
    if (n <= 0) return kOk;
    auto X = cvec(x, n, incx); auto Y = vec(y, n, incy);
    for (I i = 0; i < n; ++i) Y[i] += alpha * X[i];
    return kOk;
}
template <class T> inline int copy(I n, const T* x, I incx, T* y, I incy) {
    if (n <= 0) return kOk;
    auto X = cvec(x, n, incx); auto Y = vec(y, n, incy);
    for (I i = 0; i < n; ++i) Y[i] = X[i];
    return kOk;
}
template <class T> inline int swap(I n, T* x, I incx, T* y, I incy) {
    if (n <= 0) return kOk;
    auto X = vec(x, n, incx); auto Y = vec(y, n, incy);
    for (I i = 0; i < n; ++i) std::swap(X[i], Y[i]);
    return kOk;
}
template <class T> inline T dot(I n, const T* x, I incx, const T* y, I incy, bool conjx) {
    T s(0);
    if (n <= 0) return s;
    auto X = cvec(x, n, incx); auto Y = cvec(y, n, incy);
    for (I i = 0; i < n; ++i) s += (conjx ? cj(X[i]) : X[i]) * Y[i];
    return s;
}
// Euclidean norm without overflow (scaled sum of squares, as the reference BLAS)
template <class T> inline real_t<T> nrm2(I n, const T* x, I incx) {
    using R = real_t<T>;
    if (n <= 0 || incx <= 0) return R(0);
    R scale = 0, ssq = 1;
    auto add = [&](R v) {
        if (v != 0) {
            R a = std::fabs(v);
            if (scale < a) { ssq = 1 + ssq * (scale / a) * (scale / a); scale = a; }
            else ssq += (a / scale) * (a / scale);
        }
    };
    for (I i = 0; i < n; ++i) {
        if constexpr (isCx<T>) { add(x[i * incx].real()); add(x[i * incx].imag()); }
        else add(x[i * incx]);
    }
    return scale * std::sqrt(ssq);
}
template <class T> inline real_t<T> asum(I n, const T* x, I incx) {
    real_t<T> s = 0;
    if (n <= 0 || incx <= 0) return s;
    for (I i = 0; i < n; ++i) s += absre(x[i * incx]);
    return s;
}
// 1-based index of the first max (min) |Re| + |Im|; 0 when n <= 0 or incx <= 0
template <class T> inline I iamax(I n, const T* x, I incx, bool wantMin) {
    if (n <= 0 || incx <= 0) return 0;
    I best = 0;
    real_t<T> bv = absre(x[0]);
    for (I i = 1; i < n; ++i) {
        const real_t<T> v = absre(x[i * incx]);
        if (wantMin ? v < bv : v > bv) { bv = v; best = i; }
    }
    return best + 1;
}
// plane rotation: x' = c x + s y, y' = -conj(s) x + c y
template <class T, class S> inline int rot(I n, T* x, I incx, T* y, I incy, real_t<T> c, S s) {
    if (n <= 0) return kOk;
    auto X = vec(x, n, incx); auto Y = vec(y, n, incy);
    for (I i = 0; i < n; ++i) {
        const T xi = X[i], yi = Y[i];
        X[i] = c * xi + s * yi;
        Y[i] = c * yi - cj(T(s)) * xi;
    }
    return kOk;
}
// Givens rotation (reference BLAS srotg / crotg)
template <class R> inline void rotg(R* a, R* b, R* c, R* s) {
    const R roe = std::fabs(*a) > std::fabs(*b) ? *a : *b;
    const R scale = std::fabs(*a) + std::fabs(*b);
    if (scale == 0) { *c = 1; *s = 0; *a = 0; *b = 0; return; }
    R r = scale * std::sqrt((*a / scale) * (*a / scale) + (*b / scale) * (*b / scale));
    r = std::copysign(R(1), roe) * r;
    *c = *a / r;
    *s = *b / r;
    R z = 1;
    if (std::fabs(*a) > std::fabs(*b)) z = *s;
    if (std::fabs(*b) >= std::fabs(*a) && *c != 0) z = 1 / *c;
    *a = r;
    *b = z;
}
template <class R> inline void rotg(std::complex<R>* a, std::complex<R>* b, R* c, std::complex<R>* s) {
    const R aa = std::abs(*a);
    if (aa == 0) { *c = 0; *s = 1; *a = *b; return; }
    const R scale = aa + std::abs(*b);
    const R norm = scale * std::sqrt(std::norm(*a / scale) + std::norm(*b / scale));
    const std::complex<R> alpha = *a / aa;
    *c = aa / norm;
    *s = alpha * std::conj(*b) / norm;
    *a = alpha * norm;
}
// modified Givens (reference BLAS srotm / srotmg)
template <class R> inline void rotm(I n, R* x, I incx, R* y, I incy, const R* p) {
    const R flag = p[0];
    if (n <= 0 || flag == -2) return;
    R h11, h12, h21, h22;
    if (flag < 0) { h11 = p[1]; h21 = p[2]; h12 = p[3]; h22 = p[4]; }
    else if (flag == 0) { h11 = 1; h21 = p[2]; h12 = p[3]; h22 = 1; }
    else { h11 = p[1]; h21 = -1; h12 = 1; h22 = p[4]; }
    auto X = vec(x, n, incx); auto Y = vec(y, n, incy);
    for (I i = 0; i < n; ++i) {
        const R w = X[i], z = Y[i];
        X[i] = w * h11 + z * h12;
        Y[i] = w * h21 + z * h22;
    }
}
template <class R> inline void rotmg(R* d1, R* d2, R* x1, const R* y1, R* param) {
    const R gam = 4096, gamsq = gam * gam, rgamsq = 1 / gamsq;
    R flag, h11 = 0, h12 = 0, h21 = 0, h22 = 0;
    if (*d1 < 0) {
        flag = -1; *d1 = 0; *d2 = 0; *x1 = 0;
    } else {
        const R p2 = *d2 * *y1;
        if (p2 == 0) { param[0] = -2; return; }
        const R p1 = *d1 * *x1, q2 = p2 * *y1, q1 = p1 * *x1;
        if (std::fabs(q1) > std::fabs(q2)) {
            h21 = -*y1 / *x1; h12 = p2 / p1;
            const R u = 1 - h12 * h21;
            if (u > 0) { flag = 0; *d1 /= u; *d2 /= u; *x1 *= u; }
            else { flag = -1; h11 = h12 = h21 = h22 = 0; *d1 = *d2 = *x1 = 0; }
        } else if (q2 < 0) {
            flag = -1; h11 = h12 = h21 = h22 = 0; *d1 = *d2 = *x1 = 0;
        } else {
            flag = 1; h11 = p1 / p2; h22 = *x1 / *y1;
            const R u = 1 + h11 * h22, tmp = *d2 / u;
            *d2 = *d1 / u; *d1 = tmp; *x1 = *y1 * u;
        }
        if (*d1 != 0) {
            while (*d1 <= rgamsq || *d1 >= gamsq) {
                if (flag == 0) { h11 = 1; h22 = 1; flag = -1; }
                else { h21 = -1; h12 = 1; flag = -1; }
                if (*d1 <= rgamsq) { *d1 *= gam * gam; *x1 /= gam; h11 /= gam; h12 /= gam; }
                else { *d1 /= gam * gam; *x1 *= gam; h11 *= gam; h12 *= gam; }
            }
        }
        if (*d2 != 0) {
            while (std::fabs(*d2) <= rgamsq || std::fabs(*d2) >= gamsq) {
                if (flag == 0) { h11 = 1; h22 = 1; flag = -1; }
                else { h21 = -1; h12 = 1; flag = -1; }
                if (std::fabs(*d2) <= rgamsq) { *d2 *= gam * gam; h21 /= gam; h22 /= gam; }
                else { *d2 /= gam * gam; h21 *= gam; h22 *= gam; }
            }
        }
    }
    if (flag < 0) { param[1] = h11; param[2] = h21; param[3] = h12; param[4] = h22; }
    else if (flag == 0) { param[2] = h21; param[3] = h12; }
    else { param[1] = h11; param[4] = h22; }
    param[0] = flag;
}

// ── Level 2 ──────────────────────────────────────────────────────────────────
// y = beta * y (beta == 0: zeros, not reading y)
template <class T> inline void scaleY(Vec<T> Y, I n, T beta) {
    if (beta == T(0)) { for (I i = 0; i < n; ++i) Y[i] = T(0); }
    else if (beta != T(1)) { for (I i = 0; i < n; ++i) Y[i] *= beta; }
}

template <class T> int gemv(int trans, I m, I n, T alpha, const T* A, I lda, const T* x, I incx,
                            T beta, T* y, I incy) {
    if (!okOp(trans) || m < 0 || n < 0 || lda < std::max<I>(1, m) || incx == 0 || incy == 0) return kInvalid;
    if (m == 0 || n == 0 || (alpha == T(0) && beta == T(1))) return kOk;
    const I lx = trans == N ? n : m, ly = trans == N ? m : n;
    auto X = cvec(x, lx, incx); auto Y = vec(y, ly, incy);
    scaleY(Y, ly, beta);
    if (alpha == T(0)) return kOk;
    if (trans == N) {
        std::vector<T> acc(m, T(0));
        for (I j = 0; j < n; ++j) {
            const T t = alpha * X[j];
            const T* col = A + j * lda;
            for (I i = 0; i < m; ++i) acc[i] += t * col[i];
        }
        for (I i = 0; i < m; ++i) Y[i] += acc[i];
    } else {
        #pragma omp parallel for num_threads(threads(m * n)) schedule(static)
        for (I j = 0; j < n; ++j) {
            const T* col = A + j * lda;
            T s(0);
            for (I i = 0; i < m; ++i) s += (trans == C ? cj(col[i]) : col[i]) * X[i];
            Y[j] += alpha * s;
        }
    }
    return kOk;
}

template <class T> int gbmv(int trans, I m, I n, I kl, I ku, T alpha, const T* A, I lda,
                            const T* x, I incx, T beta, T* y, I incy) {
    if (!okOp(trans) || m < 0 || n < 0 || kl < 0 || ku < 0 || lda < kl + ku + 1 || incx == 0 || incy == 0)
        return kInvalid;
    if (m == 0 || n == 0 || (alpha == T(0) && beta == T(1))) return kOk;
    const I lx = trans == N ? n : m, ly = trans == N ? m : n;
    auto X = cvec(x, lx, incx); auto Y = vec(y, ly, incy);
    scaleY(Y, ly, beta);
    if (alpha == T(0)) return kOk;
    for (I j = 0; j < n; ++j) {
        const I i0 = std::max<I>(0, j - ku), i1 = std::min<I>(m - 1, j + kl);
        const T* col = A + j * lda + ku - j;   // element (i, j) at col[i]
        if (trans == N) {
            const T t = alpha * X[j];
            for (I i = i0; i <= i1; ++i) Y[i] += t * col[i];
        } else {
            T s(0);
            for (I i = i0; i <= i1; ++i) s += (trans == C ? cj(col[i]) : col[i]) * X[i];
            Y[j] += alpha * s;
        }
    }
    return kOk;
}

// y = alpha * A * x + beta * y, A symmetric / Hermitian in any storage
template <class T> int symvAny(const Tri<T>& t, bool herm, T alpha, const T* x, I incx, T beta, T* y, I incy) {
    const I n = t.n;
    if (n == 0 || (alpha == T(0) && beta == T(1))) return kOk;
    auto X = cvec(x, n, incx); auto Y = vec(y, n, incy);
    scaleY(Y, n, beta);
    if (alpha == T(0)) return kOk;
    const I k = t.band();
    std::vector<T> acc(n, T(0));
    for (I j = 0; j < n; ++j) {
        const I i0 = t.uplo == Upper ? std::max<I>(0, j - k) : j;
        const I i1 = t.uplo == Upper ? j : std::min<I>(n - 1, j + k);
        const T xj = X[j];
        for (I i = i0; i <= i1; ++i) {
            const T a = t.at(i, j);
            if (i == j) { acc[i] += (herm ? realOnly(a) : a) * xj; continue; }
            acc[i] += a * xj;                       // (i, j)
            acc[j] += (herm ? cj(a) : a) * X[i];    // (j, i)
        }
    }
    for (I i = 0; i < n; ++i) Y[i] += alpha * acc[i];
    return kOk;
}
template <class T> int symv(int uplo, I n, T alpha, const T* A, I lda, const T* x, I incx, T beta, T* y,
                            I incy, bool herm) {
    if (!okFill(uplo) || n < 0 || lda < std::max<I>(1, n) || incx == 0 || incy == 0) return kInvalid;
    return symvAny(Tri<T>{A, n, lda, 0, Store::Full, uplo}, herm, alpha, x, incx, beta, y, incy);
}
template <class T> int sbmv(int uplo, I n, I k, T alpha, const T* A, I lda, const T* x, I incx, T beta,
                            T* y, I incy, bool herm) {
    if (!okFill(uplo) || n < 0 || k < 0 || lda < k + 1 || incx == 0 || incy == 0) return kInvalid;
    return symvAny(Tri<T>{A, n, lda, k, Store::Band, uplo}, herm, alpha, x, incx, beta, y, incy);
}
template <class T> int spmv(int uplo, I n, T alpha, const T* AP, const T* x, I incx, T beta, T* y, I incy,
                            bool herm) {
    if (!okFill(uplo) || n < 0 || incx == 0 || incy == 0) return kInvalid;
    return symvAny(Tri<T>{AP, n, 0, 0, Store::Packed, uplo}, herm, alpha, x, incx, beta, y, incy);
}

// A += alpha x y^T (conjy: y^H)
template <class T> int ger(I m, I n, T alpha, const T* x, I incx, const T* y, I incy, T* A, I lda, bool conjy) {
    if (m < 0 || n < 0 || incx == 0 || incy == 0 || lda < std::max<I>(1, m)) return kInvalid;
    if (m == 0 || n == 0 || alpha == T(0)) return kOk;
    auto X = cvec(x, m, incx); auto Y = cvec(y, n, incy);
    for (I j = 0; j < n; ++j) {
        const T t = alpha * (conjy ? cj(Y[j]) : Y[j]);
        T* col = A + j * lda;
        for (I i = 0; i < m; ++i) col[i] += X[i] * t;
    }
    return kOk;
}
// symmetric / Hermitian rank-1 / rank-2 updates of a stored triangle (full or packed)
// rank-1: A += alpha x x^T (herm: x x^H, alpha real); rank-2: A += alpha x y^T + alpha y x^T
// (herm: alpha x y^H + conj(alpha) y x^H)
template <class T> int syrAny(const TriW<T>& a, bool herm, T alpha, const T* x, I incx, const T* y, I incy) {
    const I n = a.n;
    if (n == 0 || alpha == T(0)) return kOk;
    auto X = cvec(x, n, incx);
    for (I j = 0; j < n; ++j) {
        const I i0 = a.uplo == Upper ? 0 : j, i1 = a.uplo == Upper ? j : n - 1;
        for (I i = i0; i <= i1; ++i) {
            T v;
            if (!y) v = alpha * X[i] * (herm ? cj(X[j]) : X[j]);
            else {
                auto Y = cvec(y, n, incy);
                v = herm ? alpha * X[i] * cj(Y[j]) + cj(alpha) * Y[i] * cj(X[j])
                         : alpha * (X[i] * Y[j] + Y[i] * X[j]);
            }
            T& e = a.at(i, j);
            e += v;
            if (herm && i == j) e = realOnly(e);
        }
    }
    return kOk;
}
template <class T> int syr(int uplo, I n, T alpha, const T* x, I incx, T* A, I lda, bool herm) {
    if (!okFill(uplo) || n < 0 || incx == 0 || lda < std::max<I>(1, n)) return kInvalid;
    return syrAny(TriW<T>{A, n, lda, Store::Full, uplo}, herm, alpha, x, incx, (const T*)nullptr, 1);
}
template <class T> int syr2(int uplo, I n, T alpha, const T* x, I incx, const T* y, I incy, T* A, I lda,
                            bool herm) {
    if (!okFill(uplo) || n < 0 || incx == 0 || incy == 0 || lda < std::max<I>(1, n)) return kInvalid;
    if (!y) return kInvalid;
    return syrAny(TriW<T>{A, n, lda, Store::Full, uplo}, herm, alpha, x, incx, y, incy);
}
template <class T> int spr(int uplo, I n, T alpha, const T* x, I incx, T* AP, bool herm) {
    if (!okFill(uplo) || n < 0 || incx == 0) return kInvalid;
    return syrAny(TriW<T>{AP, n, 0, Store::Packed, uplo}, herm, alpha, x, incx, (const T*)nullptr, 1);
}
template <class T> int spr2(int uplo, I n, T alpha, const T* x, I incx, const T* y, I incy, T* AP, bool herm) {
    if (!okFill(uplo) || n < 0 || incx == 0 || incy == 0 || !y) return kInvalid;
    return syrAny(TriW<T>{AP, n, 0, Store::Packed, uplo}, herm, alpha, x, incx, y, incy);
}

// op(A)(i, j) of a triangular matrix (0 outside the triangle; unit diagonal)
template <class T> inline T triOp(const Tri<T>& t, int op, bool unit, I i, I j) {
    const I r = op == N ? i : j, c = op == N ? j : i;
    if (r == c && unit) return T(1);
    if (!t.in(r, c)) return T(0);
    const T v = t.at(r, c);
    return op == C ? cj(v) : v;
}
// x = op(A) x
template <class T> void trmvAny(const Tri<T>& t, int op, bool unit, Vec<T> X) {
    const I n = t.n, k = t.band();
    std::vector<T> b(n);
    for (I i = 0; i < n; ++i) b[i] = X[i];
    const bool lowerEff = (t.uplo == Lower) == (op == N);   // op(A) lower triangular
    for (I i = 0; i < n; ++i) {
        const I j0 = lowerEff ? std::max<I>(0, i - k) : i, j1 = lowerEff ? i : std::min<I>(n - 1, i + k);
        T s(0);
        for (I j = j0; j <= j1; ++j) s += triOp(t, op, unit, i, j) * b[j];
        X[i] = s;
    }
}
// solve op(A) x = b in place
template <class T> void trsvAny(const Tri<T>& t, int op, bool unit, Vec<T> X) {
    const I n = t.n, k = t.band();
    const bool lowerEff = (t.uplo == Lower) == (op == N);
    if (lowerEff) {
        for (I i = 0; i < n; ++i) {
            T s = X[i];
            for (I j = std::max<I>(0, i - k); j < i; ++j) s -= triOp(t, op, unit, i, j) * X[j];
            X[i] = unit ? s : s / triOp(t, op, false, i, i);
        }
    } else {
        for (I i = n - 1; i >= 0; --i) {
            T s = X[i];
            for (I j = i + 1; j <= std::min<I>(n - 1, i + k); ++j) s -= triOp(t, op, unit, i, j) * X[j];
            X[i] = unit ? s : s / triOp(t, op, false, i, i);
        }
    }
}
template <class T> int trmv(int uplo, int op, int diag, I n, const T* A, I lda, T* x, I incx, Store s, I k,
                            bool solve) {
    if (!okFill(uplo) || !okOp(op) || !okDiag(diag) || n < 0 || incx == 0 || k < 0) return kInvalid;
    if (s == Store::Full && lda < std::max<I>(1, n)) return kInvalid;
    if (s == Store::Band && lda < k + 1) return kInvalid;
    if (n == 0) return kOk;
    const Tri<T> t{A, n, lda, k, s, uplo};
    if (solve) trsvAny(t, op, diag == Unit, vec(x, n, incx));
    else trmvAny(t, op, diag == Unit, vec(x, n, incx));
    return kOk;
}

// ── Level 3 ──────────────────────────────────────────────────────────────────
// C = beta C over the m x n block (beta == 0: zeros)
template <class T> inline void scaleC(T* Cm, I ldc, I m, I n, T beta) {
    for (I j = 0; j < n; ++j) {
        T* c = Cm + j * ldc;
        if (beta == T(0)) std::fill(c, c + m, T(0));
        else if (beta != T(1)) for (I i = 0; i < m; ++i) c[i] *= beta;
    }
}

template <class T> int gemm(int ta, int tb, I m, I n, I k, T alpha, const T* A, I lda, const T* B, I ldb,
                            T beta, T* Cm, I ldc) {
    if (!okOp(ta) || !okOp(tb) || m < 0 || n < 0 || k < 0) return kInvalid;
    if (lda < std::max<I>(1, ta == N ? m : k) || ldb < std::max<I>(1, tb == N ? k : n) || ldc < std::max<I>(1, m))
        return kInvalid;
    if (m == 0 || n == 0) return kOk;
    if ((alpha == T(0) || k == 0) && beta == T(1)) return kOk;
    #pragma omp parallel for num_threads(threads(m * n * std::max<I>(k, 1))) schedule(static)
    for (I j = 0; j < n; ++j) {
        T* c = Cm + j * ldc;
        if (beta == T(0)) std::fill(c, c + m, T(0));
        else if (beta != T(1)) for (I i = 0; i < m; ++i) c[i] *= beta;
        if (alpha == T(0)) continue;
        if (ta == N) {
            for (I l = 0; l < k; ++l) {
                const T t = alpha * opAt(B, ldb, tb, l, j);
                if (t == T(0)) continue;
                const T* a = A + l * lda;
                for (I i = 0; i < m; ++i) c[i] += t * a[i];
            }
        } else {
            for (I i = 0; i < m; ++i) {
                const T* a = A + i * lda;   // column i of A = row i of op(A)
                T s(0);
                for (I l = 0; l < k; ++l) s += (ta == C ? cj(a[l]) : a[l]) * opAt(B, ldb, tb, l, j);
                c[i] += alpha * s;
            }
        }
    }
    return kOk;
}

// C = alpha A B + beta C (left) or alpha B A + beta C (right), A symmetric / Hermitian
template <class T> int symm(int side, int uplo, I m, I n, T alpha, const T* A, I lda, const T* B, I ldb,
                            T beta, T* Cm, I ldc, bool herm) {
    const I ka = side == Left ? m : n;
    if (!okSide(side) || !okFill(uplo) || m < 0 || n < 0 || lda < std::max<I>(1, ka) ||
        ldb < std::max<I>(1, m) || ldc < std::max<I>(1, m))
        return kInvalid;
    if (m == 0 || n == 0 || (alpha == T(0) && beta == T(1))) return kOk;
    const Tri<T> t{A, ka, lda, 0, Store::Full, uplo};
    std::vector<T> full(ka * ka);
    for (I j = 0; j < ka; ++j)
        for (I i = 0; i < ka; ++i) full[i + j * ka] = symAt(t, herm, i, j);
    if (side == Left) return gemm<T>(N, N, m, n, m, alpha, full.data(), ka, B, ldb, beta, Cm, ldc);
    return gemm<T>(N, N, m, n, n, alpha, B, ldb, full.data(), ka, beta, Cm, ldc);
}

// rank-k updates of the uplo triangle of the n x n C:
//   kind 0 syrk:  alpha op(A) op(A)^T + beta C           (herm: op(A) op(A)^H, alpha / beta real)
//   kind 1 syr2k: alpha (op(A) op(B)^T + op(B) op(A)^T)  (herm: alpha op(A) op(B)^H + conj(alpha) op(B) op(A)^H)
//   kind 2 syrkx: alpha op(A) op(B)^T                    (herm: op(A) op(B)^H)
// trans N: op(X) = X (n x k); T (C for herm): op(X) = X^T (X is k x n)
template <class T> int syrkAny(int kind, int uplo, int trans, I n, I k, T alpha, const T* A, I lda,
                               const T* B, I ldb, T beta, T* Cm, I ldc, bool herm) {
    if (!okFill(uplo) || n < 0 || k < 0 || ldc < std::max<I>(1, n)) return kInvalid;
    // cuBLAS accepts N, T and C: a transposed op is A^H for the Hermitian forms, A^T otherwise
    if (!okOp(trans)) return kInvalid;
    const I rows = trans == N ? n : k;
    if (lda < std::max<I>(1, rows) || (kind != 0 && ldb < std::max<I>(1, rows))) return kInvalid;
    if (n == 0) return kOk;
    const bool tr = trans != N;
    // op(X)(i, l)
    auto opx = [&](const T* X, I ld, I i, I l) { return tr ? (herm ? cj(X[l + i * ld]) : X[l + i * ld]) : X[i + l * ld]; };
    #pragma omp parallel for num_threads(threads(n * n * std::max<I>(k, 1) / 2)) schedule(dynamic, 8)
    for (I j = 0; j < n; ++j) {
        const I i0 = uplo == Upper ? 0 : j, i1 = uplo == Upper ? j : n - 1;
        for (I i = i0; i <= i1; ++i) {
            T s(0);
            for (I l = 0; l < k; ++l) {
                auto pr = [&](const T* X, I lx, const T* Y, I ly) {
                    const T yv = opx(Y, ly, j, l);
                    return opx(X, lx, i, l) * (herm ? cj(yv) : yv);
                };
                if (kind == 0) s += alpha * pr(A, lda, A, lda);
                else if (kind == 2) s += alpha * pr(A, lda, B, ldb);
                else s += alpha * pr(A, lda, B, ldb) + (herm ? cj(alpha) : alpha) * pr(B, ldb, A, lda);
            }
            T& c = Cm[i + j * ldc];
            c = (beta == T(0) ? T(0) : beta * c) + s;
            if (herm && i == j) c = realOnly(c);
        }
    }
    return kOk;
}

// trmm: C = alpha op(A) B (left) or alpha B op(A) (right), C may be B (in place)
template <class T> int trmm(int side, int uplo, int op, int diag, I m, I n, T alpha, const T* A, I lda,
                            const T* B, I ldb, T* Cm, I ldc) {
    const I ka = side == Left ? m : n;
    if (!okSide(side) || !okFill(uplo) || !okOp(op) || !okDiag(diag) || m < 0 || n < 0 ||
        lda < std::max<I>(1, ka) || ldb < std::max<I>(1, m) || ldc < std::max<I>(1, m))
        return kInvalid;
    if (m == 0 || n == 0) return kOk;
    const Tri<T> t{A, ka, lda, 0, Store::Full, uplo};
    std::vector<T> out(m * n);
    #pragma omp parallel for num_threads(threads(m * n * ka)) schedule(static)
    for (I j = 0; j < n; ++j)
        for (I i = 0; i < m; ++i) {
            T s(0);
            if (side == Left) for (I l = 0; l < m; ++l) s += triOp(t, op, diag == Unit, i, l) * B[l + j * ldb];
            else for (I l = 0; l < n; ++l) s += B[i + l * ldb] * triOp(t, op, diag == Unit, l, j);
            out[i + j * m] = alpha * s;
        }
    for (I j = 0; j < n; ++j)
        for (I i = 0; i < m; ++i) Cm[i + j * ldc] = out[i + j * m];
    return kOk;
}

// trsm: solve op(A) X = alpha B (left) or X op(A) = alpha B (right); X overwrites B
template <class T> int trsm(int side, int uplo, int op, int diag, I m, I n, T alpha, const T* A, I lda,
                            T* B, I ldb) {
    const I ka = side == Left ? m : n;
    if (!okSide(side) || !okFill(uplo) || !okOp(op) || !okDiag(diag) || m < 0 || n < 0 ||
        lda < std::max<I>(1, ka) || ldb < std::max<I>(1, m))
        return kInvalid;
    if (m == 0 || n == 0) return kOk;
    const Tri<T> t{A, ka, lda, 0, Store::Full, uplo};
    const bool unit = diag == Unit;
    if (side == Left) {
        #pragma omp parallel for num_threads(threads(m * m * n)) schedule(static)
        for (I j = 0; j < n; ++j) {
            Vec<T> col{B + j * ldb, 1, m};
            for (I i = 0; i < m; ++i) col[i] *= alpha;
            trsvAny(t, op, unit, col);
        }
    } else {
        // X op(A) = alpha B, row by row: op(A)^T x^T = alpha b^T with op(A)^T(i, j) = op(A)(j, i)
        const int opT = op == N ? Tr : N;   // (op(A))^T as an op of A, conjugation handled below
        const bool conjAll = op == C;
        #pragma omp parallel for num_threads(threads(m * n * n)) schedule(static)
        for (I i = 0; i < m; ++i) {
            Vec<T> row{B + i, ldb, n};
            for (I j = 0; j < n; ++j) row[j] = conjAll ? cj(alpha * row[j]) : alpha * row[j];
            trsvAny(t, opT, unit, row);
            if (conjAll) for (I j = 0; j < n; ++j) row[j] = cj(row[j]);
        }
    }
    return kOk;
}

// C = alpha op(A) + beta op(B); C may be A (transa N) or B (transb N)
template <class T> int geam(int ta, int tb, I m, I n, T alpha, const T* A, I lda, T beta, const T* B, I ldb,
                            T* Cm, I ldc) {
    if (!okOp(ta) || !okOp(tb) || m < 0 || n < 0 || ldc < std::max<I>(1, m)) return kInvalid;
    if ((alpha != T(0) || A) && lda < std::max<I>(1, ta == N ? m : n)) return kInvalid;
    if ((beta != T(0) || B) && ldb < std::max<I>(1, tb == N ? m : n)) return kInvalid;
    if (m == 0 || n == 0) return kOk;
    if ((alpha != T(0) && !A) || (beta != T(0) && !B)) return kInvalid;
    if ((Cm == A && ta != N) || (Cm == B && tb != N)) return kInvalid;
    for (I j = 0; j < n; ++j)
        for (I i = 0; i < m; ++i) {
            T v(0);
            if (alpha != T(0)) v += alpha * opAt(A, lda, ta, i, j);
            if (beta != T(0)) v += beta * opAt(B, ldb, tb, i, j);
            Cm[i + j * ldc] = v;
        }
    return kOk;
}

// C = A diag(x) (right) or diag(x) A (left); C may be A
template <class T> int dgmm(int side, I m, I n, const T* A, I lda, const T* x, I incx, T* Cm, I ldc) {
    if (!okSide(side) || m < 0 || n < 0 || lda < std::max<I>(1, m) || ldc < std::max<I>(1, m)) return kInvalid;
    if (m == 0 || n == 0) return kOk;
    const I lx = side == Left ? m : n;
    // dgmm's increment may be 0 (a scalar) and negative increments count from the end
    auto X = [&](I i) { return incx == 0 ? x[0] : (incx > 0 ? x[i * incx] : x[(lx - 1 - i) * -incx]); };
    for (I j = 0; j < n; ++j)
        for (I i = 0; i < m; ++i) Cm[i + j * ldc] = A[i + j * lda] * X(side == Left ? i : j);
    return kOk;
}

// packed <-> full triangle
template <class T> int tpttr(int uplo, I n, const T* AP, T* A, I lda) {
    if (!okFill(uplo) || n < 0 || lda < std::max<I>(1, n)) return kInvalid;
    const Tri<T> t{AP, n, 0, 0, Store::Packed, uplo};
    for (I j = 0; j < n; ++j)
        for (I i = 0; i < n; ++i)
            if (t.in(i, j)) A[i + j * lda] = t.at(i, j);
    return kOk;
}
template <class T> int trttp(int uplo, I n, const T* A, I lda, T* AP) {
    if (!okFill(uplo) || n < 0 || lda < std::max<I>(1, n)) return kInvalid;
    const TriW<T> t{AP, n, 0, Store::Packed, uplo};
    for (I j = 0; j < n; ++j)
        for (I i = uplo == Upper ? 0 : j; i <= (uplo == Upper ? j : n - 1); ++i) t.at(i, j) = A[i + j * lda];
    return kOk;
}

// ── LAPACK-like batched routines ─────────────────────────────────────────────
// LU with partial pivoting (P: 1-based pivots, nullptr: no pivoting); info = first zero pivot (1-based)
template <class T> int getrf(I n, T* A, I lda, int* P, int* info) {
    *info = 0;
    for (I k = 0; k < n; ++k) {
        I p = k;
        if (P) {
            real_t<T> best = -1;
            for (I i = k; i < n; ++i) {
                const real_t<T> v = absre(A[i + k * lda]);
                if (v > best) { best = v; p = i; }
            }
            P[k] = static_cast<int>(p + 1);
            if (p != k)
                for (I j = 0; j < n; ++j) std::swap(A[k + j * lda], A[p + j * lda]);
        }
        const T piv = A[k + k * lda];
        if (piv == T(0)) {
            if (*info == 0) *info = static_cast<int>(k + 1);
            continue;
        }
        for (I i = k + 1; i < n; ++i) A[i + k * lda] /= piv;
        for (I j = k + 1; j < n; ++j) {
            const T akj = A[k + j * lda];
            if (akj == T(0)) continue;
            for (I i = k + 1; i < n; ++i) A[i + j * lda] -= A[i + k * lda] * akj;
        }
    }
    return kOk;
}
// solve op(A) X = B with A's LU factors
template <class T> void getrs(int op, I n, I nrhs, const T* LU, I lda, const int* P, T* B, I ldb) {
    const Tri<T> L{LU, n, lda, 0, Store::Full, Lower}, U{LU, n, lda, 0, Store::Full, Upper};
    for (I j = 0; j < nrhs; ++j) {
        Vec<T> b{B + j * ldb, 1, n};
        if (op == N) {
            if (P) for (I i = 0; i < n; ++i) if (P[i] - 1 != i) std::swap(b[i], b[P[i] - 1]);
            trsvAny(L, N, true, b);
            trsvAny(U, N, false, b);
        } else {
            trsvAny(U, op, false, b);
            trsvAny(L, op, true, b);
            if (P) for (I i = n - 1; i >= 0; --i) if (P[i] - 1 != i) std::swap(b[i], b[P[i] - 1]);
        }
    }
}
// Householder QR as LAPACK's geqrf: R on and above the diagonal, v below it (v[0] = 1 implied), tau
template <class T> void geqrf(I m, I n, T* A, I lda, T* tau) {
    using R = real_t<T>;
    const I kmax = std::min(m, n);
    for (I k = 0; k < kmax; ++k) {
        T* x = A + k + k * lda;
        const I len = m - k;
        const R xnorm = nrm2(len - 1, x + 1, 1);
        const T alpha = x[0];
        R alphr = re(alpha), alphi = 0;
        if constexpr (isCx<T>) alphi = alpha.imag();
        if (xnorm == 0 && alphi == 0) { tau[k] = T(0); continue; }
        R beta = -std::copysign(std::sqrt(alphr * alphr + alphi * alphi + xnorm * xnorm), alphr);
        T tk;
        if constexpr (isCx<T>) tk = T((beta - alphr) / beta, -alphi / beta);
        else tk = (beta - alphr) / beta;
        const T scal = T(1) / (alpha - T(beta));
        for (I i = 1; i < len; ++i) x[i] *= scal;
        x[0] = T(beta);
        tau[k] = tk;
        // apply H^H = I - conj(tau) v v^H to the remaining columns
        for (I j = k + 1; j < n; ++j) {
            T* c = A + k + j * lda;
            T w = c[0];
            for (I i = 1; i < len; ++i) w += cj(x[i]) * c[i];
            w *= cj(tk);
            c[0] -= w;
            for (I i = 1; i < len; ++i) c[i] -= x[i] * w;
        }
    }
}
// apply Q^H (from geqrf) to the m x nrhs C
template <class T> void ormqrH(I m, I n, const T* A, I lda, const T* tau, T* Cm, I ldc, I nrhs) {
    for (I k = 0; k < std::min(m, n); ++k) {
        const T* v = A + k + k * lda;
        const I len = m - k;
        for (I j = 0; j < nrhs; ++j) {
            T* c = Cm + k + j * ldc;
            T w = c[0];
            for (I i = 1; i < len; ++i) w += cj(v[i]) * c[i];
            w *= cj(tau[k]);
            c[0] -= w;
            for (I i = 1; i < len; ++i) c[i] -= v[i] * w;
        }
    }
}

}  // namespace vgre_blas
