// Dense LAPACK for cuSOLVER's dense API, from scratch: column-major matrices with a leading
// dimension, 64-bit sizes, the four element types (float, double, complex<float>,
// complex<double>). The algorithms are LAPACK's unblocked ones (potf2, getf2, geqr2, org2r,
// orm2r, org2l, orm2l, orgl2, larft, sytf2 / sytrs, gebd2, sytd2 / hetd2, trti2, lauu2), so the
// factors are stored exactly as LAPACK — and therefore cuSOLVER — stores them: Householder
// vectors with an implicit unit entry and their tau, 1-based pivots, Bunch-Kaufman pivots
// negative for 2x2 blocks, Cholesky factors in the referenced triangle only.
#pragma once

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>
#include <vector>

namespace vgre_la {

using idx = int64_t;

template <class T> struct Real { using type = T; };
template <class T> struct Real<std::complex<T>> { using type = T; };
template <class T> using real_t = typename Real<T>::type;
template <class T> struct IsCx : std::false_type {};
template <class T> struct IsCx<std::complex<T>> : std::true_type {};

template <class T> inline T cj(T x) { return x; }
template <class T> inline std::complex<T> cj(std::complex<T> x) { return std::conj(x); }
template <class T> inline T re(T x) { return x; }
template <class T> inline T re(std::complex<T> x) { return x.real(); }
template <class T> inline T im(T) { return T(0); }
template <class T> inline T im(std::complex<T> x) { return x.imag(); }
template <class T> inline T abs1(T x) { return std::fabs(x); }
template <class T> inline T abs1(std::complex<T> x) { return std::fabs(x.real()) + std::fabs(x.imag()); }
template <class T> inline real_t<T> absv(T x) { return std::abs(x); }
template <class T> inline T fromReal(real_t<T> r) { return T(r); }
template <class T> inline bool isnan_(T x) { return std::isnan(re(x)) || std::isnan(im(x)); }
template <class T> inline real_t<T> epsOf() { return std::numeric_limits<real_t<T>>::epsilon() / 2; }   // LAPACK's 'Epsilon'
template <class T> inline real_t<T> sfmin() { return std::numeric_limits<real_t<T>>::min(); }

// A column-major view
template <class T> struct M {
    T* p;
    idx ld;
    T& operator()(idx i, idx j) const { return p[i + j * ld]; }
};
template <class T> inline M<T> mv(T* p, idx ld) { return {p, ld}; }

template <class T> inline real_t<T> nrm2(idx n, const T* x, idx incx = 1) {
    real_t<T> scale = 0, ssq = 1;   // LAPACK's scaled sum of squares
    for (idx i = 0; i < n; ++i) {
        for (real_t<T> v : {re(x[i * incx]), im(x[i * incx])}) {
            if (v == 0) continue;
            const real_t<T> a = std::fabs(v);
            if (scale < a) { ssq = 1 + ssq * (scale / a) * (scale / a); scale = a; }
            else ssq += (a / scale) * (a / scale);
        }
    }
    return scale * std::sqrt(ssq);
}

// ── Cholesky ──────────────────────────────────────────────────────────────────
// lower: A = L L^H; upper: A = U^H U. Returns info (0, or the order of the first leading minor
// that is not positive definite; the factorization stops there).
template <class T> idx potrf(bool lower, idx n, T* a, idx lda) {
    M<T> A = mv(a, lda);
    for (idx j = 0; j < n; ++j) {
        real_t<T> ajj = re(A(j, j));
        if (lower) for (idx k = 0; k < j; ++k) ajj -= std::norm(std::complex<real_t<T>>(re(A(j, k)), im(A(j, k))));
        else for (idx k = 0; k < j; ++k) ajj -= std::norm(std::complex<real_t<T>>(re(A(k, j)), im(A(k, j))));
        if (!(ajj > 0)) { A(j, j) = fromReal<T>(ajj); return j + 1; }
        ajj = std::sqrt(ajj);
        A(j, j) = fromReal<T>(ajj);
        if (lower) {
            for (idx k = 0; k < j; ++k) {
                const T ljk = cj(A(j, k));
                if (ljk == T(0)) continue;
                for (idx i = j + 1; i < n; ++i) A(i, j) -= A(i, k) * ljk;
            }
            for (idx i = j + 1; i < n; ++i) A(i, j) /= ajj;
        } else {
            for (idx i = j + 1; i < n; ++i) {
                T s = A(j, i);
                for (idx k = 0; k < j; ++k) s -= cj(A(k, j)) * A(k, i);
                A(j, i) = s / ajj;
            }
        }
    }
    return 0;
}
// solve A X = B with the Cholesky factor
template <class T> void potrs(bool lower, idx n, idx nrhs, const T* a, idx lda, T* b, idx ldb) {
    const M<T> A = mv(const_cast<T*>(a), lda);
    for (idx c = 0; c < nrhs; ++c) {
        T* x = b + c * ldb;
        if (lower) {   // L y = b, L^H x = y
            for (idx i = 0; i < n; ++i) {
                T s = x[i];
                for (idx k = 0; k < i; ++k) s -= A(i, k) * x[k];
                x[i] = s / A(i, i);
            }
            for (idx i = n - 1; i >= 0; --i) {
                T s = x[i];
                for (idx k = i + 1; k < n; ++k) s -= cj(A(k, i)) * x[k];
                x[i] = s / cj(A(i, i));
            }
        } else {       // U^H y = b, U x = y
            for (idx i = 0; i < n; ++i) {
                T s = x[i];
                for (idx k = 0; k < i; ++k) s -= cj(A(k, i)) * x[k];
                x[i] = s / cj(A(i, i));
            }
            for (idx i = n - 1; i >= 0; --i) {
                T s = x[i];
                for (idx k = i + 1; k < n; ++k) s -= A(i, k) * x[k];
                x[i] = s / A(i, i);
            }
        }
    }
}
// triangular inverse in place; returns info (the first exactly zero diagonal, 1-based)
template <class T> idx trtri(bool lower, bool unit, idx n, T* a, idx lda) {
    M<T> A = mv(a, lda);
    if (!unit)
        for (idx j = 0; j < n; ++j)
            if (A(j, j) == T(0)) return j + 1;
    if (!lower) {
        for (idx j = 0; j < n; ++j) {
            T ajj;
            if (!unit) { A(j, j) = T(1) / A(j, j); ajj = -A(j, j); }
            else ajj = T(-1);
            // A(0:j, j) = A(0:j, 0:j) (inverted, upper) * A(0:j, j), then scale
            for (idx i = 0; i < j; ++i) {
                T s = unit ? A(i, j) : A(i, i) * A(i, j);
                for (idx k = i + 1; k < j; ++k) s += A(i, k) * A(k, j);
                A(i, j) = s;
            }
            for (idx i = 0; i < j; ++i) A(i, j) *= ajj;
        }
    } else {
        for (idx j = n - 1; j >= 0; --j) {
            T ajj;
            if (!unit) { A(j, j) = T(1) / A(j, j); ajj = -A(j, j); }
            else ajj = T(-1);
            for (idx i = n - 1; i > j; --i) {
                T s = unit ? A(i, j) : A(i, i) * A(i, j);
                for (idx k = j + 1; k < i; ++k) s += A(i, k) * A(k, j);
                A(i, j) = s;
            }
            for (idx i = j + 1; i < n; ++i) A(i, j) *= ajj;
        }
    }
    return 0;
}
// upper: A := U U^H; lower: A := L^H L (the referenced triangle)
template <class T> void lauum(bool lower, idx n, T* a, idx lda) {
    M<T> A = mv(a, lda);
    std::vector<T> F(static_cast<size_t>(n * n));
    for (idx j = 0; j < n; ++j)
        for (idx i = 0; i < n; ++i)
            F[i + j * n] = (lower ? i >= j : i <= j) ? A(i, j) : T(0);
    for (idx j = 0; j < n; ++j)
        for (idx i = 0; i < n; ++i) {
            if (lower ? i < j : i > j) continue;
            T s = 0;
            if (!lower) for (idx k = j; k < n; ++k) s += F[i + k * n] * cj(F[j + k * n]);   // (U U^H)(i, j)
            else for (idx k = i; k < n; ++k) s += cj(F[k + i * n]) * F[k + j * n];           // (L^H L)(i, j)
            A(i, j) = s;
        }
}
// inverse of a Hermitian positive definite matrix from its Cholesky factor
template <class T> idx potri(bool lower, idx n, T* a, idx lda) {
    const idx info = trtri(lower, false, n, a, lda);
    if (info) return info;
    lauum(lower, n, a, lda);
    return 0;
}

// ── LU ────────────────────────────────────────────────────────────────────────
// A = P L U, partial pivoting (ipiv: 1-based rows; NULL: no pivoting). Returns info: the first
// exactly zero U(i, i), 1-based (the factorization completes).
template <class T, class I> idx getrf(idx m, idx n, T* a, idx lda, I* ipiv) {
    M<T> A = mv(a, lda);
    idx info = 0;
    const idx mn = std::min(m, n);
    for (idx j = 0; j < mn; ++j) {
        idx p = j;
        if (ipiv) {
            real_t<T> best = abs1(A(j, j));
            for (idx i = j + 1; i < m; ++i)
                if (abs1(A(i, j)) > best) { best = abs1(A(i, j)); p = i; }
            ipiv[j] = static_cast<I>(p + 1);
        }
        if (A(p, j) != T(0)) {
            if (p != j)
                for (idx c = 0; c < n; ++c) std::swap(A(j, c), A(p, c));
            const T piv = A(j, j);
            if (absv(piv) >= sfmin<T>()) {
                const T r = T(1) / piv;
                for (idx i = j + 1; i < m; ++i) A(i, j) *= r;
            } else {
                for (idx i = j + 1; i < m; ++i) A(i, j) /= piv;
            }
        } else if (info == 0) {
            info = j + 1;
        }
        for (idx c = j + 1; c < n; ++c) {
            const T u = A(j, c);
            if (u == T(0)) continue;
            for (idx i = j + 1; i < m; ++i) A(i, c) -= A(i, j) * u;
        }
    }
    return info;
}
// row interchanges of LAPACK's laswp: rows k1..k2 (1-based), pivots read with stride incx
template <class T, class I> void laswp(idx n, T* a, idx lda, idx k1, idx k2, const I* ipiv, idx incx) {
    M<T> A = mv(a, lda);
    if (incx == 0) return;
    idx ix0, i1, i2, inc;
    if (incx > 0) { ix0 = k1; i1 = k1; i2 = k2; inc = 1; }
    else { ix0 = k1 + (k1 - k2) * incx; i1 = k2; i2 = k1; inc = -1; }
    idx ix = ix0;
    for (idx i = i1; inc > 0 ? i <= i2 : i >= i2; i += inc) {
        const idx ip = static_cast<idx>(ipiv[ix - 1]);
        if (ip != i)
            for (idx c = 0; c < n; ++c) std::swap(A(i - 1, c), A(ip - 1, c));
        ix += incx;
    }
}
// solve op(A) X = B with getrf's factors (trans: 0 N, 1 T, 2 C)
template <class T, class I> void getrs(int trans, idx n, idx nrhs, const T* a, idx lda, const I* ipiv, T* b, idx ldb) {
    const M<T> A = mv(const_cast<T*>(a), lda);
    auto op = [&](T x) { return trans == 2 ? cj(x) : x; };
    if (trans == 0 && ipiv) laswp(nrhs, b, ldb, 1, n, ipiv, 1);
    for (idx c = 0; c < nrhs; ++c) {
        T* x = b + c * ldb;
        if (trans == 0) {
            for (idx i = 0; i < n; ++i)
                for (idx k = 0; k < i; ++k) x[i] -= A(i, k) * x[k];
            for (idx i = n - 1; i >= 0; --i) {
                T s = x[i];
                for (idx k = i + 1; k < n; ++k) s -= A(i, k) * x[k];
                x[i] = s / A(i, i);
            }
        } else {   // U^T y = b, L^T x = y
            for (idx i = 0; i < n; ++i) {
                T s = x[i];
                for (idx k = 0; k < i; ++k) s -= op(A(k, i)) * x[k];
                x[i] = s / op(A(i, i));
            }
            for (idx i = n - 1; i >= 0; --i)
                for (idx k = i + 1; k < n; ++k) x[i] -= op(A(k, i)) * x[k];
        }
    }
    if (trans != 0 && ipiv) laswp(nrhs, b, ldb, 1, n, ipiv, -1);
}

// ── Householder reflectors ────────────────────────────────────────────────────
// larfg: H^H (alpha; x) = (beta; 0), H = I - tau v v^H, v = (1; x'); beta real. Overwrites
// alpha with beta and x with x'.
template <class T> T larfg(idx n, T& alpha, T* x, idx incx) {
    if (n <= 0) return T(0);
    real_t<T> xnorm = nrm2(n - 1, x, incx);
    const real_t<T> ar = re(alpha), ai = im(alpha);
    if (xnorm == 0 && ai == 0) return T(0);
    real_t<T> beta = -std::copysign(std::hypot(std::hypot(ar, ai), xnorm), ar);
    const real_t<T> safmin = sfmin<T>() / epsOf<T>();
    int knt = 0;
    if (std::fabs(beta) < safmin) {   // rescale (LAPACK)
        const real_t<T> rsafmn = 1 / safmin;
        T al = alpha;
        do {
            ++knt;
            for (idx i = 0; i < n - 1; ++i) x[i * incx] *= rsafmn;
            beta *= rsafmn;
            al *= rsafmn;
        } while (std::fabs(beta) < safmin && knt < 20);
        xnorm = nrm2(n - 1, x, incx);
        alpha = al;
        beta = -std::copysign(std::hypot(std::hypot(re(alpha), im(alpha)), xnorm), re(alpha));
    }
    T tau;
    if constexpr (IsCx<T>::value) tau = T((beta - re(alpha)) / beta, -im(alpha) / beta);
    else tau = (beta - alpha) / beta;
    const T scal = T(1) / (alpha - T(beta));
    for (idx i = 0; i < n - 1; ++i) x[i * incx] *= scal;
    for (int k = 0; k < knt; ++k) beta *= safmin;
    alpha = T(beta);
    return tau;
}
// apply H = I - tau v v^H: left C := H C (C m x n, v length m); right C := C H (v length n)
template <class T> void larf(bool left, idx m, idx n, const T* v, idx incv, T tau, T* c, idx ldc) {
    if (tau == T(0)) return;
    M<T> C = mv(c, ldc);
    if (left) {
        for (idx j = 0; j < n; ++j) {
            T w = 0;
            for (idx i = 0; i < m; ++i) w += cj(v[i * incv]) * C(i, j);
            w *= tau;
            if (w == T(0)) continue;
            for (idx i = 0; i < m; ++i) C(i, j) -= v[i * incv] * w;
        }
    } else {
        std::vector<T> w(static_cast<size_t>(m), T(0));
        for (idx j = 0; j < n; ++j) {
            const T vj = v[j * incv];
            if (vj == T(0)) continue;
            for (idx i = 0; i < m; ++i) w[i] += C(i, j) * vj;
        }
        for (idx j = 0; j < n; ++j) {
            const T f = tau * cj(v[j * incv]);
            if (f == T(0)) continue;
            for (idx i = 0; i < m; ++i) C(i, j) -= w[i] * f;
        }
    }
}
template <class T> void lacgv(idx n, T* x, idx incx) {
    if constexpr (IsCx<T>::value)
        for (idx i = 0; i < n; ++i) x[i * incx] = std::conj(x[i * incx]);
}

// A = Q R (geqr2)
template <class T> void geqrf(idx m, idx n, T* a, idx lda, T* tau) {
    M<T> A = mv(a, lda);
    const idx k = std::min(m, n);
    for (idx i = 0; i < k; ++i) {
        tau[i] = larfg(m - i, A(i, i), &A(std::min(i + 1, m - 1), i), 1);
        if (i < n - 1) {
            const T aii = A(i, i);
            A(i, i) = T(1);
            larf(true, m - i, n - i - 1, &A(i, i), 1, cj(tau[i]), &A(i, i + 1), lda);
            A(i, i) = aii;
        }
    }
}
// the first n columns of Q = H(0) ... H(k-1) (org2r / ung2r)
template <class T> void orgqr(idx m, idx n, idx k, T* a, idx lda, const T* tau) {
    M<T> A = mv(a, lda);
    for (idx j = k; j < n; ++j) {
        for (idx i = 0; i < m; ++i) A(i, j) = T(0);
        A(j, j) = T(1);
    }
    for (idx i = k - 1; i >= 0; --i) {
        if (i < n - 1) {
            A(i, i) = T(1);
            larf(true, m - i, n - i - 1, &A(i, i), 1, tau[i], &A(i, i + 1), lda);
        }
        for (idx l = i + 1; l < m; ++l) A(l, i) *= -tau[i];
        A(i, i) = T(1) - tau[i];
        for (idx l = 0; l < i; ++l) A(l, i) = T(0);
    }
}
// apply Q (geqrf's) or Q^H: side left C := op(Q) C, right C := C op(Q) (orm2r / unm2r)
template <class T> void ormqr(bool left, bool trans, idx m, idx n, idx k, T* a, idx lda, const T* tau, T* c, idx ldc) {
    M<T> A = mv(a, lda), C = mv(c, ldc);
    const bool fwd = (left && trans) || (!left && !trans);
    for (idx s = 0; s < k; ++s) {
        const idx i = fwd ? s : k - 1 - s;
        const T taui = trans ? cj(tau[i]) : tau[i];
        const T aii = A(i, i);
        A(i, i) = T(1);
        if (left) larf(true, m - i, n, &A(i, i), 1, taui, &C(i, 0), ldc);
        else larf(false, m, n - i, &A(i, i), 1, taui, &C(0, i), ldc);
        A(i, i) = aii;
    }
}
// QL: the last n columns of Q = H(k-1) ... H(0) (org2l / ung2l)
template <class T> void orgql(idx m, idx n, idx k, T* a, idx lda, const T* tau) {
    M<T> A = mv(a, lda);
    for (idx j = 0; j < n - k; ++j) {
        for (idx l = 0; l < m; ++l) A(l, j) = T(0);
        A(m - n + j, j) = T(1);
    }
    for (idx i = 0; i < k; ++i) {
        const idx ii = n - k + i;
        A(m - n + ii, ii) = T(1);
        larf(true, m - n + ii + 1, ii, &A(0, ii), 1, tau[i], a, lda);
        for (idx l = 0; l < m - n + ii; ++l) A(l, ii) *= -tau[i];
        A(m - n + ii, ii) = T(1) - tau[i];
        for (idx l = m - n + ii + 1; l < m; ++l) A(l, ii) = T(0);
    }
}
// apply the QL Q (orm2l / unm2l); nq = m (left) or n (right)
template <class T> void ormql(bool left, bool trans, idx m, idx n, idx k, T* a, idx lda, const T* tau, T* c, idx ldc) {
    M<T> A = mv(a, lda);
    const idx nq = left ? m : n;
    const bool fwd = (left && !trans) || (!left && trans);
    for (idx s = 0; s < k; ++s) {
        const idx i = fwd ? s : k - 1 - s;
        const T taui = trans ? cj(tau[i]) : tau[i];
        const idx r = nq - k + i;
        const T aii = A(r, i);
        A(r, i) = T(1);
        if (left) larf(true, r + 1, n, &A(0, i), 1, taui, c, ldc);
        else larf(false, m, r + 1, &A(0, i), 1, taui, c, ldc);
        A(r, i) = aii;
    }
}
// LQ: the first m rows of Q = H(k-1)^H ... H(0)^H (orgl2 / ungl2)
template <class T> void orglq(idx m, idx n, idx k, T* a, idx lda, const T* tau) {
    M<T> A = mv(a, lda);
    if (k < m)
        for (idx j = 0; j < n; ++j) {
            for (idx l = k; l < m; ++l) A(l, j) = T(0);
            if (j >= k && j < m) A(j, j) = T(1);
        }
    for (idx i = k - 1; i >= 0; --i) {
        if (i < n - 1) {
            lacgv(n - i - 1, &A(i, i + 1), lda);
            if (i < m - 1) {
                A(i, i) = T(1);
                larf(false, m - i - 1, n - i, &A(i, i), lda, cj(tau[i]), &A(i + 1, i), lda);
            }
            for (idx l = i + 1; l < n; ++l) A(i, l) *= -tau[i];
            lacgv(n - i - 1, &A(i, i + 1), lda);
        }
        A(i, i) = T(1) - cj(tau[i]);
        for (idx l = 0; l < i; ++l) A(i, l) = T(0);
    }
}
// the triangular factor T of a block reflector H = I - V T V^H (larft)
template <class T> void larft(bool forward, bool columnwise, idx n, idx k, const T* v, idx ldv, const T* tau, T* t, idx ldt) {
    const M<T> V = mv(const_cast<T*>(v), ldv);
    M<T> Tm = mv(t, ldt);
    // the reflectors as explicit columns of an n x k matrix
    std::vector<T> W(static_cast<size_t>(n * k), T(0));
    for (idx i = 0; i < k; ++i)
        for (idx r = 0; r < n; ++r) {
            const idx one = forward ? i : n - k + i;   // the implicit unit entry
            T x;
            if (r == one) x = T(1);
            else if (forward ? r < one : r > one) x = T(0);
            else x = columnwise ? V(r, i) : cj(V(i, r));
            W[r + i * n] = x;
        }
    auto dotc = [&](idx p, idx q) {   // W(:, p)^H W(:, q)
        T s = 0;
        for (idx r = 0; r < n; ++r) s += cj(W[r + p * n]) * W[r + q * n];
        return s;
    };
    if (forward) {
        for (idx i = 0; i < k; ++i) {
            if (tau[i] == T(0)) {
                for (idx j = 0; j <= i; ++j) Tm(j, i) = T(0);
                continue;
            }
            std::vector<T> col(static_cast<size_t>(i));
            for (idx j = 0; j < i; ++j) col[j] = -tau[i] * dotc(j, i);
            for (idx j = 0; j < i; ++j) {   // T(0:i, i) = T(0:i, 0:i) col (upper)
                T s = 0;
                for (idx l = j; l < i; ++l) s += Tm(j, l) * col[l];
                Tm(j, i) = s;
            }
            Tm(i, i) = tau[i];
        }
    } else {
        for (idx i = k - 1; i >= 0; --i) {
            if (tau[i] == T(0)) {
                for (idx j = i; j < k; ++j) Tm(j, i) = T(0);
                continue;
            }
            std::vector<T> col(static_cast<size_t>(k));
            for (idx j = i + 1; j < k; ++j) col[j] = -tau[i] * dotc(j, i);
            for (idx j = i + 1; j < k; ++j) {   // lower
                T s = 0;
                for (idx l = i + 1; l <= j; ++l) s += Tm(j, l) * col[l];
                Tm(j, i) = s;
            }
            Tm(i, i) = tau[i];
        }
    }
}

// ── Bunch-Kaufman (sytf2 / sytrs), complex symmetric for complex types ─────────
template <class T, class I> idx sytrf(bool lower, idx n, T* a, idx lda, I* ipiv) {
    M<T> A = mv(a, lda);
    using R = real_t<T>;
    const R alpha = (1 + std::sqrt(R(17))) / 8;
    idx info = 0;
    if (!lower) {
        idx k = n - 1;
        while (k >= 0) {
            idx kstep = 1, kp = k, imax = 0;
            const R absakk = abs1(A(k, k));
            // the row of the largest off-diagonal entry (the first on ties)
            R colmax = 0;
            for (idx i = 0; i < k; ++i)
                if (abs1(A(i, k)) > colmax) { colmax = abs1(A(i, k)); imax = i; }
            if (std::max(absakk, colmax) == 0 || std::isnan(absakk)) {
                if (info == 0) info = k + 1;
                kp = k;
            } else {
                if (absakk >= alpha * colmax) {
                    kp = k;
                } else {
                    R rowmax = 0;
                    for (idx j = imax + 1; j <= k; ++j) rowmax = std::max(rowmax, abs1(A(imax, j)));
                    for (idx i = 0; i < imax; ++i) rowmax = std::max(rowmax, abs1(A(i, imax)));
                    if (absakk >= alpha * colmax * (colmax / rowmax)) kp = k;
                    else if (abs1(A(imax, imax)) >= alpha * rowmax) kp = imax;
                    else { kp = imax; kstep = 2; }
                }
                const idx kk = k - kstep + 1;
                if (kp != kk) {
                    for (idx i = 0; i < kp; ++i) std::swap(A(i, kk), A(i, kp));
                    for (idx j = kp + 1; j < kk; ++j) std::swap(A(j, kk), A(kp, j));
                    std::swap(A(kk, kk), A(kp, kp));
                    if (kstep == 2) std::swap(A(k - 1, k), A(kp, k));
                }
                if (kstep == 1) {
                    const T r1 = T(1) / A(k, k);
                    for (idx j = 0; j < k; ++j) {
                        const T f = r1 * A(j, k);
                        for (idx i = 0; i <= j; ++i) A(i, j) -= A(i, k) * f;
                    }
                    for (idx i = 0; i < k; ++i) A(i, k) *= r1;
                } else if (k > 1) {
                    T d12 = A(k - 1, k);
                    const T d22 = A(k - 1, k - 1) / d12, d11 = A(k, k) / d12;
                    const T t = T(1) / (d11 * d22 - T(1));
                    d12 = t / d12;
                    for (idx j = k - 2; j >= 0; --j) {
                        const T wkm1 = d12 * (d11 * A(j, k - 1) - A(j, k));
                        const T wk = d12 * (d22 * A(j, k) - A(j, k - 1));
                        for (idx i = j; i >= 0; --i) A(i, j) -= A(i, k) * wk + A(i, k - 1) * wkm1;
                        A(j, k) = wk;
                        A(j, k - 1) = wkm1;
                    }
                }
            }
            if (kstep == 1) ipiv[k] = static_cast<I>(kp + 1);
            else ipiv[k] = ipiv[k - 1] = static_cast<I>(-(kp + 1));
            k -= kstep;
        }
    } else {
        idx k = 0;
        while (k < n) {
            idx kstep = 1, kp = k, imax = k;
            const R absakk = abs1(A(k, k));
            R colmax = 0;
            for (idx i = k + 1; i < n; ++i)
                if (abs1(A(i, k)) > colmax) { colmax = abs1(A(i, k)); imax = i; }
            if (std::max(absakk, colmax) == 0 || std::isnan(absakk)) {
                if (info == 0) info = k + 1;
                kp = k;
            } else {
                if (absakk >= alpha * colmax) {
                    kp = k;
                } else {
                    R rowmax = 0;
                    for (idx j = k; j < imax; ++j) rowmax = std::max(rowmax, abs1(A(imax, j)));
                    for (idx i = imax + 1; i < n; ++i) rowmax = std::max(rowmax, abs1(A(i, imax)));
                    if (absakk >= alpha * colmax * (colmax / rowmax)) kp = k;
                    else if (abs1(A(imax, imax)) >= alpha * rowmax) kp = imax;
                    else { kp = imax; kstep = 2; }
                }
                const idx kk = k + kstep - 1;
                if (kp != kk) {
                    for (idx i = kp + 1; i < n; ++i) std::swap(A(i, kk), A(i, kp));
                    for (idx j = kk + 1; j < kp; ++j) std::swap(A(j, kk), A(kp, j));
                    std::swap(A(kk, kk), A(kp, kp));
                    if (kstep == 2) std::swap(A(k + 1, k), A(kp, k));
                }
                if (kstep == 1) {
                    if (k < n - 1) {
                        const T d11 = T(1) / A(k, k);
                        for (idx j = k + 1; j < n; ++j) {
                            const T f = d11 * A(j, k);
                            for (idx i = j; i < n; ++i) A(i, j) -= A(i, k) * f;
                        }
                        for (idx i = k + 1; i < n; ++i) A(i, k) *= d11;
                    }
                } else if (k < n - 2) {
                    T d21 = A(k + 1, k);
                    const T d11 = A(k + 1, k + 1) / d21, d22 = A(k, k) / d21;
                    const T t = T(1) / (d11 * d22 - T(1));
                    d21 = t / d21;
                    for (idx j = k + 2; j < n; ++j) {
                        const T wk = d21 * (d11 * A(j, k) - A(j, k + 1));
                        const T wkp1 = d21 * (d22 * A(j, k + 1) - A(j, k));
                        for (idx i = j; i < n; ++i) A(i, j) -= A(i, k) * wk + A(i, k + 1) * wkp1;
                        A(j, k) = wk;
                        A(j, k + 1) = wkp1;
                    }
                }
            }
            if (kstep == 1) ipiv[k] = static_cast<I>(kp + 1);
            else ipiv[k] = ipiv[k + 1] = static_cast<I>(-(kp + 1));
            k += kstep;
        }
    }
    return info;
}
template <class T, class I> void sytrs(bool lower, idx n, idx nrhs, const T* a, idx lda, const I* ipiv, T* b, idx ldb) {
    const M<T> A = mv(const_cast<T*>(a), lda);
    M<T> B = mv(b, ldb);
    auto swapRows = [&](idx r1, idx r2) {
        if (r1 != r2)
            for (idx j = 0; j < nrhs; ++j) std::swap(B(r1, j), B(r2, j));
    };
    if (!lower) {
        idx k = n - 1;
        while (k >= 0) {
            if (ipiv[k] > 0) {
                swapRows(k, static_cast<idx>(ipiv[k]) - 1);
                for (idx j = 0; j < nrhs; ++j) {
                    for (idx i = 0; i < k; ++i) B(i, j) -= A(i, k) * B(k, j);
                    B(k, j) /= A(k, k);
                }
                k -= 1;
            } else {
                swapRows(k - 1, -static_cast<idx>(ipiv[k]) - 1);
                const T akm1k = A(k - 1, k), akm1 = A(k - 1, k - 1) / akm1k, ak = A(k, k) / akm1k;
                const T denom = akm1 * ak - T(1);
                for (idx j = 0; j < nrhs; ++j) {
                    for (idx i = 0; i < k - 1; ++i) B(i, j) -= A(i, k) * B(k, j) + A(i, k - 1) * B(k - 1, j);
                    const T bkm1 = B(k - 1, j) / akm1k, bk = B(k, j) / akm1k;
                    B(k - 1, j) = (ak * bkm1 - bk) / denom;
                    B(k, j) = (akm1 * bk - bkm1) / denom;
                }
                k -= 2;
            }
        }
        k = 0;
        while (k < n) {
            if (ipiv[k] > 0) {
                for (idx j = 0; j < nrhs; ++j)
                    for (idx i = 0; i < k; ++i) B(k, j) -= A(i, k) * B(i, j);
                swapRows(k, static_cast<idx>(ipiv[k]) - 1);
                k += 1;
            } else {
                for (idx j = 0; j < nrhs; ++j)
                    for (idx i = 0; i < k; ++i) {
                        B(k, j) -= A(i, k) * B(i, j);
                        B(k + 1, j) -= A(i, k + 1) * B(i, j);
                    }
                swapRows(k, -static_cast<idx>(ipiv[k]) - 1);
                k += 2;
            }
        }
    } else {
        idx k = 0;
        while (k < n) {
            if (ipiv[k] > 0) {
                swapRows(k, static_cast<idx>(ipiv[k]) - 1);
                for (idx j = 0; j < nrhs; ++j) {
                    for (idx i = k + 1; i < n; ++i) B(i, j) -= A(i, k) * B(k, j);
                    B(k, j) /= A(k, k);
                }
                k += 1;
            } else {
                swapRows(k + 1, -static_cast<idx>(ipiv[k]) - 1);
                const T akm1k = A(k + 1, k), akm1 = A(k, k) / akm1k, ak = A(k + 1, k + 1) / akm1k;
                const T denom = akm1 * ak - T(1);
                for (idx j = 0; j < nrhs; ++j) {
                    for (idx i = k + 2; i < n; ++i) B(i, j) -= A(i, k) * B(k, j) + A(i, k + 1) * B(k + 1, j);
                    const T bkm1 = B(k, j) / akm1k, bk = B(k + 1, j) / akm1k;
                    B(k, j) = (ak * bkm1 - bk) / denom;
                    B(k + 1, j) = (akm1 * bk - bkm1) / denom;
                }
                k += 2;
            }
        }
        k = n - 1;
        while (k >= 0) {
            if (ipiv[k] > 0) {
                for (idx j = 0; j < nrhs; ++j)
                    for (idx i = k + 1; i < n; ++i) B(k, j) -= A(i, k) * B(i, j);
                swapRows(k, static_cast<idx>(ipiv[k]) - 1);
                k -= 1;
            } else {
                for (idx j = 0; j < nrhs; ++j)
                    for (idx i = k + 1; i < n; ++i) {
                        B(k, j) -= A(i, k) * B(i, j);
                        B(k - 1, j) -= A(i, k - 1) * B(i, j);
                    }
                swapRows(k, -static_cast<idx>(ipiv[k]) - 1);
                k -= 2;
            }
        }
    }
}
// inverse from sytrf's factors (into the referenced triangle); info: a singular D block
template <class T, class I> idx sytri(bool lower, idx n, T* a, idx lda, const I* ipiv) {
    M<T> A = mv(a, lda);
    for (idx k = 0; k < n; ++k)   // a 1x1 block of D exactly zero (LAPACK's check)
        if (ipiv[k] > 0 && A(k, k) == T(0)) return k + 1;
    std::vector<T> X(static_cast<size_t>(n * n), T(0));
    for (idx i = 0; i < n; ++i) X[i + i * n] = T(1);
    sytrs(lower, n, n, a, lda, ipiv, X.data(), n);
    for (idx j = 0; j < n; ++j)
        for (idx i = 0; i < n; ++i)
            if (lower ? i >= j : i <= j) A(i, j) = X[i + j * n];
    return 0;
}

// ── bidiagonal and tridiagonal reductions ─────────────────────────────────────
// gebd2: Q^H A P = B (m >= n upper bidiagonal, m < n lower)
template <class T> void gebrd(idx m, idx n, T* a, idx lda, real_t<T>* d, real_t<T>* e, T* tauq, T* taup) {
    M<T> A = mv(a, lda);
    if (m >= n) {
        for (idx i = 0; i < n; ++i) {
            tauq[i] = larfg(m - i, A(i, i), &A(std::min(i + 1, m - 1), i), 1);
            d[i] = re(A(i, i));
            A(i, i) = T(1);
            if (i < n - 1) larf(true, m - i, n - i - 1, &A(i, i), 1, cj(tauq[i]), &A(i, i + 1), lda);
            A(i, i) = T(d[i]);
            if (i < n - 1) {
                lacgv(n - i - 1, &A(i, i + 1), lda);
                taup[i] = larfg(n - i - 1, A(i, i + 1), &A(i, std::min(i + 2, n - 1)), lda);
                e[i] = re(A(i, i + 1));
                A(i, i + 1) = T(1);
                larf(false, m - i - 1, n - i - 1, &A(i, i + 1), lda, taup[i], &A(i + 1, i + 1), lda);
                lacgv(n - i - 1, &A(i, i + 1), lda);
                A(i, i + 1) = T(e[i]);
            } else {
                taup[i] = T(0);
            }
        }
    } else {
        for (idx i = 0; i < m; ++i) {
            lacgv(n - i, &A(i, i), lda);
            taup[i] = larfg(n - i, A(i, i), &A(i, std::min(i + 1, n - 1)), lda);
            d[i] = re(A(i, i));
            A(i, i) = T(1);
            if (i < m - 1) larf(false, m - i - 1, n - i, &A(i, i), lda, taup[i], &A(i + 1, i), lda);
            lacgv(n - i, &A(i, i), lda);
            A(i, i) = T(d[i]);
            if (i < m - 1) {
                tauq[i] = larfg(m - i - 1, A(i + 1, i), &A(std::min(i + 2, m - 1), i), 1);
                e[i] = re(A(i + 1, i));
                A(i + 1, i) = T(1);
                larf(true, m - i - 1, n - i - 1, &A(i + 1, i), 1, cj(tauq[i]), &A(i + 1, i + 1), lda);
                A(i + 1, i) = T(e[i]);
            } else {
                tauq[i] = T(0);
            }
        }
    }
}
// orgbr / ungbr: wantQ generates Q (m x n) from gebrd(m x k), else P^H (m x n) from gebrd(k x n)
template <class T> void orgbr(bool wantQ, idx m, idx n, idx k, T* a, idx lda, const T* tau) {
    M<T> A = mv(a, lda);
    if (wantQ) {
        if (m >= k) {
            orgqr(m, n, k, a, lda, tau);
        } else {   // shift the reflectors one column right; the first row and column of the identity
            for (idx j = m - 1; j >= 1; --j) {
                A(0, j) = T(0);
                for (idx i = j + 1; i < m; ++i) A(i, j) = A(i, j - 1);
            }
            A(0, 0) = T(1);
            for (idx i = 1; i < m; ++i) A(i, 0) = T(0);
            if (m > 1) orgqr(m - 1, m - 1, m - 1, &A(1, 1), lda, tau);
        }
    } else {
        if (k < n) {
            orglq(m, n, k, a, lda, tau);
        } else {   // shift the reflectors one row down
            A(0, 0) = T(1);
            for (idx i = 1; i < n; ++i) A(i, 0) = T(0);
            for (idx j = 1; j < n; ++j) {
                for (idx i = j - 1; i >= 1; --i) A(i, j) = A(i - 1, j);
                A(0, j) = T(0);
            }
            if (n > 1) orglq(n - 1, n - 1, n - 1, &A(1, 1), lda, tau);
        }
    }
}
// sytd2 / hetd2: Q^H A Q = tridiagonal (d, e real)
template <class T> void sytrd(bool lower, idx n, T* a, idx lda, real_t<T>* d, real_t<T>* e, T* tau) {
    M<T> A = mv(a, lda);
    if (n <= 0) return;
    std::vector<T> w(static_cast<size_t>(n));
    // w = taui * A(s, s) v (Hermitian, the referenced triangle), then the rank-2 update
    auto step = [&](idx off, idx len, const T* v, T taui) {
        for (idx r = 0; r < len; ++r) {
            T s = 0;
            for (idx c = 0; c < len; ++c) {
                T arc;
                if (lower) arc = r >= c ? A(off + r, off + c) : cj(A(off + c, off + r));
                else arc = r <= c ? A(off + r, off + c) : cj(A(off + c, off + r));
                if (r == c) arc = T(re(arc));
                s += arc * v[c];
            }
            w[r] = taui * s;
        }
        T dot = 0;
        for (idx r = 0; r < len; ++r) dot += cj(w[r]) * v[r];
        const T alpha = T(-0.5) * taui * dot;
        for (idx r = 0; r < len; ++r) w[r] += alpha * v[r];
        for (idx c = 0; c < len; ++c)
            for (idx r = 0; r < len; ++r) {
                if (lower ? r < c : r > c) continue;
                A(off + r, off + c) -= v[r] * cj(w[c]) + w[r] * cj(v[c]);
            }
        for (idx r = 0; r < len; ++r) A(off + r, off + r) = T(re(A(off + r, off + r)));
    };
    std::vector<T> v(static_cast<size_t>(n));
    if (!lower) {
        A(n - 1, n - 1) = T(re(A(n - 1, n - 1)));
        for (idx i = n - 2; i >= 0; --i) {
            T alpha = A(i, i + 1);
            const T taui = larfg(i + 1, alpha, &A(0, i + 1), 1);
            e[i] = re(alpha);
            if (taui != T(0)) {
                A(i, i + 1) = T(1);
                for (idx r = 0; r <= i; ++r) v[r] = A(r, i + 1);
                step(0, i + 1, v.data(), taui);
            } else {
                A(i, i) = T(re(A(i, i)));
            }
            A(i, i + 1) = T(e[i]);
            d[i + 1] = re(A(i + 1, i + 1));
            tau[i] = taui;
        }
        d[0] = re(A(0, 0));
    } else {
        A(0, 0) = T(re(A(0, 0)));
        for (idx i = 0; i < n - 1; ++i) {
            T alpha = A(i + 1, i);
            const T taui = larfg(n - i - 1, alpha, &A(std::min(i + 2, n - 1), i), 1);
            e[i] = re(alpha);
            if (taui != T(0)) {
                A(i + 1, i) = T(1);
                for (idx r = 0; r < n - i - 1; ++r) v[r] = A(i + 1 + r, i);
                step(i + 1, n - i - 1, v.data(), taui);
            } else {
                A(i + 1, i + 1) = T(re(A(i + 1, i + 1)));
            }
            A(i + 1, i) = T(e[i]);
            d[i] = re(A(i, i));
            tau[i] = taui;
        }
        d[n - 1] = re(A(n - 1, n - 1));
    }
}
// orgtr / ungtr: the Q of sytrd
template <class T> void orgtr(bool lower, idx n, T* a, idx lda, const T* tau) {
    M<T> A = mv(a, lda);
    if (n <= 0) return;
    if (!lower) {
        for (idx j = 0; j < n - 1; ++j) {
            for (idx i = 0; i < j; ++i) A(i, j) = A(i, j + 1);
            A(n - 1, j) = T(0);
        }
        for (idx i = 0; i < n - 1; ++i) A(i, n - 1) = T(0);
        A(n - 1, n - 1) = T(1);
        orgql(n - 1, n - 1, n - 1, a, lda, tau);
    } else {
        for (idx j = n - 1; j >= 1; --j) {
            A(0, j) = T(0);
            for (idx i = j + 1; i < n; ++i) A(i, j) = A(i, j - 1);
        }
        A(0, 0) = T(1);
        for (idx i = 1; i < n; ++i) A(i, 0) = T(0);
        if (n > 1) orgqr(n - 1, n - 1, n - 1, &A(1, 1), lda, tau);
    }
}
// ormtr / unmtr: apply sytrd's Q or Q^H to C
template <class T> void ormtr(bool left, bool lower, bool trans, idx m, idx n, T* a, idx lda, const T* tau, T* c, idx ldc) {
    M<T> A = mv(a, lda), C = mv(c, ldc);
    const idx nq = left ? m : n;
    if (nq <= 1) return;
    const idx mi = left ? m - 1 : m, ni = left ? n : n - 1;
    if (!lower) ormql(left, trans, mi, ni, nq - 1, &A(0, 1), lda, tau, c, ldc);
    else ormqr(left, trans, mi, ni, nq - 1, &A(1, 0), lda, tau, left ? &C(1, 0) : &C(0, 1), ldc);
}

}   // namespace vgre_la
