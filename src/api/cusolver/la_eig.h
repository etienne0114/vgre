// Eigenvalue and singular value decompositions for cuSOLVER's dense API, from scratch:
//   steqr: implicit QL on the symmetric tridiagonal form (with the eigenvectors accumulated);
//   syevd / syevdx / sygvd / sygvdx on sytrd + orgtr + steqr (eigenvalues ascending; the same
//   eigenvalues whether or not vectors are wanted);
//   Jacobi (syevj / sygvj, two-sided; gesvdj, one-sided Hestenes) with the tolerance, sweep
//   limit, sorting, residual and sweep count cuSOLVER reports;
//   gesvd on the one-sided Jacobi SVD (U, V completed to unitary matrices);
//   gesvdr: the randomized range finder with power iterations;
//   geev: Hessenberg reduction and the complex shifted QR algorithm to a Schur form, then the
//   eigenvectors by back substitution (unit 2-norm, largest component real).
#pragma once

#include "la_dense.h"

#include <cstdint>
#include <numeric>

namespace vgre_la {

// ── symmetric tridiagonal QL (z: n x n, columns rotated along; null: values only) ──
// Returns the number of off-diagonals that did not converge. d ascending on return.
template <class T> idx steqr(idx n, real_t<T>* d, real_t<T>* e, T* z, idx ldz) {
    using R = real_t<T>;
    if (n <= 1) return 0;
    std::vector<R> ee(static_cast<size_t>(n), R(0));
    for (idx i = 0; i < n - 1; ++i) ee[i] = e[i];
    const R eps = std::numeric_limits<R>::epsilon();
    idx fail = 0;
    for (idx l = 0; l < n; ++l) {
        idx iter = 0, m;
        do {
            for (m = l; m < n - 1; ++m) {
                const R dd = std::fabs(d[m]) + std::fabs(d[m + 1]);
                if (std::fabs(ee[m]) <= eps * dd || std::fabs(ee[m]) < std::numeric_limits<R>::min()) break;
            }
            if (m != l) {
                if (iter++ == 60) { ++fail; break; }
                R g = (d[l + 1] - d[l]) / (2 * ee[l]);
                R r = std::hypot(g, R(1));
                g = d[m] - d[l] + ee[l] / (g + std::copysign(r, g));
                R s = 1, c = 1, p = 0;
                idx i;
                bool early = false;
                for (i = m - 1; i >= l; --i) {
                    R f = s * ee[i], b = c * ee[i];
                    ee[i + 1] = (r = std::hypot(f, g));
                    if (r == 0) {
                        d[i + 1] -= p;
                        ee[m] = 0;
                        early = true;
                        break;
                    }
                    s = f / r;
                    c = g / r;
                    g = d[i + 1] - p;
                    r = (d[i] - g) * s + 2 * c * b;
                    p = s * r;
                    d[i + 1] = g + p;
                    g = c * r - b;
                    if (z)
                        for (idx k = 0; k < n; ++k) {
                            const T zf = z[k + (i + 1) * ldz];
                            z[k + (i + 1) * ldz] = T(s) * z[k + i * ldz] + T(c) * zf;
                            z[k + i * ldz] = T(c) * z[k + i * ldz] - T(s) * zf;
                        }
                }
                if (early) continue;
                d[l] -= p;
                ee[l] = g;
                ee[m] = 0;
            }
        } while (m != l);
    }
    // ascending, vectors along (selection sort keeps it stable and simple)
    for (idx i = 0; i < n - 1; ++i) {
        idx k = i;
        for (idx j = i + 1; j < n; ++j)
            if (d[j] < d[k]) k = j;
        if (k != i) {
            std::swap(d[i], d[k]);
            if (z)
                for (idx r = 0; r < n; ++r) std::swap(z[r + i * ldz], z[r + k * ldz]);
        }
    }
    return fail;
}

// A = V diag(W) V^H for a Hermitian A (the referenced triangle); vectors into A
template <class T> idx syevd(bool vectors, bool lower, idx n, T* a, idx lda, real_t<T>* w) {
    if (n == 0) return 0;
    std::vector<real_t<T>> e(static_cast<size_t>(std::max<idx>(n - 1, 1)));
    std::vector<T> tau(static_cast<size_t>(std::max<idx>(n - 1, 1)));
    sytrd(lower, n, a, lda, w, e.data(), tau.data());
    if (!vectors) return steqr<T>(n, w, e.data(), nullptr, 0);
    orgtr(lower, n, a, lda, tau.data());
    return steqr<T>(n, w, e.data(), a, lda);
}
// the eigenvalues selected by range (all; vl < w <= vu; il..iu, 1-based) and their vectors:
// returns info, *meig the count, W and A's first meig columns
template <class T> idx syevdx(bool vectors, int range, real_t<T> vl, real_t<T> vu, idx il, idx iu, bool lower, idx n,
                              T* a, idx lda, real_t<T>* w, idx* meig) {
    std::vector<real_t<T>> all(static_cast<size_t>(std::max<idx>(n, 1)));
    const idx info = syevd(vectors, lower, n, a, lda, all.data());
    idx first = 0, count = n;
    if (range == 1) {   // value range
        first = n;
        count = 0;
        for (idx i = 0; i < n; ++i)
            if (all[i] > vl && all[i] <= vu) {
                if (first == n) first = i;
                ++count;
            }
        if (count == 0) first = 0;
    } else if (range == 2) {
        first = il - 1;
        count = std::max<idx>(0, iu - il + 1);
    }
    for (idx i = 0; i < count; ++i) w[i] = all[first + i];
    if (vectors && first > 0)
        for (idx j = 0; j < count; ++j)
            for (idx r = 0; r < n; ++r) a[r + j * lda] = a[r + (first + j) * lda];
    *meig = count;
    return info;
}

// the full Hermitian matrix of a referenced triangle
template <class T> std::vector<T> fullHermitian(bool lower, idx n, const T* a, idx lda) {
    std::vector<T> F(static_cast<size_t>(n * n));
    for (idx j = 0; j < n; ++j)
        for (idx i = 0; i < n; ++i) {
            const bool ref = lower ? i >= j : i <= j;
            F[i + j * n] = ref ? a[i + j * lda] : cj(a[j + i * lda]);
            if (i == j) F[i + j * n] = T(re(F[i + j * n]));
        }
    return F;
}
// generalized problem to standard: C = op(B factor) as itype; returns info of the Cholesky (> 0: n + i)
// and leaves B's factor in B. Back transform: X = backT(Y).
template <class T> struct Gen {
    idx n;
    bool lower;
    int itype;
    std::vector<T> F;   // the Cholesky factor, full (L lower or U upper)
    // C from the full A
    std::vector<T> reduce(const std::vector<T>& A) const {
        // B = L L^H (lower) or U^H U (upper): with the factor K, B = K K^H where K = L or U^H
        std::vector<T> K(static_cast<size_t>(n * n));
        for (idx j = 0; j < n; ++j)
            for (idx i = 0; i < n; ++i) K[i + j * n] = lower ? F[i + j * n] : cj(F[j + i * n]);
        std::vector<T> C = A;
        if (itype == 1) {   // C = K^{-1} A K^{-H}
            solveK(C, false);
            transposeConj(C);
            solveK(C, false);
            transposeConj(C);
        } else {            // C = K^H A K
            C = mul(conjT(K), mul(A, K));
        }
        for (idx i = 0; i < n; ++i) C[i + i * n] = T(re(C[i + i * n]));
        return C;
    }
    // eigenvectors of the original problem: itype 1, 2: X = K^{-H} Y; itype 3: X = K Y
    void back(std::vector<T>& Y, idx cols) const {
        std::vector<T> K(static_cast<size_t>(n * n));
        for (idx j = 0; j < n; ++j)
            for (idx i = 0; i < n; ++i) K[i + j * n] = lower ? F[i + j * n] : cj(F[j + i * n]);
        if (itype == 3) {
            std::vector<T> X(static_cast<size_t>(n * cols), T(0));
            for (idx c = 0; c < cols; ++c)
                for (idx k = 0; k < n; ++k)
                    for (idx i = 0; i < n; ++i) X[i + c * n] += K[i + k * n] * Y[k + c * n];
            Y = X;
        } else {   // K^H X = Y, K lower triangular: back substitution
            for (idx c = 0; c < cols; ++c)
                for (idx i = n - 1; i >= 0; --i) {
                    T s = Y[i + c * n];
                    for (idx k = i + 1; k < n; ++k) s -= cj(K[k + i * n]) * Y[k + c * n];
                    Y[i + c * n] = s / cj(K[i + i * n]);
                }
        }
    }
    void solveK(std::vector<T>& X, bool) const {   // X := K^{-1} X, K lower = L or U^H
        for (idx c = 0; c < n; ++c)
            for (idx i = 0; i < n; ++i) {
                T s = X[i + c * n];
                for (idx k = 0; k < i; ++k) s -= Kat(i, k) * X[k + c * n];
                X[i + c * n] = s / Kat(i, i);
            }
    }
    T Kat(idx i, idx j) const { return lower ? F[i + j * n] : cj(F[j + i * n]); }
    void transposeConj(std::vector<T>& X) const {
        std::vector<T> Y(X.size());
        for (idx j = 0; j < n; ++j)
            for (idx i = 0; i < n; ++i) Y[j + i * n] = cj(X[i + j * n]);
        X = Y;
    }
    std::vector<T> conjT(const std::vector<T>& X) const {
        std::vector<T> Y(X.size());
        for (idx j = 0; j < n; ++j)
            for (idx i = 0; i < n; ++i) Y[j + i * n] = cj(X[i + j * n]);
        return Y;
    }
    std::vector<T> mul(const std::vector<T>& X, const std::vector<T>& Y) const {
        std::vector<T> Z(static_cast<size_t>(n * n), T(0));
        for (idx j = 0; j < n; ++j)
            for (idx k = 0; k < n; ++k) {
                const T y = Y[k + j * n];
                if (y == T(0)) continue;
                for (idx i = 0; i < n; ++i) Z[i + j * n] += X[i + k * n] * y;
            }
        return Z;
    }
};
// factor B (its referenced triangle, in place); info > 0 is n + the failed minor
template <class T> idx genSetup(Gen<T>& g, int itype, bool lower, idx n, T* b, idx ldb) {
    g.n = n;
    g.lower = lower;
    g.itype = itype;
    const idx info = potrf(lower, n, b, ldb);
    if (info) return n + info;
    g.F.assign(static_cast<size_t>(n * n), T(0));
    for (idx j = 0; j < n; ++j)
        for (idx i = 0; i < n; ++i)
            if (lower ? i >= j : i <= j) g.F[i + j * n] = b[i + j * ldb];
    return 0;
}
// sygvd / sygvdx: A x = w B x (itype 1), A B x = w x (2), B A x = w x (3)
template <class T> idx sygvdx(int itype, bool vectors, int range, real_t<T> vl, real_t<T> vu, idx il, idx iu, bool lower, idx n,
                              T* a, idx lda, T* b, idx ldb, real_t<T>* w, idx* meig) {
    Gen<T> g;
    idx info = genSetup(g, itype, lower, n, b, ldb);
    if (info) return info;
    std::vector<T> C = g.reduce(fullHermitian(lower, n, a, lda));
    idx m = 0;
    info = syevdx(vectors, range, vl, vu, il, iu, true, n, C.data(), n, w, &m);
    if (meig) *meig = m;
    if (vectors) {
        g.back(C, m);
        for (idx j = 0; j < m; ++j)
            for (idx i = 0; i < n; ++i) a[i + j * lda] = C[i + j * n];
    } else {   // A is destroyed in LAPACK; leave the reduced matrix's triangle
        for (idx j = 0; j < n; ++j)
            for (idx i = 0; i < n; ++i)
                if (lower ? i >= j : i <= j) a[i + j * lda] = C[i + j * n];
    }
    return info;
}

// ── Jacobi ────────────────────────────────────────────────────────────────────
struct JacobiResult {
    double residual = 0;
    int sweeps = 0;
    bool converged = true;
};
// the rotation diagonalizing [[a, b], [conj(b), d]]: columns p, q get
// (c x_p - s delta x_q, s x_p + c delta x_q), delta = conj(b) / |b|
template <class T> struct Rot {
    real_t<T> c, s;
    T delta;
    real_t<T> t;
};
template <class T> Rot<T> jacobiRot(real_t<T> a, T b, real_t<T> d) {
    using R = real_t<T>;
    const R ab = absv(b);
    Rot<T> r;
    r.delta = cj(b) / T(ab);
    const R tau = (d - a) / (2 * ab);
    const R t = (tau >= 0 ? R(1) : R(-1)) / (std::fabs(tau) + std::sqrt(1 + tau * tau));
    r.c = 1 / std::sqrt(1 + t * t);
    r.s = t * r.c;
    r.t = t;
    return r;
}
template <class T> real_t<T> froNorm(idx m, idx n, const T* a, idx lda) {
    real_t<T> s = 0;
    for (idx j = 0; j < n; ++j)
        for (idx i = 0; i < m; ++i) s += std::norm(std::complex<real_t<T>>(re(a[i + j * lda]), im(a[i + j * lda])));
    return std::sqrt(s);
}
// two-sided cyclic Jacobi on a full Hermitian H (n x n, ld n): H -> diag, V the eigenvectors
template <class T> JacobiResult jacobiEig(idx n, std::vector<T>& H, std::vector<T>* V, double tol, int maxSweeps, bool sort,
                                          real_t<T>* w) {
    using R = real_t<T>;
    JacobiResult res;
    if (V) {
        V->assign(static_cast<size_t>(n * n), T(0));
        for (idx i = 0; i < n; ++i) (*V)[i + i * n] = T(1);
    }
    const R normA = froNorm(n, n, H.data(), n);
    const R eps = std::numeric_limits<R>::epsilon();
    auto off = [&]() {
        R s = 0;
        for (idx j = 0; j < n; ++j)
            for (idx i = 0; i < n; ++i)
                if (i != j) s += std::norm(std::complex<R>(re(H[i + j * n]), im(H[i + j * n])));
        return std::sqrt(s);
    };
    R o = off();
    res.converged = o <= tol * normA || n <= 1;
    while (!res.converged && res.sweeps < maxSweeps) {
        ++res.sweeps;
        bool rotated = false;
        for (idx p = 0; p < n - 1; ++p)
            for (idx q = p + 1; q < n; ++q) {
                const T b = H[p + q * n];
                const R app = re(H[p + p * n]), aqq = re(H[q + q * n]);
                if (absv(b) <= eps * std::sqrt(std::fabs(app * aqq)) || absv(b) < std::numeric_limits<R>::min()) continue;
                rotated = true;
                const Rot<T> r = jacobiRot<T>(app, b, aqq);
                for (idx k = 0; k < n; ++k) {   // H := H G
                    const T xp = H[k + p * n], xq = H[k + q * n];
                    H[k + p * n] = T(r.c) * xp - T(r.s) * r.delta * xq;
                    H[k + q * n] = T(r.s) * xp + T(r.c) * r.delta * xq;
                }
                for (idx k = 0; k < n; ++k) {   // H := G^H H
                    const T xp = H[p + k * n], xq = H[q + k * n];
                    H[p + k * n] = T(r.c) * xp - T(r.s) * cj(r.delta) * xq;
                    H[q + k * n] = T(r.s) * xp + T(r.c) * cj(r.delta) * xq;
                }
                H[p + q * n] = H[q + p * n] = T(0);
                H[p + p * n] = T(app - r.t * absv(b));
                H[q + q * n] = T(aqq + r.t * absv(b));
                if (V)
                    for (idx k = 0; k < n; ++k) {
                        T* v = V->data();
                        const T xp = v[k + p * n], xq = v[k + q * n];
                        v[k + p * n] = T(r.c) * xp - T(r.s) * r.delta * xq;
                        v[k + q * n] = T(r.s) * xp + T(r.c) * r.delta * xq;
                    }
            }
        o = off();
        res.converged = o <= tol * normA || !rotated;
    }
    res.residual = static_cast<double>(o);
    for (idx i = 0; i < n; ++i) w[i] = re(H[i + i * n]);
    if (sort)
        for (idx i = 0; i < n - 1; ++i) {
            idx k = i;
            for (idx j = i + 1; j < n; ++j)
                if (w[j] < w[k]) k = j;
            if (k != i) {
                std::swap(w[i], w[k]);
                if (V)
                    for (idx r = 0; r < n; ++r) std::swap((*V)[r + i * n], (*V)[r + k * n]);
            }
        }
    return res;
}

// fill the columns of U (m x cols) not marked valid with unit vectors orthogonal to the rest
template <class T> void completeBasis(idx m, idx cols, T* u, idx ldu, std::vector<char>& valid) {
    using R = real_t<T>;
    idx cand = 0;
    std::vector<T> v(static_cast<size_t>(m));
    for (idx j = 0; j < cols; ++j) {
        if (valid[j]) continue;
        while (cand < m + cols) {
            std::fill(v.begin(), v.end(), T(0));
            v[cand % m] = T(1);
            ++cand;
            for (int pass = 0; pass < 2; ++pass)
                for (idx i = 0; i < cols; ++i) {
                    if (!valid[i]) continue;
                    T dot = 0;
                    for (idx r = 0; r < m; ++r) dot += cj(u[r + i * ldu]) * v[r];
                    for (idx r = 0; r < m; ++r) v[r] -= dot * u[r + i * ldu];
                }
            const R nv = nrm2(m, v.data());
            if (nv > R(0.5)) {
                for (idx r = 0; r < m; ++r) u[r + j * ldu] = v[r] / T(nv);
                valid[j] = 1;
                break;
            }
        }
    }
}

// one-sided Jacobi SVD of an m x n matrix (any shape): A = U diag(S) V^H with k = min(m, n)
// columns in U (m x k) and V (n x k), S descending (sort) or in Jacobi order
template <class T> JacobiResult jacobiSvd(idx m, idx n, const T* a, idx lda, real_t<T>* S, std::vector<T>* U, std::vector<T>* V,
                                          double tol, int maxSweeps, bool sort = true) {
    using R = real_t<T>;
    const bool tall = m >= n;
    const idx rows = tall ? m : n, cols = tall ? n : m;   // G (rows x cols), G = A or A^H
    std::vector<T> G(static_cast<size_t>(rows * cols));
    for (idx j = 0; j < cols; ++j)
        for (idx i = 0; i < rows; ++i) G[i + j * rows] = tall ? a[i + j * lda] : cj(a[j + i * lda]);
    std::vector<T> W(static_cast<size_t>(cols * cols), T(0));
    for (idx i = 0; i < cols; ++i) W[i + i * cols] = T(1);
    const R eps = std::numeric_limits<R>::epsilon();
    const R normA = froNorm(rows, cols, G.data(), rows);
    JacobiResult res;
    auto colDot = [&](idx p, idx q) {
        T s = 0;
        for (idx r = 0; r < rows; ++r) s += cj(G[r + p * rows]) * G[r + q * rows];
        return s;
    };
    auto offNorm = [&]() {   // ||E||_F with U^H A V = S + E: E_ij = g_i^H g_j / sigma_i
        R s = 0;
        for (idx i = 0; i < cols; ++i) {
            const R si = std::sqrt(re(colDot(i, i)));
            if (si == 0) continue;
            for (idx j = 0; j < cols; ++j)
                if (j != i) s += std::norm(std::complex<R>(re(colDot(i, j)), im(colDot(i, j)))) / (si * si);
        }
        return std::sqrt(s);
    };
    R o = cols > 1 ? offNorm() : R(0);
    res.converged = o <= tol * normA || cols <= 1;
    while (!res.converged && res.sweeps < maxSweeps) {
        ++res.sweeps;
        bool rotated = false;
        for (idx p = 0; p < cols - 1; ++p)
            for (idx q = p + 1; q < cols; ++q) {
                const R alpha = re(colDot(p, p)), beta = re(colDot(q, q));
                const T gamma = colDot(p, q);
                if (absv(gamma) <= eps * std::sqrt(alpha * beta) || absv(gamma) < std::numeric_limits<R>::min()) continue;
                rotated = true;
                const Rot<T> r = jacobiRot<T>(alpha, gamma, beta);
                for (idx k = 0; k < rows; ++k) {
                    const T xp = G[k + p * rows], xq = G[k + q * rows];
                    G[k + p * rows] = T(r.c) * xp - T(r.s) * r.delta * xq;
                    G[k + q * rows] = T(r.s) * xp + T(r.c) * r.delta * xq;
                }
                for (idx k = 0; k < cols; ++k) {
                    const T xp = W[k + p * cols], xq = W[k + q * cols];
                    W[k + p * cols] = T(r.c) * xp - T(r.s) * r.delta * xq;
                    W[k + q * cols] = T(r.s) * xp + T(r.c) * r.delta * xq;
                }
            }
        o = offNorm();
        res.converged = o <= tol * normA || !rotated;
    }
    res.residual = static_cast<double>(o);
    // singular values, left vectors G / sigma, ordered
    std::vector<R> sv(static_cast<size_t>(cols));
    for (idx j = 0; j < cols; ++j) sv[j] = nrm2(rows, &G[j * rows]);
    std::vector<idx> ord(static_cast<size_t>(cols));
    std::iota(ord.begin(), ord.end(), idx(0));
    if (sort) std::stable_sort(ord.begin(), ord.end(), [&](idx x, idx y) { return sv[x] > sv[y]; });
    std::vector<T> Ul(static_cast<size_t>(rows * cols)), Vr(static_cast<size_t>(cols * cols));
    std::vector<char> valid(static_cast<size_t>(cols), 0);
    const R small = (sv.empty() ? R(0) : *std::max_element(sv.begin(), sv.end())) * eps * R(rows);
    for (idx jj = 0; jj < cols; ++jj) {
        const idx j = ord[jj];
        S[jj] = sv[j];
        for (idx r = 0; r < cols; ++r) Vr[r + jj * cols] = W[r + j * cols];
        if (sv[j] > small && sv[j] > 0) {
            for (idx r = 0; r < rows; ++r) Ul[r + jj * rows] = G[r + j * rows] / T(sv[j]);
            valid[jj] = 1;
        }
    }
    completeBasis(rows, cols, Ul.data(), rows, valid);
    // A = G-side: tall: U = Ul, V = Vr; wide (A^H = Ul S Vr^H): U = Vr, V = Ul
    if (U) *U = tall ? Ul : Vr;
    if (V) *V = tall ? Vr : Ul;
    return res;
}
// extend an m x k matrix with orthonormal columns to an m x m unitary matrix
template <class T> std::vector<T> extendUnitary(idx m, idx k, const std::vector<T>& Q) {
    std::vector<T> F(static_cast<size_t>(m * m), T(0));
    std::vector<char> valid(static_cast<size_t>(m), 0);
    for (idx j = 0; j < k; ++j) {
        for (idx r = 0; r < m; ++r) F[r + j * m] = Q[r + j * m];
        valid[j] = 1;
    }
    completeBasis(m, m, F.data(), m, valid);
    return F;
}

// gesvd (jobu / jobvt: 'A' all, 'S' min(m, n), 'O' overwrite A, 'N' none); VT = V^H
template <class T> idx gesvd(char jobu, char jobvt, idx m, idx n, T* a, idx lda, real_t<T>* S, T* u, idx ldu, T* vt, idx ldvt) {
    const idx k = std::min(m, n);
    std::vector<T> U, V;
    jacobiSvd(m, n, a, lda, S, &U, &V, 0.0, 100);
    if (jobu == 'A') {
        const std::vector<T> F = extendUnitary(m, k, U);
        for (idx j = 0; j < m; ++j)
            for (idx r = 0; r < m; ++r) u[r + j * ldu] = F[r + j * m];
    } else if (jobu == 'S') {
        for (idx j = 0; j < k; ++j)
            for (idx r = 0; r < m; ++r) u[r + j * ldu] = U[r + j * m];
    }
    if (jobvt == 'A' || jobvt == 'S') {
        const std::vector<T> F = jobvt == 'A' ? extendUnitary(n, k, V) : V;
        const idx rowsVT = jobvt == 'A' ? n : k;
        for (idx j = 0; j < n; ++j)
            for (idx r = 0; r < rowsVT; ++r) vt[r + j * ldvt] = cj(F[j + r * n]);
    }
    if (jobu == 'O') {
        for (idx j = 0; j < k; ++j)
            for (idx r = 0; r < m; ++r) a[r + j * lda] = U[r + j * m];
    } else if (jobvt == 'O') {
        for (idx j = 0; j < n; ++j)
            for (idx r = 0; r < k; ++r) a[r + j * lda] = cj(V[j + r * n]);
    }
    return 0;
}

// ── randomized SVD (gesvdr): range finder with power iterations ────────────────
struct Rng {
    uint64_t s = 0x9E3779B97F4A7C15ull;
    double uniform() {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        return (static_cast<double>(s >> 11) + 0.5) / 9007199254740992.0;
    }
    double normal() { return std::sqrt(-2 * std::log(uniform())) * std::cos(6.283185307179586 * uniform()); }
};
// Q (rows x c) with orthonormal columns spanning Y's columns (QR of Y)
template <class T> void orthonormalize(idx rows, idx c, std::vector<T>& Y) {
    std::vector<T> tau(static_cast<size_t>(std::max<idx>(c, 1)));
    geqrf(rows, c, Y.data(), rows, tau.data());
    orgqr(rows, c, c, Y.data(), rows, tau.data());
}
template <class T> void gesvdr(bool wantU, bool wantV, idx m, idx n, idx k, idx p, idx niters, const T* a, idx lda,
                               real_t<T>* S, T* u, idx ldu, T* v, idx ldv) {
    const idx l = std::min(k + p, std::min(m, n));
    Rng rng;
    std::vector<T> Om(static_cast<size_t>(n * l));
    for (auto& x : Om) {
        if constexpr (IsCx<T>::value) x = T(rng.normal(), rng.normal());
        else x = T(rng.normal());
    }
    auto mulA = [&](const std::vector<T>& X, idx cols) {   // A X (m x cols)
        std::vector<T> Y(static_cast<size_t>(m * cols), T(0));
        for (idx c = 0; c < cols; ++c)
            for (idx j = 0; j < n; ++j) {
                const T x = X[j + c * n];
                for (idx i = 0; i < m; ++i) Y[i + c * m] += a[i + j * lda] * x;
            }
        return Y;
    };
    auto mulAH = [&](const std::vector<T>& X, idx cols) {   // A^H X (n x cols)
        std::vector<T> Y(static_cast<size_t>(n * cols), T(0));
        for (idx c = 0; c < cols; ++c)
            for (idx j = 0; j < n; ++j) {
                T s = 0;
                for (idx i = 0; i < m; ++i) s += cj(a[i + j * lda]) * X[i + c * m];
                Y[j + c * n] = s;
            }
        return Y;
    };
    std::vector<T> Y = mulA(Om, l);
    orthonormalize(m, l, Y);
    for (idx it = 0; it < niters; ++it) {
        std::vector<T> Z = mulAH(Y, l);
        orthonormalize(n, l, Z);
        Y = mulA(Z, l);
        orthonormalize(m, l, Y);
    }
    // B = Q^H A (l x n) = (A^H Q)^H
    const std::vector<T> AhQ = mulAH(Y, l);
    std::vector<T> B(static_cast<size_t>(l * n));
    for (idx j = 0; j < n; ++j)
        for (idx i = 0; i < l; ++i) B[i + j * l] = cj(AhQ[j + i * n]);
    std::vector<T> Ub, Vb;
    std::vector<real_t<T>> sb(static_cast<size_t>(std::min(l, n)));
    jacobiSvd(l, n, B.data(), l, sb.data(), &Ub, &Vb, 0.0, 100);
    for (idx i = 0; i < k; ++i) S[i] = sb[i];
    if (wantU)
        for (idx c = 0; c < k; ++c)
            for (idx i = 0; i < m; ++i) {
                T s = 0;
                for (idx r = 0; r < l; ++r) s += Y[i + r * m] * Ub[r + c * l];
                u[i + c * ldu] = s;
            }
    if (wantV)
        for (idx c = 0; c < k; ++c)
            for (idx j = 0; j < n; ++j) v[j + c * ldv] = Vb[j + c * n];
}

// ── nonsymmetric eigenproblem (geev), in complex arithmetic ─────────────────────
template <class C> struct Geev {
    std::vector<C> w;          // eigenvalues
    std::vector<C> vr, vl;     // n x n, columns
    idx info = 0;
};
template <class C> inline void zgivens(C f, C g, real_t<C>& c, C& s, C& r) {
    using R = real_t<C>;
    if (g == C(0)) { c = 1; s = 0; r = f; return; }
    if (f == C(0)) { c = 0; s = std::conj(g) / std::abs(g); r = C(std::abs(g)); return; }
    const R af = std::abs(f), ag = std::abs(g), nrm = std::hypot(af, ag);
    c = af / nrm;
    const C ph = f / af;
    s = ph * std::conj(g) / nrm;
    r = ph * nrm;
}
template <class C> void normalizeVec(idx n, C* x) {
    using R = real_t<C>;
    R nr = 0;
    idx big = 0;
    R bigv = -1;
    for (idx i = 0; i < n; ++i) {
        nr += std::norm(x[i]);
        if (std::abs(x[i]) > bigv) { bigv = std::abs(x[i]); big = i; }
    }
    nr = std::sqrt(nr);
    if (nr == 0) return;
    const C rot = std::conj(x[big]) / std::abs(x[big]);   // the largest component real
    for (idx i = 0; i < n; ++i) x[i] = x[i] * rot / nr;
    x[big] = C(x[big].real(), 0);
}
template <class C> Geev<C> geevComplex(idx n, const C* a, idx lda, bool wantL, bool wantR) {
    using R = real_t<C>;
    Geev<C> out;
    out.w.assign(static_cast<size_t>(n), C(0));
    std::vector<C> H(static_cast<size_t>(n * n)), Z(static_cast<size_t>(n * n), C(0));
    for (idx j = 0; j < n; ++j)
        for (idx i = 0; i < n; ++i) H[i + j * n] = a[i + j * lda];
    for (idx i = 0; i < n; ++i) Z[i + i * n] = C(1);
    auto h = [&](idx i, idx j) -> C& { return H[i + j * n]; };
    // Hessenberg: A = Q Hs Q^H, Z = Q
    for (idx k = 0; k + 2 < n; ++k) {
        C alpha = h(k + 1, k);
        const C tau = larfg(n - k - 1, alpha, &h(std::min(k + 2, n - 1), k), 1);
        h(k + 1, k) = C(1);
        std::vector<C> v(static_cast<size_t>(n - k - 1));
        for (idx i = 0; i < n - k - 1; ++i) v[i] = h(k + 1 + i, k);
        larf(false, n, n - k - 1, v.data(), 1, tau, &h(0, k + 1), n);
        larf(true, n - k - 1, n - k - 1, v.data(), 1, std::conj(tau), &h(k + 1, k + 1), n);
        larf(false, n, n - k - 1, v.data(), 1, tau, &Z[(k + 1) * n], n);
        h(k + 1, k) = alpha;
        for (idx i = k + 2; i < n; ++i) h(i, k) = C(0);
    }
    const R eps = std::numeric_limits<R>::epsilon(), smlnum = std::numeric_limits<R>::min() * R(n) / eps;
    idx ihi = n - 1, its = 0;
    const idx itmax = 30 * std::max<idx>(10, n);
    while (ihi >= 0) {
        idx l = 0;
        for (idx k = ihi; k >= 1; --k) {
            const R tst = abs1(h(k - 1, k - 1)) + abs1(h(k, k));
            if (abs1(h(k, k - 1)) <= eps * tst || abs1(h(k, k - 1)) <= smlnum) {
                h(k, k - 1) = C(0);
                l = k;
                break;
            }
        }
        if (l == ihi) {   // deflated
            out.w[ihi] = h(ihi, ihi);
            --ihi;
            its = 0;
            continue;
        }
        if (its > itmax) { out.info = ihi + 1; break; }
        C s;
        if (its == 10) s = C(R(0.75) * std::fabs(h(l + 1, l).real())) + h(l, l);
        else if (its == 20) s = C(R(0.75) * std::fabs(h(ihi, ihi - 1).real())) + h(ihi, ihi);
        else {   // the eigenvalue of the trailing 2 x 2 closest to its last diagonal entry
            const C aa = h(ihi - 1, ihi - 1), bb = h(ihi - 1, ihi), cc = h(ihi, ihi - 1), dd = h(ihi, ihi);
            const C tr = (aa + dd) / C(2), det = aa * dd - bb * cc;
            const C disc = std::sqrt(tr * tr - det);
            const C e1 = tr + disc, e2 = tr - disc;
            s = std::abs(e1 - dd) < std::abs(e2 - dd) ? e1 : e2;
        }
        ++its;
        C x = h(l, l) - s, y = h(l + 1, l);
        for (idx k = l; k < ihi; ++k) {
            if (k > l) { x = h(k, k - 1); y = h(k + 1, k - 1); }
            R c;
            C sn, r;
            zgivens(x, y, c, sn, r);
            for (idx j = (k > l ? k - 1 : l); j < n; ++j) {   // rows k, k+1
                const C t1 = h(k, j), t2 = h(k + 1, j);
                h(k, j) = C(c) * t1 + sn * t2;
                h(k + 1, j) = -std::conj(sn) * t1 + C(c) * t2;
            }
            const idx rmax = std::min(k + 2, ihi);
            for (idx i = 0; i <= rmax; ++i) {   // columns k, k+1
                const C t1 = h(i, k), t2 = h(i, k + 1);
                h(i, k) = C(c) * t1 + std::conj(sn) * t2;
                h(i, k + 1) = -sn * t1 + C(c) * t2;
            }
            for (idx i = 0; i < n; ++i) {
                const C t1 = Z[i + k * n], t2 = Z[i + (k + 1) * n];
                Z[i + k * n] = C(c) * t1 + std::conj(sn) * t2;
                Z[i + (k + 1) * n] = -sn * t1 + C(c) * t2;
            }
            if (k > l) h(k + 1, k - 1) = C(0);
        }
    }
    if (out.info) return out;
    R tnorm = 0;
    for (idx j = 0; j < n; ++j)
        for (idx i = 0; i <= j; ++i) tnorm = std::max(tnorm, std::abs(h(i, j)));
    const R smin = std::max(eps * tnorm, smlnum);
    auto denom = [&](C d) { return std::abs(d) < smin ? C(smin) : d; };
    if (wantR) {
        out.vr.assign(static_cast<size_t>(n * n), C(0));
        std::vector<C> x(static_cast<size_t>(n));
        for (idx k = 0; k < n; ++k) {
            std::fill(x.begin(), x.end(), C(0));
            x[k] = C(1);
            for (idx i = k - 1; i >= 0; --i) {
                C s = 0;
                for (idx j = i + 1; j <= k; ++j) s += h(i, j) * x[j];
                x[i] = -s / denom(h(i, i) - out.w[k]);
            }
            C* v = &out.vr[k * n];
            for (idx i = 0; i < n; ++i) {
                C s = 0;
                for (idx j = 0; j <= k; ++j) s += Z[i + j * n] * x[j];
                v[i] = s;
            }
            normalizeVec(n, v);
        }
    }
    if (wantL) {
        out.vl.assign(static_cast<size_t>(n * n), C(0));
        std::vector<C> y(static_cast<size_t>(n));
        for (idx k = 0; k < n; ++k) {
            std::fill(y.begin(), y.end(), C(0));
            y[k] = C(1);
            for (idx i = k + 1; i < n; ++i) {
                C s = 0;
                for (idx j = k; j < i; ++j) s += std::conj(h(j, i)) * y[j];
                y[i] = -s / denom(std::conj(h(i, i)) - std::conj(out.w[k]));
            }
            C* v = &out.vl[k * n];
            for (idx i = 0; i < n; ++i) {
                C s = 0;
                for (idx j = k; j < n; ++j) s += Z[i + j * n] * y[j];
                v[i] = s;
            }
            normalizeVec(n, v);
        }
    }
    return out;
}
// a real matrix: eigenvalues real or in conjugate pairs (positive imaginary part first), the
// vectors of a pair as (Re v, Im v) columns
template <class R> struct GeevReal {
    std::vector<R> wr, wi;
    std::vector<R> vr, vl;
    idx info = 0;
};
template <class R> GeevReal<R> geevReal(idx n, const R* a, idx lda, bool wantL, bool wantR) {
    using C = std::complex<R>;
    std::vector<C> Ac(static_cast<size_t>(n * n));
    R anorm = 0;
    for (idx j = 0; j < n; ++j)
        for (idx i = 0; i < n; ++i) {
            Ac[i + j * n] = C(a[i + j * lda]);
            anorm += a[i + j * lda] * a[i + j * lda];
        }
    anorm = std::sqrt(anorm);
    const Geev<C> g = geevComplex(n, Ac.data(), n, wantL, wantR);
    GeevReal<R> out;
    out.info = g.info;
    out.wr.assign(static_cast<size_t>(n), 0);
    out.wi.assign(static_cast<size_t>(n), 0);
    if (wantR) out.vr.assign(static_cast<size_t>(n * n), 0);
    if (wantL) out.vl.assign(static_cast<size_t>(n * n), 0);
    if (g.info) return out;
    const R tol = std::numeric_limits<R>::epsilon() * R(std::max<idx>(n, 1)) * std::max(anorm, R(1)) * 16;
    std::vector<char> used(static_cast<size_t>(n), 0);
    idx o = 0;
    auto putReal = [&](idx k) {
        out.wr[o] = g.w[k].real();
        out.wi[o] = 0;
        for (int side = 0; side < 2; ++side) {
            const std::vector<C>& src = side ? g.vl : g.vr;
            std::vector<R>& dst = side ? out.vl : out.vr;
            if (src.empty()) continue;
            std::vector<C> v(src.begin() + k * n, src.begin() + (k + 1) * n);
            normalizeVec(n, v.data());
            R nr = 0;
            for (idx i = 0; i < n; ++i) nr += v[i].real() * v[i].real();
            nr = std::sqrt(nr);
            for (idx i = 0; i < n; ++i) dst[i + o * n] = nr > 0 ? v[i].real() / nr : 0;
        }
        ++o;
    };
    for (idx k = 0; k < n; ++k) {
        if (used[k]) continue;
        used[k] = 1;
        if (std::fabs(g.w[k].imag()) <= tol) { putReal(k); continue; }
        idx best = -1;
        R bd = 0;
        for (idx j = 0; j < n; ++j) {
            if (used[j]) continue;
            const R dist = std::abs(g.w[j] - std::conj(g.w[k]));
            if (best < 0 || dist < bd) { best = j; bd = dist; }
        }
        if (best < 0 || bd > std::max(tol, std::fabs(g.w[k].imag()) * R(1e-3))) { putReal(k); continue; }
        used[best] = 1;
        const idx pos = g.w[k].imag() > 0 ? k : best;   // the eigenvalue with positive imaginary part
        const R wre = (g.w[k].real() + g.w[best].real()) / 2;
        const R wim = (std::fabs(g.w[k].imag()) + std::fabs(g.w[best].imag())) / 2;
        out.wr[o] = wre; out.wi[o] = wim;
        out.wr[o + 1] = wre; out.wi[o + 1] = -wim;
        for (int side = 0; side < 2; ++side) {
            const std::vector<C>& src = side ? g.vl : g.vr;
            std::vector<R>& dst = side ? out.vl : out.vr;
            if (src.empty()) continue;
            for (idx i = 0; i < n; ++i) {
                dst[i + o * n] = src[i + pos * n].real();
                dst[i + (o + 1) * n] = src[i + pos * n].imag();
            }
        }
        o += 2;
    }
    return out;
}

}   // namespace vgre_la
