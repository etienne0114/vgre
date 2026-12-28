// Sparse direct methods for cuSolverSP, from scratch, over float / double / complex<float> /
// complex<double>, on 0-based CSR input:
//   Lu    left-looking LU with threshold partial pivoting (Gilbert and Peierls): column k of L
//         and U from one sparse triangular solve whose pattern is a depth-first search over L's
//         graph, so the work follows the flops
//   Chol  up-looking Cholesky A = G G^H (row k of G from a triangular solve over the
//         elimination tree's reach), from the lower triangle of A
//   Qr    row-merging Givens QR (George and Heath): each row of A is rotated into R; the
//         rotations are recorded so Q^H b can be applied again for a new right-hand side
//   lsqr  rank-revealing Householder QR for least squares: a column whose remaining part has
//         norm <= tol is moved to the end (P = I for a full-rank A), and a rank-deficient
//         problem gets the minimum-norm solution
#pragma once

#include "la_dense.h"
#include "sp_order.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <numeric>
#include <utility>
#include <vector>

namespace vgre_sp {

using vgre_la::absv;
using vgre_la::cj;
using vgre_la::real_t;

// a matrix as 0-based CSR
template <class T> struct Csr {
    int m = 0, n = 0;
    std::vector<int> rp, ci;
    std::vector<T> v;
};

// B = A(p, p) for a square A (p[new] = old); rows keep their column order sorted
template <class T> Csr<T> permuteSym(const Csr<T>& A, const std::vector<int>& p) {
    const int n = A.m;
    std::vector<int> inv(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) inv[static_cast<size_t>(p[static_cast<size_t>(i)])] = i;
    Csr<T> B;
    B.m = B.n = n;
    B.rp.assign(static_cast<size_t>(n) + 1, 0);
    for (int i = 0; i < n; ++i) {
        const int r = p[static_cast<size_t>(i)];
        B.rp[static_cast<size_t>(i) + 1] = B.rp[static_cast<size_t>(i)] + (A.rp[static_cast<size_t>(r) + 1] - A.rp[static_cast<size_t>(r)]);
    }
    B.ci.resize(A.ci.size());
    B.v.resize(A.v.size());
    std::vector<std::pair<int, T>> row;
    for (int i = 0; i < n; ++i) {
        const int r = p[static_cast<size_t>(i)];
        row.clear();
        for (int q = A.rp[static_cast<size_t>(r)]; q < A.rp[static_cast<size_t>(r) + 1]; ++q)
            row.push_back({inv[static_cast<size_t>(A.ci[static_cast<size_t>(q)])], A.v.empty() ? T(0) : A.v[static_cast<size_t>(q)]});
        std::stable_sort(row.begin(), row.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        int d = B.rp[static_cast<size_t>(i)];
        for (auto& e : row) {
            B.ci[static_cast<size_t>(d)] = e.first;
            if (!B.v.empty()) B.v[static_cast<size_t>(d)] = e.second;
            ++d;
        }
    }
    return B;
}

// compressed columns of a CSR matrix (duplicates summed)
template <class T> struct Csc {
    int m = 0, n = 0;
    std::vector<int> cp, ri;
    std::vector<T> v;
};
template <class T> Csc<T> toCsc(const Csr<T>& A) {
    Csc<T> C;
    C.m = A.m;
    C.n = A.n;
    C.cp.assign(static_cast<size_t>(A.n) + 1, 0);
    for (int c : A.ci) ++C.cp[static_cast<size_t>(c) + 1];
    for (int j = 0; j < A.n; ++j) C.cp[static_cast<size_t>(j) + 1] += C.cp[static_cast<size_t>(j)];
    C.ri.resize(A.ci.size());
    C.v.resize(A.ci.size());
    std::vector<int> next(C.cp.begin(), C.cp.end() - 1);
    for (int r = 0; r < A.m; ++r)
        for (int q = A.rp[static_cast<size_t>(r)]; q < A.rp[static_cast<size_t>(r) + 1]; ++q) {
            const int d = next[static_cast<size_t>(A.ci[static_cast<size_t>(q)])]++;
            C.ri[static_cast<size_t>(d)] = r;
            C.v[static_cast<size_t>(d)] = A.v[static_cast<size_t>(q)];
        }
    return C;
}

// ── LU ──────────────────────────────────────────────────────────────────────
// P A Q^T = L U for the A given to factor (Q applied by the caller as a symmetric permutation):
// L unit lower (stored without its unit diagonal), U upper with its diagonal last in each column;
// pinv[row of A] = pivot step. Rows are in A's numbering in L until the end, then renumbered.
template <class T> struct Lu {
    int n = 0;
    std::vector<int> Lp, Li, Up, Ui, pinv;
    std::vector<T> Lx, Ux;
    int zeroPivot = -1;   // first step whose pivot was exactly 0

    // threshold in [0, 1]: the diagonal entry is the pivot when |a_kk| >= threshold * max |a_ik|
    void factor(const Csc<T>& A, real_t<T> threshold) {
        n = A.n;
        pinv.assign(static_cast<size_t>(n), -1);
        Lp.assign(1, 0);
        Up.assign(1, 0);
        Li.clear();
        Lx.clear();
        Ui.clear();
        Ux.clear();
        zeroPivot = -1;
        std::vector<T> x(static_cast<size_t>(n), T(0));
        std::vector<int> xi, stack, pstack(static_cast<size_t>(n)), mark(static_cast<size_t>(n), -1);
        for (int k = 0; k < n; ++k) {
            // reach: the rows of x = L \ A(:, k) that can be nonzero, in topological order
            xi.clear();
            for (int p = A.cp[static_cast<size_t>(k)]; p < A.cp[static_cast<size_t>(k) + 1]; ++p) {
                const int r0 = A.ri[static_cast<size_t>(p)];
                if (mark[static_cast<size_t>(r0)] == k) continue;
                stack.assign(1, r0);
                mark[static_cast<size_t>(r0)] = k;
                pstack[static_cast<size_t>(r0)] = -1;
                std::vector<int> post;
                while (!stack.empty()) {
                    const int r = stack.back();
                    const int col = pinv[static_cast<size_t>(r)];   // r pivotal: its column of L is the graph edge set
                    if (pstack[static_cast<size_t>(r)] < 0) pstack[static_cast<size_t>(r)] = col >= 0 ? Lp[static_cast<size_t>(col)] : 0;
                    bool pushed = false;
                    if (col >= 0)
                        for (int& q = pstack[static_cast<size_t>(r)]; q < Lp[static_cast<size_t>(col) + 1]; ++q) {
                            const int s = Li[static_cast<size_t>(q)];
                            if (mark[static_cast<size_t>(s)] == k) continue;
                            mark[static_cast<size_t>(s)] = k;
                            pstack[static_cast<size_t>(s)] = -1;
                            stack.push_back(s);
                            ++q;
                            pushed = true;
                            break;
                        }
                    if (!pushed) {
                        stack.pop_back();
                        xi.push_back(r);
                    }
                }
            }
            std::reverse(xi.begin(), xi.end());   // reverse post-order = topological
            for (int r : xi) x[static_cast<size_t>(r)] = T(0);
            for (int p = A.cp[static_cast<size_t>(k)]; p < A.cp[static_cast<size_t>(k) + 1]; ++p)
                x[static_cast<size_t>(A.ri[static_cast<size_t>(p)])] += A.v[static_cast<size_t>(p)];
            for (int r : xi) {
                const int col = pinv[static_cast<size_t>(r)];
                if (col < 0) continue;
                const T xr = x[static_cast<size_t>(r)];
                if (xr == T(0)) continue;
                for (int q = Lp[static_cast<size_t>(col)]; q < Lp[static_cast<size_t>(col) + 1]; ++q)
                    x[static_cast<size_t>(Li[static_cast<size_t>(q)])] -= Lx[static_cast<size_t>(q)] * xr;
            }
            // U(:, k): the pivotal rows; the pivot among the rest
            int ipiv = -1;
            real_t<T> best = -1;
            for (int r : xi) {
                if (pinv[static_cast<size_t>(r)] >= 0) {
                    Ui.push_back(pinv[static_cast<size_t>(r)]);
                    Ux.push_back(x[static_cast<size_t>(r)]);
                } else if (absv(x[static_cast<size_t>(r)]) > best) {
                    best = absv(x[static_cast<size_t>(r)]);
                    ipiv = r;
                }
            }
            if (ipiv < 0) {   // structurally singular: no candidate row; take any non-pivotal row
                for (int r = 0; r < n && ipiv < 0; ++r)
                    if (pinv[static_cast<size_t>(r)] < 0) ipiv = r;
                x[static_cast<size_t>(ipiv)] = T(0);
                best = 0;
            }
            if (k < n && pinv[static_cast<size_t>(k)] < 0 && mark[static_cast<size_t>(k)] == k &&
                absv(x[static_cast<size_t>(k)]) >= threshold * best && best > 0)
                ipiv = k;   // the diagonal is good enough
            const T piv = x[static_cast<size_t>(ipiv)];
            if (piv == T(0) && zeroPivot < 0) zeroPivot = k;
            Ui.push_back(k);
            Ux.push_back(piv);
            Up.push_back(static_cast<int>(Ui.size()));
            pinv[static_cast<size_t>(ipiv)] = k;
            for (int r : xi)
                if (pinv[static_cast<size_t>(r)] < 0) {
                    Li.push_back(r);
                    Lx.push_back(piv == T(0) ? T(0) : x[static_cast<size_t>(r)] / piv);
                }
            Lp.push_back(static_cast<int>(Li.size()));
            for (int r : xi) x[static_cast<size_t>(r)] = T(0);
        }
        for (int& r : Li) r = pinv[static_cast<size_t>(r)];   // L's rows in pivot order
    }
    T udiag(int k) const { return Ux[static_cast<size_t>(Up[static_cast<size_t>(k) + 1] - 1)]; }
    // first k with |U(k,k)| <= tol, or -1
    int singular(real_t<T> tol) const {
        for (int k = 0; k < n; ++k)
            if (absv(udiag(k)) <= tol) return k;
        return -1;
    }
    // x = A^{-1} b for the factored A (P A = L U)
    void solve(const T* b, T* x) const {
        std::vector<T> y(static_cast<size_t>(n));
        for (int r = 0; r < n; ++r) y[static_cast<size_t>(pinv[static_cast<size_t>(r)])] = b[r];
        for (int j = 0; j < n; ++j)
            for (int q = Lp[static_cast<size_t>(j)]; q < Lp[static_cast<size_t>(j) + 1]; ++q)
                y[static_cast<size_t>(Li[static_cast<size_t>(q)])] -= Lx[static_cast<size_t>(q)] * y[static_cast<size_t>(j)];
        for (int j = n - 1; j >= 0; --j) {
            const int last = Up[static_cast<size_t>(j) + 1] - 1;
            y[static_cast<size_t>(j)] /= Ux[static_cast<size_t>(last)];
            for (int q = Up[static_cast<size_t>(j)]; q < last; ++q)
                y[static_cast<size_t>(Ui[static_cast<size_t>(q)])] -= Ux[static_cast<size_t>(q)] * y[static_cast<size_t>(j)];
        }
        for (int i = 0; i < n; ++i) x[i] = y[static_cast<size_t>(i)];
    }
    // det(A) = sign(P) * prod U(k,k): the product in log-magnitude and phase
    void logDet(double& logAbs, double& phase) const {
        logAbs = 0;
        phase = 0;
        for (int k = 0; k < n; ++k) {
            const std::complex<double> d(static_cast<double>(vgre_la::re(udiag(k))), static_cast<double>(vgre_la::im(udiag(k))));
            logAbs += std::log(std::abs(d));
            phase += std::arg(d);
        }
        std::vector<char> seen(static_cast<size_t>(n), 0);   // parity of pinv
        int swaps = 0;
        for (int i = 0; i < n; ++i) {
            if (seen[static_cast<size_t>(i)]) continue;
            int len = 0;
            for (int j = i; !seen[static_cast<size_t>(j)]; j = pinv[static_cast<size_t>(j)]) {
                seen[static_cast<size_t>(j)] = 1;
                ++len;
            }
            swaps += len - 1;
        }
        if (swaps & 1) phase += 3.14159265358979323846;
    }
};

// ── Cholesky ────────────────────────────────────────────────────────────────
// G G^H for the Hermitian matrix whose lower triangle is the lower part of A (the strict
// upper part is ignored). G is stored by columns with the diagonal first.
template <class T> struct Chol {
    int n = 0;
    std::vector<std::vector<std::pair<int, T>>> G;   // columns
    int notPD = -1;                                   // first k where A(0:k, 0:k) is not positive definite

    void factor(const Csr<T>& A) {
        n = A.m;
        G.assign(static_cast<size_t>(n), {});
        notPD = -1;
        // the elimination tree of the pattern of the lower part
        std::vector<int> parent(static_cast<size_t>(n), -1), anc(static_cast<size_t>(n), -1);
        for (int k = 0; k < n; ++k)
            for (int q = A.rp[static_cast<size_t>(k)]; q < A.rp[static_cast<size_t>(k) + 1]; ++q) {
                int i = A.ci[static_cast<size_t>(q)];
                while (i >= 0 && i < k) {
                    const int next = anc[static_cast<size_t>(i)];
                    anc[static_cast<size_t>(i)] = k;
                    if (next < 0) { parent[static_cast<size_t>(i)] = k; break; }
                    i = next;
                }
            }
        std::vector<T> x(static_cast<size_t>(n), T(0));
        std::vector<int> flag(static_cast<size_t>(n), -1), reach, path;
        for (int k = 0; k < n; ++k) {
            // the pattern of G(k, :): the etree paths from the lower entries of row k
            reach.clear();
            flag[static_cast<size_t>(k)] = k;
            T d = T(0);
            for (int q = A.rp[static_cast<size_t>(k)]; q < A.rp[static_cast<size_t>(k) + 1]; ++q) {
                const int i = A.ci[static_cast<size_t>(q)];
                if (i > k) continue;
                if (i == k) { d += A.v[static_cast<size_t>(q)]; continue; }
                x[static_cast<size_t>(i)] += cj(A.v[static_cast<size_t>(q)]);   // A(i, k) = conj(A(k, i))
                path.clear();
                for (int j = i; flag[static_cast<size_t>(j)] != k; j = parent[static_cast<size_t>(j)]) {
                    path.push_back(j);
                    flag[static_cast<size_t>(j)] = k;
                }
                reach.insert(reach.end(), path.rbegin(), path.rend());   // ancestors after descendants, reversed below
            }
            // topological order: a column before the columns its updates reach (increasing index works
            // since every update goes from a column to a larger row)
            std::sort(reach.begin(), reach.end());
            real_t<T> dr = vgre_la::re(d);
            for (int i : reach) {
                const auto& Gi = G[static_cast<size_t>(i)];
                const T lki = x[static_cast<size_t>(i)] / Gi[0].second;
                x[static_cast<size_t>(i)] = T(0);
                for (size_t p = 1; p < Gi.size(); ++p) x[static_cast<size_t>(Gi[p].first)] -= Gi[p].second * lki;
                dr -= vgre_la::re(lki * cj(lki));
                G[static_cast<size_t>(i)].push_back({k, cj(lki)});
            }
            if (!(dr > 0)) {
                notPD = k;
                return;
            }
            G[static_cast<size_t>(k)].insert(G[static_cast<size_t>(k)].begin(), {k, T(std::sqrt(dr))});
        }
    }
    real_t<T> gdiag(int k) const { return vgre_la::re(G[static_cast<size_t>(k)][0].second); }
    int singular(real_t<T> tol) const {
        if (notPD >= 0) return notPD;
        for (int k = 0; k < n; ++k)
            if (gdiag(k) <= tol) return k;
        return -1;
    }
    void solve(const T* b, T* x) const {
        std::vector<T> y(b, b + n);
        for (int j = 0; j < n; ++j) {   // G y = b
            const auto& Gj = G[static_cast<size_t>(j)];
            y[static_cast<size_t>(j)] /= Gj[0].second;
            for (size_t p = 1; p < Gj.size(); ++p) y[static_cast<size_t>(Gj[p].first)] -= Gj[p].second * y[static_cast<size_t>(j)];
        }
        for (int j = n - 1; j >= 0; --j) {   // G^H x = y
            const auto& Gj = G[static_cast<size_t>(j)];
            T s = y[static_cast<size_t>(j)];
            for (size_t p = 1; p < Gj.size(); ++p) s -= cj(Gj[p].second) * y[static_cast<size_t>(Gj[p].first)];
            y[static_cast<size_t>(j)] = s / Gj[0].second;
        }
        for (int i = 0; i < n; ++i) x[i] = y[static_cast<size_t>(i)];
    }
};

// ── Givens QR ───────────────────────────────────────────────────────────────
template <class T> struct Qr {
    int m = 0, n = 0;
    std::vector<std::vector<std::pair<int, T>>> R;   // rows of R, sorted by column
    struct Rot {
        int row;   // the R row rotated against the incoming row
        real_t<T> c;
        T s;
    };
    std::vector<int> order;                 // the order the rows of A were merged in
    std::vector<std::vector<Rot>> rots;     // per merged row
    std::vector<int> landed;                // the R row it became, or -1 when it was annihilated

    // A is m x n (m >= n); shift: factor A - shift * I (the leading n x n part)
    void factor(const Csr<T>& A, T shift = T(0)) {
        m = A.m;
        n = A.n;
        R.assign(static_cast<size_t>(n), {});
        order.resize(static_cast<size_t>(m));
        std::iota(order.begin(), order.end(), 0);
        std::vector<int> lead(static_cast<size_t>(m), n);
        for (int r = 0; r < m; ++r) {
            for (int q = A.rp[static_cast<size_t>(r)]; q < A.rp[static_cast<size_t>(r) + 1]; ++q)
                lead[static_cast<size_t>(r)] = std::min(lead[static_cast<size_t>(r)], A.ci[static_cast<size_t>(q)]);
            if (shift != T(0) && r < n) lead[static_cast<size_t>(r)] = std::min(lead[static_cast<size_t>(r)], r);
        }
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return lead[static_cast<size_t>(a)] < lead[static_cast<size_t>(b)]; });
        rots.assign(static_cast<size_t>(m), {});
        landed.assign(static_cast<size_t>(m), -1);
        std::vector<std::pair<int, T>> row, merged, rest;
        for (size_t t = 0; t < order.size(); ++t) {
            const int r = order[t];
            row.clear();
            for (int q = A.rp[static_cast<size_t>(r)]; q < A.rp[static_cast<size_t>(r) + 1]; ++q) row.push_back({A.ci[static_cast<size_t>(q)], A.v[static_cast<size_t>(q)]});
            if (shift != T(0) && r < n) row.push_back({r, -shift});
            std::sort(row.begin(), row.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
            size_t w = 0;   // sum duplicates
            for (size_t i = 0; i < row.size(); ++i) {
                if (w > 0 && row[w - 1].first == row[i].first) row[w - 1].second += row[i].second;
                else row[w++] = row[i];
            }
            row.resize(w);
            for (;;) {
                while (!row.empty() && row.front().second == T(0)) row.erase(row.begin());
                if (row.empty()) break;
                const int c = row.front().first;
                auto& Rc = R[static_cast<size_t>(c)];
                if (Rc.empty()) {
                    Rc = row;
                    landed[t] = c;
                    break;
                }
                const T a = Rc.front().second, b = row.front().second;
                real_t<T> cs;
                T sn;
                if (a == T(0)) {
                    cs = 0;
                    sn = T(1);
                } else {
                    const real_t<T> aa = absv(a), rho = std::hypot(aa, absv(b));
                    cs = aa / rho;
                    sn = (a / aa) * cj(b) / rho;
                }
                rots[t].push_back({c, cs, sn});
                merged.clear();
                rest.clear();
                size_t i = 0, j = 0;
                while (i < Rc.size() || j < row.size()) {
                    int col;
                    T x = T(0), y = T(0);
                    if (j >= row.size() || (i < Rc.size() && Rc[i].first < row[j].first)) { col = Rc[i].first; x = Rc[i++].second; }
                    else if (i >= Rc.size() || row[j].first < Rc[i].first) { col = row[j].first; y = row[j++].second; }
                    else { col = Rc[i].first; x = Rc[i++].second; y = row[j++].second; }
                    merged.push_back({col, T(cs) * x + sn * y});
                    if (col != c) rest.push_back({col, -cj(sn) * x + T(cs) * y});
                }
                Rc.swap(merged);
                row.swap(rest);
            }
        }
    }
    T rdiag(int j) const {
        const auto& Rj = R[static_cast<size_t>(j)];
        return !Rj.empty() && Rj.front().first == j ? Rj.front().second : T(0);
    }
    int singular(real_t<T> tol) const {
        for (int j = 0; j < n; ++j)
            if (absv(rdiag(j)) <= tol) return j;
        return -1;
    }
    // c = (Q^H b)(0:n)
    void applyQh(const T* b, std::vector<T>& c) const {
        c.assign(static_cast<size_t>(n), T(0));
        for (size_t t = 0; t < order.size(); ++t) {
            T beta = b[order[t]];
            for (const Rot& g : rots[t]) {
                T& gam = c[static_cast<size_t>(g.row)];
                const T x = gam;
                gam = T(g.c) * x + g.s * beta;
                beta = -cj(g.s) * x + T(g.c) * beta;
            }
            if (landed[t] >= 0) c[static_cast<size_t>(landed[t])] = beta;   // else: part of the residual
        }
    }
    // x = R^{-1} c
    void backSolve(std::vector<T>& c, T* x) const {
        for (int j = n - 1; j >= 0; --j) {
            const auto& Rj = R[static_cast<size_t>(j)];
            T s = c[static_cast<size_t>(j)];
            for (size_t p = 1; p < Rj.size(); ++p) s -= Rj[p].second * x[Rj[p].first];
            x[j] = s / rdiag(j);
        }
    }
    void solve(const T* b, T* x) const {
        std::vector<T> c;
        applyQh(b, c);
        backSolve(c, x);
    }
    size_t nnzR() const {
        size_t s = 0;
        for (auto& r : R) s += r.size();
        return s;
    }
};

// ── rank-revealing least squares ────────────────────────────────────────────
// x = pinv(A) b with A P^T = Q R; p[i] = the column of A in position i; returns the rank
template <class T> int lsqr(const Csr<T>& A, const T* b, real_t<T> tol, T* x, int* p, real_t<T>* minNorm) {
    const int m = A.m, n = A.n;
    const Csc<T> C = toCsc(A);
    struct Refl {
        std::vector<std::pair<int, T>> v;   // rows >= k, v(k) = 1 stored
        T tau;
    };
    std::vector<Refl> H;
    std::vector<std::vector<std::pair<int, T>>> Rcol;   // the R part (rows < rank) of each column, in position order
    std::vector<int> accepted, deferred;
    std::vector<T> w(static_cast<size_t>(m));
    auto applyAll = [&](std::vector<T>& y) {
        for (const Refl& h : H) {
            T s = T(0);
            for (auto& e : h.v) s += cj(e.second) * y[static_cast<size_t>(e.first)];
            s *= cj(h.tau);
            if (s == T(0)) continue;
            for (auto& e : h.v) y[static_cast<size_t>(e.first)] -= e.second * s;
        }
    };
    for (int j = 0; j < n; ++j) {
        std::fill(w.begin(), w.end(), T(0));
        for (int q = C.cp[static_cast<size_t>(j)]; q < C.cp[static_cast<size_t>(j) + 1]; ++q) w[static_cast<size_t>(C.ri[static_cast<size_t>(q)])] += C.v[static_cast<size_t>(q)];
        applyAll(w);
        const int k = static_cast<int>(H.size());
        if (k >= m || vgre_la::nrm2(m - k, w.data() + k) <= tol) {   // dependent on the accepted columns: to the end
            deferred.push_back(j);
            continue;
        }
        T alpha = w[static_cast<size_t>(k)];   // the reflector annihilating w(k+1:m)
        Refl h;
        h.tau = vgre_la::larfg(m - k, alpha, w.data() + k + 1, 1);
        h.v.push_back({k, T(1)});
        for (int i = k + 1; i < m; ++i)
            if (w[static_cast<size_t>(i)] != T(0)) h.v.push_back({i, w[static_cast<size_t>(i)]});
        std::vector<std::pair<int, T>> rc;
        for (int i = 0; i < k; ++i)
            if (w[static_cast<size_t>(i)] != T(0)) rc.push_back({i, w[static_cast<size_t>(i)]});
        rc.push_back({k, alpha});   // the diagonal last
        H.push_back(std::move(h));
        Rcol.push_back(std::move(rc));
        accepted.push_back(j);
    }
    const int rank = static_cast<int>(accepted.size()), d = n - rank;
    // R12: the first `rank` entries of each deferred column after all the reflectors
    std::vector<std::vector<T>> R12;
    for (int j : deferred) {
        std::vector<T> y(static_cast<size_t>(m), T(0));
        for (int q = C.cp[static_cast<size_t>(j)]; q < C.cp[static_cast<size_t>(j) + 1]; ++q) y[static_cast<size_t>(C.ri[static_cast<size_t>(q)])] += C.v[static_cast<size_t>(q)];
        applyAll(y);
        R12.emplace_back(y.begin(), y.begin() + rank);
    }
    std::vector<T> c(b, b + m);   // Q^H b
    applyAll(c);
    if (minNorm) *minNorm = vgre_la::nrm2(m - rank, c.data() + rank);
    for (int i = 0; i < rank; ++i) p[i] = accepted[static_cast<size_t>(i)];
    for (int i = 0; i < d; ++i) p[rank + i] = deferred[static_cast<size_t>(i)];
    auto r11solve = [&](std::vector<T>& v) {   // v := R11^{-1} v, column-oriented back substitution
        for (int j = rank - 1; j >= 0; --j) {
            const auto& col = Rcol[static_cast<size_t>(j)];
            v[static_cast<size_t>(j)] /= col.back().second;
            for (size_t q = 0; q + 1 < col.size(); ++q) v[static_cast<size_t>(col[q].first)] -= col[q].second * v[static_cast<size_t>(j)];
        }
    };
    // y = [y1; y2] with R11 y1 + R12 y2 = c1 and ||y|| least: with Z = R11^{-1} R12 and
    // w = R11^{-1} c1, y2 = argmin ||[Z; I] y2 - [w; 0]|| (a dense d-column least-squares problem)
    // and y1 = w - Z y2
    std::vector<T> wv(c.begin(), c.begin() + rank), y(static_cast<size_t>(n), T(0));
    r11solve(wv);
    std::vector<std::vector<T>> Z(static_cast<size_t>(d));
    for (int jj = 0; jj < d; ++jj) {
        Z[static_cast<size_t>(jj)] = R12[static_cast<size_t>(jj)];
        r11solve(Z[static_cast<size_t>(jj)]);
    }
    if (d > 0) {
        const vgre_la::idx rows = rank + d;
        std::vector<T> M(static_cast<size_t>(rows * d), T(0)), rhs(static_cast<size_t>(rows), T(0)), tau(static_cast<size_t>(d));
        for (int jj = 0; jj < d; ++jj) {
            for (int i = 0; i < rank; ++i) M[static_cast<size_t>(i + jj * rows)] = Z[static_cast<size_t>(jj)][static_cast<size_t>(i)];
            M[static_cast<size_t>(rank + jj + jj * rows)] = T(1);
        }
        for (int i = 0; i < rank; ++i) rhs[static_cast<size_t>(i)] = wv[static_cast<size_t>(i)];
        vgre_la::geqrf(rows, d, M.data(), rows, tau.data());
        vgre_la::ormqr(true, true, rows, 1, d, M.data(), rows, tau.data(), rhs.data(), rows);
        for (int i = d - 1; i >= 0; --i) {
            T s = rhs[static_cast<size_t>(i)];
            for (int jj = i + 1; jj < d; ++jj) s -= M[static_cast<size_t>(i + jj * rows)] * rhs[static_cast<size_t>(jj)];
            rhs[static_cast<size_t>(i)] = s / M[static_cast<size_t>(i + i * rows)];
        }
        for (int jj = 0; jj < d; ++jj) y[static_cast<size_t>(rank + jj)] = rhs[static_cast<size_t>(jj)];
    }
    for (int i = 0; i < rank; ++i) {
        T s = wv[static_cast<size_t>(i)];
        for (int jj = 0; jj < d; ++jj) s -= Z[static_cast<size_t>(jj)][static_cast<size_t>(i)] * y[static_cast<size_t>(rank + jj)];
        y[static_cast<size_t>(i)] = s;
    }
    for (int i = 0; i < n; ++i) x[p[i]] = y[static_cast<size_t>(i)];   // x = P^T y
    return rank;
}

// ── maximum transversal (MC21) ──────────────────────────────────────────────
// p with A(p, :) having the most nonzero diagonal entries; returns their number
template <class T> int zeroFreeDiagonal(const Csr<T>& A, int* p) {
    const int n = A.m;
    const Csc<T> C = toCsc(A);
    std::vector<int> rowOf(static_cast<size_t>(n), -1), colOf(static_cast<size_t>(n), -1), visited(static_cast<size_t>(n), -1);
    auto nz = [&](int q) { return C.v[static_cast<size_t>(q)] != T(0); };
    int matched = 0;
    std::vector<int> cols, rows, it;   // the DFS path: rows[i] leads from cols[i] to cols[i + 1]
    for (int j = 0; j < n; ++j) {      // an augmenting path from column j
        cols.assign(1, j);
        it.assign(1, C.cp[static_cast<size_t>(j)]);
        rows.clear();
        bool found = false;
        while (!cols.empty()) {
            const int col = cols.back();
            for (int t = C.cp[static_cast<size_t>(col)]; t < C.cp[static_cast<size_t>(col) + 1] && !found; ++t) {   // cheap assignment
                const int r = C.ri[static_cast<size_t>(t)];
                if (nz(t) && colOf[static_cast<size_t>(r)] < 0) {
                    rows.push_back(r);
                    found = true;
                }
            }
            if (found) break;
            int next = -1;
            for (int& q = it.back(); q < C.cp[static_cast<size_t>(col) + 1]; ++q) {
                const int r = C.ri[static_cast<size_t>(q)];
                if (!nz(q) || visited[static_cast<size_t>(r)] == j) continue;
                visited[static_cast<size_t>(r)] = j;
                next = r;
                ++q;
                break;
            }
            if (next >= 0) {   // through matched row `next` to its column
                const int nc = colOf[static_cast<size_t>(next)];
                rows.push_back(next);
                cols.push_back(nc);
                it.push_back(C.cp[static_cast<size_t>(nc)]);
            } else {           // dead end: back up one column and the row that led to it
                cols.pop_back();
                it.pop_back();
                if (!rows.empty()) rows.pop_back();
            }
        }
        if (!found) continue;
        for (size_t i = 0; i < cols.size(); ++i) {   // flip the path
            colOf[static_cast<size_t>(rows[i])] = cols[i];
            rowOf[static_cast<size_t>(cols[i])] = rows[i];
        }
        ++matched;
    }
    std::vector<char> used(static_cast<size_t>(n), 0);
    for (int j = 0; j < n; ++j)
        if (rowOf[static_cast<size_t>(j)] >= 0) used[static_cast<size_t>(rowOf[static_cast<size_t>(j)])] = 1;
    int nextFree = 0;
    for (int j = 0; j < n; ++j) {
        if (rowOf[static_cast<size_t>(j)] >= 0) {
            p[j] = rowOf[static_cast<size_t>(j)];
            continue;
        }
        while (used[static_cast<size_t>(nextFree)]) ++nextFree;
        used[static_cast<size_t>(nextFree)] = 1;
        p[j] = nextFree;
    }
    return matched;
}

}   // namespace vgre_sp
