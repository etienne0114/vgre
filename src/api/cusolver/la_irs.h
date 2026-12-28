// Mixed-precision iterative refinement (cuSOLVER's IRS gesv / gels): a factorization in a lower
// precision, refined in the main precision by classical refinement, GMRES, or the two-level
// classical-GMRES / GMRES-GMRES solvers, with the fallback to a main-precision factorization.
//
// Lower precisions: single (float arithmetic), and half / bfloat16 / tensorfloat32, which round
// the matrix entries and the computed factors to that format (11 / 8 / 11 significant bits, half's
// range, float's range) and accumulate in float, as a tensor-core factorization does.
#pragma once

#include "la_dense.h"

#include <cfloat>
#include <cmath>
#include <functional>
#include <limits>
#include <vector>

namespace vgre_irs {
using vgre_la::idx;
template <class T> using real_t = vgre_la::real_t<T>;

enum class Low { Same, Single, Half, BF16, TF32 };

// x rounded to the format (round to nearest even), +-inf past its largest finite value
inline double roundTo(Low f, double x) {
    if (f == Low::Same || x == 0 || !std::isfinite(x)) return x;
    if (f == Low::Single) return static_cast<double>(static_cast<float>(x));
    const int p = f == Low::BF16 ? 8 : 11;
    const int emin = f == Low::Half ? -14 : -126;   // smallest normal exponent
    const double maxv = f == Low::Half ? 65504.0 : static_cast<double>(FLT_MAX);
    int e;
    std::frexp(x, &e);   // |x| = m 2^e, 0.5 <= m < 1
    const int qexp = std::max(e - 1, emin) - (p - 1);
    const double r = std::ldexp(std::nearbyint(std::ldexp(x, -qexp)), qexp);
    if (std::fabs(r) > maxv) return x > 0 ? HUGE_VAL : -HUGE_VAL;
    return r;
}
inline double maxOf(Low f) { return f == Low::Half ? 65504.0 : static_cast<double>(FLT_MAX); }

template <class W, class T> W toLow(Low f, T x) {
    using RW = real_t<W>;
    if constexpr (vgre_la::IsCx<W>::value)
        return W(static_cast<RW>(roundTo(f, static_cast<double>(vgre_la::re(x)))),
                 static_cast<RW>(roundTo(f, static_cast<double>(vgre_la::im(x)))));
    else
        return static_cast<W>(roundTo(f, static_cast<double>(x)));
}
template <class T, class W> T fromLow(W x) {
    if constexpr (vgre_la::IsCx<T>::value) return T(static_cast<real_t<T>>(vgre_la::re(x)), static_cast<real_t<T>>(vgre_la::im(x)));
    else return static_cast<T>(x);
}
// an entry that does not fit the format (overflow when moving to it)
template <class T> bool overflows(Low f, T x) {
    if (f == Low::Same) return false;
    const double m = maxOf(f);
    return std::fabs(static_cast<double>(vgre_la::re(x))) > m || std::fabs(static_cast<double>(vgre_la::im(x))) > m;
}

// the lower-precision factorization: LU (square) or QR (least squares), W the arithmetic type
template <class T, class W> struct LowFactor {
    Low fmt = Low::Same;
    bool qr = false;
    idx m = 0, n = 0;
    std::vector<W> F, tau;
    std::vector<int64_t> piv;
    // 0, -2 (overflow moving to the format) or -3 (the factorization failed)
    int factor(const T* a, idx lda) {
        F.assign(static_cast<size_t>(m * n), W(0));
        for (idx j = 0; j < n; ++j)
            for (idx i = 0; i < m; ++i) {
                if (overflows(fmt, a[i + j * lda])) return -2;
                F[i + j * m] = toLow<W>(fmt, a[i + j * lda]);
            }
        if (qr) {
            tau.assign(static_cast<size_t>(std::max<idx>(n, 1)), W(0));
            vgre_la::geqrf(m, n, F.data(), m, tau.data());
            for (idx i = 0; i < n; ++i)
                if (F[i + i * m] == W(0)) return -3;
        } else {
            piv.assign(static_cast<size_t>(std::max<idx>(n, 1)), 0);
            if (vgre_la::getrf(n, n, F.data(), n, piv.data()) != 0) return -3;
        }
        for (auto& x : F) {   // the factors as stored in the format
            x = toLow<W>(fmt, x);
            if (vgre_la::isnan_(x) || std::isinf(static_cast<double>(vgre_la::abs1(x)))) return -2;
        }
        if (qr)
            for (auto& x : tau) x = toLow<W>(fmt, x);
        return 0;
    }
    // LU: x := A^{-1} x (n); QR, normal equations: x := (R^H R)^{-1} x (n)
    void apply(T* x) const {
        std::vector<W> v(static_cast<size_t>(n));
        for (idx i = 0; i < n; ++i) v[i] = toLow<W>(Low::Same, x[i]);
        if (qr) {
            for (idx i = 0; i < n; ++i) {   // R^H y = v
                W s = v[i];
                for (idx k = 0; k < i; ++k) s -= vgre_la::cj(F[k + i * m]) * v[k];
                v[i] = s / vgre_la::cj(F[i + i * m]);
            }
            backR(v.data());
        } else {
            vgre_la::getrs(0, n, 1, F.data(), n, piv.data(), v.data(), n);
        }
        for (idx i = 0; i < n; ++i) x[i] = fromLow<T>(v[i]);
    }
    // QR: the least-squares solution of A x = r (r of length m) into x (n)
    void lsSolve(const T* r, T* x) const {
        std::vector<W> v(static_cast<size_t>(m));
        for (idx i = 0; i < m; ++i) v[i] = toLow<W>(Low::Same, r[i]);
        vgre_la::ormqr(true, true, m, 1, n, const_cast<W*>(F.data()), m, tau.data(), v.data(), m);
        backR(v.data());
        for (idx i = 0; i < n; ++i) x[i] = fromLow<T>(v[i]);
    }
    void backR(W* v) const {   // R y = v
        for (idx i = n - 1; i >= 0; --i) {
            W s = v[i];
            for (idx k = i + 1; k < n; ++k) s -= F[i + k * m] * v[k];
            v[i] = s / F[i + i * m];
        }
    }
};

template <class T> real_t<T> normInf(idx n, const T* x) {
    real_t<T> s = 0;
    for (idx i = 0; i < n; ++i) s = std::max(s, vgre_la::absv(x[i]));
    return s;
}
template <class T> real_t<T> nrm2v(const std::vector<T>& x) { return vgre_la::nrm2(static_cast<idx>(x.size()), x.data()); }

// GMRES with a (flexible) right preconditioner on K x = f from the guess in x. Stops when
// done(x) holds (checked after every step, with the current x) or the step budget is used;
// returns the steps taken. onStep(x) runs after each step (for the residual history).
template <class T> idx fgmres(idx n, const std::function<void(const T*, T*)>& K, const std::function<void(T*)>& P,
                              const std::vector<T>& f, std::vector<T>& x, idx budget, const std::function<bool(const std::vector<T>&)>& done,
                              const std::function<void(const std::vector<T>&)>& onStep) {
    using R = real_t<T>;
    idx steps = 0;
    std::vector<T> r(static_cast<size_t>(n)), w(static_cast<size_t>(n));
    while (steps < budget) {
        K(x.data(), r.data());
        for (idx i = 0; i < n; ++i) r[i] = f[i] - r[i];
        const R beta = nrm2v(r);
        if (beta == 0) break;
        const idx kmax = std::min<idx>(budget - steps, std::max<idx>(n, 1));
        std::vector<std::vector<T>> V(1, r), Z;
        for (auto& v : V[0]) v /= T(beta);
        std::vector<T> H(static_cast<size_t>((kmax + 1) * kmax), T(0)), g(static_cast<size_t>(kmax + 1), T(0));
        std::vector<R> cs(static_cast<size_t>(kmax));
        std::vector<T> sn(static_cast<size_t>(kmax));
        g[0] = T(beta);
        auto h = [&](idx i, idx j) -> T& { return H[i + j * (kmax + 1)]; };
        auto current = [&](idx k) {   // x + Z y, y from the k x k triangle
            std::vector<T> y(static_cast<size_t>(k));
            for (idx i = k - 1; i >= 0; --i) {
                T s = g[i];
                for (idx j = i + 1; j < k; ++j) s -= h(i, j) * y[j];
                y[i] = s / h(i, i);
            }
            std::vector<T> xn = x;
            for (idx j = 0; j < k; ++j)
                for (idx i = 0; i < n; ++i) xn[i] += Z[j][i] * y[j];
            return xn;
        };
        idx k = 0;
        bool stop = false;
        for (; k < kmax; ++k) {
            Z.push_back(V[k]);
            P(Z[k].data());
            K(Z[k].data(), w.data());
            for (idx j = 0; j <= k; ++j) {   // modified Gram-Schmidt
                T d = 0;
                for (idx i = 0; i < n; ++i) d += vgre_la::cj(V[j][i]) * w[i];
                h(j, k) = d;
                for (idx i = 0; i < n; ++i) w[i] -= d * V[j][i];
            }
            const R hn = nrm2v(w);
            h(k + 1, k) = T(hn);
            for (idx j = 0; j < k; ++j) {   // the previous rotations
                const T t1 = h(j, k), t2 = h(j + 1, k);
                h(j, k) = T(cs[j]) * t1 + sn[j] * t2;
                h(j + 1, k) = -vgre_la::cj(sn[j]) * t1 + T(cs[j]) * t2;
            }
            const T a = h(k, k), b = h(k + 1, k);
            const R aa = vgre_la::absv(a), rr = std::hypot(aa, vgre_la::absv(b));
            if (rr == 0) { cs[k] = 1; sn[k] = 0; }
            else if (aa == 0) { cs[k] = 0; sn[k] = vgre_la::cj(b) / T(vgre_la::absv(b)); }
            else { cs[k] = aa / rr; sn[k] = (a / T(aa)) * vgre_la::cj(b) / T(rr); }
            h(k, k) = T(cs[k]) * a + sn[k] * b;
            h(k + 1, k) = T(0);
            g[k + 1] = -vgre_la::cj(sn[k]) * g[k];
            g[k] = T(cs[k]) * g[k];
            ++steps;
            const std::vector<T> xn = current(k + 1);
            if (onStep) onStep(xn);
            if (done(xn)) { x = xn; stop = true; ++k; break; }
            if (hn <= std::numeric_limits<R>::min() || h(k, k) == T(0)) { ++k; break; }   // the Krylov space is invariant
            std::vector<T> vn(w);
            for (auto& v : vn) v /= T(hn);
            V.push_back(vn);
        }
        if (stop) return steps;
        if (k > 0) x = current(k);
        if (done(x)) return steps;
    }
    return steps;
}

enum class Refine { None, Classical, ClassicalGmres, Gmres, GmresGmres, GmresNoPcond };

struct Report {
    idx niters = 0, outer = 0;
    std::vector<double> history;   // (maxIters + 1) x 2, column-major: total iterations, residual norm
    std::vector<int64_t> piv;      // the lower-precision LU's pivots (1-based)
};

// solve with refinement: gesv (qr = false: A n x n) or gels (qr = true: A m x n, the normal
// equations). x (n x nrhs, ld ldx) receives the solution. Returns niters as cuSOLVER defines it
// (>= 0 converged; -2 / -3 / -maxIters failures). anrmScale: the criterion's ANRM.
template <class T, class W> idx refine(Refine how, Low fmt, bool qr, idx m, idx n, idx nrhs, const T* a, idx lda, const T* b, idx ldb,
                                       T* x, idx ldx, idx maxIters, idx maxInner, double tolInner, double tol, Report* rep) {
    using R = real_t<T>;
    LowFactor<T, W> lf;
    lf.fmt = fmt;
    lf.qr = qr;
    lf.m = m;
    lf.n = n;
    if (rep) rep->history.assign(static_cast<size_t>(2 * (maxIters + 1)), 0.0);
    const int fr = lf.factor(a, lda);
    if (fr) return fr;
    if (rep && !qr) rep->piv = lf.piv;
    // K = A (gesv) or A^H A (gels); f = b or A^H b
    auto mulA = [&](const T* v, T* out) {
        for (idx i = 0; i < m; ++i) out[i] = T(0);
        for (idx j = 0; j < n; ++j)
            for (idx i = 0; i < m; ++i) out[i] += a[i + j * lda] * v[j];
    };
    auto mulAH = [&](const T* v, T* out) {
        for (idx j = 0; j < n; ++j) {
            T s = 0;
            for (idx i = 0; i < m; ++i) s += vgre_la::cj(a[i + j * lda]) * v[i];
            out[j] = s;
        }
    };
    std::vector<T> tmp(static_cast<size_t>(m));
    const std::function<void(const T*, T*)> K = [&](const T* v, T* out) {
        if (!qr) { mulA(v, out); return; }
        mulA(v, tmp.data());
        mulAH(tmp.data(), out);
    };
    const std::function<void(T*)> P = [&](T* v) { lf.apply(v); };
    const std::function<void(T*)> noP = [](T*) {};
    // the criterion's norms
    R anrm = 0, a1 = 0;
    for (idx i = 0; i < m; ++i) {
        R s = 0;
        for (idx j = 0; j < n; ++j) s += vgre_la::absv(a[i + j * lda]);
        anrm = std::max(anrm, s);
    }
    for (idx j = 0; j < n; ++j) {
        R s = 0;
        for (idx i = 0; i < m; ++i) s += vgre_la::absv(a[i + j * lda]);
        a1 = std::max(a1, s);
    }
    const R knrm = qr ? anrm * a1 : anrm;
    const double thr = tol > 0 ? tol : static_cast<double>(vgre_la::epsOf<T>());   // EPS * BWDMAX
    const R cte = static_cast<R>(std::sqrt(static_cast<double>(n)) * thr) * knrm;
    std::vector<std::vector<T>> F(static_cast<size_t>(nrhs)), X(static_cast<size_t>(nrhs));
    for (idx c = 0; c < nrhs; ++c) {
        F[c].assign(static_cast<size_t>(n), T(0));
        if (qr) mulAH(b + c * ldb, F[c].data());
        else
            for (idx i = 0; i < n; ++i) F[c][i] = b[i + c * ldb];
        X[c].assign(static_cast<size_t>(n), T(0));
        if (qr) lf.lsSolve(b + c * ldb, X[c].data());
        else {
            X[c] = F[c];
            lf.apply(X[c].data());
        }
    }
    auto residual = [&](idx c, const std::vector<T>& xc) {   // ||f - K x||_inf
        std::vector<T> r(static_cast<size_t>(n));
        K(xc.data(), r.data());
        for (idx i = 0; i < n; ++i) r[i] = F[c][i] - r[i];
        return normInf(n, r.data());
    };
    auto okOne = [&](idx c, const std::vector<T>& xc, R* rn) {
        *rn = residual(c, xc);
        return *rn < normInf(n, xc.data()) * cte;
    };
    auto store = [&](idx c) {
        for (idx i = 0; i < n; ++i) x[i + c * ldx] = X[c][i];
    };
    idx total = 0, outer = 0;
    auto record = [&](double rn) {
        if (rep && outer <= maxIters) {
            rep->history[static_cast<size_t>(outer)] = static_cast<double>(total);
            rep->history[static_cast<size_t>(outer + maxIters + 1)] = rn;
        }
    };
    auto finish = [&](idx result) {
        for (idx c = 0; c < nrhs; ++c) store(c);
        if (rep) { rep->niters = result; rep->outer = outer; }
        return result;
    };
    auto allOk = [&](R* worst) {
        bool ok = true;
        *worst = 0;
        for (idx c = 0; c < nrhs; ++c) {
            R rn;
            ok = okOne(c, X[c], &rn) && ok;
            *worst = std::max(*worst, rn);
        }
        return ok;
    };
    if (how == Refine::None) {
        R w;
        allOk(&w);
        record(static_cast<double>(w));
        return finish(0);
    }
    auto innerGmres = [&](const std::vector<T>& rhs, std::vector<T>& d) {   // K d = rhs to tolInner
        d = rhs;
        lf.apply(d.data());
        const R rn0 = nrm2v(rhs);
        const idx budget = std::min(maxInner, maxIters - total);
        const idx used = fgmres<T>(n, K, P, rhs, d, budget,
                                   [&](const std::vector<T>& dn) {
                                       std::vector<T> r(static_cast<size_t>(n));
                                       K(dn.data(), r.data());
                                       for (idx i = 0; i < n; ++i) r[i] = rhs[i] - r[i];
                                       return nrm2v(r) <= static_cast<R>(tolInner) * rn0;
                                   },
                                   nullptr);
        total += used;
        return used;
    };
    {
        R w;
        const bool ok0 = allOk(&w);
        record(static_cast<double>(w));
        if (ok0) return finish(0);
    }
    if (how == Refine::Classical || how == Refine::ClassicalGmres) {
        while (total < maxIters) {
            const idx before = total;
            for (idx c = 0; c < nrhs; ++c) {
                std::vector<T> r(static_cast<size_t>(n)), d;
                K(X[c].data(), r.data());
                for (idx i = 0; i < n; ++i) r[i] = F[c][i] - r[i];
                if (how == Refine::Classical) {
                    d = r;
                    lf.apply(d.data());
                } else {
                    innerGmres(r, d);
                }
                for (idx i = 0; i < n; ++i) X[c][i] += d[i];
            }
            if (total == before) ++total;   // classical, or an inner solve that stopped at once
            ++outer;
            R w;
            const bool ok = allOk(&w);
            record(static_cast<double>(w));
            if (!std::isfinite(static_cast<double>(w))) return finish(-5);
            if (ok) return finish(total);
        }
        return finish(-maxIters);
    }
    // GMRES, GMRES_GMRES, GMRES_NOPCOND: one right-hand side
    const std::function<void(T*)> P2 = [&](T* v) {
        std::vector<T> rhs(v, v + n), d;
        innerGmres(rhs, d);
        for (idx i = 0; i < n; ++i) v[i] = d[i];
    };
    bool converged = false;
    idx lastTotal = total;
    const idx used = fgmres<T>(n, K, how == Refine::GmresNoPcond ? noP : how == Refine::Gmres ? P : P2, F[0], X[0], maxIters - total,
                               [&](const std::vector<T>& xn) {
                                   R rn;
                                   converged = okOne(0, xn, &rn);
                                   return converged || total >= maxIters;
                               },
                               [&](const std::vector<T>& xn) {
                                   // one-level: every step is an outer iteration; GMRES_GMRES: the
                                   // total counts the inner iterations, as the two-level classical
                                   ++outer;
                                   if (how != Refine::GmresGmres) total = outer;
                                   else if (total == lastTotal) ++total;   // no inner step this time
                                   lastTotal = total;
                                   record(static_cast<double>(residual(0, xn)));
                               });
    (void)used;
    if (converged) return finish(total);
    return finish(-maxIters);
}

}   // namespace vgre_irs
