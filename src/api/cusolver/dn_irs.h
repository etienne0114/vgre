// cuSolverDN's iterative-refinement solvers: the <t1><t2>gesv / gels entry points (classical
// refinement, ITERMAX 50, BWDMAX 1, fallback to the main precision) and the IRSX driver
// (cusolver_dn.cpp) over la_irs.h.
#pragma once

#include "dn_engine.h"
#include "la_irs.h"

#include <cstddef>
#include <type_traits>

namespace vgre_dn {
using vgre_irs::Low;
using vgre_irs::Refine;

struct IrsConfig {
    Refine how = Refine::Classical;
    Low low = Low::Same;
    idx maxIters = 50, maxInner = 50;
    double tol = 0, tolInner = 1e-4;
    bool fallback = true;
};
template <class T> using LowArith = std::conditional_t<kCx<T>, std::complex<float>, float>;

// the workspace a call needs (bytes): the low factor, the iterates and residuals, the Krylov basis
template <class T> size_t irsBytes(bool qr, idx m, idx n, idx nrhs, const IrsConfig& c) {
    const size_t lowSize = c.low == Low::Same ? sizeof(T) : sizeof(LowArith<T>);
    size_t b = static_cast<size_t>(m * n) * lowSize + static_cast<size_t>(3 * (m + n) * std::max<idx>(nrhs, 1)) * sizeof(T) +
               static_cast<size_t>(n) * (qr ? lowSize : sizeof(int64_t)) + 1024;
    if (c.how != Refine::Classical && c.how != Refine::None)
        b += static_cast<size_t>(2 * (c.maxIters + 2) * (n + 1)) * sizeof(T);
    return b;
}
// the main-precision solve: LU of A in place with ipiv (gesv), or QR of A in place (gels)
template <class T> idx fallbackSolve(bool qr, idx m, idx n, idx nrhs, T* a, idx lda, int* ipiv, const T* b, idx ldb, T* x, idx ldx) {
    if (!qr) {
        std::vector<int> piv(static_cast<size_t>(std::max<idx>(n, 1)));
        const idx info = vgre_la::getrf(n, n, a, lda, piv.data());
        if (ipiv)
            for (idx i = 0; i < n; ++i) ipiv[i] = piv[i];
        if (info) return info;
        for (idx c = 0; c < nrhs; ++c)
            for (idx i = 0; i < n; ++i) x[i + c * ldx] = b[i + c * ldb];
        vgre_la::getrs(0, n, nrhs, a, lda, piv.data(), x, ldx);
        return 0;
    }
    std::vector<T> tau(static_cast<size_t>(std::max<idx>(n, 1)));
    vgre_la::geqrf(m, n, a, lda, tau.data());
    std::vector<T> v(static_cast<size_t>(m));
    for (idx c = 0; c < nrhs; ++c) {
        for (idx i = 0; i < m; ++i) v[i] = b[i + c * ldb];
        vgre_la::ormqr(true, true, m, 1, n, a, lda, tau.data(), v.data(), m);
        for (idx i = n - 1; i >= 0; --i) {
            T s = v[i];
            for (idx k = i + 1; k < n; ++k) s -= a[i + k * lda] * v[k];
            v[i] = s / a[i + i * lda];
        }
        for (idx i = 0; i < n; ++i) x[i + c * ldx] = v[i];
    }
    return 0;
}
// one IRS solve. niters as cuSOLVER reports it; *outOfRange when it failed and no fallback ran
template <class T> cusolverStatus_t irsSolve(const IrsConfig& cfg, bool qr, idx m, idx n, idx nrhs, T* a, idx lda, int* ipiv, T* b,
                                             idx ldb, T* x, idx ldx, int* niters, int* dinfo, vgre_irs::Report* rep) {
    vgre_irs::Report local;
    if (!rep) rep = &local;
    rep->history.clear();
    rep->piv.clear();
    idx it = 0;
    if (n > 0 && nrhs > 0) {
        if (cfg.low == Low::Same)
            it = vgre_irs::refine<T, T>(cfg.how, cfg.low, qr, m, n, nrhs, a, lda, b, ldb, x, ldx, cfg.maxIters, cfg.maxInner, cfg.tolInner,
                                        cfg.tol, rep);
        else
            it = vgre_irs::refine<T, LowArith<T>>(cfg.how, cfg.low, qr, m, n, nrhs, a, lda, b, ldb, x, ldx, cfg.maxIters, cfg.maxInner,
                                                  cfg.tolInner, cfg.tol, rep);
    }
    rep->niters = it;
    if (niters) *niters = static_cast<int>(it);
    setInfo(dinfo, 0);
    if (it < 0) {
        if (!cfg.fallback) return CUSOLVER_STATUS_IRS_OUT_OF_RANGE;
        setInfo(dinfo, fallbackSolve(qr, m, n, nrhs, a, lda, ipiv, b, ldb, x, ldx));
    } else if (ipiv) {   // the pivots of the factorization the refinement used
        for (idx i = 0; i < n && i < static_cast<idx>(rep->piv.size()); ++i) ipiv[i] = static_cast<int>(rep->piv[static_cast<size_t>(i)]);
    }
    return CUSOLVER_STATUS_SUCCESS;
}

// ── <t1><t2>gesv / gels ─────────────────────────────────────────────────────
template <class T, Low L> IrsConfig lapackStyle() {
    IrsConfig c;
    c.how = Refine::Classical;
    c.low = L;
    return c;
}
template <class T, Low L> cusolverStatus_t irs_gesv_bufferSize(cusolverDnHandle_t h, int n, int nrhs, T*, int ldda, int*, T*, int lddb,
                                                               T*, int lddx, void*, size_t* lwork) {
    VGRE_DN_HANDLE(h);
    if (n < 0 || nrhs < 0 || ldBad(ldda, n) || ldBad(lddb, n) || ldBad(lddx, n) || !lwork) return CUSOLVER_STATUS_INVALID_VALUE;
    *lwork = irsBytes<T>(false, n, n, nrhs, lapackStyle<T, L>());
    return CUSOLVER_STATUS_SUCCESS;
}
template <class T, Low L> cusolverStatus_t irs_gesv(cusolverDnHandle_t h, int n, int nrhs, T* a, int ldda, int* ipiv, T* b, int lddb,
                                                    T* x, int lddx, void*, size_t lworkBytes, int* iter, int* dinfo) {
    VGRE_DN_HANDLE(h);
    if (n < 0) return invalid(dinfo, 1);
    if (nrhs < 0) return invalid(dinfo, 2);
    if (ldBad(ldda, n)) return invalid(dinfo, 4);
    if (ldBad(lddb, n)) return invalid(dinfo, 7);
    if (ldBad(lddx, n)) return invalid(dinfo, 9);
    const IrsConfig cfg = lapackStyle<T, L>();
    if (lworkBytes < irsBytes<T>(false, n, n, nrhs, cfg)) return CUSOLVER_STATUS_INVALID_WORKSPACE;
    return irsSolve<T>(cfg, false, n, n, nrhs, a, ldda, ipiv, b, lddb, x, lddx, iter, dinfo, nullptr);
}
template <class T, Low L> cusolverStatus_t irs_gels_bufferSize(cusolverDnHandle_t h, int m, int n, int nrhs, T*, int ldda, T*, int lddb,
                                                               T*, int lddx, void*, size_t* lwork) {
    VGRE_DN_HANDLE(h);
    if (m < 0 || n < 0 || n > m || nrhs < 0 || ldBad(ldda, m) || ldBad(lddb, m) || ldBad(lddx, n) || !lwork)
        return CUSOLVER_STATUS_INVALID_VALUE;
    *lwork = irsBytes<T>(true, m, n, nrhs, lapackStyle<T, L>());
    return CUSOLVER_STATUS_SUCCESS;
}
template <class T, Low L> cusolverStatus_t irs_gels(cusolverDnHandle_t h, int m, int n, int nrhs, T* a, int ldda, T* b, int lddb, T* x,
                                                    int lddx, void*, size_t lworkBytes, int* iter, int* dinfo) {
    VGRE_DN_HANDLE(h);
    if (m < 0) return invalid(dinfo, 1);
    if (n < 0 || n > m) return invalid(dinfo, 2);
    if (nrhs < 0) return invalid(dinfo, 3);
    if (ldBad(ldda, m)) return invalid(dinfo, 5);
    if (ldBad(lddb, m)) return invalid(dinfo, 7);
    if (ldBad(lddx, n)) return invalid(dinfo, 9);
    const IrsConfig cfg = lapackStyle<T, L>();
    if (lworkBytes < irsBytes<T>(true, m, n, nrhs, cfg)) return CUSOLVER_STATUS_INVALID_WORKSPACE;
    return irsSolve<T>(cfg, true, m, n, nrhs, a, ldda, nullptr, b, lddb, x, lddx, iter, dinfo, nullptr);
}

}   // namespace vgre_dn
