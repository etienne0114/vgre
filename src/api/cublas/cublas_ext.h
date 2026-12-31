// cuBLAS's mixed-type calls on top of blas_engine.h: elements of any cudaDataType
// (half, bfloat16, int8, float, double, their complex forms) loaded and stored through
// complex<double>, the `Ex` level-1 calls, GEMM with a compute type (cublasGemmEx and its
// batched / grouped forms, cublasSgemmEx, cublasCgemmEx, cublasCherkEx, cublasCsyrkEx, ...),
// and GEMV over half / bfloat16 data (cublasHSHgemvBatched, ...).

#pragma once

#include "blas_engine.h"
#include "vgre/xla/half.h"

#include <climits>
#include <complex>
#include <cstdint>
#include <vector>

namespace vgre_blas {

using cd = std::complex<double>;

// cudaDataType (library_types.h)
enum DType : int {
    R_32F = 0, R_64F = 1, R_16F = 2, R_8I = 3, C_32F = 4, C_64F = 5, C_16F = 6, C_8I = 7, R_8U = 8,
    C_8U = 9, R_32I = 10, C_32I = 11, R_32U = 12, C_32U = 13, R_16BF = 14, C_16BF = 15
};
inline bool dtKnown(int t) {
    switch (t) {
    case R_32F: case R_64F: case R_16F: case R_8I: case C_32F: case C_64F: case C_16F: case C_8I:
    case R_8U: case C_8U: case R_32I: case C_32I: case R_32U: case C_32U: case R_16BF: case C_16BF:
        return true;
    default: return false;
    }
}
inline bool dtComplex(int t) {
    return t == C_32F || t == C_64F || t == C_16F || t == C_8I || t == C_8U || t == C_32I || t == C_32U || t == C_16BF;
}

inline double ldReal(int t, const void* p, I i) {
    switch (t) {
    case R_32F: case C_32F: return static_cast<const float*>(p)[i];
    case R_64F: case C_64F: return static_cast<const double*>(p)[i];
    case R_16F: case C_16F: return vgre::xla::f16_to_f32(static_cast<const uint16_t*>(p)[i]);
    case R_16BF: case C_16BF: return vgre::xla::bf16_to_f32(static_cast<const uint16_t*>(p)[i]);
    case R_8I: case C_8I: return static_cast<const int8_t*>(p)[i];
    case R_8U: case C_8U: return static_cast<const uint8_t*>(p)[i];
    case R_32I: case C_32I: return static_cast<const int32_t*>(p)[i];
    case R_32U: case C_32U: return static_cast<const uint32_t*>(p)[i];
    default: return 0;
    }
}
template <class V> inline V satInt(double v, double lo, double hi) {
    if (!(v == v)) return 0;
    return static_cast<V>(std::nearbyint(std::min(hi, std::max(lo, v))));
}
inline void stReal(int t, void* p, I i, double v) {
    switch (t) {
    case R_32F: case C_32F: static_cast<float*>(p)[i] = static_cast<float>(v); break;
    case R_64F: case C_64F: static_cast<double*>(p)[i] = v; break;
    case R_16F: case C_16F: static_cast<uint16_t*>(p)[i] = vgre::xla::f32_to_f16(static_cast<float>(v)); break;
    case R_16BF: case C_16BF: static_cast<uint16_t*>(p)[i] = vgre::xla::f32_to_bf16(static_cast<float>(v)); break;
    case R_8I: case C_8I: static_cast<int8_t*>(p)[i] = satInt<int8_t>(v, -128, 127); break;
    case R_8U: case C_8U: static_cast<uint8_t*>(p)[i] = satInt<uint8_t>(v, 0, 255); break;
    case R_32I: case C_32I: static_cast<int32_t*>(p)[i] = satInt<int32_t>(v, INT32_MIN, INT32_MAX); break;
    case R_32U: case C_32U: static_cast<uint32_t*>(p)[i] = satInt<uint32_t>(v, 0, 4294967295.0); break;
    default: break;
    }
}
// element i (a complex element is two reals)
inline cd ld(int t, const void* p, I i) {
    return dtComplex(t) ? cd(ldReal(t, p, 2 * i), ldReal(t, p, 2 * i + 1)) : cd(ldReal(t, p, i), 0);
}
inline void st(int t, void* p, I i, cd v) {
    if (dtComplex(t)) { stReal(t, p, 2 * i, v.real()); stReal(t, p, 2 * i + 1, v.imag()); }
    else stReal(t, p, i, v.real());
}
// a vector of n elements at increment inc, element i at its BLAS position
inline I at(I i, I n, I inc) { return inc >= 0 ? i * inc : (n - 1 - i) * -inc; }

// ── level 1 ──────────────────────────────────────────────────────────────────
inline int exKnown(std::initializer_list<int> ts) {
    for (int t : ts) if (!dtKnown(t)) return kNotSupported;
    return kOk;
}
inline int axpyEx(I n, const void* alpha, int alphaType, const void* x, int xType, I incx, void* y, int yType, I incy) {
    if (int s = exKnown({alphaType, xType, yType})) return s;
    const cd a = ld(alphaType, alpha, 0);
    for (I i = 0; i < n; ++i) st(yType, y, at(i, n, incy), ld(yType, y, at(i, n, incy)) + a * ld(xType, x, at(i, n, incx)));
    return kOk;
}
inline int dotEx(I n, const void* x, int xType, I incx, const void* y, int yType, I incy, void* result, int resultType, bool conjx) {
    if (int s = exKnown({xType, yType, resultType})) return s;
    cd s(0);
    for (I i = 0; i < n; ++i) {
        const cd xv = ld(xType, x, at(i, n, incx));
        s += (conjx ? std::conj(xv) : xv) * ld(yType, y, at(i, n, incy));
    }
    st(resultType, result, 0, s);
    return kOk;
}
inline int nrm2Ex(I n, const void* x, int xType, I incx, void* result, int resultType) {
    if (int s = exKnown({xType, resultType})) return s;
    std::vector<cd> v(std::max<I>(n, 0));
    if (incx > 0) for (I i = 0; i < n; ++i) v[i] = ld(xType, x, i * incx);
    st(resultType, result, 0, cd(incx > 0 ? nrm2<cd>(n, v.data(), 1) : 0.0, 0));
    return kOk;
}
inline int asumEx(I n, const void* x, int xType, I incx, void* result, int resultType) {
    if (int s = exKnown({xType, resultType})) return s;
    double s = 0;
    if (incx > 0) for (I i = 0; i < n; ++i) { const cd v = ld(xType, x, i * incx); s += std::fabs(v.real()) + std::fabs(v.imag()); }
    st(resultType, result, 0, cd(s, 0));
    return kOk;
}
inline int scalEx(I n, const void* alpha, int alphaType, void* x, int xType, I incx) {
    if (int s = exKnown({alphaType, xType})) return s;
    const cd a = ld(alphaType, alpha, 0);
    if (incx > 0) for (I i = 0; i < n; ++i) st(xType, x, i * incx, a * ld(xType, x, i * incx));
    return kOk;
}
template <class R> inline int iamaxEx(I n, const void* x, int xType, I incx, R* result, bool wantMin) {
    if (int s = exKnown({xType})) return s;
    *result = 0;
    if (n <= 0 || incx <= 0) return kOk;
    I best = 0;
    double bv = 0;
    for (I i = 0; i < n; ++i) {
        const cd v = ld(xType, x, i * incx);
        const double a = std::fabs(v.real()) + std::fabs(v.imag());
        if (i == 0 || (wantMin ? a < bv : a > bv)) { bv = a; best = i; }
    }
    *result = static_cast<R>(best + 1);
    return kOk;
}
inline int copyEx(I n, const void* x, int xType, I incx, void* y, int yType, I incy) {
    if (int s = exKnown({xType, yType})) return s;
    for (I i = 0; i < n; ++i) st(yType, y, at(i, n, incy), ld(xType, x, at(i, n, incx)));
    return kOk;
}
inline int swapEx(I n, void* x, int xType, I incx, void* y, int yType, I incy) {
    if (int s = exKnown({xType, yType})) return s;
    for (I i = 0; i < n; ++i) {
        const cd a = ld(xType, x, at(i, n, incx)), b = ld(yType, y, at(i, n, incy));
        st(xType, x, at(i, n, incx), b);
        st(yType, y, at(i, n, incy), a);
    }
    return kOk;
}
inline int rotEx(I n, void* x, int xType, I incx, void* y, int yType, I incy, const void* c, const void* s, int csType) {
    if (int r = exKnown({xType, yType, csType})) return r;
    const double cv = ld(csType, c, 0).real();
    const cd sv = ld(csType, s, 0);
    for (I i = 0; i < n; ++i) {
        const cd xv = ld(xType, x, at(i, n, incx)), yv = ld(yType, y, at(i, n, incy));
        st(xType, x, at(i, n, incx), cv * xv + sv * yv);
        st(yType, y, at(i, n, incy), cv * yv - std::conj(sv) * xv);
    }
    return kOk;
}
inline int rotgEx(void* a, void* b, int abType, void* c, void* s, int csType) {
    if (int r = exKnown({abType, csType})) return r;
    if (dtComplex(abType)) {
        cd av = ld(abType, a, 0), bv = ld(abType, b, 0), sv;
        double cv;
        rotg<double>(&av, &bv, &cv, &sv);
        st(abType, a, 0, av);
        st(csType, c, 0, cd(cv, 0));
        st(csType, s, 0, sv);
    } else {
        double av = ld(abType, a, 0).real(), bv = ld(abType, b, 0).real(), cv, sv;
        rotg<double>(&av, &bv, &cv, &sv);
        st(abType, a, 0, cd(av, 0));
        st(abType, b, 0, cd(bv, 0));
        st(csType, c, 0, cd(cv, 0));
        st(csType, s, 0, cd(sv, 0));
    }
    return kOk;
}
inline int rotmEx(I n, void* x, int xType, I incx, void* y, int yType, I incy, const void* param, int paramType) {
    if (int r = exKnown({xType, yType, paramType})) return r;
    if (dtComplex(xType) || dtComplex(yType) || dtComplex(paramType)) return kNotSupported;
    double p[5];
    for (int i = 0; i < 5; ++i) p[i] = ld(paramType, param, i).real();
    std::vector<double> xv(std::max<I>(n, 0)), yv(std::max<I>(n, 0));
    for (I i = 0; i < n; ++i) { xv[i] = ld(xType, x, at(i, n, incx)).real(); yv[i] = ld(yType, y, at(i, n, incy)).real(); }
    rotm<double>(n, xv.data(), 1, yv.data(), 1, p);
    if (p[0] == -2) return kOk;
    for (I i = 0; i < n; ++i) { st(xType, x, at(i, n, incx), cd(xv[i], 0)); st(yType, y, at(i, n, incy), cd(yv[i], 0)); }
    return kOk;
}
inline int rotmgEx(void* d1, int d1Type, void* d2, int d2Type, void* x1, int x1Type, const void* y1, int y1Type,
                   void* param, int paramType) {
    if (int r = exKnown({d1Type, d2Type, x1Type, y1Type, paramType})) return r;
    double a = ld(d1Type, d1, 0).real(), b = ld(d2Type, d2, 0).real(), c = ld(x1Type, x1, 0).real();
    const double y = ld(y1Type, y1, 0).real();
    double p[5];
    for (int i = 0; i < 5; ++i) p[i] = ld(paramType, param, i).real();
    rotmg<double>(&a, &b, &c, &y, p);
    st(d1Type, d1, 0, cd(a, 0));
    st(d2Type, d2, 0, cd(b, 0));
    st(x1Type, x1, 0, cd(c, 0));
    for (int i = 0; i < 5; ++i) st(paramType, param, i, cd(p[i], 0));
    return kOk;
}

// ── GEMM with a compute type ─────────────────────────────────────────────────
// cublasComputeType_t (and the legacy cudaDataType compute types of cublasGemmEx)
enum Compute : int { C16F = 64, C16F_P = 65, C32F = 68, C32F_P = 69, C32F_16F = 74, C32F_16BF = 75,
                     C32F_TF32 = 77, C32F_BF16X9 = 78, C64F = 70, C64F_P = 71, C64F_FIX = 79, C32I = 72, C32I_P = 73 };
// the precision a compute type runs in: 'h' half scalars, 'f' float, 'd' double, 'i' int32; 0 unknown
inline char computeKind(int c) {
    switch (c) {
    case C16F: case C16F_P: case R_16F: return 'h';
    case C32F: case C32F_P: case C32F_16F: case C32F_16BF: case C32F_TF32: case C32F_BF16X9: case R_32F: case C_32F: return 'f';
    case C64F: case C64F_P: case C64F_FIX: case R_64F: case C_64F: return 'd';
    case C32I: case C32I_P: case R_32I: return 'i';
    default: return 0;
    }
}
// alpha / beta of a compute kind (complex when C is)
// The bytes of one value of a cudaDataType_t, and of a scale of a compute type.
inline size_t dtBytes(int t) {
    switch (t) {
    case 5: return 16;                          // C_64F
    case 1: case 4: return 8;                   // R_64F, C_32F
    case 2: case 14: return 2;                  // R_16F, R_16BF
    case 3: case 8: return 1;                   // R_8I, R_8U
    default: return 4;
    }
}
inline size_t computeBytes(int computeType, int cType) {
    const char kind = computeKind(computeType);
    return (kind == 'd' ? 8 : kind == 'h' ? 2 : 4) * (dtComplex(cType) ? 2 : 1);
}
inline cd scalarOf(char kind, bool cx, const void* p) {
    switch (kind) {
    case 'h': return cd(vgre::xla::f16_to_f32(*static_cast<const uint16_t*>(p)), 0);
    case 'f': return cx ? cd(static_cast<const float*>(p)[0], static_cast<const float*>(p)[1]) : cd(*static_cast<const float*>(p), 0);
    case 'd': return cx ? cd(static_cast<const double*>(p)[0], static_cast<const double*>(p)[1]) : cd(*static_cast<const double*>(p), 0);
    case 'i': return cd(*static_cast<const int32_t*>(p), 0);
    default: return 0;
    }
}
// the cols x ld storage of a typed matrix in W
template <class W> std::vector<W> toW(int t, const void* p, I lead, I cols) {
    std::vector<W> w(static_cast<size_t>(lead * cols));
    for (I i = 0; i < lead * cols; ++i) {
        const cd v = ld(t, p, i);
        if constexpr (isCx<W>) w[i] = W(static_cast<real_t<W>>(v.real()), static_cast<real_t<W>>(v.imag()));
        else w[i] = static_cast<W>(v.real());
    }
    return w;
}

template <class W> int gemmTyped(int ta, int tb, I m, I n, I k, cd alpha, const void* A, int Atype, I lda,
                                 const void* B, int Btype, I ldb, cd beta, void* Cm, int Ctype, I ldc) {
    const I acols = ta == N ? k : m, bcols = tb == N ? n : k;
    auto cast = [](cd v) { if constexpr (isCx<W>) return W(static_cast<real_t<W>>(v.real()), static_cast<real_t<W>>(v.imag())); else return static_cast<W>(v.real()); };
    std::vector<W> a = toW<W>(Atype, A, lda, acols), b = toW<W>(Btype, B, ldb, bcols);
    std::vector<W> c(static_cast<size_t>(ldc * n));
    if (beta != cd(0)) for (I j = 0; j < n; ++j) for (I i = 0; i < m; ++i) c[i + j * ldc] = cast(ld(Ctype, Cm, i + j * ldc));
    int s = gemm<W>(ta, tb, m, n, k, cast(alpha), a.data(), lda, b.data(), ldb, cast(beta), c.data(), ldc);
    if (s != kOk) return s;
    for (I j = 0; j < n; ++j)
        for (I i = 0; i < m; ++i) {
            if constexpr (isCx<W>) st(Ctype, Cm, i + j * ldc, cd(c[i + j * ldc].real(), c[i + j * ldc].imag()));
            else st(Ctype, Cm, i + j * ldc, cd(c[i + j * ldc], 0));
        }
    return kOk;
}

// C = alpha op(A) op(B) + beta C with the element types and compute type given
inline int gemmEx(int ta, int tb, I m, I n, I k, const void* alpha, const void* A, int Atype, I lda,
                  const void* B, int Btype, I ldb, const void* beta, void* Cm, int Ctype, I ldc, int computeType) {
    if (!okOp(ta) || !okOp(tb) || m < 0 || n < 0 || k < 0) return kInvalid;
    if (lda < std::max<I>(1, ta == N ? m : k) || ldb < std::max<I>(1, tb == N ? k : n) || ldc < std::max<I>(1, m))
        return kInvalid;
    const char kind = computeKind(computeType);
    if (!kind || !dtKnown(Atype) || !dtKnown(Btype) || !dtKnown(Ctype)) return kNotSupported;
    const bool cx = dtComplex(Ctype);
    if (dtComplex(Atype) != cx || dtComplex(Btype) != cx) return kNotSupported;
    if (m == 0 || n == 0) return kOk;
    const cd al = scalarOf(kind, cx, alpha), be = scalarOf(kind, cx, beta);
    if (kind == 'i') {
        // int8 (or wider integer) inputs accumulated exactly in 64 bits, C = alpha acc + beta C wrapped to int32
        if (cx) return kNotSupported;
        const I acols = ta == N ? k : m, bcols = tb == N ? n : k;
        std::vector<int64_t> a(static_cast<size_t>(lda * acols)), b(static_cast<size_t>(ldb * bcols)), c(static_cast<size_t>(ldc * n), 0);
        for (I i = 0; i < lda * acols; ++i) a[i] = static_cast<int64_t>(ldReal(Atype, A, i));
        for (I i = 0; i < ldb * bcols; ++i) b[i] = static_cast<int64_t>(ldReal(Btype, B, i));
        gemm<int64_t>(ta == C ? Tr : ta, tb == C ? Tr : tb, m, n, k, 1, a.data(), lda, b.data(), ldb, 0, c.data(), ldc);
        const int64_t ai = static_cast<int64_t>(al.real()), bi = static_cast<int64_t>(be.real());
        for (I j = 0; j < n; ++j)
            for (I i = 0; i < m; ++i) {
                const int64_t old = bi ? static_cast<int64_t>(ldReal(Ctype, Cm, i + j * ldc)) : 0;
                const int64_t v = ai * c[i + j * ldc] + bi * old;
                if (Ctype == R_32I) static_cast<int32_t*>(Cm)[i + j * ldc] = static_cast<int32_t>(static_cast<uint32_t>(v));
                else stReal(Ctype, Cm, i + j * ldc, static_cast<double>(v));
            }
        return kOk;
    }
    if (kind == 'd') return cx ? gemmTyped<std::complex<double>>(ta, tb, m, n, k, al, A, Atype, lda, B, Btype, ldb, be, Cm, Ctype, ldc)
                               : gemmTyped<double>(ta, tb, m, n, k, al, A, Atype, lda, B, Btype, ldb, be, Cm, Ctype, ldc);
    // half and float compute: accumulated in float (half results rounded once, at the store)
    return cx ? gemmTyped<std::complex<float>>(ta, tb, m, n, k, al, A, Atype, lda, B, Btype, ldb, be, Cm, Ctype, ldc)
              : gemmTyped<float>(ta, tb, m, n, k, al, A, Atype, lda, B, Btype, ldb, be, Cm, Ctype, ldc);
}

// syrk / herk over typed A and C in complex<float> (cublasCsyrkEx, cublasCherkEx and their 3m forms)
inline int syrkEx(bool herm, int uplo, int trans, I n, I k, cd alpha, const void* A, int Atype, I lda, cd beta,
                  void* Cm, int Ctype, I ldc) {
    using W = std::complex<float>;
    if (!dtKnown(Atype) || !dtKnown(Ctype) || !dtComplex(Atype) || !dtComplex(Ctype)) return kNotSupported;
    if (n < 0 || k < 0 || ldc < std::max<I>(1, n)) return kInvalid;
    const I acols = trans == N ? k : n;
    std::vector<W> a = toW<W>(Atype, A, lda, acols), c = toW<W>(Ctype, Cm, ldc, n);
    const W al(static_cast<float>(alpha.real()), static_cast<float>(alpha.imag()));
    const W be(static_cast<float>(beta.real()), static_cast<float>(beta.imag()));
    int s = syrkAny<W>(0, uplo, trans, n, k, al, a.data(), lda, nullptr, lda, be, c.data(), ldc, herm);
    if (s != kOk) return s;
    for (I j = 0; j < n; ++j)
        for (I i = uplo == Upper ? 0 : j; i <= (uplo == Upper ? j : n - 1); ++i)
            st(Ctype, Cm, i + j * ldc, cd(c[i + j * ldc].real(), c[i + j * ldc].imag()));
    return kOk;
}

// y = alpha op(A) x + beta y with A, x of type `inT` and y of type `yT`, computed in float
inline int gemvMixed(int trans, I m, I n, float alpha, const void* A, int inT, I lda, const void* x, I incx,
                     float beta, void* y, int yT, I incy) {
    if (!okOp(trans) || m < 0 || n < 0 || lda < std::max<I>(1, m) || incx == 0 || incy == 0) return kInvalid;
    const I lx = trans == N ? n : m, ly = trans == N ? m : n;
    std::vector<float> a(static_cast<size_t>(lda * n)), xv(lx), yv(ly);
    for (I i = 0; i < lda * n; ++i) a[i] = static_cast<float>(ldReal(inT, A, i));
    for (I i = 0; i < lx; ++i) xv[i] = static_cast<float>(ldReal(inT, x, at(i, lx, incx)));
    if (beta != 0) for (I i = 0; i < ly; ++i) yv[i] = static_cast<float>(ldReal(yT, y, at(i, ly, incy)));
    int s = gemv<float>(trans, m, n, alpha, a.data(), lda, xv.data(), 1, beta, yv.data(), 1);
    if (s != kOk) return s;
    if (m == 0 || n == 0) return kOk;
    for (I i = 0; i < ly; ++i) stReal(yT, y, at(i, ly, incy), yv[i]);
    return kOk;
}

}  // namespace vgre_blas
