// cuSPARSE sparse triangular solve (SpSV) — forward and backward substitution
// for lower- and upper-triangular CSR matrices, with conjugate/transpose support.
//
// Algorithm: row-by-row gather for direct solves; scatter-based for transposed.

#include "vgre/core/device_residency.h"
#include "cusparse_state.h"

using namespace vgre_sp;

extern "C" {

cusparseStatus_t cusparseSpSV_createDescr(cusparseSpSVDescr_t *descr) {
  VGRE_HOST_ACCESS();
    if (!descr) return CUSPARSE_STATUS_INVALID_VALUE;
    std::lock_guard<std::mutex> lk(g_descrMutex);
    uintptr_t id = g_nextSpSV++;
    g_spsvDescrs[id] = {};
    *descr = reinterpret_cast<cusparseSpSVDescr_t>(id);
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t cusparseSpSV_destroyDescr(cusparseSpSVDescr_t descr) {
  VGRE_HOST_ACCESS();
    std::lock_guard<std::mutex> lk(g_descrMutex);
    g_spsvDescrs.erase(reinterpret_cast<uintptr_t>(descr));
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t cusparseSpSV_bufferSize(cusparseHandle_t /*h*/,
                                          cusparseOperation_t /*opA*/, const void * /*alpha*/,
                                          cusparseSpMatDescr_t /*matA*/,
                                          cusparseDnVecDescr_t /*vecX*/, cusparseDnVecDescr_t /*vecY*/,
                                          cudaDataType_t /*ct*/, cusparseSpSVAlg_t /*alg*/,
                                          cusparseSpSVDescr_t /*d*/, size_t *bufferSize) {
  VGRE_HOST_ARGS(bufferSize);
    if (bufferSize) *bufferSize = 0;
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t cusparseSpSV_analysis(cusparseHandle_t /*h*/,
                                        cusparseOperation_t /*opA*/, const void * /*alpha*/,
                                        cusparseSpMatDescr_t /*matA*/,
                                        cusparseDnVecDescr_t /*vecX*/, cusparseDnVecDescr_t /*vecY*/,
                                        cudaDataType_t /*ct*/, cusparseSpSVAlg_t /*alg*/,
                                        cusparseSpSVDescr_t descr, void * /*buffer*/) {
  VGRE_HOST_ACCESS();
    std::lock_guard<std::mutex> lk(g_descrMutex);
    auto it = g_spsvDescrs.find(reinterpret_cast<uintptr_t>(descr));
    if (it != g_spsvDescrs.end()) it->second.analyzed = true;
    return CUSPARSE_STATUS_SUCCESS;
}

// Solves op(A) * y = alpha * x where A is a triangular CSR matrix.
//
// Direct lower triangular (op = N, fill = LOWER):
//   Forward substitution row-by-row: gather already-solved y[j < i] from row.
//
// Direct upper triangular (op = N, fill = UPPER):
//   Backward substitution row-by-row: gather already-solved y[j > i] from row.
//
// Transposed lower triangular (op = T, fill = LOWER) → upper solve:
//   Scatter-based backward pass: for each row i processed in reverse, solve y[i],
//   then subtract A[i,j]*y[i] from y[j] for all j < i in that row.
//
// Transposed upper triangular (op = T, fill = UPPER) → lower solve:
//   Scatter-based forward pass: for each row i processed in order, solve y[i],
//   then subtract A[i,j]*y[i] from y[j] for all j > i in that row.

cusparseStatus_t cusparseSpSV_solve(cusparseHandle_t /*h*/,
                                     cusparseOperation_t opA, const void *alpha,
                                     cusparseSpMatDescr_t matA,
                                     cusparseDnVecDescr_t vecX, cusparseDnVecDescr_t vecY,
                                     cudaDataType_t computeType, cusparseSpSVAlg_t /*alg*/,
                                     cusparseSpSVDescr_t /*descr*/) {
  VGRE_SPARSE_OPERANDS(alpha, vgre_sp::in(matA), vgre_sp::in(vecX), vgre_sp::out(vecY));
    std::lock_guard<std::mutex> lk(g_descrMutex);
    auto aIt = g_csrMats.find(reinterpret_cast<uintptr_t>(matA));
    auto xIt = g_dnVecs.find(reinterpret_cast<uintptr_t>(vecX));
    auto yIt = g_dnVecs.find(reinterpret_cast<uintptr_t>(vecY));
    if (aIt == g_csrMats.end() || xIt == g_dnVecs.end() || yIt == g_dnVecs.end())
        return CUSPARSE_STATUS_INVALID_VALUE;
    const CsrMat &A = aIt->second;
    const DnVec  &X = xIt->second;
    DnVec        &Y = yIt->second;
    if (!A.rowOffsets || !A.colInd || !A.values || !X.values || !Y.values)
        return CUSPARSE_STATUS_INVALID_VALUE;

    // FP16 / BF16: widen vectors and matrix values to float, solve, narrow back.
    // This avoids duplicating the triangular-solve logic for reduced-precision types.
    if (computeType == CUDA_R_16F || computeType == CUDA_R_16BF) {
        // Widen X → float
        int64_t n64 = A.rows;
        std::vector<float> xF(n64), yF(n64), aF(A.nnz);
        float alphaF = 0.0f;
        auto h2f = [](uint16_t h) -> float {
            uint32_t bits = (static_cast<uint32_t>(h & 0x8000) << 16) |
                ((static_cast<uint32_t>((h >> 10) & 0x1f) == 0 ? 0 :
                  (static_cast<uint32_t>((h >> 10) & 0x1f) + 112u)) << 23) |
                (static_cast<uint32_t>(h & 0x3ff) << 13);
            float f; memcpy(&f, &bits, 4); return f;
        };
        auto bf2f = [](uint16_t h) -> float {
            uint32_t bits = static_cast<uint32_t>(h) << 16;
            float f; memcpy(&f, &bits, 4); return f;
        };
        auto f2h = [](float f) -> uint16_t {
            uint32_t bits; memcpy(&bits, &f, 4);
            uint16_t sign = (bits >> 16) & 0x8000;
            int exp = ((bits >> 23) & 0xff) - 127 + 15;
            if (exp <= 0) return sign;
            if (exp >= 31) return sign | 0x7c00;
            return sign | (static_cast<uint16_t>(exp) << 10) | ((bits >> 13) & 0x3ff);
        };
        auto f2bf = [](float f) -> uint16_t {
            uint32_t bits; memcpy(&bits, &f, 4); return static_cast<uint16_t>(bits >> 16);
        };

        bool isFP16 = (computeType == CUDA_R_16F);
        alphaF = isFP16 ? h2f(*static_cast<const uint16_t*>(alpha))
                        : bf2f(*static_cast<const uint16_t*>(alpha));
        const uint16_t *xH = static_cast<const uint16_t*>(X.values);
        uint16_t *yH = static_cast<uint16_t*>(Y.values);
        for (int64_t i = 0; i < n64; ++i) xF[i] = isFP16 ? h2f(xH[i]) : bf2f(xH[i]);
        for (int64_t i = 0; i < n64; ++i) yF[i] = isFP16 ? h2f(yH[i]) : bf2f(yH[i]);
        if (A.valueType == CUDA_R_16F || A.valueType == CUDA_R_16BF) {
            bool aFP16 = (A.valueType == CUDA_R_16F);
            const uint16_t *aH = static_cast<const uint16_t*>(A.values);
            for (int64_t i = 0; i < A.nnz; ++i) aF[i] = aFP16 ? h2f(aH[i]) : bf2f(aH[i]);
        } else if (A.valueType == CUDA_R_32F) {
            memcpy(aF.data(), A.values, static_cast<size_t>(A.nnz) * sizeof(float));
        }
        // Build widened descriptors for recursive call (float compute)
        CsrMat Af = A; Af.valueType = CUDA_R_32F;

        // Inline float triangular solve on widened data (g_descrMutex already held)
        float alphaF_val = alphaF;
        bool lowerTri = (Af.fillMode == CUSPARSE_FILL_MODE_LOWER);
        bool unitDiag = (Af.diagType == CUSPARSE_DIAG_TYPE_UNIT);
        bool transposed = (opA != CUSPARSE_OPERATION_NON_TRANSPOSE);
        int base = (Af.idxBase == CUSPARSE_INDEX_BASE_ONE) ? 1 : 0;
        for (int64_t i = 0; i < n64; ++i) yF[i] = alphaF_val * xF[i];
        auto getA2 = [&](int64_t i) -> double { return static_cast<double>(aF[i]); };
        auto getY2 = [&](int64_t i) -> double { return static_cast<double>(yF[i]); };
        auto setY2 = [&](int64_t i, double v) { yF[i] = static_cast<float>(v); };
        if (!transposed) {
            if (lowerTri) {
                for (int64_t r = 0; r < n64; ++r) {
                    int64_t rs = getIdx(Af.rowOffsets, Af.rowOffsetType, r) - base;
                    int64_t re = getIdx(Af.rowOffsets, Af.rowOffsetType, r+1) - base;
                    double rhs = getY2(r), diag = 1.0;
                    for (int64_t k = rs; k < re; ++k) {
                        int64_t c = getIdx(Af.colInd, Af.colIndType, k) - base;
                        if (c < r) rhs -= getA2(k) * getY2(c);
                        else if (c == r && !unitDiag) diag = getA2(k);
                    }
                    setY2(r, rhs / diag);
                }
            } else {
                for (int64_t r = n64-1; r >= 0; --r) {
                    int64_t rs = getIdx(Af.rowOffsets, Af.rowOffsetType, r) - base;
                    int64_t re = getIdx(Af.rowOffsets, Af.rowOffsetType, r+1) - base;
                    double rhs = getY2(r), diag = 1.0;
                    for (int64_t k = rs; k < re; ++k) {
                        int64_t c = getIdx(Af.colInd, Af.colIndType, k) - base;
                        if (c > r) rhs -= getA2(k) * getY2(c);
                        else if (c == r && !unitDiag) diag = getA2(k);
                    }
                    setY2(r, rhs / diag);
                }
            }
        } else {
            if (lowerTri) {
                for (int64_t r = n64-1; r >= 0; --r) {
                    int64_t rs = getIdx(Af.rowOffsets, Af.rowOffsetType, r) - base;
                    int64_t re = getIdx(Af.rowOffsets, Af.rowOffsetType, r+1) - base;
                    double diag = 1.0;
                    if (!unitDiag) for (int64_t k = rs; k < re; ++k) if (getIdx(Af.colInd, Af.colIndType, k)-base == r) { diag = getA2(k); break; }
                    double yr = getY2(r) / diag; setY2(r, yr);
                    for (int64_t k = rs; k < re; ++k) { int64_t c = getIdx(Af.colInd, Af.colIndType, k)-base; if (c < r) setY2(c, getY2(c) - getA2(k)*yr); }
                }
            } else {
                for (int64_t r = 0; r < n64; ++r) {
                    int64_t rs = getIdx(Af.rowOffsets, Af.rowOffsetType, r) - base;
                    int64_t re = getIdx(Af.rowOffsets, Af.rowOffsetType, r+1) - base;
                    double diag = 1.0;
                    if (!unitDiag) for (int64_t k = rs; k < re; ++k) if (getIdx(Af.colInd, Af.colIndType, k)-base == r) { diag = getA2(k); break; }
                    double yr = getY2(r) / diag; setY2(r, yr);
                    for (int64_t k = rs; k < re; ++k) { int64_t c = getIdx(Af.colInd, Af.colIndType, k)-base; if (c > r) setY2(c, getY2(c) - getA2(k)*yr); }
                }
            }
        }
        // Narrow back
        for (int64_t i = 0; i < n64; ++i) yH[i] = isFP16 ? f2h(yF[i]) : f2bf(yF[i]);
        return CUSPARSE_STATUS_SUCCESS;
    }

    // Complex types: interleaved (re,im) pairs; solve with full complex arithmetic.
    if (computeType == CUDA_C_32F || computeType == CUDA_C_64F) {
        bool isC64 = (computeType == CUDA_C_64F);
        double alphaRe = isC64 ? static_cast<const double*>(alpha)[0]
                                : static_cast<double>(static_cast<const float*>(alpha)[0]);
        double alphaIm = isC64 ? static_cast<const double*>(alpha)[1]
                                : static_cast<double>(static_cast<const float*>(alpha)[1]);
        int64_t n64 = A.rows;
        std::vector<double> yRe(static_cast<size_t>(n64)), yIm(static_cast<size_t>(n64));

        auto getXZ = [&](int64_t i, double &re, double &im) {
            if (isC64) { re = static_cast<const double*>(X.values)[2*i]; im = static_cast<const double*>(X.values)[2*i+1]; }
            else       { re = static_cast<const float* >(X.values)[2*i]; im = static_cast<const float* >(X.values)[2*i+1]; }
        };
        auto getAZ = [&](int64_t k, double &re, double &im) {
            if (isC64) { re = static_cast<const double*>(A.values)[2*k]; im = static_cast<const double*>(A.values)[2*k+1]; }
            else       { re = static_cast<const float* >(A.values)[2*k]; im = static_cast<const float* >(A.values)[2*k+1]; }
        };
        auto cmul = [](double ar, double ai, double br, double bi, double &cr, double &ci) {
            cr = ar*br - ai*bi; ci = ar*bi + ai*br;
        };
        auto cdiv = [](double ar, double ai, double br, double bi, double &cr, double &ci) {
            double d = br*br + bi*bi; if (d == 0.0) d = 1e-300;
            cr = (ar*br + ai*bi)/d; ci = (ai*br - ar*bi)/d;
        };

        // y = alpha * x
        for (int64_t i = 0; i < n64; ++i) {
            double xre, xim; getXZ(i, xre, xim);
            double yre, yim; cmul(alphaRe, alphaIm, xre, xim, yre, yim);
            yRe[static_cast<size_t>(i)] = yre;
            yIm[static_cast<size_t>(i)] = yim;
        }

        int base64 = (A.idxBase == CUSPARSE_INDEX_BASE_ONE) ? 1 : 0;
        bool lowerZ   = (A.fillMode == CUSPARSE_FILL_MODE_LOWER);
        bool unitZ    = (A.diagType == CUSPARSE_DIAG_TYPE_UNIT);
        bool transpZ  = (opA != CUSPARSE_OPERATION_NON_TRANSPOSE);
        bool conjugZ  = (opA == CUSPARSE_OPERATION_CONJUGATE_TRANSPOSE);

        auto getA_Z = [&](int64_t k, double &ar, double &ai) {
            getAZ(k, ar, ai); if (conjugZ) ai = -ai;
        };

        if (!transpZ) {
            if (lowerZ) {
                for (int64_t r = 0; r < n64; ++r) {
                    int64_t rs = getIdx(A.rowOffsets, A.rowOffsetType, r)   - base64;
                    int64_t re = getIdx(A.rowOffsets, A.rowOffsetType, r+1) - base64;
                    double rhRe = yRe[static_cast<size_t>(r)], rhIm = yIm[static_cast<size_t>(r)];
                    double dRe = 1.0, dIm = 0.0;
                    for (int64_t k = rs; k < re; ++k) {
                        int64_t c = getIdx(A.colInd, A.colIndType, k) - base64;
                        double ar, ai; getA_Z(k, ar, ai);
                        if (c < r) {
                            double pr, pi; cmul(ar, ai, yRe[static_cast<size_t>(c)], yIm[static_cast<size_t>(c)], pr, pi);
                            rhRe -= pr; rhIm -= pi;
                        } else if (c == r && !unitZ) { dRe = ar; dIm = ai; }
                    }
                    double yr, yi; cdiv(rhRe, rhIm, dRe, dIm, yr, yi);
                    yRe[static_cast<size_t>(r)] = yr; yIm[static_cast<size_t>(r)] = yi;
                }
            } else {
                for (int64_t r = n64-1; r >= 0; --r) {
                    int64_t rs = getIdx(A.rowOffsets, A.rowOffsetType, r)   - base64;
                    int64_t re = getIdx(A.rowOffsets, A.rowOffsetType, r+1) - base64;
                    double rhRe = yRe[static_cast<size_t>(r)], rhIm = yIm[static_cast<size_t>(r)];
                    double dRe = 1.0, dIm = 0.0;
                    for (int64_t k = rs; k < re; ++k) {
                        int64_t c = getIdx(A.colInd, A.colIndType, k) - base64;
                        double ar, ai; getA_Z(k, ar, ai);
                        if (c > r) {
                            double pr, pi; cmul(ar, ai, yRe[static_cast<size_t>(c)], yIm[static_cast<size_t>(c)], pr, pi);
                            rhRe -= pr; rhIm -= pi;
                        } else if (c == r && !unitZ) { dRe = ar; dIm = ai; }
                    }
                    double yr, yi; cdiv(rhRe, rhIm, dRe, dIm, yr, yi);
                    yRe[static_cast<size_t>(r)] = yr; yIm[static_cast<size_t>(r)] = yi;
                }
            }
        } else {
            if (lowerZ) {
                for (int64_t r = n64-1; r >= 0; --r) {
                    int64_t rs = getIdx(A.rowOffsets, A.rowOffsetType, r)   - base64;
                    int64_t re = getIdx(A.rowOffsets, A.rowOffsetType, r+1) - base64;
                    double dRe = 1.0, dIm = 0.0;
                    if (!unitZ)
                        for (int64_t k = rs; k < re; ++k)
                            if (getIdx(A.colInd, A.colIndType, k)-base64 == r) { getA_Z(k, dRe, dIm); break; }
                    double yr, yi; cdiv(yRe[static_cast<size_t>(r)], yIm[static_cast<size_t>(r)], dRe, dIm, yr, yi);
                    yRe[static_cast<size_t>(r)] = yr; yIm[static_cast<size_t>(r)] = yi;
                    for (int64_t k = rs; k < re; ++k) {
                        int64_t c = getIdx(A.colInd, A.colIndType, k) - base64;
                        if (c < r) {
                            double ar, ai; getA_Z(k, ar, ai);
                            double pr, pi; cmul(ar, ai, yr, yi, pr, pi);
                            yRe[static_cast<size_t>(c)] -= pr; yIm[static_cast<size_t>(c)] -= pi;
                        }
                    }
                }
            } else {
                for (int64_t r = 0; r < n64; ++r) {
                    int64_t rs = getIdx(A.rowOffsets, A.rowOffsetType, r)   - base64;
                    int64_t re = getIdx(A.rowOffsets, A.rowOffsetType, r+1) - base64;
                    double dRe = 1.0, dIm = 0.0;
                    if (!unitZ)
                        for (int64_t k = rs; k < re; ++k)
                            if (getIdx(A.colInd, A.colIndType, k)-base64 == r) { getA_Z(k, dRe, dIm); break; }
                    double yr, yi; cdiv(yRe[static_cast<size_t>(r)], yIm[static_cast<size_t>(r)], dRe, dIm, yr, yi);
                    yRe[static_cast<size_t>(r)] = yr; yIm[static_cast<size_t>(r)] = yi;
                    for (int64_t k = rs; k < re; ++k) {
                        int64_t c = getIdx(A.colInd, A.colIndType, k) - base64;
                        if (c > r) {
                            double ar, ai; getA_Z(k, ar, ai);
                            double pr, pi; cmul(ar, ai, yr, yi, pr, pi);
                            yRe[static_cast<size_t>(c)] -= pr; yIm[static_cast<size_t>(c)] -= pi;
                        }
                    }
                }
            }
        }

        for (int64_t i = 0; i < n64; ++i) {
            if (isC64) {
                static_cast<double*>(Y.values)[2*i]   = yRe[static_cast<size_t>(i)];
                static_cast<double*>(Y.values)[2*i+1] = yIm[static_cast<size_t>(i)];
            } else {
                static_cast<float*>(Y.values)[2*i]   = static_cast<float>(yRe[static_cast<size_t>(i)]);
                static_cast<float*>(Y.values)[2*i+1] = static_cast<float>(yIm[static_cast<size_t>(i)]);
            }
        }
        return CUSPARSE_STATUS_SUCCESS;
    }

    if (computeType != CUDA_R_32F && computeType != CUDA_R_64F)
        return CUSPARSE_STATUS_NOT_SUPPORTED;

    int64_t n        = A.rows;
    bool isDouble    = (computeType == CUDA_R_64F);
    bool lowerTri    = (A.fillMode == CUSPARSE_FILL_MODE_LOWER);
    bool unitDiag    = (A.diagType == CUSPARSE_DIAG_TYPE_UNIT);
    bool transposed  = (opA != CUSPARSE_OPERATION_NON_TRANSPOSE);
    int  base        = (A.idxBase == CUSPARSE_INDEX_BASE_ONE) ? 1 : 0;

    double alphaD = isDouble ? *static_cast<const double*>(alpha)
                             : static_cast<double>(*static_cast<const float*>(alpha));

    auto getA = [&](int64_t i) -> double {
        return isDouble ? static_cast<const double*>(A.values)[i]
                        : static_cast<double>(static_cast<const float*>(A.values)[i]);
    };
    auto getX = [&](int64_t i) -> double {
        return isDouble ? static_cast<const double*>(X.values)[i]
                        : static_cast<double>(static_cast<const float*>(X.values)[i]);
    };
    auto getY = [&](int64_t i) -> double {
        return isDouble ? static_cast<const double*>(Y.values)[i]
                        : static_cast<double>(static_cast<const float*>(Y.values)[i]);
    };
    auto setY = [&](int64_t i, double v) {
        if (isDouble) static_cast<double*>(Y.values)[i] = v;
        else          static_cast<float*>(Y.values)[i]  = static_cast<float>(v);
    };

    // Initialise y = alpha * x
    for (int64_t i = 0; i < n; ++i) setY(i, alphaD * getX(i));

    if (!transposed) {
        if (lowerTri) {
            // Forward substitution: y[i] = (y[i] - sum A[i,j]*y[j], j<i) / A[i,i]
            for (int64_t r = 0; r < n; ++r) {
                int64_t rs = getIdx(A.rowOffsets, A.rowOffsetType, r)     - base;
                int64_t re = getIdx(A.rowOffsets, A.rowOffsetType, r + 1) - base;
                double rhs = getY(r), diag = 1.0;
                for (int64_t k = rs; k < re; ++k) {
                    int64_t c = getIdx(A.colInd, A.colIndType, k) - base;
                    if (c < r)            rhs -= getA(k) * getY(c);
                    else if (c == r && !unitDiag) diag = getA(k);
                }
                setY(r, rhs / diag);
            }
        } else {
            // Backward substitution: y[i] = (y[i] - sum A[i,j]*y[j], j>i) / A[i,i]
            for (int64_t r = n - 1; r >= 0; --r) {
                int64_t rs = getIdx(A.rowOffsets, A.rowOffsetType, r)     - base;
                int64_t re = getIdx(A.rowOffsets, A.rowOffsetType, r + 1) - base;
                double rhs = getY(r), diag = 1.0;
                for (int64_t k = rs; k < re; ++k) {
                    int64_t c = getIdx(A.colInd, A.colIndType, k) - base;
                    if (c > r)            rhs -= getA(k) * getY(c);
                    else if (c == r && !unitDiag) diag = getA(k);
                }
                setY(r, rhs / diag);
            }
        }
    } else {
        // Transposed solve — scatter approach:
        // After solving y[r], scatter A[r,j]*y[r] to all off-diagonal y[j].
        if (lowerTri) {
            // A^T is upper triangular → backward pass (r = n-1 down to 0)
            for (int64_t r = n - 1; r >= 0; --r) {
                int64_t rs = getIdx(A.rowOffsets, A.rowOffsetType, r)     - base;
                int64_t re = getIdx(A.rowOffsets, A.rowOffsetType, r + 1) - base;
                double diag = 1.0;
                if (!unitDiag)
                    for (int64_t k = rs; k < re; ++k)
                        if (getIdx(A.colInd, A.colIndType, k) - base == r) { diag = getA(k); break; }
                double yr = getY(r) / diag;
                setY(r, yr);
                for (int64_t k = rs; k < re; ++k) {
                    int64_t c = getIdx(A.colInd, A.colIndType, k) - base;
                    if (c < r) setY(c, getY(c) - getA(k) * yr);
                }
            }
        } else {
            // A^T is lower triangular → forward pass (r = 0 to n-1)
            for (int64_t r = 0; r < n; ++r) {
                int64_t rs = getIdx(A.rowOffsets, A.rowOffsetType, r)     - base;
                int64_t re = getIdx(A.rowOffsets, A.rowOffsetType, r + 1) - base;
                double diag = 1.0;
                if (!unitDiag)
                    for (int64_t k = rs; k < re; ++k)
                        if (getIdx(A.colInd, A.colIndType, k) - base == r) { diag = getA(k); break; }
                double yr = getY(r) / diag;
                setY(r, yr);
                for (int64_t k = rs; k < re; ++k) {
                    int64_t c = getIdx(A.colInd, A.colIndType, k) - base;
                    if (c > r) setY(c, getY(c) - getA(k) * yr);
                }
            }
        }
    }
    return CUSPARSE_STATUS_SUCCESS;
}

// ── cusparseSpSM: Sparse Triangular Matrix Solve (matrix RHS) ─────────────────
// Solves op(A) * X = alpha * B where B is a dense matrix.
// Strategy: column-by-column substitution using the same triangular solve math as SpSV.

cusparseStatus_t cusparseSpSM_createDescr(cusparseSpSMDescr_t *descr) {
  VGRE_HOST_ACCESS();
    if (!descr) return CUSPARSE_STATUS_INVALID_VALUE;
    std::lock_guard<std::mutex> lk(g_descrMutex);
    uintptr_t id = g_nextSpSM++;
    g_spsmDescrs[id] = {};
    *descr = reinterpret_cast<cusparseSpSMDescr_t>(id);
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t cusparseSpSM_destroyDescr(cusparseSpSMDescr_t descr) {
  VGRE_HOST_ACCESS();
    std::lock_guard<std::mutex> lk(g_descrMutex);
    g_spsmDescrs.erase(reinterpret_cast<uintptr_t>(descr));
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t cusparseSpSM_bufferSize(cusparseHandle_t /*h*/,
    cusparseOperation_t /*opA*/, cusparseOperation_t /*opX*/,
    const void * /*alpha*/, cusparseSpMatDescr_t /*matA*/,
    cusparseDnMatDescr_t /*matB*/, cusparseDnMatDescr_t /*matX*/,
    cudaDataType_t /*ct*/, cusparseSpSMAlg_t /*alg*/,
    cusparseSpSMDescr_t /*descr*/, size_t *bufferSize) {
  VGRE_HOST_ARGS(bufferSize);
    if (bufferSize) *bufferSize = 0;
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t cusparseSpSM_analysis(cusparseHandle_t /*h*/,
    cusparseOperation_t /*opA*/, cusparseOperation_t /*opX*/,
    const void * /*alpha*/, cusparseSpMatDescr_t /*matA*/,
    cusparseDnMatDescr_t /*matB*/, cusparseDnMatDescr_t /*matX*/,
    cudaDataType_t /*ct*/, cusparseSpSMAlg_t /*alg*/,
    cusparseSpSMDescr_t descr, void * /*buffer*/) {
  VGRE_HOST_ACCESS();
    std::lock_guard<std::mutex> lk(g_descrMutex);
    auto it = g_spsmDescrs.find(reinterpret_cast<uintptr_t>(descr));
    if (it != g_spsmDescrs.end()) it->second.analyzed = true;
    return CUSPARSE_STATUS_SUCCESS;
}

// Solves op(A) * X = alpha * B column-by-column using direct triangular substitution.
// matB is the source dense matrix (input RHS), matX is the output dense matrix.
cusparseStatus_t cusparseSpSM_solve(cusparseHandle_t /*h*/,
    cusparseOperation_t opA, cusparseOperation_t /*opX*/,
    const void *alpha, cusparseSpMatDescr_t matA,
    cusparseDnMatDescr_t matB, cusparseDnMatDescr_t matX,
    cudaDataType_t computeType, cusparseSpSMAlg_t /*alg*/,
    cusparseSpSMDescr_t /*descr*/) {
  VGRE_SPARSE_OPERANDS(alpha, vgre_sp::in(matA), vgre_sp::in(matB), vgre_sp::out(matX));
    std::lock_guard<std::mutex> lk(g_descrMutex);
    auto aIt = g_csrMats.find(reinterpret_cast<uintptr_t>(matA));
    auto bIt = g_dnMats.find(reinterpret_cast<uintptr_t>(matB));
    auto xIt = g_dnMats.find(reinterpret_cast<uintptr_t>(matX));
    if (aIt == g_csrMats.end() || bIt == g_dnMats.end() || xIt == g_dnMats.end())
        return CUSPARSE_STATUS_INVALID_VALUE;
    const CsrMat &A = aIt->second;
    const DnMat  &B = bIt->second;
    DnMat        &X = xIt->second;
    if (!A.rowOffsets || !A.colInd || !A.values || !B.values || !X.values)
        return CUSPARSE_STATUS_INVALID_VALUE;

    // Complex types: column-by-column solve with full complex arithmetic (matches SpSV complex path).
    if (computeType == CUDA_C_32F || computeType == CUDA_C_64F) {
        bool isC64 = (computeType == CUDA_C_64F);
        double alphaRe = isC64 ? static_cast<const double*>(alpha)[0]
                               : static_cast<double>(static_cast<const float*>(alpha)[0]);
        double alphaIm = isC64 ? static_cast<const double*>(alpha)[1]
                               : static_cast<double>(static_cast<const float*>(alpha)[1]);
        int64_t n64   = A.rows;
        int64_t nCols = B.cols;
        bool lowerZ  = (A.fillMode == CUSPARSE_FILL_MODE_LOWER);
        bool unitZ   = (A.diagType == CUSPARSE_DIAG_TYPE_UNIT);
        bool transpZ = (opA != CUSPARSE_OPERATION_NON_TRANSPOSE);
        bool conjugZ = (opA == CUSPARSE_OPERATION_CONJUGATE_TRANSPOSE);
        int  base64  = (A.idxBase == CUSPARSE_INDEX_BASE_ONE) ? 1 : 0;

        auto getAZ = [&](int64_t k, double &ar, double &ai) {
            if (isC64) { ar = static_cast<const double*>(A.values)[2*k]; ai = static_cast<const double*>(A.values)[2*k+1]; }
            else       { ar = static_cast<const float* >(A.values)[2*k]; ai = static_cast<const float* >(A.values)[2*k+1]; }
            if (conjugZ) ai = -ai;
        };
        auto cmul = [](double ar, double ai, double br, double bi, double &cr, double &ci) {
            cr = ar*br - ai*bi; ci = ar*bi + ai*br;
        };
        auto cdiv = [](double ar, double ai, double br, double bi, double &cr, double &ci) {
            double d = br*br + bi*bi; if (d == 0.0) d = 1e-300;
            cr = (ar*br + ai*bi)/d; ci = (ai*br - ar*bi)/d;
        };

        std::vector<double> colRe(static_cast<size_t>(n64)), colIm(static_cast<size_t>(n64));

        for (int64_t j = 0; j < nCols; ++j) {
            for (int64_t i = 0; i < n64; ++i) {
                int64_t idx = (B.order == CUSPARSE_ORDER_COL) ? i + j * B.ld : i * B.ld + j;
                double bre, bim;
                if (isC64) { bre = static_cast<const double*>(B.values)[2*idx]; bim = static_cast<const double*>(B.values)[2*idx+1]; }
                else       { bre = static_cast<const float* >(B.values)[2*idx]; bim = static_cast<const float* >(B.values)[2*idx+1]; }
                double pr, pi; cmul(alphaRe, alphaIm, bre, bim, pr, pi);
                colRe[static_cast<size_t>(i)] = pr; colIm[static_cast<size_t>(i)] = pi;
            }

            if (!transpZ) {
                if (lowerZ) {
                    for (int64_t r = 0; r < n64; ++r) {
                        int64_t rs = getIdx(A.rowOffsets, A.rowOffsetType, r)   - base64;
                        int64_t re = getIdx(A.rowOffsets, A.rowOffsetType, r+1) - base64;
                        double rhRe = colRe[static_cast<size_t>(r)], rhIm = colIm[static_cast<size_t>(r)];
                        double dRe = 1.0, dIm = 0.0;
                        for (int64_t k = rs; k < re; ++k) {
                            int64_t c = getIdx(A.colInd, A.colIndType, k) - base64;
                            double ar, ai; getAZ(k, ar, ai);
                            if (c < r) { double pr, pi; cmul(ar,ai,colRe[static_cast<size_t>(c)],colIm[static_cast<size_t>(c)],pr,pi); rhRe-=pr; rhIm-=pi; }
                            else if (c == r && !unitZ) { dRe = ar; dIm = ai; }
                        }
                        double yr, yi; cdiv(rhRe, rhIm, dRe, dIm, yr, yi);
                        colRe[static_cast<size_t>(r)] = yr; colIm[static_cast<size_t>(r)] = yi;
                    }
                } else {
                    for (int64_t r = n64-1; r >= 0; --r) {
                        int64_t rs = getIdx(A.rowOffsets, A.rowOffsetType, r)   - base64;
                        int64_t re = getIdx(A.rowOffsets, A.rowOffsetType, r+1) - base64;
                        double rhRe = colRe[static_cast<size_t>(r)], rhIm = colIm[static_cast<size_t>(r)];
                        double dRe = 1.0, dIm = 0.0;
                        for (int64_t k = rs; k < re; ++k) {
                            int64_t c = getIdx(A.colInd, A.colIndType, k) - base64;
                            double ar, ai; getAZ(k, ar, ai);
                            if (c > r) { double pr, pi; cmul(ar,ai,colRe[static_cast<size_t>(c)],colIm[static_cast<size_t>(c)],pr,pi); rhRe-=pr; rhIm-=pi; }
                            else if (c == r && !unitZ) { dRe = ar; dIm = ai; }
                        }
                        double yr, yi; cdiv(rhRe, rhIm, dRe, dIm, yr, yi);
                        colRe[static_cast<size_t>(r)] = yr; colIm[static_cast<size_t>(r)] = yi;
                    }
                }
            } else {
                if (lowerZ) {
                    for (int64_t r = n64-1; r >= 0; --r) {
                        int64_t rs = getIdx(A.rowOffsets, A.rowOffsetType, r)   - base64;
                        int64_t re = getIdx(A.rowOffsets, A.rowOffsetType, r+1) - base64;
                        double dRe = 1.0, dIm = 0.0;
                        if (!unitZ) for (int64_t k=rs; k<re; ++k) if (getIdx(A.colInd,A.colIndType,k)-base64==r) { getAZ(k,dRe,dIm); break; }
                        double yr, yi; cdiv(colRe[static_cast<size_t>(r)], colIm[static_cast<size_t>(r)], dRe, dIm, yr, yi);
                        colRe[static_cast<size_t>(r)] = yr; colIm[static_cast<size_t>(r)] = yi;
                        for (int64_t k = rs; k < re; ++k) {
                            int64_t c = getIdx(A.colInd, A.colIndType, k) - base64;
                            if (c < r) { double ar, ai; getAZ(k,ar,ai); double pr,pi; cmul(ar,ai,yr,yi,pr,pi); colRe[static_cast<size_t>(c)]-=pr; colIm[static_cast<size_t>(c)]-=pi; }
                        }
                    }
                } else {
                    for (int64_t r = 0; r < n64; ++r) {
                        int64_t rs = getIdx(A.rowOffsets, A.rowOffsetType, r)   - base64;
                        int64_t re = getIdx(A.rowOffsets, A.rowOffsetType, r+1) - base64;
                        double dRe = 1.0, dIm = 0.0;
                        if (!unitZ) for (int64_t k=rs; k<re; ++k) if (getIdx(A.colInd,A.colIndType,k)-base64==r) { getAZ(k,dRe,dIm); break; }
                        double yr, yi; cdiv(colRe[static_cast<size_t>(r)], colIm[static_cast<size_t>(r)], dRe, dIm, yr, yi);
                        colRe[static_cast<size_t>(r)] = yr; colIm[static_cast<size_t>(r)] = yi;
                        for (int64_t k = rs; k < re; ++k) {
                            int64_t c = getIdx(A.colInd, A.colIndType, k) - base64;
                            if (c > r) { double ar, ai; getAZ(k,ar,ai); double pr,pi; cmul(ar,ai,yr,yi,pr,pi); colRe[static_cast<size_t>(c)]-=pr; colIm[static_cast<size_t>(c)]-=pi; }
                        }
                    }
                }
            }

            for (int64_t i = 0; i < n64; ++i) {
                int64_t idx = (X.order == CUSPARSE_ORDER_COL) ? i + j * X.ld : i * X.ld + j;
                if (isC64) {
                    static_cast<double*>(X.values)[2*idx]   = colRe[static_cast<size_t>(i)];
                    static_cast<double*>(X.values)[2*idx+1] = colIm[static_cast<size_t>(i)];
                } else {
                    static_cast<float*>(X.values)[2*idx]   = static_cast<float>(colRe[static_cast<size_t>(i)]);
                    static_cast<float*>(X.values)[2*idx+1] = static_cast<float>(colIm[static_cast<size_t>(i)]);
                }
            }
        }
        return CUSPARSE_STATUS_SUCCESS;
    }

    // FP16 / BF16: widen matrix values to float, solve column-by-column, narrow back.
    // Mirrors the same widening strategy used in cusparseSpSV_solve above.
    if (computeType == CUDA_R_16F || computeType == CUDA_R_16BF) {
        bool isFP16 = (computeType == CUDA_R_16F);
        auto h2f = [](uint16_t h) -> float {
            uint32_t bits = (static_cast<uint32_t>(h & 0x8000) << 16) |
                ((static_cast<uint32_t>((h >> 10) & 0x1f) == 0 ? 0 :
                  (static_cast<uint32_t>((h >> 10) & 0x1f) + 112u)) << 23) |
                (static_cast<uint32_t>(h & 0x3ff) << 13);
            float f; memcpy(&f, &bits, 4); return f;
        };
        auto bf2f = [](uint16_t h) -> float {
            uint32_t bits = static_cast<uint32_t>(h) << 16;
            float f; memcpy(&f, &bits, 4); return f;
        };
        auto toF = [&](uint16_t h) -> float { return isFP16 ? h2f(h) : bf2f(h); };
        auto f2h = [](float f) -> uint16_t {
            uint32_t bits; memcpy(&bits, &f, 4);
            uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000);
            int exp = static_cast<int>((bits >> 23) & 0xff) - 127 + 15;
            if (exp <= 0) return sign;
            if (exp >= 31) return sign | 0x7c00u;
            return static_cast<uint16_t>(sign | (static_cast<uint16_t>(exp) << 10) | ((bits >> 13) & 0x3ff));
        };
        auto f2bf = [](float f) -> uint16_t {
            uint32_t bits; memcpy(&bits, &f, 4); return static_cast<uint16_t>(bits >> 16);
        };
        auto fromF = [&](float f) -> uint16_t { return isFP16 ? f2h(f) : f2bf(f); };

        float alphaF = toF(*static_cast<const uint16_t*>(alpha));
        int64_t n64  = A.rows;
        int64_t nCols = B.cols;
        bool lowerTri  = (A.fillMode == CUSPARSE_FILL_MODE_LOWER);
        bool unitDiag  = (A.diagType == CUSPARSE_DIAG_TYPE_UNIT);
        bool transposed = (opA != CUSPARSE_OPERATION_NON_TRANSPOSE);
        int  base = (A.idxBase == CUSPARSE_INDEX_BASE_ONE) ? 1 : 0;

        // Widen A values
        std::vector<float> aF(static_cast<size_t>(A.nnz));
        if (A.valueType == CUDA_R_16F || A.valueType == CUDA_R_16BF) {
            bool aFP16 = (A.valueType == CUDA_R_16F);
            const uint16_t *aH = static_cast<const uint16_t*>(A.values);
            for (int64_t k = 0; k < A.nnz; ++k)
                aF[static_cast<size_t>(k)] = aFP16 ? h2f(aH[k]) : bf2f(aH[k]);
        } else if (A.valueType == CUDA_R_32F) {
            memcpy(aF.data(), A.values, static_cast<size_t>(A.nnz) * sizeof(float));
        }

        auto getA2 = [&](int64_t k) -> double { return static_cast<double>(aF[static_cast<size_t>(k)]); };

        std::vector<float> col(static_cast<size_t>(n64));

        for (int64_t j = 0; j < nCols; ++j) {
            // Load column j of B, apply alpha, into working vector
            for (int64_t i = 0; i < n64; ++i) {
                int64_t bIdx = (B.order == CUSPARSE_ORDER_COL) ? i + j * B.ld : i * B.ld + j;
                float bVal = toF(static_cast<const uint16_t*>(B.values)[bIdx]);
                col[static_cast<size_t>(i)] = alphaF * bVal;
            }

            if (!transposed) {
                if (lowerTri) {
                    for (int64_t r = 0; r < n64; ++r) {
                        int64_t rs = getIdx(A.rowOffsets, A.rowOffsetType, r)     - base;
                        int64_t re = getIdx(A.rowOffsets, A.rowOffsetType, r + 1) - base;
                        double diag = 1.0;
                        if (!unitDiag)
                            for (int64_t k = rs; k < re; ++k)
                                if (getIdx(A.colInd, A.colIndType, k) - base == r) { diag = getA2(k); break; }
                        double yr = static_cast<double>(col[static_cast<size_t>(r)]);
                        for (int64_t k = rs; k < re; ++k) {
                            int64_t c = getIdx(A.colInd, A.colIndType, k) - base;
                            if (c < r) yr -= getA2(k) * static_cast<double>(col[static_cast<size_t>(c)]);
                        }
                        col[static_cast<size_t>(r)] = static_cast<float>(yr / diag);
                    }
                } else {
                    for (int64_t r = n64 - 1; r >= 0; --r) {
                        int64_t rs = getIdx(A.rowOffsets, A.rowOffsetType, r)     - base;
                        int64_t re = getIdx(A.rowOffsets, A.rowOffsetType, r + 1) - base;
                        double diag = 1.0;
                        if (!unitDiag)
                            for (int64_t k = rs; k < re; ++k)
                                if (getIdx(A.colInd, A.colIndType, k) - base == r) { diag = getA2(k); break; }
                        double yr = static_cast<double>(col[static_cast<size_t>(r)]);
                        for (int64_t k = rs; k < re; ++k) {
                            int64_t c = getIdx(A.colInd, A.colIndType, k) - base;
                            if (c > r) yr -= getA2(k) * static_cast<double>(col[static_cast<size_t>(c)]);
                        }
                        col[static_cast<size_t>(r)] = static_cast<float>(yr / diag);
                    }
                }
            } else {
                // Transposed: scatter-based
                if (!lowerTri) {
                    for (int64_t r = n64 - 1; r >= 0; --r) {
                        int64_t rs = getIdx(A.rowOffsets, A.rowOffsetType, r)     - base;
                        int64_t re = getIdx(A.rowOffsets, A.rowOffsetType, r + 1) - base;
                        double diag = 1.0;
                        if (!unitDiag)
                            for (int64_t k = rs; k < re; ++k)
                                if (getIdx(A.colInd, A.colIndType, k) - base == r) { diag = getA2(k); break; }
                        double yr = static_cast<double>(col[static_cast<size_t>(r)]) / diag;
                        col[static_cast<size_t>(r)] = static_cast<float>(yr);
                        for (int64_t k = rs; k < re; ++k) {
                            int64_t c = getIdx(A.colInd, A.colIndType, k) - base;
                            if (c < r) col[static_cast<size_t>(c)] -= static_cast<float>(getA2(k) * yr);
                        }
                    }
                } else {
                    for (int64_t r = 0; r < n64; ++r) {
                        int64_t rs = getIdx(A.rowOffsets, A.rowOffsetType, r)     - base;
                        int64_t re = getIdx(A.rowOffsets, A.rowOffsetType, r + 1) - base;
                        double diag = 1.0;
                        if (!unitDiag)
                            for (int64_t k = rs; k < re; ++k)
                                if (getIdx(A.colInd, A.colIndType, k) - base == r) { diag = getA2(k); break; }
                        double yr = static_cast<double>(col[static_cast<size_t>(r)]) / diag;
                        col[static_cast<size_t>(r)] = static_cast<float>(yr);
                        for (int64_t k = rs; k < re; ++k) {
                            int64_t c = getIdx(A.colInd, A.colIndType, k) - base;
                            if (c > r) col[static_cast<size_t>(c)] -= static_cast<float>(getA2(k) * yr);
                        }
                    }
                }
            }

            // Narrow and write column j of X
            for (int64_t i = 0; i < n64; ++i) {
                int64_t xIdx = (X.order == CUSPARSE_ORDER_COL) ? i + j * X.ld : i * X.ld + j;
                static_cast<uint16_t*>(X.values)[xIdx] = fromF(col[static_cast<size_t>(i)]);
            }
        }
        return CUSPARSE_STATUS_SUCCESS;
    }

    if (computeType != CUDA_R_32F && computeType != CUDA_R_64F)
        return CUSPARSE_STATUS_NOT_SUPPORTED;

    int64_t n        = A.rows;
    int64_t numCols  = B.cols;
    bool    isDouble = (computeType == CUDA_R_64F);
    bool    lowerTri = (A.fillMode == CUSPARSE_FILL_MODE_LOWER);
    bool    unitDiag = (A.diagType == CUSPARSE_DIAG_TYPE_UNIT);
    bool    transposed = (opA != CUSPARSE_OPERATION_NON_TRANSPOSE);
    int     base     = (A.idxBase == CUSPARSE_INDEX_BASE_ONE) ? 1 : 0;
    double  alphaD   = isDouble ? *static_cast<const double*>(alpha)
                                : static_cast<double>(*static_cast<const float*>(alpha));

    auto getA = [&](int64_t i) -> double {
        return isDouble ? static_cast<const double*>(A.values)[i]
                        : static_cast<double>(static_cast<const float*>(A.values)[i]);
    };

    // Process each column of B independently
    std::vector<double> col(static_cast<size_t>(n));
    for (int64_t j = 0; j < numCols; ++j) {
        // Load column j of B (col-major ld = B.ld, row-major ld = B.ld)
        for (int64_t i = 0; i < n; ++i) {
            int64_t idx = (B.order == CUSPARSE_ORDER_COL) ? i + j * B.ld : i * B.ld + j;
            col[static_cast<size_t>(i)] = isDouble
                ? static_cast<const double*>(B.values)[idx]
                : static_cast<double>(static_cast<const float*>(B.values)[idx]);
            col[static_cast<size_t>(i)] *= alphaD;
        }

        // Triangular substitution on col[]
        if (!transposed) {
            if (lowerTri) {
                for (int64_t r = 0; r < n; ++r) {
                    int64_t rs = getIdx(A.rowOffsets, A.rowOffsetType, r)     - base;
                    int64_t re = getIdx(A.rowOffsets, A.rowOffsetType, r + 1) - base;
                    double rhs = col[static_cast<size_t>(r)], diag = 1.0;
                    for (int64_t k = rs; k < re; ++k) {
                        int64_t c = getIdx(A.colInd, A.colIndType, k) - base;
                        if (c < r)            rhs -= getA(k) * col[static_cast<size_t>(c)];
                        else if (c == r && !unitDiag) diag = getA(k);
                    }
                    col[static_cast<size_t>(r)] = rhs / diag;
                }
            } else {
                for (int64_t r = n - 1; r >= 0; --r) {
                    int64_t rs = getIdx(A.rowOffsets, A.rowOffsetType, r)     - base;
                    int64_t re = getIdx(A.rowOffsets, A.rowOffsetType, r + 1) - base;
                    double rhs = col[static_cast<size_t>(r)], diag = 1.0;
                    for (int64_t k = rs; k < re; ++k) {
                        int64_t c = getIdx(A.colInd, A.colIndType, k) - base;
                        if (c > r)            rhs -= getA(k) * col[static_cast<size_t>(c)];
                        else if (c == r && !unitDiag) diag = getA(k);
                    }
                    col[static_cast<size_t>(r)] = rhs / diag;
                }
            }
        } else {
            if (lowerTri) {
                for (int64_t r = n - 1; r >= 0; --r) {
                    int64_t rs = getIdx(A.rowOffsets, A.rowOffsetType, r)     - base;
                    int64_t re = getIdx(A.rowOffsets, A.rowOffsetType, r + 1) - base;
                    double diag = 1.0;
                    if (!unitDiag)
                        for (int64_t k = rs; k < re; ++k)
                            if (getIdx(A.colInd, A.colIndType, k) - base == r) { diag = getA(k); break; }
                    double yr = col[static_cast<size_t>(r)] / diag;
                    col[static_cast<size_t>(r)] = yr;
                    for (int64_t k = rs; k < re; ++k) {
                        int64_t c = getIdx(A.colInd, A.colIndType, k) - base;
                        if (c < r) col[static_cast<size_t>(c)] -= getA(k) * yr;
                    }
                }
            } else {
                for (int64_t r = 0; r < n; ++r) {
                    int64_t rs = getIdx(A.rowOffsets, A.rowOffsetType, r)     - base;
                    int64_t re = getIdx(A.rowOffsets, A.rowOffsetType, r + 1) - base;
                    double diag = 1.0;
                    if (!unitDiag)
                        for (int64_t k = rs; k < re; ++k)
                            if (getIdx(A.colInd, A.colIndType, k) - base == r) { diag = getA(k); break; }
                    double yr = col[static_cast<size_t>(r)] / diag;
                    col[static_cast<size_t>(r)] = yr;
                    for (int64_t k = rs; k < re; ++k) {
                        int64_t c = getIdx(A.colInd, A.colIndType, k) - base;
                        if (c > r) col[static_cast<size_t>(c)] -= getA(k) * yr;
                    }
                }
            }
        }

        // Write solved column j to X
        for (int64_t i = 0; i < n; ++i) {
            int64_t idx = (X.order == CUSPARSE_ORDER_COL) ? i + j * X.ld : i * X.ld + j;
            if (isDouble) static_cast<double*>(X.values)[idx] = col[static_cast<size_t>(i)];
            else          static_cast<float* >(X.values)[idx] = static_cast<float>(col[static_cast<size_t>(i)]);
        }
    }
    return CUSPARSE_STATUS_SUCCESS;
}

} // extern "C"
