// cuSolverRF on NVIDIA's signatures (cusolverRf.h): LU re-factorization of matrices sharing
// one sparsity pattern, pivoting and fill-reducing reordering. Setup takes A, the triangular
// factors L and U of the first matrix and the permutations P, Q with M = A(P, Q) = L * U
// (M(i, j) = A(P[i], Q[j])); the factors' pattern must hold A(P, Q) and be closed under the
// fill of an LU factorization without pivoting, so every later matrix factors in it. Analyze
// builds the level schedule of the rows (a row depends on the rows its L part names; rows of
// one level are independent); Refactor runs the row-oriented (IKJ) elimination over that
// schedule on the fixed pattern — unit lower factor (Doolittle) for the *_L unit diagonals,
// unit upper factor (Crout) for the *_U ones; Solve applies z = f(P), L U y = z, x(Q) = y.
// A pivot with |pivot| <= zero is a zero pivot: replaced by `boost` when boost > 0 (reported
// by GetNumericBoostReport), else CUSOLVER_STATUS_ZERO_PIVOT. Matrices are 0-based; the
// matrix format (CSR / CSC) applies to Setup, ResetValues and the Extract calls; the unit
// diagonal setting says whether the unit factor's diagonal is stored in Setup's and
// ExtractSplitFactorsHost's factors. The batched calls run the same on each matrix of a batch
// (CSR only, as documented); BatchZeroPivot reports each matrix's first zero pivot.
// The factorization / solve algorithm choices change nothing numerically; their documented
// compatible combinations are enforced. A call on a handle not yet in the state it needs
// (setup / analyzed / refactored, or batched vs single) returns CUSOLVER_STATUS_NOT_INITIALIZED.

#include "vgre/api/library_call.h"
#include "vgre/core/device_residency.h"
#include "vgre/api/cusolver_shim.h"
#include "vgre/api/cuda_interceptor.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

namespace {
enum Stage { kEmpty = 0, kSetup = 1, kAnalyzed = 2, kFactored = 3 };
}

struct cusolverRfCommon {
    cusolverRfMatrixFormat_t format = CUSOLVERRF_MATRIX_FORMAT_CSR;
    cusolverRfUnitDiagonal_t diag = CUSOLVERRF_UNIT_DIAGONAL_STORED_L;
    double zero = 0.0, boost = 0.0;
    cusolverRfNumericBoostReport_t report = CUSOLVERRF_NUMERIC_BOOST_NOT_USED;
    cusolverRfResetValuesFastMode_t fastMode = CUSOLVERRF_RESET_VALUES_FAST_MODE_OFF;
    cusolverRfFactorization_t factAlg = CUSOLVERRF_FACTORIZATION_ALG0;
    cusolverRfTriangularSolve_t solveAlg = CUSOLVERRF_TRIANGULAR_SOLVE_ALG1;

    int stage = kEmpty;
    bool batched = false;
    int n = 0, nnzA = 0;
    std::vector<int> P, Q;
    std::vector<int> aPtr, aIdx;          // A's pattern as given (in the format at setup)
    std::vector<int> aToM;                // input position of A's k-th value -> position in M
    std::vector<int> mRp, mCi, mDiag;     // M = strict L + diagonal + strict U, CSR, sorted
    std::vector<std::vector<double>> aVal, mVal;   // per matrix of the batch
    std::vector<int> order;               // rows by level (Analyze)
    std::vector<int> position;            // per matrix: first zero pivot or -1
    bool unitL = true;                    // the unit diagonal belongs to L (Doolittle)
    // AccessBundledFactorsDevice's copies (device memory owned by the handle)
    int* dMp = nullptr;
    int* dMi = nullptr;
    double* dMx = nullptr;
};

namespace {
using Handle = cusolverRfHandle_t;

bool unitLower(cusolverRfUnitDiagonal_t d) {
    return d == CUSOLVERRF_UNIT_DIAGONAL_STORED_L || d == CUSOLVERRF_UNIT_DIAGONAL_ASSUMED_L;
}
bool unitStored(cusolverRfUnitDiagonal_t d) {
    return d == CUSOLVERRF_UNIT_DIAGONAL_STORED_L || d == CUSOLVERRF_UNIT_DIAGONAL_STORED_U;
}
// the documented compatible factorization / triangular-solve algorithm pairs
bool compatibleAlgs(cusolverRfFactorization_t f, cusolverRfTriangularSolve_t s) {
    if (f == CUSOLVERRF_FACTORIZATION_ALG0) return s == CUSOLVERRF_TRIANGULAR_SOLVE_ALG1;
    if (f == CUSOLVERRF_FACTORIZATION_ALG1 || f == CUSOLVERRF_FACTORIZATION_ALG2)
        return s == CUSOLVERRF_TRIANGULAR_SOLVE_ALG2 || s == CUSOLVERRF_TRIANGULAR_SOLVE_ALG3;
    return false;
}

// A compressed n x n matrix in either format, as CSR: rp / ci sorted, src[k] = the input
// position of CSR entry k. False on an inconsistent or duplicated pattern.
bool toCsr(int n, int nnz, const int* ptr, const int* idx, bool csc, std::vector<int>& rp, std::vector<int>& ci,
           std::vector<int>& src) {
    if (n <= 0 || nnz < 0 || !ptr || (nnz > 0 && !idx)) return false;
    if (ptr[0] != 0 || ptr[n] != nnz) return false;
    std::vector<int> row(static_cast<size_t>(nnz)), col(static_cast<size_t>(nnz));
    for (int o = 0; o < n; ++o) {
        if (ptr[o + 1] < ptr[o]) return false;
        for (int k = ptr[o]; k < ptr[o + 1]; ++k) {
            if (idx[k] < 0 || idx[k] >= n) return false;
            row[static_cast<size_t>(k)] = csc ? idx[k] : o;
            col[static_cast<size_t>(k)] = csc ? o : idx[k];
        }
    }
    src.resize(static_cast<size_t>(nnz));
    std::iota(src.begin(), src.end(), 0);
    std::stable_sort(src.begin(), src.end(), [&](int a, int b) {
        return row[static_cast<size_t>(a)] != row[static_cast<size_t>(b)] ? row[static_cast<size_t>(a)] < row[static_cast<size_t>(b)]
                                                                           : col[static_cast<size_t>(a)] < col[static_cast<size_t>(b)];
    });
    rp.assign(static_cast<size_t>(n) + 1, 0);
    ci.resize(static_cast<size_t>(nnz));
    for (int k = 0; k < nnz; ++k) {
        const int s = src[static_cast<size_t>(k)];
        ++rp[static_cast<size_t>(row[static_cast<size_t>(s)]) + 1];
        ci[static_cast<size_t>(k)] = col[static_cast<size_t>(s)];
        if (k > 0 && row[static_cast<size_t>(s)] == row[static_cast<size_t>(src[static_cast<size_t>(k) - 1])] &&
            ci[static_cast<size_t>(k)] == ci[static_cast<size_t>(k) - 1])
            return false;   // duplicate entry
    }
    for (int r = 0; r < n; ++r) rp[static_cast<size_t>(r) + 1] += rp[static_cast<size_t>(r)];
    return true;
}

bool isPermutation(int n, const int* p) {
    if (!p) return false;
    std::vector<char> seen(static_cast<size_t>(n), 0);
    for (int i = 0; i < n; ++i) {
        if (p[i] < 0 || p[i] >= n || seen[static_cast<size_t>(p[i])]) return false;
        seen[static_cast<size_t>(p[i])] = 1;
    }
    return true;
}

// position of (i, j) in M, or -1
int findM(const cusolverRfCommon& h, int i, int j) {
    const auto b = h.mCi.begin() + h.mRp[static_cast<size_t>(i)], e = h.mCi.begin() + h.mRp[static_cast<size_t>(i) + 1];
    const auto it = std::lower_bound(b, e, j);
    return it != e && *it == j ? static_cast<int>(it - h.mCi.begin()) : -1;
}

// Setup shared by the single and batched calls: the pattern of M from L and U, its checks
// (triangular, the unit diagonal setting, A(P, Q) inside, closed under fill), M's values from
// the factors and A's values for each matrix.
cusolverStatus_t setup(Handle h, int batch, int n, int nnzA, const int* aPtr, const int* aIdx, const double* const* aVals,
                       int nnzL, const int* lPtr, const int* lIdx, const double* lVal, int nnzU, const int* uPtr,
                       const int* uIdx, const double* uVal, const int* P, const int* Q) {
    if (!h) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (n <= 0 || nnzA <= 0 || nnzL < 0 || nnzU < 0 || batch <= 0) return CUSOLVER_STATUS_INVALID_VALUE;
    if (!aVals || !lVal || !uVal || !isPermutation(n, P) || !isPermutation(n, Q)) return CUSOLVER_STATUS_INVALID_VALUE;
    for (int b = 0; b < batch; ++b)
        if (!aVals[b]) return CUSOLVER_STATUS_INVALID_VALUE;
    const bool csc = h->format == CUSOLVERRF_MATRIX_FORMAT_CSC;
    std::vector<int> arp, aci, asrc, lrp, lci, lsrc, urp, uci, usrc;
    if (!toCsr(n, nnzA, aPtr, aIdx, csc, arp, aci, asrc) || !toCsr(n, nnzL, lPtr, lIdx, csc, lrp, lci, lsrc) ||
        !toCsr(n, nnzU, uPtr, uIdx, csc, urp, uci, usrc))
        return CUSOLVER_STATUS_INVALID_VALUE;
    const bool unitL = unitLower(h->diag), stored = unitStored(h->diag);
    // L lower and U upper; the unit factor's diagonal present iff stored, the other's always
    for (int i = 0; i < n; ++i) {
        bool lDiag = false, uDiag = false;
        for (int k = lrp[static_cast<size_t>(i)]; k < lrp[static_cast<size_t>(i) + 1]; ++k) {
            if (lci[static_cast<size_t>(k)] > i) return CUSOLVER_STATUS_INVALID_VALUE;
            lDiag |= lci[static_cast<size_t>(k)] == i;
        }
        for (int k = urp[static_cast<size_t>(i)]; k < urp[static_cast<size_t>(i) + 1]; ++k) {
            if (uci[static_cast<size_t>(k)] < i) return CUSOLVER_STATUS_INVALID_VALUE;
            uDiag |= uci[static_cast<size_t>(k)] == i;
        }
        if (lDiag != (unitL ? stored : true) || uDiag != (unitL ? true : stored)) return CUSOLVER_STATUS_INVALID_VALUE;
    }
    // M's pattern: each row is L's strict part, the diagonal, U's strict part (all sorted)
    std::vector<int> mrp(static_cast<size_t>(n) + 1, 0), mci, mdiag(static_cast<size_t>(n));
    std::vector<double> m0;
    for (int i = 0; i < n; ++i) {
        double d = 0;
        for (int k = lrp[static_cast<size_t>(i)]; k < lrp[static_cast<size_t>(i) + 1]; ++k) {
            const double v = lVal[lsrc[static_cast<size_t>(k)]];
            if (lci[static_cast<size_t>(k)] < i) { mci.push_back(lci[static_cast<size_t>(k)]); m0.push_back(v); }
            else if (!unitL) d = v;
        }
        mdiag[static_cast<size_t>(i)] = static_cast<int>(mci.size());
        for (int k = urp[static_cast<size_t>(i)]; k < urp[static_cast<size_t>(i) + 1]; ++k)
            if (uci[static_cast<size_t>(k)] == i && unitL) d = uVal[usrc[static_cast<size_t>(k)]];
        mci.push_back(i);
        m0.push_back(d);
        for (int k = urp[static_cast<size_t>(i)]; k < urp[static_cast<size_t>(i) + 1]; ++k)
            if (uci[static_cast<size_t>(k)] > i) { mci.push_back(uci[static_cast<size_t>(k)]); m0.push_back(uVal[usrc[static_cast<size_t>(k)]]); }
        mrp[static_cast<size_t>(i) + 1] = static_cast<int>(mci.size());
    }
    // closed under fill: row i's L entry k brings in U's row k
    std::vector<char> in(static_cast<size_t>(n), 0);
    for (int i = 0; i < n; ++i) {
        for (int k = mrp[static_cast<size_t>(i)]; k < mrp[static_cast<size_t>(i) + 1]; ++k) in[static_cast<size_t>(mci[static_cast<size_t>(k)])] = 1;
        for (int k = mrp[static_cast<size_t>(i)]; k < mdiag[static_cast<size_t>(i)]; ++k) {
            const int r = mci[static_cast<size_t>(k)];
            for (int t = mdiag[static_cast<size_t>(r)] + 1; t < mrp[static_cast<size_t>(r) + 1]; ++t)
                if (!in[static_cast<size_t>(mci[static_cast<size_t>(t)])]) return CUSOLVER_STATUS_INVALID_VALUE;
        }
        for (int k = mrp[static_cast<size_t>(i)]; k < mrp[static_cast<size_t>(i) + 1]; ++k) in[static_cast<size_t>(mci[static_cast<size_t>(k)])] = 0;
    }
    cusolverRfCommon& s = *h;
    s.n = n;
    s.nnzA = nnzA;
    s.P.assign(P, P + n);
    s.Q.assign(Q, Q + n);
    s.aPtr.assign(aPtr, aPtr + n + 1);
    s.aIdx.assign(aIdx, aIdx + nnzA);
    s.mRp = std::move(mrp);
    s.mCi = std::move(mci);
    s.mDiag = std::move(mdiag);
    s.unitL = unitL;
    // A(P, Q) inside M: input position of A's value -> position in M
    std::vector<int> pinv(static_cast<size_t>(n)), qinv(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) { pinv[static_cast<size_t>(P[i])] = i; qinv[static_cast<size_t>(Q[i])] = i; }
    s.aToM.assign(static_cast<size_t>(nnzA), -1);
    for (int r = 0; r < n; ++r)
        for (int k = arp[static_cast<size_t>(r)]; k < arp[static_cast<size_t>(r) + 1]; ++k) {
            const int pos = findM(s, pinv[static_cast<size_t>(r)], qinv[static_cast<size_t>(aci[static_cast<size_t>(k)])]);
            if (pos < 0) { s.stage = kEmpty; return CUSOLVER_STATUS_INVALID_VALUE; }
            s.aToM[static_cast<size_t>(asrc[static_cast<size_t>(k)])] = pos;
        }
    s.aVal.assign(static_cast<size_t>(batch), {});
    s.mVal.assign(static_cast<size_t>(batch), m0);
    for (int b = 0; b < batch; ++b) s.aVal[static_cast<size_t>(b)].assign(aVals[b], aVals[b] + nnzA);
    s.position.assign(static_cast<size_t>(batch), -1);
    s.order.clear();
    s.stage = kSetup;
    return CUSOLVER_STATUS_SUCCESS;
}

// the level schedule: level(i) = 1 + the largest level among the rows i's L part names
void analyze(cusolverRfCommon& h) {
    const int n = h.n;
    std::vector<int> level(static_cast<size_t>(n), 0);
    int top = 0;
    for (int i = 0; i < n; ++i) {
        int l = 0;
        for (int k = h.mRp[static_cast<size_t>(i)]; k < h.mDiag[static_cast<size_t>(i)]; ++k)
            l = std::max(l, level[static_cast<size_t>(h.mCi[static_cast<size_t>(k)])] + 1);
        level[static_cast<size_t>(i)] = l;
        top = std::max(top, l);
    }
    std::vector<int> count(static_cast<size_t>(top) + 2, 0);
    for (int i = 0; i < n; ++i) ++count[static_cast<size_t>(level[static_cast<size_t>(i)]) + 1];
    for (int l = 0; l <= top; ++l) count[static_cast<size_t>(l) + 1] += count[static_cast<size_t>(l)];
    h.order.assign(static_cast<size_t>(n), 0);
    for (int i = 0; i < n; ++i) h.order[static_cast<size_t>(count[static_cast<size_t>(level[static_cast<size_t>(i)])]++)] = i;
}

// zero-pivot test and boost; false when the pivot stays zero
bool pivot(cusolverRfCommon& h, double& d) {
    if (!(std::fabs(d) <= h.zero)) return true;
    if (h.boost > 0) {
        d = h.boost;
        h.report = CUSOLVERRF_NUMERIC_BOOST_USED;
        return true;
    }
    return false;
}

// M = A(P, Q) on the fixed pattern, then the elimination row by row in level order.
// Returns the first row with a zero pivot, or -1.
int refactor(cusolverRfCommon& h, int b) {
    const int n = h.n;
    std::vector<double>& m = h.mVal[static_cast<size_t>(b)];
    std::fill(m.begin(), m.end(), 0.0);
    const std::vector<double>& a = h.aVal[static_cast<size_t>(b)];
    for (int k = 0; k < h.nnzA; ++k) m[static_cast<size_t>(h.aToM[static_cast<size_t>(k)])] += a[static_cast<size_t>(k)];
    std::vector<int> where(static_cast<size_t>(n), -1);
    int bad = -1;
    for (int i : h.order) {
        const int rb = h.mRp[static_cast<size_t>(i)], re = h.mRp[static_cast<size_t>(i) + 1], di = h.mDiag[static_cast<size_t>(i)];
        for (int k = rb; k < re; ++k) where[static_cast<size_t>(h.mCi[static_cast<size_t>(k)])] = k;
        for (int k = rb; k < di; ++k) {
            const int r = h.mCi[static_cast<size_t>(k)];
            // Doolittle: l_ir = m_ir / u_rr; Crout: l_ir is m_ir and U's row r is already scaled
            if (h.unitL) m[static_cast<size_t>(k)] /= m[static_cast<size_t>(h.mDiag[static_cast<size_t>(r)])];
            const double l = m[static_cast<size_t>(k)];
            for (int t = h.mDiag[static_cast<size_t>(r)] + 1; t < h.mRp[static_cast<size_t>(r) + 1]; ++t)
                m[static_cast<size_t>(where[static_cast<size_t>(h.mCi[static_cast<size_t>(t)])])] -= l * m[static_cast<size_t>(t)];
        }
        double& d = m[static_cast<size_t>(di)];
        if (!pivot(h, d) && (bad < 0 || i < bad)) bad = i;
        if (!h.unitL)
            for (int k = di + 1; k < re; ++k) m[static_cast<size_t>(k)] /= d;
        for (int k = rb; k < re; ++k) where[static_cast<size_t>(h.mCi[static_cast<size_t>(k)])] = -1;
    }
    return bad;
}

// x(Q) = (L U)^{-1} f(P) for one right-hand side, z the work vector
void solve(cusolverRfCommon& h, int b, const int* P, const int* Q, double* z, double* xf) {
    const int n = h.n;
    const std::vector<double>& m = h.mVal[static_cast<size_t>(b)];
    for (int i = 0; i < n; ++i) z[i] = xf[P[i]];
    for (int i = 0; i < n; ++i) {
        double s = z[i];
        for (int k = h.mRp[static_cast<size_t>(i)]; k < h.mDiag[static_cast<size_t>(i)]; ++k)
            s -= m[static_cast<size_t>(k)] * z[h.mCi[static_cast<size_t>(k)]];
        if (!h.unitL) {
            double d = m[static_cast<size_t>(h.mDiag[static_cast<size_t>(i)])];
            pivot(h, d);
            s /= d;
        }
        z[i] = s;
    }
    for (int i = n - 1; i >= 0; --i) {
        double s = z[i];
        for (int k = h.mDiag[static_cast<size_t>(i)] + 1; k < h.mRp[static_cast<size_t>(i) + 1]; ++k)
            s -= m[static_cast<size_t>(k)] * z[h.mCi[static_cast<size_t>(k)]];
        if (h.unitL) {
            double d = m[static_cast<size_t>(h.mDiag[static_cast<size_t>(i)])];
            pivot(h, d);
            s /= d;
        }
        z[i] = s;
    }
    for (int j = 0; j < n; ++j) xf[Q[j]] = z[j];
}

// A's new values, checked against the pattern given at setup unless fast mode is on
cusolverStatus_t resetValues(Handle h, int batch, int n, int nnzA, const int* rowPtr, const int* colInd,
                             const double* const* vals, const int* P, const int* Q) {
    if (!h) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (h->stage < kSetup) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (static_cast<int>(h->aVal.size()) != batch) return CUSOLVER_STATUS_INVALID_VALUE;
    if (n != h->n || nnzA != h->nnzA || !vals || !rowPtr || !colInd || !P || !Q) return CUSOLVER_STATUS_INVALID_VALUE;
    for (int b = 0; b < batch; ++b)
        if (!vals[b]) return CUSOLVER_STATUS_INVALID_VALUE;
    if (h->fastMode == CUSOLVERRF_RESET_VALUES_FAST_MODE_OFF &&
        (!std::equal(h->aPtr.begin(), h->aPtr.end(), rowPtr) || !std::equal(h->aIdx.begin(), h->aIdx.end(), colInd) ||
         !std::equal(h->P.begin(), h->P.end(), P) || !std::equal(h->Q.begin(), h->Q.end(), Q)))
        return CUSOLVER_STATUS_INVALID_VALUE;
    for (int b = 0; b < batch; ++b) h->aVal[static_cast<size_t>(b)].assign(vals[b], vals[b] + nnzA);
    return CUSOLVER_STATUS_SUCCESS;
}

// M's values for the caller: L's strict part and U's (with the non-unit diagonal), optionally
// the unit factor's diagonal; in the handle's format
struct Split {
    std::vector<int> ptr, idx;
    std::vector<double> val;
};
Split emit(const cusolverRfCommon& h, bool lower, bool upper, bool diag, bool unitDiag) {
    const int n = h.n;
    std::vector<int> row, col;
    std::vector<double> val;
    const std::vector<double>& m = h.mVal[0];
    for (int i = 0; i < n; ++i)
        for (int k = h.mRp[static_cast<size_t>(i)]; k < h.mRp[static_cast<size_t>(i) + 1]; ++k) {
            const int j = h.mCi[static_cast<size_t>(k)];
            if ((j < i && !lower) || (j > i && !upper) || (j == i && !diag)) continue;
            row.push_back(i);
            col.push_back(j);
            val.push_back(j == i && unitDiag ? 1.0 : m[static_cast<size_t>(k)]);
        }
    Split s;
    const bool csc = h.format == CUSOLVERRF_MATRIX_FORMAT_CSC;
    const size_t nnz = val.size();
    s.ptr.assign(static_cast<size_t>(n) + 1, 0);
    s.idx.resize(nnz);
    s.val.resize(nnz);
    for (size_t k = 0; k < nnz; ++k) ++s.ptr[static_cast<size_t>(csc ? col[k] : row[k]) + 1];
    for (int o = 0; o < n; ++o) s.ptr[static_cast<size_t>(o) + 1] += s.ptr[static_cast<size_t>(o)];
    std::vector<int> next(s.ptr.begin(), s.ptr.end() - 1);
    for (size_t k = 0; k < nnz; ++k) {   // row-major input: each column receives its rows in order
        const int o = csc ? col[k] : row[k];
        const size_t at = static_cast<size_t>(next[static_cast<size_t>(o)]++);
        s.idx[at] = csc ? row[k] : col[k];
        s.val[at] = val[k];
    }
    return s;
}

template <class T>
T* hostCopy(const std::vector<T>& v) {
    T* p = static_cast<T*>(std::malloc(std::max<size_t>(1, v.size()) * sizeof(T)));
    if (p && !v.empty()) std::memcpy(p, v.data(), v.size() * sizeof(T));
    return p;
}

long long batchOf(const cusolverRfCommon* h) { return h ? static_cast<long long>(h->mVal.size()) : 0; }

void freeDevice(cusolverRfCommon& h) {
    auto& cuda = vgre::api::CUDAInterceptor::instance();
    if (h.dMp) cuda.free(h.dMp);
    if (h.dMi) cuda.free(h.dMi);
    if (h.dMx) cuda.free(h.dMx);
    h.dMp = h.dMi = nullptr;
    h.dMx = nullptr;
}

// the bundled factors' values into the device copy the caller may hold
void refreshDevice(cusolverRfCommon& h) {
    if (!h.dMx) return;
    const size_t bytes = h.mVal[0].size() * sizeof(double);
    vgre::core::residency::hostRange(h.dMx, bytes, true);
    std::memcpy(h.dMx, h.mVal[0].data(), bytes);
}
}  // namespace

extern "C" {

cusolverStatus_t cusolverRfCreate(cusolverRfHandle_t* handle) {
    VGRE_HOST_ACCESS();
    if (!handle) return CUSOLVER_STATUS_INVALID_VALUE;
    *handle = new cusolverRfCommon();
    return CUSOLVER_STATUS_SUCCESS;
}

cusolverStatus_t cusolverRfDestroy(cusolverRfHandle_t handle) {
    VGRE_HOST_ACCESS();
    if (!handle) return CUSOLVER_STATUS_NOT_INITIALIZED;
    freeDevice(*handle);
    delete handle;
    return CUSOLVER_STATUS_SUCCESS;
}

cusolverStatus_t cusolverRfGetMatrixFormat(cusolverRfHandle_t handle, cusolverRfMatrixFormat_t* format,
                                           cusolverRfUnitDiagonal_t* diag) {
    VGRE_HOST_ACCESS();
    if (!handle) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (!format || !diag) return CUSOLVER_STATUS_INVALID_VALUE;
    *format = handle->format;
    *diag = handle->diag;
    return CUSOLVER_STATUS_SUCCESS;
}

cusolverStatus_t cusolverRfSetMatrixFormat(cusolverRfHandle_t handle, cusolverRfMatrixFormat_t format,
                                           cusolverRfUnitDiagonal_t diag) {
    VGRE_HOST_ACCESS();
    if (!handle) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if ((format != CUSOLVERRF_MATRIX_FORMAT_CSR && format != CUSOLVERRF_MATRIX_FORMAT_CSC) ||
        (diag != CUSOLVERRF_UNIT_DIAGONAL_STORED_L && diag != CUSOLVERRF_UNIT_DIAGONAL_STORED_U &&
         diag != CUSOLVERRF_UNIT_DIAGONAL_ASSUMED_L && diag != CUSOLVERRF_UNIT_DIAGONAL_ASSUMED_U))
        return CUSOLVER_STATUS_INVALID_VALUE;
    handle->format = format;
    handle->diag = diag;
    return CUSOLVER_STATUS_SUCCESS;
}

cusolverStatus_t cusolverRfSetNumericProperties(cusolverRfHandle_t handle, double zero, double boost) {
    VGRE_HOST_ACCESS();
    if (!handle) return CUSOLVER_STATUS_NOT_INITIALIZED;
    handle->zero = zero;
    handle->boost = boost;
    return CUSOLVER_STATUS_SUCCESS;
}

cusolverStatus_t cusolverRfGetNumericProperties(cusolverRfHandle_t handle, double* zero, double* boost) {
    VGRE_HOST_ARGS(zero, boost);
    if (!handle) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (!zero || !boost) return CUSOLVER_STATUS_INVALID_VALUE;
    *zero = handle->zero;
    *boost = handle->boost;
    return CUSOLVER_STATUS_SUCCESS;
}

cusolverStatus_t cusolverRfGetNumericBoostReport(cusolverRfHandle_t handle, cusolverRfNumericBoostReport_t* report) {
    VGRE_HOST_ACCESS();
    if (!handle) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (!report) return CUSOLVER_STATUS_INVALID_VALUE;
    *report = handle->report;
    return CUSOLVER_STATUS_SUCCESS;
}

cusolverStatus_t cusolverRfSetAlgs(cusolverRfHandle_t handle, cusolverRfFactorization_t factAlg,
                                   cusolverRfTriangularSolve_t solveAlg) {
    VGRE_HOST_ACCESS();
    if (!handle) return CUSOLVER_STATUS_NOT_INITIALIZED;
    handle->factAlg = factAlg;
    handle->solveAlg = solveAlg;
    return CUSOLVER_STATUS_SUCCESS;
}

cusolverStatus_t cusolverRfGetAlgs(cusolverRfHandle_t handle, cusolverRfFactorization_t* factAlg,
                                   cusolverRfTriangularSolve_t* solveAlg) {
    VGRE_HOST_ACCESS();
    if (!handle) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (!factAlg || !solveAlg) return CUSOLVER_STATUS_INVALID_VALUE;
    *factAlg = handle->factAlg;
    *solveAlg = handle->solveAlg;
    return CUSOLVER_STATUS_SUCCESS;
}

cusolverStatus_t cusolverRfGetResetValuesFastMode(cusolverRfHandle_t handle, cusolverRfResetValuesFastMode_t* fastMode) {
    VGRE_HOST_ACCESS();
    if (!handle) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (!fastMode) return CUSOLVER_STATUS_INVALID_VALUE;
    *fastMode = handle->fastMode;
    return CUSOLVER_STATUS_SUCCESS;
}

cusolverStatus_t cusolverRfSetResetValuesFastMode(cusolverRfHandle_t handle, cusolverRfResetValuesFastMode_t fastMode) {
    VGRE_HOST_ACCESS();
    if (!handle) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (fastMode != CUSOLVERRF_RESET_VALUES_FAST_MODE_OFF && fastMode != CUSOLVERRF_RESET_VALUES_FAST_MODE_ON)
        return CUSOLVER_STATUS_INVALID_VALUE;
    handle->fastMode = fastMode;
    return CUSOLVER_STATUS_SUCCESS;
}

cusolverStatus_t cusolverRfSetupHost(int n, int nnzA, int* h_csrRowPtrA, int* h_csrColIndA, double* h_csrValA, int nnzL,
                                     int* h_csrRowPtrL, int* h_csrColIndL, double* h_csrValL, int nnzU, int* h_csrRowPtrU,
                                     int* h_csrColIndU, double* h_csrValU, int* h_P, int* h_Q, cusolverRfHandle_t handle) {
    VGRE_HOST_ARGS(h_csrRowPtrA, h_csrColIndA, h_csrValA, h_csrRowPtrL, h_csrColIndL, h_csrValL, h_csrRowPtrU,
                   h_csrColIndU, h_csrValU, h_P, h_Q);
    if (handle) { freeDevice(*handle); handle->stage = kEmpty; handle->batched = false; }
    const double* vals[1] = {h_csrValA};
    return setup(handle, 1, n, nnzA, h_csrRowPtrA, h_csrColIndA, vals, nnzL, h_csrRowPtrL, h_csrColIndL, h_csrValL, nnzU,
                 h_csrRowPtrU, h_csrColIndU, h_csrValU, h_P, h_Q);
}

cusolverStatus_t cusolverRfSetupDevice(int n, int nnzA, int* csrRowPtrA, int* csrColIndA, double* csrValA, int nnzL,
                                       int* csrRowPtrL, int* csrColIndL, double* csrValL, int nnzU, int* csrRowPtrU,
                                       int* csrColIndU, double* csrValU, int* P, int* Q, cusolverRfHandle_t handle) {
    VGRE_LIBRARY_TURN(nullptr, CUSOLVER_STATUS_INTERNAL_ERROR);
    VGRE_HOST_ARGS(csrRowPtrA, csrColIndA, csrValA, csrRowPtrL, csrColIndL, csrValL, csrRowPtrU, csrColIndU, csrValU, P,
                   Q);
    if (handle) { freeDevice(*handle); handle->stage = kEmpty; handle->batched = false; }
    const double* vals[1] = {csrValA};
    return setup(handle, 1, n, nnzA, csrRowPtrA, csrColIndA, vals, nnzL, csrRowPtrL, csrColIndL, csrValL, nnzU, csrRowPtrU,
                 csrColIndU, csrValU, P, Q);
}

cusolverStatus_t cusolverRfAnalyze(cusolverRfHandle_t handle) {
    VGRE_LIBRARY_TURN(nullptr, CUSOLVER_STATUS_INTERNAL_ERROR);
    VGRE_HOST_ARGS();
    if (!handle || handle->stage < kSetup || handle->batched) return CUSOLVER_STATUS_NOT_INITIALIZED;
    analyze(*handle);
    handle->stage = kAnalyzed;
    return CUSOLVER_STATUS_SUCCESS;
}

cusolverStatus_t cusolverRfResetValues(int n, int nnzA, int* csrRowPtrA, int* csrColIndA, double* csrValA, int* P, int* Q,
                                       cusolverRfHandle_t handle) {
    VGRE_LIBRARY_TURN(nullptr, CUSOLVER_STATUS_INTERNAL_ERROR);
    VGRE_HOST_ARGS(csrRowPtrA, csrColIndA, csrValA, P, Q);
    if (handle && handle->batched) return CUSOLVER_STATUS_NOT_INITIALIZED;
    const double* vals[1] = {csrValA};
    return resetValues(handle, 1, n, nnzA, csrRowPtrA, csrColIndA, vals, P, Q);
}

cusolverStatus_t cusolverRfRefactor(cusolverRfHandle_t handle) {
    VGRE_LIBRARY_TURN(nullptr, CUSOLVER_STATUS_INTERNAL_ERROR);
    VGRE_HOST_ARGS();
    if (!handle || handle->stage < kAnalyzed || handle->batched) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (!compatibleAlgs(handle->factAlg, handle->solveAlg)) return CUSOLVER_STATUS_INVALID_VALUE;
    handle->report = CUSOLVERRF_NUMERIC_BOOST_NOT_USED;
    const int bad = refactor(*handle, 0);
    handle->position[0] = bad;
    handle->stage = kFactored;
    refreshDevice(*handle);
    return bad < 0 ? CUSOLVER_STATUS_SUCCESS : CUSOLVER_STATUS_ZERO_PIVOT;
}

cusolverStatus_t cusolverRfSolve(cusolverRfHandle_t handle, int* P, int* Q, int nrhs, double* Temp, int ldt, double* XF,
                                 int ldxf) {
    VGRE_LIBRARY_TURN(nullptr, CUSOLVER_STATUS_INTERNAL_ERROR);
    VGRE_HOST_ARGS(P, Q, Temp, XF);
    if (!handle || handle->stage < kFactored || handle->batched) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (!compatibleAlgs(handle->factAlg, handle->solveAlg)) return CUSOLVER_STATUS_INVALID_VALUE;
    const int n = handle->n;
    if (nrhs < 1 || ldt < n || ldxf < n || !Temp || !XF || !isPermutation(n, P) || !isPermutation(n, Q))
        return CUSOLVER_STATUS_INVALID_VALUE;
    for (int c = 0; c < nrhs; ++c)
        solve(*handle, 0, P, Q, Temp + static_cast<size_t>(c) * static_cast<size_t>(ldt), XF + static_cast<size_t>(c) * static_cast<size_t>(ldxf));
    return CUSOLVER_STATUS_SUCCESS;
}

cusolverStatus_t cusolverRfExtractBundledFactorsHost(cusolverRfHandle_t handle, int* h_nnzM, int** h_Mp, int** h_Mi,
                                                     double** h_Mx) {
    VGRE_HOST_ACCESS();
    if (!handle || handle->stage < kSetup || handle->batched) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (!h_nnzM || !h_Mp || !h_Mi || !h_Mx) return CUSOLVER_STATUS_INVALID_VALUE;
    const Split m = emit(*handle, true, true, true, false);
    int* p = hostCopy(m.ptr);
    int* i = hostCopy(m.idx);
    double* x = hostCopy(m.val);
    if (!p || !i || !x) { std::free(p); std::free(i); std::free(x); return CUSOLVER_STATUS_ALLOC_FAILED; }
    *h_nnzM = static_cast<int>(m.val.size());
    *h_Mp = p;
    *h_Mi = i;
    *h_Mx = x;
    return CUSOLVER_STATUS_SUCCESS;
}

cusolverStatus_t cusolverRfExtractSplitFactorsHost(cusolverRfHandle_t handle, int* h_nnzL, int** h_csrRowPtrL,
                                                   int** h_csrColIndL, double** h_csrValL, int* h_nnzU,
                                                   int** h_csrRowPtrU, int** h_csrColIndU, double** h_csrValU) {
    VGRE_HOST_ACCESS();
    if (!handle || handle->stage < kSetup || handle->batched) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (!h_nnzL || !h_csrRowPtrL || !h_csrColIndL || !h_csrValL || !h_nnzU || !h_csrRowPtrU || !h_csrColIndU || !h_csrValU)
        return CUSOLVER_STATUS_INVALID_VALUE;
    const bool stored = unitStored(handle->diag), unitL = handle->unitL;
    const Split l = emit(*handle, true, false, unitL ? stored : true, unitL);
    const Split u = emit(*handle, false, true, unitL ? true : stored, !unitL);
    int* lp = hostCopy(l.ptr); int* li = hostCopy(l.idx); double* lx = hostCopy(l.val);
    int* up = hostCopy(u.ptr); int* ui = hostCopy(u.idx); double* ux = hostCopy(u.val);
    if (!lp || !li || !lx || !up || !ui || !ux) {
        std::free(lp); std::free(li); std::free(lx); std::free(up); std::free(ui); std::free(ux);
        return CUSOLVER_STATUS_ALLOC_FAILED;
    }
    *h_nnzL = static_cast<int>(l.val.size());
    *h_csrRowPtrL = lp; *h_csrColIndL = li; *h_csrValL = lx;
    *h_nnzU = static_cast<int>(u.val.size());
    *h_csrRowPtrU = up; *h_csrColIndU = ui; *h_csrValU = ux;
    return CUSOLVER_STATUS_SUCCESS;
}

// M = (L - I) + U (or L + (U - I)) in CSR, in device memory the handle owns: the arrays stay
// valid until the next setup or Destroy, and later refactorizations update their values.
cusolverStatus_t cusolverRfAccessBundledFactorsDevice(cusolverRfHandle_t handle, int* nnzM, int** Mp, int** Mi,
                                                      double** Mx) {
    VGRE_LIBRARY_TURN(nullptr, CUSOLVER_STATUS_INTERNAL_ERROR);
    VGRE_HOST_ACCESS();
    if (!handle || handle->stage < kSetup || handle->batched) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (!nnzM || !Mp || !Mi || !Mx) return CUSOLVER_STATUS_INVALID_VALUE;
    cusolverRfCommon& h = *handle;
    const size_t nnz = h.mCi.size();
    if (!h.dMp) {
        auto& cuda = vgre::api::CUDAInterceptor::instance();
        void *p = nullptr, *i = nullptr, *x = nullptr;
        if (cuda.malloc(&p, (static_cast<size_t>(h.n) + 1) * sizeof(int)) != vgre::api::cudaSuccess ||
            cuda.malloc(&i, nnz * sizeof(int)) != vgre::api::cudaSuccess ||
            cuda.malloc(&x, nnz * sizeof(double)) != vgre::api::cudaSuccess) {
            if (p) cuda.free(p);
            if (i) cuda.free(i);
            if (x) cuda.free(x);
            return CUSOLVER_STATUS_ALLOC_FAILED;
        }
        h.dMp = static_cast<int*>(p);
        h.dMi = static_cast<int*>(i);
        h.dMx = static_cast<double*>(x);
        std::memcpy(h.dMp, h.mRp.data(), h.mRp.size() * sizeof(int));
        std::memcpy(h.dMi, h.mCi.data(), nnz * sizeof(int));
    }
    refreshDevice(h);
    *nnzM = static_cast<int>(nnz);
    *Mp = h.dMp;
    *Mi = h.dMi;
    *Mx = h.dMx;
    return CUSOLVER_STATUS_SUCCESS;
}

cusolverStatus_t cusolverRfBatchSetupHost(int batchSize, int n, int nnzA, int* h_csrRowPtrA, int* h_csrColIndA,
                                          double** h_csrValA_array, int nnzL, int* h_csrRowPtrL, int* h_csrColIndL,
                                          double* h_csrValL, int nnzU, int* h_csrRowPtrU, int* h_csrColIndU,
                                          double* h_csrValU, int* h_P, int* h_Q, cusolverRfHandle_t handle) {
    VGRE_HOST_ARGS(h_csrRowPtrA, h_csrColIndA, VGRE_PTR_ARRAY(h_csrValA_array, batchSize), h_csrRowPtrL, h_csrColIndL,
                   h_csrValL, h_csrRowPtrU, h_csrColIndU, h_csrValU, h_P, h_Q);
    if (!handle) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (handle->format != CUSOLVERRF_MATRIX_FORMAT_CSR || batchSize <= 0) return CUSOLVER_STATUS_INVALID_VALUE;
    freeDevice(*handle);
    handle->stage = kEmpty;
    handle->batched = true;
    return setup(handle, batchSize, n, nnzA, h_csrRowPtrA, h_csrColIndA, h_csrValA_array, nnzL, h_csrRowPtrL,
                 h_csrColIndL, h_csrValL, nnzU, h_csrRowPtrU, h_csrColIndU, h_csrValU, h_P, h_Q);
}

cusolverStatus_t cusolverRfBatchAnalyze(cusolverRfHandle_t handle) {
    VGRE_LIBRARY_TURN(nullptr, CUSOLVER_STATUS_INTERNAL_ERROR);
    VGRE_HOST_ARGS();
    if (!handle || handle->stage < kSetup || !handle->batched) return CUSOLVER_STATUS_NOT_INITIALIZED;
    analyze(*handle);
    handle->stage = kAnalyzed;
    return CUSOLVER_STATUS_SUCCESS;
}

cusolverStatus_t cusolverRfBatchResetValues(int batchSize, int n, int nnzA, int* csrRowPtrA, int* csrColIndA,
                                            double** csrValA_array, int* P, int* Q, cusolverRfHandle_t handle) {
    VGRE_LIBRARY_TURN(nullptr, CUSOLVER_STATUS_INTERNAL_ERROR);
    VGRE_HOST_ARGS(csrRowPtrA, csrColIndA, VGRE_PTR_ARRAY(csrValA_array, batchSize), P, Q);
    if (handle && !handle->batched) return CUSOLVER_STATUS_NOT_INITIALIZED;
    return resetValues(handle, batchSize, n, nnzA, csrRowPtrA, csrColIndA, csrValA_array, P, Q);
}

// failures are not reported here (BatchZeroPivot does)
cusolverStatus_t cusolverRfBatchRefactor(cusolverRfHandle_t handle) {
    VGRE_LIBRARY_TURN(nullptr, CUSOLVER_STATUS_INTERNAL_ERROR);
    VGRE_HOST_ARGS();
    if (!handle || handle->stage < kAnalyzed || !handle->batched) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (!compatibleAlgs(handle->factAlg, handle->solveAlg)) return CUSOLVER_STATUS_INVALID_VALUE;
    handle->report = CUSOLVERRF_NUMERIC_BOOST_NOT_USED;
    for (size_t b = 0; b < handle->mVal.size(); ++b) handle->position[b] = refactor(*handle, static_cast<int>(b));
    handle->stage = kFactored;
    return CUSOLVER_STATUS_SUCCESS;
}

cusolverStatus_t cusolverRfBatchSolve(cusolverRfHandle_t handle, int* P, int* Q, int nrhs, double* Temp, int ldt,
                                      double** XF_array, int ldxf) {
    VGRE_LIBRARY_TURN(nullptr, CUSOLVER_STATUS_INTERNAL_ERROR);
    VGRE_HOST_ARGS(P, Q, Temp, VGRE_PTR_ARRAY(XF_array, batchOf(handle)));
    if (!handle || handle->stage < kFactored || !handle->batched) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (!compatibleAlgs(handle->factAlg, handle->solveAlg)) return CUSOLVER_STATUS_INVALID_VALUE;
    const int n = handle->n;
    if (nrhs != 1 || ldt < n || ldxf < n || !Temp || !XF_array || !isPermutation(n, P) || !isPermutation(n, Q))
        return CUSOLVER_STATUS_INVALID_VALUE;
    for (size_t b = 0; b < handle->mVal.size(); ++b)
        if (!XF_array[b]) return CUSOLVER_STATUS_INVALID_VALUE;
    for (size_t b = 0; b < handle->mVal.size(); ++b) solve(*handle, static_cast<int>(b), P, Q, Temp, XF_array[b]);
    return CUSOLVER_STATUS_SUCCESS;
}

cusolverStatus_t cusolverRfBatchZeroPivot(cusolverRfHandle_t handle, int* position) {
    VGRE_LIBRARY_TURN(nullptr, CUSOLVER_STATUS_INTERNAL_ERROR);
    VGRE_HOST_ARGS(position);
    if (!handle || handle->stage < kFactored || !handle->batched) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (!position) return CUSOLVER_STATUS_INVALID_VALUE;
    bool any = false;
    for (size_t b = 0; b < handle->position.size(); ++b) {
        position[b] = handle->position[b];
        any |= handle->position[b] >= 0;
    }
    return any ? CUSOLVER_STATUS_ZERO_PIVOT : CUSOLVER_STATUS_SUCCESS;
}

}  // extern "C"
