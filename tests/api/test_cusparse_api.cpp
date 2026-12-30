// cuSPARSE on NVIDIA's ABI against dense definitions: management, descriptors, the generic API
// (Axpby, Gather, Scatter, Rot, SpVV, SpMV, SpSV, SpMM, SpSM, SDDMM, SpGEMM and its reuse,
// sparse <-> dense, Csr2cscEx2) for every format, operation, index base, batch mode and
// several data-type combinations, and the legacy API (BSR products and solves, incomplete
// factorizations, banded solvers, csrgeam2, coloring, conversions, sorts, compression, pruning).
#undef NDEBUG
#include "vgre/api/cusparse_shim.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstring>
#include <functional>
#include <numeric>
#include <random>
#include <string>
#include <vector>

extern "C" int cudaMalloc(void**, size_t);
extern "C" int cudaFree(void*);
extern "C" int cudaMemcpy(void*, const void*, size_t, int kind);

using cd = std::complex<double>;
using cf = std::complex<float>;
using cz = std::complex<double>;

static int g_checks = 0, g_fail = 0;
#define CHECK(cond, msg)                                                                  \
    do {                                                                                  \
        ++g_checks;                                                                       \
        if (!(cond)) {                                                                    \
            ++g_fail;                                                                     \
            std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, std::string(msg).c_str()); \
        }                                                                                 \
    } while (0)
#define OK(call) CHECK((call) == CUSPARSE_STATUS_SUCCESS, #call)
#define ST(call, want) CHECK((call) == (want), #call " status")

static std::mt19937 rng(20261229);
static double urand() { return std::uniform_real_distribution<double>(-1, 1)(rng); }

// ── element types ───────────────────────────────────────────────────────────
template <class T> struct Ty;
template <> struct Ty<float> { static constexpr cudaDataType t = CUDA_R_32F; static constexpr double tol = 2e-4; static constexpr bool cx = false; };
template <> struct Ty<double> { static constexpr cudaDataType t = CUDA_R_64F; static constexpr double tol = 1e-10; static constexpr bool cx = false; };
template <> struct Ty<cf> { static constexpr cudaDataType t = CUDA_C_32F; static constexpr double tol = 2e-4; static constexpr bool cx = true; };
template <> struct Ty<cz> { static constexpr cudaDataType t = CUDA_C_64F; static constexpr double tol = 1e-10; static constexpr bool cx = true; };
template <class T> T mk(cd v) {
    if constexpr (Ty<T>::cx) return T(static_cast<typename T::value_type>(v.real()), static_cast<typename T::value_type>(v.imag()));
    else return static_cast<T>(v.real());
}
template <class T> cd toc(T v) {
    if constexpr (Ty<T>::cx) return cd(v.real(), v.imag());
    else return cd(static_cast<double>(v), 0);
}
template <class T> cd rnd() { return Ty<T>::cx ? cd(urand(), urand()) : cd(urand(), 0); }
template <class T> std::vector<T> cast(const std::vector<cd>& v) {
    std::vector<T> r(v.size());
    for (size_t i = 0; i < v.size(); ++i) r[i] = mk<T>(v[i]);
    return r;
}
template <class T> std::vector<cd> back(const std::vector<T>& v) {
    std::vector<cd> r(v.size());
    for (size_t i = 0; i < v.size(); ++i) r[i] = toc(v[i]);
    return r;
}
// max that keeps NaN (worse(err, NaN) would drop it)
static double worse(double e, double d) { return d == d ? std::max(e, d) : 1e300; }

static double relErr(const std::vector<cd>& a, const std::vector<cd>& b) {
    if (a.size() != b.size()) return 1e30;
    double num = 0, den = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = std::abs(a[i] - b[i]);
        if (!(d == d)) return 1e30;   // NaN
        num = std::max(num, d);
        den = std::max(den, std::abs(b[i]));
    }
    return num / std::max(1.0, den);
}
static cd opv(cusparseOperation_t op, cd v) { return op == CUSPARSE_OPERATION_CONJUGATE_TRANSPOSE ? std::conj(v) : v; }

// ── a random sparse matrix (CSR, sorted, 0-based) and its dense form (row-major) ──
struct Sp {
    int m = 0, n = 0;
    std::vector<int> rp, ci;
    std::vector<cd> v;
    int nnz() const { return static_cast<int>(ci.size()); }
};
template <class T> Sp randomSp(int m, int n, double density, bool diag = false, double diagBoost = 0) {
    Sp A;
    A.m = m;
    A.n = n;
    A.rp.push_back(0);
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            const bool on = (diag && i == j) || std::uniform_real_distribution<double>(0, 1)(rng) < density;
            if (!on) continue;
            A.ci.push_back(j);
            cd x = rnd<T>();
            if (i == j) x += diagBoost;
            A.v.push_back(x);
        }
        A.rp.push_back(static_cast<int>(A.ci.size()));
    }
    return A;
}
static std::vector<cd> dense(const Sp& A) {
    std::vector<cd> D(static_cast<size_t>(A.m) * A.n);
    for (int i = 0; i < A.m; ++i)
        for (int k = A.rp[i]; k < A.rp[i + 1]; ++k) D[static_cast<size_t>(i) * A.n + A.ci[k]] += A.v[k];
    return D;
}
static std::vector<int> shift(std::vector<int> v, int b) {
    for (int& x : v) x += b;
    return v;
}
// y = op(A) x
static std::vector<cd> matvec(const std::vector<cd>& D, int m, int n, cusparseOperation_t op, const std::vector<cd>& x) {
    const bool nt = op == CUSPARSE_OPERATION_NON_TRANSPOSE;
    std::vector<cd> y(static_cast<size_t>(nt ? m : n));
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < n; ++j) {
            const cd a = D[static_cast<size_t>(i) * n + j];
            if (nt) y[static_cast<size_t>(i)] += a * x[static_cast<size_t>(j)];
            else y[static_cast<size_t>(j)] += opv(op, a) * x[static_cast<size_t>(i)];
        }
    return y;
}

// device buffer (cudaMalloc: 256-byte aligned, as CUDA promises)
struct DevBuf {
    void* p = nullptr;
    explicit DevBuf(size_t bytes) { cudaMalloc(&p, std::max<size_t>(bytes, 1)); }
    ~DevBuf() { cudaFree(p); }
};

// ── management ──────────────────────────────────────────────────────────────
static void testManagement() {
    // cudaMalloc's 256-byte alignment (cuSPARSE's workspaces must be 128-byte aligned)
    bool alignedAll = true;
    for (size_t sz = 1; sz < 5000; sz += 97) {
        void* p = nullptr;
        cudaMalloc(&p, sz);
        alignedAll &= p && reinterpret_cast<uintptr_t>(p) % 256 == 0;
        cudaFree(p);
    }
    CHECK(alignedAll, "cudaMalloc 256-byte alignment");
    cusparseHandle_t h = nullptr;
    OK(cusparseCreate(&h));
    int ver = 0;
    OK(cusparseGetVersion(h, &ver));
    CHECK(ver == CUSPARSE_VERSION, "version");
    int major = -1;
    OK(cusparseGetProperty(MAJOR_VERSION, &major));
    CHECK(major == CUSPARSE_VER_MAJOR, "major");
    CHECK(std::string(cusparseGetErrorName(CUSPARSE_STATUS_ZERO_PIVOT)) == "CUSPARSE_STATUS_ZERO_PIVOT", "error name");
    CHECK(std::strlen(cusparseGetErrorString(CUSPARSE_STATUS_INSUFFICIENT_RESOURCES)) > 0, "error string");
    cusparsePointerMode_t pm;
    OK(cusparseSetPointerMode(h, CUSPARSE_POINTER_MODE_DEVICE));
    OK(cusparseGetPointerMode(h, &pm));
    CHECK(pm == CUSPARSE_POINTER_MODE_DEVICE, "pointer mode");
    OK(cusparseSetPointerMode(h, CUSPARSE_POINTER_MODE_HOST));
    cudaStream_t s = reinterpret_cast<cudaStream_t>(0x1234), g = nullptr;
    OK(cusparseSetStream(h, s));
    OK(cusparseGetStream(h, &g));
    CHECK(g == s, "stream");
    OK(cusparseSetStream(h, nullptr));
    ST(cusparseDestroy(nullptr), CUSPARSE_STATUS_NOT_INITIALIZED);
    OK(cusparseDestroy(h));

    cusparseMatDescr_t d;
    OK(cusparseCreateMatDescr(&d));
    CHECK(cusparseGetMatType(d) == CUSPARSE_MATRIX_TYPE_GENERAL && cusparseGetMatIndexBase(d) == CUSPARSE_INDEX_BASE_ZERO &&
              cusparseGetMatFillMode(d) == CUSPARSE_FILL_MODE_LOWER && cusparseGetMatDiagType(d) == CUSPARSE_DIAG_TYPE_NON_UNIT,
          "mat descr defaults");
    OK(cusparseSetMatIndexBase(d, CUSPARSE_INDEX_BASE_ONE));
    CHECK(cusparseGetMatIndexBase(d) == CUSPARSE_INDEX_BASE_ONE, "mat base");
    ST(cusparseSetMatIndexBase(d, static_cast<cusparseIndexBase_t>(7)), CUSPARSE_STATUS_INVALID_VALUE);
    OK(cusparseDestroyMatDescr(d));
}

// ── descriptors ─────────────────────────────────────────────────────────────
static void testDescriptors() {
    std::vector<int> rp = {0, 2, 3}, ci = {0, 1, 1};
    std::vector<float> v = {1, 2, 3};
    cusparseSpMatDescr_t A;
    OK(cusparseCreateCsr(&A, 2, 3, 3, rp.data(), ci.data(), v.data(), CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F));
    int64_t r, c, nz;
    void *o, *ix, *vv;
    cusparseIndexType_t ot, it;
    cusparseIndexBase_t b;
    cudaDataType t;
    OK(cusparseCsrGet(A, &r, &c, &nz, &o, &ix, &vv, &ot, &it, &b, &t));
    CHECK(r == 2 && c == 3 && nz == 3 && o == rp.data() && ix == ci.data() && vv == v.data() && t == CUDA_R_32F, "CsrGet");
    cusparseFormat_t f;
    OK(cusparseSpMatGetFormat(A, &f));
    CHECK(f == CUSPARSE_FORMAT_CSR, "format");
    cusparseFillMode_t fill = CUSPARSE_FILL_MODE_UPPER, fill2;
    OK(cusparseSpMatSetAttribute(A, CUSPARSE_SPMAT_FILL_MODE, &fill, sizeof(fill)));
    OK(cusparseSpMatGetAttribute(A, CUSPARSE_SPMAT_FILL_MODE, &fill2, sizeof(fill2)));
    CHECK(fill2 == CUSPARSE_FILL_MODE_UPPER, "attribute");
    ST(cusparseSpMatSetAttribute(A, CUSPARSE_SPMAT_FILL_MODE, &fill, 1), CUSPARSE_STATUS_INVALID_VALUE);
    OK(cusparseCsrSetStridedBatch(A, 4, 3, 3));
    int bc;
    OK(cusparseSpMatGetStridedBatch(A, &bc));
    CHECK(bc == 4, "strided batch");
    OK(cusparseDestroySpMat(A));
    ST(cusparseCreateCsr(&A, -1, 3, 3, rp.data(), ci.data(), v.data(), CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO,
                         CUDA_R_32F),
       CUSPARSE_STATUS_INVALID_VALUE);

    cusparseConstSpMatDescr_t cA;
    OK(cusparseCreateConstCsr(&cA, 2, 3, 3, rp.data(), ci.data(), v.data(), CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO,
                              CUDA_R_32F));
    const void* cv = nullptr;
    OK(cusparseConstSpMatGetValues(cA, &cv));
    CHECK(cv == v.data(), "const values");
    ST(cusparseCsrSetPointers(const_cast<cusparseSpMatDescr_t>(cA), rp.data(), ci.data(), v.data()), CUSPARSE_STATUS_INVALID_VALUE);
    OK(cusparseDestroySpMat(cA));

    cusparseDnMatDescr_t B;
    std::vector<double> bv(12);
    OK(cusparseCreateDnMat(&B, 3, 2, 4, bv.data(), CUDA_R_64F, CUSPARSE_ORDER_COL));
    int64_t ld;
    cusparseOrder_t ord;
    OK(cusparseDnMatGet(B, &r, &c, &ld, &vv, &t, &ord));
    CHECK(r == 3 && c == 2 && ld == 4 && ord == CUSPARSE_ORDER_COL && t == CUDA_R_64F, "DnMatGet");
    ST(cusparseCreateDnMat(&B, 3, 2, 2, bv.data(), CUDA_R_64F, CUSPARSE_ORDER_COL), CUSPARSE_STATUS_INVALID_VALUE);
    OK(cusparseDestroyDnMat(B));
    cusparseSpVecDescr_t X;
    std::vector<int> xi = {1, 3};
    OK(cusparseCreateSpVec(&X, 5, 2, xi.data(), bv.data(), CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_64F));
    int64_t sz, xn;
    OK(cusparseSpVecGet(X, &sz, &xn, &ix, &vv, &it, &b, &t));
    CHECK(sz == 5 && xn == 2 && ix == xi.data(), "SpVecGet");
    OK(cusparseDestroySpVec(X));
    ST(cusparseSpMatGetFormat(nullptr, &f), CUSPARSE_STATUS_NOT_INITIALIZED);
}

// ── vector operations ───────────────────────────────────────────────────────
template <class T> static void testVectorOps(cusparseHandle_t h) {
    const int n = 17, nnz = 6;
    std::vector<int> idx = {0, 3, 4, 9, 12, 16};
    for (int base = 0; base < 2; ++base) {
        std::vector<cd> xv(nnz), yv(n);
        for (auto& x : xv) x = rnd<T>();
        for (auto& y : yv) y = rnd<T>();
        auto X = cast<T>(xv);
        auto Y = cast<T>(yv);
        auto bi = shift(idx, base);
        cusparseSpVecDescr_t sx;
        cusparseDnVecDescr_t dy;
        OK(cusparseCreateSpVec(&sx, n, nnz, bi.data(), X.data(), CUSPARSE_INDEX_32I, base ? CUSPARSE_INDEX_BASE_ONE : CUSPARSE_INDEX_BASE_ZERO,
                               Ty<T>::t));
        OK(cusparseCreateDnVec(&dy, n, Y.data(), Ty<T>::t));
        // Axpby
        const T al = mk<T>(rnd<T>()), be = mk<T>(rnd<T>());
        OK(cusparseAxpby(h, &al, sx, &be, dy));
        std::vector<cd> want = yv;
        for (auto& w : want) w *= toc(be);
        for (int k = 0; k < nnz; ++k) want[static_cast<size_t>(idx[k])] += toc(al) * xv[static_cast<size_t>(k)];
        CHECK(relErr(back(Y), want) < Ty<T>::tol, "Axpby");
        // SpVV, N and C
        for (auto op : {CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_CONJUGATE_TRANSPOSE}) {
            T res{};
            size_t bs = 7;
            OK(cusparseSpVV_bufferSize(h, op, sx, dy, &res, Ty<T>::t, &bs));
            OK(cusparseSpVV(h, op, sx, dy, &res, Ty<T>::t, nullptr));
            cd w = 0;
            for (int k = 0; k < nnz; ++k) w += opv(op, xv[static_cast<size_t>(k)]) * toc(Y[static_cast<size_t>(idx[k])]);
            CHECK(std::abs(toc(res) - w) < Ty<T>::tol * 10, "SpVV");
        }
        ST(cusparseSpVV(h, CUSPARSE_OPERATION_TRANSPOSE, sx, dy, X.data(), Ty<T>::t, nullptr), CUSPARSE_STATUS_INVALID_VALUE);
        // Gather / Scatter
        auto before = Y;
        OK(cusparseGather(h, dy, sx));
        for (int k = 0; k < nnz; ++k) CHECK(toc(X[static_cast<size_t>(k)]) == toc(Y[static_cast<size_t>(idx[k])]), "Gather");
        for (auto& x : X) x = mk<T>(rnd<T>());
        OK(cusparseScatter(h, sx, dy));
        for (int i = 0; i < n; ++i) {
            const auto it = std::find(idx.begin(), idx.end(), i);
            const cd w = it == idx.end() ? toc(before[static_cast<size_t>(i)]) : toc(X[static_cast<size_t>(it - idx.begin())]);
            CHECK(toc(Y[static_cast<size_t>(i)]) == w, "Scatter");
        }
        // Rot (real scalars)
        if constexpr (!Ty<T>::cx) {
            const T c = static_cast<T>(0.6), s = static_cast<T>(0.8);
            auto X0 = back(X), Y0 = back(Y);
            OK(cusparseRot(h, &c, &s, sx, dy));
            for (int k = 0; k < nnz; ++k) {
                const cd x = X0[static_cast<size_t>(k)], y = Y0[static_cast<size_t>(idx[k])];
                CHECK(std::abs(toc(X[static_cast<size_t>(k)]) - (0.6 * x + 0.8 * y)) < Ty<T>::tol, "Rot x");
                CHECK(std::abs(toc(Y[static_cast<size_t>(idx[k])]) - (0.6 * y - 0.8 * x)) < Ty<T>::tol, "Rot y");
            }
        }
        OK(cusparseDestroySpVec(sx));
        OK(cusparseDestroyDnVec(dy));
    }
}
static void testMixedVectors(cusparseHandle_t h) {
    // half SpVV with single-precision compute; 8-bit integers into 32-bit
    std::vector<uint16_t> xh = {0x3C00, 0x4000, 0xC200}, yh(8, 0x3800);   // 1, 2, -3; y = 0.5
    std::vector<int> idx = {1, 4, 7};
    cusparseSpVecDescr_t sx;
    cusparseDnVecDescr_t dy;
    OK(cusparseCreateSpVec(&sx, 8, 3, idx.data(), xh.data(), CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_16F));
    OK(cusparseCreateDnVec(&dy, 8, yh.data(), CUDA_R_16F));
    float res = 0;
    OK(cusparseSpVV(h, CUSPARSE_OPERATION_NON_TRANSPOSE, sx, dy, &res, CUDA_R_32F, nullptr));
    CHECK(res == 0.0f, "half SpVV");
    ST(cusparseSpVV(h, CUSPARSE_OPERATION_NON_TRANSPOSE, sx, dy, &res, CUDA_R_64F, nullptr), CUSPARSE_STATUS_NOT_SUPPORTED);
    OK(cusparseDestroySpVec(sx));
    OK(cusparseDestroyDnVec(dy));
    std::vector<int8_t> xi8 = {3, -4}, yi8 = {5, 6, 7};
    std::vector<int> i2 = {0, 2};
    OK(cusparseCreateSpVec(&sx, 3, 2, i2.data(), xi8.data(), CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_8I));
    OK(cusparseCreateDnVec(&dy, 3, yi8.data(), CUDA_R_8I));
    int32_t ri = 0;
    OK(cusparseSpVV(h, CUSPARSE_OPERATION_NON_TRANSPOSE, sx, dy, &ri, CUDA_R_32I, nullptr));
    CHECK(ri == 3 * 5 - 4 * 7, "int8 SpVV");
    OK(cusparseScatter(h, sx, dy));
    CHECK(yi8[0] == 3 && yi8[1] == 6 && yi8[2] == -4, "int8 Scatter");
    ST(cusparseGather(h, dy, sx), CUSPARSE_STATUS_NOT_SUPPORTED);   // Gather has no 8-bit integers
    OK(cusparseDestroySpVec(sx));
    OK(cusparseDestroyDnVec(dy));
}

// ── sparse matrix in a chosen format (owning the arrays) ────────────────────
struct Fmt {
    std::vector<int> off, idx;
    std::vector<int64_t> off64, idx64;
    std::vector<unsigned char> val;
    cusparseSpMatDescr_t d = nullptr;
    ~Fmt() {
        if (d) cusparseDestroySpMat(d);
    }
};
enum Kind { kCsr, kCsc, kCoo, kBsr, kSell, kCsr64 };
static const char* kindName(Kind k) {
    const char* n[] = {"CSR", "CSC", "COO", "BSR", "SELL", "CSR64"};
    return n[k];
}
// A (m x n, CSR) as `kind`; BSR uses block size bs (m, n multiples) and the stored pattern of
// whole blocks (zeros inside blocks are explicit entries)
template <class T> static void build(Fmt& F, const Sp& A, Kind kind, int base, bool colBlocks = false, int bs = 2, int slice = 3) {
    const auto ib = base ? CUSPARSE_INDEX_BASE_ONE : CUSPARSE_INDEX_BASE_ZERO;
    auto putVals = [&](const std::vector<cd>& v) {
        F.val.resize(v.size() * sizeof(T));
        auto tv = cast<T>(v);
        std::memcpy(F.val.data(), tv.data(), F.val.size());
    };
    if (kind == kCsr || kind == kCsr64) {
        putVals(A.v);
        if (kind == kCsr) {
            F.off = shift(A.rp, base);
            F.idx = shift(A.ci, base);
            OK(cusparseCreateCsr(&F.d, A.m, A.n, A.nnz(), F.off.data(), F.idx.data(), F.val.data(), CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, ib,
                                 Ty<T>::t));
        } else {
            for (int x : A.rp) F.off64.push_back(x + base);
            for (int x : A.ci) F.idx64.push_back(x + base);
            OK(cusparseCreateCsr(&F.d, A.m, A.n, A.nnz(), F.off64.data(), F.idx64.data(), F.val.data(), CUSPARSE_INDEX_64I, CUSPARSE_INDEX_64I, ib,
                                 Ty<T>::t));
        }
    } else if (kind == kCsc) {
        std::vector<int> cp(static_cast<size_t>(A.n) + 1, 0), ri;
        std::vector<cd> v;
        for (int j = 0; j < A.n; ++j) {
            for (int i = 0; i < A.m; ++i)
                for (int k = A.rp[i]; k < A.rp[i + 1]; ++k)
                    if (A.ci[k] == j) {
                        ri.push_back(i);
                        v.push_back(A.v[k]);
                    }
            cp[static_cast<size_t>(j) + 1] = static_cast<int>(ri.size());
        }
        F.off = shift(cp, base);
        F.idx = shift(ri, base);
        putVals(v);
        OK(cusparseCreateCsc(&F.d, A.m, A.n, A.nnz(), F.off.data(), F.idx.data(), F.val.data(), CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, ib, Ty<T>::t));
    } else if (kind == kCoo) {
        // shuffled entries: COO needs no order
        std::vector<int> order(static_cast<size_t>(A.nnz()));
        std::iota(order.begin(), order.end(), 0);
        std::shuffle(order.begin(), order.end(), rng);
        std::vector<int> rows;
        for (int i = 0; i < A.m; ++i)
            for (int k = A.rp[i]; k < A.rp[i + 1]; ++k) rows.push_back(i);
        std::vector<cd> v;
        for (int k : order) {
            F.off.push_back(rows[static_cast<size_t>(k)] + base);
            F.idx.push_back(A.ci[static_cast<size_t>(k)] + base);
            v.push_back(A.v[static_cast<size_t>(k)]);
        }
        putVals(v);
        OK(cusparseCreateCoo(&F.d, A.m, A.n, A.nnz(), F.off.data(), F.idx.data(), F.val.data(), CUSPARSE_INDEX_32I, ib, Ty<T>::t));
    } else if (kind == kBsr) {
        const auto D = dense(A);
        const int mb = A.m / bs, nb = A.n / bs;
        std::vector<int> rp = {0}, ci;
        std::vector<cd> v;
        for (int I = 0; I < mb; ++I) {
            for (int J = 0; J < nb; ++J) {
                bool any = false;
                for (int r = 0; r < bs; ++r)
                    for (int c = 0; c < bs; ++c)
                        for (int k = A.rp[I * bs + r]; k < A.rp[I * bs + r + 1]; ++k) any |= A.ci[k] == J * bs + c;
                if (!any) continue;
                ci.push_back(J);
                for (int s = 0; s < bs * bs; ++s) {   // row- or column-major blocks
                    const int r = colBlocks ? s % bs : s / bs, c = colBlocks ? s / bs : s % bs;
                    v.push_back(D[static_cast<size_t>(I * bs + r) * A.n + J * bs + c]);
                }
            }
            rp.push_back(static_cast<int>(ci.size()));
        }
        F.off = shift(rp, base);
        F.idx = shift(ci, base);
        putVals(v);
        OK(cusparseCreateBsr(&F.d, mb, nb, static_cast<int64_t>(ci.size()), bs, bs, F.off.data(), F.idx.data(), F.val.data(), CUSPARSE_INDEX_32I,
                             CUSPARSE_INDEX_32I, ib, Ty<T>::t, colBlocks ? CUSPARSE_ORDER_COL : CUSPARSE_ORDER_ROW));
    } else {
        // sliced ELL: slices of `slice` rows, column-major within a slice, -1 padding
        const int ns = (A.m + slice - 1) / slice;
        std::vector<int> so = {0}, col;
        std::vector<cd> v;
        for (int s = 0; s < ns; ++s) {
            int w = 0;
            for (int r = 0; r < slice && s * slice + r < A.m; ++r) w = std::max(w, A.rp[s * slice + r + 1] - A.rp[s * slice + r]);
            for (int k = 0; k < w; ++k)
                for (int r = 0; r < slice; ++r) {
                    const int i = s * slice + r;
                    if (i < A.m && k < A.rp[i + 1] - A.rp[i]) {
                        col.push_back(A.ci[static_cast<size_t>(A.rp[i] + k)] + base);
                        v.push_back(A.v[static_cast<size_t>(A.rp[i] + k)]);
                    } else {
                        col.push_back(-1);
                        v.push_back(0);
                    }
                }
            so.push_back(static_cast<int>(col.size()));
        }
        F.off = shift(so, base);
        F.idx = col;
        putVals(v);
        OK(cusparseCreateSlicedEll(&F.d, A.m, A.n, A.nnz(), static_cast<int64_t>(col.size()), slice, F.off.data(), F.idx.data(), F.val.data(),
                                   CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, ib, Ty<T>::t));
    }
}

// ── SpMV ────────────────────────────────────────────────────────────────────
template <class T> static void testSpMV(cusparseHandle_t h) {
    const int m = 12, n = 8;
    for (Kind kind : {kCsr, kCsc, kCoo, kBsr, kSell, kCsr64})
        for (int base = 0; base < 2; ++base)
            for (auto op : {CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_TRANSPOSE, CUSPARSE_OPERATION_CONJUGATE_TRANSPOSE}) {
                Sp A = randomSp<T>(m, n, 0.3);
                Fmt F;
                build<T>(F, A, kind, base, base == 1);
                const auto D = dense(A);
                const int xl = op == CUSPARSE_OPERATION_NON_TRANSPOSE ? n : m, yl = op == CUSPARSE_OPERATION_NON_TRANSPOSE ? m : n;
                std::vector<cd> x(static_cast<size_t>(xl)), y(static_cast<size_t>(yl));
                for (auto& e : x) e = rnd<T>();
                for (auto& e : y) e = rnd<T>();
                auto X = cast<T>(x), Y = cast<T>(y);
                cusparseDnVecDescr_t dx, dy;
                OK(cusparseCreateDnVec(&dx, xl, X.data(), Ty<T>::t));
                OK(cusparseCreateDnVec(&dy, yl, Y.data(), Ty<T>::t));
                const T al = mk<T>(rnd<T>()), be = mk<T>(rnd<T>());
                const std::string what = std::string("SpMV ") + kindName(kind) + " base " + std::to_string(base) + " op " + std::to_string(op);
                if (kind == kBsr && op != CUSPARSE_OPERATION_NON_TRANSPOSE) {
                    ST(cusparseSpMV(h, op, &al, F.d, dx, &be, dy, Ty<T>::t, CUSPARSE_SPMV_ALG_DEFAULT, nullptr), CUSPARSE_STATUS_NOT_SUPPORTED);
                } else {
                    size_t bsz = 99;
                    OK(cusparseSpMV_bufferSize(h, op, &al, F.d, dx, &be, dy, Ty<T>::t, CUSPARSE_SPMV_ALG_DEFAULT, &bsz));
                    DevBuf buf(bsz);
                    OK(cusparseSpMV_preprocess(h, op, &al, F.d, dx, &be, dy, Ty<T>::t, CUSPARSE_SPMV_ALG_DEFAULT, buf.p));
                    OK(cusparseSpMV(h, op, &al, F.d, dx, &be, dy, Ty<T>::t, CUSPARSE_SPMV_ALG_DEFAULT, buf.p));
                    auto want = matvec(D, m, n, op, x);
                    for (size_t i = 0; i < want.size(); ++i) want[i] = toc(al) * want[i] + toc(be) * y[i];
                    CHECK(relErr(back(Y), want) < Ty<T>::tol * 10, what);
                    // beta = 0 never reads y
                    for (auto& e : Y) e = mk<T>(cd(NAN, 0));
                    const T zero = mk<T>(0);
                    OK(cusparseSpMV(h, op, &al, F.d, dx, &zero, dy, Ty<T>::t, CUSPARSE_SPMV_ALG_DEFAULT, buf.p));
                    auto w0 = matvec(D, m, n, op, x);
                    for (auto& e : w0) e *= toc(al);
                    CHECK(relErr(back(Y), w0) < Ty<T>::tol * 10, what + " beta 0");
                }
                OK(cusparseDestroyDnVec(dx));
                OK(cusparseDestroyDnVec(dy));
            }
    // size mismatch, algorithm of another format
    Sp A = randomSp<T>(4, 3, 0.5);
    Fmt F;
    build<T>(F, A, kCsr, 0);
    std::vector<T> x(4), y(4);
    cusparseDnVecDescr_t dx, dy;
    OK(cusparseCreateDnVec(&dx, 4, x.data(), Ty<T>::t));
    OK(cusparseCreateDnVec(&dy, 4, y.data(), Ty<T>::t));
    const T one = mk<T>(1);
    ST(cusparseSpMV(h, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, F.d, dx, &one, dy, Ty<T>::t, CUSPARSE_SPMV_ALG_DEFAULT, nullptr),
       CUSPARSE_STATUS_INVALID_VALUE);
    ST(cusparseSpMV(h, CUSPARSE_OPERATION_TRANSPOSE, &one, F.d, dx, &one, dy, Ty<T>::t, CUSPARSE_SPMV_COO_ALG1, nullptr),
       CUSPARSE_STATUS_INVALID_VALUE);
    ST(cusparseSpMV(nullptr, CUSPARSE_OPERATION_TRANSPOSE, &one, F.d, dx, &one, dy, Ty<T>::t, CUSPARSE_SPMV_ALG_DEFAULT, nullptr),
       CUSPARSE_STATUS_NOT_INITIALIZED);
    OK(cusparseDestroyDnVec(dx));
    OK(cusparseDestroyDnVec(dy));
}
static void testSpMVMixed(cusparseHandle_t h) {
    // half matrix and vectors, single-precision compute, half output; through device memory
    Sp A = randomSp<float>(6, 5, 0.5);
    std::vector<uint16_t> av, xv(5), yv(6);
    std::vector<cd> x(5);
    for (auto& e : A.v) e = cd(std::round(e.real() * 8) / 8, 0);   // exactly representable
    for (auto e : A.v) {
        float f = static_cast<float>(e.real());
        uint32_t u;
        std::memcpy(&u, &f, 4);
        av.push_back(static_cast<uint16_t>(((u >> 16) & 0x8000) | ((((u >> 23) & 0xff) - 112) << 10) | ((u >> 13) & 0x3ff)));
        if (f == 0) av.back() = 0;
    }
    for (int i = 0; i < 5; ++i) {
        x[static_cast<size_t>(i)] = i + 1;
        const uint16_t enc[] = {0x3C00, 0x4000, 0x4200, 0x4400, 0x4500};   // 1..5
        xv[static_cast<size_t>(i)] = enc[i];
    }
    void *drp, *dci, *dv, *dx, *dy;
    cudaMalloc(&drp, A.rp.size() * 4);
    cudaMalloc(&dci, A.ci.size() * 4 + 4);
    cudaMalloc(&dv, av.size() * 2 + 2);
    cudaMalloc(&dx, 10);
    cudaMalloc(&dy, 12);
    cudaMemcpy(drp, A.rp.data(), A.rp.size() * 4, 1);
    cudaMemcpy(dci, A.ci.data(), A.ci.size() * 4, 1);
    cudaMemcpy(dv, av.data(), av.size() * 2, 1);
    cudaMemcpy(dx, xv.data(), 10, 1);
    cusparseSpMatDescr_t d;
    cusparseDnVecDescr_t X, Y;
    OK(cusparseCreateCsr(&d, 6, 5, A.nnz(), drp, dci, dv, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_16F));
    OK(cusparseCreateDnVec(&X, 5, dx, CUDA_R_16F));
    OK(cusparseCreateDnVec(&Y, 6, dy, CUDA_R_16F));
    const float one = 1, zero = 0;
    OK(cusparseSpMV(h, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, d, X, &zero, Y, CUDA_R_32F, CUSPARSE_SPMV_CSR_ALG1, nullptr));
    cudaMemcpy(yv.data(), dy, 12, 2);
    const auto want = matvec(dense(A), 6, 5, CUSPARSE_OPERATION_NON_TRANSPOSE, x);
    bool good = true;
    for (int i = 0; i < 6; ++i) {
        // decode half
        const uint16_t hv = yv[static_cast<size_t>(i)];
        const int e = (hv >> 10) & 0x1f, mnt = hv & 0x3ff;
        double val = e == 0 ? std::ldexp(mnt, -24) : std::ldexp(1024 + mnt, e - 25);
        if (hv & 0x8000) val = -val;
        good &= std::abs(val - want[static_cast<size_t>(i)].real()) <= 1e-3 * std::max(1.0, std::abs(want[static_cast<size_t>(i)].real()));
    }
    CHECK(good, "half SpMV through device memory");
    // half matrix with double compute is not a listed combination
    ST(cusparseSpMV(h, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, d, X, &zero, Y, CUDA_R_64F, CUSPARSE_SPMV_ALG_DEFAULT, nullptr),
       CUSPARSE_STATUS_NOT_SUPPORTED);
    OK(cusparseDestroySpMat(d));
    OK(cusparseDestroyDnVec(X));
    OK(cusparseDestroyDnVec(Y));
    for (void* p : {drp, dci, dv, dx, dy}) cudaFree(p);
    // real float matrix with complex vectors
    Sp B = randomSp<float>(5, 4, 0.6);
    Fmt F;
    build<float>(F, B, kCsr, 0);
    std::vector<cd> xc(4);
    for (auto& e : xc) e = cd(urand(), urand());
    auto Xc = cast<cf>(xc);
    std::vector<cf> Yc(5);
    cusparseDnVecDescr_t vx, vy;
    OK(cusparseCreateDnVec(&vx, 4, Xc.data(), CUDA_C_32F));
    OK(cusparseCreateDnVec(&vy, 5, Yc.data(), CUDA_C_32F));
    const cf c1(1, 0), c0(0, 0);
    OK(cusparseSpMV(h, CUSPARSE_OPERATION_NON_TRANSPOSE, &c1, F.d, vx, &c0, vy, CUDA_C_32F, CUSPARSE_SPMV_ALG_DEFAULT, nullptr));
    CHECK(relErr(back(Yc), matvec(dense(B), 5, 4, CUSPARSE_OPERATION_NON_TRANSPOSE, xc)) < 1e-5, "real A complex x SpMV");
    OK(cusparseDestroyDnVec(vx));
    OK(cusparseDestroyDnVec(vy));
}

// ── SpMM ────────────────────────────────────────────────────────────────────
// dense matrix element (i, j) of a column- or row-major array with leading dimension ld
static size_t at(bool colMajor, int64_t ld, int64_t i, int64_t j) { return static_cast<size_t>(colMajor ? j * ld + i : i * ld + j); }
template <class T> static void testSpMM(cusparseHandle_t h) {
    const int m = 8, k = 6, n = 3;
    for (Kind kind : {kCsr, kCsc, kCoo, kBsr})
        for (auto opA : {CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_TRANSPOSE, CUSPARSE_OPERATION_CONJUGATE_TRANSPOSE})
            for (auto opB : {CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_TRANSPOSE, CUSPARSE_OPERATION_CONJUGATE_TRANSPOSE})
                for (auto order : {CUSPARSE_ORDER_COL, CUSPARSE_ORDER_ROW}) {
                    const bool nA = opA == CUSPARSE_OPERATION_NON_TRANSPOSE;
                    Sp A = nA ? randomSp<T>(m, k, 0.35) : randomSp<T>(k, m, 0.35);
                    Fmt F;
                    build<T>(F, A, kind, kind == kCoo ? 1 : 0, opB == CUSPARSE_OPERATION_TRANSPOSE);
                    const auto D = dense(A);
                    const int br = opB == CUSPARSE_OPERATION_NON_TRANSPOSE ? k : n, bc = opB == CUSPARSE_OPERATION_NON_TRANSPOSE ? n : k;
                    const bool col = order == CUSPARSE_ORDER_COL;
                    const int ldb = (col ? br : bc) + 1, ldc = (col ? m : n) + 2;
                    std::vector<cd> Bv(static_cast<size_t>(ldb) * (col ? bc : br)), Cv(static_cast<size_t>(ldc) * (col ? n : m));
                    for (auto& e : Bv) e = rnd<T>();
                    for (auto& e : Cv) e = rnd<T>();
                    auto Bt = cast<T>(Bv), Ct = cast<T>(Cv);
                    cusparseDnMatDescr_t dB, dC;
                    OK(cusparseCreateDnMat(&dB, br, bc, ldb, Bt.data(), Ty<T>::t, order));
                    OK(cusparseCreateDnMat(&dC, m, n, ldc, Ct.data(), Ty<T>::t, order));
                    const T al = mk<T>(rnd<T>()), be = mk<T>(rnd<T>());
                    const std::string what = std::string("SpMM ") + kindName(kind) + " opA " + std::to_string(opA) + " opB " + std::to_string(opB) +
                                             (col ? " col" : " row");
                    if (kind == kBsr && !nA) {
                        ST(cusparseSpMM(h, opA, opB, &al, F.d, dB, &be, dC, Ty<T>::t, CUSPARSE_SPMM_ALG_DEFAULT, nullptr),
                           CUSPARSE_STATUS_NOT_SUPPORTED);
                    } else {
                        size_t bsz = 1;
                        OK(cusparseSpMM_bufferSize(h, opA, opB, &al, F.d, dB, &be, dC, Ty<T>::t, CUSPARSE_SPMM_ALG_DEFAULT, &bsz));
                        OK(cusparseSpMM(h, opA, opB, &al, F.d, dB, &be, dC, Ty<T>::t, CUSPARSE_SPMM_ALG_DEFAULT, nullptr));
                        std::vector<cd> got, want;
                        for (int i = 0; i < m; ++i)
                            for (int j = 0; j < n; ++j) {
                                cd s = 0;
                                for (int p = 0; p < k; ++p) {
                                    const cd a = nA ? D[static_cast<size_t>(i) * k + p] : opv(opA, D[static_cast<size_t>(p) * m + i]);
                                    const cd b = opB == CUSPARSE_OPERATION_NON_TRANSPOSE ? Bv[at(col, ldb, p, j)] : opv(opB, Bv[at(col, ldb, j, p)]);
                                    s += a * b;
                                }
                                want.push_back(toc(al) * s + toc(be) * Cv[at(col, ldc, i, j)]);
                                got.push_back(toc(Ct[at(col, ldc, i, j)]));
                            }
                        CHECK(relErr(got, want) < Ty<T>::tol * 10, what);
                        // the padding beyond the leading rows is untouched
                        bool pad = true;
                        for (int j = 0; j < (col ? n : m); ++j)
                            for (int r = col ? m : n; r < ldc; ++r) pad &= toc(Ct[static_cast<size_t>(j) * ldc + r]) == toc(mk<T>(Cv[static_cast<size_t>(j) * ldc + r]));
                        CHECK(pad, what + " padding");
                    }
                    OK(cusparseDestroyDnMat(dB));
                    OK(cusparseDestroyDnMat(dC));
                }
}
template <class T> static void testSpMMBatched(cusparseHandle_t h) {
    // C_i = A_i B_i, C_i = A B_i, C_i = A_i B (CSR and COO)
    const int m = 5, k = 4, n = 2, nb = 3;
    for (Kind kind : {kCsr, kCoo})
        for (int mode = 0; mode < 3; ++mode) {
            const int ba = mode == 1 ? 1 : nb, bb = mode == 2 ? 1 : nb;
            // A_i share their pattern (strided values); CSR offsets / columns shared (stride 0)
            Sp A = randomSp<T>(m, k, 0.5);
            const int nnz = A.nnz();
            std::vector<std::vector<cd>> Av(static_cast<size_t>(ba));
            std::vector<cd> allv;
            for (int b = 0; b < ba; ++b) {
                for (int q = 0; q < nnz; ++q) Av[static_cast<size_t>(b)].push_back(rnd<T>());
                allv.insert(allv.end(), Av[static_cast<size_t>(b)].begin(), Av[static_cast<size_t>(b)].end());
            }
            auto vals = cast<T>(allv);
            // the strides apply to the column (and COO row) indices as to the values: one copy per batch
            std::vector<int> rows, cols;
            for (int b = 0; b < ba; ++b)
                for (int i = 0; i < m; ++i)
                    for (int q = A.rp[i]; q < A.rp[i + 1]; ++q) {
                        rows.push_back(i);
                        cols.push_back(A.ci[static_cast<size_t>(q)]);
                    }
            cusparseSpMatDescr_t dA;
            if (kind == kCsr) {
                OK(cusparseCreateCsr(&dA, m, k, nnz, A.rp.data(), cols.data(), vals.data(), CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                                     CUSPARSE_INDEX_BASE_ZERO, Ty<T>::t));
                if (ba > 1) OK(cusparseCsrSetStridedBatch(dA, ba, 0, nnz));
            } else {
                OK(cusparseCreateCoo(&dA, m, k, nnz, rows.data(), cols.data(), vals.data(), CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, Ty<T>::t));
                if (ba > 1) OK(cusparseCooSetStridedBatch(dA, ba, nnz));
            }
            std::vector<cd> Bv(static_cast<size_t>(k) * n * bb), Cv(static_cast<size_t>(m) * n * nb);
            for (auto& e : Bv) e = rnd<T>();
            auto Bt = cast<T>(Bv);
            std::vector<T> Ct(Cv.size());
            cusparseDnMatDescr_t dB, dC;
            OK(cusparseCreateDnMat(&dB, k, n, k, Bt.data(), Ty<T>::t, CUSPARSE_ORDER_COL));
            OK(cusparseCreateDnMat(&dC, m, n, m, Ct.data(), Ty<T>::t, CUSPARSE_ORDER_COL));
            if (bb > 1) OK(cusparseDnMatSetStridedBatch(dB, bb, static_cast<int64_t>(k) * n));
            OK(cusparseDnMatSetStridedBatch(dC, nb, static_cast<int64_t>(m) * n));
            const T one = mk<T>(1), zero = mk<T>(0);
            OK(cusparseSpMM(h, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, dA, dB, &zero, dC, Ty<T>::t,
                            CUSPARSE_SPMM_ALG_DEFAULT, nullptr));
            std::vector<cd> want;
            for (int b = 0; b < nb; ++b) {
                Sp Ab = A;
                Ab.v = Av[static_cast<size_t>(ba == 1 ? 0 : b)];
                const auto D = dense(Ab);
                for (int j = 0; j < n; ++j)
                    for (int i = 0; i < m; ++i) {
                        cd s = 0;
                        for (int p = 0; p < k; ++p) s += D[static_cast<size_t>(i) * k + p] * Bv[static_cast<size_t>((bb == 1 ? 0 : b) * k * n + j * k + p)];
                        want.push_back(s);
                    }
            }
            CHECK(relErr(back(Ct), want) < Ty<T>::tol * 10, std::string("batched SpMM ") + kindName(kind) + " mode " + std::to_string(mode));
            OK(cusparseDestroySpMat(dA));
            OK(cusparseDestroyDnMat(dB));
            OK(cusparseDestroyDnMat(dC));
        }
}
static void testSpMMBlockedEll(cusparseHandle_t h) {
    // 6 x 6, block 2, 2 slots per block row; block row 1 uses one slot (-1 padding)
    std::vector<int> ellCol = {0, 2, 1, -1, 0, 1};
    const int bs = 2, ellCols = 4;
    std::vector<float> val(6 * ellCols);
    for (auto& v : val) v = static_cast<float>(urand());
    cusparseSpMatDescr_t A;
    OK(cusparseCreateBlockedEll(&A, 6, 6, bs, ellCols, ellCol.data(), val.data(), CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F));
    std::vector<double> D(36, 0);
    for (int I = 0; I < 3; ++I)
        for (int s = 0; s < 2; ++s) {
            const int J = ellCol[static_cast<size_t>(I * 2 + s)];
            if (J < 0) continue;
            for (int r = 0; r < bs; ++r)
                for (int c = 0; c < bs; ++c) D[static_cast<size_t>((I * bs + r) * 6 + J * bs + c)] = val[static_cast<size_t>((I * bs + r) * ellCols + s * bs + c)];
        }
    std::vector<float> B(12), C(12, 0);
    for (auto& b : B) b = static_cast<float>(urand());
    cusparseDnMatDescr_t dB, dC;
    OK(cusparseCreateDnMat(&dB, 6, 2, 6, B.data(), CUDA_R_32F, CUSPARSE_ORDER_COL));
    OK(cusparseCreateDnMat(&dC, 6, 2, 6, C.data(), CUDA_R_32F, CUSPARSE_ORDER_COL));
    const float one = 1, zero = 0;
    OK(cusparseSpMM(h, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, A, dB, &zero, dC, CUDA_R_32F,
                    CUSPARSE_SPMM_BLOCKED_ELL_ALG1, nullptr));
    double err = 0;
    for (int j = 0; j < 2; ++j)
        for (int i = 0; i < 6; ++i) {
            double s = 0;
            for (int p = 0; p < 6; ++p) s += D[static_cast<size_t>(i * 6 + p)] * B[static_cast<size_t>(j * 6 + p)];
            err = worse(err, std::abs(s - C[static_cast<size_t>(j * 6 + i)]));
        }
    CHECK(err < 1e-5, "Blocked-ELL SpMM");
    ST(cusparseSpMM(h, CUSPARSE_OPERATION_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, A, dB, &zero, dC, CUDA_R_32F,
                    CUSPARSE_SPMM_ALG_DEFAULT, nullptr),
       CUSPARSE_STATUS_NOT_SUPPORTED);
    // Blocked-ELL is not an SpMV format
    std::vector<float> x(6), y(6);
    cusparseDnVecDescr_t vx, vy;
    OK(cusparseCreateDnVec(&vx, 6, x.data(), CUDA_R_32F));
    OK(cusparseCreateDnVec(&vy, 6, y.data(), CUDA_R_32F));
    ST(cusparseSpMV(h, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, A, vx, &zero, vy, CUDA_R_32F, CUSPARSE_SPMV_ALG_DEFAULT, nullptr),
       CUSPARSE_STATUS_NOT_SUPPORTED);
    // dense -> Blocked-ELL round trip
    std::vector<float> Dd(36);
    for (int i = 0; i < 36; ++i) Dd[static_cast<size_t>(i)] = static_cast<float>(D[static_cast<size_t>((i % 6) * 6 + i / 6)]);   // col-major
    cusparseDnMatDescr_t dD;
    OK(cusparseCreateDnMat(&dD, 6, 6, 6, Dd.data(), CUDA_R_32F, CUSPARSE_ORDER_COL));
    std::vector<int> ec2(6, 77);
    std::vector<float> ev2(6 * ellCols, 9);
    cusparseSpMatDescr_t E;
    OK(cusparseCreateBlockedEll(&E, 6, 6, bs, ellCols, ec2.data(), ev2.data(), CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F));
    size_t bsz;
    OK(cusparseDenseToSparse_bufferSize(h, dD, E, CUSPARSE_DENSETOSPARSE_ALG_DEFAULT, &bsz));
    DevBuf buf(bsz);
    OK(cusparseDenseToSparse_analysis(h, dD, E, CUSPARSE_DENSETOSPARSE_ALG_DEFAULT, buf.p));
    OK(cusparseDenseToSparse_convert(h, dD, E, CUSPARSE_DENSETOSPARSE_ALG_DEFAULT, buf.p));
    CHECK(ec2 == ellCol, "dense -> Blocked-ELL columns");
    bool same = true;
    for (int I = 0; I < 3; ++I)
        for (int s = 0; s < 2; ++s)
            if (ellCol[static_cast<size_t>(I * 2 + s)] >= 0)
                for (int r = 0; r < bs; ++r)
                    for (int c = 0; c < bs; ++c)
                        same &= ev2[static_cast<size_t>((I * bs + r) * ellCols + s * bs + c)] == val[static_cast<size_t>((I * bs + r) * ellCols + s * bs + c)];
    CHECK(same, "dense -> Blocked-ELL values");
    for (auto d : {A, E}) OK(cusparseDestroySpMat(d));
    for (auto d : {dB, dC, dD}) OK(cusparseDestroyDnMat(d));
    OK(cusparseDestroyDnVec(vx));
    OK(cusparseDestroyDnVec(vy));
}

// ── SpSV / SpSM ─────────────────────────────────────────────────────────────
template <class T> static void testSpSV(cusparseHandle_t h) {
    const int n = 9;
    for (Kind kind : {kCsr, kCsc, kCoo, kSell})
        for (auto fill : {CUSPARSE_FILL_MODE_LOWER, CUSPARSE_FILL_MODE_UPPER})
            for (auto diag : {CUSPARSE_DIAG_TYPE_NON_UNIT, CUSPARSE_DIAG_TYPE_UNIT})
                for (auto op : {CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_TRANSPOSE, CUSPARSE_OPERATION_CONJUGATE_TRANSPOSE}) {
                    // a general matrix: the solve must use only the selected triangle
                    Sp A = randomSp<T>(n, n, 0.4, true, 3.0);
                    Fmt F;
                    build<T>(F, A, kind, 1);
                    OK(cusparseSpMatSetAttribute(F.d, CUSPARSE_SPMAT_FILL_MODE, &fill, sizeof(fill)));
                    OK(cusparseSpMatSetAttribute(F.d, CUSPARSE_SPMAT_DIAG_TYPE, &diag, sizeof(diag)));
                    auto D = dense(A);
                    for (int i = 0; i < n; ++i)
                        for (int j = 0; j < n; ++j) {
                            cd& a = D[static_cast<size_t>(i) * n + j];
                            if (fill == CUSPARSE_FILL_MODE_LOWER ? j > i : j < i) a = 0;
                            if (i == j && diag == CUSPARSE_DIAG_TYPE_UNIT) a = 1;
                        }
                    std::vector<cd> xv(static_cast<size_t>(n));
                    for (auto& e : xv) e = rnd<T>();
                    auto X = cast<T>(xv);
                    std::vector<T> Y(static_cast<size_t>(n));
                    cusparseDnVecDescr_t dx, dy;
                    OK(cusparseCreateDnVec(&dx, n, X.data(), Ty<T>::t));
                    OK(cusparseCreateDnVec(&dy, n, Y.data(), Ty<T>::t));
                    cusparseSpSVDescr_t sv;
                    OK(cusparseSpSV_createDescr(&sv));
                    const T al = mk<T>(rnd<T>());
                    size_t bsz = 0;
                    OK(cusparseSpSV_bufferSize(h, op, &al, F.d, dx, dy, Ty<T>::t, CUSPARSE_SPSV_ALG_DEFAULT, sv, &bsz));
                    CHECK(bsz > 0, "SpSV buffer");
                    DevBuf buf(bsz);
                    ST(cusparseSpSV_solve(h, op, &al, F.d, dx, dy, Ty<T>::t, CUSPARSE_SPSV_ALG_DEFAULT, sv), CUSPARSE_STATUS_INVALID_VALUE);
                    OK(cusparseSpSV_analysis(h, op, &al, F.d, dx, dy, Ty<T>::t, CUSPARSE_SPSV_ALG_DEFAULT, sv, buf.p));
                    OK(cusparseSpSV_solve(h, op, &al, F.d, dx, dy, Ty<T>::t, CUSPARSE_SPSV_ALG_DEFAULT, sv));
                    // op(A) y == alpha x
                    auto lhs = matvec(D, n, n, op, back(Y));
                    std::vector<cd> rhs = xv;
                    for (auto& e : rhs) e *= toc(al);
                    const std::string what = std::string("SpSV ") + kindName(kind) + " fill " + std::to_string(fill) + " diag " + std::to_string(diag) +
                                             " op " + std::to_string(op);
                    CHECK(relErr(lhs, rhs) < Ty<T>::tol * 10, what);
                    // in place
                    auto Xi = X;
                    cusparseDnVecDescr_t dxi;
                    OK(cusparseCreateDnVec(&dxi, n, Xi.data(), Ty<T>::t));
                    OK(cusparseSpSV_solve(h, op, &al, F.d, dxi, dxi, Ty<T>::t, CUSPARSE_SPSV_ALG_DEFAULT, sv));
                    CHECK(relErr(back(Xi), back(Y)) < Ty<T>::tol, what + " in place");
                    OK(cusparseDestroyDnVec(dxi));
                    // updateMatrix: new values in A's layout (CSR / COO keep the layout)
                    if (kind == kCsr && diag == CUSPARSE_DIAG_TYPE_NON_UNIT) {
                        std::vector<T> nv(static_cast<size_t>(A.nnz()));
                        std::memcpy(nv.data(), F.val.data(), nv.size() * sizeof(T));
                        for (auto& e : nv) e = e * mk<T>(2);
                        OK(cusparseSpSV_updateMatrix(h, sv, nv.data(), CUSPARSE_SPSV_UPDATE_GENERAL));
                        auto Y1 = Y;
                        OK(cusparseSpSV_solve(h, op, &al, F.d, dx, dy, Ty<T>::t, CUSPARSE_SPSV_ALG_DEFAULT, sv));
                        std::vector<cd> half = back(Y1);
                        for (auto& e : half) e *= 0.5;
                        CHECK(relErr(back(Y), half) < Ty<T>::tol * 10, what + " update general");
                        // diagonal update: n values
                        std::vector<T> dg(static_cast<size_t>(n), mk<T>(4));
                        OK(cusparseSpSV_updateMatrix(h, sv, dg.data(), CUSPARSE_SPSV_UPDATE_DIAGONAL));
                        OK(cusparseSpSV_solve(h, op, &al, F.d, dx, dy, Ty<T>::t, CUSPARSE_SPSV_ALG_DEFAULT, sv));
                        auto D2 = D;
                        for (auto& e : D2) e *= 2;
                        for (int i = 0; i < n; ++i) D2[static_cast<size_t>(i) * n + i] = 4;
                        CHECK(relErr(matvec(D2, n, n, op, back(Y)), rhs) < Ty<T>::tol * 10, what + " update diagonal");
                    }
                    OK(cusparseSpSV_destroyDescr(sv));
                    OK(cusparseDestroyDnVec(dx));
                    OK(cusparseDestroyDnVec(dy));
                }
}
template <class T> static void testSpSM(cusparseHandle_t h) {
    const int n = 7, nrhs = 3;
    for (Kind kind : {kCsr, kCsc, kCoo})
        for (auto fill : {CUSPARSE_FILL_MODE_LOWER, CUSPARSE_FILL_MODE_UPPER})
            for (auto opA : {CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_CONJUGATE_TRANSPOSE})
                for (auto opB : {CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_TRANSPOSE}) {
                    Sp A = randomSp<T>(n, n, 0.5, true, 3.0);
                    Fmt F;
                    build<T>(F, A, kind, 0);
                    OK(cusparseSpMatSetAttribute(F.d, CUSPARSE_SPMAT_FILL_MODE, &fill, sizeof(fill)));
                    auto D = dense(A);
                    for (int i = 0; i < n; ++i)
                        for (int j = 0; j < n; ++j)
                            if (fill == CUSPARSE_FILL_MODE_LOWER ? j > i : j < i) D[static_cast<size_t>(i) * n + j] = 0;
                    const bool bn = opB == CUSPARSE_OPERATION_NON_TRANSPOSE;
                    const int br = bn ? n : nrhs, bc = bn ? nrhs : n;
                    std::vector<cd> Bv(static_cast<size_t>(br) * bc);
                    for (auto& e : Bv) e = rnd<T>();
                    auto Bt = cast<T>(Bv);
                    std::vector<T> Ct(static_cast<size_t>(n) * nrhs);
                    cusparseDnMatDescr_t dB, dC;
                    OK(cusparseCreateDnMat(&dB, br, bc, br, Bt.data(), Ty<T>::t, CUSPARSE_ORDER_COL));
                    OK(cusparseCreateDnMat(&dC, n, nrhs, n, Ct.data(), Ty<T>::t, CUSPARSE_ORDER_COL));
                    cusparseSpSMDescr_t sm;
                    OK(cusparseSpSM_createDescr(&sm));
                    const T al = mk<T>(rnd<T>());
                    size_t bsz;
                    OK(cusparseSpSM_bufferSize(h, opA, opB, &al, F.d, dB, dC, Ty<T>::t, CUSPARSE_SPSM_ALG_DEFAULT, sm, &bsz));
                    DevBuf buf(bsz);
                    OK(cusparseSpSM_analysis(h, opA, opB, &al, F.d, dB, dC, Ty<T>::t, CUSPARSE_SPSM_ALG_DEFAULT, sm, buf.p));
                    OK(cusparseSpSM_solve(h, opA, opB, &al, F.d, dB, dC, Ty<T>::t, CUSPARSE_SPSM_ALG_DEFAULT, sm));
                    double err = 0;
                    for (int c = 0; c < nrhs; ++c) {
                        std::vector<cd> col(static_cast<size_t>(n)), rhs(static_cast<size_t>(n));
                        for (int i = 0; i < n; ++i) {
                            col[static_cast<size_t>(i)] = toc(Ct[static_cast<size_t>(c * n + i)]);
                            rhs[static_cast<size_t>(i)] = toc(al) * (bn ? Bv[static_cast<size_t>(c * n + i)] : Bv[static_cast<size_t>(i * nrhs + c)]);
                        }
                        err = worse(err, relErr(matvec(D, n, n, opA, col), rhs));
                    }
                    CHECK(err < Ty<T>::tol * 10, std::string("SpSM ") + kindName(kind) + " fill " + std::to_string(fill) + " opA " +
                                                     std::to_string(opA) + " opB " + std::to_string(opB));
                    OK(cusparseSpSM_destroyDescr(sm));
                    OK(cusparseDestroyDnMat(dB));
                    OK(cusparseDestroyDnMat(dC));
                }
}

// ── SDDMM ───────────────────────────────────────────────────────────────────
template <class T> static void testSDDMM(cusparseHandle_t h) {
    const int m = 6, n = 4, k = 5;
    for (Kind kind : {kCsr, kBsr})
        for (auto opA : {CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_TRANSPOSE})
            for (auto opB : {CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_TRANSPOSE}) {
                Sp C = randomSp<T>(m, n, 0.5);
                Fmt F;
                build<T>(F, C, kind, 1);
                const int ar = opA == CUSPARSE_OPERATION_NON_TRANSPOSE ? m : k, ac = opA == CUSPARSE_OPERATION_NON_TRANSPOSE ? k : m;
                const int br = opB == CUSPARSE_OPERATION_NON_TRANSPOSE ? k : n, bc = opB == CUSPARSE_OPERATION_NON_TRANSPOSE ? n : k;
                std::vector<cd> Av(static_cast<size_t>(ar) * ac), Bv(static_cast<size_t>(br) * bc);
                for (auto& e : Av) e = rnd<T>();
                for (auto& e : Bv) e = rnd<T>();
                auto At = cast<T>(Av), Bt = cast<T>(Bv);
                cusparseDnMatDescr_t dA, dB;
                OK(cusparseCreateDnMat(&dA, ar, ac, ac, At.data(), Ty<T>::t, CUSPARSE_ORDER_ROW));
                OK(cusparseCreateDnMat(&dB, br, bc, br, Bt.data(), Ty<T>::t, CUSPARSE_ORDER_COL));
                std::vector<T> old(F.val.size() / sizeof(T));
                std::memcpy(old.data(), F.val.data(), F.val.size());
                const T al = mk<T>(rnd<T>()), be = mk<T>(rnd<T>());
                size_t bsz;
                OK(cusparseSDDMM_bufferSize(h, opA, opB, &al, dA, dB, &be, F.d, Ty<T>::t, CUSPARSE_SDDMM_ALG_DEFAULT, &bsz));
                OK(cusparseSDDMM_preprocess(h, opA, opB, &al, dA, dB, &be, F.d, Ty<T>::t, CUSPARSE_SDDMM_ALG_DEFAULT, nullptr));
                OK(cusparseSDDMM(h, opA, opB, &al, dA, dB, &be, F.d, Ty<T>::t, CUSPARSE_SDDMM_ALG_DEFAULT, nullptr));
                // every stored entry (i, j): alpha (op(A) op(B))_ij + beta c_ij
                std::vector<T> now(old.size());
                std::memcpy(now.data(), F.val.data(), F.val.size());
                double err = 0;
                if (kind == kCsr) {
                    for (int i = 0; i < m; ++i)
                        for (int q = C.rp[i]; q < C.rp[i + 1]; ++q) {
                            const int j = C.ci[q];
                            cd s = 0;
                            for (int p = 0; p < k; ++p) {
                                const cd a = opA == CUSPARSE_OPERATION_NON_TRANSPOSE ? Av[static_cast<size_t>(i * ac + p)] : Av[static_cast<size_t>(p * ac + i)];
                                const cd b = opB == CUSPARSE_OPERATION_NON_TRANSPOSE ? Bv[static_cast<size_t>(j * br + p)] : Bv[static_cast<size_t>(p * br + j)];
                                s += a * b;
                            }
                            err = worse(err, std::abs(toc(now[static_cast<size_t>(q)]) - (toc(al) * s + toc(be) * toc(old[static_cast<size_t>(q)]))));
                        }
                } else {
                    // BSR 2x2 row-major blocks of the stored pattern
                    for (int I = 0; I < m / 2; ++I)
                        for (int K = F.off[static_cast<size_t>(I)] - 1; K < F.off[static_cast<size_t>(I) + 1] - 1; ++K)
                            for (int r = 0; r < 2; ++r)
                                for (int c = 0; c < 2; ++c) {
                                    const int i = I * 2 + r, j = (F.idx[static_cast<size_t>(K)] - 1) * 2 + c;
                                    cd s = 0;
                                    for (int p = 0; p < k; ++p) {
                                        const cd a = opA == CUSPARSE_OPERATION_NON_TRANSPOSE ? Av[static_cast<size_t>(i * ac + p)] : Av[static_cast<size_t>(p * ac + i)];
                                        const cd b = opB == CUSPARSE_OPERATION_NON_TRANSPOSE ? Bv[static_cast<size_t>(j * br + p)] : Bv[static_cast<size_t>(p * br + j)];
                                        s += a * b;
                                    }
                                    const size_t q = static_cast<size_t>(K * 4 + r * 2 + c);
                                    err = worse(err, std::abs(toc(now[q]) - (toc(al) * s + toc(be) * toc(old[q]))));
                                }
                }
                CHECK(err < Ty<T>::tol * 20, std::string("SDDMM ") + kindName(kind) + " opA " + std::to_string(opA) + " opB " + std::to_string(opB));
                OK(cusparseDestroyDnMat(dA));
                OK(cusparseDestroyDnMat(dB));
            }
}

// ── SpGEMM ──────────────────────────────────────────────────────────────────
template <class T> static void testSpGEMM(cusparseHandle_t h) {
    for (auto alg : {CUSPARSE_SPGEMM_DEFAULT, CUSPARSE_SPGEMM_ALG1, CUSPARSE_SPGEMM_ALG2, CUSPARSE_SPGEMM_ALG3})
        for (int base = 0; base < 2; ++base) {
            Sp A = randomSp<T>(7, 6, 0.3), B = randomSp<T>(6, 8, 0.3);
            Fmt FA, FB;
            build<T>(FA, A, kCsr, base);
            build<T>(FB, B, kCsr, base);
            std::vector<int> crp(8, 0);
            cusparseSpMatDescr_t dC;
            OK(cusparseCreateCsr(&dC, 7, 8, 0, crp.data(), nullptr, nullptr, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                                 base ? CUSPARSE_INDEX_BASE_ONE : CUSPARSE_INDEX_BASE_ZERO, Ty<T>::t));
            cusparseSpGEMMDescr_t g;
            OK(cusparseSpGEMM_createDescr(&g));
            const T al = mk<T>(rnd<T>()), be = mk<T>(0);
            const auto opN = CUSPARSE_OPERATION_NON_TRANSPOSE;
            size_t s1 = 0, s2 = 0, s3 = 0;
            OK(cusparseSpGEMM_workEstimation(h, opN, opN, &al, FA.d, FB.d, &be, dC, Ty<T>::t, alg, g, &s1, nullptr));
            DevBuf b1(s1);
            OK(cusparseSpGEMM_workEstimation(h, opN, opN, &al, FA.d, FB.d, &be, dC, Ty<T>::t, alg, g, &s1, b1.p));
            int64_t prods = -1;
            OK(cusparseSpGEMM_getNumProducts(g, &prods));
            int64_t wantProds = 0;
            for (int i = 0; i < 7; ++i)
                for (int q = A.rp[i]; q < A.rp[i + 1]; ++q) wantProds += B.rp[A.ci[q] + 1] - B.rp[A.ci[q]];
            CHECK(prods == wantProds, "SpGEMM products");
            if (alg == CUSPARSE_SPGEMM_ALG2 || alg == CUSPARSE_SPGEMM_ALG3) {
                OK(cusparseSpGEMM_estimateMemory(h, opN, opN, &al, FA.d, FB.d, &be, dC, Ty<T>::t, alg, g, 0.5f, &s3, nullptr, &s2));
                DevBuf b3(s3);
                OK(cusparseSpGEMM_estimateMemory(h, opN, opN, &al, FA.d, FB.d, &be, dC, Ty<T>::t, alg, g, 0.5f, &s3, b3.p, &s2));
                CHECK(s2 > 0, "estimateMemory");
            } else {
                ST(cusparseSpGEMM_estimateMemory(h, opN, opN, &al, FA.d, FB.d, &be, dC, Ty<T>::t, alg, g, 0.5f, &s3, nullptr, &s2),
                   CUSPARSE_STATUS_INVALID_VALUE);
                OK(cusparseSpGEMM_compute(h, opN, opN, &al, FA.d, FB.d, &be, dC, Ty<T>::t, alg, g, &s2, nullptr));
            }
            if (alg == CUSPARSE_SPGEMM_ALG1 && s2 > 1) {
                size_t small = 1;
                DevBuf tiny(1);
                ST(cusparseSpGEMM_compute(h, opN, opN, &al, FA.d, FB.d, &be, dC, Ty<T>::t, alg, g, &small, tiny.p),
                   CUSPARSE_STATUS_INSUFFICIENT_RESOURCES);
            }
            DevBuf b2(s2);
            OK(cusparseSpGEMM_compute(h, opN, opN, &al, FA.d, FB.d, &be, dC, Ty<T>::t, alg, g, &s2, b2.p));
            int64_t r, c, nnzC;
            OK(cusparseSpMatGetSize(dC, &r, &c, &nnzC));
            std::vector<int> cci(static_cast<size_t>(nnzC));
            std::vector<T> cv(static_cast<size_t>(nnzC));
            OK(cusparseCsrSetPointers(dC, crp.data(), cci.data(), cv.data()));
            OK(cusparseSpGEMM_copy(h, opN, opN, &al, FA.d, FB.d, &be, dC, Ty<T>::t, alg, g));
            // C == alpha A B (dense), its pattern the products' (sorted rows)
            Sp Cs;
            Cs.m = 7;
            Cs.n = 8;
            Cs.rp = shift(crp, -base);
            Cs.ci = shift(cci, -base);
            Cs.v = back(cv);
            bool sorted = Cs.rp[0] == 0 && Cs.rp[7] == nnzC;
            for (int i = 0; i < 7; ++i)
                for (int q = Cs.rp[i] + 1; q < Cs.rp[i + 1]; ++q) sorted &= Cs.ci[q - 1] < Cs.ci[q];
            CHECK(sorted, "SpGEMM C sorted");
            const auto DA = dense(A), DB = dense(B), DC = dense(Cs);
            std::vector<cd> want(56);
            for (int i = 0; i < 7; ++i)
                for (int j = 0; j < 8; ++j)
                    for (int p = 0; p < 6; ++p) want[static_cast<size_t>(i * 8 + j)] += toc(al) * DA[static_cast<size_t>(i * 6 + p)] * DB[static_cast<size_t>(p * 8 + j)];
            CHECK(relErr(DC, want) < Ty<T>::tol * 10, "SpGEMM alg " + std::to_string(alg) + " base " + std::to_string(base));
            {   // beta != 0: copy again over the values just written, C' = alpha A B + 2 C = 3 alpha A B
                const T two = mk<T>(2);
                OK(cusparseSpGEMM_copy(h, opN, opN, &al, FA.d, FB.d, &two, dC, Ty<T>::t, alg, g));
                Cs.v = back(cv);
                std::vector<cd> want3(want);
                for (auto& e : want3) e *= 3.0;
                CHECK(relErr(dense(Cs), want3) < Ty<T>::tol * 10, "SpGEMM copy beta 2 alg " + std::to_string(alg));
            }
            OK(cusparseSpGEMM_destroyDescr(g));
            OK(cusparseDestroySpMat(dC));
        }
}
template <class T> static void testSpGEMMreuse(cusparseHandle_t h) {
    Sp A = randomSp<T>(6, 5, 0.4), B = randomSp<T>(5, 6, 0.4);
    Fmt FA, FB;
    build<T>(FA, A, kCsr, 0);
    build<T>(FB, B, kCsr, 0);
    std::vector<int> crp(7);
    cusparseSpMatDescr_t dC;
    OK(cusparseCreateCsr(&dC, 6, 6, 0, crp.data(), nullptr, nullptr, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, Ty<T>::t));
    cusparseSpGEMMDescr_t g;
    OK(cusparseSpGEMM_createDescr(&g));
    const auto opN = CUSPARSE_OPERATION_NON_TRANSPOSE;
    const auto alg = CUSPARSE_SPGEMM_DEFAULT;
    size_t s1, s2, s3, s4, s5;
    OK(cusparseSpGEMMreuse_workEstimation(h, opN, opN, FA.d, FB.d, dC, alg, g, &s1, nullptr));
    DevBuf b1(s1);
    OK(cusparseSpGEMMreuse_workEstimation(h, opN, opN, FA.d, FB.d, dC, alg, g, &s1, b1.p));
    OK(cusparseSpGEMMreuse_nnz(h, opN, opN, FA.d, FB.d, dC, alg, g, &s2, nullptr, &s3, nullptr, &s4, nullptr));
    DevBuf b2(s2), b3(s3), b4(s4);
    OK(cusparseSpGEMMreuse_nnz(h, opN, opN, FA.d, FB.d, dC, alg, g, &s2, b2.p, &s3, b3.p, &s4, b4.p));
    int64_t r, c, nnzC;
    OK(cusparseSpMatGetSize(dC, &r, &c, &nnzC));
    std::vector<int> cci(static_cast<size_t>(nnzC));
    std::vector<T> cv(static_cast<size_t>(nnzC), mk<T>(1));
    OK(cusparseCsrSetPointers(dC, crp.data(), cci.data(), cv.data()));
    OK(cusparseSpGEMMreuse_copy(h, opN, opN, FA.d, FB.d, dC, alg, g, &s5, nullptr));
    DevBuf b5(s5);
    OK(cusparseSpGEMMreuse_copy(h, opN, opN, FA.d, FB.d, dC, alg, g, &s5, b5.p));
    for (int round = 0; round < 2; ++round) {
        // new values of A, then C = alpha A B + beta C
        for (auto& v : A.v) v = rnd<T>();
        auto av = cast<T>(A.v);
        std::memcpy(FA.val.data(), av.data(), FA.val.size());
        const T al = mk<T>(rnd<T>()), be = mk<T>(round ? rnd<T>() : cd(0));
        Sp Cold;
        Cold.m = Cold.n = 6;
        Cold.rp = crp;
        Cold.ci = cci;
        Cold.v = back(cv);
        const auto DCold = dense(Cold);
        OK(cusparseSpGEMMreuse_compute(h, opN, opN, &al, FA.d, FB.d, &be, dC, Ty<T>::t, alg, g));
        Sp Cs = Cold;
        Cs.v = back(cv);
        const auto DA = dense(A), DB = dense(B), DC = dense(Cs);
        std::vector<cd> want(36);
        for (int i = 0; i < 6; ++i)
            for (int j = 0; j < 6; ++j) {
                for (int p = 0; p < 5; ++p) want[static_cast<size_t>(i * 6 + j)] += toc(al) * DA[static_cast<size_t>(i * 5 + p)] * DB[static_cast<size_t>(p * 6 + j)];
                want[static_cast<size_t>(i * 6 + j)] += toc(be) * DCold[static_cast<size_t>(i * 6 + j)];
            }
        CHECK(relErr(DC, want) < Ty<T>::tol * 10, "SpGEMMreuse round " + std::to_string(round));
    }
    OK(cusparseSpGEMM_destroyDescr(g));
    OK(cusparseDestroySpMat(dC));
}

// ── sparse <-> dense, csr2csc ───────────────────────────────────────────────
template <class T> static void testConversions(cusparseHandle_t h) {
    const int m = 6, n = 7;
    for (Kind kind : {kCsr, kCsc, kCoo})
        for (auto order : {CUSPARSE_ORDER_COL, CUSPARSE_ORDER_ROW}) {
            Sp A = randomSp<T>(m, n, 0.35);
            Fmt F;
            build<T>(F, A, kind, 1);
            const bool col = order == CUSPARSE_ORDER_COL;
            const int ld = (col ? m : n) + 1;
            std::vector<T> Dd(static_cast<size_t>(ld) * (col ? n : m), mk<T>(7));
            cusparseDnMatDescr_t dD;
            OK(cusparseCreateDnMat(&dD, m, n, ld, Dd.data(), Ty<T>::t, order));
            size_t bsz;
            OK(cusparseSparseToDense_bufferSize(h, F.d, dD, CUSPARSE_SPARSETODENSE_ALG_DEFAULT, &bsz));
            OK(cusparseSparseToDense(h, F.d, dD, CUSPARSE_SPARSETODENSE_ALG_DEFAULT, nullptr));
            const auto D = dense(A);
            bool same = true;
            for (int i = 0; i < m; ++i)
                for (int j = 0; j < n; ++j) same &= std::abs(toc(Dd[at(col, ld, i, j)]) - D[static_cast<size_t>(i) * n + j]) < Ty<T>::tol;
            CHECK(same, std::string("SparseToDense ") + kindName(kind));
            // and back, into the same format
            Fmt G;
            std::vector<int> off(static_cast<size_t>(kind == kCsc ? n + 1 : kind == kCsr ? m + 1 : 0) + A.nnz());
            cusparseSpMatDescr_t S;
            const auto ib = CUSPARSE_INDEX_BASE_ONE;
            std::vector<int> ix(static_cast<size_t>(A.nnz())), coo(static_cast<size_t>(A.nnz()));
            std::vector<T> vv(static_cast<size_t>(A.nnz()));
            if (kind == kCsr) OK(cusparseCreateCsr(&S, m, n, 0, off.data(), nullptr, nullptr, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, ib, Ty<T>::t));
            else if (kind == kCsc) OK(cusparseCreateCsc(&S, m, n, 0, off.data(), nullptr, nullptr, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, ib, Ty<T>::t));
            else OK(cusparseCreateCoo(&S, m, n, 0, nullptr, nullptr, nullptr, CUSPARSE_INDEX_32I, ib, Ty<T>::t));
            OK(cusparseDenseToSparse_bufferSize(h, dD, S, CUSPARSE_DENSETOSPARSE_ALG_DEFAULT, &bsz));
            DevBuf buf(bsz);
            OK(cusparseDenseToSparse_analysis(h, dD, S, CUSPARSE_DENSETOSPARSE_ALG_DEFAULT, buf.p));
            int64_t r, c, nz;
            OK(cusparseSpMatGetSize(S, &r, &c, &nz));
            int structural = 0;
            for (const cd& x : D) structural += x != cd(0);
            CHECK(nz == structural, "DenseToSparse nnz");
            if (kind == kCoo) OK(cusparseCooSetPointers(S, coo.data(), ix.data(), vv.data()));
            else if (kind == kCsr) OK(cusparseCsrSetPointers(S, off.data(), ix.data(), vv.data()));
            else OK(cusparseCscSetPointers(S, off.data(), ix.data(), vv.data()));
            OK(cusparseDenseToSparse_convert(h, dD, S, CUSPARSE_DENSETOSPARSE_ALG_DEFAULT, buf.p));
            std::vector<T> D2(static_cast<size_t>(m) * n);
            cusparseDnMatDescr_t dD2;
            OK(cusparseCreateDnMat(&dD2, m, n, n, D2.data(), Ty<T>::t, CUSPARSE_ORDER_ROW));
            OK(cusparseSparseToDense(h, S, dD2, CUSPARSE_SPARSETODENSE_ALG_DEFAULT, nullptr));
            CHECK(relErr(back(D2), D) < Ty<T>::tol, std::string("DenseToSparse round trip ") + kindName(kind));
            OK(cusparseDestroySpMat(S));
            OK(cusparseDestroyDnMat(dD));
            OK(cusparseDestroyDnMat(dD2));
        }
    // Csr2cscEx2 with base one, numeric and symbolic
    Sp A = randomSp<T>(5, 8, 0.4);
    auto rp = shift(A.rp, 1), ci = shift(A.ci, 1);
    auto v = cast<T>(A.v);
    std::vector<int> cp(9), ri(static_cast<size_t>(A.nnz()) + 1);
    std::vector<T> cv(static_cast<size_t>(A.nnz()) + 1);
    size_t bsz;
    OK(cusparseCsr2cscEx2_bufferSize(h, 5, 8, A.nnz(), v.data(), rp.data(), ci.data(), cv.data(), cp.data(), ri.data(), Ty<T>::t,
                                     CUSPARSE_ACTION_NUMERIC, CUSPARSE_INDEX_BASE_ONE, CUSPARSE_CSR2CSC_ALG1, &bsz));
    DevBuf buf(bsz);
    OK(cusparseCsr2cscEx2(h, 5, 8, A.nnz(), v.data(), rp.data(), ci.data(), cv.data(), cp.data(), ri.data(), Ty<T>::t, CUSPARSE_ACTION_NUMERIC,
                          CUSPARSE_INDEX_BASE_ONE, CUSPARSE_CSR2CSC_ALG1, buf.p));
    bool good = cp[0] == 1 && cp[8] == A.nnz() + 1;
    const auto D = dense(A);
    for (int j = 0; j < 8; ++j)
        for (int q = cp[j] - 1; q < cp[j + 1] - 1; ++q) {
            good &= toc(cv[static_cast<size_t>(q)]) == toc(mk<T>(D[static_cast<size_t>((ri[q] - 1) * 8 + j)]));
            if (q > cp[j] - 1) good &= ri[q - 1] < ri[q];
        }
    CHECK(good, "Csr2cscEx2");
}

// ── legacy: BSR products ────────────────────────────────────────────────────
static cusparseMatDescr_t descr(int base, cusparseFillMode_t fill = CUSPARSE_FILL_MODE_LOWER, cusparseDiagType_t diag = CUSPARSE_DIAG_TYPE_NON_UNIT) {
    cusparseMatDescr_t d;
    cusparseCreateMatDescr(&d);
    cusparseSetMatIndexBase(d, base ? CUSPARSE_INDEX_BASE_ONE : CUSPARSE_INDEX_BASE_ZERO);
    cusparseSetMatFillMode(d, fill);
    cusparseSetMatDiagType(d, diag);
    return d;
}
// a random BSR (mb x nb blocks of bs) and its dense form; dir: block storage
struct BsrM {
    int mb, nb, bs;
    std::vector<int> rp, ci;
    std::vector<cd> v;
    std::vector<cd> D;   // row-major (mb*bs) x (nb*bs)
};
template <class T> static BsrM randomBsr(int mb, int nb, int bs, double density, bool rowDir, int base, bool diag = false, double boost = 0) {
    BsrM B{mb, nb, bs, {base}, {}, {}, std::vector<cd>(static_cast<size_t>(mb * bs) * nb * bs)};
    for (int I = 0; I < mb; ++I) {
        for (int J = 0; J < nb; ++J) {
            if (!((diag && I == J) || std::uniform_real_distribution<double>(0, 1)(rng) < density)) continue;
            B.ci.push_back(J + base);
            const size_t K = B.ci.size() - 1;
            B.v.resize(B.v.size() + static_cast<size_t>(bs * bs));
            for (int r = 0; r < bs; ++r)
                for (int c = 0; c < bs; ++c) {
                    cd x = rnd<T>();
                    if (I == J && r == c) x += boost;
                    B.v[K * bs * bs + (rowDir ? r * bs + c : c * bs + r)] = x;
                    B.D[static_cast<size_t>(I * bs + r) * nb * bs + J * bs + c] = x;
                }
        }
        B.rp.push_back(static_cast<int>(B.ci.size()) + base);
    }
    return B;
}
template <class T> static void testLegacyBsr(cusparseHandle_t h);
template <class T> struct Leg;
#define LEG(T, P)                                                                                                     \
    template <> struct Leg<T> {                                                                                       \
        static constexpr auto bsrmv = cusparse##P##bsrmv;                                                             \
        static constexpr auto bsrxmv = cusparse##P##bsrxmv;                                                           \
        static constexpr auto bsrmm = cusparse##P##bsrmm;                                                             \
        static constexpr auto gemvi = cusparse##P##gemvi;                                                             \
        static constexpr auto gemvi_bufferSize = cusparse##P##gemvi_bufferSize;                                       \
        static constexpr auto bsrsv2_bufferSize = cusparse##P##bsrsv2_bufferSize;                                     \
        static constexpr auto bsrsv2_analysis = cusparse##P##bsrsv2_analysis;                                         \
        static constexpr auto bsrsv2_solve = cusparse##P##bsrsv2_solve;                                               \
        static constexpr auto bsrsm2_bufferSize = cusparse##P##bsrsm2_bufferSize;                                     \
        static constexpr auto bsrsm2_analysis = cusparse##P##bsrsm2_analysis;                                         \
        static constexpr auto bsrsm2_solve = cusparse##P##bsrsm2_solve;                                               \
        static constexpr auto csrilu02_bufferSize = cusparse##P##csrilu02_bufferSize;                                 \
        static constexpr auto csrilu02_analysis = cusparse##P##csrilu02_analysis;                                     \
        static constexpr auto csrilu02 = cusparse##P##csrilu02;                                                       \
        static constexpr auto csrilu02_numericBoost = cusparse##P##csrilu02_numericBoost;                             \
        static constexpr auto csric02_bufferSize = cusparse##P##csric02_bufferSize;                                   \
        static constexpr auto csric02_analysis = cusparse##P##csric02_analysis;                                       \
        static constexpr auto csric02 = cusparse##P##csric02;                                                         \
        static constexpr auto bsrilu02_bufferSize = cusparse##P##bsrilu02_bufferSize;                                 \
        static constexpr auto bsrilu02_analysis = cusparse##P##bsrilu02_analysis;                                     \
        static constexpr auto bsrilu02 = cusparse##P##bsrilu02;                                                       \
        static constexpr auto bsric02_bufferSize = cusparse##P##bsric02_bufferSize;                                   \
        static constexpr auto bsric02_analysis = cusparse##P##bsric02_analysis;                                       \
        static constexpr auto bsric02 = cusparse##P##bsric02;                                                         \
        static constexpr auto gtsv2_bufferSizeExt = cusparse##P##gtsv2_bufferSizeExt;                                 \
        static constexpr auto gtsv2 = cusparse##P##gtsv2;                                                             \
        static constexpr auto gtsv2_nopivot = cusparse##P##gtsv2_nopivot;                                             \
        static constexpr auto gtsv2StridedBatch = cusparse##P##gtsv2StridedBatch;                                     \
        static constexpr auto gtsvInterleavedBatch_bufferSizeExt = cusparse##P##gtsvInterleavedBatch_bufferSizeExt;   \
        static constexpr auto gtsvInterleavedBatch = cusparse##P##gtsvInterleavedBatch;                               \
        static constexpr auto gpsvInterleavedBatch = cusparse##P##gpsvInterleavedBatch;                               \
        static constexpr auto csrgeam2_bufferSizeExt = cusparse##P##csrgeam2_bufferSizeExt;                           \
        static constexpr auto csrgeam2 = cusparse##P##csrgeam2;                                                       \
        static constexpr auto csr2bsr = cusparse##P##csr2bsr;                                                         \
        static constexpr auto bsr2csr = cusparse##P##bsr2csr;                                                         \
        static constexpr auto csr2gebsr_bufferSize = cusparse##P##csr2gebsr_bufferSize;                               \
        static constexpr auto csr2gebsr = cusparse##P##csr2gebsr;                                                     \
        static constexpr auto gebsr2csr = cusparse##P##gebsr2csr;                                                     \
        static constexpr auto gebsr2gebsr_bufferSize = cusparse##P##gebsr2gebsr_bufferSize;                           \
        static constexpr auto gebsr2gebsr = cusparse##P##gebsr2gebsr;                                                 \
        static constexpr auto gebsr2gebsc_bufferSize = cusparse##P##gebsr2gebsc_bufferSize;                           \
        static constexpr auto gebsr2gebsc = cusparse##P##gebsr2gebsc;                                                 \
        static constexpr auto csru2csr_bufferSizeExt = cusparse##P##csru2csr_bufferSizeExt;                           \
        static constexpr auto csru2csr = cusparse##P##csru2csr;                                                       \
        static constexpr auto csr2csru = cusparse##P##csr2csru;                                                       \
        static constexpr auto nnz = cusparse##P##nnz;                                                                 \
        static constexpr auto nnz_compress = cusparse##P##nnz_compress;                                               \
        static constexpr auto csr2csr_compress = cusparse##P##csr2csr_compress;                                       \
        static constexpr auto csrcolor = cusparse##P##csrcolor;                                                       \
    };
using cuC = cuComplex;
using cuZ = cuDoubleComplex;
LEG(float, S)
LEG(double, D)
LEG(cuC, C)
LEG(cuZ, Z)
#undef LEG
// the library's element type for T
template <class T> struct Lib { using type = T; };
template <> struct Lib<cf> { using type = cuComplex; };
template <> struct Lib<cz> { using type = cuDoubleComplex; };
template <class T> using L = typename Lib<T>::type;
template <class T> L<T>* lp(T* p) { return reinterpret_cast<L<T>*>(p); }
template <class T> const L<T>* lp(const T* p) { return reinterpret_cast<const L<T>*>(p); }

template <class T> static void testLegacyBsr(cusparseHandle_t h) {
    using F = Leg<L<T>>;
    for (int rowDir = 0; rowDir < 2; ++rowDir)
        for (int base = 0; base < 2; ++base) {
            const int mb = 3, nb = 4, bs = 3;
            const auto dir = rowDir ? CUSPARSE_DIRECTION_ROW : CUSPARSE_DIRECTION_COLUMN;
            BsrM B = randomBsr<T>(mb, nb, bs, 0.5, rowDir, base);
            auto v = cast<T>(B.v);
            cusparseMatDescr_t d = descr(base);
            const std::string tag = std::string(rowDir ? " row" : " col") + " base " + std::to_string(base);
            // bsrmv
            std::vector<cd> x(static_cast<size_t>(nb * bs)), y(static_cast<size_t>(mb * bs));
            for (auto& e : x) e = rnd<T>();
            for (auto& e : y) e = rnd<T>();
            auto X = cast<T>(x), Y = cast<T>(y);
            const T al = mk<T>(rnd<T>()), be = mk<T>(rnd<T>());
            OK(F::bsrmv(h, dir, CUSPARSE_OPERATION_NON_TRANSPOSE, mb, nb, static_cast<int>(B.ci.size()), lp(&al), d, lp(v.data()), B.rp.data(),
                        B.ci.data(), bs, lp(X.data()), lp(&be), lp(Y.data())));
            auto want = matvec(B.D, mb * bs, nb * bs, CUSPARSE_OPERATION_NON_TRANSPOSE, x);
            for (size_t i = 0; i < want.size(); ++i) want[i] = toc(al) * want[i] + toc(be) * y[i];
            CHECK(relErr(back(Y), want) < Ty<T>::tol * 10, "bsrmv" + tag);
            ST(F::bsrmv(h, dir, CUSPARSE_OPERATION_TRANSPOSE, mb, nb, static_cast<int>(B.ci.size()), lp(&al), d, lp(v.data()), B.rp.data(), B.ci.data(),
                        bs, lp(X.data()), lp(&be), lp(Y.data())),
               CUSPARSE_STATUS_NOT_SUPPORTED);
            // bsrxmv: only block row 1 (in the mask), with its end pointer one block short
            {
                const int I = 1;
                std::vector<int> mask = {I + base}, endp(B.rp.begin() + 1, B.rp.end());
                const int rowBlocks = B.rp[static_cast<size_t>(I) + 1] - B.rp[static_cast<size_t>(I)];
                if (rowBlocks > 0) endp[static_cast<size_t>(I)] -= 1;
                auto Y0 = Y;
                OK(F::bsrxmv(h, dir, CUSPARSE_OPERATION_NON_TRANSPOSE, 1, mb, nb, static_cast<int>(B.ci.size()), lp(&al), d, lp(v.data()), mask.data(),
                             B.rp.data(), endp.data(), B.ci.data(), bs, lp(X.data()), lp(&be), lp(Y.data())));
                bool good = true;
                for (int r = 0; r < mb * bs; ++r) {
                    if (r / bs != I) {
                        good &= toc(Y[static_cast<size_t>(r)]) == toc(Y0[static_cast<size_t>(r)]);
                        continue;
                    }
                    cd s = 0;
                    for (int K = B.rp[static_cast<size_t>(I)] - base; K < endp[static_cast<size_t>(I)] - base; ++K)
                        for (int c = 0; c < bs; ++c) s += B.D[static_cast<size_t>(r) * nb * bs + (B.ci[static_cast<size_t>(K)] - base) * bs + c] *
                                                          x[static_cast<size_t>((B.ci[static_cast<size_t>(K)] - base) * bs + c)];
                    good &= std::abs(toc(Y[static_cast<size_t>(r)]) - (toc(al) * s + toc(be) * toc(Y0[static_cast<size_t>(r)]))) < Ty<T>::tol * 10;
                }
                CHECK(good, "bsrxmv" + tag);
            }
            // bsrmm, op(B) N and T
            for (auto tB : {CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_TRANSPOSE}) {
                const int n = 2, k = nb * bs, m = mb * bs;
                const int ldb = tB == CUSPARSE_OPERATION_NON_TRANSPOSE ? k + 1 : n + 1, ldc = m + 1;
                std::vector<cd> Bv(static_cast<size_t>(ldb) * (tB == CUSPARSE_OPERATION_NON_TRANSPOSE ? n : k)), Cv(static_cast<size_t>(ldc) * n);
                for (auto& e : Bv) e = rnd<T>();
                for (auto& e : Cv) e = rnd<T>();
                auto Bt = cast<T>(Bv), Ct = cast<T>(Cv);
                OK(F::bsrmm(h, dir, CUSPARSE_OPERATION_NON_TRANSPOSE, tB, mb, n, nb, static_cast<int>(B.ci.size()), lp(&al), d, lp(v.data()), B.rp.data(),
                            B.ci.data(), bs, lp(Bt.data()), ldb, lp(&be), lp(Ct.data()), ldc));
                double err = 0;
                for (int j = 0; j < n; ++j)
                    for (int i = 0; i < m; ++i) {
                        cd s = 0;
                        for (int p = 0; p < k; ++p)
                            s += B.D[static_cast<size_t>(i) * k + p] *
                                 (tB == CUSPARSE_OPERATION_NON_TRANSPOSE ? Bv[static_cast<size_t>(j * ldb + p)] : Bv[static_cast<size_t>(p * ldb + j)]);
                        err = worse(err, std::abs(toc(Ct[static_cast<size_t>(j * ldc + i)]) - (toc(al) * s + toc(be) * Cv[static_cast<size_t>(j * ldc + i)])));
                    }
                CHECK(err < Ty<T>::tol * 20, "bsrmm" + tag);
            }
            // gemvi
            {
                const int m = 5, n = 6, lda = 7;
                std::vector<cd> A(static_cast<size_t>(lda) * n);
                for (auto& e : A) e = rnd<T>();
                auto At = cast<T>(A);
                for (auto tr : {CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_TRANSPOSE, CUSPARSE_OPERATION_CONJUGATE_TRANSPOSE}) {
                    const bool nt = tr == CUSPARSE_OPERATION_NON_TRANSPOSE;
                    std::vector<int> xi = {0 + base, 2 + base, 4 + base};
                    std::vector<cd> xv = {rnd<T>(), rnd<T>(), rnd<T>()};
                    auto Xv = cast<T>(xv);
                    std::vector<cd> yv(static_cast<size_t>(nt ? m : n));
                    for (auto& e : yv) e = rnd<T>();
                    auto Yv = cast<T>(yv);
                    int bsz = 0;
                    OK(F::gemvi_bufferSize(h, tr, m, n, 3, &bsz));
                    DevBuf buf(static_cast<size_t>(bsz));
                    OK(F::gemvi(h, tr, m, n, lp(&al), lp(At.data()), lda, 3, lp(Xv.data()), xi.data(), lp(&be), lp(Yv.data()),
                                base ? CUSPARSE_INDEX_BASE_ONE : CUSPARSE_INDEX_BASE_ZERO, buf.p));
                    std::vector<cd> w(yv.size());
                    for (size_t i = 0; i < w.size(); ++i) {
                        cd s = 0;
                        for (int q = 0; q < 3; ++q) {
                            const int j = xi[static_cast<size_t>(q)] - base;
                            s += (nt ? A[static_cast<size_t>(j * lda) + i] : opv(tr, A[i * lda + static_cast<size_t>(j)])) * xv[static_cast<size_t>(q)];
                        }
                        w[i] = toc(al) * s + toc(be) * yv[i];
                    }
                    CHECK(relErr(back(Yv), w) < Ty<T>::tol * 10, "gemvi op " + std::to_string(tr) + tag);
                }
            }
            cusparseDestroyMatDescr(d);
        }
}

// ── legacy: triangular solves and incomplete factorizations ─────────────────
template <class T> static void testLegacySolves(cusparseHandle_t h) {
    using F = Leg<L<T>>;
    const int mb = 4, bs = 2, n = mb * bs;
    for (int rowDir = 0; rowDir < 2; ++rowDir)
        for (auto fill : {CUSPARSE_FILL_MODE_LOWER, CUSPARSE_FILL_MODE_UPPER})
            for (auto diag : {CUSPARSE_DIAG_TYPE_NON_UNIT, CUSPARSE_DIAG_TYPE_UNIT})
                for (auto op : {CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_TRANSPOSE, CUSPARSE_OPERATION_CONJUGATE_TRANSPOSE}) {
                    const int base = rowDir;
                    const auto dir = rowDir ? CUSPARSE_DIRECTION_ROW : CUSPARSE_DIRECTION_COLUMN;
                    BsrM B = randomBsr<T>(mb, mb, bs, 0.5, rowDir, base, true, 4.0);
                    auto v = cast<T>(B.v);
                    cusparseMatDescr_t d = descr(base, fill, diag);
                    auto D = B.D;
                    for (int i = 0; i < n; ++i)
                        for (int j = 0; j < n; ++j) {
                            cd& a = D[static_cast<size_t>(i) * n + j];
                            if (fill == CUSPARSE_FILL_MODE_LOWER ? j > i : j < i) a = 0;
                            if (i == j && diag == CUSPARSE_DIAG_TYPE_UNIT) a = 1;
                        }
                    bsrsv2Info_t info;
                    OK(cusparseCreateBsrsv2Info(&info));
                    const int nnzb = static_cast<int>(B.ci.size());
                    int bsz = 0;
                    OK(F::bsrsv2_bufferSize(h, dir, op, mb, nnzb, d, lp(v.data()), B.rp.data(), B.ci.data(), bs, info, &bsz));
                    DevBuf buf(static_cast<size_t>(bsz));
                    OK(F::bsrsv2_analysis(h, dir, op, mb, nnzb, d, lp(v.data()), B.rp.data(), B.ci.data(), bs, info, CUSPARSE_SOLVE_POLICY_NO_LEVEL, buf.p));
                    int pos = 5;
                    OK(cusparseXbsrsv2_zeroPivot(h, info, &pos));
                    CHECK(pos == -1, "bsrsv2 no structural zero");
                    std::vector<cd> f(static_cast<size_t>(n));
                    for (auto& e : f) e = rnd<T>();
                    auto Fv = cast<T>(f);
                    std::vector<T> X(static_cast<size_t>(n));
                    const T al = mk<T>(rnd<T>());
                    ST(F::bsrsv2_solve(h, dir, op, mb, nnzb, lp(&al), d, lp(v.data()), B.rp.data(), B.ci.data(), bs, info, lp(Fv.data()), lp(X.data()),
                                       CUSPARSE_SOLVE_POLICY_USE_LEVEL, buf.p),
                       CUSPARSE_STATUS_INVALID_VALUE);   // analysed without levels
                    ST(F::bsrsv2_solve(h, dir, op, mb, nnzb, lp(&al), d, lp(v.data()), B.rp.data(), B.ci.data(), bs, info, lp(Fv.data()), lp(X.data()),
                                       CUSPARSE_SOLVE_POLICY_NO_LEVEL, static_cast<char*>(buf.p) + 64),
                       CUSPARSE_STATUS_INVALID_VALUE);   // buffer not 128-byte aligned
                    OK(F::bsrsv2_solve(h, dir, op, mb, nnzb, lp(&al), d, lp(v.data()), B.rp.data(), B.ci.data(), bs, info, lp(Fv.data()), lp(X.data()),
                                       CUSPARSE_SOLVE_POLICY_NO_LEVEL, buf.p));
                    std::vector<cd> rhs = f;
                    for (auto& e : rhs) e *= toc(al);
                    const std::string tag = std::string(rowDir ? " row" : " col") + " fill " + std::to_string(fill) + " diag " + std::to_string(diag) +
                                            " op " + std::to_string(op);
                    CHECK(relErr(matvec(D, n, n, op, back(X)), rhs) < Ty<T>::tol * 10, "bsrsv2" + tag);
                    OK(cusparseDestroyBsrsv2Info(info));
                    // bsrsm2 (op(A) = A only), op(X) N and T, in place
                    if (op == CUSPARSE_OPERATION_NON_TRANSPOSE)
                        for (auto tx : {CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_TRANSPOSE}) {
                            const int nrhs = 3;
                            const bool xn = tx == CUSPARSE_OPERATION_NON_TRANSPOSE;
                            const int ld = xn ? n : nrhs;
                            bsrsm2Info_t si;
                            OK(cusparseCreateBsrsm2Info(&si));
                            OK(F::bsrsm2_bufferSize(h, dir, op, tx, mb, nrhs, nnzb, d, lp(v.data()), B.rp.data(), B.ci.data(), bs, si, &bsz));
                            DevBuf b2(static_cast<size_t>(bsz));
                            OK(F::bsrsm2_analysis(h, dir, op, tx, mb, nrhs, nnzb, d, lp(v.data()), B.rp.data(), B.ci.data(), bs, si,
                                                  CUSPARSE_SOLVE_POLICY_USE_LEVEL, b2.p));
                            std::vector<cd> Bv(static_cast<size_t>(n) * nrhs);
                            for (auto& e : Bv) e = rnd<T>();
                            auto Bt = cast<T>(Bv);
                            OK(F::bsrsm2_solve(h, dir, op, tx, mb, nrhs, nnzb, lp(&al), d, lp(v.data()), B.rp.data(), B.ci.data(), bs, si, lp(Bt.data()), ld,
                                               lp(Bt.data()), ld, CUSPARSE_SOLVE_POLICY_USE_LEVEL, b2.p));
                            double err = 0;
                            for (int c = 0; c < nrhs; ++c) {
                                std::vector<cd> col(static_cast<size_t>(n)), r(static_cast<size_t>(n));
                                for (int i = 0; i < n; ++i) {
                                    // op(X) = alpha A^-1 op(B): X^T's column c is row c of X
                                    col[static_cast<size_t>(i)] = toc(Bt[static_cast<size_t>(xn ? c * ld + i : i * ld + c)]);
                                    r[static_cast<size_t>(i)] = toc(al) * Bv[static_cast<size_t>(xn ? c * ld + i : i * ld + c)];
                                }
                                err = worse(err, relErr(matvec(D, n, n, CUSPARSE_OPERATION_NON_TRANSPOSE, col), r));
                            }
                            CHECK(err < Ty<T>::tol * 10, "bsrsm2 in place op(X) " + std::to_string(tx) + tag);
                            OK(cusparseDestroyBsrsm2Info(si));
                        }
                    cusparseDestroyMatDescr(d);
                }
    // structural and numerical zero pivots (block row 2 has no diagonal block / a zero there)
    {
        const int base = 1;
        std::vector<int> rp = {1, 2, 3, 4}, ci = {1, 2, 2};   // block row 2 (0-based) stores only column block 1
        std::vector<T> v(12, mk<T>(1));
        cusparseMatDescr_t d = descr(base);
        bsrsv2Info_t info;
        OK(cusparseCreateBsrsv2Info(&info));
        DevBuf buf(4096);
        OK(F::bsrsv2_analysis(h, CUSPARSE_DIRECTION_ROW, CUSPARSE_OPERATION_NON_TRANSPOSE, 3, 3, d, lp(v.data()), rp.data(), ci.data(), 2, info,
                              CUSPARSE_SOLVE_POLICY_NO_LEVEL, buf.p));
        int pos = 0;
        ST(cusparseXbsrsv2_zeroPivot(h, info, &pos), CUSPARSE_STATUS_ZERO_PIVOT);
        CHECK(pos == 2 + base, "bsrsv2 structural zero position");
        OK(cusparseDestroyBsrsv2Info(info));
        cusparseDestroyMatDescr(d);
    }
    {   // every diagonal block stored, global row 3's diagonal value 0: analysis finds nothing, the solve reports block row 1
        const int base = 1;
        std::vector<int> rp = {1, 2, 3, 4}, ci = {1, 2, 3};
        std::vector<T> v(12, mk<T>(1));
        v[7] = mk<T>(0);   // block 1, entry (1, 1), row-major
        cusparseMatDescr_t d = descr(base);
        bsrsv2Info_t info;
        OK(cusparseCreateBsrsv2Info(&info));
        DevBuf buf(4096);
        OK(F::bsrsv2_analysis(h, CUSPARSE_DIRECTION_ROW, CUSPARSE_OPERATION_NON_TRANSPOSE, 3, 3, d, lp(v.data()), rp.data(), ci.data(), 2, info,
                              CUSPARSE_SOLVE_POLICY_NO_LEVEL, buf.p));
        int pos = 0;
        OK(cusparseXbsrsv2_zeroPivot(h, info, &pos));
        CHECK(pos == -1, "bsrsv2 numerical zero not structural");
        std::vector<T> f(6, mk<T>(1)), x(6);
        const T one = mk<T>(1);
        OK(F::bsrsv2_solve(h, CUSPARSE_DIRECTION_ROW, CUSPARSE_OPERATION_NON_TRANSPOSE, 3, 3, lp(&one), d, lp(v.data()), rp.data(), ci.data(), 2,
                           info, lp(f.data()), lp(x.data()), CUSPARSE_SOLVE_POLICY_NO_LEVEL, buf.p));
        ST(cusparseXbsrsv2_zeroPivot(h, info, &pos), CUSPARSE_STATUS_ZERO_PIVOT);
        CHECK(pos == 1 + base, "bsrsv2 numerical zero position");
        OK(cusparseDestroyBsrsv2Info(info));
        cusparseDestroyMatDescr(d);
    }
}
// ILU(0) / IC(0): on the pattern, (L U)_ij == a_ij (resp. (L L^H)_ij for the lower triangle)
template <class T> static void testLegacyFactor(cusparseHandle_t h) {
    using F = Leg<L<T>>;
    const int n = 10;
    for (int base = 0; base < 2; ++base) {
        // ILU(0)
        Sp A = randomSp<T>(n, n, 0.3, true, 5.0);
        auto v = cast<T>(A.v);
        auto rp = shift(A.rp, base), ci = shift(A.ci, base);
        cusparseMatDescr_t d = descr(base);
        csrilu02Info_t info;
        OK(cusparseCreateCsrilu02Info(&info));
        int bsz;
        OK(F::csrilu02_bufferSize(h, n, A.nnz(), d, lp(v.data()), rp.data(), ci.data(), info, &bsz));
        DevBuf buf(static_cast<size_t>(bsz));
        ST(F::csrilu02(h, n, A.nnz(), d, lp(v.data()), rp.data(), ci.data(), info, CUSPARSE_SOLVE_POLICY_NO_LEVEL, buf.p),
           CUSPARSE_STATUS_INVALID_VALUE);   // no analysis yet
        OK(F::csrilu02_analysis(h, n, A.nnz(), d, lp(v.data()), rp.data(), ci.data(), info, CUSPARSE_SOLVE_POLICY_USE_LEVEL, buf.p));
        OK(F::csrilu02(h, n, A.nnz(), d, lp(v.data()), rp.data(), ci.data(), info, CUSPARSE_SOLVE_POLICY_NO_LEVEL, buf.p));
        int pos;
        OK(cusparseXcsrilu02_zeroPivot(h, info, &pos));
        CHECK(pos == -1, "csrilu02 no zero pivot");
        Sp Fm = A;
        Fm.v = back(v);
        const auto LU = dense(Fm), DA = dense(A);
        double err = 0;
        for (int i = 0; i < n; ++i)
            for (int q = A.rp[i]; q < A.rp[i + 1]; ++q) {
                const int j = A.ci[q];
                cd s = 0;
                for (int p = 0; p <= std::min(i, j); ++p) {
                    const cd l = p == i ? cd(1) : LU[static_cast<size_t>(i) * n + p];
                    s += l * LU[static_cast<size_t>(p) * n + j];
                }
                err = worse(err, std::abs(s - DA[static_cast<size_t>(i) * n + j]));
            }
        CHECK(err < Ty<T>::tol * 50, "csrilu02 LU == A on the pattern, base " + std::to_string(base));
        // numeric boost replaces a tiny pivot; without it, a zero pivot is reported
        {
            std::vector<int> r2 = {base, 2 + base, 4 + base}, c2 = {base, 1 + base, base, 1 + base};
            std::vector<T> v2 = {mk<T>(1), mk<T>(2), mk<T>(0.5), mk<T>(1)};   // u11 = 1 - 0.5*2 = 0
            csrilu02Info_t i2;
            OK(cusparseCreateCsrilu02Info(&i2));
            OK(F::csrilu02_analysis(h, 2, 4, d, lp(v2.data()), r2.data(), c2.data(), i2, CUSPARSE_SOLVE_POLICY_NO_LEVEL, buf.p));
            auto v3 = v2;
            OK(F::csrilu02(h, 2, 4, d, lp(v3.data()), r2.data(), c2.data(), i2, CUSPARSE_SOLVE_POLICY_NO_LEVEL, buf.p));
            ST(cusparseXcsrilu02_zeroPivot(h, i2, &pos), CUSPARSE_STATUS_ZERO_PIVOT);
            CHECK(pos == 1 + base, "csrilu02 zero pivot position");
            double tol = 1e-3;
            L<T> boostVal;
            T b7 = mk<T>(7);
            std::memcpy(&boostVal, &b7, sizeof(T));
            OK(F::csrilu02_numericBoost(h, i2, 1, &tol, &boostVal));
            v3 = v2;
            OK(F::csrilu02(h, 2, 4, d, lp(v3.data()), r2.data(), c2.data(), i2, CUSPARSE_SOLVE_POLICY_NO_LEVEL, buf.p));
            OK(cusparseXcsrilu02_zeroPivot(h, i2, &pos));
            CHECK(toc(v3[3]) == cd(7, 0), "csrilu02 boost value");
            OK(cusparseDestroyCsrilu02Info(i2));
        }
        OK(cusparseDestroyCsrilu02Info(info));
        // IC(0) of a Hermitian positive definite matrix (upper triangle garbage, must be untouched)
        Sp H = randomSp<T>(n, n, 0.3, true, 0);
        auto DH = dense(H);
        std::vector<cd> Hm(static_cast<size_t>(n) * n);
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j) Hm[static_cast<size_t>(i) * n + j] = DH[static_cast<size_t>(i) * n + j] + std::conj(DH[static_cast<size_t>(j) * n + i]);
        for (int i = 0; i < n; ++i) Hm[static_cast<size_t>(i) * n + i] = cd(2.0 * n, 0);
        Sp S;
        S.m = S.n = n;
        S.rp.push_back(0);
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j)
                if (Hm[static_cast<size_t>(i) * n + j] != cd(0)) {
                    S.ci.push_back(j);
                    S.v.push_back(j > i ? cd(99, 99) : Hm[static_cast<size_t>(i) * n + j]);
                }
            S.rp.push_back(static_cast<int>(S.ci.size()));
        }
        auto sv = cast<T>(S.v);
        auto srp = shift(S.rp, base), sci = shift(S.ci, base);
        csric02Info_t ic;
        OK(cusparseCreateCsric02Info(&ic));
        OK(F::csric02_bufferSize(h, n, S.nnz(), d, lp(sv.data()), srp.data(), sci.data(), ic, &bsz));
        DevBuf b2(static_cast<size_t>(bsz));
        OK(F::csric02_analysis(h, n, S.nnz(), d, lp(sv.data()), srp.data(), sci.data(), ic, CUSPARSE_SOLVE_POLICY_NO_LEVEL, b2.p));
        OK(F::csric02(h, n, S.nnz(), d, lp(sv.data()), srp.data(), sci.data(), ic, CUSPARSE_SOLVE_POLICY_NO_LEVEL, b2.p));
        OK(cusparseXcsric02_zeroPivot(h, ic, &pos));
        Sp Ls = S;
        Ls.v = back(sv);
        const auto Ld = dense(Ls);
        err = 0;
        bool upper = true;
        for (int i = 0; i < n; ++i)
            for (int q = S.rp[i]; q < S.rp[i + 1]; ++q) {
                const int j = S.ci[q];
                if (j > i) {
                    upper &= Ls.v[static_cast<size_t>(q)] == toc(mk<T>(cd(99, 99)));
                    continue;
                }
                cd s = 0;
                for (int p = 0; p <= j; ++p) s += Ld[static_cast<size_t>(i) * n + p] * std::conj(Ld[static_cast<size_t>(j) * n + p]);
                err = worse(err, std::abs(s - Hm[static_cast<size_t>(i) * n + j]));
            }
        CHECK(err < Ty<T>::tol * 50, "csric02 L L^H == A on the lower pattern, base " + std::to_string(base));
        CHECK(upper, "csric02 leaves the strict upper triangle");
        OK(cusparseDestroyCsric02Info(ic));
        // block versions equal the scalar factorization of the expanded matrix
        for (int rowDir = 0; rowDir < 2; ++rowDir) {
            const auto dir = rowDir ? CUSPARSE_DIRECTION_ROW : CUSPARSE_DIRECTION_COLUMN;
            BsrM B = randomBsr<T>(4, 4, 2, 0.4, rowDir, base, true, 6.0);
            auto bv = cast<T>(B.v);
            bsrilu02Info_t bi;
            OK(cusparseCreateBsrilu02Info(&bi));
            OK(F::bsrilu02_bufferSize(h, dir, 4, static_cast<int>(B.ci.size()), d, lp(bv.data()), B.rp.data(), B.ci.data(), 2, bi, &bsz));
            DevBuf b3(static_cast<size_t>(bsz));
            OK(F::bsrilu02_analysis(h, dir, 4, static_cast<int>(B.ci.size()), d, lp(bv.data()), B.rp.data(), B.ci.data(), 2, bi,
                                    CUSPARSE_SOLVE_POLICY_NO_LEVEL, b3.p));
            OK(F::bsrilu02(h, dir, 4, static_cast<int>(B.ci.size()), d, lp(bv.data()), B.rp.data(), B.ci.data(), 2, bi, CUSPARSE_SOLVE_POLICY_NO_LEVEL,
                           b3.p));
            // scalar CSR of the expanded blocks
            Sp E;
            E.m = E.n = 8;
            E.rp.push_back(0);
            std::vector<size_t> where;
            for (int i = 0; i < 8; ++i) {
                const int I = i / 2, r = i % 2;
                for (int K = B.rp[static_cast<size_t>(I)] - base; K < B.rp[static_cast<size_t>(I) + 1] - base; ++K)
                    for (int c = 0; c < 2; ++c) {
                        E.ci.push_back((B.ci[static_cast<size_t>(K)] - base) * 2 + c);
                        const size_t at2 = static_cast<size_t>(K) * 4 + (rowDir ? r * 2 + c : c * 2 + r);
                        E.v.push_back(B.v[at2]);
                        where.push_back(at2);
                    }
                E.rp.push_back(static_cast<int>(E.ci.size()));
            }
            auto ev = cast<T>(E.v);
            cusparseMatDescr_t d0 = descr(0);
            csrilu02Info_t si;
            OK(cusparseCreateCsrilu02Info(&si));
            OK(F::csrilu02_analysis(h, 8, E.nnz(), d0, lp(ev.data()), E.rp.data(), E.ci.data(), si, CUSPARSE_SOLVE_POLICY_NO_LEVEL, b3.p));
            OK(F::csrilu02(h, 8, E.nnz(), d0, lp(ev.data()), E.rp.data(), E.ci.data(), si, CUSPARSE_SOLVE_POLICY_NO_LEVEL, b3.p));
            double e2 = 0;
            for (size_t q = 0; q < where.size(); ++q) e2 = std::max(e2, std::abs(toc(ev[q]) - toc(bv[where[q]])));
            CHECK(e2 < Ty<T>::tol, "bsrilu02 == expanded csrilu02");
            OK(cusparseDestroyCsrilu02Info(si));
            OK(cusparseDestroyBsrilu02Info(bi));
            // bsric02 of a block Hermitian matrix vs csric02 of its expansion
            std::vector<cd> Hb(64);
            for (int i = 0; i < 8; ++i)
                for (int j = 0; j < 8; ++j) Hb[static_cast<size_t>(i * 8 + j)] = B.D[static_cast<size_t>(i * 8 + j)] + std::conj(B.D[static_cast<size_t>(j * 8 + i)]);
            for (int i = 0; i < 8; ++i) Hb[static_cast<size_t>(i * 9)] = cd(40, 0);
            // the block pattern symmetrized
            std::vector<int> brp = {base}, bci;
            std::vector<cd> bvals;
            for (int I = 0; I < 4; ++I) {
                for (int J = 0; J < 4; ++J) {
                    bool any = false;
                    for (int r = 0; r < 2; ++r)
                        for (int c = 0; c < 2; ++c) any |= Hb[static_cast<size_t>((I * 2 + r) * 8 + J * 2 + c)] != cd(0);
                    if (!any) continue;
                    bci.push_back(J + base);
                    for (int s2 = 0; s2 < 4; ++s2) {
                        const int r = rowDir ? s2 / 2 : s2 % 2, c = rowDir ? s2 % 2 : s2 / 2;
                        bvals.push_back(Hb[static_cast<size_t>((I * 2 + r) * 8 + J * 2 + c)]);
                    }
                }
                brp.push_back(static_cast<int>(bci.size()) + base);
            }
            auto hv = cast<T>(bvals);
            bsric02Info_t bic;
            OK(cusparseCreateBsric02Info(&bic));
            OK(F::bsric02_bufferSize(h, dir, 4, static_cast<int>(bci.size()), d, lp(hv.data()), brp.data(), bci.data(), 2, bic, &bsz));
            DevBuf b4(static_cast<size_t>(bsz));
            OK(F::bsric02_analysis(h, dir, 4, static_cast<int>(bci.size()), d, lp(hv.data()), brp.data(), bci.data(), 2, bic,
                                   CUSPARSE_SOLVE_POLICY_NO_LEVEL, b4.p));
            OK(F::bsric02(h, dir, 4, static_cast<int>(bci.size()), d, lp(hv.data()), brp.data(), bci.data(), 2, bic, CUSPARSE_SOLVE_POLICY_NO_LEVEL, b4.p));
            OK(cusparseXbsric02_zeroPivot(h, bic, &pos));
            // L L^H == H on the expanded lower pattern
            std::vector<cd> Lb(64);
            for (int I = 0; I < 4; ++I)
                for (int K = brp[static_cast<size_t>(I)] - base; K < brp[static_cast<size_t>(I) + 1] - base; ++K)
                    for (int s2 = 0; s2 < 4; ++s2) {
                        const int r = rowDir ? s2 / 2 : s2 % 2, c = rowDir ? s2 % 2 : s2 / 2;
                        const int i = I * 2 + r, j = (bci[static_cast<size_t>(K)] - base) * 2 + c;
                        if (j <= i) Lb[static_cast<size_t>(i * 8 + j)] = toc(hv[static_cast<size_t>(K * 4 + s2)]);
                    }
            double e3 = 0;
            for (int i = 0; i < 8; ++i)
                for (int j = 0; j <= i; ++j) {
                    if (Hb[static_cast<size_t>(i * 8 + j)] == cd(0) && Lb[static_cast<size_t>(i * 8 + j)] == cd(0)) continue;
                    bool inPattern = false;
                    for (int K = brp[static_cast<size_t>(i / 2)] - base; K < brp[static_cast<size_t>(i / 2) + 1] - base; ++K)
                        inPattern |= bci[static_cast<size_t>(K)] - base == j / 2;
                    if (!inPattern) continue;
                    cd s = 0;
                    for (int p = 0; p <= j; ++p) s += Lb[static_cast<size_t>(i * 8 + p)] * std::conj(Lb[static_cast<size_t>(j * 8 + p)]);
                    e3 = std::max(e3, std::abs(s - Hb[static_cast<size_t>(i * 8 + j)]));
                }
            CHECK(e3 < Ty<T>::tol * 50, "bsric02 L L^H == A on the pattern");
            OK(cusparseDestroyBsric02Info(bic));
            cusparseDestroyMatDescr(d0);
        }
        cusparseDestroyMatDescr(d);
    }
}

// ── legacy: banded solvers ──────────────────────────────────────────────────
template <class T> static void testLegacyBanded(cusparseHandle_t h) {
    using F = Leg<L<T>>;
    const int m = 9, nrhs = 2, ldb = 11;
    std::vector<cd> dl(m), dd(m), du(m);
    for (int i = 0; i < m; ++i) {
        dl[static_cast<size_t>(i)] = i ? rnd<T>() : cd(0);
        dd[static_cast<size_t>(i)] = i == 0 ? cd(0) : rnd<T>() * 0.1;   // zero / weak diagonal: pivoting needed
        du[static_cast<size_t>(i)] = i + 1 < m ? rnd<T>() : cd(0);
    }
    auto tri = [&](const std::vector<cd>& x, int i) {
        cd s = dd[static_cast<size_t>(i)] * x[static_cast<size_t>(i)];
        if (i) s += dl[static_cast<size_t>(i)] * x[static_cast<size_t>(i) - 1];
        if (i + 1 < m) s += du[static_cast<size_t>(i)] * x[static_cast<size_t>(i) + 1];
        return s;
    };
    auto DL = cast<T>(dl), DD = cast<T>(dd), DU = cast<T>(du);
    std::vector<cd> Bv(static_cast<size_t>(ldb) * nrhs);
    for (auto& e : Bv) e = rnd<T>();
    auto Bt = cast<T>(Bv);
    size_t bsz;
    OK(F::gtsv2_bufferSizeExt(h, m, nrhs, lp(DL.data()), lp(DD.data()), lp(DU.data()), lp(Bt.data()), ldb, &bsz));
    DevBuf buf(bsz);
    OK(F::gtsv2(h, m, nrhs, lp(DL.data()), lp(DD.data()), lp(DU.data()), lp(Bt.data()), ldb, buf.p));
    double err = 0;
    for (int c = 0; c < nrhs; ++c) {
        std::vector<cd> x(static_cast<size_t>(m));
        for (int i = 0; i < m; ++i) x[static_cast<size_t>(i)] = toc(Bt[static_cast<size_t>(c * ldb + i)]);
        for (int i = 0; i < m; ++i) err = worse(err, std::abs(tri(x, i) - Bv[static_cast<size_t>(c * ldb + i)]));
        for (int i = m; i < ldb; ++i) err = worse(err, std::abs(toc(Bt[static_cast<size_t>(c * ldb + i)]) - Bv[static_cast<size_t>(c * ldb + i)]));
    }
    CHECK(err < Ty<T>::tol * 100, "gtsv2 (pivoting)");
    ST(F::gtsv2(h, 2, nrhs, lp(DL.data()), lp(DD.data()), lp(DU.data()), lp(Bt.data()), ldb, buf.p), CUSPARSE_STATUS_INVALID_VALUE);
    // a diagonally dominant system for the solvers without pivoting
    for (int i = 0; i < m; ++i) dd[static_cast<size_t>(i)] += 4;   // (the zero first pivot included)
    DD = cast<T>(dd);
    Bt = cast<T>(Bv);
    OK(F::gtsv2_nopivot(h, m, nrhs, lp(DL.data()), lp(DD.data()), lp(DU.data()), lp(Bt.data()), ldb, buf.p));
    err = 0;
    for (int c = 0; c < nrhs; ++c) {
        std::vector<cd> x(static_cast<size_t>(m));
        for (int i = 0; i < m; ++i) x[static_cast<size_t>(i)] = toc(Bt[static_cast<size_t>(c * ldb + i)]);
        for (int i = 0; i < m; ++i) err = worse(err, std::abs(tri(x, i) - Bv[static_cast<size_t>(c * ldb + i)]));
    }
    CHECK(err < Ty<T>::tol * 100, "gtsv2_nopivot");
    // strided batch: system b at offset b * stride
    {
        const int batch = 3, stride = m + 2;
        std::vector<T> sl(static_cast<size_t>(batch * stride)), sd(sl.size()), su(sl.size()), sx(sl.size());
        std::vector<cd> rhs(sl.size());
        for (int b = 0; b < batch; ++b)
            for (int i = 0; i < m; ++i) {
                const size_t o = static_cast<size_t>(b * stride + i);
                sl[o] = DL[static_cast<size_t>(i)];
                sd[o] = mk<T>(dd[static_cast<size_t>(i)] + cd(b, 0));
                su[o] = DU[static_cast<size_t>(i)];
                rhs[o] = rnd<T>();
                sx[o] = mk<T>(rhs[o]);
            }
        OK(F::gtsv2StridedBatch(h, m, lp(sl.data()), lp(sd.data()), lp(su.data()), lp(sx.data()), batch, stride, buf.p));
        err = 0;
        for (int b = 0; b < batch; ++b)
            for (int i = 0; i < m; ++i) {
                const size_t o = static_cast<size_t>(b * stride + i);
                cd s = toc(sd[o]) * toc(sx[o]);
                if (i) s += toc(sl[o]) * toc(sx[o - 1]);
                if (i + 1 < m) s += toc(su[o]) * toc(sx[o + 1]);
                err = worse(err, std::abs(s - rhs[o]));
            }
        CHECK(err < Ty<T>::tol * 100, "gtsv2StridedBatch");
    }
    // interleaved: element i of system b at i * batch + b; algorithms 0, 1, 2
    for (int algo = 0; algo < 3; ++algo) {
        const int batch = 4;
        std::vector<T> il(static_cast<size_t>(m * batch)), id(il.size()), iu(il.size()), ix(il.size());
        std::vector<cd> rhs(il.size());
        for (int b = 0; b < batch; ++b)
            for (int i = 0; i < m; ++i) {
                const size_t o = static_cast<size_t>(i * batch + b);
                il[o] = i ? mk<T>(rnd<T>()) : mk<T>(0);
                id[o] = mk<T>(rnd<T>() + (algo == 0 ? cd(4, 0) : cd(0)));
                iu[o] = i + 1 < m ? mk<T>(rnd<T>()) : mk<T>(0);
                rhs[o] = rnd<T>();
                ix[o] = mk<T>(rhs[o]);
            }
        auto il0 = il, id0 = id, iu0 = iu;
        OK(F::gtsvInterleavedBatch_bufferSizeExt(h, algo, m, lp(il.data()), lp(id.data()), lp(iu.data()), lp(ix.data()), batch, &bsz));
        DevBuf b2(bsz);
        OK(F::gtsvInterleavedBatch(h, algo, m, lp(il.data()), lp(id.data()), lp(iu.data()), lp(ix.data()), batch, b2.p));
        err = 0;
        for (int b = 0; b < batch; ++b)
            for (int i = 0; i < m; ++i) {
                const size_t o = static_cast<size_t>(i * batch + b);
                cd s = toc(id0[o]) * toc(ix[o]);
                if (i) s += toc(il0[o]) * toc(ix[o - static_cast<size_t>(batch)]);
                if (i + 1 < m) s += toc(iu0[o]) * toc(ix[o + static_cast<size_t>(batch)]);
                err = worse(err, std::abs(s - rhs[o]));
            }
        CHECK(err < Ty<T>::tol * 200, "gtsvInterleavedBatch algo " + std::to_string(algo));
    }
    ST(F::gtsvInterleavedBatch(h, 3, m, lp(DL.data()), lp(DD.data()), lp(DU.data()), lp(Bt.data()), 1, buf.p), CUSPARSE_STATUS_INVALID_VALUE);
    // pentadiagonal (QR)
    {
        const int batch = 3;
        std::vector<std::vector<T>> diag5(5, std::vector<T>(static_cast<size_t>(m * batch)));
        std::vector<T> px(static_cast<size_t>(m * batch));
        std::vector<cd> rhs(px.size());
        for (int b = 0; b < batch; ++b)
            for (int i = 0; i < m; ++i) {
                const size_t o = static_cast<size_t>(i * batch + b);
                for (int t = 0; t < 5; ++t) {
                    const int off = t - 2;
                    diag5[static_cast<size_t>(t)][o] = (i + off >= 0 && i + off < m) ? mk<T>(rnd<T>()) : mk<T>(0);
                }
                rhs[o] = rnd<T>();
                px[o] = mk<T>(rhs[o]);
            }
        auto keep = diag5;
        DevBuf b3(1 << 14);
        OK(F::gpsvInterleavedBatch(h, 0, m, lp(diag5[0].data()), lp(diag5[1].data()), lp(diag5[2].data()), lp(diag5[3].data()), lp(diag5[4].data()),
                                   lp(px.data()), batch, b3.p));
        err = 0;
        for (int b = 0; b < batch; ++b)
            for (int i = 0; i < m; ++i) {
                cd s = 0;
                for (int t = 0; t < 5; ++t) {
                    const int j = i + t - 2;
                    if (j < 0 || j >= m) continue;
                    s += toc(keep[static_cast<size_t>(t)][static_cast<size_t>(i * batch + b)]) * toc(px[static_cast<size_t>(j * batch + b)]);
                }
                err = worse(err, std::abs(s - rhs[static_cast<size_t>(i * batch + b)]));
            }
        CHECK(err < Ty<T>::tol * 500, "gpsvInterleavedBatch");
        ST(F::gpsvInterleavedBatch(h, 1, m, lp(diag5[0].data()), lp(diag5[1].data()), lp(diag5[2].data()), lp(diag5[3].data()), lp(diag5[4].data()),
                                   lp(px.data()), batch, b3.p),
           CUSPARSE_STATUS_INVALID_VALUE);
    }
}

// ── legacy: geam, coloring, conversions, sorts, compression ─────────────────
template <class T> static void testLegacyFormats(cusparseHandle_t h) {
    using F = Leg<L<T>>;
    // csrgeam2 with three different bases
    {
        const int m = 6, n = 7;
        Sp A = randomSp<T>(m, n, 0.3), B = randomSp<T>(m, n, 0.3);
        auto rA = shift(A.rp, 1), cA = shift(A.ci, 1), rB = B.rp, cB = B.ci;
        auto vA = cast<T>(A.v), vB = cast<T>(B.v);
        cusparseMatDescr_t dA = descr(1), dB = descr(0), dC = descr(1);
        const T al = mk<T>(rnd<T>()), be = mk<T>(rnd<T>());
        std::vector<int> rC(static_cast<size_t>(m) + 1);
        size_t bsz;
        OK(F::csrgeam2_bufferSizeExt(h, m, n, lp(&al), dA, A.nnz(), lp(vA.data()), rA.data(), cA.data(), lp(&be), dB, B.nnz(), lp(vB.data()), rB.data(),
                                     cB.data(), dC, nullptr, rC.data(), nullptr, &bsz));
        DevBuf buf(bsz);
        int nnzC = -1;
        OK(cusparseXcsrgeam2Nnz(h, m, n, dA, A.nnz(), rA.data(), cA.data(), dB, B.nnz(), rB.data(), cB.data(), dC, rC.data(), &nnzC, buf.p));
        std::vector<int> cC(static_cast<size_t>(nnzC));
        std::vector<T> vC(static_cast<size_t>(nnzC));
        OK(F::csrgeam2(h, m, n, lp(&al), dA, A.nnz(), lp(vA.data()), rA.data(), cA.data(), lp(&be), dB, B.nnz(), lp(vB.data()), rB.data(), cB.data(),
                       dC, lp(vC.data()), rC.data(), cC.data(), buf.p));
        Sp C;
        C.m = m;
        C.n = n;
        C.rp = shift(rC, -1);
        C.ci = shift(cC, -1);
        C.v = back(vC);
        auto DA = dense(A), DB = dense(B), DC = dense(C);
        std::vector<cd> want(DA.size());
        int unionCount = 0;
        for (size_t i = 0; i < want.size(); ++i) want[i] = toc(al) * DA[i] + toc(be) * DB[i];
        for (int i = 0; i < m; ++i) {
            std::vector<int> u(A.ci.begin() + A.rp[i], A.ci.begin() + A.rp[i + 1]);
            u.insert(u.end(), B.ci.begin() + B.rp[i], B.ci.begin() + B.rp[i + 1]);
            std::sort(u.begin(), u.end());
            unionCount += static_cast<int>(std::unique(u.begin(), u.end()) - u.begin());
        }
        CHECK(nnzC == unionCount && relErr(DC, want) < Ty<T>::tol * 10, "csrgeam2");
        for (auto d : {dA, dB, dC}) cusparseDestroyMatDescr(d);
    }
    // csrcolor: neighbours differ; reordering groups colors
    {
        const int m = 12;
        Sp A = randomSp<T>(m, m, 0.25, true);
        // symmetrize the pattern
        auto D = dense(A);
        Sp S;
        S.m = S.n = m;
        S.rp.push_back(0);
        for (int i = 0; i < m; ++i) {
            for (int j = 0; j < m; ++j)
                if (D[static_cast<size_t>(i * m + j)] != cd(0) || D[static_cast<size_t>(j * m + i)] != cd(0) || i == j) {
                    S.ci.push_back(j);
                    S.v.push_back(1);
                }
            S.rp.push_back(static_cast<int>(S.ci.size()));
        }
        auto v = cast<T>(S.v);
        cusparseMatDescr_t d = descr(0);
        cusparseColorInfo_t ci;
        OK(cusparseCreateColorInfo(&ci));
        using R = std::conditional_t<std::is_same<T, float>::value || std::is_same<T, cf>::value, float, double>;
        for (R frac : {R(1), R(0.5)}) {
            int ncolors = 0;
            std::vector<int> coloring(static_cast<size_t>(m)), reord(static_cast<size_t>(m));
            OK(F::csrcolor(h, m, S.nnz(), d, lp(v.data()), S.rp.data(), S.ci.data(), &frac, &ncolors, coloring.data(), reord.data(), ci));
            bool proper = true;
            for (int i = 0; i < m; ++i)
                for (int q = S.rp[i]; q < S.rp[i + 1]; ++q)
                    if (S.ci[q] != i) proper &= coloring[static_cast<size_t>(i)] != coloring[static_cast<size_t>(S.ci[q])];
            std::vector<int> sortedR = reord;
            std::sort(sortedR.begin(), sortedR.end());
            bool perm = true, grouped = true;
            for (int i = 0; i < m; ++i) perm &= sortedR[static_cast<size_t>(i)] == i;
            for (int k = 1; k < m; ++k) grouped &= coloring[static_cast<size_t>(reord[static_cast<size_t>(k) - 1])] <= coloring[static_cast<size_t>(reord[static_cast<size_t>(k)])];
            const int maxc = *std::max_element(coloring.begin(), coloring.end());
            CHECK(proper && perm && grouped && ncolors == maxc + 1, "csrcolor fraction " + std::to_string(frac));
        }
        OK(cusparseDestroyColorInfo(ci));
        cusparseDestroyMatDescr(d);
    }
    // csr2bsr / bsr2csr, csr2gebsr / gebsr2csr, gebsr2gebsr, gebsr2gebsc
    for (int base = 0; base < 2; ++base)
        for (auto dir : {CUSPARSE_DIRECTION_ROW, CUSPARSE_DIRECTION_COLUMN}) {
            const int m = 7, n = 8;   // not multiples of the block sizes
            Sp A = randomSp<T>(m, n, 0.3);
            auto rp = shift(A.rp, base), ci = shift(A.ci, base);
            auto v = cast<T>(A.v);
            cusparseMatDescr_t dA = descr(base), dC = descr(1 - base);
            const auto D = dense(A);
            const std::string tag = " dir " + std::to_string(dir) + " base " + std::to_string(base);
            for (auto [rbd, cbd] : {std::pair<int, int>{3, 3}, {2, 3}, {3, 2}}) {
                const int mb = (m + rbd - 1) / rbd, nb = (n + cbd - 1) / cbd;
                std::vector<int> brp(static_cast<size_t>(mb) + 1);
                int nnzb = -1;
                int bsz = 0;
                OK(F::csr2gebsr_bufferSize(h, dir, m, n, dA, lp(v.data()), rp.data(), ci.data(), rbd, cbd, &bsz));
                DevBuf buf(static_cast<size_t>(bsz));
                if (rbd == cbd) OK(cusparseXcsr2bsrNnz(h, dir, m, n, dA, rp.data(), ci.data(), rbd, dC, brp.data(), &nnzb));
                else OK(cusparseXcsr2gebsrNnz(h, dir, m, n, dA, rp.data(), ci.data(), dC, brp.data(), rbd, cbd, &nnzb, buf.p));
                std::vector<int> bci(static_cast<size_t>(nnzb));
                std::vector<T> bv(static_cast<size_t>(nnzb * rbd * cbd));
                if (rbd == cbd)
                    OK(F::csr2bsr(h, dir, m, n, dA, lp(v.data()), rp.data(), ci.data(), rbd, dC, lp(bv.data()), brp.data(), bci.data()));
                else
                    OK(F::csr2gebsr(h, dir, m, n, dA, lp(v.data()), rp.data(), ci.data(), dC, lp(bv.data()), brp.data(), bci.data(), rbd, cbd, buf.p));
                // dense from blocks
                const int b2 = 1 - base;
                std::vector<cd> DB(static_cast<size_t>(mb * rbd) * nb * cbd);
                int blocks = 0;
                for (int I = 0; I < mb; ++I)
                    for (int K = brp[static_cast<size_t>(I)] - b2; K < brp[static_cast<size_t>(I) + 1] - b2; ++K, ++blocks)
                        for (int r = 0; r < rbd; ++r)
                            for (int c = 0; c < cbd; ++c)
                                DB[static_cast<size_t>(I * rbd + r) * nb * cbd + (bci[static_cast<size_t>(K)] - b2) * cbd + c] =
                                    toc(bv[static_cast<size_t>(K * rbd * cbd + (dir == CUSPARSE_DIRECTION_ROW ? r * cbd + c : c * rbd + r))]);
                bool same = blocks == nnzb;
                for (int i = 0; i < mb * rbd; ++i)
                    for (int j = 0; j < nb * cbd; ++j) {
                        const cd w = i < m && j < n ? D[static_cast<size_t>(i * n + j)] : cd(0);
                        same &= std::abs(DB[static_cast<size_t>(i) * nb * cbd + j] - w) < Ty<T>::tol;
                    }
                // exactly the blocks holding an entry
                int needed = 0;
                for (int I = 0; I < mb; ++I)
                    for (int J = 0; J < nb; ++J) {
                        bool any = false;
                        for (int i = I * rbd; i < std::min(m, I * rbd + rbd); ++i)
                            for (int q = A.rp[i]; q < A.rp[i + 1]; ++q) any |= A.ci[q] / cbd == J;
                        needed += any;
                    }
                CHECK(same && needed == nnzb, "csr2gebsr " + std::to_string(rbd) + "x" + std::to_string(cbd) + tag);
                // back to CSR (every element of every block)
                std::vector<int> crp(static_cast<size_t>(mb * rbd) + 1), cci(static_cast<size_t>(nnzb * rbd * cbd));
                std::vector<T> cv(cci.size());
                cusparseMatDescr_t dD = descr(base);
                if (rbd == cbd)
                    OK(F::bsr2csr(h, dir, mb, nb, dC, lp(bv.data()), brp.data(), bci.data(), rbd, dD, lp(cv.data()), crp.data(), cci.data()));
                else
                    OK(F::gebsr2csr(h, dir, mb, nb, dC, lp(bv.data()), brp.data(), bci.data(), rbd, cbd, dD, lp(cv.data()), crp.data(), cci.data()));
                Sp R;
                R.m = mb * rbd;
                R.n = nb * cbd;
                R.rp = shift(crp, -base);
                R.ci = shift(cci, -base);
                R.v = back(cv);
                bool sortedRows = true;
                for (int i = 0; i < R.m; ++i)
                    for (int q = R.rp[i] + 1; q < R.rp[i + 1]; ++q) sortedRows &= R.ci[q - 1] < R.ci[q];
                CHECK(relErr(dense(R), DB) < Ty<T>::tol && sortedRows, "gebsr2csr" + tag);
                std::vector<int> xrp(crp.size()), xci(cci.size());
                OK(cusparseXgebsr2csr(h, dir, mb, nb, dC, brp.data(), bci.data(), rbd, cbd, dD, xrp.data(), xci.data()));
                CHECK(xrp == crp && xci == cci, "Xgebsr2csr");
                // to other block dimensions
                {
                    const int rc = 2, cc = 2, mm = mb * rbd, mc = (mm + rc - 1) / rc, nc = (nb * cbd + cc - 1) / cc;
                    OK(F::gebsr2gebsr_bufferSize(h, dir, mb, nb, nnzb, dC, lp(bv.data()), brp.data(), bci.data(), rbd, cbd, rc, cc, &bsz));
                    DevBuf b2buf(static_cast<size_t>(bsz));
                    std::vector<int> grp(static_cast<size_t>(mc) + 1);
                    int nnzc = -1;
                    OK(cusparseXgebsr2gebsrNnz(h, dir, mb, nb, nnzb, dC, brp.data(), bci.data(), rbd, cbd, dD, grp.data(), rc, cc, &nnzc, b2buf.p));
                    std::vector<int> gci(static_cast<size_t>(nnzc));
                    std::vector<T> gv(static_cast<size_t>(nnzc * rc * cc));
                    OK(F::gebsr2gebsr(h, dir, mb, nb, nnzb, dC, lp(bv.data()), brp.data(), bci.data(), rbd, cbd, dD, lp(gv.data()), grp.data(), gci.data(), rc,
                                      cc, b2buf.p));
                    std::vector<cd> DG(static_cast<size_t>(mc * rc) * nc * cc);
                    for (int I = 0; I < mc; ++I)
                        for (int K = grp[static_cast<size_t>(I)] - base; K < grp[static_cast<size_t>(I) + 1] - base; ++K)
                            for (int r = 0; r < rc; ++r)
                                for (int c = 0; c < cc; ++c)
                                    DG[static_cast<size_t>(I * rc + r) * nc * cc + (gci[static_cast<size_t>(K)] - base) * cc + c] =
                                        toc(gv[static_cast<size_t>(K * rc * cc + (dir == CUSPARSE_DIRECTION_ROW ? r * cc + c : c * rc + r))]);
                    bool g = true;
                    for (int i = 0; i < mc * rc; ++i)
                        for (int j = 0; j < nc * cc; ++j) {
                            const cd w = i < mm && j < nb * cbd ? DB[static_cast<size_t>(i) * nb * cbd + j] : cd(0);
                            g &= std::abs(DG[static_cast<size_t>(i) * nc * cc + j] - w) < Ty<T>::tol;
                        }
                    CHECK(g, "gebsr2gebsr" + tag);
                }
                // block transpose of the pattern
                {
                    OK(F::gebsr2gebsc_bufferSize(h, mb, nb, nnzb, lp(bv.data()), brp.data(), bci.data(), rbd, cbd, &bsz));
                    DevBuf b3(static_cast<size_t>(bsz));
                    std::vector<int> cptr(static_cast<size_t>(nb) + 1), rind(static_cast<size_t>(nnzb));
                    std::vector<T> cval(bv.size());
                    OK(F::gebsr2gebsc(h, mb, nb, nnzb, lp(bv.data()), brp.data(), bci.data(), rbd, cbd, lp(cval.data()), rind.data(), cptr.data(),
                                      CUSPARSE_ACTION_NUMERIC, base ? CUSPARSE_INDEX_BASE_ONE : CUSPARSE_INDEX_BASE_ZERO, b3.p));
                    bool g = cptr[0] == base && cptr[static_cast<size_t>(nb)] == nnzb + base;
                    for (int J = 0; J < nb; ++J)
                        for (int q = cptr[static_cast<size_t>(J)] - base; q < cptr[static_cast<size_t>(J) + 1] - base; ++q) {
                            const int I = rind[static_cast<size_t>(q)] - base;
                            int K = -1;
                            for (int k2 = brp[static_cast<size_t>(I)] - b2; k2 < brp[static_cast<size_t>(I) + 1] - b2; ++k2)
                                if (bci[static_cast<size_t>(k2)] - b2 == J) K = k2;
                            g &= K >= 0;
                            if (K >= 0)
                                for (int z = 0; z < rbd * cbd; ++z)
                                    g &= toc(cval[static_cast<size_t>(q * rbd * cbd + z)]) == toc(bv[static_cast<size_t>(K * rbd * cbd + z)]);
                        }
                    CHECK(g, "gebsr2gebsc" + tag);
                }
                cusparseDestroyMatDescr(dD);
            }
            for (auto d : {dA, dC}) cusparseDestroyMatDescr(d);
        }
    // coo <-> csr, identity permutation, sorts, csru2csr
    {
        const int m = 6, n = 5;
        Sp A = randomSp<T>(m, n, 0.5);
        std::vector<int> rows;
        for (int i = 0; i < m; ++i)
            for (int q = A.rp[i]; q < A.rp[i + 1]; ++q) rows.push_back(i + 1);
        std::vector<int> rp(static_cast<size_t>(m) + 1), back2(rows.size());
        OK(cusparseXcoo2csr(h, rows.data(), A.nnz(), m, rp.data(), CUSPARSE_INDEX_BASE_ONE));
        CHECK(rp == shift(A.rp, 1), "coo2csr");
        OK(cusparseXcsr2coo(h, rp.data(), A.nnz(), m, back2.data(), CUSPARSE_INDEX_BASE_ONE));
        CHECK(back2 == rows, "csr2coo");
        // shuffle the COO entries, sort by row, then by column
        std::vector<int> r = rows, c = shift(A.ci, 1), P(rows.size());
        std::vector<int> order(rows.size());
        std::iota(order.begin(), order.end(), 0);
        std::shuffle(order.begin(), order.end(), rng);
        std::vector<int> rs, cs;
        for (int k : order) {
            rs.push_back(r[static_cast<size_t>(k)]);
            cs.push_back(c[static_cast<size_t>(k)]);
        }
        OK(cusparseCreateIdentityPermutation(h, static_cast<int>(P.size()), P.data()));
        size_t bsz;
        OK(cusparseXcoosort_bufferSizeExt(h, m, n, A.nnz(), rs.data(), cs.data(), &bsz));
        DevBuf buf(bsz);
        auto rs0 = rs, cs0 = cs;
        OK(cusparseXcoosortByRow(h, m, n, A.nnz(), rs.data(), cs.data(), P.data(), buf.p));
        bool g = rs == rows && cs == c;
        for (size_t k = 0; k < P.size(); ++k) g &= rs0[static_cast<size_t>(P[k])] == rs[k] && cs0[static_cast<size_t>(P[k])] == cs[k];
        CHECK(g, "coosortByRow");
        OK(cusparseCreateIdentityPermutation(h, static_cast<int>(P.size()), P.data()));
        OK(cusparseXcoosortByColumn(h, m, n, A.nnz(), rs.data(), cs.data(), P.data(), buf.p));
        g = true;
        for (size_t k = 1; k < cs.size(); ++k) g &= cs[k - 1] < cs[k] || (cs[k - 1] == cs[k] && rs[k - 1] < rs[k]);
        CHECK(g, "coosortByColumn");
        // csrsort: scramble each row
        std::vector<int> ci = shift(A.ci, 1), sc = ci;
        for (int i = 0; i < m; ++i)
            if (A.rp[i + 1] - A.rp[i] > 1) std::rotate(sc.begin() + A.rp[i], sc.begin() + A.rp[i] + 1, sc.begin() + A.rp[i + 1]);
        cusparseMatDescr_t d1 = descr(1);
        OK(cusparseXcsrsort_bufferSizeExt(h, m, n, A.nnz(), rp.data(), sc.data(), &bsz));
        DevBuf b2(bsz);
        OK(cusparseCreateIdentityPermutation(h, static_cast<int>(P.size()), P.data()));
        auto sc0 = sc;
        OK(cusparseXcsrsort(h, m, n, A.nnz(), d1, rp.data(), sc.data(), P.data(), b2.p));
        g = sc == ci;
        for (size_t k = 0; k < P.size(); ++k) g &= sc0[static_cast<size_t>(P[k])] == sc[k];
        CHECK(g, "csrsort");
        // cscsort on the transpose pattern
        std::vector<int> cp(static_cast<size_t>(n) + 1, 0), ri;
        for (int j = 0; j < n; ++j) {
            for (int i = m - 1; i >= 0; --i)
                for (int q = A.rp[i]; q < A.rp[i + 1]; ++q)
                    if (A.ci[q] == j) ri.push_back(i + 1);
            cp[static_cast<size_t>(j) + 1] = static_cast<int>(ri.size());
        }
        cp = shift(cp, 1);
        OK(cusparseXcscsort_bufferSizeExt(h, m, n, A.nnz(), cp.data(), ri.data(), &bsz));
        DevBuf b3(bsz);
        OK(cusparseCreateIdentityPermutation(h, static_cast<int>(P.size()), P.data()));
        OK(cusparseXcscsort(h, m, n, A.nnz(), d1, cp.data(), ri.data(), P.data(), b3.p));
        g = true;
        for (int j = 0; j < n; ++j)
            for (int q = cp[static_cast<size_t>(j)] - 1 + 1; q < cp[static_cast<size_t>(j) + 1] - 1; ++q) g &= ri[static_cast<size_t>(q) - 1] < ri[static_cast<size_t>(q)];
        CHECK(g, "cscsort");
        // csru2csr / csr2csru
        std::vector<int> uc = sc0;
        std::vector<cd> uvals(A.v.size());
        for (int i = 0; i < m; ++i)
            for (int q = A.rp[i]; q < A.rp[i + 1]; ++q) {
                const int len = A.rp[i + 1] - A.rp[i];
                uvals[static_cast<size_t>(q)] = A.v[static_cast<size_t>(A.rp[i] + (q - A.rp[i] + 1) % len)];
            }
        auto uv = cast<T>(uvals);
        csru2csrInfo_t ui;
        OK(cusparseCreateCsru2csrInfo(&ui));
        OK(F::csru2csr_bufferSizeExt(h, m, n, A.nnz(), lp(uv.data()), rp.data(), uc.data(), ui, &bsz));
        DevBuf b4(bsz);
        OK(F::csru2csr(h, m, n, A.nnz(), d1, lp(uv.data()), rp.data(), uc.data(), ui, b4.p));
        CHECK(uc == ci && relErr(back(uv), A.v) < Ty<T>::tol, "csru2csr");
        OK(F::csr2csru(h, m, n, A.nnz(), d1, lp(uv.data()), rp.data(), uc.data(), ui, b4.p));
        CHECK(uc == sc0 && relErr(back(uv), uvals) < Ty<T>::tol, "csr2csru");
        OK(F::csru2csr(h, m, n, A.nnz(), d1, lp(uv.data()), rp.data(), uc.data(), ui, b4.p));   // the kept permutation again
        CHECK(uc == ci, "csru2csr again");
        OK(cusparseDestroyCsru2csrInfo(ui));
        cusparseDestroyMatDescr(d1);
    }
    // dense nnz, nnz_compress / csr2csr_compress
    {
        const int m = 5, n = 4, lda = 6;
        std::vector<cd> Dv(static_cast<size_t>(lda) * n);
        for (auto& e : Dv) e = urand() < 0 ? cd(0) : rnd<T>();
        auto Dt = cast<T>(Dv);
        cusparseMatDescr_t d0 = descr(0);
        for (auto dir : {CUSPARSE_DIRECTION_ROW, CUSPARSE_DIRECTION_COLUMN}) {
            std::vector<int> per(static_cast<size_t>(dir == CUSPARSE_DIRECTION_ROW ? m : n));
            int total = -1;
            OK(F::nnz(h, dir, m, n, d0, lp(Dt.data()), lda, per.data(), &total));
            bool g = true;
            int t = 0;
            for (size_t o = 0; o < per.size(); ++o) {
                int c = 0;
                for (int q = 0; q < (dir == CUSPARSE_DIRECTION_ROW ? n : m); ++q)
                    c += Dv[dir == CUSPARSE_DIRECTION_ROW ? static_cast<size_t>(q * lda) + o : o * lda + static_cast<size_t>(q)] != cd(0);
                g &= per[o] == c;
                t += c;
            }
            CHECK(g && total == t, "nnz dir " + std::to_string(dir));
        }
        Sp A = randomSp<T>(m, n, 0.7);
        A.v[0] = cd(0.5, 0);   // exactly the tolerance: not greater, dropped
        auto v = cast<T>(A.v);
        const double tolv = 0.5;
        const T tol = mk<T>(cd(tolv, 0));
        std::vector<int> per(static_cast<size_t>(m));
        int nnzC = -1;
        L<T> ltol;
        std::memcpy(&ltol, &tol, sizeof(T));
        OK(F::nnz_compress(h, m, d0, lp(v.data()), A.rp.data(), per.data(), &nnzC, ltol));
        std::vector<int> rC(static_cast<size_t>(m) + 1), cC(static_cast<size_t>(nnzC));
        std::vector<T> vC(static_cast<size_t>(nnzC));
        OK(F::csr2csr_compress(h, m, n, d0, lp(v.data()), A.ci.data(), A.rp.data(), A.nnz(), per.data(), lp(vC.data()), cC.data(), rC.data(), ltol));
        std::vector<int> wantC;
        std::vector<cd> wantV;
        for (int q = 0; q < A.nnz(); ++q)
            if (std::abs(toc(v[static_cast<size_t>(q)])) > tolv) {
                wantC.push_back(A.ci[static_cast<size_t>(q)]);
                wantV.push_back(toc(v[static_cast<size_t>(q)]));
            }
        CHECK(cC == wantC && back(vC) == wantV && rC[static_cast<size_t>(m)] == nnzC, "csr2csr_compress");
        cusparseDestroyMatDescr(d0);
    }
}

// ── pruning (H, S, D) ───────────────────────────────────────────────────────
template <class T, class Fn> static void pruneSuite(cusparseHandle_t h, const char* name, Fn conv, std::function<double(T)> toD) {
    // dense 6 x 5 (lda 7) with distinct magnitudes
    const int m = 6, n = 5, lda = 7;
    std::vector<T> A(static_cast<size_t>(lda) * n);
    std::vector<double> ad(A.size(), 0);
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < m; ++i) {
            const int k = (i * 5 + j * 7) % (m * n);   // a permutation of 0..29
            const double x = (k % 2 ? -1 : 1) * (k + 1) / 32.0;
            ad[static_cast<size_t>(j * lda + i)] = x;
            A[static_cast<size_t>(j * lda + i)] = conv(x);
        }
    cusparseMatDescr_t dC = descr(1);
    auto prunedRef = [&](double thr, std::vector<int>& rp, std::vector<int>& ci, std::vector<double>& v) {
        rp.assign(1, 1);
        for (int i = 0; i < m; ++i) {
            for (int j = 0; j < n; ++j)
                if (std::abs(ad[static_cast<size_t>(j * lda + i)]) > thr) {
                    ci.push_back(j + 1);
                    v.push_back(ad[static_cast<size_t>(j * lda + i)]);
                }
            rp.push_back(static_cast<int>(ci.size()) + 1);
        }
    };
    // by threshold
    const T thr = conv(0.5);   // 16/32: entries above it kept
    size_t bsz;
    std::vector<int> rp(static_cast<size_t>(m) + 1);
    int nnzC = -1;
    OK(conv.dense_bufferSize(h, m, n, A.data(), lda, &thr, dC, nullptr, rp.data(), nullptr, &bsz));
    DevBuf buf(bsz);
    OK(conv.denseNnz(h, m, n, A.data(), lda, &thr, dC, rp.data(), &nnzC, buf.p));
    std::vector<int> ci(static_cast<size_t>(nnzC));
    std::vector<T> v(static_cast<size_t>(nnzC));
    OK(conv.dense(h, m, n, A.data(), lda, &thr, dC, v.data(), rp.data(), ci.data(), buf.p));
    std::vector<int> wrp, wci;
    std::vector<double> wv;
    prunedRef(0.5, wrp, wci, wv);
    bool g = rp == wrp && ci == wci;
    for (size_t k = 0; k < wv.size() && g; ++k) g &= toD(v[k]) == wv[k];
    CHECK(g, std::string(name) + " pruneDense2csr");
    // by percentage: threshold the pos-th smallest |a| of all m*n entries
    for (float pct : {0.f, 10.f, 37.f, 80.f, 100.f}) {
        pruneInfo_t info;
        OK(cusparseCreatePruneInfo(&info));
        OK(conv.densePct_bufferSize(h, m, n, A.data(), lda, pct, dC, nullptr, rp.data(), nullptr, info, &bsz));
        DevBuf b2(bsz);
        OK(conv.densePctNnz(h, m, n, A.data(), lda, pct, dC, rp.data(), &nnzC, info, b2.p));
        std::vector<int> c2(static_cast<size_t>(nnzC));
        std::vector<T> v2(static_cast<size_t>(nnzC));
        OK(conv.densePct(h, m, n, A.data(), lda, pct, dC, v2.data(), rp.data(), c2.data(), info, b2.p));
        std::vector<double> keys;
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < m; ++i) keys.push_back(std::abs(ad[static_cast<size_t>(j * lda + i)]));
        std::sort(keys.begin(), keys.end());
        long pos = static_cast<long>(std::ceil(m * n * (pct / 100.0))) - 1;
        pos = std::max(0L, std::min(pos, static_cast<long>(m * n - 1)));
        std::vector<int> r3, c3;
        std::vector<double> v3;
        prunedRef(keys[static_cast<size_t>(pos)], r3, c3, v3);
        CHECK(rp == r3 && c2 == c3, std::string(name) + " pruneDense2csrByPercentage " + std::to_string(pct));
        // CSR -> CSR by percentage of the stored entries
        std::vector<int> crp2(static_cast<size_t>(m) + 1);
        int nnz2 = -1;
        OK(conv.csrPctNnz(h, m, n, static_cast<int>(c3.size()), dC, nullptr, r3.data(), c3.data(), 50.f, dC, crp2.data(), &nnz2, info, b2.p, v3));
        std::vector<double> sk;
        for (double x : v3) sk.push_back(std::abs(x));
        std::sort(sk.begin(), sk.end());
        if (!sk.empty()) {
            long p2 = static_cast<long>(std::ceil(sk.size() * 0.5)) - 1;
            p2 = std::max(0L, std::min(p2, static_cast<long>(sk.size()) - 1));
            int want = 0;
            for (double x : v3) want += std::abs(x) > sk[static_cast<size_t>(p2)];
            CHECK(nnz2 == want, std::string(name) + " pruneCsr2csrNnzByPercentage");
        }
        OK(cusparseDestroyPruneInfo(info));
    }
    ST(conv.densePctNnz(h, m, n, A.data(), lda, 101.f, dC, rp.data(), &nnzC, reinterpret_cast<pruneInfo_t>(&nnzC), buf.p),
       CUSPARSE_STATUS_INVALID_VALUE);
    // CSR -> CSR by threshold
    {
        std::vector<int> r0, c0;
        std::vector<double> v0;
        prunedRef(0.0, r0, c0, v0);   // the nonzeros
        std::vector<T> tv;
        for (double x : v0) tv.push_back(conv(x));
        std::vector<int> r1(static_cast<size_t>(m) + 1);
        int nnz1 = -1;
        const T t1 = conv(0.75);
        OK(conv.csrNnz(h, m, n, static_cast<int>(c0.size()), dC, tv.data(), r0.data(), c0.data(), &t1, dC, r1.data(), &nnz1, buf.p));
        std::vector<int> c1(static_cast<size_t>(nnz1));
        std::vector<T> v1(static_cast<size_t>(nnz1));
        OK(conv.csr(h, m, n, static_cast<int>(c0.size()), dC, tv.data(), r0.data(), c0.data(), &t1, dC, v1.data(), r1.data(), c1.data(), buf.p));
        std::vector<int> r2, c2;
        std::vector<double> v2;
        prunedRef(0.75, r2, c2, v2);
        bool g2 = r1 == r2 && c1 == c2;
        for (size_t k = 0; k < v2.size() && g2; ++k) g2 &= toD(v1[k]) == v2[k];
        CHECK(g2, std::string(name) + " pruneCsr2csr");
    }
    cusparseDestroyMatDescr(dC);
}
#define PRUNE(T, P)                                                                                                                         \
    struct Prune##P {                                                                                                                       \
        T operator()(double x) const;                                                                                                       \
        static constexpr auto dense_bufferSize = cusparse##P##pruneDense2csr_bufferSizeExt;                                                 \
        static constexpr auto denseNnz = cusparse##P##pruneDense2csrNnz;                                                                    \
        static constexpr auto dense = cusparse##P##pruneDense2csr;                                                                          \
        static constexpr auto densePct_bufferSize = cusparse##P##pruneDense2csrByPercentage_bufferSizeExt;                                  \
        static constexpr auto densePctNnz = cusparse##P##pruneDense2csrNnzByPercentage;                                                     \
        static constexpr auto densePct = cusparse##P##pruneDense2csrByPercentage;                                                           \
        static constexpr auto csrNnz = cusparse##P##pruneCsr2csrNnz;                                                                        \
        static constexpr auto csr = cusparse##P##pruneCsr2csr;                                                                              \
        cusparseStatus_t csrPctNnz(cusparseHandle_t h, int m, int n, int nnzA, cusparseMatDescr_t dA, const T*, const int* rp, const int* ci, \
                                   float pct, cusparseMatDescr_t dC, int* rpC, int* nnz, pruneInfo_t info, void* buf,                      \
                                   const std::vector<double>& vals) const {                                                                 \
            std::vector<T> tv;                                                                                                              \
            for (double x : vals) tv.push_back((*this)(x));                                                                                 \
            size_t bsz;                                                                                                                     \
            cusparseStatus_t s = cusparse##P##pruneCsr2csrByPercentage_bufferSizeExt(h, m, n, nnzA, dA, tv.data(), rp, ci, pct, dC, nullptr, rpC, \
                                                                                     nullptr, info, &bsz);                                  \
            if (s) return s;                                                                                                                \
            s = cusparse##P##pruneCsr2csrNnzByPercentage(h, m, n, nnzA, dA, tv.data(), rp, ci, pct, dC, rpC, nnz, info, buf);              \
            if (s) return s;                                                                                                                \
            std::vector<int> c(static_cast<size_t>(*nnz));                                                                                  \
            std::vector<T> v(static_cast<size_t>(*nnz));                                                                                    \
            return cusparse##P##pruneCsr2csrByPercentage(h, m, n, nnzA, dA, tv.data(), rp, ci, pct, dC, v.data(), rpC, c.data(), info, buf); \
        }                                                                                                                                   \
    };
PRUNE(float, S)
PRUNE(double, D)
PRUNE(__half, H)
#undef PRUNE
float PruneS::operator()(double x) const { return static_cast<float>(x); }
double PruneD::operator()(double x) const { return x; }
__half PruneH::operator()(double x) const {
    // multiples of 1/32 below 1 are exact halves
    __half h;
    const float f = static_cast<float>(x);
    if (f == 0) {
        h.__x = 0;
        return h;
    }
    uint32_t u;
    std::memcpy(&u, &f, 4);
    h.__x = static_cast<unsigned short>(((u >> 16) & 0x8000) | ((((u >> 23) & 0xff) - 112) << 10) | ((u >> 13) & 0x3ff));
    return h;
}
static double halfToD(__half h) {
    const int e = (h.__x >> 10) & 0x1f, mnt = h.__x & 0x3ff;
    double v = e == 0 ? std::ldexp(mnt, -24) : std::ldexp(1024 + mnt, e - 25);
    return (h.__x & 0x8000) ? -v : v;
}

int main() {
    testManagement();
    testDescriptors();
    cusparseHandle_t h;
    OK(cusparseCreate(&h));
    testVectorOps<float>(h);
    testVectorOps<double>(h);
    testVectorOps<cf>(h);
    testVectorOps<cz>(h);
    testMixedVectors(h);
    testSpMV<float>(h);
    testSpMV<double>(h);
    testSpMV<cf>(h);
    testSpMV<cz>(h);
    testSpMVMixed(h);
    testSpMM<float>(h);
    testSpMM<cz>(h);
    testSpMMBatched<double>(h);
    testSpMMBatched<cf>(h);
    testSpMMBlockedEll(h);
    testSpSV<double>(h);
    testSpSV<cf>(h);
    testSpSM<float>(h);
    testSpSM<cz>(h);
    testSDDMM<double>(h);
    testSDDMM<cf>(h);
    testSpGEMM<float>(h);
    testSpGEMM<cz>(h);
    testSpGEMMreuse<double>(h);
    testSpGEMMreuse<cf>(h);
    testConversions<float>(h);
    testConversions<cz>(h);
    testLegacyBsr<float>(h);
    testLegacyBsr<double>(h);
    testLegacyBsr<cf>(h);
    testLegacyBsr<cz>(h);
    testLegacySolves<double>(h);
    testLegacySolves<cf>(h);
    testLegacyFactor<double>(h);
    testLegacyFactor<float>(h);
    testLegacyFactor<cz>(h);
    testLegacyBanded<float>(h);
    testLegacyBanded<double>(h);
    testLegacyBanded<cf>(h);
    testLegacyBanded<cz>(h);
    testLegacyFormats<double>(h);
    testLegacyFormats<cf>(h);
    pruneSuite<float>(h, "S", PruneS{}, [](float x) { return static_cast<double>(x); });
    pruneSuite<double>(h, "D", PruneD{}, [](double x) { return x; });
    pruneSuite<__half>(h, "H", PruneH{}, halfToD);
    OK(cusparseDestroy(h));
    std::printf("cuSPARSE: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
