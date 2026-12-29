// cuSolverMG against its definition: every function of cusolverMg.h, for float / double /
// complex<float> / complex<double>. Matrices are distributed here in the documented layout
// (1-D column block cyclic over the grid's devices, PACKED, local leading dimension = global
// rows), written independently of the library, with tiles that split unevenly across devices.
// Submatrices at IA / JA > 1 are checked for what the routine must leave alone; potrf against
// L L^H = sub(A), potri against A X = I, potrs / getrs by residual, getrf against P A = L U with
// the pivots it returns (global rows) and without pivoting, syevd against A V = V diag(W) and
// V^H V = I with ascending W; then the helpers' checks and the documented argument errors.

#include "vgre/api/cusolver_shim.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <random>
#include <string>
#include <type_traits>
#include <vector>

extern "C" {
int cudaMalloc(void** p, size_t n);
int cudaFree(void* p);
int cudaMemcpy(void* dst, const void* src, size_t n, int kind);   // 1 host->device, 2 device->host
int cudaGetDeviceCount(int* n);
}

static int g_checks = 0, g_fail = 0;
#define CHECK(c, ...)                                \
    do {                                             \
        ++g_checks;                                  \
        if (!(c)) {                                  \
            ++g_fail;                                \
            std::printf("FAIL line %d: ", __LINE__); \
            std::printf(__VA_ARGS__);                \
            std::printf("\n");                       \
        }                                            \
    } while (0)

static std::mt19937 rng(20261229);
template <class T> struct RealOf { using type = T; };
template <class T> struct RealOf<std::complex<T>> { using type = T; };
template <class T> using R_ = typename RealOf<T>::type;
template <class T> constexpr bool kCx = !std::is_same<T, R_<T>>::value;
template <class T> T cj(T x) {
    if constexpr (kCx<T>) return std::conj(x);
    else return x;
}
template <class T> T rnd() {
    std::uniform_real_distribution<double> u(-1, 1);
    if constexpr (kCx<T>) return T(static_cast<R_<T>>(u(rng)), static_cast<R_<T>>(u(rng)));
    else return T(static_cast<T>(u(rng)));
}
template <class T> double tolOf() { return std::is_same<R_<T>, float>::value ? 2e-3 : 1e-10; }
template <class T> cudaDataType typeOf() {
    return std::is_same<T, float>::value ? CUDA_R_32F : std::is_same<T, double>::value ? CUDA_R_64F
           : std::is_same<T, std::complex<float>>::value ? CUDA_C_32F : CUDA_C_64F;
}
template <class T> const char* tn() {
    return std::is_same<T, float>::value ? "S" : std::is_same<T, double>::value ? "D" : std::is_same<T, std::complex<float>>::value ? "C" : "Z";
}

using Mat = std::vector<std::complex<double>>;   // the reference, column-major

static cusolverMgHandle_t H;
static cudaLibMgGrid_t GRID;
static int G = 3;              // logical devices of GRID
static const int TILE = 4;     // column tile

// a distributed rows x cols matrix (or a 1 x cols pivot array) in the documented layout
template <class E> struct Dist {
    int64_t rows = 0, cols = 0, T = 0;
    int g = 0;
    std::vector<E*> dev;
    std::vector<int64_t> localCols;
    cudaLibMgMatrixDesc_t desc = nullptr;
    Dist(int64_t r, int64_t c, int64_t t, int gridSize, bool makeDesc = true) : rows(r), cols(c), T(t), g(gridSize) {
        const int64_t tiles = (c + t - 1) / t;
        for (int d = 0; d < g; ++d) {
            int64_t mine = 0;
            for (int64_t k = d; k < tiles; k += g) ++mine;
            localCols.push_back(mine * t);
            void* p = nullptr;
            cudaMalloc(&p, static_cast<size_t>(std::max<int64_t>(1, r * mine * t)) * sizeof(E));
            dev.push_back(static_cast<E*>(p));
        }
        if (makeDesc && !std::is_same<E, int>::value)
            cusolverMgCreateMatrixDesc(&desc, r, c, r, t, typeOf<E>(), GRID);
    }
    ~Dist() {
        for (E* p : dev) cudaFree(p);
        if (desc) cusolverMgDestroyMatrixDesc(desc);
    }
    std::pair<int, int64_t> where(int64_t i, int64_t j) const {
        const int64_t t = j / T;
        return {static_cast<int>(t % g), ((t / g) * T + j % T) * rows + i};
    }
    void put(const std::vector<E>& a) {   // column-major rows x cols
        for (int d = 0; d < g; ++d) {
            std::vector<E> local(static_cast<size_t>(std::max<int64_t>(1, rows * localCols[d])));
            for (int64_t j = 0; j < cols; ++j)
                for (int64_t i = 0; i < rows; ++i) {
                    auto w = where(i, j);
                    if (w.first == d) local[w.second] = a[j * rows + i];
                }
            cudaMemcpy(dev[d], local.data(), local.size() * sizeof(E), 1);
        }
    }
    std::vector<E> get() const {
        std::vector<E> a(static_cast<size_t>(rows * cols));
        for (int d = 0; d < g; ++d) {
            std::vector<E> local(static_cast<size_t>(std::max<int64_t>(1, rows * localCols[d])));
            cudaMemcpy(local.data(), dev[d], local.size() * sizeof(E), 2);
            for (int64_t j = 0; j < cols; ++j)
                for (int64_t i = 0; i < rows; ++i) {
                    auto w = where(i, j);
                    if (w.first == d) a[j * rows + i] = local[w.second];
                }
        }
        return a;
    }
    void** arr() { return reinterpret_cast<void**>(dev.data()); }
};

template <class T> std::vector<T> randomMat(int64_t r, int64_t c) {
    std::vector<T> a(static_cast<size_t>(r * c));
    for (auto& v : a) v = rnd<T>();
    return a;
}
// place a Hermitian positive definite n x n block at (i0, j0) of a column-major r-row matrix
template <class T> void putHpd(std::vector<T>& a, int64_t r, int64_t i0, int64_t j0, int64_t n) {
    std::vector<T> b = randomMat<T>(n, n);
    for (int64_t i = 0; i < n; ++i)
        for (int64_t j = 0; j < n; ++j) {
            T s = 0;
            for (int64_t k = 0; k < n; ++k) s += b[k * n + i] * cj(b[k * n + j]);
            a[(j0 + j) * r + i0 + i] = s + (i == j ? T(static_cast<R_<T>>(n)) : T(0));
        }
}
template <class T> std::complex<double> c64(T v) { return std::complex<double>(v); }

// the work arrays: lwork elements on each device
template <class T> struct Work {
    std::vector<void*> p;
    int64_t lwork;
    explicit Work(int64_t n) : lwork(n) {
        for (int d = 0; d < G; ++d) {
            void* q = nullptr;
            cudaMalloc(&q, static_cast<size_t>(std::max<int64_t>(1, n)) * sizeof(T));
            p.push_back(q);
        }
    }
    ~Work() {
        for (void* q : p) cudaFree(q);
    }
};

template <class T> void testCholesky() {
    const int n = 21, ia = 3, ja = 2, rows = n + 4, cols = n + 3, nrhs = 3, ib = 2, jb = 1;
    const double tol = tolOf<T>();
    Dist<T> A(rows, cols, TILE, G);
    std::vector<T> a0 = randomMat<T>(rows, cols);
    putHpd(a0, rows, ia - 1, ja - 1, n);
    A.put(a0);
    int64_t lw = -1;
    CHECK(cusolverMgPotrf_bufferSize(H, CUBLAS_FILL_MODE_LOWER, n, A.arr(), ia, ja, A.desc, typeOf<T>(), &lw) ==
                  CUSOLVER_STATUS_SUCCESS &&
              lw >= 1,
          "%s potrf bufferSize", tn<T>());
    Work<T> w(lw);
    int info = -99;
    CHECK(cusolverMgPotrf(H, CUBLAS_FILL_MODE_LOWER, n, A.arr(), ia, ja, A.desc, typeOf<T>(), w.p.data(), w.lwork, &info) ==
                  CUSOLVER_STATUS_SUCCESS &&
              info == 0,
          "%s potrf info %d", tn<T>(), info);
    const std::vector<T> f = A.get();
    // L L^H = sub(A); the upper triangle and everything outside sub(A) untouched
    double err = 0, scale = 0;
    bool untouched = true;
    for (int64_t j = 0; j < cols; ++j)
        for (int64_t i = 0; i < rows; ++i) {
            const int64_t si = i - (ia - 1), sj = j - (ja - 1);
            const bool inSub = si >= 0 && si < n && sj >= 0 && sj < n;
            if (!inSub || si < sj) untouched &= f[j * rows + i] == a0[j * rows + i];
        }
    auto L = [&](int64_t i, int64_t j) { return i >= j ? c64(f[(ja - 1 + j) * rows + ia - 1 + i]) : std::complex<double>(0); };
    for (int64_t i = 0; i < n; ++i)
        for (int64_t j = 0; j <= i; ++j) {
            std::complex<double> s = 0;
            for (int64_t k = 0; k <= j; ++k) s += L(i, k) * std::conj(L(j, k));
            const auto want = c64(a0[(ja - 1 + j) * rows + ia - 1 + i]);
            err = std::max(err, std::abs(s - want));
            scale = std::max(scale, std::abs(want));
        }
    CHECK(err <= tol * scale && untouched, "%s potrf L L^H err %.3g untouched %d", tn<T>(), err, untouched);
    // potrs: sub(B) at IB, JB of a larger B
    Dist<T> B(n + 2, nrhs + 1, 2, G);
    std::vector<T> b0 = randomMat<T>(n + 2, nrhs + 1);
    B.put(b0);
    CHECK(cusolverMgPotrs_bufferSize(H, CUBLAS_FILL_MODE_LOWER, n, nrhs, A.arr(), ia, ja, A.desc, B.arr(), ib, jb, B.desc,
                                     typeOf<T>(), &lw) == CUSOLVER_STATUS_SUCCESS,
          "%s potrs bufferSize", tn<T>());
    CHECK(cusolverMgPotrs(H, CUBLAS_FILL_MODE_LOWER, n, nrhs, A.arr(), ia, ja, A.desc, B.arr(), ib, jb, B.desc, typeOf<T>(),
                          w.p.data(), w.lwork, &info) == CUSOLVER_STATUS_SUCCESS &&
              info == 0,
          "%s potrs", tn<T>());
    const std::vector<T> x = B.get();
    // sub(A) as the Hermitian matrix its lower triangle defines
    auto Ah = [&](int64_t i, int64_t j) {
        return i >= j ? c64(a0[(ja - 1 + j) * rows + ia - 1 + i]) : std::conj(c64(a0[(ja - 1 + i) * rows + ia - 1 + j]));
    };
    double res = 0, bs = 0;
    for (int c = 0; c < nrhs; ++c)
        for (int64_t i = 0; i < n; ++i) {
            std::complex<double> s = 0;
            for (int64_t k = 0; k < n; ++k) s += Ah(i, k) * c64(x[(jb - 1 + c) * (n + 2) + ib - 1 + k]);
            res = std::max(res, std::abs(s - c64(b0[(jb - 1 + c) * (n + 2) + ib - 1 + i])));
            bs = std::max(bs, std::abs(c64(b0[(jb - 1 + c) * (n + 2) + ib - 1 + i])));
        }
    bool bOut = true;
    for (int64_t j = 0; j < nrhs + 1; ++j)
        for (int64_t i = 0; i < n + 2; ++i)
            if (i < ib - 1 || i >= ib - 1 + n || j >= jb - 1 + nrhs) bOut &= x[j * (n + 2) + i] == b0[j * (n + 2) + i];
    CHECK(res <= 50 * tol * bs * n && bOut, "%s potrs residual %.3g (B outside sub untouched %d)", tn<T>(), res, bOut);
    // potri: the inverse's lower triangle; A X = I with X Hermitian
    CHECK(cusolverMgPotri(H, CUBLAS_FILL_MODE_LOWER, n, A.arr(), ia, ja, A.desc, typeOf<T>(), w.p.data(), w.lwork, &info) ==
                  CUSOLVER_STATUS_SUCCESS &&
              info == 0,
          "%s potri", tn<T>());
    const std::vector<T> v = A.get();
    auto X = [&](int64_t i, int64_t j) {
        return i >= j ? c64(v[(ja - 1 + j) * rows + ia - 1 + i]) : std::conj(c64(v[(ja - 1 + i) * rows + ia - 1 + j]));
    };
    double ie = 0;
    for (int64_t i = 0; i < n; ++i)
        for (int64_t j = 0; j < n; ++j) {
            std::complex<double> s = 0;
            for (int64_t k = 0; k < n; ++k) s += Ah(i, k) * X(k, j);
            ie = std::max(ie, std::abs(s - (i == j ? 1.0 : 0.0)));
        }
    bool upper = true;
    for (int64_t j = 0; j < n; ++j)
        for (int64_t i = 0; i < j; ++i) upper &= v[(ja - 1 + j) * rows + ia - 1 + i] == a0[(ja - 1 + j) * rows + ia - 1 + i];
    CHECK(ie <= 50 * tol * n && upper, "%s potri A X - I %.3g (upper untouched %d)", tn<T>(), ie, upper);
    // not positive definite at order 5
    std::vector<T> np = a0;
    np[(ja - 1 + 4) * rows + ia - 1 + 4] = T(-1000);
    A.put(np);
    CHECK(cusolverMgPotrf(H, CUBLAS_FILL_MODE_LOWER, n, A.arr(), ia, ja, A.desc, typeOf<T>(), w.p.data(), w.lwork, &info) ==
                  CUSOLVER_STATUS_SUCCESS &&
              info == 5,
          "%s potrf not PD info %d", tn<T>(), info);
}

template <class T> void testLU(int m, int n, bool pivots) {
    const int ia = 2, ja = 3, rows = m + 2, cols = n + 4;
    const double tol = tolOf<T>();
    Dist<T> A(rows, cols, TILE, G);
    Dist<int> P(1, cols, TILE, G, false);
    std::vector<T> a0 = randomMat<T>(rows, cols);
    if (!pivots) {   // a diagonally dominant sub(A) is safe without pivoting
        for (int i = 0; i < std::min(m, n); ++i) a0[(ja - 1 + i) * rows + ia - 1 + i] += T(static_cast<R_<T>>(2 * n));
        a0[(ja - 1) * rows + ia] = T(static_cast<R_<T>>(4 * n));   // partial pivoting would swap rows 1 and 2
    }
    A.put(a0);
    P.put(std::vector<int>(cols, -7));
    int64_t lw = 0;
    int** ip = pivots ? P.dev.data() : nullptr;
    CHECK(cusolverMgGetrf_bufferSize(H, m, n, A.arr(), ia, ja, A.desc, ip, typeOf<T>(), &lw) == CUSOLVER_STATUS_SUCCESS,
          "%s getrf bufferSize", tn<T>());
    Work<T> w(lw);
    int info = -99;
    CHECK(cusolverMgGetrf(H, m, n, A.arr(), ia, ja, A.desc, ip, typeOf<T>(), w.p.data(), w.lwork, &info) ==
                  CUSOLVER_STATUS_SUCCESS &&
              info == 0,
          "%s getrf %dx%d info %d", tn<T>(), m, n, info);
    const std::vector<T> f = A.get();
    const std::vector<int> piv = P.get();
    const int mn = std::min(m, n);
    // P A: the documented interchanges (row i with row ipiv(i), global rows) applied to sub(A)
    Mat pa(static_cast<size_t>(m) * n);
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < m; ++i) pa[j * m + i] = c64(a0[(ja - 1 + j) * rows + ia - 1 + i]);
    bool pivOk = true, pivUntouched = true;
    for (int j = 0; j < cols; ++j)
        if (!pivots || j < ja - 1 || j >= ja - 1 + mn) pivUntouched &= piv[j] == -7;
    if (pivots)
        for (int i = 0; i < mn; ++i) {
            const int r = piv[ja - 1 + i] - ia;   // global 1-based row -> 0-based row of sub(A)
            pivOk &= r >= i && r < m;
            if (r >= i && r < m)
                for (int j = 0; j < n; ++j) std::swap(pa[j * m + i], pa[j * m + r]);
        }
    double err = 0, scale = 0;
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < m; ++i) {
            std::complex<double> s = 0;
            for (int k = 0; k <= std::min(i, j) && k < mn; ++k) {
                const auto l = k == i ? std::complex<double>(1) : c64(f[(ja - 1 + k) * rows + ia - 1 + i]);
                s += l * c64(f[(ja - 1 + j) * rows + ia - 1 + k]);
            }
            err = std::max(err, std::abs(s - pa[j * m + i]));
            scale = std::max(scale, std::abs(pa[j * m + i]));
        }
    bool outside = true;
    for (int j = 0; j < cols; ++j)
        for (int i = 0; i < rows; ++i)
            if (i < ia - 1 || i >= ia - 1 + m || j < ja - 1 || j >= ja - 1 + n) outside &= f[j * rows + i] == a0[j * rows + i];
    CHECK(pivOk && pivUntouched && err <= 20 * tol * scale * n && outside, "%s getrf %dx%d pivots %d: P A - L U %.3g piv %d/%d out %d",
          tn<T>(), m, n, pivots, err, pivOk, pivUntouched, outside);
    if (m != n) return;
    // getrs on the factors
    const int nrhs = 2;
    Dist<T> B(n, nrhs, 3, G);
    std::vector<T> b0 = randomMat<T>(n, nrhs);
    B.put(b0);
    CHECK(cusolverMgGetrs_bufferSize(H, CUBLAS_OP_N, n, nrhs, A.arr(), ia, ja, A.desc, ip, B.arr(), 1, 1, B.desc, typeOf<T>(),
                                     &lw) == CUSOLVER_STATUS_SUCCESS,
          "%s getrs bufferSize", tn<T>());
    CHECK(cusolverMgGetrs(H, CUBLAS_OP_N, n, nrhs, A.arr(), ia, ja, A.desc, ip, B.arr(), 1, 1, B.desc, typeOf<T>(), w.p.data(),
                          w.lwork, &info) == CUSOLVER_STATUS_SUCCESS &&
              info == 0,
          "%s getrs", tn<T>());
    const std::vector<T> x = B.get();
    double res = 0, bs = 0;
    for (int c = 0; c < nrhs; ++c)
        for (int i = 0; i < n; ++i) {
            std::complex<double> s = 0;
            for (int k = 0; k < n; ++k) s += c64(a0[(ja - 1 + k) * rows + ia - 1 + i]) * c64(x[c * n + k]);
            res = std::max(res, std::abs(s - c64(b0[c * n + i])));
            bs = std::max(bs, std::abs(c64(b0[c * n + i])));
        }
    CHECK(res <= 100 * tol * bs * n, "%s getrs pivots %d residual %.3g", tn<T>(), pivots, res);
    // a singular sub(A): an exactly zero column gives U(3, 3) = 0
    std::vector<T> s0 = a0;
    for (int i = 0; i < m; ++i) s0[(ja - 1 + 2) * rows + ia - 1 + i] = T(0);
    A.put(s0);
    CHECK(cusolverMgGetrf(H, m, n, A.arr(), ia, ja, A.desc, P.dev.data(), typeOf<T>(), w.p.data(), w.lwork, &info) ==
                  CUSOLVER_STATUS_SUCCESS &&
              info == 3,
          "%s getrf singular info %d", tn<T>(), info);
}

template <class T> void testSyevd() {
    const int n = 19;
    const double tol = tolOf<T>();
    Dist<T> A(n, n, TILE, G);
    std::vector<T> a0 = randomMat<T>(n, n);
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < j; ++i) a0[j * n + i] = cj(a0[i * n + j]);   // Hermitian (the lower triangle is read)
    for (int i = 0; i < n; ++i) a0[i * n + i] = T(std::real(c64(a0[i * n + i])));
    using R = R_<T>;
    std::vector<R> wv(n), wn(n);
    int64_t lw = 0;
    CHECK(cusolverMgSyevd_bufferSize(H, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n, A.arr(), 1, 1, A.desc, wv.data(),
                                     typeOf<R>(), typeOf<T>(), &lw) == CUSOLVER_STATUS_SUCCESS,
          "%s syevd bufferSize", tn<T>());
    Work<T> w(lw);
    int info = -9;
    A.put(a0);
    CHECK(cusolverMgSyevd(H, CUSOLVER_EIG_MODE_NOVECTOR, CUBLAS_FILL_MODE_LOWER, n, A.arr(), 1, 1, A.desc, wn.data(), typeOf<R>(),
                          typeOf<T>(), w.p.data(), w.lwork, &info) == CUSOLVER_STATUS_SUCCESS &&
              info == 0,
          "%s syevd novector", tn<T>());
    A.put(a0);
    CHECK(cusolverMgSyevd(H, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n, A.arr(), 1, 1, A.desc, wv.data(), typeOf<R>(),
                          typeOf<T>(), w.p.data(), w.lwork, &info) == CUSOLVER_STATUS_SUCCESS &&
              info == 0,
          "%s syevd vector", tn<T>());
    const std::vector<T> v = A.get();
    double av = 0, orth = 0, wd = 0;
    bool asc = true;
    for (int k = 0; k < n; ++k) {
        if (k) asc &= wv[k - 1] <= wv[k];
        wd = std::max(wd, std::fabs(static_cast<double>(wv[k] - wn[k])));
        for (int i = 0; i < n; ++i) {
            std::complex<double> s = 0;
            for (int j = 0; j < n; ++j) s += c64(a0[j * n + i]) * c64(v[k * n + j]);
            av = std::max(av, std::abs(s - static_cast<double>(wv[k]) * c64(v[k * n + i])));
        }
        for (int l = 0; l < n; ++l) {
            std::complex<double> s = 0;
            for (int i = 0; i < n; ++i) s += std::conj(c64(v[k * n + i])) * c64(v[l * n + i]);
            orth = std::max(orth, std::abs(s - (k == l ? 1.0 : 0.0)));
        }
    }
    CHECK(asc && av <= 50 * tol * n && orth <= 50 * tol * n && wd <= 50 * tol * n,
          "%s syevd ascending %d |A V - V W| %.3g |V^H V - I| %.3g |W - W(novector)| %.3g", tn<T>(), asc, av, orth, wd);
}

// the documented argument errors: status INVALID_VALUE and info = -(the argument's number)
static void testArguments() {
    using T = double;
    const int n = 8;
    Dist<T> A(n, n, TILE, G), B(n, 1, TILE, G), Big(n, n, 600, G);
    Dist<int> P(1, n, TILE, G, false);
    std::vector<T> a0(n * n, 0.0);
    for (int i = 0; i < n; ++i) a0[i * n + i] = 2;
    A.put(a0);
    Work<T> w(n * TILE);
    double W[n];
    int info = 0;
    auto st = [&](cusolverStatus_t s, int want, const char* what) {
        CHECK(s == CUSOLVER_STATUS_INVALID_VALUE && info == -want, "%s: status %d info %d (want -%d)", what, s, info, want);
        info = 0;
    };
    st(cusolverMgPotrf(H, CUBLAS_FILL_MODE_UPPER, n, A.arr(), 1, 1, A.desc, CUDA_R_64F, w.p.data(), w.lwork, &info), 1, "potrf upper");
    st(cusolverMgPotrf(H, CUBLAS_FILL_MODE_LOWER, -1, A.arr(), 1, 1, A.desc, CUDA_R_64F, w.p.data(), w.lwork, &info), 2, "potrf N");
    st(cusolverMgPotrf(H, CUBLAS_FILL_MODE_LOWER, n, nullptr, 1, 1, A.desc, CUDA_R_64F, w.p.data(), w.lwork, &info), 3, "potrf A");
    st(cusolverMgPotrf(H, CUBLAS_FILL_MODE_LOWER, n, A.arr(), 2, 1, A.desc, CUDA_R_64F, w.p.data(), w.lwork, &info), 4, "potrf IA");
    st(cusolverMgPotrf(H, CUBLAS_FILL_MODE_LOWER, n, A.arr(), 1, 0, A.desc, CUDA_R_64F, w.p.data(), w.lwork, &info), 5, "potrf JA");
    st(cusolverMgPotrf(H, CUBLAS_FILL_MODE_LOWER, n, A.arr(), 1, 1, nullptr, CUDA_R_64F, w.p.data(), w.lwork, &info), 6, "potrf desc");
    st(cusolverMgPotrf(H, CUBLAS_FILL_MODE_LOWER, n, A.arr(), 1, 1, A.desc, CUDA_R_32F, w.p.data(), w.lwork, &info), 7, "potrf type");
    st(cusolverMgPotrf(H, CUBLAS_FILL_MODE_LOWER, n, A.arr(), 1, 1, A.desc, CUDA_R_64F, nullptr, w.lwork, &info), 8, "potrf work");
    st(cusolverMgPotrf(H, CUBLAS_FILL_MODE_LOWER, n, A.arr(), 1, 1, A.desc, CUDA_R_64F, w.p.data(), n * TILE - 1, &info), 9, "potrf lwork");
    st(cusolverMgPotri(H, CUBLAS_FILL_MODE_LOWER, n, A.arr(), 1, 1, A.desc, CUDA_C_64F, w.p.data(), w.lwork, &info), 7, "potri type");
    st(cusolverMgPotrs(H, CUBLAS_FILL_MODE_LOWER, n, -1, A.arr(), 1, 1, A.desc, B.arr(), 1, 1, B.desc, CUDA_R_64F, w.p.data(),
                       w.lwork, &info), 3, "potrs nrhs");
    st(cusolverMgPotrs(H, CUBLAS_FILL_MODE_LOWER, n, 2, A.arr(), 1, 1, A.desc, B.arr(), 1, 1, B.desc, CUDA_R_64F, w.p.data(),
                       w.lwork, &info), 10, "potrs B too narrow");
    st(cusolverMgPotrs(H, CUBLAS_FILL_MODE_LOWER, n, 1, A.arr(), 1, 1, A.desc, B.arr(), 1, 1, B.desc, CUDA_R_64F, w.p.data(),
                       w.lwork - 1, &info), 14, "potrs lwork");
    {   // B of another type than A; a complex W
        Dist<float> Bf(n, 1, TILE, G);
        st(cusolverMgPotrs(H, CUBLAS_FILL_MODE_LOWER, n, 1, A.arr(), 1, 1, A.desc, Bf.arr(), 1, 1, Bf.desc, CUDA_R_64F, w.p.data(),
                           w.lwork, &info), 12, "potrs B type");
        Dist<std::complex<double>> Ac(n, n, TILE, G);
        std::complex<double> Wc[n];
        st(cusolverMgSyevd(H, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n, Ac.arr(), 1, 1, Ac.desc, Wc, CUDA_C_64F,
                           CUDA_C_64F, w.p.data(), w.lwork, &info), 9, "syevd complex W");
    }
    st(cusolverMgGetrf(H, -1, n, A.arr(), 1, 1, A.desc, P.dev.data(), CUDA_R_64F, w.p.data(), w.lwork, &info), 1, "getrf M");
    st(cusolverMgGetrf(H, n, n, Big.arr(), 1, 1, Big.desc, P.dev.data(), CUDA_R_64F, w.p.data(), 600 * n, &info), 6, "getrf tile > 512");
    st(cusolverMgGetrf(H, n, n, A.arr(), 1, 1, A.desc, P.dev.data(), CUDA_R_64F, w.p.data(), w.lwork - 1, &info), 10, "getrf lwork");
    info = 0;
    CHECK(cusolverMgGetrf(H, n, n, A.arr(), 1, 1, A.desc, P.dev.data(), CUDA_R_64F, w.p.data(), w.lwork, &info) ==
              CUSOLVER_STATUS_SUCCESS,
          "getrf");
    st(cusolverMgGetrs(H, CUBLAS_OP_T, n, 1, A.arr(), 1, 1, A.desc, P.dev.data(), B.arr(), 1, 1, B.desc, CUDA_R_64F, w.p.data(),
                       w.lwork, &info), 1, "getrs trans");
    {
        std::vector<int> bad = P.get();
        bad[2] = 1;   // row 3 cannot be interchanged with an earlier row
        P.put(bad);
        st(cusolverMgGetrs(H, CUBLAS_OP_N, n, 1, A.arr(), 1, 1, A.desc, P.dev.data(), B.arr(), 1, 1, B.desc, CUDA_R_64F,
                           w.p.data(), w.lwork, &info), 8, "getrs pivot");
    }
    st(cusolverMgSyevd(H, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n - 1, A.arr(), 2, 1, A.desc, W, CUDA_R_64F,
                       CUDA_R_64F, w.p.data(), w.lwork, &info), 5, "syevd IA");
    st(cusolverMgSyevd(H, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER, n, A.arr(), 1, 1, A.desc, W, CUDA_R_64F, CUDA_R_64F,
                       w.p.data(), w.lwork, &info), 2, "syevd upper");
    st(cusolverMgSyevd(H, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n, A.arr(), 1, 1, A.desc, W, CUDA_R_32F, CUDA_R_64F,
                       w.p.data(), w.lwork, &info), 9, "syevd W type");
    st(cusolverMgSyevd(H, (cusolverEigMode_t)7, CUBLAS_FILL_MODE_LOWER, n, A.arr(), 1, 1, A.desc, W, CUDA_R_64F, CUDA_R_64F,
                       w.p.data(), w.lwork, &info), 1, "syevd jobz");
    // a grid other than the handle's device selection
    {
        cudaLibMgGrid_t g2 = nullptr;
        const int32_t ids[2] = {0, 0};
        cusolverMgCreateDeviceGrid(&g2, 1, 2, ids, CUDALIBMG_GRID_MAPPING_COL_MAJOR);
        cudaLibMgMatrixDesc_t d2 = nullptr;
        cusolverMgCreateMatrixDesc(&d2, n, n, n, TILE, CUDA_R_64F, g2);
        st(cusolverMgPotrf(H, CUBLAS_FILL_MODE_LOWER, n, A.arr(), 1, 1, d2, CUDA_R_64F, w.p.data(), w.lwork, &info), 6,
           "grid size != DeviceSelect");
        cusolverMgDestroyMatrixDesc(d2);
        cusolverMgDestroyGrid(g2);
    }
    // bufferSize: one tile column per device; invalid arguments refused
    int64_t lw = 0;
    CHECK(cusolverMgPotrf_bufferSize(H, CUBLAS_FILL_MODE_LOWER, n, nullptr, 1, 1, A.desc, CUDA_R_64F, &lw) ==
                  CUSOLVER_STATUS_SUCCESS &&
              lw == n * TILE,
          "bufferSize without A: %lld", static_cast<long long>(lw));
    CHECK(cusolverMgGetrf_bufferSize(H, n, n, A.arr(), 1, 1, A.desc, nullptr, CUDA_R_64F, nullptr) == CUSOLVER_STATUS_INVALID_VALUE,
          "bufferSize null lwork");
    CHECK(cusolverMgSyevd_bufferSize(H, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n, A.arr(), 1, 2, A.desc, nullptr,
                                     CUDA_R_64F, CUDA_R_64F, &lw) == CUSOLVER_STATUS_INVALID_VALUE,
          "syevd bufferSize JA");
    // NULL handle
    cusolverMgHandle_t h0 = nullptr;
    CHECK(cusolverMgPotrf(h0, CUBLAS_FILL_MODE_LOWER, n, A.arr(), 1, 1, A.desc, CUDA_R_64F, w.p.data(), w.lwork, &info) ==
              CUSOLVER_STATUS_NOT_INITIALIZED,
          "null handle");
    CHECK(cusolverMgGetrs_bufferSize(h0, CUBLAS_OP_N, n, 1, A.arr(), 1, 1, A.desc, nullptr, B.arr(), 1, 1, B.desc, CUDA_R_64F,
                                     &lw) == CUSOLVER_STATUS_NOT_INITIALIZED,
          "null handle bufferSize");
    CHECK(cusolverMgDestroy(h0) == CUSOLVER_STATUS_NOT_INITIALIZED, "destroy null");
    CHECK(cusolverMgDeviceSelect(h0, 1, nullptr) == CUSOLVER_STATUS_NOT_INITIALIZED, "select null handle");
}

static void testHelpers() {
    int count = 0;
    cudaGetDeviceCount(&count);
    cusolverMgHandle_t h = nullptr;
    CHECK(cusolverMgCreate(&h) == CUSOLVER_STATUS_SUCCESS && h, "create");
    CHECK(cusolverMgCreate(nullptr) == CUSOLVER_STATUS_INVALID_VALUE, "create null");
    int ids[33] = {};
    CHECK(cusolverMgDeviceSelect(h, 0, ids) == CUSOLVER_STATUS_INVALID_VALUE, "select 0");
    CHECK(cusolverMgDeviceSelect(h, 33, ids) == CUSOLVER_STATUS_INVALID_VALUE, "select 33");
    CHECK(cusolverMgDeviceSelect(h, 32, ids) == CUSOLVER_STATUS_SUCCESS, "select 32 logical devices of one GPU");
    ids[1] = count;
    CHECK(cusolverMgDeviceSelect(h, 2, ids) == CUSOLVER_STATUS_INVALID_VALUE, "select a device that does not exist");
    CHECK(cusolverMgDestroy(h) == CUSOLVER_STATUS_SUCCESS, "destroy");
    cudaLibMgGrid_t g = nullptr;
    const int32_t dv[3] = {0, 0, 0};
    CHECK(cusolverMgCreateDeviceGrid(&g, 2, 3, dv, CUDALIBMG_GRID_MAPPING_COL_MAJOR) == CUSOLVER_STATUS_INVALID_VALUE, "grid rows 2");
    CHECK(cusolverMgCreateDeviceGrid(&g, 1, 0, dv, CUDALIBMG_GRID_MAPPING_COL_MAJOR) == CUSOLVER_STATUS_INVALID_VALUE, "grid cols 0");
    CHECK(cusolverMgCreateDeviceGrid(&g, 1, 3, dv, (cusolverMgGridMapping_t)5) == CUSOLVER_STATUS_INVALID_VALUE, "grid mapping");
    CHECK(cusolverMgCreateDeviceGrid(nullptr, 1, 3, dv, CUDALIBMG_GRID_MAPPING_ROW_MAJOR) == CUSOLVER_STATUS_INVALID_VALUE, "grid null");
    CHECK(cusolverMgCreateDeviceGrid(&g, 1, 3, dv, CUDALIBMG_GRID_MAPPING_ROW_MAJOR) == CUSOLVER_STATUS_SUCCESS, "grid");
    cudaLibMgMatrixDesc_t d = nullptr;
    CHECK(cusolverMgCreateMatrixDesc(&d, 10, 10, 5, 2, CUDA_R_64F, g) == CUSOLVER_STATUS_INVALID_VALUE, "rows != rowBlock");
    CHECK(cusolverMgCreateMatrixDesc(&d, -1, 10, -1, 2, CUDA_R_64F, g) == CUSOLVER_STATUS_INVALID_VALUE, "rows < 0");
    CHECK(cusolverMgCreateMatrixDesc(&d, 10, 10, 10, 0, CUDA_R_64F, g) == CUSOLVER_STATUS_INVALID_VALUE, "colBlock 0");
    CHECK(cusolverMgCreateMatrixDesc(&d, 10, 10, 10, 2, CUDA_R_16F, g) == CUSOLVER_STATUS_INVALID_VALUE, "half");
    CHECK(cusolverMgCreateMatrixDesc(&d, 10, 10, 10, 2, CUDA_R_64F, nullptr) == CUSOLVER_STATUS_INVALID_VALUE, "no grid");
    CHECK(cusolverMgCreateMatrixDesc(&d, 10, 10, 10, 2, CUDA_C_32F, g) == CUSOLVER_STATUS_SUCCESS, "desc");
    CHECK(cusolverMgDestroyMatrixDesc(d) == CUSOLVER_STATUS_SUCCESS, "destroy desc");
    CHECK(cusolverMgDestroyGrid(g) == CUSOLVER_STATUS_SUCCESS, "destroy grid");
}

template <class T> void allRoutines() {
    testCholesky<T>();
    testLU<T>(23, 23, true);
    testLU<T>(23, 23, false);
    testLU<T>(26, 17, true);
    testLU<T>(15, 22, true);
    testSyevd<T>();
}

static void onGrid(const std::vector<int>& devices, int tilesNote) {
    G = static_cast<int>(devices.size());
    cusolverMgCreate(&H);
    std::vector<int> sel = devices;
    CHECK(cusolverMgDeviceSelect(H, G, sel.data()) == CUSOLVER_STATUS_SUCCESS, "select %d devices", G);
    std::vector<int32_t> ids(devices.begin(), devices.end());
    CHECK(cusolverMgCreateDeviceGrid(&GRID, 1, G, ids.data(), CUDALIBMG_GRID_MAPPING_COL_MAJOR) == CUSOLVER_STATUS_SUCCESS,
          "grid of %d", G);
    allRoutines<float>();
    allRoutines<double>();
    allRoutines<std::complex<float>>();
    allRoutines<std::complex<double>>();
    if (tilesNote) testArguments();
    cusolverMgDestroyGrid(GRID);
    cusolverMgDestroy(H);
}

int main() {
    testHelpers();
    onGrid({0, 0, 0}, 1);   // three logical devices on one GPU (documented)
    onGrid({0}, 0);         // one device holding every tile
    int count = 0;
    cudaGetDeviceCount(&count);
    if (count >= 2) onGrid({1, 0}, 0);   // distinct devices, in any order
    std::printf("cusolverMg: %d checks, %d failed (%d devices)\n", g_checks, g_fail, count);
    return g_fail ? 1 : 0;
}
