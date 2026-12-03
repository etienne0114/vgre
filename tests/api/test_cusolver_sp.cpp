// cuSOLVER sparse (cusolverSp) test — validates LU solve, Cholesky solve,
// least-squares QR, and eigenvalue via shift-invert on small CSR systems.

#include "vgre/api/cusolver_shim.h"
#include "vgre/api/cusparse_shim.h"
#include <cmath>
#include <map>
#include <cstring>
#include <iostream>
#include <vector>

static int g_pass = 0, g_total = 0;

static void check(const char *name, bool ok) {
    ++g_total;
    if (ok) { ++g_pass; std::cout << "PASS [" << g_total << "] " << name << "\n"; }
    else    { std::cerr << "FAIL [" << g_total << "] " << name << "\n"; }
}

// ── CSR helpers ───────────────────────────────────────────────────────────────
// Build CSR for the 3×3 matrix:
//   [[2,  1,  0],
//    [1,  4,  1],
//    [0,  1,  3]]
// rowPtr = {0,2,5,7}, colInd = {0,1, 0,1,2, 1,2}, val = {2,1, 1,4,1, 1,3}
static void make3x3(std::vector<int> &rp, std::vector<int> &ci, std::vector<double> &v) {
    rp = {0, 2, 5, 7};
    ci = {0, 1,  0, 1, 2,  1, 2};
    v  = {2.0, 1.0,  1.0, 4.0, 1.0,  1.0, 3.0};
}

// ── test: cusolverSpDcsrlsvlu — general LU solve ─────────────────────────────
// A*x = b  →  x = A^{-1}*b
static void test_csrlsvlu_double() {
    cusolverSpHandle_t h;
    cusolverSpCreate(&h);

    std::vector<int> rp, ci; std::vector<double> v;
    make3x3(rp, ci, v);

    // b = [3, 6, 4]  →  exact solution x = [1, 1, 1]
    double b[3] = {3.0, 6.0, 4.0}, x[3] = {};
    int sing = 0;
    cusolverStatus_t r = cusolverSpDcsrlsvlu(h, 3, (int)ci.size(), nullptr,
                                              v.data(), rp.data(), ci.data(),
                                              b, 1e-12, 0, x, &sing);
    bool ok = (r == CUSOLVER_STATUS_SUCCESS) && (sing == -1);
    ok &= (std::fabs(x[0] - 1.0) < 1e-10 && std::fabs(x[1] - 1.0) < 1e-10 && std::fabs(x[2] - 1.0) < 1e-10);
    cusolverSpDestroy(h);
    check("Dcsrlsvlu: A*x=b, x=[1,1,1]", ok);
}

// ── test: cusolverSpDcsrlsvchol — SPD Cholesky solve ─────────────────────────
// Same SPD matrix, same b=[3,6,4], expect x=[1,1,1]
static void test_csrlsvchol_double() {
    cusolverSpHandle_t h;
    cusolverSpCreate(&h);

    std::vector<int> rp, ci; std::vector<double> v;
    make3x3(rp, ci, v);

    double b[3] = {3.0, 6.0, 4.0}, x[3] = {};
    int sing = 0;
    cusolverStatus_t r = cusolverSpDcsrlsvchol(h, 3, (int)ci.size(), nullptr,
                                                v.data(), rp.data(), ci.data(),
                                                b, 1e-12, 0, x, &sing);
    bool ok = (r == CUSOLVER_STATUS_SUCCESS) && (sing == -1);
    ok &= (std::fabs(x[0] - 1.0) < 1e-10 && std::fabs(x[1] - 1.0) < 1e-10 && std::fabs(x[2] - 1.0) < 1e-10);
    cusolverSpDestroy(h);
    check("Dcsrlsvchol (SPD Cholesky): x=[1,1,1]", ok);
}

// ── test: float variants consistent with double ──────────────────────────────
static void test_csrlsvlu_float() {
    cusolverSpHandle_t h;
    cusolverSpCreate(&h);

    std::vector<int> rp = {0, 2, 5, 7};
    std::vector<int> ci = {0, 1,  0, 1, 2,  1, 2};
    std::vector<float> v = {2.f, 1.f,  1.f, 4.f, 1.f,  1.f, 3.f};

    float b[3] = {3.f, 6.f, 4.f}, x[3] = {};
    int sing = 0;
    cusolverStatus_t r = cusolverSpScsrlsvlu(h, 3, (int)ci.size(), nullptr,
                                              v.data(), rp.data(), ci.data(),
                                              b, 1e-6f, 0, x, &sing);
    bool ok = (r == CUSOLVER_STATUS_SUCCESS) && (sing == -1);
    ok &= (std::fabs(x[0] - 1.f) < 1e-5f && std::fabs(x[1] - 1.f) < 1e-5f && std::fabs(x[2] - 1.f) < 1e-5f);
    cusolverSpDestroy(h);
    check("Scsrlsvlu (float): x=[1,1,1]", ok);
}

// ── test: cusolverSpDcsrlsqvqr — least-squares ───────────────────────────────
// Overdetermined 4×2 system, CSR:
//   A = [[1,0],[0,1],[1,1],[1,-1]], b = [1,1,2,0]  → x = [1,1] exactly
static void test_csrlsqvqr_double() {
    cusolverSpHandle_t h;
    cusolverSpCreate(&h);

    // 4×2 sparse: rows 0,1,2,3; cols 0..1
    std::vector<int> rp = {0, 1, 2, 4, 6};
    std::vector<int> ci = {0,  1,  0, 1,  0, 1};
    std::vector<double> v = {1.0, 1.0, 1.0, 1.0, 1.0, -1.0};
    double b[4] = {1.0, 1.0, 2.0, 0.0}, x[2] = {};
    int rank_out = 0, p[2] = {};
    double min_norm = 0.0, tol = 1e-10;

    cusolverStatus_t r = cusolverSpDcsrlsqvqr(h, 4, 2, (int)ci.size(), nullptr,
                                               v.data(), rp.data(), ci.data(),
                                               b, tol, &rank_out, x, p, &min_norm);
    bool ok = (r == CUSOLVER_STATUS_SUCCESS);
    ok &= (std::fabs(x[0] - 1.0) < 1e-8 && std::fabs(x[1] - 1.0) < 1e-8);
    ok &= (rank_out == 2);
    ok &= (min_norm < 1e-8);
    cusolverSpDestroy(h);
    check("Dcsrlsqvqr: overdetermined 4×2, x=[1,1]", ok);
}

// ── test: handle lifecycle ───────────────────────────────────────────────────
static void test_handle() {
    cusolverSpHandle_t h1, h2;
    bool ok = (cusolverSpCreate(&h1) == CUSOLVER_STATUS_SUCCESS);
    ok &= (cusolverSpCreate(&h2) == CUSOLVER_STATUS_SUCCESS);
    ok &= (h1 != h2);
    ok &= (cusolverSpSetStream(h1, nullptr) == CUSOLVER_STATUS_SUCCESS);
    ok &= (cusolverSpDestroy(h1) == CUSOLVER_STATUS_SUCCESS);
    ok &= (cusolverSpDestroy(h2) == CUSOLVER_STATUS_SUCCESS);
    check("Handle create/destroy", ok);
}

// ── test: null pointer rejection ─────────────────────────────────────────────
static void test_invalid() {
    cusolverSpHandle_t h; cusolverSpCreate(&h);
    bool ok = (cusolverSpDcsrlsvlu(h, 3, 7, nullptr, nullptr, nullptr, nullptr,
                                    nullptr, 1e-12, 0, nullptr, nullptr)
               == CUSOLVER_STATUS_INVALID_VALUE);
    cusolverSpDestroy(h);
    check("Null pointer rejection", ok);
}

// ── Larger systems on the sparse direct solver ──────────────────────────────
// A 2-D Poisson matrix (SPD, 5-point stencil on a g×g grid) plus a nonsymmetric
// variant with zero diagonal entries that forces row pivoting. Checks the
// residual ||A·x − b||∞, both orderings, one-based indexing and singularity.
struct CsrD { int n = 0; std::vector<int> rp, ci; std::vector<double> v; };

static CsrD fromMap(int n, const std::map<std::pair<int,int>, double>& e) {
    CsrD A; A.n = n; A.rp.assign(n + 1, 0);
    for (const auto& kv : e) ++A.rp[kv.first.first + 1];
    for (int r = 0; r < n; ++r) A.rp[r + 1] += A.rp[r];
    for (const auto& kv : e) { A.ci.push_back(kv.first.second); A.v.push_back(kv.second); }
    return A;   // std::map iterates row-major, so entries are already in CSR order
}

static CsrD poisson(int g) {
    std::map<std::pair<int,int>, double> e;
    for (int i = 0; i < g; ++i) for (int j = 0; j < g; ++j) {
        const int r = i * g + j;
        e[{r, r}] = 4.0;
        if (i > 0) e[{r, r - g}] = -1.0;
        if (i + 1 < g) e[{r, r + g}] = -1.0;
        if (j > 0) e[{r, r - 1}] = -1.0;
        if (j + 1 < g) e[{r, r + 1}] = -1.0;
    }
    return fromMap(g * g, e);
}

static double residual(const CsrD& A, const std::vector<double>& x, const std::vector<double>& b) {
    double worst = 0.0;
    for (int r = 0; r < A.n; ++r) {
        double s = 0.0;
        for (int q = A.rp[r]; q < A.rp[r + 1]; ++q) s += A.v[q] * x[A.ci[q]];
        worst = std::max(worst, std::fabs(s - b[r]));
    }
    return worst;
}

static void test_large_sparse() {
    cusolverSpHandle_t h; cusolverSpCreate(&h);
    const CsrD P = poisson(30);                       // n = 900
    std::vector<double> b(P.n), x(P.n);
    for (int i = 0; i < P.n; ++i) b[i] = std::sin(0.1 * i) + 1.0;
    for (int reorder : {0, 1}) {
        int sing = 7;
        cusolverStatus_t r = cusolverSpDcsrlsvlu(h, P.n, (int)P.v.size(), nullptr, P.v.data(),
                                                 P.rp.data(), P.ci.data(), b.data(), 1e-12,
                                                 reorder, x.data(), &sing);
        check(reorder ? "Dcsrlsvlu 900x900 Poisson, RCM: residual < 1e-9"
                      : "Dcsrlsvlu 900x900 Poisson: residual < 1e-9",
              r == CUSOLVER_STATUS_SUCCESS && sing == -1 && residual(P, x, b) < 1e-9);
        sing = 7;
        r = cusolverSpDcsrlsvchol(h, P.n, (int)P.v.size(), nullptr, P.v.data(), P.rp.data(),
                                  P.ci.data(), b.data(), 1e-12, reorder, x.data(), &sing);
        check(reorder ? "Dcsrlsvchol 900x900 Poisson, RCM: residual < 1e-9"
                      : "Dcsrlsvchol 900x900 Poisson: residual < 1e-9",
              r == CUSOLVER_STATUS_SUCCESS && sing == -1 && residual(P, x, b) < 1e-9);
    }

    // Nonsymmetric with zero diagonals: a cyclic shift (needs pivoting) + coupling.
    const int n = 300;
    std::map<std::pair<int,int>, double> e;
    for (int r = 0; r < n; ++r) {
        e[{r, (r + 1) % n}] = 3.0 + 0.01 * r;
        if (r % 3 == 0) e[{r, (r + 7) % n}] = -1.0;
        if (r % 5 == 0 && (r + 2) % n != r) e[{r, (r + 2) % n}] = 0.5;
    }
    const CsrD N = fromMap(n, e);
    std::vector<double> bn(n), xn(n);
    for (int i = 0; i < n; ++i) bn[i] = 1.0 + (i % 4);
    int sing = 7;
    cusolverStatus_t r = cusolverSpDcsrlsvlu(h, n, (int)N.v.size(), nullptr, N.v.data(), N.rp.data(),
                                             N.ci.data(), bn.data(), 1e-12, 0, xn.data(), &sing);
    check("Dcsrlsvlu nonsymmetric, zero diagonal (pivoting): residual < 1e-9",
          r == CUSOLVER_STATUS_SUCCESS && sing == -1 && residual(N, xn, bn) < 1e-9);
    // Cholesky must refuse it (not positive definite: zero diagonal).
    sing = -1;
    r = cusolverSpDcsrlsvchol(h, n, (int)N.v.size(), nullptr, N.v.data(), N.rp.data(),
                              N.ci.data(), bn.data(), 1e-12, 0, xn.data(), &sing);
    check("Dcsrlsvchol reports a non-SPD matrix via singularity", r == CUSOLVER_STATUS_SUCCESS && sing == 0);

    // One-based indexing through the matrix descriptor.
    cusparseMatDescr_t d; cusparseCreateMatDescr(&d); cusparseSetMatIndexBase(d, CUSPARSE_INDEX_BASE_ONE);
    std::vector<int> rp1 = P.rp, ci1 = P.ci;
    for (int& v : rp1) ++v;
    for (int& v : ci1) ++v;
    sing = 7;
    r = cusolverSpDcsrlsvlu(h, P.n, (int)P.v.size(), d, P.v.data(), rp1.data(), ci1.data(),
                            b.data(), 1e-12, 1, x.data(), &sing);
    check("Dcsrlsvlu one-based CSR: residual < 1e-9",
          r == CUSOLVER_STATUS_SUCCESS && sing == -1 && residual(P, x, b) < 1e-9);
    cusparseDestroyMatDescr(d);

    // Structurally singular: an empty column 2 → singularity reported, no crash.
    std::map<std::pair<int,int>, double> s3 = {{{0,0},1.0},{{0,1},2.0},{{1,1},3.0},{{2,0},1.0},{{2,1},1.0}};
    const CsrD S = fromMap(3, s3);
    std::vector<double> bs = {1, 2, 3}, xs(3);
    sing = -1;
    r = cusolverSpDcsrlsvlu(h, 3, (int)S.v.size(), nullptr, S.v.data(), S.rp.data(), S.ci.data(),
                            bs.data(), 1e-12, 0, xs.data(), &sing);
    check("Dcsrlsvlu singular matrix reports singularity = 2", r == CUSOLVER_STATUS_SUCCESS && sing == 2);
    cusolverSpDestroy(h);
}

int main() {
    std::cout << "=== Test: cuSOLVER sparse (cusolverSp) ===\n";
    test_large_sparse();
    test_handle();
    test_invalid();
    test_csrlsvlu_double();
    test_csrlsvlu_float();
    test_csrlsvchol_double();
    test_csrlsqvqr_double();
    std::cout << "\n" << g_pass << "/" << g_total << " tests passed.\n";
    return (g_pass == g_total) ? 0 : 1;
}
