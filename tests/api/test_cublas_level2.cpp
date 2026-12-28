/**
 * Test: cuBLAS Level-2 functions (P2.3)
 *
 * Verifies: TRSV, GER, SYMV, GBMV, SYR, SYR2, TRMV
 * Both single (S) and double (D) precision.
 */

#include <iostream>
#include <cmath>
#include <cstring>

extern "C" {
typedef int cublasStatus_t;
#define CUBLAS_STATUS_SUCCESS 0
#define CUBLAS_STATUS_INVALID_VALUE 7

typedef void* cublasHandle_t;

// Enums
typedef int cublasFillMode_t;
typedef int cublasDiagType_t;
typedef int cublasOperation_t;
#define CUBLAS_FILL_MODE_LOWER 0
#define CUBLAS_FILL_MODE_UPPER 1
#define CUBLAS_DIAG_NON_UNIT 0
#define CUBLAS_DIAG_UNIT 1
#define CUBLAS_OP_N 0
#define CUBLAS_OP_T 1

cublasStatus_t cublasCreate_v2(cublasHandle_t* handle);
cublasStatus_t cublasDestroy_v2(cublasHandle_t handle);

cublasStatus_t cublasStrsv_v2(cublasHandle_t, cublasFillMode_t, cublasOperation_t,
    cublasDiagType_t, int, const float*, int, float*, int);
cublasStatus_t cublasDtrsv_v2(cublasHandle_t, cublasFillMode_t, cublasOperation_t,
    cublasDiagType_t, int, const double*, int, double*, int);
cublasStatus_t cublasSger_v2(cublasHandle_t, int, int, const float*, const float*, int,
    const float*, int, float*, int);
cublasStatus_t cublasDger_v2(cublasHandle_t, int, int, const double*, const double*, int,
    const double*, int, double*, int);
cublasStatus_t cublasSsymv_v2(cublasHandle_t, cublasFillMode_t, int, const float*,
    const float*, int, const float*, int, const float*, float*, int);
cublasStatus_t cublasDsymv_v2(cublasHandle_t, cublasFillMode_t, int, const double*,
    const double*, int, const double*, int, const double*, double*, int);
cublasStatus_t cublasSgbmv_v2(cublasHandle_t, cublasOperation_t, int, int, int, int,
    const float*, const float*, int, const float*, int, const float*, float*, int);
cublasStatus_t cublasDgbmv_v2(cublasHandle_t, cublasOperation_t, int, int, int, int,
    const double*, const double*, int, const double*, int, const double*, double*, int);
cublasStatus_t cublasSsyr_v2(cublasHandle_t, cublasFillMode_t, int, const float*,
    const float*, int, float*, int);
cublasStatus_t cublasDsyr_v2(cublasHandle_t, cublasFillMode_t, int, const double*,
    const double*, int, double*, int);
cublasStatus_t cublasSsyr2_v2(cublasHandle_t, cublasFillMode_t, int, const float*,
    const float*, int, const float*, int, float*, int);
cublasStatus_t cublasDsyr2_v2(cublasHandle_t, cublasFillMode_t, int, const double*,
    const double*, int, const double*, int, double*, int);
cublasStatus_t cublasStrmv_v2(cublasHandle_t, cublasFillMode_t, cublasOperation_t,
    cublasDiagType_t, int, const float*, int, float*, int);
cublasStatus_t cublasDtrmv_v2(cublasHandle_t, cublasFillMode_t, cublasOperation_t,
    cublasDiagType_t, int, const double*, int, double*, int);
// QUEUE-31: packed triangular operations
cublasStatus_t cublasStpmv_v2(cublasHandle_t, cublasFillMode_t, cublasOperation_t,
    cublasDiagType_t, int, const float*, float*, int);
cublasStatus_t cublasDtpmv_v2(cublasHandle_t, cublasFillMode_t, cublasOperation_t,
    cublasDiagType_t, int, const double*, double*, int);
cublasStatus_t cublasStpsv_v2(cublasHandle_t, cublasFillMode_t, cublasOperation_t,
    cublasDiagType_t, int, const float*, float*, int);
cublasStatus_t cublasDtpsv_v2(cublasHandle_t, cublasFillMode_t, cublasOperation_t,
    cublasDiagType_t, int, const double*, double*, int);

// ── New functions under test ──────────────────────────────────────────────────
cublasStatus_t cublasSgemv_v2(cublasHandle_t, cublasOperation_t,
    int, int, const float*, const float*, int, const float*, int,
    const float*, float*, int);
cublasStatus_t cublasDgemv_v2(cublasHandle_t, cublasOperation_t,
    int, int, const double*, const double*, int, const double*, int,
    const double*, double*, int);

struct cuComplex { float x, y; };
struct cuDoubleComplex { double x, y; };

cublasStatus_t cublasCher_v2(cublasHandle_t, cublasFillMode_t, int,
    const float*, const cuComplex*, int, cuComplex*, int);
cublasStatus_t cublasZher_v2(cublasHandle_t, cublasFillMode_t, int,
    const double*, const cuDoubleComplex*, int, cuDoubleComplex*, int);
}

static bool approx_eq(float a, float b, float eps = 1e-5f) {
    return std::abs(a - b) <= eps;
}
static bool approx_eq(double a, double b, double eps = 1e-9) {
    return std::abs(a - b) <= eps;
}

int main() {
    std::cout << "=== Test: cuBLAS Level-2 (P2.3) ===\n";
    int pass = 0, total = 0;

    cublasHandle_t handle;
    if (cublasCreate_v2(&handle) != CUBLAS_STATUS_SUCCESS) {
        std::cerr << "FAIL: cublasCreate\n";
        return 1;
    }

    // ── 1. STRSV (upper, non-unit) ─────────────────────────────────────────
    ++total;
    {
        // Solve U*x = b where U = [2 3; 0 4], b = [14; 8]
        // x2 = 8/4 = 2, x1 = (14-3*2)/2 = 4
        float A[4] = {2,0, 3,4}; // column-major: A(0,0)=2, A(1,0)=0, A(0,1)=3, A(1,1)=4
        float x[2] = {14,8};
        auto r = cublasStrsv_v2(handle, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_N,
                                CUBLAS_DIAG_NON_UNIT, 2, A, 2, x, 1);
        bool ok = (r == CUBLAS_STATUS_SUCCESS) &&
                  approx_eq(x[0], 4.0f) && approx_eq(x[1], 2.0f);
        if (ok) { std::cout << "PASS [1] Strsv upper non-unit\n"; ++pass; }
        else    std::cerr << "FAIL [1] Strsv (x=" << x[0] << "," << x[1] << ")\n";
    }

    // ── 2. STRSV (lower, unit diag) ────────────────────────────────────────
    ++total;
    {
        // Solve L*x = b where L = [1 0; 2 1], b = [3; 7]
        // x1 = 3, x2 = 7-2*3 = 1
        float A[4] = {1,2, 0,1};   // column-major
        float x[2] = {3,7};
        auto r = cublasStrsv_v2(handle, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N,
                                CUBLAS_DIAG_UNIT, 2, A, 2, x, 1);
        bool ok = (r == CUBLAS_STATUS_SUCCESS) &&
                  approx_eq(x[0], 3.0f) && approx_eq(x[1], 1.0f);
        if (ok) { std::cout << "PASS [2] Strsv lower unit\n"; ++pass; }
        else    std::cerr << "FAIL [2] Strsv (x=" << x[0] << "," << x[1] << ")\n";
    }

    // ── 3. DTRSV (transpose, upper) ────────────────────────────────────────
    ++total;
    {
        // Solve U^T*x = b where U = [2 1; 0 3], b = [5; 9]
        // x1 = 5/2 = 2.5, x2 = (9-1*2.5)/3 = 2.1666...
        double A[4] = {2,0, 1,3};   // column-major
        double x[2] = {5,9};
        auto r = cublasDtrsv_v2(handle, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_T,
                                CUBLAS_DIAG_NON_UNIT, 2, A, 2, x, 1);
        bool ok = (r == CUBLAS_STATUS_SUCCESS) &&
                  approx_eq(x[0], 2.5) && approx_eq(x[1], 13.0/6.0);
        if (ok) { std::cout << "PASS [3] Dtrsv transpose upper\n"; ++pass; }
        else    std::cerr << "FAIL [3] Dtrsv (x=" << x[0] << "," << x[1] << ")\n";
    }

    // ── 4. SGER ────────────────────────────────────────────────────────────
    ++total;
    {
        float A[4] = {1,3, 2,4};   // column-major [1 2; 3 4]
        float x[2] = {1,2}, y[2] = {3,4};
        float alpha = 0.5f;
        auto r = cublasSger_v2(handle, 2, 2, &alpha, x, 1, y, 1, A, 2);
        // A += 0.5 * [1;2] * [3 4] = 0.5 * [3 4; 6 8] = [1.5 2; 3 4]
        // A becomes [1+1.5, 2+2, 3+3, 4+4] = [2.5, 4, 6, 8]
        bool ok = (r == CUBLAS_STATUS_SUCCESS) &&
                  approx_eq(A[0], 2.5f) && approx_eq(A[1], 6.0f) &&
                  approx_eq(A[2], 4.0f) && approx_eq(A[3], 8.0f);   // column-major [2.5 4; 6 8]
        if (ok) { std::cout << "PASS [4] Sger\n"; ++pass; }
        else    std::cerr << "FAIL [4] Sger\n";
    }

    // ── 5. DGER ────────────────────────────────────────────────────────────
    ++total;
    {
        double A[4] = {10,20, 30,40};
        double x[2] = {1,1}, y[2] = {1,1};
        double alpha = 1.0;
        auto r = cublasDger_v2(handle, 2, 2, &alpha, x, 1, y, 1, A, 2);
        bool ok = (r == CUBLAS_STATUS_SUCCESS) &&
                  approx_eq(A[0], 11.0) && approx_eq(A[1], 21.0) &&
                  approx_eq(A[2], 31.0) && approx_eq(A[3], 41.0);
        if (ok) { std::cout << "PASS [5] Dger\n"; ++pass; }
        else    std::cerr << "FAIL [5] Dger\n";
    }

    // ── 6. SSYMV (upper) ───────────────────────────────────────────────────
    ++total;
    {
        // A = [2 1; 1 3] (symmetric, upper stored)
        // y = 1.0 * A * [1; 2] + 0.0 * y = [2*1+1*2; 1*1+3*2] = [4; 7]
        float A[4] = {2,0, 1,3}; // column-major upper: A(0,0)=2, A(0,1)=1, A(1,1)=3
        float x[2] = {1,2};
        float y[2] = {0,0};
        float alpha = 1.0f, beta = 0.0f;
        auto r = cublasSsymv_v2(handle, CUBLAS_FILL_MODE_UPPER, 2,
                                  &alpha, A, 2, x, 1, &beta, y, 1);
        bool ok = (r == CUBLAS_STATUS_SUCCESS) &&
                  approx_eq(y[0], 4.0f) && approx_eq(y[1], 7.0f);
        if (ok) { std::cout << "PASS [6] Ssymv upper\n"; ++pass; }
        else    std::cerr << "FAIL [6] Ssymv (y=" << y[0] << "," << y[1] << ")\n";
    }

    // ── 7. DSYMV (lower) ───────────────────────────────────────────────────
    ++total;
    {
        // A = [2 1; 1 3] (symmetric, lower stored)
        double A[4] = {2,1, 0,3}; // column-major lower: A(0,0)=2, A(1,0)=1, A(1,1)=3
        double x[2] = {1,2};
        double y[2] = {0,0};
        double alpha = 1.0, beta = 0.0;
        auto r = cublasDsymv_v2(handle, CUBLAS_FILL_MODE_LOWER, 2,
                                  &alpha, A, 2, x, 1, &beta, y, 1);
        bool ok = (r == CUBLAS_STATUS_SUCCESS) &&
                  approx_eq(y[0], 4.0) && approx_eq(y[1], 7.0);
        if (ok) { std::cout << "PASS [7] Dsymv lower\n"; ++pass; }
        else    std::cerr << "FAIL [7] Dsymv (y=" << y[0] << "," << y[1] << ")\n";
    }

    // ── 8. SGBMV (non-transpose) ───────────────────────────────────────────
    ++total;
    {
        // 3×3 banded matrix with kl=1, ku=1 (tridiagonal)
        // Band storage: A has (kl+ku+1)=3 rows, 3 cols
        // A[k][j] where k = ku + i - j
        // For i=j: k=1, A[1][j] = diagonal
        // For i=j-1 (super): k=0, A[0][j] = super-diagonal
        // For i=j+1 (sub): k=2, A[2][j] = sub-diagonal
        float bandA[9] = {
            0, 2, 3,   // super-diagonal: A[0][1]=2, A[0][2]=3
            1, 4, 5,   // diagonal: A[1][0]=1, A[1][1]=4, A[1][2]=5
            6, 7, 0    // sub-diagonal: A[2][0]=6, A[2][1]=7
        };
        float x[3] = {1,1,1};
        float y[3] = {0,0,0};
        float alpha = 1.0f, beta = 0.0f;
        auto r = cublasSgbmv_v2(handle, CUBLAS_OP_N, 3, 3, 1, 1,
                                  &alpha, bandA, 3, x, 1, &beta, y, 1);
        // y[0] = 1*1 + 2*1 = 3
        // y[1] = 6*1 + 4*1 + 3*1 = 13
        // y[2] = 7*1 + 5*1 = 12
        bool ok = (r == CUBLAS_STATUS_SUCCESS) &&
                  approx_eq(y[0], 3.0f) && approx_eq(y[1], 13.0f) && approx_eq(y[2], 12.0f);
        if (ok) { std::cout << "PASS [8] Sgbmv non-trans\n"; ++pass; }
        else    std::cerr << "FAIL [8] Sgbmv (y=" << y[0] << "," << y[1] << "," << y[2] << ")\n";
    }

    // ── 9. SSYR (upper) ────────────────────────────────────────────────────
    ++total;
    {
        float A[4] = {1,0, 0,1};
        float x[2] = {2,3};
        float alpha = 1.0f;
        auto r = cublasSsyr_v2(handle, CUBLAS_FILL_MODE_UPPER, 2,
                                  &alpha, x, 1, A, 2);
        // A += [2;3]*[2 3] = [4 6; 6 9]
        // A becomes [1+4, 0+6, 0+6, 1+9] = [5, 6, 6, 10]
        // But upper stored: A[0]=5, A[1]=6, A[2]=6, A[3]=10
        bool ok = (r == CUBLAS_STATUS_SUCCESS) &&
                  approx_eq(A[0], 5.0f) && approx_eq(A[2], 6.0f) && approx_eq(A[1], 0.0f) &&
                  approx_eq(A[3], 10.0f);   // column-major upper: A(1,0) untouched
        if (ok) { std::cout << "PASS [9] Ssyr upper\n"; ++pass; }
        else    std::cerr << "FAIL [9] Ssyr (A=" << A[0] << "," << A[1] << "," << A[2] << "," << A[3] << ")\n";
    }

    // ── 10. SSYR2 (upper) ──────────────────────────────────────────────────
    ++total;
    {
        float A[4] = {0,0, 0,0};
        float x[2] = {1,2}, y[2] = {3,4};
        float alpha = 1.0f;
        auto r = cublasSsyr2_v2(handle, CUBLAS_FILL_MODE_UPPER, 2,
                                 &alpha, x, 1, y, 1, A, 2);
        // A = x*y^T + y*x^T = [1*3+3*1, 1*4+3*2; 2*3+4*1, 2*4+4*2]
        //   = [6, 10; 10, 16]
        // Upper stored: A[0]=6, A[1]=10, A[2]=10, A[3]=16
        bool ok = (r == CUBLAS_STATUS_SUCCESS) &&
                  approx_eq(A[0], 6.0f) && approx_eq(A[2], 10.0f) && approx_eq(A[1], 0.0f) &&
                  approx_eq(A[3], 16.0f);   // column-major upper: A(1,0) untouched
        if (ok) { std::cout << "PASS [10] Ssyr2 upper\n"; ++pass; }
        else    std::cerr << "FAIL [10] Ssyr2 (A=" << A[0] << "," << A[1] << "," << A[2] << "," << A[3] << ")\n";
    }

    // ── 11. STRMV (upper non-unit) ─────────────────────────────────────────
    ++total;
    {
        float A[4] = {2,0, 1,3};   // column-major upper [2 1; 0 3]
        float x[2] = {1,1};
        auto r = cublasStrmv_v2(handle, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_N,
                                 CUBLAS_DIAG_NON_UNIT, 2, A, 2, x, 1);
        // x = A*x = [2*1+1*1, 3*1] = [3, 3]
        bool ok = (r == CUBLAS_STATUS_SUCCESS) &&
                  approx_eq(x[0], 3.0f) && approx_eq(x[1], 3.0f);
        if (ok) { std::cout << "PASS [11] Strmv upper\n"; ++pass; }
        else    std::cerr << "FAIL [11] Strmv (x=" << x[0] << "," << x[1] << ")\n";
    }

    // ── 12. Null pointer rejection ─────────────────────────────────────────
    ++total;
    {
        auto r = cublasSger_v2(handle, 2, 2, nullptr, nullptr, 1, nullptr, 1, nullptr, 2);
        if (r == CUBLAS_STATUS_INVALID_VALUE) {
            std::cout << "PASS [12] Null pointer rejected\n"; ++pass;
        } else {
            std::cerr << "FAIL [12] Should reject null pointer\n";
        }
    }

    // ── 13. SGEMV no-transpose (3×3) ──────────────────────────────────────────
    // y = alpha A x + beta y, A column-major: A(i,j) = A[i + j*lda]
    ++total;
    {
        // A = [[1,2,3],[4,5,6],[7,8,9]] (stored column-major, lda=3)
        // x = [1,1,1], alpha=1, beta=0
        // y[0] = 1+2+3=6, y[1]=4+5+6=15, y[2]=7+8+9=24
        float A[9] = {1,4,7, 2,5,8, 3,6,9};
        float x[3] = {1,1,1};
        float y[3] = {0,0,0};
        float alpha = 1.f, beta = 0.f;
        auto r = cublasSgemv_v2(handle, CUBLAS_OP_N, 3, 3, &alpha, A, 3, x, 1, &beta, y, 1);
        bool ok = (r == CUBLAS_STATUS_SUCCESS) &&
                  approx_eq(y[0], 6.f) && approx_eq(y[1], 15.f) && approx_eq(y[2], 24.f);
        if (ok) { std::cout << "PASS [13] Sgemv no-transpose\n"; ++pass; }
        else    std::cerr << "FAIL [13] Sgemv no-trans (y=" << y[0] << "," << y[1] << "," << y[2] << ")\n";
    }

    // ── 14. SGEMV transpose (3×3) ─────────────────────────────────────────────
    // y = alpha A^T x + beta y
    ++total;
    {
        // A = [[1,2,3],[4,5,6],[7,8,9]] (column-major), x=[1,1,1]
        // y[0]=1+4+7=12, y[1]=2+5+8=15, y[2]=3+6+9=18
        float A[9] = {1,4,7, 2,5,8, 3,6,9};
        float x[3] = {1,1,1};
        float y[3] = {0,0,0};
        float alpha = 1.f, beta = 0.f;
        auto r = cublasSgemv_v2(handle, CUBLAS_OP_T, 3, 3, &alpha, A, 3, x, 1, &beta, y, 1);
        bool ok = (r == CUBLAS_STATUS_SUCCESS) &&
                  approx_eq(y[0], 12.f) && approx_eq(y[1], 15.f) && approx_eq(y[2], 18.f);
        if (ok) { std::cout << "PASS [14] Sgemv transpose\n"; ++pass; }
        else    std::cerr << "FAIL [14] Sgemv trans (y=" << y[0] << "," << y[1] << "," << y[2] << ")\n";
    }

    // ── 15. DGEMV no-transpose (3×3) ──────────────────────────────────────────
    // y = alpha A x + beta y (column-major A)
    ++total;
    {
        // A = [[2,0,1],[1,3,0],[0,1,4]], x=[1,2,3], alpha=2, beta=1
        // Ax = [2*1+0*2+1*3, 1*1+3*2+0*3, 0*1+1*2+4*3] = [5, 7, 14]
        // y_init=[1,1,1], y_out = 2*[5,7,14] + 1*[1,1,1] = [11,15,29]
        double A[9] = {2,1,0, 0,3,1, 1,0,4};   // column-major
        double x[3] = {1,2,3};
        double y[3] = {1,1,1};
        double alpha = 2.0, beta = 1.0;
        auto r = cublasDgemv_v2(handle, CUBLAS_OP_N, 3, 3, &alpha, A, 3, x, 1, &beta, y, 1);
        bool ok = (r == CUBLAS_STATUS_SUCCESS) &&
                  approx_eq(y[0], 11.0) && approx_eq(y[1], 15.0) && approx_eq(y[2], 29.0);
        if (ok) { std::cout << "PASS [15] Dgemv no-transpose\n"; ++pass; }
        else    std::cerr << "FAIL [15] Dgemv no-trans (y=" << y[0] << "," << y[1] << "," << y[2] << ")\n";
    }

    // ── 16. DGEMV transpose (3×3) ─────────────────────────────────────────────
    // y = alpha A^T x + beta y (column-major A)
    ++total;
    {
        // A = [[2,0,1],[1,3,0],[0,1,4]], x=[1,2,3], alpha=1, beta=0
        // A^T*x: y[0]=2*1+1*2+0*3=4, y[1]=0*1+3*2+1*3=9, y[2]=1*1+0*2+4*3=13
        double A[9] = {2,1,0, 0,3,1, 1,0,4};   // column-major
        double x[3] = {1,2,3};
        double y[3] = {0,0,0};
        double alpha = 1.0, beta = 0.0;
        auto r = cublasDgemv_v2(handle, CUBLAS_OP_T, 3, 3, &alpha, A, 3, x, 1, &beta, y, 1);
        bool ok = (r == CUBLAS_STATUS_SUCCESS) &&
                  approx_eq(y[0], 4.0) && approx_eq(y[1], 9.0) && approx_eq(y[2], 13.0);
        if (ok) { std::cout << "PASS [16] Dgemv transpose\n"; ++pass; }
        else    std::cerr << "FAIL [16] Dgemv trans (y=" << y[0] << "," << y[1] << "," << y[2] << ")\n";
    }

    // ── 17. CHER upper Hermitian rank-1 (3×3) ─────────────────────────────────
    // Math invariant (col-major, upper): A[i+j*lda] += alpha*x[i]*conj(x[j]) for i<=j
    //   diagonal stays real: Im(A[i,i]) = 0
    // O(n^2) time, O(1) additional space.
    ++total;
    {
        // n=2, x=[1+i, 2+0i], alpha=1 (real)
        // x*x^H = [(1+i)(1-i), (1+i)*2; 2*(1-i), 2*2]
        //        = [2, 2+2i; 2-2i, 4]
        // upper stores (i<=j): A[0,0]+=2 (diag, im=0), A[0,1]+=2+2i, A[1,1]+=4 (diag, im=0)
        // A starts at zero. col-major lda=2:
        //   A[0+0*2]=A[0]: (0,0)   A[0+1*2]=A[2]: (0,1)
        //   A[1+0*2]=A[1]: (1,0)   A[1+1*2]=A[3]: (1,1)
        cuComplex A[4] = {{0,0},{0,0},{0,0},{0,0}};
        cuComplex x[2] = {{1.f,1.f},{2.f,0.f}};
        float alpha = 1.f;
        auto r = cublasCher_v2(handle, CUBLAS_FILL_MODE_UPPER, 2, &alpha, x, 1, A, 2);
        // A[0]=(0,0): real(x[0]*conj(x[0]))=|x[0]|^2=2, im forced 0
        // A[2]=(0,1): x[0]*conj(x[1])=(1+i)*(2-0i)=(2+2i)
        // A[3]=(1,1): |x[1]|^2=4, im forced 0
        bool ok = (r == CUBLAS_STATUS_SUCCESS) &&
                  approx_eq(A[0].x, 2.f) && approx_eq(A[0].y, 0.f) &&  // A[0,0] real
                  approx_eq(A[2].x, 2.f) && approx_eq(A[2].y, 2.f) &&  // A[0,1]=2+2i
                  approx_eq(A[3].x, 4.f) && approx_eq(A[3].y, 0.f);    // A[1,1] real
        if (ok) { std::cout << "PASS [17] Cher upper rank-1\n"; ++pass; }
        else    std::cerr << "FAIL [17] Cher (A[0,0]=" << A[0].x << "+" << A[0].y << "i"
                          << " A[0,1]=" << A[2].x << "+" << A[2].y << "i"
                          << " A[1,1]=" << A[3].x << "+" << A[3].y << "i)\n";
    }

    // ── 18. ZHER lower Hermitian rank-1 (2×2) ─────────────────────────────────
    // Math invariant (col-major, lower): A[i+j*lda] += alpha*x[i]*conj(x[j]) for i>=j
    //   diagonal stays real: Im(A[i,i]) = 0
    // O(n^2) time, O(1) additional space.
    ++total;
    {
        // n=2, x=[3+0i, 0+1i], alpha=2 (real)
        // x*x^H = [(3)(3), (3)(-i); (i)(3), (i)(-i)] = [9, -3i; 3i, 1]
        // alpha*x*x^H: [18, -6i; 6i, 2]
        // lower stores (i>=j):
        //   A[0,0] (i=0,j=0): += 18, im=0 -> stored at A[0+0*2]=A[0]
        //   A[1,0] (i=1,j=0): += 6i  -> stored at A[1+0*2]=A[1]
        //   A[1,1] (i=1,j=1): += 2, im=0 -> stored at A[1+1*2]=A[3]
        cuDoubleComplex A[4] = {{0,0},{0,0},{0,0},{0,0}};
        cuDoubleComplex x[2] = {{3.0,0.0},{0.0,1.0}};
        double alpha = 2.0;
        auto r = cublasZher_v2(handle, CUBLAS_FILL_MODE_LOWER, 2, &alpha, x, 1, A, 2);
        bool ok = (r == CUBLAS_STATUS_SUCCESS) &&
                  approx_eq(A[0].x, 18.0) && approx_eq(A[0].y, 0.0) &&  // A[0,0] real
                  approx_eq(A[1].x, 0.0)  && approx_eq(A[1].y, 6.0)  && // A[1,0]=6i
                  approx_eq(A[3].x, 2.0)  && approx_eq(A[3].y, 0.0);    // A[1,1] real
        if (ok) { std::cout << "PASS [18] Zher lower rank-1\n"; ++pass; }
        else    std::cerr << "FAIL [18] Zher (A[0,0]=" << A[0].x << "+" << A[0].y << "i"
                          << " A[1,0]=" << A[1].x << "+" << A[1].y << "i"
                          << " A[1,1]=" << A[3].x << "+" << A[3].y << "i)\n";
    }

    // ── 19. STPMV upper non-unit — compare packed with reference dense trmv ──
    // Math: packed upper AP[j*(j+1)/2+i] = A[i,j] for i<=j; y = A*x, O(n^2).
    // 4×4 upper triangular: A = [[2,3,1,4],[0,5,2,1],[0,0,3,2],[0,0,0,4]]
    // packed column-major: AP[0]=2, AP[1]=3,AP[2]=5, AP[3]=1,AP[4]=2,AP[5]=3,
    //                       AP[6]=4,AP[7]=1,AP[8]=2,AP[9]=4
    // x=[1,2,3,4], expected y=A*x: row0=2*1+3*2+1*3+4*4=2+6+3+16=27
    //                               row1=5*2+2*3+1*4=10+6+4=20
    //                               row2=3*3+2*4=9+8=17
    //                               row3=4*4=16
    ++total;
    {
        const int n = 4;
        // Upper packed (column-major): AP[j*(j+1)/2 + i] = A[i,j] for i<=j
        // col0: A[0,0]=2             → AP[0]=2
        // col1: A[0,1]=3,A[1,1]=5   → AP[1]=3, AP[2]=5
        // col2: A[0,2]=1,A[1,2]=2,A[2,2]=3 → AP[3]=1,AP[4]=2,AP[5]=3
        // col3: A[0,3]=4,A[1,3]=1,A[2,3]=2,A[3,3]=4 → AP[6]=4,AP[7]=1,AP[8]=2,AP[9]=4
        float AP[10] = {2,3,5,1,2,3,4,1,2,4};
        float x[4] = {1,2,3,4};
        auto r = cublasStpmv_v2(handle, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_N,
                                 CUBLAS_DIAG_NON_UNIT, n, AP, x, 1);
        bool ok = (r == CUBLAS_STATUS_SUCCESS) &&
                  approx_eq(x[0], 27.f) && approx_eq(x[1], 20.f) &&
                  approx_eq(x[2], 17.f) && approx_eq(x[3], 16.f);
        if (ok) { std::cout << "PASS [19] Stpmv upper non-unit\n"; ++pass; }
        else    std::cerr << "FAIL [19] Stpmv x=["<<x[0]<<","<<x[1]<<","<<x[2]<<","<<x[3]<<"]\n";
    }

    // ── 20. STPSV upper non-unit — solve A*x=b, verify A*(A\b)=b ─────────────
    // Math: TPSV solves op(A)*x=b in-place via backward substitution. O(n^2).
    // Use same A as test 19; b=[27,20,17,16]; expect x=[1,2,3,4] after solve.
    ++total;
    {
        const int n = 4;
        float AP[10] = {2,3,5,1,2,3,4,1,2,4};
        float x[4] = {27,20,17,16};  // rhs = A*[1,2,3,4]
        auto r = cublasStpsv_v2(handle, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_N,
                                 CUBLAS_DIAG_NON_UNIT, n, AP, x, 1);
        bool ok = (r == CUBLAS_STATUS_SUCCESS) &&
                  approx_eq(x[0], 1.f) && approx_eq(x[1], 2.f) &&
                  approx_eq(x[2], 3.f) && approx_eq(x[3], 4.f);
        if (ok) { std::cout << "PASS [20] Stpsv upper non-unit (recovers x=[1,2,3,4])\n"; ++pass; }
        else    std::cerr << "FAIL [20] Stpsv x=["<<x[0]<<","<<x[1]<<","<<x[2]<<","<<x[3]<<"]\n";
    }

    // ── 21. DTPMV upper unit diagonal ─────────────────────────────────────────
    // Unit diagonal: diagonal entries treated as 1 regardless of AP values.
    // A = [[1,3,1],[0,1,2],[0,0,1]] (unit upper), x=[1,2,3]
    // y = A*x: row0=1+3*2+1*3=10, row1=2+2*3=8, row2=3
    ++total;
    {
        const int n = 3;
        // AP (unit upper — diagonal is ignored):
        // col0: AP[0]=ignored(diag)
        // col1: AP[1]=3, AP[2]=ignored(diag)
        // col2: AP[3]=1, AP[4]=2, AP[5]=ignored(diag)
        double AP[6] = {99,3,99,1,2,99};  // diagonal entries irrelevant for UNIT
        double x[3] = {1,2,3};
        auto r = cublasDtpmv_v2(handle, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_N,
                                 CUBLAS_DIAG_UNIT, n, AP, x, 1);
        bool ok = (r == CUBLAS_STATUS_SUCCESS) &&
                  approx_eq(x[0], 10.0) && approx_eq(x[1], 8.0) && approx_eq(x[2], 3.0);
        if (ok) { std::cout << "PASS [21] Dtpmv upper unit diagonal\n"; ++pass; }
        else    std::cerr << "FAIL [21] Dtpmv x=["<<x[0]<<","<<x[1]<<","<<x[2]<<"]\n";
    }

    // ── 22. DTPSV lower non-unit — verify round-trip ──────────────────────────
    // Lower packed: AP[j*(2n-j-1)/2 + i] = A[i,j] for i>=j
    // 3×3 lower: A=[[2,0,0],[3,4,0],[1,2,5]], x=[2,11,21]
    // After TPSV: x should recover [1,2,3].
    // Verify: A*[1,2,3]: row0=2*1=2, row1=3*1+4*2=11, row2=1*1+2*2+5*3=20
    // Correction: row2=1+4+15=20 not 21; use b=A*[1,2,3]=[2,11,20]
    ++total;
    {
        const int n = 3;
        // Lower packed col-major: AP[j*(2n-j-1)/2 + i]
        // col0 (j=0): AP[0]=A[0,0]=2, AP[1]=A[1,0]=3, AP[2]=A[2,0]=1
        // col1 (j=1): AP[3]=A[1,1]=4, AP[4]=A[2,1]=2
        // col2 (j=2): AP[5]=A[2,2]=5
        double AP[6] = {2,3,1,4,2,5};
        double x[3] = {2,11,20};  // rhs = A*[1,2,3]
        auto r = cublasDtpsv_v2(handle, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N,
                                 CUBLAS_DIAG_NON_UNIT, n, AP, x, 1);
        bool ok = (r == CUBLAS_STATUS_SUCCESS) &&
                  approx_eq(x[0], 1.0) && approx_eq(x[1], 2.0) && approx_eq(x[2], 3.0);
        if (ok) { std::cout << "PASS [22] Dtpsv lower non-unit (recovers x=[1,2,3])\n"; ++pass; }
        else    std::cerr << "FAIL [22] Dtpsv x=["<<x[0]<<","<<x[1]<<","<<x[2]<<"]\n";
    }

    cublasDestroy_v2(handle);

    std::cout << "\n" << pass << "/" << total << " tests passed.\n";
    return (pass == total) ? 0 : 1;
}
