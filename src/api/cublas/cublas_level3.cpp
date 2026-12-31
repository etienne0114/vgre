// cuBLAS level3 API functions

#include "vgre/core/device_residency.h"
#include "cublas_internal.h"

#include "vgre/common/openmp_helper.h"
#include "vgre/runtime/vector_engine.h"

// SIMD is RUNTIME-DISPATCHED: the AVX2 GEMM kernels are compiled unconditionally
// (target attribute) and selected at runtime via CPUID.
#include "vgre/common/simd_dispatch.h"

#include "vgre/common/os_backend.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <mutex>

// ── AVX2 SGEMM kernel (NN layout: C += alpha * A * B) ────────────────────────
// Processes 8 output columns at a time using 256-bit FMA.
#if defined(VGRE_SIMD_X86)
VGRE_TARGET_AVX2 static void sgemm_nn_avx2(int M, int N, int K,
                           float alpha, const float* __restrict A, int lda,
                                        const float* __restrict B, int ldb,
                           float beta,        float* __restrict C, int ldc)
{
    const __m256 valpha = _mm256_set1_ps(alpha);
    const __m256 vbeta  = _mm256_set1_ps(beta);
    const bool   betaZ  = (beta == 0.0f);

    #ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (M * N * K > 4096)
    #endif
    for (int m = 0; m < M; ++m) {
        const float* Am = A + m * lda;
        float*       Cm = C + m * ldc;
        int n = 0;
        for (; n + 7 < N; n += 8) {
            // Accumulate the raw dot products A*B, then form the GEMM result
            // alpha*(A*B) + beta*C_old. Folding beta*C_old into the accumulator
            // BEFORE the final *alpha would multiply the C_old term by alpha too
            // (yielding alpha*A*B + alpha*beta*C_old), which is wrong whenever
            // alpha != 1 and beta != 0 — matching the scalar tail below.
            __m256 vc = _mm256_setzero_ps();
            for (int k = 0; k < K; ++k) {
                __m256 va = _mm256_set1_ps(Am[k]);
                __m256 vb = _mm256_loadu_ps(B + k * ldb + n);
                vc = _mm256_fmadd_ps(va, vb, vc);
            }
            __m256 res = _mm256_mul_ps(vc, valpha);            // alpha*(A*B)
            if (!betaZ)                                        // + beta*C_old
                res = _mm256_fmadd_ps(vbeta, _mm256_loadu_ps(Cm + n), res);
            _mm256_storeu_ps(Cm + n, res);
        }
        for (; n < N; ++n) {
            float acc = 0.f;
            for (int k = 0; k < K; ++k) acc += Am[k] * B[k * ldb + n];
            Cm[n] = alpha * acc + (betaZ ? 0.f : beta * Cm[n]);
        }
    }
}
#endif // VGRE_SIMD_X86

// ── Strassen matrix multiply (QUEUE-37) ───────────────────────────────────────
// C = alpha * A * B + beta * C for square n×n matrices stored row-major contiguously.
// Complexity: O(n^log2(7)) ≈ O(n^2.807) multiplications vs O(n^3) for standard GEMM.
// Recursion terminates at n ≤ STRASSEN_THRESHOLD; submatrices are extracted into
// contiguous half-size buffers to avoid stride complications inside the recursion.
// Math: 7 products replace 8 via M1=(A11+A22)(B11+B22), M2=(A21+A22)B11,
//   M3=A11(B12-B22), M4=A22(B21-B11), M5=(A11+A12)B22,
//   M6=(A21-A11)(B11+B12), M7=(A12-A22)(B21+B22).
// Then C11=M1+M4-M5+M7, C12=M3+M5, C21=M2+M4, C22=M1-M2+M3+M6.

// Cache-aware Strassen threshold: optimal crossover is when three n×n sub-
// matrices of T no longer fit in L2 cache, i.e. 3*(n/2)² * sizeof(T) ≈ L2.
// Solved: n ≈ sqrt(L2 / (3 * sizeof(T))) × ½, rounded down to power of 2.
// Below this threshold Strassen's extra 14 sub-matrix allocations cost more
// than the O(n^2.807) vs O(n^3) computation savings.
// sysconf(_SC_LEVEL2_CACHE_SIZE) returns 0 on some OSes; fall back to 4 MiB.
static int strassenThreshold() {
    static int kThresh = [] {
        long l2 = static_cast<long>(vgre::os::get_l2_cache_size());
        // float threshold: sqrt(L2 / 12) (3 sub-matrices, sizeof(float)=4)
        int n = static_cast<int>(std::sqrt(static_cast<double>(l2) / 12.0));
        // Round down to the nearest power of 2 ≥ 64
        n = std::max(n, 64);
        int p = 64;
        while (p * 2 <= n) p <<= 1;
        return p;
    }();
    return kThresh;
}
static const int STRASSEN_THRESHOLD = strassenThreshold();

template<typename T>
static void strassen_mul(int n, T alpha, const T* A, const T* B, T beta, T* C) {
    if (n <= STRASSEN_THRESHOLD) {
        // Base case: ikj-order cache-friendly GEMM on contiguous n×n matrices
        if (beta == T(0))
            for (int i = 0; i < n*n; ++i) C[i] = T(0);
        else if (beta != T(1))
            for (int i = 0; i < n*n; ++i) C[i] *= beta;
        for (int i = 0; i < n; ++i)
        for (int k = 0; k < n; ++k) {
            T aik = alpha * A[i*n+k];
            for (int j = 0; j < n; ++j)
                C[i*n+j] += aik * B[k*n+j];
        }
        return;
    }

    int h = n >> 1;
    size_t hsz = static_cast<size_t>(h) * h;

    // Extract submatrices into contiguous half-size buffers
    std::vector<T> A11(hsz), A12(hsz), A21(hsz), A22(hsz);
    std::vector<T> B11(hsz), B12(hsz), B21(hsz), B22(hsz);
    for (int i = 0; i < h; ++i)
    for (int j = 0; j < h; ++j) {
        size_t ij = static_cast<size_t>(i)*h + j;
        A11[ij]=A[i*n+j];      A12[ij]=A[i*n+h+j];
        A21[ij]=A[(h+i)*n+j];  A22[ij]=A[(h+i)*n+h+j];
        B11[ij]=B[i*n+j];      B12[ij]=B[i*n+h+j];
        B21[ij]=B[(h+i)*n+j];  B22[ij]=B[(h+i)*n+h+j];
    }

    std::vector<T> sa(hsz), sb(hsz);
    std::vector<T> P1(hsz),P2(hsz),P3(hsz),P4(hsz),P5(hsz),P6(hsz),P7(hsz);

    // M1 = (A11+A22) * (B11+B22)
    for (size_t i=0;i<hsz;++i){sa[i]=A11[i]+A22[i]; sb[i]=B11[i]+B22[i];}
    strassen_mul(h, T(1), sa.data(), sb.data(), T(0), P1.data());
    // M2 = (A21+A22) * B11
    for (size_t i=0;i<hsz;++i) sa[i]=A21[i]+A22[i];
    strassen_mul(h, T(1), sa.data(), B11.data(), T(0), P2.data());
    // M3 = A11 * (B12-B22)
    for (size_t i=0;i<hsz;++i) sb[i]=B12[i]-B22[i];
    strassen_mul(h, T(1), A11.data(), sb.data(), T(0), P3.data());
    // M4 = A22 * (B21-B11)
    for (size_t i=0;i<hsz;++i) sb[i]=B21[i]-B11[i];
    strassen_mul(h, T(1), A22.data(), sb.data(), T(0), P4.data());
    // M5 = (A11+A12) * B22
    for (size_t i=0;i<hsz;++i) sa[i]=A11[i]+A12[i];
    strassen_mul(h, T(1), sa.data(), B22.data(), T(0), P5.data());
    // M6 = (A21-A11) * (B11+B12)
    for (size_t i=0;i<hsz;++i){sa[i]=A21[i]-A11[i]; sb[i]=B11[i]+B12[i];}
    strassen_mul(h, T(1), sa.data(), sb.data(), T(0), P6.data());
    // M7 = (A12-A22) * (B21+B22)
    for (size_t i=0;i<hsz;++i){sa[i]=A12[i]-A22[i]; sb[i]=B21[i]+B22[i];}
    strassen_mul(h, T(1), sa.data(), sb.data(), T(0), P7.data());

    // Assemble: C_ij = alpha * (Strassen combination) + beta * C_ij_old
    for (int i = 0; i < h; ++i)
    for (int j = 0; j < h; ++j) {
        size_t ij = static_cast<size_t>(i)*h + j;
        C[i*n + j]       = alpha*(P1[ij]+P4[ij]-P5[ij]+P7[ij]) + beta*C[i*n + j];
        C[i*n + h+j]     = alpha*(P3[ij]+P5[ij])                + beta*C[i*n + h+j];
        C[(h+i)*n + j]   = alpha*(P2[ij]+P4[ij])                + beta*C[(h+i)*n + j];
        C[(h+i)*n + h+j] = alpha*(P1[ij]-P2[ij]+P3[ij]+P6[ij]) + beta*C[(h+i)*n + h+j];
    }
}

// ── Cache-blocked reference GEMM (external linkage) ──────────────────────────
void refSgemm(bool tA, bool tB,
    int M, int N, int K,
    float alpha, const float* A, int lda,
                 const float* B, int ldb,
    float beta,        float* C, int ldc)
{
    // Strassen fast path: square power-of-2, no-transpose, contiguous storage
    if (!tA && !tB && M == N && N == K && (M & (M-1)) == 0
            && M >= 2*STRASSEN_THRESHOLD && lda == K && ldb == N && ldc == M) {
        strassen_mul<float>(M, alpha, A, B, beta, C);
        return;
    }
    // AVX2 fast path: non-transposed row-major NN form (runtime-selected)
#if defined(VGRE_SIMD_X86)
    if (!tA && !tB && vgre::simd::have_avx2()) {
        sgemm_nn_avx2(M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
        return;
    }
#endif

    constexpr int kTile = 64;
    if (M * N * K < 4096) {
        for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; ++n) {
            float acc = 0.f;
            for (int k = 0; k < K; ++k) {
                float a = tA ? A[k*lda+m] : A[m*lda+k];
                float b = tB ? B[n*ldb+k] : B[k*ldb+n];
                acc += a * b;
            }
            C[m*ldc+n] = alpha*acc + beta*C[m*ldc+n];
        }
        return;
    }
    if (beta != 1.0f) {
        #ifdef _OPENMP
        #pragma omp parallel for if (M * N > 1024)
        #endif
        for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; ++n)
            C[m*ldc+n] = (beta == 0.0f) ? 0.0f : beta * C[m*ldc+n];
    }
    #ifdef _OPENMP
    #pragma omp parallel for OMP_COLLAPSE(2) schedule(static) if (M * N * K > 4096)
    #endif
    for (int m0 = 0; m0 < M; m0 += kTile)
    for (int n0 = 0; n0 < N; n0 += kTile)
    for (int k0 = 0; k0 < K; k0 += kTile) {
        int mEnd = std::min(m0 + kTile, M);
        int nEnd = std::min(n0 + kTile, N);
        int kEnd = std::min(k0 + kTile, K);
        for (int m = m0; m < mEnd; ++m)
        for (int n = n0; n < nEnd; ++n) {
            float acc = 0.f;
            for (int k = k0; k < kEnd; ++k) {
                float a = tA ? A[k*lda+m] : A[m*lda+k];
                float b = tB ? B[n*ldb+k] : B[k*ldb+n];
                acc += a * b;
            }
            C[m*ldc+n] += alpha * acc;
        }
    }
}

// ── AVX2 DGEMM kernel (NN layout: C += alpha * A * B) ────────────────────────
// Processes 4 output columns per iteration using 256-bit FMA on doubles.
#if defined(VGRE_SIMD_X86)
VGRE_TARGET_AVX2 static void dgemm_nn_avx2(int M, int N, int K,
                           double alpha, const double* __restrict A, int lda,
                                         const double* __restrict B, int ldb,
                           double beta,        double* __restrict C, int ldc)
{
    const __m256d valpha = _mm256_set1_pd(alpha);
    const __m256d vbeta  = _mm256_set1_pd(beta);
    const bool    betaZ  = (beta == 0.0);

    #ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (M * N * K > 4096)
    #endif
    for (int m = 0; m < M; ++m) {
        const double* Am = A + m * lda;
        double*       Cm = C + m * ldc;
        int n = 0;
        for (; n + 3 < N; n += 4) {
            // See the SGEMM note: accumulate A*B, then alpha*(A*B) + beta*C_old,
            // so the C_old term is NOT scaled by alpha.
            __m256d vc = _mm256_setzero_pd();
            for (int k = 0; k < K; ++k) {
                __m256d va = _mm256_set1_pd(Am[k]);
                __m256d vb = _mm256_loadu_pd(B + k * ldb + n);
                vc = _mm256_fmadd_pd(va, vb, vc);
            }
            __m256d res = _mm256_mul_pd(vc, valpha);           // alpha*(A*B)
            if (!betaZ)                                        // + beta*C_old
                res = _mm256_fmadd_pd(vbeta, _mm256_loadu_pd(Cm + n), res);
            _mm256_storeu_pd(Cm + n, res);
        }
        for (; n < N; ++n) {
            double acc = 0.0;
            for (int k = 0; k < K; ++k) acc += Am[k] * B[k * ldb + n];
            Cm[n] = alpha * acc + (betaZ ? 0.0 : beta * Cm[n]);
        }
    }
}
#endif // VGRE_SIMD_X86

void refDgemm(bool tA, bool tB,
    int M, int N, int K,
    double alpha, const double* A, int lda,
                  const double* B, int ldb,
    double beta,        double* C, int ldc)
{
    // Strassen fast path: square power-of-2, no-transpose, contiguous storage
    if (!tA && !tB && M == N && N == K && (M & (M-1)) == 0
            && M >= 2*STRASSEN_THRESHOLD && lda == K && ldb == N && ldc == M) {
        strassen_mul<double>(M, alpha, A, B, beta, C);
        return;
    }
    // AVX2 fast path for non-transposed row-major NN form (runtime-selected)
#if defined(VGRE_SIMD_X86)
    if (!tA && !tB && vgre::simd::have_avx2()) {
        dgemm_nn_avx2(M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
        return;
    }
#endif

    constexpr int kTile = 64;
    if (M * N * K < 4096) {
        for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; ++n) {
            double acc = 0.0;
            for (int k = 0; k < K; ++k) {
                double a = tA ? A[k*lda+m] : A[m*lda+k];
                double b = tB ? B[n*ldb+k] : B[k*ldb+n];
                acc += a * b;
            }
            C[m*ldc+n] = alpha*acc + beta*C[m*ldc+n];
        }
        return;
    }
    if (beta != 1.0) {
        #ifdef _OPENMP
        #pragma omp parallel for if (M * N > 1024)
        #endif
        for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; ++n)
            C[m*ldc+n] = (beta == 0.0) ? 0.0 : beta * C[m*ldc+n];
    }
    #ifdef _OPENMP
    #pragma omp parallel for OMP_COLLAPSE(2) schedule(static) if (M * N * K > 4096)
    #endif
    for (int m0 = 0; m0 < M; m0 += kTile)
    for (int n0 = 0; n0 < N; n0 += kTile)
    for (int k0 = 0; k0 < K; k0 += kTile) {
        int mEnd = std::min(m0 + kTile, M);
        int nEnd = std::min(n0 + kTile, N);
        int kEnd = std::min(k0 + kTile, K);
        for (int m = m0; m < mEnd; ++m)
        for (int n = n0; n < nEnd; ++n) {
            double acc = 0.0;
            for (int k = k0; k < kEnd; ++k) {
                double a = tA ? A[k*lda+m] : A[m*lda+k];
                double b = tB ? B[n*ldb+k] : B[k*ldb+n];
                acc += a * b;
            }
            C[m*ldc+n] += alpha * acc;
        }
    }
}

// C (m x n, column-major) = alpha op(A) op(B) + beta C on the blocked kernels above, which
// compute row-major C' = op'(A') op'(B'): column-major C is row-major C^T = op(B)^T op(A)^T,
// so the row-major call takes B first. beta == 0 does not read C (cuBLAS: C need not be a
// valid input); alpha == 0 or k == 0 does not read A and B.
template <typename T, typename Kernel>
static cublasStatus_t gemmColumnMajor(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
                                      int m, int n, int k, const T* alpha, const T* A, int lda, const T* B, int ldb,
                                      const T* beta, T* C, int ldc, const char* name, Kernel kernel) {
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    auto okOp = [](int t) { return t == CUBLAS_OP_N || t == CUBLAS_OP_T || t == CUBLAS_OP_C; };
    if (!okOp(transa) || !okOp(transb) || m < 0 || n < 0 || k < 0) return CUBLAS_STATUS_INVALID_VALUE;
    if (lda < std::max(1, transa == CUBLAS_OP_N ? m : k) || ldb < std::max(1, transb == CUBLAS_OP_N ? k : n) ||
        ldc < std::max(1, m))
        return CUBLAS_STATUS_INVALID_VALUE;
    if (m == 0 || n == 0) return CUBLAS_STATUS_SUCCESS;
    if (!alpha || !beta) return CUBLAS_STATUS_INVALID_VALUE;
    const T al = *alpha, be = *beta;
    const bool product = al != T(0) && k > 0;
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < m; ++i) {
            T& c = C[i + static_cast<int64_t>(j) * ldc];
            if (be == T(0)) c = T(0);
            else if (!product && be != T(1)) c *= be;
        }
    if (!product) return CUBLAS_STATUS_SUCCESS;
    uint64_t flops = 2ULL * static_cast<uint64_t>(m) * n * k;
    size_t bytes = sizeof(T) * (static_cast<size_t>(m) * k + static_cast<size_t>(k) * n + static_cast<size_t>(m) * n);
    VgreBlasTimed _t(name, flops, bytes);
    kernel(transb != CUBLAS_OP_N, transa != CUBLAS_OP_N, n, m, k, al, B, ldb, A, lda, be == T(0) ? T(1) : be, C, ldc);
    return CUBLAS_STATUS_SUCCESS;
}

void vgreCublasLog(const char* function);

extern "C" {

cublasStatus_t cublasSgemm_v2(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
                              int m, int n, int k, const float* alpha, const float* A, int lda,
                              const float* B, int ldb, const float* beta, float* C, int ldc) {
  VGRE_BLAS_CALL(cublasSgemm_v2, handle, transa, transb, m, n, k, vgre::api::number(alpha), A, lda, B, ldb,
      vgre::api::number(beta), C, ldc);
  VGRE_HOST_ARGS(alpha, A, B, beta, C);
    vgreCublasLog("cublasSgemm_v2");
    return gemmColumnMajor<float>(handle, transa, transb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc,
                                  "cublas::sgemm", refSgemm);
}

cublasStatus_t cublasDgemm_v2(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
                              int m, int n, int k, const double* alpha, const double* A, int lda,
                              const double* B, int ldb, const double* beta, double* C, int ldc) {
  VGRE_BLAS_CALL(cublasDgemm_v2, handle, transa, transb, m, n, k, vgre::api::number(alpha), A, lda, B, ldb,
      vgre::api::number(beta), C, ldc);
  VGRE_HOST_ARGS(alpha, A, B, beta, C);
    vgreCublasLog("cublasDgemm_v2");
    return gemmColumnMajor<double>(handle, transa, transb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc,
                                   "cublas::dgemm", refDgemm);
}

// ── Logging (cublasLoggerConfigure / cublasSetLoggerCallback) ────────────────
// When logging is on, every cuBLAS call reports its name (cublas_api.cpp calls
// vgreCublasLog) to the callback, stdout, stderr and / or the log file configured.
typedef void (*cublasLogCallback)(const char* msg);

static std::mutex g_logMutex;
static std::atomic<bool> g_logOn{false};
static bool g_logStdout = false, g_logStderr = false;
static std::FILE* g_logFile = nullptr;
static std::atomic<cublasLogCallback> g_cublasLogCallback{nullptr};

cublasStatus_t cublasLoggerConfigure(int logIsOn, int logToStdOut, int logToStdErr, const char* logFileName) {
  VGRE_HOST_ARGS(logFileName);
    std::lock_guard<std::mutex> lk(g_logMutex);
    if (g_logFile) { std::fclose(g_logFile); g_logFile = nullptr; }
    g_logStdout = logToStdOut != 0;
    g_logStderr = logToStdErr != 0;
    if (logIsOn && logFileName && *logFileName) {
        g_logFile = std::fopen(logFileName, "a");
        if (!g_logFile) { g_logOn = false; return CUBLAS_STATUS_INVALID_VALUE; }
    }
    g_logOn = logIsOn != 0;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasSetLoggerCallback(cublasLogCallback userCallback) {
  VGRE_HOST_ACCESS();
    g_cublasLogCallback = userCallback;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasGetLoggerCallback(cublasLogCallback* userCallback) {
  VGRE_HOST_ACCESS();
    if (!userCallback) return CUBLAS_STATUS_INVALID_VALUE;
    *userCallback = g_cublasLogCallback.load();
    return CUBLAS_STATUS_SUCCESS;
}

}  // extern "C"

// One log line per call while logging is on (a callback set counts as on).
void vgreCublasLog(const char* function) {
    const cublasLogCallback cb = g_cublasLogCallback.load(std::memory_order_relaxed);
    if (!g_logOn.load(std::memory_order_relaxed) && !cb) return;
    char line[256];
    std::snprintf(line, sizeof line, "I! cuBLAS (v13.0) function %s() called\n", function);
    if (cb) cb(line);   // outside the lock: the callback may call cuBLAS
    std::lock_guard<std::mutex> lk(g_logMutex);
    if (!g_logOn) return;
    if (g_logStdout) std::fputs(line, stdout);
    if (g_logStderr) std::fputs(line, stderr);
    if (g_logFile) { std::fputs(line, g_logFile); std::fflush(g_logFile); }
}
