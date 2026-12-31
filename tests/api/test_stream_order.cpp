// Where a call stands on its stream: the copies and fills that return when they are done, frees,
// and the CUDA libraries (cuBLAS, cuBLASLt, cuDNN, cuFFT, cuRAND, cuSOLVER, cuSPARSE, NCCL).
// A call follows the work queued on its stream; while the stream captures, it becomes a node
// that works on what the call was given then, whatever the program changes or destroys later.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <thread>
#include <vector>

#include "nccl.h"
#include "vgre/api/cublas_shim.h"
#include "vgre/api/cublaslt_shim.h"
#include "vgre/api/cudnn_shim.h"
#include "vgre/api/cufft_shim.h"
#include "vgre/api/curand_shim.h"
#include "vgre/api/cusolver_shim.h"
#include "vgre/api/cusparse_shim.h"

extern "C" {
typedef struct CUgraph_st *Graph;
typedef struct CUgraphExec_st *Exec;
int cudaMalloc(void **, size_t);
int cudaFree(void *);
int cudaMallocHost(void **, size_t);
int cudaMemcpy(void *, const void *, size_t, int);
int cudaMemcpyAsync(void *, const void *, size_t, int, cudaStream_t);
int cudaMemcpy2D(void *, size_t, const void *, size_t, size_t, size_t, int);
int cudaMemcpy2DAsync(void *, size_t, const void *, size_t, size_t, size_t, int, cudaStream_t);
int cudaMemset(void *, int, size_t);
int cudaMemsetAsync(void *, int, size_t, cudaStream_t);
int cudaDeviceSynchronize();
int cudaStreamCreate(cudaStream_t *);
int cudaStreamCreateWithFlags(cudaStream_t *, unsigned);
int cudaStreamSynchronize(cudaStream_t);
int cudaStreamQuery(cudaStream_t);
int cudaLaunchHostFunc(cudaStream_t, void (*)(void *), void *);
int cudaStreamBeginCapture(cudaStream_t, int);
int cudaStreamEndCapture(cudaStream_t, Graph *);
int cudaGraphGetNodes(Graph, void *, size_t *);
int cudaGraphInstantiateWithFlags(Exec *, Graph, unsigned long long);
int cudaGraphLaunch(Exec, cudaStream_t);
int cudaGraphExecDestroy(Exec);
int cudaGraphDestroy(Graph);
}

namespace {
int failures = 0;
void check(bool ok, const char *name, const char *what) {
  if (ok) return;
  std::printf("FAIL %s: %s\n", name, what);
  ++failures;
}

constexpr int N = 8, kIn = 1, kOut = 2, kDev = 3;
const float kA[N] = {1, 2, 3, 4, 5, 6, 7, 8}, kB[N] = {4, 2, 2, 5, -1, -2, 0.5f, 3};
float *a, *b, *y;                                            // device memory
float *hostA, *hostB;                                        // page-locked: the inputs on their way
cudaStream_t s;

void nap(void *) { std::this_thread::sleep_for(std::chrono::milliseconds(60)); }
void clear() {
  cudaMemset(a, 0, sizeof kA);
  cudaMemset(b, 0, sizeof kB);
  cudaMemset(y, 0, 64 * sizeof(float));
}
std::vector<float> read(const float *p, int n = N) {
  std::vector<float> v(n);
  cudaMemcpy(v.data(), p, n * sizeof(float), kOut);
  return v;
}
bool near(const std::vector<float> &v, const std::vector<float> &want) {
  for (size_t i = 0; i < want.size(); ++i)
    if (!(std::fabs(v[i] - want[i]) < 1e-4f)) return false;
  return true;
}

// `call` reads a and b and writes y (or b); `after` changes what the program passed to it.
void library(const char *name, const std::function<int()> &call, const std::function<void()> &after,
             const std::function<bool()> &right) {
  // after the inputs, which are still on their way
  clear();
  cudaLaunchHostFunc(s, nap, nullptr);
  cudaMemcpyAsync(a, hostA, sizeof kA, kIn, s);
  cudaMemcpyAsync(b, hostB, sizeof kB, kIn, s);
  check(call() == 0, name, "the call");
  cudaStreamSynchronize(s);
  check(right(), name, "ran before the work queued on its stream");
  after();

  // as a node
  clear();
  Graph graph = nullptr;
  Exec exec = nullptr;
  size_t nodes = 0;
  check(cudaStreamBeginCapture(s, 0) == 0, name, "begin");
  check(call() == 0, name, "the call in a capture");
  check(cudaStreamEndCapture(s, &graph) == 0, name, "end");
  after();
  check(!right(), name, "ran while the stream was captured");
  check(cudaGraphGetNodes(graph, nullptr, &nodes) == 0 && nodes == 1, name, "one node");
  check(cudaGraphInstantiateWithFlags(&exec, graph, 0) == 0, name, "instantiate");
  for (int round = 0; round < 2; ++round) {
    clear();
    cudaMemcpy(a, kA, sizeof kA, kIn);
    cudaMemcpy(b, kB, sizeof kB, kIn);
    check(cudaGraphLaunch(exec, s) == 0, name, "launch");
    cudaStreamSynchronize(s);
    check(right(), name, "the graph's result");
  }
  cudaGraphExecDestroy(exec);
  cudaGraphDestroy(graph);
}

// A call that answers in the program's memory, or cannot be recorded, spoils the capture.
void refused(const char *name, const std::function<int()> &call) {
  Graph graph = nullptr;
  check(cudaStreamBeginCapture(s, 0) == 0, name, "begin");
  check(call() != 0, name, "accepted in a capture");
  check(cudaStreamEndCapture(s, &graph) != 0 && !graph, name, "the capture stays valid");
  check(call() == 0, name, "after the capture");
}

void memory() {
  auto start = [](cudaStream_t on) {   // 5 arrives in a[0] later
    cudaMemset(a, 0, sizeof kA);
    cudaLaunchHostFunc(on, nap, nullptr);
    cudaMemcpyAsync(a, hostA + 4, 4, kIn, on);
  };
  cudaStream_t independent;
  cudaStreamCreateWithFlags(&independent, 1);
  float v = -1;
  clear();
  start(s);
  check(cudaStreamQuery(nullptr) == 600, "null stream", "is not ready while another stream works");
  cudaMemcpy(&v, a, 4, kOut);
  check(v == 5, "cudaMemcpy", "waits for the other streams");
  start(nullptr);
  cudaMemcpyAsync(y, a, 4, kDev, s);
  cudaStreamSynchronize(s);
  check(read(y, 1)[0] == 5, "stream", "follows the null stream");
  start(s);
  cudaMemset(y, 0, 4);
  start(s);
  cudaMemcpyAsync(y, a, 4, kDev, nullptr);
  cudaStreamSynchronize(nullptr);
  check(read(y, 1)[0] == 5, "null stream", "follows the streams");
  start(s);
  cudaMemset(a, 0, 4);
  cudaStreamSynchronize(s);
  check(read(a, 1)[0] == 0, "cudaMemset", "follows the other streams");
  start(s);
  v = -1;
  cudaMemcpy2D(&v, 4, a, 4, 4, 1, kOut);
  check(v == 5, "cudaMemcpy2D", "waits for the other streams");
  start(independent);
  const auto t = std::chrono::steady_clock::now();
  cudaMemcpy(&v, a, 4, kOut);
  check(std::chrono::steady_clock::now() - t < std::chrono::milliseconds(50), "cudaMemcpy",
        "does not wait for a cudaStreamNonBlocking stream");
  cudaStreamSynchronize(independent);
  check(read(a, 1)[0] == 5, "non-blocking stream", "its copy");
  // asynchronous copies wait for nobody: the program's own memory is read at once, or written when the call returns
  auto quick = [&](const char *what, const std::function<int()> &copy) {
    cudaStreamSynchronize(s);
    cudaLaunchHostFunc(s, nap, nullptr);
    const auto from = std::chrono::steady_clock::now();
    check(copy() == 0, "asynchronous copy", what);
    check(cudaStreamQuery(s) == 600 && std::chrono::steady_clock::now() - from < std::chrono::milliseconds(50), "waits for its stream", what);
  };
  float own[4] = {1, 2, 3, 4};
  quick("pageable to device", [&] { return cudaMemcpyAsync(y, own, sizeof own, kIn, s); });
  own[0] = 9;
  quick("page-locked to device", [&] { return cudaMemcpyAsync(y + 4, hostA, 16, kIn, s); });
  quick("device to device", [&] { return cudaMemcpyAsync(y + 8, y, 16, kDev, s); });
  quick("rows of pageable memory", [&] { return cudaMemcpy2DAsync(y + 12, 8, own + 1, 8, 4, 2, kIn, s); });
  own[1] = own[3] = 9;
  cudaLaunchHostFunc(s, nap, nullptr);
  cudaMemcpyAsync(own, y, sizeof own, kOut, s);
  check(own[0] == 1 && own[3] == 4, "asynchronous copy", "into the program's memory is done");
  cudaStreamSynchronize(s);
  check(near(read(y, 15), {1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4, 2, 0, 4}), "asynchronous copy", "the bytes");
  check(cudaMemcpyAsync(y, own, 4, 7, s) == 21, "asynchronous copy", "an unknown direction");
  check(cudaMemcpyAsync(y, own, 1 << 20, kIn, s) != 0, "asynchronous copy", "more than there is");
  // a buffer that queued work still uses is freed after that work
  float *old;
  cudaMalloc(reinterpret_cast<void **>(&old), 4);
  cudaMemcpy(old, hostA + 6, 4, kIn);
  cudaLaunchHostFunc(s, nap, nullptr);
  cudaMemcpyAsync(y, old, 4, kDev, s);
  cudaFree(old);
  check(cudaStreamQuery(s) == 0, "cudaFree", "waits for the device");
  check(read(y, 1)[0] == 7, "cudaFree", "the copy before it");
}

void blas() {
  cublasHandle_t h;
  cublasCreate_v2(&h);
  cublasSetStream_v2(h, s);
  float alpha = 2;
  library("cuBLAS", [&] { alpha = 2; return cublasSaxpy_v2(h, N, &alpha, a, 1, b, 1); }, [&] { alpha = 100; },
          [&] {
            std::vector<float> want(N);
            for (int i = 0; i < N; ++i) want[i] = 2 * kA[i] + kB[i];
            return near(read(b), want);
          });
  float dot = 0;
  for (int i = 0; i < N; ++i) dot += kA[i] * kB[i];
  // the node keeps the pointer mode of the call
  library("cuBLAS, device result", [&] {
            cublasSetPointerMode_v2(h, static_cast<cublasPointerMode_t>(1));
            return cublasSdot_v2(h, N, a, 1, b, 1, y);
          },
          [&] { cublasSetPointerMode_v2(h, static_cast<cublasPointerMode_t>(0)); }, [&] { return near(read(y, 1), {dot}); });
  float host;
  refused("cuBLAS, host result", [&] { return cublasSdot_v2(h, N, a, 1, b, 1, &host); });
  // the default stream follows them all
  cublasSetStream_v2(h, nullptr);
  clear();
  cudaLaunchHostFunc(s, nap, nullptr);
  cudaMemcpyAsync(a, hostA, sizeof kA, kIn, s);
  cublasSasum_v2(h, N, a, 1, &host);
  check(host == 36, "cuBLAS", "the null stream follows the others");
  // a stream follows the null stream's work too, and cudaMemcpy would follow the stream that captures
  cublasSetStream_v2(h, s);
  clear();
  cudaLaunchHostFunc(nullptr, nap, nullptr);
  cudaMemcpyAsync(a, hostA, sizeof kA, kIn, nullptr);
  cublasSasum_v2(h, N, a, 1, &host);
  check(host == 36, "cuBLAS", "a stream follows the null stream");
  Graph graph = nullptr;
  check(cudaStreamBeginCapture(s, 0) == 0, "cudaMemcpy in a capture", "begin");
  for (const auto &use : {std::function<int()>([&] { return cudaMemcpy(y, a, 4, kDev); }), std::function<int()>([&] { return cudaMemset(y, 0, 4); }),
                          std::function<int()>([&] { return cudaMemcpy2D(y, 4, a, 4, 4, 1, kDev); })})
    check(use() == 906, "cudaMemcpy in a capture", "the implicit use of the null stream");
  check(cudaStreamEndCapture(s, &graph) != 0 && !graph, "cudaMemcpy in a capture", "the capture stays valid");
  cublasInit();
  cublasSetKernelStream(s);
  clear();
  cudaLaunchHostFunc(s, nap, nullptr);
  cudaMemcpyAsync(a, hostA, sizeof kA, kIn, s);
  check(cublasSasum(N, a, 1) == 36, "cuBLAS", "the first interface's turn");
  cublasShutdown();
  cublasDestroy_v2(h);
}

void blasLt() {
  cublasLtHandle_t h;
  cublasLtCreate(&h);
  cublasLtMatmulDesc_t op;
  cublasLtMatrixLayout_t m;
  float alpha = 2, beta = 0;
  auto make = [&] {
    cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    cublasLtMatrixLayoutCreate(&m, CUDA_R_32F, 2, 2, 2);
    alpha = 2;
  };
  library("cuBLASLt",
          [&] { make(); return cublasLtMatmul(h, op, &alpha, a, m, b, m, &beta, y, m, y, m, nullptr, nullptr, 0, s); },
          [&] {
            cublasLtMatmulDescDestroy(op);
            cublasLtMatrixLayoutDestroy(m);
            alpha = 100;
          },
          [&] { return near(read(y, 4), {20, 32, 34, 48}); });
  cublasLtDestroy(h);
}

void dnn() {
  cudnnHandle_t h;
  cudnnCreate(&h);
  cudnnSetStream(h, s);
  cudnnTensorDescriptor_t t;
  cudnnActivationDescriptor_t relu;
  float alpha = 3, beta = 0;
  library("cuDNN",
          [&] {
            alpha = 3;
            cudnnCreateTensorDescriptor(&t);
            cudnnSetTensor4dDescriptor(t, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, 1, N, 1, 1);
            cudnnCreateActivationDescriptor(&relu);
            cudnnSetActivationDescriptor(relu, CUDNN_ACTIVATION_RELU, CUDNN_PROPAGATE_NAN, 0.0);
            return cudnnActivationForward(h, relu, &alpha, t, b, &beta, t, y);
          },
          [&] {
            cudnnDestroyTensorDescriptor(t);
            cudnnDestroyActivationDescriptor(relu);
            alpha = 100;
          },
          [&] { return near(read(y), {12, 6, 6, 15, 0, 0, 1.5f, 9}); });

  // cudnnCTCLoss reads the labels and the lengths from the program's arrays
  int labels[2] = {1, 2}, labelLengths[2] = {1, 1}, inputLengths[2] = {2, 2};
  const int dims[3] = {2, 2, 2 + 1}, strides[3] = {6, 3, 1};
  cudnnTensorDescriptor_t probs;
  cudnnCTCLossDescriptor_t ctc;
  cudnnCreateTensorDescriptor(&probs);
  cudnnSetTensorNdDescriptor(probs, CUDNN_DATA_FLOAT, 3, dims, strides);
  cudnnCreateCTCLossDescriptor(&ctc);
  cudnnSetCTCLossDescriptorEx(ctc, CUDNN_DATA_FLOAT, CUDNN_LOSS_NORMALIZATION_NONE, CUDNN_PROPAGATE_NAN);
  float *p, *work;   // log-probabilities do not matter here: 12 different values
  cudaMalloc(reinterpret_cast<void **>(&p), 12 * 4);
  cudaMalloc(reinterpret_cast<void **>(&work), 1 << 16);
  const float values[12] = {.2f, .5f, .3f, .1f, .3f, .6f, .4f, .4f, .2f, .3f, .1f, .6f};
  cudaMemcpy(p, values, sizeof values, kIn);
  auto loss = [&] {
    labels[0] = 1;
    labels[1] = 2;
    labelLengths[0] = labelLengths[1] = 1;
    inputLengths[0] = inputLengths[1] = 2;
    return cudnnCTCLoss_v8(h, CUDNN_CTC_LOSS_ALGO_DETERMINISTIC, ctc, probs, p, labels, labelLengths, inputLengths, y, probs, y + 8,
                           1 << 16, work);
  };
  clear();
  check(loss() == 0, "cuDNN CTC", "the call");
  const std::vector<float> want = read(y, 20);
  library("cuDNN CTC", loss, [&] { labels[0] = 2; labels[1] = 1; labelLengths[0] = 0; inputLengths[1] = 1; },
          [&] { return want[0] != 0 && near(read(y, 20), want); });
  cudaFree(p);
  cudaFree(work);
  cudnnDestroyTensorDescriptor(probs);
  cudnnDestroyCTCLossDescriptor(ctc);
  cudnnDestroy(h);
}

void fft() {
  cufftHandle plan;
  cufftPlan1d(&plan, 4, CUFFT_C2C, 1);
  cufftSetStream(plan, s);
  // the transform of 1+2i, 3+4i, 5+6i, 7+8i
  library("cuFFT", [&] { return cufftExecC2C(plan, a, y, CUFFT_FORWARD); }, [] {},
          [&] { return near(read(y), {16, 20, -8, 0, -4, -4, 0, -8}); });
  cufftDestroy(plan);
}

void randoms() {
  curandGenerator_t g;
  curandCreateGenerator(&g, CURAND_RNG_PSEUDO_DEFAULT);
  curandSetStream(g, s);
  std::vector<float> last(N, 0.0f);
  library("cuRAND", [&] { return curandGenerateUniform(g, a, N); }, [] {},
          [&] {   // over the inputs, which are outside [0, 1), and new numbers every time
            const auto v = read(a);
            bool good = v != last;
            for (float x : v) good = good && x >= 0 && x < 1;
            good = good && v != std::vector<float>(N, 0.0f);
            last = v;
            return good;
          });
  refused("cuRAND seeds", [&] { return curandGenerateSeeds(g); });
  curandDestroyGenerator(g);
}

void solver() {
  cusolverDnHandle_t h;
  cusolverDnCreate(&h);
  cusolverDnSetStream(h, s);
  int *info;
  cudaMalloc(reinterpret_cast<void **>(&info), sizeof(int));
  const auto right = [&] { return near(read(b, 2), {2, 1}) && near(read(b + 3, 1), {2}); };   // 4 2; 2 5
  library("cuSOLVER", [&] { return cusolverDnSpotrf(h, CUBLAS_FILL_MODE_LOWER, 2, b, 2, y, 64, info); }, [] {}, right);
  size_t onDevice = 0, onHost = 0;
  cusolverDnXpotrf_bufferSize(h, nullptr, CUBLAS_FILL_MODE_LOWER, 2, CUDA_R_32F, b, 2, CUDA_R_32F, &onDevice, &onHost);
  std::vector<char> *work = nullptr;
  library("cuSOLVER, 64-bit",
          [&] {
            work = new std::vector<char>(onHost + 1);
            return cusolverDnXpotrf(h, nullptr, CUBLAS_FILL_MODE_LOWER, 2, CUDA_R_32F, b, 2, CUDA_R_32F, y, 64 * 4, work->data(), onHost,
                                    info);
          },
          [&] { delete work; }, right);
  cudaFree(info);
  cusolverDnDestroy(h);
}

void sparse() {
  cusparseHandle_t h;
  cusparseCreate(&h);
  cusparseSetStream(h, s);
  int *rows, *cols;   // 1 2; 0 3 with its values from a
  const int kRows[3] = {0, 2, 3}, kCols[3] = {0, 1, 1};
  cudaMalloc(reinterpret_cast<void **>(&rows), sizeof kRows);
  cudaMalloc(reinterpret_cast<void **>(&cols), sizeof kCols);
  cudaMemcpy(rows, kRows, sizeof kRows, kIn);
  cudaMemcpy(cols, kCols, sizeof kCols, kIn);
  cusparseSpMatDescr_t m;
  cusparseDnVecDescr_t x, out;
  float alpha = 2, beta = 0;
  library("cuSPARSE",
          [&] {
            alpha = 2;
            cusparseCreateCsr(&m, 2, 2, 3, rows, cols, a, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F);
            cusparseCreateDnVec(&x, 2, b, CUDA_R_32F);
            cusparseCreateDnVec(&out, 2, y, CUDA_R_32F);
            return cusparseSpMV(h, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, m, x, &beta, out, CUDA_R_32F, CUSPARSE_SPMV_ALG_DEFAULT,
                                y + 16);
          },
          [&] {
            cusparseDestroySpMat(m);
            cusparseDestroyDnVec(x);
            cusparseDestroyDnVec(out);
            alpha = 100;
          },
          [&] { return near(read(y, 2), {16, 12}); });
  cudaFree(rows);
  cudaFree(cols);
  cusparseDestroy(h);
}

void nccl() {
  ncclComm_t comm;
  const int device = 0;
  check(ncclCommInitAll(&comm, 1, &device) == ncclSuccess, "NCCL", "communicator");
  library("NCCL", [&] { return ncclAllReduce(a, y, N, ncclFloat, ncclSum, comm, s); }, [] {},
          [&] { return near(read(y), std::vector<float>(kA, kA + N)); });
  refused("NCCL group", [&] {
    ncclGroupStart();
    const int r = ncclAllReduce(a, y, N, ncclFloat, ncclSum, comm, s);
    const int e = ncclGroupEnd();
    return r ? r : e;
  });
  ncclCommDestroy(comm);
}
}  // namespace

int main() {
  for (float **p : {&a, &b, &y}) check(cudaMalloc(reinterpret_cast<void **>(p), 64 * sizeof(float)) == 0, "memory", "device");
  for (float **p : {&hostA, &hostB}) check(cudaMallocHost(reinterpret_cast<void **>(p), sizeof kA) == 0, "memory", "host");
  std::memcpy(hostA, kA, sizeof kA);
  std::memcpy(hostB, kB, sizeof kB);
  check(cudaStreamCreate(&s) == 0, "stream", "create");
  memory();
  blas();
  blasLt();
  dnn();
  fft();
  randoms();
  solver();
  sparse();
  nccl();
  cudaDeviceSynchronize();
  std::printf("%s\n", failures ? "stream order: failed" : "stream order: every call in its turn");
  return failures ? 1 : 0;
}
