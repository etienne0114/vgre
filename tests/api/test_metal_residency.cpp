// Device memory resident in Metal buffers between launches (CUDA's memcpy rule) on the
// Metal tier (VGRE_EXEC_BACKEND=metal): vgre_malloc allocations keep a shared-storage
// Metal buffer, a launch uploads only what the host changed and leaves what it wrote in
// the buffer. Every way the host reaches device memory must see the GPU's results and
// every host change must reach the GPU:
//   - a chain of launches uploads each input once and downloads only at the D2H copy
//   - a partial H2D copy, a memset and a D2D copy into GPU-written allocations
//   - a CPU-tier kernel, a cuBLAS call between Metal launches
//   - library calls syncing only their operands (cuSPARSE, cuDNN dropout, RNN and attention, NCCL ranks)
//   - a Vulkan-tier kernel (MoltenVK, when present) between Metal launches, both ways
//   - an allocation freed while GPU-written, then a new one (possibly at its address)
//   - managed memory, which stays readable by the host after a synchronize
// Exits 77 (skipped) without a Metal device (every platform but Apple's).
#undef NDEBUG
#include "vgre/api/vgre_c_api.h"
#include "vgre/compiler/frontend/metal_kernel.h"
#include "vgre/compiler/frontend/vulkan_kernel.h"
#include "vgre/core/runtime_engine.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <utility>
#include <vector>

extern "C" {
typedef void* cublasHandle_t;
int cublasCreate_v2(cublasHandle_t* handle);
int cublasDestroy_v2(cublasHandle_t handle);
int cublasSscal_v2(cublasHandle_t handle, int n, const float* alpha, float* x, int incx);
int cublasSgemmBatched(cublasHandle_t handle, int transa, int transb, int m, int n, int k, const float* alpha,
                       const float* const Aarray[], int lda, const float* const Barray[], int ldb, const float* beta,
                       float* const Carray[], int ldc, int batchCount);
typedef void* cudnnHandle_t;
typedef void* cudnnTensorDescriptor_t;
int cudnnCreate(cudnnHandle_t* handle);
int cudnnDestroy(cudnnHandle_t handle);
int cudnnCreateTensorDescriptor(cudnnTensorDescriptor_t* d);
int cudnnDestroyTensorDescriptor(cudnnTensorDescriptor_t d);
int cudnnSetTensor4dDescriptor(cudnnTensorDescriptor_t d, int format, int dataType, int n, int c, int h, int w);
int cudnnScaleTensor(cudnnHandle_t handle, cudnnTensorDescriptor_t yDesc, void* y, const void* alpha);
typedef void* cusparseHandle_t;
typedef void* cusparseSpMatDescr_t;
typedef void* cusparseDnVecDescr_t;
int cusparseCreate(cusparseHandle_t* handle);
int cusparseDestroy(cusparseHandle_t handle);
int cusparseCreateCsr(cusparseSpMatDescr_t* d, int64_t rows, int64_t cols, int64_t nnz, void* rowOffsets, void* colInd,
                      void* values, int rowType, int colType, int base, int valueType);
int cusparseDestroySpMat(cusparseSpMatDescr_t d);
int cusparseCreateDnVec(cusparseDnVecDescr_t* d, int64_t size, void* values, int valueType);
int cusparseDestroyDnVec(cusparseDnVecDescr_t d);
int cusparseSpMV(cusparseHandle_t h, int op, const void* alpha, cusparseSpMatDescr_t a, cusparseDnVecDescr_t x,
                 const void* beta, cusparseDnVecDescr_t y, int computeType, int alg, void* buffer);
typedef void* cudnnDropoutDescriptor_t;
int cudnnCreateDropoutDescriptor(cudnnDropoutDescriptor_t* d);
int cudnnDestroyDropoutDescriptor(cudnnDropoutDescriptor_t d);
int cudnnSetDropoutDescriptor(cudnnDropoutDescriptor_t d, cudnnHandle_t h, float dropout, void* states, size_t size,
                              unsigned long long seed);
int cudnnRestoreDropoutDescriptor(cudnnDropoutDescriptor_t d, cudnnHandle_t h, float dropout, void* states,
                                  size_t size, unsigned long long seed);
int cudnnDropoutForward(cudnnHandle_t h, cudnnDropoutDescriptor_t d, cudnnTensorDescriptor_t xDesc, const void* x,
                        cudnnTensorDescriptor_t yDesc, void* y, void* reserve, size_t reserveBytes);
typedef void* cudnnRNNDescriptor_t;
int cudnnCreateRNNDescriptor(cudnnRNNDescriptor_t* d);
int cudnnDestroyRNNDescriptor(cudnnRNNDescriptor_t d);
int cudnnSetRNNDescriptor(cudnnRNNDescriptor_t d, int hiddenSize, int numLayers, cudnnDropoutDescriptor_t dropout,
                          int inputMode, int direction, int mode, int dataType);
int cudnnGetRNNParamsSize(cudnnHandle_t h, cudnnRNNDescriptor_t d, cudnnTensorDescriptor_t xDesc, size_t* bytes,
                          int dataType);
int cudnnRNNForwardInference(cudnnHandle_t h, cudnnRNNDescriptor_t d, int seqLength, cudnnTensorDescriptor_t* xDesc,
                             const void* x, cudnnTensorDescriptor_t hxDesc, const void* hx,
                             cudnnTensorDescriptor_t cxDesc, const void* cx, void* wDesc, const void* w,
                             cudnnTensorDescriptor_t* yDesc, void* y, cudnnTensorDescriptor_t hyDesc, void* hy,
                             cudnnTensorDescriptor_t cyDesc, void* cy, void* workspace, size_t workspaceBytes);
typedef void* cudnnMultiHeadAttnDescriptor_t;
int cudnnCreateMultiHeadAttnDescriptor(cudnnMultiHeadAttnDescriptor_t* d);
int cudnnDestroyMultiHeadAttnDescriptor(cudnnMultiHeadAttnDescriptor_t d);
int cudnnSetMultiHeadAttnDescriptor(cudnnMultiHeadAttnDescriptor_t d, int mode, int numHeads, int headDim, int modelDim,
                                    int seqLen, int batchSize, float scaling);
int cudnnMultiHeadAttnForward(cudnnHandle_t h, cudnnMultiHeadAttnDescriptor_t d, int seqLen, int batchSize,
                              const void* weights, cudnnTensorDescriptor_t qDesc, const void* q,
                              cudnnTensorDescriptor_t kDesc, const void* k, cudnnTensorDescriptor_t vDesc, const void* v,
                              cudnnTensorDescriptor_t oDesc, void* o, void* workspace, size_t workspaceBytes);
int cudnnMultiHeadAttnBackwardWeights(cudnnHandle_t h, cudnnMultiHeadAttnDescriptor_t d, int seqLen, int batchSize,
                                      cudnnTensorDescriptor_t qDesc, const void* q, cudnnTensorDescriptor_t kDesc,
                                      const void* k, cudnnTensorDescriptor_t vDesc, const void* v,
                                      cudnnTensorDescriptor_t doDesc, const void* dout, void* dw, void* workspace,
                                      size_t workspaceBytes);
int cudnnBackendCreateDescriptor(int type, void** d);
int cudnnBackendDestroyDescriptor(void* d);
int cudnnBackendSetAttribute(void* d, int attr, int type, int64_t count, const void* elements);
int cudnnBackendFinalize(void* d);
int cudnnBackendExecute(cudnnHandle_t h, void* plan, void* variantPack);
typedef void* ncclComm_t;
int ncclCommInitAll(ncclComm_t* comms, int ndev, const int* devList);
int ncclCommDestroy(ncclComm_t comm);
int ncclRedOpCreatePreMulSum(int* op, void* scalar, int datatype, int residence, ncclComm_t comm);
int ncclRedOpDestroy(int op, ncclComm_t comm);
int ncclAllReduce(const void* sendbuff, void* recvbuff, size_t count, int datatype, int op, ncclComm_t comm,
                  void* stream);
}

namespace fe = vgre::compiler::frontend;

static int g_fail = 0;
#define CHECK(c, m) do { if (!(c)) { std::printf("FAIL: %s (line %d)\n", m, __LINE__); ++g_fail; } } while (0)

static void setEnv(const char* k, const char* v) {
#if defined(_WIN32)
    _putenv_s(k, v);
#else
    setenv(k, v, 1);
#endif
}

static const char* kSaxpy = R"(
extern "C" __global__ void mres_saxpy(float a, const float* x, float* y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a * x[i] + y[i];
})";
static const char* kAddOne = R"(
extern "C" __global__ void mres_addone_cpu(float* y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = y[i] + 1.0f;
})";
static const char* kTwiceVk = R"(
extern "C" __global__ void mres_twice_vk(float* y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = y[i] * 2.0f;
})";

static const char* kCopyWords = R"(
extern "C" __global__ void mres_copyw(const unsigned* a, unsigned* b, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) b[i] = a[i];
})";

static const int N = 1000;
static const size_t kBytes = N * sizeof(float);

static uint64_t g_copyw = 0, g_saxpy = 0, g_addOneCpu = 0, g_twiceVk = 0;

static bool saxpy(float a, void* x, void* y) {
    int n = N;
    void* args[] = {&a, &x, &y, &n};
    uint32_t grid[3] = {(N + 127) / 128, 1, 1}, block[3] = {128, 1, 1};
    return vgre_launch_kernel(g_saxpy, grid, block, args, 4, 0, 0) == VGRE_SUCCESS;
}
static bool copyWords(void* a, void* b) {   // N 32-bit words, bit for bit
    int n = N;
    void* args[] = {&a, &b, &n};
    uint32_t grid[3] = {(N + 127) / 128, 1, 1}, block[3] = {128, 1, 1};
    return vgre_launch_kernel(g_copyw, grid, block, args, 3, 0, 0) == VGRE_SUCCESS;
}
static bool unary(uint64_t kid, void* y) {
    int n = N;
    void* args[] = {&y, &n};
    uint32_t grid[3] = {(N + 127) / 128, 1, 1}, block[3] = {128, 1, 1};
    return vgre_launch_kernel(kid, grid, block, args, 2, 0, 0) == VGRE_SUCCESS;
}
static std::vector<float> d2h(void* d) {
    std::vector<float> h(N, -7.0f);
    CHECK(vgre_memcpy(h.data(), d, kBytes, VGRE_MEMCPY_DEVICE_TO_HOST) == VGRE_SUCCESS, "D2H");
    return h;
}
static void h2d(void* d, const std::vector<float>& h) {
    CHECK(vgre_memcpy(d, h.data(), h.size() * sizeof(float), VGRE_MEMCPY_HOST_TO_DEVICE) == VGRE_SUCCESS, "H2D");
}
static bool same(const std::vector<float>& got, const std::vector<float>& want, const char* what) {
    for (int i = 0; i < N; ++i)
        if (got[(size_t)i] != want[(size_t)i]) {
            std::printf("  %s: element %d is %g, expected %g\n", what, i, got[(size_t)i], want[(size_t)i]);
            return false;
        }
    return true;
}
static void stats(uint64_t& up, uint64_t& down, uint64_t& held) { fe::MetalKernel::residencyStats(up, down, held); }

int main() {
    setEnv("VGRE_METAL_NO_COPY", "0");   // the copying path: zero copy (test_metal_no_copy) never copies
    std::string dev;
    if (!fe::MetalKernel::deviceAvailable(&dev)) {
        std::printf("SKIP: no Metal device (%s)\n", dev.c_str());
        return 77;
    }
    if (!fe::MetalKernel::residencyActive()) {
        std::printf("SKIP: resident Metal buffers are off on %s (VGRE_METAL_RESIDENT=0)\n", dev.c_str());
        return 77;
    }
    std::printf("Metal device: %s\n", dev.c_str());
    CHECK(vgre_init() == VGRE_SUCCESS, "init");
    auto& eng = vgre::core::RuntimeEngine::instance();
    setEnv("VGRE_EXEC_BACKEND", "metal");
    CHECK(vgre_register_kernel("mres_saxpy", kSaxpy, &g_saxpy) == VGRE_SUCCESS, "register saxpy");
    CHECK(eng.backendKernelTierByName("mres_saxpy") == 5, "saxpy is on the Metal tier");
    CHECK(vgre_register_kernel("mres_copyw", kCopyWords, &g_copyw) == VGRE_SUCCESS, "register copy");
    CHECK(eng.backendKernelTierByName("mres_copyw") == 5, "the copy is on the Metal tier");
    setEnv("VGRE_EXEC_BACKEND", "cp");   // this one runs on the CPU's compiled tier
    CHECK(vgre_register_kernel("mres_addone_cpu", kAddOne, &g_addOneCpu) == VGRE_SUCCESS, "register addone");
    std::string vkDev;
    setEnv("VGRE_VULKAN_HOST_IMPORT", "0");   // MoltenVK keeps its own resident copies too
    const bool vulkan = fe::VulkanKernel::deviceAvailable(&vkDev);
    if (vulkan) {
        setEnv("VGRE_EXEC_BACKEND", "vulkan");
        CHECK(vgre_register_kernel("mres_twice_vk", kTwiceVk, &g_twiceVk) == VGRE_SUCCESS, "register twice");
    }
    std::printf("Vulkan device: %s\n", vulkan ? vkDev.c_str() : ("none (" + vkDev + ")").c_str());
    setEnv("VGRE_EXEC_BACKEND", "metal");

    std::vector<float> hx(N), hy(N);
    for (int i = 0; i < N; ++i) { hx[(size_t)i] = 0.25f * (float)(i % 97); hy[(size_t)i] = 3.0f - (float)(i % 13); }
    void *dx = nullptr, *dy = nullptr, *dz = nullptr;
    CHECK(vgre_malloc(&dx, kBytes) == VGRE_SUCCESS && vgre_malloc(&dy, kBytes) == VGRE_SUCCESS &&
              vgre_malloc(&dz, kBytes) == VGRE_SUCCESS, "malloc");
    h2d(dx, hx);
    h2d(dy, hy);
    std::vector<float> want = hy;
    auto step = [&](float a) { for (int i = 0; i < N; ++i) want[(size_t)i] = a * hx[(size_t)i] + want[(size_t)i]; };

    // 1. A chain: each input uploaded once, the result downloaded once, at the D2H copy;
    //    no per-launch buffers.
    uint64_t up0, down0, held0, bufs0, launches0;
    stats(up0, down0, held0);
    fe::MetalKernel::stats(bufs0, launches0);
    for (float a : {2.0f, -0.5f, 1.25f}) { CHECK(saxpy(a, dx, dy), "chain launch"); step(a); }
    uint64_t up1, down1, held1, bufs1, launches1;
    stats(up1, down1, held1);
    fe::MetalKernel::stats(bufs1, launches1);
    std::printf("chain of 3 launches: %llu uploads, %llu downloads, %llu allocations resident, %llu GPU launches\n",
                (unsigned long long)(up1 - up0), (unsigned long long)(down1 - down0), (unsigned long long)held1,
                (unsigned long long)(launches1 - launches0));
    CHECK(launches1 - launches0 == 3, "the chain ran on the Metal GPU");
    CHECK(eng.backendKernelGpuLaunchesByName("mres_saxpy") >= 3, "the engine counts the GPU launches");
    CHECK(up1 - up0 == 2, "x and y uploaded once each");
    CHECK(down1 - down0 == 0, "nothing comes back between launches");
    CHECK(held1 >= 2, "x and y stay resident");
    CHECK(bufs1 == bufs0, "no per-launch buffers for resident allocations");
    CHECK(same(d2h(dy), want, "chain"), "chain result");
    uint64_t up2, down2, held2;
    stats(up2, down2, held2);
    CHECK(down2 - down1 == 1, "y comes back at the D2H copy");
    CHECK(same(d2h(dy), want, "repeat D2H"), "a second D2H copy of a clean allocation");
    uint64_t up3, down3, held3;
    stats(up3, down3, held3);
    CHECK(down3 == down2 && up3 == up2, "a clean allocation is not copied again");

    // 2. A partial H2D copy into a GPU-written allocation keeps the rest of its contents.
    CHECK(saxpy(1.0f, dx, dy), "launch"); step(1.0f);
    std::vector<float> half(N / 2);
    for (int i = 0; i < N / 2; ++i) half[(size_t)i] = 100.0f + (float)i;
    CHECK(vgre_memcpy(dy, half.data(), half.size() * sizeof(float), VGRE_MEMCPY_HOST_TO_DEVICE) == VGRE_SUCCESS, "half H2D");
    for (int i = 0; i < N / 2; ++i) want[(size_t)i] = half[(size_t)i];
    CHECK(saxpy(0.5f, dx, dy), "launch after a partial H2D"); step(0.5f);
    CHECK(same(d2h(dy), want, "partial H2D"), "partial H2D");

    // 3. A memset of part of a GPU-written allocation.
    CHECK(saxpy(2.0f, dx, dy), "launch"); step(2.0f);
    CHECK(vgre_memset(static_cast<char*>(dy) + 40 * sizeof(float), 0, 10 * sizeof(float)) == VGRE_SUCCESS, "memset");
    for (int i = 40; i < 50; ++i) want[(size_t)i] = 0.0f;
    CHECK(saxpy(1.0f, dx, dy), "launch after memset"); step(1.0f);
    CHECK(same(d2h(dy), want, "memset"), "memset");

    // 4. A D2D copy out of a GPU-written allocation, then a kernel on the copy.
    CHECK(saxpy(-1.0f, dx, dy), "launch"); step(-1.0f);
    CHECK(vgre_memcpy(dz, dy, kBytes, VGRE_MEMCPY_DEVICE_TO_DEVICE) == VGRE_SUCCESS, "D2D");
    std::vector<float> wantZ = want;
    {
        float a = 3.0f;
        CHECK(saxpy(a, dx, dz), "launch on the D2D copy");
        for (int i = 0; i < N; ++i) wantZ[(size_t)i] = a * hx[(size_t)i] + wantZ[(size_t)i];
    }
    CHECK(same(d2h(dz), wantZ, "D2D"), "D2D");
    CHECK(same(d2h(dy), want, "D2D source"), "D2D source unchanged");

    // 5. A CPU-tier kernel between Metal launches reads the GPU's results and its own
    //    writes reach the next Metal launch.
    CHECK(saxpy(1.5f, dx, dy), "launch"); step(1.5f);
    CHECK(unary(g_addOneCpu, dy), "CPU-tier launch");
    for (float& v : want) v += 1.0f;
    CHECK(saxpy(-2.0f, dx, dy), "launch after the CPU tier"); step(-2.0f);
    CHECK(same(d2h(dy), want, "CPU tier"), "CPU tier in between");

    // 6. A library call (cuBLAS) on a GPU-written allocation.
    cublasHandle_t h = nullptr;
    CHECK(cublasCreate_v2(&h) == 0, "cublasCreate");
    CHECK(saxpy(0.75f, dx, dy), "launch"); step(0.75f);
    const float alpha = -2.0f;
    CHECK(cublasSscal_v2(h, N, &alpha, static_cast<float*>(dy), 1) == 0, "cublasSscal");
    for (float& v : want) v *= alpha;
    CHECK(saxpy(1.0f, dx, dy), "launch after cuBLAS"); step(1.0f);
    CHECK(same(d2h(dy), want, "cuBLAS"), "cuBLAS in between");

    // 6b. A cuBLAS call syncs only its operands' allocations: z, GPU-written and not an
    //     operand, stays on the GPU, and x (clean) is not uploaded again.
    CHECK(saxpy(1.0f, dx, dy), "launch"); step(1.0f);
    CHECK(saxpy(-1.0f, dx, dz), "launch on z");
    for (int i = 0; i < N; ++i) wantZ[(size_t)i] = -hx[(size_t)i] + wantZ[(size_t)i];
    uint64_t upL0, downL0, heldL0;
    stats(upL0, downL0, heldL0);
    CHECK(cublasSscal_v2(h, N, &alpha, static_cast<float*>(dy), 1) == 0, "cublasSscal on y");
    for (float& v : want) v *= alpha;
    uint64_t upL1, downL1, heldL1;
    stats(upL1, downL1, heldL1);
    CHECK(downL1 - downL0 == 1, "the cuBLAS call brings back only y");
    CHECK(saxpy(1.0f, dx, dy), "launch after cuBLAS"); step(1.0f);
    CHECK(saxpy(2.0f, dx, dz), "launch on z after cuBLAS");
    for (int i = 0; i < N; ++i) wantZ[(size_t)i] = 2.0f * hx[(size_t)i] + wantZ[(size_t)i];
    uint64_t upL2, downL2, heldL2;
    stats(upL2, downL2, heldL2);
    std::printf("cuBLAS call between launches: %llu downloads, then %llu uploads\n",
                (unsigned long long)(downL1 - downL0), (unsigned long long)(upL2 - upL1));
    CHECK(upL2 - upL1 == 1, "only y is uploaded again");
    CHECK(downL2 == downL1, "z stayed on the GPU");
    CHECK(same(d2h(dy), want, "cuBLAS operand"), "cuBLAS operand");
    CHECK(same(d2h(dz), wantZ, "untouched z"), "z not an operand");
    cublasDestroy_v2(h);

    // 6e. Another library (cuDNN) also syncs only its operand: z, GPU-written, stays.
    {
        cudnnHandle_t dnn = nullptr;
        cudnnTensorDescriptor_t desc = nullptr;
        CHECK(cudnnCreate(&dnn) == 0 && cudnnCreateTensorDescriptor(&desc) == 0, "cuDNN handle and descriptor");
        CHECK(cudnnSetTensor4dDescriptor(desc, 0 /* NCHW */, 0 /* FLOAT */, 1, 1, 1, N) == 0, "descriptor");
        CHECK(saxpy(1.0f, dx, dz), "launch on z");
        for (int i = 0; i < N; ++i) wantZ[(size_t)i] = hx[(size_t)i] + wantZ[(size_t)i];
        CHECK(saxpy(1.0f, dx, dy), "launch on y"); step(1.0f);
        const float s3 = 3.0f;
        CHECK(cudnnScaleTensor(dnn, desc, dy, &s3) == 0, "cudnnScaleTensor on y");
        for (float& v : want) v *= s3;
        CHECK(saxpy(2.0f, dx, dy), "launch after cuDNN"); step(2.0f);
        CHECK(same(d2h(dy), want, "after cuDNN"), "cuDNN result reaches the GPU");
        uint64_t upR0, downR0, heldR0;
        stats(upR0, downR0, heldR0);
        CHECK(same(d2h(dz), wantZ, "z after cuDNN"), "z after cuDNN");
        uint64_t upR1, downR1, heldR1;
        stats(upR1, downR1, heldR1);
        CHECK(downR1 - downR0 == 1, "z was still on the GPU after the cuDNN call");
        cudnnDestroyTensorDescriptor(desc);
        cudnnDestroy(dnn);
    }

    // 6f. A cuSPARSE generic-API call syncs the arrays its descriptors name: the matrix's
    //     values (y, GPU-written) come back, the output (o, GPU-written) is written and
    //     re-uploaded, and z stays on the GPU.
    {
        void *dR = nullptr, *dC = nullptr, *dO = nullptr;
        CHECK(vgre_malloc(&dR, (N + 1) * sizeof(int)) == VGRE_SUCCESS && vgre_malloc(&dC, N * sizeof(int)) == VGRE_SUCCESS &&
                  vgre_malloc(&dO, kBytes) == VGRE_SUCCESS, "malloc CSR arrays");
        std::vector<int> rows(N + 1), cols(N);
        for (int i = 0; i <= N; ++i) rows[(size_t)i] = i;
        for (int i = 0; i < N; ++i) cols[(size_t)i] = i;
        CHECK(vgre_memcpy(dR, rows.data(), rows.size() * sizeof(int), VGRE_MEMCPY_HOST_TO_DEVICE) == VGRE_SUCCESS &&
                  vgre_memcpy(dC, cols.data(), cols.size() * sizeof(int), VGRE_MEMCPY_HOST_TO_DEVICE) == VGRE_SUCCESS,
              "CSR H2D");
        h2d(dO, std::vector<float>(N, 0.0f));
        cusparseHandle_t sp = nullptr;
        cusparseSpMatDescr_t A = nullptr;   // diag(y)
        cusparseDnVecDescr_t X = nullptr, O = nullptr;
        CHECK(cusparseCreate(&sp) == 0 &&
                  cusparseCreateCsr(&A, N, N, N, dR, dC, dy, 2 /* 32I */, 2, 0 /* base 0 */, 0 /* R_32F */) == 0 &&
                  cusparseCreateDnVec(&X, N, dx, 0) == 0 && cusparseCreateDnVec(&O, N, dO, 0) == 0,
              "cuSPARSE handle and descriptors");
        CHECK(saxpy(1.0f, dx, dz), "launch on z");
        for (int i = 0; i < N; ++i) wantZ[(size_t)i] = hx[(size_t)i] + wantZ[(size_t)i];
        CHECK(saxpy(1.0f, dx, dy), "launch on y (the matrix values)"); step(1.0f);
        CHECK(saxpy(1.0f, dx, dO), "launch on o");
        const float one = 1.0f;
        CHECK(cusparseSpMV(sp, 0, &one, A, X, &one, O, 0, 0, nullptr) == 0, "cusparseSpMV");
        CHECK(saxpy(1.0f, dx, dO), "launch on o after cuSPARSE");
        const std::vector<float> got = d2h(dO);
        bool ok = true;
        for (int i = 0; i < N && ok; ++i) {
            const float w = want[(size_t)i] * hx[(size_t)i] + hx[(size_t)i] + hx[(size_t)i];
            if (std::fabs(got[(size_t)i] - w) > 1e-5f * (1.0f + std::fabs(w))) {
                std::printf("  SpMV: element %d is %g, expected %g\n", i, got[(size_t)i], w);
                ok = false;
            }
        }
        CHECK(ok, "SpMV through descriptors of GPU-written allocations");
        uint64_t upS0, downS0, heldS0;
        stats(upS0, downS0, heldS0);
        CHECK(same(d2h(dz), wantZ, "z after cuSPARSE"), "z after cuSPARSE");
        uint64_t upS1, downS1, heldS1;
        stats(upS1, downS1, heldS1);
        CHECK(downS1 - downS0 == 1, "z was still on the GPU after the cuSPARSE call");
        cusparseDestroyDnVec(O);
        cusparseDestroyDnVec(X);
        cusparseDestroySpMat(A);
        cusparseDestroy(sp);
        vgre_free(dO);
        vgre_free(dC);
        vgre_free(dR);
    }

    // 6f3. cuDNN dropout syncs its pointer arguments: the generator state written into a
    //      GPU-written `states` allocation by cudnnSetDropoutDescriptor, copied by a kernel,
    //      is what cudnnRestoreDropoutDescriptor reads from the copy, forward reads a GPU-written input and writes
    //      GPU-written outputs and masks, and z stays on the GPU.
    {
        void *st = nullptr, *st2 = nullptr, *in = nullptr, *y1 = nullptr, *y2 = nullptr, *m1 = nullptr, *m2 = nullptr;
        CHECK(vgre_malloc(&st, kBytes) == VGRE_SUCCESS && vgre_malloc(&st2, kBytes) == VGRE_SUCCESS &&
                  vgre_malloc(&in, kBytes) == VGRE_SUCCESS &&
                  vgre_malloc(&y1, kBytes) == VGRE_SUCCESS && vgre_malloc(&y2, kBytes) == VGRE_SUCCESS &&
                  vgre_malloc(&m1, kBytes) == VGRE_SUCCESS && vgre_malloc(&m2, kBytes) == VGRE_SUCCESS,
              "malloc dropout buffers");
        for (void* p : {st, st2, in, y1, y2, m1, m2}) h2d(p, std::vector<float>(N, 0.0f));
        cudnnHandle_t dnn = nullptr;
        cudnnTensorDescriptor_t td = nullptr;
        cudnnDropoutDescriptor_t da = nullptr, db = nullptr;
        CHECK(cudnnCreate(&dnn) == 0 && cudnnCreateTensorDescriptor(&td) == 0 &&
                  cudnnSetTensor4dDescriptor(td, 0, 0, 1, 1, 1, N) == 0 && cudnnCreateDropoutDescriptor(&da) == 0 &&
                  cudnnCreateDropoutDescriptor(&db) == 0,
              "cuDNN handle and descriptors");
        CHECK(saxpy(1.0f, dx, dz), "launch on z");
        for (int i = 0; i < N; ++i) wantZ[(size_t)i] = hx[(size_t)i] + wantZ[(size_t)i];
        CHECK(saxpy(3.0f, dx, st) && saxpy(1.0f, dx, in) && saxpy(1.0f, dx, y1) && saxpy(1.0f, dx, y2) &&
                  saxpy(1.0f, dx, m1) && saxpy(1.0f, dx, m2),
              "launches on the dropout buffers");
        CHECK(cudnnSetDropoutDescriptor(da, dnn, 0.5f, st, kBytes, 777ULL) == 0, "cudnnSetDropoutDescriptor");
        CHECK(copyWords(st, st2), "a kernel copies the generator state");   // left on the GPU
        CHECK(cudnnRestoreDropoutDescriptor(db, dnn, 0.5f, st2, kBytes, 1ULL) == 0, "cudnnRestoreDropoutDescriptor");
        CHECK(cudnnDropoutForward(dnn, da, td, in, td, y1, m1, kBytes) == 0 &&
                  cudnnDropoutForward(dnn, db, td, in, td, y2, m2, kBytes) == 0,
              "cudnnDropoutForward");
        CHECK(saxpy(1.0f, dx, y1), "launch on a dropout output");
        uint64_t upD0, downD0, heldD0;
        stats(upD0, downD0, heldD0);
        CHECK(same(d2h(dz), wantZ, "z after dropout"), "z after dropout");
        uint64_t upD1, downD1, heldD1;
        stats(upD1, downD1, heldD1);
        CHECK(downD1 - downD0 == 1, "z was still on the GPU after the dropout calls");
        std::vector<unsigned char> h1(N), h2(N);
        CHECK(vgre_memcpy(h1.data(), m1, N, VGRE_MEMCPY_DEVICE_TO_HOST) == VGRE_SUCCESS &&
                  vgre_memcpy(h2.data(), m2, N, VGRE_MEMCPY_DEVICE_TO_HOST) == VGRE_SUCCESS,
              "masks D2H");
        const std::vector<float> o1 = d2h(y1), o2 = d2h(y2);
        bool ok = h1 == h2;
        int kept = 0;
        for (int i = 0; i < N && ok; ++i) {
            kept += h2[(size_t)i];
            const float w = h2[(size_t)i] ? 2.0f * hx[(size_t)i] : 0.0f;
            if (h2[(size_t)i] > 1 || o2[(size_t)i] != w || o1[(size_t)i] != w + hx[(size_t)i]) {
                std::printf("  dropout: element %d: mask %d, outputs %g %g (input %g)\n", i, h2[(size_t)i], o1[(size_t)i],
                            o2[(size_t)i], hx[(size_t)i]);
                ok = false;
            }
        }
        if (ok && (kept == 0 || kept == N)) { std::printf("  dropout: kept %d of %d\n", kept, N); ok = false; }
        CHECK(ok, "dropout through a restored generator state on GPU-written allocations");
        cudnnDestroyDropoutDescriptor(db);
        cudnnDestroyDropoutDescriptor(da);
        cudnnDestroyTensorDescriptor(td);
        cudnnDestroy(dnn);
        for (void* p : {st, st2, in, y1, y2, m1, m2}) vgre_free(p);
    }

    // 6f4. A cuDNN RNN (an LSTM) syncs its pointer arguments: GPU-written input, weights and
    //      initial states (copied in by a kernel) are read, GPU-written outputs are written and re-uploaded for the
    //      next launch, the result is the same call's on host memory, and z stays on the GPU.
    {
        const int T = 4, B = 2, I = 8, H = 8;
        cudnnHandle_t dnn = nullptr;
        cudnnRNNDescriptor_t rnn = nullptr;
        std::vector<cudnnTensorDescriptor_t> xd(T), yd(T);
        cudnnTensorDescriptor_t hd = nullptr;
        bool made = cudnnCreate(&dnn) == 0 && cudnnCreateRNNDescriptor(&rnn) == 0 &&
                    cudnnSetRNNDescriptor(rnn, H, 1, nullptr, 0, 0, 2 /* LSTM */, 0) == 0 &&
                    cudnnCreateTensorDescriptor(&hd) == 0 && cudnnSetTensor4dDescriptor(hd, 0, 0, B, H, 1, 1) == 0;
        for (int t = 0; t < T; ++t)
            made = made && cudnnCreateTensorDescriptor(&xd[(size_t)t]) == 0 &&
                   cudnnSetTensor4dDescriptor(xd[(size_t)t], 0, 0, B, I, 1, 1) == 0 &&
                   cudnnCreateTensorDescriptor(&yd[(size_t)t]) == 0 &&
                   cudnnSetTensor4dDescriptor(yd[(size_t)t], 0, 0, B, H, 1, 1) == 0;
        size_t wBytes = 0;
        CHECK(made && cudnnGetRNNParamsSize(dnn, rnn, xd[0], &wBytes, 0) == 0 && wBytes <= kBytes,
              "cuDNN RNN descriptors");
        // host values (the reference runs on host memory)
        std::vector<float> rx(N, 0.0f), rw(N, 0.0f), rh(N, 0.0f), rc(N, 0.0f);
        for (int i = 0; i < T * B * I; ++i) rx[(size_t)i] = (float)((i % 7) - 3) * 0.1f;
        for (size_t i = 0; i < wBytes / sizeof(float); ++i) rw[i] = (float)((int)(i % 5) - 2) * 0.05f;
        for (int i = 0; i < B * H; ++i) { rh[(size_t)i] = 0.01f * (float)(i % 4); rc[(size_t)i] = -0.02f * (float)(i % 3); }
        std::vector<float> ry(N, 0.0f), rhy(N, 0.0f), rcy(N, 0.0f);
        CHECK(cudnnRNNForwardInference(dnn, rnn, T, xd.data(), rx.data(), hd, rh.data(), hd, rc.data(), nullptr,
                                       rw.data(), yd.data(), ry.data(), hd, rhy.data(), hd, rcy.data(), nullptr, 0) == 0,
              "RNN on host memory");
        void *gx = nullptr, *gw = nullptr, *gh = nullptr, *gc = nullptr, *gy = nullptr, *ghy = nullptr, *gcy = nullptr;
        CHECK(vgre_malloc(&gx, kBytes) == VGRE_SUCCESS && vgre_malloc(&gw, kBytes) == VGRE_SUCCESS &&
                  vgre_malloc(&gh, kBytes) == VGRE_SUCCESS && vgre_malloc(&gc, kBytes) == VGRE_SUCCESS &&
                  vgre_malloc(&gy, kBytes) == VGRE_SUCCESS && vgre_malloc(&ghy, kBytes) == VGRE_SUCCESS &&
                  vgre_malloc(&gcy, kBytes) == VGRE_SUCCESS,
              "malloc RNN buffers");
        for (void* p : {gx, gw, gh, gc, gy, ghy, gcy}) h2d(p, std::vector<float>(N, 0.0f));
        CHECK(saxpy(1.0f, dx, dz), "launch on z");
        for (int i = 0; i < N; ++i) wantZ[(size_t)i] = hx[(size_t)i] + wantZ[(size_t)i];
        // the inputs exist only on the GPU (a kernel copies them in; the host copies hold
        // zeros), the outputs are GPU-written
        void* stage = nullptr;
        CHECK(vgre_malloc(&stage, kBytes) == VGRE_SUCCESS, "malloc staging");
        const std::pair<const std::vector<float>*, void*> ins[] = {{&rx, gx}, {&rw, gw}, {&rh, gh}, {&rc, gc}};
        for (const auto& in : ins) { h2d(stage, *in.first); CHECK(copyWords(stage, in.second), "copy an RNN input on the GPU"); }
        vgre_free(stage);
        CHECK(saxpy(1.0f, dx, gy) && saxpy(1.0f, dx, ghy) && saxpy(1.0f, dx, gcy), "launches on the RNN outputs");
        CHECK(cudnnRNNForwardInference(dnn, rnn, T, xd.data(), gx, hd, gh, hd, gc, nullptr, gw, yd.data(), gy, hd, ghy,
                                       hd, gcy, nullptr, 0) == 0,
              "RNN on GPU-written memory");
        CHECK(saxpy(1.0f, dx, gy), "launch on the RNN output");
        uint64_t upR0, downR0, heldR0;
        stats(upR0, downR0, heldR0);
        CHECK(same(d2h(dz), wantZ, "z after the RNN"), "z after the RNN");
        uint64_t upR1, downR1, heldR1;
        stats(upR1, downR1, heldR1);
        CHECK(downR1 - downR0 == 1, "z was still on the GPU after the RNN call");
        const std::vector<float> oy = d2h(gy), ohy = d2h(ghy), ocy = d2h(gcy);
        bool ok = true;
        for (int i = 0; i < T * B * H && ok; ++i)
            if (oy[(size_t)i] != ry[(size_t)i] + hx[(size_t)i]) {
                std::printf("  RNN y[%d] is %g, expected %g\n", i, oy[(size_t)i], ry[(size_t)i] + hx[(size_t)i]);
                ok = false;
            }
        for (int i = 0; i < B * H && ok; ++i)
            if (ohy[(size_t)i] != rhy[(size_t)i] || ocy[(size_t)i] != rcy[(size_t)i]) {
                std::printf("  RNN hy/cy[%d] are %g %g, expected %g %g\n", i, ohy[(size_t)i], ocy[(size_t)i],
                            rhy[(size_t)i], rcy[(size_t)i]);
                ok = false;
            }
        CHECK(ok && ry[0] != 0.0f, "an LSTM on GPU-written allocations");
        for (int t = 0; t < T; ++t) { cudnnDestroyTensorDescriptor(xd[(size_t)t]); cudnnDestroyTensorDescriptor(yd[(size_t)t]); }
        cudnnDestroyTensorDescriptor(hd);
        cudnnDestroyRNNDescriptor(rnn);
        cudnnDestroy(dnn);
        for (void* p : {gx, gw, gh, gc, gy, ghy, gcy}) vgre_free(p);
    }

    // 6f5. Multi-head attention: forward and backward-weights sync their pointer arguments,
    //      and backward-weights also the weights the descriptor kept from the forward call
    //      (weights and inputs change on the GPU in between). Inputs exist only on the GPU, outputs are
    //      GPU-written, the results are the same calls' on host memory, and z stays on the GPU.
    {
        const int T = 3, B = 2, D = 8, nW = 4 * D * D + 4 * D, nX = T * B * D;
        cudnnHandle_t dnn = nullptr;
        cudnnMultiHeadAttnDescriptor_t ad = nullptr;
        cudnnTensorDescriptor_t td = nullptr;
        CHECK(cudnnCreate(&dnn) == 0 && cudnnCreateMultiHeadAttnDescriptor(&ad) == 0 &&
                  cudnnSetMultiHeadAttnDescriptor(ad, 0, 1, D, D, T, B, 0.35f) == 0 &&
                  cudnnCreateTensorDescriptor(&td) == 0 && cudnnSetTensor4dDescriptor(td, 0, 0, T, B, D, 1) == 0,
              "cuDNN attention descriptors");
        std::vector<float> rw(N, 0.0f), rq(N, 0.0f), rk(N, 0.0f), rv(N, 0.0f), rdo(N, 0.0f);
        for (int i = 0; i < nW; ++i) rw[(size_t)i] = 0.03f * (float)((i % 9) - 4);
        for (int i = 0; i < nX; ++i) {
            rq[(size_t)i] = 0.1f * (float)((i % 5) - 2);
            rk[(size_t)i] = 0.07f * (float)((i % 7) - 3);
            rv[(size_t)i] = 0.05f * (float)((i % 11) - 5);   // rows differ: q and k reach dw
            rdo[(size_t)i] = 0.02f * (float)((i % 6) - 2);
        }
        // the reference on host memory: forward, the weights and inputs change, backward-weights
        std::vector<float> hw = rw, ro(N, 0.0f), rdw(N, 0.0f);
        CHECK(cudnnMultiHeadAttnForward(dnn, ad, T, B, hw.data(), td, rq.data(), td, rk.data(), td, rv.data(), td,
                                        ro.data(), nullptr, 0) == 0,
              "attention forward on host memory");
        // a small change (x would saturate the softmax, and a one-hot A has no gradient for q, k)
        std::vector<float> rs(N), hq = rq, hk = rk, hv = rv;
        for (int i = 0; i < N; ++i) rs[(size_t)i] = 0.01f * (float)((i % 13) - 6);
        for (int i = 0; i < N; ++i) {
            hw[(size_t)i] = rs[(size_t)i] + hw[(size_t)i];
            hq[(size_t)i] = rs[(size_t)i] + hq[(size_t)i];
            hk[(size_t)i] = rs[(size_t)i] + hk[(size_t)i];
            hv[(size_t)i] = rs[(size_t)i] + hv[(size_t)i];
        }
        CHECK(cudnnMultiHeadAttnBackwardWeights(dnn, ad, T, B, td, hq.data(), td, hk.data(), td, hv.data(), td,
                                                rdo.data(), rdw.data(), nullptr, 0) == 0,
              "attention backward-weights on host memory");
        void *gw = nullptr, *gq = nullptr, *gk = nullptr, *gv = nullptr, *gdo = nullptr, *go = nullptr, *gdw = nullptr,
             *stage = nullptr, *gs = nullptr;
        CHECK(vgre_malloc(&gw, kBytes) == VGRE_SUCCESS && vgre_malloc(&gq, kBytes) == VGRE_SUCCESS &&
                  vgre_malloc(&gk, kBytes) == VGRE_SUCCESS && vgre_malloc(&gv, kBytes) == VGRE_SUCCESS &&
                  vgre_malloc(&gdo, kBytes) == VGRE_SUCCESS && vgre_malloc(&go, kBytes) == VGRE_SUCCESS &&
                  vgre_malloc(&gdw, kBytes) == VGRE_SUCCESS && vgre_malloc(&stage, kBytes) == VGRE_SUCCESS &&
                  vgre_malloc(&gs, kBytes) == VGRE_SUCCESS,
              "malloc attention buffers");
        h2d(gs, rs);
        for (void* p : {gw, gq, gk, gv, gdo, go, gdw}) h2d(p, std::vector<float>(N, 0.0f));
        const std::pair<const std::vector<float>*, void*> ins[] = {{&rw, gw}, {&rq, gq}, {&rk, gk}, {&rv, gv}, {&rdo, gdo}};
        for (const auto& in : ins) { h2d(stage, *in.first); CHECK(copyWords(stage, in.second), "copy an attention input on the GPU"); }
        CHECK(saxpy(1.0f, dx, dz), "launch on z");
        for (int i = 0; i < N; ++i) wantZ[(size_t)i] = hx[(size_t)i] + wantZ[(size_t)i];
        CHECK(saxpy(1.0f, dx, go) && saxpy(1.0f, dx, gdw), "launches on the attention outputs");
        CHECK(cudnnMultiHeadAttnForward(dnn, ad, T, B, gw, td, gq, td, gk, td, gv, td, go, nullptr, 0) == 0,
              "attention forward on GPU-written memory");
        CHECK(saxpy(1.0f, gs, gw) && saxpy(1.0f, gs, gq) && saxpy(1.0f, gs, gk) && saxpy(1.0f, gs, gv),
              "the weights and inputs change on the GPU");
        CHECK(cudnnMultiHeadAttnBackwardWeights(dnn, ad, T, B, td, gq, td, gk, td, gv, td, gdo, gdw, nullptr, 0) == 0,
              "attention backward-weights on GPU-written memory");
        CHECK(saxpy(1.0f, dx, go), "launch on the attention output");
        uint64_t upA0, downA0, heldA0;
        stats(upA0, downA0, heldA0);
        CHECK(same(d2h(dz), wantZ, "z after attention"), "z after attention");
        uint64_t upA1, downA1, heldA1;
        stats(upA1, downA1, heldA1);
        CHECK(downA1 - downA0 == 1, "z was still on the GPU after the attention calls");
        const std::vector<float> oo = d2h(go), odw = d2h(gdw);
        bool ok = true, nonzero = false;
        for (int i = 0; i < nX && ok; ++i)
            if (oo[(size_t)i] != ro[(size_t)i] + hx[(size_t)i]) {
                std::printf("  attention o[%d] is %g, expected %g\n", i, oo[(size_t)i], ro[(size_t)i] + hx[(size_t)i]);
                ok = false;
            }
        for (int i = 0; i < nW && ok; ++i) {
            nonzero |= i < D * D && rdw[(size_t)i] != 0.0f;   // dWq (needs q, and k through A)
            if (odw[(size_t)i] != rdw[(size_t)i]) {
                std::printf("  attention dw[%d] is %g, expected %g\n", i, odw[(size_t)i], rdw[(size_t)i]);
                ok = false;
            }
        }
        CHECK(ok && nonzero, "attention forward and backward-weights on GPU-written allocations");
        cudnnDestroyTensorDescriptor(td);
        cudnnDestroyMultiHeadAttnDescriptor(ad);
        cudnnDestroy(dnn);
        for (void* p : {gw, gq, gk, gv, gdo, go, gdw, stage, gs}) vgre_free(p);
    }

    // 6f6. cuDNN's backend API: executing a plan syncs the memory its variant pack names. A
    //      pointwise add (computed inline, no nested public call) of two inputs that exist only
    //      on the GPU into a GPU-written output; the result is the same plan's on host memory,
    //      and z stays on the GPU.
    {
        cudnnHandle_t dnn = nullptr;
        CHECK(cudnnCreate(&dnn) == 0, "cuDNN handle");
        auto setH = [](void* d, int attr, void* h) {
            uint64_t id = (uint64_t)(uintptr_t)h;
            return cudnnBackendSetAttribute(d, attr, 6 /*handle*/, 1, &id) == 0;
        };
        std::vector<void*> made;
        auto make = [&](int type) { void* d = nullptr; CHECK(cudnnBackendCreateDescriptor(type, &d) == 0, "create a backend descriptor"); made.push_back(d); return d; };
        void* tx = make(20);   // TENSOR
        void* tb = make(20);
        void* ty = make(20);
        const int64_t dims[4] = {1, 1, 1, N};
        for (void* t : {tx, tb, ty})
            CHECK(cudnnBackendSetAttribute(t, 30 /*DIMENSIONS*/, 4 /*int64*/, 4, dims) == 0 && cudnnBackendFinalize(t) == 0,
                  "tensor descriptor");
        void* pw = make(22);   // POINTWISE, mode ADD
        const int64_t add = 0;
        CHECK(cudnnBackendSetAttribute(pw, 0, 4, 1, &add) == 0 && cudnnBackendFinalize(pw) == 0, "pointwise descriptor");
        void* op = make(37);   // OPERATION_POINTWISE: y = 1*x + 0.5*b
        const float a1 = 1.0f, a2 = 0.5f;
        CHECK(setH(op, 600, tx) && setH(op, 601, tb) && setH(op, 602, ty) && setH(op, 603, pw) &&
                  cudnnBackendSetAttribute(op, 604, 1 /*float*/, 1, &a1) == 0 &&
                  cudnnBackendSetAttribute(op, 605, 1, 1, &a2) == 0 && cudnnBackendFinalize(op) == 0,
              "pointwise operation");
        void* opSet = make(27);
        void* engine = make(25);
        void* cfg = make(24);
        void* plan = make(28);
        CHECK(setH(opSet, 501, op) && cudnnBackendFinalize(opSet) == 0 && setH(engine, 500, opSet) &&
                  cudnnBackendFinalize(engine) == 0 && setH(cfg, 120, engine) && cudnnBackendFinalize(cfg) == 0 &&
                  setH(plan, 131, cfg) && cudnnBackendFinalize(plan) == 0,
              "execution plan");
        auto pack = [&](void* x, void* b, void* y) {
            void* vp = make(33);
            const uint64_t ids[3] = {(uint64_t)(uintptr_t)tx, (uint64_t)(uintptr_t)tb, (uint64_t)(uintptr_t)ty};
            const uint64_t ptrs[3] = {(uint64_t)(uintptr_t)x, (uint64_t)(uintptr_t)b, (uint64_t)(uintptr_t)y};
            CHECK(cudnnBackendSetAttribute(vp, 100, 5 /*uint64*/, 3, ids) == 0 &&
                      cudnnBackendSetAttribute(vp, 101, 5, 3, ptrs) == 0 && cudnnBackendFinalize(vp) == 0,
                  "variant pack");
            return vp;
        };
        std::vector<float> rx(N), rb(N), ry(N, 0.0f);
        for (int i = 0; i < N; ++i) { rx[(size_t)i] = 0.5f * (float)((i % 17) - 8); rb[(size_t)i] = 0.25f * (float)((i % 23) - 11); }
        CHECK(cudnnBackendExecute(dnn, plan, pack(rx.data(), rb.data(), ry.data())) == 0, "backend execute on host memory");
        void *gx = nullptr, *gb = nullptr, *gy = nullptr, *stage = nullptr;
        CHECK(vgre_malloc(&gx, kBytes) == VGRE_SUCCESS && vgre_malloc(&gb, kBytes) == VGRE_SUCCESS &&
                  vgre_malloc(&gy, kBytes) == VGRE_SUCCESS && vgre_malloc(&stage, kBytes) == VGRE_SUCCESS,
              "malloc backend buffers");
        for (void* p : {gx, gb, gy}) h2d(p, std::vector<float>(N, 0.0f));
        h2d(stage, rx);
        CHECK(copyWords(stage, gx), "copy x on the GPU");
        h2d(stage, rb);
        CHECK(copyWords(stage, gb), "copy b on the GPU");
        CHECK(saxpy(1.0f, dx, dz), "launch on z");
        for (int i = 0; i < N; ++i) wantZ[(size_t)i] = hx[(size_t)i] + wantZ[(size_t)i];
        CHECK(saxpy(1.0f, dx, gy), "launch on the backend output");
        CHECK(cudnnBackendExecute(dnn, plan, pack(gx, gb, gy)) == 0, "backend execute on GPU-written memory");
        CHECK(saxpy(1.0f, dx, gy), "launch on the backend output after the call");
        uint64_t upB0, downB0, heldB0;
        stats(upB0, downB0, heldB0);
        CHECK(same(d2h(dz), wantZ, "z after the backend call"), "z after the backend call");
        uint64_t upB1, downB1, heldB1;
        stats(upB1, downB1, heldB1);
        CHECK(downB1 - downB0 == 1, "z was still on the GPU after the backend call");
        std::vector<float> wy(N);
        for (int i = 0; i < N; ++i) wy[(size_t)i] = ry[(size_t)i] + hx[(size_t)i];
        CHECK(same(d2h(gy), wy, "backend pointwise y"), "backend pointwise add on GPU-written allocations");
        for (auto it = made.rbegin(); it != made.rend(); ++it) cudnnBackendDestroyDescriptor(*it);
        cudnnDestroy(dnn);
        for (void* p : {gx, gb, gy, stage}) vgre_free(p);
    }

    // 6f2. An NCCL all-reduce over two ranks (threads) syncs only each rank's own buffers:
    //      both send buffers and both receive buffers are GPU-written, rank 1 reads rank 0's
    //      send buffer through the communicator, each receive buffer comes out right and is
    //      re-uploaded for the next launch, and z stays on the GPU.
    {
        void *s0 = nullptr, *s1 = nullptr, *r0 = nullptr, *r1 = nullptr;
        CHECK(vgre_malloc(&s0, kBytes) == VGRE_SUCCESS && vgre_malloc(&s1, kBytes) == VGRE_SUCCESS &&
                  vgre_malloc(&r0, kBytes) == VGRE_SUCCESS && vgre_malloc(&r1, kBytes) == VGRE_SUCCESS,
              "malloc NCCL buffers");
        for (void* p : {s0, s1, r0, r1}) h2d(p, std::vector<float>(N, 0.0f));
        ncclComm_t comms[2] = {nullptr, nullptr};
        CHECK(ncclCommInitAll(comms, 2, nullptr) == 0, "ncclCommInitAll");
        CHECK(saxpy(1.0f, dx, dz), "launch on z");
        for (int i = 0; i < N; ++i) wantZ[(size_t)i] = hx[(size_t)i] + wantZ[(size_t)i];
        CHECK(saxpy(1.0f, dx, s0) && saxpy(2.0f, dx, s1) && saxpy(5.0f, dx, r0) && saxpy(7.0f, dx, r1),
              "launches on the NCCL buffers");
        int rc[2] = {-1, -1};
        std::thread rank1([&] { rc[1] = ncclAllReduce(s1, r1, N, 7 /* ncclFloat32 */, 0 /* ncclSum */, comms[1], nullptr); });
        rc[0] = ncclAllReduce(s0, r0, N, 7, 0, comms[0], nullptr);
        rank1.join();
        if (rc[0] || rc[1]) std::printf("  ncclAllReduce returned %d and %d\n", rc[0], rc[1]);
        CHECK(rc[0] == 0 && rc[1] == 0, "ncclAllReduce on both ranks");
        CHECK(saxpy(1.0f, dx, r0), "launch on rank 0's result");
        uint64_t upN0, downN0, heldN0;
        stats(upN0, downN0, heldN0);
        CHECK(same(d2h(dz), wantZ, "z after NCCL"), "z after NCCL");
        uint64_t upN1, downN1, heldN1;
        stats(upN1, downN1, heldN1);
        CHECK(downN1 - downN0 == 1, "z was still on the GPU after the NCCL calls");
        std::vector<float> w0(N), w1(N);
        for (int i = 0; i < N; ++i) {
            w1[(size_t)i] = hx[(size_t)i] + 2.0f * hx[(size_t)i];
            w0[(size_t)i] = w1[(size_t)i] + hx[(size_t)i];
        }
        CHECK(same(d2h(r0), w0, "rank 0's all-reduce then a launch"), "rank 0's all-reduce then a launch");
        CHECK(same(d2h(r1), w1, "rank 1's all-reduce"), "rank 1's all-reduce");
        // a PreMulSum scalar in device memory that the GPU writes after the operator is made: the collective
        // brings it back although it is none of the call's buffers
        {
            void* sc = nullptr;
            CHECK(vgre_malloc(&sc, kBytes) == VGRE_SUCCESS, "malloc the PreMulSum scalar");
            h2d(sc, std::vector<float>(N, 0.0f));
            const float k = 3.0f * hx[5];
            CHECK(k != 0.0f, "the scalar is not zero");
            int ops[2] = {-1, -1};
            for (int r = 0; r < 2; ++r)
                CHECK(ncclRedOpCreatePreMulSum(&ops[r], static_cast<float*>(sc) + 5, 7, 0 /* ncclScalarDevice */, comms[r]) == 0,
                      "ncclRedOpCreatePreMulSum");
            CHECK(saxpy(3.0f, dx, sc), "launch on the scalar");   // after the operator exists: read when the call runs
            std::vector<float> a0(N, 1.0f), a1(N, 2.0f), o0(N, 0.0f), o1(N, 0.0f);   // host buffers: only the scalar is resident
            std::thread other([&] { rc[1] = ncclAllReduce(a1.data(), o1.data(), N, 7, ops[1], comms[1], nullptr); });
            rc[0] = ncclAllReduce(a0.data(), o0.data(), N, 7, ops[0], comms[0], nullptr);
            other.join();
            CHECK(rc[0] == 0 && rc[1] == 0, "PreMulSum all-reduce");
            const std::vector<float> want(N, 1.0f * k + 2.0f * k);
            CHECK(same(o0, want, "PreMulSum with a GPU-written scalar") && same(o1, want, "PreMulSum on rank 1"),
                  "PreMulSum with a GPU-written scalar");
            for (int r = 0; r < 2; ++r) ncclRedOpDestroy(ops[r], comms[r]);
            vgre_free(sc);
        }
        ncclCommDestroy(comms[0]);
        ncclCommDestroy(comms[1]);
        for (void* p : {s0, s1, r0, r1}) vgre_free(p);
    }

    // 6g. A batched cuBLAS call syncs the pointer arrays (here device memory themselves)
    //     and the allocations their entries point into: N 1x1 GEMMs o[i] += y[i] * x[i]
    //     with y and o GPU-written give the right result, and z stays on the GPU.
    {
        void *dO = nullptr, *dA = nullptr, *dB = nullptr, *dC = nullptr;
        const size_t ptrBytes = N * sizeof(float*);
        CHECK(vgre_malloc(&dO, kBytes) == VGRE_SUCCESS && vgre_malloc(&dA, ptrBytes) == VGRE_SUCCESS &&
                  vgre_malloc(&dB, ptrBytes) == VGRE_SUCCESS && vgre_malloc(&dC, ptrBytes) == VGRE_SUCCESS,
              "malloc batched operands");
        std::vector<const float*> pa(N), pb(N);
        std::vector<float*> pc(N);
        for (int i = 0; i < N; ++i) {
            pa[(size_t)i] = static_cast<const float*>(dy) + i;
            pb[(size_t)i] = static_cast<const float*>(dx) + i;
            pc[(size_t)i] = static_cast<float*>(dO) + i;
        }
        CHECK(vgre_memcpy(dA, pa.data(), ptrBytes, VGRE_MEMCPY_HOST_TO_DEVICE) == VGRE_SUCCESS &&
                  vgre_memcpy(dB, pb.data(), ptrBytes, VGRE_MEMCPY_HOST_TO_DEVICE) == VGRE_SUCCESS &&
                  vgre_memcpy(dC, pc.data(), ptrBytes, VGRE_MEMCPY_HOST_TO_DEVICE) == VGRE_SUCCESS,
              "pointer arrays H2D");
        h2d(dO, std::vector<float>(N, 0.0f));
        cublasHandle_t bh = nullptr;
        CHECK(cublasCreate_v2(&bh) == 0, "cublasCreate for the batched call");
        CHECK(saxpy(1.0f, dx, dz), "launch on z");
        for (int i = 0; i < N; ++i) wantZ[(size_t)i] = hx[(size_t)i] + wantZ[(size_t)i];
        CHECK(saxpy(1.0f, dx, dy), "launch on y (the A matrices)"); step(1.0f);
        CHECK(saxpy(1.0f, dx, dO), "launch on o (the C matrices)");
        const float one = 1.0f;
        uint64_t upB0, downB0, heldB0;
        stats(upB0, downB0, heldB0);
        CHECK(cublasSgemmBatched(bh, 0, 0, 1, 1, 1, &one, static_cast<const float* const*>(dA), 1,
                                 static_cast<const float* const*>(dB), 1, &one, static_cast<float* const*>(dC), 1,
                                 N) == 0,
              "cublasSgemmBatched");
        uint64_t upB1, downB1, heldB1;
        stats(upB1, downB1, heldB1);
        CHECK(downB1 - downB0 == 2, "the batched call brings back only y and o");
        CHECK(saxpy(1.0f, dx, dO), "launch on o after the batched call");
        const std::vector<float> got = d2h(dO);
        bool ok = true;
        for (int i = 0; i < N && ok; ++i) {
            const float w = want[(size_t)i] * hx[(size_t)i] + hx[(size_t)i] + hx[(size_t)i];
            if (std::fabs(got[(size_t)i] - w) > 1e-5f * (1.0f + std::fabs(w))) {
                std::printf("  batched GEMM: element %d is %g, expected %g\n", i, got[(size_t)i], w);
                ok = false;
            }
        }
        CHECK(ok, "batched GEMM through pointer arrays to GPU-written allocations");
        uint64_t upB2, downB2, heldB2;
        stats(upB2, downB2, heldB2);
        CHECK(same(d2h(dz), wantZ, "z after the batched call"), "z after the batched call");
        uint64_t upB3, downB3, heldB3;
        stats(upB3, downB3, heldB3);
        CHECK(downB3 - downB2 == 1, "z was still on the GPU after the batched call");
        cublasDestroy_v2(bh);
        vgre_free(dC);
        vgre_free(dB);
        vgre_free(dA);
        vgre_free(dO);
    }

    // 6c. A graph — kernel, memset, kernel, D2H copy — replayed: each node syncs what it
    //     touches when it runs on the stream; z, GPU-written and not in the graph, stays
    //     on the GPU through every launch.
    {
        auto& engine = vgre::core::RuntimeEngine::instance();
        uint64_t graph = 0, exec = 0, n1 = 0, n2 = 0, n3 = 0, n4 = 0;
        CHECK(vgre_graphCreate(&graph) == VGRE_SUCCESS, "graph create");
        float a1 = 0.25f, a3 = 1.0f;
        int n = N;
        void* args1[] = {&a1, &dx, &dy, &n};
        void* args3[] = {&a3, &dx, &dy, &n};
        uint8_t types[] = {VGRE_ARG_FLOAT32, VGRE_ARG_POINTER, VGRE_ARG_POINTER, VGRE_ARG_INT32};
        uint32_t grid[3] = {(N + 127) / 128, 1, 1}, block[3] = {128, 1, 1};
        std::vector<float> hb(N, -7.0f);
        CHECK(vgre_graphAddKernelNodeEx(graph, g_saxpy, "mres_saxpy", grid, block, args1, types, 4, nullptr, 0, &n1) ==
                  VGRE_SUCCESS, "kernel node 1");
        std::vector<uint64_t> d1{n1};
        CHECK(engine.graphAddMemsetNode(graph, static_cast<char*>(dy) + 20 * sizeof(float), 0, 10 * sizeof(float),
                                        10 * sizeof(float), 1, 1, d1, n2) == vgre::VGREResult::SUCCESS, "memset node");
        CHECK(vgre_graphAddKernelNodeEx(graph, g_saxpy, "mres_saxpy", grid, block, args3, types, 4, &n2, 1, &n3) ==
                  VGRE_SUCCESS, "kernel node 3");
        CHECK(vgre_graphAddMemcpyNodeEx(graph, hb.data(), dy, kBytes, VGRE_MEMCPY_DEVICE_TO_HOST, &n3, 1, &n4) ==
                  VGRE_SUCCESS, "D2H node");
        CHECK(vgre_graphInstantiate(graph, &exec) == VGRE_SUCCESS, "instantiate");
        // (building a graph syncs everything, like any API call; launching it does not)
        CHECK(saxpy(1.0f, dx, dz), "launch on z before the graph");
        for (int i = 0; i < N; ++i) wantZ[(size_t)i] = hx[(size_t)i] + wantZ[(size_t)i];
        const uint64_t gpu0 = engine.backendKernelGpuLaunchesByName("mres_saxpy");
        for (int rep = 0; rep < 4; ++rep) {
            CHECK(vgre_graphLaunch(exec, 0) == VGRE_SUCCESS, "graph launch");
            CHECK(vgre_synchronize() == VGRE_SUCCESS, "synchronize");
            step(0.25f);
            for (int i = 20; i < 30; ++i) want[(size_t)i] = 0.0f;
            step(1.0f);
            CHECK(same(hb, want, "graph"), "graph result (D2H node)");
        }
        std::printf("graph: %llu kernel nodes on the GPU over 4 launches\n",
                    (unsigned long long)(engine.backendKernelGpuLaunchesByName("mres_saxpy") - gpu0));
        CHECK(engine.backendKernelGpuLaunchesByName("mres_saxpy") - gpu0 == 8, "the graph's kernel nodes ran on the GPU");
        uint64_t upG0, downG0, heldG0;
        stats(upG0, downG0, heldG0);
        CHECK(same(d2h(dz), wantZ, "z after the graph"), "z after the graph");
        uint64_t upG1, downG1, heldG1;
        stats(upG1, downG1, heldG1);
        CHECK(downG1 - downG0 == 1, "z was still on the GPU after the graph launches");
        CHECK(same(d2h(dy), want, "y after the graph"), "y after the graph");
        vgre_graphExecDestroy(exec);
        vgre_graphDestroy(graph);
    }

    // 6d. Two independent H2D copy nodes, which graph fusion merges into one host node after
    //     a few replays, into allocations the GPU last wrote: the copies reach the GPU.
    {
        uint64_t graph = 0, exec = 0, c1 = 0, c2 = 0;
        std::vector<float> lo(N / 2), hi(N / 2);
        CHECK(vgre_graphCreate(&graph) == VGRE_SUCCESS, "graph create");
        CHECK(vgre_graphAddMemcpyNodeEx(graph, dy, lo.data(), lo.size() * sizeof(float), VGRE_MEMCPY_HOST_TO_DEVICE,
                                        nullptr, 0, &c1) == VGRE_SUCCESS, "H2D node 1");
        CHECK(vgre_graphAddMemcpyNodeEx(graph, static_cast<float*>(dz) + N / 2, hi.data(), hi.size() * sizeof(float),
                                        VGRE_MEMCPY_HOST_TO_DEVICE, nullptr, 0, &c2) == VGRE_SUCCESS, "H2D node 2");
        CHECK(vgre_graphInstantiate(graph, &exec) == VGRE_SUCCESS, "instantiate");
        for (int rep = 0; rep < 5; ++rep) {
            CHECK(saxpy(1.0f, dx, dy), "launch on y"); step(1.0f);
            CHECK(saxpy(1.0f, dx, dz), "launch on z");
            for (int i = 0; i < N; ++i) wantZ[(size_t)i] = hx[(size_t)i] + wantZ[(size_t)i];
            for (int i = 0; i < N / 2; ++i) {
                lo[(size_t)i] = (float)(rep * 1000 + i);
                hi[(size_t)i] = (float)(rep * 2000 - i);
                want[(size_t)i] = lo[(size_t)i];
                wantZ[(size_t)(N / 2 + i)] = hi[(size_t)i];
            }
            CHECK(vgre_graphLaunch(exec, 0) == VGRE_SUCCESS, "graph launch");
            CHECK(vgre_synchronize() == VGRE_SUCCESS, "synchronize");
            CHECK(saxpy(0.5f, dx, dy), "launch after the copies"); step(0.5f);
            CHECK(same(d2h(dy), want, "graph H2D into y"), "graph H2D node into y");
            CHECK(same(d2h(dz), wantZ, "graph H2D into z"), "graph H2D node into z");
        }
        vgre_graphExecDestroy(exec);
        vgre_graphDestroy(graph);
    }

    // 7. A Vulkan-tier kernel between Metal launches: each GPU tier's results reach the other.
    if (vulkan) {
        const uint64_t vk0 = eng.backendKernelGpuLaunchesByName("mres_twice_vk");
        for (int round = 0; round < 2; ++round) {
            CHECK(saxpy(0.5f, dx, dy), "Metal launch before Vulkan"); step(0.5f);
            CHECK(unary(g_twiceVk, dy), "Vulkan launch");
            for (float& v : want) v *= 2.0f;
        }
        CHECK(saxpy(1.0f, dx, dy), "Metal launch after Vulkan"); step(1.0f);
        CHECK(same(d2h(dy), want, "Vulkan in between"), "Vulkan tier in between");
        std::printf("Vulkan launches on the GPU: %llu\n",
                    (unsigned long long)(eng.backendKernelGpuLaunchesByName("mres_twice_vk") - vk0));
    }

    // 8. Freed while GPU-written; a new allocation of the same size starts from its own data.
    CHECK(saxpy(1.0f, dx, dy), "launch");
    uint64_t upF, downF, heldBefore, heldAfter;
    stats(upF, downF, heldBefore);
    CHECK(vgre_free(dy) == VGRE_SUCCESS, "free");
    uint64_t downAfterFree;
    stats(upF, downAfterFree, heldAfter);
    CHECK(heldAfter + 1 == heldBefore, "a freed allocation's Metal buffer is released");
    CHECK(downAfterFree == downF, "a freed allocation is not copied back");
    void* dw = nullptr;
    CHECK(vgre_malloc(&dw, kBytes) == VGRE_SUCCESS, "malloc again");
    std::vector<float> hw(N);
    for (int i = 0; i < N; ++i) hw[(size_t)i] = (float)(i % 7) - 1.0f;
    h2d(dw, hw);
    CHECK(saxpy(1.0f, dx, dw), "launch on the new allocation");
    for (int i = 0; i < N; ++i) hw[(size_t)i] = hx[(size_t)i] + hw[(size_t)i];
    CHECK(same(d2h(dw), hw, "new allocation"), "new allocation");

    // 9. Managed memory is never resident: the host reads it directly after a synchronize.
    float* m = nullptr;
    CHECK(vgre_malloc_managed(reinterpret_cast<void**>(&m), kBytes) == VGRE_SUCCESS, "malloc managed");
    uint64_t heldM0, x0, x1;
    stats(x0, x1, heldM0);
    for (int i = 0; i < N; ++i) m[i] = 1.0f;
    CHECK(saxpy(4.0f, dx, m), "launch on managed memory");
    vgre_synchronize();
    bool managedOk = true;
    for (int i = 0; i < N; ++i) managedOk &= m[i] == 4.0f * hx[(size_t)i] + 1.0f;
    CHECK(managedOk, "managed memory read directly after the launch");
    uint64_t heldM1;
    stats(x0, x1, heldM1);
    CHECK(heldM1 == heldM0, "managed memory gets no resident buffer");

    vgre_free(m);
    vgre_free(dw);
    vgre_free(dz);
    vgre_free(dx);
    uint64_t upE, downE, heldE;
    stats(upE, downE, heldE);
    CHECK(heldE == 0, "every resident buffer is released with its allocation");
    vgre_shutdown();
    if (g_fail == 0) std::printf("PASS: Metal-resident device memory follows CUDA's memcpy rule\n");
    return g_fail == 0 ? 0 : 1;
}
