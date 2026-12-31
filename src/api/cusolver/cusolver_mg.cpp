// cuSolverMG on NVIDIA's signatures (cusolverMg.h): dense Cholesky, LU and the Hermitian
// eigensolver on matrices distributed over a 1-D grid of (logical) devices, as documented:
// 1-D column block cyclic, PACKED, the local leading dimension equal to the global row count.
// Column tile t (colBlockSize columns) of the global matrix lives on grid device t mod G, as local
// tile t / G: global (i, j) is array_d_A[(j / T) % G][((j / T) / G * T + j % T) * numRows + i].
// IA / JA (1-based) locate sub(A); the pivots of getrf form a distributed 1 x N array laid out
// like A's columns, holding global 1-based row numbers (ScaLAPACK's convention). Each routine
// gathers sub(A) (and sub(B)) from the devices' memory, runs the in-tree LAPACK
// (la_dense.h / la_eig.h, the same code as cuSolverDN), and writes the result back in place.
// Arguments are checked with NVIDIA's numbering (info = -i, not counting the handle), including
// what the documentation says is not supported (uplo other than lower, TRANS other than N,
// syevd's IA = JA = 1, tile sizes above 512 / 1024), the type combinations it lists, the grid
// agreeing with the handle's DeviceSelect, and lwork against the _bufferSize answer.

#include "vgre/api/library_call.h"
#include "vgre/core/device_residency.h"
#include "vgre/api/cusolver_shim.h"
#include "vgre/api/cuda_interceptor.h"
#include "la_dense.h"
#include "la_eig.h"

#include <algorithm>
#include <complex>
#include <cstdint>
#include <vector>

struct cusolverMgContext {
    std::vector<int> devices;   // DeviceSelect's logical devices
};

namespace {
using vgre_la::idx;
template <class T> using real_t = vgre_la::real_t<T>;

constexpr uint32_t kGridMagic = 0x4d474744u, kDescMagic = 0x4d474d44u;
constexpr int kMaxDevices = 32;

struct MgGrid {
    uint32_t magic = kGridMagic;
    std::vector<int> ids;
    cusolverMgGridMapping_t mapping = CUDALIBMG_GRID_MAPPING_COL_MAJOR;
};
struct MgDesc {
    uint32_t magic = kDescMagic;
    int64_t rows = 0, cols = 0, rowBlock = 0, colBlock = 0;
    cudaDataType type = CUDA_R_64F;
    int G = 0;   // the grid's device count
};

const MgDesc* descOf(cudaLibMgMatrixDesc_t d) {
    const MgDesc* p = static_cast<const MgDesc*>(d);
    return p && p->magic == kDescMagic ? p : nullptr;
}
// the device count of a descriptor, for the residency hooks (0 when it is not one)
long long gridOf(cudaLibMgMatrixDesc_t d) {
    const MgDesc* p = descOf(d);
    return p ? p->G : 0;
}
int deviceCount() {
    int n = 0;
    if (vgre::api::CUDAInterceptor::instance().getDeviceCount(&n) != vgre::api::cudaSuccess) return 0;
    return n;
}
bool knownType(cudaDataType t) { return t == CUDA_R_32F || t == CUDA_R_64F || t == CUDA_C_32F || t == CUDA_C_64F; }
cudaDataType realOf(cudaDataType t) { return t == CUDA_C_32F ? CUDA_R_32F : t == CUDA_C_64F ? CUDA_R_64F : t; }

cusolverStatus_t invalid(int* info, int i) {
    if (info) *info = -i;
    return CUSOLVER_STATUS_INVALID_VALUE;
}

// the address of global (i, j) (0-based) of a distributed matrix
template <class T> T* at(const MgDesc& d, void* const* arr, int64_t i, int64_t j) {
    const int64_t t = j / d.colBlock;
    const int64_t local = (t / d.G) * d.colBlock + j % d.colBlock;
    return static_cast<T*>(arr[t % d.G]) + local * d.rows + i;
}
int* pivotAt(const MgDesc& d, int* const* arr, int64_t j) {
    const int64_t t = j / d.colBlock;
    return arr[t % d.G] + (t / d.G) * d.colBlock + j % d.colBlock;
}
// sub(A) (m x n at IA, JA) to a column-major host matrix, and back
template <class T> std::vector<T> gather(const MgDesc& d, void* const* arr, int64_t ia, int64_t ja, int64_t m, int64_t n) {
    std::vector<T> a(static_cast<size_t>(std::max<int64_t>(1, m * n)));
    for (int64_t j = 0; j < n; ++j)
        for (int64_t i = 0; i < m; ++i) a[static_cast<size_t>(j * m + i)] = *at<T>(d, arr, ia - 1 + i, ja - 1 + j);
    return a;
}
template <class T> void scatter(const MgDesc& d, void* const* arr, int64_t ia, int64_t ja, int64_t m, int64_t n,
                                const std::vector<T>& a) {
    for (int64_t j = 0; j < n; ++j)
        for (int64_t i = 0; i < m; ++i) *at<T>(d, arr, ia - 1 + i, ja - 1 + j) = a[static_cast<size_t>(j * m + i)];
}

// the workspace each device needs (elements): one tile column of the matrix
int64_t need(const MgDesc& d) { return std::max<int64_t>(1, d.rows * d.colBlock); }

// the checks of one distributed operand: descriptor (as made by CreateMatrixDesc, on a grid
// of the handle's size, tiles at most maxTile wide), sub(A) inside the global matrix, the
// pointer array present. Returns the failing argument (its number) or 0.
int operandBad(cusolverMgHandle_t h, void* const* arr, int64_t ia, int64_t ja, int64_t m, int64_t n, cudaLibMgMatrixDesc_t desc,
               int nArr, int nIa, int nJa, int nDesc, int64_t maxTile) {
    const MgDesc* d = descOf(desc);
    if (!d || d->G != static_cast<int>(h->devices.size()) || d->colBlock > maxTile) return nDesc;
    if (ia < 1 || ia - 1 + m > d->rows) return nIa;
    if (ja < 1 || ja - 1 + n > d->cols) return nJa;
    if (!arr && m > 0 && n > 0) return nArr;
    return 0;
}

// ── Cholesky ────────────────────────────────────────────────────────────────
// potrf (which = 0), potri (1): uplo N A IA JA descrA computeType work lwork info
template <class T> cusolverStatus_t cholOne(cusolverMgHandle_t h, int which, int64_t n, void** A, int ia, int ja,
                                            const MgDesc& d, void** work, int64_t lwork, int* info) {
    if (lwork < need(d)) return invalid(info, 9);
    if (!work) return invalid(info, 8);
    (void)h;
    std::vector<T> a = gather<T>(d, A, ia, ja, n, n);
    const idx r = which == 0 ? vgre_la::potrf(true, n, a.data(), std::max<idx>(1, n)) : vgre_la::potri(true, n, a.data(), std::max<idx>(1, n));
    scatter(d, A, ia, ja, n, n, a);
    if (info) *info = static_cast<int>(r);
    return CUSOLVER_STATUS_SUCCESS;
}
cusolverStatus_t chol(cusolverMgHandle_t h, int which, cublasFillMode_t uplo, int n, void** A, int ia, int ja,
                      cudaLibMgMatrixDesc_t descrA, cudaDataType computeType, void** work, int64_t lwork, int* info) {
    if (!h) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (uplo != CUBLAS_FILL_MODE_LOWER) return invalid(info, 1);
    if (n < 0) return invalid(info, 2);
    if (const int bad = operandBad(h, A, ia, ja, n, n, descrA, 3, 4, 5, 6, INT64_MAX)) return invalid(info, bad);
    const MgDesc& d = *descOf(descrA);
    if (computeType != d.type) return invalid(info, 7);
    switch (d.type) {
    case CUDA_R_32F: return cholOne<float>(h, which, n, A, ia, ja, d, work, lwork, info);
    case CUDA_R_64F: return cholOne<double>(h, which, n, A, ia, ja, d, work, lwork, info);
    case CUDA_C_32F: return cholOne<std::complex<float>>(h, which, n, A, ia, ja, d, work, lwork, info);
    default: return cholOne<std::complex<double>>(h, which, n, A, ia, ja, d, work, lwork, info);
    }
}
cusolverStatus_t cholSize(cusolverMgHandle_t h, cublasFillMode_t uplo, int n, void** A, int ia, int ja,
                          cudaLibMgMatrixDesc_t descrA, cudaDataType computeType, int64_t* lwork) {
    if (!h) return CUSOLVER_STATUS_NOT_INITIALIZED;
    void* none[kMaxDevices] = {};
    if (uplo != CUBLAS_FILL_MODE_LOWER || n < 0 || !lwork || operandBad(h, A ? A : none, ia, ja, n, n, descrA, 3, 4, 5, 6, INT64_MAX) ||
        computeType != descOf(descrA)->type)
        return CUSOLVER_STATUS_INVALID_VALUE;
    *lwork = need(*descOf(descrA));
    return CUSOLVER_STATUS_SUCCESS;
}

// potrs: uplo n nrhs A IA JA descrA B IB JB descrB computeType work lwork info
template <class T> cusolverStatus_t potrsOne(int64_t n, int64_t nrhs, void** A, int ia, int ja, const MgDesc& da, void** B,
                                             int ib, int jb, const MgDesc& db, int* info) {
    const std::vector<T> a = gather<T>(da, A, ia, ja, n, n);
    std::vector<T> b = gather<T>(db, B, ib, jb, n, nrhs);
    vgre_la::potrs(true, n, nrhs, a.data(), std::max<idx>(1, n), b.data(), std::max<idx>(1, n));
    scatter(db, B, ib, jb, n, nrhs, b);
    if (info) *info = 0;
    return CUSOLVER_STATUS_SUCCESS;
}
int potrsBad(cusolverMgHandle_t h, cublasFillMode_t uplo, int n, int nrhs, void** A, int ia, int ja, cudaLibMgMatrixDesc_t descrA,
             void** B, int ib, int jb, cudaLibMgMatrixDesc_t descrB, cudaDataType computeType) {
    if (uplo != CUBLAS_FILL_MODE_LOWER) return 1;
    if (n < 0) return 2;
    if (nrhs < 0) return 3;
    if (const int bad = operandBad(h, A, ia, ja, n, n, descrA, 4, 5, 6, 7, INT64_MAX)) return bad;
    if (const int bad = operandBad(h, B, ib, jb, n, nrhs, descrB, 8, 9, 10, 11, INT64_MAX)) return bad;
    if (descOf(descrB)->type != descOf(descrA)->type || computeType != descOf(descrA)->type) return 12;
    return 0;
}

// ── LU ──────────────────────────────────────────────────────────────────────
// getrf: M N A IA JA descrA IPIV computeType work lwork info
template <class T> cusolverStatus_t getrfOne(int64_t m, int64_t n, void** A, int ia, int ja, const MgDesc& d, int** ipiv,
                                             int* info) {
    std::vector<T> a = gather<T>(d, A, ia, ja, m, n);
    const int64_t mn = std::min(m, n);
    std::vector<int> p(static_cast<size_t>(std::max<int64_t>(1, mn)));
    const idx r = vgre_la::getrf(m, n, a.data(), std::max<idx>(1, m), ipiv ? p.data() : static_cast<int*>(nullptr));
    scatter(d, A, ia, ja, m, n, a);
    if (ipiv)
        for (int64_t j = 0; j < mn; ++j) *pivotAt(d, ipiv, ja - 1 + j) = ia - 1 + p[static_cast<size_t>(j)];
    if (info) *info = static_cast<int>(r);
    return CUSOLVER_STATUS_SUCCESS;
}
int getrfBad(cusolverMgHandle_t h, int m, int n, void** A, int ia, int ja, cudaLibMgMatrixDesc_t descrA, cudaDataType computeType) {
    if (m < 0) return 1;
    if (n < 0) return 2;
    if (const int bad = operandBad(h, A, ia, ja, m, n, descrA, 3, 4, 5, 6, 512)) return bad;
    if (computeType != descOf(descrA)->type) return 8;
    return 0;
}

// getrs: TRANS N NRHS A IA JA descrA IPIV B IB JB descrB computeType work lwork info
template <class T> cusolverStatus_t getrsOne(int64_t n, int64_t nrhs, void** A, int ia, int ja, const MgDesc& da, int** ipiv,
                                             void** B, int ib, int jb, const MgDesc& db, int* info) {
    const std::vector<T> a = gather<T>(da, A, ia, ja, n, n);
    std::vector<T> b = gather<T>(db, B, ib, jb, n, nrhs);
    std::vector<int> p;
    if (ipiv) {
        p.resize(static_cast<size_t>(std::max<int64_t>(1, n)));
        for (int64_t j = 0; j < n; ++j) p[static_cast<size_t>(j)] = *pivotAt(da, ipiv, ja - 1 + j) - (ia - 1);
    }
    vgre_la::getrs(0, n, nrhs, a.data(), std::max<idx>(1, n), ipiv ? p.data() : static_cast<int*>(nullptr), b.data(),
                   std::max<idx>(1, n));
    scatter(db, B, ib, jb, n, nrhs, b);
    if (info) *info = 0;
    return CUSOLVER_STATUS_SUCCESS;
}
int getrsBad(cusolverMgHandle_t h, cublasOperation_t trans, int n, int nrhs, void** A, int ia, int ja, cudaLibMgMatrixDesc_t descrA,
             int** ipiv, void** B, int ib, int jb, cudaLibMgMatrixDesc_t descrB, cudaDataType computeType) {
    if (trans != CUBLAS_OP_N) return 1;
    if (n < 0) return 2;
    if (nrhs < 0) return 3;
    if (const int bad = operandBad(h, A, ia, ja, n, n, descrA, 4, 5, 6, 7, 512)) return bad;
    if (ipiv) {   // the pivots must be getrf's: global rows of sub(A)
        const MgDesc& d = *descOf(descrA);
        for (int64_t j = 0; j < n; ++j) {
            const int v = *pivotAt(d, ipiv, ja - 1 + j);
            if (v < ia + j || v > ia - 1 + n) return 8;
        }
    }
    if (const int bad = operandBad(h, B, ib, jb, n, nrhs, descrB, 9, 10, 11, 12, INT64_MAX)) return bad;
    if (descOf(descrB)->type != descOf(descrA)->type || computeType != descOf(descrA)->type) return 13;
    return 0;
}

// ── syevd ───────────────────────────────────────────────────────────────────
// jobz uplo N A IA JA descrA W dataTypeW computeType work lwork info
template <class T> cusolverStatus_t syevdOne(cusolverEigMode_t jobz, int64_t n, void** A, const MgDesc& d, void* W, int* info) {
    std::vector<T> a = gather<T>(d, A, 1, 1, n, n);
    const idx r = vgre_la::syevd(jobz == CUSOLVER_EIG_MODE_VECTOR, true, n, a.data(), std::max<idx>(1, n), static_cast<real_t<T>*>(W));
    scatter(d, A, 1, 1, n, n, a);
    if (info) *info = static_cast<int>(r);
    return CUSOLVER_STATUS_SUCCESS;
}
int syevdBad(cusolverMgHandle_t h, cusolverEigMode_t jobz, cublasFillMode_t uplo, int n, void** A, int ia, int ja,
             cudaLibMgMatrixDesc_t descrA, void* W, cudaDataType dataTypeW, cudaDataType computeType) {
    if (jobz != CUSOLVER_EIG_MODE_NOVECTOR && jobz != CUSOLVER_EIG_MODE_VECTOR) return 1;
    if (uplo != CUBLAS_FILL_MODE_LOWER) return 2;
    if (n < 0) return 3;
    if (ia != 1) return 5;
    if (ja != 1) return 6;
    if (const int bad = operandBad(h, A, ia, ja, n, n, descrA, 4, 5, 6, 7, 1024)) return bad;
    if (!W && n > 0) return 8;
    if (dataTypeW != realOf(descOf(descrA)->type)) return 9;
    if (computeType != descOf(descrA)->type) return 10;
    return 0;
}
}  // namespace

extern "C" {

cusolverStatus_t cusolverMgCreate(cusolverMgHandle_t* handle) {
    VGRE_HOST_ACCESS();
    if (!handle) return CUSOLVER_STATUS_INVALID_VALUE;
    *handle = new cusolverMgContext();
    return CUSOLVER_STATUS_SUCCESS;
}

cusolverStatus_t cusolverMgDestroy(cusolverMgHandle_t handle) {
    VGRE_HOST_ACCESS();
    if (!handle) return CUSOLVER_STATUS_NOT_INITIALIZED;
    delete handle;
    return CUSOLVER_STATUS_SUCCESS;
}

// logical devices: a physical device may repeat
cusolverStatus_t cusolverMgDeviceSelect(cusolverMgHandle_t handle, int nbDevices, int* deviceId) {
    VGRE_HOST_ARGS(deviceId);
    if (!handle) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (nbDevices <= 0 || nbDevices > kMaxDevices || !deviceId) return CUSOLVER_STATUS_INVALID_VALUE;
    const int count = deviceCount();
    for (int i = 0; i < nbDevices; ++i)
        if (deviceId[i] < 0 || deviceId[i] >= count) return CUSOLVER_STATUS_INVALID_VALUE;
    handle->devices.assign(deviceId, deviceId + nbDevices);
    return CUSOLVER_STATUS_SUCCESS;
}

cusolverStatus_t cusolverMgCreateDeviceGrid(cudaLibMgGrid_t* grid, int32_t numRowDevices, int32_t numColDevices,
                                            const int32_t* deviceId, cusolverMgGridMapping_t mapping) {
    VGRE_HOST_ACCESS();
    if (!grid || numRowDevices != 1 || numColDevices <= 0 || numColDevices > kMaxDevices || !deviceId)
        return CUSOLVER_STATUS_INVALID_VALUE;
    if (mapping != CUDALIBMG_GRID_MAPPING_ROW_MAJOR && mapping != CUDALIBMG_GRID_MAPPING_COL_MAJOR)
        return CUSOLVER_STATUS_INVALID_VALUE;
    const int count = deviceCount();
    for (int i = 0; i < numColDevices; ++i)
        if (deviceId[i] < 0 || deviceId[i] >= count) return CUSOLVER_STATUS_INVALID_VALUE;
    MgGrid* g = new MgGrid();
    g->ids.assign(deviceId, deviceId + numColDevices);
    g->mapping = mapping;
    *grid = g;
    return CUSOLVER_STATUS_SUCCESS;
}

cusolverStatus_t cusolverMgDestroyGrid(cudaLibMgGrid_t grid) {
    VGRE_HOST_ACCESS();
    MgGrid* g = static_cast<MgGrid*>(grid);
    if (!g || g->magic != kGridMagic) return CUSOLVER_STATUS_INVALID_VALUE;
    g->magic = 0;
    delete g;
    return CUSOLVER_STATUS_SUCCESS;
}

cusolverStatus_t cusolverMgCreateMatrixDesc(cudaLibMgMatrixDesc_t* desc, int64_t numRows, int64_t numCols, int64_t rowBlockSize,
                                            int64_t colBlockSize, cudaDataType dataType, const cudaLibMgGrid_t grid) {
    VGRE_HOST_ACCESS();
    const MgGrid* g = static_cast<const MgGrid*>(grid);
    if (!desc || !g || g->magic != kGridMagic) return CUSOLVER_STATUS_INVALID_VALUE;
    if (numRows < 0 || numCols < 0 || rowBlockSize < 0 || colBlockSize <= 0 || numRows != rowBlockSize || !knownType(dataType))
        return CUSOLVER_STATUS_INVALID_VALUE;
    MgDesc* d = new MgDesc();
    d->rows = numRows;
    d->cols = numCols;
    d->rowBlock = rowBlockSize;
    d->colBlock = colBlockSize;
    d->type = dataType;
    d->G = static_cast<int>(g->ids.size());
    *desc = d;
    return CUSOLVER_STATUS_SUCCESS;
}

cusolverStatus_t cusolverMgDestroyMatrixDesc(cudaLibMgMatrixDesc_t desc) {
    VGRE_HOST_ACCESS();
    MgDesc* d = static_cast<MgDesc*>(desc);
    if (!d || d->magic != kDescMagic) return CUSOLVER_STATUS_INVALID_VALUE;
    d->magic = 0;
    delete d;
    return CUSOLVER_STATUS_SUCCESS;
}

cusolverStatus_t cusolverMgPotrf_bufferSize(cusolverMgHandle_t handle, cublasFillMode_t uplo, int N, void** array_d_A, int IA,
                                            int JA, cudaLibMgMatrixDesc_t descrA, cudaDataType computeType, int64_t* lwork) {
    VGRE_HOST_ARGS(VGRE_PTR_ARRAY(array_d_A, 0), lwork);   // sizes only: no operand memory is read
    return cholSize(handle, uplo, N, array_d_A, IA, JA, descrA, computeType, lwork);
}

cusolverStatus_t cusolverMgPotrf(cusolverMgHandle_t handle, cublasFillMode_t uplo, int N, void** array_d_A, int IA, int JA,
                                 cudaLibMgMatrixDesc_t descrA, cudaDataType computeType, void** array_d_work, int64_t lwork,
                                 int* h_info) {
    VGRE_LIBRARY_TURN(nullptr, CUSOLVER_STATUS_INTERNAL_ERROR);
    VGRE_HOST_ARGS(VGRE_PTR_ARRAY(array_d_A, gridOf(descrA)), VGRE_PTR_ARRAY(array_d_work, gridOf(descrA)), h_info);
    return chol(handle, 0, uplo, N, array_d_A, IA, JA, descrA, computeType, array_d_work, lwork, h_info);
}

cusolverStatus_t cusolverMgPotri_bufferSize(cusolverMgHandle_t handle, cublasFillMode_t uplo, int N, void** array_d_A, int IA,
                                            int JA, cudaLibMgMatrixDesc_t descrA, cudaDataType computeType, int64_t* lwork) {
    VGRE_HOST_ARGS(VGRE_PTR_ARRAY(array_d_A, 0), lwork);   // sizes only: no operand memory is read
    return cholSize(handle, uplo, N, array_d_A, IA, JA, descrA, computeType, lwork);
}

// the inverse's lower triangle from potrf's factor
cusolverStatus_t cusolverMgPotri(cusolverMgHandle_t handle, cublasFillMode_t uplo, int N, void** array_d_A, int IA, int JA,
                                 cudaLibMgMatrixDesc_t descrA, cudaDataType computeType, void** array_d_work, int64_t lwork,
                                 int* h_info) {
    VGRE_LIBRARY_TURN(nullptr, CUSOLVER_STATUS_INTERNAL_ERROR);
    VGRE_HOST_ARGS(VGRE_PTR_ARRAY(array_d_A, gridOf(descrA)), VGRE_PTR_ARRAY(array_d_work, gridOf(descrA)), h_info);
    return chol(handle, 1, uplo, N, array_d_A, IA, JA, descrA, computeType, array_d_work, lwork, h_info);
}

cusolverStatus_t cusolverMgPotrs_bufferSize(cusolverMgHandle_t handle, cublasFillMode_t uplo, int n, int nrhs, void** array_d_A,
                                            int IA, int JA, cudaLibMgMatrixDesc_t descrA, void** array_d_B, int IB, int JB,
                                            cudaLibMgMatrixDesc_t descrB, cudaDataType computeType, int64_t* lwork) {
    VGRE_HOST_ARGS(VGRE_PTR_ARRAY(array_d_A, 0), VGRE_PTR_ARRAY(array_d_B, 0), lwork);   // sizes only: no operand memory is read
    if (!handle) return CUSOLVER_STATUS_NOT_INITIALIZED;
    void* none[kMaxDevices] = {};
    if (!lwork || potrsBad(handle, uplo, n, nrhs, array_d_A ? array_d_A : none, IA, JA, descrA, array_d_B ? array_d_B : none, IB,
                           JB, descrB, computeType))
        return CUSOLVER_STATUS_INVALID_VALUE;
    *lwork = need(*descOf(descrA));
    return CUSOLVER_STATUS_SUCCESS;
}

cusolverStatus_t cusolverMgPotrs(cusolverMgHandle_t handle, cublasFillMode_t uplo, int n, int nrhs, void** array_d_A, int IA,
                                 int JA, cudaLibMgMatrixDesc_t descrA, void** array_d_B, int IB, int JB,
                                 cudaLibMgMatrixDesc_t descrB, cudaDataType computeType, void** array_d_work, int64_t lwork,
                                 int* h_info) {
    VGRE_LIBRARY_TURN(nullptr, CUSOLVER_STATUS_INTERNAL_ERROR);
    VGRE_HOST_ARGS(VGRE_PTR_ARRAY(array_d_A, gridOf(descrA)), VGRE_PTR_ARRAY(array_d_B, gridOf(descrB)),
                   VGRE_PTR_ARRAY(array_d_work, gridOf(descrA)), h_info);
    if (!handle) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (const int bad = potrsBad(handle, uplo, n, nrhs, array_d_A, IA, JA, descrA, array_d_B, IB, JB, descrB, computeType))
        return invalid(h_info, bad);
    const MgDesc &da = *descOf(descrA), &db = *descOf(descrB);
    if (lwork < need(da)) return invalid(h_info, 14);
    if (!array_d_work) return invalid(h_info, 13);
    switch (da.type) {
    case CUDA_R_32F: return potrsOne<float>(n, nrhs, array_d_A, IA, JA, da, array_d_B, IB, JB, db, h_info);
    case CUDA_R_64F: return potrsOne<double>(n, nrhs, array_d_A, IA, JA, da, array_d_B, IB, JB, db, h_info);
    case CUDA_C_32F: return potrsOne<std::complex<float>>(n, nrhs, array_d_A, IA, JA, da, array_d_B, IB, JB, db, h_info);
    default: return potrsOne<std::complex<double>>(n, nrhs, array_d_A, IA, JA, da, array_d_B, IB, JB, db, h_info);
    }
}

cusolverStatus_t cusolverMgGetrf_bufferSize(cusolverMgHandle_t handle, int M, int N, void** array_d_A, int IA, int JA,
                                            cudaLibMgMatrixDesc_t descrA, int** array_d_IPIV, cudaDataType computeType,
                                            int64_t* lwork) {
    VGRE_HOST_ARGS(VGRE_PTR_ARRAY(array_d_A, 0), VGRE_PTR_ARRAY(array_d_IPIV, 0), lwork);   // sizes only: no operand memory is read
    if (!handle) return CUSOLVER_STATUS_NOT_INITIALIZED;
    void* none[kMaxDevices] = {};
    if (!lwork || getrfBad(handle, M, N, array_d_A ? array_d_A : none, IA, JA, descrA, computeType))
        return CUSOLVER_STATUS_INVALID_VALUE;
    *lwork = need(*descOf(descrA));
    return CUSOLVER_STATUS_SUCCESS;
}

// P A = L U; IPIV NULL: no pivoting
cusolverStatus_t cusolverMgGetrf(cusolverMgHandle_t handle, int M, int N, void** array_d_A, int IA, int JA,
                                 cudaLibMgMatrixDesc_t descrA, int** array_d_IPIV, cudaDataType computeType,
                                 void** array_d_work, int64_t lwork, int* info) {
    VGRE_HOST_ARGS(VGRE_PTR_ARRAY(array_d_A, gridOf(descrA)), VGRE_PTR_ARRAY(array_d_IPIV, gridOf(descrA)),
                   VGRE_PTR_ARRAY(array_d_work, gridOf(descrA)), info);
    if (!handle) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (const int bad = getrfBad(handle, M, N, array_d_A, IA, JA, descrA, computeType)) return invalid(info, bad);
    const MgDesc& d = *descOf(descrA);
    if (lwork < need(d)) return invalid(info, 10);
    if (!array_d_work) return invalid(info, 9);
    switch (d.type) {
    case CUDA_R_32F: return getrfOne<float>(M, N, array_d_A, IA, JA, d, array_d_IPIV, info);
    case CUDA_R_64F: return getrfOne<double>(M, N, array_d_A, IA, JA, d, array_d_IPIV, info);
    case CUDA_C_32F: return getrfOne<std::complex<float>>(M, N, array_d_A, IA, JA, d, array_d_IPIV, info);
    default: return getrfOne<std::complex<double>>(M, N, array_d_A, IA, JA, d, array_d_IPIV, info);
    }
}

cusolverStatus_t cusolverMgGetrs_bufferSize(cusolverMgHandle_t handle, cublasOperation_t TRANS, int N, int NRHS,
                                            void** array_d_A, int IA, int JA, cudaLibMgMatrixDesc_t descrA, int** array_d_IPIV,
                                            void** array_d_B, int IB, int JB, cudaLibMgMatrixDesc_t descrB,
                                            cudaDataType computeType, int64_t* lwork) {
    VGRE_HOST_ARGS(VGRE_PTR_ARRAY(array_d_A, 0), VGRE_PTR_ARRAY(array_d_IPIV, 0), VGRE_PTR_ARRAY(array_d_B, 0), lwork);   // sizes only: no operand memory is read
    if (!handle) return CUSOLVER_STATUS_NOT_INITIALIZED;
    void* none[kMaxDevices] = {};
    if (!lwork || getrsBad(handle, TRANS, N, NRHS, array_d_A ? array_d_A : none, IA, JA, descrA, nullptr,
                           array_d_B ? array_d_B : none, IB, JB, descrB, computeType))
        return CUSOLVER_STATUS_INVALID_VALUE;
    *lwork = need(*descOf(descrA));
    return CUSOLVER_STATUS_SUCCESS;
}

cusolverStatus_t cusolverMgGetrs(cusolverMgHandle_t handle, cublasOperation_t TRANS, int N, int NRHS, void** array_d_A, int IA,
                                 int JA, cudaLibMgMatrixDesc_t descrA, int** array_d_IPIV, void** array_d_B, int IB, int JB,
                                 cudaLibMgMatrixDesc_t descrB, cudaDataType computeType, void** array_d_work, int64_t lwork,
                                 int* info) {
    VGRE_HOST_ARGS(VGRE_PTR_ARRAY(array_d_A, gridOf(descrA)), VGRE_PTR_ARRAY(array_d_IPIV, gridOf(descrA)),
                   VGRE_PTR_ARRAY(array_d_B, gridOf(descrB)), VGRE_PTR_ARRAY(array_d_work, gridOf(descrA)), info);
    if (!handle) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (const int bad = getrsBad(handle, TRANS, N, NRHS, array_d_A, IA, JA, descrA, array_d_IPIV, array_d_B, IB, JB, descrB,
                                 computeType))
        return invalid(info, bad);
    const MgDesc &da = *descOf(descrA), &db = *descOf(descrB);
    if (lwork < need(da)) return invalid(info, 15);
    if (!array_d_work) return invalid(info, 14);
    switch (da.type) {
    case CUDA_R_32F: return getrsOne<float>(N, NRHS, array_d_A, IA, JA, da, array_d_IPIV, array_d_B, IB, JB, db, info);
    case CUDA_R_64F: return getrsOne<double>(N, NRHS, array_d_A, IA, JA, da, array_d_IPIV, array_d_B, IB, JB, db, info);
    case CUDA_C_32F: return getrsOne<std::complex<float>>(N, NRHS, array_d_A, IA, JA, da, array_d_IPIV, array_d_B, IB, JB, db, info);
    default: return getrsOne<std::complex<double>>(N, NRHS, array_d_A, IA, JA, da, array_d_IPIV, array_d_B, IB, JB, db, info);
    }
}

cusolverStatus_t cusolverMgSyevd_bufferSize(cusolverMgHandle_t handle, cusolverEigMode_t jobz, cublasFillMode_t uplo, int N,
                                            void** array_d_A, int IA, int JA, cudaLibMgMatrixDesc_t descrA, void* W,
                                            cudaDataType dataTypeW, cudaDataType computeType, int64_t* lwork) {
    VGRE_HOST_ARGS(VGRE_PTR_ARRAY(array_d_A, 0), W, lwork);   // sizes only: A is not read (W is host memory)
    if (!handle) return CUSOLVER_STATUS_NOT_INITIALIZED;
    void* none[kMaxDevices] = {};
    double w0 = 0;
    if (!lwork || syevdBad(handle, jobz, uplo, N, array_d_A ? array_d_A : none, IA, JA, descrA, &w0, dataTypeW, computeType))
        return CUSOLVER_STATUS_INVALID_VALUE;
    *lwork = need(*descOf(descrA));
    return CUSOLVER_STATUS_SUCCESS;
}

// eigenvalues ascending into the host vector W, eigenvectors into A (jobz = VECTOR)
cusolverStatus_t cusolverMgSyevd(cusolverMgHandle_t handle, cusolverEigMode_t jobz, cublasFillMode_t uplo, int N,
                                 void** array_d_A, int IA, int JA, cudaLibMgMatrixDesc_t descrA, void* W,
                                 cudaDataType dataTypeW, cudaDataType computeType, void** array_d_work, int64_t lwork,
                                 int* info) {
    VGRE_LIBRARY_TURN(nullptr, CUSOLVER_STATUS_INTERNAL_ERROR);
    VGRE_HOST_ARGS(VGRE_PTR_ARRAY(array_d_A, gridOf(descrA)), W, VGRE_PTR_ARRAY(array_d_work, gridOf(descrA)), info);
    if (!handle) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (const int bad = syevdBad(handle, jobz, uplo, N, array_d_A, IA, JA, descrA, W, dataTypeW, computeType))
        return invalid(info, bad);
    const MgDesc& d = *descOf(descrA);
    if (lwork < need(d)) return invalid(info, 12);
    if (!array_d_work) return invalid(info, 11);
    switch (d.type) {
    case CUDA_R_32F: return syevdOne<float>(jobz, N, array_d_A, d, W, info);
    case CUDA_R_64F: return syevdOne<double>(jobz, N, array_d_A, d, W, info);
    case CUDA_C_32F: return syevdOne<std::complex<float>>(jobz, N, array_d_A, d, W, info);
    default: return syevdOne<std::complex<double>>(jobz, N, array_d_A, d, W, info);
    }
}

}  // extern "C"
