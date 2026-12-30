// cuSPARSE's management API (handle, stream, pointer mode, version, properties, error names,
// the logger), the legacy matrix descriptor, and the generic API's vector and matrix
// descriptors with their getters and setters — on NVIDIA's signatures (cusparse.h).

#include "cusparse_internal.h"
#include "cusparse_log.h"

#include <cstdlib>
#include <new>

using namespace vgre_sps;

extern "C" {

// ── management ──────────────────────────────────────────────────────────────
cusparseStatus_t cusparseCreate(cusparseHandle_t* handle) {
    VGRE_HOST_ACCESS();
    if (!handle) return traced("cusparseCreate", kBad);
    *handle = new (std::nothrow) cusparseContext();
    return traced("cusparseCreate", *handle ? kOk : CUSPARSE_STATUS_ALLOC_FAILED);
}
cusparseStatus_t cusparseDestroy(cusparseHandle_t handle) {
    VGRE_HOST_ACCESS();
    if (!handle) return traced("cusparseDestroy", kNoInit);
    delete handle;
    return traced("cusparseDestroy", kOk);
}
cusparseStatus_t cusparseGetVersion(cusparseHandle_t handle, int* version) {
    VGRE_HOST_ARGS(version);
    if (!handle) return kNoInit;
    if (!version) return kBad;
    *version = CUSPARSE_VERSION;
    return kOk;
}
cusparseStatus_t cusparseGetProperty(libraryPropertyType type, int* value) {
    VGRE_HOST_ARGS(value);
    if (!value) return kBad;
    switch (type) {
    case MAJOR_VERSION: *value = CUSPARSE_VER_MAJOR; return kOk;
    case MINOR_VERSION: *value = CUSPARSE_VER_MINOR; return kOk;
    case PATCH_LEVEL: *value = CUSPARSE_VER_PATCH; return kOk;
    default: return kBad;
    }
}
const char* cusparseGetErrorName(cusparseStatus_t status) {
    VGRE_HOST_ACCESS();
    switch (status) {
    case CUSPARSE_STATUS_SUCCESS: return "CUSPARSE_STATUS_SUCCESS";
    case CUSPARSE_STATUS_NOT_INITIALIZED: return "CUSPARSE_STATUS_NOT_INITIALIZED";
    case CUSPARSE_STATUS_ALLOC_FAILED: return "CUSPARSE_STATUS_ALLOC_FAILED";
    case CUSPARSE_STATUS_INVALID_VALUE: return "CUSPARSE_STATUS_INVALID_VALUE";
    case CUSPARSE_STATUS_ARCH_MISMATCH: return "CUSPARSE_STATUS_ARCH_MISMATCH";
    case CUSPARSE_STATUS_MAPPING_ERROR: return "CUSPARSE_STATUS_MAPPING_ERROR";
    case CUSPARSE_STATUS_EXECUTION_FAILED: return "CUSPARSE_STATUS_EXECUTION_FAILED";
    case CUSPARSE_STATUS_INTERNAL_ERROR: return "CUSPARSE_STATUS_INTERNAL_ERROR";
    case CUSPARSE_STATUS_MATRIX_TYPE_NOT_SUPPORTED: return "CUSPARSE_STATUS_MATRIX_TYPE_NOT_SUPPORTED";
    case CUSPARSE_STATUS_ZERO_PIVOT: return "CUSPARSE_STATUS_ZERO_PIVOT";
    case CUSPARSE_STATUS_NOT_SUPPORTED: return "CUSPARSE_STATUS_NOT_SUPPORTED";
    case CUSPARSE_STATUS_INSUFFICIENT_RESOURCES: return "CUSPARSE_STATUS_INSUFFICIENT_RESOURCES";
    default: return "unrecognized error code";
    }
}
const char* cusparseGetErrorString(cusparseStatus_t status) {
    VGRE_HOST_ACCESS();
    switch (status) {
    case CUSPARSE_STATUS_SUCCESS: return "success";
    case CUSPARSE_STATUS_NOT_INITIALIZED: return "initialization error";
    case CUSPARSE_STATUS_ALLOC_FAILED: return "out of memory";
    case CUSPARSE_STATUS_INVALID_VALUE: return "invalid value";
    case CUSPARSE_STATUS_ARCH_MISMATCH: return "architecture mismatch";
    case CUSPARSE_STATUS_MAPPING_ERROR: return "mapping error";
    case CUSPARSE_STATUS_EXECUTION_FAILED: return "execution failed";
    case CUSPARSE_STATUS_INTERNAL_ERROR: return "internal operation failed";
    case CUSPARSE_STATUS_MATRIX_TYPE_NOT_SUPPORTED: return "matrix type not supported";
    case CUSPARSE_STATUS_ZERO_PIVOT: return "zero pivot";
    case CUSPARSE_STATUS_NOT_SUPPORTED: return "operation not supported";
    case CUSPARSE_STATUS_INSUFFICIENT_RESOURCES: return "insufficient resources";
    default: return "unrecognized error code";
    }
}
cusparseStatus_t cusparseSetStream(cusparseHandle_t handle, cudaStream_t streamId) {
    VGRE_HOST_ACCESS();
    if (!handle) return kNoInit;
    handle->stream = streamId;
    return kOk;
}
cusparseStatus_t cusparseGetStream(cusparseHandle_t handle, cudaStream_t* streamId) {
    VGRE_HOST_ACCESS();
    if (!handle) return kNoInit;
    if (!streamId) return kBad;
    *streamId = handle->stream;
    return kOk;
}
cusparseStatus_t cusparseGetPointerMode(cusparseHandle_t handle, cusparsePointerMode_t* mode) {
    VGRE_HOST_ACCESS();
    if (!handle) return kNoInit;
    if (!mode) return kBad;
    *mode = handle->pointerMode;
    return kOk;
}
cusparseStatus_t cusparseSetPointerMode(cusparseHandle_t handle, cusparsePointerMode_t mode) {
    VGRE_HOST_ACCESS();
    if (!handle) return kNoInit;
    if (mode != CUSPARSE_POINTER_MODE_HOST && mode != CUSPARSE_POINTER_MODE_DEVICE) return kBad;
    handle->pointerMode = mode;
    return kOk;
}

// ── logger ──────────────────────────────────────────────────────────────────
cusparseStatus_t cusparseLoggerSetCallback(cusparseLoggerCallback_t callback) {
    VGRE_HOST_ACCESS();
    loggerSetCallback(callback);
    return kOk;
}
cusparseStatus_t cusparseLoggerSetFile(FILE* file) {
    VGRE_HOST_ARGS(file);
    loggerSetFile(file);
    return kOk;
}
cusparseStatus_t cusparseLoggerOpenFile(const char* logFile) {
    VGRE_HOST_ARGS(logFile);
    if (!logFile) return kBad;
    return loggerOpenFile(logFile) ? kOk : kBad;
}
cusparseStatus_t cusparseLoggerSetLevel(int level) {
    VGRE_HOST_ACCESS();
    if (level < 0 || level > 5) return kBad;
    loggerSetMask(level <= 0 ? 0 : (1 << level) - 1);
    return kOk;
}
cusparseStatus_t cusparseLoggerSetMask(int mask) {
    VGRE_HOST_ACCESS();
    if (mask < 0 || mask > 31) return kBad;
    loggerSetMask(mask);
    return kOk;
}
cusparseStatus_t cusparseLoggerForceDisable(void) {
    VGRE_HOST_ACCESS();
    loggerDisable();
    return kOk;
}

// ── legacy matrix descriptor ────────────────────────────────────────────────
cusparseStatus_t cusparseCreateMatDescr(cusparseMatDescr_t* descrA) {
    VGRE_HOST_ACCESS();
    if (!descrA) return kBad;
    *descrA = new (std::nothrow) cusparseMatDescr();
    return *descrA ? kOk : CUSPARSE_STATUS_ALLOC_FAILED;
}
cusparseStatus_t cusparseDestroyMatDescr(cusparseMatDescr_t descrA) {
    VGRE_HOST_ACCESS();
    if (!descrA) return kBad;
    delete descrA;
    return kOk;
}
cusparseStatus_t cusparseSetMatType(cusparseMatDescr_t descrA, cusparseMatrixType_t type) {
    VGRE_HOST_ACCESS();
    if (!descrA || type < CUSPARSE_MATRIX_TYPE_GENERAL || type > CUSPARSE_MATRIX_TYPE_TRIANGULAR) return kBad;
    descrA->type = type;
    return kOk;
}
cusparseMatrixType_t cusparseGetMatType(const cusparseMatDescr_t descrA) {
    VGRE_HOST_ACCESS();
    return descrA ? descrA->type : CUSPARSE_MATRIX_TYPE_GENERAL;
}
cusparseStatus_t cusparseSetMatFillMode(cusparseMatDescr_t descrA, cusparseFillMode_t fillMode) {
    VGRE_HOST_ACCESS();
    if (!descrA || (fillMode != CUSPARSE_FILL_MODE_LOWER && fillMode != CUSPARSE_FILL_MODE_UPPER)) return kBad;
    descrA->fill = fillMode;
    return kOk;
}
cusparseFillMode_t cusparseGetMatFillMode(const cusparseMatDescr_t descrA) {
    VGRE_HOST_ACCESS();
    return descrA ? descrA->fill : CUSPARSE_FILL_MODE_LOWER;
}
cusparseStatus_t cusparseSetMatDiagType(cusparseMatDescr_t descrA, cusparseDiagType_t diagType) {
    VGRE_HOST_ACCESS();
    if (!descrA || (diagType != CUSPARSE_DIAG_TYPE_NON_UNIT && diagType != CUSPARSE_DIAG_TYPE_UNIT)) return kBad;
    descrA->diag = diagType;
    return kOk;
}
cusparseDiagType_t cusparseGetMatDiagType(const cusparseMatDescr_t descrA) {
    VGRE_HOST_ACCESS();
    return descrA ? descrA->diag : CUSPARSE_DIAG_TYPE_NON_UNIT;
}
cusparseStatus_t cusparseSetMatIndexBase(cusparseMatDescr_t descrA, cusparseIndexBase_t base) {
    VGRE_HOST_ACCESS();
    if (!descrA || !validBase(base)) return kBad;
    descrA->base = base;
    return kOk;
}
cusparseIndexBase_t cusparseGetMatIndexBase(const cusparseMatDescr_t descrA) {
    VGRE_HOST_ACCESS();
    return descrA ? descrA->base : CUSPARSE_INDEX_BASE_ZERO;
}

// ── dense vector ────────────────────────────────────────────────────────────
static St makeDnVec(cusparseDnVecDescr** out, int64_t size, const void* values, cudaDataType type) {
    if (!out || size < 0 || !knownValueType(type)) return kBad;
    auto* d = new (std::nothrow) cusparseDnVecDescr();
    if (!d) return CUSPARSE_STATUS_ALLOC_FAILED;
    d->size = size;
    d->values = const_cast<void*>(values);
    d->type = type;
    *out = d;
    return kOk;
}
cusparseStatus_t cusparseCreateDnVec(cusparseDnVecDescr_t* dnVecDescr, int64_t size, void* values, cudaDataType valueType) {
    VGRE_HOST_ACCESS();
    return traced("cusparseCreateDnVec", makeDnVec(dnVecDescr, size, values, valueType));
}
cusparseStatus_t cusparseCreateConstDnVec(cusparseConstDnVecDescr_t* dnVecDescr, int64_t size, const void* values, cudaDataType valueType) {
    VGRE_HOST_ACCESS();
    cusparseDnVecDescr* d = nullptr;
    const St st = makeDnVec(dnVecDescr ? &d : nullptr, size, values, valueType);
    if (st == kOk) *dnVecDescr = d;
    return traced("cusparseCreateConstDnVec", st);
}
cusparseStatus_t cusparseDestroyDnVec(cusparseConstDnVecDescr_t dnVecDescr) {
    VGRE_HOST_ACCESS();
    delete dnVecDescr;   // NULL is allowed
    return kOk;
}
cusparseStatus_t cusparseDnVecGet(cusparseDnVecDescr_t dnVecDescr, int64_t* size, void** values, cudaDataType* valueType) {
    VGRE_HOST_ACCESS();
    if (!dnVecDescr) return kNoInit;
    if (!size || !values || !valueType) return kBad;
    *size = dnVecDescr->size;
    *values = dnVecDescr->values;
    *valueType = dnVecDescr->type;
    return kOk;
}
cusparseStatus_t cusparseConstDnVecGet(cusparseConstDnVecDescr_t dnVecDescr, int64_t* size, const void** values, cudaDataType* valueType) {
    VGRE_HOST_ACCESS();
    if (!dnVecDescr) return kNoInit;
    if (!size || !values || !valueType) return kBad;
    *size = dnVecDescr->size;
    *values = dnVecDescr->values;
    *valueType = dnVecDescr->type;
    return kOk;
}
cusparseStatus_t cusparseDnVecGetValues(cusparseDnVecDescr_t dnVecDescr, void** values) {
    VGRE_HOST_ACCESS();
    if (!dnVecDescr) return kNoInit;
    if (!values) return kBad;
    *values = dnVecDescr->values;
    return kOk;
}
cusparseStatus_t cusparseConstDnVecGetValues(cusparseConstDnVecDescr_t dnVecDescr, const void** values) {
    VGRE_HOST_ACCESS();
    if (!dnVecDescr) return kNoInit;
    if (!values) return kBad;
    *values = dnVecDescr->values;
    return kOk;
}
cusparseStatus_t cusparseDnVecSetValues(cusparseDnVecDescr_t dnVecDescr, void* values) {
    VGRE_HOST_ACCESS();
    if (!dnVecDescr) return kNoInit;
    dnVecDescr->values = values;
    return kOk;
}

// ── sparse vector ───────────────────────────────────────────────────────────
static St makeSpVec(cusparseSpVecDescr** out, int64_t size, int64_t nnz, const void* indices, const void* values, cusparseIndexType_t idxType,
                    cusparseIndexBase_t idxBase, cudaDataType type) {
    if (!out || size < 0 || nnz < 0 || nnz > size || !validIndexType(idxType) || !validBase(idxBase) || !knownValueType(type)) return kBad;
    auto* d = new (std::nothrow) cusparseSpVecDescr();
    if (!d) return CUSPARSE_STATUS_ALLOC_FAILED;
    d->size = size;
    d->nnz = nnz;
    d->indices = const_cast<void*>(indices);
    d->values = const_cast<void*>(values);
    d->idxType = idxType;
    d->base = idxBase;
    d->type = type;
    *out = d;
    return kOk;
}
cusparseStatus_t cusparseCreateSpVec(cusparseSpVecDescr_t* spVecDescr, int64_t size, int64_t nnz, void* indices, void* values,
                                     cusparseIndexType_t idxType, cusparseIndexBase_t idxBase, cudaDataType valueType) {
    VGRE_HOST_ACCESS();
    return traced("cusparseCreateSpVec", makeSpVec(spVecDescr, size, nnz, indices, values, idxType, idxBase, valueType));
}
cusparseStatus_t cusparseCreateConstSpVec(cusparseConstSpVecDescr_t* spVecDescr, int64_t size, int64_t nnz, const void* indices,
                                          const void* values, cusparseIndexType_t idxType, cusparseIndexBase_t idxBase,
                                          cudaDataType valueType) {
    VGRE_HOST_ACCESS();
    cusparseSpVecDescr* d = nullptr;
    const St st = makeSpVec(spVecDescr ? &d : nullptr, size, nnz, indices, values, idxType, idxBase, valueType);
    if (st == kOk) *spVecDescr = d;
    return traced("cusparseCreateConstSpVec", st);
}
cusparseStatus_t cusparseDestroySpVec(cusparseConstSpVecDescr_t spVecDescr) {
    VGRE_HOST_ACCESS();
    delete spVecDescr;
    return kOk;
}
cusparseStatus_t cusparseSpVecGet(cusparseSpVecDescr_t spVecDescr, int64_t* size, int64_t* nnz, void** indices, void** values,
                                  cusparseIndexType_t* idxType, cusparseIndexBase_t* idxBase, cudaDataType* valueType) {
    VGRE_HOST_ACCESS();
    if (!spVecDescr) return kNoInit;
    if (!size || !nnz || !indices || !values || !idxType || !idxBase || !valueType) return kBad;
    *size = spVecDescr->size;
    *nnz = spVecDescr->nnz;
    *indices = spVecDescr->indices;
    *values = spVecDescr->values;
    *idxType = spVecDescr->idxType;
    *idxBase = spVecDescr->base;
    *valueType = spVecDescr->type;
    return kOk;
}
cusparseStatus_t cusparseConstSpVecGet(cusparseConstSpVecDescr_t spVecDescr, int64_t* size, int64_t* nnz, const void** indices,
                                       const void** values, cusparseIndexType_t* idxType, cusparseIndexBase_t* idxBase,
                                       cudaDataType* valueType) {
    VGRE_HOST_ACCESS();
    if (!spVecDescr) return kNoInit;
    if (!size || !nnz || !indices || !values || !idxType || !idxBase || !valueType) return kBad;
    *size = spVecDescr->size;
    *nnz = spVecDescr->nnz;
    *indices = spVecDescr->indices;
    *values = spVecDescr->values;
    *idxType = spVecDescr->idxType;
    *idxBase = spVecDescr->base;
    *valueType = spVecDescr->type;
    return kOk;
}
cusparseStatus_t cusparseSpVecGetIndexBase(cusparseConstSpVecDescr_t spVecDescr, cusparseIndexBase_t* idxBase) {
    VGRE_HOST_ACCESS();
    if (!spVecDescr) return kNoInit;
    if (!idxBase) return kBad;
    *idxBase = spVecDescr->base;
    return kOk;
}
cusparseStatus_t cusparseSpVecGetValues(cusparseSpVecDescr_t spVecDescr, void** values) {
    VGRE_HOST_ACCESS();
    if (!spVecDescr) return kNoInit;
    if (!values) return kBad;
    *values = spVecDescr->values;
    return kOk;
}
cusparseStatus_t cusparseConstSpVecGetValues(cusparseConstSpVecDescr_t spVecDescr, const void** values) {
    VGRE_HOST_ACCESS();
    if (!spVecDescr) return kNoInit;
    if (!values) return kBad;
    *values = spVecDescr->values;
    return kOk;
}
cusparseStatus_t cusparseSpVecSetValues(cusparseSpVecDescr_t spVecDescr, void* values) {
    VGRE_HOST_ACCESS();
    if (!spVecDescr) return kNoInit;
    spVecDescr->values = values;
    return kOk;
}

// ── dense matrix ────────────────────────────────────────────────────────────
static St makeDnMat(cusparseDnMatDescr** out, int64_t rows, int64_t cols, int64_t ld, const void* values, cudaDataType type,
                    cusparseOrder_t order) {
    if (!out || rows < 0 || cols < 0 || !knownValueType(type) || (order != CUSPARSE_ORDER_COL && order != CUSPARSE_ORDER_ROW)) return kBad;
    if (order == CUSPARSE_ORDER_COL ? ld < std::max<int64_t>(1, rows) : ld < std::max<int64_t>(1, cols)) return kBad;
    auto* d = new (std::nothrow) cusparseDnMatDescr();
    if (!d) return CUSPARSE_STATUS_ALLOC_FAILED;
    d->rows = rows;
    d->cols = cols;
    d->ld = ld;
    d->values = const_cast<void*>(values);
    d->type = type;
    d->order = order;
    *out = d;
    return kOk;
}
cusparseStatus_t cusparseCreateDnMat(cusparseDnMatDescr_t* dnMatDescr, int64_t rows, int64_t cols, int64_t ld, void* values,
                                     cudaDataType valueType, cusparseOrder_t order) {
    VGRE_HOST_ACCESS();
    return traced("cusparseCreateDnMat", makeDnMat(dnMatDescr, rows, cols, ld, values, valueType, order));
}
cusparseStatus_t cusparseCreateConstDnMat(cusparseConstDnMatDescr_t* dnMatDescr, int64_t rows, int64_t cols, int64_t ld, const void* values,
                                          cudaDataType valueType, cusparseOrder_t order) {
    VGRE_HOST_ACCESS();
    cusparseDnMatDescr* d = nullptr;
    const St st = makeDnMat(dnMatDescr ? &d : nullptr, rows, cols, ld, values, valueType, order);
    if (st == kOk) *dnMatDescr = d;
    return traced("cusparseCreateConstDnMat", st);
}
cusparseStatus_t cusparseDestroyDnMat(cusparseConstDnMatDescr_t dnMatDescr) {
    VGRE_HOST_ACCESS();
    delete dnMatDescr;
    return kOk;
}
cusparseStatus_t cusparseDnMatGet(cusparseDnMatDescr_t dnMatDescr, int64_t* rows, int64_t* cols, int64_t* ld, void** values,
                                  cudaDataType* type, cusparseOrder_t* order) {
    VGRE_HOST_ACCESS();
    if (!dnMatDescr) return kNoInit;
    if (!rows || !cols || !ld || !values || !type || !order) return kBad;
    *rows = dnMatDescr->rows;
    *cols = dnMatDescr->cols;
    *ld = dnMatDescr->ld;
    *values = dnMatDescr->values;
    *type = dnMatDescr->type;
    *order = dnMatDescr->order;
    return kOk;
}
cusparseStatus_t cusparseConstDnMatGet(cusparseConstDnMatDescr_t dnMatDescr, int64_t* rows, int64_t* cols, int64_t* ld, const void** values,
                                       cudaDataType* type, cusparseOrder_t* order) {
    VGRE_HOST_ACCESS();
    if (!dnMatDescr) return kNoInit;
    if (!rows || !cols || !ld || !values || !type || !order) return kBad;
    *rows = dnMatDescr->rows;
    *cols = dnMatDescr->cols;
    *ld = dnMatDescr->ld;
    *values = dnMatDescr->values;
    *type = dnMatDescr->type;
    *order = dnMatDescr->order;
    return kOk;
}
cusparseStatus_t cusparseDnMatGetValues(cusparseDnMatDescr_t dnMatDescr, void** values) {
    VGRE_HOST_ACCESS();
    if (!dnMatDescr) return kNoInit;
    if (!values) return kBad;
    *values = dnMatDescr->values;
    return kOk;
}
cusparseStatus_t cusparseConstDnMatGetValues(cusparseConstDnMatDescr_t dnMatDescr, const void** values) {
    VGRE_HOST_ACCESS();
    if (!dnMatDescr) return kNoInit;
    if (!values) return kBad;
    *values = dnMatDescr->values;
    return kOk;
}
cusparseStatus_t cusparseDnMatSetValues(cusparseDnMatDescr_t dnMatDescr, void* values) {
    VGRE_HOST_ACCESS();
    if (!dnMatDescr) return kNoInit;
    dnMatDescr->values = values;
    return kOk;
}
cusparseStatus_t cusparseDnMatGetStridedBatch(cusparseConstDnMatDescr_t dnMatDescr, int* batchCount, int64_t* batchStride) {
    VGRE_HOST_ACCESS();
    if (!dnMatDescr) return kNoInit;
    if (!batchCount || !batchStride) return kBad;
    *batchCount = dnMatDescr->batchCount;
    *batchStride = dnMatDescr->batchStride;
    return kOk;
}
cusparseStatus_t cusparseDnMatSetStridedBatch(cusparseDnMatDescr_t dnMatDescr, int batchCount, int64_t batchStride) {
    VGRE_HOST_ACCESS();
    if (!dnMatDescr) return kNoInit;
    if (batchCount <= 0 || batchStride < 0) return kBad;
    if (batchCount > 1) {   // batches must not overlap
        const int64_t one = dnMatDescr->order == CUSPARSE_ORDER_COL ? dnMatDescr->ld * dnMatDescr->cols : dnMatDescr->ld * dnMatDescr->rows;
        if (batchStride < one) return kBad;
    }
    dnMatDescr->batchCount = batchCount;
    dnMatDescr->batchStride = batchStride;
    return kOk;
}

// ── sparse matrices ─────────────────────────────────────────────────────────
static St newSpMat(const void* out, cusparseFormat_t format, int64_t rows, int64_t cols, int64_t nnz, const void* off,
                   const void* idx, const void* val, cusparseIndexType_t offType, cusparseIndexType_t idxType, cusparseIndexBase_t base,
                   cudaDataType type, bool isConst, cusparseSpMatDescr** made) {
    if (!out || rows < 0 || cols < 0 || nnz < 0 || !validIndexType(offType) || !validIndexType(idxType) || !validBase(base) ||
        !knownValueType(type))
        return kBad;
    auto* d = new (std::nothrow) cusparseSpMatDescr();
    if (!d) return CUSPARSE_STATUS_ALLOC_FAILED;
    d->format = format;
    d->rows = rows;
    d->cols = cols;
    d->nnz = nnz;
    d->offsets = const_cast<void*>(off);
    d->indices = const_cast<void*>(idx);
    d->values = const_cast<void*>(val);
    d->offType = offType;
    d->idxType = idxType;
    d->base = base;
    d->type = type;
    d->isConst = isConst;
    *made = d;
    return kOk;
}
extern "C++" {   // overloads: C++ linkage (GCC rejects overloaded functions with C linkage)
static St publish(cusparseSpMatDescr_t* out, St st, cusparseSpMatDescr* made) {
    if (st == kOk) *out = made;
    return st;
}
static St publish(cusparseConstSpMatDescr_t* out, St st, cusparseSpMatDescr* made) {
    if (st == kOk) *out = made;
    return st;
}
}
cusparseStatus_t cusparseCreateCsr(cusparseSpMatDescr_t* spMatDescr, int64_t rows, int64_t cols, int64_t nnz, void* csrRowOffsets,
                                   void* csrColInd, void* csrValues, cusparseIndexType_t csrRowOffsetsType,
                                   cusparseIndexType_t csrColIndType, cusparseIndexBase_t idxBase, cudaDataType valueType) {
    VGRE_HOST_ACCESS();
    cusparseSpMatDescr* d = nullptr;
    const St st = newSpMat(spMatDescr, CUSPARSE_FORMAT_CSR, rows, cols, nnz, csrRowOffsets, csrColInd, csrValues, csrRowOffsetsType,
                           csrColIndType, idxBase, valueType, false, &d);
    return traced("cusparseCreateCsr", publish(spMatDescr, st, d));
}
cusparseStatus_t cusparseCreateConstCsr(cusparseConstSpMatDescr_t* spMatDescr, int64_t rows, int64_t cols, int64_t nnz,
                                        const void* csrRowOffsets, const void* csrColInd, const void* csrValues,
                                        cusparseIndexType_t csrRowOffsetsType, cusparseIndexType_t csrColIndType,
                                        cusparseIndexBase_t idxBase, cudaDataType valueType) {
    VGRE_HOST_ACCESS();
    cusparseSpMatDescr* d = nullptr;
    const St st = newSpMat(spMatDescr, CUSPARSE_FORMAT_CSR, rows, cols, nnz, csrRowOffsets, csrColInd,
                           csrValues, csrRowOffsetsType, csrColIndType, idxBase, valueType, true, &d);
    return traced("cusparseCreateConstCsr", publish(spMatDescr, st, d));
}
cusparseStatus_t cusparseCreateCsc(cusparseSpMatDescr_t* spMatDescr, int64_t rows, int64_t cols, int64_t nnz, void* cscColOffsets,
                                   void* cscRowInd, void* cscValues, cusparseIndexType_t cscColOffsetsType,
                                   cusparseIndexType_t cscRowIndType, cusparseIndexBase_t idxBase, cudaDataType valueType) {
    VGRE_HOST_ACCESS();
    cusparseSpMatDescr* d = nullptr;
    const St st = newSpMat(spMatDescr, CUSPARSE_FORMAT_CSC, rows, cols, nnz, cscColOffsets, cscRowInd, cscValues, cscColOffsetsType,
                           cscRowIndType, idxBase, valueType, false, &d);
    return traced("cusparseCreateCsc", publish(spMatDescr, st, d));
}
cusparseStatus_t cusparseCreateConstCsc(cusparseConstSpMatDescr_t* spMatDescr, int64_t rows, int64_t cols, int64_t nnz,
                                        const void* cscColOffsets, const void* cscRowInd, const void* cscValues,
                                        cusparseIndexType_t cscColOffsetsType, cusparseIndexType_t cscRowIndType,
                                        cusparseIndexBase_t idxBase, cudaDataType valueType) {
    VGRE_HOST_ACCESS();
    cusparseSpMatDescr* d = nullptr;
    const St st = newSpMat(spMatDescr, CUSPARSE_FORMAT_CSC, rows, cols, nnz, cscColOffsets, cscRowInd,
                           cscValues, cscColOffsetsType, cscRowIndType, idxBase, valueType, true, &d);
    return traced("cusparseCreateConstCsc", publish(spMatDescr, st, d));
}
cusparseStatus_t cusparseCreateCoo(cusparseSpMatDescr_t* spMatDescr, int64_t rows, int64_t cols, int64_t nnz, void* cooRowInd,
                                   void* cooColInd, void* cooValues, cusparseIndexType_t cooIdxType, cusparseIndexBase_t idxBase,
                                   cudaDataType valueType) {
    VGRE_HOST_ACCESS();
    cusparseSpMatDescr* d = nullptr;
    const St st = newSpMat(spMatDescr, CUSPARSE_FORMAT_COO, rows, cols, nnz, cooRowInd, cooColInd, cooValues, cooIdxType, cooIdxType,
                           idxBase, valueType, false, &d);
    return traced("cusparseCreateCoo", publish(spMatDescr, st, d));
}
cusparseStatus_t cusparseCreateConstCoo(cusparseConstSpMatDescr_t* spMatDescr, int64_t rows, int64_t cols, int64_t nnz, const void* cooRowInd,
                                        const void* cooColInd, const void* cooValues, cusparseIndexType_t cooIdxType,
                                        cusparseIndexBase_t idxBase, cudaDataType valueType) {
    VGRE_HOST_ACCESS();
    cusparseSpMatDescr* d = nullptr;
    const St st = newSpMat(spMatDescr, CUSPARSE_FORMAT_COO, rows, cols, nnz, cooRowInd, cooColInd,
                           cooValues, cooIdxType, cooIdxType, idxBase, valueType, true, &d);
    return traced("cusparseCreateConstCoo", publish(spMatDescr, st, d));
}
static St makeBsr(const void* out, int64_t brows, int64_t bcols, int64_t bnnz, int64_t rbs, int64_t cbs, const void* off,
                  const void* idx, const void* val, cusparseIndexType_t offType, cusparseIndexType_t idxType, cusparseIndexBase_t base,
                  cudaDataType type, cusparseOrder_t order, bool isConst, cusparseSpMatDescr** made) {
    if (brows < 0 || bcols < 0 || bnnz < 0 || rbs <= 0 || cbs <= 0 || (order != CUSPARSE_ORDER_ROW && order != CUSPARSE_ORDER_COL)) return kBad;
    const St st = newSpMat(out, CUSPARSE_FORMAT_BSR, brows * rbs, bcols * cbs, bnnz, off, idx, val, offType, idxType, base, type, isConst, made);
    if (st != kOk) return st;
    (*made)->rowBlock = rbs;
    (*made)->colBlock = cbs;
    (*made)->blockOrder = order;
    return kOk;
}
cusparseStatus_t cusparseCreateBsr(cusparseSpMatDescr_t* spMatDescr, int64_t brows, int64_t bcols, int64_t bnnz, int64_t rowBlockSize,
                                   int64_t colBlockSize, void* bsrRowOffsets, void* bsrColInd, void* bsrValues,
                                   cusparseIndexType_t bsrRowOffsetsType, cusparseIndexType_t bsrColIndType, cusparseIndexBase_t idxBase,
                                   cudaDataType valueType, cusparseOrder_t order) {
    VGRE_HOST_ACCESS();
    cusparseSpMatDescr* d = nullptr;
    const St st = makeBsr(spMatDescr, brows, bcols, bnnz, rowBlockSize, colBlockSize, bsrRowOffsets, bsrColInd, bsrValues, bsrRowOffsetsType,
                          bsrColIndType, idxBase, valueType, order, false, &d);
    return traced("cusparseCreateBsr", publish(spMatDescr, st, d));
}
cusparseStatus_t cusparseCreateConstBsr(cusparseConstSpMatDescr_t* spMatDescr, int64_t brows, int64_t bcols, int64_t bnnz,
                                        int64_t rowBlockDim, int64_t colBlockDim, const void* bsrRowOffsets, const void* bsrColInd,
                                        const void* bsrValues, cusparseIndexType_t bsrRowOffsetsType, cusparseIndexType_t bsrColIndType,
                                        cusparseIndexBase_t idxBase, cudaDataType valueType, cusparseOrder_t order) {
    VGRE_HOST_ACCESS();
    cusparseSpMatDescr* d = nullptr;
    const St st = makeBsr(spMatDescr, brows, bcols, bnnz, rowBlockDim, colBlockDim, bsrRowOffsets,
                          bsrColInd, bsrValues, bsrRowOffsetsType, bsrColIndType, idxBase, valueType, order, true, &d);
    return traced("cusparseCreateConstBsr", publish(spMatDescr, st, d));
}
static St makeBell(const void* out, int64_t rows, int64_t cols, int64_t bs, int64_t ellCols, const void* idx, const void* val,
                   cusparseIndexType_t idxType, cusparseIndexBase_t base, cudaDataType type, bool isConst, cusparseSpMatDescr** made) {
    if (bs <= 0 || ellCols < 0 || ellCols > cols || ellCols % bs || rows % bs || cols % bs) return kBad;
    const St st = newSpMat(out, CUSPARSE_FORMAT_BLOCKED_ELL, rows, cols, rows * ellCols, nullptr, idx, val, idxType, idxType, base, type,
                           isConst, made);
    if (st != kOk) return st;
    (*made)->ellBlock = bs;
    (*made)->ellCols = ellCols;
    return kOk;
}
cusparseStatus_t cusparseCreateBlockedEll(cusparseSpMatDescr_t* spMatDescr, int64_t rows, int64_t cols, int64_t ellBlockSize, int64_t ellCols,
                                          void* ellColInd, void* ellValue, cusparseIndexType_t ellIdxType, cusparseIndexBase_t idxBase,
                                          cudaDataType valueType) {
    VGRE_HOST_ACCESS();
    cusparseSpMatDescr* d = nullptr;
    const St st = makeBell(spMatDescr, rows, cols, ellBlockSize, ellCols, ellColInd, ellValue, ellIdxType, idxBase, valueType, false, &d);
    return traced("cusparseCreateBlockedEll", publish(spMatDescr, st, d));
}
cusparseStatus_t cusparseCreateConstBlockedEll(cusparseConstSpMatDescr_t* spMatDescr, int64_t rows, int64_t cols, int64_t ellBlockSize,
                                               int64_t ellCols, const void* ellColInd, const void* ellValue, cusparseIndexType_t ellIdxType,
                                               cusparseIndexBase_t idxBase, cudaDataType valueType) {
    VGRE_HOST_ACCESS();
    cusparseSpMatDescr* d = nullptr;
    const St st = makeBell(spMatDescr, rows, cols, ellBlockSize, ellCols, ellColInd, ellValue,
                           ellIdxType, idxBase, valueType, true, &d);
    return traced("cusparseCreateConstBlockedEll", publish(spMatDescr, st, d));
}
static St makeSell(const void* out, int64_t rows, int64_t cols, int64_t nnz, int64_t valuesSize, int64_t sliceSize, const void* off,
                   const void* idx, const void* val, cusparseIndexType_t offType, cusparseIndexType_t idxType, cusparseIndexBase_t base,
                   cudaDataType type, bool isConst, cusparseSpMatDescr** made) {
    if (sliceSize <= 0 || valuesSize < nnz) return kBad;
    const St st = newSpMat(out, CUSPARSE_FORMAT_SLICED_ELLPACK, rows, cols, nnz, off, idx, val, offType, idxType, base, type, isConst, made);
    if (st != kOk) return st;
    (*made)->sliceSize = sliceSize;
    (*made)->sellValuesSize = valuesSize;
    return kOk;
}
cusparseStatus_t cusparseCreateSlicedEll(cusparseSpMatDescr_t* spMatDescr, int64_t rows, int64_t cols, int64_t nnz, int64_t sellValuesSize,
                                         int64_t sliceSize, void* sellSliceOffsets, void* sellColInd, void* sellValues,
                                         cusparseIndexType_t sellSliceOffsetsType, cusparseIndexType_t sellColIndType,
                                         cusparseIndexBase_t idxBase, cudaDataType valueType) {
    VGRE_HOST_ACCESS();
    cusparseSpMatDescr* d = nullptr;
    const St st = makeSell(spMatDescr, rows, cols, nnz, sellValuesSize, sliceSize, sellSliceOffsets, sellColInd, sellValues,
                           sellSliceOffsetsType, sellColIndType, idxBase, valueType, false, &d);
    return traced("cusparseCreateSlicedEll", publish(spMatDescr, st, d));
}
cusparseStatus_t cusparseCreateConstSlicedEll(cusparseConstSpMatDescr_t* spMatDescr, int64_t rows, int64_t cols, int64_t nnz,
                                              int64_t sellValuesSize, int64_t sliceSize, const void* sellSliceOffsets, const void* sellColInd,
                                              const void* sellValues, cusparseIndexType_t sellSliceOffsetsType,
                                              cusparseIndexType_t sellColIndType, cusparseIndexBase_t idxBase, cudaDataType valueType) {
    VGRE_HOST_ACCESS();
    cusparseSpMatDescr* d = nullptr;
    const St st = makeSell(spMatDescr, rows, cols, nnz, sellValuesSize, sliceSize, sellSliceOffsets,
                           sellColInd, sellValues, sellSliceOffsetsType, sellColIndType, idxBase, valueType, true, &d);
    return traced("cusparseCreateConstSlicedEll", publish(spMatDescr, st, d));
}
cusparseStatus_t cusparseDestroySpMat(cusparseConstSpMatDescr_t spMatDescr) {
    VGRE_HOST_ACCESS();
    delete spMatDescr;
    return kOk;
}

// the format's getter (CSR / CSC / COO / Blocked-ELL)
extern "C++" {
template <class P> static St getCsrLike(const cusparseSpMatDescr* d, cusparseFormat_t f, int64_t* rows, int64_t* cols, int64_t* nnz, P* off,
                                        P* idx, P* val, cusparseIndexType_t* offType, cusparseIndexType_t* idxType,
                                        cusparseIndexBase_t* base, cudaDataType* type) {
    if (!d) return kNoInit;
    if (d->format != f) return kBad;
    if (!rows || !cols || !nnz || !off || !idx || !val || !offType || (idxType == nullptr && f != CUSPARSE_FORMAT_COO) || !base || !type)
        return kBad;
    *rows = d->rows;
    *cols = d->cols;
    *nnz = d->nnz;
    *off = d->offsets;
    *idx = d->indices;
    *val = d->values;
    *offType = d->offType;
    if (idxType) *idxType = d->idxType;
    *base = d->base;
    *type = d->type;
    return kOk;
}
}  // extern "C++"
cusparseStatus_t cusparseCsrGet(cusparseSpMatDescr_t spMatDescr, int64_t* rows, int64_t* cols, int64_t* nnz, void** csrRowOffsets,
                                void** csrColInd, void** csrValues, cusparseIndexType_t* csrRowOffsetsType, cusparseIndexType_t* csrColIndType,
                                cusparseIndexBase_t* idxBase, cudaDataType* valueType) {
    VGRE_HOST_ACCESS();
    return getCsrLike(spMatDescr, CUSPARSE_FORMAT_CSR, rows, cols, nnz, csrRowOffsets, csrColInd, csrValues, csrRowOffsetsType, csrColIndType,
                      idxBase, valueType);
}
cusparseStatus_t cusparseConstCsrGet(cusparseConstSpMatDescr_t spMatDescr, int64_t* rows, int64_t* cols, int64_t* nnz,
                                     const void** csrRowOffsets, const void** csrColInd, const void** csrValues,
                                     cusparseIndexType_t* csrRowOffsetsType, cusparseIndexType_t* csrColIndType, cusparseIndexBase_t* idxBase,
                                     cudaDataType* valueType) {
    VGRE_HOST_ACCESS();
    return getCsrLike(spMatDescr, CUSPARSE_FORMAT_CSR, rows, cols, nnz, csrRowOffsets, csrColInd, csrValues, csrRowOffsetsType, csrColIndType,
                      idxBase, valueType);
}
cusparseStatus_t cusparseCscGet(cusparseSpMatDescr_t spMatDescr, int64_t* rows, int64_t* cols, int64_t* nnz, void** cscColOffsets,
                                void** cscRowInd, void** cscValues, cusparseIndexType_t* cscColOffsetsType, cusparseIndexType_t* cscRowIndType,
                                cusparseIndexBase_t* idxBase, cudaDataType* valueType) {
    VGRE_HOST_ACCESS();
    return getCsrLike(spMatDescr, CUSPARSE_FORMAT_CSC, rows, cols, nnz, cscColOffsets, cscRowInd, cscValues, cscColOffsetsType, cscRowIndType,
                      idxBase, valueType);
}
cusparseStatus_t cusparseConstCscGet(cusparseConstSpMatDescr_t spMatDescr, int64_t* rows, int64_t* cols, int64_t* nnz,
                                     const void** cscColOffsets, const void** cscRowInd, const void** cscValues,
                                     cusparseIndexType_t* cscColOffsetsType, cusparseIndexType_t* cscRowIndType, cusparseIndexBase_t* idxBase,
                                     cudaDataType* valueType) {
    VGRE_HOST_ACCESS();
    return getCsrLike(spMatDescr, CUSPARSE_FORMAT_CSC, rows, cols, nnz, cscColOffsets, cscRowInd, cscValues, cscColOffsetsType, cscRowIndType,
                      idxBase, valueType);
}
cusparseStatus_t cusparseCooGet(cusparseSpMatDescr_t spMatDescr, int64_t* rows, int64_t* cols, int64_t* nnz, void** cooRowInd,
                                void** cooColInd, void** cooValues, cusparseIndexType_t* idxType, cusparseIndexBase_t* idxBase,
                                cudaDataType* valueType) {
    VGRE_HOST_ACCESS();
    return getCsrLike<void*>(spMatDescr, CUSPARSE_FORMAT_COO, rows, cols, nnz, cooRowInd, cooColInd, cooValues, idxType, nullptr, idxBase,
                             valueType);
}
cusparseStatus_t cusparseConstCooGet(cusparseConstSpMatDescr_t spMatDescr, int64_t* rows, int64_t* cols, int64_t* nnz, const void** cooRowInd,
                                     const void** cooColInd, const void** cooValues, cusparseIndexType_t* idxType, cusparseIndexBase_t* idxBase,
                                     cudaDataType* valueType) {
    VGRE_HOST_ACCESS();
    return getCsrLike<const void*>(spMatDescr, CUSPARSE_FORMAT_COO, rows, cols, nnz, cooRowInd, cooColInd, cooValues, idxType, nullptr, idxBase,
                                   valueType);
}
extern "C++" {
template <class P> static St getBell(const cusparseSpMatDescr* d, int64_t* rows, int64_t* cols, int64_t* bs, int64_t* ellCols, P* idx, P* val,
                                     cusparseIndexType_t* idxType, cusparseIndexBase_t* base, cudaDataType* type) {
    if (!d) return kNoInit;
    if (d->format != CUSPARSE_FORMAT_BLOCKED_ELL || !rows || !cols || !bs || !ellCols || !idx || !val || !idxType || !base || !type) return kBad;
    *rows = d->rows;
    *cols = d->cols;
    *bs = d->ellBlock;
    *ellCols = d->ellCols;
    *idx = d->indices;
    *val = d->values;
    *idxType = d->idxType;
    *base = d->base;
    *type = d->type;
    return kOk;
}
}  // extern "C++"
cusparseStatus_t cusparseBlockedEllGet(cusparseSpMatDescr_t spMatDescr, int64_t* rows, int64_t* cols, int64_t* ellBlockSize, int64_t* ellCols,
                                       void** ellColInd, void** ellValue, cusparseIndexType_t* ellIdxType, cusparseIndexBase_t* idxBase,
                                       cudaDataType* valueType) {
    VGRE_HOST_ACCESS();
    return getBell(spMatDescr, rows, cols, ellBlockSize, ellCols, ellColInd, ellValue, ellIdxType, idxBase, valueType);
}
cusparseStatus_t cusparseConstBlockedEllGet(cusparseConstSpMatDescr_t spMatDescr, int64_t* rows, int64_t* cols, int64_t* ellBlockSize,
                                            int64_t* ellCols, const void** ellColInd, const void** ellValue, cusparseIndexType_t* ellIdxType,
                                            cusparseIndexBase_t* idxBase, cudaDataType* valueType) {
    VGRE_HOST_ACCESS();
    return getBell(spMatDescr, rows, cols, ellBlockSize, ellCols, ellColInd, ellValue, ellIdxType, idxBase, valueType);
}
static St setPointers(cusparseSpMatDescr* d, cusparseFormat_t f, void* off, void* idx, void* val) {
    if (!d) return kNoInit;
    if (d->format != f || d->isConst) return kBad;
    d->offsets = off;
    d->indices = idx;
    d->values = val;
    return kOk;
}
cusparseStatus_t cusparseCsrSetPointers(cusparseSpMatDescr_t spMatDescr, void* csrRowOffsets, void* csrColInd, void* csrValues) {
    VGRE_HOST_ACCESS();
    return setPointers(spMatDescr, CUSPARSE_FORMAT_CSR, csrRowOffsets, csrColInd, csrValues);
}
cusparseStatus_t cusparseCscSetPointers(cusparseSpMatDescr_t spMatDescr, void* cscColOffsets, void* cscRowInd, void* cscValues) {
    VGRE_HOST_ACCESS();
    return setPointers(spMatDescr, CUSPARSE_FORMAT_CSC, cscColOffsets, cscRowInd, cscValues);
}
cusparseStatus_t cusparseCooSetPointers(cusparseSpMatDescr_t spMatDescr, void* cooRows, void* cooColumns, void* cooValues) {
    VGRE_HOST_ACCESS();
    return setPointers(spMatDescr, CUSPARSE_FORMAT_COO, cooRows, cooColumns, cooValues);
}
cusparseStatus_t cusparseCsrSetStridedBatch(cusparseSpMatDescr_t spMatDescr, int batchCount, int64_t offsetsBatchStride,
                                            int64_t columnsValuesBatchStride) {
    VGRE_HOST_ACCESS();
    if (!spMatDescr) return kNoInit;
    if (spMatDescr->format != CUSPARSE_FORMAT_CSR || batchCount <= 0 || offsetsBatchStride < 0 || columnsValuesBatchStride < 0) return kBad;
    spMatDescr->batchCount = batchCount;
    spMatDescr->offStride = offsetsBatchStride;
    spMatDescr->idxStride = spMatDescr->valStride = columnsValuesBatchStride;
    return kOk;
}
cusparseStatus_t cusparseCooSetStridedBatch(cusparseSpMatDescr_t spMatDescr, int batchCount, int64_t batchStride) {
    VGRE_HOST_ACCESS();
    if (!spMatDescr) return kNoInit;
    if (spMatDescr->format != CUSPARSE_FORMAT_COO || batchCount <= 0 || batchStride < 0) return kBad;
    spMatDescr->batchCount = batchCount;
    spMatDescr->offStride = spMatDescr->idxStride = spMatDescr->valStride = batchStride;
    return kOk;
}
cusparseStatus_t cusparseBsrSetStridedBatch(cusparseSpMatDescr_t spMatDescr, int batchCount, int64_t offsetsBatchStride,
                                            int64_t columnsBatchStride, int64_t ValuesBatchStride) {
    VGRE_HOST_ACCESS();
    if (!spMatDescr) return kNoInit;
    if (spMatDescr->format != CUSPARSE_FORMAT_BSR || batchCount <= 0 || offsetsBatchStride < 0 || columnsBatchStride < 0 ||
        ValuesBatchStride < 0)
        return kBad;
    spMatDescr->batchCount = batchCount;
    spMatDescr->offStride = offsetsBatchStride;
    spMatDescr->idxStride = columnsBatchStride;
    spMatDescr->valStride = ValuesBatchStride;
    return kOk;
}
cusparseStatus_t cusparseSpMatGetSize(cusparseConstSpMatDescr_t spMatDescr, int64_t* rows, int64_t* cols, int64_t* nnz) {
    VGRE_HOST_ACCESS();
    if (!spMatDescr) return kNoInit;
    if (!rows || !cols || !nnz) return kBad;
    *rows = spMatDescr->rows;
    *cols = spMatDescr->cols;
    *nnz = spMatDescr->nnz;
    return kOk;
}
cusparseStatus_t cusparseSpMatGetFormat(cusparseConstSpMatDescr_t spMatDescr, cusparseFormat_t* format) {
    VGRE_HOST_ACCESS();
    if (!spMatDescr) return kNoInit;
    if (!format) return kBad;
    *format = spMatDescr->format;
    return kOk;
}
cusparseStatus_t cusparseSpMatGetIndexBase(cusparseConstSpMatDescr_t spMatDescr, cusparseIndexBase_t* idxBase) {
    VGRE_HOST_ACCESS();
    if (!spMatDescr) return kNoInit;
    if (!idxBase) return kBad;
    *idxBase = spMatDescr->base;
    return kOk;
}
cusparseStatus_t cusparseSpMatGetValues(cusparseSpMatDescr_t spMatDescr, void** values) {
    VGRE_HOST_ACCESS();
    if (!spMatDescr) return kNoInit;
    if (!values) return kBad;
    *values = spMatDescr->values;
    return kOk;
}
cusparseStatus_t cusparseConstSpMatGetValues(cusparseConstSpMatDescr_t spMatDescr, const void** values) {
    VGRE_HOST_ACCESS();
    if (!spMatDescr) return kNoInit;
    if (!values) return kBad;
    *values = spMatDescr->values;
    return kOk;
}
cusparseStatus_t cusparseSpMatSetValues(cusparseSpMatDescr_t spMatDescr, void* values) {
    VGRE_HOST_ACCESS();
    if (!spMatDescr) return kNoInit;
    if (spMatDescr->isConst) return kBad;
    spMatDescr->values = values;
    return kOk;
}
cusparseStatus_t cusparseSpMatGetStridedBatch(cusparseConstSpMatDescr_t spMatDescr, int* batchCount) {
    VGRE_HOST_ACCESS();
    if (!spMatDescr) return kNoInit;
    if (!batchCount) return kBad;
    *batchCount = spMatDescr->batchCount;
    return kOk;
}
cusparseStatus_t cusparseSpMatGetAttribute(cusparseConstSpMatDescr_t spMatDescr, cusparseSpMatAttribute_t attribute, void* data,
                                           size_t dataSize) {
    VGRE_SPARSE_OPERANDS(data, vgre_sp::in(spMatDescr));
    if (!spMatDescr) return kNoInit;
    if (!data) return kBad;
    if (attribute == CUSPARSE_SPMAT_FILL_MODE) {
        if (dataSize != sizeof(cusparseFillMode_t)) return kBad;
        *static_cast<cusparseFillMode_t*>(data) = spMatDescr->fill;
        return kOk;
    }
    if (attribute == CUSPARSE_SPMAT_DIAG_TYPE) {
        if (dataSize != sizeof(cusparseDiagType_t)) return kBad;
        *static_cast<cusparseDiagType_t*>(data) = spMatDescr->diag;
        return kOk;
    }
    return kBad;
}
cusparseStatus_t cusparseSpMatSetAttribute(cusparseSpMatDescr_t spMatDescr, cusparseSpMatAttribute_t attribute, void* data, size_t dataSize) {
    VGRE_SPARSE_OPERANDS(data, vgre_sp::in(spMatDescr));
    if (!spMatDescr) return kNoInit;
    if (!data) return kBad;
    if (attribute == CUSPARSE_SPMAT_FILL_MODE) {
        if (dataSize != sizeof(cusparseFillMode_t)) return kBad;
        const auto f = *static_cast<const cusparseFillMode_t*>(data);
        if (f != CUSPARSE_FILL_MODE_LOWER && f != CUSPARSE_FILL_MODE_UPPER) return kBad;
        spMatDescr->fill = f;
        return kOk;
    }
    if (attribute == CUSPARSE_SPMAT_DIAG_TYPE) {
        if (dataSize != sizeof(cusparseDiagType_t)) return kBad;
        const auto t = *static_cast<const cusparseDiagType_t*>(data);
        if (t != CUSPARSE_DIAG_TYPE_NON_UNIT && t != CUSPARSE_DIAG_TYPE_UNIT) return kBad;
        spMatDescr->diag = t;
        return kOk;
    }
    return kBad;
}

}  // extern "C"
