// cuBLAS core API functions

#include "vgre/core/device_residency.h"
#include "cublas_internal.h"
#include "vgre/common/openmp_helper.h"

extern "C" {


cublasStatus_t cublasCreate_v2(cublasHandle_t* handle) {
  VGRE_HOST_ACCESS();
    if (!handle) return CUBLAS_STATUS_INVALID_VALUE;
    *handle = new cublasContext();
    VGRE_LOG_DEBUG("cuBLAS", "cublasCreate → handle=" + std::to_string(reinterpret_cast<uintptr_t>(*handle)));
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasDestroy_v2(cublasHandle_t handle) {
  VGRE_HOST_ACCESS();
    delete static_cast<cublasContext*>(handle);
    return CUBLAS_STATUS_SUCCESS;
}

// CUBLAS_VERSION of the cublas_api.h this library implements (13.1.0)
cublasStatus_t cublasGetVersion_v2(cublasHandle_t handle, int* version) {
  VGRE_HOST_ARGS(version);
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!version) return CUBLAS_STATUS_INVALID_VALUE;
    *version = 130100;
    return CUBLAS_STATUS_SUCCESS;
}

// ── Stream / math mode (stored in handle, applied on synchronize) ────────────
cublasStatus_t cublasSetStream_v2(cublasHandle_t handle, void* stream) {
  VGRE_HOST_ARGS(stream);
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    static_cast<cublasContext*>(handle)->stream = stream;
    return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasGetStream_v2(cublasHandle_t handle, void** stream) {
  VGRE_HOST_ACCESS();
    if (!handle || !stream) return CUBLAS_STATUS_INVALID_VALUE;
    *stream = static_cast<cublasContext*>(handle)->stream;
    return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasSetMathMode(cublasHandle_t handle, int mode) {
  VGRE_HOST_ACCESS();
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    static_cast<cublasContext*>(handle)->mathMode = static_cast<cublasMath_t>(mode);
    return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasGetMathMode(cublasHandle_t handle, int* mode) {
  VGRE_HOST_ARGS(mode);
    if (!handle || !mode) return CUBLAS_STATUS_INVALID_VALUE;
    *mode = static_cast<int>(static_cast<cublasContext*>(handle)->mathMode);
    return CUBLAS_STATUS_SUCCESS;
}

// ── Pointer mode APIs (P2.2) ──────────────────────────────────────────────
cublasStatus_t cublasSetPointerMode(cublasHandle_t handle, int mode) {
  VGRE_HOST_ACCESS();
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    static_cast<cublasContext*>(handle)->pointerMode = static_cast<cublasPointerMode_t>(mode);
    return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasGetPointerMode(cublasHandle_t handle, int* mode) {
  VGRE_HOST_ARGS(mode);
    if (!handle || !mode) return CUBLAS_STATUS_INVALID_VALUE;
    *mode = static_cast<int>(static_cast<cublasContext*>(handle)->pointerMode);
    return CUBLAS_STATUS_SUCCESS;
}

// ── Atomics mode APIs (P2.2) ────────────────────────────────────────────────
cublasStatus_t cublasSetAtomicsMode(cublasHandle_t handle, int mode) {
  VGRE_HOST_ACCESS();
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    static_cast<cublasContext*>(handle)->atomicsMode = static_cast<cublasAtomicsMode_t>(mode);
    return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasGetAtomicsMode(cublasHandle_t handle, int* mode) {
  VGRE_HOST_ARGS(mode);
    if (!handle || !mode) return CUBLAS_STATUS_INVALID_VALUE;
    *mode = static_cast<int>(static_cast<cublasContext*>(handle)->atomicsMode);
    return CUBLAS_STATUS_SUCCESS;
}

// ── Workspace APIs (QUEUE-36) ─────────────────────────────────────────────────
// cublasSetWorkspace_v2: associates a user-provided scratch buffer with the handle.
// workspace==nullptr with workspaceSizeInBytes==0 is valid and clears the binding.
// workspace==nullptr with workspaceSizeInBytes>0 is rejected (INVALID_VALUE).
// Math: cuBLAS operations use workspace for split-K GEMM tiles and other
// temporary storage proportional to the problem size.
cublasStatus_t cublasSetWorkspace_v2(cublasHandle_t handle,
                                      void *workspace, size_t workspaceSizeInBytes) {
  VGRE_HOST_ARGS(workspace);
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (workspace == nullptr && workspaceSizeInBytes != 0)
        return CUBLAS_STATUS_INVALID_VALUE;
    auto *ctx = static_cast<cublasContext*>(handle);
    ctx->workspace            = workspace;
    ctx->workspaceSizeInBytes = workspaceSizeInBytes;
    return CUBLAS_STATUS_SUCCESS;
}

// cublasGetWorkspaceSize: returns the workspace buffer size currently bound to handle.
cublasStatus_t cublasGetWorkspaceSize(cublasHandle_t handle, size_t *workspaceSizeInBytes) {
  VGRE_HOST_ARGS(workspaceSizeInBytes);
    if (!handle)               return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!workspaceSizeInBytes) return CUBLAS_STATUS_INVALID_VALUE;
    *workspaceSizeInBytes = static_cast<cublasContext*>(handle)->workspaceSizeInBytes;
    return CUBLAS_STATUS_SUCCESS;
}

// cublas_v2.h maps cublasCreate / cublasDestroy to the _v2 symbols; these plain names
// are VGRE extensions for code that calls them directly
cublasStatus_t cublasCreate(cublasHandle_t* h)  { VGRE_HOST_ACCESS(); return cublasCreate_v2(h); }
cublasStatus_t cublasDestroy(cublasHandle_t h)  { VGRE_HOST_ACCESS(); return cublasDestroy_v2(h); }

} // extern "C"
