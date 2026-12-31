// cuBLASLt's descriptors as VGRE keeps them: inside the caller-visible opaque storage of
// NVIDIA's types (cublasLt*Opaque_t), so descriptors made by cublasLt*Create and those a
// caller initializes in its own storage (cublasLt*Init, cublasLtMatmulAlgoInit) are the same.
// Included by cublaslt.cpp only.
#pragma once

#include "vgre/api/library_call.h"
#include "vgre/api/cublaslt_shim.h"
#include "vgre/core/device_residency.h"

#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <type_traits>

namespace vgre_lt {

constexpr uint32_t kLayoutMagic = 0x4C61794Cu, kMatmulMagic = 0x4D6D7444u, kPrefMagic = 0x50726566u,
                   kTransformMagic = 0x5472664Du, kEmulationMagic = 0x456D7544u, kAlgoMagic = 0x416C676Fu;

struct Layout {   // cublasLtMatrixLayoutOpaque_t
    uint32_t magic;
    int32_t type;
    int32_t order;
    int32_t batchCount;
    uint64_t rows, cols;
    int64_t ld;
    int64_t batchStride;   // elements (planar complex: real sub-elements)
    int64_t planeOffset;   // bytes
    uint32_t batchMode;
    uint32_t reserved;
};
struct MatmulDesc {   // cublasLtMatmulDescOpaque_t
    uint32_t magic;
    int32_t computeType, scaleType, pointerMode, transA, transB, transC, fillMode;
    uint32_t epilogue;
    int32_t smCountTarget, auxDataType, biasDataType;
    int8_t fastAccum, reserved8[3];
    int32_t aScaleMode, bScaleMode, cScaleMode, dScaleMode, auxScaleMode, dOutScaleMode;
    const void* bias;
    int64_t biasBatchStride;
    void* aux;
    int64_t auxLd, auxBatchStride, alphaVectorBatchStride;
    const void *aScale, *bScale, *cScale, *dScale;
    void* amaxD;
    const void* auxScale;
    void* auxAmax;
    void* dOutScale;
    cublasLtEmulationDesc_t emulation;
};
struct Preference {   // cublasLtMatmulPreferenceOpaque_t
    uint32_t magic;
    uint32_t searchMode;
    uint64_t maxWorkspaceBytes;
    uint32_t reductionSchemeMask;
    uint32_t minAlignment[4];   // A, B, C, D (bytes)
    float maxWavesCount;
    uint64_t implMask;
};
struct TransformDesc {   // cublasLtMatrixTransformDescOpaque_t
    uint32_t magic;
    int32_t scaleType, pointerMode, transA, transB;
};
struct EmulationDesc {   // cublasLtEmulationDescOpaque_t
    uint32_t magic;
    int32_t strategy, specialValuesSupport, mantissaControl, maxMantissaBitCount, mantissaBitOffset;
    int32_t* mantissaBitCountPointer;
};
struct Algo {   // cublasLtMatmulAlgo_t
    uint32_t magic;
    int32_t id;
    uint32_t tile;
    int32_t splitK;
    uint32_t reductionScheme, ctaSwizzling, customOption, stages;
    uint16_t innerShape, clusterShape;
    int32_t computeType, scaleType, aType, bType, cType, dType;
};
static_assert(sizeof(Layout) <= sizeof(cublasLtMatrixLayoutOpaque_t), "layout fits");
static_assert(sizeof(MatmulDesc) <= sizeof(cublasLtMatmulDescOpaque_t), "matmul descriptor fits");
static_assert(sizeof(Preference) <= sizeof(cublasLtMatmulPreferenceOpaque_t), "preference fits");
static_assert(sizeof(TransformDesc) <= sizeof(cublasLtMatrixTransformDescOpaque_t), "transform fits");
static_assert(sizeof(EmulationDesc) <= sizeof(cublasLtEmulationDescOpaque_t), "emulation fits");
static_assert(sizeof(Algo) <= sizeof(cublasLtMatmulAlgo_t), "algo fits");

template <class T, class O> inline T* view(O* o, uint32_t magic) {
    if (!o) return nullptr;
    T* t = reinterpret_cast<T*>(o);
    return t->magic == magic ? t : nullptr;
}
template <class T, class O> inline const T* view(const O* o, uint32_t magic) {
    if (!o) return nullptr;
    const T* t = reinterpret_cast<const T*>(o);
    return t->magic == magic ? t : nullptr;
}
inline Layout* layout(cublasLtMatrixLayout_t l) { return view<Layout>(l, kLayoutMagic); }
inline MatmulDesc* matmul(cublasLtMatmulDesc_t d) { return view<MatmulDesc>(d, kMatmulMagic); }

// ── GPU-resident memory (vgre/core/device_residency.h) ────────────────────────
// cublasLtMatmul's operands: its pointer arguments, each matrix through its layout (in pointer-
// array batch mode the array and every matrix it lists), and the pointers its matmul descriptor
// carries (bias read or, for the bias-gradient epilogues, written; scales read; amax, aux and
// output scales written — a backward epilogue reads its aux: syncing it as written covers that;
// the emulation descriptor's mantissa-bit-count output). ApiHostAccessHooks checks every named
// pointer and descriptor is listed.
struct DescOperand { cublasLtMatmulDesc_t d; };
inline DescOperand desc(cublasLtMatmulDesc_t d) { return {d}; }
struct EmuOperand { cublasLtEmulationDesc_t d; };
inline EmuOperand emu(cublasLtEmulationDesc_t d) { return {d}; }
struct CreatedOperand {};
template <class T> inline CreatedOperand created(T*) { return {}; }   // a create call's out-parameter: host memory
template <class P> struct MatOperand { cublasLtMatrixLayout_t l; P* p; };
template <class P> inline MatOperand<P> mat(cublasLtMatrixLayout_t l, P* p) { return {l, p}; }

inline void hostOperand(const CreatedOperand&) {}
inline void hostOperand(const EmuOperand& o) {
    const EmulationDesc* e = view<EmulationDesc>(o.d, kEmulationMagic);
    if (e && e->mantissaBitCountPointer) ::vgre::core::residency::callRange(e->mantissaBitCountPointer, sizeof(int32_t), true);
}
inline void hostOperand(const DescOperand& o) {
    const MatmulDesc* d = view<MatmulDesc>(o.d, kMatmulMagic);
    if (!d) return;
    const bool biasOut = (d->epilogue & 16u) || d->epilogue == CUBLASLT_EPILOGUE_BGRADA || d->epilogue == CUBLASLT_EPILOGUE_BGRADB;
    using ::vgre::core::residency::callRange;
    if (d->bias) callRange(d->bias, 1, biasOut);
    for (const void* p : {d->aScale, d->bScale, d->cScale, d->dScale, d->auxScale})
        if (p) callRange(p, 1, false);
    for (const void* p : {(const void*)d->amaxD, (const void*)d->aux, (const void*)d->auxAmax, (const void*)d->dOutScale})
        if (p) callRange(p, 1, true);
    if (d->emulation) hostOperand(EmuOperand{d->emulation});
}
template <class P> inline void hostOperand(const MatOperand<P>& o) {
    if (!o.p) return;
    const Layout* l = view<Layout>(o.l, kLayoutMagic);
    if (l && l->batchMode == CUBLASLT_BATCH_MODE_POINTER_ARRAY) {
        ::vgre::core::residency::callRange(o.p, 1, false);   // the array, then each matrix
        void* const* arr = static_cast<void* const*>(const_cast<void*>(static_cast<const void*>(o.p)));
        for (int32_t b = 0; b < l->batchCount; ++b)
            if (arr[b]) ::vgre::core::residency::callRange(arr[b], 1, !std::is_const<P>::value);
        return;
    }
    ::vgre::core::residency::hostPointer(o.p);
}
template <typename T> inline void hostOperand(T* p) { ::vgre::core::residency::hostPointer(p); }
template <typename... A> inline void hostOperands(const A&... a) {
    if (!::vgre::core::residency::anyInstalled()) return;
    (void)std::initializer_list<int>{(hostOperand(a), 0)...};
}

}   // namespace vgre_lt

#define VGRE_LT_OPERANDS(...) ::vgre_lt::hostOperands(__VA_ARGS__)

// ── The place of a call on its stream (vgre/api/library_call.h) ─────────────
VGRE_COPIED_ARGUMENT(cublasLtContext);
VGRE_COPIED_ARGUMENT(cublasLtMatrixLayoutOpaque_t);
VGRE_COPIED_ARGUMENT(cublasLtMatmulDescOpaque_t);
VGRE_COPIED_ARGUMENT(cublasLtMatrixTransformDescOpaque_t);
VGRE_COPIED_ARGUMENT(cublasLtMatmulAlgo_t);
namespace vgre_lt {
inline size_t scalarBytes(int type) {
    return type == CUDA_C_64F ? 16 : type == CUDA_R_64F || type == CUDA_C_32F ? 8 : type == CUDA_R_16F || type == CUDA_R_16BF ? 2 : 4;
}
inline size_t scalarBytes(cublasLtMatmulDesc_t d) { return matmul(d) ? scalarBytes(matmul(d)->scaleType) : 0; }
inline size_t scalarBytes(cublasLtMatrixTransformDesc_t d) {
    const TransformDesc* t = view<TransformDesc>(d, kTransformMagic);
    return t ? scalarBytes(t->scaleType) : 0;
}
}   // namespace vgre_lt
