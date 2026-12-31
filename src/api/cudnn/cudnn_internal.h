// cuDNN internal shared types, enums, structs, and helpers.
// Included by all cudnn_*.cpp split files.

#pragma once

#include "vgre/api/library_call.h"
#include "vgre/core/device_residency.h"
#include <initializer_list>

#include "vgre/advanced/adaptive_execution_engine.h"
#include "vgre/advanced/runtime_profiler.h"
#include "vgre/common/logger.h"
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <cmath>
#include <limits>
#include <algorithm>
#include <mutex>
#include <string>
#include <vector>
#include <deque>
#include <random>
#include "vgre/xla/half.h"
#include "vgre/core/math/fp_quant_gemm.h"
// SIMD is RUNTIME-DISPATCHED: the AVX2 Winograd kernel is compiled
// unconditionally (target attribute) and selected at runtime via CPUID.
#include "vgre/common/simd_dispatch.h"

#if defined(VGRE_SIMD_X86)
// Winograd transform-domain multiply-accumulate: mp[0..35] += gp[.]·dp[.].
// The first 32 lanes use AVX2 FMA; the last 4 are scalar. Runtime-selected.
VGRE_TARGET_AVX2 static inline void vgreWinoMadd36Avx2(
        float* mp, const float* gp, const float* dp) {
    for (int i = 0; i < 32; i += 8) {
        __m256 m = _mm256_loadu_ps(mp + i);
        __m256 g = _mm256_loadu_ps(gp + i);
        __m256 d = _mm256_loadu_ps(dp + i);
        _mm256_storeu_ps(mp + i, _mm256_fmadd_ps(g, d, m));
    }
    for (int i = 32; i < 36; ++i) mp[i] += gp[i] * dp[i];
}
#endif

// Thin RAII timer for cuDNN operations — records AEE and profiler events.
struct VgreDnnTimed {
    const char *name;
    size_t flops;
    size_t bytes;
    std::chrono::steady_clock::time_point t0{std::chrono::steady_clock::now()};
    VgreDnnTimed(const char *n, size_t f, size_t b) : name(n), flops(f), bytes(b) {}
    ~VgreDnnTimed() {
        double ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0).count();
        if (ms <= 0.0) return;
        vgre::advanced::AdaptiveExecutionEngine::instance().recordExecution(
            name, 1, 1, ms, bytes, flops);
        auto &prof = vgre::advanced::RuntimeProfiler::instance();
        if (prof.isEnabled()) {
            vgre::advanced::ProfileEvent pev;
            pev.kernelName   = name;
            pev.durationMs   = ms;
            pev.memoryBytes  = bytes;
            pev.flops        = flops;
            pev.throughputGBps = (bytes > 0) ? (bytes / 1e9) / (ms / 1000.0) : 0.0;
            pev.gflops         = (flops > 0) ? (flops / 1e9) / (ms / 1000.0) : 0.0;
            pev.timestamp    = std::chrono::steady_clock::now();
            prof.recordEvent(pev);
        }
    }
};

// The types, enums, handles and signatures are NVIDIA's (vgre/api/cudnn_shim.h, generated from
// cudnn.h); the descriptors below are the structs the handles point to.
#include "vgre/api/cudnn_shim.h"

// Every entry point returns through done(): a failure becomes this thread's last error string
// and the caller's callback (cudnnSetCallback) hears of it, or of the call when it asked for
// CUDNN_SEV_INFO.
namespace vgre_dnn {
struct Callback {
    std::mutex mu;
    std::atomic<unsigned> mask{0};   // of the installed callback
    unsigned setMask = 0;
    void* udata = nullptr;
    cudnnCallback_t fptr = nullptr;
};
Callback& callback();
std::string& lastError();
cudnnStatus_t report(const char* fn, cudnnStatus_t s);
inline cudnnStatus_t done(const char* fn, cudnnStatus_t s) {
    return s == CUDNN_STATUS_SUCCESS && callback().mask.load(std::memory_order_relaxed) == 0 ? s : report(fn, s);
}
}  // namespace vgre_dnn

static inline bool isSupportedActivationMode(cudnnActivationMode_t mode) {
    switch (mode) {
    case CUDNN_ACTIVATION_SIGMOID:
    case CUDNN_ACTIVATION_RELU:
    case CUDNN_ACTIVATION_TANH:
    case CUDNN_ACTIVATION_CLIPPED_RELU:
    case CUDNN_ACTIVATION_ELU:
    case CUDNN_ACTIVATION_IDENTITY:
    case CUDNN_ACTIVATION_SWISH:
    case CUDNN_ACTIVATION_GELU:
    case CUDNN_ACTIVATION_SELU:
    case CUDNN_ACTIVATION_MISH:
        return true;
    default:
        return false;
    }
}

static inline bool isSupportedNanPropagation(cudnnNanPropagation_t mode) {
    return mode == CUDNN_NOT_PROPAGATE_NAN || mode == CUDNN_PROPAGATE_NAN;
}

// ── INT8 quantization helpers ─────────────────────────────────────────────────
static inline int8_t vgre_round_sat_i8(float value) {
    if (std::isnan(value)) return 0;
    value = std::min(std::max(value, -128.0f), 127.0f);
    return static_cast<int8_t>(std::round(value));
}

// ── Descriptor structs ────────────────────────────────────────────────────────
// n, c, h, w are the 4-d view the operations index (packed NCHW once DnnStage has staged
// the tensor): dims 0 and 1, the product of the middle dims, the last dim. nbDims / dims /
// strides are the tensor as set (strides in elements); nbDims 0 is the packed NCHW tensor
// n, c, h, w (descriptors built inside the shim).
static constexpr int kDnnDimMax = 8;
struct cudnnTensorStruct {
    int n, c, h, w;
    cudnnDataType_t dtype;
    cudnnTensorFormat_t fmt;
    int nbDims = 0;
    int dims[kDnnDimMax] = {0};
    int strides[kDnnDimMax] = {0};
};
using TensorDesc = cudnnTensorStruct;
// k, c, r, s: the 4-d view (r the product of the spatial dims but the last). nbDims / dims are
// the filter as set, K and C first then the spatial dims; fmt NHWC stores it K, spatial, C.
struct cudnnFilterStruct {
    int k, c, r, s;
    cudnnDataType_t dtype;
    cudnnTensorFormat_t fmt = CUDNN_TENSOR_NCHW;
    int nbDims = 0;
    int dims[kDnnDimMax] = {0};
};
using FilterDesc = cudnnFilterStruct;
// The 2-d fields are what the 2-d operations read; nbSpatial / pad / str / dil hold every
// spatial dim as set (2 or 3 of them; for 2 they equal the 2-d fields).
struct cudnnConvolutionStruct {
    int pad_h = 0, pad_w = 0, str_h = 1, str_w = 1, dil_h = 1, dil_w = 1;
    int groupCount = 1;
    cudnnMathType_t mathType = CUDNN_DEFAULT_MATH;
    cudnnReorderType_t reorder = CUDNN_DEFAULT_REORDER;
    cudnnConvolutionMode_t mode = CUDNN_CROSS_CORRELATION;   // CUDNN_CONVOLUTION: the filter flipped
    cudnnDataType_t computeType = CUDNN_DATA_FLOAT;
    int nbSpatial = 2;
    int pad[3] = {0, 0, 0}, str[3] = {1, 1, 1}, dil[3] = {1, 1, 1};
};
using ConvDesc = cudnnConvolutionStruct;
struct cudnnPoolingStruct {
    cudnnPoolingMode_t mode;
    int win_h, win_w, pad_h, pad_w, str_h, str_w;
    cudnnNanPropagation_t nanOpt = CUDNN_NOT_PROPAGATE_NAN;
    int nbSpatial = 2;
    int win[3] = {1, 1, 1}, pad[3] = {0, 0, 0}, str[3] = {1, 1, 1};
};
using PoolDesc = cudnnPoolingStruct;
struct cudnnActivationStruct {
    cudnnActivationMode_t mode = static_cast<cudnnActivationMode_t>(-1);
    cudnnNanPropagation_t nanOpt = CUDNN_NOT_PROPAGATE_NAN;
    double coeff = 0.0;
    double swishBeta = 1.0;
    bool initialized = false;
};
using ActDesc = cudnnActivationStruct;

static inline bool isValidActivationDescriptor(const ActDesc& act) {
    return act.initialized && isSupportedActivationMode(act.mode) &&
           isSupportedNanPropagation(act.nanOpt);
}
// The mask comes from a counter-based hash (splitmix64) of the seed and the number of draws made
// from the generator, so every forward call gets a new mask, as cuDNN's generator does. The
// state is in the caller's `states` buffer (cudnnSetDropoutDescriptor writes it there,
// cudnnRestoreDropoutDescriptor continues from it, and descriptors over one buffer share it);
// a descriptor without a buffer keeps it itself. The caller owns `states`.
struct cudnnDropoutStruct {
    float dropout = 0.0f;
    unsigned long long seed = 0;
    unsigned long long draws = 0;
    void* states = nullptr;
    size_t statesSize = 0;
};
using DropoutDesc = cudnnDropoutStruct;
static constexpr size_t kDropoutStatesBytes = 24;                    // magic, seed, draws
static constexpr unsigned long long kDropoutStatesMagic = 0x5647524544524f50ULL;   // "VGREDROP"

static inline uint64_t dnnSplitmix64(uint64_t x) {   // Steele, Lea, Flood 2014
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
// One draw of a mask: keep(i) is true with probability 1 - dropout, independently per element.
struct DnnDropoutMask {
    uint64_t key = 0;
    double p = 0.0;
    bool keep(uint64_t i) const {
        return p <= 0.0 || static_cast<double>(dnnSplitmix64(key + i * 0x9e3779b97f4a7c15ULL) >> 11) * 0x1p-53 >= p;
    }
    double scale() const { return p >= 1.0 ? 0.0 : 1.0 / (1.0 - p); }
};
// The generator's next mask; advances its state.
static inline DnnDropoutMask dnnNextMask(DropoutDesc* d) {
    DnnDropoutMask m;
    if (!d) return m;
    unsigned long long w[3] = {kDropoutStatesMagic, d->seed, d->draws};
    if (d->states) std::memcpy(w, d->states, sizeof w);
    m.key = dnnSplitmix64(w[1] ^ dnnSplitmix64(w[2]));
    m.p = d->dropout;
    d->draws = ++w[2];
    if (d->states) std::memcpy(d->states, w, sizeof w);
    return m;
}
struct cudnnContext {
    cudaStream_t stream = nullptr;
    int   deviceId = 0;
    bool  deterministicAlgorithms = false;
};
using HandleCtx = cudnnContext;

// ── Tensor layouts and data types ─────────────────────────────────────────────
static inline size_t dnnTypeSize(cudnnDataType_t t) {
    switch (t) {
    case CUDNN_DATA_FLOAT: case CUDNN_DATA_INT32: case CUDNN_DATA_UINT32: return 4;
    case CUDNN_DATA_DOUBLE: case CUDNN_DATA_INT64: return 8;
    case CUDNN_DATA_HALF: case CUDNN_DATA_BFLOAT16: return 2;
    case CUDNN_DATA_INT8: case CUDNN_DATA_UINT8: case CUDNN_DATA_BOOLEAN: return 1;
    case CUDNN_DATA_FP8_E4M3: case CUDNN_DATA_FP8_E5M2: return 1;
    case CUDNN_DATA_INT8x4: case CUDNN_DATA_UINT8x4: return 4;
    case CUDNN_DATA_INT8x32: return 32;
    default: return 0;
    }
}

// Sets a tensor descriptor from its dims and strides (nullptr: packed in `fmt` order, NCHW
// row-major or NHWC channels-last). Checks them as cuDNN does.
static inline cudnnStatus_t dnnSetTensor(TensorDesc* t, cudnnDataType_t dt, cudnnTensorFormat_t fmt,
                                         int nb, const int* dims, const int* strides) {
    if (!t || !dims || nb < 3 || nb > kDnnDimMax || dnnTypeSize(dt) == 0) return CUDNN_STATUS_BAD_PARAM;
    if (fmt != CUDNN_TENSOR_NCHW && fmt != CUDNN_TENSOR_NHWC && fmt != CUDNN_TENSOR_NCHW_VECT_C)
        return CUDNN_STATUS_NOT_SUPPORTED;
    // NCHW_VECT_C: C counts vectors, whose length is in the type (INT8x4, UINT8x4, INT8x32)
    if (fmt == CUDNN_TENSOR_NCHW_VECT_C && dt != CUDNN_DATA_INT8x4 && dt != CUDNN_DATA_UINT8x4 && dt != CUDNN_DATA_INT8x32)
        return CUDNN_STATUS_BAD_PARAM;
    long long elems = 1;
    for (int i = 0; i < nb; ++i) {
        if (dims[i] <= 0 || (strides && strides[i] <= 0)) return CUDNN_STATUS_BAD_PARAM;
        elems *= dims[i];
        if (elems > std::numeric_limits<int>::max()) return CUDNN_STATUS_NOT_SUPPORTED;
    }
    int st[kDnnDimMax];
    if (strides) {
        for (int i = 0; i < nb; ++i) st[i] = strides[i];
    } else if (fmt == CUDNN_TENSOR_NHWC) {   // C fastest, then the spatial dims, N slowest
        int s = 1;
        st[1] = s; s *= dims[1];
        for (int i = nb - 1; i >= 2; --i) { st[i] = s; s *= dims[i]; }
        st[0] = s;
    } else {
        int s = 1;
        for (int i = nb - 1; i >= 0; --i) { st[i] = s; s *= dims[i]; }
    }
    t->nbDims = nb;
    for (int i = 0; i < kDnnDimMax; ++i) { t->dims[i] = i < nb ? dims[i] : 0; t->strides[i] = i < nb ? st[i] : 0; }
    t->n = dims[0]; t->c = dims[1]; t->w = dims[nb - 1];
    t->h = 1;
    for (int i = 2; i < nb - 1; ++i) t->h *= dims[i];
    t->dtype = dt;
    t->fmt = fmt;
    return CUDNN_STATUS_SUCCESS;
}

// The tensor's dims and strides (the legacy n, c, h, w when it was built packed in the shim).
static inline int dnnTensorShape(const TensorDesc* t, int* dims, int* strides) {
    if (t->nbDims > 0) {
        for (int i = 0; i < t->nbDims; ++i) { dims[i] = t->dims[i]; strides[i] = t->strides[i]; }
        return t->nbDims;
    }
    dims[0] = t->n; dims[1] = t->c; dims[2] = t->h; dims[3] = t->w;
    strides[3] = 1; strides[2] = t->w; strides[1] = t->h * t->w; strides[0] = t->c * t->h * t->w;
    return 4;
}

// Packed row-major over its dims: the layout the operations read through n, c, h, w.
static inline bool dnnTensorPacked(const TensorDesc* t) {
    if (t->nbDims == 0) return true;
    long long s = 1;
    for (int i = t->nbDims - 1; i >= 0; --i) {
        if (t->dims[i] != 1 && t->strides[i] != s) return false;
        s *= t->dims[i];
    }
    return true;
}

// The channels in one element of a vector type (NCHW_VECT_C), 1 for the others.
static inline int dnnVectorLength(cudnnDataType_t t) {
    return t == CUDNN_DATA_INT8x4 || t == CUDNN_DATA_UINT8x4 ? 4 : t == CUDNN_DATA_INT8x32 ? 32 : 1;
}
static inline bool dnnIsFloatType(cudnnDataType_t t) {
    return t == CUDNN_DATA_FLOAT || t == CUDNN_DATA_DOUBLE || t == CUDNN_DATA_HALF || t == CUDNN_DATA_BFLOAT16 ||
           t == CUDNN_DATA_FP8_E4M3 || t == CUDNN_DATA_FP8_E5M2;
}
// v rounded to the nearest integer (ties to even) within [lo, hi]; a NaN becomes 0.
static inline double dnnRoundTo(double v, double lo, double hi) {
    if (std::isnan(v)) return 0.0;
    return std::min(std::max(std::nearbyint(v), lo), hi);
}
// One value as double, and back, rounded to the type (integers saturate). i counts values:
// a vector type's element i / 4 or i / 32.
static inline double dnnLoad(cudnnDataType_t t, const void* base, long long i) {
    switch (t) {
    case CUDNN_DATA_FLOAT: return static_cast<const float*>(base)[i];
    case CUDNN_DATA_DOUBLE: return static_cast<const double*>(base)[i];
    case CUDNN_DATA_HALF: return vgre::xla::f16_to_f32(static_cast<const uint16_t*>(base)[i]);
    case CUDNN_DATA_BFLOAT16: return vgre::xla::bf16_to_f32(static_cast<const uint16_t*>(base)[i]);
    case CUDNN_DATA_INT8: case CUDNN_DATA_INT8x4: case CUDNN_DATA_INT8x32: return static_cast<const int8_t*>(base)[i];
    case CUDNN_DATA_UINT8: case CUDNN_DATA_UINT8x4: return static_cast<const uint8_t*>(base)[i];
    case CUDNN_DATA_INT32: return static_cast<const int32_t*>(base)[i];
    case CUDNN_DATA_UINT32: return static_cast<const uint32_t*>(base)[i];
    case CUDNN_DATA_INT64: return static_cast<double>(static_cast<const int64_t*>(base)[i]);
    case CUDNN_DATA_BOOLEAN: return static_cast<const uint8_t*>(base)[i] ? 1.0 : 0.0;
    case CUDNN_DATA_FP8_E4M3: return vgre::quant::e4m3_to_f32(static_cast<const uint8_t*>(base)[i]);
    case CUDNN_DATA_FP8_E5M2: return vgre::quant::e5m2_to_f32(static_cast<const uint8_t*>(base)[i]);
    default: return 0.0;
    }
}
static inline void dnnStore(cudnnDataType_t t, void* base, long long i, double v) {
    switch (t) {
    case CUDNN_DATA_FLOAT: static_cast<float*>(base)[i] = static_cast<float>(v); break;
    case CUDNN_DATA_DOUBLE: static_cast<double*>(base)[i] = v; break;
    case CUDNN_DATA_HALF: static_cast<uint16_t*>(base)[i] = vgre::xla::f32_to_f16(static_cast<float>(v)); break;
    case CUDNN_DATA_BFLOAT16: static_cast<uint16_t*>(base)[i] = vgre::xla::f32_to_bf16(static_cast<float>(v)); break;
    case CUDNN_DATA_INT8: case CUDNN_DATA_INT8x4: case CUDNN_DATA_INT8x32:
        static_cast<int8_t*>(base)[i] = static_cast<int8_t>(dnnRoundTo(v, -128.0, 127.0)); break;
    case CUDNN_DATA_UINT8: case CUDNN_DATA_UINT8x4:
        static_cast<uint8_t*>(base)[i] = static_cast<uint8_t>(dnnRoundTo(v, 0.0, 255.0)); break;
    case CUDNN_DATA_INT32: static_cast<int32_t*>(base)[i] = static_cast<int32_t>(dnnRoundTo(v, -2147483648.0, 2147483647.0)); break;
    case CUDNN_DATA_UINT32: static_cast<uint32_t*>(base)[i] = static_cast<uint32_t>(dnnRoundTo(v, 0.0, 4294967295.0)); break;
    case CUDNN_DATA_INT64:   // the largest double below 2^63
        static_cast<int64_t*>(base)[i] = static_cast<int64_t>(dnnRoundTo(v, -9223372036854775808.0, 9223372036854774784.0)); break;
    case CUDNN_DATA_BOOLEAN: static_cast<uint8_t*>(base)[i] = v != 0.0; break;
    case CUDNN_DATA_FP8_E4M3: static_cast<uint8_t*>(base)[i] = vgre::quant::f32_to_e4m3(static_cast<float>(v)); break;
    case CUDNN_DATA_FP8_E5M2: static_cast<uint8_t*>(base)[i] = vgre::quant::f32_to_e5m2(static_cast<float>(v)); break;
    default: break;
    }
}

// Visits every element of a tensor of `nb` dims in row-major index order: fn(packed index,
// offset at `strides`).
template <typename F>
static inline void dnnForEach(int nb, const int* dims, const int* strides, F&& fn) {
    long long total = 1;
    for (int i = 0; i < nb; ++i) total *= dims[i];
    int idx[kDnnDimMax] = {0};
    long long off = 0;
    for (long long e = 0; e < total; ++e) {
        fn(e, off);
        for (int d = nb - 1; d >= 0; --d) {
            off += strides[d];
            if (++idx[d] < dims[d]) break;
            off -= static_cast<long long>(strides[d]) * dims[d];
            idx[d] = 0;
        }
    }
}

// The tensors of one call as its operation reads them: packed NCHW, and float where the
// data is half or bfloat16 (the operations compute in float, as cuDNN does for those types).
// A tensor already in the form the operation takes is used in place; any other (strides,
// NHWC, half, bfloat16) is copied into a packed buffer before the operation, and the outputs
// copied back into the caller's layout and type after it. A data type the operation does not
// implement is refused (CUDNN_STATUS_NOT_SUPPORTED) instead of being read as another.
// Filters likewise (K, C, spatial; NHWC filters are K, spatial, C).
class DnnStage {
public:
    enum : unsigned { kF32 = 1, kF16 = 2, kBF16 = 4, kI8 = 8, kF64 = 16, kI8Vec = 32, kFloats = kF32 | kF16 | kBF16 };
    explicit DnnStage(unsigned allow) : allow_(allow) {}
    DnnStage(const DnnStage&) = delete;
    DnnStage& operator=(const DnnStage&) = delete;

    const void* in(cudnnTensorDescriptor_t d, const void* p) { return tensor(d, const_cast<void*>(p), false); }
    void* out(cudnnTensorDescriptor_t d, void* p) { return tensor(d, p, true); }
    // flip: the spatial dims reversed (a CUDNN_CONVOLUTION, which is a cross-correlation
    // with the flipped filter).
    const void* filter(cudnnFilterDescriptor_t d, const void* p, bool flip = false) {
        return filt(d, const_cast<void*>(p), false, flip);
    }
    void* filterOut(cudnnFilterDescriptor_t d, void* p, bool flip = false) { return filt(d, p, true, flip); }
    // The descriptor the operation reads (the caller's, when its tensors are used in place).
    cudnnTensorDescriptor_t view(cudnnTensorDescriptor_t d) {
        for (auto& v : tviews_) if (v.orig == d) return &v.desc;
        return d;
    }
    cudnnFilterDescriptor_t viewFilter(cudnnFilterDescriptor_t d) {
        for (auto& v : fviews_) if (v.orig == d) return &v.desc;
        return d;
    }
    cudnnStatus_t status() const { return status_; }
    // After the operation: copies the staged outputs back (only when it succeeded).
    cudnnStatus_t finish(cudnnStatus_t s) {
        if (s != CUDNN_STATUS_SUCCESS) return s;
        for (auto& b : bufs_) {
            if (!b.out) continue;
            const auto* src = b.buf.data();
            dnnForEach(b.nb, b.dims, b.strides, [&](long long e, long long off) {
                off += b.base;
                if (b.convert) dnnStore(b.type, b.user, off, reinterpret_cast<const float*>(src)[e]);
                else std::memcpy(static_cast<uint8_t*>(b.user) + off * b.esz, src + e * b.esz, b.esz);
            });
        }
        return s;
    }

private:
    struct TView { cudnnTensorDescriptor_t orig; TensorDesc desc; };
    struct FView { cudnnFilterDescriptor_t orig; FilterDesc desc; };
    struct Buf {
        void* user; bool out, convert; cudnnDataType_t type; size_t esz; long long base;
        int nb; int dims[kDnnDimMax]; int strides[kDnnDimMax];
        std::vector<uint8_t> buf;
    };
    bool allowed(cudnnDataType_t t) const {
        switch (t) {
        case CUDNN_DATA_FLOAT: return allow_ & kF32;
        case CUDNN_DATA_HALF: return allow_ & kF16;
        case CUDNN_DATA_BFLOAT16: return allow_ & kBF16;
        case CUDNN_DATA_INT8: return allow_ & kI8;
        case CUDNN_DATA_DOUBLE: return allow_ & kF64;
        case CUDNN_DATA_INT8x4: case CUDNN_DATA_INT8x32: return allow_ & kI8Vec;
        default: return false;
        }
    }
    // `base`: the element offset of index 0 (strides may be negative).
    void* stageData(void* p, bool out, cudnnDataType_t type, bool convert, int nb, const int* dims,
                    const int* strides, long long base = 0) {
        if (!p) return p;
        Buf b;
        b.user = p; b.out = out; b.convert = convert; b.type = type; b.nb = nb; b.base = base;
        b.esz = convert ? sizeof(float) : dnnTypeSize(type);
        long long total = 1;
        for (int i = 0; i < nb; ++i) { b.dims[i] = dims[i]; b.strides[i] = strides[i]; total *= dims[i]; }
        b.buf.resize(static_cast<size_t>(total) * b.esz);
        uint8_t* dst = b.buf.data();
        const size_t inEsz = dnnTypeSize(type);
        dnnForEach(nb, dims, strides, [&](long long e, long long off) {
            off += base;
            if (convert) reinterpret_cast<float*>(dst)[e] = static_cast<float>(dnnLoad(type, p, off));
            else std::memcpy(dst + e * inEsz, static_cast<const uint8_t*>(p) + off * inEsz, inEsz);
        });
        bufs_.push_back(std::move(b));
        return bufs_.back().buf.data();
    }
    void* tensor(cudnnTensorDescriptor_t d, void* p, bool out) {
        if (!d || status_ != CUDNN_STATUS_SUCCESS) return p;
        const auto* t = static_cast<const TensorDesc*>(d);
        if (!allowed(t->dtype)) { status_ = CUDNN_STATUS_NOT_SUPPORTED; return p; }
        if (t->dtype == CUDNN_DATA_INT8x4 || t->dtype == CUDNN_DATA_INT8x32) return p;   // the op's own layout
        const bool convert = t->dtype == CUDNN_DATA_HALF || t->dtype == CUDNN_DATA_BFLOAT16;
        if (!convert && dnnTensorPacked(t)) return p;
        int dims[kDnnDimMax] = {0}, strides[kDnnDimMax] = {0};
        const int nb = dnnTensorShape(t, dims, strides);
        bool have = false;
        for (auto& v : tviews_) have |= v.orig == d;
        if (!have) {
            TView v{d, *t};
            if (convert) v.desc.dtype = CUDNN_DATA_FLOAT;
            for (int i = nb - 1, s = 1; i >= 0; --i) { v.desc.strides[i] = s; s *= dims[i]; }   // packed
            v.desc.fmt = CUDNN_TENSOR_NCHW;
            tviews_.push_back(v);
        }
        return stageData(p, out, t->dtype, convert, nb, dims, strides);
    }
    void* filt(cudnnFilterDescriptor_t d, void* p, bool out, bool flip) {
        if (!d || status_ != CUDNN_STATUS_SUCCESS) return p;
        const auto* f = static_cast<const FilterDesc*>(d);
        if (!allowed(f->dtype)) { status_ = CUDNN_STATUS_NOT_SUPPORTED; return p; }
        if (f->dtype == CUDNN_DATA_INT8x4 || f->dtype == CUDNN_DATA_INT8x32) return p;
        const bool convert = f->dtype == CUDNN_DATA_HALF || f->dtype == CUDNN_DATA_BFLOAT16;
        const bool nhwc = f->fmt == CUDNN_TENSOR_NHWC;
        if (!convert && !nhwc && !flip) return p;
        // dims K, C, spatial...; strides of the stored layout (NCHW: as dims; NHWC: K, spatial, C)
        int dims[kDnnDimMax] = {0}, strides[kDnnDimMax] = {0};
        int nb = f->nbDims;
        if (nb == 0) { nb = 4; dims[0] = f->k; dims[1] = f->c; dims[2] = f->r; dims[3] = f->s; }
        else for (int i = 0; i < nb; ++i) dims[i] = f->dims[i];
        int s = 1;
        if (nhwc) {
            strides[1] = s; s *= dims[1];
            for (int i = nb - 1; i >= 2; --i) { strides[i] = s; s *= dims[i]; }
            strides[0] = s;
        } else {
            for (int i = nb - 1; i >= 0; --i) { strides[i] = s; s *= dims[i]; }
        }
        long long base = 0;
        if (flip)
            for (int i = 2; i < nb; ++i) { base += static_cast<long long>(dims[i] - 1) * strides[i]; strides[i] = -strides[i]; }
        bool have = false;
        for (auto& v : fviews_) have |= v.orig == d;
        if (!have) {
            FView v{d, *f};
            if (convert) v.desc.dtype = CUDNN_DATA_FLOAT;
            v.desc.fmt = CUDNN_TENSOR_NCHW;
            fviews_.push_back(v);
        }
        return stageData(p, out, f->dtype, convert, nb, dims, strides, base);
    }
    unsigned allow_;
    cudnnStatus_t status_ = CUDNN_STATUS_SUCCESS;
    std::deque<TView> tviews_;   // deques: the views handed out stay where they are
    std::deque<FView> fviews_;
    std::deque<Buf> bufs_;
};

// ── Convolution over 3 spatial dims ───────────────────────────────────────────
// On packed float tensors N, C, D, H, W (as DnnStage hands them over), filters K, C/groups,
// T, R, S; cross-correlation (a CUDNN_CONVOLUTION's filter comes flipped from the stage).
// dst = alpha * result + beta * dst, as everywhere in cuDNN.
// A tensor's dims (4 for the legacy descriptors) against an operation's spatial dims + 2.
static inline bool dnnRankIs(cudnnTensorDescriptor_t td, int nbSpatial) {
    const auto* t = static_cast<const TensorDesc*>(td);
    return !t || (t->nbDims ? t->nbDims : 4) == nbSpatial + 2;
}
struct DnnShape3 { int n = 0, c = 0, d = 0, h = 0, w = 0; };
static inline bool dnnShape3(cudnnTensorDescriptor_t td, DnnShape3& s) {
    const auto* t = static_cast<const TensorDesc*>(td);
    if (!t || t->nbDims != 5) return false;
    s = {t->dims[0], t->dims[1], t->dims[2], t->dims[3], t->dims[4]};
    return true;
}
static inline void dnnBlend(float* dst, const float* r, size_t n, const void* alpha, const void* beta) {
    const float a = *static_cast<const float*>(alpha), b = *static_cast<const float*>(beta);
    for (size_t i = 0; i < n; ++i) dst[i] = a * r[i] + (b != 0.0f ? b * dst[i] : 0.0f);
}
// The checks the three convolution directions share; the output's spatial dims.
static inline cudnnStatus_t dnnConv3Check(const DnnShape3& x, const FilterDesc* f, const ConvDesc* cv,
                                          const DnnShape3& y, int& T, int& R, int& S) {
    if (!f || f->nbDims != 5 || cv->nbSpatial != 3) return CUDNN_STATUS_BAD_PARAM;
    const int g = cv->groupCount > 0 ? cv->groupCount : 1;
    T = f->dims[2]; R = f->dims[3]; S = f->dims[4];
    if (x.c != f->dims[1] * g || f->dims[0] % g || y.c != f->dims[0] || y.n != x.n) return CUDNN_STATUS_BAD_PARAM;
    const int in[3] = {x.d, x.h, x.w}, k[3] = {T, R, S}, out[3] = {y.d, y.h, y.w};
    for (int i = 0; i < 3; ++i)
        if (out[i] != (in[i] + 2 * cv->pad[i] - cv->dil[i] * (k[i] - 1) - 1) / cv->str[i] + 1)
            return CUDNN_STATUS_BAD_PARAM;
    return CUDNN_STATUS_SUCCESS;
}
// Visits every (output position, filter tap, input position) of the convolution: fn(yi, wi, xi).
template <typename F>
static inline void dnnConv3Taps(const DnnShape3& x, const DnnShape3& y, int K, int Cg, int T, int R, int S,
                                const ConvDesc* cv, F&& fn) {
    const int g = cv->groupCount > 0 ? cv->groupCount : 1, Kg = K / g;
    for (int n = 0; n < y.n; ++n)
    for (int k = 0; k < K; ++k)
    for (int od = 0; od < y.d; ++od)
    for (int oh = 0; oh < y.h; ++oh)
    for (int ow = 0; ow < y.w; ++ow) {
        const size_t yi = ((((size_t)n * K + k) * y.d + od) * y.h + oh) * y.w + ow;
        for (int c = 0; c < Cg; ++c) {
            const int xc = (k / Kg) * Cg + c;
            for (int t = 0; t < T; ++t) {
                const int id = od * cv->str[0] - cv->pad[0] + t * cv->dil[0];
                if (id < 0 || id >= x.d) continue;
                for (int r = 0; r < R; ++r) {
                    const int ih = oh * cv->str[1] - cv->pad[1] + r * cv->dil[1];
                    if (ih < 0 || ih >= x.h) continue;
                    for (int s = 0; s < S; ++s) {
                        const int iw = ow * cv->str[2] - cv->pad[2] + s * cv->dil[2];
                        if (iw < 0 || iw >= x.w) continue;
                        const size_t wi = ((((size_t)k * Cg + c) * T + t) * R + r) * S + s;
                        const size_t xi = ((((size_t)n * x.c + xc) * x.d + id) * x.h + ih) * x.w + iw;
                        fn(yi, wi, xi);
                    }
                }
            }
        }
    }
}
static inline cudnnStatus_t dnnConvNdForward(const void* alpha, const void* beta, cudnnTensorDescriptor_t xd,
                                             const void* x, cudnnFilterDescriptor_t wd, const void* w,
                                             const ConvDesc* cv, cudnnTensorDescriptor_t yd, void* y) {
    DnnShape3 xs, ys;
    if (!alpha || !beta || !x || !w || !y || !dnnShape3(xd, xs) || !dnnShape3(yd, ys)) return CUDNN_STATUS_BAD_PARAM;
    const auto* f = static_cast<const FilterDesc*>(wd);
    if (static_cast<const TensorDesc*>(xd)->dtype != CUDNN_DATA_FLOAT) return CUDNN_STATUS_NOT_SUPPORTED;
    int T, R, S;
    if (cudnnStatus_t e = dnnConv3Check(xs, f, cv, ys, T, R, S)) return e;
    std::vector<float> acc((size_t)ys.n * ys.c * ys.d * ys.h * ys.w, 0.0f);
    const float* xf = static_cast<const float*>(x); const float* wf = static_cast<const float*>(w);
    dnnConv3Taps(xs, ys, f->dims[0], f->dims[1], T, R, S, cv,
                 [&](size_t yi, size_t wi, size_t xi) { acc[yi] += wf[wi] * xf[xi]; });
    dnnBlend(static_cast<float*>(y), acc.data(), acc.size(), alpha, beta);
    return CUDNN_STATUS_SUCCESS;
}
static inline cudnnStatus_t dnnConvNdBackwardData(const void* alpha, const void* beta, cudnnFilterDescriptor_t wd,
                                                  const void* w, cudnnTensorDescriptor_t dyd, const void* dy,
                                                  const ConvDesc* cv, cudnnTensorDescriptor_t dxd, void* dx) {
    DnnShape3 xs, ys;
    if (!alpha || !beta || !w || !dy || !dx || !dnnShape3(dxd, xs) || !dnnShape3(dyd, ys)) return CUDNN_STATUS_BAD_PARAM;
    const auto* f = static_cast<const FilterDesc*>(wd);
    int T, R, S;
    if (cudnnStatus_t e = dnnConv3Check(xs, f, cv, ys, T, R, S)) return e;
    std::vector<float> acc((size_t)xs.n * xs.c * xs.d * xs.h * xs.w, 0.0f);
    const float* dyf = static_cast<const float*>(dy); const float* wf = static_cast<const float*>(w);
    dnnConv3Taps(xs, ys, f->dims[0], f->dims[1], T, R, S, cv,
                 [&](size_t yi, size_t wi, size_t xi) { acc[xi] += wf[wi] * dyf[yi]; });
    dnnBlend(static_cast<float*>(dx), acc.data(), acc.size(), alpha, beta);
    return CUDNN_STATUS_SUCCESS;
}
static inline cudnnStatus_t dnnConvNdBackwardFilter(const void* alpha, const void* beta, cudnnTensorDescriptor_t xd,
                                                    const void* x, cudnnTensorDescriptor_t dyd, const void* dy,
                                                    const ConvDesc* cv, cudnnFilterDescriptor_t dwd, void* dw) {
    DnnShape3 xs, ys;
    if (!alpha || !beta || !x || !dy || !dw || !dnnShape3(xd, xs) || !dnnShape3(dyd, ys)) return CUDNN_STATUS_BAD_PARAM;
    const auto* f = static_cast<const FilterDesc*>(dwd);
    int T, R, S;
    if (cudnnStatus_t e = dnnConv3Check(xs, f, cv, ys, T, R, S)) return e;
    std::vector<float> acc((size_t)f->dims[0] * f->dims[1] * T * R * S, 0.0f);
    const float* xf = static_cast<const float*>(x); const float* dyf = static_cast<const float*>(dy);
    dnnConv3Taps(xs, ys, f->dims[0], f->dims[1], T, R, S, cv,
                 [&](size_t yi, size_t wi, size_t xi) { acc[wi] += xf[xi] * dyf[yi]; });
    dnnBlend(static_cast<float*>(dw), acc.data(), acc.size(), alpha, beta);
    return CUDNN_STATUS_SUCCESS;
}

// ── LRN descriptor ───────────────────────────────────────────────────────────
struct cudnnLRNStruct {
    unsigned lrnN;
    double   lrnAlpha;
    double   lrnBeta;
    double   lrnK;
};
using LRNDesc = cudnnLRNStruct;

// ── Helpers ───────────────────────────────────────────────────────────────────
static inline float applyActivation(float x, const ActDesc& act) {
    if (std::isnan(x))
        return act.nanOpt == CUDNN_PROPAGATE_NAN ? x : 0.0f;
    switch (act.mode) {
    case CUDNN_ACTIVATION_RELU:
        return x > 0.f ? (act.coeff > 0.0 ? std::min(x, static_cast<float>(act.coeff)) : x) : 0.f;
    case CUDNN_ACTIVATION_SIGMOID:      return 1.f / (1.f + expf(-x));
    case CUDNN_ACTIVATION_TANH:         return tanhf(x);
    case CUDNN_ACTIVATION_CLIPPED_RELU: return std::min(std::max(x, 0.f), (float)act.coeff);
    case CUDNN_ACTIVATION_ELU:          return x > 0.f ? x : (float)(act.coeff * (expf(x) - 1.f));
    case CUDNN_ACTIVATION_IDENTITY:     return x;
    case CUDNN_ACTIVATION_SWISH:        return x / (1.f + expf(-static_cast<float>(act.swishBeta) * x));
    case CUDNN_ACTIVATION_GELU: {
        // GELU(x) = x Φ(x) = x/2 · (1 + erf(x/√2)).
        if (std::isinf(x)) return x > 0.f ? x : 0.0f;
        static constexpr float kInvSqrt2 = 0.70710678118654752440f;
        return 0.5f * x * (1.0f + std::erf(x * kInvSqrt2));
    }
    case CUDNN_ACTIVATION_SELU: {
        static constexpr float kAlpha = 1.6732632423543772f;
        static constexpr float kScale = 1.0507009873554805f;
        return kScale * (x > 0.f ? x : kAlpha * (expf(x) - 1.f));
    }
    case CUDNN_ACTIVATION_MISH: {
        float sp = (x > 20.f) ? x : logf(1.f + expf(x));
        return x * tanhf(sp);
    }
    default: return std::numeric_limits<float>::quiet_NaN();
    }
}

// Index helper for NCHW layout: [n,c,h,w] -> flat index
static inline int nchw(int /*N*/, int C, int H, int W, int n, int c, int h, int w) {
    return ((n*C + c)*H + h)*W + w;
}

// ── Direct (naive) convolution — supports group, dilation, stride ─────────────
// Forward: Y[n,k,oh,ow] = Σ_{g,c_local,r,s} X[n, g*Cg+c_local, ih, iw]
//                                           × W[g*Kg+k_local, c_local, r, s]
//   where group g ∈ [0,G), Cg = C/G (input channels per group),
//   Kg = K/G (output channels per group), k_local = k - g*Kg.
//   Depthwise = group G==C==K (Cg=1, Kg=1).
// Filter layout: W[K, C/G, R, S] = W[(k * Cg + c_local) * R * S + r*S + s].
inline void cpuConv2d(
    int N, int C, int H, int W,
    int K, int R, int S,
    int pad_h, int pad_w, int str_h, int str_w, int dil_h, int dil_w,
    const float* input, const float* filter, float* output,
    int groupCount = 1)
{
    int outH = (H + 2*pad_h - dil_h*(R-1) - 1)/str_h + 1;
    int outW = (W + 2*pad_w - dil_w*(S-1) - 1)/str_w + 1;
    int Cg = C / groupCount; // input channels per group
    int Kg = K / groupCount; // output channels per group

    for (int n = 0; n < N; ++n)
    for (int g = 0; g < groupCount; ++g)
    for (int kg = 0; kg < Kg; ++kg) {
        int k = g * Kg + kg;
        for (int oh = 0; oh < outH; ++oh)
        for (int ow = 0; ow < outW; ++ow) {
            float acc = 0.f;
            for (int cg = 0; cg < Cg; ++cg)
            for (int r = 0; r < R; ++r)
            for (int s = 0; s < S; ++s) {
                int ih = oh*str_h + r*dil_h - pad_h;
                int iw = ow*str_w + s*dil_w - pad_w;
                if (ih < 0 || iw < 0 || ih >= H || iw >= W) continue;
                int c = g * Cg + cg;
                acc += input[nchw(N,C,H,W,n,c,ih,iw)] *
                       filter[((k * Cg + cg) * R + r) * S + s];
            }
            output[nchw(N,K,outH,outW,n,k,oh,ow)] = acc;
        }
    }
}

// ── Backward-data: ∂L/∂X = rot180(W) ⊛_full dY ──────────────────────────────
// For group g: dX[n, g*Cg+cg, ih, iw] += Σ_{kg,oh,ow} dY[n,g*Kg+kg,oh,ow]
//                                       × W[(g*Kg+kg)*Cg+cg, r, s]
// where ih = oh*str + r*dil - pad (only when in-bounds).
// Dilation inserts (dil-1) zeros between filter taps:
//   effective filter position at ih,iw: r = (ih + pad - oh*str) / dil (integer).
// Filter layout: W[K, C/G, R, S].
inline void cpuConv2dBackwardData(
    int N, int C, int H, int W,
    int K, int R, int S,
    int pad_h, int pad_w, int str_h, int str_w, int dil_h, int dil_w,
    const float* dy, const float* w, float* dx,
    int groupCount = 1)
{
    int outH = (H + 2*pad_h - dil_h*(R-1) - 1)/str_h + 1;
    int outW = (W + 2*pad_w - dil_w*(S-1) - 1)/str_w + 1;
    int Cg = C / groupCount;
    int Kg = K / groupCount;

    for (int n = 0; n < N; ++n)
    for (int g = 0; g < groupCount; ++g)
    for (int kg = 0; kg < Kg; ++kg) {
        int k = g * Kg + kg;
        for (int oh = 0; oh < outH; ++oh)
        for (int ow = 0; ow < outW; ++ow) {
            float dyVal = dy[nchw(N,K,outH,outW,n,k,oh,ow)];
            for (int cg = 0; cg < Cg; ++cg)
            for (int r = 0; r < R; ++r)
            for (int s = 0; s < S; ++s) {
                int ih = oh*str_h + r*dil_h - pad_h;
                int iw = ow*str_w + s*dil_w - pad_w;
                if (ih < 0 || iw < 0 || ih >= H || iw >= W) continue;
                int c = g * Cg + cg;
                dx[nchw(N,C,H,W,n,c,ih,iw)] +=
                    dyVal * w[((k * Cg + cg) * R + r) * S + s];
            }
        }
    }
}

// ── Backward-filter: ∂L/∂W = X ⊛ dY (cross-correlation) ─────────────────────
// For group g: dW[(g*Kg+kg)*Cg+cg, r, s] +=
//     Σ_{n,oh,ow} X[n, g*Cg+cg, oh*str+r*dil-pad, ow*str+s*dil-pad]
//               × dY[n, g*Kg+kg, oh, ow]
// Dilated filter: effective position (r*dil_h, s*dil_w) in the input.
// Filter layout: W[K, C/G, R, S].
inline void cpuConv2dBackwardFilter(
    int N, int C, int H, int W,
    int K, int R, int S,
    int pad_h, int pad_w, int str_h, int str_w, int dil_h, int dil_w,
    const float* x, const float* dy, float* dw,
    int groupCount = 1)
{
    int outH = (H + 2*pad_h - dil_h*(R-1) - 1)/str_h + 1;
    int outW = (W + 2*pad_w - dil_w*(S-1) - 1)/str_w + 1;
    int Cg = C / groupCount;
    int Kg = K / groupCount;

    for (int n = 0; n < N; ++n)
    for (int g = 0; g < groupCount; ++g)
    for (int kg = 0; kg < Kg; ++kg) {
        int k = g * Kg + kg;
        for (int cg = 0; cg < Cg; ++cg)
        for (int r = 0; r < R; ++r)
        for (int s = 0; s < S; ++s) {
            float acc = 0.f;
            for (int oh = 0; oh < outH; ++oh)
            for (int ow = 0; ow < outW; ++ow) {
                int ih = oh*str_h + r*dil_h - pad_h;
                int iw = ow*str_w + s*dil_w - pad_w;
                if (ih < 0 || iw < 0 || ih >= H || iw >= W) continue;
                int c = g * Cg + cg;
                acc += x[nchw(N,C,H,W,n,c,ih,iw)] *
                       dy[nchw(N,K,outH,outW,n,k,oh,ow)];
            }
            dw[((k * Cg + cg) * R + r) * S + s] += acc;
        }
    }
}

// ── Winograd F(4×4, 3×3) convolution forward pass ──────────────────────────
// Reference: Lavin & Gray 2015, "Fast Algorithms for Convolutional Neural Networks"
// Math: Y_tile = A^T ⊙ [(G·g·G^T) ⊗ (B^T·d·B)] · A
//   where ⊗ denotes element-wise product, g=filter(3×3), d=input-tile(6×6)
//   G(6×3): filter transform; B^T(6×6): input transform; A^T(4×6): output inverse
// FLOP savings: element-wise multiply 36 ops/tile vs 9×16=144 for direct 4×4 output
//   → ~2.25× theoretical speedup for large channel counts (transform overhead amortised)
// Constraints: R=S=3, stride=1, dilation=1, groupCount≥1

// Winograd transform matrices for F(4,3): α = m+r-1 = 6 (tile side)
// B^T (6×6): maps 6×6 input patch to Winograd transform domain
static const float kWinoB[6][6] = {
    { 4.f,  0.f, -5.f,  0.f,  1.f,  0.f},
    { 0.f, -4.f, -4.f,  1.f,  1.f,  0.f},
    { 0.f,  4.f, -4.f, -1.f,  1.f,  0.f},
    { 0.f, -2.f, -1.f,  2.f,  1.f,  0.f},
    { 0.f,  2.f, -1.f, -2.f,  1.f,  0.f},
    { 0.f,  4.f,  0.f, -5.f,  0.f,  1.f}
};

// G (6×3): maps 3×3 filter to Winograd transform domain
static const float kWinoG[6][3] = {
    { 1.f/4.f,    0.f,       0.f      },
    {-1.f/6.f,  -1.f/6.f,  -1.f/6.f  },
    {-1.f/6.f,   1.f/6.f,  -1.f/6.f  },
    { 1.f/24.f,  1.f/12.f,  1.f/6.f  },
    { 1.f/24.f, -1.f/12.f,  1.f/6.f  },
    { 0.f,       0.f,       1.f      }
};

// A^T (4×6): inverse-transforms 6×6 product to 4×4 output tile
static const float kWinoA[4][6] = {
    {1.f, 1.f,  1.f, 1.f,  1.f, 0.f},
    {0.f, 1.f, -1.f, 2.f, -2.f, 0.f},
    {0.f, 1.f,  1.f, 4.f,  4.f, 0.f},
    {0.f, 1.f, -1.f, 8.f, -8.f, 1.f}
};

// g_hat[6×6] = G[6×3] × g[3×3] × G^T[3×6]
static inline void winoFilterTransform(const float g[3][3], float g_hat[6][6]) {
    float tmp[6][3];
    for (int i = 0; i < 6; ++i)
    for (int j = 0; j < 3; ++j) {
        float s = 0.f;
        for (int k = 0; k < 3; ++k) s += kWinoG[i][k] * g[k][j];
        tmp[i][j] = s;
    }
    // g_hat = tmp × G^T  (G^T[k][j] = kWinoG[j][k])
    for (int i = 0; i < 6; ++i)
    for (int j = 0; j < 6; ++j) {
        float s = 0.f;
        for (int k = 0; k < 3; ++k) s += tmp[i][k] * kWinoG[j][k];
        g_hat[i][j] = s;
    }
}

// d_hat[6×6] = B^T[6×6] × d[6×6] × B[6×6]  (B = (B^T)^T)
static inline void winoInputTransform(const float d[6][6], float d_hat[6][6]) {
    float tmp[6][6];
    for (int i = 0; i < 6; ++i)
    for (int j = 0; j < 6; ++j) {
        float s = 0.f;
        for (int k = 0; k < 6; ++k) s += kWinoB[i][k] * d[k][j];
        tmp[i][j] = s;
    }
    // d_hat = tmp × B  (B[k][j] = B^T[j][k] = kWinoB[j][k])
    for (int i = 0; i < 6; ++i)
    for (int j = 0; j < 6; ++j) {
        float s = 0.f;
        for (int k = 0; k < 6; ++k) s += tmp[i][k] * kWinoB[j][k];
        d_hat[i][j] = s;
    }
}

// y[4×4] = A^T[4×6] × m_hat[6×6] × A[6×4]  (A = (A^T)^T)
static inline void winoOutputTransform(const float m_hat[6][6], float y[4][4]) {
    float tmp[4][6];
    for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 6; ++j) {
        float s = 0.f;
        for (int k = 0; k < 6; ++k) s += kWinoA[i][k] * m_hat[k][j];
        tmp[i][j] = s;
    }
    // y = tmp × A  (A[k][j] = A^T[j][k] = kWinoA[j][k])
    for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 4; ++j) {
        float s = 0.f;
        for (int k = 0; k < 6; ++k) s += tmp[i][k] * kWinoA[j][k];
        y[i][j] = s;
    }
}

// cpuWinograd4x4_3x3: Winograd F(4×4,3×3) forward pass.
// Complexity: O(N·G·Kg·Cg·T·36) multiply-adds where T = ⌈outH/4⌉·⌈outW/4⌉
//   vs O(N·K·C·outH·outW·9) for direct — speedup ≈2.25× for large C,K.
// Preconditions: R=S=3, stride=1, dilation=1, groupCount divides C and K.
// Filter layout: W[K, C/G, 3, 3] (K outer, C/G inner).
// Output layout: NCHW; output zeroed by caller.
inline void cpuWinograd4x4_3x3(
    int N, int C, int H, int W,
    int K, int pad_h, int pad_w,
    const float* input, const float* filter, float* output,
    int groupCount = 1)
{
    int Cg   = C / groupCount;
    int Kg   = K / groupCount;
    int outH = H + 2*pad_h - 2;  // R=3: outH = H + 2·pad - (R-1)
    int outW = W + 2*pad_w - 2;
    int nt_h = (outH + 3) / 4;   // tiles needed in H direction
    int nt_w = (outW + 3) / 4;   // tiles needed in W direction

    // Pre-compute filter transforms: g_hat[k][cg] is a flattened 6×6 matrix
    // Layout: g_hat[(k·Cg + cg)·36 + i·6 + j]
    // Invariant: g_hat = G·W[k,cg,:,:]·G^T for each (k, cg)
    std::vector<float> g_hat(static_cast<size_t>(K) * Cg * 36, 0.f);
    for (int k = 0; k < K; ++k)
    for (int cg = 0; cg < Cg; ++cg) {
        float g[3][3];
        const float* fp = filter + (k * Cg + cg) * 9;
        for (int r = 0; r < 3; ++r)
        for (int s = 0; s < 3; ++s)
            g[r][s] = fp[r*3 + s];
        float gh[6][6];
        winoFilterTransform(g, gh);
        float* dst = g_hat.data() + (k * Cg + cg) * 36;
        for (int i = 0; i < 6; ++i)
        for (int j = 0; j < 6; ++j)
            dst[i*6+j] = gh[i][j];
    }

    // Per-tile work: transform, multiply, inverse-transform
    // d_hat[cg·36]: transformed input patches for all Cg channels of this tile
    // m_hat[kg·36]: accumulated element-wise products in transform domain
    std::vector<float> d_hat(static_cast<size_t>(Cg) * 36);
    std::vector<float> m_hat(static_cast<size_t>(Kg) * 36);

    for (int n = 0; n < N; ++n)
    for (int grp = 0; grp < groupCount; ++grp) {
        int cin_base  = grp * Cg;
        int cout_base = grp * Kg;
        for (int th = 0; th < nt_h; ++th)
        for (int tw = 0; tw < nt_w; ++tw) {
            int h0 = th * 4 - pad_h;  // top-left row in original input
            int w0 = tw * 4 - pad_w;  // top-left col in original input

            // Input transform: d_hat[cg] = B^T · patch[cg] · B
            for (int cg = 0; cg < Cg; ++cg) {
                int c = cin_base + cg;
                float patch[6][6];
                for (int pi = 0; pi < 6; ++pi)
                for (int pj = 0; pj < 6; ++pj) {
                    int ih = h0 + pi, iw = w0 + pj;
                    patch[pi][pj] = (ih >= 0 && ih < H && iw >= 0 && iw < W)
                                    ? input[nchw(N,C,H,W,n,c,ih,iw)] : 0.f;
                }
                float dh[6][6];
                winoInputTransform(patch, dh);
                float* dp = d_hat.data() + cg * 36;
                for (int i = 0; i < 36; ++i) dp[i] = (&dh[0][0])[i];
            }

            // Element-wise multiply in transform domain (the Winograd hotspot):
            // m_hat[kg][i] = Σ_{cg} g_hat[cout_base+kg][cg][i] · d_hat[cg][i]
            // AVX2: process 8 transform coefficients per cycle with FMA.
            std::fill(m_hat.begin(), m_hat.end(), 0.f);
            for (int kg = 0; kg < Kg; ++kg) {
                int k = cout_base + kg;
                float* mp = m_hat.data() + kg * 36;
                for (int cg = 0; cg < Cg; ++cg) {
                    const float* gp = g_hat.data() + (k * Cg + cg) * 36;
                    const float* dp = d_hat.data() + cg * 36;
#if defined(VGRE_SIMD_X86)
                    if (vgre::simd::have_avx2()) {
                        vgreWinoMadd36Avx2(mp, gp, dp);
                    } else
#endif
                    { for (int i = 0; i < 36; ++i) mp[i] += gp[i] * dp[i]; }
                }
            }

            // Output inverse transform: y[4×4] = A^T · m_hat[kg] · A
            for (int kg = 0; kg < Kg; ++kg) {
                int k = cout_base + kg;
                float mh[6][6];
                const float* mp = m_hat.data() + kg * 36;
                for (int i = 0; i < 36; ++i) (&mh[0][0])[i] = mp[i];
                float y_tile[4][4];
                winoOutputTransform(mh, y_tile);
                for (int ti = 0; ti < 4; ++ti)
                for (int tj = 0; tj < 4; ++tj) {
                    int oh = th*4 + ti, ow = tw*4 + tj;
                    if (oh < outH && ow < outW)
                        output[nchw(N,K,outH,outW,n,k,oh,ow)] += y_tile[ti][tj];
                }
            }
        }
    }
}

// Activation backward derivative helper
static inline float applyActivationDerivative(float x, float y, const ActDesc& act) {
    if (std::isnan(x) || std::isnan(y))
        return act.nanOpt == CUDNN_PROPAGATE_NAN
            ? std::numeric_limits<float>::quiet_NaN() : 0.0f;
    switch (act.mode) {
    case CUDNN_ACTIVATION_RELU:
        return x > 0.f && (act.coeff <= 0.0 || x < static_cast<float>(act.coeff)) ? 1.f : 0.f;
    case CUDNN_ACTIVATION_SIGMOID: {
        float s = y; return s * (1.f - s);
    }
    case CUDNN_ACTIVATION_TANH: {
        float t = y; return 1.f - t * t;
    }
    case CUDNN_ACTIVATION_CLIPPED_RELU: return (x > 0.f && x < (float)act.coeff) ? 1.f : 0.f;
    case CUDNN_ACTIVATION_ELU: {
        return x > 0.f ? 1.f : (float)(act.coeff * expf(x));
    }
    case CUDNN_ACTIVATION_IDENTITY:     return 1.f;
    case CUDNN_ACTIVATION_SWISH: {
        float sig = 1.f / (1.f + expf(-x));
        return sig + x * sig * (1.f - sig);
    }
    case CUDNN_ACTIVATION_GELU: {
        // d/dx [x Φ(x)] = Φ(x) + x φ(x), where φ is the standard normal PDF.
        if (std::isinf(x)) return x > 0.f ? 1.0f : 0.0f;
        static constexpr float kInvSqrt2 = 0.70710678118654752440f;
        static constexpr float kInvSqrt2Pi = 0.39894228040143267794f;
        const float cdf = 0.5f * (1.0f + std::erf(x * kInvSqrt2));
        const float pdf = kInvSqrt2Pi * std::exp(-0.5f * x * x);
        return cdf + x * pdf;
    }
    case CUDNN_ACTIVATION_SELU: {
        static constexpr float kAlpha = 1.6732632423543772f;
        static constexpr float kScale = 1.0507009873554805f;
        return kScale * (x > 0.f ? 1.f : kAlpha * expf(x));
    }
    case CUDNN_ACTIVATION_MISH: {
        float sp = (x > 20.f) ? x : logf(1.f + expf(x));
        float tsp = tanhf(sp);
        float sig = 1.f / (1.f + expf(-x));
        float sech2 = 1.f - tsp * tsp;
        return tsp + x * sech2 * sig;
    }
    default: return std::numeric_limits<float>::quiet_NaN();
    }
}

// ── OpTensor / ReduceTensor ──────────────────────────────────────────────────
struct cudnnOpTensorStruct {
    cudnnOpTensorOp_t op;
    cudnnDataType_t compType;
    cudnnNanPropagation_t nanOpt;
};
using OpTensorDesc = cudnnOpTensorStruct;

struct cudnnReduceTensorStruct {
    cudnnReduceTensorOp_t op;
    cudnnDataType_t compType;
    cudnnNanPropagation_t nanOpt;
    cudnnReduceTensorIndices_t indices;
    cudnnIndicesType_t indicesType;
};
using ReduceTensorDesc = cudnnReduceTensorStruct;

// ── RNN ──────────────────────────────────────────────────────────────────────
struct cudnnRNNStruct {
    cudnnRNNAlgo_t algo = CUDNN_RNN_ALGO_STANDARD;
    cudnnRNNMode_t mode = CUDNN_RNN_RELU;
    cudnnRNNBiasMode_t biasMode = CUDNN_RNN_DOUBLE_BIAS;
    cudnnDirectionMode_t dirMode = CUDNN_UNIDIRECTIONAL;
    cudnnRNNInputMode_t inputMode = CUDNN_LINEAR_INPUT;
    cudnnDataType_t dataType = CUDNN_DATA_FLOAT;
    cudnnDataType_t mathPrec = CUDNN_DATA_FLOAT;
    cudnnMathType_t mathType = CUDNN_DEFAULT_MATH;
    int inputSize = 0;               // 0: a legacy descriptor, which takes it from x
    int hiddenSize = 0;
    int projSize = 0;                // LSTM: the output's size when it is projected (0 or hiddenSize: not)
    int numLayers = 0;
    cudnnDropoutDescriptor_t dropoutDesc = nullptr;
    unsigned auxFlags = 0;
    cudnnRNNClipMode_t clipMode = CUDNN_RNN_CLIP_NONE;
    cudnnNanPropagation_t clipNanOpt = CUDNN_NOT_PROPAGATE_NAN;
    double lclip = 0.0, rclip = 0.0;
    bool peephole = false;           // VGRE's extension (cudnnRNNSetPeephole): LSTM peephole weights
};
using RNNDesc = cudnnRNNStruct;

struct cudnnRNNDataStruct {
    cudnnDataType_t      dataType    = CUDNN_DATA_FLOAT;
    cudnnRNNDataLayout_t layout      = CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_UNPACKED;
    int                  maxSeqLength = 0;
    int                  batchSize    = 0;
    int                  vectorSize   = 0;
    std::vector<int>     seqLengthArray;
    double               paddingFill  = 0.0;
};

// ── Multi-head attention ─────────────────────────────────────────────────────
struct cudnnAttnStruct {
    unsigned attnMode = CUDNN_ATTN_QUERYMAP_ALL_TO_ONE;
    int nHeads = 0;
    double smScaler = 1.0;
    cudnnDataType_t dataType = CUDNN_DATA_FLOAT, computePrec = CUDNN_DATA_FLOAT;
    cudnnMathType_t mathType = CUDNN_DEFAULT_MATH;
    cudnnDropoutDescriptor_t attnDropout = nullptr, postDropout = nullptr;
    int qSize = 0, kSize = 0, vSize = 0;
    int qProjSize = 0, kProjSize = 0, vProjSize = 0, oProjSize = 0;   // 0: no projection
    int qoMaxSeqLength = 0, kvMaxSeqLength = 0, maxBatchSize = 0, maxBeamSize = 0;
};
struct cudnnSeqDataStruct {
    cudnnDataType_t dataType = CUDNN_DATA_FLOAT;
    int nbDims = 0;
    int dims[CUDNN_SEQDATA_DIM_COUNT] = {0};
    cudnnSeqDataAxis_t axes[CUDNN_SEQDATA_DIM_COUNT] = {};
    std::vector<int> seqLengthArray;     // per batch * beam; empty: every sequence is full
    bool hasPadding = false;             // a null paddingFill leaves the padding untouched
    double paddingFill = 0.0;
};

// ── Tensor transforms ────────────────────────────────────────────────────────
struct cudnnSpatialTransformerStruct {
    cudnnSamplerType_t sampler = CUDNN_SAMPLER_BILINEAR;
    cudnnDataType_t dtype = CUDNN_DATA_FLOAT;   // of theta and the grid
    int n = 0, h = 0, w = 0;                    // of the output
};
struct cudnnTensorTransformStruct {
    unsigned nbDims = 0;
    cudnnTensorFormat_t destFormat = CUDNN_TENSOR_NCHW;
    int padBefore[CUDNN_DIM_MAX] = {0}, padAfter[CUDNN_DIM_MAX] = {0};
    unsigned fold[CUDNN_DIM_MAX - 2] = {1, 1, 1, 1, 1, 1};   // per spatial dim
    cudnnFoldingDirection_t direction = CUDNN_TRANSFORM_FOLD;
};

// GPU-resident memory (vgre/core/device_residency.h) at a dropout, RNN or multi-head attention
// call: the call syncs its pointer arguments and names the descriptors that hold dropout states
// as vgre_dnn::dropout(d), rnn(d) and attn(d) — the generator's state is read and advanced in the
// caller's `states` buffer, so it is synced with the arguments. Tensor, filter and RNN-data
// descriptors (and host arrays of them) hold only shapes and host arrays.
namespace vgre_dnn {
struct StatesOperand { void* a; void* b; };
// The device pointers in a fused-op variant pack (cudnn_fused_ops.cpp).
struct PointersOperand { void* const* p; int n; };
PointersOperand fused(cudnnFusedOpsVariantParamPack_t pack);
inline void* statesOf(cudnnDropoutDescriptor_t d) { return d ? d->states : nullptr; }
inline StatesOperand dropout(cudnnDropoutDescriptor_t d) { return {statesOf(d), nullptr}; }
inline StatesOperand rnn(cudnnRNNDescriptor_t d) { return {d ? statesOf(d->dropoutDesc) : nullptr, nullptr}; }
inline StatesOperand attn(cudnnAttnDescriptor_t d) {
    return {d ? statesOf(d->attnDropout) : nullptr, d ? statesOf(d->postDropout) : nullptr};
}
template <typename T>
inline void hostOperand(T* p) { ::vgre::core::residency::hostPointer(p); }
inline void hostOperand(const StatesOperand& s) {
    if (s.a) hostOperand(s.a);
    if (s.b) hostOperand(s.b);
}
inline void hostOperand(const PointersOperand& s) {
    for (int i = 0; i < s.n; ++i) if (s.p[i]) hostOperand(s.p[i]);
}
template <typename... A>
inline void hostOperands(const A&... a) {
    if (!::vgre::core::residency::anyInstalled()) return;
    (void)std::initializer_list<int>{(hostOperand(a), 0)...};
}
}  // namespace vgre_dnn
#define VGRE_DNN_OPERANDS(...) ::vgre_dnn::hostOperands(__VA_ARGS__)

// ── The place of a call on its handle's stream (vgre/api/library_call.h) ─────
VGRE_COPIED_ARGUMENT(cudnnContext);
VGRE_COPIED_ARGUMENT(cudnnTensorStruct);
VGRE_COPIED_ARGUMENT(cudnnFilterStruct);
VGRE_COPIED_ARGUMENT(cudnnConvolutionStruct);
VGRE_COPIED_ARGUMENT(cudnnPoolingStruct);
VGRE_COPIED_ARGUMENT(cudnnActivationStruct);
VGRE_COPIED_ARGUMENT(cudnnDropoutStruct);
VGRE_COPIED_ARGUMENT(cudnnLRNStruct);
VGRE_COPIED_ARGUMENT(cudnnOpTensorStruct);
VGRE_COPIED_ARGUMENT(cudnnReduceTensorStruct);
VGRE_COPIED_ARGUMENT(cudnnRNNStruct);
VGRE_COPIED_ARGUMENT(cudnnRNNDataStruct);
VGRE_COPIED_ARGUMENT(cudnnAttnStruct);
VGRE_COPIED_ARGUMENT(cudnnSeqDataStruct);
VGRE_COPIED_ARGUMENT(cudnnSpatialTransformerStruct);
VGRE_COPIED_ARGUMENT(cudnnTensorTransformStruct);
namespace vgre_dnn {
inline size_t scaleBytes(const cudnnTensorStruct* t) { return t && t->dtype == CUDNN_DATA_DOUBLE ? 8 : 4; }
// The lengths of cudnnCTCLoss's host arrays; the probabilities are time x batch x classes.
inline int ctcSequences(const cudnnTensorStruct* probs) { return probs && probs->nbDims == 3 ? probs->dims[1] : 0; }
inline int64_t ctcLabels(const cudnnTensorStruct* probs, const int* lengths) {
    int64_t n = 0;
    for (int i = 0; lengths && i < ctcSequences(probs); ++i) n += lengths[i] > 0 ? lengths[i] : 0;
    return n;
}
inline int attnSteps(const cudnnSeqDataStruct* q) {   // the query's time axis: a window per step
    for (int i = 0; q && i < q->nbDims; ++i)
        if (q->axes[i] == CUDNN_SEQDATA_TIME_DIM) return q->dims[i];
    return 0;
}
}  // namespace vgre_dnn
#define VGRE_DNN_CALL(function, handle, ...)                                                              \
    VGRE_LIBRARY_CALL(handle ? handle->stream : nullptr, CUDNN_STATUS_EXECUTION_FAILED_CUDART, function, handle, __VA_ARGS__)
