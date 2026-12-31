// cuBLASLt on NVIDIA's ABI (include/vgre/api/cublaslt_shim.h, generated from cublasLt.h) and the
// definitions of the cuBLAS documentation's cuBLASLt chapter:
//
//   cublasLtMatmul:   Auxtemp = alpha·scaleA·scaleB·op(A)op(B) + beta·scaleC·C + bias
//                     Dtemp   = Epilogue(Auxtemp)           amaxD = absmax(Dtemp)
//                     D       = scaleD·Dtemp                Aux   = scaleAux·Auxtemp
//   with the compute type's accumulator (half / float / double / int32; the FAST_* types round
//   the inputs to half / bfloat16 / TF32 first), the scale type's alpha and beta (pointer modes:
//   scalars, or per-row alpha / beta vectors), every element type cuBLASLt multiplies (half,
//   bfloat16, float, double, int8, int32, complex, FP8 E4M3 / E5M2, FP4 E2M1, planar complex),
//   the matrix orders COL, ROW, COL32 and COL32_2R_4R4, strided and pointer-array batches, the
//   scaling modes (tensorwide, outer vector, 16/32-element block scales in the 128x4-tiled
//   layout with their output-scale quantization, 128-element and 128x128 blocks), the
//   epilogues (bias, ReLU / GELU with the bit-mask / GELU-input aux, their gradients, bias
//   gradients of D, A or B) and the SYRK fill modes;
//   cublasLtMatrixTransform: C = alpha·op(A) + beta·op(B) between any of those layouts.
//
// Descriptors live in the caller-visible opaque storage (lt_descriptors.h). The one algorithm
// (id 0) is the CPU's: its configuration attributes select GPU kernels and do not change the
// result here.
#include "lt_descriptors.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <complex>
#include <cstdarg>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <list>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#if defined(_WIN32)
#include <process.h>
#define VGRE_LT_PID _getpid()
#else
#include <unistd.h>
#define VGRE_LT_PID getpid()
#endif

extern void refSgemm(bool tA, bool tB, int M, int N, int K, float alpha, const float* A, int lda, const float* B,
                     int ldb, float beta, float* C, int ldc);
extern void refDgemm(bool tA, bool tB, int M, int N, int K, double alpha, const double* A, int lda,
                     const double* B, int ldb, double beta, double* C, int ldc);

using namespace vgre_lt;
using cd = std::complex<double>;

struct cublasLtContext {
    uint32_t magic;
};

namespace {

constexpr uint32_t kHandleMagic = 0x4C74486Eu;

// ── number formats: round to nearest even, encode, decode ─────────────────────
struct Fmt {
    int bits, expBits, man, emin;
    double maxFinite;
    bool inf;    // has an infinity (else overflow saturates)
    bool sat;    // conversions saturate to the largest finite value
};
const Fmt kHalf{16, 5, 10, -14, 65504.0, true, false};
const Fmt kBf16{16, 8, 7, -126, 3.3895313892515355e38, true, false};
const Fmt kTf32{19, 8, 10, -126, 3.4028234663852886e38, true, false};
const Fmt kE4M3{8, 4, 3, -6, 448.0, false, true};
const Fmt kE5M2{8, 5, 2, -14, 57344.0, true, true};
const Fmt kE2M1{4, 2, 1, 0, 6.0, false, true};

double roundTo(const Fmt& f, double x) {
    if (std::isnan(x)) return x;
    if (std::isinf(x)) return (f.inf && !f.sat) ? x : std::copysign(f.maxFinite, x);
    const double a = std::fabs(x);
    if (a == 0) return x;
    int e;
    (void)std::frexp(a, &e);
    const int E = std::max(e - 1, f.emin);
    const double q = std::ldexp(1.0, E - f.man);
    const double r = std::nearbyint(a / q) * q;
    if (r > f.maxFinite) return (f.inf && !f.sat) ? std::copysign(HUGE_VAL, x) : std::copysign(f.maxFinite, x);
    return std::copysign(r, x);
}
uint32_t encode(const Fmt& f, double x) {   // x: any value; rounded first
    const double v = roundTo(f, x);
    const uint32_t sign = std::signbit(v) ? 1u << (f.bits - 1) : 0u;
    const uint32_t expOnes = (1u << f.expBits) - 1;
    if (std::isnan(v)) return f.inf ? (expOnes << f.man) | (1u << (f.man - 1)) | sign : ((1u << (f.bits - 1)) - 1) | sign;
    if (std::isinf(v)) return sign | (expOnes << f.man);
    const double a = std::fabs(v);
    if (a == 0) return sign;
    int e;
    (void)std::frexp(a, &e);
    const int E = e - 1;
    if (E < f.emin) return sign | static_cast<uint32_t>(std::ldexp(a, f.man - f.emin));
    const uint32_t field = static_cast<uint32_t>(E - f.emin + 1);
    const uint32_t mant = static_cast<uint32_t>(std::ldexp(a, f.man - E)) - (1u << f.man);
    return sign | (field << f.man) | mant;
}
double decode(const Fmt& f, uint32_t b) {
    const bool neg = (b >> (f.bits - 1)) & 1u;
    const uint32_t expOnes = (1u << f.expBits) - 1;
    const uint32_t field = (b >> f.man) & expOnes, mant = b & ((1u << f.man) - 1);
    double v;
    if (f.inf && field == expOnes) v = mant ? NAN : HUGE_VAL;
    else if (!f.inf && f.bits == 8 && field == expOnes && mant == (1u << f.man) - 1) v = NAN;   // E4M3's NaN
    else if (field == 0) v = std::ldexp(static_cast<double>(mant), f.emin - f.man);
    else v = std::ldexp(1.0 + std::ldexp(static_cast<double>(mant), -f.man), static_cast<int>(field) - 1 + f.emin);
    return neg ? -v : v;
}
double ue4m3(uint8_t b) { return decode(kE4M3, b & 0x7Fu); }
double ue8m0(uint8_t b) { return b == 0xFF ? NAN : std::ldexp(1.0, static_cast<int>(b) - 127); }

// ── element types ─────────────────────────────────────────────────────────────
struct TInfo {
    bool ok = false, cx = false, narrow = false, integer = false;
    int subBits = 0;   // bits of one real (sub-)element
    const Fmt* fmt = nullptr;
};
TInfo tinfo(int t) {
    TInfo i;
    i.ok = true;
    switch (t) {
    case CUDA_R_16F: i.subBits = 16; i.fmt = &kHalf; break;
    case CUDA_C_16F: i.subBits = 16; i.fmt = &kHalf; i.cx = true; break;
    case CUDA_R_16BF: i.subBits = 16; i.fmt = &kBf16; break;
    case CUDA_C_16BF: i.subBits = 16; i.fmt = &kBf16; i.cx = true; break;
    case CUDA_R_32F: i.subBits = 32; break;
    case CUDA_C_32F: i.subBits = 32; i.cx = true; break;
    case CUDA_R_64F: i.subBits = 64; break;
    case CUDA_C_64F: i.subBits = 64; i.cx = true; break;
    case CUDA_R_8I: i.subBits = 8; i.integer = true; break;
    case CUDA_C_8I: i.subBits = 8; i.integer = true; i.cx = true; break;
    case CUDA_R_32I: i.subBits = 32; i.integer = true; break;
    case CUDA_C_32I: i.subBits = 32; i.integer = true; i.cx = true; break;
    case CUDA_R_8F_E4M3: i.subBits = 8; i.fmt = &kE4M3; i.narrow = true; break;
    case CUDA_R_8F_E5M2: i.subBits = 8; i.fmt = &kE5M2; i.narrow = true; break;
    case CUDA_R_4F_E2M1: i.subBits = 4; i.fmt = &kE2M1; i.narrow = true; break;
    default: i.ok = false;
    }
    return i;
}
// a real sub-element at index `idx` (in sub-elements) from `base`
double loadSub(int type, const uint8_t* base, int64_t idx) {
    switch (type) {
    case CUDA_R_16F: case CUDA_C_16F: case CUDA_R_16BF: case CUDA_C_16BF: {
        uint16_t h;
        std::memcpy(&h, base + idx * 2, 2);
        return decode(type == CUDA_R_16F || type == CUDA_C_16F ? kHalf : kBf16, h);
    }
    case CUDA_R_32F: case CUDA_C_32F: { float f; std::memcpy(&f, base + idx * 4, 4); return f; }
    case CUDA_R_64F: case CUDA_C_64F: { double d; std::memcpy(&d, base + idx * 8, 8); return d; }
    case CUDA_R_8I: case CUDA_C_8I: return static_cast<int8_t>(base[idx]);
    case CUDA_R_32I: case CUDA_C_32I: { int32_t v; std::memcpy(&v, base + idx * 4, 4); return v; }
    case CUDA_R_8F_E4M3: return decode(kE4M3, base[idx]);
    case CUDA_R_8F_E5M2: return decode(kE5M2, base[idx]);
    case CUDA_R_4F_E2M1: return decode(kE2M1, (idx & 1) ? base[idx >> 1] >> 4 : base[idx >> 1] & 0xFu);
    }
    return 0;
}
void storeSub(int type, uint8_t* base, int64_t idx, double v) {
    switch (type) {
    case CUDA_R_16F: case CUDA_C_16F: case CUDA_R_16BF: case CUDA_C_16BF: {
        const uint16_t h = static_cast<uint16_t>(encode(type == CUDA_R_16F || type == CUDA_C_16F ? kHalf : kBf16, v));
        std::memcpy(base + idx * 2, &h, 2);
        return;
    }
    case CUDA_R_32F: case CUDA_C_32F: { const float f = static_cast<float>(v); std::memcpy(base + idx * 4, &f, 4); return; }
    case CUDA_R_64F: case CUDA_C_64F: std::memcpy(base + idx * 8, &v, 8); return;
    case CUDA_R_8I: case CUDA_C_8I: {   // round to nearest even, saturate
        const double r = std::isnan(v) ? 0 : std::nearbyint(std::min(127.0, std::max(-128.0, v)));
        base[idx] = static_cast<uint8_t>(static_cast<int8_t>(r));
        return;
    }
    case CUDA_R_32I: case CUDA_C_32I: {
        const double r = std::isnan(v) ? 0 : std::nearbyint(std::min(2147483647.0, std::max(-2147483648.0, v)));
        const int32_t i = static_cast<int32_t>(r);
        std::memcpy(base + idx * 4, &i, 4);
        return;
    }
    case CUDA_R_8F_E4M3: base[idx] = static_cast<uint8_t>(encode(kE4M3, v)); return;
    case CUDA_R_8F_E5M2: base[idx] = static_cast<uint8_t>(encode(kE5M2, v)); return;
    case CUDA_R_4F_E2M1: {
        const uint8_t n = static_cast<uint8_t>(encode(kE2M1, v));
        uint8_t& b = base[idx >> 1];
        b = (idx & 1) ? static_cast<uint8_t>((b & 0x0Fu) | (n << 4)) : static_cast<uint8_t>((b & 0xF0u) | n);
        return;
    }
    }
}
// the value an int32 accumulator wraps to (int32 C / D written exactly, not through double)
void storeInt32Exact(uint8_t* base, int64_t idx, int64_t v) {
    const int32_t i = static_cast<int32_t>(static_cast<uint32_t>(static_cast<uint64_t>(v)));
    std::memcpy(base + idx * 4, &i, 4);
}

// ── matrices: a layout, a base pointer, element (r, c) of a batch ─────────────
struct Mat {
    const Layout* l = nullptr;
    TInfo t;
    uint8_t* base = nullptr;   // this batch's matrix

    int64_t off(int64_t r, int64_t c) const {
        switch (l->order) {
        case CUBLASLT_ORDER_ROW: return r * l->ld + c;
        case CUBLASLT_ORDER_COL32: return (c / 32) * l->ld + r * 32 + c % 32;
        case CUBLASLT_ORDER_COL32_2R_4R4: {
            const int64_t rr = r % 32;
            return (c / 32) * l->ld + (r / 32) * 1024 + ((((rr % 8) / 2) * 4 + rr / 8) * 2 + rr % 2) * 32 + c % 32;
        }
        default: return r + c * l->ld;
        }
    }
    cd get(int64_t r, int64_t c) const {
        const int64_t o = off(r, c);
        if (!t.cx) return {loadSub(l->type, base, o), 0.0};
        if (l->planeOffset) return {loadSub(l->type, base, o), loadSub(l->type, base + l->planeOffset, o)};
        return {loadSub(l->type, base, 2 * o), loadSub(l->type, base, 2 * o + 1)};
    }
    void set(int64_t r, int64_t c, cd v) const {
        const int64_t o = off(r, c);
        if (!t.cx) { storeSub(l->type, base, o, v.real()); return; }
        if (l->planeOffset) {
            storeSub(l->type, base, o, v.real());
            storeSub(l->type, base + l->planeOffset, o, v.imag());
            return;
        }
        storeSub(l->type, base, 2 * o, v.real());
        storeSub(l->type, base, 2 * o + 1, v.imag());
    }
};
// the matrix of batch `b` (strided: offset in elements, planar complex in real sub-elements)
uint8_t* batchBase(const Layout* l, const void* p, int b) {
    if (!p) return nullptr;
    if (l->batchMode == CUBLASLT_BATCH_MODE_POINTER_ARRAY)
        return static_cast<uint8_t*>(static_cast<void* const*>(const_cast<void*>(p))[b]);
    const TInfo t = tinfo(l->type);
    const int64_t subs = l->batchStride * b * ((t.cx && !l->planeOffset) ? 2 : 1);
    return static_cast<uint8_t*>(const_cast<void*>(p)) + subs * t.subBits / 8;
}
// smallest legal leading dimension (0 = any)
bool ldOk(const Layout* l, bool broadcastOk) {
    const int64_t r = static_cast<int64_t>(l->rows), c = static_cast<int64_t>(l->cols);
    if (l->ld < 0) return false;
    if (broadcastOk && l->ld == 0) return true;
    switch (l->order) {
    case CUBLASLT_ORDER_COL: return l->ld >= std::max<int64_t>(1, r);
    case CUBLASLT_ORDER_ROW: return l->ld >= std::max<int64_t>(1, c);
    case CUBLASLT_ORDER_COL32: return l->ld >= 32 * r;
    case CUBLASLT_ORDER_COL32_2R_4R4: return l->ld >= 32 * ((r + 31) / 32 * 32);
    }
    return false;
}

// a scalar of the scale type
cd loadScalar(int type, const void* p, int64_t i = 0) {
    const uint8_t* b = static_cast<const uint8_t*>(p);
    const TInfo t = tinfo(type);
    if (!t.cx) return {loadSub(type, b, i), 0.0};
    return {loadSub(type, b, 2 * i), loadSub(type, b, 2 * i + 1)};
}
// a value rounded to the precision of a type (the scale type of the epilogue's arithmetic)
double roundReal(int type, double v) {
    switch (type) {
    case CUDA_R_16F: case CUDA_C_16F: return roundTo(kHalf, v);
    case CUDA_R_16BF: case CUDA_C_16BF: return roundTo(kBf16, v);
    case CUDA_R_32F: case CUDA_C_32F: return static_cast<float>(v);
    default: return v;
    }
}
cd roundScale(int type, cd v) { return {roundReal(type, v.real()), roundReal(type, v.imag())}; }

// ── logging (CUBLASLT_LOG_LEVEL / _MASK / _FILE, cublasLtLogger*) ─────────────
struct Logger {
    std::mutex mu;
    int mask = 0;
    bool disabled = false, init = false;
    FILE* file = nullptr;
    bool ownFile = false;
    cublasLtLoggerCallback_t callback = nullptr;
};
Logger& logger() {
    static Logger* l = new Logger;   // kept alive past static destruction
    return *l;
}
int maskForLevel(int level) { return level <= 0 ? 0 : (1 << std::min(level, 5)) - 1; }
void openLogFile(Logger& L, const char* name) {
    std::string path;
    for (const char* p = name; *p; ++p) {
        if (p[0] == '%' && p[1] == 'i') { path += std::to_string(VGRE_LT_PID); ++p; }
        else path += *p;
    }
    if (FILE* f = std::fopen(path.c_str(), "a")) {
        if (L.ownFile && L.file) std::fclose(L.file);
        L.file = f;
        L.ownFile = true;
    }
}
void initLogger(Logger& L) {   // with L.mu held
    if (L.init) return;
    L.init = true;
    if (const char* lv = std::getenv("CUBLASLT_LOG_LEVEL")) L.mask = maskForLevel(std::atoi(lv));
    if (const char* m = std::getenv("CUBLASLT_LOG_MASK")) L.mask = std::atoi(m);
    if (const char* f = std::getenv("CUBLASLT_LOG_FILE")) openLogFile(L, f);
}
const char* levelName(int level) {
    static const char* n[] = {"", "Error", "Trace", "Hints", "Info", "Api"};
    return level >= 1 && level <= 5 ? n[level] : "";
}
void ltLog(int level, const char* fn, const char* fmt, ...) {
    Logger& L = logger();
    cublasLtLoggerCallback_t cb;
    char msg[512];
    {
        std::lock_guard<std::mutex> lk(L.mu);
        initLogger(L);
        if (L.disabled || !(L.mask & (1 << (level - 1)))) return;
        va_list ap;
        va_start(ap, fmt);
        std::vsnprintf(msg, sizeof msg, fmt, ap);
        va_end(ap);
        cb = L.callback;
        if (!cb) {
            FILE* f = L.file ? L.file : stdout;
            std::fprintf(f, "[cublasLt][%d][%s][%s] %s\n", static_cast<int>(VGRE_LT_PID), levelName(level), fn, msg);
            std::fflush(f);
        }
    }
    if (cb) cb(level, fn, msg);
}
cublasStatus_t fail(const char* fn, cublasStatus_t s, const char* why) {
    ltLog(1, fn, "%s: %s", cublasGetStatusName(s), why);
    return s;
}

// ── heuristics cache ─────────────────────────────────────────────────────────
struct HeuristicsCache {
    std::mutex mu;
    size_t capacity = 8192;
    bool init = false;
    std::list<std::string> lru;
    std::unordered_map<std::string, std::list<std::string>::iterator> map;
    void setup() {
        if (init) return;
        init = true;
        if (const char* c = std::getenv("CUBLASLT_HEURISTICS_CACHE_CAPACITY")) capacity = std::strtoull(c, nullptr, 10);
    }
    // true when `key` was cached (a hit); records it
    bool touch(const std::string& key) {
        std::lock_guard<std::mutex> lk(mu);
        setup();
        if (capacity == 0) return false;
        auto it = map.find(key);
        if (it != map.end()) {
            lru.splice(lru.begin(), lru, it->second);
            return true;
        }
        while (lru.size() >= capacity) {
            map.erase(lru.back());
            lru.pop_back();
        }
        lru.push_front(key);
        map[key] = lru.begin();
        return false;
    }
    void resize(size_t c) {
        std::lock_guard<std::mutex> lk(mu);
        setup();
        capacity = c;
        while (lru.size() > capacity) {
            map.erase(lru.back());
            lru.pop_back();
        }
    }
};
HeuristicsCache& hcache() {
    static HeuristicsCache* c = new HeuristicsCache;
    return *c;
}
std::atomic<unsigned> g_cpuMask{0};
std::once_flag g_cpuMaskEnv;

// ── attributes: a field's bytes, set / get with cuBLASLt's size rules ─────────
struct Field {
    void* p;
    size_t size;
};
cublasStatus_t setField(Field f, const void* buf, size_t n) {
    if (!f.p) return CUBLAS_STATUS_INVALID_VALUE;
    if (!buf || n != f.size) return CUBLAS_STATUS_INVALID_VALUE;
    std::memcpy(f.p, buf, n);
    return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t getField(const void* src, size_t size, void* buf, size_t n, size_t* written) {
    if (!src) return CUBLAS_STATUS_INVALID_VALUE;
    if (n == 0) {
        if (!written) return CUBLAS_STATUS_INVALID_VALUE;
        *written = size;
        return CUBLAS_STATUS_SUCCESS;
    }
    if (!buf || n != size) return CUBLAS_STATUS_INVALID_VALUE;
    std::memcpy(buf, src, size);
    if (written) *written = size;
    return CUBLAS_STATUS_SUCCESS;
}
template <class T> Field fld(T& v) { return {&v, sizeof(T)}; }

Field layoutField(Layout* l, int attr) {
    switch (attr) {
    case CUBLASLT_MATRIX_LAYOUT_TYPE: return fld(l->type);
    case CUBLASLT_MATRIX_LAYOUT_ORDER: return fld(l->order);
    case CUBLASLT_MATRIX_LAYOUT_ROWS: return fld(l->rows);
    case CUBLASLT_MATRIX_LAYOUT_COLS: return fld(l->cols);
    case CUBLASLT_MATRIX_LAYOUT_LD: return fld(l->ld);
    case CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT: return fld(l->batchCount);
    case CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET: return fld(l->batchStride);
    case CUBLASLT_MATRIX_LAYOUT_PLANE_OFFSET: return fld(l->planeOffset);
    case CUBLASLT_MATRIX_LAYOUT_BATCH_MODE: return fld(l->batchMode);
    }
    return {nullptr, 0};
}
Field matmulField(MatmulDesc* d, int attr) {
    switch (attr) {
    case CUBLASLT_MATMUL_DESC_COMPUTE_TYPE: return fld(d->computeType);
    case CUBLASLT_MATMUL_DESC_SCALE_TYPE: return fld(d->scaleType);
    case CUBLASLT_MATMUL_DESC_POINTER_MODE: return fld(d->pointerMode);
    case CUBLASLT_MATMUL_DESC_TRANSA: return fld(d->transA);
    case CUBLASLT_MATMUL_DESC_TRANSB: return fld(d->transB);
    case CUBLASLT_MATMUL_DESC_TRANSC: return fld(d->transC);
    case CUBLASLT_MATMUL_DESC_FILL_MODE: return fld(d->fillMode);
    case CUBLASLT_MATMUL_DESC_EPILOGUE: return fld(d->epilogue);
    case CUBLASLT_MATMUL_DESC_BIAS_POINTER: return fld(d->bias);
    case CUBLASLT_MATMUL_DESC_BIAS_BATCH_STRIDE: return fld(d->biasBatchStride);
    case CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_POINTER: return fld(d->aux);
    case CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_LD: return fld(d->auxLd);
    case CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_BATCH_STRIDE: return fld(d->auxBatchStride);
    case CUBLASLT_MATMUL_DESC_ALPHA_VECTOR_BATCH_STRIDE: return fld(d->alphaVectorBatchStride);
    case CUBLASLT_MATMUL_DESC_SM_COUNT_TARGET: return fld(d->smCountTarget);
    case CUBLASLT_MATMUL_DESC_A_SCALE_POINTER: return fld(d->aScale);
    case CUBLASLT_MATMUL_DESC_B_SCALE_POINTER: return fld(d->bScale);
    case CUBLASLT_MATMUL_DESC_C_SCALE_POINTER: return fld(d->cScale);
    case CUBLASLT_MATMUL_DESC_D_SCALE_POINTER: return fld(d->dScale);
    case CUBLASLT_MATMUL_DESC_AMAX_D_POINTER: return fld(d->amaxD);
    case CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_DATA_TYPE: return fld(d->auxDataType);
    case CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_SCALE_POINTER: return fld(d->auxScale);
    case CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_AMAX_POINTER: return fld(d->auxAmax);
    case CUBLASLT_MATMUL_DESC_FAST_ACCUM: return fld(d->fastAccum);
    case CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE: return fld(d->biasDataType);
    case CUBLASLT_MATMUL_DESC_A_SCALE_MODE: return fld(d->aScaleMode);
    case CUBLASLT_MATMUL_DESC_B_SCALE_MODE: return fld(d->bScaleMode);
    case CUBLASLT_MATMUL_DESC_C_SCALE_MODE: return fld(d->cScaleMode);
    case CUBLASLT_MATMUL_DESC_D_SCALE_MODE: return fld(d->dScaleMode);
    case CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_SCALE_MODE: return fld(d->auxScaleMode);
    case CUBLASLT_MATMUL_DESC_D_OUT_SCALE_POINTER: return fld(d->dOutScale);
    case CUBLASLT_MATMUL_DESC_D_OUT_SCALE_MODE: return fld(d->dOutScaleMode);
    case CUBLASLT_MATMUL_DESC_EMULATION_DESCRIPTOR: return fld(d->emulation);
    }
    return {nullptr, 0};
}
Field prefField(Preference* p, int attr) {
    switch (attr) {
    case CUBLASLT_MATMUL_PREF_SEARCH_MODE: return fld(p->searchMode);
    case CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES: return fld(p->maxWorkspaceBytes);
    case CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK: return fld(p->reductionSchemeMask);
    case CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES: return fld(p->minAlignment[0]);
    case CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES: return fld(p->minAlignment[1]);
    case CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES: return fld(p->minAlignment[2]);
    case CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES: return fld(p->minAlignment[3]);
    case CUBLASLT_MATMUL_PREF_MAX_WAVES_COUNT: return fld(p->maxWavesCount);
    case CUBLASLT_MATMUL_PREF_IMPL_MASK: return fld(p->implMask);
    }
    return {nullptr, 0};
}
Field transformField(TransformDesc* t, int attr) {
    switch (attr) {
    case CUBLASLT_MATRIX_TRANSFORM_DESC_SCALE_TYPE: return fld(t->scaleType);
    case CUBLASLT_MATRIX_TRANSFORM_DESC_POINTER_MODE: return fld(t->pointerMode);
    case CUBLASLT_MATRIX_TRANSFORM_DESC_TRANSA: return fld(t->transA);
    case CUBLASLT_MATRIX_TRANSFORM_DESC_TRANSB: return fld(t->transB);
    }
    return {nullptr, 0};
}
Field emulationField(EmulationDesc* e, int attr) {
    switch (attr) {
    case CUBLASLT_EMULATION_DESC_STRATEGY: return fld(e->strategy);
    case CUBLASLT_EMULATION_DESC_SPECIAL_VALUES_SUPPORT: return fld(e->specialValuesSupport);
    case CUBLASLT_EMULATION_DESC_FIXEDPOINT_MANTISSA_CONTROL: return fld(e->mantissaControl);
    case CUBLASLT_EMULATION_DESC_FIXEDPOINT_MAX_MANTISSA_BIT_COUNT: return fld(e->maxMantissaBitCount);
    case CUBLASLT_EMULATION_DESC_FIXEDPOINT_MANTISSA_BIT_OFFSET: return fld(e->mantissaBitOffset);
    case CUBLASLT_EMULATION_DESC_FIXEDPOINT_MANTISSA_BIT_COUNT_POINTER: return fld(e->mantissaBitCountPointer);
    }
    return {nullptr, 0};
}
Field algoField(Algo* a, int attr) {
    switch (attr) {
    case CUBLASLT_ALGO_CONFIG_ID: return fld(a->id);
    case CUBLASLT_ALGO_CONFIG_TILE_ID: return fld(a->tile);
    case CUBLASLT_ALGO_CONFIG_SPLITK_NUM: return fld(a->splitK);
    case CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME: return fld(a->reductionScheme);
    case CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING: return fld(a->ctaSwizzling);
    case CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION: return fld(a->customOption);
    case CUBLASLT_ALGO_CONFIG_STAGES_ID: return fld(a->stages);
    case CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID: return fld(a->innerShape);
    case CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID: return fld(a->clusterShape);
    }
    return {nullptr, 0};
}

// ── compute types ─────────────────────────────────────────────────────────────
enum class Acc { Half, Float, Double, Int32, Bad };
Acc accOf(int ct) {
    switch (ct) {
    case CUBLAS_COMPUTE_16F: case CUBLAS_COMPUTE_16F_PEDANTIC: return Acc::Half;
    case CUBLAS_COMPUTE_32F: case CUBLAS_COMPUTE_32F_PEDANTIC: case CUBLAS_COMPUTE_32F_FAST_16F:
    case CUBLAS_COMPUTE_32F_FAST_16BF: case CUBLAS_COMPUTE_32F_FAST_TF32: case CUBLAS_COMPUTE_32F_EMULATED_16BFX9:
        return Acc::Float;
    case CUBLAS_COMPUTE_64F: case CUBLAS_COMPUTE_64F_PEDANTIC: case CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT:
        return Acc::Double;
    case CUBLAS_COMPUTE_32I: case CUBLAS_COMPUTE_32I_PEDANTIC: return Acc::Int32;
    }
    return Acc::Bad;
}
const Fmt* inputRounding(int ct) {   // the FAST_* compute types multiply rounded inputs
    switch (ct) {
    case CUBLAS_COMPUTE_32F_FAST_16F: return &kHalf;
    case CUBLAS_COMPUTE_32F_FAST_16BF: return &kBf16;
    case CUBLAS_COMPUTE_32F_FAST_TF32: return &kTf32;
    }
    return nullptr;
}
bool scaleTypeOk(int st) {
    switch (st) {
    case CUDA_R_16F: case CUDA_R_16BF: case CUDA_R_32F: case CUDA_R_64F: case CUDA_R_32I: case CUDA_C_32F:
    case CUDA_C_64F:
        return true;
    }
    return false;
}

// the numbers cuBLASLt's types may hold in a matmul (A/B inputs, C/D outputs) for an accumulator
cublasStatus_t typesOk(Acc acc, int st, int at, int bt, int ct, int dt) {
    const TInfo a = tinfo(at), b = tinfo(bt), c = tinfo(ct), d = tinfo(dt), s = tinfo(st);
    if (!a.ok || !b.ok || !c.ok || !d.ok || !scaleTypeOk(st) || acc == Acc::Bad) return CUBLAS_STATUS_NOT_SUPPORTED;
    if (a.cx != b.cx || a.cx != c.cx || a.cx != d.cx || a.cx != s.cx) return CUBLAS_STATUS_NOT_SUPPORTED;
    if (at == CUDA_R_32I || at == CUDA_C_32I || bt == CUDA_R_32I || bt == CUDA_C_32I) return CUBLAS_STATUS_NOT_SUPPORTED;
    switch (acc) {
    case Acc::Half:
        if ((at != CUDA_R_16F && at != CUDA_C_16F) || (bt != CUDA_R_16F && bt != CUDA_C_16F)) return CUBLAS_STATUS_NOT_SUPPORTED;
        break;
    case Acc::Int32:
        if (!a.integer || !b.integer || a.subBits != 8 || b.subBits != 8 || !c.integer || !d.integer ||
            (st != CUDA_R_32I && st != CUDA_R_32F))
            return CUBLAS_STATUS_NOT_SUPPORTED;
        break;
    case Acc::Double:
        if (a.subBits != 64 || b.subBits != 64 || a.integer) return CUBLAS_STATUS_NOT_SUPPORTED;
        break;
    case Acc::Float:
        if (a.subBits == 64 || b.subBits == 64) return CUBLAS_STATUS_NOT_SUPPORTED;
        break;
    default: return CUBLAS_STATUS_NOT_SUPPORTED;
    }
    return CUBLAS_STATUS_SUCCESS;
}

// ── scale factor layouts ──────────────────────────────────────────────────────
// 16/32-element block scales: 128x4 tiles of (outer, inner) scale factors, tiles row-major
int64_t tiledIndex(int64_t outer, int64_t inner, int64_t innerCount) {
    const int64_t innerDim = (innerCount + 3) / 4 * 4;
    return ((inner / 4) * 4 + (outer / 128) * innerDim) * 128 + (outer % 32) * 16 + ((outer % 128) / 32) * 4 + inner % 4;
}
int blockOf(int mode) {
    return mode == CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3 ? 16 : mode == CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0 ? 32 : 0;
}
// the scale factor of element (outer, k) of A (outer = M index) or B (outer = N index)
struct OperandScale {
    int mode = CUBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F;
    const void* p = nullptr;
    bool narrow = false;
    int64_t outerCount = 0, K = 0;
    double tensor() const {   // the tensorwide factor (scalar mode)
        return (mode == CUBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F && p && narrow) ? *static_cast<const float*>(p) : 1.0;
    }
    double at(int64_t outer, int64_t k) const {   // the per-element factor of the other modes
        if (!p) return 1.0;
        const float* f = static_cast<const float*>(p);
        const uint8_t* u = static_cast<const uint8_t*>(p);
        switch (mode) {
        case CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3: return ue4m3(u[tiledIndex(outer, k / 16, (K + 15) / 16)]);
        case CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0: return ue8m0(u[tiledIndex(outer, k / 32, (K + 31) / 32)]);
        case CUBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F: return f[outer];
        case CUBLASLT_MATMUL_MATRIX_SCALE_VEC128_32F: return f[outer + (k / 128) * outerCount];
        case CUBLASLT_MATMUL_MATRIX_SCALE_BLK128x128_32F: {
            const int64_t L4 = ((K + 127) / 128 + 3) / 4 * 4;
            return f[k / 128 + (outer / 128) * L4];
        }
        }
        return 1.0;
    }
};

inline double gelu(double x) { return 0.5 * x * (1.0 + std::tanh(0.7978845608028654 * (x + 0.044715 * x * x * x))); }
inline double dgelu(double x) {
    const double c = 0.7978845608028654, k = 0.044715;
    const double th = std::tanh(c * (x + k * x * x * x));
    return 0.5 * (1.0 + th) + 0.5 * x * (1.0 - th * th) * c * (1.0 + 3.0 * k * x * x);
}

bool epilogueKnown(uint32_t e) {
    switch (e) {
    case CUBLASLT_EPILOGUE_DEFAULT: case CUBLASLT_EPILOGUE_RELU: case CUBLASLT_EPILOGUE_RELU_AUX:
    case CUBLASLT_EPILOGUE_BIAS: case CUBLASLT_EPILOGUE_RELU_BIAS: case CUBLASLT_EPILOGUE_RELU_AUX_BIAS:
    case CUBLASLT_EPILOGUE_DRELU: case CUBLASLT_EPILOGUE_DRELU_BGRAD: case CUBLASLT_EPILOGUE_GELU:
    case CUBLASLT_EPILOGUE_GELU_AUX: case CUBLASLT_EPILOGUE_GELU_BIAS: case CUBLASLT_EPILOGUE_GELU_AUX_BIAS:
    case CUBLASLT_EPILOGUE_DGELU: case CUBLASLT_EPILOGUE_DGELU_BGRAD: case CUBLASLT_EPILOGUE_BGRADA:
    case CUBLASLT_EPILOGUE_BGRADB:
        return true;
    }
    return false;
}
bool isRelu(uint32_t e) { return e == CUBLASLT_EPILOGUE_RELU || e == CUBLASLT_EPILOGUE_RELU_AUX || e == CUBLASLT_EPILOGUE_RELU_BIAS || e == CUBLASLT_EPILOGUE_RELU_AUX_BIAS; }
bool isGelu(uint32_t e) { return e == CUBLASLT_EPILOGUE_GELU || e == CUBLASLT_EPILOGUE_GELU_AUX || e == CUBLASLT_EPILOGUE_GELU_BIAS || e == CUBLASLT_EPILOGUE_GELU_AUX_BIAS; }
bool addsBias(uint32_t e) { return e == CUBLASLT_EPILOGUE_BIAS || e == CUBLASLT_EPILOGUE_RELU_BIAS || e == CUBLASLT_EPILOGUE_RELU_AUX_BIAS || e == CUBLASLT_EPILOGUE_GELU_BIAS || e == CUBLASLT_EPILOGUE_GELU_AUX_BIAS; }
bool writesAux(uint32_t e) { return e == CUBLASLT_EPILOGUE_RELU_AUX || e == CUBLASLT_EPILOGUE_RELU_AUX_BIAS || e == CUBLASLT_EPILOGUE_GELU_AUX || e == CUBLASLT_EPILOGUE_GELU_AUX_BIAS; }
bool readsAux(uint32_t e) { return e == CUBLASLT_EPILOGUE_DRELU || e == CUBLASLT_EPILOGUE_DRELU_BGRAD || e == CUBLASLT_EPILOGUE_DGELU || e == CUBLASLT_EPILOGUE_DGELU_BGRAD; }
bool reluAux(uint32_t e) { return e == CUBLASLT_EPILOGUE_RELU_AUX || e == CUBLASLT_EPILOGUE_RELU_AUX_BIAS || e == CUBLASLT_EPILOGUE_DRELU || e == CUBLASLT_EPILOGUE_DRELU_BGRAD; }
bool gradD(uint32_t e) { return e == CUBLASLT_EPILOGUE_DRELU_BGRAD || e == CUBLASLT_EPILOGUE_DGELU_BGRAD; }

// ── cublasLtMatmul: checks, then (unless `run` is false) the computation ─────
struct Problem {
    const MatmulDesc* d;
    const Layout *la, *lb, *lc, *ld;
    int64_t m, n, k;
    int batch;
    Acc acc;
};
cublasStatus_t checkMatmul(const char* fn, const MatmulDesc* d, const Layout* la, const Layout* lb, const Layout* lc,
                           const Layout* ldd, Problem* out) {
    if (!d || !la || !lb || !ldd) return fail(fn, CUBLAS_STATUS_INVALID_VALUE, "descriptor NULL or not initialized");
    if (!lc) lc = ldd;
    const Acc acc = accOf(d->computeType);
    if (acc == Acc::Bad) return fail(fn, CUBLAS_STATUS_INVALID_VALUE, "unknown compute type");
    if (d->transA < 0 || d->transA > 2 || d->transB < 0 || d->transB > 2 || d->transC < 0 || d->transC > 2)
        return fail(fn, CUBLAS_STATUS_INVALID_VALUE, "transpose");
    if (d->transC != CUBLAS_OP_N) return fail(fn, CUBLAS_STATUS_NOT_SUPPORTED, "TRANSC other than CUBLAS_OP_N");
    if (d->pointerMode < CUBLASLT_POINTER_MODE_HOST || d->pointerMode > CUBLASLT_POINTER_MODE_ALPHA_DEVICE_VECTOR_BETA_HOST)
        return fail(fn, CUBLAS_STATUS_INVALID_VALUE, "pointer mode");
    if (d->fillMode < CUBLAS_FILL_MODE_LOWER || d->fillMode > CUBLAS_FILL_MODE_FULL)
        return fail(fn, CUBLAS_STATUS_INVALID_VALUE, "fill mode");
    if (!epilogueKnown(d->epilogue)) return fail(fn, CUBLAS_STATUS_INVALID_VALUE, "epilogue");
    cublasStatus_t s = typesOk(acc, d->scaleType, la->type, lb->type, lc->type, ldd->type);
    if (s != CUBLAS_STATUS_SUCCESS) return fail(fn, s, "type combination");
    for (const Layout* l : {la, lb, lc, ldd}) {
        if (l->order == CUBLASLT_ORDER_COL4_4R2_8C) return fail(fn, CUBLAS_STATUS_NOT_SUPPORTED, "CUBLASLT_ORDER_COL4_4R2_8C");
        if (l->order < CUBLASLT_ORDER_COL || l->order > CUBLASLT_ORDER_COL32_2R_4R4) return fail(fn, CUBLAS_STATUS_INVALID_VALUE, "order");
        if (l->batchCount < 0 || l->batchMode > CUBLASLT_BATCH_MODE_POINTER_ARRAY) return fail(fn, CUBLAS_STATUS_INVALID_VALUE, "batch");
        if (l->planeOffset && !tinfo(l->type).cx) return fail(fn, CUBLAS_STATUS_INVALID_VALUE, "plane offset of a real type");
        if (tinfo(l->type).subBits == 4 && l->order != CUBLASLT_ORDER_COL && l->order != CUBLASLT_ORDER_ROW)
            return fail(fn, CUBLAS_STATUS_NOT_SUPPORTED, "FP4 in a tiled order");
    }
    if (!ldOk(la, false) || !ldOk(lb, false) || !ldOk(lc, true) || !ldOk(ldd, false))
        return fail(fn, CUBLAS_STATUS_INVALID_VALUE, "leading dimension");
    const int64_t m = static_cast<int64_t>(ldd->rows), n = static_cast<int64_t>(ldd->cols);
    const int64_t am = static_cast<int64_t>(d->transA == CUBLAS_OP_N ? la->rows : la->cols);
    const int64_t k = static_cast<int64_t>(d->transA == CUBLAS_OP_N ? la->cols : la->rows);
    const int64_t bk = static_cast<int64_t>(d->transB == CUBLAS_OP_N ? lb->rows : lb->cols);
    const int64_t bn = static_cast<int64_t>(d->transB == CUBLAS_OP_N ? lb->cols : lb->rows);
    if (am != m || bn != n || bk != k || lc->rows != ldd->rows || lc->cols != ldd->cols)
        return fail(fn, CUBLAS_STATUS_INVALID_VALUE, "matrix sizes do not match");
    if (la->batchCount != ldd->batchCount || lb->batchCount != ldd->batchCount || lc->batchCount != ldd->batchCount)
        return fail(fn, CUBLAS_STATUS_INVALID_VALUE, "batch counts differ");
    if (la->batchMode != ldd->batchMode || lb->batchMode != ldd->batchMode || lc->batchMode != ldd->batchMode)
        return fail(fn, CUBLAS_STATUS_INVALID_VALUE, "batch modes differ");
    const bool vecMode = d->pointerMode >= CUBLASLT_POINTER_MODE_DEVICE_VECTOR;
    if (vecMode && ldd->batchMode == CUBLASLT_BATCH_MODE_POINTER_ARRAY)
        return fail(fn, CUBLAS_STATUS_NOT_SUPPORTED, "vector pointer mode with pointer-array batches");
    const uint32_t e = d->epilogue;
    const TInfo ti = tinfo(ldd->type);
    if (e != CUBLASLT_EPILOGUE_DEFAULT && e != CUBLASLT_EPILOGUE_BIAS && (ti.cx || acc == Acc::Int32))
        return fail(fn, CUBLAS_STATUS_NOT_SUPPORTED, "epilogue for complex or integer results");
    if ((addsBias(e) || gradD(e) || e == CUBLASLT_EPILOGUE_BGRADA || e == CUBLASLT_EPILOGUE_BGRADB) && !d->bias)
        return fail(fn, CUBLAS_STATUS_INVALID_VALUE, "epilogue needs CUBLASLT_MATMUL_DESC_BIAS_POINTER");
    if (writesAux(e) || readsAux(e)) {
        if (!d->aux) return fail(fn, CUBLAS_STATUS_INVALID_VALUE, "epilogue needs CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_POINTER");
        const int64_t q = reluAux(e) ? 128 : 8;
        if (d->auxLd < m || d->auxLd % q) return fail(fn, CUBLAS_STATUS_INVALID_VALUE, "CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_LD");
        if (d->auxBatchStride % q) return fail(fn, CUBLAS_STATUS_INVALID_VALUE, "CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_BATCH_STRIDE");
        if (!reluAux(e) && d->auxDataType != -1 && !tinfo(d->auxDataType).ok)
            return fail(fn, CUBLAS_STATUS_INVALID_VALUE, "CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_DATA_TYPE");
    }
    if (d->biasDataType != -1 && !tinfo(d->biasDataType).ok) return fail(fn, CUBLAS_STATUS_INVALID_VALUE, "bias data type");
    if (d->fillMode != CUBLAS_FILL_MODE_FULL) {
        const bool tn = (d->transA == CUBLAS_OP_N) != (d->transB == CUBLAS_OP_N);
        if (m != n || !tn || e != CUBLASLT_EPILOGUE_DEFAULT) return fail(fn, CUBLAS_STATUS_NOT_SUPPORTED, "SYRK fill mode");
    }
    // scales: narrow precisions only (C may have a tensorwide scale of any type)
    const TInfo ta = tinfo(la->type), tb = tinfo(lb->type), tc = tinfo(lc->type);
    auto scaleModeOk = [](int mode) { return mode >= CUBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F && mode < CUBLASLT_MATMUL_MATRIX_SCALE_END; };
    for (int mode : {d->aScaleMode, d->bScaleMode, d->cScaleMode, d->dScaleMode, d->auxScaleMode, d->dOutScaleMode})
        if (!scaleModeOk(mode)) return fail(fn, CUBLAS_STATUS_INVALID_VALUE, "scale mode");
    if ((d->aScale && !ta.narrow) || (d->bScale && !tb.narrow) || (d->dScale && !ti.narrow && d->dOutScaleMode != CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3))
        return fail(fn, CUBLAS_STATUS_INVALID_VALUE, "a scale for a matrix that is not FP8 / FP4");
    for (int i = 0; i < 2; ++i) {
        const int mode = i ? d->bScaleMode : d->aScaleMode;
        const void* p = i ? d->bScale : d->aScale;
        const TInfo& t = i ? tb : ta;
        if (mode != CUBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F && (!p || !t.narrow))
            return fail(fn, CUBLAS_STATUS_INVALID_VALUE, "a block / vector scale mode needs FP8 / FP4 data and a scale pointer");
        if ((mode == CUBLASLT_MATMUL_MATRIX_SCALE_VEC128_32F || mode == CUBLASLT_MATMUL_MATRIX_SCALE_BLK128x128_32F ||
             mode == CUBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F) && t.subBits != 8)
            return fail(fn, CUBLAS_STATUS_INVALID_VALUE, "FP32 block / vector scales are for FP8 data");
    }
    if (d->aScaleMode == CUBLASLT_MATMUL_MATRIX_SCALE_BLK128x128_32F && d->bScaleMode == CUBLASLT_MATMUL_MATRIX_SCALE_BLK128x128_32F)
        return fail(fn, CUBLAS_STATUS_NOT_SUPPORTED, "128x128 block scales on both A and B");
    if ((d->aScaleMode == CUBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F) != (d->bScaleMode == CUBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F))
        return fail(fn, CUBLAS_STATUS_INVALID_VALUE, "outer vector scaling needs both A and B");
    if (d->cScaleMode != CUBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F && (!blockOf(d->cScaleMode) || !tc.narrow || !d->cScale))
        return fail(fn, CUBLAS_STATUS_INVALID_VALUE, "C scale mode");
    if (d->dOutScaleMode != CUBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F && (!blockOf(d->dOutScaleMode) || !ti.narrow || !d->dOutScale))
        return fail(fn, CUBLAS_STATUS_INVALID_VALUE, "D output scale mode");
    if ((d->amaxD || d->auxAmax) && acc != Acc::Float) return fail(fn, CUBLAS_STATUS_INVALID_VALUE, "amax needs a 32F compute type");
    if (out) *out = Problem{d, la, lb, lc, ldd, m, n, k, ldd->batchCount, acc};
    return CUBLAS_STATUS_SUCCESS;
}

int biasType(const MatmulDesc* d, const Layout* lc, const Layout* ldd) {
    if (d->biasDataType != -1) return d->biasDataType;
    if (ldd->type == CUDA_R_8I) return d->scaleType;
    if (tinfo(ldd->type).narrow) return lc->type;
    return ldd->type;
}

cublasStatus_t runMatmul(const Problem& P, const void* alpha, const void* A, const void* B, const void* beta,
                         const void* C, void* D) {
    const MatmulDesc* d = P.d;
    const int64_t m = P.m, n = P.n, k = P.k;
    const uint32_t e = d->epilogue;
    const bool cx = tinfo(P.ld->type).cx;
    const int st = d->scaleType;
    const Fmt* inRound = inputRounding(d->computeType);
    OperandScale sa{d->aScaleMode, d->aScale, tinfo(P.la->type).narrow, m, k};
    OperandScale sb{d->bScaleMode, d->bScale, tinfo(P.lb->type).narrow, n, k};
    const bool blockA = d->aScaleMode != CUBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F && d->aScaleMode != CUBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F;
    const bool blockB = d->bScaleMode != CUBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F && d->bScaleMode != CUBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F;
    const bool outer = d->aScaleMode == CUBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F;
    const bool fp32Blocks = d->aScaleMode == CUBLASLT_MATMUL_MATRIX_SCALE_VEC128_32F || d->aScaleMode == CUBLASLT_MATMUL_MATRIX_SCALE_BLK128x128_32F ||
                            d->bScaleMode == CUBLASLT_MATMUL_MATRIX_SCALE_VEC128_32F || d->bScaleMode == CUBLASLT_MATMUL_MATRIX_SCALE_BLK128x128_32F;
    const double tensorAB = sa.tensor() * sb.tensor();
    const double scaleC = (d->cScale && d->cScaleMode == CUBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F) ? *static_cast<const float*>(d->cScale) : 1.0;
    const bool dNarrow = tinfo(P.ld->type).narrow;
    const int dBlock = blockOf(d->dOutScaleMode);
    const double scaleD = (d->dScale && dNarrow) ? *static_cast<const float*>(d->dScale) : 1.0;
    const double scaleAux = d->auxScale ? *static_cast<const float*>(d->auxScale) : 1.0;
    const int auxType = (d->auxDataType == -1) ? P.ld->type : d->auxDataType;
    const int bType = biasType(d, P.lc, P.ld);
    const bool betaZeroMode = d->pointerMode == CUBLASLT_POINTER_MODE_ALPHA_DEVICE_VECTOR_BETA_ZERO;
    const bool alphaVec = d->pointerMode >= CUBLASLT_POINTER_MODE_DEVICE_VECTOR;
    const bool betaVec = d->pointerMode == CUBLASLT_POINTER_MODE_DEVICE_VECTOR;
    double amaxD = 0, amaxAux = 0;
    std::vector<cd> OA, OB, PM;
    std::vector<float> FA, FB, FP;
    std::vector<double> DA, DB, DP;
    for (int b = 0; b < P.batch; ++b) {
        Mat ma{P.la, tinfo(P.la->type), batchBase(P.la, A, b)};
        Mat mb{P.lb, tinfo(P.lb->type), batchBase(P.lb, B, b)};
        Mat mc{P.lc, tinfo(P.lc->type), batchBase(P.lc, C, b)};
        Mat md{P.ld, tinfo(P.ld->type), batchBase(P.ld, D, b)};
        // op(A) (m x k) and op(B) (k x n), dequantized by their per-element scales
        auto opA = [&](int64_t i, int64_t l) {
            cd v = d->transA == CUBLAS_OP_N ? ma.get(i, l) : ma.get(l, i);
            if (d->transA == CUBLAS_OP_C) v = std::conj(v);
            if (blockA) v *= sa.at(i, l);
            if (inRound) v = {roundTo(*inRound, v.real()), roundTo(*inRound, v.imag())};
            return v;
        };
        auto opB = [&](int64_t l, int64_t j) {
            cd v = d->transB == CUBLAS_OP_N ? mb.get(l, j) : mb.get(j, l);
            if (d->transB == CUBLAS_OP_C) v = std::conj(v);
            if (blockB) v *= sb.at(j, l);
            if (inRound) v = {roundTo(*inRound, v.real()), roundTo(*inRound, v.imag())};
            return v;
        };
        // the product, in the compute type's accumulator
        PM.assign(static_cast<size_t>(m * n), cd(0, 0));
        const bool full = d->fillMode == CUBLAS_FILL_MODE_FULL;
        auto inTri = [&](int64_t i, int64_t j) {
            return full || (d->fillMode == CUBLAS_FILL_MODE_LOWER ? i >= j : i <= j);
        };
        if (k > 0) {
            if (!cx && (P.acc == Acc::Float || P.acc == Acc::Double) && !fp32Blocks && m <= INT32_MAX / 2 &&
                n <= INT32_MAX / 2 && k <= INT32_MAX / 2) {
                // blocked float / double GEMM on the dequantized operands (exact in their type)
                const int M = static_cast<int>(m), N = static_cast<int>(n), K = static_cast<int>(k);
                if (P.acc == Acc::Float) {
                    FA.resize(static_cast<size_t>(m * k));
                    FB.resize(static_cast<size_t>(k * n));
                    FP.assign(static_cast<size_t>(m * n), 0.0f);
                    for (int64_t l = 0; l < k; ++l)
                        for (int64_t i = 0; i < m; ++i) FA[i + l * m] = static_cast<float>(opA(i, l).real());
                    for (int64_t j = 0; j < n; ++j)
                        for (int64_t l = 0; l < k; ++l) FB[l + j * k] = static_cast<float>(opB(l, j).real());
                    refSgemm(false, false, N, M, K, 1.0f, FB.data(), K, FA.data(), M, 0.0f, FP.data(), M);
                    for (size_t i = 0; i < FP.size(); ++i) PM[i] = FP[i];
                } else {
                    DA.resize(static_cast<size_t>(m * k));
                    DB.resize(static_cast<size_t>(k * n));
                    DP.assign(static_cast<size_t>(m * n), 0.0);
                    for (int64_t l = 0; l < k; ++l)
                        for (int64_t i = 0; i < m; ++i) DA[i + l * m] = opA(i, l).real();
                    for (int64_t j = 0; j < n; ++j)
                        for (int64_t l = 0; l < k; ++l) DB[l + j * k] = opB(l, j).real();
                    refDgemm(false, false, N, M, K, 1.0, DB.data(), K, DA.data(), M, 0.0, DP.data(), M);
                    for (size_t i = 0; i < DP.size(); ++i) PM[i] = DP[i];
                }
            } else {
                OA.resize(static_cast<size_t>(m * k));
                OB.resize(static_cast<size_t>(k * n));
                for (int64_t l = 0; l < k; ++l)
                    for (int64_t i = 0; i < m; ++i) OA[i + l * m] = opA(i, l);
                for (int64_t j = 0; j < n; ++j)
                    for (int64_t l = 0; l < k; ++l) OB[l + j * k] = opB(l, j);
                for (int64_t j = 0; j < n; ++j)
                    for (int64_t i = 0; i < m; ++i) {
                        if (!inTri(i, j)) continue;
                        cd acc(0, 0);
                        int64_t iacc[2] = {0, 0};
                        for (int64_t l = 0; l < k; ++l) {
                            const cd x = OA[i + l * m], y = OB[l + j * k];
                            switch (P.acc) {
                            case Acc::Half: {   // fused multiply-add, rounded to half each step
                                const cd s = acc + x * y;
                                acc = {roundTo(kHalf, s.real()), roundTo(kHalf, s.imag())};
                                break;
                            }
                            case Acc::Float: {
                                const cd s = acc + x * y;
                                acc = {static_cast<float>(s.real()), static_cast<float>(s.imag())};
                                break;
                            }
                            case Acc::Int32: {
                                const cd s = x * y;
                                iacc[0] += static_cast<int64_t>(s.real());
                                iacc[1] += static_cast<int64_t>(s.imag());
                                break;
                            }
                            default: acc += x * y;
                            }
                        }
                        if (P.acc == Acc::Int32)   // int32 accumulator: wraps
                            acc = {static_cast<double>(static_cast<int32_t>(static_cast<uint32_t>(iacc[0]))),
                                   static_cast<double>(static_cast<int32_t>(static_cast<uint32_t>(iacc[1])))};
                        PM[i + j * m] = acc;
                    }
            }
        }
        // the epilogue, element by element
        uint8_t* biasB = d->bias ? static_cast<uint8_t*>(const_cast<void*>(d->bias)) +
                                       d->biasBatchStride * b * tinfo(bType).subBits / 8 * (tinfo(bType).cx ? 2 : 1)
                                 : nullptr;
        uint8_t* auxB = static_cast<uint8_t*>(d->aux);
        const int64_t auxOff = d->auxBatchStride * b;
        std::vector<cd> biasAcc(static_cast<size_t>(gradD(e) ? m : 0), cd(0, 0));
        std::vector<cd> dTemp(dBlock ? static_cast<size_t>(m * n) : 0);
        const int64_t avOff = alphaVec ? d->alphaVectorBatchStride * b : 0;
        for (int64_t j = 0; j < n; ++j)
            for (int64_t i = 0; i < m; ++i) {
                if (!inTri(i, j)) continue;
                const cd al = loadScalar(st, alpha, alphaVec ? avOff + i : 0);
                const cd be = betaZeroMode ? cd(0, 0) : loadScalar(st, beta, betaVec ? i : 0);
                cd t;
                if (P.acc == Acc::Int32 && st == CUDA_R_32I && md.l->type == CUDA_R_32I) {
                    // integer scaling: D = alpha * acc + beta * C in int32 (wrapping)
                    int64_t v = static_cast<int64_t>(al.real()) * static_cast<int64_t>(PM[i + j * m].real());
                    if (be != cd(0, 0)) v += static_cast<int64_t>(be.real()) * static_cast<int64_t>(mc.get(i, j).real());
                    storeInt32Exact(md.base, md.off(i, j), v);
                    continue;
                }
                double sAB = tensorAB;
                if (outer) sAB *= sa.at(i, 0) * sb.at(j, 0);
                t = al * sAB * PM[i + j * m];
                if (be != cd(0, 0)) {
                    cd cv = mc.get(i, j);
                    if (d->cScaleMode != CUBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F) {
                        const int blk = blockOf(d->cScaleMode);
                        const uint8_t* u = static_cast<const uint8_t*>(d->cScale);
                        const int64_t idx = tiledIndex(j, i / blk, (m + blk - 1) / blk);
                        cv *= blk == 16 ? ue4m3(u[idx]) : ue8m0(u[idx]);
                    }
                    t += be * scaleC * cv;
                }
                t = roundScale(st, t);
                if (addsBias(e)) {
                    const TInfo bt = tinfo(bType);
                    t += bt.cx ? cd(loadSub(bType, biasB, 2 * i), loadSub(bType, biasB, 2 * i + 1)) : cd(loadSub(bType, biasB, i), 0);
                }
                const cd auxT = t;
                if (isRelu(e)) t = std::max(t.real(), 0.0);
                if (isGelu(e)) t = gelu(t.real());
                if (e == CUBLASLT_EPILOGUE_DRELU || e == CUBLASLT_EPILOGUE_DRELU_BGRAD) {
                    const int64_t bit = auxOff + i + j * d->auxLd;
                    if (!((auxB[bit >> 3] >> (bit & 7)) & 1)) t = 0;
                }
                if (e == CUBLASLT_EPILOGUE_DGELU || e == CUBLASLT_EPILOGUE_DGELU_BGRAD)
                    t *= dgelu(loadSub(auxType, auxB, auxOff + i + j * d->auxLd));
                if (writesAux(e)) {
                    if (reluAux(e)) {
                        const int64_t bit = auxOff + i + j * d->auxLd;
                        if (auxT.real() > 0) auxB[bit >> 3] |= static_cast<uint8_t>(1u << (bit & 7));
                        else auxB[bit >> 3] &= static_cast<uint8_t>(~(1u << (bit & 7)));
                    } else {
                        storeSub(auxType, auxB, auxOff + i + j * d->auxLd, scaleAux * auxT.real());
                    }
                    amaxAux = std::max(amaxAux, std::fabs(auxT.real()));
                }
                if (gradD(e)) biasAcc[static_cast<size_t>(i)] += t;
                amaxD = std::max(amaxD, std::abs(t));
                if (dBlock) dTemp[static_cast<size_t>(i + j * m)] = t;
                else md.set(i, j, dNarrow ? t * scaleD : t);
            }
        // D quantized in blocks along M, with the output scale factors (1D block quantization)
        if (dBlock) {
            const TInfo dt = tinfo(P.ld->type);
            const double amaxType = dt.fmt->maxFinite;
            const double scaleIn = (d->dOutScaleMode == CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3 && d->dScale)
                                       ? *static_cast<const float*>(d->dScale) : 1.0;
            uint8_t* so = static_cast<uint8_t*>(d->dOutScale);
            const int64_t blocks = (m + dBlock - 1) / dBlock;
            for (int64_t j = 0; j < n; ++j)
                for (int64_t q = 0; q < blocks; ++q) {
                    const int64_t i0 = q * dBlock, i1 = std::min(m, i0 + dBlock);
                    double amax = 0;
                    for (int64_t i = i0; i < i1; ++i) amax = std::max(amax, std::fabs(dTemp[i + j * m].real() * scaleIn));
                    const float S = static_cast<float>(amax / amaxType);
                    double R;
                    uint8_t code;
                    if (dBlock == 32) {   // UE8M0: the exponent rounded up
                        uint32_t bits;
                        std::memcpy(&bits, &S, 4);
                        int E = static_cast<int>((bits >> 23) & 0xFF);
                        const uint32_t M = bits & 0x7FFFFF;
                        if ((E != 0 && E < 254 && M > 0) || (E == 0 && M > 0x400000)) ++E;
                        code = static_cast<uint8_t>(E);
                        R = std::ldexp(1.0, 127 - E);
                    } else {             // UE4M3
                        code = static_cast<uint8_t>(encode(kE4M3, S));
                        const double s = decode(kE4M3, code);
                        R = s > 0 ? static_cast<double>(static_cast<float>(1.0 / s)) : 0.0;
                    }
                    so[tiledIndex(j, q, blocks)] = code;
                    for (int64_t i = i0; i < i1; ++i) md.set(i, j, dTemp[i + j * m].real() * scaleIn * static_cast<float>(R));
                }
        }
        // bias gradients: of D (row sums), A (sum over k of op(A)) or B (of op(B))
        if (gradD(e) || e == CUBLASLT_EPILOGUE_BGRADA || e == CUBLASLT_EPILOGUE_BGRADB) {
            const int64_t len = e == CUBLASLT_EPILOGUE_BGRADB ? n : m;
            for (int64_t i = 0; i < len; ++i) {
                cd s(0, 0);
                if (gradD(e)) s = biasAcc[static_cast<size_t>(i)];
                else if (e == CUBLASLT_EPILOGUE_BGRADA) for (int64_t l = 0; l < k; ++l) s += opA(i, l);
                else for (int64_t l = 0; l < k; ++l) s += opB(l, i);
                storeSub(bType, biasB, i, s.real());
            }
        }
    }
    if (d->amaxD) *static_cast<float*>(d->amaxD) = static_cast<float>(amaxD);
    if (d->auxAmax) *static_cast<float*>(d->auxAmax) = static_cast<float>(amaxAux);
    if (d->emulation) {
        const EmulationDesc* em = view<EmulationDesc>(d->emulation, kEmulationMagic);
        if (em && em->mantissaBitCountPointer) *em->mantissaBitCountPointer = 0;   // no fixed-point emulation ran
    }
    return CUBLAS_STATUS_SUCCESS;
}

// the numerical implementation flags of the CPU algorithm for a compute type and input type
uint64_t implFlags(int computeType, int aType) {
    uint64_t f = CUBLASLT_NUMERICAL_IMPL_FLAGS_FMA;
    switch (accOf(computeType)) {
    case Acc::Half: f |= CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_16F; break;
    case Acc::Float: f |= CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_32F; break;
    case Acc::Double: f |= CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_64F; break;
    case Acc::Int32: f |= CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_32I; break;
    default: break;
    }
    switch (aType) {
    case CUDA_R_16F: case CUDA_C_16F: f |= CUBLASLT_NUMERICAL_IMPL_FLAGS_INPUT_16F; break;
    case CUDA_R_16BF: case CUDA_C_16BF: f |= CUBLASLT_NUMERICAL_IMPL_FLAGS_INPUT_16BF; break;
    case CUDA_R_32F: case CUDA_C_32F:
        f |= computeType == CUBLAS_COMPUTE_32F_FAST_TF32 ? CUBLASLT_NUMERICAL_IMPL_FLAGS_INPUT_TF32 : CUBLASLT_NUMERICAL_IMPL_FLAGS_INPUT_32F;
        break;
    case CUDA_R_64F: case CUDA_C_64F: f |= CUBLASLT_NUMERICAL_IMPL_FLAGS_INPUT_64F; break;
    case CUDA_R_8I: case CUDA_C_8I: f |= CUBLASLT_NUMERICAL_IMPL_FLAGS_INPUT_8I; break;
    case CUDA_R_8F_E4M3: f |= CUBLASLT_NUMERICAL_IMPL_FLAGS_INPUT_8F_E4M3; break;
    case CUDA_R_8F_E5M2: f |= CUBLASLT_NUMERICAL_IMPL_FLAGS_INPUT_8F_E5M2; break;
    }
    return f;
}
void initAlgo(Algo* a, int ct, int st, int at, int bt, int ctype, int dt) {
    std::memset(a, 0, sizeof(cublasLtMatmulAlgo_t));
    a->magic = kAlgoMagic;
    a->id = 0;
    a->tile = CUBLASLT_MATMUL_TILE_UNDEFINED;
    a->splitK = 1;
    a->reductionScheme = CUBLASLT_REDUCTION_SCHEME_NONE;
    a->stages = CUBLASLT_MATMUL_STAGES_UNDEFINED;
    a->computeType = ct;
    a->scaleType = st;
    a->aType = at;
    a->bType = bt;
    a->cType = ctype;
    a->dType = dt;
}
std::string problemKey(const MatmulDesc* d, const Layout* la, const Layout* lb, const Layout* lc, const Layout* ldd) {
    std::string k;
    auto add = [&](const void* p, size_t n) { k.append(static_cast<const char*>(p), n); };
    add(d, offsetof(MatmulDesc, bias));
    for (const Layout* l : {la, lb, lc, ldd}) add(l, sizeof(Layout));
    return k;
}

}   // namespace

extern "C" {

// ── handle, versions, properties ─────────────────────────────────────────────
cublasStatus_t cublasLtCreate(cublasLtHandle_t* lightHandle) {
    VGRE_LT_OPERANDS(vgre_lt::created(lightHandle));
    if (!lightHandle) return fail("cublasLtCreate", CUBLAS_STATUS_INVALID_VALUE, "lightHandle NULL");
    *lightHandle = new cublasLtContext{kHandleMagic};
    ltLog(5, "cublasLtCreate", "lightHandle=%p", static_cast<void*>(*lightHandle));
    return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasLtDestroy(cublasLtHandle_t lightHandle) {
    VGRE_HOST_ARGS();
    if (!lightHandle || lightHandle->magic != kHandleMagic) return CUBLAS_STATUS_NOT_INITIALIZED;
    lightHandle->magic = 0;
    delete lightHandle;
    return CUBLAS_STATUS_SUCCESS;
}
const char* cublasLtGetStatusName(cublasStatus_t status) {
    VGRE_HOST_ARGS();
    return cublasGetStatusName(status);
}
const char* cublasLtGetStatusString(cublasStatus_t status) {
    VGRE_HOST_ARGS();
    return cublasGetStatusString(status);
}
size_t cublasLtGetVersion(void) {
    VGRE_HOST_ARGS();
    return CUBLAS_VERSION;
}
size_t cublasLtGetCudartVersion(void) {
    VGRE_HOST_ARGS();
    return 13000;
}
cublasStatus_t cublasLtGetProperty(libraryPropertyType type, int* value) {
    VGRE_HOST_ARGS(value);
    if (!value) return CUBLAS_STATUS_INVALID_VALUE;
    switch (type) {
    case MAJOR_VERSION: *value = CUBLAS_VER_MAJOR; return CUBLAS_STATUS_SUCCESS;
    case MINOR_VERSION: *value = CUBLAS_VER_MINOR; return CUBLAS_STATUS_SUCCESS;
    case PATCH_LEVEL: *value = CUBLAS_VER_PATCH; return CUBLAS_STATUS_SUCCESS;
    }
    return CUBLAS_STATUS_INVALID_VALUE;
}
cublasStatus_t cublasLtHeuristicsCacheGetCapacity(size_t* capacity) {
    VGRE_HOST_ARGS(capacity);
    if (!capacity) return CUBLAS_STATUS_INVALID_VALUE;
    HeuristicsCache& c = hcache();
    std::lock_guard<std::mutex> lk(c.mu);
    c.setup();
    *capacity = c.capacity;
    return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasLtHeuristicsCacheSetCapacity(size_t capacity) {
    VGRE_HOST_ARGS();
    hcache().resize(capacity);
    return CUBLAS_STATUS_SUCCESS;
}
unsigned cublasLtDisableCpuInstructionsSetMask(unsigned mask) {
    VGRE_HOST_ARGS();
    // 0x1 restricts x86-64 AVX-512 in the heuristics; VGRE's heuristics use no AVX-512
    std::call_once(g_cpuMaskEnv, [] {
        if (const char* e = std::getenv("CUBLASLT_DISABLE_CPU_INSTRUCTIONS_MASK"))
            g_cpuMask.store(static_cast<unsigned>(std::strtoul(e, nullptr, 0)));
    });
    return g_cpuMask.exchange(mask);
}

// ── logger ───────────────────────────────────────────────────────────────────
cublasStatus_t cublasLtLoggerSetCallback(cublasLtLoggerCallback_t callback) {
    VGRE_HOST_ARGS();
    Logger& L = logger();
    std::lock_guard<std::mutex> lk(L.mu);
    initLogger(L);
    L.callback = callback;
    return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasLtLoggerSetFile(FILE* file) {
    VGRE_HOST_ARGS(file);
    Logger& L = logger();
    std::lock_guard<std::mutex> lk(L.mu);
    initLogger(L);
    if (L.ownFile && L.file) std::fclose(L.file);
    L.file = file;
    L.ownFile = false;
    return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasLtLoggerOpenFile(const char* logFile) {
    VGRE_HOST_ARGS(logFile);
    if (!logFile) return CUBLAS_STATUS_INVALID_VALUE;
    Logger& L = logger();
    std::lock_guard<std::mutex> lk(L.mu);
    initLogger(L);
    FILE* before = L.file;
    openLogFile(L, logFile);
    return L.file && L.file != before ? CUBLAS_STATUS_SUCCESS : CUBLAS_STATUS_INVALID_VALUE;
}
cublasStatus_t cublasLtLoggerSetLevel(int level) {
    VGRE_HOST_ARGS();
    if (level < 0 || level > 5) return CUBLAS_STATUS_INVALID_VALUE;
    Logger& L = logger();
    std::lock_guard<std::mutex> lk(L.mu);
    initLogger(L);
    L.mask = maskForLevel(level);
    return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasLtLoggerSetMask(int mask) {
    VGRE_HOST_ARGS();
    if (mask < 0 || mask > 31) return CUBLAS_STATUS_INVALID_VALUE;
    Logger& L = logger();
    std::lock_guard<std::mutex> lk(L.mu);
    initLogger(L);
    L.mask = mask;
    return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasLtLoggerForceDisable(void) {
    VGRE_HOST_ARGS();
    Logger& L = logger();
    std::lock_guard<std::mutex> lk(L.mu);
    initLogger(L);
    L.disabled = true;
    return CUBLAS_STATUS_SUCCESS;
}

// ── matrix layouts ───────────────────────────────────────────────────────────
cublasStatus_t cublasLtMatrixLayoutInit_internal(cublasLtMatrixLayout_t matLayout, size_t size, cudaDataType type,
                                                 uint64_t rows, uint64_t cols, int64_t ld) {
    VGRE_HOST_ARGS(matLayout);
    if (!matLayout || size < sizeof(Layout)) return CUBLAS_STATUS_INVALID_VALUE;
    if (!tinfo(type).ok) return fail("cublasLtMatrixLayoutInit", CUBLAS_STATUS_INVALID_VALUE, "data type");
    Layout* l = reinterpret_cast<Layout*>(matLayout);
    std::memset(l, 0, sizeof(Layout));
    l->magic = kLayoutMagic;
    l->type = type;
    l->order = CUBLASLT_ORDER_COL;
    l->batchCount = 1;
    l->rows = rows;
    l->cols = cols;
    l->ld = ld;
    return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasLtMatrixLayoutCreate(cublasLtMatrixLayout_t* matLayout, cudaDataType type, uint64_t rows,
                                          uint64_t cols, int64_t ld) {
    VGRE_LT_OPERANDS(vgre_lt::created(matLayout));
    if (!matLayout) return CUBLAS_STATUS_INVALID_VALUE;
    auto* o = new cublasLtMatrixLayoutOpaque_t();
    const cublasStatus_t s = cublasLtMatrixLayoutInit_internal(o, sizeof(*o), type, rows, cols, ld);
    if (s != CUBLAS_STATUS_SUCCESS) { delete o; return s; }
    *matLayout = o;
    return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasLtMatrixLayoutDestroy(cublasLtMatrixLayout_t matLayout) {
    VGRE_HOST_ARGS(matLayout);
    if (matLayout) {
        reinterpret_cast<Layout*>(matLayout)->magic = 0;
        delete matLayout;
    }
    return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasLtMatrixLayoutSetAttribute(cublasLtMatrixLayout_t matLayout, cublasLtMatrixLayoutAttribute_t attr,
                                                const void* buf, size_t sizeInBytes) {
    VGRE_HOST_ARGS(matLayout, buf);
    Layout* l = layout(matLayout);
    if (!l) return CUBLAS_STATUS_INVALID_VALUE;
    Layout copy = *l;
    const cublasStatus_t s = setField(layoutField(&copy, attr), buf, sizeInBytes);
    if (s != CUBLAS_STATUS_SUCCESS) return s;
    if (!tinfo(copy.type).ok || copy.batchCount < 0) return CUBLAS_STATUS_INVALID_VALUE;
    *l = copy;
    return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasLtMatrixLayoutGetAttribute(cublasLtMatrixLayout_t matLayout, cublasLtMatrixLayoutAttribute_t attr,
                                                void* buf, size_t sizeInBytes, size_t* sizeWritten) {
    VGRE_HOST_ARGS(matLayout, buf, sizeWritten);
    Layout* l = layout(matLayout);
    if (!l) return CUBLAS_STATUS_INVALID_VALUE;
    const Field f = layoutField(l, attr);
    return getField(f.p, f.size, buf, sizeInBytes, sizeWritten);
}

// ── matmul descriptors ───────────────────────────────────────────────────────
cublasStatus_t cublasLtMatmulDescInit_internal(cublasLtMatmulDesc_t matmulDesc, size_t size,
                                               cublasComputeType_t computeType, cudaDataType_t scaleType) {
    VGRE_LT_OPERANDS(vgre_lt::desc(matmulDesc));
    if (!matmulDesc || size < sizeof(MatmulDesc)) return CUBLAS_STATUS_INVALID_VALUE;
    if (accOf(computeType) == Acc::Bad || !scaleTypeOk(scaleType))
        return fail("cublasLtMatmulDescInit", CUBLAS_STATUS_INVALID_VALUE, "compute or scale type");
    MatmulDesc* d = reinterpret_cast<MatmulDesc*>(matmulDesc);
    std::memset(d, 0, sizeof(MatmulDesc));
    d->magic = kMatmulMagic;
    d->computeType = computeType;
    d->scaleType = scaleType;
    d->pointerMode = CUBLASLT_POINTER_MODE_HOST;
    d->transA = d->transB = d->transC = CUBLAS_OP_N;
    d->fillMode = CUBLAS_FILL_MODE_FULL;
    d->epilogue = CUBLASLT_EPILOGUE_DEFAULT;
    d->auxDataType = -1;
    d->biasDataType = -1;
    return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasLtMatmulDescCreate(cublasLtMatmulDesc_t* matmulDesc, cublasComputeType_t computeType,
                                        cudaDataType_t scaleType) {
    VGRE_LT_OPERANDS(vgre_lt::created(matmulDesc));
    if (!matmulDesc) return CUBLAS_STATUS_INVALID_VALUE;
    auto* o = new cublasLtMatmulDescOpaque_t();
    const cublasStatus_t s = cublasLtMatmulDescInit_internal(o, sizeof(*o), computeType, scaleType);
    if (s != CUBLAS_STATUS_SUCCESS) { delete o; return s; }
    *matmulDesc = o;
    return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasLtMatmulDescDestroy(cublasLtMatmulDesc_t matmulDesc) {
    VGRE_LT_OPERANDS(vgre_lt::desc(matmulDesc));
    if (matmulDesc) {
        reinterpret_cast<MatmulDesc*>(matmulDesc)->magic = 0;
        delete matmulDesc;
    }
    return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasLtMatmulDescSetAttribute(cublasLtMatmulDesc_t matmulDesc, cublasLtMatmulDescAttributes_t attr,
                                              const void* buf, size_t sizeInBytes) {
    VGRE_LT_OPERANDS(vgre_lt::desc(matmulDesc), buf);
    MatmulDesc* d = matmul(matmulDesc);
    if (!d) return CUBLAS_STATUS_INVALID_VALUE;
    return setField(matmulField(d, attr), buf, sizeInBytes);
}
cublasStatus_t cublasLtMatmulDescGetAttribute(cublasLtMatmulDesc_t matmulDesc, cublasLtMatmulDescAttributes_t attr,
                                              void* buf, size_t sizeInBytes, size_t* sizeWritten) {
    VGRE_LT_OPERANDS(vgre_lt::desc(matmulDesc), buf, sizeWritten);
    MatmulDesc* d = matmul(matmulDesc);
    if (!d) return CUBLAS_STATUS_INVALID_VALUE;
    const Field f = matmulField(d, attr);
    return getField(f.p, f.size, buf, sizeInBytes, sizeWritten);
}

// ── matrix transform descriptors ─────────────────────────────────────────────
cublasStatus_t cublasLtMatrixTransformDescInit_internal(cublasLtMatrixTransformDesc_t transformDesc, size_t size,
                                                        cudaDataType scaleType) {
    VGRE_HOST_ARGS(transformDesc);
    if (!transformDesc || size < sizeof(TransformDesc)) return CUBLAS_STATUS_INVALID_VALUE;
    if (!scaleTypeOk(scaleType) || scaleType == CUDA_R_32I) return CUBLAS_STATUS_INVALID_VALUE;
    TransformDesc* t = reinterpret_cast<TransformDesc*>(transformDesc);
    std::memset(t, 0, sizeof(TransformDesc));
    t->magic = kTransformMagic;
    t->scaleType = scaleType;
    t->pointerMode = CUBLASLT_POINTER_MODE_HOST;
    t->transA = t->transB = CUBLAS_OP_N;
    return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasLtMatrixTransformDescCreate(cublasLtMatrixTransformDesc_t* transformDesc, cudaDataType scaleType) {
    VGRE_LT_OPERANDS(vgre_lt::created(transformDesc));
    if (!transformDesc) return CUBLAS_STATUS_INVALID_VALUE;
    auto* o = new cublasLtMatrixTransformDescOpaque_t();
    const cublasStatus_t s = cublasLtMatrixTransformDescInit_internal(o, sizeof(*o), scaleType);
    if (s != CUBLAS_STATUS_SUCCESS) { delete o; return s; }
    *transformDesc = o;
    return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasLtMatrixTransformDescDestroy(cublasLtMatrixTransformDesc_t transformDesc) {
    VGRE_HOST_ARGS(transformDesc);
    if (transformDesc) {
        reinterpret_cast<TransformDesc*>(transformDesc)->magic = 0;
        delete transformDesc;
    }
    return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasLtMatrixTransformDescSetAttribute(cublasLtMatrixTransformDesc_t transformDesc,
                                                       cublasLtMatrixTransformDescAttributes_t attr, const void* buf,
                                                       size_t sizeInBytes) {
    VGRE_HOST_ARGS(transformDesc, buf);
    TransformDesc* t = view<TransformDesc>(transformDesc, kTransformMagic);
    if (!t) return CUBLAS_STATUS_INVALID_VALUE;
    return setField(transformField(t, attr), buf, sizeInBytes);
}
cublasStatus_t cublasLtMatrixTransformDescGetAttribute(cublasLtMatrixTransformDesc_t transformDesc,
                                                       cublasLtMatrixTransformDescAttributes_t attr, void* buf,
                                                       size_t sizeInBytes, size_t* sizeWritten) {
    VGRE_HOST_ARGS(transformDesc, buf, sizeWritten);
    TransformDesc* t = view<TransformDesc>(transformDesc, kTransformMagic);
    if (!t) return CUBLAS_STATUS_INVALID_VALUE;
    const Field f = transformField(t, attr);
    return getField(f.p, f.size, buf, sizeInBytes, sizeWritten);
}

// ── emulation descriptors ────────────────────────────────────────────────────
cublasStatus_t cublasLtEmulationDescInit_internal(cublasLtEmulationDesc_t emulationDesc, size_t size) {
    VGRE_LT_OPERANDS(vgre_lt::emu(emulationDesc));
    if (!emulationDesc || size < sizeof(EmulationDesc)) return CUBLAS_STATUS_INVALID_VALUE;
    EmulationDesc* e = reinterpret_cast<EmulationDesc*>(emulationDesc);
    std::memset(e, 0, sizeof(EmulationDesc));
    e->magic = kEmulationMagic;
    e->specialValuesSupport = 0xFFFF;
    return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasLtEmulationDescCreate(cublasLtEmulationDesc_t* emulationDesc) {
    VGRE_LT_OPERANDS(vgre_lt::created(emulationDesc));
    if (!emulationDesc) return CUBLAS_STATUS_INVALID_VALUE;
    auto* o = new cublasLtEmulationDescOpaque_t();
    cublasLtEmulationDescInit_internal(o, sizeof(*o));
    *emulationDesc = o;
    return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasLtEmulationDescDestroy(cublasLtEmulationDesc_t emulationDesc) {
    VGRE_LT_OPERANDS(vgre_lt::emu(emulationDesc));
    if (emulationDesc) {
        reinterpret_cast<EmulationDesc*>(emulationDesc)->magic = 0;
        delete emulationDesc;
    }
    return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasLtEmulationDescSetAttribute(cublasLtEmulationDesc_t emulationDesc,
                                                 cublasLtEmulationDescAttributes_t attr, const void* buf,
                                                 size_t sizeInBytes) {
    VGRE_LT_OPERANDS(vgre_lt::emu(emulationDesc), buf);
    EmulationDesc* e = view<EmulationDesc>(emulationDesc, kEmulationMagic);
    if (!e) return CUBLAS_STATUS_INVALID_VALUE;
    return setField(emulationField(e, attr), buf, sizeInBytes);
}
cublasStatus_t cublasLtEmulationDescGetAttribute(cublasLtEmulationDesc_t emulationDesc,
                                                 cublasLtEmulationDescAttributes_t attr, void* buf, size_t sizeInBytes,
                                                 size_t* sizeWritten) {
    VGRE_LT_OPERANDS(vgre_lt::emu(emulationDesc), buf, sizeWritten);
    EmulationDesc* e = view<EmulationDesc>(emulationDesc, kEmulationMagic);
    if (!e) return CUBLAS_STATUS_INVALID_VALUE;
    const Field f = emulationField(e, attr);
    return getField(f.p, f.size, buf, sizeInBytes, sizeWritten);
}

// ── preferences ──────────────────────────────────────────────────────────────
cublasStatus_t cublasLtMatmulPreferenceInit_internal(cublasLtMatmulPreference_t pref, size_t size) {
    VGRE_HOST_ARGS(pref);
    if (!pref || size < sizeof(Preference)) return CUBLAS_STATUS_INVALID_VALUE;
    Preference* p = reinterpret_cast<Preference*>(pref);
    std::memset(p, 0, sizeof(Preference));
    p->magic = kPrefMagic;
    p->searchMode = CUBLASLT_SEARCH_BEST_FIT;
    p->reductionSchemeMask = CUBLASLT_REDUCTION_SCHEME_MASK;
    for (uint32_t& a : p->minAlignment) a = 256;
    p->implMask = ~0ull;
    return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasLtMatmulPreferenceCreate(cublasLtMatmulPreference_t* pref) {
    VGRE_LT_OPERANDS(vgre_lt::created(pref));
    if (!pref) return CUBLAS_STATUS_INVALID_VALUE;
    auto* o = new cublasLtMatmulPreferenceOpaque_t();
    cublasLtMatmulPreferenceInit_internal(o, sizeof(*o));
    *pref = o;
    return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasLtMatmulPreferenceDestroy(cublasLtMatmulPreference_t pref) {
    VGRE_HOST_ARGS(pref);
    if (pref) {
        reinterpret_cast<Preference*>(pref)->magic = 0;
        delete pref;
    }
    return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasLtMatmulPreferenceSetAttribute(cublasLtMatmulPreference_t pref,
                                                    cublasLtMatmulPreferenceAttributes_t attr, const void* buf,
                                                    size_t sizeInBytes) {
    VGRE_HOST_ARGS(pref, buf);
    Preference* p = view<Preference>(pref, kPrefMagic);
    if (!p) return CUBLAS_STATUS_INVALID_VALUE;
    return setField(prefField(p, attr), buf, sizeInBytes);
}
cublasStatus_t cublasLtMatmulPreferenceGetAttribute(cublasLtMatmulPreference_t pref,
                                                    cublasLtMatmulPreferenceAttributes_t attr, void* buf,
                                                    size_t sizeInBytes, size_t* sizeWritten) {
    VGRE_HOST_ARGS(pref, buf, sizeWritten);
    Preference* p = view<Preference>(pref, kPrefMagic);
    if (!p) return CUBLAS_STATUS_INVALID_VALUE;
    const Field f = prefField(p, attr);
    return getField(f.p, f.size, buf, sizeInBytes, sizeWritten);
}

// ── algorithms ───────────────────────────────────────────────────────────────
cublasStatus_t cublasLtMatmulAlgoGetIds(cublasLtHandle_t lightHandle, cublasComputeType_t computeType,
                                        cudaDataType_t scaleType, cudaDataType_t Atype, cudaDataType_t Btype,
                                        cudaDataType_t Ctype, cudaDataType_t Dtype, int requestedAlgoCount,
                                        int algoIdsArray[], int* returnAlgoCount) {
    VGRE_HOST_ARGS(algoIdsArray, returnAlgoCount);
    if (!lightHandle || lightHandle->magic != kHandleMagic) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (requestedAlgoCount <= 0 || !algoIdsArray || !returnAlgoCount) return CUBLAS_STATUS_INVALID_VALUE;
    *returnAlgoCount = 0;
    if (typesOk(accOf(computeType), scaleType, Atype, Btype, Ctype, Dtype) == CUBLAS_STATUS_SUCCESS) {
        algoIdsArray[0] = 0;
        *returnAlgoCount = 1;
    }
    return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasLtMatmulAlgoInit(cublasLtHandle_t lightHandle, cublasComputeType_t computeType,
                                      cudaDataType_t scaleType, cudaDataType_t Atype, cudaDataType_t Btype,
                                      cudaDataType_t Ctype, cudaDataType_t Dtype, int algoId, cublasLtMatmulAlgo_t* algo) {
    VGRE_HOST_ARGS(algo);
    if (!lightHandle || lightHandle->magic != kHandleMagic) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!algo || algoId != 0) return CUBLAS_STATUS_INVALID_VALUE;
    const cublasStatus_t s = typesOk(accOf(computeType), scaleType, Atype, Btype, Ctype, Dtype);
    if (s != CUBLAS_STATUS_SUCCESS) return s;
    initAlgo(reinterpret_cast<Algo*>(algo), computeType, scaleType, Atype, Btype, Ctype, Dtype);
    return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasLtMatmulAlgoCheck(cublasLtHandle_t lightHandle, cublasLtMatmulDesc_t operationDesc,
                                       cublasLtMatrixLayout_t Adesc, cublasLtMatrixLayout_t Bdesc,
                                       cublasLtMatrixLayout_t Cdesc, cublasLtMatrixLayout_t Ddesc,
                                       const cublasLtMatmulAlgo_t* algo, cublasLtMatmulHeuristicResult_t* result) {
    VGRE_LT_OPERANDS(vgre_lt::desc(operationDesc), algo, result);
    if (!lightHandle || lightHandle->magic != kHandleMagic) return CUBLAS_STATUS_NOT_INITIALIZED;
    const Algo* a = view<Algo>(algo, kAlgoMagic);
    if (!a || !result) return CUBLAS_STATUS_INVALID_VALUE;
    const cublasStatus_t s = checkMatmul("cublasLtMatmulAlgoCheck", matmul(operationDesc), layout(Adesc), layout(Bdesc),
                                         layout(Cdesc), layout(Ddesc), nullptr);
    if (s != CUBLAS_STATUS_SUCCESS) return s;
    if (a->id != 0) return CUBLAS_STATUS_INVALID_VALUE;
    result->workspaceSize = 0;
    result->state = CUBLAS_STATUS_SUCCESS;
    result->wavesCount = 1.0f;
    return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasLtMatmulAlgoGetHeuristic(cublasLtHandle_t lightHandle, cublasLtMatmulDesc_t operationDesc,
                                              cublasLtMatrixLayout_t Adesc, cublasLtMatrixLayout_t Bdesc,
                                              cublasLtMatrixLayout_t Cdesc, cublasLtMatrixLayout_t Ddesc,
                                              cublasLtMatmulPreference_t preference, int requestedAlgoCount,
                                              cublasLtMatmulHeuristicResult_t heuristicResultsArray[],
                                              int* returnAlgoCount) {
    VGRE_LT_OPERANDS(vgre_lt::desc(operationDesc), heuristicResultsArray, returnAlgoCount);
    static const char* fn = "cublasLtMatmulAlgoGetHeuristic";
    if (!lightHandle || lightHandle->magic != kHandleMagic) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (requestedAlgoCount <= 0 || !heuristicResultsArray || !returnAlgoCount)
        return fail(fn, CUBLAS_STATUS_INVALID_VALUE, "requestedAlgoCount / results");
    *returnAlgoCount = 0;
    const Preference* p = view<Preference>(preference, kPrefMagic);
    if (preference && !p) return fail(fn, CUBLAS_STATUS_INVALID_VALUE, "preference not initialized");
    const MatmulDesc* d = matmul(operationDesc);
    const Layout *la = layout(Adesc), *lb = layout(Bdesc), *lc = layout(Cdesc), *ldd = layout(Ddesc);
    const cublasStatus_t s = checkMatmul(fn, d, la, lb, lc, ldd, nullptr);
    if (s != CUBLAS_STATUS_SUCCESS) return s;
    if (!lc) lc = ldd;
    if (p) {
        if (p->searchMode == CUBLASLT_SEARCH_LIMITED_BY_ALGO_ID) {
            const Algo* given = view<Algo>(&heuristicResultsArray[0].algo, kAlgoMagic);
            if (!given || given->id != 0) return fail(fn, CUBLAS_STATUS_INVALID_VALUE, "LIMITED_BY_ALGO_ID without an initialized algo");
        } else if (p->searchMode != CUBLASLT_SEARCH_BEST_FIT) {
            return fail(fn, CUBLAS_STATUS_INVALID_VALUE, "search mode");
        }
        const uint64_t flags = implFlags(d->computeType, la->type);
        if ((flags & ~p->implMask) != 0) return fail(fn, CUBLAS_STATUS_NOT_SUPPORTED, "CUBLASLT_MATMUL_PREF_IMPL_MASK excludes the CPU algorithm");
        if (p->maxWavesCount > 0 && p->maxWavesCount < 1.0f) return fail(fn, CUBLAS_STATUS_NOT_SUPPORTED, "CUBLASLT_MATMUL_PREF_MAX_WAVES_COUNT");
    }
    hcache().touch(problemKey(d, la, lb, lc, ldd));
    cublasLtMatmulHeuristicResult_t& r = heuristicResultsArray[0];
    initAlgo(reinterpret_cast<Algo*>(&r.algo), d->computeType, d->scaleType, la->type, lb->type, lc->type, ldd->type);
    r.workspaceSize = 0;
    r.state = CUBLAS_STATUS_SUCCESS;
    r.wavesCount = 1.0f;
    std::memset(r.reserved, 0, sizeof r.reserved);
    *returnAlgoCount = 1;
    return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasLtMatmulAlgoCapGetAttribute(const cublasLtMatmulAlgo_t* algo, cublasLtMatmulAlgoCapAttributes_t attr,
                                                 void* buf, size_t sizeInBytes, size_t* sizeWritten) {
    VGRE_HOST_ARGS(algo, buf, sizeWritten);
    const Algo* a = view<Algo>(algo, kAlgoMagic);
    if (!a) return CUBLAS_STATUS_INVALID_VALUE;
    int32_t i32 = 0;
    uint32_t u32 = 0;
    uint64_t u64 = 0;
    const void* src = nullptr;
    size_t size = 0;
    switch (attr) {
    case CUBLASLT_ALGO_CAP_SPLITK_SUPPORT: case CUBLASLT_ALGO_CAP_CTA_SWIZZLING_SUPPORT:
    case CUBLASLT_ALGO_CAP_STRIDED_BATCH_SUPPORT: case CUBLASLT_ALGO_CAP_OUT_OF_PLACE_RESULT_SUPPORT:
    case CUBLASLT_ALGO_CAP_UPLO_SUPPORT: case CUBLASLT_ALGO_CAP_CUSTOM_MEMORY_ORDER:
    case CUBLASLT_ALGO_CAP_POINTER_ARRAY_BATCH_SUPPORT:
        i32 = 1; src = &i32; size = 4; break;
    case CUBLASLT_ALGO_CAP_CUSTOM_OPTION_MAX: case CUBLASLT_ALGO_CAP_LD_NEGATIVE:
    case CUBLASLT_ALGO_CAP_FLOATING_POINT_EMULATION_SUPPORT:
        i32 = 0; src = &i32; size = 4; break;
    case CUBLASLT_ALGO_CAP_REDUCTION_SCHEME_MASK: u32 = CUBLASLT_REDUCTION_SCHEME_MASK; src = &u32; size = 4; break;
    case CUBLASLT_ALGO_CAP_POINTER_MODE_MASK: u32 = 31; src = &u32; size = 4; break;
    case CUBLASLT_ALGO_CAP_EPILOGUE_MASK: u32 = 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 256 | 512; src = &u32; size = 4; break;
    case CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_A_BYTES: case CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_B_BYTES:
    case CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_C_BYTES: case CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_D_BYTES:
        u32 = 1; src = &u32; size = 4; break;
    case CUBLASLT_ALGO_CAP_NUMERICAL_IMPL_FLAGS: u64 = implFlags(a->computeType, a->aType); src = &u64; size = 8; break;
    case CUBLASLT_ALGO_CAP_TILE_IDS: case CUBLASLT_ALGO_CAP_STAGES_IDS: {   // arrays: one UNDEFINED entry
        if (sizeInBytes == 0) {
            if (!sizeWritten) return CUBLAS_STATUS_INVALID_VALUE;
            *sizeWritten = 4;
            return CUBLAS_STATUS_SUCCESS;
        }
        if (!buf || sizeInBytes < 4) return CUBLAS_STATUS_INVALID_VALUE;
        const uint32_t undefined = 0;
        std::memcpy(buf, &undefined, 4);
        if (sizeWritten) *sizeWritten = 4;
        return CUBLAS_STATUS_SUCCESS;
    }
    default: return CUBLAS_STATUS_INVALID_VALUE;
    }
    return getField(src, size, buf, sizeInBytes, sizeWritten);
}
cublasStatus_t cublasLtMatmulAlgoConfigSetAttribute(cublasLtMatmulAlgo_t* algo, cublasLtMatmulAlgoConfigAttributes_t attr,
                                                    const void* buf, size_t sizeInBytes) {
    VGRE_HOST_ARGS(algo, buf);
    Algo* a = view<Algo>(algo, kAlgoMagic);
    if (!a) return CUBLAS_STATUS_INVALID_VALUE;
    Algo copy = *a;
    const cublasStatus_t s = setField(algoField(&copy, attr), buf, sizeInBytes);
    if (s != CUBLAS_STATUS_SUCCESS) return s;
    if (copy.id != 0 || copy.splitK < 1) return CUBLAS_STATUS_INVALID_VALUE;
    *a = copy;
    return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasLtMatmulAlgoConfigGetAttribute(const cublasLtMatmulAlgo_t* algo,
                                                    cublasLtMatmulAlgoConfigAttributes_t attr, void* buf,
                                                    size_t sizeInBytes, size_t* sizeWritten) {
    VGRE_HOST_ARGS(algo, buf, sizeWritten);
    const Algo* a = view<Algo>(algo, kAlgoMagic);
    if (!a) return CUBLAS_STATUS_INVALID_VALUE;
    const Field f = algoField(const_cast<Algo*>(a), attr);
    return getField(f.p, f.size, buf, sizeInBytes, sizeWritten);
}

// ── the matmul ───────────────────────────────────────────────────────────────
cublasStatus_t cublasLtMatmul(cublasLtHandle_t lightHandle, cublasLtMatmulDesc_t computeDesc, const void* alpha,
                              const void* A, cublasLtMatrixLayout_t Adesc, const void* B, cublasLtMatrixLayout_t Bdesc,
                              const void* beta, const void* C, cublasLtMatrixLayout_t Cdesc, void* D,
                              cublasLtMatrixLayout_t Ddesc, const cublasLtMatmulAlgo_t* algo, void* workspace,
                              size_t workspaceSizeInBytes, cudaStream_t stream) {
    VGRE_LIBRARY_CALL(stream, CUBLAS_STATUS_INTERNAL_ERROR, cublasLtMatmul, lightHandle, computeDesc,
                      vgre::api::scalar(alpha, vgre_lt::scalarBytes(computeDesc)), A, Adesc, B, Bdesc,
                      vgre::api::scalar(beta, vgre_lt::scalarBytes(computeDesc)), C, Cdesc, D, Ddesc, algo, workspace,
                      workspaceSizeInBytes, stream);
    VGRE_LT_OPERANDS(alpha, vgre_lt::mat(Adesc, A), vgre_lt::mat(Bdesc, B), beta, vgre_lt::mat(Cdesc, C),
                     vgre_lt::mat(Ddesc, D), vgre_lt::desc(computeDesc), algo, workspace);
    static const char* fn = "cublasLtMatmul";
    (void)workspaceSizeInBytes;
    if (!lightHandle || lightHandle->magic != kHandleMagic) return fail(fn, CUBLAS_STATUS_NOT_INITIALIZED, "lightHandle");
    if (algo && (!view<Algo>(algo, kAlgoMagic) || view<Algo>(algo, kAlgoMagic)->id != 0))
        return fail(fn, CUBLAS_STATUS_INVALID_VALUE, "algo not initialized");
    Problem P;
    const cublasStatus_t s = checkMatmul(fn, matmul(computeDesc), layout(Adesc), layout(Bdesc),
                                         Cdesc ? layout(Cdesc) : layout(Ddesc), layout(Ddesc), &P);
    if (s != CUBLAS_STATUS_SUCCESS) return s;
    if (Cdesc && !layout(Cdesc)) return fail(fn, CUBLAS_STATUS_INVALID_VALUE, "Cdesc not initialized");
    ltLog(2, fn, "m=%lld n=%lld k=%lld batch=%d computeType=%d epilogue=%u", static_cast<long long>(P.m),
          static_cast<long long>(P.n), static_cast<long long>(P.k), P.batch, P.d->computeType, P.d->epilogue);
    if (P.m == 0 || P.n == 0 || P.batch == 0) return CUBLAS_STATUS_SUCCESS;
    const bool betaZeroMode = P.d->pointerMode == CUBLASLT_POINTER_MODE_ALPHA_DEVICE_VECTOR_BETA_ZERO;
    if (!alpha || (!beta && !betaZeroMode) || !D) return fail(fn, CUBLAS_STATUS_INVALID_VALUE, "alpha, beta or D NULL");
    if (P.k > 0 && (!A || !B)) return fail(fn, CUBLAS_STATUS_INVALID_VALUE, "A or B NULL");
    bool betaNonZero = !betaZeroMode;
    if (betaNonZero && P.d->pointerMode != CUBLASLT_POINTER_MODE_DEVICE_VECTOR) betaNonZero = loadScalar(P.d->scaleType, beta) != cd(0, 0);
    if (betaNonZero && !C) return fail(fn, CUBLAS_STATUS_INVALID_VALUE, "C NULL with beta != 0");
    return runMatmul(P, alpha, A, B, beta, C ? C : D, D);
}

// ── matrix transform: C = alpha op(A) + beta op(B) ───────────────────────────
cublasStatus_t cublasLtMatrixTransform(cublasLtHandle_t lightHandle, cublasLtMatrixTransformDesc_t transformDesc,
                                       const void* alpha, const void* A, cublasLtMatrixLayout_t Adesc, const void* beta,
                                       const void* B, cublasLtMatrixLayout_t Bdesc, void* C,
                                       cublasLtMatrixLayout_t Cdesc, cudaStream_t stream) {
    VGRE_LIBRARY_CALL(stream, CUBLAS_STATUS_INTERNAL_ERROR, cublasLtMatrixTransform, lightHandle, transformDesc,
                      vgre::api::scalar(alpha, vgre_lt::scalarBytes(transformDesc)), A, Adesc,
                      vgre::api::scalar(beta, vgre_lt::scalarBytes(transformDesc)), B, Bdesc, C, Cdesc, stream);
    VGRE_LT_OPERANDS(alpha, vgre_lt::mat(Adesc, A), beta, vgre_lt::mat(Bdesc, B), vgre_lt::mat(Cdesc, C));
    static const char* fn = "cublasLtMatrixTransform";
    if (!lightHandle || lightHandle->magic != kHandleMagic) return fail(fn, CUBLAS_STATUS_NOT_INITIALIZED, "lightHandle");
    const TransformDesc* t = view<TransformDesc>(transformDesc, kTransformMagic);
    const Layout* lc = layout(Cdesc);
    if (!t || !lc || !alpha || !beta) return fail(fn, CUBLAS_STATUS_INVALID_VALUE, "descriptor or scalar NULL");
    if (t->pointerMode != CUBLASLT_POINTER_MODE_HOST && t->pointerMode != CUBLASLT_POINTER_MODE_DEVICE)
        return fail(fn, CUBLAS_STATUS_INVALID_VALUE, "pointer mode");
    if (t->transA < 0 || t->transA > 2 || t->transB < 0 || t->transB > 2) return fail(fn, CUBLAS_STATUS_INVALID_VALUE, "transpose");
    const int st = t->scaleType;
    const cd al = loadScalar(st, alpha), be = loadScalar(st, beta);
    const bool useA = al != cd(0, 0), useB = be != cd(0, 0);
    const Layout* la = layout(Adesc);
    const Layout* lb = layout(Bdesc);
    if ((A && !la) || (B && !lb) || (useA && (!A || !la)) || (useB && (!B || !lb)))
        return fail(fn, CUBLAS_STATUS_INVALID_VALUE, "A / B and their layouts");
    const uint64_t m = lc->rows, n = lc->cols;
    for (const Layout* l : {la, lb, lc}) {
        if (!l) continue;
        if (l->order == CUBLASLT_ORDER_COL4_4R2_8C) return fail(fn, CUBLAS_STATUS_NOT_SUPPORTED, "CUBLASLT_ORDER_COL4_4R2_8C");
        if (l->order < CUBLASLT_ORDER_COL || l->order > CUBLASLT_ORDER_COL32_2R_4R4 || !ldOk(l, false))
            return fail(fn, CUBLAS_STATUS_INVALID_VALUE, "order or leading dimension");
        if (tinfo(l->type).cx != tinfo(st).cx) return fail(fn, CUBLAS_STATUS_NOT_SUPPORTED, "complex and real types mixed");
        if (tinfo(l->type).subBits == 4 && l->order != CUBLASLT_ORDER_COL && l->order != CUBLASLT_ORDER_ROW)
            return fail(fn, CUBLAS_STATUS_NOT_SUPPORTED, "FP4 in a tiled order");
        if (l->batchCount != lc->batchCount) return fail(fn, CUBLAS_STATUS_INVALID_VALUE, "batch counts differ");
    }
    auto dimsOk = [&](const Layout* l, int op) {
        return !l || ((op == CUBLAS_OP_N ? l->rows : l->cols) == m && (op == CUBLAS_OP_N ? l->cols : l->rows) == n);
    };
    if (!dimsOk(useA ? la : nullptr, t->transA) || !dimsOk(useB ? lb : nullptr, t->transB))
        return fail(fn, CUBLAS_STATUS_INVALID_VALUE, "matrix sizes do not match");
    if (m == 0 || n == 0 || lc->batchCount == 0) return CUBLAS_STATUS_SUCCESS;
    if (!C) return fail(fn, CUBLAS_STATUS_INVALID_VALUE, "C NULL");
    std::vector<cd> out(static_cast<size_t>(m * n));
    for (int b = 0; b < lc->batchCount; ++b) {
        Mat ma, mb, mc{lc, tinfo(lc->type), batchBase(lc, C, b)};
        if (useA) ma = Mat{la, tinfo(la->type), batchBase(la, A, b)};
        if (useB) mb = Mat{lb, tinfo(lb->type), batchBase(lb, B, b)};
        auto op = [](const Mat& x, int o, int64_t i, int64_t j) {
            cd v = o == CUBLAS_OP_N ? x.get(i, j) : x.get(j, i);
            return o == CUBLAS_OP_C ? std::conj(v) : v;
        };
        // every input read before C is written (C may be A or B)
        for (int64_t j = 0; j < static_cast<int64_t>(n); ++j)
            for (int64_t i = 0; i < static_cast<int64_t>(m); ++i) {
                cd v(0, 0);
                if (useA) v += al * roundScale(st, op(ma, t->transA, i, j));
                if (useB) v += be * roundScale(st, op(mb, t->transB, i, j));
                out[static_cast<size_t>(i + j * static_cast<int64_t>(m))] = roundScale(st, v);
            }
        for (int64_t j = 0; j < static_cast<int64_t>(n); ++j)
            for (int64_t i = 0; i < static_cast<int64_t>(m); ++i) mc.set(i, j, out[static_cast<size_t>(i + j * static_cast<int64_t>(m))]);
    }
    return CUBLAS_STATUS_SUCCESS;
}

}   // extern "C"
