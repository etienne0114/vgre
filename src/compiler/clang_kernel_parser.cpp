#include "vgre/compiler/clang_kernel_parser.h"
#include "vgre/compiler/kernel_cache.h"
#include "vgre/common/logger.h"
#include "vgre/common/system_utils.h"

#if defined(_MSC_VER)
#  pragma warning(push)
#  pragma warning(disable: 4244 4267 4100 4127 4624)
#endif
#include <llvm/Support/JSON.h>
#include <llvm/Support/raw_ostream.h>
#include <llvm/Support/FormatVariadic.h>
#if defined(_MSC_VER)
#  pragma warning(pop)
#endif
#include <cstdio>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <functional>
#include <mutex>
#include <regex>
#include <sstream>
#include <thread>
#include <unordered_map>
#include <unordered_set>

#include "vgre/common/os_backend.h"
#include <atomic>
#if !defined(_WIN32)
#include <pwd.h>       // getpwuid — home dir for temp files
#include <sys/wait.h>  // waitpid — clang subprocess
#include <unistd.h>    // getpid — unique temp-file naming
#else
#include <process.h>   // _getpid
#endif

namespace vgre {
namespace compiler {

// ── Minimal CUDA stub for AST-only analysis ─────────────────────────────────
// Used instead of #include "cpu_cuda_env.h" when running clang++ purely for
// AST structure analysis (argument types, FLOP counts, memory patterns, etc.).
// The full cpu_cuda_env.h pulls in <cmath>, <cstdint>, CUB, cooperative groups
// and other heavy headers, inflating the JSON AST dump to 300-400 MB and
// making llvm::json::parse() consume 600 MB+ of RAM per call.  This inline
// stub provides only the declarations needed to parse typical CUDA kernel
// signatures without errors, keeping the JSON to ~50 KB.
static constexpr const char kAstAnalysisStub[] = R"VGRE_STUB(
// Block re-inclusion of the full vgre CUDA emulation headers.
// This stub provides only what is needed to parse kernel AST without OOM.
#define VGRE_COMPILER_CPU_CUDA_ENV_H
#define VGRE_COMPILER_CPU_CUDA_FP16_H
#define VGRE_COMPILER_CPU_CUDA_WARP_H
#define VGRE_WMMA_EMULATION_H
#define VGRE_COMPILER_CUDA_DEVICE_LIBS_COOPERATIVE_GROUPS_H
#define VGRE_COMPILER_CUDA_DEVICE_LIBS_CUB_FALLBACK_H
#define VGRE_CURAND_KERNEL_H

typedef signed char        int8_t;
typedef short              int16_t;
typedef int                int32_t;
typedef long long          int64_t;
typedef unsigned char      uint8_t;
typedef unsigned short     uint16_t;
typedef unsigned int       uint32_t;
typedef unsigned long long uint64_t;
// size_t must match clang's own builtin typedef for the target it defaults
// to, or clang treats this stub as a real (fatal) redefinition conflict.
// clang's default target here is its own host triple: on Windows that's
// x86_64-pc-windows-msvc (LLP64: size_t is 64-bit but `long` stays 32-bit),
// unlike Linux/macOS's LP64 where `unsigned long` already is 64-bit.
#if defined(_WIN32) || defined(_WIN64)
typedef unsigned long long size_t;
#else
typedef unsigned long      size_t;
#endif

// CUDA kernel annotations — must produce a SectionAttr whose name contains
// "vgre_global" so hasSectionAttr() can identify __global__ functions. Mach-O
// requires the "segment,section" form (clang rejects a bare name on Apple).
#if defined(__APPLE__)
#define __global__ __attribute__((section("__TEXT,vgre_global")))
#define __device__ __attribute__((section("__TEXT,vgre_device")))
#else
#define __global__ __attribute__((section("vgre_global")))
#define __device__ __attribute__((section("vgre_device")))
#endif
#define __host__
#define __shared__
#define __restrict__
#define __forceinline__ inline
#define __noinline__

// Minimal CUDA built-in types
struct dim3 {
    unsigned int x, y, z;
    dim3(unsigned int vx = 1, unsigned int vy = 1, unsigned int vz = 1)
        : x(vx), y(vy), z(vz) {}
    unsigned int total() const { return x * y * z; }
};
extern dim3 threadIdx, blockIdx, blockDim, gridDim;
// The JIT header exposes dynamic shared memory as the `sharedMem` pseudo-variable
// (#define sharedMem (*vgre_jit_get_sharedMem())). Declare it here so kernels that
// reference it (e.g. `float* s = (float*)sharedMem;`) parse during AST analysis.
extern void* sharedMem;

void __syncthreads();
void __syncwarp(unsigned mask = 0xffffffff);

// Scalar math (forward declarations — no heavy <cmath> needed)
float sinf(float); float cosf(float); float tanf(float);
float asinf(float); float acosf(float); float atanf(float);
float atan2f(float, float);
float expf(float); float exp2f(float); float logf(float); float log2f(float);
float powf(float, float); float sqrtf(float); float rsqrtf(float);
float fabsf(float); float floorf(float); float ceilf(float);
float roundf(float); float truncf(float); float fmodf(float, float);
float fmaf(float, float, float);
float fmaxf(float, float); float fminf(float, float); float fdimf(float, float);
float sinhf(float); float coshf(float); float tanhf(float);
float asinhf(float); float acoshf(float); float atanhf(float);
float log10f(float); float log1pf(float); float expm1f(float); float exp10f(float);
float cbrtf(float); float hypotf(float, float); float copysignf(float, float);
float erff(float); float erfcf(float); float lgammaf(float); float tgammaf(float);
float rintf(float); float nearbyintf(float); float remainderf(float, float);
float ldexpf(float, int); float frexpf(float, int*); float modff(float, float*);
float logbf(float); int ilogbf(float); float scalbnf(float, int);
void sincosf(float, float*, float*); void sincospif(float, float*, float*);
float sinpif(float); float cospif(float); float normcdff(float); float erfinvf(float);
long lroundf(float); long long llroundf(float); long lrintf(float); long long llrintf(float);
int isnan(float); int isinf(float); int isfinite(float); int signbit(float);
int abs(int); long labs(long); long long llabs(long long);
int min(int, int); int max(int, int);
unsigned umin(unsigned, unsigned); unsigned umax(unsigned, unsigned);
long long llmin(long long, long long); long long llmax(long long, long long);
int __clz(int); int __popc(unsigned); int __ffs(int); unsigned __brev(unsigned);
int __clzll(long long); int __popcll(unsigned long long); int __ffsll(long long);
unsigned long long __brevll(unsigned long long);
float __fdividef(float, float);
double sin(double); double cos(double); double tan(double);
double exp(double); double log(double); double sqrt(double);
double pow(double, double); double fabs(double);
double floor(double); double ceil(double);
double asin(double); double acos(double); double atan(double); double atan2(double, double);
double sinh(double); double cosh(double); double tanh(double);
double exp2(double); double log2(double); double log10(double); double log1p(double); double expm1(double);
double fmin(double, double); double fmax(double, double); double fmod(double, double);
double fma(double, double, double); double round(double); double trunc(double); double rint(double);
double cbrt(double); double hypot(double, double); double erf(double); double erfc(double);
double rsqrt(double); double copysign(double, double);

// Atomic operations
template<typename T> T atomicAdd(T*, T);
template<typename T> T atomicSub(T*, T);
template<typename T> T atomicExch(T*, T);
template<typename T> T atomicCAS(T*, T, T);
template<typename T> T atomicMin(T*, T);
template<typename T> T atomicMax(T*, T);
template<typename T> T atomicOr(T*, T);
template<typename T> T atomicAnd(T*, T);
template<typename T> T atomicXor(T*, T);
unsigned atomicInc(unsigned*, unsigned);
unsigned atomicDec(unsigned*, unsigned);

// Read-only cache load, fences, block-vote barriers
template<typename T> T __ldg(const T*);
void __threadfence(); void __threadfence_block(); void __threadfence_system();
int  __syncthreads_count(int); int __syncthreads_and(int); int __syncthreads_or(int);
void __nanosleep(unsigned); void __trap();
typedef unsigned long long cudaGraphConditionalHandle;
void cudaGraphSetConditional(cudaGraphConditionalHandle, unsigned);

// Scalar/bit/integer intrinsics
float __saturatef(float);
float __int_as_float(int); int __float_as_int(float);
float __uint_as_float(unsigned); unsigned __float_as_uint(float);
long long __double_as_longlong(double); double __longlong_as_double(long long);
int __double2hiint(double); int __double2loint(double); double __hiloint2double(int, int);
int __mul24(int, int); unsigned __umul24(unsigned, unsigned);
int __mulhi(int, int); unsigned __umulhi(unsigned, unsigned);
int __sad(int, int, int); unsigned __usad(unsigned, unsigned, unsigned);
unsigned __byte_perm(unsigned, unsigned, unsigned);
float rsqrtf(float); float rcbrtf(float);
float norm3df(float, float, float); float rnorm3df(float, float, float);
#define VGRE_ROUNDED(r) \
    float __fadd_##r(float, float); float __fsub_##r(float, float); float __fmul_##r(float, float); \
    float __fdiv_##r(float, float); float __frcp_##r(float); float __fsqrt_##r(float); \
    float __fmaf_##r(float, float, float); double __dadd_##r(double, double); \
    double __dsub_##r(double, double); double __dmul_##r(double, double); \
    double __ddiv_##r(double, double); double __drcp_##r(double); double __dsqrt_##r(double); \
    double __fma_##r(double, double, double); float __double2float_##r(double); \
    int __float2int_##r(float); unsigned __float2uint_##r(float); long long __float2ll_##r(float); \
    unsigned long long __float2ull_##r(float); int __double2int_##r(double); unsigned __double2uint_##r(double); \
    long long __double2ll_##r(double); unsigned long long __double2ull_##r(double); \
    float __int2float_##r(int); float __uint2float_##r(unsigned); float __ll2float_##r(long long); \
    float __ull2float_##r(unsigned long long); double __int2double_##r(int); double __uint2double_##r(unsigned); \
    double __ll2double_##r(long long); double __ull2double_##r(unsigned long long);
VGRE_ROUNDED(rn) VGRE_ROUNDED(rz) VGRE_ROUNDED(ru) VGRE_ROUNDED(rd)
#undef VGRE_ROUNDED
float __frsqrt_rn(float);

// Fast-math intrinsics (the stub omits <cmath>, so declare these directly —
// no clash with glibc's internal libm names here).
float __expf(float); float __exp2f(float); float __exp10f(float);
float __logf(float); float __log2f(float); float __log10f(float);
float __sinf(float); float __cosf(float); float __tanf(float);
float __powf(float, float); void __sincosf(float, float*, float*);

// Warp-level reductions (sm_80+)
unsigned __reduce_add_sync(unsigned, unsigned); int __reduce_add_sync(unsigned, int);
unsigned __reduce_min_sync(unsigned, unsigned); int __reduce_min_sync(unsigned, int);
unsigned __reduce_max_sync(unsigned, unsigned); int __reduce_max_sync(unsigned, int);
unsigned __reduce_and_sync(unsigned, unsigned);
unsigned __reduce_or_sync(unsigned, unsigned);
unsigned __reduce_xor_sync(unsigned, unsigned);

// Warp primitives
template<typename T> T __shfl_sync(unsigned mask, T var, int srcLane, int width = 32);
template<typename T> T __shfl_up_sync(unsigned mask, T var, unsigned delta, int width = 32);
template<typename T> T __shfl_down_sync(unsigned mask, T var, unsigned delta, int width = 32);
template<typename T> T __shfl_xor_sync(unsigned mask, T var, int laneMask, int width = 32);
unsigned __ballot_sync(unsigned mask, int pred);
int __all_sync(unsigned mask, int pred);
int __any_sync(unsigned mask, int pred);

// Half precision: the declarations cuda_fp16.hpp gives (conversions, operators, compound
// assignment, ++/--, intrinsics) without its bodies — enough for the AST of any __half kernel.
struct __half {
    unsigned short __x;
    __half() = default;
    __half(float); __half(double); __half(int); __half(unsigned int); __half(short);
    __half(unsigned short); __half(long long); __half(unsigned long long);
    operator float() const;
};
__half operator+(const __half&, const __half&); __half operator-(const __half&, const __half&);
__half operator*(const __half&, const __half&); __half operator/(const __half&, const __half&);
__half operator-(const __half&); __half operator+(const __half&);
__half& operator+=(__half&, const __half&); __half& operator-=(__half&, const __half&);
__half& operator*=(__half&, const __half&); __half& operator/=(__half&, const __half&);
__half& operator++(__half&); __half operator++(__half&, int);
__half& operator--(__half&); __half operator--(__half&, int);
bool operator==(const __half&, const __half&); bool operator!=(const __half&, const __half&);
bool operator<(const __half&, const __half&); bool operator<=(const __half&, const __half&);
bool operator>(const __half&, const __half&); bool operator>=(const __half&, const __half&);
__half __float2half(float); __half __float2half_rn(float); float __half2float(__half);
__half __hadd(__half, __half); __half __hsub(__half, __half); __half __hmul(__half, __half);
__half __hdiv(__half, __half); __half __hmax(__half, __half); __half __hmin(__half, __half);
__half __hfma(__half, __half, __half); __half __hneg(__half); __half __habs(__half);
bool __heq(__half, __half); bool __hne(__half, __half); bool __hlt(__half, __half);
bool __hle(__half, __half); bool __hgt(__half, __half); bool __hge(__half, __half);
__half hsqrt(__half); __half hrsqrt(__half); __half hrcp(__half); __half hceil(__half);
__half hfloor(__half); __half htrunc(__half); __half hrint(__half); __half hexp(__half);
__half hexp2(__half); __half hexp10(__half); __half hlog(__half); __half hlog2(__half);
__half hlog10(__half); __half hsin(__half); __half hcos(__half);
struct __nv_bfloat16 { unsigned short __x; };

// Cooperative groups stub — provides just enough for AST parsing.
// Actual implementation lives in cuda_device_libs/cooperative_groups.h
// which is still used by the JIT compilation path.
namespace cooperative_groups {
    class thread_block {
    public:
        void sync() const {}
        unsigned size() const { return 0; }
        unsigned thread_rank() const { return 0; }
    };
    class grid_group {
    public:
        void sync() const {}
        unsigned size() const { return 0; }
        unsigned thread_rank() const { return 0; }
        bool is_valid() const { return true; }
    };
    class multi_grid_group {
    public:
        void sync() const {}
        unsigned size() const { return 0; }
        unsigned thread_rank() const { return 0; }
        unsigned num_grids() const { return 1; }
        unsigned grid_rank() const { return 0; }
    };
    // coalesced_group: active-thread subset; sync() + shfl operations
    class coalesced_group {
    public:
        void sync() const {}
        unsigned size() const { return 32; }
        unsigned thread_rank() const { return 0; }
        template<typename T> T shfl(T val, int) const { return val; }
        template<typename T> T shfl_up(T val, unsigned) const { return val; }
        template<typename T> T shfl_down(T val, unsigned) const { return val; }
        template<typename T> T shfl_xor(T val, int) const { return val; }
    };
    template<int Sz> class thread_block_tile {
    public:
        void sync() const {}
        unsigned size() const { return Sz; }
        unsigned thread_rank() const { return 0; }
        template<typename T> T shfl(T val, int) const { return val; }
        template<typename T> T shfl_xor(T val, int) const { return val; }
        template<typename T> T shfl_down(T val, unsigned) const { return val; }
        template<typename T> T shfl_up(T val, unsigned) const { return val; }
    };
    inline thread_block this_thread_block() { return thread_block{}; }
    inline grid_group this_grid() { return grid_group{}; }
    inline multi_grid_group this_multi_grid() { return multi_grid_group{}; }
    inline coalesced_group coalesced_threads() { return coalesced_group{}; }
    template<int Sz>
    inline thread_block_tile<Sz> tiled_partition(const thread_block&) {
        return thread_block_tile<Sz>{};
    }
    // partition_copy stub: forwards to simple sequential copy (AST parse only)
    template<typename Group, typename InIt, typename OutIt1, typename OutIt2, typename Pred>
    inline OutIt1 partition_copy(const Group&, InIt first, InIt last,
                                  OutIt1 out_t, OutIt2 out_f, Pred pred) {
        for (; first != last; ++first) {
            if (pred(*first)) *out_t++ = *first; else *out_f++ = *first;
        }
        return out_t;
    }
    // inclusive_scan / exclusive_scan stubs for AST parsing
    template<typename Group, typename T, typename BinaryOp>
    inline T inclusive_scan(const Group&, T val, BinaryOp) { return val; }
    template<typename Group, typename T>
    inline T inclusive_scan(const Group&, T val) { return val; }
    template<typename Group, typename T, typename BinaryOp>
    inline T exclusive_scan(const Group&, T val, BinaryOp, T init = T{}) { (void)val; return init; }
    template<typename Group, typename T>
    inline T exclusive_scan(const Group&, T, T init = T{}) { return init; }
} // namespace cooperative_groups

// ── Device cuRAND stub — declarations only (Track W) ────────────────────────
// The real generators live in cuda_device_libs/curand_kernel.h and are used by
// the JIT compilation path.  These declarations let the AST-analysis pass parse
// kernels that call curand_init/curand_uniform/curand_normal/etc. without
// pulling in the heavy header.
struct curandStateXORWOW       { unsigned int d; unsigned int v[5]; unsigned int boxmuller_flag; float boxmuller_extra; };
struct curandStatePhilox4_32_10_t { unsigned int c[4]; unsigned int k[2]; unsigned int output[4]; unsigned int pos; };
struct curandStateMRG32k3a     { double s1[3]; double s2[3]; };
struct curandStateMtgp32       { unsigned int s[16]; int pos; };
typedef curandStateXORWOW curandState;
typedef curandStateXORWOW curandState_t;
typedef curandStatePhilox4_32_10_t curandStatePhilox4_32_10;
typedef curandStateMRG32k3a curandStateMRG32k3a_t;
typedef curandStateMtgp32 curandStateMtgp32_t;
// Declare the per-state distribution API for every supported generator.
#define VGRE_CURAND_DECL(ST)                                                   \
    void         curand_init(unsigned long long, unsigned long long,           \
                             unsigned long long, ST*);                         \
    unsigned int curand(ST*);                                                  \
    float        curand_uniform(ST*);                                          \
    double       curand_uniform_double(ST*);                                   \
    float        curand_normal(ST*);                                           \
    double       curand_normal_double(ST*);                                    \
    float        curand_log_normal(ST*, float, float);                         \
    double       curand_log_normal_double(ST*, double, double);               \
    unsigned int curand_poisson(ST*, double);
VGRE_CURAND_DECL(curandStateXORWOW)
VGRE_CURAND_DECL(curandStatePhilox4_32_10_t)
VGRE_CURAND_DECL(curandStateMRG32k3a)
VGRE_CURAND_DECL(curandStateMtgp32)
#undef VGRE_CURAND_DECL
// Built-in vector types + make_* (declarations sufficient for AST parsing).
struct float1 { float x; };
struct float2 { float x, y; };
struct float3 { float x, y, z; };
struct float4 { float x, y, z, w; };
struct double1 { double x; };
struct double2 { double x, y; };
struct double3 { double x, y, z; };
struct double4 { double x, y, z, w; };
struct int1 { int x; };
struct int2 { int x, y; };
struct int3 { int x, y, z; };
struct int4 { int x, y, z, w; };
struct uint1 { unsigned x; };
struct uint2 { unsigned x, y; };
struct uint3 { unsigned x, y, z; };
struct uint4 { unsigned x, y, z, w; };
struct char4 { signed char x, y, z, w; };
struct uchar4 { unsigned char x, y, z, w; };
float2 make_float2(float, float); float3 make_float3(float, float, float);
float4 make_float4(float, float, float, float);
int2 make_int2(int, int); int3 make_int3(int, int, int); int4 make_int4(int, int, int, int);
uint2 make_uint2(unsigned, unsigned); uint4 make_uint4(unsigned, unsigned, unsigned, unsigned);
double2 make_double2(double, double); double4 make_double4(double, double, double, double);
char4 make_char4(signed char, signed char, signed char, signed char);
uchar4 make_uchar4(unsigned char, unsigned char, unsigned char, unsigned char);
float2  curand_normal2(curandStateXORWOW*);
double2 curand_normal2_double(curandStateXORWOW*);
)VGRE_STUB";

// ── Process-level caches shared across all ClangKernelParser instances ──────
// Prevents repeated llvm::json::parse() when different test instances parse
// the same kernel within the same binary run.
namespace {
static std::recursive_mutex& getProcessCacheMutex() {
    static std::recursive_mutex *m = new std::recursive_mutex();   // never destroyed, like the caches
    return *m;
}

static std::unordered_map<std::string, EnhancedKernelIR>& getEnhancedIRCache() {
    static auto *cache = new std::unordered_map<std::string, EnhancedKernelIR>();
    return *cache;
}

// Return the vgre disk cache directory
static std::string getVgreCacheDir() {
    return vgre::common::getCacheRoot() + "/cache";
}

// Strip template arguments from a function/class name for flexible matching.
// Handles nested templates: "vector<pair<float,int>>" → "vector",
// "myKernel<float, 4>" → "myKernel".
// Finds the first '<' at depth 0 and returns everything before it.
static std::string stripTemplateArgs(const std::string& s) {
    // Walk character by character; the first unmatched '<' starts the template args.
    int depth = 0;
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '<') {
            if (depth == 0) return s.substr(0, i); // strip here
            ++depth;
        } else if (s[i] == '>') {
            if (depth > 0) --depth;
        }
    }
    return s; // no template arguments found
}

// Normalize whitespace within template argument lists so that
// "myKernel<float ,4>" and "myKernel<float, 4>" compare equal.
// Removes spaces immediately adjacent to '<', '>', and ','.
static std::string normalizeTemplateName(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        char c = s[i];
        if (c == ' ' || c == '\t') {
            if (!out.empty()) {
                char prev = out.back();
                if (prev == '<' || prev == '>' || prev == ',') continue;
            }
            if (i + 1 < s.size()) {
                char next = s[i + 1];
                if (next == '<' || next == '>' || next == ',') continue;
            }
        }
        out += c;
    }
    return out;
}

// Match a candidate name against a target, ignoring template arguments on
// either side and normalizing whitespace within template argument lists.
static bool kernelNameMatches(const std::string& candidate, const std::string& target) {
    if (target.empty()) return true;       // empty target → match anything
    if (candidate == target) return true;
    std::string normCand = normalizeTemplateName(candidate);
    std::string normTgt  = normalizeTemplateName(target);
    if (normCand == normTgt) return true;
    return stripTemplateArgs(normCand) == stripTemplateArgs(normTgt) ||
           stripTemplateArgs(normCand) == normTgt ||
           normCand == stripTemplateArgs(normTgt);
}

// Compute disk path for a cached EnhancedKernelIR
static std::string enhancedCachePath(const std::string& hash) {
    std::string dir = getVgreCacheDir() + "/" + hash.substr(0, 2);
    try { std::filesystem::create_directories(dir); } catch (...) {}
    return dir + "/" + hash + ".enh.json";
}

// Serialize EnhancedKernelIR to disk
static void saveEnhancedIR(const std::string& hash, const EnhancedKernelIR& ir) {
    std::string path = enhancedCachePath(hash);
    llvm::json::Object obj;
    // Basic KernelIR fields
    obj["name"]   = ir.name;
    obj["source"] = ir.source;
    obj["irCode"] = ir.irCode;
    llvm::json::Array types;
    for (auto t : ir.argTypes) types.push_back(static_cast<int64_t>(t));
    obj["argTypes"] = std::move(types);
    llvm::json::Array anames;
    for (const auto& n : ir.argTypeNames) anames.push_back(n);
    obj["argTypeNames"] = std::move(anames);
    llvm::json::Array sizes;
    for (auto s : ir.argSizes) sizes.push_back(static_cast<int64_t>(s));
    obj["argSizes"] = std::move(sizes);
    obj["usesSharedMem"]              = ir.usesSharedMem;
    obj["usesSyncthreads"]            = ir.usesSyncthreads;
    obj["usesWarpShuffle"]            = ir.usesWarpShuffle;
    obj["sharedMemSize"]              = static_cast<int64_t>(ir.sharedMemSize);
    obj["estimatedInstructionCount"]  = static_cast<int64_t>(ir.estimatedInstructionCount);
    obj["estimatedMemoryAccessCount"] = static_cast<int64_t>(ir.estimatedMemoryAccessCount);
    obj["staticFlopCount"]            = static_cast<int64_t>(ir.staticFlopCount);
    // Enhanced fields
    llvm::json::Object flop;
    flop["addOps"]             = static_cast<int64_t>(ir.flopAnalysis.addOps);
    flop["mulOps"]             = static_cast<int64_t>(ir.flopAnalysis.mulOps);
    flop["divOps"]             = static_cast<int64_t>(ir.flopAnalysis.divOps);
    flop["fmaOps"]             = static_cast<int64_t>(ir.flopAnalysis.fmaOps);
    flop["sqrtOps"]            = static_cast<int64_t>(ir.flopAnalysis.sqrtOps);
    flop["transcendentalOps"]  = static_cast<int64_t>(ir.flopAnalysis.transcendentalOps);
    flop["totalFLOPs"]         = static_cast<int64_t>(ir.flopAnalysis.totalFLOPs);
    obj["flopAnalysis"] = std::move(flop);
    llvm::json::Object prof;
    prof["loadInstructions"]    = static_cast<int64_t>(ir.instructionProfile.loadInstructions);
    prof["storeInstructions"]   = static_cast<int64_t>(ir.instructionProfile.storeInstructions);
    prof["branchInstructions"]  = static_cast<int64_t>(ir.instructionProfile.branchInstructions);
    prof["compareInstructions"] = static_cast<int64_t>(ir.instructionProfile.compareInstructions);
    prof["castInstructions"]    = static_cast<int64_t>(ir.instructionProfile.castInstructions);
    prof["callInstructions"]    = static_cast<int64_t>(ir.instructionProfile.callInstructions);
    prof["totalInstructions"]   = static_cast<int64_t>(ir.instructionProfile.totalInstructions);
    obj["instructionProfile"] = std::move(prof);
    llvm::json::Array pats;
    for (const auto& p : ir.memoryPatterns) {
        llvm::json::Object po;
        po["type"]             = static_cast<int64_t>(static_cast<int>(p.type));
        po["stride"]           = static_cast<int64_t>(p.stride);
        po["isCoalesced"]      = p.isCoalesced;
        po["accessSize"]       = static_cast<int64_t>(p.accessSize);
        po["estimatedAccesses"]= static_cast<int64_t>(p.estimatedAccesses);
        pats.push_back(std::move(po));
    }
    obj["memoryPatterns"] = std::move(pats);
    llvm::json::Array dfuncs;
    for (const auto& f : ir.deviceFunctions) dfuncs.push_back(f);
    obj["deviceFunctions"]        = std::move(dfuncs);
    obj["hasRecursion"]           = ir.hasRecursion;
    obj["hasTemplates"]           = ir.hasTemplates;
    obj["templateSignature"]      = ir.templateSignature;
    obj["estimatedMemoryAccesses"]= static_cast<int64_t>(ir.estimatedMemoryAccesses);
    obj["arithmeticIntensity"]    = ir.arithmeticIntensity;
    std::ofstream f(path);
    if (f.is_open()) {
        f << llvm::formatv("{0:2}", llvm::json::Value(std::move(obj))).str();
    }
}

// Deserialize EnhancedKernelIR from disk; returns true on success
static bool loadEnhancedIR(const std::string& hash, EnhancedKernelIR& outIR) {
    std::string path = enhancedCachePath(hash);
    std::ifstream f(path);
    if (!f.is_open()) return false;
    std::string json((std::istreambuf_iterator<char>(f)),
                      std::istreambuf_iterator<char>());
    auto expected = llvm::json::parse(json);
    if (!expected) return false;
    const auto* obj = expected->getAsObject();
    if (!obj) return false;
    // Basic KernelIR
    outIR.name   = obj->getString("name").value_or("").str();
    outIR.source = obj->getString("source").value_or("").str();
    outIR.irCode = obj->getString("irCode").value_or("").str();
    if (const auto* arr = obj->getArray("argTypes"))
        for (const auto& v : *arr)
            outIR.argTypes.push_back(static_cast<ArgType>(v.getAsInteger().value_or(0)));
    if (const auto* arr = obj->getArray("argTypeNames"))
        for (const auto& v : *arr)
            outIR.argTypeNames.push_back(v.getAsString().value_or("").str());
    if (const auto* arr = obj->getArray("argSizes"))
        for (const auto& v : *arr)
            outIR.argSizes.push_back(static_cast<size_t>(v.getAsInteger().value_or(0)));
    outIR.usesSharedMem              = obj->getBoolean("usesSharedMem").value_or(false);
    outIR.usesSyncthreads            = obj->getBoolean("usesSyncthreads").value_or(false);
    outIR.usesWarpShuffle            = obj->getBoolean("usesWarpShuffle").value_or(false);
    outIR.sharedMemSize              = static_cast<size_t>(obj->getInteger("sharedMemSize").value_or(0));
    outIR.estimatedInstructionCount  = static_cast<uint64_t>(obj->getInteger("estimatedInstructionCount").value_or(0));
    outIR.estimatedMemoryAccessCount = static_cast<uint64_t>(obj->getInteger("estimatedMemoryAccessCount").value_or(0));
    outIR.staticFlopCount            = static_cast<uint64_t>(obj->getInteger("staticFlopCount").value_or(0));
    // Enhanced fields
    if (const auto* fl = obj->getObject("flopAnalysis")) {
        outIR.flopAnalysis.addOps            = static_cast<uint64_t>(fl->getInteger("addOps").value_or(0));
        outIR.flopAnalysis.mulOps            = static_cast<uint64_t>(fl->getInteger("mulOps").value_or(0));
        outIR.flopAnalysis.divOps            = static_cast<uint64_t>(fl->getInteger("divOps").value_or(0));
        outIR.flopAnalysis.fmaOps            = static_cast<uint64_t>(fl->getInteger("fmaOps").value_or(0));
        outIR.flopAnalysis.sqrtOps           = static_cast<uint64_t>(fl->getInteger("sqrtOps").value_or(0));
        outIR.flopAnalysis.transcendentalOps = static_cast<uint64_t>(fl->getInteger("transcendentalOps").value_or(0));
        outIR.flopAnalysis.totalFLOPs        = static_cast<uint64_t>(fl->getInteger("totalFLOPs").value_or(0));
    }
    if (const auto* pr = obj->getObject("instructionProfile")) {
        outIR.instructionProfile.loadInstructions    = static_cast<uint64_t>(pr->getInteger("loadInstructions").value_or(0));
        outIR.instructionProfile.storeInstructions   = static_cast<uint64_t>(pr->getInteger("storeInstructions").value_or(0));
        outIR.instructionProfile.branchInstructions  = static_cast<uint64_t>(pr->getInteger("branchInstructions").value_or(0));
        outIR.instructionProfile.compareInstructions = static_cast<uint64_t>(pr->getInteger("compareInstructions").value_or(0));
        outIR.instructionProfile.castInstructions    = static_cast<uint64_t>(pr->getInteger("castInstructions").value_or(0));
        outIR.instructionProfile.callInstructions    = static_cast<uint64_t>(pr->getInteger("callInstructions").value_or(0));
        outIR.instructionProfile.totalInstructions   = static_cast<uint64_t>(pr->getInteger("totalInstructions").value_or(0));
    }
    if (const auto* pats = obj->getArray("memoryPatterns")) {
        for (const auto& pv : *pats) {
            if (const auto* po = pv.getAsObject()) {
                MemoryAccessPattern p;
                p.type             = static_cast<MemoryAccessPattern::Type>(po->getInteger("type").value_or(4));
                p.stride           = static_cast<size_t>(po->getInteger("stride").value_or(0));
                p.isCoalesced      = po->getBoolean("isCoalesced").value_or(false);
                p.accessSize       = static_cast<size_t>(po->getInteger("accessSize").value_or(4));
                p.estimatedAccesses= static_cast<uint64_t>(po->getInteger("estimatedAccesses").value_or(0));
                outIR.memoryPatterns.push_back(p);
            }
        }
    }
    if (const auto* df = obj->getArray("deviceFunctions"))
        for (const auto& v : *df)
            outIR.deviceFunctions.push_back(v.getAsString().value_or("").str());
    outIR.hasRecursion            = obj->getBoolean("hasRecursion").value_or(false);
    outIR.hasTemplates            = obj->getBoolean("hasTemplates").value_or(false);
    outIR.templateSignature       = obj->getString("templateSignature").value_or("").str();
    outIR.estimatedMemoryAccesses = static_cast<uint64_t>(obj->getInteger("estimatedMemoryAccesses").value_or(0));
    outIR.arithmeticIntensity     = obj->getNumber("arithmeticIntensity").value_or(0.0);
    return true;
}
} // anonymous namespace

ClangKernelParser::ClangKernelParser() {
    // Initialize persistent cache on first use
    KernelCache::instance().initialize();
}

ClangKernelParser::~ClangKernelParser() = default;

static uint64_t countInstructionsRecursively(const llvm::json::Object* obj) {
    if (!obj) return 0;
    uint64_t count = 0;
    
    std::string kind = obj->getString("kind").value_or("").str();
    // Core Compute & Memory Ops
    if (kind == "BinaryOperator" || kind == "UnaryOperator" || 
        kind == "ArraySubscriptExpr" || kind == "MemberExpr" ||
        kind == "CallExpr" || kind == "ImplicitCastExpr") {
        count = 1;
    }
    // Control Flow and Structure
    if (kind == "ForStmt" || kind == "WhileStmt" || kind == "DoStmt") {
        // Kernels typically run many iterations; 32 is a reasonable warp-aligned minimum for estimation
        count = 32; 
    } else if (kind == "IfStmt" || kind == "SwitchStmt" || kind == "ConditionalOperator") {
        // Branches have a cost of comparison + jump
        count = 4;
    }
    
    const auto* inner = obj->getArray("inner");
    if (inner) {
        for (const auto& node : *inner) {
            if (const auto* child = node.getAsObject()) {
                count += countInstructionsRecursively(child);
            }
        }
    }
    return count;
}

std::string ClangKernelParser::runClangAstDump(const std::string& source) {
    // Generate hash for cache key
    std::string sourceHash = std::to_string(std::hash<std::string>{}(source));
    
    VGRE_LOG_INFO("ClangKernelParser", "Source hash: " + sourceHash.substr(0, 16) + "... (length: " + std::to_string(source.length()) + " bytes)");
    
    // Check persistent disk cache first (FAST PATH)
    std::string cachedAst;
    if (KernelCache::instance().getAST(sourceHash, cachedAst)) {
        VGRE_LOG_INFO("ClangKernelParser", "✓ Persistent cache HIT - skipping Clang invocation");
        return cachedAst;
    }
    
    // Check in-memory AST cache (MEDIUM PATH)
    {
        std::lock_guard<std::recursive_mutex> lock(cacheMutex_);
        auto it = astCache_.find(sourceHash);
        if (it != astCache_.end()) {
            VGRE_LOG_INFO("ClangKernelParser", "✓ Memory cache HIT");
            return it->second;
        }
    }
    
    // SLOW PATH: Run Clang (only happens on first parse of new kernel)
    VGRE_LOG_WARN("ClangKernelParser", "✗ Cache MISS - running Clang (this will be slow ~25s)");
    
    auto tmpDir = std::filesystem::temp_directory_path();
    // Unique temp-file name per process + per call. A previously-fixed name
    // ("vgre_kernel_tmp.cu") raced when multiple processes/threads ran AST
    // analysis concurrently: each clobbered the others' file, so clang read a
    // half-written or wrong source and aborted. Key on pid + source hash + an
    // atomic counter so concurrent AST dumps never collide.
    static std::atomic<uint64_t> s_astTmpSeq{0};
#if defined(_WIN32)
    long pid = _getpid();
#else
    long pid = static_cast<long>(::getpid());
#endif
    std::string tempName = "vgre_kernel_" + std::to_string(pid) + "_" +
                           sourceHash.substr(0, 16) + "_" +
                           std::to_string(s_astTmpSeq.fetch_add(1)) + ".cu";
    std::string tempPath = (tmpDir / tempName).string();

    std::ofstream ofs(tempPath);
    if (!ofs.is_open()) {
        VGRE_LOG_ERROR("ClangKernelParser", "Failed to create temp file: " + tempPath);
        return "";
    }
    ofs << source;
    ofs.close();

    // Run clang++ via fork+execvp (POSIX) or popen (Windows) to get JSON AST.
    // Using execvp avoids shell injection: paths and flags are never interpreted
    // by a shell, so a kernel source file with backticks or $() in its path
    // cannot execute arbitrary commands.
    std::string includePath = vgre::common::findIncludeDir();
    std::string clangPath   = vgre::common::findCompilerPath();

    std::string result;
    int status = -1;

    // Run the clang AST dump with bounded retries on *transient* failures only
    // (pipe()/fork() resource exhaustion, or the child killed by a signal under
    // heavy parallel load).  A clean non-zero clang exit is a genuine parse error
    // and is not retried.
    const int kMaxAstAttempts = 4;
    for (int attempt = 0; attempt < kMaxAstAttempts; ++attempt) {
      result.clear();
      status = -1;
      bool transient = false;
#if defined(_WIN32)
      {
        // -D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH + VCToolsInstallDir:
        // this clang (pinned to LLVM 18) auto-detects an MSVC toolset to
        // borrow STL headers from, and on a machine with multiple
        // side-by-side VS installs (e.g. a newer "Insiders" build alongside
        // the stable one) it can pick a too-new STL that uses syntax clang
        // 18 doesn't parse at all (not just a version-gate #error the
        // _ALLOW_ define can paper over, but genuine unsupported syntax).
        // -vctoolsdir is clang-cl-only ("unknown argument" on plain
        // clang++); the plain driver instead reads the VCToolsInstallDir
        // environment variable when probing for a toolchain, exactly like a
        // vcvars-initialized shell would already have set, so set it here
        // for the child process to pin the toolset instead of leaving
        // clang to auto-detect whichever install ranks "latest".
        if (std::string dir = vgre::common::findMSVCToolsDir(); !dir.empty()) {
            _putenv_s("VCToolsInstallDir", (dir + "\\").c_str());
        }
        std::string inner = "\"" + clangPath + "\" -Xclang -ast-dump=json -fsyntax-only -xc++ -w"
                          " -fno-delayed-template-parsing -D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH"
                          " -I\"" + includePath + "\" \""
                          + tempPath + "\" 2>&1";
        // _popen() on Windows runs the command via `cmd.exe /C <command>`. When
        // <command> itself starts with a quoted token (the exe path here) but
        // doesn't also end in one, cmd.exe's own quote-stripping heuristic for
        // /C doesn't fire, and the extra layer of quoting _popen adds around
        // the whole string collides with our leading quote — cmd.exe then
        // mis-parses the drive-letter path as a malformed volume label
        // ("The filename, directory name, or volume label syntax is
        // incorrect."), and clang never runs. Wrapping the entire command in
        // one more outer pair of quotes is the documented fix: it makes the
        // combined string start AND end with '"', which is exactly the shape
        // cmd.exe's /C stripping expects, restoring our intended inner quoting.
        std::string cmd = "\"" + inner + "\"";
        char buffer[8192];
        FILE* pipe = _popen(cmd.c_str(), "r");
        if (pipe) {
            result.reserve(65536);
            while (fgets(buffer, sizeof(buffer), pipe)) result += buffer;
            status = _pclose(pipe);
        } else {
            transient = true;  // command interpreter could not be started
        }
      }
#else
      {
        // Pipe: parent reads child's stdout+stderr.
        int pipefds[2];
        if (::pipe(pipefds) != 0) {
            transient = true;  // fd exhaustion
        } else {
          pid_t pid = fork();
          if (pid == 0) {
              // Child: redirect stdout+stderr into write end of pipe.
              close(pipefds[0]);
              dup2(pipefds[1], STDOUT_FILENO);
              dup2(pipefds[1], STDERR_FILENO);
              close(pipefds[1]);
              const char* argv[] = {
                clangPath.c_str(),
                "-Xclang", "-ast-dump=json",
                "-fsyntax-only", "-xc++", "-w",
                "-fno-delayed-template-parsing",
                "-I", includePath.c_str(),
                tempPath.c_str(),
                nullptr
              };
              execvp(clangPath.c_str(), const_cast<char* const*>(argv));
              std::_Exit(127);
          } else if (pid > 0) {
              close(pipefds[1]);
              result.reserve(65536);
              char buffer[8192];
              ssize_t n;
              while ((n = read(pipefds[0], buffer, sizeof(buffer))) > 0)
                  result.append(buffer, static_cast<size_t>(n));
              close(pipefds[0]);
              int wstatus = 0;
              waitpid(pid, &wstatus, 0);
              if (WIFEXITED(wstatus)) {
                  status = WEXITSTATUS(wstatus);  // clang ran; exit code authoritative
              } else {
                  status = 1;                     // killed by signal — transient
                  transient = true;
              }
          } else {
              close(pipefds[0]);
              close(pipefds[1]);
              transient = true;  // fork() failed
          }
        }
      }
#endif
      if (!transient) break;  // got a real result (success or genuine parse error)
      if (attempt + 1 < kMaxAstAttempts) {
          VGRE_LOG_WARN("ClangKernelParser",
              "clang AST dump transient failure (attempt " +
              std::to_string(attempt + 1) + "/" + std::to_string(kMaxAstAttempts) +
              ") — retrying after backoff");
          std::this_thread::sleep_for(std::chrono::milliseconds(50 * (attempt + 1)));
      }
    }

    if (status != 0) {
        VGRE_LOG_ERROR("ClangKernelParser",
            "Clang AST dump failed (exit " + std::to_string(status) + "):\n" + result);
        std::filesystem::remove(tempPath);
        return "";
    }

    if (result.empty()) {
        VGRE_LOG_WARN("ClangKernelParser", "Command returned NO output");
    }

    std::filesystem::remove(tempPath);
    
    // Cache the AST result in BOTH caches
    {
        std::lock_guard<std::recursive_mutex> lock(cacheMutex_);
        astCache_[sourceHash] = result;
    }
    
    // Store in persistent cache for future runs
    KernelCache::instance().putAST(sourceHash, result);
    VGRE_LOG_INFO("ClangKernelParser", "✓ AST cached - subsequent parses will be instant");
    
    return result;
}

// ── PTX source detection and conversion ──────────────────────────────────────
// Detects raw PTX source (.version / .target) and extracts the kernel's
// parameter signature (types and sizes) from its `.entry` declaration. The
// parameter-only C++ wrapper it also builds is never executed: raw PTX runs on
// the PTX interpreter.

static bool isPTXSource(const std::string &src) {
    return src.find(".version") != std::string::npos &&
           src.find(".target")  != std::string::npos;
}

// Map a PTX scalar-type token (.u64, .s32, .f32, …) to a C++ type string.
// If the parameter carries a `.ptr` qualifier, return "void*".
static std::string ptxTypeToCpp(const std::string &ptxType, bool isPtr) {
    if (isPtr) return "void*";
    if (ptxType == ".u64" || ptxType == ".b64") return "unsigned long long";
    if (ptxType == ".s64")                       return "long long";
    if (ptxType == ".u32" || ptxType == ".b32") return "unsigned int";
    if (ptxType == ".s32")                       return "int";
    if (ptxType == ".u16" || ptxType == ".b16") return "unsigned short";
    if (ptxType == ".s16")                       return "short";
    if (ptxType == ".u8"  || ptxType == ".b8")  return "unsigned char";
    if (ptxType == ".s8")                        return "char";
    if (ptxType == ".f32")                       return "float";
    if (ptxType == ".f64")                       return "double";
    if (ptxType == ".pred")                      return "int";
    return "unsigned int";  // safe fallback
}

// Convert a full PTX source file to equivalent CUDA C++ for the named kernel.
// Returns empty string if the named .entry directive is not found.
static std::string convertPTXToCUDA(const std::string &ptxSrc,
                                     const std::string &kernelName,
                                     KernelIR &outIR) {
    // Locate the .entry directive for the requested kernel.
    std::string entryPat = ".entry " + kernelName;
    size_t entryPos = ptxSrc.find(entryPat);
    if (entryPos == std::string::npos) return "";

    size_t paramStart = ptxSrc.find('(', entryPos + entryPat.size());
    size_t paramEnd   = (paramStart != std::string::npos)
                            ? ptxSrc.find(')', paramStart + 1)
                            : std::string::npos;

    std::string paramListStr;
    if (paramStart != std::string::npos && paramEnd != std::string::npos)
        paramListStr = ptxSrc.substr(paramStart + 1, paramEnd - paramStart - 1);

    // Parse each ".param .TYPE [.ptr] name" entry.
    std::vector<std::string> cppParams;
    outIR.argTypes.clear();
    outIR.argTypeNames.clear();

    // Leaky static (never destroyed): runs on the JIT worker, which may execute
    // during process teardown while static locals are being destroyed.
    static const std::regex *kParamRe = new std::regex(
        R"(\.param\s+(\.\w+)(?:\s+\.align\s+\d+)?\s*(\.ptr\s+[.\w]+)?\s+(\w+))");
    auto pit = std::sregex_iterator(paramListStr.begin(), paramListStr.end(), *kParamRe);
    for (auto pend = std::sregex_iterator(); pit != pend; ++pit) {
        std::string scalarType = (*pit)[1].str();
        bool isPtr             = !(*pit)[2].str().empty();
        std::string pname      = (*pit)[3].str();
        std::string cppType    = ptxTypeToCpp(scalarType, isPtr);
        ArgType at = ArgType::UINT32;
        size_t  sz = 4;
        if (isPtr) {
            at = ArgType::POINTER; sz = sizeof(void*);
        } else if (scalarType == ".f32") {
            at = ArgType::FLOAT32; sz = 4;
        } else if (scalarType == ".f64") {
            at = ArgType::FLOAT64; sz = 8;
        } else if (scalarType == ".s32") {
            at = ArgType::INT32;   sz = 4;
        } else if (scalarType == ".s64") {
            at = ArgType::INT64;   sz = 8;
        } else if (scalarType == ".u64" || scalarType == ".b64") {
            at = ArgType::UINT64;  sz = 8;
        } else if (scalarType == ".u32" || scalarType == ".b32") {
            at = ArgType::UINT32;  sz = 4;
        } else if (scalarType == ".u16" || scalarType == ".b16" ||
                   scalarType == ".s16") {
            at = ArgType::UINT32;  sz = 2;
        } else if (scalarType == ".u8"  || scalarType == ".b8" ||
                   scalarType == ".s8") {
            at = ArgType::UINT32;  sz = 1;
        }
        cppParams.push_back(cppType + " " + pname);
        outIR.argTypeNames.push_back(cppType);
        outIR.argTypes.push_back(at);
        outIR.argSizes.push_back(sz);
    }

    // Locate the kernel body between the outer braces.
    size_t bodyOpen = (paramEnd != std::string::npos)
                          ? ptxSrc.find('{', paramEnd + 1)
                          : std::string::npos;
    if (bodyOpen == std::string::npos) return "";

    // Walk braces to find the matching close.
    size_t bodyClose = std::string::npos;
    int depth = 1;
    for (size_t i = bodyOpen + 1; i < ptxSrc.size(); ++i) {
        if (ptxSrc[i] == '{') ++depth;
        else if (ptxSrc[i] == '}') { if (--depth == 0) { bodyClose = i; break; } }
    }
    if (bodyClose == std::string::npos) return "";

    std::string ptxBody = ptxSrc.substr(bodyOpen + 1, bodyClose - bodyOpen - 1);

    // Translate the PTX body to C++ line by line.
    // .reg declarations are dropped; `ret` becomes `return;`; unrecognised
    // instructions are emitted as comments so the wrapper body is valid C++.
    std::ostringstream cppBody;
    std::istringstream bodyStream(ptxBody);
    std::string line;
    while (std::getline(bodyStream, line)) {
        // Strip leading/trailing whitespace.
        size_t s = line.find_first_not_of(" \t\r\n");
        if (s == std::string::npos) continue;
        std::string t = line.substr(s);
        if (t.empty() || t[0] == '/' || t[0] == ';') continue;
        if (t[0] == '.' && t.substr(0, 4) == ".reg") continue;  // drop register decls
        if (t[0] == '.' && t.substr(0, 5) == ".loc")  continue;  // drop debug info
        if (t == "ret;" || t == "ret") { cppBody << "    return;\n"; continue; }
        // Everything else: emit as a comment so compilation doesn't fail.
        cppBody << "    /* PTX: " << t << " */\n";
    }

    // Build the CUDA C++ kernel source.
    std::ostringstream cuda;
    cuda << "__global__ void " << kernelName << "(";
    for (size_t i = 0; i < cppParams.size(); ++i) {
        if (i) cuda << ", ";
        cuda << cppParams[i];
    }
    cuda << ") {\n" << cppBody.str() << "}\n";

    outIR.name   = kernelName;
    outIR.source = cuda.str();
    return cuda.str();
}

VGREResult ClangKernelParser::parse(const std::string& name,
                                  const std::string& source,
                                  KernelIR& outIR) {
    // 1. Check in-memory cache first to avoid slow Clang process
    std::string cacheKey = name + ":::" + source;
    {
        std::lock_guard<std::recursive_mutex> lock(cacheMutex_);
        auto it = cache_.find(cacheKey);
        if (it != cache_.end()) {
            VGRE_LOG_DEBUG("ClangKernelParser", "Parser Cache HIT for kernel: " + name);
            outIR = it->second;
            return VGREResult::SUCCESS;
        }
    }

    VGRE_LOG_INFO("ClangKernelParser", "Authoritative Parsing: " + name);

    // ── PTX fast path ─────────────────────────────────────────────────────────
    // Full PTX source (.version + .target) cannot be parsed as C++ by Clang:
    // take the kernel signature from the PTX parameter list instead.
    if (isPTXSource(source)) {
        VGRE_LOG_INFO("ClangKernelParser",
                      "PTX source detected — converting to CUDA C++ for: " + name);
        KernelIR ptxIR;
        std::string cudaSrc = convertPTXToCUDA(source, name, ptxIR);
        if (cudaSrc.empty()) {
            VGRE_LOG_ERROR("ClangKernelParser",
                           "PTX kernel '" + name + "' not found in PTX source");
            return VGREResult::ERR_INVALID_KERNEL;
        }
        // Only the signature is taken from the PTX: the IR keeps the original PTX
        // text as its source, so nothing can mistake the parameter-only C++
        // wrapper for an executable kernel body. Raw PTX kernels execute on the
        // PTX interpreter (RuntimeEngine::registerKernel).
        outIR = ptxIR;
        outIR.source = source;
        // Store in memory cache keyed by the ORIGINAL PTX source.
        std::lock_guard<std::recursive_mutex> lock(cacheMutex_);
        cache_[name + ":::" + source] = outIR;
        return VGREResult::SUCCESS;
    }

    // Use the minimal analysis stub (NOT the full cpu_cuda_env.h) so that the
    // clang JSON AST stays small (~50 KB vs ~300 MB) — avoids OOM during parsing.
    std::string sourceWithHeader = std::string(kAstAnalysisStub) + source;
    std::string sourceHash = std::to_string(std::hash<std::string>{}(sourceWithHeader));

    // Check KernelIR disk cache first (Ultra-Fast Path)
    if (KernelCache::instance().getKernelIR(sourceHash, name, outIR)) {
        VGRE_LOG_INFO("ClangKernelParser", "✓ KernelIR cache HIT for " + name + " (hash: " + sourceHash.substr(0,8) + ")");
        // Update memory cache
        std::lock_guard<std::recursive_mutex> lock(cacheMutex_);
        cache_[cacheKey] = outIR;
        return VGREResult::SUCCESS;
    }

    std::string jsonAst = runClangAstDump(sourceWithHeader);

    if (jsonAst.empty()) {
        VGRE_LOG_ERROR("ClangKernelParser", "Failed to get AST from Clang");
        return VGREResult::ERR_COMPILATION;
    }

    auto expectedAst = llvm::json::parse(jsonAst);
    if (!expectedAst) {
        VGRE_LOG_ERROR("ClangKernelParser", "Failed to parse Clang JSON AST");
        return VGREResult::ERR_INVALID_KERNEL;
    }

    const auto* root = expectedAst->getAsObject();
    if (!root) return VGREResult::ERR_INVALID_KERNEL;

    const auto* inner = root->getArray("inner");
    if (!inner) return VGREResult::ERR_INVALID_KERNEL;

    bool found = false;
    // Helper: check whether a FunctionDecl node has a SectionAttr whose name
    // contains "vgre_global". Substring match so the macOS Mach-O form
    // "__TEXT,vgre_global" is recognised the same as the ELF "vgre_global".
    auto hasSectionAttr = [](const llvm::json::Object* funcObj) -> bool {
        const auto* inner = funcObj->getArray("inner");
        if (!inner) return false;
        for (const auto& child : *inner) {
            const auto* childObj = child.getAsObject();
            if (childObj && childObj->getString("kind").value_or("") == "SectionAttr" &&
                childObj->getString("section_name").value_or("").find("vgre_global") !=
                    llvm::StringRef::npos) {
                return true;
            }
        }
        return false;
    };

    std::function<const llvm::json::Object*(const llvm::json::Array*, const std::string&)> findKernel;
    findKernel = [&](const llvm::json::Array* innerArray, const std::string& targetName) -> const llvm::json::Object* {
        if (!innerArray) return nullptr;

        for (const auto& node : *innerArray) {
            const auto* obj = node.getAsObject();
            if (!obj) continue;

            std::string kind = obj->getString("kind").value_or("").str();

            if (kind == "FunctionDecl") {
                std::string funcName = obj->getString("name").value_or("").str();
                if (kernelNameMatches(funcName, targetName) && hasSectionAttr(obj)) {
                    return obj;
                }
            } else if (kind == "FunctionTemplateDecl") {
                // Primary template: contains TemplateTypeParmDecl + FunctionDecl children.
                std::string tplName = obj->getString("name").value_or("").str();
                if (kernelNameMatches(tplName, targetName)) {
                    const auto* tplInner = obj->getArray("inner");
                    if (tplInner) {
                        for (const auto& tplChild : *tplInner) {
                            const auto* tplChildObj = tplChild.getAsObject();
                            if (!tplChildObj) continue;
                            std::string ck = tplChildObj->getString("kind").value_or("").str();
                            if (ck == "FunctionDecl") {
                                if (hasSectionAttr(tplChildObj) || !targetName.empty()) {
                                    return tplChildObj;
                                }
                            }
                        }
                    }
                }
            } else if (kind == "FunctionTemplateSpecializationDecl" || kind == "FunctionDecl") {
                // Explicit template specializations emitted as FunctionDecl with a
                // templateSpecializationArgs field, or a dedicated specialization node.
                std::string funcName = obj->getString("name").value_or("").str();
                if (kernelNameMatches(funcName, targetName) && hasSectionAttr(obj)) {
                    return obj;
                }
            } else if (kind == "ClassTemplateDecl" || kind == "ClassTemplateSpecializationDecl" ||
                       kind == "CXXRecordDecl") {
                // Classes/structs may contain __global__ static member functions.
                const auto* nested = findKernel(obj->getArray("inner"), targetName);
                if (nested) return nested;
            } else if (kind == "LinkageSpecDecl" || kind == "NamespaceDecl") {
                // Recurse into extern "C" blocks and namespaces.
                const auto* nested = findKernel(obj->getArray("inner"), targetName);
                if (nested) return nested;
            }
        }
        return nullptr;
    };

    const auto* kernelObj = findKernel(inner, name);
    if (!kernelObj && !name.empty()) {
        // Kernel not found in this AST — the AST cache may have a hash
        // collision (different kernel source hashing to the same key).
        // Evict the stale AST entry and re-run Clang to get the correct AST.
        VGRE_LOG_WARN("ClangKernelParser",
                      "Kernel '" + name + "' not found in cached AST (hash: " +
                      sourceHash.substr(0, 8) + ") — evicting and re-parsing.");
        KernelCache::instance().evictAST(sourceHash);
        {
            std::lock_guard<std::recursive_mutex> lock(cacheMutex_);
            astCache_.erase(sourceHash);
        }
        // Re-run Clang (cache miss guaranteed after eviction above).
        jsonAst = runClangAstDump(sourceWithHeader);
        if (jsonAst.empty()) {
            VGRE_LOG_ERROR("ClangKernelParser", "Re-parse failed for '" + name + "'");
            return VGREResult::ERR_COMPILATION;
        }
        auto expectedAst2 = llvm::json::parse(jsonAst);
        if (!expectedAst2) return VGREResult::ERR_INVALID_KERNEL;
        const auto* root2 = expectedAst2->getAsObject();
        if (!root2) return VGREResult::ERR_INVALID_KERNEL;
        inner = root2->getArray("inner");
        if (!inner) return VGREResult::ERR_INVALID_KERNEL;
        kernelObj = findKernel(inner, name);
        if (!kernelObj) {
            VGRE_LOG_ERROR("ClangKernelParser",
                           "Kernel '" + name + "' not found even after fresh Clang parse");
            return VGREResult::ERR_INVALID_KERNEL;
        }
        // inner now points into expectedAst2 which is stack-allocated — safe
        // because we do not return or yield between here and the use below.
        // Store root2/expectedAst2 so they outlive the kernelObj pointer.
        // (expectedAst is still in scope and will be used if kernelObj came from it)
        expectedAst = std::move(expectedAst2);
        root = expectedAst->getAsObject();
    }

    if (kernelObj) {
        found = true;
        // Extract parameters from kernelObj
        std::string funcName = kernelObj->getString("name").value_or("").str();
        outIR.name = funcName;
        outIR.source = source;
        outIR.argTypes.clear();
        outIR.argTypeNames.clear();
        outIR.argSizes.clear();

        const auto* funcInner = kernelObj->getArray("inner");
        if (funcInner) {
            for (const auto& child : *funcInner) {
                const auto* pObj = child.getAsObject();
                if (pObj && pObj->getString("kind").value_or("") == "ParmVarDecl") {
                    const auto* typeObj = pObj->getObject("type");
                    if (typeObj) {
                        std::string qualType = typeObj->getString("qualType").value_or("").str();
                        outIR.argTypeNames.push_back(qualType);
                        
                        bool recognized = false;
                        bool isPointer = (qualType.find('*') != std::string::npos);
                        ArgType at = mapType(qualType, isPointer, recognized);
                        outIR.argTypes.push_back(at);
                        
                        if (at == ArgType::STRUCT) {
                            outIR.argSizes.push_back(computeStructSize(qualType, source));
                        } else {
                            outIR.argSizes.push_back(0);
                        }
                    }
                }
            }
        }
        outIR.usesSharedMem = (source.find("__shared__") != std::string::npos ||
                               source.find("sharedMem") != std::string::npos);
        outIR.usesSyncthreads  = (source.find("__syncthreads") != std::string::npos);
        // All warp-cooperative intrinsics need the per-block warp buffer: the
        // raw shuffles/ballot plus the vote helpers (__any_sync/__all_sync use
        // __ballot_sync) and the sm_80+ warp reductions (__reduce_*_sync use
        // __shfl_xor_sync). Missing any of these forces a serial fallback that
        // returns a thread's own value instead of the cross-lane result.
        outIR.usesWarpShuffle  = (source.find("__shfl") != std::string::npos
                               || source.find("__ballot_sync") != std::string::npos
                               || source.find("__any_sync") != std::string::npos
                               || source.find("__all_sync") != std::string::npos
                               || source.find("__reduce_") != std::string::npos
                               || source.find("__match_") != std::string::npos);

        // Authoritative Instruction Estimation (AST-based)
        outIR.estimatedInstructionCount = countInstructionsRecursively(kernelObj);
        // Apply intelligent minimum based on kernel complexity
        // Simple kernels have at least 5 instructions (prologue + epilogue)
        // But if we found any operations, trust the count
        if (outIR.estimatedInstructionCount == 0) {
            // Empty kernel body - use minimal count
            outIR.estimatedInstructionCount = 5;
        }
    }

    if (!found) {
        VGRE_LOG_ERROR("ClangKernelParser", "Kernel function not found or not __global__: " + name);
        return VGREResult::ERR_INVALID_KERNEL;
    }

    // Store to persistent cache for "Very Firster" speed in next sessions
    KernelCache::instance().putKernelIR(sourceHash, name, outIR);

    {
        std::lock_guard<std::recursive_mutex> lock(cacheMutex_);
        cache_[cacheKey] = outIR;
    }

    return VGREResult::SUCCESS;
}



// ── Enhanced Analysis Functions ────────────────────────────────────────────

bool ClangKernelParser::isFLOPOperation(const std::string& opcode) {
    static const std::unordered_set<std::string> flopOps = {
        "+", "-", "*", "/", "+=", "-=", "*=", "/=",
        "fadd", "fsub", "fmul", "fdiv"
    };
    return flopOps.find(opcode) != flopOps.end();
}

bool ClangKernelParser::isMemoryOperation(const std::string& kind) {
    return (kind == "ArraySubscriptExpr" || kind == "MemberExpr" || 
            kind == "DeclRefExpr" || kind == "UnaryOperator");
}


VGREResult ClangKernelParser::parseEnhanced(const std::string& name,
                                           const std::string& source,
                                           EnhancedKernelIR& outIR) {
    // Build cache keys up-front (needed by all cache tiers)
    std::string cacheKey = name + ":::" + source;
    std::string enhHash = std::to_string(std::hash<std::string>{}(cacheKey));
    std::string sourceWithHeader = std::string(kAstAnalysisStub) + source;

    // ── Fast paths: check all cache tiers BEFORE calling parse() so that
    // the outIR is still empty when loadEnhancedIR() pushes into its vectors.

    // 1. Process-level static cache (instant, within-binary sharing)
    {
        std::lock_guard<std::recursive_mutex> lock(getProcessCacheMutex());
        auto it = getEnhancedIRCache().find(cacheKey);
        if (it != getEnhancedIRCache().end()) {
            VGRE_LOG_DEBUG("ClangKernelParser", "EnhancedIR process-cache HIT for " + name);
            outIR = it->second;
            return VGREResult::SUCCESS;
        }
    }

    // 2. Instance-level cache (intra-instance fast path)
    {
        std::lock_guard<std::recursive_mutex> lock(cacheMutex_);
        auto it = enhancedCache_.find(cacheKey);
        if (it != enhancedCache_.end()) {
            outIR = it->second;
            std::lock_guard<std::recursive_mutex> slock(getProcessCacheMutex());
            getEnhancedIRCache()[cacheKey] = outIR;
            return VGREResult::SUCCESS;
        }
    }

    // 3. Disk cache (skips llvm::json::parse entirely on warm runs)
    //    outIR must be default-constructed here so push_back starts from empty.
    outIR = EnhancedKernelIR{};
    if (loadEnhancedIR(enhHash, outIR)) {
        VGRE_LOG_INFO("ClangKernelParser", "✓ EnhancedIR disk cache HIT for " + name);
        {
            std::lock_guard<std::recursive_mutex> lock(cacheMutex_);
            enhancedCache_[cacheKey] = outIR;
        }
        {
            std::lock_guard<std::recursive_mutex> lock(getProcessCacheMutex());
            getEnhancedIRCache()[cacheKey] = outIR;
        }
        return VGREResult::SUCCESS;
    }

    // ── Slow path: run full Clang analysis for the first time ────────────────
    // Get basic IR first (may itself hit disk cache, so is fast after first run)
    KernelIR basicIR;
    VGREResult r = parse(name, source, basicIR);
    if (r != VGREResult::SUCCESS) {
        return r;
    }

    // Copy basic IR fields into outIR
    outIR = EnhancedKernelIR{};
    outIR.name = basicIR.name;
    outIR.source = basicIR.source;
    outIR.argTypes = basicIR.argTypes;
    outIR.argTypeNames = basicIR.argTypeNames;
    outIR.argSizes        = basicIR.argSizes;
    outIR.usesSharedMem   = basicIR.usesSharedMem;
    outIR.usesSyncthreads = basicIR.usesSyncthreads;
    outIR.usesWarpShuffle = basicIR.usesWarpShuffle;
    outIR.estimatedInstructionCount = basicIR.estimatedInstructionCount;

    std::string jsonAst = runClangAstDump(sourceWithHeader);
    if (jsonAst.empty()) {
        return VGREResult::ERR_COMPILATION;
    }
    
    auto expectedAst = llvm::json::parse(jsonAst);
    if (!expectedAst) {
        return VGREResult::ERR_INVALID_KERNEL;
    }
    
    const auto* root = expectedAst->getAsObject();
    if (!root) return VGREResult::ERR_INVALID_KERNEL;
    
    // Find kernel function in AST
    const auto* inner = root->getArray("inner");
    if (!inner) return VGREResult::ERR_INVALID_KERNEL;
    
    std::function<const llvm::json::Object*(const llvm::json::Array*)> findKernel;
    findKernel = [&](const llvm::json::Array* innerArray) -> const llvm::json::Object* {
        if (!innerArray) return nullptr;
        for (const auto& node : *innerArray) {
            const auto* obj = node.getAsObject();
            if (!obj) continue;
            std::string kind = obj->getString("kind").value_or("").str();
            if (kind == "FunctionDecl") {
                std::string funcName = obj->getString("name").value_or("").str();
                if (kernelNameMatches(funcName, name)) {
                    return obj;
                }
            } else if (kind == "FunctionTemplateDecl") {
                // Primary template: name matches → return the nested FunctionDecl
                std::string tplName = obj->getString("name").value_or("").str();
                if (kernelNameMatches(tplName, name)) {
                    const auto* tplInner = obj->getArray("inner");
                    if (tplInner) {
                        for (const auto& tplChild : *tplInner) {
                            const auto* tplChildObj = tplChild.getAsObject();
                            if (tplChildObj &&
                                tplChildObj->getString("kind").value_or("") == "FunctionDecl") {
                                return tplChildObj;
                            }
                        }
                    }
                }
            } else if (kind == "FunctionTemplateSpecializationDecl") {
                std::string funcName = obj->getString("name").value_or("").str();
                if (kernelNameMatches(funcName, name)) {
                    return obj;
                }
            } else if (kind == "ClassTemplateDecl" ||
                       kind == "ClassTemplateSpecializationDecl" ||
                       kind == "CXXRecordDecl") {
                // Search for __global__ static member functions inside classes.
                const auto* nested = findKernel(obj->getArray("inner"));
                if (nested) return nested;
            } else if (kind == "LinkageSpecDecl" || kind == "NamespaceDecl") {
                const auto* nested = findKernel(obj->getArray("inner"));
                if (nested) return nested;
            }
        }
        return nullptr;
    };
    
    const auto* kernelObj = findKernel(inner);
    if (!kernelObj) {
        return VGREResult::ERR_INVALID_KERNEL;
    }
    
    // Perform enhanced analysis
    analyzeFLOPs(kernelObj, outIR.flopAnalysis);
    outIR.flopAnalysis.calculateTotal();
    
    analyzeInstructions(kernelObj, outIR.instructionProfile);
    outIR.instructionProfile.calculateTotal();
    
    analyzeMemoryAccess(kernelObj, outIR.memoryPatterns);
    
    findDeviceFunctions(kernelObj, outIR.deviceFunctions);
    
    outIR.hasRecursion = detectRecursion(kernelObj, name);
    
    outIR.hasTemplates = detectTemplates(kernelObj, outIR.templateSignature);
    
    // Calculate arithmetic intensity with actual memory access sizes
    outIR.estimatedMemoryAccesses = outIR.memoryPatterns.size();
    if (outIR.estimatedMemoryAccesses > 0) {
        // Calculate total bytes transferred based on actual access sizes
        uint64_t totalBytes = 0;
        for (const auto& pattern : outIR.memoryPatterns) {
            totalBytes += pattern.accessSize * pattern.estimatedAccesses;
        }
        
        // Fallback if no bytes calculated
        if (totalBytes == 0) {
            totalBytes = outIR.estimatedMemoryAccesses * 4; // Default to 4 bytes
        }
        
        outIR.arithmeticIntensity = static_cast<double>(outIR.flopAnalysis.totalFLOPs) / totalBytes;
    }
    
    // Cache the result in all layers: instance, process-static, and disk
    {
        std::lock_guard<std::recursive_mutex> lock(cacheMutex_);
        enhancedCache_[cacheKey] = outIR;
    }
    {
        std::lock_guard<std::recursive_mutex> lock(getProcessCacheMutex());
        getEnhancedIRCache()[cacheKey] = outIR;
    }
    saveEnhancedIR(enhHash, outIR);

    // Log detailed FLOP breakdown for transparency
    std::string flopBreakdown = "FLOP breakdown: ";
    if (outIR.flopAnalysis.addOps > 0) 
        flopBreakdown += "Add=" + std::to_string(outIR.flopAnalysis.addOps) + " ";
    if (outIR.flopAnalysis.mulOps > 0) 
        flopBreakdown += "Mul=" + std::to_string(outIR.flopAnalysis.mulOps) + " ";
    if (outIR.flopAnalysis.divOps > 0) 
        flopBreakdown += "Div=" + std::to_string(outIR.flopAnalysis.divOps) + " ";
    if (outIR.flopAnalysis.fmaOps > 0) 
        flopBreakdown += "FMA=" + std::to_string(outIR.flopAnalysis.fmaOps) + "(*2) ";
    if (outIR.flopAnalysis.sqrtOps > 0) 
        flopBreakdown += "Sqrt=" + std::to_string(outIR.flopAnalysis.sqrtOps) + "(*5) ";
    if (outIR.flopAnalysis.transcendentalOps > 0) 
        flopBreakdown += "Transcendental=" + std::to_string(outIR.flopAnalysis.transcendentalOps) + "(*10) ";
    
    VGRE_LOG_DEBUG("ClangKernelParser", flopBreakdown);
    
    VGRE_LOG_INFO("ClangKernelParser", 
                  "Enhanced analysis complete: " + name + 
                  " (FLOPs: " + std::to_string(outIR.flopAnalysis.totalFLOPs) + 
                  ", Memory: " + std::to_string(outIR.estimatedMemoryAccesses) + 
                  ", Instructions: " + std::to_string(outIR.instructionProfile.totalInstructions) +
                  ", AI: " + std::to_string(outIR.arithmeticIntensity) + ")");
    
    return VGREResult::SUCCESS;
}

} // namespace compiler
} // namespace vgre
