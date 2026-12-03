// Device printf on the from-scratch tiers.
//
//  1. The shared formatter matches the C library for every conversion/flag/width/
//     precision/length combination CUDA supports (incl. `*` width/precision).
//  2. A kernel calling printf produces identical output on the compiled tier and
//     the PTX interpreter, with the C argument promotions (float→double, char/short
//     →int, unsigned, 64-bit, pointers) applied, and one complete line per call.
//  3. extern "C" { … } blocks and the variadic `int printf(const char*, ...);`
//     prototype parse; printf without a literal format is rejected with an error;
//     the machine-code tiers decline printf kernels so the ladder falls through.
//  4. Multi-word C type specifiers and <stdint.h> typedefs keep their width and
//     signedness on every tier, and the compiled tier's sub-word element loads/
//     stores are width-exact (no neighbouring-element clobber).
#undef NDEBUG
#include "vgre/common/device_printf.h"
#include "vgre/compiler/backend/backend_registry.h"
#include "vgre/compiler/backend/execution_backend.h"
#include "vgre/compiler/frontend/codegen.h"
#include "vgre/compiler/frontend/compiled_kernel.h"
#include "vgre/compiler/frontend/native_kernel.h"
#include "vgre/compiler/frontend/ssa_ir.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace fe = vgre::compiler::frontend;
namespace be = vgre::compiler::backend;
using vgre::common::PrintfArg;

static int g_fail = 0;
#define CHECK(c, msg) do { if (!(c)) { std::printf("FAIL: %s (%s:%d)\n", msg, __FILE__, __LINE__); ++g_fail; } } while (0)

template <typename... A>
static std::string cfmt(const char* f, A... a) {
    char buf[512];
    std::snprintf(buf, sizeof(buf), f, a...);
    return buf;
}

static std::string vfmt(const char* f, std::vector<PrintfArg> a) {
    std::string out;
    vgre::common::formatDevicePrintf(f, a.data(), a.size(), out);
    return out;
}

static void testFormatter() {
    CHECK(vfmt("%d|%5d|%-5d|%05d|%+d", {PrintfArg::i32(-42), PrintfArg::i32(7), PrintfArg::i32(7),
                                         PrintfArg::i32(-7), PrintfArg::i32(3)}) ==
          cfmt("%d|%5d|%-5d|%05d|%+d", -42, 7, 7, -7, 3), "signed ints");
    CHECK(vfmt("%u %x %X %o %#x", {PrintfArg::u32(4000000000u), PrintfArg::u32(255), PrintfArg::u32(255),
                                   PrintfArg::u32(8), PrintfArg::u32(255)}) ==
          cfmt("%u %x %X %o %#x", 4000000000u, 255u, 255u, 8u, 255u), "unsigned ints");
    CHECK(vfmt("%lld %llu %ld", {PrintfArg::i64(-9000000000LL), PrintfArg::u64(18000000000000000000ULL),
                                 PrintfArg::i64(123456789012LL)}) ==
          cfmt("%lld %llu %lld", -9000000000LL, 18000000000000000000ULL, 123456789012LL), "64-bit ints");
    CHECK(vfmt("%hhd %hd", {PrintfArg::i32(300), PrintfArg::i32(70000)}) ==
          cfmt("%hhd %hd", (signed char)300, (short)70000), "hh/h truncation");
    CHECK(vfmt("%f %.3f %10.2f %e %g %G", {PrintfArg::f64(3.14159), PrintfArg::f64(2.0 / 3.0),
                                            PrintfArg::f64(-1.5), PrintfArg::f64(12345.678),
                                            PrintfArg::f64(0.0001), PrintfArg::f64(1e20)}) ==
          cfmt("%f %.3f %10.2f %e %g %G", 3.14159, 2.0 / 3.0, -1.5, 12345.678, 0.0001, 1e20), "floats");
    CHECK(vfmt("%*d|%.*f", {PrintfArg::i32(6), PrintfArg::i32(42), PrintfArg::i32(2), PrintfArg::f64(1.23456)}) ==
          cfmt("%*d|%.*f", 6, 42, 2, 1.23456), "* width/precision");
    const char* hello = "hello";
    CHECK(vfmt("[%s] [%.3s] [%8s] [%c]", {PrintfArg::ptr((uint64_t)(uintptr_t)hello),
                                          PrintfArg::ptr((uint64_t)(uintptr_t)hello),
                                          PrintfArg::ptr((uint64_t)(uintptr_t)hello), PrintfArg::i32('Z')}) ==
          cfmt("[%s] [%.3s] [%8s] [%c]", hello, hello, hello, 'Z'), "strings/chars");
    CHECK(vfmt("%p", {PrintfArg::ptr(0x1234abcdULL)}) == "0x1234abcd", "pointer");
    CHECK(vfmt("100%% done", {}) == "100% done", "percent escape");
    std::string out;
    CHECK(vgre::common::formatDevicePrintf("%d %d", std::vector<PrintfArg>{PrintfArg::i32(1)}.data(), 1, out) == -1,
          "too few arguments reports -1");
}

static const char* kKernel = R"(
extern "C" {
    int printf(const char*, ...);
    __global__ void k(const float* x, int n) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < n) {
            unsigned int u = 4000000000u;
            long long big = 123456789012;
            char c = 'A' + i;
            short s = -3;
            printf("t%d x=%.2f u=%u big=%lld c=%c s=%d %s\n", i, x[i], u, big, c, s, "ok");
        }
    }
}
)";

static std::vector<std::string> g_lines;
static std::mutex g_mu;

static std::vector<std::string> sortedCapture() {
    std::lock_guard<std::mutex> lock(g_mu);
    std::vector<std::string> v = g_lines;
    std::sort(v.begin(), v.end());
    g_lines.clear();
    return v;
}

static void testKernelTiers() {
    vgre::common::setDevicePrintfSink([](const std::string& s) {
        std::lock_guard<std::mutex> lock(g_mu);
        g_lines.push_back(s);
    });
    const int N = 4;
    std::vector<float> x = {0.5f, 1.25f, -2.0f, 3.75f};
    const float* xp = x.data();
    int n = N;
    void* args[] = {&xp, &n};

    std::vector<std::string> expect;
    for (int i = 0; i < N; ++i)
        expect.push_back(cfmt("t%d x=%.2f u=%u big=%lld c=%c s=%d %s\n", i, (double)x[i], 4000000000u,
                              123456789012LL, 'A' + i, -3, "ok"));
    std::sort(expect.begin(), expect.end());

    std::string err;
    auto ck = fe::CompiledKernel::compileSource(kKernel, "k", err);
    CHECK(ck != nullptr, ("compiled tier accepts printf: " + err).c_str());
    if (ck) {
        fe::Extent g{1, 1, 1}, b{(uint32_t)N, 1, 1};
        CHECK(ck->launch(g, b, args, 2), "compiled launch");
        CHECK(sortedCapture() == expect, "compiled tier printf output");
    }

    auto cg = fe::compileToPtx(kKernel, "k");
    CHECK(cg.ok, ("codegen accepts printf: " + cg.error).c_str());
    auto interp = be::makeBackend("interpreter");
    auto ik = (cg.ok && interp) ? interp->preparePtx(cg.ptx, "k") : nullptr;
    CHECK(ik != nullptr, "interpreter prepares the printf kernel");
    if (ik) {
        be::LaunchConfig lc; lc.gridDim[0] = 1; lc.blockDim[0] = N;
        CHECK(interp->launch(*ik, lc, args, 2), "interpreter launch");
        CHECK(sortedCapture() == expect, "interpreter printf output");
    }
    vgre::common::setDevicePrintfSink({});

    // The machine-code tiers have no printf path: they must decline the kernel
    // (so the ladder falls through to a tier that prints), never drop the call.
    CHECK(fe::NativeKernel::compileSource(kKernel, "k", err) == nullptr, "native JIT declines printf");
    CHECK(fe::SsaProgram::compile(kKernel, "k", err) == nullptr, "SSA backend declines printf");

    // A non-literal format is a compile-time error, not silent misbehaviour.
    const char* bad = "__global__ void b(const char* f){ printf(f); }";
    CHECK(fe::CompiledKernel::compileSource(bad, "b", err) == nullptr, "non-literal format rejected (compiled)");
    CHECK(!fe::compileToPtx(bad, "b").ok, "non-literal format rejected (codegen)");
}

// Multi-word C type specifiers and <stdint.h> typedefs parse and keep their
// width/signedness on both from-scratch tiers.
static void testTypeSpellings() {
    const char* src = R"(
        __global__ void t(long long* out, const uint8_t* b, size_t n) {
            size_t i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i < n) {
                unsigned long long big = 1ULL << 40;
                long int li = -5;
                short int si = 7;
                int64_t s64 = (int64_t)(big >> 38);
                uint32_t u32 = 4000000000u;
                long double ld = 0.5;
                out[i] = s64 + li + si + (long long)b[i] + (long long)(u32 / 1000000000u) + (long long)(ld * 4.0);
            }
        }
    )";
    const int N = 3;
    std::vector<uint8_t> b = {200, 255, 1};
    std::vector<long long> oc(N, 0), oi(N, 0), os(N, 0);
    const uint8_t* bp = b.data();
    size_t n = N;
    std::string err;
    auto ck = fe::CompiledKernel::compileSource(src, "t", err);
    CHECK(ck != nullptr, ("compiled tier parses C type spellings: " + err).c_str());
    auto cg = fe::compileToPtx(src, "t");
    CHECK(cg.ok, ("codegen parses C type spellings: " + cg.error).c_str());
    if (!ck || !cg.ok) return;
    { long long* op = oc.data(); void* a[] = {&op, &bp, &n};
      fe::Extent g{1, 1, 1}, bl{(uint32_t)N, 1, 1}; ck->launch(g, bl, a, 3); }
    auto interp = be::makeBackend("interpreter");
    auto ik = interp ? interp->preparePtx(cg.ptx, "t") : nullptr;
    CHECK(ik != nullptr, "interpreter prepares the typedef kernel");
    if (ik) { long long* op = oi.data(); void* a[] = {&op, &bp, &n};
              be::LaunchConfig lc; lc.gridDim[0] = 1; lc.blockDim[0] = N; interp->launch(*ik, lc, a, 3); }
    auto sp = fe::SsaProgram::compile(src, "t", err);
    if (sp) { long long* op = os.data(); void* a[] = {&op, &bp, &n};
              fe::Extent g{1, 1, 1}, bl{(uint32_t)N, 1, 1}; sp->launch(g, bl, a, 3, 0); }
    for (int i = 0; i < N; ++i) {
        const long long want = 4 - 5 + 7 + (long long)b[i] + 4 + 2;
        CHECK(oc[i] == want, "compiled tier typedef arithmetic");
        CHECK(oi[i] == want, "interpreter typedef arithmetic");
        if (sp) CHECK(os[i] == want, "SSA tier typedef arithmetic");
    }
}

// Sub-word element stores write exactly their width (a 4-byte store into a
// uint8_t buffer used to clobber the three following elements).
static void testSubwordStores() {
    const char* src = R"(
        __global__ void w(unsigned char* o, short* h, int n) {
            int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i < n) { o[i] = (unsigned char)(i * 3 + 250); h[i] = (short)(-i - 1); }
        }
    )";
    const int N = 5;
    std::string err;
    auto ck = fe::CompiledKernel::compileSource(src, "w", err);
    CHECK(ck != nullptr, ("compiled tier sub-word kernel: " + err).c_str());
    if (!ck) return;
    std::vector<unsigned char> o(8, 0xEE);
    std::vector<short> h(8, 0x5555);
    unsigned char* op = o.data(); short* hp = h.data(); int n = N;
    void* a[] = {&op, &hp, &n};
    fe::Extent g{1, 1, 1}, bl{(uint32_t)N, 1, 1};
    ck->launch(g, bl, a, 3);
    for (int i = 0; i < N; ++i) {
        CHECK(o[i] == (unsigned char)(i * 3 + 250), "uint8 store value");
        CHECK(h[i] == (short)(-i - 1), "int16 store value");
    }
    for (int i = N; i < 8; ++i) {
        CHECK(o[i] == 0xEE, "uint8 store left the next element intact");
        CHECK(h[i] == 0x5555, "int16 store left the next element intact");
    }
}

// nvcc's printf lowering: format string in module `.global` data, arguments
// packed into a `.local` depot passed by generic address, and the ABI call
// sequence `call.uni (retval0), vprintf, (param0, param1);` spread over lines.
static const char* kNvccPrintfPtx = R"(
.version 7.8
.target sm_52
.address_size 64

.extern .func  (.param .b32 func_retval0) vprintf
(
	.param .b64 vprintf_param_0,
	.param .b64 vprintf_param_1
)
;
.global .align 1 .b8 $str[25] = {116, 104, 114, 101, 97, 100, 32, 37, 100, 32, 118, 97, 108, 117, 101, 32, 37, 46, 50, 102, 32, 37, 115, 10, 0};
.global .align 1 .b8 $str$1[3] = {111, 107, 0};

.visible .entry pk(
	.param .u64 pk_param_0
)
{
	.local .align 8 .b8 	__local_depot0[24];
	.reg .b64 	%SP;
	.reg .b64 	%SPL;
	.reg .b32 	%r<3>;
	.reg .f32 	%f<2>;
	.reg .f64 	%fd<2>;
	.reg .b64 	%rd<12>;

	mov.u64 	%SPL, __local_depot0;
	cvta.local.u64 	%SP, %SPL;
	ld.param.u64 	%rd1, [pk_param_0];
	cvta.to.global.u64 	%rd2, %rd1;
	mov.u32 	%r1, %tid.x;
	mul.wide.s32 	%rd3, %r1, 4;
	add.s64 	%rd4, %rd2, %rd3;
	ld.global.f32 	%f1, [%rd4];
	cvt.f64.f32 	%fd1, %f1;
	add.u64 	%rd5, %SP, 0;
	add.u64 	%rd6, %SPL, 0;
	st.local.u32 	[%rd6], %r1;
	st.local.f64 	[%rd6+8], %fd1;
	mov.u64 	%rd9, $str$1;
	cvta.global.u64 	%rd10, %rd9;
	st.local.u64 	[%rd6+16], %rd10;
	mov.u64 	%rd7, $str;
	cvta.global.u64 	%rd8, %rd7;
	{ // callseq 0, 0
	.reg .b32 temp_param_reg;
	.param .b64 param0;
	st.param.b64 	[param0+0], %rd8;
	.param .b64 param1;
	st.param.b64 	[param1+0], %rd5;
	.param .b32 retval0;
	call.uni (retval0),
	vprintf,
	(
	param0,
	param1
	);
	ld.param.b32 	%r2, [retval0+0];
	} // callseq 0
	ret;

}
)";

static void testNvccVprintf() {
    vgre::common::setDevicePrintfSink([](const std::string& s) {
        std::lock_guard<std::mutex> lock(g_mu);
        g_lines.push_back(s);
    });
    auto interp = be::makeBackend("interpreter");
    auto k = interp ? interp->preparePtx(kNvccPrintfPtx, "pk") : nullptr;
    CHECK(k != nullptr, "interpreter prepares nvcc printf PTX");
    if (k) {
        std::vector<float> x = {1.5f, -2.25f, 3.0f};
        float* xp = x.data();
        void* args[] = {&xp};
        be::LaunchConfig lc; lc.gridDim[0] = 1; lc.blockDim[0] = 3;
        CHECK(interp->launch(*k, lc, args, 1), "nvcc printf PTX launches");
        std::vector<std::string> expect = {"thread 0 value 1.50 ok\n", "thread 1 value -2.25 ok\n",
                                           "thread 2 value 3.00 ok\n"};
        CHECK(sortedCapture() == expect, "vprintf output from nvcc-style PTX");
    }
    vgre::common::setDevicePrintfSink({});
}

int main() {
    testNvccVprintf();
    testSubwordStores();
    testTypeSpellings();
    testFormatter();
    testKernelTiers();
    if (g_fail == 0) std::printf("PASS: device printf (formatter + compiled + interpreter tiers)\n");
    return g_fail == 0 ? 0 : 1;
}
