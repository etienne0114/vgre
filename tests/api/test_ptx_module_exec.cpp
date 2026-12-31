// Raw PTX modules (nvcc output, as found in fat binaries) must EXECUTE, not
// merely load. cuModuleLoadData + cuModuleGetFunction + cuLaunchKernel run the
// PTX on the PTX interpreter in every build. (Previously the LLVM build turned a
// PTX module into a parameter-only C++ wrapper whose launch "succeeded" and did
// nothing.) Also checks that a malformed entry name fails cleanly.
#undef NDEBUG
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

extern "C" {
typedef int CUresult;
typedef void* CUmodule;
typedef void* CUfunction;
typedef void* CUstream;
CUresult cuInit(unsigned);
CUresult cuModuleLoadData(CUmodule*, const void*);
CUresult cuModuleGetFunction(CUfunction*, CUmodule, const char*);
CUresult cuLaunchKernel(CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
                        unsigned, CUstream, void**, void**);
CUresult cuCtxSynchronize();
CUresult cuModuleUnload(CUmodule);
CUresult cuModuleGetGlobal_v2(void**, size_t*, CUmodule, const char*);
CUresult cuFuncGetAttribute(int*, int, CUfunction);
CUresult cuStreamSynchronize(CUstream);
}

// nvcc -ptx output for:
//   __global__ void vadd(const float* a, const float* b, float* c, int n) {
//       int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) c[i] = a[i] + b[i]; }
static const char* kVaddPtx = R"(
.version 7.8
.target sm_52
.address_size 64

.visible .entry vadd(
	.param .u64 vadd_param_0,
	.param .u64 vadd_param_1,
	.param .u64 vadd_param_2,
	.param .u32 vadd_param_3
)
{
	.reg .pred 	%p<2>;
	.reg .b32 	%r<6>;
	.reg .f32 	%f<4>;
	.reg .b64 	%rd<11>;

	ld.param.u64 	%rd1, [vadd_param_0];
	ld.param.u64 	%rd2, [vadd_param_1];
	ld.param.u64 	%rd3, [vadd_param_2];
	ld.param.u32 	%r2, [vadd_param_3];
	mov.u32 	%r3, %ctaid.x;
	mov.u32 	%r4, %ntid.x;
	mov.u32 	%r5, %tid.x;
	mad.lo.s32 	%r1, %r3, %r4, %r5;
	setp.ge.s32 	%p1, %r1, %r2;
	@%p1 bra 	$L__BB0_2;

	cvta.to.global.u64 	%rd4, %rd1;
	mul.wide.s32 	%rd5, %r1, 4;
	add.s64 	%rd6, %rd4, %rd5;
	cvta.to.global.u64 	%rd7, %rd2;
	add.s64 	%rd8, %rd7, %rd5;
	ld.global.f32 	%f1, [%rd8];
	ld.global.f32 	%f2, [%rd6];
	add.f32 	%f3, %f2, %f1;
	cvta.to.global.u64 	%rd9, %rd3;
	add.s64 	%rd10, %rd9, %rd5;
	st.global.f32 	[%rd10], %f3;

$L__BB0_2:
	ret;

}
)";

static int failures = 0;
static void check(const char* what, bool ok) {
    std::printf("%s: %s\n", ok ? "PASS" : "FAIL", what);
    failures += !ok;
}

// What clang and nvcc emit around the arithmetic; each kernel writes 32-bit words to `out`.
static const char* kFeatures = R"(
.version 7.8
.target sm_70
.address_size 64

.global .align 4 .u32 numbers[4] = {10, 20, 30, 40};
.global .align 1 .b8 text[3] = {104, 105, 0};
.global .align 8 .u64 pointers[2] = {generic(text), generic(numbers)+8};
.const .align 4 .f32 half = 0f3F000000;
.global .align 4 .u32 counter;

.func (.param .b32 r) twice(.param .b32 a) {
	.reg .b32 %r<3>;
	ld.param.u32 %r1, [a];
	shl.b32 %r2, %r1, 1;
	st.param.b32 [r+0], %r2;
	ret;
}
.func (.param .b32 r) thrice(.param .b32 a) {
	.reg .b32 %r<3>;
	ld.param.u32 %r1, [a];
	mul.lo.s32 %r2, %r1, 3;
	st.param.b32 [r+0], %r2;
	ret;
}
.func (.param .b32 r) fact(.param .b32 a) {
	.reg .pred %p<2>;
	.reg .b32 %r<6>;
	ld.param.u32 %r1, [a];
	mov.u32 %r4, 1;
	setp.lt.s32 %p1, %r1, 2;
	@%p1 bra $done;
	add.s32 %r2, %r1, -1;
	{ .param .b32 p0; .param .b32 r0;
	st.param.b32 [p0+0], %r2;
	call.uni (r0), fact, (p0);
	ld.param.b32 %r3, [r0+0]; }
	mul.lo.s32 %r4, %r3, %r1;
$done:
	st.param.b32 [r+0], %r4;
	ret;
}

.visible .entry variables(.param .u64 out) {
	.reg .b32 %r<9>;
	.reg .f32 %f<2>;
	.reg .b64 %rd<9>;
	ld.param.u64 %rd1, [out];
	ld.global.u64 %rd2, [pointers];
	ld.u8 %r1, [%rd2+1];
	st.global.u32 [%rd1], %r1;
	ld.global.u64 %rd3, [pointers+8];
	ld.u32 %r2, [%rd3];
	st.global.u32 [%rd1+4], %r2;
	ld.const.f32 %f1, [half];
	st.global.f32 [%rd1+8], %f1;
	atom.global.add.u32 %r3, [counter], 5;
	ret;
}

.visible .entry registers(.param .u64 out) {
	.reg .pred %p<3>;
	.reg .b16 %rs<5>;
	.reg .b32 %r<9>;
	.reg .b64 %rd<9>;
	ld.param.u64 %rd1, [out];
	mov.u32 %r1, 7;
	setp.eq.s32 %p1, %r1, 7;
	{ .reg .pred %p1; .reg .b32 %r1;
	mov.u32 %r1, 9;
	setp.eq.s32 %p1, %r1, 7; }
	selp.b32 %r2, 1, 0, %p1;
	st.global.u32 [%rd1], %r1;
	st.global.u32 [%rd1+4], %r2;
	mov.u32 %r3, -5;
	st.global.u32 [%rd1+8], %r3;
	ld.global.s32 %rd2, [%rd1+8];
	shr.s64 %rd3, %rd2, 32;
	st.global.u32 [%rd1+12], %rd3;
	mov.b64 %rd4, {%r1, %r3};
	st.global.b64 [%rd1+16], %rd4;
	mov.b64 {%r4, %r5}, %rd4;
	st.global.u32 [%rd1+24], %r5;
	mov.u32 %r6, 0x01ff7f80;
	vabsdiff4.u32.u32.u32.add %r7, %r6, 0, %r1;
	st.global.u32 [%rd1+28], %r7;
	vadd4.s32.s32.s32.sat %r8, %r6, %r6, 0;
	st.global.u32 [%rd1+32], %r8;
	ret;
}

.visible .entry calls(.param .u64 out) {
	.reg .b32 %r<9>;
	.reg .b64 %rd<9>;
	.local .align 8 .b8 depot[16];
	ld.param.u64 %rd1, [out];
	mov.u32 %r1, %tid.x;
	mul.wide.u32 %rd2, %r1, 4;
	add.s64 %rd1, %rd1, %rd2;
	mov.u64 %rd3, depot;
	mov.u64 %rd4, twice;
	st.local.u64 [%rd3], %rd4;
	mov.u64 %rd5, thrice;
	st.local.u64 [%rd3+8], %rd5;
	and.b32 %r2, %r1, 1;
	mul.wide.u32 %rd6, %r2, 8;
	add.s64 %rd6, %rd3, %rd6;
	ld.local.u64 %rd7, [%rd6];
	{ .param .b32 p0; .param .b32 r0;
	st.param.b32 [p0+0], %r1;
	call.uni (r0), fact, (p0);
	ld.param.b32 %r3, [r0+0]; }
	{ .param .b32 p0; .param .b32 r0;
	st.param.b32 [p0+0], %r3;
proto: .callprototype (.param .b32 _) _ (.param .b32 _);
	call (r0), %rd7, (p0), proto;
	ld.param.b32 %r4, [r0+0]; }
	cvt.u32.u32 %r5, %r1;
	and.b32 %r5, %r5, 3;
table: .branchtargets $a, $b, $c, $d;
	brx.idx %r5, table;
$a:	add.s32 %r4, %r4, 1000;
	bra.uni $end;
$b:	add.s32 %r4, %r4, 2000;
	bra.uni $end;
$c:	add.s32 %r4, %r4, 3000;
	bra.uni $end;
$d:	add.s32 %r4, %r4, 4000;
$end:
	st.global.u32 [%rd1], %r4;
	ret;
}

.visible .entry nowhere() {
	.reg .b64 %rd<2>;
	mov.u64 %rd1, 16;
	st.global.u32 [%rd1], 1;
	ret;
}

.visible .entry mixed(.param .u64 out, .param .u8 small, .param .f64 real, .param .align 4 .b8 pair[8])
.maxntid 32, 1, 1
{
	.reg .b32 %r<5>;
	.reg .f64 %fd<2>;
	.reg .b64 %rd<3>;
	.shared .align 4 .b8 area[128];
	ld.param.u64 %rd1, [out];
	ld.param.u8 %r1, [small];
	ld.param.f64 %fd1, [real];
	cvt.rzi.s32.f64 %r2, %fd1;
	ld.param.u32 %r3, [pair+4];
	add.s32 %r4, %r1, %r2;
	add.s32 %r4, %r4, %r3;
	st.global.u32 [%rd1], %r4;
	ret;
}
)";

// Two 16-bit floats in a register: the first source of cvt is the upper one, the first predicate
// of setp is of the lower one.
static const char* kHalves = R"(
.version 7.8
.target sm_90
.address_size 64
.visible .entry halves(.param .u64 out)
{
	.reg .pred %p<3>;
	.reg .b32 %r<16>;
	.reg .f32 %f<5>;
	.reg .b64 %rd<2>;
	ld.param.u64 %rd1, [out];
	mov.f32 %f1, 0f3FC00000;
	mov.f32 %f2, 0fC0000000;
	mov.f32 %f3, 0f40000000;
	mov.f32 %f4, 0f40400000;
	cvt.rn.bf16x2.f32 %r1, %f1, %f2;
	cvt.rn.bf16x2.f32 %r2, %f3, %f4;
	mov.b32 %r3, 1065369472;
	st.global.b32 [%rd1], %r1;
	add.rn.bf16x2 %r4, %r1, %r2;
	st.global.b32 [%rd1+4], %r4;
	mul.rn.bf16x2 %r5, %r1, %r2;
	st.global.b32 [%rd1+8], %r5;
	fma.rn.bf16x2 %r6, %r1, %r2, %r1;
	st.global.b32 [%rd1+12], %r6;
	setp.gt.bf16x2 %p1|%p2, %r1, %r3;
	selp.b32 %r7, 1, 0, %p1;
	selp.b32 %r8, 2, 0, %p2;
	or.b32 %r9, %r7, %r8;
	st.global.b32 [%rd1+16], %r9;
	cvt.rn.relu.f16x2.f32 %r10, %f1, %f2;
	st.global.b32 [%rd1+20], %r10;
	cvt.rn.f16x2.f32 %r11, %f1, %f2;
	add.rn.f16x2 %r12, %r11, %r11;
	st.global.b32 [%rd1+24], %r12;
	min.bf16x2 %r13, %r1, %r3;
	st.global.b32 [%rd1+28], %r13;
	neg.bf16x2 %r14, %r1;
	st.global.b32 [%rd1+32], %r14;
	ret;
}
)";

static CUresult launch(CUmodule mod, const char* name, int threads, void** params, void** extra = nullptr, CUstream stream = nullptr) {
    CUfunction fn = nullptr;
    const CUresult r = cuModuleGetFunction(&fn, mod, name);
    if (r) return r;
    const CUresult l = cuLaunchKernel(fn, 1, 1, 1, unsigned(threads), 1, 1, 0, stream, params, extra);
    return l ? l : stream ? cuStreamSynchronize(stream) : cuCtxSynchronize();
}

static void features() {
    CUmodule mod = nullptr;
    check("the feature module loads", cuModuleLoadData(&mod, kFeatures) == 0);
    if (!mod) return;
    uint32_t out[16];
    uint32_t* p = out;
    void* args[] = {&p};
    const auto clear = [&] { std::memset(out, 0xee, sizeof out); };

    clear();
    float half;
    bool ok = launch(mod, "variables", 1, args) == 0;
    std::memcpy(&half, &out[2], 4);
    check("module variables: tables of addresses, constants", ok && out[0] == 'i' && out[1] == 30 && half == 0.5f);
    void* address = nullptr;
    size_t size = 0;
    ok = cuModuleGetGlobal_v2(&address, &size, mod, "counter") == 0 && size == 4;
    ok = ok && launch(mod, "variables", 1, args) == 0 && *static_cast<uint32_t*>(address) == 10;
    check("a kernel and the host see the same variable", ok);
    check("the size alone, and an unknown name", cuModuleGetGlobal_v2(nullptr, &size, mod, "numbers") == 0 && size == 16 &&
                                                     cuModuleGetGlobal_v2(&address, &size, mod, "nothing") == 500);

    clear();
    ok = launch(mod, "registers", 1, args) == 0;
    check("a nested block's registers are its own", ok && out[0] == 7 && out[1] == 1);
    check("a signed 32-bit load fills a 64-bit register", ok && out[3] == 0xffffffffu);
    check("mov packs and unpacks a register pair", ok && out[4] == 7 && out[5] == uint32_t(-5) && out[6] == uint32_t(-5));
    check("vabsdiff4 accumulates its lanes", ok && out[7] == 0x80 + 0x7f + 0xff + 1 + 7);
    check("vadd4 saturates each lane", ok && out[8] == 0x02fe7f80u);

    clear();
    ok = launch(mod, "calls", 8, args) == 0;
    uint32_t fact = 1;
    for (uint32_t i = 0; i < 8; ++i) {
        if (i > 1) fact *= i;
        ok = ok && out[i] == fact * (i & 1 ? 3 : 2) + 1000 * ((i & 3) + 1);
    }
    check("recursion, calls through a pointer, brx.idx", ok);

    // The same parameters one by one and in a buffer laid out like the .param space.
    uint8_t small = 200;
    double real = 1000.75;
    int pair[2] = {1, 50000};
    void* each[] = {&p, &small, &real, pair};
    clear();
    check("scalar and struct parameters", launch(mod, "mixed", 1, each) == 0 && out[0] == 51200);
    struct { uint32_t* out; uint8_t small; double real; int pair[2]; } packed = {out, 200, 1000.75, {1, 50000}};
    size_t bytes = sizeof packed;
    void* extra[] = {reinterpret_cast<void*>(1), &packed, reinterpret_cast<void*>(2), &bytes, nullptr};
    clear();
    check("the same parameters in one buffer", launch(mod, "mixed", 1, nullptr, extra) == 0 && out[0] == 51200);
    check("both forms at once are refused", launch(mod, "mixed", 1, each, extra) == 1);
    bytes = 16;
    check("a buffer that is too small is refused", launch(mod, "mixed", 1, nullptr, extra) == 1);

    CUfunction fn = nullptr;
    int most = 0, shared = 0;
    cuModuleGetFunction(&fn, mod, "mixed");
    check("function attributes are the kernel's",
          cuFuncGetAttribute(&most, 0, fn) == 0 && most == 32 && cuFuncGetAttribute(&shared, 1, fn) == 0 && shared == 128);

    clear();
    ok = launch(mod, "variables", 1, args, nullptr, reinterpret_cast<CUstream>(1)) == 0 && out[1] == 30;
    clear();
    ok = ok && launch(mod, "variables", 1, args, nullptr, reinterpret_cast<CUstream>(2)) == 0 && out[1] == 30;
    check("the reserved streams (legacy, per-thread)", ok);
    clear();
    ok = launch(mod, "nowhere", 1, nullptr) != 0;
    check("a store to no memory is an error, and the next launch runs", ok && launch(mod, "variables", 1, args) == 0 && out[1] == 30);
    cuModuleUnload(mod);

    // Two modules may define the same kernel.
    std::string one = kFeatures, two = one;
    two.replace(two.find("{10, 20, 30, 40}"), 16, "{10, 20, 31, 40}");
    CUmodule a = nullptr, b = nullptr;
    ok = cuModuleLoadData(&a, one.c_str()) == 0 && cuModuleLoadData(&b, two.c_str()) == 0;
    ok = ok && launch(a, "variables", 1, args) == 0 && out[1] == 30 && launch(b, "variables", 1, args) == 0 && out[1] == 31 &&
         launch(a, "variables", 1, args) == 0 && out[1] == 30;
    check("kernels of one name in two modules stay apart", ok);
    if (a) cuModuleUnload(a);
    if (b) cuModuleUnload(b);
}

static void packedHalves() {
    CUmodule mod = nullptr;
    check("the packed-half module loads", cuModuleLoadData(&mod, kHalves) == 0);
    if (!mod) return;
    uint32_t out[9] = {};
    uint32_t* p = out;
    void* args[] = {&p};
    const bool ran = launch(mod, "halves", 1, args) == 0;
    check("cvt packs two floats", ran && out[0] == 0x3fc0c000u);
    check("add, mul and fma of bf16x2", ran && out[1] == 0x40603f80u && out[2] == 0x4040c0c0u && out[3] == 0x4090c100u);
    check("setp compares each half", ran && out[4] == 2);
    check("cvt.relu and add of f16x2", ran && out[5] == 0x3e000000u && out[6] == 0x4200c400u);
    check("min and neg of bf16x2", ran && out[7] == 0x3f80c000u && out[8] == 0xbfc04000u);
    cuModuleUnload(mod);

    // A type the interpreter does not have must not run as another one.
    const char* const types[][2] = {{"cvt.rn.bf16x2.f32 %r1", "cvt.rn.satfinite.e4m3x2.f32 %r1"}, {"mov.b32 %r3", "mov.b128 %r3"}};
    for (const auto& t : types) {
        std::string unknown = kHalves;
        unknown.replace(unknown.find(t[0]), std::strlen(t[0]), t[1]);
        mod = nullptr;
        const bool loaded = cuModuleLoadData(&mod, unknown.c_str()) == 0;
        check(t[1], !loaded || launch(mod, "halves", 1, args) != 0);
        if (loaded) cuModuleUnload(mod);
    }
}

int main() {
    assert(cuInit(0) == 0);
    CUmodule mod = nullptr;
    CUfunction fn = nullptr;
    assert(cuModuleLoadData(&mod, kVaddPtx) == 0);
    assert(cuModuleGetFunction(&fn, mod, "vadd") == 0);

    const int n = 1000;
    std::vector<float> a(n), b(n), c(n, -1.0f);
    for (int i = 0; i < n; ++i) { a[i] = 0.5f * i; b[i] = 2.0f - i; }
    float *pa = a.data(), *pb = b.data(), *pc = c.data();
    int nn = n;
    void* args[] = {&pa, &pb, &pc, &nn};
    assert(cuLaunchKernel(fn, (n + 127) / 128, 1, 1, 128, 1, 1, 0, nullptr, args, nullptr) == 0);
    assert(cuCtxSynchronize() == 0);
    int bad = 0;
    for (int i = 0; i < n; ++i) if (c[i] != a[i] + b[i]) ++bad;
    std::printf("vadd mismatches: %d\n", bad);
    assert(bad == 0);

    CUfunction missing = nullptr;
    assert(cuModuleGetFunction(&missing, mod, "no_such_kernel") != 0);
    std::printf("PASS: raw PTX module executes on the PTX interpreter\n");
    features();
    packedHalves();
    return failures ? 1 : 0;
}
