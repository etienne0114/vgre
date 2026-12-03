// Raw PTX modules (nvcc output, as found in fat binaries) must EXECUTE, not
// merely load. cuModuleLoadData + cuModuleGetFunction + cuLaunchKernel run the
// PTX on the PTX interpreter in every build. (Previously the LLVM build turned a
// PTX module into a parameter-only C++ wrapper whose launch "succeeded" and did
// nothing.) Also checks that a malformed entry name fails cleanly.
#undef NDEBUG
#include <cassert>
#include <cstdio>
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
    return 0;
}
