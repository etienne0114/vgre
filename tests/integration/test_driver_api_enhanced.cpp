#undef NDEBUG
#include <cassert>
#include <iostream>
#include <vector>
#include <cstring>

typedef void* CUmodule;
typedef void* CUfunction;
typedef void* CUdeviceptr;
typedef void* CUcontext;
typedef int CUdevice;
typedef int CUresult;

#define CUDA_SUCCESS 0

extern "C" {
CUresult cuInit(unsigned int flags);
CUresult cuDeviceGet(CUdevice *device, int ordinal);
CUresult cuCtxCreate(CUcontext *pctx, unsigned int flags, CUdevice dev);
CUresult cuModuleLoadData(CUmodule *module, const void *image);
CUresult cuModuleGetGlobal(CUdeviceptr *dptr, size_t *bytes, CUmodule hmod, const char *name);
CUresult cuModuleUnload(CUmodule hmod);
CUresult cuCtxDestroy(CUcontext ctx);

// Texture/Surface Ref APIs
typedef void* CUtexref;
typedef void* CUsurfref;
CUresult cuTexRefCreate(CUtexref *pTexRef);
CUresult cuModuleGetTexRef(CUtexref *pTexRef, CUmodule hmod, const char *name);
CUresult cuModuleGetSurfRef(CUsurfref *pSurfRef, CUmodule hmod, const char *name);
}

int main() {
    std::cout << "--- Enhanced Driver API Test ---\n";

    CUresult r = cuInit(0);
    assert(r == CUDA_SUCCESS);

    CUdevice dev;
    r = cuDeviceGet(&dev, 0);
    assert(r == CUDA_SUCCESS);

    CUcontext ctx;
    r = cuCtxCreate(&ctx, 0, dev);
    assert(r == CUDA_SUCCESS);

    // 1. Test ELF/cubin detection and global symbol parsing
    // We send a PTX string with .global markers.
    const char *ptxWithGlobals = 
        ".version 7.0\n"
        ".target sm_52\n"
        ".address_size 64\n"
        ".global .align 4 .b32 my_global_var[1];\n"
        ".global .align 8 .b64 my_large_array[10];\n"
        ".global .texref some_tex;\n"
        ".global .surfref some_surf;\n"
        ".visible .entry dummy_kernel() { ret; }\n";

    CUmodule mod;
    r = cuModuleLoadData(&mod, ptxWithGlobals);
    assert(r == CUDA_SUCCESS);
    std::cout << "[PASS] cuModuleLoadData with global variables\n";

    // 2. Test cuModuleGetGlobal
    CUdeviceptr dptr = nullptr;
    size_t size = 0;
    r = cuModuleGetGlobal(&dptr, &size, mod, "my_global_var");
    assert(r == CUDA_SUCCESS);
    assert(dptr != nullptr);
    assert(size == 4);
    std::cout << "[PASS] cuModuleGetGlobal for 'my_global_var' (size 4)\n";

    CUdeviceptr dptr2 = nullptr;
    size_t size2 = 0;
    r = cuModuleGetGlobal(&dptr2, &size2, mod, "my_large_array");
    assert(r == CUDA_SUCCESS);
    assert(dptr2 != nullptr);
    assert(size2 == 80);
    std::cout << "[PASS] cuModuleGetGlobal for 'my_large_array' (size 80)\n";

    // 3. Texture and surface references: a module has the ones it declares, always the same
    // (what they do is in test_texture_driver_api)
    CUtexref tex = nullptr, tex2 = nullptr, tex3 = nullptr;
    r = cuTexRefCreate(&tex);
    assert(r == CUDA_SUCCESS && tex != nullptr);
    r = cuModuleGetTexRef(&tex2, mod, "some_tex");
    assert(r == CUDA_SUCCESS && tex2 != nullptr);
    r = cuModuleGetTexRef(&tex3, mod, "some_tex");
    assert(r == CUDA_SUCCESS && tex3 == tex2);
    r = cuModuleGetTexRef(&tex3, mod, "another_tex");
    assert(r == 500);   // CUDA_ERROR_NOT_FOUND
    CUsurfref surf = nullptr;
    r = cuModuleGetSurfRef(&surf, mod, "some_surf");
    assert(r == CUDA_SUCCESS && surf != nullptr);
    r = cuModuleGetSurfRef(&surf, mod, "another_surf");
    assert(r == 500);
    std::cout << "[PASS] texture and surface references of a module\n";

    cuModuleUnload(mod);
    cuCtxDestroy(ctx);

    std::cout << "--- ALL ENHANCED DRIVER TESTS PASSED ---\n";
    return 0;
}
