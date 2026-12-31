// The driver API's arrays, texture and surface objects, texture and surface references of a
// module, and array copies, through the structs and numbers cuda.h gives them.
#undef NDEBUG
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

extern "C" {
typedef int CUresult;
typedef void *CUdeviceptr, *CUmodule, *CUtexref, *CUsurfref, *CUcontext;
typedef uint64_t CUfunction, CUstream;
typedef uint64_t CUarray, CUmipmappedArray, CUtexObject, CUsurfObject;
enum { SUCCESS = 0, INVALID_VALUE = 1, INVALID_HANDLE = 400, NOT_FOUND = 500, NOT_SUPPORTED = 801 };
enum { UINT8 = 1, SINT32 = 0x0a, HALF = 0x10, FLOAT = 0x20, UNORM8X4 = 0xc2, SNORM16X2 = 0xca, BC1 = 0x91, NV12 = 0xb0 };

struct ArrayDesc { size_t width, height; int format; unsigned channels; };
struct Array3DDesc { size_t width, height, depth; int format; unsigned channels, flags; };
struct ResourceDesc {
    int type;
    union {
        struct { CUarray array; } array;
        struct { CUmipmappedArray array; } mipmap;
        struct { CUdeviceptr p; int format; unsigned channels; size_t bytes; } linear;
        struct { CUdeviceptr p; int format; unsigned channels; size_t width, height, pitch; } pitch2D;
        int reserved[32];
    } res;
    unsigned flags;
};
struct TextureDesc {
    int address[3], filter;
    unsigned flags, maxAnisotropy;
    int mipFilter;
    float mipBias, mipMin, mipMax, border[4];
    int reserved[12];
};
struct Memcpy2D {
    size_t srcX, srcY; int srcType; const void *srcHost; CUdeviceptr srcDevice; CUarray srcArray; size_t srcPitch;
    size_t dstX, dstY; int dstType; void *dstHost; CUdeviceptr dstDevice; CUarray dstArray; size_t dstPitch;
    size_t width, height;
};
struct Memcpy3D {
    size_t srcX, srcY, srcZ, srcLOD; int srcType; const void *srcHost; CUdeviceptr srcDevice; CUarray srcArray; void *r0; size_t srcPitch, srcHeight;
    size_t dstX, dstY, dstZ, dstLOD; int dstType; void *dstHost; CUdeviceptr dstDevice; CUarray dstArray; void *r1; size_t dstPitch, dstHeight;
    size_t width, height, depth;
};
struct MemReq { size_t size, alignment; unsigned reserved[4]; };

CUresult cuInit(unsigned);
CUresult cuMemAlloc(CUdeviceptr *, size_t);
CUresult cuMemFree(CUdeviceptr);
CUresult cuMemcpyHtoD(CUdeviceptr, const void *, size_t);
CUresult cuMemcpyDtoH(void *, CUdeviceptr, size_t);
CUresult cuStreamCreate(CUstream *, unsigned);
CUresult cuStreamSynchronize(CUstream);
CUresult cuStreamAddCallback(CUstream, void (*)(CUstream, CUresult, void *), void *, unsigned);
CUresult cuArrayCreate_v2(CUarray *, const ArrayDesc *);
CUresult cuArrayGetDescriptor_v2(ArrayDesc *, CUarray);
CUresult cuArray3DCreate_v2(CUarray *, const Array3DDesc *);
CUresult cuArray3DGetDescriptor_v2(Array3DDesc *, CUarray);
CUresult cuArrayDestroy(CUarray);
CUresult cuArrayGetMemoryRequirements(MemReq *, CUarray, int);
CUresult cuMipmappedArrayCreate(CUmipmappedArray *, const Array3DDesc *, unsigned);
CUresult cuMipmappedArrayGetLevel(CUarray *, CUmipmappedArray, unsigned);
CUresult cuMipmappedArrayDestroy(CUmipmappedArray);
CUresult cuMemcpy2D_v2(const Memcpy2D *);
CUresult cuMemcpy2DAsync_v2(const Memcpy2D *, CUstream);
CUresult cuMemcpy3D_v2(const Memcpy3D *);
CUresult cuMemHostAlloc(void **, size_t, unsigned int);
CUresult cuMemFreeHost(void *);
CUresult cuMemcpy3DAsync_v2(const Memcpy3D *, CUstream);
CUresult cuMemcpyHtoA_v2(CUarray, size_t, const void *, size_t);
CUresult cuMemcpyAtoH_v2(void *, CUarray, size_t, size_t);
CUresult cuMemcpyDtoA_v2(CUarray, size_t, CUdeviceptr, size_t);
CUresult cuMemcpyAtoD_v2(CUdeviceptr, CUarray, size_t, size_t);
CUresult cuMemcpyAtoA_v2(CUarray, size_t, CUarray, size_t, size_t);
CUresult cuTexObjectCreate(CUtexObject *, const ResourceDesc *, const TextureDesc *, const void *);
CUresult cuTexObjectDestroy(CUtexObject);
CUresult cuTexObjectGetResourceDesc(ResourceDesc *, CUtexObject);
CUresult cuTexObjectGetTextureDesc(TextureDesc *, CUtexObject);
CUresult cuSurfObjectCreate(CUsurfObject *, const ResourceDesc *);
CUresult cuSurfObjectDestroy(CUsurfObject);
CUresult cuModuleLoadData(CUmodule *, const void *);
CUresult cuModuleGetFunction(CUfunction *, CUmodule, const char *);
CUresult cuModuleUnload(CUmodule);
CUresult cuLaunchKernel(CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, CUstream, void **, void **);
CUresult cuCtxSynchronize();
CUresult cuModuleGetTexRef(CUtexref *, CUmodule, const char *);
CUresult cuModuleGetSurfRef(CUsurfref *, CUmodule, const char *);
CUresult cuTexRefSetArray(CUtexref, CUarray, unsigned);
CUresult cuTexRefSetAddress_v2(size_t *, CUtexref, CUdeviceptr, size_t);
CUresult cuTexRefSetAddress2D_v3(CUtexref, const ArrayDesc *, CUdeviceptr, size_t);
CUresult cuTexRefSetFormat(CUtexref, int, int);
CUresult cuTexRefSetAddressMode(CUtexref, int, int);
CUresult cuTexRefSetFilterMode(CUtexref, int);
CUresult cuTexRefSetFlags(CUtexref, unsigned);
CUresult cuTexRefSetBorderColor(CUtexref, float *);
CUresult cuTexRefGetArray(CUarray *, CUtexref);
CUresult cuTexRefGetAddress_v2(CUdeviceptr *, CUtexref);
CUresult cuTexRefGetFormat(int *, int *, CUtexref);
CUresult cuTexRefGetAddressMode(int *, CUtexref, int);
CUresult cuSurfRefSetArray(CUsurfref, CUarray, unsigned);
CUresult cuSurfRefGetArray(CUarray *, CUsurfref);
}

static const char *kPtx = R"(
.version 6.0
.target sm_60
.address_size 64
.global .texref image;
.global .surfref target;
// out[i] = the red channel of `tex` at (x[i], y[i])
.visible .entry object(.param .u64 tex, .param .u64 out, .param .u64 xy) {
  .reg .f32 %f<8>; .reg .b32 %r<4>; .reg .b64 %rd<12>;
  ld.param.u64 %rd1, [tex]; ld.param.u64 %rd2, [out]; ld.param.u64 %rd3, [xy];
  mov.u32 %r1, %tid.x; mul.wide.u32 %rd4, %r1, 4; mul.wide.u32 %rd5, %r1, 8;
  add.u64 %rd2, %rd2, %rd4; add.u64 %rd3, %rd3, %rd5;
  ld.global.f32 %f1, [%rd3]; ld.global.f32 %f2, [%rd3+4];
  tex.2d.v4.f32.f32 {%f3, %f4, %f5, %f6}, [%rd1, {%f1, %f2}];
  st.global.f32 [%rd2], %f3; ret;
}
.visible .entry reference(.param .u64 out, .param .u64 xy) {
  .reg .f32 %f<8>; .reg .b32 %r<4>; .reg .b64 %rd<12>;
  ld.param.u64 %rd2, [out]; ld.param.u64 %rd3, [xy];
  mov.u32 %r1, %tid.x; mul.wide.u32 %rd4, %r1, 4; mul.wide.u32 %rd5, %r1, 8;
  add.u64 %rd2, %rd2, %rd4; add.u64 %rd3, %rd3, %rd5;
  ld.global.f32 %f1, [%rd3]; ld.global.f32 %f2, [%rd3+4];
  tex.2d.v4.f32.f32 {%f3, %f4, %f5, %f6}, [image, {%f1, %f2}];
  st.global.f32 [%rd2], %f3; ret;
}
.visible .entry store() {
  .reg .b32 %r<4>;
  mov.u32 %r1, %tid.x; mul.lo.u32 %r2, %r1, 4; mul.lo.u32 %r3, %r1, 11;
  sust.b.2d.b32.trap [target, {%r2, 1}], {%r3}; ret;
}
)";

static CUdeviceptr onDevice(const void *p, size_t n) {
    CUdeviceptr d = nullptr;
    assert(cuMemAlloc(&d, n) == SUCCESS && cuMemcpyHtoD(d, p, n) == SUCCESS);
    return d;
}
static std::vector<float> run(CUfunction f, const CUtexObject *tex, const std::vector<float> &xy) {
    const unsigned n = unsigned(xy.size() / 2);
    std::vector<float> out(n, -1);
    CUdeviceptr o = onDevice(out.data(), n * 4), c = onDevice(xy.data(), n * 8);
    void *withTexture[] = {const_cast<CUtexObject *>(tex), &o, &c}, *without[] = {&o, &c};
    assert(cuLaunchKernel(f, 1, 1, 1, n, 1, 1, 0, 0, tex ? withTexture : without, nullptr) == SUCCESS);
    assert(cuCtxSynchronize() == SUCCESS);
    assert(cuMemcpyDtoH(out.data(), o, n * 4) == SUCCESS);
    cuMemFree(o);
    cuMemFree(c);
    return out;
}
static bool near(float a, float b) { return a - b < 1e-5f && b - a < 1e-5f; }

static void arrays() {
    assert(sizeof(ResourceDesc) == 144 && sizeof(TextureDesc) == 104);
    CUarray a = 0;
    ArrayDesc d{8, 0, SINT32, 2}, q{};
    assert(cuArrayCreate_v2(&a, &d) == SUCCESS);
    assert(cuArrayGetDescriptor_v2(&q, a) == SUCCESS && q.width == 8 && q.height == 0 && q.format == SINT32 && q.channels == 2);
    int line[16], back[16] = {};
    for (int i = 0; i < 16; ++i) line[i] = i * i;
    assert(cuMemcpyHtoA_v2(a, 8, line, 32) == SUCCESS && cuMemcpyAtoH_v2(back, a, 16, 24) == SUCCESS);
    assert(back[0] == line[2] && back[5] == line[7] && back[6] == 0);
    assert(cuMemcpyHtoA_v2(a, 40, line, 32) == INVALID_VALUE);     // 8 bytes past its end
    CUdeviceptr dev = onDevice(line, 64);
    CUarray b = 0;
    assert(cuArrayCreate_v2(&b, &d) == SUCCESS);
    assert(cuMemcpyDtoA_v2(a, 0, dev, 64) == SUCCESS && cuMemcpyAtoA_v2(b, 0, a, 32, 32) == SUCCESS);
    assert(cuMemcpyAtoD_v2(dev, b, 0, 32) == SUCCESS && cuMemcpyDtoH(back, dev, 32) == SUCCESS && !memcmp(back, line + 8, 32));
    cuMemFree(dev);
    assert(cuArrayDestroy(a) == SUCCESS && cuArrayDestroy(a) == INVALID_HANDLE && cuArrayDestroy(b) == SUCCESS);

    // layered; the normalized formats fix the number of channels
    Array3DDesc l{4, 4, 5, UNORM8X4, 4, 1 | 2}, m{};
    assert(cuArray3DCreate_v2(&a, &l) == SUCCESS && cuArray3DGetDescriptor_v2(&m, a) == SUCCESS);
    assert(m.width == 4 && m.height == 4 && m.depth == 5 && m.format == UNORM8X4 && m.channels == 4 && m.flags == 3);
    MemReq r;
    assert(cuArrayGetMemoryRequirements(&r, a, 0) == INVALID_VALUE);   // not made for deferred mapping
    cuArrayDestroy(a);
    l.format = SNORM16X2;
    assert(cuArray3DCreate_v2(&a, &l) == INVALID_VALUE);
    l.channels = 2;
    assert(cuArray3DCreate_v2(&a, &l) == SUCCESS && cuArray3DGetDescriptor_v2(&m, a) == SUCCESS && m.format == SNORM16X2);
    cuArrayDestroy(a);
    for (int f : {int(BC1), int(NV12), 0x50}) { l.format = f; assert(cuArray3DCreate_v2(&a, &l) == NOT_SUPPORTED); }
    l.format = 0x05;
    assert(cuArray3DCreate_v2(&a, &l) == INVALID_VALUE);

    CUmipmappedArray mm = 0;
    CUarray l1 = 0;
    Array3DDesc md{8, 8, 0, HALF, 1, 0};
    assert(cuMipmappedArrayCreate(&mm, &md, 3) == SUCCESS && cuMipmappedArrayGetLevel(&l1, mm, 1) == SUCCESS);
    assert(cuArrayGetDescriptor_v2(&q, l1) == SUCCESS && q.width == 4 && q.height == 4 && q.format == HALF);
    assert(cuMipmappedArrayGetLevel(&l1, mm, 3) == INVALID_VALUE && cuArrayDestroy(mm) == INVALID_HANDLE);
    assert(cuMipmappedArrayDestroy(mm) == SUCCESS);
    puts("[PASS] arrays");
}

static void copies() {
    CUarray a = 0;
    Array3DDesc d{4, 4, 3, FLOAT, 1, 0};
    assert(cuArray3DCreate_v2(&a, &d) == SUCCESS);
    std::vector<float> host(5 * 6 * 3), out(48, -1);
    for (size_t i = 0; i < host.size(); ++i) host[i] = float(i);
    Memcpy3D c{};
    c.srcType = 1; c.srcHost = host.data(); c.srcPitch = 20; c.srcHeight = 6; c.srcX = 4; c.srcY = 1;
    c.dstType = 3; c.dstArray = a;
    c.width = 16; c.height = 4; c.depth = 3;
    assert(cuMemcpy3D_v2(&c) == SUCCESS);
    CUstream s = 0;
    assert(cuStreamCreate(&s, 0) == SUCCESS);
    CUdeviceptr dev = onDevice(out.data(), 192);
    c = {};
    c.srcType = 3; c.srcArray = a; c.srcX = 4; c.srcY = 1; c.srcZ = 2;
    c.dstType = 2; c.dstDevice = dev; c.dstPitch = 16; c.dstHeight = 4; c.dstZ = 1;
    c.width = 12; c.height = 2; c.depth = 1;
    assert(cuMemcpy3D_v2(&c) == SUCCESS);
    // a slice of it as a 2-D copy of a stream (type 4: the address says where it is)
    Memcpy2D t{};
    t.srcType = 4; t.srcDevice = static_cast<char *>(dev) + 64; t.srcPitch = 16;
    t.dstType = 1; t.dstHost = out.data(); t.dstPitch = 16; t.width = 16; t.height = 4;
    assert(cuMemcpy2DAsync_v2(&t, s) == SUCCESS && cuStreamSynchronize(s) == SUCCESS);
    for (int y = 0; y < 4; ++y)
        for (int x = 0; x < 4; ++x)
            assert(out[y * 4 + x] == (y < 2 && x < 3 ? host[2 * 30 + (y + 2) * 5 + x + 2] : -1.0f));
    // from the second slice of host memory, after the stream's earlier work
    static float *first;   // page-locked: the copy reads it in its turn
    assert(cuMemHostAlloc(reinterpret_cast<void **>(&first), 32 * sizeof(float), 0) == SUCCESS);
    for (int i = 0; i < 32; ++i) first[i] = float(100 + i);
    Memcpy3D h{};
    h.srcType = 1; h.srcHost = first; h.srcPitch = 16; h.srcHeight = 4; h.srcZ = 1;
    h.dstType = 3; h.dstArray = a; h.dstY = 1; h.width = 16; h.height = 3; h.depth = 1;
    assert(cuStreamAddCallback(s, [](CUstream, CUresult, void *) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        first[17] = -8;
    }, nullptr, 0) == SUCCESS);
    assert(cuMemcpy3DAsync_v2(&h, s) == SUCCESS && cuStreamSynchronize(s) == SUCCESS);
    float line[8];
    assert(cuMemcpyAtoH_v2(line, a, 0, 32) == SUCCESS && line[4] == 116 && line[5] == -8 && line[7] == 119);
    assert(cuMemFreeHost(first) == SUCCESS);

    c.srcZ = 3;
    assert(cuMemcpy3D_v2(&c) == INVALID_VALUE);
    c.srcZ = 0; c.srcLOD = 1;
    assert(cuMemcpy3D_v2(&c) == INVALID_VALUE);
    c.srcLOD = 0; c.srcType = 9;
    assert(cuMemcpy3D_v2(&c) == INVALID_VALUE);
    cuMemFree(dev);
    cuArrayDestroy(a);
    puts("[PASS] 2-D and 3-D copies");
}

static void textures(CUmodule module) {
    CUfunction object, reference, store;
    assert(cuModuleGetFunction(&object, module, "object") == SUCCESS);
    assert(cuModuleGetFunction(&reference, module, "reference") == SUCCESS);
    assert(cuModuleGetFunction(&store, module, "store") == SUCCESS);

    // ── Objects ──
    uint8_t bytes[16];
    for (int i = 0; i < 16; ++i) bytes[i] = uint8_t(i * 17);
    ArrayDesc d{4, 4, UINT8, 1};
    CUarray a = 0;
    assert(cuArrayCreate_v2(&a, &d) == SUCCESS && cuMemcpyHtoA_v2(a, 0, bytes, 16) == SUCCESS);
    ResourceDesc res{};
    res.type = 0;
    res.res.array.array = a;
    TextureDesc tex{};
    tex.address[0] = tex.address[1] = 1;
    CUtexObject t = 0;
    // 8-bit integers are read as numbers unless the flag says otherwise
    assert(cuTexObjectCreate(&t, &res, &tex, nullptr) == SUCCESS);
    auto v = run(object, &t, {0.5f, 0.5f, 3.5f, 1.5f, 9.0f, 9.0f});
    assert(v[0] == 0 && near(v[1], 7 / 15.0f) && v[2] == 1);
    ResourceDesc r{};
    TextureDesc u{};
    assert(cuTexObjectGetResourceDesc(&r, t) == SUCCESS && !memcmp(&r, &res, sizeof r));
    assert(cuTexObjectGetTextureDesc(&u, t) == SUCCESS && !memcmp(&u, &tex, sizeof u));
    assert(cuTexObjectDestroy(t) == SUCCESS && cuTexObjectGetTextureDesc(&u, t) == INVALID_VALUE);
    tex.flags = 1;      // CU_TRSF_READ_AS_INTEGER
    tex.filter = 1;
    assert(cuTexObjectCreate(&t, &res, &tex, nullptr) == INVALID_VALUE);   // integers are not blended
    tex.flags = 2;      // CU_TRSF_NORMALIZED_COORDINATES
    assert(cuTexObjectCreate(&t, &res, &tex, nullptr) == SUCCESS);
    assert(near(run(object, &t, {0.25f, 0.125f})[0], 0.5f / 15));
    cuTexObjectDestroy(t);

    float grid[24];
    for (int i = 0; i < 24; ++i) grid[i] = float(i);
    CUdeviceptr dev = onDevice(grid, sizeof grid);
    res = {};
    res.type = 3;
    res.res.pitch2D = {dev, FLOAT, 1, 3, 3, 32};
    tex = {};
    tex.address[0] = 3; tex.address[1] = 1;
    tex.border[0] = -5;
    assert(cuTexObjectCreate(&t, &res, &tex, nullptr) == SUCCESS);
    v = run(object, &t, {2.5f, 2.5f, 3.5f, 0.5f, 0.5f, 7.0f});
    assert(v[0] == 18 && v[1] == -5 && v[2] == 16);
    assert(cuTexObjectGetResourceDesc(&r, t) == SUCCESS && r.res.pitch2D.pitch == 32 && r.res.pitch2D.format == FLOAT && r.res.pitch2D.channels == 1);
    cuTexObjectDestroy(t);

    // ── References ──
    CUtexref ref = nullptr;
    assert(cuModuleGetTexRef(&ref, module, "image") == SUCCESS);
    CUarray got = 0;
    CUdeviceptr where = nullptr;
    assert(cuTexRefGetArray(&got, ref) == INVALID_VALUE);
    assert(cuTexRefSetArray(ref, a, 1) == SUCCESS && cuTexRefGetArray(&got, ref) == SUCCESS && got == a);
    int format = 0, channels = 0, mode = 0;
    assert(cuTexRefGetFormat(&format, &channels, ref) == SUCCESS && format == UINT8 && channels == 1);
    v = run(reference, nullptr, {1.5f, 0.5f, 8.0f, 0.5f});
    assert(near(v[0], 1 / 15.0f) && near(v[1], 3 / 15.0f));
    // what it does changes with it, bound or not
    float border[4] = {0.25f, 0, 0, 0};
    assert(cuTexRefSetAddressMode(ref, 0, 3) == SUCCESS && cuTexRefSetBorderColor(ref, border) == SUCCESS);
    assert(cuTexRefGetAddressMode(&mode, ref, 0) == SUCCESS && mode == 3);
    assert(cuTexRefSetFilterMode(ref, 1) == SUCCESS);
    v = run(reference, nullptr, {2.0f, 0.5f, 8.0f, 0.5f});
    assert(near(v[0], 1.5f / 15) && v[1] == 0.25f);
    ArrayDesc pitched{3, 3, FLOAT, 1};
    assert(cuTexRefSetAddress2D_v3(ref, &pitched, dev, 32) == SUCCESS && cuTexRefGetAddress_v2(&where, ref) == SUCCESS && where == dev);
    assert(cuTexRefGetArray(&got, ref) == INVALID_VALUE);
    assert(run(reference, nullptr, {1.0f, 1.5f})[0] == 8.5f);

    d = {4, 4, SINT32, 1};
    Array3DDesc sd{4, 4, 0, SINT32, 1, 2};
    CUarray s = 0;
    CUsurfref sref = nullptr;
    assert(cuArray3DCreate_v2(&s, &sd) == SUCCESS && cuModuleGetSurfRef(&sref, module, "target") == SUCCESS);
    assert(cuSurfRefSetArray(sref, a, 0) == INVALID_VALUE);       // not made for surfaces
    assert(cuSurfRefSetArray(sref, s, 0) == SUCCESS && cuSurfRefGetArray(&got, sref) == SUCCESS && got == s);
    assert(cuLaunchKernel(store, 1, 1, 1, 4, 1, 1, 0, 0, nullptr, nullptr) == SUCCESS && cuCtxSynchronize() == SUCCESS);
    int stored[16];
    assert(cuMemcpyAtoH_v2(stored, s, 0, 64) == SUCCESS);
    for (int i = 0; i < 16; ++i) assert(stored[i] == (i / 4 == 1 ? (i % 4) * 11 : 0));
    cuMemFree(dev);
    cuArrayDestroy(a);
    cuArrayDestroy(s);
    puts("[PASS] texture and surface objects and references");
}

int main() {
    assert(cuInit(0) == SUCCESS);
    arrays();
    copies();
    CUmodule module = nullptr;
    assert(cuModuleLoadData(&module, kPtx) == SUCCESS);
    textures(module);
    assert(cuModuleUnload(module) == SUCCESS);
    return 0;
}
