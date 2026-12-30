// Texture and surface objects as cudaCreateTextureObject describes them: every resource type,
// resource views, read modes, per-dimension address modes, borders, mip level selection, and
// what an array shares with the objects over it. Values are read back through TextureManager.
#include "vgre/api/cuda_interceptor.h"
#include "vgre/core/texture_manager.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <vector>

using namespace vgre::api;
using Api = CUDAInterceptor;
using vgre::core::TextureManager;

static int failures = 0;
#define CHECK(cond) do { if (!(cond)) { ++failures; printf("FAIL %s:%d: %s\n", __func__, __LINE__, #cond); } } while (0)

static Api &api() { return Api::instance(); }
static TextureManager &tm() { return TextureManager::instance(); }

static const cudaChannelFormatDesc kFloat{32, 0, 0, 0, cudaChannelFormatKindFloat};
static const cudaChannelFormatDesc kFloat4{32, 32, 32, 32, cudaChannelFormatKindFloat};
static const cudaChannelFormatDesc kUint{32, 0, 0, 0, cudaChannelFormatKindUnsigned};
static const cudaChannelFormatDesc kUchar4{8, 8, 8, 8, cudaChannelFormatKindUnsigned};
static const cudaChannelFormatDesc kShort{16, 0, 0, 0, cudaChannelFormatKindSigned};

static Api::cudaResourceDesc of(cudaArray_t a, bool mipmapped = false) {
    Api::cudaResourceDesc r{};
    r.resType = mipmapped ? Api::cudaResourceTypeMipmappedArray : Api::cudaResourceTypeArray;
    r.res.array.array = a;
    return r;
}
static Api::cudaTextureDesc how(int address = 1, int filter = 0, int read = 0, bool normalized = false) {
    Api::cudaTextureDesc t{};
    for (int &m : t.addressMode) m = address;
    t.filterMode = filter;
    t.readMode = read;
    t.normalizedCoords = normalized;
    return t;
}
struct Texel { double v[4]; };
static Texel at(uint64_t t, int dims, std::initializer_list<float> xyz, int layer = -1, float lod = 0) {
    float c[3] = {0, 0, 0};
    int i = 0;
    for (float f : xyz) c[i++] = f;
    Texel r{{-99, -99, -99, -99}};
    CHECK(tm().sample(t, dims, false, c, layer, lod, false, r.v));
    return r;
}
static bool near(double a, double b) { return std::fabs(a - b) < 1e-5; }
template <class T> static cudaArray_t array2(const cudaChannelFormatDesc &d, size_t w, size_t h, const std::vector<T> &v, unsigned flags = 0) {
    cudaArray_t a = 0;
    CHECK(api().mallocArray(&a, &d, w, h, flags) == cudaSuccess);
    CHECK(api().memcpyToArray(a, 0, 0, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice) == cudaSuccess);
    return a;
}

static void reinterpretingView() {
    const std::vector<uint32_t> data{0x01112233, 0x44556677, 0x8899AABB, 0xCCDDEEFF};
    cudaArray_t a = array2(kUint, 2, 2, data);
    Api::CUDA_RESOURCE_VIEW_DESC view{};
    view.format = Api::CU_RES_VIEW_FORMAT_UINT_8X4;
    view.width = 2;
    view.height = 2;
    const auto res = of(a);
    auto tex = how();
    Api::cudaTextureObject_t t = 0;
    CHECK(api().createTextureObject(&t, &res, &tex, &view) == cudaSuccess);
    for (int i = 0; i < 4; ++i) {
        const Texel e = at(t, 2, {float(i % 2) + 0.5f, float(i / 2) + 0.5f});
        for (int c = 0; c < 4; ++c) CHECK(e.v[c] == ((data[i] >> (8 * c)) & 0xff));
    }
    api().destroyTextureObject(t);
    // as numbers: the view's element type decides what a read mode means
    tex.readMode = 1;
    CHECK(api().createTextureObject(&t, &res, &tex, &view) == cudaSuccess);
    CHECK(near(at(t, 2, {0.5f, 0.5f}).v[0], 0x33 / 255.0));
    api().destroyTextureObject(t);
    view.width = 3;   // more than the array has
    CHECK(api().createTextureObject(&t, &res, &tex, &view) == cudaErrorInvalidValue);
    api().freeArray(a);
}

static void linearMemory() {
    std::vector<float> data(16);
    for (int i = 0; i < 16; ++i) data[i] = i * 1.5f + 1;
    void *p = nullptr;
    CHECK(api().malloc(&p, 64) == cudaSuccess);
    CHECK(api().memcpy(p, data.data(), 64, cudaMemcpyHostToDevice) == cudaSuccess);
    Api::cudaResourceDesc res{};
    res.resType = Api::cudaResourceTypeLinear;
    res.res.linear = {p, kFloat, 64};
    const auto tex = how();
    Api::cudaTextureObject_t t = 0;
    CHECK(api().createTextureObject(&t, &res, &tex, nullptr) == cudaSuccess);
    CHECK(tm().tex1Dfetch(t, 0) == 1 && tm().tex1Dfetch(t, 15) == data[15]);
    CHECK(tm().tex1Dfetch(t, -1) == 0 && tm().tex1Dfetch(t, 16) == 0);   // outside: zero
    api().destroyTextureObject(t);
    Api::CUDA_RESOURCE_VIEW_DESC view{};
    CHECK(api().createTextureObject(&t, &res, &tex, &view) == cudaErrorInvalidValue);   // views are of arrays

    // pitch-linear: rows of 3 floats, 32 bytes apart
    res = {};
    res.resType = Api::cudaResourceTypePitch2D;
    res.res.pitch2D = {p, kFloat, 3, 2, 32};
    CHECK(api().createTextureObject(&t, &res, &tex, nullptr) == cudaSuccess);
    CHECK(at(t, 2, {2.5f, 0.5f}).v[0] == data[2] && at(t, 2, {0.5f, 1.5f}).v[0] == data[8] && at(t, 2, {9.0f, 1.5f}).v[0] == data[10]);
    api().destroyTextureObject(t);
    res.res.pitch2D.pitchInBytes = 8;
    CHECK(api().createTextureObject(&t, &res, &tex, nullptr) == cudaErrorInvalidPitchValue);
    api().free(p);
}

static void layersAndSlices() {
    cudaArray_t a = 0;
    CHECK(api().malloc3DArray(&a, &kFloat, {2, 2, 3}, cudaArrayLayered) == cudaSuccess);
    TextureManager::ArrayInfo info;
    CHECK(tm().getCudaArrayInfo(a, info) && info.layers == 3 && info.depth == 0);
    const size_t h = info.height;
    std::vector<float> data(2 * h * 3);
    for (size_t i = 0; i < data.size(); ++i) data[i] = float(i * i);
    cudaMemcpy3DParms p{};
    p.srcPtr = {data.data(), 8, 2, h};
    p.dstArray = a;
    p.extent = {2, h, 3};
    p.kind = cudaMemcpyHostToDevice;
    CHECK(api().memcpy3D(&p) == cudaSuccess);
    const auto res = of(a);
    const auto tex = how();
    Api::cudaTextureObject_t t = 0;
    CHECK(api().createTextureObject(&t, &res, &tex, nullptr) == cudaSuccess);
    for (int l = 0; l < 3; ++l) CHECK(at(t, 2, {1.5f, 0.5f}, l).v[0] == data[l * 2 * h + 1]);
    api().destroyTextureObject(t);
    // layers 1 and 2 only
    Api::CUDA_RESOURCE_VIEW_DESC view{};
    view.firstLayer = 1;
    view.lastLayer = 2;
    CHECK(api().createTextureObject(&t, &res, &tex, &view) == cudaSuccess);
    CHECK(at(t, 2, {0.5f, 0.5f}, 0).v[0] == data[2 * h] && at(t, 2, {0.5f, 0.5f}, 1).v[0] == data[4 * h]);
    TextureManager::TextureInfo ti;
    CHECK(tm().getTextureInfo(t, ti) && ti.layers == 2);
    api().destroyTextureObject(t);
    view.lastLayer = 3;
    CHECK(api().createTextureObject(&t, &res, &tex, &view) == cudaErrorInvalidValue);
    api().freeArray(a);

    // 1-D layered textures are filtered along x
    CHECK(api().malloc3DArray(&a, &kFloat, {4, 0, 2}, cudaArrayLayered) == cudaSuccess);
    const std::vector<float> line{0, 4, 8, 12, 100, 200, 300, 400};
    p = {};
    p.srcPtr = {const_cast<float *>(line.data()), 16, 4, 1};
    p.dstArray = a;
    p.extent = {4, 1, 2};
    p.kind = cudaMemcpyHostToDevice;
    CHECK(api().memcpy3D(&p) == cudaSuccess);
    const auto smooth = how(1, 1);
    const auto res1 = of(a);
    CHECK(api().createTextureObject(&t, &res1, &smooth, nullptr) == cudaSuccess);
    CHECK(near(tm().tex1DLayered(t, 1.0f, 0), 2) && near(tm().tex1DLayered(t, 2.0f, 1), 250));
    const float inf = INFINITY;   // stays one: there is no other row to blend with
    CHECK(api().memcpy(tm().getCudaArrayData(a), &inf, 4, cudaMemcpyHostToHost) == cudaSuccess);
    CHECK(tm().tex1DLayered(t, 0.75f, 0) == inf);
    api().destroyTextureObject(t);
    api().freeArray(a);
}

static void readModes() {
    cudaArray_t bytes = array2<uint8_t>(kUchar4, 2, 1, {0, 51, 255, 128, 188, 0, 0, 64});
    auto res = of(bytes);
    Api::cudaTextureObject_t t = 0;
    auto tex = how(1, 0, 1);
    CHECK(api().createTextureObject(&t, &res, &tex, nullptr) == cudaSuccess);
    Texel e = at(t, 2, {0.5f, 0.5f});
    CHECK(near(e.v[0], 0) && near(e.v[1], 0.2) && near(e.v[2], 1) && near(e.v[3], 128 / 255.0));
    api().destroyTextureObject(t);
    // sRGB: colour channels are linearized, alpha is not
    tex.sRGB = 1;
    CHECK(api().createTextureObject(&t, &res, &tex, nullptr) == cudaSuccess);
    e = at(t, 2, {1.5f, 0.5f});
    CHECK(std::fabs(e.v[0] - std::pow((188 / 255.0 + 0.055) / 1.055, 2.4)) < 1e-3 && near(e.v[3], 64 / 255.0));
    api().destroyTextureObject(t);
    // integers can be blended only as numbers
    tex = how(1, 1, 0);
    CHECK(api().createTextureObject(&t, &res, &tex, nullptr) == cudaErrorInvalidFilterSetting);
    tex.readMode = 1;
    CHECK(api().createTextureObject(&t, &res, &tex, nullptr) == cudaSuccess);
    CHECK(near(at(t, 2, {1.0f, 0.5f}).v[0], 94 / 255.0));
    api().destroyTextureObject(t);
    api().freeArray(bytes);

    // signed: -32768 and -32767 are both -1
    cudaArray_t shorts = array2<int16_t>(kShort, 4, 1, {-32768, -32767, 32767, 16384});
    res = of(shorts);
    tex = how(1, 0, 1);
    CHECK(api().createTextureObject(&t, &res, &tex, nullptr) == cudaSuccess);
    CHECK(at(t, 2, {0.5f, 0.5f}).v[0] == -1 && at(t, 2, {1.5f, 0.5f}).v[0] == -1 && at(t, 2, {2.5f, 0.5f}).v[0] == 1);
    CHECK(near(at(t, 2, {3.5f, 0.5f}).v[0], 16384 / 32767.0));
    api().destroyTextureObject(t);
    api().freeArray(shorts);

    // a normalized format is read as numbers whatever the read mode says
    const cudaChannelFormatDesc unorm{8, 0, 0, 0, cudaChannelFormatKindUnsignedNormalized8X1};
    cudaArray_t n = array2<uint8_t>(unorm, 2, 1, {51, 255});
    res = of(n);
    tex = how(1, 1, 0);
    CHECK(api().createTextureObject(&t, &res, &tex, nullptr) == cudaSuccess);
    CHECK(near(at(t, 2, {1.0f, 0.5f}).v[0], 0.6));
    api().destroyTextureObject(t);
    api().freeArray(n);
}

static void addressing() {
    std::vector<float> v(16 * 4);
    for (int i = 0; i < 16; ++i) for (int c = 0; c < 4; ++c) v[i * 4 + c] = float(i * 10 + c);
    cudaArray_t a = array2(kFloat4, 4, 4, v);
    const auto res = of(a);
    Api::cudaTextureObject_t t = 0;
    auto tex = how(0, 0, 0, true);
    tex.addressMode[1] = 1;    // x wraps, y clamps
    CHECK(api().createTextureObject(&t, &res, &tex, nullptr) == cudaSuccess);
    CHECK(at(t, 2, {1.125f, 0.125f}).v[0] == 0 && at(t, 2, {-0.125f, 1.125f}).v[0] == 150 && at(t, 2, {0.125f, -3.0f}).v[1] == 1);
    api().destroyTextureObject(t);
    tex.addressMode[0] = 2;    // x mirrors
    CHECK(api().createTextureObject(&t, &res, &tex, nullptr) == cudaSuccess);
    CHECK(at(t, 2, {1.125f, 0.125f}).v[0] == 30);
    api().destroyTextureObject(t);
    // without normalized coordinates a pattern cannot repeat: it is clamped
    tex = how(0);
    CHECK(api().createTextureObject(&t, &res, &tex, nullptr) == cudaSuccess);
    CHECK(at(t, 2, {5.5f, 0.5f}).v[0] == 30);
    api().destroyTextureObject(t);
    // a border has a colour for each channel; y still clamps
    tex = how(3);
    tex.addressMode[1] = 1;
    for (int c = 0; c < 4; ++c) tex.borderColor[c] = -1.0f - c;
    CHECK(api().createTextureObject(&t, &res, &tex, nullptr) == cudaSuccess);
    Texel e = at(t, 2, {4.5f, 0.5f});
    CHECK(e.v[0] == -1 && e.v[1] == -2 && e.v[2] == -3 && e.v[3] == -4 && at(t, 2, {0.5f, 9.0f}).v[2] == 122);
    api().destroyTextureObject(t);
    tex.addressMode[2] = 4;
    CHECK(api().createTextureObject(&t, &res, &tex, nullptr) == cudaErrorInvalidValue);

    // each dimension of a 3-D texture has its own mode
    cudaArray_t cube = 0;
    CHECK(api().malloc3DArray(&cube, &kFloat, {2, 2, 4}, 0) == cudaSuccess);
    std::vector<float> slices(16);
    for (int i = 0; i < 16; ++i) slices[i] = float(i);
    cudaMemcpy3DParms p{};
    p.srcPtr = {slices.data(), 8, 2, 2};
    p.dstArray = cube;
    p.extent = {2, 2, 4};
    p.kind = cudaMemcpyHostToDevice;
    CHECK(api().memcpy3D(&p) == cudaSuccess);
    const auto res3 = of(cube);
    tex = how(1, 0, 0, true);
    tex.addressMode[2] = 0;    // x and y clamp, z wraps
    CHECK(api().createTextureObject(&t, &res3, &tex, nullptr) == cudaSuccess);
    CHECK(at(t, 3, {1.3f, 1.3f, 1.3f}).v[0] == 7 && at(t, 3, {0.3f, 0.3f, -0.1f}).v[0] == 12);
    api().destroyTextureObject(t);
    api().freeArray(cube);

    // gather takes each channel's four texels from the layer or face asked for
    double g[4];
    const float mid[3] = {2.0f, 2.0f, 0};
    tex = how();
    CHECK(api().createTextureObject(&t, &res, &tex, nullptr) == cudaSuccess);
    CHECK(tm().gather(t, false, mid, -1, 2, g) && g[0] == 92 && g[1] == 102 && g[2] == 62 && g[3] == 52);
    api().destroyTextureObject(t);
    tex = how(3);
    for (int c = 0; c < 4; ++c) tex.borderColor[c] = -1.0f - c;
    const float corner[3] = {4.0f, 4.0f, 0};
    CHECK(api().createTextureObject(&t, &res, &tex, nullptr) == cudaSuccess);
    CHECK(tm().gather(t, false, corner, -1, 2, g) && g[0] == -3 && g[1] == -3 && g[2] == -3 && g[3] == 152);
    api().destroyTextureObject(t);
    api().freeArray(a);
}

static void mipLevels() {
    cudaArray_t m = 0;
    CHECK(api().mallocMipmappedArray(&m, &kFloat, {8, 4, 0}, 4, 0) == cudaSuccess);
    TextureManager::ArrayInfo info;
    CHECK(tm().getCudaArrayInfo(m, info) && info.mipmapped && info.levels == 4 && info.bytes == (32 + 8 + 2 + 1) * 4);
    cudaArray_t level[4] = {};
    for (unsigned l = 0; l < 4; ++l) {
        vgre::core::TextureId id = 0, again = 0;
        CHECK(tm().arrayLevel(m, l, id) == vgre::VGREResult::SUCCESS && tm().arrayLevel(m, l, again) == vgre::VGREResult::SUCCESS && id == again);
        level[l] = id;
        const size_t n = std::max<size_t>(8 >> l, 1) * std::max<size_t>(4 >> l, 1);
        const std::vector<float> fill(n, 10.0f * float(l + 1));
        CHECK(api().memcpyToArray(id, 0, 0, fill.data(), n * 4, cudaMemcpyHostToDevice) == cudaSuccess);
    }
    vgre::core::TextureId none = 0;
    CHECK(tm().arrayLevel(m, 4, none) != vgre::VGREResult::SUCCESS);
    CHECK(api().freeArray(level[1]) != cudaSuccess);   // it is the mipmapped array's

    const auto res = of(m, true);
    Api::cudaTextureObject_t t = 0;
    auto lod = [&](Api::cudaTextureDesc tex, float l) {
        CHECK(api().createTextureObject(&t, &res, &tex, nullptr) == cudaSuccess);
        const double v = at(t, 2, {0.5f, 0.5f}, -1, l).v[0];
        api().destroyTextureObject(t);
        return v;
    };
    auto tex = how(1, 0, 0, true);
    tex.maxMipmapLevelClamp = 99;
    CHECK(lod(tex, 1.4f) == 20 && lod(tex, 1.6f) == 30);          // the nearer level
    tex.mipmapFilterMode = 1;
    CHECK(near(lod(tex, 1.5f), 25) && lod(tex, 9.0f) == 40);      // between two
    tex.mipmapLevelBias = 1;
    CHECK(near(lod(tex, 0.5f), 25));
    tex.mipmapLevelBias = 0;
    tex.minMipmapLevelClamp = 1;
    tex.maxMipmapLevelClamp = 2;
    CHECK(lod(tex, 0) == 20 && lod(tex, 3) == 30);
    // an array where a mipmapped array belongs, and the other way round
    const auto wrong = of(m), wrong2 = of(level[0], true);
    CHECK(api().createTextureObject(&t, &wrong, &tex, nullptr) == cudaErrorInvalidResourceHandle);
    CHECK(api().createTextureObject(&t, &wrong2, &tex, nullptr) == cudaErrorInvalidResourceHandle);
    // levels 1 and 2 as a texture of their own
    Api::CUDA_RESOURCE_VIEW_DESC view{};
    view.firstMipmapLevel = 1;
    view.lastMipmapLevel = 2;
    tex = how(1, 0, 0, true);
    tex.maxMipmapLevelClamp = 99;
    CHECK(api().createTextureObject(&t, &res, &tex, &view) == cudaSuccess);
    CHECK(at(t, 2, {0.5f, 0.5f}, -1, 0).v[0] == 20 && at(t, 2, {0.5f, 0.5f}, -1, 7).v[0] == 30);

    // the object keeps the array's memory; a generated chain is the average of what is above
    CHECK(tm().generateMipmaps(m) == vgre::VGREResult::SUCCESS);
    CHECK(at(t, 2, {0.5f, 0.5f}, -1, 0).v[0] == 10);
    CHECK(api().freeArray(m) == cudaSuccess && !tm().getCudaArrayInfo(level[0], info));
    CHECK(at(t, 2, {0.5f, 0.5f}, -1, 1).v[0] == 10);
    CHECK(api().destroyTextureObject(t) == cudaSuccess && api().destroyTextureObject(t) == cudaErrorInvalidResourceHandle);
}

static void surfaces() {
    cudaArray_t a = 0;
    CHECK(api().malloc3DArray(&a, &kFloat, {4, 3, 2}, cudaArraySurfaceLoadStore) == cudaSuccess);
    const auto res = of(a);
    Api::cudaSurfaceObject_t s = 0;
    CHECK(api().createSurfaceObject(&s, &res) == cudaSuccess);
    vgre::core::SurfaceObject o;
    CHECK(tm().surfaceObject(s, o) && o.width == 4 && o.height == 3 && o.depth == 2 && o.layers == 1);
    CHECK(tm().surf2Dwrite(s, 7.5f, 3, 1) == vgre::VGREResult::SUCCESS);
    float back[4] = {};
    CHECK(api().memcpyFromArray(back, a, 0, 1, 16, cudaMemcpyDeviceToHost) == cudaSuccess && back[3] == 7.5f && back[2] == 0);
    CHECK(api().destroySurfaceObject(s) == cudaSuccess);
    api().freeArray(a);
    cudaArray_t plain = array2<float>(kFloat, 2, 2, {1, 2, 3, 4});   // not made for surfaces
    const auto res2 = of(plain);
    CHECK(api().createSurfaceObject(&s, &res2) == cudaErrorInvalidValue);
    api().freeArray(plain);
    CHECK(api().createSurfaceObject(&s, &res2) == cudaErrorInvalidResourceHandle);
}

static void refusals() {
    cudaArray_t a = 0;
    const cudaChannelFormatDesc three{8, 8, 8, 0, cudaChannelFormatKindUnsigned}, mixed{32, 16, 0, 0, cudaChannelFormatKindUnsigned};
    CHECK(api().mallocArray(&a, &three, 4, 4, 0) == cudaErrorInvalidChannelDescriptor);
    CHECK(api().mallocArray(&a, &mixed, 4, 4, 0) == cudaErrorInvalidChannelDescriptor);
    CHECK(api().mallocArray(&a, &kFloat, 0, 4, 0) == cudaErrorInvalidValue);
    CHECK(api().mallocArray(&a, &kFloat, 4, 4, cudaArraySparse) == cudaErrorNotSupported);
    CHECK(api().mallocArray(&a, &kFloat, 4, 4, cudaArrayLayered) == cudaErrorInvalidValue);
    CHECK(api().malloc3DArray(&a, &kFloat, {4, 5, 6}, cudaArrayCubemap) == cudaErrorInvalidValue);   // faces are square
    CHECK(api().malloc3DArray(&a, &kFloat, {4, 4, 6}, cudaArrayCubemap) == cudaSuccess);
    const float dir[3] = {0.0f, 0.0f, 1.0f};
    std::vector<float> faces(96);
    for (int i = 0; i < 96; ++i) faces[i] = float(i / 16);
    cudaMemcpy3DParms p{};
    p.srcPtr = {faces.data(), 16, 4, 4};
    p.dstArray = a;
    p.extent = {4, 4, 6};
    p.kind = cudaMemcpyHostToDevice;
    CHECK(api().memcpy3D(&p) == cudaSuccess);
    const auto res = of(a);
    const auto tex = how(1, 0, 0, true);
    Api::cudaTextureObject_t t = 0;
    CHECK(api().createTextureObject(&t, &res, &tex, nullptr) == cudaSuccess);
    double out[4];
    CHECK(tm().sample(t, 3, true, dir, -1, 0, false, out) && out[0] == 4);
    CHECK(tm().gather(t, true, dir, -1, 0, out) && out[0] == 4 && out[3] == 4);
    api().destroyTextureObject(t);
    CHECK(api().freeArray(a) == cudaSuccess && api().freeArray(a) != cudaSuccess && api().freeArray(0) == cudaSuccess);
    // a layer of a layered cubemap is six faces
    CHECK(api().malloc3DArray(&a, &kFloat, {2, 2, 12}, cudaArrayCubemap | cudaArrayLayered) == cudaSuccess);
    for (int i = 0; i < 48; ++i) faces[i] = float(i / 4);
    p.srcPtr = {faces.data(), 8, 2, 2};
    p.dstArray = a;
    p.extent = {2, 2, 12};
    CHECK(api().memcpy3D(&p) == cudaSuccess);
    const auto layered = of(a);
    CHECK(api().createTextureObject(&t, &layered, &tex, nullptr) == cudaSuccess);
    for (int l = 0; l < 2; ++l) CHECK(tm().sample(t, 3, true, dir, l, 0, false, out) && out[0] == 6 * l + 4);
    CHECK(tm().gather(t, true, dir, 1, 0, out) && out[0] == 10);
    api().destroyTextureObject(t);
    api().freeArray(a);
}

int main() {
    CHECK(api().init() == cudaSuccess);
    reinterpretingView();
    linearMemory();
    layersAndSlices();
    readModes();
    addressing();
    mipLevels();
    surfaces();
    refusals();
    printf("%s: texture and surface objects\n", failures ? "FAILED" : "[PASS]");
    return failures != 0;
}
