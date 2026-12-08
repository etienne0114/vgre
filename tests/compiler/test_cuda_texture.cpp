// Texture & surface intrinsics on VGRE's from-scratch front-end (no Clang, no LLVM).
// tex1D/tex2D/tex1Dfetch and surf2Dread/surf2Dwrite dispatch to the shared
// TextureManager (the same sampler the LLVM tier uses): on the Tier-1 compiled tier
// via bound closures, and on the Tier-0 interpreter via in-house vgretex*/vgresurf*
// PTX ops. Each must match a host TextureManager reference, and the compiled tier
// must agree bit-for-bit with the interpreter. Both the `tex2D<float>` template
// spelling and the plain `tex2D` spelling are exercised.
//
// Tests build in Release (-DNDEBUG); asserts must stay real.
#undef NDEBUG

#include "vgre/compiler/backend/backend_registry.h"
#include "vgre/compiler/backend/execution_backend.h"
#include "vgre/compiler/frontend/codegen.h"
#include "vgre/compiler/frontend/compiled_kernel.h"
#include "vgre/core/texture_manager.h"

#include <cmath>
#include <cstdint>
#include "vgre/xla/half.h"
#include <cstdio>
#include <cstring>
#include <vector>

namespace fe = vgre::compiler::frontend;
namespace be = vgre::compiler::backend;
using vgre::core::TextureManager;
using vgre::core::TextureDescriptor;

static int g_fail = 0;

int main() {
    const int W = 8, H = 6, N = W * H;

    // ── A 2D texture, sampled through tex2D on both tiers vs the reference ──────
    std::vector<float> img(N);
    for (int i = 0; i < N; ++i) img[i] = i * 0.25f - 2.0f;
    TextureDescriptor desc;   // CLAMP / POINT / FLOAT32 / non-normalized
    vgre::core::TextureId tid = 0;
    if (TextureManager::instance().createTexture(tid, img.data(), W, H, sizeof(float), desc) != vgre::VGREResult::SUCCESS) {
        std::printf("FAIL: createTexture\n"); return 1;
    }

    const char* kTex = R"(
extern "C" __global__ void k(cudaTextureObject_t tex, float* out, int w, int h) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < w * h) {
        int x = i % w; int y = i / w;
        float a = tex2D<float>(tex, (float)x, (float)y);   // template spelling
        float b = tex2D(tex, (float)x, (float)y);          // plain spelling
        out[i] = a + b;
    }
})";
    std::string err;
    auto ck = fe::CompiledKernel::compileSource(kTex, "k", err);
    if (!ck) { std::printf("FAIL: tex compiled-tier compile: %s\n", err.c_str()); ++g_fail; }
    auto cg = fe::compileToPtx(kTex, "k");
    if (!cg.ok) { std::printf("FAIL: tex PTX codegen: %s\n", cg.error.c_str()); ++g_fail; }
    std::unique_ptr<be::ExecutionBackend> interp = be::makeBackend("interpreter");
    auto ik = (cg.ok && interp) ? interp->preparePtx(cg.ptx, "k") : nullptr;
    if (!ik) { std::printf("FAIL: tex interpreter prepare\n"); ++g_fail; }

    if (ck && ik) {
        std::vector<float> oc(N, -9.f), oi(N, -8.f), ref(N);
        for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) {
            float v = TextureManager::instance().tex2D(tid, (float)x, (float)y); ref[y * W + x] = v + v;
        }
        unsigned long long h = tid; int w = W, ht = H;
        { float* op = oc.data(); void* a[] = {&h, &op, &w, &ht};
          fe::Extent g{1, 1, 1}, b{(uint32_t)N, 1, 1}; ck->launch(g, b, a, 4); }
        { float* op = oi.data(); void* a[] = {&h, &op, &w, &ht};
          be::LaunchConfig lc; lc.gridDim[0] = 1; lc.blockDim[0] = N; interp->launch(*ik, lc, a, 4); }
        int badRef = 0, badInterp = 0;
        for (int i = 0; i < N; ++i) {
            if (oc[i] != ref[i]) ++badRef;
            uint32_t a, c; std::memcpy(&a, &oc[i], 4); std::memcpy(&c, &oi[i], 4); if (a != c) ++badInterp;
        }
        if (badRef || badInterp) { std::printf("FAIL: tex2D vs-ref=%d vs-interp=%d\n", badRef, badInterp); ++g_fail; }
        else std::printf("  tex2D (compiled) == interpreter == TextureManager (%d texels)\n", N);
    }

    // ── float4 vector fetch: tex2D<float4> packs 4 channels on both tiers ───────
    {
        // A 4-channel (float4) texture: W*H texels, 4 interleaved floats each.
        std::vector<float> rgba(N * 4);
        for (int i = 0; i < N; ++i) {
            rgba[i * 4 + 0] = i * 0.5f - 3.0f;      // x
            rgba[i * 4 + 1] = i * -0.25f + 1.0f;    // y
            rgba[i * 4 + 2] = (i % 5) * 2.0f;       // z
            rgba[i * 4 + 3] = 100.0f - i;           // w
        }
        vgre::core::TextureId t4 = 0;
        if (TextureManager::instance().createTexture(t4, rgba.data(), W, H, 4 * sizeof(float), desc) != vgre::VGREResult::SUCCESS) {
            std::printf("FAIL: createTexture(float4)\n"); ++g_fail;
        } else {
            const char* kVec = R"(
extern "C" __global__ void k(cudaTextureObject_t tex, float* out, int w, int h) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < w * h) {
        int x = i % w; int y = i / w;
        float4 c = tex2D<float4>(tex, (float)x, (float)y);
        out[i] = c.x + c.y * 10.0f + c.z * 100.0f + c.w * 1000.0f;
    }
})";
            auto vk = fe::CompiledKernel::compileSource(kVec, "k", err);
            if (!vk) { std::printf("FAIL: tex2D<float4> compiled compile: %s\n", err.c_str()); ++g_fail; }
            auto vg = fe::compileToPtx(kVec, "k");
            if (!vg.ok) { std::printf("FAIL: tex2D<float4> PTX codegen: %s\n", vg.error.c_str()); ++g_fail; }
            auto vik = vg.ok ? interp->preparePtx(vg.ptx, "k") : nullptr;
            if (!vik) { std::printf("FAIL: tex2D<float4> interpreter prepare\n"); ++g_fail; }
            if (vk && vik) {
                std::vector<float> oc(N, -9.f), oi(N, -8.f), ref(N);
                for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) {
                    float cx = TextureManager::instance().tex2DChan(t4, (float)x, (float)y, 0);
                    float cy = TextureManager::instance().tex2DChan(t4, (float)x, (float)y, 1);
                    float cz = TextureManager::instance().tex2DChan(t4, (float)x, (float)y, 2);
                    float cw = TextureManager::instance().tex2DChan(t4, (float)x, (float)y, 3);
                    ref[y * W + x] = cx + cy * 10.0f + cz * 100.0f + cw * 1000.0f;
                }
                unsigned long long h = t4; int w = W, ht = H;
                { float* op = oc.data(); void* a[] = {&h, &op, &w, &ht}; fe::Extent g{1,1,1}, b{(uint32_t)N,1,1}; vk->launch(g, b, a, 4); }
                { float* op = oi.data(); void* a[] = {&h, &op, &w, &ht}; be::LaunchConfig lc; lc.gridDim[0]=1; lc.blockDim[0]=N; interp->launch(*vik, lc, a, 4); }
                int badRef = 0, badInterp = 0;
                for (int i = 0; i < N; ++i) {
                    if (oc[i] != ref[i]) ++badRef;
                    uint32_t a, c; std::memcpy(&a, &oc[i], 4); std::memcpy(&c, &oi[i], 4); if (a != c) ++badInterp;
                }
                if (badRef || badInterp) { std::printf("FAIL: tex2D<float4> vs-ref=%d vs-interp=%d\n", badRef, badInterp); ++g_fail; }
                else std::printf("  tex2D<float4> (compiled) == interpreter == TextureManager 4-channel (%d texels)\n", N);
            }
        }
    }

    // ── tex2DLod: explicit-LOD 2D fetch, compiled == interpreter == reference ────
    {
        const char* kLod = R"(
extern "C" __global__ void k(cudaTextureObject_t tex, float* out, int w, int h) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < w * h) { int x = i % w; int y = i / w; out[i] = tex2DLod(tex, (float)x, (float)y, 0.0f); }
})";
        auto lk = fe::CompiledKernel::compileSource(kLod, "k", err);
        auto lg = fe::compileToPtx(kLod, "k");
        auto lik = lg.ok ? interp->preparePtx(lg.ptx, "k") : nullptr;
        if (!lk || !lik) { std::printf("FAIL: tex2DLod compile\n"); ++g_fail; }
        else {
            std::vector<float> oc(N, -9.f), oi(N, -8.f), ref(N);
            for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x)
                ref[y * W + x] = TextureManager::instance().tex2DLod(tid, (float)x, (float)y, 0.0f);
            unsigned long long h = tid; int w = W, ht = H;
            { float* op = oc.data(); void* a[] = {&h, &op, &w, &ht}; fe::Extent g{1,1,1}, b{(uint32_t)N,1,1}; lk->launch(g, b, a, 4); }
            { float* op = oi.data(); void* a[] = {&h, &op, &w, &ht}; be::LaunchConfig lc; lc.gridDim[0]=1; lc.blockDim[0]=N; interp->launch(*lik, lc, a, 4); }
            int badRef = 0, badInterp = 0;
            for (int i = 0; i < N; ++i) {
                if (oc[i] != ref[i]) ++badRef;
                uint32_t a, c; std::memcpy(&a, &oc[i], 4); std::memcpy(&c, &oi[i], 4); if (a != c) ++badInterp;
            }
            if (badRef || badInterp) { std::printf("FAIL: tex2DLod vs-ref=%d vs-interp=%d\n", badRef, badInterp); ++g_fail; }
            else std::printf("  tex2DLod (compiled) == interpreter == TextureManager (%d texels)\n", N);
        }
    }

    // ── tex2DLayered: layered (array) 2D fetch on both tiers ────────────────────
    {
        const int Lay = 3;
        std::vector<float> larr(N * Lay);      // layer-major: Lay × H × W
        for (int l = 0; l < Lay; ++l)
            for (int i = 0; i < N; ++i) larr[l * N + i] = (float)(l * 1000 + i) * 0.5f - 7.0f;
        vgre::core::TextureId tl = 0;
        if (TextureManager::instance().createTexture(tl, larr.data(), W, H, sizeof(float), desc, Lay) != vgre::VGREResult::SUCCESS) {
            std::printf("FAIL: createTexture(layered)\n"); ++g_fail;
        } else {
            const char* kLay = R"(
extern "C" __global__ void k(cudaTextureObject_t tex, float* out, int w, int h) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < w * h) {
        int x = i % w; int y = i / w;
        out[i] = tex2DLayered(tex, (float)x, (float)y, 0)
               + tex2DLayered(tex, (float)x, (float)y, 1) * 10.0f
               + tex2DLayered(tex, (float)x, (float)y, 2) * 100.0f;
    }
})";
            auto yk = fe::CompiledKernel::compileSource(kLay, "k", err);
            auto yg = fe::compileToPtx(kLay, "k");
            auto yik = yg.ok ? interp->preparePtx(yg.ptx, "k") : nullptr;
            if (!yk || !yik) { std::printf("FAIL: tex2DLayered compile\n"); ++g_fail; }
            else {
                std::vector<float> oc(N, -9.f), oi(N, -8.f), ref(N);
                for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) {
                    float s = TextureManager::instance().tex2DLayered(tl, (float)x, (float)y, 0)
                            + TextureManager::instance().tex2DLayered(tl, (float)x, (float)y, 1) * 10.0f
                            + TextureManager::instance().tex2DLayered(tl, (float)x, (float)y, 2) * 100.0f;
                    ref[y * W + x] = s;
                }
                unsigned long long h = tl; int w = W, ht = H;
                { float* op = oc.data(); void* a[] = {&h, &op, &w, &ht}; fe::Extent g{1,1,1}, b{(uint32_t)N,1,1}; yk->launch(g, b, a, 4); }
                { float* op = oi.data(); void* a[] = {&h, &op, &w, &ht}; be::LaunchConfig lc; lc.gridDim[0]=1; lc.blockDim[0]=N; interp->launch(*yik, lc, a, 4); }
                int badRef = 0, badInterp = 0;
                for (int i = 0; i < N; ++i) {
                    if (oc[i] != ref[i]) ++badRef;
                    uint32_t a, c; std::memcpy(&a, &oc[i], 4); std::memcpy(&c, &oi[i], 4); if (a != c) ++badInterp;
                }
                if (badRef || badInterp) { std::printf("FAIL: tex2DLayered vs-ref=%d vs-interp=%d\n", badRef, badInterp); ++g_fail; }
                else std::printf("  tex2DLayered (compiled) == interpreter == TextureManager (%d layers × %d texels)\n", Lay, N);
            }
        }
    }

    // ── texCubemap: direction-vector cubemap fetch on both tiers ────────────────
    {
        const int F = 6;                       // 6 faces stored as layers
        std::vector<float> cube(N * F);
        for (int f = 0; f < F; ++f)
            for (int i = 0; i < N; ++i) cube[f * N + i] = (float)(f * 7 + i) - 20.0f;
        vgre::core::TextureId tc = 0;
        if (TextureManager::instance().createTexture(tc, cube.data(), W, H, sizeof(float), desc, F) != vgre::VGREResult::SUCCESS) {
            std::printf("FAIL: createTexture(cubemap)\n"); ++g_fail;
        } else {
            const char* kCube = R"(
extern "C" __global__ void k(cudaTextureObject_t tex, float* out, int w, int h) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < w * h) {
        // Sweep directions that land on different faces.
        float dx = (float)(i % 3 - 1);
        float dy = (float)((i / 3) % 3 - 1);
        float dz = (float)((i / 9) % 3 - 1) + 0.001f;   // avoid the all-zero direction
        out[i] = texCubemap(tex, dx, dy, dz);
    }
})";
            auto ck2 = fe::CompiledKernel::compileSource(kCube, "k", err);
            auto cg2 = fe::compileToPtx(kCube, "k");
            auto cik = cg2.ok ? interp->preparePtx(cg2.ptx, "k") : nullptr;
            if (!ck2 || !cik) { std::printf("FAIL: texCubemap compile\n"); ++g_fail; }
            else {
                std::vector<float> oc(N, -9.f), oi(N, -8.f), ref(N);
                for (int i = 0; i < N; ++i) {
                    float dx = (float)(i % 3 - 1);
                    float dy = (float)((i / 3) % 3 - 1);
                    float dz = (float)((i / 9) % 3 - 1) + 0.001f;
                    ref[i] = TextureManager::instance().texCubemap(tc, dx, dy, dz);
                }
                unsigned long long h = tc; int w = W, ht = H;
                { float* op = oc.data(); void* a[] = {&h, &op, &w, &ht}; fe::Extent g{1,1,1}, b{(uint32_t)N,1,1}; ck2->launch(g, b, a, 4); }
                { float* op = oi.data(); void* a[] = {&h, &op, &w, &ht}; be::LaunchConfig lc; lc.gridDim[0]=1; lc.blockDim[0]=N; interp->launch(*cik, lc, a, 4); }
                int badRef = 0, badInterp = 0;
                for (int i = 0; i < N; ++i) {
                    if (oc[i] != ref[i]) ++badRef;
                    uint32_t a, c; std::memcpy(&a, &oc[i], 4); std::memcpy(&c, &oi[i], 4); if (a != c) ++badInterp;
                }
                if (badRef || badInterp) { std::printf("FAIL: texCubemap vs-ref=%d vs-interp=%d\n", badRef, badInterp); ++g_fail; }
                else std::printf("  texCubemap (compiled) == interpreter == TextureManager (6 faces)\n");
            }
        }
    }

    // ── texCubemapLayered: cubemap-array fetch (A cubes × 6 faces as layers) ────
    {
        const int A = 2, F = A * 6;            // 2 cubes = 12 faces stored as layers
        std::vector<float> cube(N * F);
        for (int f = 0; f < F; ++f)
            for (int i = 0; i < N; ++i) cube[f * N + i] = (float)(f * 3 + i) - 15.0f;
        vgre::core::TextureId tca = 0;
        if (TextureManager::instance().createTexture(tca, cube.data(), W, H, sizeof(float), desc, F) != vgre::VGREResult::SUCCESS) {
            std::printf("FAIL: createTexture(cubemap-array)\n"); ++g_fail;
        } else {
            const char* kCA = R"(
extern "C" __global__ void k(cudaTextureObject_t tex, float* out, int w, int h) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < w * h) {
        float dx = (float)(i % 3 - 1);
        float dy = (float)((i / 3) % 3 - 1);
        float dz = (float)((i / 9) % 3 - 1) + 0.001f;
        int arr = (i & 1);                     // pick one of the 2 cubes
        out[i] = texCubemapLayered(tex, dx, dy, dz, arr);
    }
})";
            auto ak = fe::CompiledKernel::compileSource(kCA, "k", err);
            auto ag = fe::compileToPtx(kCA, "k");
            auto aik = ag.ok ? interp->preparePtx(ag.ptx, "k") : nullptr;
            if (!ak || !aik) { std::printf("FAIL: texCubemapLayered compile\n"); ++g_fail; }
            else {
                std::vector<float> oc(N, -9.f), oi(N, -8.f), ref(N);
                for (int i = 0; i < N; ++i) {
                    float dx = (float)(i % 3 - 1), dy = (float)((i / 3) % 3 - 1), dz = (float)((i / 9) % 3 - 1) + 0.001f;
                    ref[i] = TextureManager::instance().texCubemapLayered(tca, dx, dy, dz, i & 1);
                }
                unsigned long long h = tca; int w = W, ht = H;
                { float* op = oc.data(); void* a[] = {&h, &op, &w, &ht}; fe::Extent g{1,1,1}, b{(uint32_t)N,1,1}; ak->launch(g, b, a, 4); }
                { float* op = oi.data(); void* a[] = {&h, &op, &w, &ht}; be::LaunchConfig lc; lc.gridDim[0]=1; lc.blockDim[0]=N; interp->launch(*aik, lc, a, 4); }
                int badRef = 0, badInterp = 0;
                for (int i = 0; i < N; ++i) { if (oc[i] != ref[i]) ++badRef; uint32_t a, c; std::memcpy(&a, &oc[i], 4); std::memcpy(&c, &oi[i], 4); if (a != c) ++badInterp; }
                if (badRef || badInterp) { std::printf("FAIL: texCubemapLayered vs-ref=%d vs-interp=%d\n", badRef, badInterp); ++g_fail; }
                else std::printf("  texCubemapLayered (compiled) == interpreter == TextureManager (%d cubes)\n", A);
            }
        }
    }

    // ── tex2DLayeredLod: layered + explicit-LOD (trilinear across mip levels) ───
    {
        const int MW = 4, MH = 4, MIPS = 2, LAYERS = 2;   // level0 4x4, level1 2x2
        vgre::core::TextureId tm = 0;
        if (TextureManager::instance().createMipmappedLayeredArray(tm, MW, MH, sizeof(float), MIPS, LAYERS, desc) != vgre::VGREResult::SUCCESS) {
            std::printf("FAIL: createMipmappedLayeredArray\n"); ++g_fail;
        } else {
            // Fill each (layer, level) with a distinct constant so LOD selection is visible.
            for (int l = 0; l < LAYERS; ++l) {
                float* base0 = (float*)TextureManager::instance().getMipmappedLayeredLevelData(tm, l, 0);
                float* base1 = (float*)TextureManager::instance().getMipmappedLayeredLevelData(tm, l, 1);
                for (int i = 0; i < MW * MH; ++i) base0[i] = 10.0f * l + 1.0f;    // level 0 value
                for (int i = 0; i < (MW/2) * (MH/2); ++i) base1[i] = 10.0f * l + 5.0f;  // level 1 value
            }
            // Sanity: LOD selection actually changes the result (else the arg is inert).
            float atL0 = TextureManager::instance().tex2DLayeredLod(tm, 1.5f, 1.5f, 1, 0.0f);
            float atL1 = TextureManager::instance().tex2DLayeredLod(tm, 1.5f, 1.5f, 1, 1.0f);
            if (!(std::fabs(atL0 - atL1) > 1e-4f)) { std::printf("FAIL: tex2DLayeredLod lod is inert (%.3f vs %.3f)\n", atL0, atL1); ++g_fail; }
            else std::printf("  tex2DLayeredLod: lod 0 vs 1 selects different mip levels (%.1f vs %.1f)\n", atL0, atL1);

            const char* kML = R"(
extern "C" __global__ void k(cudaTextureObject_t tex, float* out, int w, int h) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < w * h) {
        int x = i % w; int y = i / w; int layer = i & 1;
        float lod = (float)(i % 3) * 0.5f;     // 0, 0.5, 1.0 cycling
        out[i] = tex2DLayeredLod(tex, (float)x + 0.5f, (float)y + 0.5f, layer, lod);
    }
})";
            auto mk = fe::CompiledKernel::compileSource(kML, "k", err);
            auto mg = fe::compileToPtx(kML, "k");
            auto mik = mg.ok ? interp->preparePtx(mg.ptx, "k") : nullptr;
            if (!mk || !mik) { std::printf("FAIL: tex2DLayeredLod compile\n"); ++g_fail; }
            else {
                std::vector<float> oc(N, -9.f), oi(N, -8.f), ref(N);
                for (int i = 0; i < N; ++i) {
                    int x = i % W, y = i / W, layer = i & 1; float lod = (float)(i % 3) * 0.5f;
                    ref[i] = TextureManager::instance().tex2DLayeredLod(tm, (float)x + 0.5f, (float)y + 0.5f, layer, lod);
                }
                unsigned long long h = tm; int w = W, ht = H;
                { float* op = oc.data(); void* a[] = {&h, &op, &w, &ht}; fe::Extent g{1,1,1}, b{(uint32_t)N,1,1}; mk->launch(g, b, a, 4); }
                { float* op = oi.data(); void* a[] = {&h, &op, &w, &ht}; be::LaunchConfig lc; lc.gridDim[0]=1; lc.blockDim[0]=N; interp->launch(*mik, lc, a, 4); }
                int badRef = 0, badInterp = 0;
                for (int i = 0; i < N; ++i) { if (oc[i] != ref[i]) ++badRef; uint32_t a, c; std::memcpy(&a, &oc[i], 4); std::memcpy(&c, &oi[i], 4); if (a != c) ++badInterp; }
                if (badRef || badInterp) { std::printf("FAIL: tex2DLayeredLod vs-ref=%d vs-interp=%d\n", badRef, badInterp); ++g_fail; }
                else std::printf("  tex2DLayeredLod (compiled) == interpreter == TextureManager (%d layers, %d mips)\n", LAYERS, MIPS);
            }
        }
    }

    // ── tex1Dfetch: integer-coordinate 1D fetch on both tiers ──────────────────
    {
        std::vector<float> lin(N); for (int i = 0; i < N; ++i) lin[i] = i * 1.5f + 0.5f;
        vgre::core::TextureId t1 = 0;
        TextureManager::instance().createTexture(t1, lin.data(), N, 1, sizeof(float), desc);
        const char* kFetch = R"(
extern "C" __global__ void k(cudaTextureObject_t tex, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = tex1Dfetch(tex, i) + 1.0f;
})";
        auto fk = fe::CompiledKernel::compileSource(kFetch, "k", err);
        auto fg = fe::compileToPtx(kFetch, "k");
        auto fik = fg.ok ? interp->preparePtx(fg.ptx, "k") : nullptr;
        if (!fk || !fik) { std::printf("FAIL: tex1Dfetch compile\n"); ++g_fail; }
        else {
            std::vector<float> oc(N, -1.f), oi(N, -2.f), ref(N);
            for (int i = 0; i < N; ++i) ref[i] = TextureManager::instance().tex1Dfetch(t1, i) + 1.0f;
            unsigned long long h = t1; int n = N;
            { float* op = oc.data(); void* a[] = {&h, &op, &n}; fe::Extent g{1,1,1}, b{(uint32_t)N,1,1}; fk->launch(g, b, a, 3); }
            { float* op = oi.data(); void* a[] = {&h, &op, &n}; be::LaunchConfig lc; lc.gridDim[0]=1; lc.blockDim[0]=N; interp->launch(*fik, lc, a, 3); }
            int bad = 0; for (int i = 0; i < N; ++i) { if (oc[i] != ref[i]) ++bad; uint32_t a,c; std::memcpy(&a,&oc[i],4); std::memcpy(&c,&oi[i],4); if (a!=c) ++bad; }
            if (bad) { std::printf("FAIL: tex1Dfetch %d mismatches\n", bad); ++g_fail; }
            else std::printf("  tex1Dfetch (compiled) == interpreter == TextureManager (%d elems)\n", N);
        }
    }

    // ── surf2Dwrite / surf2Dread round-trip on the compiled tier ───────────────
    {
        std::vector<float> sbuf(N, 0.f);
        vgre::core::SurfaceId sid = 0;
        if (TextureManager::instance().createSurface(sid, sbuf.data(), W, H, sizeof(float)) != vgre::VGREResult::SUCCESS) {
            std::printf("FAIL: createSurface\n"); ++g_fail;
        } else {
            const char* kSurf = R"(
extern "C" __global__ void s(cudaSurfaceObject_t surf, const float* in, int w, int h) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < w * h) { int x = i % w; int y = i / w; surf2Dwrite(in[i] * 3.0f, surf, x, y); }
})";
            auto sk = fe::CompiledKernel::compileSource(kSurf, "s", err);
            if (!sk) { std::printf("FAIL: surf compile: %s\n", err.c_str()); ++g_fail; }
            else {
                std::vector<float> in(N); for (int i = 0; i < N; ++i) in[i] = (float)i;
                unsigned long long h = sid; const float* ip = in.data(); int w = W, ht = H;
                void* a[] = {&h, &ip, &w, &ht}; fe::Extent g{1,1,1}, b{(uint32_t)N,1,1};
                sk->launch(g, b, a, 4);
                int bad = 0;
                for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) {
                    float got = 0.f; TextureManager::instance().surf2Dread(sid, got, x, y);
                    if (got != in[y * W + x] * 3.0f) ++bad;
                }
                if (bad) { std::printf("FAIL: surf2Dwrite round-trip %d mismatches\n", bad); ++g_fail; }
                else std::printf("  surf2Dwrite → surf2Dread round-trip exact (%d texels)\n", N);
            }
        }
    }

    {   // FP16 surfaces and textures use the IEEE binary16 codec: round to nearest even on
        // write, exact decode of zeros, subnormals and infinities on read (the old local
        // codec truncated, flushed subnormals and decoded +0 as 2^-15)
        std::vector<uint16_t> hb(8, 0);
        vgre::core::SurfaceId hs = 0;
        TextureManager::instance().createSurface(hs, hb.data(), 8, 1, 2, vgre::core::TextureElementType::FP16);
        const float vals[8] = {1.0f / 3.0f, 6.0e-8f, 70000.0f, -0.0f, 1.0f + 1.0f / 2048.0f, 3.0e-5f, -2.5f, 65504.0f};
        int bad = 0;
        for (int i = 0; i < 8; ++i) {
            TextureManager::instance().surf2Dwrite(hs, vals[i], i, 0);
            const uint16_t want = vgre::xla::f32_to_f16(vals[i]);
            float back = -1.0f;
            TextureManager::instance().surf2Dread(hs, back, i, 0);
            const float wantBack = vgre::xla::f16_to_f32(want);
            if (hb[i] != want || std::memcmp(&back, &wantBack, 4) != 0) {
                std::printf("  fp16 surface %g: bits %04x want %04x, read %g want %g\n", vals[i], hb[i], want, back, wantBack);
                ++bad;
            }
        }
        TextureManager::instance().destroySurface(hs);
        // a texture of +0, a subnormal and +inf halves samples to their values
        const uint16_t th[3] = {0x0000, 0x0001, 0x7c00};
        TextureDescriptor hd;
        hd.elementType = vgre::core::TextureElementType::FP16;
        vgre::core::TextureId ht = 0;
        TextureManager::instance().createTexture(ht, th, 3, 1, 2, hd);
        for (int i = 0; i < 3; ++i) {
            const float v = TextureManager::instance().tex1Dfetch(ht, i);
            const float want = vgre::xla::f16_to_f32(th[i]);
            if (std::memcmp(&v, &want, 4) != 0) { std::printf("  fp16 texel %04x: %g want %g\n", th[i], v, want); ++bad; }
        }
        TextureManager::instance().destroyTexture(ht);
        if (bad) { std::printf("FAIL: fp16 surface/texture codec (%d)\n", bad); ++g_fail; }
        else std::printf("  fp16 surface round-to-nearest-even writes and exact texel/surface decodes\n");
    }
    if (g_fail == 0) std::printf("PASS: texture/surface intrinsics run on the compiled tier == interpreter == TextureManager\n");
    else std::printf("FAILED: %d check(s)\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
