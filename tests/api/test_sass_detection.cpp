// Test: fat binaries, as nvcc writes them, and the machine code (SASS) in them
//
// 1. PTX text, stored and compressed (LZ4, Zstandard) fat binaries load, and their kernels run
// 2. Of several architectures the newest PTX is taken
// 3. Machine code only: cuModuleLoadData returns CUDA_ERROR_NO_BINARY_FOR_GPU (209)
// 4. Damaged and truncated input is refused, without reading past its end

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include "../../src/compiler/sass/sass_decoder.h"
#include "vgre/api/cuda_interceptor.h"
#include "vgre/api/fatbinary_utils.h"
#include <algorithm>

// ── The CUDA driver calls used here ─────────────────────
using CUresult  = int;
using CUmodule  = void*;
using CUfunction = void*;
static constexpr CUresult CUDA_SUCCESS             = 0;
static constexpr CUresult CUDA_ERROR_INVALID_VALUE = 1;
static constexpr CUresult CUDA_ERROR_NO_BINARY_FOR_GPU = 209;
static constexpr CUresult CUDA_ERROR_INVALID_PTX   = 218;

extern "C" {
    CUresult cuInit(unsigned int flags);
    CUresult cuModuleLoadData(CUmodule* mod, const void* image);
    CUresult cuModuleGetFunction(CUfunction* fn, CUmodule mod, const char* name);
    CUresult cuModuleUnload(CUmodule mod);
    CUresult cuLaunchKernel(CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void*, void**, void**);
    CUresult cuCtxSynchronize();
}

extern "C" vgre::api::cudaError_t cudaCreateSurfaceObject(
    vgre::api::CUDAInterceptor::cudaSurfaceObject_t*,
    const vgre::api::CUDAInterceptor::cudaResourceDesc*);
extern "C" vgre::api::cudaError_t cudaDestroySurfaceObject(
    vgre::api::CUDAInterceptor::cudaSurfaceObject_t);
extern "C" vgre::api::cudaError_t cudaGetSurfaceObjectResourceDesc(
    vgre::api::CUDAInterceptor::cudaResourceDesc*,
    vgre::api::CUDAInterceptor::cudaSurfaceObject_t);
extern "C" vgre::api::cudaError_t cudaCreateTextureObject(
    vgre::api::CUDAInterceptor::cudaTextureObject_t*,
    const vgre::api::CUDAInterceptor::cudaResourceDesc*,
    const vgre::api::CUDAInterceptor::cudaTextureDesc*, const void*);
extern "C" vgre::api::cudaError_t cudaDestroyTextureObject(
    vgre::api::CUDAInterceptor::cudaTextureObject_t);
extern "C" vgre::api::cudaError_t cudaGetTextureObjectResourceDesc(
    vgre::api::CUDAInterceptor::cudaResourceDesc*,
    vgre::api::CUDAInterceptor::cudaTextureObject_t);
extern "C" vgre::api::cudaError_t cudaGetTextureObjectTextureDesc(
    vgre::api::CUDAInterceptor::cudaTextureDesc*,
    vgre::api::CUDAInterceptor::cudaTextureObject_t);
extern "C" vgre::api::cudaError_t cudaGetTextureObjectResourceViewDesc(
    vgre::api::CUDAInterceptor::CUDA_RESOURCE_VIEW_DESC*,
    vgre::api::CUDAInterceptor::cudaTextureObject_t);

static int passed = 0, failed = 0;
#define CHECK(cond, msg) do { \
    if (cond) { printf("  PASS: %s\n", msg); ++passed; } \
    else       { printf("  FAIL: %s\n", msg); ++failed; } \
} while(0)

struct TestElf64Ehdr {
    uint8_t e_ident[16]; uint16_t e_type, e_machine; uint32_t e_version;
    uint64_t e_entry, e_phoff, e_shoff; uint32_t e_flags;
    uint16_t e_ehsize, e_phentsize, e_phnum, e_shentsize, e_shnum, e_shstrndx;
};
struct TestElf64Shdr {
    uint32_t sh_name, sh_type; uint64_t sh_flags, sh_addr, sh_offset, sh_size;
    uint32_t sh_link, sh_info; uint64_t sh_addralign, sh_entsize;
};

static std::vector<uint8_t> buildDecoderElf(bool withText, bool withOrphanInfo,
                                            bool unknownInstruction) {
    TestElf64Ehdr eh{};
    eh.e_ident[0] = 0x7f; eh.e_ident[1] = 'E'; eh.e_ident[2] = 'L'; eh.e_ident[3] = 'F';
    eh.e_ident[4] = 2;
    eh.e_ehsize = sizeof(eh);
    eh.e_shentsize = sizeof(TestElf64Shdr);
    eh.e_shstrndx = 1;

    std::string names(1, '\0');
    auto addName = [&](const char* value) {
        uint32_t offset = static_cast<uint32_t>(names.size());
        names += value;
        names.push_back('\0');
        return offset;
    };
    const uint32_t strName = addName(".shstrtab");
    const uint32_t textName = withText ? addName(".text.kernel") : 0;
    const uint32_t infoName = withOrphanInfo ? addName(".nv.info.orphan") : 0;

    const size_t sectionCount = 2 + (withText ? 1 : 0) + (withOrphanInfo ? 1 : 0);
    std::vector<TestElf64Shdr> sections(sectionCount);
    size_t strOffset = sizeof(eh);
    size_t textOffset = (strOffset + names.size() + 7u) & ~size_t(7u);
    size_t infoOffset = textOffset + (withText ? 32u : 0u);
    size_t shOffset = (infoOffset + (withOrphanInfo ? 4u : 0u) + 7u) & ~size_t(7u);

    sections[1].sh_name = strName;
    sections[1].sh_type = 3;
    sections[1].sh_offset = strOffset;
    sections[1].sh_size = names.size();
    size_t sectionIndex = 2;
    if (withText) {
        sections[sectionIndex].sh_name = textName;
        sections[sectionIndex].sh_type = 1;
        sections[sectionIndex].sh_offset = textOffset;
        sections[sectionIndex].sh_size = 32;
        ++sectionIndex;
    }
    if (withOrphanInfo) {
        sections[sectionIndex].sh_name = infoName;
        sections[sectionIndex].sh_type = 1;
        sections[sectionIndex].sh_offset = infoOffset;
        sections[sectionIndex].sh_size = 4;
    }
    eh.e_shoff = shOffset;
    eh.e_shnum = static_cast<uint16_t>(sectionCount);

    std::vector<uint8_t> image(shOffset + sections.size() * sizeof(sections[0]), 0);
    memcpy(image.data(), &eh, sizeof(eh));
    memcpy(image.data() + strOffset, names.data(), names.size());
    if (withText && unknownInstruction) {
        const uint64_t unknown = uint64_t{0xfe} << 55;
        memcpy(image.data() + textOffset + sizeof(uint64_t), &unknown, sizeof(unknown));
    }
    memcpy(image.data() + shOffset, sections.data(), sections.size() * sizeof(sections[0]));
    return image;
}

// ── A kernel that writes bias + its thread index ─────────────────────────────
static std::string kernelPtx(int target, int extra) {
    return ".version 7.5\n.target sm_" + std::to_string(target) + "\n.address_size 64\n"
           ".visible .entry write_id(.param .u64 out, .param .u32 bias)\n{\n"
           "    .reg .b32 %r<4>;\n    .reg .b64 %rd<4>;\n"
           "    ld.param.u64 %rd1, [out];\n    ld.param.u32 %r1, [bias];\n"
           "    mov.u32 %r2, %tid.x;\n    add.s32 %r3, %r1, %r2;\n    add.s32 %r3, %r3, " + std::to_string(extra) + ";\n"
           "    mul.wide.u32 %rd2, %r2, 4;\n    add.s64 %rd3, %rd1, %rd2;\n    st.global.u32 [%rd3], %r3;\n    ret;\n}\n";
}

// The same kernel without `extra`, 374 bytes, as lz4 (high compression) and `zstd -19` pack it.
static constexpr size_t kPackedSize = 374;
static const uint8_t kLz4[] = {
    250,75,46,118,101,114,115,105,111,110,32,55,46,53,10,46,116,97,114,103,
    101,116,32,115,109,95,56,48,10,46,97,100,100,114,101,115,115,95,115,105,
    122,101,32,54,52,10,46,118,105,115,105,98,108,101,32,46,101,110,116,114,
    121,32,119,114,105,116,101,95,105,100,40,10,32,32,32,32,46,112,97,114,
    97,109,32,46,117,54,52,32,111,117,116,44,21,0,178,51,50,32,98,105,
    97,115,10,41,10,123,25,0,248,0,114,101,103,32,46,98,51,50,32,37,
    114,60,52,62,59,21,0,101,54,52,32,37,114,100,22,0,34,108,100,70,
    0,34,46,117,25,0,140,49,44,32,91,111,117,116,93,30,0,1,76,0,
    0,29,0,0,105,0,3,30,0,51,109,111,118,25,0,146,50,44,32,37,
    116,105,100,46,120,25,0,81,97,100,100,46,115,25,0,34,51,44,55,0,
    51,37,114,50,52,0,115,117,108,46,119,105,100,101,57,0,50,100,50,44,
    63,0,23,52,58,0,2,138,0,35,51,44,144,0,0,38,0,2,30,0,
    145,115,116,46,103,108,111,98,97,108,62,0,16,91,37,0,16,93,32,0,
    18,51,31,0,112,114,101,116,59,10,125,10,
};
static const uint8_t kZstd[] = {
    40,181,47,253,0,104,173,6,0,2,203,34,25,96,215,3,12,165,74,79,
    172,88,87,151,120,4,1,179,125,60,142,226,148,176,131,156,43,48,175,123,
    75,158,215,120,156,42,35,91,37,207,248,63,194,226,231,83,204,171,5,13,
    236,255,50,243,167,25,104,88,92,118,122,178,101,157,134,132,229,95,63,34,
    75,19,153,11,68,222,210,188,220,19,30,150,52,234,194,128,217,178,29,17,
    203,123,146,87,86,222,47,120,10,205,76,47,214,218,205,212,244,158,53,162,
    152,94,254,34,210,115,163,24,194,120,222,127,233,111,80,160,9,119,158,210,
    149,217,223,225,73,83,150,226,59,47,15,31,40,80,68,116,222,13,80,138,
    81,11,10,25,198,130,100,200,33,196,2,32,1,150,239,207,15,163,81,64,
    7,87,224,224,101,183,193,36,208,26,35,77,15,203,132,4,88,3,240,224,
    249,129,96,156,141,147,121,76,151,129,210,114,80,29,242,108,66,8,28,238,
    70,1,
};

// ── NVIDIA's container: a 16-byte header, then per entry 64 bytes and the payload ────
struct FatEntry {
    uint16_t kind;                   // 1 = PTX, 2 = cubin
    uint32_t arch;
    std::vector<uint8_t> payload;
    uint64_t flags = 0;              // 0x2000 LZ4, 0x8000 Zstandard
    uint64_t uncompressed = 0;
};

static std::vector<uint8_t> bytesOf(const std::string& s) { return {s.begin(), s.end()}; }

static std::vector<uint8_t> buildFatbin(const std::vector<FatEntry>& entries) {
    std::vector<uint8_t> out;
    const auto put = [&](uint64_t v, int bytes) { for (int i = 0; i < bytes; ++i) out.push_back(uint8_t(v >> (8 * i))); };
    put(0xba55ed50u, 4); put(1, 2); put(16, 2); put(0, 8);
    for (const FatEntry& e : entries) {
        const size_t padded = (e.payload.size() + 7) / 8 * 8;
        put(e.kind, 2); put(0x101, 2); put(64, 4); put(padded, 8);
        put(e.flags ? e.payload.size() : 0, 4); put(0, 4);           // bytes in use, options
        put(7, 2); put(5, 2); put(e.arch, 4); put(0, 4); put(0, 4);  // version, architecture, name
        put(e.flags | 0x11, 8); put(0, 8); put(e.uncompressed, 8);
        out.insert(out.end(), e.payload.begin(), e.payload.end());
        out.resize(out.size() + padded - e.payload.size(), 0);
    }
    const uint64_t size = out.size() - 16;
    memcpy(out.data() + 8, &size, 8);
    return out;
}

// Loads the image and runs its kernel; what thread 0 adds to the bias, -1 if anything fails.
static int runImage(const void* image) {
    CUmodule mod = nullptr;
    CUfunction fn = nullptr;
    int result = -1;
    if (cuModuleLoadData(&mod, image) != CUDA_SUCCESS) return -1;
    if (cuModuleGetFunction(&fn, mod, "write_id") == CUDA_SUCCESS) {
        int out[8];
        for (int& v : out) v = -7;
        int* p = out;
        int bias = 100;
        void* args[] = {&p, &bias};
        if (cuLaunchKernel(fn, 1, 1, 1, 8, 1, 1, 0, nullptr, args, nullptr) == CUDA_SUCCESS && cuCtxSynchronize() == CUDA_SUCCESS) {
            result = out[0] - 100;
            for (int i = 0; i < 8; ++i) if (out[i] != out[0] + i) result = -1;
        }
    }
    cuModuleUnload(mod);
    return result;
}

static CUresult loadOnly(const std::vector<uint8_t>& image) {
    CUmodule mod = nullptr;
    const CUresult r = cuModuleLoadData(&mod, image.data());
    if (r == CUDA_SUCCESS) cuModuleUnload(mod);
    return r;
}

int main() {
    printf("=== SASS Detection / Fatbin PTX Extraction Tests ===\n");
    cuInit(0);

    {
        using Api = vgre::api::CUDAInterceptor;
        Api::cudaResourceDesc resource{};
        vgre::api::cudaArray_t backing = 0;
        const vgre::api::cudaChannelFormatDesc kFloat{32, 0, 0, 0, vgre::api::cudaChannelFormatKindFloat};
        CHECK(Api::instance().mallocArray(&backing, &kFloat, 1, 1, vgre::api::cudaArraySurfaceLoadStore) ==
                  vgre::api::cudaSuccess, "an array for surfaces");
        resource.resType = Api::cudaResourceTypeArray;
        resource.res.array.array = backing;
        Api::cudaSurfaceObject_t surface = 0;
        const auto created = cudaCreateSurfaceObject(&surface, &resource);
        CHECK(created == vgre::api::cudaSuccess && surface != 0,
              "surface object creation returns a live handle");
        Api::cudaResourceDesc queried{};
        const auto queriedStatus = cudaGetSurfaceObjectResourceDesc(&queried, surface);
        CHECK(queriedStatus == vgre::api::cudaSuccess &&
              std::memcmp(&queried, &resource, sizeof resource) == 0,
              "surface introspection returns the original resource descriptor");
        const auto destroyed = cudaDestroySurfaceObject(surface);
        CHECK(destroyed == vgre::api::cudaSuccess &&
              cudaGetSurfaceObjectResourceDesc(&queried, surface) == vgre::api::cudaErrorInvalidValue,
              "destroyed surface handles are rejected by introspection");
        Api::instance().freeArray(backing);
    }
    {
        using Api = vgre::api::CUDAInterceptor;
        Api::cudaResourceDesc resource{};
        Api::cudaTextureDesc texture{};
        int backing = 24;
        const vgre::api::cudaChannelFormatDesc kFloat{32, 0, 0, 0, vgre::api::cudaChannelFormatKindFloat};
        resource.resType = Api::cudaResourceTypeLinear;
        resource.res.linear = {&backing, kFloat, sizeof(backing)};
        Api::cudaTextureObject_t object = 0;
        const auto created = cudaCreateTextureObject(&object, &resource, &texture, nullptr);
        CHECK(created == vgre::api::cudaSuccess && object != 0,
              "texture object creation returns a live handle");
        Api::cudaResourceDesc queriedResource{};
        Api::cudaTextureDesc queriedTexture{};
        Api::CUDA_RESOURCE_VIEW_DESC queriedView{};
        CHECK(cudaGetTextureObjectResourceDesc(&queriedResource, object) == vgre::api::cudaSuccess &&
                  std::memcmp(&queriedResource, &resource, sizeof resource) == 0,
              "texture introspection returns the resource descriptor it was created with");
        CHECK(cudaGetTextureObjectTextureDesc(&queriedTexture, object) == vgre::api::cudaSuccess &&
                  std::memcmp(&queriedTexture, &texture, sizeof texture) == 0,
              "texture introspection returns the texture descriptor it was created with");
        CHECK(cudaGetTextureObjectResourceViewDesc(&queriedView, object) == vgre::api::cudaErrorInvalidValue,
              "an object created without a resource view has none to return");
        CHECK(cudaDestroyTextureObject(object) == vgre::api::cudaSuccess,
              "texture object destruction succeeds after introspection");
        CHECK(cudaGetTextureObjectResourceDesc(&queriedResource, object) == vgre::api::cudaErrorInvalidValue,
              "destroyed texture handles are rejected by introspection");
        texture.addressMode[0] = 1;   // clamp
        texture.filterMode = 0;
        Api::CUDA_RESOURCE_VIEW_DESC view{};
        view.width = 1;
        view.lastMipmapLevel = 0;
        Api::cudaTextureObject_t viewed = 0;
        vgre::api::cudaArray_t array = 0;   // only arrays have views
        CHECK(Api::instance().mallocArray(&array, &kFloat, 1, 1, 0) == vgre::api::cudaSuccess, "an array to view");
        resource = {};
        resource.resType = Api::cudaResourceTypeArray;
        resource.res.array.array = array;
        CHECK(cudaCreateTextureObject(&viewed, &resource, &texture, &view) == vgre::api::cudaSuccess,
              "texture object with a resource view");
        Api::CUDA_RESOURCE_VIEW_DESC back{};
        std::memset(&back, 0x5a, sizeof back);
        CHECK(cudaGetTextureObjectResourceViewDesc(&back, viewed) == vgre::api::cudaSuccess &&
                  back.width == 1 && back.height == 0 && back.reserved[0] == 0x5a5a5a5au,
              "the resource view comes back as given (the runtime struct: reserved words untouched)");
        CHECK(cudaGetTextureObjectTextureDesc(&queriedTexture, viewed) == vgre::api::cudaSuccess &&
                  queriedTexture.addressMode[0] == 1,
              "each object keeps its own texture descriptor");
        cudaDestroyTextureObject(viewed);
        Api::instance().freeArray(array);
    }

    {
        auto image = buildDecoderElf(true, false, true);
        const auto decoded = vgre::sass::decodeSassToPtx(image.data(), image.size());
        CHECK(decoded.empty(), "unknown SASS opcode rejects the whole translation");
    }
    {
        auto image = buildDecoderElf(false, true, false);
        const auto decoded = vgre::sass::decodeSassToPtx(image.data(), image.size());
        CHECK(decoded.empty(), "metadata-only kernel does not become a no-op PTX stub");
    }
    {
        auto image = buildDecoderElf(true, true, false);
        const auto decoded = vgre::sass::decodeSassToPtx(image.data(), image.size());
        CHECK(decoded.empty(), "partially decoded module does not hide a missing kernel body");
    }
    {
        auto image = buildDecoderElf(true, false, false);
        const auto decoded = vgre::sass::decodeSassToPtx(image.data(), image.size());
        CHECK(!decoded.empty() && decoded.find(".entry kernel") != std::string::npos,
              "recognized NOP-only kernel is decoded without fabricating instructions");
    }

    const std::vector<uint8_t> lz4(kLz4, kLz4 + sizeof kLz4), zstd(kZstd, kZstd + sizeof kZstd);
    CHECK(runImage(kernelPtx(80, 3).c_str()) == 3, "PTX text loads and runs");
    CHECK(runImage(buildFatbin({{1, 80, bytesOf(kernelPtx(80, 4))}}).data()) == 4, "stored PTX entry runs");
    CHECK(runImage(buildFatbin({{1, 80, lz4, 0x2000, kPackedSize}}).data()) == 0, "LZ4 entry runs");
    CHECK(runImage(buildFatbin({{1, 80, zstd, 0x8000, kPackedSize}}).data()) == 0, "Zstandard entry runs");
    CHECK(runImage(buildFatbin({{1, 70, bytesOf(kernelPtx(70, 1))}, {2, 90, std::vector<uint8_t>(8)},
                                {1, 90, bytesOf(kernelPtx(90, 2))}, {1, 80, bytesOf(kernelPtx(80, 3))}}).data()) == 2,
          "of several architectures the newest PTX is taken");
    {
        const auto inner = buildFatbin({{1, 80, bytesOf(kernelPtx(80, 6))}});
        struct { uint32_t magic, version; const void* data; void* unused; } wrapper = {0x466243b1u, 1, inner.data(), nullptr};
        CHECK(runImage(&wrapper) == 6, "__fatBinC_Wrapper_t is followed to its container");
    }
    {
        CUmodule mod = nullptr;
        CUfunction fn = nullptr;
        cuModuleLoadData(&mod, kernelPtx(80, 0).c_str());
        CHECK(cuModuleGetFunction(&fn, mod, "other") == 500, "an unknown kernel is CUDA_ERROR_NOT_FOUND");
        cuModuleUnload(mod);
    }

    // Machine code only: refused at load, each time.
    const auto sass = buildFatbin({{2, 80, std::vector<uint8_t>(8)}});
    CHECK(loadOnly(sass) == CUDA_ERROR_NO_BINARY_FOR_GPU && loadOnly(sass) == CUDA_ERROR_NO_BINARY_FOR_GPU,
          "a fat binary with undecodable machine code only is CUDA_ERROR_NO_BINARY_FOR_GPU");

    CHECK(loadOnly(bytesOf(std::string("neither PTX nor a cubin\0", 24))) == 200, "other text is CUDA_ERROR_INVALID_IMAGE");
    CHECK(loadOnly(bytesOf(kernelPtx(80, 0).substr(0, 200) + '\0')) == CUDA_ERROR_INVALID_PTX, "cut PTX is CUDA_ERROR_INVALID_PTX");
    CHECK(loadOnly(buildFatbin({})) == 200, "an empty container is CUDA_ERROR_INVALID_IMAGE");
    {
        // Every truncation, and damage at every byte, of both formats: each ends in a result of
        // exactly the promised size or in a refusal. (The buffers are exact, for ASan and valgrind.)
        int wrong = 0;
        for (int format = 0; format < 2; ++format) {
            const auto& packed = format ? zstd : lz4;
            const auto decode = format ? vgre::common::zstdDecode : vgre::common::lz4Decode;
            std::string out;
            for (size_t n = 0; n < packed.size(); ++n) {
                const std::vector<uint8_t> cut(packed.begin(), packed.begin() + n);
                wrong += decode(cut.data(), n, kPackedSize, out);
            }
            wrong += !decode(packed.data(), packed.size(), kPackedSize, out) || out.size() != kPackedSize;
            wrong += decode(packed.data(), packed.size(), kPackedSize - 1, out) + decode(packed.data(), packed.size(), kPackedSize + 1, out);
            for (size_t i = 0; i < packed.size(); ++i)
                for (int flip : {0x01, 0x80, 0xff}) {
                    std::vector<uint8_t> bad = packed;
                    bad[i] ^= uint8_t(flip);
                    if (decode(bad.data(), bad.size(), kPackedSize, out)) wrong += out.size() != kPackedSize;
                }
        }
        CHECK(wrong == 0, "truncated and damaged compressed data never decodes to a wrong size");
        const auto whole = buildFatbin({{1, 80, lz4, 0x2000, kPackedSize}, {1, 70, bytesOf(kernelPtx(70, 1))}});
        size_t most = 0;
        for (size_t n = 0; n < whole.size(); ++n) {
            const std::vector<uint8_t> cut(whole.begin(), whole.begin() + n);
            most = std::max(most, vgre::fatbin::entries(cut.data(), n).size());
        }
        CHECK(most == 1 && vgre::fatbin::entries(whole.data(), whole.size()).size() == 2, "a truncated container gives its whole entries only");
    }

    // ── Test 5: null image is rejected ───────────────────────────────────────
    {
        CUmodule mod = nullptr;
        CUresult r = cuModuleLoadData(&mod, nullptr);
        CHECK(r == CUDA_ERROR_INVALID_VALUE, "T5: null image rejected by cuModuleLoadData");
    }

    printf("\nResults: %d passed, %d failed\n", passed, failed);
    return (failed == 0) ? 0 : 1;
}
