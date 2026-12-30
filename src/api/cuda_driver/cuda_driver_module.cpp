// CUDA Driver API — cuda driver module

#include "vgre/core/device_residency.h"
#include "cuda_driver_internal.h"
#include "vgre/api/fatbinary_utils.h"
#include "vgre/common/platform.h"
#include "vgre/advanced/runtime_profiler.h"
#include "../../compiler/sass/sass_decoder.h"
#include "vgre/compiler/llvm_translation_engine.h"
#include "vgre/debug/ptx_module.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

extern "C" {

extern "C" void *vgre_register_module_data(const void *data, size_t size);
extern "C" bool vgre_unregister_module_data(void *handle);
extern "C" const char *vgre_get_module_source(void *handle);
extern "C" const std::vector<uint8_t> *vgre_get_module_bitcode(void *handle);
extern "C" void *vgre_lookup_symbol(void *handle, const char *name, size_t *size);
extern "C" void *vgre_lookup_texture_ref(void *handle, const char *name);

} // extern "C"

namespace {

// The options of cuModuleLoadDataEx, cuLinkCreate and cuLinkAdd*. The logs and the time are
// written; what tunes NVIDIA's code generator has no meaning here.
class JitOptions {
public:
    JitOptions() = default;
    JitOptions(unsigned int n, const int *options, void **values) {
        for (unsigned int i = 0; options && values && i < n; ++i) {
            const size_t number = reinterpret_cast<size_t>(values[i]);
            switch (options[i]) {
            case 2: wallTime_ = &values[i]; break;                                   // CU_JIT_WALL_TIME
            case 3: info_.text = static_cast<char *>(values[i]); break;              // CU_JIT_INFO_LOG_BUFFER
            case 4: info_.room = static_cast<unsigned int>(number); info_.used = &values[i]; break;     // …_SIZE_BYTES
            case 5: error_.text = static_cast<char *>(values[i]); break;             // CU_JIT_ERROR_LOG_BUFFER
            case 6: error_.room = static_cast<unsigned int>(number); error_.used = &values[i]; break;   // …_SIZE_BYTES
            default: break;
            }
        }
        start_ = std::chrono::steady_clock::now();
    }
    // Ends the work: `result`, with `why` in the error log unless it succeeded.
    CUresult done(CUresult result, const std::string &why = "") {
        info_.write("");
        error_.write(result == CUDA_SUCCESS ? "" : why);
        if (result != CUDA_SUCCESS) VGRE_LOG_ERROR("cuModule", why);
        if (wallTime_) {
            const float ms = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - start_).count();
            std::memcpy(static_cast<void *>(wallTime_), &ms, sizeof(ms));
        }
        return result;
    }

private:
    struct Log {
        char *text = nullptr;
        unsigned int room = 0;
        void **used = nullptr;
        void write(const std::string &s) {
            size_t n = 0;
            if (text && room) {
                n = std::min<size_t>(s.size(), room - 1);
                std::memcpy(text, s.data(), n);
                text[n] = 0;
                if (n) ++n;
            }
            if (used) *used = reinterpret_cast<void *>(n);           // out: the bytes filled
        }
    };
    Log info_, error_;
    void **wallTime_ = nullptr;
    std::chrono::steady_clock::time_point start_;
};

// Bytes of the image at `image`, which its format tells; 0 if it is none of a module, or
// if it is cut short: the caller knows there are `available` bytes, if it knows at all.
size_t moduleImageSize(const void *image, size_t available = std::numeric_limits<size_t>::max() / 2) {
    uint32_t magic;
    std::memcpy(&magic, image, 1);
    const auto *text = static_cast<const char *>(image);
    if (static_cast<unsigned char>(text[0]) == 0x7f) {
        if (std::strncmp(text, "\x7f" "ELF", 4) != 0) return 0;
        const vgre::common::ELFReader elf(image, available);
        return elf.isValid() ? elf.getTotalSize() : 0;
    }
    if (static_cast<unsigned char>(text[0]) == 0x50 && available >= sizeof(vgre::fatbin::ContainerHdr)) {              // the container's magic, low byte first
        std::memcpy(&magic, image, sizeof(magic));
        if (magic == vgre::fatbin::kMagic) return vgre::fatbin::containerSize(image);
    }
    if (static_cast<unsigned char>(text[0]) == 0xb1) return 0;      // a wrapper: followed by the caller
    size_t n = 0;
    for (; text[n]; ++n) {                                          // PTX, or CUDA C: text up to its NUL
        const unsigned char c = static_cast<unsigned char>(text[n]);
        if (c < 0x20 && c != '\n' && c != '\t' && c != '\r' && c != '\f' && c != '\v') return 0;
    }
    const std::string s(text, n);
    return s.find(".version") != std::string::npos || s.find("__global__") != std::string::npos ||
                   s.find("__kernel") != std::string::npos || s.find("void") != std::string::npos ? n : 0;
}

bool readFile(const char *path, std::string &out) {
    FILE *f = std::fopen(path, "rb");
    if (!f) return false;
    char part[65536];
    for (size_t n; (n = std::fread(part, 1, sizeof(part), f)) > 0;) out.append(part, n);
    std::fclose(f);
    return true;
}

bool isPtxText(const std::string &s) { return s.find(".version") != std::string::npos && s.find(".target") != std::string::npos; }

// The PTX in a linker input (CUjitInputType: 0 cubin, 1 PTX, 2 fat binary, 3 host object,
// 4 archive of host objects, 5 NVVM IR).
CUresult linkInput(int type, const uint8_t *data, size_t size, std::vector<std::string> &out) {
    const auto textOf = [&] { return std::string(reinterpret_cast<const char *>(data), strnlen(reinterpret_cast<const char *>(data), size)); };
    const bool elf = size >= 4 && std::memcmp(data, "\x7f" "ELF", 4) == 0;
    switch (type) {
    case 0: {
        if (!elf) { out.push_back(textOf()); return CUDA_SUCCESS; }  // what cuLinkComplete makes here
        size_t bytes = 0;
        if (const char *ptx = vgre::common::ELFReader(data, size).getSectionData(".nv_ptx", bytes)) {
            out.emplace_back(ptx, strnlen(ptx, bytes));
            return CUDA_SUCCESS;
        }
        out.push_back(vgre::sass::decodeSassToPtx(data, size));
        return out.back().empty() ? CUDA_ERROR_INVALID_IMAGE : CUDA_SUCCESS;
    }
    case 1: out.push_back(textOf()); return CUDA_SUCCESS;
    case 2: {
        out.push_back(vgre::fatbin::fatBinaryCode(data, size, vgre::sass::decodeSassToPtx));
        if (out.back() == vgre::fatbin::kSassOnlyMarker) return CUDA_ERROR_NO_BINARY_FOR_GPU;
        return out.back().empty() ? CUDA_ERROR_INVALID_IMAGE : CUDA_SUCCESS;
    }
    case 3: {                                                        // one container per translation unit
        size_t bytes = 0;
        const char *section = elf ? vgre::common::ELFReader(data, size).getSectionData(".nv_fatbin", bytes) : nullptr;
        if (!section) section = elf ? vgre::common::ELFReader(data, size).getSectionData(".nvFatBinSegment", bytes) : nullptr;
        for (size_t at = 0; section && bytes - at >= sizeof(vgre::fatbin::ContainerHdr);) {
            const size_t n = vgre::fatbin::containerSize(section + at);
            if (!n || n > bytes - at) break;
            const CUresult r = linkInput(2, reinterpret_cast<const uint8_t *>(section) + at, n, out);
            if (r != CUDA_SUCCESS) return r;
            at = std::min(bytes, at + (n + 7) / 8 * 8);
        }
        return out.empty() ? CUDA_ERROR_INVALID_IMAGE : CUDA_SUCCESS;
    }
    case 4: {                                                        // `ar`: 60-byte headers, even offsets
        if (size < 8 || std::memcmp(data, "!<arch>\n", 8) != 0) return CUDA_ERROR_INVALID_IMAGE;
        for (size_t at = 8; size - at >= 60;) {
            const size_t n = static_cast<size_t>(std::strtoull(std::string(reinterpret_cast<const char *>(data) + at + 48, 10).c_str(), nullptr, 10));
            at += 60;
            if (n > size - at) return CUDA_ERROR_INVALID_IMAGE;
            std::vector<std::string> member;
            if (n >= 4 && std::memcmp(data + at, "\x7f" "ELF", 4) == 0 && linkInput(3, data + at, n, member) == CUDA_SUCCESS)
                for (std::string &m : member) out.push_back(std::move(m));   // an object without device code adds nothing
            at = std::min(size, at + n + (n & 1));
        }
        return out.empty() ? CUDA_ERROR_INVALID_IMAGE : CUDA_SUCCESS;
    }
    default: return CUDA_ERROR_NOT_SUPPORTED;
    }
}

CUresult loadModule(CUmodule *module, const void *image, JitOptions log) {
    if (!module || !image) return CUDA_ERROR_INVALID_VALUE;
    uint32_t magic = 0;
    if (*static_cast<const unsigned char *>(image) == 0xb1) std::memcpy(&magic, image, sizeof(magic));
    if (magic == vgre::fatbin::kWrapper) image = vgre::fatbin::wrappedContainer(image);
    const size_t size = image ? moduleImageSize(image) : 0;
    if (size == 0) return log.done(CUDA_ERROR_INVALID_IMAGE, "not a module: neither PTX, a cubin nor a fat binary");
    void *handle = vgre_register_module_data(image, size);
    const char *code = handle ? vgre_get_module_source(handle) : nullptr;
    const std::string source = code ? code : "";
    CUresult result = CUDA_SUCCESS;
    std::string why;
    if (source.empty()) { result = CUDA_ERROR_INVALID_IMAGE; why = "the module holds no code"; }
    else if (source == vgre::fatbin::kSassOnlyMarker) {
        result = CUDA_ERROR_NO_BINARY_FOR_GPU;
        why = "the module holds machine code only, without PTX, and it could not be decoded";
    } else if (isPtxText(source) && !vgre::debug::PtxModule::load(source, &why)) result = CUDA_ERROR_INVALID_PTX;
    if (result != CUDA_SUCCESS) {
        if (handle) vgre_unregister_module_data(handle);
        return log.done(result, why);
    }
    *module = reinterpret_cast<CUmodule>(handle);
    return log.done(CUDA_SUCCESS);
}

} // namespace

extern "C" {

VGRE_PUBLIC_API
CUresult cuModuleLoadData(CUmodule *module, const void *image) { return loadModule(module, image, JitOptions()); }

VGRE_PUBLIC_API
CUresult cuModuleLoadDataEx(CUmodule *module, const void *image,
                            unsigned int numOptions, int *options, void **optionValues) {
  return loadModule(module, image, JitOptions(numOptions, options, optionValues));
}

CUresult cuModuleGetGlobal(CUdeviceptr *dptr, size_t *bytes, CUmodule hmod, const char *name) {
  if ((!dptr && !bytes) || !hmod || !name) return CUDA_ERROR_INVALID_VALUE;   // either may be null
  void *ptr = vgre_lookup_symbol(hmod, name, bytes);
  if (!ptr) return CUDA_ERROR_NOT_FOUND;
  if (dptr) *dptr = ptr;
  return CUDA_SUCCESS;
}

// The name cuda.h gives it.
VGRE_PUBLIC_API
CUresult cuModuleGetGlobal_v2(CUdeviceptr *dptr, size_t *bytes, CUmodule hmod, const char *name) {
  return cuModuleGetGlobal(dptr, bytes, hmod, name);
}

VGRE_PUBLIC_API
CUresult cuModuleLoad(CUmodule *module, const char *fname) {
  if (!module || !fname) return CUDA_ERROR_INVALID_VALUE;
  std::string image;
  if (!readFile(fname, image)) return CUDA_ERROR_FILE_NOT_FOUND;
  // A cubin, a fat binary or PTX; anything else is a library of kernels for this host.
  if (image.compare(0, 4, "\x7f" "ELF") != 0 || vgre::common::ELFReader(image.data(), image.size()).machine() == 190 /* EM_CUDA */)
  {
    const size_t size = moduleImageSize(image.c_str(), image.size());
    if (size && size <= image.size()) return cuModuleLoadData(module, image.c_str());
    if (size) return CUDA_ERROR_INVALID_IMAGE;                      // cut short
  }
  auto err = vgre::api::CUDAInterceptor::instance().moduleLoad(module, fname);
  return toCU(err);
}

CUresult cuModuleGetFunction(CUfunction *hfunc, CUmodule hmod, const char *name) {
  if (!hfunc || !hmod || !name) return CUDA_ERROR_INVALID_VALUE;
  // If module is from memory PTX, compile source and register kernel on the fly.
  const char *src = vgre_get_module_source(hmod);
  if (src && strlen(src) > 0) {
    // SASS-only binary: no PTX is available for JIT compilation.
    static const char kSassMarker[] = "__VGRE_SASS_ONLY__";
    if (std::strncmp(src, kSassMarker, sizeof(kSassMarker) - 1) == 0) {
      return CUDA_ERROR_NO_BINARY_FOR_GPU; // 209
    }

    // LLVM bitcode direct path (Track N): bypass PTX parsing and Clang;
    // parse the bitcode, strip nvvm.annotations, and JIT directly via ORC.
    static const char kBCMarker[] = "__llvm_bitcode__";
    if (std::strncmp(src, kBCMarker, sizeof(kBCMarker) - 1) == 0) {
      const std::vector<uint8_t> *bc = vgre_get_module_bitcode(hmod);
      if (!bc || bc->empty()) return CUDA_ERROR_INVALID_VALUE;
      vgre::CompiledKernelFn fn = nullptr;
      auto r = vgre::compiler::LLVMTranslationEngine::instance()
                   .compileBitcodeKernel(*bc, name, fn);
      if (r != vgre::VGREResult::SUCCESS || !fn) return CUDA_ERROR_INVALID_PTX;
      vgre::KernelId id = 0;
      auto regR = vgre::core::RuntimeEngine::instance().registerPrecompiledKernel(name, fn, id);
      if (regR != vgre::VGREResult::SUCCESS || id == 0) return CUDA_ERROR_INVALID_PTX;
      *hfunc = static_cast<CUfunction>(id);
      return CUDA_SUCCESS;
    }

    if (isPtxText(src)) {
      const auto ptx = vgre::debug::PtxModule::load(src);
      const auto *f = ptx ? ptx->function(name) : nullptr;
      if (!f || !f->entry || !f->defined) return CUDA_ERROR_NOT_FOUND;
    }
    vgre::KernelId id = 0;
    auto r = vgre::core::RuntimeEngine::instance().registerKernel(name, src, id);
    if (r != vgre::VGREResult::SUCCESS) return CUDA_ERROR_INVALID_PTX;
    *hfunc = static_cast<CUfunction>(id);
    return CUDA_SUCCESS;
  }

  auto err = vgre::api::CUDAInterceptor::instance().moduleGetFunction(hfunc, hmod, name);
  return toCU(err);
}

CUresult cuModuleUnload(CUmodule hmod) {
  if (!hmod) return CUDA_ERROR_INVALID_VALUE;
  if (vgre_unregister_module_data(hmod)) {
    return CUDA_SUCCESS;
  }
  auto err = vgre::api::CUDAInterceptor::instance().moduleUnload(hmod);
  return toCU(err);
}

CUresult cuLaunchKernel(CUfunction f,
                        unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
                        unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
                        unsigned int sharedMemBytes, CUstream hStream,
                        void **kernelParams, void **extra) {
  if (f == 0) return CUDA_ERROR_INVALID_HANDLE;
  if (kernelParams && extra) return CUDA_ERROR_INVALID_VALUE;
  auto &engine = vgre::core::RuntimeEngine::instance();
  std::vector<void *> packed;
  if (extra) {
    // The parameters in one buffer, laid out as the kernel's `.param` space.
    auto *buffer = static_cast<uint8_t *>(nullptr);
    size_t size = 0;
    for (; *extra; extra += 2) {
      if (*extra == reinterpret_cast<void *>(1)) buffer = static_cast<uint8_t *>(extra[1]);            // CU_LAUNCH_PARAM_BUFFER_POINTER
      else if (*extra == reinterpret_cast<void *>(2)) size = *static_cast<const size_t *>(extra[1]);   // CU_LAUNCH_PARAM_BUFFER_SIZE
      else return CUDA_ERROR_INVALID_VALUE;
    }
    std::vector<size_t> offsets;
    size_t need = 0;
    if (!engine.kernelParameterOffsets(static_cast<vgre::KernelId>(f), offsets, need)) return CUDA_ERROR_INVALID_HANDLE;
    if (need > size || (need && !buffer)) return CUDA_ERROR_INVALID_VALUE;
    for (size_t at : offsets) packed.push_back(buffer + at);
    kernelParams = packed.data();
  }
  vgre::dim3 grid(gridDimX, gridDimY, gridDimZ);
  vgre::dim3 block(blockDimX, blockDimY, blockDimZ);
  vgre::advanced::ScopedProfileApi profileApi(vgre::advanced::ProfileApi::CudaDriver);
  return toCU(vgre::api::CUDAInterceptor::convertResult(engine.launchKernel(
      static_cast<vgre::KernelId>(f), grid, block, kernelParams, sharedMemBytes, hStream)));
}

CUresult cuLaunchCooperativeKernel(CUfunction f,
                                   unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
                                   unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
                                   unsigned int sharedMemBytes, CUstream hStream,
                                   void **kernelParams) {
  // In CPU emulation cooperative launch behaves identically to regular launch
  // because all blocks are already scheduled by the runtime engine.
  return cuLaunchKernel(f, gridDimX, gridDimY, gridDimZ,
                        blockDimX, blockDimY, blockDimZ,
                        sharedMemBytes, hStream, kernelParams, nullptr);
}

CUresult cuLaunchCooperativeKernelMultiDevice(
    void *launchParamsList, unsigned int numDevices, unsigned int flags) {
  (void)flags;
  if (!launchParamsList || numDevices == 0) return CUDA_ERROR_INVALID_VALUE;
  // VGRE is single-device emulation; launch only on device 0.
  // The launchParamsList is an array of CUDA_LAUNCH_PARAMS structs.
  // For CPU emulation we ignore the multi-device aspect and launch sequentially.
  struct CudaLaunchParams {
    void *func;
    unsigned int gridDimX, gridDimY, gridDimZ;
    unsigned int blockDimX, blockDimY, blockDimZ;
    unsigned int sharedMemBytes;
    void *hStream;
    void **kernelParams;
  };
  auto *params = static_cast<CudaLaunchParams*>(launchParamsList);
  for (unsigned int i = 0; i < numDevices; ++i) {
    CUresult r = cuLaunchCooperativeKernel(
        reinterpret_cast<CUfunction>(params[i].func),
        params[i].gridDimX, params[i].gridDimY, params[i].gridDimZ,
        params[i].blockDimX, params[i].blockDimY, params[i].blockDimZ,
        params[i].sharedMemBytes,
        reinterpret_cast<CUstream>(params[i].hStream),
        params[i].kernelParams);
    if (r != CUDA_SUCCESS) return r;
  }
  return CUDA_SUCCESS;
}

// ── cuLaunchKernelEx ──────────────────────────────────────────────────────────
// Extended kernel launch with a config struct (CUDA 11.3+).
// CUlaunchConfig extends cuLaunchKernel with cluster dims and attributes;
// in VGRE's CPU model we ignore cluster/attribute extensions and delegate
// to the standard cuLaunchKernel path.
struct CUlaunchConfig {
    unsigned int gridDimX;
    unsigned int gridDimY;
    unsigned int gridDimZ;
    unsigned int blockDimX;
    unsigned int blockDimY;
    unsigned int blockDimZ;
    unsigned int sharedMemBytes;
    CUstream     hStream;
    void*        attrs;         // CUlaunchAttribute array — ignored in CPU model
    unsigned int numAttrs;
};

// CUlaunchAttribute ABI (CUDA 12): { id(4); pad(4); value-union(64) } = 72 bytes.
// We only read the cluster-dimension attribute (id == 4) at value offset 8. The
// parse is read-only and sanity-checked; anything unexpected makes us ignore the
// attributes and launch normally — so this is never worse than the prior behavior
// (which ignored cluster dims entirely).
extern "C++" {
namespace {
struct VgreLaunchAttribute {
    int  id;            // CUlaunchAttributeID
    char pad[4];
    union {
        unsigned char raw[64];
        struct { unsigned x, y, z; } clusterDim;
    } value;
};
constexpr int kClusterDimAttrId = 4;   // CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION

// Returns the cluster shape if a sane cluster-dimension attribute is present,
// else {0,0,0} (meaning "no cluster").
vgre::dim3 parseClusterDim(const void* attrs, unsigned numAttrs) {
    if (!attrs || numAttrs == 0 || numAttrs > 32) return vgre::dim3(0, 0, 0);
    const auto* a = static_cast<const VgreLaunchAttribute*>(attrs);
    for (unsigned i = 0; i < numAttrs; ++i) {
        if (a[i].id != kClusterDimAttrId) continue;
        unsigned x = a[i].value.clusterDim.x;
        unsigned y = a[i].value.clusterDim.y;
        unsigned z = a[i].value.clusterDim.z;
        // Portable cluster sizes are small; reject anything implausible.
        if (x >= 1 && y >= 1 && z >= 1 && x <= 32 && y <= 32 && z <= 32 &&
            (uint64_t)x * y * z <= 32)
            return vgre::dim3(x, y, z);
        break;
    }
    return vgre::dim3(0, 0, 0);
}
} // namespace
} // extern "C++"

CUresult cuLaunchKernelEx(const CUlaunchConfig *config, CUfunction f,
                          void **kernelParams, void **extra) {
    if (!config) return CUDA_ERROR_INVALID_VALUE;
    if (f == 0) return CUDA_ERROR_INVALID_HANDLE;

    // Hopper thread-block clusters (P3-6): if a cluster-dimension attribute is
    // present, route to the clustered execution path (cluster barrier + DSMEM).
    vgre::dim3 cluster = parseClusterDim(config->attrs, config->numAttrs);
    if (cluster.total() > 1) {
        vgre::dim3 grid(config->gridDimX, config->gridDimY, config->gridDimZ);
        vgre::dim3 block(config->blockDimX, config->blockDimY, config->blockDimZ);
        auto r = vgre::core::RuntimeEngine::instance().launchClusteredKernel(
            static_cast<vgre::KernelId>(f), grid, block, cluster,
            kernelParams, config->sharedMemBytes, config->hStream);
        return (r == vgre::VGREResult::SUCCESS) ? CUDA_SUCCESS : CUDA_ERROR_UNKNOWN;
    }

    return cuLaunchKernel(f,
        config->gridDimX, config->gridDimY, config->gridDimZ,
        config->blockDimX, config->blockDimY, config->blockDimZ,
        config->sharedMemBytes, config->hStream,
        kernelParams, extra);
}

// ── cuModuleLoadFatBinary ─────────────────────────────────────────────────────
CUresult cuModuleLoadFatBinary(CUmodule *module, const void *fatCubin) {
    return cuModuleLoadData(module, fatCubin);
}

// ── cuLink* ───────────────────────────────────────────────────────────────────
// Collects modules' PTX and links it into one module, whose text is the "cubin" that
// cuModuleLoadData takes.

struct CUlinkStateImpl {
    std::vector<std::string> modules;
    std::string linked;
    JitOptions log;
};

CUresult cuLinkCreate(unsigned int numOptions, int *options, void **optionValues,
                      CUlinkState *stateOut) {
  VGRE_HOST_ACCESS();
    if (!stateOut) return CUDA_ERROR_INVALID_VALUE;
    auto *state = new CUlinkStateImpl();
    state->log = JitOptions(numOptions, options, optionValues);
    *stateOut = reinterpret_cast<CUlinkState>(state);
    return CUDA_SUCCESS;
}

CUresult cuLinkCreate_v2(unsigned int numOptions, int *options, void **optionValues,
                         CUlinkState *stateOut) {
  VGRE_HOST_ACCESS();
    return cuLinkCreate(numOptions, options, optionValues, stateOut);
}

CUresult cuLinkAddData(CUlinkState state, int type, void *data, size_t size,
                       const char *name, unsigned int numOptions,
                       int *options, void **optionValues) {
  VGRE_HOST_ACCESS();
    if (!state || !data || size == 0) return CUDA_ERROR_INVALID_VALUE;
    auto *link = reinterpret_cast<CUlinkStateImpl *>(state);
    std::vector<std::string> found;
    const std::string from = name ? std::string("'") + name + "'" : "the input";
    const CUresult r = linkInput(type, static_cast<const uint8_t *>(data), size, found);
    JitOptions own(numOptions, options, optionValues);
    JitOptions &log = numOptions ? own : link->log;
    if (r != CUDA_SUCCESS)
        return log.done(r, r == CUDA_ERROR_NOT_SUPPORTED ? "cannot link inputs of type " + std::to_string(type)
                                                        : from + " holds no PTX that can be linked");
    for (std::string &m : found) {
        std::string why;
        if (isPtxText(m) && !vgre::debug::PtxModule::load(m, &why)) return log.done(CUDA_ERROR_INVALID_PTX, from + ": " + why);
        link->modules.push_back(std::move(m));
    }
    return CUDA_SUCCESS;
}

CUresult cuLinkAddData_v2(CUlinkState state, int type, void *data, size_t size,
                          const char *name, unsigned int numOptions,
                          int *options, void **optionValues) {
  VGRE_HOST_ACCESS();
    return cuLinkAddData(state, type, data, size, name, numOptions, options, optionValues);
}

CUresult cuLinkAddFile(CUlinkState state, int type, const char *path,
                       unsigned int numOptions, int *options,
                       void **optionValues) {
  VGRE_HOST_ACCESS();
    if (!state || !path) return CUDA_ERROR_INVALID_VALUE;
    std::string content;
    if (!readFile(path, content)) return CUDA_ERROR_FILE_NOT_FOUND;
    if (content.empty()) return CUDA_ERROR_INVALID_IMAGE;
    return cuLinkAddData(state, type, &content[0], content.size(), path, numOptions, options, optionValues);
}

CUresult cuLinkAddFile_v2(CUlinkState state, int type, const char *path,
                          unsigned int numOptions, int *options, void **optionValues) {
  VGRE_HOST_ACCESS();
    return cuLinkAddFile(state, type, path, numOptions, options, optionValues);
}

CUresult cuLinkComplete(CUlinkState state, void **cubinOut, size_t *sizeOut) {
  VGRE_HOST_ACCESS();
    if (!state || !cubinOut || !sizeOut) return CUDA_ERROR_INVALID_VALUE;
    auto *link = reinterpret_cast<CUlinkStateImpl *>(state);
    *cubinOut = nullptr;
    *sizeOut = 0;
    if (link->modules.empty()) return link->log.done(CUDA_SUCCESS);
    std::string why;
    if (!vgre::debug::PtxModule::link(link->modules, link->linked, why)) return link->log.done(CUDA_ERROR_INVALID_IMAGE, why);
    *cubinOut = &link->linked[0];        // the link state's, NUL-terminated: gone with cuLinkDestroy
    *sizeOut = link->linked.size() + 1;
    return link->log.done(CUDA_SUCCESS);
}

CUresult cuLinkDestroy(CUlinkState state) {
  VGRE_HOST_ACCESS();
    if (!state) return CUDA_ERROR_INVALID_VALUE;
    delete reinterpret_cast<CUlinkStateImpl*>(state);
    return CUDA_SUCCESS;
}

// ── cuModuleGetLoadingMode ────────────────────────────────────────────────────
// Returns the current module loading mode (EAGER or LAZY).
// VGRE compiles kernels eagerly at registration time.
CUresult cuModuleGetLoadingMode(int *mode) {
    if (!mode) return CUDA_ERROR_INVALID_VALUE;
    *mode = 0; // CU_MODULE_EAGER_LOADING = 0
    return CUDA_SUCCESS;
}

} // extern "C"
