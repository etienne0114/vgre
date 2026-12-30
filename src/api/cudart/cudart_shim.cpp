/**
 * VGRE CUDART Shim
 *
 * This file is compiled into libvgre_cudart.so, an LD_PRELOAD library
 * designed to intercept standard CUDA Runtime API calls from frameworks
 * like PyTorch/TensorFlow, routing them to the VGRE Engine.
 */

#include "vgre/core/device_residency.h"
#include "vgre/api/cuda_interceptor.h"
#include "vgre/api/fatbinary_utils.h"
#include "vgre/debug/ptx_module.h"
#include "vgre/common/logger.h"
#include "vgre/common/platform.h"
#include "vgre/common/elf_reader.h"
#include "vgre/core/memory_manager.h"
#include "vgre/core/runtime_engine.h"
#include "vgre/compiler/kernel_parser.h"
#include "../../compiler/sass/sass_decoder.h"
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <regex>
#include <algorithm>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

// To avoid name conflicts, we define exactly the symbols frameworks need.

using namespace vgre::api;

struct uint3 {
  unsigned int x, y, z;
};

struct dim3 {
  unsigned int x, y, z;
};

// ── Global Kernel Registry ─────────────────────────────────────────────────
// Robust registry for tracking fatbinary modules and their associated kernels

using namespace vgre::common;

using namespace vgre::fatbin;

// Sentinel stored as module source when the image is raw LLVM bitcode.
// The actual bytes are stored separately in CUDAModuleRegistry::moduleBitcode_.
static constexpr const char kLLVMBCMarker[] = "__llvm_bitcode__";

static std::string extractPTXFromImage(const void *image, size_t sizeHint = 0) {
  if (!image)
    return "";

  const uint32_t ELF_MAGIC = 0x464c457f;
  const uint32_t *header = reinterpret_cast<const uint32_t *>(image);
  const uint8_t  *bytes  = reinterpret_cast<const uint8_t *>(image);
  const char     *data   = reinterpret_cast<const char *>(image);
  size_t scanSize = sizeHint > 0 ? sizeHint : 2 * 1024 * 1024;

  // ── 0. LLVM bitcode: magic 'B' 'C' (0x42 0x43) ──────────────────────────
  // Return the sentinel — raw bytes are stored by registerModuleData separately.
  if (bytes[0] == 0x42 && bytes[1] == 0x43) {
    VGRE_LOG_INFO("CUDART", "Detected LLVM bitcode (.bc) module");
    return kLLVMBCMarker;
  }

  // ── 1. ELF container (.cubin or thin ELF with PTX sections) ─────────────
  if (header[0] == ELF_MAGIC) {
    VGRE_LOG_INFO("CUDART", "Parsing ELF/cubin container...");
    ELFReader reader(image, scanSize);
    size_t sSize = 0;
    const char* ptx = reader.getSectionData(".nv_ptx", sSize);
    if (ptx) return std::string(ptx, sSize);
    const char* bc = reader.getSectionData(".nv_bitcode", sSize);
    if (bc) return std::string(bc, sSize);
    // ELF is SASS-only if no PTX section — attempt SASS decode before giving up
    VGRE_LOG_WARN("CUDART", "ELF/cubin has no .nv_ptx section — attempting SASS decode");
    {
        std::string decoded = vgre::sass::decodeSassToPtx(
            reinterpret_cast<const uint8_t*>(image), scanSize);
        if (!decoded.empty()) {
            VGRE_LOG_INFO("CUDART", "SASS decode produced " +
                          std::to_string(decoded.size()) + " bytes of PTX");
            return decoded;
        }
    }
    VGRE_LOG_WARN("CUDART", "SASS decode failed — SASS-only binary unsupported");
    return kSassOnlyMarker;
  }

  // ── 2. Fat binary, or the wrapper nvcc puts around one ──────────────────
  // Its size is known, so nothing beyond it is read.
  if (header[0] == kWrapper || header[0] == kMagic || header[0] == kMagicOld) {
    const void *container = header[0] == kWrapper ? wrappedContainer(image) : image;
    if (!container) return "";
    size_t available = containerSize(container);
    if (container == image && sizeHint > 0) available = std::min(available, sizeHint);
    return fatBinaryCode(container, available, vgre::sass::decodeSassToPtx);
  }
  if (sizeHint == 0) scanSize = strnlen(data, scanSize);   // text ends at its terminator

  // ── 3. Fallback: linear scan for PTX signature (.version + .target) ──────
  for (size_t i = 0; i + 64 < scanSize; ++i) {
    if (data[i] == '.' && std::strncmp(&data[i], ".version", 8) == 0) {
      bool foundTarget = false;
      for (size_t j = i + 8; j < i + 1024 && j + 8 < scanSize; ++j) {
        if (data[j] == '.' && std::strncmp(&data[j], ".target", 7) == 0) {
          foundTarget = true;
          break;
        }
      }
      if (foundTarget) {
        return std::string(&data[i]);
      }
    }
  }

  // ── 4. CUDA/HIP C++ kernel source (VGRE extension) ───────────────────────
  // Plain text containing a __global__ definition: accepted so that
  // cuModuleLoadData / hipModuleLoadData can take kernel source directly and
  // cuModuleGetFunction JIT-compiles it through the standard pipeline.
  {
    size_t textLen = strnlen(data, scanSize);
    if (textLen >= 16) {
      std::string text(data, textLen);
      if (text.find("__global__") != std::string::npos) {
        VGRE_LOG_INFO("CUDART", "Detected CUDA/HIP C++ kernel source module");
        return text;
      }
    }
  }
  return "";
}

class CUDAModuleRegistry {
public:
  static CUDAModuleRegistry &instance() {
    static CUDAModuleRegistry inst;
    return inst;
  }

  ~CUDAModuleRegistry() {
    // Do not acquire mutex in destructor to avoid deadlock during static destruction
    // At this point, no other threads should be accessing the registry
    // The test calls vgre_unregister_module_data explicitly to clean up resources
    // Any remaining device memory will be reclaimed by the OS
    modules_.clear();
    moduleSources_.clear();
    moduleBitcode_.clear();
    hostToName_.clear();
    hostToModule_.clear();
    nameToHost_.clear();
    hostVariables_.clear();
    moduleNamedVariables_.clear();
    moduleTextureRefs_.clear();
    launchBoundsMap_.clear();
  }

  void **registerFatBinary(void *fatCubin) {
    if (!fatCubin) {
      return nullptr;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    auto handle = new ModuleHandleWrapper{nextModuleId_++, fatCubin};

    // Its code is extracted when a kernel is first looked up: a framework registers hundreds
    // of modules when it is loaded and uses few of them.
    modules_[handle] = {};
    return reinterpret_cast<void **>(handle);
  }

  void *registerModuleData(const void *data, size_t size) {
    if (!data || size == 0) {
      return nullptr;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    auto handle = new ModuleHandleWrapper{nextModuleId_++, const_cast<void*>(data)};

    // Attempt to extract PTX text from raw data
    std::string extractedSource = extractPTXFromImage(data, size);

    modules_[handle] = {};

    // LLVM bitcode: store the raw bytes alongside the sentinel source string
    // so cuModuleGetFunction can retrieve and JIT them directly (Track N).
    if (extractedSource == kLLVMBCMarker) {
      const uint8_t *bc = static_cast<const uint8_t *>(data);
      moduleBitcode_[handle] = std::vector<uint8_t>(bc, bc + size);
    }

    link(handle, extractedSource);

    // A cubin names its variables in its symbol table.
    ELFReader reader(data, size);
    if (reader.isValid())
      for (const auto &sym : reader.getGlobalSymbols())
        if (!moduleNamedVariables_[handle].count(sym.name))
          if (void *memory = zeroed(sym.size)) moduleNamedVariables_[handle][sym.name] = {memory, sym.size};

    return handle;
  }

  std::string lookupModuleSource(void *handlePtr) {
    std::lock_guard<std::mutex> lock(mutex_);
    return *moduleSource(reinterpret_cast<ModuleHandleWrapper *>(handlePtr));
  }

  // Returns the raw LLVM bitcode bytes for a module registered with BC image data.
  // Returns nullptr/0 if the module was not loaded from bitcode.
  const std::vector<uint8_t> *lookupModuleBitcode(void *handlePtr) const {
    if (!handlePtr) return nullptr;
    auto *handle = reinterpret_cast<const ModuleHandleWrapper *>(handlePtr);
    auto it = moduleBitcode_.find(const_cast<ModuleHandleWrapper *>(handle));
    return (it != moduleBitcode_.end()) ? &it->second : nullptr;
  }

  bool unregisterModule(void *handlePtr) {
    if (!handlePtr) return false;
    std::vector<void *> varsToFree;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      auto *handle = reinterpret_cast<ModuleHandleWrapper *>(handlePtr);
      if (modules_.find(handle) == modules_.end()) {
        return false;
      }
      
      for (const auto &funcPtr : modules_[handle]) {
        auto nit = hostToName_.find(funcPtr);
        if (nit != hostToName_.end()) {
          nameToHost_.erase(nit->second);
          hostToName_.erase(nit);
        }
        hostToModule_.erase(funcPtr);
      }
      for (auto vit = hostVariables_.begin(); vit != hostVariables_.end();) {
        if (vit->second.module != handle) { ++vit; continue; }
        if (vit->second.owned) varsToFree.push_back(vit->second.memory);
        vit = hostVariables_.erase(vit);
      }

      // Also free named variables
      auto nvIt = moduleNamedVariables_.find(handle);
      if (nvIt != moduleNamedVariables_.end()) {
        for (auto &pair : nvIt->second) {
          varsToFree.push_back(pair.second.ptr);
        }
        moduleNamedVariables_.erase(nvIt);
      }

      modules_.erase(handle);
      moduleSources_.erase(handle);
      modulePtx_.erase(handle);
      moduleBitcode_.erase(handle);
      delete handle;
    }
    for (void *ptr : varsToFree) {
      vgre::api::CUDAInterceptor::instance().free(ptr);
    }
    return true;
  }

  void unregisterFatBinary(void **handlePtr) {
    unregisterModule(handlePtr);
  }

  void registerFunction(void **handlePtr, const void *hostFun,
                        const char *deviceName) {
    if (!hostFun) {
      return;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    std::string name =
        deviceName ? deviceName
                   : ("vgre_auto_kernel_" + std::to_string(nextFunctionId_++));
    hostToName_[hostFun] = name;
    nameToHost_[name] = hostFun;

    if (handlePtr) {
      auto *handle = reinterpret_cast<ModuleHandleWrapper *>(handlePtr);
      if (modules_.find(handle) != modules_.end()) {
        modules_[handle].push_back(hostFun);
        hostToModule_[hostFun] = handle;
      }
    }
  }

  std::string lookupKernelName(const void *hostFun) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = hostToName_.find(hostFun);
    if (it != hostToName_.end())
      return it->second;
    return "";
  }

  std::shared_ptr<const std::string> lookupKernelSource(const void *hostFun) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = hostToModule_.find(hostFun);
    return moduleSource(it == hostToModule_.end() ? nullptr : it->second);
  }

  const void *lookupHostFunction(const std::string& name) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = nameToHost_.find(name);
    if (it != nameToHost_.end())
      return it->second;
    return nullptr;
  }

  // A `__device__` / `__constant__` variable: the host's stand-in for it and its name in the module.
  void registerVariable(void **handlePtr, const void *hostVar, const char *deviceName, size_t size) {
    if (!hostVar || size == 0) return;
    std::lock_guard<std::mutex> lock(mutex_);
    auto *owner = reinterpret_cast<ModuleHandleWrapper *>(handlePtr);
    if (modules_.find(owner) == modules_.end()) owner = nullptr;
    HostVariable &v = hostVariables_[hostVar];
    if (v.size) return;
    v.module = owner;
    v.name = deviceName ? deviceName : "";
    v.size = size;
  }

  // Its device memory, found or made at the first call: where the module's kernels see it.
  void *lookupVariable(const void *hostVar, size_t *size = nullptr) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = hostVariables_.find(hostVar);
    if (it == hostVariables_.end()) return nullptr;
    HostVariable &v = it->second;
    if (!v.memory) {
      if (v.module) {
        moduleSource(v.module);
        auto &named = moduleNamedVariables_[v.module];
        auto nit = named.find(v.name);
        if (nit != named.end() && nit->second.size >= v.size) v.memory = nit->second.ptr;
      }
      if (!v.memory) {   // no kernel of the module uses it
        v.memory = zeroed(v.size);
        v.owned = v.memory != nullptr;
      }
    }
    if (size) *size = v.size;
    return v.memory;
  }

  void *lookupVariableByName(void *handlePtr, const char *name, size_t *size) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto *handle = reinterpret_cast<ModuleHandleWrapper *>(handlePtr);
    auto it = moduleNamedVariables_.find(handle);
    if (it != moduleNamedVariables_.end()) {
      auto vit = it->second.find(name);
      if (vit != it->second.end()) {
        if (size) *size = vit->second.size;
        return vit->second.ptr;
      }
    }
    return nullptr;
  }

  void registerTextureRef(void *handlePtr, const char *name, void *texRef) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto *handle = reinterpret_cast<ModuleHandleWrapper *>(handlePtr);
    moduleTextureRefs_[handle][name] = texRef;
    VGRE_LOG_INFO("CUDART", "Registered texture reference '" + std::string(name) + "' for module " + std::to_string(handle->id));
  }

  void *lookupTextureRef(void *handlePtr, const char *name) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto *handle = reinterpret_cast<ModuleHandleWrapper *>(handlePtr);
    auto it = moduleTextureRefs_.find(handle);
    if (it != moduleTextureRefs_.end()) {
      auto tit = it->second.find(name);
      if (tit != it->second.end()) {
        return tit->second;
      }
    }
    return nullptr;
  }

private:
  struct ModuleHandleWrapper {
    uint64_t id;
    void *fatCubin;
  };

  struct VariableMetadata {
    void *ptr;
    size_t size;
  };

  struct HostVariable {
    ModuleHandleWrapper *module = nullptr;
    std::string name;
    size_t size = 0;
    void *memory = nullptr;
    bool owned = false;   // by this entry, not by the module
  };

  static void *zeroed(size_t size) {
    void *memory = nullptr;
    auto &api = vgre::api::CUDAInterceptor::instance();
    if (api.malloc(&memory, size) != cudaSuccess || !memory) return nullptr;
    api.memset(memory, 0, size);
    return memory;
  }

  // Keeps the module's code and gives every variable it defines device memory with its
  // initial value, which is where its kernels then find it. Under mutex_.
  void link(ModuleHandleWrapper *handle, std::string code) {
    if (code.find(".version") != std::string::npos && code.find(".target") != std::string::npos) {
      // Two modules can have the same text; each has variables of its own all the same.
      const auto declares = [&code](const char *space) { return code.find(space) != std::string::npos; };
      if (declares(".global") || declares(".const")) code += "\n// module " + std::to_string(handle->id) + "\n";
      std::string why;
      if (auto ptx = vgre::debug::PtxModule::load(code, &why)) {
        for (const auto &v : ptx->variables()) {
          if (v->external) continue;
          void *memory = zeroed(v->size);
          if (memory && ptx->bind(v->name, memory, v->size)) moduleNamedVariables_[handle][v->name] = {memory, v->size};
        }
        modulePtx_[handle] = std::move(ptx);
      } else VGRE_LOG_WARN("CUDART", "module " + std::to_string(handle->id) + ": " + why);
    }
    moduleSources_[handle] = std::make_shared<const std::string>(std::move(code));
  }

  // The module's code, extracted at the first call; empty for an unknown module. Under mutex_.
  std::shared_ptr<const std::string> moduleSource(ModuleHandleWrapper *handle) {
    static const auto none = std::make_shared<const std::string>();
    if (modules_.find(handle) == modules_.end()) return none;
    if (!moduleSources_[handle]) link(handle, extractPTXFromImage(handle->fatCubin));
    return moduleSources_[handle];
  }

  std::mutex mutex_;
  uint64_t nextModuleId_ = 1;
  uint64_t nextFunctionId_ = 1;

  std::unordered_map<ModuleHandleWrapper *, std::vector<const void *>> modules_;
  std::unordered_map<ModuleHandleWrapper *, std::shared_ptr<const std::string>> moduleSources_;
  // Raw bitcode bytes for modules loaded via cuModuleLoadData with LLVM BC blobs (Track N).
  std::unordered_map<ModuleHandleWrapper *, std::vector<uint8_t>> moduleBitcode_;
  std::unordered_map<const void *, std::string> hostToName_;
  std::unordered_map<const void *, ModuleHandleWrapper *> hostToModule_;
  std::unordered_map<std::string, const void *> nameToHost_;
  std::unordered_map<const void *, HostVariable> hostVariables_;
  std::unordered_map<ModuleHandleWrapper *, std::shared_ptr<vgre::debug::PtxModule>> modulePtx_;   // its variables' addresses
  std::unordered_map<ModuleHandleWrapper *, std::unordered_map<std::string, VariableMetadata>> moduleNamedVariables_;
  std::unordered_map<ModuleHandleWrapper *, std::unordered_map<std::string, void *>> moduleTextureRefs_;

  struct LaunchBoundsMeta {
    int maxThreadsPerBlock;
    vgre::dim3 blockDim;
    vgre::dim3 gridDim;
  };
  std::unordered_map<std::string, LaunchBoundsMeta> launchBoundsMap_;

public:
  void registerLaunchBounds(const char* deviceFunName, int maxThreads,
                            vgre::dim3 bDim, vgre::dim3 gDim) {
    if (!deviceFunName) return;
    std::lock_guard<std::mutex> lock(mutex_);
    launchBoundsMap_[deviceFunName] = {maxThreads, bDim, gDim};
  }
  bool getLaunchBounds(const std::string& name, int& maxThreads) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = launchBoundsMap_.find(name);
    if (it == launchBoundsMap_.end()) return false;
    maxThreads = it->second.maxThreadsPerBlock;
    return true;
  }
};

extern "C" const void *vgre_lookup_host_function_by_name(const char *name) {
  return CUDAModuleRegistry::instance().lookupHostFunction(name ? name : "");
}

extern "C" void *vgre_lookup_symbol(void *handle, const char *name, size_t *size) {
  return CUDAModuleRegistry::instance().lookupVariableByName(handle, name, size);
}

extern "C" bool vgre_unregister_module_data(void *handle) {
  if (!handle) return false;
  return CUDAModuleRegistry::instance().unregisterModule(handle);
}

extern "C" void *vgre_register_module_data(const void *data, size_t size) {
  return CUDAModuleRegistry::instance().registerModuleData(data, size);
}

extern "C" void vgre_register_texture_ref(void *handle, const char *name, void *texRef) {
  CUDAModuleRegistry::instance().registerTextureRef(handle, name, texRef);
}

extern "C" void *vgre_lookup_texture_ref(void *handle, const char *name) {
  return CUDAModuleRegistry::instance().lookupTextureRef(handle, name);
}

extern "C" const std::vector<uint8_t> *vgre_get_module_bitcode(void *handle) {
  return CUDAModuleRegistry::instance().lookupModuleBitcode(handle);
}

// VGRE extension: load a raw LLVM bitcode blob as a CUmodule.
// Unlike cuModuleLoadData, this API accepts an explicit byte count so the
// bitcode can be stored correctly (raw LLVM bitcode is not self-delimiting).
// Returns a module handle cast to int* on success, NULL on failure.
extern "C" void *vgre_cuModuleLoadBitcode(const void *bc, size_t bc_size) {
  if (!bc || bc_size < 4) return nullptr;
  const uint8_t *bytes = static_cast<const uint8_t *>(bc);
  if (bytes[0] != 0x42 || bytes[1] != 0x43) return nullptr;
  return CUDAModuleRegistry::instance().registerModuleData(bc, bc_size);
}

extern "C" const char *vgre_get_module_source(void *handle) {
  static thread_local std::string* s_source_ptr = nullptr;
  if (!s_source_ptr) s_source_ptr = new std::string();
  
  *s_source_ptr = CUDAModuleRegistry::instance().lookupModuleSource(handle);
  return s_source_ptr->empty() ? nullptr : s_source_ptr->c_str();
}


// ── Kernel Registration & Launch ───────────────────────────────────────────

extern "C" {

VGRE_PUBLIC_API
void **__cudaRegisterFatBinary(void *fatCubin) {
  return CUDAModuleRegistry::instance().registerFatBinary(fatCubin);
}

// Everything was registered as it was announced, so the end of a module's list and the
// initialization of its managed variables have nothing left to do.
VGRE_PUBLIC_API
void __cudaRegisterFatBinaryEnd(void **fatCubinHandle) { (void)fatCubinHandle; }

VGRE_PUBLIC_API
char __cudaInitModule(void **fatCubinHandle) { return fatCubinHandle != nullptr; }

VGRE_PUBLIC_API
void __cudaUnregisterFatBinary(void **fatCubinHandle) {
  CUDAModuleRegistry::instance().unregisterFatBinary(fatCubinHandle);
}

void __cudaRegisterFunction(void **fatCubinHandle, const char *hostFun,
                            char *deviceFun, const char *deviceName,
                            int thread_limit, uint3 *tid, uint3 *bid,
                            dim3 *bDim, dim3 *gDim, int *wSize) {
  // Register kernel with execution configuration metadata.
  // thread_limit, bDim, gDim inform the executor's block/grid dimension caps;
  // they are passed through to CUDAModuleRegistry for optional advisory use.
  CUDAModuleRegistry::instance().registerFunction(fatCubinHandle, hostFun,
                                                  deviceName);
  // Store advisory launch bounds: if thread_limit > 0, record as the per-block
  // thread cap (mirrors __launch_bounds__).  Kernels that exceed this are still
  // executed — VGRE does not enforce a hard limit — but the profiler can use the
  // values to warn about sub-optimal occupancy.
  if (thread_limit > 0 && deviceFun && *deviceFun) {
    CUDAModuleRegistry::instance().registerLaunchBounds(
        deviceFun,
        thread_limit,
        bDim ? vgre::dim3(bDim->x, bDim->y, bDim->z) : vgre::dim3(0,0,0),
        gDim ? vgre::dim3(gDim->x, gDim->y, gDim->z) : vgre::dim3(0,0,0));
  }
  (void)tid; (void)bid; (void)wSize; // Thread/block IDs are per-launch, not per-register
}

void __cudaRegisterVar(void **fatCubinHandle, char *hostVar,
                       char *deviceAddress, const char *deviceName, int ext,
                       size_t size, int constant, int global) {
  (void)deviceAddress;
  (void)ext;
  (void)constant;
  (void)global;
  CUDAModuleRegistry::instance().registerVariable(fatCubinHandle, hostVar, deviceName, size);
}

cudaError_t cudaGetSymbolAddress(void **devPtr, const void *symbol) {
  if (!devPtr || !symbol) {
    return cudaErrorInvalidValue;
  }
  *devPtr = CUDAModuleRegistry::instance().lookupVariable(symbol);
  if (!*devPtr)
    return cudaErrorInvalidSymbol;
  return cudaSuccess;
}

VGRE_PUBLIC_API
cudaError_t cudaGetSymbolSize(size_t *size, const void *symbol) {
  VGRE_HOST_ARGS(size);
  if (!size || !symbol) return cudaErrorInvalidValue;
  return CUDAModuleRegistry::instance().lookupVariable(symbol, size) ? cudaSuccess : cudaErrorInvalidSymbol;
}

cudaError_t cudaMemcpyToSymbol(const void *symbol, const void *src, size_t count,
                               size_t offset, cudaMemcpyKind_t kind) {
  VGRE_HOST_ACCESS();
  if (!symbol || !src || count == 0) {
    return cudaErrorInvalidValue;
  }
  size_t size = 0;
  void *devPtr = CUDAModuleRegistry::instance().lookupVariable(symbol, &size);
  if (!devPtr)
    return cudaErrorInvalidSymbol;
  if (offset > size || count > size - offset)
    return cudaErrorInvalidValue;
  return vgre::api::CUDAInterceptor::instance().memcpy(
      static_cast<char *>(devPtr) + offset, src, count, kind);
}

cudaError_t cudaMemcpyToSymbolAsync(const void *symbol, const void *src,
                                    size_t count, size_t offset,
                                    cudaMemcpyKind_t kind,
                                    cudaStream_t stream) {
  VGRE_HOST_ACCESS();
  if (!symbol || !src || count == 0) {
    return cudaErrorInvalidValue;
  }
  size_t size = 0;
  void *devPtr = CUDAModuleRegistry::instance().lookupVariable(symbol, &size);
  if (!devPtr)
    return cudaErrorInvalidSymbol;
  if (offset > size || count > size - offset)
    return cudaErrorInvalidValue;
  return vgre::api::CUDAInterceptor::instance().memcpyAsync(
      static_cast<char *>(devPtr) + offset, src, count, kind, stream);
}

cudaError_t cudaMemcpyFromSymbol(void *dst, const void *symbol, size_t count,
                                  size_t offset, cudaMemcpyKind_t kind) {
  VGRE_HOST_ACCESS();
  if (!dst || !symbol || count == 0) {
    return cudaErrorInvalidValue;
  }
  size_t size = 0;
  void *devPtr = CUDAModuleRegistry::instance().lookupVariable(symbol, &size);
  if (!devPtr)
    return cudaErrorInvalidSymbol;
  if (offset > size || count > size - offset)
    return cudaErrorInvalidValue;
  return vgre::api::CUDAInterceptor::instance().memcpy(
      dst, static_cast<char *>(devPtr) + offset, count, kind);
}

cudaError_t cudaMemcpyFromSymbolAsync(void *dst, const void *symbol,
                                      size_t count, size_t offset,
                                      cudaMemcpyKind_t kind,
                                      cudaStream_t stream) {
  VGRE_HOST_ACCESS();
  if (!dst || !symbol || count == 0) {
    return cudaErrorInvalidValue;
  }
  size_t size = 0;
  void *devPtr = CUDAModuleRegistry::instance().lookupVariable(symbol, &size);
  if (!devPtr)
    return cudaErrorInvalidSymbol;
  if (offset > size || count > size - offset)
    return cudaErrorInvalidValue;
  return vgre::api::CUDAInterceptor::instance().memcpyAsync(
      dst, static_cast<char *>(devPtr) + offset, count, kind, stream);
}

VGRE_PUBLIC_API
cudaError_t cudaLaunchKernel(const void *hostFun, dim3 gridDim, dim3 blockDim,
                             void **args, size_t sharedMem,
                             cudaStream_t stream) {
  if (!hostFun || gridDim.x == 0 || blockDim.x == 0) {
    return cudaErrorInvalidValue;
  }
  std::string kernelName =
      CUDAModuleRegistry::instance().lookupKernelName(hostFun);
  const auto kernelSource = CUDAModuleRegistry::instance().lookupKernelSource(hostFun);
  if (kernelName.empty() || kernelSource->empty()) {
    return cudaErrorInvalidDeviceFunction;
  }

  vgre::dim3 vgreGrid(gridDim.x, gridDim.y, gridDim.z);
  vgre::dim3 vgreBlock(blockDim.x, blockDim.y, blockDim.z);

  // Launch via VGRE interceptor using extracted source code.
  return vgre::api::CUDAInterceptor::instance().launchKernel(
      kernelName, *kernelSource, vgreGrid, vgreBlock, args, sharedMem, stream);
}

// What the code nvcc and clang generate for `kernel<<<grid, block, shared, stream>>>(args)` calls:
// push the configuration, then the kernel's host stub pops it and launches. A stack per thread,
// since evaluating the arguments can launch another kernel.
extern "C++" {
struct CallConfiguration {
  dim3 grid, block;
  size_t shared;
  cudaStream_t stream;
};
static std::vector<CallConfiguration> &callConfigurations() {
  static thread_local std::vector<CallConfiguration> stack;
  return stack;
}
} // extern "C++"

VGRE_PUBLIC_API
cudaError_t __cudaPushCallConfiguration(dim3 gridDim, dim3 blockDim, size_t sharedMem,
                                        cudaStream_t stream) {
  callConfigurations().push_back({gridDim, blockDim, sharedMem, stream});
  return cudaSuccess;
}

VGRE_PUBLIC_API
cudaError_t __cudaPopCallConfiguration(dim3 *gridDim, dim3 *blockDim, size_t *sharedMem,
                                       void *stream) {
  auto &stack = callConfigurations();
  if (stack.empty()) return cudaErrorMissingConfiguration;
  const CallConfiguration c = stack.back();
  stack.pop_back();
  if (gridDim) *gridDim = c.grid;
  if (blockDim) *blockDim = c.block;
  if (sharedMem) *sharedMem = c.shared;
  if (stream) std::memcpy(stream, &c.stream, sizeof(c.stream));
  return cudaSuccess;
}

// A kernel handle is the kernel's host stub, which cudaLaunchKernel takes too.
VGRE_PUBLIC_API
cudaError_t cudaGetKernel(const void **kernelPtr, const void *entryFuncAddr) {
  if (!kernelPtr || !entryFuncAddr) return cudaErrorInvalidValue;
  if (CUDAModuleRegistry::instance().lookupKernelName(entryFuncAddr).empty())
    return cudaErrorInvalidDeviceFunction;
  *kernelPtr = entryFuncAddr;
  return cudaSuccess;
}

VGRE_PUBLIC_API
cudaError_t __cudaGetKernel(const void **kernelPtr, const void *entryFuncAddr) {
  return cudaGetKernel(kernelPtr, entryFuncAddr);
}

VGRE_PUBLIC_API
cudaError_t __cudaLaunchKernel(const void *kernel, dim3 gridDim, dim3 blockDim, void **args,
                               size_t sharedMem, cudaStream_t stream) {
  return cudaLaunchKernel(kernel, gridDim, blockDim, args, sharedMem, stream);
}

// The same calls from code built with -DCUDA_API_PER_THREAD_DEFAULT_STREAM.
VGRE_PUBLIC_API
cudaError_t cudaLaunchKernel_ptsz(const void *hostFun, dim3 gridDim, dim3 blockDim, void **args,
                                  size_t sharedMem, cudaStream_t stream) {
  return cudaLaunchKernel(hostFun, gridDim, blockDim, args, sharedMem, stream);
}

VGRE_PUBLIC_API
cudaError_t __cudaLaunchKernel_ptsz(const void *kernel, dim3 gridDim, dim3 blockDim, void **args,
                                    size_t sharedMem, cudaStream_t stream) {
  return cudaLaunchKernel(kernel, gridDim, blockDim, args, sharedMem, stream);
}

// ── Memory Pool APIs ──────────────────────────────────────────────────────

using cudaMemPool_t = uint64_t;

// Shared default pool handle for cudaMallocAsync / cudaFreeAsync
static uint64_t& getDefaultPoolHandle() {
  static uint64_t handle = 0;
  return handle;
}

cudaError_t cudaMallocAsync(void **devPtr, size_t size, cudaStream_t stream) {
  (void)stream; // Pool alloc is synchronous, submitted to stream context
  if (!devPtr) return cudaErrorInvalidValue;

  uint64_t& defaultPool = getDefaultPoolHandle();
  if (defaultPool == 0) {
    auto r = vgre::core::MemoryManager::instance().createPool(defaultPool);
    if (r != vgre::VGREResult::SUCCESS) return cudaErrorMemoryAllocation;
  }

  void *handle = nullptr;
  auto r = vgre::core::MemoryManager::instance().allocateFromPool(
      defaultPool, size, handle);
  if (r != vgre::VGREResult::SUCCESS) return cudaErrorMemoryAllocation;
  *devPtr = handle;
  return cudaSuccess;
}

cudaError_t cudaFreeAsync(void *devPtr, cudaStream_t stream) {
  (void)stream;
  if (!devPtr) return cudaSuccess;

  uint64_t& defaultPool = getDefaultPoolHandle();
  if (defaultPool == 0) {
    // Pool was never created — fallback to regular free
    return vgre::api::CUDAInterceptor::instance().free(devPtr);
  }

  auto r = vgre::core::MemoryManager::instance().freeToPool(defaultPool, devPtr);
  if (r != vgre::VGREResult::SUCCESS) {
    // Fallback: regular free
    return vgre::api::CUDAInterceptor::instance().free(devPtr);
  }
  return cudaSuccess;
}

cudaError_t cudaMemPoolCreate(cudaMemPool_t *pool, unsigned int flags) {
  VGRE_HOST_ACCESS();
  (void)flags;
  if (!pool) return cudaErrorInvalidValue;
  auto r = vgre::core::MemoryManager::instance().createPool(*pool);
  return (r == vgre::VGREResult::SUCCESS) ? cudaSuccess : cudaErrorMemoryAllocation;
}

cudaError_t cudaMemPoolDestroy(cudaMemPool_t pool) {
  VGRE_HOST_ACCESS();
  auto r = vgre::core::MemoryManager::instance().destroyPool(pool);
  return (r == vgre::VGREResult::SUCCESS) ? cudaSuccess : cudaErrorInvalidValue;
}

// ── CUDA Graphs API moved to cudart_shim_graph_basic.cpp ─────────────────────
// (graph create/destroy/capture/launch/clone/update + external-semaphore nodes)

using cudaExternalSemaphore_t = uint64_t;

} // extern "C"

// ── Cross-file kernel registry helpers ────────────────────────────────────────
// Exported as plain C++ symbols (not extern "C") so other .cpp files in the
// same shared library can call them without name-mangling issues.

std::string vgre_lookup_kernel_name(const void *hostFn) {
  VGRE_HOST_ACCESS();
  return CUDAModuleRegistry::instance().lookupKernelName(hostFn);
}

std::string vgre_lookup_kernel_source(const void *hostFn) {
  VGRE_HOST_ACCESS();
  return *CUDAModuleRegistry::instance().lookupKernelSource(hostFn);
}
