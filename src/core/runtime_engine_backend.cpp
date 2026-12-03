// RuntimeEngine kernel execution via the from-scratch CUDA-C front-end and the
// interpreter/compiled/native backends.
//
// In a build without LLVM every kernel runs here — this is what lets the whole
// engine API (cudaLaunchKernel, the C++ RuntimeEngine interface, graph and
// cooperative launches that route through launchKernel) run CUDA with no LLVM.
// In every build, raw PTX module kernels (cuModuleLoadData / fat binaries) run
// here on the PTX interpreter.

#include "vgre/core/runtime_engine.h"
#include "vgre/advanced/runtime_profiler.h"
#include <algorithm>  // std::sort/min_element/find_if/... (don't rely on transitive includes)

#include "vgre/common/logger.h"
#include "vgre/compiler/backend/backend_registry.h"
#include "vgre/compiler/backend/execution_backend.h"
#include "vgre/compiler/frontend/codegen.h"
#include "vgre/compiler/frontend/compiled_kernel.h"
#include "vgre/compiler/frontend/native_kernel.h"
#include "vgre/compiler/frontend/parser.h"
#include "vgre/compiler/frontend/ssa_ir.h"
#include "vgre/compiler/frontend/vulkan_kernel.h"
#include "vgre/core/memory_manager.h"

#include <cctype>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <chrono>

namespace vgre {
namespace core {

namespace fe = vgre::compiler::frontend;
namespace be = vgre::compiler::backend;

// A registered backend kernel runs on the fastest tier that accepts it: the
// native x86-64 JIT (real machine code) → the Tier-1 compiled backend (bound
// closures) → the Tier-0 interpreter (shared-memory / __syncthreads path).
struct RuntimeEngine::BackendKernel {
    int numArgs = 0;
    std::unique_ptr<fe::VulkanKernel>     vulkan;     // GPU tier (opt-in); a CPU tier below is always set too
    std::unique_ptr<fe::SsaProgram>       ssa;        // Tier-2 SSA optimizing backend (opt-in)
    std::unique_ptr<fe::NativeKernel>     native;     // native machine-code JIT (fastest default)
    std::unique_ptr<fe::CompiledKernel>   compiled;   // Tier-1
    std::unique_ptr<be::PreparedKernel>   prepared;   // Tier-0 (interpreter)
};

// Process-wide interpreter backend (the Tier-0 fallback), constructed once.
static be::ExecutionBackend *interpBackend() {
    static std::unique_ptr<be::ExecutionBackend> inst = be::makeBackend("interpreter");
    return inst.get();
}

// The native tier is on by default; VGRE_DISABLE_NATIVE=1 forces the compiled tier
// (an escape hatch, e.g. to isolate a regression).
static bool nativeDisabled() {
    const char *e = std::getenv("VGRE_DISABLE_NATIVE");
    return e && e[0] && e[0] != '0';
}

// VGRE_EXEC_BACKEND=ssa opts the Tier-2 SSA optimizing backend to the TOP of the
// ladder (it emits its own register-allocated x86-64 machine code, or runs its
// portable evaluator off-x86-64 — bit-exact either way). Anything it rejects falls
// through to the usual native → compiled → interpreter tiers.
static bool preferSsa() {
    const char *e = std::getenv("VGRE_EXEC_BACKEND");
    return e && (std::string(e) == "ssa");
}

// VGRE_EXEC_BACKEND=interp|interpreter runs only the PTX interpreter (the
// reference oracle); =cp|compiled starts the ladder at the compiled tier
// (skipping both native-code tiers). Unset / "native" / "ssa": full ladder.
static std::string execMode() {
    const char *e = std::getenv("VGRE_EXEC_BACKEND");
    return (e && e[0]) ? std::string(e) : std::string();
}
static bool interpreterOnly() {
    const std::string m = execMode();
    return m == "interp" || m == "interpreter";
}
static bool startAtCompiled() {
    const std::string m = execMode();
    return m == "cp" || m == "compiled";
}
// VGRE_EXEC_BACKEND=vulkan runs kernels on a Vulkan GPU when one is present and
// the kernel is in the GPU subset; every kernel also gets its usual CPU tier,
// which runs any launch the GPU tier declines.
static bool preferVulkan() { return execMode() == "vulkan"; }

bool RuntimeEngine::isPtxModuleSource(const std::string &source) {
    return source.find(".version") != std::string::npos &&
           source.find(".target") != std::string::npos &&
           source.find(".entry") != std::string::npos;
}

// Kernel signature of `.entry <name>( .param … )` in a PTX module: one ArgType +
// byte size per parameter (`.param .align A .b8 name[N]` is an N-byte struct).
bool RuntimeEngine::parsePtxEntrySignature(const std::string &ptx, const std::string &name,
                                           KernelIR &ir) {
    size_t pos = 0;
    while ((pos = ptx.find(".entry", pos)) != std::string::npos) {
        size_t p = pos + 6;
        while (p < ptx.size() && std::isspace((unsigned char)ptx[p])) ++p;
        size_t e = p;
        while (e < ptx.size() && (std::isalnum((unsigned char)ptx[e]) || ptx[e] == '_' || ptx[e] == '$')) ++e;
        if (e - p != name.size() || ptx.compare(p, e - p, name) != 0) { pos = e; continue; }
        const size_t open = ptx.find_first_not_of(" \t\r\n", e);
        ir = KernelIR{};
        ir.name = name;
        ir.source = ptx;
        if (open == std::string::npos || ptx[open] != '(') return true;   // no parameters
        const size_t close = ptx.find(')', open);
        if (close == std::string::npos) return false;
        const std::string list = ptx.substr(open + 1, close - open - 1);
        size_t q = 0;
        while ((q = list.find(".param", q)) != std::string::npos) {
            size_t end = list.find(',', q);
            if (end == std::string::npos) end = list.size();
            const std::string decl = list.substr(q, end - q);
            q = end;
            static const struct { const char *tok; ArgType t; size_t sz; } kTypes[] = {
                {".u64", ArgType::UINT64, 8}, {".s64", ArgType::INT64, 8}, {".b64", ArgType::UINT64, 8},
                {".f64", ArgType::FLOAT64, 8}, {".u32", ArgType::UINT32, 4}, {".s32", ArgType::INT32, 4},
                {".b32", ArgType::UINT32, 4}, {".f32", ArgType::FLOAT32, 4}, {".u16", ArgType::UINT32, 2},
                {".s16", ArgType::INT32, 2}, {".b16", ArgType::UINT32, 2}, {".f16", ArgType::FLOAT16, 2},
                {".u8", ArgType::UINT32, 1}, {".s8", ArgType::INT32, 1}, {".b8", ArgType::UINT32, 1},
            };
            ArgType t = ArgType::UINT32;
            size_t sz = 0;
            for (const auto &k : kTypes) {
                const size_t at = decl.find(k.tok);
                if (at != std::string::npos &&
                    (at + std::strlen(k.tok) >= decl.size() || !std::isdigit((unsigned char)decl[at + std::strlen(k.tok)]))) {
                    t = k.t; sz = k.sz; break;
                }
            }
            if (sz == 0) return false;
            const size_t lb = decl.find('['), rb = decl.find(']');
            if (lb != std::string::npos && rb != std::string::npos && rb > lb) {   // byte array → struct
                const size_t count = (size_t)std::strtoull(decl.c_str() + lb + 1, nullptr, 10);
                if (count == 0) return false;
                t = ArgType::STRUCT;
                sz *= count;
            }
            ir.argTypes.push_back(t);
            ir.argSizes.push_back(sz);
            ir.argTypeNames.push_back(t == ArgType::STRUCT ? "struct" : decl);
        }
        return true;
    }
    return false;
}

std::shared_ptr<RuntimeEngine::BackendKernel>
RuntimeEngine::makeBackendKernel(const std::string &name, const std::string &source) {
    auto bk = std::make_shared<BackendKernel>();

    // Raw PTX module (nvcc output, fat-binary PTX, cuModuleLoadData): the PTX
    // interpreter executes it directly — the reference tier for PTX semantics.
    if (isPtxModuleSource(source)) {
        KernelIR sig;
        be::ExecutionBackend *b = interpBackend();
        if (!parsePtxEntrySignature(source, name, sig) || !b) return nullptr;
        const int nparams = (int)sig.argTypes.size();
        auto prep = b->preparePtx(source, name);
        if (!prep) {
            VGRE_LOG_ERROR("RuntimeEngine",
                           "PTX kernel '" + name + "' uses PTX the interpreter does not support");
            return nullptr;
        }
        bk->numArgs = nparams;
        bk->prepared = std::move(prep);
        VGRE_LOG_INFO("RuntimeEngine", "PTX kernel '" + name + "' on the PTX interpreter");
        return bk;
    }

    // Vulkan GPU tier (opt-in): compiled in addition to the CPU tier chosen below.
    std::unique_ptr<fe::VulkanKernel> gpu;
    if (preferVulkan()) {
        std::string gpuErr;
        gpu = fe::VulkanKernel::compileSource(source, name, gpuErr);
        if (gpu) {
            std::string dev;
            fe::VulkanKernel::deviceAvailable(&dev);
            VGRE_LOG_INFO("RuntimeEngine", "kernel '" + name + "' on the Vulkan GPU tier (" + dev + ")");
        } else {
            VGRE_LOG_INFO("RuntimeEngine", "kernel '" + name + "' stays on the CPU tiers: " + gpuErr);
        }
    }
    auto bkOut = makeCpuBackendKernel(name, source);
    if (bkOut && gpu) bkOut->vulkan = std::move(gpu);
    return bkOut;
}

std::shared_ptr<RuntimeEngine::BackendKernel>
RuntimeEngine::makeCpuBackendKernel(const std::string &name, const std::string &source) {
    auto bk = std::make_shared<BackendKernel>();
    std::string err;

    // Tier-2 SSA backend (opt-in via VGRE_EXEC_BACKEND=ssa): tried first when
    // selected. compile() succeeds for the scalar per-thread subset on every host
    // (native machine code on x86-64 and AArch64, the portable evaluator elsewhere).
    const bool interpOnly = interpreterOnly();
    const bool skipNative = interpOnly || startAtCompiled() || nativeDisabled();
    if (!interpOnly && preferSsa()) {
        if (auto sp = fe::SsaProgram::compile(source, name, err)) {
            if (auto pr = fe::parse(source); pr.ok && pr.module)
                for (const auto &k : pr.module->kernels)
                    if (k->name == name) { bk->numArgs = static_cast<int>(k->params.size()); break; }
            bk->ssa = std::move(sp);
            VGRE_LOG_INFO("RuntimeEngine", "backend kernel '" + name + "' on the Tier-2 SSA backend");
            return bk;
        }
        VGRE_LOG_INFO("RuntimeEngine",
                      "kernel '" + name + "' not SSA-tier eligible (" + err + ") — trying the native tier");
    }

    // Native x86-64 JIT (fastest default): the first choice for the elementwise/
    // reduction subset it accepts — a strict, differentially-proven-bit-exact
    // subset of the compiled tier. Falls through on anything it rejects (or any
    // non-x86-64 host, where compileSource returns nullptr).
    if (!skipNative) {
        if (auto nk = fe::NativeKernel::compileSource(source, name, err)) {
            bk->numArgs = nk->numParams();
            bk->native = std::move(nk);
            VGRE_LOG_INFO("RuntimeEngine", "backend kernel '" + name + "' on the native x86-64 JIT tier");
            return bk;
        }
    }

    // Tier-2 SSA backend, automatically, whenever it produces NATIVE machine code
    // for this kernel: register-allocated x86-64 (Linux, macOS, Windows) or AArch64 — including
    // loops, shared memory, barriers and warp intrinsics that the elementwise
    // native JIT above rejects. This is what gives AArch64 hosts (Apple Silicon,
    // Arm Linux) native code by default. When SSA would only run on its portable
    // evaluator, the compiled tier below is the better choice, so it's skipped.
    // VGRE_DISABLE_NATIVE=1 opts out of both native tiers.
    if (!preferSsa() && !skipNative) {
        std::string ssaErr;
        if (auto sp = fe::SsaProgram::compile(source, name, ssaErr); sp && sp->usedNative()) {
            if (auto pr = fe::parse(source); pr.ok && pr.module)
                for (const auto &k : pr.module->kernels)
                    if (k->name == name) { bk->numArgs = static_cast<int>(k->params.size()); break; }
            bk->ssa = std::move(sp);
            VGRE_LOG_INFO("RuntimeEngine", "backend kernel '" + name + "' on the native SSA tier");
            return bk;
        }
    }

    // Tier-1 compiled tier next (fast; barrier-free kernels).
    if (!interpOnly) {
        if (auto ck = fe::CompiledKernel::compileSource(source, name, err)) {
            bk->numArgs = ck->numParams();
            bk->compiled = std::move(ck);
            VGRE_LOG_INFO("RuntimeEngine", "backend kernel '" + name + "' on the compiled tier (no LLVM)");
            return bk;
        }
    }

    // Tier-0 interpreter fallback (e.g. __shared__ / __syncthreads kernels).
    auto cg = fe::compileToPtx(source, name);
    if (!cg.ok) {
        VGRE_LOG_INFO("RuntimeEngine",
                      "kernel '" + name + "' not backend-eligible: " + cg.error);
        return nullptr;
    }
    be::ExecutionBackend *b = interpBackend();
    if (!b) return nullptr;
    auto prep = b->preparePtx(cg.ptx, name);
    if (!prep) return nullptr;

    // Parameter count from a front-end parse (the interpreter validates arg count).
    if (auto pr = fe::parse(source); pr.ok && pr.module) {
        for (const auto &k : pr.module->kernels)
            if (k->name == name) { bk->numArgs = static_cast<int>(k->params.size()); break; }
    }
    bk->prepared = std::move(prep);
    VGRE_LOG_INFO("RuntimeEngine", "backend kernel '" + name + "' on the interpreter tier (no LLVM)");
    return bk;
}

VGREResult RuntimeEngine::launchBackendKernel(const std::shared_ptr<BackendKernel> &bk,
                                              const dim3 &gridDim, const dim3 &blockDim,
                                              void **args, size_t sharedMem,
                                              const std::string &kernelName,
                                              bool recordProfile) {
    const auto start = std::chrono::steady_clock::now();
    VGREResult result = VGREResult::ERR_NOT_SUPPORTED;
    bool ranOnGpu = false;
    if (bk->vulkan) {
        // Pointer arguments must be VGRE allocations (on any device's manager).
        auto resolve = [this](const void *p, const void *&base, size_t &bytes) {
            for (const auto &mm : deviceMemManagers_) {
                void *b = nullptr;
                size_t n = 0;
                if (mm && mm->findAllocationRange(p, b, n)) { base = b; bytes = n; return true; }
            }
            return false;
        };
        fe::Extent g{gridDim.x, gridDim.y, gridDim.z};
        fe::Extent b{blockDim.x, blockDim.y, blockDim.z};
        std::string why;
        ranOnGpu = bk->vulkan->launch(g, b, args, bk->numArgs, resolve, &why);
        if (ranOnGpu) result = VGREResult::SUCCESS;
        else VGRE_LOG_DEBUG("RuntimeEngine", "kernel '" + kernelName + "' launch on the CPU tier: " + why);
    }
    if (ranOnGpu) {
    } else if (bk->ssa) {
        fe::Extent g{gridDim.x, gridDim.y, gridDim.z};
        fe::Extent b{blockDim.x, blockDim.y, blockDim.z};
        result = bk->ssa->launch(g, b, args, bk->numArgs, sharedMem)
                     ? VGREResult::SUCCESS : VGREResult::ERR_LAUNCH_FAILURE;
    } else if (bk->native) {
        fe::Extent g{gridDim.x, gridDim.y, gridDim.z};
        fe::Extent b{blockDim.x, blockDim.y, blockDim.z};
        result = bk->native->launch(g, b, args, bk->numArgs)
                     ? VGREResult::SUCCESS : VGREResult::ERR_LAUNCH_FAILURE;
    } else if (bk->compiled) {
        fe::Extent g{gridDim.x, gridDim.y, gridDim.z};
        fe::Extent b{blockDim.x, blockDim.y, blockDim.z};
        result = bk->compiled->launch(g, b, args, bk->numArgs, sharedMem)
                     ? VGREResult::SUCCESS : VGREResult::ERR_LAUNCH_FAILURE;
    } else if (bk->prepared) {
        be::ExecutionBackend *b = interpBackend();
        if (b) {
            be::LaunchConfig cfg;
            cfg.gridDim[0] = gridDim.x; cfg.gridDim[1] = gridDim.y; cfg.gridDim[2] = gridDim.z;
            cfg.blockDim[0] = blockDim.x; cfg.blockDim[1] = blockDim.y; cfg.blockDim[2] = blockDim.z;
            cfg.sharedBytes = sharedMem;
            result = b->launch(*bk->prepared, cfg, args, bk->numArgs)
                         ? VGREResult::SUCCESS : VGREResult::ERR_LAUNCH_FAILURE;
        }
    }
    const auto end = std::chrono::steady_clock::now();
    auto& profiler = vgre::advanced::RuntimeProfiler::instance();
    if (result == VGREResult::SUCCESS && recordProfile && profiler.isEnabled()) {
        vgre::advanced::ProfileEvent event;
        event.kernelName = kernelName;
        event.durationMs = std::chrono::duration<double, std::milli>(end - start).count();
        event.gridDim = gridDim;
        event.blockDim = blockDim;
        event.dynamicSharedMemoryBytes = sharedMem;
        event.timestamp = end;
        event.api = vgre::advanced::currentProfileApi();
        event.isKernelLaunch = true;
        profiler.recordEvent(event);
    }
    return result;
}

VGREResult RuntimeEngine::launchBackendByName(const std::string &name, const dim3 &gridDim,
                                              const dim3 &blockDim, void **args, size_t sharedMem) {
    return launchBackendByName(name, gridDim, blockDim, args, sharedMem, true);
}

VGREResult RuntimeEngine::launchBackendByName(const std::string &name, const dim3 &gridDim,
                                              const dim3 &blockDim, void **args,
                                              size_t sharedMem, bool recordProfile) {
    std::shared_ptr<BackendKernel> bk;
    {
        std::lock_guard<std::recursive_mutex> lock(mutex_);
        auto nit = kernelNames_.find(name);
        if (nit != kernelNames_.end()) {
            auto bit = backendKernels_.find(nit->second);
            if (bit != backendKernels_.end()) bk = bit->second;
        }
    }
    if (!bk) return VGREResult::ERR_INVALID_KERNEL;
    return launchBackendKernel(bk, gridDim, blockDim, args, sharedMem, name,
                               recordProfile);
}

int RuntimeEngine::backendKernelTierByName(const std::string &name) {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    auto nit = kernelNames_.find(name);
    if (nit == kernelNames_.end()) return -1;
    auto bit = backendKernels_.find(nit->second);
    if (bit == backendKernels_.end() || !bit->second) return -1;
    if (bit->second->vulkan) return 4;
    if (bit->second->ssa) return 3;
    if (bit->second->native) return 2;
    if (bit->second->compiled) return 1;
    if (bit->second->prepared) return 0;
    return -1;
}

}  // namespace core
}  // namespace vgre
