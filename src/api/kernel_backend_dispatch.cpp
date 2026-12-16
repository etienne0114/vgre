// See include/vgre/api/kernel_backend_dispatch.h.

#include "vgre/core/device_residency.h"
#include "vgre/api/kernel_backend_dispatch.h"
#include <algorithm>  // std::sort/min_element/find_if/... (don't rely on transitive includes)

#include "vgre/compiler/backend/backend_registry.h"
#include "vgre/compiler/backend/execution_backend.h"
#include "vgre/compiler/frontend/codegen.h"
#include "vgre/compiler/frontend/compiled_kernel.h"
#include "vgre/compiler/frontend/native_kernel.h"
#include "vgre/compiler/frontend/parser.h"
#include "vgre/compiler/frontend/ssa_ir.h"
#include "vgre/common/logger.h"

#include <cstdlib>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>

namespace vgre {
namespace api {

namespace {

namespace be = vgre::compiler::backend;
namespace fe = vgre::compiler::frontend;

// A registered backend kernel runs on the fastest tier that accepts it: the
// native x86-64 JIT (real machine code), else the Tier-1 compiled backend (bound
// closures), else the Tier-0 interpreter (the fallback for barrier/shared kernels).
struct Entry {
    int numArgs = 0;                                // for the SSA tier's launch
    std::unique_ptr<fe::SsaProgram> ssa;            // Tier-2 SSA backend (opt-in via "ssa")
    std::unique_ptr<fe::NativeKernel> native;       // native machine-code JIT (fastest default)
    std::unique_ptr<fe::CompiledKernel> compiled;   // Tier-1
    std::unique_ptr<be::PreparedKernel> ptx;        // Tier-0 (interpreter)
};

std::mutex g_mu;
std::unordered_map<uint64_t, Entry> g_kernels;
uint64_t g_nextId = 0x4000000000000000ULL;  // high range: never collides with engine ids

be::ExecutionBackend* interpreter() {
    static std::unique_ptr<be::ExecutionBackend> inst = be::makeBackend("interpreter");
    return inst.get();
}

std::string modeName() {
    const char* e = std::getenv("VGRE_EXEC_BACKEND");
    return (e && e[0]) ? std::string(e) : std::string();
}

uint32_t nz(uint32_t v) { return v ? v : 1u; }

}  // namespace

bool backendModeActive() {
#ifndef VGRE_ENABLE_JIT
    // The LLVM JIT is compiled out — the execution backend is the only path, so
    // every kernel routes through the from-scratch front-end regardless of the
    // (now moot) VGRE_EXEC_BACKEND selector.
    return true;
#else
    std::string m = modeName();
    // "vulkan", "metal" and "auto" are handled by the engine itself (RuntimeEngine::registerKernel),
    // which pairs the GPU tier with a CPU tier and the LLVM JIT as last resort.
    return !m.empty() && m != "jit" && m != "llvm" && m != "vulkan" && m != "metal" && m != "auto";
#endif
}

bool tryRegisterBackendKernel(const std::string& name, const std::string& source, uint64_t& outId) {
    if (!backendModeActive()) return false;
    const std::string mode = modeName();
    // The tier ladder is uniform: native → SSA-native → compiled → interpreter. "native"/"nv"
    // and "compiled"/"cp" both walk the whole ladder (they only document intent);
    // e.g. a __syncthreads kernel is rejected by native but taken by the compiled
    // fiber tier before the interpreter, in every mode.
    const bool wantsSsa = (mode == "ssa");
    const bool wantsNative = (mode == "compiled" || mode == "cp" || mode == "native" || mode == "nv");
    const bool wantsCompiled = wantsNative || wantsSsa;   // ssa still falls back to the compiled ladder
    Entry entry;

    // Tier-2 SSA optimizing backend (opt-in via VGRE_EXEC_BACKEND=ssa): tried first
    // when selected. compile() accepts the scalar per-thread subset on every host
    // (register-allocated x86-64 machine code on Linux/x86-64, the portable evaluator
    // elsewhere — bit-exact either way); on anything it rejects we fall through.
    if (wantsSsa) {
        std::string err;
        auto sp = fe::SsaProgram::compile(source, name, err);
        if (sp) {
            if (auto pr = fe::parse(source); pr.ok && pr.module)
                for (const auto &k : pr.module->kernels)
                    if (k->name == name) { entry.numArgs = static_cast<int>(k->params.size()); break; }
            entry.ssa = std::move(sp);
            VGRE_LOG_INFO("BackendDispatch", "kernel '" + name + "' on the Tier-2 SSA backend");
        } else {
            VGRE_LOG_INFO("BackendDispatch",
                          "kernel '" + name + "' not SSA-tier eligible (" + err + ")");
        }
    }

    // Native x86-64 JIT (fastest): tried first when the native/compiled tier is
    // selected. It's a strict, differentially-proven-bit-exact subset, so on
    // anything it rejects (or any non-x86-64 host) we fall through.
    if (wantsNative && !entry.ssa) {
        std::string err;
        auto nk = fe::NativeKernel::compileSource(source, name, err);
        if (nk) {
            entry.native = std::move(nk);
            VGRE_LOG_INFO("BackendDispatch", "kernel '" + name + "' on the native x86-64 JIT tier");
        } else {
            VGRE_LOG_INFO("BackendDispatch",
                          "kernel '" + name + "' not native-tier eligible (" + err + ")");
        }
    }

    // SSA native code next (register-allocated x86-64 Linux / AArch64, including
    // loops, shared memory, barriers and warp ops the elementwise JIT rejects) —
    // the same ladder as RuntimeEngine::makeBackendKernel. Only taken when it
    // produced machine code; its portable evaluator is slower than Tier-1.
    if (wantsNative && !entry.ssa && !entry.native) {
        std::string err;
        auto sp = fe::SsaProgram::compile(source, name, err);
        if (sp && sp->usedNative()) {
            if (auto pr = fe::parse(source); pr.ok && pr.module)
                for (const auto &k : pr.module->kernels)
                    if (k->name == name) { entry.numArgs = static_cast<int>(k->params.size()); break; }
            entry.ssa = std::move(sp);
            VGRE_LOG_INFO("BackendDispatch", "kernel '" + name + "' on the native SSA tier");
        }
    }

    // Tier-1: compiled backend when explicitly selected and no faster tier took it.
    if (!entry.ssa && !entry.native && wantsCompiled) {
        std::string err;
        auto ck = fe::CompiledKernel::compileSource(source, name, err);
        if (ck) {
            entry.compiled = std::move(ck);
            VGRE_LOG_INFO("BackendDispatch", "kernel '" + name + "' on the compiled tier (no LLVM)");
        } else {
            VGRE_LOG_INFO("BackendDispatch",
                          "kernel '" + name + "' not compiled-tier eligible (" + err +
                          ") — trying the interpreter tier");
        }
    }

    // Tier-0 interpreter: the default backend mode, and the fallback for kernels
    // the SSA/native/compiled tiers reject (e.g. __syncthreads).
    if (!entry.ssa && !entry.native && !entry.compiled) {
        be::ExecutionBackend* b = interpreter();
        if (!b) return false;
        auto cg = fe::compileToPtx(source, name);
        if (!cg.ok) {
            VGRE_LOG_INFO("BackendDispatch",
                          "kernel '" + name + "' outside the CUDA-C subset (" + cg.error +
                          ") — falling back to the JIT");
            return false;
        }
        auto k = b->preparePtx(cg.ptx, name);
        if (!k) return false;
        entry.ptx = std::move(k);
        VGRE_LOG_INFO("BackendDispatch", "kernel '" + name + "' on the interpreter tier (no LLVM)");
    }

    std::lock_guard<std::mutex> lock(g_mu);
    outId = g_nextId++;
    g_kernels[outId] = std::move(entry);
    return true;
}

int tryLaunchBackendKernel(uint64_t kid, const uint32_t grid[3], const uint32_t block[3],
                           void** args, int num_args, size_t shared_mem) {
    fe::SsaProgram* sp = nullptr;
    fe::NativeKernel* nk = nullptr;
    fe::CompiledKernel* ck = nullptr;
    be::PreparedKernel* pk = nullptr;
    int nargs = 0;
    {
        std::lock_guard<std::mutex> lock(g_mu);
        auto it = g_kernels.find(kid);
        if (it == g_kernels.end()) return -1;  // not a backend kernel
        sp = it->second.ssa.get();
        nk = it->second.native.get();
        ck = it->second.compiled.get();
        pk = it->second.ptx.get();
        nargs = it->second.numArgs;
    }
    VGRE_HOST_ACCESS();   // a CPU tier: GPU-resident device memory comes back first
    if (sp) {
        fe::Extent g{nz(grid[0]), nz(grid[1]), nz(grid[2])};
        fe::Extent b{nz(block[0]), nz(block[1]), nz(block[2])};
        return sp->launch(g, b, args, nargs, shared_mem) ? 0 : 1;
    }
    if (nk) {
        fe::Extent g{nz(grid[0]), nz(grid[1]), nz(grid[2])};
        fe::Extent b{nz(block[0]), nz(block[1]), nz(block[2])};
        return nk->launch(g, b, args, num_args) ? 0 : 1;
    }
    if (ck) {
        fe::Extent g{nz(grid[0]), nz(grid[1]), nz(grid[2])};
        fe::Extent b{nz(block[0]), nz(block[1]), nz(block[2])};
        return ck->launch(g, b, args, num_args, shared_mem) ? 0 : 1;
    }
    if (pk) {
        be::ExecutionBackend* b = interpreter();
        if (!b) return 1;
        be::LaunchConfig cfg;
        cfg.gridDim[0] = nz(grid[0]);  cfg.gridDim[1] = nz(grid[1]);  cfg.gridDim[2] = nz(grid[2]);
        cfg.blockDim[0] = nz(block[0]); cfg.blockDim[1] = nz(block[1]); cfg.blockDim[2] = nz(block[2]);
        cfg.sharedBytes = shared_mem;
        return b->launch(*pk, cfg, args, num_args) ? 0 : 1;
    }
    return 1;
}

int backendKernelTier(uint64_t kid) {
    std::lock_guard<std::mutex> lock(g_mu);
    auto it = g_kernels.find(kid);
    if (it == g_kernels.end()) return -1;
    if (it->second.ssa) return 3;
    if (it->second.native) return 2;
    if (it->second.compiled) return 1;
    return 0;
}

}  // namespace api
}  // namespace vgre
