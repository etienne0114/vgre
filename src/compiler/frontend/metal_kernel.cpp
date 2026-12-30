// Metal compute tier (see metal_kernel.h): MSL from msl_codegen, compiled and run
// through the Objective-C runtime — objc_msgSend on Metal's classes, with
// Metal.framework, Foundation and libobjc opened at run time.
#include "vgre/compiler/frontend/metal_kernel.h"

#include "vgre/compiler/frontend/msl_codegen.h"
#include "vgre/compiler/frontend/parser.h"
#include "vgre/core/device_residency.h"
#include "vgre/core/texture_manager.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <cstring>
#include <map>
#include <mutex>
#include <vector>

#if defined(__APPLE__)
#include <dlfcn.h>
#include <unistd.h>
#endif

namespace vgre {
namespace compiler {
namespace frontend {

namespace {

std::atomic<uint64_t> g_buffers{0}, g_launches{0};
std::atomic<uint64_t> g_resUploads{0}, g_resDownloads{0};
std::atomic<uint64_t> g_noCopy{0};          // allocations given to the GPU in place
thread_local bool t_failWroteInPlace = false;   // the last failed launch may have written in-place memory

bool translateModule(const Module& m, const std::string& name, MslKernel& mk, std::string& err) {
    const Kernel* k = nullptr;
    for (const auto& kp : m.kernels)
        if (kp->tparams.empty() && ((name.empty() && kp->isGlobal) || kp->name == name)) { k = kp.get(); break; }
    if (!k) { err = "kernel not found"; return false; }
    return emitMsl(m, *k, mk, err);
}

#if defined(__APPLE__)
using id = void*;
using SEL = void*;
using NSUInteger = unsigned long;
using NSInteger = long;
#if defined(__arm64__) || defined(__aarch64__)
using ObjBool = bool;
#else
using ObjBool = signed char;
#endif
struct MTLSize { NSUInteger width, height, depth; };

// The Objective-C runtime, the Metal device and its command queue.
struct Rt {
    bool ok = false;
    std::string desc;
    id (*getClass)(const char*) = nullptr;
    SEL (*sel)(const char*) = nullptr;
    void* send = nullptr;
    void* (*poolPush)() = nullptr;
    void (*poolPop)(void*) = nullptr;
    id device = nullptr;
    id queue = nullptr;
    NSUInteger maxThreadgroupMemory = 0;

    template <typename Ret, typename... A>
    Ret msg(id obj, const char* s, A... a) const {
        return reinterpret_cast<Ret (*)(id, SEL, A...)>(send)(obj, sel(s), a...);
    }
    id cls(const char* n) const { return getClass(n); }
    id str(const std::string& s) const { return msg<id>(cls("NSString"), "stringWithUTF8String:", s.c_str()); }
    std::string text(id nsstring) const {
        if (!nsstring) return std::string();
        const char* c = msg<const char*>(nsstring, "UTF8String");
        return c ? c : "";
    }
    std::string errorText(id err) const {
        return err ? text(msg<id>(err, "localizedDescription")) : std::string("unknown error");
    }
    void release(id o) const { if (o) msg<void>(o, "release"); }
};

struct Pool {
    const Rt& r;
    void* p;
    explicit Pool(const Rt& rt) : r(rt), p(rt.poolPush()) {}
    ~Pool() { r.poolPop(p); }
};

Rt initRt() {
    Rt r;
    void* objc = dlopen("/usr/lib/libobjc.A.dylib", RTLD_LAZY | RTLD_GLOBAL);
    if (!objc) { r.desc = "the Objective-C runtime could not be opened"; return r; }
    // Foundation (NSString) and Metal register their classes when loaded.
    dlopen("/System/Library/Frameworks/Foundation.framework/Foundation", RTLD_LAZY | RTLD_GLOBAL);
    void* metal = dlopen("/System/Library/Frameworks/Metal.framework/Metal", RTLD_LAZY | RTLD_GLOBAL);
    if (!metal) { r.desc = "Metal.framework could not be opened"; return r; }
    r.getClass = reinterpret_cast<id (*)(const char*)>(dlsym(objc, "objc_getClass"));
    r.sel = reinterpret_cast<SEL (*)(const char*)>(dlsym(objc, "sel_registerName"));
    r.send = dlsym(objc, "objc_msgSend");
    r.poolPush = reinterpret_cast<void* (*)()>(dlsym(objc, "objc_autoreleasePoolPush"));
    r.poolPop = reinterpret_cast<void (*)(void*)>(dlsym(objc, "objc_autoreleasePoolPop"));
    auto create = reinterpret_cast<id (*)()>(dlsym(metal, "MTLCreateSystemDefaultDevice"));
    if (!r.getClass || !r.sel || !r.send || !r.poolPush || !r.poolPop || !create) {
        r.desc = "the Objective-C runtime or Metal lacks an entry point";
        return r;
    }
    Pool pool(r);
    r.device = create();
    if (!r.device) { r.desc = "no Metal device"; return r; }
    r.queue = r.msg<id>(r.device, "newCommandQueue");
    if (!r.queue) { r.desc = "the Metal device has no command queue"; return r; }
    r.maxThreadgroupMemory = r.msg<NSUInteger>(r.device, "maxThreadgroupMemoryLength");
    r.desc = r.text(r.msg<id>(r.device, "name"));
    r.ok = true;
    return r;
}

const Rt& rt() {
    static const Rt r = initRt();
    return r;
}

// Resident allocations (CUDA's memcpy rule, vgre/core/device_residency.h): a runtime
// allocation keeps a shared-storage Metal buffer between launches. A launch copies the
// host bytes in only when the host changed them (HostNewer), and what the kernel writes
// stays in the buffer (GpuNewer) until a host operation needs it. The store's mutex
// orders launches and hooks.
enum class ResState { Clean, GpuNewer, HostNewer };
struct Resident {
    size_t bytes = 0;
    id buffer = nullptr;
    ResState state = ResState::HostNewer;
    uint64_t used = 0;   // the launch that last bound it (eviction order)
    // Zero copy: the buffer is the allocation's own pages (wrapPages), so the host and the
    // GPU see the same bytes and nothing is ever copied; `slack` is the allocation's offset
    // in its first page.
    bool inPlace = false;
    size_t slack = 0;
};
struct ResidentStore {
    std::mutex mu;
    std::map<uintptr_t, Resident> byBase;
    uint64_t launches = 0;
};
ResidentStore& store() {
    static ResidentStore* s = new ResidentStore();   // never destroyed, like the device
    return *s;
}
std::atomic<bool> g_anyResident{false};

bool residencyEnabled() {
    static const bool off = [] {
        const char* e = std::getenv("VGRE_METAL_RESIDENT");
        return e && !std::strcmp(e, "0");
    }();
    return rt().ok && !off;
}

void* contentsOf(const Resident& r) { return rt().msg<void*>(r.buffer, "contents"); }

// Zero copy (VGRE_METAL_NO_COPY=0 turns it off): a shared-storage buffer over the whole
// pages holding [base, base + bytes) — host memory the GPU then uses in place (Apple GPUs
// share the host's memory; shared buffers are coherent at command-buffer boundaries).
// newBufferWithBytesNoCopy wants a page-aligned start and a whole number of pages: the
// pages around a mapped allocation are mapped too. nullptr when Metal declines.
bool noCopyEnabled() {
    static const bool off = [] {
        const char* e = std::getenv("VGRE_METAL_NO_COPY");
        return e && !std::strcmp(e, "0");
    }();
    return rt().ok && !off;
}
id wrapPages(const void* base, size_t bytes, size_t& slack) {
    static const uintptr_t page = (uintptr_t)sysconf(_SC_PAGESIZE);
    const uintptr_t b = (uintptr_t)base;
    const uintptr_t start = b & ~(page - 1), end = (b + std::max<size_t>(bytes, 1) + page - 1) & ~(page - 1);
    slack = (size_t)(b - start);
    return rt().msg<id>(rt().device, "newBufferWithBytesNoCopy:length:options:deallocator:", (void*)start,
                        (NSUInteger)(end - start), (NSUInteger)0, (id) nullptr);
}

// The lock words of 64-bit atomics (msl_codegen: vgre_rmw64): kMslLockWords zeroed 32-bit
// words in one shared-storage buffer, made on first use and bound by every launch that needs
// them. A kernel always releases a lock in the iteration it took it, so the words are zero
// between launches — except after a GPU error, which zeroes them again (clearLockWords).
std::mutex g_lockMu;
id g_lockWords = nullptr;
id lockWords() {
    std::lock_guard<std::mutex> lock(g_lockMu);
    if (!g_lockWords) {
        g_lockWords = rt().msg<id>(rt().device, "newBufferWithLength:options:", (NSUInteger)(kMslLockWords * 4u), (NSUInteger)0);
        if (g_lockWords) std::memset(rt().msg<void*>(g_lockWords, "contents"), 0, kMslLockWords * 4u);
    }
    return g_lockWords;
}
void clearLockWords() {
    std::lock_guard<std::mutex> lock(g_lockMu);
    if (g_lockWords) std::memset(rt().msg<void*>(g_lockWords, "contents"), 0, kMslLockWords * 4u);
}

// Bring a GPU-written allocation back to the host.
void syncDown(uintptr_t base, Resident& r) {
    if (r.inPlace || r.state != ResState::GpuNewer) return;
    std::memcpy(reinterpret_cast<void*>(base), contentsOf(r), r.bytes);
    ++g_resDownloads;
    r.state = ResState::Clean;
}

void dropLocked(std::map<uintptr_t, Resident>::iterator it, bool keepData) {
    ResidentStore& st = store();
    if (keepData) syncDown(it->first, it->second);
    rt().release(it->second.buffer);
    st.byBase.erase(it);
    if (st.byBase.empty()) g_anyResident.store(false);
}

template <typename F>
void forOverlapping(uintptr_t p, size_t n, F&& f) {
    auto& m = store().byBase;
    const uintptr_t end = p + std::max<size_t>(n, 1);
    std::vector<std::map<uintptr_t, Resident>::iterator> hits;
    for (auto it = m.lower_bound(end); it != m.begin();) {
        --it;
        if (it->first + std::max<size_t>(it->second.bytes, 1) <= p) break;
        hits.push_back(it);
    }
    for (auto& h : hits) f(h);
}

void hookAll() {
    if (!g_anyResident.load()) return;
    std::lock_guard<std::mutex> lock(store().mu);
    for (auto& [base, r] : store().byBase) {
        if (r.inPlace) continue;
        syncDown(base, r);
        r.state = ResState::HostNewer;
    }
}
void hookRange(const void* p, size_t n, bool write) {
    if (!g_anyResident.load()) return;
    std::lock_guard<std::mutex> lock(store().mu);
    forOverlapping((uintptr_t)p, n, [&](std::map<uintptr_t, Resident>::iterator it) {
        if (it->second.inPlace) return;
        syncDown(it->first, it->second);
        if (write) it->second.state = ResState::HostNewer;
    });
}
void hookRelease(const void* p, size_t n) {
    if (!g_anyResident.load()) return;
    std::lock_guard<std::mutex> lock(store().mu);
    std::vector<uintptr_t> gone;
    forOverlapping((uintptr_t)p, n, [&](std::map<uintptr_t, Resident>::iterator it) { gone.push_back(it->first); });
    for (uintptr_t b : gone) dropLocked(store().byBase.find(b), false);
}
const core::residency::Hooks kHooks{hookAll, hookRange, hookRelease};

// The resident buffer of allocation [base, base + bytes), made on first use and filled
// when the host changed it; nullptr when no buffer can be made even after evicting the
// allocations this launch does not use. Called with the store's mutex held.
Resident* residentFor(uintptr_t base, size_t bytes, uint64_t launch) {
    ResidentStore& st = store();
    auto it = st.byBase.find(base);
    if (it != st.byBase.end() && it->second.bytes != bytes) { dropLocked(it, false); it = st.byBase.end(); }
    if (it == st.byBase.end()) {
        core::residency::install(&kHooks);
        Resident r;
        r.bytes = bytes;
        if (noCopyEnabled() && (r.buffer = wrapPages(reinterpret_cast<const void*>(base), bytes, r.slack))) {
            r.inPlace = true;
            r.state = ResState::Clean;
            ++g_noCopy;
        }
        for (int attempt = 0; attempt < 2 && !r.buffer; ++attempt) {
            if (attempt) {
                std::vector<uintptr_t> victims;
                for (auto& [b, v] : st.byBase) if (v.used != launch) victims.push_back(b);
                if (victims.empty()) break;
                for (uintptr_t b : victims) dropLocked(st.byBase.find(b), true);
            }
            r.buffer = rt().msg<id>(rt().device, "newBufferWithLength:options:", (NSUInteger)bytes, (NSUInteger)0);
        }
        if (!r.buffer) return nullptr;
        it = st.byBase.emplace(base, r).first;
        g_anyResident.store(true);
    }
    Resident& r = it->second;
    if (!r.inPlace && r.state == ResState::HostNewer) {
        std::memcpy(contentsOf(r), reinterpret_cast<const void*>(base), bytes);
        ++g_resUploads;
        r.state = ResState::Clean;
    }
    r.used = launch;
    return &r;
}
#endif  // __APPLE__

}  // namespace

struct MetalKernel::Impl {
    MslKernel mk;
#if defined(__APPLE__)
    id pipeline = nullptr;
    NSUInteger maxThreads = 0;
    NSUInteger staticShared = 0;
    ~Impl() { if (pipeline) rt().release(pipeline); }
#endif
};

MetalKernel::MetalKernel(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
MetalKernel::~MetalKernel() = default;

int MetalKernel::numParams() const { return (int)impl_->mk.params.size(); }
const std::string& MetalKernel::mslSource() const { return impl_->mk.source; }

void MetalKernel::stats(uint64_t& buffers, uint64_t& launches) {
    buffers = g_buffers.load();
    launches = g_launches.load();
}

bool MetalKernel::translate(const std::string& source, const std::string& name, std::string& msl, std::string& err) {
    ParseResult pr = parse(source);
    if (!pr.ok) { err = pr.error; return false; }
    MslKernel mk;
    if (!translateModule(*pr.module, name, mk, err)) return false;
    msl = std::move(mk.source);
    return true;
}

#if defined(__APPLE__)

bool MetalKernel::deviceAvailable(std::string* description) {
    const Rt& r = rt();
    if (description) *description = r.desc;
    return r.ok;
}

std::unique_ptr<MetalKernel> MetalKernel::compileSource(const std::string& source, const std::string& name,
                                                        std::string& err) {
    const Rt& r = rt();
    if (!r.ok) { err = "no Metal device: " + r.desc; return nullptr; }
    ParseResult pr = parse(source);
    if (!pr.ok) { err = pr.error; return nullptr; }
    auto impl = std::make_unique<Impl>();
    if (!translateModule(*pr.module, name, impl->mk, err)) return nullptr;

    Pool pool(r);
    id opts = r.msg<id>(r.msg<id>(r.cls("MTLCompileOptions"), "alloc"), "init");
    // IEEE arithmetic: no fast-math reassociation, contraction or reciprocal division
    r.msg<void>(opts, "setFastMathEnabled:", (ObjBool)0);
    if (r.msg<ObjBool>(opts, "respondsToSelector:", r.sel("setMathMode:")))
        r.msg<void>(opts, "setMathMode:", (NSInteger)0);   // MTLMathModeSafe
    id e = nullptr;
    id lib = r.msg<id>(r.device, "newLibraryWithSource:options:error:", r.str(impl->mk.source), opts, &e);
    r.release(opts);
    if (!lib) { err = "the Metal compiler rejected the kernel: " + r.errorText(e); return nullptr; }
    id fn = r.msg<id>(lib, "newFunctionWithName:", r.str(impl->mk.entry));
    r.release(lib);
    if (!fn) { err = "the compiled Metal library lacks the kernel function"; return nullptr; }
    e = nullptr;
    impl->pipeline = r.msg<id>(r.device, "newComputePipelineStateWithFunction:error:", fn, &e);
    r.release(fn);
    if (!impl->pipeline) { err = "no Metal pipeline: " + r.errorText(e); return nullptr; }
    impl->maxThreads = r.msg<NSUInteger>(impl->pipeline, "maxTotalThreadsPerThreadgroup");
    impl->staticShared = r.msg<NSUInteger>(impl->pipeline, "staticThreadgroupMemoryLength");
    if (impl->mk.warp) {   // CUDA warps are SIMD-groups only when those are 32 lanes wide
        const NSUInteger width = r.msg<NSUInteger>(impl->pipeline, "threadExecutionWidth");
        if (width != 32) {
            err = "warp intrinsics need 32-wide SIMD-groups; this device runs " + std::to_string(width);
            return nullptr;
        }
    }
    return std::unique_ptr<MetalKernel>(new MetalKernel(std::move(impl)));
}

bool MetalKernel::residencyActive() { return residencyEnabled(); }

bool MetalKernel::noCopyActive() { return noCopyEnabled(); }
uint64_t MetalKernel::noCopyAllocations() { return g_noCopy.load(); }
bool MetalKernel::lastFailureWroteInPlace() { return t_failWroteInPlace; }

void MetalKernel::residencyStats(uint64_t& uploads, uint64_t& downloads, uint64_t& resident) {
    uploads = g_resUploads.load();
    downloads = g_resDownloads.load();
    std::lock_guard<std::mutex> lock(store().mu);
    resident = store().byBase.size();
}

bool MetalKernel::launch(const Extent& grid, const Extent& block, void* const* args, int numArgs,
                         size_t sharedBytes, const RangeResolver& resolve, std::string* why,
                         const ResidentFilter& residentOk) {
    auto decline = [&](const std::string& m) { if (why) *why = m; return false; };
    t_failWroteInPlace = false;
    const Rt& r = rt();
    const MslKernel& mk = impl_->mk;
    if (numArgs != (int)mk.params.size()) return decline("argument count mismatch");
    const uint64_t threads = (uint64_t)block.x * block.y * block.z;
    if (threads == 0 || grid.x == 0 || grid.y == 0 || grid.z == 0) return decline("an empty launch");
    if (threads > impl_->maxThreads)
        return decline("a block of " + std::to_string(threads) + " threads exceeds the pipeline's " +
                       std::to_string(impl_->maxThreads));
    const size_t dyn = mk.dynamicShared ? (sharedBytes + 15) / 16 * 16 : 0;
    if (impl_->staticShared + dyn > r.maxThreadgroupMemory)
        return decline("threadgroup memory beyond the device's " + std::to_string(r.maxThreadgroupMemory) + " bytes");

    // Each distinct allocation once; pointers into it carry their byte offsets.
    struct Alloc {
        const void* base; size_t bytes; bool write; bool wantResident; Resident* res;
        bool inPlace = false;   // this launch's buffer is the allocation's own pages
        size_t slack = 0;       // its offset in the buffer
    };
    std::vector<Alloc> allocs;
    std::vector<int> bufOf(mk.params.size(), -1);
    std::vector<uint8_t> argBlock(mk.argBytes, 0);
    for (size_t i = 0; i < mk.params.size(); ++i) {
        const MslParam& p = mk.params[i];
        if (!args[i]) return decline("a missing argument");
        if (!p.pointer) { std::memcpy(argBlock.data() + p.offset, args[i], p.bytes); continue; }
        const void* ptr = *static_cast<void* const*>(args[i]);
        if (!ptr) continue;   // a null pointer: an unused placeholder buffer
        const void* base = nullptr;
        size_t bytes = 0;
        if (!resolve || !resolve(ptr, base, bytes) || bytes == 0) return decline("a pointer outside every known allocation");
        int a = -1;
        for (size_t j = 0; j < allocs.size(); ++j) if (allocs[j].base == base) { a = (int)j; break; }
        if (a < 0) { a = (int)allocs.size(); allocs.push_back({base, bytes, false, false, nullptr}); }
        allocs[a].write |= p.writable;
        bufOf[i] = a;
        const uint64_t off = (uint64_t)((const uint8_t*)ptr - (const uint8_t*)base);
        std::memcpy(argBlock.data() + p.offset, &off, 8);
    }
    // Textures and surfaces: their texels / elements from the TextureManager, which reads
    // host memory, so every GPU tier first brings back what it holds.
    struct TexBind { int buffer; std::vector<uint8_t> bytes; void* surf = nullptr; size_t surfBytes = 0; bool write = false; };
    std::vector<TexBind> texBinds;
    for (size_t i = 0; i < mk.params.size(); ++i) {
        const MslParam& p = mk.params[i];
        if (!p.texture && !p.surface) continue;
        if (texBinds.empty()) core::residency::callAll();
        using core::TextureElementType;
        uint64_t handle = 0;
        std::memcpy(&handle, args[i], 8);
        const std::string which = std::to_string(i);
        if (p.texture) {
            core::TextureObject tex;
            std::vector<uint8_t> bytes;
            if (!core::TextureManager::instance().snapshotTexture(handle, tex, bytes))
                return decline("texture argument " + which + " is not a known texture");
            if (!tex.plain())
                return decline("a texture with per-dimension address modes, per-channel borders or biased mip levels runs on the CPU tiers");
            if (tex.desc.elementType == TextureElementType::FLOAT64)
                return decline("a double texture runs on the CPU tiers (Metal has no double)");
            if (bytes.empty() || tex.width == 0) return decline("an empty texture runs on the CPU tiers");
            if (bytes.size() > ((size_t)1 << 31)) return decline("a texture larger than 2 GiB runs on the CPU tiers");
            // a mipmapped texture sampled at a LOD: its mip chain after a table of the levels'
            // offsets (sampled without a LOD too, its base level: the CPU tiers run it)
            uint32_t mips = 1, stride = 0;
            if (p.texLod && tex.mips > 1) {
                if (p.texBase) return decline("a mipmapped texture sampled with and without a LOD runs on the CPU tiers");
                std::vector<uint8_t> chain;
                std::vector<size_t> offs;
                size_t layerStride = 0;
                if (!core::TextureManager::instance().snapshotMipChain(handle, chain, offs, layerStride) ||
                    tex.desc.elementType != TextureElementType::FLOAT32 || tex.elementSize != 4 || offs.empty() ||
                    offs.size() > 16 || offs.size() < tex.mips || chain.size() > ((size_t)1 << 31))
                    return decline("this mipmapped texture runs on the CPU tiers");
                bytes.assign(64, 0);
                for (size_t l = 0; l < offs.size(); ++l) {
                    const uint32_t o = (uint32_t)offs[l];
                    std::memcpy(bytes.data() + 4 * l, &o, 4);
                }
                bytes.insert(bytes.end(), chain.begin(), chain.end());
                mips = tex.mips;
                stride = (uint32_t)layerStride;
            }
            uint32_t border = 0;
            std::memcpy(&border, &tex.desc.borderColor, 4);
            const uint32_t d[16] = {(uint32_t)tex.width, (uint32_t)tex.height, (uint32_t)tex.depth, (uint32_t)tex.elementSize,
                                    (uint32_t)tex.desc.elementType, (uint32_t)tex.desc.addressMode, (uint32_t)tex.desc.filterMode,
                                    (tex.desc.normalizedCoords ? 1u : 0u) | (tex.desc.srgbDecode ? 2u : 0u), border,
                                    tex.layers, tex.desc.maxAnisotropy, mips, stride, 0u, 0u, 0u};
            std::memcpy(argBlock.data() + p.descOffset, d, sizeof d);
            texBinds.push_back({p.buffer, std::move(bytes)});
        } else {
            core::SurfaceObject surf;
            if (!core::TextureManager::instance().surfaceObject(handle, surf) || !surf.data)
                return decline("surface argument " + which + " is not a known surface");
            if (surf.elementType == TextureElementType::FLOAT64)
                return decline("a double surface runs on the CPU tiers (Metal has no double)");
            const size_t n = surf.width * surf.height * surf.elementSize;
            if (n == 0 || n > ((size_t)1 << 31)) return decline("an empty or over-2-GiB surface runs on the CPU tiers");
            const uint32_t d[4] = {(uint32_t)surf.width, (uint32_t)surf.height, (uint32_t)surf.elementSize, (uint32_t)surf.elementType};
            std::memcpy(argBlock.data() + p.descOffset, d, sizeof d);
            TexBind tb{p.buffer, {}};
            tb.surf = surf.data;
            tb.surfBytes = n;
            tb.write = p.writable;
            texBinds.push_back(std::move(tb));
        }
    }
    const bool residentMode = residentOk && residencyEnabled();
    for (Alloc& a : allocs) {
        a.wantResident = residentMode && residentOk(a.base);
        // what another GPU tier holds of this allocation comes back to the host first
        core::residency::othersRange(&kHooks, a.base, a.bytes, a.write);
        // and so does this tier's own resident copy, for a launch that copies it instead
        if (!a.wantResident) hookRange(a.base, a.bytes, a.write);
    }

    std::unique_lock<std::mutex> resLock(store().mu, std::defer_lock);
    if (residentMode) resLock.lock();
    const uint64_t launchId = residentMode ? ++store().launches : 0;
    Pool pool(r);
    std::vector<id> owned;   // the per-launch buffers (non-resident allocations)
    std::vector<id> texOwned(texBinds.size(), nullptr);   // texels and surface elements
    std::vector<id> bufs(allocs.size(), nullptr);
    auto releaseOwned = [&]() { for (id b : owned) r.release(b); for (id b : texOwned) r.release(b); };
    for (size_t j = 0; j < allocs.size(); ++j) {
        Alloc& a = allocs[j];
        if (a.wantResident && (a.res = residentFor((uintptr_t)a.base, a.bytes, launchId))) {
            bufs[j] = a.res->buffer;
            a.inPlace = a.res->inPlace;
            a.slack = a.res->slack;
            continue;
        }
        // Not kept between launches: the allocation's pages for this launch, else a copy.
        if (noCopyEnabled()) {
            if (id b = wrapPages(a.base, a.bytes, a.slack)) {
                owned.push_back(b);
                bufs[j] = b;
                a.inPlace = true;
                ++g_noCopy;
                continue;
            }
            a.slack = 0;
        }
        id b = r.msg<id>(r.device, "newBufferWithBytes:length:options:", a.base, (NSUInteger)a.bytes, (NSUInteger)0);
        if (!b) { releaseOwned(); return decline("no Metal buffer for a " + std::to_string(a.bytes) + "-byte allocation"); }
        owned.push_back(b);
        bufs[j] = b;
    }
    // Pointers into an in-place buffer skip the bytes before the allocation in its first page.
    for (size_t i = 0; i < mk.params.size(); ++i) {
        if (bufOf[i] < 0 || !allocs[(size_t)bufOf[i]].slack) continue;
        uint64_t off = 0;
        std::memcpy(&off, argBlock.data() + mk.params[i].offset, 8);
        off += allocs[(size_t)bufOf[i]].slack;
        std::memcpy(argBlock.data() + mk.params[i].offset, &off, 8);
    }
    // Every buffer first, so that a missing one leaves nothing half encoded.
    id placeholder = nullptr;
    id locks = nullptr;
    id printfBuf = nullptr;
    auto giveUp = [&](const std::string& m) {
        releaseOwned();
        r.release(placeholder);
        r.release(printfBuf);
        return decline(m);
    };
    for (size_t i = 0; i < mk.params.size() && !placeholder; ++i)
        if (mk.params[i].pointer && bufOf[i] < 0)
            placeholder = r.msg<id>(r.device, "newBufferWithLength:options:", (NSUInteger)16, (NSUInteger)0);
    for (size_t j = 0; j < texBinds.size(); ++j) {
        const TexBind& tb = texBinds[j];
        const void* src = tb.surf ? tb.surf : tb.bytes.data();
        const size_t n = tb.surf ? tb.surfBytes : tb.bytes.size();
        texOwned[j] = r.msg<id>(r.device, "newBufferWithBytes:length:options:", src, (NSUInteger)n, (NSUInteger)0);
        if (!texOwned[j]) return giveUp("no Metal buffer for a texture or surface");
    }
    if (mk.lockBuffer >= 0 && !(locks = lockWords())) return giveUp("no Metal buffer for the 64-bit atomics' locks");
    // Device printf: a zeroed record buffer per launch (word 1: the words records may use).
    uint32_t* printfWords = nullptr;
    size_t printfCap = 0;
    if (mk.printfBuffer >= 0) {
        printfCap = common::devicePrintfBufferBytes("VGRE_METAL_PRINTF_BYTES") / 4;
        printfBuf = r.msg<id>(r.device, "newBufferWithLength:options:", (NSUInteger)((printfCap + 2) * 4), (NSUInteger)0);
        if (!printfBuf) return giveUp("no Metal buffer for printf's records");
        printfWords = static_cast<uint32_t*>(r.msg<void*>(printfBuf, "contents"));
        std::memset(printfWords, 0, (printfCap + 2) * 4);
        printfWords[1] = (uint32_t)printfCap;
    }

    // One command buffer runs the whole grid; with locked 64-bit atomics, several run a part
    // each (mslNextBatch), sized by the time the last one took.
    const uint64_t blocks = (uint64_t)grid.x * grid.y * grid.z;
    uint64_t budget = mk.gridOffset >= 0 ? std::max<uint64_t>(1, kMslFirstBatchThreads / threads) : blocks;
    bool ok = true;
    std::string gpuError;
    for (uint64_t done = 0; ok && done < blocks;) {
        MslBatch batch{{0, 0, 0}, {grid.x, grid.y, grid.z}};
        if (mk.gridOffset >= 0) {
            batch = mslNextBatch(grid.x, grid.y, grid.z, done, budget);
            const uint32_t w[6] = {batch.base[0], batch.base[1], batch.base[2], grid.x, grid.y, grid.z};
            std::memcpy(argBlock.data() + mk.gridOffset, w, sizeof w);
        }
        Pool batchPool(r);
        id cb = r.msg<id>(r.queue, "commandBuffer");
        id enc = cb ? r.msg<id>(cb, "computeCommandEncoder") : nullptr;
        if (!enc) {
            if (done == 0) return giveUp("no Metal command encoder");
            ok = false;
            gpuError = "no Metal command encoder for the rest of the launch";
            break;
        }
        r.msg<void>(enc, "setComputePipelineState:", impl_->pipeline);
        for (size_t i = 0; i < mk.params.size(); ++i)
            if (mk.params[i].pointer)
                r.msg<void>(enc, "setBuffer:offset:atIndex:", bufOf[i] >= 0 ? bufs[(size_t)bufOf[i]] : placeholder,
                            (NSUInteger)0, (NSUInteger)mk.params[i].buffer);
        for (size_t j = 0; j < texBinds.size(); ++j)
            r.msg<void>(enc, "setBuffer:offset:atIndex:", texOwned[j], (NSUInteger)0, (NSUInteger)texBinds[j].buffer);
        r.msg<void>(enc, "setBytes:length:atIndex:", (const void*)argBlock.data(), (NSUInteger)argBlock.size(),
                    (NSUInteger)mk.argBuffer);
        if (locks) r.msg<void>(enc, "setBuffer:offset:atIndex:", locks, (NSUInteger)0, (NSUInteger)mk.lockBuffer);
        if (printfBuf) r.msg<void>(enc, "setBuffer:offset:atIndex:", printfBuf, (NSUInteger)0, (NSUInteger)mk.printfBuffer);
        if (mk.dynamicShared) r.msg<void>(enc, "setThreadgroupMemoryLength:atIndex:", (NSUInteger)(dyn ? dyn : 16), (NSUInteger)0);
        const MTLSize g{batch.size[0], batch.size[1], batch.size[2]}, t{block.x, block.y, block.z};
        const auto t0 = std::chrono::steady_clock::now();
        r.msg<void>(enc, "dispatchThreadgroups:threadsPerThreadgroup:", g, t);
        r.msg<void>(enc, "endEncoding");
        r.msg<void>(cb, "commit");
        r.msg<void>(cb, "waitUntilCompleted");
        const auto took = std::chrono::steady_clock::now() - t0;
        ok = r.msg<NSInteger>(cb, "status") == 4;   // MTLCommandBufferStatusCompleted
        if (!ok) gpuError = "the GPU reported an error: " + r.errorText(r.msg<id>(cb, "error"));
        done += batch.blocks();
        if (took < std::chrono::milliseconds(20)) budget *= 2;
        else if (took > std::chrono::milliseconds(200)) budget = std::max<uint64_t>(1, budget / 2);
    }
    // Resident allocations the kernel may have written: the buffer is newer (on a GPU
    // error the host bytes are still what the kernel was given, and the buffer may be
    // partly written: it is refreshed from the host before its next use).
    for (Alloc& a : allocs)
        if (a.res && a.write)
            a.res->state = ok ? ResState::GpuNewer
                              : (a.res->state == ResState::GpuNewer ? ResState::GpuNewer : ResState::HostNewer);
    if (!ok) {
        // The kernel ran (in part): what it wrote in place is in host memory already, so the
        // caller must not run it again elsewhere on those inputs (lastFailureWroteInPlace).
        for (const Alloc& a : allocs) t_failWroteInPlace |= a.inPlace && a.write;
        if (mk.lockBuffer >= 0) clearLockWords();   // a lock the failed kernel held stays free
        return giveUp(gpuError);
    }
    // the records, in the order the GPU reserved them (none after an error: the launch then
    // runs on the CPU tier, or fails)
    if (printfWords)
        common::emitDevicePrintfRecords(mk.printfs, printfWords + 2, std::min<size_t>(printfWords[0], printfCap));
    r.release(printfBuf);
    for (size_t j = 0; j < allocs.size(); ++j)
        if (allocs[j].write && !allocs[j].res && !allocs[j].inPlace)
            std::memcpy(const_cast<void*>(allocs[j].base), r.msg<void*>(bufs[j], "contents"), allocs[j].bytes);
    for (size_t j = 0; j < texBinds.size(); ++j)   // surfaces the kernel wrote
        if (texBinds[j].write) std::memcpy(texBinds[j].surf, r.msg<void*>(texOwned[j], "contents"), texBinds[j].surfBytes);
    g_buffers += owned.size();
    ++g_launches;
    releaseOwned();
    r.release(placeholder);
    return true;
}

#else  // not an Apple platform

bool MetalKernel::deviceAvailable(std::string* description) {
    if (description) *description = "Metal is available on Apple platforms only";
    return false;
}

std::unique_ptr<MetalKernel> MetalKernel::compileSource(const std::string&, const std::string&, std::string& err) {
    err = "no Metal device: Metal is available on Apple platforms only";
    return nullptr;
}

bool MetalKernel::residencyActive() { return false; }
bool MetalKernel::noCopyActive() { return false; }
uint64_t MetalKernel::noCopyAllocations() { return 0; }
bool MetalKernel::lastFailureWroteInPlace() { return false; }

void MetalKernel::residencyStats(uint64_t& uploads, uint64_t& downloads, uint64_t& resident) {
    uploads = downloads = resident = 0;
}

bool MetalKernel::launch(const Extent&, const Extent&, void* const*, int, size_t, const RangeResolver&,
                         std::string* why, const ResidentFilter&) {
    if (why) *why = "no Metal device";
    return false;
}

#endif

}  // namespace frontend
}  // namespace compiler
}  // namespace vgre
