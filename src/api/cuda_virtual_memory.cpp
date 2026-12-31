// CUDA Driver API — virtual memory management and multicast objects.
//
// Physical memory (cuMemCreate) is a shared memory object of the system: a memfd or an unlinked
// file on POSIX, a section on Windows. A mapping (cuMemMap) is a view of it at a fixed place in a
// reserved address range, so the same memory can be mapped twice, keeps its contents when it is
// mapped elsewhere, and can be handed to another process. The memory manager of the device knows
// every mapping, which makes it device memory to copies, fills, kernels and pointer queries.
//
// A multicast object has no memory of its own: an address in it stands for the memory each device
// of its team has bound there, and only PTX's multimem instructions may use it.

#include "cuda_driver/cuda_driver_internal.h"
#include "vgre/common/os_backend.h"
#include "vgre/common/platform.h"
#include "vgre/core/device_residency.h"
#include "vgre/core/memory_manager.h"

#include <algorithm>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <vector>

#if defined(__linux__)
#  include <sys/syscall.h>
#endif

using CUmemGenericAllocationHandle = unsigned long long;
using CUmemLocation = vgre::api::cudaMemLocation;
using CUmemAccessDesc = vgre::api::cudaMemAccessDesc;

struct CUmemAllocationProp {
  int type;                   // 1: pinned
  int requestedHandleTypes;   // 1: file descriptor, 2: Win32 handle, 4: KMT handle, 8: fabric
  CUmemLocation location;
  void *win32HandleMetaData;  // OBJECT_ATTRIBUTES
  struct {
    unsigned char compressionType;
    unsigned char gpuDirectRDMACapable;
    unsigned short usage;     // 1: tile pool, 2: hardware decompression
    unsigned char reserved[4];
  } allocFlags;
};
static_assert(sizeof(CUmemAllocationProp) == 32, "cuda.h's struct");

struct CUmulticastObjectProp {
  unsigned int numDevices;
  size_t size;
  unsigned long long handleTypes;
  unsigned long long flags;
};
static_assert(sizeof(CUmulticastObjectProp) == 32, "cuda.h's struct");

namespace {
using vgre::VGREResult;
using vgre::api::CUDAInterceptor;
using vgre::core::MemoryManager;
using vgre::core::RuntimeEngine;

constexpr size_t kGranularity = size_t{2} << 20;   // as on NVIDIA's GPUs
constexpr int kPinned = 1;
constexpr int kDevice = 1, kHost = 2, kHostNuma = 3, kHostNumaCurrent = 4;   // CUmemLocationType
constexpr int kAllHandleTypes = 15;                                          // CUmemAllocationHandleType
constexpr unsigned kRead = 1, kReadWrite = 3;                                // CUmemAccess_flags
#if defined(_WIN32)
constexpr int kExportable = 2;   // a HANDLE
#else
constexpr int kExportable = 1;   // a file descriptor
#endif

bool granular(size_t n) { return n % kGranularity == 0; }

// ── The address space ───────────────────────────────────────────────────────

#if defined(_WIN32)
// Windows 10 1803 has these; the SDKs that declare them do not all agree on how to link them.
struct Placeholders {
  using Alloc = PVOID(WINAPI *)(HANDLE, PVOID, SIZE_T, ULONG, ULONG, void *, ULONG);
  using Map = PVOID(WINAPI *)(HANDLE, HANDLE, PVOID, ULONG64, SIZE_T, ULONG, ULONG, void *, ULONG);
  using Unmap = BOOL(WINAPI *)(HANDLE, PVOID, ULONG);
  Alloc alloc = nullptr;
  Map map = nullptr;
  Unmap unmap = nullptr;

  static const Placeholders &get() {
    static const Placeholders functions = [] {
      Placeholders p;
      if (HMODULE dll = LoadLibraryW(L"kernelbase.dll")) {
        p.alloc = reinterpret_cast<Alloc>(reinterpret_cast<void *>(GetProcAddress(dll, "VirtualAlloc2")));
        p.map = reinterpret_cast<Map>(reinterpret_cast<void *>(GetProcAddress(dll, "MapViewOfFile3")));
        p.unmap = reinterpret_cast<Unmap>(reinterpret_cast<void *>(GetProcAddress(dll, "UnmapViewOfFile2")));
      }
      return p;
    }();
    return functions;
  }
  explicit operator bool() const { return alloc && map && unmap; }
};
constexpr ULONG kCoalesce = 0x1, kPreserve = 0x2, kReplace = 0x4000, kReservePlaceholder = 0x40000;   // winnt.h
#endif

bool placesMappings() {
#if defined(_WIN32)
  return static_cast<bool>(Placeholders::get());
#else
  return true;
#endif
}

// `size` bytes of address space nothing may touch, at `wanted` if that is free.
void *reserveRange(size_t size, size_t alignment, void *wanted) {
  const auto aligned = [alignment](const void *p) { return reinterpret_cast<uintptr_t>(p) % alignment == 0; };
#if defined(_WIN32)
  const auto &os = Placeholders::get();
  constexpr ULONG kind = MEM_RESERVE | kReservePlaceholder;
  if (wanted && aligned(wanted))
    if (void *p = os.alloc(GetCurrentProcess(), wanted, size, kind, PAGE_NOACCESS, nullptr, 0)) return p;
  MEM_ADDRESS_REQUIREMENTS where{};
  where.Alignment = alignment;
  MEM_EXTENDED_PARAMETER parameter{};
  parameter.Type = MemExtendedParameterAddressRequirements;
  parameter.Pointer = &where;
  return os.alloc(GetCurrentProcess(), nullptr, size, kind, PAGE_NOACCESS, &parameter, 1);
#else
  constexpr int flags = MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE;
  if (wanted && aligned(wanted)) {   // without MAP_FIXED an address in use is not taken away
    void *p = ::mmap(wanted, size, PROT_NONE, flags, -1, 0);
    if (p == wanted) return p;
    if (p != MAP_FAILED) ::munmap(p, size);
  }
  if (size > SIZE_MAX - alignment) return nullptr;
  void *raw = ::mmap(nullptr, size + alignment, PROT_NONE, flags, -1, 0);
  if (raw == MAP_FAILED) return nullptr;
  auto *from = static_cast<uint8_t *>(raw);
  const size_t lead = (alignment - reinterpret_cast<uintptr_t>(from) % alignment) % alignment;
  if (lead) ::munmap(from, lead);
  if (alignment - lead) ::munmap(from + lead + size, alignment - lead);
  return from + lead;
#endif
}

void releaseRange(void *base, size_t size) {
#if defined(_WIN32)
  (void)size;
  VirtualFree(base, 0, MEM_RELEASE);
#else
  ::munmap(base, size);
#endif
}

bool protect(void *at, size_t size, unsigned access) {
#if defined(_WIN32)
  DWORD was = 0;
  return VirtualProtect(at, size, access == kReadWrite ? PAGE_READWRITE : access ? PAGE_READONLY : PAGE_NOACCESS, &was) != 0;
#else
  return ::mprotect(at, size, access == kReadWrite ? PROT_READ | PROT_WRITE : access ? PROT_READ : PROT_NONE) == 0;
#endif
}

// ── Physical memory ─────────────────────────────────────────────────────────

// Follows the memory in its object, so that a process that imports it knows what it is.
struct Description {
  uint64_t magic;
  uint64_t size;
  int handleTypes;
  int locationType;
  int locationId;
  int reserved;
};
constexpr uint64_t kMagic = 0x31304d4d56455247ull;

struct Physical {
  vgre::os::SharedMemory memory;
  uint64_t size = 0;
  CUmemAllocationProp prop{};
  uint64_t serial = MemoryManager::nextSerial();
  bool imported = false;   // another process, or another handle here, may have it mapped too
  int charged = -1;        // the device whose memory it uses up
  std::vector<uint8_t *> mappedAt;

  Physical() = default;
  Physical(const Physical &) = delete;
  Physical &operator=(const Physical &) = delete;
  ~Physical() {
    auto &engine = RuntimeEngine::instance();
    if (charged >= 0 && engine.isInitialized()) engine.getMemoryManager(charged).refund(size);
  }
  bool onHost() const { return prop.location.type != kDevice; }
};

// ── Multicast objects ───────────────────────────────────────────────────────

struct Multicast {
  struct Bound {
    int device;
    uint64_t offset, size;         // in the object
    std::shared_ptr<void> memory;  // the device's
  };
  CUmulticastObjectProp prop{};
  std::vector<int> devices;
  std::vector<Bound> bound;
};

// ── What there is ───────────────────────────────────────────────────────────

struct Object {   // what a CUmemGenericAllocationHandle stands for
  std::shared_ptr<Physical> memory;
  std::shared_ptr<Multicast> team;
};
struct Handle {
  Object object;
  int references = 1;
};
struct Mapping {
  size_t size = 0;
  uint64_t offset = 0;
  CUmemGenericAllocationHandle handle = 0;
  Object object;
  std::map<int, unsigned> access;   // by device; -1: the host

  unsigned accessOfAny() const {
    unsigned flags = 0;
    for (const auto &[location, f] : access) flags |= f;
    return flags;
  }
};

struct State {
  std::shared_mutex mutex;   // taken before the engine's and a memory manager's
  std::condition_variable_any teamComplete;
  std::map<uint8_t *, size_t> reserved;
  std::map<uint8_t *, Mapping> mappings;
  std::unordered_map<CUmemGenericAllocationHandle, Handle> handles;
  CUmemGenericAllocationHandle nextHandle = 1;
  // Where multicast objects are mapped, and what is bound to them. Kernels look here, so nothing
  // else is locked or waited for while this is held.
  struct Route {
    size_t size;
    uint64_t offset;
    std::shared_ptr<Multicast> team;
  };
  std::shared_mutex routesMutex;
  std::map<uint8_t *, Route> routes;
};
State &state() {
  static State *const s = new State;   // worker threads outlive static destruction
  return *s;
}
using Changing = std::unique_lock<std::shared_mutex>;
using Reading = std::shared_lock<std::shared_mutex>;

CUmemGenericAllocationHandle addHandle(State &s, Object object) {
  const auto handle = s.nextHandle++;
  s.handles[handle].object = std::move(object);
  return handle;
}

Handle *findHandle(State &s, CUmemGenericAllocationHandle handle) {
  const auto it = s.handles.find(handle);
  return it == s.handles.end() ? nullptr : &it->second;
}

template <typename Ranges>   // the entry of a map by address whose range has `p`
auto entryAt(Ranges &ranges, const uint8_t *p) {
  auto it = ranges.upper_bound(const_cast<uint8_t *>(p));
  return it == ranges.begin() ? ranges.end() : std::prev(it);
}
std::map<uint8_t *, Mapping>::iterator mappingOf(State &s, const void *p) {
  const auto it = entryAt(s.mappings, static_cast<const uint8_t *>(p));
  return it != s.mappings.end() && static_cast<const uint8_t *>(p) < it->first + it->second.size ? it : s.mappings.end();
}

// Tells the device's memory manager about a mapping as it is now.
void publish(uint8_t *at, const Mapping &m) {
  const Physical &memory = *m.object.memory;
  vgre::core::Mapping known;
  known.access = m.accessOfAny();
  known.host = memory.onHost();
  known.handleTypes = memory.prop.requestedHandleTypes;
  known.physical = memory.serial;
  known.aliased = memory.imported;
  for (uint8_t *other : memory.mappedAt) {
    const Mapping &o = state().mappings.at(other);
    if (other != at && o.offset < m.offset + m.size && m.offset < o.offset + o.size) known.aliased = true;
  }
  // One manager for all: mappings of several devices' memory next to each other are one range.
  RuntimeEngine::instance().getMemoryManager(0).setMapping(at, m.size, memory.onHost() ? 0 : memory.prop.location.id, known);
}
void publishAll(const Physical &memory) {   // one mapping more or less can change what the others are
  for (uint8_t *at : memory.mappedAt) publish(at, state().mappings.at(at));
}

CUresult ready() { return toCU(CUDAInterceptor::instance().useDevice()); }
int deviceCount() { return RuntimeEngine::instance().getDeviceCount(); }

bool numaNodeExists(int node) {
  if (node <= 0) return node == 0;
#if defined(__linux__)
  return ::access(("/sys/devices/system/node/node" + std::to_string(node)).c_str(), F_OK) == 0;
#else
  return false;
#endif
}

// The view of `m` in its reserved range [`at`, `at` + m.size), which nothing may touch yet.
bool place(State &s, uint8_t *at, const Mapping &m) {
#if defined(_WIN32)
  // the range has to be a placeholder of its own
  const auto range = entryAt(s.reserved, at);
  uint8_t *from = range->first, *to = range->first + range->second;
  const auto next = s.mappings.lower_bound(at);
  if (next != s.mappings.end()) to = std::min(to, next->first);
  if (next != s.mappings.begin()) from = std::max(from, std::prev(next)->first + std::prev(next)->second.size);
  if ((from != at || to != at + m.size) && !VirtualFree(at, m.size, MEM_RELEASE | kPreserve)) return false;
  if (!m.object.memory) return true;
  if (!Placeholders::get().map(static_cast<HANDLE>(m.object.memory->memory.handle()), GetCurrentProcess(), at, m.offset,
                               m.size, kReplace, PAGE_READWRITE, nullptr, 0))
    return false;
  return protect(at, m.size, 0);
#else
  (void)s;
  if (!m.object.memory) return true;
  const Physical &memory = *m.object.memory;
  if (::mmap(at, m.size, PROT_NONE, MAP_SHARED | MAP_FIXED, memory.memory.descriptor(), static_cast<off_t>(m.offset)) != at)
    return false;
#  if defined(__linux__) && defined(SYS_mbind)
  if (memory.prop.location.type == kHostNuma && memory.prop.location.id > 0 && memory.prop.location.id < 64) {
    const unsigned long nodes = 1ul << memory.prop.location.id;
    (void)::syscall(SYS_mbind, at, m.size, 1 /* MPOL_PREFERRED */, &nodes, 65ul, 0u);
  }
#  endif
  return true;
#endif
}

// Turns the range of a mapping back into reserved addresses. The mapping is no longer listed.
bool clear(State &s, uint8_t *at, size_t size, bool hasView) {
#if defined(_WIN32)
  if (hasView && !Placeholders::get().unmap(GetCurrentProcess(), at, kPreserve)) return false;
  // free ranges next to each other are one placeholder again
  const auto range = entryAt(s.reserved, at);
  uint8_t *from = range->first, *to = range->first + range->second;
  const auto next = s.mappings.lower_bound(at);
  if (next != s.mappings.end()) to = std::min(to, next->first);
  if (next != s.mappings.begin()) from = std::max(from, std::prev(next)->first + std::prev(next)->second.size);
  return (from == at && to == at + size) || VirtualFree(from, static_cast<size_t>(to - from), MEM_RELEASE | kCoalesce) != 0;
#else
  (void)s;
  return !hasView || ::mmap(at, size, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED, -1, 0) == at;
#endif
}

// The devices' memory behind a multicast address (MemoryManager::multicastLookup).
bool multicastTargets(const void *address, size_t bytes, std::vector<void *> &targets) {
  targets.clear();
  State &s = state();
  const Reading lock(s.routesMutex);
  const auto it = entryAt(s.routes, static_cast<const uint8_t *>(address));
  if (it == s.routes.end()) return false;
  const uint64_t into = static_cast<uint64_t>(static_cast<const uint8_t *>(address) - it->first);
  if (into >= it->second.size) return false;
  const uint64_t offset = it->second.offset + into;
  for (const auto &b : it->second.team->bound)
    if (offset >= b.offset && offset + bytes <= b.offset + b.size)
      targets.push_back(static_cast<uint8_t *>(b.memory.get()) + (offset - b.offset));
  return !targets.empty();
}

// Every device of the team has to be there before memory is bound or the object mapped: waits for
// another thread to add them. Null if the handle goes meanwhile.
std::shared_ptr<Multicast> completeTeam(State &s, Changing &lock, CUmemGenericAllocationHandle handle) {
  std::shared_ptr<Multicast> team;
  s.teamComplete.wait(lock, [&] {
    const Handle *h = findHandle(s, handle);
    team = h ? h->object.team : nullptr;
    return !team || team->devices.size() == team->prop.numDevices;
  });
  return team;
}

CUresult bind(Multicast &team, uint64_t mcOffset, int device, uint64_t size, std::shared_ptr<void> memory) {
  if (!memory) return CUDA_ERROR_OUT_OF_MEMORY;
  if (std::find(team.devices.begin(), team.devices.end(), device) == team.devices.end()) return CUDA_ERROR_INVALID_DEVICE;
  for (const auto &b : team.bound)
    if (b.device == device && b.offset < mcOffset + size && mcOffset < b.offset + b.size) return CUDA_ERROR_INVALID_VALUE;
  const Changing lock(state().routesMutex);
  team.bound.push_back({device, mcOffset, size, std::move(memory)});
  MemoryManager::multicastLookup.store(&multicastTargets, std::memory_order_release);
  return CUDA_SUCCESS;
}

bool fits(uint64_t offset, uint64_t size, uint64_t whole) { return size && size <= whole && offset <= whole - size; }
} // namespace

extern "C" {

// ── Address ranges ──────────────────────────────────────────────────────────

CUresult cuMemAddressReserve(CUdeviceptr *ptr, size_t size, size_t alignment, CUdeviceptr addr, unsigned long long flags) {
  VGRE_HOST_ACCESS();
  if (auto err = ready()) return err;
  const size_t page = vgre::os::page_size();
  if (!ptr || size == 0 || size % page || flags || (alignment & (alignment - 1)) || reinterpret_cast<uintptr_t>(addr) % page)
    return CUDA_ERROR_INVALID_VALUE;
  if (!placesMappings()) return CUDA_ERROR_NOT_SUPPORTED;
  auto *base = static_cast<uint8_t *>(reserveRange(size, std::max(alignment, kGranularity), addr));
  if (!base) return CUDA_ERROR_OUT_OF_MEMORY;
  State &s = state();
  const Changing lock(s.mutex);
  s.reserved[base] = size;
  *ptr = base;
  return CUDA_SUCCESS;
}

CUresult cuMemAddressFree(CUdeviceptr ptr, size_t size) {
  VGRE_HOST_ACCESS();
  State &s = state();
  const Changing lock(s.mutex);
  auto *base = static_cast<uint8_t *>(ptr);
  const auto range = s.reserved.find(base);
  if (range == s.reserved.end() || range->second != size) return CUDA_ERROR_INVALID_VALUE;
  const auto mapped = s.mappings.lower_bound(base);
  if (mapped != s.mappings.end() && mapped->first < base + size) return CUDA_ERROR_INVALID_VALUE;
  releaseRange(base, size);
  s.reserved.erase(range);
  return CUDA_SUCCESS;
}

// ── Physical memory ─────────────────────────────────────────────────────────

CUresult cuMemCreate(CUmemGenericAllocationHandle *handle, size_t size, const CUmemAllocationProp *prop,
                     unsigned long long flags) {
  VGRE_HOST_ACCESS();
  if (auto err = ready()) return err;
  if (!handle || !prop || flags || size == 0 || !granular(size) || prop->type != kPinned ||
      (prop->requestedHandleTypes & ~kAllHandleTypes) || prop->allocFlags.compressionType > 1 || (prop->allocFlags.usage & ~3))
    return CUDA_ERROR_INVALID_VALUE;
  if (prop->location.type == kDevice) {
    if (prop->location.id < 0 || prop->location.id >= deviceCount()) return CUDA_ERROR_INVALID_DEVICE;
  } else if (prop->location.type != kHostNuma || !numaNodeExists(prop->location.id)) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  // GPUDirect RDMA, hardware decompression and sparse arrays are not there, and their attributes say so.
  if ((prop->requestedHandleTypes & ~kExportable) || prop->allocFlags.gpuDirectRDMACapable || prop->allocFlags.usage)
    return CUDA_ERROR_NOT_SUPPORTED;

  void *security = nullptr;
#if defined(_WIN32)
  struct ObjectAttributes {   // ntdef.h
    ULONG length;
    HANDLE root;
    void *name;
    ULONG attributes;
    void *descriptor;
    void *quality;
  };
  SECURITY_ATTRIBUTES attributes{sizeof(SECURITY_ATTRIBUTES), nullptr, FALSE};
  if (prop->win32HandleMetaData) {
    attributes.lpSecurityDescriptor = static_cast<const ObjectAttributes *>(prop->win32HandleMetaData)->descriptor;
    security = &attributes;
  }
#else
  if (prop->win32HandleMetaData) return CUDA_ERROR_INVALID_VALUE;
#endif

  auto made = std::make_shared<Physical>();
  made->size = size;
  made->prop = *prop;
  made->prop.win32HandleMetaData = nullptr;
  made->prop.allocFlags.compressionType = 0;   // a hint: whoever asks is told it is not compressed
  if (!made->onHost()) {
    const int device = prop->location.id;
    if (!RuntimeEngine::instance().getMemoryManager(device).charge(size)) return CUDA_ERROR_OUT_OF_MEMORY;
    made->charged = device;
  }
  if (!made->memory.create(size + sizeof(Description), security)) return CUDA_ERROR_OUT_OF_MEMORY;
  if (prop->requestedHandleTypes) {
    const auto view = made->memory.map(size, sizeof(Description));
    if (!view) return CUDA_ERROR_OUT_OF_MEMORY;
    const Description d{kMagic, size, prop->requestedHandleTypes, prop->location.type, prop->location.id, 0};
    std::memcpy(view.get(), &d, sizeof(d));
  }
  State &s = state();
  const Changing lock(s.mutex);
  *handle = addHandle(s, {std::move(made), nullptr});
  return CUDA_SUCCESS;
}

CUresult cuMemRelease(CUmemGenericAllocationHandle handle) {
  VGRE_HOST_ACCESS();
  State &s = state();
  Object last;   // freed after the lock
  const Changing lock(s.mutex);
  Handle *h = findHandle(s, handle);
  if (!h) return CUDA_ERROR_INVALID_VALUE;
  if (--h->references == 0) {
    last = std::move(h->object);
    s.handles.erase(handle);
    s.teamComplete.notify_all();
  }
  return CUDA_SUCCESS;
}

CUresult cuMemRetainAllocationHandle(CUmemGenericAllocationHandle *handle, void *addr) {
  VGRE_HOST_ACCESS();
  if (!handle || !addr) return CUDA_ERROR_INVALID_VALUE;
  State &s = state();
  const Changing lock(s.mutex);
  const auto it = mappingOf(s, addr);
  if (it == s.mappings.end()) return CUDA_ERROR_INVALID_VALUE;
  const auto [known, isNew] = s.handles.try_emplace(it->second.handle);   // it may have been released since
  if (isNew) known->second.object = it->second.object;
  else ++known->second.references;
  *handle = it->second.handle;
  return CUDA_SUCCESS;
}

CUresult cuMemGetAllocationGranularity(size_t *granularity, const CUmemAllocationProp *prop, int option) {
  VGRE_HOST_ACCESS();
  if (!granularity || !prop || option < 0 || option > 1) return CUDA_ERROR_INVALID_VALUE;
  *granularity = kGranularity;
  return CUDA_SUCCESS;
}

CUresult cuMemGetAllocationPropertiesFromHandle(CUmemAllocationProp *prop, CUmemGenericAllocationHandle handle) {
  VGRE_HOST_ACCESS();
  State &s = state();
  const Reading lock(s.mutex);
  const Handle *h = findHandle(s, handle);
  if (!prop || !h || !h->object.memory) return CUDA_ERROR_INVALID_VALUE;
  *prop = h->object.memory->prop;
  return CUDA_SUCCESS;
}

// ── Mappings ────────────────────────────────────────────────────────────────

CUresult cuMemMap(CUdeviceptr ptr, size_t size, size_t offset, CUmemGenericAllocationHandle handle, unsigned long long flags) {
  VGRE_HOST_ACCESS();
  auto *at = static_cast<uint8_t *>(ptr);
  if (!at || size == 0 || flags || !granular(reinterpret_cast<uintptr_t>(at)) || !granular(size) || !granular(offset))
    return CUDA_ERROR_INVALID_VALUE;
  State &s = state();
  Changing lock(s.mutex);
  Mapping m;
  m.size = size;
  m.offset = offset;
  m.handle = handle;
  m.object.team = completeTeam(s, lock, handle);
  const Handle *h = findHandle(s, handle);
  if (!h) return CUDA_ERROR_INVALID_VALUE;
  m.object = h->object;
  if (!fits(offset, size, m.object.team ? m.object.team->prop.size : m.object.memory->size)) return CUDA_ERROR_INVALID_VALUE;

  const auto range = entryAt(s.reserved, at);
  if (range == s.reserved.end() || !fits(static_cast<uint64_t>(at - range->first), size, range->second))
    return CUDA_ERROR_INVALID_VALUE;
  const auto next = s.mappings.lower_bound(at);
  if ((next != s.mappings.end() && next->first < at + size) || mappingOf(s, at) != s.mappings.end())
    return CUDA_ERROR_INVALID_VALUE;

  if (!place(s, at, m)) return CUDA_ERROR_OUT_OF_MEMORY;
  const auto memory = m.object.memory;
  if (m.object.team) {
    const Changing routing(s.routesMutex);
    s.routes[at] = {size, offset, m.object.team};
  }
  s.mappings[at] = std::move(m);
  if (memory) {
    memory->mappedAt.push_back(at);
    publishAll(*memory);
  }
  return CUDA_SUCCESS;
}

CUresult cuMemUnmap(CUdeviceptr ptr, size_t size) {
  VGRE_HOST_ACCESS();
  if (auto err = ready()) return err;
  RuntimeEngine::instance().waitDevices();   // what the devices still do with the memory comes first
  auto *at = static_cast<uint8_t *>(ptr);
  State &s = state();
  std::vector<Object> last;   // freed after the lock
  const Changing lock(s.mutex);
  // whole mappings that follow each other
  auto end = s.mappings.find(at);
  size_t covered = 0;
  while (covered < size && end != s.mappings.end() && end->first == at + covered) {
    covered += end->second.size;
    ++end;
  }
  if (size == 0 || covered != size) return CUDA_ERROR_INVALID_VALUE;
  for (auto it = s.mappings.find(at); it != end;) {
    uint8_t *const where = it->first;
    const Mapping m = std::move(it->second);
    it = s.mappings.erase(it);
    if (auto &memory = m.object.memory) {
      RuntimeEngine::instance().getMemoryManager(0).removeMapping(where);
      memory->mappedAt.erase(std::find(memory->mappedAt.begin(), memory->mappedAt.end(), where));
      publishAll(*memory);
    } else {
      const Changing routing(s.routesMutex);
      s.routes.erase(where);
    }
    const bool cleared = clear(s, where, m.size, m.object.memory != nullptr);
    last.push_back(m.object);
    if (!cleared) return CUDA_ERROR_OPERATING_SYSTEM;
  }
  return CUDA_SUCCESS;
}

CUresult cuMemSetAccess(CUdeviceptr ptr, size_t size, const CUmemAccessDesc *desc, size_t count) {
  VGRE_HOST_ACCESS();
  if (auto err = ready()) return err;
  if (!ptr || size == 0 || !desc || count == 0) return CUDA_ERROR_INVALID_VALUE;
  RuntimeEngine::instance().waitDevices();
  auto *at = static_cast<uint8_t *>(ptr);
  State &s = state();
  const Changing lock(s.mutex);
  std::vector<std::map<uint8_t *, Mapping>::iterator> found;
  size_t covered = 0;
  for (auto it = s.mappings.find(at); covered < size && it != s.mappings.end() && it->first == at + covered; ++it) {
    covered += it->second.size;
    found.push_back(it);
  }
  if (covered != size) return CUDA_ERROR_INVALID_VALUE;
  for (size_t i = 0; i < count; ++i) {
    const auto &where = desc[i].location;
    if (desc[i].flags != 0 && desc[i].flags != static_cast<int>(kRead) && desc[i].flags != static_cast<int>(kReadWrite))
      return CUDA_ERROR_INVALID_VALUE;
    if (where.type == kDevice) {
      if (where.id < 0 || where.id >= deviceCount()) return CUDA_ERROR_INVALID_DEVICE;
    } else if (where.type >= kHost && where.type <= kHostNumaCurrent) {   // only the host's own memory
      for (const auto &it : found)
        if (!it->second.object.memory || !it->second.object.memory->onHost()) return CUDA_ERROR_INVALID_VALUE;
    } else {
      return CUDA_ERROR_INVALID_VALUE;
    }
  }
  for (const auto &it : found) {
    Mapping &m = it->second;
    for (size_t i = 0; i < count; ++i)
      m.access[desc[i].location.type == kDevice ? desc[i].location.id : -1] = static_cast<unsigned>(desc[i].flags);
    if (!m.object.memory) continue;   // a multicast address leads to other memory
    if (!protect(it->first, m.size, m.accessOfAny())) return CUDA_ERROR_OPERATING_SYSTEM;
    publish(it->first, m);
  }
  return CUDA_SUCCESS;
}

CUresult cuMemGetAccess(unsigned long long *flags, const CUmemLocation *location, CUdeviceptr ptr) {
  VGRE_HOST_ACCESS();
  if (!flags || !location || !ptr) return CUDA_ERROR_INVALID_VALUE;
  int where = -1;
  if (location->type == kDevice) {
    if (location->id < 0 || location->id >= deviceCount()) return CUDA_ERROR_INVALID_DEVICE;
    where = location->id;
  } else if (location->type < kHost || location->type > kHostNumaCurrent) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  State &s = state();
  const Reading lock(s.mutex);
  const auto it = mappingOf(s, ptr);
  if (it == s.mappings.end()) return CUDA_ERROR_INVALID_VALUE;
  const auto set = it->second.access.find(where);
  *flags = set == it->second.access.end() ? 0 : set->second;
  return CUDA_SUCCESS;
}

// ── Other processes ─────────────────────────────────────────────────────────

CUresult cuMemExportToShareableHandle(void *shareableHandle, CUmemGenericAllocationHandle handle, int handleType,
                                      unsigned long long flags) {
  VGRE_HOST_ACCESS();
  State &s = state();
  const Reading lock(s.mutex);
  const Handle *h = findHandle(s, handle);
  if (!shareableHandle || flags || !h || !h->object.memory || handleType <= 0 || (handleType & (handleType - 1)) ||
      !(h->object.memory->prop.requestedHandleTypes & handleType))
    return CUDA_ERROR_INVALID_VALUE;
  return h->object.memory->memory.share(shareableHandle) ? CUDA_SUCCESS : CUDA_ERROR_OPERATING_SYSTEM;
}

CUresult cuMemImportFromShareableHandle(CUmemGenericAllocationHandle *handle, void *osHandle, int shHandleType) {
  VGRE_HOST_ACCESS();
  if (auto err = ready()) return err;
  if (!handle || shHandleType <= 0 || (shHandleType & ~kAllHandleTypes) || (shHandleType & (shHandleType - 1)))
    return CUDA_ERROR_INVALID_VALUE;
  if (shHandleType != kExportable) return CUDA_ERROR_NOT_SUPPORTED;
  auto made = std::make_shared<Physical>();
#if defined(_WIN32)
  if (!osHandle || !made->memory.open(osHandle, nullptr)) return CUDA_ERROR_INVALID_VALUE;
#else
  const int fd = ::fcntl(static_cast<int>(reinterpret_cast<intptr_t>(osHandle)), F_DUPFD_CLOEXEC, 0);   // the caller keeps its own
  if (fd < 0) return CUDA_ERROR_INVALID_VALUE;
  if (!made->memory.open(fd, 0)) {
    ::close(fd);
    return CUDA_ERROR_INVALID_VALUE;
  }
#endif
  const uint64_t whole = made->memory.size();
  made->size = whole - whole % kGranularity;
  if (!made->size) return CUDA_ERROR_NOT_SUPPORTED;
  made->imported = true;
  made->prop.type = kPinned;
  made->prop.requestedHandleTypes = kExportable;
  made->prop.location = {kDevice, RuntimeEngine::instance().getDeviceId()};
  Description d{};
  if (whole - made->size >= sizeof(d)) {
    const auto view = made->memory.map(made->size, sizeof(d));
    if (!view) return CUDA_ERROR_INVALID_VALUE;
    std::memcpy(&d, view.get(), sizeof(d));
    const bool known = d.locationType == kHostNuma || (d.locationType == kDevice && d.locationId >= 0 && d.locationId < deviceCount());
    if (d.magic == kMagic && d.size == made->size && known) {
      made->prop.requestedHandleTypes = d.handleTypes;
      made->prop.location = {d.locationType, d.locationId};
    }
  }
  State &s = state();
  const Changing lock(s.mutex);
  *handle = addHandle(s, {std::move(made), nullptr});
  return CUDA_SUCCESS;
}

// A dma-buf is a Linux GPU driver's: CU_DEVICE_ATTRIBUTE_DMA_BUF_SUPPORTED is 0.
CUresult cuMemGetHandleForAddressRange(void *handle, CUdeviceptr dptr, size_t size, int handleType, unsigned long long flags) {
  VGRE_HOST_ACCESS();
  if (!handle || !dptr || size == 0 || handleType != 1 || flags > 1) return CUDA_ERROR_INVALID_VALUE;
  return CUDA_ERROR_NOT_SUPPORTED;
}

// ── Multicast objects ───────────────────────────────────────────────────────

CUresult cuMulticastGetGranularity(size_t *granularity, const CUmulticastObjectProp *prop, int option) {
  VGRE_HOST_ACCESS();
  if (!granularity || !prop || option < 0 || option > 1) return CUDA_ERROR_INVALID_VALUE;
  *granularity = kGranularity;
  return CUDA_SUCCESS;
}

CUresult cuMulticastCreate(CUmemGenericAllocationHandle *mcHandle, const CUmulticastObjectProp *prop) {
  VGRE_HOST_ACCESS();
  if (auto err = ready()) return err;
  if (!mcHandle || !prop || prop->numDevices == 0 || prop->numDevices > static_cast<unsigned>(deviceCount()) ||
      prop->size == 0 || !granular(prop->size) || prop->flags || (prop->handleTypes & ~uint64_t{kAllHandleTypes}))
    return CUDA_ERROR_INVALID_VALUE;
  if (prop->handleTypes) return CUDA_ERROR_NOT_SUPPORTED;   // a team is one process's
  auto team = std::make_shared<Multicast>();
  team->prop = *prop;
  State &s = state();
  const Changing lock(s.mutex);
  *mcHandle = addHandle(s, {nullptr, std::move(team)});
  return CUDA_SUCCESS;
}

CUresult cuMulticastAddDevice(CUmemGenericAllocationHandle mcHandle, CUdevice dev) {
  VGRE_HOST_ACCESS();
  State &s = state();
  const Changing lock(s.mutex);
  const Handle *h = findHandle(s, mcHandle);
  if (!h || !h->object.team) return CUDA_ERROR_INVALID_VALUE;
  if (dev < 0 || dev >= deviceCount()) return CUDA_ERROR_INVALID_DEVICE;
  Multicast &team = *h->object.team;
  if (team.devices.size() == team.prop.numDevices ||
      std::find(team.devices.begin(), team.devices.end(), dev) != team.devices.end())
    return CUDA_ERROR_INVALID_VALUE;
  team.devices.push_back(dev);
  s.teamComplete.notify_all();
  return CUDA_SUCCESS;
}

CUresult cuMulticastBindMem(CUmemGenericAllocationHandle mcHandle, size_t mcOffset, CUmemGenericAllocationHandle memHandle,
                            size_t memOffset, size_t size, unsigned long long flags) {
  VGRE_HOST_ACCESS();
  if (flags || !granular(mcOffset) || !granular(memOffset) || !granular(size)) return CUDA_ERROR_INVALID_VALUE;
  State &s = state();
  Changing lock(s.mutex);
  const auto team = completeTeam(s, lock, mcHandle);
  const Handle *h = findHandle(s, memHandle);
  if (!team || !h || !h->object.memory || h->object.memory->onHost() || !fits(mcOffset, size, team->prop.size) ||
      !fits(memOffset, size, h->object.memory->size))
    return CUDA_ERROR_INVALID_VALUE;
  const auto memory = h->object.memory;
  auto view = memory->memory.map(memOffset, size);
  if (!view) return CUDA_ERROR_OUT_OF_MEMORY;
  void *const p = view.get();   // the memory lives, and counts against its device, as long as it is bound
  return bind(*team, mcOffset, memory->prop.location.id, size, {p, [memory, view](void *) {}});
}

CUresult cuMulticastBindAddr(CUmemGenericAllocationHandle mcHandle, size_t mcOffset, CUdeviceptr memptr, size_t size,
                             unsigned long long flags) {
  VGRE_HOST_ACCESS();
  if (flags || !memptr || !granular(mcOffset) || !granular(size)) return CUDA_ERROR_INVALID_VALUE;
  CUDAInterceptor::PointerInfo info;   // cudaMallocAsync's memory stays the pool's
  const bool pooled = CUDAInterceptor::instance().pointerInfo(memptr, info) && info.pool;
  State &s = state();
  Changing lock(s.mutex);
  const auto team = completeTeam(s, lock, mcHandle);
  if (!team || !fits(mcOffset, size, team->prop.size)) return CUDA_ERROR_INVALID_VALUE;
  if (pooled) {
    if (!fits(static_cast<uint64_t>(static_cast<uint8_t *>(memptr) - static_cast<uint8_t *>(info.base)), size, info.size))
      return CUDA_ERROR_INVALID_VALUE;
    return bind(*team, mcOffset, info.device, size, {memptr, [](void *) {}});
  }
  const auto it = mappingOf(s, memptr);
  if (it == s.mappings.end() || !it->second.object.memory || it->second.object.memory->onHost()) return CUDA_ERROR_INVALID_VALUE;
  const uint64_t into = static_cast<uint64_t>(static_cast<uint8_t *>(memptr) - it->first);
  if (!granular(into) || !fits(into, size, it->second.size)) return CUDA_ERROR_INVALID_VALUE;
  const auto memory = it->second.object.memory;
  auto view = memory->memory.map(it->second.offset + into, size);
  if (!view) return CUDA_ERROR_OUT_OF_MEMORY;
  void *const p = view.get();
  return bind(*team, mcOffset, memory->prop.location.id, size, {p, [memory, view](void *) {}});
}

CUresult cuMulticastUnbind(CUmemGenericAllocationHandle mcHandle, CUdevice dev, size_t mcOffset, size_t size) {
  VGRE_HOST_ACCESS();
  if (auto err = ready()) return err;
  if (dev < 0 || dev >= deviceCount()) return CUDA_ERROR_INVALID_DEVICE;
  RuntimeEngine::instance().waitDevices();
  State &s = state();
  std::shared_ptr<void> last;   // freed after the lock
  const Changing lock(s.mutex);
  const Handle *h = findHandle(s, mcHandle);
  if (!h || !h->object.team) return CUDA_ERROR_INVALID_VALUE;
  const Changing routing(s.routesMutex);
  auto &bound = h->object.team->bound;
  const auto it = std::find_if(bound.begin(), bound.end(), [&](const Multicast::Bound &b) {
    return b.device == dev && b.offset == mcOffset && b.size == size;
  });
  if (it == bound.end()) return CUDA_ERROR_INVALID_VALUE;
  last = std::move(it->memory);
  bound.erase(it);
  return CUDA_SUCCESS;
}

} // extern "C"
