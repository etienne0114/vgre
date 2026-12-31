// Memory pools: stream-ordered allocation (cudaMallocAsync / cuMemAllocAsync and their pools),
// for the runtime and the driver API. The rules are described at MemPool, cuda_interceptor.h.

#include "vgre/api/cuda_interceptor.h"
#include "vgre/common/os_backend.h"
#include "vgre/core/device_residency.h"
#include "vgre/core/memory_manager.h"
#include "vgre/core/runtime_engine.h"
#include "vgre/core/scheduler.h"
#include "vgre/core/virtual_gpu_device.h"

#include <algorithm>
#include <chrono>
#include <cstring>

namespace vgre {
namespace api {

namespace {
constexpr int kPinned = 1, kDevice = 1, kReadWrite = 3;   // allocation type, location, access
#if defined(_WIN32)
constexpr int kExportable = 0;
#else
constexpr int kExportable = 1;                            // POSIX file descriptors
#endif

bool reached(const MemPool::Block &b) { return b.freed.wait_for(std::chrono::seconds(0)) == std::future_status::ready; }

// What cudaMemPoolPtrExportData holds.
struct ExportedBlock {
  uint64_t magic;
  uint64_t offset;   // in the pool's memory
  uint64_t size;
};
static_assert(sizeof(ExportedBlock) <= sizeof(cudaMemPoolPtrExportData), "driver_types.h's struct");
constexpr uint64_t kExportMagic = 0x4C4F4F5045524756ull;

// Makes `device` the current one for a while.
class OnDevice {
public:
  explicit OnDevice(int device) : was_(core::RuntimeEngine::instance().getDeviceId()), switched_(was_ != device) {
    if (switched_) (void)core::RuntimeEngine::instance().setDevice(device);
  }
  ~OnDevice() {
    if (switched_) (void)core::RuntimeEngine::instance().setDevice(was_);
  }

private:
  int was_;
  bool switched_;
};

#if !defined(_WIN32)
uint64_t wholePages(uint64_t size) {
  static const auto page = static_cast<uint64_t>(sysconf(_SC_PAGESIZE));
  return (size + page - 1) & ~(page - 1);
}
#endif
} // namespace

void CUDAInterceptor::settle() {
  if (cachedBlocks_.load(std::memory_order_relaxed)) {
    std::lock_guard<std::mutex> lock(poolMutex_);
    for (auto &pool : pools_)
      if (pool->reserved > pool->releaseThreshold || pool->destroyed)
        releaseBlocks(*pool, pool->destroyed ? 0 : pool->releaseThreshold);
    pools_.erase(std::remove_if(pools_.begin(), pools_.end(), [](const auto &p) { return p->destroyed && !p->reserved; }),
                 pools_.end());
  }
  if (core::MemoryManager::sharesMemory()) core::residency::hostAccess();
}

void CUDAInterceptor::releaseBlocks(MemPool &pool, uint64_t keep) {
  for (auto it = pool.cache.begin(); it != pool.cache.end() && pool.reserved > keep;) {
    if (!reached(it->second)) { ++it; continue; }
    void *ptr = it->second.ptr;
    (void)core::RuntimeEngine::instance().memoryManagerForHandle(ptr).free(ptr);
#if !defined(_WIN32)
    const auto at = pool.offsets.find(ptr);
    if (at != pool.offsets.end()) {
      if (!pool.imported) pool.file->discard(at->second, it->first);
      pool.offsets.erase(at);
    }
#endif
    pool.reserved -= it->first;
    pooled_.erase(ptr);
    --cachedBlocks_;
    it = pool.cache.erase(it);
  }
}

// ── Pools of a device ───────────────────────────────────────────────────────
cudaError_t CUDAInterceptor::defaultPool(cudaMemPool_t *pool, int device) {
  cudaMemPool_t &p = defaultPools_[device];
  if (!p) {
    pools_.push_back(std::make_unique<MemPool>());
    p = pools_.back().get();
    p->isDefault = true;
    p->props.allocType = kPinned;
    p->props.location = {kDevice, device};
  }
  *pool = p;
  return cudaSuccess;
}

cudaError_t CUDAInterceptor::deviceGetDefaultMemPool(cudaMemPool_t *pool, int device) {
  int count = 0;
  if (auto err = getDeviceCount(&count)) return err;
  if (!pool) return cudaErrorInvalidValue;
  if (device < 0 || device >= count) return cudaErrorInvalidDevice;
  std::lock_guard<std::mutex> lock(poolMutex_);
  return defaultPool(pool, device);
}

cudaError_t CUDAInterceptor::deviceGetMemPool(cudaMemPool_t *pool, int device) {
  if (auto err = deviceGetDefaultMemPool(pool, device)) return err;
  std::lock_guard<std::mutex> lock(poolMutex_);
  const auto current = currentPools_.find(device);
  if (current != currentPools_.end()) *pool = current->second;
  return cudaSuccess;
}

static bool isPool(const std::vector<std::unique_ptr<MemPool>> &pools, const MemPool *pool) {
  return std::any_of(pools.begin(), pools.end(), [&](const auto &p) { return p.get() == pool && !p->destroyed; });
}

cudaError_t CUDAInterceptor::deviceSetMemPool(int device, cudaMemPool_t pool) {
  int count = 0;
  if (auto err = getDeviceCount(&count)) return err;
  if (device < 0 || device >= count) return cudaErrorInvalidDevice;
  std::lock_guard<std::mutex> lock(poolMutex_);
  if (!isPool(pools_, pool) || pool->imported || pool->props.location.id != device) return cudaErrorInvalidValue;
  currentPools_[device] = pool;
  return cudaSuccess;
}

cudaError_t CUDAInterceptor::memPoolCreate(cudaMemPool_t *pool, const cudaMemPoolProps *props) {
  int count = 0;
  if (auto err = getDeviceCount(&count)) return err;
  if (!pool || !props || props->allocType != kPinned) return cudaErrorInvalidValue;
  if (std::any_of(std::begin(props->reserved), std::end(props->reserved), [](unsigned char c) { return c != 0; }))
    return cudaErrorInvalidValue;
  if (props->location.type != kDevice)
    return props->location.type == 2 || props->location.type == 3 ? cudaErrorNotSupported : cudaErrorInvalidValue;
  if (props->location.id < 0 || props->location.id >= count) return cudaErrorInvalidDevice;
  if (props->handleTypes & ~kExportable) return cudaErrorNotSupported;
  auto made = std::make_unique<MemPool>();
  made->props = *props;
#if !defined(_WIN32)
  if (props->handleTypes) {
    made->file = std::make_shared<os::SharedMemory>();
    if (!made->file->open(os::SharedMemory::create(), 0)) return cudaErrorMemoryAllocation;
  }
#endif
  std::lock_guard<std::mutex> lock(poolMutex_);
  *pool = made.get();
  pools_.push_back(std::move(made));
  return cudaSuccess;
}

cudaError_t CUDAInterceptor::memPoolDestroy(cudaMemPool_t pool) {
  {
    std::lock_guard<std::mutex> lock(poolMutex_);
    if (!isPool(pools_, pool) || pool->isDefault) return cudaErrorInvalidValue;
    for (auto it = currentPools_.begin(); it != currentPools_.end();)
      it = it->second == pool ? currentPools_.erase(it) : std::next(it);
    pool->destroyed = true;
    releaseBlocks(*pool, 0);
    if (pool->reserved == 0)
      pools_.erase(std::find_if(pools_.begin(), pools_.end(), [&](const auto &p) { return p.get() == pool; }));
  }
  return cudaSuccess;
}

// ── Attributes, access ──────────────────────────────────────────────────────
cudaError_t CUDAInterceptor::memPoolSetAttribute(cudaMemPool_t pool, int attr, const void *value) {
  std::lock_guard<std::mutex> lock(poolMutex_);
  if (!value || !isPool(pools_, pool)) return cudaErrorInvalidValue;
  switch (attr) {
  case cudaMemPoolReuseFollowEventDependencies:
  case cudaMemPoolReuseAllowOpportunistic:
  case cudaMemPoolReuseAllowInternalDependencies:
    pool->reuse[attr] = *static_cast<const int *>(value) != 0;
    return cudaSuccess;
  case cudaMemPoolAttrReleaseThreshold:
    pool->releaseThreshold = *static_cast<const uint64_t *>(value);
    return cudaSuccess;
  case cudaMemPoolAttrReservedMemHigh:
  case cudaMemPoolAttrUsedMemHigh:
    if (*static_cast<const uint64_t *>(value) != 0) return cudaErrorInvalidValue;   // can only be reset
    if (attr == cudaMemPoolAttrUsedMemHigh) pool->usedHigh = pool->used;
    else pool->reservedHigh = pool->reserved;
    return cudaSuccess;
  default:
    return cudaErrorInvalidValue;
  }
}

cudaError_t CUDAInterceptor::memPoolGetAttribute(cudaMemPool_t pool, int attr, void *value) {
  std::lock_guard<std::mutex> lock(poolMutex_);
  if (!value || !isPool(pools_, pool)) return cudaErrorInvalidValue;
  auto *number = static_cast<uint64_t *>(value);
  switch (attr) {
  case cudaMemPoolReuseFollowEventDependencies:
  case cudaMemPoolReuseAllowOpportunistic:
  case cudaMemPoolReuseAllowInternalDependencies:
    *static_cast<int *>(value) = pool->reuse[attr];
    return cudaSuccess;
  case cudaMemPoolAttrReleaseThreshold:   *number = pool->releaseThreshold; return cudaSuccess;
  case cudaMemPoolAttrReservedMemCurrent: *number = pool->reserved; return cudaSuccess;
  case cudaMemPoolAttrReservedMemHigh:    *number = pool->reservedHigh; return cudaSuccess;
  case cudaMemPoolAttrUsedMemCurrent:     *number = pool->used; return cudaSuccess;
  case cudaMemPoolAttrUsedMemHigh:        *number = pool->usedHigh; return cudaSuccess;
  default: return cudaErrorInvalidValue;
  }
}

cudaError_t CUDAInterceptor::memPoolTrimTo(cudaMemPool_t pool, size_t minBytesToKeep) {
  std::lock_guard<std::mutex> lock(poolMutex_);
  if (!isPool(pools_, pool)) return cudaErrorInvalidValue;
  releaseBlocks(*pool, minBytesToKeep);
  return cudaSuccess;
}

cudaError_t CUDAInterceptor::memPoolSetAccess(cudaMemPool_t pool, const cudaMemAccessDesc *descs, size_t count) {
  int devices = 0;
  if (auto err = getDeviceCount(&devices)) return err;
  std::lock_guard<std::mutex> lock(poolMutex_);
  if (!isPool(pools_, pool) || (!descs && count)) return cudaErrorInvalidValue;
  for (size_t i = 0; i < count; ++i) {
    const auto &d = descs[i];
    if (d.location.type != kDevice || (d.flags != 0 && d.flags != 1 && d.flags != kReadWrite)) return cudaErrorInvalidValue;
    if (d.location.id < 0 || d.location.id >= devices) return cudaErrorInvalidDevice;
    // the device the memory is on always has all access
    if (d.location.id == pool->props.location.id && d.flags != kReadWrite) return cudaErrorInvalidValue;
  }
  for (size_t i = 0; i < count; ++i) pool->access[descs[i].location.id] = descs[i].flags;
  return cudaSuccess;
}

cudaError_t CUDAInterceptor::memPoolGetAccess(int *flags, cudaMemPool_t pool, const cudaMemLocation *location) {
  int devices = 0;
  if (auto err = getDeviceCount(&devices)) return err;
  std::lock_guard<std::mutex> lock(poolMutex_);
  if (!flags || !location || !isPool(pools_, pool) || location->type != kDevice) return cudaErrorInvalidValue;
  if (location->id < 0 || location->id >= devices) return cudaErrorInvalidDevice;
  const auto it = pool->access.find(location->id);
  *flags = location->id == pool->props.location.id ? kReadWrite : it == pool->access.end() ? 0 : it->second;
  return cudaSuccess;
}

// ── Allocation ──────────────────────────────────────────────────────────────
cudaMemPool_t CUDAInterceptor::memPoolOf(const void *ptr) {
  std::lock_guard<std::mutex> lock(poolMutex_);
  const auto it = pooled_.find(const_cast<void *>(ptr));
  return it == pooled_.end() ? nullptr : it->second;
}

cudaError_t CUDAInterceptor::mallocAsync(void **ptr, size_t size, cudaMemPool_t pool, cudaStream_t stream) {
  if (auto err = useDevice()) return err;
  if (!ptr || size == 0) return cudaErrorInvalidValue;
  auto &engine = core::RuntimeEngine::instance();
  if (!pool)
    if (auto err = deviceGetMemPool(&pool, engine.getDeviceId())) return err;
  if (engine.isStreamCapturing(stream)) {
    GraphAllocation params{};
    {
      std::lock_guard<std::mutex> lock(poolMutex_);
      if (!isPool(pools_, pool) || pool->imported) return cudaErrorInvalidValue;
      params.poolProps = pool->props;
    }
    params.poolProps.handleTypes = 0;
    params.bytesize = size;
    GraphNode node;
    bool captured = false;
    if (auto err = allocationNode(&params, node)) return err;
    if (auto err = convertResult(engine.captureNode(stream, std::move(node), captured))) return err;
    *ptr = params.dptr;
    return cudaSuccess;
  }
  stream = core::resolveStream(stream);

  std::lock_guard<std::mutex> lock(poolMutex_);
  if (!isPool(pools_, pool) || pool->imported) return cudaErrorInvalidValue;
  size_t bytes = (size + 255) & ~size_t{255};
  if (bytes < size) return cudaErrorMemoryAllocation;
  void *found = nullptr;
  for (auto it = pool->cache.lower_bound(bytes); it != pool->cache.end() && it->first / 2 <= bytes; ++it) {
    const auto &block = it->second;
    if (block.stream != stream && !(pool->reuse[cudaMemPoolReuseAllowOpportunistic] && reached(block))) continue;
    found = block.ptr;
    bytes = it->first;
    pool->cache.erase(it);
    --cachedBlocks_;
    break;
  }
  if (!found) {
    const auto fits = [&] { return !pool->props.maxSize || pool->reserved + bytes <= pool->props.maxSize; };
    if (!fits()) releaseBlocks(*pool, 0);
    if (!fits()) return cudaErrorMemoryAllocation;
    const OnDevice on(pool->props.location.id);
#if !defined(_WIN32)
    if (pool->file) {
      const uint64_t at = pool->fileEnd, length = wholePages(bytes);
      if (!pool->file->grow(at + length)) return cudaErrorMemoryAllocation;
      auto view = pool->file->map(at, static_cast<size_t>(length));
      if (!view) return cudaErrorMemoryAllocation;
      found = view.get();
      bytes = static_cast<size_t>(length);
      if (const auto r = engine.getMemoryManager().adopt(std::move(view), bytes, pool->props.location.id);
          r != VGREResult::SUCCESS)
        return convertResult(r);
      pool->fileEnd = at + length;
      pool->offsets[found] = at;
    }
#endif
    if (!found) {
      auto r = engine.getMemoryManager().allocate(bytes, found);
      if (r == VGREResult::ERR_OUT_OF_MEMORY) {   // other sizes may be holding it
        for (auto &p : pools_) releaseBlocks(*p, 0);
        r = engine.getMemoryManager().allocate(bytes, found);
      }
      if (r != VGREResult::SUCCESS) return convertResult(r);
    }
    pool->reserved += bytes;
    pool->reservedHigh = std::max(pool->reservedHigh, pool->reserved);
  }
  pool->live[found] = bytes;
  pooled_[found] = pool;
  pool->used += bytes;
  pool->usedHigh = std::max(pool->usedHigh, pool->used);
  *ptr = found;
  return cudaSuccess;
}

cudaError_t CUDAInterceptor::freeAsync(void *ptr, cudaStream_t stream) {
  if (auto err = useDevice()) return err;
  if (!ptr) return cudaErrorInvalidValue;
  auto &engine = core::RuntimeEngine::instance();
  int priority = 0;
  (void)engine.getDevice().getStreamPriority(stream, priority);
  if (engine.isStreamCapturing(stream)) {   // only what a captured graph allocates
    GraphNode node;
    bool captured = false;
    node.type = GraphNodeType::MEMFREE;
    node.dst = ptr;
    return convertResult(engine.captureNode(stream, std::move(node), captured));
  }
  std::shared_ptr<core::GraphMemory> held;
  VGREResult freed = VGREResult::SUCCESS;
  if (engine.graphs()->freeMemory(ptr, freed, held)) {
    if (freed == VGREResult::SUCCESS)
      (void)engine.getScheduler().submitStreamTask(stream, [&engine, held] {
        if (auto *graphs = engine.graphs()) graphs->finishLaunch({held});
      }, priority);
    return convertResult(freed);
  }

  const cudaMemPool_t pool = memPoolOf(ptr);
  if (!pool) {   // cudaMalloc's: freed when the stream gets there
    void *base = nullptr;
    size_t size = 0;
    if (!engine.memoryManagerForHandle(ptr).findAllocationRange(ptr, base, size) || base != ptr) return cudaErrorInvalidValue;
    (void)engine.getScheduler().submitStreamTask(stream, [this, ptr] { (void)free(ptr); }, priority);
    return cudaSuccess;
  }
  MemPool::Block block;
  block.ptr = ptr;
  block.stream = core::resolveStream(stream);
  block.freed = engine.getScheduler().submitStreamTask(stream, [] {}, priority).share();
  std::lock_guard<std::mutex> lock(poolMutex_);
  const auto it = pool->live.find(ptr);
  if (it == pool->live.end()) return cudaErrorInvalidValue;
  const size_t bytes = it->second;
  pool->live.erase(it);
  pool->used -= bytes;
  pool->cache.emplace(bytes, std::move(block));
  ++cachedBlocks_;
  return cudaSuccess;
}

// ── Pools of other processes ────────────────────────────────────────────────
cudaError_t CUDAInterceptor::memPoolExport(void *handle, cudaMemPool_t pool, int handleType, unsigned int flags) {
  std::lock_guard<std::mutex> lock(poolMutex_);
  if (!handle || flags || !isPool(pools_, pool) || handleType == 0 || !(pool->props.handleTypes & handleType))
    return cudaErrorInvalidValue;
#if defined(_WIN32)
  return cudaErrorNotSupported;
#else
  const int fd = ::fcntl(pool->file->descriptor(), F_DUPFD_CLOEXEC, 0);
  if (fd < 0) return cudaErrorOperatingSystem;
  *static_cast<int *>(handle) = fd;   // the caller's to close
  return cudaSuccess;
#endif
}

cudaError_t CUDAInterceptor::memPoolImport(cudaMemPool_t *pool, void *handle, int handleType, unsigned int flags) {
  if (auto err = useDevice()) return err;
  if (!pool || flags || handleType == 0) return cudaErrorInvalidValue;
  if (handleType & ~kExportable) return cudaErrorNotSupported;
#if defined(_WIN32)
  (void)handle;
  return cudaErrorNotSupported;
#else
  const int fd = ::fcntl(static_cast<int>(reinterpret_cast<intptr_t>(handle)), F_DUPFD_CLOEXEC, 0);
  auto made = std::make_unique<MemPool>();
  made->imported = true;
  made->props.allocType = kPinned;
  made->props.handleTypes = handleType;
  made->props.location = {kDevice, core::RuntimeEngine::instance().getDeviceId()};
  made->file = std::make_shared<os::SharedMemory>();
  if (fd < 0 || !made->file->open(fd, 0)) {
    if (fd >= 0) ::close(fd);
    return cudaErrorInvalidValue;
  }
  std::lock_guard<std::mutex> lock(poolMutex_);
  *pool = made.get();
  pools_.push_back(std::move(made));
  return cudaSuccess;
#endif
}

cudaError_t CUDAInterceptor::memPoolExportPointer(cudaMemPoolPtrExportData *data, const void *ptr) {
  if (!data || !ptr) return cudaErrorInvalidValue;
  std::lock_guard<std::mutex> lock(poolMutex_);
  const auto owner = pooled_.find(const_cast<void *>(ptr));
  if (owner == pooled_.end() || !owner->second->file || owner->second->imported || !owner->second->live.count(owner->first))
    return cudaErrorInvalidValue;
  const MemPool &pool = *owner->second;
  const ExportedBlock block{kExportMagic, pool.offsets.at(owner->first), pool.live.at(owner->first)};
  *data = {};
  std::memcpy(data, &block, sizeof(block));
  return cudaSuccess;
}

cudaError_t CUDAInterceptor::memPoolImportPointer(void **ptr, cudaMemPool_t pool, const cudaMemPoolPtrExportData *data) {
  std::lock_guard<std::mutex> lock(poolMutex_);
  if (!ptr || !data || !isPool(pools_, pool) || !pool->imported) return cudaErrorInvalidValue;
#if defined(_WIN32)
  return cudaErrorNotSupported;
#else
  ExportedBlock block{};
  std::memcpy(&block, data, sizeof(block));
  const uint64_t end = pool->file->size();
  if (block.magic != kExportMagic || block.size == 0 || block.size > end || block.offset > end - block.size)
    return cudaErrorInvalidValue;
  auto view = pool->file->map(block.offset, static_cast<size_t>(block.size));
  if (!view) return cudaErrorMemoryAllocation;
  void *mapped = view.get();
  const OnDevice on(pool->props.location.id);
  const auto r = core::RuntimeEngine::instance().getMemoryManager().adopt(std::move(view), static_cast<size_t>(block.size),
                                                                          pool->props.location.id);
  if (r != VGREResult::SUCCESS) return convertResult(r);
  pool->offsets[mapped] = block.offset;
  pool->live[mapped] = static_cast<size_t>(block.size);
  pooled_[mapped] = pool;
  pool->used += block.size;
  pool->usedHigh = std::max(pool->usedHigh, pool->used);
  pool->reserved += block.size;
  pool->reservedHigh = std::max(pool->reservedHigh, pool->reserved);
  *ptr = mapped;
  return cudaSuccess;
#endif
}

} // namespace api
} // namespace vgre
