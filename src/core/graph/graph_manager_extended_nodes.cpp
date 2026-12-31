// What nodes and graphs hold besides their parameters: the memory of allocation nodes, the
// conditions of conditional nodes, and the program's objects.

#include "vgre/core/graph_manager.h"
#include "vgre/common/os_backend.h"
#include "vgre/core/device_residency.h"
#include <algorithm>
#include <climits>

namespace vgre {
namespace core {

// ── Memory of allocation nodes ──────────────────────────────────────────────

std::shared_ptr<GraphMemory> GraphManager::adoptMemory(std::shared_ptr<void> block, size_t bytes, DeviceId device) {
  auto memory = std::make_shared<GraphMemory>();
  memory->block = std::move(block);
  memory->bytes = bytes;
  memory->device = device;
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  memory_[memory->block.get()] = memory;
  return memory;
}

uint64_t GraphManager::memoryBytes(DeviceId device, bool resident) const {
  uint64_t bytes = 0;
  for (const auto &[ptr, known] : memory_)
    if (const auto memory = known.lock())
      if (memory->device == device && (resident ? memory->resident : memory->live)) bytes += memory->bytes;
  return bytes;
}

// The launch allocates and frees in the order of the plan. Everything is checked before
// anything changes.
VGREResult GraphManager::allocateForLaunch(const GraphExec &exec, const Graph &plan,
                                           std::vector<std::shared_ptr<GraphMemory>> &held) {
  std::vector<const GraphNode *> nodes;
  const std::function<void(const Graph &)> collect = [&](const Graph &graph) {
    for (const auto &node : graph.nodes) {
      if (node.type == GraphNodeType::MEMALLOC || node.type == GraphNodeType::MEMFREE) nodes.push_back(&node);
      if (node.type == GraphNodeType::CHILD) collect(*node.bodies[0]);
    }
  };
  collect(plan);
  if (nodes.empty()) return VGREResult::SUCCESS;

  std::lock_guard<std::recursive_mutex> lock(mutex_);
  std::unordered_map<GraphMemory *, bool> live;
  for (const GraphNode *node : nodes) {
    GraphMemory *memory = node->memory.get();
    const auto [state, first] = live.try_emplace(memory, memory->live);
    if (node->type == GraphNodeType::MEMALLOC) {
      if (state->second && !(exec.flags & kGraphAutoFreeOnLaunch)) return VGREResult::ERR_INVALID_VALUE;
      state->second = true;
    } else {
      if (!state->second) return VGREResult::ERR_INVALID_VALUE;
      state->second = false;
    }
  }

  std::unordered_map<DeviceId, uint64_t> used;
  for (const GraphNode *node : nodes) {
    GraphMemory &memory = *node->memory;
    auto [now, first] = used.try_emplace(memory.device, 0);
    if (first) now->second = memoryBytes(memory.device, false);
    const bool allocates = node->type == GraphNodeType::MEMALLOC;
    if (allocates && !memory.live) now->second += memory.bytes;
    if (!allocates && memory.live) now->second -= memory.bytes;
    memory.live = allocates;
    memory.resident = true;
    if (allocates) liveMemory_[memory.block.get()] = node->memory;
    else liveMemory_.erase(memory.block.get());
    auto &high = memoryHigh_[memory.device];
    high[0] = std::max(high[0], now->second);
    if (std::find(held.begin(), held.end(), node->memory) == held.end()) {
      ++memory.launches;
      held.push_back(node->memory);
    }
  }
  for (const auto &[device, bytes] : used) {
    auto &high = memoryHigh_[device];
    high[1] = std::max(high[1], memoryBytes(device, true));
  }
  return VGREResult::SUCCESS;
}

void GraphManager::finishLaunch(const std::vector<std::shared_ptr<GraphMemory>> &held) {
  if (held.empty()) return;
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  for (const auto &memory : held) --memory->launches;
}

// The launch did not happen: nothing it was to allocate is there.
void GraphManager::releaseLaunch(const std::vector<std::shared_ptr<GraphMemory>> &held) {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  finishLaunch(held);
  for (const auto &memory : held) {
    memory->live = false;
    liveMemory_.erase(memory->block.get());
  }
}

bool GraphManager::freeMemory(void *ptr, VGREResult &result, std::shared_ptr<GraphMemory> &held) {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  const auto it = memory_.find(ptr);
  if (it == memory_.end()) return false;
  held = it->second.lock();
  if (!held) {
    memory_.erase(it);
    return false;
  }
  // Memory its own graph frees is not the program's to free.
  const bool own = std::find(held->freedBy.begin(), held->freedBy.end(), held->owner) != held->freedBy.end();
  result = held->live && !own ? VGREResult::SUCCESS : VGREResult::ERR_INVALID_VALUE;
  if (result != VGREResult::SUCCESS) return true;
  held->live = false;
  ++held->launches;
  liveMemory_.erase(ptr);
  return true;
}

uint64_t GraphManager::memoryAttribute(DeviceId device, GraphMemoryAttribute which) const {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  if (which == kGraphMemUsed) return memoryBytes(device, false);
  if (which == kGraphMemReserved) return memoryBytes(device, true);
  const auto it = memoryHigh_.find(device);
  return it == memoryHigh_.end() ? 0 : it->second[which == kGraphMemUsedHigh ? 0 : 1];
}

void GraphManager::resetMemoryHigh(DeviceId device, GraphMemoryAttribute which) {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  if (which == kGraphMemUsedHigh) memoryHigh_[device][0] = memoryBytes(device, false);
  if (which == kGraphMemReservedHigh) memoryHigh_[device][1] = memoryBytes(device, true);
}

void GraphManager::trimMemory(DeviceId device) {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  for (auto it = memory_.begin(); it != memory_.end();) {
    const auto memory = it->second.lock();
    if (!memory) {
      it = memory_.erase(it);
      continue;
    }
    if (memory->device == device && memory->resident && !memory->live && !memory->launches) {
      residency::hostRange(it->first, memory->bytes, true);   // what a GPU holds of it is nothing either
      vgre::os::release_pages(it->first, memory->bytes);
      memory->resident = false;
    }
    ++it;
  }
}

// ── Conditions ──────────────────────────────────────────────────────────────

VGREResult GraphManager::addCondition(GraphId id, std::shared_ptr<GraphCondition> condition) {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  const GraphPtr graph = graphOf(id);
  if (!graph || !condition || !condition->cell) return VGREResult::ERR_INVALID_VALUE;
  condition->graph = id;
  conditions_[reinterpret_cast<uintptr_t>(condition->cell.get())] = condition;
  graph->conditions.push_back(std::move(condition));
  return VGREResult::SUCCESS;
}

std::shared_ptr<GraphCondition> GraphManager::findCondition(uint64_t handle) const {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  const auto it = conditions_.find(handle);
  return it == conditions_.end() ? nullptr : it->second.lock();
}

// ── User objects ────────────────────────────────────────────────────────────

uint64_t GraphManager::createUserObject(void *object, void (*destroy)(void *), unsigned int count) {
  if (!destroy || !count || count > INT_MAX) return 0;
  auto made = std::make_shared<GraphUserObject>();
  made->object = object;
  made->destroy = destroy;
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  made->id = nextUserObject_++;
  userObjects_[made->id] = made;
  userReferences_[made->id] = {made, count};
  return made->id;
}

VGREResult GraphManager::retainUserObject(uint64_t id, unsigned int count) {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  const auto it = userObjects_.find(id);
  const auto object = it == userObjects_.end() ? nullptr : it->second.lock();
  if (!object || !count || count > INT_MAX) return VGREResult::ERR_INVALID_VALUE;
  auto &references = userReferences_[id];
  references.object = object;
  references.count += count;
  return VGREResult::SUCCESS;
}

VGREResult GraphManager::releaseUserObject(uint64_t id, unsigned int count) {
  std::shared_ptr<GraphUserObject> object;   // destroyed without the lock
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  const auto it = userReferences_.find(id);
  if (it == userReferences_.end() || !count || count > it->second.count) return VGREResult::ERR_INVALID_VALUE;
  if (it->second.count -= count) return VGREResult::SUCCESS;
  object = std::move(it->second.object);
  userReferences_.erase(it);
  return VGREResult::SUCCESS;
}

VGREResult GraphManager::graphRetainUserObject(GraphId id, uint64_t objectId, unsigned int count, bool move) {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  const GraphPtr graph = graphOf(id);
  const auto it = userObjects_.find(objectId);
  const auto object = it == userObjects_.end() ? nullptr : it->second.lock();
  if (!graph || !object || !count || count > INT_MAX) return VGREResult::ERR_INVALID_VALUE;
  if (move)
    if (auto r = releaseUserObject(objectId, count); r != VGREResult::SUCCESS) return r;
  auto &held = graph->userObjects[objectId];
  held.object = object;
  held.count += count;
  return VGREResult::SUCCESS;
}

VGREResult GraphManager::graphReleaseUserObject(GraphId id, uint64_t objectId, unsigned int count) {
  std::shared_ptr<GraphUserObject> object;   // destroyed without the lock
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  const GraphPtr graph = graphOf(id);
  if (!graph || !count) return VGREResult::ERR_INVALID_VALUE;
  const auto it = graph->userObjects.find(objectId);
  if (it == graph->userObjects.end() || count > it->second.count) return VGREResult::ERR_INVALID_VALUE;
  if (it->second.count -= count) return VGREResult::SUCCESS;
  object = std::move(it->second.object);
  graph->userObjects.erase(it);
  return VGREResult::SUCCESS;
}

} // namespace core
} // namespace vgre
