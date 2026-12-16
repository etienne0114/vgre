#include "vgre/core/device_residency.h"

namespace vgre {
namespace core {
namespace residency {

namespace {
std::atomic<const Hooks*> g_hooks{nullptr};
}

void install(const Hooks* hooks) { g_hooks.store(hooks, std::memory_order_release); }
const Hooks* installed() { return g_hooks.load(std::memory_order_acquire); }

}  // namespace residency
}  // namespace core
}  // namespace vgre
