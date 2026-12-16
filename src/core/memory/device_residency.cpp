#include "vgre/core/device_residency.h"

#include <mutex>

namespace vgre {
namespace core {
namespace residency {

namespace {
std::atomic<const Hooks*> g_hooks[kMaxHookSets] = {};
std::atomic<int> g_count{0};
std::mutex g_installMu;
}  // namespace

void install(const Hooks* hooks) {
    if (!hooks) return;
    std::lock_guard<std::mutex> lock(g_installMu);
    const int n = g_count.load(std::memory_order_acquire);
    for (int i = 0; i < n; ++i)
        if (g_hooks[i].load(std::memory_order_acquire) == hooks) return;
    if (n >= kMaxHookSets) return;
    g_hooks[n].store(hooks, std::memory_order_release);
    g_count.store(n + 1, std::memory_order_release);
}

bool anyInstalled() { return g_count.load(std::memory_order_acquire) != 0; }

void callAll() {
    const int n = g_count.load(std::memory_order_acquire);
    for (int i = 0; i < n; ++i) g_hooks[i].load(std::memory_order_acquire)->all();
}

void callRange(const void* p, size_t n, bool write) {
    const int c = g_count.load(std::memory_order_acquire);
    for (int i = 0; i < c; ++i) g_hooks[i].load(std::memory_order_acquire)->range(p, n, write);
}

void callRelease(const void* p, size_t n) {
    const int c = g_count.load(std::memory_order_acquire);
    for (int i = 0; i < c; ++i) g_hooks[i].load(std::memory_order_acquire)->release(p, n);
}

void othersRange(const Hooks* self, const void* p, size_t n, bool write) {
    const int c = g_count.load(std::memory_order_acquire);
    for (int i = 0; i < c; ++i) {
        const Hooks* h = g_hooks[i].load(std::memory_order_acquire);
        if (h != self) h->range(p, n, write);
    }
}

}  // namespace residency
}  // namespace core
}  // namespace vgre
