// Device memory kept resident on a GPU between kernel launches, under CUDA's rule:
// the host sees a device allocation's contents only through VGRE's own operations
// (cudaMemcpy / cudaMemset and their variants, CPU-tier kernels, the cuBLAS /
// cuDNN / ... libraries, the C API), never by dereferencing the pointer itself.
//
// The Vulkan tier keeps VGRE allocations in device-local GPU memory on devices that
// cannot use host memory in place (discrete GPUs: no VK_EXT_external_memory_host), and
// the Metal tier keeps them in shared-storage Metal buffers.
// A launch then uploads only what the host changed since the GPU last held it, and
// leaves what it wrote on the GPU. Every operation that reads or writes device memory
// on the host tells the tier first, through the hooks below:
//
//   hostAccess()             anything may be read or written (CPU-tier kernels, the
//                            libraries, every API entry not listed as exempt):
//                            GPU-written data comes back, and the GPU copies are
//                            re-uploaded before their next use
//   hostRange(p, n, write)   only [p, p + n) (cudaMemcpy, cudaMemset)
//   hostPointers(p...)       only the allocations these pointer arguments point into
//                            (library calls whose every operand is a pointer argument:
//                            a pointer to const is read, any other one may be written)
//   release(p, n)            the allocation at [p, p + n) was freed or newly made
//
// The hooks do nothing until the tier has something resident, so hosts without such a
// GPU pay one atomic load. The tier installs them; nothing here links against it.
#ifndef VGRE_CORE_DEVICE_RESIDENCY_H
#define VGRE_CORE_DEVICE_RESIDENCY_H

#include <atomic>
#include <cstddef>
#include <initializer_list>
#include <type_traits>

namespace vgre {
namespace core {
namespace residency {

struct Hooks {
    void (*all)();
    void (*range)(const void* p, size_t n, bool write);
    void (*release)(const void* p, size_t n);
};

// Up to kMaxHookSets tiers (the Vulkan and Metal tiers) install their hooks; installing
// the same set twice is a no-op. Every hook set sees every call.
constexpr int kMaxHookSets = 4;
void install(const Hooks* hooks);
bool anyInstalled();   // one atomic load
void callAll();
void callRange(const void* p, size_t n, bool write);
void callRelease(const void* p, size_t n);
// A tier about to read or write [p, p + n) on its own behalf: every OTHER tier syncs it
// (`self` keeps its own copy).
void othersRange(const Hooks* self, const void* p, size_t n, bool write);

inline void hostAccess() {
    if (anyInstalled()) callAll();
}
inline void hostRange(const void* p, size_t n, bool write) {
    if (anyInstalled()) callRange(p, n, write);
}
inline void release(const void* p, size_t n) {
    if (anyInstalled()) callRelease(p, n);
}

// A pointer argument: the allocation it points into (a tier syncs whole allocations, and
// a CUDA pointer never leaves its allocation) is read, and written unless it is const.
// A pointer to a pointer does not compile here: an array of pointers is named with its
// length as VGRE_PTR_ARRAY(array, count).
template <typename T>
inline void hostPointer(T* p) {
    static_assert(!std::is_pointer<typename std::remove_cv<T>::type>::value,
                  "name an array of pointers as VGRE_PTR_ARRAY(array, count)");
    if (p) callRange(p, 1, !std::is_const<T>::value);
}
// An array of `n` pointers (a batched call's per-item matrices): the array itself may be
// device memory, so it is synced for reading first; then the allocation each entry points
// into is read, and written unless the entries point to const. Batches laid out in one
// allocation repeat it: a run of identical entries is synced once.
template <typename T>
struct PointerArray {
    T* const* ptrs;
    long long n;
};
template <typename T>
inline PointerArray<T> pointerArray(T* const* ptrs, long long n) { return {ptrs, n}; }
template <typename T>
inline void hostPointer(const PointerArray<T>& a) {
    static_assert(!std::is_pointer<typename std::remove_cv<T>::type>::value,
                  "an array of pointers to pointers reaches allocations this hook cannot see");
    if (!a.ptrs || a.n <= 0) return;
    callRange(a.ptrs, static_cast<size_t>(a.n) * sizeof(T*), false);
    const void* last = nullptr;
    for (long long i = 0; i < a.n; ++i) {
        const void* p = a.ptrs[i];
        if (p && p != last) callRange(p, 1, !std::is_const<T>::value);
        last = p;
    }
}
template <typename... A>
inline void hostPointers(const A&... args) {
    if (!anyInstalled()) return;
    (void)std::initializer_list<int>{(hostPointer(args), 0)...};
}
}  // namespace residency
}  // namespace core
}  // namespace vgre

// First statement of every API entry point that may touch device memory on the host
// (tests/unit/test_api_host_access_hooks.cpp checks they all have it).
#define VGRE_HOST_ACCESS() ::vgre::core::residency::hostAccess()
// The same for an entry point whose operands are all among its pointer arguments, which
// it names (in any order; the test checks every pointer parameter is named): only their
// allocations are synced, the rest stays on the GPU.
#define VGRE_HOST_ARGS(...) ::vgre::core::residency::hostPointers(__VA_ARGS__)
// Inside VGRE_HOST_ARGS: an array of `count` pointers (see residency::PointerArray).
#define VGRE_PTR_ARRAY(array, count) ::vgre::core::residency::pointerArray((array), (count))

#endif  // VGRE_CORE_DEVICE_RESIDENCY_H
