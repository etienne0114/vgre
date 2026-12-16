// Device memory kept resident on a GPU between kernel launches, under CUDA's rule:
// the host sees a device allocation's contents only through VGRE's own operations
// (cudaMemcpy / cudaMemset and their variants, CPU-tier kernels, the cuBLAS /
// cuDNN / ... libraries, the C API), never by dereferencing the pointer itself.
//
// The Vulkan tier keeps VGRE allocations in device-local GPU memory on devices that
// cannot use host memory in place (discrete GPUs: no VK_EXT_external_memory_host).
// A launch then uploads only what the host changed since the GPU last held it, and
// leaves what it wrote on the GPU. Every operation that reads or writes device memory
// on the host tells the tier first, through the hooks below:
//
//   hostAccess()             anything may be read or written (CPU-tier kernels, the
//                            libraries, every API entry not listed as exempt):
//                            GPU-written data comes back, and the GPU copies are
//                            re-uploaded before their next use
//   hostRange(p, n, write)   only [p, p + n) (cudaMemcpy, cudaMemset)
//   release(p, n)            the allocation at [p, p + n) was freed or newly made
//
// The hooks do nothing until the tier has something resident, so hosts without such a
// GPU pay one atomic load. The tier installs them; nothing here links against it.
#ifndef VGRE_CORE_DEVICE_RESIDENCY_H
#define VGRE_CORE_DEVICE_RESIDENCY_H

#include <atomic>
#include <cstddef>

namespace vgre {
namespace core {
namespace residency {

struct Hooks {
    void (*all)();
    void (*range)(const void* p, size_t n, bool write);
    void (*release)(const void* p, size_t n);
};

void install(const Hooks* hooks);
const Hooks* installed();

inline void hostAccess() {
    if (const Hooks* h = installed()) h->all();
}
inline void hostRange(const void* p, size_t n, bool write) {
    if (const Hooks* h = installed()) h->range(p, n, write);
}
inline void release(const void* p, size_t n) {
    if (const Hooks* h = installed()) h->release(p, n);
}

}  // namespace residency
}  // namespace core
}  // namespace vgre

// First statement of every API entry point that may touch device memory on the host
// (tests/unit/test_device_residency_hooks.cpp checks they all have it).
#define VGRE_HOST_ACCESS() ::vgre::core::residency::hostAccess()

#endif  // VGRE_CORE_DEVICE_RESIDENCY_H
