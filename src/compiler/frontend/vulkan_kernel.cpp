// Vulkan compute tier — device bring-up, pipelines and launches. See
// vulkan_kernel.h. The loader is opened with dlopen/LoadLibrary and every entry
// point is resolved at run time against the in-tree ABI (vulkan_abi.h).

#include "vgre/compiler/frontend/vulkan_kernel.h"
#include "vgre/common/device_printf.h"
#include "vgre/core/device_residency.h"
#include "vgre/core/texture_manager.h"

#include "vgre/common/os_backend.h"
#include "vgre/compiler/frontend/parser.h"
#include "vgre/compiler/frontend/spirv_codegen.h"
#include "vgre/compiler/frontend/vulkan_abi.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <tuple>
#include <vector>

namespace vgre {
namespace compiler {
namespace frontend {

using namespace vgre::vk;

namespace {

struct Device {
    bool ok = false;
    std::string description;   // device or the reason there is none
    void* lib = nullptr;
    VkInstance instance = nullptr;
    VkPhysicalDevice physical = nullptr;
    VkDevice device = nullptr;
    VkQueue queue = nullptr;
    uint32_t queueFamily = 0;
    VkPhysicalDeviceLimits limits{};
    VkPhysicalDeviceMemoryProperties memory{};
    bool float64 = false;
    bool apple = false;        // an Apple GPU (MoltenVK): see SpirvTarget::int64Emulated
    bool hardware = false;     // a GPU, not a CPU implementation (lavapipe)
    bool floatControls = false, denormPreserve32 = false, signedZeroInfNan32 = false;   // VK_KHR_shader_float_controls
    bool int64 = false;
    bool atomic64 = false, atomic64Shared = false;   // VK_KHR_shader_atomic_int64
    // Warp intrinsics run as subgroup operations when the device has 32-wide
    // subgroups in compute shaders — by default, or by requesting 32 through
    // VK_EXT_subgroup_size_control (requireSize32). `warpWhy` says why not.
    bool warp = false;
    bool requireSize32 = false;
    // VK_EXT_external_memory_host: kernels use the host allocations in place (imported
    // as device memory at hostAlign-aligned page ranges) instead of copies in and out.
    bool hostImport = false;
    uint64_t hostAlign = 0;
    std::string warpWhy = "the device reports no subgroup properties";
    VkCommandPool pool = 0;
    std::mutex mu;   // queue, command pool and descriptor work are externally synchronised

#define VGRE_VK_FN(name) PFN_##name name = nullptr;
    VGRE_VK_FN(vkGetInstanceProcAddr)
    VGRE_VK_FN(vkGetDeviceProcAddr)
    VGRE_VK_FN(vkEnumerateInstanceExtensionProperties)
    VGRE_VK_FN(vkCreateInstance)
    VGRE_VK_FN(vkDestroyInstance)
    VGRE_VK_FN(vkEnumeratePhysicalDevices)
    VGRE_VK_FN(vkGetPhysicalDeviceProperties)
    VGRE_VK_FN(vkGetPhysicalDeviceFeatures)
    VGRE_VK_FN(vkGetPhysicalDeviceProperties2)
    VGRE_VK_FN(vkGetPhysicalDeviceFeatures2)
    VGRE_VK_FN(vkGetPhysicalDeviceQueueFamilyProperties)
    VGRE_VK_FN(vkGetPhysicalDeviceMemoryProperties)
    VGRE_VK_FN(vkEnumerateDeviceExtensionProperties)
    VGRE_VK_FN(vkCreateDevice)
    VGRE_VK_FN(vkDestroyDevice)
    VGRE_VK_FN(vkGetDeviceQueue)
    VGRE_VK_FN(vkCreateBuffer)
    VGRE_VK_FN(vkDestroyBuffer)
    VGRE_VK_FN(vkGetBufferMemoryRequirements)
    VGRE_VK_FN(vkAllocateMemory)
    VGRE_VK_FN(vkFreeMemory)
    VGRE_VK_FN(vkBindBufferMemory)
    VGRE_VK_FN(vkMapMemory)
    VGRE_VK_FN(vkUnmapMemory)
    VGRE_VK_FN(vkCreateShaderModule)
    VGRE_VK_FN(vkDestroyShaderModule)
    VGRE_VK_FN(vkCreateDescriptorSetLayout)
    VGRE_VK_FN(vkDestroyDescriptorSetLayout)
    VGRE_VK_FN(vkCreatePipelineLayout)
    VGRE_VK_FN(vkDestroyPipelineLayout)
    VGRE_VK_FN(vkCreateComputePipelines)
    VGRE_VK_FN(vkDestroyPipeline)
    VGRE_VK_FN(vkCreateDescriptorPool)
    VGRE_VK_FN(vkDestroyDescriptorPool)
    VGRE_VK_FN(vkAllocateDescriptorSets)
    VGRE_VK_FN(vkUpdateDescriptorSets)
    VGRE_VK_FN(vkCreateCommandPool)
    VGRE_VK_FN(vkDestroyCommandPool)
    VGRE_VK_FN(vkAllocateCommandBuffers)
    VGRE_VK_FN(vkFreeCommandBuffers)
    VGRE_VK_FN(vkBeginCommandBuffer)
    VGRE_VK_FN(vkEndCommandBuffer)
    VGRE_VK_FN(vkCmdBindPipeline)
    VGRE_VK_FN(vkCmdBindDescriptorSets)
    VGRE_VK_FN(vkCmdPushConstants)
    VGRE_VK_FN(vkCmdDispatch)
    VGRE_VK_FN(vkCmdPipelineBarrier)
    VGRE_VK_FN(vkCmdCopyBuffer)
    VGRE_VK_FN(vkQueueSubmit)
    VGRE_VK_FN(vkCreateFence)
    VGRE_VK_FN(vkDestroyFence)
    VGRE_VK_FN(vkWaitForFences)
    VGRE_VK_FN(vkGetMemoryHostPointerPropertiesEXT)
#undef VGRE_VK_FN

    bool fail(const std::string& why) { description = why; ok = false; return false; }

    // Decide whether warp intrinsics can run as subgroup operations: compute
    // shaders need basic/vote/ballot/shuffle/arithmetic subgroup operations and a
    // subgroup size of exactly 32 (CUDA's warp). Returns true when the size has to
    // be requested through VK_EXT_subgroup_size_control (enable it on the device).
    bool probeSubgroups(bool sizeControlExt) {
        if (!vkGetPhysicalDeviceProperties2) return false;
        VkPhysicalDeviceSubgroupProperties sg{};
        sg.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
        VkPhysicalDeviceSubgroupSizeControlPropertiesEXT sc{};
        sc.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES_EXT;
        if (sizeControlExt) sg.pNext = &sc;
        VkPhysicalDeviceProperties2 p2{};
        p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        p2.pNext = &sg;
        vkGetPhysicalDeviceProperties2(physical, &p2);
        const VkFlags need = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_VOTE_BIT |
                             VK_SUBGROUP_FEATURE_ARITHMETIC_BIT | VK_SUBGROUP_FEATURE_BALLOT_BIT |
                             VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
        if (!(sg.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) || (sg.supportedOperations & need) != need) {
            warpWhy = "the device lacks subgroup vote/ballot/shuffle/arithmetic operations in compute shaders";
            return false;
        }
        // Request 32 explicitly whenever the device can: drivers whose subgroupSize is
        // 32 may still compile a compute shader narrower (Intel's runs 16-wide
        // without the request — the lane probe in warpLanesLinear caught it).
        if (sizeControlExt && vkGetPhysicalDeviceFeatures2) {
            VkPhysicalDeviceSubgroupSizeControlFeaturesEXT sf{};
            sf.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES_EXT;
            VkPhysicalDeviceFeatures2 f2{};
            f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            f2.pNext = &sf;
            vkGetPhysicalDeviceFeatures2(physical, &f2);
            if (sf.subgroupSizeControl && (sc.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) &&
                sc.minSubgroupSize <= 32 && sc.maxSubgroupSize >= 32) {
                warp = true;
                requireSize32 = true;
                warpWhy.clear();
                return true;
            }
        }
        if (sg.subgroupSize == 32) {   // no size control: the default size (checked per block shape)
            warp = true;
            warpWhy.clear();
            return false;
        }
        warpWhy = "the device's subgroups are " + std::to_string(sg.subgroupSize) + " wide, not 32";
        return false;
    }

    bool init() {
        // MoltenVK compiles Metal shaders with fast math by default, which may fuse a
        // multiply and an add and drop IEEE NaN/infinity semantics; CUDA's default (and
        // the CPU tiers) keep them separate. Ask for precise math unless the user chose.
        if (!std::getenv("MVK_CONFIG_FAST_MATH_ENABLED")) {
#if defined(_WIN32)
            _putenv_s("MVK_CONFIG_FAST_MATH_ENABLED", "0");
#else
            setenv("MVK_CONFIG_FAST_MATH_ENABLED", "0", 0);
#endif
        }
        const char* override = std::getenv("VGRE_VULKAN_LOADER");
        const char* candidates[] = {
            override,
#if defined(_WIN32)
            "vulkan-1.dll",
#elif defined(__APPLE__)
            "libvulkan.1.dylib", "libvulkan.dylib", "libMoltenVK.dylib",
            "/usr/local/lib/libvulkan.1.dylib", "/opt/homebrew/lib/libvulkan.1.dylib",
#else
            "libvulkan.so.1", "libvulkan.so",
#endif
        };
        // VGRE_VULKAN_ICD names a driver (ICD) library to drive directly through
        // the loader–ICD interface, without a Vulkan loader — how CI runs Mesa's
        // lavapipe on Windows, where no loader is installed.
        const char* icd = std::getenv("VGRE_VULKAN_ICD");
        if (icd && icd[0]) {
            lib = vgre::os::dlopen_lib(icd);
            if (!lib) return fail(std::string("VGRE_VULKAN_ICD='") + icd + "' could not be loaded");
        }
        for (const char* c : candidates)
            if (!lib && c && c[0]) lib = vgre::os::dlopen_lib(c);
        if (!lib) return fail("no Vulkan loader found");
        vkGetInstanceProcAddr =
            reinterpret_cast<PFN_vkGetInstanceProcAddr>(vgre::os::dlsym_lib(lib, "vkGetInstanceProcAddr"));
        if (!vkGetInstanceProcAddr) {
            // An ICD exports vk_icd* entry points instead; negotiate the interface
            // version first (version 5 = the loader–ICD contract this code follows).
            using PFN_negotiate = VkResult (VGRE_VKAPI*)(uint32_t*);
            auto negotiate = reinterpret_cast<PFN_negotiate>(
                vgre::os::dlsym_lib(lib, "vk_icdNegotiateLoaderICDInterfaceVersion"));
            if (negotiate) {
                uint32_t version = 5;
                if (negotiate(&version) != VK_SUCCESS) return fail("the Vulkan ICD rejected interface negotiation");
            }
            vkGetInstanceProcAddr =
                reinterpret_cast<PFN_vkGetInstanceProcAddr>(vgre::os::dlsym_lib(lib, "vk_icdGetInstanceProcAddr"));
        }
        if (!vkGetInstanceProcAddr) return fail("the Vulkan library exports no vkGetInstanceProcAddr");
#define VGRE_VK_GLOBAL(name) name = reinterpret_cast<PFN_##name>(vkGetInstanceProcAddr(nullptr, #name));
        VGRE_VK_GLOBAL(vkEnumerateInstanceExtensionProperties)
        VGRE_VK_GLOBAL(vkCreateInstance)
#undef VGRE_VK_GLOBAL
        if (!vkCreateInstance || !vkEnumerateInstanceExtensionProperties)
            return fail("the Vulkan loader is missing core entry points");

        // Portability (MoltenVK) devices are only enumerated when asked for.
        std::vector<const char*> instExts;
        bool portability = false;
        {
            uint32_t n = 0;
            vkEnumerateInstanceExtensionProperties(nullptr, &n, nullptr);
            std::vector<VkExtensionProperties> props(n);
            if (n) vkEnumerateInstanceExtensionProperties(nullptr, &n, props.data());
            for (const auto& p : props)
                if (!std::strcmp(p.extensionName, "VK_KHR_portability_enumeration")) portability = true;
        }
        if (portability) instExts.push_back("VK_KHR_portability_enumeration");

        VkApplicationInfo app{};
        app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.pApplicationName = "vgre";
        app.pEngineName = "vgre";
        app.apiVersion = VK_API_VERSION_1_1;
        VkInstanceCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.flags = portability ? VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR : 0;
        ici.pApplicationInfo = &app;
        ici.enabledExtensionCount = (uint32_t)instExts.size();
        ici.ppEnabledExtensionNames = instExts.empty() ? nullptr : instExts.data();
        if (vkCreateInstance(&ici, nullptr, &instance) != VK_SUCCESS)
            return fail("vkCreateInstance failed (no Vulkan 1.1 driver)");

#define VGRE_VK_INST(name) \
    if (!(name = reinterpret_cast<PFN_##name>(vkGetInstanceProcAddr(instance, #name)))) return fail("missing " #name);
        VGRE_VK_INST(vkDestroyInstance)
        VGRE_VK_INST(vkEnumeratePhysicalDevices)
        VGRE_VK_INST(vkGetPhysicalDeviceProperties)
        VGRE_VK_INST(vkGetPhysicalDeviceFeatures)
        VGRE_VK_INST(vkGetPhysicalDeviceQueueFamilyProperties)
        VGRE_VK_INST(vkGetPhysicalDeviceMemoryProperties)
        VGRE_VK_INST(vkEnumerateDeviceExtensionProperties)
        VGRE_VK_INST(vkCreateDevice)
        VGRE_VK_INST(vkGetDeviceProcAddr)
#undef VGRE_VK_INST
        // Vulkan 1.1 core, optional here: without them warp intrinsics stay on the CPU.
        vkGetPhysicalDeviceProperties2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
            vkGetInstanceProcAddr(instance, "vkGetPhysicalDeviceProperties2"));
        vkGetPhysicalDeviceFeatures2 = reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures2>(
            vkGetInstanceProcAddr(instance, "vkGetPhysicalDeviceFeatures2"));

        uint32_t count = 0;
        if (vkEnumeratePhysicalDevices(instance, &count, nullptr) != VK_SUCCESS || count == 0)
            return fail("no Vulkan physical device");
        std::vector<VkPhysicalDevice> devs(count);
        vkEnumeratePhysicalDevices(instance, &count, devs.data());

        struct Cand { VkPhysicalDevice pd; VkPhysicalDeviceProperties props; uint32_t family; int rank; };
        std::vector<Cand> cands;
        for (uint32_t i = 0; i < count; ++i) {
            Cand c{devs[i], {}, 0, 0};
            vkGetPhysicalDeviceProperties(devs[i], &c.props);
            if (c.props.apiVersion < VK_API_VERSION_1_1) continue;   // SPIR-V 1.3 needs Vulkan 1.1
            uint32_t nf = 0;
            vkGetPhysicalDeviceQueueFamilyProperties(devs[i], &nf, nullptr);
            std::vector<VkQueueFamilyProperties> fams(nf);
            vkGetPhysicalDeviceQueueFamilyProperties(devs[i], &nf, fams.data());
            bool found = false;
            for (uint32_t f = 0; f < nf && !found; ++f)
                if (fams[f].queueFlags & VK_QUEUE_COMPUTE_BIT) { c.family = f; found = true; }
            if (!found) continue;
            static const int kRank[] = {1 /*other*/, 4 /*integrated*/, 5 /*discrete*/, 3 /*virtual*/, 2 /*cpu*/};
            c.rank = c.props.deviceType <= 4 ? kRank[c.props.deviceType] : 0;
            cands.push_back(c);
        }
        if (cands.empty()) return fail("no Vulkan 1.1 device with a compute queue");
        const Cand* pick = nullptr;
        if (const char* want = std::getenv("VGRE_VULKAN_DEVICE"); want && want[0]) {
            char* end = nullptr;
            const long idx = std::strtol(want, &end, 10);
            if (end && *end == '\0' && idx >= 0 && (size_t)idx < cands.size()) pick = &cands[(size_t)idx];
            for (const auto& c : cands)
                if (!pick && std::strstr(c.props.deviceName, want)) pick = &c;
            if (!pick) return fail(std::string("VGRE_VULKAN_DEVICE='") + want + "' matches no device");
        } else {
            pick = &*std::max_element(cands.begin(), cands.end(),
                                      [](const Cand& a, const Cand& b) { return a.rank < b.rank; });
        }
        physical = pick->pd;
        queueFamily = pick->family;
        limits = pick->props.limits;
        vkGetPhysicalDeviceMemoryProperties(physical, &memory);
        VkPhysicalDeviceFeatures supported{};
        vkGetPhysicalDeviceFeatures(physical, &supported);
        VkPhysicalDeviceFeatures enabled{};
        float64 = supported.shaderFloat64 != 0;
        enabled.shaderFloat64 = supported.shaderFloat64;
        int64 = supported.shaderInt64 != 0;
        enabled.shaderInt64 = supported.shaderInt64;

        std::vector<const char*> devExts;
        bool sizeControlExt = false, atomic64Ext = false, floatControlsExt = false, hostMemExt = false;
        {
            uint32_t n = 0;
            vkEnumerateDeviceExtensionProperties(physical, nullptr, &n, nullptr);
            std::vector<VkExtensionProperties> props(n);
            if (n) vkEnumerateDeviceExtensionProperties(physical, nullptr, &n, props.data());
            for (const auto& p : props) {   // required whenever the device exposes it
                if (!std::strcmp(p.extensionName, "VK_KHR_portability_subset"))
                    devExts.push_back("VK_KHR_portability_subset");
                if (!std::strcmp(p.extensionName, "VK_EXT_subgroup_size_control")) sizeControlExt = true;
                if (!std::strcmp(p.extensionName, "VK_KHR_shader_atomic_int64")) atomic64Ext = true;
                if (!std::strcmp(p.extensionName, "VK_KHR_shader_float_controls")) floatControlsExt = true;
                if (!std::strcmp(p.extensionName, "VK_EXT_external_memory_host")) hostMemExt = true;
            }
        }
        VkPhysicalDeviceSubgroupSizeControlFeaturesEXT sizeFeat{};
        sizeFeat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES_EXT;
        const bool enableSizeControl = probeSubgroups(sizeControlExt);
        if (enableSizeControl) {
            devExts.push_back("VK_EXT_subgroup_size_control");
            sizeFeat.subgroupSizeControl = 1;
        }
        VkPhysicalDeviceShaderAtomicInt64Features atomFeat{};
        atomFeat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_INT64_FEATURES;
        if (atomic64Ext && int64 && vkGetPhysicalDeviceFeatures2) {
            VkPhysicalDeviceFeatures2 f2{};
            f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            f2.pNext = &atomFeat;
            vkGetPhysicalDeviceFeatures2(physical, &f2);
            f2.pNext = nullptr;
            atomFeat.pNext = nullptr;
            atomic64 = atomFeat.shaderBufferInt64Atomics != 0;
            atomic64Shared = atomFeat.shaderSharedInt64Atomics != 0;
            if (atomic64 || atomic64Shared) devExts.push_back("VK_KHR_shader_atomic_int64");
        }
        // VK_KHR_shader_float_controls: whether shaders may keep fp32/fp64 subnormals
        // (DenormPreserve) and IEEE ±0 / Inf / NaN (SignedZeroInfNanPreserve) on request
        if (floatControlsExt && vkGetPhysicalDeviceProperties2) {
            VkPhysicalDeviceFloatControlsProperties fc{};
            fc.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FLOAT_CONTROLS_PROPERTIES;
            VkPhysicalDeviceProperties2 p2{};
            p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
            p2.pNext = &fc;
            vkGetPhysicalDeviceProperties2(physical, &p2);
            denormPreserve32 = fc.shaderDenormPreserveFloat32 != 0;
            signedZeroInfNan32 = fc.shaderSignedZeroInfNanPreserveFloat32 != 0;
            devExts.push_back("VK_KHR_shader_float_controls");
            floatControls = true;
        }
        // VK_EXT_external_memory_host (VGRE_VULKAN_HOST_IMPORT=0 keeps the copies)
        if (const char* e = std::getenv("VGRE_VULKAN_HOST_IMPORT"); e && !std::strcmp(e, "0")) hostMemExt = false;
        if (hostMemExt && vkGetPhysicalDeviceProperties2) {
            VkPhysicalDeviceExternalMemoryHostPropertiesEXT eh{};
            eh.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT;
            VkPhysicalDeviceProperties2 p2{};
            p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
            p2.pNext = &eh;
            vkGetPhysicalDeviceProperties2(physical, &p2);
            hostAlign = eh.minImportedHostPointerAlignment;
            if (hostAlign && (hostAlign & (hostAlign - 1)) == 0) {
                devExts.push_back("VK_EXT_external_memory_host");
                hostImport = true;
            }
        }
        const float priority = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = queueFamily;
        qci.queueCount = 1;
        qci.pQueuePriorities = &priority;
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = (uint32_t)devExts.size();
        dci.ppEnabledExtensionNames = devExts.empty() ? nullptr : devExts.data();
        dci.pEnabledFeatures = &enabled;
        const void* chain = nullptr;
        if (atomic64 || atomic64Shared) { atomFeat.pNext = const_cast<void*>(chain); chain = &atomFeat; }
        if (enableSizeControl) { sizeFeat.pNext = const_cast<void*>(chain); chain = &sizeFeat; }
        dci.pNext = chain;
        if (vkCreateDevice(physical, &dci, nullptr, &device) != VK_SUCCESS) return fail("vkCreateDevice failed");

#define VGRE_VK_DEV(name) \
    if (!(name = reinterpret_cast<PFN_##name>(vkGetDeviceProcAddr(device, #name)))) return fail("missing " #name);
        VGRE_VK_DEV(vkDestroyDevice)
        VGRE_VK_DEV(vkGetDeviceQueue)
        VGRE_VK_DEV(vkCreateBuffer)
        VGRE_VK_DEV(vkDestroyBuffer)
        VGRE_VK_DEV(vkGetBufferMemoryRequirements)
        VGRE_VK_DEV(vkAllocateMemory)
        VGRE_VK_DEV(vkFreeMemory)
        VGRE_VK_DEV(vkBindBufferMemory)
        VGRE_VK_DEV(vkMapMemory)
        VGRE_VK_DEV(vkUnmapMemory)
        VGRE_VK_DEV(vkCreateShaderModule)
        VGRE_VK_DEV(vkDestroyShaderModule)
        VGRE_VK_DEV(vkCreateDescriptorSetLayout)
        VGRE_VK_DEV(vkDestroyDescriptorSetLayout)
        VGRE_VK_DEV(vkCreatePipelineLayout)
        VGRE_VK_DEV(vkDestroyPipelineLayout)
        VGRE_VK_DEV(vkCreateComputePipelines)
        VGRE_VK_DEV(vkDestroyPipeline)
        VGRE_VK_DEV(vkCreateDescriptorPool)
        VGRE_VK_DEV(vkDestroyDescriptorPool)
        VGRE_VK_DEV(vkAllocateDescriptorSets)
        VGRE_VK_DEV(vkUpdateDescriptorSets)
        VGRE_VK_DEV(vkCreateCommandPool)
        VGRE_VK_DEV(vkDestroyCommandPool)
        VGRE_VK_DEV(vkAllocateCommandBuffers)
        VGRE_VK_DEV(vkFreeCommandBuffers)
        VGRE_VK_DEV(vkBeginCommandBuffer)
        VGRE_VK_DEV(vkEndCommandBuffer)
        VGRE_VK_DEV(vkCmdBindPipeline)
        VGRE_VK_DEV(vkCmdBindDescriptorSets)
        VGRE_VK_DEV(vkCmdPushConstants)
        VGRE_VK_DEV(vkCmdDispatch)
        VGRE_VK_DEV(vkCmdPipelineBarrier)
        VGRE_VK_DEV(vkCmdCopyBuffer)
        VGRE_VK_DEV(vkQueueSubmit)
        VGRE_VK_DEV(vkCreateFence)
        VGRE_VK_DEV(vkDestroyFence)
        VGRE_VK_DEV(vkWaitForFences)
#undef VGRE_VK_DEV
        if (hostImport) {
            vkGetMemoryHostPointerPropertiesEXT = reinterpret_cast<PFN_vkGetMemoryHostPointerPropertiesEXT>(
                vkGetDeviceProcAddr(device, "vkGetMemoryHostPointerPropertiesEXT"));
            if (!vkGetMemoryHostPointerPropertiesEXT) hostImport = false;
        }
        vkGetDeviceQueue(device, queueFamily, 0, &queue);

        VkCommandPoolCreateInfo pci{};
        pci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        pci.queueFamilyIndex = queueFamily;
        if (vkCreateCommandPool(device, &pci, nullptr, &pool) != VK_SUCCESS) return fail("vkCreateCommandPool failed");

        static const char* kTypes[] = {"other", "integrated GPU", "discrete GPU", "virtual GPU", "CPU"};
        apple = pick->props.vendorID == 0x106B;   // Apple (MoltenVK on Metal)
        hardware = pick->props.deviceType >= 1 && pick->props.deviceType <= 3;   // integrated / discrete / virtual GPU
        description = std::string(pick->props.deviceName) + " (" +
                      (pick->props.deviceType <= 4 ? kTypes[pick->props.deviceType] : "other") + ")";
        ok = true;
        return true;
    }

    // Host-visible, coherent memory for `typeBits`, preferring cached (fast
    // read-back) and device-local (integrated GPUs / resizable BAR).
    int memoryType(uint32_t typeBits) const {
        int best = -1, bestScore = -1;
        for (uint32_t i = 0; i < memory.memoryTypeCount; ++i) {
            if (!(typeBits & (1u << i))) continue;
            const uint32_t f = memory.memoryTypes[i].propertyFlags;
            const uint32_t need = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            if ((f & need) != need) continue;
            const int score = ((f & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) ? 2 : 0) +
                              ((f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) ? 1 : 0);
            if (score > bestScore) { best = (int)i; bestScore = score; }
        }
        return best;
    }

    // Memory for a resident allocation: device-local when `typeBits` offers it (VRAM on
    // a discrete GPU), else any type. Only reached through transfer commands.
    int deviceLocalType(uint32_t typeBits) const {
        int any = -1;
        for (uint32_t i = 0; i < memory.memoryTypeCount; ++i) {
            if (!(typeBits & (1u << i))) continue;
            if (memory.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) return (int)i;
            if (any < 0) any = (int)i;
        }
        return any;
    }
};

// The process-wide device. Deliberately never destroyed: tearing a Vulkan
// device down from static destructors races the driver's own unload.
Device& device() {
    static Device* d = [] {
        auto* dev = new Device();
        dev->init();
        return dev;
    }();
    return *d;
}

// One compiled pipeline per block shape.
struct Pipeline {
    SpirvKernel spirv;
    VkShaderModule module = 0;
    VkDescriptorSetLayout setLayout = 0;
    VkPipelineLayout layout = 0;
    VkPipeline pipeline = 0;
};

}  // namespace

// Do the device's subgroups hold the CUDA warps of a `block`-shaped work group —
// lane l of warp w is the thread with linear index 32·w + l? Vulkan leaves the
// assignment of invocations to subgroups to the implementation, so this runs a
// probe kernel once per block shape and caches the answer.
bool warpLanesLinear(const Extent& block, std::string& why);
// VGRE_VULKAN_WARP_EMULATION=1: run warp intrinsics through shared memory even where
// 32-wide subgroups exist (to test the emulation on any device).
static bool forceWarpEmulation() {
    const char* e = std::getenv("VGRE_VULKAN_WARP_EMULATION");
    return e && *e && std::strcmp(e, "0") != 0;
}

// 64-bit integers as 32-bit pairs: on Apple GPUs (Metal's compiler fails 64-bit integer
// loops), on devices without shaderInt64, or with VGRE_VULKAN_INT64_EMULATION=1 (to test
// the emulation on any device).
static bool emulate64(bool apple, bool int64) {
    const char* e = std::getenv("VGRE_VULKAN_INT64_EMULATION");
    return apple || !int64 || (e && *e && std::strcmp(e, "0") != 0);
}

static bool subnormalsKept();   // below: reported or measured subnormal preservation

struct VulkanKernel::Impl {
    std::unique_ptr<Module> module;
    const Kernel* kernel = nullptr;
    bool laneProbe = false;   // this is the lane-layout probe itself
    bool exactMath = false;   // compiled in exact-math mode (SpirvTarget::exactMath)
    std::mutex mu;
    std::map<std::tuple<uint32_t, uint32_t, uint32_t>, std::unique_ptr<Pipeline>> pipelines;

    Pipeline* pipelineFor(const Extent& block, std::string& why) {
        std::lock_guard<std::mutex> lock(mu);
        auto key = std::make_tuple(block.x, block.y, block.z);
        auto it = pipelines.find(key);
        if (it != pipelines.end()) return it->second.get();
        Device& d = device();
        auto p = std::make_unique<Pipeline>();
        SpirvTarget t;
        t.block = block;
        t.float64 = d.float64;
        t.int64 = d.int64;
        t.atomic64 = d.atomic64;
        t.atomic64Shared = d.atomic64Shared;
        t.int64Emulated = emulate64(d.apple, d.int64);
        t.exactMath = exactMath;
        t.floatControls = d.floatControls;
        t.denormPreserve32 = d.denormPreserve32;
        t.subnormalsKept = exactMath && subnormalsKept();
        t.signedZeroInfNan32 = d.signedZeroInfNan32;
        t.subgroups = d.warp && !forceWarpEmulation();
        t.subgroupWhy = d.warp ? std::string("emulation forced by VGRE_VULKAN_WARP_EMULATION") : d.warpWhy;
        if (!emitSpirv(*module, *kernel, t, p->spirv, why)) return nullptr;
        if (p->spirv.usesSubgroups && !laneProbe) {
            std::string lanes;
            if (!warpLanesLinear(block, lanes)) {   // not CUDA warps for this shape: emulate
                t.subgroups = false;
                t.subgroupWhy = lanes;
                p->spirv = SpirvKernel{};
                if (!emitSpirv(*module, *kernel, t, p->spirv, why)) return nullptr;
            }
        }
        if (p->spirv.pushConstantBytes > d.limits.maxPushConstantsSize) {
            why = "kernel parameters exceed the device's push-constant space";
            return nullptr;
        }
        if (p->spirv.sharedBytes > d.limits.maxComputeSharedMemorySize) {
            why = "__shared__ footprint exceeds the device's shared memory";
            return nullptr;
        }
        std::lock_guard<std::mutex> dlock(d.mu);
        VkShaderModuleCreateInfo smci{};
        smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        smci.codeSize = p->spirv.words.size() * 4;
        smci.pCode = p->spirv.words.data();
        if (d.vkCreateShaderModule(d.device, &smci, nullptr, &p->module) != VK_SUCCESS) {
            why = "vkCreateShaderModule failed";
            return nullptr;
        }
        std::vector<VkDescriptorSetLayoutBinding> binds(p->spirv.numBuffers);
        for (uint32_t b = 0; b < p->spirv.numBuffers; ++b) {
            binds[b] = VkDescriptorSetLayoutBinding{};
            binds[b].binding = b;
            binds[b].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            binds[b].descriptorCount = 1;
            binds[b].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo dslci{};
        dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dslci.bindingCount = (uint32_t)binds.size();
        dslci.pBindings = binds.empty() ? nullptr : binds.data();
        VkPushConstantRange pcr{};
        pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pcr.offset = 0;
        pcr.size = p->spirv.pushConstantBytes;
        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 1;
        plci.pSetLayouts = &p->setLayout;
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges = &pcr;
        if (d.vkCreateDescriptorSetLayout(d.device, &dslci, nullptr, &p->setLayout) != VK_SUCCESS ||
            d.vkCreatePipelineLayout(d.device, &plci, nullptr, &p->layout) != VK_SUCCESS) {
            why = "pipeline layout creation failed";
            destroy(*p);
            return nullptr;
        }
        VkComputePipelineCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = p->module;
        cpci.stage.pName = "main";
        cpci.layout = p->layout;
        VkPipelineShaderStageRequiredSubgroupSizeCreateInfoEXT size32{};
        if (p->spirv.usesSubgroups && d.requireSize32) {   // run this pipeline with 32-wide subgroups
            size32.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO_EXT;
            size32.requiredSubgroupSize = 32;
            cpci.stage.pNext = &size32;
        }
        if (const VkResult vr = d.vkCreateComputePipelines(d.device, 0, 1, &cpci, nullptr, &p->pipeline);
            vr != VK_SUCCESS) {
            why = "vkCreateComputePipelines failed (VkResult " + std::to_string((int)vr) + ")";
            destroy(*p);
            return nullptr;
        }
        Pipeline* raw = p.get();
        pipelines[key] = std::move(p);
        return raw;
    }

    static void destroy(Pipeline& p) {
        Device& d = device();
        if (p.pipeline) d.vkDestroyPipeline(d.device, p.pipeline, nullptr);
        if (p.layout) d.vkDestroyPipelineLayout(d.device, p.layout, nullptr);
        if (p.setLayout) d.vkDestroyDescriptorSetLayout(d.device, p.setLayout, nullptr);
        if (p.module) d.vkDestroyShaderModule(d.device, p.module, nullptr);
        p.pipeline = p.layout = p.setLayout = p.module = 0;
    }
};

VulkanKernel::VulkanKernel(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

VulkanKernel::~VulkanKernel() {
    if (!impl_) return;
    Device& d = device();
    if (!d.ok) return;
    std::lock_guard<std::mutex> dlock(d.mu);
    for (auto& kv : impl_->pipelines) Impl::destroy(*kv.second);
}

int VulkanKernel::numParams() const { return (int)impl_->kernel->params.size(); }

bool VulkanKernel::deviceAvailable(std::string* description) {
    Device& d = device();
    if (description) *description = d.description;
    return d.ok;
}

// Whether exact-math kernels can keep float subnormals on this device: reported
// (shaderDenormPreserveFloat32: the kernels request DenormPreserve), or else measured —
// a probe kernel computes products, sums and differences whose operands
// or results are subnormal, and every result must be the host's IEEE result bit for
// bit (lavapipe on Linux keeps subnormals without reporting it; on Windows it flushes
// them, and the probe sees that). Measured once per process.
static std::atomic<int> g_subnormalProbe{0};   // > 0 while the probe itself compiles / runs
static bool subnormalsKept() {
    Device& d = device();
    if (!d.ok) return false;
    if (d.floatControls && d.denormPreserve32) return true;
    if (g_subnormalProbe.load() > 0) return true;   // the probe's own compile: measure, don't decline
    static std::once_flag once;
    static bool kept = false;
    std::call_once(once, [] {
        ++g_subnormalProbe;
        static const char* kSrc = R"(
extern "C" __global__ void vgre_subnormal_probe(float* o, const float* a, const float* b, int n) {
  int i = threadIdx.x; if (i >= n) return;
  o[i] = a[i] * b[i]; o[n + i] = a[i] + b[i]; o[2 * n + i] = a[i] - b[i];
})";
        std::string err;
        auto k = VulkanKernel::compileSource(kSrc, "vgre_subnormal_probe", err, /*exactMath=*/true);
        if (k) {
            // subnormal operands and results across the whole subnormal range, and specials
            std::vector<float> a, b;
            for (int e = 0; e < 23; ++e) {
                const uint32_t sub = (1u << e) | (e ? 1u : 0u);
                float s, t;
                std::memcpy(&s, &sub, 4);
                const uint32_t tb = 0x00800000u | sub;   // just above the smallest normal
                std::memcpy(&t, &tb, 4);
                a.insert(a.end(), {s, t, 0.5f, s, -s, 1.0f});
                b.insert(b.end(), {1.0f, 1.5f, s, 0x1p-126f, t, s});
            }
            const int n = (int)a.size();
            std::vector<float> o((size_t)3 * n, 7.0f);
            float* po = o.data();
            const float* pa = a.data();
            const float* pb = b.data();
            int nn = n;
            void* args[] = {&po, &pa, &pb, &nn};
            auto resolve = [&](const void* p, const void*& base, size_t& bytes) {
                for (auto* v : {&o, &a, &b})
                    if (p == v->data()) { base = v->data(); bytes = v->size() * 4; return true; }
                return false;
            };
            std::string why;
            if (k->launch(Extent{1, 1, 1}, Extent{(uint32_t)n, 1, 1}, args, 4, resolve, &why)) {
                kept = true;
                for (int i = 0; i < n && kept; ++i) {
                    volatile float x = a[i], y = b[i];
                    const float want[3] = {x * y, x + y, x - y};
                    for (int q = 0; q < 3; ++q) kept &= std::memcmp(&o[(size_t)q * n + i], &want[q], 4) == 0;
                }
            }
        }
        --g_subnormalProbe;
    });
    return kept;
}

// ── Resident device memory (discrete GPUs) ──────────────────────────────────────
// On a device that cannot use host memory in place, launches through the runtime keep
// each VGRE allocation in a device-local buffer between launches (CUDA's rule; see
// vgre/core/device_residency.h). An entry is Clean (host and GPU agree), GpuNewer (a
// kernel wrote it; the host copy is stale) or HostNewer (the host may have changed it;
// uploaded before the next use). Data moves through one host-visible staging buffer in
// chunks, with transfer commands, so the same path runs on every device. All of it is
// guarded by the device mutex.
namespace {

enum class ResState { Clean, GpuNewer, HostNewer };
struct Resident {
    size_t bytes = 0;
    VkBuffer buffer = 0;
    VkDeviceMemory mem = 0;
    ResState state = ResState::HostNewer;
    uint64_t used = 0;     // the launch that last bound it (eviction order)
};
struct ResidentStore {
    std::map<uintptr_t, Resident> byBase;   // keyed by the allocation's base address
    VkBuffer staging = 0;
    VkDeviceMemory stagingMem = 0;
    void* stagingMap = nullptr;
    size_t stagingBytes = 0;
    uint64_t launches = 0;
};
ResidentStore& residentStore() {
    static ResidentStore* s = new ResidentStore();   // never destroyed, like the device
    return *s;
}
std::atomic<bool> g_anyResident{false};
std::atomic<uint64_t> g_resUploads{0}, g_resDownloads{0};
constexpr size_t kStagingChunk = size_t(64) << 20;

bool residencyEnabled(const Device& d) {
    static const bool off = [] {
        const char* e = std::getenv("VGRE_VULKAN_RESIDENT");
        return e && !std::strcmp(e, "0");
    }();
    return d.ok && !d.hostImport && !off;
}

void freeResident(Device& d, Resident& r) {
    if (r.buffer) d.vkDestroyBuffer(d.device, r.buffer, nullptr);
    if (r.mem) d.vkFreeMemory(d.device, r.mem, nullptr);
    r.buffer = 0;
    r.mem = 0;
}

bool ensureStaging(Device& d, ResidentStore& st, size_t bytes) {
    bytes = std::max<size_t>((bytes + 3) & ~(size_t)3, 16);
    if (st.staging && st.stagingBytes >= bytes) return true;
    if (st.stagingMap) d.vkUnmapMemory(d.device, st.stagingMem);
    if (st.staging) d.vkDestroyBuffer(d.device, st.staging, nullptr);
    if (st.stagingMem) d.vkFreeMemory(d.device, st.stagingMem, nullptr);
    st.staging = 0; st.stagingMem = 0; st.stagingMap = nullptr; st.stagingBytes = 0;
    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = bytes;
    bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (d.vkCreateBuffer(d.device, &bci, nullptr, &st.staging) != VK_SUCCESS) { st.staging = 0; return false; }
    VkMemoryRequirements req{};
    d.vkGetBufferMemoryRequirements(d.device, st.staging, &req);
    const int type = d.memoryType(req.memoryTypeBits);
    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = (uint32_t)type;
    if (type < 0 || d.vkAllocateMemory(d.device, &mai, nullptr, &st.stagingMem) != VK_SUCCESS ||
        d.vkBindBufferMemory(d.device, st.staging, st.stagingMem, 0) != VK_SUCCESS ||
        d.vkMapMemory(d.device, st.stagingMem, 0, VK_WHOLE_SIZE, 0, &st.stagingMap) != VK_SUCCESS) {
        if (st.stagingMem) d.vkFreeMemory(d.device, st.stagingMem, nullptr);
        d.vkDestroyBuffer(d.device, st.staging, nullptr);
        st.staging = 0; st.stagingMem = 0; st.stagingMap = nullptr;
        return false;
    }
    st.stagingBytes = bytes;
    return true;
}

// One buffer-to-buffer copy, submitted and waited for. The barriers order it after
// every earlier kernel or copy on the queue and make its writes visible to later
// kernels, copies and host reads.
bool submitCopy(Device& d, VkBuffer src, VkBuffer dst, uint64_t srcOff, uint64_t dstOff, uint64_t bytes) {
    VkCommandBufferAllocateInfo cbai{};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = d.pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VkCommandBuffer cmd = nullptr;
    if (d.vkAllocateCommandBuffers(d.device, &cbai, &cmd) != VK_SUCCESS) return false;
    VkCommandBufferBeginInfo cbbi{};
    cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    d.vkBeginCommandBuffer(cmd, &cbbi);
    VkMemoryBarrier before{};
    before.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    before.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    before.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    d.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                           VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &before, 0, nullptr, 0, nullptr);
    const VkBufferCopy region{srcOff, dstOff, bytes};
    d.vkCmdCopyBuffer(cmd, src, dst, 1, &region);
    VkMemoryBarrier after{};
    after.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    after.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    after.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_HOST_READ_BIT |
                          VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    d.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_HOST_BIT |
                               VK_PIPELINE_STAGE_TRANSFER_BIT,
                           0, 1, &after, 0, nullptr, 0, nullptr);
    bool ok = d.vkEndCommandBuffer(cmd) == VK_SUCCESS;
    VkFence fence = 0;
    if (ok) {
        VkFenceCreateInfo fci{};
        fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        ok = d.vkCreateFence(d.device, &fci, nullptr, &fence) == VK_SUCCESS;
        if (!ok) fence = 0;
    }
    if (ok) {
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        ok = d.vkQueueSubmit(d.queue, 1, &si, fence) == VK_SUCCESS &&
             d.vkWaitForFences(d.device, 1, &fence, 1, ~0ull) == VK_SUCCESS;
    }
    if (fence) d.vkDestroyFence(d.device, fence, nullptr);
    d.vkFreeCommandBuffers(d.device, d.pool, 1, &cmd);
    return ok;
}

// Move an allocation's bytes between the host and its resident buffer.
bool residentTransfer(Device& d, Resident& r, uint8_t* host, bool toGpu) {
    ResidentStore& st = residentStore();
    if (!r.bytes) return true;
    if (!ensureStaging(d, st, std::min(r.bytes, kStagingChunk))) return false;
    for (size_t off = 0; off < r.bytes; off += kStagingChunk) {
        const size_t n = std::min(kStagingChunk, r.bytes - off);
        if (toGpu) {
            std::memcpy(st.stagingMap, host + off, n);
            if (!submitCopy(d, st.staging, r.buffer, 0, off, n)) return false;
        } else {
            if (!submitCopy(d, r.buffer, st.staging, off, 0, n)) return false;
            std::memcpy(host + off, st.stagingMap, n);
        }
    }
    ++(toGpu ? g_resUploads : g_resDownloads);
    return true;
}

// Bring a GPU-written allocation back to the host. A failed copy leaves it GpuNewer
// (and reports it): the host bytes are then not the kernel's results.
void residentSync(Device& d, uintptr_t base, Resident& r) {
    if (r.state != ResState::GpuNewer) return;
    if (residentTransfer(d, r, reinterpret_cast<uint8_t*>(base), false)) r.state = ResState::Clean;
    else std::fprintf(stderr, "[vgre] Vulkan: copying a resident allocation back to the host failed\n");
}

void residentDropLocked(Device& d, std::map<uintptr_t, Resident>::iterator it, bool keepData) {
    ResidentStore& st = residentStore();
    if (keepData) residentSync(d, it->first, it->second);
    freeResident(d, it->second);
    st.byBase.erase(it);
    if (st.byBase.empty()) g_anyResident.store(false);
}

// Hook: the host may read or write any device memory.
void hookAll() {
    if (!g_anyResident.load()) return;
    Device& d = device();
    std::lock_guard<std::mutex> lock(d.mu);
    for (auto& [base, r] : residentStore().byBase) {
        residentSync(d, base, r);
        if (r.state == ResState::Clean) r.state = ResState::HostNewer;
    }
}

// The resident allocations overlapping [p, p + n) (they never overlap each other).
template <typename F>
void forOverlapping(uintptr_t p, size_t n, F&& f) {
    auto& m = residentStore().byBase;
    const uintptr_t end = p + std::max<size_t>(n, 1);
    std::vector<std::map<uintptr_t, Resident>::iterator> hits;
    for (auto it = m.lower_bound(end); it != m.begin();) {
        --it;
        if (it->first + std::max<size_t>(it->second.bytes, 1) <= p) break;
        hits.push_back(it);
    }
    for (auto& h : hits) f(h);
}

// Hook: the host reads (or writes) [p, p + n) of device memory.
void hookRange(const void* p, size_t n, bool write) {
    if (!g_anyResident.load()) return;
    Device& d = device();
    std::lock_guard<std::mutex> lock(d.mu);
    forOverlapping((uintptr_t)p, n, [&](std::map<uintptr_t, Resident>::iterator it) {
        residentSync(d, it->first, it->second);
        if (write && it->second.state == ResState::Clean) it->second.state = ResState::HostNewer;
    });
}

// Hook: [p, p + n) was freed or newly allocated; its GPU copies are dropped unread.
void hookRelease(const void* p, size_t n) {
    if (!g_anyResident.load()) return;
    Device& d = device();
    std::lock_guard<std::mutex> lock(d.mu);
    std::vector<uintptr_t> gone;
    forOverlapping((uintptr_t)p, n, [&](std::map<uintptr_t, Resident>::iterator it) { gone.push_back(it->first); });
    for (uintptr_t b : gone) residentDropLocked(d, residentStore().byBase.find(b), false);
}

const core::residency::Hooks kResidencyHooks{hookAll, hookRange, hookRelease};

// The resident buffer for allocation [base, base + bytes), made (and filled) on first
// use and refreshed when the host changed it. Allocations bound by this launch
// (`launch`) are not evicted to make room. nullptr when the device has no room.
Resident* residentFor(Device& d, uintptr_t base, size_t bytes, uint64_t launch, std::string& err) {
    ResidentStore& st = residentStore();
    auto it = st.byBase.find(base);
    if (it != st.byBase.end() && it->second.bytes != bytes) {   // a different allocation now
        residentDropLocked(d, it, false);
        it = st.byBase.end();
    }
    if (it == st.byBase.end()) {
        core::residency::install(&kResidencyHooks);
        Resident r;
        r.bytes = bytes;
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = std::max<size_t>((bytes + 3) & ~(size_t)3, 16);
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                    VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        for (int attempt = 0; attempt < 2 && !r.mem; ++attempt) {
            if (attempt) {   // out of device memory: evict what this launch does not use
                std::vector<uintptr_t> victims;
                for (auto& [b, v] : st.byBase)
                    if (v.used != launch) victims.push_back(b);
                if (victims.empty()) break;
                for (uintptr_t b : victims) residentDropLocked(d, st.byBase.find(b), true);
            }
            if (!r.buffer && d.vkCreateBuffer(d.device, &bci, nullptr, &r.buffer) != VK_SUCCESS) {
                r.buffer = 0;
                continue;
            }
            VkMemoryRequirements req{};
            d.vkGetBufferMemoryRequirements(d.device, r.buffer, &req);
            const int type = d.deviceLocalType(req.memoryTypeBits);
            if (type < 0) break;
            VkMemoryAllocateInfo mai{};
            mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
            mai.allocationSize = req.size;
            mai.memoryTypeIndex = (uint32_t)type;
            if (d.vkAllocateMemory(d.device, &mai, nullptr, &r.mem) != VK_SUCCESS) r.mem = 0;
        }
        if (!r.mem || d.vkBindBufferMemory(d.device, r.buffer, r.mem, 0) != VK_SUCCESS) {
            freeResident(d, r);
            err = "no device memory for a resident allocation";
            return nullptr;
        }
        it = st.byBase.emplace(base, r).first;
        g_anyResident.store(true);
    }
    Resident& r = it->second;
    r.used = launch;
    if (r.state == ResState::HostNewer) {
        if (!residentTransfer(d, r, reinterpret_cast<uint8_t*>(base), true)) {
            err = "uploading a resident allocation failed";
            return nullptr;
        }
        r.state = ResState::Clean;
    }
    return &r;
}

}  // namespace

void VulkanKernel::residencyStats(uint64_t& uploads, uint64_t& downloads, uint64_t& resident) {
    uploads = g_resUploads.load();
    downloads = g_resDownloads.load();
    Device& d = device();
    if (!d.ok) { resident = 0; return; }
    std::lock_guard<std::mutex> lock(d.mu);
    resident = residentStore().byBase.size();
}

bool VulkanKernel::residencyActive() { return residencyEnabled(device()); }

static std::atomic<uint64_t> g_hostImported{0}, g_hostCopied{0};
static thread_local bool t_failWroteInPlace = false;   // the last failed launch may have written imported memory
bool VulkanKernel::lastFailureWroteInPlace() { return t_failWroteInPlace; }
bool VulkanKernel::int64Emulated() {
    Device& d = device();
    return d.ok && emulate64(d.apple, d.int64);
}
bool VulkanKernel::hostImportAvailable() {
    Device& d = device();
    return d.ok && d.hostImport;
}
void VulkanKernel::bufferStats(uint64_t& imported, uint64_t& copied) {
    imported = g_hostImported.load();
    copied = g_hostCopied.load();
}

bool VulkanKernel::deviceIsHardware() {
    Device& d = device();
    return d.ok && d.hardware;
}

std::unique_ptr<VulkanKernel> VulkanKernel::compileSource(const std::string& source,
                                                          const std::string& name,
                                                          std::string& err, bool exactMath) {
    Device& d = device();
    if (!d.ok) { err = "no Vulkan device: " + d.description; return nullptr; }
    ParseResult pr = parse(source);
    if (!pr.ok) { err = pr.error; return nullptr; }
    auto impl = std::make_unique<Impl>();
    for (auto& kp : pr.module->kernels)
        if ((name.empty() && kp->isGlobal) || kp->name == name) { impl->kernel = kp.get(); break; }
    if (!impl->kernel) { err = "kernel not found"; return nullptr; }
    impl->module = std::move(pr.module);
    impl->exactMath = exactMath;
    // The GPU subset does not depend on the block shape: check it once now.
    SpirvTarget t;
    t.block = {64, 1, 1};
    t.float64 = d.float64;
    t.int64 = d.int64;
    t.atomic64 = d.atomic64;
    t.atomic64Shared = d.atomic64Shared;
    t.int64Emulated = emulate64(d.apple, d.int64);
    t.exactMath = exactMath;
    t.floatControls = d.floatControls;
    t.denormPreserve32 = d.denormPreserve32;
    t.subnormalsKept = exactMath && subnormalsKept();
    t.signedZeroInfNan32 = d.signedZeroInfNan32;
    t.subgroups = d.warp && !forceWarpEmulation();
    t.subgroupWhy = d.warp ? std::string("emulation forced by VGRE_VULKAN_WARP_EMULATION") : d.warpWhy;
    SpirvKernel probe;
    if (!emitSpirv(*impl->module, *impl->kernel, t, probe, err)) return nullptr;
    return std::unique_ptr<VulkanKernel>(new VulkanKernel(std::move(impl)));
}

// The device printf buffer's size: VGRE_VULKAN_PRINTF_BYTES, default 1 MiB (CUDA's
// default cudaLimitPrintfFifoSize); output past it is dropped, as on CUDA.
static size_t printfBufferBytes() {
    size_t bytes = 1u << 20;
    if (const char* e = std::getenv("VGRE_VULKAN_PRINTF_BYTES"); e && *e) {
        const unsigned long long v = std::strtoull(e, nullptr, 10);
        if (v >= 64) bytes = (size_t)v;
    }
    return bytes / 4 * 4;
}

// Format the printf records a launch left, in the order the device reserved them.
static void emitPrintfRecords(const SpirvKernel& sk, const uint32_t* w, size_t n) {
    using common::PrintfArg;
    const size_t used = std::min<size_t>(w[0], n - 1);
    size_t i = 1;
    while (i < used + 1) {
        const uint32_t call = w[i++];
        if (call >= sk.printfs.size()) break;   // a record cut off by the full buffer
        const SpirvKernel::PrintfCall& pc = sk.printfs[call];
        std::vector<PrintfArg> args;
        size_t lit = 0;
        bool complete = true;
        for (uint8_t k : pc.kinds) {
            const size_t need = k == 7 ? 0 : (k == 2 || k == 3 || k == 6) ? 2 : 1;
            if (i + need > used + 1) { complete = false; break; }
            uint64_t v = need ? w[i] : 0;
            if (need == 2) v |= (uint64_t)w[i + 1] << 32;
            i += need;
            switch (k) {
                case 0: args.push_back(PrintfArg::i32((int32_t)v)); break;
                case 1: args.push_back(PrintfArg::u32((uint32_t)v)); break;
                case 2: args.push_back(PrintfArg::i64((int64_t)v)); break;
                case 3: args.push_back(PrintfArg::u64(v)); break;
                case 4: { float f; const uint32_t b = (uint32_t)v; std::memcpy(&f, &b, 4); args.push_back(PrintfArg::f64(f)); break; }
                case 6: { double d; std::memcpy(&d, &v, 8); args.push_back(PrintfArg::f64(d)); break; }
                default: args.push_back(PrintfArg::ptr((uint64_t)(uintptr_t)pc.literals[lit++].c_str())); break;
            }
        }
        if (!complete) break;
        common::devicePrintf(pc.fmt, args.data(), args.size());
    }
}

bool VulkanKernel::launch(const Extent& grid, const Extent& block, void* const* args, int numArgs,
                          const RangeResolver& resolve, std::string* why, const ResidentFilter& resident) {
    std::string reason;
    auto decline = [&](const std::string& r) { if (why) *why = r; return false; };
    t_failWroteInPlace = false;
    Device& d = device();
    if (!d.ok) return decline("no Vulkan device");
    if (numArgs != numParams()) return decline("argument count mismatch");
    if (grid.x == 0 || grid.y == 0 || grid.z == 0) return true;   // an empty launch runs nothing
    const VkPhysicalDeviceLimits& L = d.limits;
    if (block.x > L.maxComputeWorkGroupSize[0] || block.y > L.maxComputeWorkGroupSize[1] ||
        block.z > L.maxComputeWorkGroupSize[2] ||
        (uint64_t)block.x * block.y * block.z > L.maxComputeWorkGroupInvocations)
        return decline("block shape exceeds the device's work-group limits");
    Pipeline* p = impl_->pipelineFor(block, reason);
    if (!p) return decline(reason);
    const SpirvKernel& sk = p->spirv;

    // Resolve every pointer argument to the allocation containing it. Each
    // distinct allocation becomes one GPU buffer; every pointer into it binds that
    // buffer and passes its element offset in the push constants, so pointers that
    // share an allocation see each other's writes exactly as on a CUDA device.
    std::vector<uint8_t> pc(sk.pushConstantBytes, 0);
    const uint32_t gridWords[3] = {grid.x, grid.y, grid.z};
    std::memcpy(pc.data() + kSpirvPcGridOffset, gridWords, sizeof gridWords);
    // Resident mode (a device without host import, a runtime launch): the allocations the
    // filter accepts stay in device memory. Texture snapshots and surfaces read the host
    // copies, so a kernel with either first brings every GPU-written allocation back.
    const bool residentMode = resident && residencyEnabled(d);
    if (residentMode)
        for (const SpirvParam& sp : sk.params)
            if (sp.texture || sp.surface) { hookAll(); break; }
    struct Buf { uint8_t* host = nullptr; size_t bytes = 0; bool written = false; bool imported = false;
                 bool alloc = false, wantResident = false, resident = false;   // a pointer argument's allocation
                 VkBuffer buffer = 0; VkDeviceMemory mem = 0; void* mapped = nullptr;
                 std::vector<std::pair<uint32_t, uint32_t>> elemRefs;   // (push-constant offset, element bytes)
                 uint32_t granule = 1;
                 bool snapshot = false; };   // a texture's texels, copied here from the TextureManager   // the slack must also be a multiple of this
    std::vector<Buf> bufs;                              // one per allocation (+ a dummy)
    std::vector<size_t> bindingBuf(sk.numBuffers, 0);   // binding → bufs index
    int dummy = -1;
    std::vector<std::vector<uint8_t>> texels;   // uploaded texture contents (kept alive for the copy)
    texels.reserve((size_t)numArgs);
    for (int i = 0; i < numArgs; ++i) {
        const SpirvParam& sp = sk.params[(size_t)i];
        if (sp.surface) {   // a surface object: its descriptor and its (writable) elements
            std::memcpy(pc.data() + sp.pcOffset, args[i], 8);
            uint64_t handle = 0;
            std::memcpy(&handle, args[i], 8);
            core::SurfaceObject surf;
            if (!core::TextureManager::instance().surfaceObject(handle, surf) || !surf.data)
                return decline("surface argument " + std::to_string(i) + " is not a known surface");
            if (surf.elementType == core::TextureElementType::FLOAT64)
                return decline("double-precision surfaces run on the CPU tiers");
            const size_t want = surf.elementType == core::TextureElementType::FP16 ||
                                        surf.elementType == core::TextureElementType::INT16 ||
                                        surf.elementType == core::TextureElementType::UINT16 ? 2
                                : surf.elementType == core::TextureElementType::INT8 ||
                                        surf.elementType == core::TextureElementType::UINT8 ? 1 : 4;
            if (surf.elementSize != want) return decline("a surface whose element size is not its type's runs on the CPU tiers");
            if (surf.width > 0x7fffffffu / std::max<size_t>(1, surf.height * surf.elementSize))
                return decline("a surface larger than 2 GiB runs on the CPU tiers");
            const uint32_t words[5] = {(uint32_t)surf.width, (uint32_t)surf.height, (uint32_t)surf.elementSize,
                                       (uint32_t)surf.elementType, 0};   // 0: the first byte
            std::memcpy(pc.data() + sp.texPcOffset, words, sizeof words);
            Buf sb;
            sb.host = static_cast<uint8_t*>(surf.data);
            sb.bytes = surf.width * surf.height * surf.elementSize;
            sb.written = sp.written;
            sb.elemRefs.push_back({sp.texPcOffset + 16, 1});   // the surface's first byte
            sb.granule = (uint32_t)surf.elementSize;
            if (sb.bytes > L.maxStorageBufferRange) return decline("a surface exceeds maxStorageBufferRange");
            bindingBuf[sp.texBinding] = bufs.size();
            bufs.push_back(sb);
            continue;
        }
        if (sp.texture) {   // a sampled texture object: its descriptor and texels
            std::memcpy(pc.data() + sp.pcOffset, args[i], 8);
            uint64_t handle = 0;
            std::memcpy(&handle, args[i], 8);
            core::TextureObject tex;
            texels.emplace_back();
            if (!core::TextureManager::instance().snapshotTexture(handle, tex, texels.back()))
                return decline("texture argument " + std::to_string(i) + " is not a known texture");
            using core::TextureElementType;
            using core::TextureFilterMode;
            if (sk.exactMath && (tex.desc.filterMode != core::TextureFilterMode::POINT || tex.desc.srgbDecode))
                return decline("filtered or sRGB texture sampling is not exact on Vulkan (exact-math mode)");
            if (tex.desc.elementType == TextureElementType::FLOAT64 && !d.float64)
                return decline("double-precision textures need a device with shaderFloat64");
            if (!tex.width || !tex.height || !tex.depth || tex.elementSize == 0)
                return decline("an empty texture runs on the CPU tiers");
            if (tex.width > 0x7fffffffu / std::max<size_t>(1, tex.height * tex.depth * tex.elementSize))
                return decline("a texture larger than 2 GiB runs on the CPU tiers");
            float border = tex.desc.borderColor;
            uint32_t bb;
            std::memcpy(&bb, &border, 4);
            // a mipmapped texture sampled at a LOD: upload its whole mip chain (the base level
            // first, where the other fetches read) and append the level offsets and the
            // layer stride, in floats, at word `mipHeader`
            uint32_t mipHeader = 0;
            bool layeredChain = false;   // a per-layer stride: tex2DLayeredLod samples the chain
            if (sp.texLod && tex.mips > 1) {
                std::vector<uint8_t> chain;
                std::vector<size_t> offs;
                size_t stride = 0;
                if (!core::TextureManager::instance().snapshotMipChain(handle, chain, offs, stride) ||
                    tex.desc.elementType != TextureElementType::FLOAT32 || tex.elementSize != 4 || offs.empty() ||
                    offs[0] != 0 || tex.offsetInBytes != 0 || chain.size() % 4)
                    return decline("this mipmapped texture runs on the CPU tiers");
                mipHeader = (uint32_t)(chain.size() / 4);
                layeredChain = stride != 0;
                std::vector<uint32_t> hdr;
                for (size_t o : offs) hdr.push_back((uint32_t)(o / 4));
                hdr.push_back((uint32_t)(stride / 4));
                chain.resize(chain.size() + hdr.size() * 4);
                std::memcpy(chain.data() + (size_t)mipHeader * 4, hdr.data(), hdr.size() * 4);
                texels.back() = std::move(chain);
            }
            const uint32_t flags = (tex.desc.normalizedCoords ? 1u : 0u) | (tex.desc.srgbDecode ? 2u : 0u) |
                                   (mipHeader ? 4u : 0u) | (layeredChain ? 8u : 0u);
            const uint32_t words[13] = {(uint32_t)tex.width, (uint32_t)tex.height, (uint32_t)tex.depth,
                                        (uint32_t)tex.elementSize, (uint32_t)tex.desc.elementType,
                                        (uint32_t)tex.desc.addressMode, (uint32_t)tex.desc.filterMode,
                                        flags, bb, std::max(1u, tex.layers), tex.desc.maxAnisotropy, mipHeader,
                                        tex.mips};
            // the descriptor follows the texels (and the mip header), word-aligned
            std::vector<uint8_t>& tbytes = texels.back();
            tbytes.resize((tbytes.size() + 3) / 4 * 4);
            const uint32_t descIdx = (uint32_t)(tbytes.size() / 4);
            tbytes.resize(tbytes.size() + sizeof words);
            std::memcpy(tbytes.data() + (size_t)descIdx * 4, words, sizeof words);
            std::memcpy(pc.data() + sp.texPcOffset, &descIdx, 4);
            Buf tb;
            tb.host = texels.back().data();
            tb.bytes = texels.back().size();
            tb.snapshot = true;
            if (tb.bytes > L.maxStorageBufferRange) return decline("a texture exceeds maxStorageBufferRange");
            bindingBuf[sp.texBinding] = bufs.size();
            bufs.push_back(tb);
            continue;
        }
        if (!sp.buffer) {
            std::memcpy(pc.data() + sp.pcOffset, args[i], sp.bytes);
            continue;
        }
        void* ptr = *static_cast<void* const*>(args[i]);
        if (!ptr) {   // a null pointer binds a small dummy buffer the kernel must not touch
            if (dummy < 0) { dummy = (int)bufs.size(); bufs.push_back(Buf{}); }
            bindingBuf[sp.binding] = (size_t)dummy;
            continue;
        }
        const void* base = nullptr;
        size_t size = 0;
        if (!resolve || !resolve(ptr, base, size))
            return decline("pointer argument " + std::to_string(i) + " is not a known device allocation");
        const size_t offBytes = (size_t)(static_cast<const uint8_t*>(ptr) - static_cast<const uint8_t*>(base));
        if (offBytes % sp.bytes != 0 || (sp.align && offBytes % sp.align != 0))
            return decline("pointer argument " + std::to_string(i) + " is misaligned");
        if (offBytes / sp.bytes > 0xFFFFFFFFull) return decline("pointer offset exceeds 32 bits");
        const uint32_t elemOff = (uint32_t)(offBytes / sp.bytes);
        std::memcpy(pc.data() + sp.pcOffset, &elemOff, 4);
        size_t slot = bufs.size();
        for (size_t b = 0; b < bufs.size(); ++b)
            if ((int)b != dummy && bufs[b].host == base) slot = b;
        if (slot == bufs.size()) {
            Buf nb;
            nb.host = static_cast<uint8_t*>(const_cast<void*>(base));
            nb.bytes = size;
            nb.alloc = true;
            nb.wantResident = residentMode && resident(base);
            if (size > L.maxStorageBufferRange) return decline("an allocation exceeds maxStorageBufferRange");
            bufs.push_back(nb);
        }
        bufs[slot].written |= sp.written;
        bufs[slot].elemRefs.push_back({sp.pcOffset, sp.bytes});
        bindingBuf[sp.binding] = slot;
    }
    // Device printf: a zeroed record buffer (word 0 counts the words the calls reserved).
    // Its words start on a host-import boundary, so the GPU writes them in place.
    std::vector<uint32_t> printfStore;
    uint32_t* printfWords = nullptr;
    const size_t printfCount = printfBufferBytes() / 4;
    if (sk.printfBinding >= 0) {
        const size_t pad = d.hostImport ? (size_t)d.hostAlign / 4 : 0;
        printfStore.assign(printfCount + pad, 0);
        const uintptr_t a = pad ? (uintptr_t)d.hostAlign : 4;
        printfWords = reinterpret_cast<uint32_t*>(((uintptr_t)printfStore.data() + a - 1) & ~(a - 1));
        Buf pb;
        pb.host = reinterpret_cast<uint8_t*>(printfWords);
        pb.bytes = printfCount * 4;
        pb.written = true;
        bindingBuf[(size_t)sk.printfBinding] = bufs.size();
        bufs.push_back(pb);
    }
    // Spin locks for 64-bit atomics the device has no 64-bit atomic for: all free (zero).
    std::vector<uint32_t> lockStore;
    if (sk.lockBinding >= 0) {
        const size_t pad = d.hostImport ? (size_t)d.hostAlign / 4 : 0;
        lockStore.assign(kSpirvLockWords + pad, 0);
        const uintptr_t a = pad ? (uintptr_t)d.hostAlign : 4;
        Buf lb;
        lb.host = reinterpret_cast<uint8_t*>(((uintptr_t)lockStore.data() + a - 1) & ~(a - 1));
        lb.bytes = kSpirvLockWords * 4;
        lb.written = true;
        bindingBuf[(size_t)sk.lockBinding] = bufs.size();
        bufs.push_back(lb);
    }
    // What another GPU tier (Metal's resident buffers) holds of these allocations comes
    // back to the host first, and what this kernel writes there is stale afterwards.
    for (const Buf& b : bufs)
        if (b.alloc) core::residency::othersRange(&kResidencyHooks, b.host, b.bytes, b.written);

    std::lock_guard<std::mutex> lock(d.mu);
    VkDescriptorPool dpool = 0;
    VkCommandBuffer cmd = nullptr;
    VkFence fence = 0;
    bool ok = false;
    bool submitted = false;   // the command buffer went to the queue
    // Zero copy (VK_EXT_external_memory_host): the host pages holding the buffers are
    // imported as device memory — one import per run of overlapping page ranges, so
    // allocations sharing a page share it — and each buffer is bound inside its import at
    // its own offset. The kernel then reads and writes the allocations in place: nothing
    // is copied in or out. A buffer the import cannot hold (offset alignment, size) is
    // copied as before.
    struct Import { uintptr_t start = 0, end = 0; VkDeviceMemory mem = 0; uint32_t type = 0; };
    std::vector<Import> imports;
    std::vector<int> importOf(bufs.size(), -1);
    auto cleanup = [&] {
        if (fence) d.vkDestroyFence(d.device, fence, nullptr);
        if (cmd) d.vkFreeCommandBuffers(d.device, d.pool, 1, &cmd);
        if (dpool) d.vkDestroyDescriptorPool(d.device, dpool, nullptr);
        for (Buf& b : bufs) {
            if (b.resident) continue;   // owned by the resident store
            if (b.mapped) d.vkUnmapMemory(d.device, b.mem);
            if (b.buffer) d.vkDestroyBuffer(d.device, b.buffer, nullptr);
            if (b.mem) d.vkFreeMemory(d.device, b.mem, nullptr);
        }
        for (Import& im : imports)
            if (im.mem) d.vkFreeMemory(d.device, im.mem, nullptr);
    };
    if (d.hostImport) {
        const uintptr_t a = (uintptr_t)d.hostAlign;
        std::vector<std::pair<uintptr_t, uintptr_t>> ranges;   // page range per buffer
        std::vector<size_t> order;
        for (size_t i = 0; i < bufs.size(); ++i) {
            const uintptr_t h = (uintptr_t)bufs[i].host;
            ranges.push_back({h & ~(a - 1), (h + bufs[i].bytes + a - 1) & ~(a - 1)});
            if (bufs[i].host && bufs[i].bytes && !bufs[i].snapshot) order.push_back(i);
        }
        std::sort(order.begin(), order.end(), [&](size_t x, size_t y) { return ranges[x].first < ranges[y].first; });
        for (size_t i : order) {   // merge overlapping page ranges
            if (imports.empty() || ranges[i].first >= imports.back().end) imports.push_back({ranges[i].first, ranges[i].second});
            else imports.back().end = std::max(imports.back().end, ranges[i].second);
            importOf[i] = (int)imports.size() - 1;
        }
        for (Import& im : imports) {
            VkMemoryHostPointerPropertiesEXT hp{};
            hp.sType = VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT;
            if (d.vkGetMemoryHostPointerPropertiesEXT(d.device, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT,
                                                      (const void*)im.start, &hp) != VK_SUCCESS)
                continue;
            const int type = d.memoryType(hp.memoryTypeBits);   // host-visible and coherent
            if (type < 0) continue;
            VkImportMemoryHostPointerInfoEXT imp{};
            imp.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT;
            imp.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
            imp.pHostPointer = (void*)im.start;
            VkMemoryAllocateInfo mai{};
            mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
            mai.pNext = &imp;
            mai.allocationSize = im.end - im.start;
            mai.memoryTypeIndex = (uint32_t)type;
            if (d.vkAllocateMemory(d.device, &mai, nullptr, &im.mem) != VK_SUCCESS) im.mem = 0;
            im.type = (uint32_t)type;
        }
    }
    const uint64_t launchId = residentMode ? ++residentStore().launches : 0;
    do {
        bool bufOk = true;
        for (size_t bi = 0; bi < bufs.size(); ++bi) {
            Buf& b = bufs[bi];
            if (b.wantResident) {
                std::string rerr;
                if (Resident* r = residentFor(d, (uintptr_t)b.host, b.bytes, launchId, rerr)) {
                    b.buffer = r->buffer;
                    b.resident = true;
                    continue;
                }
                if (rerr.rfind("upload", 0) == 0) { reason = rerr; bufOk = false; break; }
                // no room on the device: this allocation is copied in and out as usual
            }
            VkBufferCreateInfo bci{};
            bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            bci.size = std::max<size_t>((b.bytes + 3) & ~(size_t)3, 16);
            bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
            bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            const Import* im = importOf[bi] >= 0 && imports[(size_t)importOf[bi]].mem ? &imports[(size_t)importOf[bi]] : nullptr;
            if (im) {
                VkExternalMemoryBufferCreateInfo ext{};
                ext.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
                ext.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
                bci.pNext = &ext;
                // A buffer binds at an offset that is a multiple of its alignment, so it starts
                // `slack` bytes before the allocation; the pointers into it skip those bytes
                // through their element offsets. That needs the slack to be a whole number of
                // each pointer's elements (otherwise the buffer is copied).
                const uint64_t off = (uint64_t)((uintptr_t)b.host - im->start);
                uint64_t slack = 0;
                bool fits = true;
                for (int attempt = 0; attempt < 2 && fits; ++attempt) {
                    bci.size = std::max<uint64_t>(((uint64_t)b.bytes + slack + 3) & ~(uint64_t)3, 16);
                    if (bci.size > L.maxStorageBufferRange ||
                        d.vkCreateBuffer(d.device, &bci, nullptr, &b.buffer) != VK_SUCCESS) { b.buffer = 0; fits = false; break; }
                    VkMemoryRequirements req{};
                    d.vkGetBufferMemoryRequirements(d.device, b.buffer, &req);
                    const uint64_t want = req.alignment ? off % req.alignment : 0;
                    if (!req.alignment || !(req.memoryTypeBits & (1u << im->type))) fits = false;
                    else if (want == slack) {
                        if (off - slack + req.size <= im->end - im->start &&
                            d.vkBindBufferMemory(d.device, b.buffer, im->mem, off - slack) == VK_SUCCESS) {
                            b.imported = true;
                            break;
                        }
                        fits = false;
                    } else {   // learn the slack, then size the buffer for it
                        slack = want;
                        if (b.elemRefs.empty()) fits = false;
                        for (const auto& r : b.elemRefs) {
                            uint32_t e = 0;
                            std::memcpy(&e, pc.data() + r.first, 4);
                            if (slack % r.second || slack % b.granule || (uint64_t)e + slack / r.second > 0xFFFFFFFFull) fits = false;
                        }
                    }
                    d.vkDestroyBuffer(d.device, b.buffer, nullptr);
                    b.buffer = 0;
                }
                if (b.imported) {
                    for (const auto& r : b.elemRefs) {   // skip the slack in every pointer into it
                        uint32_t e = 0;
                        std::memcpy(&e, pc.data() + r.first, 4);
                        e += (uint32_t)(slack / r.second);
                        std::memcpy(pc.data() + r.first, &e, 4);
                    }
                    ++g_hostImported;
                    continue;
                }
                bci.size = std::max<size_t>((b.bytes + 3) & ~(size_t)3, 16);
                b.buffer = 0;
                bci.pNext = nullptr;
            }
            if (b.host && b.bytes && !b.snapshot) ++g_hostCopied;
            if (d.vkCreateBuffer(d.device, &bci, nullptr, &b.buffer) != VK_SUCCESS) { bufOk = false; break; }
            VkMemoryRequirements req{};
            d.vkGetBufferMemoryRequirements(d.device, b.buffer, &req);
            const int type = d.memoryType(req.memoryTypeBits);
            if (type < 0) { bufOk = false; break; }
            VkMemoryAllocateInfo mai{};
            mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
            mai.allocationSize = req.size;
            mai.memoryTypeIndex = (uint32_t)type;
            if (d.vkAllocateMemory(d.device, &mai, nullptr, &b.mem) != VK_SUCCESS ||
                d.vkBindBufferMemory(d.device, b.buffer, b.mem, 0) != VK_SUCCESS ||
                d.vkMapMemory(d.device, b.mem, 0, VK_WHOLE_SIZE, 0, &b.mapped) != VK_SUCCESS) {
                bufOk = false;
                break;
            }
            if (b.bytes) std::memcpy(b.mapped, b.host, b.bytes);
        }
        if (!bufOk) { if (reason.empty()) reason = "GPU buffer allocation failed"; break; }

        if (sk.numBuffers) {
            VkDescriptorPoolSize ps{};
            ps.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            ps.descriptorCount = sk.numBuffers;
            VkDescriptorPoolCreateInfo dpci{};
            dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
            dpci.maxSets = 1;
            dpci.poolSizeCount = 1;
            dpci.pPoolSizes = &ps;
            if (d.vkCreateDescriptorPool(d.device, &dpci, nullptr, &dpool) != VK_SUCCESS) {
                reason = "descriptor pool creation failed";
                break;
            }
        }
        VkDescriptorSet set = 0;
        if (dpool) {
            VkDescriptorSetAllocateInfo dsai{};
            dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
            dsai.descriptorPool = dpool;
            dsai.descriptorSetCount = 1;
            dsai.pSetLayouts = &p->setLayout;
            if (d.vkAllocateDescriptorSets(d.device, &dsai, &set) != VK_SUCCESS) {
                reason = "descriptor set allocation failed";
                break;
            }
            std::vector<VkDescriptorBufferInfo> infos(sk.numBuffers);
            std::vector<VkWriteDescriptorSet> writes(sk.numBuffers);
            for (size_t b = 0; b < sk.numBuffers; ++b) {
                infos[b] = VkDescriptorBufferInfo{bufs[bindingBuf[b]].buffer, 0, VK_WHOLE_SIZE};
                writes[b] = VkWriteDescriptorSet{};
                writes[b].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                writes[b].dstSet = set;
                writes[b].dstBinding = (uint32_t)b;
                writes[b].descriptorCount = 1;
                writes[b].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                writes[b].pBufferInfo = &infos[b];
            }
            d.vkUpdateDescriptorSets(d.device, (uint32_t)writes.size(), writes.data(), 0, nullptr);
        }

        VkCommandBufferAllocateInfo cbai{};
        cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbai.commandPool = d.pool;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1;
        if (d.vkAllocateCommandBuffers(d.device, &cbai, &cmd) != VK_SUCCESS) {
            cmd = nullptr;
            reason = "command buffer allocation failed";
            break;
        }
        VkCommandBufferBeginInfo cbbi{};
        cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        d.vkBeginCommandBuffer(cmd, &cbbi);
        d.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipeline);
        if (set) d.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->layout, 0, 1, &set, 0, nullptr);
        // Grids larger than maxComputeWorkGroupCount run as several dispatches;
        // each carries its blockIdx base in the push constants.
        const uint32_t mx = std::max(1u, L.maxComputeWorkGroupCount[0]);
        const uint32_t my = std::max(1u, L.maxComputeWorkGroupCount[1]);
        const uint32_t mz = std::max(1u, L.maxComputeWorkGroupCount[2]);
        for (uint32_t bz = 0; bz < grid.z; bz += mz)
            for (uint32_t by = 0; by < grid.y; by += my)
                for (uint32_t bx = 0; bx < grid.x; bx += mx) {
                    const uint32_t base[3] = {bx, by, bz};
                    std::memcpy(pc.data() + kSpirvPcBaseOffset, base, sizeof base);
                    d.vkCmdPushConstants(cmd, p->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                         (uint32_t)pc.size(), pc.data());
                    d.vkCmdDispatch(cmd, std::min(mx, grid.x - bx), std::min(my, grid.y - by),
                                    std::min(mz, grid.z - bz));
                }
        VkMemoryBarrier mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        d.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1,
                               &mb, 0, nullptr, 0, nullptr);
        if (d.vkEndCommandBuffer(cmd) != VK_SUCCESS) { reason = "command buffer recording failed"; break; }

        VkFenceCreateInfo fci{};
        fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        if (d.vkCreateFence(d.device, &fci, nullptr, &fence) != VK_SUCCESS) {
            fence = 0;
            reason = "fence creation failed";
            break;
        }
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        // From here the GPU may run (part of) the kernel: what it writes to imported host
        // allocations lands in host memory, so a failure cannot be retried on another tier.
        submitted = true;
        if (d.vkQueueSubmit(d.queue, 1, &si, fence) != VK_SUCCESS) { reason = "vkQueueSubmit failed"; break; }
        if (d.vkWaitForFences(d.device, 1, &fence, 1, ~0ull) != VK_SUCCESS) {
            reason = "the GPU did not complete the dispatch";
            break;
        }
        for (Buf& b : bufs)
            if (b.written && b.bytes && !b.imported && !b.resident) std::memcpy(b.host, b.mapped, b.bytes);
        ok = true;
    } while (false);
    // What the kernel wrote to resident allocations stays on the GPU (GpuNewer). After a
    // failed launch the GPU copies of the allocations it may have written are not trusted:
    // the host's bytes (untouched) are uploaded again before their next use.
    for (Buf& b : bufs)
        if (b.resident && b.written) {
            auto it = residentStore().byBase.find((uintptr_t)b.host);
            if (it != residentStore().byBase.end())
                it->second.state = ok ? ResState::GpuNewer
                                      : (it->second.state == ResState::GpuNewer ? ResState::GpuNewer : ResState::HostNewer);
        }
    cleanup();
    if (!ok && submitted)
        for (const Buf& b : bufs) t_failWroteInPlace |= b.imported && b.written;
    if (!ok) return decline(reason);
    if (printfWords) emitPrintfRecords(sk, printfWords, printfCount);
    return true;
}

}  // namespace frontend
}  // namespace compiler
}  // namespace vgre

namespace vgre {
namespace compiler {
namespace frontend {

bool warpLanesLinear(const Extent& block, std::string& why) {
    static std::mutex mu;
    static std::map<std::tuple<uint32_t, uint32_t, uint32_t>, bool> known;
    static std::unique_ptr<VulkanKernel> probe;
    static std::string probeErr;
    std::lock_guard<std::mutex> lock(mu);
    const auto key = std::make_tuple(block.x, block.y, block.z);
    auto it = known.find(key);
    if (it == known.end()) {
        if (!probe && probeErr.empty()) {
            static const char* kSrc = R"(
extern "C" __global__ void vgre_warp_lane_probe(int* out) {
  int me = threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
  out[2 * me] = __shfl_sync(0xffffffffu, me, me & 31);
  out[2 * me + 1] = __shfl_sync(0xffffffffu, me, 0);
})";
            probe = VulkanKernel::compileSource(kSrc, "vgre_warp_lane_probe", probeErr);
            if (probe) probe->impl_->laneProbe = true;
            else if (probeErr.empty()) probeErr = "the warp lane probe did not compile";
        }
        bool linear = false;
        if (probe) {
            const size_t n = (size_t)block.x * block.y * block.z;
            std::vector<int> out(2 * n, -1);
            int* op = out.data();
            void* args[] = {&op};
            auto resolve = [&](const void* p, const void*& base, size_t& bytes) {
                if (p != out.data()) return false;
                base = out.data(); bytes = out.size() * sizeof(int); return true;
            };
            std::string r;
            if (probe->launch(Extent{1, 1, 1}, block, args, 1, resolve, &r)) {
                linear = true;
                for (size_t t = 0; t < n && linear; ++t)
                    linear = out[2 * t] == (int)t && out[2 * t + 1] == (int)(t & ~(size_t)31);
            } else {
                probeErr = "the warp lane probe did not run: " + r;
            }
        }
        if (!probe) { why = "warp intrinsics: " + probeErr; return false; }
        it = known.emplace(key, linear).first;
    }
    if (!it->second) why = "the device's subgroups do not hold CUDA warps (lanes 32·w … 32·w+31) for this block shape";
    return it->second;
}

}  // namespace frontend
}  // namespace compiler
}  // namespace vgre
