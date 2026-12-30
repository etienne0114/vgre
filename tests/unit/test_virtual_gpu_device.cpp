/**
 * VGRE Unit Tests — Virtual GPU Device
 * Tests device instance creation, properties, context, and stream management.
 */
#include "vgre/core/virtual_gpu_device.h"
#include "vgre/api/vgre_c_api.h"

#include <cassert>
#include <cstring>
#include <iostream>

using namespace vgre;
using namespace vgre::core;

void test_device_creation() {
  VirtualGPUDevice dev(0);
  dev.detectHardware();

  assert(dev.getId() == 0);

  const auto &props = dev.getProperties();
  assert(strlen(props.name) > 0);
  assert(props.totalGlobalMem > 0);
  assert(props.maxThreadsPerBlock > 0);
  assert(props.multiProcessorCount > 0);
  assert(props.warpSize == 32);
  assert(props.major >= 1);

  std::cout << "[PASS] Device creation: " << props.name << std::endl;
  std::cout << "[PASS] VRAM: " << props.totalGlobalMem / (1024 * 1024) << " MB"
            << std::endl;
  std::cout << "[PASS] SM Count: " << props.multiProcessorCount << std::endl;
}

void test_context() {
  VirtualGPUDevice dev(0);
  dev.detectHardware();

  assert(!dev.hasContext());
  assert(dev.createContext() == VGREResult::SUCCESS);
  assert(dev.hasContext());

  // Double create should return ALREADY_EXISTS
  assert(dev.createContext() == VGREResult::ERR_ALREADY_EXISTS);

  assert(dev.destroyContext() == VGREResult::SUCCESS);
  assert(!dev.hasContext());

  std::cout << "[PASS] Context management" << std::endl;
}

void test_streams() {
  VirtualGPUDevice dev(0);
  dev.detectHardware();
  dev.createContext();

  StreamId s1, s2;
  assert(dev.createStream(s1) == VGREResult::SUCCESS);
  (void)s1;
  assert(dev.createStream(s2) == VGREResult::SUCCESS);
  (void)s2;
  assert(s1 != s2);

  assert(dev.synchronizeStream(s1) == VGREResult::SUCCESS);
  assert(dev.destroyStream(s1) == VGREResult::SUCCESS);
  assert(dev.destroyStream(s2) == VGREResult::SUCCESS);

  // Destroy non-existent stream
  assert(dev.destroyStream(999) == VGREResult::ERR_INVALID_VALUE);

  dev.destroyContext();
  std::cout << "[PASS] Stream management" << std::endl;
}

void test_device_id() {
  VirtualGPUDevice dev0(0);
  VirtualGPUDevice dev1(1);

  assert(dev0.getId() == 0);
  assert(dev1.getId() == 1);

  dev0.setId(42);
  assert(dev0.getId() == 42);

  std::cout << "[PASS] Device ID management" << std::endl;
}

// The memory settings decide what a device reports, before and after hardware detection.
bool test_memory_settings() {
  auto memory = [](const char *size, const char *cap) {
    vgre_set_config("VGRE_DEFAULT_MEMORY_GB", size);
    vgre_set_config("VGRE_MAX_MEMORY_GB", cap);
    VirtualGPUDevice dev(0);
    const size_t before = dev.getProperties().totalGlobalMem >> 30;
    dev.detectHardware();
    const size_t after = dev.getProperties().totalGlobalMem >> 30;
    return before == after ? after : 0;
  };
  const bool ok = memory("6", "") == 6 && memory("48", "") == 32 && memory("48", "64") == 48 &&
                  memory("6", "2") == 2 && memory("none", "3") == 3;
  vgre_set_config("VGRE_DEFAULT_MEMORY_GB", "");
  vgre_set_config("VGRE_MAX_MEMORY_GB", "");
  std::cout << (ok ? "[PASS]" : "[FAIL]") << " Memory settings" << std::endl;
  return ok;
}

int main() {
  if (!test_memory_settings()) return 1;
  std::cout << "=== VGRE Virtual GPU Device Unit Tests ===" << std::endl;

  test_device_creation();
  test_context();
  test_streams();
  test_device_id();

  std::cout << "\nAll device tests passed!" << std::endl;
  return 0;
}
