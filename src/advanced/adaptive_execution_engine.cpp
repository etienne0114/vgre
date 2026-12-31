#include "vgre/advanced/adaptive_execution_engine.h"
#include "vgre/api/vgre_c_api.h"
#include "vgre/common/cpu_features.h"  // vgre::cpu::supports — runtime ISA seed
#include "vgre/common/logger.h"
#include "vgre/runtime/cpu_parallel_executor.h"
#include "vgre/runtime/vector_engine.h"

// System Headers
#include <cstdlib>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <random>
#include <thread>
#include <vector>

#include "vgre/common/openmp_helper.h"

#include "vgre/common/os_backend.h"
#if defined(__linux__)
#include <dirent.h>
#include <linux/perf_event.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#endif

#if defined(__APPLE__)
#include <IOKit/IOKitLib.h>   // linked via IOKit framework (see CMakeLists APPLE)
#include <sys/sysctl.h>
#endif

#if defined(_WIN32)
#include <wbemidl.h>
#include <comdef.h>
#pragma comment(lib, "wbemuuid.lib")
#pragma comment(lib, "ole32.lib")
#pragma comment(lib, "oleaut32.lib")
#endif

// ── PerfSampler implementation (Linux only) ────────────────────────────────
#if defined(__linux__)
PerfSampler::PerfSampler() {
    struct perf_event_attr attr{};
    attr.type           = PERF_TYPE_HARDWARE;
    attr.size           = sizeof(attr);
    attr.config         = PERF_COUNT_HW_INSTRUCTIONS;
    attr.disabled       = 1;   // start disabled; caller calls start()
    attr.exclude_kernel = 1;   // userspace instructions only
    attr.exclude_hv     = 1;
    // pid=0 → current thread, cpu=-1 → any CPU, group_fd=-1 → standalone
    fd = static_cast<int>(syscall(SYS_perf_event_open, &attr,
                                  /*pid=*/0, /*cpu=*/-1,
                                  /*group_fd=*/-1, /*flags=*/0));
    // fd == -1: perf_event unavailable (paranoid > 1, VM, no permission).
    // All methods below are no-ops in that case.
}

PerfSampler::~PerfSampler() {
    if (fd >= 0) { close(fd); fd = -1; }
}

void PerfSampler::start() {
    if (fd < 0) return;
    ioctl(fd, PERF_EVENT_IOC_RESET,  0);
    ioctl(fd, PERF_EVENT_IOC_ENABLE, 0);
}

uint64_t PerfSampler::stop() {
    if (fd < 0) return 0;
    ioctl(fd, PERF_EVENT_IOC_DISABLE, 0);
    uint64_t count = 0;
    if (::read(fd, &count, sizeof(count)) != static_cast<ssize_t>(sizeof(count)))
        count = 0;
    return count;
}
#endif // __linux__

namespace vgre {
namespace advanced {

AdaptiveExecutionEngine::AdaptiveExecutionEngine()
    : maxCores_(static_cast<int>(std::thread::hardware_concurrency())),
      realFlopsAcct_(0),
      realBytesAcct_(0),
      lastFlops_(0),
      lastBytes_(0),
      lastSampleTime_(std::chrono::steady_clock::now()) {

  // Seed the optimal vector width from the RUNNING CPU (CPUID), so a profile
  // consumed before the first benchmark still reflects this machine's ISA.
  {
      int w = 1;
      if (vgre::cpu::supports("avx512f")) w = 16;
      else if (vgre::cpu::supports("avx2")) w = 8;
      else if (vgre::cpu::supports("sse4.1")) w = 4;
      globalOptimalVectorWidth_.store(w, std::memory_order_relaxed);
  }

  // Allow the moving-average alpha to be tuned at runtime via env var.
  // VGRE_ADAPTIVE_ALPHA=0.1  → smoother (less reactive to spikes)
  // VGRE_ADAPTIVE_ALPHA=0.8  → more reactive (follows real-time load)
  const char* alphaEnv = vgre_get_config("VGRE_ADAPTIVE_ALPHA");
  if (alphaEnv) {
      double v = std::atof(alphaEnv);
      if (v >= 0.01 && v <= 0.99) {
          movingAvgAlpha_ = v;
          VGRE_LOG_INFO("AdaptiveExecutionEngine",
                        "VGRE_ADAPTIVE_ALPHA set to " + std::to_string(v));
      } else {
          VGRE_LOG_WARN("AdaptiveExecutionEngine",
                        "VGRE_ADAPTIVE_ALPHA=" + std::string(alphaEnv) +
                        " out of range [0.01, 0.99]; using default 0.3");
      }
  }

  VGRE_LOG_INFO("AdaptiveExecutionEngine",
                "Initialized with " + std::to_string(maxCores_) + " max cores. "
                "movingAvgAlpha=" + std::to_string(movingAvgAlpha_));
}

AdaptiveExecutionEngine::~AdaptiveExecutionEngine() { stopCalibration(); }

void AdaptiveExecutionEngine::stopCalibration() {
  // Signal runBenchmark() to exit its loops early, then join so we never
  // access members after they have been destroyed.
  shuttingDown_.store(true, std::memory_order_release);
  if (benchmarkThread_.joinable()) {
      benchmarkThread_.join();
  }
}

// ── Clear profiles ─────────────────────────────────────────────────────────
void AdaptiveExecutionEngine::clearProfiles() {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  profiles_.clear();
  totalGflops_ = 0;
  totalLatencyMs_ = 0;
  totalExecutions_ = 0;
  activeKernels_ = 0;
}

double AdaptiveExecutionEngine::getAvgLatencyMs() const {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  return (totalExecutions_ > 0) ? totalLatencyMs_ / totalExecutions_ : 0.0;
}

float AdaptiveExecutionEngine::getDeviceTemperature() const {
#if defined(__linux__)
  // ── Linux: thermal_zone (primary) + hwmon (secondary) ────────────────────
  // Many modern CPUs (AMD Zen via k10temp, Intel via coretemp) expose their
  // real temperature only through hwmon, not thermal_zone. Check both.
  float maxTempC = 0.0f;

  // Pass 1: /sys/class/thermal/thermal_zoneN/temp (millidegrees Celsius)
  {
    DIR *dir = opendir("/sys/class/thermal");
    if (dir) {
      struct dirent *entry = nullptr;
      while ((entry = readdir(dir)) != nullptr) {
        if (std::strncmp(entry->d_name, "thermal_zone", 12) != 0) continue;
        std::ifstream f(std::string("/sys/class/thermal/") + entry->d_name + "/temp");
        int milliC = 0;
        if (f.is_open() && (f >> milliC)) {
          float t = static_cast<float>(milliC) / 1000.0f;
          if (t > maxTempC && t < 150.0f) maxTempC = t;
        }
      }
      closedir(dir);
    }
  }

  // Pass 2: /sys/class/hwmon/hwmonN/tempM_input (millidegrees Celsius)
  // Prioritise sensors named "k10temp" (AMD) or "coretemp" (Intel).
  {
    DIR *dir = opendir("/sys/class/hwmon");
    if (dir) {
      struct dirent *entry = nullptr;
      while ((entry = readdir(dir)) != nullptr) {
        if (std::strncmp(entry->d_name, "hwmon", 5) != 0) continue;
        std::string base = std::string("/sys/class/hwmon/") + entry->d_name;

        // Check sensor name — only accept CPU thermal sensors
        std::ifstream nameFile(base + "/name");
        std::string sensorName;
        bool isCpuSensor = true; // default: accept all if name file absent
        if (nameFile.is_open()) {
          std::getline(nameFile, sensorName);
          // Reject obviously-non-CPU sensors (NVMe, ACPI-fan, etc.)
          if (sensorName.find("nvme") != std::string::npos ||
              sensorName.find("drivetemp") != std::string::npos) {
            isCpuSensor = false;
          }
        }
        if (!isCpuSensor) continue;

        // Read tempM_input files (M=1..16)
        for (int m = 1; m <= 16; ++m) {
          std::ifstream tf(base + "/temp" + std::to_string(m) + "_input");
          int milliC = 0;
          if (tf.is_open() && (tf >> milliC)) {
            float t = static_cast<float>(milliC) / 1000.0f;
            if (t > maxTempC && t < 150.0f) maxTempC = t;
          } else {
            break; // No more tempM_input files in this hwmon device
          }
        }
      }
      closedir(dir);
    }
  }

  if (maxTempC > 0.0f) return maxTempC;

#elif defined(__APPLE__)
  // ── macOS: IOKit SMC — multiple candidate keys ────────────────────────────
  // Try in priority order:
  //   TC0P  CPU package proximity (Intel, all gens)
  //   TC0F  CPU die temperature   (Intel Haswell+)
  //   Tp09  P-core temperature    (Apple Silicon M-series)
  //   Tp0P  P-core proximity      (Apple Silicon M-series)
  {
    enum : uint32_t { kSMCHandleYPCEvent = 2, kSMCReadKey = 5 };
#pragma pack(push, 1)
    struct SMCKeyInfoData { uint32_t dataSize; uint32_t dataType; uint8_t dataAttributes; };
    struct SMCKeyData {
      uint32_t key; uint8_t vers[6]; uint8_t pLimitData[16];
      SMCKeyInfoData keyInfo; uint8_t result; uint8_t status;
      uint8_t data8; uint32_t data32; uint8_t bytes[32];
    };
#pragma pack(pop)

    // SMC key list in descending priority: most informative first.
    // Each entry: 4-character key code packed as uint32_t big-endian.
    static const uint32_t kKeys[] = {
      // Intel: CPU package / die
      ('T'<<24)|('C'<<16)|('0'<<8)|'P',  // TC0P — CPU Package Proximity
      ('T'<<24)|('C'<<16)|('0'<<8)|'F',  // TC0F — CPU Die
      // Apple Silicon: P-core, E-core
      ('T'<<24)|('p'<<16)|('0'<<8)|'9',  // Tp09 — P-core
      ('T'<<24)|('p'<<16)|('0'<<8)|'P',  // Tp0P — P-core proximity
      ('T'<<24)|('p'<<16)|('1'<<8)|'9',  // Tp19 — E-core
    };

    io_service_t service = IOServiceGetMatchingService(
#if defined(kIOMainPortDefault)
        kIOMainPortDefault,
#else
        kIOMasterPortDefault,
#endif
        IOServiceMatching("AppleSMC"));
    if (service != IO_OBJECT_NULL) {
      io_connect_t conn = IO_OBJECT_NULL;
      kern_return_t kr = IOServiceOpen(service, mach_task_self(), 0, &conn);
      IOObjectRelease(service);
      if (kr == kIOReturnSuccess) {
        for (uint32_t key : kKeys) {
          SMCKeyData in = {}, out = {};
          in.key = key;
          in.keyInfo.dataSize = 4;
          in.data8 = static_cast<uint8_t>(kSMCReadKey);
          size_t outSize = sizeof(out);
          kr = IOConnectCallStructMethod(conn, kSMCHandleYPCEvent,
                                         &in, sizeof(in), &out, &outSize);
          if (kr == kIOReturnSuccess && out.keyInfo.dataSize > 0) {
            // SP78 fixed-point Q7.8: 8-bit integer + 8-bit fraction
            int16_t raw = static_cast<int16_t>(
                (static_cast<uint16_t>(out.bytes[0]) << 8) |
                 static_cast<uint16_t>(out.bytes[1]));
            float t = static_cast<float>(raw) / 256.0f;
            if (t > 0.0f && t < 150.0f) { IOServiceClose(conn); return t; }
          }
        }
        IOServiceClose(conn);
      }
    }
  }
  // Fallback: optional helper writes temperature to configurable path
  {
    const char* e = vgre_get_config("VGRE_CPU_TEMP_PATH");
    std::string tempPath = e ? e : (vgre::os::get_temp_dir() + "/.vgre_cpu_temp");
    std::ifstream f(tempPath);
    float t = 0.0f;
    if (f.is_open() && (f >> t) && t > 0.0f && t < 150.0f) return t;
  }
  return 0.0f;

#elif defined(_WIN32)
  // ── Windows: WMI MSAcpi_ThermalZoneTemperature via background thread ──────
  // COM must not be re-initialized on a thread that already belongs to an
  // apartment. We use a dedicated process-lifetime background thread that owns
  // its own MTA apartment, queries WMI every 5 seconds, and stores the result
  // in an atomic. The main thread just reads the cached value.
  {
    static std::atomic<float>    s_cachedTemp{0.0f};
    static std::atomic<bool>     s_threadRunning{false};
    static std::once_flag        s_startOnce;

    std::call_once(s_startOnce, []() {
      // Detached process-lifetime thread — intentionally not joined.
      std::thread([]() {
        s_threadRunning.store(true, std::memory_order_relaxed);

        // WMI query requires COM. Initialize an MTA apartment for this thread.
        HRESULT hrCo = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
        if (FAILED(hrCo) && hrCo != S_FALSE && hrCo != RPC_E_CHANGED_MODE) {
          return; // COM unavailable — leave s_cachedTemp at 0.0f
        }
        // CoInitializeSecurity: best-effort (may already be set process-wide).
        CoInitializeSecurity(nullptr, -1, nullptr, nullptr,
                             RPC_C_AUTHN_LEVEL_PKT_PRIVACY,
                             RPC_C_IMP_LEVEL_IMPERSONATE,
                             nullptr, EOAC_NONE, nullptr);

        while (s_threadRunning.load(std::memory_order_relaxed)) {
          float maxTemp = 0.0f;

          IWbemLocator* pLoc = nullptr;
          HRESULT hr = CoCreateInstance(__uuidof(WbemLocator), nullptr,
                                         CLSCTX_INPROC_SERVER, __uuidof(IWbemLocator),
                                         reinterpret_cast<void**>(&pLoc));
          if (SUCCEEDED(hr) && pLoc) {
            IWbemServices* pSvc = nullptr;
            hr = pLoc->ConnectServer(_bstr_t(L"ROOT\\WMI"), nullptr, nullptr,
                                      nullptr, WBEM_FLAG_CONNECT_USE_MAX_WAIT,
                                      nullptr, nullptr, &pSvc);
            pLoc->Release();
            if (SUCCEEDED(hr) && pSvc) {
              CoSetProxyBlanket(pSvc, RPC_C_AUTHN_WINNT, RPC_C_AUTHZ_NONE, nullptr,
                                RPC_C_AUTHN_LEVEL_CALL, RPC_C_IMP_LEVEL_IMPERSONATE,
                                nullptr, EOAC_NONE);

              IEnumWbemClassObject* pEnum = nullptr;
              hr = pSvc->ExecQuery(
                  _bstr_t(L"WQL"),
                  _bstr_t(L"SELECT CurrentTemperature FROM MSAcpi_ThermalZoneTemperature"),
                  WBEM_FLAG_FORWARD_ONLY | WBEM_FLAG_RETURN_IMMEDIATELY,
                  nullptr, &pEnum);
              if (SUCCEEDED(hr) && pEnum) {
                IWbemClassObject* pObj = nullptr;
                ULONG uRet = 0;
                while (pEnum->Next(5000 /*ms*/, 1, &pObj, &uRet) == S_OK && uRet == 1) {
                  VARIANT vt;
                  VariantInit(&vt);
                  if (SUCCEEDED(pObj->Get(L"CurrentTemperature", 0, &vt, nullptr, nullptr))) {
                    if (vt.vt == VT_I4 && vt.lVal > 2732) {
                      // Value is in tenths of Kelvin
                      float t = static_cast<float>(vt.lVal) / 10.0f - 273.15f;
                      if (t > maxTemp && t < 150.0f) maxTemp = t;
                    }
                  }
                  VariantClear(&vt);
                  pObj->Release();
                }
                pEnum->Release();
              }
              pSvc->Release();
            }
          }

          s_cachedTemp.store(maxTemp, std::memory_order_relaxed);
          // Wait 5 seconds between polls — use CV so it is interruptible.
          static std::mutex s_tempPollMutex;
          static std::condition_variable s_tempPollCv;
          std::unique_lock<std::mutex> pollLock(s_tempPollMutex);
          s_tempPollCv.wait_for(pollLock, std::chrono::seconds(5));
        }

        CoUninitialize();
      }).detach();
    });

    return s_cachedTemp.load(std::memory_order_relaxed);
  }
#endif // _WIN32

  // Temperature sensor unavailable on this platform or environment.
  return 0.0f;
}

double AdaptiveExecutionEngine::getTotalGFLOPS() const {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  return totalGflops_;
}

double AdaptiveExecutionEngine::getMaxGFLOPS() const {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  return maxGflops_;
}

int AdaptiveExecutionEngine::getActiveKernelCount() const {
  return activeKernels_.load(std::memory_order_relaxed);
}

void AdaptiveExecutionEngine::kernelLaunchBegin() {
  activeKernels_.fetch_add(1, std::memory_order_relaxed);
  totalKernelsLaunched_.fetch_add(1, std::memory_order_relaxed);
}

void AdaptiveExecutionEngine::kernelLaunchEnd() {
  activeKernels_.fetch_sub(1, std::memory_order_relaxed);
}

uint64_t AdaptiveExecutionEngine::getTotalKernelsLaunched() const {
  return totalKernelsLaunched_.load(std::memory_order_relaxed);
}

double AdaptiveExecutionEngine::getMemoryBandwidth() const {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  return totalBandwidth_;
}

double AdaptiveExecutionEngine::getMaxMemoryBandwidth() const {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  return maxMemoryBandwidth_;
}

// ── Singleton ──────────────────────────────────────────────────────────────
AdaptiveExecutionEngine &AdaptiveExecutionEngine::instance() {
  // Never destroyed: worker threads and the engine's exit handler can outlive static destruction.
  static AdaptiveExecutionEngine *inst = [] {
    auto *engine = new AdaptiveExecutionEngine();
    std::atexit([] { instance().stopCalibration(); });
    return engine;
  }();
  return *inst;
}

} // namespace advanced
} // namespace vgre
