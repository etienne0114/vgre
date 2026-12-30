#include "vgre/advanced/ipc_manager.h"
#include <algorithm>  // std::sort/min_element/find_if/... (don't rely on transitive includes)
#include "vgre/advanced/secure_channel.h"
#include "vgre/advanced/tcp_cluster.h"
#include "vgre/api/vgre_c_api.h"
#include "vgre/common/logger.h"
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <random>
#include <chrono>
#if !defined(_WIN32)
#include <sys/stat.h>
#include <sys/random.h>   // getrandom()
#endif
#include <thread>

#include "vgre/common/os_backend.h"

// HMAC-SHA256 comes from VGRE's in-tree crypto (secure_channel_crypto.cpp);
// only the OS random source is platform-specific.
#if defined(_WIN32)
#include <windows.h>
#include <wincrypt.h>
#endif
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>

// Platform-specific shared memory includes
#if defined(__APPLE__)
#include <sys/stat.h>
#endif

namespace vgre {
namespace advanced {

namespace {
#if !defined(_WIN32)
// POSIX shared-memory object name: VGRE_SHM_NAME plus the optional
// VGRE_SHM_SUFFIX (per-test/per-deployment isolation). macOS limits these names
// to 31 characters (PSHMNAMLEN) and rejects longer ones with ENAMETOOLONG, so a
// name over the limit is replaced by a fixed-length FNV-1a digest of itself —
// still unique per suffix and identical in every process that computes it.
std::string posixShmName() {
  std::string name = VGRE_SHM_NAME;
  if (name.empty() || name[0] != '/') name = "/" + name;
  if (const char* suffix = vgre_get_config("VGRE_SHM_SUFFIX"); suffix && *suffix)
    name += "_" + std::string(suffix);
  constexpr size_t kMaxPortableShmName = 31;
  if (name.size() > kMaxPortableShmName) {
    uint64_t h = 1469598103934665603ULL;
    for (unsigned char c : name) { h ^= c; h *= 1099511628211ULL; }
    char buf[32];
    std::snprintf(buf, sizeof(buf), "/vgre_%016llx", (unsigned long long)h);
    name = buf;
  }
  return name;
}
#endif

static bool processIsAlive(int32_t pid) {
  if (pid <= 0) {
    return false;
  }
#if defined(_WIN32)
  HANDLE process = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE,
                               static_cast<DWORD>(pid));
  if (!process) {
    return false;
  }
  DWORD exitCode = 0;
  bool alive = (GetExitCodeProcess(process, &exitCode) != 0) &&
               (exitCode == STILL_ACTIVE);
  CloseHandle(process);
  return alive;
#else
  return kill(static_cast<pid_t>(pid), 0) == 0 || errno == EPERM;
#endif
}

// Generate HMAC-SHA256 for authentication using VGRE's internal crypto.
// This avoids a dependency on OpenSSL while using the same HMAC-SHA256
// implementation already present in secure_channel_crypto.cpp.
static void generateHMAC(const uint8_t* data, size_t len, const std::string& secret, uint8_t* hmac) {
    vgre::advanced::crypto::hmac_sha256(
        reinterpret_cast<const uint8_t*>(secret.data()), secret.size(),
        data, len, hmac);
}

// Generate random token (platform-specific)
static void generateRandomToken(uint8_t* token, size_t size) {
#if defined(_WIN32)
    HCRYPTPROV hProv = 0;
    if (CryptAcquireContext(&hProv, NULL, NULL, PROV_RSA_FULL, CRYPT_VERIFYCONTEXT)) {
        CryptGenRandom(hProv, size, token);
        CryptReleaseContext(hProv, 0);
    } else {
        // Fallback to std::random_device
        std::random_device rd;
        std::mt19937_64 gen(rd());
        std::uniform_int_distribution<unsigned short> dist(0, 255);
        for (size_t i = 0; i < size; ++i) {
            token[i] = static_cast<uint8_t>(dist(gen));
        }
    }
#elif defined(__APPLE__)
    // macOS: Use arc4random_buf
    arc4random_buf(token, size);
#else
    // Linux: Use getrandom if available, otherwise std::random_device
    #if defined(__linux__)
    ssize_t ret = getrandom(token, size, 0);
    if (ret == static_cast<ssize_t>(size)) {
        return;
    }
    #endif
    // Fallback
    std::random_device rd;
    std::mt19937_64 gen(rd());
    std::uniform_int_distribution<unsigned short> dist(0, 255);
    for (size_t i = 0; i < size; ++i) {
        token[i] = static_cast<uint8_t>(dist(gen));
    }
#endif
}
} // namespace

IPCManager &IPCManager::instance() {
  // D5: Meyers singleton — destructor is called at static-storage teardown,
  // so IPCManager::shutdown() runs on process exit and SHM/handles are released.
  // The previous `new IPCManager()` leaked the object and prevented ASAN/valgrind
  // from reporting clean exits.
  static IPCManager inst;
  return inst;
}

namespace {
// The HMAC key every cooperating VGRE process of this user must share: the
// shared-memory state is authenticated with it, so a per-process random key
// would make every second process reject the state. It lives in a file only the
// user can read (0600 / the user's profile), created atomically on first use, so
// it is exactly as private as the owner-only shared-memory segment it protects.
std::string userSecretPath() {
#if defined(_WIN32)
  const char *base = std::getenv("LOCALAPPDATA");
  if (!base || !*base) return {};
  return std::string(base) + "\\VGRE\\ipc_secret";
#else
  const char *home = std::getenv("HOME");
  if (!home || !*home) return {};
  return std::string(home) + "/.vgre/ipc_secret";
#endif
}

bool readSecretFile(const std::string &path, std::string &out) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return false;
  std::string data((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  if (data.size() != 32) return false;
  out = std::move(data);
  return true;
}

// Returns false only when no per-user location is usable at all.
bool loadOrCreateUserSecret(std::string &out, void (*fillRandom)(uint8_t *, size_t)) {
  const std::string path = userSecretPath();
  if (path.empty()) return false;
  if (readSecretFile(path, out)) return true;
  const std::string dir = path.substr(0, path.find_last_of("/\\"));
#if defined(_WIN32)
  CreateDirectoryA(dir.c_str(), nullptr);
#else
  mkdir(dir.c_str(), 0700);
#endif
  uint8_t key[32];
  fillRandom(key, sizeof(key));
#if defined(_WIN32)
  HANDLE h = CreateFileA(path.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW,
                         FILE_ATTRIBUTE_NORMAL, nullptr);
  if (h != INVALID_HANDLE_VALUE) {
    DWORD written = 0;
    WriteFile(h, key, sizeof(key), &written, nullptr);
    CloseHandle(h);
  }
#else
  // O_EXCL: if another process won the race, read its key instead.
  int fd = open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600);
  if (fd >= 0) {
    ssize_t n = write(fd, key, sizeof(key));
    (void)n;
    close(fd);
  }
#endif
  return readSecretFile(path, out);
}
} // namespace

IPCManager::IPCManager() {
    // Authentication secret: VGRE_IPC_SECRET if set, else the per-user secret
    // shared by all of this user's VGRE processes, else (no usable profile
    // directory) a per-process key — IPC then stays private to this process.
    const char* secret = vgre_get_config("VGRE_IPC_SECRET");
    if (secret) {
        auth_secret_ = secret;
    } else if (!loadOrCreateUserSecret(auth_secret_, generateRandomToken)) {
        uint8_t random_bytes[32];
        generateRandomToken(random_bytes, 32);
        auth_secret_.assign(reinterpret_cast<char*>(random_bytes), 32);
    }
    
    // Generate local authentication token
    generateAuthToken(local_auth_, 0);
}

IPCManager::~IPCManager() {
  // Normally a no-op: RuntimeEngine's atexit handler already calls
  // IPCManager::instance().shutdown() before static teardown begins, which
  // sets enabled_ = false. This is defense-in-depth for the rare path where
  // this destructor runs with enabled_ still true.
  //
  // Call shutdown() directly rather than via a spawned/timed-out thread: a
  // new OS thread here is unsafe (this can run during process-exit-time
  // static teardown, which Windows documents CreateThread as unsafe in —
  // the identical crash this caused was already fixed in Scheduler and
  // MemoryManager's teardown). shutdown() itself no longer blocks
  // indefinitely now that TCPClusterManager::shutdown() joins its threads
  // directly instead of via a timeout wrapper, so no timeout is needed here
  // either.
  if (!enabled_) return;
  shutdown();
}

bool IPCManager::initialize(bool isMaster) {
  std::unique_lock<std::recursive_mutex> lock(mutex_);
  auto logInitFailure = [isMaster](const std::string &msg) {
    if (isMaster) {
      VGRE_LOG_ERROR("IPCManager", msg);
    } else {
      VGRE_LOG_WARN("IPCManager", msg + " (IPC client mode is optional)");
    }
  };

  // Spin-wait if another thread is mid-upgrade (client→master teardown/reinit).
  // Releases the lock while waiting so the upgrading thread can re-acquire it.
  while (upgrading_.load(std::memory_order_acquire)) {
    lock.unlock();
    std::this_thread::yield();
    lock.lock();
  }

  // If we're already enabled as master, or enabled as client and only client is
  // requested, skip.
  if (enabled_ && (isMaster_ || !isMaster))
    return true;

  // If we are upgrading from client to master, we must shutdown first.
  if (enabled_ && isMaster && !isMaster_) {
    VGRE_LOG_DEBUG("IPCManager", "Upgrading from Client to Master mode");

    // Mark upgrade in progress so concurrent callers spin-wait rather than
    // entering initialize() with a partially-torn-down state_.
    upgrading_.store(true, std::memory_order_release);

    // Release the mutex before calling TCPCluster::shutdown().
    // TCPCluster::shutdown() joins worker threads that may call back into
    // IPCManager (e.g. updateTelemetry). Holding mutex_ while waiting for
    // those threads to exit would deadlock on this recursive_mutex.
    lock.unlock();
    if (ownsCluster_) TCPClusterManager::instance().shutdown();
    lock.lock();

    if (state_ && local_slot_ != -1) {
      state_->slots[local_slot_].active = false;
    }
#if defined(_WIN32)
    if (state_)
      UnmapViewOfFile(state_);
    if (shm_fd_)
      CloseHandle(shm_fd_);
    shm_fd_ = nullptr;
#else
    if (state_)
      munmap(state_, sizeof(GlobalState));
    if (shm_fd_ != -1)
      close(shm_fd_);
    shm_fd_ = -1;
#endif
    enabled_ = false;
    state_ = nullptr;
    // upgrading_ cleared after the new SHM is fully initialized below.
  }

  isMaster_ = isMaster;
  // Whatever happens below (including early failure returns), a client→master
  // upgrade is over when initialize() returns; never leave waiters spinning.
  struct UpgradeDone {
    std::atomic<bool> &flag;
    ~UpgradeDone() { flag.store(false, std::memory_order_release); }
  } upgradeDone{upgrading_};

#if defined(_WIN32)
  std::string shmName = "Local\\VGRE_GLOBAL_STATE";
  shm_fd_ = CreateFileMappingA(INVALID_HANDLE_VALUE, NULL, PAGE_READWRITE, 0,
                               sizeof(GlobalState), shmName.c_str());
  if (!shm_fd_) {
    logInitFailure("Failed to open shared memory: " + shmName);
    return false;
  }

  state_ = (GlobalState *)MapViewOfFile(shm_fd_, FILE_MAP_ALL_ACCESS, 0, 0,
                                        sizeof(GlobalState));
  auto cleanupPosix = [this]() {
    if (state_) { UnmapViewOfFile(state_); state_ = nullptr; }
    if (shm_fd_) { CloseHandle(shm_fd_); shm_fd_ = nullptr; }
  };
  if (!state_) {
    logInitFailure("Failed to map shared memory");
    cleanupPosix();
    return false;
  }
#else
  auto cleanupPosix = [this]() {
    if (state_ && state_ != MAP_FAILED) {
      munmap(state_, sizeof(GlobalState));
      state_ = nullptr;
    }
    if (shm_fd_ != -1) {
      close(shm_fd_);
      shm_fd_ = -1;
    }
  };

  const std::string fullShmName = posixShmName();

  // Restrict shared memory to owner-only: prevents unauthorized processes
  // from reading or corrupting VGRE global state.
  // On macOS, ensure the shared memory is created with proper permissions
  int shm_flags = O_CREAT | O_RDWR;
#if defined(__APPLE__)
  // macOS: Try to open existing first, then create if it doesn't exist
  shm_fd_ = shm_open(fullShmName.c_str(), O_RDWR, 0600);
  if (shm_fd_ == -1 && errno == ENOENT) {
      shm_fd_ = shm_open(fullShmName.c_str(), shm_flags, 0600);
  }
#else
  shm_fd_ = shm_open(fullShmName.c_str(), shm_flags, 0600);
#endif
  if (shm_fd_ == -1) {
    logInitFailure("Failed to open shared memory: " + fullShmName);
    return false;
  }

  struct stat st;
  if (fstat(shm_fd_, &st) != 0) {
    logInitFailure("Failed to stat shared memory");
    cleanupPosix();
    return false;
  }
  if (st.st_size < static_cast<off_t>(sizeof(GlobalState))) {
    if (ftruncate(shm_fd_, sizeof(GlobalState)) == -1) {
      logInitFailure("Failed to ftruncate shared memory");
      cleanupPosix();
      return false;
    }
  }

  state_ = (GlobalState *)mmap(NULL, sizeof(GlobalState),
                               PROT_READ | PROT_WRITE, MAP_SHARED, shm_fd_, 0);
  if (state_ == MAP_FAILED) {
    logInitFailure("Failed to mmap shared memory");
    state_ = nullptr;
    cleanupPosix();
    return false;
  }
#endif

  if (isMaster_) {
    // Master initializes the state
    memset(state_, 0, sizeof(GlobalState));
#if defined(_WIN32)
    state_->master_pid = static_cast<int32_t>(GetCurrentProcessId());
#else
    state_->master_pid = (int32_t)getpid();
#endif
    
    // Generate master authentication token
    generateAuthToken(state_->master_auth, state_->master_pid);
    state_->state_version = 1;
    updateStateHMAC();
    
    VGRE_LOG_INFO("IPCManager",
                  "VGRE Global Service Initialized (Master Mode with IPC hardening)");
  }

  // Register local process
#if defined(_WIN32)
  int32_t myPid = (int32_t)GetCurrentProcessId();
#else
  int32_t myPid = (int32_t)getpid();
#endif
  local_slot_ = -1;
  
  // Update local auth token with actual PID
  generateAuthToken(local_auth_, myPid);

  // Verify state integrity before accessing. A segment nobody has initialized
  // yet (no master, version 0) is simply set up here. A segment written under a
  // different key whose writer is gone (e.g. left by an older VGRE, or after the
  // secret changed) is stale and safely re-initialized. Only a segment owned by
  // a live master that we cannot authenticate is refused.
  if (!verifyStateIntegrity()) {
    const bool fresh = state_->state_version == 0 && state_->master_pid == 0;
    const bool stale = !fresh && !processIsAlive(state_->master_pid);
    if (fresh || stale) {
      if (stale)
        VGRE_LOG_INFO("IPCManager", "Re-initializing stale VGRE shared state "
                                    "(written under a different key by an exited process)");
      memset(state_, 0, sizeof(GlobalState));
      if (isMaster_) {
#if defined(_WIN32)
        state_->master_pid = static_cast<int32_t>(GetCurrentProcessId());
#else
        state_->master_pid = (int32_t)getpid();
#endif
        generateAuthToken(state_->master_auth, state_->master_pid);
      }
      updateStateHMAC();
    } else {
      VGRE_LOG_WARN("IPCManager",
                    "VGRE shared state belongs to a running process using a different "
                    "VGRE_IPC_SECRET; cross-process telemetry is disabled for this process");
      cleanupPosix();
      return false;
    }
  }
  
  // Reclaim stale slots left by dead processes.
  for (int i = 0; i < VGRE_MAX_PROCESSES; ++i) {
    int32_t pid = state_->slots[i].pid;
    if (pid != 0 && !processIsAlive(pid)) {
      state_->slots[i].active = false;
      state_->slots[i].pid = 0;
      memset(&state_->slots[i].telemetry, 0, sizeof(vgre_telemetry_t));
      memset(&state_->slots[i].auth, 0, sizeof(AuthToken));
    }
  }

  for (int i = 0; i < VGRE_MAX_PROCESSES; ++i) {
    // Atomic slot claim
    if (state_->slots[i].pid == myPid) {
      // Re-claiming our own slot
      state_->slots[i].active = true;
      local_slot_ = i;
      break;
    }

    // Attempt to claim an empty slot (pid == 0)
    int32_t expected = 0;
#if defined(_WIN32)
    if (_InterlockedCompareExchange((volatile long *)&state_->slots[i].pid,
                                    myPid, expected) == expected) {
      state_->slots[i].active = true;
      state_->slots[i].auth = local_auth_;
      state_->slots[i].last_heartbeat = std::chrono::duration_cast<std::chrono::milliseconds>(
          std::chrono::steady_clock::now().time_since_epoch()).count();
      local_slot_ = i;
      break;
    }
#else
    if (__atomic_compare_exchange_n(&state_->slots[i].pid, &expected, myPid,
                                    false, __ATOMIC_SEQ_CST,
                                    __ATOMIC_SEQ_CST)) {
      state_->slots[i].active = true;
      state_->slots[i].auth = local_auth_;
      state_->slots[i].last_heartbeat = std::chrono::duration_cast<std::chrono::milliseconds>(
          std::chrono::steady_clock::now().time_since_epoch()).count();
      local_slot_ = i;
      break;
    }
#endif
  }

  if (local_slot_ == -1) {
    VGRE_LOG_ERROR("IPCManager",
                   "No available slots in shared memory registry");
#if defined(_WIN32)
    if (state_) {
      UnmapViewOfFile(state_);
      state_ = nullptr;
    }
    if (shm_fd_) {
      CloseHandle(shm_fd_);
      shm_fd_ = nullptr;
    }
#else
    if (state_) {
      munmap(state_, sizeof(GlobalState));
      state_ = nullptr;
    }
    if (shm_fd_ != -1) {
      close(shm_fd_);
      shm_fd_ = -1;
    }
#endif
    return false;
  }

  int activeCount = 0;
  for (int i = 0; i < VGRE_MAX_PROCESSES; ++i) {
    if (state_->slots[i].active) {
      ++activeCount;
    }
  }
  state_->active_count = activeCount;
  
  // Update state HMAC after modifications
  if (isMaster_) {
      updateStateHMAC();
  }

  enabled_ = true;
  upgrading_.store(false, std::memory_order_release); // upgrade complete; clear the barrier
  VGRE_LOG_INFO("IPCManager",
                "Process registered in slot " + std::to_string(local_slot_));
  const bool startAsMaster = isMaster_;
  lock.unlock();

  // A cluster the application has started itself, with its own role, address and port, stays:
  // initializing it here again would shut it down and dial the default address.
  if (!ownsCluster_ && TCPClusterManager::instance().isEnabled()) return true;
  ownsCluster_ = true;
  auto clusterRes = TCPClusterManager::instance().initialize(startAsMaster);
  if (clusterRes != VGREResult::SUCCESS) {
    if (startAsMaster) {
      VGRE_LOG_ERROR("IPCManager", "TCP cluster initialization failed");
      shutdown();
      return false;
    }
    VGRE_LOG_DEBUG("IPCManager",
                   "TCP cluster client initialization failed (optional)");
  }
  return true;
}

void IPCManager::shutdown() {
  std::unique_lock<std::recursive_mutex> lock(mutex_);
  if (!enabled_)
    return;

  if (state_ && local_slot_ != -1) {
    state_->slots[local_slot_].active = false;
    state_->slots[local_slot_].pid = 0;
    if (state_->active_count > 0) {
      --state_->active_count;
    }
  }

  if (state_) {
#if defined(_WIN32)
    UnmapViewOfFile(state_);
#else
    munmap(state_, sizeof(GlobalState));
#endif
    state_ = nullptr;
  }

#if defined(_WIN32)
  if (shm_fd_) {
    CloseHandle(shm_fd_);
    shm_fd_ = nullptr;
  }
#else
  if (shm_fd_ != -1) {
    close(shm_fd_);
    shm_fd_ = -1;
  }

  if (isMaster_) {
    shm_unlink(posixShmName().c_str());
  }
#endif

  enabled_ = false;
  local_slot_ = -1;
  lock.unlock();

  if (ownsCluster_) TCPClusterManager::instance().shutdown();
  ownsCluster_ = false;
  VGRE_LOG_INFO("IPCManager", "IPC Shutdown complete");
}

void IPCManager::updateLocalTelemetry(const vgre_telemetry_t &telemetry) {
  bool shouldBroadcast = false;
  {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    if (!enabled_ || !state_ || local_slot_ == -1)
      return;
    
    // Verify authentication before updating
    if (!validateAuthToken(state_->slots[local_slot_].auth)) {
        VGRE_LOG_ERROR("IPCManager", "Authentication failed - telemetry update rejected");
        return;
    }
    
    state_->slots[local_slot_].telemetry = telemetry;
    state_->slots[local_slot_].last_heartbeat = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    shouldBroadcast = true;
    
    if (isMaster_) {
        updateStateHMAC();
    }
  }
  if (shouldBroadcast) {
    TCPClusterManager::instance().broadcastLocalTelemetry(telemetry);
  }
}

void IPCManager::getGlobalTelemetry(vgre_telemetry_t &outCombined) {
  {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    if (!enabled_ || !state_)
      return;
    
    // Verify state integrity
    if (!verifyStateIntegrity()) {
        VGRE_LOG_ERROR("IPCManager", "State integrity check failed during telemetry read");
        return;
    }

    // Use master metadata or first slot as base for non-additive fields
    // (We do NOT memset to 0 because outCombined might already contain 
    // local hardware stats from vgre_get_telemetry)
    
    // Sum performance metrics from ALL active processes
    double total_gflops = 0;
    double total_bw = 0;
    uint64_t total_used_mem = 0;
    int64_t total_kernels = 0;
    int64_t total_threads = 0;

    for (int i = 0; i < VGRE_MAX_PROCESSES; ++i) {
      if (state_->slots[i].active) {
        total_gflops += state_->slots[i].telemetry.gflops;
        total_bw += state_->slots[i].telemetry.memory_bandwidth_gbps;
        total_used_mem += state_->slots[i].telemetry.memory_used_bytes;
        total_kernels += state_->slots[i].telemetry.active_kernels;
        total_threads += state_->slots[i].telemetry.active_threads;
      }
    }

    outCombined.gflops = total_gflops;
    outCombined.memory_bandwidth_gbps = total_bw;
    outCombined.memory_used_bytes = total_used_mem;
    outCombined.active_kernels = total_kernels;
    outCombined.active_threads = total_threads;

    // Aggregate compute utilization
    if (outCombined.max_gflops > 0) {
      outCombined.compute_utilization = (outCombined.gflops / outCombined.max_gflops) * 100.0;
    }
  }

  // Merge remote node telemetry when this process acts as cluster master.
  TCPClusterManager::instance().aggregateRemoteTelemetry(outCombined);
}

void IPCManager::updateClusterNodes(const std::vector<vgre_cluster_node_t>& nodes) {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  if (!enabled_ || !state_) return;
  
  if (!verifyStateIntegrity()) {
      VGRE_LOG_ERROR("IPCManager", "State integrity check failed during cluster update");
      return;
  }
  
  uint32_t count = std::min(static_cast<uint32_t>(nodes.size()), static_cast<uint32_t>(VGRE_MAX_NODES));
  state_->cluster_node_count = count;
  for (uint32_t i = 0; i < count; ++i) {
    state_->cluster_nodes[i] = nodes[i];
  }
  
  if (isMaster_) {
      updateStateHMAC();
  }
}

void IPCManager::getClusterNodes(std::vector<vgre_cluster_node_t>& outNodes) {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  if (!enabled_ || !state_) return;
  
  if (!verifyStateIntegrity()) {
      VGRE_LOG_ERROR("IPCManager", "State integrity check failed during cluster read");
      return;
  }
  
  outNodes.clear();
  uint32_t count = state_->cluster_node_count;
  for (uint32_t i = 0; i < count; ++i) {
    outNodes.push_back(state_->cluster_nodes[i]);
  }
}

// Generate authentication token for a process
void IPCManager::generateAuthToken(AuthToken& token, int32_t pid) {
    generateRandomToken(token.token, VGRE_AUTH_TOKEN_SIZE);
    token.timestamp = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    token.pid = pid;
    
    // Generate HMAC for integrity
    generateHMAC(reinterpret_cast<uint8_t*>(&token), 
                 sizeof(AuthToken) - sizeof(token.hmac),
                 auth_secret_, token.hmac);
}

// Validate authentication token
bool IPCManager::validateAuthToken(const AuthToken& token) const {
    if (token.pid <= 0) return false;
  
    // Check if token is too old (5 minute expiry)
  auto now = std::chrono::duration_cast<std::chrono::milliseconds>(
      std::chrono::steady_clock::now().time_since_epoch()).count();
  if (now - token.timestamp > 300000) return false;
  
  // Verify HMAC
  uint8_t computed_hmac[32];
  generateHMAC(reinterpret_cast<const uint8_t*>(&token),
               sizeof(AuthToken) - sizeof(token.hmac),
               auth_secret_, computed_hmac);
  
  return crypto::secure_compare(computed_hmac, token.hmac, 32);
}

// Verify shared memory state integrity
bool IPCManager::verifyStateIntegrity() const {
    if (!state_) return false;
  
    // Compute HMAC of state (excluding the HMAC field itself)
  size_t hmac_offset = offsetof(GlobalState, state_hmac);
  uint8_t computed_hmac[32];
  generateHMAC(reinterpret_cast<uint8_t*>(state_), hmac_offset,
               auth_secret_, computed_hmac);
  
  return crypto::secure_compare(computed_hmac, state_->state_hmac, 32);
}

// Update state HMAC after modifications
void IPCManager::updateStateHMAC() {
    if (!state_) return;
  
  state_->state_version++;
  size_t hmac_offset = offsetof(GlobalState, state_hmac);
  generateHMAC(reinterpret_cast<uint8_t*>(state_), hmac_offset,
               auth_secret_, state_->state_hmac);
}

} // namespace advanced
} // namespace vgre
