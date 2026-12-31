#include "vgre/core/shm_manager.h"
#include "vgre/common/logger.h"

#include <cstring>
#include <cerrno>

#include "vgre/common/os_backend.h"

namespace vgre {
namespace core {

ShmManager::ShmManager() {}

ShmManager::~ShmManager() {
    close();
}

VGREResult ShmManager::open(const std::string& name, size_t size, bool create) {
    close();

#if defined(_WIN32)
    // Windows implementation using CreateFileMapping/MapViewOfFile
    
    // Ensure name is valid for Windows (no leading slash)
    std::string mappingName = name;
    if (!mappingName.empty() && mappingName[0] == '/') {
        mappingName = mappingName.substr(1);
    }
    if (mappingName.empty()) {
        VGRE_LOG_ERROR("ShmManager", "Invalid shared memory name (empty)");
        return VGREResult::ERR_INVALID_VALUE;
    }
    
    // Prefix with "Local\\" for local session scope
    std::string fullName = "Local\\vgre_shm_" + mappingName;
    
    DWORD dwCreationDisposition = create ? CREATE_ALWAYS : OPEN_EXISTING;
    DWORD flProtect = PAGE_READWRITE;
    DWORD dwDesiredAccess = FILE_MAP_ALL_ACCESS;
    
    // Create or open file mapping
    HANDLE hMapFile = CreateFileMappingA(
        INVALID_HANDLE_VALUE,    // Use paging file
        NULL,                    // Default security
        flProtect,               // Read/write access
        static_cast<DWORD>(static_cast<uint64_t>(size) >> 32), // High-order DWORD of size
        static_cast<DWORD>(size), // Low-order DWORD of size
        fullName.c_str()         // Name of mapping object
    );
    
    if (hMapFile == NULL) {
        DWORD err = GetLastError();
        if (!create && err == ERROR_FILE_NOT_FOUND) {
            VGRE_LOG_ERROR("ShmManager", "Shared memory segment not found: " + fullName);
            return VGREResult::ERR_NOT_FOUND;
        }
        VGRE_LOG_ERROR("ShmManager", "CreateFileMapping failed for " + fullName + 
                       " (error: " + std::to_string(err) + ")");
        return VGREResult::ERR_IO;
    }
    
    // Check if we opened an existing mapping when we wanted to create
    if (create && GetLastError() == ERROR_ALREADY_EXISTS) {
        VGRE_LOG_WARN("ShmManager", "Shared memory segment already exists: " + fullName);
    }
    
    // Map view of file
    void* pBuf = MapViewOfFile(
        hMapFile,           // Handle to map object
        dwDesiredAccess,    // Read/write permission
        0,                  // High-order DWORD of offset
        0,                  // Low-order DWORD of offset
        size                // Number of bytes to map
    );
    
    if (pBuf == NULL) {
        DWORD err = GetLastError();
        VGRE_LOG_ERROR("ShmManager", "MapViewOfFile failed (error: " + std::to_string(err) + ")");
        CloseHandle(hMapFile);
        return VGREResult::ERR_IO;
    }
    
    // Store HANDLE safely: cast through uintptr_t to avoid sign-extension on
    // platforms where intptr_t is signed 64-bit but HANDLE is an opaque void*.
    // Using uintptr_t→intptr_t is implementation-defined but portable on all
    // MSVC/GCC/Clang targets where sizeof(HANDLE)==sizeof(intptr_t).
    fd_ = static_cast<intptr_t>(reinterpret_cast<uintptr_t>(hMapFile));
    basePtr_ = pBuf;
    name_ = fullName;
    size_ = size;
    
    VGRE_LOG_DEBUG("ShmManager", "Opened Windows shared memory segment " + fullName + 
                   " (" + std::to_string(size) + " bytes)");
    return VGREResult::SUCCESS;
    
#else
    // Linux/macOS implementation using POSIX shared memory
    const int flags = create ? O_RDWR | O_CREAT | O_EXCL : O_RDWR;

    // Ensure name starts with /
    std::string shmName = name;
    if (shmName.empty() || shmName[0] != '/') {
        shmName = "/" + shmName;
    }

    fd_ = shm_open(shmName.c_str(), flags, 0600);
    if (fd_ == -1 && create && errno == EEXIST) {   // left by a process that ended without closing it
        shm_unlink(shmName.c_str());
        fd_ = shm_open(shmName.c_str(), flags, 0600);
    }
    if (fd_ == -1) {
        VGRE_LOG_ERROR("ShmManager", "shm_open failed for " + shmName + ": " + std::strerror(errno));
        return VGREResult::ERR_IO;
    }

    if (create) {
        int failed = ftruncate(fd_, size) == -1 ? errno : 0;
#if defined(__linux__)
        // Take the memory now: a full /dev/shm is an error here, and a SIGBUS at the first write.
        if (!failed && (failed = posix_fallocate(fd_, 0, static_cast<off_t>(size))) == EOPNOTSUPP) failed = 0;
#endif
        if (failed) {
            VGRE_LOG_ERROR("ShmManager", "Cannot size " + shmName + ": " + std::strerror(failed));
            ::close(fd_);
            fd_ = -1;
            shm_unlink(shmName.c_str());
            return VGREResult::ERR_IO;
        }
    } else {   // pages beyond its end would be a SIGBUS when they are touched
        struct stat st{};
        if (fstat(fd_, &st) != 0 || static_cast<uint64_t>(st.st_size) < size) {
            VGRE_LOG_ERROR("ShmManager", shmName + " is smaller than " + std::to_string(size) + " bytes");
            ::close(fd_);
            fd_ = -1;
            return VGREResult::ERR_IO;
        }
    }

    basePtr_ = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, 0);
    if (basePtr_ == MAP_FAILED) {
        VGRE_LOG_ERROR("ShmManager", "mmap failed: " + std::string(std::strerror(errno)));
        ::close(fd_);
        fd_ = -1;
        basePtr_ = nullptr;
        if (create) shm_unlink(shmName.c_str());
        return VGREResult::ERR_IO;
    }

    name_ = shmName;
    creatorPid_ = create ? vgre::os::getpid() : 0;
    size_ = size;
    VGRE_LOG_DEBUG("ShmManager", "Opened segment " + shmName + " (" + std::to_string(size) + " bytes)");
    return VGREResult::SUCCESS;
#endif
}

VGREResult ShmManager::mapOver(void* addr) const {
#if defined(_WIN32)
    (void)addr;
    return VGREResult::ERR_NOT_SUPPORTED;
#else
    if (!basePtr_ || !addr) return VGREResult::ERR_INVALID_VALUE;
    return mmap(addr, size_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, static_cast<int>(fd_), 0) == addr
               ? VGREResult::SUCCESS
               : VGREResult::ERR_IO;
#endif
}

void ShmManager::close() {
#if defined(_WIN32)
    if (basePtr_) {
        UnmapViewOfFile(basePtr_);
        basePtr_ = nullptr;
    }
    {
        // Recover the HANDLE through the same uintptr_t round-trip used in open().
        HANDLE hMapFile = reinterpret_cast<HANDLE>(static_cast<uintptr_t>(fd_));
        if (hMapFile != nullptr && hMapFile != INVALID_HANDLE_VALUE) {
            CloseHandle(hMapFile);
        }
        fd_ = -1;
    }
    name_.clear();
    size_ = 0;
#else
    if (basePtr_) {
        munmap(basePtr_, size_);
        basePtr_ = nullptr;
    }
    if (fd_ != -1) {
        ::close(fd_);
        fd_ = -1;
    }
    if (creatorPid_ != 0 && creatorPid_ == vgre::os::getpid()) unlink(name_);
    creatorPid_ = 0;
    name_.clear();
    size_ = 0;
#endif
}

void ShmManager::unlink(const std::string& name) {
#if defined(_WIN32)
    // On Windows, shared memory is automatically cleaned up when all handles are closed
    // No explicit unlink needed, but we log for consistency
    VGRE_LOG_DEBUG("ShmManager", "Windows shared memory cleanup (automatic): " + name);
    (void)name;
#else
    std::string shmName = name;
    if (shmName.empty() || shmName[0] != '/') {
        shmName = "/" + shmName;
    }
    shm_unlink(shmName.c_str());
#endif
}

} // namespace core
} // namespace vgre
