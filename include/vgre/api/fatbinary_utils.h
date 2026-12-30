// NVIDIA's fat binary container, as nvcc and fatbinary write it.
// Used by the CUDART shim and the CUDA driver's module and link calls.
//
//   container  magic, version 1, header size 16, size of all entries
//   entry      64-byte header (longer with names and options) and payload, once per
//              architecture and kind
//
// The layout was read off the libraries NVIDIA ships; both compressions decode every PTX and
// cubin entry in them.
#pragma once

#include "vgre/common/decompress.h"
#include "vgre/common/logger.h"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace vgre {
namespace fatbin {

static constexpr uint32_t kMagic    = 0xba55ed50u;
static constexpr uint32_t kMagicOld = 0xba55ed01u;
static constexpr uint32_t kWrapper  = 0x466243b1u;  // __fatBinC_Wrapper_t
static constexpr uint16_t kKindPTX   = 1u;
static constexpr uint16_t kKindCubin = 2u;   // an ELF file of machine code (SASS)
static constexpr uint64_t kFlagLZ4  = 0x2000u;
static constexpr uint64_t kFlagZstd = 0x8000u;

// What fatBinaryCode returns for a container with machine code only that could not be decoded.
static const std::string kSassOnlyMarker = "__VGRE_SASS_ONLY__";

#pragma pack(push, 1)
struct ContainerHdr {
    uint32_t magic;
    uint16_t version;
    uint16_t headerSize;
    uint64_t fatSize;           // of the entries, without this header
};

struct EntryHdr {
    uint16_t kind;
    uint16_t version;
    uint32_t headerSize;
    uint64_t payloadSize;       // padded to 8 bytes
    uint32_t compressedSize;    // bytes of the payload in use, 0 if it is stored
    uint32_t optionsOffset;
    uint16_t codeMajor;         // PTX version, or cubin ABI
    uint16_t codeMinor;
    uint32_t arch;              // 75 for sm_75
    uint32_t nameOffset;
    uint32_t nameSize;
    uint64_t flags;
    uint64_t reserved;
    uint64_t uncompressedSize;
};
#pragma pack(pop)
static_assert(sizeof(ContainerHdr) == 16 && sizeof(EntryHdr) == 64, "file layout");

struct Entry {
    EntryHdr header;
    const uint8_t* payload;

    // The entry's contents; false if they are damaged or in an unknown compression.
    bool read(std::string& out) const {
        const size_t used = header.compressedSize ? header.compressedSize : header.payloadSize;
        if (used > header.payloadSize) return false;
        if (header.flags & (kFlagLZ4 | kFlagZstd)) {
            if (header.uncompressedSize > (uint64_t{1} << 32)) return false;
            const size_t size = static_cast<size_t>(header.uncompressedSize);
            return header.flags & kFlagZstd ? common::zstdDecode(payload, used, size, out)
                                            : common::lz4Decode(payload, used, size, out);
        }
        out.assign(reinterpret_cast<const char*>(payload), used);
        return true;
    }
};

// Bytes of the container at `data`, 0 if there is none.
inline size_t containerSize(const void* data) {
    ContainerHdr h;
    std::memcpy(&h, data, sizeof(uint32_t));
    if (h.magic != kMagic && h.magic != kMagicOld) return 0;
    std::memcpy(&h, data, sizeof(h));
    if (h.headerSize < sizeof(h) || h.fatSize > (uint64_t{1} << 40)) return 0;
    return h.headerSize + static_cast<size_t>(h.fatSize);
}

inline std::vector<Entry> entries(const void* data, size_t available) {
    std::vector<Entry> found;
    if (available < sizeof(ContainerHdr)) return found;
    const auto* bytes = static_cast<const uint8_t*>(data);
    const size_t end = std::min(containerSize(data), available);
    if (!end) return found;
    ContainerHdr container;
    std::memcpy(&container, data, sizeof(container));
    for (size_t at = container.headerSize; at < end && end - at >= sizeof(EntryHdr);) {
        Entry e;
        std::memcpy(&e.header, bytes + at, sizeof(e.header));
        if (e.header.headerSize < sizeof(EntryHdr) || e.header.headerSize > end - at) break;
        at += e.header.headerSize;
        if (e.header.payloadSize > end - at) break;
        e.payload = bytes + at;
        at += static_cast<size_t>(e.header.payloadSize);
        found.push_back(e);
    }
    return found;
}

// The container's code as PTX: the PTX entry for the newest architecture, else the first cubin
// `decodeCubin(bytes, size)` can turn into PTX (it returns "" if it cannot). kSassOnlyMarker if
// there are only cubins it cannot decode, "" if there is no code at all.
template <typename DecodeCubin>
std::string fatBinaryCode(const void* data, size_t available, DecodeCubin&& decodeCubin) {
    std::vector<Entry> all = entries(data, available);
    std::stable_sort(all.begin(), all.end(), [](const Entry& a, const Entry& b) {
        return a.header.arch > b.header.arch;
    });
    std::string code;
    for (const Entry& e : all) {
        if (e.header.kind != kKindPTX || !e.read(code)) continue;
        code.resize(std::min(code.size(), std::strlen(code.c_str())));   // zero padding
        if (!code.empty()) return code;
    }
    bool cubins = false;
    for (const Entry& e : all) {
        if (e.header.kind != kKindCubin) continue;
        cubins = true;
        if (!e.read(code)) continue;
        std::string ptx = decodeCubin(reinterpret_cast<const uint8_t*>(code.data()), code.size());
        if (!ptx.empty()) return ptx;
    }
    if (cubins)
        VGRE_LOG_WARN("Fatbin", "The fat binary holds machine code only, and it could not be "
                                "decoded; build with -gencode arch=compute_XX,code=compute_XX to embed PTX");
    return cubins ? kSassOnlyMarker : "";
}

// The container a __fatBinC_Wrapper_t points at, null if there is none.
inline const void* wrappedContainer(const void* wrapper) {
    uint64_t address;
    std::memcpy(&address, static_cast<const uint8_t*>(wrapper) + 8, sizeof(address));
    const void* inner = reinterpret_cast<const void*>(static_cast<uintptr_t>(address));
    return inner && containerSize(inner) ? inner : nullptr;
}

} // namespace fatbin
} // namespace vgre
