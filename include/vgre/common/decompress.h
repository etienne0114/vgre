// Decoders for the two compression formats NVIDIA's tools use inside fat binaries.
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>

namespace vgre {
namespace common {

// Both decode `size` bytes at `data` to exactly `outSize` bytes. False for malformed input or any
// other output size; nothing outside the two buffers is touched whatever the input holds.

// One LZ4 block (no frame header).
bool lz4Decode(const uint8_t *data, size_t size, size_t outSize, std::string &out);

// Zstandard frames (RFC 8878), without dictionaries. Content checksums are skipped.
bool zstdDecode(const uint8_t *data, size_t size, size_t outSize, std::string &out);

} // namespace common
} // namespace vgre
