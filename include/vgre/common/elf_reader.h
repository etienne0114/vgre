#pragma once
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>
#include <string>

namespace vgre {
namespace common {

class ELFReader {
public:
  struct Header {
    uint8_t  magic[4]; // 0x7f, 'E', 'L', 'F'
    uint8_t  cls;
    uint8_t  data_encoding;
    uint8_t  version;
    uint8_t  osabi;
    uint8_t  abiversion;
    uint8_t  pad[7];
    uint16_t type;
    uint16_t machine;
    uint32_t version2;
    uint64_t entry;
    uint64_t phoff;
    uint64_t shoff;
    uint32_t flags;
    uint16_t ehsize;
    uint16_t phentsize;
    uint16_t phnum;
    uint16_t shentsize;
    uint16_t shnum;
    uint16_t shstrndx;
  };

  struct SectionHeader {
    uint32_t name;
    uint32_t type;
    uint64_t flags;
    uint64_t addr;
    uint64_t offset;
    uint64_t size;
    uint32_t link;
    uint32_t info;
    uint64_t addralign;
    uint64_t entsize;
  };

  struct Symbol {
    uint32_t name;
    uint8_t  info;
    uint8_t  other;
    uint16_t shndx;
    uint64_t value;
    uint64_t size;
  };

  // `size` bounds every read, so a damaged file gives nothing instead of a crash.
  ELFReader(const void* data, size_t size) : data_(reinterpret_cast<const uint8_t*>(data)), size_(size) {}

  bool isValid() const {
    return size_ >= sizeof(Header) && std::memcmp(data_, "\x7f" "ELF", 4) == 0;
  }

  uint16_t machine() const { return isValid() ? header().machine : 0; }

  // The end of the last section or header table, whichever is further; 0 if that is not
  // known because the section table lies outside the image.
  size_t getTotalSize() const {
    if (!isValid()) return 0;
    const Header h = header();
    size_t end = sizeof(Header);
    if (h.shnum) {
      const size_t bytes = size_t{h.shnum} * h.shentsize;
      if (h.shentsize < sizeof(SectionHeader) || !inside(h.shoff, bytes)) return 0;
      end = std::max(end, static_cast<size_t>(h.shoff) + bytes);
    }
    if (h.phnum) {                                       // a cubin ends with these
      const size_t bytes = size_t{h.phnum} * h.phentsize;
      if (!inside(h.phoff, bytes)) return 0;
      end = std::max(end, static_cast<size_t>(h.phoff) + bytes);
    }
    for (size_t i = 0; i < h.shnum; ++i) {
      SectionHeader sh;
      if (!section(i, sh)) return 0;
      if (sh.type == kNoBits) continue;
      if (!inside(sh.offset, sh.size)) return 0;
      end = std::max(end, static_cast<size_t>(sh.offset + sh.size));
    }
    return end;
  }

  const char* getSectionData(const char* targetName, size_t& outSize) const {
    SectionHeader sh;
    if (!isValid() || !find(targetName, sh) || sh.type == kNoBits || !inside(sh.offset, sh.size)) return nullptr;
    outSize = static_cast<size_t>(sh.size);
    return reinterpret_cast<const char*>(data_ + sh.offset);
  }

  struct SymbolInfo {
    std::string name;
    uint64_t value;
    uint64_t size;
  };

  // The global functions and objects.
  std::vector<SymbolInfo> getGlobalSymbols() const {
    std::vector<SymbolInfo> results;
    if (!isValid()) return results;
    SectionHeader table{}, strings{};
    bool have = false;
    for (size_t i = 0; i < header().shnum; ++i) {
      SectionHeader sh;
      if (section(i, sh) && sh.type == 2 /* SHT_SYMTAB */) { table = sh; have = true; }
    }
    if (!have || !find(".strtab", strings) || !inside(table.offset, table.size)) return results;
    for (uint64_t at = 0; table.size - at >= sizeof(Symbol); at += sizeof(Symbol)) {
      Symbol s;
      std::memcpy(&s, data_ + table.offset + at, sizeof(s));
      const uint8_t bind = s.info >> 4, type = s.info & 0xf;
      if (bind == 1 && (type == 1 || type == 2) && s.name != 0)   // STB_GLOBAL; STT_OBJECT, STT_FUNC
        results.push_back({string(strings, s.name), s.value, s.size});
    }
    return results;
  }

private:
  static constexpr uint32_t kNoBits = 8;                 // SHT_NOBITS: no bytes in the file

  bool inside(uint64_t offset, uint64_t bytes) const { return offset <= size_ && bytes <= size_ - offset; }

  Header header() const {
    Header h;
    std::memcpy(&h, data_, sizeof(h));
    return h;
  }

  bool section(size_t i, SectionHeader& out) const {
    const Header h = header();
    if (i >= h.shnum || h.shentsize < sizeof(SectionHeader) || !inside(h.shoff, (i + 1) * size_t{h.shentsize})) return false;
    std::memcpy(&out, data_ + h.shoff + i * h.shentsize, sizeof(out));
    return true;
  }

  std::string string(const SectionHeader& table, uint32_t at) const {
    if (!inside(table.offset, table.size) || at >= table.size) return "";
    const char* s = reinterpret_cast<const char*>(data_ + table.offset + at);
    const void* end = std::memchr(s, 0, static_cast<size_t>(table.size - at));
    return end ? std::string(s, static_cast<const char*>(end)) : std::string();
  }

  bool find(const char* name, SectionHeader& out) const {
    SectionHeader names{};
    if (!section(header().shstrndx, names)) return false;
    for (size_t i = 0; i < header().shnum; ++i)
      if (section(i, out) && string(names, out.name) == name) return true;
    return false;
  }

  const uint8_t* data_;
  size_t size_;
};

} // namespace common
} // namespace vgre
