#include "vgre/common/decompress.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace vgre {
namespace common {
namespace {

struct Malformed : std::runtime_error {
  Malformed() : std::runtime_error("malformed compressed data") {}
};
void require(bool ok) {
  if (!ok) throw Malformed();
}

struct Output {
  uint8_t *p;
  size_t size, n = 0;
  void literals(const uint8_t *from, size_t count) {
    require(count <= size - n);
    if (count) std::memcpy(p + n, from, count);
    n += count;
  }
  void fill(uint8_t v, size_t count) {
    require(count <= size - n);
    if (count) std::memset(p + n, v, count);
    n += count;
  }
  void match(size_t offset, size_t count) {
    require(offset != 0 && offset <= n && count <= size - n);
    if (offset >= count) {
      std::memcpy(p + n, p + n - offset, count);
    } else {   // overlapping: the copy reads what it has just written
      for (size_t i = 0; i < count; ++i) p[n + i] = p[n + i - offset];
    }
    n += count;
  }
};

struct Input {
  const uint8_t *p, *end;
  size_t left() const { return static_cast<size_t>(end - p); }
  uint8_t byte() {
    require(p < end);
    return *p++;
  }
  uint64_t little(int bytes) {
    require(left() >= static_cast<size_t>(bytes));
    uint64_t v = 0;
    for (int i = 0; i < bytes; ++i) v |= static_cast<uint64_t>(*p++) << (8 * i);
    return v;
  }
  Input take(size_t count) {
    require(count <= left());
    Input part{p, p + count};
    p += count;
    return part;
  }
};

int highestBit(uint64_t v) {
  int b = -1;
  while (v) {
    v >>= 1;
    ++b;
  }
  return b;
}

// ── Zstandard ──────────────────────────────────────────────────────────────

// Entropy-coded streams are read from their last bit to their first; the last byte's highest set
// bit marks the end. Reading past the start gives zeros and is noticed through `pos`.
struct BackwardBits {
  const uint8_t *data;
  size_t size;
  int64_t pos;   // bits not read yet

  explicit BackwardBits(Input in) : data(in.p), size(in.left()) {
    require(size > 0 && data[size - 1] != 0);
    pos = static_cast<int64_t>(size) * 8 - 8 + highestBit(data[size - 1]);
  }
  uint64_t at(int64_t from, int count) const {   // count <= 56
    if (count == 0) return 0;
    uint64_t v = 0;
    if (from >= 0 && static_cast<size_t>(from >> 3) + 8 <= size) {
      for (int i = 7; i >= 0; --i) v = v << 8 | data[(from >> 3) + i];
      v >>= from & 7;
    } else {
      for (int i = 0; i < count; ++i) {
        const int64_t b = from + i;
        if (b >= 0 && static_cast<size_t>(b >> 3) < size)
          v |= static_cast<uint64_t>(data[b >> 3] >> (b & 7) & 1) << i;
      }
    }
    return v & ((uint64_t{1} << count) - 1);
  }
  uint64_t read(int count) {
    pos -= count;
    return at(pos, count);
  }
};

struct FseTable {
  struct Cell {
    uint8_t symbol, bits;
    uint16_t base;
  };
  int log = 0;
  std::vector<Cell> cells;

  bool empty() const { return cells.empty(); }

  void single(uint8_t symbol) {
    log = 0;
    cells.assign(1, Cell{symbol, 0, 0});
  }

  void build(const int16_t *counts, int symbols, int accuracy) {
    log = accuracy;
    const int size = 1 << accuracy, mask = size - 1;
    cells.assign(static_cast<size_t>(size), Cell{});
    std::array<uint16_t, 256> next{};
    int high = size;
    for (int s = 0; s < symbols; ++s) {
      if (counts[s] == -1) {   // "less than one": one cell at the end
        require(high > 0);
        cells[static_cast<size_t>(--high)].symbol = static_cast<uint8_t>(s);
        next[static_cast<size_t>(s)] = 1;
      } else {
        next[static_cast<size_t>(s)] = static_cast<uint16_t>(counts[s]);
      }
    }
    const int step = (size >> 1) + (size >> 3) + 3;
    int at = 0;
    for (int s = 0; s < symbols; ++s) {
      for (int i = 0; i < counts[s]; ++i) {
        cells[static_cast<size_t>(at)].symbol = static_cast<uint8_t>(s);
        do at = (at + step) & mask;
        while (at >= high && high > 0);
      }
    }
    require(at == 0);
    for (Cell &c : cells) {
      const int n = next[c.symbol]++;
      require(n > 0);
      c.bits = static_cast<uint8_t>(accuracy - highestBit(static_cast<uint64_t>(n)));
      c.base = static_cast<uint16_t>((n << c.bits) - size);
    }
  }

  // The normalized counts that precede an FSE-coded stream; leaves `in` after them.
  void read(Input &in, int maxLog, int maxSymbols) {
    size_t bit = 0;
    const Input start = in;
    auto bits = [&](int count) {
      uint64_t v = 0;
      for (int i = 0; i < count; ++i, ++bit) {
        require((bit >> 3) < start.left());
        v |= static_cast<uint64_t>(start.p[bit >> 3] >> (bit & 7) & 1) << i;
      }
      return static_cast<int>(v);
    };
    const int accuracy = bits(4) + 5;
    require(accuracy <= maxLog);
    std::array<int16_t, 256> counts{};
    int remaining = 1 << accuracy, symbols = 0;
    while (remaining > 0) {
      require(symbols < maxSymbols);
      const int width = highestBit(static_cast<uint64_t>(remaining) + 1) + 1;
      const int low = (1 << (width - 1)) - 1, threshold = (1 << width) - 1 - (remaining + 1);
      // Small values take one bit less, so the last bit is read only if it is part of the value.
      int v = bits(width - 1);
      if (v >= threshold) {
        v |= bits(1) << (width - 1);
        if (v > low) v -= threshold;
      }
      const int count = v - 1;
      remaining -= count < 0 ? 1 : count;
      require(remaining >= 0);
      counts[static_cast<size_t>(symbols++)] = static_cast<int16_t>(count);
      if (count == 0) {
        int repeat;
        do {
          repeat = bits(2);
          require(symbols + repeat <= maxSymbols);
          symbols += repeat;
        } while (repeat == 3);
      }
    }
    build(counts.data(), symbols, accuracy);
    in.take((bit + 7) / 8);
  }
};

struct FseState {
  const FseTable &table;
  uint32_t state;
  FseState(const FseTable &t, BackwardBits &bits)
      : table(t), state(static_cast<uint32_t>(bits.read(t.log))) {}
  uint8_t symbol() const { return table.cells[state].symbol; }
  void advance(BackwardBits &bits) {
    const FseTable::Cell c = table.cells[state];
    state = c.base + static_cast<uint32_t>(bits.read(c.bits));
  }
};

struct HuffmanTable {
  struct Cell {
    uint8_t symbol, bits;
  };
  int log = 0;
  std::vector<Cell> cells;

  void read(Input &in) {
    std::array<uint8_t, 256> weight{};
    int symbols = 0;
    const int header = in.byte();
    if (header >= 128) {
      symbols = header - 127;
      Input packed = in.take(static_cast<size_t>(symbols + 1) / 2);
      for (int i = 0; i < symbols; ++i)
        weight[static_cast<size_t>(i)] = i % 2 ? packed.p[i / 2] & 15 : packed.p[i / 2] >> 4;
    } else {
      Input coded = in.take(static_cast<size_t>(header));
      FseTable table;
      table.read(coded, 6, 13);
      BackwardBits bits(coded);
      FseState a(table, bits), b(table, bits);
      auto put = [&](const FseState &s) {
        require(symbols < 255);
        weight[static_cast<size_t>(symbols++)] = s.symbol();
      };
      for (;;) {   // two interleaved states, until the bits run out
        put(a);
        a.advance(bits);
        if (bits.pos < 0) {
          put(b);
          break;
        }
        put(b);
        b.advance(bits);
        if (bits.pos < 0) {
          put(a);
          break;
        }
      }
    }
    // The last symbol's weight is not stored: it completes the sum to a power of two.
    uint32_t sum = 0;
    for (int i = 0; i < symbols; ++i) {
      require(weight[static_cast<size_t>(i)] <= 11);
      if (weight[static_cast<size_t>(i)]) sum += 1u << (weight[static_cast<size_t>(i)] - 1);
    }
    require(sum > 0);
    log = highestBit(sum) + 1;
    require(log <= 11);
    const uint32_t rest = (1u << log) - sum;
    require((rest & (rest - 1)) == 0);
    weight[static_cast<size_t>(symbols++)] = static_cast<uint8_t>(highestBit(rest) + 1);
    cells.clear();
    cells.reserve(size_t{1} << log);
    for (int w = 1; w <= log; ++w)
      for (int s = 0; s < symbols; ++s)
        if (weight[static_cast<size_t>(s)] == w)
          cells.insert(cells.end(), size_t{1} << (w - 1),
                       Cell{static_cast<uint8_t>(s), static_cast<uint8_t>(log + 1 - w)});
    require(cells.size() == size_t{1} << log);
  }

  void decode(Input in, uint8_t *out, size_t count) const {
    BackwardBits bits(in);
    for (size_t i = 0; i < count; ++i) {
      const Cell c = cells[bits.at(bits.pos - log, log)];
      out[i] = c.symbol;
      bits.pos -= c.bits;
    }
    require(bits.pos == 0);
  }
};

constexpr int16_t kLiteralCounts[36] = {4, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 2, 2,
                                        2, 2, 2, 2, 2, 2, 2, 3, 2, 1, 1, 1, 1, 1, -1, -1, -1, -1};
constexpr int16_t kMatchCounts[53] = {1, 4, 3, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1,
                                      1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
                                      1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1};
constexpr int16_t kOffsetCounts[29] = {1, 1, 1, 1, 1, 1, 2, 2, 2, 1, 1, 1, 1, 1, 1,
                                       1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1};

struct LengthCode {
  uint32_t base;
  uint8_t bits;
};
LengthCode literalCode(int c) {
  static constexpr LengthCode k[20] = {
      {16, 1},  {18, 1},  {20, 1},   {22, 1},   {24, 2},   {28, 2},    {32, 3},
      {40, 3},  {48, 4},  {64, 6},   {128, 7},  {256, 8},  {512, 9},   {1024, 10},
      {2048, 11}, {4096, 12}, {8192, 13}, {16384, 14}, {32768, 15}, {65536, 16}};
  return c < 16 ? LengthCode{static_cast<uint32_t>(c), 0} : k[c - 16];
}
LengthCode matchCode(int c) {
  static constexpr LengthCode k[21] = {
      {35, 1},   {37, 1},   {39, 1},   {41, 1},   {43, 2},    {47, 2},    {51, 3},
      {59, 3},   {67, 4},   {83, 4},   {99, 5},   {131, 7},   {259, 8},   {515, 9},
      {1027, 10}, {2051, 11}, {4099, 12}, {8195, 13}, {16387, 14}, {32771, 15}, {65539, 16}};
  return c < 32 ? LengthCode{static_cast<uint32_t>(c) + 3, 0} : k[c - 32];
}

constexpr size_t kMaxBlock = 128 * 1024;

struct ZstdFrame {
  Output &out;
  HuffmanTable huffman;
  FseTable literalLengths, offsets, matchLengths;
  std::array<size_t, 3> recent{1, 4, 8};
  std::vector<uint8_t> literals;

  explicit ZstdFrame(Output &o) : out(o) {}

  void readLiterals(Input &in) {
    const int first = in.byte(), type = first & 3, format = first >> 2 & 3;
    if (type < 2) {   // stored, or one byte repeated
      size_t count = static_cast<size_t>(first) >> 3;
      if (format == 1) count = static_cast<size_t>(first) >> 4 | static_cast<size_t>(in.byte()) << 4;
      if (format == 3) count = static_cast<size_t>(first) >> 4 | static_cast<size_t>(in.little(2)) << 4;
      require(count <= kMaxBlock);
      if (type == 1) {
        literals.assign(count, in.byte());
      } else {
        const Input stored = in.take(count);
        literals.assign(stored.p, stored.end);
      }
      return;
    }
    const int extra = format < 2 ? 2 : format + 1, width = format < 2 ? 10 : format == 2 ? 14 : 18;
    const uint64_t header = static_cast<uint64_t>(first) | in.little(extra) << 8;
    const size_t mask = (size_t{1} << width) - 1;
    const size_t count = static_cast<size_t>(header >> 4) & mask;
    const size_t coded = static_cast<size_t>(header >> (4 + width)) & mask;
    require(count <= kMaxBlock);
    Input part = in.take(coded);
    if (type == 2) huffman.read(part);
    require(!huffman.cells.empty());
    literals.resize(count);
    if (format == 0) {
      huffman.decode(part, literals.data(), count);
      return;
    }
    size_t sizes[3];
    for (size_t &s : sizes) s = static_cast<size_t>(part.little(2));
    const size_t each = (count + 3) / 4;
    require(each * 3 <= count);
    for (size_t i = 0; i < 3; ++i) huffman.decode(part.take(sizes[i]), literals.data() + i * each, each);
    huffman.decode(part, literals.data() + 3 * each, count - 3 * each);
  }

  static void readTable(FseTable &t, int mode, Input &in, const int16_t *counts, int symbols, int log,
                        int maxLog) {
    switch (mode) {
    case 0: t.build(counts, symbols, log); break;
    case 1: {
      const uint8_t s = in.byte();
      require(s < (counts == kOffsetCounts ? 32 : symbols));
      t.single(s);
      break;
    }
    case 2: t.read(in, maxLog, counts == kOffsetCounts ? 32 : symbols); break;
    default: require(!t.empty());
    }
  }

  void block(Input in) {
    readLiterals(in);
    size_t count = in.byte();
    if (count == 255) count = static_cast<size_t>(in.little(2)) + 0x7F00;
    else if (count >= 128) count = (count - 128) << 8 | in.byte();
    size_t used = 0;
    if (count) {
      const int modes = in.byte();
      require((modes & 3) == 0);
      readTable(literalLengths, modes >> 6, in, kLiteralCounts, 36, 6, 9);
      readTable(offsets, modes >> 4 & 3, in, kOffsetCounts, 29, 5, 8);
      readTable(matchLengths, modes >> 2 & 3, in, kMatchCounts, 53, 6, 9);
      BackwardBits bits(in);
      FseState ll(literalLengths, bits), of(offsets, bits), ml(matchLengths, bits);
      for (size_t i = 0; i < count; ++i) {
        const int offsetBits = of.symbol();
        const size_t code = (size_t{1} << offsetBits) + static_cast<size_t>(bits.read(offsetBits));
        const LengthCode m = matchCode(ml.symbol()), l = literalCode(ll.symbol());
        const size_t match = m.base + static_cast<size_t>(bits.read(m.bits));
        const size_t literal = l.base + static_cast<size_t>(bits.read(l.bits));
        size_t offset;
        if (code > 3) {
          offset = code - 3;
          recent = {offset, recent[0], recent[1]};
        } else {   // one of the last three; without literals the latest is not a candidate
          const size_t which = code - 1 + (literal == 0);
          offset = which < 3 ? recent[which] : recent[0] - 1;
          if (which > 1) recent[2] = recent[1];
          if (which > 0) recent[1] = recent[0];
          recent[0] = offset;
        }
        if (i + 1 < count) {
          ll.advance(bits);
          ml.advance(bits);
          of.advance(bits);
        }
        require(bits.pos >= 0 && literal <= literals.size() - used);
        out.literals(literals.data() + used, literal);
        used += literal;
        out.match(offset, match);
      }
      require(bits.pos == 0);
    } else {
      require(in.left() == 0);
    }
    out.literals(literals.data() + used, literals.size() - used);
  }

  void run(Input &in) {
    const int descriptor = in.byte();
    require((descriptor & 8) == 0);
    const bool oneSegment = descriptor & 32;
    if (!oneSegment) in.byte();   // window size: the whole output is kept
    static constexpr int kDictionary[4] = {0, 1, 2, 4}, kContent[4] = {0, 2, 4, 8};
    require(in.little(kDictionary[descriptor & 3]) == 0);
    in.little(descriptor >> 6 ? kContent[descriptor >> 6] : oneSegment);
    for (bool last = false; !last;) {
      const uint32_t header = static_cast<uint32_t>(in.little(3));
      last = header & 1;
      const size_t size = header >> 3;
      switch (header >> 1 & 3) {
      case 0: {
        const Input stored = in.take(size);
        out.literals(stored.p, size);
        break;
      }
      case 1: out.fill(in.byte(), size); break;
      case 2: block(in.take(size)); break;
      default: throw Malformed();
      }
    }
    if (descriptor & 4) in.take(4);
  }
};

template <typename F> bool decode(size_t outSize, std::string &out, F &&run) {
  try {
    out.assign(outSize, '\0');
    Output o{reinterpret_cast<uint8_t *>(out.data()), outSize};
    run(o);
    if (o.n == outSize) return true;
  } catch (const Malformed &) {
  }
  out.clear();
  return false;
}

} // namespace

bool lz4Decode(const uint8_t *data, size_t size, size_t outSize, std::string &out) {
  return decode(outSize, out, [&](Output &o) {
    Input in{data, data + size};
    auto length = [&](size_t v) {
      if (v == 15) {
        uint8_t b;
        do v += b = in.byte();
        while (b == 255);
      }
      return v;
    };
    for (;;) {
      const uint8_t token = in.byte();
      const size_t literals = length(token >> 4);
      o.literals(in.take(literals).p, literals);
      if (in.left() == 0) break;   // the last sequence has no match
      const size_t offset = static_cast<size_t>(in.little(2));
      o.match(offset, length(token & 15) + 4);
    }
  });
}

bool zstdDecode(const uint8_t *data, size_t size, size_t outSize, std::string &out) {
  return decode(outSize, out, [&](Output &o) {
    Input in{data, data + size};
    while (in.left() >= 4) {
      const uint32_t magic = static_cast<uint32_t>(in.little(4));
      if ((magic & 0xFFFFFFF0u) == 0x184D2A50u) {   // skippable frame
        in.take(static_cast<size_t>(in.little(4)));
        continue;
      }
      if (magic == 0 && o.n == o.size) break;   // padding after the last frame
      require(magic == 0xFD2FB528u);
      ZstdFrame(o).run(in);
    }
  });
}

} // namespace common
} // namespace vgre
