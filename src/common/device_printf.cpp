// CUDA device-side printf for the CPU execution tiers. See device_printf.h.

#include "vgre/common/device_printf.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <mutex>

namespace vgre {
namespace common {

PrintfArg PrintfArg::f64(double v) {
    PrintfArg a;
    a.kind = Double;
    a.bytes = 8;
    std::memcpy(&a.bits, &v, sizeof(v));
    return a;
}

namespace {

int64_t asSigned(const PrintfArg& a) {
    if (a.bytes == 4) {
        return a.kind == PrintfArg::Unsigned ? (int64_t)(uint32_t)a.bits
                                             : (int64_t)(int32_t)(uint32_t)a.bits;
    }
    return (int64_t)a.bits;
}

uint64_t asUnsigned(const PrintfArg& a) {
    if (a.bytes == 4) {
        return a.kind == PrintfArg::Signed ? (uint64_t)(int64_t)(int32_t)(uint32_t)a.bits
                                           : (uint64_t)(uint32_t)a.bits;
    }
    return a.bits;
}

double asDouble(const PrintfArg& a) {
    if (a.kind == PrintfArg::Double) {
        double d;
        std::memcpy(&d, &a.bits, sizeof(d));
        return d;
    }
    if (a.kind == PrintfArg::Signed) return (double)asSigned(a);
    return (double)asUnsigned(a);
}

template <typename T>
void appendFormatted(std::string& out, const std::string& spec, T value) {
    char buf[256];
    int n = std::snprintf(buf, sizeof(buf), spec.c_str(), value);
    if (n < 0) return;
    if ((size_t)n < sizeof(buf)) { out.append(buf, (size_t)n); return; }
    std::string big((size_t)n + 1, '\0');
    std::snprintf(&big[0], big.size(), spec.c_str(), value);
    out.append(big.data(), (size_t)n);
}

}  // namespace

int formatDevicePrintf(const std::string& fmt, const PrintfArg* args, size_t nargs,
                       std::string& out) {
    size_t next = 0;
    auto take = [&](PrintfArg& a) -> bool {
        if (next >= nargs) return false;
        a = args[next++];
        return true;
    };

    for (size_t i = 0; i < fmt.size(); ++i) {
        const char ch = fmt[i];
        if (ch != '%') { out.push_back(ch); continue; }
        if (i + 1 < fmt.size() && fmt[i + 1] == '%') { out.push_back('%'); ++i; continue; }

        // %[flags][width][.precision][length]conversion
        size_t j = i + 1;
        std::string flags, width, precision;
        while (j < fmt.size() && std::strchr("-+ #0", fmt[j])) flags.push_back(fmt[j++]);
        if (j < fmt.size() && fmt[j] == '*') {
            PrintfArg w;
            if (!take(w)) return -1;
            width = std::to_string((int)asSigned(w));
            ++j;
        } else {
            while (j < fmt.size() && fmt[j] >= '0' && fmt[j] <= '9') width.push_back(fmt[j++]);
        }
        bool hasPrecision = false;
        if (j < fmt.size() && fmt[j] == '.') {
            hasPrecision = true;
            ++j;
            if (j < fmt.size() && fmt[j] == '*') {
                PrintfArg p;
                if (!take(p)) return -1;
                const int pv = (int)asSigned(p);
                if (pv >= 0) precision = std::to_string(pv); else hasPrecision = false;
                ++j;
            } else {
                while (j < fmt.size() && fmt[j] >= '0' && fmt[j] <= '9') precision.push_back(fmt[j++]);
            }
        }
        // Length modifier: 0 none, 1 hh, 2 h, 3 long/64-bit.
        int len = 0;
        if (j + 1 < fmt.size() && fmt[j] == 'h' && fmt[j + 1] == 'h') { len = 1; j += 2; }
        else if (j + 1 < fmt.size() && fmt[j] == 'l' && fmt[j + 1] == 'l') { len = 3; j += 2; }
        else if (j < fmt.size() && fmt[j] == 'h') { len = 2; ++j; }
        else if (j < fmt.size() && std::strchr("ljztqL", fmt[j])) { len = 3; ++j; }
        if (j >= fmt.size()) {               // dangling '%…' at the end: emit verbatim
            out.append(fmt, i, std::string::npos);
            break;
        }
        const char conv = fmt[j];
        std::string spec = "%" + flags + width;
        if (hasPrecision) spec += "." + precision;

        PrintfArg a;
        switch (conv) {
            case 'd': case 'i': {
                if (!take(a)) return -1;
                int64_t v = asSigned(a);
                if (len == 1) v = (signed char)v;
                else if (len == 2) v = (short)v;
                else if (len == 0) v = (int32_t)v;
                appendFormatted(out, spec + "lld", (long long)v);
                break;
            }
            case 'u': case 'o': case 'x': case 'X': {
                if (!take(a)) return -1;
                uint64_t v = asUnsigned(a);
                if (len == 1) v = (unsigned char)v;
                else if (len == 2) v = (unsigned short)v;
                else if (len == 0) v = (uint32_t)v;
                appendFormatted(out, spec + "ll" + conv, (unsigned long long)v);
                break;
            }
            case 'c': {
                if (!take(a)) return -1;
                appendFormatted(out, spec + "c", (int)(unsigned char)asSigned(a));
                break;
            }
            case 'f': case 'F': case 'e': case 'E': case 'g': case 'G': case 'a': case 'A': {
                if (!take(a)) return -1;
                appendFormatted(out, spec + conv, asDouble(a));
                break;
            }
            case 's': {
                if (!take(a)) return -1;
                const char* str = reinterpret_cast<const char*>(static_cast<uintptr_t>(a.bits));
                appendFormatted(out, spec + "s", str ? str : "(null)");
                break;
            }
            case 'p': {
                if (!take(a)) return -1;
                char hex[32];
                std::snprintf(hex, sizeof(hex), "0x%llx", (unsigned long long)a.bits);
                const std::string left = flags.find('-') != std::string::npos ? "-" : "";
                appendFormatted(out, "%" + left + width + "s", static_cast<const char*>(hex));
                break;
            }
            default:
                // Not a conversion CUDA supports (e.g. %n): print it verbatim.
                out.append(fmt, i, j - i + 1);
                break;
        }
        i = j;
    }
    return (int)next;
}

namespace {
struct Sink {
    std::mutex mu;
    std::function<void(const std::string&)> fn;
};
Sink& sink() {
    static Sink* s = new Sink();   // leaked: usable during static teardown
    return *s;
}
}  // namespace

void setDevicePrintfSink(std::function<void(const std::string&)> fn) {
    Sink& s = sink();
    std::lock_guard<std::mutex> lock(s.mu);
    s.fn = std::move(fn);
}

int devicePrintf(const std::string& fmt, const PrintfArg* args, size_t nargs) {
    std::string text;
    const int consumed = formatDevicePrintf(fmt, args, nargs, text);
    Sink& s = sink();
    std::lock_guard<std::mutex> lock(s.mu);
    if (s.fn) {
        s.fn(text);
    } else {
        std::fwrite(text.data(), 1, text.size(), stdout);
        std::fflush(stdout);
    }
    return consumed;
}

int devicePrintfPacked(const char* fmtC, const uint8_t* args) {
    const std::string fmt(fmtC ? fmtC : "");
    std::vector<PrintfArg> av;
    size_t off = 0;
    auto take = [&](size_t bytes) -> uint64_t {
        off = (off + bytes - 1) / bytes * bytes;          // natural alignment
        uint64_t v = 0;
        if (args) std::memcpy(&v, args + off, bytes);
        off += bytes;
        return v;
    };
    // Walk the conversions to learn each argument's packed width and kind.
    for (size_t i = 0; i < fmt.size(); ++i) {
        if (fmt[i] != '%') continue;
        if (i + 1 < fmt.size() && fmt[i + 1] == '%') { ++i; continue; }
        size_t j = i + 1;
        while (j < fmt.size() && std::strchr("-+ #0", fmt[j])) ++j;
        if (j < fmt.size() && fmt[j] == '*') { av.push_back(PrintfArg::i32((int32_t)take(4))); ++j; }
        else while (j < fmt.size() && fmt[j] >= '0' && fmt[j] <= '9') ++j;
        if (j < fmt.size() && fmt[j] == '.') {
            ++j;
            if (j < fmt.size() && fmt[j] == '*') { av.push_back(PrintfArg::i32((int32_t)take(4))); ++j; }
            else while (j < fmt.size() && fmt[j] >= '0' && fmt[j] <= '9') ++j;
        }
        bool wide = false;
        if (j + 1 < fmt.size() && fmt[j] == 'h' && fmt[j + 1] == 'h') j += 2;
        else if (j + 1 < fmt.size() && fmt[j] == 'l' && fmt[j + 1] == 'l') { wide = true; j += 2; }
        else if (j < fmt.size() && fmt[j] == 'h') ++j;
        else if (j < fmt.size() && std::strchr("ljztqL", fmt[j])) { wide = fmt[j] != 'L'; ++j; }
        if (j >= fmt.size()) break;
        const char conv = fmt[j];
        if (std::strchr("di", conv)) av.push_back(wide ? PrintfArg::i64((int64_t)take(8)) : PrintfArg::i32((int32_t)take(4)));
        else if (std::strchr("uoxXc", conv)) av.push_back(wide ? PrintfArg::u64(take(8)) : PrintfArg::u32((uint32_t)take(4)));
        else if (std::strchr("fFeEgGaA", conv)) { const uint64_t b = take(8); double d; std::memcpy(&d, &b, 8); av.push_back(PrintfArg::f64(d)); }
        else if (conv == 's' || conv == 'p') av.push_back(PrintfArg::ptr(take(8)));
        i = j;
    }
    return devicePrintf(fmt, av.data(), av.size());
}

std::string encodePtxString(const std::string& bytes) {
    static const char* kHex = "0123456789abcdef";
    std::string out = "x";
    out.reserve(1 + bytes.size() * 2);
    for (unsigned char c : bytes) { out.push_back(kHex[c >> 4]); out.push_back(kHex[c & 15]); }
    return out;
}

bool decodePtxString(const std::string& operand, std::string& bytes) {
    if (operand.empty() || operand[0] != 'x' || (operand.size() - 1) % 2 != 0) return false;
    auto nib = [](char h) -> int {
        if (h >= '0' && h <= '9') return h - '0';
        if (h >= 'a' && h <= 'f') return h - 'a' + 10;
        if (h >= 'A' && h <= 'F') return h - 'A' + 10;
        return -1;
    };
    bytes.clear();
    bytes.reserve((operand.size() - 1) / 2);
    for (size_t i = 1; i + 1 < operand.size(); i += 2) {
        const int hi = nib(operand[i]), lo = nib(operand[i + 1]);
        if (hi < 0 || lo < 0) return false;
        bytes.push_back((char)((hi << 4) | lo));
    }
    return true;
}

void emitDevicePrintfRecords(const std::vector<DevicePrintfCall>& calls, const uint32_t* w, size_t used) {
    size_t i = 0;
    while (i < used) {
        const uint32_t tag = w[i++];
        if (tag == 0 || tag > calls.size()) break;   // a record the full buffer never received
        const DevicePrintfCall& pc = calls[tag - 1];
        std::vector<PrintfArg> args;
        size_t lit = 0;
        for (uint8_t k : pc.kinds) {
            const size_t need = k == 7 ? 0 : (k == 2 || k == 3 || k == 6) ? 2 : 1;
            if (i + need > used) return;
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
        devicePrintf(pc.fmt, args.data(), args.size());
    }
}

size_t devicePrintfBufferBytes(const char* envVar) {
    size_t bytes = 1u << 20;
    if (const char* e = std::getenv(envVar); e && *e) {
        const unsigned long long v = std::strtoull(e, nullptr, 10);
        if (v >= 64) bytes = (size_t)v;
    }
    return bytes / 4 * 4;
}

}  // namespace common
}  // namespace vgre
