/**
 * @file device_printf.h
 * @brief CUDA device-side printf for the CPU execution tiers.
 *
 * Kernels call `printf(fmt, args...)` exactly as on a GPU. Each execution tier
 * evaluates the arguments with their C types and hands them here; formatting
 * follows the C/CUDA rules (`%d %i %u %x %X %o %c %s %p %f %F %e %E %g %G %a %A %%`,
 * flags, width, precision, `*` width/precision, and the `hh h l ll j z t L`
 * length modifiers). Each call is written to stdout as one unit, so lines from
 * concurrently running threads never interleave mid-call (CUDA's guarantee too).
 *
 * Arguments arrive already promoted the way C variadics promote them: integers
 * narrower than int become int, float becomes double.
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace vgre {
namespace common {

struct PrintfArg {
    enum Kind : uint8_t { Signed, Unsigned, Double, Pointer };
    Kind kind = Signed;
    uint8_t bytes = 4;     // 4 or 8 for integers; 8 for Double/Pointer
    uint64_t bits = 0;     // the raw value (sign/zero-extended integers, IEEE double bits)

    static PrintfArg i32(int32_t v)  { PrintfArg a; a.kind = Signed;   a.bytes = 4; a.bits = (uint64_t)(int64_t)v; return a; }
    static PrintfArg i64(int64_t v)  { PrintfArg a; a.kind = Signed;   a.bytes = 8; a.bits = (uint64_t)v; return a; }
    static PrintfArg u32(uint32_t v) { PrintfArg a; a.kind = Unsigned; a.bytes = 4; a.bits = v; return a; }
    static PrintfArg u64(uint64_t v) { PrintfArg a; a.kind = Unsigned; a.bytes = 8; a.bits = v; return a; }
    static PrintfArg f64(double v);
    static PrintfArg ptr(uint64_t v) { PrintfArg a; a.kind = Pointer;  a.bytes = 8; a.bits = v; return a; }
};

/// Format `fmt` with `args` into `out`. Returns the number of arguments the
/// format consumed, or -1 if it needed more arguments than were supplied
/// (the partially formatted text is still produced up to that point).
int formatDevicePrintf(const std::string& fmt, const PrintfArg* args, size_t nargs,
                       std::string& out);

/// Format and write to the output sink (stdout by default) as a single unit.
/// Returns the value CUDA's device printf returns: the number of arguments
/// parsed, or -1 on a format error.
int devicePrintf(const std::string& fmt, const PrintfArg* args, size_t nargs);

/// CUDA's `vprintf(fmt, args)` device ABI (what nvcc emits for printf): `args`
/// points to the arguments packed in order, each aligned to its own size —
/// 4-byte int/unsigned/char, 8-byte long/long long/double/pointer (%f etc. take
/// doubles, as C variadics promote float). Formats and writes like devicePrintf.
int devicePrintfPacked(const char* fmt, const uint8_t* args);

/// Redirect device printf output (e.g. to capture it in a host application, a
/// notebook, or a test). Pass an empty function to restore stdout. The sink is
/// called with one complete printf call's text at a time, serialized.
void setDevicePrintfSink(std::function<void(const std::string&)> sink);

/// One printf call of a GPU kernel (the Vulkan and Metal tiers): the kernel appends a record
/// per call to a buffer of 32-bit words — the call's index + 1 (0: never written), then
/// its arguments' words — and the host formats the records after the launch.
struct DevicePrintfCall {
    std::string fmt;
    // per argument: 0 int, 1 unsigned, 2 long long, 3 unsigned long long (two words, low
    // first), 4 float (its bits, widened to double here), 6 double (two words), 7 a string
    // literal (index into `literals`, no words)
    std::vector<uint8_t> kinds;
    std::vector<std::string> literals;
};

/// Format and write the records in `words[0 .. used)` in order. Stops at a record that was
/// never written (the buffer filled while it was reserved) or that runs past `used`.
void emitDevicePrintfRecords(const std::vector<DevicePrintfCall>& calls, const uint32_t* words, size_t used);

/// A GPU tier's printf buffer size in bytes: the environment variable `envVar` if set
/// (at least 64), else 1 MiB (CUDA's default cudaLimitPrintfFifoSize), a multiple of 4.
size_t devicePrintfBufferBytes(const char* envVar);

/// Strings embedded in generated PTX (`vgreprintf` format / `%s` literals) are
/// carried as `x<hex bytes>` operands so the PTX stays self-contained and
/// position-independent. These encode/decode that spelling.
std::string encodePtxString(const std::string& bytes);
bool decodePtxString(const std::string& operand, std::string& bytes);

}  // namespace common
}  // namespace vgre
