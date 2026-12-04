// The PTX interpreter's host-memory probe (used by global loads/stores and by
// debugger memory packets, which carry arbitrary addresses) must accept mapped
// memory, refuse stores to read-only pages, and refuse unmapped, kernel-space
// and address-space-wrapping ranges — instead of faulting — on every platform.
#undef NDEBUG
#include "vgre/debug/ptx_interpreter.h"

#include <cstdint>
#include <cstdio>
#include <vector>

using vgre::debug::PtxInterpreter;

static int g_fail = 0;
#define CHECK(c, m) do { if (!(c)) { std::printf("FAIL: %s (line %d)\n", m, __LINE__); ++g_fail; } } while (0)

static const int kReadOnly = 42;

int main() {
    std::vector<int> heap(4096, 7);
    int v = 0;
    CHECK(PtxInterpreter::readGlobal((uint64_t)(uintptr_t)heap.data(), &v, 4) && v == 7, "heap readable");
    v = 9;
    CHECK(PtxInterpreter::writeGlobal((uint64_t)(uintptr_t)&heap[100], &v, 4) && heap[100] == 9, "heap writable");
    CHECK(PtxInterpreter::readGlobal((uint64_t)(uintptr_t)heap.data(), heap.data() + 2048, 8000),
          "a multi-page range is readable");
    CHECK(PtxInterpreter::readGlobal((uint64_t)(uintptr_t)&kReadOnly, &v, 4) && v == 42, "constant data readable");
    CHECK(!PtxInterpreter::writeGlobal((uint64_t)(uintptr_t)&kReadOnly, &v, 4), "constant data refuses stores");
    CHECK(!PtxInterpreter::readGlobal(0, &v, 4), "null refused");
    CHECK(!PtxInterpreter::readGlobal(0x10, &v, 4), "page zero refused");
    CHECK(!PtxInterpreter::readGlobal(0xfffffff000002010ull, &v, 4), "kernel-space address refused");
    CHECK(!PtxInterpreter::readGlobal(0xfffffffffffffffcull, &v, 8), "a range wrapping the address space refused");
    CHECK(!PtxInterpreter::writeGlobal(0xfffffff000002010ull, &v, 4), "kernel-space store refused");
    if (g_fail == 0) std::printf("PASS: host-memory probe\n");
    return g_fail == 0 ? 0 : 1;
}
