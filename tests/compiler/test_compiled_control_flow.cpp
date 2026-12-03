// break / continue / do-while / switch on the compiled tier, differentially
// against the PTX interpreter (the reference tier): nested loops, continue
// inside a switch inside a loop, fall-through, default in the middle, return
// from inside loops and switches, control flow inside inlined __device__
// helpers, and a cooperative (__shared__ + __syncthreads) kernel with loops.
#undef NDEBUG
#include "vgre/compiler/backend/backend_registry.h"
#include "vgre/compiler/backend/execution_backend.h"
#include "vgre/compiler/frontend/codegen.h"
#include "vgre/compiler/frontend/compiled_kernel.h"

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace fe = vgre::compiler::frontend;
namespace be = vgre::compiler::backend;

static int g_fail = 0;
#define CHECK(c, m) do { if (!(c)) { std::printf("FAIL: %s (line %d)\n", std::string(m).c_str(), __LINE__); ++g_fail; } } while (0)

// Kernel signature: (int* out, const int* in, int n); one block row of 64 threads.
static void diff(const char* name, const std::string& src, const std::vector<int>& in) {
    const int n = (int)in.size();
    std::vector<int> oc(n, -12345), oi(n, -12345);
    const int* ip = in.data();
    int nn = n;
    std::string err;
    auto ck = fe::CompiledKernel::compileSource(src, name, err);
    CHECK(ck != nullptr, std::string(name) + ": compiled tier accepts the kernel: " + err);
    if (ck) {
        int* op = oc.data();
        void* args[] = {&op, &ip, &nn};
        CHECK(ck->launch({(uint32_t)((n + 63) / 64), 1, 1}, {64, 1, 1}, args, 3), name);
    }
    auto cg = fe::compileToPtx(src, name);
    CHECK(cg.ok, std::string(name) + ": codegen: " + cg.error);
    auto interp = be::makeBackend("interpreter");
    auto ik = (cg.ok && interp) ? interp->preparePtx(cg.ptx, name) : nullptr;
    CHECK(ik != nullptr, std::string(name) + ": interpreter prepares the kernel");
    if (ik) {
        int* op = oi.data();
        void* args[] = {&op, &ip, &nn};
        be::LaunchConfig lc;
        lc.gridDim[0] = (uint32_t)((n + 63) / 64);
        lc.blockDim[0] = 64;
        CHECK(interp->launch(*ik, lc, args, 3), name);
    }
    int mism = 0;
    for (int i = 0; i < n; ++i)
        if (oc[i] != oi[i]) {
            if (mism < 3) std::printf("  %s[%d]: in=%d compiled=%d interp=%d\n", name, i, in[i], oc[i], oi[i]);
            ++mism;
        }
    std::printf("%-10s %d mismatches\n", name, mism);
    CHECK(mism == 0, std::string(name) + ": compiled == interpreter");
}

int main() {
    std::vector<int> in;
    uint32_t r = 7;
    for (int i = 0; i < 1000; ++i) { r = r * 1664525u + 1013904223u; in.push_back((int)(r >> 20) - 2048); }

    diff("brk", R"(
extern "C" __global__ void brk(int* out, const int* in, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
  int acc = 0;
  for (int k = 0; k < 50; ++k) {
    if (k % 3 == 0) continue;
    for (int j = 0; ; ++j) { if (j > k) break; if ((j ^ in[i]) & 1) continue; acc += j; }
    if (acc > (in[i] & 255)) break;
    acc += k;
  }
  int w = in[i] & 15;
  while (1) { w = w * 3 + 1; if (w > 200) break; if (w & 1) continue; w /= 2; }
  out[i] = acc * 1000 + w;
})", in);

    diff("dowhile", R"(
extern "C" __global__ void dowhile(int* out, const int* in, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
  int x = in[i], steps = 0;
  do { steps++; if (x < 0) { x = -x; continue; } x = (x & 1) ? 3 * x + 1 : x / 2; if (steps > 60) break; } while (x != 1);
  int once = 0;
  do { once++; } while (0);
  out[i] = steps * 10 + once;
})", in);

    diff("sw", R"(
extern "C" __global__ void sw(int* out, const int* in, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
  int r = 0;
  switch (in[i] & 7) { case 0: r = 10; break; case 1: case 2: r = 20; case 3: r += 5; break;
                       default: r = -1; case 6: r *= 2; break; case 7: out[i] = -7; return; }
  for (int k = 0; k < 6; ++k) {
    switch ((k + in[i]) % 4) { case 1: continue; case -1: case -2: r -= 3; break; case 2: r += 100; break; default: r += 1; }
    r += 1000;
  }
  switch (in[i] > 0) { case 1: r = -r; }
  switch (0) { default: r += 2; }
  out[i] = r;
})", in);

    diff("helper", R"(
__device__ int collatz(int x) { int s = 0; while (x > 1) { if (s > 100) break; x = (x & 1) ? 3 * x + 1 : x >> 1; ++s; } return s; }
__device__ int classify(int v) { switch (v & 3) { case 0: return 1; case 1: break; default: for (;;) { if (v > 0) return 2; v += 7; } } return 3; }
extern "C" __global__ void helper(int* out, const int* in, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
  int t = 0;
  for (int k = 0; k < 4; ++k) { if (k == 2) continue; t += collatz((in[i] & 1023) + k) + classify(in[i] + k) * 1000; }
  out[i] = t;
})", in);

    diff("coop", R"(
extern "C" __global__ void coop(int* out, const int* in, int n) {
  __shared__ int s[64];
  int t = threadIdx.x, i = blockIdx.x * 64 + t;
  s[t] = i < n ? in[i] : 0;
  __syncthreads();
  for (int st = 32; st > 0; st >>= 1) {
    if (t < st) s[t] += s[t + st];
    __syncthreads();
    if (st == 4) break;
  }
  int v = 0, k = 0;
  do { switch (k & 1) { case 0: v += s[k]; break; default: v -= s[k]; } } while (++k < 4);
  if (i < n) out[i] = v;
})", in);

    // Misplaced break / continue are compile errors, not silent no-ops.
    std::string err;
    CHECK(!fe::CompiledKernel::compileSource(
              "extern \"C\" __global__ void k(int* o) { o[0] = 1; break; }", "k", err), "break outside a loop is rejected");
    CHECK(!fe::CompiledKernel::compileSource(
              "extern \"C\" __global__ void k(int* o) { switch (o[0]) { case 1: continue; } }", "k", err),
          "continue outside a loop is rejected");

    if (g_fail == 0) std::printf("PASS: compiled-tier control flow == interpreter\n");
    return g_fail == 0 ? 0 : 1;
}
