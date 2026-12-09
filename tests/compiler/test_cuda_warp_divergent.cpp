// Lane-divergent warp intrinsics on every CPU tier. CUDA lets the lanes of a warp
// split across branches and loops and call *_sync intrinsics with a member mask of
// exactly the lanes that make the call; lanes parked on different branches must
// rendezvous separately. The interpreter, the compiled fiber tier and the SSA tier
// (native and evaluator) release parked lanes grouped by their member mask, so
// results never mix values from another branch. Each tier is checked against a
// lockstep host model of the same kernel, over block shapes that give full warps,
// a partial warp and a 2-D block, with the last warp's tail lanes exiting early.
//
// Tests build in Release (-DNDEBUG); asserts must stay real.
#undef NDEBUG

#include "vgre/compiler/backend/backend_registry.h"
#include "vgre/compiler/backend/execution_backend.h"
#include "vgre/compiler/frontend/codegen.h"
#include "vgre/compiler/frontend/compiled_kernel.h"
#include "vgre/compiler/frontend/ssa_ir.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace vgre::compiler::frontend;
namespace be = vgre::compiler::backend;

static int g_fail = 0;

static const char* kSrc = R"(
extern "C" __global__ void warpdiv(int* o, const int* a, int n) {
  __shared__ int tile[256];
  int t = threadIdx.x + blockDim.x * threadIdx.y;
  int nt = blockDim.x * blockDim.y;
  int i = blockIdx.x * nt + t;
  int lane = t & 31;
  int v = i < n ? a[i] : -1;
  tile[t] = v;
  __syncthreads();
  int* r = o + 12 * (blockIdx.x * nt + t);
  if (lane < 16) r[0] = __shfl_sync(0x0000ffffu, v, (lane * 3) & 15);
  else r[0] = (int)__match_any_sync(0xffff0000u, v & 3);
  if (lane % 3 == 0) r[1] = __reduce_add_sync(0x49249249u, v);
  if (lane < 24) {
    if (lane & 1) r[2] = (int)__ballot_sync(0x00aaaaaau, v > 400);
    else r[2] = __shfl_xor_sync(0x00555555u, v, 2);
  }
  int acc = v;
  unsigned m = 0xffffffffu;
  for (int k = 0; k < 4; ++k) {
    m = __ballot_sync(m, k <= (lane & 3));
    if (k > (lane & 3)) break;
    unsigned mc = __ballot_sync(m, !((lane & 4) && k == 1));
    if ((lane & 4) && k == 1) continue;
    acc += __shfl_xor_sync(mc, acc, 8) * (k + 1);   // lane^8 keeps lane&7: same set
    if (lane & 16) {
      acc ^= (int)__ballot_sync(mc & 0xffff0000u, acc & 1);
      if (k == 2) continue;
      if (k == 3) break;
    }
    acc += 1;
  }
  r[3] = acc;
  int j = 0, w = v;
  unsigned wm = __ballot_sync(0xffffffffu, w > 100);
  while (w > 100 && j < 6) {
    w = __reduce_min_sync(wm, w) + (w >> 1);
    ++j;
    wm = __ballot_sync(wm, w > 100 && j < 6);
  }
  r[4] = w; r[5] = j;
  int d = 0;
  unsigned dm = 0xffffffffu;
  do {
    d += __any_sync(dm, (v >> d) & 1) ? 1 : 2;
    dm = __ballot_sync(dm, d < (lane & 7));
  } while (d < (lane & 7));
  r[6] = d;
  if (__all_sync(0xffffffffu, v >= 0)) r[7] = 1; else r[7] = 2;
  __syncthreads();
  r[8] = tile[(t + 5) % nt];
  if (i >= n) return;
  // the mask may name exited lanes (only the lanes still running must take part)
  r[9] = __shfl_sync(0xffffffffu, v, (lane + 1) % 3);
  r[10] = (int)__ballot_sync(0xffffffffu, v & 1);
  r[11] = __reduce_max_sync(0xffffffffu, v);
})";

// Each warp loops a different number of times over shuffles before the block barrier
// (a barrier must still hold back the warps that get there first), then the warp splits
// and each half synchronizes and shuffles with __syncwarp/__shfl under its own mask.
static const char* kSkew = R"(
extern "C" __global__ void skew(int* o, const int* a) {
  __shared__ int s[256];
  int t = threadIdx.x + blockDim.x * threadIdx.y;
  int nt = blockDim.x * blockDim.y;
  int i = blockIdx.x * nt + t;
  int lane = t & 31;
  int x = a[i];
  for (int k = 0; k <= (t >> 5); ++k) x += __shfl_xor_sync(0xffffffffu, x, 1);
  s[t] = x;
  __syncthreads();
  o[2 * i] = s[(t + 37) % nt];
  __syncthreads();
  int y;
  if (lane < 8) {
    s[t] = x * 3;
    __syncwarp(0x000000ffu);
    y = s[(t & ~31) + 7 - lane] + __shfl_sync(0x000000ffu, x, 7 - lane);
  } else {
    __syncwarp(0xffffff00u);
    y = __shfl_xor_sync(0xffffff00u, x, 8);
  }
  o[2 * i + 1] = y;
})";

static std::vector<int> skewReference(const std::vector<int>& a, int blocks, int nt) {
    std::vector<int> o((size_t)2 * blocks * nt, 0);
    for (int b = 0; b < blocks; ++b) {
        std::vector<int> x(nt);
        for (int t = 0; t < nt; ++t) x[t] = a[b * nt + t];
        for (int w0 = 0; w0 < nt; w0 += 32) {
            const int L = std::min(32, nt - w0);
            for (int k = 0; k <= w0 / 32; ++k) {
                std::vector<int> old(x.begin() + w0, x.begin() + w0 + L);
                for (int l = 0; l < L; ++l) x[w0 + l] += (l ^ 1) < L ? old[l ^ 1] : old[l];
            }
        }
        for (int t = 0; t < nt; ++t) o[2 * (b * nt + t)] = x[(t + 37) % nt];
        for (int w0 = 0; w0 < nt; w0 += 32) {
            const int L = std::min(32, nt - w0);
            for (int l = 0; l < L; ++l) {
                int y;
                if (l < 8) {
                    const int s = 7 - l;
                    y = s < L ? x[w0 + s] * 3 + x[w0 + s] : x[w0 + l] * 3 + x[w0 + l];
                } else {
                    const int s = l ^ 8;
                    y = (s >= 8 && s < L) ? x[w0 + s] : x[w0 + l];
                }
                o[2 * (b * nt + w0 + l) + 1] = y;
            }
        }
    }
    return o;
}

// Lockstep model: each statement acts on the set of lanes that reach it; a shuffle
// whose source lane is outside the calling set returns the caller's own value.
static std::vector<int> reference(const std::vector<int>& a, int blocks, int nt, int n) {
    std::vector<int> o((size_t)12 * blocks * nt, 0);
    auto bit = [](int l) { return 1u << l; };
    for (int b = 0; b < blocks; ++b) {
        std::vector<int> val(nt);
        for (int t = 0; t < nt; ++t) val[t] = b * nt + t < n ? a[b * nt + t] : -1;
        for (int t = 0; t < nt; ++t) o[12 * (b * nt + t) + 8] = val[(t + 5) % nt];
        for (int w0 = 0; w0 < nt; w0 += 32) {
            const int L = std::min(32, nt - w0);
            int v[32], r[32][12] = {};
            for (int l = 0; l < L; ++l) v[l] = val[w0 + l];
            uint32_t all = L == 32 ? 0xffffffffu : (bit(L) - 1);
            auto in = [&](uint32_t s, int l) { return l >= 0 && l < 32 && (s & bit(l)); };
            auto ballot = [&](uint32_t s, auto pred) {
                uint32_t m = 0;
                for (int l = 0; l < L; ++l) if (in(s, l) && pred(l)) m |= bit(l);
                return m;
            };
            // r0
            uint32_t lo = ballot(all, [](int l) { return l < 16; }), hi = all & ~lo;
            for (int l = 0; l < L; ++l) {
                if (in(lo, l)) { int s = (l * 3) & 15; r[l][0] = in(lo, s) ? v[s] : v[l]; }
                else r[l][0] = (int)ballot(hi, [&](int m) { return (v[m] & 3) == (v[l] & 3); });
            }
            // r1
            uint32_t g3 = ballot(all, [](int l) { return l % 3 == 0; });
            int sum = 0;
            for (int l = 0; l < L; ++l) if (in(g3, l)) sum += v[l];
            for (int l = 0; l < L; ++l) if (in(g3, l)) r[l][1] = sum;
            // r2
            uint32_t odd = ballot(all, [](int l) { return l < 24 && (l & 1); });
            uint32_t even = ballot(all, [](int l) { return l < 24 && !(l & 1); });
            uint32_t bo = ballot(odd, [&](int l) { return v[l] > 400; });
            for (int l = 0; l < L; ++l) {
                if (in(odd, l)) r[l][2] = (int)bo;
                if (in(even, l)) r[l][2] = in(even, l ^ 2) ? v[l ^ 2] : v[l];
            }
            // r3: the loop with break / continue
            int acc[32];
            for (int l = 0; l < L; ++l) acc[l] = v[l];
            uint32_t A = all;
            for (int k = 0; k < 4 && A; ++k) {
                A = ballot(A, [&](int l) { return k <= (l & 3); });
                uint32_t C = ballot(A, [&](int l) { return !((l & 4) && k == 1); });
                int old[32];
                std::copy(acc, acc + L, old);
                for (int l = 0; l < L; ++l)
                    if (in(C, l)) { int s = l ^ 8; acc[l] += (in(C, s) ? old[s] : old[l]) * (k + 1); }
                const uint32_t hi16 = ballot(C, [](int l) { return (l & 16) != 0; });
                const uint32_t bh = ballot(hi16, [&](int l) { return (acc[l] & 1) != 0; });
                for (int l = 0; l < L; ++l) {
                    if (!in(C, l)) continue;
                    if (in(hi16, l)) { acc[l] ^= (int)bh; if (k == 2 || k == 3) continue; }
                    acc[l] += 1;
                }
            }
            for (int l = 0; l < L; ++l) r[l][3] = acc[l];
            // r4, r5: while with a reduction over the lanes still looping
            int wv[32], j[32] = {};
            for (int l = 0; l < L; ++l) wv[l] = v[l];
            A = ballot(all, [&](int l) { return wv[l] > 100; });
            while (A) {
                int mn = INT32_MAX;
                for (int l = 0; l < L; ++l) if (in(A, l)) mn = std::min(mn, wv[l]);
                for (int l = 0; l < L; ++l) if (in(A, l)) { wv[l] = mn + (wv[l] >> 1); ++j[l]; }
                A = ballot(A, [&](int l) { return wv[l] > 100 && j[l] < 6; });
            }
            for (int l = 0; l < L; ++l) { r[l][4] = wv[l]; r[l][5] = j[l]; }
            // r6: do-while with __any_sync
            int d[32] = {};
            A = all;
            while (A) {
                const bool any = ballot(A, [&](int l) { return (v[l] >> d[l]) & 1; }) != 0;
                for (int l = 0; l < L; ++l) if (in(A, l)) d[l] += any ? 1 : 2;
                A = ballot(A, [&](int l) { return d[l] < (l & 7); });
            }
            for (int l = 0; l < L; ++l) r[l][6] = d[l];
            // r7
            const bool allPos = ballot(all, [&](int l) { return v[l] >= 0; }) == all;
            for (int l = 0; l < L; ++l) r[l][7] = allPos ? 1 : 2;
            // r9..r11 over the lanes that did not return
            uint32_t R = ballot(all, [&](int l) { return b * nt + w0 + l < n; });
            uint32_t odd1 = ballot(R, [&](int l) { return v[l] & 1; });
            int mx = INT32_MIN;
            for (int l = 0; l < L; ++l) if (in(R, l)) mx = std::max(mx, v[l]);
            for (int l = 0; l < L; ++l) {
                if (!in(R, l)) continue;
                r[l][9] = v[(l + 1) % 3];   // lanes 0..2 never return
                r[l][10] = (int)odd1;
                r[l][11] = mx;
            }
            for (int l = 0; l < L; ++l)
                for (int f = 0; f < 12; ++f)
                    if (f != 8) o[12 * (b * nt + w0 + l) + f] = r[l][f];
        }
    }
    return o;
}

static void compare(const char* tier, const std::vector<int>& got, const std::vector<int>& want,
                    unsigned bx, unsigned by, size_t fields = 12) {
    int bad = 0;
    for (size_t k = 0; k < want.size(); ++k)
        if (got[k] != want[k]) {
            if (bad < 6)
                std::printf("    %s block %ux%u thread %zu field %zu: got %d want %d\n", tier, bx, by,
                            k / fields, k % fields, got[k], want[k]);
            ++bad;
        }
    std::printf("  %-14s block %ux%u: %s (%d mismatches)\n", tier, bx, by, bad ? "FAIL" : "ok", bad);
    if (bad) ++g_fail;
}

int main() {
    auto cg = compileToPtx(kSrc, "warpdiv");
    if (!cg.ok) { std::printf("FAIL: codegen: %s\n", cg.error.c_str()); return 1; }
    std::string err;
    auto ck = CompiledKernel::compileSource(kSrc, "warpdiv", err);
    if (!ck) { std::printf("FAIL: compiled tier: %s\n", err.c_str()); return 1; }
    auto ssaNative = SsaProgram::compile(kSrc, "warpdiv", err);
    if (!ssaNative) { std::printf("FAIL: SSA tier: %s\n", err.c_str()); return 1; }
    const char* prev = std::getenv("VGRE_SSA_NATIVE");
    const std::string saved = prev ? prev : "";
#ifdef _WIN32
    _putenv_s("VGRE_SSA_NATIVE", "0");
#else
    setenv("VGRE_SSA_NATIVE", "0", 1);
#endif
    auto ssaEval = SsaProgram::compile(kSrc, "warpdiv", err);
#ifdef _WIN32
    _putenv_s("VGRE_SSA_NATIVE", saved.c_str());
#else
    if (prev) setenv("VGRE_SSA_NATIVE", saved.c_str(), 1); else unsetenv("VGRE_SSA_NATIVE");
#endif
    if (!ssaEval || ssaEval->usedNative()) { std::printf("FAIL: SSA evaluator build\n"); return 1; }
    std::printf("  SSA native code: %s\n", ssaNative->usedNative() ? "yes" : "no (evaluator)");

    auto interp = be::makeBackend("interpreter");
    auto ik = interp->preparePtx(cg.ptx, "warpdiv");
    if (!ik) { std::printf("FAIL: interpreter prepare\n"); return 1; }

    const unsigned shapes[][2] = {{128, 1}, {48, 1}, {32, 3}};
    for (const auto& s : shapes) {
        const int nt = (int)(s[0] * s[1]), blocks = 3, n = blocks * nt - 13;
        std::vector<int> a((size_t)blocks * nt);
        for (size_t k = 0; k < a.size(); ++k) a[k] = (int)((k * 7919 + 13) % 1000);
        const std::vector<int> want = reference(a, blocks, nt, n);
        const Extent grid{(uint32_t)blocks, 1, 1}, block{s[0], s[1], 1};
        auto run = [&](const char* tier, auto launch) {
            std::vector<int> o(want.size(), 0);
            int* po = o.data();
            const int* pa = a.data();
            int nn = n;
            void* args[] = {&po, &pa, &nn};
            if (!launch(args)) { std::printf("FAIL: %s launch\n", tier); ++g_fail; return; }
            compare(tier, o, want, s[0], s[1]);
        };
        run("interpreter", [&](void** args) {
            be::LaunchConfig lc;
            lc.gridDim[0] = (uint32_t)blocks;
            lc.blockDim[0] = s[0];
            lc.blockDim[1] = s[1];
            return interp->launch(*ik, lc, args, 3);
        });
        run("compiled", [&](void** args) { return ck->launch(grid, block, args, 3); });
        run("ssa", [&](void** args) { return ssaNative->launch(grid, block, args, 3); });
        run("ssa-evaluator", [&](void** args) { return ssaEval->launch(grid, block, args, 3); });
    }
    // ── skew: barrier after warp-specific loops, divergent __syncwarp(mask) ──
    {
        auto cgS = compileToPtx(kSkew, "skew");
        auto ckS = CompiledKernel::compileSource(kSkew, "skew", err);
        auto ssS = SsaProgram::compile(kSkew, "skew", err);
#ifdef _WIN32
        _putenv_s("VGRE_SSA_NATIVE", "0");
#else
        setenv("VGRE_SSA_NATIVE", "0", 1);
#endif
        auto seS = SsaProgram::compile(kSkew, "skew", err);
#ifdef _WIN32
        _putenv_s("VGRE_SSA_NATIVE", saved.c_str());
#else
        if (prev) setenv("VGRE_SSA_NATIVE", saved.c_str(), 1); else unsetenv("VGRE_SSA_NATIVE");
#endif
        auto ikS = cgS.ok ? interp->preparePtx(cgS.ptx, "skew") : nullptr;
        if (!ckS || !ssS || !seS || !ikS) { std::printf("FAIL: skew does not build on every tier: %s\n", err.c_str()); return 1; }
        for (const auto& s : shapes) {
            const int nt = (int)(s[0] * s[1]), blocks = 2;
            std::vector<int> a((size_t)blocks * nt);
            for (size_t k = 0; k < a.size(); ++k) a[k] = (int)((k * 131 + 7) % 97);
            const std::vector<int> want = skewReference(a, blocks, nt);
            const Extent grid{(uint32_t)blocks, 1, 1}, block{s[0], s[1], 1};
            auto run = [&](const char* tier, auto launch) {
                std::vector<int> o(want.size(), 0);
                int* po = o.data();
                const int* pa = a.data();
                void* args[] = {&po, &pa};
                if (!launch(args)) { std::printf("FAIL: skew %s launch\n", tier); ++g_fail; return; }
                compare(tier, o, want, s[0], s[1], 2);
            };
            run("interpreter", [&](void** args) {
                be::LaunchConfig lc;
                lc.gridDim[0] = (uint32_t)blocks;
                lc.blockDim[0] = s[0];
                lc.blockDim[1] = s[1];
                return interp->launch(*ikS, lc, args, 2);
            });
            run("compiled", [&](void** args) { return ckS->launch(grid, block, args, 2); });
            run("ssa", [&](void** args) { return ssS->launch(grid, block, args, 2); });
            run("ssa-evaluator", [&](void** args) { return seS->launch(grid, block, args, 2); });
        }
    }
    if (g_fail) { std::printf("FAILED: %d\n", g_fail); return 1; }
    std::printf("PASS: divergent warp intrinsics agree with the lockstep model on every CPU tier\n");
    return 0;
}
