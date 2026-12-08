// Automatic GPU selection's per-launch-size choice (vgre::core::TierChooser) under
// timings that drift: first launches measure both tiers, the faster runs, a tier that
// slows down is left as its average passes the other's, the other tier is re-measured at
// doubling intervals (16 … 1024) and found when it has become faster, and a GPU launch
// the device declines counts as never faster until it is probed again.
#undef NDEBUG
#include "vgre/core/tier_chooser.h"

#include <cstdio>
#include <string>

using vgre::core::TierChooser;
static int g_fail = 0;
#define CHECK(c, m) do { if (!(c)) { std::printf("FAIL: %s (line %d)\n", std::string(m).c_str(), __LINE__); ++g_fail; } } while (0)

// Run `n` launches with the given true times; return how many ran on the GPU.
static int run(TierChooser& tc, int n, double cpuNs, double gpuNs, bool gpuDeclines = false) {
    int gpu = 0;
    for (int i = 0; i < n; ++i) {
        const TierChooser::Tier t = tc.choose();
        if (t == TierChooser::Gpu) { ++gpu; tc.record(t, gpuNs, gpuDeclines); }
        else tc.record(t, cpuNs);
    }
    return gpu;
}

int main() {
    {   // first launch on the CPU, second on the GPU, then the faster; probes double
        TierChooser tc;
        CHECK(tc.choose() == TierChooser::Cpu, "launch 1: CPU");
        tc.record(TierChooser::Cpu, 100);
        CHECK(tc.choose() == TierChooser::Gpu, "launch 2: GPU");
        tc.record(TierChooser::Gpu, 40);
        int cpuRuns = 0, firstProbe = -1, secondProbe = -1;
        for (int i = 3; i <= 2000; ++i) {
            const TierChooser::Tier t = tc.choose();
            if (t == TierChooser::Cpu) {
                ++cpuRuns;
                if (firstProbe < 0) firstProbe = i; else if (secondProbe < 0) secondProbe = i;
            }
            tc.record(t, t == TierChooser::Cpu ? 100 : 40);
        }
        std::printf("steady GPU   probes of the CPU at launches %d, %d; %d of 1998 on the CPU\n", firstProbe, secondProbe, cpuRuns);
        CHECK(firstProbe == 19 && secondProbe == 19 + 33, "re-measured after 16, then 32 launches in between");
        CHECK(cpuRuns >= 6 && cpuRuns <= 10, "probe intervals double up to 1024 (16+32+…): few CPU runs");
    }
    {   // the GPU slows down (e.g. busy): the CPU takes over at once, the GPU is re-probed
        // and wins back when it recovers
        TierChooser tc;
        run(tc, 2, 100, 40);
        CHECK(run(tc, 10, 100, 40) == 10, "GPU while faster");
        const int slow = run(tc, 200, 100, 400);
        std::printf("GPU slowed   %d of 200 launches on the GPU (estimates cpu %.0f gpu %.0f)\n", slow,
                    tc.estimate(TierChooser::Cpu), tc.estimate(TierChooser::Gpu));
        CHECK(slow <= 12, "a slowed GPU is left after its average passes the CPU's, then only probed");
        CHECK(tc.choose() == TierChooser::Cpu || tc.launches() >= tc.nextProbe(), "the CPU runs");
        // the probe interval grew while the CPU stayed faster (at most 1024 launches)
        const uint64_t wait = tc.nextProbe() - tc.launches();
        int firstGpu = -1, back = 0;
        for (int i = 1; i <= 200; ++i) {
            const TierChooser::Tier t = tc.choose();
            if (t == TierChooser::Gpu) { ++back; if (firstGpu < 0) firstGpu = i; }
            tc.record(t, t == TierChooser::Gpu ? 40 : 100);
        }
        std::printf("GPU recovers first GPU launch %d (next probe was %llu launches away), %d of 200 on the GPU\n",
                    firstGpu, (unsigned long long)wait, back);
        CHECK(firstGpu == (int)wait + 1, "a recovered GPU is found by the next probe");
        CHECK(back >= 200 - (int)wait - 4, "and chosen from then on (the CPU only probed: 16, 32, 64 … apart)");
    }
    {   // the chosen CPU slows down (other work on the host): the GPU takes over
        TierChooser tc;
        run(tc, 2, 100, 150);
        CHECK(run(tc, 10, 100, 150) == 0, "CPU while faster");
        const int moved = run(tc, 100, 600, 150);
        std::printf("CPU slowed   %d of 100 launches moved to the GPU\n", moved);
        CHECK(moved >= 95, "a slowed CPU is left once its average passes the GPU's");
    }
    {   // a GPU launch the device declines: never faster until probed again
        TierChooser tc;
        run(tc, 1, 100, 40);
        CHECK(tc.choose() == TierChooser::Gpu, "launch 2 tries the GPU");
        tc.record(TierChooser::Gpu, 5, /*declined=*/true);
        CHECK(run(tc, 15, 100, 40) == 0, "after a decline the CPU runs");
        const int later = run(tc, 100, 100, 40);
        CHECK(later >= 90, "the next probe finds the GPU accepting and faster");
    }
    if (g_fail) return 1;
    std::printf("PASS: tier choice follows drifting timings\n");
    return 0;
}
