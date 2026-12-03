// Roofline benchmark: how close each VGRE kernel gets to THIS machine's peaks.
//
// 1. Measures the machine's ceilings with the in-tree thread pool:
//      * memory bandwidth — a STREAM-style triad a[i] = b[i] + s·c[i] over
//        arrays far larger than the last-level cache (GB/s),
//      * compute — the in-tree fp32 GEMM on a large, cache-blocked problem
//        (GFLOP/s; the best this build's micro-kernel achieves).
// 2. Runs the engine's hot kernels and reports, for each, achieved GFLOP/s and
//    GB/s, its arithmetic intensity, the roofline bound
//    min(peak_flops, intensity × peak_bw), and the percentage of that bound:
//      * fp32 GEMM (prefill-shaped), fp32 GEMV (decode-shaped),
//      * ternary 2-bit packed GEMV, MXFP4 GEMV,
//      * a CUDA saxpy kernel through the from-scratch execution tiers.
//
//   bench_roofline [--quick] [--json out.json]
//
// --quick uses small sizes (seconds; used by the CTest smoke run). Numbers are
// reported, never asserted, so the benchmark cannot flake.

#include "vgre/api/vgre_c_api.h"
#include "vgre/xla/intree_gemm.h"
#include "vgre/xla/mxfp4.h"
#include "vgre/xla/ternary_gemm.h"
#include "vgre/xla/thread_pool.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

// Best-of-N wall time (seconds) of fn() — robust against scheduling noise.
double bestTime(int reps, const std::function<void()>& fn) {
    fn();   // warm-up (page faults, caches, JIT)
    double best = 1e30;
    for (int r = 0; r < reps; ++r) {
        const auto t0 = Clock::now();
        fn();
        best = std::min(best, std::chrono::duration<double>(Clock::now() - t0).count());
    }
    return best;
}

struct Row {
    std::string name;
    double flops = 0, bytes = 0, seconds = 0;
};

}  // namespace

int main(int argc, char** argv) {
    bool quick = false;
    const char* jsonPath = nullptr;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--quick")) quick = true;
        else if (!std::strcmp(argv[i], "--json") && i + 1 < argc) jsonPath = argv[++i];
    }
    auto& pool = vgre::xla::ThreadPool::global();
    const int reps = quick ? 2 : 5;
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> U(-1.0f, 1.0f);

    // ── Ceilings ────────────────────────────────────────────────────────────
    const size_t nStream = quick ? (size_t)4 << 20 : (size_t)32 << 20;   // floats per array
    std::vector<float> a(nStream), b(nStream, 1.0f), c(nStream, 2.0f);
    const double tTriad = bestTime(reps, [&] {
        const int64_t chunks = (int64_t)pool.concurrency() * 8;
        const size_t per = (nStream + (size_t)chunks - 1) / (size_t)chunks;
        pool.parallelFor(chunks, 1, [&](int64_t ci) {
            const size_t lo = (size_t)ci * per, hi = std::min(nStream, lo + per);
            for (size_t i = lo; i < hi; ++i) a[i] = b[i] + 3.0f * c[i];
        });
    });
    const double peakBw = 3.0 * 4.0 * (double)nStream / tTriad;           // 2 reads + 1 write

    const int64_t G = quick ? 512 : 2048;
    std::vector<float> GA((size_t)G * G), GB((size_t)G * G), GC((size_t)G * G);
    for (auto& v : GA) v = U(rng);
    for (auto& v : GB) v = U(rng);
    const double tPeak = bestTime(reps, [&] {
        vgre::xla::intree::gemm_f32_threaded(false, false, G, G, G, GA.data(), GB.data(), GC.data());
    });
    const double peakFlops = 2.0 * (double)G * G * G / tPeak;

    int kc = 0, mc = 0, nc = 0;
    vgre::xla::intree::gemm_f32_blocking(&kc, &mc, &nc);
    std::printf("machine ceilings (%u threads, GEMM micro-kernel: %s, blocking KC=%d MC=%d NC=%d)\n",
                pool.concurrency(), vgre::xla::intree::gemm_f32_isa(), kc, mc, nc);
    std::printf("  memory bandwidth (triad, %zu MB arrays): %8.2f GB/s\n",
                nStream * 4 / (1 << 20), peakBw / 1e9);
    std::printf("  compute (fp32 GEMM %lld^3):               %8.2f GFLOP/s\n", (long long)G, peakFlops / 1e9);

    // ── Kernels ─────────────────────────────────────────────────────────────
    std::vector<Row> rows;
    const int64_t D = quick ? 1024 : 4096;            // model dimension (decode GEMV shape)
    const int64_t P = quick ? 64 : 256;               // prefill rows
    std::vector<float> W((size_t)D * D), X((size_t)P * D), Y((size_t)P * D);
    for (auto& v : W) v = U(rng);
    for (auto& v : X) v = U(rng);

    {   // fp32 GEMM, prefill-shaped
        Row r{"fp32 GEMM (prefill " + std::to_string(P) + "x" + std::to_string(D) + "x" + std::to_string(D) + ")"};
        r.seconds = bestTime(reps, [&] {
            vgre::xla::intree::gemm_f32_threaded(false, false, P, D, D, X.data(), W.data(), Y.data());
        });
        r.flops = 2.0 * P * D * D;
        r.bytes = 4.0 * ((double)D * D + 2.0 * P * D);
        rows.push_back(r);
    }
    {   // fp32 GEMV, decode-shaped (weight-bandwidth bound)
        Row r{"fp32 GEMV (decode 1x" + std::to_string(D) + "x" + std::to_string(D) + ")"};
        r.seconds = bestTime(reps, [&] {
            vgre::xla::intree::gemm_f32_threaded(false, false, 1, D, D, X.data(), W.data(), Y.data());
        });
        r.flops = 2.0 * D * D;
        r.bytes = 4.0 * ((double)D * D + 2.0 * D);
        rows.push_back(r);
    }
    {   // ternary 2-bit packed GEMV
        std::vector<int8_t> codes((size_t)D * D);
        std::vector<float> scale((size_t)D);
        vgre::xla::ternary::quantize(D, D, W.data(), codes.data(), scale.data());
        std::vector<uint8_t> packed((size_t)vgre::xla::ternary::packedBytes(D, D));
        vgre::xla::ternary::pack2bit(D, D, codes.data(), packed.data());
        Row r{std::string("ternary 2-bit GEMV (decode, ") + vgre::xla::ternary::isa() + ")"};
        r.seconds = bestTime(reps, [&] {
            vgre::xla::ternary::gemm_packed(1, D, D, X.data(), packed.data(), scale.data(), Y.data());
        });
        r.flops = 2.0 * D * D;
        r.bytes = (double)packed.size() + 4.0 * (3.0 * D);
        rows.push_back(r);
    }
    {   // MXFP4 GEMV
        std::vector<uint8_t> codes((size_t)vgre::xla::mxfp4::num_code_bytes(D, D));
        std::vector<uint8_t> scales((size_t)vgre::xla::mxfp4::num_scales(D, D));
        vgre::xla::mxfp4::quantize(D, D, W.data(), codes.data(), scales.data());
        Row r{"MXFP4 GEMV (decode)"};
        r.seconds = bestTime(reps, [&] {
            vgre::xla::mxfp4::gemm(1, D, D, X.data(), codes.data(), scales.data(), Y.data());
        });
        r.flops = 2.0 * D * D;
        r.bytes = (double)codes.size() + (double)scales.size() + 4.0 * 2.0 * D;
        rows.push_back(r);
    }
    {   // CUDA saxpy through the from-scratch execution tiers (C API).
        if (vgre_init() == VGRE_SUCCESS) {
            const char* src =
                "extern \"C\" __global__ void rl_saxpy(float a, const float* x, float* y, int n) {"
                " int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) y[i] = a * x[i] + y[i]; }";
            uint64_t kid = 0;
            const int n = quick ? (1 << 20) : (1 << 24);
            void *dx = nullptr, *dy = nullptr;
            if (vgre_register_kernel("rl_saxpy", src, &kid) == VGRE_SUCCESS &&
                vgre_malloc(&dx, (size_t)n * 4) == VGRE_SUCCESS &&
                vgre_malloc(&dy, (size_t)n * 4) == VGRE_SUCCESS) {
                std::memset(dx, 0, (size_t)n * 4);
                std::memset(dy, 0, (size_t)n * 4);
                float s = 2.0f;
                int nn = n;
                void* args[] = {&s, &dx, &dy, &nn};
                uint32_t grid[3] = {(uint32_t)((n + 255) / 256), 1, 1}, block[3] = {256, 1, 1};
                Row r{"CUDA saxpy kernel (execution tiers)"};
                r.seconds = bestTime(reps, [&] {
                    vgre_launch_kernel(kid, grid, block, args, 4, 0, 0);
                    vgre_synchronize();
                });
                r.flops = 2.0 * n;
                r.bytes = 12.0 * n;
                rows.push_back(r);
            }
            if (dx) vgre_free(dx);
            if (dy) vgre_free(dy);
            vgre_shutdown();
        }
    }

    std::printf("\n%-44s %10s %10s %8s %10s %7s\n", "kernel", "GFLOP/s", "GB/s", "FLOP/B",
                "bound", "of bound");
    for (const Row& r : rows) {
        const double gf = r.flops / r.seconds, bw = r.bytes / r.seconds, ai = r.flops / r.bytes;
        const double bound = std::min(peakFlops, ai * peakBw);
        std::printf("%-44s %10.2f %10.2f %8.2f %10.2f %6.1f%%\n", r.name.c_str(), gf / 1e9,
                    bw / 1e9, ai, bound / 1e9, 100.0 * gf / bound);
    }

    if (jsonPath) {
        if (FILE* f = std::fopen(jsonPath, "w")) {
            std::fprintf(f, "{\n  \"threads\": %u,\n  \"peak_gbps\": %.3f,\n  \"peak_gflops\": %.3f,\n  \"kernels\": [\n",
                         pool.concurrency(), peakBw / 1e9, peakFlops / 1e9);
            for (size_t i = 0; i < rows.size(); ++i) {
                const Row& r = rows[i];
                const double gf = r.flops / r.seconds, ai = r.flops / r.bytes;
                const double bound = std::min(peakFlops, ai * peakBw);
                std::fprintf(f, "    {\"name\": \"%s\", \"gflops\": %.3f, \"gbps\": %.3f, "
                                "\"intensity\": %.4f, \"bound_gflops\": %.3f, \"fraction_of_bound\": %.4f}%s\n",
                             r.name.c_str(), gf / 1e9, r.bytes / r.seconds / 1e9, ai, bound / 1e9,
                             gf / bound, i + 1 < rows.size() ? "," : "");
            }
            std::fprintf(f, "  ]\n}\n");
            std::fclose(f);
        }
    }
    return 0;
}
