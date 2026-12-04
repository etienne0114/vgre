// Phase 3, Track P3-9 — MoE top-k router + grouped expert GEMM.
// Validates: (1) routing picks the genuine top-k experts with gates summing to
// 1, (2) the grouped-GEMM forward equals the naive per-token reference exactly,
// and (3) every token is dispatched to exactly k experts (load conservation).

#include "vgre/core/moe.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace vgre::moe;

static int g_pass = 0, g_total = 0;
static void check(const char* name, bool ok) {
    ++g_total;
    printf(ok ? "  PASS  %s\n" : "  FAIL  %s\n", name);
    if (ok) ++g_pass;
}

int main() {
    printf("=== MoE: top-k router + grouped expert GEMM ===\n");
    const int T = 32, D = 16, E = 8, H = 12, k = 2;

    std::mt19937 rng(424242);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> X(T * D), Wr(D * E), We(E * D * H);
    for (auto& x : X)  x = nd(rng);
    for (auto& x : Wr) x = nd(rng);
    for (auto& x : We) x = nd(rng);

    // Router logits = X · Wr  [T, E]
    std::vector<float> logits(T * E, 0.0f);
    for (int t = 0; t < T; ++t)
        for (int e = 0; e < E; ++e) {
            float acc = 0.0f;
            for (int d = 0; d < D; ++d) acc += X[t * D + d] * Wr[d * E + e];
            logits[t * E + e] = acc;
        }

    Routing r = moe_route(logits.data(), T, E, k);

    // ── 1. Gates per token sum to 1; ids are the true top-k by softmax prob ──
    bool gatesOk = true, topkOk = true;
    for (int t = 0; t < T; ++t) {
        float gsum = 0.0f;
        for (int j = 0; j < k; ++j) gsum += r.gates[t * k + j];
        if (std::fabs(gsum - 1.0f) > 1e-5f) gatesOk = false;
        // softmax over E, confirm the selected ids are the k largest logits.
        std::vector<int> idx(E); for (int e = 0; e < E; ++e) idx[e] = e;
        std::sort(idx.begin(), idx.end(),
                  [&](int a, int b) { return logits[t * E + a] > logits[t * E + b]; });
        for (int j = 0; j < k; ++j) {
            bool found = false;
            for (int jj = 0; jj < k; ++jj) if (r.ids[t * k + jj] == idx[j]) found = true;
            if (!found) topkOk = false;
        }
    }
    check("per-token gates sum to 1 (renormalized)", gatesOk);
    check("router selects the true top-k experts", topkOk);

    // ── 2. Grouped GEMM == naive per-token reference ─────────────────────────
    std::vector<float> Yg(T * H, 0.0f), Yn(T * H, 0.0f);
    moe_forward_grouped(Yg.data(), X.data(), We.data(), r, D, H);
    moe_forward_naive(Yn.data(), X.data(), We.data(), r, D, H);
    double maxErr = 0.0;
    for (int i = 0; i < T * H; ++i) maxErr = std::max(maxErr, (double)std::fabs(Yg[i] - Yn[i]));
    printf("  [info] grouped vs naive max err = %.2e\n", maxErr);
    check("grouped expert GEMM == naive per-token reference", maxErr < 1e-4);

    // ── 3. Load conservation: total dispatched slots = T*k ───────────────────
    std::vector<int> perExpert(E, 0);
    for (size_t i = 0; i < r.ids.size(); ++i) perExpert[r.ids[i]]++;
    int total = 0; for (int e = 0; e < E; ++e) total += perExpert[e];
    check("every token routed to exactly k experts (Σ load = T·k)", total == T * k);

    // ── 4. Sigmoid gates, selection-only bias, and non-renormalized scaling ──
    {
        const float row[] = {-2.0f, -1.0f, 1.0f, 2.0f};
        const float bias[] = {2.0f, 0.0f, 0.0f, 0.0f};
        RoutingOptions options;
        options.gate_function = GateFunction::Sigmoid;
        options.renormalize = false;
        options.selection_bias = bias;
        options.route_scale = 2.0f;
        const Routing routed = moe_route(row, 1, 4, 2, options);
        const bool selected = routed.ids[0] == 0 && routed.ids[1] == 3;
        const float expected0 = 2.0f / (1.0f + std::exp(2.0f));
        const float expected1 = 2.0f / (1.0f + std::exp(-2.0f));
        const bool gates = std::fabs(routed.gates[0] - expected0) < 1e-6f &&
                           std::fabs(routed.gates[1] - expected1) < 1e-6f;
        check("sigmoid router bias changes selection only; scale preserves raw gates", selected && gates);

        options.renormalize = true;
        options.route_scale = 1.0f;
        const Routing normalized = moe_route(row, 1, 4, 2, options);
        check("sigmoid selected gates renormalize to one",
              std::fabs(normalized.gates[0] + normalized.gates[1] - 1.0f) < 1e-6f);

        const float extreme[] = {-1000.0f, -1001.0f};
        const Routing stable = moe_route(extreme, 1, 2, 2, options);
        check("sigmoid top-k normalization remains finite for extreme logits",
              std::isfinite(stable.gates[0]) && std::isfinite(stable.gates[1]) &&
              std::fabs(stable.gates[0] + stable.gates[1] - 1.0f) < 1e-6f);
    }

    // Invalid routing shapes fail before indexing input or producing a route.
    bool rejects = false;
    try { (void)moe_route(logits.data(), T, E, E + 1); }
    catch (const std::invalid_argument&) { rejects = true; }
    check("router rejects k greater than expert count", rejects);

    // ── 5. Complete SwiGLU experts, including an always-active shared expert ──
    {
        const int rows = 2, experts = 3, dim = 2, ff = 2, top = 2;
        const float x[] = {0.5f, -0.2f, -0.3f, 0.7f};
        const float router[] = {1.0f, 0.0f, -1.0f, -1.0f, 0.3f, 0.9f};
        std::vector<float> wg(experts * dim * ff), wu(experts * dim * ff);
        std::vector<float> wd(experts * ff * dim);
        for (size_t i = 0; i < wg.size(); ++i) {
            wg[i] = 0.07f * static_cast<float>(i + 1);
            wu[i] = -0.04f * static_cast<float>(i + 2);
        }
        for (size_t i = 0; i < wd.size(); ++i) wd[i] = 0.05f * static_cast<float>(i + 1);
        const float swg[] = {0.2f, -0.1f, 0.3f, 0.15f};
        const float swu[] = {-0.2f, 0.25f, 0.1f, -0.3f};
        const float swd[] = {0.4f, -0.2f, 0.3f, 0.5f};
        const Routing selected = moe_route(router, rows, experts, top);
        std::vector<float> actual(rows * dim), reference(rows * dim, 0.0f);
        moe_swiglu_forward_grouped(actual.data(), x, wg.data(), wu.data(), wd.data(),
                                   selected, dim, ff, swg, swu, swd);
        for (int t = 0; t < rows; ++t) {
            for (int slot = 0; slot < top; ++slot) {
                const size_t route = static_cast<size_t>(t) * top + slot;
                const int e = selected.ids[route];
                const float* eg = wg.data() + static_cast<size_t>(e) * dim * ff;
                const float* eu = wu.data() + static_cast<size_t>(e) * dim * ff;
                const float* ed = wd.data() + static_cast<size_t>(e) * ff * dim;
                for (int d = 0; d < dim; ++d) {
                    float value = 0.0f;
                    for (int f = 0; f < ff; ++f) {
                        float g = 0.0f, u = 0.0f;
                        for (int q = 0; q < dim; ++q) {
                            g += x[t * dim + q] * eg[q * ff + f];
                            u += x[t * dim + q] * eu[q * ff + f];
                        }
                        value += (g / (1.0f + std::exp(-g)) * u) * ed[f * dim + d];
                    }
                    reference[t * dim + d] += selected.gates[route] * value;
                }
            }
            for (int d = 0; d < dim; ++d) {
                float value = 0.0f;
                for (int f = 0; f < ff; ++f) {
                    float g = 0.0f, u = 0.0f;
                    for (int q = 0; q < dim; ++q) {
                        g += x[t * dim + q] * swg[q * ff + f];
                        u += x[t * dim + q] * swu[q * ff + f];
                    }
                    value += (g / (1.0f + std::exp(-g)) * u) * swd[f * dim + d];
                }
                reference[t * dim + d] += value;
            }
        }
        float maxError = 0.0f;
        for (size_t i = 0; i < actual.size(); ++i)
            maxError = std::max(maxError, std::fabs(actual[i] - reference[i]));
        check("grouped SwiGLU MoE matches an independent FFN reference with shared expert",
              maxError < 1e-6f);

        bool rejectsPartialShared = false;
        try {
            moe_swiglu_forward_grouped(actual.data(), x, wg.data(), wu.data(), wd.data(),
                                       selected, dim, ff, swg, nullptr, swd);
        } catch (const std::invalid_argument&) { rejectsPartialShared = true; }
        check("SwiGLU MoE rejects incomplete shared-expert weights", rejectsPartialShared);
    }

    printf("\n%d / %d passed\n", g_pass, g_total);
    return (g_pass == g_total) ? 0 : 1;
}
