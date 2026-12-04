#ifndef VGRE_CORE_MOE_H
#define VGRE_CORE_MOE_H

// Phase 3, Track P3-9 — Mixture-of-Experts: top-k router + grouped expert GEMM.
//
// MoE is the dominant frontier-LLM scaling axis (Mixtral, DeepSeek, GPT-OSS):
// a gating network routes each token to its top-k of E experts; each expert is a
// linear (here W_e ∈ R^{D×H}); the outputs are combined by the renormalized gate
// weights. The efficient form is a *grouped* GEMM — permute tokens by expert so
// each expert runs one dense GEMM over only its assigned tokens, then scatter the
// results back. This module implements both the grouped path and a naive
// per-token reference; they must agree bit-for-bit.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <utility>
#include <vector>

namespace vgre {
namespace moe {

// Per-token top-k routing: softmax over E experts, select the k highest, and
// renormalize their gates to sum to 1 (the standard vLLM/Mixtral "renormalize"
// variant). ids/gates are flat [T*k].
struct Routing {
    int T = 0, E = 0, k = 0;
    std::vector<int>   ids;    // [T*k] expert id per (token, slot)
    std::vector<float> gates;  // [T*k] routed gate after normalization/scaling options
};

enum class GateFunction {
    Softmax,
    Sigmoid
};

// Router behavior shared by the small standalone MoE primitive and its C API.
// selection_bias changes expert ranking only; gates are computed from logits
// without this bias, matching routers that use a learned correction bias to
// balance expert selection. route_scale is applied after optional top-k
// renormalization.
// Group-limited selection (DeepSeek): the E experts form n_group equal groups,
// each group is scored from its experts' selection scores, only the topk_group
// best groups stay eligible, and the top-k experts are chosen among them.
enum class GroupScore {
    Max,        // best expert score in the group (DeepSeek-V2 group_limited_greedy)
    TopTwoSum   // sum of the two best expert scores (DeepSeek-V3 noaux_tc)
};

struct RoutingOptions {
    GateFunction gate_function = GateFunction::Softmax;
    bool renormalize = true;
    const float* selection_bias = nullptr; // optional [E]
    float route_scale = 1.0f;
    int n_group = 1;                       // 1 = no group limit
    int topk_group = 1;                    // eligible groups when n_group > 1
    GroupScore group_score = GroupScore::Max;
};

inline Routing moe_route(const float* logits, int T, int E, int k,
                         const RoutingOptions& options) {
    if (T <= 0 || E <= 0 || k <= 0 || k > E)
        throw std::invalid_argument("MoE routing requires T>0 and 1<=k<=E");
    if (!logits) throw std::invalid_argument("MoE router logits must not be null");
    if (!std::isfinite(options.route_scale))
        throw std::invalid_argument("MoE route scale must be finite");
    if (options.gate_function != GateFunction::Softmax &&
        options.gate_function != GateFunction::Sigmoid)
        throw std::invalid_argument("unknown MoE gate function");
    const int G = options.n_group;
    if (G < 1 || E % G != 0 || (G > 1 && (options.topk_group < 1 || options.topk_group > G ||
                                          k > options.topk_group * (E / G) ||
                                          (options.group_score == GroupScore::TopTwoSum && E / G < 2))))
        throw std::invalid_argument("MoE group routing needs n_group | E, 1 <= topk_group <= n_group "
                                    "and k within the eligible experts");

    Routing r; r.T = T; r.E = E; r.k = k;
    r.ids.assign(static_cast<size_t>(T) * k, 0);
    r.gates.assign(static_cast<size_t>(T) * k, 0.0f);
    std::vector<double> p(E), logp(E), score(E);
    std::vector<int>   idx(E);
    for (int t = 0; t < T; ++t) {
        const float* lg = logits + static_cast<size_t>(t) * E;
        if (options.gate_function == GateFunction::Softmax) {
            float mx = lg[0];
            for (int e = 0; e < E; ++e) {
                if (!std::isfinite(lg[e]))
                    throw std::invalid_argument("MoE router logits must be finite");
                mx = std::max(mx, lg[e]);
            }
            double sum = 0.0;
            for (int e = 0; e < E; ++e) sum += std::exp(static_cast<double>(lg[e]) - mx);
            const double logZ = static_cast<double>(mx) + std::log(sum);
            for (int e = 0; e < E; ++e) {
                logp[e] = static_cast<double>(lg[e]) - logZ;
                p[e] = std::exp(logp[e]);
            }
        } else {
            for (int e = 0; e < E; ++e) {
                if (!std::isfinite(lg[e]))
                    throw std::invalid_argument("MoE router logits must be finite");
                const double x = lg[e];
                logp[e] = x >= 0.0 ? -std::log1p(std::exp(-x))
                                   : x - std::log1p(std::exp(x));
                p[e] = std::exp(logp[e]);
            }
        }
        for (int e = 0; e < E; ++e) {
            const float bias = options.selection_bias ? options.selection_bias[e] : 0.0f;
            if (!std::isfinite(bias))
                throw std::invalid_argument("MoE selection bias must be finite");
            score[e] = (options.selection_bias ? p[e] + bias : static_cast<double>(lg[e]));
        }
        if (G > 1) {
            // Score each group from p + bias, keep the topk_group best groups and
            // make every other expert ineligible.
            const int per = E / G;
            std::vector<std::pair<double, int>> gs((size_t)G);
            for (int g = 0; g < G; ++g) {
                double best = -INFINITY, second = -INFINITY;
                for (int i = 0; i < per; ++i) {
                    const int e = g * per + i;
                    const double sv = p[e] + (options.selection_bias ? options.selection_bias[e] : 0.0f);
                    if (sv > best) { second = best; best = sv; }
                    else if (sv > second) second = sv;
                }
                gs[(size_t)g] = {options.group_score == GroupScore::Max ? best : best + second, g};
            }
            std::partial_sort(gs.begin(), gs.begin() + options.topk_group, gs.end(),
                              [](const std::pair<double, int>& a, const std::pair<double, int>& b) {
                                  return a.first != b.first ? a.first > b.first : a.second < b.second;
                              });
            std::vector<char> keep((size_t)G, 0);
            for (int j = 0; j < options.topk_group; ++j) keep[(size_t)gs[(size_t)j].second] = 1;
            for (int e = 0; e < E; ++e)
                if (!keep[(size_t)(e / per)]) score[e] = -INFINITY;
        }
        for (int e = 0; e < E; ++e) idx[e] = e;
        std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                          [&](int a, int b) {
                              return score[a] != score[b] ? score[a] > score[b] : a < b;
                          });
        double maxSelectedLogGate = logp[idx[0]];
        for (int j = 1; j < k; ++j)
            maxSelectedLogGate = std::max(maxSelectedLogGate, logp[idx[j]]);
        double normalizedSum = 0.0;
        for (int j = 0; j < k; ++j)
            normalizedSum += std::exp(logp[idx[j]] - maxSelectedLogGate);
        for (int j = 0; j < k; ++j) {
            r.ids[static_cast<size_t>(t) * k + j]   = idx[j];
            const float gate = options.renormalize
                ? static_cast<float>(std::exp(logp[idx[j]] - maxSelectedLogGate) / normalizedSum)
                : static_cast<float>(p[idx[j]]);
            const float scaledGate = options.route_scale * gate;
            if (!std::isfinite(scaledGate))
                throw std::overflow_error("MoE scaled gate is not representable as float");
            r.gates[static_cast<size_t>(t) * k + j] = scaledGate;
        }
    }
    return r;
}

// Backward-compatible router: standard softmax top-k with selected gates
// renormalized to sum to one.
inline Routing moe_route(const float* logits, int T, int E, int k) {
    return moe_route(logits, T, E, k, RoutingOptions{});
}

inline void validate_routing(const Routing& r, int D, int H,
                             const float* Y, const float* X, const float* We) {
    if (r.T <= 0 || r.E <= 0 || r.k <= 0 || r.k > r.E || D <= 0 || H <= 0)
        throw std::invalid_argument("MoE forward requires positive dimensions and 1<=k<=E");
    const size_t routes = static_cast<size_t>(r.T) * static_cast<size_t>(r.k);
    if (r.ids.size() != routes || r.gates.size() != routes)
        throw std::invalid_argument("MoE routing buffers do not match T*k");
    if (!Y || !X || !We)
        throw std::invalid_argument("MoE forward buffers must not be null");
    for (size_t i = 0; i < routes; ++i) {
        if (r.ids[i] < 0 || r.ids[i] >= r.E || !std::isfinite(r.gates[i]))
            throw std::invalid_argument("MoE routing contains an invalid expert or gate");
    }
}

// Naive reference: Y[t] = Σ_{j<k} gate(t,j) · (X[t] · W_e[ids(t,j)]).
// X:[T,D], We:[E,D,H], Y:[T,H], all row-major.
inline void moe_forward_naive(float* Y, const float* X, const float* We,
                              const Routing& r, int D, int H) {
    validate_routing(r, D, H, Y, X, We);
    std::fill(Y, Y + static_cast<size_t>(r.T) * H, 0.0f);
    for (int t = 0; t < r.T; ++t)
        for (int j = 0; j < r.k; ++j) {
            const int   e = r.ids[static_cast<size_t>(t) * r.k + j];
            const float g = r.gates[static_cast<size_t>(t) * r.k + j];
            const float* We_e = We + static_cast<size_t>(e) * D * H;
            const float* xt   = X  + static_cast<size_t>(t) * D;
            for (int h = 0; h < H; ++h) {
                float acc = 0.0f;
                for (int d = 0; d < D; ++d) acc += xt[d] * We_e[static_cast<size_t>(d) * H + h];
                Y[static_cast<size_t>(t) * H + h] += g * acc;
            }
        }
}

// Grouped GEMM: group tokens by expert, one dense GEMM per expert over its
// assigned tokens, then scatter+combine with the gates. Same result as naive,
// but each expert's matmul is dense (the real MoE compute pattern).
inline void moe_forward_grouped(float* Y, const float* X, const float* We,
                                const Routing& r, int D, int H) {
    validate_routing(r, D, H, Y, X, We);
    std::fill(Y, Y + static_cast<size_t>(r.T) * H, 0.0f);
    std::vector<std::vector<std::pair<int, float>>> assign(r.E);  // expert → (token, gate)
    for (int t = 0; t < r.T; ++t)
        for (int j = 0; j < r.k; ++j)
            assign[r.ids[static_cast<size_t>(t) * r.k + j]]
                .emplace_back(t, r.gates[static_cast<size_t>(t) * r.k + j]);

    std::vector<float> buf, out;
    for (int e = 0; e < r.E; ++e) {
        const int ne = static_cast<int>(assign[e].size());
        if (ne == 0) continue;
        buf.assign(static_cast<size_t>(ne) * D, 0.0f);
        for (int i = 0; i < ne; ++i)
            std::memcpy(&buf[static_cast<size_t>(i) * D],
                        &X[static_cast<size_t>(assign[e][i].first) * D],
                        static_cast<size_t>(D) * sizeof(float));
        out.assign(static_cast<size_t>(ne) * H, 0.0f);
        const float* We_e = We + static_cast<size_t>(e) * D * H;
        for (int i = 0; i < ne; ++i)
            for (int h = 0; h < H; ++h) {
                float acc = 0.0f;
                for (int d = 0; d < D; ++d)
                    acc += buf[static_cast<size_t>(i) * D + d] * We_e[static_cast<size_t>(d) * H + h];
                out[static_cast<size_t>(i) * H + h] = acc;
            }
        for (int i = 0; i < ne; ++i) {
            const int   t = assign[e][i].first;
            const float g = assign[e][i].second;
            for (int h = 0; h < H; ++h)
                Y[static_cast<size_t>(t) * H + h] += g * out[static_cast<size_t>(i) * H + h];
        }
    }
}

// Run a grouped SwiGLU FFN for the selected experts. Per-expert gate/up weights
// are [E,D,F], down weights [E,F,D], all row-major. When all three shared
// weights are supplied ([D,F], [D,F], [F,D]), that expert runs for every token
// and its output is added without a router gate. Supplying only part of the
// shared expert is an error.
inline void moe_swiglu_forward_grouped(float* Y, const float* X,
                                       const float* Wgate, const float* Wup,
                                       const float* Wdown, const Routing& r,
                                       int D, int F,
                                       const float* shared_gate = nullptr,
                                       const float* shared_up = nullptr,
                                       const float* shared_down = nullptr) {
    if (r.T <= 0 || r.E <= 0 || r.k <= 0 || r.k > r.E || D <= 0 || F <= 0)
        throw std::invalid_argument("MoE SwiGLU requires positive dimensions and 1<=k<=E");
    const size_t routes = static_cast<size_t>(r.T) * static_cast<size_t>(r.k);
    if (r.ids.size() != routes || r.gates.size() != routes)
        throw std::invalid_argument("MoE routing buffers do not match T*k");
    if (!Y || !X || !Wgate || !Wup || !Wdown)
        throw std::invalid_argument("MoE SwiGLU expert buffers must not be null");
    for (size_t i = 0; i < routes; ++i) {
        if (r.ids[i] < 0 || r.ids[i] >= r.E || !std::isfinite(r.gates[i]))
            throw std::invalid_argument("MoE routing contains an invalid expert or gate");
    }
    const bool hasSharedGate = shared_gate != nullptr;
    const bool hasSharedUp = shared_up != nullptr;
    const bool hasSharedDown = shared_down != nullptr;
    if (hasSharedGate != hasSharedUp || hasSharedGate != hasSharedDown)
        throw std::invalid_argument("shared MoE expert requires gate, up and down weights");

    std::fill(Y, Y + static_cast<size_t>(r.T) * D, 0.0f);
    std::vector<std::vector<std::pair<int, float>>> assign(r.E);
    for (int t = 0; t < r.T; ++t)
        for (int j = 0; j < r.k; ++j) {
            const size_t slot = static_cast<size_t>(t) * r.k + j;
            assign[r.ids[slot]].emplace_back(t, r.gates[slot]);
        }

    std::vector<float> hidden(F);
    auto runExpertToken = [&](const float* x, const float* wg, const float* wu,
                              const float* wd, float* y, float routeGate) {
        for (int f = 0; f < F; ++f) {
            float g = 0.0f, u = 0.0f;
            for (int d = 0; d < D; ++d) {
                g += x[d] * wg[static_cast<size_t>(d) * F + f];
                u += x[d] * wu[static_cast<size_t>(d) * F + f];
            }
            const float silu = g / (1.0f + std::exp(-g));
            hidden[f] = silu * u;
        }
        for (int d = 0; d < D; ++d) {
            float value = 0.0f;
            for (int f = 0; f < F; ++f)
                value += hidden[f] * wd[static_cast<size_t>(f) * D + d];
            y[d] += routeGate * value;
        }
    };

    for (int e = 0; e < r.E; ++e) {
        if (assign[e].empty()) continue;
        const size_t expertOffset = static_cast<size_t>(e) * D * F;
        const float* wg = Wgate + expertOffset;
        const float* wu = Wup + expertOffset;
        const float* wd = Wdown + static_cast<size_t>(e) * F * D;
        for (const auto& [t, routeGate] : assign[e])
            runExpertToken(X + static_cast<size_t>(t) * D, wg, wu, wd,
                           Y + static_cast<size_t>(t) * D, routeGate);
    }

    if (hasSharedGate) {
        for (int t = 0; t < r.T; ++t)
            runExpertToken(X + static_cast<size_t>(t) * D, shared_gate, shared_up,
                           shared_down, Y + static_cast<size_t>(t) * D, 1.0f);
    }
}

} // namespace moe
} // namespace vgre

#endif // VGRE_CORE_MOE_H
