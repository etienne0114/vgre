// VGRE-LM — see include/vgre/xla/model.h.

#include "vgre/xla/model.h"
#include "vgre/xla/intree_gemm.h"
#include "vgre/xla/ternary_gemm.h"
#include "vgre/xla/w8a8_gemm.h"
#include "vgre/xla/half.h"
#include "vgre/common/cpu_features.h"
#include "vgre/xla/thread_pool.h"
#include "vgre/core/moe.h"
#include "vgre/xla/moe_gpu.h"
#include "vgre/core/kv_quant.h"   // shared symmetric-absmax KV codec (also used by the paged serving cache)

#include <algorithm>
#include <atomic>
#include <mutex>
#include <cmath>
#include <cstring>
#include <random>
#include <stdexcept>

// AVX2 int8→fp32 accumulate for the batched int8 prefill, dispatched at runtime
// via vgre::cpu::supports (scalar fallback everywhere else). Same pattern as
// src/xla/gemm/ternary_gemm.cpp.
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#  include <immintrin.h>
#  define VGRE_TX_AVX2 1
#endif
#if defined(__aarch64__) || defined(_M_ARM64)   // NEON is mandatory on AArch64
#  include <arm_neon.h>
#  define VGRE_TX_NEON 1
#endif

namespace vgre {
namespace xla {
namespace moe_gpu {
namespace {
Runner& runnerSlot() { static Runner r; return r; }
}  // namespace
void register_runner(const Runner& r) { runnerSlot() = r; }
const Runner* runner() {
    const Runner& r = runnerSlot();
    return r.available && r.run ? &r : nullptr;
}
}  // namespace moe_gpu
namespace model {

using namespace vgre::xla::autograd;

namespace {
// Xavier/Kaiming-ish init: N(0, std) with std scaled to fan-in.
//
// Counter-based and parallel: element e of a tensor gets its value from a hash
// of (tensor seed, e) — splitmix64 → two uniforms → Box–Muller — so tensors are
// filled in parallel chunks with a result independent of the thread count.
// (Drawing 134M std::normal_distribution samples serially took ~25 s for a
// 100M-parameter model, a cost paid even before a checkpoint overwrites it.)
inline uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}
Var initParam(std::vector<int64_t> shape, float std_dev, std::mt19937& rng,
              std::vector<Var>& sink) {
    Var p = make(shape, /*requires_grad=*/true);
    const uint64_t tensorSeed = ((uint64_t)rng() << 32) ^ (uint64_t)rng();
    float* out = p->data.data();
    const int64_t n = (int64_t)p->data.size();
    const int64_t pairs = (n + 1) / 2;
    constexpr int64_t kChunk = 1 << 15;                 // pairs per task
    auto fill = [&](int64_t c) {
        const int64_t lo = c * kChunk, hi = std::min(pairs, lo + kChunk);
        for (int64_t i = lo; i < hi; ++i) {
            const uint64_t r = splitmix64(tensorSeed ^ splitmix64((uint64_t)i));
            // two 32-bit uniforms in (0, 1]
            const double u1 = ((double)(uint32_t)(r >> 32) + 1.0) * (1.0 / 4294967296.0);
            const double u2 = (double)(uint32_t)r * (1.0 / 4294967296.0);
            const double rad = std::sqrt(-2.0 * std::log(u1)) * (double)std_dev;
            const double th = 6.283185307179586 * u2;
            out[2 * i] = (float)(rad * std::cos(th));
            if (2 * i + 1 < n) out[2 * i + 1] = (float)(rad * std::sin(th));
        }
    };
    const int64_t chunks = (pairs + kChunk - 1) / kChunk;
    auto& pool = vgre::xla::ThreadPool::global();
    if (chunks > 1 && pool.concurrency() > 1) pool.parallelFor(chunks, 1, fill);
    else for (int64_t c = 0; c < chunks; ++c) fill(c);
    sink.push_back(p);
    return p;
}
Var initOnes(int64_t d, std::vector<Var>& sink) {
    Var p = make({d}, std::vector<float>((size_t)d, 1.0f), /*requires_grad=*/true);
    sink.push_back(p);
    return p;
}
void validateRope(const Config& c) {
    const int rd = c.rotary_dim();
    if (c.rope_dim < 0 || rd % 2 != 0 || rd > c.head_dim())
        throw std::invalid_argument("rope_dim must be even and at most head_dim");
    if (c.global_rope_dim < 0 || c.global_rope_dim % 2 != 0 ||
        (c.global_rope_dim > 0 && (c.global_rope_dim > (c.global_head_dim > 0 ? c.global_head_dim : c.head_dim()) ||
                                   !c.rope_freq_factors.empty())))
        throw std::invalid_argument("global_rope_dim must be even, at most the global head size, and not combined "
                                    "with per-frequency RoPE factors");
    if (!c.rope_freq_factors.empty() && (int)c.rope_freq_factors.size() != rd / 2)
        throw std::invalid_argument("rope_freq_factors must have rope_dim/2 entries");
    for (float f : c.rope_freq_factors)
        if (!std::isfinite(f) || f <= 0.0f) throw std::invalid_argument("RoPE frequency factors must be finite and positive");
    if (!std::isfinite(c.rope_attn_factor) || c.rope_attn_factor < 0.0f)
        throw std::invalid_argument("rope_attn_factor must be finite and non-negative");
}
}  // namespace

// Parameters of one decoder block built like trunk layer `li` (appended to params_).
void GPT::initLayer(Layer& L, int li, std::mt19937& rng) {
    const int D = cfg_.d_model;
    const float s_attn = 1.0f / std::sqrt((float)D);
    const float s_ff   = 1.0f / std::sqrt((float)D);
    const int FE = cfg_.moe_ff();
    const float s_eproj = 1.0f / std::sqrt((float)FE);
    const int F = cfg_.layer_ff(li);
    const int KVD = cfg_.kv_dim_of(li);     // == D for MHA; smaller for GQA
    const int QD = cfg_.q_dim_of(li);       // == D unless the head size is decoupled
    const int HD = cfg_.head_dim_of(li);
    const float s_proj = 1.0f / std::sqrt((float)std::max(F, 1));
    const char mixer = cfg_.mixer_of(li);
    if (mixer != '-') L.ln1_g = initOnes(D, params_);
    if (mixer == 'm' || mixer == 'g' || mixer == 'h') { // Mamba-2 / Gated DeltaNet mixer
        const int Hs = cfg_.ssm_heads, In = cfg_.ssm_inner(), Cd = cfg_.ssm_conv_dim();
        L.ssm_in.w = initParam({D, cfg_.ssm_in_dim()}, s_attn, rng, params_);
        L.ssm_conv_w = initParam({Cd, cfg_.ssm_conv}, 1.0f / std::sqrt((float)cfg_.ssm_conv), rng, params_);
        if (cfg_.ssm_conv_bias) {
            L.ssm_conv_b = make({Cd}, std::vector<float>((size_t)Cd, 0.0f), true); params_.push_back(L.ssm_conv_b);
        }
        // Mamba-2 initialization: dt in [1e-3, 0.1] log-uniformly (dt_bias its
        // inverse softplus), A = -[1..H], D = 1.
        std::vector<float> dtb((size_t)Hs), alog((size_t)Hs);
        std::uniform_real_distribution<float> ud(0.0f, 1.0f);
        for (int h = 0; h < Hs; ++h) {
            const float dt = std::exp(ud(rng) * (std::log(0.1f) - std::log(1e-3f)) + std::log(1e-3f));
            dtb[(size_t)h] = dt + std::log(-std::expm1(-dt));
            alog[(size_t)h] = std::log((float)(h + 1));
        }
        if (mixer == 'g' && cfg_.ssm_kda) {
            // Kimi Delta Attention: low-rank decay (f_b) and output-gate (g_b)
            // up-projections; the decay bias is per channel.
            const int Rk = cfg_.ssm_head_dim;
            L.ssm_x.w = initParam({Rk, In}, 1.0f / std::sqrt((float)Rk), rng, params_);
            L.ssm_dt.w = initParam({Rk, In}, 1.0f / std::sqrt((float)Rk), rng, params_);
            std::vector<float> chan((size_t)In);
            for (int i = 0; i < In; ++i) chan[(size_t)i] = dtb[(size_t)(i / cfg_.ssm_head_dim)];
            dtb = std::move(chan);
        }
        L.ssm_dt_bias = make({(int64_t)dtb.size()}, dtb, true); params_.push_back(L.ssm_dt_bias);
        L.ssm_A_log = make({Hs}, alog, true); params_.push_back(L.ssm_A_log);
        if (mixer != 'g') {
            L.ssm_D = initOnes(Hs, params_);
            if (cfg_.ssm_norm_mode != 1) L.ssm_norm_g = initOnes(In, params_);
        } else {
            L.ssm_norm_g = initOnes(cfg_.ssm_head_dim, params_);   // shared by every head
        }
        L.ssm_out.w = initParam({In, D}, 1.0f / std::sqrt((float)In), rng, params_);
    } else if (mixer == 's') {          // Mamba-1 selective SSM
        const int In = cfg_.ssm_inner(), N = cfg_.ssm_state, R = cfg_.ssm_dt_rank;
        L.ssm_in.w = initParam({D, 2 * In}, s_attn, rng, params_);
        L.ssm_conv_w = initParam({In, cfg_.ssm_conv}, 1.0f / std::sqrt((float)cfg_.ssm_conv), rng, params_);
        if (cfg_.ssm_conv_bias) {
            L.ssm_conv_b = make({In}, std::vector<float>((size_t)In, 0.0f), true); params_.push_back(L.ssm_conv_b);
        }
        L.ssm_x.w = initParam({In, R + 2 * N}, 1.0f / std::sqrt((float)In), rng, params_);
        L.ssm_dt.w = initParam({R, In}, 1.0f / std::sqrt((float)R), rng, params_);
        // Mamba initialization: dt in [1e-3, 0.1] log-uniformly (the dt bias is its
        // inverse softplus), A = -[1..N] per channel, D = 1.
        std::vector<float> dtb((size_t)In), alog((size_t)In * N);
        std::uniform_real_distribution<float> ud(0.0f, 1.0f);
        for (int i = 0; i < In; ++i) {
            const float dt = std::exp(ud(rng) * (std::log(0.1f) - std::log(1e-3f)) + std::log(1e-3f));
            dtb[(size_t)i] = dt + std::log(-std::expm1(-dt));
            for (int n = 0; n < N; ++n) alog[(size_t)i * N + n] = std::log((float)(n + 1));
        }
        L.ssm_dt_bias = make({In}, dtb, true); params_.push_back(L.ssm_dt_bias);
        L.ssm_A_log = make({In, N}, alog, true); params_.push_back(L.ssm_A_log);
        L.ssm_D = initOnes(In, params_);
        if (cfg_.ssm_bcdt_norm == 1) {
            L.ssm_dt_norm_g = initOnes(R, params_);
            L.ssm_b_norm_g = initOnes(N, params_);
            L.ssm_c_norm_g = initOnes(N, params_);
        }
        L.ssm_out.w = initParam({In, D}, 1.0f / std::sqrt((float)In), rng, params_);
    } else if (mixer == '-') {
    }
    if (cfg_.attn_layer(li)) {
    if (cfg_.mla()) {                          // DeepSeek multi-head latent attention
        const int H = cfg_.n_head, R = cfg_.kv_lora_rank;
        int qin = D;
        if (cfg_.q_lora_rank > 0) {
            L.q_a.w = initParam({D, cfg_.q_lora_rank}, s_attn, rng, params_);
            L.q_a_norm_g = initOnes(cfg_.q_lora_rank, params_);
            qin = cfg_.q_lora_rank;
        }
        L.Wq = initParam({qin, QD}, 1.0f / std::sqrt((float)qin), rng, params_);
        L.kv_a.w = initParam({D, R}, s_attn, rng, params_);
        L.kv_a_norm_g = initOnes(R, params_);
        L.k_pe.w = initParam({D, cfg_.qk_rope_dim}, s_attn, rng, params_);
        L.W_uk = initParam({R, (int64_t)H * cfg_.qk_nope_dim}, 1.0f / std::sqrt((float)R), rng, params_);
        L.W_uv = initParam({R, (int64_t)H * cfg_.v_head_dim}, 1.0f / std::sqrt((float)R), rng, params_);
        L.Wo = initParam({cfg_.o_dim(), D}, 1.0f / std::sqrt((float)cfg_.o_dim()), rng, params_);
    } else {
    L.Wq    = initParam({D, QD},  s_attn, rng, params_);
    if (!cfg_.kv_shared(li)) {                             // KV-sharing layers reuse another's K/V
        L.Wk = initParam({D, KVD}, s_attn, rng, params_);  // GQA: fewer KV heads
        if (!cfg_.k_eq_v(li)) L.Wv = initParam({D, KVD}, s_attn, rng, params_);
    }
    L.Wo    = initParam({QD, D},  s_attn, rng, params_);
    if (cfg_.attn_out_gate) L.attn_gate.w = initParam({D, QD}, s_attn, rng, params_);
    }
    }
    if (cfg_.layer_scalar)              // Gemma 4 per-layer output scale (loaded, not trained)
        L.layer_scalar = make({1}, std::vector<float>(1, 1.0f), false);
    if (cfg_.attn_bias && cfg_.attn_layer(li)) {                  // Q/K/V biases (Qwen2), zero-init
        L.bq = make({QD},  std::vector<float>((size_t)QD, 0.0f), true); params_.push_back(L.bq);
        L.bk = make({KVD}, std::vector<float>((size_t)KVD, 0.0f), true); params_.push_back(L.bk);
        L.bv = make({KVD}, std::vector<float>((size_t)KVD, 0.0f), true); params_.push_back(L.bv);
    }
    if (cfg_.ffn_of(li) != '-') L.ln2_g = initOnes(D, params_);
    if (cfg_.sandwich_norm) {           // Gemma 2/3 post-attention / post-FFN gains
        L.post_attn_g = initOnes(D, params_);
        L.post_ffn_g  = initOnes(D, params_);
    }
    if (cfg_.qk_norm && cfg_.attn_layer(li)) { // Gemma 3 / Qwen3 per-head q/k norm gains
        L.q_norm_g = initOnes(HD, params_);
        if (!cfg_.kv_shared(li)) L.k_norm_g = initOnes(HD, params_);
    }
    if (F > 0) {                        // dense FFN, or the MoE shared expert
        if (!cfg_.ffn_relu2) L.Wgate = initParam({D, F}, s_ff, rng, params_);
        L.Wup   = initParam({D, F}, s_ff, rng, params_);
        L.Wdown = initParam({F, D}, s_proj, rng, params_);
    }
    if (cfg_.moe_layer(li)) {
        L.router = initParam({D, cfg_.n_expert}, s_ff, rng, params_);
        if (cfg_.moe_selection_bias)    // not a gradient-trained parameter
            L.router_bias = make({cfg_.n_expert}, std::vector<float>((size_t)cfg_.n_expert, 0.0f), false);
        if (cfg_.shared_expert_gate) L.shexp_gate = initParam({D, 1}, s_ff, rng, params_);
        if (cfg_.moe_parallel_dense) {  // Gemma 4 MoE block
            L.router_scale = initOnes(D, params_);
            L.expert_scale = initOnes(cfg_.n_expert, params_);
            L.pre_ffn2_g = initOnes(D, params_);
            L.post_ffn1_g = initOnes(D, params_);
            L.post_ffn2_g = initOnes(D, params_);
        }
        const int ED = cfg_.moe_latent > 0 ? cfg_.moe_latent : D;   // experts' width
        if (cfg_.moe_latent > 0) {
            L.moe_lat_in.w = initParam({D, ED}, s_ff, rng, params_);
            L.moe_lat_out.w = initParam({ED, D}, 1.0f / std::sqrt((float)ED), rng, params_);
        }
        L.experts.resize((size_t)cfg_.n_expert);
        for (auto& E : L.experts) {
            const float s_ein = 1.0f / std::sqrt((float)ED);
            if (!cfg_.ffn_relu2) E.gate.w = initParam({ED, FE}, s_ein, rng, params_);
            E.up.w   = initParam({ED, FE}, s_ein, rng, params_);
            E.down.w = initParam({FE, ED}, s_eproj, rng, params_);
        }
    }
    if (cfg_.sub_norm) {                // BitNet SubLN gains (ones = identity)
        L.attn_sub_g = initOnes(QD, params_);
        L.ffn_sub_g  = initOnes(F, params_);
    }
    if (cfg_.ple_dim > 0) {             // per-layer embedding block
        const int Pl = cfg_.ple_dim;
        L.ple_gate.w = initParam({D, Pl}, s_ff, rng, params_);
        L.ple_out.w  = initParam({Pl, D}, 1.0f / std::sqrt((float)Pl), rng, params_);
        L.ple_post_g = initOnes(D, params_);
    }
}

// GPU expert backend state. Shared by copies of a model; the counters are
// updated under the mutex, which also serialises the GPU launches.
struct GPT::ExpertGpu {
    std::atomic<bool> on{false};
    std::atomic<long long> batchFloats{1LL << 26};
    mutable std::mutex mu;
    ExpertGpuStats stats;
};

GPT::GPT(const Config& cfg, uint32_t seed) : cfg_(cfg), egpu_(std::make_shared<ExpertGpu>()) {
    if (cfg_.vocab <= 0 || cfg_.n_layer <= 0 || cfg_.d_model <= 0 ||
        cfg_.n_head <= 0 || cfg_.max_seq <= 0)
        throw std::invalid_argument("GPT dimensions and vocabulary must be positive");
    if (cfg_.head_dim_override <= 0 && cfg_.d_model % cfg_.n_head != 0)
        throw std::invalid_argument("GPT: d_model must be divisible by n_head (or set head_dim_override)");
    {
        const auto badChars = [](const std::string& sched, const char* ok) {
            return sched.find_first_not_of(ok) != std::string::npos;
        };
        const bool hybrid = !cfg_.layer_mixers.empty() || !cfg_.layer_ffns.empty();
        const int recurrentKinds = (cfg_.layer_mixers.find_first_of("mh") != std::string::npos) + (int)cfg_.gdn() +
                                   (int)cfg_.mamba1();
        if ((!cfg_.layer_mixers.empty() && ((int)cfg_.layer_mixers.size() != cfg_.n_layer || badChars(cfg_.layer_mixers, "amgsh-") ||
                                            recurrentKinds > 1)) ||
            (!cfg_.layer_ffns.empty() && ((int)cfg_.layer_ffns.size() != cfg_.n_layer || badChars(cfg_.layer_ffns, "fe-") ||
                                          (cfg_.layer_ffns.find('e') != std::string::npos) != cfg_.moe() ||
                                          cfg_.moe_layer_start != 0 || cfg_.moe_layer_step != 1)) ||
            (hybrid && (cfg_.kv_shared_layers > 0 || cfg_.sub_norm || cfg_.ple_dim > 0 || cfg_.moe_parallel_dense)))
            throw std::invalid_argument("GPT: invalid layer schedule (layer_mixers: one of 'a', 'm', 'g', 's', 'h', '-' "
                                        "per layer, one recurrent kind (Mamba-2 'm'/'h', 'g' or 's') per model; "
                                        "layer_ffns: one of 'f', 'e', '-' per layer, 'e' exactly when there are experts, "
                                        "no moe_layer_start/step; not combined with KV sharing, SubLN, "
                                        "per-layer embeddings or the Gemma 4 MoE block)");
        if (cfg_.has_ssm() && (cfg_.ssm_heads <= 0 || cfg_.ssm_head_dim <= 0 || cfg_.ssm_state <= 0 ||
                               cfg_.ssm_groups < 1 || cfg_.ssm_heads % cfg_.ssm_groups != 0 || cfg_.ssm_conv < 1 ||
                               cfg_.ssm_norm_groups < 1 || cfg_.ssm_inner() % cfg_.ssm_norm_groups != 0))
            throw std::invalid_argument("GPT: invalid Mamba-2 / Gated DeltaNet geometry (positive heads, head size "
                                        "and state size; ssm_groups divides the heads; ssm_norm_groups divides the "
                                        "inner width)");
        if (cfg_.mamba1() && (cfg_.ssm_head_dim != 1 || cfg_.ssm_groups != 1 || cfg_.ssm_dt_rank <= 0 ||
                              cfg_.ssm_bcdt_norm < 0 || cfg_.ssm_bcdt_norm > 2 || cfg_.ssm_bcdt_eps < 0.0f))
            throw std::invalid_argument("GPT: invalid Mamba-1 geometry (ssm_heads = inner width, ssm_head_dim = 1, "
                                        "ssm_groups = 1, ssm_dt_rank > 0, ssm_bcdt_norm 0/1/2)");
        if (cfg_.ssm_kda && (!cfg_.gdn() || cfg_.ssm_groups != cfg_.ssm_heads || cfg_.ssm_state != cfg_.ssm_head_dim ||
                             cfg_.ssm_conv_bias))
            throw std::invalid_argument("GPT: ssm_kda (Kimi Delta Attention) needs Gated DeltaNet ('g') layers, one key "
                                        "head per value head (ssm_groups = ssm_heads), ssm_state = ssm_head_dim and "
                                        "no convolution bias");
        if (!cfg_.mamba1() && (cfg_.ssm_dt_rank != 0 || cfg_.ssm_bcdt_norm != 0))
            throw std::invalid_argument("GPT: ssm_dt_rank / ssm_bcdt_norm apply only to Mamba-1 ('s') layers");
        if (cfg_.ssm_norm_mode < 0 || cfg_.ssm_norm_mode > 2 ||
            (cfg_.ssm_norm_mode != 0 && cfg_.layer_mixers.find_first_of("mh") == std::string::npos))
            throw std::invalid_argument("GPT: ssm_norm_mode is 0, 1 or 2 and applies only to Mamba-2 ('m'/'h') layers");
        if (cfg_.attn_out_gate && cfg_.mla())
            throw std::invalid_argument("GPT: the attention output gate is not combined with latent attention");
        if (cfg_.ffn_relu2 && (cfg_.gelu_ffn || cfg_.sub_norm || cfg_.moe_parallel_dense || cfg_.moe_gate_input))
            throw std::invalid_argument("GPT: the relu² FFN is not combined with GeGLU, SubLN, the Gemma 4 MoE block "
                                        "or input-gated experts");
    }
    if (cfg_.head_dim_override < 0 || cfg_.sliding_pattern < 0 || cfg_.attn_scale < 0.0f ||
        cfg_.attn_softcap < 0.0f || cfg_.final_softcap < 0.0f || cfg_.rope_local_base < 0.0f ||
        cfg_.rope_linear_factor < 0.0f || !std::isfinite(cfg_.attn_scale) || !std::isfinite(cfg_.attn_softcap) ||
        !std::isfinite(cfg_.final_softcap) || !std::isfinite(cfg_.rope_local_base) || !std::isfinite(cfg_.rope_linear_factor))
        throw std::invalid_argument("GPT: invalid Gemma-family option");
    if (!(cfg_.embed_mult >= 0.0f) || !(cfg_.residual_mult >= 0.0f) || !(cfg_.logits_scaling >= 0.0f) ||
        !std::isfinite(cfg_.embed_mult) || !std::isfinite(cfg_.residual_mult) || !std::isfinite(cfg_.logits_scaling))
        throw std::invalid_argument("GPT: embed_mult, residual_mult and logits_scaling must be finite and >= 0");
    if (cfg_.head_dim() % 2 != 0)
        throw std::invalid_argument("GPT: head_dim must be even (RoPE)");
    validateRope(cfg_);
    if (cfg_.n_expert < 0 || cfg_.expert_ff < 0 || cfg_.shared_ff < 0 ||
        (cfg_.moe() && (cfg_.n_expert_used < 1 || cfg_.n_expert_used > cfg_.n_expert)) ||
        (!cfg_.moe() && (cfg_.n_expert_used != 0 || cfg_.shared_ff != 0 || cfg_.shared_expert_gate)) ||
        (cfg_.shared_expert_gate && cfg_.shared_ff == 0))
        throw std::invalid_argument("GPT: invalid mixture-of-experts configuration "
                                    "(needs 1 <= n_expert_used <= n_expert; a shared-expert gate needs shared_ff)");
    if (cfg_.moe_latent < 0 || (cfg_.moe_latent > 0 && (!cfg_.moe() || cfg_.moe_gate_input || cfg_.moe_parallel_dense)))
        throw std::invalid_argument("GPT: moe_latent needs experts and is not combined with input-gated experts or "
                                    "the Gemma 4 MoE block");
    if (cfg_.moe() && cfg_.sub_norm)
        throw std::invalid_argument("GPT: BitNet SubLN is not defined for mixture-of-experts layers");
    if (!std::isfinite(cfg_.moe_route_scale) || cfg_.moe_route_scale <= 0.0f || cfg_.moe_n_group < 1 ||
        cfg_.moe_layer_start < 0 || cfg_.moe_layer_start > cfg_.n_layer ||
        (cfg_.moe_n_group > 1 && (!cfg_.moe() || cfg_.n_expert % cfg_.moe_n_group != 0 || cfg_.moe_topk_group < 1 ||
                                  cfg_.moe_topk_group > cfg_.moe_n_group ||
                                  cfg_.n_expert_used > cfg_.moe_topk_group * (cfg_.n_expert / cfg_.moe_n_group))) ||
        (!cfg_.moe() && (cfg_.moe_selection_bias || cfg_.moe_sigmoid || cfg_.moe_layer_start != 0)))
        throw std::invalid_argument("GPT: invalid expert routing (route scale > 0; n_group must divide n_expert "
                                    "with 1 <= topk_group <= n_group and enough eligible experts; "
                                    "moe_layer_start within the layers)");
    if (cfg_.q_lora_rank < 0 || cfg_.kv_lora_rank < 0 ||
        (cfg_.mla() && (cfg_.qk_nope_dim <= 0 || cfg_.qk_rope_dim <= 0 || cfg_.qk_rope_dim % 2 != 0 ||
                        cfg_.v_head_dim <= 0 || cfg_.attn_bias || cfg_.qk_norm || cfg_.sub_norm ||
                        cfg_.kv_heads() != cfg_.n_head || cfg_.rope_dim != 0 || cfg_.head_dim_override != 0)) ||
        (!cfg_.mla() && (cfg_.q_lora_rank || cfg_.qk_nope_dim || cfg_.qk_rope_dim || cfg_.v_head_dim)))
        throw std::invalid_argument("GPT: invalid latent-attention configuration (kv_lora_rank > 0 needs an even "
                                    "qk_rope_dim and v_head_dim > 0, full heads, and no attention bias, QK-norm, "
                                    "SubLN, rope_dim or head_dim override)");
    if (cfg_.moe_layer_step < 1 || (cfg_.moe_gate_input && !cfg_.moe()) || (cfg_.moe() && cfg_.first_moe_layer() == cfg_.n_layer))
        throw std::invalid_argument("GPT: invalid MoE layer layout (moe_layer_step >= 1, at least one MoE layer; "
                                    "moe_gate_input needs experts)");
    if (cfg_.nope_interval < 0 || cfg_.attn_chunk < 0 || cfg_.attn_temp_scale < 0.0f ||
        !std::isfinite(cfg_.attn_temp_scale) || !std::isfinite(cfg_.attn_temp_floor) || cfg_.attn_temp_floor <= 0.0f ||
        (cfg_.attn_chunk > 0 && cfg_.sliding_window > 0) || (cfg_.qk_l2_norm && cfg_.qk_norm) ||
        (cfg_.mla() && (cfg_.attn_chunk || cfg_.qk_l2_norm || cfg_.attn_temp_scale > 0.0f)))
        throw std::invalid_argument("GPT: invalid NoPE / chunked-attention configuration (non-negative sizes, a "
                                    "positive temperature floor; not combined with a sliding window, weighted "
                                    "QK-norm or latent attention)");
    if (cfg_.global_head_dim < 0 || cfg_.global_head_dim % 2 != 0 || cfg_.global_kv_heads < 0 ||
        (cfg_.global_kv_heads > 0 && (cfg_.global_kv_heads > cfg_.n_head || cfg_.n_head % cfg_.global_kv_heads != 0)) ||
        cfg_.kv_shared_layers < 0 || cfg_.kv_shared_layers >= cfg_.n_layer ||
        (cfg_.shared_double_ff && cfg_.kv_shared_layers == 0) ||
        ((cfg_.global_head_dim || cfg_.global_kv_heads || cfg_.global_k_eq_v || cfg_.global_rope_dim ||
          cfg_.kv_shared_layers || cfg_.v_norm || cfg_.layer_scalar) &&
         (cfg_.mla() || cfg_.attn_bias || cfg_.sub_norm)))
        throw std::invalid_argument("GPT: invalid Gemma 4 attention layout (even global head size; global KV heads "
                                    "divide n_head; fewer shared-KV layers than layers; not combined with latent "
                                    "attention, attention bias or SubLN)");
    if (cfg_.moe_parallel_dense && (!cfg_.moe() || cfg_.shared_ff <= 0 || cfg_.shared_expert_gate ||
                                    cfg_.moe_gate_input || !cfg_.sandwich_norm))
        throw std::invalid_argument("GPT: the Gemma 4 MoE block needs experts, a dense MLP width (shared_ff) and "
                                    "sandwich norms, without a shared-expert gate or input gating");
    if (cfg_.ple_dim < 0 || (cfg_.ple_dim > 0 && (cfg_.mla() || cfg_.sub_norm)))
        throw std::invalid_argument("GPT: per-layer embeddings need ple_dim > 0 and are not combined with latent "
                                    "attention or SubLN");
    for (int l = cfg_.n_layer - cfg_.kv_shared_layers; cfg_.kv_shared_layers > 0 && l < cfg_.n_layer; ++l)
        if (!cfg_.kv_shared(l))
            throw std::invalid_argument("GPT: KV-sharing layer " + std::to_string(l) +
                                        " has no earlier layer of the same kind to share with");
    if (cfg_.n_kv_head < 0 || cfg_.kv_heads() > cfg_.n_head ||
        cfg_.n_head % cfg_.kv_heads() != 0)
        throw std::invalid_argument("GPT: n_kv_head must divide n_head and not exceed it");
    if (!std::isfinite(cfg_.rope_base) || cfg_.rope_base <= 0.0f ||
        !std::isfinite(cfg_.norm_eps) || cfg_.norm_eps <= 0.0f ||
        !std::isfinite(cfg_.dropout) || cfg_.dropout < 0.0f || cfg_.dropout >= 1.0f)
        throw std::invalid_argument("GPT RoPE, normalization, and dropout settings are invalid");

    if (cfg_.mtp_layers < 0 || !std::isfinite(cfg_.mtp_loss_weight) || cfg_.mtp_loss_weight < 0.0f)
        throw std::invalid_argument("GPT: mtp_layers and mtp_loss_weight must be >= 0");
    if (cfg_.mtp_layers > 0) {
        const int ref = cfg_.mtp_ref_layer();
        if (ref < 0 || cfg_.kv_shared_layers > 0 || cfg_.ple_dim > 0 || cfg_.layer_scalar ||
            (cfg_.attn_chunk > 0 && cfg_.rope_layer(ref)) || (cfg_.attn_temp_scale > 0.0f && !cfg_.rope_layer(ref)))
            throw std::invalid_argument("GPT: multi-token prediction needs an attention ('a') layer to copy and is not "
                                        "combined with KV sharing, per-layer embeddings, layer scalars, chunked "
                                        "attention or NoPE temperature scaling on that layer");
    }

    if (cfg_.recur_layers < 0 || cfg_.recur_steps < 1 ||
        (cfg_.recur_layers > 0 && (cfg_.recur_start < 0 || cfg_.recur_start + cfg_.recur_layers > cfg_.n_layer)))
        throw std::invalid_argument("GPT: invalid recurrent block (recur_layers >= 0 within the layers, recur_steps >= 1)");
    if (cfg_.recur_layers > 0) {
        if (cfg_.kv_shared_layers > 0 || cfg_.ple_dim > 0)
            throw std::invalid_argument("GPT: a recurrent block is not combined with KV sharing or per-layer embeddings");
        for (int l = cfg_.recur_start; l < cfg_.recur_start + cfg_.recur_layers; ++l)
            if (cfg_.ssm_layer(l))
                throw std::invalid_argument("GPT: recurrent-block layers are attention or FFN-only layers (layer " +
                                            std::to_string(l) + " carries a recurrent state)");
    }

    std::mt19937 rng(seed);
    const int D = cfg_.d_model, V = cfg_.vocab;
    const float s_ff   = 1.0f / std::sqrt((float)D);

    tok_emb_ = initParam({V, D}, 0.02f, rng, params_);
    layers_.resize(cfg_.n_layer);
    for (int li = 0; li < cfg_.n_layer; ++li) initLayer(layers_[(size_t)li], li, rng);
    if (cfg_.ple_dim > 0) {
        const int64_t LP = (int64_t)cfg_.n_layer * cfg_.ple_dim;
        ple_emb_.w  = initParam({V, LP}, 0.02f, rng, params_);
        ple_proj_.w = initParam({D, LP}, s_ff, rng, params_);
        ple_norm_g_ = initOnes(cfg_.ple_dim, params_);
    }
    final_g_ = initOnes(D, params_);
    // Weight tying: reuse the token embedding [V,D] as the output projection
    // (logits = x · tok_embᵀ) instead of a separate lm_head [D,V]. Saves V*D
    // parameters. lm_head_ stays null in that case.
    if (!cfg_.tie_embeddings)
        lm_head_ = initParam({D, V}, 0.02f, rng, params_);
    // Multi-token-prediction modules (after every trunk parameter, so the trunk's
    // initialization does not depend on them).
    mtp_.resize((size_t)cfg_.mtp_layers);
    for (auto& M : mtp_) {
        M.enorm_g = initOnes(D, params_);
        M.hnorm_g = initOnes(D, params_);
        M.eh.w = initParam({2 * D, D}, 1.0f / std::sqrt((float)(2 * D)), rng, params_);
        initLayer(M.block, cfg_.mtp_ref_layer(), rng);
        M.head_norm_g = initOnes(D, params_);
    }
}

void GPT::set_recur_steps(int steps) {
    if (!cfg_.recurrent_depth() || steps < 1)
        throw std::invalid_argument("set_recur_steps needs a recurrent block and steps >= 1");
    cfg_.recur_steps = steps;
}

std::vector<GPT::Layer*> GPT::allLayers() {
    std::vector<Layer*> v;
    for (auto& L : layers_) v.push_back(&L);
    for (auto& M : mtp_) v.push_back(&M.block);
    return v;
}

void GPT::set_rope_norm(float rope_base, float norm_eps) {
    if (!std::isfinite(rope_base) || rope_base <= 0.0f ||
        !std::isfinite(norm_eps) || norm_eps <= 0.0f)
        throw std::invalid_argument("RoPE base and normalization epsilon must be finite and positive");
    cfg_.rope_base = rope_base;
    cfg_.norm_eps = norm_eps;
}

void GPT::set_sliding_window(int window) {
    if (window < 0) throw std::invalid_argument("sliding window cannot be negative");
    if ((window > 0) != (cfg_.sliding_window > 0) &&
        (cfg_.global_head_dim || cfg_.global_kv_heads || cfg_.global_k_eq_v || cfg_.global_rope_dim || cfg_.kv_shared_layers))
        throw std::invalid_argument("set_sliding_window: this model's sliding and global layers differ in shape; "
                                    "the window can change but not be switched on or off");
    cfg_.sliding_window = window;
}


std::vector<float> Config::rope_inv_freq(int l) const {
    const int rd = rotary_dim_of(l);
    // Gemma 4 "proportional" RoPE: the global layers' frequencies are those of a
    // full-head rotation, of which only the first global_rope_dim/2 pairs turn.
    const int denom = global_rope_dim > 0 && global_layer(l) ? head_dim_of(l) : rd;
    const bool local = window_of(l) > 0 && rope_local_base > 0.0f;
    const float base = local ? rope_local_base : rope_base;
    const float posScale = (!local && rope_linear_factor > 0.0f) ? 1.0f / rope_linear_factor : 1.0f;
    std::vector<float> inv((size_t)rd / 2);
    for (int i = 0; i < rd / 2; ++i) {
        float f = std::pow(base, -2.0f * (float)i / (float)denom) * posScale;
        if (!local && !rope_freq_factors.empty()) f /= rope_freq_factors[(size_t)i];
        inv[(size_t)i] = f;
    }
    return inv;
}

void apply_rope_scaling(Config& c, const RopeScaling& rs) {
    const int rd = c.rotary_dim(), half = rd / 2;
    c.rope_linear_factor = 0.0f;
    c.rope_freq_factors.clear();
    c.rope_attn_factor = 0.0f;
    const std::string& t = rs.type;
    if (t.empty() || t == "default" || t == "none") return;
    if (!std::isfinite(rs.factor) || rs.factor <= 0.0f) throw std::invalid_argument("RoPE scaling factor must be positive");
    if (t == "linear") {
        c.rope_linear_factor = rs.factor;
        return;
    }
    const double pi = 3.14159265358979323846;
    if (t == "llama3") {
        if (rs.original_ctx <= 0 || rs.high_freq_factor == rs.low_freq_factor)
            throw std::invalid_argument("llama3 RoPE scaling needs original_ctx and distinct low/high frequency factors");
        const double lowWl = rs.original_ctx / (double)rs.low_freq_factor;
        const double highWl = rs.original_ctx / (double)rs.high_freq_factor;
        c.rope_freq_factors.resize((size_t)half);
        for (int i = 0; i < half; ++i) {
            const double freq = std::pow((double)c.rope_base, -2.0 * i / rd);
            const double wl = 2.0 * pi / freq;
            double div;
            if (wl < highWl) div = 1.0;
            else if (wl > lowWl) div = rs.factor;
            else {
                const double smooth = (rs.original_ctx / wl - rs.low_freq_factor) / (rs.high_freq_factor - rs.low_freq_factor);
                div = 1.0 / ((1.0 - smooth) / rs.factor + smooth);
            }
            c.rope_freq_factors[(size_t)i] = (float)div;
        }
        return;
    }
    if (t == "yarn") {
        if (rs.original_ctx <= 0) throw std::invalid_argument("YaRN RoPE scaling needs original_ctx");
        auto corrDim = [&](double rot) {
            return rd * std::log(rs.original_ctx / (rot * 2.0 * pi)) / (2.0 * std::log((double)c.rope_base));
        };
        double lo = corrDim(rs.beta_fast), hi = corrDim(rs.beta_slow);
        if (rs.truncate) { lo = std::floor(lo); hi = std::ceil(hi); }
        lo = std::max(lo, 0.0); hi = std::min(hi, (double)(rd - 1));
        if (lo == hi) hi += 0.001;
        c.rope_freq_factors.resize((size_t)half);
        for (int i = 0; i < half; ++i) {
            const double ramp = std::min(1.0, std::max(0.0, (i - lo) / (hi - lo)));
            const double extrap = 1.0 - ramp;                       // share kept unscaled
            c.rope_freq_factors[(size_t)i] = (float)(1.0 / ((1.0 - extrap) / rs.factor + extrap));
        }
        c.rope_attn_factor = rs.attn_factor > 0.0f ? rs.attn_factor
                           : (rs.factor <= 1.0f ? 1.0f : (float)(0.1 * std::log((double)rs.factor) + 1.0));
        return;
    }
    if (t == "factors") {
        if ((int)rs.freq_factors.size() != half) throw std::invalid_argument("RoPE frequency factors must have rope_dim/2 entries");
        c.rope_freq_factors = rs.freq_factors;
        c.rope_attn_factor = rs.attn_factor;
        return;
    }
    if (t == "longrope" || t == "su") {
        if (rs.original_ctx <= 0) throw std::invalid_argument("LongRoPE needs original_ctx");
        const auto& f = c.max_seq > rs.original_ctx ? rs.long_factors : rs.short_factors;
        if ((int)f.size() != half) throw std::invalid_argument("LongRoPE factors must have rope_dim/2 entries");
        c.rope_freq_factors = f;
        c.rope_attn_factor = rs.attn_factor > 0.0f ? rs.attn_factor
                           : (rs.factor <= 1.0f ? 1.0f
                              : (float)std::sqrt(1.0 + std::log((double)rs.factor) / std::log((double)rs.original_ctx)));
        return;
    }
    throw std::invalid_argument("RoPE scaling type '" + t + "' is not supported");
}

void GPT::set_rope_scaling(int rope_dim, const RopeScaling& rs) {
    Config c = cfg_;
    c.rope_dim = rope_dim;
    apply_rope_scaling(c, rs);
    validateRope(c);
    cfg_ = c;
}

vgre::moe::RoutingOptions GPT::routingOptions(const Layer& L) const {
    vgre::moe::RoutingOptions ro;
    ro.gate_function = cfg_.moe_sigmoid ? vgre::moe::GateFunction::Sigmoid : vgre::moe::GateFunction::Softmax;
    ro.renormalize = cfg_.moe_norm_topk;
    ro.route_scale = cfg_.moe_route_scale;
    ro.selection_bias = L.router_bias ? L.router_bias->data.data() : nullptr;
    ro.n_group = cfg_.moe_n_group;
    ro.topk_group = cfg_.moe_topk_group;
    ro.group_score = cfg_.moe_sigmoid ? vgre::moe::GroupScore::TopTwoSum : vgre::moe::GroupScore::Max;
    return ro;
}

Var GPT::trunkHidden(const std::vector<int>& ids) {
    if (fp32_dropped_)
        throw std::runtime_error("GPT::forward: model is serve-only (fp32 weights dropped)");
    if (ids.empty())
        throw std::invalid_argument("GPT::forward: sequence must contain at least one token");
    if ((int)ids.size() > cfg_.max_seq)
        throw std::length_error("GPT::forward: sequence longer than max_seq");
    for (int token : ids)
        if (token < 0 || token >= cfg_.vocab)
            throw std::out_of_range("GPT::forward: token ID is outside the model vocabulary");
    const int64_t T = (int64_t)ids.size();
    const float eps = cfg_.norm_eps;

    Var x = embedding(tok_emb_, ids);                  // [T, D]
    if (cfg_.embed_factor() != 1.0f) x = scale(x, cfg_.embed_factor());   // Gemma √D, Granite multiplier
    // Per-layer embeddings: rows [T·n_layer, ple_dim] (row t·n_layer + l = layer l's
    // input at position t).
    Var pli;
    const int Lc = cfg_.n_layer, Pl = cfg_.ple_dim;
    if (Pl > 0) {
        Var tokp = scale(embedding(ple_emb_.w, ids), std::sqrt((float)Pl));
        Var proj = scale(matmul(x, ple_proj_.w), 1.0f / std::sqrt((float)cfg_.d_model));
        proj = reshape(rms_norm(reshape(proj, {T * Lc, (int64_t)Pl}), ple_norm_g_, eps), {T, (int64_t)Lc * Pl});
        pli = reshape(scale(add(proj, tokp), 0.70710678118654752f), {T * Lc, (int64_t)Pl});
    }
    std::vector<Var> layerK(layers_.size()), layerV(layers_.size());   // per-layer K/V (KV sharing)
    for (int l = 0; l < (int)layers_.size(); ++l) {
        if (cfg_.in_recur_block(l)) {                 // the shared block, recur_steps passes
            for (int pass = 0; pass < cfg_.recur_steps; ++pass)
                for (int b = l; b < l + cfg_.recur_layers; ++b)
                    x = blockForward(layers_[(size_t)b], b, x, pli, &layerK, &layerV);
            l += cfg_.recur_layers - 1;
            continue;
        }
        x = blockForward(layers_[(size_t)l], l, x, pli, &layerK, &layerV);
    }
    return x;
}

Var GPT::headLogits(const Var& xn) {
    // Output projection — tied (xn · tok_embᵀ) or a dedicated lm_head.
    Var logits = cfg_.tie_embeddings ? linear_tied(xn, tok_emb_)
                                     : matmul(xn, lm_head_);  // logits [T, V]
    if (cfg_.logits_scaling > 0.0f) logits = scale(logits, 1.0f / cfg_.logits_scaling);   // Granite
    if (cfg_.final_softcap > 0.0f)                            // Gemma 2: c·tanh(z/c)
        logits = scale(tanh_(scale(logits, 1.0f / cfg_.final_softcap)), cfg_.final_softcap);
    return logits;
}

Var GPT::forward(const std::vector<int>& ids) {
    return headLogits(rms_norm(trunkHidden(ids), final_g_, cfg_.norm_eps));
}

Var GPT::blockForward(const Layer& L, int l, const Var& x0, const Var& pli,
                      std::vector<Var>* layerK, std::vector<Var>* layerV) {
    const int H = cfg_.n_head;
    const int64_t T = x0->shape[0];
    const float eps = cfg_.norm_eps;
    const int Lc = cfg_.n_layer, Pl = cfg_.ple_dim;
    const float rmul = cfg_.residual_scale();          // Granite: block outputs × residual_mult
    auto resid = [rmul](const Var& v) { return rmul != 1.0f ? scale(v, rmul) : v; };
    // tanh-approximated GELU: 0.5·x·(1+tanh(u)) = x·sigmoid(2u), u = √(2/π)(x+0.044715x³).
    auto geluTanh = [](const Var& g) {
        const float k2 = 2.0f * 0.7978845608028654f;
        return mul(g, sigmoid(scale(add(g, scale(mul(mul(g, g), g), 0.044715f)), k2)));
    };
    // Per-head RMSNorm over a head dimension of HD (QK-norm; V-norm with ones).
    auto headNorm = [&](const Var& t, int heads, int HD, const Var& g) {
        return reshape(rms_norm(reshape(t, {T * heads, (int64_t)HD}), g, eps), {T, (int64_t)heads * HD});
    };
    Var x = x0;
    const int KVH = cfg_.kv_heads_of((int)l);
    const int HD = cfg_.head_dim_of((int)l);
    Var ones;                                      // unit gain for the unweighted norms
    if (cfg_.qk_l2_norm || cfg_.v_norm) ones = make({(int64_t)HD}, std::vector<float>((size_t)HD, 1.0f));
    const std::vector<float> invFreq = cfg_.rope_inv_freq((int)l);
    const float mscale = cfg_.rope_mscale();
    const int window = cfg_.window_of((int)l);
    const char mixer = cfg_.mixer_of((int)l);
    // The mixers read the layer input; a Falcon-H1 layer ('h') runs Mamba-2 and
    // attention on the same normalized input and adds both to the residual.
    const Var xin = x;
    if (mixer == 'm' || mixer == 'h') {            // Mamba-2 mixer
        const int Hs = cfg_.ssm_heads, In = cfg_.ssm_inner(), Cd = cfg_.ssm_conv_dim();
        const int GN = cfg_.ssm_groups * cfg_.ssm_state;
        Var zxd = matmul(rms_norm(xin, L.ln1_g, eps), L.ssm_in.w);        // [T, z | xBC | dt]
        Var u = silu(causal_conv1d(slice_cols(zxd, In, Cd), L.ssm_conv_w, L.ssm_conv_b));
        Var y = ssd_scan(slice_cols(u, 0, In), slice_cols(zxd, In + Cd, Hs), L.ssm_dt_bias, L.ssm_A_log,
                         slice_cols(u, In, GN), slice_cols(u, In + GN, GN), L.ssm_D, Hs, cfg_.ssm_groups);
        Var zg = silu(slice_cols(zxd, 0, In));
        if (cfg_.ssm_norm_mode == 0) y = rms_norm_grouped(mul(y, zg), L.ssm_norm_g, cfg_.ssm_norm_groups, eps);
        else if (cfg_.ssm_norm_mode == 1) y = mul(y, zg);
        else y = mul(rms_norm_grouped(y, L.ssm_norm_g, cfg_.ssm_norm_groups, eps), zg);
        Var mo = matmul(y, L.ssm_out.w);
        if (L.post_attn_g) mo = rms_norm(mo, L.post_attn_g, eps);
        x = add(x, dropout(resid(mo), cfg_.dropout));
    }
    if (mixer == 'g') {                            // Gated DeltaNet mixer
        const int Hs = cfg_.ssm_heads, In = cfg_.ssm_inner(), Cd = cfg_.ssm_conv_dim();
        const int GN = cfg_.ssm_groups * cfg_.ssm_state;
        Var p = matmul(rms_norm(x, L.ln1_g, eps), L.ssm_in.w);            // [T, qkv | z | b | a]
        Var u = silu(causal_conv1d(slice_cols(p, 0, Cd), L.ssm_conv_w, L.ssm_conv_b));
        if (cfg_.ssm_kda) {
            // Kimi Delta Attention: rows [qkv | g_a | b | f_a]; per-channel decay
            // from f_a·f_b, output gate σ(g_a·g_b).
            const int Rk = cfg_.ssm_head_dim;
            Var y = gated_delta_scan(slice_cols(u, 0, GN), slice_cols(u, GN, GN), slice_cols(u, 2 * GN, In),
                                     matmul(slice_cols(p, Cd + Rk + Hs, Rk), L.ssm_x.w), slice_cols(p, Cd + Rk, Hs),
                                     L.ssm_dt_bias, L.ssm_A_log, Hs, cfg_.ssm_groups);
            y = mul(rms_norm_grouped(y, L.ssm_norm_g, Hs, eps), sigmoid(matmul(slice_cols(p, Cd, Rk), L.ssm_dt.w)));
            Var mo = matmul(y, L.ssm_out.w);
            if (L.post_attn_g) mo = rms_norm(mo, L.post_attn_g, eps);
            x = add(x, dropout(resid(mo), cfg_.dropout));
        } else {
        Var y = gated_delta_scan(slice_cols(u, 0, GN), slice_cols(u, GN, GN), slice_cols(u, 2 * GN, In),
                                 slice_cols(p, Cd + In + Hs, Hs), slice_cols(p, Cd + In, Hs), L.ssm_dt_bias,
                                 L.ssm_A_log, Hs, cfg_.ssm_groups);
        y = mul(rms_norm_grouped(y, L.ssm_norm_g, Hs, eps), silu(slice_cols(p, Cd, In)));
        Var mo = matmul(y, L.ssm_out.w);
        if (L.post_attn_g) mo = rms_norm(mo, L.post_attn_g, eps);
        x = add(x, dropout(resid(mo), cfg_.dropout));
        }
    }
    if (mixer == 's') {                            // Mamba-1 mixer
        const int In = cfg_.ssm_inner(), N = cfg_.ssm_state, R = cfg_.ssm_dt_rank;
        Var p = matmul(rms_norm(x, L.ln1_g, eps), L.ssm_in.w);            // [T, x | z]
        Var u = silu(causal_conv1d(slice_cols(p, 0, In), L.ssm_conv_w, L.ssm_conv_b));
        Var xdb = matmul(u, L.ssm_x.w);                                    // [T, dt | B | C]
        Var dt = slice_cols(xdb, 0, R), Bm = slice_cols(xdb, R, N), Cm = slice_cols(xdb, R + N, N);
        if (cfg_.ssm_bcdt_norm) {
            const float be = cfg_.ssm_bcdt_eps_value();
            auto gain = [&](const Var& g, int n) {
                return g ? g : make({(int64_t)n}, std::vector<float>((size_t)n, 1.0f));
            };
            dt = rms_norm(dt, gain(L.ssm_dt_norm_g, R), be);
            Bm = rms_norm(Bm, gain(L.ssm_b_norm_g, N), be);
            Cm = rms_norm(Cm, gain(L.ssm_c_norm_g, N), be);
        }
        Var delta = softplus(add(matmul(dt, L.ssm_dt.w), L.ssm_dt_bias));
        Var y = mul(mamba_scan(u, delta, L.ssm_A_log, Bm, Cm, L.ssm_D), silu(slice_cols(p, In, In)));
        Var mo = matmul(y, L.ssm_out.w);
        if (L.post_attn_g) mo = rms_norm(mo, L.post_attn_g, eps);
        x = add(x, dropout(resid(mo), cfg_.dropout));
    }
    if (mixer == 'a' || mixer == 'h') {
    // Pre-norm attention with RoPE on Q,K.
    Var h = rms_norm(xin, L.ln1_g, eps);
    Var q, k, v;
    if (cfg_.mla()) {
        // Multi-head latent attention: heads [rope | nope]. Keys = the shared
        // rotary key beside each head's expansion of the normalized latent;
        // values = the latent's value expansion (v_head_dim wide).
        Var qin = L.q_a.w ? rms_norm(matmul(h, L.q_a.w), L.q_a_norm_g, eps) : h;
        // A NoPE layer (Kimi Linear) leaves the rotary dims unrotated.
        const bool rot = cfg_.rope_layer((int)l);
        q = matmul(qin, L.Wq);
        if (rot) q = rope_freqs(q, H, invFreq, mscale);
        Var c = rms_norm(matmul(h, L.kv_a.w), L.kv_a_norm_g, eps);
        Var kpe = matmul(h, L.k_pe.w);
        if (rot) kpe = rope_freqs(kpe, 1, invFreq, mscale);
        k = concat_heads(repeat_kv(kpe, 1, H), matmul(c, L.W_uk), H);
        v = matmul(c, L.W_uv);
    } else {
    // Q/K/V projections (+ optional bias, e.g. Qwen2), then RoPE on Q/K.
    // A KV-sharing layer (Gemma 4) projects only its query and attends to the
    // K/V of its source layer; with k_eq_v the values are the raw key projection.
    const bool ownKV = !cfg_.kv_shared((int)l);
    Var pq = matmul(h, L.Wq), pk, pv;
    if (ownKV) {
        pk = matmul(h, L.Wk);
        pv = L.Wv ? matmul(h, L.Wv) : pk;
    }
    if (L.bq) { pq = add(pq, L.bq); pk = add(pk, L.bk); pv = add(pv, L.bv); }
    if (L.q_norm_g) pq = headNorm(pq, H, HD, L.q_norm_g);
    if (ownKV && L.k_norm_g) pk = headNorm(pk, KVH, HD, L.k_norm_g);
    if (ownKV && cfg_.v_norm) pv = headNorm(pv, KVH, HD, ones);
    // GQA: K/V have KVH heads, expanded to H heads for attention (no-op for MHA).
    if (ownKV) {
        k = repeat_kv(pk, KVH, H);
        v = repeat_kv(pv, KVH, H);
    }
    if (cfg_.rope_layer((int)l)) {
        q = rope_freqs(pq, H, invFreq, mscale);
        if (ownKV) k = rope_freqs(k, H, invFreq, mscale);
        if (cfg_.qk_l2_norm) {                    // Llama 4: unweighted norm after RoPE
            q = headNorm(q, H, HD, ones);
            k = headNorm(k, H, HD, ones);
        }
    } else {                                      // NoPE layer (Llama 4)
        q = pq;
        if (cfg_.attn_temp_scale > 0.0f) {        // attention temperature by position
            std::vector<float> tm((size_t)T * H * HD);
            for (int64_t t = 0; t < T; ++t)
                std::fill(tm.begin() + (long)(t * H * HD), tm.begin() + (long)((t + 1) * H * HD), cfg_.attn_temp((int)t));
            q = mul(q, make({T, (int64_t)H * HD}, tm));
        }
    }
    if (ownKV) { if (layerK) { (*layerK)[(size_t)l] = k; (*layerV)[(size_t)l] = v; } }
    else { k = (*layerK)[(size_t)cfg_.kv_source(l)]; v = (*layerV)[(size_t)cfg_.kv_source(l)]; }
    }
    const float sc = cfg_.attn_scale_value(), cap = cfg_.attn_softcap;
    const int chunk = cfg_.rope_layer((int)l) ? cfg_.attn_chunk : 0;
    Var a = cfg_.flash_attention ? flash_attention(q, k, v, H, /*causal=*/true, window, sc, cap, chunk)
                                 : attention(q, k, v, H, /*causal=*/true, window, sc, cap, chunk);
    if (L.attn_gate.w) a = mul(a, sigmoid(matmul(h, L.attn_gate.w)));   // output gate
    if (L.attn_sub_g) a = rms_norm(a, L.attn_sub_g, eps);  // BitNet SubLN
    Var ao = matmul(a, L.Wo);
    if (L.post_attn_g) ao = rms_norm(ao, L.post_attn_g, eps);  // Gemma 2/3 sandwich norm
    x = add(x, dropout(resid(ao), cfg_.dropout));           // residual (+dropout)
    }

    if (cfg_.ffn_of((int)l) != '-') {
    // Pre-norm gated MLP: (act(x·Wgate) ⊙ (x·Wup)) · Wdown — SwiGLU, or GeGLU for Gemma.
    Var h2 = rms_norm(x, L.ln2_g, eps);
    auto gatedMlp = [&](const Var& in, const Var& Wg, const Var& Wu, const Var& Wd, const Var& subG) {
        if (cfg_.ffn_relu2) {                                      // Nemotron-H: relu(x·Wup)²·Wdown
            Var r = relu(matmul(in, Wu));
            return matmul(mul(r, r), Wd);
        }
        Var gate = matmul(in, Wg);
        Var act = cfg_.gelu_ffn ? geluTanh(gate) : silu(gate);
        Var inter = mul(act, matmul(in, Wu));
        if (subG) inter = rms_norm(inter, subG, eps);              // BitNet SubLN
        return matmul(inter, Wd);
    };
    Var ff;
    if (!cfg_.moe_layer((int)l)) {
        ff = gatedMlp(h2, L.Wgate, L.Wup, L.Wdown, L.ffn_sub_g);
    } else {
        // Mixture of experts. The top-k choice is a discrete decision taken on
        // the router logits; the gates are differentiable: renormalized top-k
        // softmax == softmax over the selected logits only (others masked to
        // -1e30), plain top-k == the full softmax times a 0/1 selection mask.
        // Sigmoid scores renormalized over the selection are the same softmax
        // of log σ(z) = -softplus(-z).
        const int E = cfg_.n_expert, K = cfg_.n_expert_used;
        // Gemma 4 block: the router reads RMSNorm(x)·router_scale/√D and the
        // experts their own pre-norm of x; otherwise both read h2.
        const bool par = cfg_.moe_parallel_dense;
        Var rin = par ? scale(rms_norm(x, L.router_scale, eps), 1.0f / std::sqrt((float)cfg_.d_model)) : h2;
        Var ein = par ? rms_norm(x, L.pre_ffn2_g, eps) : h2;
        Var rl = matmul(rin, L.router);                            // [T, E]
        const vgre::moe::Routing r = vgre::moe::moe_route(rl->data.data(), (int)T, E, K, routingOptions(L));
        std::vector<float> sel((size_t)T * E, cfg_.moe_norm_topk ? -1e30f : 0.0f);
        std::vector<std::vector<int>> rows((size_t)E);
        for (int t = 0; t < (int)T; ++t)
            for (int j = 0; j < K; ++j) {
                const int e = r.ids[(size_t)t * K + j];
                sel[(size_t)t * E + e] = cfg_.moe_norm_topk ? 0.0f : 1.0f;
                rows[(size_t)e].push_back(t);
            }
        Var mask = make({(int64_t)T, (int64_t)E}, sel);
        Var gates;
        if (cfg_.moe_sigmoid) {
            gates = cfg_.moe_norm_topk ? softmax(add(scale(softplus(scale(rl, -1.0f)), -1.0f), mask))
                                       : mul(sigmoid(rl), mask);
        } else {
            gates = cfg_.moe_norm_topk ? softmax(add(rl, mask)) : mul(softmax(rl), mask);
        }
        if (cfg_.moe_route_scale != 1.0f) gates = scale(gates, cfg_.moe_route_scale);
        if (par)                                                   // per-expert gate scale
            gates = mul(gates, matmul(make({(int64_t)T, 1}, std::vector<float>((size_t)T, 1.0f)),
                                      reshape(L.expert_scale, {1, (int64_t)E})));
        Var flatGates = reshape(gates, {(int64_t)T * E, 1});
        Var onesD = make({1, (int64_t)cfg_.d_model}, std::vector<float>((size_t)cfg_.d_model, 1.0f));
        // Latent MoE (Nemotron 3): the experts read x·W_lat_in and their gated
        // sum goes back through W_lat_out.
        const bool lat = cfg_.moe_latent > 0;
        Var onesE = lat ? make({1, (int64_t)cfg_.moe_latent}, std::vector<float>((size_t)cfg_.moe_latent, 1.0f)) : onesD;
        if (lat) ein = matmul(ein, L.moe_lat_in.w);
        for (int e = 0; e < E; ++e) {
            const auto& idx = rows[(size_t)e];
            if (idx.empty()) continue;
            const auto& X = L.experts[(size_t)e];
            std::vector<int> gi(idx.size());
            for (size_t i = 0; i < idx.size(); ++i) gi[i] = idx[i] * E + e;
            Var ge = matmul(index_select(flatGates, gi), onesE);   // gate broadcast over the width
            Var contrib;
            if (cfg_.moe_gate_input) {                             // Llama 4: gate the expert's input
                contrib = index_add(T, gatedMlp(mul(index_select(h2, idx), ge), X.gate.w, X.up.w, X.down.w, nullptr), idx);
            } else {
                Var ye = gatedMlp(index_select(ein, idx), X.gate.w, X.up.w, X.down.w, nullptr);
                contrib = index_add(T, mul(ye, ge), idx);
            }
            ff = ff ? add(ff, contrib) : contrib;
        }
        if (lat) ff = matmul(ff, L.moe_lat_out.w);
        if (par) {                                                 // Gemma 4: dense MLP beside the experts
            ff = add(rms_norm(gatedMlp(h2, L.Wgate, L.Wup, L.Wdown, nullptr), L.post_ffn1_g, eps),
                     rms_norm(ff, L.post_ffn2_g, eps));
        } else if (L.Wup) {                                        // shared expert
            Var sh = gatedMlp(h2, L.Wgate, L.Wup, L.Wdown, nullptr);
            if (L.shexp_gate) sh = mul(sh, matmul(sigmoid(matmul(h2, L.shexp_gate)), onesD));
            ff = add(ff, sh);
        }
    }
    if (L.post_ffn_g) ff = rms_norm(ff, L.post_ffn_g, eps);      // Gemma 2/3 sandwich norm
    x = add(x, dropout(resid(ff), cfg_.dropout));           // residual (+dropout)
    }
    if (Pl > 0) {                                           // per-layer embedding block
        std::vector<int> rows((size_t)T);
        for (int64_t t = 0; t < T; ++t) rows[(size_t)t] = (int)(t * Lc + (int64_t)l);
        Var g = mul(geluTanh(matmul(x, L.ple_gate.w)), index_select(pli, rows));
        x = add(x, rms_norm(matmul(g, L.ple_out.w), L.ple_post_g, eps));
    }
    if (L.layer_scalar) x = scale(x, L.layer_scalar->data[0]);   // Gemma 4 layer output scale
    return x;
}

// Multi-token prediction (training): module j's rows are positions p = j..T-2 of
// the chain — input token next[p], hidden = the trunk's normalized output at p
// (j = 0) or module j-1's normalized output at p-1 — predicting next[p+1].
std::vector<Var> GPT::forward_mtp(const std::vector<int>& ids, const std::vector<int>& next) {
    const int M = cfg_.mtp_layers, T = (int)ids.size();
    if (M <= 0) throw std::invalid_argument("GPT::forward_mtp: the model has no multi-token-prediction modules");
    if (next.size() != ids.size()) throw std::invalid_argument("GPT::forward_mtp: ids and next differ in length");
    if (T <= M) throw std::invalid_argument("GPT::forward_mtp: the sequence must be longer than mtp_layers");
    for (int t : next)
        if (t < 0 || t >= cfg_.vocab) throw std::out_of_range("GPT::forward_mtp: target token outside the vocabulary");
    const float eps = cfg_.norm_eps;
    std::vector<Var> out;
    Var h = rms_norm(trunkHidden(ids), final_g_, eps);       // [T, D], row p = position p
    out.push_back(headLogits(h));
    const float ef = cfg_.embed_factor();
    for (int j = 0; j < M; ++j) {
        const MtpModule& Md = mtp_[(size_t)j];
        const int n = T - 1 - j;                              // rows p = j..T-2
        // Row r of this module is position j+r; its hidden input is row r of the
        // previous stage (the trunk's position r, or module j-1's position j-1+r).
        std::vector<int> hr((size_t)n), tok((size_t)n);
        for (int r = 0; r < n; ++r) { hr[(size_t)r] = r; tok[(size_t)r] = next[(size_t)(j + r)]; }
        Var e = embedding(tok_emb_, tok);
        if (ef != 1.0f) e = scale(e, ef);
        Var in = matmul(concat(rms_norm(e, Md.enorm_g, eps), rms_norm(index_select(h, hr), Md.hnorm_g, eps), 1), Md.eh.w);
        Var y = blockForward(Md.block, cfg_.mtp_ref_layer(), in, Var{}, nullptr, nullptr);
        h = rms_norm(y, Md.head_norm_g, eps);                 // [n, D]
        out.push_back(headLogits(h));
    }
    return out;
}

Var lm_loss(GPT& model, const std::vector<int>& ids, const std::vector<int>& next) {
    const Config& c = model.config();
    if (c.mtp_layers <= 0 || c.mtp_loss_weight == 0.0f || (int)ids.size() <= c.mtp_layers)
        return softmax_cross_entropy(model.forward(ids), next);
    std::vector<Var> lg = model.forward_mtp(ids, next);
    Var loss = softmax_cross_entropy(lg[0], next);
    const int M = c.mtp_layers;
    for (int j = 0; j < M; ++j) {
        const std::vector<int> tgt(next.begin() + j + 1, next.end());   // row r predicts next[j+r+1]
        loss = add(loss, scale(softmax_cross_entropy(lg[(size_t)j + 1], tgt), c.mtp_loss_weight / (float)M));
    }
    return loss;
}

int64_t GPT::num_parameters() const {
    int64_t n = 0;
    for (const auto& p : params_) n += p->size();
    return n;
}

namespace {
// y[N] = x[K] · W[K,N]  (row-major W). Uses the in-tree SIMD GEMM (M=1).
inline void gemv(const float* x, const float* W, float* y, int K, int N) {
    intree::gemm_f32_threaded(false, false, 1, N, K, x, W, y);
}
// In-place RMSNorm of x[D] with gain g[D].
inline void rmsNormVec(const float* x, const float* g, float* out, int D, float eps) {
    float ss = 0.0f;
    for (int i = 0; i < D; ++i) ss += x[i] * x[i];
    const float inv = 1.0f / std::sqrt(ss / (float)D + eps);
    for (int i = 0; i < D; ++i) out[i] = x[i] * inv * g[i];
}
// RoPE on a single vector v[H*Dh] at absolute position `pos`: pair (2i, 2i+1) of
// each head turns by pos·invFreq[i] for i < nrot (later pairs — partial rotary —
// pass through), cos/sin scaled by `mscale`. The angle depends only on (pos, i),
// not the head, so the nrot cos/sin values are computed once (into caller
// scratch cs/sn) and applied to every head. `invFreq` comes precomputed per layer
// (Config::rope_inv_freq), so the token loop never calls pow.
inline void ropeVec(float* v, int H, int Dh, int pos, const float* invFreq, int nrot, float mscale,
                    float* cs, float* sn) {
    for (int i = 0; i < nrot; ++i) {
        const float theta = (float)pos * invFreq[i];
        cs[i] = std::cos(theta) * mscale;
        sn[i] = std::sin(theta) * mscale;
    }
    for (int h = 0; h < H; ++h) {
        float* p = v + h * Dh;
        for (int i = 0; i < nrot; ++i) {
            const float a = p[2 * i], b = p[2 * i + 1];
            p[2 * i]     = a * cs[i] - b * sn[i];
            p[2 * i + 1] = a * sn[i] + b * cs[i];
        }
    }
}
inline float siluf(float x) { return x / (1.0f + std::exp(-x)); }
// tanh-approximated GELU (Gemma's GeGLU), as x·sigmoid(2u) ≡ 0.5·x·(1+tanh u),
// u = √(2/π)(x + 0.044715x³) — the same formula the autograd forward uses.
inline float geluTanhf(float x) {
    const float u2 = 1.5957691216057308f * (x + 0.044715f * x * x * x);
    return x / (1.0f + std::exp(-u2));
}
// Attention-logit soft cap (Gemma 2): cap·tanh(s/cap), identity when cap == 0.
inline float capScore(float s, float cap) { return cap > 0.0f ? cap * std::tanh(s / cap) : s; }
// In-place per-head RMSNorm over Dh-wide head slices (Gemma 3 QK-norm).
inline void headNormVec(float* v, int heads, int Dh, const float* g, float eps) {
    for (int h = 0; h < heads; ++h) rmsNormVec(v + (size_t)h * Dh, g, v + (size_t)h * Dh, Dh, eps);
}
// Unweighted per-head RMS norm (Llama 4's L2 QK-norm).
inline void headNormPlain(float* v, int heads, int Dh, float eps) {
    for (int h = 0; h < heads; ++h) {
        float* x = v + (size_t)h * Dh;
        float ss = 0.0f;
        for (int i = 0; i < Dh; ++i) ss += x[i] * x[i];
        const float inv = 1.0f / std::sqrt(ss / (float)Dh + eps);
        for (int i = 0; i < Dh; ++i) x[i] *= inv;
    }
}
// Query/key row preparation shared by every raw decode path (sequential decode,
// batched prefill, BatchDecoder), in the forward pass's order: per-head QK-norm
// gains (qg/kg, may be null), RoPE — or, on a NoPE layer, the attention
// temperature on the query — then Llama 4's unweighted QK-norm on RoPE layers.
// `k` is null for a KV-sharing layer (only its query is prepared).
inline void qkPrep(const Config& c, int l, const float* qg, const float* kg, float* q, float* k, int H, int KVH,
                   int Dh, int pos, const float* invFreq, int nrot, float mscale, float* cs, float* sn) {
    if (qg) headNormVec(q, H, Dh, qg, c.norm_eps);
    if (k && kg) headNormVec(k, KVH, Dh, kg, c.norm_eps);
    if (!c.rope_layer(l)) {
        const float t = c.attn_temp(pos);
        if (t != 1.0f) for (int i = 0; i < H * Dh; ++i) q[i] *= t;
        return;
    }
    ropeVec(q, H, Dh, pos, invFreq, nrot, mscale, cs, sn);
    if (k) ropeVec(k, KVH, Dh, pos, invFreq, nrot, mscale, cs, sn);
    if (c.qk_l2_norm) {
        headNormPlain(q, H, Dh, c.norm_eps);
        if (k) headNormPlain(k, KVH, Dh, c.norm_eps);
    }
}

// Weight-only int8 GEMM: Y[P,N] = (X[P,K]·W8[K,N]) · per-column scale. The single
// int8 kernel for the whole model — P=1 is the per-token decode GEMV, P>1 the
// batched prompt prefill. Rows are processed in register blocks so each int8
// weight (and its int8→fp32 widen) is decoded once and reused across the block;
// the per-(p,n) reduction stays k=0..K-1, so P=1 and P>1 give bit-identical
// results (what makes batched prefill == sequential decode). `acc` is caller
// scratch of length P*N.
constexpr int kI8RowBlk = 4;   // rows processed together (register block)

// Accumulate a block of `rb` prompt rows: acc[r][n] += Σ_k Xr[r][k]·(float)W8[k,n].
// Each weight element (and, in the AVX2 path, each int8→fp32 widen) is decoded
// ONCE per k and reused across all rb rows — the reuse that turns this from
// weight-bandwidth-bound into compute-bound. `acc`/`Xr` point at the block's
// first row; rows are N / K apart. mul+add (not fma) keeps the per-(r,n) k-order
// rounding identical to the scalar block reference → P=1 == P>1 bit-identical.
inline void int8_block_scalar(float* acc, const float* Xr, int rb,
                              const int8_t* W8, int K, int N) {
    for (int k = 0; k < K; ++k) {
        const int8_t* row = W8 + (size_t)k * N;
        for (int r = 0; r < rb; ++r) {
            const float xk = Xr[(size_t)r * K + k];
            float* ar = acc + (size_t)r * N;
            for (int n = 0; n < N; ++n) ar[n] += xk * (float)row[n];
        }
    }
}

#if defined(VGRE_TX_AVX2)
__attribute__((target("avx2")))
inline void int8_block_avx2(float* acc, const float* Xr, int rb,
                            const int8_t* W8, int K, int N) {
    for (int k = 0; k < K; ++k) {
        const int8_t* row = W8 + (size_t)k * N;
        __m256 xk[kI8RowBlk];
        for (int r = 0; r < rb; ++r) xk[r] = _mm256_set1_ps(Xr[(size_t)r * K + k]);
        int n = 0;
        for (; n + 8 <= N; n += 8) {
            const __m256 cf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(   // decode 8 int8 once
                _mm_loadl_epi64(reinterpret_cast<const __m128i*>(row + n))));
            for (int r = 0; r < rb; ++r) {
                float* ar = acc + (size_t)r * N + n;
                _mm256_storeu_ps(ar, _mm256_add_ps(_mm256_loadu_ps(ar), _mm256_mul_ps(xk[r], cf)));
            }
        }
        for (; n < N; ++n) {
            const float w = (float)row[n];
            for (int r = 0; r < rb; ++r) acc[(size_t)r * N + n] += Xr[(size_t)r * K + k] * w;
        }
    }
}
inline bool int8_use_avx2() { static const bool ok = vgre::cpu::supports("avx2"); return ok; }
#endif

#if defined(VGRE_TX_NEON)
// NEON: 8 int8 weights decoded once per k (s8→s16→s32→f32), reused across the
// row block; vmul + vadd (not fused) keeps rounding identical to the scalar
// block, so P=1 decode and batched prefill stay bit-identical on Arm64 too.
inline void int8_block_neon(float* acc, const float* Xr, int rb,
                            const int8_t* W8, int K, int N) {
    for (int k = 0; k < K; ++k) {
        const int8_t* row = W8 + (size_t)k * N;
        float32x4_t xk[kI8RowBlk];
        for (int r = 0; r < rb; ++r) xk[r] = vdupq_n_f32(Xr[(size_t)r * K + k]);
        int n = 0;
        for (; n + 8 <= N; n += 8) {
            const int16x8_t w16 = vmovl_s8(vld1_s8(row + n));
            const float32x4_t lo = vcvtq_f32_s32(vmovl_s16(vget_low_s16(w16)));
            const float32x4_t hi = vcvtq_f32_s32(vmovl_s16(vget_high_s16(w16)));
            for (int r = 0; r < rb; ++r) {
                float* ar = acc + (size_t)r * N + n;
                vst1q_f32(ar, vaddq_f32(vld1q_f32(ar), vmulq_f32(xk[r], lo)));
                vst1q_f32(ar + 4, vaddq_f32(vld1q_f32(ar + 4), vmulq_f32(xk[r], hi)));
            }
        }
        for (; n < N; ++n) {
            const float w = (float)row[n];
            for (int r = 0; r < rb; ++r) acc[(size_t)r * N + n] += Xr[(size_t)r * K + k] * w;
        }
    }
}
#endif

// Weight-only int8 BATCHED GEMM: Y[P,N] = (X[P,K]·W8[K,N]) · per-column scale.
// Parallelised over blocks of kI8RowBlk prompt rows; within a block each weight
// element is decoded once and reused across the rows. Each (p,n) reduction stays
// k=0..K-1, so P=1 (decode) and P>1 (prefill) are bit-identical. `acc` is caller
// scratch (P*N).
inline void gemm_int8_rows(const float* X, int P, const int8_t* W8, const float* scale,
                           float* Y, int K, int N, std::vector<float>& acc) {
    acc.assign((size_t)P * N, 0.0f);
    const int nblk = (P + kI8RowBlk - 1) / kI8RowBlk;
    auto oneBlock = [&](int64_t bi) {
        const int p0 = (int)bi * kI8RowBlk;
        const int rb = std::min(kI8RowBlk, P - p0);
        float* ab = acc.data() + (size_t)p0 * N;
        const float* xb = X + (size_t)p0 * K;
#if defined(VGRE_TX_AVX2)
        if (int8_use_avx2()) int8_block_avx2(ab, xb, rb, W8, K, N);
        else                 int8_block_scalar(ab, xb, rb, W8, K, N);
#elif defined(VGRE_TX_NEON)
        int8_block_neon(ab, xb, rb, W8, K, N);
#else
        int8_block_scalar(ab, xb, rb, W8, K, N);
#endif
        for (int r = 0; r < rb; ++r) {
            const float* ar = ab + (size_t)r * N;
            float* yr = Y + (size_t)(p0 + r) * N;
            for (int n = 0; n < N; ++n) yr[n] = ar[n] * scale[n];
        }
    };
    auto& pool = vgre::xla::ThreadPool::global();
    if (nblk >= 2 && pool.concurrency() > 1) {
        const int64_t grain = std::max<int64_t>(1, (int64_t)nblk / (int64_t)(pool.concurrency() * 4));
        pool.parallelFor(nblk, grain, oneBlock);
    } else {
        for (int bi = 0; bi < nblk; ++bi) oneBlock(bi);
    }
}

// Pick the next token from logits[V] given the sampling controls and history.
int sampleToken(std::vector<float>& logits, const std::vector<int>& history,
                const GPT::SampleConfig& sc, std::mt19937& rng) {
    const int V = (int)logits.size();
    if (V == 0)
        throw std::invalid_argument("cannot sample from an empty vocabulary");
    for (float logit : logits)
        if (!std::isfinite(logit))
            throw std::domain_error("model produced a non-finite token logit");

    // Repetition penalty: push down logits of already-emitted tokens.
    if (sc.repetition_penalty != 1.0f)
        for (int t : history)
            if (t >= 0 && t < V)
                logits[t] = (logits[t] > 0.0f) ? logits[t] / sc.repetition_penalty
                                               : logits[t] * sc.repetition_penalty;
    for (float logit : logits)
        if (!std::isfinite(logit))
            throw std::domain_error("repetition penalty produced a non-finite token logit");

    const bool greedy = (sc.temperature <= 0.0f) && (sc.top_k <= 0) && (sc.top_p >= 1.0f);
    if (greedy) {
        int best = 0;
        for (int j = 1; j < V; ++j) if (logits[j] > logits[best]) best = j;
        return best;
    }

    const float temp = sc.temperature > 0.0f ? sc.temperature : 1.0f;
    // Rank tokens by logit (desc) for top-k / top-p filtering.
    std::vector<int> idx(V);
    for (int j = 0; j < V; ++j) idx[j] = j;
    int keep = V;
    if (sc.top_k > 0 && sc.top_k < V) keep = sc.top_k;
    std::partial_sort(idx.begin(), idx.begin() + keep, idx.end(),
                      [&](int a, int b) { return logits[a] > logits[b]; });
    idx.resize(keep);

    // Softmax over the kept logits (temperature-scaled).
    float mx = logits[idx[0]];
    std::vector<float> p(keep);
    float sum = 0.0f;
    for (int i = 0; i < keep; ++i) { p[i] = std::exp((logits[idx[i]] - mx) / temp); sum += p[i]; }
    for (auto& x : p) x /= sum;

    // Nucleus (top-p): keep the smallest prefix whose cumulative prob ≥ top_p.
    if (sc.top_p < 1.0f) {
        float cum = 0.0f; int cut = keep;
        for (int i = 0; i < keep; ++i) { cum += p[i]; if (cum >= sc.top_p) { cut = i + 1; break; } }
        p.resize(cut); idx.resize(cut);
        float s = 0.0f; for (float x : p) s += x; for (auto& x : p) x /= s;
    }

    std::uniform_real_distribution<float> ud(0.0f, 1.0f);
    float r = ud(rng), acc = 0.0f;
    for (size_t i = 0; i < p.size(); ++i) { acc += p[i]; if (r <= acc) return idx[i]; }
    return idx.back();
}

void validateGenerationInputs(const Config& cfg, const std::vector<int>& prompt,
                              int n_new, const GPT::SampleConfig& sampling,
                              int spec_draft_k) {
    if (n_new < 0)
        throw std::invalid_argument("new-token limit cannot be negative");
    if (spec_draft_k < 0)
        throw std::invalid_argument("speculative draft size cannot be negative");
    if (prompt.size() > static_cast<size_t>(cfg.max_seq))
        throw std::length_error("prompt exceeds the model's maximum sequence length");
    for (int token : prompt)
        if (token < 0 || token >= cfg.vocab)
            throw std::out_of_range("prompt token ID is outside the model vocabulary");

    if (!std::isfinite(sampling.temperature))
        throw std::invalid_argument("sampling temperature must be finite");
    if (sampling.top_k < 0)
        throw std::invalid_argument("top_k cannot be negative");
    if (!std::isfinite(sampling.top_p) || sampling.top_p < 0.0f || sampling.top_p > 1.0f)
        throw std::invalid_argument("top_p must be finite and in [0, 1]");
    if (!std::isfinite(sampling.repetition_penalty) || sampling.repetition_penalty <= 0.0f)
        throw std::invalid_argument("repetition penalty must be finite and positive");
    if (sampling.early_exit_draft < 0 ||
        (sampling.early_exit_draft > 0 && sampling.early_exit_draft >= cfg.n_layer))
        throw std::invalid_argument("early-exit draft layers must be zero or less than n_layer");
    if (sampling.early_exit_draft > 0 && spec_draft_k == 0)
        throw std::invalid_argument("early-exit drafting requires a positive speculative draft size");
    if (sampling.recur_steps < 0 || !std::isfinite(sampling.recur_exit_tol) || sampling.recur_exit_tol < 0.0f)
        throw std::invalid_argument("recur_steps and recur_exit_tol must be >= 0");
    if ((sampling.recur_steps > 0 || sampling.recur_exit_tol > 0.0f) && !cfg.recurrent_depth())
        throw std::invalid_argument("recur_steps / recur_exit_tol need a model with a recurrent block (recur_layers)");
    if (cfg.recurrent_depth() && (spec_draft_k > 0 || sampling.early_exit_draft > 0))
        throw std::invalid_argument("a recurrent-depth model drafts with multi-token prediction only");
    if (sampling.mtp_draft < 0)
        throw std::invalid_argument("the multi-token-prediction draft size cannot be negative");
    if (sampling.mtp_draft > 0) {
        if (cfg.mtp_layers <= 0)
            throw std::invalid_argument("multi-token-prediction drafting needs a model with mtp_layers");
        if (cfg.mtp_layers > 1 && sampling.mtp_draft > cfg.mtp_layers)
            throw std::invalid_argument("with several multi-token-prediction modules, mtp_draft is at most mtp_layers");
        if (sampling.temperature > 0.0f || sampling.top_k > 0 || sampling.top_p < 1.0f ||
            sampling.repetition_penalty != 1.0f)
            throw std::invalid_argument("multi-token-prediction drafting is greedy only (temperature 0, no top-k/top-p, "
                                        "no repetition penalty)");
        if (sampling.early_exit_draft > 0 || spec_draft_k > 0)
            throw std::invalid_argument("multi-token-prediction drafting replaces the other speculative drafters");
    }
}
}  // namespace

void GPT::moeRows(const Layer& Ly, const float* Hn, const float* Xres, int P, float* out, const RowsMM& mm) const {
    const int D = cfg_.d_model, E = cfg_.n_expert, K = cfg_.n_expert_used, FE = cfg_.moe_ff();
    // Gemma 4 block: the router reads RMSNorm(x)·router_scale/√D and the experts
    // their own pre-norm of x (Xres); otherwise both read Hn.
    const bool par = cfg_.moe_parallel_dense;
    std::vector<float> rIn, eIn;
    if (par) {
        rIn.resize((size_t)P * D); eIn.resize((size_t)P * D);
        const float rs = 1.0f / std::sqrt((float)D);
        for (int p = 0; p < P; ++p) {
            rmsNormVec(Xres + (size_t)p * D, Ly.router_scale->data.data(), &rIn[(size_t)p * D], D, cfg_.norm_eps);
            for (int d = 0; d < D; ++d) rIn[(size_t)p * D + d] *= rs;
            rmsNormVec(Xres + (size_t)p * D, Ly.pre_ffn2_g->data.data(), &eIn[(size_t)p * D], D, cfg_.norm_eps);
        }
    }
    const float* rin = par ? rIn.data() : Hn;
    const float* ein = par ? eIn.data() : Hn;
    // Latent MoE (Nemotron 3): the experts work on Hn·W_lat_in (ED wide); their
    // gated sum is projected back with W_lat_out.
    const bool lat = cfg_.moe_latent > 0;
    const int ED = lat ? cfg_.moe_latent : D;
    std::vector<float> latIn, latAcc;
    auto wfm = [](const Mat& m) { return m.w ? m.w->data.data() : nullptr; };
    if (lat) {
        latIn.resize((size_t)P * ED);
        latAcc.assign((size_t)P * ED, 0.0f);
        mm(ein, P, wfm(Ly.moe_lat_in), Ly.moe_lat_in.bf16.data(), &Ly.moe_lat_in.q8, latIn.data(), D, ED,
           &Ly.moe_lat_in.tern);
        ein = latIn.data();
    }
    // Router in fp32 (tiny, and the expert choice must not depend on the format).
    std::vector<float> rl((size_t)P * E);
    intree::gemm_f32_threaded(false, false, P, E, D, rin, Ly.router->data.data(), rl.data());
    vgre::moe::Routing r = vgre::moe::moe_route(rl.data(), P, E, K, routingOptions(Ly));
    if (par)                                                 // per-expert gate scale
        for (size_t i = 0; i < r.gates.size(); ++i) r.gates[i] *= Ly.expert_scale->data[(size_t)r.ids[i]];
    std::vector<std::vector<std::pair<int, float>>> assign((size_t)E);
    for (int p = 0; p < P; ++p)
        for (int j = 0; j < K; ++j) {
            const size_t slot = (size_t)p * K + j;
            assign[(size_t)r.ids[slot]].emplace_back(p, r.gates[slot]);
        }
    std::fill(out, out + (size_t)P * D, 0.0f);
    std::vector<float> X, G, U, Y;
    auto act = [&](size_t n) {
        if (cfg_.ffn_relu2) for (size_t i = 0; i < n; ++i) { const float r = std::max(U[i], 0.0f); G[i] = r * r; }
        else if (cfg_.gelu_ffn) for (size_t i = 0; i < n; ++i) G[i] = geluTanhf(G[i]) * U[i];
        else               for (size_t i = 0; i < n; ++i) G[i] = siluf(G[i]) * U[i];
    };
    // Expert order is fixed (0..E-1) so every path sums the same terms in the same order.
    const bool onGpu = egpu_->on.load() && moeRowsGpu(Ly, ein, ED, FE, P, assign, lat ? latAcc.data() : out, mm);
    for (int e = 0; e < E && !onGpu; ++e) {
        const auto& as = assign[(size_t)e];
        if (as.empty()) continue;
        const int ne = (int)as.size();
        const Expert& X_ = Ly.experts[(size_t)e];
        X.resize((size_t)ne * ED);
        for (int i = 0; i < ne; ++i) {
            float* xr = &X[(size_t)i * ED];
            std::memcpy(xr, &ein[(size_t)as[(size_t)i].first * ED], sizeof(float) * ED);
            if (cfg_.moe_gate_input)                         // Llama 4: the gate scales the input
                for (int d = 0; d < ED; ++d) xr[d] *= as[(size_t)i].second;
        }
        G.resize((size_t)ne * FE); U.resize((size_t)ne * FE); Y.resize((size_t)ne * ED);
        if (!cfg_.ffn_relu2)
            mm(X.data(), ne, wfm(X_.gate), X_.gate.bf16.data(), &X_.gate.q8, G.data(), ED, FE, &X_.gate.tern);
        mm(X.data(), ne, wfm(X_.up),   X_.up.bf16.data(),   &X_.up.q8,   U.data(), ED, FE, &X_.up.tern);
        act((size_t)ne * FE);
        mm(G.data(), ne, wfm(X_.down), X_.down.bf16.data(), &X_.down.q8, Y.data(), FE, ED, &X_.down.tern);
        float* acc = lat ? latAcc.data() : out;
        for (int i = 0; i < ne; ++i) {
            float* o = &acc[(size_t)as[(size_t)i].first * ED];
            const float g = cfg_.moe_gate_input ? 1.0f : as[(size_t)i].second;
            for (int d = 0; d < ED; ++d) o[d] += g * Y[(size_t)i * ED + d];
        }
    }
    if (lat)
        mm(latAcc.data(), P, wfm(Ly.moe_lat_out), Ly.moe_lat_out.bf16.data(), &Ly.moe_lat_out.q8, out, ED, D,
           &Ly.moe_lat_out.tern);
    if (Ly.Wup) {                                            // shared expert, every token
        const int FS = cfg_.shared_ff;
        auto wf = [](const Var& v) { return v && !v->data.empty() ? v->data.data() : nullptr; };
        G.resize((size_t)P * FS); U.resize((size_t)P * FS); Y.resize((size_t)P * D);
        if (!cfg_.ffn_relu2)
            mm(Hn, P, wf(Ly.Wgate), Ly.Wgate_bf16.data(), &Ly.Wgate_q8, G.data(), D, FS, &Ly.Wgate_tern);
        mm(Hn, P, wf(Ly.Wup),   Ly.Wup_bf16.data(),   &Ly.Wup_q8,   U.data(), D, FS, &Ly.Wup_tern);
        act((size_t)P * FS);
        mm(G.data(), P, wf(Ly.Wdown), Ly.Wdown_bf16.data(), &Ly.Wdown_q8, Y.data(), FS, D, &Ly.Wdown_tern);
        if (par) {                                           // Gemma 4: both branches post-normed, summed
            for (int p = 0; p < P; ++p) {
                float* o = &out[(size_t)p * D];
                float* y = &Y[(size_t)p * D];
                rmsNormVec(o, Ly.post_ffn2_g->data.data(), o, D, cfg_.norm_eps);
                rmsNormVec(y, Ly.post_ffn1_g->data.data(), y, D, cfg_.norm_eps);
                for (int d = 0; d < D; ++d) o[d] = y[d] + o[d];
            }
            return;
        }
        for (int p = 0; p < P; ++p) {
            float s = 1.0f;
            if (Ly.shexp_gate) {                             // sigmoid(x·w) (Qwen2-MoE)
                float z = 0.0f;
                for (int d = 0; d < D; ++d) z += Hn[(size_t)p * D + d] * Ly.shexp_gate->data[(size_t)d];
                s = 1.0f / (1.0f + std::exp(-z));
            }
            float* o = &out[(size_t)p * D];
            for (int d = 0; d < D; ++d) o[d] += s * Y[(size_t)p * D + d];
        }
    }
}

// The routed experts of moeRows on the GPU tier: every (token, expert) row in
// expert order becomes one slot; the slots' outputs are summed into `acc` with
// the CPU loop's order and gates. Experts are packed in groups of at most
// batchFloats weights per matrix; a group the GPU declines runs on the CPU.
bool GPT::moeRowsGpu(const Layer& Ly, const float* ein, int ED, int FE, int P,
                     const std::vector<std::vector<std::pair<int, float>>>& assign, float* acc,
                     const RowsMM& mm) const {
    const moe_gpu::Runner* R = moe_gpu::runner();
    if (!R) return false;
    (void)P;
    const int E = cfg_.n_expert;
    enum Fmt { F32, BF16, I8, TERN };
    const Fmt fmt = ternary_inference_ ? TERN : int8_inference_ ? I8 : bf16_inference_ ? BF16 : F32;
    const bool relu2 = cfg_.ffn_relu2;
    const int act = relu2 ? moe_gpu::kRelu2 : cfg_.gelu_ffn ? moe_gpu::kGeluTanh : moe_gpu::kSilu;
    const size_t perW = (size_t)ED * FE;
    const long long cap = std::max<long long>((long long)perW, egpu_->batchFloats.load());
    // A weight as K×N floats + N column scales in the active format.
    auto unpack = [&](const Mat& m, int K, int N, float* W, float* sc) {
        if (fmt == TERN) {
            const int64_t rb = (N + 3) / 4;
            for (int k = 0; k < K; ++k)
                for (int n = 0; n < N; ++n) {
                    const uint8_t b = m.tern.packed[(size_t)k * rb + n / 4];
                    W[(size_t)k * N + n] = (float)((int)((b >> (6 - 2 * (n % 4))) & 3) - 1);
                }
            std::copy(m.tern.scale.begin(), m.tern.scale.end(), sc);
        } else if (fmt == I8) {
            for (size_t i = 0; i < (size_t)K * N; ++i) W[i] = (float)m.q8.w[i];
            std::copy(m.q8.scale.begin(), m.q8.scale.end(), sc);
        } else {
            if (fmt == BF16) for (size_t i = 0; i < (size_t)K * N; ++i) W[i] = bf16_to_f32(m.bf16[i]);
            else             std::copy(m.w->data.begin(), m.w->data.end(), W);
            std::fill(sc, sc + N, 1.0f);
        }
    };
    std::vector<float> X, Y, Wg, Sg, Wu, Su, Wd, Sd, G, U;
    std::vector<int> eid;
    int e0 = 0;
    while (e0 < E) {
        // The next group: consecutive experts (with rows) whose weights fit the cap.
        std::vector<int> grp;
        int e1 = e0;
        for (; e1 < E; ++e1) {
            if (assign[(size_t)e1].empty()) continue;
            if (!grp.empty() && (long long)(grp.size() + 1) * (long long)perW > cap) break;
            grp.push_back(e1);
        }
        if (grp.empty()) break;
        const int NE = (int)grp.size();
        int S = 0;
        for (int e : grp) S += (int)assign[(size_t)e].size();
        X.resize((size_t)S * ED); Y.resize((size_t)S * ED); eid.resize((size_t)S);
        int s = 0;
        for (int j = 0; j < NE; ++j)
            for (const auto& pg : assign[(size_t)grp[(size_t)j]]) {
                float* xr = &X[(size_t)s * ED];
                std::memcpy(xr, &ein[(size_t)pg.first * ED], sizeof(float) * ED);
                if (cfg_.moe_gate_input)                     // Llama 4: the gate scales the input
                    for (int d = 0; d < ED; ++d) xr[d] *= pg.second;
                if (fmt == BF16)                             // the bf16 GEMM's activation rounding
                    for (int d = 0; d < ED; ++d) xr[d] = bf16_to_f32(f32_to_bf16(xr[d]));
                eid[(size_t)s++] = j;
            }
        Wu.resize((size_t)NE * perW); Su.resize((size_t)NE * FE);
        Wd.resize((size_t)NE * perW); Sd.resize((size_t)NE * ED);
        if (!relu2) { Wg.resize((size_t)NE * perW); Sg.resize((size_t)NE * FE); }
        for (int j = 0; j < NE; ++j) {
            const Expert& X_ = Ly.experts[(size_t)grp[(size_t)j]];
            if (!relu2) unpack(X_.gate, ED, FE, &Wg[(size_t)j * perW], &Sg[(size_t)j * FE]);
            unpack(X_.up,   ED, FE, &Wu[(size_t)j * perW], &Su[(size_t)j * FE]);
            unpack(X_.down, FE, ED, &Wd[(size_t)j * perW], &Sd[(size_t)j * ED]);
        }
        moe_gpu::Batch b;
        b.S = S; b.ED = ED; b.FE = FE; b.NE = NE; b.act = act; b.bf16Hidden = fmt == BF16;
        b.X = X.data(); b.eid = eid.data();
        b.Wg = relu2 ? nullptr : Wg.data(); b.Sg = relu2 ? nullptr : Sg.data();
        b.Wu = Wu.data(); b.Su = Su.data(); b.Wd = Wd.data(); b.Sd = Sd.data();
        b.Y = Y.data();
        std::string why;
        bool ok;
        {
            std::lock_guard<std::mutex> lk(egpu_->mu);
            ok = R->run(b, &why);
            if (ok) { ++egpu_->stats.gpu_batches; egpu_->stats.gpu_rows += S; }
            else    { ++egpu_->stats.cpu_fallbacks; egpu_->stats.last_fallback = why; }
        }
        if (!ok) {                                           // the CPU kernels, per expert
            auto wfm = [](const Mat& m) { return m.w ? m.w->data.data() : nullptr; };
            int r0 = 0;
            for (int j = 0; j < NE; ++j) {
                const Expert& X_ = Ly.experts[(size_t)grp[(size_t)j]];
                const int ne = (int)assign[(size_t)grp[(size_t)j]].size();
                const float* xs = &X[(size_t)r0 * ED];   // (bf16 rounding is idempotent)
                G.resize((size_t)ne * FE); U.resize((size_t)ne * FE);
                if (!relu2)
                    mm(xs, ne, wfm(X_.gate), X_.gate.bf16.data(), &X_.gate.q8, G.data(), ED, FE, &X_.gate.tern);
                mm(xs, ne, wfm(X_.up), X_.up.bf16.data(), &X_.up.q8, U.data(), ED, FE, &X_.up.tern);
                for (size_t i = 0; i < (size_t)ne * FE; ++i) {
                    if (relu2) { const float r = std::max(U[i], 0.0f); G[i] = r * r; }
                    else if (cfg_.gelu_ffn) G[i] = geluTanhf(G[i]) * U[i];
                    else                    G[i] = siluf(G[i]) * U[i];
                }
                mm(G.data(), ne, wfm(X_.down), X_.down.bf16.data(), &X_.down.q8, &Y[(size_t)r0 * ED], FE, ED,
                   &X_.down.tern);
                r0 += ne;
            }
        }
        s = 0;                                               // the gated sum, in the CPU loop's order
        for (int j = 0; j < NE; ++j)
            for (const auto& pg : assign[(size_t)grp[(size_t)j]]) {
                float* o = &acc[(size_t)pg.first * ED];
                const float g = cfg_.moe_gate_input ? 1.0f : pg.second;
                for (int d = 0; d < ED; ++d) o[d] += g * Y[(size_t)s * ED + d];
                ++s;
            }
        e0 = e1;
    }
    return true;
}

bool GPT::set_expert_backend(ExpertBackend b, std::string* why) {
    if (b == ExpertBackend::CPU) { egpu_->on = false; return true; }
    const moe_gpu::Runner* R = moe_gpu::runner();
    if (!R) {
        if (why) *why = "this build has no GPU expert tier (libvgre_nn); use the full libvgre";
        return false;
    }
    std::string desc;
    if (!R->available(&desc)) {
        if (why) *why = desc.empty() ? "no Vulkan device" : desc;
        return false;
    }
    if (why) *why = desc;
    egpu_->on = true;
    return true;
}

GPT::ExpertBackend GPT::expert_backend() const {
    return egpu_->on.load() ? ExpertBackend::Vulkan : ExpertBackend::CPU;
}

GPT::ExpertGpuStats GPT::expert_gpu_stats() const {
    std::lock_guard<std::mutex> lk(egpu_->mu);
    return egpu_->stats;
}

void GPT::set_expert_gpu_batch_floats(long long n) {
    if (n <= 0) throw std::invalid_argument("set_expert_gpu_batch_floats: n must be positive");
    egpu_->batchFloats = n;
}

void GPT::mlaProject(const Layer& Ly, const float* Hn, int P, const int* pos, const float* invFreq,
                     float* Q, float* Lat, const RowsMM& mm) const {
    const int D = cfg_.d_model, H = cfg_.n_head, R = cfg_.kv_lora_rank, Rd = cfg_.qk_rope_dim;
    const int QD = cfg_.q_dim(), Dh = cfg_.head_dim(), CW = cfg_.mla_cache_dim();
    auto wf = [](const Var& v) { return v ? v->data.data() : nullptr; };
    std::vector<float> qa, c((size_t)P * R), kpe((size_t)P * Rd), cs((size_t)Rd / 2), sn((size_t)Rd / 2);
    const float* qin = Hn;
    int qinW = D;
    if (Ly.q_a.w) {                                       // low-rank query bottleneck
        const int QL = cfg_.q_lora_rank;
        qa.resize((size_t)P * QL);
        mm(Hn, P, wf(Ly.q_a.w), Ly.q_a.bf16.data(), &Ly.q_a.q8, qa.data(), D, QL, &Ly.q_a.tern);
        for (int p = 0; p < P; ++p)
            rmsNormVec(&qa[(size_t)p * QL], Ly.q_a_norm_g->data.data(), &qa[(size_t)p * QL], QL, cfg_.norm_eps);
        qin = qa.data();
        qinW = QL;
    }
    mm(qin, P, wf(Ly.Wq), Ly.Wq_bf16.data(), &Ly.Wq_q8, Q, qinW, QD, &Ly.Wq_tern);
    mm(Hn, P, wf(Ly.kv_a.w), Ly.kv_a.bf16.data(), &Ly.kv_a.q8, c.data(), D, R, &Ly.kv_a.tern);
    mm(Hn, P, wf(Ly.k_pe.w), Ly.k_pe.bf16.data(), &Ly.k_pe.q8, kpe.data(), D, Rd, &Ly.k_pe.tern);
    const float msc = cfg_.rope_mscale();
    for (int p = 0; p < P; ++p) {
        if (invFreq) {                                    // null: a NoPE layer
            ropeVec(&Q[(size_t)p * QD], H, Dh, pos[p], invFreq, Rd / 2, msc, cs.data(), sn.data());
            ropeVec(&kpe[(size_t)p * Rd], 1, Rd, pos[p], invFreq, Rd / 2, msc, cs.data(), sn.data());
        }
        float* lat = &Lat[(size_t)p * CW];
        rmsNormVec(&c[(size_t)p * R], Ly.kv_a_norm_g->data.data(), lat, R, cfg_.norm_eps);
        std::memcpy(lat + R, &kpe[(size_t)p * Rd], sizeof(float) * Rd);
    }
}

// Store one latent cache row (normalized latent | rotated key) at its slot: fp32
// as is, or int8 / packed int4 codes with separate absmax scales for the latent
// and the rotary key (their magnitudes differ). Exactly one of f/q8/q4 is set.
static void mlaStoreRow(const float* row, int R, int Rd, float* f, int8_t* q8, uint8_t* q4, float* scale2) {
    if (q8) {
        core::kvQuantInt8(row, q8, scale2[0], R);
        core::kvQuantInt8(row + R, q8 + R, scale2[1], Rd);
    } else if (q4) {
        core::kvQuantInt4(row, q4, scale2[0], 0, R);
        core::kvQuantInt4(row + R, q4, scale2[1], R, Rd);
    } else {
        std::memcpy(f, row, sizeof(float) * (size_t)(R + Rd));
    }
}

void GPT::mlaAttend(const Layer& Ly, const float* q, const MlaCache& cache, int lo, int hi,
                    float* out, std::vector<float>& scratch) const {
    const int H = cfg_.n_head, R = cfg_.kv_lora_rank, Rd = cfg_.qk_rope_dim, NP = cfg_.qk_nope_dim;
    const int VD = cfg_.v_head_dim, Dh = cfg_.head_dim(), CW = cfg_.mla_cache_dim();
    const float scale = cfg_.attn_scale_value(), cap = cfg_.attn_softcap;
    scratch.resize((size_t)2 * R + (size_t)hi + 1);
    float* qabs = scratch.data();            // q_nope absorbed into latent space [R]
    float* ctx = qabs + R;                    // probability-weighted latent [R]
    float* sc = ctx + R;                      // scores [hi+1]
    const float* Wuk = Ly.W_uk->data.data();  // [R, H*NP]
    const float* Wuv = Ly.W_uv->data.data();  // [R, H*VD]
    // val(j, i): channel i of cache row j (dequantized for an int8/int4 cache).
    auto run = [&](auto val) {
    for (int h = 0; h < H; ++h) {
        const float* qp = q + (size_t)h * Dh;          // rotary part
        const float* qn = qp + Rd;                      // non-rotary part
        for (int r = 0; r < R; ++r) {
            const float* w = Wuk + (size_t)r * H * NP + (size_t)h * NP;
            float a = 0.0f;
            for (int n = 0; n < NP; ++n) a += qn[n] * w[n];
            qabs[r] = a;
        }
        float mx = -1e30f;
        for (int j = lo; j <= hi; ++j) {
            float s = 0.0f;
            for (int r = 0; r < R; ++r) s += qabs[r] * val(j, r);
            for (int i = 0; i < Rd; ++i) s += qp[i] * val(j, R + i);
            s = capScore(s * scale, cap);
            sc[j] = s;
            if (s > mx) mx = s;
        }
        float sum = 0.0f;
        for (int j = lo; j <= hi; ++j) { sc[j] = std::exp(sc[j] - mx); sum += sc[j]; }
        const float inv = 1.0f / sum;
        std::fill(ctx, ctx + R, 0.0f);
        for (int j = lo; j <= hi; ++j) {
            const float pj = sc[j] * inv;
            for (int r = 0; r < R; ++r) ctx[r] += pj * val(j, r);
        }
        float* o = out + (size_t)h * VD;
        std::fill(o, o + VD, 0.0f);
        for (int r = 0; r < R; ++r) {
            const float cr = ctx[r];
            const float* w = Wuv + (size_t)r * H * VD + (size_t)h * VD;
            for (int v = 0; v < VD; ++v) o[v] += cr * w[v];
        }
    }
    };
    if (cache.q8) {
        run([&](int j, int i) {
            return core::kvDequantInt8(cache.q8 + (size_t)j * CW, i, cache.scale[(size_t)j * 2 + (i < R ? 0 : 1)]);
        });
    } else if (cache.q4) {
        run([&](int j, int i) {
            return core::kvDequantInt4(cache.q4 + (size_t)j * (CW / 2), i, cache.scale[(size_t)j * 2 + (i < R ? 0 : 1)]);
        });
    } else {
        run([&](int j, int i) { return cache.f[(size_t)j * CW + i]; });
    }
}

void GPT::pleInputs(const int* toks, const float* X, int P, float* out, const RowsMM& mm) const {
    const int D = cfg_.d_model, Lc = cfg_.n_layer, Pl = cfg_.ple_dim, LP = Lc * Pl;
    const float tokScale = std::sqrt((float)Pl), projScale = 1.0f / std::sqrt((float)D);
    const float mix = 0.70710678118654752f;
    auto wf = [](const Var& v) { return v && !v->data.empty() ? v->data.data() : nullptr; };
    mm(X, P, wf(ple_proj_.w), ple_proj_.bf16.data(), &ple_proj_.q8, out, D, LP, &ple_proj_.tern);
    std::vector<float> row((size_t)LP);
    for (int p = 0; p < P; ++p) {
        const int token = toks[p];
        if (int8_inference_) {                             // per-row int8 table
            const int8_t* q = &ple_emb_.q8.w[(size_t)token * LP];
            const float sc = ple_emb_.q8.scale[(size_t)token];
            for (int i = 0; i < LP; ++i) row[(size_t)i] = (float)q[i] * sc;
        } else if (bf16_inference_) {
            const uint16_t* b = &ple_emb_.bf16[(size_t)token * LP];
            for (int i = 0; i < LP; ++i) row[(size_t)i] = bf16_to_f32(b[i]);
        } else {
            std::memcpy(row.data(), &ple_emb_.w->data[(size_t)token * LP], sizeof(float) * LP);
        }
        float* o = out + (size_t)p * LP;
        for (int l = 0; l < Lc; ++l) {
            float* seg = o + (size_t)l * Pl;
            for (int i = 0; i < Pl; ++i) seg[i] *= projScale;
            rmsNormVec(seg, ple_norm_g_->data.data(), seg, Pl, cfg_.norm_eps);
        }
        for (int i = 0; i < LP; ++i) o[i] = (o[i] + row[(size_t)i] * tokScale) * mix;
    }
}

void GPT::pleLayer(const Layer& Ly, int l, float* X, const float* pli, int P, const RowsMM& mm) const {
    const int D = cfg_.d_model, Pl = cfg_.ple_dim, LP = cfg_.n_layer * Pl;
    auto wf = [](const Var& v) { return v && !v->data.empty() ? v->data.data() : nullptr; };
    std::vector<float> G((size_t)P * Pl), Y((size_t)P * D);
    mm(X, P, wf(Ly.ple_gate.w), Ly.ple_gate.bf16.data(), &Ly.ple_gate.q8, G.data(), D, Pl, &Ly.ple_gate.tern);
    for (int p = 0; p < P; ++p) {
        const float* in = pli + (size_t)p * LP + (size_t)l * Pl;
        for (int i = 0; i < Pl; ++i) G[(size_t)p * Pl + i] = geluTanhf(G[(size_t)p * Pl + i]) * in[i];
    }
    mm(G.data(), P, wf(Ly.ple_out.w), Ly.ple_out.bf16.data(), &Ly.ple_out.q8, Y.data(), Pl, D, &Ly.ple_out.tern);
    for (int p = 0; p < P; ++p) {
        float* y = &Y[(size_t)p * D];
        rmsNormVec(y, Ly.ple_post_g->data.data(), y, D, cfg_.norm_eps);
        float* x = X + (size_t)p * D;
        for (int i = 0; i < D; ++i) x[i] += y[i];
    }
}

void GPT::ffnRows(const Layer& Ly, const float* Hn, int P, int F, float* out, const RowsMM& mm) const {
    const int D = cfg_.d_model;
    auto wf = [](const Var& v) { return v && !v->data.empty() ? v->data.data() : nullptr; };
    const size_t nf = (size_t)P * F;
    std::vector<float> G(nf);
    if (cfg_.ffn_relu2) {                                      // relu(x·Wup)²
        mm(Hn, P, wf(Ly.Wup), Ly.Wup_bf16.data(), &Ly.Wup_q8, G.data(), D, F, &Ly.Wup_tern);
        for (size_t i = 0; i < nf; ++i) { const float r = std::max(G[i], 0.0f); G[i] = r * r; }
    } else {
        std::vector<float> U(nf);
        mm(Hn, P, wf(Ly.Wgate), Ly.Wgate_bf16.data(), &Ly.Wgate_q8, G.data(), D, F, &Ly.Wgate_tern);
        mm(Hn, P, wf(Ly.Wup),   Ly.Wup_bf16.data(),   &Ly.Wup_q8,   U.data(), D, F, &Ly.Wup_tern);
        if (cfg_.gelu_ffn) for (size_t i = 0; i < nf; ++i) G[i] = geluTanhf(G[i]) * U[i];   // GeGLU
        else               for (size_t i = 0; i < nf; ++i) G[i] = siluf(G[i]) * U[i];       // SwiGLU
        if (Ly.ffn_sub_g)                                      // BitNet SubLN (per row, in place)
            for (int p = 0; p < P; ++p)
                rmsNormVec(&G[(size_t)p * F], Ly.ffn_sub_g->data.data(), &G[(size_t)p * F], F, cfg_.norm_eps);
    }
    mm(G.data(), P, wf(Ly.Wdown), Ly.Wdown_bf16.data(), &Ly.Wdown_q8, out, F, D, &Ly.Wdown_tern);
}

GPT::SsmState GPT::newSsmState() const {
    SsmState s;
    s.conv.assign((size_t)(cfg_.ssm_conv - 1) * cfg_.ssm_conv_dim(), 0.0f);
    s.ssm.assign((size_t)cfg_.ssm_inner() * cfg_.ssm_state, 0.0f);
    return s;
}

void GPT::attnGateRows(const Layer& Ly, const float* Hn, int P, float* Ao, const RowsMM& mm) const {
    const int D = cfg_.d_model, QD = (int)Ly.attn_gate.w->shape[1];
    std::vector<float> G((size_t)P * QD);
    mm(Hn, P, Ly.attn_gate.w->data.empty() ? nullptr : Ly.attn_gate.w->data.data(), Ly.attn_gate.bf16.data(),
       &Ly.attn_gate.q8, G.data(), D, QD, &Ly.attn_gate.tern);
    for (size_t i = 0; i < G.size(); ++i) Ao[i] *= 1.0f / (1.0f + std::exp(-G[i]));
}

void GPT::ssmRows(const Layer& Ly, const float* Hn, int P, SsmState* const* st, float* out, const RowsMM& mm,
                  std::vector<SsmState>* trace) const {
    const int D = cfg_.d_model, Hs = cfg_.ssm_heads, Pd = cfg_.ssm_head_dim, N = cfg_.ssm_state;
    const int In = cfg_.ssm_inner(), Cd = cfg_.ssm_conv_dim(), W = cfg_.ssm_in_dim(), K = cfg_.ssm_conv;
    const int GN = cfg_.ssm_groups * N, hpg = Hs / cfg_.ssm_groups;
    const int ng = cfg_.ssm_norm_groups, gs = In / ng;
    const bool gdn = cfg_.gdn();
    auto wf = [](const Var& v) { return v && !v->data.empty() ? v->data.data() : nullptr; };
    std::vector<float> Z((size_t)P * W), Y((size_t)P * In), u((size_t)Cd);
    mm(Hn, P, wf(Ly.ssm_in.w), Ly.ssm_in.bf16.data(), &Ly.ssm_in.q8, Z.data(), D, W, &Ly.ssm_in.tern);
    const float* cw = Ly.ssm_conv_w->data.data();
    const float* cb = Ly.ssm_conv_b ? Ly.ssm_conv_b->data.data() : nullptr;
    auto& pool = vgre::xla::ThreadPool::global();
    if (cfg_.mamba1()) {
        // Mamba-1: rows are [x | z]. Pass 1 runs the causal conv row by row (the
        // conv cache advances in order) so x_proj and dt_proj run as matrix
        // products over all P rows; pass 2 runs the per-channel scan.
        const int R = cfg_.ssm_dt_rank, XW = R + 2 * N;
        std::vector<float> U((size_t)P * In), XDB((size_t)P * XW), DT((size_t)P * In), DR((size_t)P * R);
        std::vector<std::vector<float>> convTrace;
        for (int p = 0; p < P; ++p) {
            SsmState& s = *st[p];
            const float* xr = &Z[(size_t)p * W];
            float* ur = &U[(size_t)p * In];
            for (int c = 0; c < In; ++c) {
                float acc = cb ? cb[c] : 0.0f;
                for (int k = 0; k < K - 1; ++k) acc += cw[(size_t)c * K + k] * s.conv[(size_t)k * In + c];
                acc += cw[(size_t)c * K + K - 1] * xr[c];
                ur[c] = siluf(acc);
            }
            if (K > 1) {
                std::memmove(s.conv.data(), s.conv.data() + In, sizeof(float) * (size_t)(K - 2) * In);
                std::memcpy(s.conv.data() + (size_t)(K - 2) * In, xr, sizeof(float) * In);
            }
            if (trace) convTrace.push_back(s.conv);
        }
        mm(U.data(), P, wf(Ly.ssm_x.w), Ly.ssm_x.bf16.data(), &Ly.ssm_x.q8, XDB.data(), In, XW, &Ly.ssm_x.tern);
        if (cfg_.ssm_bcdt_norm) {
            const float be = cfg_.ssm_bcdt_eps_value();
            std::vector<float> ones((size_t)std::max(R, N), 1.0f);
            auto g = [&](const Var& v) { return v ? v->data.data() : ones.data(); };
            for (int p = 0; p < P; ++p) {
                float* r = &XDB[(size_t)p * XW];
                rmsNormVec(r, g(Ly.ssm_dt_norm_g), r, R, be);
                rmsNormVec(r + R, g(Ly.ssm_b_norm_g), r + R, N, be);
                rmsNormVec(r + R + N, g(Ly.ssm_c_norm_g), r + R + N, N, be);
            }
        }
        for (int p = 0; p < P; ++p) std::memcpy(&DR[(size_t)p * R], &XDB[(size_t)p * XW], sizeof(float) * R);
        mm(DR.data(), P, wf(Ly.ssm_dt.w), Ly.ssm_dt.bf16.data(), &Ly.ssm_dt.q8, DT.data(), R, In, &Ly.ssm_dt.tern);
        const float* Al = Ly.ssm_A_log->data.data();
        const float* Dd = Ly.ssm_D->data.data();
        const float* db = Ly.ssm_dt_bias->data.data();
        const bool parI = (int64_t)In * N >= 16384 && pool.concurrency() > 1;
        const int64_t nBlk = parI ? std::min<int64_t>(In, (int64_t)pool.concurrency()) : 1;
        for (int p = 0; p < P; ++p) {
            SsmState& s = *st[p];
            const float* ur = &U[(size_t)p * In];
            const float* dr = &DT[(size_t)p * In];
            const float* Bm = &XDB[(size_t)p * XW] + R;
            const float* Cm = Bm + N;
            const float* z = &Z[(size_t)p * W] + In;
            float* y = &Y[(size_t)p * In];
            auto chans = [&](int64_t blk) {
                const int i0 = (int)(blk * In / nBlk), i1 = (int)((blk + 1) * In / nBlk);
                for (int i = i0; i < i1; ++i) {
                    const float v = dr[i] + db[i];
                    const float delta = std::max(v, 0.0f) + std::log1p(std::exp(-std::fabs(v)));   // softplus
                    const float xi = ur[i], dx = delta * xi;
                    float* S = &s.ssm[(size_t)i * N];
                    const float* al = Al + (size_t)i * N;
                    float acc = 0.0f;
                    for (int n = 0; n < N; ++n) {
                        S[n] = std::exp(-delta * std::exp(al[n])) * S[n] + dx * Bm[n];
                        acc += S[n] * Cm[n];
                    }
                    y[i] = (acc + Dd[i] * xi) * siluf(z[i]);
                }
            };
            if (nBlk > 1) pool.parallelFor(nBlk, 1, chans);
            else chans(0);
            if (trace) { SsmState t; t.conv = convTrace[(size_t)p]; t.ssm = s.ssm; trace->push_back(std::move(t)); }
        }
        mm(Y.data(), P, wf(Ly.ssm_out.w), Ly.ssm_out.bf16.data(), &Ly.ssm_out.q8, out, In, D, &Ly.ssm_out.tern);
        return;
    }
    const bool par = Hs > 1 && (int64_t)In * N >= 16384 && pool.concurrency() > 1;
    // Kimi Delta Attention: rows [qkv | g_a | b | f_a]; the per-channel decay inputs
    // f_a·f_b and the output-gate inputs g_a·g_b, both [P, inner], as matrix products.
    const bool kda = cfg_.ssm_kda;
    const int Rk = cfg_.ssm_head_dim;
    std::vector<float> KF, KG;
    if (kda) {
        std::vector<float> lo((size_t)P * Rk);
        KF.resize((size_t)P * In); KG.resize((size_t)P * In);
        for (int p = 0; p < P; ++p) std::memcpy(&lo[(size_t)p * Rk], &Z[(size_t)p * W] + Cd + Rk + Hs, sizeof(float) * Rk);
        mm(lo.data(), P, wf(Ly.ssm_x.w), Ly.ssm_x.bf16.data(), &Ly.ssm_x.q8, KF.data(), Rk, In, &Ly.ssm_x.tern);
        for (int p = 0; p < P; ++p) std::memcpy(&lo[(size_t)p * Rk], &Z[(size_t)p * W] + Cd, sizeof(float) * Rk);
        mm(lo.data(), P, wf(Ly.ssm_dt.w), Ly.ssm_dt.bf16.data(), &Ly.ssm_dt.q8, KG.data(), Rk, In, &Ly.ssm_dt.tern);
    }
    for (int p = 0; p < P; ++p) {
        SsmState& s = *st[p];
        // Mamba-2 rows are [z | xBC | dt], Gated DeltaNet rows [qkv | z | b | a].
        const float* z = &Z[(size_t)p * W] + (gdn ? Cd : 0);
        const float* xbc = &Z[(size_t)p * W] + (gdn ? 0 : In);
        const float* dtr = &Z[(size_t)p * W] + (kda ? Cd + Rk : In + Cd);
        // Depthwise causal conv over the K-1 cached inputs and this one, then SiLU;
        // the cache shifts by one input.
        for (int c = 0; c < Cd; ++c) {
            float acc = cb ? cb[c] : 0.0f;
            for (int k = 0; k < K - 1; ++k) acc += cw[(size_t)c * K + k] * s.conv[(size_t)k * Cd + c];
            acc += cw[(size_t)c * K + K - 1] * xbc[c];
            u[(size_t)c] = siluf(acc);
        }
        if (K > 1) {
            std::memmove(s.conv.data(), s.conv.data() + Cd, sizeof(float) * (size_t)(K - 2) * Cd);
            std::memcpy(s.conv.data() + (size_t)(K - 2) * Cd, xbc, sizeof(float) * Cd);
        }
        float* y = &Y[(size_t)p * In];
        if (gdn) {
            // L2-normalize each key head's q (× 1/√N) and k, then the gated delta
            // rule per value head; per-head RMSNorm (shared gain) × SiLU(z).
            float* q = u.data();
            float* kk = q + GN;
            const float* v = kk + GN;
            const float qs = 1.0f / std::sqrt((float)N);
            for (int g = 0; g < cfg_.ssm_groups; ++g) {
                float sq = 0.0f, sk = 0.0f;
                for (int n = 0; n < N; ++n) { sq += q[g * N + n] * q[g * N + n]; sk += kk[g * N + n] * kk[g * N + n]; }
                const float iq = qs / std::sqrt(sq + 1e-6f), ik = 1.0f / std::sqrt(sk + 1e-6f);
                for (int n = 0; n < N; ++n) { q[g * N + n] *= iq; kk[g * N + n] *= ik; }
            }
            const float* braw = dtr;
            const float* araw = dtr + Hs;
            const float* kf = kda ? &KF[(size_t)p * In] : nullptr;
            const float* kgate = kda ? &KG[(size_t)p * In] : nullptr;
            auto ghead = [&](int64_t h) {
                const int g = (int)h / hpg;
                auto softp = [](float x) { return std::max(x, 0.0f) + std::log1p(std::exp(-std::fabs(x))); };
                const float A = -std::exp(Ly.ssm_A_log->data[(size_t)h]);
                // Decay per head, or per key channel for Kimi Delta Attention.
                float alphaV[512];
                std::vector<float> alphaBig;
                float* alpha = alphaV;
                if (N > 512) { alphaBig.resize((size_t)N); alpha = alphaBig.data(); }
                if (kda) {
                    for (int n = 0; n < N; ++n)
                        alpha[n] = std::exp(A * softp(kf[(size_t)h * N + n] + Ly.ssm_dt_bias->data[(size_t)h * N + n]));
                } else {
                    const float a1 = std::exp(A * softp(araw[h] + Ly.ssm_dt_bias->data[(size_t)h]));
                    for (int n = 0; n < N; ++n) alpha[n] = a1;
                }
                const float beta = 1.0f / (1.0f + std::exp(-braw[h]));
                const float* kg = kk + (size_t)g * N;
                const float* qg = q + (size_t)g * N;
                for (int i = 0; i < Pd; ++i) {
                    float* S = &s.ssm[((size_t)h * Pd + i) * N];
                    float kv = 0.0f;
                    for (int n = 0; n < N; ++n) { S[n] *= alpha[n]; kv += S[n] * kg[n]; }
                    const float d = beta * (v[(size_t)h * Pd + i] - kv);
                    float acc = 0.0f;
                    for (int n = 0; n < N; ++n) { S[n] += d * kg[n]; acc += S[n] * qg[n]; }
                    y[(size_t)h * Pd + i] = acc;
                }
                rmsNormVec(y + (size_t)h * Pd, Ly.ssm_norm_g->data.data(), y + (size_t)h * Pd, Pd, cfg_.norm_eps);
                if (kda)
                    for (int i = 0; i < Pd; ++i) y[(size_t)h * Pd + i] *= 1.0f / (1.0f + std::exp(-kgate[(size_t)h * Pd + i]));
                else
                    for (int i = 0; i < Pd; ++i) y[(size_t)h * Pd + i] *= siluf(z[(size_t)h * Pd + i]);
            };
            if (par) pool.parallelFor(Hs, 1, ghead);
            else for (int h = 0; h < Hs; ++h) ghead(h);
            if (trace) trace->push_back(s);
            continue;
        }
        const float* x = u.data();
        const float* Bm = x + In;
        const float* Cm = Bm + GN;
        auto head = [&](int64_t h) {
            const int g = (int)h / hpg;
            const float v = dtr[h] + Ly.ssm_dt_bias->data[(size_t)h];
            const float delta = std::max(v, 0.0f) + std::log1p(std::exp(-std::fabs(v)));   // softplus
            const float a = std::exp(delta * -std::exp(Ly.ssm_A_log->data[(size_t)h]));
            const float Dh = Ly.ssm_D->data[(size_t)h];
            const float* b = Bm + (size_t)g * N;
            const float* c = Cm + (size_t)g * N;
            for (int i = 0; i < Pd; ++i) {
                const float xi = x[(size_t)h * Pd + i], dx = delta * xi;
                float* S = &s.ssm[((size_t)h * Pd + i) * N];
                float acc = 0.0f;
                for (int n = 0; n < N; ++n) { S[n] = a * S[n] + dx * b[n]; acc += S[n] * c[n]; }
                y[(size_t)h * Pd + i] = acc + Dh * xi;
            }
        };
        if (par) pool.parallelFor(Hs, 1, head);
        else for (int h = 0; h < Hs; ++h) head(h);
        // Gate with SiLU(z) and the grouped RMSNorm (after the gate, none, or before it).
        const int nm = cfg_.ssm_norm_mode;
        if (nm != 2) for (int i = 0; i < In; ++i) y[i] *= siluf(z[i]);
        if (nm != 1)
            for (int g = 0; g < ng; ++g)
                rmsNormVec(y + (size_t)g * gs, Ly.ssm_norm_g->data.data() + (size_t)g * gs, y + (size_t)g * gs, gs,
                           cfg_.norm_eps);
        if (nm == 2) for (int i = 0; i < In; ++i) y[i] *= siluf(z[i]);
        if (trace) trace->push_back(s);
    }
    mm(Y.data(), P, wf(Ly.ssm_out.w), Ly.ssm_out.bf16.data(), &Ly.ssm_out.q8, out, In, D, &Ly.ssm_out.tern);
}

std::vector<int> GPT::generate_cached(std::vector<int> prompt, int n_new,
                                      const SampleConfig& sc, int specDraftK) {
    validateGenerationInputs(cfg_, prompt, n_new, sc, specDraftK);
    spec_stats_ = {};
    if (prompt.empty() || n_new == 0 ||
        prompt.size() == static_cast<size_t>(cfg_.max_seq))
        return prompt;

    // Multi-token prediction and the recurrent block's per-pass caches and early
    // exit run on BatchDecoder (token-identical to the paths below).
    if (sc.mtp_draft > 0 || cfg_.recurrent_depth()) {
        BatchDecoder decoder(*this);
        const auto onToken = sc.on_token;
        const int request = decoder.add(prompt, n_new, sc);
        while (decoder.active() > 0) {
            const std::vector<BatchDecoder::Event> events = decoder.step();
            for (const auto& event : events) {
                if (event.id != request || event.token < 0) continue;
                prompt.push_back(event.token);
                if (onToken && !onToken(event.token)) {
                    decoder.cancel(request);
                    break;
                }
            }
        }
        spec_stats_ = decoder.spec_stats();
        depth_stats_ = decoder.depth_stats();
        return prompt;
    }

    // Widths below are the largest over the layers (scratch sizing); the layer
    // loops use each layer's own geometry (Gemma 4 global layers differ).
    const int D = cfg_.d_model, H = cfg_.n_head, Dh = cfg_.max_head_dim();
    const int F = cfg_.max_layer_ff(), V = cfg_.vocab, L = cfg_.n_layer;
    // Grouped-query attention: K/V have KVH heads (KVD wide); query head hd reads
    // KV head hd/group. group==1 (KVH==H, KVD==D) is plain MHA — byte-identical.
    const int KVD = cfg_.max_kv_dim();
    const int QD = cfg_.max_q_dim();                   // query width (Gemma: ≠ D)
    const int OD = cfg_.max_o_dim();                   // attention-output width (MLA: H·v_head_dim)
    const bool mla = cfg_.mla();
    const int CW = mla ? cfg_.mla_cache_dim() : KVD;   // cached floats per position (K; MLA: latent)
    const float scale = cfg_.attn_scale_value(), cap = cfg_.attn_softcap;
    const float embScale = cfg_.embed_factor();
    const float rmul = cfg_.residual_scale();
    std::mt19937 rng(sc.seed);

    // Per-layer K/V caches: [max_seq, D].
    // KV cache: fp32, or int8 + a per-(position, head) absmax scale when
    // int8_kv_cache_ is set. The quantized form stores Dh bytes + one fp scale
    // per head per position instead of 4·Dh bytes — ~3.8× less memory at
    // Dh=64 — which is what dominates footprint at long context. Only one of the
    // two representations is allocated.
    // int4 needs even D and Dh so head slices are byte-aligned (2 codes/byte).
    // MLA quantizes the latent row (latent and rotary key scaled separately); int4
    // needs an even latent width so the key starts on a byte.
    const int R = cfg_.kv_lora_rank, Rd = cfg_.qk_rope_dim;
    const bool kv4 = int4_kv_cache_ && (mla ? R % 2 == 0 : (D % 2 == 0) && (Dh % 2 == 0));
    const bool kv8 = int8_kv_cache_ && !kv4;
    std::vector<std::vector<float>>   Kc(L), Vc(L);      // fp32 path
    std::vector<std::vector<int8_t>>  Kq(L), Vq(L);      // int8 path
    std::vector<std::vector<uint8_t>> Kp4(L), Vp4(L);    // int4 packed path (2/byte)
    std::vector<std::vector<float>>   Ks(L), Vs(L);      // per-(pos,head) scales
    for (int l = 0; l < L; ++l) {
        if (!cfg_.attn_layer(l)) continue;               // Mamba-2 / FFN-only layers keep no KV
        if (mla) {
            if (kv4)      { Kp4[l].resize((size_t)cfg_.max_seq * (CW / 2)); Ks[l].resize((size_t)cfg_.max_seq * 2); }
            else if (kv8) { Kq[l].resize((size_t)cfg_.max_seq * CW);       Ks[l].resize((size_t)cfg_.max_seq * 2); }
            else          Kc[l].resize((size_t)cfg_.max_seq * CW);
            continue;
        }
        if (cfg_.kv_shared(l)) continue;                 // reads its source layer's cache
        const int KVH = cfg_.kv_heads_of(l), KVD = cfg_.kv_dim_of(l);
        if (kv4) {
            Kp4[l].resize((size_t)cfg_.max_seq * (KVD / 2)); Vp4[l].resize((size_t)cfg_.max_seq * (KVD / 2));
            Ks[l].resize((size_t)cfg_.max_seq * KVH); Vs[l].resize((size_t)cfg_.max_seq * KVH);
        } else if (kv8) {
            Kq[l].resize((size_t)cfg_.max_seq * KVD); Vq[l].resize((size_t)cfg_.max_seq * KVD);
            Ks[l].resize((size_t)cfg_.max_seq * KVH); Vs[l].resize((size_t)cfg_.max_seq * KVH);
        } else {
            Kc[l].resize((size_t)cfg_.max_seq * KVD); Vc[l].resize((size_t)cfg_.max_seq * KVD);
        }
    }
    // Symmetric absmax KV codec — the shared, bit-for-bit implementation in
    // vgre/core/kv_quant.h (the paged serving cache uses the same functions).
    auto quant_head  = [](const float* src, int8_t* dst, float& sc, int n) { core::kvQuantInt8(src, dst, sc, n); };
    auto quant_head4 = [](const float* src, uint8_t* packed, float& sc, int off, int n) { core::kvQuantInt4(src, packed, sc, off, n); };
    auto deq4        = [](const uint8_t* packedRow, int gch, float sc) -> float { return core::kvDequantInt4(packedRow, gch, sc); };
    // Mamba-2 layers' recurrent state (conv window + scan state), and the states
    // after each verified row (speculative decoding rolls back to one of them).
    std::vector<SsmState> ssmSt((size_t)L);
    std::vector<std::vector<SsmState>> ssmTrace((size_t)L);
    for (int l = 0; l < L; ++l) if (cfg_.ssm_layer(l)) ssmSt[(size_t)l] = newSsmState();

    // RoPE inverse frequencies (constant across the whole run) + cos/sin scratch,
    // so the token loop never recomputes pow, and cos/sin are computed once per
    // Q/K (not per head). See ropeVec.
    // Per-layer inverse RoPE frequencies (local/global bases, scaling, factors).
    std::vector<std::vector<float>> ropeTab(L);
    for (int l = 0; l < L; ++l) ropeTab[l] = cfg_.rope_inv_freq(l);
    const float mscale = cfg_.rope_mscale();
    std::vector<float> rcos(Dh / 2), rsin(Dh / 2);

    std::vector<float> x(D), h(D), q(QD), k(KVD), v(KVD), attnOut(std::max(QD, OD)), proj(D);
    std::vector<float> parHold;                        // Falcon-H1 ('h'): the SSM half's output
    std::vector<float> mlaScratch, latRows;
    auto mlaRef = [&](int l) {
        MlaCache c;
        if (kv4) { c.q4 = Kp4[l].data(); c.scale = Ks[l].data(); }
        else if (kv8) { c.q8 = Kq[l].data(); c.scale = Ks[l].data(); }
        else c.f = Kc[l].data();
        return c;
    };
    auto mlaStore = [&](int l, int pos, const float* row) {
        mlaStoreRow(row, R, Rd, kv4 || kv8 ? nullptr : &Kc[l][(size_t)pos * CW],
                    kv8 ? &Kq[l][(size_t)pos * CW] : nullptr, kv4 ? &Kp4[l][(size_t)pos * (CW / 2)] : nullptr,
                    kv4 || kv8 ? &Ks[l][(size_t)pos * 2] : nullptr);
    };
    std::vector<float> h2(D), ff(D), logits(V);
    std::vector<float> scores(cfg_.max_seq);

    const bool bf16 = bf16_inference_;
    const bool int8 = int8_inference_;
    const bool tern = ternary_inference_;   // 2-bit packed ternary (BitNet), mul-free
    std::vector<uint16_t> xbf;   // activation scratch for bf16 GEMV
    std::vector<float> i8acc;    // accumulator scratch for int8 GEMV
    // Matrix-vector y[N] = x[K]·W[K,N], dispatching to ternary / int8 / bf16 / fp32.
    // `tw` is the layer weight's 2-bit packed ternary cache (null for the head).
    auto mv = [&](const float* xv, const float* Wf, const uint16_t* Wb,
                  const Q8* q8, float* y, int K, int N, const TernW* tw = nullptr) {
        if (tern && tw) {
            ternary::gemm_packed(1, N, K, xv, tw->packed.data(), tw->scale.data(), y);
        } else if (int8) {
            if (!q8->pk.empty()) w8a8::gemm(xv, 1, q8->pk, y);   // int8 activations
            else gemm_int8_rows(xv, 1, q8->w.data(), q8->scale.data(), y, K, N, i8acc);  // P=1 (per-token)
        } else if (bf16) {
            xbf.resize(K);
            for (int i = 0; i < K; ++i) xbf[i] = f32_to_bf16(xv[i]);
            intree::gemm_bf16_rows(false, false, 1, N, K, xbf.data(), Wb, y, 0, 1);
        } else {
            gemv(xv, Wf, y, K, N);
        }
    };

    // Batched matrix-matrix Y[P,N] = X[P,K]·W[K,N] over P rows at once, fp32 or
    // bf16 weights — the per-element K reduction is identical to `mv` (M-tiling is
    // independent of the K-blocking), so this is bit-identical to P separate `mv`
    // calls while loading each weight once. Used by the batched prefill.
    std::vector<uint16_t> xbfB;   // bf16 activation scratch [P*K]
    std::vector<float> i8accB;    // int8 accumulator scratch [P*N]
    std::vector<float> pliTok((size_t)L * std::max(cfg_.ple_dim, 0));   // one token's per-layer embeddings
    auto mvB = [&](const float* Xf, int P, const float* Wf, const uint16_t* Wb,
                   const Q8* q8, float* Y, int K, int N, const TernW* tw = nullptr) {
        if (tern && tw) {
            ternary::gemm_packed(P, N, K, Xf, tw->packed.data(), tw->scale.data(), Y);
        } else if (int8) {
            if (!q8->pk.empty()) w8a8::gemm(Xf, P, q8->pk, Y);   // int8 activations
            else gemm_int8_rows(Xf, P, q8->w.data(), q8->scale.data(), Y, K, N, i8accB);
        } else if (bf16) {
            xbfB.resize((size_t)P * K);
            for (int i = 0; i < P * K; ++i) xbfB[i] = f32_to_bf16(Xf[i]);
            intree::gemm_bf16_rows(false, false, P, N, K, xbfB.data(), Wb, Y, 0, P);
        } else {
            intree::gemm_f32_threaded(false, false, P, N, K, Xf, Wf, Y);
        }
    };

    // Final RMSNorm of `xv[D]` + LM head → `logits`. Shared by single-token
    // decode and the batched prefill (which applies it to the last row only).
    auto emitLogits = [&](const float* xv) {
        rmsNormVec(xv, final_g_->data.data(), h.data(), D, cfg_.norm_eps);
        if (cfg_.tie_embeddings) {
            // Tied head: logits[v] = Σ_d h[d]·tok_emb[v,d], using the same
            // quantized embedding table as the gather.
            if (tern) {
                ternary::gemm_packed(1, V, D, h.data(),
                                     tok_emb_head_tern_.packed.data(),
                                     tok_emb_head_tern_.scale.data(), logits.data());
            } else if (int8) {
                for (int v = 0; v < V; ++v) {
                    const int8_t* row = &tok_emb_q8_.w[(size_t)v * D];
                    float acc = 0.0f;
                    for (int d = 0; d < D; ++d) acc += h[d] * (float)row[d];
                    logits[v] = acc * tok_emb_q8_.scale[v];
                }
            } else if (bf16) {
                xbf.resize(D);
                for (int d = 0; d < D; ++d) xbf[d] = f32_to_bf16(h[d]);
                intree::gemm_bf16_rows(false, true, 1, V, D, xbf.data(),
                                       tok_emb_bf16_.data(), logits.data(), 0, 1);
            } else {
                intree::gemm_f32_threaded(false, true, 1, V, D, h.data(),
                                          tok_emb_->data.data(), logits.data());
            }
        } else {
            mv(h.data(), lm_head_->data.data(), lm_head_bf16_.data(), &lm_head_q8_, logits.data(), D, V, &lm_head_tern_);
        }
        if (cfg_.logits_scaling > 0.0f)
            for (int i = 0; i < V; ++i) logits[i] /= cfg_.logits_scaling;
        if (cfg_.final_softcap > 0.0f)
            for (int i = 0; i < V; ++i) logits[i] = capScore(logits[i], cfg_.final_softcap);
    };

    // Decode one token at absolute position `pos`; writes next-token logits.
    // `maxLayers` < L runs only the first `maxLayers` transformer blocks and reads
    // out early-exit logits (final RMSNorm + head on that block's hidden state) —
    // used as the DRAFT distribution for early-exit self-speculative decoding. It
    // still writes those layers' KV at `pos` (deterministic; overwritten by the full
    // verify), so drafting stays consistent with the persistent cache.
    auto decode = [&](int token, int pos, int maxLayers = -1) {
        const int Lm = (maxLayers < 0 || maxLayers > L) ? L : maxLayers;
        if (int8) {
            const int8_t* row = &tok_emb_q8_.w[(int64_t)token * D];
            const float s = tok_emb_q8_.scale[token];
            for (int i = 0; i < D; ++i) x[i] = (float)row[i] * s;
        } else if (bf16) {
            const uint16_t* row = &tok_emb_bf16_[(int64_t)token * D];
            for (int i = 0; i < D; ++i) x[i] = bf16_to_f32(row[i]);
        } else {
            std::memcpy(x.data(), &tok_emb_->data[(int64_t)token * D], sizeof(float) * D);
        }
        if (embScale != 1.0f) for (int i = 0; i < D; ++i) x[i] *= embScale;
        if (cfg_.ple_dim > 0) pleInputs(&token, x.data(), 1, pliTok.data(), mvB);
        for (int l = 0; l < Lm; ++l) {
            const Layer& Ly = layers_[l];
            // This layer's attention geometry, and the layer whose K/V cache it
            // reads (itself unless it is a Gemma 4 KV-sharing layer).
            const int Dh = cfg_.head_dim_of(l), KVH = cfg_.kv_heads_of(l), KVD = cfg_.kv_dim_of(l);
            const int QD = cfg_.q_dim_of(l), OD = cfg_.o_dim_of(l), group = H / KVH, F = cfg_.layer_ff(l);
            const int nrot = (int)ropeTab[l].size();
            const int cl = cfg_.kv_source(l);
            const bool ownKV = cl == l;
            const char mixer = cfg_.mixer_of(l);
            if (cfg_.ssm_layer(l)) {                                     // recurrent mixer: advance the state
                rmsNormVec(x.data(), Ly.ln1_g->data.data(), h.data(), D, cfg_.norm_eps);
                SsmState* sp = &ssmSt[(size_t)l];
                ssmRows(Ly, h.data(), 1, &sp, proj.data(), mvB);
                if (Ly.post_attn_g) rmsNormVec(proj.data(), Ly.post_attn_g->data.data(), proj.data(), D, cfg_.norm_eps);
                // Falcon-H1: the attention half reads the same layer input, so the
                // SSM output joins the residual after it.
                if (mixer == 'h') parHold.assign(proj.begin(), proj.begin() + D);
                else for (int i = 0; i < D; ++i) x[i] += rmul * proj[i];
            }
            if (cfg_.attn_layer(l)) {
            rmsNormVec(x.data(), Ly.ln1_g->data.data(), h.data(), D, cfg_.norm_eps);
            if (mla) {
                latRows.resize((size_t)CW);
                mlaProject(Ly, h.data(), 1, &pos, cfg_.rope_layer(l) ? ropeTab[l].data() : nullptr, q.data(), latRows.data(), mvB);
                mlaStore(l, pos, latRows.data());
                mlaAttend(Ly, q.data(), mlaRef(l), cfg_.attn_lo(l, pos), pos, attnOut.data(), mlaScratch);
            } else {
            mv(h.data(), Ly.Wq->data.data(), Ly.Wq_bf16.data(), &Ly.Wq_q8, q.data(), D, QD, &Ly.Wq_tern);
            if (ownKV) {
                mv(h.data(), Ly.Wk->data.data(), Ly.Wk_bf16.data(), &Ly.Wk_q8, k.data(), D, KVD, &Ly.Wk_tern);
                if (Ly.Wv) mv(h.data(), Ly.Wv->data.data(), Ly.Wv_bf16.data(), &Ly.Wv_q8, v.data(), D, KVD, &Ly.Wv_tern);
                else       std::memcpy(v.data(), k.data(), sizeof(float) * KVD);   // k_eq_v: raw key
                if (cfg_.v_norm) headNormPlain(v.data(), KVH, Dh, cfg_.norm_eps);
            }
            if (Ly.bq) {                                 // Q/K/V bias (Qwen2), before RoPE
                for (int i = 0; i < QD;  ++i) q[i] += Ly.bq->data[i];
                for (int i = 0; i < KVD; ++i) { k[i] += Ly.bk->data[i]; v[i] += Ly.bv->data[i]; }
            }
            qkPrep(cfg_, l, Ly.q_norm_g ? Ly.q_norm_g->data.data() : nullptr,
                   Ly.k_norm_g ? Ly.k_norm_g->data.data() : nullptr, q.data(), ownKV ? k.data() : nullptr, H, KVH, Dh, pos,
                   ropeTab[l].data(), nrot, mscale, rcos.data(), rsin.data());
            if (!ownKV) {                                // KV-sharing layer: nothing to write
            } else if (kv4) {                            // 4-bit packed per KV head
                for (int hh = 0; hh < KVH; ++hh) {
                    const int off = hh * Dh;
                    quant_head4(&k[off], &Kp4[cl][(size_t)pos * (KVD / 2)], Ks[cl][(size_t)pos * KVH + hh], off, Dh);
                    quant_head4(&v[off], &Vp4[cl][(size_t)pos * (KVD / 2)], Vs[cl][(size_t)pos * KVH + hh], off, Dh);
                }
            } else if (kv8) {                            // quantize this position's K/V per KV head
                for (int hh = 0; hh < KVH; ++hh) {
                    const int off = hh * Dh;
                    quant_head(&k[off], &Kq[cl][(size_t)pos * KVD + off], Ks[cl][(size_t)pos * KVH + hh], Dh);
                    quant_head(&v[off], &Vq[cl][(size_t)pos * KVD + off], Vs[cl][(size_t)pos * KVH + hh], Dh);
                }
            } else {
                std::memcpy(&Kc[cl][(size_t)pos * KVD], k.data(), sizeof(float) * KVD);
                std::memcpy(&Vc[cl][(size_t)pos * KVD], v.data(), sizeof(float) * KVD);
            }
            // Per-head attention over cached positions 0..pos. The kv4/kv8
            // branches sit outside the innermost loops so the hot path stays tight.
            for (int hd = 0; hd < H; ++hd) {
                const int off  = hd * Dh;               // query-head offset (in QD)
                const int koff = (hd / group) * Dh;     // KV-head offset (in KVD)
                const int ksc  = (hd / group);          // KV-head scale index
                const int lo   = cfg_.attn_lo(l, pos);
                float mx = -1e30f;
                for (int j = lo; j <= pos; ++j) {
                    float s = 0.0f;
                    if (kv4) {
                        const uint8_t* kp = &Kp4[cl][(size_t)j * (KVD / 2)];
                        const float ks = Ks[cl][(size_t)j * KVH + ksc];
                        for (int d = 0; d < Dh; ++d) s += q[off + d] * deq4(kp, koff + d, ks);
                    } else if (kv8) {
                        const int8_t* kj = &Kq[cl][(size_t)j * KVD + koff];
                        const float ks = Ks[cl][(size_t)j * KVH + ksc];
                        for (int d = 0; d < Dh; ++d) s += q[off + d] * ((float)kj[d] * ks);
                    } else {
                        const float* kj = &Kc[cl][(size_t)j * KVD + koff];
                        for (int d = 0; d < Dh; ++d) s += q[off + d] * kj[d];
                    }
                    s = capScore(s * scale, cap); scores[j] = s; if (s > mx) mx = s;
                }
                float sum = 0.0f;
                for (int j = lo; j <= pos; ++j) { scores[j] = std::exp(scores[j] - mx); sum += scores[j]; }
                const float inv = 1.0f / sum;
                if (kv4) {
                    for (int d = 0; d < Dh; ++d) {
                        float acc = 0.0f;
                        for (int j = lo; j <= pos; ++j)
                            acc += scores[j] * inv * deq4(&Vp4[cl][(size_t)j * (KVD / 2)], koff + d, Vs[cl][(size_t)j * KVH + ksc]);
                        attnOut[off + d] = acc;
                    }
                } else if (kv8) {
                    for (int d = 0; d < Dh; ++d) {
                        float acc = 0.0f;
                        for (int j = lo; j <= pos; ++j)
                            acc += scores[j] * inv * ((float)Vq[cl][(size_t)j * KVD + koff + d]
                                                     * Vs[cl][(size_t)j * KVH + ksc]);
                        attnOut[off + d] = acc;
                    }
                } else {
                    for (int d = 0; d < Dh; ++d) {
                        float acc = 0.0f;
                        for (int j = lo; j <= pos; ++j) acc += scores[j] * inv * Vc[cl][(size_t)j * KVD + koff + d];
                        attnOut[off + d] = acc;
                    }
                }
            }
            }
            if (cfg_.attn_out_gate) attnGateRows(Ly, h.data(), 1, attnOut.data(), mvB);
            if (Ly.attn_sub_g)                                           // BitNet SubLN (in place)
                rmsNormVec(attnOut.data(), Ly.attn_sub_g->data.data(), attnOut.data(), QD, cfg_.norm_eps);
            mv(attnOut.data(), Ly.Wo->data.data(), Ly.Wo_bf16.data(), &Ly.Wo_q8, proj.data(), OD, D, &Ly.Wo_tern);
            if (Ly.post_attn_g)                                          // Gemma sandwich norm
                rmsNormVec(proj.data(), Ly.post_attn_g->data.data(), proj.data(), D, cfg_.norm_eps);
            for (int i = 0; i < D; ++i) x[i] += rmul * proj[i];           // residual
            }
            if (mixer == 'h') for (int i = 0; i < D; ++i) x[i] += rmul * parHold[(size_t)i];
            if (cfg_.ffn_of(l) != '-') {
            rmsNormVec(x.data(), Ly.ln2_g->data.data(), h2.data(), D, cfg_.norm_eps);
            if (cfg_.moe_layer(l)) moeRows(Ly, h2.data(), x.data(), 1, ff.data(), mvB);
            else                   ffnRows(Ly, h2.data(), 1, F, ff.data(), mvB);
            if (Ly.post_ffn_g)                                           // Gemma sandwich norm
                rmsNormVec(ff.data(), Ly.post_ffn_g->data.data(), ff.data(), D, cfg_.norm_eps);
            for (int i = 0; i < D; ++i) x[i] += rmul * ff[i];             // residual
            }
            if (cfg_.ple_dim > 0) pleLayer(Ly, l, x.data(), pliTok.data(), 1, mvB);
            if (Ly.layer_scalar) for (int i = 0; i < D; ++i) x[i] *= Ly.layer_scalar->data[0];   // Gemma 4
        }
        emitLogits(x.data());
    };

    // Batched prefill: process the whole prompt at once so each weight is loaded
    // ONCE across all P tokens (a threaded, cache-tiled GEMM per projection)
    // instead of P weight-bound GEMVs. Only the projection GEMMs are batched;
    // RoPE, the fp32-KV write, and the per-row causal attention reuse decode's
    // exact math, so the result is bit-identical to sequential prefill. Supported
    // for fp32/bf16 weights with the fp32 KV cache (int8 weights / quantized KV
    // fall back to sequential decode).
    // Batched forward of `toks` at absolute positions startPos..startPos+P-1:
    // fills the fp32 KV cache and leaves each token's final hidden state in `Xb`
    // (P*D, caller-sized). Each projection is one GEMM over all P tokens (weights
    // loaded once); RoPE, the KV write, and the per-row causal attention (over
    // cache 0..startPos+p) reuse decode's exact math, so it is bit-identical to
    // decoding the P tokens one at a time from position startPos. The caller
    // applies the LM head to whichever rows it needs. Used by both the prompt
    // prefill (startPos=0, last row) and speculative verification (startPos=pos,
    // all rows).
    auto run_chunk = [&](const std::vector<int>& toks, int startPos, std::vector<float>& Xb, bool traceSsm = false) {
        const int P = (int)toks.size();
        std::vector<float> Hn((size_t)P * D);
        std::vector<float> Qb((size_t)P * QD), Kb((size_t)P * KVD), Vb((size_t)P * KVD);
        std::vector<float> Ao((size_t)P * std::max(QD, OD)), Pj((size_t)P * D);
        std::vector<float> Fb((size_t)P * D);
        std::vector<float> parHold;                    // Falcon-H1 ('h'): the SSM half's output
        std::vector<float> sc2(cfg_.max_seq);
        for (int p = 0; p < P; ++p) {                        // embed (match decode)
            float* xr = &Xb[(size_t)p * D];
            const int token = toks[p];
            if (int8) { const int8_t* row = &tok_emb_q8_.w[(int64_t)token * D];
                        const float s = tok_emb_q8_.scale[token];
                        for (int d = 0; d < D; ++d) xr[d] = (float)row[d] * s; }
            else if (bf16) { const uint16_t* row = &tok_emb_bf16_[(int64_t)token * D];
                        for (int d = 0; d < D; ++d) xr[d] = bf16_to_f32(row[d]); }
            else      { std::memcpy(xr, &tok_emb_->data[(int64_t)token * D], sizeof(float) * D); }
            if (embScale != 1.0f) for (int d = 0; d < D; ++d) xr[d] *= embScale;
        }
        std::vector<float> pliB;
        if (cfg_.ple_dim > 0) {
            pliB.resize((size_t)P * L * cfg_.ple_dim);
            pleInputs(toks.data(), Xb.data(), P, pliB.data(), mvB);
        }
        for (int l = 0; l < L; ++l) {
            const Layer& Ly = layers_[l];
            // This layer's attention geometry, and the layer whose K/V cache it
            // reads (itself unless it is a Gemma 4 KV-sharing layer).
            const int Dh = cfg_.head_dim_of(l), KVH = cfg_.kv_heads_of(l), KVD = cfg_.kv_dim_of(l);
            const int QD = cfg_.q_dim_of(l), OD = cfg_.o_dim_of(l), group = H / KVH, F = cfg_.layer_ff(l);
            const int nrot = (int)ropeTab[l].size();
            const int cl = cfg_.kv_source(l);
            const bool ownKV = cl == l;
            const char mixer = cfg_.mixer_of(l);
            if (cfg_.ssm_layer(l)) {                                         // recurrent mixer: the rows advance the state in order
                for (int p = 0; p < P; ++p)
                    rmsNormVec(&Xb[(size_t)p * D], Ly.ln1_g->data.data(), &Hn[(size_t)p * D], D, cfg_.norm_eps);
                std::vector<SsmState*> sp((size_t)P, &ssmSt[(size_t)l]);
                ssmTrace[(size_t)l].clear();
                ssmRows(Ly, Hn.data(), P, sp.data(), Pj.data(), mvB, traceSsm ? &ssmTrace[(size_t)l] : nullptr);
                if (Ly.post_attn_g)
                    for (int p = 0; p < P; ++p)
                        rmsNormVec(&Pj[(size_t)p * D], Ly.post_attn_g->data.data(), &Pj[(size_t)p * D], D, cfg_.norm_eps);
                if (mixer == 'h') parHold.assign(Pj.begin(), Pj.begin() + (size_t)P * D);   // Falcon-H1: after attention
                else for (int i = 0; i < P * D; ++i) Xb[i] += rmul * Pj[i];
            }
            if (cfg_.attn_layer(l)) {
            for (int p = 0; p < P; ++p)
                rmsNormVec(&Xb[(size_t)p * D], Ly.ln1_g->data.data(), &Hn[(size_t)p * D], D, cfg_.norm_eps);
            if (mla) {
                // Latent rows go into the cache at their absolute positions.
                std::vector<int> ps((size_t)P);
                for (int p = 0; p < P; ++p) ps[(size_t)p] = startPos + p;
                latRows.resize((size_t)P * CW);
                mlaProject(Ly, Hn.data(), P, ps.data(), cfg_.rope_layer(l) ? ropeTab[l].data() : nullptr, Qb.data(), latRows.data(), mvB);
                for (int p = 0; p < P; ++p) mlaStore(l, startPos + p, &latRows[(size_t)p * CW]);
                const MlaCache ref = mlaRef(l);
                for (int p = 0; p < P; ++p) {
                    const int ap = startPos + p;
                    mlaAttend(Ly, &Qb[(size_t)p * QD], ref, cfg_.attn_lo(l, ap), ap, &Ao[(size_t)p * OD], mlaScratch);
                }
            } else {
            mvB(Hn.data(), P, Ly.Wq->data.data(), Ly.Wq_bf16.data(), &Ly.Wq_q8, Qb.data(), D, QD, &Ly.Wq_tern);
            if (ownKV) {
                mvB(Hn.data(), P, Ly.Wk->data.data(), Ly.Wk_bf16.data(), &Ly.Wk_q8, Kb.data(), D, KVD, &Ly.Wk_tern);
                if (Ly.Wv) mvB(Hn.data(), P, Ly.Wv->data.data(), Ly.Wv_bf16.data(), &Ly.Wv_q8, Vb.data(), D, KVD, &Ly.Wv_tern);
                else       std::memcpy(Vb.data(), Kb.data(), sizeof(float) * (size_t)P * KVD);   // k_eq_v
                if (cfg_.v_norm)
                    for (int p = 0; p < P; ++p) headNormPlain(&Vb[(size_t)p * KVD], KVH, Dh, cfg_.norm_eps);
            }
            if (Ly.bq) {                                 // Q/K/V bias (Qwen2), before RoPE
                for (int p = 0; p < P; ++p) {
                    float* qq = &Qb[(size_t)p * QD]; float* kk = &Kb[(size_t)p * KVD]; float* vv = &Vb[(size_t)p * KVD];
                    for (int i = 0; i < QD;  ++i) qq[i] += Ly.bq->data[i];
                    for (int i = 0; i < KVD; ++i) { kk[i] += Ly.bk->data[i]; vv[i] += Ly.bv->data[i]; }
                }
            }
            for (int p = 0; p < P; ++p) {
                const int ap = startPos + p;                 // absolute position
                qkPrep(cfg_, l, Ly.q_norm_g ? Ly.q_norm_g->data.data() : nullptr,
                       Ly.k_norm_g ? Ly.k_norm_g->data.data() : nullptr, &Qb[(size_t)p * QD],
                       ownKV ? &Kb[(size_t)p * KVD] : nullptr, H, KVH, Dh, ap, ropeTab[l].data(), nrot, mscale,
                       rcos.data(), rsin.data());
                if (!ownKV) continue;
                std::memcpy(&Kc[l][(size_t)ap * KVD], &Kb[(size_t)p * KVD], sizeof(float) * KVD);
                std::memcpy(&Vc[l][(size_t)ap * KVD], &Vb[(size_t)p * KVD], sizeof(float) * KVD);
            }
            for (int p = 0; p < P; ++p) {                    // per-row causal attention over 0..startPos+p
                const int ap = startPos + p;
                const float* qr = &Qb[(size_t)p * QD];
                float* aor = &Ao[(size_t)p * QD];
                for (int hd = 0; hd < H; ++hd) {
                    const int off  = hd * Dh;
                    const int koff = (hd / group) * Dh;      // KV head for this query head
                    const int lo = cfg_.attn_lo(l, ap);
                    float mx = -1e30f;
                    for (int j = lo; j <= ap; ++j) {
                        const float* kj = &Kc[cl][(size_t)j * KVD + koff];
                        float s = 0.0f; for (int d = 0; d < Dh; ++d) s += qr[off + d] * kj[d];
                        s = capScore(s * scale, cap); sc2[j] = s; if (s > mx) mx = s;
                    }
                    float sum = 0.0f;
                    for (int j = lo; j <= ap; ++j) { sc2[j] = std::exp(sc2[j] - mx); sum += sc2[j]; }
                    const float inv = 1.0f / sum;
                    for (int d = 0; d < Dh; ++d) {
                        float acc = 0.0f;
                        for (int j = lo; j <= ap; ++j) acc += sc2[j] * inv * Vc[cl][(size_t)j * KVD + koff + d];
                        aor[off + d] = acc;
                    }
                }
            }
            }
            if (cfg_.attn_out_gate) attnGateRows(Ly, Hn.data(), P, Ao.data(), mvB);
            if (Ly.attn_sub_g)                                              // BitNet SubLN (per row, in place)
                for (int p = 0; p < P; ++p)
                    rmsNormVec(&Ao[(size_t)p * QD], Ly.attn_sub_g->data.data(), &Ao[(size_t)p * QD], QD, cfg_.norm_eps);
            mvB(Ao.data(), P, Ly.Wo->data.data(), Ly.Wo_bf16.data(), &Ly.Wo_q8, Pj.data(), OD, D, &Ly.Wo_tern);
            if (Ly.post_attn_g)                                             // Gemma sandwich norm
                for (int p = 0; p < P; ++p)
                    rmsNormVec(&Pj[(size_t)p * D], Ly.post_attn_g->data.data(), &Pj[(size_t)p * D], D, cfg_.norm_eps);
            for (int i = 0; i < P * D; ++i) Xb[i] += rmul * Pj[i];  // residual
            }
            if (mixer == 'h') for (int i = 0; i < P * D; ++i) Xb[i] += rmul * parHold[(size_t)i];
            if (cfg_.ffn_of(l) != '-') {
            for (int p = 0; p < P; ++p)
                rmsNormVec(&Xb[(size_t)p * D], Ly.ln2_g->data.data(), &Hn[(size_t)p * D], D, cfg_.norm_eps);
            if (cfg_.moe_layer(l)) moeRows(Ly, Hn.data(), Xb.data(), P, Fb.data(), mvB);
            else                   ffnRows(Ly, Hn.data(), P, F, Fb.data(), mvB);
            if (Ly.post_ffn_g)                                              // Gemma sandwich norm
                for (int p = 0; p < P; ++p)
                    rmsNormVec(&Fb[(size_t)p * D], Ly.post_ffn_g->data.data(), &Fb[(size_t)p * D], D, cfg_.norm_eps);
            for (int i = 0; i < P * D; ++i) Xb[i] += rmul * Fb[i];  // residual
            }
            if (cfg_.ple_dim > 0) pleLayer(Ly, l, Xb.data(), pliB.data(), P, mvB);
            if (Ly.layer_scalar) for (int i = 0; i < P * D; ++i) Xb[i] *= Ly.layer_scalar->data[0];   // Gemma 4
        }
    };

    int pos = 0;
    const bool canBatch = batched_prefill_ && !kv4 && !kv8 &&
                          prompt.size() > 1 && (int64_t)prompt.size() <= cfg_.max_seq;
    if (canBatch) {
        std::vector<float> Xpf((size_t)prompt.size() * D);
        run_chunk(prompt, 0, Xpf);
        emitLogits(&Xpf[(size_t)(prompt.size() - 1) * D]);   // logits after the last prompt token
        pos = (int)prompt.size();
    } else {
        for (size_t i = 0; i < prompt.size(); ++i) decode(prompt[i], pos++);  // sequential prefill
    }

    // ── Speculative decoding (lossless greedy) ───────────────────────────────
    // A cheap bigram drafter proposes a run of tokens; one batched forward
    // verifies them all at once. Accepted drafts keep the KV that batch already
    // wrote (never recomputed); a mismatch simply stops the run and the next
    // iteration decodes the correct token, overwriting the stale cache slots. The
    // emitted tokens are exactly the greedy argmax at every step, so the output is
    // identical to the greedy plain loop — only fewer forward passes when drafts
    // hit. Greedy + fp32/bf16 weights (canBatch) only; otherwise the plain loop.
    auto argmaxV = [](const float* p, int n) { int b = 0; for (int j = 1; j < n; ++j) if (p[j] > p[b]) b = j; return b; };
    const bool greedySpec = (sc.temperature <= 0.0f) && (sc.top_k <= 0) && (sc.top_p >= 1.0f);
    if (specDraftK > 0 && greedySpec && canBatch) {
        // Prompt-lookup drafter: to guess the continuation after the current
        // token, find the most recent earlier occurrence of the last few tokens
        // (longest context first) in the running sequence and copy what followed
        // it. No draft model — cheap and very effective on repetitive output
        // (code, structured text, summaries that echo the prompt).
        auto draftLookup = [&](const std::vector<int>& seq, int room) {
            std::vector<int> d;
            const int S = (int)seq.size();
            const int maxNg = std::min(3, S - 1);
            for (int ng = maxNg; ng >= 1 && d.empty(); --ng) {
                for (int j = S - ng - 1; j >= 0; --j) {       // most recent match first
                    bool ok = true;
                    for (int t = 0; t < ng; ++t)
                        if (seq[j + t] != seq[S - ng + t]) { ok = false; break; }
                    if (!ok) continue;
                    for (int t = 0; t < room && j + ng + t < S; ++t) d.push_back(seq[j + ng + t]);
                    break;
                }
            }
            return d;
        };
        int produced = 0;
        std::vector<float> Lrow, Xv;
        while (produced < n_new && pos < cfg_.max_seq) {
            // `logits` predicts position `pos`. Emit its greedy token and cache it.
            const int cur = argmaxV(logits.data(), V);
            prompt.push_back(cur);
            if (sc.on_token && !sc.on_token(cur)) return prompt;
            decode(cur, pos++); ++produced;                  // updates `logits` to predict the new `pos`
            if (produced >= n_new || pos >= cfg_.max_seq) break;

            // The dist predicting position `pos` (before ANY drafter/verify clobbers
            // the `logits` member) — the acceptance test for the first draft.
            std::vector<float> pred0(logits);

            // Draft the likely continuation. Mamba-2 states are kept so drafting and
            // rejected drafts can be undone (attention KV slots are just overwritten).
            const int room = std::min(specDraftK, cfg_.max_seq - pos);
            std::vector<int> drafts;
            std::vector<SsmState> ssmSnap;
            if (cfg_.has_ssm()) ssmSnap = ssmSt;
            if (sc.early_exit_draft > 0 && sc.early_exit_draft < L) {
                // Early-exit self-speculative: autoregress `room` tokens through only
                // the first E layers (cheap), reading out early-exit logits. Each
                // `decode(...,E)` clobbers `logits` (hence pred0 saved above) and
                // writes transient early-layer KV that the full verify overwrites.
                const int E = sc.early_exit_draft;
                int tk = cur, dp = pos - 1;
                for (int i = 0; i < room; ++i) {
                    decode(tk, dp, E);
                    tk = argmaxV(logits.data(), V);
                    drafts.push_back(tk);
                    ++dp;
                }
                if (cfg_.has_ssm()) ssmSt = ssmSnap;         // undo the draft layers' state updates
            } else {
                drafts = draftLookup(prompt, room);          // prompt-lookup drafter
            }
            if (drafts.empty()) continue;                    // no draft → next iteration

            // One batched forward verifies all drafts at positions pos..pos+Kd-1.
            const int Kd = (int)drafts.size();
            Lrow.assign((size_t)Kd * V, 0.0f);
            Xv.assign((size_t)Kd * D, 0.0f);
            run_chunk(drafts, pos, Xv, /*traceSsm=*/true);
            for (int i = 0; i < Kd; ++i) {
                emitLogits(&Xv[(size_t)i * D]);
                std::memcpy(&Lrow[(size_t)i * V], logits.data(), sizeof(float) * V);
            }
            // draft[i] (for position pos+i) is correct iff it equals the greedy
            // token of the logits predicting pos+i: pred0 for i==0, else Lrow[i-1].
            // Accept the longest matching prefix.
            int acc = 0;
            for (int i = 0; i < Kd; ++i) {
                const float* pred = (i == 0) ? pred0.data() : &Lrow[(size_t)(i - 1) * V];
                if (drafts[i] != argmaxV(pred, V)) break;
                ++acc;
            }
            // Mamba-2 states: those after the last accepted draft (or before the verify).
            if (cfg_.has_ssm())
                for (int l = 0; l < L; ++l)
                    if (cfg_.ssm_layer(l)) ssmSt[(size_t)l] = acc > 0 ? ssmTrace[(size_t)l][(size_t)acc - 1] : ssmSnap[(size_t)l];
            // Accepted drafts: KV already correct in the cache (written by run_chunk
            // at pos..pos+acc-1) → reuse, just record + advance.
            for (int i = 0; i < acc && produced < n_new && pos < cfg_.max_seq; ++i) {
                prompt.push_back(drafts[i]);
                ++pos; ++produced;
                if (sc.on_token && !sc.on_token(drafts[i])) return prompt;
            }
            // Restore `logits` to predict the new `pos`: pred0 if nothing was
            // accepted (emitLogits clobbered it), else Lrow[acc-1].
            std::memcpy(logits.data(), acc > 0 ? &Lrow[(size_t)(acc - 1) * V] : pred0.data(),
                        sizeof(float) * V);
        }
        return prompt;
    }

    for (int step = 0; step < n_new && pos < cfg_.max_seq; ++step) {
        const int next = sampleToken(logits, prompt, sc, rng);
        prompt.push_back(next);
        if (sc.on_token && !sc.on_token(next)) break;
        decode(next, pos++);
    }
    return prompt;
}

void GPT::set_int8_inference(bool on) {
    int8_inference_ = on;
    if (on) { bf16_inference_ = false; ternary_inference_ = false; }   // mutually exclusive
    if (!on) return;
    const int D = cfg_.d_model, V = cfg_.vocab;
    // Per-ROW symmetric int8 quantization of a [R,C] table (one scale per row).
    auto quantRows = [](const std::vector<float>& W, int R, int C, Q8& q) {
        if ((int64_t)q.w.size() == (int64_t)R * C) return;
        q.w.resize((size_t)R * C);
        q.scale.resize(R);
        for (int r = 0; r < R; ++r) {
            float amax = 0.0f;
            for (int c = 0; c < C; ++c) amax = std::max(amax, std::fabs(W[(size_t)r * C + c]));
            const float s = amax > 0.0f ? amax / 127.0f : 1.0f;
            q.scale[r] = s;
            const float inv = 1.0f / s;
            for (int c = 0; c < C; ++c) {
                int v = (int)std::lround(W[(size_t)r * C + c] * inv);
                q.w[(size_t)r * C + c] = (int8_t)std::max(-127, std::min(127, v));
            }
        }
    };
    quantRows(tok_emb_->data, V, D, tok_emb_q8_);   // embedding gather + tied head
    // Per-output-channel symmetric int8 quantization of a [K,N] weight.
    const bool act = int8_activations_;
    auto quant = [act](const std::vector<float>& W, int K, int N, Q8& q) {
        if ((int64_t)q.w.size() == (int64_t)K * N) {   // already built
            if (act && q.pk.empty()) w8a8::pack(q.w.data(), q.scale.data(), K, N, q.pk);
            if (!act) q.pk = w8a8::Packed{};
            return;
        }
        q.w.resize((size_t)K * N);
        q.scale.resize(N);
        for (int n = 0; n < N; ++n) {
            float amax = 0.0f;
            for (int k = 0; k < K; ++k) amax = std::max(amax, std::fabs(W[(size_t)k * N + n]));
            const float s = amax > 0.0f ? amax / 127.0f : 1.0f;
            q.scale[n] = s;
            const float inv = 1.0f / s;
            for (int k = 0; k < K; ++k) {
                int v = (int)std::lround(W[(size_t)k * N + n] * inv);
                v = std::max(-127, std::min(127, v));
                q.w[(size_t)k * N + n] = (int8_t)v;
            }
        }
        if (act) w8a8::pack(q.w.data(), q.scale.data(), K, N, q.pk);
    };
    auto qv = [&](const Var& w, Q8& q) { if (w) quant(w->data, (int)w->shape[0], (int)w->shape[1], q); };
    for (Layer* Lp : allLayers()) {
        Layer& L = *Lp;
        qv(L.Wq, L.Wq_q8); qv(L.Wk, L.Wk_q8); qv(L.Wv, L.Wv_q8); qv(L.Wo, L.Wo_q8);
        qv(L.Wgate, L.Wgate_q8); qv(L.Wup, L.Wup_q8); qv(L.Wdown, L.Wdown_q8);
        qv(L.q_a.w, L.q_a.q8); qv(L.kv_a.w, L.kv_a.q8); qv(L.k_pe.w, L.k_pe.q8);
        for (auto& E : L.experts) { qv(E.gate.w, E.gate.q8); qv(E.up.w, E.up.q8); qv(E.down.w, E.down.q8); }
        qv(L.ple_gate.w, L.ple_gate.q8); qv(L.ple_out.w, L.ple_out.q8);
        qv(L.ssm_in.w, L.ssm_in.q8); qv(L.ssm_out.w, L.ssm_out.q8); qv(L.ssm_x.w, L.ssm_x.q8); qv(L.ssm_dt.w, L.ssm_dt.q8); qv(L.attn_gate.w, L.attn_gate.q8);
        qv(L.moe_lat_in.w, L.moe_lat_in.q8); qv(L.moe_lat_out.w, L.moe_lat_out.q8);
    }
    for (auto& M : mtp_) qv(M.eh.w, M.eh.q8);
    if (ple_emb_.w) {                                   // per-layer embeddings: table per row
        quantRows(ple_emb_.w->data, V, (int)ple_emb_.w->shape[1], ple_emb_.q8);
        qv(ple_proj_.w, ple_proj_.q8);
    }
    if (lm_head_) quant(lm_head_->data, D, V, lm_head_q8_);   // untied head; tied uses tok_emb_q8_
}

void GPT::set_int8_activations(bool on) {
    int8_activations_ = on;
    // (re)build: packs every int8 weight for W8A8, or drops the packed copies
    if (on || int8_inference_) set_int8_inference(true);
}

void GPT::set_ternary_inference(bool on) {
    ternary_inference_ = on;
    if (on) { bf16_inference_ = false; int8_inference_ = false; }   // mutually exclusive
    if (!on) return;
    const int D = cfg_.d_model;
    // Ternary-quantize a [K,N] weight (per-column scale) and pack it 4 codes/byte.
    // Idempotent — skip if already built.
    auto quant = [](const std::vector<float>& W, int K, int N, TernW& t) {
        if ((int64_t)t.packed.size() == ternary::packedBytes(K, N)) return;
        std::vector<int8_t> codes((size_t)K * N);
        t.scale.resize((size_t)N);
        ternary::quantize(K, N, W.data(), codes.data(), t.scale.data());
        t.packed.resize((size_t)ternary::packedBytes(K, N));
        ternary::pack2bit(K, N, codes.data(), t.packed.data());
    };
    auto tv = [&](const Var& w, TernW& t) { if (w) quant(w->data, (int)w->shape[0], (int)w->shape[1], t); };
    for (Layer* Lp : allLayers()) {
        Layer& L = *Lp;
        tv(L.Wq, L.Wq_tern); tv(L.Wk, L.Wk_tern); tv(L.Wv, L.Wv_tern); tv(L.Wo, L.Wo_tern);
        tv(L.Wgate, L.Wgate_tern); tv(L.Wup, L.Wup_tern); tv(L.Wdown, L.Wdown_tern);
        tv(L.q_a.w, L.q_a.tern); tv(L.kv_a.w, L.kv_a.tern); tv(L.k_pe.w, L.k_pe.tern);
        for (auto& E : L.experts) { tv(E.gate.w, E.gate.tern); tv(E.up.w, E.up.tern); tv(E.down.w, E.down.tern); }
        tv(L.ple_gate.w, L.ple_gate.tern); tv(L.ple_out.w, L.ple_out.tern);
        tv(L.ssm_in.w, L.ssm_in.tern); tv(L.ssm_out.w, L.ssm_out.tern); tv(L.ssm_x.w, L.ssm_x.tern); tv(L.ssm_dt.w, L.ssm_dt.tern); tv(L.attn_gate.w, L.attn_gate.tern);
        tv(L.moe_lat_in.w, L.moe_lat_in.tern); tv(L.moe_lat_out.w, L.moe_lat_out.tern);
    }
    for (auto& M : mtp_) tv(M.eh.w, M.eh.tern);
    tv(ple_proj_.w, ple_proj_.tern);     // the PLE table stays fp32 (gathered, like tok_emb)
    // Output head — the single largest GEMM at model scale. Untied: lm_head [D,V].
    // Tied: ternarize tok_embᵀ into a SEPARATE [D,V] cache so tok_emb itself stays
    // fp32 for the embedding gather.
    const int V = cfg_.vocab;
    if (lm_head_) {
        quant(lm_head_->data, D, V, lm_head_tern_);
    } else if ((int64_t)tok_emb_head_tern_.packed.size() != ternary::packedBytes(D, V)) {
        std::vector<float> wt((size_t)D * V);            // tok_emb [V,D] → [D,V]
        for (int vv = 0; vv < V; ++vv)
            for (int d = 0; d < D; ++d)
                wt[(size_t)d * V + vv] = tok_emb_->data[(size_t)vv * D + d];
        quant(wt, D, V, tok_emb_head_tern_);
    }
}

void GPT::drop_fp32_weights() {
    if (!bf16_inference_ && !int8_inference_ && !ternary_inference_)
        throw std::runtime_error("drop_fp32_weights: enable bf16/int8/ternary inference first");
    auto freeData = [](Var& v) { if (v) { std::vector<float>().swap(v->data); std::vector<float>().swap(v->grad); } };
    // Ternary mode has no quantized embedding table, so the decode gather still
    // reads tok_emb_ fp32 — keep it (bf16/int8 have tok_emb_bf16_/tok_emb_q8_).
    // The tied ternary head uses a separate packed copy (tok_emb_head_tern_), so
    // keeping tok_emb_ costs nothing extra there.
    if (!ternary_inference_) freeData(tok_emb_);
    freeData(lm_head_);   // null when tied; ternary untied head is in lm_head_tern_
    for (auto& M : mtp_) freeData(M.eh.w);
    for (Layer* Lp : allLayers()) {
        Layer& L = *Lp;
        freeData(L.Wq); freeData(L.Wk); freeData(L.Wv); freeData(L.Wo);
        freeData(L.Wgate); freeData(L.Wup); freeData(L.Wdown);
        for (auto& E : L.experts) { freeData(E.gate.w); freeData(E.up.w); freeData(E.down.w); }
        // MLA: the latent up-projections W_uk/W_uv stay fp32 (absorbed attention reads them).
        freeData(L.q_a.w); freeData(L.kv_a.w); freeData(L.k_pe.w);
        freeData(L.ple_gate.w); freeData(L.ple_out.w);
        freeData(L.ssm_in.w); freeData(L.ssm_out.w);       // conv taps, A, D, dt bias stay fp32
        freeData(L.ssm_x.w); freeData(L.ssm_dt.w);
        freeData(L.moe_lat_in.w); freeData(L.moe_lat_out.w);
        freeData(L.attn_gate.w);
    }
    freeData(ple_proj_.w);
    if (!ternary_inference_) freeData(ple_emb_.w);       // gathered from its bf16/int8 copy
    fp32_dropped_ = true;  // model is serve-only now (norm gains kept fp32)
}

void GPT::set_bf16_inference(bool on) {
    bf16_inference_ = on;
    if (on) { int8_inference_ = false; ternary_inference_ = false; }   // mutually exclusive
    if (!on) return;
    auto toBf16 = [](const std::vector<float>& src, std::vector<uint16_t>& dst) {
        if (dst.size() == src.size()) return;     // already built
        dst.resize(src.size());
        for (size_t i = 0; i < src.size(); ++i) dst[i] = f32_to_bf16(src[i]);
    };
    toBf16(tok_emb_->data, tok_emb_bf16_);
    if (lm_head_) toBf16(lm_head_->data, lm_head_bf16_);   // untied head; tied uses tok_emb_bf16_
    auto bv = [&](const Var& w, std::vector<uint16_t>& dst) { if (w) toBf16(w->data, dst); };
    for (auto& M : mtp_) bv(M.eh.w, M.eh.bf16);
    for (Layer* Lp : allLayers()) {
        Layer& L = *Lp;
        bv(L.Wq, L.Wq_bf16); bv(L.Wk, L.Wk_bf16); bv(L.Wv, L.Wv_bf16); bv(L.Wo, L.Wo_bf16);
        bv(L.Wgate, L.Wgate_bf16); bv(L.Wup, L.Wup_bf16); bv(L.Wdown, L.Wdown_bf16);
        bv(L.q_a.w, L.q_a.bf16); bv(L.kv_a.w, L.kv_a.bf16); bv(L.k_pe.w, L.k_pe.bf16);
        for (auto& E : L.experts) { bv(E.gate.w, E.gate.bf16); bv(E.up.w, E.up.bf16); bv(E.down.w, E.down.bf16); }
        bv(L.ple_gate.w, L.ple_gate.bf16); bv(L.ple_out.w, L.ple_out.bf16);
        bv(L.ssm_in.w, L.ssm_in.bf16); bv(L.ssm_out.w, L.ssm_out.bf16); bv(L.ssm_x.w, L.ssm_x.bf16); bv(L.ssm_dt.w, L.ssm_dt.bf16); bv(L.attn_gate.w, L.attn_gate.bf16);
        bv(L.moe_lat_in.w, L.moe_lat_in.bf16); bv(L.moe_lat_out.w, L.moe_lat_out.bf16);
    }
    bv(ple_emb_.w, ple_emb_.bf16);
    bv(ple_proj_.w, ple_proj_.bf16);
}

std::vector<std::pair<std::string, Var>> GPT::named_parameters() {
    std::vector<std::pair<std::string, Var>> out;
    out.emplace_back("tok_emb", tok_emb_);
    auto addLayer = [&out](const std::string& pre, const Layer& L) {
        if (L.ln1_g) out.emplace_back(pre + "ln1_g", L.ln1_g);
        if (L.ssm_in.w) {                  // Mamba-2 / Gated DeltaNet / Mamba-1 mixer
            out.emplace_back(pre + "ssm_in", L.ssm_in.w);
            out.emplace_back(pre + "ssm_conv_w", L.ssm_conv_w);
            if (L.ssm_conv_b) out.emplace_back(pre + "ssm_conv_b", L.ssm_conv_b);
            if (L.ssm_x.w) out.emplace_back(pre + "ssm_x", L.ssm_x.w);
            if (L.ssm_dt_norm_g) out.emplace_back(pre + "ssm_dt_norm_g", L.ssm_dt_norm_g);
            if (L.ssm_b_norm_g) out.emplace_back(pre + "ssm_b_norm_g", L.ssm_b_norm_g);
            if (L.ssm_c_norm_g) out.emplace_back(pre + "ssm_c_norm_g", L.ssm_c_norm_g);
            if (L.ssm_dt.w) out.emplace_back(pre + "ssm_dt", L.ssm_dt.w);
            out.emplace_back(pre + "ssm_dt_bias", L.ssm_dt_bias);
            out.emplace_back(pre + "ssm_A_log", L.ssm_A_log);
            if (L.ssm_D) out.emplace_back(pre + "ssm_D", L.ssm_D);
            if (L.ssm_norm_g) out.emplace_back(pre + "ssm_norm_g", L.ssm_norm_g);
            out.emplace_back(pre + "ssm_out", L.ssm_out.w);
        }
        if (L.q_a.w) { out.emplace_back(pre + "q_a", L.q_a.w);
                       out.emplace_back(pre + "q_a_norm_g", L.q_a_norm_g); }
        if (L.Wq) out.emplace_back(pre + "Wq", L.Wq);
        if (L.Wk) out.emplace_back(pre + "Wk", L.Wk);
        if (L.Wv) out.emplace_back(pre + "Wv", L.Wv);
        if (L.kv_a.w) { out.emplace_back(pre + "kv_a", L.kv_a.w);
                        out.emplace_back(pre + "kv_a_norm_g", L.kv_a_norm_g);
                        out.emplace_back(pre + "k_pe", L.k_pe.w);
                        out.emplace_back(pre + "W_uk", L.W_uk);
                        out.emplace_back(pre + "W_uv", L.W_uv); }
        if (L.attn_gate.w) out.emplace_back(pre + "attn_gate", L.attn_gate.w);
        if (L.Wo) out.emplace_back(pre + "Wo", L.Wo);
        if (L.bq) { out.emplace_back(pre + "bq", L.bq);
                    out.emplace_back(pre + "bk", L.bk);
                    out.emplace_back(pre + "bv", L.bv); }
        if (L.attn_sub_g) out.emplace_back(pre + "attn_sub_g", L.attn_sub_g);
        if (L.ln2_g) out.emplace_back(pre + "ln2_g", L.ln2_g);
        if (L.Wup) {                       // dense FFN, or the MoE shared expert
            if (L.Wgate) out.emplace_back(pre + "Wgate", L.Wgate);
            out.emplace_back(pre + "Wup",   L.Wup);
            out.emplace_back(pre + "Wdown", L.Wdown);
        }
        if (L.router) out.emplace_back(pre + "router", L.router);
        if (L.router_bias) out.emplace_back(pre + "router_bias", L.router_bias);
        if (L.shexp_gate) out.emplace_back(pre + "shexp_gate", L.shexp_gate);
        if (L.router_scale) { out.emplace_back(pre + "router_scale", L.router_scale);
                              out.emplace_back(pre + "expert_scale", L.expert_scale);
                              out.emplace_back(pre + "pre_ffn2_g", L.pre_ffn2_g);
                              out.emplace_back(pre + "post_ffn1_g", L.post_ffn1_g);
                              out.emplace_back(pre + "post_ffn2_g", L.post_ffn2_g); }
        if (L.moe_lat_in.w) { out.emplace_back(pre + "moe_lat_in", L.moe_lat_in.w);
                              out.emplace_back(pre + "moe_lat_out", L.moe_lat_out.w); }
        for (size_t e = 0; e < L.experts.size(); ++e) {
            const std::string ep = pre + "experts." + std::to_string(e) + ".";
            if (L.experts[e].gate.w) out.emplace_back(ep + "Wgate", L.experts[e].gate.w);
            out.emplace_back(ep + "Wup",   L.experts[e].up.w);
            out.emplace_back(ep + "Wdown", L.experts[e].down.w);
        }
        if (L.ffn_sub_g) out.emplace_back(pre + "ffn_sub_g", L.ffn_sub_g);
        if (L.post_attn_g) { out.emplace_back(pre + "post_attn_g", L.post_attn_g);
                             out.emplace_back(pre + "post_ffn_g", L.post_ffn_g); }
        if (L.q_norm_g) out.emplace_back(pre + "q_norm_g", L.q_norm_g);
        if (L.k_norm_g) out.emplace_back(pre + "k_norm_g", L.k_norm_g);
        if (L.layer_scalar) out.emplace_back(pre + "layer_scalar", L.layer_scalar);
        if (L.ple_gate.w) { out.emplace_back(pre + "ple_gate", L.ple_gate.w);
                            out.emplace_back(pre + "ple_out", L.ple_out.w);
                            out.emplace_back(pre + "ple_post_g", L.ple_post_g); }
    };
    for (size_t i = 0; i < layers_.size(); ++i) addLayer("layers." + std::to_string(i) + ".", layers_[i]);
    if (ple_emb_.w) { out.emplace_back("ple_emb", ple_emb_.w);
                      out.emplace_back("ple_proj", ple_proj_.w);
                      out.emplace_back("ple_norm_g", ple_norm_g_); }
    out.emplace_back("final_g", final_g_);
    if (lm_head_) out.emplace_back("lm_head", lm_head_);   // absent when tied
    for (size_t j = 0; j < mtp_.size(); ++j) {
        const std::string pre = "mtp." + std::to_string(j) + ".";
        out.emplace_back(pre + "enorm_g", mtp_[j].enorm_g);
        out.emplace_back(pre + "hnorm_g", mtp_[j].hnorm_g);
        out.emplace_back(pre + "eh_proj", mtp_[j].eh.w);
        addLayer(pre + "block.", mtp_[j].block);
        out.emplace_back(pre + "head_norm_g", mtp_[j].head_norm_g);
    }
    return out;
}

void TokenStream::sample(int T, std::mt19937& rng,
                         std::vector<int>& ids, std::vector<int>& tgt) const {
    if ((int)tokens_.size() < T + 1)
        throw std::runtime_error("TokenStream: corpus shorter than context+1");
    std::uniform_int_distribution<size_t> ud(0, tokens_.size() - (size_t)T - 1);
    const size_t s = ud(rng);
    ids.assign(tokens_.begin() + s, tokens_.begin() + s + T);
    tgt.assign(tokens_.begin() + s + 1, tokens_.begin() + s + 1 + T);
}

std::vector<int> generate(GPT& model, std::vector<int> prompt, int n_new,
                          float temperature, uint32_t seed) {
    const Config& cfg = model.config();
    if (n_new < 0)
        throw std::invalid_argument("new-token limit cannot be negative");
    if (!std::isfinite(temperature))
        throw std::invalid_argument("sampling temperature must be finite");
    if (prompt.size() > static_cast<size_t>(cfg.max_seq))
        throw std::length_error("prompt exceeds the model's maximum sequence length");
    for (int token : prompt)
        if (token < 0 || token >= cfg.vocab)
            throw std::out_of_range("prompt token ID is outside the model vocabulary");
    if (prompt.empty() || n_new == 0 ||
        prompt.size() == static_cast<size_t>(cfg.max_seq))
        return prompt;

    std::mt19937 rng(seed);
    for (int step = 0; step < n_new && (int)prompt.size() < cfg.max_seq; ++step) {
        Var logits = model.forward(prompt);            // [T, V]
        const int T = (int)prompt.size(), V = cfg.vocab;
        const float* last = &logits->data[(int64_t)(T - 1) * V];  // last position

        int next;
        if (temperature <= 0.0f) {
            next = 0;
            for (int j = 0; j < V; ++j) {
                if (!std::isfinite(last[j]))
                    throw std::domain_error("model produced a non-finite token logit");
                if (j > 0 && last[j] > last[next]) next = j;
            }
        } else {
            float mx = last[0];
            if (!std::isfinite(mx))
                throw std::domain_error("model produced a non-finite token logit");
            for (int j = 1; j < V; ++j) {
                if (!std::isfinite(last[j]))
                    throw std::domain_error("model produced a non-finite token logit");
                mx = std::max(mx, last[j]);
            }
            std::vector<float> p(V);
            float sum = 0.0f;
            for (int j = 0; j < V; ++j) { p[j] = std::exp((last[j] - mx) / temperature); sum += p[j]; }
            std::uniform_real_distribution<float> ud(0.0f, sum);
            float r = ud(rng), acc = 0.0f;
            next = V - 1;
            for (int j = 0; j < V; ++j) { acc += p[j]; if (r <= acc) { next = j; break; } }
        }
        prompt.push_back(next);
    }
    return prompt;
}

// ── BatchDecoder ─────────────────────────────────────────────────────────────
// The per-row math below is generate_cached's decode()/run_chunk() applied to
// rows that may belong to different sequences: projections run as one GEMM over
// all rows (bit-identical to the single-row GEMV), while RoPE, the KV write and
// the causal attention use each row's own sequence and position.
struct BatchDecoder::Impl {
    using Layer = GPT::Layer;
    using Q8 = GPT::Q8;
    using TernW = GPT::TernW;

    struct Seq {
        int id = 0;
        std::vector<int> tokens;         // prompt + generated (sampling history)
        int pos = 0;                     // positions already in the KV cache
        int n_new = 0, produced = 0;
        GPT::SampleConfig sc;
        std::mt19937 rng;
        std::vector<int> stop;
        std::vector<int> pending;        // tokens still to run: prompt rest or the last sample
        size_t pendingDone = 0;          // how many of `pending` are already in the cache
        std::vector<float> logits;
        bool ready = false;              // logits predict position `pos`
        bool emptyFinish = false;        // finishes without generating (n_new == 0, …)
        int capacity = 0;                // KV positions allocated
        std::vector<std::vector<float>>   Kc, Vc;
        std::vector<std::vector<int8_t>>  Kq, Vq;
        std::vector<std::vector<uint8_t>> Kp4, Vp4;
        std::vector<std::vector<float>>   Ks, Vs;
        std::vector<GPT::SsmState> ssm;  // Mamba-2 layers' recurrent state
        // Multi-token-prediction drafting (sc.mtp_draft > 0). Module j's cache holds
        // committed rows at positions [0, mtpLen[j]); hm holds the trunk's normalized
        // outputs of positions hmStart..pos-1 not yet fed to module 0; mtpOut[j] the
        // normalized outputs of module j per position (read by module j+1).
        int mtpK = 0, mtpMods = 0;
        std::vector<int> mtpLen;
        std::vector<float> hm;
        int hmStart = 0;
        std::vector<std::vector<float>> mtpOut;
        int verify = 0;                  // rows of `pending` under verification (token + drafts)
        int recurSteps = 1;              // recurrent block: passes per token, early-exit tolerance
        float recurTol = 0.0f;
    };
    struct Row { Seq* s; int token; int pos; };

    GPT& m;
    const Config& cfg;
    int maxPrefill;
    int D, H, Dh, F, V, L, KVD, QD, OD;
    bool mla = false;
    float scale, cap, embScale, rmul;
    bool kv4, kv8, bf16, int8, tern;
    std::vector<std::vector<float>> ropeTab;   // per-layer inverse RoPE frequencies
    float mscale = 1.0f;
    std::vector<std::unique_ptr<Seq>> seqs;
    int nextId = 0;
    std::vector<uint16_t> xbfB;
    std::vector<float> i8accB;
    int M = 0, refL = -1;                      // MTP modules and the trunk layer they copy
    GPT::SpecStats stats;
    GPT::DepthStats depth;

    Impl(GPT& model, int maxPrefillRows)
        : m(model), cfg(model.cfg_), maxPrefill(std::max(1, maxPrefillRows)) {
        // Largest per-layer widths (scratch); the layer code uses each layer's own.
        D = cfg.d_model; H = cfg.n_head; Dh = cfg.max_head_dim(); F = cfg.max_layer_ff(); V = cfg.vocab;
        L = cfg.n_layer; KVD = cfg.max_kv_dim();
        QD = cfg.max_q_dim(); OD = cfg.max_o_dim(); mla = cfg.mla();
        scale = cfg.attn_scale_value(); cap = cfg.attn_softcap;
        embScale = cfg.embed_factor();
        rmul = cfg.residual_scale();
        kv4 = m.int4_kv_cache_ && (mla ? cfg.kv_lora_rank % 2 == 0 : (D % 2 == 0) && (Dh % 2 == 0));
        kv8 = m.int8_kv_cache_ && !kv4;
        bf16 = m.bf16_inference_; int8 = m.int8_inference_; tern = m.ternary_inference_;
        ropeTab.resize((size_t)L);
        for (int l = 0; l < L; ++l) ropeTab[(size_t)l] = cfg.rope_inv_freq(l);
        mscale = cfg.rope_mscale();
        M = cfg.mtp_layers;
        refL = cfg.mtp_ref_layer();
    }

    void ensureKV(Seq& s, int need) {
        if (need <= s.capacity) return;
        int cap = std::max(need, std::max(64, 2 * s.capacity));
        cap = std::min(cap, cfg.max_seq);
        // `width(l)` = floats (or codes / scales) per position of layer l; KV-sharing
        // layers (Gemma 4) keep no cache of their own.
        // Caches L..L+M-1 are the MTP blocks' (built like layer refL; allocated for the
        // modules this sequence uses), then the recurrent block's passes 1.. (see recurCache).
        const int R = cfg.recur_layers;
        auto grow = [&](auto& per, auto width) {
            per.resize((size_t)(L + M + std::max(0, s.recurSteps - 1) * R));
            for (int l = 0; l < (int)per.size(); ++l) {
                if (l >= L && l < L + M && l - L >= s.mtpMods) continue;
                const int lc = l < L ? l : l < L + M ? refL : cfg.recur_start + (l - L - M) % R;
                if (cfg.attn_layer(lc) && (mla || !cfg.kv_shared(lc))) per[(size_t)l].resize((size_t)cap * (size_t)width(lc));
            }
        };
        auto kvd = [&](int l) { return cfg.kv_dim_of(l); };
        auto kvd2 = [&](int l) { return cfg.kv_dim_of(l) / 2; };
        auto kvh = [&](int l) { return cfg.kv_heads_of(l); };
        if (mla) {                                   // latent | shared rotary key (+ 2 scales)
            const int cw = cfg.mla_cache_dim();
            auto two = [](int) { return 2; };
            if (kv4)      { grow(s.Kp4, [&](int) { return cw / 2; }); grow(s.Ks, two); }
            else if (kv8) { grow(s.Kq, [&](int) { return cw; }); grow(s.Ks, two); }
            else          grow(s.Kc, [&](int) { return cw; });
        }
        else if (kv4) { grow(s.Kp4, kvd2); grow(s.Vp4, kvd2); grow(s.Ks, kvh); grow(s.Vs, kvh); }
        else if (kv8) { grow(s.Kq, kvd); grow(s.Vq, kvd); grow(s.Ks, kvh); grow(s.Vs, kvh); }
        else { grow(s.Kc, kvd); grow(s.Vc, kvd); }
        for (auto& o : s.mtpOut) o.resize((size_t)cap * D);
        s.capacity = cap;
    }

    // Y[P,N] = X[P,K]·W — generate_cached's mvB.
    void mvB(const float* Xf, int P, const float* Wf, const uint16_t* Wb, const Q8* q8,
             float* Y, int K, int N, const TernW* tw) {
        if (tern && tw) {
            ternary::gemm_packed(P, N, K, Xf, tw->packed.data(), tw->scale.data(), Y);
        } else if (int8) {
            if (!q8->pk.empty()) w8a8::gemm(Xf, P, q8->pk, Y);   // int8 activations
            else gemm_int8_rows(Xf, P, q8->w.data(), q8->scale.data(), Y, K, N, i8accB);
        } else if (bf16) {
            xbfB.resize((size_t)P * K);
            for (int i = 0; i < P * K; ++i) xbfB[i] = f32_to_bf16(Xf[i]);
            intree::gemm_bf16_rows(false, false, P, N, K, xbfB.data(), Wb, Y, 0, P);
        } else {
            intree::gemm_f32_threaded(false, false, P, N, K, Xf, Wf, Y);
        }
    }

    GPT::RowsMM mmFn() {
        return [this](const float* Xf, int P, const float* Wf, const uint16_t* Wb, const GPT::Q8* q8,
                      float* Y, int K, int N, const GPT::TernW* tw) { mvB(Xf, P, Wf, Wb, q8, Y, K, N, tw); };
    }

    // Layer l's geometry; `l` doubles as the cache index unless `ci` (>= 0) is given.
    void writeKV(Seq& s, int l, int pos, const float* k, const float* v, int ci = -1) {
        const int Dh = cfg.head_dim_of(l), KVH = cfg.kv_heads_of(l), KVD = cfg.kv_dim_of(l);
        if (ci >= 0) l = ci;
        if (kv4) {
            for (int hh = 0; hh < KVH; ++hh) {
                const int off = hh * Dh;
                core::kvQuantInt4(&k[off], &s.Kp4[l][(size_t)pos * (KVD / 2)], s.Ks[l][(size_t)pos * KVH + hh], off, Dh);
                core::kvQuantInt4(&v[off], &s.Vp4[l][(size_t)pos * (KVD / 2)], s.Vs[l][(size_t)pos * KVH + hh], off, Dh);
            }
        } else if (kv8) {
            for (int hh = 0; hh < KVH; ++hh) {
                const int off = hh * Dh;
                core::kvQuantInt8(&k[off], &s.Kq[l][(size_t)pos * KVD + off], s.Ks[l][(size_t)pos * KVH + hh], Dh);
                core::kvQuantInt8(&v[off], &s.Vq[l][(size_t)pos * KVD + off], s.Vs[l][(size_t)pos * KVH + hh], Dh);
            }
        } else {
            std::memcpy(&s.Kc[l][(size_t)pos * KVD], k, sizeof(float) * KVD);
            std::memcpy(&s.Vc[l][(size_t)pos * KVD], v, sizeof(float) * KVD);
        }
    }

    // Causal attention of one query row (position `pos`) over s's cache 0..pos —
    // the exact loop order of generate_cached's decode().
    // `ci` >= 0 overrides the cache read (the MTP blocks' own caches).
    void attend(const Seq& s, int l, int pos, const float* q, float* out, std::vector<float>& scores, int ci = -1) {
        const int Dh = cfg.head_dim_of(l), KVH = cfg.kv_heads_of(l), KVD = cfg.kv_dim_of(l), group = H / KVH;
        const int lyr = l;
        l = ci >= 0 ? ci : cfg.kv_source(l);     // KV-sharing layers read their source's cache
        for (int hd = 0; hd < H; ++hd) {
            const int off = hd * Dh, koff = (hd / group) * Dh, ksc = hd / group;
            const int lo = cfg.attn_lo(lyr, pos);
            float mx = -1e30f;
            for (int j = lo; j <= pos; ++j) {
                float sum = 0.0f;
                if (kv4) {
                    const uint8_t* kp = &s.Kp4[l][(size_t)j * (KVD / 2)];
                    const float ks = s.Ks[l][(size_t)j * KVH + ksc];
                    for (int d = 0; d < Dh; ++d) sum += q[off + d] * core::kvDequantInt4(kp, koff + d, ks);
                } else if (kv8) {
                    const int8_t* kj = &s.Kq[l][(size_t)j * KVD + koff];
                    const float ks = s.Ks[l][(size_t)j * KVH + ksc];
                    for (int d = 0; d < Dh; ++d) sum += q[off + d] * ((float)kj[d] * ks);
                } else {
                    const float* kj = &s.Kc[l][(size_t)j * KVD + koff];
                    for (int d = 0; d < Dh; ++d) sum += q[off + d] * kj[d];
                }
                sum = capScore(sum * scale, cap); scores[j] = sum; if (sum > mx) mx = sum;
            }
            float tot = 0.0f;
            for (int j = lo; j <= pos; ++j) { scores[j] = std::exp(scores[j] - mx); tot += scores[j]; }
            const float inv = 1.0f / tot;
            for (int d = 0; d < Dh; ++d) {
                float acc = 0.0f;
                if (kv4) {
                    for (int j = lo; j <= pos; ++j)
                        acc += scores[j] * inv * core::kvDequantInt4(&s.Vp4[l][(size_t)j * (KVD / 2)], koff + d, s.Vs[l][(size_t)j * KVH + ksc]);
                } else if (kv8) {
                    for (int j = lo; j <= pos; ++j)
                        acc += scores[j] * inv * ((float)s.Vq[l][(size_t)j * KVD + koff + d] * s.Vs[l][(size_t)j * KVH + ksc]);
                } else {
                    for (int j = lo; j <= pos; ++j) acc += scores[j] * inv * s.Vc[l][(size_t)j * KVD + koff + d];
                }
                out[off + d] = acc;
            }
        }
    }

    // Final RMSNorm + LM head for `S` hidden rows → logits [S, V]; the same
    // kernels as generate_cached's emitLogits, batched where rows are independent.
    void head(const float* X, int S, float* logits) {
        std::vector<float> Hn((size_t)S * D);
        normRows(X, S, m.final_g_->data.data(), Hn.data());
        project(Hn.data(), S, logits);
    }
    void normRows(const float* X, int S, const float* g, float* out) const {
        for (int r = 0; r < S; ++r) rmsNormVec(&X[(size_t)r * D], g, &out[(size_t)r * D], D, cfg.norm_eps);
    }
    void saveTrunkHidden(Seq& s, int pos, const float* x) {
        if (s.mtpK <= 0) return;
        if (pos < s.hmStart)
            throw std::logic_error("MTP trunk hidden positions must be stored in order");
        const size_t offset = static_cast<size_t>(pos - s.hmStart) * D;
        if (s.hm.size() < offset + D) s.hm.resize(offset + D);
        rmsNormVec(x, m.final_g_->data.data(), s.hm.data() + offset, D, cfg.norm_eps);
    }
    void saveMtpHidden(Seq& s, int module, int pos, const float* rows, size_t count) {
        if (module < 0 || module >= s.mtpMods - 1 || pos < 0)
            throw std::out_of_range("MTP hidden-output cache index is invalid");
        auto& dst = s.mtpOut[(size_t)module];
        const size_t offset = (size_t)pos * D;
        const size_t values = count * (size_t)D;
        if (dst.size() < offset + values) dst.resize(offset + values);
        std::memcpy(dst.data() + offset, rows, sizeof(float) * values);
    }
    // The output head on already-normalized rows `Hn` [S, D] → logits [S, V].
    void project(const float* Hn, int S, float* logits) {
        if (cfg.tie_embeddings) {
            if (tern) {
                ternary::gemm_packed(S, V, D, Hn, m.tok_emb_head_tern_.packed.data(),
                                     m.tok_emb_head_tern_.scale.data(), logits);
            } else if (int8) {
                for (int r = 0; r < S; ++r) {
                    const float* h = &Hn[(size_t)r * D];
                    for (int v = 0; v < V; ++v) {
                        const int8_t* row = &m.tok_emb_q8_.w[(size_t)v * D];
                        float acc = 0.0f;
                        for (int d = 0; d < D; ++d) acc += h[d] * (float)row[d];
                        logits[(size_t)r * V + v] = acc * m.tok_emb_q8_.scale[v];
                    }
                }
            } else if (bf16) {
                xbfB.resize((size_t)S * D);
                for (int i = 0; i < S * D; ++i) xbfB[i] = f32_to_bf16(Hn[i]);
                intree::gemm_bf16_rows(false, true, S, V, D, xbfB.data(), m.tok_emb_bf16_.data(), logits, 0, S);
            } else {
                intree::gemm_f32_threaded(false, true, S, V, D, Hn, m.tok_emb_->data.data(), logits);
            }
        } else {
            mvB(Hn, S, m.lm_head_ ? m.lm_head_->data.data() : nullptr, m.lm_head_bf16_.data(),
                &m.lm_head_q8_, logits, D, V, &m.lm_head_tern_);
        }
        if (cfg.logits_scaling > 0.0f)
            for (size_t i = 0; i < (size_t)S * V; ++i) logits[i] /= cfg.logits_scaling;
        if (cfg.final_softcap > 0.0f)
            for (size_t i = 0; i < (size_t)S * V; ++i) logits[i] = capScore(logits[i], cfg.final_softcap);
    }

    void embed(int token, float* x) {
        if (int8) {
            const int8_t* row = &m.tok_emb_q8_.w[(int64_t)token * D];
            const float sc = m.tok_emb_q8_.scale[token];
            for (int i = 0; i < D; ++i) x[i] = (float)row[i] * sc;
        } else if (bf16) {
            const uint16_t* row = &m.tok_emb_bf16_[(int64_t)token * D];
            for (int i = 0; i < D; ++i) x[i] = bf16_to_f32(row[i]);
        } else {
            std::memcpy(x, &m.tok_emb_->data[(int64_t)token * D], sizeof(float) * D);
        }
        if (embScale != 1.0f) for (int i = 0; i < D; ++i) x[i] *= embScale;
    }

    // One forward over `rows` (each sequence's rows in increasing position):
    // fills the KV caches and returns the final hidden state of every row.
    // With `mtp` >= 0 the rows are inputs `Xin` [B, D] of multi-token-prediction
    // module `mtp`'s block (cache L + mtp) instead of tokens through the trunk.
    // `trace` (sized L) receives each recurrent layer's state after every row.
    std::vector<float> forward(const std::vector<Row>& rows, const float* Xin = nullptr, int mtp = -1,
                               std::vector<std::vector<GPT::SsmState>>* trace = nullptr) {
        const int B = (int)rows.size();
        std::vector<float> X((size_t)B * D);
        for (int r = 0; r < B; ++r) {
            ensureKV(*rows[r].s, rows[r].pos + 1);
            if (mtp < 0) embed(rows[r].token, &X[(size_t)r * D]);
        }
        if (mtp >= 0) std::memcpy(X.data(), Xin, sizeof(float) * X.size());
        std::vector<float> pli;                            // per-layer embeddings of every row
        if (cfg.ple_dim > 0 && mtp < 0) {
            std::vector<int> toks((size_t)B);
            for (int r = 0; r < B; ++r) toks[(size_t)r] = rows[(size_t)r].token;
            pli.resize((size_t)B * L * cfg.ple_dim);
            m.pleInputs(toks.data(), X.data(), B, pli.data(), mmFn());
        }
        if (mtp >= 0) {
            layerRows(rows, X, refL, L + mtp, m.mtp_[(size_t)mtp].block, nullptr, nullptr);
            return X;
        }
        const std::vector<float>* pl = cfg.ple_dim > 0 ? &pli : nullptr;
        for (int l = 0; l < L; ++l) {
            if (cfg.in_recur_block(l)) {
                recurBlock(rows, X);
                l += cfg.recur_layers - 1;
                continue;
            }
            layerRows(rows, X, l, -1, m.layers_[(size_t)l], pl, trace);
        }
        return X;
    }

    // Cache of recurrent-block layer `b` (offset in the block) for pass `pass` >= 1.
    int recurCache(int pass, int b) const { return L + M + (pass - 1) * cfg.recur_layers + b; }

    // Copy layer l's cached K/V (or MLA latent) at `pos` from cache `from` to cache `to`.
    void copyKV(Seq& s, int l, int from, int to, int pos) {
        auto cp = [&](auto& per, size_t w) {
            if (per.empty() || per[(size_t)from].empty()) return;
            std::memcpy(&per[(size_t)to][(size_t)pos * w], &per[(size_t)from][(size_t)pos * w], sizeof(per[0][0]) * w);
        };
        if (mla) {
            const size_t cw = (size_t)cfg.mla_cache_dim();
            if (kv4) { cp(s.Kp4, cw / 2); cp(s.Ks, 2); }
            else if (kv8) { cp(s.Kq, cw); cp(s.Ks, 2); }
            else cp(s.Kc, cw);
            return;
        }
        const size_t kvd = (size_t)cfg.kv_dim_of(l), kvh = (size_t)cfg.kv_heads_of(l);
        if (kv4) { cp(s.Kp4, kvd / 2); cp(s.Vp4, kvd / 2); cp(s.Ks, kvh); cp(s.Vs, kvh); }
        else if (kv8) { cp(s.Kq, kvd); cp(s.Vq, kvd); cp(s.Ks, kvh); cp(s.Vs, kvh); }
        else { cp(s.Kc, kvd); cp(s.Vc, kvd); }
    }

    // The recurrent block on rows `X` [B, D]: each row runs its sequence's
    // recurSteps passes, or stops after a pass that moves it by less than recurTol
    // (relative L2); a stopped row's last-pass K/V fills its later passes' caches so
    // later positions running more passes attend to it.
    void recurBlock(const std::vector<Row>& rows, std::vector<float>& X) {
        const int B = (int)rows.size(), R = cfg.recur_layers, s0 = cfg.recur_start;
        std::vector<char> stopped((size_t)B, 0);
        int maxSteps = 0;
        for (const Row& r : rows) maxSteps = std::max(maxSteps, r.s->recurSteps);
        for (int pass = 0; pass < maxSteps; ++pass) {
            std::vector<int> act;
            for (int r = 0; r < B; ++r)
                if (!stopped[(size_t)r] && pass < rows[(size_t)r].s->recurSteps) act.push_back(r);
            if (act.empty()) break;
            std::vector<Row> sub;
            std::vector<float> Xs((size_t)act.size() * D);
            for (size_t i = 0; i < act.size(); ++i) {
                sub.push_back(rows[(size_t)act[i]]);
                std::memcpy(&Xs[i * D], &X[(size_t)act[i] * D], sizeof(float) * D);
            }
            const std::vector<float> prev = Xs;
            for (int b = 0; b < R; ++b)
                layerRows(sub, Xs, s0 + b, pass == 0 ? -1 : recurCache(pass, b), m.layers_[(size_t)(s0 + b)], nullptr, nullptr);
            depth.passes += (long long)act.size();
            for (size_t i = 0; i < act.size(); ++i) {
                const int r = act[i];
                std::memcpy(&X[(size_t)r * D], &Xs[i * D], sizeof(float) * D);
                Seq& sq = *rows[(size_t)r].s;
                bool stop = pass + 1 >= sq.recurSteps;
                if (!stop && sq.recurTol > 0.0f) {
                    double dn = 0.0, xn = 0.0;
                    for (int d = 0; d < D; ++d) {
                        const double a = Xs[i * D + d], c = a - prev[i * D + d];
                        dn += c * c; xn += a * a;
                    }
                    stop = std::sqrt(dn) < (double)sq.recurTol * std::max(std::sqrt(xn), 1e-30);
                }
                if (!stop) continue;
                stopped[(size_t)r] = 1;
                for (int later = pass + 1; later < sq.recurSteps; ++later)
                    for (int b = 0; b < R; ++b)
                        if (cfg.attn_layer(s0 + b))
                            copyKV(sq, s0 + b, pass == 0 ? s0 + b : recurCache(pass, b), recurCache(later, b),
                                   rows[(size_t)r].pos);
            }
        }
        depth.rows += B;
    }

    // Layer `Ly` (built like trunk layer l) on rows `X` [B, D] in place. `ci` >= 0
    // overrides the cache this layer writes and reads (MTP blocks, recurrent passes).
    void layerRows(const std::vector<Row>& rows, std::vector<float>& X, int l, int ci, const Layer& Ly,
                   const std::vector<float>* pli, std::vector<std::vector<GPT::SsmState>>* trace) {
        const int B = (int)rows.size();
        std::vector<float> Hn((size_t)B * D), Qb((size_t)B * QD), Kb((size_t)B * KVD),
            Vb((size_t)B * KVD), Ao((size_t)B * std::max(QD, OD)), Pj((size_t)B * D),
            Fb((size_t)B * D), rc(Dh / 2), rs(Dh / 2);
        std::vector<float> parHold;                    // Falcon-H1 ('h'): the SSM half's output
        auto& pool = vgre::xla::ThreadPool::global();
        const size_t cl = ci >= 0 ? (size_t)ci : (size_t)l;   // this layer's own cache
        const int Dh = cfg.head_dim_of(l), KVH = cfg.kv_heads_of(l), KVD = cfg.kv_dim_of(l);
        const int QD = cfg.q_dim_of(l), OD = cfg.o_dim_of(l), F = cfg.layer_ff(l);
        const int nrot = (int)ropeTab[(size_t)l].size();
        const bool ownKV = !cfg.kv_shared(l);
        const char mixer = cfg.mixer_of(l);
        if (cfg.ssm_layer(l)) {                                        // recurrent mixer: each row advances its sequence's state
            for (int r = 0; r < B; ++r)
                rmsNormVec(&X[(size_t)r * D], Ly.ln1_g->data.data(), &Hn[(size_t)r * D], D, cfg.norm_eps);
            std::vector<GPT::SsmState*> sp((size_t)B);
            for (int r = 0; r < B; ++r) sp[(size_t)r] = &rows[(size_t)r].s->ssm[(size_t)l];
            m.ssmRows(Ly, Hn.data(), B, sp.data(), Pj.data(), mmFn(), trace ? &(*trace)[(size_t)l] : nullptr);
            if (Ly.post_attn_g)
                for (int r = 0; r < B; ++r)
                    rmsNormVec(&Pj[(size_t)r * D], Ly.post_attn_g->data.data(), &Pj[(size_t)r * D], D, cfg.norm_eps);
            if (mixer == 'h') parHold.assign(Pj.begin(), Pj.begin() + (long)X.size());   // Falcon-H1: after attention
            else for (size_t i = 0; i < X.size(); ++i) X[i] += rmul * Pj[i];
        }
        if (cfg.attn_layer(l)) {
        for (int r = 0; r < B; ++r)
            rmsNormVec(&X[(size_t)r * D], Ly.ln1_g->data.data(), &Hn[(size_t)r * D], D, cfg.norm_eps);
        if (mla) {
            const int CW = cfg.mla_cache_dim();
            std::vector<int> ps((size_t)B);
            for (int r = 0; r < B; ++r) ps[(size_t)r] = rows[(size_t)r].pos;
            std::vector<float> lat((size_t)B * CW);
            m.mlaProject(Ly, Hn.data(), B, ps.data(), cfg.rope_layer(l) ? ropeTab[(size_t)l].data() : nullptr, Qb.data(), lat.data(), mmFn());
            const int R = cfg.kv_lora_rank, Rd = cfg.qk_rope_dim;
            for (int r = 0; r < B; ++r) {
                Seq& sq = *rows[(size_t)r].s;
                const size_t p = (size_t)ps[(size_t)r];
                mlaStoreRow(&lat[(size_t)r * CW], R, Rd, kv4 || kv8 ? nullptr : &sq.Kc[cl][p * CW],
                            kv8 ? &sq.Kq[cl][p * CW] : nullptr, kv4 ? &sq.Kp4[cl][p * (CW / 2)] : nullptr,
                            kv4 || kv8 ? &sq.Ks[cl][p * 2] : nullptr);
            }
            auto attendMla = [&](int64_t r) {
                std::vector<float> scr;
                const int pos = ps[(size_t)r];
                Seq& sq = *rows[(size_t)r].s;
                GPT::MlaCache ref;
                if (kv4) { ref.q4 = sq.Kp4[cl].data(); ref.scale = sq.Ks[cl].data(); }
                else if (kv8) { ref.q8 = sq.Kq[cl].data(); ref.scale = sq.Ks[cl].data(); }
                else ref.f = sq.Kc[cl].data();
                m.mlaAttend(Ly, &Qb[(size_t)r * QD], ref, cfg.attn_lo(l, pos), pos, &Ao[(size_t)r * OD], scr);
            };
            if (B > 1 && pool.concurrency() > 1) pool.parallelFor(B, 1, attendMla);
            else for (int r = 0; r < B; ++r) attendMla(r);
        } else {
        mvB(Hn.data(), B, Ly.Wq ? Ly.Wq->data.data() : nullptr, Ly.Wq_bf16.data(), &Ly.Wq_q8, Qb.data(), D, QD, &Ly.Wq_tern);
        if (ownKV) {
            mvB(Hn.data(), B, Ly.Wk->data.data(), Ly.Wk_bf16.data(), &Ly.Wk_q8, Kb.data(), D, KVD, &Ly.Wk_tern);
            if (Ly.Wv) mvB(Hn.data(), B, Ly.Wv->data.data(), Ly.Wv_bf16.data(), &Ly.Wv_q8, Vb.data(), D, KVD, &Ly.Wv_tern);
            else       std::memcpy(Vb.data(), Kb.data(), sizeof(float) * (size_t)B * KVD);   // k_eq_v
            if (cfg.v_norm)
                for (int r = 0; r < B; ++r) headNormPlain(&Vb[(size_t)r * KVD], KVH, Dh, cfg.norm_eps);
        }
        for (int r = 0; r < B; ++r) {
            float* q = &Qb[(size_t)r * QD];
            float* k = &Kb[(size_t)r * KVD];
            float* v = &Vb[(size_t)r * KVD];
            if (Ly.bq) {
                for (int i = 0; i < QD; ++i) q[i] += Ly.bq->data[i];
                for (int i = 0; i < KVD; ++i) { k[i] += Ly.bk->data[i]; v[i] += Ly.bv->data[i]; }
            }
            qkPrep(cfg, l, Ly.q_norm_g ? Ly.q_norm_g->data.data() : nullptr,
                   Ly.k_norm_g ? Ly.k_norm_g->data.data() : nullptr, q, ownKV ? k : nullptr, H, KVH, Dh,
                   rows[r].pos, ropeTab[(size_t)l].data(), nrot, mscale, rc.data(), rs.data());
            if (ownKV) writeKV(*rows[r].s, l, rows[r].pos, k, v, ci);
        }
        auto attendRow = [&](int64_t r) {
            std::vector<float> scores((size_t)rows[(size_t)r].pos + 1);
            attend(*rows[(size_t)r].s, l, rows[(size_t)r].pos, &Qb[(size_t)r * QD], &Ao[(size_t)r * QD], scores, ci);
        };
        if (B > 1 && pool.concurrency() > 1) pool.parallelFor(B, 1, attendRow);
        else for (int r = 0; r < B; ++r) attendRow(r);
        }
        if (cfg.attn_out_gate) m.attnGateRows(Ly, Hn.data(), B, Ao.data(), mmFn());
        if (Ly.attn_sub_g)
            for (int r = 0; r < B; ++r)
                rmsNormVec(&Ao[(size_t)r * QD], Ly.attn_sub_g->data.data(), &Ao[(size_t)r * QD], QD, cfg.norm_eps);
        mvB(Ao.data(), B, Ly.Wo ? Ly.Wo->data.data() : nullptr, Ly.Wo_bf16.data(), &Ly.Wo_q8, Pj.data(), OD, D, &Ly.Wo_tern);
        if (Ly.post_attn_g)
            for (int r = 0; r < B; ++r)
                rmsNormVec(&Pj[(size_t)r * D], Ly.post_attn_g->data.data(), &Pj[(size_t)r * D], D, cfg.norm_eps);
        for (size_t i = 0; i < X.size(); ++i) X[i] += rmul * Pj[i];
        }
        if (mixer == 'h') for (size_t i = 0; i < X.size(); ++i) X[i] += rmul * parHold[i];
        if (cfg.ffn_of(l) != '-') {
        for (int r = 0; r < B; ++r)
            rmsNormVec(&X[(size_t)r * D], Ly.ln2_g->data.data(), &Hn[(size_t)r * D], D, cfg.norm_eps);
        if (cfg.moe_layer(l)) m.moeRows(Ly, Hn.data(), X.data(), B, Fb.data(), mmFn());
        else                  m.ffnRows(Ly, Hn.data(), B, F, Fb.data(), mmFn());
        if (Ly.post_ffn_g)
            for (int r = 0; r < B; ++r)
                rmsNormVec(&Fb[(size_t)r * D], Ly.post_ffn_g->data.data(), &Fb[(size_t)r * D], D, cfg.norm_eps);
        for (size_t i = 0; i < X.size(); ++i) X[i] += rmul * Fb[i];
        }
        if (pli) m.pleLayer(Ly, l, X.data(), pli->data(), B, mmFn());
        if (Ly.layer_scalar) for (float& xv : X) xv *= Ly.layer_scalar->data[0];   // Gemma 4
    }

    static int argmaxRow(const float* p, int n) {
        int b = 0;
        for (int j = 1; j < n; ++j) if (p[j] > p[b]) b = j;
        return b;
    }

    // Module j's block over positions ps (rows of sequence s): inputs are the
    // tokens toks[r] (at position ps[r] + 1) and hidden rows hid [P, D]. Returns the
    // module's normalized outputs [P, D].
    std::vector<float> mtpRows(Seq& s, int j, const std::vector<int>& ps, const std::vector<int>& toks,
                               const float* hid) {
        const int P = (int)ps.size();
        const GPT::MtpModule& Md = m.mtp_[(size_t)j];
        std::vector<float> cat((size_t)P * 2 * D), e((size_t)D), X((size_t)P * D);
        for (int r = 0; r < P; ++r) {
            embed(toks[(size_t)r], e.data());
            rmsNormVec(e.data(), Md.enorm_g->data.data(), &cat[(size_t)r * 2 * D], D, cfg.norm_eps);
            rmsNormVec(&hid[(size_t)r * D], Md.hnorm_g->data.data(), &cat[(size_t)r * 2 * D + D], D, cfg.norm_eps);
        }
        mvB(cat.data(), P, Md.eh.w->data.data(), Md.eh.bf16.data(), &Md.eh.q8, X.data(), 2 * D, D, &Md.eh.tern);
        std::vector<Row> rows((size_t)P);
        for (int r = 0; r < P; ++r) rows[(size_t)r] = Row{&s, toks[(size_t)r], ps[(size_t)r]};
        std::vector<float> Y = forward(rows, X.data(), j);
        normRows(Y.data(), P, Md.head_norm_g->data.data(), X.data());
        return X;
    }

    // One drafting round of sequence s, whose positions 0..N-1 (N = s.pos) are
    // cached and whose newest token g0 = s.tokens[N] is not: bring every module's
    // cache up to position N-1, then draft k tokens (see Config::mtp_layers for the
    // chain). With one module it is reused for every draft (each step reads the
    // previous step's output, as vLLM / llama.cpp do); with several, draft i comes
    // from module i-1 with its exact chain inputs. Returns the drafts; their logits
    // are appended to `lg` when non-null.
    std::vector<int> mtpRound(Seq& s, int k, std::vector<float>* lg = nullptr) {
        const int N = s.pos;
        ensureKV(s, N + k + 1);
        auto tokAt = [&](int i, const std::vector<int>& d) { return i <= N ? s.tokens[(size_t)i] : d[(size_t)(i - N - 1)]; };
        std::vector<int> drafts;
        std::vector<float> logits((size_t)V), last;
        auto emit = [&](const float* o) {
            project(o, 1, logits.data());
            drafts.push_back(argmaxRow(logits.data(), V));
            if (lg) lg->insert(lg->end(), logits.begin(), logits.end());
        };
        // Catch up: module j's committed rows at positions max(mtpLen[j], j)..N-1.
        for (int j = 0; j < s.mtpMods; ++j) {
            const int from = std::max(s.mtpLen[(size_t)j], j);
            std::vector<int> ps, toks;
            std::vector<float> hid;
            for (int p = from; p < N; ++p) {
                ps.push_back(p);
                toks.push_back(tokAt(p + 1, drafts));
                const float* h = j == 0 ? &s.hm[(size_t)(p - s.hmStart) * D] : &s.mtpOut[(size_t)j - 1][(size_t)(p - 1) * D];
                hid.insert(hid.end(), h, h + D);
            }
            s.mtpLen[(size_t)j] = N;
            if (ps.empty()) continue;
            std::vector<float> O = mtpRows(s, j, ps, toks, hid.data());
            if (j + 1 < s.mtpMods)
                saveMtpHidden(s, j, from, O.data(), (size_t)ps.size());
            if (j == 0) {
                last.assign(O.end() - D, O.end());   // module 0 at position N-1
                emit(last.data());
            }
        }
        s.hm.clear();
        s.hmStart = N;
        for (int i = 1; i < k; ++i) {
            if (M == 1) {                                  // module 0 again, on its own output
                std::vector<float> O = mtpRows(s, 0, {N - 1 + i}, {drafts.back()}, last.data());
                last = O;
                emit(last.data());
                continue;
            }
            // Module i at positions N..N-1+i: tokens N+1..N+i, module i-1's outputs at N-1..N-2+i.
            std::vector<int> ps, toks;
            for (int p = N; p <= N - 1 + i; ++p) { ps.push_back(p); toks.push_back(tokAt(p + 1, drafts)); }
            std::vector<float> O = mtpRows(s, i, ps, toks, &s.mtpOut[(size_t)i - 1][(size_t)(N - 1) * D]);
            if (i + 1 < s.mtpMods) saveMtpHidden(s, i, N, O.data(), (size_t)ps.size());
            emit(&O[O.size() - (size_t)D]);
        }
        return drafts;
    }

    // After sampling g0 (already in s.tokens): queue g0 plus up to mtpK drafts.
    void queueNext(Seq& s, int g0) {
        const int N = s.pos;
        const int k = std::min({s.mtpK, cfg.max_seq - 1 - N, s.n_new - s.produced});
        s.pending.assign(1, g0);
        s.pendingDone = 0;
        s.verify = 0;
        if (s.mtpK <= 0 || k <= 0) return;
        std::vector<int> d = mtpRound(s, k);
        s.pending.insert(s.pending.end(), d.begin(), d.end());
        s.verify = (int)s.pending.size();
        stats.drafted += (long long)d.size();
    }
};

std::vector<int> GPT::mtp_draft(const std::vector<int>& tokens, int k, std::vector<float>* logits) {
    if (cfg_.mtp_layers <= 0)
        throw std::invalid_argument("GPT::mtp_draft needs a model with mtp_layers");
    if (k <= 0) throw std::invalid_argument("GPT::mtp_draft draft count must be positive");
    if (tokens.size() < 2)
        throw std::invalid_argument("GPT::mtp_draft needs cached context and one newest sampled token");
    if (tokens.size() > (size_t)cfg_.max_seq)
        throw std::length_error("GPT::mtp_draft tokens exceed the model's maximum sequence length");
    for (int token : tokens)
        if (token < 0 || token >= cfg_.vocab)
            throw std::out_of_range("GPT::mtp_draft token ID is outside the model vocabulary");
    if (cfg_.mtp_layers > 1 && k > cfg_.mtp_layers)
        throw std::invalid_argument("with several MTP modules, draft count is at most mtp_layers");

    const int N = (int)tokens.size() - 1;
    k = std::min(k, cfg_.max_seq - 1 - N);
    if (k <= 0) return {};

    BatchDecoder decoder(*this);
    BatchDecoder::Impl& I = *decoder.impl_;
    BatchDecoder::Impl::Seq s;
    s.tokens = tokens;
    s.pos = 0;
    s.mtpK = k;
    s.recurSteps = cfg_.recurrent_depth() ? cfg_.recur_steps : 1;
    s.mtpMods = cfg_.mtp_layers;
    s.mtpLen.assign((size_t)s.mtpMods, 0);
    s.mtpOut.resize((size_t)std::max(0, s.mtpMods - 1));
    s.ssm.resize((size_t)cfg_.n_layer);
    for (int l = 0; l < cfg_.n_layer; ++l)
        if (cfg_.ssm_layer(l)) s.ssm[(size_t)l] = newSsmState();

    std::vector<BatchDecoder::Impl::Row> rows;
    rows.reserve((size_t)N);
    for (int p = 0; p < N; ++p) rows.push_back({&s, tokens[(size_t)p], p});
    const std::vector<float> hidden = I.forward(rows);
    for (int p = 0; p < N; ++p)
        I.saveTrunkHidden(s, p, hidden.data() + (size_t)p * cfg_.d_model);
    s.pos = N;
    return I.mtpRound(s, k, logits);
}

BatchDecoder::BatchDecoder(GPT& model, int maxPrefillRows)
    : impl_(std::make_unique<Impl>(model, maxPrefillRows)) {}
BatchDecoder::~BatchDecoder() = default;

std::vector<float> GPT::ffn_block(int layer, const std::vector<float>& x) {
    const int D = cfg_.d_model;
    if (layer < 0 || layer >= cfg_.n_layer)
        throw std::invalid_argument("ffn_block: layer out of range");
    if (cfg_.ffn_of(layer) == '-')
        throw std::invalid_argument("ffn_block: layer " + std::to_string(layer) + " has no FFN");
    if (x.empty() || x.size() % (size_t)D != 0)
        throw std::invalid_argument("ffn_block: x must hold whole rows of d_model floats");
    const int P = (int)(x.size() / (size_t)D);
    const Layer& Ly = layers_[(size_t)layer];
    std::vector<float> Hn(x.size()), out(x.size());
    for (int p = 0; p < P; ++p)
        rmsNormVec(&x[(size_t)p * D], Ly.ln2_g->data.data(), &Hn[(size_t)p * D], D, cfg_.norm_eps);
    BatchDecoder bd(*this, 1);                     // the inference paths' matmul dispatch
    const RowsMM mm = bd.impl_->mmFn();
    if (cfg_.moe_layer(layer)) moeRows(Ly, Hn.data(), x.data(), P, out.data(), mm);
    else                       ffnRows(Ly, Hn.data(), P, cfg_.layer_ff(layer), out.data(), mm);
    return out;
}

int BatchDecoder::add(std::vector<int> prompt, int n_new, const GPT::SampleConfig& sc,
                      std::vector<int> stopIds) {
    Impl& I = *impl_;
    validateGenerationInputs(I.cfg, prompt, n_new, sc, 0);
    auto s = std::make_unique<Impl::Seq>();
    s->id = I.nextId++;
    s->n_new = n_new;
    s->sc = sc;
    s->sc.on_token = nullptr;
    s->rng.seed(sc.seed);
    s->stop = std::move(stopIds);
    s->recurSteps = I.cfg.recurrent_depth() ? (sc.recur_steps > 0 ? sc.recur_steps : I.cfg.recur_steps) : 1;
    s->recurTol = sc.recur_exit_tol;
    s->mtpK = sc.mtp_draft;
    s->mtpMods = s->mtpK > 0 ? I.cfg.mtp_layers : 0;
    if (s->mtpMods > 0) {
        s->mtpLen.assign((size_t)s->mtpMods, 0);
        s->mtpOut.resize((size_t)std::max(0, s->mtpMods - 1));
    }
    // generate_cached returns the prompt unchanged in these cases.
    s->emptyFinish = prompt.empty() || n_new == 0 || prompt.size() == (size_t)I.cfg.max_seq;
    s->tokens = prompt;
    if (!s->emptyFinish) s->pending = std::move(prompt);
    s->ssm.resize((size_t)I.cfg.n_layer);
    for (int l = 0; l < I.cfg.n_layer; ++l)
        if (I.cfg.ssm_layer(l)) s->ssm[(size_t)l] = I.m.newSsmState();
    const int id = s->id;
    I.seqs.push_back(std::move(s));
    return id;
}

void BatchDecoder::cancel(int id) {
    auto& v = impl_->seqs;
    v.erase(std::remove_if(v.begin(), v.end(), [&](const std::unique_ptr<Impl::Seq>& s) { return s->id == id; }),
            v.end());
}

int BatchDecoder::active() const { return (int)impl_->seqs.size(); }
GPT::SpecStats BatchDecoder::spec_stats() const { return impl_->stats; }
GPT::DepthStats BatchDecoder::depth_stats() const { return impl_->depth; }

std::vector<BatchDecoder::Event> BatchDecoder::step() {
    Impl& I = *impl_;
    std::vector<Event> events;
    struct Taken {
        Impl::Seq* seq;
        size_t count;
        size_t rowStart;
        bool verifyMtp;
        std::vector<GPT::SsmState> ssmBefore;
    };
    // MTP verification windows are indivisible: every candidate is evaluated in
    // one trunk forward so accepted candidates share the same exact KV writes.
    // Other requests keep the normal one-token decode / bounded prompt-prefill path.
    std::vector<Impl::Row> rows;
    std::vector<Taken> taken;
    for (auto& sp : I.seqs) {
        Impl::Seq& s = *sp;
        if (s.emptyFinish || s.pendingDone >= s.pending.size()) continue;
        const size_t remaining = s.pending.size() - s.pendingDone;
        if (s.verify > 0) {
            const size_t start = rows.size();
            for (size_t i = 0; i < remaining; ++i)
                rows.push_back({&s, s.pending[s.pendingDone + i], s.pos + (int)i});
            taken.push_back(Taken{&s, remaining, start, true, s.ssm});
        } else if (remaining == 1 && s.pos < (int)s.tokens.size() - 1) {
            const size_t start = rows.size();
            rows.push_back({&s, s.pending[s.pendingDone], s.pos});
            taken.push_back(Taken{&s, 1, start, false, {}});
        }
    }
    int budget = I.maxPrefill;
    for (auto& sp : I.seqs) {
        Impl::Seq& s = *sp;
        if (s.emptyFinish || s.pendingDone >= s.pending.size()) continue;
        bool already = false;
        for (auto& t : taken) already |= t.seq == &s;
        if (already) continue;
        if (budget <= 0) break;
        const size_t n = std::min(s.pending.size() - s.pendingDone, (size_t)budget);
        const size_t start = rows.size();
        for (size_t i = 0; i < n; ++i) rows.push_back({&s, s.pending[s.pendingDone + i], s.pos + (int)i});
        taken.push_back(Taken{&s, n, start, false, {}});
        budget -= (int)n;
    }

    if (!rows.empty()) {
        const bool hasMtpVerify = std::any_of(taken.begin(), taken.end(),
                                               [](const Taken& t) { return t.verifyMtp; });
        std::vector<std::vector<GPT::SsmState>> ssmTrace((size_t)I.L);
        std::vector<float> X = I.forward(rows, nullptr, -1, hasMtpVerify ? &ssmTrace : nullptr);
        for (const Taken& t : taken) {
            Impl::Seq& s = *t.seq;
            const int oldPos = s.pos;
            if (t.verifyMtp) {
                const size_t candidateCount = t.count;
                std::vector<float> candidateLogits(candidateCount * (size_t)I.V);
                I.head(X.data() + t.rowStart * (size_t)I.D, (int)candidateCount, candidateLogits.data());
                size_t accepted = 0;
                for (size_t j = 0; j + 1 < candidateCount; ++j) {
                    const float* row = candidateLogits.data() + j * (size_t)I.V;
                    if (Impl::argmaxRow(row, I.V) != s.pending[s.pendingDone + j + 1]) break;
                    ++accepted;
                    const int token = s.pending[s.pendingDone + j + 1];
                    s.tokens.push_back(token);
                    ++s.produced;
                    const bool stopHit = std::find(s.stop.begin(), s.stop.end(), token) != s.stop.end();
                    const bool done = s.produced >= s.n_new || stopHit || oldPos + (int)accepted + 1 >= I.cfg.max_seq;
                    events.push_back({s.id, token, done});
                    if (done) break;
                }
                ++I.stats.verify_steps;
                I.stats.accepted += (long long)accepted;
                const size_t committed = 1 + accepted;   // sampled g0 plus accepted MTP tokens
                for (size_t i = 0; i < committed; ++i)
                    I.saveTrunkHidden(s, oldPos + (int)i,
                                      X.data() + (t.rowStart + i) * (size_t)I.D);
                s.pos = oldPos + (int)committed;
                for (int l = 0; l < I.L; ++l) {
                    if (!I.cfg.ssm_layer(l)) continue;
                    // The first verification row is the already-sampled token and
                    // is always committed, even when every MTP candidate is
                    // rejected. Restore the recurrent state after that committed
                    // prefix, not the state from before the verification window.
                    s.ssm[(size_t)l] = ssmTrace[(size_t)l][t.rowStart + committed - 1];
                }
                s.pending.clear();
                s.pendingDone = 0;
                s.verify = 0;
                const bool lastAcceptedStops = accepted > 0 && !events.empty() &&
                    events.back().id == s.id && events.back().finished;
                const bool done = s.produced >= s.n_new || s.pos >= I.cfg.max_seq || lastAcceptedStops;
                if (!done) {
                    s.logits.assign(candidateLogits.begin() + (long)(committed - 1) * I.V,
                                    candidateLogits.begin() + (long)committed * I.V);
                    s.ready = true;
                } else {
                    s.ready = false;
                    if (accepted == 0)
                        events.push_back({s.id, -1, true});
                    else
                        events.back().finished = true;
                }
                continue;
            }

            for (size_t i = 0; i < t.count; ++i)
                I.saveTrunkHidden(s, oldPos + (int)i, X.data() + (t.rowStart + i) * (size_t)I.D);
            s.pos += (int)t.count;
            s.pendingDone += t.count;
            if (s.pendingDone == s.pending.size()) {
                std::vector<float> logits((size_t)I.V);
                I.head(X.data() + (t.rowStart + t.count - 1) * (size_t)I.D, 1, logits.data());
                s.logits = std::move(logits);
                s.ready = true;
                s.pending.clear();
                s.pendingDone = 0;
            }
        }
    }

    // Sample one token for every sequence whose logits are ready.
    for (auto& sp : I.seqs) {
        Impl::Seq& s = *sp;
        if (s.emptyFinish) { events.push_back({s.id, -1, true}); continue; }
        if (!s.ready) continue;
        const int next = sampleToken(s.logits, s.tokens, s.sc, s.rng);
        s.tokens.push_back(next);
        ++s.produced;
        s.ready = false;
        const bool stopHit = std::find(s.stop.begin(), s.stop.end(), next) != s.stop.end();
        const bool done = s.produced >= s.n_new || stopHit || s.pos + 1 >= I.cfg.max_seq;
        events.push_back({s.id, next, done});
        if (!done) {
            if (s.mtpK > 0) I.queueNext(s, next);
            else s.pending.assign(1, next);
        }
    }
    I.m.spec_stats_ = I.stats;
    auto& v = I.seqs;
    for (const Event& e : events)
        if (e.finished)
            v.erase(std::remove_if(v.begin(), v.end(), [&](const std::unique_ptr<Impl::Seq>& s) { return s->id == e.id; }),
                    v.end());
    return events;
}

}  // namespace model
}  // namespace xla
}  // namespace vgre
