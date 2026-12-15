// VGRE-LM — an in-tree Llama-style decoder language model.
//
// Assembles the autograd ops (embedding, RMSNorm, RoPE, causal attention,
// SwiGLU MLP, residuals, output projection) into a configurable multi-layer
// transformer that trains on the in-tree GEMM + autograd + AdamW stack. The
// same Config scales from a few-thousand-parameter test model up to the ~100M
// target with no code change — only the dimensions differ.
#ifndef VGRE_XLA_MODEL_H
#define VGRE_XLA_MODEL_H

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <string>
#include <utility>
#include <functional>
#include <memory>
#include <vector>

#include "vgre/xla/autograd.h"
#include "vgre/xla/w8a8_gemm.h"
#include "vgre/core/moe.h"

namespace vgre {
namespace xla {
namespace model {

using autograd::Var;

// RoPE context-extension parameters as Hugging Face's `rope_scaling` /
// `rope_parameters` (and llama.cpp's GGUF metadata) describe them.
struct RopeScaling {
    std::string type;               // "" / "default", "linear", "llama3", "yarn", "longrope", "factors"
    float factor = 1.0f;            // linear/llama3/yarn factor; longrope: max_pos / original_ctx
    float low_freq_factor = 1.0f, high_freq_factor = 4.0f;   // llama3
    float beta_fast = 32.0f, beta_slow = 1.0f;                // yarn
    bool  truncate = true;                                    // yarn correction-range rounding
    float attn_factor = 0.0f;       // yarn/longrope cos/sin scale; 0 → the method's default
    int   original_ctx = 0;         // pretraining context length (llama3, yarn, longrope)
    std::vector<float> long_factors, short_factors;           // longrope (rope_dim/2 each)
    std::vector<float> freq_factors;  // "factors": per-frequency divisors given directly
                                      // (llama.cpp's rope_freqs tensor)
};

struct Config {
    int   vocab    = 256;
    int   n_layer  = 4;
    int   d_model  = 256;
    int   n_head   = 4;
    int   n_kv_head = 0;         // 0 → == n_head (MHA); < n_head → grouped-query attention
    int   d_ff     = 0;          // 0 → defaults to 4 * d_model
    int   max_seq  = 256;
    float rope_base = 10000.0f;
    float norm_eps  = 1e-5f;
    float dropout   = 0.0f;      // residual dropout during training (0 = off)
    bool  tie_embeddings = false; // share the token embedding as the output projection
    bool  flash_attention = false; // O(T)-memory online-softmax attention in training forward
    bool  attn_bias = false;      // add a learned bias to Q/K/V projections (e.g. Qwen2)
    int   sliding_window = 0;     // >0: each position attends to the last `sliding_window`
                                  // positions only (Mistral-style); 0 = full causal attention
    bool  sub_norm  = false;      // BitNet-b1.58 SubLN: an extra RMSNorm on the attention
                                  // output (before o_proj) and on the SwiGLU intermediate
                                  // (before down_proj). Off = plain Llama block.

    // ── Architecture and attention variants (all off = plain Llama block) ──
    int   head_dim_override = 0;  // >0: attention head size, independent of d_model/n_head
    bool  gelu_ffn = false;       // GeGLU (tanh-approximated GELU) instead of SwiGLU
    bool  embed_scale = false;    // token embeddings multiplied by sqrt(d_model)
    float embed_mult = 0.0f;      // >0: token embeddings × this (Granite embedding_multiplier)
    float residual_mult = 0.0f;   // >0: every mixer and FFN output × this before the residual
                                  // add (Granite residual_multiplier)
    float logits_scaling = 0.0f;  // >0: output logits ÷ this (Granite logits_scaling)
    bool  sandwich_norm = false;  // RMSNorm on the attention output and on the FFN output
                                  // before each residual add (Gemma 2/3)
    bool  qk_norm = false;        // per-head RMSNorm on q and k before RoPE (Gemma 3, Qwen3)
    float attn_scale = 0.0f;      // attention logit scale; 0 → 1/sqrt(head_dim)
    float attn_softcap = 0.0f;    // >0: attention logits c·tanh(s/c) (Gemma 2)
    float final_softcap = 0.0f;   // >0: output logits c·tanh(z/c) (Gemma 2)
    int   sliding_pattern = 0;    // >0: layer l attends globally when (l+1) % pattern == 0
                                  // and with sliding_window otherwise (Gemma 2: 2, Gemma 3: 6)
    float rope_local_base = 0.0f; // RoPE base of the sliding-window layers (0 → rope_base)
    float rope_linear_factor = 0.0f; // >1: linear RoPE scaling (positions / factor) of the
                                  // global layers — all layers unless rope_local_base is set
    // ── RoPE layout and context extension (Llama 3.1, YaRN, LongRoPE, Phi-4-mini) ──
    int   rope_dim = 0;           // rotated dimensions per head (0 → head_dim); the rest
                                  // pass through unrotated (partial rotary embeddings)
    std::vector<float> rope_freq_factors; // per-frequency divisors of the global layers'
                                  // RoPE frequencies (rope_dim/2 entries; empty = none)
    float rope_attn_factor = 0.0f; // >0: multiplies RoPE's cos/sin (YaRN, LongRoPE)
    // ── Mixture of experts (Mixtral, Qwen2-MoE, Qwen3-MoE) ──
    int   n_expert = 0;           // >0: every layer's FFN is a sparse MoE of n_expert
                                  // routed gated-MLP experts; 0 = dense FFN
    int   n_expert_used = 0;      // experts per token (top-k)
    int   expert_ff = 0;          // routed expert intermediate size (0 → ff())
    int   shared_ff = 0;          // >0: a shared expert of this intermediate size runs
                                  // for every token (Qwen2-MoE); it is the layer's
                                  // Wgate/Wup/Wdown. 0 = no shared expert
    bool  shared_expert_gate = false; // shared expert output × sigmoid(x·w) (Qwen2-MoE)
    bool  moe_norm_topk = true;   // renormalize the k selected gates to sum to 1
    bool  moe_sigmoid = false;    // sigmoid expert scores instead of a softmax (DeepSeek-V3)
    float moe_route_scale = 1.0f; // routed gates × this (DeepSeek routed_scaling_factor)
    int   moe_latent = 0;         // >0: routed experts run in a moe_latent-wide space —
                                  // x·W_lat_in → experts → Σ gates·y → ·W_lat_out
                                  // (Nemotron 3 latent MoE); the router and the shared
                                  // expert still read the full-width input
    int   moe_n_group = 1;        // >1: group-limited routing over this many expert groups;
    int   moe_topk_group = 1;     //     the best moe_topk_group groups stay eligible (group
                                  //     score: best expert for softmax, top-2 sum for sigmoid)
    bool  moe_selection_bias = false; // per-expert bias added for selection only (DeepSeek-V3
                                  // e_score_correction_bias); not trained by gradients
    int   moe_layer_start = 0;    // layers before this one keep a dense FFN of ff()
                                  // (DeepSeek first_k_dense_replace)
    int   moe_layer_step = 1;     // >1: from moe_layer_start on, only layers with
                                  // (l+1) % moe_layer_step == 0 are MoE, the rest dense
                                  // (Llama 4 interleave_moe_layer_step)
    bool  moe_gate_input = false; // gates scale each routed expert's input, not its
                                  // output (Llama 4)
    bool  moe_parallel_dense = false; // Gemma 4 MoE block: the dense MLP (the layer's
                                  // Wgate/Wup/Wdown, shared_ff wide, on the pre-FFN norm)
                                  // and the routed experts (on their own pre-norm) run
                                  // side by side, each RMS-normalized after, then summed;
                                  // the router reads RMSNorm(x)·router_scale/√d_model and
                                  // each selected gate is × a learned per-expert scale
    // ── Llama 4 attention: NoPE layers and chunked local attention ──
    int   nope_interval = 0;      // >0: layers with (l+1) % nope_interval == 0 use no RoPE
                                  // ("NoPE" layers); the others are RoPE layers
    int   attn_chunk = 0;         // >0: RoPE layers attend only to keys in the query's
                                  // attn_chunk-aligned chunk (NoPE layers stay global)
    bool  qk_l2_norm = false;     // RoPE layers: unweighted RMS norm of each q/k head
                                  // after RoPE (Llama 4 use_qk_norm)
    float attn_temp_scale = 0.0f; // >0: NoPE layers scale queries at position p by
                                  // 1 + attn_temp_scale·ln(floor((p+1)/attn_temp_floor) + 1)
    float attn_temp_floor = 8192.0f;
    // ── Gemma 4: per-kind attention geometry, K = V, KV sharing, layer scalars ──
    // "Global" layers are the full-attention ones (window_of(l) == 0).
    int   global_head_dim = 0;    // >0: head size of the global layers
    int   global_kv_heads = 0;    // >0: KV heads of the global layers
    bool  global_k_eq_v = false;  // global layers: values are the key projection (before
                                  // the key norm and RoPE); no separate V weight
    int   global_rope_dim = 0;    // >0: global layers rotate this many dims per head with
                                  // "proportional" frequencies base^(-2i/head_dim)
    bool  v_norm = false;         // unweighted RMS norm of each value head
    bool  layer_scalar = false;   // each layer's output is multiplied by a learned scalar
    int   kv_shared_layers = 0;   // the last N layers reuse the K/V of the last earlier
                                  // layer of the same kind; they have no K/V weights
    bool  shared_double_ff = false; // the KV-sharing layers have a 2·d_ff MLP
    // ── Per-layer embeddings (Gemma 4 E2B/E4B "PLE", ple_dim > 0) ──
    // Every token also looks up a [n_layer·ple_dim] row of its own table (× √ple_dim);
    // a projection of the scaled token embedding (× 1/√d_model, RMS-normalized per
    // layer) is added and the sum × 1/√2 gives each layer a ple_dim-wide input.
    // After its FFN residual, layer l adds RMSNorm(W_out·(GELU(x·W_gate) ⊙ input_l)).
    int   ple_dim = 0;
    // ── Hybrid layer schedules (Nemotron-H, Mamba-2, Qwen3-Next, Jamba, Falcon-H1) ──
    // One character per layer (empty = the plain schedule). layer_mixers: 'a'
    // attention, 'm' Mamba-2 SSM, 'g' Gated DeltaNet, 's' Mamba-1 selective SSM,
    // 'h' attention and a Mamba-2 SSM side by side on the same normalized input,
    // both added to the residual (Falcon-H1), '-' none (one recurrent kind — Mamba-2
    // ('m'/'h'), 'g' or 's' — per model). layer_ffns: 'f' dense FFN, 'e' MoE (needs
    // experts; replaces moe_layer_start/step), '-' none. A layer without a mixer has
    // no ln1 gain, one without an FFN no ln2 gain.
    std::string layer_mixers;
    std::string layer_ffns;
    bool  ffn_relu2 = false;      // ungated FFNs (dense, experts, shared expert):
                                  // relu(x·Wup)²·Wdown, no Wgate (Nemotron-H)
    // Mamba-2 mixer of the 'm' layers: in_proj → [z | x B C | dt], a depthwise
    // causal conv (ssm_conv taps) + SiLU on xBC, the SSD scan with ssm_heads heads of
    // ssm_head_dim channels and ssm_groups groups of ssm_state state channels, then
    // y·SiLU(z) RMS-normalized in ssm_norm_groups groups (ssm_norm_mode 0), then
    // out_proj. ssm_norm_mode 1: y·SiLU(z) without a norm; 2: the grouped norm of y,
    // then × SiLU(z) (Falcon-H1's mamba_rms_norm / mamba_norm_before_gate).
    //
    // Gated DeltaNet mixer of the 'g' layers (Qwen3-Next, Qwen3.5) reuses these
    // sizes: ssm_heads value heads of ssm_head_dim channels, ssm_groups key heads of
    // ssm_state channels. in_proj → [q k v | z | b | a]; a depthwise causal conv
    // (no bias) + SiLU on qkv; the gated delta rule (autograd gated_delta_scan);
    // then a per-head RMSNorm with one shared [ssm_head_dim] gain, × SiLU(z), then
    // out_proj.
    //
    // ssm_kda turns the 'g' layers into Kimi Delta Attention (Kimi Linear): one key
    // head per value head (ssm_groups = ssm_heads, ssm_state = ssm_head_dim), a decay
    // per key channel instead of per head, and low-rank gate projections of rank
    // R = ssm_head_dim. in_proj → [q k v | g_a (R) | b (H) | f_a (R)]; the decay
    // input is f_a·ssm_x [R, inner] (+ dt_bias [inner]), the output gate
    // σ(g_a·ssm_dt [R, inner]) replaces SiLU(z).
    //
    // Mamba-1 mixer of the 's' layers (Jamba, Mamba, FalconMamba), in llama.cpp's
    // geometry: ssm_heads = the inner width I (one channel per head), ssm_head_dim
    // = 1, ssm_state = N, ssm_groups = 1. in_proj → [x | z]; a depthwise causal
    // conv + SiLU on x; x_proj → [dt (ssm_dt_rank) | B | C] (each optionally
    // RMS-normalized, ssm_bcdt_norm); Δ = softplus(dt·W_dt + dt_bias); the
    // selective scan with A_log [I, N] and the D skip (autograd mamba_scan);
    // × SiLU(z); out_proj.
    int   ssm_heads = 0;
    int   ssm_head_dim = 0;
    int   ssm_state = 0;
    int   ssm_groups = 1;
    int   ssm_conv = 4;
    int   ssm_norm_groups = 1;
    bool  ssm_conv_bias = true;
    int   ssm_norm_mode = 0;      // Mamba-2 gated norm: 0 norm(y·SiLU z), 1 none, 2 norm(y)·SiLU z
    bool  ssm_kda = false;        // 'g' layers are Kimi Delta Attention (see above)
    int   ssm_dt_rank = 0;        // Mamba-1: width of the low-rank dt projection
    int   ssm_bcdt_norm = 0;      // Mamba-1: RMSNorm on dt, B and C — 0 none, 1 with
                                  // learned gains (Jamba), 2 without (FalconMamba)
    float ssm_bcdt_eps = 0.0f;    // eps of those norms (0 → norm_eps)
    bool  attn_out_gate = false;  // attention output × sigmoid(x·W_gate) per channel,
                                  // before o_proj (Qwen3-Next, Qwen3.5)
    // ── Multi-head latent attention (DeepSeek-V2/V3, kv_lora_rank > 0) ──
    // K/V come from a shared kv_lora_rank-wide latent (cached instead of K/V) plus
    // one qk_rope_dim-wide rotary key shared by all heads; heads are
    // qk_nope_dim + qk_rope_dim wide for q·k and v_head_dim wide for values.
    int   q_lora_rank = 0;        // >0: queries through a normalized low-rank bottleneck
    int   kv_lora_rank = 0;
    int   qk_nope_dim = 0;
    int   qk_rope_dim = 0;
    int   v_head_dim = 0;
    // ── Multi-token prediction (DeepSeek-V3, GLM-4.5, Qwen3-Next / Qwen3.5 "MTP") ──
    // mtp_layers > 0 adds that many prediction modules after the trunk. Module j at
    // position p reads the token t[p+1] and a hidden state — the trunk's final
    // (normalized) output at p for j = 0, module j-1's normalized output at p-1
    // otherwise — and predicts t[p+2]:
    //   x = [RMSNorm_e(emb(t[p+1])) | RMSNorm_h(hidden)] · W_eh   ([2·d_model, d_model])
    //   y = block(x)                     (a decoder layer shaped like mtp_ref_layer())
    //   out = RMSNorm_head(y),  logits = out · head   (the trunk's embedding and head)
    // Training adds mtp_loss_weight × the modules' mean cross-entropy (lm_loss);
    // greedy decoding can draft with them (SampleConfig::mtp_draft).
    int   mtp_layers = 0;
    float mtp_loss_weight = 0.3f;
    // ── Shared-weight recurrent depth ("looped" layers) ──
    // recur_layers > 0: trunk layers [recur_start, recur_start + recur_layers) form a
    // block that runs recur_steps times with the same weights (each pass reads the
    // previous pass's output). Training unrolls recur_steps passes; decoding may run
    // a different number per token (SampleConfig::recur_steps) and stop early once a
    // pass changes the hidden state by less than SampleConfig::recur_exit_tol
    // (relative L2). Each pass has its own KV cache; a position that stopped early
    // lends its last pass's K/V to the later passes of later positions. The block's
    // layers are attention ('a') or FFN-only ('-') layers.
    int   recur_start = 0;
    int   recur_layers = 0;
    int   recur_steps = 1;

    int ff() const { return d_ff > 0 ? d_ff : 4 * d_model; }
    float residual_scale() const { return residual_mult > 0.0f ? residual_mult : 1.0f; }
    float embed_factor() const {
        return (embed_scale ? std::sqrt((float)d_model) : 1.0f) * (embed_mult > 0.0f ? embed_mult : 1.0f);
    }
    bool moe() const { return n_expert > 0; }
    // Layer l's mixer ('a' attention, 'm' Mamba-2, 'g' Gated DeltaNet, 's' Mamba-1,
    // 'h' attention + Mamba-2 in parallel, '-' none) and FFN ('f', 'e', '-').
    char mixer_of(int l) const { return layer_mixers.empty() ? 'a' : layer_mixers[(size_t)l]; }
    char ffn_of(int l) const {
        if (!layer_ffns.empty()) return layer_ffns[(size_t)l];
        return moe() && l >= moe_layer_start && (moe_layer_step <= 1 || (l + 1) % moe_layer_step == 0) ? 'e' : 'f';
    }
    bool attn_layer(int l) const { const char m = mixer_of(l); return m == 'a' || m == 'h'; }
    // A recurrent (state-carrying) mixer: Mamba-2 (also in 'h'), Gated DeltaNet or Mamba-1.
    bool ssm_layer(int l) const { const char m = mixer_of(l); return m == 'm' || m == 'g' || m == 's' || m == 'h'; }
    bool has_ssm() const { return layer_mixers.find_first_of("mgsh") != std::string::npos; }
    bool gdn() const { return layer_mixers.find('g') != std::string::npos; }   // the recurrent kind is DeltaNet
    bool mamba1() const { return layer_mixers.find('s') != std::string::npos; } // the recurrent kind is Mamba-1
    int ssm_inner() const { return ssm_heads * ssm_head_dim; }
    // Convolved channels: xBC (Mamba-2), qkv (Gated DeltaNet), x (Mamba-1).
    int ssm_conv_dim() const { return mamba1() ? ssm_inner() : ssm_inner() + 2 * ssm_groups * ssm_state; }
    // Mamba-2: [z | xBC | dt]; Gated DeltaNet: [qkv | z | b | a]; Kimi Delta
    // Attention: [qkv | g_a | b | f_a]; Mamba-1: [x | z].
    int ssm_in_dim() const {
        if (mamba1()) return 2 * ssm_inner();
        if (ssm_kda) return ssm_conv_dim() + 2 * ssm_head_dim + ssm_heads;
        return ssm_inner() + ssm_conv_dim() + (gdn() ? 2 : 1) * ssm_heads;
    }
    float ssm_bcdt_eps_value() const { return ssm_bcdt_eps > 0.0f ? ssm_bcdt_eps : norm_eps; }
    bool moe_layer(int l) const { return ffn_of(l) == 'e'; }
    int first_moe_layer() const {                         // n_layer when there is none
        for (int l = 0; l < n_layer; ++l) if (moe_layer(l)) return l;
        return n_layer;
    }
    bool rope_layer(int l) const { return nope_interval <= 0 || (l + 1) % nope_interval != 0; }
    // Query scale of a NoPE layer at position pos (attention temperature tuning).
    float attn_temp(int pos) const {
        if (attn_temp_scale <= 0.0f) return 1.0f;
        return std::log1p(std::floor(((float)pos + 1.0f) / attn_temp_floor)) * attn_temp_scale + 1.0f;
    }
    int moe_ff() const { return expert_ff > 0 ? expert_ff : ff(); }
    // Width of layer l's own gated MLP (Wgate/Wup/Wdown): the dense FFN, or the
    // shared expert of an MoE layer (0 when an MoE layer has none).
    int layer_ff(int l) const {
        if (ffn_of(l) == '-') return 0;
        if (moe_layer(l)) return shared_ff;
        return shared_double_ff && kv_shared(l) ? 2 * ff() : ff();
    }
    bool mla() const { return kv_lora_rank > 0; }
    int head_dim() const {
        if (mla()) return qk_nope_dim + qk_rope_dim;
        return head_dim_override > 0 ? head_dim_override : d_model / n_head;
    }
    int q_dim() const { return n_head * head_dim(); }                    // query width
    int o_dim() const { return mla() ? n_head * v_head_dim : q_dim(); }  // attention-output width
    int mla_cache_dim() const { return kv_lora_rank + qk_rope_dim; }     // cached floats per position
    // The sliding window of layer l (0 = global attention).
    int window_of(int l) const {
        if (sliding_window <= 0) return 0;
        return (sliding_pattern > 0 && (l + 1) % sliding_pattern == 0) ? 0 : sliding_window;
    }
    bool global_layer(int l) const { return window_of(l) == 0; }
    // Attention geometry of layer l (Gemma 4 global layers may differ).
    int head_dim_of(int l) const { return global_head_dim > 0 && global_layer(l) ? global_head_dim : head_dim(); }
    int kv_heads_of(int l) const { return global_kv_heads > 0 && global_layer(l) ? global_kv_heads : kv_heads(); }
    int q_dim_of(int l) const { return n_head * head_dim_of(l); }
    int kv_dim_of(int l) const { return kv_heads_of(l) * head_dim_of(l); }
    int o_dim_of(int l) const { return mla() ? o_dim() : q_dim_of(l); }
    bool k_eq_v(int l) const { return global_k_eq_v && global_layer(l); }
    int rotary_dim_of(int l) const { return global_rope_dim > 0 && global_layer(l) ? global_rope_dim : rotary_dim(); }
    // The layer whose K/V layer l attends to (itself unless it is a KV-sharing layer).
    int kv_source(int l) const {
        const int first = n_layer - kv_shared_layers;
        if (kv_shared_layers <= 0 || l < first) return l;
        for (int j = first - 1; j >= 0; --j)
            if (global_layer(j) == global_layer(l)) return j;
        return l;
    }
    bool kv_shared(int l) const { return kv_source(l) != l; }
    // Largest per-layer widths (scratch sizing).
    int max_q_dim() const { int m = 0; for (int l = 0; l < n_layer; ++l) m = std::max(m, q_dim_of(l)); return m; }
    int max_kv_dim() const { int m = 0; for (int l = 0; l < n_layer; ++l) m = std::max(m, kv_dim_of(l)); return m; }
    int max_o_dim() const { int m = 0; for (int l = 0; l < n_layer; ++l) m = std::max(m, o_dim_of(l)); return m; }
    int max_head_dim() const { int m = 0; for (int l = 0; l < n_layer; ++l) m = std::max(m, head_dim_of(l)); return m; }
    int max_layer_ff() const { int m = ff(); for (int l = 0; l < n_layer; ++l) m = std::max(m, layer_ff(l)); return m; }
    // First key position query position pos of layer l attends to (causal mask with
    // the layer's sliding window or attention chunk).
    int attn_lo(int l, int pos) const {
        if (attn_chunk > 0 && rope_layer(l)) return pos / attn_chunk * attn_chunk;
        const int w = window_of(l);
        return w > 0 ? std::max(0, pos - w + 1) : 0;
    }
    int rotary_dim() const { return mla() ? qk_rope_dim : (rope_dim > 0 ? rope_dim : head_dim()); }
    float rope_mscale() const { return rope_attn_factor > 0.0f ? rope_attn_factor : 1.0f; }
    // Inverse RoPE frequencies of layer l (rotary_dim()/2 entries): the layer's
    // base, linear scaling and per-frequency factors applied.
    std::vector<float> rope_inv_freq(int l) const;
    float attn_scale_value() const { return attn_scale > 0.0f ? attn_scale : 1.0f / std::sqrt((float)head_dim()); }
    int kv_heads() const { return n_kv_head > 0 ? n_kv_head : n_head; }  // KV heads (== n_head for MHA)
    int kv_dim() const { return kv_heads() * head_dim(); }              // K/V projection width
    bool recurrent_depth() const { return recur_layers > 0; }
    bool in_recur_block(int l) const { return recur_layers > 0 && l >= recur_start && l < recur_start + recur_layers; }
    // The trunk layer whose kind the MTP blocks copy: the last attention ('a')
    // layer (-1 when there is none).
    int mtp_ref_layer() const {
        for (int l = n_layer - 1; l >= 0; --l) if (mixer_of(l) == 'a') return l;
        return -1;
    }
};

// Fill `cfg`'s RoPE scaling fields (rope_linear_factor, rope_freq_factors,
// rope_attn_factor) from `rs`, computed exactly as transformers does. Uses
// cfg.rope_base, cfg.rotary_dim() and, for LongRoPE (long factors when
// cfg.max_seq exceeds the original context, like llama.cpp), cfg.max_seq.
// Throws std::invalid_argument for unknown types or inconsistent sizes.
void apply_rope_scaling(Config& cfg, const RopeScaling& rs);

class GPT {
public:
    explicit GPT(const Config& cfg, uint32_t seed = 1234);

    // Forward a single sequence of token ids → logits [T, vocab].
    Var forward(const std::vector<int>& ids);
    // Training forward with the multi-token-prediction modules: element 0 is the
    // trunk's logits [T, vocab] (as forward(ids)); element 1+j is module j's logits
    // [T-1-j, vocab], row r predicting next[j+r+1] from next[j+r] (`next` is the
    // next-token target sequence, next[p] = the token after ids[p]). Needs
    // mtp_layers > 0 and T > mtp_layers.
    std::vector<Var> forward_mtp(const std::vector<int>& ids, const std::vector<int>& next);
    // Greedy multi-token-prediction drafts from `tokens`, whose last token is the
    // newest sampled token and has not yet been run through the trunk. The trunk
    // processes all earlier tokens; returns up to `k` drafts, each the argmax of
    // an MTP module's logits, appended to `logits` ([drafts.size(), vocab]).
    std::vector<int> mtp_draft(const std::vector<int>& tokens, int k, std::vector<float>* logits = nullptr);
    // Draft statistics of the last generate_cached call that used mtp_draft.
    struct SpecStats { long long drafted = 0, accepted = 0, verify_steps = 0; };
    SpecStats last_spec_stats() const { return spec_stats_; }
    // Recurrent-depth statistics of the last generate_cached call on a model with
    // recur_layers: rows (token positions) run and block passes spent on them.
    struct DepthStats { long long rows = 0, passes = 0; };
    DepthStats last_depth_stats() const { return depth_stats_; }
    // Passes of the recurrent block in training forward and the default decode
    // depth (Config::recur_steps), e.g. sampled per batch for depth-robust training.
    void set_recur_steps(int steps);

    // Sampling controls for generation. Defaults reproduce plain greedy decoding.
    struct SampleConfig {
        float    temperature = 0.0f;   // <=0 → greedy argmax
        int      top_k = 0;            // 0 → disabled; else keep top-k logits
        float    top_p = 1.0f;         // 1 → disabled; else nucleus (cumulative-prob) cutoff
        float    repetition_penalty = 1.0f;  // 1 → disabled; >1 penalizes already-seen tokens
        uint32_t seed = 0;
        int      early_exit_draft = 0; // >0 (and < n_layer, greedy): early-exit
                                       // self-speculative decoding — draft with the
                                       // first `early_exit_draft` layers, verify with
                                       // the full model (lossless). Needs specDraftK>0.
        int      mtp_draft = 0;    // >0 (greedy, model with mtp_layers): draft this many
                                   // tokens per step with the multi-token-prediction
                                   // modules and verify them in one batched forward
                                   // (lossless: the output equals plain greedy decoding).
                                   // With more than one module it is at most mtp_layers.
        int      recur_steps = 0;      // >0: passes of the recurrent block per token at
                                       // decode time (0 → Config::recur_steps)
        float    recur_exit_tol = 0.0f; // >0: stop a token's passes once one changes its
                                       // hidden state by less than this (relative L2)
        // Called with each generated token as soon as it is final (streaming).
        // Returning false stops generation after that token (e.g. at an
        // end-of-turn token). Empty → generate n_new tokens.
        std::function<bool(int)> on_token;
    };

    // Fast autoregressive generation with a per-layer K/V cache: O(T) work per
    // new token instead of re-running the full forward (which is O(T²) per step).
    // Pure raw-float inference (no autograd tape). The greedy 2-arg form is
    // token-identical to the reference generate() free function.
    // `specDraftK > 0` enables lossless greedy speculative decoding: a bigram
    // drafter proposes up to specDraftK tokens and one batched forward verifies
    // them, so a run of correct guesses costs a single forward pass. The emitted
    // tokens are identical to the plain greedy path (specDraftK == 0); the draft
    // only changes how many forwards run. Active only for greedy sampling with
    // fp32/bf16 weights + fp32 KV; otherwise it decodes normally.
    std::vector<int> generate_cached(std::vector<int> prompt, int n_new,
                                     const SampleConfig& cfg, int specDraftK = 0);
    std::vector<int> generate_cached(std::vector<int> prompt, int n_new) {
        return generate_cached(std::move(prompt), n_new, SampleConfig{});
    }
    // Greedy speculative decode with a draft window of `k` tokens (lossless).
    std::vector<int> generate_speculative(std::vector<int> prompt, int n_new, int k,
                                          const SampleConfig& cfg) {
        return generate_cached(std::move(prompt), n_new, cfg, k);
    }
    std::vector<int> generate_speculative(std::vector<int> prompt, int n_new, int k) {
        return generate_cached(std::move(prompt), n_new, SampleConfig{}, k);
    }

    // Enable bf16-weight inference: the big matmul weights are cached as bf16
    // (uint16) and generate_cached runs on the in-tree bf16 GEMM (half the weight
    // bandwidth/footprint, fp32 accumulation). Training/the fp32 path are
    // unaffected. Idempotent; pass false to disable.
    void set_bf16_inference(bool on);
    bool bf16_inference() const { return bf16_inference_; }

    // Enable weight-only int8 inference: each big matmul weight is quantized to
    // int8 with a per-output-channel symmetric scale (~4× smaller than fp32) and
    // dequantized inside the GEMV during generate_cached. fp32 activations /
    // accumulation. Mutually exclusive with bf16 inference; training is
    // unaffected. Idempotent; pass false to disable.
    void set_int8_inference(bool on);
    bool int8_inference() const { return int8_inference_; }

    // Also quantize the activations (W8A8): each activation row is rounded to int8 with
    // its own scale (max|x| / 127) and the matmuls become exact int32 dot products on
    // AVX-VNNI / AVX2 / NEON (vgre/xla/w8a8_gemm.h). Lossy beyond weight-only int8 by at
    // most ws·(xs/2)·Σ|w8| per output; opt-in. Turning it on turns int8 inference on.
    void set_int8_activations(bool on);
    bool int8_activations() const { return int8_activations_; }

    // Enable 2-bit packed ternary (BitNet b1.58) weight-only inference: each of the
    // seven per-layer matmul weights is quantized to ternary {-1,0,+1} with a
    // per-output-column scale and packed 4 codes/byte (16× smaller than fp32). The
    // KV-cached decode path (M=1) then runs the mul-free packed GEMM, which is
    // memory-bound and measurably faster than dense fp32 at decode — see
    // docs/performanceResearch.md. Weights are lossily quantized; generation stays
    // deterministic. Idempotent; pass false to disable. Mutually exclusive with
    // bf16/int8 (the last one set wins). The embedding/output head stay fp32.
    void set_ternary_inference(bool on);
    bool ternary_inference() const { return ternary_inference_; }

    // Where the routed MoE experts of the inference paths (generate_cached's
    // decode and batched prefill, BatchDecoder, ffn_block) run. Vulkan runs every
    // routed row's gated MLP on the Vulkan compute tier (in-tree SPIR-V, any
    // Vulkan GPU or lavapipe) in the current weight format — fp32, bf16 (bf16
    // activations and hidden units as on the CPU), int8 or ternary (integer codes
    // with the per-channel scale applied after the sum, as the CPU kernels do).
    // Routing, the shared expert and the gated sum stay on the CPU in the same
    // order, so the result matches the CPU tier up to the order of the dot-product
    // sums and Vulkan's exp precision. Training forward keeps its experts on the
    // CPU. set_expert_backend(Vulkan) returns false (backend unchanged, `why` set)
    // when the build has no GPU tier or there is no Vulkan device; a launch the
    // GPU declines later runs on the CPU and is counted in expert_gpu_stats().
    enum class ExpertBackend { CPU = 0, Vulkan = 1 };
    bool set_expert_backend(ExpertBackend b, std::string* why = nullptr);
    ExpertBackend expert_backend() const;
    struct ExpertGpuStats {
        long long gpu_batches = 0;    // expert batches run on the GPU
        long long gpu_rows = 0;       // routed rows (token × expert) they carried
        long long cpu_fallbacks = 0;  // batches the GPU declined (run on the CPU)
        std::string last_fallback;    // why the last one was declined
    };
    ExpertGpuStats expert_gpu_stats() const;
    // Most packed expert weight floats per GPU batch (default 1<<26 per matrix);
    // larger expert sets are split into several batches.
    void set_expert_gpu_batch_floats(long long n);

    // The FFN block of layer `layer` (dense MLP or MoE, before any post-FFN norm
    // and the residual add) on residual-stream rows x [P, d_model], computed the
    // way the inference paths do: current weight format and expert backend.
    std::vector<float> ffn_block(int layer, const std::vector<float>& x);

    // Store the generation KV cache as int8 with a per-(position, head) absmax
    // scale instead of fp32. At long context the KV cache — not the weights —
    // dominates memory. Per head this stores Dh bytes + one fp32 scale instead
    // of 4·Dh bytes, a 4·Dh/(Dh+4) reduction — 3.2× at Dh=16, 3.8× at Dh=64,
    // approaching 4× as the head dim grows. Quantization is lossy (symmetric
    // absmax), but the perturbation is small enough that greedy decoding is
    // typically unchanged. Affects generate_cached() only; weights and
    // activations are untouched.
    void set_int8_kv_cache(bool on) { int8_kv_cache_ = on; }
    bool int8_kv_cache() const { return int8_kv_cache_; }

    // int4 KV cache: 4-bit packed (2 codes/byte) with the same per-(position,
    // head) absmax scale — ~7× smaller than fp32 (Dh/2 bytes + one scale per head
    // vs 4·Dh), a further ~2× over int8. Coarser than int8, so this trades a
    // little decode quality for memory; takes precedence over int8 when both set.
    void set_int4_kv_cache(bool on) { int4_kv_cache_ = on; }
    bool int4_kv_cache() const { return int4_kv_cache_; }

    // Batched prompt prefill (process the whole prompt through one GEMM per
    // projection instead of a per-token GEMV) — on by default; the result is
    // bit-identical to sequential prefill. Turn off for strict per-token
    // determinism checks or debugging. Ignored when a quantized KV cache is set
    // (those always prefill sequentially).
    void set_batched_prefill(bool on) { batched_prefill_ = on; }
    bool batched_prefill() const { return batched_prefill_; }

    void set_rope_norm(float rope_base, float norm_eps);
    // Sliding-window attention width (0 = full causal). Affects forward(),
    // generate_cached and BatchDecoder alike.
    void set_sliding_window(int window);
    // RoPE layout/scaling after construction (shapes are unaffected): rotated
    // dimensions per head (0 → head_dim) and the context-extension parameters.
    void set_rope_scaling(int rope_dim, const RopeScaling& rs);

    // Free the fp32 master copies of the big weights after quantizing, so the
    // resident footprint actually drops to the bf16 (½×) / int8 (¼×) size.
    // Requires set_bf16_inference / set_int8_inference first. The model becomes
    // SERVE-ONLY afterwards (forward()/training will throw); generation uses the
    // quantized caches. Tiny norm gains stay fp32.
    void drop_fp32_weights();
    bool fp32_dropped() const { return fp32_dropped_; }

    // All trainable parameters (for the optimizer).
    std::vector<Var>& parameters() { return params_; }
    // Canonically-named parameters (for checkpoint save/load), e.g.
    // "tok_emb", "layers.0.Wq", "final_g", "lm_head".
    std::vector<std::pair<std::string, Var>> named_parameters();
    const Config& config() const { return cfg_; }
    int64_t num_parameters() const;

private:
    friend class BatchDecoder;
    struct ExpertGpu;                       // GPU expert backend state (shared, thread-safe)
    std::shared_ptr<ExpertGpu> egpu_;
    // int8 weight + per-output-channel scale, for weight-only int8 inference.
    // `pk`: the same weight repacked for int8 activations (built only when they are on).
    struct Q8 { std::vector<int8_t> w; std::vector<float> scale; w8a8::Packed pk; };
    // 2-bit packed ternary weight + per-output-column scale, for BitNet inference.
    struct TernW { std::vector<uint8_t> packed; std::vector<float> scale; };
    // A matmul weight with its quantized inference caches.
    struct Mat {
        Var w;
        std::vector<uint16_t> bf16;
        Q8 q8;
        TernW tern;
    };
    // One routed MoE expert: gate/up [D, moe_ff], down [moe_ff, D].
    struct Expert { Mat gate, up, down; };
    struct Layer {
        Var ln1_g, Wq, Wk, Wv, Wo, ln2_g, Wgate, Wup, Wdown;
        Var bq, bk, bv;   // optional Q/K/V projection biases (null unless attn_bias)
        Var post_attn_g, post_ffn_g;  // sandwich-norm gains [D] (null unless cfg.sandwich_norm)
        Var layer_scalar;             // [1] (Gemma 4; null unless cfg.layer_scalar), not trained
        Var q_norm_g, k_norm_g;       // per-head QK-norm gains [head_dim] (null unless cfg.qk_norm)
        Var attn_sub_g, ffn_sub_g;  // BitNet SubLN gains (null unless cfg.sub_norm):
                                    // attn_sub_g[D] on the attention output before Wo,
                                    // ffn_sub_g[F] on the SwiGLU intermediate before Wdown
        // bf16 (uint16) caches of the big matmul weights, built on demand.
        std::vector<uint16_t> Wq_bf16, Wk_bf16, Wv_bf16, Wo_bf16,
                              Wgate_bf16, Wup_bf16, Wdown_bf16;
        // int8 caches of the same weights.
        Q8 Wq_q8, Wk_q8, Wv_q8, Wo_q8, Wgate_q8, Wup_q8, Wdown_q8;
        // 2-bit packed ternary caches (BitNet b1.58) of the same weights: `packed`
        // is K×⌈N/4⌉ bytes, `scale` is N per-column scales — see vgre/xla/ternary_gemm.h.
        TernW Wq_tern, Wk_tern, Wv_tern, Wo_tern, Wgate_tern, Wup_tern, Wdown_tern;
        // MoE (null/empty unless cfg.n_expert > 0): router [D, E] (kept fp32 so the
        // expert choice does not depend on the weight format), routed experts, and
        // the optional shared-expert gate [D, 1]. The shared expert itself is
        // Wgate/Wup/Wdown above.
        Var router, shexp_gate;
        Var router_bias;              // [E] selection-only bias (cfg.moe_selection_bias)
        // Gemma 4 MoE block (cfg.moe_parallel_dense): router input gain [D], per-expert
        // gate scale [E], the experts' pre-norm and the two branch post-norms [D].
        Var router_scale, expert_scale, pre_ffn2_g, post_ffn1_g, post_ffn2_g;
        std::vector<Expert> experts;
        // Multi-head latent attention (cfg.mla()). Wq is then the query projection
        // from x or from the q_lora bottleneck, each head laid out [rope | nope];
        // Wk/Wv are null. kv_a: x → latent [D, kv_lora]; k_pe: x → shared rotary
        // key [D, qk_rope]; W_uk [kv_lora, H*nope] and W_uv [kv_lora, H*v_dim]
        // expand the normalized latent (cached decode absorbs them into the query
        // and the output instead).
        Mat q_a, kv_a, k_pe;
        Var q_a_norm_g, kv_a_norm_g, W_uk, W_uv;
        // Recurrent mixer (cfg.ssm_layer(l)): in_proj [D, ssm_in_dim], out_proj
        // [ssm_inner, D], conv taps [conv_dim, ssm_conv] (+ bias [conv_dim]), dt bias
        // and A_log [ssm_heads]; Mamba-2 also the D skip [ssm_heads] and a gated-norm
        // gain [ssm_inner], Gated DeltaNet a shared per-head gain [ssm_head_dim].
        // Mamba-1 has A_log [I, N], D [I], dt bias [I], no gated norm, and x_proj
        // [I, dt_rank + 2N], dt_proj [dt_rank, I] and the optional dt/B/C gains.
        Mat ssm_in, ssm_out, ssm_x, ssm_dt;
        Mat moe_lat_in, moe_lat_out;   // latent MoE: [D, moe_latent] / [moe_latent, D]
        Var ssm_dt_norm_g, ssm_b_norm_g, ssm_c_norm_g;
        // Attention output gate [D, q_dim] (cfg.attn_out_gate).
        Mat attn_gate;
        Var ssm_conv_w, ssm_conv_b, ssm_dt_bias, ssm_A_log, ssm_D, ssm_norm_g;
        // Per-layer embedding block (cfg.ple_dim > 0): gate [D, ple_dim], out
        // [ple_dim, D] and the RMSNorm gain [D] on its output.
        Mat ple_gate, ple_out;
        Var ple_post_g;
    };
    // Matrix product Y[P,N] = X[P,K]·W[K,N] in the active weight format.
    using RowsMM = std::function<void(const float* X, int P, const float* Wf, const uint16_t* Wb,
                                      const Q8* q8, float* Y, int K, int N, const TernW* tw)>;
    // The MoE FFN of layer `Ly` on P normalized rows `Hn` [P,D] → `out` [P,D]:
    // route, run each selected expert over its tokens, gate-weighted sum, plus the
    // (optionally gated) shared expert. Shared by every raw inference path.
    // `Xres` [P,D] are the rows before the pre-FFN norm (read by the Gemma 4 block).
    void moeRows(const Layer& Ly, const float* Hn, const float* Xres, int P, float* out, const RowsMM& mm) const;
    bool moeRowsGpu(const Layer& Ly, const float* ein, int ED, int FE, int P,
                    const std::vector<std::vector<std::pair<int, float>>>& assign, float* acc,
                    const RowsMM& mm) const;
    // The router options of layer L (gate function, normalization, bias, groups).
    vgre::moe::RoutingOptions routingOptions(const Layer& L) const;
    // MLA projections of P normalized rows at absolute positions pos[0..P-1]:
    // rotated queries `Q` [P, q_dim] and cache rows `Lat` [P, mla_cache_dim]
    // (normalized latent | rotated shared key).
    void mlaProject(const Layer& Ly, const float* Hn, int P, const int* pos, const float* invFreq,
                    float* Q, float* Lat, const RowsMM& mm) const;
    // One layer's latent cache: fp32 rows (stride mla_cache_dim), or int8 codes /
    // packed int4 codes with two absmax scales per position (latent, rotary key).
    struct MlaCache {
        const float* f = nullptr;
        const int8_t* q8 = nullptr;
        const uint8_t* q4 = nullptr;
        const float* scale = nullptr;
    };
    // Absorbed MLA attention of one query row over cache rows lo..hi → `out` [o_dim].
    void mlaAttend(const Layer& Ly, const float* q, const MlaCache& cache, int lo, int hi,
                   float* out, std::vector<float>& scratch) const;
    // Per-layer embeddings: the inputs of every layer for P tokens `toks` whose
    // scaled embeddings are `X` [P,D] → `out` [P, n_layer·ple_dim]; and layer l's
    // PLE block applied in place to the rows `X` [P,D] (inputs `pli` from above).
    void pleInputs(const int* toks, const float* X, int P, float* out, const RowsMM& mm) const;
    void pleLayer(const Layer& Ly, int l, float* X, const float* pli, int P, const RowsMM& mm) const;
    // Recurrent state of one Mamba-2 / Gated DeltaNet / Mamba-1 layer for one
    // sequence: the last ssm_conv-1 conv inputs (oldest first) and the scan state
    // [ssm_heads, ssm_head_dim, ssm_state].
    struct SsmState { std::vector<float> conv, ssm; };
    SsmState newSsmState() const;
    // Recurrent mixer (Mamba-2, Gated DeltaNet or Mamba-1) of layer `Ly` on P normalized
    // rows `Hn` [P,D] → `out` [P,D].
    // Row p advances state `st[p]`; rows of one sequence share a state and come in
    // position order. With `trace`, a copy of st[p] after each row is appended.
    void ssmRows(const Layer& Ly, const float* Hn, int P, SsmState* const* st, float* out, const RowsMM& mm,
                 std::vector<SsmState>* trace = nullptr) const;
    // Attention output gate: Ao [P, q_dim] ×= sigmoid(Hn·W_gate), in place.
    void attnGateRows(const Layer& Ly, const float* Hn, int P, float* Ao, const RowsMM& mm) const;
    // Dense FFN of layer `Ly` (F wide) on P rows `Hn` → `out` [P,D]: the gated MLP
    // (SwiGLU/GeGLU, BitNet SubLN) or the ungated relu² MLP.
    void ffnRows(const Layer& Ly, const float* Hn, int P, int F, float* out, const RowsMM& mm) const;
    Config            cfg_;
    Var               tok_emb_;     // [V, D]
    std::vector<Layer> layers_;
    Var               final_g_;     // [D]
    Var               lm_head_;     // [D, V]
    // Multi-token-prediction modules (cfg.mtp_layers): the embedding and hidden
    // norms, the [2D, D] input projection, the decoder block (built like layer
    // cfg.mtp_ref_layer()) and the norm before the shared output head.
    struct MtpModule { Var enorm_g, hnorm_g, head_norm_g; Mat eh; Layer block; };
    std::vector<MtpModule> mtp_;
    SpecStats              spec_stats_;
    DepthStats             depth_stats_;
    // Every decoder block, trunk then MTP (weight-cache builders iterate these).
    std::vector<Layer*> allLayers();
    void initLayer(Layer& L, int li, std::mt19937& rng);
    // One decoder block of the training forward: layer `L` built like trunk layer
    // `l`, on rows `x` [T, D] (positions 0..T-1). `pli` and the per-layer K/V
    // lists serve per-layer embeddings and KV sharing (trunk layers only).
    Var blockForward(const Layer& L, int l, const Var& x, const Var& pli,
                     std::vector<Var>* layerK, std::vector<Var>* layerV);
    // The trunk's final hidden rows (before the final norm) and logits.
    Var trunkHidden(const std::vector<int>& ids);
    Var headLogits(const Var& xn);
    // Per-layer embeddings (cfg.ple_dim > 0): the table [V, n_layer·ple_dim]
    // (its q8 cache is per row, like tok_emb), the projection [D, n_layer·ple_dim]
    // and the per-layer RMSNorm gain [ple_dim].
    Mat               ple_emb_, ple_proj_;
    Var               ple_norm_g_;
    std::vector<Var>  params_;
    bool                  bf16_inference_ = false;
    bool                  int8_inference_ = false;
    bool                  int8_activations_ = false;   // W8A8 (with int8_inference_)
    bool                  ternary_inference_ = false;
    bool                  int8_kv_cache_  = false;
    bool                  int4_kv_cache_  = false;
    bool                  batched_prefill_ = true;
    bool                  fp32_dropped_   = false;
    std::vector<uint16_t> tok_emb_bf16_, lm_head_bf16_;
    // int8 caches. tok_emb is quantized PER ROW (per token): the row scale serves
    // both the embedding gather (dequant a row) and, when tied, the output head
    // (per-vocab output scale). lm_head (untied) is quantized per output channel.
    Q8                    tok_emb_q8_, lm_head_q8_;
    // Ternary output-head caches. Untied: lm_head [D,V]. Tied: tok_embᵀ [D,V]
    // (a separate packed copy so tok_emb stays fp32 for the embedding gather).
    TernW                 lm_head_tern_, tok_emb_head_tern_;
};

// ── Continuous batching ──────────────────────────────────────────────────────
// Decodes many independent requests together: every step() runs ONE forward
// over the latest token of each active sequence plus pending prompt tokens of
// newly added ones (chunked prefill), so each weight matrix is read once per
// step for the whole batch instead of once per request — the decode regime is
// bound by weight bandwidth, so B concurrent requests cost far less than B× one.
// Each sequence has its own KV cache (fp32, or int8/int4 per the model's
// setting at construction) and sampling state, and its tokens are identical to
// GPT::generate_cached on the same prompt and SampleConfig (the batched
// projections are bit-identical to the single-row ones; tested per weight mode).
// SampleConfig::on_token is not used — step() returns the tokens instead; a
// token listed in `stopIds` is returned and then ends its sequence (as an
// on_token callback returning false would). Not thread-safe: one owner thread.
class BatchDecoder {
public:
    struct Event {
        int  id;        // the sequence add() returned
        int  token;     // generated token, or -1 when it finished without one
        bool finished;  // the sequence ended with this event (removed)
    };
    // `maxPrefillRows` caps the prompt tokens processed per step (longer
    // prompts prefill over several steps while other sequences keep decoding).
    explicit BatchDecoder(GPT& model, int maxPrefillRows = 512);
    ~BatchDecoder();
    BatchDecoder(const BatchDecoder&) = delete;
    BatchDecoder& operator=(const BatchDecoder&) = delete;

    // Queue a request; throws the same exceptions as generate_cached for invalid
    // input. Returns its id.
    int add(std::vector<int> prompt, int n_new, const GPT::SampleConfig& sc,
            std::vector<int> stopIds = {});
    // One batched forward + one sampled token per ready sequence.
    std::vector<Event> step();
    // Drop a sequence (no further events). Unknown ids are ignored.
    void cancel(int id);
    // Sequences added and not yet finished or cancelled.
    int active() const;
    // Speculative draft/accept counts accumulated by this decoder.
    GPT::SpecStats spec_stats() const;
    // Recurrent-depth rows and passes accumulated by this decoder.
    GPT::DepthStats depth_stats() const;

private:
    friend class GPT;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Autoregressive generation. temperature<=0 → greedy argmax; otherwise sample
// from the temperature-scaled softmax with the given RNG seed. Returns prompt +
// generated ids (capped at cfg.max_seq).
std::vector<int> generate(GPT& model, std::vector<int> prompt, int n_new,
                          float temperature = 0.0f, uint32_t seed = 0);

// Training loss of one sequence: the trunk's mean next-token cross-entropy, plus
// (with mtp_layers > 0) mtp_loss_weight × the mean of the modules' cross-entropies
// on the tokens further ahead. `next` is the target sequence (next[p] follows ids[p]).
Var lm_loss(GPT& model, const std::vector<int>& ids, const std::vector<int>& next);

// ── Checkpoint I/O (safetensors F32) ─────────────────────────────────────────
// Writes the model's named parameters as a standard safetensors file (the Config
// is stored in the __metadata__ header), so checkpoints round-trip here and load
// through the existing vgre::xla::SafeTensors reader / inference path.
bool save_checkpoint(GPT& model, const std::string& path);
// Loads parameters by name into a model whose Config matches the checkpoint.
bool load_checkpoint(GPT& model, const std::string& path);

// Load a Hugging Face dense Llama-family safetensors checkpoint (including Qwen3)
// into a GPT whose Config matches it (dimensions, head_dim and architecture options).
// Handles the
// [out,in]→[in,out] transpose, the HF↔VGRE RoPE convention (per-head q/k row
// permute), and grouped-query attention (KV-head replication). Returns false on a
// missing tensor or shape/GQA mismatch (no partial/incorrect load).
bool load_llama_safetensors(GPT& model, const std::string& path);

// Same, from a llama.cpp GGUF checkpoint (quantized tensors are dequantized to
// f32 by the reader). Arch `llama` GGUFs already carry llama.cpp's interleaving
// q/k permute; `qwen2` and `qwen3` keep rotate-half order and get the permute here. The
// file's RoPE description (rotated dims, linear/YaRN metadata, Llama-3.1
// `rope_freqs` factors, LongRoPE tensors) is applied to the model. Dispatches to
// Phi-3, Gemma and Qwen3 loaders/tensors by architecture; unknown architectures are refused.
bool load_gguf_llama(GPT& model, const std::string& path);

// Phi-3 (and Phi-4, arch `phi3`): a Llama block whose Q/K/V and gate/up
// projections are stored fused (`qkv_proj` / `gate_up_proj`, GGUF `attn_qkv` /
// `ffn_up`); the loader splits them. LongRoPE (128k-context) and partial rotary
// embeddings (Phi-4-mini) come from the GGUF; for safetensors set them with
// GPT::set_rope_scaling first. load_gguf_llama dispatches here for arch phi3.
bool load_phi3_safetensors(GPT& model, const std::string& path);
bool load_gguf_phi3(GPT& model, const std::string& path);

// BitNet-b1.58 from a llama.cpp GGUF checkpoint (arch `bitnet-b1.58`; the ternary
// linears are ggml type 36 = I2_S, dequantized to f32 by the reader). Identical to
// load_gguf_llama plus the two SubLN gains per block (`attn_sub_norm`/`ffn_sub_norm`);
// the model's Config must have sub_norm=true (and tie_embeddings=true — BitNet ties
// the head). Returns false on any missing tensor or shape mismatch.
bool load_gguf_bitnet(GPT& model, const std::string& path);

// Gemma 1/2/3 text models. The Config must carry the Gemma options
// (gemma_config_from_gguf fills them from GGUF metadata; for safetensors set them
// from config.json: head_dim, hidden_activation → gelu_ffn, query_pre_attn_scalar
// → attn_scale, the soft caps, sliding_window/pattern, rope_local_base_freq,
// rope_scaling). Hugging Face stores RMSNorm gains as g with y = x̂·(1+g); the
// safetensors loader adds the 1 (llama.cpp's GGUF conversion already has). Both
// q/k layouts are rotate-half, so the RoPE permute applies to both formats (and
// to the QK-norm gains). The multimodal Gemma 3 checkpoints' language-model
// prefix is detected. load_gguf_llama dispatches here for arch gemma/gemma2/gemma3/
// gemma4. Gemma 4 (detected by its per-layer `layer_scalar`) stores plain gains;
// its global layers' own head size and KV heads, K = V (no v_proj; o_proj is
// permuted to match the permuted keys), proportional RoPE (the permute spans the
// whole head) and KV-sharing layers (no K/V tensors) follow the Config.
bool load_gemma_safetensors(GPT& model, const std::string& path);
bool load_gguf_gemma(GPT& model, const std::string& path);
// Build the Config of a Gemma-family GGUF (arch gemma, gemma2, gemma3 or gemma4)
// from its metadata, as llama.cpp interprets it (Gemma 4: the per-layer
// sliding-pattern / head_count_kv / feed_forward_length arrays, key_length vs
// key_length_swa, shared_kv_layers, rope_freqs for proportional RoPE, absent
// attn_v for K = V, embedding_length_per_layer_input for per-layer embeddings;
// the MoE block is refused). `max_seq` caps the context (0 → the
// file's context length, at most 8192). Returns false with `err` set otherwise.
bool gemma_config_from_gguf(const std::string& path, int max_seq, Config& cfg, std::string* err = nullptr);
// Build the Config of a DeepSeek-V2/V3 GGUF (llama.cpp arch deepseek2): latent
// attention dimensions, leading dense layers, routed/shared experts and the
// router (softmax or sigmoid gates, groups, weight scale and normalization), and
// the attention scale YaRN implies. Load the weights with load_gguf_llama.
bool deepseek_config_from_gguf(const std::string& path, int max_seq, Config& cfg, std::string* err = nullptr);
// Build the Config of a Llama 4 GGUF (llama.cpp arch llama4) as llama.cpp reads it:
// interleaved MoE layers with input-gated sigmoid experts and a shared expert,
// NoPE layers with attention temperature, chunked attention, L2 QK-norm.
bool llama4_config_from_gguf(const std::string& path, int max_seq, Config& cfg, std::string* err = nullptr);

// Mamba-2 (Mamba2ForCausalLM) and Nemotron-H (NemotronHForCausalLM, dense and
// MoE) checkpoints: one mixer per block — Mamba-2 SSM, attention without RoPE, a
// relu² MLP or a relu² MoE with a sigmoid router — each mapped to one GPT layer
// whose other slot is empty (Config::layer_mixers / layer_ffns, ffn_relu2, the
// ssm_* geometry). Safetensors use the `backbone.` (or `model.`) names;
// load_llama_safetensors and load_gguf_llama dispatch here for them and for GGUF
// arch mamba2 / nemotron_h / nemotron_h_moe. Returns false when a block's kind or
// a tensor shape does not match the Config.
bool load_hybrid_safetensors(GPT& model, const std::string& path);
bool load_gguf_hybrid(GPT& model, const std::string& path);
// True when a safetensors file has Mamba-2 / Nemotron-H block names.
bool is_hybrid_safetensors(const std::string& path);
// Build the Config of a Mamba-2 / Nemotron-H GGUF as llama.cpp reads it: a block
// with KV heads is attention, one with neither KV heads nor an FFN width is
// Mamba-2, the rest are MLP (or MoE when the block has an expert router). For
// Qwen3-Next / Qwen3.5 GGUF (arch qwen3next, qwen35, qwen35moe) the Gated DeltaNet
// layers come from attention.recurrent_layers (or full_attention_interval), with
// gated attention, QK-norm, partial RoPE and dense or MoE FFNs; load_gguf_hybrid
// and load_gguf_llama load those files too.
bool hybrid_config_from_gguf(const std::string& path, int max_seq, Config& cfg, std::string* err = nullptr);
// Qwen3-Next (Qwen3NextForCausalLM) and Qwen3.5 / Qwen3.5-MoE text checkpoints:
// Gated DeltaNet ('g') and output-gated attention ('a') layers with dense or MoE
// FFNs (Config::attn_out_gate, the ssm_* sizes). load_llama_safetensors dispatches
// here when the Config has Gated DeltaNet layers or the attention output gate.
bool load_qwen3next_safetensors(GPT& model, const std::string& path);
bool load_gguf_qwen3next(GPT& model, const std::string& path);
// Mamba-1 family: Jamba (JambaForCausalLM — Mamba-1 ('s') and RoPE-free attention
// layers, each with a dense SwiGLU or an unnormalized-softmax MoE FFN), Mamba
// (MambaForCausalLM) and FalconMamba (FalconMambaForCausalLM, ssm_bcdt_norm = 2).
// load_llama_safetensors dispatches here when the Config has Mamba-1 layers;
// load_gguf_llama / load_gguf_hybrid for GGUF arch jamba / mamba. Returns false
// when a layer's kind or a tensor shape does not match the Config.
bool load_mamba1_safetensors(GPT& model, const std::string& path);
bool load_gguf_mamba1(GPT& model, const std::string& path);
// Build the Config of a Jamba / Mamba GGUF as llama.cpp reads it (Jamba: layers
// with KV heads are attention, the rest Mamba-1; a layer with an expert router has
// a MoE FFN). hybrid_config_from_gguf delegates here for those archs.
bool mamba1_config_from_gguf(const std::string& path, int max_seq, Config& cfg, std::string* err = nullptr);
// Granite family: Granite 3.x dense (GraniteForCausalLM) and MoE
// (GraniteMoe(Shared)ForCausalLM — fused expert tensors, optional shared MLP),
// Granite-4 hybrids (GraniteMoeHybridForCausalLM — Mamba-2 and NoPE/RoPE attention
// layers, MoE with a shared MLP or a dense MLP) and Bamba (BambaForCausalLM),
// with the µP scalars in Config (embed_mult, residual_mult, logits_scaling,
// attn_scale). load_llama_safetensors dispatches here when the checkpoint has
// Granite MoE / shared-MLP or Mamba-2 tensors; load_gguf_llama / load_gguf_hybrid
// for GGUF arch granite / granitemoe / granitehybrid, whose Config
// granite_config_from_gguf (and hybrid_config_from_gguf) reads from the metadata.
bool load_granite_safetensors(GPT& model, const std::string& path);
bool load_gguf_granite(GPT& model, const std::string& path);
bool granite_config_from_gguf(const std::string& path, int max_seq, Config& cfg, std::string* err = nullptr);
// Falcon-H1 (FalconH1ForCausalLM): every layer runs attention and a Mamba-2 mixer
// in parallel ('h' layers) followed by a dense SwiGLU FFN. Its µP multipliers
// (attention in/out, key, SSM in/out, the z/x/B/C/dt multipliers, MLP gate/down)
// are read from the config.json beside the safetensors and folded into the
// weights, as llama.cpp's converter does; the embedding and lm_head multipliers
// stay Config scalars (embed_mult, logits_scaling = 1 / lm_head_multiplier) and
// must agree with config.json. GGUF arch falcon-h1 carries the folded weights;
// falcon_h1_config_from_gguf (and hybrid_config_from_gguf) reads its Config.
bool load_falcon_h1_safetensors(GPT& model, const std::string& path);
bool load_gguf_falcon_h1(GPT& model, const std::string& path);
bool falcon_h1_config_from_gguf(const std::string& path, int max_seq, Config& cfg, std::string* err = nullptr);
// Kimi Linear (KimiLinearForCausalLM): Kimi Delta Attention layers ('g' with
// Config::ssm_kda) and NoPE multi-head latent attention layers (kv_lora_rank > 0,
// nope_interval = 1), a dense first layer and DeepSeek-V3-style sigmoid-routed MoE
// with a shared expert. From Hugging Face safetensors or llama.cpp GGUF arch
// kimi-linear (kimi_linear_config_from_gguf reads its Config; the lower-bounded
// "safe" KDA gate is refused).
bool load_kimi_linear_safetensors(GPT& model, const std::string& path);
bool load_gguf_kimi_linear(GPT& model, const std::string& path);
bool kimi_linear_config_from_gguf(const std::string& path, int max_seq, Config& cfg, std::string* err = nullptr);

// ── Data pipeline ────────────────────────────────────────────────────────────
// A flat token stream that yields random (input, target) windows for training;
// targets are the inputs shifted by one (next-token prediction).
class TokenStream {
public:
    explicit TokenStream(std::vector<int> tokens) : tokens_(std::move(tokens)) {}
    // Fill ids/tgt with a random length-T window (tgt = ids shifted by 1).
    void sample(int T, std::mt19937& rng,
                std::vector<int>& ids, std::vector<int>& tgt) const;
    size_t size() const { return tokens_.size(); }

private:
    std::vector<int> tokens_;
};

}  // namespace model
}  // namespace xla
}  // namespace vgre

#endif  // VGRE_XLA_MODEL_H
