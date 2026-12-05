#!/usr/bin/env python3
"""Regenerate the tiny mixture-of-experts fixtures used by tests/xla/test_moe_loader.cpp.

    python tests/data/moe_tiny/make_fixture.py   (needs torch, transformers, gguf)

Three small random models built with Hugging Face transformers (the reference),
each saved as safetensors (one tensor per expert, as the Hub checkpoints are)
and as a GGUF laid out the way llama.cpp's converter writes it (experts stacked
into one [E, out, in] tensor per projection), with reference logits for a fixed
token sequence:

* mixtral  — 4 experts, top-2, renormalized gates. GGUF arch `llama` (q/k
  permuted to the interleaved order), `ffn_gate_inp` + `ffn_*_exps`.
* qwen2moe — 4 experts, top-2, gates not renormalized, Q/K/V bias, and a shared
  expert scaled by sigmoid(x·w). GGUF arch `qwen2moe`, `ffn_*_shexp`,
  `ffn_gate_inp_shexp`.
* qwen3moe — 6 experts, top-2, renormalized gates, QK-norm, a 24-wide head.
  GGUF arch `qwen3moe`.

DeepSeek-V2/V3 (latent attention, grouped routing) and Llama 4 (interleaved
input-gated experts stored fused, NoPE layers, chunked attention) follow below;
`python make_fixture.py llama4` regenerates only the named kinds. Dense Gemma 4
(per-kind head geometry, K = V, KV sharing, layer scalars) and Gemma 4 with per-layer
embeddings (gemma4_ple) are the last fixtures.
"""
import json
import os

import numpy as np
import torch
import gguf
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import (MixtralConfig, MixtralForCausalLM, Qwen2MoeConfig, Qwen2MoeForCausalLM,
                          Qwen3MoeConfig, Qwen3MoeForCausalLM)

HERE = os.path.dirname(os.path.abspath(__file__))
IDS = [1, 45, 99, 17, 200, 3, 128, 64, 7, 250, 11, 90, 33, 160, 5, 42]
COMMON = dict(vocab_size=256, hidden_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
              rms_norm_eps=1e-5, tie_word_embeddings=False, max_position_embeddings=128,
              pad_token_id=0, bos_token_id=1, eos_token_id=2)


def llama_permute(w, n_head):
    """llama.cpp LlamaModel.permute: rotate-half rows → interleaved rows."""
    return w.reshape(n_head, 2, w.shape[0] // n_head // 2, *w.shape[1:]).swapaxes(1, 2).reshape(w.shape)


def build(kind):
    if kind == "mixtral":
        cfg = MixtralConfig(intermediate_size=96, num_local_experts=4, num_experts_per_tok=2, **COMMON)
        return cfg, MixtralForCausalLM
    if kind == "qwen2moe":
        cfg = Qwen2MoeConfig(intermediate_size=96, moe_intermediate_size=48, shared_expert_intermediate_size=80,
                             num_experts=4, num_experts_per_tok=2, norm_topk_prob=False, **COMMON)
        return cfg, Qwen2MoeForCausalLM
    cfg = Qwen3MoeConfig(intermediate_size=96, moe_intermediate_size=40, num_experts=6, num_experts_per_tok=2,
                         norm_topk_prob=True, head_dim=24, **COMMON)
    return cfg, Qwen3MoeForCausalLM


ATTN = {"input_layernorm.weight": "attn_norm.weight", "post_attention_layernorm.weight": "ffn_norm.weight",
        "self_attn.q_proj.weight": "attn_q.weight", "self_attn.k_proj.weight": "attn_k.weight",
        "self_attn.v_proj.weight": "attn_v.weight", "self_attn.o_proj.weight": "attn_output.weight",
        "self_attn.q_proj.bias": "attn_q.bias", "self_attn.k_proj.bias": "attn_k.bias",
        "self_attn.v_proj.bias": "attn_v.bias",
        "self_attn.q_norm.weight": "attn_q_norm.weight", "self_attn.k_norm.weight": "attn_k_norm.weight",
        "block_sparse_moe.gate.weight": "ffn_gate_inp.weight", "mlp.gate.weight": "ffn_gate_inp.weight",
        "mlp.shared_expert.gate_proj.weight": "ffn_gate_shexp.weight",
        "mlp.shared_expert.up_proj.weight": "ffn_up_shexp.weight",
        "mlp.shared_expert.down_proj.weight": "ffn_down_shexp.weight",
        "mlp.shared_expert_gate.weight": "ffn_gate_inp_shexp.weight"}
TOP = {"model.embed_tokens.weight": "token_embd.weight", "model.norm.weight": "output_norm.weight",
       "lm_head.weight": "output.weight"}
# Per-expert Hugging Face projection → llama.cpp stacked tensor.
EXPERT = {"w1": "ffn_gate_exps", "w3": "ffn_up_exps", "w2": "ffn_down_exps",
          "gate_proj": "ffn_gate_exps", "up_proj": "ffn_up_exps", "down_proj": "ffn_down_exps"}


def write_gguf(path, kind, cfg, st_path):
    arch = {"mixtral": "llama", "qwen2moe": "qwen2moe", "qwen3moe": "qwen3moe"}[kind]
    hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    n_exp = cfg.num_local_experts if kind == "mixtral" else cfg.num_experts
    w = gguf.GGUFWriter(path, arch)
    w.add_context_length(cfg.max_position_embeddings)
    w.add_embedding_length(cfg.hidden_size)
    w.add_feed_forward_length(cfg.intermediate_size)
    w.add_block_count(cfg.num_hidden_layers)
    w.add_head_count(cfg.num_attention_heads)
    w.add_head_count_kv(cfg.num_key_value_heads)
    w.add_key_length(hd)
    w.add_value_length(hd)
    w.add_layer_norm_rms_eps(cfg.rms_norm_eps)
    w.add_rope_dimension_count(hd)
    w.add_rope_freq_base(cfg.rope_parameters["rope_theta"])
    w.add_expert_count(n_exp)
    w.add_expert_used_count(cfg.num_experts_per_tok)
    if kind != "mixtral":
        w.add_expert_feed_forward_length(cfg.moe_intermediate_size)
    if kind == "qwen2moe":
        w.add_expert_shared_feed_forward_length(cfg.shared_expert_intermediate_size)
    w.add_tokenizer_model("llama")
    w.add_token_list([f"<t{i}>".encode() for i in range(cfg.vocab_size)])
    stacks = {}
    # Read back the saved checkpoint: in memory transformers fuses the experts,
    # the file has one tensor per expert like the published checkpoints.
    with safe_open(st_path, "pt") as f:
        state = {k: f.get_tensor(k) for k in f.keys()}
    for k, v in sorted(state.items()):
        v = v.float()
        if k in TOP:
            w.add_tensor(TOP[k], v.numpy())
            continue
        parts = k.split(".")
        layer, rest = parts[2], ".".join(parts[3:])
        if ".experts." in rest:
            e = int(rest.split(".experts.")[1].split(".")[0])
            proj = rest.split(".")[-2]
            stacks.setdefault((layer, EXPERT[proj]), {})[e] = v.numpy()
            continue
        if kind == "mixtral" and rest == "self_attn.q_proj.weight":
            v = llama_permute(v, cfg.num_attention_heads)
        if kind == "mixtral" and rest == "self_attn.k_proj.weight":
            v = llama_permute(v, cfg.num_key_value_heads)
        if rest == "mlp.shared_expert_gate.weight":
            v = v.reshape(-1)                         # llama.cpp stores it as [D]
        w.add_tensor(f"blk.{layer}.{ATTN[rest]}", v.numpy())
    for (layer, name), per in sorted(stacks.items()):
        w.add_tensor(f"blk.{layer}.{name}.weight", np.stack([per[e] for e in range(n_exp)]))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


import sys  # noqa: E402
ONLY = sys.argv[1:]

for kind in [k for k in ("mixtral", "qwen2moe", "qwen3moe") if not ONLY or k in ONLY]:
    torch.manual_seed({"mixtral": 21, "qwen2moe": 22, "qwen3moe": 23}[kind])
    cfg, cls = build(kind)
    model = cls(cfg).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0.0, 0.2)
    out = os.path.join(HERE, kind)
    os.makedirs(out, exist_ok=True)
    model.save_pretrained(out, safe_serialization=True)
    with torch.no_grad():
        logits = model(torch.tensor([IDS])).logits[0].float().numpy()
    logits.astype("<f4").tofile(os.path.join(out, "ref_logits.f32"))
    json.dump({"ids": IDS, "vocab": cfg.vocab_size}, open(os.path.join(out, "ref.json"), "w"))
    write_gguf(os.path.join(out, "model.gguf"), kind, cfg, os.path.join(out, "model.safetensors"))
    print(kind, "written:", sorted(os.listdir(out)))


# ── DeepSeek-V2 / V3: multi-head latent attention + DeepSeek mixture of experts ──
from transformers import DeepseekV2Config, DeepseekV2ForCausalLM, DeepseekV3Config, DeepseekV3ForCausalLM  # noqa: E402

DS_COMMON = dict(vocab_size=256, hidden_size=64, intermediate_size=96, num_hidden_layers=3, num_attention_heads=4,
                 num_key_value_heads=4, rms_norm_eps=1e-6, tie_word_embeddings=False, max_position_embeddings=128,
                 kv_lora_rank=32, qk_rope_head_dim=8, qk_nope_head_dim=16, v_head_dim=12, moe_intermediate_size=32,
                 n_routed_experts=8, num_experts_per_tok=2, first_k_dense_replace=1, n_group=4, topk_group=2,
                 pad_token_id=0, bos_token_id=1, eos_token_id=2)
DS_ATTN = {"input_layernorm.weight": "attn_norm.weight", "post_attention_layernorm.weight": "ffn_norm.weight",
           "self_attn.q_proj.weight": "attn_q.weight", "self_attn.q_a_proj.weight": "attn_q_a.weight",
           "self_attn.q_a_layernorm.weight": "attn_q_a_norm.weight", "self_attn.q_b_proj.weight": "attn_q_b.weight",
           "self_attn.kv_a_proj_with_mqa.weight": "attn_kv_a_mqa.weight",
           "self_attn.kv_a_layernorm.weight": "attn_kv_a_norm.weight", "self_attn.o_proj.weight": "attn_output.weight",
           "mlp.gate_proj.weight": "ffn_gate.weight", "mlp.up_proj.weight": "ffn_up.weight",
           "mlp.down_proj.weight": "ffn_down.weight", "mlp.gate.weight": "ffn_gate_inp.weight",
           "mlp.gate.e_score_correction_bias": "exp_probs_b.bias",
           "mlp.shared_experts.gate_proj.weight": "ffn_gate_shexp.weight",
           "mlp.shared_experts.up_proj.weight": "ffn_up_shexp.weight",
           "mlp.shared_experts.down_proj.weight": "ffn_down_shexp.weight"}


def build_deepseek(kind):
    if kind == "deepseek_v2":
        # V2-Lite style: no query bottleneck, softmax gates, group-limited greedy,
        # two shared experts, a routed weight scale.
        cfg = DeepseekV2Config(q_lora_rank=None, n_shared_experts=2, topk_method="group_limited_greedy",
                               norm_topk_prob=False, routed_scaling_factor=1.5,
                               rope_parameters={"rope_type": "default", "rope_theta": 10000.0}, **DS_COMMON)
        return cfg, DeepseekV2ForCausalLM
    # V3: query bottleneck, sigmoid gates with a selection bias, top-2-sum groups,
    # renormalized and scaled gates, YaRN (with the mscale attention correction).
    cfg = DeepseekV3Config(q_lora_rank=24, n_shared_experts=1, norm_topk_prob=True, routed_scaling_factor=2.5,
                           rope_parameters={"rope_type": "yarn", "rope_theta": 10000.0, "factor": 4.0,
                                            "original_max_position_embeddings": 32, "beta_fast": 32, "beta_slow": 1,
                                            "mscale": 1.0, "mscale_all_dim": 1.0}, **DS_COMMON)
    return cfg, DeepseekV3ForCausalLM


def write_deepseek_gguf(path, kind, cfg, st_path, mtp_layers=0):
    import math
    w = gguf.GGUFWriter(path, "deepseek2")
    w.add_context_length(cfg.max_position_embeddings)
    w.add_embedding_length(cfg.hidden_size)
    w.add_feed_forward_length(cfg.intermediate_size)
    w.add_block_count(cfg.num_hidden_layers + mtp_layers)
    w.add_head_count(cfg.num_attention_heads)
    w.add_head_count_kv(1)
    w.add_layer_norm_rms_eps(cfg.rms_norm_eps)
    w.add_rope_dimension_count(cfg.qk_rope_head_dim)
    w.add_rope_freq_base(cfg.rope_parameters["rope_theta"])
    if cfg.q_lora_rank:
        w.add_q_lora_rank(cfg.q_lora_rank)
    w.add_kv_lora_rank(cfg.kv_lora_rank)
    # Current llama.cpp conversions: absorbed (MQA) lengths + the MLA head widths.
    w.add_key_length(cfg.kv_lora_rank + cfg.qk_rope_head_dim)
    w.add_value_length(cfg.kv_lora_rank)
    w.add_key_length_mla(cfg.qk_nope_head_dim + cfg.qk_rope_head_dim)
    w.add_value_length_mla(cfg.v_head_dim)
    w.add_leading_dense_block_count(cfg.first_k_dense_replace)
    w.add_expert_count(cfg.n_routed_experts)
    w.add_expert_used_count(cfg.num_experts_per_tok)
    w.add_expert_feed_forward_length(cfg.moe_intermediate_size)
    w.add_expert_shared_count(cfg.n_shared_experts)
    w.add_expert_weights_scale(cfg.routed_scaling_factor)
    w.add_expert_weights_norm(bool(cfg.norm_topk_prob))
    w.add_expert_gating_func(gguf.ExpertGatingFuncType.SIGMOID if kind == "deepseek_v3"
                             else gguf.ExpertGatingFuncType.SOFTMAX)
    w.add_expert_group_count(cfg.n_group)
    w.add_expert_group_used_count(cfg.topk_group)
    if mtp_layers:
        w.add_nextn_predict_layers(mtp_layers)
    rp = cfg.rope_parameters
    if rp.get("rope_type") == "yarn":
        w.add_rope_scaling_type(gguf.RopeScalingType.YARN)
        w.add_rope_scaling_factor(rp["factor"])
        w.add_rope_scaling_orig_ctx_len(rp["original_max_position_embeddings"])
        w.add_rope_scaling_yarn_log_mul(0.1 * rp["mscale_all_dim"])
    w.add_tokenizer_model("llama")
    w.add_token_list([f"<t{i}>".encode() for i in range(cfg.vocab_size)])
    H, nope, vd, R = cfg.num_attention_heads, cfg.qk_nope_head_dim, cfg.v_head_dim, cfg.kv_lora_rank
    with safe_open(st_path, "pt") as f:
        state = {k: f.get_tensor(k) for k in f.keys()}
    stacks = {}
    for k, v in sorted(state.items()):
        if k.endswith(".weight_scale_inv"):
            continue
        if v.dtype == getattr(torch, "float8_e4m3fn", None):
            scale = state.get(k[:-len(".weight")] + ".weight_scale_inv")
            if scale is None:
                raise ValueError(f"FP8 tensor {k} has no weight_scale_inv")
            scale = scale.float().repeat_interleave(128, 0).repeat_interleave(128, 1)
            v = v.float() * scale[:v.shape[0], :v.shape[1]]
        v = v.float()
        if k in TOP:
            w.add_tensor(TOP[k], v.numpy())
            continue
        parts = k.split(".")
        layer, rest = parts[2], ".".join(parts[3:])
        if rest == "enorm.weight":
            w.add_tensor(f"blk.{layer}.nextn.enorm.weight", v.numpy())
            continue
        if rest == "hnorm.weight":
            w.add_tensor(f"blk.{layer}.nextn.hnorm.weight", v.numpy())
            continue
        if rest == "eh_proj.weight":
            w.add_tensor(f"blk.{layer}.nextn.eh_proj.weight", v.numpy())
            continue
        if rest == "shared_head.norm.weight":
            w.add_tensor(f"blk.{layer}.nextn.shared_head_norm.weight", v.numpy())
            continue
        if rest == "embed_tokens.weight":
            w.add_tensor(f"blk.{layer}.nextn.embed_tokens.weight", v.numpy())
            continue
        if rest == "shared_head.head.weight":
            w.add_tensor(f"blk.{layer}.nextn.shared_head_head.weight", v.numpy())
            continue
        if ".experts." in rest:
            e = int(rest.split(".experts.")[1].split(".")[0])
            stacks.setdefault((layer, EXPERT[rest.split(".")[-2]]), {})[e] = v.numpy()
            continue
        if rest == "self_attn.kv_b_proj.weight":
            # llama.cpp splits the latent expansion per head: k_b [H, latent, nope]
            # (transposed) and v_b [H, v, latent].
            kv_b = v.view(H, nope + vd, R)
            k_b, v_b = torch.split(kv_b, [nope, vd], dim=1)
            w.add_tensor(f"blk.{layer}.attn_k_b.weight", k_b.transpose(1, 2).contiguous().numpy())
            w.add_tensor(f"blk.{layer}.attn_v_b.weight", v_b.contiguous().numpy())
            continue
        w.add_tensor(f"blk.{layer}.{DS_ATTN[rest]}", v.numpy())
    for (layer, name), per in sorted(stacks.items()):
        w.add_tensor(f"blk.{layer}.{name}.weight", np.stack([per[e] for e in range(cfg.n_routed_experts)]))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


for kind in [k for k in ("deepseek_v2", "deepseek_v3") if not ONLY or k in ONLY]:
    torch.manual_seed({"deepseek_v2": 24, "deepseek_v3": 25}[kind])
    cfg, cls = build_deepseek(kind)
    model = cls(cfg).eval()
    if kind == "deepseek_v2":
        # transformers' group_limited_greedy reads self.num_experts, which its
        # DeepseekV2Moe never sets; supply it so the reference runs its own routing.
        for layer in model.model.layers:
            if hasattr(layer.mlp, "route_tokens_to_experts"):
                layer.mlp.num_experts = cfg.n_routed_experts
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0.0, 0.2)
        for name, b in model.named_buffers():
            if name.endswith("e_score_correction_bias"):
                b.normal_(0.0, 0.1)
    out = os.path.join(HERE, kind)
    os.makedirs(out, exist_ok=True)
    model.save_pretrained(out, safe_serialization=True)
    with torch.no_grad():
        logits = model(torch.tensor([IDS])).logits[0].float().numpy()
    logits.astype("<f4").tofile(os.path.join(out, "ref_logits.f32"))
    json.dump({"ids": IDS, "vocab": cfg.vocab_size}, open(os.path.join(out, "ref.json"), "w"))
    write_deepseek_gguf(os.path.join(out, "model.gguf"), kind, cfg, os.path.join(out, "model.safetensors"))
    if kind == "deepseek_v3":
        # Make an HF-layout NextN fixture from a small valid decoder block. The
        # auxiliary norms/projection are distinct; the input/output tensors are
        # explicit tied copies as found in DeepSeek-V3 MTP checkpoints.
        mtp_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        source_prefix = f"model.layers.{cfg.num_hidden_layers - 1}."
        target_prefix = f"model.layers.{cfg.num_hidden_layers}."
        for key, value in list(mtp_state.items()):
            if key.startswith(source_prefix):
                mtp_state[target_prefix + key[len(source_prefix):]] = value.clone()
        mtp_state[target_prefix + "enorm.weight"] = torch.full((cfg.hidden_size,), 1.25)
        mtp_state[target_prefix + "hnorm.weight"] = torch.full((cfg.hidden_size,), 0.75)
        mtp_state[target_prefix + "eh_proj.weight"] = torch.ones((cfg.hidden_size, 2 * cfg.hidden_size),
                                                                  dtype=torch.float8_e4m3fn)
        mtp_state[target_prefix + "eh_proj.weight_scale_inv"] = torch.full((1, 1), 0.25)
        mtp_state[target_prefix + "embed_tokens.weight"] = mtp_state["model.embed_tokens.weight"].clone()
        mtp_state[target_prefix + "shared_head.head.weight"] = mtp_state["lm_head.weight"].clone()
        mtp_state[target_prefix + "shared_head.norm.weight"] = torch.full((cfg.hidden_size,), 1.5)
        mtp_dir = os.path.join(HERE, "deepseek_v3_mtp")
        os.makedirs(mtp_dir, exist_ok=True)
        save_file(mtp_state, os.path.join(mtp_dir, "model.safetensors"))
        mtp_config = json.load(open(os.path.join(out, "config.json")))
        mtp_config["num_nextn_predict_layers"] = 1
        json.dump(mtp_config, open(os.path.join(mtp_dir, "config.json"), "w"))
        json.dump({"ids": IDS, "vocab": cfg.vocab_size}, open(os.path.join(mtp_dir, "ref.json"), "w"))
        with open(os.path.join(out, "ref_logits.f32"), "rb") as source, \
                open(os.path.join(mtp_dir, "ref_logits.f32"), "wb") as target:
            target.write(source.read())
        write_deepseek_gguf(os.path.join(mtp_dir, "model.gguf"), kind, cfg,
                            os.path.join(mtp_dir, "model.safetensors"), mtp_layers=1)
        print("deepseek_v3_mtp written:", sorted(os.listdir(mtp_dir)))
    print(kind, "written:", sorted(os.listdir(out)))


# ── Llama 4: interleaved dense / MoE layers, input-gated sigmoid experts, NoPE ──
# layers with attention temperature, chunked attention, L2 QK-norm, llama3 RoPE.
from transformers import Llama4TextConfig, Llama4ForCausalLM  # noqa: E402

L4 = dict(vocab_size=256, hidden_size=64, intermediate_size=32, intermediate_size_mlp=96, num_hidden_layers=4,
          num_attention_heads=4, num_key_value_heads=2, head_dim=16, num_local_experts=4, num_experts_per_tok=2,
          interleave_moe_layer_step=2, no_rope_layer_interval=4, attn_temperature_tuning=True, attn_scale=0.1,
          use_qk_norm=True, rms_norm_eps=1e-5, max_position_embeddings=128, tie_word_embeddings=False,
          rope_parameters={"rope_type": "llama3", "rope_theta": 500000.0, "factor": 8.0, "low_freq_factor": 1.0,
                           "high_freq_factor": 4.0, "original_max_position_embeddings": 32},
          pad_token_id=0, bos_token_id=1, eos_token_id=2)
L4_ATTN = {"input_layernorm.weight": "attn_norm.weight", "post_attention_layernorm.weight": "ffn_norm.weight",
           "self_attn.q_proj.weight": "attn_q.weight", "self_attn.k_proj.weight": "attn_k.weight",
           "self_attn.v_proj.weight": "attn_v.weight", "self_attn.o_proj.weight": "attn_output.weight",
           "feed_forward.gate_proj.weight": "ffn_gate.weight", "feed_forward.up_proj.weight": "ffn_up.weight",
           "feed_forward.down_proj.weight": "ffn_down.weight", "feed_forward.router.weight": "ffn_gate_inp.weight",
           "feed_forward.shared_expert.gate_proj.weight": "ffn_gate_shexp.weight",
           "feed_forward.shared_expert.up_proj.weight": "ffn_up_shexp.weight",
           "feed_forward.shared_expert.down_proj.weight": "ffn_down_shexp.weight"}


def llama3_rope_factors(cfg):
    """llama.cpp's rope_freqs tensor for llama3 RoPE scaling (frequency divisors)."""
    import math
    rp = cfg.rope_parameters
    hd = cfg.head_dim
    freqs = 1.0 / (rp["rope_theta"] ** (np.arange(0, hd, 2, dtype=np.float32) / hd))
    factor, lo, hi, old = rp["factor"], rp["low_freq_factor"], rp["high_freq_factor"], \
        rp["original_max_position_embeddings"]
    low_wl, high_wl = old / lo, old / hi
    out = []
    for f in freqs:
        wl = 2 * math.pi / f
        if wl < high_wl:
            out.append(1.0)
        elif wl > low_wl:
            out.append(factor)
        else:
            smooth = (old / wl - lo) / (hi - lo)
            out.append(1.0 / ((1 - smooth) / factor + smooth))
    return np.array(out, dtype=np.float32)


def write_llama4_gguf(path, cfg, st_path):
    w = gguf.GGUFWriter(path, "llama4")
    w.add_context_length(cfg.max_position_embeddings)
    w.add_embedding_length(cfg.hidden_size)
    w.add_feed_forward_length(cfg.intermediate_size_mlp)
    w.add_block_count(cfg.num_hidden_layers)
    w.add_head_count(cfg.num_attention_heads)
    w.add_head_count_kv(cfg.num_key_value_heads)
    w.add_key_length(cfg.head_dim)
    w.add_value_length(cfg.head_dim)
    w.add_layer_norm_rms_eps(cfg.rms_norm_eps)
    w.add_rope_dimension_count(cfg.head_dim)
    w.add_rope_freq_base(cfg.rope_parameters["rope_theta"])
    w.add_expert_count(cfg.num_local_experts)
    w.add_expert_used_count(cfg.num_experts_per_tok)
    w.add_expert_feed_forward_length(cfg.intermediate_size)
    w.add_interleave_moe_layer_step(cfg.interleave_moe_layer_step)
    w.add_tokenizer_model("llama")
    w.add_token_list([f"<t{i}>".encode() for i in range(cfg.vocab_size)])
    w.add_tensor("rope_freqs.weight", llama3_rope_factors(cfg))
    F = cfg.intermediate_size
    with safe_open(st_path, "pt") as f:
        state = {k: f.get_tensor(k) for k in f.keys()}
    for k, v in sorted(state.items()):
        v = v.float()
        if k in TOP:
            w.add_tensor(TOP[k], v.numpy())
            continue
        parts = k.split(".")
        layer, rest = parts[2], ".".join(parts[3:])
        # Hugging Face stores experts (in, out); llama.cpp stacks [E, out, in] (q/k
        # stay as they are: Llama 4 already uses adjacent-pair RoPE).
        if rest == "feed_forward.experts.gate_up_proj":
            w.add_tensor(f"blk.{layer}.ffn_gate_exps.weight", v[:, :, :F].transpose(1, 2).contiguous().numpy())
            w.add_tensor(f"blk.{layer}.ffn_up_exps.weight", v[:, :, F:].transpose(1, 2).contiguous().numpy())
            continue
        if rest == "feed_forward.experts.down_proj":
            w.add_tensor(f"blk.{layer}.ffn_down_exps.weight", v.transpose(1, 2).contiguous().numpy())
            continue
        w.add_tensor(f"blk.{layer}.{L4_ATTN[rest]}", v.numpy())
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


if not ONLY or "llama4" in ONLY:
    torch.manual_seed(26)
    # Small chunks and temperature floor so 16 tokens exercise both.
    cfg = Llama4TextConfig(attention_chunk_size=4, floor_scale=4, **L4)
    model = Llama4ForCausalLM(cfg).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0.0, 0.2)
    out = os.path.join(HERE, "llama4")
    os.makedirs(out, exist_ok=True)
    model.save_pretrained(out, safe_serialization=True)
    with torch.no_grad():
        logits = model(torch.tensor([IDS])).logits[0].float().numpy()
    logits.astype("<f4").tofile(os.path.join(out, "ref_logits.f32"))
    # llama.cpp fixes the chunk and temperature floor of a Llama 4 GGUF at 8192:
    # the same weights under those settings are the GGUF-configured reference.
    ref_cpp = Llama4ForCausalLM(Llama4TextConfig(attention_chunk_size=8192, floor_scale=8192, **L4)).eval()
    ref_cpp.load_state_dict(model.state_dict())
    with torch.no_grad():
        logits = ref_cpp(torch.tensor([IDS])).logits[0].float().numpy()
    logits.astype("<f4").tofile(os.path.join(out, "ref_logits_gguf.f32"))
    json.dump({"ids": IDS, "vocab": cfg.vocab_size}, open(os.path.join(out, "ref.json"), "w"))
    write_llama4_gguf(os.path.join(out, "model.gguf"), cfg, os.path.join(out, "model.safetensors"))
    print("llama4 written:", sorted(os.listdir(out)))


# ── Gemma 4 (dense): sliding/global layers with their own head size and KV heads, ──
# keys reused as values on global layers, unweighted value norm, proportional
# partial RoPE, KV sharing across the last layers, double-wide shared MLPs, and
# per-layer output scalars.
from transformers import Gemma4TextConfig, Gemma4ForCausalLM  # noqa: E402

G4_NAMES = {"input_layernorm.weight": "attn_norm.weight", "post_attention_layernorm.weight": "post_attention_norm.weight",
            "pre_feedforward_layernorm.weight": "ffn_norm.weight",
            "post_feedforward_layernorm.weight": "post_ffw_norm.weight",
            "self_attn.q_proj.weight": "attn_q.weight", "self_attn.k_proj.weight": "attn_k.weight",
            "self_attn.v_proj.weight": "attn_v.weight", "self_attn.o_proj.weight": "attn_output.weight",
            "self_attn.q_norm.weight": "attn_q_norm.weight", "self_attn.k_norm.weight": "attn_k_norm.weight",
            "mlp.gate_proj.weight": "ffn_gate.weight", "mlp.up_proj.weight": "ffn_up.weight",
            "mlp.down_proj.weight": "ffn_down.weight", "layer_scalar": "layer_output_scale.weight",
            "per_layer_input_gate.weight": "inp_gate.weight", "per_layer_projection.weight": "proj.weight",
            "post_per_layer_input_norm.weight": "post_norm.weight",
            "router.proj.weight": "ffn_gate_inp.weight", "router.scale": "ffn_gate_inp.scale",
            "router.per_expert_scale": "ffn_down_exps.scale", "experts.gate_up_proj": "ffn_gate_up_exps.weight",
            "experts.down_proj": "ffn_down_exps.weight", "pre_feedforward_layernorm_2.weight": "pre_ffw_norm_2.weight",
            "post_feedforward_layernorm_1.weight": "post_ffw_norm_1.weight",
            "post_feedforward_layernorm_2.weight": "post_ffw_norm_2.weight"}
G4_TOP = {"model.embed_tokens.weight": "token_embd.weight", "model.norm.weight": "output_norm.weight",
          "model.embed_tokens_per_layer.weight": "per_layer_token_embd.weight",
          "model.per_layer_model_projection.weight": "per_layer_model_proj.weight",
          "model.per_layer_projection_norm.weight": "per_layer_proj_norm.weight"}


def write_gemma4_gguf(path, cfg, st_path):
    """As llama.cpp's Gemma4Model converter writes it: per-layer arrays for the
    sliding pattern, KV heads and FFN widths; global head size as key_length and
    the sliding one as key_length_swa; rope_freqs marking the proportional RoPE's
    rotated (1) and unrotated (1e30) pairs; plain norm gains; q/k unpermuted."""
    L = cfg.num_hidden_layers
    swa = [t == "sliding_attention" for t in cfg.layer_types]
    first_shared = L - cfg.num_kv_shared_layers
    w = gguf.GGUFWriter(path, "gemma4")
    w.add_context_length(cfg.max_position_embeddings)
    w.add_embedding_length(cfg.hidden_size)
    w.add_block_count(L)
    w.add_head_count(cfg.num_attention_heads)
    w.add_layer_norm_rms_eps(cfg.rms_norm_eps)
    w.add_rope_freq_base(cfg.rope_parameters["full_attention"]["rope_theta"])
    w.add_rope_freq_base_swa(cfg.rope_parameters["sliding_attention"]["rope_theta"])
    w.add_final_logit_softcapping(cfg.final_logit_softcapping)
    w.add_sliding_window(cfg.sliding_window)
    w.add_shared_kv_layers(cfg.num_kv_shared_layers)
    if cfg.enable_moe_block:
        w.add_expert_count(cfg.num_experts)
        w.add_expert_used_count(cfg.top_k_experts)
        w.add_expert_feed_forward_length(cfg.moe_intermediate_size)
    w.add_embedding_length_per_layer_input(cfg.hidden_size_per_layer_input or 0)
    w.add_sliding_window_pattern(swa)
    w.add_key_length(cfg.global_head_dim)
    w.add_value_length(cfg.global_head_dim)
    w.add_key_length_swa(cfg.head_dim)
    w.add_value_length_swa(cfg.head_dim)
    n_ff = cfg.intermediate_size
    if cfg.use_double_wide_mlp:
        w.add_feed_forward_length([n_ff if i < first_shared else 2 * n_ff for i in range(L)])
    else:
        w.add_feed_forward_length(n_ff)
    if cfg.num_global_key_value_heads is not None:
        w.add_head_count_kv([cfg.num_key_value_heads if s else cfg.num_global_key_value_heads for s in swa])
    else:
        w.add_head_count_kv(cfg.num_key_value_heads)
    w.add_rope_dimension_count(cfg.global_head_dim)
    w.add_rope_dimension_count_swa(cfg.head_dim)
    w.add_tokenizer_model("llama")
    w.add_token_list([f"<t{i}>".encode() for i in range(cfg.vocab_size)])
    n_rot = int(cfg.global_head_dim * cfg.rope_parameters["full_attention"]["partial_rotary_factor"] / 2)
    w.add_tensor("rope_freqs.weight",
                 np.array([1.0] * n_rot + [1e30] * (cfg.global_head_dim // 2 - n_rot), dtype=np.float32))
    with safe_open(st_path, "pt") as f:
        state = {k: f.get_tensor(k) for k in f.keys()}
    for k, v in sorted(state.items()):
        v = v.float()
        if k in G4_TOP:
            w.add_tensor(G4_TOP[k], v.numpy())
        else:
            parts = k.split(".")
            w.add_tensor(f"blk.{parts[2]}.{G4_NAMES['.'.join(parts[3:])]}", v.numpy())
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def build_gemma4(kind):
    if kind == "gemma4":
        # 6 layers (sliding, sliding, global) ×2; global layers 32-wide with one KV
        # head and keys reused as values; the last two layers share K/V.
        return Gemma4TextConfig(vocab_size=256, hidden_size=64, intermediate_size=48, num_hidden_layers=6,
                                num_attention_heads=4, num_key_value_heads=2, head_dim=16, global_head_dim=32,
                                num_global_key_value_heads=1, attention_k_eq_v=True, sliding_window=4,
                                layer_types=["sliding_attention", "sliding_attention", "full_attention"] * 2,
                                num_kv_shared_layers=2, use_double_wide_mlp=True, hidden_size_per_layer_input=0,
                                final_logit_softcapping=30.0, max_position_embeddings=128,
                                pad_token_id=0, bos_token_id=1, eos_token_id=2)
    if kind == "gemma4_moe":
        # 26B-A4B-style MoE block on every layer (4 experts, top-2) beside the dense
        # MLP; global layers with one KV head and K = V; no KV sharing.
        return Gemma4TextConfig(vocab_size=256, hidden_size=64, intermediate_size=48, num_hidden_layers=4,
                                num_attention_heads=4, num_key_value_heads=2, head_dim=16, global_head_dim=32,
                                num_global_key_value_heads=1, attention_k_eq_v=True, sliding_window=4,
                                layer_types=["sliding_attention", "full_attention"] * 2, num_kv_shared_layers=0,
                                enable_moe_block=True, num_experts=4, top_k_experts=2, moe_intermediate_size=16,
                                hidden_size_per_layer_input=0, final_logit_softcapping=30.0,
                                max_position_embeddings=128, pad_token_id=0, bos_token_id=1, eos_token_id=2)
    # gemma4_ple: E2B-style per-layer embeddings (8 per layer), global layers with
    # their own V projection, no double-wide MLP.
    return Gemma4TextConfig(vocab_size=256, hidden_size=64, intermediate_size=48, num_hidden_layers=4,
                            num_attention_heads=4, num_key_value_heads=2, head_dim=16, global_head_dim=32,
                            attention_k_eq_v=False, sliding_window=4,
                            layer_types=["sliding_attention", "full_attention"] * 2,
                            num_kv_shared_layers=2, use_double_wide_mlp=False, hidden_size_per_layer_input=8,
                            vocab_size_per_layer_input=256, final_logit_softcapping=30.0,
                            max_position_embeddings=128, pad_token_id=0, bos_token_id=1, eos_token_id=2)


for kind in [k for k in ("gemma4", "gemma4_ple", "gemma4_moe") if not ONLY or k in ONLY]:
    torch.manual_seed({"gemma4": 27, "gemma4_ple": 28, "gemma4_moe": 29}[kind])
    cfg = build_gemma4(kind)
    model = Gemma4ForCausalLM(cfg).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0.0, 0.2)
        for name, b in model.named_buffers():
            if name.endswith("layer_scalar"):
                b.uniform_(0.5, 1.5)
        for name, p in model.named_parameters():
            if name.endswith("router.proj.weight"):      # well-separated expert choices
                p.normal_(0.0, 1.5)
            elif name.endswith(("router.scale", "router.per_expert_scale")):
                p.uniform_(0.5, 1.5)
    out = os.path.join(HERE, kind)
    os.makedirs(out, exist_ok=True)
    model.save_pretrained(out, safe_serialization=True)
    with torch.no_grad():
        logits = model(torch.tensor([IDS])).logits[0].float().numpy()
    logits.astype("<f4").tofile(os.path.join(out, "ref_logits.f32"))
    json.dump({"ids": IDS, "vocab": cfg.vocab_size}, open(os.path.join(out, "ref.json"), "w"))
    write_gemma4_gguf(os.path.join(out, "model.gguf"), cfg, os.path.join(out, "model.safetensors"))
    print(kind, "written:", sorted(os.listdir(out)))
