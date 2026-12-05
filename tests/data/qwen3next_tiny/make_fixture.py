#!/usr/bin/env python3
"""Regenerate the tiny Qwen3-Next / Qwen3.5 fixtures used by tests/xla/test_qwen3next_loader.cpp.

    .venv/bin/python tests/data/qwen3next_tiny/make_fixture.py [kind ...]   (needs torch, transformers, gguf)

Small random models built with Hugging Face transformers (the reference), saved as
safetensors and as a GGUF laid out the way llama.cpp's converter writes it, with
reference logits for a fixed token sequence:

* qwen3_next — Qwen3-Next: Gated DeltaNet layers (2 key heads, 4 value heads) and
  gated attention (QK-norm, partial rotary), every layer a softmax MoE with a gated
  shared expert. GGUF arch `qwen3next` (norm gains stored +1, A as -exp(A_log),
  in_proj_qkvz split into a flat attn_qkv and attn_gate, the grouped ssm_ba).
* qwen3_5 — dense Qwen3.5 text model (2 key heads, 6 value heads). GGUF arch
  `qwen35` with the merged attn_qkv_gate and ssm_beta_alpha tensors and value heads
  in llama.cpp's j-major order.
* qwen3_5_moe — Qwen3.5-MoE text model. GGUF arch `qwen35moe` with separate
  attn_qkv / attn_gate / ssm_beta / ssm_alpha tensors.

The Qwen3-Next directory also contains `model_mtp.gguf`: one appended clone of
its full-attention/MoE block plus the native `nextn.*` auxiliary tensors, for
end-to-end testing of GGUF MTP metadata and weight loading.

The weights are randomized beyond the default initialization (norm gains, dt bias,
A) so every parameter matters.
"""
import os
import sys

import numpy as np
import torch
import gguf
from safetensors import safe_open
from transformers import (Qwen3NextConfig, Qwen3NextForCausalLM, Qwen3_5TextConfig, Qwen3_5ForCausalLM,
                          Qwen3_5MoeTextConfig, Qwen3_5MoeForCausalLM)

HERE = os.path.dirname(os.path.abspath(__file__))
IDS = [1, 45, 99, 17, 200, 3, 128, 64, 7, 250, 11, 90, 33, 160, 5, 42]


def build(kind):
    common = dict(vocab_size=256, hidden_size=32, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                  rms_norm_eps=1e-6, max_position_embeddings=128, tie_word_embeddings=False,
                  linear_conv_kernel_dim=4, linear_key_head_dim=8, linear_value_head_dim=8, linear_num_key_heads=2)
    if kind == "qwen3_next":
        cfg = Qwen3NextConfig(**common, num_hidden_layers=4, intermediate_size=48, linear_num_value_heads=4,
                              layer_types=["linear_attention", "linear_attention", "full_attention", "linear_attention"],
                              num_experts=4, num_experts_per_tok=2, moe_intermediate_size=16,
                              shared_expert_intermediate_size=24, norm_topk_prob=True, decoder_sparse_step=1,
                              rope_parameters={"rope_type": "default", "rope_theta": 10000.0,
                                               "partial_rotary_factor": 0.25})
        return cfg, Qwen3NextForCausalLM
    rope = {"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.25,
            "mrope_section": [1, 1, 0], "mrope_interleaved": True}
    if kind == "qwen3_5":
        cfg = Qwen3_5TextConfig(**common, num_hidden_layers=4, intermediate_size=48, linear_num_value_heads=6,
                                layer_types=["linear_attention", "full_attention", "linear_attention", "linear_attention"],
                                rope_parameters=rope)
        return cfg, Qwen3_5ForCausalLM
    cfg = Qwen3_5MoeTextConfig(**common, num_hidden_layers=3, linear_num_value_heads=4,
                               layer_types=["linear_attention", "linear_attention", "full_attention"],
                               num_experts=4, num_experts_per_tok=2, moe_intermediate_size=16,
                               shared_expert_intermediate_size=24, rope_parameters=rope)
    return cfg, Qwen3_5MoeForCausalLM


def randomize(model):
    g = torch.Generator().manual_seed(7)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("linear_attn.norm.weight"):          # plain gain
                p.copy_(1.0 + 0.2 * torch.randn(p.shape, generator=g))
            elif name.endswith("norm.weight"):                     # stored as g of x̂·(1+g)
                p.copy_(0.2 * torch.randn(p.shape, generator=g))
            elif name.endswith("dt_bias"):
                p.copy_(torch.rand(p.shape, generator=g) * 2.0 - 1.0)
            elif name.endswith("A_log"):
                p.copy_(torch.rand(p.shape, generator=g) * 1.5 - 0.5)
            elif name.endswith("conv1d.weight"):
                p.copy_(0.3 * torch.randn(p.shape, generator=g))
            elif p.dim() >= 2:
                p.copy_(0.15 * torch.randn(p.shape, generator=g))


def reorder_v(t, dim, hk, r, hd):
    """llama.cpp Qwen3.5: value heads (kh, j) → order (j, kh) along `dim`."""
    shape = list(t.shape)
    t = t.reshape(*shape[:dim], hk, r, hd, *shape[dim + 1:])
    t = t.transpose(dim, dim + 1).contiguous()
    return t.reshape(*shape)


def write_gguf(path, kind, cfg, st_path, mtp=False):
    arch = {"qwen3_next": "qwen3next", "qwen3_5": "qwen35", "qwen3_5_moe": "qwen35moe"}[kind]
    L, H, KV, hd = cfg.num_hidden_layers, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
    hk, hv = cfg.linear_num_key_heads, cfg.linear_num_value_heads
    dk, dv, r = cfg.linear_key_head_dim, cfg.linear_value_head_dim, hv // hk
    moe = getattr(cfg, "num_experts", 0) > 0
    w = gguf.GGUFWriter(path, arch)
    w.add_context_length(cfg.max_position_embeddings)
    w.add_embedding_length(cfg.hidden_size)
    mtp_ref = next((i for i in range(L - 1, -1, -1) if cfg.layer_types[i] == "full_attention"), -1)
    if mtp and (kind != "qwen3_next" or mtp_ref < 0):
        raise ValueError("the Qwen MTP fixture requires a Qwen3-Next full-attention reference block")
    w.add_block_count(L + int(mtp))
    if mtp:
        w.add_nextn_predict_layers(1)
    if not moe or kind == "qwen3_next":
        w.add_feed_forward_length(cfg.intermediate_size)
    w.add_head_count(H)
    w.add_head_count_kv(KV)
    w.add_key_length(hd)
    w.add_value_length(hd)
    w.add_layer_norm_rms_eps(cfg.rms_norm_eps)
    w.add_rope_freq_base(cfg.rope_parameters["rope_theta"])
    w.add_rope_dimension_count(int(hd * cfg.rope_parameters["partial_rotary_factor"]))
    if kind != "qwen3_next":
        w.add_rope_dimension_sections(list(cfg.rope_parameters["mrope_section"]) + [0])
    w.add_ssm_conv_kernel(cfg.linear_conv_kernel_dim)
    w.add_ssm_state_size(dk)
    w.add_ssm_group_count(hk)
    w.add_ssm_time_step_rank(hv)
    w.add_ssm_inner_size(dv * hv)
    if kind == "qwen3_5_moe":    # the interval form; the other two list the recurrent layers
        w.add_full_attention_interval(3)
    else:
        w.add_array(f"{arch}.attention.recurrent_layers", [t == "linear_attention" for t in cfg.layer_types])
    if moe:
        w.add_expert_count(cfg.num_experts)
        w.add_expert_used_count(cfg.num_experts_per_tok)
        w.add_expert_feed_forward_length(cfg.moe_intermediate_size)
        w.add_expert_shared_feed_forward_length(cfg.shared_expert_intermediate_size)
    w.add_tokenizer_model("gpt2")
    w.add_token_list([f"<t{i}>".encode() for i in range(cfg.vocab_size)])
    with safe_open(st_path, "pt") as f:
        state = {k: f.get_tensor(k).float() for k in f.keys()}

    def add_layer_tensor(bid, name, tensor):
        w.add_tensor(f"blk.{bid}.{name}", tensor)
        if mtp and bid == mtp_ref:
            w.add_tensor(f"blk.{L}.{name}", tensor)

    top = {"model.embed_tokens.weight": "token_embd.weight", "model.norm.weight": "output_norm.weight",
           "lm_head.weight": "output.weight"}
    layer = {"input_layernorm.weight": "attn_norm.weight", "post_attention_layernorm.weight": "post_attention_norm.weight",
             "self_attn.q_proj.weight": "attn_q.weight", "self_attn.k_proj.weight": "attn_k.weight",
             "self_attn.v_proj.weight": "attn_v.weight", "self_attn.o_proj.weight": "attn_output.weight",
             "self_attn.q_norm.weight": "attn_q_norm.weight", "self_attn.k_norm.weight": "attn_k_norm.weight",
             "linear_attn.conv1d.weight": "ssm_conv1d.weight", "linear_attn.dt_bias": "ssm_dt.bias",
             "linear_attn.A_log": "ssm_a", "linear_attn.norm.weight": "ssm_norm.weight",
             "linear_attn.out_proj.weight": "ssm_out.weight", "linear_attn.in_proj_ba.weight": "ssm_ba.weight",
             "linear_attn.in_proj_z.weight": "attn_gate.weight", "linear_attn.in_proj_b.weight": "ssm_beta.weight",
             "linear_attn.in_proj_a.weight": "ssm_alpha.weight", "linear_attn.in_proj_qkv.weight": "attn_qkv.weight",
             "mlp.gate.weight": "ffn_gate_inp.weight", "mlp.shared_expert_gate.weight": "ffn_gate_inp_shexp.weight",
             "mlp.shared_expert.gate_proj.weight": "ffn_gate_shexp.weight",
             "mlp.shared_expert.up_proj.weight": "ffn_up_shexp.weight",
             "mlp.shared_expert.down_proj.weight": "ffn_down_shexp.weight",
             "mlp.gate_proj.weight": "ffn_gate.weight", "mlp.up_proj.weight": "ffn_up.weight",
             "mlp.down_proj.weight": "ffn_down.weight"}
    tiled = kind != "qwen3_next"
    merged = {}
    experts = {}
    for k, v in sorted(state.items()):
        if k in top:
            if k == "model.norm.weight":
                v = v + 1
            w.add_tensor(top[k], v.numpy())
            continue
        parts = k.split(".")
        bid, suffix = int(parts[2]), ".".join(parts[3:])
        if suffix.startswith("mlp.experts."):
            experts.setdefault(bid, {})[suffix[len("mlp.experts."):]] = v
            continue
        if suffix.endswith("norm.weight") and not suffix.endswith("linear_attn.norm.weight"):
            v = v + 1
        if suffix == "linear_attn.A_log":
            v = -torch.exp(v)
        if suffix == "linear_attn.conv1d.weight":
            v = v.squeeze(1)
        if suffix == "mlp.shared_expert_gate.weight":
            v = v.reshape(-1)
        if tiled and suffix.startswith("linear_attn."):
            if suffix == "linear_attn.in_proj_qkv.weight":
                v = torch.cat([v[:2 * hk * dk], reorder_v(v[2 * hk * dk:], 0, hk, r, dv)], 0)
            elif suffix == "linear_attn.in_proj_z.weight":
                v = reorder_v(v, 0, hk, r, dv)
            elif suffix in ("linear_attn.in_proj_b.weight", "linear_attn.in_proj_a.weight",
                            "linear_attn.A_log", "linear_attn.dt_bias"):
                v = reorder_v(v, 0, hk, r, 1)
            elif suffix == "linear_attn.conv1d.weight":
                v = torch.cat([v[:2 * hk * dk], reorder_v(v[2 * hk * dk:], 0, hk, r, dv)], 0)
            elif suffix == "linear_attn.out_proj.weight":
                v = reorder_v(v, 1, hk, r, dv)
        if suffix == "linear_attn.in_proj_qkvz.weight":      # Qwen3-Next: per key head [q k v z] → flat qkv + z
            blk = v.reshape(hk, 2 * dk + 2 * r * dv, -1)
            q, kk, vv, z = torch.split(blk, [dk, dk, r * dv, r * dv], dim=1)
            qkv = torch.cat([q.reshape(hk * dk, -1), kk.reshape(hk * dk, -1), vv.reshape(hv * dv, -1)], 0)
            add_layer_tensor(bid, "attn_qkv.weight", qkv.numpy())
            add_layer_tensor(bid, "attn_gate.weight", z.reshape(hv * dv, -1).numpy())
            continue
        name = layer[suffix]
        if kind == "qwen3_5" and name in ("attn_qkv.weight", "attn_gate.weight", "ssm_beta.weight", "ssm_alpha.weight"):
            merged.setdefault(bid, {})[name] = v
            continue
        add_layer_tensor(bid, name, v.numpy())
    for bid, m in sorted(merged.items()):
        add_layer_tensor(bid, "attn_qkv_gate.weight", torch.cat([m["attn_qkv.weight"], m["attn_gate.weight"]], 0).numpy())
        add_layer_tensor(bid, "ssm_beta_alpha.weight", torch.cat([m["ssm_beta.weight"], m["ssm_alpha.weight"]], 0).numpy())
    for bid, ex in sorted(experts.items()):
        n, F = cfg.num_experts, cfg.moe_intermediate_size
        if "gate_up_proj" in ex:                             # fused [E, 2F, D]
            gate, up, down = ex["gate_up_proj"][:, :F], ex["gate_up_proj"][:, F:], ex["down_proj"]
        else:
            gate = torch.stack([ex[f"{e}.gate_proj.weight"] for e in range(n)], 0)
            up = torch.stack([ex[f"{e}.up_proj.weight"] for e in range(n)], 0)
            down = torch.stack([ex[f"{e}.down_proj.weight"] for e in range(n)], 0)
        add_layer_tensor(bid, "ffn_gate_exps.weight", gate.contiguous().numpy())
        add_layer_tensor(bid, "ffn_up_exps.weight", up.contiguous().numpy())
        add_layer_tensor(bid, "ffn_down_exps.weight", down.contiguous().numpy())
    if mtp:
        D = cfg.hidden_size
        w.add_tensor(f"blk.{L}.nextn.enorm.weight", np.ones(D, dtype=np.float32))
        w.add_tensor(f"blk.{L}.nextn.hnorm.weight", np.ones(D, dtype=np.float32))
        w.add_tensor(f"blk.{L}.nextn.eh_proj.weight", np.zeros((D, 2 * D), dtype=np.float32))
        w.add_tensor(f"blk.{L}.nextn.shared_head_norm.weight", np.ones(D, dtype=np.float32))
        w.add_tensor(f"blk.{L}.nextn.embed_tokens.weight", state["model.embed_tokens.weight"].numpy())
        w.add_tensor(f"blk.{L}.nextn.shared_head_head.weight", state["lm_head.weight"].numpy())
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def make(kind):
    torch.manual_seed(0)
    cfg, cls = build(kind)
    model = cls(cfg).eval()
    randomize(model)
    out = os.path.join(HERE, kind)
    os.makedirs(out, exist_ok=True)
    model.save_pretrained(out, safe_serialization=True)
    p = os.path.join(out, "generation_config.json")
    if os.path.exists(p):
        os.remove(p)
    with torch.no_grad():
        logits = model(torch.tensor([IDS])).logits[0].float().numpy()
    logits.astype(np.float32).tofile(os.path.join(out, "ref_logits.f32"))
    write_gguf(os.path.join(out, "model.gguf"), kind, cfg, os.path.join(out, "model.safetensors"))
    if kind == "qwen3_next":
        write_gguf(os.path.join(out, "model_mtp.gguf"), kind, cfg, os.path.join(out, "model.safetensors"), mtp=True)
    print(kind, "ok", logits.shape, "argmax", logits.argmax(-1)[:6])


if __name__ == "__main__":
    for k in sys.argv[1:] or ["qwen3_next", "qwen3_5", "qwen3_5_moe"]:
        make(k)
