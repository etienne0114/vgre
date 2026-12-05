#!/usr/bin/env python3
"""Regenerate the tiny Granite-family fixtures used by tests/xla/test_granite_loader.cpp.

    .venv/bin/python tests/data/granite_tiny/make_fixture.py [kind ...]   (needs torch, transformers, gguf)

Small random models built with Hugging Face transformers (the reference), saved as
safetensors (and, except Bamba, as a GGUF laid out the way llama.cpp's converter
writes it) with reference logits for a fixed token sequence. All use non-trivial µP
scalars (embedding / residual / attention multipliers, logits scaling):

* granite — Granite 3.x dense (GraniteForCausalLM), GQA with RoPE. GGUF arch
  `granite` (q/k permuted to llama.cpp's interleaved RoPE order).
* granite_moe — Granite 3.x MoE with a shared MLP (GraniteMoeSharedForCausalLM):
  fused expert tensors, softmax over the top-2 logits. GGUF arch `granitemoe`.
* granite_hybrid — Granite-4 hybrid (GraniteMoeHybridForCausalLM): Mamba-2 and NoPE
  attention layers, MoE with a shared MLP. GGUF arch `granitehybrid`
  (rope.scaling.finetuned = false, A as -exp(A_log), per-layer head_count_kv).
* granite_hybrid_dense — Granite-4 hybrid without experts (the shared MLP is the
  dense FFN) and with RoPE attention. GGUF arch `granitehybrid`.
* bamba — Bamba (BambaForCausalLM): Mamba-2 and RoPE attention layers, dense MLP,
  no µP scalars. Safetensors only.

The weights are randomized beyond the default initialization (norm gains, dt bias,
A, D) so every parameter matters.
"""
import os
import sys

import numpy as np
import torch
import gguf
from safetensors import safe_open
from transformers import (GraniteConfig, GraniteForCausalLM, GraniteMoeSharedConfig, GraniteMoeSharedForCausalLM,
                          GraniteMoeHybridConfig, GraniteMoeHybridForCausalLM, BambaConfig, BambaForCausalLM)

HERE = os.path.dirname(os.path.abspath(__file__))
IDS = [1, 45, 99, 17, 200, 3, 128, 64, 7, 250, 11, 90, 33, 160, 5, 42]
MUP = dict(embedding_multiplier=3.0, residual_multiplier=0.5, attention_multiplier=0.2, logits_scaling=4.0)


def build(kind):
    common = dict(vocab_size=256, hidden_size=32, num_attention_heads=4, num_key_value_heads=2, rms_norm_eps=1e-6,
                  max_position_embeddings=128, tie_word_embeddings=False)
    if kind == "granite":
        return GraniteConfig(**common, **MUP, num_hidden_layers=2, intermediate_size=48,
                             rope_parameters={"rope_type": "default", "rope_theta": 10000.0}), GraniteForCausalLM
    if kind == "granite_moe":
        return GraniteMoeSharedConfig(**common, **MUP, num_hidden_layers=2, intermediate_size=16, num_local_experts=4,
                                      num_experts_per_tok=2, shared_intermediate_size=24,
                                      rope_parameters={"rope_type": "default", "rope_theta": 10000.0}), \
            GraniteMoeSharedForCausalLM
    mamba = dict(mamba_n_heads=4, mamba_d_head=16, mamba_n_groups=1, mamba_d_state=8, mamba_d_conv=4, mamba_expand=2,
                 mamba_conv_bias=True, mamba_proj_bias=False)
    if kind == "granite_hybrid":
        return GraniteMoeHybridConfig(**common, **MUP, **mamba, num_hidden_layers=4, intermediate_size=16,
                                      num_local_experts=4, num_experts_per_tok=2, shared_intermediate_size=24,
                                      layer_types=["mamba", "attention", "mamba", "mamba"],
                                      position_embedding_type="nope"), GraniteMoeHybridForCausalLM
    if kind == "granite_hybrid_dense":
        return GraniteMoeHybridConfig(**common, **MUP, **mamba, num_hidden_layers=3, intermediate_size=16,
                                      num_local_experts=0, shared_intermediate_size=40,
                                      layer_types=["attention", "mamba", "mamba"], position_embedding_type="rope",
                                      rope_parameters={"rope_type": "default", "rope_theta": 10000.0}), \
            GraniteMoeHybridForCausalLM
    # Full rotary: transformers 5 applies RoPE to the whole head for Bamba whatever
    # partial_rotary_factor says, while llama.cpp follows attn_rotary_emb; with the
    # factor at 1 both agree.
    return BambaConfig(**common, **mamba, num_hidden_layers=3, intermediate_size=48, attn_layer_indices=[1],
                       partial_rotary_factor=1.0,
                       rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 1.0}), \
        BambaForCausalLM


def randomize(model):
    g = torch.Generator().manual_seed(7)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "norm" in name and name.endswith("weight"):
                p.copy_(1.0 + 0.2 * torch.randn(p.shape, generator=g))
            elif name.endswith("dt_bias"):
                p.copy_(torch.rand(p.shape, generator=g) * 2.0 - 1.0)
            elif name.endswith("A_log"):
                p.copy_(torch.rand(p.shape, generator=g) * 1.5 - 0.5)
            elif name.endswith(".D"):
                p.copy_(1.0 + 0.3 * torch.randn(p.shape, generator=g))
            elif name.endswith("conv1d.weight") or name.endswith("conv1d.bias"):
                p.copy_(0.3 * torch.randn(p.shape, generator=g))
            elif p.dim() >= 2:
                p.copy_(0.15 * torch.randn(p.shape, generator=g))


def llama_permute(w, n_head):
    """llama.cpp LlamaModel.permute: rotate-half rows → interleaved rows."""
    return w.reshape(n_head, 2, w.shape[0] // n_head // 2, *w.shape[1:]).swapaxes(1, 2).reshape(w.shape)


def write_gguf(path, kind, cfg, st_path):
    arch = {"granite": "granite", "granite_moe": "granitemoe"}.get(kind, "granitehybrid")
    L, H, KV, D = cfg.num_hidden_layers, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.hidden_size
    types = getattr(cfg, "layer_types", None) or ["attention"] * L
    moe = getattr(cfg, "num_local_experts", 0) > 0
    w = gguf.GGUFWriter(path, arch)
    w.add_context_length(cfg.max_position_embeddings)
    w.add_embedding_length(D)
    w.add_block_count(L)
    w.add_feed_forward_length(cfg.intermediate_size if moe or kind == "granite" else cfg.shared_intermediate_size)
    w.add_head_count(H)
    w.add_head_count_kv([KV if t == "attention" else 0 for t in types] if arch == "granitehybrid" else KV)
    w.add_layer_norm_rms_eps(cfg.rms_norm_eps)
    w.add_rope_freq_base(10000.0)
    w.add_attention_scale(cfg.attention_multiplier)
    w.add_embedding_scale(cfg.embedding_multiplier)
    w.add_residual_scale(cfg.residual_multiplier)
    w.add_logit_scale(cfg.logits_scaling)
    if moe:
        w.add_expert_count(cfg.num_local_experts)
        w.add_expert_used_count(cfg.num_experts_per_tok)
        w.add_expert_shared_feed_forward_length(cfg.shared_intermediate_size)
    if arch == "granitehybrid":
        w.add_ssm_conv_kernel(cfg.mamba_d_conv)
        w.add_ssm_state_size(cfg.mamba_d_state)
        w.add_ssm_group_count(cfg.mamba_n_groups)
        w.add_ssm_inner_size(cfg.mamba_expand * D)
        w.add_ssm_time_step_rank(cfg.mamba_n_heads)
        w.add_rope_scaling_finetuned(cfg.position_embedding_type == "rope")
    w.add_tokenizer_model("gpt2")
    w.add_token_list([f"<t{i}>".encode() for i in range(cfg.vocab_size)])
    with safe_open(st_path, "pt") as f:
        state = {k: f.get_tensor(k).float() for k in f.keys()}
    top = {"model.embed_tokens.weight": "token_embd.weight", "model.norm.weight": "output_norm.weight",
           "lm_head.weight": "output.weight"}
    layer = {"input_layernorm.weight": "attn_norm.weight", "post_attention_layernorm.weight": "ffn_norm.weight",
             "self_attn.q_proj.weight": "attn_q.weight", "self_attn.k_proj.weight": "attn_k.weight",
             "self_attn.v_proj.weight": "attn_v.weight", "self_attn.o_proj.weight": "attn_output.weight",
             "mlp.gate_proj.weight": "ffn_gate.weight", "mlp.up_proj.weight": "ffn_up.weight",
             "mlp.down_proj.weight": "ffn_down.weight", "block_sparse_moe.router.layer.weight": "ffn_gate_inp.weight",
             "mamba.in_proj.weight": "ssm_in.weight", "mamba.conv1d.weight": "ssm_conv1d.weight",
             "mamba.conv1d.bias": "ssm_conv1d.bias", "mamba.dt_bias": "ssm_dt.bias", "mamba.A_log": "ssm_a",
             "mamba.D": "ssm_d", "mamba.norm.weight": "ssm_norm.weight", "mamba.out_proj.weight": "ssm_out.weight"}
    for k, v in sorted(state.items()):
        if k in top:
            w.add_tensor(top[k], v.numpy())
            continue
        parts = k.split(".")
        bid, suffix = int(parts[2]), ".".join(parts[3:])
        b = f"blk.{bid}."
        if suffix == "block_sparse_moe.input_linear.weight":           # [E, 2F, D] → gate, up
            F = v.shape[1] // 2
            w.add_tensor(b + "ffn_gate_exps.weight", v[:, :F].contiguous().numpy())
            w.add_tensor(b + "ffn_up_exps.weight", v[:, F:].contiguous().numpy())
            continue
        if suffix == "block_sparse_moe.output_linear.weight":
            w.add_tensor(b + "ffn_down_exps.weight", v.numpy())
            continue
        if suffix == "shared_mlp.input_linear.weight":                 # shared expert, or the dense FFN
            F = v.shape[0] // 2
            sfx = "_shexp" if moe else ""
            w.add_tensor(b + f"ffn_gate{sfx}.weight", v[:F].contiguous().numpy())
            w.add_tensor(b + f"ffn_up{sfx}.weight", v[F:].contiguous().numpy())
            continue
        if suffix == "shared_mlp.output_linear.weight":
            w.add_tensor(b + ("ffn_down_shexp.weight" if moe else "ffn_down.weight"), v.numpy())
            continue
        if suffix == "self_attn.q_proj.weight":
            v = llama_permute(v, H)
        elif suffix == "self_attn.k_proj.weight":
            v = llama_permute(v, KV)
        elif suffix == "mamba.A_log":
            v = -torch.exp(v)
        elif suffix == "mamba.conv1d.weight":
            v = v.squeeze(1)
        elif suffix == "mamba.norm.weight":
            v = v.reshape(cfg.mamba_n_groups, -1)
        w.add_tensor(b + layer[suffix], v.numpy())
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
    os.chmod(os.path.join(out, "model.safetensors"), 0o644)
    with torch.no_grad():
        logits = model(torch.tensor([IDS])).logits[0].float().numpy()
    logits.astype(np.float32).tofile(os.path.join(out, "ref_logits.f32"))
    if kind != "bamba":
        write_gguf(os.path.join(out, "model.gguf"), kind, cfg, os.path.join(out, "model.safetensors"))
    print(kind, "ok", logits.shape, "argmax", logits.argmax(-1)[:6])


if __name__ == "__main__":
    for k in sys.argv[1:] or ["granite", "granite_moe", "granite_hybrid", "granite_hybrid_dense", "bamba"]:
        make(k)
