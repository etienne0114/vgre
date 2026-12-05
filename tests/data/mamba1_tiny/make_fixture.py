#!/usr/bin/env python3
"""Regenerate the tiny Mamba-1 family fixtures used by tests/xla/test_mamba1_loader.cpp.

    .venv/bin/python tests/data/mamba1_tiny/make_fixture.py [kind ...]   (needs torch, transformers, gguf)

Small random models built with Hugging Face transformers (the reference), saved as
safetensors and as a GGUF laid out the way llama.cpp's converter writes it, with
reference logits for a fixed token sequence:

* jamba — Jamba: Mamba-1 layers (dt/B/C norm gains) and RoPE-free GQA attention
  layers (attn_layer_period 2, offset 1), softmax MoE FFNs (top-2 of 4, gates not
  renormalized) on layers 0 and 2 and dense SwiGLU FFNs on 1 and 3. GGUF arch
  `jamba` (per-layer head_count_kv, stacked experts, A as -exp(A_log), squeezed conv).
* mamba — Mamba (MambaForCausalLM): three Mamba-1 layers, tied embeddings. GGUF
  arch `mamba`.
* falcon_mamba — FalconMamba: Mamba-1 layers with unweighted RMS norms on dt, B and
  C, untied output head. GGUF arch `mamba` with ssm.dt_b_c_rms.

The weights are randomized beyond the default initialization (norm gains, dt bias,
A, D) so every parameter matters.
"""
import os
import sys

import numpy as np
import torch
import gguf
from safetensors import safe_open
from transformers import (JambaConfig, JambaForCausalLM, MambaConfig, MambaForCausalLM, FalconMambaConfig,
                          FalconMambaForCausalLM)

HERE = os.path.dirname(os.path.abspath(__file__))
IDS = [1, 45, 99, 17, 200, 3, 128, 64, 7, 250, 11, 90, 33, 160, 5, 42]


def build(kind):
    if kind == "jamba":
        cfg = JambaConfig(vocab_size=256, hidden_size=32, intermediate_size=48, num_hidden_layers=4,
                          num_attention_heads=4, num_key_value_heads=2, num_experts=4, num_experts_per_tok=2,
                          expert_layer_period=2, expert_layer_offset=0, attn_layer_period=2, attn_layer_offset=1,
                          mamba_d_state=8, mamba_d_conv=4, mamba_expand=2, mamba_dt_rank=4, rms_norm_eps=1e-6,
                          use_mamba_kernels=False, max_position_embeddings=128, tie_word_embeddings=False)
        return cfg, JambaForCausalLM
    common = dict(vocab_size=256, hidden_size=32, state_size=8, num_hidden_layers=3, conv_kernel=4, expand=2,
                  time_step_rank=4, layer_norm_epsilon=1e-5, use_conv_bias=True, use_bias=False)
    if kind == "mamba":
        return MambaConfig(**common, tie_word_embeddings=True), MambaForCausalLM
    # The same eps for the mixer norms and the layer norms: llama.cpp normalizes
    # dt/B/C with the layer eps, so the GGUF then matches transformers exactly.
    return FalconMambaConfig(**common, mixer_rms_eps=1e-5, tie_word_embeddings=False), FalconMambaForCausalLM


def randomize(model):
    g = torch.Generator().manual_seed(7)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "norm" in name and name.endswith("weight"):
                p.copy_(1.0 + 0.2 * torch.randn(p.shape, generator=g))
            elif name.endswith("dt_proj.bias"):
                p.copy_(torch.rand(p.shape, generator=g) * 2.0 - 1.0)
            elif name.endswith("A_log"):
                p.copy_(torch.rand(p.shape, generator=g) * 1.5 - 0.5)
            elif name.endswith(".D"):
                p.copy_(1.0 + 0.3 * torch.randn(p.shape, generator=g))
            elif name.endswith("conv1d.weight") or name.endswith("conv1d.bias"):
                p.copy_(0.3 * torch.randn(p.shape, generator=g))
            elif p.dim() >= 2:
                p.copy_(0.15 * torch.randn(p.shape, generator=g))


MIXER = {"in_proj.weight": "ssm_in.weight", "conv1d.weight": "ssm_conv1d.weight", "conv1d.bias": "ssm_conv1d.bias",
         "x_proj.weight": "ssm_x.weight", "dt_proj.weight": "ssm_dt.weight", "dt_proj.bias": "ssm_dt.bias",
         "A_log": "ssm_a", "D": "ssm_d", "out_proj.weight": "ssm_out.weight",
         "dt_layernorm.weight": "ssm_dt_norm.weight", "b_layernorm.weight": "ssm_b_norm.weight",
         "c_layernorm.weight": "ssm_c_norm.weight"}


def write_gguf(path, kind, cfg, st_path):
    arch = "jamba" if kind == "jamba" else "mamba"
    w = gguf.GGUFWriter(path, arch)
    L, D = cfg.num_hidden_layers, cfg.hidden_size
    w.add_context_length(cfg.max_position_embeddings if kind == "jamba" else 2 ** 20)
    w.add_embedding_length(D)
    w.add_block_count(L)
    if kind == "jamba":
        w.add_feed_forward_length(cfg.intermediate_size)
        w.add_head_count(cfg.num_attention_heads)
        w.add_head_count_kv([cfg.num_key_value_heads if l % cfg.attn_layer_period == cfg.attn_layer_offset else 0
                             for l in range(L)])
        w.add_ssm_conv_kernel(cfg.mamba_d_conv)
        w.add_ssm_inner_size(cfg.mamba_expand * D)
        w.add_ssm_state_size(cfg.mamba_d_state)
        w.add_ssm_time_step_rank(cfg.mamba_dt_rank)
        w.add_layer_norm_rms_eps(cfg.rms_norm_eps)
        w.add_expert_count(cfg.num_experts)
        w.add_expert_used_count(cfg.num_experts_per_tok)
    else:
        w.add_feed_forward_length(0)
        w.add_head_count(0)
        w.add_ssm_conv_kernel(cfg.conv_kernel)
        w.add_ssm_inner_size(cfg.intermediate_size)
        w.add_ssm_state_size(cfg.state_size)
        w.add_ssm_time_step_rank(cfg.time_step_rank)
        w.add_layer_norm_rms_eps(cfg.layer_norm_epsilon)
        w.add_ssm_dt_b_c_rms(kind == "falcon_mamba")
    w.add_tokenizer_model("gpt2")
    w.add_token_list([f"<t{i}>".encode() for i in range(cfg.vocab_size)])
    with safe_open(st_path, "pt") as f:
        state = {k: f.get_tensor(k).float() for k in f.keys()}
    if kind == "jamba":
        top = {"model.embed_tokens.weight": "token_embd.weight", "model.final_layernorm.weight": "output_norm.weight",
               "lm_head.weight": "output.weight"}
        layer = {"input_layernorm.weight": "attn_norm.weight", "pre_ff_layernorm.weight": "ffn_norm.weight",
                 "self_attn.q_proj.weight": "attn_q.weight", "self_attn.k_proj.weight": "attn_k.weight",
                 "self_attn.v_proj.weight": "attn_v.weight", "self_attn.o_proj.weight": "attn_output.weight",
                 "feed_forward.router.weight": "ffn_gate_inp.weight",
                 "feed_forward.gate_proj.weight": "ffn_gate.weight", "feed_forward.up_proj.weight": "ffn_up.weight",
                 "feed_forward.down_proj.weight": "ffn_down.weight"}
        layer.update({"mamba." + k: v for k, v in MIXER.items()})
        lead = 2
    else:
        top = {"backbone.embeddings.weight": "token_embd.weight", "backbone.norm_f.weight": "output_norm.weight",
               "lm_head.weight": "output.weight"}
        layer = {"norm.weight": "attn_norm.weight"}
        layer.update({"mixer." + k: v for k, v in MIXER.items()})
        lead = 2
    experts = {}
    for k, v in sorted(state.items()):
        if k in top:
            w.add_tensor(top[k], v.numpy())
            continue
        parts = k.split(".")
        bid, suffix = int(parts[lead]), ".".join(parts[lead + 1:])
        if suffix.startswith("feed_forward.experts."):
            experts.setdefault(bid, {})[suffix[len("feed_forward.experts."):]] = v
            continue
        if suffix.endswith("A_log"):
            v = -torch.exp(v)
        if suffix.endswith("conv1d.weight"):
            v = v.squeeze(1)
        w.add_tensor(f"blk.{bid}.{layer[suffix]}", v.numpy())
    for bid, ex in sorted(experts.items()):
        n = cfg.num_experts
        for wid, name in (("gate_proj", "ffn_gate_exps"), ("up_proj", "ffn_up_exps"), ("down_proj", "ffn_down_exps")):
            stacked = torch.stack([ex[f"{e}.{wid}.weight"] for e in range(n)], 0)
            w.add_tensor(f"blk.{bid}.{name}.weight", stacked.contiguous().numpy())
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
    print(kind, "ok", logits.shape, "argmax", logits.argmax(-1)[:6])


if __name__ == "__main__":
    for k in sys.argv[1:] or ["jamba", "mamba", "falcon_mamba"]:
        make(k)
