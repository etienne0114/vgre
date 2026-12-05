#!/usr/bin/env python3
"""Regenerate the tiny Falcon-H1 fixtures used by tests/xla/test_falcon_h1_loader.cpp.

    .venv/bin/python tests/data/falcon_h1_tiny/make_fixture.py [kind ...]   (needs torch, transformers, gguf)

Small random FalconH1ForCausalLM models built with Hugging Face transformers (the
reference). Every Falcon-H1 layer runs attention and a Mamba-2 mixer side by side on
the same normalized input and adds both to the residual. All µP multipliers are set to
non-trivial values (embedding, lm_head, attention in/out, key, SSM in/out, the five
z/x/B/C/dt multipliers, MLP gate/down):

* falcon_h1 — no gated RMS norm in the mixer (mamba_rms_norm = false, as in the
  released checkpoints), untied output head. Saved as safetensors and as a GGUF laid
  out the way llama.cpp's converter writes arch `falcon-h1` (every multiplier folded
  into the weights, A as -exp(A_log), squeezed conv).
* falcon_h1_norm — gated RMS norm applied before the gate (mamba_norm_before_gate),
  two SSM groups, mamba_d_ssm != mamba_expand·hidden_size, attention head size decoupled
  from hidden_size / heads, tied embeddings. Safetensors only (llama.cpp's graph gates
  before the norm and folds lm_head_multiplier into an untied head).

The weights are randomized beyond the default initialization (norm gains, dt bias,
A, D) so every parameter matters.
"""
import os
import sys

import numpy as np
import torch
import gguf
from safetensors import safe_open
from transformers import FalconH1Config, FalconH1ForCausalLM

HERE = os.path.dirname(os.path.abspath(__file__))
IDS = [1, 45, 99, 17, 200, 3, 128, 64, 7, 250, 11, 90, 33, 160, 5, 42]
MUP = dict(embedding_multiplier=2.0, lm_head_multiplier=0.25, attention_in_multiplier=0.7,
           attention_out_multiplier=1.3, key_multiplier=0.6, ssm_in_multiplier=1.4, ssm_out_multiplier=0.8,
           ssm_multipliers=[0.9, 1.2, 0.7, 1.5, 0.5], mlp_multipliers=[1.1, 0.6])


def build(kind):
    common = dict(vocab_size=256, hidden_size=32, num_attention_heads=4, num_key_value_heads=2, rms_norm_eps=1e-6,
                  max_position_embeddings=128, num_hidden_layers=3, intermediate_size=48, mamba_d_state=8,
                  mamba_d_conv=4, mamba_conv_bias=True, mamba_proj_bias=False, projectors_bias=False,
                  rope_parameters={"rope_type": "default", "rope_theta": 10000.0}, **MUP)
    if kind == "falcon_h1":
        return FalconH1Config(**common, mamba_d_ssm=64, mamba_n_heads=4, mamba_d_head=16, mamba_n_groups=1,
                              mamba_rms_norm=False, tie_word_embeddings=False)
    return FalconH1Config(**common, head_dim=16, mamba_d_ssm=48, mamba_n_heads=4, mamba_d_head=12, mamba_n_groups=2,
                          mamba_rms_norm=True, mamba_norm_before_gate=True, tie_word_embeddings=True)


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


def write_gguf(path, cfg, st_path):
    """Mirror llama.cpp's FalconH1Model converter: fold every multiplier into the weights."""
    w = gguf.GGUFWriter(path, "falcon-h1")
    L, D, In = cfg.num_hidden_layers, cfg.hidden_size, cfg.mamba_d_ssm
    GN = cfg.mamba_n_groups * cfg.mamba_d_state
    w.add_context_length(cfg.max_position_embeddings)
    w.add_embedding_length(D)
    w.add_block_count(L)
    w.add_feed_forward_length(cfg.intermediate_size)
    w.add_head_count(cfg.num_attention_heads)
    w.add_head_count_kv(cfg.num_key_value_heads)
    hd = getattr(cfg, "head_dim", None) or D // cfg.num_attention_heads
    w.add_key_length(hd)
    w.add_value_length(hd)
    w.add_layer_norm_rms_eps(cfg.rms_norm_eps)
    w.add_rope_freq_base(10000.0)
    w.add_ssm_conv_kernel(cfg.mamba_d_conv)
    w.add_ssm_inner_size(In)
    w.add_ssm_state_size(cfg.mamba_d_state)
    w.add_ssm_time_step_rank(cfg.mamba_n_heads)
    w.add_ssm_group_count(cfg.mamba_n_groups)
    w.add_tokenizer_model("gpt2")
    w.add_token_list([f"<t{i}>".encode() for i in range(cfg.vocab_size)])
    with safe_open(st_path, "pt") as f:
        state = {k: f.get_tensor(k).float() for k in f.keys()}
    top = {"model.embed_tokens.weight": "token_embd.weight", "model.final_layernorm.weight": "output_norm.weight",
           "lm_head.weight": "output.weight"}
    layer = {"input_layernorm.weight": "attn_norm.weight", "pre_ff_layernorm.weight": "ffn_norm",   # FFN_PRE_NORM: no suffix
             "self_attn.q_proj.weight": "attn_q.weight", "self_attn.k_proj.weight": "attn_k.weight",
             "self_attn.v_proj.weight": "attn_v.weight", "self_attn.o_proj.weight": "attn_output.weight",
             "feed_forward.gate_proj.weight": "ffn_gate.weight", "feed_forward.up_proj.weight": "ffn_up.weight",
             "feed_forward.down_proj.weight": "ffn_down.weight",
             "mamba.in_proj.weight": "ssm_in.weight", "mamba.conv1d.weight": "ssm_conv1d.weight",
             "mamba.conv1d.bias": "ssm_conv1d.bias", "mamba.dt_bias": "ssm_dt.bias", "mamba.A_log": "ssm_a",
             "mamba.D": "ssm_d", "mamba.norm.weight": "ssm_norm.weight", "mamba.out_proj.weight": "ssm_out.weight"}
    for k, v in sorted(state.items()):
        if k == "model.embed_tokens.weight":
            v = v * cfg.embedding_multiplier
        elif k == "lm_head.weight":
            v = v * cfg.lm_head_multiplier
        if k in top:
            w.add_tensor(top[k], v.numpy())
            continue
        parts = k.split(".")
        bid, suffix = int(parts[2]), ".".join(parts[3:])
        if suffix == "feed_forward.gate_proj.weight":
            v = v * cfg.mlp_multipliers[0]
        elif suffix == "feed_forward.down_proj.weight":
            v = v * cfg.mlp_multipliers[1]
        elif suffix == "self_attn.k_proj.weight":
            v = v * cfg.key_multiplier * cfg.attention_in_multiplier
        elif suffix in ("self_attn.q_proj.weight", "self_attn.v_proj.weight"):
            v = v * cfg.attention_in_multiplier
        elif suffix == "self_attn.o_proj.weight":
            v = v * cfg.attention_out_multiplier
        elif suffix == "mamba.out_proj.weight":
            v = v * cfg.ssm_out_multiplier
        elif suffix == "mamba.in_proj.weight":
            v = v * cfg.ssm_in_multiplier
            m = cfg.ssm_multipliers
            v[:In] *= m[0]
            v[In:2 * In] *= m[1]
            v[2 * In:2 * In + GN] *= m[2]
            v[2 * In + GN:2 * In + 2 * GN] *= m[3]
            v[2 * In + 2 * GN:] *= m[4]
        elif suffix == "mamba.A_log":
            v = -torch.exp(v).reshape(-1, 1)
        elif suffix == "mamba.D":
            v = v.reshape(-1, 1)
        elif suffix == "mamba.conv1d.weight":
            v = v.squeeze(1)
        elif suffix == "mamba.norm.weight":
            v = v.reshape(cfg.mamba_n_groups, -1)
        w.add_tensor(f"blk.{bid}.{layer[suffix]}", v.contiguous().numpy())
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def make(kind):
    torch.manual_seed(0)
    cfg = build(kind)
    model = FalconH1ForCausalLM(cfg).eval()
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
    if kind == "falcon_h1":
        write_gguf(os.path.join(out, "model.gguf"), cfg, os.path.join(out, "model.safetensors"))
    print(kind, "ok", logits.shape, "argmax", logits.argmax(-1)[:6])


if __name__ == "__main__":
    for k in sys.argv[1:] or ["falcon_h1", "falcon_h1_norm"]:
        make(k)
