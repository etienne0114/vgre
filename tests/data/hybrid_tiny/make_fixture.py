#!/usr/bin/env python3
"""Regenerate the tiny hybrid SSM/attention fixtures used by tests/xla/test_hybrid_loader.cpp.

    .venv/bin/python tests/data/hybrid_tiny/make_fixture.py [kind ...]   (needs torch, transformers, gguf)

Small random models built with Hugging Face transformers (the reference), saved
as safetensors and as a GGUF laid out the way llama.cpp's converter writes it,
with reference logits for a fixed token sequence:

* nemotron_h — Nemotron-H: one mixer per layer — Mamba-2 (2 groups), attention
  without RoPE (GQA), a relu² MLP and a relu² MoE layer (sigmoid router with a
  selection bias, renormalized and scaled gates, a shared expert). GGUF arch
  `nemotron_h_moe` (per-layer head_count_kv / feed_forward_length arrays mark the
  layer kinds; A stored as -exp(A_log); the gated norm as [groups, inner/groups]).
* nemotron_h_latent — the same blocks with a latent MoE (Nemotron 3: the routed
  experts run in a 16-wide space between fc1/fc2 latent projections; the router and
  the shared expert read the full width). GGUF arch `nemotron_h_moe` with
  moe_latent_size and ffn_latent_down / ffn_latent_up.
* mamba2 — a pure Mamba-2 language model with tied embeddings. GGUF arch `mamba2`.

The weights are randomized beyond the default initialization (norm gains, conv
bias, dt bias, A, D, router bias) so every parameter matters. Hugging Face's
reference Mamba-2 mixer clamps Δ at time_step_min; the fused kernels (and
llama.cpp) do not, so the reference mixers here run with that clamp at 0.
"""
import os
import sys

import numpy as np
import torch
import gguf
from safetensors import safe_open
from transformers import Mamba2Config, Mamba2ForCausalLM, NemotronHConfig, NemotronHForCausalLM

HERE = os.path.dirname(os.path.abspath(__file__))
IDS = [1, 45, 99, 17, 200, 3, 128, 64, 7, 250, 11, 90, 33, 160, 5, 42]


def build(kind):
    if kind in ("nemotron_h", "nemotron_h_latent"):
        latent = dict(moe_latent_size=16) if kind == "nemotron_h_latent" else {}
        cfg = NemotronHConfig(**latent,
            vocab_size=256, hidden_size=32, layers_block_type=["mamba", "attention", "mlp", "mamba", "moe", "attention"],
            num_attention_heads=4, num_key_value_heads=2, head_dim=8, intermediate_size=48, mlp_hidden_act="relu2",
            ssm_state_size=8, mamba_num_heads=4, mamba_head_dim=8, n_groups=2, conv_kernel=4,
            n_routed_experts=4, num_experts_per_tok=2, moe_intermediate_size=16, moe_shared_expert_intermediate_size=24,
            routed_scaling_factor=1.5, norm_topk_prob=True, n_group=1, topk_group=1, layer_norm_epsilon=1e-5,
            max_position_embeddings=128, tie_word_embeddings=False)
        return cfg, NemotronHForCausalLM
    cfg = Mamba2Config(vocab_size=256, hidden_size=32, state_size=8, num_heads=8, head_dim=8, expand=2, n_groups=1,
                       conv_kernel=4, num_hidden_layers=3, layer_norm_epsilon=1e-5, tie_word_embeddings=True)
    return cfg, Mamba2ForCausalLM


def randomize(model):
    g = torch.Generator().manual_seed(7)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("norm.weight") or name.endswith("norm_f.weight"):
                p.copy_(1.0 + 0.2 * torch.randn(p.shape, generator=g))
            elif name.endswith("conv1d.bias"):
                p.copy_(0.1 * torch.randn(p.shape, generator=g))
            elif name.endswith("dt_bias"):
                p.copy_(torch.rand(p.shape, generator=g) * 2.0 - 1.5)
            elif name.endswith("A_log"):
                p.copy_(torch.rand(p.shape, generator=g) * 1.5 - 0.5)
            elif name.endswith(".D"):
                p.copy_(0.5 + torch.rand(p.shape, generator=g))
            elif p.dim() >= 2:
                p.copy_(0.15 * torch.randn(p.shape, generator=g))
        for name, b in model.named_buffers():
            if name.endswith("e_score_correction_bias"):
                b.copy_(0.05 * torch.randn(b.shape, generator=g))
    for mod in model.modules():
        if hasattr(mod, "time_step_min"):
            mod.time_step_min = 0.0


TOP = {"backbone.embeddings.weight": "token_embd.weight", "backbone.embedding.weight": "token_embd.weight",
       "backbone.norm_f.weight": "output_norm.weight", "lm_head.weight": "output.weight"}
LAYER = {"norm.weight": "attn_norm.weight",
         "mixer.in_proj.weight": "ssm_in.weight", "mixer.conv1d.weight": "ssm_conv1d.weight",
         "mixer.conv1d.bias": "ssm_conv1d.bias", "mixer.dt_bias": "ssm_dt.bias", "mixer.A_log": "ssm_a",
         "mixer.D": "ssm_d", "mixer.norm.weight": "ssm_norm.weight", "mixer.out_proj.weight": "ssm_out.weight",
         "mixer.q_proj.weight": "attn_q.weight", "mixer.k_proj.weight": "attn_k.weight",
         "mixer.v_proj.weight": "attn_v.weight", "mixer.o_proj.weight": "attn_output.weight",
         "mixer.up_proj.weight": "ffn_up.weight", "mixer.down_proj.weight": "ffn_down.weight",
         "mixer.gate.weight": "ffn_gate_inp.weight", "mixer.gate.e_score_correction_bias": "exp_probs_b.bias",
         "mixer.shared_experts.up_proj.weight": "ffn_up_shexp.weight",
         "mixer.shared_experts.down_proj.weight": "ffn_down_shexp.weight",
         "mixer.fc1_latent_proj.weight": "ffn_latent_down.weight", "mixer.fc2_latent_proj.weight": "ffn_latent_up.weight"}


def write_gguf(path, kind, cfg, st_path):
    if kind in ("nemotron_h", "nemotron_h_latent"):
        types = cfg.layers_block_type
        L, G = len(types), cfg.n_groups
        inner = cfg.mamba_num_heads * cfg.mamba_head_dim
        w = gguf.GGUFWriter(path, "nemotron_h_moe")
        w.add_context_length(cfg.max_position_embeddings)
        w.add_embedding_length(cfg.hidden_size)
        w.add_block_count(L)
        w.add_head_count(cfg.num_attention_heads)
        w.add_head_count_kv([cfg.num_key_value_heads if t == "attention" else 0 for t in types])
        w.add_key_length(cfg.head_dim)
        w.add_value_length(cfg.head_dim)
        # As the converter writes it: the MoE model lists the expert width on MoE
        # layers (the dense MLP layer is the one non-attention, non-SSM layer kind).
        w.add_feed_forward_length([cfg.moe_intermediate_size if t == "moe" else
                                   cfg.intermediate_size if t == "mlp" else 0 for t in types])
        w.add_layer_norm_rms_eps(cfg.layer_norm_epsilon)
        w.add_ssm_conv_kernel(cfg.conv_kernel)
        w.add_ssm_state_size(cfg.ssm_state_size)
        w.add_ssm_group_count(G)
        w.add_ssm_inner_size(inner)
        w.add_ssm_time_step_rank(cfg.mamba_num_heads)
        w.add_expert_count(cfg.n_routed_experts)
        w.add_expert_used_count(cfg.num_experts_per_tok)
        w.add_expert_feed_forward_length(cfg.moe_intermediate_size)
        w.add_expert_shared_feed_forward_length(cfg.moe_shared_expert_intermediate_size)
        w.add_expert_shared_count(1)
        w.add_expert_weights_norm(cfg.norm_topk_prob)
        w.add_expert_weights_scale(cfg.routed_scaling_factor)
        w.add_expert_group_count(cfg.n_group)
        if getattr(cfg, "moe_latent_size", None):
            w.add_uint32("nemotron_h_moe.moe_latent_size", cfg.moe_latent_size)
    else:
        L, G = cfg.num_hidden_layers, cfg.n_groups
        inner = cfg.num_heads * cfg.head_dim
        w = gguf.GGUFWriter(path, "mamba2")
        w.add_context_length(2 ** 20)
        w.add_embedding_length(cfg.hidden_size)
        w.add_feed_forward_length(0)
        w.add_head_count(0)
        w.add_block_count(L)
        w.add_ssm_conv_kernel(cfg.conv_kernel)
        w.add_ssm_inner_size(inner)
        w.add_ssm_state_size(cfg.state_size)
        w.add_ssm_time_step_rank(cfg.num_heads)
        w.add_ssm_group_count(G)
        w.add_layer_norm_rms_eps(cfg.layer_norm_epsilon)
    w.add_tokenizer_model("gpt2")
    w.add_token_list([f"<t{i}>".encode() for i in range(cfg.vocab_size)])
    with safe_open(st_path, "pt") as f:
        state = {k: f.get_tensor(k).float() for k in f.keys()}
    experts = {}
    for k, v in sorted(state.items()):
        if k in TOP:
            w.add_tensor(TOP[k], v.numpy())
            continue
        parts = k.split(".")
        bid, suffix = int(parts[2]), ".".join(parts[3:])
        if suffix.startswith("mixer.experts."):
            experts.setdefault(bid, {})[suffix] = v
            continue
        if suffix == "mixer.conv1d.weight":
            v = v.squeeze(1)
        elif suffix == "mixer.A_log":
            v = (-torch.exp(v)).reshape(-1, 1)
        elif suffix == "mixer.D":
            v = v.reshape(-1, 1)
        elif suffix == "mixer.norm.weight":
            v = v.reshape(G, inner // G)
        w.add_tensor(f"blk.{bid}.{LAYER[suffix]}", v.numpy())
    for bid, ex in sorted(experts.items()):
        n = cfg.n_routed_experts
        for proj, gname in (("up_proj", "ffn_up_exps"), ("down_proj", "ffn_down_exps")):
            stacked = torch.stack([ex[f"mixer.experts.{e}.{proj}.weight"] for e in range(n)], 0)
            w.add_tensor(f"blk.{bid}.{gname}.weight", stacked.numpy())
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
    for extra in ("generation_config.json",):
        p = os.path.join(out, extra)
        if os.path.exists(p):
            os.remove(p)
    st = os.path.join(out, "model.safetensors")
    with torch.no_grad():
        logits = model(torch.tensor([IDS])).logits[0].float().numpy()
    logits.astype(np.float32).tofile(os.path.join(out, "ref_logits.f32"))
    write_gguf(os.path.join(out, "model.gguf"), kind, cfg, st)
    print(kind, "ok", logits.shape, "argmax", logits.argmax(-1)[:6])


if __name__ == "__main__":
    for k in sys.argv[1:] or ["nemotron_h", "nemotron_h_latent", "mamba2"]:
        make(k)
