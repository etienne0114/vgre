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
"""
import json
import os

import numpy as np
import torch
import gguf
from safetensors import safe_open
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


for kind in ("mixtral", "qwen2moe", "qwen3moe"):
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
