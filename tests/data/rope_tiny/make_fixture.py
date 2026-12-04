#!/usr/bin/env python3
"""Regenerate the tiny RoPE-extension fixtures used by tests/xla/test_rope_scaling.cpp.

    python tests/data/rope_tiny/make_fixture.py   (needs torch, transformers, gguf)

Three small random models built with Hugging Face transformers (the reference),
each saved as safetensors and as a GGUF laid out the way llama.cpp's converter
writes it, with reference logits for a fixed token sequence:

* llama3 — Llama with Llama-3.1 `llama3` RoPE scaling. GGUF arch `llama`: q/k
  permuted to the interleaved order and the scaling stored as llama.cpp's
  `rope_freqs` per-frequency factor tensor.
* qwen2_yarn — Qwen2 (Q/K/V bias, grouped-query attention) with YaRN scaling.
  GGUF arch `qwen2`: q/k keep the rotate-half order; YaRN in the metadata.
* phi3_longrope — Phi-3 with LongRoPE and partial rotary embeddings (half of
  each head rotated, like Phi-4-mini). GGUF arch `phi3`: fused qkv/gate_up,
  `rope_factors_long/short` tensors, the converter's attention factor.

* qwen3 — Qwen3 (per-head QK-norm with plain gains, a 24-wide head on a 64-wide
  model, tied embeddings), no scaling. GGUF arch `qwen3`: rotate-half q/k,
  `attn_q_norm` / `attn_k_norm`.

The original context lengths are tiny so that the 16-token prompt is beyond
them and every scaling path is active.
"""
import json
import math
import os

import torch
import gguf
from transformers import (LlamaConfig, LlamaForCausalLM, Phi3Config, Phi3ForCausalLM, Qwen2Config,
                          Qwen2ForCausalLM, Qwen3Config, Qwen3ForCausalLM)

HERE = os.path.dirname(os.path.abspath(__file__))
IDS = [1, 45, 99, 17, 200, 3, 128, 64, 7, 250, 11, 90, 33, 160, 5, 42]
COMMON = dict(vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
              rms_norm_eps=1e-5, tie_word_embeddings=False, pad_token_id=0, bos_token_id=1, eos_token_id=2)


def llama_permute(w, n_head):
    """llama.cpp LlamaModel.permute: rotate-half rows → interleaved rows."""
    return w.reshape(n_head, 2, w.shape[0] // n_head // 2, *w.shape[1:]).swapaxes(1, 2).reshape(w.shape)


def header(w, cfg, rope_dims):
    w.add_context_length(cfg.max_position_embeddings)
    w.add_embedding_length(cfg.hidden_size)
    w.add_feed_forward_length(cfg.intermediate_size)
    w.add_block_count(cfg.num_hidden_layers)
    w.add_head_count(cfg.num_attention_heads)
    w.add_head_count_kv(cfg.num_key_value_heads)
    w.add_layer_norm_rms_eps(cfg.rms_norm_eps)
    w.add_rope_dimension_count(rope_dims)
    w.add_rope_freq_base(cfg.rope_parameters["rope_theta"])
    w.add_tokenizer_model("llama")
    w.add_token_list([f"<t{i}>".encode() for i in range(cfg.vocab_size)])


PER_LAYER = {"input_layernorm.weight": "attn_norm.weight", "post_attention_layernorm.weight": "ffn_norm.weight",
             "self_attn.q_proj.weight": "attn_q.weight", "self_attn.k_proj.weight": "attn_k.weight",
             "self_attn.v_proj.weight": "attn_v.weight", "self_attn.o_proj.weight": "attn_output.weight",
             "self_attn.q_proj.bias": "attn_q.bias", "self_attn.k_proj.bias": "attn_k.bias",
             "self_attn.v_proj.bias": "attn_v.bias",
             "self_attn.q_norm.weight": "attn_q_norm.weight", "self_attn.k_norm.weight": "attn_k_norm.weight",
             "self_attn.qkv_proj.weight": "attn_qkv.weight", "mlp.gate_up_proj.weight": "ffn_up.weight",
             "mlp.gate_proj.weight": "ffn_gate.weight", "mlp.up_proj.weight": "ffn_up.weight",
             "mlp.down_proj.weight": "ffn_down.weight"}
TOP = {"model.embed_tokens.weight": "token_embd.weight", "model.norm.weight": "output_norm.weight",
       "lm_head.weight": "output.weight"}


def tensors(w, model, cfg, permute):
    for k, v in model.state_dict().items():
        v = v.float()
        if k == "lm_head.weight" and cfg.tie_word_embeddings:
            continue                                    # tied to the embedding
        if k in TOP:
            w.add_tensor(TOP[k], v.numpy())
            continue
        parts = k.split(".")
        rest = ".".join(parts[3:])
        if permute and rest.startswith("self_attn.q_proj"):
            v = llama_permute(v, cfg.num_attention_heads)
        if permute and rest.startswith("self_attn.k_proj"):
            v = llama_permute(v, cfg.num_key_value_heads)
        w.add_tensor(f"blk.{parts[2]}.{PER_LAYER[rest]}", v.numpy())


def finish(w):
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def llama3_rope_freqs(rp, dim):
    """llama.cpp LlamaModel.generate_extra_tensors: the `rope_freqs` divisors."""
    base = rp["rope_theta"]
    freqs = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    factor, lo, hi, old = rp["factor"], rp["low_freq_factor"], rp["high_freq_factor"], rp["original_max_position_embeddings"]
    low_wl, high_wl = old / lo, old / hi
    out = []
    for freq in freqs:
        wl = 2 * math.pi / freq
        if wl < high_wl:
            out.append(1)
        elif wl > low_wl:
            out.append(factor)
        else:
            smooth = (old / wl - lo) / (hi - lo)
            out.append(1 / ((1 - smooth) / factor + smooth))
    return torch.tensor(out, dtype=torch.float32)


def build(kind):
    if kind == "llama3":
        cfg = LlamaConfig(num_key_value_heads=2, max_position_embeddings=128,
                          rope_parameters={"rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0,
                                           "high_freq_factor": 4.0, "original_max_position_embeddings": 64,
                                           "rope_theta": 500000.0}, **COMMON)
        return cfg, LlamaForCausalLM
    if kind == "qwen3":
        common = dict(COMMON, tie_word_embeddings=True)
        cfg = Qwen3Config(num_key_value_heads=2, head_dim=24, max_position_embeddings=128,
                          rope_parameters={"rope_type": "default", "rope_theta": 1000000.0}, **common)
        return cfg, Qwen3ForCausalLM
    if kind == "qwen2_yarn":
        cfg = Qwen2Config(num_key_value_heads=2, max_position_embeddings=32,
                          rope_parameters={"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 8,
                                           "rope_theta": 10000.0}, **COMMON)
        return cfg, Qwen2ForCausalLM
    half = 4                                                   # rotated pairs: head 16, partial 0.5 → 8 dims
    cfg = Phi3Config(num_key_value_heads=2, max_position_embeddings=64, original_max_position_embeddings=8,
                     partial_rotary_factor=0.5, sliding_window=None,
                     rope_scaling={"type": "longrope", "long_factor": [1.0 + 1.5 * i for i in range(half)],
                                   "short_factor": [1.0 + 0.1 * i for i in range(half)]}, **COMMON)
    return cfg, Phi3ForCausalLM


for kind in ("llama3", "qwen2_yarn", "phi3_longrope", "qwen3"):
    torch.manual_seed({"llama3": 11, "qwen2_yarn": 12, "phi3_longrope": 13, "qwen3": 14}[kind])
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

    hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    arch = {"llama3": "llama", "qwen2_yarn": "qwen2", "phi3_longrope": "phi3", "qwen3": "qwen3"}[kind]
    w = gguf.GGUFWriter(os.path.join(out, "model.gguf"), arch)
    rp = cfg.rope_parameters
    if kind == "llama3":
        header(w, cfg, hd)
        tensors(w, model, cfg, permute=True)
        w.add_tensor("rope_freqs.weight", llama3_rope_freqs(rp, hd).numpy())
    elif kind == "qwen3":
        header(w, cfg, hd)
        w.add_key_length(hd)
        w.add_value_length(hd)
        tensors(w, model, cfg, permute=False)
    elif kind == "qwen2_yarn":
        header(w, cfg, hd)
        w.add_rope_scaling_type(gguf.RopeScalingType.YARN)
        w.add_rope_scaling_factor(rp["factor"])
        w.add_rope_scaling_orig_ctx_len(rp["original_max_position_embeddings"])
        tensors(w, model, cfg, permute=False)
    else:
        rope_dims = int(rp["partial_rotary_factor"] * cfg.hidden_size) // cfg.num_attention_heads
        header(w, cfg, rope_dims)
        orig = rp["original_max_position_embeddings"]
        w.add_rope_scaling_orig_ctx_len(orig)
        w.add_sliding_window(0)
        scale = cfg.max_position_embeddings / orig
        w.add_rope_scaling_attn_factors(math.sqrt(1 + math.log(scale) / math.log(orig)))
        tensors(w, model, cfg, permute=False)
        w.add_tensor("rope_factors_long.weight", torch.tensor(rp["long_factor"], dtype=torch.float32).numpy())
        w.add_tensor("rope_factors_short.weight", torch.tensor(rp["short_factor"], dtype=torch.float32).numpy())
    finish(w)
    print(kind, "written:", sorted(os.listdir(out)))
