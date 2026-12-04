#!/usr/bin/env python3
"""Regenerate the tiny Gemma 1/2/3 fixtures used by tests/xla/test_gemma_loader.cpp.

    python tests/data/gemma_tiny/make_fixture.py   (needs torch, transformers, gguf)

For each generation, builds a small random model with Hugging Face transformers
(the reference implementation), saves it as safetensors, writes the same weights
as a GGUF the way llama.cpp's converter lays out arch gemma/gemma2/gemma3 (every
`*norm.weight` gets +1, q/k keep Hugging Face's rotate-half row order), and
records the reference logits for a fixed token sequence. The configurations are
chosen so every Gemma-specific path is exercised: a head size decoupled from
d_model/n_head, multi-/grouped-query attention, soft caps that actually bind,
sliding windows shorter than the sequence, local/global RoPE bases with linear
scaling on the global layers, and QK-norm.
"""
import json
import os

import torch
import gguf
from transformers import (Gemma2Config, Gemma2ForCausalLM, Gemma3ForCausalLM, Gemma3TextConfig,
                          GemmaConfig, GemmaForCausalLM)

HERE = os.path.dirname(os.path.abspath(__file__))
IDS = [2, 45, 99, 17, 200, 3, 128, 64, 7, 250, 11, 90, 33, 160, 5, 42]
COMMON = dict(vocab_size=256, hidden_size=64, intermediate_size=128, max_position_embeddings=128,
              rms_norm_eps=1e-6, pad_token_id=0, bos_token_id=2, eos_token_id=1, tie_word_embeddings=True)


def build(kind):
    if kind == "gemma":
        cfg = GemmaConfig(num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=1, head_dim=32,
                          hidden_act="gelu_pytorch_tanh", hidden_activation="gelu_pytorch_tanh", **COMMON)
        return cfg, GemmaForCausalLM
    if kind == "gemma2":
        cfg = Gemma2Config(num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2, head_dim=24,
                           query_pre_attn_scalar=24, attn_logit_softcapping=0.25, final_logit_softcapping=1.5,
                           sliding_window=5, **COMMON)
        return cfg, Gemma2ForCausalLM
    cfg = Gemma3TextConfig(num_hidden_layers=6, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                           query_pre_attn_scalar=16, sliding_window=4,
                           layer_types=["sliding_attention"] * 5 + ["full_attention"],
                           rope_parameters={"sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
                                            "full_attention": {"rope_type": "linear", "factor": 8.0,
                                                               "rope_theta": 1000000.0}},
                           **COMMON)
    return cfg, Gemma3ForCausalLM


def write_gguf(path, arch, cfg, model):
    w = gguf.GGUFWriter(path, arch)
    w.add_context_length(cfg.max_position_embeddings)
    w.add_embedding_length(cfg.hidden_size)
    w.add_block_count(cfg.num_hidden_layers)
    w.add_feed_forward_length(cfg.intermediate_size)
    w.add_head_count(cfg.num_attention_heads)
    w.add_head_count_kv(cfg.num_key_value_heads)
    w.add_layer_norm_rms_eps(cfg.rms_norm_eps)
    w.add_key_length(cfg.head_dim)
    w.add_value_length(cfg.head_dim)
    if arch == "gemma2":
        w.add_attn_logit_softcapping(cfg.attn_logit_softcapping)
        w.add_final_logit_softcapping(cfg.final_logit_softcapping)
        w.add_sliding_window(cfg.sliding_window)
    if arch == "gemma3":
        w.add_rope_freq_base(cfg.rope_parameters["full_attention"]["rope_theta"])
        w.add_sliding_window(cfg.sliding_window)
        w.add_rope_scaling_type(gguf.RopeScalingType.LINEAR)
        w.add_rope_scaling_factor(cfg.rope_parameters["full_attention"]["factor"])
    w.add_tokenizer_model("llama")
    w.add_token_list([f"<t{i}>".encode() for i in range(cfg.vocab_size)])
    per_layer = {"input_layernorm.weight": "attn_norm.weight",
                 "self_attn.q_proj.weight": "attn_q.weight", "self_attn.k_proj.weight": "attn_k.weight",
                 "self_attn.v_proj.weight": "attn_v.weight", "self_attn.o_proj.weight": "attn_output.weight",
                 "mlp.gate_proj.weight": "ffn_gate.weight", "mlp.up_proj.weight": "ffn_up.weight",
                 "mlp.down_proj.weight": "ffn_down.weight",
                 "self_attn.q_norm.weight": "attn_q_norm.weight", "self_attn.k_norm.weight": "attn_k_norm.weight",
                 "pre_feedforward_layernorm.weight": "ffn_norm.weight",
                 "post_feedforward_layernorm.weight": "post_ffw_norm.weight"}
    # Gemma 1: post_attention_layernorm is the pre-FFN norm; Gemma 2/3: the norm
    # on the attention output (llama.cpp's tensor map makes the same distinction).
    per_layer["post_attention_layernorm.weight"] = "ffn_norm.weight" if arch == "gemma" else "post_attention_norm.weight"
    for k, v in model.state_dict().items():
        if k == "lm_head.weight":
            continue                                    # tied to the embedding
        v = v.float()
        if k.endswith("norm.weight"):
            v = v + 1.0                                 # llama.cpp folds Gemma's (1+g) into the gain
        if k == "model.embed_tokens.weight":
            name = "token_embd.weight"
        elif k == "model.norm.weight":
            name = "output_norm.weight"
        else:
            parts = k.split(".")                        # model.layers.<l>.<...>
            name = f"blk.{parts[2]}.{per_layer['.'.join(parts[3:])]}"
        w.add_tensor(name, v.numpy())
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


for kind in ("gemma", "gemma2", "gemma3"):
    torch.manual_seed({"gemma": 1, "gemma2": 2, "gemma3": 3}[kind])
    cfg, cls = build(kind)
    cfg._attn_implementation = "eager"
    model = cls(cfg).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0.0, 0.25)
    out = os.path.join(HERE, kind)
    os.makedirs(out, exist_ok=True)
    model.save_pretrained(out, safe_serialization=True)
    with torch.no_grad():
        logits = model(torch.tensor([IDS])).logits[0].float().numpy()
    logits.astype("<f4").tofile(os.path.join(out, "ref_logits.f32"))
    json.dump({"ids": IDS, "vocab": cfg.vocab_size}, open(os.path.join(out, "ref.json"), "w"))
    write_gguf(os.path.join(out, "model.gguf"), kind, cfg, model)
    print(kind, "written:", sorted(os.listdir(out)))
