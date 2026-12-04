#!/usr/bin/env python3
"""Regenerate the tiny Phi-3 fixture used by tests/xla/test_phi3_loader.cpp.

    python tests/data/phi3_tiny/make_fixture.py   (needs torch, transformers, gguf)

Builds a small random Phi3ForCausalLM with Hugging Face transformers (the
reference implementation), saves it as safetensors, writes the same weights as a
GGUF exactly the way llama.cpp's converter lays out arch `phi3` (fused
`attn_qkv` and `ffn_up` = gate‖up, Hugging Face row order — Phi3MiniModel does not
permute q/k), and records the reference logits for a fixed token sequence.
"""
import json
import os

import numpy as np
import torch
from transformers import Phi3Config, Phi3ForCausalLM
import gguf

HERE = os.path.dirname(os.path.abspath(__file__))
IDS = [1, 45, 99, 17, 200, 3, 128, 64, 7, 250, 11, 90, 33, 160, 5, 42]

torch.manual_seed(0)
cfg = Phi3Config(vocab_size=256, hidden_size=64, intermediate_size=160, num_hidden_layers=2,
                 num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128,
                 rope_theta=10000.0, rms_norm_eps=1e-5, tie_word_embeddings=False,
                 sliding_window=None, pad_token_id=0, bos_token_id=1, eos_token_id=2)
model = Phi3ForCausalLM(cfg).eval()
with torch.no_grad():
    for p in model.parameters():
        p.normal_(0.0, 0.08)
model.save_pretrained(HERE, safe_serialization=True)
with torch.no_grad():
    logits = model(torch.tensor([IDS])).logits[0].float().numpy()
logits.astype("<f4").tofile(os.path.join(HERE, "ref_logits.f32"))
json.dump({"ids": IDS, "vocab": cfg.vocab_size}, open(os.path.join(HERE, "ref.json"), "w"))

# GGUF, laid out as llama.cpp's convert_hf_to_gguf.py writes arch phi3.
w = gguf.GGUFWriter(os.path.join(HERE, "model.gguf"), "phi3")
w.add_context_length(cfg.max_position_embeddings)
w.add_embedding_length(cfg.hidden_size)
w.add_feed_forward_length(cfg.intermediate_size)
w.add_block_count(cfg.num_hidden_layers)
w.add_head_count(cfg.num_attention_heads)
w.add_head_count_kv(cfg.num_key_value_heads)
w.add_layer_norm_rms_eps(cfg.rms_norm_eps)
w.add_rope_dimension_count(cfg.hidden_size // cfg.num_attention_heads)
rope = getattr(cfg, "rope_parameters", None) or {"rope_theta": getattr(cfg, "rope_theta")}
w.add_rope_freq_base(float(rope["rope_theta"]))
w.add_sliding_window(0)
w.add_tokenizer_model("llama")
w.add_token_list([f"<t{i}>".encode() for i in range(cfg.vocab_size)])
sd = {k: v.float().numpy() for k, v in model.state_dict().items()}
names = {"model.embed_tokens.weight": "token_embd.weight", "model.norm.weight": "output_norm.weight",
         "lm_head.weight": "output.weight"}
for k, v in sd.items():
    if k in names:
        w.add_tensor(names[k], v)
        continue
    parts = k.split(".")            # model.layers.<l>.<...>
    l, rest = parts[2], ".".join(parts[3:])
    m = {"input_layernorm.weight": "attn_norm.weight", "post_attention_layernorm.weight": "ffn_norm.weight",
         "self_attn.qkv_proj.weight": "attn_qkv.weight", "self_attn.o_proj.weight": "attn_output.weight",
         "mlp.gate_up_proj.weight": "ffn_up.weight", "mlp.down_proj.weight": "ffn_down.weight"}[rest]
    w.add_tensor(f"blk.{l}.{m}", v)
w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()
print("fixture written:", sorted(os.listdir(HERE)))
