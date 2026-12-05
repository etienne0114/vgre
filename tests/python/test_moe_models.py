"""Mixture-of-experts checkpoints from Python on the tiny fixtures
(tests/data/moe_tiny/<kind>: Mixtral, Qwen2-MoE with a gated shared expert,
Qwen3-MoE with QK-norm, DeepSeek-V2/V3 with latent attention and grouped routing, Llama 4 with
interleaved input-gated experts, NoPE layers and chunked attention, Gemma 4
with per-kind head geometry, K = V global layers, KV sharing, per-layer embeddings and the MoE block): `LanguageModel.from_gguf`
(expert layout read from the GGUF metadata) and `LanguageModel.from_pretrained` (from the
Hugging Face config.json) must both predict, at every prompt position, the same next token
as transformers (reference logits recorded by make_fixture.py)."""
import array
import json
import math
import os
import shutil
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "bindings", "python"))

import vgre  # noqa: E402
from vgre.lm import hf_config_options  # noqa: E402

if not vgre.NATIVE_AVAILABLE:
    print("SKIP: native library not available")
    sys.exit(77)

root = os.path.join(os.path.dirname(__file__), "..", "data", "moe_tiny")
failures = 0
expected_opts = {
    "mixtral": dict(n_expert=4, n_expert_used=2),
    "qwen2moe": dict(n_expert=4, n_expert_used=2, expert_ff=48, shared_ff=80, shared_expert_gate=True,
                     moe_norm_topk=False, attn_bias=True),
    "qwen3moe": dict(n_expert=6, n_expert_used=2, expert_ff=40, moe_norm_topk=True, qk_norm=True, head_dim=24),
    "deepseek_v2": dict(n_kv_head=4, q_lora_rank=0, kv_lora_rank=32, qk_nope_dim=16, qk_rope_dim=8, v_head_dim=12,
                        n_expert=8, n_expert_used=2, expert_ff=32, shared_ff=64, moe_layer_start=1,
                        moe_route_scale=1.5, moe_n_group=4, moe_topk_group=2, moe_norm_topk=False,
                        attn_scale=24 ** -0.5),
    "deepseek_v3": dict(q_lora_rank=24, kv_lora_rank=32, shared_ff=32, moe_sigmoid=True, moe_selection_bias=True,
                        moe_norm_topk=True, moe_route_scale=2.5, rope_type="yarn", rope_factor=4.0,
                        rope_original_ctx=32, rope_attn_factor=1.0,
                        attn_scale=24 ** -0.5 * (1 + 0.1 * math.log(4.0)) ** 2),
    "llama4": dict(d_ff=96, n_expert=4, n_expert_used=2, expert_ff=32, shared_ff=32, moe_layer_step=2,
                   moe_sigmoid=True, moe_norm_topk=False, moe_gate_input=True, nope_interval=4, attn_chunk=4,
                   qk_l2_norm=True, attn_temp_scale=0.1, attn_temp_floor=4.0, rope_type="llama3", rope_factor=8.0),
    "gemma4": dict(d_ff=48, head_dim=16, gelu_ffn=True, embed_scale=True, sandwich_norm=True, qk_norm=True,
                   attn_scale=1.0, final_softcap=30.0, sliding_window=4, sliding_pattern=3, rope_theta=1e6,
                   rope_local_base=1e4, global_head_dim=32, global_kv_heads=1, global_k_eq_v=True,
                   global_rope_dim=8, v_norm=True, layer_scalar=True, kv_shared_layers=2, shared_double_ff=True,
                   tie_embeddings=True),
    "gemma4_ple": dict(ple_dim=8, sliding_pattern=2, global_head_dim=32, kv_shared_layers=2, layer_scalar=True),
    "gemma4_moe": dict(n_expert=4, n_expert_used=2, expert_ff=16, shared_ff=48, moe_parallel_dense=True,
                       moe_norm_topk=True, global_kv_heads=1, global_k_eq_v=True),
}
for kind in ("mixtral", "qwen2moe", "qwen3moe", "deepseek_v2", "deepseek_v3", "llama4", "gemma4", "gemma4_ple", "gemma4_moe"):
    here = os.path.join(root, kind)
    opts = hf_config_options(json.load(open(os.path.join(here, "config.json"))))
    for k, v in expected_opts[kind].items():
        if (abs(opts.get(k, 0) - v) > 1e-7) if isinstance(v, float) else opts.get(k) != v:
            print(f"FAIL: {kind} config option {k} = {opts.get(k)!r}, expected {v!r}")
            failures += 1
    ref = json.load(open(os.path.join(here, "ref.json")))
    ids, vocab = ref["ids"], ref["vocab"]
    def greedy(name):
        logits = array.array("f")
        with open(os.path.join(here, name), "rb") as f:
            logits.frombytes(f.read())
        return [max(range(vocab), key=lambda v, t=t: logits[(t - 1) * vocab + v]) for t in range(1, len(ids))]
    # A Llama 4 GGUF is read with llama.cpp's fixed 8192-token chunks: its own reference.
    gguf_ref = "ref_logits_gguf.f32" if os.path.exists(os.path.join(here, "ref_logits_gguf.f32")) else "ref_logits.f32"
    runs = [("safetensors", lambda: vgre.LanguageModel.from_pretrained(here), greedy("ref_logits.f32"))]
    if os.path.exists(os.path.join(here, "model.gguf")):
        runs.insert(0, ("gguf", lambda: vgre.LanguageModel.from_gguf(os.path.join(here, "model.gguf")),
                        greedy(gguf_ref)))
    for how, make, want in runs:
        lm = make()
        assert lm.vocab == vocab, (kind, how, lm.vocab)
        got = [lm.generate(ids[:t], n_new=1, temperature=0.0)[-1] for t in range(1, len(ids))]
        bad = sum(g != w for g, w in zip(got, want))
        lm.close()
        print(f"{kind:9s} {how:12s} {len(want) - bad}/{len(want)} next tokens match Hugging Face")
        failures += bad

mtp_dir = os.path.join(root, "deepseek_v3_mtp")
if os.path.isdir(mtp_dir):
    mtp_ids = [1, 45, 99, 17, 200, 3, 128, 64]
    plain = vgre.LanguageModel.from_pretrained(os.path.join(root, "deepseek_v3"))
    expected = plain.generate(mtp_ids, n_new=6, temperature=0.0)
    plain.close()
    mtp_runs = [
        ("safetensors", vgre.LanguageModel.from_pretrained(mtp_dir)),
        ("GGUF", vgre.LanguageModel.from_gguf(os.path.join(mtp_dir, "model.gguf"))),
    ]
    for fmt, model in mtp_runs:
        got = model.generate(mtp_ids, n_new=6, temperature=0.0, mtp_draft=1)
        if got != expected:
            failures += 1
            print(f"FAIL: DeepSeek-V3 MTP {fmt} generation differs from trunk greedy decode")
        else:
            print(f"DeepSeek-V3 MTP {fmt} draft-and-verify matches trunk greedy decode")
        model.close()

# Variants the engine does not implement are rejected, not built wrong.
try:
    hf_config_options(dict(json.load(open(os.path.join(root, "qwen2moe", "config.json"))), decoder_sparse_step=2))
    failures += 1
    print("FAIL: MoE config with dense layers accepted")
except ValueError as e:
    assert "decoder_sparse_step" in str(e), e
try:
    vgre.LanguageModel(vocab=16, n_layer=1, d_model=16, n_head=2, n_expert=4, n_expert_used=5)
    failures += 1
    print("FAIL: top-k above the expert count accepted")
except ValueError as e:
    assert "expert" in str(e), e
l4 = json.load(open(os.path.join(root, "llama4", "config.json")))
ds3 = json.load(open(os.path.join(root, "deepseek_v3", "config.json")))
assert hf_config_options(dict(ds3, num_nextn_predict_layers=1))["mtp_layers"] == 1
for bad, needle in ((dict(moe_layers=[1, 2]), "MoE layer"), (dict(no_rope_layers=[1, 0, 0, 1]), "NoPE layer")):
    try:
        hf_config_options(dict(l4, **bad))
        failures += 1
        print(f"FAIL: Llama 4 config with {bad} accepted")
    except ValueError as e:
        assert needle in str(e), e
# The multimodal Llama 4 checkpoint stores the language model under
# `language_model.`: rename the fixture's tensors (header only) and load that.
import struct  # noqa: E402
import tempfile  # noqa: E402
with open(os.path.join(root, "llama4", "model.safetensors"), "rb") as f:
    n = struct.unpack("<Q", f.read(8))[0]
    header = json.loads(f.read(n))
    payload = f.read()
header = {(k if k == "__metadata__" else "language_model." + k): v for k, v in header.items()}
blob = json.dumps(header).encode()
blob += b" " * (-len(blob) % 8)
with tempfile.TemporaryDirectory() as tmp:
    path = os.path.join(tmp, "model.safetensors")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(blob)) + blob + payload)
    lm = vgre.LanguageModel(**hf_config_options(l4))
    lm.load_llama(path)
    ids = json.load(open(os.path.join(root, "llama4", "ref.json")))["ids"]
    single = vgre.LanguageModel.from_pretrained(os.path.join(root, "llama4"))
    if lm.generate(ids[:8], n_new=4, temperature=0.0) != single.generate(ids[:8], n_new=4, temperature=0.0):
        failures += 1
        print("FAIL: multimodal (language_model.) Llama 4 tensor names")
    lm.close()
    single.close()
mm = hf_config_options({"model_type": "llama4", "text_config": dict(l4)})   # multimodal checkpoint config
if mm.get("moe_gate_input") is not True or mm.get("attn_chunk") != 4:
    failures += 1
    print("FAIL: multimodal Llama 4 config.json not mapped through text_config")
ds3 = json.load(open(os.path.join(root, "deepseek_v3", "config.json")))
for bad, needle in ((dict(rope_interleave=False), "rope_interleave"), (dict(moe_layer_freq=2), "moe_layer_freq"),
                    (dict(topk_method="unknown"), "topk_method")):
    try:
        hf_config_options(dict(ds3, **bad))
        failures += 1
        print(f"FAIL: DeepSeek config with {bad} accepted")
    except ValueError as e:
        assert needle in str(e), e
try:
    vgre.LanguageModel(vocab=16, n_layer=1, d_model=16, n_head=2, kv_lora_rank=8, qk_nope_dim=4, qk_rope_dim=3,
                       v_head_dim=4)
    failures += 1
    print("FAIL: latent attention with an odd rotary width accepted")
except ValueError:
    pass

g4 = json.load(open(os.path.join(root, "gemma4", "config.json")))
if "global_k_eq_v" in hf_config_options(json.load(open(os.path.join(root, "gemma4_ple", "config.json")))):
    failures += 1
    print("FAIL: Gemma 4 without attention_k_eq_v mapped to global_k_eq_v")
for bad, needle in ((dict(hidden_size_per_layer_input=8, vocab_size_per_layer_input=512), "per-layer input"),
                    (dict(enable_moe_block=True, num_experts=4, top_k_experts=2, moe_intermediate_size=8), "double-wide"),
                    (dict(layer_types=["full_attention"] + g4["layer_types"][1:]), "layout")):
    try:
        hf_config_options(dict(g4, **bad))
        failures += 1
        print(f"FAIL: Gemma 4 config with {list(bad)} accepted")
    except ValueError as e:
        assert needle in str(e), e
mm = hf_config_options({"model_type": "gemma4", "text_config": {k: v for k, v in g4.items() if k != "model_type"}})
if mm.get("global_k_eq_v") is not True or mm.get("kv_shared_layers") != 2:
    failures += 1
    print("FAIL: multimodal Gemma 4 config.json not mapped through text_config")

# Standard Hugging Face repositories can index tensors across several files.
# Split a real tiny DeepSeek checkpoint by tensor, then load it through the same
# public factory used for a downloaded model directory.
import struct  # noqa: E402
import tempfile  # noqa: E402
sharded_source = os.path.join(root, "deepseek_v3")
with tempfile.TemporaryDirectory() as tmp:
    shutil.copyfile(os.path.join(sharded_source, "config.json"), os.path.join(tmp, "config.json"))
    with open(os.path.join(sharded_source, "model.safetensors"), "rb") as source:
        header_size = struct.unpack("<Q", source.read(8))[0]
        source_header = json.loads(source.read(header_size))
        source_data = source.read()
    tensors = [(name, meta) for name, meta in source_header.items() if name != "__metadata__"]
    shard_tensors = [{}, {}]
    shard_blobs = [bytearray(), bytearray()]
    weight_map = {}
    shard_names = ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]
    for index, (name, meta) in enumerate(tensors):
        shard_id = index % 2
        begin, end = meta["data_offsets"]
        blob = shard_blobs[shard_id]
        new_meta = dict(meta)
        new_meta["data_offsets"] = [len(blob), len(blob) + end - begin]
        blob.extend(source_data[begin:end])
        shard_tensors[shard_id][name] = new_meta
        weight_map[name] = shard_names[shard_id]
    for shard_id, filename in enumerate(shard_names):
        shard_header = dict(shard_tensors[shard_id])
        if "__metadata__" in source_header:
            shard_header["__metadata__"] = source_header["__metadata__"]
        encoded_header = json.dumps(shard_header, separators=(",", ":")).encode("utf-8")
        encoded_header += b" " * (-len(encoded_header) % 8)
        with open(os.path.join(tmp, filename), "wb") as output:
            output.write(struct.pack("<Q", len(encoded_header)))
            output.write(encoded_header)
            output.write(shard_blobs[shard_id])
    with open(os.path.join(tmp, "model.safetensors.index.json"), "w", encoding="utf-8") as output:
        json.dump({"metadata": {}, "weight_map": weight_map}, output)

    dense_model = vgre.LanguageModel.from_pretrained(sharded_source)
    sharded_model = vgre.LanguageModel.from_pretrained(tmp)
    sharded_ids = json.load(open(os.path.join(sharded_source, "ref.json"), encoding="utf-8"))["ids"]
    dense_tokens = dense_model.generate(sharded_ids[:8], n_new=4, temperature=0.0)
    sharded_tokens = sharded_model.generate(sharded_ids[:8], n_new=4, temperature=0.0)
    if sharded_tokens != dense_tokens:
        failures += 1
        print("FAIL: indexed safetensors shards differ from the single-file checkpoint")
    else:
        print("DeepSeek-V3 indexed safetensors shards match the single-file checkpoint")
    dense_model.close()
    sharded_model.close()

if failures:
    print(f"FAIL: {failures} mismatches")
    sys.exit(1)
print("PASS: Mixtral / Qwen2-MoE / Qwen3-MoE / DeepSeek-V2/V3 / Llama 4 / Gemma 4 via from_gguf and from_pretrained match Hugging Face")
