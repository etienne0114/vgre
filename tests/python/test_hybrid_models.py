"""Hybrid state-space / linear-attention checkpoints from Python on the tiny fixtures
(tests/data/hybrid_tiny/<kind>: Nemotron-H with Mamba-2, attention, relu² MLP and
MoE blocks, also with a latent MoE (Nemotron 3); pure Mamba-2 with tied embeddings; tests/data/qwen3next_tiny/<kind>:
Qwen3-Next, Qwen3.5 and Qwen3.5-MoE with Gated DeltaNet and gated attention layers;
tests/data/mamba1_tiny/<kind>: Jamba, Mamba and FalconMamba with Mamba-1 layers;
tests/data/granite_tiny/<kind>: Granite 3.x dense and MoE, Granite-4 hybrids and
Bamba, with the Granite µP scalars; Bamba ships no GGUF; tests/data/falcon_h1_tiny/<kind>:
Falcon-H1 with parallel attention + Mamba-2 layers, the GGUF only for falcon_h1;
tests/data/kimi_linear_tiny/<kind>: Kimi Linear with Kimi Delta Attention, NoPE latent
attention and DeepSeek-style MoE, the GGUF only for kimi_linear):
`LanguageModel.from_gguf` (layer schedule read from the GGUF metadata) and
`LanguageModel.from_pretrained` (from the Hugging Face config.json) must both predict,
at every prompt position, the same next token as transformers (reference logits
recorded by make_fixture.py)."""
import array
import json
import os
import struct
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "bindings", "python"))

import vgre  # noqa: E402
from vgre.lm import hf_config_options  # noqa: E402

if not vgre.NATIVE_AVAILABLE:
    print("SKIP: native library not available")
    sys.exit(77)

data = os.path.join(os.path.dirname(__file__), "..", "data")
root = os.path.join(data, "hybrid_tiny")
IDS = [1, 45, 99, 17, 200, 3, 128, 64, 7, 250, 11, 90, 33, 160, 5, 42]
VOCAB = 256
failures = 0
expected_opts = {
    "nemotron_h": dict(n_layer=6, layer_mixers="ma-m-a", layer_ffns="--f-e-", ffn_relu2=True, nope_interval=1,
                       n_kv_head=2, d_ff=48, ssm_heads=4, ssm_head_dim=8, ssm_state=8, ssm_groups=2,
                       ssm_norm_groups=2, n_expert=4, n_expert_used=2, expert_ff=16, shared_ff=24, moe_sigmoid=True,
                       moe_selection_bias=True, moe_norm_topk=True, moe_route_scale=1.5, tie_embeddings=False),
    "nemotron_h_latent": dict(n_layer=6, layer_mixers="ma-m-a", layer_ffns="--f-e-", moe_latent=16, n_expert=4,
                              expert_ff=16, shared_ff=24, moe_sigmoid=True, moe_selection_bias=True),
    "mamba2": dict(n_layer=3, layer_mixers="mmm", layer_ffns="---", ssm_heads=8, ssm_head_dim=8, ssm_state=8,
                   ssm_groups=1, ssm_conv=4, ssm_conv_bias=True, tie_embeddings=True),
}
_qwen = dict(qk_norm=True, attn_out_gate=True, n_kv_head=2, head_dim=16, rope_dim=4, ssm_head_dim=8, ssm_state=8,
             ssm_groups=2, ssm_conv=4, ssm_conv_bias=False, tie_embeddings=False)
_qmoe = dict(n_expert=4, n_expert_used=2, expert_ff=16, shared_ff=24, shared_expert_gate=True, moe_norm_topk=True)
expected_opts.update({
    "qwen3_next": dict(_qwen, **_qmoe, n_layer=4, layer_mixers="ggag", layer_ffns="eeee", ssm_heads=4, d_ff=48),
    "qwen3_5": dict(_qwen, n_layer=4, layer_mixers="gagg", layer_ffns="ffff", ssm_heads=6, d_ff=48),
    "qwen3_5_moe": dict(_qwen, **_qmoe, n_layer=3, layer_mixers="gga", layer_ffns="eee", ssm_heads=4),
})
_m1 = dict(ssm_heads=64, ssm_head_dim=1, ssm_state=8, ssm_conv=4, ssm_conv_bias=True, ssm_dt_rank=4)
expected_opts.update({
    "jamba": dict(_m1, n_layer=4, layer_mixers="sasa", layer_ffns="efef", ssm_bcdt_norm=1, nope_interval=1, n_head=4,
                  n_kv_head=2, d_ff=48, n_expert=4, n_expert_used=2, expert_ff=48, moe_norm_topk=False,
                  tie_embeddings=False),
    "mamba": dict(_m1, n_layer=3, layer_mixers="sss", layer_ffns="---", tie_embeddings=True),
    "falcon_mamba": dict(_m1, n_layer=3, layer_mixers="sss", layer_ffns="---", ssm_bcdt_norm=2, ssm_bcdt_eps=1e-5,
                         tie_embeddings=False),
})
_mup = dict(embed_mult=3.0, residual_mult=0.5, attn_scale=0.2, logits_scaling=4.0, tie_embeddings=False, n_kv_head=2)
_m2 = dict(ssm_heads=4, ssm_head_dim=16, ssm_state=8, ssm_groups=1, ssm_norm_groups=1, ssm_conv=4, ssm_conv_bias=True)
_gmoe = dict(n_expert=4, n_expert_used=2, expert_ff=16, shared_ff=24, moe_norm_topk=True)
expected_opts.update({
    "granite": dict(_mup, n_layer=2, d_ff=48),
    "granite_moe": dict(_mup, **_gmoe, n_layer=2),
    "granite_hybrid": dict(_mup, **_m2, **_gmoe, n_layer=4, layer_mixers="mamm", layer_ffns="eeee", nope_interval=1),
    "granite_hybrid_dense": dict(_mup, **_m2, n_layer=3, layer_mixers="amm", layer_ffns="fff", d_ff=40),
    "bamba": dict(_m2, n_layer=3, layer_mixers="mam", layer_ffns="fff", d_ff=48, n_kv_head=2, tie_embeddings=False),
})
home = {"nemotron_h": root, "nemotron_h_latent": root, "mamba2": root, "jamba": os.path.join(data, "mamba1_tiny"),
        "mamba": os.path.join(data, "mamba1_tiny"), "falcon_mamba": os.path.join(data, "mamba1_tiny")}
expected_opts.update({
    "falcon_h1": dict(n_layer=3, layer_mixers="hhh", layer_ffns="fff", d_ff=48, n_kv_head=2, ssm_heads=4,
                      ssm_head_dim=16, ssm_state=8, ssm_groups=1, ssm_norm_groups=1, ssm_norm_mode=1, embed_mult=2.0,
                      logits_scaling=4.0, tie_embeddings=False),
    "falcon_h1_norm": dict(n_layer=3, layer_mixers="hhh", head_dim=16, ssm_heads=4, ssm_head_dim=12, ssm_groups=2,
                           ssm_norm_groups=2, ssm_norm_mode=2, embed_mult=2.0, logits_scaling=4.0,
                           tie_embeddings=True),
})
home.update({k: os.path.join(data, "falcon_h1_tiny") for k in ("falcon_h1", "falcon_h1_norm")})
_kimi = dict(ssm_kda=True, ssm_head_dim=8, ssm_state=8, ssm_conv_bias=False, nope_interval=1, q_lora_rank=0,
             moe_selection_bias=True)
expected_opts.update({
    "kimi_linear": dict(_kimi, n_layer=4, layer_mixers="ggag", layer_ffns="feee", d_ff=48, n_head=4, n_kv_head=4,
                        kv_lora_rank=16, qk_nope_dim=8, qk_rope_dim=4, v_head_dim=8, ssm_heads=4, ssm_groups=4,
                        ssm_conv=4, n_expert=8, n_expert_used=2, expert_ff=16, shared_ff=16, moe_sigmoid=True,
                        moe_norm_topk=True, moe_route_scale=2.446, moe_n_group=2, moe_topk_group=1,
                        tie_embeddings=False),
    "kimi_linear_softmax": dict(_kimi, n_layer=5, layer_mixers="gagga", layer_ffns="ffefe", d_ff=40, n_head=2,
                                kv_lora_rank=12, qk_nope_dim=6, qk_rope_dim=4, v_head_dim=10, ssm_heads=3,
                                ssm_groups=3, ssm_conv=3, n_expert=6, n_expert_used=3, expert_ff=12, shared_ff=24,
                                moe_sigmoid=False, moe_norm_topk=False, moe_route_scale=1.5, tie_embeddings=True),
})
home.update({k: os.path.join(data, "kimi_linear_tiny") for k in ("kimi_linear", "kimi_linear_softmax")})
home.update({k: os.path.join(data, "granite_tiny")
             for k in ("granite", "granite_moe", "granite_hybrid", "granite_hybrid_dense", "bamba")})
for kind, want_opts in expected_opts.items():
    here = os.path.join(home.get(kind, os.path.join(data, "qwen3next_tiny")), kind)
    opts = hf_config_options(json.load(open(os.path.join(here, "config.json"))))
    for k, v in want_opts.items():
        if (abs(opts.get(k, 0) - v) > 1e-7) if isinstance(v, float) else opts.get(k) != v:
            print(f"FAIL: {kind} config option {k} = {opts.get(k)!r}, expected {v!r}")
            failures += 1
    logits = array.array("f")
    with open(os.path.join(here, "ref_logits.f32"), "rb") as f:
        logits.frombytes(f.read())
    want = [max(range(VOCAB), key=lambda v, t=t: logits[(t - 1) * VOCAB + v]) for t in range(1, len(IDS))]
    loaders = [("safetensors", lambda: vgre.LanguageModel.from_pretrained(here))]
    if kind not in ("bamba", "falcon_h1_norm", "kimi_linear_softmax"):   # safetensors-only fixtures
        loaders.insert(0, ("gguf", lambda: vgre.LanguageModel.from_gguf(os.path.join(here, "model.gguf"))))
    for how, make in loaders:
        lm = make()
        assert lm.vocab == VOCAB, (kind, how, lm.vocab)
        got = [lm.generate(IDS[:t], n_new=1, temperature=0.0)[-1] for t in range(1, len(IDS))]
        bad = sum(g != w for g, w in zip(got, want))
        lm.close()
        print(f"{kind:12s} {how:12s} {len(want) - bad}/{len(want)} next tokens match Hugging Face")
        failures += bad

# Variants the engine does not implement are rejected, not built wrong.
nh = json.load(open(os.path.join(root, "nemotron_h", "config.json")))
for bad, needle in ((dict(mlp_hidden_act="gelu"), "activation"),
                    (dict(time_step_limit=[0.0, 0.1]), "time_step_limit")):
    try:
        hf_config_options(dict(nh, **bad))
        failures += 1
        print(f"FAIL: Nemotron-H config with {bad} accepted")
    except ValueError as e:
        assert needle in str(e), e
qn = json.load(open(os.path.join(data, "qwen3next_tiny", "qwen3_next", "config.json")))
for bad, needle in ((dict(hidden_act="gelu"), "activation"), (dict(layer_types=["sliding_attention"] * 4), "layer types")):
    try:
        hf_config_options(dict(qn, **bad))
        failures += 1
        print(f"FAIL: Qwen3-Next config with {bad} accepted")
    except ValueError as e:
        assert needle in str(e), e
jb = json.load(open(os.path.join(data, "mamba1_tiny", "jamba", "config.json")))
for bad, needle in ((dict(mamba_proj_bias=True), "mamba_proj_bias"), (dict(hidden_act="gelu"), "activation")):
    try:
        hf_config_options(dict(jb, **bad))
        failures += 1
        print(f"FAIL: Jamba config with {bad} accepted")
    except ValueError as e:
        assert needle in str(e), e
auto = hf_config_options(dict(jb, mamba_dt_rank="auto", num_experts=1))
if auto["ssm_dt_rank"] != 2 or auto["layer_ffns"] != "ffff" or "n_expert" in auto:
    failures += 1
    print(f"FAIL: Jamba dt rank 'auto' / single expert mapped to {auto['ssm_dt_rank']}, {auto['layer_ffns']!r}")
gh = json.load(open(os.path.join(data, "granite_tiny", "granite_hybrid", "config.json")))
for bad, needle in ((dict(mamba_proj_bias=True), "mamba_proj_bias"), (dict(hidden_act="gelu"), "activation"),
                    (dict(time_step_limit=[0.0, 0.1]), "time_step_limit"), (dict(attention_bias=True), "bias"),
                    (dict(layer_types=["mamba", "attention", "mamba", "moe"]), "layer types"),
                    (dict(mamba_d_head=8), "mamba_d_head")):
    try:
        hf_config_options(dict(gh, **bad))
        failures += 1
        print(f"FAIL: Granite-4 config with {bad} accepted")
    except ValueError as e:
        assert needle in str(e), e
fh = json.load(open(os.path.join(data, "falcon_h1_tiny", "falcon_h1", "config.json")))
for bad, needle in ((dict(projectors_bias=True), "projectors_bias"), (dict(hidden_act="gelu"), "activation"),
                    (dict(time_step_limit=[0.0, 0.1]), "time_step_limit"), (dict(mamba_d_head=8), "mamba_d_head")):
    try:
        hf_config_options(dict(fh, **bad))
        failures += 1
        print(f"FAIL: Falcon-H1 config with {bad} accepted")
    except ValueError as e:
        assert needle in str(e), e
ki = json.load(open(os.path.join(data, "kimi_linear_tiny", "kimi_linear", "config.json")))
for bad, needle in ((dict(hidden_act="gelu"), "activation"), (dict(mla_use_nope=False), "RoPE"),
                    (dict(num_shared_experts=0), "shared expert"),
                    (dict(moe_router_activation_func="softmax"), "grouped softmax"),
                    (dict(num_nextn_predict_layers=1), "multi-token"),
                    (dict(linear_attn_config=dict(ki["linear_attn_config"], kda_layers=[1, 2])), "layer list")):
    try:
        hf_config_options(dict(ki, **bad))
        failures += 1
        print(f"FAIL: Kimi Linear config with {bad} accepted")
    except ValueError as e:
        assert needle in str(e), e
ba = json.load(open(os.path.join(data, "granite_tiny", "bamba", "config.json")))
if hf_config_options(dict(ba, attn_rotary_emb=4)).get("rope_dim") != 4:
    failures += 1
    print("FAIL: Bamba attn_rotary_emb not mapped to rope_dim")
sparse = hf_config_options(dict(qn, decoder_sparse_step=2, mlp_only_layers=[3]))
if sparse["layer_ffns"] != "feff":
    failures += 1
    print(f"FAIL: decoder_sparse_step / mlp_only_layers mapped to {sparse['layer_ffns']!r}")
pattern = hf_config_options(dict({k: v for k, v in nh.items() if k not in ("layers_block_type", "layer_types")},
                                 hybrid_override_pattern="M*-ME*"))
if pattern["layer_mixers"] != "ma-m-a" or pattern["layer_ffns"] != "--f-e-":
    failures += 1
    print("FAIL: hybrid_override_pattern not mapped")

# Build a small Qwen3-Next checkpoint with the real MTP tensor names and a
# copied full-attention/MoE decoder block. The reader must discover its count
# from tensor names when config.json omits the optional count field.
qwen_dir = os.path.join(data, "qwen3next_tiny", "qwen3_next")
with open(os.path.join(qwen_dir, "model.safetensors"), "rb") as source:
    header_size = struct.unpack("<Q", source.read(8))[0]
    source_header = json.loads(source.read(header_size))
    source_blob = source.read()
source_tensors = {}
mtp_source_prefix = "model.layers.2."
for name, meta in source_header.items():
    if name == "__metadata__":
        continue
    begin, end = meta["data_offsets"]
    source_tensors[name] = (meta["dtype"], meta["shape"], source_blob[begin:end])
for name, tensor in list(source_tensors.items()):
    if name.startswith(mtp_source_prefix):
        suffix = name[len(mtp_source_prefix):]
        source_tensors["model.mtp.layers.0." + suffix] = tensor
vocab = source_tensors["model.embed_tokens.weight"][1][0]
width = source_tensors["model.embed_tokens.weight"][1][1]
source_tensors["model.mtp.pre_fc_norm_embedding.weight"] = ("F32", [width], bytes(4 * width))
source_tensors["model.mtp.pre_fc_norm_hidden.weight"] = ("F32", [width], bytes(4 * width))
source_tensors["model.mtp.fc.weight"] = ("F32", [width, 2 * width], bytes(4 * width * 2 * width))
source_tensors["model.mtp.norm.weight"] = ("F32", [width], bytes(4 * width))
source_tensors["model.mtp.embed_tokens.weight"] = source_tensors["model.embed_tokens.weight"]
mtp_header = {}
mtp_blob = bytearray()
for name, (dtype, shape, tensor_bytes) in source_tensors.items():
    begin = len(mtp_blob)
    mtp_blob.extend(tensor_bytes)
    mtp_header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [begin, len(mtp_blob)]}
if "__metadata__" in source_header:
    mtp_header["__metadata__"] = source_header["__metadata__"]
with tempfile.TemporaryDirectory() as mtp_dir:
    qwen_cfg = dict(json.load(open(os.path.join(qwen_dir, "config.json"), encoding="utf-8")))
    # Qwen3-Next config files commonly omit this count; it is recovered from the
    # actual indexed block names in the checkpoint header.
    with open(os.path.join(mtp_dir, "config.json"), "w", encoding="utf-8") as out:
        json.dump(qwen_cfg, out)
    encoded = json.dumps(mtp_header, separators=(",", ":")).encode("utf-8")
    encoded += b" " * (-len(encoded) % 8)
    with open(os.path.join(mtp_dir, "model.safetensors"), "wb") as out:
        out.write(struct.pack("<Q", len(encoded)))
        out.write(encoded)
        out.write(mtp_blob)
    plain = vgre.LanguageModel.from_pretrained(qwen_dir)
    mtp = vgre.LanguageModel.from_pretrained(mtp_dir)
    gguf_mtp = vgre.LanguageModel.from_gguf(os.path.join(qwen_dir, "model_mtp.gguf"))
    mtp_prompt = IDS[:9]
    plain_tokens = plain.generate(mtp_prompt, n_new=6, temperature=0.0)
    for format_name, model in (("safetensors", mtp), ("GGUF", gguf_mtp)):
        drafted_tokens = model.generate(mtp_prompt, n_new=6, temperature=0.0, mtp_draft=1)
        if drafted_tokens != plain_tokens:
            failures += 1
            print(f"FAIL: Qwen3-Next {format_name} MTP verified drafting differs from trunk greedy output: "
                  f"{drafted_tokens} != {plain_tokens}")
        else:
            print(f"Qwen3-Next {format_name} MTP load and verified drafting passed")
    plain.close()
    mtp.close()
    gguf_mtp.close()

try:
    vgre.LanguageModel(vocab=16, n_layer=2, d_model=16, n_head=2, layer_mixers="mx", layer_ffns="--")
    failures += 1
    print("FAIL: unknown mixer kind accepted")
except ValueError as e:
    assert "schedule" in str(e), e

if failures:
    print(f"{failures} failure(s)")
    sys.exit(1)
print("hybrid models: all checks passed")
