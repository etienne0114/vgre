"""Hybrid state-space / linear-attention checkpoints from Python on the tiny fixtures
(tests/data/hybrid_tiny/<kind>: Nemotron-H with Mamba-2, attention, relu² MLP and
MoE blocks; pure Mamba-2 with tied embeddings; tests/data/qwen3next_tiny/<kind>:
Qwen3-Next, Qwen3.5 and Qwen3.5-MoE with Gated DeltaNet and gated attention layers):
`LanguageModel.from_gguf` (layer schedule read from the GGUF metadata) and
`LanguageModel.from_pretrained` (from the Hugging Face config.json) must both predict,
at every prompt position, the same next token as transformers (reference logits
recorded by make_fixture.py)."""
import array
import json
import os
import sys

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
for kind, want_opts in expected_opts.items():
    here = os.path.join(root if kind in ("nemotron_h", "mamba2") else os.path.join(data, "qwen3next_tiny"), kind)
    opts = hf_config_options(json.load(open(os.path.join(here, "config.json"))))
    for k, v in want_opts.items():
        if (abs(opts.get(k, 0) - v) > 1e-7) if isinstance(v, float) else opts.get(k) != v:
            print(f"FAIL: {kind} config option {k} = {opts.get(k)!r}, expected {v!r}")
            failures += 1
    logits = array.array("f")
    with open(os.path.join(here, "ref_logits.f32"), "rb") as f:
        logits.frombytes(f.read())
    want = [max(range(VOCAB), key=lambda v, t=t: logits[(t - 1) * VOCAB + v]) for t in range(1, len(IDS))]
    for how, make in (("gguf", lambda: vgre.LanguageModel.from_gguf(os.path.join(here, "model.gguf"))),
                      ("safetensors", lambda: vgre.LanguageModel.from_pretrained(here))):
        lm = make()
        assert lm.vocab == VOCAB, (kind, how, lm.vocab)
        got = [lm.generate(IDS[:t], n_new=1, temperature=0.0)[-1] for t in range(1, len(IDS))]
        bad = sum(g != w for g, w in zip(got, want))
        lm.close()
        print(f"{kind:12s} {how:12s} {len(want) - bad}/{len(want)} next tokens match Hugging Face")
        failures += bad

# Variants the engine does not implement are rejected, not built wrong.
nh = json.load(open(os.path.join(root, "nemotron_h", "config.json")))
for bad, needle in ((dict(moe_latent_size=16), "moe_latent_size"), (dict(mlp_hidden_act="gelu"), "activation"),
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
sparse = hf_config_options(dict(qn, decoder_sparse_step=2, mlp_only_layers=[3]))
if sparse["layer_ffns"] != "feff":
    failures += 1
    print(f"FAIL: decoder_sparse_step / mlp_only_layers mapped to {sparse['layer_ffns']!r}")
pattern = hf_config_options(dict({k: v for k, v in nh.items() if k not in ("layers_block_type", "layer_types")},
                                 hybrid_override_pattern="M*-ME*"))
if pattern["layer_mixers"] != "ma-m-a" or pattern["layer_ffns"] != "--f-e-":
    failures += 1
    print("FAIL: hybrid_override_pattern not mapped")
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
