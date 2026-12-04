"""Mixture-of-experts checkpoints from Python on the tiny fixtures
(tests/data/moe_tiny/<kind>: Mixtral, Qwen2-MoE with a gated shared expert,
Qwen3-MoE with QK-norm): `LanguageModel.from_gguf` (expert layout read from the
GGUF metadata) and `LanguageModel.from_pretrained` (from the Hugging Face
config.json) must both predict, at every prompt position, the same next token
as transformers (reference logits recorded by make_fixture.py)."""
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

root = os.path.join(os.path.dirname(__file__), "..", "data", "moe_tiny")
failures = 0
expected_opts = {
    "mixtral": dict(n_expert=4, n_expert_used=2),
    "qwen2moe": dict(n_expert=4, n_expert_used=2, expert_ff=48, shared_ff=80, shared_expert_gate=True,
                     moe_norm_topk=False, attn_bias=True),
    "qwen3moe": dict(n_expert=6, n_expert_used=2, expert_ff=40, moe_norm_topk=True, qk_norm=True, head_dim=24),
}
for kind in ("mixtral", "qwen2moe", "qwen3moe"):
    here = os.path.join(root, kind)
    opts = hf_config_options(json.load(open(os.path.join(here, "config.json"))))
    for k, v in expected_opts[kind].items():
        if opts.get(k) != v:
            print(f"FAIL: {kind} config option {k} = {opts.get(k)!r}, expected {v!r}")
            failures += 1
    ref = json.load(open(os.path.join(here, "ref.json")))
    ids, vocab = ref["ids"], ref["vocab"]
    logits = array.array("f")
    with open(os.path.join(here, "ref_logits.f32"), "rb") as f:
        logits.frombytes(f.read())
    want = [max(range(vocab), key=lambda v, t=t: logits[(t - 1) * vocab + v]) for t in range(1, len(ids))]
    for how, lm in (("gguf", vgre.LanguageModel.from_gguf(os.path.join(here, "model.gguf"))),
                    ("safetensors", vgre.LanguageModel.from_pretrained(here))):
        assert lm.vocab == vocab, (kind, how, lm.vocab)
        got = [lm.generate(ids[:t], n_new=1, temperature=0.0)[-1] for t in range(1, len(ids))]
        bad = sum(g != w for g, w in zip(got, want))
        lm.close()
        print(f"{kind:9s} {how:12s} {len(want) - bad}/{len(want)} next tokens match Hugging Face")
        failures += bad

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

if failures:
    print(f"FAIL: {failures} mismatches")
    sys.exit(1)
print("PASS: Mixtral / Qwen2-MoE / Qwen3-MoE via from_gguf and from_pretrained match Hugging Face")
