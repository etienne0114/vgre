"""RoPE context extension from Python on the tiny fixtures (tests/data/rope_tiny/<kind>:
Llama-3.1 llama3 scaling, YaRN on Qwen2, LongRoPE with partial rotary on Phi-3,
and Qwen3 with QK-norm and a decoupled head size):
`LanguageModel.from_gguf` (RoPE description read from the GGUF) and
`LanguageModel.from_pretrained` (from the Hugging Face config.json) must both
predict, at every prompt position, the same next token as transformers (reference logits recorded by make_fixture.py)."""
import array
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "bindings", "python"))

import vgre  # noqa: E402

if not vgre.NATIVE_AVAILABLE:
    print("SKIP: native library not available")
    sys.exit(77)

root = os.path.join(os.path.dirname(__file__), "..", "data", "rope_tiny")
failures = 0
for gen in ("llama3", "qwen2_yarn", "phi3_longrope", "qwen3"):
    here = os.path.join(root, gen)
    ref = json.load(open(os.path.join(here, "ref.json")))
    ids, vocab = ref["ids"], ref["vocab"]
    logits = array.array("f")
    with open(os.path.join(here, "ref_logits.f32"), "rb") as f:
        logits.frombytes(f.read())
    want = [max(range(vocab), key=lambda v, t=t: logits[(t - 1) * vocab + v]) for t in range(1, len(ids))]
    for how, lm in (("gguf", vgre.LanguageModel.from_gguf(os.path.join(here, "model.gguf"))),
                    ("safetensors", vgre.LanguageModel.from_pretrained(here))):
        assert lm.vocab == vocab, (gen, how, lm.vocab)
        got = [lm.generate(ids[:t], n_new=1, temperature=0.0)[-1] for t in range(1, len(ids))]
        bad = sum(g != w for g, w in zip(got, want))
        lm.close()
        print(f"{gen:14s} {how:12s} {len(want) - bad}/{len(want)} next tokens match Hugging Face")
        failures += bad

# An unsupported RoPE scaling type is rejected, not silently ignored.
try:
    vgre.LanguageModel(vocab=16, n_layer=1, d_model=16, n_head=2, rope_type="dynamic")
    failures += 1
    print("FAIL: unknown rope_type accepted")
except ValueError as e:
    assert "dynamic" in str(e), e

if failures:
    print(f"FAIL: {failures} mismatches")
    sys.exit(1)
print("PASS: llama3 / YaRN / LongRoPE / Qwen3 via from_gguf and from_pretrained match Hugging Face")
