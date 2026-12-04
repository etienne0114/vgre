"""Gemma 1/2/3 from Python on the tiny fixtures (tests/data/gemma_tiny/<gen>):
`LanguageModel.from_gguf` (configuration from the GGUF metadata) and
`LanguageModel.from_pretrained` (configuration from the Hugging Face config.json,
weights from safetensors) must both predict, at every prompt position, the same
next token as transformers (reference logits recorded by make_fixture.py)."""
import array
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "bindings", "python"))

import vgre  # noqa: E402

if not vgre.NATIVE_AVAILABLE:
    print("SKIP: native library not available")
    sys.exit(77)

root = os.path.join(os.path.dirname(__file__), "..", "data", "gemma_tiny")
failures = 0
for gen in ("gemma", "gemma2", "gemma3"):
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
        print(f"{gen:7s} {how:12s} {len(want) - bad}/{len(want)} next tokens match Hugging Face")
        failures += bad

# Invalid options are rejected with the native error message.
try:
    vgre.LanguageModel(vocab=16, n_layer=1, d_model=16, n_head=2, head_dim=-4)
    failures += 1
    print("FAIL: negative head_dim accepted")
except ValueError as e:
    assert "Gemma" in str(e) or "option" in str(e), e

if failures:
    print(f"FAIL: {failures} mismatches")
    sys.exit(1)
print("PASS: Gemma 1/2/3 from_gguf and from_pretrained match Hugging Face")
