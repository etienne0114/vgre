"""`LanguageModel.from_gguf` on the tiny arch-phi3 fixture (tests/data/phi3_tiny):
auto-configuration from the phi3 metadata keys, the fused-tensor loader, and the
Hugging Face reference — every next-token prediction over the prompt must equal
transformers' argmax (recorded by make_fixture.py)."""
import array
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "bindings", "python"))

import vgre  # noqa: E402

if not vgre.NATIVE_AVAILABLE:
    print("SKIP: native library not available")
    sys.exit(77)

here = os.path.join(os.path.dirname(__file__), "..", "data", "phi3_tiny")
ref = json.load(open(os.path.join(here, "ref.json")))
ids, vocab = ref["ids"], ref["vocab"]
logits = array.array("f")
with open(os.path.join(here, "ref_logits.f32"), "rb") as f:
    logits.frombytes(f.read())

lm = vgre.LanguageModel.from_gguf(os.path.join(here, "model.gguf"))
bad = 0
for t in range(1, len(ids)):
    row = logits[(t - 1) * vocab: t * vocab]
    want = max(range(vocab), key=lambda v: row[v])
    got = lm.generate(ids[:t], n_new=1, temperature=0.0)[-1]
    bad += got != want
lm.close()
if bad:
    print(f"FAIL: {bad} next-token predictions differ from Hugging Face")
    sys.exit(1)
print("PASS: phi3 GGUF via from_gguf matches Hugging Face")
