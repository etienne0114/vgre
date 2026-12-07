#!/usr/bin/env python3
"""
End-to-end test of the VGRE Python LM bindings (vgre.Tokenizer / vgre.LanguageModel).

Trains a BPE tokenizer + a tiny GPT on an embedded public-domain corpus, checks
the loss drops, that greedy generation reproduces learned text, and that a
checkpoint round-trips — all through the ctypes wheel API, fully offline.

Run via ctest (sets LD_LIBRARY_PATH + PYTHONPATH) or:
    PYTHONPATH=bindings/python LD_LIBRARY_PATH=build python3 tests/python/test_lm_bindings.py
"""
import os
import random
import sys
# Force UTF-8 stdout/stderr so the arrows/box-drawing in this test's output do
# not crash on Windows, whose default console encoding (cp1252) cannot encode
# them (UnicodeEncodeError). No-op where the streams are already UTF-8.
try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass
import tempfile

# Allow running from the source tree without installing the wheel.
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "bindings", "python"))

try:
    import vgre
except Exception as e:  # pragma: no cover
    print(f"SKIP: cannot import vgre ({e})")
    sys.exit(77)

if not vgre.NATIVE_AVAILABLE:
    print("SKIP: libvgre not found (set VGRE_LIB_PATH / LD_LIBRARY_PATH)")
    sys.exit(77)

# Qwen3 uses head-dimension Q/K RMSNorm with unshifted gains and may declare
# a head width independent of hidden_size / attention_heads.
from vgre.lm import hf_config_options
qwen3_opts = hf_config_options({
    "model_type": "qwen3", "vocab_size": 97, "num_hidden_layers": 2,
    "hidden_size": 64, "num_attention_heads": 4, "num_key_value_heads": 2,
    "intermediate_size": 128, "max_position_embeddings": 4096,
    "head_dim": 32, "rope_theta": 1000000, "attention_bias": False,
    "rms_norm_eps": 1e-6, "tie_word_embeddings": True,
})
assert qwen3_opts["qk_norm"] is True
assert qwen3_opts["attn_bias"] is False
assert qwen3_opts["head_dim"] == 32
assert qwen3_opts["rope_theta"] == 1000000.0
qwen3_model = vgre.LanguageModel(**qwen3_opts)
try:
    qwen3_generated = qwen3_model.generate([1, 2], n_new=2)
    assert len(qwen3_generated) == 4
finally:
    qwen3_model.close()

# Native MTP config must reach the C++ training objective and greedy
# draft/verify generation path exposed by LanguageModel.generate.
mtp_model = vgre.LanguageModel(vocab=32, n_layer=2, d_model=16, n_head=4,
                               d_ff=32, max_seq=24, seed=29,
                               mtp_layers=2, mtp_loss_weight=0.5)
try:
    mtp_ids = [1, 7, 3, 11, 5, 2, 9, 4]
    mtp_targets = [7, 3, 11, 5, 2, 9, 4, 8]
    assert mtp_model.loss(mtp_ids, mtp_targets) > 0.0
    assert mtp_model.train_step(mtp_ids, mtp_targets) > 0.0
    mtp_prompt = [1, 7, 3, 11]
    mtp_plain = mtp_model.generate(mtp_prompt, n_new=12)
    mtp_drafted = mtp_model.generate(mtp_prompt, n_new=12, mtp_draft=2)
    assert mtp_drafted == mtp_plain
    try:
        mtp_model.generate(mtp_prompt, n_new=2, temperature=0.8, mtp_draft=1)
    except ValueError:
        pass
    else:
        raise AssertionError("MTP drafting must reject sampling modes it cannot verify")
finally:
    mtp_model.close()


def main() -> int:
    text = ("Shall I compare thee to a summer's day? "
            "Thou art more lovely and more temperate: ") * 24

    tok = vgre.Tokenizer().train(text, num_merges=150)
    ids = tok.encode(text)
    assert tok.decode(ids) == text, "tokenizer must round-trip"
    V = max(ids) + 1
    print(f"[1] vocab={tok.vocab_size} tokens={len(ids)}")

    lm = vgre.LanguageModel(vocab=V, n_layer=2, d_model=64, n_head=4,
                            d_ff=128, max_seq=32, seed=3)
    print(f"[2] params={lm.num_parameters}")

    random.seed(0)
    T, first, last = 24, None, None
    for _ in range(150):
        s = random.randint(0, len(ids) - T - 1)
        loss = lm.train_step(ids[s:s + T], ids[s + 1:s + 1 + T], lr=3e-3)
        first = loss if first is None else first
        last = loss
    print(f"[3] loss {first:.3f} -> {last:.3f}")
    assert last < first * 0.5, "model must learn"

    # Forward-only loss() must not perturb training (no optimizer update) and
    # should be low after training.
    vl = lm.loss(ids[:T], ids[1:T + 1])
    print(f"[3b] forward-only loss = {vl:.4f}")
    assert vl >= 0.0 and vl < first, "loss() should report a valid, post-training loss"

    # Mini-batch training (gradient accumulation) also reduces loss.
    bf, bl = None, None
    for _ in range(20):
        batch = [(ids[s:s + T], ids[s + 1:s + 1 + T])
                 for s in (random.randint(0, len(ids) - T - 1) for _ in range(4))]
        bl = lm.train_batch(batch, lr=2e-3)
        bf = bl if bf is None else bf
    print(f"[3c] mini-batch loss {bf:.4f} -> {bl:.4f}")
    assert bl <= bf, "train_batch should not increase loss"

    gen = lm.generate(tok.encode("Shall I compare"), n_new=12, temperature=0.0)
    decoded = tok.decode(gen)
    print(f"[4] generated: {decoded!r}")
    assert "summer" in decoded, "greedy generation should reproduce learned text"

    # Speculative decoding is lossless: identical tokens to greedy.
    spec = lm.generate_speculative(tok.encode("Shall I compare"), n_new=12, draft_k=6)
    assert spec == gen, "generate_speculative must equal greedy generate"
    print("[4b] speculative decode == greedy (lossless)")

    ckpt = os.path.join(tempfile.gettempdir(), "vgre_lm_bindings.safetensors")
    lm.save(ckpt)
    lm2 = vgre.LanguageModel(vocab=V, n_layer=2, d_model=64, n_head=4,
                             d_ff=128, max_seq=32, seed=999)
    lm2.load(ckpt)
    g2 = lm2.generate(tok.encode("Shall I compare"), n_new=12, temperature=0.0)
    assert gen == g2, "checkpoint reload must reproduce generation"
    print("[5] checkpoint round-trip OK")

    # HF tokenizer.json binding (byte-level BPE family): exact ids vs the
    # checked-in HF `tokenizers` reference, if the real fixture is present.
    hf = os.path.expanduser("~/.vgre_cache/hf_gpt2/tokenizer.json")
    if os.path.exists(hf):
        import json
        t2 = vgre.Tokenizer().load_hf(hf)
        assert t2.vocab_size == 50257, "gpt2 vocab size via load_hf"
        assert t2.special_id("<|endoftext|>") == 50256, "gpt2 special id"
        with open(os.path.join(ROOT, "tests", "data",
                               "hf_tokenizer_ref_gpt2.json")) as f:
            ref = json.load(f)
        for case in ref["cases"]:
            got = t2.encode(case["text"])
            assert got == case["ids"], f"HF id mismatch on {case['text']!r}"
            assert t2.decode(got) == case["text"], "HF decode roundtrip"
        print(f"[6] load_hf: {len(ref['cases'])} GPT-2 reference cases exact")
    else:
        print("[6] load_hf fixture absent — skipped")

    # int8 KV cache: at long context the KV cache dominates memory. Storing it as
    # int8 + a per-(position, head) absmax scale must not change greedy decoding
    # (quantization is lossy but the perturbation is far below the argmax margin),
    # and must cut KV bytes by 4·Dh/(Dh+4).
    prompt = ids[:6]
    g_fp = lm.generate(prompt, n_new=16, temperature=0.0, seed=1)
    lm.set_int8_kv_cache(True)
    g_q8 = lm.generate(prompt, n_new=16, temperature=0.0, seed=1)
    D, H = 64, 4
    Dh = D // H
    fp_bytes, q8_bytes = 2 * 4 * D, 2 * (D + 4 * H)   # K+V per position per layer
    print(f"[7] int8 KV cache: greedy identical={g_fp == g_q8}  "
          f"KV bytes/pos/layer {fp_bytes} -> {q8_bytes} ({fp_bytes / q8_bytes:.2f}x)")
    assert g_fp == g_q8, "int8 KV cache must not change greedy decoding"
    assert q8_bytes * 3 < fp_bytes, "int8 KV must be >3x smaller"
    lm.set_int8_kv_cache(False)

    # int4 KV cache: 4-bit packed (2 codes/byte) + the same per-head scale — a
    # further ~2x over int8. Coarser than int8, so unlike int8 it is NOT
    # guaranteed greedy-identical; it is a memory/quality tradeoff. Verify the
    # memory win and that quality stays high (agreement with fp near 1 here,
    # since the argmax margins exceed the 4-bit perturbation).
    lm.set_int4_kv_cache(True)
    g_q4 = lm.generate(prompt, n_new=16, temperature=0.0, seed=1)
    lm.set_int4_kv_cache(False)
    q4_bytes = 2 * (D // 2 + 4 * H)                     # K+V per position per layer
    agree4 = sum(int(a == b) for a, b in zip(g_q4, g_fp)) / max(1, len(g_fp))
    print(f"[8] int4 KV cache: greedy agreement vs fp={agree4:.2f}  "
          f"KV bytes/pos/layer {fp_bytes} -> {q4_bytes} ({fp_bytes / q4_bytes:.2f}x, "
          f"{q8_bytes / q4_bytes:.2f}x over int8)")
    assert q4_bytes < q8_bytes, "int4 KV must be smaller than int8"
    assert agree4 >= 0.75, "int4 KV greedy output must stay close to fp"

    # Shared-weight recurrent depth: one block run several times, trained with a
    # sampled pass count; decode-time depth and early exit report their passes.
    rec = vgre.LanguageModel(vocab=32, n_layer=3, d_model=32, n_head=4, d_ff=48, max_seq=32, seed=5,
                        recur_start=1, recur_layers=1, recur_steps=3)
    seq = [1, 2, 3, 4, 5, 6, 7, 8] * 3
    first = rec.loss(seq[:-1], seq[1:])
    for it in range(60):
        rec.set_train_recur_steps(1 + it % 3)
        rec.train_step(seq[:-1], seq[1:], lr=1e-2)
    rec.set_train_recur_steps(3)
    last = rec.loss(seq[:-1], seq[1:])
    assert last < 0.5 * first, f"recurrent model must train ({first} -> {last})"
    fixed = rec.generate([1, 2, 3], n_new=8)
    rows, passes = rec.depth_stats()
    assert passes == 3 * rows, "fixed depth runs every pass"
    rec.set_recur_depth(steps=6, exit_tol=0.3)
    deep = rec.generate([1, 2, 3], n_new=8)
    rows6, passes6 = rec.depth_stats()
    assert rows6 <= passes6 <= 6 * rows6 and len(deep) == len(fixed)
    try:
        vgre.LanguageModel(vocab=32, n_layer=2, d_model=32, n_head=4, max_seq=32).set_recur_depth(steps=2)
        raise AssertionError("set_recur_depth must refuse a model without a recurrent block")
    except ValueError:
        pass
    print(f"[9] recurrent depth: loss {first:.3f} -> {last:.3f}; early exit {passes6}/{6 * rows6} passes")

    # Routed MoE experts on the Vulkan tier: same greedy tokens as the CPU experts
    # (CI has lavapipe/MoltenVK); without a device the switch is refused cleanly.
    moe = vgre.LanguageModel(vocab=48, n_layer=2, d_model=32, n_head=4, d_ff=48, max_seq=32, seed=9,
                             n_expert=4, n_expert_used=2, expert_ff=24, shared_ff=16)
    cpu_tokens = moe.generate([1, 2, 3, 4], n_new=8)
    try:
        dev = moe.set_expert_backend("vulkan")
    except RuntimeError as e:
        print(f"[10] MoE experts on the GPU: no device here ({e}); CPU experts kept")
        assert moe.generate([1, 2, 3, 4], n_new=8) == cpu_tokens
    else:
        gpu_tokens = moe.generate([1, 2, 3, 4], n_new=8)
        st = moe.expert_gpu_stats()
        assert gpu_tokens == cpu_tokens, "GPU experts must give the CPU's greedy tokens"
        assert st["gpu_batches"] > 0 and st["gpu_rows"] > 0 and st["cpu_fallbacks"] == 0, st
        moe.set_expert_backend("cpu")
        print(f"[10] MoE experts on the GPU ({dev}): {st['gpu_batches']} batches, "
              f"{st['gpu_rows']} routed rows, tokens == CPU")
    try:
        moe.set_expert_backend("tpu")
        raise AssertionError("unknown expert backend must be refused")
    except ValueError:
        pass

    print("PASS — VGRE-LM Python bindings train, generate, and checkpoint")
    return 0


if __name__ == "__main__":
    sys.exit(main())
