"""End-to-end: run real JAX-jitted functions on the VGRE HLO engine.

For each case we (1) lower a jax.jit function to StableHLO, (2) translate +
execute it on VGRE, and (3) assert the result matches jax.jit(f)(*args) computed
by JAX's own CPU backend. Nothing is mocked: real lowering, real translation of
the emitted StableHLO ops, real execution on VGRE.
"""
import sys

import numpy as np

try:
    import jax
    import jax.numpy as jnp
except ImportError:
    print("SKIP: jax not installed")
    sys.exit(0)

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import vgre_jax

jax.config.update("jax_enable_x64", False)

PASS = FAIL = 0


def case(name, f, *args):
    global PASS, FAIL
    # convert leaf arrays to float32, preserving pytree structure (e.g. a params list)
    args = [jax.tree_util.tree_map(lambda v: jnp.asarray(np.asarray(v, np.float32)), a)
            for a in args]
    jit = jax.jit(f)
    ref = np.asarray(jit(*args), dtype=np.float32).ravel()
    try:
        got = vgre_jax.run(jit, *args)
    except Exception as e:
        print(f"  FAIL  {name}: {type(e).__name__}: {e}")
        FAIL += 1
        return
    ok = got.shape == ref.shape and np.allclose(got, ref, rtol=1e-4, atol=1e-4)
    print(f"  {'PASS' if ok else 'FAIL'}  {name}"
          + ("" if ok else f"\n        vgre={got}\n        ref ={ref}"))
    PASS += ok
    FAIL += (not ok)


def int_case(name, f, *args, exact_float=False):
    """Integer inputs as int32 / uint32: the result must equal JAX's exactly (and an integer
    output must come back with JAX's integer dtype) — beyond 2^24, where float32 cannot
    hold them. exact_float: float outputs must be bit-identical too."""
    global PASS, FAIL
    jit = jax.jit(f)
    refs = jax.tree_util.tree_leaves(jit(*args))
    try:
        got = vgre_jax.run_exact(jit, *args)
    except Exception as e:
        print(f"  FAIL  {name}: {type(e).__name__}: {e}")
        FAIL += 1
        return
    ok = len(got) == len(refs)
    for g, r in zip(got, refs):
        r = np.asarray(r).ravel()
        if np.issubdtype(r.dtype, np.integer):
            ok = ok and g.dtype == r.dtype and np.array_equal(g, r)
        elif exact_float:
            ok = ok and g.dtype == r.dtype and np.array_equal(g.view(np.uint32), r.view(np.uint32))
        else:
            ok = ok and np.allclose(g, r, rtol=1e-6, atol=1e-6)
    print(f"  {'PASS' if ok else 'FAIL'}  {name}"
          + ("" if ok else f"\n        vgre={got}\n        ref ={[np.asarray(r).ravel() for r in refs]}"))
    PASS += ok
    FAIL += (not ok)


def main():
    global PASS, FAIL
    print("=== JAX → StableHLO → VGRE HLO (end-to-end vs jax CPU) ===")
    rng = np.random.default_rng(0)
    x = rng.standard_normal((2, 3)).astype(np.float32)
    W = rng.standard_normal((3, 4)).astype(np.float32)
    b = rng.standard_normal((4,)).astype(np.float32)

    case("elementwise add", lambda a, b: a + b, x, x)
    case("mul+sub", lambda a, b: a * b - a, x, x)
    case("matmul", lambda a, b: a @ b, x, W)
    case("dense relu(x@W+b)", lambda a, w, c: jnp.maximum(a @ w + c, 0.0), x, W, b)
    case("affine + tanh", lambda a, w, c: jnp.tanh(a @ w + c), x, W, b)
    case("exp/log/abs", lambda a: jnp.abs(jnp.log(jnp.exp(a) + 2.0)), x)
    case("reduce sum axis1", lambda a: jnp.sum(a, axis=1), x)
    case("reduce max axis0", lambda a: jnp.max(a, axis=0), x)
    case("transpose", lambda a: a.T, x)
    case("reshape", lambda a: a.reshape(3, 2), x)
    case("where(>0)", lambda a: jnp.where(a > 0, a, -a), x)
    case("softmax-ish", lambda a: jnp.exp(a - jnp.max(a, axis=1, keepdims=True)), x)
    case("rsqrt norm", lambda a: a * jax.lax.rsqrt(jnp.sum(a * a, axis=1, keepdims=True) + 1e-6), x)

    # ── real-model ops ───────────────────────────────────────────────────────
    q = rng.standard_normal((2, 4, 8)).astype(np.float32)
    k = rng.standard_normal((2, 4, 8)).astype(np.float32)
    v = rng.standard_normal((2, 4, 8)).astype(np.float32)
    img = rng.standard_normal((1, 2, 7, 7)).astype(np.float32)
    ker = rng.standard_normal((3, 2, 3, 3)).astype(np.float32)
    tbl = rng.standard_normal((10, 5)).astype(np.float32)
    ids = np.array([2, 7, 1, 9], np.int32)

    case("batched matmul", lambda a, b: jnp.einsum("bij,bjk->bik", a, b),
         rng.standard_normal((3, 2, 5)).astype(np.float32),
         rng.standard_normal((3, 5, 4)).astype(np.float32))
    case("self-attention", lambda Q, K, V: jax.nn.softmax(
        (Q @ K.transpose(0, 2, 1)) / np.float32(np.sqrt(8.0)), axis=-1) @ V, q, k, v)
    case("softmax(nn)", lambda a: jax.nn.softmax(a, axis=-1), x)
    case("sigmoid(nn)", lambda a: jax.nn.sigmoid(a), x)
    case("layernorm", lambda a: (a - a.mean(-1, keepdims=True))
         / jnp.sqrt(a.var(-1, keepdims=True) + 1e-5), x)
    x4 = rng.standard_normal((2, 4)).astype(np.float32)
    vec3 = rng.standard_normal((3,)).astype(np.float32)
    case("concatenate", lambda a, b: jnp.concatenate([a, b], axis=1), x, x4)
    case("slice", lambda a: a[:, 1:3], x)
    case("pad", lambda a: jnp.pad(a, ((1, 0), (0, 2))), x)
    case("matvec", lambda a, v: a @ v, x, vec3)
    case("dot 1D", lambda a, b: a @ b, b, b)
    case("sqrt|x|", lambda a: jnp.sqrt(jnp.abs(a)), x)
    case("conv2d SAME", lambda im, kr: jax.lax.conv_general_dilated(
        im, kr, (1, 1), "SAME", dimension_numbers=("NCHW", "OIHW", "NCHW")), img, ker)
    case("conv2d VALID s2", lambda im, kr: jax.lax.conv_general_dilated(
        im, kr, (2, 2), "VALID", dimension_numbers=("NCHW", "OIHW", "NCHW")), img, ker)
    case("conv2d grouped", lambda im, kr: jax.lax.conv_general_dilated(
        im, kr, (1, 1), "SAME", feature_group_count=2,
        dimension_numbers=("NCHW", "OIHW", "NCHW")),
        rng.standard_normal((1, 4, 5, 5)).astype(np.float32),
        rng.standard_normal((4, 2, 3, 3)).astype(np.float32))
    case("maxpool2d", lambda im: jax.lax.reduce_window(
        im, -jnp.inf, jax.lax.max, (1, 1, 2, 2), (1, 1, 2, 2), "VALID"), img)
    case("avgpool2d", lambda im: jax.lax.reduce_window(
        im, 0.0, jax.lax.add, (1, 1, 2, 2), (1, 1, 2, 2), "VALID") / 4.0, img)
    case("embedding gather", lambda t, i: t[i.astype(jnp.int32)], tbl, ids.astype(np.float32))
    case("2-layer MLP", lambda a, w1, b1, w2, b2: jax.nn.sigmoid(
        jnp.maximum(a @ w1 + b1, 0.0) @ w2 + b2),
        x, W, b, rng.standard_normal((4, 2)).astype(np.float32),
        rng.standard_normal((2,)).astype(np.float32))

    # ── control flow (while / dynamic-slice / scan) ──────────────────────────
    seq = rng.standard_normal((6,)).astype(np.float32)
    case("scan cumsum", lambda xs: jax.lax.scan(lambda c, v: (c + v, c + v),
         np.float32(0), xs)[1], seq)
    case("scan final carry", lambda xs: jax.lax.scan(lambda c, v: (c * 0.9 + v, c),
         np.float32(0), xs)[0], seq)
    case("fori_loop sum", lambda s: jax.lax.fori_loop(
        0, 6, lambda i, acc: acc + s[i], np.float32(0)), seq)
    case("while_loop", lambda s: jax.lax.while_loop(
        lambda st: st[0] < 5, lambda st: (st[0] + 1, st[1] + s[st[0]]),
        (0, np.float32(0)))[1], seq)

    # a hand-written LSTM cell rolled over time with lax.scan (real recurrence)
    def lstm_seq(xs, Wi, Wh, bvec):
        def step(carry, xt):
            h, c = carry
            z = xt @ Wi + h @ Wh + bvec
            i, f, g, o = jnp.split(z, 4, axis=-1)
            i, f, o = jax.nn.sigmoid(i), jax.nn.sigmoid(f), jax.nn.sigmoid(o)
            c = f * c + i * jnp.tanh(g)
            h = o * jnp.tanh(c)
            return (h, c), h
        h0 = jnp.zeros((xs.shape[0], 4)); c0 = jnp.zeros((xs.shape[0], 4))
        (hN, _), _ = jax.lax.scan(step, (h0, c0), xs.transpose(1, 0, 2))
        return hN
    xs = rng.standard_normal((2, 5, 3)).astype(np.float32)
    Wi = rng.standard_normal((3, 16)).astype(np.float32)
    Wh = rng.standard_normal((4, 16)).astype(np.float32)
    bv = rng.standard_normal((16,)).astype(np.float32)
    case("lstm cell via scan", lstm_seq, xs, Wi, Wh, bv)

    # ── sort / top-k / argmax (generation & sampling) ────────────────────────
    s2 = rng.standard_normal((3, 6)).astype(np.float32)
    case("sort ascending", lambda a: jnp.sort(a, -1), s2)
    case("argsort", lambda a: jnp.argsort(a, -1).astype(jnp.float32), s2)
    case("top_k values", lambda a: jax.lax.top_k(a, 3)[0], s2)
    case("top_k indices", lambda a: jax.lax.top_k(a, 3)[1].astype(jnp.float32), s2)
    case("argmax (greedy decode)", lambda a: jnp.argmax(a, -1).astype(jnp.float32), s2)
    case("argmin", lambda a: jnp.argmin(a, -1).astype(jnp.float32), s2)
    case("logical and>0", lambda a, b: jnp.logical_and(a > 0, b > 0).astype(jnp.float32), s2, s2)

    # ── scaled models: a GPT transformer block (causal) and a ResNet block ───
    def gpt_block(z, Wq, Wk, Wv, Wo, Wf1, Wf2):
        B, T, D = z.shape; H = 2; dh = D // H
        def ln(u):
            m = u.mean(-1, keepdims=True); v = u.var(-1, keepdims=True)
            return (u - m) / jnp.sqrt(v + 1e-5)
        hn = ln(z)
        q = (hn @ Wq).reshape(B, T, H, dh).transpose(0, 2, 1, 3)
        k = (hn @ Wk).reshape(B, T, H, dh).transpose(0, 2, 1, 3)
        v = (hn @ Wv).reshape(B, T, H, dh).transpose(0, 2, 1, 3)
        s = (q @ k.transpose(0, 1, 3, 2)) / np.float32(np.sqrt(dh))
        mask = jnp.tril(jnp.ones((T, T)))
        s = jnp.where(mask[None, None] > 0, s, np.float32(-1e9))
        o = (jax.nn.softmax(s, -1) @ v).transpose(0, 2, 1, 3).reshape(B, T, D) @ Wo
        z = z + o
        return z + jax.nn.gelu(ln(z) @ Wf1) @ Wf2
    D = 8
    gpt_args = [rng.standard_normal((2, 4, D)).astype(np.float32)] + \
        [rng.standard_normal((D, D)).astype(np.float32) for _ in range(4)] + \
        [rng.standard_normal((D, 16)).astype(np.float32), rng.standard_normal((16, D)).astype(np.float32)]
    case("GPT block (causal attention)", gpt_block, *gpt_args)

    def resnet_block(z, w1, w2, g1, b1, g2, b2):
        def bn(u, g, bb):
            m = u.mean((0, 2, 3), keepdims=True); v = u.var((0, 2, 3), keepdims=True)
            return (u - m) / jnp.sqrt(v + 1e-5) * g.reshape(1, -1, 1, 1) + bb.reshape(1, -1, 1, 1)
        def cv(u, w):
            return jax.lax.conv_general_dilated(u, w, (1, 1), "SAME",
                                                dimension_numbers=("NCHW", "OIHW", "NCHW"))
        h = jax.nn.relu(bn(cv(z, w1), g1, b1))
        return jax.nn.relu(z + bn(cv(h, w2), g2, b2))
    C = 4
    rn_args = [rng.standard_normal((2, C, 8, 8)).astype(np.float32),
               rng.standard_normal((C, C, 3, 3)).astype(np.float32),
               rng.standard_normal((C, C, 3, 3)).astype(np.float32)] + \
        [rng.standard_normal((C,)).astype(np.float32) for _ in range(4)]
    case("ResNet block (conv-bn-residual)", resnet_block, *rn_args)

    # ── scatter (.at[].set/add) + KV-cache + autoregressive generation ───────
    grid = rng.standard_normal((2, 5)).astype(np.float32)
    col = rng.standard_normal((2,)).astype(np.float32)
    case("scatter .at[:,2].set", lambda a, v: a.at[:, 2].set(v), grid, col)
    case("scatter .at[:,2].add", lambda a, v: a.at[:, 2].add(v), grid, col)
    case("KV-cache dynamic_update_slice",
         lambda c, u: jax.lax.dynamic_update_slice(c, u, (0, 0, 3, 0)),
         rng.standard_normal((1, 2, 6, 4)).astype(np.float32),
         rng.standard_normal((1, 2, 1, 4)).astype(np.float32))

    # a real small GPT doing greedy autoregressive decoding (grow-by-concat)
    Vv, Dd, Hh = 16, 8, 2
    dh2 = Dd // Hh
    Wemb = jnp.asarray(rng.standard_normal((Vv, Dd)).astype(np.float32))
    Wpos = jnp.asarray(rng.standard_normal((16, Dd)).astype(np.float32))
    Wqk = [jnp.asarray(rng.standard_normal((Dd, Dd)).astype(np.float32)) for _ in range(4)]
    Wff = [jnp.asarray(rng.standard_normal((Dd, 16)).astype(np.float32)),
           jnp.asarray(rng.standard_normal((16, Dd)).astype(np.float32))]

    def _ln(z):
        m = z.mean(-1, keepdims=True); v = z.var(-1, keepdims=True)
        return (z - m) / jnp.sqrt(v + 1e-5)

    def _logits(tokens):
        B, Tt = tokens.shape
        h = Wemb[tokens.astype(jnp.int32)] + Wpos[:Tt]
        hn = _ln(h)
        q = (hn @ Wqk[0]).reshape(B, Tt, Hh, dh2).transpose(0, 2, 1, 3)
        k = (hn @ Wqk[1]).reshape(B, Tt, Hh, dh2).transpose(0, 2, 1, 3)
        v = (hn @ Wqk[2]).reshape(B, Tt, Hh, dh2).transpose(0, 2, 1, 3)
        s = (q @ k.transpose(0, 1, 3, 2)) / np.float32(np.sqrt(dh2))
        mask = jnp.tril(jnp.ones((Tt, Tt)))
        s = jnp.where(mask[None, None] > 0, s, np.float32(-1e9))
        o = (jax.nn.softmax(s, -1) @ v).transpose(0, 2, 1, 3).reshape(B, Tt, Dd) @ Wqk[3]
        h = h + o
        h = h + jax.nn.gelu(_ln(h) @ Wff[0]) @ Wff[1]
        return _ln(h) @ Wemb.T

    def generate(prompt, n_new):
        toks = prompt
        for _ in range(n_new):
            nxt = jnp.argmax(_logits(toks)[:, -1, :], -1).astype(jnp.float32)
            toks = jnp.concatenate([toks, nxt[:, None]], axis=1)
        return toks
    prompt = jnp.asarray(rng.integers(1, Vv, size=(2, 3)).astype(np.float32))
    case("GPT greedy autoregressive (6 tokens)", lambda p: generate(p, 6), prompt)

    # ── training: gradients, optimizer step, and a real SGD loop ─────────────
    P = [jnp.asarray(rng.standard_normal(s).astype(np.float32)) for s in [(4, 8), (8,), (8, 3), (3,)]]
    Xtr = jnp.asarray(rng.standard_normal((10, 4)).astype(np.float32))
    Ytr = jnp.asarray(np.eye(3)[rng.integers(0, 3, 10)].astype(np.float32))

    def xent(params, x, y):
        W1, b1, W2, b2 = params
        h = jnp.maximum(x @ W1 + b1, 0.0)
        logits = h @ W2 + b2
        logp = logits - jax.nn.logsumexp(logits, -1, keepdims=True)
        return -jnp.mean(jnp.sum(y * logp, -1))

    case("cross-entropy loss", lambda p, x, y: xent(p, x, y).reshape(1), P, Xtr, Ytr)
    case("dW1 gradient (backprop)", lambda p, x, y: jax.grad(xent)(p, x, y)[0], P, Xtr, Ytr)
    case("dW2 gradient (backprop)", lambda p, x, y: jax.grad(xent)(p, x, y)[2], P, Xtr, Ytr)

    # multi-output: one SGD step returns the whole updated parameter set
    def sgd_step(params, x, y):
        g = jax.grad(xent)(params, x, y)
        return [p - 0.3 * gg for p, gg in zip(params, g)]
    jit_step = jax.jit(sgd_step)
    ref_leaves = [np.asarray(v, np.float32).ravel() for v in jax.tree_util.tree_leaves(jit_step(P, Xtr, Ytr))]
    got_leaves = vgre_jax.run_multi(jit_step, P, Xtr, Ytr)
    ok = len(got_leaves) == len(ref_leaves) and all(
        np.allclose(g, r, rtol=1e-3, atol=1e-3) for g, r in zip(got_leaves, ref_leaves))
    print(f"  {'PASS' if ok else 'FAIL'}  SGD step (multi-output, 4 updated params)")
    PASS += ok; FAIL += (not ok)

    # a 5-step training loop on VGRE: loss must decrease and match jax
    shapes = [(4, 8), (8,), (8, 3), (3,)]
    vp = [np.asarray(p, np.float32) for p in P]
    losses = []
    for _ in range(5):
        losses.append(float(np.asarray(jax.jit(xent)(tuple(jnp.asarray(q) for q in vp), Xtr, Ytr))))
        flat = vgre_jax.run_multi(jit_step, tuple(jnp.asarray(q) for q in vp), Xtr, Ytr)
        vp = [flat[i].reshape(shapes[i]) for i in range(4)]
    decreasing = all(losses[i] > losses[i + 1] for i in range(len(losses) - 1))
    print(f"  {'PASS' if decreasing else 'FAIL'}  training loop loss decreases "
          f"({losses[0]:.3f} -> {losses[-1]:.3f})")
    PASS += decreasing; FAIL += (not decreasing)

    # ── int8 quantized inference ─────────────────────────────────────────────
    def _q(v, s):
        return jnp.clip(jnp.round(v / s), -127, 127)
    qx = rng.standard_normal((5, 8)).astype(np.float32)
    qw = rng.standard_normal((8, 4)).astype(np.float32)
    qb = rng.standard_normal((4,)).astype(np.float32)
    case("round_nearest_even", lambda a: jnp.round(a * 4) / 4, qx)
    case("float % (remainder)", lambda a, w: jnp.fmod(a * 7.0, w[:2, :3] + 3.0), x, W)
    case("quantized matmul (fake-quant int8)",
         lambda x, w: (_q(x, 0.05) @ _q(w, 0.05)) * (0.05 * 0.05), qx, qw)

    def i8_dot(x, w):
        xq = jnp.clip(jnp.round(x * 32), -127, 127).astype(jnp.int8)
        wq = jnp.clip(jnp.round(w * 32), -127, 127).astype(jnp.int8)
        acc = jax.lax.dot_general(xq, wq, (((1,), (0,)), ((), ())),
                                  preferred_element_type=jnp.int32)
        return acc.astype(jnp.float32) / (32.0 * 32.0)
    case("int8 dot_general (int32 accum)", i8_dot, qx, qw)
    case("quantized MLP layer + relu",
         lambda x, w, b: jnp.maximum((_q(x, 0.04) @ _q(w, 0.03)) * (0.04 * 0.03) + b, 0.0),
         qx, qw, qb)

    # ── exact integer programs (int32 values past 2^24) ─────────────────────────
    big = np.array([16777217, -16777219, 2147483647, -2147483648, 123456789, -7, 0, 99999999], np.int32)
    small = np.array([3, -5, 1, -1, 7, 2, 0, 11], np.int32)
    int_case("int32 add / sub / mul (wrap)", lambda i, j: (i + j) * 3 - j, big, small)
    int_case("int32 max / min / abs / where", lambda i, j: jnp.where(i > j, jnp.maximum(i, j), jnp.abs(jnp.minimum(i, j))),
             big, small)
    int_case("int32 sum / max reduction", lambda i: (jnp.sum(i), jnp.max(i)), big)
    int_case("position ids: arange + offset", lambda i: jnp.arange(8, dtype=jnp.int32) * 16777216 + i, small)
    int_case("int32 -> float32 and back (truncation)", lambda i, x: ((x * 10.0).astype(jnp.int32), i.astype(jnp.float32) * 0.5),
             small, np.array([0.55, -0.55, 1.99, -1.99, 1e10, -1e10, 0.0, 2.5], np.float32))
    int_case("bool -> int32 count", lambda i, j: jnp.sum((i > j).astype(jnp.int32)), big, small)

    def int_loop(i):   # an int32 loop counter and an int32 accumulator carried through a While
        def body(k, acc):
            return acc * 3 + i * k
        return jax.lax.fori_loop(0, 5, body, i)
    int_case("fori_loop with int32 counter and accumulator", int_loop, big)

    def collatz_steps(n):   # a data-dependent while_loop on int32 values (% and // too)
        def cond(s):
            return s[0] != 1
        def body(s):
            x, c = s
            return jnp.where(x % 2 == 0, x // 2, 3 * x + 1), c + 1
        return jax.lax.while_loop(cond, body, (n, jnp.int32(0)))[1]
    int_case("int32 bitwise & | ^ ~", lambda i, j: ((i & j) ^ (i | 255), ~i), big, small)
    for n in (27, 97, 871):
        int_case(f"while_loop collatz steps of {n} (int32)", collatz_steps, np.int32(n))
    int_case("int32 % and // (negative operands)", lambda i, j: (i % j, i // j),
             np.array([7, -7, 7, -7, 16777219, -16777219, 0, 5], np.int32),
             np.array([3, 3, -3, -3, 10, 10, 4, -2], np.int32))

    # unsigned integers, shifts and bit reinterpretation: the threefry PRNG behind jax.random
    u = np.array([0, 1, 0x80000000, 0xFFFFFFFF, 0x12345678, 3000000000], dtype=np.uint32)
    sh = np.array([0, 1, 31, 32, 4, 40], dtype=np.uint32)
    int_case("uint32 << >> (logical, arithmetic on int32) incl. amounts >= 32",
             lambda a, s: (a << s, a >> s, a.astype(jnp.int32) >> s.astype(jnp.int32), a + a * a), u, sh)
    int_case("uint32 max / min / // / % / compare",
             lambda a, s: (jnp.maximum(a, s), jnp.minimum(a, s), a // (s + 1), a % (s + 1), (a > s).astype(jnp.uint32)), u, sh)
    int_case("float32 <-> uint32 bitcast", lambda x: (jax.lax.bitcast_convert_type(x, jnp.uint32),
                                                      jax.lax.bitcast_convert_type(jax.lax.bitcast_convert_type(x, jnp.uint32) | 1,
                                                                                   jnp.float32)),
             np.array([1.0, -2.5, 0.0, 3.4e38], np.float32), exact_float=True)
    key = jax.random.PRNGKey(1234)
    int_case("jax.random.bits (threefry, exact)", lambda k: jax.random.bits(k, (64,)), key)
    int_case("jax.random.randint (exact)", lambda k: jax.random.randint(k, (64,), -1000, 1000), key)
    int_case("jax.random.uniform (bit-identical)", lambda k: jax.random.uniform(k, (64,)), key, exact_float=True)
    int_case("jax.random.split + uniform (bit-identical)",
             lambda k: jax.random.uniform(jax.random.split(k)[1], (16,)), key, exact_float=True)
    int_case("jax.random.normal (erf_inv, within 1e-6)", lambda k: jax.random.normal(k, (64,)), key)
    # exact integers through Sort and variadic Reduce (argmax / argmin index pairs)
    keys = np.array([16777217, 16777216, -16777219, 2147483647, -2147483648, 16777218, 7, 16777217], np.int32)
    vals = np.array([0.5, 3.0, -1.0, 3.0, 2.0, 0.1, 9.0, -4.0], np.float32)
    int_case("int32 sort / argsort past 2^24", lambda i: (jnp.sort(i), jnp.argsort(i)), keys)
    int_case("int32 argmax / argmin (variadic reduce)", lambda i: (jnp.argmax(i), jnp.argmin(i),
                                                                  jnp.argmax(i.reshape(2, 4), axis=1)), keys)
    int_case("float argmax -> int32 index", lambda x: jnp.argmax(x), vals)
    int_case("sort float keys carrying an int32 payload", lambda x, i: jax.lax.sort((x, i), num_keys=1), vals, keys)
    int_case("int32 top_k", lambda i: jax.lax.top_k(i, 3), keys)
    int_case("uint32 sort", lambda a: jnp.sort(a), u)
    # 8 / 16-bit integers: wrap at their width, saturate from float, bitcast between widths
    i8 = np.array([127, -128, 100, -1, 0, 55, -77, 3], np.int8)
    j8 = np.array([1, -1, 100, -128, 7, 2, -3, 127], np.int8)
    u8 = np.array([255, 0, 200, 128, 1, 17, 99, 250], np.uint8)
    i16 = np.array([32767, -32768, 1000, -1, 0, 300, -30000, 12345], np.int16)
    u16 = np.array([65535, 0, 40000, 1, 2, 300, 65000, 7], np.uint16)
    fq = np.array([1.5, -300.7, 1e9, -1e9, np.nan, 127.9, -128.9, 0.4], np.float32)
    int_case("int8 + * - // % (wrap)", lambda a, b: (a + b, a * b, a - b, a // jnp.where(b == 0, 1, b),
                                                     a % jnp.where(b == 0, 1, b)), i8, j8)
    int_case("uint8 arith / max / compare / shifts", lambda a: (a + a, a * 3, jnp.maximum(a, 128),
                                                                (a > 100).astype(jnp.uint8), a >> 3, a << 2), u8)
    int_case("int16 / uint16 arith and reductions", lambda a, b: (a * a, a + 1, b * b, b >> 4, jnp.sum(a), jnp.max(b)),
             i16, u16)
    int_case("float -> int8 / uint8 / int16 / uint16 (saturating)",
             lambda x: (x.astype(jnp.int8), x.astype(jnp.uint8), x.astype(jnp.int16), x.astype(jnp.uint16)), fq)
    int_case("int8 <-> uint8, int16 <-> uint16 bitcast",
             lambda a: (jax.lax.bitcast_convert_type(a, jnp.uint8),
                        jax.lax.bitcast_convert_type(a.astype(jnp.int16), jnp.uint16)), i8)
    int_case("uint8 sort / argmax", lambda a: (jnp.sort(a), jnp.argmax(a)), u8)
    print(f"\n{PASS} / {PASS + FAIL} passed")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
