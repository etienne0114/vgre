#!/usr/bin/env python3
"""Regenerate the tiny Kimi Linear fixtures used by tests/xla/test_kimi_linear_loader.cpp.

    .venv/bin/python tests/data/kimi_linear_tiny/make_fixture.py REF_DIR [kind ...]
    (needs torch, transformers, safetensors, gguf)

The reference is Moonshot's own remote code for KimiLinearForCausalLM: REF_DIR holds
modeling_kimi.py and configuration_kimi.py from the Hugging Face repo
moonshotai/Kimi-Linear-48B-A3B-Instruct (fetch and read them yourself; this script
does not download code). That code imports flash-linear-attention
(fla) Triton kernels and einops; they are replaced here by the reference PyTorch
definitions those kernels implement:

* fused_recurrent_kda / chunk_kda → fla's naive_recurrent_kda (fla/ops/kda/naive.py),
  with q and k L2-normalized (x / sqrt(Σx² + 1e-6)) as use_qk_l2norm_in_kernel does;
* fused_kda_gate → fla's naive_kda_gate: g = -exp(A_log)·softplus(g + dt_bias);
* ShortConvolution → depthwise causal Conv1d (no bias) + SiLU;
* FusedRMSNormGated(activation='sigmoid') → RMSNorm(x)·w·σ(g);
* einops.rearrange → the reshapes the modeling file uses.

Two deliberate adjustments to the remote code, both documented:

* KimiMoEGate adds e_score_correction_bias to the scores *in place*, so the gate
  weights it then gathers include the bias. vLLM and llama.cpp (and DeepSeek-V3, whose
  router Kimi copies) use the bias only to select experts and weight them with the
  unbiased scores; the reference is patched to that.
* KimiLinearModel.forward is wrapped in transformers-4.x decorators that transformers
  5 no longer exports; the fixture runs the official decoder layers in the same loop
  (embed → layers with a causal mask → norm → lm_head) instead. The 4.x list form of
  _tied_weights_keys is restated in the 5.x {target: source} form.

Fixtures (logits of IDS saved to ref_logits.f32):

* kimi_linear — KDA layers 1, 2, 4 and a NoPE latent-attention layer 3; a dense
  first layer, then grouped sigmoid MoE (8 experts, top 2, 2 groups of which 1 is
  eligible) with a shared expert and routed scale 2.446; untied head. Safetensors and a
  GGUF laid out as llama.cpp's KimiLinearModel converter writes it (A as -exp(A_log),
  dt_bias as ssm_dt.bias, kv_b split into k_b/v_b, stacked experts).
* kimi_linear_softmax — 3 KDA heads of 8 channels (KDA width ≠ hidden size), two
  latent-attention layers with a query width ≠ the KDA width, softmax routing without
  renormalization, MoE on every second layer (moe_layer_freq 2), tied embeddings.
  Safetensors only (llama.cpp's Kimi graph always uses sigmoid-renormalized routing).

Parameters are randomized beyond the default initialization (norm gains, dt bias,
A_log, conv taps, router bias) so every tensor matters.
"""
import importlib
import math
import os
import sys
import tempfile
import types

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

HERE = os.path.dirname(os.path.abspath(__file__))
IDS = [1, 45, 99, 17, 200, 3, 128, 64, 7, 250, 11, 90, 33, 160, 5, 42]


# ── fla / einops reference stand-ins ────────────────────────────────────────
def naive_recurrent_kda(q, k, v, g, beta, scale=None, initial_state=None, output_final_state=False):
    """fla/ops/kda/naive.py naive_recurrent_kda (verbatim recurrence)."""
    dtype = v.dtype
    B, T, H, K, HV, V = *q.shape, v.shape[2], v.shape[-1]
    G = HV // H
    if scale is None:
        scale = K ** -0.5
    q, k, v, g, beta = map(lambda x: x.to(torch.float), [q, k, v, g, beta])
    q = q.repeat_interleave(G, dim=2) * scale
    k = k.repeat_interleave(G, dim=2)
    S = k.new_zeros(B, HV, K, V).to(q)
    if initial_state is not None:
        S += initial_state
    o = torch.zeros_like(v)
    for i in range(0, T):
        q_i, k_i, v_i, g_i, b_i = q[:, i], k[:, i], v[:, i], g[:, i], beta[:, i]
        S = S * g_i[..., None].exp()
        S = S + torch.einsum('b h k, b h v -> b h k v', b_i[..., None] * k_i, v_i - (k_i[..., None] * S).sum(-2))
        o[:, i] = torch.einsum('b h k, b h k v -> b h v', q_i, S)
    if not output_final_state:
        S = None
    return o.to(dtype), S


def _l2(x):
    return x / torch.sqrt((x.float() * x.float()).sum(-1, keepdim=True) + 1e-6)


def fused_recurrent_kda(q, k, v, g, beta, scale=None, initial_state=None, output_final_state=False,
                        use_qk_l2norm_in_kernel=False, cu_seqlens=None, **_):
    assert cu_seqlens is None
    if use_qk_l2norm_in_kernel:
        q, k = _l2(q), _l2(k)
    return naive_recurrent_kda(q, k, v, g, beta, scale, initial_state, output_final_state)


def fused_kda_gate(g, A_log, head_dim, g_bias=None, **_):
    """fla/ops/kda/gate.py naive_kda_gate on g reshaped to [..., H, head_dim]."""
    g = g.view(*g.shape[:-1], -1, head_dim).float()
    H = g.shape[-2]
    if g_bias is not None:
        g = g + g_bias.view(H, -1)
    g = F.softplus(g)
    g = A_log.view(H, 1).float().exp() * g
    return -g


class ShortConvolution(nn.Conv1d):
    def __init__(self, hidden_size, kernel_size, bias=False, activation='silu', **_):
        super().__init__(hidden_size, hidden_size, kernel_size, groups=hidden_size, padding=kernel_size - 1, bias=bias)
        self.activation = activation

    def forward(self, x, cache=None, output_final_state=False, cu_seqlens=None, **_):
        assert cache is None and cu_seqlens is None
        T = x.shape[1]
        y = F.conv1d(x.transpose(1, 2), self.weight, self.bias, padding=self.kernel_size[0] - 1,
                     groups=self.in_channels)[..., :T].transpose(1, 2)
        if self.activation in ("silu", "swish"):
            y = F.silu(y)
        return y, None


class FusedRMSNormGated(nn.Module):
    def __init__(self, hidden_size, eps=1e-5, activation='swish', **_):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps, self.activation = eps, activation

    def forward(self, x, g):
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight.float()
        gf = g.float()
        y = y * (torch.sigmoid(gf) if self.activation == "sigmoid" else F.silu(gf))
        return y.to(x.dtype)


def _rearrange(x, pattern, **kw):
    if pattern == "b s ... -> (b s) ...":
        return x.reshape(-1, *x.shape[2:])
    if pattern == "... (h d) -> ... h d":
        return x.reshape(*x.shape[:-1], -1, kw["d"])
    if pattern == "b t h d -> b t (h d)":
        return x.reshape(*x.shape[:2], -1)
    raise NotImplementedError(pattern)


def _install_stubs():
    def mod(name, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        sys.modules[name] = m
        return m
    try:
        import einops  # noqa: F401
    except ImportError:
        mod("einops", rearrange=_rearrange, repeat=lambda *a, **k: (_ for _ in ()).throw(NotImplementedError()))
    mod("fla")
    mod("fla.modules", FusedRMSNormGated=FusedRMSNormGated, ShortConvolution=ShortConvolution)
    mod("fla.ops")
    mod("fla.ops.kda", chunk_kda=fused_recurrent_kda, fused_recurrent_kda=fused_recurrent_kda)
    mod("fla.ops.kda.gate", fused_kda_gate=fused_kda_gate)
    mod("fla.ops.utils")
    mod("fla.ops.utils.index", prepare_cu_seqlens_from_mask=None, prepare_lens_from_mask=None)
    mod("fla.utils", tensor_cache=lambda f: f)
    import transformers.utils.generic as gen
    if not hasattr(gen, "OutputRecorder"):
        gen.OutputRecorder = lambda *a, **k: None
    if not hasattr(gen, "check_model_inputs"):
        gen.check_model_inputs = lambda f: f


def load_reference(ref_dir):
    """Import Moonshot's modeling/configuration files (from ref_dir) as a package."""
    _install_stubs()
    pkg = os.path.join(tempfile.mkdtemp(prefix="kimi_ref_"), "kimi_ref")
    os.makedirs(pkg)
    for name in ("modeling_kimi.py", "configuration_kimi.py"):
        with open(os.path.join(ref_dir, name), encoding="utf-8") as f:
            src = f.read()
        if name == "modeling_kimi.py":
            old = "scores_for_choice += self.e_score_correction_bias.unsqueeze(0)"
            assert old in src, "KimiMoEGate changed upstream; re-check the bias handling"
            src = src.replace(old, "scores_for_choice = scores_for_choice + self.e_score_correction_bias.unsqueeze(0)")
        with open(os.path.join(pkg, name), "w", encoding="utf-8") as f:
            f.write(src)
    open(os.path.join(pkg, "__init__.py"), "w").close()
    sys.path.insert(0, os.path.dirname(pkg))
    modeling = importlib.import_module("kimi_ref.modeling_kimi")
    # transformers 5 expects tied weights as {target: source}, not the 4.x list.
    modeling.KimiLinearForCausalLM._tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}
    return modeling, importlib.import_module("kimi_ref.configuration_kimi")


def build(kind, KimiLinearConfig):
    common = dict(vocab_size=256, hidden_size=32, rms_norm_eps=1e-5, max_position_embeddings=128,
                  hidden_act="silu", pad_token_id=0, mla_use_nope=True, q_lora_rank=None,
                  use_grouped_topk=True)
    if kind == "kimi_linear":
        return KimiLinearConfig(**common, num_hidden_layers=4, intermediate_size=48, num_attention_heads=4,
                                num_key_value_heads=4, kv_lora_rank=16, qk_nope_head_dim=8, qk_rope_head_dim=4,
                                v_head_dim=8,
                                linear_attn_config={"kda_layers": [1, 2, 4], "full_attn_layers": [3], "head_dim": 8,
                                                    "num_heads": 4, "short_conv_kernel_size": 4},
                                num_experts=8, num_experts_per_token=2, moe_intermediate_size=16,
                                num_shared_experts=1, first_k_dense_replace=1, moe_layer_freq=1,
                                moe_renormalize=True, moe_router_activation_func="sigmoid",
                                routed_scaling_factor=2.446, num_expert_group=2, topk_group=1,
                                tie_word_embeddings=False)
    return KimiLinearConfig(**common, num_hidden_layers=5, intermediate_size=40, num_attention_heads=2,
                            num_key_value_heads=2, kv_lora_rank=12, qk_nope_head_dim=6, qk_rope_head_dim=4,
                            v_head_dim=10,
                            linear_attn_config={"kda_layers": [1, 3, 4], "full_attn_layers": [2, 5], "head_dim": 8,
                                                "num_heads": 3, "short_conv_kernel_size": 3},
                            num_experts=6, num_experts_per_token=3, moe_intermediate_size=12,
                            num_shared_experts=2, first_k_dense_replace=1, moe_layer_freq=2,
                            moe_renormalize=False, moe_router_activation_func="softmax",
                            routed_scaling_factor=1.5, num_expert_group=1, topk_group=1,
                            tie_word_embeddings=True)


def randomize(model):
    g = torch.Generator().manual_seed(7)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if ("norm" in name or "layernorm" in name) and name.endswith("weight"):
                p.copy_(1.0 + 0.2 * torch.randn(p.shape, generator=g))
            elif name.endswith("dt_bias"):
                p.copy_(torch.rand(p.shape, generator=g) * 2.0 - 1.0)
            elif name.endswith("A_log"):
                p.copy_(torch.rand(p.shape, generator=g) * 1.5 - 0.5)
            elif name.endswith("e_score_correction_bias"):
                p.copy_(0.3 * torch.randn(p.shape, generator=g))
            elif "conv1d" in name:
                p.copy_(0.3 * torch.randn(p.shape, generator=g))
            elif p.dim() >= 2:
                p.copy_(0.15 * torch.randn(p.shape, generator=g))


def reference_logits(model, ids):
    """KimiLinearModel.forward's loop over the official decoder layers (no cache)."""
    inner = model.model
    h = inner.embed_tokens(ids)
    T = ids.shape[1]
    mask = torch.full((T, T), float("-inf")).triu(1)[None, None]
    for layer in inner.layers:
        h = layer(h, attention_mask=None if layer.is_linear_attn else mask, use_cache=False)
        if isinstance(h, tuple):
            h = h[0]
    return model.lm_head(inner.norm(h))


def write_gguf(path, cfg, state):
    """Mirror llama.cpp's KimiLinearModel converter (conversion/kimi_linear.py)."""
    import gguf
    w = gguf.GGUFWriter(path, "kimi-linear")
    L, D, H = cfg.num_hidden_layers, cfg.hidden_size, cfg.num_attention_heads
    lin = cfg.linear_attn_config
    w.add_context_length(cfg.max_position_embeddings)
    w.add_embedding_length(D)
    w.add_block_count(L)
    w.add_feed_forward_length(cfg.intermediate_size)
    w.add_head_count(H)
    w.add_head_count_kv([H if l + 1 in lin["full_attn_layers"] else 0 for l in range(L)])
    w.add_layer_norm_rms_eps(cfg.rms_norm_eps)
    w.add_rope_freq_base(cfg.rope_theta)
    w.add_expert_count(cfg.num_experts)
    w.add_expert_used_count(cfg.num_experts_per_token)
    w.add_expert_group_count(cfg.num_expert_group)
    w.add_expert_group_used_count(cfg.topk_group)
    w.add_expert_gating_func(gguf.ExpertGatingFuncType.SIGMOID)
    w.add_vocab_size(cfg.vocab_size)
    w.add_ssm_conv_kernel(lin["short_conv_kernel_size"])
    w.add_uint32("kimi-linear.kda.head_dim", lin["head_dim"])
    w.add_kv_lora_rank(cfg.kv_lora_rank)
    w.add_rope_dimension_count(cfg.qk_rope_head_dim)
    w.add_key_length(cfg.kv_lora_rank + cfg.qk_rope_head_dim)
    w.add_key_length_mla(cfg.qk_nope_head_dim + cfg.qk_rope_head_dim)
    w.add_value_length_mla(cfg.v_head_dim)
    w.add_expert_feed_forward_length(cfg.moe_intermediate_size)
    w.add_expert_shared_count(cfg.num_shared_experts)
    w.add_leading_dense_block_count(cfg.first_k_dense_replace)
    w.add_expert_weights_scale(cfg.routed_scaling_factor)
    w.add_tokenizer_model("gpt2")
    w.add_token_list([f"<t{i}>".encode() for i in range(cfg.vocab_size)])
    top = {"model.embed_tokens.weight": "token_embd.weight", "model.norm.weight": "output_norm.weight",
           "lm_head.weight": "output.weight"}
    layer = {"input_layernorm.weight": "attn_norm.weight", "post_attention_layernorm.weight": "ffn_norm.weight",
             "self_attn.q_proj.weight": "attn_q.weight", "self_attn.k_proj.weight": "attn_k.weight",
             "self_attn.v_proj.weight": "attn_v.weight", "self_attn.o_proj.weight": "attn_output.weight",
             "self_attn.q_conv1d.weight": "ssm_conv1d_q.weight", "self_attn.k_conv1d.weight": "ssm_conv1d_k.weight",
             "self_attn.v_conv1d.weight": "ssm_conv1d_v.weight", "self_attn.f_a_proj.weight": "ssm_f_a.weight",
             "self_attn.f_b_proj.weight": "ssm_f_b.weight", "self_attn.b_proj.weight": "ssm_beta.weight",
             "self_attn.A_log": "ssm_a", "self_attn.dt_bias": "ssm_dt.bias",
             "self_attn.g_a_proj.weight": "ssm_g_a.weight", "self_attn.g_b_proj.weight": "ssm_g_b.weight",
             "self_attn.o_norm.weight": "ssm_norm.weight",
             "self_attn.kv_a_proj_with_mqa.weight": "attn_kv_a_mqa.weight",
             "self_attn.kv_a_layernorm.weight": "attn_kv_a_norm.weight",
             "mlp.gate_proj.weight": "ffn_gate.weight", "mlp.up_proj.weight": "ffn_up.weight",
             "mlp.down_proj.weight": "ffn_down.weight",
             "block_sparse_moe.gate.weight": "ffn_gate_inp.weight",
             "block_sparse_moe.gate.e_score_correction_bias": "exp_probs_b.bias",
             "block_sparse_moe.shared_experts.gate_proj.weight": "ffn_gate_shexp.weight",
             "block_sparse_moe.shared_experts.up_proj.weight": "ffn_up_shexp.weight",
             "block_sparse_moe.shared_experts.down_proj.weight": "ffn_down_shexp.weight"}
    experts = {}
    for k, v in sorted(state.items()):
        if k in top:
            w.add_tensor(top[k], v.numpy())
            continue
        parts = k.split(".")
        bid, suffix = int(parts[2]), ".".join(parts[3:])
        if ".experts." in suffix:                       # stacked [E, out, in] per w1/w2/w3
            experts.setdefault((bid, parts[-2]), {})[int(parts[5])] = v
            continue
        if suffix.endswith(("q_conv1d.weight", "k_conv1d.weight", "v_conv1d.weight")):
            d_inner, _, d_conv = v.shape
            v = v.reshape(1, d_inner, 1, d_conv)
        elif suffix == "self_attn.A_log":
            v = -torch.exp(v)
        elif suffix == "self_attn.kv_b_proj.weight":
            nope, vd = cfg.qk_nope_head_dim, cfg.v_head_dim
            kv_b = v.view(H, vd + nope, v.shape[-1])
            k_b, v_b = torch.split(kv_b, [nope, vd], dim=1)
            w.add_tensor(f"blk.{bid}.attn_k_b.weight", k_b.transpose(1, 2).contiguous().numpy())
            w.add_tensor(f"blk.{bid}.attn_v_b.weight", v_b.contiguous().numpy())
            continue
        w.add_tensor(f"blk.{bid}.{layer[suffix]}", v.contiguous().numpy())
    names = {"w1": "ffn_gate_exps.weight", "w2": "ffn_down_exps.weight", "w3": "ffn_up_exps.weight"}
    for (bid, wid), per in sorted(experts.items()):
        w.add_tensor(f"blk.{bid}.{names[wid]}", torch.stack([per[e] for e in range(len(per))]).numpy())
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def make(kind, modeling, configuration):
    from safetensors.torch import save_file
    torch.manual_seed(0)
    cfg = build(kind, configuration.KimiLinearConfig)
    model = modeling.KimiLinearForCausalLM(cfg).eval()
    cfg._attn_implementation = "eager"                 # the remote code forces flash_attention_2
    randomize(model)
    out = os.path.join(HERE, kind)
    os.makedirs(out, exist_ok=True)
    state = {k: v.detach().float().contiguous() for k, v in model.state_dict().items()}
    if cfg.tie_word_embeddings:
        state.pop("lm_head.weight", None)
    save_file(state, os.path.join(out, "model.safetensors"), metadata={"format": "pt"})
    d = cfg.to_dict()
    for k in ("auto_map", "_attn_implementation_autoset", "transformers_version", "architectures", "dtype",
              "torch_dtype", "_name_or_path"):
        d.pop(k, None)
    d.update(model_type="kimi_linear", architectures=["KimiLinearForCausalLM"])
    import json
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(d, f, indent=2, sort_keys=True)
    with torch.no_grad():
        logits = reference_logits(model, torch.tensor([IDS]))[0].float().numpy()
    logits.astype(np.float32).tofile(os.path.join(out, "ref_logits.f32"))
    if kind == "kimi_linear":
        write_gguf(os.path.join(out, "model.gguf"), cfg, state)
    print(kind, "ok", logits.shape, "argmax", logits.argmax(-1)[:6])


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    modeling, configuration = load_reference(sys.argv[1])
    for k in sys.argv[2:] or ["kimi_linear", "kimi_linear_softmax"]:
        make(k, modeling, configuration)
