// Load Mamba-1 family checkpoints into a VGRE GPT: Jamba (JambaForCausalLM —
// Mamba-1 and attention layers, each followed by a dense SwiGLU or a softmax MoE
// FFN), Mamba (MambaForCausalLM) and FalconMamba (FalconMambaForCausalLM), from
// Hugging Face safetensors or a llama.cpp GGUF (arch jamba / mamba).
//
// A Mamba-1 layer is the GPT 's' mixer (Config::layer_mixers): in_proj [x | z],
// a depthwise causal conv, x_proj [dt | B | C] (Jamba RMS-normalizes the three
// with learned gains, FalconMamba without), dt_proj with its bias, A_log [I, N],
// the D skip and out_proj. Jamba attention has no RoPE (Config::nope_interval = 1)
// and its router keeps the top-k softmax probabilities unnormalized. Linear
// weights are transposed to VGRE's [in, out]; GGUF stores A as -exp(A_log),
// converted back. Every model parameter must come from the checkpoint and every
// layer's kind must match the Config.
#include "vgre/xla/model.h"
#include "vgre/xla/safetensors.h"
#include "vgre/xla/gguf.h"
#include "vgre/xla/hlo.h"
#include "vgre/common/logger.h"

#include <algorithm>
#include <cmath>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

namespace vgre {
namespace xla {
namespace model {

namespace {

std::vector<float> transposeRC(const std::vector<float>& in, int64_t R, int64_t C) {
    std::vector<float> out((size_t)(R * C));
    for (int64_t r = 0; r < R; ++r)
        for (int64_t c = 0; c < C; ++c) out[(size_t)(c * R + r)] = in[(size_t)(r * C + c)];
    return out;
}

struct Mamba1Names {
    std::string embed, norm, lmhead, prefix, ln1, ln2;
    // Mamba-1 mixer (relative to the layer prefix).
    std::string in, conv_w, conv_b, x, dt_w, dt_b, A, D, out, dt_norm, b_norm, c_norm;
    bool A_negexp = false;               // GGUF: A = -exp(A_log) instead of A_log
    std::string q, k, v, o;              // attention
    std::string gate, up, down;          // dense FFN
    std::string gate_e0, up_e0, down_e0; // dense FFN stored as expert 0 (older Jamba exports)
    std::string router, exp_gate, exp_up, exp_down;   // MoE ({e} = expert index unless stacked)
    bool exps_stacked = false;           // GGUF: experts stacked [E, out, in]
};

template <class Reader>
bool loadMamba1Core(GPT& model, Reader& rd, const Mamba1Names& nm) {
    const Config& c = model.config();
    const int D = c.d_model, V = c.vocab;
    std::unordered_map<std::string, Var> dst;
    for (auto& [name, p] : model.named_parameters()) dst[name] = p;
    std::set<std::string> filled;
    bool ok = true;
    auto fail = [&](const std::string& m) { VGRE_LOG_ERROR("mamba1_loader", m); ok = false; };
    auto has = [&](const std::string& n) { return !n.empty() && rd.info(n) != nullptr; };
    auto get = [&](const std::string& n, int64_t numel) -> std::vector<float> {
        Literal lit;
        if (!has(n) || !rd.load(n, lit)) { fail("missing/bad tensor " + n); return {}; }
        if ((int64_t)lit.data.size() != numel) { fail("unexpected size of " + n); return {}; }
        return std::move(lit.data);
    };
    auto put = [&](const std::string& name, std::vector<float> data) {
        if (!ok) return;
        auto it = dst.find(name);
        if (it == dst.end()) { fail("no vgre parameter " + name + " (check the configuration)"); return; }
        if ((int64_t)data.size() != it->second->size()) { fail("size mismatch for " + name); return; }
        it->second->data = std::move(data);
        filled.insert(name);
    };
    // A linear stored [out, in] → VGRE [in, out].
    auto linear = [&](const std::string& n, int64_t out, int64_t in, const std::string& to) {
        auto w = get(n, out * in);
        const auto* ti = ok ? rd.info(n) : nullptr;
        if (ok && (ti->shape.size() != 2 || ti->shape[0] != out || ti->shape[1] != in))
            fail("shape of " + n + " does not match the configuration");
        if (ok) put(to, transposeRC(w, out, in));
    };
    auto vec = [&](const std::string& n, int64_t len, const std::string& to) { put(to, get(n, len)); };

    put("tok_emb", get(nm.embed, (int64_t)V * D));
    vec(nm.norm, D, "final_g");
    if (!c.tie_embeddings) {
        if (!has(nm.lmhead)) fail("checkpoint has no output head — set tie_embeddings");
        else linear(nm.lmhead, V, D, "lm_head");
    } else if (has(nm.lmhead) && ok) {
        // Some exports store the tied head explicitly; accept it only if it is the
        // embedding table.
        auto h = get(nm.lmhead, (int64_t)V * D);
        if (ok && h != dst["tok_emb"]->data) fail("checkpoint has a separate output head; the model ties it");
    }

    for (int l = 0; l < c.n_layer && ok; ++l) {
        const std::string p = nm.prefix + std::to_string(l) + ".", vp = "layers." + std::to_string(l) + ".";
        const char mixer = c.mixer_of(l), ffn = c.ffn_of(l);
        const char gotMixer = has(p + nm.in) ? 's' : has(p + nm.q) ? 'a' : '-';
        const char gotFfn = has(p + nm.router) ? 'e' : (has(p + nm.up) || has(p + nm.up_e0)) ? 'f' : '-';
        if (gotMixer != mixer || gotFfn != ffn) {
            fail("layer " + std::to_string(l) + ": the checkpoint layer is '" + std::string(1, gotMixer) +
                 std::string(1, gotFfn) + "' but the layer schedule says '" + std::string(1, mixer) +
                 std::string(1, ffn) + "' (s = Mamba-1, a = attention, f = dense FFN, e = MoE, - = none)");
            break;
        }
        if (mixer != '-') vec(p + nm.ln1, D, vp + "ln1_g");
        if (mixer == 's') {
            const int In = c.ssm_inner(), N = c.ssm_state, R = c.ssm_dt_rank;
            linear(p + nm.in, 2 * (int64_t)In, D, vp + "ssm_in");
            vec(p + nm.conv_w, (int64_t)In * c.ssm_conv, vp + "ssm_conv_w");
            if (c.ssm_conv_bias != has(p + nm.conv_b)) fail("conv bias presence does not match ssm_conv_bias");
            else if (c.ssm_conv_bias) vec(p + nm.conv_b, In, vp + "ssm_conv_b");
            linear(p + nm.x, R + 2 * (int64_t)N, In, vp + "ssm_x");
            linear(p + nm.dt_w, In, R, vp + "ssm_dt");
            vec(p + nm.dt_b, In, vp + "ssm_dt_bias");
            auto a = get(p + nm.A, (int64_t)In * N);
            if (ok && nm.A_negexp)
                for (float& x : a) {
                    if (!(x < 0.0f)) { fail("ssm_a must be negative"); break; }
                    x = std::log(-x);
                }
            put(vp + "ssm_A_log", a);
            vec(p + nm.D, In, vp + "ssm_D");
            const bool gains = has(p + nm.dt_norm);
            if (gains != (c.ssm_bcdt_norm == 1))
                fail(gains ? "the checkpoint has dt/B/C norm gains — set ssm_bcdt_norm=1"
                           : "ssm_bcdt_norm=1 but the checkpoint has no dt/B/C norm gains");
            else if (gains) {
                vec(p + nm.dt_norm, R, vp + "ssm_dt_norm_g");
                vec(p + nm.b_norm, N, vp + "ssm_b_norm_g");
                vec(p + nm.c_norm, N, vp + "ssm_c_norm_g");
            }
            linear(p + nm.out, D, In, vp + "ssm_out");
        } else if (mixer == 'a') {
            const int hd = c.head_dim_of(l);
            linear(p + nm.q, (int64_t)c.n_head * hd, D, vp + "Wq");
            linear(p + nm.k, (int64_t)c.kv_heads_of(l) * hd, D, vp + "Wk");
            linear(p + nm.v, (int64_t)c.kv_heads_of(l) * hd, D, vp + "Wv");
            linear(p + nm.o, D, (int64_t)c.n_head * hd, vp + "Wo");
        }
        if (ffn != '-') vec(p + nm.ln2, D, vp + "ln2_g");
        if (ffn == 'f') {
            const int F = c.layer_ff(l);
            const bool e0 = !has(p + nm.up);
            linear(p + (e0 ? nm.gate_e0 : nm.gate), F, D, vp + "Wgate");
            linear(p + (e0 ? nm.up_e0 : nm.up), F, D, vp + "Wup");
            linear(p + (e0 ? nm.down_e0 : nm.down), D, F, vp + "Wdown");
        } else if (ffn == 'e') {
            const int E = c.n_expert, FE = c.moe_ff();
            linear(p + nm.router, E, D, vp + "router");
            if (nm.exps_stacked) {
                auto ga = get(p + nm.exp_gate, (int64_t)E * FE * D), up = get(p + nm.exp_up, (int64_t)E * FE * D);
                auto dn = get(p + nm.exp_down, (int64_t)E * D * FE);
                auto slice = [](const std::vector<float>& v, int e, int64_t n) {
                    return std::vector<float>(v.begin() + (long)e * n, v.begin() + (long)(e + 1) * n);
                };
                for (int e = 0; e < E && ok; ++e) {
                    const std::string ep = vp + "experts." + std::to_string(e) + ".";
                    put(ep + "Wgate", transposeRC(slice(ga, e, (int64_t)FE * D), FE, D));
                    put(ep + "Wup", transposeRC(slice(up, e, (int64_t)FE * D), FE, D));
                    put(ep + "Wdown", transposeRC(slice(dn, e, (int64_t)D * FE), D, FE));
                }
            } else {
                for (int e = 0; e < E && ok; ++e) {
                    auto sub = [&](const std::string& pat) {
                        std::string s = pat;
                        s.replace(s.find("{e}"), 3, std::to_string(e));
                        return p + s;
                    };
                    const std::string ep = vp + "experts." + std::to_string(e) + ".";
                    linear(sub(nm.exp_gate), FE, D, ep + "Wgate");
                    linear(sub(nm.exp_up), FE, D, ep + "Wup");
                    linear(sub(nm.exp_down), D, FE, ep + "Wdown");
                }
            }
        }
    }
    if (ok)
        for (auto& [name, v] : dst)
            if (!filled.count(name)) { fail("parameter " + name + " has no checkpoint tensor (check the configuration)"); break; }
    return ok;
}

void mixerNames(Mamba1Names& nm, const std::string& m) {
    nm.in = m + "in_proj.weight"; nm.conv_w = m + "conv1d.weight"; nm.conv_b = m + "conv1d.bias";
    nm.x = m + "x_proj.weight"; nm.dt_w = m + "dt_proj.weight"; nm.dt_b = m + "dt_proj.bias";
    nm.A = m + "A_log"; nm.D = m + "D"; nm.out = m + "out_proj.weight";
    nm.dt_norm = m + "dt_layernorm.weight"; nm.b_norm = m + "b_layernorm.weight"; nm.c_norm = m + "c_layernorm.weight";
}

// Jamba: model.layers.N.{input_layernorm, mamba.* | self_attn.*, pre_ff_layernorm,
// feed_forward.*}.
Mamba1Names jambaNames() {
    Mamba1Names nm;
    nm.embed = "model.embed_tokens.weight"; nm.norm = "model.final_layernorm.weight"; nm.lmhead = "lm_head.weight";
    nm.prefix = "model.layers."; nm.ln1 = "input_layernorm.weight"; nm.ln2 = "pre_ff_layernorm.weight";
    mixerNames(nm, "mamba.");
    nm.q = "self_attn.q_proj.weight"; nm.k = "self_attn.k_proj.weight"; nm.v = "self_attn.v_proj.weight";
    nm.o = "self_attn.o_proj.weight";
    nm.gate = "feed_forward.gate_proj.weight"; nm.up = "feed_forward.up_proj.weight";
    nm.down = "feed_forward.down_proj.weight";
    nm.gate_e0 = "feed_forward.experts.0.gate_proj.weight"; nm.up_e0 = "feed_forward.experts.0.up_proj.weight";
    nm.down_e0 = "feed_forward.experts.0.down_proj.weight";
    nm.router = "feed_forward.router.weight";
    nm.exp_gate = "feed_forward.experts.{e}.gate_proj.weight"; nm.exp_up = "feed_forward.experts.{e}.up_proj.weight";
    nm.exp_down = "feed_forward.experts.{e}.down_proj.weight";
    return nm;
}

// Mamba / FalconMamba: backbone.layers.N.{norm, mixer.*}.
Mamba1Names mambaNames() {
    Mamba1Names nm;
    nm.embed = "backbone.embeddings.weight"; nm.norm = "backbone.norm_f.weight"; nm.lmhead = "lm_head.weight";
    nm.prefix = "backbone.layers."; nm.ln1 = "norm.weight";
    mixerNames(nm, "mixer.");
    nm.q = "mixer.q_proj.weight";         // never present: every layer is Mamba-1
    return nm;
}

Mamba1Names ggufNames() {
    Mamba1Names nm;
    nm.embed = "token_embd.weight"; nm.norm = "output_norm.weight"; nm.lmhead = "output.weight";
    nm.prefix = "blk."; nm.ln1 = "attn_norm.weight"; nm.ln2 = "ffn_norm.weight";
    nm.in = "ssm_in.weight"; nm.conv_w = "ssm_conv1d.weight"; nm.conv_b = "ssm_conv1d.bias";
    nm.x = "ssm_x.weight"; nm.dt_w = "ssm_dt.weight"; nm.dt_b = "ssm_dt.bias";
    nm.A = "ssm_a"; nm.A_negexp = true; nm.D = "ssm_d"; nm.out = "ssm_out.weight";
    nm.dt_norm = "ssm_dt_norm.weight"; nm.b_norm = "ssm_b_norm.weight"; nm.c_norm = "ssm_c_norm.weight";
    nm.q = "attn_q.weight"; nm.k = "attn_k.weight"; nm.v = "attn_v.weight"; nm.o = "attn_output.weight";
    nm.gate = "ffn_gate.weight"; nm.up = "ffn_up.weight"; nm.down = "ffn_down.weight";
    nm.router = "ffn_gate_inp.weight";
    nm.exp_gate = "ffn_gate_exps.weight"; nm.exp_up = "ffn_up_exps.weight"; nm.exp_down = "ffn_down_exps.weight";
    nm.exps_stacked = true;
    return nm;
}

}  // namespace

bool load_mamba1_safetensors(GPT& model, const std::string& path) {
    auto st = SafeTensors::open(path);
    if (!st) { VGRE_LOG_ERROR("mamba1_loader", "cannot open " + path); return false; }
    if (st->info("model.embed_tokens.weight")) return loadMamba1Core(model, *st, jambaNames());
    if (st->info("backbone.embeddings.weight")) return loadMamba1Core(model, *st, mambaNames());
    VGRE_LOG_ERROR("mamba1_loader", path + " is not a Jamba / Mamba / FalconMamba checkpoint");
    return false;
}

bool load_gguf_mamba1(GPT& model, const std::string& path) {
    auto g = GGUF::open(path);
    if (!g) { VGRE_LOG_ERROR("mamba1_loader", "cannot open " + path); return false; }
    const std::string arch = g->metadataString("general.architecture");
    if (arch != "jamba" && arch != "mamba") {
        VGRE_LOG_ERROR("mamba1_loader", "GGUF architecture '" + arch + "' is not Jamba / Mamba");
        return false;
    }
    const Config& c = model.config();
    if (c.moe()) {
        const auto used = g->metadataNumber(arch + ".expert_used_count");
        if (!used || (int)*used != c.n_expert_used) {
            VGRE_LOG_ERROR("mamba1_loader", "GGUF expert_used_count does not match n_expert_used");
            return false;
        }
    }
    return loadMamba1Core(model, *g, ggufNames());
}

bool mamba1_config_from_gguf(const std::string& path, int max_seq, Config& cfg, std::string* err) {
    auto fail = [&](const std::string& m) { if (err) *err = m; return false; };
    auto g = GGUF::open(path);
    if (!g) return fail("cannot open " + path);
    const std::string arch = g->metadataString("general.architecture");
    if (arch != "jamba" && arch != "mamba") return fail("GGUF architecture '" + arch + "' is not Jamba / Mamba");
    const std::string a = arch + ".";
    auto num = [&](const std::string& k) { return g->metadataNumber(a + k); };
    auto posInt = [](std::optional<double> v, int& out) {
        if (!v || *v <= 0 || *v != (double)(int)*v) return false;
        out = (int)*v; return true;
    };
    Config n;
    int inner = 0;
    if (!posInt(num("block_count"), n.n_layer) || !posInt(num("embedding_length"), n.d_model) ||
        !posInt(num("ssm.conv_kernel"), n.ssm_conv) || !posInt(num("ssm.inner_size"), inner) ||
        !posInt(num("ssm.state_size"), n.ssm_state) || !posInt(num("ssm.time_step_rank"), n.ssm_dt_rank))
        return fail("GGUF is missing block_count/embedding_length or the ssm.* sizes");
    n.ssm_heads = inner;                     // Mamba-1: one channel per head
    n.ssm_head_dim = 1;
    n.ssm_groups = 1;
    n.norm_eps = (float)num("attention.layer_norm_rms_epsilon").value_or(1e-5);
    const int L = n.n_layer;
    n.layer_mixers.assign((size_t)L, 's');
    n.layer_ffns.assign((size_t)L, '-');
    int firstSsm = -1;
    if (arch == "mamba") {
        // llama.cpp normalizes dt/B/C without gains (FalconMamba) with the layer eps.
        n.ssm_bcdt_norm = g->metadataNumber("mamba.ssm.dt_b_c_rms").value_or(0.0) != 0.0 ? 2 : 0;
        n.n_head = 1;                        // no attention layers
        n.head_dim_override = n.d_model % 2 == 0 ? 0 : 2;
        firstSsm = 0;
    } else {
        // Jamba: layers with KV heads are attention (no RoPE); every layer has an FFN.
        std::vector<double> kv;
        if (auto arr = g->metadataNumberArray(a + "attention.head_count_kv")) kv = *arr;
        else kv.assign((size_t)L, num("attention.head_count_kv").value_or(0.0));
        if ((int)kv.size() != L) return fail("attention.head_count_kv must have one entry per layer");
        if (!posInt(num("attention.head_count"), n.n_head) || !posInt(num("feed_forward_length"), n.d_ff))
            return fail("Jamba GGUF needs attention.head_count and feed_forward_length");
        int kvHeads = 0;
        for (int l = 0; l < L; ++l) {
            if (kv[(size_t)l] > 0) {
                if (kvHeads && kvHeads != (int)kv[(size_t)l]) return fail("attention layers with different KV head counts");
                kvHeads = (int)kv[(size_t)l];
                n.layer_mixers[(size_t)l] = 'a';
            } else if (firstSsm < 0) {
                firstSsm = l;
            }
            n.layer_ffns[(size_t)l] = g->info("blk." + std::to_string(l) + ".ffn_gate_inp.weight") ? 'e' : 'f';
        }
        if (n.d_model % n.n_head != 0) return fail("embedding_length is not divisible by attention.head_count");
        n.n_kv_head = kvHeads > 0 ? kvHeads : n.n_head;
        n.nope_interval = 1;                 // Jamba attention has no positional encoding
        if (n.layer_ffns.find('e') != std::string::npos) {
            if (!posInt(num("expert_count"), n.n_expert) || !posInt(num("expert_used_count"), n.n_expert_used))
                return fail("MoE GGUF needs expert_count and expert_used_count");
            n.expert_ff = n.d_ff;
            n.moe_norm_topk = false;         // softmax over all experts, top-k kept as is
        }
        if (firstSsm >= 0) n.ssm_bcdt_norm = g->info("blk." + std::to_string(firstSsm) + ".ssm_dt_norm.weight") ? 1 : 0;
    }
    if (firstSsm < 0) return fail("the GGUF has no Mamba layers");
    n.ssm_conv_bias = g->info("blk." + std::to_string(firstSsm) + ".ssm_conv1d.bias") != nullptr;
    const auto* emb = g->info("token_embd.weight");
    if (!emb || emb->shape.size() != 2 || emb->shape[1] != n.d_model) return fail("bad token_embd.weight");
    n.vocab = (int)emb->shape[0];
    n.tie_embeddings = g->info("output.weight") == nullptr;
    const int ctx = (int)std::min(num("context_length").value_or(8192.0), 8192.0);
    n.max_seq = max_seq > 0 ? max_seq : std::max(ctx, 1);
    cfg = n;
    return true;
}

}  // namespace model
}  // namespace xla
}  // namespace vgre
