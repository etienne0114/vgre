// Load hybrid state-space / attention checkpoints (Mamba-2, Nemotron-H) into a
// VGRE GPT, from Hugging Face safetensors or a llama.cpp GGUF file.
//
// Both families use one mixer per block: block l is x += mixer(RMSNorm(x)) with
// the mixer a Mamba-2 SSM, attention (no RoPE), a relu² MLP or a relu² MoE. A GPT
// layer has a mixer slot and an FFN slot, so each checkpoint block maps to one GPT
// layer with the other slot empty (Config::layer_mixers / layer_ffns): an SSM or
// attention block fills the mixer (its norm is ln1), an MLP or MoE block fills the
// FFN (its norm is ln2). Linear weights are transposed to VGRE's [in, out]; GGUF
// stores the Mamba-2 decay as A = -exp(A_log) and the gated-norm gain as
// [groups, inner/groups], both converted back. Every model parameter must be
// filled from the checkpoint, and every block's kind must match the Config.
#include "vgre/xla/model.h"
#include "vgre/xla/safetensors.h"
#include "vgre/xla/gguf.h"
#include "vgre/xla/hlo.h"
#include "vgre/common/logger.h"

#include <algorithm>
#include <cmath>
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

struct HybridNames {
    std::string embed, embed_alt, norm, lmhead, prefix, ln;
    std::string ssm_in, conv_w, conv_b, dt_bias, A, D, ssm_norm, ssm_out;
    bool A_negexp = false;          // GGUF: A = -exp(A_log) instead of A_log
    std::string q, k, v, o, up, down;
    std::string router, router_bias, exp_up, exp_down, sh_up, sh_down;
    std::string lat_in, lat_out;    // latent MoE projections (Nemotron 3)
    bool exps_stacked = false;      // GGUF: experts stacked [E, out, in]
};

template <class Reader>
bool loadHybridCore(GPT& model, Reader& rd, const HybridNames& nm) {
    const Config& c = model.config();
    const int D = c.d_model, V = c.vocab;
    std::unordered_map<std::string, Var> dst;
    for (auto& [name, p] : model.named_parameters()) dst[name] = p;
    std::set<std::string> filled;
    bool ok = true;
    auto fail = [&](const std::string& m) { VGRE_LOG_ERROR("hybrid_loader", m); ok = false; };
    auto has = [&](const std::string& n) { return rd.info(n) != nullptr; };
    // Tensor data (any rank) with its element count checked against `numel`.
    auto get = [&](const std::string& n, int64_t numel) -> std::vector<float> {
        Literal lit;
        if (!has(n) || !rd.load(n, lit)) { fail("missing/bad tensor " + n); return {}; }
        if ((int64_t)lit.data.size() != numel) { fail("unexpected size of " + n); return {}; }
        return std::move(lit.data);
    };
    auto put = [&](const std::string& name, std::vector<float> data) {
        if (!ok) return;
        auto it = dst.find(name);
        if (it == dst.end()) { fail("no vgre parameter " + name + " (check the layer schedule)"); return; }
        if ((int64_t)data.size() != it->second->size()) { fail("size mismatch for " + name); return; }
        it->second->data = std::move(data);
        filled.insert(name);
    };
    // A linear stored [out, in] → VGRE [in, out].
    auto linear = [&](const std::string& n, int64_t out, int64_t in, const std::string& to) {
        auto w = get(n, out * in);
        const auto* ti = rd.info(n);
        if (ok && (ti->shape.size() != 2 || ti->shape[0] != out || ti->shape[1] != in))
            fail("shape of " + n + " does not match the configuration");
        if (ok) put(to, transposeRC(w, out, in));
    };
    auto vec = [&](const std::string& n, int64_t len, const std::string& to) { put(to, get(n, len)); };

    {
        const std::string emb = has(nm.embed) || nm.embed_alt.empty() ? nm.embed : nm.embed_alt;
        auto w = get(emb, (int64_t)V * D);
        put("tok_emb", w);
    }
    vec(nm.norm, D, "final_g");
    if (c.tie_embeddings == has(nm.lmhead)) fail(c.tie_embeddings ? "checkpoint has an output head; the model ties it"
                                                                 : "checkpoint has no output head — set tie_embeddings");
    else if (!c.tie_embeddings) linear(nm.lmhead, V, D, "lm_head");

    for (int l = 0; l < c.n_layer && ok; ++l) {
        const std::string p = nm.prefix + std::to_string(l) + ".", vp = "layers." + std::to_string(l) + ".";
        const char mixer = c.mixer_of(l), ffn = c.ffn_of(l);
        char want;
        if (mixer == 'm' && ffn == '-') want = 'm';
        else if (mixer == 'a' && ffn == '-') want = 'a';
        else if (mixer == '-' && ffn == 'f') want = 'f';
        else if (mixer == '-' && ffn == 'e') want = 'e';
        else { fail("layer " + std::to_string(l) + ": these checkpoints have one mixer or one FFN per block"); break; }
        const char got = has(p + nm.ssm_in) ? 'm' : has(p + nm.q) ? 'a' : has(p + nm.router) ? 'e' : has(p + nm.up) ? 'f' : '?';
        if (got != want) {
            fail("layer " + std::to_string(l) + ": the checkpoint block is '" + std::string(1, got) +
                 "' but the layer schedule says '" + std::string(1, want) + "' (m = Mamba-2, a = attention, f = MLP, e = MoE)");
            break;
        }
        vec(p + nm.ln, D, vp + (mixer != '-' ? "ln1_g" : "ln2_g"));
        if (want == 'm') {
            const int Hs = c.ssm_heads, In = c.ssm_inner(), Cd = c.ssm_conv_dim();
            linear(p + nm.ssm_in, c.ssm_in_dim(), D, vp + "ssm_in");
            vec(p + nm.conv_w, (int64_t)Cd * c.ssm_conv, vp + "ssm_conv_w");
            if (c.ssm_conv_bias != has(p + nm.conv_b)) fail("conv bias presence does not match ssm_conv_bias");
            else if (c.ssm_conv_bias) vec(p + nm.conv_b, Cd, vp + "ssm_conv_b");
            vec(p + nm.dt_bias, Hs, vp + "ssm_dt_bias");
            auto a = get(p + nm.A, Hs);
            if (ok && nm.A_negexp)
                for (float& x : a) {
                    if (!(x < 0.0f)) { fail("ssm_a must be negative"); break; }
                    x = std::log(-x);
                }
            put(vp + "ssm_A_log", a);
            vec(p + nm.D, Hs, vp + "ssm_D");
            vec(p + nm.ssm_norm, In, vp + "ssm_norm_g");
            linear(p + nm.ssm_out, D, In, vp + "ssm_out");
        } else if (want == 'a') {
            const int hd = c.head_dim_of(l);
            linear(p + nm.q, (int64_t)c.n_head * hd, D, vp + "Wq");
            linear(p + nm.k, (int64_t)c.kv_heads_of(l) * hd, D, vp + "Wk");
            linear(p + nm.v, (int64_t)c.kv_heads_of(l) * hd, D, vp + "Wv");
            linear(p + nm.o, D, (int64_t)c.n_head * hd, vp + "Wo");
        } else if (want == 'f') {
            const int F = c.layer_ff(l);
            linear(p + nm.up, F, D, vp + "Wup");
            linear(p + nm.down, D, F, vp + "Wdown");
        } else {
            const int E = c.n_expert, FE = c.moe_ff();
            const int ED = c.moe_latent > 0 ? c.moe_latent : D;      // the experts' width
            linear(p + nm.router, E, D, vp + "router");
            if ((c.moe_latent > 0) != has(p + nm.lat_in))
                fail("latent MoE projection presence does not match moe_latent");
            else if (c.moe_latent > 0) {
                linear(p + nm.lat_in, ED, D, vp + "moe_lat_in");
                linear(p + nm.lat_out, D, ED, vp + "moe_lat_out");
            }
            if (c.moe_selection_bias != has(p + nm.router_bias))
                fail("router selection bias presence does not match moe_selection_bias");
            else if (c.moe_selection_bias) vec(p + nm.router_bias, E, vp + "router_bias");
            if (nm.exps_stacked) {
                auto up = get(p + nm.exp_up, (int64_t)E * FE * ED), dn = get(p + nm.exp_down, (int64_t)E * ED * FE);
                for (int e = 0; e < E && ok; ++e) {
                    const std::string ep = vp + "experts." + std::to_string(e) + ".";
                    put(ep + "Wup", transposeRC(std::vector<float>(up.begin() + (long)e * FE * ED, up.begin() + (long)(e + 1) * FE * ED), FE, ED));
                    put(ep + "Wdown", transposeRC(std::vector<float>(dn.begin() + (long)e * ED * FE, dn.begin() + (long)(e + 1) * ED * FE), ED, FE));
                }
            } else {
                for (int e = 0; e < E && ok; ++e) {
                    auto sub = [&](const std::string& pat) {
                        std::string s = pat;
                        s.replace(s.find("{e}"), 3, std::to_string(e));
                        return p + s;
                    };
                    const std::string ep = vp + "experts." + std::to_string(e) + ".";
                    linear(sub(nm.exp_up), FE, ED, ep + "Wup");
                    linear(sub(nm.exp_down), ED, FE, ep + "Wdown");
                }
            }
            if ((c.shared_ff > 0) != has(p + nm.sh_up)) fail("shared expert presence does not match shared_ff");
            else if (c.shared_ff > 0) {
                linear(p + nm.sh_up, c.shared_ff, D, vp + "Wup");
                linear(p + nm.sh_down, D, c.shared_ff, vp + "Wdown");
            }
        }
    }
    if (ok)
        for (auto& [name, v] : dst)
            if (!filled.count(name)) { fail("parameter " + name + " has no checkpoint tensor (check the configuration)"); break; }
    return ok;
}

HybridNames safetensorsNames(const std::string& pre) {
    HybridNames nm;
    nm.embed = pre + "embeddings.weight"; nm.embed_alt = pre + "embedding.weight";
    nm.norm = pre + "norm_f.weight"; nm.lmhead = "lm_head.weight"; nm.prefix = pre + "layers."; nm.ln = "norm.weight";
    nm.ssm_in = "mixer.in_proj.weight"; nm.conv_w = "mixer.conv1d.weight"; nm.conv_b = "mixer.conv1d.bias";
    nm.dt_bias = "mixer.dt_bias"; nm.A = "mixer.A_log"; nm.D = "mixer.D"; nm.ssm_norm = "mixer.norm.weight";
    nm.ssm_out = "mixer.out_proj.weight";
    nm.q = "mixer.q_proj.weight"; nm.k = "mixer.k_proj.weight"; nm.v = "mixer.v_proj.weight"; nm.o = "mixer.o_proj.weight";
    nm.up = "mixer.up_proj.weight"; nm.down = "mixer.down_proj.weight";
    nm.router = "mixer.gate.weight"; nm.router_bias = "mixer.gate.e_score_correction_bias";
    nm.exp_up = "mixer.experts.{e}.up_proj.weight"; nm.exp_down = "mixer.experts.{e}.down_proj.weight";
    nm.sh_up = "mixer.shared_experts.up_proj.weight"; nm.sh_down = "mixer.shared_experts.down_proj.weight";
    nm.lat_in = "mixer.fc1_latent_proj.weight"; nm.lat_out = "mixer.fc2_latent_proj.weight";
    return nm;
}

HybridNames ggufNames() {
    HybridNames nm;
    nm.embed = "token_embd.weight"; nm.norm = "output_norm.weight"; nm.lmhead = "output.weight";
    nm.prefix = "blk."; nm.ln = "attn_norm.weight";
    nm.ssm_in = "ssm_in.weight"; nm.conv_w = "ssm_conv1d.weight"; nm.conv_b = "ssm_conv1d.bias";
    nm.dt_bias = "ssm_dt.bias"; nm.A = "ssm_a"; nm.A_negexp = true; nm.D = "ssm_d"; nm.ssm_norm = "ssm_norm.weight";
    nm.ssm_out = "ssm_out.weight";
    nm.q = "attn_q.weight"; nm.k = "attn_k.weight"; nm.v = "attn_v.weight"; nm.o = "attn_output.weight";
    nm.up = "ffn_up.weight"; nm.down = "ffn_down.weight";
    nm.router = "ffn_gate_inp.weight"; nm.router_bias = "exp_probs_b.bias";
    nm.exp_up = "ffn_up_exps.weight"; nm.exp_down = "ffn_down_exps.weight"; nm.exps_stacked = true;
    nm.sh_up = "ffn_up_shexp.weight"; nm.sh_down = "ffn_down_shexp.weight";
    nm.lat_in = "ffn_latent_down.weight"; nm.lat_out = "ffn_latent_up.weight";
    return nm;
}

// Configuration of a llama.cpp Qwen3-Next / Qwen3.5 GGUF: Gated DeltaNet layers
// (attention.recurrent_layers, or every layer but each full_attention_interval-th),
// gated attention with partial NEOX RoPE and QK-norm, dense or MoE FFNs with a
// gated shared expert.
bool qwenNextConfig(const GGUF& g, const std::string& arch, int max_seq, Config& cfg, std::string* err) {
    auto fail = [&](const std::string& m) { if (err) *err = m; return false; };
    const std::string a = arch + ".";
    auto num = [&](const std::string& k) { return g.metadataNumber(a + k); };
    auto posInt = [](std::optional<double> v, int& out) {
        if (!v || *v <= 0 || *v != (double)(int)*v) return false;
        out = (int)*v; return true;
    };
    Config n;
    int inner = 0, hd = 0;
    if (!posInt(num("block_count"), n.n_layer) || !posInt(num("embedding_length"), n.d_model) ||
        !posInt(num("attention.head_count"), n.n_head) || !posInt(num("attention.head_count_kv"), n.n_kv_head) ||
        !posInt(num("attention.key_length"), hd) || !posInt(num("ssm.conv_kernel"), n.ssm_conv) ||
        !posInt(num("ssm.inner_size"), inner) || !posInt(num("ssm.state_size"), n.ssm_state) ||
        !posInt(num("ssm.time_step_rank"), n.ssm_heads) || !posInt(num("ssm.group_count"), n.ssm_groups))
        return fail("GGUF is missing block_count/embedding_length/attention sizes or the ssm.* sizes");
    if (inner % n.ssm_heads != 0 || n.ssm_heads % n.ssm_groups != 0) return fail("bad ssm.inner_size / group_count");
    if (auto vl = num("attention.value_length"); vl && (int)*vl != hd) return fail("value_length != key_length");
    // llama.cpp's block_count includes appended native MTP decoder blocks.
    const double mtpCount = num("nextn_predict_layers").value_or(0.0);
    if (mtpCount < 0.0 || mtpCount != std::floor(mtpCount) || mtpCount >= n.n_layer)
        return fail("nextn_predict_layers must be a non-negative integer smaller than block_count");
    n.mtp_layers = (int)mtpCount;
    n.n_layer -= n.mtp_layers;
    n.ssm_head_dim = inner / n.ssm_heads;
    n.ssm_conv_bias = false;
    n.head_dim_override = hd;
    n.attn_out_gate = true;
    n.qk_norm = true;
    n.norm_eps = (float)num("attention.layer_norm_rms_epsilon").value_or(1e-6);
    n.rope_base = (float)num("rope.freq_base").value_or(10000.0);
    if (auto rd = num("rope.dimension_count"); rd && (int)*rd != hd) n.rope_dim = (int)*rd;
    const int L = n.n_layer;
    n.layer_mixers.assign((size_t)L, 'a');
    if (auto rec = g.metadataNumberArray(a + "attention.recurrent_layers")) {
        if ((int)rec->size() < L) return fail("attention.recurrent_layers must list every layer");
        for (int l = 0; l < L; ++l) if ((*rec)[(size_t)l] != 0.0) n.layer_mixers[(size_t)l] = 'g';
    } else {
        const int interval = (int)num("full_attention_interval").value_or(4.0);
        if (interval < 1) return fail("bad full_attention_interval");
        for (int l = 0; l < L; ++l) if ((l + 1) % interval != 0) n.layer_mixers[(size_t)l] = 'g';
    }
    n.layer_ffns.assign((size_t)L, 'f');
    if (g.info("blk.0.ffn_gate_inp.weight")) {
        if (!posInt(num("expert_count"), n.n_expert) || !posInt(num("expert_used_count"), n.n_expert_used) ||
            !posInt(num("expert_feed_forward_length"), n.expert_ff))
            return fail("MoE GGUF needs expert_count, expert_used_count and expert_feed_forward_length");
        for (int l = 0; l < L; ++l) {
            if (!g.info("blk." + std::to_string(l) + ".ffn_gate_inp.weight"))
                return fail("layer " + std::to_string(l) + " has no expert router (llama.cpp makes every layer MoE)");
            n.layer_ffns[(size_t)l] = 'e';
        }
        // The shared expert's width (the key, else the tensor) and its sigmoid gate.
        n.shared_ff = (int)num("expert_shared_feed_forward_length").value_or(0.0);
        if (const auto* t = g.info("blk.0.ffn_up_shexp.weight"); n.shared_ff == 0 && t) {
            if (t->shape.size() != 2) return fail("bad ffn_up_shexp shape");
            n.shared_ff = (int)t->shape[0];
        }
        n.shared_expert_gate = n.shared_ff > 0 && g.info("blk.0.ffn_gate_inp_shexp.weight") != nullptr;
        n.moe_norm_topk = true;
    } else if (!posInt(num("feed_forward_length"), n.d_ff)) {
        return fail("dense GGUF needs feed_forward_length");
    }
    const auto* emb = g.info("token_embd.weight");
    if (!emb || emb->shape.size() != 2 || emb->shape[1] != n.d_model) return fail("bad token_embd.weight");
    n.vocab = (int)emb->shape[0];
    n.tie_embeddings = g.info("output.weight") == nullptr;
    const int ctx = (int)std::min(num("context_length").value_or(8192.0), 8192.0);
    n.max_seq = max_seq > 0 ? max_seq : std::max(ctx, 1);
    cfg = n;
    return true;
}

}  // namespace

bool is_hybrid_safetensors(const std::string& path) {
    auto st = SafeTensors::open(path);
    if (!st) return false;
    for (const char* pre : {"backbone.", "model."})
        for (const char* t : {"mixer.in_proj.weight", "mixer.q_proj.weight", "mixer.up_proj.weight", "mixer.gate.weight"})
            if (st->info(std::string(pre) + "layers.0." + t)) return true;
    return false;
}

bool load_hybrid_safetensors(GPT& model, const std::string& path) {
    if (model.config().mamba1()) return load_mamba1_safetensors(model, path);   // Mamba-1 / Jamba
    if (model.config().layer_mixers.find('h') != std::string::npos) return load_falcon_h1_safetensors(model, path);
    if (model.config().ssm_kda) return load_kimi_linear_safetensors(model, path);
    auto st = SafeTensors::open(path);
    if (!st) { VGRE_LOG_ERROR("hybrid_loader", "cannot open " + path); return false; }
    const std::string pre = st->info("model.layers.0.norm.weight") ? "model." : "backbone.";
    return loadHybridCore(model, *st, safetensorsNames(pre));
}

bool load_gguf_hybrid(GPT& model, const std::string& path) {
    auto g = GGUF::open(path);
    if (!g) { VGRE_LOG_ERROR("hybrid_loader", "cannot open " + path); return false; }
    const std::string arch = g->metadataString("general.architecture");
    if (arch == "qwen3next" || arch == "qwen35" || arch == "qwen35moe") {   // attention + Gated DeltaNet
        g.reset();
        return load_gguf_llama(model, path);
    }
    if (arch == "jamba" || arch == "mamba") {         // Mamba-1 (+ attention) layers
        g.reset();
        return load_gguf_mamba1(model, path);
    }
    if (arch == "granite" || arch == "granitemoe" || arch == "granitehybrid") {
        g.reset();
        return load_gguf_granite(model, path);
    }
    if (arch == "falcon-h1") {                        // parallel attention + Mamba-2 layers
        g.reset();
        return load_gguf_falcon_h1(model, path);
    }
    if (arch == "kimi-linear") {                      // Kimi Delta Attention + latent attention
        g.reset();
        return load_gguf_kimi_linear(model, path);
    }
    if (arch != "mamba2" && arch != "nemotron_h" && arch != "nemotron_h_moe") {
        VGRE_LOG_ERROR("hybrid_loader", "GGUF architecture '" + arch + "' is not a Mamba-2 / Nemotron-H model");
        return false;
    }
    const Config& c = model.config();
    if (c.moe()) {                                    // the router as the file describes it
        auto num = [&](const std::string& k) { return g->metadataNumber(arch + "." + k); };
        const auto used = num("expert_used_count");
        if (!used || (int)*used != c.n_expert_used) {
            VGRE_LOG_ERROR("hybrid_loader", "GGUF expert_used_count does not match n_expert_used");
            return false;
        }
    }
    return loadHybridCore(model, *g, ggufNames());
}

bool hybrid_config_from_gguf(const std::string& path, int max_seq, Config& cfg, std::string* err) {
    auto fail = [&](const std::string& m) { if (err) *err = m; return false; };
    auto g = GGUF::open(path);
    if (!g) return fail("cannot open " + path);
    const std::string arch = g->metadataString("general.architecture");
    if (arch == "qwen3next" || arch == "qwen35" || arch == "qwen35moe") return qwenNextConfig(*g, arch, max_seq, cfg, err);
    if (arch == "jamba" || arch == "mamba") {
        g.reset();
        return mamba1_config_from_gguf(path, max_seq, cfg, err);
    }
    if (arch == "granite" || arch == "granitemoe" || arch == "granitehybrid") {
        g.reset();
        return granite_config_from_gguf(path, max_seq, cfg, err);
    }
    if (arch == "falcon-h1") {
        g.reset();
        return falcon_h1_config_from_gguf(path, max_seq, cfg, err);
    }
    if (arch == "kimi-linear") {
        g.reset();
        return kimi_linear_config_from_gguf(path, max_seq, cfg, err);
    }
    if (arch != "mamba2" && arch != "nemotron_h" && arch != "nemotron_h_moe")
        return fail("GGUF architecture '" + arch + "' is not a Mamba / Mamba-2 / Jamba / Granite / Falcon-H1 / "
                    "Nemotron-H / Qwen3-Next / Kimi Linear model");
    const std::string a = arch + ".";
    auto num = [&](const std::string& k) { return g->metadataNumber(a + k); };
    auto posInt = [](std::optional<double> v, int& out) {
        if (!v || *v <= 0 || *v != (double)(int)*v) return false;
        out = (int)*v; return true;
    };
    auto perLayer = [&](const std::string& key, int L, std::vector<double>& out) {
        if (auto arr = g->metadataNumberArray(a + key)) {
            if ((int)arr->size() != L) return false;
            out = *arr; return true;
        }
        out.assign((size_t)L, num(key).value_or(0.0));
        return true;
    };
    Config n;
    int inner = 0;
    if (!posInt(num("block_count"), n.n_layer) || !posInt(num("embedding_length"), n.d_model) ||
        !posInt(num("ssm.conv_kernel"), n.ssm_conv) || !posInt(num("ssm.inner_size"), inner) ||
        !posInt(num("ssm.state_size"), n.ssm_state) || !posInt(num("ssm.time_step_rank"), n.ssm_heads))
        return fail("GGUF is missing block_count/embedding_length or the ssm.* sizes");
    n.ssm_groups = (int)num("ssm.group_count").value_or(1.0);
    if (n.ssm_groups < 1 || inner % n.ssm_heads != 0) return fail("bad ssm.group_count / ssm.inner_size");
    n.ssm_head_dim = inner / n.ssm_heads;
    n.ssm_norm_groups = n.ssm_groups;
    n.norm_eps = (float)num("attention.layer_norm_rms_epsilon").value_or(1e-5);
    const int L = n.n_layer;
    std::vector<double> kv, ff;
    if (!perLayer("attention.head_count_kv", L, kv) || !perLayer("feed_forward_length", L, ff))
        return fail("per-layer head_count_kv / feed_forward_length must have one entry per layer");
    if (arch == "mamba2") { kv.assign((size_t)L, 0.0); ff.assign((size_t)L, 0.0); }
    n.layer_mixers.assign((size_t)L, '-');
    n.layer_ffns.assign((size_t)L, '-');
    int kvHeads = 0, denseFf = 0, firstSsm = -1, firstMoe = -1;
    for (int l = 0; l < L; ++l) {
        const std::string b = "blk." + std::to_string(l) + ".";
        if (kv[(size_t)l] > 0) {                          // attention block
            if (kvHeads && kvHeads != (int)kv[(size_t)l]) return fail("attention layers with different KV head counts");
            kvHeads = (int)kv[(size_t)l];
            n.layer_mixers[(size_t)l] = 'a';
        } else if (ff[(size_t)l] == 0) {                  // Mamba-2 block (llama.cpp: no KV heads, no FFN)
            n.layer_mixers[(size_t)l] = 'm';
            if (firstSsm < 0) firstSsm = l;
        } else if (g->info(b + "ffn_gate_inp.weight")) {  // MoE block
            n.layer_ffns[(size_t)l] = 'e';
            if (firstMoe < 0) firstMoe = l;
        } else {                                          // dense relu² MLP block
            if (denseFf && denseFf != (int)ff[(size_t)l]) return fail("MLP layers with different widths");
            denseFf = (int)ff[(size_t)l];
            n.layer_ffns[(size_t)l] = 'f';
        }
    }
    n.ffn_relu2 = true;
    if (denseFf) n.d_ff = denseFf;
    if (kvHeads) {
        if (!posInt(num("attention.head_count"), n.n_head)) {
            std::vector<double> hc;
            if (!perLayer("attention.head_count", L, hc)) return fail("bad attention.head_count");
            for (double h : hc) n.n_head = std::max(n.n_head, (int)h);
        }
        int hd = 0;
        if (!posInt(num("attention.key_length"), hd)) return fail("attention layers need attention.key_length");
        if (auto vl = num("attention.value_length"); vl && (int)*vl != hd) return fail("value_length != key_length");
        n.head_dim_override = hd;
        n.n_kv_head = kvHeads;
        n.nope_interval = 1;                              // Nemotron-H attention has no RoPE
    } else {
        n.n_head = 1;                                     // no attention layers
        n.head_dim_override = n.d_model % 2 == 0 ? 0 : 2;
    }
    if (firstSsm >= 0) n.ssm_conv_bias = g->info("blk." + std::to_string(firstSsm) + ".ssm_conv1d.bias") != nullptr;
    if (firstMoe >= 0) {
        if (!posInt(num("expert_count"), n.n_expert) || !posInt(num("expert_used_count"), n.n_expert_used) ||
            !posInt(num("expert_feed_forward_length"), n.expert_ff))
            return fail("MoE GGUF needs expert_count, expert_used_count and expert_feed_forward_length");
        n.shared_ff = (int)num("expert_shared_feed_forward_length").value_or(0.0);
        n.moe_sigmoid = true;
        n.moe_norm_topk = num("expert_weights_norm").value_or(0.0) != 0.0;
        n.moe_route_scale = (float)num("expert_weights_scale").value_or(1.0);
        if (n.moe_route_scale <= 0.0f) n.moe_route_scale = 1.0f;
        n.moe_selection_bias = g->info("blk." + std::to_string(firstMoe) + ".exp_probs_b.bias") != nullptr;
        n.moe_latent = (int)num("moe_latent_size").value_or(0.0);       // Nemotron 3 latent MoE
        if (n.moe_latent < 0) return fail("bad moe_latent_size");
        const int groups = (int)num("expert_group_count").value_or(1.0);
        if (groups > 1) {
            n.moe_n_group = groups;
            n.moe_topk_group = (int)num("expert_group_used_count").value_or(1.0);
        }
    }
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
