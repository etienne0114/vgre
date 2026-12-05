// Load a Llama-family checkpoint into a VGRE GPT, from either Hugging Face
// safetensors or a llama.cpp GGUF file.
//
// The VGRE GPT is architecturally a Llama block (RMSNorm, RoPE, SwiGLU, causal
// attention, optional tied embeddings), so weights map one-to-one with three
// conversions the loader performs exactly:
//
//   1. Transpose. HF/GGUF store a linear's weight as [out, in] (y = x·Wᵀ); VGRE
//      stores [in, out] (y = x·W). Every projection is transposed on load.
//   2. RoPE convention. HF Llama rotates the two HALVES of each head (pairs
//      (i, i+d/2)); VGRE rotates adjacent pairs ((2i, 2i+1)). HF safetensors need
//      a per-head q/k output-row permute so VGRE's interleaved RoPE reproduces
//      HF's — but GGUF already bakes exactly this permute in at conversion
//      (llama.cpp `permute`), so GGUF q/k load without it.
//   3. Grouped-query attention. If k/v have fewer heads than q (n_kv < n_head),
//      each KV head is replicated n_head/n_kv times so the MHA engine sees full
//      heads — numerically identical to GQA.
//
// The GPT's Config must already match the checkpoint (n_layer/d_model/n_head/
// d_ff/vocab/tie_embeddings); shape/GQA mismatches fail cleanly rather than
// loading wrong weights. GGUF quantized tensors are dequantized to f32 by the
// reader; call set_int8_inference()/set_bf16_inference() afterwards to re-compress.
#include "vgre/xla/model.h"
#include "vgre/xla/safetensors.h"
#include "vgre/xla/gguf.h"
#include "vgre/xla/hlo.h"
#include "vgre/common/logger.h"
#include "json_reader.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

namespace vgre {
namespace xla {
namespace model {

namespace {

// Transpose row-major [R,C] → [C,R].
std::vector<float> transpose(const std::vector<float>& in, int64_t R, int64_t C) {
    std::vector<float> out((size_t)R * C);
    for (int64_t r = 0; r < R; ++r)
        for (int64_t cc = 0; cc < C; ++cc)
            out[(size_t)cc * R + r] = in[(size_t)r * C + cc];
    return out;
}
// Replicate each KV head `group` times: [n_kv*hd, C] → [n_kv*group*hd, C].
std::vector<float> expandKvHeads(const std::vector<float>& in, int nkv, int hd, int64_t C, int group) {
    if (group == 1) return in;
    std::vector<float> out((size_t)nkv * group * hd * C);
    for (int g = 0; g < nkv; ++g)
        for (int rep = 0; rep < group; ++rep)
            std::memcpy(&out[(size_t)(g * group + rep) * hd * C], &in[(size_t)g * hd * C],
                        sizeof(float) * (size_t)hd * C);
    return out;
}
// Per-head RoPE-convention permute of output rows over the first `rd` rotated
// rows of each head: HF row i → 2i, i+rd/2 → 2i+1; rows rd..hd-1 (partial rotary
// pass-through) keep their place.
std::vector<float> ropePermuteRows(const std::vector<float>& in, int H, int hd, int64_t C, int rd) {
    std::vector<float> out(in);
    const int half = rd / 2;
    for (int h = 0; h < H; ++h) {
        const float* src = &in[(size_t)h * hd * C];
        float* d = &out[(size_t)h * hd * C];
        for (int i = 0; i < half; ++i) {
            std::memcpy(&d[(size_t)(2 * i) * C],     &src[(size_t)i * C],          sizeof(float) * (size_t)C);
            std::memcpy(&d[(size_t)(2 * i + 1) * C], &src[(size_t)(i + half) * C], sizeof(float) * (size_t)C);
        }
    }
    return out;
}

// Format-specific tensor names. Per-layer name = prefix + <i> + "." + suffix.
struct LlamaNames {
    std::string embed, norm, lmhead, prefix;
    std::string attn_norm, q, k, v, o, ffn_norm, gate, up, down;
    std::string qb, kb, vb;   // optional Q/K/V bias suffixes (Qwen2)
    std::string attn_sub, ffn_sub;  // optional SubLN suffixes (BitNet); empty = none
    // Gemma: sandwich-norm and QK-norm suffixes (empty = the format has none), and
    // whether stored RMSNorm gains are g in x̂·(1+g) (Hugging Face Gemma).
    std::string post_attn = {}, post_ffn = {}, q_norm = {}, k_norm = {};
    bool norm_plus_one = false;
    // Mixture of experts (empty router = the format has none). Routed expert
    // tensors are either one per expert ("{e}" in the suffix is the expert index,
    // Hugging Face) or stacked [E, out, in] in a single tensor (llama.cpp
    // `*_exps`). The shared expert (Qwen2-MoE) uses gate/up/down above;
    // shexp_gate is its sigmoid gate ([1, D] or [D]).
    std::string router = {}, exp_gate = {}, exp_up = {}, exp_down = {};
    bool exps_stacked = false;
    std::string shexp_gate = {};
    std::string sh_gate = {}, sh_up = {}, sh_down = {};  // shared expert (Qwen2-MoE, DeepSeek)
    std::string router_bias = {};                        // selection bias (DeepSeek-V3)
    // Llama 4: experts fused as gate_up [E, D, 2F] and down [E, F, D], both stored
    // (in, out) with gate columns first; set exp_gate_up and exp_down. Llama 4
    // gates each expert's input (Config::moe_gate_input must agree).
    std::string exp_gate_up = {};
    bool gate_input = false;
    // Gemma 4 MoE block: experts fused as gate_up [E, 2F, D] (out, in; gate rows
    // first) with down [E, D, F] in exp_down (exps_stacked); router input gain [D],
    // per-expert gate scale [E], experts' pre-norm and the two branch post-norms.
    std::string exp_gate_up_rows = {}, router_scale = {}, expert_scale = {};
    std::string pre_ffn2 = {}, post_ffn1 = {}, post_ffn2 = {};
    std::string layer_scalar = {};                       // Gemma 4 per-layer output scalar
    // Gemma 4 per-layer embeddings: the table [V, L·P], the projection [L·P, D] and
    // its norm [P] (full names), and per layer the gate [P, D], the output
    // projection [D, P] and its norm [D] (suffixes).
    std::string ple_emb = {}, ple_proj = {}, ple_norm = {}, ple_gate = {}, ple_out = {}, ple_post = {};
    // Multi-head latent attention (DeepSeek). The query is `q` (no bottleneck) or
    // q_b after q_a + q_a_norm; kv_a_mqa = [latent | shared rotary key] rows; the
    // latent expansion is kv_b [H·(nope+v), latent], or llama.cpp's split k_b
    // [H, latent, nope] and v_b [H, v, latent].
    std::string q_a = {}, q_a_norm = {}, q_b = {}, kv_a_mqa = {}, kv_a_norm = {}, kv_b = {}, k_b = {}, v_b = {};
    // Attention output gate [H·hd, D] (Config::attn_out_gate), and the Gated
    // DeltaNet layers' tensors, already in VGRE's layout ([out, in] linears): in_proj
    // [qkv | z | b | a], conv taps [conv_dim, K], dt bias, A_log, the shared per-head
    // norm gain and out_proj [D, inner] (Qwen3-Next / Qwen3.5 views provide them).
    std::string attn_gate = {};
    std::string gdn_in = {}, gdn_conv = {}, gdn_dt = {}, gdn_A_log = {}, gdn_norm = {}, gdn_out = {};
    // Mamba-2 layers ('m', Granite-4 / Bamba) reuse the gdn_* names for in_proj [z | xBC | dt],
    // the conv taps, dt bias, A_log, the gated-norm gain [inner] and out_proj, plus
    // the conv bias and the D skip.
    std::string ssm_conv_b = {}, ssm_D = {};
    // Kimi Delta Attention ('g' layers with Config::ssm_kda): gdn_in is
    // [q k v | g_a | b | f_a], gdn_dt the per-channel bias [inner]; plus the decay
    // and output-gate up-projections f_b / g_b [inner, R] ([out, in]).
    std::string kda_fb = {}, kda_gb = {};
    // DeepSeek NextN/MTP tensors. Safetensors store these beside the appended
    // decoder block; Qwen3-Next stores shared auxiliary tensors below `mtp.`
    // with decoder blocks under `mtp.layers.`, while GGUF stores `nextn.` on
    // each appended block.
    std::string mtp_enorm = {}, mtp_hnorm = {}, mtp_eh_proj = {}, mtp_head_norm = {};
    std::string mtp_embed = {}, mtp_head = {};
    std::string mtp_block_prefix = {}, mtp_aux_prefix = {};
    int source_layer_offset = 0;
};

// DeepSeek HF checkpoints store dense matrices as E4M3 with a 128x128
// weight_scale_inv grid. Present those tensors to the common mapper as their
// exactly dequantized f32 values; non-FP8 tensors pass through unchanged.
class DeepseekSafeTensorsView {
public:
    struct Info { std::vector<int64_t> shape; };
    explicit DeepseekSafeTensorsView(SafeTensors& reader) : reader_(reader) {}

    const Info* info(const std::string& name) {
        const auto* source = reader_.info(name);
        if (!source) return nullptr;
        auto& cached = info_[name];
        cached.shape = source->shape;
        return &cached;
    }

    bool load(const std::string& name, Literal& out, bool keepNative = false) {
        const auto* source = reader_.info(name);
        if (!source || !reader_.load(name, out, keepNative)) return false;
        if (source->dtype != SafeTensors::DType::F8_E4M3) return true;
        if (keepNative || source->shape.size() != 2 || name.size() < 7 || name.substr(name.size() - 7) != ".weight")
            return false;

        const std::string scaleName = name.substr(0, name.size() - 7) + ".weight_scale_inv";
        const auto* scaleInfo = reader_.info(scaleName);
        if (!scaleInfo || scaleInfo->shape.size() != 2) return false;
        const int64_t rows = source->shape[0], cols = source->shape[1];
        const int64_t scaleRows = (rows + 127) / 128, scaleCols = (cols + 127) / 128;
        if (scaleInfo->shape != std::vector<int64_t>{scaleRows, scaleCols}) return false;
        Literal scales;
        if (!reader_.load(scaleName, scales) || (int64_t)scales.data.size() != scaleRows * scaleCols) return false;
        for (int64_t r = 0; r < rows; ++r) {
            for (int64_t c = 0; c < cols; ++c) {
                const float scale = scales.data[(size_t)(r / 128) * scaleCols + (size_t)(c / 128)];
                if (!std::isfinite(scale) || scale <= 0.0f) return false;
                out.data[(size_t)r * cols + (size_t)c] *= scale;
            }
        }
        return true;
    }

private:
    SafeTensors& reader_;
    std::unordered_map<std::string, Info> info_;
};

// Reader is SafeTensors or GGUF — both expose info(name)->shape and load(name, Literal&).
template <class Reader>
bool loadLlamaCore(GPT& model, Reader& rd, const LlamaNames& nm, bool ropePermute) {
    const Config& c = model.config();
    const int D = c.d_model, H = c.n_head, V = c.vocab, Ln = c.n_layer;
    // Per-layer attention geometry (set at the top of each layer; Gemma 4 global
    // layers differ). rotDim is the span of the rotate-half → interleaved permute:
    // the whole head for Gemma 4's "proportional" RoPE, whose unrotated pairs are
    // zero-frequency pairs of a full-head rotation.
    int hd = c.head_dim(), rotDim = c.rotary_dim();

    std::unordered_map<std::string, Var> dst;
    for (auto& [name, p] : model.named_parameters()) dst[name] = p;

    bool ok = true;
    auto loadMat = [&](const std::string& n, int64_t& R, int64_t& C) -> std::vector<float> {
        const auto* ti = rd.info(n);
        Literal lit;
        if (!ti || !rd.load(n, lit)) { VGRE_LOG_ERROR("llama_loader", "missing/bad tensor " + n); ok = false; return {}; }
        if (ti->shape.size() == 1) { R = ti->shape[0]; C = 1; }
        else if (ti->shape.size() == 2) { R = ti->shape[0]; C = ti->shape[1]; }
        else { VGRE_LOG_ERROR("llama_loader", "unexpected rank for " + n); ok = false; return {}; }
        return std::move(lit.data);
    };
    auto put = [&](const std::string& name, const std::vector<float>& data) {
        auto it = dst.find(name);
        if (it == dst.end()) { VGRE_LOG_ERROR("llama_loader", "no vgre param " + name); ok = false; return; }
        if ((int64_t)data.size() != it->second->size()) { VGRE_LOG_ERROR("llama_loader", "size mismatch for " + name); ok = false; return; }
        it->second->data = data;
    };
    auto src = [&](int i, const std::string& suf) {
        return nm.prefix + std::to_string(i + nm.source_layer_offset) + "." + suf;
    };
    auto vp  = [&](int i, const std::string& suf) { return "layers." + std::to_string(i) + "." + suf; };
    int KVH = c.kv_heads();         // target K/V heads: == H for MHA, < H for GQA
    // Load a q/k weight [n_ckpt*hd, D] into `targetHeads` heads: expand KV heads
    // from the checkpoint's count to the target (replicate for an MHA model,
    // no-op for a matching GQA model), optional RoPE permute, transpose to [D, *].
    auto loadHeads = [&](const std::string& hfName, const std::string& vgreName,
                         int targetHeads, bool doPermute) {
        int64_t R, C; auto w = loadMat(hfName, R, C);
        if (!ok) return;
        int nkv = (int)(R / hd);
        if (nkv <= 0 || (int64_t)nkv * hd != R || C != D || targetHeads % nkv != 0) {
            VGRE_LOG_ERROR("llama_loader", "shape/GQA for " + hfName); ok = false; return;
        }
        if (targetHeads != nkv) w = expandKvHeads(w, nkv, hd, D, targetHeads / nkv);
        if (doPermute) w = ropePermuteRows(w, targetHeads, hd, D, rotDim);
        put(vgreName, transpose(w, (int64_t)targetHeads * hd, D));
    };
    // Load a 1-D Q/K/V bias [n_ckpt*hd] into `targetHeads` heads: same GQA-expand
    // and RoPE permute as the weight, but no transpose (it's a vector).
    auto loadBias = [&](const std::string& hfName, const std::string& vgreName,
                        int targetHeads, bool doPermute) {
        int64_t R, C; auto w = loadMat(hfName, R, C);        // 1-D: R = n_ckpt*hd, C = 1
        if (!ok) return;
        int nkv = (int)(R / hd);
        if (nkv <= 0 || (int64_t)nkv * hd != R || C != 1 || targetHeads % nkv != 0) {
            VGRE_LOG_ERROR("llama_loader", "bias shape/GQA for " + hfName); ok = false; return;
        }
        if (targetHeads != nkv) w = expandKvHeads(w, nkv, hd, 1, targetHeads / nkv);
        if (doPermute) w = ropePermuteRows(w, targetHeads, hd, 1, rotDim);
        put(vgreName, w);
    };

    // RMSNorm gain → VGRE's x̂·g form (adds 1 for checkpoints storing g of x̂·(1+g)).
    auto loadNorm = [&](const std::string& hfName, const std::string& vgreName, bool headPermute = false) {
        int64_t R, C; auto w = loadMat(hfName, R, C);
        if (!ok) return;
        if (nm.norm_plus_one) for (float& g : w) g += 1.0f;
        if (headPermute) {                                  // per-head-dim gain follows the q/k permute
            if (R != hd) { VGRE_LOG_ERROR("llama_loader", "head norm size for " + hfName); ok = false; return; }
            w = ropePermuteRows(w, 1, hd, 1, rotDim);
        }
        put(vgreName, w);
    };

    { int64_t R, C; auto w = loadMat(nm.embed, R, C);
      if (ok && (R != V || C != D)) { VGRE_LOG_ERROR("llama_loader", "embed shape"); ok = false; }
      if (ok) put("tok_emb", w); }
    loadNorm(nm.norm, "final_g");
    {   // Gemma 4 per-layer embeddings: present iff the model has ple_dim.
        const bool ckptPle = !nm.ple_emb.empty() && rd.info(nm.ple_emb) != nullptr;
        if ((c.ple_dim > 0) != ckptPle) {
            VGRE_LOG_ERROR("llama_loader", c.ple_dim > 0 ? "ple_dim set but checkpoint has no per-layer embeddings"
                                                         : "checkpoint has per-layer embeddings — set ple_dim");
            ok = false;
        } else if (ckptPle) {
            const int64_t LP = (int64_t)Ln * c.ple_dim;
            int64_t R, C;
            auto t = loadMat(nm.ple_emb, R, C);
            if (ok && (R != V || C != LP)) { VGRE_LOG_ERROR("llama_loader", "per-layer embedding table shape"); ok = false; }
            if (ok) put("ple_emb", t);
            auto pj = loadMat(nm.ple_proj, R, C);
            if (ok && (R != LP || C != D)) { VGRE_LOG_ERROR("llama_loader", "per-layer projection shape"); ok = false; }
            if (ok) put("ple_proj", transpose(pj, LP, D));
            loadNorm(nm.ple_norm, "ple_norm_g");
        }
    }
    if (!c.tie_embeddings) {
        int64_t R, C; auto w = loadMat(nm.lmhead, R, C);
        if (ok && (R != V || C != D)) { VGRE_LOG_ERROR("llama_loader", "lm_head shape"); ok = false; }
        if (ok) put("lm_head", transpose(w, V, D));
    }
    for (int l = 0; l < Ln && ok; ++l) {
        int64_t R, C;
        hd = c.head_dim_of(l);
        KVH = c.kv_heads_of(l);
        rotDim = c.global_rope_dim > 0 && c.global_layer(l) ? hd : c.rotary_dim();
        const bool ownKV = !c.kv_shared(l);
        const char mixer = c.mixer_of(l);
        const bool ssmL = mixer == 'g' || mixer == 'm' || mixer == 'h';   // recurrent mixer tensors
        const bool gdnL = !c.attn_layer(l);                                // no attention tensors
        if (!c.attn_layer(l) && !ssmL) {
            VGRE_LOG_ERROR("llama_loader", "layer " + std::to_string(l) + ": this loader maps attention, Mamba-2, "
                                           "Falcon-H1 parallel and Gated DeltaNet layers only");
            ok = false;
            break;
        }
        loadNorm(src(l, nm.attn_norm), vp(l, "ln1_g"));
        // Gemma 4 per-layer output scalar.
        const bool ckptScalar = !nm.layer_scalar.empty() && rd.info(src(l, nm.layer_scalar)) != nullptr;
        if (c.layer_scalar != ckptScalar) {
            VGRE_LOG_ERROR("llama_loader", c.layer_scalar ? "layer_scalar set but checkpoint has no layer scalars"
                                                          : "checkpoint has per-layer scalars — set layer_scalar");
            ok = false;
            break;
        }
        if (ckptScalar) {
            auto w = loadMat(src(l, nm.layer_scalar), R, C);
            if (ok && R * C != 1) { VGRE_LOG_ERROR("llama_loader", "layer_scalar shape"); ok = false; }
            if (ok) put(vp(l, "layer_scalar"), w);
        }
        // Gemma 4 KV-sharing layers carry no K/V projections.
        const bool ckptK = rd.info(src(l, nm.k)) != nullptr;
        if (!c.mla() && !gdnL && ownKV != ckptK) {
            VGRE_LOG_ERROR("llama_loader", "layer " + std::to_string(l) +
                           (ownKV ? ": checkpoint has no key projection here — check kv_shared_layers"
                                  : ": checkpoint has a key projection in a KV-sharing layer — check kv_shared_layers"));
            ok = false;
            break;
        }
        const bool ckptV = rd.info(src(l, nm.v)) != nullptr;
        if (!c.mla() && !gdnL && ownKV && c.k_eq_v(l) == ckptV) {
            VGRE_LOG_ERROR("llama_loader", "layer " + std::to_string(l) +
                           (ckptV ? ": checkpoint has a value projection; the model reuses keys as values (global_k_eq_v)"
                                  : ": checkpoint has no value projection — set global_k_eq_v"));
            ok = false;
            break;
        }
        loadNorm(src(l, nm.ffn_norm),  vp(l, "ln2_g"));
        if (c.ple_dim > 0 && ok) {                     // per-layer embedding block
            const int Pl = c.ple_dim;
            auto g = loadMat(src(l, nm.ple_gate), R, C);
            if (ok && (R != Pl || C != D)) { VGRE_LOG_ERROR("llama_loader", "per-layer input gate shape"); ok = false; }
            if (ok) put(vp(l, "ple_gate"), transpose(g, Pl, D));
            auto o = loadMat(src(l, nm.ple_out), R, C);
            if (ok && (R != D || C != Pl)) { VGRE_LOG_ERROR("llama_loader", "per-layer projection shape"); ok = false; }
            if (ok) put(vp(l, "ple_out"), transpose(o, D, Pl));
            loadNorm(src(l, nm.ple_post), vp(l, "ple_post_g"));
        }
        // Gemma 2/3 sandwich norms and Gemma 3 QK-norm: loaded iff the model was
        // built with them; a checkpoint carrying them into a model without fails.
        const bool ckptSandwich = !nm.post_attn.empty() && rd.info(src(l, nm.post_attn)) != nullptr;
        if (c.sandwich_norm != ckptSandwich) {
            VGRE_LOG_ERROR("llama_loader", c.sandwich_norm ? "sandwich_norm set but checkpoint has no post-attention norm"
                                                           : "checkpoint has sandwich norms — construct the model with sandwich_norm=true");
            ok = false;
        } else if (c.sandwich_norm) {
            loadNorm(src(l, nm.post_attn), vp(l, "post_attn_g"));
            loadNorm(src(l, nm.post_ffn),  vp(l, "post_ffn_g"));
        }
        const bool ckptQkNorm = !nm.q_norm.empty() && rd.info(src(l, nm.q_norm)) != nullptr;
        if (gdnL) {
        } else if (c.qk_norm != ckptQkNorm) {
            VGRE_LOG_ERROR("llama_loader", c.qk_norm ? "qk_norm set but checkpoint has no q/k norm"
                                                     : "checkpoint has q/k norms — construct the model with qk_norm=true");
            ok = false;
        } else if (c.qk_norm) {
            loadNorm(src(l, nm.q_norm), vp(l, "q_norm_g"), ropePermute);
            if (ownKV) loadNorm(src(l, nm.k_norm), vp(l, "k_norm_g"), ropePermute);
        }
        const bool ckptMla = !nm.kv_a_mqa.empty() && rd.info(src(l, nm.kv_a_mqa)) != nullptr;
        if (c.attn_layer(l) && c.mla() != ckptMla) {
            VGRE_LOG_ERROR("llama_loader", c.mla() ? "kv_lora_rank set but checkpoint has no latent attention"
                                                   : "checkpoint uses latent attention — set kv_lora_rank and the MLA dimensions");
            ok = false;
            break;
        }
        if (c.mla() && c.attn_layer(l)) {
            // DeepSeek layouts keep the rotary dims in adjacent pairs (VGRE's own
            // convention), so only the per-head [nope | rope] → [rope | nope] order
            // and the transposes change.
            const int Rk = c.kv_lora_rank, Rd = c.qk_rope_dim, NP = c.qk_nope_dim, VD = c.v_head_dim;
            const int Dq = NP + Rd;
            auto queryRows = [&](const std::vector<float>& w, int64_t cols) {
                std::vector<float> out(w.size());
                for (int h = 0; h < H; ++h)
                    for (int i = 0; i < Dq; ++i) {
                        const int srcRow = h * Dq + (i < Rd ? NP + i : i - Rd);
                        std::memcpy(&out[((size_t)h * Dq + i) * cols], &w[(size_t)srcRow * cols], sizeof(float) * cols);
                    }
                return out;
            };
            const bool ckptQa = !nm.q_a.empty() && rd.info(src(l, nm.q_a)) != nullptr;
            if ((c.q_lora_rank > 0) != ckptQa) {
                VGRE_LOG_ERROR("llama_loader", c.q_lora_rank > 0 ? "q_lora_rank set but checkpoint has no q_a projection"
                                                                 : "checkpoint has a query bottleneck — set q_lora_rank");
                ok = false;
                break;
            }
            const int qin = ckptQa ? c.q_lora_rank : D;
            if (ckptQa) {
                auto w = loadMat(src(l, nm.q_a), R, C);
                if (ok && (R != c.q_lora_rank || C != D)) { VGRE_LOG_ERROR("llama_loader", "q_a shape"); ok = false; }
                if (ok) put(vp(l, "q_a"), transpose(w, R, C));
                loadNorm(src(l, nm.q_a_norm), vp(l, "q_a_norm_g"));
            }
            { auto w = loadMat(src(l, ckptQa ? nm.q_b : nm.q), R, C);
              if (ok && (R != (int64_t)H * Dq || C != qin)) { VGRE_LOG_ERROR("llama_loader", "query projection shape (heads × (nope+rope))"); ok = false; }
              if (ok) put(vp(l, "Wq"), transpose(queryRows(w, C), R, C)); }
            { auto w = loadMat(src(l, nm.kv_a_mqa), R, C);
              if (ok && (R != Rk + Rd || C != D)) { VGRE_LOG_ERROR("llama_loader", "kv_a_proj_with_mqa shape (kv_lora_rank + rope)"); ok = false; }
              if (ok) {
                  put(vp(l, "kv_a"), transpose(std::vector<float>(w.begin(), w.begin() + (long)Rk * D), Rk, D));
                  put(vp(l, "k_pe"), transpose(std::vector<float>(w.begin() + (long)Rk * D, w.end()), Rd, D));
              } }
            loadNorm(src(l, nm.kv_a_norm), vp(l, "kv_a_norm_g"));
            std::vector<float> uk((size_t)Rk * H * NP), uv((size_t)Rk * H * VD);
            if (!nm.kv_b.empty() && rd.info(src(l, nm.kv_b))) {
                auto w = loadMat(src(l, nm.kv_b), R, C);
                if (ok && (R != (int64_t)H * (NP + VD) || C != Rk)) { VGRE_LOG_ERROR("llama_loader", "kv_b_proj shape"); ok = false; }
                if (ok)
                    for (int h = 0; h < H; ++h)
                        for (int r = 0; r < Rk; ++r) {
                            for (int n = 0; n < NP; ++n)
                                uk[(size_t)r * H * NP + (size_t)h * NP + n] = w[((size_t)h * (NP + VD) + n) * Rk + r];
                            for (int v = 0; v < VD; ++v)
                                uv[(size_t)r * H * VD + (size_t)h * VD + v] = w[((size_t)h * (NP + VD) + NP + v) * Rk + r];
                        }
            } else {                                         // llama.cpp split k_b / v_b
                const auto* tk = nm.k_b.empty() ? nullptr : rd.info(src(l, nm.k_b));
                const auto* tv = nm.v_b.empty() ? nullptr : rd.info(src(l, nm.v_b));
                Literal lk, lv;
                if (!tk || !tv || tk->shape != std::vector<int64_t>{H, Rk, NP} || tv->shape != std::vector<int64_t>{H, VD, Rk} ||
                    !rd.load(src(l, nm.k_b), lk) || !rd.load(src(l, nm.v_b), lv)) {
                    VGRE_LOG_ERROR("llama_loader", "latent up-projection (kv_b, or k_b [H,latent,nope] + v_b [H,v,latent]) missing or misshaped");
                    ok = false;
                } else {
                    for (int h = 0; h < H; ++h)
                        for (int r = 0; r < Rk; ++r) {
                            for (int n = 0; n < NP; ++n)
                                uk[(size_t)r * H * NP + (size_t)h * NP + n] = lk.data[((size_t)h * Rk + r) * NP + n];
                            for (int v = 0; v < VD; ++v)
                                uv[(size_t)r * H * VD + (size_t)h * VD + v] = lv.data[((size_t)h * VD + v) * Rk + r];
                        }
                }
            }
            if (ok) { put(vp(l, "W_uk"), uk); put(vp(l, "W_uv"), uv); }
        }
        if (ssmL) {
            const int64_t W = c.ssm_in_dim(), Cd = c.ssm_conv_dim(), In = c.ssm_inner(), Hs = c.ssm_heads;
            const bool mamba2 = mixer != 'g';
            if (nm.gdn_in.empty() || (mamba2 && nm.ssm_D.empty())) {
                VGRE_LOG_ERROR("llama_loader", std::string("this checkpoint format has no ") +
                                               (mamba2 ? "Mamba-2" : "Gated DeltaNet") + " layers");
                ok = false;
                break;
            }
            const bool ckptConvB = !nm.ssm_conv_b.empty() && rd.info(src(l, nm.ssm_conv_b)) != nullptr;
            if (c.ssm_conv_bias != ckptConvB) {
                VGRE_LOG_ERROR("llama_loader", ckptConvB ? "the checkpoint has a convolution bias — set ssm_conv_bias"
                                                         : "the checkpoint's convolutions have no bias — set ssm_conv_bias=false");
                ok = false;
                break;
            }
            auto exact = [&](const std::string& n, int64_t rows, int64_t cols) {
                auto w = loadMat(src(l, n), R, C);
                if (ok && R * C != rows * cols) {
                    VGRE_LOG_ERROR("llama_loader", "shape of " + src(l, n) + " does not match the Gated DeltaNet sizes");
                    ok = false;
                }
                return w;
            };
            { auto w = exact(nm.gdn_in, W, D); if (ok) put(vp(l, "ssm_in"), transpose(w, W, D)); }
            { auto w = exact(nm.gdn_conv, Cd, c.ssm_conv); if (ok) put(vp(l, "ssm_conv_w"), w); }
            if (ckptConvB) { auto w = exact(nm.ssm_conv_b, Cd, 1); if (ok) put(vp(l, "ssm_conv_b"), w); }
            { auto w = exact(nm.gdn_dt, c.ssm_kda ? In : Hs, 1); if (ok) put(vp(l, "ssm_dt_bias"), w); }
            if (c.ssm_kda) {
                const int64_t Rk = c.ssm_head_dim;
                if (nm.kda_fb.empty()) {
                    VGRE_LOG_ERROR("llama_loader", "ssm_kda is set but this checkpoint format has no Kimi Delta Attention");
                    ok = false;
                    break;
                }
                { auto w = exact(nm.kda_fb, In, Rk); if (ok) put(vp(l, "ssm_x"), transpose(w, In, Rk)); }
                { auto w = exact(nm.kda_gb, In, Rk); if (ok) put(vp(l, "ssm_dt"), transpose(w, In, Rk)); }
            }
            { auto w = exact(nm.gdn_A_log, Hs, 1); if (ok) put(vp(l, "ssm_A_log"), w); }
            if (mamba2) { auto w = exact(nm.ssm_D, Hs, 1); if (ok) put(vp(l, "ssm_D"), w); }
            const bool normL = !mamba2 || c.ssm_norm_mode != 1;
            const bool ckptNorm = !nm.gdn_norm.empty() && rd.info(src(l, nm.gdn_norm)) != nullptr;
            if (normL != ckptNorm) {
                VGRE_LOG_ERROR("llama_loader", ckptNorm ? "the checkpoint has a gated SSM norm — set ssm_norm_mode 0 or 2"
                                                        : "the checkpoint has no gated SSM norm — set ssm_norm_mode=1");
                ok = false;
                break;
            }
            if (normL) { auto w = exact(nm.gdn_norm, mamba2 ? In : c.ssm_head_dim, 1); if (ok) put(vp(l, "ssm_norm_g"), w); }
            { auto w = exact(nm.gdn_out, D, In); if (ok) put(vp(l, "ssm_out"), transpose(w, D, In)); }
        }
        if (c.attn_layer(l) && !c.mla()) {
        loadHeads(src(l, nm.q), vp(l, "Wq"), H,   ropePermute);   // query: H heads
        if (ownKV) {
            loadHeads(src(l, nm.k), vp(l, "Wk"), KVH, ropePermute);   // key:   KVH heads (RoPE)
            // value: KVH heads (no RoPE). With k_eq_v the values are the key
            // projection (o_proj is permuted below to undo the key permute).
            if (!c.k_eq_v(l)) loadHeads(src(l, nm.v), vp(l, "Wv"), KVH, false);
        }
        }
        if (!gdnL && c.attn_out_gate) {                   // output gate (head order, no RoPE permute)
            if (nm.attn_gate.empty() || !rd.info(src(l, nm.attn_gate))) {
                VGRE_LOG_ERROR("llama_loader", "attn_out_gate set but the checkpoint has no attention output gate");
                ok = false;
                break;
            }
            auto w = loadMat(src(l, nm.attn_gate), R, C);
            if (ok && (R != (int64_t)H * hd || C != D)) { VGRE_LOG_ERROR("llama_loader", "attention gate shape"); ok = false; }
            if (ok) put(vp(l, "attn_gate"), transpose(w, R, C));
        }
        if (!gdnL) { auto w = loadMat(src(l, nm.o),    R, C);
          if (ok) {
              auto wt = transpose(w, R, C);                     // [H*hd, D]
              // k_eq_v: the values are the (permuted) key projection, so the
              // attention output comes out in the permuted per-head order too —
              // permute o_proj's input rows to match.
              // (A KV-sharing layer reads a source layer of its own kind.)
              if (ropePermute && c.k_eq_v(l)) wt = ropePermuteRows(wt, H, hd, D, rotDim);
              put(vp(l, "Wo"), wt);
          } }
        // Q/K/V bias (Qwen2): load iff the model was built with attn_bias; a
        // bias-bearing checkpoint loaded into a bias-less model fails clearly.
        const bool ckptHasBias = rd.info(src(l, nm.qb)) != nullptr;
        if (ckptHasBias && !c.attn_bias) {
            VGRE_LOG_ERROR("llama_loader", "checkpoint has attention bias — construct the model with attn_bias=true");
            ok = false;
        } else if (c.attn_bias && !gdnL) {
            if (!ckptHasBias) { VGRE_LOG_ERROR("llama_loader", "attn_bias set but checkpoint has no q bias"); ok = false; }
            else { loadBias(src(l, nm.qb), vp(l, "bq"), H,   ropePermute);
                   loadBias(src(l, nm.kb), vp(l, "bk"), KVH, ropePermute);
                   loadBias(src(l, nm.vb), vp(l, "bv"), KVH, false); }
        }
        // BitNet SubLN gains (1-D, no transpose) — loaded iff the model was built
        // with sub_norm and the checkpoint carries them (both must agree).
        if (c.sub_norm) {
            const bool hasSub = rd.info(src(l, nm.attn_sub)) != nullptr;
            if (!hasSub) { VGRE_LOG_ERROR("llama_loader", "sub_norm set but checkpoint has no " + src(l, nm.attn_sub)); ok = false; }
            else { put(vp(l, "attn_sub_g"), loadMat(src(l, nm.attn_sub), R, C));
                   put(vp(l, "ffn_sub_g"),  loadMat(src(l, nm.ffn_sub),  R, C)); }
        }
        // Mixture of experts: present in the checkpoint iff the model was built with it.
        const bool ckptMoe = !nm.router.empty() && rd.info(src(l, nm.router)) != nullptr;
        if (c.moe_layer(l) != ckptMoe) {
            VGRE_LOG_ERROR("llama_loader", "layer " + std::to_string(l) +
                           (c.moe_layer(l) ? ": the model expects an expert router the checkpoint does not have"
                                           : ": checkpoint has a mixture-of-experts layer here — check n_expert / moe_layer_start"));
            ok = false;
            break;
        }
        if (c.moe_layer(l) && c.moe_gate_input != nm.gate_input) {
            VGRE_LOG_ERROR("llama_loader", nm.gate_input ? "this checkpoint's experts gate their input — set moe_gate_input"
                                                         : "moe_gate_input is set but this checkpoint gates expert outputs");
            ok = false;
            break;
        }
        if (c.moe_layer(l)) {
            const int E = c.n_expert, FE = c.moe_ff();
            { auto w = loadMat(src(l, nm.router), R, C);
              if (ok && (R != E || C != D)) { VGRE_LOG_ERROR("llama_loader", "router shape (n_expert) at layer " + std::to_string(l)); ok = false; }
              if (ok) put(vp(l, "router"), transpose(w, R, C)); }
            // One expert matrix [rows, cols] (HF/GGUF [out, in]) → VGRE [in, out].
            auto expert = [&](const std::string& suffix, int e, int64_t rows, int64_t cols, const std::string& dstName) {
                if (!ok) return;
                if (!nm.exps_stacked) {
                    std::string n = suffix;
                    n.replace(n.find("{e}"), 3, std::to_string(e));
                    auto w = loadMat(src(l, n), R, C);
                    if (ok && (R != rows || C != cols)) { VGRE_LOG_ERROR("llama_loader", "expert shape for " + src(l, n)); ok = false; }
                    if (ok) put(dstName, transpose(w, rows, cols));
                    return;
                }
                const std::string n = src(l, suffix);
                const auto* ti = rd.info(n);
                if (!ti || ti->shape.size() != 3 || ti->shape[0] != E || ti->shape[1] != rows || ti->shape[2] != cols) {
                    VGRE_LOG_ERROR("llama_loader", "stacked expert tensor shape for " + n); ok = false; return;
                }
                Literal lit;
                if (!rd.load(n, lit)) { VGRE_LOG_ERROR("llama_loader", "cannot read " + n); ok = false; return; }
                const size_t per = (size_t)rows * cols;
                std::vector<float> one(lit.data.begin() + (long)(per * e), lit.data.begin() + (long)(per * (e + 1)));
                put(dstName, transpose(one, rows, cols));
            };
            if (!nm.exp_gate_up_rows.empty() && rd.info(src(l, nm.exp_gate_up_rows))) {
                // Fused (out, in) experts: gate_up [E, 2F, D] → gate = rows [0, F), up = [F, 2F).
                const auto* tg = rd.info(src(l, nm.exp_gate_up_rows));
                Literal gu;
                if (tg->shape != std::vector<int64_t>{E, 2 * (int64_t)FE, D} || !rd.load(src(l, nm.exp_gate_up_rows), gu)) {
                    VGRE_LOG_ERROR("llama_loader", "fused expert gate_up (shape n_expert x 2*expert_ff x d_model) at layer " +
                                                       std::to_string(l));
                    ok = false;
                    break;
                }
                for (int e = 0; e < E && ok; ++e) {
                    const std::string ep = "experts." + std::to_string(e) + ".";
                    const float* base = gu.data.data() + (size_t)e * 2 * FE * D;
                    put(vp(l, ep + "Wgate"), transpose(std::vector<float>(base, base + (size_t)FE * D), FE, D));
                    put(vp(l, ep + "Wup"), transpose(std::vector<float>(base + (size_t)FE * D, base + (size_t)2 * FE * D), FE, D));
                    expert(nm.exp_down, e, D, FE, vp(l, ep + "Wdown"));
                }
            } else if (!nm.exp_gate_up.empty()) {
                // Fused (in, out) experts: gate_up [E, D, 2F] → gate = columns [0, F),
                // up = [F, 2F); down [E, F, D] is already VGRE's [in, out].
                const auto* tg = rd.info(src(l, nm.exp_gate_up));
                const auto* td = rd.info(src(l, nm.exp_down));
                Literal gu, dn;
                if (!tg || !td || tg->shape != std::vector<int64_t>{E, D, 2 * (int64_t)FE} ||
                    td->shape != std::vector<int64_t>{E, FE, D} || !rd.load(src(l, nm.exp_gate_up), gu) ||
                    !rd.load(src(l, nm.exp_down), dn)) {
                    VGRE_LOG_ERROR("llama_loader", "fused expert tensors (shape n_expert x d_model x 2*expert_ff) at layer " +
                                                       std::to_string(l));
                    ok = false;
                    break;
                }
                for (int e = 0; e < E; ++e) {
                    const std::string ep = "experts." + std::to_string(e) + ".";
                    std::vector<float> g((size_t)D * FE), u((size_t)D * FE);
                    const float* base = gu.data.data() + (size_t)e * D * 2 * FE;
                    for (int d = 0; d < D; ++d)
                        for (int f = 0; f < FE; ++f) {
                            g[(size_t)d * FE + f] = base[(size_t)d * 2 * FE + f];
                            u[(size_t)d * FE + f] = base[(size_t)d * 2 * FE + FE + f];
                        }
                    put(vp(l, ep + "Wgate"), g);
                    put(vp(l, ep + "Wup"), u);
                    put(vp(l, ep + "Wdown"), std::vector<float>(dn.data.begin() + (long)((size_t)e * FE * D),
                                                                dn.data.begin() + (long)((size_t)(e + 1) * FE * D)));
                }
            }
            const bool fusedRows = !nm.exp_gate_up_rows.empty() && rd.info(src(l, nm.exp_gate_up_rows));
            for (int e = 0; e < E && ok && nm.exp_gate_up.empty() && !fusedRows; ++e) {
                const std::string ep = "experts." + std::to_string(e) + ".";
                expert(nm.exp_gate, e, FE, D, vp(l, ep + "Wgate"));
                expert(nm.exp_up,   e, FE, D, vp(l, ep + "Wup"));
                expert(nm.exp_down, e, D, FE, vp(l, ep + "Wdown"));
            }
            // Gemma 4 MoE block: router input gain, per-expert scale and the extra norms.
            const bool ckptPar = !nm.router_scale.empty() && rd.info(src(l, nm.router_scale)) != nullptr;
            if (ok && c.moe_parallel_dense != ckptPar) {
                VGRE_LOG_ERROR("llama_loader", c.moe_parallel_dense ? "moe_parallel_dense set but checkpoint has no Gemma 4 MoE block"
                                                                    : "checkpoint has a Gemma 4 MoE block — set moe_parallel_dense");
                ok = false;
            }
            if (ok && ckptPar) {
                loadNorm(src(l, nm.router_scale), vp(l, "router_scale"));
                auto w = loadMat(src(l, nm.expert_scale), R, C);
                if (ok && R * C != E) { VGRE_LOG_ERROR("llama_loader", "per-expert scale shape"); ok = false; }
                if (ok) put(vp(l, "expert_scale"), w);
                loadNorm(src(l, nm.pre_ffn2), vp(l, "pre_ffn2_g"));
                loadNorm(src(l, nm.post_ffn1), vp(l, "post_ffn1_g"));
                loadNorm(src(l, nm.post_ffn2), vp(l, "post_ffn2_g"));
            }
            const bool ckptBias = !nm.router_bias.empty() && rd.info(src(l, nm.router_bias)) != nullptr;
            if (ok && c.moe_selection_bias != ckptBias) {
                VGRE_LOG_ERROR("llama_loader", c.moe_selection_bias ? "moe_selection_bias set but checkpoint has no expert score bias"
                                                                    : "checkpoint has an expert score bias — set moe_selection_bias");
                ok = false;
            }
            if (ok && ckptBias) {
                auto w = loadMat(src(l, nm.router_bias), R, C);
                if (ok && R * C != E) { VGRE_LOG_ERROR("llama_loader", "expert score bias shape"); ok = false; }
                if (ok) put(vp(l, "router_bias"), w);
            }
            const bool ckptShared = !nm.sh_gate.empty() && rd.info(src(l, nm.sh_gate)) != nullptr;
            if ((c.shared_ff > 0) != ckptShared) {
                VGRE_LOG_ERROR("llama_loader", c.shared_ff > 0 ? "shared_ff set but checkpoint has no shared expert"
                                                               : "checkpoint has a shared expert — set shared_ff");
                ok = false;
            }
            const bool ckptShGate = !nm.shexp_gate.empty() && rd.info(src(l, nm.shexp_gate)) != nullptr;
            if (ok && c.shared_expert_gate != ckptShGate) {
                VGRE_LOG_ERROR("llama_loader", c.shared_expert_gate ? "shared_expert_gate set but checkpoint has no shared-expert gate"
                                                                    : "checkpoint has a shared-expert gate — set shared_expert_gate");
                ok = false;
            }
            if (ok && ckptShGate) {
                auto w = loadMat(src(l, nm.shexp_gate), R, C);
                if (ok && R * C != D) { VGRE_LOG_ERROR("llama_loader", "shared-expert gate shape"); ok = false; }
                if (ok) put(vp(l, "shexp_gate"), w);                  // [1,D] / [D] → [D,1]: same order
            }
            if (ok && c.shared_ff > 0) {
                { auto w = loadMat(src(l, nm.sh_gate), R, C); if (ok) put(vp(l, "Wgate"), transpose(w, R, C)); }
                { auto w = loadMat(src(l, nm.sh_up),   R, C); if (ok) put(vp(l, "Wup"),   transpose(w, R, C)); }
                { auto w = loadMat(src(l, nm.sh_down), R, C); if (ok) put(vp(l, "Wdown"), transpose(w, R, C)); }
            }
            continue;
        }
        { auto w = loadMat(src(l, nm.gate), R, C); if (ok) put(vp(l, "Wgate"), transpose(w, R, C)); }
        { auto w = loadMat(src(l, nm.up),   R, C); if (ok) put(vp(l, "Wup"),   transpose(w, R, C)); }
        { auto w = loadMat(src(l, nm.down), R, C); if (ok) put(vp(l, "Wdown"), transpose(w, R, C)); }
    }
    if (!ok) return false;

    if (c.mtp_layers > 0) {
        if (nm.mtp_enorm.empty() || nm.mtp_hnorm.empty() || nm.mtp_eh_proj.empty() ||
            nm.mtp_head_norm.empty() || c.mtp_ref_layer() < 0 || c.mixer_of(c.mtp_ref_layer()) != 'a') {
            VGRE_LOG_ERROR("llama_loader", "native MTP needs mapped auxiliary tensors and a full-attention reference block");
            return false;
        }

        // MTP blocks use the same decoder parameter layout as their source
        // architecture. Load each through the ordinary shape-checked mapper,
        // then transfer every decoder parameter into the corresponding module.
        Config mc = c;
        mc.n_layer = 1;
        mc.mtp_layers = 0;
        mc.layer_mixers = "a";
        const bool mtpMoe = c.moe_layer(c.mtp_ref_layer());
        mc.layer_ffns = mtpMoe ? "e" : "f";
        if (!mtpMoe && mc.moe()) {
            mc.n_expert = 0; mc.n_expert_used = 0; mc.expert_ff = 0;
            mc.shared_ff = 0; mc.shared_expert_gate = false;
            mc.moe_sigmoid = false; mc.moe_selection_bias = false;
            mc.moe_norm_topk = false; mc.moe_gate_input = false;
        }
        // The copied block is explicitly marked 'e' or 'f' in layer_ffns,
        // so its local one-layer schedule starts at layer zero regardless of
        // where the source architecture begins routing experts.
        mc.moe_layer_start = 0;
        mc.moe_layer_step = 1;
        mc.kv_shared_layers = 0;
        mc.global_head_dim = 0;
        mc.global_kv_heads = 0;
        mc.global_k_eq_v = false;
        mc.global_rope_dim = 0;

        for (int j = 0; j < c.mtp_layers; ++j) {
            const int layer = Ln + j;
            const std::string sourceLayerPrefix = nm.mtp_block_prefix.empty()
                ? nm.prefix + std::to_string(layer) + "."
                : nm.mtp_block_prefix + std::to_string(j) + ".";
            const std::string auxPrefix = nm.mtp_aux_prefix.empty()
                ? sourceLayerPrefix : nm.mtp_aux_prefix;
            const std::string en = auxPrefix + nm.mtp_enorm;
            const std::string hn = auxPrefix + nm.mtp_hnorm;
            const std::string eh = auxPrefix + nm.mtp_eh_proj;
            const std::string headNorm = auxPrefix + nm.mtp_head_norm;
            if (!rd.info(en) || !rd.info(hn) || !rd.info(eh) || !rd.info(headNorm)) {
                VGRE_LOG_ERROR("llama_loader", "MTP module " + std::to_string(j) +
                                                   " is missing enorm, hnorm, eh_proj, or shared-head norm");
                return false;
            }

            LlamaNames mtpNames = nm;
            if (!nm.mtp_block_prefix.empty()) {
                mtpNames.prefix = nm.mtp_block_prefix;
                mtpNames.source_layer_offset = j;
            } else {
                mtpNames.source_layer_offset = layer;
            }
            GPT block(mc);
            if (!loadLlamaCore(block, rd, mtpNames, ropePermute)) return false;

            std::unordered_map<std::string, Var> blockParams;
            for (auto& [name, p] : block.named_parameters()) blockParams.emplace(name, p);
            std::unordered_map<std::string, Var> modelParams;
            for (auto& [name, p] : model.named_parameters()) modelParams.emplace(name, p);
            const std::string dstPrefix = "mtp." + std::to_string(j) + ".";
            for (const auto& [name, source] : blockParams) {
                if (name.rfind("layers.0.", 0) != 0) continue;
                const std::string destination = dstPrefix + "block." + name.substr(9);
                const auto it = modelParams.find(destination);
                if (it == modelParams.end() || it->second->size() != source->size()) {
                    VGRE_LOG_ERROR("llama_loader", "MTP decoder parameter shape/name mismatch for " + destination);
                    return false;
                }
                it->second->data = source->data;
            }

            auto loadAux = [&](const std::string& name, const std::string& destination, int64_t rows, int64_t cols,
                               bool transposeMatrix) {
                const auto* ti = rd.info(name);
                Literal value;
                if (!ti || !rd.load(name, value)) {
                    VGRE_LOG_ERROR("llama_loader", "missing/bad MTP tensor " + name);
                    return false;
                }
                int64_t R = 1, C = 1;
                if (ti->shape.size() == 1) { R = ti->shape[0]; C = 1; }
                else if (ti->shape.size() == 2) { R = ti->shape[0]; C = ti->shape[1]; }
                else {
                    VGRE_LOG_ERROR("llama_loader", "unexpected rank for MTP tensor " + name);
                    return false;
                }
                if (R != rows || C != cols) {
                    VGRE_LOG_ERROR("llama_loader", "shape mismatch for MTP tensor " + name);
                    return false;
                }
                auto it = modelParams.find(destination);
                if (it == modelParams.end()) {
                    VGRE_LOG_ERROR("llama_loader", "no VGRE MTP parameter " + destination);
                    return false;
                }
                auto data = transposeMatrix ? transpose(value.data, R, C) : std::move(value.data);
                if (nm.norm_plus_one && destination.size() >= 2 && destination.compare(destination.size() - 2, 2, "_g") == 0)
                    for (float& gain : data) gain += 1.0f;
                if ((int64_t)data.size() != it->second->size()) {
                    VGRE_LOG_ERROR("llama_loader", "MTP destination size mismatch for " + destination);
                    return false;
                }
                it->second->data = data;
                return true;
            };

            if (!loadAux(en, dstPrefix + "enorm_g", D, 1, false) ||
                !loadAux(hn, dstPrefix + "hnorm_g", D, 1, false) ||
                !loadAux(eh, dstPrefix + "eh_proj", D, 2LL * D, true) ||
                !loadAux(headNorm, dstPrefix + "head_norm_g", D, 1, false))
                return false;

            // Some GGUF converters preserve separate MTP embedding/head tensors.
            // VGRE shares those with the trunk, so accept only exact copies.
            for (const auto& optional : {std::pair<std::string, std::string>{nm.mtp_embed, nm.embed},
                                          std::pair<std::string, std::string>{nm.mtp_head, nm.lmhead}}) {
                if (optional.first.empty()) continue;
                const std::string name = auxPrefix + optional.first;
                if (!rd.info(name)) continue;
                Literal copy, shared;
                if (!rd.load(name, copy) || !rd.load(optional.second, shared) || copy.data != shared.data) {
                    VGRE_LOG_ERROR("llama_loader", "MTP embedding/output copy differs from the shared trunk tensor: " + name);
                    return false;
                }
            }
        }
    }
    return true;
}

// A reader view that also exposes row slices of fused tensors under their own
// names: Phi-3 stores Q/K/V as one `qkv_proj` [(H+2·KVH)·hd, D] and gate/up as one
// `gate_up_proj` [2F, D]; registering "q" = rows [0, H·hd) etc. lets the shared
// Llama loader read them like separate projections.
template <class Reader>
class FusedView {
public:
    struct Info { std::vector<int64_t> shape; };
    explicit FusedView(Reader& rd) : rd_(rd) {}
    void addSlice(const std::string& name, const std::string& source, int64_t row0, int64_t rows) {
        slices_[name] = Slice{source, row0, rows, {}};
    }
    // A tensor computed from the underlying reader on load (`fn` fills the data).
    void addDerived(const std::string& name, std::vector<int64_t> shape, std::function<bool(std::vector<float>&)> fn) {
        derived_[name] = Derived{Info{std::move(shape)}, std::move(fn)};
    }
    const Info* info(const std::string& name) {
        if (auto d = derived_.find(name); d != derived_.end()) return &d->second.info;
        auto it = slices_.find(name);
        if (it != slices_.end()) {
            const auto* src = rd_.info(it->second.source);
            if (!src || src->shape.size() != 2 || it->second.row0 + it->second.rows > src->shape[0]) return nullptr;
            it->second.info.shape = {it->second.rows, src->shape[1]};
            return &it->second.info;
        }
        const auto* ti = rd_.info(name);
        if (!ti) return nullptr;
        Info& cached = plain_[name];
        cached.shape = ti->shape;
        return &cached;
    }
    bool load(const std::string& name, Literal& out) {
        if (auto d = derived_.find(name); d != derived_.end()) {
            out = Literal{};
            out.shape = Shape{d->second.info.shape};
            int64_t n = 1;
            for (int64_t v : d->second.info.shape) n *= v;
            return d->second.fn(out.data) && (int64_t)out.data.size() == n;
        }
        auto it = slices_.find(name);
        if (it == slices_.end()) return rd_.load(name, out);
        Literal whole;
        const auto* src = rd_.info(it->second.source);
        if (!src || !rd_.load(it->second.source, whole) || src->shape.size() != 2) return false;
        const int64_t C = src->shape[1];
        const Slice& sl = it->second;
        if (sl.row0 + sl.rows > src->shape[0]) return false;
        out = Literal{};
        out.shape = Shape{{sl.rows, C}};
        out.data.assign(whole.data.begin() + (long)(sl.row0 * C), whole.data.begin() + (long)((sl.row0 + sl.rows) * C));
        return true;
    }
private:
    struct Slice { std::string source; int64_t row0, rows; Info info; };
    struct Derived { Info info; std::function<bool(std::vector<float>&)> fn; };
    Reader& rd_;
    std::unordered_map<std::string, Slice> slices_;
    std::unordered_map<std::string, Derived> derived_;
    std::unordered_map<std::string, Info> plain_;
};

// Register the Phi-3 fused-tensor slices for every layer: `<prefix><l>.<qkv>`
// splits into q/k/v and `<prefix><l>.<gateUp>` into gate/up (gate first, as in
// Hugging Face's Phi3MLP and llama.cpp's swiglu split). Returns false when the
// fused shapes do not match the model's configuration.
template <class Reader>
bool addPhi3Slices(FusedView<Reader>& view, Reader& rd, const Config& c, const std::string& prefix,
                   const std::string& qkv, const std::string& gateUp) {
    const int64_t hd = c.head_dim(), H = c.n_head, KVH = c.kv_heads(), F = c.ff();
    for (int l = 0; l < c.n_layer; ++l) {
        const std::string base = prefix + std::to_string(l) + ".";
        const auto* tq = rd.info(base + qkv);
        const auto* tg = rd.info(base + gateUp);
        if (!tq || !tg || tq->shape.size() != 2 || tg->shape.size() != 2 ||
            tq->shape[0] != (H + 2 * KVH) * hd || tg->shape[0] != 2 * F) {
            VGRE_LOG_ERROR("phi3_loader", "fused qkv/gate_up shapes do not match the model configuration at layer " +
                                              std::to_string(l));
            return false;
        }
        view.addSlice(base + "split.q", base + qkv, 0, H * hd);
        view.addSlice(base + "split.k", base + qkv, H * hd, KVH * hd);
        view.addSlice(base + "split.v", base + qkv, (H + KVH) * hd, KVH * hd);
        view.addSlice(base + "split.gate", base + gateUp, 0, F);
        view.addSlice(base + "split.up", base + gateUp, F, F);
    }
    return true;
}

// Qwen3-Next / Qwen3.5 checkpoint layouts.
enum class QwenNextFmt { HfNext, HfQwen35, GgufNext, GgufQwen35 };

// Register VGRE-layout views of every layer of a Qwen3-Next / Qwen3.5 checkpoint:
//  * attention layers: "split.q" and "split.gate" — the query projection stores
//    each head as [query | output gate] rows;
//  * Gated DeltaNet layers: "gdn.in" = [q k v | z | b | a] rows ([out, in]),
//    "gdn.conv" [conv_dim, K], "gdn.dt", "gdn.A_log", "gdn.norm", "gdn.out" [D, inner].
// Hugging Face Qwen3-Next fuses q/k/v/z (and b/a) per key head; Qwen3.5 stores them
// separately; llama.cpp's Qwen3-Next GGUF has a flat attn_qkv + attn_gate (z) and the
// grouped ssm_ba, its Qwen3.5 GGUF orders value heads j-major (head j·Hk + kh holds
// Hugging Face head kh·r + j, r = value heads per key head) — undone here — and
// may merge attn_qkv|attn_gate and ssm_beta|ssm_alpha. GGUF stores A as -exp(A_log).
template <class Reader>
bool addQwenNextViews(FusedView<Reader>& view, Reader& rd, const Config& c, const std::string& pre,
                      QwenNextFmt fmt, int sourceLayerOffset = 0) {
    const int64_t D = c.d_model, H = c.n_head, hd = c.head_dim();
    const int64_t Hv = c.ssm_heads, dv = c.ssm_head_dim, Hk = c.ssm_groups, dk = c.ssm_state;
    const int64_t r = Hk > 0 ? Hv / Hk : 1, Kd = Hk * dk, Vd = Hv * dv, Cd = 2 * Kd + Vd, K = c.ssm_conv;
    const bool gguf = fmt == QwenNextFmt::GgufNext || fmt == QwenNextFmt::GgufQwen35;
    const bool tiled = fmt == QwenNextFmt::GgufQwen35;
    auto err = [](const std::string& m) { VGRE_LOG_ERROR("qwen3next_loader", m); return false; };
    auto has = [&rd](const std::string& n) { return rd.info(n) != nullptr; };
    // Read tensor `n`, checking its element count.
    auto read = [&rd](const std::string& n, int64_t numel, std::vector<float>& out) {
        Literal lit;
        if (!rd.info(n) || !rd.load(n, lit) || (int64_t)lit.data.size() != numel) {
            VGRE_LOG_ERROR("qwen3next_loader", "missing or misshaped tensor " + n);
            return false;
        }
        out = std::move(lit.data);
        return true;
    };
    // Hv consecutive blocks of `blk` floats in llama.cpp Qwen3.5 order → HF order.
    auto untile = [Hv, Hk, r](const float* in, float* out, int64_t blk) {
        for (int64_t kh = 0; kh < Hk; ++kh)
            for (int64_t j = 0; j < r; ++j)
                std::memcpy(out + (kh * r + j) * blk, in + (j * Hk + kh) * blk, sizeof(float) * (size_t)blk);
    };
    for (int l = 0; l < c.n_layer; ++l) {
        const std::string b = pre + std::to_string(l + sourceLayerOffset) + ".";
        const char mixer = c.mixer_of(l);
        if (mixer == 'a') {
            const std::string qn = b + (gguf ? "attn_q.weight" : "self_attn.q_proj.weight");
            const auto* tq = rd.info(qn);
            if (!tq) return err("layer " + std::to_string(l) + ": no attention block here — check layer_mixers");
            if (!c.attn_out_gate) return err("Qwen3-Next / Qwen3.5 attention has an output gate — set attn_out_gate");
            if (tq->shape.size() != 2 || tq->shape[0] != 2 * H * hd || tq->shape[1] != D)
                return err("query projection shape at layer " + std::to_string(l) + " (heads x 2·head_dim)");
            for (int part = 0; part < 2; ++part)
                view.addDerived(b + (part ? "split.gate" : "split.q"), {H * hd, D}, [&rd, qn, H, hd, D, part](std::vector<float>& o) {
                    Literal lit;
                    if (!rd.load(qn, lit) || (int64_t)lit.data.size() != 2 * H * hd * D) return false;
                    o.resize((size_t)(H * hd * D));
                    for (int64_t h = 0; h < H; ++h)
                        std::memcpy(&o[(size_t)(h * hd * D)], &lit.data[(size_t)((h * 2 + part) * hd * D)],
                                    sizeof(float) * (size_t)(hd * D));
                    return true;
                });
            continue;
        }
        if (mixer != 'g') return err("layer " + std::to_string(l) + ": Qwen3-Next layers are attention or Gated DeltaNet");
        const std::string lin = gguf ? b : b + "linear_attn.";
        const bool present = gguf ? (has(b + "attn_qkv.weight") || has(b + "attn_qkv_gate.weight") || has(b + "ssm_in.weight"))
                                  : (has(lin + "in_proj_qkvz.weight") || has(lin + "in_proj_qkv.weight"));
        if (!present) return err("layer " + std::to_string(l) + ": no Gated DeltaNet block here — check layer_mixers");
        const int64_t W = Cd + Vd + 2 * Hv;
        view.addDerived(b + "gdn.in", {W, D}, [=, &rd](std::vector<float>& o) {
            o.assign((size_t)(W * D), 0.0f);
            float* q = o.data();
            float* k = q + Kd * D;
            float* v = k + Kd * D;
            float* z = v + Vd * D;
            float* bb = z + Vd * D;
            float* aa = bb + Hv * D;
            std::vector<float> t, u;
            // The per-key-head fused [q k v z] layout (HF Qwen3-Next in_proj_qkvz / old GGUF ssm_in).
            auto fromQkvz = [&](const std::vector<float>& w) {
                const int64_t blk = 2 * dk + 2 * r * dv;
                for (int64_t kh = 0; kh < Hk; ++kh) {
                    const float* s = &w[(size_t)(kh * blk * D)];
                    std::memcpy(q + kh * dk * D, s, sizeof(float) * (size_t)(dk * D));
                    std::memcpy(k + kh * dk * D, s + dk * D, sizeof(float) * (size_t)(dk * D));
                    std::memcpy(v + kh * r * dv * D, s + 2 * dk * D, sizeof(float) * (size_t)(r * dv * D));
                    std::memcpy(z + kh * r * dv * D, s + (2 * dk + r * dv) * D, sizeof(float) * (size_t)(r * dv * D));
                }
            };
            auto fromBaGrouped = [&](const std::vector<float>& w) {     // per key head [b(r) a(r)]
                for (int64_t kh = 0; kh < Hk; ++kh)
                    for (int64_t j = 0; j < r; ++j) {
                        std::memcpy(bb + (kh * r + j) * D, &w[(size_t)((kh * 2 * r + j) * D)], sizeof(float) * (size_t)D);
                        std::memcpy(aa + (kh * r + j) * D, &w[(size_t)((kh * 2 * r + r + j) * D)], sizeof(float) * (size_t)D);
                    }
            };
            auto copyRows = [&](float* dst, const float* srcp, int64_t rows, bool reorder, int64_t perHead) {
                if (reorder) untile(srcp, dst, perHead * D);
                else std::memcpy(dst, srcp, sizeof(float) * (size_t)(rows * D));
            };
            if (fmt == QwenNextFmt::HfNext || (fmt == QwenNextFmt::GgufNext && has(b + "ssm_in.weight"))) {
                if (!read(fmt == QwenNextFmt::HfNext ? lin + "in_proj_qkvz.weight" : b + "ssm_in.weight", (Cd + Vd) * D, t))
                    return false;
                fromQkvz(t);
            } else if (fmt == QwenNextFmt::HfQwen35) {
                if (!read(lin + "in_proj_qkv.weight", Cd * D, t)) return false;
                std::memcpy(q, t.data(), sizeof(float) * (size_t)(Cd * D));
                if (!read(lin + "in_proj_z.weight", Vd * D, t)) return false;
                std::memcpy(z, t.data(), sizeof(float) * (size_t)(Vd * D));
            } else {                                                    // GGUF attn_qkv (+ attn_gate) or merged
                if (has(b + "attn_qkv_gate.weight")) {
                    if (!read(b + "attn_qkv_gate.weight", (Cd + Vd) * D, t)) return false;
                    u.assign(t.begin() + (long)(Cd * D), t.end());
                    t.resize((size_t)(Cd * D));
                } else if (!read(b + "attn_qkv.weight", Cd * D, t) || !read(b + "attn_gate.weight", Vd * D, u)) {
                    return false;
                }
                std::memcpy(q, t.data(), sizeof(float) * (size_t)(2 * Kd * D));
                copyRows(v, t.data() + 2 * Kd * D, Vd, tiled, dv);
                copyRows(z, u.data(), Vd, tiled, dv);
            }
            if (fmt == QwenNextFmt::HfNext || fmt == QwenNextFmt::GgufNext) {
                if (!read(gguf ? b + "ssm_ba.weight" : lin + "in_proj_ba.weight", 2 * Hv * D, t)) return false;
                fromBaGrouped(t);
            } else if (fmt == QwenNextFmt::HfQwen35) {
                if (!read(lin + "in_proj_b.weight", Hv * D, t)) return false;
                std::memcpy(bb, t.data(), sizeof(float) * (size_t)(Hv * D));
                if (!read(lin + "in_proj_a.weight", Hv * D, t)) return false;
                std::memcpy(aa, t.data(), sizeof(float) * (size_t)(Hv * D));
            } else {
                if (has(b + "ssm_beta_alpha.weight")) {
                    if (!read(b + "ssm_beta_alpha.weight", 2 * Hv * D, t)) return false;
                    copyRows(bb, t.data(), Hv, true, 1);
                    copyRows(aa, t.data() + Hv * D, Hv, true, 1);
                } else {
                    if (!read(b + "ssm_beta.weight", Hv * D, t)) return false;
                    copyRows(bb, t.data(), Hv, true, 1);
                    if (!read(b + "ssm_alpha.weight", Hv * D, t)) return false;
                    copyRows(aa, t.data(), Hv, true, 1);
                }
            }
            return true;
        });
        view.addDerived(b + "gdn.conv", {Cd, K}, [=, &rd](std::vector<float>& o) {
            if (!read(gguf ? b + "ssm_conv1d.weight" : lin + "conv1d.weight", Cd * K, o)) return false;
            if (tiled) {
                std::vector<float> vpart(o.begin() + (long)(2 * Kd * K), o.end());
                untile(vpart.data(), o.data() + 2 * Kd * K, dv * K);
            }
            return true;
        });
        auto perHead = [=, &rd](const std::string& n, bool negExp) {
            return [=, &rd](std::vector<float>& o) {
                std::vector<float> t;
                if (!read(n, Hv, t)) return false;
                o.resize((size_t)Hv);
                if (tiled) untile(t.data(), o.data(), 1);
                else o = t;
                if (negExp)
                    for (float& x : o) {
                        if (!(x < 0.0f)) { VGRE_LOG_ERROR("qwen3next_loader", "ssm_a must be negative"); return false; }
                        x = std::log(-x);
                    }
                return true;
            };
        };
        view.addDerived(b + "gdn.dt", {Hv}, perHead(gguf ? b + "ssm_dt.bias" : lin + "dt_bias", false));
        view.addDerived(b + "gdn.A_log", {Hv}, perHead(gguf ? b + "ssm_a" : lin + "A_log", gguf));
        view.addDerived(b + "gdn.norm", {dv}, [=, &rd](std::vector<float>& o) {
            return read(gguf ? b + "ssm_norm.weight" : lin + "norm.weight", dv, o);
        });
        view.addDerived(b + "gdn.out", {D, Vd}, [=, &rd](std::vector<float>& o) {
            if (!read(gguf ? b + "ssm_out.weight" : lin + "out_proj.weight", D * Vd, o)) return false;
            if (tiled) {
                std::vector<float> row((size_t)Vd);
                for (int64_t i = 0; i < D; ++i) {
                    std::memcpy(row.data(), &o[(size_t)(i * Vd)], sizeof(float) * (size_t)Vd);
                    untile(row.data(), &o[(size_t)(i * Vd)], dv);
                }
            }
            return true;
        });
    }
    return true;
}

// Point the Llama names at the Qwen3-Next views and the Qwen MoE / dense FFN tensors.
void setQwenNextNames(LlamaNames& nm, bool gguf, const std::string& hfMtpRoot = {}) {
    nm.q = "split.q";
    nm.attn_gate = "split.gate";
    nm.gdn_in = "gdn.in"; nm.gdn_conv = "gdn.conv"; nm.gdn_dt = "gdn.dt"; nm.gdn_A_log = "gdn.A_log";
    nm.gdn_norm = "gdn.norm"; nm.gdn_out = "gdn.out";
    if (gguf) {
        nm.ffn_norm = "post_attention_norm.weight";
        nm.q_norm = "attn_q_norm.weight"; nm.k_norm = "attn_k_norm.weight";
        nm.router = "ffn_gate_inp.weight";
        nm.exp_gate = "ffn_gate_exps.weight"; nm.exp_up = "ffn_up_exps.weight"; nm.exp_down = "ffn_down_exps.weight";
        nm.exps_stacked = true;
        nm.sh_gate = "ffn_gate_shexp.weight"; nm.sh_up = "ffn_up_shexp.weight"; nm.sh_down = "ffn_down_shexp.weight";
        nm.shexp_gate = "ffn_gate_inp_shexp.weight";
    } else {
        nm.q_norm = "self_attn.q_norm.weight"; nm.k_norm = "self_attn.k_norm.weight";
        nm.router = "mlp.gate.weight";
        nm.exp_gate = "mlp.experts.{e}.gate_proj.weight"; nm.exp_up = "mlp.experts.{e}.up_proj.weight";
        nm.exp_down = "mlp.experts.{e}.down_proj.weight";
        nm.sh_gate = "mlp.shared_expert.gate_proj.weight"; nm.sh_up = "mlp.shared_expert.up_proj.weight";
        nm.sh_down = "mlp.shared_expert.down_proj.weight";
        nm.shexp_gate = "mlp.shared_expert_gate.weight";
        nm.norm_plus_one = true;                     // Qwen3-Next RMSNorm: x̂·(1 + g)
        const std::string root = hfMtpRoot.empty()
            ? nm.prefix.substr(0, nm.prefix.size() - std::string("layers.").size()) + "mtp."
            : hfMtpRoot;
        nm.mtp_block_prefix = root + "layers.";
        nm.mtp_aux_prefix = root;
        nm.mtp_enorm = "pre_fc_norm_embedding.weight";
        nm.mtp_hnorm = "pre_fc_norm_hidden.weight";
        nm.mtp_eh_proj = "fc.weight";
        nm.mtp_head_norm = "norm.weight";
        nm.mtp_embed = "embed_tokens.weight";
    }
    if (gguf) {
        nm.mtp_enorm = "nextn.enorm.weight";
        nm.mtp_hnorm = "nextn.hnorm.weight";
        nm.mtp_eh_proj = "nextn.eh_proj.weight";
        nm.mtp_head_norm = "nextn.shared_head_norm.weight";
        nm.mtp_embed = "nextn.embed_tokens.weight";
        nm.mtp_head = "nextn.shared_head_head.weight";
    }
}

// Apply the RoPE layout and context extension a GGUF declares (llama.cpp keys)
// to `model`: the rotated dimension count, linear/YaRN scaling metadata, a
// `rope_freqs` per-frequency factor tensor (Llama 3.1+), and LongRoPE factor
// tensors (Phi-3 128k, Phi-4-mini). `partialOk` says whether this architecture's
// q/k layout supports partial rotary embeddings.
bool applyGgufRope(GPT& model, GGUF& g, const std::string& arch, bool partialOk) {
    const Config& c = model.config();
    const std::string a = arch.empty() ? "llama" : arch;
    auto num = [&](const std::string& key) { return g.metadataNumber(a + "." + key); };
    int rd = 0;
    if (auto v = num("rope.dimension_count"); v && (int)*v != (c.mla() ? c.qk_rope_dim : c.head_dim())) {
        if (!partialOk || *v <= 0 || (int)*v % 2 != 0 || (int)*v > c.head_dim()) {
            VGRE_LOG_ERROR("llama_loader", "unsupported rope dimension count " + std::to_string((int)*v) + " for arch " + a);
            return false;
        }
        rd = (int)*v;
    }
    RopeScaling rs;
    auto tensor = [&](const std::string& name, std::vector<float>& out) {
        Literal lit;
        if (!g.info(name)) return false;
        if (!g.load(name, lit)) return false;
        out = std::move(lit.data);
        return true;
    };
    const std::string type = g.metadataString(a + ".rope.scaling.type");
    if (g.info("rope_factors_long.weight")) {                 // LongRoPE (Phi-3 128k / Phi-4-mini)
        rs.type = "longrope";
        if (!tensor("rope_factors_long.weight", rs.long_factors) || !tensor("rope_factors_short.weight", rs.short_factors)) {
            VGRE_LOG_ERROR("llama_loader", "LongRoPE GGUF needs rope_factors_long and rope_factors_short");
            return false;
        }
        rs.original_ctx = (int)num("rope.scaling.original_context_length").value_or(0.0);
        const double ctx = num("context_length").value_or(0.0);
        rs.factor = rs.original_ctx > 0 && ctx > 0 ? (float)(ctx / rs.original_ctx) : 1.0f;
        rs.attn_factor = (float)num("rope.scaling.attn_factor").value_or(0.0);
    } else if (g.info("rope_freqs.weight")) {                 // Llama 3.1+: precomputed divisors
        rs.type = "factors";
        if (!tensor("rope_freqs.weight", rs.freq_factors)) return false;
    } else if (type == "linear") {
        rs.type = "linear";
        rs.factor = (float)num("rope.scaling.factor").value_or(1.0);
    } else if (type == "yarn") {
        rs.type = "yarn";
        rs.factor = (float)num("rope.scaling.factor").value_or(1.0);
        rs.original_ctx = (int)num("rope.scaling.original_context_length").value_or(0.0);
        rs.attn_factor = (float)num("rope.scaling.yarn_attn_factor").value_or(0.0);
        // DeepSeek: llama.cpp cancels YaRN's cos/sin magnitude and folds
        // (1 + log_mul·ln factor)² into the attention scale instead (deepseek_config_from_gguf).
        if (a == "deepseek2") rs.attn_factor = 1.0f;
        rs.beta_fast = (float)num("rope.scaling.yarn_beta_fast").value_or(32.0);
        rs.beta_slow = (float)num("rope.scaling.yarn_beta_slow").value_or(1.0);
        if (auto tr = num("rope.scaling.yarn_truncate")) rs.truncate = *tr != 0.0;
    } else if (!type.empty() && type != "none") {
        VGRE_LOG_ERROR("llama_loader", "RoPE scaling type '" + type + "' is not supported");
        return false;
    }
    try {
        model.set_rope_scaling(rd, rs);
    } catch (const std::exception& e) {
        VGRE_LOG_ERROR("llama_loader", std::string("RoPE scaling: ") + e.what());
        return false;
    }
    return true;
}

}  // namespace

bool load_phi3_safetensors(GPT& model, const std::string& path) {
    auto st = SafeTensors::open(path);
    if (!st) { VGRE_LOG_ERROR("phi3_loader", "cannot open " + path); return false; }
    FusedView<SafeTensors> view(*st);
    if (!addPhi3Slices(view, *st, model.config(), "model.layers.", "self_attn.qkv_proj.weight",
                       "mlp.gate_up_proj.weight"))
        return false;
    LlamaNames nm{
        "model.embed_tokens.weight", "model.norm.weight", "lm_head.weight", "model.layers.",
        "input_layernorm.weight", "split.q", "split.k", "split.v", "self_attn.o_proj.weight",
        "post_attention_layernorm.weight", "split.gate", "split.up", "mlp.down_proj.weight",
        "self_attn.q_proj.bias", "self_attn.k_proj.bias", "self_attn.v_proj.bias"};
    return loadLlamaCore(model, view, nm, /*ropePermute=*/true);
}

bool load_gguf_phi3(GPT& model, const std::string& path) {
    auto g = GGUF::open(path);
    if (!g) { VGRE_LOG_ERROR("phi3_loader", "cannot open " + path); return false; }
    const Config& c = model.config();
    // LongRoPE (128k-context Phi-3 / Phi-4-mini) and partial rotary embeddings.
    if (!applyGgufRope(model, *g, "phi3", /*partialOk=*/true)) return false;
    // llama.cpp's Phi-3 conversion keeps Hugging Face's rotate-half (NEOX) q/k row
    // order — unlike its Llama conversion it does not permute — so the same RoPE
    // permute as for safetensors applies. Separate attn_q/k/v (Phi-4) load as-is.
    LlamaNames nm{
        "token_embd.weight", "output_norm.weight", "output.weight", "blk.",
        "attn_norm.weight", "attn_q.weight", "attn_k.weight", "attn_v.weight",
        "attn_output.weight", "ffn_norm.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight",
        "attn_q.bias", "attn_k.bias", "attn_v.bias"};
    FusedView<GGUF> view(*g);
    if (g->info("blk.0.attn_qkv.weight")) {
        if (!addPhi3Slices(view, *g, c, "blk.", "attn_qkv.weight", "ffn_up.weight")) return false;
        nm.q = "split.q"; nm.k = "split.k"; nm.v = "split.v";
        nm.gate = "split.gate"; nm.up = "split.up";
    }
    return loadLlamaCore(model, view, nm, /*ropePermute=*/true);
}

namespace {
bool isGemmaArch(const std::string& arch) {
    return arch == "gemma" || arch == "gemma2" || arch == "gemma3" || arch == "gemma4";
}
}  // namespace

bool load_gemma_safetensors(GPT& model, const std::string& path) {
    auto st = SafeTensors::open(path);
    if (!st) { VGRE_LOG_ERROR("gemma_loader", "cannot open " + path); return false; }
    // Text-only checkpoints use `model.`; the multimodal Gemma 3 ones nest the
    // language model (`language_model.model.`, or `model.language_model.` in newer
    // transformers). Vision tensors are ignored.
    std::string base;
    for (const char* cand : {"model.", "language_model.model.", "model.language_model."})
        if (st->info(std::string(cand) + "embed_tokens.weight")) { base = cand; break; }
    if (base.empty()) { VGRE_LOG_ERROR("gemma_loader", "no Gemma embed_tokens tensor in " + path); return false; }
    std::string lmhead = "lm_head.weight";
    if (!st->info(lmhead) && st->info("language_model.lm_head.weight")) lmhead = "language_model.lm_head.weight";
    // Gemma 1 is Llama-shaped (post_attention_layernorm is the pre-FFN norm);
    // Gemma 2/3 add pre/post-feedforward norms and make post_attention_layernorm
    // the norm on the attention output.
    const bool sandwich = st->info(base + "layers.0.pre_feedforward_layernorm.weight") != nullptr;
    LlamaNames nm{
        base + "embed_tokens.weight", base + "norm.weight", lmhead, base + "layers.",
        "input_layernorm.weight", "self_attn.q_proj.weight", "self_attn.k_proj.weight",
        "self_attn.v_proj.weight", "self_attn.o_proj.weight",
        sandwich ? "pre_feedforward_layernorm.weight" : "post_attention_layernorm.weight",
        "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight",
        "self_attn.q_proj.bias", "self_attn.k_proj.bias", "self_attn.v_proj.bias", "", ""};
    if (sandwich) { nm.post_attn = "post_attention_layernorm.weight"; nm.post_ffn = "post_feedforward_layernorm.weight"; }
    nm.q_norm = "self_attn.q_norm.weight"; nm.k_norm = "self_attn.k_norm.weight";
    // Gemma 4 stores plain RMSNorm gains (x̂·g) and a per-layer output scalar.
    const bool gemma4 = st->info(base + "layers.0.layer_scalar") != nullptr;
    nm.norm_plus_one = !gemma4;
    nm.layer_scalar = "layer_scalar";
    nm.ple_emb = base + "embed_tokens_per_layer.weight";
    nm.ple_proj = base + "per_layer_model_projection.weight";
    nm.ple_norm = base + "per_layer_projection_norm.weight";
    nm.ple_gate = "per_layer_input_gate.weight";
    nm.ple_out = "per_layer_projection.weight";
    nm.ple_post = "post_per_layer_input_norm.weight";
    // Gemma 4 MoE block (26B-A4B): router, fused experts, the dense MLP beside them.
    nm.router = "router.proj.weight";
    nm.router_scale = "router.scale";
    nm.expert_scale = "router.per_expert_scale";
    nm.exp_gate_up_rows = "experts.gate_up_proj";
    nm.exp_down = "experts.down_proj";
    nm.exps_stacked = true;
    nm.sh_gate = "mlp.gate_proj.weight"; nm.sh_up = "mlp.up_proj.weight"; nm.sh_down = "mlp.down_proj.weight";
    nm.pre_ffn2 = "pre_feedforward_layernorm_2.weight";
    nm.post_ffn1 = "post_feedforward_layernorm_1.weight";
    nm.post_ffn2 = "post_feedforward_layernorm_2.weight";
    return loadLlamaCore(model, *st, nm, /*ropePermute=*/true);
}

bool load_gguf_gemma(GPT& model, const std::string& path) {
    auto g = GGUF::open(path);
    if (!g) { VGRE_LOG_ERROR("gemma_loader", "cannot open " + path); return false; }
    // llama.cpp's Gemma conversions keep the rotate-half q/k order (no permute) and
    // already fold the +1 into every RMSNorm gain.
    LlamaNames nm{
        "token_embd.weight", "output_norm.weight", "output.weight", "blk.",
        "attn_norm.weight", "attn_q.weight", "attn_k.weight", "attn_v.weight",
        "attn_output.weight", "ffn_norm.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight",
        "attn_q.bias", "attn_k.bias", "attn_v.bias", "", "",
        "post_attention_norm.weight", "post_ffw_norm.weight", "attn_q_norm.weight", "attn_k_norm.weight"};
    if (auto used = g->metadataNumber("gemma4.expert_used_count");
        used && model.config().moe() && (int)*used != model.config().n_expert_used) {
        VGRE_LOG_ERROR("gemma_loader", "GGUF routes " + std::to_string((int)*used) +
                                           " experts per token; the model has n_expert_used=" +
                                           std::to_string(model.config().n_expert_used));
        return false;
    }
    nm.layer_scalar = "layer_output_scale.weight";      // Gemma 4
    nm.ple_emb = "per_layer_token_embd.weight";
    nm.ple_proj = "per_layer_model_proj.weight";
    nm.ple_norm = "per_layer_proj_norm.weight";
    nm.ple_gate = "inp_gate.weight";
    nm.ple_out = "proj.weight";
    nm.ple_post = "post_norm.weight";
    // Gemma 4 MoE block: experts fused (ffn_gate_up_exps) or split, the per-expert
    // scale folded into ffn_down_exps.scale, the router gain as ffn_gate_inp.scale.
    nm.router = "ffn_gate_inp.weight";
    nm.router_scale = "ffn_gate_inp.scale";
    nm.expert_scale = "ffn_down_exps.scale";
    nm.exp_gate_up_rows = "ffn_gate_up_exps.weight";
    nm.exp_gate = "ffn_gate_exps.weight"; nm.exp_up = "ffn_up_exps.weight"; nm.exp_down = "ffn_down_exps.weight";
    nm.exps_stacked = true;
    nm.sh_gate = "ffn_gate.weight"; nm.sh_up = "ffn_up.weight"; nm.sh_down = "ffn_down.weight";
    nm.pre_ffn2 = "pre_ffw_norm_2.weight";
    nm.post_ffn1 = "post_ffw_norm_1.weight";
    nm.post_ffn2 = "post_ffw_norm_2.weight";
    return loadLlamaCore(model, *g, nm, /*ropePermute=*/true);
}

namespace {
// Gemma 4 GGUF (llama.cpp's Gemma4Model conversion): per-layer arrays for the
// sliding-window pattern (true = sliding), KV-head counts and FFN widths (double
// on KV-sharing layers with use_double_wide_mlp); key_length is the global head
// size and key_length_swa the sliding one; rope_freqs (1 = rotated, 1e30 =
// unrotated) encodes the global layers' proportional partial RoPE over the full
// head; attn_v is absent on layers whose values are their keys; norms are stored
// as plain gains; layer_output_scale is the per-layer output scalar.
bool gemma4ConfigFromGguf(const GGUF& g, int max_seq, Config& c, std::string* err) {
    auto fail = [&](const std::string& m) { if (err) *err = m; return false; };
    const std::string a = "gemma4.";
    auto num = [&](const std::string& key) { return g.metadataNumber(a + key); };
    auto posInt = [](std::optional<double> v, int& out) {
        if (!v || *v <= 0 || *v != (double)(int)*v) return false;
        out = (int)*v; return true;
    };
    // A per-layer value: an array of n_layer numbers, or one scalar for all.
    auto perLayer = [&](const std::string& key, int L, std::vector<double>& out) {
        if (auto arr = g.metadataNumberArray(a + key)) {
            if ((int)arr->size() != L) return false;
            out = *arr; return true;
        }
        if (auto v = num(key)) { out.assign((size_t)L, *v); return true; }
        return false;
    };
    Config n;
    if (!posInt(num("block_count"), n.n_layer) || !posInt(num("embedding_length"), n.d_model) ||
        !posInt(num("attention.head_count"), n.n_head))
        return fail("Gemma 4 GGUF is missing block_count/embedding_length/head_count");
    const int L = n.n_layer;
    n.ple_dim = (int)num("embedding_length_per_layer_input").value_or(0.0);
    if (n.ple_dim < 0) return fail("bad Gemma 4 embedding_length_per_layer_input");
    // MoE block (26B-A4B): every layer has the dense MLP and routed experts side by side.
    n.n_expert = (int)num("expert_count").value_or(0.0);
    if (n.n_expert > 0) {
        n.n_expert_used = (int)num("expert_used_count").value_or(0.0);
        n.expert_ff = (int)num("expert_feed_forward_length").value_or(0.0);
        if (n.n_expert_used <= 0 || n.expert_ff <= 0) return fail("Gemma 4 MoE GGUF needs expert_used_count and expert_feed_forward_length");
        for (int l = 0; l < L; ++l)
            if (!g.info("blk." + std::to_string(l) + ".ffn_gate_inp.weight"))
                return fail("Gemma 4 MoE GGUF: every layer must have an expert router");
        n.moe_parallel_dense = true;
        n.moe_norm_topk = true;
    }
    std::vector<double> pattern, kvArr, ffArr;
    if (!perLayer("attention.sliding_window_pattern", L, pattern))
        return fail("Gemma 4 GGUF needs attention.sliding_window_pattern (one entry per layer)");
    if (!perLayer("attention.head_count_kv", L, kvArr)) kvArr.assign((size_t)L, (double)n.n_head);
    if (!perLayer("feed_forward_length", L, ffArr)) return fail("Gemma 4 GGUF is missing feed_forward_length");
    int hdFull = 0, hdSwa = 0;
    if (!posInt(num("attention.key_length"), hdFull) || !posInt(num("attention.key_length_swa"), hdSwa))
        return fail("Gemma 4 GGUF needs attention.key_length and key_length_swa");
    if ((int)num("attention.value_length").value_or(hdFull) != hdFull ||
        (int)num("attention.value_length_swa").value_or(hdSwa) != hdSwa)
        return fail("Gemma 4 GGUF with value_length != key_length is not supported");
    // Sliding/global layout in the engine's "global when (l+1) % pattern == 0" form.
    int firstGlobal = -1;
    for (int l = 0; l < L && firstGlobal < 0; ++l) if (pattern[(size_t)l] == 0.0) firstGlobal = l;
    const int period = firstGlobal >= 0 ? firstGlobal + 1 : L + 1;
    for (int l = 0; l < L; ++l)
        if ((pattern[(size_t)l] == 0.0) != ((l + 1) % period == 0))
            return fail("this Gemma 4 sliding/global layer layout is not supported");
    n.sliding_window = (int)num("attention.sliding_window").value_or(0.0);
    if (period > 1) {
        if (n.sliding_window <= 0) return fail("Gemma 4 GGUF is missing attention.sliding_window");
        n.sliding_pattern = period;
    } else {
        n.sliding_window = 0;
    }
    const int sw = period > 1 ? 0 : -1;                   // first sliding layer (layer 0 when any)
    n.head_dim_override = sw == 0 ? hdSwa : hdFull;
    n.n_kv_head = (int)kvArr[sw == 0 ? 0 : (size_t)firstGlobal];
    n.kv_shared_layers = (int)num("attention.shared_kv_layers").value_or(0.0);
    if (n.kv_shared_layers < 0 || n.kv_shared_layers >= L) return fail("bad Gemma 4 attention.shared_kv_layers");
    n.d_ff = (int)ffArr[0];
    const int firstShared = L - n.kv_shared_layers;
    for (int l = 0; l < L; ++l) {
        const bool glob = pattern[(size_t)l] == 0.0;
        if ((int)kvArr[(size_t)l] != (int)kvArr[glob ? (size_t)firstGlobal : 0])
            return fail("Gemma 4 KV-head counts must be uniform per layer kind");
        if (l >= firstShared && (int)ffArr[(size_t)l] == 2 * n.d_ff && n.d_ff > 0) n.shared_double_ff = true;
    }
    for (int l = 0; l < L; ++l)
        if ((int)ffArr[(size_t)l] != ((n.shared_double_ff && l >= firstShared) ? 2 * n.d_ff : n.d_ff))
            return fail("this Gemma 4 feed_forward_length layout is not supported");
    if (n.moe_parallel_dense) {
        if (n.shared_double_ff) return fail("Gemma 4 MoE with double-wide MLPs is not supported");
        n.shared_ff = n.d_ff;                                // the dense MLP beside the experts
    }
    if (firstGlobal >= 0) {
        if (hdFull != n.head_dim_override) n.global_head_dim = hdFull;
        const int gkv = (int)kvArr[(size_t)firstGlobal];
        if (gkv != n.n_kv_head) n.global_kv_heads = gkv;
        // Keys reused as values: the global layers that own K/V carry no attn_v.
        int withV = 0, owners = 0;
        for (int l = 0; l < firstShared; ++l)
            if (pattern[(size_t)l] == 0.0) {
                ++owners;
                withV += g.info("blk." + std::to_string(l) + ".attn_v.weight") != nullptr;
            }
        if (withV != 0 && withV != owners) return fail("Gemma 4 global layers mix value projections and K = V");
        n.global_k_eq_v = owners > 0 && withV == 0;
        // Proportional RoPE: rope_freqs marks the rotated pairs (1) and the
        // unrotated ones (1e30) of a full-head rotation.
        if (g.info("rope_freqs.weight")) {
            Literal f;
            if (!g.load("rope_freqs.weight", f) || (int)f.data.size() != hdFull / 2)
                return fail("bad Gemma 4 rope_freqs.weight");
            int rot = 0;
            while (rot < (int)f.data.size() && f.data[(size_t)rot] == 1.0f) ++rot;
            for (int i = rot; i < (int)f.data.size(); ++i)
                if (!(f.data[(size_t)i] >= 1e29f)) return fail("unsupported Gemma 4 rope_freqs values");
            n.global_rope_dim = 2 * rot;
        }
        if ((int)num("rope.dimension_count").value_or(hdFull) != hdFull)
            return fail("unsupported Gemma 4 global rope.dimension_count");
    }
    if (sw == 0 && (int)num("rope.dimension_count_swa").value_or(hdSwa) != hdSwa)
        return fail("Gemma 4 partial rotary on sliding layers is not supported");
    n.rope_base = (float)num("rope.freq_base").value_or(1000000.0);
    if (sw == 0) n.rope_local_base = (float)num("rope.freq_base_swa").value_or(10000.0);
    const auto* emb = g.info("token_embd.weight");
    if (!emb || emb->shape.size() != 2 || emb->shape[1] != n.d_model) return fail("bad token_embd.weight");
    n.vocab = (int)emb->shape[0];
    n.tie_embeddings = g.info("output.weight") == nullptr;
    n.norm_eps = (float)num("attention.layer_norm_rms_epsilon").value_or(1e-6);
    n.gelu_ffn = n.embed_scale = n.sandwich_norm = n.qk_norm = n.v_norm = true;
    n.attn_scale = 1.0f;
    n.final_softcap = (float)num("final_logit_softcapping").value_or(0.0);
    n.layer_scalar = g.info("blk.0.layer_output_scale.weight") != nullptr;
    int ctx = 8192;
    if (auto cl = num("context_length"); cl && *cl > 0) ctx = (int)std::min(*cl, 8192.0);
    n.max_seq = max_seq > 0 ? max_seq : ctx;
    c = n;
    return true;
}
}  // namespace

bool gemma_config_from_gguf(const std::string& path, int max_seq, Config& c, std::string* err) {
    auto fail = [&](const std::string& m) { if (err) *err = m; return false; };
    auto g = GGUF::open(path);
    if (!g) return fail("cannot open " + path);
    const std::string arch = g->metadataString("general.architecture");
    if (!isGemmaArch(arch)) return fail("not a Gemma GGUF (architecture '" + arch + "')");
    auto num = [&](const std::string& key) { return g->metadataNumber(arch + "." + key); };
    auto need = [&](const std::string& key, int& out) {
        auto v = num(key);
        if (!v || *v <= 0 || *v != (double)(int)*v) return false;
        out = (int)*v; return true;
    };
    Config n;
    if (arch == "gemma4") return gemma4ConfigFromGguf(*g, max_seq, c, err);
    if (!need("block_count", n.n_layer) || !need("embedding_length", n.d_model) ||
        !need("attention.head_count", n.n_head) || !need("feed_forward_length", n.d_ff))
        return fail("Gemma GGUF is missing block_count/embedding_length/head_count/feed_forward_length");
    int kv = n.n_head; if (num("attention.head_count_kv")) need("attention.head_count_kv", kv);
    n.n_kv_head = kv;
    int hd = n.d_model / n.n_head;
    if (num("attention.key_length") && !need("attention.key_length", hd)) return fail("bad attention.key_length");
    if (auto vl = num("attention.value_length"); vl && (int)*vl != hd)
        return fail("Gemma GGUF with value_length != key_length is not supported");
    n.head_dim_override = hd;
    const auto* emb = g->info("token_embd.weight");
    if (!emb || emb->shape.size() != 2 || emb->shape[1] != n.d_model) return fail("bad token_embd.weight");
    n.vocab = (int)emb->shape[0];
    n.tie_embeddings = g->info("output.weight") == nullptr;
    n.norm_eps = (float)num("attention.layer_norm_rms_epsilon").value_or(1e-6);
    n.gelu_ffn = true;
    n.embed_scale = true;
    int ctx = 8192;
    if (auto cl = num("context_length"); cl && *cl > 0) ctx = (int)std::min(*cl, 8192.0);
    n.max_seq = max_seq > 0 ? max_seq : ctx;
    const float headScale = 1.0f / std::sqrt((float)hd);
    const float modelScale = 1.0f / std::sqrt((float)(n.d_model / n.n_head));
    if (arch == "gemma") {
        n.rope_base = (float)num("rope.freq_base").value_or(10000.0);
    } else if (arch == "gemma2") {
        n.rope_base = (float)num("rope.freq_base").value_or(10000.0);
        n.sandwich_norm = true;
        n.attn_softcap = (float)num("attn_logit_softcapping").value_or(50.0);
        n.final_softcap = (float)num("final_logit_softcapping").value_or(30.0);
        n.sliding_window = (int)num("attention.sliding_window").value_or(4096.0);
        n.sliding_pattern = 2;
        // llama.cpp: the 27B model (46 layers) scales by d_model/n_head, the
        // others by the head size (query_pre_attn_scalar is not in the GGUF).
        n.attn_scale = n.n_layer == 46 ? modelScale : headScale;
    } else {  // gemma3
        n.rope_base = (float)num("rope.freq_base").value_or(1000000.0);
        n.rope_local_base = 10000.0f;
        n.sandwich_norm = true;
        n.qk_norm = true;
        n.sliding_window = (int)num("attention.sliding_window").value_or(0.0);
        n.sliding_pattern = n.sliding_window > 0 ? 6 : 0;
        n.final_softcap = (float)num("final_logit_softcapping").value_or(0.0);
        n.attn_softcap = (float)num("attn_logit_softcapping").value_or(0.0);
        n.attn_scale = n.n_layer == 62 ? modelScale : headScale;
        const std::string st = g->metadataString(arch + ".rope.scaling.type");
        const double factor = num("rope.scaling.factor").value_or(0.0);
        if (!st.empty() && st != "none" && st != "linear")
            return fail("Gemma 3 rope scaling type '" + st + "' is not supported");
        if (factor > 1.0) n.rope_linear_factor = (float)factor;
    }
    c = n;
    return true;
}

bool deepseek_config_from_gguf(const std::string& path, int max_seq, Config& c, std::string* err) {
    auto fail = [&](const std::string& m) { if (err) *err = m; return false; };
    auto g = GGUF::open(path);
    if (!g) return fail("cannot open " + path);
    const std::string arch = g->metadataString("general.architecture");
    if (arch != "deepseek2") return fail("not a DeepSeek-V2/V3 GGUF (architecture '" + arch + "')");
    auto num = [&](const std::string& key) { return g->metadataNumber(arch + "." + key); };
    const double mtpCount = num("nextn_predict_layers").value_or(0.0);
    if (mtpCount < 0.0 || mtpCount != std::floor(mtpCount))
        return fail("DeepSeek GGUF has an invalid nextn_predict_layers value");
    auto need = [&](const std::string& key, int& out) {
        auto v = num(key);
        if (!v || *v <= 0 || *v != (double)(int)*v) return false;
        out = (int)*v; return true;
    };
    auto shape = [&](const std::string& name) -> std::vector<int64_t> {
        const auto* t = g->info(name);
        return t ? t->shape : std::vector<int64_t>{};
    };
    Config n;
    if (!need("block_count", n.n_layer) || !need("embedding_length", n.d_model) ||
        !need("attention.head_count", n.n_head) || !need("feed_forward_length", n.d_ff) ||
        !need("attention.kv_lora_rank", n.kv_lora_rank) || !need("rope.dimension_count", n.qk_rope_dim))
        return fail("DeepSeek GGUF is missing block_count/embedding_length/head_count/feed_forward_length/"
                    "kv_lora_rank/rope.dimension_count");
    if (mtpCount >= n.n_layer)
        return fail("DeepSeek GGUF nextn_predict_layers must be smaller than block_count");
    n.mtp_layers = (int)mtpCount;
    n.n_layer -= n.mtp_layers;  // block_count includes the appended decoder blocks
    if (num("attention.q_lora_rank") && !need("attention.q_lora_rank", n.q_lora_rank))
        return fail("bad attention.q_lora_rank");
    // Head widths: key_length_mla / value_length_mla in current conversions; older
    // ones store them as key_length / value_length.
    int kl = 0, vl = 0;
    if (!(need("attention.key_length_mla", kl) || need("attention.key_length", kl)) ||
        !(need("attention.value_length_mla", vl) || need("attention.value_length", vl)))
        return fail("DeepSeek GGUF has no key/value head length");
    if (kl == n.kv_lora_rank + n.qk_rope_dim && !num("attention.key_length_mla"))
        return fail("DeepSeek GGUF stores only the absorbed key length; key_length_mla is required");
    n.qk_nope_dim = kl - n.qk_rope_dim;
    n.v_head_dim = vl;
    const auto emb = shape("token_embd.weight");
    if (emb.size() != 2 || emb[1] != n.d_model) return fail("bad token_embd.weight");
    n.vocab = (int)emb[0];
    n.tie_embeddings = g->info("output.weight") == nullptr;
    n.norm_eps = (float)num("attention.layer_norm_rms_epsilon").value_or(1e-6);
    n.rope_base = (float)num("rope.freq_base").value_or(10000.0);
    int ctx = 4096;
    if (auto cl = num("context_length"); cl && *cl > 0) ctx = (int)std::min(*cl, 8192.0);
    n.max_seq = max_seq > 0 ? max_seq : ctx;
    float scale = 1.0f / std::sqrt((float)kl);
    if (g->metadataString(arch + ".rope.scaling.type") == "yarn") {
        const double factor = num("rope.scaling.factor").value_or(1.0);
        const double logMul = num("rope.scaling.yarn_log_multiplier").value_or(0.0);
        if (factor > 1.0 && logMul > 0.0) {
            const double m = 1.0 + logMul * std::log(factor);
            scale = (float)(scale * m * m);
        }
    }
    n.attn_scale = scale;
    if (auto ec = num("expert_count"); ec && *ec > 0) {
        if (!need("expert_count", n.n_expert) || !need("expert_used_count", n.n_expert_used) ||
            !need("expert_feed_forward_length", n.expert_ff))
            return fail("DeepSeek GGUF MoE needs expert_count, expert_used_count and expert_feed_forward_length");
        int lead = 0;
        if (num("leading_dense_block_count")) {
            auto v = num("leading_dense_block_count");
            lead = (int)*v;
        }
        n.moe_layer_start = lead;
        int shared = 0;
        if (auto v = num("expert_shared_count"); v && *v > 0) shared = (int)*v;
        n.shared_ff = shared * n.expert_ff;
        n.moe_route_scale = (float)num("expert_weights_scale").value_or(1.0);
        n.moe_norm_topk = num("expert_weights_norm").value_or(0.0) != 0.0;
        const int gating = (int)num("expert_gating_func").value_or(1.0);   // 1 softmax, 2 sigmoid
        if (gating != 1 && gating != 2) return fail("unsupported expert_gating_func " + std::to_string(gating));
        n.moe_sigmoid = gating == 2;
        n.moe_n_group = (int)num("expert_group_count").value_or(1.0);
        n.moe_topk_group = (int)num("expert_group_used_count").value_or((double)n.moe_n_group);
        n.moe_selection_bias = g->info("blk." + std::to_string(lead) + ".exp_probs_b.bias") != nullptr;
    }
    c = n;
    return true;
}

bool llama4_config_from_gguf(const std::string& path, int max_seq, Config& c, std::string* err) {
    auto fail = [&](const std::string& m) { if (err) *err = m; return false; };
    auto g = GGUF::open(path);
    if (!g) return fail("cannot open " + path);
    const std::string arch = g->metadataString("general.architecture");
    if (arch != "llama4") return fail("not a Llama 4 GGUF (architecture '" + arch + "')");
    auto num = [&](const std::string& key) { return g->metadataNumber(arch + "." + key); };
    auto need = [&](const std::string& key, int& out) {
        auto v = num(key);
        if (!v || *v <= 0 || *v != (double)(int)*v) return false;
        out = (int)*v; return true;
    };
    Config n;
    if (!need("block_count", n.n_layer) || !need("embedding_length", n.d_model) ||
        !need("attention.head_count", n.n_head) || !need("feed_forward_length", n.d_ff))
        return fail("Llama 4 GGUF is missing block_count/embedding_length/head_count/feed_forward_length");
    if (num("attention.head_count_kv") && !need("attention.head_count_kv", n.n_kv_head))
        return fail("bad attention.head_count_kv");
    int kl = 0;
    if (num("attention.key_length") && need("attention.key_length", kl) && kl * n.n_head != n.d_model)
        n.head_dim_override = kl;
    const auto* emb = g->info("token_embd.weight");
    if (!emb || emb->shape.size() != 2 || emb->shape[1] != n.d_model) return fail("bad token_embd.weight");
    n.vocab = (int)emb->shape[0];
    n.tie_embeddings = g->info("output.weight") == nullptr;
    n.norm_eps = (float)num("attention.layer_norm_rms_epsilon").value_or(1e-5);
    n.rope_base = (float)num("rope.freq_base").value_or(500000.0);
    int ctx = 4096;
    if (auto cl = num("context_length"); cl && *cl > 0) ctx = (int)std::min(*cl, 8192.0);
    n.max_seq = max_seq > 0 ? max_seq : ctx;
    // As llama.cpp reads Llama 4: a sliding_window of 0 means every layer uses RoPE
    // without chunking; otherwise 8192-token chunks on the RoPE layers, every 4th
    // layer NoPE with attention temperature (floor 8192, scale 0.1).
    const auto swa = num("attention.sliding_window");
    if (!(swa && *swa == 0.0)) {
        n.attn_chunk = 8192;
        n.nope_interval = 4;
        n.attn_temp_floor = 8192.0f;
        n.attn_temp_scale = 0.1f;
    }
    if (auto ec = num("expert_count"); ec && *ec > 0) {
        if (!need("expert_count", n.n_expert) || !need("expert_used_count", n.n_expert_used) ||
            !need("expert_feed_forward_length", n.expert_ff))
            return fail("Llama 4 GGUF MoE needs expert_count, expert_used_count and expert_feed_forward_length");
        int step = 1;
        if (num("interleave_moe_layer_step") && !need("interleave_moe_layer_step", step))
            return fail("bad interleave_moe_layer_step");
        n.moe_layer_step = step;
        n.shared_ff = n.expert_ff;                  // one shared expert of the expert width
        n.moe_sigmoid = true;                       // sigmoid of the selected logits, not renormalized
        n.moe_norm_topk = false;
        n.moe_gate_input = true;
    }
    n.qk_l2_norm = n.n_expert != 128;               // llama.cpp: no QK-norm for the 128-expert model
    c = n;
    return true;
}

// Qwen3-Next / Qwen3.5 (text): attention with an output gate and Gated DeltaNet
// layers, from Hugging Face safetensors (Qwen3_5ForConditionalGeneration keeps
// the language model under `model.language_model.`).
bool load_qwen3next_safetensors(GPT& model, const std::string& path) {
    auto st = SafeTensors::open(path);
    if (!st) { VGRE_LOG_ERROR("qwen3next_loader", "cannot open " + path); return false; }
    const Config& c = model.config();
    const std::string mp = st->info("model.language_model.embed_tokens.weight") ? "model.language_model." : "model.";
    QwenNextFmt fmt = QwenNextFmt::HfNext;
    for (int l = 0; l < c.n_layer; ++l)
        if (st->info(mp + "layers." + std::to_string(l) + ".linear_attn.in_proj_qkv.weight")) { fmt = QwenNextFmt::HfQwen35; break; }
    FusedView<SafeTensors> view(*st);
    if (!addQwenNextViews(view, *st, c, mp + "layers.", fmt)) return false;
    LlamaNames nm{
        mp + "embed_tokens.weight", mp + "norm.weight", "lm_head.weight", mp + "layers.",
        "input_layernorm.weight", "self_attn.q_proj.weight", "self_attn.k_proj.weight",
        "self_attn.v_proj.weight", "self_attn.o_proj.weight", "post_attention_layernorm.weight",
        "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight",
        "self_attn.q_proj.bias", "self_attn.k_proj.bias", "self_attn.v_proj.bias"};
    std::string mtpRoot = mp + "mtp.";
    if (st->info("mtp.layers.0.input_layernorm.weight")) mtpRoot = "mtp.";
    setQwenNextNames(nm, /*gguf=*/false, mtpRoot);
    if (c.mtp_layers > 0) {
        Config mtpConfig = c;
        mtpConfig.n_layer = 1;
        mtpConfig.mtp_layers = 0;
        mtpConfig.layer_mixers = "a";
        const bool mtpMoe = c.mtp_ref_layer() >= 0 && c.moe_layer(c.mtp_ref_layer());
        mtpConfig.layer_ffns = mtpMoe ? "e" : "f";
        if (!mtpMoe && mtpConfig.moe()) {
            mtpConfig.n_expert = 0; mtpConfig.n_expert_used = 0; mtpConfig.expert_ff = 0;
            mtpConfig.shared_ff = 0; mtpConfig.shared_expert_gate = false;
            mtpConfig.moe_sigmoid = false; mtpConfig.moe_selection_bias = false;
            mtpConfig.moe_norm_topk = false; mtpConfig.moe_gate_input = false;
            mtpConfig.moe_layer_start = 0;
        }
        if (!addQwenNextViews(view, *st, mtpConfig, mtpRoot + "layers.", fmt)) return false;
    }
    return loadLlamaCore(model, view, nm, /*ropePermute=*/true);
}

bool load_gguf_qwen3next(GPT& model, const std::string& path) {
    auto g = GGUF::open(path);
    if (!g) { VGRE_LOG_ERROR("qwen3next_loader", "cannot open " + path); return false; }
    const std::string arch = g->metadataString("general.architecture");
    if (arch != "qwen3next" && arch != "qwen35" && arch != "qwen35moe") {
        VGRE_LOG_ERROR("qwen3next_loader", "GGUF architecture '" + arch + "' is not Qwen3-Next / Qwen3.5");
        return false;
    }
    const Config& c = model.config();
    const double declaredMtp = g->metadataNumber(arch + ".nextn_predict_layers").value_or(0.0);
    const double totalBlocks = g->metadataNumber(arch + ".block_count").value_or(0.0);
    if (declaredMtp < 0.0 || declaredMtp != std::floor(declaredMtp) || declaredMtp != c.mtp_layers ||
        totalBlocks != c.n_layer + declaredMtp) {
        VGRE_LOG_ERROR("qwen3next_loader", "GGUF block_count/nextn_predict_layers do not match the model config");
        return false;
    }
    if (c.moe()) {
        auto used = g->metadataNumber(arch + ".expert_used_count");
        if (!used || (int)*used != c.n_expert_used) {
            VGRE_LOG_ERROR("qwen3next_loader", "GGUF expert_used_count does not match n_expert_used");
            return false;
        }
    }
    // llama.cpp runs these with NEOX RoPE (Qwen3.5's interleaved M-RoPE reduces to
    // it for text, where the three position streams are equal): q/k get the permute.
    if (!applyGgufRope(model, *g, arch, /*partialOk=*/true)) return false;
    FusedView<GGUF> view(*g);
    const QwenNextFmt format = arch == "qwen3next" ? QwenNextFmt::GgufNext : QwenNextFmt::GgufQwen35;
    if (!addQwenNextViews(view, *g, c, "blk.", format))
        return false;
    if (c.mtp_layers > 0) {
        Config mtpConfig = c;
        mtpConfig.n_layer = 1;
        mtpConfig.mtp_layers = 0;
        mtpConfig.layer_mixers = "a";
        const bool mtpMoe = c.mtp_ref_layer() >= 0 && c.moe_layer(c.mtp_ref_layer());
        mtpConfig.layer_ffns = mtpMoe ? "e" : "f";
        if (!mtpMoe && mtpConfig.moe()) {
            mtpConfig.n_expert = 0; mtpConfig.n_expert_used = 0; mtpConfig.expert_ff = 0;
            mtpConfig.shared_ff = 0; mtpConfig.shared_expert_gate = false;
            mtpConfig.moe_sigmoid = false; mtpConfig.moe_selection_bias = false;
            mtpConfig.moe_norm_topk = false; mtpConfig.moe_gate_input = false;
            mtpConfig.moe_layer_start = 0;
        }
        for (int j = 0; j < c.mtp_layers; ++j) {
            if (!addQwenNextViews(view, *g, mtpConfig, "blk.", format, c.n_layer + j)) return false;
        }
    }
    LlamaNames nm{
        "token_embd.weight", "output_norm.weight", "output.weight", "blk.",
        "attn_norm.weight", "attn_q.weight", "attn_k.weight", "attn_v.weight",
        "attn_output.weight", "post_attention_norm.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight",
        "attn_q.bias", "attn_k.bias", "attn_v.bias"};
    setQwenNextNames(nm, /*gguf=*/true);
    return loadLlamaCore(model, view, nm, /*ropePermute=*/true);
}

// Granite family (Granite 3.x dense / MoE, Granite-4 hybrids) and Bamba views:
//  * Mamba-2 layers: Hugging Face stores the conv taps [conv_dim, 1, K] — exposed as
//    "gdn.conv" [conv_dim, K]; GGUF stores A = -exp(A_log) — exposed as "gdn.A_log".
//  * Hugging Face's shared MLP fuses gate and up rows in shared_mlp.input_linear
//    [2F, D] — exposed as "shared.gate" / "shared.up" row slices. (Routed experts
//    are read fused: block_sparse_moe.input_linear [E, 2F, D], output_linear
//    [E, D, F].)
template <class Reader>
bool addGraniteViews(FusedView<Reader>& view, Reader& rd, const Config& c, const std::string& pre, bool gguf,
                     const std::string& mambaPre) {
    const int64_t Cd = c.ssm_conv_dim(), K = c.ssm_conv, Hs = c.ssm_heads;
    for (int l = 0; l < c.n_layer; ++l) {
        const std::string p = pre + std::to_string(l) + ".";
        if (c.mixer_of(l) == 'm') {
            if (!gguf) {
                const std::string n = p + mambaPre + "conv1d.weight";
                view.addDerived(p + "gdn.conv", {Cd, K}, [&rd, n, Cd, K](std::vector<float>& out) {
                    Literal lit;
                    if (!rd.info(n) || !rd.load(n, lit) || (int64_t)lit.data.size() != Cd * K) {
                        VGRE_LOG_ERROR("granite_loader", "missing or misshaped tensor " + n);
                        return false;
                    }
                    out = std::move(lit.data);
                    return true;
                });
            } else {
                const std::string n = p + "ssm_a";
                view.addDerived(p + "gdn.A_log", {Hs}, [&rd, n, Hs](std::vector<float>& out) {
                    Literal lit;
                    if (!rd.info(n) || !rd.load(n, lit) || (int64_t)lit.data.size() != Hs) {
                        VGRE_LOG_ERROR("granite_loader", "missing or misshaped tensor " + n);
                        return false;
                    }
                    out = std::move(lit.data);
                    for (float& a : out) {
                        if (!(a < 0.0f)) { VGRE_LOG_ERROR("granite_loader", "ssm_a must be negative"); return false; }
                        a = std::log(-a);
                    }
                    return true;
                });
            }
        }
        if (!gguf) {
            const std::string fused = p + "shared_mlp.input_linear.weight";
            if (const auto* t = rd.info(fused)) {
                if (t->shape.size() != 2 || t->shape[0] % 2 != 0) {
                    VGRE_LOG_ERROR("granite_loader", "bad shape of " + fused);
                    return false;
                }
                const int64_t F = t->shape[0] / 2;
                view.addSlice(p + "shared.gate", fused, 0, F);
                view.addSlice(p + "shared.up", fused, F, F);
            }
        }
    }
    return true;
}

// Granite 3.x (GraniteForCausalLM, GraniteMoe(Shared)ForCausalLM), Granite-4
// (GraniteMoeHybridForCausalLM: Mamba-2 and attention layers, MoE with a shared
// MLP or a dense MLP) and Bamba (BambaForCausalLM) from Hugging Face safetensors.
// The µP scalars are Config fields (embed_mult, residual_mult, logits_scaling,
// attn_scale).
bool load_granite_safetensors(GPT& model, const std::string& path) {
    auto st = SafeTensors::open(path);
    if (!st) { VGRE_LOG_ERROR("granite_loader", "cannot open " + path); return false; }
    const Config& c = model.config();
    const std::string mp = "model.";
    const bool bamba = st->info(mp + "final_layernorm.weight") != nullptr;
    FusedView<SafeTensors> view(*st);
    if (!addGraniteViews(view, *st, c, mp + "layers.", /*gguf=*/false, "mamba.")) return false;
    LlamaNames nm{
        mp + "embed_tokens.weight", mp + (bamba ? "final_layernorm.weight" : "norm.weight"), "lm_head.weight",
        mp + "layers.", "input_layernorm.weight", "self_attn.q_proj.weight", "self_attn.k_proj.weight",
        "self_attn.v_proj.weight", "self_attn.o_proj.weight",
        bamba ? "pre_ff_layernorm.weight" : "post_attention_layernorm.weight",
        bamba ? "feed_forward.gate_proj.weight" : "mlp.gate_proj.weight",
        bamba ? "feed_forward.up_proj.weight" : "mlp.up_proj.weight",
        bamba ? "feed_forward.down_proj.weight" : "mlp.down_proj.weight",
        "self_attn.q_proj.bias", "self_attn.k_proj.bias", "self_attn.v_proj.bias"};
    nm.gdn_in = "mamba.in_proj.weight"; nm.gdn_conv = "gdn.conv"; nm.ssm_conv_b = "mamba.conv1d.bias";
    nm.gdn_dt = "mamba.dt_bias"; nm.gdn_A_log = "mamba.A_log"; nm.ssm_D = "mamba.D";
    nm.gdn_norm = "mamba.norm.weight"; nm.gdn_out = "mamba.out_proj.weight";
    nm.router = "block_sparse_moe.router.layer.weight";
    nm.exp_gate_up_rows = "block_sparse_moe.input_linear.weight";
    nm.exp_down = "block_sparse_moe.output_linear.weight";
    nm.exps_stacked = true;
    bool sharedMlp = false;
    for (int l = 0; l < c.n_layer && !sharedMlp; ++l)
        sharedMlp = st->info(mp + "layers." + std::to_string(l) + ".shared_mlp.input_linear.weight") != nullptr;
    if (sharedMlp) {                    // the shared MLP: the dense FFN, or the MoE layers' shared expert
        nm.gate = nm.sh_gate = "shared.gate";
        nm.up = nm.sh_up = "shared.up";
        nm.down = nm.sh_down = "shared_mlp.output_linear.weight";
    }
    return loadLlamaCore(model, view, nm, /*ropePermute=*/true);
}

bool load_gguf_granite(GPT& model, const std::string& path) {
    auto g = GGUF::open(path);
    if (!g) { VGRE_LOG_ERROR("granite_loader", "cannot open " + path); return false; }
    const std::string arch = g->metadataString("general.architecture");
    if (arch != "granite" && arch != "granitemoe" && arch != "granitehybrid") {
        VGRE_LOG_ERROR("granite_loader", "GGUF architecture '" + arch + "' is not Granite");
        return false;
    }
    const Config& c = model.config();
    if (c.moe()) {
        auto used = g->metadataNumber(arch + ".expert_used_count");
        if (!used || (int)*used != c.n_expert_used) {
            VGRE_LOG_ERROR("granite_loader", "GGUF expert_used_count does not match n_expert_used");
            return false;
        }
    }
    if (!applyGgufRope(model, *g, arch, /*partialOk=*/true)) return false;
    FusedView<GGUF> view(*g);
    if (!addGraniteViews(view, *g, c, "blk.", /*gguf=*/true, "")) return false;
    LlamaNames nm{
        "token_embd.weight", "output_norm.weight", "output.weight", "blk.",
        "attn_norm.weight", "attn_q.weight", "attn_k.weight", "attn_v.weight",
        "attn_output.weight", "ffn_norm.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight",
        "attn_q.bias", "attn_k.bias", "attn_v.bias"};
    nm.gdn_in = "ssm_in.weight"; nm.gdn_conv = "ssm_conv1d.weight"; nm.ssm_conv_b = "ssm_conv1d.bias";
    nm.gdn_dt = "ssm_dt.bias"; nm.gdn_A_log = "gdn.A_log"; nm.ssm_D = "ssm_d";
    nm.gdn_norm = "ssm_norm.weight"; nm.gdn_out = "ssm_out.weight";
    nm.router = "ffn_gate_inp.weight";
    nm.exp_gate = "ffn_gate_exps.weight"; nm.exp_up = "ffn_up_exps.weight"; nm.exp_down = "ffn_down_exps.weight";
    nm.exps_stacked = true;
    nm.sh_gate = "ffn_gate_shexp.weight"; nm.sh_up = "ffn_up_shexp.weight"; nm.sh_down = "ffn_down_shexp.weight";
    // llama.cpp stores q/k in its interleaved RoPE order (as for arch llama).
    return loadLlamaCore(model, view, nm, /*ropePermute=*/false);
}

// Configuration of a llama.cpp Granite GGUF (arch granite, granitemoe,
// granitehybrid): the µP scalars (embedding_scale, residual_scale, logit_scale,
// attention.scale), RoPE switched by rope.scaling.finetuned, every layer MoE when
// there are experts (with the shared MLP's width), and for granitehybrid the
// Mamba-2 layers (no KV heads) with their geometry.
bool granite_config_from_gguf(const std::string& path, int max_seq, Config& cfg, std::string* err) {
    auto fail = [&](const std::string& m) { if (err) *err = m; return false; };
    auto g = GGUF::open(path);
    if (!g) return fail("cannot open " + path);
    const std::string arch = g->metadataString("general.architecture");
    if (arch != "granite" && arch != "granitemoe" && arch != "granitehybrid")
        return fail("GGUF architecture '" + arch + "' is not Granite");
    const std::string a = arch + ".";
    auto num = [&](const std::string& k) { return g->metadataNumber(a + k); };
    auto posInt = [](std::optional<double> v, int& out) {
        if (!v || *v <= 0 || *v != (double)(int)*v) return false;
        out = (int)*v; return true;
    };
    Config n;
    int ff = 0;
    if (!posInt(num("block_count"), n.n_layer) || !posInt(num("embedding_length"), n.d_model) ||
        !posInt(num("attention.head_count"), n.n_head) || !posInt(num("feed_forward_length"), ff))
        return fail("GGUF is missing block_count / embedding_length / attention.head_count / feed_forward_length");
    const int L = n.n_layer;
    std::vector<double> kv;
    if (auto arr = g->metadataNumberArray(a + "attention.head_count_kv")) kv = *arr;
    else kv.assign((size_t)L, num("attention.head_count_kv").value_or((double)n.n_head));
    if ((int)kv.size() != L) return fail("attention.head_count_kv must have one entry per layer");
    n.layer_mixers.assign((size_t)L, 'a');
    int kvHeads = 0, firstSsm = -1;
    for (int l = 0; l < L; ++l) {
        if (kv[(size_t)l] > 0) {
            if (kvHeads && kvHeads != (int)kv[(size_t)l]) return fail("attention layers with different KV head counts");
            kvHeads = (int)kv[(size_t)l];
        } else {
            if (arch != "granitehybrid") return fail("a layer without KV heads outside granitehybrid");
            n.layer_mixers[(size_t)l] = 'm';
            if (firstSsm < 0) firstSsm = l;
        }
    }
    n.n_kv_head = kvHeads > 0 ? kvHeads : n.n_head;
    if (auto kl = num("attention.key_length")) n.head_dim_override = (int)*kl;
    else if (n.d_model % n.n_head != 0) return fail("embedding_length is not divisible by attention.head_count");
    if (n.head_dim_override == n.d_model / n.n_head && n.d_model % n.n_head == 0) n.head_dim_override = 0;
    n.norm_eps = (float)num("attention.layer_norm_rms_epsilon").value_or(1e-6);
    n.rope_base = (float)num("rope.freq_base").value_or(10000.0);
    n.attn_scale = (float)num("attention.scale").value_or(0.0);
    n.embed_mult = (float)num("embedding_scale").value_or(0.0);
    n.residual_mult = (float)num("residual_scale").value_or(0.0);
    n.logits_scaling = (float)num("logit_scale").value_or(0.0);
    if (num("rope.scaling.finetuned").value_or(1.0) == 0.0) n.nope_interval = 1;   // Granite's RoPE switch
    if (firstSsm >= 0) {
        int inner = 0;
        if (!posInt(num("ssm.conv_kernel"), n.ssm_conv) || !posInt(num("ssm.inner_size"), inner) ||
            !posInt(num("ssm.state_size"), n.ssm_state) || !posInt(num("ssm.time_step_rank"), n.ssm_heads))
            return fail("granitehybrid GGUF is missing the ssm.* sizes");
        n.ssm_groups = (int)num("ssm.group_count").value_or(1.0);
        if (n.ssm_groups < 1 || inner % n.ssm_heads != 0) return fail("bad ssm.group_count / ssm.inner_size");
        n.ssm_head_dim = inner / n.ssm_heads;
        n.ssm_norm_groups = n.ssm_groups;            // llama.cpp normalizes per group
        n.ssm_conv_bias = g->info("blk." + std::to_string(firstSsm) + ".ssm_conv1d.bias") != nullptr;
    }
    if (!posInt(num("expert_count"), n.n_expert)) n.n_expert = 0;
    if (n.n_expert > 0) {
        if (!posInt(num("expert_used_count"), n.n_expert_used)) return fail("MoE GGUF needs expert_used_count");
        n.expert_ff = ff;
        n.shared_ff = (int)num("expert_shared_feed_forward_length").value_or(0.0);
        n.moe_norm_topk = true;                      // softmax over the selected logits
        if (firstSsm >= 0) n.layer_ffns.assign((size_t)L, 'e');
        if (!g->info("blk.0.ffn_gate_inp.weight")) return fail("MoE GGUF without an expert router");
    } else {
        n.d_ff = ff;
        if (firstSsm >= 0) n.layer_ffns.assign((size_t)L, 'f');
    }
    if (firstSsm < 0) n.layer_mixers.clear();
    const auto* emb = g->info("token_embd.weight");
    if (!emb || emb->shape.size() != 2 || emb->shape[1] != n.d_model) return fail("bad token_embd.weight");
    n.vocab = (int)emb->shape[0];
    n.tie_embeddings = g->info("output.weight") == nullptr;
    const int ctx = (int)std::min(num("context_length").value_or(8192.0), 8192.0);
    n.max_seq = max_seq > 0 ? max_seq : std::max(ctx, 1);
    cfg = n;
    return true;
}

// ── Falcon-H1 ────────────────────────────────────────────────────────────────
namespace {
// Falcon-H1's µP multipliers (config.json). The per-layer ones are linear and are
// folded into the weights on load, exactly as llama.cpp's converter folds them:
// attention input × attention_in (q/k/v rows), keys × key_multiplier, attention
// output × attention_out (o_proj), SSM input × ssm_in and the in_proj output's
// z / x / B / C / dt segments × ssm_multipliers, SSM output × ssm_out (out_proj),
// FFN gate × mlp_multipliers[0] (inside SiLU) and down × mlp_multipliers[1]. The
// embedding and lm_head multipliers stay Config scalars (a tied head cannot carry
// both in one tensor).
struct FalconH1Mup {
    double attn_in = 1, attn_out = 1, key = 1, ssm_in = 1, ssm_out = 1, gate = 1, down = 1, emb = 1, lm_head = 1;
    double zxbcdt[5] = {1, 1, 1, 1, 1};
    bool rms_norm = false, norm_before_gate = true;
};

std::string siblingConfigJson(const std::string& path) {
    const size_t s = path.find_last_of("/\\");
    return (s == std::string::npos ? std::string() : path.substr(0, s + 1)) + "config.json";
}

bool readFalconH1Config(const std::string& stPath, FalconH1Mup& m, std::string& err) {
    const std::string cp = siblingConfigJson(stPath);
    json::Value v;
    std::string perr;
    if (!json::parseFile(cp, v, &perr)) { err = "Falcon-H1 needs its config.json (" + perr + ")"; return false; }
    if (v.kind != json::Value::Object) { err = cp + " is not a JSON object"; return false; }
    if (const auto* mt = v.get("model_type"); mt && (mt->kind != json::Value::String || mt->str != "falcon_h1")) {
        err = cp + ": model_type is not falcon_h1";
        return false;
    }
    auto scalar = [&](const char* key, double& out) {
        const auto* x = v.get(key);
        if (!x || x->kind == json::Value::Null) return true;           // the transformers default (1)
        if (!x->asNumber(out) || !std::isfinite(out)) { err = std::string("config.json: bad ") + key; return false; }
        return true;
    };
    auto vec = [&](const char* key, double* out, size_t n) {
        const auto* x = v.get(key);
        if (!x || x->kind == json::Value::Null) return true;
        if (x->kind != json::Value::Array || x->arr.size() != n) {
            err = std::string("config.json: ") + key + " must have " + std::to_string(n) + " entries";
            return false;
        }
        for (size_t i = 0; i < n; ++i)
            if (!x->arr[i].asNumber(out[i]) || !std::isfinite(out[i])) { err = std::string("config.json: bad ") + key; return false; }
        return true;
    };
    auto flag = [&](const char* key, bool& out) {
        const auto* x = v.get(key);
        if (!x || x->kind == json::Value::Null) return;
        out = x->kind == json::Value::Bool ? x->b : (x->kind == json::Value::Number && x->num != 0.0);
    };
    double mlp[2] = {1, 1};
    if (!scalar("attention_in_multiplier", m.attn_in) || !scalar("attention_out_multiplier", m.attn_out) ||
        !scalar("key_multiplier", m.key) || !scalar("ssm_in_multiplier", m.ssm_in) ||
        !scalar("ssm_out_multiplier", m.ssm_out) || !scalar("embedding_multiplier", m.emb) ||
        !scalar("lm_head_multiplier", m.lm_head) || !vec("mlp_multipliers", mlp, 2) || !vec("ssm_multipliers", m.zxbcdt, 5))
        return false;
    m.gate = mlp[0];
    m.down = mlp[1];
    flag("mamba_rms_norm", m.rms_norm);
    flag("mamba_norm_before_gate", m.norm_before_gate);
    for (const char* b : {"attention_bias", "mlp_bias", "projectors_bias", "mamba_proj_bias"}) {
        bool on = false;
        flag(b, on);
        if (on) { err = std::string("Falcon-H1 with ") + b + " is not supported"; return false; }
    }
    if (!(m.lm_head > 0.0)) { err = "config.json: lm_head_multiplier must be positive"; return false; }
    return true;
}

// Register `name` (a 2-D [rows, cols] tensor of the reader) under `alias` with
// row r multiplied by rowScale(r).
template <class Reader>
void addScaledRows(FusedView<Reader>& view, Reader& rd, const std::string& alias, const std::string& name,
                   std::function<double(int64_t)> rowScale) {
    const auto* t = rd.info(name);
    if (!t) return;                                    // the core loader reports the missing tensor
    std::vector<int64_t> shape = t->shape;
    view.addDerived(alias, shape, [&rd, name, shape, rowScale](std::vector<float>& out) {
        Literal lit;
        if (!rd.load(name, lit)) { VGRE_LOG_ERROR("falcon_h1_loader", "cannot read " + name); return false; }
        const int64_t rows = shape.empty() ? 1 : shape[0];
        const int64_t cols = rows > 0 ? (int64_t)lit.data.size() / rows : 0;
        for (int64_t r = 0; r < rows; ++r) {
            const float f = (float)rowScale(r);
            for (int64_t c = 0; c < cols; ++c) lit.data[(size_t)(r * cols + c)] *= f;
        }
        out = std::move(lit.data);
        return true;
    });
}

bool checkFalconH1Config(const Config& c, const char* who) {
    for (int l = 0; l < c.n_layer; ++l)
        if (c.mixer_of(l) != 'h') {
            VGRE_LOG_ERROR(who, "Falcon-H1 layers run attention and Mamba-2 in parallel — set layer_mixers to 'h' "
                                "for every layer");
            return false;
        }
    return true;
}
}  // namespace

bool load_falcon_h1_safetensors(GPT& model, const std::string& path) {
    const Config& c = model.config();
    if (!checkFalconH1Config(c, "falcon_h1_loader")) return false;
    FalconH1Mup m;
    std::string err;
    if (!readFalconH1Config(path, m, err)) { VGRE_LOG_ERROR("falcon_h1_loader", err); return false; }
    const int wantMode = !m.rms_norm ? 1 : (m.norm_before_gate ? 2 : 0);
    if (c.ssm_norm_mode != wantMode) {
        VGRE_LOG_ERROR("falcon_h1_loader", "ssm_norm_mode must be " + std::to_string(wantMode) +
                                           " (config.json mamba_rms_norm / mamba_norm_before_gate)");
        return false;
    }
    auto near = [](double a, double b) { return std::fabs(a - b) <= 1e-5 * std::max(1.0, std::fabs(b)); };
    if (c.embed_scale || !near(c.embed_factor(), m.emb) ||
        !near(c.logits_scaling > 0.0f ? 1.0 / c.logits_scaling : 1.0, m.lm_head) || c.residual_scale() != 1.0f) {
        VGRE_LOG_ERROR("falcon_h1_loader", "embed_mult must equal embedding_multiplier and logits_scaling "
                                           "1 / lm_head_multiplier (config.json), with no residual_mult");
        return false;
    }
    auto st = SafeTensors::open(path);
    if (!st) { VGRE_LOG_ERROR("falcon_h1_loader", "cannot open " + path); return false; }
    FusedView<SafeTensors> view(*st);
    const int64_t In = c.ssm_inner(), GN = (int64_t)c.ssm_groups * c.ssm_state, Cd = c.ssm_conv_dim(), K = c.ssm_conv;
    for (int l = 0; l < c.n_layer; ++l) {
        const std::string p = "model.layers." + std::to_string(l) + ".";
        const double ain = m.attn_in;
        addScaledRows(view, *st, p + "fh.q", p + "self_attn.q_proj.weight", [ain](int64_t) { return ain; });
        const double kin = m.attn_in * m.key;
        addScaledRows(view, *st, p + "fh.k", p + "self_attn.k_proj.weight", [kin](int64_t) { return kin; });
        addScaledRows(view, *st, p + "fh.v", p + "self_attn.v_proj.weight", [ain](int64_t) { return ain; });
        const double aout = m.attn_out;
        addScaledRows(view, *st, p + "fh.o", p + "self_attn.o_proj.weight", [aout](int64_t) { return aout; });
        const double g = m.gate, d = m.down, so = m.ssm_out;
        addScaledRows(view, *st, p + "fh.gate", p + "feed_forward.gate_proj.weight", [g](int64_t) { return g; });
        addScaledRows(view, *st, p + "fh.down", p + "feed_forward.down_proj.weight", [d](int64_t) { return d; });
        addScaledRows(view, *st, p + "fh.out", p + "mamba.out_proj.weight", [so](int64_t) { return so; });
        const FalconH1Mup mm = m;
        addScaledRows(view, *st, p + "fh.in", p + "mamba.in_proj.weight", [mm, In, GN](int64_t r) {
            const int seg = r < In ? 0 : r < 2 * In ? 1 : r < 2 * In + GN ? 2 : r < 2 * In + 2 * GN ? 3 : 4;
            return mm.ssm_in * mm.zxbcdt[seg];
        });
        const std::string conv = p + "mamba.conv1d.weight";            // [Cd, 1, K] → [Cd, K]
        SafeTensors& rd = *st;
        view.addDerived(p + "fh.conv", {Cd, K}, [&rd, conv, Cd, K](std::vector<float>& out) {
            Literal lit;
            if (!rd.info(conv) || !rd.load(conv, lit) || (int64_t)lit.data.size() != Cd * K) {
                VGRE_LOG_ERROR("falcon_h1_loader", "missing or misshaped tensor " + conv);
                return false;
            }
            out = std::move(lit.data);
            return true;
        });
    }
    LlamaNames nm{
        "model.embed_tokens.weight", "model.final_layernorm.weight", "lm_head.weight", "model.layers.",
        "input_layernorm.weight", "fh.q", "fh.k", "fh.v", "fh.o", "pre_ff_layernorm.weight",
        "fh.gate", "feed_forward.up_proj.weight", "fh.down",
        "self_attn.q_proj.bias", "self_attn.k_proj.bias", "self_attn.v_proj.bias"};
    nm.gdn_in = "fh.in"; nm.gdn_conv = "fh.conv"; nm.ssm_conv_b = "mamba.conv1d.bias";
    nm.gdn_dt = "mamba.dt_bias"; nm.gdn_A_log = "mamba.A_log"; nm.ssm_D = "mamba.D";
    nm.gdn_norm = "mamba.norm.weight"; nm.gdn_out = "fh.out";
    return loadLlamaCore(model, view, nm, /*ropePermute=*/true);
}

bool load_gguf_falcon_h1(GPT& model, const std::string& path) {
    const Config& c = model.config();
    if (!checkFalconH1Config(c, "falcon_h1_loader")) return false;
    auto g = GGUF::open(path);
    if (!g) { VGRE_LOG_ERROR("falcon_h1_loader", "cannot open " + path); return false; }
    const std::string arch = g->metadataString("general.architecture");
    if (arch != "falcon-h1") {
        VGRE_LOG_ERROR("falcon_h1_loader", "GGUF architecture '" + arch + "' is not falcon-h1");
        return false;
    }
    if (c.embed_factor() != 1.0f || c.logits_scaling > 0.0f || c.residual_scale() != 1.0f) {
        VGRE_LOG_ERROR("falcon_h1_loader", "a falcon-h1 GGUF has its multipliers folded into the weights — "
                                           "leave embed_mult, logits_scaling and residual_mult unset");
        return false;
    }
    if (!applyGgufRope(model, *g, arch, /*partialOk=*/false)) return false;
    FusedView<GGUF> view(*g);
    const int64_t Hs = c.ssm_heads;
    GGUF& rd = *g;
    for (int l = 0; l < c.n_layer; ++l) {
        const std::string n = "blk." + std::to_string(l) + ".ssm_a";      // A = -exp(A_log)
        view.addDerived("blk." + std::to_string(l) + ".fh.A_log", {Hs}, [&rd, n, Hs](std::vector<float>& out) {
            Literal lit;
            if (!rd.info(n) || !rd.load(n, lit) || (int64_t)lit.data.size() != Hs) {
                VGRE_LOG_ERROR("falcon_h1_loader", "missing or misshaped tensor " + n);
                return false;
            }
            out = std::move(lit.data);
            for (float& a : out) {
                if (!(a < 0.0f)) { VGRE_LOG_ERROR("falcon_h1_loader", "ssm_a must be negative"); return false; }
                a = std::log(-a);
            }
            return true;
        });
    }
    LlamaNames nm{
        "token_embd.weight", "output_norm.weight", "output.weight", "blk.",
        "attn_norm.weight", "attn_q.weight", "attn_k.weight", "attn_v.weight",
        "attn_output.weight", "ffn_norm", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight",
        "attn_q.bias", "attn_k.bias", "attn_v.bias"};
    nm.gdn_in = "ssm_in.weight"; nm.gdn_conv = "ssm_conv1d.weight"; nm.ssm_conv_b = "ssm_conv1d.bias";
    nm.gdn_dt = "ssm_dt.bias"; nm.gdn_A_log = "fh.A_log"; nm.ssm_D = "ssm_d";
    nm.gdn_norm = "ssm_norm.weight"; nm.gdn_out = "ssm_out.weight";
    // falcon-h1 uses NeoX RoPE: q/k stay in Hugging Face's rotate-half order.
    return loadLlamaCore(model, view, nm, /*ropePermute=*/true);
}

// Configuration of a llama.cpp falcon-h1 GGUF: every layer 'h' (attention and
// Mamba-2 side by side) with a dense FFN; µP multipliers already in the weights;
// the gated SSM norm present iff the file has ssm_norm tensors (llama.cpp gates
// before normalizing, per group).
bool falcon_h1_config_from_gguf(const std::string& path, int max_seq, Config& cfg, std::string* err) {
    auto fail = [&](const std::string& m) { if (err) *err = m; return false; };
    auto g = GGUF::open(path);
    if (!g) return fail("cannot open " + path);
    const std::string arch = g->metadataString("general.architecture");
    if (arch != "falcon-h1") return fail("GGUF architecture '" + arch + "' is not falcon-h1");
    const std::string a = arch + ".";
    auto num = [&](const std::string& k) { return g->metadataNumber(a + k); };
    auto posInt = [](std::optional<double> v, int& out) {
        if (!v || *v <= 0 || *v != (double)(int)*v) return false;
        out = (int)*v; return true;
    };
    Config n;
    int inner = 0;
    if (!posInt(num("block_count"), n.n_layer) || !posInt(num("embedding_length"), n.d_model) ||
        !posInt(num("attention.head_count"), n.n_head) || !posInt(num("feed_forward_length"), n.d_ff) ||
        !posInt(num("ssm.conv_kernel"), n.ssm_conv) || !posInt(num("ssm.inner_size"), inner) ||
        !posInt(num("ssm.state_size"), n.ssm_state) || !posInt(num("ssm.time_step_rank"), n.ssm_heads))
        return fail("falcon-h1 GGUF is missing block_count / embedding_length / head_count / feed_forward_length / "
                    "ssm.* sizes");
    if (!posInt(num("attention.head_count_kv"), n.n_kv_head)) n.n_kv_head = n.n_head;
    if (auto kl = num("attention.key_length")) n.head_dim_override = (int)*kl;
    else if (n.d_model % n.n_head != 0) return fail("embedding_length is not divisible by attention.head_count");
    if (n.d_model % n.n_head == 0 && n.head_dim_override == n.d_model / n.n_head) n.head_dim_override = 0;
    n.ssm_groups = (int)num("ssm.group_count").value_or(1.0);
    if (n.ssm_groups < 1 || inner % n.ssm_heads != 0 || n.ssm_heads % n.ssm_groups != 0)
        return fail("bad ssm.group_count / ssm.inner_size / ssm.time_step_rank");
    n.ssm_head_dim = inner / n.ssm_heads;
    n.ssm_norm_groups = n.ssm_groups;
    n.ssm_conv_bias = g->info("blk.0.ssm_conv1d.bias") != nullptr;
    n.ssm_norm_mode = g->info("blk.0.ssm_norm.weight") ? 0 : 1;
    n.norm_eps = (float)num("attention.layer_norm_rms_epsilon").value_or(1e-5);
    n.rope_base = (float)num("rope.freq_base").value_or(10000.0);
    n.layer_mixers.assign((size_t)n.n_layer, 'h');
    n.layer_ffns.assign((size_t)n.n_layer, 'f');
    const auto* emb = g->info("token_embd.weight");
    if (!emb || emb->shape.size() != 2 || emb->shape[1] != n.d_model) return fail("bad token_embd.weight");
    n.vocab = (int)emb->shape[0];
    n.tie_embeddings = g->info("output.weight") == nullptr;
    const int ctx = (int)std::min(num("context_length").value_or(8192.0), 8192.0);
    n.max_seq = max_seq > 0 ? max_seq : std::max(ctx, 1);
    cfg = n;
    return true;
}

// ── Kimi Linear (KimiLinearForCausalLM) ─────────────────────────────────────
// Kimi Delta Attention layers ('g' with Config::ssm_kda) interleaved with NoPE
// multi-head latent attention, a dense first layer and DeepSeek-V3-style MoE.
namespace {

// Register VGRE-layout views of every KDA layer: "gdn.in" = [q k v | g_a | b | f_a]
// rows ([out, in]); "gdn.conv" = the q, k and v depthwise taps stacked [3·inner, K];
// "gdn.dt" [inner]; "gdn.A_log" [H] (GGUF stores -exp(A_log)); "gdn.norm" [R];
// "gdn.out" [D, inner]; "kda.fb" / "kda.gb" [inner, R].
template <class Reader>
bool addKimiViews(FusedView<Reader>& view, Reader& rd, const Config& c, const std::string& pre, bool gguf) {
    const int64_t D = c.d_model, H = c.ssm_heads, R = c.ssm_head_dim, In = c.ssm_inner(), K = c.ssm_conv;
    const int64_t W = 3 * In + 2 * R + H;
    auto err = [](const std::string& m) { VGRE_LOG_ERROR("kimi_loader", m); return false; };
    auto read = [&rd](const std::string& n, int64_t numel, float* out) {
        Literal lit;
        if (!rd.info(n) || !rd.load(n, lit) || (int64_t)lit.data.size() != numel) {
            VGRE_LOG_ERROR("kimi_loader", "missing or misshaped tensor " + n);
            return false;
        }
        std::memcpy(out, lit.data.data(), sizeof(float) * (size_t)numel);
        return true;
    };
    for (int l = 0; l < c.n_layer; ++l) {
        const std::string b = pre + std::to_string(l) + ".";
        const std::string a = gguf ? b : b + "self_attn.";
        const bool kdaCkpt = rd.info(a + (gguf ? "ssm_f_a.weight" : "f_a_proj.weight")) != nullptr;
        if (c.mixer_of(l) != 'g') {
            if (kdaCkpt) return err("layer " + std::to_string(l) + " is a KDA layer in the checkpoint — check layer_mixers");
            continue;
        }
        if (!kdaCkpt) return err("layer " + std::to_string(l) + ": no KDA block here — check layer_mixers");
        auto nm = [&](const char* hf, const char* gg) { return a + (gguf ? gg : hf); };
        const std::string q = nm("q_proj.weight", "attn_q.weight"), k = nm("k_proj.weight", "attn_k.weight"),
                          v = nm("v_proj.weight", "attn_v.weight"), ga = nm("g_a_proj.weight", "ssm_g_a.weight"),
                          bp = nm("b_proj.weight", "ssm_beta.weight"), fa = nm("f_a_proj.weight", "ssm_f_a.weight");
        view.addDerived(b + "gdn.in", {W, D}, [=, &rd](std::vector<float>& o) {
            o.assign((size_t)(W * D), 0.0f);
            float* d = o.data();
            return read(q, In * D, d) && read(k, In * D, d + In * D) && read(v, In * D, d + 2 * In * D) &&
                   read(ga, R * D, d + 3 * In * D) && read(bp, H * D, d + (3 * In + R) * D) &&
                   read(fa, R * D, d + (3 * In + R + H) * D);
        });
        const std::string cq = nm("q_conv1d.weight", "ssm_conv1d_q.weight"), ck = nm("k_conv1d.weight", "ssm_conv1d_k.weight"),
                          cv = nm("v_conv1d.weight", "ssm_conv1d_v.weight");
        view.addDerived(b + "gdn.conv", {3 * In, K}, [=, &rd](std::vector<float>& o) {
            o.resize((size_t)(3 * In * K));
            return read(cq, In * K, o.data()) && read(ck, In * K, o.data() + In * K) && read(cv, In * K, o.data() + 2 * In * K);
        });
        const std::string dt = nm("dt_bias", "ssm_dt.bias"), al = nm("A_log", "ssm_a");
        view.addDerived(b + "gdn.dt", {In}, [=, &rd](std::vector<float>& o) { o.resize((size_t)In); return read(dt, In, o.data()); });
        view.addDerived(b + "gdn.A_log", {H}, [=, &rd](std::vector<float>& o) {
            o.resize((size_t)H);
            if (!read(al, H, o.data())) return false;
            if (gguf)
                for (float& x : o) {
                    if (!(x < 0.0f)) { VGRE_LOG_ERROR("kimi_loader", "ssm_a must be negative"); return false; }
                    x = std::log(-x);
                }
            return true;
        });
        const std::string on = nm("o_norm.weight", "ssm_norm.weight"), op = nm("o_proj.weight", "attn_output.weight");
        view.addDerived(b + "gdn.norm", {R}, [=, &rd](std::vector<float>& o) { o.resize((size_t)R); return read(on, R, o.data()); });
        view.addDerived(b + "gdn.out", {D, In}, [=, &rd](std::vector<float>& o) { o.resize((size_t)(D * In)); return read(op, D * In, o.data()); });
        const std::string fb = nm("f_b_proj.weight", "ssm_f_b.weight"), gb = nm("g_b_proj.weight", "ssm_g_b.weight");
        view.addDerived(b + "kda.fb", {In, R}, [=, &rd](std::vector<float>& o) { o.resize((size_t)(In * R)); return read(fb, In * R, o.data()); });
        view.addDerived(b + "kda.gb", {In, R}, [=, &rd](std::vector<float>& o) { o.resize((size_t)(In * R)); return read(gb, In * R, o.data()); });
    }
    return true;
}

bool checkKimiConfig(const Config& c) {
    bool attn = false;
    for (int l = 0; l < c.n_layer; ++l) attn = attn || c.attn_layer(l);
    if (!c.ssm_kda || !c.gdn() || (attn && (!c.mla() || c.nope_interval != 1)) || c.attn_out_gate || c.qk_norm) {
        VGRE_LOG_ERROR("kimi_loader", "Kimi Linear needs ssm_kda 'g' layers and NoPE latent attention (kv_lora_rank > 0, "
                                      "nope_interval = 1), without an attention output gate or QK-norm");
        return false;
    }
    return true;
}

void setKimiNames(LlamaNames& nm, bool gguf) {
    nm.gdn_in = "gdn.in"; nm.gdn_conv = "gdn.conv"; nm.gdn_dt = "gdn.dt"; nm.gdn_A_log = "gdn.A_log";
    nm.gdn_norm = "gdn.norm"; nm.gdn_out = "gdn.out"; nm.kda_fb = "kda.fb"; nm.kda_gb = "kda.gb";
    if (gguf) {
        nm.q = "attn_q.weight";
        nm.q_a = "attn_q_a.weight"; nm.q_a_norm = "attn_q_a_norm.weight"; nm.q_b = "attn_q_b.weight";
        nm.kv_a_mqa = "attn_kv_a_mqa.weight"; nm.kv_a_norm = "attn_kv_a_norm.weight";
        nm.kv_b = "attn_kv_b.weight"; nm.k_b = "attn_k_b.weight"; nm.v_b = "attn_v_b.weight";
        nm.router = "ffn_gate_inp.weight"; nm.router_bias = "exp_probs_b.bias";
        nm.exp_gate = "ffn_gate_exps.weight"; nm.exp_up = "ffn_up_exps.weight"; nm.exp_down = "ffn_down_exps.weight";
        nm.exps_stacked = true;
        nm.sh_gate = "ffn_gate_shexp.weight"; nm.sh_up = "ffn_up_shexp.weight"; nm.sh_down = "ffn_down_shexp.weight";
    } else {
        nm.q = "self_attn.q_proj.weight";
        nm.q_a = "self_attn.q_a_proj.weight"; nm.q_a_norm = "self_attn.q_a_layernorm.weight";
        nm.q_b = "self_attn.q_b_proj.weight";
        nm.kv_a_mqa = "self_attn.kv_a_proj_with_mqa.weight"; nm.kv_a_norm = "self_attn.kv_a_layernorm.weight";
        nm.kv_b = "self_attn.kv_b_proj.weight";
        nm.router = "block_sparse_moe.gate.weight"; nm.router_bias = "block_sparse_moe.gate.e_score_correction_bias";
        nm.exp_gate = "block_sparse_moe.experts.{e}.w1.weight"; nm.exp_up = "block_sparse_moe.experts.{e}.w3.weight";
        nm.exp_down = "block_sparse_moe.experts.{e}.w2.weight";
        nm.sh_gate = "block_sparse_moe.shared_experts.gate_proj.weight";
        nm.sh_up = "block_sparse_moe.shared_experts.up_proj.weight";
        nm.sh_down = "block_sparse_moe.shared_experts.down_proj.weight";
    }
}

}  // namespace

bool load_kimi_linear_safetensors(GPT& model, const std::string& path) {
    const Config& c = model.config();
    if (!checkKimiConfig(c)) return false;
    auto st = SafeTensors::open(path);
    if (!st) { VGRE_LOG_ERROR("kimi_loader", "cannot open " + path); return false; }
    FusedView<SafeTensors> view(*st);
    if (!addKimiViews(view, *st, c, "model.layers.", /*gguf=*/false)) return false;
    LlamaNames nm{
        "model.embed_tokens.weight", "model.norm.weight", "lm_head.weight", "model.layers.",
        "input_layernorm.weight", "self_attn.q_proj.weight", "self_attn.k_proj.weight",
        "self_attn.v_proj.weight", "self_attn.o_proj.weight", "post_attention_layernorm.weight",
        "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight",
        "self_attn.q_proj.bias", "self_attn.k_proj.bias", "self_attn.v_proj.bias"};
    setKimiNames(nm, /*gguf=*/false);
    return loadLlamaCore(model, view, nm, /*ropePermute=*/false);
}

bool load_gguf_kimi_linear(GPT& model, const std::string& path) {
    const Config& c = model.config();
    if (!checkKimiConfig(c)) return false;
    auto g = GGUF::open(path);
    if (!g) { VGRE_LOG_ERROR("kimi_loader", "cannot open " + path); return false; }
    const std::string arch = g->metadataString("general.architecture");
    if (arch != "kimi-linear") {
        VGRE_LOG_ERROR("kimi_loader", "GGUF architecture '" + arch + "' is not kimi-linear");
        return false;
    }
    if (c.moe()) {
        auto used = g->metadataNumber(arch + ".expert_used_count");
        if (!used || (int)*used != c.n_expert_used) {
            VGRE_LOG_ERROR("kimi_loader", "GGUF expert_used_count does not match n_expert_used");
            return false;
        }
    }
    FusedView<GGUF> view(*g);
    if (!addKimiViews(view, *g, c, "blk.", /*gguf=*/true)) return false;
    LlamaNames nm{
        "token_embd.weight", "output_norm.weight", "output.weight", "blk.",
        "attn_norm.weight", "attn_q.weight", "attn_k.weight", "attn_v.weight",
        "attn_output.weight", "ffn_norm.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight",
        "attn_q.bias", "attn_k.bias", "attn_v.bias"};
    setKimiNames(nm, /*gguf=*/true);
    return loadLlamaCore(model, view, nm, /*ropePermute=*/false);
}

bool kimi_linear_config_from_gguf(const std::string& path, int max_seq, Config& cfg, std::string* err) {
    auto fail = [&](const std::string& m) { if (err) *err = m; return false; };
    auto g = GGUF::open(path);
    if (!g) return fail("cannot open " + path);
    const std::string arch = g->metadataString("general.architecture");
    if (arch != "kimi-linear") return fail("GGUF architecture '" + arch + "' is not kimi-linear");
    const std::string a = arch + ".";
    auto num = [&](const std::string& k) { return g->metadataNumber(a + k); };
    auto posInt = [](std::optional<double> v, int& out) {
        if (!v || *v <= 0 || *v != (double)(int)*v) return false;
        out = (int)*v; return true;
    };
    if (num("kda.safe_gate").value_or(0.0) != 0.0 || num("kda.gate_lower_bound"))
        return fail("kimi-linear GGUF uses the lower-bounded (safe) KDA gate, which is not supported");
    Config n;
    int kdaHd = 0;
    if (!posInt(num("block_count"), n.n_layer) || !posInt(num("embedding_length"), n.d_model) ||
        !posInt(num("attention.head_count"), n.n_head) || !posInt(num("feed_forward_length"), n.d_ff) ||
        !posInt(num("ssm.conv_kernel"), n.ssm_conv) || !posInt(num("kda.head_dim"), kdaHd))
        return fail("kimi-linear GGUF is missing block_count / embedding_length / head_count / feed_forward_length / "
                    "ssm.conv_kernel / kda.head_dim");
    const int L = n.n_layer;
    std::vector<double> kv;
    if (auto arr = g->metadataNumberArray(a + "attention.head_count_kv")) kv = *arr;
    else kv.assign((size_t)L, num("attention.head_count_kv").value_or(0.0));
    if ((int)kv.size() != L) return fail("attention.head_count_kv must have one entry per layer");
    n.layer_mixers.assign((size_t)L, 'g');
    int firstKda = -1;
    bool attn = false;
    for (int l = 0; l < L; ++l) {
        if (kv[(size_t)l] > 0) { n.layer_mixers[(size_t)l] = 'a'; attn = true; }
        else if (firstKda < 0) firstKda = l;
    }
    if (firstKda < 0) return fail("kimi-linear GGUF has no KDA layer");
    const auto* beta = g->info("blk." + std::to_string(firstKda) + ".ssm_beta.weight");
    if (!beta || beta->shape.size() != 2 || beta->shape[1] != n.d_model) return fail("bad ssm_beta.weight");
    n.ssm_heads = (int)beta->shape[0];
    n.ssm_groups = n.ssm_heads;
    n.ssm_head_dim = n.ssm_state = kdaHd;
    n.ssm_kda = true;
    n.ssm_conv_bias = false;
    if (attn) {
        if (!posInt(num("attention.kv_lora_rank"), n.kv_lora_rank) || !posInt(num("rope.dimension_count"), n.qk_rope_dim))
            return fail("kimi-linear GGUF attention needs attention.kv_lora_rank and rope.dimension_count");
        if (num("attention.q_lora_rank") && !posInt(num("attention.q_lora_rank"), n.q_lora_rank))
            return fail("bad attention.q_lora_rank");
        int kl = 0, vl = 0;
        if (!posInt(num("attention.key_length_mla"), kl) || !posInt(num("attention.value_length_mla"), vl) ||
            kl <= n.qk_rope_dim)
            return fail("kimi-linear GGUF needs attention.key_length_mla > rope.dimension_count and value_length_mla");
        n.qk_nope_dim = kl - n.qk_rope_dim;
        n.v_head_dim = vl;
        n.nope_interval = 1;                              // Kimi's latent attention has no RoPE
    } else {
        n.n_head = 1;
        n.head_dim_override = n.d_model % 2 == 0 ? 0 : 2;
    }
    n.norm_eps = (float)num("attention.layer_norm_rms_epsilon").value_or(1e-5);
    n.rope_base = (float)num("rope.freq_base").value_or(10000.0);
    n.layer_ffns.assign((size_t)L, 'f');
    if (auto ec = num("expert_count"); ec && *ec > 0) {
        if (!posInt(num("expert_count"), n.n_expert) || !posInt(num("expert_used_count"), n.n_expert_used) ||
            !posInt(num("expert_feed_forward_length"), n.expert_ff))
            return fail("kimi-linear MoE GGUF needs expert_count, expert_used_count and expert_feed_forward_length");
        const int lead = (int)num("leading_dense_block_count").value_or(0.0);
        if (lead < 0 || lead >= L) return fail("bad leading_dense_block_count");
        for (int l = lead; l < L; ++l) n.layer_ffns[(size_t)l] = 'e';
        n.shared_ff = (int)num("expert_shared_count").value_or(0.0) * n.expert_ff;
        n.moe_route_scale = (float)num("expert_weights_scale").value_or(1.0);
        if (!(n.moe_route_scale > 0.0f)) n.moe_route_scale = 1.0f;
        n.moe_norm_topk = true;                           // llama.cpp's Kimi graph always renormalizes
        const int gating = (int)num("expert_gating_func").value_or(2.0);   // 1 softmax, 2 sigmoid
        if (gating != 1 && gating != 2) return fail("unsupported expert_gating_func " + std::to_string(gating));
        n.moe_sigmoid = gating == 2;
        n.moe_n_group = (int)num("expert_group_count").value_or(1.0);
        n.moe_topk_group = (int)num("expert_group_used_count").value_or((double)n.moe_n_group);
        n.moe_selection_bias = g->info("blk." + std::to_string(lead) + ".exp_probs_b.bias") != nullptr;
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

bool load_llama_safetensors(GPT& model, const std::string& path) {
    if (model.config().mamba1()) return load_mamba1_safetensors(model, path);
    if (model.config().layer_mixers.find('h') != std::string::npos) return load_falcon_h1_safetensors(model, path);
    if (model.config().ssm_kda) return load_kimi_linear_safetensors(model, path);
    if (model.config().gdn() || model.config().attn_out_gate) return load_qwen3next_safetensors(model, path);
    auto st = SafeTensors::open(path);
    if (!st) { VGRE_LOG_ERROR("llama_loader", "cannot open " + path); return false; }
    if (st->info("backbone.layers.0.norm.weight") || st->info("model.layers.0.mixer.in_proj.weight") ||
        st->info("model.layers.0.mixer.q_proj.weight")) {          // Mamba-2 / Nemotron-H blocks
        st.reset();
        return load_hybrid_safetensors(model, path);
    }
    {   // Granite MoE / shared MLP, Granite-4 / Bamba Mamba-2 layers
        bool granite = false;
        for (int l = 0; l < model.config().n_layer && !granite; ++l) {
            const std::string p = "model.layers." + std::to_string(l) + ".";
            granite = st->info(p + "mamba.in_proj.weight") || st->info(p + "shared_mlp.input_linear.weight") ||
                      st->info(p + "block_sparse_moe.input_linear.weight");
        }
        if (granite) {
            st.reset();
            return load_granite_safetensors(model, path);
        }
    }
    if (st->info("model.layers.0.self_attn.qkv_proj.weight")) {   // Phi-3: fused projections
        st.reset();
        return load_phi3_safetensors(model, path);
    }
    // Gemma 1 uses Llama's tensor names; a model configured as Gemma (GeGLU,
    // embedding scale) gets the Gemma loader and its (1+g) norm convention.
    if (model.config().gelu_ffn || model.config().embed_scale ||
        st->info("model.layers.0.pre_feedforward_layernorm.weight")) {
        st.reset();
        return load_gemma_safetensors(model, path);
    }
    // Llama 4: `feed_forward.*` blocks, either a text-only checkpoint or the
    // language model of the multimodal one (`language_model.` prefix).
    for (const std::string lp : {"", "language_model."}) {
        if (!st->info(lp + "model.layers.0.feed_forward.gate_proj.weight") &&
            !st->info(lp + "model.layers.0.feed_forward.router.weight"))
            continue;
        LlamaNames nm{
            lp + "model.embed_tokens.weight", lp + "model.norm.weight", lp + "lm_head.weight", lp + "model.layers.",
            "input_layernorm.weight", "self_attn.q_proj.weight", "self_attn.k_proj.weight",
            "self_attn.v_proj.weight", "self_attn.o_proj.weight", "post_attention_layernorm.weight",
            "feed_forward.gate_proj.weight", "feed_forward.up_proj.weight", "feed_forward.down_proj.weight",
            "self_attn.q_proj.bias", "self_attn.k_proj.bias", "self_attn.v_proj.bias"};
        nm.router = "feed_forward.router.weight";
        nm.exp_gate_up = "feed_forward.experts.gate_up_proj";
        nm.exp_down = "feed_forward.experts.down_proj";
        nm.sh_gate = "feed_forward.shared_expert.gate_proj.weight";
        nm.sh_up = "feed_forward.shared_expert.up_proj.weight";
        nm.sh_down = "feed_forward.shared_expert.down_proj.weight";
        nm.gate_input = true;
        // Hugging Face Llama 4 already uses adjacent-pair (complex) RoPE: no permute.
        return loadLlamaCore(model, *st, nm, /*ropePermute=*/false);
    }
    const std::string firstMoe = std::to_string(model.config().first_moe_layer());
    LlamaNames nm{
        "model.embed_tokens.weight", "model.norm.weight", "lm_head.weight", "model.layers.",
        "input_layernorm.weight", "self_attn.q_proj.weight", "self_attn.k_proj.weight",
        "self_attn.v_proj.weight", "self_attn.o_proj.weight", "post_attention_layernorm.weight",
        "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight",
        "self_attn.q_proj.bias", "self_attn.k_proj.bias", "self_attn.v_proj.bias"};
    if (st->info("model.layers.0.block_sparse_moe.gate.weight")) {   // Mixtral
        nm.router = "block_sparse_moe.gate.weight";
        nm.exp_gate = "block_sparse_moe.experts.{e}.w1.weight";
        nm.exp_down = "block_sparse_moe.experts.{e}.w2.weight";
        nm.exp_up = "block_sparse_moe.experts.{e}.w3.weight";
    } else if (st->info("model.layers." + firstMoe + ".mlp.gate.weight")) {
        // Qwen2-MoE / Qwen3-MoE / DeepSeek (the first MoE layer has the router)
        nm.router = "mlp.gate.weight";
        nm.exp_gate = "mlp.experts.{e}.gate_proj.weight";
        nm.exp_up = "mlp.experts.{e}.up_proj.weight";
        nm.exp_down = "mlp.experts.{e}.down_proj.weight";
        nm.sh_gate = "mlp.shared_expert.gate_proj.weight";
        nm.sh_up = "mlp.shared_expert.up_proj.weight";
        nm.sh_down = "mlp.shared_expert.down_proj.weight";
        nm.shexp_gate = "mlp.shared_expert_gate.weight";
        if (st->info("model.layers.0.self_attn.kv_a_proj_with_mqa.weight") ||
            st->info("model.layers." + firstMoe + ".mlp.shared_experts.gate_proj.weight")) {        // DeepSeek-V2/V3
            nm.sh_gate = "mlp.shared_experts.gate_proj.weight";
            nm.sh_up = "mlp.shared_experts.up_proj.weight";
            nm.sh_down = "mlp.shared_experts.down_proj.weight";
            nm.router_bias = "mlp.gate.e_score_correction_bias";
        }
    }
    if (st->info("model.layers.0.self_attn.kv_a_proj_with_mqa.weight")) {   // DeepSeek MLA
        nm.q = "self_attn.q_proj.weight";
        nm.q_a = "self_attn.q_a_proj.weight";
        nm.q_a_norm = "self_attn.q_a_layernorm.weight";
        nm.q_b = "self_attn.q_b_proj.weight";
        nm.kv_a_mqa = "self_attn.kv_a_proj_with_mqa.weight";
        nm.kv_a_norm = "self_attn.kv_a_layernorm.weight";
        nm.kv_b = "self_attn.kv_b_proj.weight";
        nm.mtp_enorm = "enorm.weight";
        nm.mtp_hnorm = "hnorm.weight";
        nm.mtp_eh_proj = "eh_proj.weight";
        nm.mtp_head_norm = "shared_head.norm.weight";
        nm.mtp_embed = "embed_tokens.weight";
        nm.mtp_head = "shared_head.head.weight";
    }
    const bool hasQNorm = st->info("model.layers.0.self_attn.q_norm.weight") != nullptr;
    const bool hasKNorm = st->info("model.layers.0.self_attn.k_norm.weight") != nullptr;
    if (hasQNorm != hasKNorm) {
        VGRE_LOG_ERROR("llama_loader", "checkpoint must contain both q_norm and k_norm tensors");
        return false;
    }
    if (hasQNorm) {
        nm.q_norm = "self_attn.q_norm.weight";
        nm.k_norm = "self_attn.k_norm.weight";
    }
    if (!nm.mtp_enorm.empty()) {
        DeepseekSafeTensorsView view(*st);
        return loadLlamaCore(model, view, nm, /*ropePermute=*/true);
    }
    return loadLlamaCore(model, *st, nm, /*ropePermute=*/true);
}

bool load_gguf_llama(GPT& model, const std::string& path) {
    auto g = GGUF::open(path);
    if (!g) { VGRE_LOG_ERROR("llama_loader", "cannot open " + path); return false; }
    const std::string arch = g->metadataString("general.architecture");
    if (arch == "phi3") {
        g.reset();
        return load_gguf_phi3(model, path);
    }
    if (isGemmaArch(arch)) {
        g.reset();
        return load_gguf_gemma(model, path);
    }
    if (arch == "jamba" || arch == "mamba") {
        g.reset();
        return load_gguf_mamba1(model, path);
    }
    if (arch == "granite" || arch == "granitemoe" || arch == "granitehybrid") {
        g.reset();
        return load_gguf_granite(model, path);
    }
    if (arch == "falcon-h1") {
        g.reset();
        return load_gguf_falcon_h1(model, path);
    }
    if (arch == "mamba2" || arch == "nemotron_h" || arch == "nemotron_h_moe") {
        g.reset();
        return load_gguf_hybrid(model, path);
    }
    if (arch == "qwen3next" || arch == "qwen35" || arch == "qwen35moe") {
        g.reset();
        return load_gguf_qwen3next(model, path);
    }
    if (arch == "kimi-linear") {
        g.reset();
        return load_gguf_kimi_linear(model, path);
    }
    // llama.cpp permutes q/k to the interleaved order only for arch `llama` (its
    // Llama/Mistral conversions); Qwen2 and Qwen3 keep Hugging Face's rotate-half
    // order (NEOX RoPE), so those get the same permute as safetensors.
    const bool qwenMoe = arch == "qwen2moe" || arch == "qwen3moe";
    const bool neox = arch == "qwen2" || arch == "qwen3" || qwenMoe;
    const bool deepseek = arch == "deepseek2";
    const bool llama4 = arch == "llama4";
    if (!arch.empty() && arch != "llama" && !neox && !deepseek && !llama4) {
        VGRE_LOG_ERROR("llama_loader", "GGUF architecture '" + arch + "' is not supported by this loader");
        return false;
    }
    if (deepseek) {
        const double declared = g->metadataNumber(arch + ".nextn_predict_layers").value_or(0.0);
        const double totalBlocks = g->metadataNumber(arch + ".block_count").value_or(0.0);
        if (declared < 0.0 || declared != std::floor(declared) || declared != model.config().mtp_layers ||
            totalBlocks != model.config().n_layer + declared) {
            VGRE_LOG_ERROR("llama_loader", "DeepSeek GGUF block_count/nextn_predict_layers do not match the model config");
            return false;
        }
    }
    if (!applyGgufRope(model, *g, arch, /*partialOk=*/neox || deepseek)) return false;
    LlamaNames nm{
        "token_embd.weight", "output_norm.weight", "output.weight", "blk.",
        "attn_norm.weight", "attn_q.weight", "attn_k.weight", "attn_v.weight",
        "attn_output.weight", "ffn_norm.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight",
        "attn_q.bias", "attn_k.bias", "attn_v.bias"};
    if (arch == "qwen3" || arch == "qwen3moe") {
        nm.q_norm = "attn_q_norm.weight";
        nm.k_norm = "attn_k_norm.weight";
    }
    // Mixture of experts (Mixtral as arch llama, Qwen2-MoE, Qwen3-MoE): llama.cpp
    // stacks each layer's experts into one [E, out, in] tensor.
    if (deepseek) {                     // MLA tensors (llama.cpp keeps DeepSeek's adjacent-pair RoPE)
        nm.q = "attn_q.weight";
        nm.q_a = "attn_q_a.weight";
        nm.q_a_norm = "attn_q_a_norm.weight";
        nm.q_b = "attn_q_b.weight";
        nm.kv_a_mqa = "attn_kv_a_mqa.weight";
        nm.kv_a_norm = "attn_kv_a_norm.weight";
        nm.kv_b = "attn_kv_b.weight";
        nm.k_b = "attn_k_b.weight";
        nm.v_b = "attn_v_b.weight";
        nm.router_bias = "exp_probs_b.bias";
        nm.mtp_enorm = "nextn.enorm.weight";
        nm.mtp_hnorm = "nextn.hnorm.weight";
        nm.mtp_eh_proj = "nextn.eh_proj.weight";
        nm.mtp_head_norm = "nextn.shared_head_norm.weight";
        nm.mtp_embed = "nextn.embed_tokens.weight";
        nm.mtp_head = "nextn.shared_head_head.weight";
    }
    const int firstMoe = model.config().first_moe_layer();
    if (g->info("blk." + std::to_string(firstMoe) + ".ffn_gate_inp.weight")) {
        const Config& c = model.config();
        const std::string a = arch.empty() ? "llama" : arch;
        auto used = g->metadataNumber(a + ".expert_used_count");
        if (c.moe() && used && (int)*used != c.n_expert_used) {
            VGRE_LOG_ERROR("llama_loader", "GGUF routes " + std::to_string((int)*used) + " experts per token; the model has n_expert_used=" +
                                               std::to_string(c.n_expert_used));
            return false;
        }
        nm.router = "ffn_gate_inp.weight";
        nm.exp_gate = "ffn_gate_exps.weight";
        nm.exp_up = "ffn_up_exps.weight";
        nm.exp_down = "ffn_down_exps.weight";
        nm.exps_stacked = true;
        nm.sh_gate = "ffn_gate_shexp.weight";
        nm.sh_up = "ffn_up_shexp.weight";
        nm.sh_down = "ffn_down_shexp.weight";
        nm.shexp_gate = "ffn_gate_inp_shexp.weight";
        nm.gate_input = llama4;          // llama.cpp: weight_before_ffn for Llama 4
    }
    return loadLlamaCore(model, *g, nm, /*ropePermute=*/neox);
}

bool load_gguf_bitnet(GPT& model, const std::string& path) {
    if (!model.config().sub_norm) {
        VGRE_LOG_ERROR("bitnet_loader", "model Config must have sub_norm=true for BitNet");
        return false;
    }
    auto g = GGUF::open(path);
    if (!g) { VGRE_LOG_ERROR("bitnet_loader", "cannot open " + path); return false; }
    // Same GGUF names as llama.cpp (RoPE permute already baked in → ropePermute=false),
    // plus BitNet's two per-block SubLN gains. The ternary linears are I2_S (ggml
    // type 36), dequantized to f32 by the GGUF reader.
    LlamaNames nm{
        "token_embd.weight", "output_norm.weight", "output.weight", "blk.",
        "attn_norm.weight", "attn_q.weight", "attn_k.weight", "attn_v.weight",
        "attn_output.weight", "ffn_norm.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight",
        "attn_q.bias", "attn_k.bias", "attn_v.bias",
        "attn_sub_norm.weight", "ffn_sub_norm.weight"};
    return loadLlamaCore(model, *g, nm, /*ropePermute=*/false);
}

}  // namespace model
}  // namespace xla
}  // namespace vgre
