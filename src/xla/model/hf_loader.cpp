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

#include <cstring>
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
// Per-head RoPE-convention permute of output rows: HF row i → 2i, i+hd/2 → 2i+1.
std::vector<float> ropePermuteRows(const std::vector<float>& in, int H, int hd, int64_t C) {
    std::vector<float> out((size_t)H * hd * C);
    const int half = hd / 2;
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
};

// Reader is SafeTensors or GGUF — both expose info(name)->shape and load(name, Literal&).
template <class Reader>
bool loadLlamaCore(GPT& model, Reader& rd, const LlamaNames& nm, bool ropePermute) {
    const Config& c = model.config();
    const int D = c.d_model, H = c.n_head, hd = c.head_dim(), V = c.vocab, Ln = c.n_layer;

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
    auto src = [&](int i, const std::string& suf) { return nm.prefix + std::to_string(i) + "." + suf; };
    auto vp  = [&](int i, const std::string& suf) { return "layers." + std::to_string(i) + "." + suf; };
    const int KVH = c.kv_heads();   // target K/V heads: == H for MHA, < H for GQA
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
        if (doPermute) w = ropePermuteRows(w, targetHeads, hd, D);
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
        if (doPermute) w = ropePermuteRows(w, targetHeads, hd, 1);
        put(vgreName, w);
    };

    { int64_t R, C; auto w = loadMat(nm.embed, R, C);
      if (ok && (R != V || C != D)) { VGRE_LOG_ERROR("llama_loader", "embed shape"); ok = false; }
      if (ok) put("tok_emb", w); }
    { int64_t R, C; auto w = loadMat(nm.norm, R, C); if (ok) put("final_g", w); }
    if (!c.tie_embeddings) {
        int64_t R, C; auto w = loadMat(nm.lmhead, R, C);
        if (ok && (R != V || C != D)) { VGRE_LOG_ERROR("llama_loader", "lm_head shape"); ok = false; }
        if (ok) put("lm_head", transpose(w, V, D));
    }
    for (int l = 0; l < Ln && ok; ++l) {
        int64_t R, C;
        put(vp(l, "ln1_g"), loadMat(src(l, nm.attn_norm), R, C));
        put(vp(l, "ln2_g"), loadMat(src(l, nm.ffn_norm), R, C));
        loadHeads(src(l, nm.q), vp(l, "Wq"), H,   ropePermute);   // query: H heads
        loadHeads(src(l, nm.k), vp(l, "Wk"), KVH, ropePermute);   // key:   KVH heads (RoPE)
        loadHeads(src(l, nm.v), vp(l, "Wv"), KVH, false);         // value: KVH heads (no RoPE)
        { auto w = loadMat(src(l, nm.o),    R, C); if (ok) put(vp(l, "Wo"),    transpose(w, R, C)); }
        // Q/K/V bias (Qwen2): load iff the model was built with attn_bias; a
        // bias-bearing checkpoint loaded into a bias-less model fails clearly.
        const bool ckptHasBias = rd.info(src(l, nm.qb)) != nullptr;
        if (ckptHasBias && !c.attn_bias) {
            VGRE_LOG_ERROR("llama_loader", "checkpoint has attention bias — construct the model with attn_bias=true");
            ok = false;
        } else if (c.attn_bias) {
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
        { auto w = loadMat(src(l, nm.gate), R, C); if (ok) put(vp(l, "Wgate"), transpose(w, R, C)); }
        { auto w = loadMat(src(l, nm.up),   R, C); if (ok) put(vp(l, "Wup"),   transpose(w, R, C)); }
        { auto w = loadMat(src(l, nm.down), R, C); if (ok) put(vp(l, "Wdown"), transpose(w, R, C)); }
    }
    return ok;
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
    const Info* info(const std::string& name) {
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
    Reader& rd_;
    std::unordered_map<std::string, Slice> slices_;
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
    // Variants this loader does not implement are refused rather than loaded wrong:
    // LongRoPE (128k-context Phi-3, rope factor tensors) and partial rotary
    // embeddings (rope dimension count below the head size, e.g. Phi-4-mini).
    if (g->info("rope_factors_long.weight") || g->info("rope_factors_short.weight")) {
        VGRE_LOG_ERROR("phi3_loader", "LongRoPE (rope_factors_*) Phi-3 variants are not supported");
        return false;
    }
    if (auto rd = g->metadataNumber("phi3.rope.dimension_count"); rd && (int)*rd != c.head_dim()) {
        VGRE_LOG_ERROR("phi3_loader", "partial rotary embeddings (rope dimension " + std::to_string((int)*rd) +
                                          " < head size) are not supported");
        return false;
    }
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

bool load_llama_safetensors(GPT& model, const std::string& path) {
    auto st = SafeTensors::open(path);
    if (!st) { VGRE_LOG_ERROR("llama_loader", "cannot open " + path); return false; }
    if (st->info("model.layers.0.self_attn.qkv_proj.weight")) {   // Phi-3: fused projections
        st.reset();
        return load_phi3_safetensors(model, path);
    }
    LlamaNames nm{
        "model.embed_tokens.weight", "model.norm.weight", "lm_head.weight", "model.layers.",
        "input_layernorm.weight", "self_attn.q_proj.weight", "self_attn.k_proj.weight",
        "self_attn.v_proj.weight", "self_attn.o_proj.weight", "post_attention_layernorm.weight",
        "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight",
        "self_attn.q_proj.bias", "self_attn.k_proj.bias", "self_attn.v_proj.bias"};
    return loadLlamaCore(model, *st, nm, /*ropePermute=*/true);
}

bool load_gguf_llama(GPT& model, const std::string& path) {
    auto g = GGUF::open(path);
    if (!g) { VGRE_LOG_ERROR("llama_loader", "cannot open " + path); return false; }
    if (g->metadataString("general.architecture") == "phi3") {
        g.reset();
        return load_gguf_phi3(model, path);
    }
    // GGUF already stores q/k interleaved (llama.cpp's conversion permute), so no
    // RoPE permute on load — it matches VGRE's interleaved RoPE directly.
    LlamaNames nm{
        "token_embd.weight", "output_norm.weight", "output.weight", "blk.",
        "attn_norm.weight", "attn_q.weight", "attn_k.weight", "attn_v.weight",
        "attn_output.weight", "ffn_norm.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight",
        "attn_q.bias", "attn_k.bias", "attn_v.bias"};
    return loadLlamaCore(model, *g, nm, /*ropePermute=*/false);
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
