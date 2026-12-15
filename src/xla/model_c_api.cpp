// C ABI for VGRE-LM + BPE tokenizer — see include/vgre/xla/model_c_api.h.

#include "vgre/xla/model_c_api.h"
#include "vgre/xla/model.h"
#include "vgre/xla/optim.h"
#include "vgre/xla/tokenizer.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <memory>
#include <string>
#include <vector>

using namespace vgre::xla;

// Shared error sink with the autograd C-ABI (defined in autograd_c_api.cpp):
// record exceptions instead of silently swallowing them, so a failed train step
// is queryable via vgre_ag_last_error() rather than corrupting the model unseen.
extern "C" void vgre_ag__set_error(const char* msg);
extern "C" void vgre_ag_clear_error(void);
#define LM_CATCH(...)                                                         \
    catch (const std::exception& ex) { vgre_ag__set_error(ex.what()); __VA_ARGS__; } \
    catch (...) { vgre_ag__set_error("unknown error"); __VA_ARGS__; }

// Opaque handle: a model plus its persistent AdamW state (so train steps chain).
struct vgre_lm {
    std::unique_ptr<model::GPT>   gpt;
    std::unique_ptr<optim::AdamW> opt;
    int   recur_steps = 0;     // decode-time recurrent depth (0 = the model's recur_steps)
    float recur_tol = 0.0f;    // decode-time early-exit tolerance (0 = off)
};

namespace {
void applyDepth(const vgre_lm* m, model::GPT::SampleConfig& sc) {
    sc.recur_steps = m->recur_steps;
    sc.recur_exit_tol = m->recur_tol;
}
}  // namespace

struct vgre_bpe {
    BpeTokenizer tok;
};

// Cluster collectives (resolved within libvgre). When a cluster is connected
// (world>1), average the model's gradients across nodes so the LanguageModel
// trains data-parallel across a CPU cluster; single-node it is skipped.
extern "C" int vgre_cluster_all_reduce(void* ptr, size_t count, int datatype);
extern "C" int vgre_cluster_world_size(void);
static void all_reduce_lm_grads(model::GPT& g) {
    const int world = vgre_cluster_world_size();
    if (world <= 1) return;
    const float inv = 1.0f / (float)world;
    for (auto& p : g.parameters()) {
        if (p->grad.empty()) continue;
        const int rc = vgre_cluster_all_reduce(p->grad.data(), p->grad.size(), 3 /*FLOAT32*/);
        if (rc != 0)   // never step on a local-only gradient as if it were the cluster average
            throw std::runtime_error("cluster gradient all-reduce failed (error " + std::to_string(rc) + ")");
        for (float& gr : p->grad) gr *= inv;
    }
}

extern "C" {

vgre_lm* vgre_lm_create_gqa(int vocab, int n_layer, int d_model, int n_head, int n_kv_head,
                            int d_ff, int max_seq, float dropout, int tie_embeddings,
                            unsigned seed, int attn_bias) {
    try {
        model::Config c;
        c.vocab = vocab; c.n_layer = n_layer; c.d_model = d_model;
        c.n_head = n_head; c.n_kv_head = n_kv_head; c.d_ff = d_ff; c.max_seq = max_seq;
        c.dropout = dropout; c.tie_embeddings = (tie_embeddings != 0);
        c.attn_bias = (attn_bias != 0);
        auto h = new vgre_lm();
        h->gpt = std::make_unique<model::GPT>(c, seed);
        h->opt = std::make_unique<optim::AdamW>(h->gpt->parameters(), 3e-3f);
        return h;
    } LM_CATCH(return nullptr)
}

vgre_lm* vgre_lm_create(int vocab, int n_layer, int d_model, int n_head,
                        int d_ff, int max_seq, float dropout, int tie_embeddings,
                        unsigned seed) {
    // n_kv_head = 0 → multi-head attention (n_kv == n_head); no attention bias.
    return vgre_lm_create_gqa(vocab, n_layer, d_model, n_head, 0, d_ff, max_seq,
                              dropout, tie_embeddings, seed, /*attn_bias=*/0);
}

int vgre_lm_set_rope_norm(vgre_lm* m, float rope_base, float norm_eps) {
    if (!m) return 0;
    try {
        m->gpt->set_rope_norm(rope_base, norm_eps);
        return 1;
    } LM_CATCH(return 0)
}

int vgre_lm_set_sliding_window(vgre_lm* m, int window) {
    if (!m) return 0;
    try {
        m->gpt->set_sliding_window(window);
        return 1;
    } LM_CATCH(return 0)
}

vgre_lm* vgre_lm_create_spec(const char* spec, unsigned seed) {
    if (!spec) return nullptr;
    try {
        model::Config c;
        model::RopeScaling rs;
        std::string s(spec);
        for (char& ch : s) if (ch == ',' || ch == '\n' || ch == '\t') ch = ' ';
        size_t i = 0;
        while (i < s.size()) {
            while (i < s.size() && s[i] == ' ') ++i;
            if (i >= s.size()) break;
            size_t j = s.find(' ', i);
            if (j == std::string::npos) j = s.size();
            const std::string item = s.substr(i, j - i);
            i = j;
            const size_t eq = item.find('=');
            if (eq == std::string::npos || eq == 0 || eq + 1 == item.size())
                throw std::invalid_argument("spec item '" + item + "' is not key=value");
            const std::string key = item.substr(0, eq), val = item.substr(eq + 1);
            size_t used = 0;
            auto asInt = [&]() { const long v = std::stol(val, &used); if (used != val.size()) throw std::invalid_argument(""); return (int)v; };
            auto asFloat = [&]() { const float v = std::stof(val, &used); if (used != val.size()) throw std::invalid_argument(""); return v; };
            auto asBool = [&]() { const int v = asInt(); if (v != 0 && v != 1) throw std::invalid_argument(""); return v == 1; };
            auto asList = [&]() {                       // colon-separated floats
                std::vector<float> out;
                size_t p = 0;
                while (p <= val.size()) {
                    const size_t q = std::min(val.find(':', p), val.size());
                    const std::string tok = val.substr(p, q - p);
                    out.push_back(std::stof(tok, &used));
                    if (used != tok.size()) throw std::invalid_argument("");
                    p = q + 1;
                }
                return out;
            };
            try {
                if      (key == "vocab")              c.vocab = asInt();
                else if (key == "n_layer")            c.n_layer = asInt();
                else if (key == "d_model")            c.d_model = asInt();
                else if (key == "n_head")             c.n_head = asInt();
                else if (key == "n_kv_head")          c.n_kv_head = asInt();
                else if (key == "d_ff")               c.d_ff = asInt();
                else if (key == "max_seq")            c.max_seq = asInt();
                else if (key == "rope_base")          c.rope_base = asFloat();
                else if (key == "norm_eps")           c.norm_eps = asFloat();
                else if (key == "dropout")            c.dropout = asFloat();
                else if (key == "tie_embeddings")     c.tie_embeddings = asBool();
                else if (key == "attn_bias")          c.attn_bias = asBool();
                else if (key == "sliding_window")     c.sliding_window = asInt();
                else if (key == "sub_norm")           c.sub_norm = asBool();
                else if (key == "head_dim")           c.head_dim_override = asInt();
                else if (key == "gelu_ffn")           c.gelu_ffn = asBool();
                else if (key == "embed_scale")        c.embed_scale = asBool();
                else if (key == "sandwich_norm")      c.sandwich_norm = asBool();
                else if (key == "qk_norm")            c.qk_norm = asBool();
                else if (key == "attn_scale")         c.attn_scale = asFloat();
                else if (key == "attn_softcap")       c.attn_softcap = asFloat();
                else if (key == "final_softcap")      c.final_softcap = asFloat();
                else if (key == "sliding_pattern")    c.sliding_pattern = asInt();
                else if (key == "rope_local_base")    c.rope_local_base = asFloat();
                else if (key == "rope_linear_factor") c.rope_linear_factor = asFloat();
                else if (key == "rope_dim")           c.rope_dim = asInt();
                else if (key == "n_expert")           c.n_expert = asInt();
                else if (key == "n_expert_used")      c.n_expert_used = asInt();
                else if (key == "expert_ff")          c.expert_ff = asInt();
                else if (key == "shared_ff")          c.shared_ff = asInt();
                else if (key == "shared_expert_gate") c.shared_expert_gate = asBool();
                else if (key == "moe_norm_topk")      c.moe_norm_topk = asBool();
                else if (key == "moe_sigmoid")        c.moe_sigmoid = asBool();
                else if (key == "moe_route_scale")    c.moe_route_scale = asFloat();
                else if (key == "moe_n_group")        c.moe_n_group = asInt();
                else if (key == "moe_topk_group")     c.moe_topk_group = asInt();
                else if (key == "moe_selection_bias") c.moe_selection_bias = asBool();
                else if (key == "moe_layer_start")    c.moe_layer_start = asInt();
                else if (key == "moe_layer_step")     c.moe_layer_step = asInt();
                else if (key == "moe_gate_input")     c.moe_gate_input = asBool();
                else if (key == "moe_parallel_dense") c.moe_parallel_dense = asBool();
                else if (key == "nope_interval")      c.nope_interval = asInt();
                else if (key == "attn_chunk")         c.attn_chunk = asInt();
                else if (key == "qk_l2_norm")         c.qk_l2_norm = asBool();
                else if (key == "attn_temp_scale")    c.attn_temp_scale = asFloat();
                else if (key == "attn_temp_floor")    c.attn_temp_floor = asFloat();
                else if (key == "global_head_dim")    c.global_head_dim = asInt();
                else if (key == "global_kv_heads")    c.global_kv_heads = asInt();
                else if (key == "global_k_eq_v")      c.global_k_eq_v = asBool();
                else if (key == "global_rope_dim")    c.global_rope_dim = asInt();
                else if (key == "v_norm")             c.v_norm = asBool();
                else if (key == "layer_scalar")       c.layer_scalar = asBool();
                else if (key == "kv_shared_layers")   c.kv_shared_layers = asInt();
                else if (key == "shared_double_ff")   c.shared_double_ff = asBool();
                else if (key == "ple_dim")            c.ple_dim = asInt();
                else if (key == "layer_mixers")       c.layer_mixers = val;
                else if (key == "layer_ffns")         c.layer_ffns = val;
                else if (key == "ffn_relu2")          c.ffn_relu2 = asBool();
                else if (key == "ssm_heads")          c.ssm_heads = asInt();
                else if (key == "ssm_head_dim")       c.ssm_head_dim = asInt();
                else if (key == "ssm_state")          c.ssm_state = asInt();
                else if (key == "ssm_groups")         c.ssm_groups = asInt();
                else if (key == "ssm_conv")           c.ssm_conv = asInt();
                else if (key == "ssm_norm_groups")    c.ssm_norm_groups = asInt();
                else if (key == "ssm_conv_bias")      c.ssm_conv_bias = asBool();
                else if (key == "ssm_kda")            c.ssm_kda = asBool();
                else if (key == "ssm_norm_mode")      c.ssm_norm_mode = asInt();
                else if (key == "moe_latent")         c.moe_latent = asInt();
                else if (key == "attn_out_gate")      c.attn_out_gate = asBool();
                else if (key == "ssm_dt_rank")        c.ssm_dt_rank = asInt();
                else if (key == "embed_mult")         c.embed_mult = asFloat();
                else if (key == "residual_mult")      c.residual_mult = asFloat();
                else if (key == "logits_scaling")     c.logits_scaling = asFloat();
                else if (key == "ssm_bcdt_norm")      c.ssm_bcdt_norm = asInt();
                else if (key == "ssm_bcdt_eps")       c.ssm_bcdt_eps = asFloat();
                else if (key == "q_lora_rank")        c.q_lora_rank = asInt();
                else if (key == "kv_lora_rank")       c.kv_lora_rank = asInt();
                else if (key == "qk_nope_dim")        c.qk_nope_dim = asInt();
                else if (key == "qk_rope_dim")        c.qk_rope_dim = asInt();
                else if (key == "v_head_dim")         c.v_head_dim = asInt();
                else if (key == "mtp_layers")         c.mtp_layers = asInt();
                else if (key == "mtp_loss_weight")    c.mtp_loss_weight = asFloat();
                else if (key == "recur_start")        c.recur_start = asInt();
                else if (key == "recur_layers")       c.recur_layers = asInt();
                else if (key == "recur_steps")        c.recur_steps = asInt();
                else if (key == "rope_type")          rs.type = val;
                else if (key == "rope_factor")        rs.factor = asFloat();
                else if (key == "rope_low_freq_factor")  rs.low_freq_factor = asFloat();
                else if (key == "rope_high_freq_factor") rs.high_freq_factor = asFloat();
                else if (key == "rope_beta_fast")     rs.beta_fast = asFloat();
                else if (key == "rope_beta_slow")     rs.beta_slow = asFloat();
                else if (key == "rope_truncate")      rs.truncate = asBool();
                else if (key == "rope_attn_factor")   rs.attn_factor = asFloat();
                else if (key == "rope_original_ctx")  rs.original_ctx = asInt();
                else if (key == "rope_long_factors")  rs.long_factors = asList();
                else if (key == "rope_short_factors") rs.short_factors = asList();
                else if (key == "rope_freq_factors")  rs.freq_factors = asList();
                else throw std::out_of_range("unknown model option '" + key + "'");
            } catch (const std::out_of_range&) {
                throw;
            } catch (const std::exception&) {
                throw std::invalid_argument("bad value for model option '" + key + "': " + val);
            }
        }
        if (c.sliding_window < 0) throw std::invalid_argument("sliding_window cannot be negative");
        if (!rs.type.empty()) model::apply_rope_scaling(c, rs);
        auto h = new vgre_lm();
        h->gpt = std::make_unique<model::GPT>(c, seed);
        h->opt = std::make_unique<optim::AdamW>(h->gpt->parameters(), 3e-3f);
        return h;
    } LM_CATCH(return nullptr)
}

vgre_lm* vgre_lm_open_deepseek_gguf(const char* path, int max_seq, unsigned seed) {
    if (!path) return nullptr;
    try {
        model::Config c;
        std::string err;
        if (!model::deepseek_config_from_gguf(path, max_seq, c, &err)) throw std::runtime_error(err);
        auto h = std::make_unique<vgre_lm>();
        h->gpt = std::make_unique<model::GPT>(c, seed);
        if (!model::load_gguf_llama(*h->gpt, path))
            throw std::runtime_error(std::string("cannot load DeepSeek weights from ") + path);
        h->opt = std::make_unique<optim::AdamW>(h->gpt->parameters(), 3e-3f);
        return h.release();
    } LM_CATCH(return nullptr)
}

vgre_lm* vgre_lm_open_llama4_gguf(const char* path, int max_seq, unsigned seed) {
    if (!path) return nullptr;
    try {
        model::Config c;
        std::string err;
        if (!model::llama4_config_from_gguf(path, max_seq, c, &err)) throw std::runtime_error(err);
        auto h = std::make_unique<vgre_lm>();
        h->gpt = std::make_unique<model::GPT>(c, seed);
        if (!model::load_gguf_llama(*h->gpt, path))
            throw std::runtime_error(std::string("cannot load Llama 4 weights from ") + path);
        h->opt = std::make_unique<optim::AdamW>(h->gpt->parameters(), 3e-3f);
        return h.release();
    } LM_CATCH(return nullptr)
}

vgre_lm* vgre_lm_open_gemma_gguf(const char* path, int max_seq, unsigned seed) {
    if (!path) return nullptr;
    try {
        model::Config c;
        std::string err;
        if (!model::gemma_config_from_gguf(path, max_seq, c, &err)) throw std::runtime_error(err);
        auto h = std::make_unique<vgre_lm>();
        h->gpt = std::make_unique<model::GPT>(c, seed);
        if (!model::load_gguf_gemma(*h->gpt, path))
            throw std::runtime_error(std::string("cannot load Gemma weights from ") + path);
        h->opt = std::make_unique<optim::AdamW>(h->gpt->parameters(), 3e-3f);
        return h.release();
    } LM_CATCH(return nullptr)
}

vgre_lm* vgre_lm_open_hybrid_gguf(const char* path, int max_seq, unsigned seed) {
    if (!path) return nullptr;
    try {
        model::Config c;
        std::string err;
        if (!model::hybrid_config_from_gguf(path, max_seq, c, &err)) throw std::runtime_error(err);
        auto h = std::make_unique<vgre_lm>();
        h->gpt = std::make_unique<model::GPT>(c, seed);
        if (!model::load_gguf_hybrid(*h->gpt, path))
            throw std::runtime_error(std::string("cannot load Mamba-2 / Nemotron-H weights from ") + path);
        h->opt = std::make_unique<optim::AdamW>(h->gpt->parameters(), 3e-3f);
        return h.release();
    } LM_CATCH(return nullptr)
}

void vgre_lm_free(vgre_lm* m) { delete m; }

int vgre_lm_vocab(const vgre_lm* m) { return m ? m->gpt->config().vocab : 0; }

int vgre_lm_get_rope_norm(const vgre_lm* m, float* rope_base, float* norm_eps) {
    if (!m) return 0;
    if (rope_base) *rope_base = m->gpt->config().rope_base;
    if (norm_eps) *norm_eps = m->gpt->config().norm_eps;
    return 1;
}

long long vgre_lm_num_params(const vgre_lm* m) {
    return m ? (long long)m->gpt->num_parameters() : 0;
}

void vgre_lm_set_bf16_inference(vgre_lm* m, int on) {
    if (m) m->gpt->set_bf16_inference(on != 0);
}

void vgre_lm_set_ternary_inference(vgre_lm* m, int on) {
    if (m) m->gpt->set_ternary_inference(on != 0);
}

void vgre_lm_set_int8_inference(vgre_lm* m, int on) {
    if (m) m->gpt->set_int8_inference(on != 0);
}

void vgre_lm_set_int8_activations(vgre_lm* m, int on) {
    if (m) m->gpt->set_int8_activations(on != 0);
}

void vgre_lm_set_int4_kv_cache(vgre_lm* m, int on) {
    if (m) m->gpt->set_int4_kv_cache(on != 0);
}
void vgre_lm_set_int8_kv_cache(vgre_lm* m, int on) {
    if (m) m->gpt->set_int8_kv_cache(on != 0);
}
void vgre_lm_set_batched_prefill(vgre_lm* m, int on) {
    if (m) m->gpt->set_batched_prefill(on != 0);
}

void vgre_lm_drop_fp32_weights(vgre_lm* m) {
    if (m) try { m->gpt->drop_fp32_weights(); } LM_CATCH()
}

float vgre_lm_train_step(vgre_lm* m, const int* ids, const int* tgt, int T, float lr) {
    if (!m || !ids || !tgt || T <= 0) return -1.0f;
    try {
        std::vector<int> v_ids(ids, ids + T), v_tgt(tgt, tgt + T);
        m->opt->set_lr(lr);
        m->opt->zero_grad();
        autograd::Var loss = model::lm_loss(*m->gpt, v_ids, v_tgt);
        autograd::backward(loss);
        all_reduce_lm_grads(*m->gpt);                 // cluster grad sync (no-op single-node)
        optim::clip_grad_norm(m->gpt->parameters(), 1.0f);
        m->opt->step();
        return loss->data[0];
    } LM_CATCH(return -1.0f)
}

float vgre_lm_accumulate(vgre_lm* m, const int* ids, const int* tgt, int T, float loss_scale) {
    if (!m || !ids || !tgt || T <= 0) return -1.0f;
    try {
        std::vector<int> v_ids(ids, ids + T), v_tgt(tgt, tgt + T);
        autograd::Var loss = model::lm_loss(*m->gpt, v_ids, v_tgt);
        // Scale the loss so a mini-batch of N sequences averages (pass 1/N).
        autograd::Var seed = (loss_scale == 1.0f) ? loss : autograd::scale(loss, loss_scale);
        autograd::backward(seed);   // grads accumulate (+=) into the leaf params
        return loss->data[0];
    } LM_CATCH(return -1.0f)
}

void vgre_lm_optim_step(vgre_lm* m, float lr, float clip) {
    if (!m) return;
    vgre_ag_clear_error();   // so callers can detect failure of this void call
    try {
        m->opt->set_lr(lr);
        all_reduce_lm_grads(*m->gpt);                 // cluster grad sync (no-op single-node)
        if (clip > 0.0f) optim::clip_grad_norm(m->gpt->parameters(), clip);
        m->opt->step();
        m->opt->zero_grad();
    } LM_CATCH()
}

float vgre_cosine_lr(long long step, long long warmup, long long total,
                     float base_lr, float min_lr) {
    return optim::cosine_lr(step, warmup, total, base_lr, min_lr);
}

float vgre_lm_loss(vgre_lm* m, const int* ids, const int* tgt, int T) {
    if (!m || !ids || !tgt || T <= 0) return -1.0f;
    try {
        std::vector<int> v_ids(ids, ids + T), v_tgt(tgt, tgt + T);
        // Forward only — no backward(), no optimizer step.
        autograd::Var loss = model::lm_loss(*m->gpt, v_ids, v_tgt);
        return loss->data[0];
    } LM_CATCH(return -1.0f)
}

int vgre_lm_generate(vgre_lm* m, const int* prompt, int prompt_len, int n_new,
                     float temperature, int top_k, float top_p,
                     float repetition_penalty, unsigned seed, int* out, int max_out) {
    if (!m || !prompt || prompt_len <= 0 || !out || max_out <= 0) return -1;
    try {
        std::vector<int> p(prompt, prompt + prompt_len);
        model::GPT::SampleConfig sc;
        sc.temperature = temperature; sc.top_k = top_k; sc.top_p = top_p;
        sc.repetition_penalty = repetition_penalty; sc.seed = seed;
        applyDepth(m, sc);
        // KV-cached path: O(T) per token.
        std::vector<int> g = m->gpt->generate_cached(p, n_new, sc);
        const int n = (int)std::min<size_t>(g.size(), (size_t)max_out);
        std::memcpy(out, g.data(), sizeof(int) * (size_t)n);
        return n;
    } LM_CATCH(return -1)
}

int vgre_lm_generate_mtp(vgre_lm* m, const int* prompt, int prompt_len, int n_new,
                         int mtp_draft, unsigned seed, int* out, int max_out) {
    if (!m || !prompt || prompt_len <= 0 || !out || max_out <= 0) return -1;
    try {
        std::vector<int> p(prompt, prompt + prompt_len);
        model::GPT::SampleConfig sc;  // MTP draft-and-verify is greedy-only.
        sc.seed = seed;
        applyDepth(m, sc);
        sc.mtp_draft = mtp_draft;
        std::vector<int> g = m->gpt->generate_cached(p, n_new, sc);
        const int n = (int)std::min<size_t>(g.size(), (size_t)max_out);
        std::memcpy(out, g.data(), sizeof(int) * (size_t)n);
        return n;
    } LM_CATCH(return -1)
}

int vgre_lm_set_recur_depth(vgre_lm* m, int steps, float exit_tol) {
    if (!m || steps < 0 || !std::isfinite(exit_tol) || exit_tol < 0.0f) return 0;
    if ((steps > 0 || exit_tol > 0.0f) && !m->gpt->config().recurrent_depth()) return 0;
    m->recur_steps = steps;
    m->recur_tol = exit_tol;
    return 1;
}

int vgre_lm_set_train_recur_steps(vgre_lm* m, int steps) {
    if (!m) return 0;
    try { m->gpt->set_recur_steps(steps); return 1; } LM_CATCH(return 0)
}

int vgre_lm_depth_stats(const vgre_lm* m, long long* rows, long long* passes) {
    if (!m || !rows || !passes) return 0;
    const model::GPT::DepthStats d = m->gpt->last_depth_stats();
    *rows = d.rows;
    *passes = d.passes;
    return 1;
}

int vgre_lm_set_expert_backend(vgre_lm* m, int backend, char* why, int why_len) {
    auto say = [&](const std::string& msg) {
        if (why && why_len > 0) {
            const size_t n = std::min(msg.size(), (size_t)why_len - 1);
            std::memcpy(why, msg.data(), n);
            why[n] = '\0';
        }
    };
    if (!m || (backend != 0 && backend != 1)) { say("invalid model or backend"); return 0; }
    std::string reason;
    const bool ok = m->gpt->set_expert_backend(backend == 1 ? model::GPT::ExpertBackend::Vulkan
                                                            : model::GPT::ExpertBackend::CPU, &reason);
    say(reason);
    return ok ? 1 : 0;
}

int vgre_lm_expert_gpu_stats(const vgre_lm* m, long long* gpu_batches, long long* gpu_rows,
                             long long* cpu_fallbacks) {
    if (!m || !gpu_batches || !gpu_rows || !cpu_fallbacks) return 0;
    const model::GPT::ExpertGpuStats s = m->gpt->expert_gpu_stats();
    *gpu_batches = s.gpu_batches;
    *gpu_rows = s.gpu_rows;
    *cpu_fallbacks = s.cpu_fallbacks;
    return 1;
}

int vgre_lm_generate_speculative(vgre_lm* m, const int* prompt, int prompt_len, int n_new,
                                 int spec_draft_k, unsigned seed, int* out, int max_out) {
    if (!m || !prompt || prompt_len <= 0 || !out || max_out <= 0) return -1;
    try {
        std::vector<int> p(prompt, prompt + prompt_len);
        model::GPT::SampleConfig sc;  // greedy (temperature 0) — spec-decode is greedy/lossless
        sc.seed = seed;
        std::vector<int> g = m->gpt->generate_speculative(p, n_new, spec_draft_k, sc);
        const int n = (int)std::min<size_t>(g.size(), (size_t)max_out);
        std::memcpy(out, g.data(), sizeof(int) * (size_t)n);
        return n;
    } LM_CATCH(return -1)
}

int vgre_lm_generate_stream(vgre_lm* m, const int* prompt, int prompt_len, int n_new,
                            float temperature, int top_k, float top_p,
                            float repetition_penalty, unsigned seed, int spec_draft_k,
                            vgre_lm_token_cb on_token, void* user, int* out, int max_out) {
    if (!m || !prompt || prompt_len <= 0 || !out || max_out <= 0) return -1;
    if (spec_draft_k > 0 && temperature > 0.0f) return -1;   // speculative decoding is greedy
    try {
        std::vector<int> p(prompt, prompt + prompt_len);
        model::GPT::SampleConfig sc;
        sc.temperature = temperature; sc.top_k = top_k; sc.top_p = top_p;
        sc.repetition_penalty = repetition_penalty; sc.seed = seed;
        applyDepth(m, sc);
        if (on_token)
            sc.on_token = [on_token, user](int tok) { return on_token(tok, user) == 0; };
        std::vector<int> g = m->gpt->generate_cached(p, n_new, sc, spec_draft_k > 0 ? spec_draft_k : 0);
        const int n = (int)std::min<size_t>(g.size(), (size_t)max_out);
        std::memcpy(out, g.data(), sizeof(int) * (size_t)n);
        return n;
    } LM_CATCH(return -1)
}

struct vgre_lm_batch {
    vgre_lm* lm = nullptr;
    std::unique_ptr<model::BatchDecoder> dec;
    std::vector<model::BatchDecoder::Event> backlog;   // events beyond a caller's cap
};

vgre_lm_batch* vgre_lm_batch_create(vgre_lm* m, int max_prefill_rows) {
    if (!m || !m->gpt) return nullptr;
    try {
        auto* b = new vgre_lm_batch();
        b->lm = m;
        b->dec = std::make_unique<model::BatchDecoder>(*m->gpt, max_prefill_rows > 0 ? max_prefill_rows : 512);
        return b;
    } LM_CATCH(return nullptr)
}

void vgre_lm_batch_free(vgre_lm_batch* b) { delete b; }

int vgre_lm_batch_add(vgre_lm_batch* b, const int* prompt, int prompt_len, int n_new,
                      float temperature, int top_k, float top_p, float repetition_penalty,
                      unsigned seed, const int* stop_ids, int n_stop) {
    if (!b || !prompt || prompt_len <= 0 || n_stop < 0 || (n_stop > 0 && !stop_ids)) return -1;
    try {
        model::GPT::SampleConfig sc;
        sc.temperature = temperature; sc.top_k = top_k; sc.top_p = top_p;
        sc.repetition_penalty = repetition_penalty; sc.seed = seed;
        applyDepth(b->lm, sc);
        return b->dec->add(std::vector<int>(prompt, prompt + prompt_len), n_new, sc,
                           std::vector<int>(stop_ids, stop_ids + n_stop));
    } LM_CATCH(return -1)
}

int vgre_lm_batch_step(vgre_lm_batch* b, int* ids, int* tokens, int* finished, int cap) {
    if (!b || !ids || !tokens || !finished || cap <= 0) return -1;
    try {
        if (b->backlog.empty()) b->backlog = b->dec->step();
        const int n = (int)std::min<size_t>(b->backlog.size(), (size_t)cap);
        for (int i = 0; i < n; ++i) {
            ids[i] = b->backlog[(size_t)i].id;
            tokens[i] = b->backlog[(size_t)i].token;
            finished[i] = b->backlog[(size_t)i].finished ? 1 : 0;
        }
        b->backlog.erase(b->backlog.begin(), b->backlog.begin() + n);
        return n;
    } LM_CATCH(return -1)
}

void vgre_lm_batch_cancel(vgre_lm_batch* b, int id) {
    if (!b) return;
    try {
        b->dec->cancel(id);
        auto& bl = b->backlog;
        bl.erase(std::remove_if(bl.begin(), bl.end(), [id](const model::BatchDecoder::Event& e) { return e.id == id; }),
                 bl.end());
    } LM_CATCH()
}

int vgre_lm_batch_active(const vgre_lm_batch* b) { return b ? b->dec->active() : 0; }

int vgre_lm_save(vgre_lm* m, const char* path) {
    if (!m || !path) return 0;
    try { return model::save_checkpoint(*m->gpt, path) ? 1 : 0; } LM_CATCH(return 0)
}

int vgre_lm_load(vgre_lm* m, const char* path) {
    if (!m || !path) return 0;
    try { return model::load_checkpoint(*m->gpt, path) ? 1 : 0; } LM_CATCH(return 0)
}

int vgre_lm_load_llama(vgre_lm* m, const char* path) {
    if (!m || !path) return 0;
    try { return model::load_llama_safetensors(*m->gpt, path) ? 1 : 0; } LM_CATCH(return 0)
}

int vgre_lm_load_gguf(vgre_lm* m, const char* path) {
    if (!m || !path) return 0;
    try { return model::load_gguf_llama(*m->gpt, path) ? 1 : 0; } LM_CATCH(return 0)
}

vgre_bpe* vgre_bpe_create(void) { try { return new vgre_bpe(); } LM_CATCH(return nullptr) }
void      vgre_bpe_free(vgre_bpe* t) { delete t; }

void vgre_bpe_train(vgre_bpe* t, const char* corpus, int num_merges) {
    if (!t || !corpus) return;
    try { t->tok.train(std::string(corpus), num_merges); } LM_CATCH()
}

int vgre_bpe_vocab_size(const vgre_bpe* t) {
    if (!t) return 0;
    return t->tok.hfReady() ? t->tok.hfVocabSize() : t->tok.vocabSize();
}

int vgre_bpe_load_hf(vgre_bpe* t, const char* tokenizer_json_path) {
    if (!t || !tokenizer_json_path) return 0;
    try { return t->tok.loadHf(std::string(tokenizer_json_path)) ? 1 : 0; } LM_CATCH(return 0)
}

int vgre_bpe_load_gpt2(vgre_bpe* t, const char* vocab_json_path, const char* merges_txt_path) {
    if (!t || !vocab_json_path || !merges_txt_path) return 0;
    try {
        return t->tok.loadGpt2(std::string(vocab_json_path), std::string(merges_txt_path)) ? 1 : 0;
    } LM_CATCH(return 0)
}

int vgre_bpe_special_id(const vgre_bpe* t, const char* content) {
    if (!t || !content) return -1;
    try { return t->tok.specialTokenId(std::string(content)); } LM_CATCH(return -1)
}

int vgre_bpe_encode(const vgre_bpe* t, const char* text, int* out, int max_out) {
    if (!t || !text || !out || max_out <= 0) return -1;
    try {
        std::vector<int> ids = t->tok.hfReady()   ? t->tok.encodeHf(std::string(text))
                               : t->tok.gpt2Ready() ? t->tok.encodeGpt2(std::string(text))
                                                    : t->tok.encode(std::string(text));
        const int n = (int)std::min<size_t>(ids.size(), (size_t)max_out);
        std::memcpy(out, ids.data(), sizeof(int) * (size_t)n);
        return n;
    } LM_CATCH(return -1)
}

int vgre_bpe_decode(const vgre_bpe* t, const int* ids, int n, char* out, int max_out) {
    if (!t || !ids || n < 0 || !out || max_out <= 0) return -1;
    try {
        std::vector<int> v(ids, ids + n);
        std::string s = t->tok.hfReady()     ? t->tok.decodeHf(v)
                        : t->tok.gpt2Ready() ? t->tok.decodeGpt2(v)
                                             : t->tok.decode(v);
        const int len = (int)std::min<size_t>(s.size(), (size_t)(max_out - 1));
        std::memcpy(out, s.data(), (size_t)len);
        out[len] = '\0';
        return len;
    } LM_CATCH(return -1)
}

// ── Premium tokenizer surface ────────────────────────────────────────────────

void vgre_bpe_reset(vgre_bpe* t) {
    if (!t) return;
    try { t->tok.reset(); } LM_CATCH()
}

int vgre_bpe_last_error(const vgre_bpe* t) {
    if (!t) return (int)TokenizerError::NotLoaded;
    return (int)t->tok.lastError();
}

const char* vgre_bpe_last_error_message(const vgre_bpe* t) {
    if (!t) return "null tokenizer";
    return t->tok.lastErrorMessage().c_str();
}

const char* vgre_bpe_error_string(int code) {
    return tokenizerErrorString((TokenizerError)code);
}

int vgre_bpe_validate(const vgre_bpe* t) {
    if (!t) return 0;
    try { return t->tok.validate() ? 1 : 0; } LM_CATCH(return 0)
}

int vgre_bpe_is_valid_utf8(const char* data, int len, int* why, int* at_byte) {
    if (!data || len < 0) { if (why) *why = (int)TokenizerError::InvalidUtf8; return 0; }
    try {
        TokenizerError e = TokenizerError::Ok;
        size_t at = 0;
        bool ok = BpeTokenizer::isValidUtf8(std::string(data, (size_t)len), &e, &at);
        if (why) *why = (int)e;
        if (at_byte) *at_byte = (int)at;
        return ok ? 1 : 0;
    } LM_CATCH(return 0)
}

int vgre_bpe_encode_checked(vgre_bpe* t, const char* text, int* out, int max_out) {
    if (!t || !text || !out || max_out <= 0) return -1;
    try {
        std::vector<int> ids;
        bool ok = t->tok.hfReady()     ? t->tok.encodeHfChecked(std::string(text), ids)
                  : t->tok.gpt2Ready() ? t->tok.encodeGpt2Checked(std::string(text), ids)
                                       : t->tok.encodeChecked(std::string(text), ids);
        if (!ok) return -1;
        const int n = (int)std::min<size_t>(ids.size(), (size_t)max_out);
        std::memcpy(out, ids.data(), sizeof(int) * (size_t)n);
        return n;
    } LM_CATCH(return -1)
}

int vgre_bpe_decode_checked(vgre_bpe* t, const int* ids, int n, char* out, int max_out) {
    if (!t || !ids || n < 0 || !out || max_out <= 0) return -1;
    try {
        std::vector<int> v(ids, ids + n);
        std::string s;
        bool ok = t->tok.hfReady()     ? t->tok.decodeHfChecked(v, s)
                  : t->tok.gpt2Ready() ? t->tok.decodeGpt2Checked(v, s)
                                       : t->tok.decodeChecked(v, s);
        if (!ok) return -1;
        const int len = (int)std::min<size_t>(s.size(), (size_t)(max_out - 1));
        std::memcpy(out, s.data(), (size_t)len);
        out[len] = '\0';
        return len;
    } LM_CATCH(return -1)
}

int vgre_bpe_added_token_count(const vgre_bpe* t) {
    if (!t) return 0;
    return (int)t->tok.addedTokens().size();
}

int vgre_bpe_added_token(const vgre_bpe* t, int index, char* content, int content_cap,
                         int* id, int* special, int* lstrip, int* rstrip,
                         int* single_word, int* normalized) {
    if (!t || index < 0) return 0;
    const auto& toks = t->tok.addedTokens();
    if (index >= (int)toks.size()) return 0;
    const AddedToken& a = toks[(size_t)index];
    if (content && content_cap > 0) {
        const int len = (int)std::min<size_t>(a.content.size(), (size_t)(content_cap - 1));
        std::memcpy(content, a.content.data(), (size_t)len);
        content[len] = '\0';
    }
    if (id) *id = a.id;
    if (special) *special = a.special ? 1 : 0;
    if (lstrip) *lstrip = a.lstrip ? 1 : 0;
    if (rstrip) *rstrip = a.rstrip ? 1 : 0;
    if (single_word) *single_word = a.singleWord ? 1 : 0;
    if (normalized) *normalized = a.normalized ? 1 : 0;
    return 1;
}

}  // extern "C"
