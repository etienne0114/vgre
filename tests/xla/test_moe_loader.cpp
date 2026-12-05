// Mixture-of-experts, latent-attention and Llama 4 models: load the tiny fixtures in tests/data/moe_tiny/<kind>
// from Hugging Face safetensors (one tensor per expert) and from llama.cpp-layout
// GGUF (experts stacked per projection), and match the transformers reference
// logits recorded by make_fixture.py:
//   mixtral  — 4 experts, top-2, renormalized gates (GGUF arch llama)
//   qwen2moe — 4 experts, top-2, plain softmax gates, Q/K/V bias, a shared
//              expert scaled by sigmoid(x·w) (GGUF arch qwen2moe)
//   qwen3moe — 6 experts, top-2, renormalized gates, QK-norm, 24-wide head
//              (GGUF arch qwen3moe)
//   deepseek_v2 — multi-head latent attention without a query bottleneck, a
//              leading dense layer, softmax group-limited routing, two shared
//              experts, scaled gates (GGUF arch deepseek2, configured from metadata)
//   deepseek_v3 — latent attention with a query bottleneck and YaRN, sigmoid
//              gates with a selection bias, top-2-sum groups, renormalized and
//              scaled gates (GGUF with llama.cpp's split k_b / v_b)
//   llama4   — dense and MoE layers interleaved, input-gated sigmoid top-2
//              experts plus a shared expert, NoPE layers with attention
//              temperature, 4-token attention chunks, L2 QK-norm, llama3 RoPE
//              (GGUF arch llama4, configured from metadata as llama.cpp does)
//   gemma4   — dense Gemma 4: sliding and global layers with different head
//              sizes and KV heads, keys reused as values on global layers, value
//              norm, proportional partial RoPE, the last two layers sharing K/V
//              (with double-wide MLPs), per-layer output scalars (GGUF arch
//              gemma4 configured from its per-layer metadata arrays)
//   gemma4_ple — Gemma 4 with per-layer embeddings (E2B-style PLE table,
//              projection and per-layer gated injection), both formats
//   gemma4_moe — the Gemma 4 MoE block: routed GeGLU experts (fused gate_up,
//              router with its own norm and gain, per-expert scales) beside the
//              dense MLP, each branch post-normed (both formats)
// Every inference path must agree with the forward pass (sequential and batched
// prefill, speculative verification, continuous batching), the quantized weight
// modes keep the experts, a checkpoint that does not match the configuration is
// refused, and the backward pass through the router gates and experts is
// checked against finite differences.
#undef NDEBUG
#include "vgre/xla/model.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

using namespace vgre::xla::model;
namespace ag = vgre::xla::autograd;

static int g_fail = 0;
#define CHECK(c, m) do { if (!(c)) { std::printf("FAIL: %s (line %d)\n", std::string(m).c_str(), __LINE__); ++g_fail; } } while (0)

static const std::vector<int> kIds = {1, 45, 99, 17, 200, 3, 128, 64, 7, 250, 11, 90, 33, 160, 5, 42};

static int argmaxRow(const float* row, int V) {
    int a = 0;
    for (int v = 1; v < V; ++v) if (row[v] > row[a]) a = v;
    return a;
}

static Config deepseekConfig(const std::string& kind) {
    Config c;
    c.vocab = 256; c.n_layer = 3; c.d_model = 64; c.n_head = 4; c.d_ff = 96; c.max_seq = 128;
    c.norm_eps = 1e-6f; c.tie_embeddings = false;
    c.kv_lora_rank = 32; c.qk_rope_dim = 8; c.qk_nope_dim = 16; c.v_head_dim = 12;
    c.n_expert = 8; c.n_expert_used = 2; c.expert_ff = 32; c.moe_layer_start = 1;
    c.moe_n_group = 4; c.moe_topk_group = 2;
    if (kind == "deepseek_v2") {
        c.shared_ff = 64; c.moe_norm_topk = false; c.moe_route_scale = 1.5f;
    } else {
        c.q_lora_rank = 24; c.shared_ff = 32; c.moe_sigmoid = true; c.moe_selection_bias = true;
        c.moe_norm_topk = true; c.moe_route_scale = 2.5f;
        const float m = 1.0f + 0.1f * std::log(4.0f);              // YaRN mscale_all_dim correction
        c.attn_scale = m * m / std::sqrt(24.0f);
    }
    return c;
}

static Config llama4Config() {
    Config c;
    c.vocab = 256; c.n_layer = 4; c.d_model = 64; c.n_head = 4; c.n_kv_head = 2; c.d_ff = 96; c.max_seq = 128;
    c.norm_eps = 1e-5f; c.tie_embeddings = false; c.rope_base = 500000.0f;
    c.n_expert = 4; c.n_expert_used = 2; c.expert_ff = 32; c.shared_ff = 32; c.moe_layer_step = 2;
    c.moe_sigmoid = true; c.moe_norm_topk = false; c.moe_gate_input = true;
    c.nope_interval = 4; c.attn_chunk = 4; c.qk_l2_norm = true; c.attn_temp_scale = 0.1f; c.attn_temp_floor = 4.0f;
    return c;
}

static Config gemma4Config() {
    Config c;
    c.vocab = 256; c.n_layer = 6; c.d_model = 64; c.n_head = 4; c.n_kv_head = 2; c.d_ff = 48; c.max_seq = 128;
    c.head_dim_override = 16; c.norm_eps = 1e-6f; c.tie_embeddings = true;
    c.gelu_ffn = true; c.embed_scale = true; c.sandwich_norm = true; c.qk_norm = true;
    c.attn_scale = 1.0f; c.final_softcap = 30.0f;
    c.sliding_window = 4; c.sliding_pattern = 3; c.rope_base = 1e6f; c.rope_local_base = 1e4f;
    c.global_head_dim = 32; c.global_kv_heads = 1; c.global_k_eq_v = true; c.global_rope_dim = 8;
    c.v_norm = true; c.layer_scalar = true; c.kv_shared_layers = 2; c.shared_double_ff = true;
    return c;
}

static Config configFor(const std::string& kind) {
    if (kind.rfind("deepseek", 0) == 0) return deepseekConfig(kind);
    if (kind == "llama4") return llama4Config();
    if (kind == "gemma4") return gemma4Config();
    if (kind == "gemma4_ple") {
        // Per-layer embeddings (8 per layer); global layers 32-wide with their own
        // V projection and the sliding layers' 2 KV heads; the last two layers share K/V.
        Config c = gemma4Config();
        c.n_layer = 4; c.sliding_pattern = 2; c.global_kv_heads = 0; c.global_k_eq_v = false;
        c.shared_double_ff = false; c.ple_dim = 8;
        return c;
    }
    if (kind == "gemma4_moe") {
        // Gemma 4 MoE block on every layer: 4 experts (16 wide), top-2, beside the
        // 48-wide dense MLP; no KV sharing.
        Config c = gemma4Config();
        c.n_layer = 4; c.sliding_pattern = 2; c.kv_shared_layers = 0; c.shared_double_ff = false;
        c.n_expert = 4; c.n_expert_used = 2; c.expert_ff = 16; c.shared_ff = 48; c.moe_parallel_dense = true;
        return c;
    }
    Config c;
    c.vocab = 256; c.n_layer = 2; c.d_model = 64; c.n_head = 4; c.n_kv_head = 2; c.max_seq = 128;
    c.norm_eps = 1e-5f; c.tie_embeddings = false;
    c.n_expert_used = 2;
    if (kind == "mixtral") {
        c.d_ff = 96; c.n_expert = 4; c.rope_base = 1000000.0f;
    } else if (kind == "qwen2moe") {
        c.d_ff = 96; c.n_expert = 4; c.expert_ff = 48; c.shared_ff = 80; c.shared_expert_gate = true;
        c.moe_norm_topk = false; c.attn_bias = true;
    } else {
        c.d_ff = 96; c.n_expert = 6; c.expert_ff = 40; c.head_dim_override = 24; c.qk_norm = true;
    }
    return c;
}

static void checkKind(const std::string& root, const std::string& kind) {
    const std::string dir = root + "/" + kind;
    const Config cfg = configFor(kind);
    const int V = cfg.vocab, T = (int)kIds.size();
    std::vector<float> ref((size_t)T * V);
    {
        std::ifstream f(dir + "/ref_logits.f32", std::ios::binary);
        CHECK((bool)f, kind + " reference logits present");
        f.read(reinterpret_cast<char*>(ref.data()), (std::streamsize)(ref.size() * sizeof(float)));
    }
    const std::vector<float>* want = &ref;   // the reference the next check() compares with
    auto check = [&](const std::string& what, bool loaded, GPT& g) {
        CHECK(loaded, what + " loads");
        if (!loaded) return;
        const auto logits = g.forward(kIds);
        double worst = 0.0;
        int argmaxOk = 0;
        for (int t = 0; t < T; ++t) {
            for (int v = 0; v < V; ++v)
                worst = std::max(worst, (double)std::fabs(logits->data[(size_t)t * V + v] - (*want)[(size_t)t * V + v]));
            argmaxOk += argmaxRow(&logits->data[(size_t)t * V], V) == argmaxRow(&(*want)[(size_t)t * V], V);
        }
        std::printf("%-22s max |logit - HF| = %.2e, argmax agrees %d/%d\n", what.c_str(), worst, argmaxOk, T);
        CHECK(worst < 2e-4, what + " logits match Hugging Face");
        CHECK(argmaxOk == T, what + " greedy tokens match Hugging Face");

        std::vector<int> prompt(kIds.begin(), kIds.begin() + 10);
        std::vector<int> expect = prompt;
        for (int k = 0; k < 5; ++k) {
            const auto l = g.forward(expect);
            expect.push_back(argmaxRow(&l->data[(expect.size() - 1) * (size_t)V], V));
        }
        g.set_batched_prefill(false);
        CHECK(g.generate_cached(prompt, 5) == expect, what + " sequential-prefill decode == forward greedy");
        g.set_batched_prefill(true);
        CHECK(g.generate_cached(prompt, 5) == expect, what + " batched-prefill decode == forward greedy");
        CHECK(g.generate_cached(prompt, 5, GPT::SampleConfig{}, 3) == expect, what + " speculative decode");

        BatchDecoder bd(g, 4);
        std::vector<int> other(kIds.begin() + 3, kIds.begin() + 14);
        const auto otherExpect = g.generate_cached(other, 4);
        const int a = bd.add(prompt, 5, GPT::SampleConfig{});
        const int b = bd.add(other, 4, GPT::SampleConfig{});
        std::map<int, std::vector<int>> out{{a, prompt}, {b, other}};
        for (int guard = 0; bd.active() > 0 && guard < 200; ++guard)
            for (const auto& e : bd.step()) if (e.token >= 0) out[e.id].push_back(e.token);
        CHECK(out[a] == expect && out[b] == otherExpect, what + " continuous batching == single runs");

        // bf16 keeps the fp32 reductions on rounded weights: same greedy tokens here.
        g.set_bf16_inference(true);
        CHECK(g.generate_cached(prompt, 5) == expect, what + " bf16 decode");
        g.set_bf16_inference(false);
        g.set_int8_inference(true);
        CHECK(g.generate_cached(prompt, 5).size() == expect.size(), what + " int8 decode runs");
        g.set_int8_inference(false);
        g.set_ternary_inference(true);
        CHECK(g.generate_cached(prompt, 5).size() == expect.size(), what + " ternary decode runs");
        g.set_ternary_inference(false);
    };
    // Safetensors carry no RoPE description: DeepSeek-V3's YaRN comes from config.json.
    auto withRope = [&](GPT& g) {
        RopeScaling rs;
        if (kind == "deepseek_v3") {
            rs.type = "yarn"; rs.factor = 4.0f; rs.original_ctx = 32; rs.attn_factor = 1.0f;
        } else if (kind == "llama4") {
            rs.type = "llama3"; rs.factor = 8.0f; rs.low_freq_factor = 1.0f; rs.high_freq_factor = 4.0f;
            rs.original_ctx = 32;
        } else {
            return;
        }
        g.set_rope_scaling(0, rs);
    };
    { GPT g(cfg, 1); withRope(g); check(kind + " safetensors", load_llama_safetensors(g, dir + "/model.safetensors"), g); }
    if (kind.rfind("deepseek", 0) == 0) {
        // The GGUF metadata alone configures the model (as llama.cpp reads it).
        Config gc;
        std::string err;
        const bool ok = deepseek_config_from_gguf(dir + "/model.gguf", 128, gc, &err);
        CHECK(ok, kind + " config from GGUF: " + err);
        if (ok) {
            CHECK(gc.kv_lora_rank == cfg.kv_lora_rank && gc.q_lora_rank == cfg.q_lora_rank &&
                  gc.qk_nope_dim == cfg.qk_nope_dim && gc.qk_rope_dim == cfg.qk_rope_dim &&
                  gc.v_head_dim == cfg.v_head_dim, kind + " GGUF latent-attention dimensions");
            CHECK(gc.n_expert == cfg.n_expert && gc.n_expert_used == cfg.n_expert_used && gc.expert_ff == cfg.expert_ff &&
                  gc.shared_ff == cfg.shared_ff && gc.moe_layer_start == cfg.moe_layer_start &&
                  gc.moe_sigmoid == cfg.moe_sigmoid && gc.moe_norm_topk == cfg.moe_norm_topk &&
                  gc.moe_route_scale == cfg.moe_route_scale && gc.moe_n_group == cfg.moe_n_group &&
                  gc.moe_topk_group == cfg.moe_topk_group && gc.moe_selection_bias == cfg.moe_selection_bias,
                  kind + " GGUF expert routing");
            CHECK(std::fabs(gc.attn_scale_value() - cfg.attn_scale_value()) < 1e-6f, kind + " GGUF attention scale");
            GPT g(gc, 1);
            check(kind + " gguf", load_gguf_llama(g, dir + "/model.gguf"), g);
        }
    } else if (kind == "llama4") {
        // llama.cpp reads a Llama 4 GGUF with 8192-token chunks and temperature
        // floor (whatever the original config said); the fixture's second reference
        // runs the same weights that way.
        std::vector<float> refGguf((size_t)T * V);
        std::ifstream f(dir + "/ref_logits_gguf.f32", std::ios::binary);
        CHECK((bool)f, kind + " GGUF reference logits present");
        f.read(reinterpret_cast<char*>(refGguf.data()), (std::streamsize)(refGguf.size() * sizeof(float)));
        Config gc;
        std::string err;
        const bool ok = llama4_config_from_gguf(dir + "/model.gguf", 128, gc, &err);
        CHECK(ok, kind + " config from GGUF: " + err);
        if (ok) {
            CHECK(gc.n_layer == cfg.n_layer && gc.n_kv_head == cfg.n_kv_head && gc.d_ff == cfg.d_ff &&
                  gc.head_dim() == cfg.head_dim() && gc.rope_base == cfg.rope_base, kind + " GGUF dimensions");
            CHECK(gc.n_expert == cfg.n_expert && gc.n_expert_used == cfg.n_expert_used && gc.expert_ff == cfg.expert_ff &&
                  gc.shared_ff == cfg.shared_ff && gc.moe_layer_step == cfg.moe_layer_step && gc.moe_sigmoid &&
                  !gc.moe_norm_topk && gc.moe_gate_input, kind + " GGUF expert layout and routing");
            CHECK(gc.nope_interval == 4 && gc.attn_chunk == 8192 && gc.attn_temp_floor == 8192.0f &&
                  gc.attn_temp_scale == 0.1f && gc.qk_l2_norm, kind + " GGUF NoPE / chunk / QK-norm (llama.cpp values)");
            GPT g(gc, 1);
            want = &refGguf;
            check(kind + " gguf", load_gguf_llama(g, dir + "/model.gguf"), g);
            want = &ref;
        }
        // The same GGUF weights under the original (4-token chunk) configuration.
        GPT g(cfg, 1);
        check(kind + " gguf weights", load_gguf_llama(g, dir + "/model.gguf"), g);
    } else if (kind.rfind("gemma4", 0) == 0) {
        // llama.cpp's layout: the metadata alone configures the model.
        Config gc;
        std::string err;
        const bool ok = gemma_config_from_gguf(dir + "/model.gguf", 128, gc, &err);
        CHECK(ok, kind + " config from GGUF: " + err);
        if (ok) {
            CHECK(gc.n_layer == cfg.n_layer && gc.head_dim() == cfg.head_dim() && gc.n_kv_head == cfg.n_kv_head &&
                  gc.d_ff == cfg.d_ff && gc.sliding_window == cfg.sliding_window &&
                  gc.sliding_pattern == cfg.sliding_pattern && gc.rope_base == cfg.rope_base &&
                  gc.rope_local_base == cfg.rope_local_base && gc.attn_scale == 1.0f &&
                  gc.final_softcap == cfg.final_softcap && gc.tie_embeddings, kind + " GGUF dimensions");
            CHECK(gc.global_head_dim == cfg.global_head_dim && gc.global_kv_heads == cfg.global_kv_heads &&
                  gc.global_k_eq_v == cfg.global_k_eq_v && gc.global_rope_dim == cfg.global_rope_dim && gc.v_norm &&
                  gc.layer_scalar && gc.kv_shared_layers == cfg.kv_shared_layers &&
                  gc.shared_double_ff == cfg.shared_double_ff && gc.ple_dim == cfg.ple_dim &&
                  gc.n_expert == cfg.n_expert && gc.n_expert_used == cfg.n_expert_used &&
                  gc.expert_ff == cfg.expert_ff && gc.shared_ff == cfg.shared_ff &&
                  gc.moe_parallel_dense == cfg.moe_parallel_dense,
                  kind + " GGUF per-kind geometry, K = V, KV sharing, per-layer embeddings");
            GPT g(gc, 1);
            check(kind + " gguf", load_gguf_llama(g, dir + "/model.gguf"), g);
        }
    } else {
        GPT g(cfg, 1);
        check(kind + " gguf", load_gguf_llama(g, dir + "/model.gguf"), g);
    }
    // Serve-only int8: the experts' fp32 copies are freed and decode still runs.
    {
        GPT g(cfg, 1);
        withRope(g);
        CHECK(load_llama_safetensors(g, dir + "/model.safetensors"), kind + " reload");
        g.set_int8_inference(true);
        const auto before = g.generate_cached(std::vector<int>(kIds.begin(), kIds.begin() + 6), 4);
        g.drop_fp32_weights();
        CHECK(g.generate_cached(std::vector<int>(kIds.begin(), kIds.begin() + 6), 4) == before,
              kind + " int8 decode unchanged after dropping fp32 weights");
    }
    if (kind.rfind("deepseek", 0) == 0 || kind.rfind("gemma4", 0) == 0) {
        // The KV cache quantized to int8 / int4 (DeepSeek: the compressed latent and
        // rotary key scaled separately; Gemma 4: per-layer K/V widths, shared layers
        // reading their source's cache): every decode path quantizes the same rows,
        // so the paths still agree with each other; int8 keeps the fp32 greedy tokens.
        GPT g(cfg, 1);
        withRope(g);
        CHECK(load_llama_safetensors(g, dir + "/model.safetensors"), kind + " reload");
        const std::vector<int> prompt(kIds.begin(), kIds.begin() + 10), other(kIds.begin() + 3, kIds.begin() + 14);
        const auto fp32 = g.generate_cached(prompt, 5);
        for (int bits : {8, 4}) {
            const std::string tag = kind + (bits == 8 ? " int8" : " int4") + " latent cache";
            g.set_int8_kv_cache(bits == 8);
            g.set_int4_kv_cache(bits == 4);
            g.set_batched_prefill(false);
            const auto seq = g.generate_cached(prompt, 5);
            g.set_batched_prefill(true);
            CHECK(g.generate_cached(prompt, 5) == seq, tag + ": batched prefill == sequential");
            CHECK(g.generate_cached(prompt, 5, GPT::SampleConfig{}, 3) == seq, tag + ": speculative decode");
            const auto otherSeq = g.generate_cached(other, 4);
            BatchDecoder bd(g, 4);
            const int a = bd.add(prompt, 5, GPT::SampleConfig{});
            const int b = bd.add(other, 4, GPT::SampleConfig{});
            std::map<int, std::vector<int>> out{{a, prompt}, {b, other}};
            for (int guard = 0; bd.active() > 0 && guard < 200; ++guard)
                for (const auto& e : bd.step()) if (e.token >= 0) out[e.id].push_back(e.token);
            CHECK(out[a] == seq && out[b] == otherSeq, tag + ": continuous batching == single runs");
            if (bits == 8) CHECK(seq == fp32, tag + ": greedy tokens equal the fp32 cache");
            else CHECK(seq.size() == fp32.size(), tag + ": decodes");
        }
        g.set_int8_kv_cache(false);
        g.set_int4_kv_cache(false);
        auto refuses = [&](Config bad, const std::string& what) {
            GPT gb(bad, 1);
            CHECK(!load_llama_safetensors(gb, dir + "/model.safetensors"), what + " (safetensors)");
            GPT gg(bad, 1);
            CHECK(!load_gguf_llama(gg, dir + "/model.gguf"), what + " (GGUF)");
        };
        if (kind == "gemma4_moe") {
            Config plain = cfg; plain.moe_parallel_dense = false;
            refuses(plain, "gemma4_moe: the parallel dense MLP / expert block must be configured");
            Config dense = gemma4Config(); dense.n_layer = 4; dense.sliding_pattern = 2; dense.kv_shared_layers = 0;
            dense.shared_double_ff = false;
            refuses(dense, "gemma4_moe: a dense model refuses the MoE checkpoint");
            Config topk = cfg; topk.n_expert_used = 1;
            GPT gk(topk, 1);
            CHECK(!load_gguf_llama(gk, dir + "/model.gguf"), "gemma4_moe: GGUF expert_used_count must match");
            return;
        }
        if (kind == "gemma4_ple") {
            Config noPle = cfg; noPle.ple_dim = 0;
            refuses(noPle, "gemma4_ple: per-layer embeddings must be configured");
            Config widePle = cfg; widePle.ple_dim = 16;
            refuses(widePle, "gemma4_ple: per-layer embedding width must match");
            Config extra = gemma4Config(); extra.ple_dim = 8;
            GPT ge(extra, 1);
            CHECK(!load_llama_safetensors(ge, root + "/gemma4/model.safetensors"),
                  "ple_dim without per-layer embeddings in the checkpoint is refused");
            return;
        }
        if (kind == "gemma4") {
            // A configuration that does not match the checkpoint's layout is refused.
            Config noKeqV = cfg; noKeqV.global_k_eq_v = false;
            refuses(noKeqV, "gemma4 global layers without a value projection need global_k_eq_v");
            Config noShare = cfg; noShare.kv_shared_layers = 0; noShare.shared_double_ff = false;
            refuses(noShare, "gemma4 KV-sharing layers must be configured");
            Config noScalar = cfg; noScalar.layer_scalar = false;
            refuses(noScalar, "gemma4 layer scalars must be configured");
            Config gemma3ish = cfg; gemma3ish.global_head_dim = 0; gemma3ish.global_kv_heads = 0;
            refuses(gemma3ish, "gemma4 global head size must match");
            Config llama = configFor("mixtral"); llama.layer_scalar = true;
            refuses(llama, "layer_scalar without per-layer scalars in the checkpoint is refused");
            bool threw = false;
            try { GPT gs(cfg, 1); gs.set_sliding_window(0); } catch (const std::exception&) { threw = true; }
            CHECK(threw, "gemma4: sliding window cannot be switched off (per-kind geometry)");
            return;
        }
        Config noMla = cfg;
        noMla.kv_lora_rank = 0; noMla.q_lora_rank = 0; noMla.qk_nope_dim = 0; noMla.qk_rope_dim = 0; noMla.v_head_dim = 0;
        GPT g2(noMla, 1);
        CHECK(!load_llama_safetensors(g2, dir + "/model.safetensors"), kind + " standard attention refuses MLA checkpoint");
        Config allMoe = cfg; allMoe.moe_layer_start = 0;
        GPT g3(allMoe, 1);
        CHECK(!load_gguf_llama(g3, dir + "/model.gguf"), kind + " leading dense layer must match");
        return;
    }
    if (kind == "llama4") {
        Config everyLayer = cfg; everyLayer.moe_layer_step = 1;
        GPT g(everyLayer, 1);
        CHECK(!load_llama_safetensors(g, dir + "/model.safetensors"), kind + " interleaved MoE layout must match");
        Config outGate = cfg; outGate.moe_gate_input = false;
        GPT g2(outGate, 1);
        CHECK(!load_gguf_llama(g2, dir + "/model.gguf"), kind + " expert input gating must match");
        Config mixtral = configFor("mixtral"); mixtral.moe_gate_input = true;
        GPT g3(mixtral, 1);
        CHECK(!load_llama_safetensors(g3, root + "/mixtral/model.safetensors"), "output-gated experts refuse moe_gate_input");
        bool threw = false;
        try { Config bad = cfg; bad.sliding_window = 8; GPT gb(bad, 1); } catch (const std::invalid_argument&) { threw = true; }
        CHECK(threw, "chunked attention with a sliding window is refused");
        return;
    }

    // A model whose configuration does not match the checkpoint is refused.
    {
        Config dense = cfg; dense.n_expert = 0; dense.n_expert_used = 0; dense.expert_ff = 0;
        dense.shared_ff = 0; dense.shared_expert_gate = false;
        GPT g(dense, 1);
        CHECK(!load_llama_safetensors(g, dir + "/model.safetensors"), kind + " dense model refuses MoE safetensors");
        GPT g2(dense, 1);
        CHECK(!load_gguf_llama(g2, dir + "/model.gguf"), kind + " dense model refuses MoE GGUF");
    }
    {
        Config wrongK = cfg; wrongK.n_expert_used = 1;
        GPT g(wrongK, 1);
        CHECK(!load_gguf_llama(g, dir + "/model.gguf"), kind + " GGUF expert_used_count must match");
    }
    if (kind == "qwen2moe") {
        Config noShared = cfg; noShared.shared_ff = 0; noShared.shared_expert_gate = false;
        GPT g(noShared, 1);
        CHECK(!load_llama_safetensors(g, dir + "/model.safetensors"), "missing shared expert is refused");
    } else {
        Config extraShared = cfg; extraShared.shared_ff = 16;
        GPT g(extraShared, 1);
        CHECK(!load_gguf_llama(g, dir + "/model.gguf"), kind + " shared_ff without a shared expert is refused");
    }
}

// Backward through router gates, experts and the gated shared expert vs finite
// differences. The router is scaled up to spread the expert scores apart.
static void gradCheck(bool renorm) {
    Config c;
    c.vocab = 19; c.n_layer = 2; c.d_model = 12; c.n_head = 2; c.d_ff = 16; c.max_seq = 16;
    c.n_expert = 4; c.n_expert_used = 2; c.expert_ff = 10; c.shared_ff = 8; c.shared_expert_gate = true;
    c.moe_norm_topk = renorm; c.tie_embeddings = true;
    GPT g(c, 5);
    for (auto& [name, p] : g.named_parameters()) {
        const float amp = name.find("router") != std::string::npos ? 3.0f : 0.3f;
        for (size_t i = 0; i < p->data.size(); ++i) p->data[i] += amp * std::sin(0.9f * (float)i + (float)name.size());
    }
    const std::vector<int> ids = {1, 5, 9, 3, 7, 2, 11, 4}, tgt = {5, 9, 3, 7, 2, 11, 4, 6};
    auto lossOf = [&]() { return (double)ag::softmax_cross_entropy(g.forward(ids), tgt)->data[0]; };
    for (auto& p : g.parameters()) p->grad.assign(p->data.size(), 0.0f);
    ag::backward(ag::softmax_cross_entropy(g.forward(ids), tgt));
    double worst = 0.0;
    int checked = 0, routerNonZero = 0;
    for (auto& [name, p] : g.named_parameters()) {
        for (size_t i : {(size_t)0, p->data.size() / 2, p->data.size() - 1}) {
            // The top-k choice is piecewise constant: a step small enough not to
            // cross a near-tie between the k-th and (k+1)-th expert of any token.
            const float keep = p->data[i], h = 2e-3f;
            p->data[i] = keep + h; const double lp = lossOf();
            p->data[i] = keep - h; const double lm = lossOf();
            p->data[i] = keep;
            const double fd = (lp - lm) / (2.0 * h);
            // fp32 loss differences carry ~1e-4 absolute noise in fd at this step.
            const double err = std::fabs(fd - p->grad[i]) / (1e-2 + std::fabs(fd));
            worst = std::max(worst, err);
            ++checked;
            if (name.find("router") != std::string::npos && std::fabs(p->grad[i]) > 1e-6) ++routerNonZero;
            if (err >= 2e-2) std::printf("  %s[%zu] fd=%.6g analytic=%.6g\n", name.c_str(), i, fd, (double)p->grad[i]);
            CHECK(err < 2e-2, std::string(renorm ? "renormalized " : "plain ") + "gradient of " + name);
        }
    }
    CHECK(routerNonZero > 0, "the router receives a gradient through the gates");
    std::printf("MoE (%s gates) gradient check: %d entries, worst error %.2e\n",
                renorm ? "renormalized" : "softmax", checked, worst);
}

// Backward through latent attention (with and without the query bottleneck, both
// attention kernels) and DeepSeek-V3 routing (sigmoid gates, selection bias, groups,
// scale, leading dense layer) vs finite differences.
static void gradCheckDeepseek(bool flash) {
    Config c;
    c.vocab = 19; c.n_layer = 2; c.d_model = 12; c.n_head = 2; c.d_ff = 16; c.max_seq = 16;
    c.kv_lora_rank = 6; c.qk_rope_dim = 4; c.qk_nope_dim = 4; c.v_head_dim = 6; c.q_lora_rank = flash ? 0 : 5;
    c.n_expert = 4; c.n_expert_used = 2; c.expert_ff = 6; c.shared_ff = 6; c.moe_layer_start = 1;
    c.moe_sigmoid = true; c.moe_selection_bias = true; c.moe_n_group = 2; c.moe_topk_group = 1;
    c.moe_route_scale = 2.0f; c.moe_norm_topk = !flash; c.flash_attention = flash; c.tie_embeddings = true;
    GPT g(c, 11);
    RopeScaling rs; rs.type = "yarn"; rs.factor = 4.0f; rs.original_ctx = 4;
    g.set_rope_scaling(0, rs);
    for (auto& [name, p] : g.named_parameters()) {
        const float amp = name.find("router") != std::string::npos ? 3.0f : 0.3f;
        for (size_t i = 0; i < p->data.size(); ++i) p->data[i] += amp * std::sin(0.9f * (float)i + (float)name.size());
    }
    const std::vector<int> ids = {1, 5, 9, 3, 7, 2, 11, 4}, tgt = {5, 9, 3, 7, 2, 11, 4, 6};
    auto lossOf = [&]() { return (double)ag::softmax_cross_entropy(g.forward(ids), tgt)->data[0]; };
    for (auto& p : g.parameters()) p->grad.assign(p->data.size(), 0.0f);
    ag::backward(ag::softmax_cross_entropy(g.forward(ids), tgt));
    double worst = 0.0;
    int checked = 0;
    for (auto& [name, p] : g.named_parameters()) {
        if (!p->requires_grad) continue;                       // the selection bias is not trained
        for (size_t i : {(size_t)0, p->data.size() / 2, p->data.size() - 1}) {
            const float keep = p->data[i], h = 2e-3f;
            p->data[i] = keep + h; const double lp = lossOf();
            p->data[i] = keep - h; const double lm = lossOf();
            p->data[i] = keep;
            const double fd = (lp - lm) / (2.0 * h);
            const double err = std::fabs(fd - p->grad[i]) / (1e-2 + std::fabs(fd));
            if (err >= 2e-2) std::printf("  %s[%zu] fd=%.6g analytic=%.6g\n", name.c_str(), i, fd, (double)p->grad[i]);
            worst = std::max(worst, err);
            ++checked;
            CHECK(err < 2e-2, std::string(flash ? "flash " : "") + "MLA gradient of " + name);
        }
    }
    std::printf("MLA + DeepSeek routing (%s) gradient check: %d entries, worst error %.2e\n",
                flash ? "flash attention" : "attention", checked, worst);
}

// Backward through Llama 4's input-gated sigmoid experts, interleaved layers,
// chunked attention, NoPE temperature and L2 QK-norm vs finite differences.
static void gradCheckLlama4(bool flash) {
    Config c;
    c.vocab = 19; c.n_layer = 4; c.d_model = 12; c.n_head = 2; c.n_kv_head = 1; c.d_ff = 16; c.max_seq = 16;
    c.n_expert = 4; c.n_expert_used = 2; c.expert_ff = 6; c.shared_ff = 6; c.moe_layer_step = 2;
    c.moe_sigmoid = true; c.moe_norm_topk = false; c.moe_gate_input = true;
    c.nope_interval = 2; c.attn_chunk = 3; c.qk_l2_norm = true; c.attn_temp_scale = 0.5f; c.attn_temp_floor = 2.0f;
    c.flash_attention = flash; c.tie_embeddings = true;
    GPT g(c, 13);
    for (auto& [name, p] : g.named_parameters()) {
        const float amp = name.find("router") != std::string::npos ? 3.0f : 0.3f;
        for (size_t i = 0; i < p->data.size(); ++i) p->data[i] += amp * std::sin(0.7f * (float)i + (float)name.size());
    }
    const std::vector<int> ids = {1, 5, 9, 3, 7, 2, 11, 4}, tgt = {5, 9, 3, 7, 2, 11, 4, 6};
    auto lossOf = [&]() { return (double)ag::softmax_cross_entropy(g.forward(ids), tgt)->data[0]; };
    for (auto& p : g.parameters()) p->grad.assign(p->data.size(), 0.0f);
    ag::backward(ag::softmax_cross_entropy(g.forward(ids), tgt));
    double worst = 0.0;
    int checked = 0;
    for (auto& [name, p] : g.named_parameters()) {
        for (size_t i : {(size_t)0, p->data.size() / 2, p->data.size() - 1}) {
            const float keep = p->data[i], h = 2e-3f;
            p->data[i] = keep + h; const double lp = lossOf();
            p->data[i] = keep - h; const double lm = lossOf();
            p->data[i] = keep;
            const double fd = (lp - lm) / (2.0 * h);
            const double err = std::fabs(fd - p->grad[i]) / (1e-2 + std::fabs(fd));
            if (err >= 2e-2) std::printf("  %s[%zu] fd=%.6g analytic=%.6g\n", name.c_str(), i, fd, (double)p->grad[i]);
            worst = std::max(worst, err);
            ++checked;
            CHECK(err < 2e-2, std::string(flash ? "flash " : "") + "Llama 4 gradient of " + name);
        }
    }
    std::printf("Llama 4 (%s) gradient check: %d entries, worst error %.2e\n",
                flash ? "flash attention" : "attention", checked, worst);
}

// Backward through Gemma 4's per-kind head geometry, K = V global layers, value
// norm, proportional partial RoPE, KV sharing (gradients from the sharing layers
// flow into the source layer's K/V weights) and layer scalars vs finite differences.
static void gradCheckGemma4(bool flash, int pleDim = 0, bool moe = false) {
    Config c;
    c.vocab = 19; c.n_layer = 4; c.d_model = 12; c.n_head = 2; c.n_kv_head = 2; c.d_ff = 10; c.max_seq = 16;
    c.head_dim_override = 4; c.gelu_ffn = true; c.embed_scale = true; c.sandwich_norm = true; c.qk_norm = true;
    c.attn_scale = 1.0f; c.final_softcap = 15.0f; c.sliding_window = 3; c.sliding_pattern = 2;
    c.rope_base = 1e6f; c.rope_local_base = 1e4f;
    c.global_head_dim = 8; c.global_kv_heads = 1; c.global_k_eq_v = true; c.global_rope_dim = 4;
    c.v_norm = true; c.layer_scalar = true; c.kv_shared_layers = 2; c.shared_double_ff = true;
    c.flash_attention = flash; c.tie_embeddings = true; c.ple_dim = pleDim;
    if (moe) {                                   // Gemma 4 MoE block beside the dense MLP
        c.n_expert = 4; c.n_expert_used = 2; c.expert_ff = 6; c.shared_ff = 10; c.moe_parallel_dense = true;
        c.kv_shared_layers = 0; c.shared_double_ff = false;
    }
    GPT g(c, 17);
    for (auto& [name, p] : g.named_parameters())
        for (size_t i = 0; i < p->data.size(); ++i) {
            const float amp = name.find("router") != std::string::npos && name.find("scale") == std::string::npos ? 3.0f : 0.3f;
            p->data[i] += amp * std::sin(0.7f * (float)i + (float)name.size());
        }
    const std::vector<int> ids = {1, 5, 9, 3, 7, 2, 11, 4}, tgt = {5, 9, 3, 7, 2, 11, 4, 6};
    auto lossOf = [&]() { return (double)ag::softmax_cross_entropy(g.forward(ids), tgt)->data[0]; };
    for (auto& p : g.parameters()) p->grad.assign(p->data.size(), 0.0f);
    ag::backward(ag::softmax_cross_entropy(g.forward(ids), tgt));
    double worst = 0.0;
    int checked = 0;
    for (auto& [name, p] : g.named_parameters()) {
        if (name.find("layer_scalar") != std::string::npos) continue;   // loaded, not trained
        for (size_t i : {(size_t)0, p->data.size() / 2, p->data.size() - 1}) {
            const float keep = p->data[i], h = 2e-3f;
            p->data[i] = keep + h; const double lp = lossOf();
            p->data[i] = keep - h; const double lm = lossOf();
            p->data[i] = keep;
            const double fd = (lp - lm) / (2.0 * h);
            const double err = std::fabs(fd - p->grad[i]) / (1e-2 + std::fabs(fd));
            if (err >= 2e-2) std::printf("  %s[%zu] fd=%.6g analytic=%.6g\n", name.c_str(), i, fd, (double)p->grad[i]);
            worst = std::max(worst, err);
            ++checked;
            CHECK(err < 2e-2, std::string(flash ? "flash " : "") + (pleDim ? "PLE " : "") + (moe ? "MoE " : "") +
                                  "Gemma 4 gradient of " + name);
        }
    }
    std::printf("Gemma 4%s%s (%s) gradient check: %d entries, worst error %.2e\n", pleDim ? " + PLE" : "", moe ? " + MoE" : "",
                flash ? "flash attention" : "attention", checked, worst);
}

// Training moves the loss down with experts in the graph.
static void trainSmoke() {
    Config c;
    c.vocab = 23; c.n_layer = 1; c.d_model = 16; c.n_head = 2; c.d_ff = 24; c.max_seq = 16;
    c.n_expert = 4; c.n_expert_used = 2;
    GPT g(c, 9);
    const std::vector<int> ids = {1, 2, 3, 4, 5, 6, 7, 8}, tgt = {2, 3, 4, 5, 6, 7, 8, 9};
    double first = 0.0, last = 0.0;
    for (int step = 0; step < 60; ++step) {
        for (auto& p : g.parameters()) p->grad.assign(p->data.size(), 0.0f);
        auto loss = ag::softmax_cross_entropy(g.forward(ids), tgt);
        if (step == 0) first = loss->data[0];
        last = loss->data[0];
        ag::backward(loss);
        for (auto& p : g.parameters())
            for (size_t i = 0; i < p->data.size(); ++i) p->data[i] -= 0.1f * p->grad[i];
    }
    std::printf("MoE training: loss %.3f -> %.3f\n", first, last);
    CHECK(last < 0.5 * first, "SGD on a MoE model reduces the loss");
}

int main(int argc, char** argv) {
    const std::string root = argc > 1 ? argv[1] : "tests/data/moe_tiny";
    for (const char* kind : {"mixtral", "qwen2moe", "qwen3moe", "deepseek_v2", "deepseek_v3", "llama4", "gemma4", "gemma4_ple", "gemma4_moe"})
        checkKind(root, kind);
    gradCheck(true);
    gradCheck(false);
    gradCheckDeepseek(false);
    gradCheckDeepseek(true);
    gradCheckLlama4(false);
    gradCheckLlama4(true);
    gradCheckGemma4(false);
    gradCheckGemma4(true);
    gradCheckGemma4(false, 3);
    gradCheckGemma4(false, 0, true);
    trainSmoke();
    auto checkMtpWeights = [&](GPT& g, const std::string& format) {
        std::map<std::string, vgre::xla::autograd::Var> params;
        for (auto& [name, value] : g.named_parameters()) params[name] = value;
        int checked = 0;
        for (const auto& [name, value] : params) {
            const std::string prefix = "mtp.0.block.";
            if (name.rfind(prefix, 0) != 0) continue;
            const std::string trunk = "layers.2." + name.substr(prefix.size());
            auto it = params.find(trunk);
            CHECK(it != params.end() && it->second->data == value->data,
                  format + " MTP decoder tensor maps to the appended block");
            ++checked;
        }
        CHECK(checked > 0, format + " MTP decoder tensors were loaded");
        CHECK(std::all_of(params["mtp.0.enorm_g"]->data.begin(), params["mtp.0.enorm_g"]->data.end(),
                          [](float x) { return x == 1.25f; }), format + " MTP embedding norm");
        CHECK(std::all_of(params["mtp.0.hnorm_g"]->data.begin(), params["mtp.0.hnorm_g"]->data.end(),
                          [](float x) { return x == 0.75f; }), format + " MTP hidden norm");
        CHECK(std::all_of(params["mtp.0.head_norm_g"]->data.begin(), params["mtp.0.head_norm_g"]->data.end(),
                          [](float x) { return x == 1.5f; }), format + " MTP output norm");
        CHECK(std::all_of(params["mtp.0.eh_proj"]->data.begin(), params["mtp.0.eh_proj"]->data.end(),
                          [](float x) { return x == 0.25f; }), format + " FP8 MTP projection and block scale");
        std::vector<float> logits;
        const auto drafts = g.mtp_draft(std::vector<int>(kIds.begin(), kIds.begin() + 8), 1, &logits);
        CHECK(drafts.size() == 1 && logits.size() == 256 &&
              std::all_of(logits.begin(), logits.end(), [](float x) { return std::isfinite(x); }),
              format + " loaded MTP can produce a draft and logits");
    };
    {   // Check the no-MTP checkpoint is refused when the model requires MTP weights.
        Config c = deepseekConfig("deepseek_v3"); c.mtp_layers = 1;
        GPT g(c, 1);
        RopeScaling rs; rs.type = "yarn"; rs.factor = 4.0f; rs.original_ctx = 32; rs.attn_factor = 1.0f;
        g.set_rope_scaling(0, rs);
        CHECK(!load_llama_safetensors(g, root + "/deepseek_v3/model.safetensors"),
              "safetensors loader refuses a missing native MTP block");
    }
    {
        Config c = deepseekConfig("deepseek_v3"); c.mtp_layers = 1;
        GPT g(c, 1);
        RopeScaling rs; rs.type = "yarn"; rs.factor = 4.0f; rs.original_ctx = 32; rs.attn_factor = 1.0f;
        g.set_rope_scaling(0, rs);
        CHECK(load_llama_safetensors(g, root + "/deepseek_v3_mtp/model.safetensors"),
              "DeepSeek-V3 safetensors loads its MTP block and FP8 tensors");
        checkMtpWeights(g, "DeepSeek safetensors");
    }
    {
        Config c;
        std::string err;
        const std::string path = root + "/deepseek_v3_mtp/model.gguf";
        const bool configured = deepseek_config_from_gguf(path, 128, c, &err);
        CHECK(configured && c.mtp_layers == 1 && c.n_layer == 3,
              "DeepSeek GGUF metadata separates trunk and MTP blocks: " + err);
        if (configured) {
            GPT g(c, 1);
            CHECK(load_gguf_llama(g, path), "DeepSeek-V3 GGUF loads its MTP block");
            checkMtpWeights(g, "DeepSeek GGUF");
        }
    }
    {   // Invalid configurations are refused.
        auto refused = [](Config c) {
            try { GPT g(c, 1); } catch (const std::invalid_argument&) { return true; }
            return false;
        };
        Config c; c.vocab = 16; c.n_layer = 1; c.d_model = 8; c.n_head = 2;
        Config k0 = c; k0.n_expert = 4; k0.n_expert_used = 0;
        Config k5 = c; k5.n_expert = 4; k5.n_expert_used = 5;
        Config gateNoShared = c; gateNoShared.n_expert = 4; gateNoShared.n_expert_used = 1; gateNoShared.shared_expert_gate = true;
        Config sharedDense = c; sharedDense.shared_ff = 8;
        Config subLn = c; subLn.n_expert = 2; subLn.n_expert_used = 1; subLn.sub_norm = true;
        CHECK(refused(k0) && refused(k5), "top-k must be within 1..n_expert");
        CHECK(refused(gateNoShared), "a shared-expert gate needs a shared expert");
        CHECK(refused(sharedDense), "a shared expert needs n_expert");
        CHECK(refused(subLn), "SubLN with experts is refused");
    }
    if (g_fail == 0) std::printf("PASS: Mixtral / Qwen2-MoE / Qwen3-MoE / DeepSeek-V2 / DeepSeek-V3 / Llama 4 / Gemma 4 match Hugging Face\n");
    return g_fail == 0 ? 0 : 1;
}
