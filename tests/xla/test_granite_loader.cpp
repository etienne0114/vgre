// Granite family: load the tiny fixtures in tests/data/granite_tiny/<kind> from
// Hugging Face safetensors and llama.cpp-layout GGUF, and match the transformers
// reference logits recorded by make_fixture.py. Every model uses the µP scalars
// (embedding / residual / attention multipliers and logits scaling):
//   granite              — Granite 3.x dense (GGUF arch granite)
//   granite_moe          — Granite 3.x MoE with a shared MLP (fused expert tensors;
//                          GGUF arch granitemoe)
//   granite_hybrid       — Granite-4: Mamba-2 and NoPE attention layers, MoE with a
//                          shared MLP (GGUF arch granitehybrid)
//   granite_hybrid_dense — Granite-4 without experts, RoPE attention (granitehybrid)
//   bamba                — Bamba: Mamba-2 and RoPE attention, dense MLP, no µP
//                          (safetensors)
// Every inference path must agree with the forward pass: sequential and batched
// prefill, speculative verification (prompt-lookup and early-exit drafts, which roll
// the recurrent state back), continuous batching and the quantized weight modes.
// Mismatched configurations are refused, the µP scalars are checked against finite
// differences through a whole hybrid model, and a Granite-4-style model trains.
#undef NDEBUG
#include "vgre/xla/model.h"
#include "vgre/xla/optim.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <map>
#include <random>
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

static Config configFor(const std::string& kind) {
    Config c;
    c.vocab = 256; c.d_model = 32; c.max_seq = 128; c.n_head = 4; c.n_kv_head = 2; c.norm_eps = 1e-6f;
    c.rope_base = 10000.0f;
    if (kind != "bamba") { c.embed_mult = 3.0f; c.residual_mult = 0.5f; c.attn_scale = 0.2f; c.logits_scaling = 4.0f; }
    auto mamba = [&c]() {
        c.ssm_heads = 4; c.ssm_head_dim = 16; c.ssm_state = 8; c.ssm_groups = 1; c.ssm_conv = 4; c.ssm_conv_bias = true;
        c.ssm_norm_groups = 1;
    };
    auto moe = [&c]() { c.n_expert = 4; c.n_expert_used = 2; c.expert_ff = 16; c.shared_ff = 24; c.moe_norm_topk = true; };
    if (kind == "granite") {
        c.n_layer = 2; c.d_ff = 48;
    } else if (kind == "granite_moe") {
        c.n_layer = 2; moe();
    } else if (kind == "granite_hybrid") {
        c.n_layer = 4; c.layer_mixers = "mamm"; c.layer_ffns = "eeee"; c.nope_interval = 1; mamba(); moe();
    } else if (kind == "granite_hybrid_dense") {
        c.n_layer = 3; c.layer_mixers = "amm"; c.layer_ffns = "fff"; c.d_ff = 40; mamba();
    } else {                                            // bamba
        c.n_layer = 3; c.layer_mixers = "mam"; c.layer_ffns = "fff"; c.d_ff = 48; mamba();
    }
    return c;
}

static std::vector<int> batchRun(GPT& g, const std::vector<int>& a, int na, const std::vector<int>& b, int nb,
                                 std::vector<int>& outB) {
    BatchDecoder bd(g, 4);
    const int ia = bd.add(a, na, GPT::SampleConfig{});
    const int ib = bd.add(b, nb, GPT::SampleConfig{});
    std::map<int, std::vector<int>> out{{ia, a}, {ib, b}};
    for (int guard = 0; bd.active() > 0 && guard < 200; ++guard)
        for (const auto& e : bd.step()) if (e.token >= 0) out[e.id].push_back(e.token);
    outB = out[ib];
    return out[ia];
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
    auto check = [&](const std::string& what, bool loaded, GPT& g) {
        CHECK(loaded, what + " loads");
        if (!loaded) return;
        const auto logits = g.forward(kIds);
        double worst = 0.0;
        int argmaxOk = 0;
        for (int t = 0; t < T; ++t) {
            for (int v = 0; v < V; ++v)
                worst = std::max(worst, (double)std::fabs(logits->data[(size_t)t * V + v] - ref[(size_t)t * V + v]));
            argmaxOk += argmaxRow(&logits->data[(size_t)t * V], V) == argmaxRow(&ref[(size_t)t * V], V);
        }
        std::printf("%-26s max |logit - HF| = %.2e, argmax agrees %d/%d\n", what.c_str(), worst, argmaxOk, T);
        CHECK(worst < 2e-4, what + " logits match Hugging Face");
        CHECK(argmaxOk == T, what + " greedy tokens match Hugging Face");

        std::vector<int> prompt(kIds.begin(), kIds.begin() + 10);
        std::vector<int> expect = prompt;
        for (int k = 0; k < 6; ++k) {
            const auto l = g.forward(expect);
            expect.push_back(argmaxRow(&l->data[(expect.size() - 1) * (size_t)V], V));
        }
        g.set_batched_prefill(false);
        CHECK(g.generate_cached(prompt, 6) == expect, what + " sequential-prefill decode == forward greedy");
        g.set_batched_prefill(true);
        CHECK(g.generate_cached(prompt, 6) == expect, what + " batched-prefill decode == forward greedy");
        CHECK(g.generate_cached(prompt, 6, GPT::SampleConfig{}, 3) == expect, what + " speculative decode");
        // A repetitive prompt makes the prompt-lookup drafter propose (and partly
        // reject) runs, so the recurrent state is rolled back to verified rows.
        std::vector<int> rep = {5, 6, 7, 8, 5, 6, 7, 8, 5, 6, 7};
        std::vector<int> repExpect = rep;
        for (int k = 0; k < 8; ++k) {
            const auto l = g.forward(repExpect);
            repExpect.push_back(argmaxRow(&l->data[(repExpect.size() - 1) * (size_t)V], V));
        }
        CHECK(g.generate_cached(rep, 8, GPT::SampleConfig{}, 4) == repExpect, what + " speculative decode (lookup drafts)");
        GPT::SampleConfig ee;
        ee.early_exit_draft = 1;
        CHECK(g.generate_cached(prompt, 6, ee, 3) == expect, what + " early-exit self-speculative decode");

        std::vector<int> other(kIds.begin() + 3, kIds.begin() + 14), gotOther;
        const auto otherExpect = g.generate_cached(other, 4);
        CHECK(batchRun(g, prompt, 6, other, 4, gotOther) == expect && gotOther == otherExpect,
              what + " continuous batching == single runs");

        g.set_bf16_inference(true);
        CHECK(g.generate_cached(prompt, 6) == expect, what + " bf16 decode");
        g.set_bf16_inference(false);
        for (int mode = 0; mode < 2; ++mode) {
            const std::string tag = what + (mode == 0 ? " int8" : " ternary");
            if (mode == 0) g.set_int8_inference(true); else g.set_ternary_inference(true);
            g.set_batched_prefill(false);
            const auto seq = g.generate_cached(prompt, 6);
            g.set_batched_prefill(true);
            CHECK(seq.size() == expect.size(), tag + " decode runs");
            CHECK(g.generate_cached(prompt, 6) == seq, tag + ": batched prefill == sequential");
            std::vector<int> ob;
            const auto obExpect = g.generate_cached(other, 4);
            CHECK(batchRun(g, prompt, 6, other, 4, ob) == seq && ob == obExpect, tag + ": continuous batching");
            if (mode == 0) g.set_int8_inference(false); else g.set_ternary_inference(false);
        }
    };
    { GPT g(cfg, 1); check(kind + " safetensors", load_llama_safetensors(g, dir + "/model.safetensors"), g); }
    const bool gguf = kind != "bamba";
    if (gguf) {
        Config gc;
        std::string err;
        const bool ok = hybrid_config_from_gguf(dir + "/model.gguf", 128, gc, &err);
        CHECK(ok, kind + " config from GGUF: " + err);
        if (ok) {
            CHECK(gc.n_layer == cfg.n_layer && gc.layer_mixers == cfg.layer_mixers && gc.layer_ffns == cfg.layer_ffns &&
                  gc.vocab == cfg.vocab && gc.d_model == cfg.d_model && gc.tie_embeddings == cfg.tie_embeddings &&
                  gc.norm_eps == cfg.norm_eps, kind + " GGUF layer schedule");
            CHECK(gc.n_head == cfg.n_head && gc.kv_heads() == cfg.kv_heads() && gc.head_dim() == cfg.head_dim() &&
                  gc.nope_interval == cfg.nope_interval && gc.rope_base == cfg.rope_base, kind + " GGUF attention");
            CHECK(gc.embed_mult == cfg.embed_mult && gc.residual_mult == cfg.residual_mult &&
                  std::fabs(gc.attn_scale - cfg.attn_scale) < 1e-7f && gc.logits_scaling == cfg.logits_scaling,
                  kind + " GGUF µP scalars");
            CHECK(gc.ssm_heads == cfg.ssm_heads && gc.ssm_head_dim == cfg.ssm_head_dim && gc.ssm_state == cfg.ssm_state &&
                  gc.ssm_groups == cfg.ssm_groups && gc.ssm_conv == cfg.ssm_conv && gc.ssm_conv_bias == cfg.ssm_conv_bias &&
                  gc.ssm_norm_groups == cfg.ssm_norm_groups, kind + " GGUF Mamba-2 geometry");
            CHECK(gc.n_expert == cfg.n_expert && gc.n_expert_used == cfg.n_expert_used && gc.moe_ff() == cfg.moe_ff() &&
                  gc.shared_ff == cfg.shared_ff && gc.moe_norm_topk == cfg.moe_norm_topk && gc.ff() == cfg.ff(),
                  kind + " GGUF FFNs");
            GPT g(gc, 1);
            check(kind + " gguf", load_gguf_llama(g, dir + "/model.gguf"), g);
            GPT h(gc, 1);
            CHECK(load_gguf_hybrid(h, dir + "/model.gguf"), kind + " gguf through the hybrid entry point");
            GPT m(gc, 1);
            CHECK(load_gguf_granite(m, dir + "/model.gguf"), kind + " gguf through the Granite entry point");
        }
    }
    // Serve-only int8: the fp32 projections are freed and decode is unchanged.
    {
        GPT g(cfg, 1);
        CHECK(load_llama_safetensors(g, dir + "/model.safetensors"), kind + " reload");
        g.set_int8_inference(true);
        const std::vector<int> p(kIds.begin(), kIds.begin() + 6);
        const auto before = g.generate_cached(p, 4);
        g.drop_fp32_weights();
        CHECK(g.generate_cached(p, 4) == before, kind + " int8 decode unchanged after dropping fp32 weights");
    }
    // Checkpoint round trip.
    {
        GPT g(cfg, 1), h(cfg, 9);
        CHECK(load_llama_safetensors(g, dir + "/model.safetensors"), kind + " reload for checkpoint");
        const std::string ck = "granite_roundtrip_" + kind + ".safetensors";
        CHECK(save_checkpoint(g, ck) && load_checkpoint(h, ck), kind + " checkpoint save/load");
        const auto a = g.forward(kIds), b = h.forward(kIds);
        CHECK(a->data == b->data, kind + " checkpoint round trip is exact");
        std::remove(ck.c_str());
    }
    // A configuration that does not match the checkpoint is refused.
    auto refuses = [&](Config bad, const std::string& what) {
        GPT gb(bad, 1);
        CHECK(!load_llama_safetensors(gb, dir + "/model.safetensors"), what + " (safetensors)");
        if (!gguf) return;
        GPT gg(bad, 1);
        CHECK(!load_gguf_llama(gg, dir + "/model.gguf"), what + " (GGUF)");
    };
    if (!cfg.layer_mixers.empty()) {
        Config swapped = cfg;
        const size_t a = cfg.layer_mixers.find('a'), m = cfg.layer_mixers.find('m');
        std::swap(swapped.layer_mixers[a], swapped.layer_mixers[m]);
        refuses(swapped, kind + ": a Mamba-2 layer configured as attention");
        Config bias = cfg; bias.ssm_conv_bias = false;
        refuses(bias, kind + ": the convolution bias must be configured");
        Config heads = cfg; heads.ssm_heads = 2; heads.ssm_head_dim = 32;
        refuses(heads, kind + ": the Mamba-2 head count changes the projection widths");
    }
    if (cfg.moe()) {
        Config sh = cfg; sh.shared_ff = 0;
        refuses(sh, kind + ": the shared MLP must be configured");
        Config k1 = cfg; k1.n_expert_used = 1;
        GPT gk(k1, 1);
        CHECK(!load_gguf_llama(gk, dir + "/model.gguf"), kind + ": GGUF expert_used_count must match");
    }
}

static void invalidConfigs() {
    auto throws = [](Config c) { try { GPT g(c, 1); } catch (const std::invalid_argument&) { return true; } return false; };
    Config base = configFor("granite");
    Config e = base; e.embed_mult = -1.0f;
    CHECK(throws(e), "a negative embedding multiplier is refused");
    Config r = base; r.residual_mult = std::nanf("");
    CHECK(throws(r), "a NaN residual multiplier is refused");
    Config s = base; s.logits_scaling = -2.0f;
    CHECK(throws(s), "a negative logits scaling is refused");
}

// Backward through a whole Granite-4-style GPT (Mamba-2 and attention layers, dense
// FFNs so routing does not break the finite differences) with every µP scalar set.
static void gradCheckModel() {
    Config c = configFor("granite_hybrid_dense");
    c.vocab = 23; c.d_model = 16; c.n_head = 2; c.n_kv_head = 1; c.d_ff = 12; c.n_layer = 2;
    c.layer_mixers = "ma"; c.layer_ffns = "ff"; c.ssm_heads = 2; c.ssm_head_dim = 8; c.ssm_state = 4; c.max_seq = 16;
    GPT g(c, 5);
    const std::vector<int> ids = {1, 4, 9, 2, 7, 3, 11, 5}, tgt = {4, 9, 2, 7, 3, 11, 5, 8};
    auto lossOf = [&]() { return ag::softmax_cross_entropy(g.forward(ids), tgt); };
    for (auto& p : g.parameters()) std::fill(p->grad.begin(), p->grad.end(), 0.0f);
    ag::backward(lossOf());
    double worst = 0.0;
    int checked = 0;
    for (auto& [name, p] : g.named_parameters()) {
        double gmax = 0.0;
        for (float gv : p->grad) gmax = std::max(gmax, (double)std::fabs(gv));
        for (size_t i = 0; i < p->data.size(); i += std::max<size_t>(1, p->data.size() / 3)) {
            const float keep = p->data[i], h = 2e-3f;
            p->data[i] = keep + h; const double up = lossOf()->data[0];
            p->data[i] = keep - h; const double dn = lossOf()->data[0];
            p->data[i] = keep;
            const double fd = (up - dn) / (2.0 * h);
            const double err = std::fabs(fd - p->grad[i]) / std::max({1e-2, std::fabs(fd), 0.02 * gmax});
            if (err > worst) worst = err;
            ++checked;
        }
    }
    std::printf("Granite-4 GPT gradient: %d entries, worst rel err %.2e\n", checked, worst);
    CHECK(worst < 5e-2, "Granite-4 GPT gradients (µP scalars) match finite differences");
}

static void trainSmoke() {
    Config c = configFor("granite_hybrid");
    c.vocab = 16; c.d_model = 16; c.n_head = 2; c.n_kv_head = 2; c.expert_ff = 8; c.shared_ff = 8;
    c.ssm_heads = 2; c.ssm_head_dim = 8; c.ssm_state = 4; c.max_seq = 32;
    GPT g(c, 2);
    vgre::xla::optim::AdamW opt(g.parameters(), 1e-2f);
    std::vector<int> ids, tgt;
    for (int i = 0; i < 24; ++i) { ids.push_back(i % 6); tgt.push_back((i + 1) % 6); }
    float first = 0.0f, last = 0.0f;
    for (int step = 0; step < 60; ++step) {
        opt.zero_grad();
        ag::Var L = ag::softmax_cross_entropy(g.forward(ids), tgt);
        ag::backward(L);
        opt.step();
        if (step == 0) first = L->data[0];
        last = L->data[0];
    }
    std::printf("Granite-4 training loss %.3f -> %.3f\n", first, last);
    CHECK(last < 0.5f * first, "a Granite-4 (Mamba-2 / NoPE attention / MoE, µP) model trains");
}

int main(int argc, char** argv) {
    const std::string root = argc > 1 ? argv[1] : "tests/data/granite_tiny";
    for (const char* kind : {"granite", "granite_moe", "granite_hybrid", "granite_hybrid_dense", "bamba"})
        checkKind(root, kind);
    invalidConfigs();
    gradCheckModel();
    trainSmoke();
    if (g_fail) { std::printf("%d check(s) FAILED\n", g_fail); return 1; }
    std::printf("granite loader: all checks passed\n");
    return 0;
}
