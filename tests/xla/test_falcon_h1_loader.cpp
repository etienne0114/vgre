// Falcon-H1: load the tiny fixtures in tests/data/falcon_h1_tiny/<kind> from
// Hugging Face safetensors (µP multipliers read from config.json and folded into
// the weights) and llama.cpp-layout GGUF (multipliers pre-folded), and match the
// transformers reference logits recorded by make_fixture.py. Every layer runs
// attention and a Mamba-2 mixer in parallel ('h'):
//   falcon_h1       — no gated SSM norm (as released), untied head; both formats
//   falcon_h1_norm  — gated norm before the gate, two SSM groups, decoupled head
//                     size, tied embeddings; safetensors
// Every inference path must agree with the forward pass: sequential and batched
// prefill, speculative verification (prompt-lookup and early-exit drafts, which roll
// the recurrent state back), continuous batching and the quantized weight modes.
// Mismatched configurations are refused, the parallel layer and every gated-norm
// placement are checked against finite differences, and a Falcon-H1 model trains.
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
    c.rope_base = 10000.0f; c.n_layer = 3; c.layer_mixers = "hhh"; c.layer_ffns = "fff"; c.d_ff = 48;
    c.ssm_state = 8; c.ssm_conv = 4; c.ssm_conv_bias = true;
    c.embed_mult = 2.0f; c.logits_scaling = 4.0f;                 // 1 / lm_head_multiplier (0.25)
    if (kind == "falcon_h1") {
        c.ssm_heads = 4; c.ssm_head_dim = 16; c.ssm_groups = 1; c.ssm_norm_groups = 1; c.ssm_norm_mode = 1;
    } else {                                                        // falcon_h1_norm
        c.head_dim_override = 16; c.ssm_heads = 4; c.ssm_head_dim = 12; c.ssm_groups = 2; c.ssm_norm_groups = 2;
        c.ssm_norm_mode = 2; c.tie_embeddings = true;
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
    { GPT g(cfg, 1); check(kind + " safetensors (hybrid entry)", load_hybrid_safetensors(g, dir + "/model.safetensors"), g); }
    const bool gguf = kind == "falcon_h1";
    Config gc;
    if (gguf) {
        std::string err;
        const bool ok = hybrid_config_from_gguf(dir + "/model.gguf", 128, gc, &err);
        CHECK(ok, kind + " config from GGUF: " + err);
        if (ok) {
            CHECK(gc.n_layer == cfg.n_layer && gc.layer_mixers == cfg.layer_mixers && gc.layer_ffns == cfg.layer_ffns &&
                  gc.vocab == cfg.vocab && gc.d_model == cfg.d_model && gc.tie_embeddings == cfg.tie_embeddings &&
                  gc.norm_eps == cfg.norm_eps && gc.d_ff == cfg.d_ff, kind + " GGUF layer schedule");
            CHECK(gc.n_head == cfg.n_head && gc.kv_heads() == cfg.kv_heads() && gc.head_dim() == cfg.head_dim() &&
                  gc.rope_base == cfg.rope_base, kind + " GGUF attention");
            CHECK(gc.embed_mult == 0.0f && gc.logits_scaling == 0.0f, kind + " GGUF multipliers are in the weights");
            CHECK(gc.ssm_heads == cfg.ssm_heads && gc.ssm_head_dim == cfg.ssm_head_dim && gc.ssm_state == cfg.ssm_state &&
                  gc.ssm_groups == cfg.ssm_groups && gc.ssm_conv == cfg.ssm_conv && gc.ssm_conv_bias == cfg.ssm_conv_bias &&
                  gc.ssm_norm_groups == cfg.ssm_norm_groups && gc.ssm_norm_mode == cfg.ssm_norm_mode,
                  kind + " GGUF Mamba-2 geometry");
            GPT g(gc, 1);
            check(kind + " gguf", load_gguf_llama(g, dir + "/model.gguf"), g);
            GPT h(gc, 1);
            CHECK(load_gguf_hybrid(h, dir + "/model.gguf"), kind + " gguf through the hybrid entry point");
            GPT m(gc, 1);
            CHECK(load_gguf_falcon_h1(m, dir + "/model.gguf"), kind + " gguf through the Falcon-H1 entry point");
            GPT bad(cfg, 1);                       // safetensors scalars on folded weights
            CHECK(!load_gguf_falcon_h1(bad, dir + "/model.gguf"), kind + ": GGUF refuses unfolded µP scalars");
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
    // Checkpoint round trip (the folded weights).
    {
        GPT g(cfg, 1), h(cfg, 9);
        CHECK(load_llama_safetensors(g, dir + "/model.safetensors"), kind + " reload for checkpoint");
        const std::string ck = "falcon_h1_roundtrip_" + kind + ".safetensors";
        CHECK(save_checkpoint(g, ck) && load_checkpoint(h, ck), kind + " checkpoint save/load");
        const auto a = g.forward(kIds), b = h.forward(kIds);
        CHECK(a->data == b->data, kind + " checkpoint round trip is exact");
        std::remove(ck.c_str());
    }
    // A configuration that does not match the checkpoint is refused.
    auto refuses = [&](Config bad, const std::string& what) {
        GPT gb(bad, 1);
        CHECK(!load_llama_safetensors(gb, dir + "/model.safetensors"), what + " (safetensors)");
    };
    Config mode = cfg; mode.ssm_norm_mode = cfg.ssm_norm_mode == 1 ? 0 : 1;
    refuses(mode, kind + ": the gated-norm placement must match config.json");
    Config emb = cfg; emb.embed_mult = 1.0f;
    refuses(emb, kind + ": embed_mult must equal embedding_multiplier");
    Config lg = cfg; lg.logits_scaling = 0.0f;
    refuses(lg, kind + ": logits_scaling must be 1 / lm_head_multiplier");
    Config sched = cfg; sched.layer_mixers = "hah";
    refuses(sched, kind + ": every layer must be parallel");
    Config bias = cfg; bias.ssm_conv_bias = false;
    refuses(bias, kind + ": the convolution bias must be configured");
    if (gguf) {
        Config gm = gc; gm.ssm_norm_mode = 0;
        GPT gg(gm, 1);
        CHECK(!load_gguf_llama(gg, dir + "/model.gguf"), kind + ": GGUF without ssm_norm refuses a gated norm");
    }
}

static void invalidConfigs() {
    auto throws = [](Config c) { try { GPT g(c, 1); } catch (const std::invalid_argument&) { return true; } return false; };
    Config base = configFor("falcon_h1");
    Config m = base; m.ssm_norm_mode = 3;
    CHECK(throws(m), "ssm_norm_mode 3 is refused");
    Config g = base; g.layer_mixers = "hgh";
    CHECK(throws(g), "Mamba-2 parallel layers and Gated DeltaNet layers do not mix");
    Config a = base; a.layer_mixers = "aaa"; a.ssm_norm_mode = 1;
    CHECK(throws(a), "ssm_norm_mode without Mamba-2 layers is refused");
    Config mix = base; mix.layer_mixers = "hma";
    CHECK(!throws(mix), "parallel, Mamba-2 and attention layers mix");
}

// Backward through a whole Falcon-H1-style GPT (parallel attention + Mamba-2
// layers, a plain Mamba-2 layer and an attention layer) with every gated-norm
// placement and the embedding / logit scalars set.
static void gradCheckModel() {
    for (int mode = 0; mode < 3; ++mode) {
        Config c = configFor("falcon_h1");
        c.vocab = 23; c.d_model = 16; c.n_head = 2; c.n_kv_head = 1; c.d_ff = 12; c.n_layer = 3;
        c.layer_mixers = "hma"; c.layer_ffns = "ff-"; c.ssm_heads = 2; c.ssm_head_dim = 8; c.ssm_state = 4;
        c.ssm_groups = 2; c.ssm_norm_groups = 2; c.ssm_norm_mode = mode; c.max_seq = 16;
        GPT g(c, 5 + mode);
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
        std::printf("Falcon-H1 GPT gradient (ssm_norm_mode %d): %d entries, worst rel err %.2e\n", mode, checked, worst);
        CHECK(worst < 5e-2, "Falcon-H1 GPT gradients match finite differences (ssm_norm_mode " + std::to_string(mode) + ")");
    }
}

static void trainSmoke() {
    Config c = configFor("falcon_h1");
    c.vocab = 16; c.d_model = 16; c.n_head = 2; c.n_kv_head = 2; c.d_ff = 16;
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
    std::printf("Falcon-H1 training loss %.3f -> %.3f\n", first, last);
    CHECK(last < 0.5f * first, "a Falcon-H1 (parallel attention + Mamba-2) model trains");
}

int main(int argc, char** argv) {
    const std::string root = argc > 1 ? argv[1] : "tests/data/falcon_h1_tiny";
    for (const char* kind : {"falcon_h1", "falcon_h1_norm"}) checkKind(root, kind);
    invalidConfigs();
    gradCheckModel();
    trainSmoke();
    if (g_fail) { std::printf("%d check(s) FAILED\n", g_fail); return 1; }
    std::printf("falcon-h1 loader: all checks passed\n");
    return 0;
}
