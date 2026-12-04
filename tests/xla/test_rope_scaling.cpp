// RoPE context extension and layout: load the tiny fixtures in
// tests/data/rope_tiny/<kind> from Hugging Face safetensors (the RoPE scaling set
// through GPT::set_rope_scaling, as config.json describes it) and from
// llama.cpp-layout GGUF (the loader reads it from the file), and match the
// transformers reference logits recorded by make_fixture.py:
//   llama3        — Llama-3.1 `llama3` scaling (GGUF: rope_freqs factor tensor)
//   qwen2_yarn    — YaRN on Qwen2 (GGUF arch qwen2 keeps rotate-half q/k)
//   phi3_longrope — LongRoPE with partial rotary embeddings (Phi-4-mini style)
//   qwen3         — Qwen3: plain-gain per-head QK-norm, decoupled 24-wide head,
//                   tied embeddings, no scaling (GGUF arch qwen3, rotate-half q/k)
// Every inference path must agree with the forward pass, and the backward pass of
// the scaled / partial rotation is checked against finite differences.
#undef NDEBUG
#include "vgre/xla/model.h"

#include <cmath>
#include <cstdio>
#include <fstream>
#include <map>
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

struct Case {
    std::string kind;
    Config cfg;
    int rope_dim;
    RopeScaling rs;
};

static void checkCase(const std::string& root, const Case& cs) {
    const std::string dir = root + "/" + cs.kind;
    const int V = cs.cfg.vocab, T = (int)kIds.size();
    std::vector<float> ref((size_t)T * V);
    {
        std::ifstream f(dir + "/ref_logits.f32", std::ios::binary);
        CHECK((bool)f, cs.kind + " reference logits present");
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
        for (int k = 0; k < 5; ++k) {
            const auto l = g.forward(expect);
            expect.push_back(argmaxRow(&l->data[(expect.size() - 1) * (size_t)V], V));
        }
        g.set_batched_prefill(false);
        CHECK(g.generate_cached(prompt, 5) == expect, what + " sequential-prefill decode == forward greedy");
        g.set_batched_prefill(true);
        CHECK(g.generate_cached(prompt, 5) == expect, what + " batched-prefill decode == forward greedy");
        BatchDecoder bd(g, 3);
        const int id = bd.add(prompt, 5, GPT::SampleConfig{});
        std::vector<int> got = prompt;
        for (int guard = 0; bd.active() > 0 && guard < 100; ++guard)
            for (const auto& e : bd.step()) if (e.id == id && e.token >= 0) got.push_back(e.token);
        CHECK(got == expect, what + " continuous batching == forward greedy");
    };
    {
        GPT g(cs.cfg, 1);
        g.set_rope_scaling(cs.rope_dim, cs.rs);
        check(cs.kind + " safetensors", load_llama_safetensors(g, dir + "/model.safetensors"), g);
    }
    {   // The GGUF carries its own RoPE description; start from a model without it.
        GPT g(cs.cfg, 1);
        const bool ok = load_gguf_llama(g, dir + "/model.gguf");
        CHECK(g.config().rotary_dim() == (cs.rope_dim > 0 ? cs.rope_dim : g.config().head_dim()),
              cs.kind + " gguf rotary dimension from metadata");
        CHECK(g.config().rope_freq_factors.empty() == cs.rs.type.empty(),
              cs.kind + " gguf frequency factors from the file");
        check(cs.kind + " gguf", ok, g);
    }
}

// Backward of the scaled, partial rotation (and YaRN-style factors) vs finite differences.
static void gradCheck() {
    Config c;
    c.vocab = 19; c.n_layer = 1; c.d_model = 16; c.n_head = 2; c.d_ff = 24; c.max_seq = 16;
    c.tie_embeddings = true;
    GPT g(c, 3);
    RopeScaling rs;
    rs.type = "yarn"; rs.factor = 4.0f; rs.original_ctx = 4; rs.attn_factor = 1.3f;
    g.set_rope_scaling(4, rs);                       // 4 of 8 head dims rotated
    for (auto& [name, p] : g.named_parameters())
        for (size_t i = 0; i < p->data.size(); ++i) p->data[i] += 0.3f * std::sin(0.9f * (float)i + (float)name.size());
    const std::vector<int> ids = {1, 5, 9, 3, 7, 2, 11, 4}, tgt = {5, 9, 3, 7, 2, 11, 4, 6};
    auto lossOf = [&]() { return (double)ag::softmax_cross_entropy(g.forward(ids), tgt)->data[0]; };
    for (auto& p : g.parameters()) p->grad.assign(p->data.size(), 0.0f);
    ag::backward(ag::softmax_cross_entropy(g.forward(ids), tgt));
    double worst = 0.0;
    for (auto& [name, p] : g.named_parameters()) {
        if (name.find("Wq") == std::string::npos && name.find("Wk") == std::string::npos) continue;
        for (size_t i = 0; i < p->data.size(); i += 7) {
            const float keep = p->data[i], h = 1e-2f;
            p->data[i] = keep + h; const double lp = lossOf();
            p->data[i] = keep - h; const double lm = lossOf();
            p->data[i] = keep;
            const double fd = (lp - lm) / (2.0 * h);
            const double err = std::fabs(fd - p->grad[i]) / (2e-3 + std::fabs(fd));
            worst = std::max(worst, err);
            CHECK(err < 2e-2, "gradient of " + name);
        }
    }
    std::printf("partial/scaled RoPE gradient check: worst error %.2e\n", worst);
}

int main(int argc, char** argv) {
    const std::string root = argc > 1 ? argv[1] : "tests/data/rope_tiny";
    Config base;
    base.vocab = 256; base.n_layer = 2; base.d_model = 64; base.n_head = 4; base.n_kv_head = 2; base.d_ff = 128;
    base.norm_eps = 1e-5f; base.tie_embeddings = false;
    std::vector<Case> cases;
    {
        Case c{"llama3", base, 0, {}};
        c.cfg.max_seq = 128; c.cfg.rope_base = 500000.0f;
        c.rs.type = "llama3"; c.rs.factor = 8.0f; c.rs.low_freq_factor = 1.0f; c.rs.high_freq_factor = 4.0f;
        c.rs.original_ctx = 64;
        cases.push_back(c);
    }
    {
        Case c{"qwen2_yarn", base, 0, {}};
        c.cfg.max_seq = 32; c.cfg.attn_bias = true;
        c.rs.type = "yarn"; c.rs.factor = 4.0f; c.rs.original_ctx = 8;
        cases.push_back(c);
    }
    {
        Case c{"phi3_longrope", base, 8, {}};
        c.cfg.max_seq = 64;
        c.rs.type = "longrope"; c.rs.factor = 8.0f; c.rs.original_ctx = 8;
        c.rs.long_factors = {1.0f, 2.5f, 4.0f, 5.5f};
        c.rs.short_factors = {1.0f, 1.1f, 1.2f, 1.3f};
        cases.push_back(c);
    }
    {
        Case c{"qwen3", base, 0, {}};
        c.cfg.max_seq = 128; c.cfg.rope_base = 1000000.0f; c.cfg.norm_eps = 1e-5f;
        c.cfg.head_dim_override = 24; c.cfg.qk_norm = true; c.cfg.tie_embeddings = true;
        cases.push_back(c);
    }
    for (const auto& c : cases) checkCase(root, c);

    {   // llama3 factors computed in-tree equal llama.cpp's rope_freqs tensor's role.
        Config c = cases[0].cfg;
        apply_rope_scaling(c, cases[0].rs);
        CHECK(c.rope_freq_factors.size() == 8 && c.rope_freq_factors[0] == 1.0f && c.rope_freq_factors[7] == 8.0f,
              "llama3 factors: unscaled high frequencies, factor on low frequencies");
    }
    {   // Invalid descriptions are refused.
        GPT g(base, 1);
        RopeScaling bad; bad.type = "dynamic";
        bool threw = false;
        try { g.set_rope_scaling(0, bad); } catch (const std::invalid_argument&) { threw = true; }
        CHECK(threw, "unknown RoPE scaling type is refused");
        threw = false;
        try { g.set_rope_scaling(6, RopeScaling{}); } catch (const std::invalid_argument&) { threw = true; }
        CHECK(!threw, "rope_dim 6 of 16 is accepted");
        threw = false;
        try { g.set_rope_scaling(7, RopeScaling{}); } catch (const std::invalid_argument&) { threw = true; }
        CHECK(threw, "odd rope_dim is refused");
    }
    gradCheck();
    if (g_fail == 0) std::printf("PASS: llama3 / YaRN / LongRoPE+partial rotary / Qwen3 match Hugging Face\n");
    return g_fail == 0 ? 0 : 1;
}
