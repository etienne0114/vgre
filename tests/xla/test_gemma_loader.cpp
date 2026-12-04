// Gemma 1/2/3: load the tiny fixtures in tests/data/gemma_tiny/<gen> from both
// Hugging Face safetensors and llama.cpp-layout GGUF (Config built from the GGUF
// metadata by gemma_config_from_gguf), and match the Hugging Face transformers
// reference logits recorded by make_fixture.py at every position. The fixtures
// exercise a head size decoupled from d_model/n_head, GeGLU, the embedding scale,
// (1+g) RMSNorm gains, sandwich norms, attention and final soft caps, per-layer
// sliding windows, local/global RoPE bases with linear scaling, and QK-norm.
// Every inference path must agree with the forward pass: sequential and batched
// prefill, continuous batching, and the backward pass of the new options is
// checked against finite differences.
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

static const std::vector<int> kIds = {2, 45, 99, 17, 200, 3, 128, 64, 7, 250, 11, 90, 33, 160, 5, 42};

static int argmaxRow(const float* row, int V) {
    int a = 0;
    for (int v = 1; v < V; ++v) if (row[v] > row[a]) a = v;
    return a;
}

static void checkVariant(const std::string& dir, const std::string& gen) {
    Config c;
    std::string err;
    const bool cfgOk = gemma_config_from_gguf(dir + "/model.gguf", 128, c, &err);
    CHECK(cfgOk, gen + " config from GGUF: " + err);
    if (!cfgOk) return;
    // The metadata mapping itself.
    CHECK(c.gelu_ffn && c.embed_scale && c.tie_embeddings, gen + " GeGLU/embed scale/tied");
    if (gen == "gemma") {
        CHECK(c.head_dim() == 32 && c.q_dim() == 128 && c.kv_heads() == 1, "gemma head size 32, MQA");
        CHECK(!c.sandwich_norm && !c.qk_norm && c.sliding_window == 0, "gemma has no Gemma-2/3 options");
    } else if (gen == "gemma2") {
        CHECK(c.head_dim() == 24 && c.sandwich_norm && !c.qk_norm, "gemma2 head size and sandwich norm");
        CHECK(c.attn_softcap == 0.25f && c.final_softcap == 1.5f, "gemma2 soft caps");
        CHECK(c.sliding_window == 5 && c.window_of(0) == 5 && c.window_of(1) == 0, "gemma2 alternating windows");
    } else {
        CHECK(c.head_dim() == 16 && c.sandwich_norm && c.qk_norm, "gemma3 QK-norm");
        CHECK(c.window_of(4) == 4 && c.window_of(5) == 0, "gemma3 5:1 local/global pattern");
        CHECK(c.rope_base == 1e6f && c.rope_local_base == 1e4f && c.rope_linear_factor == 8.0f,
              "gemma3 RoPE bases and linear scaling");
    }

    const int V = c.vocab, T = (int)kIds.size();
    std::vector<float> ref((size_t)T * V);
    {
        std::ifstream f(dir + "/ref_logits.f32", std::ios::binary);
        CHECK((bool)f, gen + " reference logits present");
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
        std::printf("%-22s max |logit - HF| = %.2e, argmax agrees %d/%d\n", what.c_str(), worst, argmaxOk, T);
        CHECK(worst < 2e-4, what + " logits match Hugging Face");
        CHECK(argmaxOk == T, what + " greedy tokens match Hugging Face");

        // Cached decode (sequential and batched prefill) == forward-pass greedy.
        std::vector<int> prompt(kIds.begin(), kIds.begin() + 9);
        std::vector<int> expect = prompt;
        for (int k = 0; k < 5; ++k) {
            const auto l = g.forward(expect);
            expect.push_back(argmaxRow(&l->data[(expect.size() - 1) * (size_t)V], V));
        }
        g.set_batched_prefill(false);
        CHECK(g.generate_cached(prompt, 5) == expect, what + " sequential-prefill decode == forward greedy");
        g.set_batched_prefill(true);
        CHECK(g.generate_cached(prompt, 5) == expect, what + " batched-prefill decode == forward greedy");
        // Speculative verification runs the batched chunk path over drafts.
        CHECK(g.generate_cached(prompt, 5, GPT::SampleConfig{}, 3) == expect, what + " speculative decode");

        // Continuous batching: two interleaved requests, each equal to its own run.
        BatchDecoder bd(g, 4);
        std::vector<int> other(kIds.begin() + 3, kIds.begin() + 14);
        const auto otherExpect = g.generate_cached(other, 4);
        const int a = bd.add(prompt, 5, GPT::SampleConfig{});
        const int b = bd.add(other, 4, GPT::SampleConfig{});
        std::map<int, std::vector<int>> out{{a, prompt}, {b, other}};
        for (int guard = 0; bd.active() > 0 && guard < 200; ++guard)
            for (const auto& e : bd.step()) if (e.token >= 0) out[e.id].push_back(e.token);
        CHECK(out[a] == expect && out[b] == otherExpect, what + " continuous batching == single runs");

        // Quantized weights keep every Gemma option (shapes differ from d_model).
        g.set_int8_inference(true);
        const auto q8 = g.generate_cached(prompt, 5);
        CHECK(q8.size() == expect.size(), what + " int8 decode runs");
        g.set_int8_inference(false);
        g.set_bf16_inference(true);
        CHECK(g.generate_cached(prompt, 5).size() == expect.size(), what + " bf16 decode runs");
        g.set_bf16_inference(false);
    };
    { GPT g(c, 1); check(gen + " safetensors", load_llama_safetensors(g, dir + "/model.safetensors"), g); }
    { GPT g(c, 1); check(gen + " gguf", load_gguf_llama(g, dir + "/model.gguf"), g); }
    if (gen == "gemma3") {   // a model without QK-norm must refuse the checkpoint
        Config bad = c; bad.qk_norm = false;
        GPT g(bad, 1);
        CHECK(!load_gguf_llama(g, dir + "/model.gguf"), "missing qk_norm is refused");
    }
    if (gen == "gemma2") {
        Config bad = c; bad.sandwich_norm = false;
        GPT g(bad, 1);
        CHECK(!load_gemma_safetensors(g, dir + "/model.safetensors"), "missing sandwich_norm is refused");
    }
}

// d(loss)/d(param) of a few entries vs central finite differences, with every
// Gemma option on (both attention kernels).
static void gradCheck(bool flash) {
    Config c;
    c.vocab = 23; c.n_layer = 2; c.d_model = 12; c.n_head = 2; c.n_kv_head = 1; c.d_ff = 20; c.max_seq = 16;
    c.head_dim_override = 8; c.gelu_ffn = true; c.embed_scale = true; c.sandwich_norm = true; c.qk_norm = true;
    c.attn_scale = 0.3f; c.attn_softcap = 0.7f; c.final_softcap = 2.0f; c.sliding_window = 3; c.sliding_pattern = 2;
    c.rope_local_base = 100.0f; c.rope_linear_factor = 2.0f; c.flash_attention = flash; c.tie_embeddings = true;
    GPT g(c, 7);
    for (auto& [name, p] : g.named_parameters())
        for (size_t i = 0; i < p->data.size(); ++i) p->data[i] += 0.3f * std::sin(0.7f * (float)i + (float)name.size());
    const std::vector<int> ids = {1, 5, 9, 3, 7, 2, 11, 4};
    const std::vector<int> tgt = {5, 9, 3, 7, 2, 11, 4, 6};
    auto lossOf = [&]() { return (double)ag::softmax_cross_entropy(g.forward(ids), tgt)->data[0]; };
    for (auto& p : g.parameters()) p->grad.assign(p->data.size(), 0.0f);
    ag::backward(ag::softmax_cross_entropy(g.forward(ids), tgt));
    double worst = 0.0;
    for (auto& [name, p] : g.named_parameters()) {
        for (size_t i : {(size_t)0, p->data.size() / 2, p->data.size() - 1}) {
            const float keep = p->data[i], h = 1e-2f;
            p->data[i] = keep + h; const double lp = lossOf();
            p->data[i] = keep - h; const double lm = lossOf();
            p->data[i] = keep;
            const double fd = (lp - lm) / (2.0 * h), an = p->grad[i];
            // fp32 loss differences carry ~1e-5 absolute noise at this step size.
            const double err = std::fabs(fd - an) / (2e-3 + std::fabs(fd));
            if (err > worst) worst = err;
            CHECK(err < 2e-2, std::string(flash ? "flash " : "") + "gradient of " + name);
        }
    }
    std::printf("%s gradient check: worst error %.2e\n", flash ? "flash attention" : "attention", worst);
}

int main(int argc, char** argv) {
    const std::string root = argc > 1 ? argv[1] : "tests/data/gemma_tiny";
    for (const char* gen : {"gemma", "gemma2", "gemma3"}) checkVariant(root + "/" + gen, gen);
    gradCheck(false);
    gradCheck(true);
    if (g_fail == 0) std::printf("PASS: Gemma 1/2/3 safetensors and GGUF match Hugging Face\n");
    return g_fail == 0 ? 0 : 1;
}
