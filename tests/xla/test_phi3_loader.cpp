// Phi-3 (arch phi3): load the tiny fixture in tests/data/phi3_tiny from both
// Hugging Face safetensors and llama.cpp-layout GGUF, and match the Hugging Face
// transformers reference logits (recorded by make_fixture.py) at every position.
// Exercises the fused qkv/gate_up split, the rotate-half RoPE permute (no permute
// in llama.cpp's phi3 conversion) and grouped-query attention.
#undef NDEBUG
#include "vgre/xla/model.h"

#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

using namespace vgre::xla::model;

static int g_fail = 0;
#define CHECK(c, m) do { if (!(c)) { std::printf("FAIL: %s (line %d)\n", std::string(m).c_str(), __LINE__); ++g_fail; } } while (0)

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : "tests/data/phi3_tiny";
    const std::vector<int> ids = {1, 45, 99, 17, 200, 3, 128, 64, 7, 250, 11, 90, 33, 160, 5, 42};
    const int V = 256, T = (int)ids.size();
    std::vector<float> ref((size_t)T * V);
    {
        std::ifstream f(dir + "/ref_logits.f32", std::ios::binary);
        CHECK((bool)f, "reference logits present");
        f.read(reinterpret_cast<char*>(ref.data()), (std::streamsize)(ref.size() * sizeof(float)));
    }
    Config c;
    c.vocab = V; c.n_layer = 2; c.d_model = 64; c.n_head = 4; c.n_kv_head = 2; c.d_ff = 160;
    c.max_seq = 128; c.rope_base = 10000.0f; c.norm_eps = 1e-5f; c.tie_embeddings = false;

    auto check = [&](const char* what, bool loaded, GPT& g) {
        CHECK(loaded, std::string(what) + " loads");
        if (!loaded) return;
        const auto logits = g.forward(ids);
        double worst = 0.0;
        int argmaxOk = 0;
        for (int t = 0; t < T; ++t) {
            int a = 0, b = 0;
            for (int v = 0; v < V; ++v) {
                const float x = logits->data[(size_t)t * V + v], y = ref[(size_t)t * V + v];
                worst = std::max(worst, (double)std::fabs(x - y));
                if (x > logits->data[(size_t)t * V + a]) a = v;
                if (y > ref[(size_t)t * V + b]) b = v;
            }
            argmaxOk += a == b;
        }
        std::printf("%-12s max |logit - HF| = %.2e, argmax agrees %d/%d\n", what, worst, argmaxOk, T);
        CHECK(worst < 2e-4, std::string(what) + " logits match Hugging Face");
        CHECK(argmaxOk == T, std::string(what) + " greedy tokens match Hugging Face");
        // The KV-cached decode path agrees with the forward pass.
        std::vector<int> prompt(ids.begin(), ids.begin() + 8);
        const auto gen = g.generate_cached(prompt, 4);
        std::vector<int> ref4 = prompt;
        for (int k = 0; k < 4; ++k) {
            const auto l = g.forward(ref4);
            int a = 0;
            for (int v = 1; v < V; ++v) if (l->data[(size_t)(ref4.size() - 1) * V + v] > l->data[(size_t)(ref4.size() - 1) * V + a]) a = v;
            ref4.push_back(a);
        }
        CHECK(gen == ref4, std::string(what) + " cached decode == forward greedy");
    };
    { GPT g(c, 1); check("safetensors", load_llama_safetensors(g, dir + "/model.safetensors"), g); }   // dispatches on qkv_proj
    { GPT g(c, 1); check("gguf", load_gguf_llama(g, dir + "/model.gguf"), g); }   // dispatches on arch
    {   // A configuration that does not match the fused shapes is refused, not mis-loaded.
        Config bad = c; bad.d_ff = 128;
        GPT g(bad, 1);
        CHECK(!load_gguf_llama(g, dir + "/model.gguf"), "mismatched d_ff is refused");
    }
    if (g_fail == 0) std::printf("PASS: Phi-3 safetensors and GGUF match Hugging Face\n");
    return g_fail == 0 ? 0 : 1;
}
