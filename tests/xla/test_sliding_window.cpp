// Sliding-window attention (Mistral-style): every path that attends must apply
// the same window — the training forward (attention and flash_attention, with
// gradients), the KV-cached decode, the batched prefill and continuous batching.
//   * window >= sequence length is identical to full causal attention;
//   * a short window changes the result, and forward()-based greedy generation,
//     generate_cached (batched and sequential prefill) and BatchDecoder agree;
//   * attention == flash_attention under a window, and the analytic gradients
//     match finite differences.
#undef NDEBUG
#include "vgre/xla/autograd.h"
#include "vgre/xla/model.h"

#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

using namespace vgre::xla;
using model::BatchDecoder;
using model::Config;
using model::GPT;

static int g_fail = 0;
#define CHECK(c, m) do { if (!(c)) { std::printf("FAIL: %s (line %d)\n", std::string(m).c_str(), __LINE__); ++g_fail; } } while (0)

static std::vector<int> tail(const std::vector<int>& v, size_t from) { return std::vector<int>(v.begin() + (long)from, v.end()); }

int main() {
    // ── autograd: windowed attention == windowed flash attention, gradients ok ──
    {
        const int T = 9, H = 2, D = 8, W = 3;
        std::mt19937 rng(3);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        auto mk = [&] {
            std::vector<float> d((size_t)T * D);
            for (auto& x : d) x = nd(rng);
            return autograd::make({T, D}, d, true);
        };
        autograd::Var q = mk(), k = mk(), v = mk();
        autograd::Var a = autograd::attention(q, k, v, H, true, W);
        autograd::Var f = autograd::flash_attention(q, k, v, H, true, W);
        autograd::Var full = autograd::attention(q, k, v, H, true, 0);
        double diff = 0.0, changed = 0.0;
        for (size_t i = 0; i < a->data.size(); ++i) {
            diff = std::max(diff, (double)std::fabs(a->data[i] - f->data[i]));
            changed = std::max(changed, (double)std::fabs(a->data[i] - full->data[i]));
        }
        CHECK(diff < 1e-5, "windowed attention == windowed flash attention");
        CHECK(changed > 1e-3, "a window shorter than the sequence changes the output");
        autograd::Var big = autograd::attention(q, k, v, H, true, T);
        double same = 0.0;
        for (size_t i = 0; i < big->data.size(); ++i) same = std::max(same, (double)std::fabs(big->data[i] - full->data[i]));
        CHECK(same == 0.0, "window >= T equals full causal attention");

        // Gradient of sum(out * r) w.r.t. q, k, v vs central differences.
        std::vector<float> r(a->data.size());
        for (auto& x : r) x = nd(rng);
        for (int flash = 0; flash < 2; ++flash) {
            auto loss = [&]() {
                autograd::Var o = flash ? autograd::flash_attention(q, k, v, H, true, W)
                                        : autograd::attention(q, k, v, H, true, W);
                double s = 0.0;
                for (size_t i = 0; i < o->data.size(); ++i) s += (double)o->data[i] * r[i];
                return s;
            };
            for (auto* p : {&q, &k, &v}) std::fill((*p)->grad.begin(), (*p)->grad.end(), 0.0f);
            autograd::Var o = flash ? autograd::flash_attention(q, k, v, H, true, W)
                                    : autograd::attention(q, k, v, H, true, W);
            autograd::Var rv = autograd::make({T, D}, r, false);
            autograd::backward(autograd::mean(autograd::mul(o, rv)));   // mean = sum / (T·D)
            double worst = 0.0;
            for (auto* p : {&q, &k, &v})
                for (size_t i = 0; i < (*p)->data.size(); i += 5) {
                    const float keep = (*p)->data[i];
                    const float h = 1e-2f;
                    (*p)->data[i] = keep + h; const double lp = loss();
                    (*p)->data[i] = keep - h; const double lm = loss();
                    (*p)->data[i] = keep;
                    const double num = (lp - lm) / (2.0 * h) / (double)(T * D);
                    worst = std::max(worst, std::fabs(num - (double)(*p)->grad[i]) / (1.0 + std::fabs(num)));
                }
            std::printf("%s windowed gradient worst rel err %.2e\n", flash ? "flash" : "dense", worst);
            CHECK(worst < 2e-2, std::string(flash ? "flash" : "dense") + " windowed gradients match finite differences");
        }
    }

    // ── the model: every generation path applies the same window ──
    Config c;
    c.vocab = 64; c.n_layer = 2; c.d_model = 32; c.n_head = 4; c.n_kv_head = 2; c.max_seq = 96;
    std::vector<int> prompt;
    for (int i = 0; i < 40; ++i) prompt.push_back((i * 7 + 3) % 64);
    {
        GPT g(c, 77);
        const std::vector<int> fullTokens = g.generate_cached(prompt, 24);
        g.set_sliding_window(c.max_seq);
        CHECK(g.generate_cached(prompt, 24) == fullTokens, "window >= max_seq equals full attention");

        g.set_sliding_window(6);
        const std::vector<int> ref = model::generate(g, prompt, 24);   // forward()-based reference
        const std::vector<int> cached = g.generate_cached(prompt, 24);
        g.set_batched_prefill(false);
        const std::vector<int> sequential = g.generate_cached(prompt, 24);
        g.set_batched_prefill(true);
        CHECK(cached == ref, "KV-cached decode applies the window like forward()");
        CHECK(sequential == ref, "sequential prefill applies the window like forward()");
        CHECK(cached != fullTokens, "a 6-token window changes what the model generates");

        BatchDecoder bd(g, 16);   // chunked prefill across steps
        const int id = bd.add(prompt, 24, GPT::SampleConfig{});
        std::vector<int> got;
        while (bd.active())
            for (const auto& e : bd.step()) if (e.id == id && e.token >= 0) got.push_back(e.token);
        CHECK(got == tail(ref, prompt.size()), "continuous batching applies the window");

        g.set_int8_kv_cache(true);   // quantized KV: the decode path agrees with BatchDecoder
        const std::vector<int> kv8 = g.generate_cached(prompt, 24);
        BatchDecoder bd8(g, 64);
        const int id8 = bd8.add(prompt, 24, GPT::SampleConfig{});
        std::vector<int> got8;
        while (bd8.active())
            for (const auto& e : bd8.step()) if (e.id == id8 && e.token >= 0) got8.push_back(e.token);
        CHECK(got8 == tail(kv8, prompt.size()), "int8 KV cache: decode and batching agree under a window");
    }

    if (g_fail == 0) std::printf("PASS: sliding-window attention is consistent on every path\n");
    return g_fail == 0 ? 0 : 1;
}
