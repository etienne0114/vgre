// Routed MoE experts on the Vulkan compute tier (GPT::set_expert_backend).
//
// For each MoE layout — Mixtral (SiLU, renormalized top-2), Qwen2-MoE (plain
// gates + sigmoid-gated shared expert), DeepSeek-V3 (sigmoid, selection bias,
// grouped top-k, route scale, leading dense layer), Llama 4 (input-gated
// experts), Gemma 4 (GeGLU experts beside the dense MLP) and Nemotron 3 (ReLU²
// experts in a latent space) — and each weight format (fp32, bf16, int8,
// ternary), the MoE block computed with the experts on the GPU must match the
// CPU tier within the precision of a reordered fp32 dot product and Vulkan's
// exp. It must actually run on the GPU (batch counters), split large expert
// sets into several batches without changing the result, fall back to the CPU
// exactly for a batch the GPU declines, and give the same greedy tokens through
// generate_cached (decode + batched prefill) and BatchDecoder.
//
// Without a Vulkan device (or in a build without the GPU tier) the backend
// must refuse to switch and the model must keep producing the CPU result; CI
// runs this on lavapipe (Linux, Windows) and MoltenVK (macOS).
#undef NDEBUG
#include "vgre/xla/model.h"
#include "vgre/xla/moe_gpu.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

using namespace vgre::xla::model;
namespace mg = vgre::xla::moe_gpu;

static int g_fail = 0;
#define CHECK(c, m) do { if (!(c)) { std::printf("FAIL: %s (line %d)\n", std::string(m).c_str(), __LINE__); ++g_fail; } } while (0)

static Config base() {
    Config c;
    c.vocab = 96; c.n_layer = 2; c.d_model = 48; c.n_head = 4; c.n_kv_head = 2; c.d_ff = 64; c.max_seq = 64;
    c.norm_eps = 1e-5f; c.tie_embeddings = false;
    c.n_expert = 6; c.n_expert_used = 2; c.expert_ff = 40;
    return c;
}

static Config configFor(const std::string& kind) {
    Config c = base();
    if (kind == "qwen2moe") {
        c.shared_ff = 56; c.shared_expert_gate = true; c.moe_norm_topk = false;
    } else if (kind == "deepseek_v3") {
        c.n_layer = 3; c.n_expert = 8; c.moe_layer_start = 1; c.shared_ff = 32;
        c.moe_sigmoid = true; c.moe_selection_bias = true; c.moe_norm_topk = true; c.moe_route_scale = 2.5f;
        c.moe_n_group = 4; c.moe_topk_group = 2;
    } else if (kind == "llama4") {
        c.n_layer = 4; c.moe_layer_step = 2; c.shared_ff = 32;
        c.moe_sigmoid = true; c.moe_norm_topk = false; c.moe_gate_input = true;
    } else if (kind == "gemma4") {
        c.gelu_ffn = true; c.sandwich_norm = true; c.head_dim_override = 16;
        c.n_expert = 4; c.expert_ff = 16; c.shared_ff = 48; c.moe_parallel_dense = true;
    } else if (kind == "nemotron") {
        c.ffn_relu2 = true; c.moe_latent = 24; c.n_expert = 8; c.expert_ff = 32; c.shared_ff = 40;
        c.moe_sigmoid = true; c.moe_norm_topk = true;
    }
    return c;
}

static std::vector<float> rows(int P, int D, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> N(0.0f, 1.0f);
    std::vector<float> x((size_t)P * D);
    for (auto& v : x) v = N(rng);
    return x;
}

// max |gpu - cpu| relative to the output's scale.
static double relErr(const std::vector<float>& g, const std::vector<float>& c) {
    double mx = 0.0, sc = 1e-30;
    for (size_t i = 0; i < c.size(); ++i) {
        mx = std::max(mx, (double)std::fabs(g[i] - c[i]));
        sc = std::max(sc, (double)std::fabs(c[i]));
    }
    return mx / sc;
}

static void setFormat(GPT& g, const std::string& f) {
    g.set_bf16_inference(false); g.set_int8_inference(false); g.set_ternary_inference(false);
    if (f == "bf16") g.set_bf16_inference(true);
    if (f == "int8") g.set_int8_inference(true);
    if (f == "ternary") g.set_ternary_inference(true);
}

// A runner that declines every other batch (to exercise the CPU fallback).
static const mg::Runner* g_real = nullptr;
static mg::Runner g_saved;
static long long g_calls = 0;
static bool flakyRun(const mg::Batch& b, std::string* why) {
    if (g_calls++ % 2 == 1) { if (why) *why = "declined by the test"; return false; }
    return g_saved.run(b, why);
}

static bool unavailable(std::string* desc) {
    if (desc) *desc = "no Vulkan device (forced by the test)";
    return false;
}

static bool unavailableRun(const mg::Batch&, std::string* why) {
    if (why) *why = "no Vulkan device (forced by the test)";
    return false;
}

static void checkKind(const std::string& kind) {
    const Config cfg = configFor(kind);
    GPT g(cfg, 7);
    const int D = cfg.d_model;
    const std::vector<float> x = rows(9, D, 11);
    for (const std::string fmt : {"fp32", "bf16", "int8", "ternary"}) {
        setFormat(g, fmt);
        const std::string what = kind + "/" + fmt;
        for (int l = 0; l < cfg.n_layer; ++l) {
            if (!cfg.moe_layer(l)) continue;
            CHECK(g.set_expert_backend(GPT::ExpertBackend::CPU), what + ": CPU backend");
            const auto cpu = g.ffn_block(l, x);
            std::string why;
            CHECK(g.set_expert_backend(GPT::ExpertBackend::Vulkan, &why), what + ": Vulkan backend: " + why);
            const auto before = g.expert_gpu_stats();
            const auto gpu = g.ffn_block(l, x);
            const auto after = g.expert_gpu_stats();
            const double err = relErr(gpu, cpu);
            std::printf("%-22s layer %d  rel err %.2e  (%lld GPU batches, %lld rows)\n", what.c_str(), l, err,
                        after.gpu_batches - before.gpu_batches, after.gpu_rows - before.gpu_rows);
            CHECK(err < 2e-5, what + ": GPU experts match the CPU");
            CHECK(after.gpu_batches > before.gpu_batches, what + ": ran on the GPU");
            CHECK(after.gpu_rows - before.gpu_rows == 9LL * cfg.n_expert_used, what + ": every routed row on the GPU");
            CHECK(after.cpu_fallbacks == before.cpu_fallbacks, what + ": no fallback: " + after.last_fallback);

            // One expert per batch: same per-row arithmetic, so the same bits.
            const int ED = cfg.moe_latent > 0 ? cfg.moe_latent : D;
            g.set_expert_gpu_batch_floats((long long)ED * cfg.moe_ff());
            const auto split = g.ffn_block(l, x);
            const auto afterSplit = g.expert_gpu_stats();
            CHECK(split == gpu, what + ": split batches == one batch");
            CHECK(afterSplit.gpu_batches - after.gpu_batches > 1, what + ": experts split over several batches");
            g.set_expert_gpu_batch_floats(1LL << 26);

            // A declined batch runs on the CPU kernels: those experts' rows are then
            // exactly the CPU's, the others the GPU's.
            g_saved = *g_real;
            mg::Runner flaky = g_saved;
            flaky.run = &flakyRun;
            mg::register_runner(flaky);
            g.set_expert_gpu_batch_floats((long long)ED * cfg.moe_ff());
            g_calls = 0;
            const auto mixed = g.ffn_block(l, x);
            const auto afterMixed = g.expert_gpu_stats();
            mg::register_runner(g_saved);
            g.set_expert_gpu_batch_floats(1LL << 26);
            CHECK(afterMixed.cpu_fallbacks > afterSplit.cpu_fallbacks, what + ": declined batches counted");
            CHECK(afterMixed.last_fallback == "declined by the test", what + ": fallback reason recorded");
            CHECK(relErr(mixed, cpu) < 2e-5, what + ": mixed GPU/CPU batches match the CPU");
            CHECK(g_calls > 1, what + ": several batches offered");
        }
        // End to end: greedy tokens through cached decode, batched prefill and
        // continuous batching agree between the CPU and GPU experts.
        if (fmt == "fp32" || fmt == "int8") {
            const std::vector<int> prompt = {3, 17, 42, 5, 66, 9}, other = {8, 1, 90};
            g.set_expert_backend(GPT::ExpertBackend::CPU);
            const auto cpuTok = g.generate_cached(prompt, 6);
            const auto cpuOther = g.generate_cached(other, 5);
            g.set_expert_backend(GPT::ExpertBackend::Vulkan);
            const long long b0 = g.expert_gpu_stats().gpu_batches;
            CHECK(g.generate_cached(prompt, 6) == cpuTok, what + ": generate_cached on GPU experts");
            BatchDecoder bd(g, 4);
            const int a = bd.add(prompt, 6, GPT::SampleConfig{});
            const int b = bd.add(other, 5, GPT::SampleConfig{});
            std::vector<int> ta, tb;
            for (int guard = 0; guard < 200 && bd.active() > 0; ++guard) {
                const auto ev = bd.step();
                for (const auto& e : ev) {
                    if (e.token < 0) continue;
                    (e.id == a ? ta : tb).push_back(e.token);
                }
            }
            CHECK(ta == std::vector<int>(cpuTok.end() - 6, cpuTok.end()), what + ": BatchDecoder sequence A on GPU experts");
            CHECK(tb == std::vector<int>(cpuOther.end() - 5, cpuOther.end()), what + ": BatchDecoder sequence B on GPU experts");
            CHECK(g.expert_gpu_stats().gpu_batches > b0, what + ": generation used the GPU");
        }
    }
    g.set_expert_backend(GPT::ExpertBackend::CPU);
}

int main() {
    GPT probe(configFor("mixtral"), 3);
    std::string why;
    const mg::Runner* installed = mg::runner();
    const mg::Runner saved = installed ? *installed : mg::Runner{};
    mg::Runner noDevice;
    noDevice.available = &unavailable;
    noDevice.run = &unavailableRun;
    mg::register_runner(noDevice);
    const auto input = rows(4, 48, 2);
    const auto cpuBefore = probe.ffn_block(0, input);
    CHECK(!probe.set_expert_backend(GPT::ExpertBackend::Vulkan, &why), "refuses a missing Vulkan device");
    CHECK(why == "no Vulkan device (forced by the test)", "reports the device refusal reason");
    CHECK(probe.expert_backend() == GPT::ExpertBackend::CPU, "device refusal leaves CPU selected");
    CHECK(probe.ffn_block(0, input) == cpuBefore, "CPU output remains available after refusal");
    CHECK(probe.expert_gpu_stats().gpu_batches == 0, "refusal does not count a GPU batch");
    mg::register_runner(saved);

    const bool gpu = probe.set_expert_backend(GPT::ExpertBackend::Vulkan, &why);
    g_real = mg::runner();
    if (!gpu) {
        // No device (or no GPU tier in this build): the real availability check is
        // refused, the model stays on the CPU, and no GPU work is counted.
        std::printf("no GPU expert tier here (%s): checking the refusal\n", why.c_str());
        CHECK(!why.empty(), "a reason is given");
        CHECK(probe.expert_backend() == GPT::ExpertBackend::CPU, "backend unchanged");
        const auto x = rows(4, 48, 2);
        const auto a = probe.ffn_block(0, x), b = probe.ffn_block(0, x);
        CHECK(a == b, "CPU experts still run");
        CHECK(probe.expert_gpu_stats().gpu_batches == 0, "nothing ran on a GPU");
    } else {
        std::printf("GPU expert tier: %s\n", why.c_str());
        CHECK(g_real != nullptr, "a runner is registered");
        for (const char* k : {"mixtral", "qwen2moe", "deepseek_v3", "llama4", "gemma4", "nemotron"}) checkKind(k);
    }
    // Argument checks.
    bool threw = false;
    try { probe.ffn_block(5, rows(1, 48, 1)); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw, "ffn_block rejects a layer out of range");
    threw = false;
    try { probe.ffn_block(0, std::vector<float>(47)); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw, "ffn_block rejects partial rows");
    threw = false;
    try { probe.set_expert_gpu_batch_floats(0); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw, "batch size must be positive");
    if (g_fail) { std::printf("%d failure(s)\n", g_fail); return 1; }
    std::printf("PASS: MoE experts on the GPU tier\n");
    return 0;
}
