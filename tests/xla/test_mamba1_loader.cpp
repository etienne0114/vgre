// Mamba-1 mixers inside GPT: load the tiny fixtures in tests/data/mamba1_tiny/<kind>
// from Hugging Face safetensors and llama.cpp-layout GGUF, and match the
// transformers reference logits recorded by make_fixture.py:
//   jamba        — Jamba: Mamba-1 layers (dt/B/C norm gains) and RoPE-free GQA
//                  attention, softmax MoE (gates not renormalized) and dense FFNs
//                  (GGUF arch jamba)
//   mamba        — Mamba: Mamba-1 layers only, tied embeddings (GGUF arch mamba)
//   falcon_mamba — FalconMamba: unweighted dt/B/C norms, untied head (GGUF arch
//                  mamba with ssm.dt_b_c_rms)
// Every inference path must agree with the forward pass: sequential and batched
// prefill, speculative verification (prompt-lookup and early-exit drafts, which roll
// the recurrent state back), continuous batching and the quantized weight modes.
// Mismatched configurations are refused. The selective-scan op is checked against
// finite differences (with its chunked recomputation and parallel channel blocks),
// the whole model too, and a Jamba-style model trains.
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
    c.vocab = 256; c.d_model = 32; c.max_seq = 128;
    c.ssm_heads = 64; c.ssm_head_dim = 1; c.ssm_state = 8; c.ssm_groups = 1; c.ssm_conv = 4; c.ssm_conv_bias = true;
    c.ssm_dt_rank = 4;
    if (kind == "jamba") {
        c.n_layer = 4; c.n_head = 4; c.n_kv_head = 2; c.d_ff = 48; c.norm_eps = 1e-6f; c.nope_interval = 1;
        c.layer_mixers = "sasa"; c.layer_ffns = "efef"; c.ssm_bcdt_norm = 1;
        c.n_expert = 4; c.n_expert_used = 2; c.expert_ff = 48; c.moe_norm_topk = false;
    } else {
        c.n_layer = 3; c.n_head = 1; c.norm_eps = 1e-5f;
        c.layer_mixers = "sss"; c.layer_ffns = "---";
        c.tie_embeddings = kind == "mamba";
        c.ssm_bcdt_norm = kind == "falcon_mamba" ? 2 : 0;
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
    {
        GPT h(cfg, 1);
        CHECK(load_hybrid_safetensors(h, dir + "/model.safetensors"), kind + " safetensors through the hybrid entry point");
    }
    {
        Config gc;
        std::string err;
        const bool ok = hybrid_config_from_gguf(dir + "/model.gguf", 128, gc, &err);
        CHECK(ok, kind + " config from GGUF: " + err);
        if (ok) {
            CHECK(gc.n_layer == cfg.n_layer && gc.layer_mixers == cfg.layer_mixers && gc.layer_ffns == cfg.layer_ffns &&
                  gc.vocab == cfg.vocab && gc.d_model == cfg.d_model && gc.tie_embeddings == cfg.tie_embeddings &&
                  gc.norm_eps == cfg.norm_eps, kind + " GGUF layer schedule");
            CHECK(gc.n_head == cfg.n_head && gc.kv_heads() == cfg.kv_heads() && gc.head_dim() == cfg.head_dim() &&
                  gc.nope_interval == cfg.nope_interval, kind + " GGUF attention");
            CHECK(gc.ssm_heads == cfg.ssm_heads && gc.ssm_head_dim == 1 && gc.ssm_state == cfg.ssm_state &&
                  gc.ssm_groups == 1 && gc.ssm_conv == cfg.ssm_conv && gc.ssm_conv_bias == cfg.ssm_conv_bias &&
                  gc.ssm_dt_rank == cfg.ssm_dt_rank && gc.ssm_bcdt_norm == cfg.ssm_bcdt_norm,
                  kind + " GGUF Mamba-1 geometry");
            CHECK(gc.n_expert == cfg.n_expert && gc.n_expert_used == cfg.n_expert_used &&
                  gc.moe_ff() == cfg.moe_ff() && gc.moe_norm_topk == cfg.moe_norm_topk && gc.d_ff == cfg.d_ff,
                  kind + " GGUF FFNs");
            GPT g(gc, 1);
            check(kind + " gguf", load_gguf_llama(g, dir + "/model.gguf"), g);
            GPT h(gc, 1);
            CHECK(load_gguf_hybrid(h, dir + "/model.gguf"), kind + " gguf through the hybrid entry point");
            GPT m(gc, 1);
            CHECK(load_gguf_mamba1(m, dir + "/model.gguf"), kind + " gguf through the Mamba-1 entry point");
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
    // Checkpoint round trip keeps every Mamba-1 parameter.
    {
        GPT g(cfg, 1), h(cfg, 9);
        CHECK(load_llama_safetensors(g, dir + "/model.safetensors"), kind + " reload for checkpoint");
        const std::string ck = "mamba1_roundtrip_" + kind + ".safetensors";
        CHECK(save_checkpoint(g, ck) && load_checkpoint(h, ck), kind + " checkpoint save/load");
        const auto a = g.forward(kIds), b = h.forward(kIds);
        CHECK(a->data == b->data, kind + " checkpoint round trip is exact");
        std::remove(ck.c_str());
    }
    // A configuration that does not match the checkpoint is refused.
    auto refuses = [&](Config bad, const std::string& what) {
        GPT gb(bad, 1);
        CHECK(!load_llama_safetensors(gb, dir + "/model.safetensors"), what + " (safetensors)");
        GPT gg(bad, 1);
        CHECK(!load_gguf_llama(gg, dir + "/model.gguf"), what + " (GGUF)");
    };
    Config rank = cfg; rank.ssm_dt_rank = 2;
    refuses(rank, kind + ": the dt rank changes x_proj and dt_proj");
    Config bias = cfg; bias.ssm_conv_bias = false;
    refuses(bias, kind + ": the convolution bias must be configured");
    if (kind == "jamba") {
        Config swapped = cfg; swapped.layer_mixers = "assa";
        refuses(swapped, kind + ": a Mamba-1 layer configured as attention");
        Config gains = cfg; gains.ssm_bcdt_norm = 2;
        refuses(gains, kind + ": the dt/B/C norm gains must be configured");
        Config ffns = cfg; ffns.layer_ffns = "feef";
        refuses(ffns, kind + ": a dense FFN configured as MoE");
        Config k1 = cfg; k1.n_expert_used = 1;
        GPT gk(k1, 1);
        CHECK(!load_gguf_llama(gk, dir + "/model.gguf"), kind + ": GGUF expert_used_count must match");
    } else {
        Config gains = cfg; gains.ssm_bcdt_norm = 1;
        refuses(gains, kind + ": the checkpoint has no dt/B/C norm gains");
        Config tie = cfg; tie.tie_embeddings = !cfg.tie_embeddings;
        if (kind == "falcon_mamba") refuses(tie, kind + ": a separate output head cannot be tied");
        else { GPT gt(tie, 1); CHECK(!load_llama_safetensors(gt, dir + "/model.safetensors"), kind + ": an untied model needs an output head"); }
    }
}

static void invalidConfigs() {
    auto throws = [](Config c) { try { GPT g(c, 1); } catch (const std::invalid_argument&) { return true; } return false; };
    Config base = configFor("jamba");
    Config mixed = base; mixed.layer_mixers = "sama";
    CHECK(throws(mixed), "Mamba-1 and Mamba-2 layers are not mixed");
    Config hd = base; hd.ssm_head_dim = 2;
    CHECK(throws(hd), "Mamba-1 has one channel per head");
    Config rank = base; rank.ssm_dt_rank = 0;
    CHECK(throws(rank), "Mamba-1 needs a dt rank");
    Config norm = base; norm.ssm_bcdt_norm = 3;
    CHECK(throws(norm), "ssm_bcdt_norm is 0, 1 or 2");
    Config stray = base; stray.layer_mixers = "aaaa";
    CHECK(throws(stray), "ssm_dt_rank without Mamba-1 layers");
}

// Box-Muller over the raw mt19937 stream (fully specified by the standard, unlike
// std::normal_distribution) so every platform checks the same values.
struct Normal {
    std::mt19937 rng;
    explicit Normal(uint32_t s) : rng(s) {}
    float operator()() {
        const double u1 = (rng() + 1.0) / 4294967297.0, u2 = rng() / 4294967296.0;
        return (float)(std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2));
    }
};

// Finite-difference check of mamba_scan (Δ through a softplus) over a sequence
// longer than the 64-step checkpoint chunk, wide enough to split the channels
// into parallel blocks.
static void gradCheckOp() {
    Normal nd(3);
    const int T = 70, I = 80, N = 3;
    auto rnd = [&](std::vector<int64_t> shape, float s = 1.0f, float off = 0.0f) {
        int64_t n = 1; for (auto d : shape) n *= d;
        std::vector<float> v((size_t)n);
        for (auto& x : v) x = off + s * nd();
        return ag::make(shape, v, true);
    };
    ag::Var x = rnd({T, I}, 0.5f), draw = rnd({T, I}, 0.5f, -1.0f), alog = rnd({I, N}, 0.3f), B = rnd({T, N}, 0.5f);
    ag::Var C = rnd({T, N}, 0.5f), Dv = rnd({I}, 0.3f, 1.0f);
    std::vector<float> proj((size_t)T * I);
    for (auto& p : proj) p = nd();
    auto loss = [&]() {
        ag::Var y = ag::mamba_scan(x, ag::softplus(draw), alog, B, C, Dv);
        return ag::mean(ag::mul(y, ag::make({T, I}, proj)));
    };
    std::vector<ag::Var> params = {x, draw, alog, B, C, Dv};
    for (auto& p : params) std::fill(p->grad.begin(), p->grad.end(), 0.0f);
    ag::backward(loss());
    const char* names[] = {"x", "dt", "A_log", "B", "C", "D"};
    for (size_t pi = 0; pi < params.size(); ++pi) {
        auto& p = params[pi];
        double worst = 0.0, gmax = 0.0;
        const size_t n = p->data.size(), stride = std::max<size_t>(1, n / 23);
        for (float gv : p->grad) gmax = std::max(gmax, (double)std::fabs(gv));
        for (size_t i = 0; i < n; i += stride) {
            const float keep = p->data[i], h = 1e-2f;
            p->data[i] = keep + h; const double up = loss()->data[0];
            p->data[i] = keep - h; const double dn = loss()->data[0];
            p->data[i] = keep;
            const double fd = (up - dn) / (2.0 * h);
            worst = std::max(worst, std::fabs(fd - p->grad[i]) / std::max({1e-4, std::fabs(fd), 0.02 * gmax}));
        }
        std::printf("mamba_scan gradient %-6s worst rel err %.2e\n", names[pi], worst);
        CHECK(worst < 3e-2, std::string("mamba_scan gradient: ") + names[pi]);
    }
}

// Backward through a whole Jamba-style GPT (Mamba-1 and attention layers, dense
// FFNs so routing does not break the finite differences), with the dt/B/C norms
// weighted and unweighted.
static void gradCheckModel() {
    for (int norm = 0; norm <= 2; ++norm) {
        Config c = configFor("jamba");
        c.vocab = 23; c.d_model = 16; c.n_head = 2; c.n_kv_head = 1; c.d_ff = 12; c.n_layer = 2;
        c.layer_mixers = "sa"; c.layer_ffns = "ff"; c.n_expert = 0; c.n_expert_used = 0; c.expert_ff = 0;
        c.ssm_heads = 12; c.ssm_state = 4; c.ssm_dt_rank = 3; c.ssm_bcdt_norm = norm; c.max_seq = 16;
        GPT g(c, 5);
        const std::vector<int> ids = {1, 4, 9, 2, 7, 3, 11, 5}, tgt = {4, 9, 2, 7, 3, 11, 5, 8};
        auto lossOf = [&]() { return ag::softmax_cross_entropy(g.forward(ids), tgt); };
        for (auto& p : g.parameters()) std::fill(p->grad.begin(), p->grad.end(), 0.0f);
        ag::backward(lossOf());
        double worst = 0.0;
        int checked = 0;
        for (auto& [name, p] : g.named_parameters()) {
            if (name.find("ssm") == std::string::npos && name.find("ln") == std::string::npos) continue;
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
        std::printf("Mamba-1 GPT gradient (dt/B/C norm %d): %d entries, worst rel err %.2e\n", norm, checked, worst);
        CHECK(worst < 5e-2, "Mamba-1 GPT gradients match finite differences (norm mode " + std::to_string(norm) + ")");
    }
}

static void trainSmoke() {
    Config c = configFor("jamba");
    c.vocab = 16; c.d_model = 16; c.n_head = 2; c.n_kv_head = 2; c.d_ff = 16; c.expert_ff = 16;
    c.ssm_heads = 32; c.ssm_state = 4; c.ssm_dt_rank = 2; c.max_seq = 32;
    GPT g(c, 2);
    vgre::xla::optim::AdamW opt(g.parameters(), 3e-3f);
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
    std::printf("Jamba training loss %.3f -> %.3f\n", first, last);
    CHECK(last < 0.5f * first, "a Mamba-1 / attention / MoE model trains");
}

int main(int argc, char** argv) {
    const std::string root = argc > 1 ? argv[1] : "tests/data/mamba1_tiny";
    for (const char* kind : {"jamba", "mamba", "falcon_mamba"}) checkKind(root, kind);
    invalidConfigs();
    gradCheckOp();
    gradCheckModel();
    trainSmoke();
    if (g_fail) { std::printf("%d check(s) FAILED\n", g_fail); return 1; }
    std::printf("mamba1 loader: all checks passed\n");
    return 0;
}
