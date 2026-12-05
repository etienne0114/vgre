// Hybrid state-space / attention models: load the tiny fixtures in tests/data/hybrid_tiny/<kind>
// from Hugging Face safetensors and llama.cpp-layout GGUF, and match the transformers
// reference logits recorded by make_fixture.py:
//   nemotron_h — Nemotron-H blocks: Mamba-2 (2 groups), attention without RoPE (GQA),
//                a relu² MLP and a relu² MoE (sigmoid router with selection bias,
//                renormalized and scaled gates, shared expert); GGUF configured
//                from its metadata as llama.cpp reads it
//   nemotron_h_latent — the same blocks with a latent MoE (Nemotron 3: routed
//                experts in a 16-wide space between fc1/fc2 latent projections)
//   mamba2     — pure Mamba-2 with tied embeddings (GGUF arch mamba2)
// Every inference path must agree with the forward pass: sequential and batched
// prefill, speculative verification (prompt-lookup and early-exit drafts, which
// roll the recurrent state back), continuous batching, and the quantized weight
// modes. Mismatched layer schedules are refused. The Mamba-2 autograd ops (causal
// conv, SSD scan with chunked recomputation, grouped gated norm) are checked
// against finite differences, and a hybrid model trains.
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
    c.vocab = 256; c.d_model = 32; c.max_seq = 128; c.norm_eps = 1e-5f;
    c.ssm_conv = 4; c.ssm_state = 8; c.ffn_relu2 = true;
    if (kind == "nemotron_h" || kind == "nemotron_h_latent") {
        if (kind == "nemotron_h_latent") c.moe_latent = 16;
        c.n_layer = 6; c.layer_mixers = "ma-m-a"; c.layer_ffns = "--f-e-";
        c.n_head = 4; c.n_kv_head = 2; c.head_dim_override = 8; c.nope_interval = 1; c.d_ff = 48;
        c.n_expert = 4; c.n_expert_used = 2; c.expert_ff = 16; c.shared_ff = 24;
        c.moe_sigmoid = true; c.moe_selection_bias = true; c.moe_norm_topk = true; c.moe_route_scale = 1.5f;
        c.ssm_heads = 4; c.ssm_head_dim = 8; c.ssm_groups = 2; c.ssm_norm_groups = 2;
    } else {
        c.n_layer = 3; c.layer_mixers = "mmm"; c.layer_ffns = "---"; c.n_head = 1; c.tie_embeddings = true;
        c.ssm_heads = 8; c.ssm_head_dim = 8; c.ssm_groups = 1; c.ssm_norm_groups = 1;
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
        std::printf("%-22s max |logit - HF| = %.2e, argmax agrees %d/%d\n", what.c_str(), worst, argmaxOk, T);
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
        Config gc;
        std::string err;
        const bool ok = hybrid_config_from_gguf(dir + "/model.gguf", 128, gc, &err);
        CHECK(ok, kind + " config from GGUF: " + err);
        if (ok) {
            CHECK(gc.n_layer == cfg.n_layer && gc.layer_mixers == cfg.layer_mixers && gc.layer_ffns == cfg.layer_ffns &&
                  gc.vocab == cfg.vocab && gc.d_model == cfg.d_model && gc.tie_embeddings == cfg.tie_embeddings,
                  kind + " GGUF layer schedule");
            CHECK(gc.ssm_heads == cfg.ssm_heads && gc.ssm_head_dim == cfg.ssm_head_dim && gc.ssm_state == cfg.ssm_state &&
                  gc.ssm_groups == cfg.ssm_groups && gc.ssm_conv == cfg.ssm_conv &&
                  gc.ssm_norm_groups == cfg.ssm_norm_groups && gc.ssm_conv_bias, kind + " GGUF Mamba-2 geometry");
            if (kind != "mamba2")
                CHECK(gc.moe_latent == cfg.moe_latent && gc.n_head == cfg.n_head && gc.n_kv_head == cfg.n_kv_head && gc.head_dim() == cfg.head_dim() &&
                      gc.nope_interval == 1 && gc.d_ff == cfg.d_ff && gc.n_expert == cfg.n_expert &&
                      gc.n_expert_used == cfg.n_expert_used && gc.expert_ff == cfg.expert_ff &&
                      gc.shared_ff == cfg.shared_ff && gc.moe_sigmoid && gc.moe_selection_bias && gc.moe_norm_topk &&
                      gc.moe_route_scale == cfg.moe_route_scale && gc.ffn_relu2, kind + " GGUF attention and experts");
            GPT g(gc, 1);
            check(kind + " gguf", load_gguf_llama(g, dir + "/model.gguf"), g);
        }
    }
    // Serve-only int8: the fp32 projections are freed and decode is unchanged.
    {
        GPT g(cfg, 1);
        CHECK(load_hybrid_safetensors(g, dir + "/model.safetensors"), kind + " reload");
        g.set_int8_inference(true);
        const std::vector<int> p(kIds.begin(), kIds.begin() + 6);
        const auto before = g.generate_cached(p, 4);
        g.drop_fp32_weights();
        CHECK(g.generate_cached(p, 4) == before, kind + " int8 decode unchanged after dropping fp32 weights");
    }
    // Checkpoint round trip keeps the SSM parameters.
    {
        GPT g(cfg, 1), h(cfg, 9);
        CHECK(load_hybrid_safetensors(g, dir + "/model.safetensors"), kind + " reload for checkpoint");
        const std::string ck = "hybrid_roundtrip_" + kind + ".safetensors";
        CHECK(save_checkpoint(g, ck) && load_checkpoint(h, ck), kind + " checkpoint save/load");
        const auto a = g.forward(kIds), b = h.forward(kIds);
        CHECK(a->data == b->data, kind + " checkpoint round trip is exact");
        std::remove(ck.c_str());
    }
    // A schedule that does not match the checkpoint is refused.
    auto refuses = [&](Config bad, const std::string& what) {
        GPT gb(bad, 1);
        CHECK(!load_hybrid_safetensors(gb, dir + "/model.safetensors"), what + " (safetensors)");
        GPT gg(bad, 1);
        CHECK(!load_gguf_llama(gg, dir + "/model.gguf"), what + " (GGUF)");
    };
    if (kind == "nemotron_h_latent") {
        Config full = cfg; full.moe_latent = 0;
        refuses(full, "nemotron_h_latent: the latent projections must be configured");
        Config wide = cfg; wide.moe_latent = 8;
        refuses(wide, "nemotron_h_latent: the latent width must match");
    } else if (kind == "nemotron_h") {
        Config lat = cfg; lat.moe_latent = 16;
        refuses(lat, "nemotron_h: a latent MoE needs latent projections in the checkpoint");
        Config swapped = cfg; swapped.layer_mixers = "aa-m-a";
        refuses(swapped, "nemotron_h: a Mamba-2 block configured as attention");
        Config noBias = cfg; noBias.moe_selection_bias = false;
        refuses(noBias, "nemotron_h: the router selection bias must be configured");
        Config gated = cfg; gated.ffn_relu2 = false;
        refuses(gated, "nemotron_h: gated FFNs need gate projections");
        Config k1 = cfg; k1.n_expert_used = 1;
        GPT gk(k1, 1);
        CHECK(!load_gguf_llama(gk, dir + "/model.gguf"), "nemotron_h: GGUF expert_used_count must match");
    } else {
        Config groups = cfg; groups.ssm_groups = 2; groups.ssm_norm_groups = 2;
        refuses(groups, "mamba2: the group count changes the projection widths");
        Config untied = cfg; untied.tie_embeddings = false;
        refuses(untied, "mamba2: an untied model needs an output head");
    }
}

static void invalidSchedules() {
    auto throws = [](Config c) { try { GPT g(c, 1); } catch (const std::invalid_argument&) { return true; } return false; };
    Config base = configFor("nemotron_h");
    Config latentNoMoE = configFor("mamba2"); latentNoMoE.moe_latent = 8;
    CHECK(throws(latentNoMoE), "moe_latent without experts is refused");
    Config shortSched = base; shortSched.layer_mixers = "ma-";
    CHECK(throws(shortSched), "layer_mixers must have one entry per layer");
    Config badChar = base; badChar.layer_ffns = "--x-e-";
    CHECK(throws(badChar), "unknown FFN kind is refused");
    Config noExperts = base; noExperts.layer_ffns = "--f-f-";
    CHECK(throws(noExperts), "experts without an 'e' layer are refused");
    Config badGroups = base; badGroups.ssm_groups = 3;
    CHECK(throws(badGroups), "ssm_groups must divide the heads");
    Config mla = base; mla.kv_lora_rank = 8;
    CHECK(throws(mla), "latent attention in a layer schedule still needs its head sizes");
}

// Finite-difference checks of the Mamba-2 ops, over a sequence longer than the
// SSD scan's 64-step checkpoint chunk.
static void gradCheckOps() {
    // Box-Muller over the raw mt19937 stream (fully specified by the standard,
    // unlike std::normal_distribution) so every platform checks the same values.
    std::mt19937 rng(3);
    auto nd = [&rng](std::mt19937&) {
        const double u1 = (rng() + 1.0) / 4294967297.0, u2 = rng() / 4294967296.0;
        return (float)(0.5 * std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2));
    };
    const int T = 70, H = 4, Pd = 2, G = 2, N = 3, C = H * Pd + 2 * G * N, K = 4;
    auto rnd = [&](std::vector<int64_t> shape, float s = 1.0f, float off = 0.0f) {
        int64_t n = 1; for (auto d : shape) n *= d;
        std::vector<float> v((size_t)n);
        for (auto& x : v) x = off + s * nd(rng);
        return ag::make(shape, v, true);
    };
    ag::Var xin = rnd({T, C}), w = rnd({C, K}), b = rnd({C}), dt = rnd({T, H}), dtb = rnd({H}, 0.3f, -1.0f);
    ag::Var alog = rnd({H}, 0.3f), Dv = rnd({H}), z = rnd({T, H * Pd}), ng = rnd({H * Pd}, 0.2f, 1.0f);
    std::vector<float> proj((size_t)T * H * Pd);
    for (auto& p : proj) p = nd(rng);
    auto loss = [&]() {
        ag::Var u = ag::silu(ag::causal_conv1d(xin, w, b));
        ag::Var y = ag::ssd_scan(ag::slice_cols(u, 0, H * Pd), dt, dtb, alog, ag::slice_cols(u, H * Pd, G * N),
                                 ag::slice_cols(u, H * Pd + G * N, G * N), Dv, H, G);
        y = ag::rms_norm_grouped(ag::mul(y, ag::silu(z)), ng, 2, 1e-5f);
        return ag::mean(ag::mul(y, ag::make({T, (int64_t)H * Pd}, proj)));
    };
    std::vector<ag::Var> params = {xin, w, b, dt, dtb, alog, Dv, z, ng};
    for (auto& p : params) std::fill(p->grad.begin(), p->grad.end(), 0.0f);
    ag::Var L = loss();
    ag::backward(L);
    const char* names[] = {"conv input", "conv taps", "conv bias", "dt", "dt bias", "A_log", "D", "gate z", "norm gain"};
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
            // Relative to the entry, floored at 2% of the parameter's largest gradient
            // (fp32 finite differences cannot resolve much smaller entries).
            worst = std::max(worst, std::fabs(fd - p->grad[i]) / std::max({1e-3, std::fabs(fd), 0.02 * gmax}));
        }
        std::printf("Mamba-2 op gradient %-10s worst rel err %.2e\n", names[pi], worst);
        CHECK(worst < 3e-2, std::string("Mamba-2 op gradient: ") + names[pi]);
    }
}

// Backward through a whole hybrid GPT (Mamba-2, attention, relu² MLP and MoE)
// against finite differences on a few parameters of each kind.
static void gradCheckModel(int latent) {
    Config c = configFor("nemotron_h");
    c.moe_latent = latent;
    c.vocab = 23; c.d_model = 16; c.n_head = 2; c.n_kv_head = 1; c.head_dim_override = 8; c.d_ff = 12;
    c.expert_ff = 8; c.shared_ff = 6; c.ssm_heads = 2; c.ssm_head_dim = 4; c.ssm_state = 4; c.max_seq = 16;
    c.moe_selection_bias = false;
    GPT g(c, 5);
    const std::vector<int> ids = {1, 4, 9, 2, 7, 3, 11, 5}, tgt = {4, 9, 2, 7, 3, 11, 5, 8};
    for (auto& [name, p] : g.named_parameters())
        if (name.find("router") != std::string::npos) for (auto& v : p->data) v *= 6.0f;
    auto lossOf = [&]() { return ag::softmax_cross_entropy(g.forward(ids), tgt); };
    for (auto& p : g.parameters()) std::fill(p->grad.begin(), p->grad.end(), 0.0f);
    ag::backward(lossOf());
    double worst = 0.0;
    int checked = 0;
    for (auto& [name, p] : g.named_parameters()) {
        if (name.find("ssm") == std::string::npos && name.find("Wq") == std::string::npos &&
            name.find("Wup") == std::string::npos && name.find("ln") == std::string::npos &&
            name.find("moe_lat") == std::string::npos)
            continue;
        for (size_t i = 0; i < p->data.size(); i += std::max<size_t>(1, p->data.size() / 3)) {
            const float keep = p->data[i], h = 2e-3f;
            p->data[i] = keep + h; const double up = lossOf()->data[0];
            p->data[i] = keep - h; const double dn = lossOf()->data[0];
            p->data[i] = keep;
            const double fd = (up - dn) / (2.0 * h);
            const double err = std::fabs(fd - p->grad[i]) / std::max(1e-2, std::fabs(fd));
            if (err > worst) worst = err;
            ++checked;
        }
    }
    std::printf("hybrid GPT gradient (moe_latent %d): %d entries, worst rel err %.2e\n", latent, checked, worst);
    CHECK(worst < 5e-2, "hybrid GPT gradients match finite differences (moe_latent " + std::to_string(latent) + ")");
}

static void trainSmoke() {
    Config c = configFor("nemotron_h");
    c.vocab = 16; c.d_model = 16; c.n_head = 2; c.n_kv_head = 2; c.head_dim_override = 8; c.d_ff = 16;
    c.expert_ff = 8; c.shared_ff = 8; c.ssm_heads = 2; c.ssm_head_dim = 4; c.ssm_state = 4; c.max_seq = 32;
    c.moe_selection_bias = false;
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
    std::printf("hybrid training loss %.3f -> %.3f\n", first, last);
    CHECK(last < 0.5f * first, "a hybrid Mamba-2/attention/MoE model trains");
}

int main(int argc, char** argv) {
    const std::string root = argc > 1 ? argv[1] : "tests/data/hybrid_tiny";
    for (const char* kind : {"nemotron_h", "nemotron_h_latent", "mamba2"}) checkKind(root, kind);
    invalidSchedules();
    gradCheckOps();
    gradCheckModel(0);
    gradCheckModel(8);
    trainSmoke();
    if (g_fail) { std::printf("%d check(s) FAILED\n", g_fail); return 1; }
    std::printf("hybrid loader: all checks passed\n");
    return 0;
}
