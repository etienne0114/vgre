// Kimi Linear: load the tiny fixtures in tests/data/kimi_linear_tiny/<kind> from
// Hugging Face safetensors and llama.cpp-layout GGUF and match the logits of
// Moonshot's reference modeling code recorded by make_fixture.py. Kimi Delta
// Attention layers ('g' with ssm_kda: per-channel decay, low-rank decay / output
// gates, sigmoid-gated per-head norm) are interleaved with latent attention layers
// without RoPE, a dense first block and DeepSeek-V3-style MoE:
//   kimi_linear          — grouped sigmoid routing, renormalized, routed scale;
//                          untied head; both formats
//   kimi_linear_softmax  — KDA width != hidden size, softmax routing without
//                          renormalization, MoE every second layer, tied; safetensors
// Every inference path must agree with the forward pass (sequential and batched
// prefill, speculative and early-exit decoding with recurrent-state rollback,
// continuous batching, bf16 / int8 / ternary weights). The per-channel gated delta
// scan and a whole KDA + NoPE-MLA model are checked against finite differences,
// mismatched configurations are refused, and a Kimi Linear model trains.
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
    c.vocab = 256; c.d_model = 32; c.max_seq = 128; c.norm_eps = 1e-5f; c.rope_base = 10000.0f;
    c.ssm_kda = true; c.ssm_head_dim = 8; c.ssm_state = 8; c.ssm_conv_bias = false;
    c.nope_interval = 1; c.moe_selection_bias = true;
    if (kind == "kimi_linear") {
        c.n_layer = 4; c.layer_mixers = "ggag"; c.layer_ffns = "feee"; c.d_ff = 48;
        c.n_head = 4; c.n_kv_head = 4; c.kv_lora_rank = 16; c.qk_nope_dim = 8; c.qk_rope_dim = 4; c.v_head_dim = 8;
        c.ssm_heads = 4; c.ssm_groups = 4; c.ssm_conv = 4;
        c.n_expert = 8; c.n_expert_used = 2; c.expert_ff = 16; c.shared_ff = 16; c.moe_sigmoid = true;
        c.moe_norm_topk = true; c.moe_route_scale = 2.446f; c.moe_n_group = 2; c.moe_topk_group = 1;
    } else {                                                        // kimi_linear_softmax
        c.n_layer = 5; c.layer_mixers = "gagga"; c.layer_ffns = "ffefe"; c.d_ff = 40;
        c.n_head = 2; c.n_kv_head = 2; c.kv_lora_rank = 12; c.qk_nope_dim = 6; c.qk_rope_dim = 4; c.v_head_dim = 10;
        c.ssm_heads = 3; c.ssm_groups = 3; c.ssm_conv = 3;
        c.n_expert = 6; c.n_expert_used = 3; c.expert_ff = 12; c.shared_ff = 24; c.moe_sigmoid = false;
        c.moe_norm_topk = false; c.moe_route_scale = 1.5f; c.tie_embeddings = true;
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

static void checkDecode(GPT& g, const std::string& what, int V, bool bf16Exact = true) {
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
    if (bf16Exact) {
        CHECK(g.generate_cached(prompt, 6) == expect, what + " bf16 decode");
    } else {                                   // random weights: near-tied logits may flip under bf16
        g.set_batched_prefill(false);
        const auto seq = g.generate_cached(prompt, 6);
        g.set_batched_prefill(true);
        CHECK(g.generate_cached(prompt, 6) == seq, what + " bf16: batched prefill == sequential");
    }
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

        checkDecode(g, what, V);
    };
    { GPT g(cfg, 1); check(kind + " safetensors", load_llama_safetensors(g, dir + "/model.safetensors"), g); }
    { GPT g(cfg, 1); check(kind + " safetensors (hybrid entry)", load_hybrid_safetensors(g, dir + "/model.safetensors"), g); }
    const bool gguf = kind == "kimi_linear";
    if (gguf) {
        Config gc;
        std::string err;
        const bool ok = hybrid_config_from_gguf(dir + "/model.gguf", 128, gc, &err);
        CHECK(ok, kind + " config from GGUF: " + err);
        if (ok) {
            CHECK(gc.n_layer == cfg.n_layer && gc.layer_mixers == cfg.layer_mixers && gc.layer_ffns == cfg.layer_ffns &&
                  gc.vocab == cfg.vocab && gc.d_model == cfg.d_model && gc.tie_embeddings == cfg.tie_embeddings &&
                  gc.norm_eps == cfg.norm_eps && gc.d_ff == cfg.d_ff, kind + " GGUF layer schedule");
            CHECK(gc.n_head == cfg.n_head && gc.kv_lora_rank == cfg.kv_lora_rank && gc.qk_nope_dim == cfg.qk_nope_dim &&
                  gc.qk_rope_dim == cfg.qk_rope_dim && gc.v_head_dim == cfg.v_head_dim && gc.q_lora_rank == 0 &&
                  gc.nope_interval == 1, kind + " GGUF NoPE latent attention");
            CHECK(gc.ssm_kda && gc.ssm_heads == cfg.ssm_heads && gc.ssm_head_dim == cfg.ssm_head_dim &&
                  gc.ssm_state == cfg.ssm_state && gc.ssm_groups == cfg.ssm_groups && gc.ssm_conv == cfg.ssm_conv &&
                  !gc.ssm_conv_bias, kind + " GGUF KDA geometry");
            CHECK(gc.n_expert == cfg.n_expert && gc.n_expert_used == cfg.n_expert_used && gc.expert_ff == cfg.expert_ff &&
                  gc.shared_ff == cfg.shared_ff && gc.moe_sigmoid && gc.moe_selection_bias && gc.moe_norm_topk &&
                  std::fabs(gc.moe_route_scale - cfg.moe_route_scale) < 1e-6f && gc.moe_n_group == cfg.moe_n_group &&
                  gc.moe_topk_group == cfg.moe_topk_group, kind + " GGUF routing");
            GPT g(gc, 1);
            check(kind + " gguf", load_gguf_llama(g, dir + "/model.gguf"), g);
            GPT h(gc, 1);
            CHECK(load_gguf_hybrid(h, dir + "/model.gguf"), kind + " gguf through the hybrid entry point");
            GPT m(gc, 1);
            CHECK(load_gguf_kimi_linear(m, dir + "/model.gguf"), kind + " gguf through the Kimi entry point");
            Config used = gc; used.n_expert_used = 3;
            GPT u(used, 1);
            CHECK(!load_gguf_kimi_linear(u, dir + "/model.gguf"), kind + ": GGUF expert_used_count must match");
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
    {
        GPT g(cfg, 1), h(cfg, 9);
        CHECK(load_llama_safetensors(g, dir + "/model.safetensors"), kind + " reload for checkpoint");
        const std::string ck = "kimi_roundtrip_" + kind + ".safetensors";
        CHECK(save_checkpoint(g, ck) && load_checkpoint(h, ck), kind + " checkpoint save/load");
        const auto a = g.forward(kIds), b = h.forward(kIds);
        CHECK(a->data == b->data, kind + " checkpoint round trip is exact");
        std::remove(ck.c_str());
    }
    auto refuses = [&](Config bad, const std::string& what) {
        GPT gb(bad, 1);
        CHECK(!load_llama_safetensors(gb, dir + "/model.safetensors"), what);
    };
    Config sched = cfg; std::swap(sched.layer_mixers[0], sched.layer_mixers[cfg.layer_mixers.find('a')]);
    refuses(sched, kind + ": the KDA / attention layer schedule must match");
    Config ffn = cfg; ffn.layer_ffns[0] = 'e';
    refuses(ffn, kind + ": the dense / MoE layer schedule must match");
    Config heads = cfg; heads.ssm_heads = heads.ssm_groups = cfg.ssm_heads + 1;
    refuses(heads, kind + ": the KDA head count must match");
    Config shared = cfg; shared.shared_ff = 0;
    refuses(shared, kind + ": the shared expert must be configured");
    Config bias = cfg; bias.moe_selection_bias = false;
    refuses(bias, kind + ": the router selection bias must be configured");
    Config rope = cfg; rope.nope_interval = 0;
    refuses(rope, kind + ": Kimi latent attention has no RoPE");
}

// The same inference-path agreement on randomly initialized models of both
// shapes (independent of the fixtures).
static void randomModels() {
    for (const char* kind : {"kimi_linear", "kimi_linear_softmax"}) {
        GPT g(configFor(kind), 11);
        checkDecode(g, std::string(kind) + " (random init)", 256, /*bf16Exact=*/false);
    }
}

static void invalidConfigs() {
    auto throws = [](Config c) { try { GPT g(c, 1); } catch (const std::invalid_argument&) { return true; } return false; };
    Config base = configFor("kimi_linear");
    Config grp = base; grp.ssm_groups = 2;
    CHECK(throws(grp), "ssm_kda needs one key head per value head");
    Config st = base; st.ssm_state = 4;
    CHECK(throws(st), "ssm_kda needs ssm_state == ssm_head_dim");
    Config cb = base; cb.ssm_conv_bias = true;
    CHECK(throws(cb), "ssm_kda has no convolution bias");
    Config noG = base; noG.layer_mixers = "aaaa";
    CHECK(throws(noG), "ssm_kda needs 'g' layers");
    Config chunk = base; chunk.attn_chunk = 4;
    CHECK(throws(chunk), "latent attention is not combined with chunked attention");
    Config ok = base; ok.nope_interval = 0;
    CHECK(!throws(ok), "RoPE latent attention in a hybrid schedule is accepted");
}

// The per-channel gated delta scan against finite differences, over a sequence
// longer than its 64-step checkpoint chunk, and the per-head form as a special case.
static void gradCheckScan() {
    const int T = 70, H = 2, G = 2, N = 4, P = 3;
    std::mt19937 rng(3);
    std::normal_distribution<float> nd(0.0f, 0.7f);
    auto rnd = [&](std::vector<int64_t> shape) {
        int64_t n = 1;
        for (auto s : shape) n *= s;
        std::vector<float> d((size_t)n);
        for (auto& x : d) x = nd(rng);
        return ag::make(shape, d, true);
    };
    ag::Var q = rnd({T, G * N}), k = rnd({T, G * N}), v = rnd({T, H * P}), a = rnd({T, H * N}), b = rnd({T, H});
    ag::Var dtb = rnd({H * N}), al = rnd({H});
    ag::Var w = rnd({T, H * P});
    for (auto& x : w->data) x *= 0.5f * (float)(T * H * P);   // mean(y·w) = Σ y·w/2
    auto lossOf = [&]() { return ag::mean(ag::mul(ag::gated_delta_scan(q, k, v, a, b, dtb, al, H, G), w)); };
    std::vector<ag::Var> ps = {q, k, v, a, b, dtb, al};
    for (auto& p : ps) std::fill(p->grad.begin(), p->grad.end(), 0.0f);
    ag::backward(lossOf());
    double worst = 0.0;
    for (auto& p : ps)
        for (size_t i = 0; i < p->data.size(); i += std::max<size_t>(1, p->data.size() / 25)) {
            const float keep = p->data[i], h = 1e-2f;
            p->data[i] = keep + h; const double up = lossOf()->data[0];
            p->data[i] = keep - h; const double dn = lossOf()->data[0];
            p->data[i] = keep;
            const double fd = (up - dn) / (2.0 * h);
            worst = std::max(worst, std::fabs(fd - p->grad[i]) / std::max(5e-2, std::fabs(fd)));
        }
    std::printf("per-channel gated delta scan gradient: worst rel err %.2e\n", worst);
    CHECK(worst < 2e-2, "per-channel gated delta scan gradients match finite differences");
    // Per-channel inputs that are equal across a head's channels reproduce the per-head scan.
    ag::Var aH = rnd({T, H}), dH = rnd({H});
    std::vector<float> aC((size_t)T * H * N), dC((size_t)H * N);
    for (int t = 0; t < T; ++t)
        for (int h = 0; h < H; ++h)
            for (int n = 0; n < N; ++n) aC[(size_t)(t * H * N + h * N + n)] = aH->data[(size_t)(t * H + h)];
    for (int h = 0; h < H; ++h)
        for (int n = 0; n < N; ++n) dC[(size_t)(h * N + n)] = dH->data[(size_t)h];
    const auto y1 = ag::gated_delta_scan(q, k, v, aH, b, dH, al, H, G);
    const auto y2 = ag::gated_delta_scan(q, k, v, ag::make({T, H * N}, aC), b, ag::make({H * N}, dC), al, H, G);
    double d = 0.0;
    for (size_t i = 0; i < y1->data.size(); ++i) d = std::max(d, (double)std::fabs(y1->data[i] - y2->data[i]));
    CHECK(d < 1e-6, "uniform per-channel decay == per-head decay");
}

// Backward through a whole Kimi Linear GPT: KDA layers, a NoPE latent-attention
// layer, dense and grouped-sigmoid MoE FFNs with a shared expert.
static void gradCheckModel() {
    Config c = configFor("kimi_linear");
    c.vocab = 23; c.d_model = 16; c.d_ff = 12; c.n_layer = 3; c.layer_mixers = "gag"; c.layer_ffns = "fee";
    c.n_head = 2; c.n_kv_head = 2; c.kv_lora_rank = 8; c.qk_nope_dim = 4; c.qk_rope_dim = 2; c.v_head_dim = 4;
    c.ssm_heads = 2; c.ssm_groups = 2; c.ssm_head_dim = 4; c.ssm_state = 4; c.ssm_conv = 3;
    c.n_expert = 4; c.n_expert_used = 2; c.expert_ff = 6; c.shared_ff = 6; c.moe_n_group = 2; c.moe_topk_group = 1;
    c.max_seq = 16;
    GPT g(c, 5);
    const std::vector<int> ids = {1, 4, 9, 2, 7, 3, 11, 5}, tgt = {4, 9, 2, 7, 3, 11, 5, 8};
    auto lossOf = [&]() { return ag::softmax_cross_entropy(g.forward(ids), tgt); };
    for (auto& p : g.parameters()) std::fill(p->grad.begin(), p->grad.end(), 0.0f);
    ag::backward(lossOf());
    double worst = 0.0;
    int checked = 0;
    for (auto& [name, p] : g.named_parameters()) {
        if (name.find("router_bias") != std::string::npos) continue;   // selection only: no gradient
        double gmax = 0.0;
        for (float gv : p->grad) gmax = std::max(gmax, (double)std::fabs(gv));
        for (size_t i = 0; i < p->data.size(); i += std::max<size_t>(1, p->data.size() / 3)) {
            // Central differences at h and h/2, Richardson-extrapolated: the KDA decay
            // (exp of exp of softplus) makes the O(h²) term large for some entries.
            const float keep = p->data[i];
            float* slot = &p->data[i];
            auto central = [&lossOf, slot, keep](float h) {
                *slot = keep + h; const double up = lossOf()->data[0];
                *slot = keep - h; const double dn = lossOf()->data[0];
                *slot = keep;
                return (up - dn) / (2.0 * h);
            };
            const double fd = (4.0 * central(1e-3f) - central(2e-3f)) / 3.0;
            const double err = std::fabs(fd - p->grad[i]) / std::max({1e-2, std::fabs(fd), 0.02 * gmax});
            if (err > worst) worst = err;
            ++checked;
        }
    }
    std::printf("Kimi Linear GPT gradient: %d entries, worst rel err %.2e\n", checked, worst);
    CHECK(worst < 5e-2, "Kimi Linear GPT gradients match finite differences");
}

static void trainSmoke() {
    Config c = configFor("kimi_linear");
    c.vocab = 16; c.d_model = 16; c.d_ff = 16; c.n_layer = 3; c.layer_mixers = "gag"; c.layer_ffns = "fef";
    c.n_head = 2; c.n_kv_head = 2; c.kv_lora_rank = 8; c.qk_nope_dim = 4; c.qk_rope_dim = 2; c.v_head_dim = 4;
    c.ssm_heads = 2; c.ssm_groups = 2; c.ssm_head_dim = 4; c.ssm_state = 4;
    c.n_expert = 4; c.n_expert_used = 2; c.expert_ff = 8; c.shared_ff = 8; c.moe_n_group = 1; c.moe_topk_group = 1;
    c.max_seq = 32;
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
    std::printf("Kimi Linear training loss %.3f -> %.3f\n", first, last);
    CHECK(last < 0.5f * first, "a Kimi Linear (KDA + NoPE latent attention + MoE) model trains");
}

int main(int argc, char** argv) {
    const std::string root = argc > 1 ? argv[1] : "tests/data/kimi_linear_tiny";
    for (const char* kind : {"kimi_linear", "kimi_linear_softmax"}) checkKind(root, kind);
    randomModels();
    invalidConfigs();
    gradCheckScan();
    gradCheckModel();
    trainSmoke();
    if (g_fail) { std::printf("%d check(s) FAILED\n", g_fail); return 1; }
    std::printf("kimi linear loader: all checks passed\n");
    return 0;
}
