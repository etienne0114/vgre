// Continuous batching (BatchDecoder) must produce, for every request, exactly
// the tokens GPT::generate_cached produces for it alone — across weight modes
// (fp32, bf16, int8, ternary), KV-cache modes (fp32, int8, int4), tied/untied
// heads, grouped-query attention and Q/K/V biases; with greedy, top-k/top-p and
// repetition-penalty sampling; with requests joining mid-flight, prompts longer
// than the per-step prefill budget (chunked prefill), stop tokens, cancellation
// and the degenerate requests generate_cached returns unchanged.
#undef NDEBUG

#include "vgre/xla/model.h"

#include <cstdio>
#include <map>
#include <random>
#include <string>
#include <vector>

using vgre::xla::model::BatchDecoder;
using vgre::xla::model::Config;
using vgre::xla::model::GPT;

static int g_fail = 0;
#define CHECK(cond, msg)                                                              \
    do {                                                                              \
        if (!(cond)) { std::printf("FAIL: %s (line %d)\n", std::string(msg).c_str(), __LINE__); ++g_fail; } \
    } while (0)

struct Req {
    std::vector<int> prompt;
    int n_new;
    GPT::SampleConfig sc;
    std::vector<int> stop;
    int joinStep;   // step index at which it is added
};

static std::vector<int> reference(GPT& g, const Req& r) {
    GPT::SampleConfig sc = r.sc;
    std::vector<int> stop = r.stop;
    sc.on_token = [stop](int t) {
        for (int s : stop) if (s == t) return false;
        return true;
    };
    std::vector<int> out = g.generate_cached(r.prompt, r.n_new, sc);
    return std::vector<int>(out.begin() + (long)r.prompt.size(), out.end());
}

static void runMode(const char* tag, GPT& g, const std::vector<Req>& reqs, int prefillBudget) {
    BatchDecoder bd(g, prefillBudget);
    std::map<int, int> idToReq;
    std::map<int, std::vector<int>> got;
    std::map<int, bool> finished;
    int maxBatch = 0;
    for (int step = 0; step < 400; ++step) {
        for (size_t i = 0; i < reqs.size(); ++i)
            if (reqs[i].joinStep == step) idToReq[bd.add(reqs[i].prompt, reqs[i].n_new, reqs[i].sc, reqs[i].stop)] = (int)i;
        if (bd.active() == 0 && step > 8) break;
        maxBatch = std::max(maxBatch, bd.active());
        for (const auto& e : bd.step()) {
            CHECK(!finished[e.id], std::string(tag) + ": no events after a sequence finished");
            if (e.token >= 0) got[e.id].push_back(e.token);
            if (e.finished) finished[e.id] = true;
        }
    }
    int bad = 0;
    for (const auto& kv : idToReq) {
        const Req& r = reqs[(size_t)kv.second];
        const std::vector<int> want = reference(g, r);
        CHECK(finished[kv.first], std::string(tag) + ": every request finishes");
        if (got[kv.first] != want) {
            ++bad;
            std::printf("  [%s] request %d: batched %zu tokens vs alone %zu\n", tag, kv.second,
                        got[kv.first].size(), want.size());
        }
    }
    std::printf("%-22s %zu requests, max concurrent %d, %d mismatches\n", tag, idToReq.size(), maxBatch, bad);
    CHECK(bad == 0, std::string(tag) + ": batched tokens == generate_cached tokens");
}

int main() {
    std::mt19937 rng(11);
    std::uniform_int_distribution<int> tok(0, 95);
    auto prompt = [&](int n) { std::vector<int> p(n); for (auto& t : p) t = tok(rng); return p; };

    std::vector<Req> reqs;
    GPT::SampleConfig greedy;
    GPT::SampleConfig topk; topk.temperature = 0.8f; topk.top_k = 12; topk.seed = 7;
    GPT::SampleConfig nucleus; nucleus.temperature = 1.1f; nucleus.top_p = 0.9f; nucleus.repetition_penalty = 1.3f; nucleus.seed = 99;
    reqs.push_back({prompt(5), 20, greedy, {}, 0});
    reqs.push_back({prompt(1), 15, topk, {}, 0});
    reqs.push_back({prompt(37), 12, nucleus, {}, 0});    // longer than the prefill budget below
    reqs.push_back({prompt(9), 25, greedy, {}, 3});      // joins mid-flight
    reqs.push_back({prompt(14), 18, topk, {}, 5});
    reqs.push_back({prompt(3), 0, greedy, {}, 2});       // n_new = 0 → finishes with no token
    reqs.push_back({prompt(60), 30, greedy, {}, 6});     // runs into max_seq (64)
    reqs.push_back({prompt(6), 20, greedy, {}, 1});      // gets a stop token per mode below

    struct Mode { const char* tag; Config cfg; int weights; int kv; };   // weights: 0 fp32 1 bf16 2 int8 3 ternary; kv: 0 fp32 1 int8 2 int4
    std::vector<Mode> modes;
    Config base; base.vocab = 96; base.n_layer = 2; base.d_model = 32; base.n_head = 4; base.max_seq = 64;
    modes.push_back({"fp32", base, 0, 0});
    Config tied = base; tied.tie_embeddings = true;
    modes.push_back({"fp32 tied", tied, 0, 0});
    Config gqa = base; gqa.n_kv_head = 2; gqa.attn_bias = true;
    modes.push_back({"fp32 gqa+bias", gqa, 0, 0});
    modes.push_back({"bf16", base, 1, 0});
    modes.push_back({"bf16 tied", tied, 1, 0});
    modes.push_back({"int8", base, 2, 0});
    modes.push_back({"int8 tied", tied, 2, 0});
    Config sub = tied; sub.sub_norm = true;
    modes.push_back({"ternary subln tied", sub, 3, 0});
    modes.push_back({"ternary", base, 3, 0});
    modes.push_back({"fp32 kv-int8", base, 0, 1});
    modes.push_back({"fp32 kv-int4", gqa, 0, 2});

    for (const Mode& md : modes) {
        GPT g(md.cfg, 1234);
        if (md.weights == 1) g.set_bf16_inference(true);
        if (md.weights == 2) g.set_int8_inference(true);
        if (md.weights == 3) g.set_ternary_inference(true);
        if (md.kv == 1) g.set_int8_kv_cache(true);
        if (md.kv == 2) g.set_int4_kv_cache(true);
        std::vector<Req> rs = reqs;
        // stop token = the 3rd greedy token of the stop request, alone.
        std::vector<int> alone = reference(g, rs.back());
        if (alone.size() >= 3) rs.back().stop = {alone[2]};
        runMode(md.tag, g, rs, 16);
    }

    {   // cancellation: a cancelled request produces no further events; others are unaffected
        Config c = base;
        GPT g(c, 5);
        BatchDecoder bd(g, 64);
        const int a = bd.add(reqs[0].prompt, 20, greedy);
        const int b = bd.add(reqs[3].prompt, 20, greedy);
        std::vector<int> gotB;
        for (int s = 0; s < 3; ++s)
            for (const auto& e : bd.step()) if (e.id == b && e.token >= 0) gotB.push_back(e.token);
        bd.cancel(a);
        CHECK(bd.active() == 1, "cancel removes the sequence");
        for (int s = 0; s < 40 && bd.active(); ++s)
            for (const auto& e : bd.step()) {
                CHECK(e.id != a, "no events for a cancelled sequence");
                if (e.id == b && e.token >= 0) gotB.push_back(e.token);
            }
        Req rb = reqs[3]; rb.n_new = 20;
        CHECK(gotB == reference(g, rb), "the remaining sequence is unaffected by the cancellation");
    }

    {   // native MTP drafts are verified against the trunk and remain greedy-lossless
        Config c; c.vocab = 32; c.n_layer = 2; c.d_model = 16; c.n_head = 4;
        c.d_ff = 32; c.max_seq = 24; c.mtp_layers = 2;
        GPT g(c, 29);
        const std::vector<int> p = {1, 7, 3, 11};
        const std::vector<int> want = vgre::xla::model::generate(g, p, 12, 0.0f);
        const std::vector<int> ordinary = g.generate_cached(p, 12);
        GPT::SampleConfig mtp; mtp.mtp_draft = 2;
        std::vector<float> draftLogits;
        const std::vector<int> rawDraft = g.mtp_draft(p, 2, &draftLogits);
        CHECK(rawDraft.size() == 2 && draftLogits.size() == rawDraft.size() * (size_t)c.vocab,
              "public GPT::mtp_draft returns every draft's vocabulary logits");
        for (size_t i = 0; i < rawDraft.size(); ++i) {
            size_t best = 0;
            for (size_t v = 1; v < (size_t)c.vocab; ++v)
                if (draftLogits[i * (size_t)c.vocab + v] > draftLogits[i * (size_t)c.vocab + best]) best = v;
            CHECK(rawDraft[i] == (int)best, "GPT::mtp_draft token is the argmax of its returned logits");
        }
        const std::vector<int> drafted = g.generate_cached(p, 12, mtp);
        CHECK(ordinary == want, "ordinary cached greedy generation matches full-forward generation");
        CHECK(drafted == want, "MTP draft-and-verify is token-identical to greedy generation");
        const GPT::SpecStats stats = g.last_spec_stats();
        CHECK(stats.drafted > 0 && stats.verify_steps > 0,
              "MTP generation actually drafts and verifies candidates");

        BatchDecoder bd(g, 32);
        const int id = bd.add(p, 12, mtp);
        std::vector<int> batched;
        for (int step = 0; step < 100 && bd.active(); ++step)
            for (const auto& e : bd.step()) if (e.id == id && e.token >= 0) batched.push_back(e.token);
        CHECK(batched == std::vector<int>(want.begin() + (long)p.size(), want.end()),
              "BatchDecoder MTP output matches full-forward greedy generation");
        CHECK(bd.spec_stats().drafted > 0 && bd.spec_stats().verify_steps > 0,
              "BatchDecoder MTP path actually drafts and verifies candidates");

        Config oneMtp = c; oneMtp.mtp_layers = 1;
        GPT g1(oneMtp, 31);
        GPT::SampleConfig repeated; repeated.mtp_draft = 4;  // reuse the one native MTP module
        CHECK(g1.generate_cached(p, 12, repeated) == vgre::xla::model::generate(g1, p, 12, 0.0f),
              "a single MTP module can draft multiple tokens with exact greedy verification");
    }

    if (g_fail == 0) std::printf("PASS: continuous batching == per-request generation\n");
    return g_fail == 0 ? 0 : 1;
}
