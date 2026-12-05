// Shared-weight recurrent depth (Config::recur_start / recur_layers / recur_steps):
//  * a model whose block runs S passes equals the unrolled model holding S copies
//    of the block's weights — training forward, cached greedy decoding and
//    BatchDecoder, for plain attention, GQA with biases and latent attention;
//  * the shared weights receive the sum of every pass's gradient (finite
//    differences) and training reduces the loss;
//  * decode-time depth: a different pass count per token, and early exit by a
//    relative-change tolerance, which is consistent across prefill chunking,
//    concurrent batching, int8/int4 KV caches and MTP draft-and-verify, and
//    spends fewer passes than the fixed depth;
//  * invalid layouts and combinations are refused.
#undef NDEBUG

#include "vgre/xla/autograd.h"
#include "vgre/xla/model.h"
#include "vgre/xla/optim.h"

#include <cmath>
#include <cstdio>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

using vgre::xla::model::BatchDecoder;
using vgre::xla::model::Config;
using vgre::xla::model::GPT;
using vgre::xla::model::Var;
namespace ag = vgre::xla::autograd;

static int g_fail = 0;
#define CHECK(cond, msg)                                                              \
    do {                                                                              \
        if (!(cond)) { std::printf("FAIL: %s (line %d)\n", std::string(msg).c_str(), __LINE__); ++g_fail; } \
        else std::printf("ok: %s\n", std::string(msg).c_str());                       \
    } while (0)

// The unrolled twin of a recurrent model: layer list with the block repeated.
static Config unrolledConfig(const Config& c) {
    Config u = c;
    u.n_layer = c.n_layer + (c.recur_steps - 1) * c.recur_layers;
    u.recur_layers = 0; u.recur_start = 0; u.recur_steps = 1;
    return u;
}
static void copyToUnrolled(GPT& rec, GPT& unr) {
    const Config& c = rec.config();
    std::map<std::string, Var> src;
    for (auto& [n, v] : rec.named_parameters()) src[n] = v;
    auto srcLayer = [&](int u) {      // unrolled layer → recurrent layer
        const int s0 = c.recur_start, R = c.recur_layers, S = c.recur_steps;
        if (u < s0) return u;
        if (u < s0 + R * S) return s0 + (u - s0) % R;
        return u - (S - 1) * R;
    };
    for (auto& [n, v] : unr.named_parameters()) {
        std::string from = n;
        if (n.rfind("layers.", 0) == 0) {
            const size_t dot = n.find('.', 7);
            const int u = std::stoi(n.substr(7, dot - 7));
            from = "layers." + std::to_string(srcLayer(u)) + n.substr(dot);
        }
        auto it = src.find(from);
        if (it == src.end()) throw std::runtime_error("no source for " + n);
        v->data = it->second->data;
    }
}

static std::vector<int> batchRun(GPT& g, const std::vector<std::vector<int>>& prompts, int n_new,
                                 const GPT::SampleConfig& sc, int maxPrefill, int which,
                                 GPT::DepthStats* st = nullptr) {
    BatchDecoder bd(g, maxPrefill);
    std::vector<int> ids;
    for (const auto& p : prompts) ids.push_back(bd.add(p, n_new, sc));
    std::vector<int> out = prompts[(size_t)which];
    for (int step = 0; step < 1000 && bd.active(); ++step)
        for (const auto& e : bd.step()) if (e.id == ids[(size_t)which] && e.token >= 0) out.push_back(e.token);
    if (st) *st = bd.depth_stats();
    return out;
}

static float maxDiff(const Var& a, const Var& b) {
    float m = 0.0f;
    for (size_t i = 0; i < a->data.size(); ++i) m = std::max(m, std::fabs(a->data[i] - b->data[i]));
    return m;
}

int main() {
    const std::vector<int> prompt = {3, 17, 5, 9, 22, 1, 14};

    // ── Equivalence with the unrolled model, three attention layouts ──
    for (int variant = 0; variant < 3; ++variant) {
        Config c; c.vocab = 40; c.n_layer = 4; c.d_model = 32; c.n_head = 4; c.d_ff = 48; c.max_seq = 40;
        c.recur_start = 1; c.recur_layers = 2; c.recur_steps = 3;
        std::string tag = "plain";
        if (variant == 1) { c.n_kv_head = 2; c.attn_bias = true; c.qk_norm = true; tag = "GQA+bias+QK-norm"; }
        if (variant == 2) {
            c.kv_lora_rank = 16; c.qk_nope_dim = 8; c.qk_rope_dim = 4; c.v_head_dim = 8; c.q_lora_rank = 12;
            tag = "latent attention";
        }
        GPT rec(c, 7);
        GPT unr(unrolledConfig(c), 99);
        copyToUnrolled(rec, unr);
        CHECK(maxDiff(rec.forward(prompt), unr.forward(prompt)) == 0.0f,
              tag + ": training forward equals the unrolled model");
        const std::vector<int> want = unr.generate_cached(prompt, 12);
        CHECK(rec.generate_cached(prompt, 12) == want, tag + ": cached greedy decoding equals the unrolled model");
        CHECK(rec.last_depth_stats().passes == rec.last_depth_stats().rows * 3,
              tag + ": every row runs recur_steps passes");
        CHECK(batchRun(rec, {prompt, {2, 8}}, 12, {}, 3, 0) == want,
              tag + ": BatchDecoder with chunked prefill equals the unrolled model");
        // Test-time depth: 2 passes == the unrolled model with 2 copies.
        Config c2 = c; c2.recur_steps = 2;
        GPT unr2(unrolledConfig(c2), 5);
        GPT tmp(c2, 7);
        copyToUnrolled(tmp, unr2);
        // tmp has identical weights to rec (same seed, same shapes).
        GPT::SampleConfig two; two.recur_steps = 2;
        CHECK(rec.generate_cached(prompt, 10, two) == unr2.generate_cached(prompt, 10),
              tag + ": decode-time recur_steps=2 equals two unrolled passes");
    }

    // ── Gradients: the shared block sums every pass's gradient ──
    {
        Config c; c.vocab = 20; c.n_layer = 3; c.d_model = 16; c.n_head = 2; c.d_ff = 24; c.max_seq = 16;
        c.recur_start = 1; c.recur_layers = 1; c.recur_steps = 3;
        GPT g(c, 3);
        const std::vector<int> ids = {1, 4, 7, 2, 9, 3}, tgt = {4, 7, 2, 9, 3, 5};
        Var loss = vgre::xla::model::lm_loss(g, ids, tgt);
        ag::backward(loss);
        Var w;
        for (auto& [n, v] : g.named_parameters()) if (n == "layers.1.Wq") w = v;
        size_t idx = 0;
        for (size_t i = 0; i < w->grad.size(); ++i) if (std::fabs(w->grad[i]) > std::fabs(w->grad[idx])) idx = i;
        const float orig = w->data[idx], h = 1e-3f;
        w->data[idx] = orig + h; const float lp = vgre::xla::model::lm_loss(g, ids, tgt)->data[0];
        w->data[idx] = orig - h; const float lm = vgre::xla::model::lm_loss(g, ids, tgt)->data[0];
        w->data[idx] = orig;
        const float num = (lp - lm) / (2 * h), ana = w->grad[idx];
        CHECK(std::fabs(num - ana) <= 2e-3f + 2e-2f * std::fabs(num),
              "shared block weight gradient matches finite differences (" + std::to_string(ana) + " vs " +
                  std::to_string(num) + ")");

        // Training with a randomized pass count reduces the loss.
        vgre::xla::optim::AdamW opt(g.parameters(), 1e-2f);
        const std::vector<int> seq = {1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4, 5, 6, 7, 8};
        const std::vector<int> in(seq.begin(), seq.end() - 1), nx(seq.begin() + 1, seq.end());
        const float first = vgre::xla::model::lm_loss(g, in, nx)->data[0];
        float last = first;
        for (int it = 0; it < 60; ++it) {
            g.set_recur_steps(1 + it % 3);
            opt.zero_grad();
            Var l = vgre::xla::model::lm_loss(g, in, nx);
            ag::backward(l);
            opt.step();
        }
        g.set_recur_steps(3);
        last = vgre::xla::model::lm_loss(g, in, nx)->data[0];
        CHECK(last < 0.5f * first, "training the recurrent model reduces the loss (" + std::to_string(first) +
                                       " → " + std::to_string(last) + ")");
    }

    // ── Early exit: consistent everywhere and cheaper than the fixed depth ──
    {
        Config c; c.vocab = 40; c.n_layer = 4; c.d_model = 32; c.n_head = 4; c.d_ff = 48; c.max_seq = 48;
        c.recur_start = 1; c.recur_layers = 2; c.recur_steps = 6; c.mtp_layers = 1;
        GPT g(c, 11);
        // Pick a tolerance between the smallest and largest relative pass changes
        // so that rows stop at different depths.
        GPT::SampleConfig fixed;
        const std::vector<int> fixedOut = g.generate_cached(prompt, 16, fixed);
        float tol = 0.0f;
        long long fullPasses = g.last_depth_stats().passes;
        // (a pass total that is not a multiple of the row count proves mixed depths).
        for (float t = 0.8f; t > 0.005f && tol == 0.0f; t *= 0.85f) {
            GPT::SampleConfig sc; sc.recur_exit_tol = t;
            g.generate_cached(prompt, 16, sc);
            const auto st = g.last_depth_stats();
            if (st.passes < fullPasses && st.passes % st.rows != 0) tol = t;
        }
        CHECK(tol > 0.0f, "some tolerance makes rows stop at different depths");
        GPT::SampleConfig ex; ex.recur_exit_tol = tol;
        const std::vector<int> want = g.generate_cached(prompt, 16, ex);
        const auto st = g.last_depth_stats();
        std::printf("   early exit tol %.3g: %lld rows, %lld passes (fixed depth: %lld)\n", tol, st.rows, st.passes,
                    fullPasses);
        CHECK(st.passes < fullPasses, "early exit spends fewer block passes than the fixed depth");
        CHECK(batchRun(g, {prompt}, 16, ex, 1, 0) == want, "early exit: token-by-token prefill gives the same output");
        CHECK(batchRun(g, {{5, 6, 7, 8, 9}, prompt, {1}}, 16, ex, 4, 1) == want,
              "early exit: concurrent sequences and chunked prefill give the same output");
        GPT::SampleConfig mtp = ex; mtp.mtp_draft = 3;
        CHECK(g.generate_cached(prompt, 16, mtp) == want, "early exit: MTP draft-and-verify gives the same output");
        CHECK(g.last_spec_stats().verify_steps > 0, "MTP verification ran on the recurrent model");
        GPT::SampleConfig huge; huge.recur_exit_tol = 1e9f;
        g.generate_cached(prompt, 8, huge);
        CHECK(g.last_depth_stats().passes == g.last_depth_stats().rows,
              "an unreachable-to-miss tolerance stops every row after one pass");
        Config one = c; one.recur_steps = 1;
        GPT g1(one, 11);
        CHECK(g.generate_cached(prompt, 8, huge) == g1.generate_cached(prompt, 8),
              "one pass per row equals the one-pass model");
        // Quantized KV caches carry the early-exit slot copies too.
        for (int mode = 0; mode < 2; ++mode) {
            if (mode == 0) g.set_int8_kv_cache(true); else g.set_int4_kv_cache(true);
            const std::vector<int> q = g.generate_cached(prompt, 12, ex);
            CHECK(batchRun(g, {prompt, {4, 4}}, 12, ex, 2, 0) == q,
                  std::string(mode ? "int4" : "int8") + " KV: early exit is consistent across batching");
        }
        g.set_int8_kv_cache(false); g.set_int4_kv_cache(false);
        g.set_bf16_inference(true);
        const std::vector<int> b = g.generate_cached(prompt, 12, ex);
        CHECK(batchRun(g, {prompt}, 12, ex, 1, 0) == b, "bf16 weights: early exit is consistent across prefill");
        g.set_bf16_inference(false);
        CHECK(fixedOut.size() == prompt.size() + 16, "fixed-depth generation produced every token");
    }

    // ── Refused layouts ──
    {
        auto throws = [](const Config& c) {
            try { GPT g(c, 1); } catch (const std::invalid_argument&) { return true; }
            return false;
        };
        Config c; c.vocab = 20; c.n_layer = 3; c.d_model = 16; c.n_head = 2; c.max_seq = 16;
        Config bad = c; bad.recur_layers = 2; bad.recur_start = 2;
        CHECK(throws(bad), "a block past the last layer is refused");
        bad = c; bad.recur_layers = 1; bad.recur_steps = 0;
        CHECK(throws(bad), "zero passes are refused");
        bad = c; bad.recur_layers = 1; bad.recur_start = 1; bad.layer_mixers = "ama";
        bad.ssm_heads = 4; bad.ssm_head_dim = 8; bad.ssm_state = 8;
        CHECK(throws(bad), "a recurrent-state layer inside the block is refused");
        Config ok = c; ok.recur_layers = 1; ok.recur_start = 1; ok.recur_steps = 2;
        GPT g(ok, 1);
        bool refused = false;
        try { g.generate_cached({1, 2}, 4, {}, 3); } catch (const std::invalid_argument&) { refused = true; }
        CHECK(refused, "prompt-lookup speculation is refused on a recurrent-depth model");
        GPT plain(c, 1);
        GPT::SampleConfig sc; sc.recur_steps = 2;
        refused = false;
        try { plain.generate_cached({1, 2}, 4, sc); } catch (const std::invalid_argument&) { refused = true; }
        CHECK(refused, "recur_steps on a model without a block is refused");
    }

    if (g_fail == 0) std::printf("PASS: recurrent depth\n");
    return g_fail == 0 ? 0 : 1;
}
