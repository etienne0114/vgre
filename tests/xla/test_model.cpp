// VGRE-LM: a real multi-layer Llama-style GPT, trained end-to-end and used to
// generate. A small config is trained with AdamW to memorize a fixed sequence;
// greedy generation must then reproduce it exactly — proving the assembled
// model (embedding + N×[RMSNorm, RoPE, causal attention, SwiGLU, residuals] +
// output proj) both learns and runs. Also checks the parameter count of the
// ~100M target config (the identical code path, only larger).

#include "vgre/xla/model.h"
#include "vgre/xla/optim.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <exception>
#include <vector>

using namespace vgre::xla;
using vgre::xla::model::Config;
using vgre::xla::model::GPT;
using vgre::xla::optim::AdamW;
using vgre::xla::optim::clip_grad_norm;

static int g_fail = 0;

int main() {
    // Native MTP contributes differentiable auxiliary losses to training.
    {
        Config mc; mc.vocab = 24; mc.n_layer = 2; mc.d_model = 16; mc.n_head = 4;
        mc.d_ff = 32; mc.max_seq = 16; mc.mtp_layers = 2; mc.mtp_loss_weight = 0.5f;
        GPT mg(mc, 13);
        const std::vector<int> mi = {1, 4, 7, 2, 9, 3, 5, 8};
        const std::vector<int> mt = {4, 7, 2, 9, 3, 5, 8, 6};
        autograd::Var ml = model::lm_loss(mg, mi, mt);
        if (!std::isfinite(ml->data[0])) { std::printf("[FAIL] native MTP loss is finite\n"); ++g_fail; }
        autograd::backward(ml);
        bool mtpGrad = false;
        autograd::Var ehProj;
        size_t ehIndex = 0;
        float ehMagnitude = 0.0f;
        for (const auto& named : mg.named_parameters()) {
            if (named.first.rfind("mtp.", 0) != 0) continue;
            for (float grad : named.second->grad) mtpGrad |= std::abs(grad) > 0.0f;
            if (named.first == "mtp.0.eh_proj") {
                ehProj = named.second;
                for (size_t i = 0; i < ehProj->grad.size(); ++i) {
                    const float magnitude = std::abs(ehProj->grad[i]);
                    if (magnitude > ehMagnitude) { ehMagnitude = magnitude; ehIndex = i; }
                }
            }
        }
        if (mtpGrad) std::printf("[PASS] native MTP modules receive training gradients\n");
        else { std::printf("[FAIL] native MTP modules receive training gradients\n"); ++g_fail; }
        if (ehProj && ehMagnitude > 0.0f) {
            const float original = ehProj->data[ehIndex], delta = 1e-3f;
            ehProj->data[ehIndex] = original + delta;
            const float plus = model::lm_loss(mg, mi, mt)->data[0];
            ehProj->data[ehIndex] = original - delta;
            const float minus = model::lm_loss(mg, mi, mt)->data[0];
            ehProj->data[ehIndex] = original;
            const float numeric = (plus - minus) / (2.0f * delta);
            const float analytic = ehProj->grad[ehIndex];
            const float tolerance = 2e-3f + 2e-2f * std::max(std::abs(numeric), std::abs(analytic));
            if (std::abs(numeric - analytic) <= tolerance)
                std::printf("[PASS] native MTP projection gradient matches finite differences\n");
            else { std::printf("[FAIL] native MTP projection finite difference (%.6g vs %.6g)\n", analytic, numeric); ++g_fail; }
        } else { std::printf("[FAIL] native MTP projection gradient is nonzero\n"); ++g_fail; }
    }

    // ── Small model: memorize then regenerate a fixed sequence ───────────────
    Config cfg;
    cfg.vocab = 24; cfg.n_layer = 2; cfg.d_model = 64; cfg.n_head = 4;
    cfg.d_ff = 128; cfg.max_seq = 24;
    GPT gpt(cfg, /*seed=*/7);
    std::printf("small model params = %lld\n", (long long)gpt.num_parameters());

    const auto rejects = [](const auto& fn) {
        try { fn(); }
        catch (const std::exception&) { return true; }
        return false;
    };
    if (rejects([&] { (void)gpt.forward({}); }))
        std::printf("[PASS] empty model input rejected\n");
    else { std::printf("[FAIL] empty model input accepted\n"); ++g_fail; }
    if (rejects([&] { (void)gpt.forward({-1}); }) &&
        rejects([&] { (void)gpt.forward({cfg.vocab}); }))
        std::printf("[PASS] out-of-vocabulary model inputs rejected\n");
    else { std::printf("[FAIL] out-of-vocabulary model input accepted\n"); ++g_fail; }
    if (rejects([&] { (void)gpt.forward(std::vector<int>(cfg.max_seq + 1, 0)); }))
        std::printf("[PASS] overlong model input rejected\n");
    else { std::printf("[FAIL] overlong model input accepted\n"); ++g_fail; }
    if (rejects([&] { (void)gpt.generate_cached({0}, -1); }) &&
        rejects([&] { (void)gpt.generate_cached(std::vector<int>(cfg.max_seq + 1, 0), 1); }) &&
        rejects([&] { (void)gpt.generate_cached({cfg.vocab}, 1); }))
        std::printf("[PASS] invalid cached-generation bounds rejected\n");
    else { std::printf("[FAIL] invalid cached-generation bounds accepted\n"); ++g_fail; }
    GPT::SampleConfig invalidSampling;
    invalidSampling.top_p = 1.1f;
    if (rejects([&] { (void)gpt.generate_cached({0}, 1, invalidSampling); }))
        std::printf("[PASS] invalid sampler configuration rejected\n");
    else { std::printf("[FAIL] invalid sampler configuration accepted\n"); ++g_fail; }
    const std::vector<int> fullPrompt(cfg.max_seq, 0);
    if (gpt.generate_cached(fullPrompt, 1) == fullPrompt)
        std::printf("[PASS] generation stops safely at max_seq\n");
    else { std::printf("[FAIL] max_seq generation cap\n"); ++g_fail; }

    const int T = 20;
    std::vector<int> seq(T + 1);
    for (int i = 0; i <= T; ++i) seq[i] = (i * 5 + 2) % cfg.vocab;  // fixed pattern
    std::vector<int> ids(seq.begin(), seq.end() - 1);
    std::vector<int> tgt(seq.begin() + 1, seq.end());

    AdamW opt(gpt.parameters(), /*lr=*/3e-3f);
    float first = 0.0f, last = 0.0f;
    for (int step = 0; step < 300; ++step) {
        opt.zero_grad();
        autograd::Var logits = gpt.forward(ids);
        autograd::Var loss = autograd::softmax_cross_entropy(logits, tgt);
        autograd::backward(loss);
        clip_grad_norm(gpt.parameters(), 1.0f);
        opt.step();
        if (step == 0) first = loss->data[0];
        last = loss->data[0];
    }
    std::printf("GPT train loss: %.4f -> %.4f\n", first, last);
    if (!(last < 0.05f)) { std::printf("[FAIL] GPT did not converge\n"); ++g_fail; }
    else std::printf("[PASS] GPT converged\n");

    // Greedy generation from the first token must reproduce the learned sequence.
    std::vector<int> gen = model::generate(gpt, {seq[0]}, T, /*temperature=*/0.0f);
    int matches = 0;
    for (int i = 0; i <= T && i < (int)gen.size(); ++i) if (gen[i] == seq[i]) ++matches;
    std::printf("generation matches %d/%d positions\n", matches, T + 1);
    if (matches == T + 1) std::printf("[PASS] greedy generation reproduces sequence\n");
    else { std::printf("[FAIL] generation mismatch\n"); ++g_fail; }

    // ── KV-cache generation: token-identical to the reference, and faster ────
    {
        std::vector<int> prompt = {seq[0]};
        auto t0 = std::chrono::steady_clock::now();
        std::vector<int> ref = model::generate(gpt, prompt, T, 0.0f);
        auto t1 = std::chrono::steady_clock::now();
        std::vector<int> cac = gpt.generate_cached(prompt, T);  // greedy (default)
        auto t2 = std::chrono::steady_clock::now();
        double ref_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        double cac_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
        std::printf("KV-cache: ref=%.1fms cached=%.1fms (%.1fx)  len ref=%zu cac=%zu\n",
                    ref_ms, cac_ms, ref_ms / std::max(cac_ms, 1e-3), ref.size(), cac.size());
        bool same = (ref == cac);
        if (same) std::printf("[PASS] KV-cache generation token-identical to reference\n");
        else { std::printf("[FAIL] KV-cache output differs from reference\n"); ++g_fail; }
    }

    // ── bf16 inference: half-footprint weights, results still correct ────────
    {
        gpt.set_bf16_inference(true);
        std::vector<int> gb = gpt.generate_cached({seq[0]}, T);   // greedy, bf16 weights
        int m2 = 0;
        for (int i = 0; i <= T && i < (int)gb.size(); ++i) if (gb[i] == seq[i]) ++m2;
        std::printf("bf16 inference: generation matches %d/%d\n", m2, T + 1);
        if (m2 == T + 1) std::printf("[PASS] bf16-weight inference reproduces the sequence\n");
        else { std::printf("[FAIL] bf16 inference diverged (%d/%d)\n", m2, T + 1); ++g_fail; }
        gpt.set_bf16_inference(false);
    }

    // ── int8 weight-only inference: ~4× smaller weights, still coherent ──────
    {
        gpt.set_int8_inference(true);
        std::vector<int> gi = gpt.generate_cached({seq[0]}, T);   // greedy, int8 weights
        int m3 = 0;
        for (int i = 0; i <= T && i < (int)gi.size(); ++i) if (gi[i] == seq[i]) ++m3;
        std::printf("int8 inference: generation matches %d/%d\n", m3, T + 1);
        // int8 is lossy (per-channel symmetric); allow a couple of flips but it
        // must clearly still follow the learned sequence.
        if (m3 >= T - 1) std::printf("[PASS] int8-weight inference stays coherent\n");
        else { std::printf("[FAIL] int8 inference diverged (%d/%d)\n", m3, T + 1); ++g_fail; }
        // W8A8: the activations quantized to int8 as well (integer dot products on
        // AVX-VNNI / AVX2 / NEON); still follows the learned sequence, deterministically
        gpt.set_int8_activations(true);
        std::vector<int> ga = gpt.generate_cached({seq[0]}, T);
        std::vector<int> ga2 = gpt.generate_cached({seq[0]}, T);
        int m4 = 0;
        for (int i = 0; i <= T && i < (int)ga.size(); ++i) if (ga[i] == seq[i]) ++m4;
        std::printf("int8 weights + int8 activations (%s): generation matches %d/%d\n", vgre::xla::w8a8::isa(), m4, T + 1);
        if (m4 >= T - 1 && ga == ga2) std::printf("[PASS] W8A8 inference stays coherent and deterministic\n");
        else { std::printf("[FAIL] W8A8 inference diverged (%d/%d) or is not deterministic\n", m4, T + 1); ++g_fail; }
        gpt.set_int8_activations(false);
        gpt.set_int8_inference(false);
    }

    // ── drop_fp32_weights: resident fp32 weight bytes actually fall, and the
    //    (serve-only) int8 model still generates correctly ────────────────────
    {
        GPT serve(cfg, /*seed=*/7);
        AdamW so(serve.parameters(), 3e-3f);
        for (int step = 0; step < 300; ++step) {     // train a fresh copy
            so.zero_grad();
            autograd::backward(autograd::softmax_cross_entropy(serve.forward(ids), tgt));
            clip_grad_norm(serve.parameters(), 1.0f);
            so.step();
        }
        auto fp32bytes = [](GPT& g) {
            size_t b = 0;
            for (auto& nv : g.named_parameters()) b += nv.second->data.size() * sizeof(float);
            return b;
        };
        const size_t before = fp32bytes(serve);
        serve.set_int8_inference(true);
        serve.drop_fp32_weights();
        const size_t after = fp32bytes(serve);
        std::vector<int> g = serve.generate_cached({seq[0]}, T);
        int mm = 0; for (int i = 0; i <= T && i < (int)g.size(); ++i) if (g[i] == seq[i]) ++mm;
        std::printf("drop_fp32: fp32 weight bytes %zu -> %zu, gen matches %d/%d\n",
                    before, after, mm, T + 1);
        if (after < before / 4 && mm >= T - 1)
            std::printf("[PASS] drop_fp32_weights frees the master + still serves int8\n");
        else { std::printf("[FAIL] drop_fp32_weights\n"); ++g_fail; }
    }

    // ── Sampling controls: top-k / top-p / repetition-penalty produce valid,
    //    in-vocabulary tokens and are reproducible for a fixed seed ────────────
    {
        GPT::SampleConfig sc;
        sc.temperature = 0.9f; sc.top_k = 8; sc.top_p = 0.95f;
        sc.repetition_penalty = 1.2f; sc.seed = 42;
        std::vector<int> a = gpt.generate_cached({seq[0]}, T, sc);
        std::vector<int> b = gpt.generate_cached({seq[0]}, T, sc);   // same seed
        bool inRange = true;
        for (int t : a) inRange = inRange && (t >= 0 && t < cfg.vocab);
        bool ok = inRange && (a == b) && (int)a.size() == T + 1;
        std::printf("sampled (top_k=8,top_p=0.95,rep=1.2): %zu tokens, reproducible=%d\n",
                    a.size(), (int)(a == b));
        if (ok) std::printf("[PASS] top-k/top-p sampling valid + deterministic for fixed seed\n");
        else { std::printf("[FAIL] sampling produced invalid/non-reproducible output\n"); ++g_fail; }
    }

    // ── Flash attention: a model using it trains to the same place ──────────
    {
        Config fc = cfg;
        fc.flash_attention = true;
        GPT fgpt(fc, /*seed=*/7);   // same seed/config as the baseline gpt above
        AdamW fo(fgpt.parameters(), 3e-3f);
        float fl = 0;
        for (int step = 0; step < 300; ++step) {
            fo.zero_grad();
            autograd::Var loss = autograd::softmax_cross_entropy(fgpt.forward(ids), tgt);
            autograd::backward(loss);
            clip_grad_norm(fgpt.parameters(), 1.0f);
            fo.step();
            fl = loss->data[0];
        }
        std::vector<int> g = fgpt.generate_cached({seq[0]}, T);
        int mm = 0; for (int i = 0; i <= T && i < (int)g.size(); ++i) if (g[i] == seq[i]) ++mm;
        std::printf("flash-attn model: loss->%.3f gen matches %d/%d\n", fl, mm, T + 1);
        if (fl < 0.05f && mm == T + 1)
            std::printf("[PASS] flash-attention model trains + generates\n");
        else { std::printf("[FAIL] flash-attention model\n"); ++g_fail; }
    }

    // ── Weight tying: fewer params, still trains + generates ─────────────────
    {
        Config tc = cfg;
        tc.tie_embeddings = true;
        GPT tied(tc, /*seed=*/7);
        std::printf("tied model params = %lld (untied was %lld)\n",
                    (long long)tied.num_parameters(), (long long)gpt.num_parameters());
        bool fewer = tied.num_parameters() < gpt.num_parameters();
        AdamW topt(tied.parameters(), 3e-3f);
        float f0 = 0, lN = 0;
        for (int step = 0; step < 300; ++step) {
            topt.zero_grad();
            autograd::Var loss = autograd::softmax_cross_entropy(tied.forward(ids), tgt);
            autograd::backward(loss);
            clip_grad_norm(tied.parameters(), 1.0f);
            topt.step();
            if (step == 0) f0 = loss->data[0];
            lN = loss->data[0];
        }
        std::vector<int> g = tied.generate_cached({seq[0]}, T);
        int mm = 0; for (int i = 0; i <= T && i < (int)g.size(); ++i) if (g[i] == seq[i]) ++mm;
        std::printf("tied: loss %.3f->%.3f, gen matches %d/%d\n", f0, lN, mm, T + 1);
        if (fewer && lN < 0.1f && mm >= T - 1)
            std::printf("[PASS] weight-tied model: fewer params, trains + generates\n");
        else { std::printf("[FAIL] weight-tied model\n"); ++g_fail; }
    }

    // ── ~100M target config: verify the parameter count of the scaled model ──
    {
        Config big;
        big.vocab = 32000; big.n_layer = 12; big.d_model = 768; big.n_head = 12;
        big.d_ff = 2048; big.max_seq = 1024;
        // Count without allocating grads for a full forward: construct + sum sizes.
        GPT bigModel(big, 1);
        const double M = bigModel.num_parameters() / 1e6;
        std::printf("~100M config params = %.1fM\n", M);
        if (M >= 60.0 && M <= 160.0) std::printf("[PASS] scaled config in ~100M range\n");
        else { std::printf("[FAIL] scaled config out of range\n"); ++g_fail; }
    }

    if (g_fail == 0) { std::printf("test_model: ALL CHECKS PASSED\n"); return 0; }
    std::printf("test_model: %d FAILURE(S)\n", g_fail);
    return 1;
}
