// cuDNN CTC loss through cuDNN's own entry points (cudnnCTCLoss, cudnnCTCLoss_v8, the
// descriptor setters): the loss against a brute-force sum over every alignment, a batch
// whose samples have different label lengths (labels concatenated, as cuDNN takes them),
// the gradient with respect to the activations against finite differences (SOFTMAX mode),
// an infeasible sample (inf loss, zero gradient), and strided and half tensors.
#undef NDEBUG
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

extern "C" {
typedef int cudnnStatus_t;
typedef void* cudnnHandle_t;
typedef void* cudnnTensorDescriptor_t;
cudnnStatus_t cudnnCreate(cudnnHandle_t* h);
cudnnStatus_t cudnnDestroy(cudnnHandle_t h);
cudnnStatus_t cudnnCreateTensorDescriptor(cudnnTensorDescriptor_t*);
cudnnStatus_t cudnnDestroyTensorDescriptor(cudnnTensorDescriptor_t);
cudnnStatus_t cudnnSetTensorNdDescriptor(cudnnTensorDescriptor_t, int dtype, int nbDims, const int* dims,
                                         const int* strides);
cudnnStatus_t cudnnCreateCTCLossDescriptor(void** ctcDesc);
cudnnStatus_t cudnnDestroyCTCLossDescriptor(void* ctcDesc);
cudnnStatus_t cudnnSetCTCLossDescriptor(void* ctcDesc, int compType);
cudnnStatus_t cudnnSetCTCLossDescriptorEx(void* ctcDesc, int compType, int normMode, int gradMode);
cudnnStatus_t cudnnSetCTCLossDescriptor_v9(void* ctcDesc, int compType, int normMode, int ctcGradMode,
                                           int maxLabelLength);
cudnnStatus_t cudnnGetCTCLossDescriptor_v9(void* ctcDesc, int* compType, int* normMode, int* ctcGradMode,
                                           int* maxLabelLength);
cudnnStatus_t cudnnGetCTCLossWorkspaceSize(cudnnHandle_t, cudnnTensorDescriptor_t, cudnnTensorDescriptor_t,
                                           const int*, const int*, const int*, int algo, void* ctcDesc,
                                           size_t* size);
cudnnStatus_t cudnnCTCLoss(cudnnHandle_t, cudnnTensorDescriptor_t probsDesc, const void* probs,
                           const int* labels, const int* labelLengths, const int* inputLengths, void* costs,
                           cudnnTensorDescriptor_t gradientsDesc, void* gradients, int algo, void* ctcDesc,
                           void* workspace, size_t wsSize);
cudnnStatus_t cudnnCTCLoss_v8(cudnnHandle_t, int algo, void* ctcDesc, cudnnTensorDescriptor_t probsDesc,
                              const void* probs, const int* labels, const int* labelLengths,
                              const int* inputLengths, void* costs, cudnnTensorDescriptor_t gradientsDesc,
                              void* gradients, size_t wsSize, void* workspace);
}

static constexpr int kFloat = 0, kHalf = 2;

static cudnnTensorDescriptor_t tnc(int T, int N, int C, int dtype = kFloat, const int* strides = nullptr) {
    cudnnTensorDescriptor_t d = nullptr;
    assert(cudnnCreateTensorDescriptor(&d) == 0);
    const int dims[3] = {T, N, C}, packed[3] = {N * C, C, 1};
    assert(cudnnSetTensorNdDescriptor(d, dtype, 3, dims, strides ? strides : packed) == 0);
    return d;
}

// -log sum over every path pi in C^T that collapses (merge repeats, drop blanks) to `l`.
static double bruteLoss(const std::vector<double>& y, int T, int C, const std::vector<int>& l) {
    double total = 0.0;
    std::vector<int> pi(T, 0);
    for (;;) {
        std::vector<int> out;
        int prev = -1;
        for (int t = 0; t < T; ++t) {
            if (pi[t] != prev && pi[t] != 0) out.push_back(pi[t]);
            prev = pi[t];
        }
        if (out == l) {
            double p = 1.0;
            for (int t = 0; t < T; ++t) p *= y[t * C + pi[t]];
            total += p;
        }
        int t = 0;
        while (t < T && ++pi[t] == C) pi[t++] = 0;
        if (t == T) break;
    }
    return -std::log(total);
}

static uint16_t toHalf(float f) {   // exact for the values used (multiples of 1/64 in [0, 2))
    uint32_t b;
    std::memcpy(&b, &f, 4);
    if (f == 0.0f) return 0;
    const int e = static_cast<int>((b >> 23) & 0xff) - 127 + 15;
    return static_cast<uint16_t>((e << 10) | ((b >> 13) & 0x3ff));
}

int main() {
    cudnnHandle_t handle;
    cudnnCreate(&handle);
    void* ctc = nullptr;
    assert(cudnnCreateCTCLossDescriptor(&ctc) == 0);
    assert(cudnnSetCTCLossDescriptor(ctc, kFloat) == 0);
    assert(cudnnSetCTCLossDescriptor(ctc, kHalf) != 0);   // the loss computes in float

    // 1. T=2, C=2, labels [1]: P = 0.8*0.7 + 0.2*0.3 + 0.2*0.7 = 0.76.
    {
        float probs[4] = {0.8f, 0.2f, 0.3f, 0.7f};
        int labels[1] = {1}, ll[1] = {1}, il[1] = {2};
        float cost = 0.0f, grads[4] = {};
        auto d = tnc(2, 1, 2);
        size_t ws = 1;
        assert(cudnnGetCTCLossWorkspaceSize(handle, d, d, labels, ll, il, 0, ctc, &ws) == 0 && ws == 0);
        assert(cudnnCTCLoss(handle, d, probs, labels, ll, il, &cost, d, grads, 0, ctc, nullptr, 0) == 0);
        assert(std::fabs(cost + std::log(0.76f)) < 1e-5f);
        for (int t = 0; t < 2; ++t) assert(std::fabs(grads[t * 2] + grads[t * 2 + 1]) < 1e-5f);
        // y - occupancy: at t=0 the blank is on the 0.56 path only: 0.8 - 0.56/0.76
        assert(std::fabs(grads[0] - (0.8f - 0.56f / 0.76f)) < 1e-5f);
        cudnnDestroyTensorDescriptor(d);
        std::printf("  [PASS] T=2 loss and gradient\n");
    }

    // 2. A batch of 3 with different label lengths (concatenated), repeats, one shorter
    //    input; against the brute-force sum. NONE mode: probs are probabilities.
    const int T = 5, N = 3, C = 3;
    std::vector<float> probs(T * N * C);
    for (int t = 0; t < T; ++t)
        for (int b = 0; b < N; ++b) {
            float s = 0.0f;
            for (int c = 0; c < C; ++c) s += (probs[(t * N + b) * C + c] = 1.0f + ((t * 7 + b * 5 + c * 3) % 11) / 8.0f);
            for (int c = 0; c < C; ++c) probs[(t * N + b) * C + c] /= s;
        }
    const std::vector<std::vector<int>> lab = {{1, 2}, {2, 2}, {1}};
    int labels[5] = {1, 2, 2, 2, 1}, ll[3] = {2, 2, 1}, il[3] = {5, 4, 5};
    {
        float cost[3] = {}, ref[3];
        std::vector<float> grads(T * N * C, 7.0f);
        auto d = tnc(T, N, C);
        assert(cudnnCTCLoss(handle, d, probs.data(), labels, ll, il, cost, d, grads.data(), 0, ctc, nullptr, 0) == 0);
        for (int b = 0; b < N; ++b) {
            std::vector<double> y(il[b] * C);
            for (int t = 0; t < il[b]; ++t)
                for (int c = 0; c < C; ++c) y[t * C + c] = probs[(t * N + b) * C + c];
            ref[b] = static_cast<float>(bruteLoss(y, il[b], C, lab[b]));
            std::printf("  sample %d: loss %.6f, brute force %.6f\n", b, cost[b], ref[b]);
            assert(std::fabs(cost[b] - ref[b]) < 1e-4f);
        }
        for (int c = 0; c < C; ++c) assert(grads[(4 * N + 1) * C + c] == 0.0f);   // t past sample 1's input
        // the v8 entry point: the same
        float cost8[3] = {};
        assert(cudnnCTCLoss_v8(handle, 0, ctc, d, probs.data(), labels, ll, il, cost8, d, nullptr, 0, nullptr) == 0);
        for (int b = 0; b < N; ++b) assert(cost8[b] == cost[b]);
        cudnnDestroyTensorDescriptor(d);
        std::printf("  [PASS] batch of 3 against brute force (concatenated labels)\n");
    }

    // 3. SOFTMAX mode: the probs are activations; the gradient is d loss / d activation,
    //    against central differences.
    {
        assert(cudnnSetCTCLossDescriptorEx(ctc, kFloat, 1, 0) == 0);
        std::vector<float> act(T * N * C);
        for (size_t i = 0; i < act.size(); ++i) act[i] = std::sin(0.7f * i) * 1.5f;
        auto d = tnc(T, N, C);
        float cost[3];
        std::vector<float> grads(T * N * C);
        assert(cudnnCTCLoss(handle, d, act.data(), labels, ll, il, cost, d, grads.data(), 0, ctc, nullptr, 0) == 0);
        double worst = 0.0;
        for (size_t i = 0; i < act.size(); ++i) {
            const int b = static_cast<int>(i / C) % N;
            const float h = 1e-2f, keep = act[i];
            float cp[3], cm[3];
            act[i] = keep + h;
            cudnnCTCLoss(handle, d, act.data(), labels, ll, il, cp, d, nullptr, 0, ctc, nullptr, 0);
            act[i] = keep - h;
            cudnnCTCLoss(handle, d, act.data(), labels, ll, il, cm, d, nullptr, 0, ctc, nullptr, 0);
            act[i] = keep;
            worst = std::fmax(worst, std::fabs((cp[b] - cm[b]) / (2 * h) - grads[i]));
        }
        std::printf("  SOFTMAX gradient vs central differences: max |diff| %.2e\n", worst);
        assert(worst < 2e-3);
        cudnnDestroyTensorDescriptor(d);
        std::printf("  [PASS] SOFTMAX-mode gradient\n");
    }

    // 4. An infeasible sample (labels [2, 2] need 3 steps; 2 given): inf loss, zero gradient
    //    (CUDNN_CTC_ZERO_OOB_GRADIENTS), or the gradient untouched (SKIP).
    {
        int l2[2] = {2, 2}, ll2[1] = {2}, il2[1] = {2};
        float p[6] = {0.2f, 0.3f, 0.5f, 0.1f, 0.1f, 0.8f}, cost = 0.0f, g[6];
        auto d = tnc(2, 1, C);
        for (int mode = 0; mode < 2; ++mode) {
            assert(cudnnSetCTCLossDescriptor_v9(ctc, kFloat, 0, mode, 2) == 0);
            int ct, nm, gm, ml;
            assert(cudnnGetCTCLossDescriptor_v9(ctc, &ct, &nm, &gm, &ml) == 0 && gm == mode && ml == 2);
            for (float& v : g) v = 5.0f;
            assert(cudnnCTCLoss(handle, d, p, l2, ll2, il2, &cost, d, g, 0, ctc, nullptr, 0) == 0);
            assert(std::isinf(cost) && cost > 0);
            for (float v : g) assert(v == (mode == 0 ? 0.0f : 5.0f));
        }
        cudnnDestroyTensorDescriptor(d);
        std::printf("  [PASS] infeasible sample: inf loss, zero / skipped gradient\n");
    }

    // 5. Layouts and types: N-major strided probs and half gradients give the packed result.
    {
        assert(cudnnSetCTCLossDescriptor(ctc, kFloat) == 0);
        auto d = tnc(T, N, C);
        float cost[3];
        std::vector<float> grads(T * N * C);
        assert(cudnnCTCLoss(handle, d, probs.data(), labels, ll, il, cost, d, grads.data(), 0, ctc, nullptr, 0) == 0);
        // probs stored [N][T][C]: strides {C, T*C, 1}
        const int nt[3] = {C, T * C, 1};
        auto ds = tnc(T, N, C, kFloat, nt);
        std::vector<float> pn(T * N * C), gn(T * N * C);
        for (int t = 0; t < T; ++t)
            for (int b = 0; b < N; ++b)
                for (int c = 0; c < C; ++c) pn[(b * T + t) * C + c] = probs[(t * N + b) * C + c];
        float cs[3];
        assert(cudnnCTCLoss(handle, ds, pn.data(), labels, ll, il, cs, ds, gn.data(), 0, ctc, nullptr, 0) == 0);
        for (int b = 0; b < N; ++b) assert(cs[b] == cost[b]);
        for (int t = 0; t < T; ++t)
            for (int b = 0; b < N; ++b)
                for (int c = 0; c < C; ++c) assert(gn[(b * T + t) * C + c] == grads[(t * N + b) * C + c]);
        // half probabilities (values exact in half): the float result on the same values
        std::vector<float> pq(T * N * C);
        std::vector<uint16_t> ph(T * N * C);
        for (size_t i = 0; i < pq.size(); ++i) { pq[i] = std::round(probs[i] * 64.0f) / 64.0f; ph[i] = toHalf(pq[i]); }
        auto dh = tnc(T, N, C, kHalf);
        float cf[3], chh[3];
        assert(cudnnCTCLoss(handle, d, pq.data(), labels, ll, il, cf, d, nullptr, 0, ctc, nullptr, 0) == 0);
        assert(cudnnCTCLoss(handle, dh, ph.data(), labels, ll, il, chh, dh, nullptr, 0, ctc, nullptr, 0) == 0);
        for (int b = 0; b < N; ++b) assert(cf[b] == chh[b]);
        // a label out of range (the blank, or >= C) is refused
        int bad[5] = {1, 0, 2, 2, 1};
        assert(cudnnCTCLoss(handle, d, probs.data(), bad, ll, il, cost, d, nullptr, 0, ctc, nullptr, 0) != 0);
        cudnnDestroyTensorDescriptor(d);
        cudnnDestroyTensorDescriptor(ds);
        cudnnDestroyTensorDescriptor(dh);
        std::printf("  [PASS] strided and half tensors\n");
    }

    cudnnDestroyCTCLossDescriptor(ctc);
    cudnnDestroy(handle);
    std::printf("ALL CTC Loss tests PASSED.\n");
    return 0;
}
