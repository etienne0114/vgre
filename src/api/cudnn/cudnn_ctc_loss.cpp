// cuDNN CTC loss: the costs and the gradients, by the forward-backward recursion in log space.

#include "vgre/core/device_residency.h"
#include "cudnn_internal.h"
#include "vgre/common/openmp_helper.h"
#include <vector>
#include <algorithm>
#include <cmath>
#include <limits>

// ── CTC descriptor ───────────────────────────────────────────────────────────
// cuDNN's blank label is always 0; the labels of a batch are concatenated (each sample's
// labelLengths[b] of them in turn). Probabilities and gradients are T x N x C tensors.
struct cudnnCTCLossStruct {
    cudnnDataType_t compType = CUDNN_DATA_FLOAT;
    cudnnLossNormalizationMode_t normMode = CUDNN_LOSS_NORMALIZATION_NONE;       // CUDNN_LOSS_NORMALIZATION_NONE: probs are probabilities; 1 SOFTMAX: activations
    cudnnNanPropagation_t nanOpt = CUDNN_NOT_PROPAGATE_NAN;         // cudnnNanPropagation_t (the v7/v8 setters' gradMode)
    cudnnCTCGradMode_t gradMode = CUDNN_CTC_ZERO_OOB_GRADIENTS;       // CUDNN_CTC_ZERO_OOB_GRADIENTS = 0, CUDNN_CTC_SKIP_OOB_GRADIENTS = 1
    int maxLabelLength = 0;
};
using CTCLossDesc = cudnnCTCLossStruct;
VGRE_COPIED_ARGUMENT(cudnnCTCLossStruct);

// ── Internal helpers ─────────────────────────────────────────────────────────

namespace {
constexpr int kCtcBlank = 0;

// Log-sum-exp for numerical stability
inline float logSumExp(float a, float b) {
    if (a == -std::numeric_limits<float>::infinity()) return b;
    if (b == -std::numeric_limits<float>::infinity()) return a;
    float m = std::max(a, b);
    return m + std::log(std::exp(a - m) + std::exp(b - m));
}

// Extended label sequence with blanks: e.g. "ab" -> _ a _ b _
// Returns length = 2*L + 1
std::vector<int> extendLabels(const int* labels, int L, int blank) {
    std::vector<int> ext(2 * L + 1);
    for (int i = 0; i <= L; ++i) {
        ext[2 * i] = blank;
        if (i < L) ext[2 * i + 1] = labels[i];
    }
    return ext;
}

// Forward CTC (alpha) variables — log domain
// probs: [T][C]  row-major
// extLabels: extended label sequence, length S = 2*L+1
// alpha: output [T][S]
void ctcForward(int T, int C, const float* probs,
                const std::vector<int>& extLabels, int S,
                float* alpha, float* lossOut) {
    const float negInf = -std::numeric_limits<float>::infinity();

    // t = 0
    alpha[0 * S + 0] = std::log(probs[0 * C + extLabels[0]]);
    if (S > 1)
        alpha[0 * S + 1] = std::log(probs[0 * C + extLabels[1]]);
    for (int s = 2; s < S; ++s)
        alpha[0 * S + s] = negInf;

    // t > 0
    for (int t = 1; t < T; ++t) {
        for (int s = 0; s < S; ++s) {
            float prev = alpha[(t - 1) * S + s];
            // Stay at same state
            float best = prev;
            // Move from previous state
            if (s > 0) {
                best = logSumExp(best, alpha[(t - 1) * S + (s - 1)]);
            }
            // Skip blank (s >= 2 and not same label as s-2)
            if (s >= 2 && extLabels[s] != extLabels[s - 2]) {
                best = logSumExp(best, alpha[(t - 1) * S + (s - 2)]);
            }
            alpha[t * S + s] = best + std::log(probs[t * C + extLabels[s]]);
        }
    }

    // Loss = -log(sum of final alpha over valid end states)
    float finalSum = alpha[(T - 1) * S + (S - 1)];
    if (S > 1)
        finalSum = logSumExp(finalSum, alpha[(T - 1) * S + (S - 2)]);
    *lossOut = -finalSum;
}

// Backward CTC (beta) variables — log domain
// beta: [T][S]
void ctcBackward(int T, int C, const float* probs,
                 const std::vector<int>& extLabels, int S,
                 float* beta) {
    const float negInf = -std::numeric_limits<float>::infinity();

    // t = T-1: only the two valid terminal states (last blank s=S-1 and last
    // label s=S-2) can end the sequence.  All other states are unreachable
    // terminators and must be -inf so they don't pollute Z[T-1] or back-propagate
    // non-zero probability through invalid paths.
    for (int s = 0; s < S; ++s)
        beta[(T - 1) * S + s] = negInf;
    beta[(T - 1) * S + (S - 1)] = 0.f;
    if (S > 1)
        beta[(T - 1) * S + (S - 2)] = 0.f;

    // t < T-1
    for (int t = T - 2; t >= 0; --t) {
        for (int s = 0; s < S; ++s) {
            float best = beta[(t + 1) * S + s] + std::log(probs[(t + 1) * C + extLabels[s]]);
            if (s + 1 < S) {
                best = logSumExp(best, beta[(t + 1) * S + (s + 1)] + std::log(probs[(t + 1) * C + extLabels[s + 1]]));
            }
            if (s + 2 < S && extLabels[s + 2] != extLabels[s]) {
                best = logSumExp(best, beta[(t + 1) * S + (s + 2)] + std::log(probs[(t + 1) * C + extLabels[s + 2]]));
            }
            beta[t * S + s] = best;
        }
    }
}

} // namespace

// ── Public cuDNN CTC API ────────────────────────────────────────────────────

namespace {
// The loss of each sample, and the gradient with respect to the unnormalized activations
// (softmax(a) - posterior occupancy, for either normalization mode, as cuDNN).
cudnnStatus_t ctcLoss(cudnnTensorDescriptor_t probsDesc, const void* probsIn, const int* labels,
                      const int* labelLengths, const int* inputLengths, void* costs,
                      cudnnTensorDescriptor_t gradientsDesc, void* gradientsOut, const CTCLossDesc& desc) {
    if (!probsDesc || !probsIn || !labels || !labelLengths || !inputLengths || !costs)
        return CUDNN_STATUS_BAD_PARAM;
    const auto* td = static_cast<const TensorDesc*>(probsDesc);
    int dims[kDnnDimMax], strides[kDnnDimMax];
    if (dnnTensorShape(td, dims, strides) != 3) return CUDNN_STATUS_BAD_PARAM;
    const int T = dims[0], N = dims[1], C = dims[2];
    if (gradientsOut) {
        if (!gradientsDesc) return CUDNN_STATUS_BAD_PARAM;
        int gd[kDnnDimMax], gs[kDnnDimMax];
        if (dnnTensorShape(static_cast<const TensorDesc*>(gradientsDesc), gd, gs) != 3 || gd[0] != T ||
            gd[1] != N || gd[2] != C)
            return CUDNN_STATUS_BAD_PARAM;
    }
    DnnStage st(DnnStage::kFloats);
    const float* probsF = static_cast<const float*>(st.in(probsDesc, probsIn));
    float* gradsF = gradientsOut ? static_cast<float*>(st.out(gradientsDesc, gradientsOut)) : nullptr;
    if (st.status() != CUDNN_STATUS_SUCCESS) return st.status();
    float* costsF = static_cast<float*>(costs);

    std::vector<int> labelStart(N + 1, 0);
    for (int b = 0; b < N; ++b) {
        if (labelLengths[b] < 0 || inputLengths[b] < 0 || inputLengths[b] > T) return CUDNN_STATUS_BAD_PARAM;
        labelStart[b + 1] = labelStart[b] + labelLengths[b];
    }
    for (int i = 0; i < labelStart[N]; ++i)
        if (labels[i] <= kCtcBlank || labels[i] >= C) return CUDNN_STATUS_BAD_PARAM;

    #ifdef _OPENMP
    #pragma omp parallel for if (N > 2)
    #endif
    for (int b = 0; b < N; ++b) {
        const int L = labelLengths[b], Tb = inputLengths[b];
        const int* batchLabels = labels + labelStart[b];
        int repeats = 0;
        for (int i = 1; i < L; ++i) repeats += batchLabels[i] == batchLabels[i - 1];
        // Probabilities of this sample: [Tb][C] (softmax of the activations under SOFTMAX).
        std::vector<float> y(static_cast<size_t>(Tb) * C);
        for (int t = 0; t < Tb; ++t) {
            const float* row = probsF + (static_cast<size_t>(t) * N + b) * C;
            float* yr = y.data() + static_cast<size_t>(t) * C;
            if (desc.normMode == 1) {
                float m = row[0];
                for (int c = 1; c < C; ++c) m = std::max(m, row[c]);
                double sum = 0.0;
                for (int c = 0; c < C; ++c) { yr[c] = std::exp(row[c] - m); sum += yr[c]; }
                for (int c = 0; c < C; ++c) yr[c] = static_cast<float>(yr[c] / sum);
            } else {
                for (int c = 0; c < C; ++c) yr[c] = row[c];
            }
        }
        auto gradRow = [&](int t) { return gradsF + (static_cast<size_t>(t) * N + b) * C; };
        if (Tb == 0 || Tb < L + repeats) {   // no alignment: probability 0
            costsF[b] = std::numeric_limits<float>::infinity();
            if (gradsF && desc.gradMode == 0)
                for (int t = 0; t < T; ++t) std::fill(gradRow(t), gradRow(t) + C, 0.0f);
            continue;
        }
        std::vector<int> extLabels = extendLabels(batchLabels, L, kCtcBlank);
        const int S = static_cast<int>(extLabels.size());
        std::vector<float> alpha(static_cast<size_t>(Tb) * S), beta(static_cast<size_t>(Tb) * S);
        float loss = 0.f;
        ctcForward(Tb, C, y.data(), extLabels, S, alpha.data(), &loss);
        costsF[b] = loss;
        if (!gradsF) continue;
        ctcBackward(Tb, C, y.data(), extLabels, S, beta.data());
        // grad[t][c] = y[t][c] - sum_{s: ext[s] == c} alpha[t][s] beta[t][s] / p(l|x)
        std::vector<float> occ(C);
        for (int t = 0; t < Tb; ++t) {
            std::fill(occ.begin(), occ.end(), 0.0f);
            for (int s = 0; s < S; ++s) {
                const float lg = alpha[static_cast<size_t>(t) * S + s] + beta[static_cast<size_t>(t) * S + s];
                if (lg != -std::numeric_limits<float>::infinity()) occ[extLabels[s]] += std::exp(lg + loss);
            }
            float* g = gradRow(t);
            for (int c = 0; c < C; ++c) g[c] = y[static_cast<size_t>(t) * C + c] - occ[c];
        }
        for (int t = Tb; t < T; ++t) std::fill(gradRow(t), gradRow(t) + C, 0.0f);   // past the input
    }
    return st.finish(CUDNN_STATUS_SUCCESS);
}

cudnnStatus_t setCtc(cudnnCTCLossDescriptor_t d, cudnnDataType_t compType, cudnnLossNormalizationMode_t normMode,
                     cudnnNanPropagation_t nanOpt, cudnnCTCGradMode_t gradMode, int maxLabelLength) {
    if (!d) return CUDNN_STATUS_BAD_PARAM;
    if (compType != CUDNN_DATA_FLOAT || (normMode != CUDNN_LOSS_NORMALIZATION_NONE && normMode != CUDNN_LOSS_NORMALIZATION_SOFTMAX) ||
        !isSupportedNanPropagation(nanOpt) || (gradMode != CUDNN_CTC_ZERO_OOB_GRADIENTS && gradMode != CUDNN_CTC_SKIP_OOB_GRADIENTS) ||
        maxLabelLength < 0)
        return CUDNN_STATUS_BAD_PARAM;
    auto* c = d;
    c->compType = compType; c->normMode = normMode; c->nanOpt = nanOpt; c->gradMode = gradMode;
    c->maxLabelLength = maxLabelLength;
    return CUDNN_STATUS_SUCCESS;
}
}  // namespace

extern "C" {

cudnnStatus_t cudnnCreateCTCLossDescriptor(
    cudnnCTCLossDescriptor_t *ctcDesc)
{
  VGRE_HOST_ACCESS();
    if (!ctcDesc) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    *ctcDesc = new CTCLossDesc();
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}

cudnnStatus_t cudnnDestroyCTCLossDescriptor(
    cudnnCTCLossDescriptor_t ctcDesc)
{
  VGRE_HOST_ARGS(ctcDesc);
    delete ctcDesc;
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}

cudnnStatus_t cudnnSetCTCLossDescriptor(
    cudnnCTCLossDescriptor_t ctcDesc, cudnnDataType_t compType)
{
  VGRE_HOST_ARGS(ctcDesc);
    return vgre_dnn::done(__func__, setCtc(ctcDesc, compType, CUDNN_LOSS_NORMALIZATION_NONE, CUDNN_NOT_PROPAGATE_NAN, CUDNN_CTC_ZERO_OOB_GRADIENTS, 0));
}

cudnnStatus_t cudnnGetCTCLossDescriptor(
    cudnnCTCLossDescriptor_t ctcDesc, cudnnDataType_t *compType)
{
  VGRE_HOST_ACCESS();
    if (!ctcDesc || !compType) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    *compType = ctcDesc->compType;
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}

// gradMode: a cudnnNanPropagation_t
cudnnStatus_t cudnnSetCTCLossDescriptorEx(
    cudnnCTCLossDescriptor_t ctcDesc, cudnnDataType_t compType, cudnnLossNormalizationMode_t normMode,
    cudnnNanPropagation_t gradMode)
{
  VGRE_HOST_ARGS(ctcDesc);
    return vgre_dnn::done(__func__, setCtc(ctcDesc, compType, normMode, gradMode, CUDNN_CTC_ZERO_OOB_GRADIENTS, 0));
}

cudnnStatus_t cudnnGetCTCLossDescriptorEx(
    cudnnCTCLossDescriptor_t ctcDesc, cudnnDataType_t *compType, cudnnLossNormalizationMode_t *normMode,
    cudnnNanPropagation_t *gradMode)
{
  VGRE_HOST_ACCESS();
    if (!ctcDesc) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    const auto* c = ctcDesc;
    if (compType) *compType = c->compType;
    if (normMode) *normMode = c->normMode;
    if (gradMode) *gradMode = c->nanOpt;
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}

cudnnStatus_t cudnnSetCTCLossDescriptor_v8(
    cudnnCTCLossDescriptor_t ctcDesc, cudnnDataType_t compType, cudnnLossNormalizationMode_t normMode,
    cudnnNanPropagation_t gradMode, int maxLabelLength)
{
  VGRE_HOST_ARGS(ctcDesc);
    return vgre_dnn::done(__func__, setCtc(ctcDesc, compType, normMode, gradMode, CUDNN_CTC_ZERO_OOB_GRADIENTS, maxLabelLength));
}

cudnnStatus_t cudnnGetCTCLossDescriptor_v8(
    cudnnCTCLossDescriptor_t ctcDesc, cudnnDataType_t *compType, cudnnLossNormalizationMode_t *normMode,
    cudnnNanPropagation_t *gradMode, int *maxLabelLength)
{
  VGRE_HOST_ACCESS();
    if (!ctcDesc) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    const auto* c = ctcDesc;
    if (compType) *compType = c->compType;
    if (normMode) *normMode = c->normMode;
    if (gradMode) *gradMode = c->nanOpt;
    if (maxLabelLength) *maxLabelLength = c->maxLabelLength;
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}

// ctcGradMode: CUDNN_CTC_ZERO_OOB_GRADIENTS (0) or CUDNN_CTC_SKIP_OOB_GRADIENTS (1)
cudnnStatus_t cudnnSetCTCLossDescriptor_v9(
    cudnnCTCLossDescriptor_t ctcDesc, cudnnDataType_t compType, cudnnLossNormalizationMode_t normMode,
    cudnnCTCGradMode_t ctcGradMode, int maxLabelLength)
{
  VGRE_HOST_ARGS(ctcDesc);
    return vgre_dnn::done(__func__, setCtc(ctcDesc, compType, normMode, CUDNN_NOT_PROPAGATE_NAN, ctcGradMode, maxLabelLength));
}

cudnnStatus_t cudnnGetCTCLossDescriptor_v9(
    cudnnCTCLossDescriptor_t ctcDesc, cudnnDataType_t *compType, cudnnLossNormalizationMode_t *normMode,
    cudnnCTCGradMode_t *ctcGradMode, int *maxLabelLength)
{
  VGRE_HOST_ACCESS();
    if (!ctcDesc) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    const auto* c = ctcDesc;
    if (compType) *compType = c->compType;
    if (normMode) *normMode = c->normMode;
    if (ctcGradMode) *ctcGradMode = c->gradMode;
    if (maxLabelLength) *maxLabelLength = c->maxLabelLength;
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}

// The loss works in its own buffers: no workspace.
cudnnStatus_t cudnnGetCTCLossWorkspaceSize(
    cudnnHandle_t /*handle*/, const cudnnTensorDescriptor_t /*probsDesc*/,
    const cudnnTensorDescriptor_t /*gradientsDesc*/, const int *labels, const int *labelLengths,
    const int *inputLengths, cudnnCTCLossAlgo_t /*algo*/, cudnnCTCLossDescriptor_t ctcDesc,
    size_t *sizeInBytes)
{
  VGRE_HOST_ARGS(labels, labelLengths, inputLengths, ctcDesc, sizeInBytes);
    if (!sizeInBytes || !ctcDesc) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    *sizeInBytes = 0;
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}

cudnnStatus_t cudnnGetCTCLossWorkspaceSize_v8(
    cudnnHandle_t /*handle*/, cudnnCTCLossAlgo_t /*algo*/, cudnnCTCLossDescriptor_t ctcDesc,
    const cudnnTensorDescriptor_t /*probsDesc*/, const cudnnTensorDescriptor_t /*gradientsDesc*/,
    size_t *sizeInBytes)
{
  VGRE_HOST_ARGS(ctcDesc, sizeInBytes);
    if (!sizeInBytes || !ctcDesc) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    *sizeInBytes = 0;
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}

cudnnStatus_t cudnnCTCLoss(
    cudnnHandle_t handle, const cudnnTensorDescriptor_t probsDesc, const void *probs,
    const int *hostLabels, const int *hostLabelLengths, const int *hostInputLengths, void *costs,
    const cudnnTensorDescriptor_t gradientsDesc, void *gradients, cudnnCTCLossAlgo_t algo,
    cudnnCTCLossDescriptor_t ctcDesc, void *workspace, size_t workSpaceSizeInBytes)
{
  VGRE_DNN_CALL(cudnnCTCLoss, handle, probsDesc, probs, vgre::api::array(hostLabels, vgre_dnn::ctcLabels(probsDesc,
      hostLabelLengths)), vgre::api::array(hostLabelLengths, vgre_dnn::ctcSequences(probsDesc)),
      vgre::api::array(hostInputLengths, vgre_dnn::ctcSequences(probsDesc)), costs, gradientsDesc, gradients, algo,
      ctcDesc, workspace, workSpaceSizeInBytes);
  VGRE_HOST_ARGS(probs, hostLabels, hostLabelLengths, hostInputLengths, costs, gradients, ctcDesc, workspace);
    if (!ctcDesc) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    return vgre_dnn::done(__func__, ctcLoss(probsDesc, probs, hostLabels, hostLabelLengths, hostInputLengths, costs, gradientsDesc,
                   gradients, *ctcDesc));
}

cudnnStatus_t cudnnCTCLoss_v8(
    cudnnHandle_t handle, cudnnCTCLossAlgo_t algo, cudnnCTCLossDescriptor_t ctcDesc,
    const cudnnTensorDescriptor_t probsDesc, const void *probs, const int *labels, const int *labelLengths,
    const int *inputLengths, void *costs, const cudnnTensorDescriptor_t gradientsDesc, void *gradients,
    size_t workSpaceSizeInBytes, void *workspace)
{
  VGRE_DNN_CALL(cudnnCTCLoss_v8, handle, algo, ctcDesc, probsDesc, probs, vgre::api::array(labels,
      vgre_dnn::ctcLabels(probsDesc, labelLengths)), vgre::api::array(labelLengths,
      vgre_dnn::ctcSequences(probsDesc)), vgre::api::array(inputLengths, vgre_dnn::ctcSequences(probsDesc)), costs,
      gradientsDesc, gradients, workSpaceSizeInBytes, workspace);
  VGRE_HOST_ARGS(ctcDesc, probs, labels, labelLengths, inputLengths, costs, gradients, workspace);
    if (!ctcDesc) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    return vgre_dnn::done(__func__, ctcLoss(probsDesc, probs, labels, labelLengths, inputLengths, costs, gradientsDesc, gradients,
                   *ctcDesc));
}

} // extern "C"
