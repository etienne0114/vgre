// cuDNN multi-head attention: forward, backward data and backward weights over separate query, key
// and value sequences with beams, per-step attention windows, sequence lengths, input and output
// projections with biases, dropout and a residual.
//
//   Q'_h = W_Q,h q + b_Q,h     K'_h = W_K,h k + b_K,h     V'_h = W_V,h v + b_V,h     (no projection: the input)
//   A_h[tq, tk] = softmax over the tk in the window of tq and in the sequence of (scale * Q'_h[tq] . K'_h[tk])
//   C_h[tq] = sum over tk of dropout(A_h[tq, tk]) V'_h[tk]
//   out[tq] = dropout(sum over h of W_O,h C_h[tq] + b_O)  (no projection: the heads side by side)  + residual[tq]
//
// Weight space, the parts that exist one after the other: W_Q (heads x qProj x qSize), W_K, W_V
// (likewise), W_O (heads x oProj x vHead), then with CUDNN_ATTN_ENABLE_PROJ_BIASES b_Q, b_K, b_V
// (heads x proj) and b_O (oProj). cudnnGetMultiHeadAttnWeights gives the addresses.
//
// Reserve space (float): the attention weights after the softmax, B x beam x heads x Tq x Tk; the
// attention dropout factors, the same; the output dropout factors, B x beam x Tq x oSize, 0 on the
// rows past a sequence's end.

#include "cudnn_internal.h"
#include "vgre/common/openmp_helper.h"
#include <cstring>

namespace {

constexpr size_t kNone = static_cast<size_t>(-1);

struct Weights {
    size_t m[4], b[4], total;
    int in[4], out[4];   // Q, K, V, O: a head's matrix is out x in
};
struct Shape {
    int heads, dk, dv, oSize;   // a head's Q', K' and V' sizes, the output's size
    Weights w;
};

cudnnStatus_t shapeOf(const cudnnAttnStruct* a, Shape& s) {
    if (!a || a->nHeads <= 0) return CUDNN_STATUS_BAD_PARAM;
    s.heads = a->nHeads;
    s.dk = a->qProjSize ? a->qProjSize : a->qSize;
    s.dv = a->vProjSize ? a->vProjSize : a->vSize;
    if (s.dk != (a->kProjSize ? a->kProjSize : a->kSize)) return CUDNN_STATUS_BAD_PARAM;
    s.oSize = a->oProjSize ? a->oProjSize : a->nHeads * s.dv;
    const int proj[4] = {a->qProjSize, a->kProjSize, a->vProjSize, a->oProjSize};
    const int in[4] = {a->qSize, a->kSize, a->vSize, s.dv};
    size_t at = 0;
    for (int i = 0; i < 4; ++i) {
        s.w.in[i] = in[i]; s.w.out[i] = proj[i];
        s.w.m[i] = kNone; s.w.b[i] = kNone;
        if (proj[i]) { s.w.m[i] = at; at += static_cast<size_t>(s.heads) * proj[i] * in[i]; }
    }
    if (a->attnMode & CUDNN_ATTN_ENABLE_PROJ_BIASES)
        for (int i = 0; i < 4; ++i)
            if (proj[i]) { s.w.b[i] = at; at += static_cast<size_t>(i == 3 ? 1 : s.heads) * proj[i]; }
    s.w.total = at;
    return CUDNN_STATUS_SUCCESS;
}
bool attnType(cudnnDataType_t t) { return t == CUDNN_DATA_FLOAT || t == CUDNN_DATA_HALF || t == CUDNN_DATA_BFLOAT16; }

// A sequence tensor: dims in any axis order with the vector innermost, packed.
struct Seq {
    const cudnnSeqDataStruct* d = nullptr;
    int T = 0, B = 0, M = 0, V = 0;
    size_t st = 0, sb = 0, sm = 0;
    cudnnStatus_t set(const cudnnSeqDataStruct* q, int width) {
        if (!q || q->nbDims != CUDNN_SEQDATA_DIM_COUNT) return CUDNN_STATUS_BAD_PARAM;
        if (!attnType(q->dataType)) return CUDNN_STATUS_NOT_SUPPORTED;
        d = q;
        size_t s = 1;
        for (int i = q->nbDims - 1; i >= 0; --i) {
            switch (q->axes[i]) {
            case CUDNN_SEQDATA_TIME_DIM: T = q->dims[i]; st = s; break;
            case CUDNN_SEQDATA_BATCH_DIM: B = q->dims[i]; sb = s; break;
            case CUDNN_SEQDATA_BEAM_DIM: M = q->dims[i]; sm = s; break;
            case CUDNN_SEQDATA_VECT_DIM: V = q->dims[i]; if (s != 1) return CUDNN_STATUS_NOT_SUPPORTED; break;
            }
            s *= static_cast<size_t>(q->dims[i]);
        }
        return V == width ? CUDNN_STATUS_SUCCESS : CUDNN_STATUS_BAD_PARAM;
    }
    size_t at(int b, int m, int t) const { return b * sb + m * sm + t * st; }
    // The length of a sequence: the descriptor's, else the device array's, else all of it.
    int len(int b, int m, const int* dev) const {
        const size_t i = static_cast<size_t>(b) * M + m;
        const int n = !d->seqLengthArray.empty() ? d->seqLengthArray[i] : dev ? dev[i] : T;
        return std::min(std::max(n, 0), T);
    }
    void read(const void* p, int b, int m, int t, float* dst) const {
        const size_t o = at(b, m, t);
        if (d->dataType == CUDNN_DATA_FLOAT) std::memcpy(dst, static_cast<const float*>(p) + o, V * sizeof(float));
        else for (int i = 0; i < V; ++i) dst[i] = static_cast<float>(dnnLoad(d->dataType, p, static_cast<long long>(o + i)));
    }
    void write(void* p, int b, int m, int t, const float* src) const {
        const size_t o = at(b, m, t);
        for (int i = 0; i < V; ++i) dnnStore(d->dataType, p, static_cast<long long>(o + i), src[i]);
    }
    void pad(void* p, int b, int m, int t) const {
        const size_t o = at(b, m, t);
        for (int i = 0; i < V; ++i) dnnStore(d->dataType, p, static_cast<long long>(o + i), d->paddingFill);
    }
};

struct Call {
    const cudnnAttnStruct* a = nullptr;
    Shape s;
    Seq q, k, v, o;
    std::vector<float> w;
    cudnnStatus_t set(cudnnAttnDescriptor_t attn, cudnnSeqDataDescriptor_t qd, cudnnSeqDataDescriptor_t kd,
                      cudnnSeqDataDescriptor_t vd, cudnnSeqDataDescriptor_t od, size_t weightBytes, const void* weights) {
        a = attn;
        if (cudnnStatus_t e = shapeOf(attn, s)) return e;
        if (cudnnStatus_t e = q.set(qd, a->qSize)) return e;
        if (cudnnStatus_t e = k.set(kd, a->kSize)) return e;
        if (cudnnStatus_t e = v.set(vd, a->vSize)) return e;
        if (cudnnStatus_t e = o.set(od, s.oSize)) return e;
        if (q.B != k.B || q.B != v.B || q.B != o.B || q.M != o.M || k.M != v.M || q.T != o.T || k.T != v.T ||
            q.T > a->qoMaxSeqLength || k.T > a->kvMaxSeqLength || q.B > a->maxBatchSize || q.M > a->maxBeamSize)
            return CUDNN_STATUS_BAD_PARAM;
        // every query beam its own keys, or all beams the one set
        if (k.M != ((a->attnMode & CUDNN_ATTN_QUERYMAP_ONE_TO_ONE) ? q.M : 1)) return CUDNN_STATUS_BAD_PARAM;
        if (weightBytes < s.w.total * dnnTypeSize(a->dataType) || (s.w.total && !weights)) return CUDNN_STATUS_BAD_PARAM;
        w.resize(s.w.total);
        for (size_t i = 0; i < w.size(); ++i) w[i] = static_cast<float>(dnnLoad(a->dataType, weights, static_cast<long long>(i)));
        return CUDNN_STATUS_SUCCESS;
    }
    size_t heads2() const { return static_cast<size_t>(q.B) * q.M * s.heads * q.T * k.T; }
    size_t reserveCount() const { return 2 * heads2() + static_cast<size_t>(q.B) * q.M * q.T * s.oSize; }
    // Row (b, m, h, tq) of the attention weights.
    size_t row(int b, int m, int h, int tq) const {
        return (((static_cast<size_t>(b) * q.M + m) * s.heads + h) * q.T + tq) * k.T;
    }
    // One head's projection (which: 0 Q, 1 K, 2 V) of an input vector.
    void project(int which, int h, const float* x, float* y) const {
        const Weights& p = s.w;
        if (p.m[which] == kNone) { std::memcpy(y, x, p.in[which] * sizeof(float)); return; }
        const float* m = &w[p.m[which] + static_cast<size_t>(h) * p.out[which] * p.in[which]];
        const float* bias = p.b[which] == kNone ? nullptr : &w[p.b[which] + static_cast<size_t>(h) * p.out[which]];
        for (int i = 0; i < p.out[which]; ++i) {
            float t = bias ? bias[i] : 0.0f;
            for (int j = 0; j < p.in[which]; ++j) t += m[static_cast<size_t>(i) * p.in[which] + j] * x[j];
            y[i] = t;
        }
    }
    // The gradient of the input of a projection, added to dx.
    void projectBack(int which, int h, const float* dy, float* dx) const {
        const Weights& p = s.w;
        if (p.m[which] == kNone) { for (int j = 0; j < p.in[which]; ++j) dx[j] += dy[j]; return; }
        const float* m = &w[p.m[which] + static_cast<size_t>(h) * p.out[which] * p.in[which]];
        for (int i = 0; i < p.out[which]; ++i)
            for (int j = 0; j < p.in[which]; ++j) dx[j] += m[static_cast<size_t>(i) * p.in[which] + j] * dy[i];
    }
    // The projected sequences of one set of keys and values (or queries): heads x T x d.
    void projectAll(int which, const Seq& x, const void* p, int b, int m, int d, std::vector<float>& in, std::vector<float>& out) const {
        in.resize(static_cast<size_t>(x.T) * x.V);
        out.resize(static_cast<size_t>(s.heads) * x.T * d);
        for (int t = 0; t < x.T; ++t) x.read(p, b, m, t, &in[static_cast<size_t>(t) * x.V]);
        for (int h = 0; h < s.heads; ++h)
            for (int t = 0; t < x.T; ++t) project(which, h, &in[static_cast<size_t>(t) * x.V], &out[(static_cast<size_t>(h) * x.T + t) * d]);
    }
};

struct HeadGrads { std::vector<float> q, k, v, c; };   // of Q', K', V' (heads x T x d) and C (Tq x heads x dv)

// The gradients of one beam's projected sequences from its output gradient.
void beamBackward(const Call& c, int b, int m, const float* A, const float* attnKeep, const float* postKeep,
                  const std::vector<float>& Q, const std::vector<float>& K, const std::vector<float>& V,
                  const void* dout, HeadGrads& g) {
    const Shape& s = c.s;
    const int Tq = c.q.T, Tk = c.k.T;
    const float scale = static_cast<float>(c.a->smScaler);
    g.q.assign(Q.size(), 0.0f); g.k.assign(K.size(), 0.0f); g.v.assign(V.size(), 0.0f);
    g.c.assign(static_cast<size_t>(Tq) * s.heads * s.dv, 0.0f);
    std::vector<float> dO(s.oSize), dA(Tk);
    for (int tq = 0; tq < Tq; ++tq) {
        const float* keep = postKeep + ((static_cast<size_t>(b) * c.q.M + m) * Tq + tq) * s.oSize;
        c.o.read(dout, b, m, tq, dO.data());
        for (int i = 0; i < s.oSize; ++i) dO[i] = keep[i] != 0.0f ? dO[i] * keep[i] : 0.0f;
        for (int h = 0; h < s.heads; ++h) {
            float* dc = &g.c[(static_cast<size_t>(tq) * s.heads + h) * s.dv];
            if (s.w.m[3] == kNone) std::memcpy(dc, &dO[static_cast<size_t>(h) * s.dv], s.dv * sizeof(float));
            else c.projectBack(3, h, dO.data(), dc);
            const float* a = A + c.row(b, m, h, tq);
            const float* ak = attnKeep + c.row(b, m, h, tq);
            float mean = 0.0f;
            for (int tk = 0; tk < Tk; ++tk) {
                dA[tk] = 0.0f;
                if (a[tk] == 0.0f) continue;   // outside the window or the sequence
                const float* v = &V[(static_cast<size_t>(h) * Tk + tk) * s.dv];
                float* dv = &g.v[(static_cast<size_t>(h) * Tk + tk) * s.dv];
                for (int i = 0; i < s.dv; ++i) { dA[tk] += dc[i] * v[i]; dv[i] += a[tk] * ak[tk] * dc[i]; }
                dA[tk] *= ak[tk];
                mean += a[tk] * dA[tk];
            }
            const float* q = &Q[(static_cast<size_t>(h) * Tq + tq) * s.dk];
            float* dq = &g.q[(static_cast<size_t>(h) * Tq + tq) * s.dk];
            for (int tk = 0; tk < Tk; ++tk) {
                const float ds = scale * a[tk] * (dA[tk] - mean);
                if (ds == 0.0f) continue;
                const float* k = &K[(static_cast<size_t>(h) * Tk + tk) * s.dk];
                float* dk = &g.k[(static_cast<size_t>(h) * Tk + tk) * s.dk];
                for (int i = 0; i < s.dk; ++i) { dq[i] += ds * k[i]; dk[i] += ds * q[i]; }
            }
        }
    }
}

}  // namespace

extern "C" {

// ── Descriptors ──────────────────────────────────────────────────────────────
cudnnStatus_t cudnnCreateAttnDescriptor(cudnnAttnDescriptor_t* attnDesc)
{
  VGRE_HOST_ACCESS();
    if (!attnDesc) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    *attnDesc = new cudnnAttnStruct;
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}
cudnnStatus_t cudnnDestroyAttnDescriptor(cudnnAttnDescriptor_t attnDesc)
{
  VGRE_HOST_ACCESS();
    delete attnDesc;
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}
cudnnStatus_t cudnnSetAttnDescriptor(cudnnAttnDescriptor_t d, unsigned attnMode, int nHeads, double smScaler,
    cudnnDataType_t dataType, cudnnDataType_t computePrec, cudnnMathType_t mathType, cudnnDropoutDescriptor_t attnDropoutDesc,
    cudnnDropoutDescriptor_t postDropoutDesc, int qSize, int kSize, int vSize, int qProjSize, int kProjSize, int vProjSize,
    int oProjSize, int qoMaxSeqLength, int kvMaxSeqLength, int maxBatchSize, int maxBeamSize)
{
  VGRE_HOST_ACCESS();
    if (!d || nHeads <= 0 || qSize <= 0 || kSize <= 0 || vSize <= 0 || qProjSize < 0 || kProjSize < 0 || vProjSize < 0 ||
        oProjSize < 0 || qoMaxSeqLength <= 0 || kvMaxSeqLength <= 0 || maxBatchSize <= 0 || maxBeamSize <= 0 ||
        !std::isfinite(smScaler) || (attnMode & ~(CUDNN_ATTN_QUERYMAP_ONE_TO_ONE | CUDNN_ATTN_ENABLE_PROJ_BIASES)))
        return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    if ((qProjSize ? qProjSize : qSize) != (kProjSize ? kProjSize : kSize)) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    if (!attnType(dataType)) return vgre_dnn::done(__func__, CUDNN_STATUS_NOT_SUPPORTED);
    if (computePrec != dataType && computePrec != CUDNN_DATA_FLOAT) return vgre_dnn::done(__func__, CUDNN_STATUS_NOT_SUPPORTED);
    d->attnMode = attnMode; d->nHeads = nHeads; d->smScaler = smScaler; d->dataType = dataType;
    d->computePrec = computePrec; d->mathType = mathType; d->attnDropout = attnDropoutDesc; d->postDropout = postDropoutDesc;
    d->qSize = qSize; d->kSize = kSize; d->vSize = vSize;
    d->qProjSize = qProjSize; d->kProjSize = kProjSize; d->vProjSize = vProjSize; d->oProjSize = oProjSize;
    d->qoMaxSeqLength = qoMaxSeqLength; d->kvMaxSeqLength = kvMaxSeqLength;
    d->maxBatchSize = maxBatchSize; d->maxBeamSize = maxBeamSize;
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}
cudnnStatus_t cudnnGetAttnDescriptor(cudnnAttnDescriptor_t d, unsigned* attnMode, int* nHeads, double* smScaler,
    cudnnDataType_t* dataType, cudnnDataType_t* computePrec, cudnnMathType_t* mathType, cudnnDropoutDescriptor_t* attnDropoutDesc,
    cudnnDropoutDescriptor_t* postDropoutDesc, int* qSize, int* kSize, int* vSize, int* qProjSize, int* kProjSize,
    int* vProjSize, int* oProjSize, int* qoMaxSeqLength, int* kvMaxSeqLength, int* maxBatchSize, int* maxBeamSize)
{
  VGRE_HOST_ACCESS();
    if (!d) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    if (attnMode) *attnMode = d->attnMode;
    if (nHeads) *nHeads = d->nHeads;
    if (smScaler) *smScaler = d->smScaler;
    if (dataType) *dataType = d->dataType;
    if (computePrec) *computePrec = d->computePrec;
    if (mathType) *mathType = d->mathType;
    if (attnDropoutDesc) *attnDropoutDesc = d->attnDropout;
    if (postDropoutDesc) *postDropoutDesc = d->postDropout;
    if (qSize) *qSize = d->qSize;
    if (kSize) *kSize = d->kSize;
    if (vSize) *vSize = d->vSize;
    if (qProjSize) *qProjSize = d->qProjSize;
    if (kProjSize) *kProjSize = d->kProjSize;
    if (vProjSize) *vProjSize = d->vProjSize;
    if (oProjSize) *oProjSize = d->oProjSize;
    if (qoMaxSeqLength) *qoMaxSeqLength = d->qoMaxSeqLength;
    if (kvMaxSeqLength) *kvMaxSeqLength = d->kvMaxSeqLength;
    if (maxBatchSize) *maxBatchSize = d->maxBatchSize;
    if (maxBeamSize) *maxBeamSize = d->maxBeamSize;
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}

cudnnStatus_t cudnnCreateSeqDataDescriptor(cudnnSeqDataDescriptor_t* d)
{
  VGRE_HOST_ACCESS();
    if (!d) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    *d = new cudnnSeqDataStruct;
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}
cudnnStatus_t cudnnDestroySeqDataDescriptor(cudnnSeqDataDescriptor_t d)
{
  VGRE_HOST_ACCESS();
    delete d;
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}
// seqLengthArray (batch * beam values, beams fastest; null: full sequences) is copied;
// paddingFill points to one value of dataType (null: padding is left alone).
cudnnStatus_t cudnnSetSeqDataDescriptor(cudnnSeqDataDescriptor_t d, cudnnDataType_t dataType, int nbDims, const int dimA[],
    const cudnnSeqDataAxis_t axes[], size_t seqLengthArraySize, const int seqLengthArray[], void* paddingFill)
{
  VGRE_DNN_OPERANDS(dimA, axes, seqLengthArray, paddingFill);
    if (!d || nbDims != CUDNN_SEQDATA_DIM_COUNT || !dimA || !axes) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    if (!attnType(dataType)) return vgre_dnn::done(__func__, CUDNN_STATUS_NOT_SUPPORTED);
    int seen = 0, T = 0, sequences = 1;
    for (int i = 0; i < nbDims; ++i) {
        if (dimA[i] <= 0 || axes[i] < CUDNN_SEQDATA_TIME_DIM || axes[i] > CUDNN_SEQDATA_VECT_DIM) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
        seen |= 1 << axes[i];
        if (axes[i] == CUDNN_SEQDATA_TIME_DIM) T = dimA[i];
        if (axes[i] == CUDNN_SEQDATA_BATCH_DIM || axes[i] == CUDNN_SEQDATA_BEAM_DIM) sequences *= dimA[i];
    }
    if (seen != 15 || axes[nbDims - 1] != CUDNN_SEQDATA_VECT_DIM) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    if (seqLengthArray) {
        if (seqLengthArraySize != static_cast<size_t>(sequences)) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
        for (int i = 0; i < sequences; ++i)
            if (seqLengthArray[i] < 0 || seqLengthArray[i] > T) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    }
    d->dataType = dataType;
    d->nbDims = nbDims;
    for (int i = 0; i < nbDims; ++i) { d->dims[i] = dimA[i]; d->axes[i] = axes[i]; }
    d->seqLengthArray.clear();
    if (seqLengthArray) d->seqLengthArray.assign(seqLengthArray, seqLengthArray + sequences);
    d->hasPadding = paddingFill != nullptr;
    d->paddingFill = paddingFill ? dnnLoad(dataType, paddingFill, 0) : 0.0;
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}
cudnnStatus_t cudnnGetSeqDataDescriptor(const cudnnSeqDataDescriptor_t d, cudnnDataType_t* dataType, int* nbDims,
    int nbDimsRequested, int dimA[], cudnnSeqDataAxis_t axes[], size_t* seqLengthArraySize, size_t seqLengthSizeRequested,
    int seqLengthArray[], void* paddingFill)
{
  VGRE_HOST_ACCESS();
    if (!d || nbDimsRequested < 0) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    if (dataType) *dataType = d->dataType;
    if (nbDims) *nbDims = d->nbDims;
    for (int i = 0; i < d->nbDims && i < nbDimsRequested; ++i) {
        if (dimA) dimA[i] = d->dims[i];
        if (axes) axes[i] = d->axes[i];
    }
    if (seqLengthArraySize) *seqLengthArraySize = d->seqLengthArray.size();
    for (size_t i = 0; seqLengthArray && i < d->seqLengthArray.size() && i < seqLengthSizeRequested; ++i)
        seqLengthArray[i] = d->seqLengthArray[i];
    if (paddingFill && d->hasPadding) dnnStore(d->dataType, paddingFill, 0, d->paddingFill);
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}

// The sizes for the largest call the descriptor allows; the reserve space only for training.
cudnnStatus_t cudnnGetMultiHeadAttnBuffers(cudnnHandle_t handle, const cudnnAttnDescriptor_t attnDesc, size_t* weightSizeInBytes,
    size_t* workSpaceSizeInBytes, size_t* reserveSpaceSizeInBytes)
{
  VGRE_DNN_OPERANDS(vgre_dnn::attn(attnDesc), weightSizeInBytes, workSpaceSizeInBytes, reserveSpaceSizeInBytes);
    Shape s;
    if (!handle) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    if (cudnnStatus_t e = shapeOf(attnDesc, s)) return vgre_dnn::done(__func__, e);
    if (weightSizeInBytes) *weightSizeInBytes = s.w.total * dnnTypeSize(attnDesc->dataType);
    if (workSpaceSizeInBytes) *workSpaceSizeInBytes = 64;   // the working memory is the call's own
    if (reserveSpaceSizeInBytes) {
        const size_t rows = static_cast<size_t>(attnDesc->maxBatchSize) * attnDesc->maxBeamSize * attnDesc->qoMaxSeqLength;
        *reserveSpaceSizeInBytes = rows * (2 * static_cast<size_t>(s.heads) * attnDesc->kvMaxSeqLength + s.oSize) * sizeof(float);
    }
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}
// Weights: heads x projection x input size (O: heads x output size x head size); biases: heads x
// projection x 1 (O: 1 x output size x 1). A part the descriptor does not have: a null address
// and a descriptor of 0 dims.
cudnnStatus_t cudnnGetMultiHeadAttnWeights(cudnnHandle_t handle, const cudnnAttnDescriptor_t attnDesc,
    cudnnMultiHeadAttnWeightKind_t wKind, size_t weightSizeInBytes, const void* weights, cudnnTensorDescriptor_t wDesc,
    void** wAddr)
{
  VGRE_HOST_ACCESS();
    Shape s;
    if (!handle || !weights || !wDesc || !wAddr || wKind < CUDNN_MH_ATTN_Q_WEIGHTS || wKind > CUDNN_MH_ATTN_O_BIASES)
        return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    if (cudnnStatus_t e = shapeOf(attnDesc, s)) return vgre_dnn::done(__func__, e);
    const size_t esz = dnnTypeSize(attnDesc->dataType);
    if (weightSizeInBytes < s.w.total * esz) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    const bool bias = wKind >= CUDNN_MH_ATTN_Q_BIASES;
    const int i = bias ? wKind - CUDNN_MH_ATTN_Q_BIASES : wKind;
    const size_t off = bias ? s.w.b[i] : s.w.m[i];
    *wDesc = TensorDesc{};
    *wAddr = nullptr;
    if (off == kNone) return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
    const int dims[3] = {bias && i == 3 ? 1 : s.heads, s.w.out[i], bias ? 1 : s.w.in[i]};
    *wAddr = static_cast<char*>(const_cast<void*>(weights)) + off * esz;
    return vgre_dnn::done(__func__, dnnSetTensor(wDesc, attnDesc->dataType, CUDNN_TENSOR_NCHW, 3, dims, nullptr));
}

// currIdx >= 0 (inference): only that query step. loWinIdx / hiWinIdx (host): the keys a query
// step sees, [lo, hi). A null reserve space is inference: no dropout.
cudnnStatus_t cudnnMultiHeadAttnForward(cudnnHandle_t handle, const cudnnAttnDescriptor_t attnDesc, int currIdx,
    const int loWinIdx[], const int hiWinIdx[], const int devSeqLengthsQO[], const int devSeqLengthsKV[],
    const cudnnSeqDataDescriptor_t qDesc, const void* queries, const void* residuals, const cudnnSeqDataDescriptor_t kDesc,
    const void* keys, const cudnnSeqDataDescriptor_t vDesc, const void* values, const cudnnSeqDataDescriptor_t oDesc,
    void* out, size_t weightSizeInBytes, const void* weights, size_t workSpaceSizeInBytes, void* workSpace,
    size_t reserveSpaceSizeInBytes, void* reserveSpace)
{
  VGRE_DNN_CALL(cudnnMultiHeadAttnForward, handle, attnDesc, currIdx, vgre::api::array(loWinIdx,
      vgre_dnn::attnSteps(qDesc)), vgre::api::array(hiWinIdx, vgre_dnn::attnSteps(qDesc)), devSeqLengthsQO,
      devSeqLengthsKV, qDesc, queries, residuals, kDesc, keys, vDesc, values, oDesc, out, weightSizeInBytes, weights,
      workSpaceSizeInBytes, workSpace, reserveSpaceSizeInBytes, reserveSpace);
  VGRE_DNN_OPERANDS(vgre_dnn::attn(attnDesc), loWinIdx, hiWinIdx, devSeqLengthsQO, devSeqLengthsKV, queries, residuals, keys,
                    values, out, weights, workSpace, reserveSpace);
    (void)workSpaceSizeInBytes;
    Call c;
    if (!handle || !loWinIdx || !hiWinIdx || !queries || !keys || !values || !out) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    if (cudnnStatus_t e = c.set(attnDesc, qDesc, kDesc, vDesc, oDesc, weightSizeInBytes, weights)) return vgre_dnn::done(__func__, e);
    const Shape& s = c.s;
    const int Tq = c.q.T, Tk = c.k.T;
    if (currIdx >= Tq || (currIdx >= 0 && reserveSpace)) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    // the residual has the queries' shape and is added to the output
    if (residuals && attnDesc->qSize != s.oSize) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    if (reserveSpace && reserveSpaceSizeInBytes < c.reserveCount() * sizeof(float)) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    for (int t = 0; t < Tq; ++t)
        if (loWinIdx[t] < 0 || hiWinIdx[t] > Tk || loWinIdx[t] > hiWinIdx[t]) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    float* A = static_cast<float*>(reserveSpace);
    float* attnKeep = A ? A + c.heads2() : nullptr;
    float* postKeep = A ? attnKeep + c.heads2() : nullptr;
    DnnDropoutMask mA, mO;
    if (A) { mA = dnnNextMask(attnDesc->attnDropout); mO = dnnNextMask(attnDesc->postDropout); }
    const float scale = static_cast<float>(attnDesc->smScaler);
#ifdef _OPENMP
#pragma omp parallel for if (c.q.B > 1)
#endif
    for (int b = 0; b < c.q.B; ++b) {
        std::vector<float> in, Q, K, V, sc(Tk), ctx(s.dv), o(s.oSize), res(attnDesc->qSize);
        int have = -1;   // the beam of the keys and values projected so far
        for (int m = 0; m < c.q.M; ++m) {
            const int km = c.k.M == 1 ? 0 : m;
            if (km != have) {
                c.projectAll(1, c.k, keys, b, km, s.dk, in, K);
                c.projectAll(2, c.v, values, b, km, s.dv, in, V);
                have = km;
            }
            c.projectAll(0, c.q, queries, b, m, s.dk, in, Q);
            const int lenQ = c.q.len(b, m, devSeqLengthsQO), lenK = c.k.len(b, km, devSeqLengthsKV);
            for (int tq = currIdx < 0 ? 0 : currIdx; tq < (currIdx < 0 ? Tq : currIdx + 1); ++tq) {
                const size_t orow = ((static_cast<size_t>(b) * c.q.M + m) * Tq + tq) * s.oSize;
                if (tq >= lenQ) {   // past the end of the sequence
                    if (oDesc->hasPadding) c.o.pad(out, b, m, tq);
                    if (A) {
                        std::fill(postKeep + orow, postKeep + orow + s.oSize, 0.0f);
                        for (int h = 0; h < s.heads; ++h) std::fill(A + c.row(b, m, h, tq), A + c.row(b, m, h, tq) + Tk, 0.0f);
                    }
                    continue;
                }
                const bool proj = s.w.m[3] != kNone;
                for (int i = 0; i < s.oSize; ++i) o[i] = proj && s.w.b[3] != kNone ? c.w[s.w.b[3] + i] : 0.0f;
                const int lo = loWinIdx[tq], hi = std::min(hiWinIdx[tq], lenK);
                for (int h = 0; h < s.heads; ++h) {
                    const float* q = &Q[(static_cast<size_t>(h) * Tq + tq) * s.dk];
                    std::fill(sc.begin(), sc.end(), 0.0f);
                    float top = -std::numeric_limits<float>::infinity(), sum = 0.0f;
                    for (int tk = lo; tk < hi; ++tk) {
                        const float* k = &K[(static_cast<size_t>(h) * Tk + tk) * s.dk];
                        float t = 0.0f;
                        for (int i = 0; i < s.dk; ++i) t += q[i] * k[i];
                        sc[tk] = scale * t;
                        top = std::max(top, sc[tk]);
                    }
                    for (int tk = lo; tk < hi; ++tk) sum += sc[tk] = std::exp(sc[tk] - top);
                    std::fill(ctx.begin(), ctx.end(), 0.0f);
                    const size_t r = c.row(b, m, h, tq);
                    for (int tk = 0; tk < Tk; ++tk) {
                        const bool seen = tk >= lo && tk < hi;
                        float a = seen ? sc[tk] / sum : 0.0f;
                        if (A) {
                            A[r + tk] = a;
                            attnKeep[r + tk] = mA.keep(r + tk) ? static_cast<float>(mA.scale()) : 0.0f;
                            a *= attnKeep[r + tk];
                        }
                        if (a == 0.0f) continue;
                        const float* v = &V[(static_cast<size_t>(h) * Tk + tk) * s.dv];
                        for (int i = 0; i < s.dv; ++i) ctx[i] += a * v[i];
                    }
                    if (!proj) { std::memcpy(&o[static_cast<size_t>(h) * s.dv], ctx.data(), s.dv * sizeof(float)); continue; }
                    const float* wo = &c.w[s.w.m[3] + static_cast<size_t>(h) * s.oSize * s.dv];
                    for (int i = 0; i < s.oSize; ++i)
                        for (int j = 0; j < s.dv; ++j) o[i] += wo[static_cast<size_t>(i) * s.dv + j] * ctx[j];
                }
                if (A)
                    for (int i = 0; i < s.oSize; ++i) {
                        postKeep[orow + i] = mO.keep(orow + i) ? static_cast<float>(mO.scale()) : 0.0f;
                        o[i] *= postKeep[orow + i];
                    }
                if (residuals) {
                    c.q.read(residuals, b, m, tq, res.data());
                    for (int i = 0; i < s.oSize; ++i) o[i] += res[i];
                }
                c.o.write(out, b, m, tq, o.data());
            }
        }
    }
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}

// The gradients of the queries, keys and values. The reserve space is the training forward
// pass's (it holds the attention weights, so the windows and lengths are in it).
cudnnStatus_t cudnnMultiHeadAttnBackwardData(cudnnHandle_t handle, const cudnnAttnDescriptor_t attnDesc, const int loWinIdx[],
    const int hiWinIdx[], const int devSeqLengthsDQDO[], const int devSeqLengthsDKDV[], const cudnnSeqDataDescriptor_t doDesc,
    const void* dout, const cudnnSeqDataDescriptor_t dqDesc, void* dqueries, const void* queries,
    const cudnnSeqDataDescriptor_t dkDesc, void* dkeys, const void* keys, const cudnnSeqDataDescriptor_t dvDesc, void* dvalues,
    const void* values, size_t weightSizeInBytes, const void* weights, size_t workSpaceSizeInBytes, void* workSpace,
    size_t reserveSpaceSizeInBytes, void* reserveSpace)
{
  VGRE_DNN_CALL(cudnnMultiHeadAttnBackwardData, handle, attnDesc, vgre::api::array(loWinIdx,
      vgre_dnn::attnSteps(dqDesc)), vgre::api::array(hiWinIdx, vgre_dnn::attnSteps(dqDesc)), devSeqLengthsDQDO,
      devSeqLengthsDKDV, doDesc, dout, dqDesc, dqueries, queries, dkDesc, dkeys, keys, dvDesc, dvalues, values,
      weightSizeInBytes, weights, workSpaceSizeInBytes, workSpace, reserveSpaceSizeInBytes, reserveSpace);
  VGRE_DNN_OPERANDS(vgre_dnn::attn(attnDesc), loWinIdx, hiWinIdx, devSeqLengthsDQDO, devSeqLengthsDKDV, dout, dqueries,
                    queries, dkeys, keys, dvalues, values, weights, workSpace, reserveSpace);
    (void)workSpaceSizeInBytes; (void)devSeqLengthsDQDO; (void)devSeqLengthsDKDV;
    Call c;
    if (!handle || !loWinIdx || !hiWinIdx || !dout || !dqueries || !queries || !dkeys || !keys || !values || !reserveSpace)
        return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    if (cudnnStatus_t e = c.set(attnDesc, dqDesc, dkDesc, dvDesc, doDesc, weightSizeInBytes, weights)) return vgre_dnn::done(__func__, e);
    if (reserveSpaceSizeInBytes < c.reserveCount() * sizeof(float)) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    const Shape& s = c.s;
    const float* A = static_cast<const float*>(reserveSpace);
    const float* attnKeep = A + c.heads2();
    const float* postKeep = attnKeep + c.heads2();
#ifdef _OPENMP
#pragma omp parallel for if (c.q.B > 1)
#endif
    for (int b = 0; b < c.q.B; ++b) {
        std::vector<float> in, Q, K, V;
        // beams that share their keys and values add their gradients
        std::vector<std::vector<float>> dk(c.k.M), dv(c.k.M);
        for (int m = 0; m < c.k.M; ++m) {
            dk[m].assign(static_cast<size_t>(c.k.T) * c.k.V, 0.0f);
            dv[m].assign(static_cast<size_t>(c.v.T) * c.v.V, 0.0f);
        }
        HeadGrads g;
        for (int m = 0; m < c.q.M; ++m) {
            const int km = c.k.M == 1 ? 0 : m;
            c.projectAll(1, c.k, keys, b, km, s.dk, in, K);
            c.projectAll(2, c.v, values, b, km, s.dv, in, V);
            c.projectAll(0, c.q, queries, b, m, s.dk, in, Q);
            beamBackward(c, b, m, A, attnKeep, postKeep, Q, K, V, dout, g);
            std::vector<float> dq(static_cast<size_t>(c.q.T) * c.q.V, 0.0f);
            for (int h = 0; h < s.heads; ++h) {
                for (int t = 0; t < c.q.T; ++t) c.projectBack(0, h, &g.q[(static_cast<size_t>(h) * c.q.T + t) * s.dk], &dq[static_cast<size_t>(t) * c.q.V]);
                for (int t = 0; t < c.k.T; ++t) {
                    c.projectBack(1, h, &g.k[(static_cast<size_t>(h) * c.k.T + t) * s.dk], &dk[km][static_cast<size_t>(t) * c.k.V]);
                    c.projectBack(2, h, &g.v[(static_cast<size_t>(h) * c.v.T + t) * s.dv], &dv[km][static_cast<size_t>(t) * c.v.V]);
                }
            }
            for (int t = 0; t < c.q.T; ++t) c.q.write(dqueries, b, m, t, &dq[static_cast<size_t>(t) * c.q.V]);
        }
        for (int m = 0; m < c.k.M; ++m)
            for (int t = 0; t < c.k.T; ++t) {
                c.k.write(dkeys, b, m, t, &dk[m][static_cast<size_t>(t) * c.k.V]);
                if (dvalues) c.v.write(dvalues, b, m, t, &dv[m][static_cast<size_t>(t) * c.v.V]);
            }
    }
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}

cudnnStatus_t cudnnMultiHeadAttnBackwardWeights(cudnnHandle_t handle, const cudnnAttnDescriptor_t attnDesc,
    cudnnWgradMode_t addGrad, const cudnnSeqDataDescriptor_t qDesc, const void* queries, const cudnnSeqDataDescriptor_t kDesc,
    const void* keys, const cudnnSeqDataDescriptor_t vDesc, const void* values, const cudnnSeqDataDescriptor_t doDesc,
    const void* dout, size_t weightSizeInBytes, const void* weights, void* dweights, size_t workSpaceSizeInBytes,
    void* workSpace, size_t reserveSpaceSizeInBytes, void* reserveSpace)
{
  VGRE_DNN_CALL(cudnnMultiHeadAttnBackwardWeights, handle, attnDesc, addGrad, qDesc, queries, kDesc, keys, vDesc,
      values, doDesc, dout, weightSizeInBytes, weights, dweights, workSpaceSizeInBytes, workSpace,
      reserveSpaceSizeInBytes, reserveSpace);
  VGRE_DNN_OPERANDS(vgre_dnn::attn(attnDesc), queries, keys, values, dout, weights, dweights, workSpace, reserveSpace);
    (void)workSpaceSizeInBytes;
    Call c;
    if (!handle || !queries || !keys || !values || !dout || !dweights || !reserveSpace ||
        (addGrad != CUDNN_WGRAD_MODE_ADD && addGrad != CUDNN_WGRAD_MODE_SET))
        return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    if (cudnnStatus_t e = c.set(attnDesc, qDesc, kDesc, vDesc, doDesc, weightSizeInBytes, weights)) return vgre_dnn::done(__func__, e);
    if (reserveSpaceSizeInBytes < c.reserveCount() * sizeof(float)) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    const Shape& s = c.s;
    const float* A = static_cast<const float*>(reserveSpace);
    const float* attnKeep = A + c.heads2();
    const float* postKeep = attnKeep + c.heads2();
    std::vector<float> dw(s.w.total, 0.0f), qi, ki, vi, Q, K, V, dO(s.oSize), ctx(s.dv);
    HeadGrads g;
    // dW += dy x^T, db += dy, of one head's input projection over a sequence
    auto add = [&](int which, const std::vector<float>& x, const std::vector<float>& dy, int T) {
        const Weights& p = s.w;
        if (p.m[which] == kNone) return;
        const int out = p.out[which], in = p.in[which];
        for (int h = 0; h < s.heads; ++h)
            for (int t = 0; t < T; ++t)
                for (int i = 0; i < out; ++i) {
                    const float d = dy[(static_cast<size_t>(h) * T + t) * out + i];
                    float* row = &dw[p.m[which] + (static_cast<size_t>(h) * out + i) * in];
                    for (int j = 0; j < in; ++j) row[j] += d * x[static_cast<size_t>(t) * in + j];
                    if (p.b[which] != kNone) dw[p.b[which] + static_cast<size_t>(h) * out + i] += d;
                }
    };
    for (int b = 0; b < c.q.B; ++b)
        for (int m = 0; m < c.q.M; ++m) {
            const int km = c.k.M == 1 ? 0 : m;
            c.projectAll(0, c.q, queries, b, m, s.dk, qi, Q);
            c.projectAll(1, c.k, keys, b, km, s.dk, ki, K);
            c.projectAll(2, c.v, values, b, km, s.dv, vi, V);
            beamBackward(c, b, m, A, attnKeep, postKeep, Q, K, V, dout, g);
            add(0, qi, g.q, c.q.T);
            add(1, ki, g.k, c.k.T);
            add(2, vi, g.v, c.v.T);
            if (s.w.m[3] == kNone) continue;
            for (int tq = 0; tq < c.q.T; ++tq) {
                const float* keep = postKeep + ((static_cast<size_t>(b) * c.q.M + m) * c.q.T + tq) * s.oSize;
                c.o.read(dout, b, m, tq, dO.data());
                for (int i = 0; i < s.oSize; ++i) {
                    dO[i] = keep[i] != 0.0f ? dO[i] * keep[i] : 0.0f;
                    if (s.w.b[3] != kNone) dw[s.w.b[3] + i] += dO[i];
                }
                for (int h = 0; h < s.heads; ++h) {
                    std::fill(ctx.begin(), ctx.end(), 0.0f);
                    const size_t r = c.row(b, m, h, tq);
                    for (int tk = 0; tk < c.k.T; ++tk)
                        for (int i = 0; i < s.dv; ++i)
                            ctx[i] += A[r + tk] * attnKeep[r + tk] * V[(static_cast<size_t>(h) * c.v.T + tk) * s.dv + i];
                    float* wo = &dw[s.w.m[3] + static_cast<size_t>(h) * s.oSize * s.dv];
                    for (int i = 0; i < s.oSize; ++i)
                        for (int j = 0; j < s.dv; ++j) wo[static_cast<size_t>(i) * s.dv + j] += dO[i] * ctx[j];
                }
            }
        }
    for (size_t i = 0; i < dw.size(); ++i) {
        const double old = addGrad == CUDNN_WGRAD_MODE_ADD ? dnnLoad(attnDesc->dataType, dweights, static_cast<long long>(i)) : 0.0;
        dnnStore(attnDesc->dataType, dweights, static_cast<long long>(i), old + dw[i]);
    }
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}

} // extern "C"
