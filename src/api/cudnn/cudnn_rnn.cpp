// cuDNN RNN: RELU / TANH cells, LSTM (with projection, cell clipping and, as VGRE's extension,
// peepholes) and GRU, over several layers in one or both directions, on sequences of different
// lengths in every data layout, in float, half, bfloat16 and double.
//
// A pseudo-layer is one direction of one layer: layer * directions + direction. G is the cell's
// gate count (LSTM 4: input, forget, new cell, output; GRU 3: reset, update, new memory; else
// 1), H the hidden size, P the output size (the projection's, or H), I_l the layer's input size
// (layer 0: x's vector; then P * directions).
//
// Weight space, pseudo-layer after pseudo-layer (cudnnGetRNNWeightParams gives the addresses):
//   W_ih G*H x I_l (absent on layer 0 with skip input) | W_hh G*H x P | W_proj P x H (projection)
//   | b_ih G*H | b_hh G*H (as the bias mode has them) | peepholes i, f, o: 3 x H
//
// Reserve space (training; elements are double for double data, float otherwise), every block
// T x B x its width, per pseudo-layer: outputs P; gates S*H; gate gradients Q*H; output
// gradients P (projection only); the initial cell state (B x H, LSTM only). Then per layer above
// the first: its input after dropout and the dropout factors, P * directions each.
// S: LSTM 5 (i, f, g, o, c), GRU 4 (r, z, n, U_n h + b), else 0. Q: 4 (GRU: r, z, n, n * r), else 1.

#include "cudnn_internal.h"
#include "vgre/common/openmp_helper.h"
#include <cstring>
#include <type_traits>

namespace {

constexpr size_t kNone = static_cast<size_t>(-1);

struct Net {
    cudnnRNNMode_t mode;
    int G, H, P, I, L, D, S, Q;
    bool skip, proj, biasIn, biasRec, peep, clip;
    double lo, hi;
    int inputOf(int layer) const { return layer == 0 ? I : P * D; }
};
struct Offsets { size_t ih, hh, pr, bi, br, pe, end; };

Net makeNet(const RNNDesc* d, int inputSize) {
    Net n;
    n.mode = d->mode;
    n.G = d->mode == CUDNN_LSTM ? 4 : d->mode == CUDNN_GRU ? 3 : 1;
    n.S = d->mode == CUDNN_LSTM ? 5 : d->mode == CUDNN_GRU ? 4 : 0;
    n.Q = n.S ? 4 : 1;
    n.H = d->hiddenSize;
    n.proj = d->mode == CUDNN_LSTM && d->projSize > 0 && d->projSize != d->hiddenSize;
    n.P = n.proj ? d->projSize : d->hiddenSize;
    n.I = inputSize;
    n.L = d->numLayers;
    n.D = d->dirMode == CUDNN_BIDIRECTIONAL ? 2 : 1;
    n.skip = d->inputMode == CUDNN_SKIP_INPUT;
    n.biasIn = d->biasMode == CUDNN_RNN_DOUBLE_BIAS || d->biasMode == CUDNN_RNN_SINGLE_INP_BIAS;
    n.biasRec = d->biasMode == CUDNN_RNN_DOUBLE_BIAS || d->biasMode == CUDNN_RNN_SINGLE_REC_BIAS;
    n.peep = d->peephole && d->mode == CUDNN_LSTM;
    n.clip = d->clipMode == CUDNN_RNN_CLIP_MINMAX && d->mode == CUDNN_LSTM;
    n.lo = d->lclip;
    n.hi = d->rclip;
    return n;
}
Offsets offsetsOf(const Net& n, int pseudo) {
    Offsets o{};
    size_t at = 0;
    for (int p = 0; p <= pseudo; ++p) {
        const int l = p / n.D;
        const size_t GH = static_cast<size_t>(n.G) * n.H;
        o.ih = kNone; o.pr = kNone; o.bi = kNone; o.br = kNone; o.pe = kNone;
        if (!(n.skip && l == 0)) { o.ih = at; at += GH * n.inputOf(l); }
        o.hh = at; at += GH * n.P;
        if (n.proj) { o.pr = at; at += static_cast<size_t>(n.P) * n.H; }
        if (n.biasIn) { o.bi = at; at += GH; }
        if (n.biasRec) { o.br = at; at += GH; }
        if (n.peep) { o.pe = at; at += 3 * static_cast<size_t>(n.H); }
        o.end = at;
    }
    return o;
}
size_t weightCount(const Net& n) { return offsetsOf(n, n.L * n.D - 1).end; }

// The reserve space's blocks, in elements.
struct Reserve {
    size_t TB, out, gates, grads, dproj, c0, stride, inputs, total;
    Reserve(const Net& n, size_t T, size_t B) {
        TB = T * B;
        size_t at = 0;
        out = at; at += TB * n.P;
        gates = at; at += TB * n.S * n.H;
        grads = at; at += TB * n.Q * n.H;
        dproj = at; if (n.proj) at += TB * n.P;
        c0 = at; if (n.mode == CUDNN_LSTM) at += B * n.H;
        stride = at;
        inputs = stride * n.L * n.D;
        total = inputs + static_cast<size_t>(n.L - 1) * 2 * TB * n.P * n.D;
    }
};
size_t realSize(cudnnDataType_t t) { return t == CUDNN_DATA_DOUBLE ? sizeof(double) : sizeof(float); }
bool rnnType(cudnnDataType_t t) {
    return t == CUDNN_DATA_FLOAT || t == CUDNN_DATA_HALF || t == CUDNN_DATA_BFLOAT16 || t == CUDNN_DATA_DOUBLE;
}

template <typename R>
void load(R* dst, cudnnDataType_t t, const void* p, size_t off, size_t n) {
    if (t == (std::is_same<R, double>::value ? CUDNN_DATA_DOUBLE : CUDNN_DATA_FLOAT))
        std::memcpy(dst, static_cast<const R*>(p) + off, n * sizeof(R));
    else
        for (size_t i = 0; i < n; ++i) dst[i] = static_cast<R>(dnnLoad(t, p, static_cast<long long>(off + i)));
}
template <typename R>
void store(const R* src, cudnnDataType_t t, void* p, size_t off, size_t n) {
    if (t == (std::is_same<R, double>::value ? CUDNN_DATA_DOUBLE : CUDNN_DATA_FLOAT))
        std::memcpy(static_cast<R*>(p) + off, src, n * sizeof(R));
    else
        for (size_t i = 0; i < n; ++i) dnnStore(t, p, static_cast<long long>(off + i), src[i]);
}

// Where time step t of sequence n is in a sequence tensor, in elements.
class SeqMap {
public:
    explicit SeqMap(const cudnnRNNDataStruct& d) : d_(d) {
        if (d.layout != CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_PACKED) return;
        first_.resize(static_cast<size_t>(d.maxSeqLength) + 1, 0);
        for (int t = 0; t < d.maxSeqLength; ++t) {
            size_t b = 0;
            for (int len : d.seqLengthArray) b += len > t;
            first_[t + 1] = first_[t] + b;
        }
    }
    size_t at(int t, int n) const {
        const size_t v = static_cast<size_t>(d_.vectorSize);
        switch (d_.layout) {
        case CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_PACKED: return (first_[t] + n) * v;
        case CUDNN_RNN_DATA_LAYOUT_BATCH_MAJOR_UNPACKED: return (static_cast<size_t>(n) * d_.maxSeqLength + t) * v;
        default: return (static_cast<size_t>(t) * d_.batchSize + n) * v;
        }
    }
private:
    const cudnnRNNDataStruct& d_;
    std::vector<size_t> first_;
};
cudnnStatus_t checkData(const cudnnRNNDataStruct* d) {
    if (!d || d->maxSeqLength <= 0 || d->batchSize <= 0 || d->vectorSize <= 0) return CUDNN_STATUS_BAD_PARAM;
    if (!rnnType(d->dataType)) return CUDNN_STATUS_NOT_SUPPORTED;
    return CUDNN_STATUS_SUCCESS;
}
template <typename R>
void readSeq(std::vector<R>& dst, const cudnnRNNDataStruct& d, const void* p) {
    const SeqMap m(d);
    const size_t V = d.vectorSize;
    dst.assign(static_cast<size_t>(d.maxSeqLength) * d.batchSize * V, R(0));
    for (int n = 0; n < d.batchSize; ++n)
        for (int t = 0; t < d.seqLengthArray[n]; ++t)
            load(dst.data() + (static_cast<size_t>(t) * d.batchSize + n) * V, d.dataType, p, m.at(t, n), V);
}
// The padding of an unpacked layout becomes `fill`.
template <typename R>
void writeSeq(const std::vector<R>& src, const cudnnRNNDataStruct& d, void* p, double fill) {
    const SeqMap m(d);
    const size_t V = d.vectorSize;
    const std::vector<R> pad(V, static_cast<R>(fill));
    for (int n = 0; n < d.batchSize; ++n)
        for (int t = 0; t < d.maxSeqLength; ++t) {
            const bool in = t < d.seqLengthArray[n];
            if (!in && d.layout == CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_PACKED) continue;
            store(in ? src.data() + (static_cast<size_t>(t) * d.batchSize + n) * V : pad.data(), d.dataType, p, m.at(t, n), V);
        }
}

// y += A x, x a vector of `cols`; and y += A^T x, x a vector of `rows`.
template <typename R>
void gemv(const R* A, int rows, int cols, const R* x, R* y) {
    for (int i = 0; i < rows; ++i) {
        const R* a = A + static_cast<size_t>(i) * cols;
        R s = 0;
#ifdef _OPENMP
#pragma omp simd reduction(+ : s)
#endif
        for (int k = 0; k < cols; ++k) s += a[k] * x[k];
        y[i] += s;
    }
}
template <typename R>
void gemvT(const R* A, int rows, int cols, const R* x, R* y) {
    for (int i = 0; i < rows; ++i) {
        const R* a = A + static_cast<size_t>(i) * cols;
        const R v = x[i];
        if (v == R(0)) continue;
        for (int k = 0; k < cols; ++k) y[k] += a[k] * v;
    }
}
template <typename R> R sigm(R x) { return R(1) / (R(1) + std::exp(-x)); }

// One step of one sequence. h (P) and c (H) are the previous state and become the new one;
// gates (S*H) records what the backward pass needs, or is a scratch of that size.
template <typename R>
void cell(const Net& n, const Offsets& o, const R* w, int li, const R* x, R* h, R* c, R* gates, R* tmp) {
    const int H = n.H, GH = n.G * n.H;
    R* in = tmp;          // the input's part of the pre-activations
    R* rec = tmp + GH;    // the recurrent part
    std::fill(tmp, tmp + 2 * GH, R(0));
    if (o.ih == kNone) for (int g = 0; g < n.G; ++g) std::memcpy(in + g * H, x, H * sizeof(R));
    else gemv(w + o.ih, GH, li, x, in);
    gemv(w + o.hh, GH, n.P, h, rec);
    if (o.bi != kNone) for (int j = 0; j < GH; ++j) in[j] += w[o.bi + j];
    if (o.br != kNone) for (int j = 0; j < GH; ++j) rec[j] += w[o.br + j];
    if (n.mode == CUDNN_LSTM) {
        R* hf = tmp + 2 * GH;
        const R* pe = o.pe != kNone ? w + o.pe : nullptr;
        for (int j = 0; j < H; ++j) {
            const R cp = c[j];
            const R i = sigm(in[j] + rec[j] + (pe ? pe[j] * cp : R(0)));
            const R f = sigm(in[H + j] + rec[H + j] + (pe ? pe[H + j] * cp : R(0)));
            const R g = std::tanh(in[2 * H + j] + rec[2 * H + j]);
            R cn = f * cp + i * g;
            if (n.clip) {
                if (cn < static_cast<R>(n.lo) || std::isnan(cn)) cn = static_cast<R>(n.lo);
                if (cn > static_cast<R>(n.hi)) cn = static_cast<R>(n.hi);
            }
            const R out = sigm(in[3 * H + j] + rec[3 * H + j] + (pe ? pe[2 * H + j] * cn : R(0)));
            gates[j] = i; gates[H + j] = f; gates[2 * H + j] = g; gates[3 * H + j] = out; gates[4 * H + j] = cn;
            c[j] = cn;
            hf[j] = out * std::tanh(cn);
        }
        if (!n.proj) { std::memcpy(h, hf, H * sizeof(R)); return; }
        std::fill(h, h + n.P, R(0));
        gemv(w + o.pr, n.P, H, hf, h);
    } else if (n.mode == CUDNN_GRU) {
        for (int j = 0; j < H; ++j) {
            const R r = sigm(in[j] + rec[j]), z = sigm(in[H + j] + rec[H + j]);
            const R m = std::tanh(in[2 * H + j] + r * rec[2 * H + j]);
            gates[j] = r; gates[H + j] = z; gates[2 * H + j] = m; gates[3 * H + j] = rec[2 * H + j];
            h[j] = (R(1) - z) * m + z * h[j];
        }
    } else {
        for (int j = 0; j < H; ++j) {
            const R s = in[j] + rec[j];
            h[j] = n.mode == CUDNN_RNN_RELU ? (s > R(0) ? s : R(0)) : std::tanh(s);
        }
    }
}

// The operands of a forward or backward-data call, whichever entry point it came through.
struct States { cudnnDataType_t type; const void *h, *c; void *hOut, *cOut; };

template <typename R>
cudnnStatus_t forward(const Net& n, const cudnnRNNDataStruct& xd, const void* x, const cudnnRNNDataStruct& yd, void* y,
                      const States& st, cudnnDataType_t wType, const void* weights, DropoutDesc* drop, R* rsv) {
    const int T = xd.maxSeqLength, B = xd.batchSize;
    const size_t TB = static_cast<size_t>(T) * B;
    const Reserve rs(n, T, B);
    std::vector<R> w(weightCount(n)), in, out;
    load(w.data(), wType, weights, 0, w.size());
    readSeq(in, xd, x);
    for (int l = 0; l < n.L; ++l) {
        const int li = n.inputOf(l), V = n.P * n.D;
        out.assign(TB * V, R(0));
        for (int d = 0; d < n.D; ++d) {
            const int p = l * n.D + d;
            const Offsets o = offsetsOf(n, p);
            R* block = rsv ? rsv + rs.stride * p : nullptr;
#ifdef _OPENMP
#pragma omp parallel for if (B > 1 && TB * static_cast<size_t>(n.H) * (li + n.P) > 65536)
#endif
            for (int b = 0; b < B; ++b) {
                std::vector<R> h(n.P, R(0)), c(n.H, R(0)), scratch(static_cast<size_t>(n.S) * n.H + 1), tmp((2 * static_cast<size_t>(n.G) + 1) * n.H);
                const size_t sh = (static_cast<size_t>(p) * B + b);
                if (st.h) load(h.data(), st.type, st.h, sh * n.P, n.P);
                if (n.mode == CUDNN_LSTM && st.c) load(c.data(), st.type, st.c, sh * n.H, n.H);
                if (block && n.mode == CUDNN_LSTM) std::memcpy(block + rs.c0 + static_cast<size_t>(b) * n.H, c.data(), n.H * sizeof(R));
                const int len = xd.seqLengthArray[b];
                for (int k = 0; k < len; ++k) {
                    const int t = d ? len - 1 - k : k;
                    const size_t e = static_cast<size_t>(t) * B + b;
                    cell(n, o, w.data(), li, in.data() + e * li, h.data(), c.data(),
                         block ? block + rs.gates + e * n.S * n.H : scratch.data(), tmp.data());
                    std::memcpy(out.data() + e * V + static_cast<size_t>(d) * n.P, h.data(), n.P * sizeof(R));
                    if (block) std::memcpy(block + rs.out + e * n.P, h.data(), n.P * sizeof(R));
                }
                if (st.hOut) store(h.data(), st.type, st.hOut, sh * n.P, n.P);
                if (n.mode == CUDNN_LSTM && st.cOut) store(c.data(), st.type, st.cOut, sh * n.H, n.H);
            }
        }
        if (l + 1 < n.L && rsv) {   // training: dropout between the layers
            const DnnDropoutMask m = dnnNextMask(drop && drop->dropout > 0.0f ? drop : nullptr);
            R* keep = rsv + rs.inputs + static_cast<size_t>(l) * 2 * TB * V;
            const R scale = static_cast<R>(m.scale());
            for (size_t i = 0; i < TB * V; ++i) {
                keep[TB * V + i] = m.keep(i) ? scale : R(0);
                keep[i] = out[i] *= keep[TB * V + i];
            }
        }
        in.swap(out);
    }
    writeSeq(in, yd, y, yd.paddingFill);
    return CUDNN_STATUS_SUCCESS;
}

template <typename R>
cudnnStatus_t backwardData(const Net& n, const cudnnRNNDataStruct& yd, const void* dy, const cudnnRNNDataStruct& xd, void* dx,
                           const States& st, const void* hx, const void* cx, cudnnDataType_t wType, const void* weights, R* rsv) {
    (void)cx;   // the forward pass kept it in the reserve space
    const int T = xd.maxSeqLength, B = xd.batchSize, H = n.H;
    const size_t TB = static_cast<size_t>(T) * B;
    const Reserve rs(n, T, B);
    std::vector<R> w(weightCount(n)), up, down;
    load(w.data(), wType, weights, 0, w.size());
    readSeq(up, yd, dy);
    const int V = n.P * n.D;
    for (int l = n.L - 1; l >= 0; --l) {
        const int li = n.inputOf(l);
        down.assign(TB * li, R(0));
        for (int d = 0; d < n.D; ++d) {
            const int p = l * n.D + d;
            const Offsets o = offsetsOf(n, p);
            R* block = rsv + rs.stride * p;
#ifdef _OPENMP
#pragma omp parallel for if (B > 1 && TB * static_cast<size_t>(H) * (li + n.P) > 65536)
#endif
            for (int b = 0; b < B; ++b) {
                std::vector<R> dh(n.P, R(0)), dc(H, R(0)), dhf(H), prev(n.P), h0(n.P, R(0)), rec(static_cast<size_t>(n.G) * H);
                const size_t sh = static_cast<size_t>(p) * B + b;
                if (st.h) load(dh.data(), st.type, st.h, sh * n.P, n.P);
                if (n.mode == CUDNN_LSTM && st.c) load(dc.data(), st.type, st.c, sh * H, H);
                if (hx) load(h0.data(), st.type, hx, sh * n.P, n.P);
                const int len = xd.seqLengthArray[b];
                for (int k = len - 1; k >= 0; --k) {
                    const int t = d ? len - 1 - k : k, tp = d ? t + 1 : t - 1;
                    const size_t e = static_cast<size_t>(t) * B + b, ep = static_cast<size_t>(tp) * B + b;
                    const R* g = block + rs.gates + e * n.S * H;
                    R* q = block + rs.grads + e * n.Q * H;
                    const R* dyt = up.data() + e * V + static_cast<size_t>(d) * n.P;
                    for (int j = 0; j < n.P; ++j) dh[j] += dyt[j];
                    if (n.proj) {
                        std::memcpy(block + rs.dproj + e * n.P, dh.data(), n.P * sizeof(R));
                        std::fill(dhf.begin(), dhf.end(), R(0));
                        gemvT(w.data() + o.pr, n.P, H, dh.data(), dhf.data());
                    } else {
                        dhf = dh;
                    }
                    std::fill(prev.begin(), prev.end(), R(0));
                    const R* recGrad = q;   // the gradient of the recurrent products
                    if (n.mode == CUDNN_LSTM) {
                        const R* cp = k > 0 ? block + rs.gates + ep * n.S * H + 4 * static_cast<size_t>(H)
                                            : block + rs.c0 + static_cast<size_t>(b) * H;
                        const R* pe = o.pe != kNone ? w.data() + o.pe : nullptr;
                        for (int j = 0; j < H; ++j) {
                            const R i = g[j], f = g[H + j], m = g[2 * H + j], u = g[3 * H + j], c = g[4 * H + j];
                            const R th = std::tanh(c);
                            const R du = dhf[j] * th * u * (R(1) - u);
                            R dct = dc[j] + dhf[j] * u * (R(1) - th * th) + (pe ? du * pe[2 * H + j] : R(0));
                            if (n.clip && (c <= static_cast<R>(n.lo) || c >= static_cast<R>(n.hi))) dct = R(0);   // clamped: constant
                            const R di = dct * m * i * (R(1) - i), df = dct * cp[j] * f * (R(1) - f);
                            q[j] = di; q[H + j] = df; q[2 * H + j] = dct * i * (R(1) - m * m); q[3 * H + j] = du;
                            dc[j] = dct * f + (pe ? di * pe[j] + df * pe[H + j] : R(0));
                        }
                    } else if (n.mode == CUDNN_GRU) {
                        const R* hp = k > 0 ? block + rs.out + ep * n.P : h0.data();
                        for (int j = 0; j < H; ++j) {
                            const R r = g[j], z = g[H + j], m = g[2 * H + j];
                            const R dm = dhf[j] * (R(1) - z) * (R(1) - m * m);
                            q[j] = dm * g[3 * H + j] * r * (R(1) - r);
                            q[H + j] = dhf[j] * (hp[j] - m) * z * (R(1) - z);
                            q[2 * H + j] = dm;
                            q[3 * H + j] = dm * r;
                            prev[j] = dhf[j] * z;
                        }
                        std::memcpy(rec.data(), q, 2 * static_cast<size_t>(H) * sizeof(R));
                        std::memcpy(rec.data() + 2 * static_cast<size_t>(H), q + 3 * static_cast<size_t>(H), H * sizeof(R));
                        recGrad = rec.data();
                    } else {
                        const R* h = block + rs.out + e * n.P;
                        for (int j = 0; j < H; ++j)
                            q[j] = n.mode == CUDNN_RNN_RELU ? (h[j] > R(0) ? dhf[j] : R(0)) : dhf[j] * (R(1) - h[j] * h[j]);
                    }
                    R* dxt = down.data() + e * li;   // the two directions add up: one runs after the other
                    if (o.ih == kNone) for (int s = 0; s < n.G; ++s) for (int j = 0; j < H; ++j) dxt[j] += q[s * H + j];
                    else gemvT(w.data() + o.ih, n.G * H, li, q, dxt);
                    gemvT(w.data() + o.hh, n.G * H, n.P, recGrad, prev.data());
                    dh = prev;
                }
                if (st.hOut) store(dh.data(), st.type, st.hOut, sh * n.P, n.P);
                if (n.mode == CUDNN_LSTM && st.cOut) store(dc.data(), st.type, st.cOut, sh * H, H);
            }
        }
        if (l > 0) {
            const R* keep = rsv + rs.inputs + static_cast<size_t>(l - 1) * 2 * TB * V + TB * V;
            for (size_t i = 0; i < TB * V; ++i) down[i] *= keep[i];
        }
        up.swap(down);
    }
    writeSeq(up, xd, dx, 0.0);
    return CUDNN_STATUS_SUCCESS;
}

template <typename R>
cudnnStatus_t backwardWeights(const Net& n, const cudnnRNNDataStruct& xd, const void* x, cudnnDataType_t hType, const void* hx,
                              cudnnDataType_t wType, void* dweights, bool set, const R* rsv) {
    const int T = xd.maxSeqLength, B = xd.batchSize, H = n.H;
    const size_t TB = static_cast<size_t>(T) * B;
    const Reserve rs(n, T, B);
    std::vector<R> x0, dw(weightCount(n), R(0)), h0(static_cast<size_t>(n.L) * n.D * B * n.P, R(0));
    readSeq(x0, xd, x);
    if (hx) load(h0.data(), hType, hx, 0, h0.size());
    for (int p = 0; p < n.L * n.D; ++p) {
        const int l = p / n.D, d = p % n.D, li = n.inputOf(l);
        const Offsets o = offsetsOf(n, p);
        const R* block = rsv + rs.stride * p;
        const R* in = l == 0 ? x0.data() : rsv + rs.inputs + static_cast<size_t>(l - 1) * 2 * TB * n.P * n.D;
        // Row j of every matrix takes only gate gradient j: the rows are independent.
#ifdef _OPENMP
#pragma omp parallel for if (TB * static_cast<size_t>(H) * (li + n.P) > 65536)
#endif
        for (int row = 0; row < n.G * H; ++row) {
            const int s = row / H, j = row % H;
            const int sRec = n.mode == CUDNN_GRU && s == 2 ? 3 : s;
            R* wi = o.ih != kNone ? &dw[o.ih + static_cast<size_t>(row) * li] : nullptr;
            R* wr = &dw[o.hh + static_cast<size_t>(row) * n.P];
            for (int b = 0; b < B; ++b) {
                const int len = xd.seqLengthArray[b];
                for (int t = 0; t < len; ++t) {
                    const size_t e = static_cast<size_t>(t) * B + b;
                    const int tp = d ? t + 1 : t - 1;
                    const bool first = d ? t == len - 1 : t == 0;
                    const size_t ep = static_cast<size_t>(tp) * B + b;
                    const R* q = block + rs.grads + e * n.Q * H;
                    const R g = q[s * H + j], gr = q[sRec * H + j];
                    const R* hp = first ? &h0[(static_cast<size_t>(p) * B + b) * n.P] : block + rs.out + ep * n.P;
                    const R* xt = in + e * li;
                    if (wi) for (int k = 0; k < li; ++k) wi[k] += g * xt[k];
                    for (int k = 0; k < n.P; ++k) wr[k] += gr * hp[k];
                    if (o.bi != kNone) dw[o.bi + row] += g;
                    if (o.br != kNone) dw[o.br + row] += gr;
                    if (o.pe != kNone && s != 2) {   // i and f see the previous cell, o the new one
                        const R* c = s == 3 ? block + rs.gates + e * n.S * H + 4 * static_cast<size_t>(H)
                                   : first ? block + rs.c0 + static_cast<size_t>(b) * H
                                           : block + rs.gates + ep * n.S * H + 4 * static_cast<size_t>(H);
                        dw[o.pe + static_cast<size_t>(s == 3 ? 2 : s) * H + j] += g * c[j];
                    }
                }
            }
        }
        if (n.proj)
            for (int b = 0; b < B; ++b)
                for (int t = 0; t < xd.seqLengthArray[b]; ++t) {
                    const size_t e = static_cast<size_t>(t) * B + b;
                    const R* g = block + rs.gates + e * n.S * H;
                    const R* dh = block + rs.dproj + e * n.P;
                    for (int i = 0; i < n.P; ++i)
                        for (int k = 0; k < H; ++k)
                            dw[o.pr + static_cast<size_t>(i) * H + k] += dh[i] * g[3 * H + k] * std::tanh(g[4 * H + k]);
                }
    }
    if (!set) {
        std::vector<R> old(dw.size());
        load(old.data(), wType, dweights, 0, old.size());
        for (size_t i = 0; i < dw.size(); ++i) dw[i] += old[i];
    }
    store(dw.data(), wType, dweights, 0, dw.size());
    return CUDNN_STATUS_SUCCESS;
}

// ── The checks the entry points share ────────────────────────────────────────
cudnnStatus_t netOf(cudnnRNNDescriptor_t d, const cudnnRNNDataStruct* xd, const cudnnRNNDataStruct* yd, Net& n) {
    if (!d || d->hiddenSize <= 0 || d->numLayers <= 0) return CUDNN_STATUS_BAD_PARAM;
    if (cudnnStatus_t e = checkData(xd)) return e;
    n = makeNet(d, d->inputSize ? d->inputSize : xd->vectorSize);
    if (xd->vectorSize != n.I || (n.skip && n.I != n.H)) return CUDNN_STATUS_BAD_PARAM;
    if (!yd) return CUDNN_STATUS_SUCCESS;
    if (cudnnStatus_t e = checkData(yd)) return e;
    if (yd->vectorSize != n.P * n.D || yd->batchSize != xd->batchSize || yd->maxSeqLength != xd->maxSeqLength ||
        yd->seqLengthArray != xd->seqLengthArray || yd->dataType != xd->dataType)
        return CUDNN_STATUS_BAD_PARAM;
    return CUDNN_STATUS_SUCCESS;
}
// A state tensor: layers * directions, batch, vector.
cudnnStatus_t checkState(cudnnTensorDescriptor_t d, const Net& n, int batch, int width, cudnnDataType_t type) {
    if (!d) return CUDNN_STATUS_SUCCESS;
    int dims[kDnnDimMax], strides[kDnnDimMax];
    const int nb = dnnTensorShape(d, dims, strides);
    long long rest = 1;
    for (int i = 2; i < nb; ++i) rest *= dims[i];
    if (dims[0] != n.L * n.D || dims[1] != batch || rest != width || d->dtype != type || !dnnTensorPacked(d))
        return CUDNN_STATUS_BAD_PARAM;
    return CUDNN_STATUS_SUCCESS;
}
template <typename F>
cudnnStatus_t byType(cudnnDataType_t t, F&& f) {
    return t == CUDNN_DATA_DOUBLE ? f(static_cast<double*>(nullptr)) : f(static_cast<float*>(nullptr));
}
cudnnStatus_t runForward(cudnnRNNDescriptor_t d, const cudnnRNNDataStruct* xd, const void* x, const cudnnRNNDataStruct* yd,
                         void* y, const States& st, const void* w, size_t wBytes, void* rsv, size_t rsvBytes) {
    Net n;
    if (cudnnStatus_t e = netOf(d, xd, yd, n)) return e;
    if (!x || !y || !w) return CUDNN_STATUS_BAD_PARAM;
    const cudnnDataType_t t = xd->dataType;
    if (wBytes && wBytes < weightCount(n) * dnnTypeSize(t)) return CUDNN_STATUS_BAD_PARAM;
    if (rsv && rsvBytes < Reserve(n, xd->maxSeqLength, xd->batchSize).total * realSize(t)) return CUDNN_STATUS_BAD_PARAM;
    return byType(t, [&](auto* r) {
        using R = typename std::remove_pointer<decltype(r)>::type;
        return forward<R>(n, *xd, x, *yd, y, st, t, w, d->dropoutDesc, static_cast<R*>(rsv));
    });
}
cudnnStatus_t runBackwardData(cudnnRNNDescriptor_t d, const cudnnRNNDataStruct* yd, const void* dy, const cudnnRNNDataStruct* xd,
                              void* dx, const States& st, const void* hx, const void* cx, const void* w, size_t wBytes,
                              void* rsv, size_t rsvBytes) {
    Net n;
    if (cudnnStatus_t e = netOf(d, xd, yd, n)) return e;
    if (!dy || !dx || !w || !rsv) return CUDNN_STATUS_BAD_PARAM;
    const cudnnDataType_t t = xd->dataType;
    if (wBytes && wBytes < weightCount(n) * dnnTypeSize(t)) return CUDNN_STATUS_BAD_PARAM;
    if (rsvBytes < Reserve(n, xd->maxSeqLength, xd->batchSize).total * realSize(t)) return CUDNN_STATUS_BAD_PARAM;
    return byType(t, [&](auto* r) {
        using R = typename std::remove_pointer<decltype(r)>::type;
        return backwardData<R>(n, *yd, dy, *xd, dx, st, hx, cx, t, w, static_cast<R*>(rsv));
    });
}
cudnnStatus_t runBackwardWeights(cudnnRNNDescriptor_t d, const cudnnRNNDataStruct* xd, const void* x, const void* hx, void* dw,
                                 size_t wBytes, bool set, const void* rsv, size_t rsvBytes) {
    Net n;
    if (cudnnStatus_t e = netOf(d, xd, nullptr, n)) return e;
    if (!x || !dw || !rsv) return CUDNN_STATUS_BAD_PARAM;
    const cudnnDataType_t t = xd->dataType;
    if (wBytes && wBytes < weightCount(n) * dnnTypeSize(t)) return CUDNN_STATUS_BAD_PARAM;
    if (rsvBytes < Reserve(n, xd->maxSeqLength, xd->batchSize).total * realSize(t)) return CUDNN_STATUS_BAD_PARAM;
    return byType(t, [&](auto* r) {
        using R = typename std::remove_pointer<decltype(r)>::type;
        return backwardWeights<R>(n, *xd, x, t, hx, t, dw, set, static_cast<const R*>(rsv));
    });
}
// The sequence tensor of the calls that take one descriptor per time step: step t holds the
// first n_t sequences (n_t never grows), the steps one after the other.
cudnnStatus_t stepsData(const cudnnTensorDescriptor_t* steps, int T, cudnnRNNDataStruct& out) {
    if (!steps || T <= 0) return CUDNN_STATUS_BAD_PARAM;
    for (int t = 0; t < T; ++t)
        if (!steps[t] || steps[t]->n <= 0 || (t && steps[t]->n > steps[t - 1]->n)) return CUDNN_STATUS_BAD_PARAM;
    out.dataType = steps[0]->dtype;
    out.layout = CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_PACKED;
    out.maxSeqLength = T;
    out.batchSize = steps[0]->n;
    out.vectorSize = steps[0]->c * steps[0]->h * steps[0]->w;
    out.seqLengthArray.assign(out.batchSize, 0);
    for (int t = 0; t < T; ++t)
        for (int b = 0; b < steps[t]->n; ++b) ++out.seqLengthArray[b];
    return CUDNN_STATUS_SUCCESS;
}
// The same, with the vector size the network gives it (y may be described as x's shape).
cudnnRNNDataStruct outputLike(const RNNDesc* d, const cudnnRNNDataStruct& x) {
    cudnnRNNDataStruct y = x;
    const Net n = makeNet(d, x.vectorSize);
    y.vectorSize = n.P * n.D;
    return y;
}

}  // namespace

extern "C" {

// ── Descriptors ──────────────────────────────────────────────────────────────
cudnnStatus_t cudnnCreateRNNDescriptor(cudnnRNNDescriptor_t* desc)
{
  VGRE_HOST_ACCESS();
    if (!desc) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    *desc = new RNNDesc;
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}
cudnnStatus_t cudnnDestroyRNNDescriptor(cudnnRNNDescriptor_t desc)
{
  VGRE_HOST_ACCESS();
    delete desc;
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}
cudnnStatus_t cudnnSetRNNDescriptor_v8(cudnnRNNDescriptor_t d, cudnnRNNAlgo_t algo, cudnnRNNMode_t cellMode,
    cudnnRNNBiasMode_t biasMode, cudnnDirectionMode_t dirMode, cudnnRNNInputMode_t inputMode, cudnnDataType_t dataType,
    cudnnDataType_t mathPrec, cudnnMathType_t mathType, int32_t inputSize, int32_t hiddenSize, int32_t projSize,
    int32_t numLayers, cudnnDropoutDescriptor_t dropoutDesc, uint32_t auxFlags)
{
  VGRE_HOST_ACCESS();
    if (!d || algo < CUDNN_RNN_ALGO_STANDARD || algo >= CUDNN_RNN_ALGO_COUNT || cellMode < CUDNN_RNN_RELU ||
        cellMode > CUDNN_GRU || biasMode < CUDNN_RNN_NO_BIAS || biasMode > CUDNN_RNN_SINGLE_REC_BIAS ||
        (dirMode != CUDNN_UNIDIRECTIONAL && dirMode != CUDNN_BIDIRECTIONAL) ||
        (inputMode != CUDNN_LINEAR_INPUT && inputMode != CUDNN_SKIP_INPUT) || inputSize <= 0 || hiddenSize <= 0 ||
        numLayers <= 0 || projSize < 0 || projSize > hiddenSize)
        return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    if (cellMode != CUDNN_LSTM && projSize != 0 && projSize != hiddenSize) return vgre_dnn::done(__func__, CUDNN_STATUS_NOT_SUPPORTED);
    if (inputMode == CUDNN_SKIP_INPUT && inputSize != hiddenSize) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    if (!rnnType(dataType)) return vgre_dnn::done(__func__, CUDNN_STATUS_NOT_SUPPORTED);
    const bool half = dataType == CUDNN_DATA_HALF || dataType == CUDNN_DATA_BFLOAT16;
    if (mathPrec != dataType && !(half && mathPrec == CUDNN_DATA_FLOAT)) return vgre_dnn::done(__func__, CUDNN_STATUS_NOT_SUPPORTED);
    const RNNDesc old = *d;
    *d = RNNDesc();
    d->algo = algo; d->mode = cellMode; d->biasMode = biasMode; d->dirMode = dirMode; d->inputMode = inputMode;
    d->dataType = dataType; d->mathPrec = mathPrec; d->mathType = mathType;
    d->inputSize = inputSize; d->hiddenSize = hiddenSize; d->projSize = projSize; d->numLayers = numLayers;
    d->dropoutDesc = dropoutDesc; d->auxFlags = auxFlags;
    d->clipMode = old.clipMode; d->clipNanOpt = old.clipNanOpt; d->lclip = old.lclip; d->rclip = old.rclip;
    d->peephole = old.peephole;
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}
cudnnStatus_t cudnnGetRNNDescriptor_v8(cudnnRNNDescriptor_t d, cudnnRNNAlgo_t* algo, cudnnRNNMode_t* cellMode,
    cudnnRNNBiasMode_t* biasMode, cudnnDirectionMode_t* dirMode, cudnnRNNInputMode_t* inputMode, cudnnDataType_t* dataType,
    cudnnDataType_t* mathPrec, cudnnMathType_t* mathType, int32_t* inputSize, int32_t* hiddenSize, int32_t* projSize,
    int32_t* numLayers, cudnnDropoutDescriptor_t* dropoutDesc, uint32_t* auxFlags)
{
  VGRE_HOST_ACCESS();
    if (!d) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    if (algo) *algo = d->algo;
    if (cellMode) *cellMode = d->mode;
    if (biasMode) *biasMode = d->biasMode;
    if (dirMode) *dirMode = d->dirMode;
    if (inputMode) *inputMode = d->inputMode;
    if (dataType) *dataType = d->dataType;
    if (mathPrec) *mathPrec = d->mathPrec;
    if (mathType) *mathType = d->mathType;
    if (inputSize) *inputSize = d->inputSize;
    if (hiddenSize) *hiddenSize = d->hiddenSize;
    if (projSize) *projSize = d->projSize;
    if (numLayers) *numLayers = d->numLayers;
    if (dropoutDesc) *dropoutDesc = d->dropoutDesc;
    if (auxFlags) *auxFlags = d->auxFlags;
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}
// The descriptor of cuDNN 5 to 7: the input size comes from x, the biases are double.
cudnnStatus_t cudnnSetRNNDescriptor(cudnnRNNDescriptor_t d, int hiddenSize, int numLayers, cudnnDropoutDescriptor_t dropoutDesc,
    cudnnRNNInputMode_t inputMode, cudnnDirectionMode_t direction, cudnnRNNMode_t mode, cudnnDataType_t dataType)
{
  VGRE_HOST_ACCESS();
    if (!d || hiddenSize <= 0 || numLayers <= 0 || mode < CUDNN_RNN_RELU || mode > CUDNN_GRU) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    if ((inputMode != CUDNN_LINEAR_INPUT && inputMode != CUDNN_SKIP_INPUT) ||
        (direction != CUDNN_UNIDIRECTIONAL && direction != CUDNN_BIDIRECTIONAL))
        return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    if (!rnnType(dataType)) return vgre_dnn::done(__func__, CUDNN_STATUS_NOT_SUPPORTED);
    d->hiddenSize = hiddenSize; d->numLayers = numLayers; d->dropoutDesc = dropoutDesc; d->inputMode = inputMode;
    d->dirMode = direction; d->mode = mode; d->dataType = d->mathPrec = dataType;
    d->biasMode = CUDNN_RNN_DOUBLE_BIAS; d->projSize = 0; d->inputSize = 0;
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}

// The LSTM cell state is clamped to [lclip, rclip] after every step.
cudnnStatus_t cudnnRNNSetClip_v8(cudnnRNNDescriptor_t d, cudnnRNNClipMode_t clipMode, cudnnNanPropagation_t clipNanOpt,
    double lclip, double rclip)
{
  VGRE_HOST_ACCESS();
    if (!d || (clipMode != CUDNN_RNN_CLIP_NONE && clipMode != CUDNN_RNN_CLIP_MINMAX) || !isSupportedNanPropagation(clipNanOpt))
        return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    if (clipMode == CUDNN_RNN_CLIP_MINMAX && !(lclip <= rclip)) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    d->clipMode = clipMode; d->clipNanOpt = clipNanOpt; d->lclip = lclip; d->rclip = rclip;
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}
cudnnStatus_t cudnnRNNSetClip_v9(cudnnRNNDescriptor_t d, cudnnRNNClipMode_t clipMode, double lclip, double rclip)
{
  VGRE_HOST_ACCESS();
    return cudnnRNNSetClip_v8(d, clipMode, CUDNN_NOT_PROPAGATE_NAN, lclip, rclip);
}
cudnnStatus_t cudnnRNNGetClip_v8(cudnnRNNDescriptor_t d, cudnnRNNClipMode_t* clipMode, cudnnNanPropagation_t* clipNanOpt,
    double* lclip, double* rclip)
{
  VGRE_HOST_ACCESS();
    if (!d) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    if (clipMode) *clipMode = d->clipMode;
    if (clipNanOpt) *clipNanOpt = d->clipNanOpt;
    if (lclip) *lclip = d->lclip;
    if (rclip) *rclip = d->rclip;
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}
cudnnStatus_t cudnnRNNGetClip_v9(cudnnRNNDescriptor_t d, cudnnRNNClipMode_t* clipMode, double* lclip, double* rclip)
{
  VGRE_HOST_ACCESS();
    return cudnnRNNGetClip_v8(d, clipMode, nullptr, lclip, rclip);
}

// VGRE's extension: the LSTM's i and f gates see the previous cell state, o the new one, through
// diagonal weights p_i, p_f, p_o (3 * H more weights per pseudo-layer, after its biases).
cudnnStatus_t cudnnRNNSetPeephole(cudnnRNNDescriptor_t desc, int enable)
{
  VGRE_HOST_ACCESS();
    if (!desc) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    desc->peephole = enable != 0;
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}
cudnnStatus_t cudnnRNNGetPeephole(cudnnRNNDescriptor_t desc, int* enable)
{
  VGRE_HOST_ACCESS();
    if (!desc || !enable) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    *enable = desc->peephole ? 1 : 0;
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}

cudnnStatus_t cudnnCreateRNNDataDescriptor(cudnnRNNDataDescriptor_t* d)
{
  VGRE_HOST_ACCESS();
    if (!d) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    *d = new cudnnRNNDataStruct;
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}
cudnnStatus_t cudnnDestroyRNNDataDescriptor(cudnnRNNDataDescriptor_t d)
{
  VGRE_HOST_ACCESS();
    delete d;
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}
// seqLengthArray is copied; paddingFill points to one value of dataType (null: zero).
cudnnStatus_t cudnnSetRNNDataDescriptor(cudnnRNNDataDescriptor_t d, cudnnDataType_t dataType, cudnnRNNDataLayout_t layout,
    int maxSeqLength, int batchSize, int vectorSize, const int seqLengthArray[], void* paddingFill)
{
  VGRE_DNN_OPERANDS(seqLengthArray, paddingFill);
    if (!d || !seqLengthArray || maxSeqLength <= 0 || batchSize <= 0 || vectorSize <= 0 ||
        layout < CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_UNPACKED || layout > CUDNN_RNN_DATA_LAYOUT_BATCH_MAJOR_UNPACKED)
        return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    if (!rnnType(dataType)) return vgre_dnn::done(__func__, CUDNN_STATUS_NOT_SUPPORTED);
    for (int i = 0; i < batchSize; ++i) {
        if (seqLengthArray[i] < 0 || seqLengthArray[i] > maxSeqLength) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
        // the packed layout holds the sequences longest first
        if (layout == CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_PACKED && i && seqLengthArray[i] > seqLengthArray[i - 1])
            return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    }
    d->dataType = dataType;
    d->layout = layout;
    d->maxSeqLength = maxSeqLength;
    d->batchSize = batchSize;
    d->vectorSize = vectorSize;
    d->seqLengthArray.assign(seqLengthArray, seqLengthArray + batchSize);
    d->paddingFill = paddingFill ? dnnLoad(dataType, paddingFill, 0) : 0.0;
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}
cudnnStatus_t cudnnGetRNNDataDescriptor(cudnnRNNDataDescriptor_t d, cudnnDataType_t* dataType, cudnnRNNDataLayout_t* layout,
    int* maxSeqLength, int* batchSize, int* vectorSize, int arrayLengthRequested, int seqLengthArray[], void* paddingFill)
{
  VGRE_HOST_ACCESS();
    if (!d || arrayLengthRequested < 0) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    if (dataType) *dataType = d->dataType;
    if (layout) *layout = d->layout;
    if (maxSeqLength) *maxSeqLength = d->maxSeqLength;
    if (batchSize) *batchSize = d->batchSize;
    if (vectorSize) *vectorSize = d->vectorSize;
    if (seqLengthArray)
        for (int i = 0; i < arrayLengthRequested && i < static_cast<int>(d->seqLengthArray.size()); ++i)
            seqLengthArray[i] = d->seqLengthArray[i];
    if (paddingFill) dnnStore(d->dataType, paddingFill, 0, d->paddingFill);
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}

// ── The cuDNN 8 interface ────────────────────────────────────────────────────
// Nothing is compiled ahead of a call: a network that can run is built.
cudnnStatus_t cudnnBuildRNNDynamic(cudnnHandle_t handle, cudnnRNNDescriptor_t rnnDesc, int miniBatch)
{
  VGRE_HOST_ACCESS();
    if (!handle || !rnnDesc || miniBatch <= 0 || rnnDesc->hiddenSize <= 0) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    return vgre_dnn::done(__func__, rnnDesc->algo == CUDNN_RNN_ALGO_PERSIST_DYNAMIC ? CUDNN_STATUS_SUCCESS : CUDNN_STATUS_BAD_PARAM);
}
cudnnStatus_t cudnnGetRNNTempSpaceSizes(cudnnHandle_t handle, cudnnRNNDescriptor_t rnnDesc, cudnnForwardMode_t fwdMode,
    cudnnRNNDataDescriptor_t xDesc, size_t* workSpaceSize, size_t* reserveSpaceSize)
{
  VGRE_DNN_OPERANDS(vgre_dnn::rnn(rnnDesc), workSpaceSize, reserveSpaceSize);
    Net n;
    if (!handle) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    if (cudnnStatus_t e = netOf(rnnDesc, xDesc, nullptr, n)) return vgre_dnn::done(__func__, e);
    if (workSpaceSize) *workSpaceSize = 64;   // the working memory is the call's own; callers allocate this
    if (reserveSpaceSize)
        *reserveSpaceSize = fwdMode == CUDNN_FWD_MODE_TRAINING
            ? Reserve(n, xDesc->maxSeqLength, xDesc->batchSize).total * realSize(xDesc->dataType) : 0;
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}
cudnnStatus_t cudnnGetRNNWeightSpaceSize(cudnnHandle_t handle, cudnnRNNDescriptor_t rnnDesc, size_t* weightSpaceSize)
{
  VGRE_DNN_OPERANDS(vgre_dnn::rnn(rnnDesc), weightSpaceSize);
    if (!handle || !rnnDesc || !weightSpaceSize || rnnDesc->inputSize <= 0) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    *weightSpaceSize = weightCount(makeNet(rnnDesc, rnnDesc->inputSize)) * dnnTypeSize(rnnDesc->dataType);
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}
// linLayerID: 0 .. G-1 the matrices on the input (LSTM i, f, new cell, o; GRU r, z, new memory),
// G .. 2G-1 those on the previous output, 2G the projection. Shapes: 1 x rows x cols, bias
// 1 x H x 1. What the network does not have: a null address and a descriptor of 0 dims.
cudnnStatus_t cudnnGetRNNWeightParams(cudnnHandle_t handle, cudnnRNNDescriptor_t rnnDesc, int32_t pseudoLayer,
    size_t weightSpaceSize, const void* weightSpace, int32_t linLayerID, cudnnTensorDescriptor_t mDesc, void** mAddr,
    cudnnTensorDescriptor_t bDesc, void** bAddr)
{
  VGRE_HOST_ACCESS();
    if (!handle || !rnnDesc || !weightSpace || !mDesc || !mAddr || !bDesc || !bAddr || rnnDesc->inputSize <= 0)
        return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    const Net n = makeNet(rnnDesc, rnnDesc->inputSize);
    const cudnnDataType_t type = rnnDesc->dataType;
    if (pseudoLayer < 0 || pseudoLayer >= n.L * n.D || linLayerID < 0 || linLayerID > 2 * n.G ||
        weightSpaceSize < weightCount(n) * dnnTypeSize(type))
        return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    const Offsets o = offsetsOf(n, pseudoLayer);
    const size_t H = n.H;
    size_t m = kNone, b = kNone;
    int rows = n.H, cols = 0;
    if (linLayerID < n.G) {
        cols = n.inputOf(pseudoLayer / n.D);
        if (o.ih != kNone) m = o.ih + linLayerID * H * cols;
        if (o.bi != kNone) b = o.bi + linLayerID * H;
    } else if (linLayerID < 2 * n.G) {
        cols = n.P;
        m = o.hh + (linLayerID - n.G) * H * cols;
        if (o.br != kNone) b = o.br + (linLayerID - n.G) * H;
    } else {
        rows = n.P; cols = n.H;
        m = o.pr;
    }
    auto give = [&](size_t off, int r, int c, cudnnTensorDescriptor_t d, void** addr) {
        *d = TensorDesc{};
        *addr = nullptr;
        if (off == kNone) return;
        const int dims[3] = {1, r, c};
        dnnSetTensor(d, type, CUDNN_TENSOR_NCHW, 3, dims, nullptr);
        *addr = static_cast<char*>(const_cast<void*>(weightSpace)) + off * dnnTypeSize(type);
    };
    give(m, rows, cols, mDesc, mAddr);
    give(b, n.H, 1, bDesc, bAddr);
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}

// devSeqLengths: the device copy of xDesc's sequence lengths; the descriptor's are used.
cudnnStatus_t cudnnRNNForward(cudnnHandle_t handle, cudnnRNNDescriptor_t rnnDesc, cudnnForwardMode_t fwdMode,
    const int32_t devSeqLengths[], cudnnRNNDataDescriptor_t xDesc, const void* x, cudnnRNNDataDescriptor_t yDesc, void* y,
    cudnnTensorDescriptor_t hDesc, const void* hx, void* hy, cudnnTensorDescriptor_t cDesc, const void* cx, void* cy,
    size_t weightSpaceSize, const void* weightSpace, size_t workSpaceSize, void* workSpace, size_t reserveSpaceSize,
    void* reserveSpace)
{
  VGRE_DNN_CALL(cudnnRNNForward, handle, rnnDesc, fwdMode, devSeqLengths, xDesc, x, yDesc, y, hDesc, hx, hy, cDesc,
      cx, cy, weightSpaceSize, weightSpace, workSpaceSize, workSpace, reserveSpaceSize, reserveSpace);
  VGRE_DNN_OPERANDS(vgre_dnn::rnn(rnnDesc), devSeqLengths, x, y, hx, hy, cx, cy, weightSpace, workSpace, reserveSpace);
    (void)workSpaceSize;
    Net n;
    if (!handle || !weightSpaceSize) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    if (cudnnStatus_t e = netOf(rnnDesc, xDesc, yDesc, n)) return vgre_dnn::done(__func__, e);
    if (xDesc->dataType != rnnDesc->dataType) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    const cudnnDataType_t t = xDesc->dataType;
    if (cudnnStatus_t e = checkState(hDesc, n, xDesc->batchSize, n.P, t)) return vgre_dnn::done(__func__, e);
    if (n.mode == CUDNN_LSTM) if (cudnnStatus_t e = checkState(cDesc, n, xDesc->batchSize, n.H, t)) return vgre_dnn::done(__func__, e);
    const bool training = fwdMode == CUDNN_FWD_MODE_TRAINING;
    if (training && !reserveSpace) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    return vgre_dnn::done(__func__, runForward(rnnDesc, xDesc, x, yDesc, y, {t, hx, cx, hy, cy}, weightSpace, weightSpaceSize,
                      training ? reserveSpace : nullptr, reserveSpaceSize));
}
cudnnStatus_t cudnnRNNBackwardData_v8(cudnnHandle_t handle, cudnnRNNDescriptor_t rnnDesc, const int32_t devSeqLengths[],
    cudnnRNNDataDescriptor_t yDesc, const void* y, const void* dy, cudnnRNNDataDescriptor_t xDesc, void* dx,
    cudnnTensorDescriptor_t hDesc, const void* hx, const void* dhy, void* dhx, cudnnTensorDescriptor_t cDesc,
    const void* cx, const void* dcy, void* dcx, size_t weightSpaceSize, const void* weightSpace, size_t workSpaceSize,
    void* workSpace, size_t reserveSpaceSize, void* reserveSpace)
{
  VGRE_DNN_CALL(cudnnRNNBackwardData_v8, handle, rnnDesc, devSeqLengths, yDesc, y, dy, xDesc, dx, hDesc, hx, dhy,
      dhx, cDesc, cx, dcy, dcx, weightSpaceSize, weightSpace, workSpaceSize, workSpace, reserveSpaceSize,
      reserveSpace);
  VGRE_DNN_OPERANDS(vgre_dnn::rnn(rnnDesc), devSeqLengths, y, dy, dx, hx, dhy, dhx, cx, dcy, dcx, weightSpace, workSpace, reserveSpace);
    (void)y; (void)workSpaceSize;
    Net n;
    if (!handle || !weightSpaceSize) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    if (cudnnStatus_t e = netOf(rnnDesc, xDesc, yDesc, n)) return vgre_dnn::done(__func__, e);
    if (xDesc->dataType != rnnDesc->dataType) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    const cudnnDataType_t t = xDesc->dataType;
    if (cudnnStatus_t e = checkState(hDesc, n, xDesc->batchSize, n.P, t)) return vgre_dnn::done(__func__, e);
    if (n.mode == CUDNN_LSTM) if (cudnnStatus_t e = checkState(cDesc, n, xDesc->batchSize, n.H, t)) return vgre_dnn::done(__func__, e);
    return vgre_dnn::done(__func__, runBackwardData(rnnDesc, yDesc, dy, xDesc, dx, {t, dhy, dcy, dhx, dcx}, hx, cx, weightSpace, weightSpaceSize,
                           reserveSpace, reserveSpaceSize));
}
// After cudnnRNNBackwardData_v8 on the same reserve space.
cudnnStatus_t cudnnRNNBackwardWeights_v8(cudnnHandle_t handle, cudnnRNNDescriptor_t rnnDesc, cudnnWgradMode_t addGrad,
    const int32_t devSeqLengths[], cudnnRNNDataDescriptor_t xDesc, const void* x, cudnnTensorDescriptor_t hDesc,
    const void* hx, cudnnRNNDataDescriptor_t yDesc, const void* y, size_t weightSpaceSize, void* dweightSpace,
    size_t workSpaceSize, void* workSpace, size_t reserveSpaceSize, void* reserveSpace)
{
  VGRE_DNN_CALL(cudnnRNNBackwardWeights_v8, handle, rnnDesc, addGrad, devSeqLengths, xDesc, x, hDesc, hx, yDesc, y,
      weightSpaceSize, dweightSpace, workSpaceSize, workSpace, reserveSpaceSize, reserveSpace);
  VGRE_DNN_OPERANDS(vgre_dnn::rnn(rnnDesc), devSeqLengths, x, hx, y, dweightSpace, workSpace, reserveSpace);
    (void)y; (void)workSpaceSize;
    Net n;
    if (!handle || !weightSpaceSize || (addGrad != CUDNN_WGRAD_MODE_ADD && addGrad != CUDNN_WGRAD_MODE_SET))
        return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    if (cudnnStatus_t e = netOf(rnnDesc, xDesc, yDesc, n)) return vgre_dnn::done(__func__, e);
    if (xDesc->dataType != rnnDesc->dataType) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    if (cudnnStatus_t e = checkState(hDesc, n, xDesc->batchSize, n.P, xDesc->dataType)) return vgre_dnn::done(__func__, e);
    return vgre_dnn::done(__func__, runBackwardWeights(rnnDesc, xDesc, x, hx, dweightSpace, weightSpaceSize, addGrad == CUDNN_WGRAD_MODE_SET,
                              reserveSpace, reserveSpaceSize));
}

// ── The interface of cuDNN 5 to 7: one descriptor per time step ──────────────
cudnnStatus_t cudnnGetRNNWorkspaceSize(cudnnHandle_t, cudnnRNNDescriptor_t rnnDesc, int T,
    const cudnnTensorDescriptor_t* xDesc, size_t* sizeInBytes)
{
  VGRE_DNN_OPERANDS(vgre_dnn::rnn(rnnDesc), sizeInBytes);
    cudnnRNNDataStruct x;
    if (!rnnDesc || !sizeInBytes) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    if (cudnnStatus_t e = stepsData(xDesc, T, x)) return vgre_dnn::done(__func__, e);
    *sizeInBytes = 64;
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}
cudnnStatus_t cudnnGetRNNTrainingReserveSize(cudnnHandle_t, cudnnRNNDescriptor_t rnnDesc, int T,
    const cudnnTensorDescriptor_t* xDesc, size_t* sizeInBytes)
{
  VGRE_DNN_OPERANDS(vgre_dnn::rnn(rnnDesc), sizeInBytes);
    cudnnRNNDataStruct x;
    Net n;
    if (!sizeInBytes) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    if (cudnnStatus_t e = stepsData(xDesc, T, x)) return vgre_dnn::done(__func__, e);
    if (cudnnStatus_t e = netOf(rnnDesc, &x, nullptr, n)) return vgre_dnn::done(__func__, e);
    *sizeInBytes = Reserve(n, T, x.batchSize).total * realSize(x.dataType);
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}
cudnnStatus_t cudnnGetRNNParamsSize(cudnnHandle_t, cudnnRNNDescriptor_t rnnDesc, cudnnTensorDescriptor_t xDesc,
    size_t* sizeInBytes, cudnnDataType_t dataType)
{
  VGRE_DNN_OPERANDS(vgre_dnn::rnn(rnnDesc), sizeInBytes);
    if (!sizeInBytes || !rnnDesc || !xDesc) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    if (!rnnType(dataType)) return vgre_dnn::done(__func__, CUDNN_STATUS_NOT_SUPPORTED);
    *sizeInBytes = weightCount(makeNet(rnnDesc, xDesc->c * xDesc->h * xDesc->w)) * dnnTypeSize(dataType);
    return vgre_dnn::done(__func__, CUDNN_STATUS_SUCCESS);
}
cudnnStatus_t cudnnRNNForwardInference(cudnnHandle_t handle, cudnnRNNDescriptor_t rnnDesc, int T,
    const cudnnTensorDescriptor_t* xDesc, const void* x, cudnnTensorDescriptor_t hDesc, const void* hx,
    cudnnTensorDescriptor_t cDesc, const void* cx, cudnnFilterDescriptor_t wDesc, const void* w,
    const cudnnTensorDescriptor_t* yDesc, void* y, cudnnTensorDescriptor_t hyDesc, void* hy,
    cudnnTensorDescriptor_t cyDesc, void* cy, void* workSpace, size_t workSpaceSize)
{
  VGRE_DNN_CALL(cudnnRNNForwardInference, handle, rnnDesc, T, vgre::api::objects(xDesc, T), x, hDesc, hx,
      cDesc, cx, wDesc, w, vgre::api::objects(yDesc, T), y, hyDesc, hy, cyDesc, cy, workSpace, workSpaceSize);
  VGRE_DNN_OPERANDS(vgre_dnn::rnn(rnnDesc), x, hx, cx, w, y, hy, cy, workSpace);
    cudnnRNNDataStruct xd;
    if (!rnnDesc) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    if (cudnnStatus_t e = stepsData(xDesc, T, xd)) return vgre_dnn::done(__func__, e);
    const cudnnRNNDataStruct yd = outputLike(rnnDesc, xd);
    return vgre_dnn::done(__func__, runForward(rnnDesc, &xd, x, &yd, y, {xd.dataType, hx, cx, hy, cy}, w, 0, nullptr, 0));
}
cudnnStatus_t cudnnRNNForwardTraining(cudnnHandle_t handle, cudnnRNNDescriptor_t rnnDesc, int T,
    const cudnnTensorDescriptor_t* xDesc, const void* x, cudnnTensorDescriptor_t hDesc, const void* hx,
    cudnnTensorDescriptor_t cDesc, const void* cx, cudnnFilterDescriptor_t wDesc, const void* w,
    const cudnnTensorDescriptor_t* yDesc, void* y, cudnnTensorDescriptor_t hyDesc, void* hy,
    cudnnTensorDescriptor_t cyDesc, void* cy, void* workSpace, size_t workSpaceSize, void* rsv, size_t rsvSize)
{
  VGRE_DNN_CALL(cudnnRNNForwardTraining, handle, rnnDesc, T, vgre::api::objects(xDesc, T), x, hDesc, hx,
      cDesc, cx, wDesc, w, vgre::api::objects(yDesc, T), y, hyDesc, hy, cyDesc, cy, workSpace, workSpaceSize,
      rsv, rsvSize);
  VGRE_DNN_OPERANDS(vgre_dnn::rnn(rnnDesc), x, hx, cx, w, y, hy, cy, rsv, workSpace);
    cudnnRNNDataStruct xd;
    if (!rnnDesc || !rsv) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    if (cudnnStatus_t e = stepsData(xDesc, T, xd)) return vgre_dnn::done(__func__, e);
    const cudnnRNNDataStruct yd = outputLike(rnnDesc, xd);
    return vgre_dnn::done(__func__, runForward(rnnDesc, &xd, x, &yd, y, {xd.dataType, hx, cx, hy, cy}, w, 0, rsv, rsvSize));
}
cudnnStatus_t cudnnRNNBackwardData(cudnnHandle_t handle, cudnnRNNDescriptor_t rnnDesc, int T,
    const cudnnTensorDescriptor_t* yDesc, const void* y, const cudnnTensorDescriptor_t* dyDesc, const void* dy,
    cudnnTensorDescriptor_t dhyDesc, const void* dhy, cudnnTensorDescriptor_t dcyDesc, const void* dcy,
    cudnnFilterDescriptor_t wDesc, const void* w, cudnnTensorDescriptor_t hDesc, const void* hx,
    cudnnTensorDescriptor_t cDesc, const void* cx, const cudnnTensorDescriptor_t* dxDesc, void* dx,
    cudnnTensorDescriptor_t dhxDesc, void* dhx, cudnnTensorDescriptor_t dcxDesc, void* dcx, void* workSpace,
    size_t workSpaceSize, void* rsv, size_t rsvSize)
{
  VGRE_DNN_CALL(cudnnRNNBackwardData, handle, rnnDesc, T, vgre::api::objects(yDesc, T), y,
      vgre::api::objects(dyDesc, T), dy, dhyDesc, dhy, dcyDesc, dcy, wDesc, w, hDesc, hx, cDesc, cx,
      vgre::api::objects(dxDesc, T), dx, dhxDesc, dhx, dcxDesc, dcx, workSpace, workSpaceSize, rsv, rsvSize);
  VGRE_DNN_OPERANDS(vgre_dnn::rnn(rnnDesc), y, dy, dhy, dcy, w, hx, cx, dx, dhx, dcx, rsv, workSpace);
    (void)y;
    cudnnRNNDataStruct xd;
    if (!rnnDesc) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    if (cudnnStatus_t e = stepsData(dxDesc, T, xd)) return vgre_dnn::done(__func__, e);
    const cudnnRNNDataStruct yd = outputLike(rnnDesc, xd);
    return vgre_dnn::done(__func__, runBackwardData(rnnDesc, &yd, dy, &xd, dx, {xd.dataType, dhy, dcy, dhx, dcx}, hx, cx, w, 0, rsv, rsvSize));
}
// Adds to dw.
cudnnStatus_t cudnnRNNBackwardWeights(cudnnHandle_t handle, cudnnRNNDescriptor_t rnnDesc, int T,
    const cudnnTensorDescriptor_t* xDesc, const void* x, cudnnTensorDescriptor_t hDesc, const void* hx,
    const cudnnTensorDescriptor_t* yDesc, const void* y, void* workSpace, size_t workSpaceSize,
    cudnnFilterDescriptor_t dwDesc, void* dw, const void* rsv, size_t rsvSize)
{
  VGRE_DNN_CALL(cudnnRNNBackwardWeights, handle, rnnDesc, T, vgre::api::objects(xDesc, T), x, hDesc, hx,
      vgre::api::objects(yDesc, T), y, workSpace, workSpaceSize, dwDesc, dw, rsv, rsvSize);
  VGRE_DNN_OPERANDS(vgre_dnn::rnn(rnnDesc), x, hx, y, dw, rsv, workSpace);
    (void)y;
    cudnnRNNDataStruct xd;
    if (cudnnStatus_t e = stepsData(xDesc, T, xd)) return vgre_dnn::done(__func__, e);
    return vgre_dnn::done(__func__, runBackwardWeights(rnnDesc, &xd, x, hx, dw, 0, false, rsv, rsvSize));
}

// ── ... with sequence tensors (the Ex calls) ─────────────────────────────────
cudnnStatus_t cudnnRNNForwardInferenceEx(cudnnHandle_t handle, cudnnRNNDescriptor_t rnnDesc,
    cudnnRNNDataDescriptor_t xD, const void* x, cudnnTensorDescriptor_t hDesc, const void* hx,
    cudnnTensorDescriptor_t cDesc, const void* cx, cudnnFilterDescriptor_t wDesc, const void* w,
    cudnnRNNDataDescriptor_t yD, void* y, cudnnTensorDescriptor_t hyDesc, void* hy, cudnnTensorDescriptor_t cyDesc,
    void* cy, void* workSpace, size_t workSpaceSize, void* applySpace, size_t applySpaceSize)
{
  VGRE_DNN_CALL(cudnnRNNForwardInferenceEx, handle, rnnDesc, xD, x, hDesc, hx, cDesc, cx, wDesc, w, yD, y, hyDesc,
      hy, cyDesc, cy, workSpace, workSpaceSize, applySpace, applySpaceSize);
  VGRE_DNN_OPERANDS(vgre_dnn::rnn(rnnDesc), x, hx, cx, w, y, hy, cy, workSpace, applySpace);
    if (!xD) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    return vgre_dnn::done(__func__, runForward(rnnDesc, xD, x, yD, y, {xD->dataType, hx, cx, hy, cy}, w, 0, nullptr, 0));
}
cudnnStatus_t cudnnRNNForwardTrainingEx(cudnnHandle_t handle, cudnnRNNDescriptor_t rnnDesc, cudnnRNNDataDescriptor_t xD,
    const void* x, cudnnTensorDescriptor_t hDesc, const void* hx, cudnnTensorDescriptor_t cDesc, const void* cx,
    cudnnFilterDescriptor_t wDesc, const void* w, cudnnRNNDataDescriptor_t yD, void* y, cudnnTensorDescriptor_t hyDesc,
    void* hy, cudnnTensorDescriptor_t cyDesc, void* cy, void* workSpace, size_t workSpaceSize, void* rsv,
    size_t rsvSize, void* applySpace, size_t applySpaceSize)
{
  VGRE_DNN_CALL(cudnnRNNForwardTrainingEx, handle, rnnDesc, xD, x, hDesc, hx, cDesc, cx, wDesc, w, yD, y, hyDesc, hy,
      cyDesc, cy, workSpace, workSpaceSize, rsv, rsvSize, applySpace, applySpaceSize);
  VGRE_DNN_OPERANDS(vgre_dnn::rnn(rnnDesc), x, hx, cx, w, y, hy, cy, rsv, workSpace, applySpace);
    if (!xD || !rsv) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    return vgre_dnn::done(__func__, runForward(rnnDesc, xD, x, yD, y, {xD->dataType, hx, cx, hy, cy}, w, 0, rsv, rsvSize));
}
cudnnStatus_t cudnnRNNBackwardDataEx(cudnnHandle_t handle, cudnnRNNDescriptor_t rnnDesc, cudnnRNNDataDescriptor_t yDesc,
    const void* y, cudnnRNNDataDescriptor_t dyD, const void* dy, cudnnRNNDataDescriptor_t xDesc, const void* x,
    cudnnTensorDescriptor_t dhyDesc, const void* dhy, cudnnTensorDescriptor_t dcyDesc, const void* dcy,
    cudnnFilterDescriptor_t wDesc, const void* w, cudnnTensorDescriptor_t hDesc, const void* hx,
    cudnnTensorDescriptor_t cDesc, const void* cx, cudnnRNNDataDescriptor_t dxD, void* dx,
    cudnnTensorDescriptor_t dhxDesc, void* dhx, cudnnTensorDescriptor_t dcxDesc, void* dcx, void* workSpace,
    size_t workSpaceSize, void* rsv, size_t rsvSize, void* applySpace, size_t applySpaceSize)
{
  VGRE_DNN_CALL(cudnnRNNBackwardDataEx, handle, rnnDesc, yDesc, y, dyD, dy, xDesc, x, dhyDesc, dhy, dcyDesc, dcy,
      wDesc, w, hDesc, hx, cDesc, cx, dxD, dx, dhxDesc, dhx, dcxDesc, dcx, workSpace, workSpaceSize, rsv, rsvSize,
      applySpace, applySpaceSize);
  VGRE_DNN_OPERANDS(vgre_dnn::rnn(rnnDesc), y, dy, dhy, dcy, w, hx, cx, dx, dhx, dcx, rsv, x, workSpace, applySpace);
    (void)y;
    if (!dxD) return vgre_dnn::done(__func__, CUDNN_STATUS_BAD_PARAM);
    return vgre_dnn::done(__func__, runBackwardData(rnnDesc, dyD, dy, dxD, dx, {dxD->dataType, dhy, dcy, dhx, dcx}, hx, cx, w, 0, rsv, rsvSize));
}
cudnnStatus_t cudnnRNNBackwardWeightsEx(cudnnHandle_t handle, cudnnRNNDescriptor_t rnnDesc, cudnnRNNDataDescriptor_t xD,
    const void* x, cudnnTensorDescriptor_t hDesc, const void* hx, cudnnRNNDataDescriptor_t yDesc, const void* y,
    void* workSpace, size_t workSpaceSize, void* rsv, size_t rsvSize, cudnnFilterDescriptor_t dwDesc, void* dw,
    void* applySpace, size_t applySpaceSize)
{
  VGRE_DNN_CALL(cudnnRNNBackwardWeightsEx, handle, rnnDesc, xD, x, hDesc, hx, yDesc, y, workSpace, workSpaceSize,
      rsv, rsvSize, dwDesc, dw, applySpace, applySpaceSize);
  VGRE_DNN_OPERANDS(vgre_dnn::rnn(rnnDesc), x, hx, y, rsv, dw, workSpace, applySpace);
    (void)y;
    return vgre_dnn::done(__func__, runBackwardWeights(rnnDesc, xD, x, hx, dw, 0, false, rsv, rsvSize));
}

} // extern "C"
