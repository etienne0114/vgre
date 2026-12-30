/**
 * Test: cuDNN multi-head attention, against a reference written in double from the definition and
 * gradients against that reference's differences: head counts, projections and biases, separate query,
 * key and value sizes, beams (one-to-one and all-to-one), windows, sequence lengths, axis orders,
 * residuals, single-step inference, both dropouts, half precision, and what the calls refuse.
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#include "vgre/api/cudnn_shim.h"

namespace {

int failures = 0, checks = 0;
bool check(bool ok, const std::string& what) {
    ++checks;
    if (!ok) { ++failures; if (failures <= 40) std::cerr << "FAIL [" << what << "]\n"; }
    return ok;
}
bool ok(cudnnStatus_t s, const std::string& what) {
    return check(s == CUDNN_STATUS_SUCCESS, what + ": " + cudnnGetErrorString(s));
}
bool bad(cudnnStatus_t s, const std::string& what) { return check(s == CUDNN_STATUS_BAD_PARAM, what + " is refused"); }
double rnd() {
    static unsigned s = 4711;
    s = s * 1103515245u + 12345u;
    return static_cast<float>(((s >> 16) & 0x7fff) / 32768.0 * 2 - 1);
}
typedef std::vector<double> Vec;

struct Config {
    std::string name;
    int heads, q, k, v, qp, kp, vp, op;   // sizes; a projection of 0: none
    bool biases, oneToOne;
    int B, M, Tq, Tk;
    std::vector<int> lenQ, lenK;          // empty: whole sequences
    std::vector<int> lo, hi;
    bool timeFirst;                       // [T, B, M, V] or [B, M, T, V]
    bool residual;
    double scale;
    int dk() const { return qp ? qp : q; }
    int dv() const { return vp ? vp : v; }
    int out() const { return op ? op : heads * dv(); }
    int kM() const { return oneToOne ? M : 1; }
};
// Offsets of the weights in the weight space, -1 when absent: Q K V O weights, Q K V O biases.
struct Map { long at[8]; size_t count; };

size_t place(const Config& c, int T, int M, int b, int m, int t) {
    return c.timeFirst ? (static_cast<size_t>(t) * c.B + b) * M + m : (static_cast<size_t>(b) * M + m) * T + t;
}
int lengthOf(const std::vector<int>& len, int M, int b, int m, int T) { return len.empty() ? T : len[b * M + m]; }

struct Data { Vec q, k, v, res, w; };

// out[tq] = O(concat over heads of softmax(scale Q' K'^T) V') + residual; `pad` past a sequence's end.
Vec reference(const Config& c, const Map& m, const Data& d, double pad) {
    Vec out(static_cast<size_t>(c.B) * c.M * c.Tq * c.out(), pad);
    auto project = [&](int which, int h, const double* x, int in, int proj) {
        if (!proj) return Vec(x, x + in);
        Vec y(proj, 0);
        for (int i = 0; i < proj; ++i) {
            for (int j = 0; j < in; ++j) y[i] += d.w[m.at[which] + (static_cast<long>(h) * proj + i) * in + j] * x[j];
            if (m.at[4 + which] >= 0) y[i] += d.w[m.at[4 + which] + static_cast<long>(h) * proj + i];
        }
        return y;
    };
    for (int b = 0; b < c.B; ++b) for (int bm = 0; bm < c.M; ++bm) for (int tq = 0; tq < c.Tq; ++tq) {
        if (tq >= lengthOf(c.lenQ, c.M, b, bm, c.Tq)) continue;
        const int km = c.oneToOne ? bm : 0;
        const size_t qe = place(c, c.Tq, c.M, b, bm, tq);
        Vec heads;
        for (int h = 0; h < c.heads; ++h) {
            const Vec q = project(0, h, &d.q[qe * c.q], c.q, c.qp);
            Vec ctx(c.dv(), 0), score;
            std::vector<Vec> values;
            double sum = 0;
            for (int tk = c.lo[tq]; tk < std::min(c.hi[tq], lengthOf(c.lenK, c.kM(), b, km, c.Tk)); ++tk) {
                const size_t ke = place(c, c.Tk, c.kM(), b, km, tk);
                const Vec k = project(1, h, &d.k[ke * c.k], c.k, c.kp);
                double s = 0;
                for (int i = 0; i < c.dk(); ++i) s += q[i] * k[i];
                score.push_back(std::exp(c.scale * s));
                sum += score.back();
                values.push_back(project(2, h, &d.v[ke * c.v], c.v, c.vp));
            }
            for (size_t i = 0; i < score.size(); ++i) for (int j = 0; j < c.dv(); ++j) ctx[j] += score[i] / sum * values[i][j];
            heads.insert(heads.end(), ctx.begin(), ctx.end());
        }
        double* o = &out[qe * c.out()];
        for (int i = 0; i < c.out(); ++i) {
            if (c.op) {
                o[i] = m.at[7] >= 0 ? d.w[m.at[7] + i] : 0;
                for (int h = 0; h < c.heads; ++h) for (int j = 0; j < c.dv(); ++j)
                    o[i] += d.w[m.at[3] + (static_cast<long>(h) * c.op + i) * c.dv() + j] * heads[h * c.dv() + j];
            } else {
                o[i] = heads[i];
            }
            if (c.residual) o[i] += d.res[qe * c.out() + i];
        }
    }
    return out;
}
std::vector<float> f32(const Vec& v) { return std::vector<float>(v.begin(), v.end()); }
double difference(const std::vector<float>& got, const Vec& want) {
    double worst = got.size() == want.size() ? 0 : 1e9;
    for (size_t i = 0; i < want.size() && i < got.size(); ++i) {
        const double e = std::fabs(got[i] - want[i]);
        if (!(e <= worst)) worst = e;
    }
    return worst;
}

cudnnSeqDataDescriptor_t sequence(const Config& c, int T, int M, int V, const std::vector<int>& len, cudnnDataType_t type, void* pad,
                                  const std::string& id) {
    cudnnSeqDataDescriptor_t d;
    cudnnCreateSeqDataDescriptor(&d);
    const int a[4] = {T, c.B, M, V}, b[4] = {c.B, M, T, V};
    const cudnnSeqDataAxis_t x[4] = {CUDNN_SEQDATA_TIME_DIM, CUDNN_SEQDATA_BATCH_DIM, CUDNN_SEQDATA_BEAM_DIM, CUDNN_SEQDATA_VECT_DIM},
                             y[4] = {CUDNN_SEQDATA_BATCH_DIM, CUDNN_SEQDATA_BEAM_DIM, CUDNN_SEQDATA_TIME_DIM, CUDNN_SEQDATA_VECT_DIM};
    ok(cudnnSetSeqDataDescriptor(d, type, 4, c.timeFirst ? a : b, c.timeFirst ? x : y, len.size(), len.empty() ? nullptr : len.data(), pad),
       id + " sequence descriptor");
    return d;
}

struct Call {
    cudnnAttnDescriptor_t attn = nullptr;
    cudnnSeqDataDescriptor_t q = nullptr, k = nullptr, v = nullptr, o = nullptr;
    size_t wBytes = 0, ws = 0, rs = 0;
    std::vector<char> work;
    ~Call() {
        cudnnDestroyAttnDescriptor(attn);
        for (cudnnSeqDataDescriptor_t d : {q, k, v, o}) if (d) cudnnDestroySeqDataDescriptor(d);
    }
};
void open(cudnnHandle_t h, const Config& c, Call& a, float* pad, cudnnDropoutDescriptor_t attnDrop, cudnnDropoutDescriptor_t postDrop) {
    cudnnCreateAttnDescriptor(&a.attn);
    ok(cudnnSetAttnDescriptor(a.attn, (c.oneToOne ? CUDNN_ATTN_QUERYMAP_ONE_TO_ONE : CUDNN_ATTN_QUERYMAP_ALL_TO_ONE) |
        (c.biases ? CUDNN_ATTN_ENABLE_PROJ_BIASES : CUDNN_ATTN_DISABLE_PROJ_BIASES), c.heads, c.scale, CUDNN_DATA_FLOAT, CUDNN_DATA_FLOAT,
        CUDNN_DEFAULT_MATH, attnDrop, postDrop, c.q, c.k, c.v, c.qp, c.kp, c.vp, c.op, c.Tq, c.Tk, c.B, c.M), c.name + " descriptor");
    a.q = sequence(c, c.Tq, c.M, c.q, c.lenQ, CUDNN_DATA_FLOAT, nullptr, c.name);
    a.k = sequence(c, c.Tk, c.kM(), c.k, c.lenK, CUDNN_DATA_FLOAT, nullptr, c.name);
    a.v = sequence(c, c.Tk, c.kM(), c.v, c.lenK, CUDNN_DATA_FLOAT, nullptr, c.name);
    a.o = sequence(c, c.Tq, c.M, c.out(), c.lenQ, CUDNN_DATA_FLOAT, pad, c.name);
    ok(cudnnGetMultiHeadAttnBuffers(h, a.attn, &a.wBytes, &a.ws, &a.rs), c.name + " buffers");
    a.work.resize(a.ws);
}
Data inputs(const Config& c, size_t weights) {
    Data d;
    d.q.resize(static_cast<size_t>(c.B) * c.M * c.Tq * c.q);
    d.k.resize(static_cast<size_t>(c.B) * c.kM() * c.Tk * c.k);
    d.v.resize(static_cast<size_t>(c.B) * c.kM() * c.Tk * c.v);
    d.res.resize(static_cast<size_t>(c.B) * c.M * c.Tq * c.out());
    d.w.resize(weights);
    for (Vec* v : {&d.q, &d.k, &d.v, &d.res, &d.w}) for (double& e : *v) e = rnd();
    return d;
}

void run(cudnnHandle_t h, const Config& c) {
    const std::string& id = c.name;
    float pad = -4;
    Call a;
    open(h, c, a, &pad, nullptr, nullptr);

    // the weights: shapes, and that they fill the weight space exactly once
    std::vector<float> w(a.wBytes / sizeof(float));
    Map m;
    m.count = w.size();
    std::vector<int> used(w.size(), 0);
    cudnnTensorDescriptor_t wd;
    cudnnCreateTensorDescriptor(&wd);
    const int in[4] = {c.q, c.k, c.v, c.dv()}, proj[4] = {c.qp, c.kp, c.vp, c.op};
    for (int kind = 0; kind < CUDNN_ATTN_WKIND_COUNT; ++kind) {
        void* addr = &pad;
        m.at[kind] = -1;
        if (w.empty()) continue;
        ok(cudnnGetMultiHeadAttnWeights(h, a.attn, static_cast<cudnnMultiHeadAttnWeightKind_t>(kind), a.wBytes, w.data(), wd, &addr), id + " weights");
        const bool bias = kind >= 4;
        const int i = kind % 4;
        if (!check((addr != nullptr) == (proj[i] && (!bias || c.biases)), id + " which weights exist") || !addr) continue;
        cudnnDataType_t t; int nd = 0, dim[CUDNN_DIM_MAX], str[CUDNN_DIM_MAX];
        cudnnGetTensorNdDescriptor(wd, 3, &t, &nd, dim, str);
        check(nd == 3 && dim[0] == (bias && i == 3 ? 1 : c.heads) && dim[1] == proj[i] && dim[2] == (bias ? 1 : in[i]), id + " weight shape");
        m.at[kind] = static_cast<float*>(addr) - w.data();
        for (int e = 0; e < dim[0] * dim[1] * dim[2]; ++e) ++used[m.at[kind] + e];
    }
    cudnnDestroyTensorDescriptor(wd);
    check(std::all_of(used.begin(), used.end(), [](int u) { return u == 1; }), id + " weights cover the space once");

    Data d = inputs(c, w.size());
    w = f32(d.w);
    const std::vector<float> q = f32(d.q), k = f32(d.k), v = f32(d.v), res = f32(d.res);
    const Vec want = reference(c, m, d, pad);
    std::vector<float> o(want.size(), 9), reserve(a.rs / sizeof(float));
    const float* residual = c.residual ? res.data() : nullptr;
    auto forward = [&](int step, bool training) {
        return cudnnMultiHeadAttnForward(h, a.attn, step, c.lo.data(), c.hi.data(), nullptr, nullptr, a.q, q.data(), residual, a.k, k.data(), a.v,
            v.data(), a.o, o.data(), a.wBytes, w.data(), a.ws, a.work.data(), training ? a.rs : 0, training ? reserve.data() : nullptr);
    };
    ok(forward(-1, false), id + " inference");
    check(difference(o, want) < 3e-6, id + " inference: " + std::to_string(difference(o, want)));
    // one query step at a time writes that step and no other
    std::fill(o.begin(), o.end(), 9.f);
    ok(forward(1, false), id + " one step");
    double wrong = 0;
    for (int b = 0; b < c.B; ++b) for (int bm = 0; bm < c.M; ++bm) for (int t = 0; t < c.Tq; ++t) for (int i = 0; i < c.out(); ++i) {
        const size_t e = place(c, c.Tq, c.M, b, bm, t) * c.out() + i;
        wrong = std::max(wrong, std::fabs(o[e] - (t == 1 ? want[e] : 9)));
    }
    check(wrong < 3e-6, id + " one step's values");
    ok(forward(-1, true), id + " training");
    check(difference(o, want) < 3e-6, id + " training values");

    // the gradients of sum(g . out)
    Vec g(want.size());
    for (double& e : g) e = rnd();
    const std::vector<float> dout = f32(g);
    std::vector<float> dq(q.size(), 5), dk(k.size(), 5), dv(v.size(), 5), dw(w.size(), 0.5f);
    ok(cudnnMultiHeadAttnBackwardData(h, a.attn, c.lo.data(), c.hi.data(), nullptr, nullptr, a.o, dout.data(), a.q, dq.data(), q.data(), a.k,
        dk.data(), k.data(), a.v, dv.data(), v.data(), a.wBytes, w.data(), a.ws, a.work.data(), a.rs, reserve.data()), id + " backward data");
    auto slopes = [&](Vec& x) {
        Vec r(x.size());
        for (size_t i = 0; i < x.size(); ++i) {
            const double keep = x[i], eps = 1e-6;
            double s[2];
            for (int side = 0; side < 2; ++side) {
                x[i] = keep + (side ? -eps : eps);
                const Vec y = reference(c, m, d, 0);
                s[side] = 0;
                for (size_t e = 0; e < y.size(); ++e) s[side] += g[e] * y[e];
            }
            x[i] = keep;
            r[i] = (s[0] - s[1]) / (2 * eps);
        }
        return r;
    };
    const double tol = 2e-5;
    check(difference(dq, slopes(d.q)) < tol, id + " dq");
    check(difference(dk, slopes(d.k)) < tol, id + " dk");
    check(difference(dv, slopes(d.v)) < tol, id + " dv");
    if (w.empty()) return;
    auto weights = [&](cudnnWgradMode_t mode) {
        return cudnnMultiHeadAttnBackwardWeights(h, a.attn, mode, a.q, q.data(), a.k, k.data(), a.v, v.data(), a.o, dout.data(), a.wBytes, w.data(),
            dw.data(), a.ws, a.work.data(), a.rs, reserve.data());
    };
    ok(weights(CUDNN_WGRAD_MODE_ADD), id + " backward weights");
    Vec s = slopes(d.w);
    for (double& e : s) e += 0.5;
    check(difference(dw, s) < tol, id + " dw, added");
    ok(weights(CUDNN_WGRAD_MODE_SET), id + " backward weights, set");
    for (double& e : s) e -= 0.5;
    check(difference(dw, s) < tol, id + " dw, set");
}

// Without projections, values that are unit vectors make the output the attention weights themselves:
// each is 0 or 1 / (1 - rate) times the inference one. Then the gradients under both dropouts.
void dropout(cudnnHandle_t h) {
    const int Tk = 40;
    size_t bytes = 0;
    cudnnDropoutGetStatesSize(h, &bytes);
    std::vector<char> s1(bytes), s2(bytes);
    cudnnDropoutDescriptor_t d1, d2;
    cudnnCreateDropoutDescriptor(&d1); cudnnCreateDropoutDescriptor(&d2);
    auto seed = [&] {
        cudnnSetDropoutDescriptor(d1, h, 0.5f, s1.data(), bytes, 11);
        cudnnSetDropoutDescriptor(d2, h, 0.25f, s2.data(), bytes, 12);
    };
    seed();
    for (int which = 0; which < 2; ++which) {   // the attention weights', the output's
        const double rate = which ? 0.25 : 0.5;
        const Config c = {which ? "output dropout" : "attention dropout", 1, 3, 3, Tk, 0, 0, 0, 0, false, false, 2, 1, 20, Tk, {}, {},
                          std::vector<int>(20, 0), std::vector<int>(20, Tk), true, false, 0.7};
        Call a;
        open(h, c, a, nullptr, which ? nullptr : d1, which ? d2 : nullptr);
        Data d = inputs(c, 0);
        for (int b = 0; b < c.B; ++b) for (int t = 0; t < Tk; ++t) for (int i = 0; i < Tk; ++i)
            d.v[place(c, Tk, 1, b, 0, t) * Tk + i] = i == t;
        const std::vector<float> q = f32(d.q), k = f32(d.k), v = f32(d.v);
        const Vec plain = reference(c, Map{{-1, -1, -1, -1, -1, -1, -1, -1}, 0}, d, 0);
        std::vector<float> o(plain.size()), rsv(a.rs / 4);
        ok(cudnnMultiHeadAttnForward(h, a.attn, -1, c.lo.data(), c.hi.data(), nullptr, nullptr, a.q, q.data(), nullptr, a.k, k.data(), a.v, v.data(),
            a.o, o.data(), 0, nullptr, a.ws, a.work.data(), a.rs, rsv.data()), c.name);
        size_t kept = 0;
        double wrong = 0;
        for (size_t i = 0; i < o.size(); ++i) {
            if (o[i] == 0) continue;
            ++kept;
            wrong = std::max(wrong, std::fabs(o[i] - plain[i] / (1 - rate)));
        }
        check(wrong < 1e-6, c.name + " scales what it keeps");
        check(std::fabs(static_cast<double>(kept) / o.size() - (1 - rate)) < 0.05, c.name + " rate");
        ok(cudnnMultiHeadAttnForward(h, a.attn, -1, c.lo.data(), c.hi.data(), nullptr, nullptr, a.q, q.data(), nullptr, a.k, k.data(), a.v, v.data(),
            a.o, o.data(), 0, nullptr, a.ws, a.work.data(), 0, nullptr), c.name + " inference");
        check(difference(o, plain) < 1e-6, c.name + " is not applied in inference");
    }
    const Config c = {"both dropouts", 2, 3, 4, 3, 4, 4, 2, 3, true, false, 2, 2, 3, 4, {}, {}, {0, 0, 0}, {4, 4, 4}, false, true, 0.5};
    Call a;
    open(h, c, a, nullptr, d1, d2);
    const Data d = inputs(c, a.wBytes / 4);
    std::vector<float> q = f32(d.q), k = f32(d.k), v = f32(d.v), w = f32(d.w), res = f32(d.res), rsv(a.rs / 4);
    std::vector<float> o(d.res.size()), g(o.size()), dq(q.size()), dk(k.size()), dv(v.size()), dw(w.size());
    for (float& e : g) e = static_cast<float>(rnd());
    auto loss = [&] {
        seed();
        ok(cudnnMultiHeadAttnForward(h, a.attn, -1, c.lo.data(), c.hi.data(), nullptr, nullptr, a.q, q.data(), res.data(), a.k, k.data(), a.v, v.data(),
            a.o, o.data(), a.wBytes, w.data(), a.ws, a.work.data(), a.rs, rsv.data()), c.name);
        double s = 0;
        for (size_t i = 0; i < o.size(); ++i) s += static_cast<double>(g[i]) * o[i];
        return s;
    };
    loss();
    ok(cudnnMultiHeadAttnBackwardData(h, a.attn, c.lo.data(), c.hi.data(), nullptr, nullptr, a.o, g.data(), a.q, dq.data(), q.data(), a.k, dk.data(),
        k.data(), a.v, dv.data(), v.data(), a.wBytes, w.data(), a.ws, a.work.data(), a.rs, rsv.data()), c.name + " backward data");
    ok(cudnnMultiHeadAttnBackwardWeights(h, a.attn, CUDNN_WGRAD_MODE_SET, a.q, q.data(), a.k, k.data(), a.v, v.data(), a.o, g.data(), a.wBytes,
        w.data(), dw.data(), a.ws, a.work.data(), a.rs, rsv.data()), c.name + " backward weights");
    auto against = [&](std::vector<float>& x, const std::vector<float>& dx, const std::string& name) {
        double worst = 0;
        for (size_t i = 0; i < x.size(); ++i) {
            const float keep = x[i];
            x[i] = keep + 1.f / 128; const double hi = loss();
            x[i] = keep - 1.f / 128; const double lo = loss();
            x[i] = keep;
            const double e = std::fabs((hi - lo) * 64 - dx[i]);
            if (!(e <= worst)) worst = e;
        }
        check(worst < 1e-3, c.name + " " + name + ": " + std::to_string(worst));
    };
    against(q, dq, "dq"); against(k, dk, "dk"); against(v, dv, "dv"); against(w, dw, "dw");
    cudnnDestroyDropoutDescriptor(d1); cudnnDestroyDropoutDescriptor(d2);
}

// What the descriptors give back, device sequence lengths, bfloat16, and refused calls.
void contract(cudnnHandle_t h) {
    const Config c = {"contract", 2, 4, 4, 4, 0, 0, 0, 0, false, false, 2, 1, 3, 3, {}, {}, {0, 0, 0}, {3, 3, 3}, false, false, 0.25};
    Call a;
    open(h, c, a, nullptr, nullptr, nullptr);
    check(a.wBytes == 0, "no projections: no weights");
    unsigned mode; int n[13]; double scale; cudnnDataType_t t, prec; cudnnMathType_t math; cudnnDropoutDescriptor_t p, r;
    ok(cudnnSetAttnDescriptor(a.attn, CUDNN_ATTN_ENABLE_PROJ_BIASES, 2, 0.25, CUDNN_DATA_HALF, CUDNN_DATA_FLOAT, CUDNN_TENSOR_OP_MATH, nullptr,
        nullptr, 3, 4, 5, 6, 6, 7, 8, 9, 10, 11, 12), "descriptor");
    ok(cudnnGetAttnDescriptor(a.attn, &mode, &n[0], &scale, &t, &prec, &math, &p, &r, &n[1], &n[2], &n[3], &n[4], &n[5], &n[6], &n[7], &n[8], &n[9],
        &n[10], &n[11]), "descriptor read");
    const int want[12] = {2, 3, 4, 5, 6, 6, 7, 8, 9, 10, 11, 12};
    check(mode == CUDNN_ATTN_ENABLE_PROJ_BIASES && scale == 0.25 && t == CUDNN_DATA_HALF && prec == CUDNN_DATA_FLOAT &&
          math == CUDNN_TENSOR_OP_MATH && !p && !r && std::equal(want, want + 12, n), "descriptor values");
    bad(cudnnSetAttnDescriptor(a.attn, 0, 2, 1, CUDNN_DATA_FLOAT, CUDNN_DATA_FLOAT, CUDNN_DEFAULT_MATH, nullptr, nullptr, 3, 4, 3, 0, 0, 0, 0, 3, 3, 2,
        1), "queries and keys of different sizes");
    cudnnSetAttnDescriptor(a.attn, 0, 2, 0.25, CUDNN_DATA_FLOAT, CUDNN_DATA_FLOAT, CUDNN_DEFAULT_MATH, nullptr, nullptr, 4, 4, 4, 0, 0, 0, 0, 3, 3, 2, 1);

    cudnnSeqDataDescriptor_t s;
    cudnnCreateSeqDataDescriptor(&s);
    const int dim[4] = {2, 1, 3, 4}, len[2] = {3, 1}, tooLong[2] = {4, 1};
    const cudnnSeqDataAxis_t ax[4] = {CUDNN_SEQDATA_BATCH_DIM, CUDNN_SEQDATA_BEAM_DIM, CUDNN_SEQDATA_TIME_DIM, CUDNN_SEQDATA_VECT_DIM},
        twice[4] = {CUDNN_SEQDATA_BATCH_DIM, CUDNN_SEQDATA_BATCH_DIM, CUDNN_SEQDATA_TIME_DIM, CUDNN_SEQDATA_VECT_DIM};
    float pad = 1.5f, padGot = 0;
    ok(cudnnSetSeqDataDescriptor(s, CUDNN_DATA_FLOAT, 4, dim, ax, 2, len, &pad), "sequence");
    int nd = 0, dimGot[4] = {}, lenGot[2] = {}; cudnnSeqDataAxis_t axGot[4]; size_t count = 0;
    ok(cudnnGetSeqDataDescriptor(s, &t, &nd, 4, dimGot, axGot, &count, 2, lenGot, &padGot), "sequence read");
    check(t == CUDNN_DATA_FLOAT && nd == 4 && std::equal(dim, dim + 4, dimGot) && std::equal(ax, ax + 4, axGot) && count == 2 &&
          std::equal(len, len + 2, lenGot) && padGot == 1.5f, "sequence values");
    bad(cudnnSetSeqDataDescriptor(s, CUDNN_DATA_FLOAT, 4, dim, twice, 0, nullptr, nullptr), "an axis named twice");
    bad(cudnnSetSeqDataDescriptor(s, CUDNN_DATA_FLOAT, 4, dim, ax, 2, tooLong, nullptr), "a sequence longer than its tensor");
    bad(cudnnSetSeqDataDescriptor(s, CUDNN_DATA_FLOAT, 4, dim, ax, 1, len, nullptr), "too few lengths");
    cudnnDestroySeqDataDescriptor(s);

    // lengths given to the call do what lengths in the descriptor do
    const Data d = inputs(c, 0);
    const std::vector<float> q = f32(d.q), k = f32(d.k), v = f32(d.v);
    std::vector<float> o(d.res.size(), 9);
    Config shorter = c;
    shorter.lenQ = {2, 3}; shorter.lenK = {1, 2};
    const Map none = {{-1, -1, -1, -1, -1, -1, -1, -1}, 0};
    auto forward = [&](const int* lo, const int* hi, const int* lq, const int* lk, int step, const void* residual, size_t rs, void* rsv) {
        return cudnnMultiHeadAttnForward(h, a.attn, step, lo, hi, lq, lk, a.q, q.data(), residual, a.k, k.data(), a.v, v.data(), a.o, o.data(), 0,
            nullptr, a.ws, a.work.data(), rs, rsv);
    };
    ok(forward(c.lo.data(), c.hi.data(), shorter.lenQ.data(), shorter.lenK.data(), -1, nullptr, 0, nullptr), "device lengths");
    check(difference(o, reference(shorter, none, d, 9)) < 1e-6, "device lengths' values");
    const int past[3] = {3, 3, 4}, back[3] = {2, 2, 2}, early[3] = {1, 1, 1};
    bad(forward(c.lo.data(), past, nullptr, nullptr, -1, nullptr, 0, nullptr), "a window past the keys");
    bad(forward(back, early, nullptr, nullptr, -1, nullptr, 0, nullptr), "a window that ends before it starts");
    bad(forward(c.lo.data(), c.hi.data(), nullptr, nullptr, 3, nullptr, 0, nullptr), "a step past the queries");
    bad(forward(c.lo.data(), c.hi.data(), nullptr, nullptr, -1, q.data(), 0, nullptr), "a residual of another size");
    std::vector<float> rsv(a.rs / 4);
    bad(forward(c.lo.data(), c.hi.data(), nullptr, nullptr, -1, nullptr, 4, rsv.data()), "a small reserve space");
    bad(cudnnMultiHeadAttnForward(h, nullptr, -1, c.lo.data(), c.hi.data(), nullptr, nullptr, a.q, q.data(), nullptr, a.k, k.data(), a.v, v.data(), a.o,
        o.data(), 0, nullptr, 0, nullptr, 0, nullptr), "no descriptor");

    // bfloat16, one key: the output is the value
    const Config one = {"bf16", 1, 1, 1, 2, 0, 0, 0, 0, false, false, 1, 1, 1, 1, {}, {}, {0}, {1}, false, false, 1};
    Call b;
    cudnnCreateAttnDescriptor(&b.attn);
    ok(cudnnSetAttnDescriptor(b.attn, 0, 1, 1, CUDNN_DATA_BFLOAT16, CUDNN_DATA_FLOAT, CUDNN_DEFAULT_MATH, nullptr, nullptr, 1, 1, 2, 0, 0, 0, 0, 1, 1, 1,
        1), "bfloat16");
    Config two = one;
    b.q = sequence(one, 1, 1, 1, {}, CUDNN_DATA_BFLOAT16, nullptr, "bf16"); b.k = sequence(one, 1, 1, 1, {}, CUDNN_DATA_BFLOAT16, nullptr, "bf16");
    b.v = sequence(two, 1, 1, 2, {}, CUDNN_DATA_BFLOAT16, nullptr, "bf16"); b.o = sequence(two, 1, 1, 2, {}, CUDNN_DATA_BFLOAT16, nullptr, "bf16");
    const uint16_t bq = 0x3f80, bk = 0x4000, bv[2] = {0x4040, 0xbf00};
    uint16_t bo[2] = {};
    const int lo = 0, hi = 1;
    ok(cudnnMultiHeadAttnForward(h, b.attn, -1, &lo, &hi, nullptr, nullptr, b.q, &bq, nullptr, b.k, &bk, b.v, bv, b.o, bo, 0, nullptr, 0, nullptr, 0,
        nullptr), "bfloat16 forward");
    check(bo[0] == bv[0] && bo[1] == bv[1], "bfloat16 values");
}

}  // namespace

int main() {
    std::cout << "=== Test: cuDNN Multi-Head Attention ===\n";
    cudnnHandle_t h;
    if (cudnnCreate(&h) != CUDNN_STATUS_SUCCESS) { std::cerr << "FAIL: cudnnCreate\n"; return 1; }
    const std::vector<Config> all = {
        // name, heads, q k v, projections q k v o, biases, one-to-one, B M Tq Tk, lengths q k, windows, time first, residual, scale
        {"self-attention", 2, 4, 4, 4, 3, 3, 3, 4, true, false, 2, 1, 3, 3, {}, {}, {0, 0, 0}, {3, 3, 3}, true, false, 0.577},
        {"no projections", 1, 3, 3, 2, 0, 0, 0, 0, false, false, 2, 1, 3, 4, {}, {}, {0, 0, 0}, {4, 4, 4}, false, false, 1.0},
        {"different sizes", 3, 2, 5, 3, 4, 4, 2, 6, false, false, 2, 1, 2, 4, {}, {}, {0, 0}, {4, 4}, false, false, 0.5},
        {"some projections", 2, 4, 3, 5, 0, 4, 0, 3, true, false, 1, 1, 3, 2, {}, {}, {0, 0, 0}, {2, 2, 2}, true, false, 0.5},
        {"heads side by side", 2, 3, 3, 3, 4, 4, 2, 0, true, false, 2, 1, 2, 3, {}, {}, {0, 0}, {3, 3}, true, false, 0.5},
        {"beams share keys", 2, 3, 3, 3, 2, 2, 2, 3, true, false, 2, 3, 3, 4, {3, 2, 1, 0, 3, 2}, {4, 2}, {0, 0, 0}, {4, 4, 4}, false, true, 0.7},
        {"beams with their own keys", 2, 3, 3, 3, 2, 2, 2, 3, true, true, 2, 2, 3, 4, {3, 2, 1, 3}, {4, 2, 3, 1}, {0, 0, 0}, {4, 4, 4}, true, true, 0.7},
        {"windows", 2, 3, 3, 3, 2, 2, 2, 3, false, false, 2, 1, 4, 5, {4, 3}, {5, 3}, {0, 0, 1, 2}, {1, 3, 4, 3}, false, true, 0.7},
    };
    for (const Config& c : all) run(h, c);
    dropout(h);
    contract(h);
    cudnnDestroy(h);
    std::cout << checks - failures << "/" << checks << " checks passed\n";
    return failures ? 1 : 0;
}
