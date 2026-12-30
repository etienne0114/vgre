/**
 * Test: cuDNN RNN Forward/Backward (P0-1 fix)
 *
 * Numerically verifies LSTM, GRU, and vanilla RNN against reference implementations.
 * Tests forward inference, forward training, BPTT (BackwardData), and weight gradients.
 */

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <string>
#include <cmath>
#include <cstring>
#include <vector>
#include <numeric>

#include "vgre/api/cudnn_shim.h"

// The RNN calls of cuDNN 5 to 7, which cudnn.h 9 no longer declares; the library keeps them.
extern "C" {
cudnnStatus_t cudnnSetRNNDescriptor(cudnnRNNDescriptor_t d, int hiddenSize, int numLayers,
    cudnnDropoutDescriptor_t dropoutDesc, cudnnRNNInputMode_t inputMode, cudnnDirectionMode_t direction,
    cudnnRNNMode_t mode, cudnnDataType_t dataType);
cudnnStatus_t cudnnGetRNNWorkspaceSize(cudnnHandle_t, cudnnRNNDescriptor_t rnnDesc, int T, const
    cudnnTensorDescriptor_t* xDesc, size_t* sizeInBytes);
cudnnStatus_t cudnnGetRNNTrainingReserveSize(cudnnHandle_t, cudnnRNNDescriptor_t rnnDesc, int T, const
    cudnnTensorDescriptor_t* xDesc, size_t* sizeInBytes);
cudnnStatus_t cudnnGetRNNParamsSize(cudnnHandle_t, cudnnRNNDescriptor_t rnnDesc, cudnnTensorDescriptor_t
    xDesc, size_t* sizeInBytes, cudnnDataType_t dataType);
cudnnStatus_t cudnnRNNForwardInference(cudnnHandle_t, cudnnRNNDescriptor_t rnnDesc, int T, const
    cudnnTensorDescriptor_t* xDesc, const void* x, cudnnTensorDescriptor_t, const void* hx,
    cudnnTensorDescriptor_t, const void* cx, cudnnFilterDescriptor_t, const void* w, const
    cudnnTensorDescriptor_t*, void* y, cudnnTensorDescriptor_t, void* hy, cudnnTensorDescriptor_t, void* cy,
    void*, size_t);
cudnnStatus_t cudnnRNNForwardTraining(cudnnHandle_t, cudnnRNNDescriptor_t rnnDesc, int T, const
    cudnnTensorDescriptor_t* xDesc, const void* x, cudnnTensorDescriptor_t, const void* hx,
    cudnnTensorDescriptor_t, const void* cx, cudnnFilterDescriptor_t, const void* w, const
    cudnnTensorDescriptor_t*, void* y, cudnnTensorDescriptor_t, void* hy, cudnnTensorDescriptor_t, void* cy,
    void*, size_t, void* rsv, size_t rsvSize);
cudnnStatus_t cudnnRNNBackwardData(cudnnHandle_t, cudnnRNNDescriptor_t rnnDesc, int T, const
    cudnnTensorDescriptor_t*, const void* y, const cudnnTensorDescriptor_t*, const void* dy,
    cudnnTensorDescriptor_t, const void* dhy, cudnnTensorDescriptor_t, const void* dcy,
    cudnnFilterDescriptor_t, const void* w, cudnnTensorDescriptor_t, const void* hx, cudnnTensorDescriptor_t,
    const void* cx, const cudnnTensorDescriptor_t* dxDesc, void* dx, cudnnTensorDescriptor_t, void* dhx,
    cudnnTensorDescriptor_t, void* dcx, void*, size_t, void* rsv, size_t rsvSize);
cudnnStatus_t cudnnRNNBackwardWeights(cudnnHandle_t, cudnnRNNDescriptor_t rnnDesc, int T, const
    cudnnTensorDescriptor_t* xDesc, const void* x, cudnnTensorDescriptor_t, const void* hx, const
    cudnnTensorDescriptor_t*, const void* y, void*, size_t, cudnnFilterDescriptor_t, void* dw, const void*
    rsv, size_t rsvSize);
cudnnStatus_t cudnnRNNForwardInferenceEx(cudnnHandle_t, cudnnRNNDescriptor_t rnnDesc, cudnnRNNDataDescriptor_t xD, const void* x,
    cudnnTensorDescriptor_t, const void* hx, cudnnTensorDescriptor_t, const void* cx, cudnnFilterDescriptor_t, const void* w,
    cudnnRNNDataDescriptor_t yD, void* y, cudnnTensorDescriptor_t, void* hy, cudnnTensorDescriptor_t, void* cy,
    void*, size_t, void*, size_t);
cudnnStatus_t cudnnRNNForwardTrainingEx(cudnnHandle_t, cudnnRNNDescriptor_t rnnDesc, cudnnRNNDataDescriptor_t xD, const void* x,
    cudnnTensorDescriptor_t, const void* hx, cudnnTensorDescriptor_t, const void* cx, cudnnFilterDescriptor_t, const void* w,
    cudnnRNNDataDescriptor_t yD, void* y, cudnnTensorDescriptor_t, void* hy, cudnnTensorDescriptor_t, void* cy,
    void*, size_t, void* rsv, size_t rsvSize, void*, size_t);
cudnnStatus_t cudnnRNNBackwardDataEx(cudnnHandle_t, cudnnRNNDescriptor_t rnnDesc, cudnnRNNDataDescriptor_t, const void* y,
    cudnnRNNDataDescriptor_t dyD, const void* dy, cudnnRNNDataDescriptor_t, const void*, cudnnTensorDescriptor_t,
    const void* dhy, cudnnTensorDescriptor_t, const void* dcy, cudnnFilterDescriptor_t, const void* w,
    cudnnTensorDescriptor_t, const void* hx, cudnnTensorDescriptor_t, const void* cx, cudnnRNNDataDescriptor_t dxD,
    void* dx, cudnnTensorDescriptor_t, void* dhx, cudnnTensorDescriptor_t, void* dcx, void*, size_t, void* rsv,
    size_t rsvSize, void*, size_t);
cudnnStatus_t cudnnRNNBackwardWeightsEx(cudnnHandle_t, cudnnRNNDescriptor_t rnnDesc, cudnnRNNDataDescriptor_t xD, const void* x,
    cudnnTensorDescriptor_t, const void* hx, cudnnRNNDataDescriptor_t, const void* y, void*, size_t, void* rsv,
    size_t rsvSize, cudnnFilterDescriptor_t, void* dw, void*, size_t);
}

// ── Reference implementations ─────────────────────────────────────────────────

static inline float ref_sig(float x) { return 1.f / (1.f + expf(-x)); }

// Reference vanilla RNN forward
// Weight layout: [W_ih: H×I | W_hh: H×H | b: H]
static void ref_rnn(int T, int B, int I, int H, const float* x, const float* hx,
                    const float* w, float* y)
{
    const float* W_ih=w, *W_hh=w+H*I, *b_ih=w+H*I+H*H, *b_hh=b_ih+H;   // double bias, the default
    std::vector<float> hp(B*H,0.f);
    if (hx) memcpy(hp.data(),hx,B*H*sizeof(float));
    for (int t=0;t<T;++t) {
        const float* xt=x+t*B*I; float* yt=y+t*B*H;
        for (int n=0;n<B;++n)
            for (int j=0;j<H;++j) {
                float s=b_ih[j]+b_hh[j];
                for(int k=0;k<I;++k) s+=W_ih[j*I+k]*xt[n*I+k];
                for(int k=0;k<H;++k) s+=W_hh[j*H+k]*hp[n*H+k];
                yt[n*H+j]=tanhf(s);
            }
        memcpy(hp.data(),yt,B*H*sizeof(float));
    }
}

// Reference LSTM forward
// Weight layout: [W_i_ih:H×I|W_f_ih:H×I|W_g_ih:H×I|W_o_ih:H×I |
//                 W_i_hh:H×H|...|W_o_hh:H×H | b_ih:4H | b_hh:4H]
static void ref_lstm(int T, int B, int I, int H, const float* x, const float* hx,
                     const float* cx, const float* w, float* y, float* cy_out)
{
    const float* W_ih=w, *W_hh=w+4*H*I, *b_ih=w+4*H*I+4*H*H, *b_hh=b_ih+4*H;
    std::vector<float> hp(B*H,0.f), cp(B*H,0.f);
    if (hx) memcpy(hp.data(),hx,B*H*sizeof(float));
    if (cx) memcpy(cp.data(),cx,B*H*sizeof(float));
    for (int t=0;t<T;++t) {
        const float* xt=x+t*B*I; float* yt=y+t*B*H;
        for (int n=0;n<B;++n)
            for (int j=0;j<H;++j) {
                float s0=b_ih[0*H+j]+b_hh[0*H+j];  // i pre-act
                float s1=b_ih[1*H+j]+b_hh[1*H+j];  // f
                float s2=b_ih[2*H+j]+b_hh[2*H+j];  // g
                float s3=b_ih[3*H+j]+b_hh[3*H+j];  // o
                for(int k=0;k<I;++k) {
                    s0+=W_ih[(0*H+j)*I+k]*xt[n*I+k];
                    s1+=W_ih[(1*H+j)*I+k]*xt[n*I+k];
                    s2+=W_ih[(2*H+j)*I+k]*xt[n*I+k];
                    s3+=W_ih[(3*H+j)*I+k]*xt[n*I+k];
                }
                for(int k=0;k<H;++k) {
                    s0+=W_hh[(0*H+j)*H+k]*hp[n*H+k];
                    s1+=W_hh[(1*H+j)*H+k]*hp[n*H+k];
                    s2+=W_hh[(2*H+j)*H+k]*hp[n*H+k];
                    s3+=W_hh[(3*H+j)*H+k]*hp[n*H+k];
                }
                float iv=ref_sig(s0), fv=ref_sig(s1), gv=tanhf(s2), ov=ref_sig(s3);
                float cn=fv*cp[n*H+j]+iv*gv;
                yt[n*H+j]=ov*tanhf(cn);
                cp[n*H+j]=cn;
            }
        memcpy(hp.data(),yt,B*H*sizeof(float));
    }
    if (cy_out) memcpy(cy_out,cp.data(),B*H*sizeof(float));
}

// Reference GRU forward
// Weight layout: [W_r_ih:H×I|W_z_ih:H×I|W_n_ih:H×I |
//                 W_r_hh:H×H|W_z_hh:H×H|W_n_hh:H×H | b_ih:3H | b_hh:3H]
static void ref_gru(int T, int B, int I, int H, const float* x, const float* hx,
                    const float* w, float* y)
{
    const float* W_ih=w, *W_hh=w+3*H*I, *b_ih=w+3*H*I+3*H*H, *b_hh=b_ih+3*H;
    std::vector<float> hp(B*H,0.f);
    if (hx) memcpy(hp.data(),hx,B*H*sizeof(float));
    for (int t=0;t<T;++t) {
        const float* xt=x+t*B*I; float* yt=y+t*B*H;
        for (int n=0;n<B;++n)
            for (int j=0;j<H;++j) {
                float sr=b_ih[0*H+j]+b_hh[0*H+j];
                float sz=b_ih[1*H+j]+b_hh[1*H+j];
                float snx=b_ih[2*H+j], snh=b_hh[2*H+j];
                for(int k=0;k<I;++k) {
                    sr+=W_ih[(0*H+j)*I+k]*xt[n*I+k];
                    sz+=W_ih[(1*H+j)*I+k]*xt[n*I+k];
                    snx+=W_ih[(2*H+j)*I+k]*xt[n*I+k];
                }
                for(int k=0;k<H;++k) {
                    sr+=W_hh[(0*H+j)*H+k]*hp[n*H+k];
                    sz+=W_hh[(1*H+j)*H+k]*hp[n*H+k];
                    snh+=W_hh[(2*H+j)*H+k]*hp[n*H+k];
                }
                float rv=ref_sig(sr), zv=ref_sig(sz), nv=tanhf(snx+rv*snh);
                yt[n*H+j]=(1.f-zv)*nv+zv*hp[n*H+j];
            }
        memcpy(hp.data(),yt,B*H*sizeof(float));
    }
}

static bool approx_eq(float a, float b, float eps=1e-3f) {
    if (std::isnan(a)||std::isnan(b)) return false;
    if (std::isinf(a)&&std::isinf(b)) return (a>0)==(b>0);
    return std::abs(a-b) <= eps+eps*std::abs(b);
}

// ── Test helpers ──────────────────────────────────────────────────────────────

struct RNNTest {
    cudnnHandle_t handle;
    int T, B, I, H, nL;
    cudnnRNNMode_t mode;

    // Built during setup
    std::vector<cudnnTensorDescriptor_t> xDesc, yDesc;
    cudnnTensorDescriptor_t hxDesc;
    cudnnRNNDescriptor_t rnnDesc;
    size_t rsvBytes, wsBytes;
    std::vector<float> x, hx, cx, w, y, hy, cy;
    size_t wCount;

    RNNTest(cudnnHandle_t h, int T, int B, int I, int H, int nL, cudnnRNNMode_t mode)
        : handle(h), T(T), B(B), I(I), H(H), nL(nL), mode(mode)
    {
        // Create descriptors
        xDesc.resize(T); yDesc.resize(T);
        for (int t=0;t<T;++t) {
            cudnnCreateTensorDescriptor(&xDesc[t]);
            cudnnSetTensor4dDescriptor(xDesc[t],CUDNN_TENSOR_NCHW,CUDNN_DATA_FLOAT,B,I,1,1);
            cudnnCreateTensorDescriptor(&yDesc[t]);
            cudnnSetTensor4dDescriptor(yDesc[t],CUDNN_TENSOR_NCHW,CUDNN_DATA_FLOAT,B,H,1,1);
        }
        cudnnCreateTensorDescriptor(&hxDesc);
        cudnnSetTensor4dDescriptor(hxDesc,CUDNN_TENSOR_NCHW,CUDNN_DATA_FLOAT,nL*B,H,1,1);
        cudnnCreateRNNDescriptor(&rnnDesc);
        cudnnSetRNNDescriptor(rnnDesc,H,nL,nullptr,CUDNN_LINEAR_INPUT,CUDNN_UNIDIRECTIONAL,mode,CUDNN_DATA_FLOAT);

        // Query sizes
        cudnnGetRNNTrainingReserveSize(handle,rnnDesc,T,xDesc.data(),&rsvBytes);
        cudnnGetRNNWorkspaceSize(handle,rnnDesc,T,xDesc.data(),&wsBytes);
        size_t wBytes=0;
        cudnnGetRNNParamsSize(handle,rnnDesc,xDesc[0],&wBytes,CUDNN_DATA_FLOAT);
        wCount=wBytes/sizeof(float);

        // Allocate buffers
        x.resize(T*B*I); hx.resize(nL*B*H,0.f); cx.resize(nL*B*H,0.f);
        w.resize(wCount); y.resize(T*B*H,0.f); hy.resize(nL*B*H,0.f); cy.resize(nL*B*H,0.f);

        // Fill with deterministic values (cast to int to avoid size_t underflow)
        for (size_t i=0;i<x.size();++i) x[i]=(float)((int)(i%7)-3)*0.1f;
        for (size_t i=0;i<w.size();++i) w[i]=(float)((int)(i%5)-2)*0.05f;
    }

    ~RNNTest() {
        for (int t=0;t<T;++t) {
            cudnnDestroyTensorDescriptor(xDesc[t]);
            cudnnDestroyTensorDescriptor(yDesc[t]);
        }
        cudnnDestroyTensorDescriptor(hxDesc);
        cudnnDestroyRNNDescriptor(rnnDesc);
    }
};

// ── The cuDNN 8 interface: every cell, direction, bias mode, layout and element type against a
//    reference written from the cell equations, and gradients against that reference's differences ──

namespace v8 {

int failures = 0, checks = 0;
bool check(bool ok, const std::string& what) {
    ++checks;
    if (!ok) { ++failures; if (failures <= 40) std::cerr << "FAIL [v8 " << what << "]\n"; }
    return ok;
}
bool ok(cudnnStatus_t s, const std::string& what) {
    return check(s == CUDNN_STATUS_SUCCESS, what + ": " + cudnnGetErrorString(s));
}
double rnd() {
    static unsigned s = 12345;
    s = s * 1103515245u + 12345u;
    return ((s >> 16) & 0x7fff) / 32768.0 * 2 - 1;
}

struct Config {
    std::string name;
    cudnnRNNMode_t mode;
    cudnnRNNBiasMode_t bias;
    bool bidirectional, skip;
    int I, H, P, L;   // P = 0: no projection
    cudnnRNNDataLayout_t layout;
    std::vector<int> len;
    int T;
    double clip;      // 0: none
    int dirs() const { return bidirectional ? 2 : 1; }
    int gates() const { return mode == CUDNN_LSTM ? 4 : mode == CUDNN_GRU ? 3 : 1; }
    int out() const { return P ? P : H; }
};

// Where every weight is, in elements from the start of the weight space; -1: absent.
struct Map {
    struct Pseudo { std::vector<long> wi, wr, bi, br; long pr; };
    std::vector<Pseudo> p;
    size_t count = 0;
};
struct Nets {
    std::vector<double> x, hx, cx;            // x: T x B x I, zero past a sequence's end
    std::vector<double> y, hy, cy;
};
double sig(double v) { return 1 / (1 + std::exp(-v)); }

void reference(const Config& c, const Map& m, const std::vector<double>& w, Nets& n) {
    const int B = static_cast<int>(c.len.size()), D = c.dirs(), G = c.gates(), H = c.H, P = c.out();
    std::vector<double> in = n.x;
    int width = c.I;
    n.hy.assign(static_cast<size_t>(c.L) * D * B * P, 0);
    n.cy.assign(static_cast<size_t>(c.L) * D * B * H, 0);
    for (int l = 0; l < c.L; ++l) {
        std::vector<double> out(static_cast<size_t>(c.T) * B * P * D, 0);
        for (int d = 0; d < D; ++d) {
            const Map::Pseudo& q = m.p[l * D + d];
            for (int b = 0; b < B; ++b) {
                std::vector<double> h(P), cell(H);
                const size_t s = static_cast<size_t>(l * D + d) * B + b;
                for (int i = 0; i < P; ++i) h[i] = n.hx[s * P + i];
                for (int i = 0; i < H; ++i) cell[i] = n.cx[s * H + i];
                for (int k = 0; k < c.len[b]; ++k) {
                    const int t = d ? c.len[b] - 1 - k : k;
                    const double* xt = &in[(static_cast<size_t>(t) * B + b) * width];
                    std::vector<double> next(H);
                    for (int j = 0; j < H; ++j) {
                        double a[4] = {}, r[4] = {};
                        for (int g = 0; g < G; ++g) {
                            if (q.wi[g] < 0) a[g] = xt[j];
                            else for (int i = 0; i < width; ++i) a[g] += w[q.wi[g] + j * width + i] * xt[i];
                            for (int i = 0; i < P; ++i) r[g] += w[q.wr[g] + j * P + i] * h[i];
                            if (q.bi[g] >= 0) a[g] += w[q.bi[g] + j];
                            if (q.br[g] >= 0) r[g] += w[q.br[g] + j];
                        }
                        if (c.mode == CUDNN_LSTM) {
                            double v = sig(a[1] + r[1]) * cell[j] + sig(a[0] + r[0]) * std::tanh(a[2] + r[2]);
                            if (c.clip > 0) v = std::max(-c.clip, std::min(c.clip, v));
                            next[j] = sig(a[3] + r[3]) * std::tanh(v);
                            cell[j] = v;
                        } else if (c.mode == CUDNN_GRU) {
                            const double z = sig(a[1] + r[1]);
                            next[j] = (1 - z) * std::tanh(a[2] + sig(a[0] + r[0]) * r[2]) + z * h[j];
                        } else {
                            next[j] = c.mode == CUDNN_RNN_RELU ? std::max(0.0, a[0] + r[0]) : std::tanh(a[0] + r[0]);
                        }
                    }
                    if (c.P) {
                        for (int i = 0; i < P; ++i) {
                            h[i] = 0;
                            for (int j = 0; j < H; ++j) h[i] += w[q.pr + i * H + j] * next[j];
                        }
                    } else {
                        h = next;
                    }
                    for (int i = 0; i < P; ++i) out[(static_cast<size_t>(t) * B + b) * P * D + d * P + i] = h[i];
                }
                for (int i = 0; i < P; ++i) n.hy[s * P + i] = h[i];
                for (int i = 0; i < H; ++i) n.cy[s * H + i] = cell[i];
            }
        }
        in.swap(out);
        width = P * D;
    }
    n.y = in;
}

// A sequence tensor's elements for (t, b) in the layout, from the definition of the layouts.
size_t place(const Config& c, int t, int b) {
    const int B = static_cast<int>(c.len.size());
    if (c.layout == CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_UNPACKED) return static_cast<size_t>(t) * B + b;
    if (c.layout == CUDNN_RNN_DATA_LAYOUT_BATCH_MAJOR_UNPACKED) return static_cast<size_t>(b) * c.T + t;
    size_t at = 0;
    for (int s = 0; s < t; ++s) for (int k = 0; k < B; ++k) at += c.len[k] > s;
    return at + b;
}
size_t places(const Config& c) {
    if (c.layout != CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_PACKED) return c.len.size() * static_cast<size_t>(c.T);
    size_t n = 0;
    for (int l : c.len) n += l;
    return n;
}
template <typename E>
std::vector<E> pack(const Config& c, const std::vector<double>& v, int width) {
    const int B = static_cast<int>(c.len.size());
    std::vector<E> o(places(c) * width, E(7));   // what is past a sequence's end must not matter
    for (int b = 0; b < B; ++b)
        for (int t = 0; t < c.len[b]; ++t)
            for (int i = 0; i < width; ++i)
                o[place(c, t, b) * width + i] = static_cast<E>(v[(static_cast<size_t>(t) * B + b) * width + i]);
    return o;
}
template <typename E>
std::vector<E> as(const std::vector<double>& v) { return std::vector<E>(v.begin(), v.end()); }

// Compares a sequence tensor with the reference's; the padding of an unpacked layout is `fill`.
template <typename E>
double difference(const Config& c, const std::vector<E>& got, const std::vector<double>& want, int width, double fill) {
    const int B = static_cast<int>(c.len.size());
    double worst = 0;
    for (int b = 0; b < B; ++b)
        for (int t = 0; t < c.T; ++t) {
            const bool in = t < c.len[b];
            if (!in && c.layout == CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_PACKED) continue;
            for (int i = 0; i < width; ++i) {
                const double e = std::fabs(static_cast<double>(got[place(c, t, b) * width + i]) -
                                           (in ? want[(static_cast<size_t>(t) * B + b) * width + i] : fill));
                if (!(e <= worst)) worst = e;
            }
        }
    return worst;
}
template <typename E>
double difference(const std::vector<E>& got, const std::vector<double>& want) {
    double worst = got.size() == want.size() ? 0 : 1e9;
    for (size_t i = 0; i < want.size() && i < got.size(); ++i) {
        const double e = std::fabs(static_cast<double>(got[i]) - want[i]);
        if (!(e <= worst)) worst = e;
    }
    return worst;
}

template <typename E>
void run(cudnnHandle_t h, const Config& c) {
    const cudnnDataType_t type = sizeof(E) == 8 ? CUDNN_DATA_DOUBLE : CUDNN_DATA_FLOAT;
    const std::string id = c.name + (sizeof(E) == 8 ? " double" : " float");
    const double tol = sizeof(E) == 8 ? 1e-12 : 2e-6, gradTol = sizeof(E) == 8 ? 2e-7 : 2e-4;
    const int B = static_cast<int>(c.len.size()), D = c.dirs(), P = c.out(), S = c.L * D;

    cudnnRNNDescriptor_t rnn;
    cudnnRNNDataDescriptor_t xd, yd;
    cudnnTensorDescriptor_t hd, cd, md, bd;
    cudnnCreateRNNDescriptor(&rnn); cudnnCreateRNNDataDescriptor(&xd); cudnnCreateRNNDataDescriptor(&yd);
    for (cudnnTensorDescriptor_t* t : {&hd, &cd, &md, &bd}) cudnnCreateTensorDescriptor(t);
    ok(cudnnSetRNNDescriptor_v8(rnn, CUDNN_RNN_ALGO_STANDARD, c.mode, c.bias, c.bidirectional ? CUDNN_BIDIRECTIONAL : CUDNN_UNIDIRECTIONAL,
        c.skip ? CUDNN_SKIP_INPUT : CUDNN_LINEAR_INPUT, type, type, CUDNN_DEFAULT_MATH, c.I, c.H, c.P ? c.P : c.H, c.L, nullptr,
        CUDNN_RNN_PADDED_IO_ENABLED), id + " descriptor");
    if (c.clip > 0) ok(cudnnRNNSetClip_v9(rnn, CUDNN_RNN_CLIP_MINMAX, -c.clip, c.clip), id + " clip");
    const double fill = c.layout == CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_PACKED ? 0 : -3;
    E fillE = static_cast<E>(fill);
    ok(cudnnSetRNNDataDescriptor(xd, type, c.layout, c.T, B, c.I, c.len.data(), nullptr), id + " x");
    ok(cudnnSetRNNDataDescriptor(yd, type, c.layout, c.T, B, P * D, c.len.data(), &fillE), id + " y");
    const int hdim[3] = {S, B, P}, cdim[3] = {S, B, c.H}, hstr[3] = {B * P, P, 1}, cstr[3] = {B * c.H, c.H, 1};
    cudnnSetTensorNdDescriptor(hd, type, 3, hdim, hstr);
    cudnnSetTensorNdDescriptor(cd, type, 3, cdim, cstr);

    // the weights: where they are, and that they fill the weight space exactly once
    size_t wBytes = 0;
    ok(cudnnGetRNNWeightSpaceSize(h, rnn, &wBytes), id + " weight size");
    std::vector<E> wE(wBytes / sizeof(E));
    Map m;
    m.count = wE.size();
    std::vector<int> used(wE.size(), 0);
    const int G = c.gates();
    for (int p = 0; p < S; ++p) {
        Map::Pseudo q;
        q.pr = -1;
        const int width = p / D == 0 ? c.I : P * D;
        for (int id2 = 0; id2 <= 2 * G; ++id2) {
            void *ma = nullptr, *ba = nullptr;
            if (!ok(cudnnGetRNNWeightParams(h, rnn, p, wBytes, wE.data(), id2, md, &ma, bd, &ba), id + " weight params")) return;
            const int rows = id2 == 2 * G ? P : c.H, cols = id2 < G ? width : id2 < 2 * G ? P : c.H;
            const bool hasM = id2 == 2 * G ? c.P != 0 : id2 >= G || !(c.skip && p / D == 0);
            const bool hasB = id2 < G ? c.bias == CUDNN_RNN_DOUBLE_BIAS || c.bias == CUDNN_RNN_SINGLE_INP_BIAS
                            : id2 < 2 * G && (c.bias == CUDNN_RNN_DOUBLE_BIAS || c.bias == CUDNN_RNN_SINGLE_REC_BIAS);
            check((ma != nullptr) == hasM && (ba != nullptr) == hasB, id + " which weights exist");
            cudnnDataType_t dt; int nd = 0, dim[CUDNN_DIM_MAX], str[CUDNN_DIM_MAX];
            if (ma) {
                cudnnGetTensorNdDescriptor(md, 3, &dt, &nd, dim, str);
                check(nd == 3 && dt == type && dim[0] == 1 && dim[1] == rows && dim[2] == cols && str[1] == cols && str[2] == 1,
                      id + " matrix shape");
                const long at = static_cast<E*>(ma) - wE.data();
                for (long i = 0; i < static_cast<long>(rows) * cols; ++i) ++used[at + i];
            }
            if (ba) {
                cudnnGetTensorNdDescriptor(bd, 3, &dt, &nd, dim, str);
                check(nd == 3 && dim[0] == 1 && dim[1] == c.H && dim[2] == 1, id + " bias shape");
                const long at = static_cast<E*>(ba) - wE.data();
                for (int i = 0; i < c.H; ++i) ++used[at + i];
            }
            const long mo = ma ? static_cast<E*>(ma) - wE.data() : -1, bo = ba ? static_cast<E*>(ba) - wE.data() : -1;
            if (id2 < G) { q.wi.push_back(mo); q.bi.push_back(bo); }
            else if (id2 < 2 * G) { q.wr.push_back(mo); q.br.push_back(bo); }
            else q.pr = mo;
        }
        m.p.push_back(q);
    }
    check(std::all_of(used.begin(), used.end(), [](int u) { return u == 1; }), id + " weights cover the space once");

    std::vector<double> w(wE.size());
    for (double& v : w) v = static_cast<double>(static_cast<E>(0.8 * rnd()));
    wE = as<E>(w);
    Nets n;
    n.x.assign(static_cast<size_t>(c.T) * B * c.I, 0);
    for (int b = 0; b < B; ++b) for (int t = 0; t < c.len[b]; ++t) for (int i = 0; i < c.I; ++i)
        n.x[(static_cast<size_t>(t) * B + b) * c.I + i] = static_cast<double>(static_cast<E>(rnd()));
    n.hx.resize(static_cast<size_t>(S) * B * P); n.cx.resize(static_cast<size_t>(S) * B * c.H);
    for (double& v : n.hx) v = static_cast<double>(static_cast<E>(rnd()));
    for (double& v : n.cx) v = static_cast<double>(static_cast<E>(rnd()));
    reference(c, m, w, n);

    const bool lstm = c.mode == CUDNN_LSTM;
    const std::vector<E> x = pack<E>(c, n.x, c.I), hx = as<E>(n.hx), cx = as<E>(n.cx);
    std::vector<E> y(places(c) * P * D, E(99)), hy(n.hy.size()), cy(n.cy.size());
    size_t ws = 0, rs = 1;
    ok(cudnnGetRNNTempSpaceSizes(h, rnn, CUDNN_FWD_MODE_INFERENCE, xd, &ws, &rs), id + " sizes");
    check(rs == 0, id + " inference keeps nothing");
    std::vector<char> work(ws);
    std::vector<int32_t> devLen(c.len.begin(), c.len.end());
    ok(cudnnRNNForward(h, rnn, CUDNN_FWD_MODE_INFERENCE, devLen.data(), xd, x.data(), yd, y.data(), hd, hx.data(), hy.data(), cd,
        cx.data(), cy.data(), wBytes, wE.data(), ws, work.data(), 0, nullptr), id + " inference");
    check(difference(c, y, n.y, P * D, fill) < tol, id + " inference y");
    check(difference(hy, n.hy) < tol, id + " inference hy");
    if (lstm) check(difference(cy, n.cy) < tol, id + " inference cy");

    ok(cudnnGetRNNTempSpaceSizes(h, rnn, CUDNN_FWD_MODE_TRAINING, xd, &ws, &rs), id + " training sizes");
    std::vector<double> reserve(rs / sizeof(double) + 1);
    std::fill(y.begin(), y.end(), E(99));
    ok(cudnnRNNForward(h, rnn, CUDNN_FWD_MODE_TRAINING, devLen.data(), xd, x.data(), yd, y.data(), hd, hx.data(), hy.data(), cd,
        cx.data(), cy.data(), wBytes, wE.data(), ws, work.data(), rs, reserve.data()), id + " training");
    check(difference(c, y, n.y, P * D, fill) < tol, id + " training y");

    // the gradient of  sum(gy . y) + sum(gh . hy) + sum(gc . cy)
    std::vector<double> gy(n.y.size()), gh(n.hy.size()), gc(n.cy.size());
    for (std::vector<double>* g : {&gy, &gh, &gc}) for (double& v : *g) v = static_cast<double>(static_cast<E>(rnd()));
    auto loss = [&](const std::vector<double>& ww, Nets& s) {
        reference(c, m, ww, s);
        double r = 0;
        for (int b = 0; b < B; ++b) for (int t = 0; t < c.len[b]; ++t) for (int i = 0; i < P * D; ++i) {
            const size_t e = (static_cast<size_t>(t) * B + b) * P * D + i;
            r += gy[e] * s.y[e];
        }
        for (size_t i = 0; i < gh.size(); ++i) r += gh[i] * s.hy[i];
        if (lstm) for (size_t i = 0; i < gc.size(); ++i) r += gc[i] * s.cy[i];
        return r;
    };
    auto slope = [&](std::vector<double>& ww, Nets& s, double& v) {
        const double keep = v, eps = 1e-6;
        v = keep + eps; const double hi = loss(ww, s);
        v = keep - eps; const double lo = loss(ww, s);
        v = keep;
        return (hi - lo) / (2 * eps);
    };
    std::vector<E> dx(x.size(), E(5)), dhx(hx.size()), dcx(cx.size()), dw(wE.size(), E(0.5));
    const std::vector<E> dy = pack<E>(c, gy, P * D), dhy = as<E>(gh), dcy = as<E>(gc);
    ok(cudnnRNNBackwardData_v8(h, rnn, devLen.data(), yd, y.data(), dy.data(), xd, dx.data(), hd, hx.data(), dhy.data(), dhx.data(),
        cd, cx.data(), dcy.data(), dcx.data(), wBytes, wE.data(), ws, work.data(), rs, reserve.data()), id + " backward data");
    ok(cudnnRNNBackwardWeights_v8(h, rnn, CUDNN_WGRAD_MODE_ADD, devLen.data(), xd, x.data(), hd, hx.data(), yd, y.data(), wBytes,
        dw.data(), ws, work.data(), rs, reserve.data()), id + " backward weights");
    std::vector<double> want(w.size()), vary = w;
    Nets s = n;
    for (size_t i = 0; i < w.size(); ++i) want[i] = slope(vary, s, vary[i]) + 0.5;
    check(difference(dw, want) < gradTol, id + " dw, added: " + std::to_string(difference(dw, want)));
    ok(cudnnRNNBackwardWeights_v8(h, rnn, CUDNN_WGRAD_MODE_SET, devLen.data(), xd, x.data(), hd, hx.data(), yd, y.data(), wBytes,
        dw.data(), ws, work.data(), rs, reserve.data()), id + " backward weights, set");
    for (double& v : want) v -= 0.5;
    check(difference(dw, want) < gradTol, id + " dw, set");
    want.assign(n.x.size(), 0);
    for (int b = 0; b < B; ++b) for (int t = 0; t < c.len[b]; ++t) for (int i = 0; i < c.I; ++i) {
        const size_t e = (static_cast<size_t>(t) * B + b) * c.I + i;
        want[e] = slope(vary, s, s.x[e]);
    }
    check(difference(c, dx, want, c.I, 0) < gradTol, id + " dx: " + std::to_string(difference(c, dx, want, c.I, 0)));
    want.resize(n.hx.size());
    for (size_t i = 0; i < want.size(); ++i) want[i] = slope(vary, s, s.hx[i]);
    check(difference(dhx, want) < gradTol, id + " dhx");
    if (lstm) {
        want.resize(n.cx.size());
        for (size_t i = 0; i < want.size(); ++i) want[i] = slope(vary, s, s.cx[i]);
        check(difference(dcx, want) < gradTol, id + " dcx");
    }
    // without initial states they are zero
    std::fill(n.hx.begin(), n.hx.end(), 0.0); std::fill(n.cx.begin(), n.cx.end(), 0.0);
    reference(c, m, w, n);
    ok(cudnnRNNForward(h, rnn, CUDNN_FWD_MODE_INFERENCE, devLen.data(), xd, x.data(), yd, y.data(), hd, nullptr, nullptr, cd,
        nullptr, nullptr, wBytes, wE.data(), ws, work.data(), 0, nullptr), id + " no states");
    check(difference(c, y, n.y, P * D, fill) < tol, id + " y without states");

    // a weight space or a reserve space that is too small
    check(cudnnRNNForward(h, rnn, CUDNN_FWD_MODE_INFERENCE, devLen.data(), xd, x.data(), yd, y.data(), hd, nullptr, nullptr, cd,
        nullptr, nullptr, wBytes - 1, wE.data(), ws, work.data(), 0, nullptr) == CUDNN_STATUS_BAD_PARAM, id + " small weights");
    check(cudnnRNNForward(h, rnn, CUDNN_FWD_MODE_TRAINING, devLen.data(), xd, x.data(), yd, y.data(), hd, nullptr, nullptr, cd,
        nullptr, nullptr, wBytes, wE.data(), ws, work.data(), rs - 1, reserve.data()) == CUDNN_STATUS_BAD_PARAM, id + " small reserve");

    cudnnDestroyRNNDescriptor(rnn); cudnnDestroyRNNDataDescriptor(xd); cudnnDestroyRNNDataDescriptor(yd);
    for (cudnnTensorDescriptor_t t : {hd, cd, md, bd}) cudnnDestroyTensorDescriptor(t);
}

// Dropout between the layers: the same seed gives the same mask, and the gradient is that of the
// network with that mask (the library's own differences with the state set again before each run).
void dropout(cudnnHandle_t h) {
    const int T = 3, B = 2, I = 3, H = 4, L = 3, len[2] = {3, 2};
    size_t bytes = 0;
    cudnnDropoutGetStatesSize(h, &bytes);
    std::vector<char> state(bytes);
    cudnnDropoutDescriptor_t drop;
    cudnnRNNDescriptor_t rnn;
    cudnnRNNDataDescriptor_t xd, yd;
    cudnnCreateDropoutDescriptor(&drop); cudnnCreateRNNDescriptor(&rnn);
    cudnnCreateRNNDataDescriptor(&xd); cudnnCreateRNNDataDescriptor(&yd);
    ok(cudnnSetDropoutDescriptor(drop, h, 0.4f, state.data(), bytes, 77), "dropout state");
    ok(cudnnSetRNNDescriptor_v8(rnn, CUDNN_RNN_ALGO_STANDARD, CUDNN_GRU, CUDNN_RNN_DOUBLE_BIAS, CUDNN_UNIDIRECTIONAL, CUDNN_LINEAR_INPUT,
        CUDNN_DATA_DOUBLE, CUDNN_DATA_DOUBLE, CUDNN_DEFAULT_MATH, I, H, H, L, drop, 0), "dropout rnn");
    cudnnSetRNNDataDescriptor(xd, CUDNN_DATA_DOUBLE, CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_UNPACKED, T, B, I, len, nullptr);
    cudnnSetRNNDataDescriptor(yd, CUDNN_DATA_DOUBLE, CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_UNPACKED, T, B, H, len, nullptr);
    size_t wb = 0, ws = 0, rs = 0;
    cudnnGetRNNWeightSpaceSize(h, rnn, &wb);
    cudnnGetRNNTempSpaceSizes(h, rnn, CUDNN_FWD_MODE_TRAINING, xd, &ws, &rs);
    std::vector<double> w(wb / 8), x(T * B * I), y(T * B * H), gy(T * B * H), rsv(rs / 8), dx(x.size()), dw(w.size()), plain(y.size());
    std::vector<char> work(ws);
    for (std::vector<double>* v : {&w, &x, &gy}) for (double& e : *v) e = rnd();
    auto forward = [&](bool reseed) {
        if (reseed) cudnnSetDropoutDescriptor(drop, h, 0.4f, state.data(), bytes, 77);
        ok(cudnnRNNForward(h, rnn, CUDNN_FWD_MODE_TRAINING, nullptr, xd, x.data(), yd, y.data(), nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, wb, w.data(), ws, work.data(), rs, rsv.data()), "dropout forward");
        double s = 0;
        for (int t = 0; t < T; ++t) for (int b = 0; b < B; ++b) if (t < len[b]) for (int i = 0; i < H; ++i)
            s += gy[(t * B + b) * H + i] * y[(t * B + b) * H + i];
        return s;
    };
    const double first = forward(true);
    const std::vector<double> y1 = y;
    check(forward(true) == first && y == y1, "dropout repeats with its seed");
    forward(false);
    check(y != y1, "dropout moves on without it");
    cudnnRNNForward(h, rnn, CUDNN_FWD_MODE_INFERENCE, nullptr, xd, x.data(), yd, plain.data(), nullptr, nullptr, nullptr, nullptr, nullptr,
        nullptr, wb, w.data(), ws, work.data(), 0, nullptr);
    check(plain != y1, "inference has no dropout");
    forward(true);
    ok(cudnnRNNBackwardData_v8(h, rnn, nullptr, yd, y.data(), gy.data(), xd, dx.data(), nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        nullptr, nullptr, wb, w.data(), ws, work.data(), rs, rsv.data()), "dropout backward data");
    ok(cudnnRNNBackwardWeights_v8(h, rnn, CUDNN_WGRAD_MODE_SET, nullptr, xd, x.data(), nullptr, nullptr, yd, y.data(), wb, dw.data(), ws,
        work.data(), rs, rsv.data()), "dropout backward weights");
    double worst = 0;
    auto against = [&](std::vector<double>& v, const std::vector<double>& d) {
        for (size_t i = 0; i < v.size(); ++i) {
            const double keep = v[i];
            v[i] = keep + 1e-6; const double hi = forward(true);
            v[i] = keep - 1e-6; const double lo = forward(true);
            v[i] = keep;
            const double e = std::fabs((hi - lo) / 2e-6 - d[i]);
            if (!(e <= worst)) worst = e;
        }
    };
    against(x, dx);
    against(w, dw);
    check(worst < 1e-7, "dropout gradients: " + std::to_string(worst));
    cudnnDestroyRNNDataDescriptor(xd); cudnnDestroyRNNDataDescriptor(yd);
    cudnnDestroyRNNDescriptor(rnn); cudnnDestroyDropoutDescriptor(drop);
}

// What the descriptors hold, what they refuse, and data in half precision.
void descriptors(cudnnHandle_t h) {
    cudnnRNNDescriptor_t rnn;
    cudnnRNNDataDescriptor_t d;
    cudnnCreateRNNDescriptor(&rnn); cudnnCreateRNNDataDescriptor(&d);
    auto set = [&](cudnnRNNMode_t mode, cudnnRNNInputMode_t in, cudnnDataType_t type, cudnnDataType_t prec, int I, int H, int P, int L) {
        return cudnnSetRNNDescriptor_v8(rnn, CUDNN_RNN_ALGO_PERSIST_DYNAMIC, mode, CUDNN_RNN_SINGLE_REC_BIAS, CUDNN_BIDIRECTIONAL, in, type,
            prec, CUDNN_TENSOR_OP_MATH, I, H, P, L, nullptr, CUDNN_RNN_PADDED_IO_ENABLED);
    };
    ok(set(CUDNN_LSTM, CUDNN_LINEAR_INPUT, CUDNN_DATA_HALF, CUDNN_DATA_FLOAT, 5, 7, 3, 2), "descriptor");
    cudnnRNNAlgo_t algo; cudnnRNNMode_t mode; cudnnRNNBiasMode_t bias; cudnnDirectionMode_t dir; cudnnRNNInputMode_t in;
    cudnnDataType_t type, prec; cudnnMathType_t math; int32_t I, H, P, L; cudnnDropoutDescriptor_t drop; uint32_t aux;
    ok(cudnnGetRNNDescriptor_v8(rnn, &algo, &mode, &bias, &dir, &in, &type, &prec, &math, &I, &H, &P, &L, &drop, &aux), "descriptor read");
    check(algo == CUDNN_RNN_ALGO_PERSIST_DYNAMIC && mode == CUDNN_LSTM && bias == CUDNN_RNN_SINGLE_REC_BIAS && dir == CUDNN_BIDIRECTIONAL &&
          in == CUDNN_LINEAR_INPUT && type == CUDNN_DATA_HALF && prec == CUDNN_DATA_FLOAT && math == CUDNN_TENSOR_OP_MATH && I == 5 && H == 7 &&
          P == 3 && L == 2 && !drop && aux == CUDNN_RNN_PADDED_IO_ENABLED, "descriptor values");
    ok(cudnnBuildRNNDynamic(h, rnn, 4), "build dynamic");
    check(set(CUDNN_LSTM, CUDNN_LINEAR_INPUT, CUDNN_DATA_FLOAT, CUDNN_DATA_FLOAT, 5, 7, 8, 1) == CUDNN_STATUS_BAD_PARAM, "projection > hidden");
    check(set(CUDNN_GRU, CUDNN_LINEAR_INPUT, CUDNN_DATA_FLOAT, CUDNN_DATA_FLOAT, 5, 7, 3, 1) == CUDNN_STATUS_NOT_SUPPORTED, "GRU projection");
    check(set(CUDNN_GRU, CUDNN_SKIP_INPUT, CUDNN_DATA_FLOAT, CUDNN_DATA_FLOAT, 5, 7, 7, 1) == CUDNN_STATUS_BAD_PARAM, "skip input size");
    check(set(CUDNN_GRU, CUDNN_LINEAR_INPUT, CUDNN_DATA_INT8, CUDNN_DATA_FLOAT, 5, 7, 7, 1) == CUDNN_STATUS_NOT_SUPPORTED, "int8 rnn");
    ok(cudnnRNNSetClip_v9(rnn, CUDNN_RNN_CLIP_MINMAX, -2, 3), "clip");
    cudnnRNNClipMode_t cm; cudnnNanPropagation_t nan; double lo = 0, hi = 0;
    ok(cudnnRNNGetClip_v8(rnn, &cm, &nan, &lo, &hi), "clip read");
    check(cm == CUDNN_RNN_CLIP_MINMAX && lo == -2 && hi == 3, "clip values");
    lo = hi = 0;
    ok(cudnnRNNGetClip_v9(rnn, &cm, &lo, &hi), "clip read 9");
    check(cm == CUDNN_RNN_CLIP_MINMAX && lo == -2 && hi == 3, "clip values 9");
    check(cudnnRNNSetClip_v9(rnn, CUDNN_RNN_CLIP_MINMAX, 3, -2) == CUDNN_STATUS_BAD_PARAM, "clip order");

    int rising[3] = {1, 2, 3}, falling[3] = {3, 2, 1}, tooLong[3] = {5, 2, 1}, got[3] = {};
    float pad = 2.5f, padGot = 0;
    check(cudnnSetRNNDataDescriptor(d, CUDNN_DATA_FLOAT, CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_PACKED, 4, 3, 2, rising, nullptr) ==
          CUDNN_STATUS_BAD_PARAM, "packed sequences go longest first");
    check(cudnnSetRNNDataDescriptor(d, CUDNN_DATA_FLOAT, CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_UNPACKED, 4, 3, 2, tooLong, nullptr) ==
          CUDNN_STATUS_BAD_PARAM, "sequence longer than the tensor");
    ok(cudnnSetRNNDataDescriptor(d, CUDNN_DATA_FLOAT, CUDNN_RNN_DATA_LAYOUT_BATCH_MAJOR_UNPACKED, 4, 3, 2, falling, &pad), "data");
    cudnnRNNDataLayout_t layout; int T, B, V;
    ok(cudnnGetRNNDataDescriptor(d, &type, &layout, &T, &B, &V, 3, got, &padGot), "data read");
    check(type == CUDNN_DATA_FLOAT && layout == CUDNN_RNN_DATA_LAYOUT_BATCH_MAJOR_UNPACKED && T == 4 && B == 3 && V == 2 &&
          std::equal(got, got + 3, falling) && padGot == 2.5f, "data values");

    // a RELU cell on bfloat16: y = max(0, W x) with values it holds exactly
    ok(cudnnSetRNNDescriptor_v8(rnn, CUDNN_RNN_ALGO_STANDARD, CUDNN_RNN_RELU, CUDNN_RNN_NO_BIAS, CUDNN_UNIDIRECTIONAL, CUDNN_LINEAR_INPUT,
        CUDNN_DATA_BFLOAT16, CUDNN_DATA_FLOAT, CUDNN_DEFAULT_MATH, 1, 1, 1, 1, nullptr, 0), "bfloat16");
    cudnnRNNSetClip_v9(rnn, CUDNN_RNN_CLIP_NONE, 0, 0);
    const int one[1] = {2};
    cudnnSetRNNDataDescriptor(d, CUDNN_DATA_BFLOAT16, CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_UNPACKED, 2, 1, 1, one, nullptr);
    auto bf = [](float f) { uint32_t u; std::memcpy(&u, &f, 4); return static_cast<uint16_t>(u >> 16); };
    uint16_t x[2] = {bf(1.5f), bf(-1.f)}, w[2] = {bf(2.f), bf(0.5f)}, y[2] = {};
    size_t wb = 0;
    cudnnGetRNNWeightSpaceSize(h, rnn, &wb);
    check(wb == 4, "bfloat16 weight size");
    ok(cudnnRNNForward(h, rnn, CUDNN_FWD_MODE_INFERENCE, nullptr, d, x, d, y, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, wb, w, 0,
        nullptr, 0, nullptr), "bfloat16 forward");
    check(y[0] == bf(3.f) && y[1] == bf(0.f), "bfloat16 values");
    cudnnDestroyRNNDescriptor(rnn); cudnnDestroyRNNDataDescriptor(d);
}

// The Ex calls of cuDNN 7 compute what the version 8 calls do; the weights' gradient is added.
void sequenceCalls(cudnnHandle_t h) {
    cudnnRNNDescriptor_t rnn; cudnnRNNDataDescriptor_t xd, yd;
    cudnnCreateRNNDescriptor(&rnn); cudnnCreateRNNDataDescriptor(&xd); cudnnCreateRNNDataDescriptor(&yd);
    const int T = 4, B = 3, I = 2, H = 3, len[3] = {4, 3, 1};
    check(cudnnSetRNNDescriptor_v8(rnn, CUDNN_RNN_ALGO_STANDARD, static_cast<cudnnRNNMode_t>(9), CUDNN_RNN_DOUBLE_BIAS, CUDNN_UNIDIRECTIONAL,
        CUDNN_LINEAR_INPUT, CUDNN_DATA_FLOAT, CUDNN_DATA_FLOAT, CUDNN_DEFAULT_MATH, I, H, H, 1, nullptr, 0) == CUDNN_STATUS_BAD_PARAM, "no such cell");
    ok(cudnnSetRNNDescriptor_v8(rnn, CUDNN_RNN_ALGO_STANDARD, CUDNN_LSTM, CUDNN_RNN_DOUBLE_BIAS, CUDNN_UNIDIRECTIONAL, CUDNN_LINEAR_INPUT,
        CUDNN_DATA_FLOAT, CUDNN_DATA_FLOAT, CUDNN_DEFAULT_MATH, I, H, H, 1, nullptr, CUDNN_RNN_PADDED_IO_ENABLED), "lstm");
    ok(cudnnSetRNNDataDescriptor(xd, CUDNN_DATA_FLOAT, CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_UNPACKED, T, B, I, len, nullptr), "x");
    ok(cudnnSetRNNDataDescriptor(yd, CUDNN_DATA_FLOAT, CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_UNPACKED, T, B, H, len, nullptr), "y");
    cudnnTensorDescriptor_t hd;
    const int hdims[3] = {1, B, H};
    cudnnCreateTensorDescriptor(&hd); ok(cudnnSetTensorNdDescriptorEx(hd, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, 3, hdims), "states");
    size_t wb = 0, ws = 0, rs = 0;
    ok(cudnnGetRNNWeightSpaceSize(h, rnn, &wb), "weights"); ok(cudnnGetRNNTempSpaceSizes(h, rnn, CUDNN_FWD_MODE_TRAINING, xd, &ws, &rs), "space");
    int seed = 0;
    auto values = [&](size_t n) { std::vector<float> v(n); for (float& e : v) e = static_cast<float>((++seed * 37) % 41 - 20) / 20; return v; };
    typedef std::vector<float> V;
    const V x = values(T * B * I), w = values(wb / 4), h0 = values(B * H), c0 = values(B * H), dy = values(T * B * H), dh = values(B * H), dc = values(B * H), g0 = values(wb / 4);
    std::vector<char> work(ws + 1);
    std::vector<double> keep[2] = {std::vector<double>(rs / 8 + 1), std::vector<double>(rs / 8 + 1)};
    V y[3], hn[3], cn[3], dx[2], dh0[2], dc0[2], dw[2] = {g0, g0};
    for (int i = 0; i < 3; ++i) { y[i].resize(T * B * H); hn[i].resize(B * H); cn[i].resize(B * H); }
    for (int i = 0; i < 2; ++i) { dx[i].resize(T * B * I); dh0[i].resize(B * H); dc0[i].resize(B * H); }
    ok(cudnnRNNForward(h, rnn, CUDNN_FWD_MODE_TRAINING, nullptr, xd, x.data(), yd, y[0].data(), hd, h0.data(), hn[0].data(), hd, c0.data(), cn[0].data(), wb, w.data(), ws, work.data(), rs, keep[0].data()), "forward");
    ok(cudnnRNNForwardTrainingEx(h, rnn, xd, x.data(), hd, h0.data(), hd, c0.data(), nullptr, w.data(), yd, y[1].data(), hd, hn[1].data(), hd, cn[1].data(), work.data(), ws, keep[1].data(), rs, nullptr, 0), "Ex forward");
    ok(cudnnRNNForwardInferenceEx(h, rnn, xd, x.data(), hd, h0.data(), hd, c0.data(), nullptr, w.data(), yd, y[2].data(), hd, hn[2].data(), hd, cn[2].data(), work.data(), ws, nullptr, 0), "Ex inference");
    for (int i = 1; i < 3; ++i) check(y[i] == y[0] && hn[i] == hn[0] && cn[i] == cn[0], "Ex forward gives the same");
    ok(cudnnRNNBackwardData_v8(h, rnn, nullptr, yd, y[0].data(), dy.data(), xd, dx[0].data(), hd, h0.data(), dh.data(), dh0[0].data(), hd, c0.data(), dc.data(), dc0[0].data(), wb, w.data(), ws, work.data(), rs, keep[0].data()), "backward");
    ok(cudnnRNNBackwardDataEx(h, rnn, yd, y[1].data(), yd, dy.data(), nullptr, nullptr, hd, dh.data(), hd, dc.data(), nullptr, w.data(), hd, h0.data(), hd, c0.data(), xd, dx[1].data(), hd, dh0[1].data(), hd, dc0[1].data(),
        work.data(), ws, keep[1].data(), rs, nullptr, 0), "Ex backward");
    check(dx[1] == dx[0] && dh0[1] == dh0[0] && dc0[1] == dc0[0], "Ex backward gives the same");
    ok(cudnnRNNBackwardWeights_v8(h, rnn, CUDNN_WGRAD_MODE_ADD, nullptr, xd, x.data(), hd, h0.data(), yd, y[0].data(), wb, dw[0].data(), ws, work.data(), rs, keep[0].data()), "weights");
    ok(cudnnRNNBackwardWeightsEx(h, rnn, xd, x.data(), hd, h0.data(), yd, y[1].data(), work.data(), ws, keep[1].data(), rs, nullptr, dw[1].data(), nullptr, 0), "Ex weights");
    check(dw[1] == dw[0] && dw[0] != g0, "Ex weights gives the same");
    check(cudnnRNNForwardTrainingEx(h, rnn, nullptr, x.data(), hd, h0.data(), hd, c0.data(), nullptr, w.data(), yd, y[1].data(), hd, nullptr, hd, nullptr, nullptr, 0, keep[1].data(), rs, nullptr, 0) == CUDNN_STATUS_BAD_PARAM, "Ex without a sequence");
    cudnnDestroyTensorDescriptor(hd); cudnnDestroyRNNDescriptor(rnn); cudnnDestroyRNNDataDescriptor(xd); cudnnDestroyRNNDataDescriptor(yd);
}

int main(cudnnHandle_t h) {
    sequenceCalls(h);
    const auto SEQ = CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_UNPACKED, BAT = CUDNN_RNN_DATA_LAYOUT_BATCH_MAJOR_UNPACKED,
               PACKED = CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_PACKED;
    const std::vector<Config> all = {
        {"tanh", CUDNN_RNN_TANH, CUDNN_RNN_DOUBLE_BIAS, false, false, 3, 4, 0, 1, SEQ, {4, 4}, 4, 0},
        {"relu 2 layers both ways", CUDNN_RNN_RELU, CUDNN_RNN_SINGLE_INP_BIAS, true, false, 3, 4, 0, 2, BAT, {2, 4, 1}, 4, 0},
        {"lstm", CUDNN_LSTM, CUDNN_RNN_DOUBLE_BIAS, false, false, 3, 4, 0, 1, SEQ, {4, 4}, 4, 0},
        {"lstm 2 layers both ways packed", CUDNN_LSTM, CUDNN_RNN_DOUBLE_BIAS, true, false, 3, 4, 0, 2, PACKED, {5, 3, 3, 1}, 5, 0},
        {"lstm projection", CUDNN_LSTM, CUDNN_RNN_NO_BIAS, false, false, 3, 5, 2, 2, SEQ, {2, 5, 3}, 5, 0},
        {"lstm projection both ways", CUDNN_LSTM, CUDNN_RNN_SINGLE_REC_BIAS, true, false, 2, 4, 3, 2, BAT, {3, 0, 2}, 3, 0},
        {"lstm clip", CUDNN_LSTM, CUDNN_RNN_DOUBLE_BIAS, false, false, 3, 4, 0, 1, SEQ, {4, 3}, 4, 0.25},
        {"lstm skip input", CUDNN_LSTM, CUDNN_RNN_DOUBLE_BIAS, true, true, 4, 4, 0, 2, SEQ, {3, 2}, 3, 0},
        {"gru", CUDNN_GRU, CUDNN_RNN_DOUBLE_BIAS, false, false, 3, 4, 0, 1, SEQ, {4, 4}, 4, 0},
        {"gru 2 layers both ways packed", CUDNN_GRU, CUDNN_RNN_DOUBLE_BIAS, true, false, 3, 4, 0, 2, PACKED, {4, 2, 1}, 4, 0},
        {"gru skip input, no bias", CUDNN_GRU, CUDNN_RNN_NO_BIAS, false, true, 4, 4, 0, 2, BAT, {1, 3}, 3, 0},
        {"gru recurrent bias", CUDNN_GRU, CUDNN_RNN_SINGLE_REC_BIAS, false, false, 2, 3, 0, 1, SEQ, {3}, 3, 0},
    };
    for (const Config& c : all) { run<double>(h, c); run<float>(h, c); }
    dropout(h);
    descriptors(h);
    std::cout << "cuDNN 8 interface: " << checks - failures << "/" << checks << " checks passed\n";
    return failures;
}

}  // namespace v8

int main() {
    std::cout << "=== Test: cuDNN RNN Forward/Backward (P3.9) ===\n";
    int pass=0, total=0;

    cudnnHandle_t handle;
    if (cudnnCreate(&handle) != CUDNN_STATUS_SUCCESS) {
        std::cerr << "FAIL: cudnnCreate\n"; return 1;
    }

    // ── Test 1: Reserve/workspace size API ──────────────────────────────
    ++total;
    {
        int T=3, B=2, I=4, H=3;
        std::vector<cudnnTensorDescriptor_t> xD(T), yD(T);
        for (int t=0;t<T;++t) {
            cudnnCreateTensorDescriptor(&xD[t]);
            cudnnSetTensor4dDescriptor(xD[t],CUDNN_TENSOR_NCHW,CUDNN_DATA_FLOAT,B,I,1,1);
            cudnnCreateTensorDescriptor(&yD[t]);
            cudnnSetTensor4dDescriptor(yD[t],CUDNN_TENSOR_NCHW,CUDNN_DATA_FLOAT,B,H,1,1);
        }
        cudnnRNNDescriptor_t rd; cudnnCreateRNNDescriptor(&rd);
        cudnnSetRNNDescriptor(rd,H,1,nullptr,CUDNN_LINEAR_INPUT,CUDNN_UNIDIRECTIONAL,CUDNN_RNN_TANH,CUDNN_DATA_FLOAT);
        size_t ws=99, rs=99;
        auto r1=cudnnGetRNNWorkspaceSize(handle,rd,T,xD.data(),&ws);
        auto r2=cudnnGetRNNTrainingReserveSize(handle,rd,T,xD.data(),&rs);
        // neither is empty: rs holds what the backward pass needs
        bool ok=(r1==CUDNN_STATUS_SUCCESS && r2==CUDNN_STATUS_SUCCESS && ws>0 && rs>0);
        if (ok) { std::cout<<"PASS [Reserve/Workspace sizes]\n"; ++pass; }
        else std::cerr<<"FAIL [Workspace/Reserve] r1="<<r1<<" r2="<<r2<<" ws="<<ws<<" rs="<<rs<<"\n";
        for(int t=0;t<T;++t){cudnnDestroyTensorDescriptor(xD[t]);cudnnDestroyTensorDescriptor(yD[t]);}
        cudnnDestroyRNNDescriptor(rd);
    }

    // ── Test 2: Vanilla RNN forward inference vs reference ───────────────
    ++total;
    {
        int T=3, B=2, I=4, H=3;
        int wIH=H*I, wHH=H*H, wb=2*H, wTot=wIH+wHH+wb;
        std::vector<float> x(T*B*I), hx(B*H,0.f), w(wTot), y(T*B*H), refY(T*B*H);
        for (size_t i=0;i<x.size();++i) x[i]=(float)((int)i%5-2)*0.1f;
        for (int i=0;i<wTot;++i) w[i]=(float)(i%3-1)*0.1f;

        std::vector<cudnnTensorDescriptor_t> xD(T), yD(T);
        for (int t=0;t<T;++t) {
            cudnnCreateTensorDescriptor(&xD[t]);
            cudnnSetTensor4dDescriptor(xD[t],CUDNN_TENSOR_NCHW,CUDNN_DATA_FLOAT,B,I,1,1);
            cudnnCreateTensorDescriptor(&yD[t]);
            cudnnSetTensor4dDescriptor(yD[t],CUDNN_TENSOR_NCHW,CUDNN_DATA_FLOAT,B,H,1,1);
        }
        cudnnTensorDescriptor_t hxD; cudnnCreateTensorDescriptor(&hxD);
        cudnnSetTensor4dDescriptor(hxD,CUDNN_TENSOR_NCHW,CUDNN_DATA_FLOAT,B,H,1,1);
        cudnnRNNDescriptor_t rd; cudnnCreateRNNDescriptor(&rd);
        cudnnSetRNNDescriptor(rd,H,1,nullptr,CUDNN_LINEAR_INPUT,CUDNN_UNIDIRECTIONAL,CUDNN_RNN_TANH,CUDNN_DATA_FLOAT);

        auto r=cudnnRNNForwardInference(handle,rd,T,xD.data(),x.data(),
            hxD,hx.data(),nullptr,nullptr,nullptr,w.data(),yD.data(),y.data(),
            nullptr,nullptr,nullptr,nullptr,nullptr,0);
        ref_rnn(T,B,I,H,x.data(),hx.data(),w.data(),refY.data());

        bool ok=(r==CUDNN_STATUS_SUCCESS);
        for (size_t i=0;i<y.size()&&ok;++i)
            if (!approx_eq(y[i],refY[i])) {
                std::cerr<<"FAIL [RNN Fwd] y["<<i<<"]="<<y[i]<<" ref="<<refY[i]<<"\n"; ok=false;
            }
        if (ok) { std::cout<<"PASS [RNN forward inference]\n"; ++pass; }

        for(int t=0;t<T;++t){cudnnDestroyTensorDescriptor(xD[t]);cudnnDestroyTensorDescriptor(yD[t]);}
        cudnnDestroyTensorDescriptor(hxD); cudnnDestroyRNNDescriptor(rd);
    }

    // ── Test 3: LSTM forward vs reference (core P0-1 fix) ───────────────
    ++total;
    {
        int T=4, B=2, I=3, H=4;
        RNNTest rt(handle,T,B,I,H,1,CUDNN_LSTM);

        // Compute reference
        std::vector<float> refY(T*B*H,0.f), refCY(B*H,0.f);
        ref_lstm(T,B,I,H,rt.x.data(),rt.hx.data(),rt.cx.data(),rt.w.data(),refY.data(),refCY.data());

        // Run our implementation
        auto r=cudnnRNNForwardInference(handle,rt.rnnDesc,T,rt.xDesc.data(),rt.x.data(),
            rt.hxDesc,rt.hx.data(),rt.hxDesc,rt.cx.data(),
            nullptr,rt.w.data(),rt.yDesc.data(),rt.y.data(),
            nullptr,nullptr,nullptr,nullptr,nullptr,0);

        bool ok=(r==CUDNN_STATUS_SUCCESS);
        for (size_t i=0;i<rt.y.size()&&ok;++i)
            if (!approx_eq(rt.y[i],refY[i],1e-4f)) {
                std::cerr<<"FAIL [LSTM Fwd] y["<<i<<"]="<<rt.y[i]<<" ref="<<refY[i]<<"\n"; ok=false;
            }
        if (ok) { std::cout<<"PASS [LSTM forward (P0-1)]\n"; ++pass; }
    }

    // ── Test 4: GRU forward vs reference (core P0-1 fix) ────────────────
    ++total;
    {
        int T=4, B=2, I=3, H=4;
        RNNTest rt(handle,T,B,I,H,1,CUDNN_GRU);

        std::vector<float> refY(T*B*H,0.f);
        ref_gru(T,B,I,H,rt.x.data(),rt.hx.data(),rt.w.data(),refY.data());

        auto r=cudnnRNNForwardInference(handle,rt.rnnDesc,T,rt.xDesc.data(),rt.x.data(),
            rt.hxDesc,rt.hx.data(),nullptr,nullptr,
            nullptr,rt.w.data(),rt.yDesc.data(),rt.y.data(),
            nullptr,nullptr,nullptr,nullptr,nullptr,0);

        bool ok=(r==CUDNN_STATUS_SUCCESS);
        for (size_t i=0;i<rt.y.size()&&ok;++i)
            if (!approx_eq(rt.y[i],refY[i],1e-4f)) {
                std::cerr<<"FAIL [GRU Fwd] y["<<i<<"]="<<rt.y[i]<<" ref="<<refY[i]<<"\n"; ok=false;
            }
        if (ok) { std::cout<<"PASS [GRU forward (P0-1)]\n"; ++pass; }
    }

    // ── Test 5: ForwardTraining == ForwardInference (with reserve) ───────
    ++total;
    {
        int T=3, B=2, I=4, H=3;
        RNNTest rt(handle,T,B,I,H,1,CUDNN_RNN_TANH);
        std::vector<float> yTrain(T*B*H,0.f), rsv(rt.rsvBytes/sizeof(float)+1,0.f);

        // Inference
        cudnnRNNForwardInference(handle,rt.rnnDesc,T,rt.xDesc.data(),rt.x.data(),
            rt.hxDesc,rt.hx.data(),nullptr,nullptr,nullptr,rt.w.data(),
            rt.yDesc.data(),rt.y.data(),nullptr,nullptr,nullptr,nullptr,nullptr,0);
        // Training
        auto r=cudnnRNNForwardTraining(handle,rt.rnnDesc,T,rt.xDesc.data(),rt.x.data(),
            rt.hxDesc,rt.hx.data(),nullptr,nullptr,nullptr,rt.w.data(),
            rt.yDesc.data(),yTrain.data(),nullptr,nullptr,nullptr,nullptr,nullptr,0,
            rsv.data(),rt.rsvBytes);

        bool ok=(r==CUDNN_STATUS_SUCCESS);
        for (size_t i=0;i<rt.y.size()&&ok;++i)
            if (!approx_eq(yTrain[i],rt.y[i])) {
                std::cerr<<"FAIL [Training==Inference] i="<<i<<" train="<<yTrain[i]<<" infer="<<rt.y[i]<<"\n"; ok=false;
            }
        if (ok) { std::cout<<"PASS [ForwardTraining == ForwardInference]\n"; ++pass; }
    }

    // ── Test 6: Full LSTM backward cycle (gradient non-zero + no crash) ──
    ++total;
    {
        int T=3, B=2, I=3, H=4;
        RNNTest rt(handle,T,B,I,H,1,CUDNN_LSTM);
        std::vector<float> rsv(rt.rsvBytes/sizeof(float)+1,0.f);
        std::vector<float> dy(T*B*H,1.f);  // dL/dy = 1 everywhere
        std::vector<float> dx(T*B*I,0.f), dhx(B*H,0.f), dcx(B*H,0.f);
        std::vector<float> dw(rt.wCount,0.f);

        // Forward training (fills reserve)
        auto r1=cudnnRNNForwardTraining(handle,rt.rnnDesc,T,rt.xDesc.data(),rt.x.data(),
            rt.hxDesc,rt.hx.data(),rt.hxDesc,rt.cx.data(),nullptr,rt.w.data(),
            rt.yDesc.data(),rt.y.data(),nullptr,nullptr,nullptr,nullptr,nullptr,0,
            rsv.data(),rt.rsvBytes);

        // Backward data (fills reserve Part C with dpre)
        auto r2=cudnnRNNBackwardData(handle,rt.rnnDesc,T,
            rt.yDesc.data(),rt.y.data(),rt.yDesc.data(),dy.data(),
            nullptr,nullptr,nullptr,nullptr,nullptr,rt.w.data(),
            rt.hxDesc,rt.hx.data(),rt.hxDesc,rt.cx.data(),
            rt.xDesc.data(),dx.data(),rt.hxDesc,dhx.data(),rt.hxDesc,dcx.data(),
            nullptr,0,rsv.data(),rt.rsvBytes);

        // Backward weights (reads reserve Part A + Part C)
        auto r3=cudnnRNNBackwardWeights(handle,rt.rnnDesc,T,
            rt.xDesc.data(),rt.x.data(),rt.hxDesc,rt.hx.data(),
            rt.yDesc.data(),rt.y.data(),nullptr,0,nullptr,dw.data(),
            rsv.data(),rt.rsvBytes);

        bool ok=(r1==CUDNN_STATUS_SUCCESS && r2==CUDNN_STATUS_SUCCESS && r3==CUDNN_STATUS_SUCCESS);
        if (ok) {
            // dx should be non-zero (gradient w.r.t. input)
            float dxNorm=0.f; for (float v:dx) dxNorm+=v*v;
            if (dxNorm<1e-12f) { std::cerr<<"FAIL [LSTM Backward] dx all zero\n"; ok=false; }
        }
        if (ok) {
            float dwNorm=0.f; for (float v:dw) dwNorm+=v*v;
            if (dwNorm<1e-12f) { std::cerr<<"FAIL [LSTM Backward] dw all zero\n"; ok=false; }
        }
        if (!ok && r1!=CUDNN_STATUS_SUCCESS) std::cerr<<"FAIL [LSTM Backward] forward r="<<r1<<"\n";
        if (!ok && r2!=CUDNN_STATUS_SUCCESS) std::cerr<<"FAIL [LSTM Backward] bwdData r="<<r2<<"\n";
        if (!ok && r3!=CUDNN_STATUS_SUCCESS) std::cerr<<"FAIL [LSTM Backward] bwdWeights r="<<r3<<"\n";
        if (ok) { std::cout<<"PASS [LSTM backward (dx+dw non-zero)]\n"; ++pass; }
    }

    // ── Test 7: GRU backward cycle ───────────────────────────────────────
    ++total;
    {
        int T=3, B=2, I=3, H=4;
        RNNTest rt(handle,T,B,I,H,1,CUDNN_GRU);
        std::vector<float> rsv(rt.rsvBytes/sizeof(float)+1,0.f);
        std::vector<float> dy(T*B*H,1.f);
        std::vector<float> dx(T*B*I,0.f), dhx(B*H,0.f);
        std::vector<float> dw(rt.wCount,0.f);

        auto r1=cudnnRNNForwardTraining(handle,rt.rnnDesc,T,rt.xDesc.data(),rt.x.data(),
            rt.hxDesc,rt.hx.data(),nullptr,nullptr,nullptr,rt.w.data(),
            rt.yDesc.data(),rt.y.data(),nullptr,nullptr,nullptr,nullptr,nullptr,0,
            rsv.data(),rt.rsvBytes);
        auto r2=cudnnRNNBackwardData(handle,rt.rnnDesc,T,
            rt.yDesc.data(),rt.y.data(),rt.yDesc.data(),dy.data(),
            nullptr,nullptr,nullptr,nullptr,nullptr,rt.w.data(),
            rt.hxDesc,rt.hx.data(),nullptr,nullptr,
            rt.xDesc.data(),dx.data(),rt.hxDesc,dhx.data(),nullptr,nullptr,
            nullptr,0,rsv.data(),rt.rsvBytes);
        auto r3=cudnnRNNBackwardWeights(handle,rt.rnnDesc,T,
            rt.xDesc.data(),rt.x.data(),rt.hxDesc,rt.hx.data(),
            rt.yDesc.data(),rt.y.data(),nullptr,0,nullptr,dw.data(),
            rsv.data(),rt.rsvBytes);

        bool ok=(r1==CUDNN_STATUS_SUCCESS && r2==CUDNN_STATUS_SUCCESS && r3==CUDNN_STATUS_SUCCESS);
        if (ok) {
            float dxN=0.f; for(float v:dx) dxN+=v*v;
            float dwN=0.f; for(float v:dw) dwN+=v*v;
            if (dxN<1e-12f) { std::cerr<<"FAIL [GRU Backward] dx zero\n"; ok=false; }
            if (dwN<1e-12f) { std::cerr<<"FAIL [GRU Backward] dw zero\n"; ok=false; }
        }
        if (ok) { std::cout<<"PASS [GRU backward (dx+dw non-zero)]\n"; ++pass; }
    }

    // ── Test 8: Null pointer rejection ───────────────────────────────────
    ++total;
    {
        auto r=cudnnRNNForwardInference(handle,nullptr,0,nullptr,nullptr,
            nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,
            nullptr,nullptr,nullptr,nullptr,nullptr,0);
        if (r==CUDNN_STATUS_BAD_PARAM) { std::cout<<"PASS [Null pointer rejected]\n"; ++pass; }
        else std::cerr<<"FAIL [Null pointer] status="<<r<<"\n";
    }

    ++total;
    if (v8::main(handle) == 0) ++pass;

    cudnnDestroy(handle);
    std::cout<<"\n"<<pass<<"/"<<total<<" tests passed.\n";
    return (pass==total)?0:1;
}
