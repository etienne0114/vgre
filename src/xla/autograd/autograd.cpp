// VGRE-Autograd — see include/vgre/xla/autograd.h.

#include "vgre/xla/autograd.h"
#include "vgre/xla/intree_gemm.h"
#include "vgre/xla/ternary_gemm.h"
#include "vgre/xla/thread_pool.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <stdexcept>
#include <unordered_set>

namespace vgre {
namespace xla {
namespace autograd {

namespace {
constexpr float kPi = 3.14159265358979323846f;

// Allocate a result node with zeroed data + grad and record its parents.
Var newNode(std::vector<int64_t> shape, std::vector<Var> parents, bool requires_grad) {
    auto n = std::make_shared<Node>();
    n->shape = std::move(shape);
    n->data.assign((size_t)n->size(), 0.0f);
    n->grad.assign(n->data.size(), 0.0f);
    n->parents = std::move(parents);
    n->requires_grad = requires_grad;
    return n;
}

bool anyReq(std::initializer_list<const Var*> vs) {
    for (auto* v : vs) if ((*v)->requires_grad) return true;
    return false;
}
}  // namespace

Var make(std::vector<int64_t> shape, bool requires_grad) {
    auto n = std::make_shared<Node>();
    n->shape = std::move(shape);
    n->data.assign((size_t)n->size(), 0.0f);
    n->grad.assign(n->data.size(), 0.0f);
    n->requires_grad = requires_grad;
    return n;
}

Var make(std::vector<int64_t> shape, std::vector<float> data, bool requires_grad) {
    auto n = make(std::move(shape), requires_grad);
    if ((int64_t)data.size() != n->size())
        throw std::runtime_error("autograd::make: data size mismatch");
    n->data = std::move(data);
    return n;
}

// ── matmul: C[M,N] = A[M,K] · B[K,N] ─────────────────────────────────────────
Var matmul(const Var& a, const Var& b) {
    if (a->shape.size() != 2 || b->shape.size() != 2)
        throw std::runtime_error("matmul: operands must be rank-2");
    const int64_t M = a->shape[0], K = a->shape[1], N = b->shape[1];
    if (b->shape[0] != K) throw std::runtime_error("matmul: inner dim mismatch");

    Var out = newNode({M, N}, {a, b}, anyReq({&a, &b}));
    // Use the multi-threaded GEMM: model weight matmuls are large, and for small
    // matrices the pool runs the single row block inline (no thread overhead).
    intree::gemm_f32_threaded(false, false, M, N, K,
                              a->data.data(), b->data.data(), out->data.data());

    Node* op = out.get();
    Var A = a, B = b;
    out->backward_fn = [op, A, B, M, N, K]() {
        // dA[M,K] += dC[M,N] · Bᵀ  → gemm(tA=F, tB=T, M, K, N, dC, B)
        if (A->requires_grad) {
            std::vector<float> dA((size_t)M * K, 0.0f);
            intree::gemm_f32_threaded(false, true, M, K, N,
                                      op->grad.data(), B->data.data(), dA.data());
            for (size_t i = 0; i < dA.size(); ++i) A->grad[i] += dA[i];
        }
        // dB[K,N] += Aᵀ · dC[M,N]  → gemm(tA=T, tB=F, K, N, M, A, dC)
        if (B->requires_grad) {
            std::vector<float> dB((size_t)K * N, 0.0f);
            intree::gemm_f32_threaded(true, false, K, N, M,
                                      A->data.data(), op->grad.data(), dB.data());
            for (size_t i = 0; i < dB.size(); ++i) B->grad[i] += dB[i];
        }
    };
    return out;
}

// ── linear_tied: out[M,V] = x[M,D] · Wᵀ, W stored [V,D] (weight tying) ───────
Var linear_tied(const Var& x, const Var& w) {
    if (x->shape.size() != 2 || w->shape.size() != 2)
        throw std::runtime_error("linear_tied: operands must be rank-2");
    const int64_t M = x->shape[0], D = x->shape[1], V = w->shape[0];
    if (w->shape[1] != D) throw std::runtime_error("linear_tied: dim mismatch");

    Var out = newNode({M, V}, {x, w}, anyReq({&x, &w}));
    // out[m,v] = Σ_d x[m,d]·W[v,d]  → gemm(tA=F, tB=T, M, V, D, x, W)
    intree::gemm_f32_threaded(false, true, M, V, D, x->data.data(), w->data.data(), out->data.data());

    Node* op = out.get();
    Var X = x, W = w;
    out->backward_fn = [op, X, W, M, V, D]() {
        // dX[M,D] += dOut[M,V] · W[V,D]   → gemm(F, F, M, D, V, dOut, W)
        if (X->requires_grad) {
            std::vector<float> dX((size_t)M * D, 0.0f);
            intree::gemm_f32_threaded(false, false, M, D, V, op->grad.data(), W->data.data(), dX.data());
            for (size_t i = 0; i < dX.size(); ++i) X->grad[i] += dX[i];
        }
        // dW[V,D] += dOutᵀ[V,M] · X[M,D]  → gemm(T, F, V, D, M, dOut, X)
        if (W->requires_grad) {
            std::vector<float> dW((size_t)V * D, 0.0f);
            intree::gemm_f32_threaded(true, false, V, D, M, op->grad.data(), X->data.data(), dW.data());
            for (size_t i = 0; i < dW.size(); ++i) W->grad[i] += dW[i];
        }
    };
    return out;
}

// ── bmm: batched matmul a[B,M,K] · b[B,K,N] -> [B,M,N] ───────────────────────
Var bmm(const Var& a, const Var& b) {
    if (a->shape.size() != 3 || b->shape.size() != 3)
        throw std::runtime_error("bmm: operands must be rank-3 [B,M,K]·[B,K,N]");
    const int64_t B = a->shape[0], M = a->shape[1], K = a->shape[2];
    const int64_t N = b->shape[2];
    if (b->shape[0] != B || b->shape[1] != K)
        throw std::runtime_error("bmm: batch/inner dim mismatch");

    Var out = newNode({B, M, N}, {a, b}, anyReq({&a, &b}));
    for (int64_t bi = 0; bi < B; ++bi)
        intree::gemm_f32_threaded(false, false, M, N, K,
                                  a->data.data() + bi * M * K,
                                  b->data.data() + bi * K * N,
                                  out->data.data() + bi * M * N);

    Node* op = out.get();
    Var A = a, Bv = b;
    out->backward_fn = [op, A, Bv, B, M, N, K]() {
        for (int64_t bi = 0; bi < B; ++bi) {
            const float* dC = op->grad.data() + bi * M * N;
            if (A->requires_grad) {
                // dA[M,K] += dC[M,N] · Bᵀ  → gemm(F, T, M, K, N, dC, B)
                std::vector<float> dA((size_t)M * K, 0.0f);
                intree::gemm_f32_threaded(false, true, M, K, N, dC,
                                          Bv->data.data() + bi * K * N, dA.data());
                float* g = A->grad.data() + bi * M * K;
                for (size_t i = 0; i < dA.size(); ++i) g[i] += dA[i];
            }
            if (Bv->requires_grad) {
                // dB[K,N] += Aᵀ · dC[M,N]  → gemm(T, F, K, N, M, A, dC)
                std::vector<float> dB((size_t)K * N, 0.0f);
                intree::gemm_f32_threaded(true, false, K, N, M,
                                          A->data.data() + bi * M * K, dC, dB.data());
                float* g = Bv->grad.data() + bi * K * N;
                for (size_t i = 0; i < dB.size(); ++i) g[i] += dB[i];
            }
        }
    };
    return out;
}

// ── add: same-shape, or 1-D bias [N] broadcast over rows of a[M,N] ───────────
Var add(const Var& a, const Var& b) {
    Var out = newNode(a->shape, {a, b}, anyReq({&a, &b}));
    const int64_t n = a->size();
    if (a->shape == b->shape) {
        for (int64_t i = 0; i < n; ++i) out->data[i] = a->data[i] + b->data[i];
        Node* op = out.get(); Var A = a, B = b;
        out->backward_fn = [op, A, B, n]() {
            if (A->requires_grad) for (int64_t i = 0; i < n; ++i) A->grad[i] += op->grad[i];
            if (B->requires_grad) for (int64_t i = 0; i < n; ++i) B->grad[i] += op->grad[i];
        };
    } else if (a->shape.size() == 2 && b->shape.size() == 1 &&
               b->shape[0] == a->shape[1]) {
        const int64_t M = a->shape[0], N = a->shape[1];
        for (int64_t i = 0; i < M; ++i)
            for (int64_t j = 0; j < N; ++j) out->data[i * N + j] = a->data[i * N + j] + b->data[j];
        Node* op = out.get(); Var A = a, B = b;
        out->backward_fn = [op, A, B, M, N]() {
            if (A->requires_grad)
                for (int64_t i = 0; i < M * N; ++i) A->grad[i] += op->grad[i];
            if (B->requires_grad)
                for (int64_t i = 0; i < M; ++i)
                    for (int64_t j = 0; j < N; ++j) B->grad[j] += op->grad[i * N + j];
        };
    } else {
        throw std::runtime_error("add: incompatible shapes");
    }
    return out;
}

Var mul(const Var& a, const Var& b) {
    if (a->shape != b->shape) throw std::runtime_error("mul: shape mismatch");
    Var out = newNode(a->shape, {a, b}, anyReq({&a, &b}));
    const int64_t n = a->size();
    for (int64_t i = 0; i < n; ++i) out->data[i] = a->data[i] * b->data[i];
    Node* op = out.get(); Var A = a, B = b;
    out->backward_fn = [op, A, B, n]() {
        if (A->requires_grad) for (int64_t i = 0; i < n; ++i) A->grad[i] += op->grad[i] * B->data[i];
        if (B->requires_grad) for (int64_t i = 0; i < n; ++i) B->grad[i] += op->grad[i] * A->data[i];
    };
    return out;
}

Var scale(const Var& a, float s) {
    Var out = newNode(a->shape, {a}, a->requires_grad);
    const int64_t n = a->size();
    for (int64_t i = 0; i < n; ++i) out->data[i] = a->data[i] * s;
    Node* op = out.get(); Var A = a;
    out->backward_fn = [op, A, s, n]() {
        if (A->requires_grad) for (int64_t i = 0; i < n; ++i) A->grad[i] += op->grad[i] * s;
    };
    return out;
}

Var relu(const Var& x) {
    Var out = newNode(x->shape, {x}, x->requires_grad);
    const int64_t n = x->size();
    for (int64_t i = 0; i < n; ++i) out->data[i] = x->data[i] > 0.0f ? x->data[i] : 0.0f;
    Node* op = out.get(); Var X = x;
    out->backward_fn = [op, X, n]() {
        if (X->requires_grad)
            for (int64_t i = 0; i < n; ++i) X->grad[i] += (X->data[i] > 0.0f) ? op->grad[i] : 0.0f;
    };
    return out;
}

Var exp_(const Var& x) {
    Var out = newNode(x->shape, {x}, x->requires_grad);
    const int64_t n = x->size();
    for (int64_t i = 0; i < n; ++i) out->data[i] = std::exp(x->data[i]);
    Node* op = out.get(); Var X = x;
    out->backward_fn = [op, X, n]() {                 // d/dx e^x = e^x = out
        if (X->requires_grad)
            for (int64_t i = 0; i < n; ++i) X->grad[i] += op->grad[i] * op->data[i];
    };
    return out;
}

Var softplus(const Var& x) {
    Var out = newNode(x->shape, {x}, x->requires_grad);
    const int64_t n = x->size();
    // Numerically-stable log(1+e^x) = max(x,0) + log1p(e^-|x|).
    for (int64_t i = 0; i < n; ++i) {
        const float v = x->data[i];
        out->data[i] = std::max(v, 0.0f) + std::log1p(std::exp(-std::fabs(v)));
    }
    Node* op = out.get(); Var X = x;
    out->backward_fn = [op, X, n]() {                 // d/dx softplus = sigmoid(x)
        if (X->requires_grad)
            for (int64_t i = 0; i < n; ++i)
                X->grad[i] += op->grad[i] * (1.0f / (1.0f + std::exp(-X->data[i])));
    };
    return out;
}

// Exact GELU: 0.5·x·(1 + erf(x/√2)).
//   d/dx = 0.5·(1 + erf(x/√2)) + x·(1/√(2π))·exp(-x²/2)
Var gelu(const Var& x) {
    Var out = newNode(x->shape, {x}, x->requires_grad);
    const int64_t n = x->size();
    const float kInvSqrt2  = 0.70710678118654752440f;   // 1/√2
    const float kInvSqrt2Pi = 0.39894228040143267794f;  // 1/√(2π)
    for (int64_t i = 0; i < n; ++i) {
        const float v = x->data[i];
        out->data[i] = 0.5f * v * (1.0f + std::erf(v * kInvSqrt2));
    }
    Node* op = out.get(); Var X = x;
    out->backward_fn = [op, X, n, kInvSqrt2, kInvSqrt2Pi]() {
        if (!X->requires_grad) return;
        for (int64_t i = 0; i < n; ++i) {
            const float v = X->data[i];
            const float cdf = 0.5f * (1.0f + std::erf(v * kInvSqrt2));
            const float pdf = kInvSqrt2Pi * std::exp(-0.5f * v * v);
            X->grad[i] += op->grad[i] * (cdf + v * pdf);
        }
    };
    return out;
}

Var silu(const Var& x) {
    Var out = newNode(x->shape, {x}, x->requires_grad);
    const int64_t n = x->size();
    for (int64_t i = 0; i < n; ++i) {
        const float s = 1.0f / (1.0f + std::exp(-x->data[i]));
        out->data[i] = x->data[i] * s;
    }
    Node* op = out.get(); Var X = x;
    out->backward_fn = [op, X, n]() {
        if (!X->requires_grad) return;
        for (int64_t i = 0; i < n; ++i) {
            const float s = 1.0f / (1.0f + std::exp(-X->data[i]));
            // d/dx [x·σ] = σ + x·σ(1-σ)
            X->grad[i] += op->grad[i] * (s + X->data[i] * s * (1.0f - s));
        }
    };
    return out;
}

Var sigmoid(const Var& x) {
    Var out = newNode(x->shape, {x}, x->requires_grad);
    const int64_t n = x->size();
    for (int64_t i = 0; i < n; ++i) out->data[i] = 1.0f / (1.0f + std::exp(-x->data[i]));
    Node* op = out.get(); Var X = x;
    out->backward_fn = [op, X, n]() {
        if (!X->requires_grad) return;
        for (int64_t i = 0; i < n; ++i) { const float s = op->data[i]; X->grad[i] += op->grad[i] * s * (1.0f - s); }
    };
    return out;
}

Var tanh_(const Var& x) {
    Var out = newNode(x->shape, {x}, x->requires_grad);
    const int64_t n = x->size();
    for (int64_t i = 0; i < n; ++i) out->data[i] = std::tanh(x->data[i]);
    Node* op = out.get(); Var X = x;
    out->backward_fn = [op, X, n]() {
        if (!X->requires_grad) return;
        for (int64_t i = 0; i < n; ++i) { const float t = op->data[i]; X->grad[i] += op->grad[i] * (1.0f - t * t); }
    };
    return out;
}

// ── RMSNorm over last dim of x[M,D]; y = x / rms(x) * weight ──────────────────
Var rms_norm(const Var& x, const Var& weight, float eps) {
    if (x->shape.size() != 2 && x->shape.size() != 3)
        throw std::runtime_error("rms_norm: x must be rank-2 [M,D] or rank-3 [B,T,D]");
    const int64_t D = x->shape.back();          // normalize over the last dim
    const int64_t M = x->size() / D;            // leading dims fold into rows
    if (weight->shape.size() != 1 || weight->shape[0] != D)
        throw std::runtime_error("rms_norm: weight must be [D]");
    Var out = newNode(x->shape, {x, weight}, anyReq({&x, &weight}));
    std::vector<float> inv(M);  // 1/rms per row
    for (int64_t i = 0; i < M; ++i) {
        float ss = 0.0f;
        for (int64_t j = 0; j < D; ++j) { float v = x->data[i * D + j]; ss += v * v; }
        inv[i] = 1.0f / std::sqrt(ss / (float)D + eps);
        for (int64_t j = 0; j < D; ++j)
            out->data[i * D + j] = x->data[i * D + j] * inv[i] * weight->data[j];
    }
    Node* op = out.get(); Var X = x, W = weight;
    out->backward_fn = [op, X, W, M, D, inv]() {
        for (int64_t i = 0; i < M; ++i) {
            const float r = inv[i];
            // For weight: dW[j] += dy[i,j] * x[i,j] * r
            if (W->requires_grad)
                for (int64_t j = 0; j < D; ++j)
                    W->grad[j] += op->grad[i * D + j] * X->data[i * D + j] * r;
            if (X->requires_grad) {
                // g_j = dy[i,j]*w[j]; dx[i,j] = r*g_j - (r³/D)*x[i,j]*Σ_k g_k*x[i,k]
                float dot = 0.0f;
                for (int64_t j = 0; j < D; ++j)
                    dot += op->grad[i * D + j] * W->data[j] * X->data[i * D + j];
                const float r3 = r * r * r / (float)D;
                for (int64_t j = 0; j < D; ++j) {
                    const float g = op->grad[i * D + j] * W->data[j];
                    X->grad[i * D + j] += r * g - r3 * X->data[i * D + j] * dot;
                }
            }
        }
    };
    return out;
}

// ── LayerNorm over last dim of x[M,D]; y = (x-µ)/√(σ²+eps) * w + b ────────────
Var layer_norm(const Var& x, const Var& weight, const Var& bias, float eps) {
    if (x->shape.size() != 2 && x->shape.size() != 3)
        throw std::runtime_error("layer_norm: x must be rank-2 [M,D] or rank-3 [B,T,D]");
    const int64_t D = x->shape.back();
    const int64_t M = x->size() / D;
    if (weight->shape.size() != 1 || weight->shape[0] != D ||
        bias->shape.size() != 1 || bias->shape[0] != D)
        throw std::runtime_error("layer_norm: weight/bias must be [D]");
    Var out = newNode(x->shape, {x, weight, bias}, anyReq({&x, &weight, &bias}));
    std::vector<float> mu(M), inv(M);                  // mean, 1/√(var+eps) per row
    std::vector<float> xhat((size_t)M * D);            // normalized, cached
    for (int64_t i = 0; i < M; ++i) {
        float m = 0.0f;
        for (int64_t j = 0; j < D; ++j) m += x->data[i * D + j];
        m /= (float)D;
        float v = 0.0f;
        for (int64_t j = 0; j < D; ++j) { float d = x->data[i * D + j] - m; v += d * d; }
        v /= (float)D;
        mu[i] = m; inv[i] = 1.0f / std::sqrt(v + eps);
        for (int64_t j = 0; j < D; ++j) {
            const float xh = (x->data[i * D + j] - m) * inv[i];
            xhat[i * D + j] = xh;
            out->data[i * D + j] = xh * weight->data[j] + bias->data[j];
        }
    }
    Node* op = out.get(); Var X = x, W = weight, Bs = bias;
    out->backward_fn = [op, X, W, Bs, M, D, inv, xhat]() {
        for (int64_t i = 0; i < M; ++i) {
            if (W->requires_grad)
                for (int64_t j = 0; j < D; ++j) W->grad[j] += op->grad[i * D + j] * xhat[i * D + j];
            if (Bs->requires_grad)
                for (int64_t j = 0; j < D; ++j) Bs->grad[j] += op->grad[i * D + j];
            if (X->requires_grad) {
                // g_j = dy_j * w_j ; dx_j = inv/D * (D*g_j - Σg - xhat_j*Σ(g*xhat))
                float sumG = 0.0f, sumGX = 0.0f;
                for (int64_t j = 0; j < D; ++j) {
                    const float g = op->grad[i * D + j] * W->data[j];
                    sumG += g; sumGX += g * xhat[i * D + j];
                }
                const float s = inv[i] / (float)D;
                for (int64_t j = 0; j < D; ++j) {
                    const float g = op->grad[i * D + j] * W->data[j];
                    X->grad[i * D + j] += s * ((float)D * g - sumG - xhat[i * D + j] * sumGX);
                }
            }
        }
    };
    return out;
}

// ── RoPE on x[T,H*Dh] or [B,T,H*Dh]: rotate dim-pairs (2i, 2i+1) of each head by
// angle pos·inv_freq[i], cos/sin scaled by `mscale`. Pairs past inv_freq.size()
// (partial rotary embeddings) pass through unchanged.
Var rope_freqs(const Var& x, int num_heads, const std::vector<float>& inv_freq, float mscale) {
    if (x->shape.size() != 2 && x->shape.size() != 3)
        throw std::runtime_error("rope: x must be [T,H*Dh] or [B,T,H*Dh]");
    const bool batched = x->shape.size() == 3;
    const int64_t B = batched ? x->shape[0] : 1;
    const int64_t T = x->shape[batched ? 1 : 0];
    const int64_t D = x->shape[batched ? 2 : 1];
    const int64_t Dh = D / num_heads;
    if (Dh * num_heads != D || (Dh & 1)) throw std::runtime_error("rope: bad head_dim");
    const int64_t nrot = (int64_t)inv_freq.size();
    if (nrot > Dh / 2) throw std::runtime_error("rope: more frequencies than dimension pairs");
    // cos/sin per (position, pair), shared by every head and by the backward pass.
    auto CS = std::make_shared<std::vector<float>>((size_t)T * nrot * 2);
    for (int64_t t = 0; t < T; ++t)
        for (int64_t i = 0; i < nrot; ++i) {
            const float theta = (float)t * inv_freq[(size_t)i];
            (*CS)[(size_t)(t * nrot + i) * 2]     = std::cos(theta) * mscale;
            (*CS)[(size_t)(t * nrot + i) * 2 + 1] = std::sin(theta) * mscale;
        }
    Var out = newNode(x->shape, {x}, x->requires_grad);
    out->data = x->data;                                   // pass-through dims
    for (int64_t b = 0; b < B; ++b)
        for (int64_t t = 0; t < T; ++t)
            for (int h = 0; h < num_heads; ++h) {
                const int64_t off = (b * T + t) * D + (int64_t)h * Dh;
                for (int64_t i = 0; i < nrot; ++i) {
                    const float cs = (*CS)[(size_t)(t * nrot + i) * 2], sn = (*CS)[(size_t)(t * nrot + i) * 2 + 1];
                    const float a = x->data[off + 2 * i], bb = x->data[off + 2 * i + 1];
                    out->data[off + 2 * i]     = a * cs - bb * sn;
                    out->data[off + 2 * i + 1] = a * sn + bb * cs;
                }
            }
    Node* op = out.get(); Var X = x;
    out->backward_fn = [op, X, B, T, D, Dh, num_heads, nrot, CS]() {
        if (!X->requires_grad) return;
        for (int64_t b = 0; b < B; ++b)
        for (int64_t t = 0; t < T; ++t)
            for (int h = 0; h < num_heads; ++h) {
                const int64_t off = (b * T + t) * D + (int64_t)h * Dh;
                for (int64_t i = 0; i < nrot; ++i) {
                    const float cs = (*CS)[(size_t)(t * nrot + i) * 2], sn = (*CS)[(size_t)(t * nrot + i) * 2 + 1];
                    const float da = op->grad[off + 2 * i], db = op->grad[off + 2 * i + 1];
                    // Transpose of the (scaled) rotation.
                    X->grad[off + 2 * i]     += da * cs + db * sn;
                    X->grad[off + 2 * i + 1] += -da * sn + db * cs;
                }
                for (int64_t j = 2 * nrot; j < Dh; ++j) X->grad[off + j] += op->grad[off + j];
            }
    };
    return out;
}

Var rope(const Var& x, int num_heads, float base, float pos_scale) {
    const int64_t D = x->shape.empty() ? 0 : x->shape.back();
    const int64_t Dh = num_heads > 0 ? D / num_heads : 0;
    std::vector<float> inv((size_t)std::max<int64_t>(Dh / 2, 0));
    for (int64_t i = 0; i < Dh / 2; ++i)
        inv[(size_t)i] = pos_scale * std::pow(base, -2.0f * (float)i / (float)Dh);
    return rope_freqs(x, num_heads, inv, 1.0f);
}

// First key a causal query row i attends to: all earlier keys, the last `window`
// (sliding window), or those of its `chunk`-aligned block (chunked attention).
static int64_t attnRowLo(int64_t i, bool causal, int window, int chunk) {
    if (!causal) return 0;
    if (chunk > 0) return i / chunk * chunk;
    return window > 0 ? std::max<int64_t>(0, i - window + 1) : 0;
}

// ── Multi-head scaled-dot-product attention (optionally causal) ──────────────
// Accepts rank-2 [T, H*Dh] (single sequence) or rank-3 [B, T, H*Dh] (batched);
// the batch dim folds into an outer loop so the per-(batch,head) math is shared.
Var attention(const Var& q, const Var& k, const Var& v, int num_heads, bool causal, int window,
              float scaleArg, float softcap, int chunk) {
    if ((q->shape.size() != 2 && q->shape.size() != 3) || q->shape != k->shape ||
        v->shape.size() != q->shape.size() || !std::equal(q->shape.begin(), q->shape.end() - 1, v->shape.begin()))
        throw std::runtime_error("attention: Q/K must share shape [T,H*Dh] or [B,T,H*Dh]; V [T,H*Dv] or [B,T,H*Dv]");
    const bool batched = q->shape.size() == 3;
    const int64_t B  = batched ? q->shape[0] : 1;
    const int64_t T  = q->shape[batched ? 1 : 0];
    const int64_t D  = q->shape[batched ? 2 : 1];
    const int64_t Dh = D / num_heads;
    const int64_t DV = v->shape.back();                     // value width (MLA: Dv != Dh)
    const int64_t Dv = DV / num_heads;
    if (Dh * num_heads != D || Dv * num_heads != DV) throw std::runtime_error("attention: bad head_dim");
    const float scale = scaleArg > 0.0f ? scaleArg : 1.0f / std::sqrt((float)Dh);

    Var out = newNode(v->shape, {q, k, v}, anyReq({&q, &k, &v}));
    // Per (batch,head) softmax probs cached for backward (+ the soft-cap tanh).
    auto P = std::make_shared<std::vector<float>>((size_t)B * num_heads * T * T, 0.0f);
    auto Tc = std::make_shared<std::vector<float>>(softcap > 0.0f ? (size_t)B * num_heads * T * T : 0, 0.0f);

    std::vector<float> Qh(T * Dh), Kh(T * Dh), Vh(T * Dv), S(T * T), Oh(T * Dv);
    for (int64_t b = 0; b < B; ++b)
    for (int h = 0; h < num_heads; ++h) {
        const int64_t col = b * T * D + (int64_t)h * Dh;     // base offset into [B,T,D]
        const int64_t vcol = b * T * DV + (int64_t)h * Dv;   // base offset into [B,T,DV]
        for (int64_t t = 0; t < T; ++t) {
            for (int64_t d = 0; d < Dh; ++d) {
                Qh[t * Dh + d] = q->data[col + t * D + d];
                Kh[t * Dh + d] = k->data[col + t * D + d];
            }
            for (int64_t d = 0; d < Dv; ++d) Vh[t * Dv + d] = v->data[vcol + t * DV + d];
        }
        intree::gemm_f32_rows(false, true, T, T, Dh, Qh.data(), Kh.data(), S.data(), 0, T);
        float* Ph = P->data() + ((size_t)b * num_heads + h) * T * T;
        for (int64_t i = 0; i < T; ++i) {
            const int64_t lim = causal ? i : (T - 1);
            const int64_t lo = attnRowLo(i, causal, window, chunk);
            float mx = -1e30f;
            float* Th = softcap > 0.0f ? Tc->data() + ((size_t)b * num_heads + h) * T * T : nullptr;
            for (int64_t j = lo; j <= lim; ++j) {
                S[i * T + j] *= scale;
                if (Th) {
                    const float t = std::tanh(S[i * T + j] / softcap);
                    Th[i * T + j] = t;
                    S[i * T + j] = softcap * t;
                }
                mx = std::max(mx, S[i * T + j]);
            }
            float sum = 0.0f;
            for (int64_t j = lo; j <= lim; ++j) { float e = std::exp(S[i * T + j] - mx); Ph[i * T + j] = e; sum += e; }
            const float invs = 1.0f / sum;
            for (int64_t j = lo; j <= lim; ++j) Ph[i * T + j] *= invs;
            for (int64_t j = 0; j < lo; ++j) Ph[i * T + j] = 0.0f;
            for (int64_t j = lim + 1; j < T; ++j) Ph[i * T + j] = 0.0f;
        }
        intree::gemm_f32_rows(false, false, T, Dv, T, Ph, Vh.data(), Oh.data(), 0, T);
        for (int64_t t = 0; t < T; ++t)
            for (int64_t d = 0; d < Dv; ++d) out->data[vcol + t * DV + d] = Oh[t * Dv + d];
    }

    Node* op = out.get(); Var Q = q, K = k, V = v;
    out->backward_fn = [op, Q, K, V, P, Tc, B, T, D, Dh, DV, Dv, num_heads, scale, softcap]() {
        std::vector<float> Qh(T * Dh), Kh(T * Dh), Vh(T * Dv), dO(T * Dv);
        std::vector<float> dV(T * Dv), dP(T * T), dS(T * T), dQ(T * Dh), dK(T * Dh);
        for (int64_t b = 0; b < B; ++b)
        for (int h = 0; h < num_heads; ++h) {
            const int64_t col = b * T * D + (int64_t)h * Dh;
            const int64_t vcol = b * T * DV + (int64_t)h * Dv;
            const float* Ph = P->data() + ((size_t)b * num_heads + h) * T * T;
            for (int64_t t = 0; t < T; ++t) {
                for (int64_t d = 0; d < Dh; ++d) {
                    Qh[t * Dh + d] = Q->data[col + t * D + d];
                    Kh[t * Dh + d] = K->data[col + t * D + d];
                }
                for (int64_t d = 0; d < Dv; ++d) {
                    Vh[t * Dv + d] = V->data[vcol + t * DV + d];
                    dO[t * Dv + d] = op->grad[vcol + t * DV + d];
                }
            }
            intree::gemm_f32_rows(true, false, T, Dv, T, Ph, dO.data(), dV.data(), 0, T);
            intree::gemm_f32_rows(false, true, T, T, Dv, dO.data(), Vh.data(), dP.data(), 0, T);
            const float* Th = softcap > 0.0f ? Tc->data() + ((size_t)b * num_heads + h) * T * T : nullptr;
            for (int64_t i = 0; i < T; ++i) {
                float dot = 0.0f;
                for (int64_t j = 0; j < T; ++j) dot += Ph[i * T + j] * dP[i * T + j];
                for (int64_t j = 0; j < T; ++j) {
                    float g = Ph[i * T + j] * (dP[i * T + j] - dot) * scale;
                    if (Th) g *= 1.0f - Th[i * T + j] * Th[i * T + j];   // d(c·tanh(s/c))/ds
                    dS[i * T + j] = g;
                }
            }
            intree::gemm_f32_rows(false, false, T, Dh, T, dS.data(), Kh.data(), dQ.data(), 0, T);
            intree::gemm_f32_rows(true, false, T, Dh, T, dS.data(), Qh.data(), dK.data(), 0, T);
            for (int64_t t = 0; t < T; ++t) {
                for (int64_t d = 0; d < Dh; ++d) {
                    if (Q->requires_grad) Q->grad[col + t * D + d] += dQ[t * Dh + d];
                    if (K->requires_grad) K->grad[col + t * D + d] += dK[t * Dh + d];
                }
                if (V->requires_grad)
                    for (int64_t d = 0; d < Dv; ++d) V->grad[vcol + t * DV + d] += dV[t * Dv + d];
            }
        }
    };
    return out;
}

// ── Flash (online-softmax) attention ─────────────────────────────────────────
// Same math as attention() but stores only O[T,Dh] and the per-row logsumexp
// L[T] per head (O(T) extra) instead of the full T×T probabilities; the backward
// recomputes scores on the fly (FA2-style, using D_i = Σ_d dO[i,d]·O[i,d]).
Var flash_attention(const Var& q, const Var& k, const Var& v, int num_heads, bool causal, int window,
                    float scaleArg, float softcap, int chunk) {
    if (q->shape.size() != 2 || q->shape != k->shape || v->shape.size() != 2 || v->shape[0] != q->shape[0])
        throw std::runtime_error("flash_attention: Q/K must share shape [T, H*Dh]; V is [T, H*Dv]");
    const int64_t T = q->shape[0], Dm = q->shape[1], DV = v->shape[1];
    const int64_t Dh = Dm / num_heads, Dv = DV / num_heads;
    if (Dh * num_heads != Dm || Dv * num_heads != DV) throw std::runtime_error("flash_attention: bad head_dim");
    const float scale = scaleArg > 0.0f ? scaleArg : 1.0f / std::sqrt((float)Dh);

    Var out = newNode({T, DV}, {q, k, v}, anyReq({&q, &k, &v}));
    // Per-head logsumexp L[T], cached for the backward recompute.
    auto Lcache = std::make_shared<std::vector<float>>((size_t)num_heads * T, 0.0f);

    const float* Q = q->data.data();
    const float* K = k->data.data();
    const float* V = v->data.data();
    for (int h = 0; h < num_heads; ++h) {
        const int64_t col = (int64_t)h * Dh, vcol = (int64_t)h * Dv;
        float* L = Lcache->data() + (size_t)h * T;
        for (int64_t i = 0; i < T; ++i) {
            const int64_t lim = causal ? i : (T - 1);
            const int64_t lo = attnRowLo(i, causal, window, chunk);
            const float* qi = Q + i * Dm + col;
            float m = -1e30f, l = 0.0f;
            std::vector<float> acc((size_t)Dv, 0.0f);
            for (int64_t j = lo; j <= lim; ++j) {
                const float* kj = K + j * Dm + col;
                float s = 0.0f;
                for (int64_t d = 0; d < Dh; ++d) s += qi[d] * kj[d];
                s *= scale;
                if (softcap > 0.0f) s = softcap * std::tanh(s / softcap);
                const float m_new = std::max(m, s);
                const float corr = std::exp(m - m_new);
                const float p = std::exp(s - m_new);
                l = l * corr + p;
                const float* vj = V + j * DV + vcol;
                for (int64_t d = 0; d < Dv; ++d) acc[d] = acc[d] * corr + p * vj[d];
                m = m_new;
            }
            const float inv = (l > 0.0f) ? 1.0f / l : 0.0f;
            float* oi = out->data.data() + i * DV + vcol;
            for (int64_t d = 0; d < Dv; ++d) oi[d] = acc[d] * inv;
            L[i] = m + std::log(l > 0.0f ? l : 1.0f);   // logsumexp
        }
    }

    Node* op = out.get(); Var Qv = q, Kv = k, Vv = v;
    out->backward_fn = [op, Qv, Kv, Vv, Lcache, T, Dm, Dh, DV, Dv, num_heads, scale, causal, window, softcap, chunk]() {
        const float* Q = Qv->data.data();
        const float* K = Kv->data.data();
        const float* V = Vv->data.data();
        const float* O = op->data.data();
        const float* dO = op->grad.data();
        for (int h = 0; h < num_heads; ++h) {
            const int64_t col = (int64_t)h * Dh, vcol = (int64_t)h * Dv;
            const float* L = Lcache->data() + (size_t)h * T;
            for (int64_t i = 0; i < T; ++i) {
                const int64_t lim = causal ? i : (T - 1);
                const int64_t lo = attnRowLo(i, causal, window, chunk);
                const float* qi = Q + i * Dm + col;
                const float* dOi = dO + i * DV + vcol;
                const float* Oi = O + i * DV + vcol;
                float Di = 0.0f;                          // FA2: D_i = Σ_d dO·O
                for (int64_t d = 0; d < Dv; ++d) Di += dOi[d] * Oi[d];
                for (int64_t j = lo; j <= lim; ++j) {
                    const float* kj = K + j * Dm + col;
                    const float* vj = V + j * DV + vcol;
                    float s = 0.0f, dp = 0.0f;
                    for (int64_t d = 0; d < Dh; ++d) s += qi[d] * kj[d];
                    for (int64_t d = 0; d < Dv; ++d) dp += dOi[d] * vj[d];
                    float sc = s * scale, capd = 1.0f;
                    if (softcap > 0.0f) { const float t = std::tanh(sc / softcap); sc = softcap * t; capd = 1.0f - t * t; }
                    const float p  = std::exp(sc - L[i]);          // P[i,j]
                    const float ds = p * (dp - Di) * scale * capd; // dS[i,j]
                    if (Qv->requires_grad) { float* dq = Qv->grad.data() + i * Dm + col; for (int64_t d = 0; d < Dh; ++d) dq[d] += ds * kj[d]; }
                    if (Kv->requires_grad) { float* dk = Kv->grad.data() + j * Dm + col; for (int64_t d = 0; d < Dh; ++d) dk[d] += ds * qi[d]; }
                    if (Vv->requires_grad) { float* dv = Vv->grad.data() + j * DV + vcol; for (int64_t d = 0; d < Dv; ++d) dv[d] += p * dOi[d]; }
                }
            }
        }
    };
    return out;
}

// ── Embedding: weight[V,D], ids[M] -> [M,D] ──────────────────────────────────
Var embedding(const Var& weight, const std::vector<int>& ids) {
    if (weight->shape.size() != 2) throw std::runtime_error("embedding: weight must be [V,D]");
    const int64_t V = weight->shape[0], D = weight->shape[1];
    const int64_t M = (int64_t)ids.size();
    Var out = newNode({M, D}, {weight}, weight->requires_grad);
    for (int64_t i = 0; i < M; ++i) {
        const int id = ids[i];
        if (id < 0 || id >= V) throw std::runtime_error("embedding: id out of range");
        std::memcpy(&out->data[i * D], &weight->data[(int64_t)id * D], sizeof(float) * D);
    }
    Node* op = out.get(); Var W = weight;
    std::vector<int> ids_copy = ids;
    out->backward_fn = [op, W, ids_copy, M, D]() {
        if (!W->requires_grad) return;
        for (int64_t i = 0; i < M; ++i) {
            float* dst = &W->grad[(int64_t)ids_copy[i] * D];
            const float* src = &op->grad[i * D];
            for (int64_t j = 0; j < D; ++j) dst[j] += src[j];
        }
    };
    return out;
}

// ── Fused softmax + cross-entropy over rows of logits[M,V] ───────────────────
Var softmax_cross_entropy(const Var& logits, const std::vector<int>& targets) {
    if (logits->shape.size() != 2) throw std::runtime_error("sce: logits must be [M,V]");
    const int64_t M = logits->shape[0], V = logits->shape[1];
    if ((int64_t)targets.size() != M) throw std::runtime_error("sce: targets size mismatch");
    Var out = newNode({1}, {logits}, logits->requires_grad);

    std::vector<float> probs((size_t)M * V);  // softmax, cached for backward
    double loss = 0.0;
    for (int64_t i = 0; i < M; ++i) {
        const float* row = &logits->data[i * V];
        float mx = row[0];
        for (int64_t j = 1; j < V; ++j) mx = std::max(mx, row[j]);
        float sum = 0.0f;
        for (int64_t j = 0; j < V; ++j) { float e = std::exp(row[j] - mx); probs[i * V + j] = e; sum += e; }
        const float inv = 1.0f / sum;
        for (int64_t j = 0; j < V; ++j) probs[i * V + j] *= inv;
        const int t = targets[i];
        if (t < 0 || t >= V) throw std::runtime_error("sce: target out of range");
        loss += -std::log(std::max(probs[i * V + t], 1e-30f));
    }
    out->data[0] = (float)(loss / (double)M);

    Node* op = out.get(); Var L = logits;
    std::vector<int> tgt = targets;
    out->backward_fn = [op, L, probs, tgt, M, V]() {
        if (!L->requires_grad) return;
        const float g = op->grad[0] / (float)M;  // mean reduction
        for (int64_t i = 0; i < M; ++i)
            for (int64_t j = 0; j < V; ++j) {
                float d = probs[i * V + j] - (j == tgt[i] ? 1.0f : 0.0f);
                L->grad[i * V + j] += g * d;
            }
    };
    return out;
}

// ── Fused softmax + cross-entropy over rows against soft targets[M,V] ────────
Var softmax_cross_entropy_soft(const Var& logits, const Var& soft_targets) {
    if (logits->shape.size() != 2) throw std::runtime_error("soft_sce: logits must be [M,V]");
    if (soft_targets->shape != logits->shape)
        throw std::runtime_error("soft_sce: soft target shape must match logits");
    const int64_t M = logits->shape[0], V = logits->shape[1];
    Var out = newNode({1}, {logits}, logits->requires_grad);

    std::vector<float> probs((size_t)M * V);
    std::vector<float> targets((size_t)M * V);
    double loss = 0.0;
    for (int64_t i = 0; i < M; ++i) {
        const float* row = &logits->data[i * V];
        float mx = row[0];
        for (int64_t j = 1; j < V; ++j) mx = std::max(mx, row[j]);
        float sum = 0.0f;
        for (int64_t j = 0; j < V; ++j) {
            const float e = std::exp(row[j] - mx);
            probs[i * V + j] = e;
            sum += e;
        }
        const float inv = 1.0f / sum;
        for (int64_t j = 0; j < V; ++j) probs[i * V + j] *= inv;

        const float* target_row = &soft_targets->data[i * V];
        float target_sum = 0.0f;
        for (int64_t j = 0; j < V; ++j) {
            const float t = target_row[j];
            if (!std::isfinite(t) || t < 0.0f)
                throw std::runtime_error("soft_sce: soft targets must be finite and non-negative");
            target_sum += t;
        }
        if (!(target_sum > 0.0f))
            throw std::runtime_error("soft_sce: each soft-target row must have positive mass");
        const float target_inv = 1.0f / target_sum;
        for (int64_t j = 0; j < V; ++j) {
            const float t = target_row[j] * target_inv;
            targets[i * V + j] = t;
            loss += -(double)t * std::log(std::max(probs[i * V + j], 1e-30f));
        }
    }
    out->data[0] = (float)(loss / (double)M);

    Node* op = out.get(); Var L = logits;
    out->backward_fn = [op, L, probs, targets, M, V]() {
        if (!L->requires_grad) return;
        const float g = op->grad[0] / (float)M;
        for (int64_t i = 0; i < M; ++i)
            for (int64_t j = 0; j < V; ++j)
                L->grad[i * V + j] += g * (probs[i * V + j] - targets[i * V + j]);
    };
    return out;
}

Var selective_scan(const Var& a, const Var& b) {
    // Forward linear recurrence h_t = a_t ⊙ h_{t-1} + b_t (h_{-1}=0), a,b [T,D].
    // The D state channels are independent, so both the forward scan and the
    // adjoint backward parallelize over D across the thread pool (each channel is
    // a private sequential recurrence — no cross-channel sharing, bit-identical
    // to the serial version). This is the "parallel selective scan" that makes
    // long-sequence SSM inference/training fast on a multicore CPU.
    if (a->shape.size() != 2 || b->shape.size() != 2 || a->shape != b->shape)
        throw std::runtime_error("selective_scan: a and b must be equal 2-D [T,D]");
    const int64_t T = a->shape[0], D = a->shape[1];
    Var out = newNode({T, D}, {a, b}, a->requires_grad || b->requires_grad);

    const float* ad = a->data.data();
    const float* bd = b->data.data();
    float* od = out->data.data();
    auto fwd = [ad, bd, od, T, D](int64_t d) {
        float h = 0.0f;
        for (int64_t t = 0; t < T; ++t) {
            h = ad[t * D + d] * h + bd[t * D + d];
            od[t * D + d] = h;
        }
    };
    // Only fan out when there is enough work to amortize the scheduling.
    if (D * T >= 8192)
        ThreadPool::global().parallelFor(D, std::max<int64_t>(1, 8192 / std::max<int64_t>(T, 1)), fwd);
    else
        for (int64_t d = 0; d < D; ++d) fwd(d);

    Node* op = out.get(); Var A = a, B = b;
    out->backward_fn = [op, A, B, T, D]() {
        const bool ga = A->requires_grad, gb = B->requires_grad;
        if (!ga && !gb) return;
        // Adjoint: total grad G_t = g_t + a_{t+1}·G_{t+1} (reverse recurrence);
        // dL/db_t = G_t; dL/da_t = G_t · h_{t-1}.
        auto bwd = [op, &A, &B, T, D, ga, gb](int64_t d) {
            float carry = 0.0f;                       // a_{t+1}·G_{t+1}
            for (int64_t t = T - 1; t >= 0; --t) {
                const float G = op->grad[t * D + d] + carry;
                if (gb) B->grad[t * D + d] += G;
                if (ga) {
                    const float h_prev = (t > 0) ? op->data[(t - 1) * D + d] : 0.0f;
                    A->grad[t * D + d] += G * h_prev;
                }
                carry = A->data[t * D + d] * G;
            }
        };
        if (D * T >= 8192)
            ThreadPool::global().parallelFor(D, std::max<int64_t>(1, 8192 / std::max<int64_t>(T, 1)), bwd);
        else
            for (int64_t d = 0; d < D; ++d) bwd(d);
    };
    return out;
}

Var slice_cols(const Var& x, int64_t start, int64_t len) {
    if (x->shape.size() != 2 || start < 0 || len <= 0 || start + len > x->shape[1])
        throw std::runtime_error("slice_cols: x must be [M,N] and the columns within it");
    const int64_t M = x->shape[0], N = x->shape[1];
    Var out = newNode({M, len}, {x}, x->requires_grad);
    for (int64_t i = 0; i < M; ++i)
        std::memcpy(&out->data[i * len], &x->data[i * N + start], sizeof(float) * len);
    Node* op = out.get(); Var X = x;
    out->backward_fn = [op, X, M, N, start, len]() {
        if (!X->requires_grad) return;
        for (int64_t i = 0; i < M; ++i)
            for (int64_t j = 0; j < len; ++j) X->grad[i * N + start + j] += op->grad[i * len + j];
    };
    return out;
}

Var causal_conv1d(const Var& x, const Var& w, const Var& b) {
    if (x->shape.size() != 2 || w->shape.size() != 2 || w->shape[0] != x->shape[1] || w->shape[1] < 1 ||
        (b && (b->shape.size() != 1 || b->shape[0] != x->shape[1])))
        throw std::runtime_error("causal_conv1d: x [T,C], w [C,K] and an optional bias [C]");
    const int64_t T = x->shape[0], C = x->shape[1], K = w->shape[1];
    std::vector<Var> parents{x, w};
    if (b) parents.push_back(b);
    const bool req = x->requires_grad || w->requires_grad || (b && b->requires_grad);
    Var out = newNode({T, C}, parents, req);
    // out[t,c] = b[c] + Σ_k w[c,k]·x[t-(K-1)+k, c]   (x before 0 is zero)
    for (int64_t t = 0; t < T; ++t)
        for (int64_t c = 0; c < C; ++c) {
            float acc = b ? b->data[c] : 0.0f;
            for (int64_t k = 0; k < K; ++k) {
                const int64_t s = t - (K - 1) + k;
                if (s >= 0) acc += w->data[c * K + k] * x->data[s * C + c];
            }
            out->data[t * C + c] = acc;
        }
    Node* op = out.get(); Var X = x, W = w, Bv = b;
    out->backward_fn = [op, X, W, Bv, T, C, K]() {
        const bool gx = X->requires_grad, gw = W->requires_grad, gb = Bv && Bv->requires_grad;
        for (int64_t t = 0; t < T; ++t)
            for (int64_t c = 0; c < C; ++c) {
                const float g = op->grad[t * C + c];
                if (gb) Bv->grad[c] += g;
                for (int64_t k = 0; k < K; ++k) {
                    const int64_t s = t - (K - 1) + k;
                    if (s < 0) continue;
                    if (gw) W->grad[c * K + k] += g * X->data[s * C + c];
                    if (gx) X->grad[s * C + c] += g * W->data[c * K + k];
                }
            }
    };
    return out;
}

Var rms_norm_grouped(const Var& x, const Var& weight, int groups, float eps) {
    if (x->shape.size() != 2 || groups < 1 || x->shape[1] % groups != 0 || weight->shape.size() != 1 ||
        (weight->shape[0] != x->shape[1] && weight->shape[0] != x->shape[1] / groups))
        throw std::runtime_error("rms_norm_grouped: x [M,N] with N divisible by groups, weight [N] or [N/groups]");
    const int64_t M = x->shape[0], N = x->shape[1], gs = N / groups;
    const bool shared = weight->shape[0] != N || groups == 1;   // one gain vector for every group
    auto woff = [shared, gs](int g) { return shared ? (int64_t)0 : (int64_t)g * gs; };
    Var out = newNode({M, N}, {x, weight}, anyReq({&x, &weight}));
    std::vector<float> inv((size_t)(M * groups));
    for (int64_t i = 0; i < M; ++i)
        for (int g = 0; g < groups; ++g) {
            const float* xr = &x->data[i * N + g * gs];
            float ss = 0.0f;
            for (int64_t j = 0; j < gs; ++j) ss += xr[j] * xr[j];
            const float r = 1.0f / std::sqrt(ss / (float)gs + eps);
            inv[(size_t)(i * groups + g)] = r;
            for (int64_t j = 0; j < gs; ++j) out->data[i * N + g * gs + j] = xr[j] * r * weight->data[woff(g) + j];
        }
    Node* op = out.get(); Var X = x, W = weight;
    out->backward_fn = [op, X, W, M, N, gs, groups, inv, woff]() {
        for (int64_t i = 0; i < M; ++i)
            for (int g = 0; g < groups; ++g) {
                const float r = inv[(size_t)(i * groups + g)];
                const int64_t o = i * N + g * gs;
                if (W->requires_grad)
                    for (int64_t j = 0; j < gs; ++j) W->grad[woff(g) + j] += op->grad[o + j] * X->data[o + j] * r;
                if (!X->requires_grad) continue;
                const float* w = &W->data[woff(g)];
                float dot = 0.0f;
                for (int64_t j = 0; j < gs; ++j) dot += op->grad[o + j] * w[j] * X->data[o + j];
                const float r3 = r * r * r / (float)gs;
                for (int64_t j = 0; j < gs; ++j)
                    X->grad[o + j] += r * op->grad[o + j] * w[j] - r3 * X->data[o + j] * dot;
            }
    };
    return out;
}

Var ssd_scan(const Var& x, const Var& dt, const Var& dt_bias, const Var& A_log, const Var& B, const Var& C,
             const Var& D, int heads, int groups) {
    if (x->shape.size() != 2 || dt->shape.size() != 2 || B->shape.size() != 2 || C->shape.size() != 2 ||
        heads < 1 || groups < 1 || heads % groups != 0 || x->shape[1] % heads != 0 || dt->shape[1] != heads ||
        dt->shape[0] != x->shape[0] || B->shape != C->shape || B->shape[0] != x->shape[0] ||
        B->shape[1] % groups != 0 || dt_bias->size() != heads || A_log->size() != heads || D->size() != heads)
        throw std::runtime_error("ssd_scan: x [T,H*P], dt [T,H], B/C [T,G*N], dt_bias/A_log/D [H], G divides H");
    const int64_t T = x->shape[0], H = heads, Pd = x->shape[1] / heads, N = B->shape[1] / groups;
    const int64_t HP = H * Pd, GN = B->shape[1], hpg = H / groups;
    Var out = newNode({T, HP}, {x, dt, dt_bias, A_log, B, C, D},
                      anyReq({&x, &dt, &dt_bias, &A_log, &B, &C, &D}));
    // Per head h (group g = h / (H/G)): Δ = softplus(dt + dt_bias), a = exp(-Δ·e^{A_log}),
    // S ← a·S + Δ·x_h ⊗ B_g, y_h = S·C_g + D_h·x_h. The state before every
    // kChunk-th step is kept so the backward recomputes the rest chunk by chunk.
    static constexpr int64_t kChunk = 64;
    const int64_t nCh = (T + kChunk - 1) / kChunk, SZ = Pd * N;
    auto ckpt = std::make_shared<std::vector<float>>((size_t)(nCh * H * SZ), 0.0f);
    auto softplusf = [](float v) { return std::max(v, 0.0f) + std::log1p(std::exp(-std::fabs(v))); };
    const float* xd = x->data.data(); const float* dd = dt->data.data();
    const float* Bd = B->data.data(); const float* Cd = C->data.data();
    float* od = out->data.data();
    auto fwd = [&, xd, dd, Bd, Cd, od](int64_t h) {
        const int64_t g = h / hpg;
        const float A = -std::exp(A_log->data[h]), Dh = D->data[h], db = dt_bias->data[h];
        std::vector<float> S((size_t)SZ, 0.0f);
        for (int64_t t = 0; t < T; ++t) {
            if (t % kChunk == 0) std::memcpy(&(*ckpt)[(size_t)(((t / kChunk) * H + h) * SZ)], S.data(), sizeof(float) * SZ);
            const float delta = softplusf(dd[t * H + h] + db), a = std::exp(delta * A);
            const float* b = &Bd[t * GN + g * N]; const float* c = &Cd[t * GN + g * N];
            for (int64_t i = 0; i < Pd; ++i) {
                const float xi = xd[t * HP + h * Pd + i], dx = delta * xi;
                float* s = &S[(size_t)(i * N)];
                float y = 0.0f;
                for (int64_t n = 0; n < N; ++n) { s[n] = a * s[n] + dx * b[n]; y += s[n] * c[n]; }
                od[t * HP + h * Pd + i] = y + Dh * xi;
            }
        }
    };
    if (H > 1 && T * SZ >= 8192) ThreadPool::global().parallelFor(H, 1, fwd);
    else for (int64_t h = 0; h < H; ++h) fwd(h);

    Node* op = out.get();
    Var X = x, DT = dt, DTB = dt_bias, AL = A_log, Bv = B, Cv = C, Dv = D;
    out->backward_fn = [op, X, DT, DTB, AL, Bv, Cv, Dv, ckpt, T, H, Pd, N, HP, GN, hpg, nCh, SZ, softplusf]() {
        // Per-head partial gradients of B and C (heads of one group share them).
        std::vector<float> pB((size_t)(H * T * N), 0.0f), pC((size_t)(H * T * N), 0.0f);
        auto bwd = [&](int64_t h) {
            const int64_t g = h / hpg;
            const float A = -std::exp(AL->data[h]), Dh = Dv->data[h], db = DTB->data[h];
            std::vector<float> Sb((size_t)((kChunk + 1) * SZ)), Gc((size_t)SZ, 0.0f), Gt((size_t)SZ);
            float dA = 0.0f, dD = 0.0f, dDtb = 0.0f;
            for (int64_t c = nCh - 1; c >= 0; --c) {
                const int64_t t0 = c * kChunk, t1 = std::min(T, t0 + kChunk);
                std::memcpy(Sb.data(), &(*ckpt)[(size_t)((c * H + h) * SZ)], sizeof(float) * SZ);
                for (int64_t t = t0; t < t1; ++t) {                 // recompute the chunk's states
                    const float delta = softplusf(DT->data[t * H + h] + db), a = std::exp(delta * A);
                    const float* b = &Bv->data[t * GN + g * N];
                    const float* sp = &Sb[(size_t)((t - t0) * SZ)];
                    float* sc = &Sb[(size_t)((t - t0 + 1) * SZ)];
                    for (int64_t i = 0; i < Pd; ++i) {
                        const float dx = delta * X->data[t * HP + h * Pd + i];
                        for (int64_t n = 0; n < N; ++n) sc[i * N + n] = a * sp[i * N + n] + dx * b[n];
                    }
                }
                for (int64_t t = t1 - 1; t >= t0; --t) {
                    const float u = DT->data[t * H + h] + db;
                    const float delta = softplusf(u), a = std::exp(delta * A);
                    const float* b = &Bv->data[t * GN + g * N];
                    const float* cc = &Cv->data[t * GN + g * N];
                    const float* sp = &Sb[(size_t)((t - t0) * SZ)];
                    const float* scur = &Sb[(size_t)((t - t0 + 1) * SZ)];
                    float* dB = &pB[(size_t)((h * T + t) * N)];
                    float* dC = &pC[(size_t)((h * T + t) * N)];
                    float da = 0.0f, ddelta = 0.0f;
                    for (int64_t i = 0; i < Pd; ++i) {
                        const int64_t xi_ = t * HP + h * Pd + i;
                        const float gy = op->grad[xi_], xi = X->data[xi_];
                        dD += gy * xi;
                        float dxi = Dh * gy, gb = 0.0f;
                        for (int64_t n = 0; n < N; ++n) {
                            dC[n] += scur[i * N + n] * gy;
                            const float G = Gc[(size_t)(i * N + n)] + gy * cc[n];
                            Gt[(size_t)(i * N + n)] = G;
                            da += G * sp[i * N + n];
                            gb += G * b[n];
                            dB[n] += delta * G * xi;
                        }
                        ddelta += xi * gb;
                        dxi += delta * gb;
                        if (X->requires_grad) X->grad[xi_] += dxi;
                    }
                    for (int64_t k = 0; k < SZ; ++k) Gc[(size_t)k] = a * Gt[(size_t)k];
                    ddelta += da * a * A;
                    dA += da * a * delta;
                    const float du = ddelta / (1.0f + std::exp(-u));
                    if (DT->requires_grad) DT->grad[t * H + h] += du;
                    dDtb += du;
                }
            }
            if (DTB->requires_grad) DTB->grad[h] += dDtb;
            if (AL->requires_grad) AL->grad[h] += dA * A;
            if (Dv->requires_grad) Dv->grad[h] += dD;
        };
        if (H > 1 && T * SZ >= 8192) ThreadPool::global().parallelFor(H, 1, bwd);
        else for (int64_t h = 0; h < H; ++h) bwd(h);
        for (int64_t h = 0; h < H; ++h) {
            const int64_t g = h / hpg;
            for (int64_t t = 0; t < T; ++t)
                for (int64_t n = 0; n < N; ++n) {
                    if (Bv->requires_grad) Bv->grad[t * GN + g * N + n] += pB[(size_t)((h * T + t) * N + n)];
                    if (Cv->requires_grad) Cv->grad[t * GN + g * N + n] += pC[(size_t)((h * T + t) * N + n)];
                }
        }
    };
    return out;
}

Var mamba_scan(const Var& x, const Var& delta, const Var& A_log, const Var& B, const Var& C, const Var& D) {
    if (x->shape.size() != 2 || delta->shape != x->shape || B->shape.size() != 2 || C->shape != B->shape ||
        B->shape[0] != x->shape[0] || A_log->size() != x->shape[1] * B->shape[1] || D->size() != x->shape[1])
        throw std::runtime_error("mamba_scan: x/delta [T,I], A_log [I,N], B/C [T,N], D [I]");
    const int64_t T = x->shape[0], I = x->shape[1], N = B->shape[1];
    Var out = newNode({T, I}, {x, delta, A_log, B, C, D}, anyReq({&x, &delta, &A_log, &B, &C, &D}));
    // Per channel i: S ← exp(Δ·A_i)⊙S + Δ·x·B, y = S·C + D_i·x. The state before every
    // kChunk-th step is kept so the backward recomputes the rest chunk by chunk.
    static constexpr int64_t kChunk = 64;
    const int64_t nCh = (T + kChunk - 1) / kChunk;
    auto ckpt = std::make_shared<std::vector<float>>((size_t)(nCh * I * N), 0.0f);
    auto& pool = ThreadPool::global();
    // Channel blocks (each thread owns a contiguous range of channels).
    const int64_t nBlk = std::max<int64_t>(1, std::min<int64_t>(I, T * I * N >= 16384 ? (int64_t)pool.concurrency() : 1));
    const float* xd = x->data.data(); const float* dd = delta->data.data();
    const float* Bd = B->data.data(); const float* Cd = C->data.data();
    float* od = out->data.data();
    auto fwd = [&, xd, dd, Bd, Cd, od](int64_t blk) {
        const int64_t i0 = blk * I / nBlk, i1 = (blk + 1) * I / nBlk;
        std::vector<float> A((size_t)N), S((size_t)N);
        for (int64_t i = i0; i < i1; ++i) {
            for (int64_t n = 0; n < N; ++n) A[(size_t)n] = -std::exp(A_log->data[(size_t)(i * N + n)]);
            std::fill(S.begin(), S.end(), 0.0f);
            const float Di = D->data[(size_t)i];
            for (int64_t t = 0; t < T; ++t) {
                if (t % kChunk == 0) std::memcpy(&(*ckpt)[(size_t)(((t / kChunk) * I + i) * N)], S.data(), sizeof(float) * N);
                const float dl = dd[t * I + i], xi = xd[t * I + i], dx = dl * xi;
                const float* b = &Bd[t * N]; const float* c = &Cd[t * N];
                float y = 0.0f;
                for (int64_t n = 0; n < N; ++n) { S[(size_t)n] = std::exp(dl * A[(size_t)n]) * S[(size_t)n] + dx * b[n]; y += S[(size_t)n] * c[n]; }
                od[t * I + i] = y + Di * xi;
            }
        }
    };
    if (nBlk > 1) pool.parallelFor(nBlk, 1, fwd);
    else fwd(0);

    Node* op = out.get();
    Var X = x, DL = delta, AL = A_log, Bv = B, Cv = C, Dv = D;
    out->backward_fn = [op, X, DL, AL, Bv, Cv, Dv, ckpt, T, I, N, nCh, nBlk]() {
        // Per-block partial gradients of B and C (every channel reads them).
        std::vector<float> pB((size_t)(nBlk * T * N), 0.0f), pC((size_t)(nBlk * T * N), 0.0f);
        auto bwd = [&](int64_t blk) {
            const int64_t i0 = blk * I / nBlk, i1 = (blk + 1) * I / nBlk;
            float* dB = &pB[(size_t)(blk * T * N)];
            float* dC = &pC[(size_t)(blk * T * N)];
            std::vector<float> A((size_t)N), Sb((size_t)((kChunk + 1) * N)), Gc((size_t)N), dA((size_t)N);
            for (int64_t i = i0; i < i1; ++i) {
                for (int64_t n = 0; n < N; ++n) A[(size_t)n] = -std::exp(AL->data[(size_t)(i * N + n)]);
                std::fill(Gc.begin(), Gc.end(), 0.0f);
                std::fill(dA.begin(), dA.end(), 0.0f);
                const float Di = Dv->data[(size_t)i];
                float dD = 0.0f;
                for (int64_t c = nCh - 1; c >= 0; --c) {
                    const int64_t t0 = c * kChunk, t1 = std::min(T, t0 + kChunk);
                    std::memcpy(Sb.data(), &(*ckpt)[(size_t)((c * I + i) * N)], sizeof(float) * N);
                    for (int64_t t = t0; t < t1; ++t) {             // recompute the chunk's states
                        const float dl = DL->data[(size_t)(t * I + i)], dx = dl * X->data[(size_t)(t * I + i)];
                        const float* sp = &Sb[(size_t)((t - t0) * N)];
                        float* sc = &Sb[(size_t)((t - t0 + 1) * N)];
                        for (int64_t n = 0; n < N; ++n) sc[n] = std::exp(dl * A[(size_t)n]) * sp[n] + dx * Bv->data[(size_t)(t * N + n)];
                    }
                    for (int64_t t = t1 - 1; t >= t0; --t) {
                        const int64_t ti = t * I + i;
                        const float gy = op->grad[(size_t)ti], xi = X->data[(size_t)ti], dl = DL->data[(size_t)ti];
                        const float* b = &Bv->data[(size_t)(t * N)];
                        const float* cc = &Cv->data[(size_t)(t * N)];
                        const float* sp = &Sb[(size_t)((t - t0) * N)];
                        const float* scur = &Sb[(size_t)((t - t0 + 1) * N)];
                        dD += gy * xi;
                        float dx = Di * gy, ddl = 0.0f;
                        for (int64_t n = 0; n < N; ++n) {
                            const float a = std::exp(dl * A[(size_t)n]);
                            const float G = Gc[(size_t)n] + gy * cc[n];
                            dC[t * N + n] += scur[n] * gy;
                            dB[t * N + n] += G * dl * xi;
                            dx += G * dl * b[n];
                            const float da = G * sp[n];
                            ddl += G * xi * b[n] + da * a * A[(size_t)n];
                            dA[(size_t)n] += da * a * dl;
                            Gc[(size_t)n] = a * G;
                        }
                        if (X->requires_grad) X->grad[(size_t)ti] += dx;
                        if (DL->requires_grad) DL->grad[(size_t)ti] += ddl;
                    }
                }
                if (AL->requires_grad)
                    for (int64_t n = 0; n < N; ++n) AL->grad[(size_t)(i * N + n)] += dA[(size_t)n] * A[(size_t)n];
                if (Dv->requires_grad) Dv->grad[(size_t)i] += dD;
            }
        };
        if (nBlk > 1) ThreadPool::global().parallelFor(nBlk, 1, bwd);
        else bwd(0);
        for (int64_t blk = 0; blk < nBlk; ++blk)
            for (int64_t k = 0; k < T * N; ++k) {
                if (Bv->requires_grad) Bv->grad[(size_t)k] += pB[(size_t)(blk * T * N + k)];
                if (Cv->requires_grad) Cv->grad[(size_t)k] += pC[(size_t)(blk * T * N + k)];
            }
    };
    return out;
}

Var gated_delta_scan(const Var& q, const Var& k, const Var& v, const Var& a, const Var& b, const Var& dt_bias,
                     const Var& A_log, int heads, int groups) {
    const bool okShapes = q->shape.size() == 2 && k->shape == q->shape && v->shape.size() == 2 && a->shape.size() == 2 &&
                          b->shape.size() == 2 && heads >= 1 && groups >= 1 && heads % groups == 0 &&
                          q->shape[1] % groups == 0 && v->shape[1] % heads == 0 && v->shape[0] == q->shape[0] &&
                          a->shape[0] == q->shape[0] && b->shape[0] == q->shape[0] && b->shape[1] == heads &&
                          A_log->size() == heads;
    // The decay is per head (a [T,H], dt_bias [H]) or per head and key channel
    // (a [T,H·N], dt_bias [H·N]: Kimi Delta Attention).
    const int64_t Nk = okShapes ? q->shape[1] / groups : 0;
    if (!okShapes || !((a->shape[1] == heads && dt_bias->size() == heads) ||
                       (a->shape[1] == heads * Nk && dt_bias->size() == heads * Nk)))
        throw std::runtime_error("gated_delta_scan: q/k [T,G*N], v [T,H*P], b [T,H], A_log [H], a [T,H] with "
                                 "dt_bias [H] or a [T,H*N] with dt_bias [H*N], G divides H");
    const int64_t T = q->shape[0], H = heads, G = groups, N = Nk, Pd = v->shape[1] / heads;
    const int64_t GN = G * N, HP = H * Pd, hpg = H / G, SZ = Pd * N;
    const bool perChan = a->shape[1] != H;
    const int64_t AW = a->shape[1];                  // H or H·N
    const float scale = 1.0f / std::sqrt((float)N);
    static constexpr float kL2Eps = 1e-6f;
    Var out = newNode({T, HP}, {q, k, v, a, b, dt_bias, A_log}, anyReq({&q, &k, &v, &a, &b, &dt_bias, &A_log}));
    // L2-normalized queries and keys (one per group), with their inverse norms.
    auto Qn = std::make_shared<std::vector<float>>((size_t)(T * GN)), Kn = std::make_shared<std::vector<float>>((size_t)(T * GN));
    auto rq = std::make_shared<std::vector<float>>((size_t)(T * G)), rk = std::make_shared<std::vector<float>>((size_t)(T * G));
    for (int64_t t = 0; t < T; ++t)
        for (int64_t g = 0; g < G; ++g) {
            const int64_t o = t * GN + g * N;
            float sq = 0.0f, sk = 0.0f;
            for (int64_t n = 0; n < N; ++n) { sq += q->data[o + n] * q->data[o + n]; sk += k->data[o + n] * k->data[o + n]; }
            const float iq = 1.0f / std::sqrt(sq + kL2Eps), ik = 1.0f / std::sqrt(sk + kL2Eps);
            (*rq)[(size_t)(t * G + g)] = iq; (*rk)[(size_t)(t * G + g)] = ik;
            for (int64_t n = 0; n < N; ++n) { (*Qn)[(size_t)(o + n)] = q->data[o + n] * iq; (*Kn)[(size_t)(o + n)] = k->data[o + n] * ik; }
        }
    // Per head h (group g = h/(H/G)): α = exp(-e^{A_log}·softplus(a + dt_bias)) — one
    // per head, or one per key channel n — and β = σ(b): S ← α⊙S; S += k̂ ⊗ β(v − Sᵀk̂);
    // o = Sᵀ(q̂/√N). The state before every kChunk-th step is kept so the backward
    // recomputes the rest chunk by chunk.
    static constexpr int64_t kChunk = 64;
    const int64_t nCh = (T + kChunk - 1) / kChunk;
    auto ckpt = std::make_shared<std::vector<float>>((size_t)(nCh * H * SZ), 0.0f);
    auto softplusf = [](float x) { return std::max(x, 0.0f) + std::log1p(std::exp(-std::fabs(x))); };
    auto sigm = [](float x) { return 1.0f / (1.0f + std::exp(-x)); };
    // The decay of head h at step t for every key channel (uniform when per head).
    auto decay = [perChan, AW, H, N, softplusf](const float* ad, const float* db, float A, int64_t t, int64_t h, float* al) {
        if (perChan) {
            for (int64_t n = 0; n < N; ++n) al[n] = std::exp(A * softplusf(ad[t * AW + h * N + n] + db[h * N + n]));
        } else {
            const float x = std::exp(A * softplusf(ad[t * H + h] + db[h]));
            for (int64_t n = 0; n < N; ++n) al[n] = x;
        }
    };
    float* od = out->data.data();
    auto fwd = [&, od](int64_t h) {
        const int64_t g = h / hpg;
        const float A = -std::exp(A_log->data[h]);
        std::vector<float> S((size_t)SZ, 0.0f), al((size_t)N);
        for (int64_t t = 0; t < T; ++t) {
            if (t % kChunk == 0) std::memcpy(&(*ckpt)[(size_t)(((t / kChunk) * H + h) * SZ)], S.data(), sizeof(float) * SZ);
            decay(a->data.data(), dt_bias->data.data(), A, t, h, al.data());
            const float beta = sigm(b->data[t * H + h]);
            const float* kk = &(*Kn)[(size_t)(t * GN + g * N)];
            const float* qq = &(*Qn)[(size_t)(t * GN + g * N)];
            for (int64_t i = 0; i < Pd; ++i) {
                float* s = &S[(size_t)(i * N)];
                float kv = 0.0f;
                for (int64_t n = 0; n < N; ++n) { s[n] *= al[(size_t)n]; kv += s[n] * kk[n]; }
                const float d = beta * (v->data[t * HP + h * Pd + i] - kv);
                float o = 0.0f;
                for (int64_t n = 0; n < N; ++n) { s[n] += d * kk[n]; o += s[n] * qq[n]; }
                od[t * HP + h * Pd + i] = o * scale;
            }
        }
    };
    if (H > 1 && T * SZ >= 8192) ThreadPool::global().parallelFor(H, 1, fwd);
    else for (int64_t h = 0; h < H; ++h) fwd(h);

    Node* op = out.get();
    Var Qv = q, Kv = k, Vv = v, Av = a, Bv = b, DTB = dt_bias, AL = A_log;
    out->backward_fn = [op, Qv, Kv, Vv, Av, Bv, DTB, AL, Qn, Kn, rq, rk, ckpt, T, H, G, N, Pd, GN, HP, hpg, SZ, nCh,
                        scale, softplusf, sigm, decay, perChan, AW]() {
        // Per-head partial gradients of the normalized q̂ and k̂ (heads of a group share them).
        std::vector<float> pQ((size_t)(H * T * N), 0.0f), pK((size_t)(H * T * N), 0.0f);
        // dt_bias gradient per head (a per-channel bias has disjoint slices per head).
        std::vector<float> pDtb((size_t)(perChan ? H * N : H), 0.0f);
        auto bwd = [&](int64_t h) {
            const int64_t g = h / hpg;
            const float A = -std::exp(AL->data[h]);
            std::vector<float> Sb((size_t)((kChunk + 1) * SZ)), Gc((size_t)SZ, 0.0f), dS((size_t)N), al((size_t)N),
                dal((size_t)N);
            float dAl = 0.0f;
            for (int64_t c = nCh - 1; c >= 0; --c) {
                const int64_t t0 = c * kChunk, t1 = std::min(T, t0 + kChunk);
                std::memcpy(Sb.data(), &(*ckpt)[(size_t)((c * H + h) * SZ)], sizeof(float) * SZ);
                for (int64_t t = t0; t < t1; ++t) {                 // recompute the chunk's states
                    decay(Av->data.data(), DTB->data.data(), A, t, h, al.data());
                    const float beta = sigm(Bv->data[t * H + h]);
                    const float* kk = &(*Kn)[(size_t)(t * GN + g * N)];
                    const float* sp = &Sb[(size_t)((t - t0) * SZ)];
                    float* sc = &Sb[(size_t)((t - t0 + 1) * SZ)];
                    for (int64_t i = 0; i < Pd; ++i) {
                        float kv = 0.0f;
                        for (int64_t n = 0; n < N; ++n) { sc[i * N + n] = al[(size_t)n] * sp[i * N + n]; kv += sc[i * N + n] * kk[n]; }
                        const float d = beta * (Vv->data[t * HP + h * Pd + i] - kv);
                        for (int64_t n = 0; n < N; ++n) sc[i * N + n] += d * kk[n];
                    }
                }
                for (int64_t t = t1 - 1; t >= t0; --t) {
                    decay(Av->data.data(), DTB->data.data(), A, t, h, al.data());
                    const float beta = sigm(Bv->data[t * H + h]);
                    const float* kk = &(*Kn)[(size_t)(t * GN + g * N)];
                    const float* qq = &(*Qn)[(size_t)(t * GN + g * N)];
                    const float* sp = &Sb[(size_t)((t - t0) * SZ)];
                    const float* scur = &Sb[(size_t)((t - t0 + 1) * SZ)];
                    float* dq = &pQ[(size_t)((h * T + t) * N)];
                    float* dk = &pK[(size_t)((h * T + t) * N)];
                    float dbeta = 0.0f;
                    std::fill(dal.begin(), dal.end(), 0.0f);
                    for (int64_t i = 0; i < Pd; ++i) {
                        const int64_t vi = t * HP + h * Pd + i;
                        const float go = op->grad[vi] * scale;           // gradient of Sᵀq̂ (scale folded in)
                        const float* s0 = &sp[i * N];
                        const float* s1 = &scur[i * N];
                        float* gc = &Gc[(size_t)(i * N)];
                        float kv = 0.0f, ddel = 0.0f;
                        for (int64_t n = 0; n < N; ++n) {
                            dq[n] += s1[n] * go;
                            dS[(size_t)n] = gc[n] + go * qq[n];           // ∂L/∂S_t
                            kv += al[(size_t)n] * s0[n] * kk[n];
                            ddel += dS[(size_t)n] * kk[n];
                        }
                        const float uu = Vv->data[vi] - kv, d = beta * uu;
                        if (Vv->requires_grad) Vv->grad[vi] += beta * ddel;
                        dbeta += ddel * uu;
                        const float w = -beta * ddel;                     // ∂L/∂(Ŝᵀk̂)
                        for (int64_t n = 0; n < N; ++n) {
                            const float sh = al[(size_t)n] * s0[n];
                            dk[n] += d * dS[(size_t)n] + w * sh;
                            const float dSh = dS[(size_t)n] + w * kk[n];  // ∂L/∂Ŝ
                            dal[(size_t)n] += dSh * s0[n];
                            gc[n] = al[(size_t)n] * dSh;                  // ∂L/∂S_{t-1}
                        }
                    }
                    // α = exp(A·softplus(u)): ∂α/∂u = α·A·σ(u), ∂α/∂A_log = α·A·softplus(u).
                    if (perChan) {
                        for (int64_t n = 0; n < N; ++n) {
                            const float u = Av->data[t * AW + h * N + n] + DTB->data[h * N + n];
                            const float dg = dal[(size_t)n] * al[(size_t)n];
                            dAl += dg * A * softplusf(u);
                            const float du = dg * A * sigm(u);
                            if (Av->requires_grad) Av->grad[t * AW + h * N + n] += du;
                            pDtb[(size_t)(h * N + n)] += du;
                        }
                    } else {
                        float dalpha = 0.0f;
                        for (int64_t n = 0; n < N; ++n) dalpha += dal[(size_t)n];
                        const float u = Av->data[t * H + h] + DTB->data[h];
                        const float dg = dalpha * al[0];
                        dAl += dg * A * softplusf(u);
                        const float du = dg * A * sigm(u);
                        if (Av->requires_grad) Av->grad[t * H + h] += du;
                        pDtb[(size_t)h] += du;
                    }
                    if (Bv->requires_grad) Bv->grad[t * H + h] += dbeta * beta * (1.0f - beta);
                }
            }
            if (AL->requires_grad) AL->grad[h] += dAl;
        };
        if (H > 1 && T * SZ >= 8192) ThreadPool::global().parallelFor(H, 1, bwd);
        else for (int64_t h = 0; h < H; ++h) bwd(h);
        if (DTB->requires_grad)
            for (size_t i = 0; i < pDtb.size(); ++i) DTB->grad[i] += pDtb[i];
        // Sum the heads of each group, then back through the L2 normalization.
        std::vector<float> dq((size_t)N), dk((size_t)N);
        for (int64_t t = 0; t < T; ++t)
            for (int64_t g = 0; g < G; ++g) {
                std::fill(dq.begin(), dq.end(), 0.0f); std::fill(dk.begin(), dk.end(), 0.0f);
                for (int64_t h = g * hpg; h < (g + 1) * hpg; ++h)
                    for (int64_t n = 0; n < N; ++n) { dq[(size_t)n] += pQ[(size_t)((h * T + t) * N + n)]; dk[(size_t)n] += pK[(size_t)((h * T + t) * N + n)]; }
                const int64_t o = t * GN + g * N;
                auto l2back = [&](const Var& X, const std::vector<float>& xn, float r, const std::vector<float>& dn) {
                    if (!X->requires_grad) return;
                    float dot = 0.0f;
                    for (int64_t n = 0; n < N; ++n) dot += xn[(size_t)(o + n)] * dn[(size_t)n];
                    for (int64_t n = 0; n < N; ++n) X->grad[o + n] += r * (dn[(size_t)n] - xn[(size_t)(o + n)] * dot);
                };
                l2back(Qv, *Qn, (*rq)[(size_t)(t * G + g)], dq);
                l2back(Kv, *Kn, (*rk)[(size_t)(t * G + g)], dk);
            }
    };
    return out;
}

Var concat_heads(const Var& a, const Var& b, int num_heads) {
    if (a->shape.size() != 2 || b->shape.size() != 2 || a->shape[0] != b->shape[0] || num_heads <= 0 ||
        a->shape[1] % num_heads != 0 || b->shape[1] % num_heads != 0)
        throw std::runtime_error("concat_heads: a [T,H*da] and b [T,H*db] with matching T");
    const int64_t T = a->shape[0], da = a->shape[1] / num_heads, db = b->shape[1] / num_heads;
    const int64_t W = (int64_t)num_heads * (da + db);
    Var out = newNode({T, W}, {a, b}, anyReq({&a, &b}));
    for (int64_t t = 0; t < T; ++t)
        for (int h = 0; h < num_heads; ++h) {
            float* o = &out->data[t * W + h * (da + db)];
            std::memcpy(o, &a->data[t * num_heads * da + h * da], sizeof(float) * da);
            std::memcpy(o + da, &b->data[t * num_heads * db + h * db], sizeof(float) * db);
        }
    Node* op = out.get(); Var A = a, B = b;
    out->backward_fn = [op, A, B, T, da, db, W, num_heads]() {
        for (int64_t t = 0; t < T; ++t)
            for (int h = 0; h < num_heads; ++h) {
                const float* g = &op->grad[t * W + h * (da + db)];
                if (A->requires_grad)
                    for (int64_t i = 0; i < da; ++i) A->grad[t * num_heads * da + h * da + i] += g[i];
                if (B->requires_grad)
                    for (int64_t i = 0; i < db; ++i) B->grad[t * num_heads * db + h * db + i] += g[da + i];
            }
    };
    return out;
}

Var repeat_kv(const Var& x, int n_kv_head, int n_head) {
    // Expand grouped-query K/V heads: x is [T, n_kv*hd] → [T, n_head*hd], where
    // each KV head's hd-block is repeated (n_head/n_kv) times contiguously so that
    // query head qh reads KV head qh/(n_head/n_kv). Backward sums each group's
    // grads back into the one KV head. Identity when n_kv == n_head.
    if (x->shape.size() != 2) throw std::runtime_error("repeat_kv: x must be [T, n_kv*hd]");
    if (n_kv_head <= 0 || n_head % n_kv_head != 0) throw std::runtime_error("repeat_kv: n_head must be a multiple of n_kv_head");
    if (n_kv_head == n_head) return x;
    const int64_t T = x->shape[0], KVW = x->shape[1];
    const int hd = (int)(KVW / n_kv_head);
    const int group = n_head / n_kv_head;
    const int64_t OW = (int64_t)n_head * hd;
    Var out = newNode({T, OW}, {x}, x->requires_grad);
    for (int64_t t = 0; t < T; ++t)
        for (int kv = 0; kv < n_kv_head; ++kv)
            for (int rep = 0; rep < group; ++rep)
                std::memcpy(&out->data[t * OW + (int64_t)(kv * group + rep) * hd],
                            &x->data[t * KVW + (int64_t)kv * hd], sizeof(float) * hd);
    Node* op = out.get(); Var X = x;
    out->backward_fn = [op, X, T, KVW, OW, hd, n_kv_head, group]() {
        if (!X->requires_grad) return;
        for (int64_t t = 0; t < T; ++t)
            for (int kv = 0; kv < n_kv_head; ++kv)
                for (int rep = 0; rep < group; ++rep) {
                    const float* g = &op->grad[t * OW + (int64_t)(kv * group + rep) * hd];
                    float* d = &X->grad[t * KVW + (int64_t)kv * hd];
                    for (int j = 0; j < hd; ++j) d[j] += g[j];
                }
    };
    return out;
}

Var index_select(const Var& x, const std::vector<int>& idx) {
    // Gather rows: out[i] = x[idx[i]]. Backward scatter-adds into x's grad.
    if (x->shape.size() != 2) throw std::runtime_error("index_select: x must be [N,D]");
    const int64_t N = x->shape[0], D = x->shape[1];
    const int64_t M = (int64_t)idx.size();
    Var out = newNode({M, D}, {x}, x->requires_grad);
    for (int64_t i = 0; i < M; ++i) {
        const int r = idx[i];
        if (r < 0 || r >= N) throw std::runtime_error("index_select: index out of range");
        std::memcpy(&out->data[i * D], &x->data[(int64_t)r * D], sizeof(float) * D);
    }
    Node* op = out.get(); Var X = x;
    std::vector<int> ix = idx;
    out->backward_fn = [op, X, ix, M, D]() {
        if (!X->requires_grad) return;
        for (int64_t i = 0; i < M; ++i) {
            float* dst = &X->grad[(int64_t)ix[i] * D];
            const float* src = &op->grad[i * D];
            for (int64_t j = 0; j < D; ++j) dst[j] += src[j];
        }
    };
    return out;
}

Var index_add(int64_t rows, const Var& src, const std::vector<int>& idx) {
    // Scatter-add: out[idx[i]] += src[i], out is [rows, D] (zeros elsewhere).
    // Backward gathers: src->grad[i] += out->grad[idx[i]]. Dual of index_select.
    if (src->shape.size() != 2) throw std::runtime_error("index_add: src must be [M,D]");
    const int64_t M = src->shape[0], D = src->shape[1];
    if ((int64_t)idx.size() != M) throw std::runtime_error("index_add: idx size != rows of src");
    Var out = newNode({rows, D}, {src}, src->requires_grad);
    std::fill(out->data.begin(), out->data.end(), 0.0f);
    for (int64_t i = 0; i < M; ++i) {
        const int r = idx[i];
        if (r < 0 || r >= rows) throw std::runtime_error("index_add: index out of range");
        float* dst = &out->data[(int64_t)r * D];
        const float* s = &src->data[i * D];
        for (int64_t j = 0; j < D; ++j) dst[j] += s[j];
    }
    Node* op = out.get(); Var S = src;
    std::vector<int> ix = idx;
    out->backward_fn = [op, S, ix, M, D]() {
        if (!S->requires_grad) return;
        for (int64_t i = 0; i < M; ++i) {
            const float* g = &op->grad[(int64_t)ix[i] * D];
            float* dst = &S->grad[i * D];
            for (int64_t j = 0; j < D; ++j) dst[j] += g[j];
        }
    };
    return out;
}

Var ternary_quantize(const Var& w) {
    // BitNet b1.58 straight-through ternary quantization of a 2-D weight [K,N].
    // Forward: per-column absmean quantize to {-1,0,+1} then dequantize, using
    // the exact same codec as the inference ternary GEMM — so a trained model's
    // forward matches what the multiplication-free kernel computes. Backward:
    // identity (straight-through estimator), so gradients update the fp master
    // weight through the non-differentiable rounding.
    if (w->shape.size() != 2)
        throw std::runtime_error("ternary_quantize: expected a 2-D weight [K,N]");
    const int64_t K = w->shape[0], N = w->shape[1];
    Var out = newNode(w->shape, {w}, w->requires_grad);
    std::vector<int8_t> codes((size_t)(K * N));
    std::vector<float>  scale((size_t)N);
    ternary::quantize(K, N, w->data.data(), codes.data(), scale.data());
    ternary::dequantize(K, N, codes.data(), scale.data(), out->data.data());
    Node* op = out.get(); Var W = w;
    out->backward_fn = [op, W]() {
        if (!W->requires_grad) return;
        const int64_t n = W->size();
        for (int64_t i = 0; i < n; ++i) W->grad[i] += op->grad[i];   // STE
    };
    return out;
}

Var dropout(const Var& x, float p) {
    if (p <= 0.0f) return x;                 // identity (no node added)
    if (p >= 1.0f) p = 0.999f;               // guard against div-by-zero
    Var out = newNode(x->shape, {x}, x->requires_grad);
    static thread_local std::mt19937 rng(0xD0D0);
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    const int64_t n = x->size();
    const float scale = 1.0f / (1.0f - p);
    auto mask = std::make_shared<std::vector<uint8_t>>((size_t)n);
    for (int64_t i = 0; i < n; ++i) {
        const uint8_t keep = (u(rng) >= p) ? 1 : 0;
        (*mask)[i] = keep;
        out->data[i] = keep ? x->data[i] * scale : 0.0f;
    }
    Node* op = out.get(); Var X = x;
    out->backward_fn = [op, X, mask, scale, n]() {
        if (!X->requires_grad) return;
        for (int64_t i = 0; i < n; ++i)
            if ((*mask)[i]) X->grad[i] += op->grad[i] * scale;
    };
    return out;
}

Var mean(const Var& x) {
    Var out = newNode({1}, {x}, x->requires_grad);
    const int64_t n = x->size();
    double s = 0.0;
    for (int64_t i = 0; i < n; ++i) s += x->data[i];
    out->data[0] = (float)(s / (double)n);
    Node* op = out.get(); Var X = x;
    out->backward_fn = [op, X, n]() {
        if (!X->requires_grad) return;
        const float g = op->grad[0] / (float)n;
        for (int64_t i = 0; i < n; ++i) X->grad[i] += g;
    };
    return out;
}

// ── softmax / transpose / concat ─────────────────────────────────────────────
Var softmax(const Var& x) {
    // Softmax over the LAST dim; accepts rank-2 [M,N] or rank-3 [B,M,N] (the
    // leading dims fold into the row count M since each row of N is contiguous).
    if (x->shape.size() != 2 && x->shape.size() != 3)
        throw std::runtime_error("softmax: x must be rank-2 [M,N] or rank-3 [B,M,N]");
    const int64_t N = x->shape.back();
    const int64_t M = x->size() / N;
    Var out = newNode(x->shape, {x}, x->requires_grad);
    for (int64_t i = 0; i < M; ++i) {
        const float* r = &x->data[i * N];
        float mx = r[0]; for (int64_t j = 1; j < N; ++j) mx = std::max(mx, r[j]);
        float s = 0.0f;
        for (int64_t j = 0; j < N; ++j) { float e = std::exp(r[j] - mx); out->data[i * N + j] = e; s += e; }
        const float inv = 1.0f / s;
        for (int64_t j = 0; j < N; ++j) out->data[i * N + j] *= inv;
    }
    Node* op = out.get(); Var X = x;
    out->backward_fn = [op, X, M, N]() {
        if (!X->requires_grad) return;
        for (int64_t i = 0; i < M; ++i) {
            const float* p = &op->data[i * N];
            const float* dy = &op->grad[i * N];
            float dot = 0.0f; for (int64_t j = 0; j < N; ++j) dot += p[j] * dy[j];
            for (int64_t j = 0; j < N; ++j) X->grad[i * N + j] += p[j] * (dy[j] - dot);
        }
    };
    return out;
}

Var transpose(const Var& x) {
    // rank-2: [M,N] -> [N,M].  rank-3: [B,M,N] -> [B,N,M] (swap the last two dims,
    // per batch — what batched bilinear / attention need).
    if (x->shape.size() == 2) {
        const int64_t M = x->shape[0], N = x->shape[1];
        Var out = newNode({N, M}, {x}, x->requires_grad);
        for (int64_t i = 0; i < M; ++i)
            for (int64_t j = 0; j < N; ++j) out->data[j * M + i] = x->data[i * N + j];
        Node* op = out.get(); Var X = x;
        out->backward_fn = [op, X, M, N]() {
            if (!X->requires_grad) return;
            for (int64_t i = 0; i < M; ++i)
                for (int64_t j = 0; j < N; ++j) X->grad[i * N + j] += op->grad[j * M + i];
        };
        return out;
    }
    if (x->shape.size() == 3) {
        const int64_t B = x->shape[0], M = x->shape[1], N = x->shape[2];
        Var out = newNode({B, N, M}, {x}, x->requires_grad);
        for (int64_t b = 0; b < B; ++b)
            for (int64_t i = 0; i < M; ++i)
                for (int64_t j = 0; j < N; ++j)
                    out->data[(b * N + j) * M + i] = x->data[(b * M + i) * N + j];
        Node* op = out.get(); Var X = x;
        out->backward_fn = [op, X, B, M, N]() {
            if (!X->requires_grad) return;
            for (int64_t b = 0; b < B; ++b)
                for (int64_t i = 0; i < M; ++i)
                    for (int64_t j = 0; j < N; ++j)
                        X->grad[(b * M + i) * N + j] += op->grad[(b * N + j) * M + i];
        };
        return out;
    }
    throw std::runtime_error("transpose: x must be rank-2 [M,N] or rank-3 [B,M,N]");
}

Var concat(const Var& a, const Var& b, int axis) {
    if (a->shape.size() != 2 || b->shape.size() != 2) throw std::runtime_error("concat: rank-2 only");
    const int64_t Ma = a->shape[0], Na = a->shape[1], Mb = b->shape[0], Nb = b->shape[1];
    if (axis == 0) {
        if (Na != Nb) throw std::runtime_error("concat axis 0: col mismatch");
        Var out = newNode({Ma + Mb, Na}, {a, b}, anyReq({&a, &b}));
        std::copy(a->data.begin(), a->data.end(), out->data.begin());
        std::copy(b->data.begin(), b->data.end(), out->data.begin() + a->data.size());
        Node* op = out.get(); Var A = a, B = b;
        out->backward_fn = [op, A, B]() {
            if (A->requires_grad) for (size_t i = 0; i < A->grad.size(); ++i) A->grad[i] += op->grad[i];
            if (B->requires_grad) for (size_t i = 0; i < B->grad.size(); ++i) B->grad[i] += op->grad[A->grad.size() + i];
        };
        return out;
    } else {  // axis 1 (columns)
        if (Ma != Mb) throw std::runtime_error("concat axis 1: row mismatch");
        const int64_t M = Ma, N = Na + Nb;
        Var out = newNode({M, N}, {a, b}, anyReq({&a, &b}));
        for (int64_t i = 0; i < M; ++i) {
            for (int64_t j = 0; j < Na; ++j) out->data[i * N + j] = a->data[i * Na + j];
            for (int64_t j = 0; j < Nb; ++j) out->data[i * N + Na + j] = b->data[i * Nb + j];
        }
        Node* op = out.get(); Var A = a, B = b;
        out->backward_fn = [op, A, B, M, N, Na, Nb]() {
            for (int64_t i = 0; i < M; ++i) {
                if (A->requires_grad) for (int64_t j = 0; j < Na; ++j) A->grad[i * Na + j] += op->grad[i * N + j];
                if (B->requires_grad) for (int64_t j = 0; j < Nb; ++j) B->grad[i * Nb + j] += op->grad[i * N + Na + j];
            }
        };
        return out;
    }
}

// ── Vision: conv2d (im2col + GEMM), max_pool2d, reshape ──────────────────────
namespace {
// im2col for one image: input[Ci,H,W] → cols[Ci*Kh*Kw, Ho*Wo].
void im2col(const float* in, int Ci, int H, int W, int Kh, int Kw,
            int stride, int pad, int Ho, int Wo, float* cols) {
    const int K = Ci * Kh * Kw, P = Ho * Wo;
    for (int ci = 0; ci < Ci; ++ci)
        for (int kh = 0; kh < Kh; ++kh)
            for (int kw = 0; kw < Kw; ++kw) {
                const int row = (ci * Kh + kh) * Kw + kw;
                for (int ho = 0; ho < Ho; ++ho) {
                    const int h = ho * stride + kh - pad;
                    for (int wo = 0; wo < Wo; ++wo) {
                        const int w = wo * stride + kw - pad;
                        const bool in_b = (h >= 0 && h < H && w >= 0 && w < W);
                        cols[(int64_t)row * P + ho * Wo + wo] =
                            in_b ? in[((int64_t)ci * H + h) * W + w] : 0.0f;
                    }
                }
                (void)K;
            }
}
// col2im: scatter-add cols[Ci*Kh*Kw, Ho*Wo] back into dInput[Ci,H,W].
void col2im(const float* cols, int Ci, int H, int W, int Kh, int Kw,
            int stride, int pad, int Ho, int Wo, float* dIn) {
    const int P = Ho * Wo;
    for (int ci = 0; ci < Ci; ++ci)
        for (int kh = 0; kh < Kh; ++kh)
            for (int kw = 0; kw < Kw; ++kw) {
                const int row = (ci * Kh + kh) * Kw + kw;
                for (int ho = 0; ho < Ho; ++ho) {
                    const int h = ho * stride + kh - pad;
                    if (h < 0 || h >= H) continue;
                    for (int wo = 0; wo < Wo; ++wo) {
                        const int w = wo * stride + kw - pad;
                        if (w < 0 || w >= W) continue;
                        dIn[((int64_t)ci * H + h) * W + w] += cols[(int64_t)row * P + ho * Wo + wo];
                    }
                }
            }
}
}  // namespace

Var conv2d(const Var& input, const Var& weight, const Var& bias, int stride, int pad) {
    if (input->shape.size() != 4 || weight->shape.size() != 4)
        throw std::runtime_error("conv2d: input[N,Ci,H,W], weight[Co,Ci,Kh,Kw]");
    const int N = (int)input->shape[0], Ci = (int)input->shape[1];
    const int H = (int)input->shape[2], W = (int)input->shape[3];
    const int Co = (int)weight->shape[0], Kh = (int)weight->shape[2], Kw = (int)weight->shape[3];
    if ((int)weight->shape[1] != Ci) throw std::runtime_error("conv2d: channel mismatch");
    const bool hasBias = bias && bias->size() == Co;
    const int Ho = (H + 2 * pad - Kh) / stride + 1;
    const int Wo = (W + 2 * pad - Kw) / stride + 1;
    if (Ho <= 0 || Wo <= 0) throw std::runtime_error("conv2d: output size <= 0");
    const int K = Ci * Kh * Kw, P = Ho * Wo;

    std::vector<Var> parents = {input, weight};
    if (hasBias) parents.push_back(bias);
    Var out = newNode({N, Co, Ho, Wo}, parents,
                      anyReq({&input, &weight}) || (hasBias && bias->requires_grad));

    std::vector<float> cols((size_t)K * P);
    for (int n = 0; n < N; ++n) {
        im2col(input->data.data() + (int64_t)n * Ci * H * W, Ci, H, W, Kh, Kw, stride, pad, Ho, Wo, cols.data());
        // out[n][Co,P] = weight[Co,K] · cols[K,P]
        intree::gemm_f32_threaded(false, false, Co, P, K,
                                  weight->data.data(), cols.data(),
                                  out->data.data() + (int64_t)n * Co * P);
        if (hasBias)
            for (int co = 0; co < Co; ++co) {
                float* o = out->data.data() + ((int64_t)n * Co + co) * P;
                const float b = bias->data[co];
                for (int p = 0; p < P; ++p) o[p] += b;
            }
    }

    Node* op = out.get();
    Var In = input, Wt = weight, Bs = hasBias ? bias : Var{};
    out->backward_fn = [op, In, Wt, Bs, N, Ci, H, W, Co, Kh, Kw, stride, pad, Ho, Wo, K, P]() {
        std::vector<float> cols((size_t)K * P);
        for (int n = 0; n < N; ++n) {
            const float* dout = op->grad.data() + (int64_t)n * Co * P;   // [Co,P]
            im2col(In->data.data() + (int64_t)n * Ci * H * W, Ci, H, W, Kh, Kw, stride, pad, Ho, Wo, cols.data());
            if (Wt->requires_grad) {
                // dW[Co,K] += dout[Co,P] · colsᵀ[P,K]
                std::vector<float> dW((size_t)Co * K, 0.0f);
                intree::gemm_f32_threaded(false, true, Co, K, P, dout, cols.data(), dW.data());
                for (size_t i = 0; i < dW.size(); ++i) Wt->grad[i] += dW[i];
            }
            if (In->requires_grad) {
                // dcols[K,P] = Wtᵀ[K,Co] · dout[Co,P]; then col2im → dInput
                std::vector<float> dcols((size_t)K * P, 0.0f);
                intree::gemm_f32_threaded(true, false, K, P, Co, Wt->data.data(), dout, dcols.data());
                col2im(dcols.data(), Ci, H, W, Kh, Kw, stride, pad, Ho, Wo,
                       In->grad.data() + (int64_t)n * Ci * H * W);
            }
            if (Bs && Bs->requires_grad)
                for (int co = 0; co < Co; ++co) {
                    float s = 0.0f;
                    for (int p = 0; p < P; ++p) s += dout[(int64_t)co * P + p];
                    Bs->grad[co] += s;
                }
        }
    };
    return out;
}

Var max_pool2d(const Var& input, int kernel, int stride) {
    if (input->shape.size() != 4) throw std::runtime_error("max_pool2d: input[N,C,H,W]");
    const int N = (int)input->shape[0], C = (int)input->shape[1];
    const int H = (int)input->shape[2], W = (int)input->shape[3];
    const int Ho = (H - kernel) / stride + 1, Wo = (W - kernel) / stride + 1;
    if (Ho <= 0 || Wo <= 0) throw std::runtime_error("max_pool2d: output size <= 0");
    Var out = newNode({N, C, Ho, Wo}, {input}, input->requires_grad);
    auto argmax = std::make_shared<std::vector<int64_t>>((size_t)N * C * Ho * Wo);  // flat input index
    for (int n = 0; n < N; ++n)
        for (int c = 0; c < C; ++c) {
            const float* in = input->data.data() + ((int64_t)n * C + c) * H * W;
            for (int ho = 0; ho < Ho; ++ho)
                for (int wo = 0; wo < Wo; ++wo) {
                    float best = -1e30f; int64_t bi = 0;
                    for (int kh = 0; kh < kernel; ++kh)
                        for (int kw = 0; kw < kernel; ++kw) {
                            const int h = ho * stride + kh, w = wo * stride + kw;
                            const int64_t idx = (int64_t)h * W + w;
                            if (in[idx] > best) { best = in[idx]; bi = idx; }
                        }
                    const int64_t o = (((int64_t)n * C + c) * Ho + ho) * Wo + wo;
                    out->data[o] = best;
                    (*argmax)[o] = ((int64_t)n * C + c) * H * W + bi;   // flat input index
                }
        }
    Node* op = out.get(); Var In = input;
    out->backward_fn = [op, In, argmax]() {
        if (!In->requires_grad) return;
        for (size_t o = 0; o < argmax->size(); ++o) In->grad[(*argmax)[o]] += op->grad[o];
    };
    return out;
}

Var avg_pool2d(const Var& input, int kernel, int stride) {
    if (input->shape.size() != 4) throw std::runtime_error("avg_pool2d: input[N,C,H,W]");
    const int N = (int)input->shape[0], C = (int)input->shape[1];
    const int H = (int)input->shape[2], W = (int)input->shape[3];
    const int Ho = (H - kernel) / stride + 1, Wo = (W - kernel) / stride + 1;
    if (Ho <= 0 || Wo <= 0) throw std::runtime_error("avg_pool2d: output size <= 0");
    Var out = newNode({N, C, Ho, Wo}, {input}, input->requires_grad);
    const float invK = 1.0f / (float)(kernel * kernel);
    for (int n = 0; n < N; ++n)
        for (int c = 0; c < C; ++c) {
            const float* in = input->data.data() + ((int64_t)n * C + c) * H * W;
            float* o = out->data.data() + ((int64_t)n * C + c) * Ho * Wo;
            for (int ho = 0; ho < Ho; ++ho)
                for (int wo = 0; wo < Wo; ++wo) {
                    float s = 0.0f;
                    for (int kh = 0; kh < kernel; ++kh)
                        for (int kw = 0; kw < kernel; ++kw)
                            s += in[(int64_t)(ho * stride + kh) * W + (wo * stride + kw)];
                    o[ho * Wo + wo] = s * invK;
                }
        }
    Node* op = out.get(); Var In = input;
    out->backward_fn = [op, In, N, C, H, W, Ho, Wo, kernel, stride, invK]() {
        if (!In->requires_grad) return;
        for (int n = 0; n < N; ++n)
            for (int c = 0; c < C; ++c) {
                float* dIn = In->grad.data() + ((int64_t)n * C + c) * H * W;
                const float* dO = op->grad.data() + ((int64_t)n * C + c) * Ho * Wo;
                for (int ho = 0; ho < Ho; ++ho)
                    for (int wo = 0; wo < Wo; ++wo) {
                        const float g = dO[ho * Wo + wo] * invK;
                        for (int kh = 0; kh < kernel; ++kh)
                            for (int kw = 0; kw < kernel; ++kw)
                                dIn[(int64_t)(ho * stride + kh) * W + (wo * stride + kw)] += g;
                    }
            }
    };
    return out;
}

// Batch norm over [N,C,H,W], per channel. Training uses batch stats and updates
// the running buffers (EMA); eval uses the running buffers.
Var batch_norm2d(const Var& x, const Var& gamma, const Var& beta,
                 std::vector<float>& running_mean, std::vector<float>& running_var,
                 bool training, float momentum, float eps) {
    if (x->shape.size() != 4) throw std::runtime_error("batch_norm2d: x[N,C,H,W]");
    const int N = (int)x->shape[0], C = (int)x->shape[1];
    const int H = (int)x->shape[2], W = (int)x->shape[3];
    if ((int)gamma->shape[0] != C || (int)beta->shape[0] != C)
        throw std::runtime_error("batch_norm2d: gamma/beta must be [C]");
    if ((int)running_mean.size() != C) { running_mean.assign(C, 0.0f); running_var.assign(C, 1.0f); }
    const int64_t M = (int64_t)N * H * W;   // elements per channel

    Var out = newNode(x->shape, {x, gamma, beta}, anyReq({&x, &gamma, &beta}));
    auto inv = std::make_shared<std::vector<float>>(C);    // 1/√(var+eps) per channel
    auto xhat = std::make_shared<std::vector<float>>(x->data.size());

    for (int c = 0; c < C; ++c) {
        float mean, var;
        if (training) {
            double sum = 0.0;
            for (int n = 0; n < N; ++n) {
                const float* xc = x->data.data() + ((int64_t)n * C + c) * H * W;
                for (int64_t i = 0; i < (int64_t)H * W; ++i) sum += xc[i];
            }
            mean = (float)(sum / (double)M);
            double v = 0.0;
            for (int n = 0; n < N; ++n) {
                const float* xc = x->data.data() + ((int64_t)n * C + c) * H * W;
                for (int64_t i = 0; i < (int64_t)H * W; ++i) { double d = xc[i] - mean; v += d * d; }
            }
            var = (float)(v / (double)M);
            running_mean[c] = (1.0f - momentum) * running_mean[c] + momentum * mean;
            running_var[c]  = (1.0f - momentum) * running_var[c]  + momentum * var;
        } else {
            mean = running_mean[c]; var = running_var[c];
        }
        (*inv)[c] = 1.0f / std::sqrt(var + eps);
        for (int n = 0; n < N; ++n) {
            const float* xc = x->data.data() + ((int64_t)n * C + c) * H * W;
            float* oc = out->data.data() + ((int64_t)n * C + c) * H * W;
            for (int64_t i = 0; i < (int64_t)H * W; ++i) {
                const float xh = (xc[i] - mean) * (*inv)[c];
                (*xhat)[((int64_t)n * C + c) * H * W + i] = xh;
                oc[i] = gamma->data[c] * xh + beta->data[c];
            }
        }
    }

    Node* op = out.get(); Var X = x, G = gamma, B = beta;
    out->backward_fn = [op, X, G, B, inv, xhat, N, C, H, W, M, training]() {
        const int64_t HW = (int64_t)H * W;
        for (int c = 0; c < C; ++c) {
            // dGamma = Σ dy·xhat ; dBeta = Σ dy
            double dg = 0.0, db = 0.0;
            for (int n = 0; n < N; ++n) {
                const float* dy = op->grad.data() + ((int64_t)n * C + c) * HW;
                const float* xh = xhat->data() + ((int64_t)n * C + c) * HW;
                for (int64_t i = 0; i < HW; ++i) { dg += (double)dy[i] * xh[i]; db += dy[i]; }
            }
            if (G->requires_grad) G->grad[c] += (float)dg;
            if (B->requires_grad) B->grad[c] += (float)db;
            if (!X->requires_grad) continue;
            // dx = (gamma·inv/M)·(M·dy − Σdy − xhat·Σ(dy·xhat))   [batch stats]
            // In eval mode batch stats are constant ⇒ dx = gamma·inv·dy.
            const float gi = G->data[c] * (*inv)[c];
            if (!training) {
                for (int n = 0; n < N; ++n) {
                    const float* dy = op->grad.data() + ((int64_t)n * C + c) * HW;
                    float* dx = X->grad.data() + ((int64_t)n * C + c) * HW;
                    for (int64_t i = 0; i < HW; ++i) dx[i] += gi * dy[i];
                }
            } else {
                const float s = gi / (float)M;
                for (int n = 0; n < N; ++n) {
                    const float* dy = op->grad.data() + ((int64_t)n * C + c) * HW;
                    const float* xh = xhat->data() + ((int64_t)n * C + c) * HW;
                    float* dx = X->grad.data() + ((int64_t)n * C + c) * HW;
                    for (int64_t i = 0; i < HW; ++i)
                        dx[i] += s * ((float)M * dy[i] - (float)db - xh[i] * (float)dg);
                }
            }
        }
    };
    return out;
}

Var reshape(const Var& x, std::vector<int64_t> shape) {
    int64_t n = 1; for (int64_t d : shape) n *= d;
    if (n != x->size()) throw std::runtime_error("reshape: size mismatch");
    Var out = newNode(shape, {x}, x->requires_grad);
    out->data = x->data;                       // same values, new shape
    Node* op = out.get(); Var X = x;
    out->backward_fn = [op, X]() {
        if (!X->requires_grad) return;
        for (size_t i = 0; i < X->grad.size(); ++i) X->grad[i] += op->grad[i];
    };
    return out;
}

// ── Tensor/model parallelism: differentiable all-reduce ──────────────────────
namespace {
AllReduceHook g_all_reduce_hook = nullptr;   // injected by the runtime (cluster)
}
void set_all_reduce_hook(AllReduceHook fn) { g_all_reduce_hook = fn; }

Var all_reduce(const Var& x) {
    Var out = newNode(x->shape, {x}, x->requires_grad);
    out->data = x->data;
    if (g_all_reduce_hook) g_all_reduce_hook(out->data.data(), (int64_t)out->data.size());
    // else: world=1, identity.
    Node* op = out.get(); Var X = x;
    out->backward_fn = [op, X]() {
        if (!X->requires_grad) return;
        // d(Σ_r x_r)/dx_r = 1; the summed output's grad is replicated to each rank.
        for (size_t i = 0; i < X->grad.size(); ++i) X->grad[i] += op->grad[i];
    };
    return out;
}

// ── Reverse-mode engine ──────────────────────────────────────────────────────
namespace {
// Run backprop from `root` (its grad already seeded) in reverse-topo order.
// Traversal does not descend into `stops` and does not call their backward_fn —
// they are treated as the segment's leaves (gradients accumulate INTO them).
// This backs both the full backward() (empty stops) and checkpoint's bounded
// recompute (stops = the checkpointed segment's inputs).
void runBackward(Node* root, const std::unordered_set<Node*>& stops) {
    std::vector<Node*> order;
    std::unordered_set<Node*> visited;
    std::vector<std::pair<Node*, size_t>> stack;
    stack.push_back({root, 0});
    visited.insert(root);
    while (!stack.empty()) {
        auto& [node, idx] = stack.back();
        const bool isStop = (node != root) && stops.count(node);
        if (!isStop && idx < node->parents.size()) {
            Node* p = node->parents[idx].get();
            ++idx;
            if (p && visited.insert(p).second) stack.push_back({p, 0});
        } else {
            order.push_back(node);
            stack.pop_back();
        }
    }
    for (auto it = order.rbegin(); it != order.rend(); ++it)
        if (!stops.count(*it) && (*it)->backward_fn) (*it)->backward_fn();
}
}  // namespace

void backward(const Var& loss) {
    if (loss->size() != 1) throw std::runtime_error("backward: loss must be scalar");
    loss->grad.assign(1, 1.0f);
    runBackward(loss.get(), /*stops=*/{});
}

// ── Gradient checkpointing ───────────────────────────────────────────────────
// Run `fn(inputs)` but DROP the segment's intermediate activations after forward;
// recompute them in backward (trading compute for memory). Output matches
// fn(inputs) exactly; gradients are identical. The recompute backprops only
// within the segment, accumulating into the real `inputs`' grads.
Var checkpoint(const std::function<Var(const std::vector<Var>&)>& fn,
               const std::vector<Var>& inputs) {
    Var fwd = fn(inputs);                 // forward value; this tape is discarded below
    // The output must require grad so upstream ops fill its grad: the recompute
    // back-props into ALL leaves that require grad inside fn — including params
    // captured by fn that are not in `inputs` (each leaf still gates on its own
    // requires_grad, so non-grad leaves are unaffected).
    Var out = newNode(fwd->shape, inputs, /*requires_grad=*/true);
    out->data = fwd->data;                // keep ONLY the output activation
    // `fwd` (and the segment's intermediates) are released when this returns.

    Node* op = out.get();
    std::vector<Var> ins = inputs;
    auto fnCopy = fn;
    out->backward_fn = [op, fnCopy, ins]() {
        Var re = fnCopy(ins);             // recompute the segment (fresh tape)
        re->grad = op->grad;              // seed with the incoming gradient
        std::unordered_set<Node*> stops;
        for (auto& in : ins) stops.insert(in.get());
        runBackward(re.get(), stops);     // backprop within the segment → ins' grads
    };
    return out;
}

void zero_grad(const std::vector<Var>& params) {
    for (const auto& p : params) std::fill(p->grad.begin(), p->grad.end(), 0.0f);
}

}  // namespace autograd
}  // namespace xla
}  // namespace vgre
