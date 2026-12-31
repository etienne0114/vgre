// cuFFT execution: the transforms as cuFFT defines them.
//
//   X[k] = sum_j x[j] exp(-2 pi i j k / n)   forward (CUFFT_FORWARD, -1)
//   x[j] = sum_k X[k] exp(+2 pi i j k / n)   inverse (CUFFT_INVERSE, +1), not scaled by 1/n
//
// over rank 1 to 3 row-major dims n[0] (slowest) ... n[rank-1]. Real-to-complex transforms
// keep the n[rank-1]/2 + 1 non-redundant outputs of the last dim; complex-to-real ones read
// those and take the rest by Hermitian symmetry. Layouts are cuFFT's: the basic layout packs
// each side's dims (an in-place real-to-complex transform pads the real rows to
// 2 (n/2 + 1)), an advanced plan (inembed and onembed given) puts element idx of batch b at
// b * dist + stride * (row-major offset of idx in the embedding).
//
// Power-of-two lengths run an iterative radix-2 transform; any other length Bluestein's
// chirp-z through a power-of-two one. Twiddles are computed in double. half and bfloat16
// data are transformed in float, double data in double.

#include "vgre/core/device_residency.h"
#include "cufft_internal.h"
#include "vgre/common/openmp_helper.h"
#include "vgre/xla/half.h"

#ifdef VGRE_HAS_FFTW3
#include <fftw3.h>
#endif

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <memory>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

using namespace vgre_cufft;

namespace {

constexpr double PI = 3.14159265358979323846;

#ifdef VGRE_HAS_FFTW3
// FFTW's planner is not thread-safe; its new-array execute calls are.
std::mutex& fftwPlannerMutex() { static std::mutex m; return m; }
template <typename T> struct Fftw;
template <> struct Fftw<double> {
    using plan = fftw_plan;
    static plan make(int n, std::complex<double>* a, int sign) {
        auto* c = reinterpret_cast<fftw_complex*>(a);
        return fftw_plan_dft_1d(n, c, c, sign, FFTW_ESTIMATE | FFTW_UNALIGNED);
    }
    static void run(plan p, std::complex<double>* a) {
        auto* c = reinterpret_cast<fftw_complex*>(a);
        fftw_execute_dft(p, c, c);
    }
    static void destroy(plan p) { fftw_destroy_plan(p); }
};
template <> struct Fftw<float> {
    using plan = fftwf_plan;
    static plan make(int n, std::complex<float>* a, int sign) {
        auto* c = reinterpret_cast<fftwf_complex*>(a);
        return fftwf_plan_dft_1d(n, c, c, sign, FFTW_ESTIMATE | FFTW_UNALIGNED);
    }
    static void run(plan p, std::complex<float>* a) {
        auto* c = reinterpret_cast<fftwf_complex*>(a);
        fftwf_execute_dft(p, c, c);
    }
    static void destroy(plan p) { fftwf_destroy_plan(p); }
};
#endif

// ── 1-d transform of one length and sign ─────────────────────────────────────
// With FFTW (VGRE_HAS_FFTW3) an FFTW plan of the same sign and no scaling; otherwise the
// in-tree transforms below.
template <typename T>
class Fft1 {
public:
    using C = std::complex<T>;
    Fft1(int n, int sign) : n_(n), sign_(sign) {
        if (n_ <= 1) return;
#ifdef VGRE_HAS_FFTW3
        {
            std::vector<C> scratch(n_);
            std::lock_guard<std::mutex> lk(fftwPlannerMutex());
            fftw_ = Fftw<T>::make(n_, scratch.data(), sign_ < 0 ? FFTW_FORWARD : FFTW_BACKWARD);
            if (fftw_) return;
        }
#endif
        if (isPow2(n_)) {
            tw_.resize(n_ / 2);
            for (int j = 0; j < n_ / 2; ++j) {
                const double a = sign_ * 2.0 * PI * j / n_;
                tw_[j] = C(static_cast<T>(std::cos(a)), static_cast<T>(std::sin(a)));
            }
            rev_.resize(n_);
            int bits = 0;
            while ((1 << bits) < n_) ++bits;
            for (int i = 0; i < n_; ++i) {
                int r = 0;
                for (int b = 0; b < bits; ++b) r |= ((i >> b) & 1) << (bits - 1 - b);
                rev_[i] = r;
            }
            return;
        }
        // Bluestein: jk = (j^2 + k^2 - (k - j)^2) / 2, so with w[k] = exp(sign pi i k^2 / n)
        // X[k] = w[k] sum_j (x[j] w[j]) conj(w[k - j]): a convolution, done by FFTs of
        // length m >= 2n - 1.
        m_ = nextPow2(2 * n_ - 1);
        w_.resize(n_);
        for (int k = 0; k < n_; ++k) {
            const long long k2 = (static_cast<long long>(k) * k) % (2LL * n_);
            const double a = sign_ * PI * static_cast<double>(k2) / n_;
            w_[k] = C(static_cast<T>(std::cos(a)), static_cast<T>(std::sin(a)));
        }
        fwd_.reset(new Fft1<T>(m_, -1));
        inv_.reset(new Fft1<T>(m_, +1));
        bh_.assign(m_, C(0, 0));
        bh_[0] = std::conj(w_[0]);
        for (int k = 1; k < n_; ++k) bh_[k] = bh_[m_ - k] = std::conj(w_[k]);
        fwd_->run(bh_.data());
    }
    Fft1(const Fft1&) = delete;
    Fft1& operator=(const Fft1&) = delete;
    ~Fft1() {
#ifdef VGRE_HAS_FFTW3
        if (fftw_) {
            std::lock_guard<std::mutex> lk(fftwPlannerMutex());
            Fftw<T>::destroy(fftw_);
        }
#endif
    }
    // In place.
    void run(C* a) const {
        if (n_ <= 1) return;
#ifdef VGRE_HAS_FFTW3
        if (fftw_) { Fftw<T>::run(fftw_, a); return; }
#endif
        if (!m_) {
            for (int i = 0; i < n_; ++i)
                if (i < rev_[i]) std::swap(a[i], a[rev_[i]]);
            for (int len = 2; len <= n_; len <<= 1) {
                const int half = len >> 1, step = n_ / len;
                for (int i = 0; i < n_; i += len)
                    for (int j = 0; j < half; ++j) {
                        const C u = a[i + j], v = a[i + j + half] * tw_[j * step];
                        a[i + j] = u + v;
                        a[i + j + half] = u - v;
                    }
            }
            return;
        }
        std::vector<C> t(m_, C(0, 0));
        for (int k = 0; k < n_; ++k) t[k] = a[k] * w_[k];
        fwd_->run(t.data());
        for (int k = 0; k < m_; ++k) t[k] *= bh_[k];
        inv_->run(t.data());
        const T inv = static_cast<T>(1.0 / m_);
        for (int k = 0; k < n_; ++k) a[k] = t[k] * w_[k] * inv;
    }

private:
    int n_, sign_, m_ = 0;
    std::vector<C> tw_, w_, bh_;
    std::vector<int> rev_;
    std::unique_ptr<Fft1<T>> fwd_, inv_;
#ifdef VGRE_HAS_FFTW3
    typename Fftw<T>::plan fftw_ = nullptr;
#endif
};

// In place over every dim of a row-major array.
template <typename T>
void fftNd(std::complex<T>* a, const int* n, int rank, int sign, int threads) {
    (void)threads;
    int64_t total = 1;
    for (int d = 0; d < rank; ++d) total *= n[d];
    int64_t inner = total;
    for (int d = 0; d < rank; ++d) {
        const int len = n[d];
        inner /= len;
        if (len <= 1) continue;
        const Fft1<T> f(len, sign);
        const int64_t outer = total / (static_cast<int64_t>(len) * inner);
        const int64_t lines = outer * inner;
        #ifdef _OPENMP
        #pragma omp parallel for schedule(static) num_threads(threads) if (lines > 8 && total > 4096)
        #endif
        for (int64_t l = 0; l < lines; ++l) {
            const int64_t o = l / inner, i = l % inner;
            std::complex<T>* base = a + o * len * inner + i;
            if (inner == 1) { f.run(base); continue; }
            std::vector<std::complex<T>> line(len);
            for (int k = 0; k < len; ++k) line[k] = base[k * inner];
            f.run(line.data());
            for (int k = 0; k < len; ++k) base[k * inner] = line[k];
        }
    }
}

// ── Element storage ──────────────────────────────────────────────────────────
enum class Store { F32, F64, F16, BF16 };

inline double loadReal(Store s, const void* p, int64_t i) {
    switch (s) {
    case Store::F32: return static_cast<const float*>(p)[i];
    case Store::F64: return static_cast<const double*>(p)[i];
    case Store::F16: return vgre::xla::f16_to_f32(static_cast<const uint16_t*>(p)[i]);
    case Store::BF16: return vgre::xla::bf16_to_f32(static_cast<const uint16_t*>(p)[i]);
    }
    return 0;
}
inline void storeReal(Store s, void* p, int64_t i, double v) {
    switch (s) {
    case Store::F32: static_cast<float*>(p)[i] = static_cast<float>(v); break;
    case Store::F64: static_cast<double*>(p)[i] = v; break;
    case Store::F16: static_cast<uint16_t*>(p)[i] = vgre::xla::f32_to_f16(static_cast<float>(v)); break;
    case Store::BF16: static_cast<uint16_t*>(p)[i] = vgre::xla::f32_to_bf16(static_cast<float>(v)); break;
    }
}
// complex element i: reals 2i and 2i + 1
template <typename T>
inline std::complex<T> loadCplx(Store s, const void* p, int64_t i) {
    return {static_cast<T>(loadReal(s, p, 2 * i)), static_cast<T>(loadReal(s, p, 2 * i + 1))};
}
template <typename T>
inline void storeCplx(Store s, void* p, int64_t i, std::complex<T> v) {
    storeReal(s, p, 2 * i, v.real());
    storeReal(s, p, 2 * i + 1, v.imag());
}

enum class Kind { C2C, R2C, C2R };

// One side's layout: element offset of (batch b, multi-index idx).
struct Layout {
    int rank;
    int64_t dist, stride;
    int64_t embed[3];   // row-major extents (embed[0] unused)
    int64_t at(int b, const int* idx) const {
        int64_t o = idx[0];
        for (int d = 1; d < rank; ++d) o = o * embed[d] + idx[d];
        return b * dist + o * stride;
    }
};

// side dims: the complex side of a real transform has n/2 + 1 in its last dim
inline Layout basicLayout(int rank, const int* dims, int lastPadded) {
    Layout l{rank, 1, 1, {1, 1, 1}};
    for (int d = 0; d < rank; ++d) l.embed[d] = dims[d];
    if (lastPadded) l.embed[rank - 1] = lastPadded;
    for (int d = 0; d < rank; ++d) l.dist *= l.embed[d];
    return l;
}

template <typename T>
cufftResult_t execute(const CufftPlan& p, const void* in, void* out, int sign, Kind kind, Store st) {
    if (!in || !out) return CUFFT_INVALID_VALUE;
    const int rank = p.rank;
    if (rank < 1 || rank > 3) return CUFFT_INVALID_PLAN;
    const int n[3] = {p.nx, p.ny, p.nz};
    int nc[3] = {n[0], n[1], n[2]};
    if (kind != Kind::C2C) nc[rank - 1] = n[rank - 1] / 2 + 1;
    const int* inDims = kind == Kind::C2R ? nc : n;
    const int* outDims = kind == Kind::R2C ? nc : n;
    Layout li, lo;
    if (p.advanced) {
        li = {rank, p.idist, p.istride, {1, 1, 1}};
        lo = {rank, p.odist, p.ostride, {1, 1, 1}};
        for (int d = 0; d < rank; ++d) { li.embed[d] = p.inembed[d]; lo.embed[d] = p.onembed[d]; }
    } else {
        // in place, the real side's rows are padded to the complex side's length
        const bool inPlace = in == out && kind != Kind::C2C;
        const int pad = 2 * (n[rank - 1] / 2 + 1);
        li = basicLayout(rank, inDims, inPlace && kind == Kind::R2C ? pad : 0);
        lo = basicLayout(rank, outDims, inPlace && kind == Kind::C2R ? pad : 0);
    }
    int threads = 1;
#ifdef _OPENMP
    threads = omp_get_max_threads();
    if (p.maxHostThreads > 0 && p.maxHostThreads < threads) threads = static_cast<int>(p.maxHostThreads);
#endif
    int64_t total = 1;
    for (int d = 0; d < rank; ++d) total *= n[d];
    std::vector<std::complex<T>> a(static_cast<size_t>(total));
    int idx[3];
    auto forEach = [&](const int* dims, auto&& fn) {   // row-major over dims
        idx[0] = idx[1] = idx[2] = 0;
        int64_t e = 0;
        for (;;) {
            fn(e);
            ++e;
            int d = rank - 1;
            while (d >= 0 && ++idx[d] == dims[d]) idx[d--] = 0;
            if (d < 0) break;
        }
    };
    auto flat = [&](const int* k) {
        int64_t o = k[0];
        for (int d = 1; d < rank; ++d) o = o * n[d] + k[d];
        return o;
    };
    for (int b = 0; b < p.batch; ++b) {
        if (kind == Kind::C2R) {
            std::fill(a.begin(), a.end(), std::complex<T>(0, 0));
            std::vector<char> have(static_cast<size_t>(total), 0);
            forEach(nc, [&](int64_t) {
                const int64_t f = flat(idx);
                a[f] = loadCplx<T>(st, in, li.at(b, idx));
                have[f] = 1;
            });
            // the rest by Hermitian symmetry: X[k] = conj(X[-k mod n])
            forEach(n, [&](int64_t e) {
                if (have[e]) return;
                int m[3];
                for (int d = 0; d < rank; ++d) m[d] = (n[d] - idx[d]) % n[d];
                a[e] = std::conj(a[flat(m)]);
            });
        } else if (kind == Kind::R2C) {
            forEach(n, [&](int64_t e) { a[e] = std::complex<T>(static_cast<T>(loadReal(st, in, li.at(b, idx))), 0); });
        } else {
            forEach(n, [&](int64_t e) { a[e] = loadCplx<T>(st, in, li.at(b, idx)); });
        }
        fftNd(a.data(), n, rank, sign, threads);
        if (kind == Kind::C2R)
            forEach(n, [&](int64_t e) { storeReal(st, out, lo.at(b, idx), a[e].real()); });
        else if (kind == Kind::R2C)
            forEach(nc, [&](int64_t) { storeCplx(st, out, lo.at(b, idx), a[flat(idx)]); });
        else
            forEach(n, [&](int64_t e) { storeCplx(st, out, lo.at(b, idx), a[e]); });
    }
    return CUFFT_SUCCESS;
}

// The transform a plan of `type` runs.
cufftResult_t dispatch(const CufftPlan& p, const void* in, void* out, int direction) {
    switch (p.type) {
    case CUFFT_C2C: case CUFFT_Z2Z: case CUFFT_C16C: case CUFFT_C16BFC:
        if (!isValidDirection(direction)) return CUFFT_INVALID_VALUE;
        break;
    default: break;
    }
    switch (p.type) {
    case CUFFT_C2C: return execute<float>(p, in, out, direction, Kind::C2C, Store::F32);
    case CUFFT_Z2Z: return execute<double>(p, in, out, direction, Kind::C2C, Store::F64);
    case CUFFT_R2C: return execute<float>(p, in, out, CUFFT_FORWARD, Kind::R2C, Store::F32);
    case CUFFT_D2Z: return execute<double>(p, in, out, CUFFT_FORWARD, Kind::R2C, Store::F64);
    case CUFFT_C2R: return execute<float>(p, in, out, CUFFT_INVERSE, Kind::C2R, Store::F32);
    case CUFFT_Z2D: return execute<double>(p, in, out, CUFFT_INVERSE, Kind::C2R, Store::F64);
    case CUFFT_C16C: return execute<float>(p, in, out, direction, Kind::C2C, Store::F16);
    case CUFFT_R16C: return execute<float>(p, in, out, CUFFT_FORWARD, Kind::R2C, Store::F16);
    case CUFFT_C16R: return execute<float>(p, in, out, CUFFT_INVERSE, Kind::C2R, Store::F16);
    case CUFFT_C16BFC: return execute<float>(p, in, out, direction, Kind::C2C, Store::BF16);
    case CUFFT_R16BFC: return execute<float>(p, in, out, CUFFT_FORWARD, Kind::R2C, Store::BF16);
    case CUFFT_C16BFR: return execute<float>(p, in, out, CUFFT_INVERSE, Kind::C2R, Store::BF16);
    default: return CUFFT_INVALID_TYPE;
    }
}

// An exec call: the plan must be of type `want` (any type for cufftXtExec, want < 0). On a
// multi-GPU plan the data pointers are cudaLibXtDesc descriptors, as in cuFFT.
cufftResult_t run(cufftHandle plan, void* in, void* out, int direction, int want) {
    CufftPlan p;
    if (!lookupPlan(plan, p) || p.rank == 0) return CUFFT_INVALID_PLAN;
    if (want >= 0 && want != p.type) return CUFFT_INVALID_TYPE;
    if (p.type == CUFFT_DCT2 || p.type == CUFFT_DCT3) return CUFFT_INVALID_TYPE;
    if (!p.gpus.empty()) {
        auto* din = static_cast<cudaLibXtDesc*>(in);
        auto* dout = static_cast<cudaLibXtDesc*>(out);
        VGRE_XT_OPERANDS(vgre_xt::desc(din), vgre_xt::desc(dout));   // the GPUs' data, not the descriptors
        return runDescriptors(p, din, dout, direction);
    }
    return dispatch(p, in, out, direction);
}

// ── DCT-II / DCT-III (VGRE extension) through a 2N-point transform ───────────
// DCT-II:  X[k] = sum_n x[n] cos(pi (2n + 1) k / 2N)
//          = Re(Y[k] exp(-i pi k / 2N)) / 2, Y the forward transform of x's even extension
// DCT-III: x[n] = X[0] / 2 + sum_{k>0} X[k] cos(pi (2n + 1) k / 2N)
//          = Re(y[n]) / 2, y the (unscaled) inverse transform of V, V[k] = X[k] exp(i pi k / 2N)
//          with V[2N - k] = conj(V[k]) and V[N] = 0; DCT-III(DCT-II(x)) = (N / 2) x
template <typename T>
void dct2_1d(const T* in, T* out, int N) {
    const int M = 2 * N;
    std::vector<std::complex<T>> y(M);
    for (int n = 0; n < N; ++n) y[n] = y[M - 1 - n] = std::complex<T>(in[n], 0);
    Fft1<T>(M, -1).run(y.data());
    for (int k = 0; k < N; ++k) {
        const double a = -PI * k / M;
        out[k] = static_cast<T>((y[k] * std::complex<T>(static_cast<T>(std::cos(a)), static_cast<T>(std::sin(a)))).real() / 2);
    }
}
template <typename T>
void dct3_1d(const T* in, T* out, int N) {
    const int M = 2 * N;
    std::vector<std::complex<T>> v(M, std::complex<T>(0, 0));
    v[0] = std::complex<T>(in[0], 0);
    for (int k = 1; k < N; ++k) {
        const double a = PI * k / M;
        v[k] = std::complex<T>(in[k], 0) * std::complex<T>(static_cast<T>(std::cos(a)), static_cast<T>(std::sin(a)));
        v[M - k] = std::conj(v[k]);
    }
    Fft1<T>(M, +1).run(v.data());
    for (int n = 0; n < N; ++n) out[n] = v[n].real() / 2;
}

}  // namespace

namespace vgre_cufft {
cufftResult_t runPlan(const CufftPlan& p, const void* in, void* out, int direction) {
    return dispatch(p, in, out, direction);
}
}  // namespace vgre_cufft

// ── Public execution entry points ────────────────────────────────────────────

extern "C" {

cufftResult_t cufftExecC2C(cufftHandle plan, void *idata, void *odata, int direction) {
  VGRE_LIBRARY_CALL(vgre_fft::streamOf(plan), CUFFT_INTERNAL_ERROR, cufftExecC2C, plan, idata, odata, direction);
  VGRE_HOST_ARGS(idata, odata);
    return run(plan, idata, odata, direction, CUFFT_C2C);
}

cufftResult_t cufftExecZ2Z(cufftHandle plan, void *idata, void *odata, int direction) {
  VGRE_LIBRARY_CALL(vgre_fft::streamOf(plan), CUFFT_INTERNAL_ERROR, cufftExecZ2Z, plan, idata, odata, direction);
  VGRE_HOST_ARGS(idata, odata);
    return run(plan, idata, odata, direction, CUFFT_Z2Z);
}

cufftResult_t cufftExecR2C(cufftHandle plan, void *idata, void *odata) {
  VGRE_LIBRARY_CALL(vgre_fft::streamOf(plan), CUFFT_INTERNAL_ERROR, cufftExecR2C, plan, idata, odata);
  VGRE_HOST_ARGS(idata, odata);
    return run(plan, idata, odata, CUFFT_FORWARD, CUFFT_R2C);
}

cufftResult_t cufftExecC2R(cufftHandle plan, void *idata, void *odata) {
  VGRE_LIBRARY_CALL(vgre_fft::streamOf(plan), CUFFT_INTERNAL_ERROR, cufftExecC2R, plan, idata, odata);
  VGRE_HOST_ARGS(idata, odata);
    return run(plan, idata, odata, CUFFT_INVERSE, CUFFT_C2R);
}

cufftResult_t cufftExecD2Z(cufftHandle plan, void *idata, void *odata) {
  VGRE_LIBRARY_CALL(vgre_fft::streamOf(plan), CUFFT_INTERNAL_ERROR, cufftExecD2Z, plan, idata, odata);
  VGRE_HOST_ARGS(idata, odata);
    return run(plan, idata, odata, CUFFT_FORWARD, CUFFT_D2Z);
}

cufftResult_t cufftExecZ2D(cufftHandle plan, void *idata, void *odata) {
  VGRE_LIBRARY_CALL(vgre_fft::streamOf(plan), CUFFT_INTERNAL_ERROR, cufftExecZ2D, plan, idata, odata);
  VGRE_HOST_ARGS(idata, odata);
    return run(plan, idata, odata, CUFFT_INVERSE, CUFFT_Z2D);
}

cufftResult_t cufftExecR16C(cufftHandle plan, void *idata, void *odata) {
  VGRE_LIBRARY_CALL(vgre_fft::streamOf(plan), CUFFT_INTERNAL_ERROR, cufftExecR16C, plan, idata, odata);
  VGRE_HOST_ARGS(idata, odata);
    return run(plan, idata, odata, CUFFT_FORWARD, CUFFT_R16C);
}

cufftResult_t cufftExecC16R(cufftHandle plan, void *idata, void *odata) {
  VGRE_LIBRARY_CALL(vgre_fft::streamOf(plan), CUFFT_INTERNAL_ERROR, cufftExecC16R, plan, idata, odata);
  VGRE_HOST_ARGS(idata, odata);
    return run(plan, idata, odata, CUFFT_INVERSE, CUFFT_C16R);
}

cufftResult_t cufftExecC16C(cufftHandle plan, void *idata, void *odata, int direction) {
  VGRE_LIBRARY_CALL(vgre_fft::streamOf(plan), CUFFT_INTERNAL_ERROR, cufftExecC16C, plan, idata, odata, direction);
  VGRE_HOST_ARGS(idata, odata);
    return run(plan, idata, odata, direction, CUFFT_C16C);
}

cufftResult_t cufftExecC16BFC(cufftHandle plan, void *idata, void *odata, int direction) {
  VGRE_LIBRARY_CALL(vgre_fft::streamOf(plan), CUFFT_INTERNAL_ERROR, cufftExecC16BFC, plan, idata, odata, direction);
  VGRE_HOST_ARGS(idata, odata);
    return run(plan, idata, odata, direction, CUFFT_C16BFC);
}

cufftResult_t cufftXtExec(cufftHandle plan, void *input, void *output, int direction) {
  VGRE_LIBRARY_CALL(vgre_fft::streamOf(plan), CUFFT_INTERNAL_ERROR, cufftXtExec, plan, input, output, direction);
  VGRE_HOST_ARGS(input, output);
    return run(plan, input, output, direction, -1);
}

cufftResult_t cufftExecDCT2(cufftHandle plan, float *idata, float *odata) {
  VGRE_LIBRARY_CALL(vgre_fft::streamOf(plan), CUFFT_INTERNAL_ERROR, cufftExecDCT2, plan, idata, odata);
  VGRE_HOST_ARGS(idata, odata);
    CufftPlan p;
    if (!lookupPlan(plan, p)) return CUFFT_INVALID_PLAN;
    if (p.type != CUFFT_DCT2) return CUFFT_INVALID_TYPE;
    if (!idata || !odata) return CUFFT_INVALID_VALUE;
    if (p.rank != 1) return CUFFT_INVALID_PLAN;
    for (int b = 0; b < p.batch; ++b) dct2_1d<float>(idata + b * p.nx, odata + b * p.nx, p.nx);
    return CUFFT_SUCCESS;
}

cufftResult_t cufftExecDCT3(cufftHandle plan, float *idata, float *odata) {
  VGRE_LIBRARY_CALL(vgre_fft::streamOf(plan), CUFFT_INTERNAL_ERROR, cufftExecDCT3, plan, idata, odata);
  VGRE_HOST_ARGS(idata, odata);
    CufftPlan p;
    if (!lookupPlan(plan, p)) return CUFFT_INVALID_PLAN;
    if (p.type != CUFFT_DCT3) return CUFFT_INVALID_TYPE;
    if (!idata || !odata) return CUFFT_INVALID_VALUE;
    if (p.rank != 1) return CUFFT_INVALID_PLAN;
    for (int b = 0; b < p.batch; ++b) dct3_1d<float>(idata + b * p.nx, odata + b * p.nx, p.nx);
    return CUFFT_SUCCESS;
}

} // extern "C"
