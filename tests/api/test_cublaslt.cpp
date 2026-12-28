// cuBLASLt against the definitions of the cuBLAS documentation's cuBLASLt chapter, with an
// independent double / complex<double> reference: every element type the matmul takes
// (float, double, half, bfloat16, int8 -> int32, complex interleaved and planar, FP8 E4M3 /
// E5M2, FP4 E2M1), every compute type's accumulation (half accumulation, the FAST_TF32 input
// rounding), the orders COL / ROW / COL32 / COL32_2R_4R4, strided and pointer-array batches,
// C separate from D and broadcast, the epilogues and their gradients, the pointer modes, the
// FP8 tensorwide scales and amax, the 16 / 32-element block scales in the 128x4-tiled layout
// with the output-scale quantization of D, the SYRK fill mode, the matrix transform, the
// algorithm, preference, heuristic, logger and attribute calls with NVIDIA's status rules, and
// the operands the call syncs for a GPU tier.
#undef NDEBUG
#include "vgre/api/cublaslt_shim.h"
#include "vgre/core/device_residency.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace {

int g_checks = 0, g_fail = 0;
#define CHECK(c, msg)                                                                       \
    do {                                                                                    \
        ++g_checks;                                                                         \
        if (!(c)) {                                                                         \
            ++g_fail;                                                                       \
            std::fprintf(stderr, "[FAIL] %s:%d %s\n", __FILE__, __LINE__, std::string(msg).c_str()); \
        }                                                                                   \
    } while (0)
#define OK(call) CHECK((call) == CUBLAS_STATUS_SUCCESS, #call)

using cd = std::complex<double>;
std::mt19937 rng(12345);
double pick(std::initializer_list<double> v) { return *(v.begin() + rng() % v.size()); }

// ── the test's own codecs ─────────────────────────────────────────────────────
double halfDecode(uint16_t h) {
    const int e = (h >> 10) & 31, m = h & 1023;
    double v = e == 0 ? std::ldexp(m, -24) : e == 31 ? (m ? NAN : INFINITY) : std::ldexp(1024 + m, e - 25);
    return (h & 0x8000) ? -v : v;
}
uint16_t halfExact(double x) {   // x must be representable
    for (uint32_t c = 0; c < 0x7C00; ++c)
        if (halfDecode(static_cast<uint16_t>(c)) == std::fabs(x)) return static_cast<uint16_t>(c | (x < 0 ? 0x8000 : 0));
    std::abort();
}
double bf16Decode(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
uint16_t bf16Exact(double x) {
    const float f = static_cast<float>(x);
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return static_cast<uint16_t>(u >> 16);
}
// the small formats: decoded by their fields, encoded by the nearest code (ties: even code)
double smallDecode(int expBits, int manBits, bool ieeeTop, uint32_t c) {
    const int bits = 1 + expBits + manBits, bias = (1 << (expBits - 1)) - 1;
    const bool neg = (c >> (bits - 1)) & 1;
    const int e = static_cast<int>((c >> manBits) & ((1u << expBits) - 1)), m = static_cast<int>(c & ((1u << manBits) - 1));
    double v;
    if (ieeeTop && e == (1 << expBits) - 1) v = m ? NAN : INFINITY;
    else if (!ieeeTop && bits == 8 && e == 15 && m == 7) v = NAN;
    else if (e == 0) v = std::ldexp(m, 1 - bias - manBits);
    else v = std::ldexp((1 << manBits) + m, e - bias - manBits);
    return neg ? -v : v;
}
double e4m3(uint32_t c) { return smallDecode(4, 3, false, c); }
double e5m2(uint32_t c) { return smallDecode(5, 2, true, c); }
double e2m1(uint32_t c) { return smallDecode(2, 1, false, c); }
uint32_t nearest(double (*dec)(uint32_t), int bits, double x) {
    const uint32_t sign = x < 0 ? 1u << (bits - 1) : 0;
    const double a = std::fabs(x);
    uint32_t best = 0;
    double bestErr = INFINITY;
    for (uint32_t c = 0; c < (1u << (bits - 1)); ++c) {
        const double v = dec(c);
        if (!std::isfinite(v)) continue;
        const double err = std::fabs(a - v);
        if (err < bestErr || (err == bestErr && !(c & 1))) { bestErr = err; best = c; }
    }
    return best | sign;
}

// a host matrix with its own addressing
struct HM {
    cudaDataType t;
    int64_t r, c, ld;
    int order = CUBLASLT_ORDER_COL;
    int64_t planeOffset = 0;   // bytes, planar complex
    std::vector<uint8_t> buf;
    HM(cudaDataType type, int64_t rows, int64_t cols, int64_t ldim, int ord = CUBLASLT_ORDER_COL, size_t extra = 0)
        : t(type), r(rows), c(cols), ld(ldim), order(ord) {
        buf.assign(bytes() + extra + 64, 0);
    }
    bool cx() const { return t == CUDA_C_32F || t == CUDA_C_64F || t == CUDA_C_16F; }
    int subBits() const {
        switch (t) {
        case CUDA_R_64F: case CUDA_C_64F: return 64;
        case CUDA_R_32F: case CUDA_C_32F: case CUDA_R_32I: return 32;
        case CUDA_R_16F: case CUDA_C_16F: case CUDA_R_16BF: return 16;
        case CUDA_R_4F_E2M1: return 4;
        default: return 8;
        }
    }
    int64_t elems() const {
        if (order == CUBLASLT_ORDER_ROW) return r * ld;
        if (order == CUBLASLT_ORDER_COL) return c * ld;
        return (c + 31) / 32 * ld;
    }
    size_t bytes() const { return static_cast<size_t>(elems() * (cx() && !planeOffset ? 2 : 1) * subBits() / 8 + 8); }
    int64_t off(int64_t i, int64_t j) const {
        switch (order) {
        case CUBLASLT_ORDER_ROW: return i * ld + j;
        case CUBLASLT_ORDER_COL32: return (j / 32) * ld + i * 32 + j % 32;
        case CUBLASLT_ORDER_COL32_2R_4R4: {
            // rows in tiles of 32; within a tile, row r sits at position (r%2) + 2*((r/8)%4) + 8*((r%8)/2)
            const int64_t t32 = i / 32, rr = i % 32;
            const int64_t pos = (rr % 2) + 2 * ((rr / 8) % 4) + 8 * ((rr % 8) / 2);
            return (j / 32) * ld + t32 * 32 * 32 + pos * 32 + j % 32;
        }
        default: return i + j * ld;
        }
    }
    double sub(int64_t idx) const {
        const uint8_t* p = buf.data();
        switch (t) {
        case CUDA_R_64F: case CUDA_C_64F: { double v; std::memcpy(&v, p + idx * 8, 8); return v; }
        case CUDA_R_32F: case CUDA_C_32F: { float v; std::memcpy(&v, p + idx * 4, 4); return v; }
        case CUDA_R_32I: { int32_t v; std::memcpy(&v, p + idx * 4, 4); return v; }
        case CUDA_R_16F: case CUDA_C_16F: { uint16_t v; std::memcpy(&v, p + idx * 2, 2); return halfDecode(v); }
        case CUDA_R_16BF: { uint16_t v; std::memcpy(&v, p + idx * 2, 2); return bf16Decode(v); }
        case CUDA_R_8I: return static_cast<int8_t>(p[idx]);
        case CUDA_R_8F_E4M3: return e4m3(p[idx]);
        case CUDA_R_8F_E5M2: return e5m2(p[idx]);
        case CUDA_R_4F_E2M1: return e2m1((p[idx / 2] >> ((idx % 2) * 4)) & 15);
        default: std::abort();
        }
    }
    void setSub(int64_t idx, double v) {   // exact values
        uint8_t* p = buf.data();
        switch (t) {
        case CUDA_R_64F: case CUDA_C_64F: std::memcpy(p + idx * 8, &v, 8); return;
        case CUDA_R_32F: case CUDA_C_32F: { const float f = static_cast<float>(v); std::memcpy(p + idx * 4, &f, 4); return; }
        case CUDA_R_32I: { const int32_t i = static_cast<int32_t>(v); std::memcpy(p + idx * 4, &i, 4); return; }
        case CUDA_R_16F: case CUDA_C_16F: { const uint16_t h = halfExact(v); std::memcpy(p + idx * 2, &h, 2); return; }
        case CUDA_R_16BF: { const uint16_t h = bf16Exact(v); std::memcpy(p + idx * 2, &h, 2); return; }
        case CUDA_R_8I: p[idx] = static_cast<uint8_t>(static_cast<int8_t>(v)); return;
        case CUDA_R_8F_E4M3: p[idx] = static_cast<uint8_t>(nearest(e4m3, 8, v)); return;
        case CUDA_R_8F_E5M2: p[idx] = static_cast<uint8_t>(nearest(e5m2, 8, v)); return;
        case CUDA_R_4F_E2M1: {
            const uint8_t n = static_cast<uint8_t>(nearest(e2m1, 4, v));
            uint8_t& b = p[idx / 2];
            b = (idx % 2) ? static_cast<uint8_t>((b & 15) | (n << 4)) : static_cast<uint8_t>((b & 0xF0) | n);
            return;
        }
        default: std::abort();
        }
    }
    cd get(int64_t i, int64_t j) const {
        const int64_t o = off(i, j);
        if (!cx()) return sub(o);
        if (planeOffset) return {sub(o), sub(o + planeOffset * 8 / subBits())};
        return {sub(2 * o), sub(2 * o + 1)};
    }
    void set(int64_t i, int64_t j, cd v) {
        const int64_t o = off(i, j);
        if (!cx()) { setSub(o, v.real()); return; }
        if (planeOffset) { setSub(o, v.real()); setSub(o + planeOffset * 8 / subBits(), v.imag()); return; }
        setSub(2 * o, v.real());
        setSub(2 * o + 1, v.imag());
    }
    void fill(std::initializer_list<double> vals) {
        for (int64_t j = 0; j < c; ++j)
            for (int64_t i = 0; i < r; ++i) set(i, j, cx() ? cd(pick(vals), pick(vals)) : cd(pick(vals), 0));
    }
    void* p() { return buf.data(); }
};

struct Lay {
    cublasLtMatrixLayout_t h = nullptr;
    explicit Lay(const HM& m) {
        OK(cublasLtMatrixLayoutCreate(&h, m.t, static_cast<uint64_t>(m.r), static_cast<uint64_t>(m.c), m.ld));
        if (m.order != CUBLASLT_ORDER_COL) set<int32_t>(CUBLASLT_MATRIX_LAYOUT_ORDER, m.order);
        if (m.planeOffset) set<int64_t>(CUBLASLT_MATRIX_LAYOUT_PLANE_OFFSET, m.planeOffset);
    }
    Lay(cudaDataType t, uint64_t r, uint64_t c, int64_t ld) { OK(cublasLtMatrixLayoutCreate(&h, t, r, c, ld)); }
    ~Lay() { cublasLtMatrixLayoutDestroy(h); }
    template <class T> void set(cublasLtMatrixLayoutAttribute_t a, T v) { OK(cublasLtMatrixLayoutSetAttribute(h, a, &v, sizeof v)); }
};
struct Desc {
    cublasLtMatmulDesc_t h = nullptr;
    Desc(cublasComputeType_t ct, cudaDataType st) { OK(cublasLtMatmulDescCreate(&h, ct, st)); }
    ~Desc() { cublasLtMatmulDescDestroy(h); }
    template <class T> void set(cublasLtMatmulDescAttributes_t a, T v) { OK(cublasLtMatmulDescSetAttribute(h, a, &v, sizeof v)); }
    void trans(int ta, int tb) {
        set<int32_t>(CUBLASLT_MATMUL_DESC_TRANSA, ta);
        set<int32_t>(CUBLASLT_MATMUL_DESC_TRANSB, tb);
    }
    void epilogue(uint32_t e) { set<uint32_t>(CUBLASLT_MATMUL_DESC_EPILOGUE, e); }
    void ptr(cublasLtMatmulDescAttributes_t a, const void* p) { set<const void*>(a, p); }
};

cublasLtHandle_t H = nullptr;

cublasStatus_t mm(Desc& d, const void* alpha, HM& A, HM& B, const void* beta, HM* C, HM& D) {
    Lay la(A), lb(B), ldd(D);
    if (!C) return cublasLtMatmul(H, d.h, alpha, A.p(), la.h, B.p(), lb.h, beta, nullptr, nullptr, D.p(), ldd.h, nullptr, nullptr, 0, nullptr);
    Lay lc(*C);
    return cublasLtMatmul(H, d.h, alpha, A.p(), la.h, B.p(), lb.h, beta, C->p(), lc.h, D.p(), ldd.h, nullptr, nullptr, 0, nullptr);
}
cd opElem(const HM& M, int op, int64_t i, int64_t j) {
    cd v = op == CUBLAS_OP_N ? M.get(i, j) : M.get(j, i);
    return op == CUBLAS_OP_C ? std::conj(v) : v;
}
// reference: op(A) op(B) in exact arithmetic
std::vector<cd> product(const HM& A, int ta, const HM& B, int tb, int64_t m, int64_t n, int64_t k) {
    std::vector<cd> P(static_cast<size_t>(m * n));
    for (int64_t j = 0; j < n; ++j)
        for (int64_t i = 0; i < m; ++i) {
            cd s = 0;
            for (int64_t l = 0; l < k; ++l) s += opElem(A, ta, i, l) * opElem(B, tb, l, j);
            P[static_cast<size_t>(i + j * m)] = s;
        }
    return P;
}
bool near(cd a, cd b, double tol) { return std::abs(a - b) <= tol * (1 + std::abs(b)); }

// ── 1. float / double: transposes, leading dimensions, C apart from D, in place ─
void test_real_gemm() {
    const int64_t m = 5, n = 4, k = 3;
    for (int ta : {CUBLAS_OP_N, CUBLAS_OP_T})
        for (int tb : {CUBLAS_OP_N, CUBLAS_OP_T}) {
            HM A(CUDA_R_32F, ta == CUBLAS_OP_N ? m : k, ta == CUBLAS_OP_N ? k : m, (ta == CUBLAS_OP_N ? m : k) + 2);
            HM B(CUDA_R_32F, tb == CUBLAS_OP_N ? k : n, tb == CUBLAS_OP_N ? n : k, (tb == CUBLAS_OP_N ? k : n) + 1);
            HM C(CUDA_R_32F, m, n, m + 3), D(CUDA_R_32F, m, n, m);
            A.fill({-2, -1, -0.5, 0, 0.5, 1, 1.5, 2});
            B.fill({-1, -0.25, 0.25, 1, 3});
            C.fill({-1, 0, 1, 2});
            const HM C0 = C;
            Desc d(CUBLAS_COMPUTE_32F, CUDA_R_32F);
            d.trans(ta, tb);
            const float alpha = 1.5f, beta = -0.5f;
            OK(mm(d, &alpha, A, B, &beta, &C, D));
            const auto P = product(A, ta, B, tb, m, n, k);
            bool ok = true;
            for (int64_t j = 0; j < n; ++j)
                for (int64_t i = 0; i < m; ++i)
                    ok &= near(D.get(i, j), 1.5 * P[i + j * m] - 0.5 * C0.get(i, j), 1e-6);
            CHECK(ok, "float gemm D = alpha op(A) op(B) + beta C, ta=" + std::to_string(ta) + " tb=" + std::to_string(tb));
            CHECK(C.buf == C0.buf, "C is read, D is written");
            // in place: C is D
            HM E = C;
            Lay la(A), lb(B), le(E);
            OK(cublasLtMatmul(H, d.h, &alpha, A.p(), la.h, B.p(), lb.h, &beta, E.p(), le.h, E.p(), le.h, nullptr, nullptr, 0, nullptr));
            ok = true;
            for (int64_t j = 0; j < n; ++j)
                for (int64_t i = 0; i < m; ++i) ok &= near(E.get(i, j), D.get(i, j), 1e-6);
            CHECK(ok, "in-place matmul (C == D)");
        }
    // double
    HM A(CUDA_R_64F, 3, 4, 3), B(CUDA_R_64F, 3, 2, 3), D(CUDA_R_64F, 4, 2, 4);
    A.fill({0.1, -0.3, 0.7, 1.9});
    B.fill({0.2, -1.1, 3.3});
    Desc d(CUBLAS_COMPUTE_64F, CUDA_R_64F);
    d.trans(CUBLAS_OP_T, CUBLAS_OP_N);
    const double alpha = 0.7, beta = 0;
    OK(mm(d, &alpha, A, B, &beta, nullptr, D));
    const auto P = product(A, CUBLAS_OP_T, B, CUBLAS_OP_N, 4, 2, 3);
    bool ok = true;
    for (int64_t j = 0; j < 2; ++j)
        for (int64_t i = 0; i < 4; ++i) ok &= near(D.get(i, j), 0.7 * P[i + j * 4], 1e-14);
    CHECK(ok, "double gemm, Cdesc NULL means Ddesc");
    // ROW order operands and result
    HM Ar(CUDA_R_32F, 4, 3, 5, CUBLASLT_ORDER_ROW), Bc(CUDA_R_32F, 3, 6, 3), Dr(CUDA_R_32F, 4, 6, 7, CUBLASLT_ORDER_ROW);
    Ar.fill({1, 2, -3, 0.5});
    Bc.fill({-1, 0.25, 2});
    Desc dr(CUBLAS_COMPUTE_32F, CUDA_R_32F);
    const float one = 1, zero = 0;
    OK(mm(dr, &one, Ar, Bc, &zero, nullptr, Dr));
    const auto Pr = product(Ar, CUBLAS_OP_N, Bc, CUBLAS_OP_N, 4, 6, 3);
    ok = true;
    for (int64_t j = 0; j < 6; ++j)
        for (int64_t i = 0; i < 4; ++i) ok &= near(Dr.get(i, j), Pr[i + j * 4], 1e-6);
    CHECK(ok, "CUBLASLT_ORDER_ROW operands and result");
    // C broadcast: ld 0 reads column 0 for every column
    HM Cb(CUDA_R_32F, 4, 6, 0), Db(CUDA_R_32F, 4, 6, 4);
    Cb.buf.assign(64, 0);
    for (int i = 0; i < 4; ++i) Cb.setSub(i, 10.0 * (i + 1));
    HM Ac(CUDA_R_32F, 4, 3, 4);
    Ac.fill({1, -1, 2});
    OK(mm(dr, &one, Ac, Bc, &one, &Cb, Db));
    const auto Pb = product(Ac, CUBLAS_OP_N, Bc, CUBLAS_OP_N, 4, 6, 3);
    ok = true;
    for (int64_t j = 0; j < 6; ++j)
        for (int64_t i = 0; i < 4; ++i) ok &= near(Db.get(i, j), Pb[i + j * 4] + 10.0 * (i + 1), 1e-6);
    CHECK(ok, "C with leading dimension 0 broadcasts its column");
}

// ── 2. compute types: half accumulation, FAST_TF32, half / bf16 inputs and outputs ─
void test_compute_types() {
    // 16F accumulates in half: 2048 + 1 rounds to 2048 (tie to even), twice
    {
        HM A(CUDA_R_16F, 1, 3, 1), B(CUDA_R_16F, 3, 1, 3), D(CUDA_R_16F, 1, 1, 1), D32(CUDA_R_16F, 1, 1, 1);
        A.set(0, 0, 2048); A.set(0, 1, 1); A.set(0, 2, 1);
        for (int l = 0; l < 3; ++l) B.set(l, 0, 1);
        Desc d16(CUBLAS_COMPUTE_16F, CUDA_R_16F);
        const uint16_t one16 = halfExact(1), zero16 = 0;
        OK(mm(d16, &one16, A, B, &zero16, nullptr, D));
        CHECK(D.get(0, 0).real() == 2048, "CUBLAS_COMPUTE_16F accumulates in half");
        Desc d32(CUBLAS_COMPUTE_32F, CUDA_R_32F);
        const float one = 1, zero = 0;
        OK(mm(d32, &one, A, B, &zero, nullptr, D32));
        CHECK(D32.get(0, 0).real() == 2050, "CUBLAS_COMPUTE_32F accumulates in float");
    }
    // FAST_TF32 rounds the inputs to 10 mantissa bits: 1 + 2^-12 becomes 1
    {
        HM A(CUDA_R_32F, 1, 1, 1), B(CUDA_R_32F, 1, 1, 1), D(CUDA_R_32F, 1, 1, 1);
        A.set(0, 0, 1 + std::ldexp(1, -12));
        B.set(0, 0, 1);
        const float one = 1, zero = 0;
        Desc tf(CUBLAS_COMPUTE_32F_FAST_TF32, CUDA_R_32F);
        OK(mm(tf, &one, A, B, &zero, nullptr, D));
        CHECK(D.get(0, 0).real() == 1, "FAST_TF32 rounds inputs to TF32");
        Desc f(CUBLAS_COMPUTE_32F, CUDA_R_32F);
        OK(mm(f, &one, A, B, &zero, nullptr, D));
        CHECK(D.get(0, 0).real() == 1 + std::ldexp(1, -12), "32F keeps float inputs");
    }
    // half / bf16 inputs, 32F compute, half output rounded to nearest
    for (cudaDataType in : {CUDA_R_16F, CUDA_R_16BF}) {
        const int64_t m = 7, n = 5, k = 9;
        HM A(in, k, m, k), B(in, k, n, k), D(CUDA_R_16F, m, n, m), C(CUDA_R_16F, m, n, m);
        A.fill({-1.5, -0.375, 0.125, 0.625, 1.75});
        B.fill({-3, -0.5, 0.25, 1.25});
        C.fill({0.1015625, -2.5});
        Desc d(CUBLAS_COMPUTE_32F, CUDA_R_32F);
        d.trans(CUBLAS_OP_T, CUBLAS_OP_N);
        const float alpha = 0.3f, beta = 1.0f;
        OK(mm(d, &alpha, A, B, &beta, &C, D));
        const auto P = product(A, CUBLAS_OP_T, B, CUBLAS_OP_N, m, n, k);
        bool ok = true;
        for (int64_t j = 0; j < n; ++j)
            for (int64_t i = 0; i < m; ++i) {
                const double ref = static_cast<float>(static_cast<double>(0.3f) * P[i + j * m].real() + C.get(i, j).real());
                int e;
                std::frexp(ref, &e);
                const double halfUlp = std::ldexp(1, std::max(e - 1, -14) - 10) / 2;
                ok &= std::fabs(D.get(i, j).real() - ref) <= halfUlp * 1.0001;
            }
        CHECK(ok, std::string("half / bf16 inputs, half output rounded to nearest, in=") + std::to_string(in));
    }
}

// ── 3. int8: COMPUTE_32I, int32 and int8 results, COL32 / COL32_2R_4R4 via transform ─
void test_int8() {
    const int64_t m = 37, n = 35, k = 40;
    HM A(CUDA_R_8I, m, k, m), B(CUDA_R_8I, n, k, n), C(CUDA_R_32I, m, n, m);
    for (int64_t j = 0; j < k; ++j)
        for (int64_t i = 0; i < m; ++i) A.set(i, j, static_cast<int>(rng() % 255) - 127);
    for (int64_t j = 0; j < k; ++j)
        for (int64_t i = 0; i < n; ++i) B.set(i, j, static_cast<int>(rng() % 255) - 127);
    for (int64_t j = 0; j < n; ++j)
        for (int64_t i = 0; i < m; ++i) C.set(i, j, static_cast<int>(rng() % 2001) - 1000);
    const auto P = product(A, CUBLAS_OP_N, B, CUBLAS_OP_T, m, n, k);
    // tiled operands through cublasLtMatrixTransform
    cublasLtMatrixTransformDesc_t td;
    OK(cublasLtMatrixTransformDescCreate(&td, CUDA_R_32F));
    const float one = 1, zero = 0;
    HM A32(CUDA_R_8I, m, k, 32 * m, CUBLASLT_ORDER_COL32), B4(CUDA_R_8I, n, k, 32 * ((n + 31) / 32 * 32), CUBLASLT_ORDER_COL32_2R_4R4);
    HM C32(CUDA_R_32I, m, n, 32 * m, CUBLASLT_ORDER_COL32), D32(CUDA_R_32I, m, n, 32 * m, CUBLASLT_ORDER_COL32);
    auto transform = [&](HM& src, HM& dst) {
        Lay ls(src), ld(dst);
        return cublasLtMatrixTransform(H, td, &one, src.p(), ls.h, &zero, nullptr, nullptr, dst.p(), ld.h, nullptr);
    };
    OK(transform(A, A32));
    OK(transform(B, B4));
    OK(transform(C, C32));
    bool ok = true;
    for (int64_t j = 0; j < k; ++j)
        for (int64_t i = 0; i < m; ++i) ok &= A32.get(i, j) == A.get(i, j);
    for (int64_t j = 0; j < k; ++j)
        for (int64_t i = 0; i < n; ++i) ok &= B4.get(i, j) == B.get(i, j);
    CHECK(ok, "transform to COL32 / COL32_2R_4R4 places every element as the order defines");
    Desc d(CUBLAS_COMPUTE_32I, CUDA_R_32I);
    d.trans(CUBLAS_OP_N, CUBLAS_OP_T);
    const int32_t alpha = 2, beta = -1;
    OK(mm(d, &alpha, A32, B4, &beta, &C32, D32));
    ok = true;
    for (int64_t j = 0; j < n; ++j)
        for (int64_t i = 0; i < m; ++i) ok &= D32.get(i, j).real() == 2 * P[i + j * m].real() - C.get(i, j).real();
    CHECK(ok, "int8 IMMA layouts: D = 2 A B^T - C in int32");
    // back to column-major
    HM Dc(CUDA_R_32I, m, n, m);
    OK(transform(D32, Dc));
    ok = true;
    for (int64_t j = 0; j < n; ++j)
        for (int64_t i = 0; i < m; ++i) ok &= Dc.get(i, j) == D32.get(i, j);
    CHECK(ok, "transform COL32 back to COL");
    // int8 result with float scaling: rounded to nearest even, saturated
    HM a1(CUDA_R_8I, 1, 1, 1), b1(CUDA_R_8I, 1, 4, 1), c1(CUDA_R_8I, 1, 4, 1), d1(CUDA_R_8I, 1, 4, 1);
    a1.set(0, 0, 1);
    b1.set(0, 0, 3); b1.set(0, 1, 5); b1.set(0, 2, 127); b1.set(0, 3, -7);
    Desc ds(CUBLAS_COMPUTE_32I, CUDA_R_32F);
    const float half = 0.5f, f0 = 0, four = 4;
    OK(mm(ds, &half, a1, b1, &f0, &c1, d1));
    CHECK(d1.get(0, 0).real() == 2 && d1.get(0, 1).real() == 2 && d1.get(0, 2).real() == 64 && d1.get(0, 3).real() == -4,
          "int8 output: round to nearest even");
    OK(mm(ds, &four, a1, b1, &f0, &c1, d1));
    CHECK(d1.get(0, 2).real() == 127 && d1.get(0, 3).real() == -28, "int8 output saturates");
    cublasLtMatrixTransformDescDestroy(td);
}

// ── 4. complex: conjugate transposes, planar complex ───────────────────────────
void test_complex() {
    const int64_t m = 4, n = 3, k = 5;
    HM A(CUDA_C_32F, k, m, k), B(CUDA_C_32F, k, n, k, CUBLASLT_ORDER_COL), C(CUDA_C_32F, m, n, m), D(CUDA_C_32F, m, n, m);
    B.planeOffset = k * n * 4;   // the imaginary plane after the real one
    B.buf.assign(B.bytes() * 2 + 64, 0);
    A.fill({-1, 0.5, 2});
    B.fill({-0.25, 1, 3});
    C.fill({1, -2});
    Desc d(CUBLAS_COMPUTE_32F, CUDA_C_32F);
    d.trans(CUBLAS_OP_C, CUBLAS_OP_N);
    const float alpha[2] = {0.5f, -1.0f}, beta[2] = {0.0f, 1.0f};
    OK(mm(d, alpha, A, B, beta, &C, D));
    const auto P = product(A, CUBLAS_OP_C, B, CUBLAS_OP_N, m, n, k);
    bool ok = true;
    for (int64_t j = 0; j < n; ++j)
        for (int64_t i = 0; i < m; ++i) ok &= near(D.get(i, j), cd(0.5, -1) * P[i + j * m] + cd(0, 1) * C.get(i, j), 1e-6);
    CHECK(ok, "complex: D = alpha A^H B + beta C, B planar");
    // complex double, transposed B
    HM Az(CUDA_C_64F, m, k, m), Bz(CUDA_C_64F, n, k, n), Dz(CUDA_C_64F, m, n, m);
    Az.fill({0.1, -0.7});
    Bz.fill({1.3, 0.4});
    Desc dz(CUBLAS_COMPUTE_64F, CUDA_C_64F);
    dz.trans(CUBLAS_OP_N, CUBLAS_OP_T);
    const double az[2] = {1, 0}, bz[2] = {0, 0};
    OK(mm(dz, az, Az, Bz, bz, nullptr, Dz));
    const auto Pz = product(Az, CUBLAS_OP_N, Bz, CUBLAS_OP_T, m, n, k);
    ok = true;
    for (int64_t j = 0; j < n; ++j)
        for (int64_t i = 0; i < m; ++i) ok &= near(Dz.get(i, j), Pz[i + j * m], 1e-14);
    CHECK(ok, "complex double");
    d.epilogue(CUBLASLT_EPILOGUE_RELU);
    CHECK(mm(d, alpha, A, B, beta, &C, D) == CUBLAS_STATUS_NOT_SUPPORTED, "complex with ReLU: NOT_SUPPORTED");
}

// ── 5. batches: strided and pointer arrays ─────────────────────────────────────
void test_batches() {
    const int64_t m = 3, n = 4, k = 2, batch = 3;
    const int64_t sA = m * k + 5, sB = k * n + 1, sD = m * n + 2;
    std::vector<float> A(static_cast<size_t>(sA * batch)), B(static_cast<size_t>(sB * batch)), D(static_cast<size_t>(sD * batch), -99);
    for (auto& v : A) v = static_cast<float>(static_cast<int>(rng() % 9) - 4);
    for (auto& v : B) v = static_cast<float>(static_cast<int>(rng() % 7) - 3);
    Lay la(CUDA_R_32F, m, k, m), lb(CUDA_R_32F, k, n, k), ld(CUDA_R_32F, m, n, m);
    for (Lay* l : {&la, &lb, &ld}) l->set<int32_t>(CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, static_cast<int32_t>(batch));
    la.set<int64_t>(CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, sA);
    lb.set<int64_t>(CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, sB);
    ld.set<int64_t>(CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, sD);
    Desc d(CUBLAS_COMPUTE_32F, CUDA_R_32F);
    const float one = 1, zero = 0;
    OK(cublasLtMatmul(H, d.h, &one, A.data(), la.h, B.data(), lb.h, &zero, D.data(), ld.h, D.data(), ld.h, nullptr, nullptr, 0, nullptr));
    bool ok = true;
    for (int64_t b = 0; b < batch; ++b)
        for (int64_t j = 0; j < n; ++j)
            for (int64_t i = 0; i < m; ++i) {
                double s = 0;
                for (int64_t l = 0; l < k; ++l) s += A[b * sA + i + l * m] * B[b * sB + l + j * k];
                ok &= D[b * sD + i + j * m] == s;
            }
    for (int64_t b = 0; b < batch; ++b) ok &= D[b * sD + m * n] == -99;   // gaps untouched
    CHECK(ok, "strided batches");
    // pointer arrays
    std::vector<float> a0(m * k), a1(m * k), b0(k * n), b1(k * n), d0(m * n), d1(m * n);
    for (auto* v : {&a0, &a1, &b0, &b1})
        for (auto& x : *v) x = static_cast<float>(static_cast<int>(rng() % 5) - 2);
    const void* Ap[2] = {a0.data(), a1.data()};
    const void* Bp[2] = {b0.data(), b1.data()};
    void* Dp[2] = {d0.data(), d1.data()};
    Lay pa(CUDA_R_32F, m, k, m), pb(CUDA_R_32F, k, n, k), pd(CUDA_R_32F, m, n, m);
    for (Lay* l : {&pa, &pb, &pd}) {
        l->set<int32_t>(CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, 2);
        l->set<uint32_t>(CUBLASLT_MATRIX_LAYOUT_BATCH_MODE, CUBLASLT_BATCH_MODE_POINTER_ARRAY);
    }
    OK(cublasLtMatmul(H, d.h, &one, Ap, pa.h, Bp, pb.h, &zero, Dp, pd.h, Dp, pd.h, nullptr, nullptr, 0, nullptr));
    ok = true;
    for (int b = 0; b < 2; ++b) {
        const float* a = b ? a1.data() : a0.data();
        const float* bb = b ? b1.data() : b0.data();
        const float* dd = b ? d1.data() : d0.data();
        for (int64_t j = 0; j < n; ++j)
            for (int64_t i = 0; i < m; ++i) {
                double s = 0;
                for (int64_t l = 0; l < k; ++l) s += a[i + l * m] * bb[l + j * k];
                ok &= dd[i + j * m] == s;
            }
    }
    CHECK(ok, "pointer-array batches");
    // batch counts must agree
    pd.set<int32_t>(CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, 3);
    CHECK(cublasLtMatmul(H, d.h, &one, Ap, pa.h, Bp, pb.h, &zero, Dp, pd.h, Dp, pd.h, nullptr, nullptr, 0, nullptr) ==
              CUBLAS_STATUS_INVALID_VALUE, "unequal batch counts: INVALID_VALUE");
}

// ── 6. epilogues ───────────────────────────────────────────────────────────────
double geluRef(double x) { return 0.5 * x * (1 + std::tanh(std::sqrt(2 / 3.14159265358979323846) * (x + 0.044715 * x * x * x))); }
double dgeluRef(double x) { return (geluRef(x + 1e-6) - geluRef(x - 1e-6)) / 2e-6; }

void test_epilogues() {
    const int64_t m = 6, n = 3, k = 4;
    HM A(CUDA_R_32F, m, k, m), B(CUDA_R_32F, k, n, k), C(CUDA_R_32F, m, n, m), D(CUDA_R_32F, m, n, m);
    A.fill({-1.5, -0.5, 0.25, 1, 2});
    B.fill({-1, 0.5, 1.5});
    C.fill({-1, 1});
    const auto P = product(A, CUBLAS_OP_N, B, CUBLAS_OP_N, m, n, k);
    std::vector<float> bias(m);
    for (int64_t i = 0; i < m; ++i) bias[i] = static_cast<float>(0.5 * i - 1.25);
    const float one = 1, half = 0.5f;
    auto pre = [&](int64_t i, int64_t j) { return P[i + j * m].real() + 0.5 * C.get(i, j).real() + bias[i]; };
    bool ok;
    // BIAS: one value per row of D
    {
        Desc d(CUBLAS_COMPUTE_32F, CUDA_R_32F);
        d.epilogue(CUBLASLT_EPILOGUE_BIAS);
        d.ptr(CUBLASLT_MATMUL_DESC_BIAS_POINTER, bias.data());
        OK(mm(d, &one, A, B, &half, &C, D));
        ok = true;
        for (int64_t j = 0; j < n; ++j)
            for (int64_t i = 0; i < m; ++i) ok &= near(D.get(i, j), pre(i, j), 1e-6);
        CHECK(ok, "EPILOGUE_BIAS adds bias[row]");
        d.ptr(CUBLASLT_MATMUL_DESC_BIAS_POINTER, nullptr);
        CHECK(mm(d, &one, A, B, &half, &C, D) == CUBLAS_STATUS_INVALID_VALUE, "BIAS without a bias pointer: INVALID_VALUE");
    }
    // RELU_AUX_BIAS writes the bit mask; DRELU applies it to another product
    std::vector<uint8_t> mask(128 * n / 8, 0xAA);
    {
        Desc d(CUBLAS_COMPUTE_32F, CUDA_R_32F);
        d.epilogue(CUBLASLT_EPILOGUE_RELU_AUX_BIAS);
        d.ptr(CUBLASLT_MATMUL_DESC_BIAS_POINTER, bias.data());
        d.set<void*>(CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_POINTER, mask.data());
        d.set<int64_t>(CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_LD, 100);
        CHECK(mm(d, &one, A, B, &half, &C, D) == CUBLAS_STATUS_INVALID_VALUE, "ReLU bit-mask aux ld not a multiple of 128");
        d.set<int64_t>(CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_LD, 128);
        OK(mm(d, &one, A, B, &half, &C, D));
        ok = true;
        for (int64_t j = 0; j < n; ++j)
            for (int64_t i = 0; i < m; ++i) {
                ok &= near(D.get(i, j), std::max(0.0, pre(i, j)), 1e-6);
                const int64_t bit = i + j * 128;
                ok &= ((mask[bit / 8] >> (bit % 8)) & 1) == (pre(i, j) > 0 ? 1 : 0);
            }
        CHECK(ok, "RELU_AUX_BIAS: relu(AB + C + bias) and the bit mask of positive inputs");
    }
    {
        Desc d(CUBLAS_COMPUTE_32F, CUDA_R_32F);
        d.epilogue(CUBLASLT_EPILOGUE_DRELU_BGRAD);
        std::vector<float> grad(m, -7);
        d.ptr(CUBLASLT_MATMUL_DESC_BIAS_POINTER, grad.data());
        d.set<void*>(CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_POINTER, mask.data());
        d.set<int64_t>(CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_LD, 128);
        const float zero = 0;
        OK(mm(d, &one, A, B, &zero, &C, D));
        ok = true;
        for (int64_t i = 0; i < m; ++i) {
            double s = 0;
            for (int64_t j = 0; j < n; ++j) {
                const double v = pre(i, j) > 0 ? P[i + j * m].real() : 0.0;
                ok &= near(D.get(i, j), v, 1e-6);
                s += v;
            }
            ok &= near(grad[i], s, 1e-5);
        }
        CHECK(ok, "DRELU_BGRAD: D = AB * mask, bias gradient = row sums of D");
    }
    // GELU_AUX_BIAS stores the GELU input; DGELU multiplies by its derivative
    std::vector<float> gin(8 * n, 0);
    {
        Desc d(CUBLAS_COMPUTE_32F, CUDA_R_32F);
        d.epilogue(CUBLASLT_EPILOGUE_GELU_AUX_BIAS);
        d.ptr(CUBLASLT_MATMUL_DESC_BIAS_POINTER, bias.data());
        d.set<void*>(CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_POINTER, gin.data());
        d.set<int64_t>(CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_LD, 8);
        OK(mm(d, &one, A, B, &half, &C, D));
        ok = true;
        for (int64_t j = 0; j < n; ++j)
            for (int64_t i = 0; i < m; ++i) {
                ok &= near(D.get(i, j), geluRef(pre(i, j)), 1e-6);
                ok &= near(gin[i + j * 8], pre(i, j), 1e-6);
            }
        CHECK(ok, "GELU_AUX_BIAS: gelu (tanh form) of AB + C + bias, GELU input in aux");
    }
    {
        Desc d(CUBLAS_COMPUTE_32F, CUDA_R_32F);
        d.epilogue(CUBLASLT_EPILOGUE_DGELU);
        d.set<void*>(CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_POINTER, gin.data());
        d.set<int64_t>(CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_LD, 8);
        const float zero = 0;
        OK(mm(d, &one, A, B, &zero, &C, D));
        ok = true;
        for (int64_t j = 0; j < n; ++j)
            for (int64_t i = 0; i < m; ++i) ok &= near(D.get(i, j), P[i + j * m].real() * dgeluRef(gin[i + j * 8]), 1e-5);
        CHECK(ok, "DGELU: D = AB * gelu'(aux)");
    }
    // BGRADA / BGRADB: sums of op(A) over k, of op(B) over k
    {
        Desc d(CUBLAS_COMPUTE_32F, CUDA_R_32F);
        std::vector<float> ga(m), gb(n + 4, -77);   // gb: a guard past its n entries
        d.epilogue(CUBLASLT_EPILOGUE_BGRADA);
        d.ptr(CUBLASLT_MATMUL_DESC_BIAS_POINTER, ga.data());
        const float zero = 0;
        OK(mm(d, &one, A, B, &zero, &C, D));
        ok = true;
        for (int64_t i = 0; i < m; ++i) {
            double s = 0;
            for (int64_t l = 0; l < k; ++l) s += A.get(i, l).real();
            ok &= near(ga[i], s, 1e-6);
            for (int64_t j = 0; j < n; ++j) ok &= near(D.get(i, j), P[i + j * m], 1e-6);
        }
        CHECK(ok, "BGRADA: bias[i] = sum_k A(i, k), D = AB");
        d.epilogue(CUBLASLT_EPILOGUE_BGRADB);
        d.ptr(CUBLASLT_MATMUL_DESC_BIAS_POINTER, gb.data());
        OK(mm(d, &one, A, B, &zero, &C, D));
        ok = true;
        for (int64_t j = 0; j < n; ++j) {
            double s = 0;
            for (int64_t l = 0; l < k; ++l) s += B.get(l, j).real();
            ok &= near(gb[j], s, 1e-6);
        }
        for (int64_t j = n; j < n + 4; ++j) ok &= gb[j] == -77;
        CHECK(ok, "BGRADB: bias[j] = sum_k B(k, j)");
    }
}

// ── 7. pointer modes ──────────────────────────────────────────────────────────
void test_pointer_modes() {
    const int64_t m = 4, n = 2, k = 3;
    HM A(CUDA_R_32F, m, k, m), B(CUDA_R_32F, k, n, k), C(CUDA_R_32F, m, n, m), D(CUDA_R_32F, m, n, m);
    A.fill({-1, 1, 2});
    B.fill({0.5, -2});
    C.fill({3, -1});
    const auto P = product(A, CUBLAS_OP_N, B, CUBLAS_OP_N, m, n, k);
    const float av[4] = {1, -2, 0.5f, 3}, bv[4] = {0, 1, -1, 2};
    Desc d(CUBLAS_COMPUTE_32F, CUDA_R_32F);
    d.set<int32_t>(CUBLASLT_MATMUL_DESC_POINTER_MODE, CUBLASLT_POINTER_MODE_DEVICE_VECTOR);
    OK(mm(d, av, A, B, bv, &C, D));
    bool ok = true;
    for (int64_t j = 0; j < n; ++j)
        for (int64_t i = 0; i < m; ++i) ok &= near(D.get(i, j), double(av[i]) * P[i + j * m] + double(bv[i]) * C.get(i, j), 1e-6);
    CHECK(ok, "DEVICE_VECTOR: alpha[row], beta[row]");
    d.set<int32_t>(CUBLASLT_MATMUL_DESC_POINTER_MODE, CUBLASLT_POINTER_MODE_ALPHA_DEVICE_VECTOR_BETA_ZERO);
    OK(mm(d, av, A, B, nullptr, &C, D));
    ok = true;
    for (int64_t j = 0; j < n; ++j)
        for (int64_t i = 0; i < m; ++i) ok &= near(D.get(i, j), double(av[i]) * P[i + j * m], 1e-6);
    CHECK(ok, "ALPHA_DEVICE_VECTOR_BETA_ZERO: beta may be NULL");
    d.set<int32_t>(CUBLASLT_MATMUL_DESC_POINTER_MODE, CUBLASLT_POINTER_MODE_ALPHA_DEVICE_VECTOR_BETA_HOST);
    const float b2 = 2;
    OK(mm(d, av, A, B, &b2, &C, D));
    ok = true;
    for (int64_t j = 0; j < n; ++j)
        for (int64_t i = 0; i < m; ++i) ok &= near(D.get(i, j), double(av[i]) * P[i + j * m] + 2.0 * C.get(i, j), 1e-6);
    CHECK(ok, "ALPHA_DEVICE_VECTOR_BETA_HOST");
    d.set<int32_t>(CUBLASLT_MATMUL_DESC_POINTER_MODE, CUBLASLT_POINTER_MODE_HOST);
    CHECK(mm(d, av, A, B, nullptr, &C, D) == CUBLAS_STATUS_INVALID_VALUE, "NULL beta in host mode: INVALID_VALUE");
}

// ── 8. FP8: tensorwide scales, amax, E5M2 output ───────────────────────────────
void test_fp8() {
    const int64_t m = 8, n = 5, k = 16;
    for (cudaDataType dt : {CUDA_R_8F_E4M3, CUDA_R_8F_E5M2}) {
        HM A(CUDA_R_8F_E4M3, k, m, k), B(CUDA_R_8F_E4M3, k, n, k), C(CUDA_R_16BF, m, n, m), D(dt, m, n, m);
        A.fill({-3, -1.25, -0.5, 0.375, 1, 2.5, 4});
        B.fill({-2, -0.75, 0.5, 1.5, 3});
        C.fill({-8, 0.5, 16});
        Desc d(CUBLAS_COMPUTE_32F, CUDA_R_32F);
        d.trans(CUBLAS_OP_T, CUBLAS_OP_N);
        const float sA = 0.5f, sB = 2.0f, sC = 0.25f, sD = 0.125f;
        float amax = -1;
        d.ptr(CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sA);
        d.ptr(CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sB);
        d.ptr(CUBLASLT_MATMUL_DESC_C_SCALE_POINTER, &sC);
        d.ptr(CUBLASLT_MATMUL_DESC_D_SCALE_POINTER, &sD);
        d.set<void*>(CUBLASLT_MATMUL_DESC_AMAX_D_POINTER, &amax);
        const float alpha = 1.5f, beta = 1.0f;
        OK(mm(d, &alpha, A, B, &beta, &C, D));
        const auto P = product(A, CUBLAS_OP_T, B, CUBLAS_OP_N, m, n, k);
        bool ok = true;
        double am = 0;
        for (int64_t j = 0; j < n; ++j)
            for (int64_t i = 0; i < m; ++i) {
                const double t = static_cast<float>(1.5 * 0.5 * 2.0 * P[i + j * m].real() + 0.25 * C.get(i, j).real());
                am = std::max(am, std::fabs(t));
                const double want = dt == CUDA_R_8F_E4M3 ? e4m3(nearest(e4m3, 8, t * 0.125)) : e5m2(nearest(e5m2, 8, t * 0.125));
                ok &= D.get(i, j).real() == want;
            }
        CHECK(ok, "FP8: D = scaleD (alpha scaleA scaleB AB + beta scaleC C), rounded to nearest");
        CHECK(amax == static_cast<float>(am), "FP8: amax of D before scaleD");
    }
    // scales on a float matrix are invalid
    HM A(CUDA_R_32F, 2, 2, 2), D(CUDA_R_32F, 2, 2, 2);
    Desc d(CUBLAS_COMPUTE_32F, CUDA_R_32F);
    const float s = 2, one = 1, zero = 0;
    d.ptr(CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &s);
    CHECK(mm(d, &one, A, A, &zero, nullptr, D) == CUBLAS_STATUS_INVALID_VALUE, "A scale on a float A: INVALID_VALUE");
}

// ── 9. block scales: FP4 with UE4M3 16-blocks, MXFP8 with UE8M0 32-blocks and D's output scales ─
// the 128x4-tiled scale layout: tiles of 128 outer x 4 inner factors, row-major over tiles;
// in a tile, outer o and inner i sit at 16 (o % 32) + 4 (o / 32) + i
int64_t tileIdx(int64_t outer, int64_t inner, int64_t innerCount) {
    const int64_t tilesInner = (innerCount + 3) / 4;
    const int64_t tile = (outer / 128) * tilesInner + inner / 4;
    const int64_t o = outer % 128, i = inner % 4;
    return tile * 512 + 16 * (o % 32) + 4 * (o / 32) + i;
}
void test_block_scales() {
    {
        const int64_t m = 130, n = 3, k = 32, blocks = k / 16;
        HM A(CUDA_R_4F_E2M1, k, m, k), B(CUDA_R_4F_E2M1, k, n, k), D(CUDA_R_32F, m, n, m);
        A.fill({-6, -2, -1, -0.5, 0, 0.5, 1.5, 3, 4});
        B.fill({-3, -1, 0.5, 1, 2, 6});
        const int64_t outA = (m + 127) / 128 * 128, outB = (n + 127) / 128 * 128, inner = (blocks + 3) / 4 * 4;
        std::vector<uint8_t> scA(static_cast<size_t>(outA * inner)), scB(static_cast<size_t>(outB * inner));
        for (auto& s : scA) s = static_cast<uint8_t>(0x20 + rng() % 0x30);   // positive UE4M3 codes
        for (auto& s : scB) s = static_cast<uint8_t>(0x28 + rng() % 0x20);
        Desc d(CUBLAS_COMPUTE_32F, CUDA_R_32F);
        d.trans(CUBLAS_OP_T, CUBLAS_OP_N);
        d.set<int32_t>(CUBLASLT_MATMUL_DESC_A_SCALE_MODE, CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3);
        d.set<int32_t>(CUBLASLT_MATMUL_DESC_B_SCALE_MODE, CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3);
        d.ptr(CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, scA.data());
        d.ptr(CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, scB.data());
        const float one = 1, zero = 0;
        OK(mm(d, &one, A, B, &zero, nullptr, D));
        bool ok = true;
        for (int64_t j = 0; j < n; ++j)
            for (int64_t i = 0; i < m; ++i) {
                double s = 0;
                for (int64_t l = 0; l < k; ++l)
                    s += A.get(l, i).real() * e4m3(scA[tileIdx(i, l / 16, blocks)]) * B.get(l, j).real() * e4m3(scB[tileIdx(j, l / 16, blocks)]);
                ok &= near(D.get(i, j), s, 1e-6);
            }
        CHECK(ok, "FP4 E2M1 with VEC16_UE4M3 block scales in the tiled layout");
    }
    {
        const int64_t m = 64, n = 4, k = 64, blocks = k / 32;
        HM A(CUDA_R_8F_E4M3, k, m, k), B(CUDA_R_8F_E4M3, k, n, k), D(CUDA_R_8F_E4M3, m, n, m);
        A.fill({-3, -1, -0.25, 0.5, 2, 5});
        B.fill({-1.5, 0.75, 1, 3});
        const int64_t inner = (blocks + 3) / 4 * 4;
        std::vector<uint8_t> scA(static_cast<size_t>(128 * inner)), scB(static_cast<size_t>(128 * inner));
        for (auto& s : scA) s = static_cast<uint8_t>(124 + rng() % 6);   // 2^-3 .. 2^2
        for (auto& s : scB) s = static_cast<uint8_t>(125 + rng() % 4);
        const int64_t dBlocks = m / 32, dInner = (dBlocks + 3) / 4 * 4;
        std::vector<uint8_t> scD(static_cast<size_t>(128 * dInner), 0xEE);
        Desc d(CUBLAS_COMPUTE_32F, CUDA_R_32F);
        d.trans(CUBLAS_OP_T, CUBLAS_OP_N);
        d.set<int32_t>(CUBLASLT_MATMUL_DESC_A_SCALE_MODE, CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0);
        d.set<int32_t>(CUBLASLT_MATMUL_DESC_B_SCALE_MODE, CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0);
        d.set<int32_t>(CUBLASLT_MATMUL_DESC_D_OUT_SCALE_MODE, CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0);
        d.ptr(CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, scA.data());
        d.ptr(CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, scB.data());
        d.set<void*>(CUBLASLT_MATMUL_DESC_D_OUT_SCALE_POINTER, scD.data());
        const float one = 1, zero = 0;
        OK(mm(d, &one, A, B, &zero, nullptr, D));
        bool ok = true;
        for (int64_t j = 0; j < n; ++j)
            for (int64_t q = 0; q < dBlocks; ++q) {
                std::vector<double> t(32);
                double amax = 0;
                for (int64_t r = 0; r < 32; ++r) {
                    const int64_t i = q * 32 + r;
                    double s = 0;
                    for (int64_t l = 0; l < k; ++l)
                        s += A.get(l, i).real() * std::ldexp(1, scA[tileIdx(i, l / 32, blocks)] - 127) * B.get(l, j).real() *
                             std::ldexp(1, scB[tileIdx(j, l / 32, blocks)] - 127);
                    t[r] = static_cast<float>(s);
                    amax = std::max(amax, std::fabs(t[r]));
                }
                const float S = static_cast<float>(amax / 448);
                const int E = static_cast<int>(std::ceil(std::log2(S))) + 127;
                ok &= scD[tileIdx(j, q, dBlocks)] == E;
                for (int64_t r = 0; r < 32; ++r)
                    ok &= D.get(q * 32 + r, j).real() == e4m3(nearest(e4m3, 8, t[r] * std::ldexp(1, 127 - E)));
            }
        CHECK(ok, "MXFP8: UE8M0 block scales in, D quantized in 32-blocks with its UE8M0 output scales");
    }
}

// ── 10. SYRK fill mode, matrix transform ───────────────────────────────────────
void test_fill_and_transform() {
    const int64_t n = 5, k = 3;
    HM A(CUDA_R_32F, n, k, n), D(CUDA_R_32F, n, n, n);
    A.fill({-1, 0.5, 2});
    for (int64_t j = 0; j < n; ++j)
        for (int64_t i = 0; i < n; ++i) D.set(i, j, -42);
    Desc d(CUBLAS_COMPUTE_32F, CUDA_R_32F);
    d.trans(CUBLAS_OP_N, CUBLAS_OP_T);
    d.set<int32_t>(CUBLASLT_MATMUL_DESC_FILL_MODE, CUBLAS_FILL_MODE_LOWER);
    const float one = 1, zero = 0;
    OK(mm(d, &one, A, A, &zero, &D, D));
    const auto P = product(A, CUBLAS_OP_N, A, CUBLAS_OP_T, n, n, k);
    bool ok = true;
    for (int64_t j = 0; j < n; ++j)
        for (int64_t i = 0; i < n; ++i) ok &= i >= j ? near(D.get(i, j), P[i + j * n], 1e-6) : D.get(i, j).real() == -42;
    CHECK(ok, "FILL_MODE_LOWER computes the lower triangle of A A^T only");
    d.trans(CUBLAS_OP_N, CUBLAS_OP_N);
    HM Sq(CUDA_R_32F, n, n, n);
    CHECK(mm(d, &one, Sq, Sq, &zero, &D, D) == CUBLAS_STATUS_NOT_SUPPORTED, "fill mode needs one transposed operand");

    // transform: C = alpha op(A) + beta op(B), ROW <- COL with transposes, half output
    cublasLtMatrixTransformDesc_t td;
    OK(cublasLtMatrixTransformDescCreate(&td, CUDA_R_32F));
    int32_t tA = CUBLAS_OP_T;
    OK(cublasLtMatrixTransformDescSetAttribute(td, CUBLASLT_MATRIX_TRANSFORM_DESC_TRANSA, &tA, sizeof tA));
    HM X(CUDA_R_32F, 4, 3, 4), Y(CUDA_R_32F, 3, 4, 4, CUBLASLT_ORDER_ROW), Z(CUDA_R_16F, 3, 4, 5, CUBLASLT_ORDER_ROW);
    X.fill({-1, 0.5, 2, 4});
    Y.fill({1, -0.25});
    const float a2 = 2, bm = -1;
    Lay lx(X), ly(Y), lz(Z);
    OK(cublasLtMatrixTransform(H, td, &a2, X.p(), lx.h, &bm, Y.p(), ly.h, Z.p(), lz.h, nullptr));
    ok = true;
    for (int64_t j = 0; j < 4; ++j)
        for (int64_t i = 0; i < 3; ++i) ok &= Z.get(i, j) == 2.0 * X.get(j, i) - Y.get(i, j);
    CHECK(ok, "matrix transform: C = 2 A^T - B into a ROW half matrix");
    // in place: C is B
    OK(cublasLtMatrixTransform(H, td, &a2, X.p(), lx.h, &bm, Y.p(), ly.h, Y.p(), ly.h, nullptr));
    ok = true;
    for (int64_t j = 0; j < 4; ++j)
        for (int64_t i = 0; i < 3; ++i) ok &= Y.get(i, j) == Z.get(i, j);
    CHECK(ok, "matrix transform in place");
    // in place with a transpose: every output reads another element of the input
    HM Q(CUDA_R_32F, 3, 3, 3);
    Q.fill({-2, -1, 0.5, 1, 3});
    const HM Q0 = Q;
    Lay lq(Q);
    OK(cublasLtMatrixTransform(H, td, &one, Q.p(), lq.h, &zero, nullptr, nullptr, Q.p(), lq.h, nullptr));
    ok = true;
    for (int64_t j = 0; j < 3; ++j)
        for (int64_t i = 0; i < 3; ++i) ok &= Q.get(i, j) == Q0.get(j, i);
    CHECK(ok, "matrix transform: A^T in place");
    CHECK(cublasLtMatrixTransform(H, td, &a2, nullptr, lx.h, &bm, Y.p(), ly.h, Z.p(), lz.h, nullptr) == CUBLAS_STATUS_INVALID_VALUE,
          "transform: NULL A with alpha != 0");
    cublasLtMatrixTransformDescDestroy(td);
}

// ── 11. descriptors, algorithms, heuristics, logger, status rules ─────────────
int g_logged = 0;
std::string g_logFn;
void logCb(int level, const char* fn, const char*) {
    if (level == 1) { ++g_logged; g_logFn = fn; }
}
void test_api() {
    CHECK(cublasLtGetVersion() == CUBLAS_VERSION, "cublasLtGetVersion");
    CHECK(cublasLtGetCudartVersion() >= 13000, "cublasLtGetCudartVersion");
    int v = -1;
    OK(cublasLtGetProperty(MAJOR_VERSION, &v));
    CHECK(v == CUBLAS_VER_MAJOR, "major version");
    CHECK(std::string(cublasLtGetStatusName(CUBLAS_STATUS_INVALID_VALUE)) == "CUBLAS_STATUS_INVALID_VALUE", "status name");
    CHECK(cublasLtDestroy(nullptr) == CUBLAS_STATUS_NOT_INITIALIZED, "destroy NULL handle");
    // attribute size rules
    Desc d(CUBLAS_COMPUTE_32F, CUDA_R_32F);
    size_t written = 0;
    OK(cublasLtMatmulDescGetAttribute(d.h, CUBLASLT_MATMUL_DESC_EPILOGUE, nullptr, 0, &written));
    CHECK(written == 4, "size query of EPILOGUE");
    CHECK(cublasLtMatmulDescGetAttribute(d.h, CUBLASLT_MATMUL_DESC_EPILOGUE, nullptr, 0, nullptr) == CUBLAS_STATUS_INVALID_VALUE,
          "size query without sizeWritten");
    uint64_t big = 0;
    CHECK(cublasLtMatmulDescGetAttribute(d.h, CUBLASLT_MATMUL_DESC_EPILOGUE, &big, sizeof big, &written) == CUBLAS_STATUS_INVALID_VALUE,
          "get with the wrong size");
    CHECK(cublasLtMatmulDescSetAttribute(d.h, CUBLASLT_MATMUL_DESC_TRANSA, &big, sizeof big) == CUBLAS_STATUS_INVALID_VALUE,
          "set with the wrong size");
    int32_t ct = 0;
    OK(cublasLtMatmulDescGetAttribute(d.h, CUBLASLT_MATMUL_DESC_COMPUTE_TYPE, &ct, sizeof ct, &written));
    CHECK(ct == CUBLAS_COMPUTE_32F, "compute type read back");
    cublasLtMatmulDescOpaque_t small;
    CHECK(cublasLtMatmulDescInit_internal(&small, 8, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_INVALID_VALUE,
          "Init with a too small size");
    OK(cublasLtMatmulDescInit(&small, CUBLAS_COMPUTE_64F, CUDA_R_64F));
    Lay l(CUDA_R_32F, 4, 4, 4);
    uint64_t rows = 0;
    OK(cublasLtMatrixLayoutGetAttribute(l.h, CUBLASLT_MATRIX_LAYOUT_ROWS, &rows, sizeof rows, &written));
    CHECK(rows == 4 && written == 8, "layout ROWS is uint64");
    // algorithms
    int ids[4] = {-1, -1, -1, -1}, got = 0;
    OK(cublasLtMatmulAlgoGetIds(H, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_32F, CUDA_R_32F, CUDA_R_32F, CUDA_R_32F, 4, ids, &got));
    CHECK(got == 1 && ids[0] == 0, "AlgoGetIds");
    OK(cublasLtMatmulAlgoGetIds(H, CUBLAS_COMPUTE_64F, CUDA_R_64F, CUDA_R_32F, CUDA_R_32F, CUDA_R_32F, CUDA_R_32F, 4, ids, &got));
    CHECK(got == 0, "AlgoGetIds: no algorithm for float inputs with a 64F compute type");
    cublasLtMatmulAlgo_t algo;
    OK(cublasLtMatmulAlgoInit(H, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_32F, CUDA_R_32F, CUDA_R_32F, CUDA_R_32F, 0, &algo));
    cublasLtMatmulHeuristicResult_t res{};
    OK(cublasLtMatmulAlgoCheck(H, d.h, l.h, l.h, l.h, l.h, &algo, &res));
    CHECK(res.state == CUBLAS_STATUS_SUCCESS && res.workspaceSize == 0, "AlgoCheck");
    int32_t splitk = 4;
    OK(cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &splitk, sizeof splitk));
    splitk = 0;
    OK(cublasLtMatmulAlgoConfigGetAttribute(&algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &splitk, sizeof splitk, &written));
    CHECK(splitk == 4, "algo config round trip");
    int32_t cap = 0;
    OK(cublasLtMatmulAlgoCapGetAttribute(&algo, CUBLASLT_ALGO_CAP_STRIDED_BATCH_SUPPORT, &cap, sizeof cap, &written));
    CHECK(cap == 1, "cap: strided batches");
    uint64_t flags = 0;
    OK(cublasLtMatmulAlgoCapGetAttribute(&algo, CUBLASLT_ALGO_CAP_NUMERICAL_IMPL_FLAGS, &flags, sizeof flags, &written));
    CHECK((flags & CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_32F) && (flags & CUBLASLT_NUMERICAL_IMPL_FLAGS_INPUT_32F), "cap: impl flags");
    // heuristics
    cublasLtMatmulPreference_t pref;
    OK(cublasLtMatmulPreferenceCreate(&pref));
    uint64_t ws = 1 << 20;
    OK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof ws));
    cublasLtMatmulHeuristicResult_t hr[3] = {};
    OK(cublasLtMatmulAlgoGetHeuristic(H, d.h, l.h, l.h, l.h, l.h, pref, 3, hr, &got));
    CHECK(got == 1 && hr[0].state == CUBLAS_STATUS_SUCCESS, "GetHeuristic returns the algorithm");
    CHECK(cublasLtMatmulAlgoGetHeuristic(H, d.h, l.h, l.h, l.h, l.h, pref, 0, hr, &got) == CUBLAS_STATUS_INVALID_VALUE,
          "GetHeuristic with requestedAlgoCount 0");
    uint64_t implMask = CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_16F;
    OK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_IMPL_MASK, &implMask, sizeof implMask));
    CHECK(cublasLtMatmulAlgoGetHeuristic(H, d.h, l.h, l.h, l.h, l.h, pref, 1, hr, &got) == CUBLAS_STATUS_NOT_SUPPORTED,
          "IMPL_MASK that excludes the float accumulator");
    cublasLtMatmulPreferenceDestroy(pref);
    // the matmul runs with the algorithm the heuristic returned
    HM A(CUDA_R_32F, 4, 4, 4), D(CUDA_R_32F, 4, 4, 4);
    A.fill({1, 2, -1});
    const float one = 1, zero = 0;
    OK(cublasLtMatmul(H, d.h, &one, A.p(), l.h, A.p(), l.h, &zero, D.p(), l.h, D.p(), l.h, &hr[0].algo, nullptr, 0, nullptr));
    CHECK(cublasLtMatmul(nullptr, d.h, &one, A.p(), l.h, A.p(), l.h, &zero, D.p(), l.h, D.p(), l.h, nullptr, nullptr, 0, nullptr) ==
              CUBLAS_STATUS_NOT_INITIALIZED, "matmul with a NULL handle");
    Lay wrong(CUDA_R_32F, 3, 4, 3);
    CHECK(cublasLtMatmul(H, d.h, &one, A.p(), l.h, A.p(), l.h, &zero, D.p(), wrong.h, D.p(), wrong.h, nullptr, nullptr, 0, nullptr) ==
              CUBLAS_STATUS_INVALID_VALUE, "matmul with mismatched sizes");
    // heuristics cache and CPU mask
    size_t capacity = 0;
    OK(cublasLtHeuristicsCacheSetCapacity(16));
    OK(cublasLtHeuristicsCacheGetCapacity(&capacity));
    CHECK(capacity == 16, "heuristics cache capacity");
    const unsigned before = cublasLtDisableCpuInstructionsSetMask(1);
    CHECK(cublasLtDisableCpuInstructionsSetMask(before) == 1, "DisableCpuInstructionsSetMask returns the previous mask");
    // logger: the error callback names the failing call
    OK(cublasLtLoggerSetCallback(logCb));
    OK(cublasLtLoggerSetMask(1));
    cublasLtMatmul(H, d.h, &one, A.p(), l.h, A.p(), l.h, &zero, D.p(), wrong.h, D.p(), wrong.h, nullptr, nullptr, 0, nullptr);
    CHECK(g_logged >= 1 && g_logFn == "cublasLtMatmul", "logger callback on an error");
    OK(cublasLtLoggerForceDisable());
    const int n = g_logged;
    cublasLtMatmul(H, d.h, &one, A.p(), l.h, A.p(), l.h, &zero, D.p(), wrong.h, D.p(), wrong.h, nullptr, nullptr, 0, nullptr);
    CHECK(g_logged == n, "ForceDisable stops logging");
    CHECK(cublasLtLoggerSetLevel(7) == CUBLAS_STATUS_INVALID_VALUE, "log level out of range");
}

// ── 12. the operands a GPU tier syncs (last: hook sets stay installed) ─────────
struct Synced { const void* p; bool write; };
std::vector<Synced> g_synced;
int g_syncAll = 0;
void recAll() { ++g_syncAll; }
void recRange(const void* p, size_t, bool write) { g_synced.push_back({p, write}); }
void recRelease(const void*, size_t) {}
const vgre::core::residency::Hooks kRecorder = {recAll, recRange, recRelease};
int syncedAs(const void* p) {   // -1 not synced, 0 read, 1 written
    int r = -1;
    for (const Synced& s : g_synced) if (s.p == p) r = std::max(r, s.write ? 1 : 0);
    return r;
}
void test_resident_operands() {
    vgre::core::residency::install(&kRecorder);
    Desc d(CUBLAS_COMPUTE_32F, CUDA_R_32F);
    Lay l(CUDA_R_32F, 2, 2, 2);
    float bias[2] = {10, 20}, aux[16] = {}, amax = 0, unrelated[4] = {};
    d.epilogue(CUBLASLT_EPILOGUE_GELU_AUX_BIAS);
    d.ptr(CUBLASLT_MATMUL_DESC_BIAS_POINTER, bias);
    d.set<void*>(CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_POINTER, aux);
    d.set<int64_t>(CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_LD, 8);
    d.set<void*>(CUBLASLT_MATMUL_DESC_AMAX_D_POINTER, &amax);
    float A[] = {1, 0, 0, 1}, B[] = {1, 0, 0, 1}, C[4] = {}, D[4] = {};
    const float alpha = 1, beta = 0;
    g_synced.clear();
    g_syncAll = 0;
    OK(cublasLtMatmul(H, d.h, &alpha, A, l.h, B, l.h, &beta, C, l.h, D, l.h, nullptr, nullptr, 0, nullptr));
    CHECK(g_syncAll == 0, "cublasLtMatmul does not sync everything");
    CHECK(syncedAs(A) == 0 && syncedAs(B) == 0 && syncedAs(&alpha) == 0 && syncedAs(&beta) == 0, "inputs synced for reading");
    CHECK(syncedAs(D) == 1 && syncedAs(C) >= 0, "D synced as written, C synced");
    CHECK(syncedAs(bias) == 0 && syncedAs(aux) == 1 && syncedAs(&amax) == 1, "descriptor pointers synced");
    CHECK(syncedAs(unrelated) == -1, "an unrelated allocation is left alone");
    CHECK(std::fabs(D[0] - geluRef(11)) < 1e-5 && std::fabs(D[1] - geluRef(20)) < 1e-5, "result after the sync");
    // pointer-array batches: the array and every matrix it lists
    float a0[4] = {1, 0, 0, 1}, a1[4] = {2, 0, 0, 2}, d0[4], d1[4];
    const void* Ap[2] = {a0, a1};
    void* Dp[2] = {d0, d1};
    Lay pl(CUDA_R_32F, 2, 2, 2);
    pl.set<int32_t>(CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, 2);
    pl.set<uint32_t>(CUBLASLT_MATRIX_LAYOUT_BATCH_MODE, CUBLASLT_BATCH_MODE_POINTER_ARRAY);
    Desc dp(CUBLAS_COMPUTE_32F, CUDA_R_32F);
    g_synced.clear();
    OK(cublasLtMatmul(H, dp.h, &alpha, Ap, pl.h, Ap, pl.h, &beta, Dp, pl.h, Dp, pl.h, nullptr, nullptr, 0, nullptr));
    CHECK(syncedAs(Ap) == 0 && syncedAs(a0) == 0 && syncedAs(a1) == 0 && syncedAs(d0) == 1 && syncedAs(d1) == 1,
          "pointer arrays: the array and its matrices synced");
    CHECK(d1[0] == 4 && d0[3] == 1, "pointer-array result");
}

}   // namespace

int main() {
    OK(cublasLtCreate(&H));
    test_real_gemm();
    test_compute_types();
    test_int8();
    test_complex();
    test_batches();
    test_epilogues();
    test_pointer_modes();
    test_fp8();
    test_block_scales();
    test_fill_and_transform();
    test_api();
    test_resident_operands();
    OK(cublasLtDestroy(H));
    std::printf("cuBLASLt: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
