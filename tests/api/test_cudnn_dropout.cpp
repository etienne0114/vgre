/**
 * Test: cuDNN Dropout Forward/Backward (P3.8)
 *
 * Verifies cudnnDropoutForward and cudnnDropoutBackward:
 * 1. dropout=0 (no dropout): y == x, backward passes dy through
 * 2. dropout=1.0 (all dropout): y == 0, backward produces 0
 * 3. General case: forward stores mask in reserveSpace, backward
 *    uses mask to zero dropped positions and scale survivors.
 * 4. ReserveSpace size query.
 * 5. Null pointer rejection.
 * 6. States: cudnnDropoutGetStatesSize, cudnnSetDropoutDescriptor writes the generator state
 *    into the caller's buffer, cudnnRestoreDropoutDescriptor continues from it (same mask,
 *    whatever seed it is passed), uninitialized states are rejected, and destroying a
 *    descriptor leaves the caller's buffer alone (it once called free() on it).
 * 7. Rate, a new mask on every call, doubles, NHWC tensors (the mask goes by element, not by
 *    address), what the descriptor reads back, and a reserve space that is too small.
 */

#include <iostream>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <cstdlib>
#include <vector>

#include "vgre/api/cudnn_shim.h"

static bool approx_eq(float a, float b, float eps = 1e-4f) {
    if (std::isinf(a) && std::isinf(b)) return (a > 0) == (b > 0);
    if (std::isnan(a) || std::isnan(b)) return false;
    return std::abs(a - b) <= eps;
}

int main() {
    std::cout << "=== Test: cuDNN Dropout Forward/Backward (P3.8) ===\n";
    int pass = 0, total = 0;

    cudnnHandle_t handle;
    if (cudnnCreate(&handle) != CUDNN_STATUS_SUCCESS) {
        std::cerr << "FAIL: cudnnCreate\n";
        return 1;
    }

    int N=1, C=2, H=3, W=3;
    int count = N*C*H*W;

    std::vector<float> x(count);
    for (int i=0; i<count; ++i) x[i] = static_cast<float>(i % 5 - 2);

    cudnnTensorDescriptor_t xDesc, yDesc, dyDesc, dxDesc;
    cudnnCreateTensorDescriptor(&xDesc);
    cudnnSetTensor4dDescriptor(xDesc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, N,C,H,W);
    cudnnCreateTensorDescriptor(&yDesc);
    cudnnSetTensor4dDescriptor(yDesc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, N,C,H,W);
    cudnnCreateTensorDescriptor(&dyDesc);
    cudnnSetTensor4dDescriptor(dyDesc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, N,C,H,W);
    cudnnCreateTensorDescriptor(&dxDesc);
    cudnnSetTensor4dDescriptor(dxDesc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, N,C,H,W);

    // ── Test 1: ReserveSpace size query ─────────────────────────────────
    ++total;
    {
        size_t sz = 0;
        auto r = cudnnDropoutGetReserveSpaceSize(xDesc, &sz);
        if (r == CUDNN_STATUS_SUCCESS && sz == count * sizeof(uint8_t)) {
            std::cout << "PASS [ReserveSpace size]\n"; ++pass;
        } else {
            std::cerr << "FAIL [ReserveSpace size] status=" << r
                      << " sz=" << sz << " expected=" << count*sizeof(uint8_t) << "\n";
        }
    }

    // ── Test 2: dropout=0 (no dropout) ────────────────────────────────────
    ++total;
    {
        cudnnDropoutDescriptor_t dropDesc;
        cudnnCreateDropoutDescriptor(&dropDesc);
        cudnnSetDropoutDescriptor(dropDesc, handle, 0.0f, nullptr, 0, 12345ULL);

        std::vector<float> y(count, 99.f);
        std::vector<uint8_t> reserve(count, 255);
        auto r = cudnnDropoutForward(handle, dropDesc, xDesc, x.data(),
                                     yDesc, y.data(), reserve.data(), reserve.size());
        bool ok = (r == CUDNN_STATUS_SUCCESS);
        if (ok) {
            for (int i=0; i<count && ok; ++i) {
                if (!approx_eq(y[i], x[i], 1e-4f)) {
                    std::cerr << "FAIL [dropout=0] y[" << i << "]=" << y[i]
                              << " expected=" << x[i] << "\n";
                    ok = false;
                }
            }
        }
        if (ok) {
            // backward should pass dy through unchanged
            std::vector<float> dy(count);
            for (int i=0; i<count; ++i) dy[i] = static_cast<float>((i%3)-1);
            std::vector<float> dx(count, 99.f);
            auto r2 = cudnnDropoutBackward(handle, dropDesc, dyDesc, dy.data(),
                                           dxDesc, dx.data(), reserve.data(), reserve.size());
            ok = (r2 == CUDNN_STATUS_SUCCESS);
            if (ok) {
                for (int i=0; i<count && ok; ++i) {
                    if (!approx_eq(dx[i], dy[i], 1e-4f)) {
                        std::cerr << "FAIL [dropout=0 backward] dx[" << i << "]=" << dx[i]
                                  << " expected=" << dy[i] << "\n";
                        ok = false;
                    }
                }
            }
        }
        if (ok) { std::cout << "PASS [dropout=0]\n"; ++pass; }
        else { std::cerr << "FAIL [dropout=0] status=" << r << "\n"; }
        cudnnDestroyDropoutDescriptor(dropDesc);
    }

    // ── Test 3: dropout=1.0 (all dropped) ─────────────────────────────────
    ++total;
    {
        cudnnDropoutDescriptor_t dropDesc;
        cudnnCreateDropoutDescriptor(&dropDesc);
        cudnnSetDropoutDescriptor(dropDesc, handle, 1.0f, nullptr, 0, 12345ULL);

        std::vector<float> y(count, 99.f);
        std::vector<uint8_t> reserve(count, 255);
        auto r = cudnnDropoutForward(handle, dropDesc, xDesc, x.data(),
                                     yDesc, y.data(), reserve.data(), reserve.size());
        bool ok = (r == CUDNN_STATUS_SUCCESS);
        if (ok) {
            for (int i=0; i<count && ok; ++i) {
                if (!approx_eq(y[i], 0.0f, 1e-4f)) {
                    std::cerr << "FAIL [dropout=1.0] y[" << i << "]=" << y[i]
                              << " expected=0\n";
                    ok = false;
                }
            }
        }
        if (ok) {
            std::vector<float> dy(count);
            for (int i=0; i<count; ++i) dy[i] = static_cast<float>((i%3)-1);
            std::vector<float> dx(count, 99.f);
            auto r2 = cudnnDropoutBackward(handle, dropDesc, dyDesc, dy.data(),
                                           dxDesc, dx.data(), reserve.data(), reserve.size());
            ok = (r2 == CUDNN_STATUS_SUCCESS);
            if (ok) {
                for (int i=0; i<count && ok; ++i) {
                    if (!approx_eq(dx[i], 0.0f, 1e-4f)) {
                        std::cerr << "FAIL [dropout=1.0 backward] dx[" << i << "]=" << dx[i]
                                  << " expected=0\n";
                        ok = false;
                    }
                }
            }
        }
        if (ok) { std::cout << "PASS [dropout=1.0]\n"; ++pass; }
        else { std::cerr << "FAIL [dropout=1.0] status=" << r << "\n"; }
        cudnnDestroyDropoutDescriptor(dropDesc);
    }

    // ── Test 4: General dropout consistency (forward mask -> backward) ────
    ++total;
    {
        cudnnDropoutDescriptor_t dropDesc;
        cudnnCreateDropoutDescriptor(&dropDesc);
        cudnnSetDropoutDescriptor(dropDesc, handle, 0.5f, nullptr, 0, 42ULL);

        std::vector<float> y(count, 0.f);
        std::vector<uint8_t> reserve(count, 0);
        auto r = cudnnDropoutForward(handle, dropDesc, xDesc, x.data(),
                                     yDesc, y.data(), reserve.data(), reserve.size());
        bool ok = (r == CUDNN_STATUS_SUCCESS);
        if (ok) {
            // Verify y matches x * scale * mask
            float scale = 2.0f;  // 1/(1-0.5)
            for (int i=0; i<count && ok; ++i) {
                float expected = reserve[i] ? (x[i] * scale) : 0.0f;
                if (!approx_eq(y[i], expected, 1e-4f)) {
                    std::cerr << "FAIL [dropout=0.5 forward] y[" << i << "]=" << y[i]
                              << " expected=" << expected << " mask=" << (int)reserve[i] << "\n";
                    ok = false;
                }
            }
        }
        if (ok) {
            std::vector<float> dy(count);
            for (int i=0; i<count; ++i) dy[i] = static_cast<float>((i%4)-1);
            std::vector<float> dx(count, 0.f);
            auto r2 = cudnnDropoutBackward(handle, dropDesc, dyDesc, dy.data(),
                                           dxDesc, dx.data(), reserve.data(), reserve.size());
            ok = (r2 == CUDNN_STATUS_SUCCESS);
            if (ok) {
                float scale = 2.0f;
                for (int i=0; i<count && ok; ++i) {
                    float expected = reserve[i] ? (dy[i] * scale) : 0.0f;
                    if (!approx_eq(dx[i], expected, 1e-4f)) {
                        std::cerr << "FAIL [dropout=0.5 backward] dx[" << i << "]=" << dx[i]
                                  << " expected=" << expected << " mask=" << (int)reserve[i] << "\n";
                        ok = false;
                    }
                }
            }
        }
        if (ok) { std::cout << "PASS [dropout=0.5 consistency]\n"; ++pass; }
        else { std::cerr << "FAIL [dropout=0.5] status=" << r << "\n"; }
        cudnnDestroyDropoutDescriptor(dropDesc);
    }

    // ── Test 5: Null pointer rejection ──────────────────────────────────
    ++total;
    {
        auto r = cudnnDropoutForward(handle, nullptr, nullptr, nullptr,
                                     nullptr, nullptr, nullptr, 0);
        if (r == CUDNN_STATUS_BAD_PARAM) {
            std::cout << "PASS [Null pointer rejected]\n"; ++pass;
        } else {
            std::cerr << "FAIL [Null pointer] status=" << r << "\n";
        }
    }

    // ── Test 6: states, restore, ownership ──────────────────────────────
    ++total;
    {
        size_t ss = 0;
        bool ok = cudnnDropoutGetStatesSize(handle, &ss) == CUDNN_STATUS_SUCCESS && ss > 0;
        // the caller's buffer; the descriptors below must not free it
        unsigned char* states = static_cast<unsigned char*>(std::calloc(ss, 1));
        cudnnDropoutDescriptor_t a, b;
        cudnnCreateDropoutDescriptor(&a);
        cudnnCreateDropoutDescriptor(&b);
        ok = ok && cudnnRestoreDropoutDescriptor(b, handle, 0.5f, states, ss, 0ULL) == CUDNN_STATUS_BAD_PARAM;
        ok = ok && cudnnSetDropoutDescriptor(a, handle, 0.5f, states, ss, 777ULL) == CUDNN_STATUS_SUCCESS;
        const std::vector<unsigned char> saved(states, states + ss);
        std::vector<float> ya(count), yb(count), y1(count);
        std::vector<uint8_t> ma(count), mb(count), m1(count);
        ok = ok && cudnnDropoutForward(handle, a, xDesc, x.data(), yDesc, ya.data(), ma.data(), ma.size()) == CUDNN_STATUS_SUCCESS;
        // the call moved the generator on in the caller's buffer; the saved state goes back to where it was
        ok = ok && std::memcmp(states, saved.data(), ss) != 0;
        std::memcpy(states, saved.data(), ss);
        ok = ok && cudnnRestoreDropoutDescriptor(b, handle, 0.5f, states, ss, 1ULL) == CUDNN_STATUS_SUCCESS;
        ok = ok && cudnnDropoutForward(handle, b, xDesc, x.data(), yDesc, yb.data(), mb.data(), mb.size()) == CUDNN_STATUS_SUCCESS;
        // a descriptor set with the seed the restore was passed gives another mask
        cudnnDropoutDescriptor_t c;
        cudnnCreateDropoutDescriptor(&c);
        cudnnSetDropoutDescriptor(c, handle, 0.5f, nullptr, 0, 1ULL);
        ok = ok && cudnnDropoutForward(handle, c, xDesc, x.data(), yDesc, y1.data(), m1.data(), m1.size()) == CUDNN_STATUS_SUCCESS;
        int kept = 0;
        for (int i = 0; i < count; ++i) kept += ma[i];
        ok = ok && ma == mb && ya == yb && ma != m1 && kept > 0 && kept < count;
        cudnnDestroyDropoutDescriptor(a);
        cudnnDestroyDropoutDescriptor(b);
        cudnnDestroyDropoutDescriptor(c);
        std::free(states);   // still the caller's: a double free here if a destroy freed it
        if (ok) { std::cout << "PASS [states, restore, caller-owned buffer]\n"; ++pass; }
        else { std::cerr << "FAIL [states, restore] kept=" << kept << "\n"; }
    }

    // ── Test 7: rate, fresh masks, doubles, layouts, contract ────────────
    ++total;
    {
        const int n = 2, c = 5, h = 40, w = 50, all = n * c * h * w;
        cudnnTensorDescriptor_t planes, pixels;
        cudnnCreateTensorDescriptor(&planes);
        cudnnCreateTensorDescriptor(&pixels);
        cudnnSetTensor4dDescriptor(planes, CUDNN_TENSOR_NCHW, CUDNN_DATA_DOUBLE, n, c, h, w);
        cudnnSetTensor4dDescriptor(pixels, CUDNN_TENSOR_NHWC, CUDNN_DATA_DOUBLE, n, c, h, w);
        std::vector<double> in(all), a(all), b(all), again(all), back(all);
        for (int i = 0; i < all; ++i) in[i] = 1.0 + i;
        std::vector<uint8_t> mask(all);
        cudnnDropoutDescriptor_t d;
        cudnnCreateDropoutDescriptor(&d);
        const float rate = 0.3f;
        const double scale = 1.0 / (1.0 - rate);
        bool ok = cudnnSetDropoutDescriptor(d, handle, rate, nullptr, 0, 5) == CUDNN_STATUS_SUCCESS;
        ok = ok && cudnnDropoutForward(handle, d, planes, in.data(), planes, a.data(), mask.data(), mask.size()) == CUDNN_STATUS_SUCCESS;
        ok = ok && cudnnDropoutBackward(handle, d, planes, in.data(), planes, back.data(), mask.data(), mask.size()) == CUDNN_STATUS_SUCCESS;
        ok = ok && cudnnDropoutForward(handle, d, planes, in.data(), planes, again.data(), mask.data(), mask.size()) == CUDNN_STATUS_SUCCESS;
        cudnnSetDropoutDescriptor(d, handle, rate, nullptr, 0, 5);
        ok = ok && cudnnDropoutForward(handle, d, planes, in.data(), pixels, b.data(), mask.data(), mask.size()) == CUDNN_STATUS_SUCCESS;
        int kept = 0, wrong = 0;
        for (int i = 0; i < all; ++i) {
            kept += a[i] != 0;
            wrong += a[i] != 0 && std::abs(a[i] - in[i] * scale) > 1e-6 * in[i];
        }
        for (int k = 0; k < n; ++k) for (int j = 0; j < c; ++j) for (int y = 0; y < h; ++y) for (int x2 = 0; x2 < w; ++x2)
            wrong += a[((k * c + j) * h + y) * w + x2] != b[((k * h + y) * w + x2) * c + j];
        const bool rateOk = std::abs(kept / double(all) - 0.7) < 0.02;   // 4 deviations
        float p = 0; void* states = &p;
        ok = ok && cudnnGetDropoutDescriptor(d, handle, &p, &states, nullptr) == CUDNN_STATUS_SUCCESS && p == rate && !states;
        ok = ok && cudnnDropoutForward(handle, d, planes, in.data(), planes, a.data(), mask.data(), mask.size() - 1) == CUDNN_STATUS_BAD_PARAM;
        ok = ok && cudnnSetDropoutDescriptor(d, handle, 1.5f, nullptr, 0, 5) == CUDNN_STATUS_BAD_PARAM;
        if (ok && !wrong && rateOk && back == a && again != a) { std::cout << "PASS [rate, masks, doubles, layouts]\n"; ++pass; }
        else std::cerr << "FAIL [rate, masks, doubles, layouts] ok=" << ok << " wrong=" << wrong << " kept=" << kept << "/" << all << "\n";
        cudnnDestroyDropoutDescriptor(d);
        cudnnDestroyTensorDescriptor(planes);
        cudnnDestroyTensorDescriptor(pixels);
    }

    cudnnDestroyTensorDescriptor(xDesc);
    cudnnDestroyTensorDescriptor(yDesc);
    cudnnDestroyTensorDescriptor(dyDesc);
    cudnnDestroyTensorDescriptor(dxDesc);
    cudnnDestroy(handle);

    std::cout << "\n" << pass << "/" << total << " tests passed.\n";
    return (pass == total) ? 0 : 1;
}
