// L3 int4/GGUF: block-quant dequant kernels (Q8_0/Q4_0/Q4_1), native quantized
// Literal storage (~4.5 bits/weight resident), a memory-mapped GGUF loader on a
// synthesized file, and an int4 weight flowing through the engine — a matmul fed
// a Q4_0 parameter equals the matmul of its dequantized f32 (the engine
// dequantizes on use, so results are identical, not approximate).

#include "vgre/xla/gguf.h"
#include "vgre/xla/hlo.h"
#include "vgre/xla/quant.h"
#include "vgre/xla/quant_gemm.h"

#include <cstdint>
#include <cstdio>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <vector>

using namespace vgre::xla;

static int g_fail = 0;
#define CHECK(cond, msg)                                                   \
    do {                                                                   \
        if (!(cond)) {                                                     \
            std::printf("FAIL: %s  (%s:%d)\n", (msg), __FILE__, __LINE__); \
            ++g_fail;                                                      \
        }                                                                  \
    } while (0)

// ── byte builders (little-endian) ───────────────────────────────────────────
static void u16(std::vector<uint8_t>& b, uint16_t v) { b.push_back(v & 0xFF); b.push_back(v >> 8); }
static void u32(std::vector<uint8_t>& b, uint32_t v) { for (int i = 0; i < 4; ++i) b.push_back((v >> (8 * i)) & 0xFF); }
static void u64(std::vector<uint8_t>& b, uint64_t v) { for (int i = 0; i < 8; ++i) b.push_back((v >> (8 * i)) & 0xFF); }
static void f32b(std::vector<uint8_t>& b, float f) { uint8_t t[4]; std::memcpy(t, &f, 4); b.insert(b.end(), t, t + 4); }
static void gstr(std::vector<uint8_t>& b, const std::string& s) { u64(b, s.size()); b.insert(b.end(), s.begin(), s.end()); }

// Build a Q4_0 block (18 B): f16 scale d, then 16 bytes packing 32 nibbles.
// element j (0..15) = lo nibble of qs[j]; element j+16 = hi nibble. value=d*(n-8).
static std::vector<uint8_t> makeQ40Block(uint16_t d_f16, const int* nibbles /*32*/) {
    std::vector<uint8_t> blk;
    u16(blk, d_f16);
    for (int j = 0; j < 16; ++j)
        blk.push_back((uint8_t)((nibbles[j] & 0xF) | ((nibbles[j + 16] & 0xF) << 4)));
    return blk;
}

int main() {
    // ── 1. Block dequant kernels ────────────────────────────────────────────
    {
        // Q8_0: d=0.5 (f16 0x3800), qs[i]=i-16 → x_i = 0.5*(i-16)
        std::vector<uint8_t> blk; u16(blk, 0x3800);
        for (int i = 0; i < 32; ++i) blk.push_back((uint8_t)(int8_t)(i - 16));
        float out[32];
        dequant_q8_0(blk.data(), 32, out);
        bool ok = true;
        for (int i = 0; i < 32; ++i) ok &= (out[i] == 0.5f * (i - 16));
        CHECK(ok, "Q8_0 dequant");
    }
    {
        int nib[32];
        for (int j = 0; j < 16; ++j) { nib[j] = j; nib[j + 16] = 15 - j; }
        auto blk = makeQ40Block(0x3C00 /*d=1.0*/, nib);  // value = 1.0*(n-8)
        float out[32];
        dequant_q4_0(blk.data(), 32, out);
        bool ok = true;
        for (int j = 0; j < 16; ++j) { ok &= (out[j] == j - 8); ok &= (out[j + 16] == (15 - j) - 8); }
        CHECK(ok, "Q4_0 dequant");
        CHECK(quantStorageBytes(2, 32) == 18 && quantBlockBytes(2) == 18, "Q4_0 block size");
    }

    // ── 2. Native quantized Literal storage + toF32 + footprint ─────────────
    {
        int nib[32];
        for (int j = 0; j < 32; ++j) nib[j] = (j * 5) & 0xF;
        auto blk = makeQ40Block(0x3C00, nib);
        Literal q; q.shape = Shape{{4, 8}}; q.dtype = DType::Q4_0; q.quant = blk;
        CHECK(q.numel() == 32, "quant numel from shape");
        CHECK(q.storageBytes() == 18, "Q4_0 resident = 18 B for 32 weights (~4.5 bit/wt)");
        CHECK(q.storageBytes() * 7 < 32 * 4, "int4 well under fp32 footprint");

        Literal f = q.toF32();
        float ref[32];
        dequant_q4_0(blk.data(), 32, ref);
        bool ok = (f.dtype == DType::F32 && f.data.size() == 32 && f.shape.dims == q.shape.dims);
        for (int i = 0; i < 32; ++i) ok &= (f.data[i] == ref[i]);
        CHECK(ok, "Q4_0 Literal toF32 matches kernel");
        CHECK(q.at(5) == ref[5] && q.at(20) == ref[20], "Q4_0 element accessor");
    }

    // ── 3. Memory-mapped GGUF loader on a synthesized file ──────────────────
    {
        namespace fs = std::filesystem;
        fs::path path = fs::temp_directory_path() / "vgre_test.gguf";

        // tensor data blob: w_f32[2,3]=24B, w_q8[32]=34B, w_q4[32]=18B, w_q5[32]=22B
        std::vector<uint8_t> blob;
        for (float v : {1.f, 2.f, 3.f, 4.f, 5.f, 6.f}) f32b(blob, v);  // w_f32 @0
        u16(blob, 0x3800);                                             // w_q8 @24, d=0.5
        for (int i = 0; i < 32; ++i) blob.push_back((uint8_t)(int8_t)(i - 16));
        {                                                              // w_q4 @58, d=1.0
            int nib[32];
            for (int j = 0; j < 16; ++j) { nib[j] = j; nib[j + 16] = 15 - j; }
            auto blk = makeQ40Block(0x3C00, nib);
            blob.insert(blob.end(), blk.begin(), blk.end());
        }
        std::vector<uint8_t> q5(22, 0);
        q5[0] = 0x00; q5[1] = 0x3C;  // d = 1.0
        const uint32_t qh = 0x00010001;  // high bit set for element 0 and element 16
        std::memcpy(q5.data() + 2, &qh, sizeof(qh));
        for (int j = 0; j < 16; ++j)
            q5[6 + j] = static_cast<uint8_t>(j | ((15 - j) << 4));
        blob.insert(blob.end(), q5.begin(), q5.end());

        std::vector<uint8_t> h;
        h.insert(h.end(), {'G', 'G', 'U', 'F'});
        u32(h, 3);          // version
        u64(h, 4);          // tensor count
        u64(h, 3);          // kv count
        // kv: string, alignment(u32), array<u32>
        gstr(h, "general.architecture"); u32(h, 8 /*STRING*/); gstr(h, "llama");
        gstr(h, "general.alignment");    u32(h, 4 /*U32*/);    u32(h, 32);
        gstr(h, "test.arr");             u32(h, 9 /*ARRAY*/);  u32(h, 4 /*U32*/); u64(h, 3); u32(h, 1); u32(h, 2); u32(h, 3);
        // tensor infos
        gstr(h, "w_f32"); u32(h, 2); u64(h, 3); u64(h, 2); u32(h, 0 /*F32*/);  u64(h, 0);
        gstr(h, "w_q8");  u32(h, 1); u64(h, 32);            u32(h, 8 /*Q8_0*/); u64(h, 24);
        gstr(h, "w_q4");  u32(h, 1); u64(h, 32);            u32(h, 2 /*Q4_0*/); u64(h, 58);
        gstr(h, "w_q5");  u32(h, 1); u64(h, 32);            u32(h, 6 /*Q5_0*/); u64(h, 76);
        while (h.size() % 32 != 0) h.push_back(0);  // align data blob to 32

        {
            std::ofstream f(path, std::ios::binary | std::ios::trunc);
            f.write(reinterpret_cast<char*>(h.data()), (std::streamsize)h.size());
            f.write(reinterpret_cast<char*>(blob.data()), (std::streamsize)blob.size());
        }

        auto g = GGUF::open(path.string());
        CHECK(g != nullptr, "open synthesized GGUF");
        if (g) {
            CHECK(g->version() == 3, "GGUF version 3");
            CHECK(g->names().size() == 4, "4 tensors listed");
            CHECK(g->metadataString("general.architecture") == "llama", "string metadata");
            const auto* qi = g->info("w_q4");
            CHECK(qi && qi->ggml_type == 2 && qi->shape == std::vector<int64_t>{32}, "w_q4 info");

            Literal l;
            CHECK(g->load("w_f32", l) && l.shape.dims == (std::vector<int64_t>{2, 3}), "load f32 shape");
            CHECK(l.data == (std::vector<float>{1, 2, 3, 4, 5, 6}), "f32 values");

            CHECK(g->load("w_q8", l), "load q8 (dequant)");
            bool q8ok = (l.data.size() == 32);
            for (int i = 0; i < 32; ++i) q8ok &= (l.data[i] == 0.5f * (i - 16));
            CHECK(q8ok, "Q8_0 dequantized on load");

            // keepNative keeps Q4_0 at 18 B; toF32 reproduces it.
            Literal nat;
            CHECK(g->load("w_q4", nat, /*keepNative=*/true), "load q4 native");
            CHECK(nat.dtype == DType::Q4_0 && nat.storageBytes() == 18, "Q4_0 kept native (18 B)");
            Literal deq; CHECK(g->load("w_q4", deq), "load q4 dequant");
            CHECK(nat.toF32().data == deq.data, "native Q4_0 toF32 == dequant-on-load");

            CHECK(g->load("w_q5", l), "load Q5_0 (dequant)");
            CHECK(l.data.size() == 32 && l.data[0] == 0.0f && l.data[16] == 15.0f &&
                  l.data[1] == -15.0f && l.data[31] == -16.0f,
                  "Q5_0 high-bit planes and signed range dequantize correctly");
            CHECK(quantBlockBytes(6) == 22 && quantStorageBytes(6, 32) == 22,
                  "Q5_0 block geometry");

            CHECK(!g->load("nope", l), "missing tensor → false");
        }
        fs::remove(path);
        CHECK(GGUF::open("/no/such.gguf") == nullptr, "missing file → nullptr");
    }

    // ── 3b. K-quant super-blocks (Q4_K/Q6_K): hand-constructed → known values ─
    {
        CHECK(quantBlockBytes(12) == 144 && quantBlockElems(12) == 256, "Q4_K block geometry");
        CHECK(quantBlockBytes(14) == 210 && quantBlockElems(14) == 256, "Q6_K block geometry");

        // Q4_K [144 B]: d=1.0, dmin=0, all sub-block scales=2, all 4-bit quants=1
        //   → value = d·scale·q4 − dmin·min = 1·2·1 = 2.0 for all 256.
        std::vector<uint8_t> q4k(144, 0);
        q4k[0] = 0x00; q4k[1] = 0x3C;         // d = f16(1.0) = 0x3C00 (LE) at [0:2]
        // dmin stays 0 (f16 0.0); scales[4..16) = 2; qs[16..144) = 0x11
        for (int i = 4; i < 16; ++i) q4k[i] = 2;
        for (int i = 16; i < 144; ++i) q4k[i] = 0x11;
        Literal lq4k; lq4k.shape = Shape{{1, 256}}; lq4k.dtype = DType::Q4_K; lq4k.quant = q4k;
        CHECK(lq4k.numel() == 256 && lq4k.storageBytes() == 144, "Q4_K Literal geometry");
        Literal f4 = lq4k.toF32();
        bool q4ok = f4.data.size() == 256;
        for (float v : f4.data) q4ok &= (std::fabs(v - 2.0f) < 1e-5f);
        CHECK(q4ok, "Q4_K dequant → known value 2.0");

        // Q6_K [210 B]: ql=0, qh=0, scales=1, d=0.5 → q6=(0)-32=-32; value=0.5·1·−32=−16.
        std::vector<uint8_t> q6k(210, 0);
        for (int i = 192; i < 208; ++i) q6k[i] = 1;   // int8 scales = 1
        q6k[208] = 0x00; q6k[209] = 0x38;             // d = f16(0.5) = 0x3800 (LE)
        Literal lq6k; lq6k.shape = Shape{{1, 256}}; lq6k.dtype = DType::Q6_K; lq6k.quant = q6k;
        CHECK(lq6k.storageBytes() == 210, "Q6_K Literal footprint");
        Literal f6 = lq6k.toF32();
        bool q6ok = f6.data.size() == 256;
        for (float v : f6.data) q6ok &= (std::fabs(v - (-16.0f)) < 1e-4f);
        CHECK(q6ok, "Q6_K dequant → known value -16.0");
    }

    // ── 3c. Q8_0 dequant-inside-GEMM: vector widening preserves exact order ──
    {
        constexpr int M = 8, N = 256, K = 64;
        constexpr int blocksPerRow = N / kQK;
        constexpr int bytesPerRow = blocksPerRow * 34;
        std::vector<uint8_t> weights((size_t)K * bytesPerRow);
        for (int k = 0; k < K; ++k) {
            for (int b = 0; b < blocksPerRow; ++b) {
                uint8_t* block = weights.data() + (size_t)k * bytesPerRow + b * 34;
                const uint16_t scale = ((k + b) & 1) ? 0x3000 : 0x3400;  // 0.125 / 0.25
                std::memcpy(block, &scale, sizeof(scale));
                for (int c = 0; c < kQK; ++c) {
                    const int q = ((k * 17 + b * 29 + c * 11) % 255) - 127;
                    const int8_t signedQ = static_cast<int8_t>(q);
                    std::memcpy(block + 2 + c, &signedQ, sizeof(signedQ));
                }
            }
        }
        std::vector<float> x((size_t)M * K), got((size_t)M * N), reference((size_t)M * N);
        for (int m = 0; m < M; ++m)
            for (int k = 0; k < K; ++k)
                x[(size_t)m * K + k] = (float)(((m * 7 + k * 3) % 17) - 8) * 0.125f;

        CHECK(gemm_q(M, N, K, x.data(), weights.data(), 8, got.data()),
              "Q8_0 quantized GEMM accepts aligned columns");
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                float sum = 0.0f;
                for (int k = 0; k < K; ++k) {
                    const uint8_t* block = weights.data() + (size_t)k * bytesPerRow + (n / kQK) * 34;
                    uint16_t scaleBits;
                    int8_t q;
                    std::memcpy(&scaleBits, block, sizeof(scaleBits));
                    std::memcpy(&q, block + 2 + n % kQK, sizeof(q));
                    const float w = f16_to_f32(scaleBits) * (float)q;
                    sum += x[(size_t)m * K + k] * w;
                }
                reference[(size_t)m * N + n] = sum;
            }
        }
        CHECK(got == reference,
              "Q8_0 vectorized block decode matches scalar fp32 reduction exactly");
    }

    // ── 3d. Q4_0/Q4_1 SIMD nibble expansion matches the scalar decoder ──
    {
        constexpr int M = 5, N = 96, K = 40;
        std::vector<float> x((size_t)M * K);
        for (size_t i = 0; i < x.size(); ++i)
            x[i] = (float)((int)(i % 19) - 9) * 0.0625f;

        for (const int ggmlType : {2, 3}) {
            const int blockBytes = quantBlockBytes(ggmlType);
            const int blocksPerRow = N / kQK;
            const int bytesPerRow = blocksPerRow * blockBytes;
            std::vector<uint8_t> weights((size_t)K * bytesPerRow);
            for (int k = 0; k < K; ++k) {
                for (int b = 0; b < blocksPerRow; ++b) {
                    uint8_t* block = weights.data() + (size_t)k * bytesPerRow +
                                     (size_t)b * blockBytes;
                    const uint16_t scale = ((k + b) & 1) ? 0x3000 : 0x3400;
                    std::memcpy(block, &scale, sizeof(scale));
                    uint8_t* q = block + (ggmlType == 3 ? 4 : 2);
                    if (ggmlType == 3) {
                        const uint16_t min = 0x2c00;  // 0.0625
                        std::memcpy(block + 2, &min, sizeof(min));
                    }
                    for (int j = 0; j < kQK / 2; ++j) {
                        const uint8_t lo = (uint8_t)((k * 3 + b * 5 + j * 7) & 0x0f);
                        const uint8_t hi = (uint8_t)((k * 11 + b * 13 + j * 3) & 0x0f);
                        q[j] = (uint8_t)(lo | (hi << 4));
                    }
                }
            }

            std::vector<float> got((size_t)M * N), reference((size_t)M * N);
            CHECK(gemm_q(M, N, K, x.data(), weights.data(), ggmlType, got.data()),
                  ggmlType == 2 ? "Q4_0 quantized GEMM runs" : "Q4_1 quantized GEMM runs");
            std::vector<float> decoded((size_t)N);
            for (int k = 0; k < K; ++k) {
                CHECK(dequantBlock(ggmlType,
                                   weights.data() + (size_t)k * bytesPerRow,
                                   N, decoded.data()),
                      "scalar Q4 reference decoder accepts a complete row");
                for (int m = 0; m < M; ++m) {
                    for (int n = 0; n < N; ++n)
                        reference[(size_t)m * N + n] +=
                            x[(size_t)m * K + k] * decoded[(size_t)n];
                }
            }
            CHECK(got == reference,
                  ggmlType == 2 ? "Q4_0 SIMD decode matches scalar result exactly"
                                : "Q4_1 SIMD decode matches scalar result exactly");
        }
    }

    // ── 3e. Q5_0 SIMD high-bit-plane expansion matches the scalar decoder ──
    {
        constexpr int M = 4, N = 128, K = 24;
        constexpr int blockBytes = 22;
        constexpr int blocksPerRow = N / kQK;
        constexpr int bytesPerRow = blocksPerRow * blockBytes;
        std::vector<uint8_t> weights((size_t)K * bytesPerRow);
        for (int k = 0; k < K; ++k) {
            for (int b = 0; b < blocksPerRow; ++b) {
                uint8_t* block = weights.data() + (size_t)k * bytesPerRow +
                                 (size_t)b * blockBytes;
                const uint16_t scale = ((k + b) & 1) ? 0x3000 : 0x3400;
                const uint32_t highBits =
                    0x9e3779b9u * (uint32_t)(k + 1) ^ (0x85ebca6bu * (uint32_t)(b + 3));
                std::memcpy(block, &scale, sizeof(scale));
                std::memcpy(block + 2, &highBits, sizeof(highBits));
                for (int j = 0; j < kQK / 2; ++j) {
                    const uint8_t lo = (uint8_t)((k * 3 + b * 5 + j * 7) & 0x0f);
                    const uint8_t hi = (uint8_t)((k * 11 + b * 13 + j * 3) & 0x0f);
                    block[6 + j] = (uint8_t)(lo | (hi << 4));
                }
            }
        }

        std::vector<float> x((size_t)M * K), got((size_t)M * N), reference((size_t)M * N);
        for (size_t i = 0; i < x.size(); ++i)
            x[i] = (float)((int)(i % 23) - 11) * 0.0625f;
        CHECK(gemm_q(M, N, K, x.data(), weights.data(), 6, got.data()),
              "Q5_0 quantized GEMM accepts aligned columns");

        std::vector<float> decoded((size_t)N);
        for (int k = 0; k < K; ++k) {
            CHECK(dequantBlock(6, weights.data() + (size_t)k * bytesPerRow,
                               N, decoded.data()),
                  "scalar Q5_0 reference decoder accepts a complete row");
            for (int m = 0; m < M; ++m) {
                for (int n = 0; n < N; ++n)
                    reference[(size_t)m * N + n] +=
                        x[(size_t)m * K + k] * decoded[(size_t)n];
            }
        }
        CHECK(got == reference,
              "Q5_0 SIMD high-bit decode matches scalar result exactly");
    }

    // ── 3f. Q4_K SIMD nibble decoding preserves per-subblock scales/mins ──
    {
        constexpr int M = 3, N = 512, K = 12;
        constexpr int blockBytes = 144;
        constexpr int blocksPerRow = N / kQK_K;
        constexpr int bytesPerRow = blocksPerRow * blockBytes;
        std::vector<uint8_t> weights((size_t)K * bytesPerRow);
        for (int k = 0; k < K; ++k) {
            for (int b = 0; b < blocksPerRow; ++b) {
                uint8_t* block = weights.data() + (size_t)k * bytesPerRow +
                                 (size_t)b * blockBytes;
                const uint16_t scale = ((k + b) & 1) ? 0x3000 : 0x3400;
                const uint16_t min = 0x2c00;
                std::memcpy(block, &scale, sizeof(scale));
                std::memcpy(block + 2, &min, sizeof(min));
                for (int i = 0; i < 12; ++i)
                    block[4 + i] = (uint8_t)((k * 17 + b * 29 + i * 31) & 0xff);
                for (int i = 0; i < 128; ++i)
                    block[16 + i] = (uint8_t)((k * 43 + b * 71 + i * 19) & 0xff);
            }
        }

        std::vector<float> x((size_t)M * K), got((size_t)M * N), reference((size_t)M * N);
        for (size_t i = 0; i < x.size(); ++i)
            x[i] = (float)((int)(i % 13) - 6) * 0.125f;
        CHECK(gemm_q(M, N, K, x.data(), weights.data(), 12, got.data()),
              "Q4_K quantized GEMM accepts aligned columns");

        std::vector<float> decoded((size_t)N);
        for (int k = 0; k < K; ++k) {
            CHECK(dequantBlock(12, weights.data() + (size_t)k * bytesPerRow,
                               N, decoded.data()),
                  "scalar Q4_K reference decoder accepts a complete row");
            for (int m = 0; m < M; ++m) {
                for (int n = 0; n < N; ++n)
                    reference[(size_t)m * N + n] +=
                        x[(size_t)m * K + k] * decoded[(size_t)n];
            }
        }
        CHECK(got == reference,
              "Q4_K SIMD subblock decode matches scalar result exactly");
    }

    // ── 3g. Q6_K SIMD low/high bit planes and signed scales match scalar ──
    {
        constexpr int M = 2, N = 512, K = 5;
        constexpr int blockBytes = 210;
        constexpr int blocksPerRow = N / kQK_K;
        constexpr int bytesPerRow = blocksPerRow * blockBytes;
        std::vector<uint8_t> weights((size_t)K * bytesPerRow);
        for (int k = 0; k < K; ++k) {
            for (int b = 0; b < blocksPerRow; ++b) {
                uint8_t* block = weights.data() + (size_t)k * bytesPerRow +
                                 (size_t)b * blockBytes;
                for (int i = 0; i < 128; ++i)
                    block[i] = (uint8_t)(k * 37 + b * 61 + i * 17);
                for (int i = 0; i < 64; ++i)
                    block[128 + i] = (uint8_t)(k * 23 + b * 47 + i * 29);
                for (int i = 0; i < 16; ++i)
                    block[192 + i] = (uint8_t)((k * 19 + b * 31 + i * 43) & 0xff);
                const uint16_t scale = 0x2800;  // 0.03125
                std::memcpy(block + 208, &scale, sizeof(scale));
            }
        }

        std::vector<float> x((size_t)M * K), got((size_t)M * N), reference((size_t)M * N);
        for (size_t i = 0; i < x.size(); ++i)
            x[i] = (float)((int)(i % 11) - 5) * 0.125f;
        CHECK(gemm_q(M, N, K, x.data(), weights.data(), 14, got.data()),
              "Q6_K quantized GEMM accepts aligned columns");

        std::vector<float> decoded((size_t)N);
        for (int k = 0; k < K; ++k) {
            CHECK(dequantBlock(14, weights.data() + (size_t)k * bytesPerRow,
                               N, decoded.data()),
                  "scalar Q6_K reference decoder accepts a complete row");
            for (int m = 0; m < M; ++m) {
                for (int n = 0; n < N; ++n)
                    reference[(size_t)m * N + n] +=
                        x[(size_t)m * K + k] * decoded[(size_t)n];
            }
        }
        CHECK(got == reference,
              "Q6_K SIMD superblock decode matches scalar result exactly");
    }

    // ── 4. int4 weight through the engine: Q4_0 param == its dequant f32 ─────
    {
        int nib[32];
        for (int j = 0; j < 32; ++j) nib[j] = (j * 3 + 1) & 0xF;
        auto blk = makeQ40Block(0x3C00, nib);
        Literal Wq; Wq.shape = Shape{{4, 8}}; Wq.dtype = DType::Q4_0; Wq.quant = blk;  // [4,8] weight
        Literal Wf = Wq.toF32();

        std::vector<float> X;  // [8,3] activations
        for (int i = 0; i < 24; ++i) X.push_back((float)((i % 7) - 3) * 0.25f);
        Literal Xl = Literal::make({{8, 3}}, X);

        HloModule m;
        int w = m.parameter(0, Shape{{4, 8}});
        int x = m.parameter(1, Shape{{8, 3}});
        m.dot(w, x);
        Literal ref = m.evaluate({Wf, Xl});           // f32 weight
        Literal got = m.evaluate({Wq, Xl});           // Q4_0 weight (engine dequants on use)
        CHECK(got.data == ref.data, "Q4_0-param matmul identical to dequantized-f32 matmul");
        CHECK(Wq.storageBytes() < Wf.storageBytes(), "Q4_0 weight smaller than f32 weight");
    }

    if (g_fail == 0) { std::printf("test_gguf_quant: ALL CHECKS PASSED\n"); return 0; }
    std::printf("test_gguf_quant: %d FAILURE(S)\n", g_fail);
    return 1;
}
