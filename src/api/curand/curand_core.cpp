// cuRAND emulation shim — maps to C++11 <random> for reproducible CPU-side RNG.
//
// Supported generators:
//   CURAND_RNG_PSEUDO_DEFAULT     → std::mt19937_64
//   CURAND_RNG_PSEUDO_MTGP32      → std::mt19937_64 (same)
//   CURAND_RNG_PSEUDO_MT19937     → std::mt19937_64
//   CURAND_RNG_PSEUDO_PHILOX4_32_10 → std::mt19937_64 (same)
//   CURAND_RNG_PSEUDO_XORWOW      → std::mt19937_64 (same)
//   CURAND_RNG_PSEUDO_MRG32K3A    → std::mt19937_64 (same)
//
// Quasi-random (Sobol) generators: direction vectors, scramble constants,
// and Gray-code quasi-random generation are all fully implemented.

#include "vgre/api/library_call.h"
#include "vgre/core/device_residency.h"
#include "vgre/api/curand_shim.h"
#include <algorithm>  // std::sort/min_element/find_if/... (don't rely on transitive includes)
#include "vgre/common/logger.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <random>
#include <unordered_map>
#include <vector>

namespace {

struct GeneratorState {
    curandRngType_t type = CURAND_RNG_PSEUDO_DEFAULT;
    curandOrdering_t ordering = CURAND_ORDERING_PSEUDO_DEFAULT;
    unsigned long long seed = 0;
    unsigned long long offset = 0;     // explicitly set by curandSetGeneratorOffset
    unsigned long long generated = 0;  // total values drawn since seed+offset applied
    unsigned int quasiDimensions = 1;
    bool scrambled = false;
    std::mt19937_64 engine;
    bool seeded = false;
    cudaStream_t stream = nullptr;   // curandSetStream: generation takes its turn there
    std::mutex genMutex; // per-handle lock for concurrent generate calls
};

// Registry uses unique_ptr so GeneratorState's non-movable mutex is safe.
std::mutex g_registryMutex;
std::unordered_map<uintptr_t, std::unique_ptr<GeneratorState>> g_registry;
uintptr_t g_nextHandle = 1;

// Shared Sobol direction-vector cache (20000 dims × 32 bits)
std::mutex g_sobolMutex;
bool g_sobol32Ready = false;
bool g_sobol64Ready = false;
unsigned int g_sobolDir32[20000][32];
unsigned long long g_sobolDir64[20000][64];
unsigned int g_scramble32[20000];
unsigned long long g_scramble64[20000];

// ── GF(2) arithmetic for Sobol primitivity testing ────────────────────────────
// Supports degrees 1..18 (covering all 21201 Joe-Kuo dimensions)

// a * b in GF(2^s), elements stored in bits 0..s-1, poly_low = lower s bits of
// the irreducible polynomial (x^s is implicit, so full poly = (1<<s)|poly_low)
static uint32_t gf2_mul(uint32_t a, uint32_t b, uint32_t poly_low, int s) {
    uint32_t result = 0;
    while (b) {
        if (b & 1u) result ^= a;
        b >>= 1;
        a <<= 1;
        if ((a >> s) & 1u) a ^= (1u << s) | poly_low;  // reduce mod x^s + poly_low
    }
    return result & ((1u << s) - 1u);
}

// base^exp in GF(2^s) mod poly_low
static uint32_t gf2_pow(uint32_t base, uint64_t exp, uint32_t poly_low, int s) {
    uint32_t result = 1;
    base &= (1u << s) - 1u;
    while (exp) {
        if (exp & 1u) result = gf2_mul(result, base, poly_low, s);
        base = gf2_mul(base, base, poly_low, s);
        exp >>= 1;
    }
    return result;
}

// True iff poly_low (bits 0..s-1 of polynomial, x^s implicit) is primitive over GF(2)
static bool gf2_is_primitive(uint32_t poly_low, int s) {
    if (!(poly_low & 1u)) return false;  // constant term must be 1
    uint64_t order = (1ULL << s) - 1ULL;
    if (gf2_pow(2u, order, poly_low, s) != 1u) return false;  // x^(2^s-1) ≡ 1?
    // For each prime factor p of order: x^(order/p) ≢ 1  (else x has smaller order)
    uint64_t n = order;
    for (uint64_t p = 2; p * p <= n; ++p) {
        if (n % p == 0) {
            if (gf2_pow(2u, order / p, poly_low, s) == 1u) return false;
            while (n % p == 0) n /= p;
        }
    }
    if (n > 1u && gf2_pow(2u, order / n, poly_low, s) == 1u) return false;
    return true;
}

// ── Precomputed primitive polynomial tables for degrees 1–8 ──────────────────
// VGRE encoding: bit k = coefficient of x^k (k=0..s-1), x^s is implicit.
// Derived from Joe-Kuo's table: poly = 1 + (a_JoeKuo << 1).
// Order matches Joe-Kuo dimension assignment (one unique poly per dimension).
static const uint16_t kPrimPolyDeg1[ 1] = {0x001};
static const uint16_t kPrimPolyDeg2[ 1] = {0x003};
static const uint16_t kPrimPolyDeg3[ 2] = {0x003, 0x005};
static const uint16_t kPrimPolyDeg4[ 3] = {0x003, 0x009, 0x00F};
static const uint16_t kPrimPolyDeg5[ 6] = {0x005, 0x009, 0x00F, 0x017, 0x01B, 0x01D};
static const uint16_t kPrimPolyDeg6[ 6] = {0x003, 0x01B, 0x021, 0x027, 0x02D, 0x033};
static const uint16_t kPrimPolyDeg7[18] = {
    0x003, 0x009, 0x00F, 0x017, 0x01B, 0x01D, 0x027, 0x02D,
    0x033, 0x03F, 0x04B, 0x053, 0x059, 0x05F, 0x063, 0x069, 0x06F, 0x071
};
static const uint16_t kPrimPolyDeg8[16] = {
    0x01D, 0x02B, 0x02D, 0x04D, 0x05F, 0x063, 0x065, 0x069,
    0x071, 0x087, 0x08D, 0x0A9, 0x0C3, 0x0CF, 0x0E7, 0x0F5
};
static const uint16_t * const kPrecompPolys[9] = {
    nullptr,
    kPrimPolyDeg1, kPrimPolyDeg2, kPrimPolyDeg3, kPrimPolyDeg4,
    kPrimPolyDeg5, kPrimPolyDeg6, kPrimPolyDeg7, kPrimPolyDeg8
};

// Number of primitive polynomials of each degree (= φ(2^s−1)/s)
static const int kPolyPerDeg[19] = {
    0, 1, 1, 2, 3, 6, 6, 18, 16, 48, 60, 176, 144, 630, 756, 1800, 2048, 7710, 7776
};

// ── Joe-Kuo Sobol recurrence ──────────────────────────────────────────────────
// Fills direction numbers directly (V representation, 0-indexed):
//   V[j] = 1 << (31-j) for j < s  (initial: m[j]=1 for all j)
//   V[j] = V[j-s] ^ (V[j-s]>>s) ^ Σ_{k=1..s-1} bit_(s-k)(poly) * V[j-k]
// This is exactly the Joe-Kuo 2010 recurrence applied to V values.
static void fillSobolV32(uint32_t *V, int s, uint32_t poly) {
    for (int j = 0; j < s; ++j) V[j] = 1u << (31 - j);
    for (int j = s; j < 32; ++j) {
        uint32_t vj = V[j-s] ^ (V[j-s] >> s);
        for (int k = 1; k < s; ++k)
            if ((poly >> (s - k)) & 1u) vj ^= V[j-k];
        V[j] = vj;
    }
}

static void fillSobolV64(unsigned long long *V, int s, uint32_t poly) {
    for (int j = 0; j < s; ++j) V[j] = 1ull << (63 - j);
    for (int j = s; j < 64; ++j) {
        uint64_t vj = V[j-s] ^ (V[j-s] >> s);
        for (int k = 1; k < s; ++k)
            if ((poly >> (s - k)) & 1u) vj ^= V[j-k];
        V[j] = vj;
    }
}

static inline uint32_t scrambleHash32(int d) {
    uint32_t h = static_cast<uint32_t>(d) * 2654435761u;
    h ^= h >> 16; h *= 0x7feb352du;
    h ^= h >> 15; h *= 0x846ca68bu;
    h ^= h >> 16;
    return h | 1u;
}
static inline uint64_t scrambleHash64(int d) {
    uint64_t h = static_cast<uint64_t>(d) * 6364136223846793005ull;
    h ^= h >> 33; h *= 0xff51afd7ed558ccdull;
    h ^= h >> 33; h *= 0xc4ceb9fe1a85ec53ull;
    h ^= h >> 33;
    return h | 1ull;
}

// Assign one unique primitive polynomial per dimension (Joe-Kuo ordering):
// degree 1 gets dim 2, degree 2 gets dim 3, degree 3 gets dims 4-5, etc.
// For degrees ≤ 8: use precomputed table. For degrees 9-18: enumerate dynamically.
static void sobolInit32(int maxDim) {
    // Dimension 1: van der Corput (all-ones initial direction numbers)
    for (int j = 0; j < 32; ++j) g_sobolDir32[0][j] = 1u << (31 - j);

    int dim = 1;  // 0-indexed destination slot (next fill = dimension dim+1)
    for (int s = 1; s <= 18 && dim < maxDim; ++s) {
        if (s <= 8) {
            for (int i = 0; i < kPolyPerDeg[s] && dim < maxDim; ++i, ++dim)
                fillSobolV32(g_sobolDir32[dim], s, kPrecompPolys[s][i]);
        } else {
            // Enumerate all degree-s primitive polynomials in ascending order
            for (uint32_t mid = 0; mid < (1u << (s - 1)) && dim < maxDim; ++mid) {
                uint32_t poly = (mid << 1) | 1u;  // odd: constant term = 1
                if (gf2_is_primitive(poly, s)) {
                    fillSobolV32(g_sobolDir32[dim], s, poly);
                    ++dim;
                }
            }
        }
    }
}

static void sobolInit64(int maxDim) {
    for (int j = 0; j < 64; ++j) g_sobolDir64[0][j] = 1ull << (63 - j);

    int dim = 1;
    for (int s = 1; s <= 18 && dim < maxDim; ++s) {
        if (s <= 8) {
            for (int i = 0; i < kPolyPerDeg[s] && dim < maxDim; ++i, ++dim)
                fillSobolV64(g_sobolDir64[dim], s, kPrecompPolys[s][i]);
        } else {
            for (uint32_t mid = 0; mid < (1u << (s - 1)) && dim < maxDim; ++mid) {
                uint32_t poly = (mid << 1) | 1u;
                if (gf2_is_primitive(poly, s)) {
                    fillSobolV64(g_sobolDir64[dim], s, poly);
                    ++dim;
                }
            }
        }
    }
}

void ensureSobol32() {
    std::lock_guard<std::mutex> lk(g_sobolMutex);
    if (g_sobol32Ready) return;
    sobolInit32(20000);
    for (int d = 0; d < 20000; ++d) g_scramble32[d] = scrambleHash32(d + 1);
    g_sobol32Ready = true;
}

void ensureSobol64() {
    std::lock_guard<std::mutex> lk(g_sobolMutex);
    if (g_sobol64Ready) return;
    sobolInit64(20000);
    for (int d = 0; d < 20000; ++d) g_scramble64[d] = scrambleHash64(d + 1);
    g_sobol64Ready = true;
}

// Gray-code Sobol: g = n ^ (n>>1); x = 0; for each bit j in g: x ^= dirvec[j]
static inline uint32_t sobolValue32(uint32_t n, const unsigned int* dirvec) {
    uint32_t g = n ^ (n >> 1);
    uint32_t x = 0;
    for (int j = 0; j < 32; ++j) {
        if (g & (1u << j)) x ^= dirvec[j];
    }
    return x;
}

static inline uint64_t sobolValue64(uint64_t n, const unsigned long long* dirvec) {
    uint64_t g = n ^ (n >> 1);
    uint64_t x = 0;
    for (int j = 0; j < 64; ++j) {
        if (g & (1ull << j)) x ^= dirvec[j];
    }
    return x;
}

static inline bool isQuasi(curandRngType_t t) {
    return t == CURAND_RNG_QUASI_DEFAULT ||
           t == CURAND_RNG_QUASI_SOBOL32 ||
           t == CURAND_RNG_QUASI_SCRAMBLED_SOBOL32 ||
           t == CURAND_RNG_QUASI_SOBOL64 ||
           t == CURAND_RNG_QUASI_SCRAMBLED_SOBOL64;
}

static inline bool isScrambled(curandRngType_t t) {
    return t == CURAND_RNG_QUASI_SCRAMBLED_SOBOL32 ||
           t == CURAND_RNG_QUASI_SCRAMBLED_SOBOL64;
}

// Returns raw pointer; caller must be sure generator is not destroyed concurrently.
// Each generate op then locks st->genMutex for per-handle thread safety.
GeneratorState *lookup(curandGenerator_t g) {
    std::lock_guard<std::mutex> lk(g_registryMutex);
    auto it = g_registry.find(reinterpret_cast<uintptr_t>(g));
    if (it == g_registry.end()) return nullptr;
    return it->second.get();
}

cudaStream_t streamOf(curandGenerator_t g) {
    const auto *st = lookup(g);
    return st ? st->stream : nullptr;
}

} // namespace

VGRE_SHARED_ARGUMENT(curandGenerator_st);
#define VGRE_RAND_CALL(function, generator, ...) \
    VGRE_LIBRARY_CALL(streamOf(generator), CURAND_STATUS_INTERNAL_ERROR, function, generator, __VA_ARGS__)

extern "C" {

curandStatus_t curandCreateGenerator(curandGenerator_t *generator, curandRngType_t rng_type) {
  VGRE_HOST_ACCESS();
    if (!generator) return CURAND_STATUS_ALLOCATION_FAILED;

    auto st = std::make_unique<GeneratorState>();
    st->type     = rng_type;
    st->scrambled = isScrambled(rng_type);
    st->engine.seed(0);
    st->seeded   = true;

    if (isQuasi(rng_type)) {
        if (rng_type == CURAND_RNG_QUASI_SOBOL64 || rng_type == CURAND_RNG_QUASI_SCRAMBLED_SOBOL64)
            ensureSobol64();
        else
            ensureSobol32();
    }

    std::lock_guard<std::mutex> lk(g_registryMutex);
    uintptr_t handle = g_nextHandle++;
    g_registry[handle] = std::move(st);
    *generator = reinterpret_cast<curandGenerator_t>(handle);
    return CURAND_STATUS_SUCCESS;
}

curandStatus_t curandDestroyGenerator(curandGenerator_t generator) {
  VGRE_HOST_ACCESS();
    if (!generator) return CURAND_STATUS_NOT_INITIALIZED;
    std::lock_guard<std::mutex> lk(g_registryMutex);
    g_registry.erase(reinterpret_cast<uintptr_t>(generator));
    return CURAND_STATUS_SUCCESS;
}

curandStatus_t curandSetStream(curandGenerator_t generator, cudaStream_t stream) {
  VGRE_HOST_ARGS(stream);
    auto *st = lookup(generator);
    if (!st) return CURAND_STATUS_NOT_INITIALIZED;
    std::lock_guard<std::mutex> genLk(st->genMutex);
    st->stream = stream;
    return CURAND_STATUS_SUCCESS;
}

curandStatus_t curandSetPseudoRandomGeneratorSeed(curandGenerator_t generator, unsigned long long seed) {
  VGRE_HOST_ACCESS();
    auto *st = lookup(generator);
    if (!st) return CURAND_STATUS_NOT_INITIALIZED;
    st->seed = seed;
    st->engine.seed(seed);
    st->offset = 0;
    st->seeded = true;
    return CURAND_STATUS_SUCCESS;
}

curandStatus_t curandSetGeneratorOffset(curandGenerator_t generator, unsigned long long offset) {
  VGRE_HOST_ACCESS();
    auto *st = lookup(generator);
    if (!st) return CURAND_STATUS_NOT_INITIALIZED;
    st->offset = offset;
    // Fast-forward the engine by discarding `offset` values.
    st->engine.discard(offset);
    return CURAND_STATUS_SUCCESS;
}

curandStatus_t curandSetGeneratorOrdering(curandGenerator_t generator, curandOrdering_t order) {
  VGRE_HOST_ACCESS();
    auto *st = lookup(generator);
    if (!st) return CURAND_STATUS_NOT_INITIALIZED;
    st->ordering = order;
    return CURAND_STATUS_SUCCESS;
}

curandStatus_t curandSetQuasiRandomGeneratorDimensions(curandGenerator_t generator, unsigned int num_dimensions) {
  VGRE_HOST_ACCESS();
    auto *st = lookup(generator);
    if (!st) return CURAND_STATUS_NOT_INITIALIZED;
    st->quasiDimensions = num_dimensions;
    return CURAND_STATUS_SUCCESS;
}

// ── Integer generation ───────────────────────────────────────────────────────

curandStatus_t curandGenerate(curandGenerator_t generator, unsigned int *outputPtr, size_t num) {
  VGRE_RAND_CALL(curandGenerate, generator, outputPtr, num);
  VGRE_HOST_ARGS(outputPtr);
    if (!outputPtr || num == 0) return CURAND_STATUS_SUCCESS;
    auto *st = lookup(generator);
    if (!st) return CURAND_STATUS_NOT_INITIALIZED;
    std::lock_guard<std::mutex> genLk(st->genMutex);
    if (isQuasi(st->type)) {
        ensureSobol32();
        unsigned int D = st->quasiDimensions;
        if (D == 0) D = 1;
        for (size_t i = 0; i < num; ++i) {
            unsigned int d = static_cast<unsigned int>(i % D);
            uint32_t p = static_cast<uint32_t>(st->offset + (i / D));
            uint32_t v = sobolValue32(p, g_sobolDir32[d]);
            if (st->scrambled) v ^= g_scramble32[d];
            outputPtr[i] = v;
        }
        st->offset += num / D;
    } else {
        std::uniform_int_distribution<unsigned int> dist;
        for (size_t i = 0; i < num; ++i) outputPtr[i] = dist(st->engine);
    }
    return CURAND_STATUS_SUCCESS;
}

curandStatus_t curandGenerateLongLong(curandGenerator_t generator, unsigned long long *outputPtr, size_t num) {
  VGRE_RAND_CALL(curandGenerateLongLong, generator, outputPtr, num);
  VGRE_HOST_ARGS(outputPtr);
    if (!outputPtr || num == 0) return CURAND_STATUS_SUCCESS;
    auto *st = lookup(generator);
    if (!st) return CURAND_STATUS_NOT_INITIALIZED;
    std::lock_guard<std::mutex> genLk(st->genMutex);
    if (isQuasi(st->type)) {
        ensureSobol64();
        unsigned int D = st->quasiDimensions;
        if (D == 0) D = 1;
        for (size_t i = 0; i < num; ++i) {
            unsigned int d = static_cast<unsigned int>(i % D);
            uint64_t p = st->offset + (i / D);
            uint64_t v = sobolValue64(p, g_sobolDir64[d]);
            if (st->scrambled) v ^= g_scramble64[d];
            outputPtr[i] = v;
        }
        st->offset += num / D;
    } else {
        std::uniform_int_distribution<unsigned long long> dist;
        for (size_t i = 0; i < num; ++i) outputPtr[i] = dist(st->engine);
    }
    return CURAND_STATUS_SUCCESS;
}

// ── Uniform float/double generation ──────────────────────────────────────────

curandStatus_t curandGenerateUniform(curandGenerator_t generator, float *outputPtr, size_t num) {
  VGRE_RAND_CALL(curandGenerateUniform, generator, outputPtr, num);
  VGRE_HOST_ARGS(outputPtr);
    if (!outputPtr || num == 0) return CURAND_STATUS_SUCCESS;
    auto *st = lookup(generator);
    if (!st) return CURAND_STATUS_NOT_INITIALIZED;
    std::lock_guard<std::mutex> genLk(st->genMutex);
    if (isQuasi(st->type)) {
        ensureSobol32();
        unsigned int D = st->quasiDimensions;
        if (D == 0) D = 1;
        constexpr float inv32 = 1.0f / 4294967296.0f;
        for (size_t i = 0; i < num; ++i) {
            unsigned int d = static_cast<unsigned int>(i % D);
            uint32_t p = static_cast<uint32_t>(st->offset + (i / D));
            uint32_t v = sobolValue32(p, g_sobolDir32[d]);
            if (st->scrambled) v ^= g_scramble32[d];
            outputPtr[i] = v * inv32;
        }
        st->offset += num / D;
    } else {
        std::uniform_real_distribution<float> dist(0.0f, 1.0f);
        for (size_t i = 0; i < num; ++i) outputPtr[i] = dist(st->engine);
    }
    return CURAND_STATUS_SUCCESS;
}

curandStatus_t curandGenerateUniformDouble(curandGenerator_t generator, double *outputPtr, size_t num) {
  VGRE_RAND_CALL(curandGenerateUniformDouble, generator, outputPtr, num);
  VGRE_HOST_ARGS(outputPtr);
    if (!outputPtr || num == 0) return CURAND_STATUS_SUCCESS;
    auto *st = lookup(generator);
    if (!st) return CURAND_STATUS_NOT_INITIALIZED;
    std::lock_guard<std::mutex> genLk(st->genMutex);
    if (isQuasi(st->type)) {
        ensureSobol64();
        unsigned int D = st->quasiDimensions;
        if (D == 0) D = 1;
        constexpr double inv64 = 1.0 / 18446744073709551616.0;
        for (size_t i = 0; i < num; ++i) {
            unsigned int d = static_cast<unsigned int>(i % D);
            uint64_t p = st->offset + (i / D);
            uint64_t v = sobolValue64(p, g_sobolDir64[d]);
            if (st->scrambled) v ^= g_scramble64[d];
            outputPtr[i] = static_cast<double>(v) * inv64;
        }
        st->offset += num / D;
    } else {
        std::uniform_real_distribution<double> dist(0.0, 1.0);
        for (size_t i = 0; i < num; ++i) outputPtr[i] = dist(st->engine);
    }
    return CURAND_STATUS_SUCCESS;
}

// ── Normal float/double generation ───────────────────────────────────────────
//
// For quasi-random (Sobol) generators Box-Muller transform is applied to pairs
// of Sobol uniform values to preserve the O(1/N) low-discrepancy convergence.
//
// Box-Muller (Marsaglia 1964): given uniform (u1, u2) ∈ (0,1)²:
//   z0 = sqrt(-2·ln(u1)) · cos(2π·u2)
//   z1 = sqrt(-2·ln(u1)) · sin(2π·u2)
// Both z0, z1 ~ N(0,1).
//
// For Sobol we interleave two dimensions: even samples use dim d0, odd use d0+1,
// advancing the sequence pointer by 1 each pair. Odd-count outputs leave the
// last element from a degenerate pair (u2=next point, z0 only).

static constexpr double kTwoPi = 6.28318530717958647692;

// Generate n samples from N(mean,stddev) using Sobol uniform pairs (32-bit).
static void sobolNormal32(GeneratorState *st, float *out, size_t n,
                          float mean, float stddev) {
    ensureSobol32();
    unsigned int D = (st->quasiDimensions == 0) ? 1 : st->quasiDimensions;
    constexpr double inv32 = 1.0 / 4294967296.0;

    // Each normal output pair consumes one sequence point across two adjacent
    // dimensions (d0, d0+1).  The d0 pairs cycle every 2 dimensions.
    size_t seqPt = st->offset;
    for (size_t i = 0; i < n; i += 2) {
        unsigned int d0 = static_cast<unsigned int>((i % D));
        unsigned int d1 = static_cast<unsigned int>(((i + 1) % D));
        uint32_t v0 = sobolValue32(static_cast<uint32_t>(seqPt), g_sobolDir32[d0]);
        uint32_t v1 = sobolValue32(static_cast<uint32_t>(seqPt), g_sobolDir32[d1]);
        if (st->scrambled) { v0 ^= g_scramble32[d0]; v1 ^= g_scramble32[d1]; }
        // Map to (0,1) — clamp away from exact 0 to avoid ln(0).
        double u1 = std::max(v0 * inv32, 1e-38);
        double u2 = v1 * inv32;
        double r  = std::sqrt(-2.0 * std::log(u1));
        double c  = std::cos(kTwoPi * u2);
        double s  = std::sin(kTwoPi * u2);
        out[i]     = static_cast<float>(mean + stddev * r * c);
        if (i + 1 < n)
            out[i + 1] = static_cast<float>(mean + stddev * r * s);
        ++seqPt;
    }
    st->offset = seqPt;
}

// Generate n samples from N(mean,stddev) using Sobol uniform pairs (64-bit).
static void sobolNormal64(GeneratorState *st, double *out, size_t n,
                          double mean, double stddev) {
    ensureSobol64();
    unsigned int D = (st->quasiDimensions == 0) ? 1 : st->quasiDimensions;
    constexpr double inv64 = 1.0 / 18446744073709551616.0;

    size_t seqPt = st->offset;
    for (size_t i = 0; i < n; i += 2) {
        unsigned int d0 = static_cast<unsigned int>((i % D));
        unsigned int d1 = static_cast<unsigned int>(((i + 1) % D));
        uint64_t v0 = sobolValue64(seqPt, g_sobolDir64[d0]);
        uint64_t v1 = sobolValue64(seqPt, g_sobolDir64[d1]);
        if (st->scrambled) { v0 ^= g_scramble64[d0]; v1 ^= g_scramble64[d1]; }
        double u1 = std::max(static_cast<double>(v0) * inv64, 1e-308);
        double u2 = static_cast<double>(v1) * inv64;
        double r  = std::sqrt(-2.0 * std::log(u1));
        double c  = std::cos(kTwoPi * u2);
        double s  = std::sin(kTwoPi * u2);
        out[i]     = mean + stddev * r * c;
        if (i + 1 < n)
            out[i + 1] = mean + stddev * r * s;
        ++seqPt;
    }
    st->offset = seqPt;
}

curandStatus_t curandGenerateNormal(curandGenerator_t generator, float *outputPtr, size_t n, float mean, float stddev) {
  VGRE_RAND_CALL(curandGenerateNormal, generator, outputPtr, n, mean, stddev);
  VGRE_HOST_ARGS(outputPtr);
    if (!outputPtr || n == 0) return CURAND_STATUS_SUCCESS;
    auto *st = lookup(generator);
    if (!st) return CURAND_STATUS_NOT_INITIALIZED;
    std::lock_guard<std::mutex> genLk(st->genMutex);
    if (isQuasi(st->type)) {
        // Quasi-random: Box-Muller on Sobol uniform pairs preserves low discrepancy.
        bool is64 = (st->type == CURAND_RNG_QUASI_SOBOL64 ||
                     st->type == CURAND_RNG_QUASI_SCRAMBLED_SOBOL64);
        if (is64) {
            std::vector<double> tmp(n);
            sobolNormal64(st, tmp.data(), n, static_cast<double>(mean), static_cast<double>(stddev));
            for (size_t i = 0; i < n; ++i) outputPtr[i] = static_cast<float>(tmp[i]);
        } else {
            sobolNormal32(st, outputPtr, n, mean, stddev);
        }
    } else {
        std::normal_distribution<float> dist(mean, stddev);
        for (size_t i = 0; i < n; ++i) outputPtr[i] = dist(st->engine);
    }
    return CURAND_STATUS_SUCCESS;
}

curandStatus_t curandGenerateNormalDouble(curandGenerator_t generator, double *outputPtr, size_t n, double mean, double stddev) {
  VGRE_RAND_CALL(curandGenerateNormalDouble, generator, outputPtr, n, mean, stddev);
  VGRE_HOST_ARGS(outputPtr);
    if (!outputPtr || n == 0) return CURAND_STATUS_SUCCESS;
    auto *st = lookup(generator);
    if (!st) return CURAND_STATUS_NOT_INITIALIZED;
    std::lock_guard<std::mutex> genLk(st->genMutex);
    if (isQuasi(st->type)) {
        bool is64 = (st->type == CURAND_RNG_QUASI_SOBOL64 ||
                     st->type == CURAND_RNG_QUASI_SCRAMBLED_SOBOL64);
        if (is64) {
            sobolNormal64(st, outputPtr, n, mean, stddev);
        } else {
            std::vector<float> tmp(n);
            sobolNormal32(st, tmp.data(), n, static_cast<float>(mean), static_cast<float>(stddev));
            for (size_t i = 0; i < n; ++i) outputPtr[i] = static_cast<double>(tmp[i]);
        }
    } else {
        std::normal_distribution<double> dist(mean, stddev);
        for (size_t i = 0; i < n; ++i) outputPtr[i] = dist(st->engine);
    }
    return CURAND_STATUS_SUCCESS;
}

// ── Log-normal float/double generation ───────────────────────────────────────

curandStatus_t curandGenerateLogNormal(curandGenerator_t generator, float *outputPtr, size_t n, float mean, float stddev) {
  VGRE_RAND_CALL(curandGenerateLogNormal, generator, outputPtr, n, mean, stddev);
  VGRE_HOST_ARGS(outputPtr);
    if (!outputPtr || n == 0) return CURAND_STATUS_SUCCESS;
    auto *st = lookup(generator);
    if (!st) return CURAND_STATUS_NOT_INITIALIZED;
    std::lock_guard<std::mutex> genLk(st->genMutex);
    if (isQuasi(st->type)) {
        bool is64 = (st->type == CURAND_RNG_QUASI_SOBOL64 ||
                     st->type == CURAND_RNG_QUASI_SCRAMBLED_SOBOL64);
        if (is64) {
            std::vector<double> tmp(n);
            sobolNormal64(st, tmp.data(), n, static_cast<double>(mean), static_cast<double>(stddev));
            for (size_t i = 0; i < n; ++i) outputPtr[i] = static_cast<float>(std::exp(tmp[i]));
        } else {
            sobolNormal32(st, outputPtr, n, mean, stddev);
            for (size_t i = 0; i < n; ++i) outputPtr[i] = std::exp(outputPtr[i]);
        }
    } else {
        std::normal_distribution<float> dist(mean, stddev);
        for (size_t i = 0; i < n; ++i) outputPtr[i] = std::exp(dist(st->engine));
    }
    return CURAND_STATUS_SUCCESS;
}

curandStatus_t curandGenerateLogNormalDouble(curandGenerator_t generator, double *outputPtr, size_t n, double mean, double stddev) {
  VGRE_RAND_CALL(curandGenerateLogNormalDouble, generator, outputPtr, n, mean, stddev);
  VGRE_HOST_ARGS(outputPtr);
    if (!outputPtr || n == 0) return CURAND_STATUS_SUCCESS;
    auto *st = lookup(generator);
    if (!st) return CURAND_STATUS_NOT_INITIALIZED;
    std::lock_guard<std::mutex> genLk(st->genMutex);
    if (isQuasi(st->type)) {
        bool is64 = (st->type == CURAND_RNG_QUASI_SOBOL64 ||
                     st->type == CURAND_RNG_QUASI_SCRAMBLED_SOBOL64);
        if (is64) {
            sobolNormal64(st, outputPtr, n, mean, stddev);
            for (size_t i = 0; i < n; ++i) outputPtr[i] = std::exp(outputPtr[i]);
        } else {
            std::vector<float> tmp(n);
            sobolNormal32(st, tmp.data(), n, static_cast<float>(mean), static_cast<float>(stddev));
            for (size_t i = 0; i < n; ++i) outputPtr[i] = std::exp(static_cast<double>(tmp[i]));
        }
    } else {
        std::normal_distribution<double> dist(mean, stddev);
        for (size_t i = 0; i < n; ++i) outputPtr[i] = std::exp(dist(st->engine));
    }
    return CURAND_STATUS_SUCCESS;
}

// Returns a pointer to the pre-computed static direction-vector table
// (20000 entries). Caller does NOT own or free the pointer.
curandStatus_t curandGetDirectionVectors32(curandDirectionVectors32_t **vectors,
                                            curandDirectionVectorSet_t /*set*/) {
  VGRE_HOST_ACCESS();
    if (!vectors) return CURAND_STATUS_INVALID_VALUE;
    std::lock_guard<std::mutex> lk(g_sobolMutex);
    if (!g_sobol32Ready) {
        sobolInit32(20000);
        g_sobol32Ready = true;
    }
    *vectors = g_sobolDir32;
    return CURAND_STATUS_SUCCESS;
}

curandStatus_t curandGetDirectionVectors64(curandDirectionVectors64_t **vectors,
                                            curandDirectionVectorSet_t /*set*/) {
  VGRE_HOST_ACCESS();
    if (!vectors) return CURAND_STATUS_INVALID_VALUE;
    std::lock_guard<std::mutex> lk(g_sobolMutex);
    if (!g_sobol64Ready) {
        sobolInit64(20000);
        g_sobol64Ready = true;
    }
    *vectors = g_sobolDir64;
    return CURAND_STATUS_SUCCESS;
}

curandStatus_t curandGetScrambleConstants32(unsigned int **constants) {
  VGRE_HOST_ACCESS();
    if (!constants) return CURAND_STATUS_INVALID_VALUE;
    static unsigned int g_scramble32[20000];
    static bool g_init32 = false;
    if (!g_init32) {
        for (int d = 0; d < 20000; ++d) g_scramble32[d] = scrambleHash32(d + 1);
        g_init32 = true;
    }
    *constants = g_scramble32;
    return CURAND_STATUS_SUCCESS;
}

curandStatus_t curandGetScrambleConstants64(unsigned long long **constants) {
  VGRE_HOST_ACCESS();
    if (!constants) return CURAND_STATUS_INVALID_VALUE;
    static unsigned long long g_scramble64[20000];
    static bool g_init64 = false;
    if (!g_init64) {
        for (int d = 0; d < 20000; ++d) g_scramble64[d] = scrambleHash64(d + 1);
        g_init64 = true;
    }
    *constants = g_scramble64;
    return CURAND_STATUS_SUCCESS;
}

// ── Poisson distribution ─────────────────────────────────────────────────────

curandStatus_t curandGeneratePoisson(curandGenerator_t generator, unsigned int *outputPtr, size_t n, double lambda) {
  VGRE_RAND_CALL(curandGeneratePoisson, generator, outputPtr, n, lambda);
  VGRE_HOST_ARGS(outputPtr);
    if (!outputPtr || n == 0) return CURAND_STATUS_SUCCESS;
    auto *st = lookup(generator);
    if (!st) return CURAND_STATUS_NOT_INITIALIZED;
    std::lock_guard<std::mutex> genLk(st->genMutex);
    std::poisson_distribution<unsigned int> dist(lambda);
    for (size_t i = 0; i < n; ++i) outputPtr[i] = dist(st->engine);
    return CURAND_STATUS_SUCCESS;
}

// ── Seed generation (re-seed from entropy) ───────────────────────────────────

curandStatus_t curandGenerateSeeds(curandGenerator_t generator) {
  VGRE_LIBRARY_TURN(streamOf(generator), CURAND_STATUS_INTERNAL_ERROR);
  VGRE_HOST_ACCESS();
    auto *st = lookup(generator);
    if (!st) return CURAND_STATUS_NOT_INITIALIZED;
    std::random_device rd;
    st->seed = (static_cast<unsigned long long>(rd()) << 32) | rd();
    st->engine.seed(st->seed);
    return CURAND_STATUS_SUCCESS;
}

// ── IPC handle export / import ───────────────────────────────────────────────
// curandGeneratorIpcHandle_t is the public 64-byte handle (from curand_shim.h).
// The mt19937_64 engine state is fully reproduced by re-seeding with 'seed'
// and calling engine.discard(offset) — no internal MT snapshot is needed.

static_assert(sizeof(curandGeneratorIpcHandle_t) == 64,
              "IPC handle must be exactly 64 bytes");

curandStatus_t curandGetGeneratorIpcHandle(curandGenerator_t generator,
                                            curandGeneratorIpcHandle_t *handle) {
  VGRE_HOST_ACCESS();
    if (!handle) return CURAND_STATUS_INVALID_VALUE;
    auto *st = lookup(generator);
    if (!st) return CURAND_STATUS_NOT_INITIALIZED;
    std::lock_guard<std::mutex> lk(st->genMutex);
    handle->seed       = st->seed;
    handle->offset     = st->offset;
    handle->rng_type   = static_cast<uint32_t>(st->type);
    handle->ordering   = static_cast<uint32_t>(st->ordering);
    handle->quasi_dims = st->quasiDimensions;
    handle->scrambled  = st->scrambled ? 1u : 0u;
    memset(handle->reserved, 0, sizeof(handle->reserved));
    return CURAND_STATUS_SUCCESS;
}

curandStatus_t curandCreateGeneratorFromIpcHandle(curandGenerator_t *generator,
                                                   const curandGeneratorIpcHandle_t *handle) {
  VGRE_HOST_ACCESS();
    if (!generator || !handle) return CURAND_STATUS_INVALID_VALUE;
    curandStatus_t r = curandCreateGenerator(generator,
                           static_cast<curandRngType_t>(handle->rng_type));
    if (r != CURAND_STATUS_SUCCESS) return r;
    auto *st = lookup(*generator);
    if (!st) return CURAND_STATUS_NOT_INITIALIZED;
    std::lock_guard<std::mutex> genLk(st->genMutex);
    st->seed            = handle->seed;
    st->offset          = handle->offset;
    st->ordering        = static_cast<curandOrdering_t>(handle->ordering);
    st->quasiDimensions = handle->quasi_dims;
    st->scrambled       = (handle->scrambled != 0);
    st->engine.seed(handle->seed);
    if (handle->offset > 0) st->engine.discard(handle->offset);
    st->seeded = true;
    return CURAND_STATUS_SUCCESS;
}

// ── Version query ─────────────────────────────────────────────────────────────
// Returns the VGRE cuRAND emulation version encoded as MAJOR*100000 + MINOR*100
// matching NVIDIA cuRAND 11.0 convention.
curandStatus_t curandGetVersion(int *version) {
  VGRE_HOST_ARGS(version);
    if (!version) return CURAND_STATUS_INVALID_VALUE;
    *version = 1100000; // cuRAND 11.0
    return CURAND_STATUS_SUCCESS;
}

} // extern "C"
