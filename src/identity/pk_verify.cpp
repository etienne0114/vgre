// VGRE Identity — in-tree public-key signature verification. See pk_verify.h.

#include "vgre/identity/pk_verify.h"

#include "vgre/advanced/secure_channel.h"   // in-tree SHA-256

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

namespace vgre {
namespace identity {
namespace pk {

namespace {

// ── SHA-512 / SHA-384 (FIPS 180-4 §6.4) ─────────────────────────────────────
constexpr uint64_t kSha512K[80] = {
    0x428a2f98d728ae22ULL, 0x7137449123ef65cdULL, 0xb5c0fbcfec4d3b2fULL, 0xe9b5dba58189dbbcULL,
    0x3956c25bf348b538ULL, 0x59f111f1b605d019ULL, 0x923f82a4af194f9bULL, 0xab1c5ed5da6d8118ULL,
    0xd807aa98a3030242ULL, 0x12835b0145706fbeULL, 0x243185be4ee4b28cULL, 0x550c7dc3d5ffb4e2ULL,
    0x72be5d74f27b896fULL, 0x80deb1fe3b1696b1ULL, 0x9bdc06a725c71235ULL, 0xc19bf174cf692694ULL,
    0xe49b69c19ef14ad2ULL, 0xefbe4786384f25e3ULL, 0x0fc19dc68b8cd5b5ULL, 0x240ca1cc77ac9c65ULL,
    0x2de92c6f592b0275ULL, 0x4a7484aa6ea6e483ULL, 0x5cb0a9dcbd41fbd4ULL, 0x76f988da831153b5ULL,
    0x983e5152ee66dfabULL, 0xa831c66d2db43210ULL, 0xb00327c898fb213fULL, 0xbf597fc7beef0ee4ULL,
    0xc6e00bf33da88fc2ULL, 0xd5a79147930aa725ULL, 0x06ca6351e003826fULL, 0x142929670a0e6e70ULL,
    0x27b70a8546d22ffcULL, 0x2e1b21385c26c926ULL, 0x4d2c6dfc5ac42aedULL, 0x53380d139d95b3dfULL,
    0x650a73548baf63deULL, 0x766a0abb3c77b2a8ULL, 0x81c2c92e47edaee6ULL, 0x92722c851482353bULL,
    0xa2bfe8a14cf10364ULL, 0xa81a664bbc423001ULL, 0xc24b8b70d0f89791ULL, 0xc76c51a30654be30ULL,
    0xd192e819d6ef5218ULL, 0xd69906245565a910ULL, 0xf40e35855771202aULL, 0x106aa07032bbd1b8ULL,
    0x19a4c116b8d2d0c8ULL, 0x1e376c085141ab53ULL, 0x2748774cdf8eeb99ULL, 0x34b0bcb5e19b48a8ULL,
    0x391c0cb3c5c95a63ULL, 0x4ed8aa4ae3418acbULL, 0x5b9cca4f7763e373ULL, 0x682e6ff3d6b2b8a3ULL,
    0x748f82ee5defb2fcULL, 0x78a5636f43172f60ULL, 0x84c87814a1f0ab72ULL, 0x8cc702081a6439ecULL,
    0x90befffa23631e28ULL, 0xa4506cebde82bde9ULL, 0xbef9a3f7b2c67915ULL, 0xc67178f2e372532bULL,
    0xca273eceea26619cULL, 0xd186b8c721c0c207ULL, 0xeada7dd6cde0eb1eULL, 0xf57d4f7fee6ed178ULL,
    0x06f067aa72176fbaULL, 0x0a637dc5a2c898a6ULL, 0x113f9804bef90daeULL, 0x1b710b35131c471bULL,
    0x28db77f523047d84ULL, 0x32caab7b40c72493ULL, 0x3c9ebe0a15c9bebcULL, 0x431d67c49c100d4cULL,
    0x4cc5d4becb3e42b6ULL, 0x597f299cfc657e2aULL, 0x5fcb6fab3ad6faecULL, 0x6c44198c4a475817ULL,
};

inline uint64_t rotr64(uint64_t x, int n) { return (x >> n) | (x << (64 - n)); }

std::string sha512Family(const std::string& msg, bool is384) {
    uint64_t h[8];
    if (is384) {
        const uint64_t iv[8] = {0xcbbb9d5dc1059ed8ULL, 0x629a292a367cd507ULL, 0x9159015a3070dd17ULL,
                                0x152fecd8f70e5939ULL, 0x67332667ffc00b31ULL, 0x8eb44a8768581511ULL,
                                0xdb0c2e0d64f98fa7ULL, 0x47b5481dbefa4fa4ULL};
        std::memcpy(h, iv, sizeof(h));
    } else {
        const uint64_t iv[8] = {0x6a09e667f3bcc908ULL, 0xbb67ae8584caa73bULL, 0x3c6ef372fe94f82bULL,
                                0xa54ff53a5f1d36f1ULL, 0x510e527fade682d1ULL, 0x9b05688c2b3e6c1fULL,
                                0x1f83d9abfb41bd6bULL, 0x5be0cd19137e2179ULL};
        std::memcpy(h, iv, sizeof(h));
    }
    std::string m = msg;
    const uint64_t bitLen = (uint64_t)msg.size() * 8;
    m.push_back((char)0x80);
    while (m.size() % 128 != 112) m.push_back('\0');
    for (int i = 0; i < 8; ++i) m.push_back('\0');           // high 64 bits of the 128-bit length
    for (int i = 7; i >= 0; --i) m.push_back((char)((bitLen >> (8 * i)) & 0xFF));

    for (size_t off = 0; off < m.size(); off += 128) {
        uint64_t w[80];
        for (int t = 0; t < 16; ++t) {
            uint64_t v = 0;
            for (int b = 0; b < 8; ++b) v = (v << 8) | (uint8_t)m[off + t * 8 + b];
            w[t] = v;
        }
        for (int t = 16; t < 80; ++t) {
            const uint64_t s0 = rotr64(w[t - 15], 1) ^ rotr64(w[t - 15], 8) ^ (w[t - 15] >> 7);
            const uint64_t s1 = rotr64(w[t - 2], 19) ^ rotr64(w[t - 2], 61) ^ (w[t - 2] >> 6);
            w[t] = w[t - 16] + s0 + w[t - 7] + s1;
        }
        uint64_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int t = 0; t < 80; ++t) {
            const uint64_t S1 = rotr64(e, 14) ^ rotr64(e, 18) ^ rotr64(e, 41);
            const uint64_t ch = (e & f) ^ (~e & g);
            const uint64_t t1 = hh + S1 + ch + kSha512K[t] + w[t];
            const uint64_t S0 = rotr64(a, 28) ^ rotr64(a, 34) ^ rotr64(a, 39);
            const uint64_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint64_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }
    std::string out;
    const int words = is384 ? 6 : 8;
    for (int i = 0; i < words; ++i)
        for (int b = 7; b >= 0; --b) out.push_back((char)((h[i] >> (8 * b)) & 0xFF));
    return out;
}

// ── Fixed-width big integers (little-endian 32-bit limbs) ───────────────────
using Limbs = std::vector<uint32_t>;

std::string stripLeadingZeros(const std::string& be) {
    size_t i = 0;
    while (i < be.size() && be[i] == '\0') ++i;
    return be.substr(i);
}

// Big-endian bytes → k limbs. Returns false if the value does not fit.
bool fromBytes(const std::string& beIn, size_t k, Limbs& out) {
    const std::string be = stripLeadingZeros(beIn);
    if (be.size() > k * 4) return false;
    out.assign(k, 0);
    for (size_t i = 0; i < be.size(); ++i) {
        const size_t byteIdx = be.size() - 1 - i;      // i-th least-significant byte
        out[i / 4] |= (uint32_t)(uint8_t)be[byteIdx] << (8 * (i % 4));
    }
    return true;
}

Limbs fromHex(const char* hex, size_t k) {
    std::string be;
    const size_t n = std::strlen(hex);
    for (size_t i = 0; i + 1 < n; i += 2) {
        auto nib = [](char c) { return (c <= '9') ? c - '0' : (c | 0x20) - 'a' + 10; };
        be.push_back((char)((nib(hex[i]) << 4) | nib(hex[i + 1])));
    }
    Limbs out;
    fromBytes(be, k, out);
    return out;
}

std::string toBytes(const Limbs& a, size_t nbytes) {
    std::string be(nbytes, '\0');
    for (size_t i = 0; i < nbytes; ++i) {
        const size_t limb = i / 4;
        const uint8_t byte = limb < a.size() ? (uint8_t)(a[limb] >> (8 * (i % 4))) : 0;
        be[nbytes - 1 - i] = (char)byte;
    }
    return be;
}

int cmp(const Limbs& a, const Limbs& b) {
    for (size_t i = a.size(); i-- > 0;) {
        if (a[i] != b[i]) return a[i] < b[i] ? -1 : 1;
    }
    return 0;
}

bool isZero(const Limbs& a) {
    for (uint32_t v : a) if (v) return false;
    return true;
}

uint32_t addInPlace(Limbs& a, const Limbs& b) {
    uint64_t c = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        c += (uint64_t)a[i] + b[i];
        a[i] = (uint32_t)c;
        c >>= 32;
    }
    return (uint32_t)c;
}

uint32_t subInPlace(Limbs& a, const Limbs& b) {
    int64_t br = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        int64_t d = (int64_t)a[i] - b[i] - br;
        br = d < 0 ? 1 : 0;
        a[i] = (uint32_t)(d + (br << 32));
    }
    return (uint32_t)br;
}

size_t bitLength(const Limbs& a) {
    for (size_t i = a.size(); i-- > 0;) {
        if (a[i]) {
            size_t bits = 32;
            while (!(a[i] >> (bits - 1))) --bits;
            return i * 32 + bits;
        }
    }
    return 0;
}

inline bool bitAt(const Limbs& a, size_t i) { return (a[i / 32] >> (i % 32)) & 1u; }

// Montgomery arithmetic modulo an odd m (CIOS multiplication).
struct Mont {
    Limbs m;
    size_t k;
    uint32_t minv;   // -m^-1 mod 2^32
    Limbs r2;        // R^2 mod m, R = 2^(32k)
    Limbs one;       // R mod m (Montgomery form of 1)

    explicit Mont(const Limbs& mod) : m(mod), k(mod.size()) {
        uint32_t x = m[0];                     // Newton: x = m0^-1 mod 2^32
        for (int i = 0; i < 5; ++i) x *= 2u - m[0] * x;
        minv = (uint32_t)(0u - x);
        Limbs r(k, 0);
        r[0] = 1;
        for (size_t i = 0; i < 64 * k; ++i) {  // r = 2^(64k) mod m by doubling
            uint32_t carry = addInPlace(r, Limbs(r));
            if (carry || cmp(r, m) >= 0) subInPlace(r, m);
        }
        r2 = r;
        Limbs unit(k, 0);
        unit[0] = 1;
        one = mul(unit, r2);
    }

    Limbs mul(const Limbs& a, const Limbs& b) const {
        std::vector<uint64_t> t(k + 2, 0);
        for (size_t i = 0; i < k; ++i) {
            uint64_t c = 0;
            for (size_t j = 0; j < k; ++j) {
                const uint64_t s = t[j] + (uint64_t)a[j] * b[i] + c;
                t[j] = (uint32_t)s;
                c = s >> 32;
            }
            uint64_t s = t[k] + c;
            t[k] = (uint32_t)s;
            t[k + 1] = s >> 32;
            const uint32_t q = (uint32_t)t[0] * minv;
            s = t[0] + (uint64_t)q * m[0];
            c = s >> 32;
            for (size_t j = 1; j < k; ++j) {
                s = t[j] + (uint64_t)q * m[j] + c;
                t[j - 1] = (uint32_t)s;
                c = s >> 32;
            }
            s = t[k] + c;
            t[k - 1] = (uint32_t)s;
            t[k] = t[k + 1] + (s >> 32);
        }
        Limbs r(k);
        for (size_t i = 0; i < k; ++i) r[i] = (uint32_t)t[i];
        if (t[k] != 0 || cmp(r, m) >= 0) subInPlace(r, m);
        return r;
    }
    Limbs to(const Limbs& a) const { return mul(a, r2); }
    Limbs from(const Limbs& a) const {
        Limbs unit(k, 0);
        unit[0] = 1;
        return mul(a, unit);
    }
    Limbs add(const Limbs& a, const Limbs& b) const {
        Limbs r = a;
        if (addInPlace(r, b) || cmp(r, m) >= 0) subInPlace(r, m);
        return r;
    }
    Limbs sub(const Limbs& a, const Limbs& b) const {
        Limbs r = a;
        if (subInPlace(r, b)) addInPlace(r, m);
        return r;
    }
    // base (Montgomery form) ^ exp (plain integer) → Montgomery form.
    Limbs pow(const Limbs& base, const Limbs& exp) const {
        Limbs r = one;
        for (size_t i = bitLength(exp); i-- > 0;) {
            r = mul(r, r);
            if (bitAt(exp, i)) r = mul(r, base);
        }
        return r;
    }
};

// ── Hashes and PKCS#1 v1.5 ──────────────────────────────────────────────────
const std::string& digestInfoPrefix(Hash h) {
    static const std::string p256("\x30\x31\x30\x0d\x06\x09\x60\x86\x48\x01\x65\x03\x04\x02\x01\x05\x00\x04\x20", 19);
    static const std::string p384("\x30\x41\x30\x0d\x06\x09\x60\x86\x48\x01\x65\x03\x04\x02\x02\x05\x00\x04\x30", 19);
    static const std::string p512("\x30\x51\x30\x0d\x06\x09\x60\x86\x48\x01\x65\x03\x04\x02\x03\x05\x00\x04\x40", 19);
    return h == Hash::SHA256 ? p256 : h == Hash::SHA384 ? p384 : p512;
}

// ── NIST prime curves y^2 = x^3 - 3x + b ────────────────────────────────────
struct Curve {
    size_t k, bytes;
    Limbs p, n, b, gx, gy;
};

const Curve* curveByName(const std::string& name) {
    static const Curve p256{
        8, 32,
        fromHex("ffffffff00000001000000000000000000000000ffffffffffffffffffffffff", 8),
        fromHex("ffffffff00000000ffffffffffffffffbce6faada7179e84f3b9cac2fc632551", 8),
        fromHex("5ac635d8aa3a93e7b3ebbd55769886bc651d06b0cc53b0f63bce3c3e27d2604b", 8),
        fromHex("6b17d1f2e12c4247f8bce6e563a440f277037d812deb33a0f4a13945d898c296", 8),
        fromHex("4fe342e2fe1a7f9b8ee7eb4a7c0f9e162bce33576b315ececbb6406837bf51f5", 8)};
    static const Curve p384{
        12, 48,
        fromHex("fffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffeffffffff0000000000000000ffffffff", 12),
        fromHex("ffffffffffffffffffffffffffffffffffffffffffffffffc7634d81f4372ddf581a0db248b0a77aecec196accc52973", 12),
        fromHex("b3312fa7e23ee7e4988e056be3f82d19181d9c6efe8141120314088f5013875ac656398d8a2ed19d2a85c8edd3ec2aef", 12),
        fromHex("aa87ca22be8b05378eb1c71ef320ad746e1d3b628ba79b9859f741e082542a385502f25dbf55296c3a545e3872760ab7", 12),
        fromHex("3617de4a96262c6f5d9e98bf9292dc29f8f41dbd289a147ce9da3113b5f0b8c00a60b1ce1d7e819d7a431d7c90ea0e5f", 12)};
    if (name == "P-256") return &p256;
    if (name == "P-384") return &p384;
    return nullptr;
}

// Jacobian point with Montgomery-form coordinates; `inf` marks the identity.
struct Pt {
    Limbs X, Y, Z;
    bool inf = true;
};

struct Ec {
    const Curve& c;
    Mont f;   // arithmetic mod p
    explicit Ec(const Curve& cv) : c(cv), f(cv.p) {}

    Pt dbl(const Pt& P) const {
        if (P.inf || isZero(P.Y)) return Pt{};
        const Limbs delta = f.mul(P.Z, P.Z);
        const Limbs gamma = f.mul(P.Y, P.Y);
        const Limbs beta = f.mul(P.X, gamma);
        const Limbs t = f.mul(f.sub(P.X, delta), f.add(P.X, delta));
        const Limbs alpha = f.add(f.add(t, t), t);
        const Limbs beta4 = f.add(f.add(beta, beta), f.add(beta, beta));
        const Limbs beta8 = f.add(beta4, beta4);
        Pt R;
        R.inf = false;
        R.X = f.sub(f.mul(alpha, alpha), beta8);
        const Limbs yz = f.add(P.Y, P.Z);
        R.Z = f.sub(f.sub(f.mul(yz, yz), gamma), delta);
        Limbs g2 = f.mul(gamma, gamma);
        Limbs g8 = f.add(g2, g2); g8 = f.add(g8, g8); g8 = f.add(g8, g8);
        R.Y = f.sub(f.mul(alpha, f.sub(beta4, R.X)), g8);
        return R;
    }

    Pt add(const Pt& P, const Pt& Q) const {
        if (P.inf) return Q;
        if (Q.inf) return P;
        const Limbs z1z1 = f.mul(P.Z, P.Z), z2z2 = f.mul(Q.Z, Q.Z);
        const Limbs u1 = f.mul(P.X, z2z2), u2 = f.mul(Q.X, z1z1);
        const Limbs s1 = f.mul(f.mul(P.Y, Q.Z), z2z2);
        const Limbs s2 = f.mul(f.mul(Q.Y, P.Z), z1z1);
        const Limbs h = f.sub(u2, u1);
        const Limbs rr = f.sub(s2, s1);
        if (isZero(h)) {
            if (isZero(rr)) return dbl(P);
            return Pt{};                        // P = -Q
        }
        const Limbs h2 = f.add(h, h);
        const Limbs i = f.mul(h2, h2);
        const Limbs j = f.mul(h, i);
        const Limbs r = f.add(rr, rr);
        const Limbs v = f.mul(u1, i);
        Pt R;
        R.inf = false;
        R.X = f.sub(f.sub(f.mul(r, r), j), f.add(v, v));
        const Limbs s1j = f.mul(s1, j);
        R.Y = f.sub(f.mul(r, f.sub(v, R.X)), f.add(s1j, s1j));
        const Limbs zz = f.add(P.Z, Q.Z);
        R.Z = f.mul(f.sub(f.sub(f.mul(zz, zz), z1z1), z2z2), h);
        return R;
    }

    Pt affineToJacobian(const Limbs& x, const Limbs& y) const {
        Pt P;
        P.inf = false;
        P.X = f.to(x); P.Y = f.to(y); P.Z = f.one;
        return P;
    }

    bool onCurve(const Limbs& x, const Limbs& y) const {
        if (cmp(x, c.p) >= 0 || cmp(y, c.p) >= 0) return false;
        const Limbs X = f.to(x), Y = f.to(y);
        const Limbs x3 = f.mul(f.mul(X, X), X);
        const Limbs threeX = f.add(f.add(X, X), X);
        const Limbs rhs = f.add(f.sub(x3, threeX), f.to(c.b));
        return cmp(f.mul(Y, Y), rhs) == 0;
    }

    // u1·G + u2·Q (Shamir's trick); returns affine x (plain) or false at infinity.
    bool combinedX(const Limbs& u1, const Pt& G, const Limbs& u2, const Pt& Q, Limbs& xOut) const {
        const Pt GQ = add(G, Q);
        Pt R;
        const size_t bits = std::max(bitLength(u1), bitLength(u2));
        for (size_t i = bits; i-- > 0;) {
            R = dbl(R);
            const bool b1 = bitAt(u1, i), b2 = bitAt(u2, i);
            if (b1 && b2) R = add(R, GQ);
            else if (b1) R = add(R, G);
            else if (b2) R = add(R, Q);
        }
        if (R.inf) return false;
        Limbs pm2 = c.p;                         // Z^-1 = Z^(p-2)
        Limbs two(c.k, 0); two[0] = 2;
        subInPlace(pm2, two);
        const Limbs zinv = f.pow(R.Z, pm2);
        xOut = f.from(f.mul(R.X, f.mul(zinv, zinv)));
        return true;
    }
};

}  // namespace

std::string digest(Hash h, const std::string& msg) {
    if (h == Hash::SHA256) {
        uint8_t out[32];
        vgre::advanced::crypto::sha256(reinterpret_cast<const uint8_t*>(msg.data()), msg.size(), out);
        return std::string(reinterpret_cast<const char*>(out), 32);
    }
    return sha512Family(msg, h == Hash::SHA384);
}

bool rsaPkcs1v15Verify(const std::string& nIn, const std::string& eIn, Hash h,
                       const std::string& msg, const std::string& sigIn) {
    const std::string n = stripLeadingZeros(nIn);
    if (n.size() < 128 || n.size() > 1024) return false;          // 1024..8192-bit moduli
    if (((uint8_t)n.back() & 1u) == 0) return false;               // an RSA modulus is odd
    if (sigIn.size() != n.size()) return false;
    const size_t k = (n.size() + 3) / 4;
    Limbs N, E, S;
    if (!fromBytes(n, k, N) || !fromBytes(sigIn, k, S)) return false;
    const std::string e = stripLeadingZeros(eIn);
    if (e.empty() || e.size() > n.size()) return false;
    if (!fromBytes(e, (e.size() + 3) / 4, E)) return false;
    if (cmp(S, N) >= 0) return false;

    const Mont mont(N);
    const Limbs m = mont.from(mont.pow(mont.to(S), E));
    const std::string em = toBytes(m, n.size());

    const std::string& prefix = digestInfoPrefix(h);
    const std::string hash = digest(h, msg);
    const size_t tLen = prefix.size() + hash.size();
    if (n.size() < tLen + 11) return false;
    std::string expected;
    expected.reserve(n.size());
    expected.push_back('\x00');
    expected.push_back('\x01');
    expected.append(n.size() - tLen - 3, '\xff');
    expected.push_back('\x00');
    expected += prefix;
    expected += hash;
    return em == expected;
}

bool ecdsaVerify(const std::string& curve, const std::string& xIn, const std::string& yIn,
                 Hash h, const std::string& msg, const std::string& rawSig) {
    const Curve* c = curveByName(curve);
    if (!c) return false;
    if (rawSig.size() != 2 * c->bytes) return false;
    Limbs x, y, r, s;
    if (!fromBytes(xIn, c->k, x) || !fromBytes(yIn, c->k, y)) return false;
    if (!fromBytes(rawSig.substr(0, c->bytes), c->k, r) ||
        !fromBytes(rawSig.substr(c->bytes), c->k, s)) return false;
    if (isZero(r) || isZero(s) || cmp(r, c->n) >= 0 || cmp(s, c->n) >= 0) return false;

    const Ec ec(*c);
    if (!ec.onCurve(x, y)) return false;

    // e = leftmost order-length bytes of the digest, reduced mod n (e < 2n).
    std::string hash = digest(h, msg);
    if (hash.size() > c->bytes) hash.resize(c->bytes);
    Limbs e;
    fromBytes(hash, c->k, e);
    if (cmp(e, c->n) >= 0) subInPlace(e, c->n);

    const Mont fn(c->n);
    Limbs nm2 = c->n;
    Limbs two(c->k, 0); two[0] = 2;
    subInPlace(nm2, two);
    const Limbs w = fn.pow(fn.to(s), nm2);                 // s^-1 mod n (n is prime)
    const Limbs u1 = fn.from(fn.mul(fn.to(e), w));
    const Limbs u2 = fn.from(fn.mul(fn.to(r), w));

    const Pt G = ec.affineToJacobian(c->gx, c->gy);
    const Pt Q = ec.affineToJacobian(x, y);
    Limbs vx;
    if (!ec.combinedX(u1, G, u2, Q, vx)) return false;
    if (cmp(vx, c->n) >= 0) subInPlace(vx, c->n);           // x mod n (p < 2n)
    return cmp(vx, r) == 0;
}

}  // namespace pk
}  // namespace identity
}  // namespace vgre
