// VGRE Identity — in-tree public-key signature verification.
//
// Dependency-free implementations of what JWT/JWS verification needs:
//   * SHA-256, SHA-384, SHA-512 (FIPS 180-4)
//   * RSASSA-PKCS1-v1_5 verification (RFC 8017 §8.2.2) — RS256/RS384/RS512
//   * ECDSA verification over NIST P-256 and P-384 (FIPS 186-4) — ES256/ES384
//
// Verification only operates on public data, so it does not need constant-time
// arithmetic. All big-endian byte strings are passed as std::string.
#pragma once

#include <string>

namespace vgre {
namespace identity {
namespace pk {

enum class Hash { SHA256, SHA384, SHA512 };

/// Digest of `msg` (32, 48 or 64 bytes).
std::string digest(Hash h, const std::string& msg);

/// RSASSA-PKCS1-v1_5: `n`, `e` are the big-endian modulus/exponent, `sig` the
/// signature (as long as the modulus). True iff the signature is valid.
bool rsaPkcs1v15Verify(const std::string& n, const std::string& e, Hash h,
                       const std::string& msg, const std::string& sig);

/// ECDSA over `curve` ("P-256" or "P-384") with public point (x, y) given as
/// big-endian coordinates, and the JWS raw signature r||s. True iff valid.
bool ecdsaVerify(const std::string& curve, const std::string& x, const std::string& y,
                 Hash h, const std::string& msg, const std::string& rawSig);

}  // namespace pk
}  // namespace identity
}  // namespace vgre
