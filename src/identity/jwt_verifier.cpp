// VGRE Identity — JWT verification (impl).  See jwt_verifier.h.
// Signatures are verified by VGRE's in-tree RSA PKCS#1 v1.5 and ECDSA P-256/P-384
// implementation (vgre/identity/pk_verify.h), so every build — including the
// dependency-free wheels — verifies RS256/384/512 and ES256/384 tokens.

#include "vgre/identity/jwt_verifier.h"
#include "vgre/common/json.h"

#include <chrono>
#include <cstring>

#include "vgre/identity/pk_verify.h"

namespace vgre {
namespace identity {

namespace {

// ── base64url decode (no padding) ─────────────────────────────────────────
int b64urlVal(char c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '-') return 62;
    if (c == '_') return 63;
    return -1;
}
bool b64urlDecode(const std::string& in, std::string& out) {
    out.clear();
    uint32_t buf = 0;
    int bits = 0;
    for (char c : in) {
        if (c == '=') break;
        int v = b64urlVal(c);
        if (v < 0) return false;
        buf = (buf << 6) | static_cast<uint32_t>(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<char>((buf >> bits) & 0xFF));
        }
    }
    return true;
}

JwtAlg algFromString(const std::string& a) {
    if (a == "RS256") return JwtAlg::RS256;
    if (a == "RS384") return JwtAlg::RS384;
    if (a == "RS512") return JwtAlg::RS512;
    if (a == "ES256") return JwtAlg::ES256;
    if (a == "ES384") return JwtAlg::ES384;
    return JwtAlg::UNKNOWN;
}

uint64_t nowSeconds() {
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::system_clock::now().time_since_epoch()).count());
}

void collectStrings(const vgre::common::json::Value* v, std::vector<std::string>& out) {
    if (!v) return;
    if (v->isString()) out.push_back(v->str);
    else if (v->isArray())
        for (const auto& e : v->arr)
            if (e.isString()) out.push_back(e.str);
}

vgre::common::json::ParseOptions jwksJsonOptions() {
    vgre::common::json::ParseOptions opts;
    opts.maxInputBytes = 1024u * 1024u;
    opts.maxStringBytes = 16u * 1024u;
    opts.maxArrayElements = 4096;
    opts.maxObjectMembers = 64;
    opts.maxTotalValues = 32768;
    opts.maxNumberBytes = 64;
    opts.maxDepth = 16;
    return opts;
}

vgre::common::json::ParseOptions jwtJsonOptions(bool payload) {
    vgre::common::json::ParseOptions opts;
    opts.maxInputBytes = payload ? 128u * 1024u : 8u * 1024u;
    opts.maxStringBytes = payload ? 16u * 1024u : 1024u;
    opts.maxArrayElements = payload ? 4096 : 64;
    opts.maxObjectMembers = payload ? 256 : 32;
    opts.maxTotalValues = payload ? 16384 : 512;
    opts.maxNumberBytes = 64;
    opts.maxDepth = payload ? 32 : 8;
    return opts;
}

bool verifySignature(const JwksKey& key, JwtAlg alg, const std::string& signingInput,
                     const std::string& sig) {
    if (alg == JwtAlg::RS256 || alg == JwtAlg::RS384 || alg == JwtAlg::RS512) {
        if (!key.kty.empty() && key.kty != "RSA") return false;
        std::string n, e;
        if (!b64urlDecode(key.n, n) || !b64urlDecode(key.e, e) || n.empty() || e.empty())
            return false;
        const pk::Hash h = alg == JwtAlg::RS256 ? pk::Hash::SHA256
                         : alg == JwtAlg::RS384 ? pk::Hash::SHA384 : pk::Hash::SHA512;
        return pk::rsaPkcs1v15Verify(n, e, h, signingInput, sig);
    }
    if (alg == JwtAlg::ES256 || alg == JwtAlg::ES384) {
        if (!key.kty.empty() && key.kty != "EC") return false;
        const char* wantCrv = alg == JwtAlg::ES256 ? "P-256" : "P-384";
        if (key.crv != wantCrv) return false;                  // alg/curve binding (RFC 7518 §3.4)
        const size_t coord = alg == JwtAlg::ES256 ? 32 : 48;
        std::string x, y;
        if (!b64urlDecode(key.x, x) || !b64urlDecode(key.y, y) ||
            x.size() != coord || y.size() != coord)
            return false;
        return pk::ecdsaVerify(key.crv, x, y,
                               alg == JwtAlg::ES256 ? pk::Hash::SHA256 : pk::Hash::SHA384,
                               signingInput, sig);
    }
    return false;
}

} // namespace

vgre::VGREResult Jwks::parse(const std::string& jwksJson, Jwks& out) {
    out.keys.clear();
    vgre::common::json::Value root;
    if (!vgre::common::json::parse(jwksJson, root, jwksJsonOptions()))
        return vgre::VGREResult::ERR_INVALID_VALUE;
    const auto* keys = root.find("keys");
    if (!keys || !keys->isArray()) return vgre::VGREResult::ERR_INVALID_VALUE;
    for (const auto& k : keys->arr) {
        if (!k.isObject()) continue;
        JwksKey jk;
        auto get = [&](const char* f) { const auto* v = k.find(f); return v ? v->asString() : std::string(); };
        jk.kid = get("kid"); jk.kty = get("kty"); jk.alg = get("alg");
        jk.use = get("use"); jk.crv = get("crv");
        jk.n = get("n"); jk.e = get("e"); jk.x = get("x"); jk.y = get("y");
        out.keys.push_back(std::move(jk));
    }
    return out.keys.empty() ? vgre::VGREResult::ERR_INVALID_VALUE : vgre::VGREResult::SUCCESS;
}

const JwksKey* Jwks::find(const std::string& kid) const {
    if (kid.empty() && keys.size() == 1) return &keys[0];
    for (const auto& k : keys)
        if (k.kid == kid) return &k;
    return nullptr;
}

vgre::VGREResult JwtVerifier::verify(const std::string& token, const Jwks& jwks,
                                     const JwtPolicy& policy, JwtClaims& outClaims) {
    // Split compact JWS into header.payload.signature.
    size_t d1 = token.find('.');
    size_t d2 = (d1 == std::string::npos) ? std::string::npos : token.find('.', d1 + 1);
    if (d1 == std::string::npos || d2 == std::string::npos) return vgre::VGREResult::ERR_INVALID_VALUE;
    std::string headerB64 = token.substr(0, d1);
    std::string payloadB64 = token.substr(d1 + 1, d2 - d1 - 1);
    std::string sigB64 = token.substr(d2 + 1);
    std::string signingInput = token.substr(0, d2); // header.payload

    std::string headerJson, payloadJson, sig;
    if (!b64urlDecode(headerB64, headerJson) || !b64urlDecode(payloadB64, payloadJson) ||
        !b64urlDecode(sigB64, sig))
        return vgre::VGREResult::ERR_INVALID_VALUE;

    vgre::common::json::Value header;
    if (!vgre::common::json::parse(headerJson, header, jwtJsonOptions(false)) || !header.isObject())
        return vgre::VGREResult::ERR_INVALID_VALUE;
    const auto* algV = header.find("alg");
    JwtAlg alg = algV ? algFromString(algV->asString()) : JwtAlg::UNKNOWN;
    if (alg == JwtAlg::UNKNOWN) return vgre::VGREResult::ERR_INVALID_VALUE; // incl. "none" (alg-confusion defense)
    const auto* kidV = header.find("kid");
    std::string kid = kidV ? kidV->asString() : std::string();

    const JwksKey* key = jwks.find(kid);
    if (!key) return vgre::VGREResult::ERR_NOT_FOUND;

    if (!verifySignature(*key, alg, signingInput, sig))
        return vgre::VGREResult::ERR_AUTH_FAILED;

    // Signature valid — parse + validate claims.
    vgre::common::json::Value claims;
    if (!vgre::common::json::parse(payloadJson, claims, jwtJsonOptions(true)) || !claims.isObject())
        return vgre::VGREResult::ERR_INVALID_VALUE;

    JwtClaims c;
    auto getStr = [&](const char* f) { const auto* v = claims.find(f); return v ? v->asString() : std::string(); };
    c.iss = getStr("iss"); c.sub = getStr("sub"); c.jti = getStr("jti"); c.azp = getStr("azp");
    if (const auto* e = claims.find("exp")) c.exp = e->asUint64();
    if (const auto* n = claims.find("nbf")) c.nbf = n->asUint64();
    if (const auto* i = claims.find("iat")) c.iat = i->asUint64();

    // aud may be a string or an array.
    std::vector<std::string> audList;
    collectStrings(claims.find("aud"), audList);
    if (!audList.empty()) c.aud = audList.front();

    // roles: Keycloak realm_access.roles, resource_access.*.roles, "roles", "groups".
    if (const auto* ra = claims.find("realm_access"))
        collectStrings(ra->find("roles"), c.roles);
    collectStrings(claims.find("roles"), c.roles);
    collectStrings(claims.find("groups"), c.roles);

    // scopes: "scope" (space-delimited) or "scp" (string or array).
    if (const auto* sc = claims.find("scope")) {
        std::string s = sc->asString();
        size_t i = 0;
        while (i < s.size()) {
            size_t j = s.find(' ', i);
            if (j == std::string::npos) j = s.size();
            if (j > i) c.scopes.push_back(s.substr(i, j - i));
            i = j + 1;
        }
    }
    collectStrings(claims.find("scp"), c.scopes);

    for (const auto& kv : claims.obj)
        if (kv.second.isString()) c.stringClaims[kv.first] = kv.second.str;

    // ── claim validation ─────────────────────────────────────────────────
    uint64_t now = policy.nowOverride ? policy.nowOverride : nowSeconds();
    if (!policy.expectedIssuer.empty() && c.iss != policy.expectedIssuer)
        return vgre::VGREResult::ERR_AUTH_FAILED;
    if (!policy.expectedAudience.empty()) {
        bool found = false;
        for (const auto& a : audList) if (a == policy.expectedAudience) { found = true; break; }
        if (!found) return vgre::VGREResult::ERR_AUTH_FAILED;
    }
    if (policy.requireExp && c.exp == 0) return vgre::VGREResult::ERR_AUTH_FAILED;
    if (c.exp != 0 && now > c.exp + policy.leewaySeconds) return vgre::VGREResult::ERR_AUTH_FAILED; // expired
    if (c.nbf != 0 && now + policy.leewaySeconds < c.nbf) return vgre::VGREResult::ERR_AUTH_FAILED;  // not yet valid

    outClaims = std::move(c);
    return vgre::VGREResult::SUCCESS;
}

} // namespace identity
} // namespace vgre
