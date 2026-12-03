// In-tree public-key verification (vgre/identity/pk_verify.h) against fixed
// vectors produced by the OpenSSL command-line tool, so it is checked in every
// build profile — including the dependency-free ones that have no OpenSSL.
//   * SHA-384 / SHA-512 known answers (FIPS 180-4 "abc" and a long message)
//   * RSASSA-PKCS1-v1_5 (2048-bit key) with SHA-256/384/512
//   * ECDSA P-256/SHA-256 and P-384/SHA-384
// plus rejection of tampered messages, signatures, keys and mismatched hashes.
#undef NDEBUG
#include "vgre/identity/pk_verify.h"

#include <cstdio>
#include <string>

using namespace vgre::identity::pk;

static int g_fail = 0, g_total = 0;
static void check(const char* what, bool ok) {
    ++g_total;
    std::printf(ok ? "  PASS  %s\n" : "  FAIL  %s\n", what);
    if (!ok) ++g_fail;
}

static std::string unhex(const std::string& h) {
    std::string out;
    for (size_t i = 0; i + 1 < h.size(); i += 2)
        out.push_back((char)std::stoi(h.substr(i, 2), nullptr, 16));
    return out;
}
static std::string hex(const std::string& b) {
    static const char* d = "0123456789abcdef";
    std::string out;
    for (unsigned char c : b) { out.push_back(d[c >> 4]); out.push_back(d[c & 15]); }
    return out;
}

static const std::string kMsg = "header.payload-for-vgre-pk-test";

int main() {
    std::printf("=== In-tree RSA / ECDSA / SHA-2 verification ===\n");

    check("SHA-384(abc)", hex(digest(Hash::SHA384, "abc")) == "cb00753f45a35e8bb5a03d699ac65007272c32ab0eded1631a8b605a43ff5bed8086072ba1e7cc2358baeca134c825a7");
    check("SHA-512(abc)", hex(digest(Hash::SHA512, "abc")) == "ddaf35a193617abacc417349ae20413112e6fa4e89a97ea20a9eeee64b55d39a2192992a274fc1a836ba3c23a3feebbd454d4423643ce80e2a9ac94fa54ca49f");
    const std::string longMsg(1000, 'a');
    check("SHA-384(1000×a)", hex(digest(Hash::SHA384, longMsg)) == "f54480689c6b0b11d0303285d9a81b21a93bca6ba5a1b4472765dca4da45ee328082d469c650cd3b61b16d3266ab8ced");
    check("SHA-512(1000×a)", hex(digest(Hash::SHA512, longMsg)) == "67ba5535a46e3f86dbfbed8cbbaf0125c76ed549ff8b0b9e03e0c88cf90fa634fa7b12b47d77b694de488ace8d9a65967dc96df599727d3292a8d9d447709c97");
    check("SHA-512(empty)", hex(digest(Hash::SHA512, "")) == "cf83e1357eefb8bdf1542850d66d8007d620e4050b5715dc83f4a921d36ce9ce47d0d13c5d85f2b0ff8318d2877eec2f63b931bd47417a81a538327af927da3e");
    check("SHA-256(msg)", hex(digest(Hash::SHA256, kMsg)) == "4ee5ae298cfc091b6af368341735a4bbf26c99cba235b801eec9d69d7866f793");

    const std::string n = unhex(
        "d533dfc9130a311ad7041592bff0e957fdee23db6dcf7dd29c168e02dbacd689619a86b1fc33cff0259fc9d7d5eecca5"
        "0a116f5d9119dca44e07ece275b1be3132f892ef5ef31bf64ba1bf18b18325ad77d63891edbc2d95e0cd6c13011f9987"
        "6a4303d7c8067eda3e04123498d345f41c1c98209e6185441ee75c19a0ab691f513a7e01f38ee8eb15d0af4a6b547f18"
        "ae571e7b7deb364e62c4663ce0e9eb7c31863864afd3cff436a6f61d0e1d924265bdfb651e43ce2fb0b39ea8dbbba050"
        "a133538b5f54aa7224b405f24ae9a6b9246788729394cb5affa81d2502d13d8153435e19bd6c65aaef7bbcb0f0c0b707"
        "7e92a15240027bc1267726908c2c40cb");
    const std::string e = unhex("010001");
    const std::string s256 = unhex(
        "69a8d02c2329dd38c1235487110dae286c2c49af45d4fc8b236d10686b79e097b49ad48d8e744941569b6693c1654165"
        "9843330e877703e2eacacf530a516aeb92d2c978aef3b80e2859d74c19762d7d522b6f042f6a6a1ccf0fdb4b42177d12"
        "e2eca26d34c843c7bbc157a001998e42400b430428759beba7495384d695aaaee7674160aea3bc72ce8351423cfdfdc9"
        "433600da1978cf9ea41268a382bdc3ae7391863172ca6080eb03d3d19ed0dfdbbd36a582030d04a9e08b78482f9e54fe"
        "8e9fd7a7f61179546c26913bb3dc3eae48086371a7a56ddde03dda1b39f9b3b253d05340b5d63743293d3444562c7d24"
        "d61317356ea026830bca3cb184d3a01f");
    const std::string s384 = unhex(
        "6173f45aa0dd03be042627ff118272d7a711b9ab70e86e7af4bf8c142071556628c84f786ed9a09a7a3dea53fb7bac70"
        "0a78bfc3dac687a351c45f6aea6ec8ea596788f800a78d1697663a9624f855abafaefe30a12e7dcf8615df42675d868e"
        "eaed7f10585653d0912465f080b322897e53cd0ab3a7c903c6ab5c8c3ade94391cb553fa39c68f92e21e82524873159c"
        "879fbc63454c489ad68feae8b8d50a80e0f7e558e20ad0ca442aa9dd420a739ce3442f78a328e2d65b2f73d37673db43"
        "5988409e9768a613feec5bc9e9df5bd60db5ceb644d713e7a33b134080d2050692f434bc2a2f33d0b844b347e4dc6c20"
        "9a9e2c764470828407a0046044e6474e");
    const std::string s512 = unhex(
        "4f8ff1f3f166c6065371ba8ef42ee8c1ed21a0b4b3f8d78ff3dccdd2ee5360fa0558a9d467a6cb091ed23961db1440d1"
        "033e43597def47ee626ec06994cef669050a6ad863007278943fdd4366e3c2bbef812a480f5d9db3062cc5d889566496"
        "15364ab035672668c872002aef49212f27c0785e6b50435bc28529b020e686a1a4ccf759232d818cd398620c2fedc569"
        "bfb596f79524589dba8de0b3d99243fea460862d2f06c85b9daf53d19ebfede1910b45a4a258209aa8d9fc793028b191"
        "3641b47905ad47cae0c3853fd43854b830510f1d4cd3eb008bd01d6316bc7e3dd94f5f42f82b439c3c437c80d8695e0d"
        "1904e7c12660bf13fc5782803cd3e465");
    check("RS256 valid", rsaPkcs1v15Verify(n, e, Hash::SHA256, kMsg, s256));
    check("RS384 valid", rsaPkcs1v15Verify(n, e, Hash::SHA384, kMsg, s384));
    check("RS512 valid", rsaPkcs1v15Verify(n, e, Hash::SHA512, kMsg, s512));
    check("RS256 tampered message rejected", !rsaPkcs1v15Verify(n, e, Hash::SHA256, kMsg + "x", s256));
    std::string bad = s256; bad[10] ^= 1;
    check("RS256 tampered signature rejected", !rsaPkcs1v15Verify(n, e, Hash::SHA256, kMsg, bad));
    check("RS256 signature under the wrong hash rejected", !rsaPkcs1v15Verify(n, e, Hash::SHA384, kMsg, s256));
    std::string badN = n; badN[40] ^= 4;
    check("RS256 wrong modulus rejected", !rsaPkcs1v15Verify(badN, e, Hash::SHA256, kMsg, s256));
    check("RS256 truncated signature rejected", !rsaPkcs1v15Verify(n, e, Hash::SHA256, kMsg, s256.substr(1)));

    const std::string x256 = unhex("62b24aa25c15caeb85b88a207062e78a92dc78b99afcc8e193273773f2148d7a");
    const std::string y256 = unhex("74cc688a2ab6bc93c8ccfd456857977bbc77262544f9e32677b09b06b1a2ffb6");
    const std::string sig256 = unhex(
        "3b7361425cdbb82d9f89e9f9ccc208eac3ca7493f1289293ed419a890e4ffea49439d8c6141effb222f74baff1dd7201"
        "91371ed1f9b46b70ff33f88bf4662834");
    check("ES256 valid", ecdsaVerify("P-256", x256, y256, Hash::SHA256, kMsg, sig256));
    check("ES256 tampered message rejected", !ecdsaVerify("P-256", x256, y256, Hash::SHA256, kMsg + "x", sig256));
    std::string badEc = sig256; badEc[5] ^= 0x10;
    check("ES256 tampered r rejected", !ecdsaVerify("P-256", x256, y256, Hash::SHA256, kMsg, badEc));
    badEc = sig256; badEc[40] ^= 0x10;
    check("ES256 tampered s rejected", !ecdsaVerify("P-256", x256, y256, Hash::SHA256, kMsg, badEc));
    std::string offCurve = y256; offCurve[31] ^= 1;
    check("ES256 off-curve key rejected", !ecdsaVerify("P-256", x256, offCurve, Hash::SHA256, kMsg, sig256));
    check("ES256 zero signature rejected",
          !ecdsaVerify("P-256", x256, y256, Hash::SHA256, kMsg, std::string(64, '\0')));

    const std::string x384 = unhex(
        "2477b2956aa94ab95dd99abcc098fb02ad05988bfaf39d5f06d3bc45e84149303c2abaf14e9d1800b9e7df00ef45c850");
    const std::string y384 = unhex(
        "b75635badd51d4981fceeb83e988754fc195723a5c86297be648e12afe847afe54b3b22948551c16b613fcb1beb774e0");
    const std::string sig384 = unhex(
        "915807a070ed68ec63e4604c8f53ed43313dac80d131162fd05c003f5647a56315f1fe557ea49acc3a74c4391b3f5e66"
        "b5e88955e2476194fb3f226a5d7a31a842866fb4a62fd07099baee00361c5b99f5279615fa8518338966d777f280c669");
    check("ES384 valid", ecdsaVerify("P-384", x384, y384, Hash::SHA384, kMsg, sig384));
    check("ES384 tampered message rejected", !ecdsaVerify("P-384", x384, y384, Hash::SHA384, kMsg + "x", sig384));
    check("ES384 key on the wrong curve rejected", !ecdsaVerify("P-256", x384, y384, Hash::SHA384, kMsg, sig384));

    std::printf("\n%d / %d passed\n", g_total - g_fail, g_total);
    return g_fail == 0 ? 0 : 1;
}
