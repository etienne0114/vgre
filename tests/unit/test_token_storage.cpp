/**
 * VGRE Unit Tests — hardware token storage API.
 * Exercises the token manager against an isolated encrypted-file backend so
 * the test does not depend on or modify credentials in the host OS keyring.
 */
#include "vgre/advanced/hardware_token_manager.h"

#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>
#include <system_error>

#ifdef _WIN32
inline int setenv(const char *name, const char *value, int overwrite) {
    if (!overwrite && std::getenv(name)) return 0;
    return _putenv_s(name, value);
}
#endif

using namespace vgre;
using namespace vgre::advanced;

namespace {
bool check(bool condition, const char *message) {
    std::cout << (condition ? "  [PASS] " : "  [FAIL] ") << message << '\n';
    return condition;
}
} // namespace

int main() {
    const std::string nonce = HardwareTokenManager::generateToken(16);
    const std::filesystem::path tokenFile =
        std::filesystem::temp_directory_path() / ("vgre-token-storage-" + nonce + ".enc");

    // Select the same portable backend used by the cross-platform integration
    // suite. The unique path and service avoid colliding with user credentials
    // or parallel test processes.
    if (setenv("VGRE_TOKEN_BACKEND", "file", 1) != 0 ||
        setenv("VGRE_TOKEN_FALLBACK_PATH", tokenFile.string().c_str(), 1) != 0) {
        std::cerr << "Failed to configure isolated token storage test backend\n";
        return 1;
    }

    auto &manager = HardwareTokenManager::instance();
    const std::string service = "test_service_" + nonce;
    const std::string token = "test_token_" + nonce;
    bool passed = true;

    passed &= check(manager.initialize() == VGREResult::SUCCESS,
                    "encrypted-file backend initializes");
    if (passed) {
        const VGREResult storeResult = manager.storeToken(service, token);
        passed &= check(storeResult == VGREResult::SUCCESS, "token stores");

        if (storeResult == VGREResult::SUCCESS) {
            std::string retrieved;
            const VGREResult getResult = manager.getToken(service, retrieved);
            passed &= check(getResult == VGREResult::SUCCESS && retrieved == token,
                            "stored token is retrieved exactly");
            passed &= check(manager.hasToken(service), "stored token is reported present");

            const VGREResult deleteResult = manager.deleteToken(service);
            passed &= check(deleteResult == VGREResult::SUCCESS, "token deletes");
            std::string deletedToken;
            passed &= check(manager.getToken(service, deletedToken) == VGREResult::ERR_AUTH_FAILED,
                            "deleted token cannot be retrieved");
        }
    }

    std::error_code cleanupError;
    std::filesystem::remove(tokenFile, cleanupError);
    passed &= check(!cleanupError, "temporary token file is removed");

    std::cout << (passed ? "=== Token storage test passed ===\n"
                         : "=== Token storage test failed ===\n");
    return passed ? 0 : 1;
}
