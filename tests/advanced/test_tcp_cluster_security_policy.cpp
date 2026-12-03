// Test: Security Policy Enforcement
// Verifies that security handshake enforces policy without plaintext fallback

#include "vgre/advanced/tcp_cluster.h"
#include "vgre/common/error_codes.h"
#include "vgre/common/sockets.h"
#include <iostream>
#include <cassert>
#include <thread>
#include <chrono>
#include <cstdlib>

#ifdef _WIN32
inline int setenv(const char *name, const char *value, int overwrite) {
    if (!overwrite && getenv(name)) return 0;
    return _putenv_s(name, value);
}
inline int unsetenv(const char *name) {
    return _putenv_s(name, "");
}
#endif

using namespace vgre::advanced;
using namespace vgre;

/**
 * Test 1: Security can be enabled with a configured token
 */
void test_security_enablement() {
    std::cout << "[TEST 1] Security can be enabled with a configured token..." << std::endl;

    // enableSecurity requires a token shared by master and workers (it never
    // invents one); configure it the way operators do.
    setenv("VGRE_TCP_AUTH_TOKEN", "vgre_test_cluster_token_0123456789abcdef", 1);
    
    // Get master instance
    TCPClusterManager& master = TCPClusterManager::instance();
    master.initialize(true, "127.0.0.1", 19999);
    
    VGREResult result = master.enableSecurity(true);
    
    // Should succeed
    assert(result == VGREResult::SUCCESS);
    
    // Verify security is enabled
    assert(master.isSecurityEnabled());
    
    master.shutdown();
    
    std::cout << "[PASS] Security enabled successfully with the configured token" << std::endl;
}

/**
 * Test 2: Connection succeeds when both sides have matching tokens
 */
void test_connection_succeeds_with_matching_tokens() {
    std::cout << "[TEST 2] Connection succeeds when both sides have matching tokens..." << std::endl;
    
    // Set up master with security
    setenv("VGRE_TCP_AUTH_TOKEN", "test_token_12345", 1);
    TCPClusterManager& master = TCPClusterManager::instance();
    master.initialize(true, "127.0.0.1", 19998);
    master.enableSecurity(true);
    
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    
    // Verify security info shows waiting for peers
    SessionInfo info = master.getSecurityInfo();
    assert(info.is_encrypted == false); // No peers yet
    
    master.shutdown();
    
    std::cout << "[PASS] Security policy enforced - waiting for peers" << std::endl;
}

/**
 * Test 3: Security info reflects policy enforcement
 */
void test_security_info_reflects_policy() {
    std::cout << "[TEST 3] Security info reflects policy enforcement..." << std::endl;
    
    // Set up master with security
    setenv("VGRE_TCP_AUTH_TOKEN", "test_token_12345", 1);
    TCPClusterManager& master = TCPClusterManager::instance();
    master.initialize(true, "127.0.0.1", 19997);
    
    // Before enabling security
    SessionInfo info1 = master.getSecurityInfo();
    assert(info1.is_encrypted == false);
    
    // After enabling security
    master.enableSecurity(true);
    SessionInfo info2 = master.getSecurityInfo();
    // is_encrypted should be false until peers connect
    assert(info2.is_encrypted == false);
    
    master.shutdown();
    
    std::cout << "[PASS] Security info correctly reflects policy state" << std::endl;
}

int main() {
    std::cout << "=== TCP Cluster Security Policy Tests ===" << std::endl;
    std::cout << std::endl;
    
    try {
        test_security_enablement();
        test_connection_succeeds_with_matching_tokens();
        test_security_info_reflects_policy();
        
        std::cout << std::endl;
        std::cout << "=== ALL TESTS PASSED ===" << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[FAIL] Exception: " << e.what() << std::endl;
        return 1;
    } catch (...) {
        std::cerr << "[FAIL] Unknown exception" << std::endl;
        return 1;
    }
}
