# §  vgre_identity — OIDC/JWT verification + RBAC
add_library(vgre_identity OBJECT
    jwt_verifier.cpp
    pk_verify.cpp
    rbac.cpp
)

target_include_directories(vgre_identity PUBLIC
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
)

set_target_properties(vgre_identity PROPERTIES POSITION_INDEPENDENT_CODE ON)

# JWT signatures are verified with the in-tree RSA/ECDSA implementation
# (pk_verify.cpp) — no OpenSSL needed, so every build profile supports OIDC.

if(TARGET Threads::Threads)
    target_link_libraries(vgre_identity PUBLIC Threads::Threads)
endif()
